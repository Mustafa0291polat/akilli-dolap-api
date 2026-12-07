import base64
import gc
import io
import os
import random
import tempfile
import time
import uuid
import json
import traceback
import urllib.request
from functools import lru_cache
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter, ImageOps
from supabase import create_client, Client
from gradio_client import Client as GradioClient, handle_file

from google import genai
from google.genai import types
import requests

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "u2netp.onnx")
FEMALE_MODEL_PATH = os.path.join(BASE_DIR, "model_female.jpg")

SEHIR_KOORDINATLARI = {
    "gaziantep": (37.0662, 37.3833),
    "elazığ": (38.6748, 39.2225),
    "elazig": (38.6748, 39.2225),
    "istanbul": (41.0082, 28.9784),
    "ankara": (39.9334, 32.8597),
    "izmir": (38.4237, 27.1428),
}

UST_KATEGORILER = [
    "kazak", "tişört", "tisort", "gömlek", "gomlek", "sweatshirt",
    "bluz", "triko", "crop", "tunik", "atlet", "body",
]
ALT_KATEGORILER = [
    "pantolon", "etek", "şort", "sort", "jean", "kot",
    "tayt", "eşofman", "esofman", "şalvar",
]
DIS_KATEGORILER = [
    "mont", "ceket", "kaban", "trençkot", "trenckot", "palto",
    "hırka", "hirka", "yelek", "blazer", "parka", "yağmurluk", "yagmurluk",
]
TEK_PARCA_KATEGORILER = ["elbise", "tulum", "salopet"]


class MankenGiydirIstek(BaseModel):
    ust_url: str | None = None
    ust_manken_url: str | None = None
    alt_url: str | None = None
    alt_manken_url: str | None = None
    dis_url: str | None = None
    dis_manken_url: str | None = None
    tek_parca_url: str | None = None
    tek_parca_manken_url: str | None = None
    kombin_anahtar: str | None = None


def kategori_grubu(kategori: str | None) -> str | None:
    k = (kategori or "").lower().strip()
    if not k:
        return None
    if any(x in k for x in TEK_PARCA_KATEGORILER):
        return "tek"
    if any(x in k for x in DIS_KATEGORILER):
        return "dis"
    if any(x in k for x in ALT_KATEGORILER):
        return "alt"
    if any(x in k for x in UST_KATEGORILER):
        return "ust"
    return None


def vton_kategorisi(kategori: str | None) -> str:
    grup = kategori_grubu(kategori)
    if grup == "alt":
        return "Lower-body"
    if grup == "tek":
        return "Dress"
    return "Upper-body"


def hava_durumu_kodu_coz(kod: int) -> tuple[str, str]:
    if kod == 0:
        return ("Açık", "☀️")
    if kod in (1, 2):
        return ("Az Bulutlu", "🌤️")
    if kod == 3:
        return ("Çok Bulutlu", "☁️")
    if kod in (45, 48):
        return ("Sisli", "🌫️")
    if kod in (51, 53, 55, 56, 57):
        return ("Çiseleyen Yağmur", "🌦️")
    if kod in (61, 63, 65, 66, 67, 80, 81, 82):
        return ("Yağmurlu", "🌧️")
    if kod in (71, 73, 75, 77, 85, 86):
        return ("Karlı", "❄️")
    if kod in (95, 96, 99):
        return ("Fırtınalı", "⛈️")
    return ("Parçalı Bulutlu", "⛅")


def guncel_hava_getir(sehir: str) -> dict:
    anahtar = sehir.strip().lower()
    koordinat = SEHIR_KOORDINATLARI.get(anahtar)

    if not koordinat:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": sehir, "count": 1, "language": "tr"},
            timeout=10,
        ).json()
        sonuclar = geo.get("results") or []
        if not sonuclar:
            raise ValueError(f"'{sehir}' şehri bulunamadı.")
        koordinat = (sonuclar[0]["latitude"], sonuclar[0]["longitude"])

    lat, lon = koordinat
    yanit = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,apparent_temperature,weather_code",
            "timezone": "Europe/Istanbul",
        },
        timeout=10,
    ).json()

    current = yanit.get("current")
    if not current:
        raise ValueError("Hava durumu servisi yanıt vermedi.")

    sicaklik = round(current["temperature_2m"])
    hissedilen = round(current["apparent_temperature"])
    aciklama, ikon = hava_durumu_kodu_coz(int(current.get("weather_code", 2)))
    return {
        "sicaklik": sicaklik,
        "hissedilen": hissedilen,
        "aciklama": aciklama,
        "ikon": ikon,
    }


@lru_cache(maxsize=1)
def get_supabase() -> Client:
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL veya SUPABASE_KEY ortam değişkeni eksik.")
    return create_client(url, key)


@lru_cache(maxsize=1)
def get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY ortam değişkeni eksik.")
    return genai.Client(api_key=api_key)


@lru_cache(maxsize=1)
def get_onnx_session() -> ort.InferenceSession:
    model_path = os.getenv("U2NETP_MODEL_PATH", DEFAULT_MODEL_PATH)
    if not os.path.exists(model_path):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, model_path)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False
    opts.enable_cpu_mem_arena = False
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


def prepare_original_image_bytes(raw_bytes: bytes, max_side: int = 1024, quality: int = 90) -> bytes:
    """Orijinal fotoğrafı arka planını silmeden EXIF düzeltip optimize JPEG'e çevirir."""
    with Image.open(io.BytesIO(raw_bytes)) as src:
        img = ImageOps.exif_transpose(src)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            img = bg
        else:
            img = img.convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=quality, optimize=True)
        result = out.getvalue()
    gc.collect()
    return result


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "evet", "yes")
    return False


def remove_background_lightweight(raw_bytes: bytes, max_side: int = 800) -> bytes:
    """Düşük RAM ile arka planı silerken kıyafetin kol/yaka/etek kısımlarını koruyan maske üretir."""
    with Image.open(io.BytesIO(raw_bytes)) as src:
        img = ImageOps.exif_transpose(src).convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    im_320 = img.resize((320, 320), Image.Resampling.LANCZOS)
    arr = np.asarray(im_320, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = ((arr - mean) / std).transpose(2, 0, 1)[None, ...]

    sess = get_onnx_session()
    inp_name = sess.get_inputs()[0].name
    pred = sess.run(None, {inp_name: arr})[0][0, 0]

    pred_min = float(pred.min())
    pred_max = float(pred.max())
    if pred_max > pred_min:
        pred = (pred - pred_min) / (pred_max - pred_min)
    else:
        pred = np.ones_like(pred)

    pred_img = Image.fromarray((pred * 255).astype(np.uint8), mode="L")
    pred_img = pred_img.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(radius=0.8))
    pred_boost = np.asarray(pred_img, dtype=np.float32) / 255.0
    pred_boost = np.clip((pred_boost - 0.10) / 0.38, 0.0, 1.0)
    alpha_u8 = (pred_boost * 255.0).astype(np.uint8)

    mask = Image.fromarray(alpha_u8, mode="L").resize(img.size, Image.Resampling.LANCZOS)
    rgba = img.convert("RGBA")
    rgba.putalpha(mask)

    out = io.BytesIO()
    rgba.save(out, format="PNG", optimize=True)
    result = out.getvalue()

    del arr, pred, pred_img, pred_boost, alpha_u8, mask, rgba, img, im_320
    gc.collect()
    return result


def _prepare_garment_white_jpg_from_bytes(png_bytes: bytes, dest_path: str) -> str:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    im.thumbnail((720, 960), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (768, 1024), (255, 255, 255))
    ox = (768 - im.width) // 2
    oy = (1024 - im.height) // 2
    canvas.paste(im, (ox, oy), im.split()[3])
    canvas.save(dest_path, format="JPEG", quality=92)
    return dest_path


def _prepare_garment_white_jpg(url: str, dest_path: str) -> str:
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    return _prepare_garment_white_jpg_from_bytes(resp.content, dest_path)


def _run_vton_step(person_path: str, garment_path: str, category: str, garment_desc: str = "fashion garment") -> str:
    """Önce OOTDiffusion (Upper/Lower/Dress, n_steps=16 ile hızlı ve kota dostu) dener; Upper-body için IDM-VTON / Nymbo yedeğine düşer."""
    hf_token = (os.getenv("HF_TOKEN") or "").strip() or None
    son_hata: Exception | None = None

    # 1. Birincil: levihsu/OOTDiffusion (/process_dc) — minimum n_steps=20
    try:
        client = GradioClient("levihsu/OOTDiffusion", token=hf_token)
        result = client.predict(
            vton_img=handle_file(person_path),
            garm_img=handle_file(garment_path),
            category=category,
            n_samples=1,
            n_steps=20,
            image_scale=2.0,
            seed=42,
            api_name="/process_dc",
        )
        if isinstance(result, list) and result:
            first = result[0]
            if isinstance(first, dict) and first.get("image"):
                return first["image"]
            if isinstance(first, str):
                return first
    except Exception as e:
        son_hata = e
        traceback.print_exc()

    # 2. Yedekler (Upper-body için IDM-VTON ve Nymbo/Virtual-Try-On)
    if category == "Upper-body":
        for space_id in ("yisol/IDM-VTON", "Nymbo/Virtual-Try-On"):
            try:
                fallback_client = GradioClient(space_id, token=hf_token)
                res = fallback_client.predict(
                    dict={
                        "background": handle_file(person_path),
                        "layers": [],
                        "composite": None,
                    },
                    garm_img=handle_file(garment_path),
                    garment_des=garment_desc,
                    is_checked=True,
                    is_checked_crop=False,
                    denoise_steps=20,
                    seed=42,
                    api_name="/tryon",
                )
                if isinstance(res, (list, tuple)) and res and isinstance(res[0], str):
                    return res[0]
            except Exception as e:
                son_hata = e
                traceback.print_exc()

    raise son_hata or RuntimeError("Yapay zeka manken servisi yanıt vermedi.")


def _image_file_to_jpeg_bytes(path: str, quality: int = 88) -> bytes:
    with Image.open(path) as out_img:
        rgb_img = out_img.convert("RGB")
        buf = io.BytesIO()
        rgb_img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()


def _save_item_mannequin_to_storage(supabase: Client, kiyafet_id: str | int, jpeg_bytes: bytes) -> str:
    storage_path = f"manken/item_{kiyafet_id}.jpg"
    supabase.storage.from_("kiyafetler").upload(
        file=jpeg_bytes,
        path=storage_path,
        file_options={"content-type": "image/jpeg", "upsert": "true"},
    )
    public_url = supabase.storage.from_("kiyafetler").get_public_url(storage_path)
    return f"{public_url}?v={int(time.time())}"


def _list_saved_mannequin_map(supabase: Client) -> dict[str, str]:
    """Supabase Storage kiyafetler/manken/ altındaki tüm kayıtlı manken görsellerini tek çağrıda eşler."""
    try:
        files = supabase.storage.from_("kiyafetler").list("manken", {"limit": 1000}) or []
    except Exception:
        return {}

    sonuc: dict[str, str] = {}
    for f in files:
        name = f.get("name") or ""
        if name.startswith("item_") and name.endswith(".jpg"):
            item_id = name[len("item_") : -len(".jpg")]
            sonuc[item_id] = supabase.storage.from_("kiyafetler").get_public_url(f"manken/{name}")
    return sonuc


app = FastAPI(title="Akıllı Dolap API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
@app.get("/health")
def health_check():
    missing = [
        var
        for var in ("SUPABASE_URL", "SUPABASE_KEY", "GEMINI_API_KEY")
        if not os.getenv(var)
    ]
    return {
        "status": "ok" if not missing else "missing_env",
        "service": "akilli-dolap-api",
        "missing_env": missing,
        "female_model_ready": os.path.exists(FEMALE_MODEL_PATH),
        "hf_token_configured": bool((os.getenv("HF_TOKEN") or "").strip()),
    }


@app.post("/kiyafet-yukle")
async def kiyafet_yukle(file: UploadFile = File(...), otomatik_manken: bool = True):
    try:
        supabase = get_supabase()
        client = get_genai_client()

        gelen_resim = await file.read()

        # 1. Orijinal görseli arka planı bozmadan optimize JPEG olarak hazırla
        orijinal_jpeg = prepare_original_image_bytes(gelen_resim, max_side=1024, quality=90)

        # 2. Yapay zeka analizi (önce orijinal görselde kıyafet zaten manken/insan üzerinde mi kontrol et!)
        prompt = """
        Bu bir kıyafet fotoğrafı. Görseli dikkatlice incele ve şu 4 bilgiyi JSON olarak ver:
        1. manken_uzerinde (boolean: true veya false):
           - SADECE görselde kıyafeti giyen gerçek bir insanın veya mankenin başı, yüzü, boynu, kolları, elleri, bacakları ya da vücudu açıkça görünüyorsa -> true
           - Görselde sadece kıyafetin kendisi varsa (insan/manken vücudu görünmüyorsa, düz zemin/askı/ürün fotoğrafıysa) -> false
        2. kategori: ASLA "üst giyim", "alt giyim", "dış giyim" veya "tek parça" yazma! Sadece şu spesifik tek kelimelerden görselde öne çıkan ana kıyafete en uygun OLAN TEK BİR KELİMEYİ seç:
           kazak, tişört, gömlek, sweatshirt, bluz, triko, crop, tunik, atlet, body, pantolon, etek, şort, jean, tayt, eşofman, mont, ceket, kaban, trençkot, palto, hırka, yelek, blazer, parka, elbise, tulum
        3. renk (ana kıyafetin rengi — örnek: kırmızı, siyah, mavi, beyaz, bej, krem, haki, pembe, bordo, kahverengi, gri, lacivert, desenli)
        4. mevsim (sadece şunlardan biri: yazlık, kışlık, baharlık)

        Tüm metin değerlerini küçük harfle yaz. Cevabını sadece şu şemada JSON olarak ver:
        {"manken_uzerinde": <true veya false>, "kategori": "<tek kelime>", "renk": "<renk>", "mevsim": "<yazlık|kışlık|baharlık>"}
        """

        yapay_zeka_cevabi = None
        son_ai_hatasi = None
        for model_adi in (
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-3.1-flash-lite",
            "gemini-3.6-flash",
        ):
            try:
                yapay_zeka_cevabi = client.models.generate_content(
                    model=model_adi,
                    contents=[prompt, types.Part.from_bytes(data=orijinal_jpeg, mime_type="image/jpeg")],
                    config=types.GenerateContentConfig(response_mime_type="application/json"),
                )
                break
            except Exception as ai_err:
                son_ai_hatasi = ai_err
                err_txt = str(ai_err)
                if "503" in err_txt or "UNAVAILABLE" in err_txt or "429" in err_txt or "404" in err_txt:
                    continue
                raise

        if yapay_zeka_cevabi is None:
            raise son_ai_hatasi or RuntimeError("Gemini analizi yanıt vermedi.")

        kiyafet_ozellikleri = json.loads(yapay_zeka_cevabi.text)
        if isinstance(kiyafet_ozellikleri, list) and kiyafet_ozellikleri:
            kiyafet_ozellikleri = kiyafet_ozellikleri[0]

        manken_uzerinde = _parse_bool(kiyafet_ozellikleri.get("manken_uzerinde"))
        kategori = (kiyafet_ozellikleri.get("kategori") or "").strip().lower()
        renk = (kiyafet_ozellikleri.get("renk") or "").strip().lower()
        mevsim = (kiyafet_ozellikleri.get("mevsim") or "").strip().lower()

        if manken_uzerinde:
            # 3A. Zaten manken/insan üzerinde giyili -> arka plan silme, VTON çalıştırma, olduğu gibi ekle!
            dosya_adi = f"{uuid.uuid4()}.jpg"
            supabase.storage.from_("kiyafetler").upload(
                file=orijinal_jpeg,
                path=dosya_adi,
                file_options={"content-type": "image/jpeg"},
            )
            resim_linki = supabase.storage.from_("kiyafetler").get_public_url(dosya_adi)

            yeni_kayit = {
                "resim_url": resim_linki,
                "kategori": kategori,
                "renk": renk,
                "mevsim": mevsim,
            }
            insert_res = supabase.table("dolap_kayitlari").insert(yeni_kayit).execute()
            kaydedilen = insert_res.data[0] if insert_res.data else yeni_kayit
            kayit_id = kaydedilen.get("id")

            # Dolabım'da Manken Görünümü'nde de doğrudan hazır görünmesi için manken/item_<id>.jpg olarak kaydet
            manken_url = None
            if kayit_id is not None:
                manken_url = _save_item_mannequin_to_storage(supabase, kayit_id, orijinal_jpeg)

            gc.collect()
            return {
                "mesaj": "Görsel zaten manken üzerinde olduğu için arka plan silinmeden olduğu gibi dolaba eklendi!",
                "eklenen_kayit": {**kaydedilen, "manken_url": manken_url},
                "manken_durumu": "zaten_mankenli",
                "manken_uzerinde": True,
            }

        # 3B. Tekli kıyafet fotoğrafı -> arka planı kenar koruyarak temizle
        temiz_resim = remove_background_lightweight(gelen_resim)

        dosya_adi = f"{uuid.uuid4()}.png"
        supabase.storage.from_("kiyafetler").upload(
            file=temiz_resim,
            path=dosya_adi,
            file_options={"content-type": "image/png"},
        )
        resim_linki = supabase.storage.from_("kiyafetler").get_public_url(dosya_adi)

        # 4. Veritabanına kaydet
        yeni_kayit = {
            "resim_url": resim_linki,
            "kategori": kategori,
            "renk": renk,
            "mevsim": mevsim,
        }
        insert_res = supabase.table("dolap_kayitlari").insert(yeni_kayit).execute()
        kaydedilen = insert_res.data[0] if insert_res.data else yeni_kayit
        kayit_id = kaydedilen.get("id")

        # 5. İstenirse canlı kadın mankene giydirip kalıcı katalog görseli olarak kaydet (hata/kota olursa yükleme bozulmaz!)
        manken_url = None
        manken_durumu = "atlandi"
        if otomatik_manken and kayit_id is not None and os.path.exists(FEMALE_MODEL_PATH):
            with tempfile.TemporaryDirectory() as tmpdir:
                try:
                    garm_jpg = _prepare_garment_white_jpg_from_bytes(
                        temiz_resim, os.path.join(tmpdir, "garment.jpg")
                    )
                    dressed_path = _run_vton_step(
                        FEMALE_MODEL_PATH,
                        garm_jpg,
                        vton_kategorisi(kategori),
                        f"{renk} {kategori}".strip(),
                    )
                    manken_jpeg = _image_file_to_jpeg_bytes(dressed_path)
                    manken_url = _save_item_mannequin_to_storage(supabase, kayit_id, manken_jpeg)
                    manken_durumu = "hazir"
                except Exception:
                    traceback.print_exc()
                    manken_durumu = "beklemede"

        gc.collect()
        return {
            "mesaj": "Kıyafet başarıyla dolaba eklendi!",
            "eklenen_kayit": {**kaydedilen, "manken_url": manken_url},
            "manken_durumu": manken_durumu,
            "manken_uzerinde": False,
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/kiyafet-manken-giydir/{kiyafet_id}")
def kiyafet_manken_giydir(kiyafet_id: str):
    """Dolabım'daki tek bir parçayı canlı kadın mankene giydirip kalıcı olarak Supabase'e kaydeder."""
    if not os.path.exists(FEMALE_MODEL_PATH):
        raise HTTPException(status_code=500, detail="Sunucuda model_female.jpg bulunamadı.")

    supabase = get_supabase()
    rows = supabase.table("dolap_kayitlari").select("*").eq("id", kiyafet_id).execute().data
    if not rows:
        raise HTTPException(status_code=404, detail="Kıyafet bulunamadı.")

    kayit = rows[0]
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            garm_jpg = _prepare_garment_white_jpg(
                kayit["resim_url"], os.path.join(tmpdir, "garment.jpg")
            )
            dressed_path = _run_vton_step(
                FEMALE_MODEL_PATH,
                garm_jpg,
                vton_kategorisi(kayit.get("kategori")),
                f"{kayit.get('renk', '')} {kayit.get('kategori', '')}".strip(),
            )
            manken_jpeg = _image_file_to_jpeg_bytes(dressed_path)
            manken_url = _save_item_mannequin_to_storage(supabase, kiyafet_id, manken_jpeg)
            gc.collect()
            return {"id": kiyafet_id, "manken_url": manken_url}
        except Exception as e:
            traceback.print_exc()
            hata_metni = str(e)
            if "ZeroGPU" in hata_metni or "quota" in hata_metni.lower() or "429" in hata_metni:
                raise HTTPException(
                    status_code=429,
                    detail="Ücretsiz yapay zeka manken kotası şu an dolu. Render'da HF_TOKEN ekli olduğundan emin ol veya biraz sonra tekrar dene.",
                )
            raise HTTPException(status_code=500, detail=f"Manken giydirme hatası: {hata_metni}")


def _download_to_file(url: str, dest_path: str) -> str:
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    with Image.open(io.BytesIO(resp.content)) as im:
        im.convert("RGB").save(dest_path, format="JPEG", quality=92)
    return dest_path


def _sanitize_combo_key(key: str | None) -> str | None:
    if not key:
        return None
    cleaned = "".join(ch for ch in key if ch.isalnum() or ch in ("_", "-"))[:64]
    return cleaned or None


def _get_cached_combo_url(supabase: Client, key: str) -> str | None:
    try:
        filename = f"kombin_{key}.jpg"
        files = supabase.storage.from_("kiyafetler").list("manken", {"limit": 1000}) or []
        if any((f.get("name") or "") == filename for f in files):
            return supabase.storage.from_("kiyafetler").get_public_url(f"manken/{filename}")
    except Exception:
        pass
    return None


def _save_cached_combo(supabase: Client, key: str, jpeg_bytes: bytes) -> str | None:
    try:
        storage_path = f"manken/kombin_{key}.jpg"
        supabase.storage.from_("kiyafetler").upload(
            file=jpeg_bytes,
            path=storage_path,
            file_options={"content-type": "image/jpeg", "upsert": "true"},
        )
        return supabase.storage.from_("kiyafetler").get_public_url(storage_path)
    except Exception:
        traceback.print_exc()
        return None


@app.post("/manken-giydir")
def manken_giydir(istek: MankenGiydirIstek):
    """Ne Giysem? kombinini Dolabım'daki kayıtlı manken görsellerini yeniden kullanarak (kota dostu) ve önbellekleyerek giydirir."""
    if not os.path.exists(FEMALE_MODEL_PATH):
        raise HTTPException(status_code=500, detail="Sunucuda model_female.jpg dosyası bulunamadı.")

    if not istek.tek_parca_url and not istek.ust_url and not istek.alt_url and not istek.dis_url:
        raise HTTPException(status_code=400, detail="Giydirmek için en az bir kıyafet linki gerekli.")

    supabase = get_supabase()
    combo_key = _sanitize_combo_key(istek.kombin_anahtar)

    # 1. Tek parça (elbise) zaten Dolabım'da mankenli kayıtlıysa: 0 GPU, anında dön!
    if istek.tek_parca_url and istek.tek_parca_manken_url and not istek.dis_url:
        return {"gorsel_url": istek.tek_parca_manken_url, "onbellekten": True}

    # 2. Bu kombin daha önce oluşturulduysa Supabase önbelleğinden 0 GPU ile anında dön!
    if combo_key:
        cached_url = _get_cached_combo_url(supabase, combo_key)
        if cached_url:
            return {"gorsel_url": cached_url, "onbellekten": True}

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            current_person = FEMALE_MODEL_PATH

            if istek.tek_parca_url:
                if istek.tek_parca_manken_url:
                    current_person = _download_to_file(
                        istek.tek_parca_manken_url, os.path.join(tmpdir, "person_dress.jpg")
                    )
                else:
                    dress_jpg = _prepare_garment_white_jpg(
                        istek.tek_parca_url, os.path.join(tmpdir, "dress.jpg")
                    )
                    current_person = _run_vton_step(current_person, dress_jpg, "Dress", "dress")

                if istek.dis_url:
                    dis_jpg = _prepare_garment_white_jpg(
                        istek.dis_url, os.path.join(tmpdir, "outer.jpg")
                    )
                    current_person = _run_vton_step(
                        current_person, dis_jpg, "Upper-body", "outerwear jacket or coat worn over dress"
                    )

            elif istek.ust_url and istek.alt_url and istek.dis_url:
                # 3 Katman: Üst + Alt + Dış (Dolabım'da üst mankeni varsa 1 adım tasarruf!)
                if istek.ust_manken_url:
                    current_person = _download_to_file(
                        istek.ust_manken_url, os.path.join(tmpdir, "person_ust.jpg")
                    )
                else:
                    ust_jpg = _prepare_garment_white_jpg(
                        istek.ust_url, os.path.join(tmpdir, "upper.jpg")
                    )
                    current_person = _run_vton_step(current_person, ust_jpg, "Upper-body", "top")

                alt_jpg = _prepare_garment_white_jpg(
                    istek.alt_url, os.path.join(tmpdir, "lower.jpg")
                )
                current_person = _run_vton_step(current_person, alt_jpg, "Lower-body", "bottom")

                dis_jpg = _prepare_garment_white_jpg(
                    istek.dis_url, os.path.join(tmpdir, "outer.jpg")
                )
                current_person = _run_vton_step(
                    current_person,
                    dis_jpg,
                    "Upper-body",
                    "open coat or jacket layered over inner sweater",
                )

            else:
                # 2 Parça (Üst + Alt veya Dış + Alt):
                # Dolabım'da kayıtlı mankenli görsel varsa onu temel al → 2 GPU adımı yerine sadece 1 adım!
                top_garment_url = istek.dis_url or istek.ust_url
                top_mannequin_url = istek.dis_manken_url if istek.dis_url else istek.ust_manken_url
                top_desc = "jacket or coat" if istek.dis_url else "top"

                if top_garment_url and istek.alt_url:
                    if istek.alt_manken_url:
                        # Öncelik alt_manken_url: kalan tek adım Upper-body olur (3 yedek Space destekli!)
                        current_person = _download_to_file(
                            istek.alt_manken_url, os.path.join(tmpdir, "person_alt.jpg")
                        )
                        top_jpg = _prepare_garment_white_jpg(
                            top_garment_url, os.path.join(tmpdir, "top.jpg")
                        )
                        current_person = _run_vton_step(current_person, top_jpg, "Upper-body", top_desc)
                    elif top_mannequin_url:
                        # Üst/dış zaten mankenli: sadece 1 adım Lower-body!
                        current_person = _download_to_file(
                            top_mannequin_url, os.path.join(tmpdir, "person_top.jpg")
                        )
                        alt_jpg = _prepare_garment_white_jpg(
                            istek.alt_url, os.path.join(tmpdir, "lower.jpg")
                        )
                        current_person = _run_vton_step(current_person, alt_jpg, "Lower-body", "bottom")
                    else:
                        top_jpg = _prepare_garment_white_jpg(
                            top_garment_url, os.path.join(tmpdir, "top.jpg")
                        )
                        current_person = _run_vton_step(current_person, top_jpg, "Upper-body", top_desc)
                        alt_jpg = _prepare_garment_white_jpg(
                            istek.alt_url, os.path.join(tmpdir, "lower.jpg")
                        )
                        current_person = _run_vton_step(current_person, alt_jpg, "Lower-body", "bottom")
                elif top_garment_url:
                    if top_mannequin_url:
                        return {"gorsel_url": top_mannequin_url, "onbellekten": True}
                    top_jpg = _prepare_garment_white_jpg(
                        top_garment_url, os.path.join(tmpdir, "top.jpg")
                    )
                    current_person = _run_vton_step(current_person, top_jpg, "Upper-body", top_desc)
                elif istek.alt_url:
                    if istek.alt_manken_url:
                        return {"gorsel_url": istek.alt_manken_url, "onbellekten": True}
                    alt_jpg = _prepare_garment_white_jpg(
                        istek.alt_url, os.path.join(tmpdir, "lower.jpg")
                    )
                    current_person = _run_vton_step(current_person, alt_jpg, "Lower-body", "bottom")

            jpeg_bytes = _image_file_to_jpeg_bytes(current_person)
            saved_url = _save_cached_combo(supabase, combo_key, jpeg_bytes) if combo_key else None
            encoded = base64.b64encode(jpeg_bytes).decode("ascii")
            gc.collect()
            return {
                "gorsel_base64": f"data:image/jpeg;base64,{encoded}",
                "gorsel_url": saved_url,
                "onbellekten": False,
            }
        except Exception as e:
            traceback.print_exc()
            hata_metni = str(e)
            if "ZeroGPU" in hata_metni or "quota" in hata_metni.lower() or "429" in hata_metni:
                raise HTTPException(
                    status_code=429,
                    detail="Ücretsiz yapay zeka manken kotası şu an dolu. Biraz sonra tekrar dene.",
                )
            raise HTTPException(status_code=500, detail=f"Manken giydirme hatası: {hata_metni}")


@app.get("/gunluk-kombin")
def gunluk_kombin(sehir: str = "Gaziantep", havaya_gore: bool = True, mevsim: str | None = None):
    try:
        supabase = get_supabase()

        if not havaya_gore:
            sorgu = supabase.table("dolap_kayitlari").select("*")
            if mevsim and mevsim.lower() != "tümü":
                sorgu = sorgu.eq("mevsim", mevsim.lower())
            kiyafetler = sorgu.execute().data

            ust_parcalar = [k for k in kiyafetler if kategori_grubu(k.get("kategori")) == "ust"]
            alt_parcalar = [k for k in kiyafetler if kategori_grubu(k.get("kategori")) == "alt"]
            dis_parcalar = [k for k in kiyafetler if kategori_grubu(k.get("kategori")) == "dis"]

            if not ust_parcalar or not alt_parcalar:
                return {"mesaj": "Dolabında serbest kombin için yeterli alt-üst parça bulunmuyor."}

            secilen_ust = random.choice(ust_parcalar)
            secilen_alt = random.choice(alt_parcalar)
            secilen_dis = random.choice(dis_parcalar) if dis_parcalar else None

            kombin_obj = {"ust": secilen_ust, "alt": secilen_alt}
            if secilen_dis:
                kombin_obj["dis"] = secilen_dis
                mesaj = (
                    f"Hava durumundan bağımsız önerimiz: {secilen_ust['renk']} {secilen_ust['kategori']}, "
                    f"{secilen_alt['renk']} {secilen_alt['kategori']} ve üzerine {secilen_dis['renk']} {secilen_dis['kategori']} harika duracak ✨"
                )
            else:
                mesaj = (
                    f"Hava durumundan bağımsız önerimiz: {secilen_ust['renk']} {secilen_ust['kategori']} ile "
                    f"{secilen_alt['renk']} {secilen_alt['kategori']} harika duracak ✨"
                )

            return {"kombin": kombin_obj, "mesaj": mesaj}

        try:
            hava = guncel_hava_getir(sehir)
        except Exception as e:
            return {"hata": f"Hava durumu çekilemedi: {e}"}

        sicaklik = hava["sicaklik"]
        hissedilen = hava["hissedilen"]
        aciklama = hava["aciklama"]
        ikon = hava["ikon"]

        if sicaklik < 14:
            hedef_mevsim = "kışlık"
        elif sicaklik > 24:
            hedef_mevsim = "yazlık"
        else:
            hedef_mevsim = "baharlık"

        kiyafetler = (
            supabase.table("dolap_kayitlari")
            .select("*")
            .eq("mevsim", hedef_mevsim)
            .execute()
            .data
        )

        ust_parcalar = [k for k in kiyafetler if kategori_grubu(k.get("kategori")) == "ust"]
        alt_parcalar = [k for k in kiyafetler if kategori_grubu(k.get("kategori")) == "alt"]
        dis_parcalar = [k for k in kiyafetler if kategori_grubu(k.get("kategori")) == "dis"]

        if not ust_parcalar or not alt_parcalar:
            return {
                "sehir": sehir,
                "hava_durumu": f"{sicaklik}°C",
                "hissedilen": f"{hissedilen}°C",
                "durum_aciklama": aciklama,
                "hava_ikonu": ikon,
                "tavsiye_edilen_mevsim": hedef_mevsim,
                "mesaj": f"Şu an {sehir}'de hava {sicaklik}°C (hissedilen {hissedilen}°C, {aciklama.lower()}). Dolabında {hedef_mevsim} bir alt-üst takım henüz eksik.",
            }

        secilen_ust = random.choice(ust_parcalar)
        secilen_alt = random.choice(alt_parcalar)
        secilen_dis = random.choice(dis_parcalar) if (dis_parcalar and sicaklik < 18) else None

        kombin_obj = {"ust": secilen_ust, "alt": secilen_alt}
        if secilen_dis:
            kombin_obj["dis"] = secilen_dis
            mesaj = (
                f"Bugün {sehir}'de hava {sicaklik}°C (hissedilen {hissedilen}°C, {aciklama.lower()}). "
                f"{secilen_ust['renk']} {secilen_ust['kategori']}, {secilen_alt['renk']} {secilen_alt['kategori']} "
                f"ve üzerine {secilen_dis['renk']} {secilen_dis['kategori']} harika duracak ✨"
            )
        else:
            mesaj = (
                f"Bugün {sehir}'de hava {sicaklik}°C (hissedilen {hissedilen}°C, {aciklama.lower()}). "
                f"{hedef_mevsim.capitalize()} bir gün için {secilen_ust['renk']} {secilen_ust['kategori']} "
                f"ve {secilen_alt['renk']} {secilen_alt['kategori']} harika duracak ✨"
            )

        return {
            "sehir": sehir,
            "hava_durumu": f"{sicaklik}°C",
            "hissedilen": f"{hissedilen}°C",
            "durum_aciklama": aciklama,
            "hava_ikonu": ikon,
            "tavsiye_edilen_mevsim": hedef_mevsim,
            "kombin": kombin_obj,
            "mesaj": mesaj,
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tum-kiyafetler")
def tum_kiyafetleri_getir():
    try:
        supabase = get_supabase()
        kiyafetler = supabase.table("dolap_kayitlari").select("*").execute().data or []
        manken_map = _list_saved_mannequin_map(supabase)
        for item in kiyafetler:
            item["manken_url"] = manken_map.get(str(item.get("id")))
        return {"kiyafetler": kiyafetler}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/kiyafet-sil/{kiyafet_id}")
def kiyafet_sil(kiyafet_id: str):
    try:
        supabase = get_supabase()
        supabase.table("dolap_kayitlari").delete().eq("id", kiyafet_id).execute()
        try:
            supabase.storage.from_("kiyafetler").remove([f"manken/item_{kiyafet_id}.jpg"])
        except Exception:
            pass
        return {"mesaj": "Kıyafet dolaptan başarıyla silindi!"}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
