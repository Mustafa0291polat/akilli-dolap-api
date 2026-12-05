import gc
import io
import os
import random
import uuid
import json
import traceback
import urllib.request
from functools import lru_cache
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from supabase import create_client, Client

from google import genai
from google.genai import types
import requests

load_dotenv()

MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "u2netp.onnx")

SEHIR_KOORDINATLARI = {
    "gaziantep": (37.0662, 37.3833),
    "elazığ": (38.6748, 39.2225),
    "elazig": (38.6748, 39.2225),
    "istanbul": (41.0082, 28.9784),
    "ankara": (39.9334, 32.8597),
    "izmir": (38.4237, 27.1428),
}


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


def remove_background_lightweight(raw_bytes: bytes, max_side: int = 800) -> bytes:
    """Düşük RAM (512 MB ücretsiz sunucu uyumlu) ile arka plan silip şeffaf PNG döndürür."""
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

    mask = Image.fromarray((pred * 255).astype(np.uint8), mode="L").resize(
        img.size, Image.Resampling.LANCZOS
    )
    rgba = img.convert("RGBA")
    rgba.putalpha(mask)

    out = io.BytesIO()
    rgba.save(out, format="PNG", optimize=True)
    result = out.getvalue()

    del arr, pred, mask, rgba, img, im_320
    gc.collect()
    return result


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
    }


@app.post("/kiyafet-yukle")
async def kiyafet_yukle(file: UploadFile = File(...)):
    try:
        supabase = get_supabase()
        client = get_genai_client()

        gelen_resim = await file.read()

        # 1. Arka planı hafif onnxruntime (u2netp) ile sil
        temiz_resim = remove_background_lightweight(gelen_resim)

        # 2. Yapay zeka analizi (hata olursa Storage'da yetim dosya kalmaması için yüklemeden önce)
        prompt = """
        Bu şeffaf arka planlı bir kıyafet fotoğrafı. Lütfen bu kıyafeti incele ve şu özellikleri bul:
        1. kategori (örnek: pantolon, kazak, tişört, etek, gömlek, sweatshirt, şort)
        2. renk (örnek: kırmızı, siyah, mavi, desenli)
        3. mevsim (sadece şunlardan biri: yazlık, kışlık, baharlık)

        Tüm değerleri küçük harfle yaz. Cevabını sadece şu anahtarlarla JSON formatında ver: {"kategori": "...", "renk": "...", "mevsim": "..."}
        """

        yapay_zeka_cevabi = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[prompt, types.Part.from_bytes(data=temiz_resim, mime_type="image/png")],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )

        kiyafet_ozellikleri = json.loads(yapay_zeka_cevabi.text)
        if isinstance(kiyafet_ozellikleri, list) and kiyafet_ozellikleri:
            kiyafet_ozellikleri = kiyafet_ozellikleri[0]

        # 3. Supabase Storage'a yükle
        dosya_adi = f"{uuid.uuid4()}.png"
        supabase.storage.from_("kiyafetler").upload(
            file=temiz_resim,
            path=dosya_adi,
            file_options={"content-type": "image/png"},
        )
        resim_linki = supabase.storage.from_("kiyafetler").get_public_url(dosya_adi)

        # 4. Veritabanına (table) kaydet
        yeni_kayit = {
            "resim_url": resim_linki,
            "kategori": kiyafet_ozellikleri.get("kategori"),
            "renk": kiyafet_ozellikleri.get("renk"),
            "mevsim": kiyafet_ozellikleri.get("mevsim"),
        }

        supabase.table("dolap_kayitlari").insert(yeni_kayit).execute()

        return {
            "mesaj": "Kıyafet başarıyla dolaba eklendi ve AI ile analiz edildi!",
            "eklenen_kayit": yeni_kayit,
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/gunluk-kombin")
def gunluk_kombin(sehir: str = "Gaziantep"):
    try:
        supabase = get_supabase()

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

        ust_parcalar = [
            k for k in kiyafetler if k["kategori"] in ["kazak", "tişört", "gömlek", "sweatshirt"]
        ]
        alt_parcalar = [
            k for k in kiyafetler if k["kategori"] in ["pantolon", "etek", "şort"]
        ]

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

        return {
            "sehir": sehir,
            "hava_durumu": f"{sicaklik}°C",
            "hissedilen": f"{hissedilen}°C",
            "durum_aciklama": aciklama,
            "hava_ikonu": ikon,
            "tavsiye_edilen_mevsim": hedef_mevsim,
            "kombin": {
                "ust": secilen_ust,
                "alt": secilen_alt,
            },
            "mesaj": f"Bugün {sehir}'de hava {sicaklik}°C (hissedilen {hissedilen}°C, {aciklama.lower()}). {hedef_mevsim.capitalize()} bir gün için {secilen_ust['renk']} {secilen_ust['kategori']} ve {secilen_alt['renk']} {secilen_alt['kategori']} harika duracak ✨",
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tum-kiyafetler")
def tum_kiyafetleri_getir():
    try:
        supabase = get_supabase()
        kiyafetler = supabase.table("dolap_kayitlari").select("*").execute().data
        return {"kiyafetler": kiyafetler}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/kiyafet-sil/{kiyafet_id}")
def kiyafet_sil(kiyafet_id: str):
    try:
        supabase = get_supabase()
        supabase.table("dolap_kayitlari").delete().eq("id", kiyafet_id).execute()
        return {"mesaj": "Kıyafet dolaptan başarıyla silindi!"}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
