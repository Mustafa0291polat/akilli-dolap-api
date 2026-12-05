import gc
import io
import os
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
        for var in ("SUPABASE_URL", "SUPABASE_KEY", "GEMINI_API_KEY", "WEATHER_API_KEY")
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

        weather_key = os.getenv("WEATHER_API_KEY")
        if not weather_key:
            return {"hata": "WEATHER_API_KEY ortam değişkeni eksik."}

        weather_url = (
            f"https://api.openweathermap.org/data/2.5/weather"
            f"?q={sehir}&appid={weather_key}&units=metric&lang=tr"
        )
        hava_yaniti = requests.get(weather_url, timeout=10).json()

        if "main" not in hava_yaniti:
            hata_mesaji = hava_yaniti.get("message", "Bilinmeyen API hatası.")
            return {"hata": f"Hava durumu çekilemedi: {hata_mesaji}"}

        sicaklik = round(hava_yaniti["main"]["temp"])

        if sicaklik < 15:
            hedef_mevsim = "kışlık"
        elif sicaklik > 25:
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
                "hava_durumu": f"{sicaklik} derece",
                "tavsiye_edilen_mevsim": hedef_mevsim,
                "mesaj": f"Şu an {sehir}'de hava {sicaklik} derece ({hedef_mevsim}). Ancak dolabında bu mevsime uygun alt-üst takım bulunmuyor.",
            }

        secilen_ust = ust_parcalar[0]
        secilen_alt = alt_parcalar[0]

        return {
            "sehir": sehir,
            "hava_durumu": f"{sicaklik} derece",
            "tavsiye_edilen_mevsim": hedef_mevsim,
            "kombin": {
                "ust": secilen_ust,
                "alt": secilen_alt,
            },
            "mesaj": f"Bugün hava {sicaklik} derece, {hedef_mevsim} giyinmelisin. {secilen_ust['renk']} {secilen_ust['kategori']} ile {secilen_alt['renk']} {secilen_alt['kategori']} uyumlu olacaktır.",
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
