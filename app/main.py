import io
import sys
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline import AcnePipeline

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="Hệ thống phát hiện và gợi ý điều trị mụn")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
pipeline = None


def get_pipeline():
    global pipeline
    if pipeline is None:
        pipeline = AcnePipeline()
    return pipeline


@app.on_event("startup")
def warm_up():
    get_pipeline()


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": pipeline is not None}


@app.post("/api/analyze")
async def analyze(
    image: UploadFile = File(...),
    age_group: int = Form(2),
    is_female: int = Form(0),
    pregnant: int = Form(0),
    sensitive_skin: int = Form(0),
):
    raw = await image.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(413, "Ảnh vượt quá 15MB. Hãy chọn ảnh nhỏ hơn.")
    try:
        picture = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "Không đọc được tệp ảnh. Hãy dùng ảnh JPG hoặc PNG.")
    profile = {
        "age_group": age_group,
        "is_female": is_female,
        "pregnant": pregnant if is_female else 0,
        "sensitive_skin": sensitive_skin,
    }
    started = time.perf_counter()
    result = get_pipeline().run(picture, profile)
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    return result
