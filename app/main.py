import io
import logging
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from assistant import AcneAssistant, AssistantUnavailable
from history import HistoryStore
from pipeline import AcnePipeline
from realtime import RealtimeSessions

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="Hệ thống phát hiện và gợi ý điều trị mụn")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
pipeline = None
assistant = AcneAssistant()
inference_lock = threading.Lock()
realtime_sessions = RealtimeSessions()
MAX_FRAME_BYTES = 4 * 1024 * 1024
history = HistoryStore(os.environ.get("ACNE_HISTORY_DIR") or ROOT / "history")
logger = logging.getLogger("acne.history")


class AssistantRequest(BaseModel):
    result: dict
    question: str = ""
    history: list = []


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
    return {"status": "ok", "model_loaded": pipeline is not None, "assistant": assistant.enabled}


@app.post("/api/analyze")
async def analyze(
    image: UploadFile = File(...),
    age_group: int = Form(2),
    is_female: int = Form(0),
    pregnant: int = Form(0),
    sensitive_skin: int = Form(0),
    screening: int = Form(0),
    save_history: int = Form(1),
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
    result = await run_in_threadpool(run_locked, picture, profile, bool(screening))
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    result["profile"] = profile
    result["history_id"] = None
    if save_history:
        try:
            entry_id, created_at = await run_in_threadpool(history.add, picture, result, image.filename)
            result["history_id"] = entry_id
            result["created_at"] = created_at
        except (OSError, sqlite3.Error):
            logger.exception("Không lưu được lịch sử phân tích")
    return result


def run_locked(picture, profile, screening):
    with inference_lock:
        return get_pipeline().run(picture, profile, screening=screening)


def require_entry(entry_id):
    if not history.exists(entry_id):
        raise HTTPException(404, "Không tìm thấy lần phân tích này trong lịch sử.")


@app.get("/api/history")
def list_history(limit: int = Query(8, ge=1, le=50), offset: int = Query(0, ge=0)):
    return history.list(limit, offset)


@app.delete("/api/history")
def clear_history():
    return {"deleted": history.clear()}


@app.get("/api/history/{entry_id}")
def get_history(entry_id: str):
    entry = history.get(entry_id)
    if entry is None:
        raise HTTPException(404, "Không tìm thấy lần phân tích này trong lịch sử.")
    return entry


@app.get("/api/history/{entry_id}/image")
def history_image(entry_id: str):
    require_entry(entry_id)
    return FileResponse(history.image_path(entry_id), media_type="image/jpeg")


@app.get("/api/history/{entry_id}/thumbnail")
def history_thumbnail(entry_id: str):
    require_entry(entry_id)
    return FileResponse(history.thumb_path(entry_id), media_type="image/jpeg")


@app.delete("/api/history/{entry_id}")
def delete_history(entry_id: str):
    if not history.delete(entry_id):
        raise HTTPException(404, "Không tìm thấy lần phân tích này trong lịch sử.")
    return {"deleted": 1}


@app.post("/api/realtime")
def realtime(image: UploadFile = File(...), session: str = Form("")):
    raw = image.file.read(MAX_FRAME_BYTES + 1)
    if len(raw) > MAX_FRAME_BYTES:
        raise HTTPException(413, "Khung hình camera vượt quá 4MB.")
    try:
        frame = Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "Không đọc được khung hình camera.")
    started = time.perf_counter()
    with inference_lock:
        state = realtime_sessions.get(session[:64]) if session else None
        result = get_pipeline().run_realtime(frame, state)
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return result


@app.post("/api/assistant")
def ask_assistant(request: AssistantRequest):
    try:
        return assistant.answer(request.result, request.question, request.history)
    except AssistantUnavailable as error:
        raise HTTPException(503, str(error))
