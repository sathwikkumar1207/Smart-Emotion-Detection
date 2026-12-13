from __future__ import annotations

import base64
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from backend.config import (
    EMOTION_LABELS,
    EMOTION_THEME,
    FRONTEND_DIR,
    OUTPUTS_DIR,
    UPLOADS_DIR,
)
from backend.context_engine import ContextEngine
from backend.emotion_engine import EmotionEngine, summarize_scene_emotions
from backend.tracker import MultiPersonTracker
from backend.video_analyzer import analyze_video_emotion_changes, annotate_frame

app = FastAPI(title="AURA // Smart Emotion & Context Detector", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

_emotion_engine: Optional[EmotionEngine] = None
_context_engine: Optional[ContextEngine] = None
_engine_lock = threading.Lock()
_state_lock = threading.Lock()

# All user session state lives strictly in RAM and is purged when session ends or expires
SESSION_TTL_SEC = 900  # 15 minutes idle timeout
_session_activity: Dict[str, float] = {}
_live_sessions: Dict[str, dict] = {}
_video_jobs: Dict[str, dict] = {}
_ephemeral_frames: Dict[str, Dict[str, Dict[str, bytes]]] = {}  # session_id -> job_id -> {fname: jpeg_bytes}
_cancelled_sessions: set[str] = set()
_reaper_stop = threading.Event()


def _wipe_disk_media():
    """Remove any temporary user media files from uploads/ and outputs/."""
    for folder in (UPLOADS_DIR, OUTPUTS_DIR):
        if not folder.exists():
            continue
        for item in folder.iterdir():
            try:
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)
            except Exception:
                pass


def _count_disk_media() -> int:
    total = 0
    for folder in (UPLOADS_DIR, OUTPUTS_DIR):
        if folder.exists():
            for p in folder.rglob("*"):
                if p.is_file():
                    total += 1
    return total


def purge_session_data(session_id: str) -> dict:
    """Immediately delete all RAM frames, video jobs, and trackers belonging to a session."""
    if not session_id:
        return {"purged": False}

    with _state_lock:
        _cancelled_sessions.add(session_id)
        had_live = session_id in _live_sessions
        _live_sessions.pop(session_id, None)

        frames_map = _ephemeral_frames.pop(session_id, {})
        removed_frames = sum(len(job_frames) for job_frames in frames_map.values())

        job_ids = [jid for jid, job in _video_jobs.items() if job.get("session_id") == session_id]
        for jid in job_ids:
            job = _video_jobs.pop(jid, None)
            if job and job.get("temp_path"):
                try:
                    Path(job["temp_path"]).unlink(missing_ok=True)
                except Exception:
                    pass

        _session_activity.pop(session_id, None)

    return {
        "purged": True,
        "session_id": session_id,
        "cleared_live_tracker": had_live,
        "cleared_video_jobs": len(job_ids),
        "cleared_frames": removed_frames,
    }


def _touch_session(session_id: str):
    with _state_lock:
        _cancelled_sessions.discard(session_id)
        _session_activity[session_id] = time.time()


def _reap_expired_sessions():
    now = time.time()
    with _state_lock:
        expired = [sid for sid, ts in _session_activity.items() if now - ts > SESSION_TTL_SEC]
    for sid in expired:
        purge_session_data(sid)


def _reaper_loop():
    while not _reaper_stop.wait(60):
        _reap_expired_sessions()


def get_engines() -> tuple[EmotionEngine, ContextEngine]:
    global _emotion_engine, _context_engine
    with _engine_lock:
        if _emotion_engine is None:
            _emotion_engine = EmotionEngine()
        if _context_engine is None:
            _context_engine = ContextEngine()
        return _emotion_engine, _context_engine


@app.on_event("startup")
def _startup():
    _wipe_disk_media()
    get_engines()
    t = threading.Thread(target=_reaper_loop, daemon=True)
    t.start()


@app.on_event("shutdown")
def _shutdown():
    _reaper_stop.set()
    with _state_lock:
        sids = list(_session_activity.keys())
    for sid in sids:
        purge_session_data(sid)
    _wipe_disk_media()


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "Frontend not built yet. Place index.html in frontend/."})
    return FileResponse(str(index_path))


@app.get("/assets/{file_path:path}")
def serve_frontend_asset(file_path: str):
    target = (FRONTEND_DIR / "assets" / file_path).resolve()
    assets_root = (FRONTEND_DIR / "assets").resolve()
    if not str(target).startswith(str(assets_root)) or not target.exists():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(str(target))


@app.get("/api/health")
def health():
    emo_eng, ctx_eng = get_engines()
    return {
        "status": "ready",
        "device": str(emo_eng.device),
        "emotions": EMOTION_LABELS,
        "themes": EMOTION_THEME,
        "deep_context_available": ctx_eng._gemini_client is not None,
        "yolo_available": ctx_eng.yolo is not None,
        "privacy_mode": "ephemeral-ram-only",
    }


@app.get("/api/privacy/status")
def privacy_status():
    with _state_lock:
        active_sessions = len(_session_activity)
        ram_frames = sum(
            len(jf) for sess_jobs in _ephemeral_frames.values() for jf in sess_jobs.values()
        )
        active_jobs = len(_video_jobs)
    return {
        "privacy_mode": "ephemeral-ram-only",
        "active_sessions": active_sessions,
        "active_video_jobs": active_jobs,
        "ram_keyframes": ram_frames,
        "disk_user_files": _count_disk_media(),
    }


@app.post("/api/session/end")
async def end_session(request: Request, session_id: Optional[str] = Query(None)):
    sid = session_id
    if not sid:
        try:
            ctype = request.headers.get("content-type", "")
            if "application/json" in ctype:
                body = await request.json()
                sid = body.get("session_id")
            elif "multipart/form-data" in ctype or "application/x-www-form-urlencoded" in ctype:
                form = await request.form()
                sid = form.get("session_id")
            else:
                raw = (await request.body()).decode("utf-8", errors="ignore").strip()
                if raw:
                    import json as _json
                    try:
                        sid = _json.loads(raw).get("session_id")
                    except Exception:
                        sid = raw
        except Exception:
            pass
    if not sid:
        return {"purged": False, "detail": "No session_id provided"}
    return purge_session_data(str(sid))


@app.get("/api/ephemeral/{session_id}/{job_id}/{fname}")
def get_ephemeral_frame(session_id: str, job_id: str, fname: str):
    with _state_lock:
        img_bytes = _ephemeral_frames.get(session_id, {}).get(job_id, {}).get(fname)
    if img_bytes is None:
        raise HTTPException(status_code=404, detail="Ephemeral frame expired or purged")
    _touch_session(session_id)
    return Response(
        content=img_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


def _decode_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file.")
    return img


def _get_live_session(session_id: str) -> dict:
    _reap_expired_sessions()
    _touch_session(session_id)
    with _state_lock:
        if session_id not in _live_sessions:
            _live_sessions[session_id] = {
                "tracker": MultiPersonTracker(ema_alpha=0.46, max_missed=10),
                "last_context": None,
                "frame_num": 0,
            }
        return _live_sessions[session_id]


@app.post("/api/live/reset")
def reset_live_session(session_id: str = Form("default")):
    with _state_lock:
        _live_sessions.pop(session_id, None)
    return {"reset": True, "session_id": session_id}


@app.post("/api/analyze/image")
async def analyze_image(
    file: UploadFile = File(...),
    enable_deep_context: bool = Form(True),
    session_id: str = Form("default"),
):
    _touch_session(session_id)
    data = await file.read()
    bgr_img = _decode_image_bytes(data)
    h, w = bgr_img.shape[:2]

    emo_eng, ctx_eng = get_engines()
    analysis = emo_eng.analyze_frame(bgr_img, high_accuracy=True)
    faces = analysis["faces"]
    conditions = analysis["conditions"]
    scene = analysis["scene"]

    objects = ctx_eng.detect_objects(bgr_img)
    local_ctx = ctx_eng.analyze_local_context(bgr_img, faces, conditions, objects)
    if enable_deep_context:
        deep = ctx_eng.analyze_deep_vlm(bgr_img, faces, local_ctx)
        if deep:
            local_ctx["deep_context"] = deep

    # Encode annotated preview purely in RAM as base64 data URL (zero files written to disk)
    annotated = annotate_frame(bgr_img, faces)
    ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    annotated_data_url = (
        "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        if ok
        else None
    )

    return JSONResponse(
        content={
            "mode": "photo",
            "storage": "ram-only",
            "image_size": {"width": w, "height": h},
            "annotated_image_url": annotated_data_url,
            "face_count": len(faces),
            "faces": faces,
            "scene": scene,
            "conditions": conditions,
            "context": local_ctx,
        },
        headers={"Cache-Control": "no-store"},
    )


def _process_live_frame_bgr(
    bgr_img: np.ndarray,
    session_id: str,
    run_context: bool = False,
    enable_deep_context: bool = False,
) -> dict:
    emo_eng, ctx_eng = get_engines()
    sess = _get_live_session(session_id)
    sess["frame_num"] += 1

    h, w = bgr_img.shape[:2]
    analysis = emo_eng.analyze_frame(bgr_img, high_accuracy=False)
    tracked_faces = sess["tracker"].update(analysis["faces"])
    scene = summarize_scene_emotions(tracked_faces)
    conditions = analysis["conditions"]

    if run_context or sess["last_context"] is None or sess["frame_num"] % 6 == 1:
        objects = ctx_eng.detect_objects(bgr_img)
        local_ctx = ctx_eng.analyze_local_context(bgr_img, tracked_faces, conditions, objects)
        if enable_deep_context:
            deep = ctx_eng.analyze_deep_vlm(bgr_img, tracked_faces, local_ctx)
            if deep:
                local_ctx["deep_context"] = deep
        sess["last_context"] = local_ctx
    else:
        cached_objs = sess["last_context"].get("object_boxes", [])
        local_ctx = ctx_eng.analyze_local_context(bgr_img, tracked_faces, conditions, cached_objs)
        if sess["last_context"].get("deep_context"):
            local_ctx["deep_context"] = sess["last_context"]["deep_context"]
        sess["last_context"] = local_ctx

    return {
        "mode": "live",
        "session_id": session_id,
        "frame_size": {"width": w, "height": h},
        "face_count": len(tracked_faces),
        "faces": tracked_faces,
        "scene": scene,
        "conditions": conditions,
        "context": local_ctx,
    }


@app.post("/api/analyze/frame")
async def analyze_live_frame(
    file: UploadFile = File(...),
    session_id: str = Form("default"),
    run_context: bool = Form(False),
    enable_deep_context: bool = Form(False),
):
    data = await file.read()
    bgr_img = _decode_image_bytes(data)
    return _process_live_frame_bgr(bgr_img, session_id, run_context, enable_deep_context)


@app.websocket("/ws/live/{session_id}")
async def websocket_live(websocket: WebSocket, session_id: str):
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            b64_img = payload.get("image", "")
            if "," in b64_img:
                b64_img = b64_img.split(",", 1)[1]
            if not b64_img:
                continue
            raw = base64.b64decode(b64_img)
            bgr_img = _decode_image_bytes(raw)
            run_ctx = bool(payload.get("run_context", False))
            deep_ctx = bool(payload.get("enable_deep_context", False))
            result = _process_live_frame_bgr(bgr_img, session_id, run_ctx, deep_ctx)
            await websocket.send_json(result)
    except WebSocketDisconnect:
        with _state_lock:
            _live_sessions.pop(session_id, None)
    except Exception as exc:
        try:
            await websocket.send_json({"error": str(exc)})
        except Exception:
            pass


def _run_video_job(
    job_id: str,
    session_id: str,
    video_path: Path,
    sample_fps: float,
    sensitivity: str,
    enable_deep_context: bool,
):
    frame_store: Dict[str, bytes] = {}
    with _state_lock:
        _ephemeral_frames.setdefault(session_id, {})[job_id] = frame_store

    try:
        if job_id in _video_jobs:
            _video_jobs[job_id]["status"] = "processing"

        emo_eng, ctx_eng = get_engines()
        frames_url = f"/api/ephemeral/{session_id}/{job_id}"

        def on_progress(pct: float, msg: str):
            if job_id in _video_jobs:
                _video_jobs[job_id]["progress"] = round(pct, 3)
                _video_jobs[job_id]["message"] = msg

        def is_cancelled() -> bool:
            return session_id in _cancelled_sessions

        result = analyze_video_emotion_changes(
            video_path=video_path,
            frames_output_dir=None,
            frames_url_prefix=frames_url,
            emotion_engine=emo_eng,
            context_engine=ctx_eng,
            sample_fps=sample_fps,
            sensitivity=sensitivity,
            enable_deep_context=enable_deep_context,
            progress_cb=on_progress,
            frame_store=frame_store,
            cancel_check=is_cancelled,
        )

        if session_id in _cancelled_sessions:
            purge_session_data(session_id)
            return

        if job_id in _video_jobs:
            _video_jobs[job_id]["status"] = "completed"
            _video_jobs[job_id]["progress"] = 1.0
            _video_jobs[job_id]["message"] = (
                f"Completed: {result['transition_count']} emotion change frames captured (RAM-only)."
            )
            _video_jobs[job_id]["result"] = result
    except Exception as exc:
        if job_id in _video_jobs:
            _video_jobs[job_id]["status"] = "failed"
            _video_jobs[job_id]["error"] = str(exc)
            _video_jobs[job_id]["message"] = f"Failed: {exc}"
    finally:
        # Immediately delete uploaded video file from disk once decoding finishes
        try:
            video_path.unlink(missing_ok=True)
        except Exception:
            pass
        if job_id in _video_jobs:
            _video_jobs[job_id]["temp_path"] = None


@app.post("/api/analyze/video")
async def analyze_video(
    file: UploadFile = File(...),
    sample_fps: float = Form(3.0),
    sensitivity: str = Form("balanced"),
    enable_deep_context: bool = Form(False),
    session_id: str = Form("default"),
):
    _reap_expired_sessions()
    _touch_session(session_id)

    job_id = uuid.uuid4().hex[:12]
    ext = Path(file.filename or "video.mp4").suffix or ".mp4"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty video upload.")

    # Ephemeral OS temp file only for OpenCV VideoCapture decoding; deleted in finally block
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext, prefix=f"aura_{job_id}_") as tmp:
        tmp.write(content)
        temp_path = Path(tmp.name)

    with _state_lock:
        _video_jobs[job_id] = {
            "job_id": job_id,
            "session_id": session_id,
            "status": "queued",
            "progress": 0.0,
            "message": "Queued for emotion-change analysis...",
            "temp_path": str(temp_path),
            "result": None,
            "error": None,
        }

    worker = threading.Thread(
        target=_run_video_job,
        args=(job_id, session_id, temp_path, float(sample_fps), sensitivity, bool(enable_deep_context)),
        daemon=True,
    )
    worker.start()

    return {
        "job_id": job_id,
        "session_id": session_id,
        "status": "queued",
        "privacy_mode": "ephemeral-ram-only",
    }


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    job = _video_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or session purged")
    _touch_session(job["session_id"])
    return JSONResponse(
        content={
            "job_id": job["job_id"],
            "session_id": job["session_id"],
            "status": job["status"],
            "progress": job["progress"],
            "message": job["message"],
            "result": job["result"],
            "error": job["error"],
        },
        headers={"Cache-Control": "no-store"},
    )
