"""FastAPI server for Kinesia web UI.

Endpoints:
  POST /api/upload          - upload video, returns session info
  POST /api/control/{sid}   - control playback / settings
  GET  /api/export/{sid}    - download CSV/JSON biomechanics data
  WS   /ws/stream/{sid}     - WebSocket streaming: video + 3D pose + field map + biomechanics
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from biomechanics import BiomechanicsEngine
from calibration import auto_calibrate, load_calibration
from detector import build_backend
from field import FieldMapper, FieldPos
from fields import get_sport
from pose import PoseAnalyzer
from pose3d import Pose3DVisualizer
from segmenter import get_segmenter
from tracker import Tracker


@dataclass
class Session:
    session_id: str
    video_path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_s: float
    playing: bool = True
    sport: str = "tennis"
    perspective: float = 0.18
    v_crop: float = 0.15
    threshold: float = 0.35
    no_pose: bool = False
    variant: str = "nano"
    enable_3d: bool = True
    enable_sam3: bool = False
    body_mass_kg: float = 75.0
    backend: Optional[object] = None
    pose_analyzer: Optional[PoseAnalyzer] = None
    pose3d: Optional[Pose3DVisualizer] = None
    bio: Optional[BiomechanicsEngine] = None
    tracker: Optional[Tracker] = None
    mapper: Optional[FieldMapper] = None
    cal: Optional[object] = None
    cap: Optional[cv2.VideoCapture] = None
    frame_idx: int = 0


SESSIONS: Dict[str, Session] = {}
TEMP_DIR = tempfile.mkdtemp(prefix="kinesia_")

app = FastAPI(title="Kinesia")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1] or ".mp4"
    path = os.path.join(TEMP_DIR, f"{uuid.uuid4().hex}{ext}")
    with open(path, "wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        os.remove(path)
        return JSONResponse({"error": "Cannot open video"}, status_code=400)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    cap.release()
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = Session(
        session_id=sid, video_path=path, fps=fps, frame_count=fc,
        width=w, height=h, duration_s=fc / fps if fps > 0 else 0,
    )
    return {"session_id": sid, "fps": fps, "frame_count": fc,
            "width": w, "height": h, "duration": fc / fps if fps > 0 else 0}


@app.post("/api/control/{sid}")
async def control(sid: str, body: dict):
    s = SESSIONS.get(sid)
    if not s:
        return JSONResponse({"error": "not found"}, status_code=404)
    for key in ("playing", "sport", "perspective", "v_crop", "threshold",
                "no_pose", "variant", "enable_3d", "enable_sam3", "body_mass_kg"):
        if key in body:
            setattr(s, key, body[key])
            if key in ("sport", "perspective", "v_crop"):
                s.mapper = None
            if key == "variant":
                s.backend = None
    if "seek" in body:
        s.frame_idx = int(float(body["seek"]) * s.fps)
        if s.cap:
            s.cap.set(cv2.CAP_PROP_POS_FRAMES, s.frame_idx)
        s.tracker = None
        s.mapper = None
        s.bio = None
    return {"ok": True}


@app.get("/api/export/{sid}")
async def export(sid: str, format: str = "csv"):
    s = SESSIONS.get(sid)
    if not s or not s.bio:
        return JSONResponse({"error": "no data"}, status_code=404)
    path = os.path.join(TEMP_DIR, f"{sid}_export.{format}")
    if format == "csv":
        s.bio.export_csv(path)
    else:
        s.bio.export_json(path)
    return FileResponse(path, filename=f"kinesia_export.{format}")


def _init_session(s: Session):
    if s.backend is None:
        print(f"[kinesia] loading backend ({s.variant})...")
        s.backend = build_backend(threshold=s.threshold, variant=s.variant)
    if s.pose_analyzer is None and not s.no_pose:
        s.pose_analyzer = PoseAnalyzer()
    if s.pose3d is None and s.enable_3d:
        s.pose3d = Pose3DVisualizer()
    if s.cap is None:
        s.cap = cv2.VideoCapture(s.video_path)
    if s.mapper is None:
        sport = get_sport(s.sport)
        cal = load_calibration(s.sport)
        if not cal:
            cal = auto_calibrate(sport, s.width, s.height,
                                 perspective=s.perspective, v_crop=s.v_crop)
        s.cal = cal
        s.mapper = FieldMapper(sport, calibration=cal)
    if s.tracker is None:
        px_per_m = None
        if s.cal:
            H_inv = np.linalg.inv(s.cal.H)
            det = np.linalg.det(H_inv[:2, :2])
            if abs(det) > 1e-9:
                px_per_m = 1.0 / np.sqrt(abs(det))
        s.tracker = Tracker(fps=s.fps,
                            pixels_per_foot=px_per_m * 0.3048 if px_per_m else None)
    if s.bio is None:
        s.bio = BiomechanicsEngine(fps=s.fps, body_mass_kg=s.body_mass_kg)


def _encode_jpeg(img: np.ndarray, quality: int = 80) -> str:
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode()


COLORS = {"player": (80, 200, 255), "ball": (0, 255, 255), "rim": (255, 0, 255)}
TRACK_COLORS = [
    (80, 200, 255), (255, 180, 80), (180, 255, 120), (255, 120, 200),
    (120, 200, 255), (255, 220, 120), (200, 120, 255), (120, 255, 200),
]


def _tc(tid):
    return TRACK_COLORS[tid % len(TRACK_COLORS)]


def _annotate(frame, tracks, pose, pa, rim_xyxy, sport, fps, cal):
    ann = frame.copy()
    if rim_xyxy:
        x1, y1, x2, y2 = map(int, rim_xyxy)
        cv2.rectangle(ann, (x1, y1), (x2, y2), COLORS["rim"], 2, cv2.LINE_AA)
        cv2.putText(ann, "rim", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, COLORS["rim"], 1, cv2.LINE_AA)
    for tr in tracks:
        if tr.label == "rim":
            continue
        x1, y1, x2, y2 = map(int, tr.xyxy)
        color = _tc(tr.track_id) if tr.label == "player" else COLORS["ball"]
        cv2.rectangle(ann, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f"#{tr.track_id} {tr.label} {tr.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(ann, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(ann, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    if pose and pa:
        ann = pa.draw(ann, pose)
    n_p = sum(1 for t in tracks if t.label == "player")
    n_b = sum(1 for t in tracks if t.label == "ball")
    hud = f"FPS {fps:.0f} | {sport} | P:{n_p} B:{n_b} | {'cal' if cal else 'uncal'}"
    cv2.putText(ann, hud, (10, ann.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(ann, hud, (10, ann.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 255, 180), 1, cv2.LINE_AA)
    return ann


@app.websocket("/ws/stream/{sid}")
async def ws_stream(ws: WebSocket, sid: str):
    s = SESSIONS.get(sid)
    if not s:
        await ws.close(code=4000)
        return
    await ws.accept()
    _init_session(s)
    loop_fps = 0.0
    last_t = time.time()
    seg = get_segmenter() if s.enable_sam3 else None

    try:
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive_text(), timeout=0.001)
                data = json.loads(msg)
                for key in ("playing", "sport", "perspective", "v_crop",
                            "threshold", "no_pose", "enable_3d", "enable_sam3"):
                    if key in data:
                        setattr(s, key, data[key])
                        if key in ("sport", "perspective", "v_crop"):
                            s.mapper = None
                            _init_session(s)
                if "seek" in data:
                    s.frame_idx = int(float(data["seek"]) * s.fps)
                    s.cap.set(cv2.CAP_PROP_POS_FRAMES, s.frame_idx)
                    s.tracker = None
                    s.mapper = None
                    s.bio = None
                    _init_session(s)
            except asyncio.TimeoutError:
                pass

            if not s.playing:
                await asyncio.sleep(0.05)
                continue

            ok, frame = s.cap.read()
            if not ok:
                s.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                s.frame_idx = 0
                s.tracker = None
                s.mapper = None
                s.bio = None
                _init_session(s)
                continue

            t_s = s.frame_idx / s.fps
            try:
                dets = s.backend.detect(frame)
            except Exception:
                dets = []
            tracks = s.tracker.update(dets, t_s)

            positions = []
            for tr in tracks:
                if tr.label == "rim":
                    continue
                fxy = s.mapper.frame_to_field(tr.feet)
                mxy = s.mapper.field_to_map(fxy)
                positions.append(FieldPos(tr.track_id, fxy, mxy,
                                          is_ball=(tr.label == "ball")))
            s.mapper.update(positions)

            rim_xyxy = None
            if s.sport == "basketball":
                rim = next((t for t in tracks if t.label == "rim"), None)
                if rim:
                    rim_xyxy = rim.xyxy

            pose = s.pose_analyzer.process(frame) if s.pose_analyzer else None
            bio_report = s.bio.update(pose, t_s) if s.bio else None

            # 3D pose render
            pose3d_img = None
            if s.pose3d and s.enable_3d:
                pose3d_img = s.pose3d.render(pose)

            # SAM3 segmentation (if enabled and available)
            if seg and seg.is_available() and pose:
                boxes = []
                for tr in tracks:
                    if tr.label == "player":
                        boxes.append(tr.xyxy)
                if boxes:
                    masks = seg.segment_frame(frame, boxes=boxes)
                    for i, mask in enumerate(masks):
                        if i < len(boxes):
                            frame = seg.draw_mask(frame, mask, _tc(i))

            s.frame_idx += 1

            now = time.time()
            dt = now - last_t
            last_t = now
            if dt > 0:
                loop_fps = 0.3 * loop_fps + 0.7 * (1.0 / dt)

            ann = _annotate(frame, tracks, pose, s.pose_analyzer,
                            rim_xyxy, s.sport, loop_fps, s.cal is not None)
            map_img = s.mapper.render(positions)

            # Scale for streaming
            max_w = 960
            if ann.shape[1] > max_w:
                sc = max_w / ann.shape[1]
                ann = cv2.resize(ann, None, fx=sc, fy=sc,
                                 interpolation=cv2.INTER_AREA)
            map_max = 480
            if map_img.shape[1] > map_max:
                ms = map_max / map_img.shape[1]
                map_img = cv2.resize(map_img, None, fx=ms, fy=ms,
                                     interpolation=cv2.INTER_NEAREST)

            payload = {
                "frame": _encode_jpeg(ann),
                "map": _encode_jpeg(map_img),
                "pose3d": _encode_jpeg(pose3d_img) if pose3d_img is not None else None,
                "bio": bio_report.to_dict() if bio_report else None,
                "position": round(s.frame_idx / s.fps, 2),
                "duration": s.duration_s,
                "fps": round(loop_fps, 1),
                "sam3_available": seg.is_available() if seg else False,
            }
            await ws.send_text(json.dumps(payload))
            await asyncio.sleep(0.001)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[kinesia] ws error: {e}")
    finally:
        pass


@app.on_event("shutdown")
def shutdown():
    for s in SESSIONS.values():
        if s.cap:
            s.cap.release()
        if s.pose_analyzer:
            s.pose_analyzer.close()
    for f in os.listdir(TEMP_DIR):
        try:
            os.remove(os.path.join(TEMP_DIR, f))
        except OSError:
            pass


BUILD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "dist")
if os.path.isdir(BUILD_DIR):
    app.mount("/", StaticFiles(directory=BUILD_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
