"""
FaST-ISL live camera demo.

    .venv/bin/python -m app.server            # then open http://localhost:8000
    ./scripts/demo.sh                         # this demo + the replay demo together

Defaults (override with environment variables):
    ISL_CHECKPOINT  runs/runs_v2/F_mouth_brows_head/best.pt   final face model (F-MBH)
    ISL_BOUNDARY    runs/runs_v2/boundary/boundary.pt         learned sentence-boundary detector
If a file is missing the app still runs: without a checkpoint it only tracks and detects sentences.

The reliable part, live, is tracking + sentence detection. Translation of a new signer in a new room
is experimental (the model only saw iSign's news-style signers), so it is OFF until switched on.

WebSocket /ws
  client -> server: binary = 8-byte little-endian float64 timestamp (s) + JPEG bytes
                    text   = JSON {"translate": bool} and/or {"reset": true}
  server -> client: {"type": "frame", "landmarks": {...} (camera image units),
                     "model": {...} (square units, what the model reads), "parts": {...},
                     "signing": bool, "energy": float, "track_ms": float}
                    {"type": "translating"}
                    {"type": "caption", "text": str, "latency_ms": float, "duration_s": float,
                     "translated": bool}
POST /api/video (multipart file) -> {"frames", "sentences": [{"start_s", "end_s", "text", "latency_ms"}]}
"""
from __future__ import annotations

import asyncio
import json
import os
import struct
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from islt.features import FACE_REGIONS
from islt.holistic import HolisticExtractor, vector_to_draw, video_to_keypoints
from islt.stream import Segment, Segmenter, SegmenterConfig, frame_energy, segment_stream

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).parent / "static"


def _default(env: str, rel: str) -> Path | None:
    p = Path(os.environ.get(env, ROOT / rel))
    return p if p.exists() else None


CHECKPOINT = _default("ISL_CHECKPOINT", "runs/runs_v2/F_mouth_brows_head/best.pt")
BOUNDARY = _default("ISL_BOUNDARY", "runs/runs_v2/boundary/boundary.pt")
FPS = 10.0
REPLAY_PORT = int(os.environ.get("REPLAY_PORT", 8001))

app = FastAPI(title="FaST-ISL live")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
_translator = None
_model_lock = asyncio.Lock()


def make_segmenter():
    """Learned boundary detector if available (robust to fast signing and no pauses),
    otherwise the pause-based rule."""
    if BOUNDARY:
        from islt.boundary import LearnedSegmenter
        return LearnedSegmenter(str(BOUNDARY), fps=FPS)
    return Segmenter(SegmenterConfig(fps=FPS))


def translator():
    global _translator
    if _translator is None and CHECKPOINT:
        from islt.stream import Translator
        _translator = Translator(str(CHECKPOINT), device="cpu")
    return _translator


async def translate(clip: np.ndarray) -> tuple[str, float, bool]:
    tr = translator()
    if tr is None:
        return "", 0.0, False
    async with _model_lock:  # one model call at a time
        text, ms = await asyncio.to_thread(tr.translate, clip)
    return text, ms, True


@app.on_event("startup")
async def warm_up():
    """Load the model and MediaPipe before the first sentence, so nobody waits on stage."""
    def load():
        translator()
        HolisticExtractor().close()
        make_segmenter()
    await asyncio.to_thread(load)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    return {"model_loaded": CHECKPOINT is not None,
            "model": "FaST-ISL F-MBH (+ mouth, eyebrows, head)" if CHECKPOINT else None,
            "segmenter": "learned" if BOUNDARY else "pause", "fps": FPS, "replay_port": REPLAY_PORT,
            "face_used": sorted(set(FACE_REGIONS["mouth"]) | set(FACE_REGIONS["eyebrows"]))}


def looks_like_signing(clip: np.ndarray, moving_frac: float = 0.25, mean_motion: float = 0.03) -> bool:
    """Live only: the learned detector also cuts rest periods (someone sitting with small movements).
    Keep a segment only if the hands really move: at least 25% of frames with hand motion above
    0.04 shoulder widths per frame, and mean motion >= 0.03. On the 41 iSign demo test clips
    (real signing) the median moving fraction is 0.91; two rest periods in a 40 s laptop recording
    score 0.10 and 0.25 with mean motion 0.017 and 0.026."""
    if len(clip) < 2:
        return False
    e = np.array([frame_energy(clip[i - 1], clip[i])[0] for i in range(1, len(clip))])
    return bool((e > 0.04).mean() >= moving_frac and e.mean() >= mean_motion)


def parts(vec: np.ndarray) -> dict[str, bool]:
    return {"body": bool(np.abs(vec[:132]).sum() > 0), "face": bool(np.abs(vec[132:588]).sum() > 0),
            "left_hand": bool(np.abs(vec[588:651]).sum() > 0), "right_hand": bool(np.abs(vec[651:]).sum() > 0)}


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    extractor = await asyncio.to_thread(HolisticExtractor)
    seg = await asyncio.to_thread(make_segmenter)
    t0, prev, motion = None, None, 0.0
    do_translate = False
    try:
        while True:
            msg = await sock.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                try:
                    cmd = json.loads(msg["text"])
                except ValueError:
                    continue
                if "translate" in cmd:
                    do_translate = bool(cmd["translate"])
                if cmd.get("reset"):
                    seg.reset()
                    t0, prev = None, None
                continue
            data = msg.get("bytes")
            if not data or len(data) < 9:
                continue
            ts = struct.unpack("<d", data[:8])[0]
            t0 = ts if t0 is None else t0
            img = cv2.imdecode(np.frombuffer(data[8:], np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            tk = time.perf_counter()
            vec = await asyncio.to_thread(extractor, rgb, int((ts - t0) * 1000))
            track_ms = (time.perf_counter() - tk) * 1000
            done = await asyncio.to_thread(seg.push, vec, ts - t0)
            e, up = frame_energy(prev, vec)
            prev = vec
            motion = 0.6 * motion + 0.4 * e  # for the on-screen signing indicator only
            await sock.send_json({"type": "frame", "landmarks": vector_to_draw(vec, y_scale=w / h),
                                  "model": vector_to_draw(vec), "parts": parts(vec),
                                  "signing": bool(up and motion > 0.03), "energy": round(float(motion), 4),
                                  "track_ms": round(track_ms, 1)})
            for s in done:
                if not looks_like_signing(s.clip):
                    continue
                dur = round(len(s.clip) / FPS, 1)
                if do_translate and CHECKPOINT:
                    await sock.send_json({"type": "translating"})
                    text, ms, ok = await translate(s.clip)
                else:
                    text, ms, ok = "", 0.0, False
                await sock.send_json({"type": "caption", "text": text, "latency_ms": round(ms),
                                      "duration_s": dur, "translated": ok})
    except WebSocketDisconnect:
        pass
    finally:
        extractor.close()


@app.post("/api/video")
async def video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    try:
        t0 = time.perf_counter()
        kps = await asyncio.to_thread(video_to_keypoints, path, FPS)
        segs = segment_stream(kps, SegmenterConfig(fps=FPS), make_segmenter() if BOUNDARY else None)
        hands_seen = (np.abs(kps[:, 588:]).sum(1) > 0).mean() if len(kps) else 0.0
        if not segs and len(kps) >= FPS and hands_seen > 0.2:  # one pre-cut sentence clip
            segs = [Segment(kps, 0, len(kps))]
        out = []
        for s in segs:
            text, ms, ok = await translate(s.clip)
            out.append({"start_s": round(s.start / FPS, 1), "end_s": round(s.end / FPS, 1),
                        "text": text, "latency_ms": round(ms), "translated": ok})
        return JSONResponse({"frames": len(kps), "sentences": out,
                             "total_s": round(time.perf_counter() - t0, 1)})
    finally:
        os.unlink(path)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
