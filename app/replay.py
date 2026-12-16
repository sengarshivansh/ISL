"""
FaST-ISL replay demo: real test clips, real trained models, run live on the laptop.

    .venv/bin/python -m app.replay          # then open http://localhost:8001

Needs (all local, none pushed to GitHub):
    demo/data/demo_clips.npz                 keypoints of the demo clips   (kaggle/3_demo_export.ipynb)
    demo/data/B0_body_hands_best.pt          baseline model (no face)      (same notebook)
    runs/runs_v2/F_mouth_brows_head/best.pt  final face model (F-MBH)
    runs/runs_v2/boundary/boundary.pt        learned sentence-boundary detector
    runs/runs_v2/*                           logs, results and saved predictions ("Behind the scenes" tab)

Tab 1 "Live demo": pick a test clip, replay its keypoints at 1x or 2x, translate it with both models now,
and compare with the reference sentence and with the prediction saved during the Kaggle evaluation.
Tab 2 "Continuous signing": several consecutive sentences joined into one stream, cut by the learned
boundary detector, every piece translated.
Tab 3 "Behind the scenes": training curves, GPU hours, results of every run, significance tests, a live
re-check of a reported score from the saved predictions, and the commit history.
"""
from __future__ import annotations

import asyncio
import csv
import json
import os
import random
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import sacrebleu
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from islt.data import nonmanual_tags
from islt.features import resample_speed
from islt.holistic import vector_to_draw

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / os.environ.get("ISL_RUNS", "runs/runs_v2")
DATA = ROOT / "demo" / "data"
CLIPS_NPZ = Path(os.environ.get("ISL_DEMO_CLIPS", DATA / "demo_clips.npz"))
CLIPS_JSON = ROOT / "configs" / "demo_clips.json"
MODELS = {  # key -> (label, checkpoint, run folder with the saved test predictions)
    "b0": ("Baseline B0 (hands + body, no face)",
           Path(os.environ.get("ISL_B0", DATA / "B0_body_hands_best.pt")), "B0_body_hands"),
    "fmbh": ("FaST-ISL F-MBH (+ mouth, eyebrows, head)",
             Path(os.environ.get("ISL_FMBH", RUNS / "F_mouth_brows_head" / "best.pt")), "F_mouth_brows_head"),
}
BOUNDARY = Path(os.environ.get("ISL_BOUNDARY", RUNS / "boundary" / "boundary.pt"))
FPS = 10.0
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="FaST-ISL replay demo")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
_lock = asyncio.Lock()
_translators: dict[str, object] = {}


# ------------------------------------------------------------------ data

@lru_cache(maxsize=1)
def clips() -> dict[str, np.ndarray]:
    if not CLIPS_NPZ.exists():
        return {}
    with np.load(CLIPS_NPZ) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


@lru_cache(maxsize=1)
def catalogue() -> dict:
    return json.loads(CLIPS_JSON.read_text())


@lru_cache(maxsize=8)
def saved_predictions(run: str, speed: float) -> dict[str, tuple[str, str]]:
    p = RUNS / run / f"predictions_speed{speed:.1f}.tsv"
    if not p.exists():
        return {}
    with p.open() as f:
        return {r["uid"]: (r["reference"], r["prediction"])
                for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}


def reference(uid: str) -> str:
    for run in ("F_mouth_brows_head", "B0_body_hands"):
        hit = saved_predictions(run, 1.0).get(uid)
        if hit:
            return hit[0]
    return ""


def translator(key: str):
    if key not in _translators:
        ckpt = MODELS[key][1]
        if not ckpt.exists():
            return None
        from islt.stream import Translator
        _translators[key] = Translator(str(ckpt), device="cpu")
    return _translators[key]


def chrf(hyp: str, ref: str) -> float:
    return round(sacrebleu.sentence_chrf(hyp, [ref]).score, 1)


def draw_frames(x: np.ndarray) -> list[dict]:
    return [vector_to_draw(f) for f in x]


def run_models(x: np.ndarray, ref: str, uid: str | None, speed: float) -> dict:
    out = {}
    for key, (label, _, run) in MODELS.items():
        tr = translator(key)
        saved = saved_predictions(run, speed).get(uid, (None, None))[1] if uid else None
        if tr is None:
            out[key] = {"label": label, "available": False, "saved": saved,
                        "chrf": chrf(saved, ref) if (saved and ref) else None,
                        "negation": nonmanual_tags(saved)["negation"] if saved else False}
            continue
        text, ms = tr.translate(x)
        res = {"label": label, "available": True, "text": text, "ms": round(ms),
               "chrf": chrf(text, ref) if ref else None, "saved": saved,
               "matches_saved": (saved is not None and text.strip() == saved.strip()),
               "negation": nonmanual_tags(text)["negation"]}
        enc = tr.model.encoder
        if key == "fmbh" and enc.last_gate is not None:
            res["gate"] = [round(float(v), 3) for v in enc.last_gate[0].float().mean(-1).cpu().numpy()]
        out[key] = res
    return out


# ------------------------------------------------------------------ pages and live API

@app.on_event("startup")
async def warm_up():
    """Load both models before the first click, so nobody waits during the presentation."""
    def load():
        for key in MODELS:
            translator(key)
        clips()
    await asyncio.to_thread(load)


@app.get("/")
def index():
    return FileResponse(STATIC / "replay.html")


@app.get("/api/status")
def status():
    from islt.features import FACE_REGIONS
    return {"clips": len(clips()), "clips_file": str(CLIPS_NPZ),
            "models": {k: {"label": v[0], "ready": v[1].exists()} for k, v in MODELS.items()},
            "boundary": BOUNDARY.exists(),
            "live_port": int(os.environ.get("LIVE_PORT", 8000)),
            "face_used": sorted(set(FACE_REGIONS["mouth"]) | set(FACE_REGIONS["eyebrows"]))}


@app.get("/api/clips")
def list_clips():
    have = clips()
    groups = []
    for g in catalogue()["groups"]:
        items = []
        for uid in g["uids"]:
            ref = reference(uid)
            n = len(have[uid]) if uid in have else None
            items.append({"uid": uid, "reference": ref, "frames": n,
                          "seconds": round(n / FPS, 1) if n else None, "available": uid in have,
                          "tags": nonmanual_tags(ref)})
        groups.append({**{k: g[k] for k in ("id", "title", "note")}, "clips": items})
    streams = [{"id": s["id"], "title": s["title"], "n": len(s["uids"]),
                "available": all(u in have for u in s["uids"])} for s in catalogue()["streams"]]
    return {"groups": groups, "streams": streams}


@app.get("/api/clip/{uid}")
async def clip(uid: str, speed: float = 1.0):
    if uid not in clips():
        raise HTTPException(404, "clip not in demo_clips.npz")
    if speed not in (1.0, 2.0):
        raise HTTPException(400, "speed must be 1 or 2")
    x = resample_speed(clips()[uid], speed)
    ref = reference(uid)
    async with _lock:
        t0 = time.perf_counter()
        res = await asyncio.to_thread(run_models, x, ref, uid, speed)
        total = (time.perf_counter() - t0) * 1000
    return {"uid": uid, "speed": speed, "reference": ref, "tags": nonmanual_tags(ref),
            "frames": draw_frames(x), "fps": FPS, "models": res, "total_ms": round(total)}


@app.get("/api/stream/{sid}")
async def stream(sid: str, speed: float = 1.0, pause: float = 0.8):
    spec = next((s for s in catalogue()["streams"] if s["id"] == sid), None)
    if spec is None or not all(u in clips() for u in spec["uids"]):
        raise HTTPException(404, "stream clips not available")
    rng = random.Random(0)
    parts, bounds, refs, t = [], [], [], 0
    for uid in spec["uids"]:
        x = clips()[uid]
        parts.append(x)
        bounds.append((t, t + len(x)))
        refs.append(reference(uid))
        t += len(x)
        hold = int(round(pause * FPS * rng.uniform(0.75, 1.25)))
        if hold:
            parts.append(np.repeat(x[-1:], hold, axis=0))
            t += hold
    s = np.concatenate(parts)
    if speed != 1.0:
        s = resample_speed(s, speed)
        bounds = [(int(a / speed), int(b / speed)) for a, b in bounds]

    def work():
        from islt.boundary import LearnedSegmenter
        from islt.stream import segment_stream
        seg = LearnedSegmenter(str(BOUNDARY), fps=FPS) if BOUNDARY.exists() else None
        pieces = segment_stream(s, segmenter=seg)
        out = []
        for p in pieces:
            row = {"start": int(p.start), "end": int(p.end)}
            for key in MODELS:
                tr = translator(key)
                if tr is not None:
                    text, ms = tr.translate(p.clip)
                    row[key] = {"text": text, "ms": round(ms)}
            out.append(row)
        return out, ("learned" if seg else "pause rule")

    async with _lock:
        pieces, kind = await asyncio.to_thread(work)
    hyp = {k: " ".join(p[k]["text"] for p in pieces if k in p) for k in MODELS}
    ref_all = " ".join(refs)
    return {"id": sid, "title": spec["title"], "speed": speed, "segmenter": kind, "fps": FPS,
            "frames": draw_frames(s), "gold": [{"start": int(a), "end": int(b), "text": r} for (a, b), r in zip(bounds, refs)],
            "pieces": pieces, "chrf": {k: chrf(v, ref_all) for k, v in hyp.items() if v},
            "labels": {k: v[0] for k, v in MODELS.items()}}


# ------------------------------------------------------------------ behind the scenes

KEY_RUNS = [  # (folder, short name, what it tests)
    ("B0_body_hands", "B0", "baseline: hands + body, no face"),
    ("B0_seed2", "B0 seed 2", "baseline, second random seed"),
    ("B0_seed3", "B0 seed 3", "baseline, third random seed"),
    ("B1_speedaug", "B1", "baseline + speed training"),
    ("FaST", "FaST", "+ whole face (gated) + speed training"),
    ("FaST_seed2", "FaST seed 2", ""), ("FaST_seed3", "FaST seed 3", ""),
    ("FaST_noaug", "FaST no speed aug.", "face without speed training"),
    ("FaST_concat", "FaST concat", "face joined without the gate"),
    ("F_mouth", "Mouth only", "face region ablation"), ("F_eyes", "Eyes only", ""),
    ("F_eyebrows", "Eyebrows only", ""), ("F_head", "Head only", ""),
    ("F_mouth_brows", "Mouth + eyebrows", ""),
    ("F_mouth_brows_head", "F-MBH (final)", "mouth + eyebrows + head, gated"),
    ("F_mouth_brows_head_seed2", "F-MBH seed 2", ""), ("F_mouth_brows_head_seed3", "F-MBH seed 3", ""),
    ("ISLIM_B0", "B0 on ISLiM split", "other paper's split"), ("ISLIM_B0_seed2", "B0 on ISLiM split, seed 2", ""),
    ("ISLIM_FMBH", "F-MBH on ISLiM split", ""), ("ISLIM_FMBH_seed2", "F-MBH on ISLiM split, seed 2", ""),
]


def read_log(run: str) -> list[dict]:
    p = RUNS / run / "log.jsonl"
    return [json.loads(l) for l in p.open()] if p.exists() else []


@app.get("/api/proof")
def proof():
    runs, total_s, epochs = [], 0.0, 0
    for folder, name, what in KEY_RUNS:
        log = read_log(folder)
        res_p = RUNS / folder / "results.json"
        if not log or not res_p.exists():
            continue
        res = json.loads(res_p.read_text())
        sec = sum(e.get("sec", 0) for e in log)
        total_s += sec
        epochs += len(log)
        runs.append({"folder": folder, "name": name, "what": what, "epochs": len(log), "hours": round(sec / 3600, 1),
                     "bleu4_1x": round(res["speed_1.0"]["all"]["bleu4"], 2),
                     "bleu4_2x": round(res["speed_2.0"]["all"]["bleu4"], 2),
                     "chrf_1x": round(res["speed_1.0"]["all"]["chrf"], 1),
                     "n_test": res["speed_1.0"]["all"]["n"]})
    curves = {}
    for folder in ("B0_body_hands", "F_mouth_brows_head"):
        log = read_log(folder)
        curves[folder] = [{"epoch": e["epoch"] + 1, "loss": round(e["loss"], 3),
                           "val_bleu4": round(e["val_bleu4"], 2), "val_chrf": round(e["val_chrf"], 2)} for e in log]
    sig = []  # one row per (baseline seed, face-model seed, speed) paired bootstrap test on BLEU-4
    p = RUNS / "significance_seeds_3x3.json"
    if p.exists():
        for k, v in json.loads(p.read_text()).items():
            pair, speed = k.split("@")
            a, b = pair.split("->")
            sig.append({"split": "iSign (ours)", "A": a, "B": b, "speed": float(speed),
                        "delta": v["bleu4"]["delta"], "p": v["bleu4"]["p_value"]})
    p = RUNS / "significance_islim_2x2.json"
    if p.exists():
        for speed, rows in json.loads(p.read_text()).items():
            for v in rows:
                sig.append({"split": "ISLiM's split", "A": v["A"], "B": v["B"], "speed": float(speed),
                            "delta": v["bleu4"]["delta"], "p": v["bleu4"]["p_value"]})
    try:
        log = subprocess.run(["git", "log", "--reverse", "--format=%ad\t%h\t%s", "--date=short"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        commits = [dict(zip(("date", "hash", "msg"), l.split("\t", 2))) for l in log]
    except Exception:
        commits = []
    bench = RUNS / "bench_cpu.json"
    return {"runs": runs, "gpu_hours": round(total_s / 3600, 1), "epochs": epochs, "curves": curves,
            "significance": sig, "commits": commits,
            "bench": json.loads(bench.read_text()) if bench.exists() else None}


@app.get("/api/recheck/{run}")
def recheck(run: str, speed: float = 1.0):
    """Recompute BLEU-4 and chrF from the saved prediction file and compare with results.json."""
    if run not in {k[0] for k in KEY_RUNS}:
        raise HTTPException(404, "unknown run")
    rows = saved_predictions(run, speed)
    if not rows:
        raise HTTPException(404, "no saved predictions for this run")
    t0 = time.perf_counter()
    refs = [r for r, _ in rows.values()]
    hyps = [h for _, h in rows.values()]
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    chrf_ = sacrebleu.corpus_chrf(hyps, [refs]).score
    reported = json.loads((RUNS / run / "results.json").read_text())[f"speed_{speed:.1f}"]["all"]
    return {"run": run, "speed": speed, "n": len(rows), "bleu4": round(bleu, 2), "chrf": round(chrf_, 2),
            "reported_bleu4": round(reported["bleu4"], 2), "reported_chrf": round(reported["chrf"], 2),
            "ms": round((time.perf_counter() - t0) * 1000),
            "examples": [{"reference": r, "prediction": h} for r, h in list(rows.values())[:3]]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8001)))
