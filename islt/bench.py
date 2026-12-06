"""
Speed of the full live pipeline on this machine (default: CPU).

    python -m islt.bench --video some_signing.mp4 \
        --checkpoint runs/runs_v2/F_mouth_brows_head/best.pt \
        --boundary runs/runs_v2/boundary/boundary.pt

Measures, per 10 fps model frame: MediaPipe Holistic and the learned boundary
detector; per sentence: the translator (beam 4). Sentences are cut from the
video's keypoints in fixed lengths so the translator timing does not depend on
what the boundary detector happens to find in the clip.
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np


def stats(ms):
    a = np.asarray(ms, float)
    return {"mean_ms": round(float(a.mean()), 1), "p95_ms": round(float(np.percentile(a, 95)), 1), "n": len(a)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--boundary", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = default)")
    ap.add_argument("--max_frames", type=int, default=300)
    ap.add_argument("--sent_lens", default="30,50,80", help="sentence lengths in 10 fps frames")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import cv2
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    from .boundary import LearnedSegmenter
    from .holistic import HolisticExtractor
    from .stream import Translator

    # 1) MediaPipe on frames sampled at 10 fps
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step, nxt, i = max(fps / 10.0, 1.0), 0.0, 0
    ext = HolisticExtractor()
    mp_ms, frames = [], []
    while len(frames) < a.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= nxt:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            frames.append(ext(rgb, int(i * 1000 / fps)))
            mp_ms.append((time.perf_counter() - t0) * 1000)
            nxt += step
        i += 1
    cap.release()
    ext.close()
    kp = np.stack(frames).astype(np.float32)
    detected = float((np.abs(kp[:, :99]).sum(1) > 0).mean())  # share of frames with a body found

    # 2) boundary detector, frame by frame
    seg = LearnedSegmenter(a.boundary, device=a.device)
    b_ms = []
    for f in kp:
        t0 = time.perf_counter()
        seg.push(f)
        b_ms.append((time.perf_counter() - t0) * 1000)

    # 3) translator on fixed-length sentences
    tr = Translator(a.checkpoint, device=torch.device(a.device))
    tr.translate(kp[:20])  # warm-up
    tr_ms = {}
    for L in [int(x) for x in a.sent_lens.split(",")]:
        L = min(L, len(kp))
        runs = [tr.translate(kp[s:s + L])[1] for s in range(0, max(len(kp) - L, 1), max(L // 2, 1))][:8]
        tr_ms[f"{L}_frames"] = stats(runs)

    per_frame = np.mean(mp_ms) + np.mean(b_ms)
    res = {
        "machine": f"{platform.machine()} {platform.processor()} {platform.platform()}",
        "device": a.device, "torch_threads": torch.get_num_threads(),
        "frames": len(kp), "body_detected_share": round(detected, 3),
        "mediapipe_per_frame": stats(mp_ms),
        "boundary_per_frame": stats(b_ms),
        "translator_per_sentence": tr_ms,
        "per_frame_ms_total": round(float(per_frame), 1),
        "max_fps_keypoints_plus_boundary": round(1000.0 / per_frame, 1),
    }
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
