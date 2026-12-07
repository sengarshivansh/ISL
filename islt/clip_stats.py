"""
Per-clip statistics of the test split, for the natural-signing-rate analysis.

    python -m islt.clip_stats --config configs/isign_base.yaml --out runs_v2/clip_stats_test.tsv

Writes one row per test clip: uid, frames (at 10 fps), seconds, words in the reference,
seconds per word, frames in which at least one hand is detected, and mean wrist speed
(shoulder widths per second). CPU only; a few minutes.
"""
from __future__ import annotations

import argparse

import numpy as np

from .features import L_SHOULDER, R_SHOULDER, split_raw
from .train import build_data, load_config


def wrist_speed(raw: np.ndarray, fps: float = 10.0) -> tuple[float, int]:
    pose, _, lh, rh = split_raw(raw)
    width = np.linalg.norm(pose[:, L_SHOULDER, :2] - pose[:, R_SHOULDER, :2], axis=-1)
    width = np.where(width > 1e-3, width, np.nan)
    speeds, hand_frames = [], 0
    for h in (lh, rh):
        present = np.abs(h).sum((1, 2)) > 0
        hand_frames = max(hand_frames, int(present.sum()))
        c = h[:, :, :2].mean(1)
        ok = present[1:] & present[:-1]
        d = np.linalg.norm(c[1:] - c[:-1], axis=-1) / width[1:]
        if ok.any():
            speeds.append(np.nanmean(d[ok]) * fps)
    return (float(np.nanmax(speeds)) if speeds else float("nan")), hand_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    cfg = load_config(a.config)
    splits, get_raw = build_data(cfg)
    with open(a.out, "w") as f:
        f.write("uid\tframes\tseconds\twords\tsec_per_word\thand_frames\twrist_speed\n")
        for uid, text in splits[a.split]:
            raw = np.asarray(get_raw(uid), dtype=np.float32)
            n, words = len(raw), max(len(text.split()), 1)
            sp, hf = wrist_speed(raw) if n > 1 else (float("nan"), 0)
            f.write(f"{uid}\t{n}\t{n / 10:.1f}\t{words}\t{n / 10 / words:.3f}\t{hf}\t{sp:.4f}\n")
    print("wrote", a.out, len(splits[a.split]), "clips", flush=True)


if __name__ == "__main__":
    main()
