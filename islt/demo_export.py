"""
Export the keypoints of the demo clips (configs/demo_clips.json) into one small file,
so the replay demo runs on a laptop without the 170 GB iSign pose archive.

    python -m islt.demo_export --shards /kaggle/input/.../isign_pose_keypoints \
        --clips configs/demo_clips.json --out /kaggle/working/demo/demo_clips.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def wanted_uids(clips_path: str) -> list[str]:
    j = json.loads(Path(clips_path).read_text())
    uids = [u for g in j["groups"] for u in g["uids"]] + [u for s in j["streams"] for u in s["uids"]]
    return list(dict.fromkeys(uids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--clips", default="configs/demo_clips.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    need = set(wanted_uids(args.clips))
    found: dict[str, np.ndarray] = {}
    files = sorted(Path(args.shards).glob("shard_*.npz"))
    for f in files:
        with np.load(f) as z:
            for uid in need.intersection(z.files):
                found[uid] = z[uid].astype(np.float16)
        if len(found) == len(need):
            break
    missing = sorted(need - found.keys())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **found)
    print(f"{len(found)} clips, {sum(len(v) for v in found.values())} frames -> {args.out}")
    if missing:
        raise SystemExit(f"missing clips: {missing}")


if __name__ == "__main__":
    main()
