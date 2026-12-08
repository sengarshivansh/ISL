"""
Does the face help more on clips that are signed fast *naturally* (no replay speed-up)?

Splits the test clips into terciles of a signing-rate proxy from islt.clip_stats
(seconds per reference word, or mean wrist speed) and, inside each tercile, compares the
face models with the body+hands baseline on the normal-speed predictions.

Every comparison is seed-averaged: each bootstrap round draws one resample of the tercile's
sentences and computes mean corpus BLEU-4 / chrF over the face seeds minus the mean over the
baseline seeds. "Interaction" is the face gain in the fastest tercile minus the gain in the
slowest (independent resamples of the two terciles).

    python -m islt.natural_speed runs/runs_v2 [--n 1000]

Writes natural_speed.json in the runs folder.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .significance import read, score, sentence_stats

GROUPS = {
    "B0": ["B0_body_hands", "B0_seed2", "B0_seed3"],
    "FaST": ["FaST", "FaST_seed2", "FaST_seed3"],
    "F-MBH": ["F_mouth_brows_head", "F_mouth_brows_head_seed2", "F_mouth_brows_head_seed3"],
}
# rate proxies: (column, True if a larger value means faster signing)
PROXIES = {"sec_per_word": False, "wrist_speed": True}


def load_stats(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return {r["uid"]: {k: float(r[k]) for k in r if k != "uid"} for r in rows}


def bucket_scores(stats, idx):
    """Mean BLEU-4 and chrF over the seeds of one group on sentence indices idx."""
    s = np.array([score(st, idx) for st in stats])
    return s.mean(0), s


def analyse(runs: Path, speed="1.0", n=1000, seed=0):
    clip = load_stats(runs / "clip_stats_test.tsv")
    preds = {g: [read(runs / r / f"predictions_speed{speed}.tsv") for r in rs] for g, rs in GROUPS.items()}
    uids = sorted(set.intersection(*(set(p) for ps in preds.values() for p in ps)) & set(clip))
    refs = [preds["B0"][0][u][0] for u in uids]
    st = {g: [sentence_stats(refs, [p[u][1] for u in uids]) for p in ps] for g, ps in preds.items()}
    rng = np.random.default_rng(seed)
    out = {"speed": speed, "n_sentences": len(uids), "n_rounds": n, "proxies": {}}

    for proxy, larger_is_faster in PROXIES.items():
        v = np.array([clip[u][proxy] for u in uids])
        ok = np.isfinite(v)
        fast_key = v if larger_is_faster else -v                # larger = faster
        cuts = np.nanpercentile(fast_key[ok], [100 / 3, 200 / 3])
        tercile = np.where(~ok, -1, np.digitize(fast_key, cuts))  # 0 slow, 1 mid, 2 fast
        res = {"cuts_raw": [float(np.nanpercentile(v[ok], q)) for q in (100 / 3, 200 / 3)], "terciles": {}}
        boots = {}
        for t, name in enumerate(("slow", "middle", "fast")):
            idx = np.flatnonzero(tercile == t)
            row = {"n": int(len(idx)), "median_" + proxy: float(np.median(v[idx])),
                   "median_seconds": float(np.median([clip[uids[i]]["seconds"] for i in idx])),
                   "median_words": float(np.median([clip[uids[i]]["words"] for i in idx]))}
            for g in GROUPS:
                m, per_seed = bucket_scores(st[g], idx)
                row[g] = {"bleu4_mean": round(float(m[0]), 2), "bleu4_std": round(float(per_seed[:, 0].std(ddof=1)), 2),
                          "chrf_mean": round(float(m[1]), 2), "chrf_std": round(float(per_seed[:, 1].std(ddof=1)), 2)}
            draws = {g: [] for g in GROUPS}
            for _ in range(n):
                r = idx[rng.integers(0, len(idx), len(idx))]
                for g in GROUPS:
                    draws[g].append(bucket_scores(st[g], r)[0])
            draws = {g: np.array(d) for g, d in draws.items()}
            for g in ("FaST", "F-MBH"):
                d = draws[g] - draws["B0"]
                row[f"{g}_minus_B0"] = {
                    k: {"delta": round(float(row[g][f"{k}_mean"] - row["B0"][f"{k}_mean"]), 2),
                        "ci95": [round(float(x), 2) for x in np.percentile(d[:, j], [2.5, 97.5])],
                        "p_value": round(float((d[:, j] <= 0).mean()), 4)}
                    for j, k in enumerate(("bleu4", "chrf"))}
                boots[(name, g)] = d
            res["terciles"][name] = row
        for g in ("FaST", "F-MBH"):
            inter = boots[("fast", g)] - boots[("slow", g)]
            res[f"interaction_{g}"] = {
                k: {"fast_gain_minus_slow_gain": round(float(res["terciles"]["fast"][f"{g}_minus_B0"][k]["delta"]
                                                             - res["terciles"]["slow"][f"{g}_minus_B0"][k]["delta"]), 2),
                    "ci95": [round(float(x), 2) for x in np.percentile(inter[:, j], [2.5, 97.5])],
                    "p_value": round(float((inter[:, j] <= 0).mean()), 4)}
                for j, k in enumerate(("bleu4", "chrf"))}
        out["proxies"][proxy] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--speed", default="1.0")
    a = ap.parse_args()
    runs = Path(a.runs)
    out = analyse(runs, a.speed, a.n)
    path = runs / ("natural_speed.json" if a.speed == "1.0" else f"natural_speed_{a.speed}.json")
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
