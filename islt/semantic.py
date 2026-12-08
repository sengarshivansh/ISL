"""
Meaning-based scores for the prediction files: BERTScore F1 (roberta-large, rescaled with the
official baseline, so 0 is roughly "unrelated" and 100 "identical").

Per-sentence scores are cached next to each predictions file (bertscore_speed{s}.json), so adding a
run later only scores the new files. Paired bootstrap of the mean sentence score compares systems.

    python -m islt.semantic runs/runs_v2 --runs B0_body_hands F_mouth_brows_head ... [--speeds 1.0 2.0]
    python -m islt.semantic runs/runs_v2 --compare B0_body_hands F_mouth_brows_head --speeds 1.0 2.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .significance import read


def score_file(run_dir: Path, speed: str, device=None, batch_size=64):
    out = run_dir / f"bertscore_speed{speed}.json"
    if out.exists():
        return json.loads(out.read_text())
    from bert_score import score
    p = read(run_dir / f"predictions_speed{speed}.tsv")
    uids = sorted(p)
    hyps = [p[u][1] or "." for u in uids]
    refs = [p[u][0] or "." for u in uids]
    _, _, f1 = score(hyps, refs, lang="en", model_type="roberta-large", rescale_with_baseline=True,
                     batch_size=batch_size, device=device, verbose=False)
    res = {"model": "roberta-large (rescaled)", "uids": uids, "f1": [round(float(x) * 100, 3) for x in f1]}
    out.write_text(json.dumps(res))
    return res


def compare(runs: Path, a: str, b: str, speed: str, n=1000, seed=0):
    sa, sb = json.loads((runs / a / f"bertscore_speed{speed}.json").read_text()), \
        json.loads((runs / b / f"bertscore_speed{speed}.json").read_text())
    da, db = dict(zip(sa["uids"], sa["f1"])), dict(zip(sb["uids"], sb["f1"]))
    u = sorted(set(da) & set(db))
    x, y = np.array([da[k] for k in u]), np.array([db[k] for k in u])
    rng = np.random.default_rng(seed)
    d = np.array([(y[i] - x[i]).mean() for i in (rng.integers(0, len(u), len(u)) for _ in range(n))])
    return {"A": round(float(x.mean()), 2), "B": round(float(y.mean()), 2), "delta": round(float((y - x).mean()), 2),
            "ci95": [round(float(v), 2) for v in np.percentile(d, [2.5, 97.5])], "p_value": round(float((d <= 0).mean()), 4),
            "n": len(u)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--runs", dest="names", nargs="*", default=[])
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--speeds", nargs="+", default=["1.0", "2.0"])
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    runs = Path(a.runs)
    for name in a.names:
        for s in a.speeds:
            r = score_file(runs / name, s, a.device)
            print(f"{name} x{s}: BERTScore F1 {np.mean(r['f1']):.2f} (n={len(r['f1'])})", flush=True)
    if a.compare:
        for s in a.speeds:
            print(s, json.dumps(compare(runs, *a.compare, s)))


if __name__ == "__main__":
    main()
