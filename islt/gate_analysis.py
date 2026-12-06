"""
When does the face gate open?

For a trained gated model, run the encoder over the test set and record the gate
g_t (per frame, per channel; h_t = m_t + g_t * f_t). Reports:

* mean gate per clip, grouped by the reference sentence type
  (question / negation / other), with bootstrap 95% CIs of the difference to "other";
* within-clip correlation between the per-frame gate and the motion of the face,
  the head and (as a control) the hands;
* the same at 2x replay speed.

    python -m islt.gate_analysis --config configs/isign_base.yaml \
        --checkpoint runs_v2/F_mouth_brows_head/best.pt [--speeds 1.0 2.0] [--limit 0]

Writes gate_analysis.json next to the checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import SignDataset, make_collate, nonmanual_tags
from .model import load_tokenizer
from .train import build_data, load_config, load_model, pick_device, to_device


def boot_diff(a, b, n=2000, seed=0):
    """Mean(a) - mean(b) with a bootstrap 95% CI and a one-sided p (share of resamples <= 0)."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    d = np.array([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)])
    return {"delta": float(a.mean() - b.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_le_0": float((d <= 0).mean())}


def motion(x, m):
    """Per-frame motion magnitude (B, T) of a stream (B, T, D); 0 on the first and padded frames."""
    v = torch.zeros_like(x)
    v[:, 1:] = x[:, 1:] - x[:, :-1]
    e = v.norm(dim=-1)
    e[:, 0] = 0
    return e * m


def corr(a, b):
    if a.std() < 1e-8 or b.std() < 1e-8:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def analyse(model, items, get_raw, tok, cfg, device, speed):
    enc = model.encoder
    if not getattr(enc, "cfg", None) or enc.cfg.fusion != "gate" or not enc.cfg.use_face:
        raise SystemExit("this checkpoint has no face gate")
    ds = SignDataset(items, get_raw, speed=speed, max_frames=cfg["data"]["max_frames"])
    dl = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=make_collate(tok), num_workers=0)
    clip_gate, kinds, r_face, r_head, r_hands, open_share = [], [], [], [], [], []
    clip_vecs = []                                          # per-clip mean gate per channel
    with torch.no_grad():
        for batch in dl:
            b = to_device(batch, device)
            enc(b)
            g = enc.last_gate.float()                       # (B, T, d)
            m = b["mask"].float()                           # (B, T)
            gf = g.mean(-1)                                 # per-frame mean over channels
            face = b["face"].index_select(-1, enc.face_cols)
            mf, mh, mhd = motion(face, m), motion(b["head"], m), motion(b["hands"], m)
            clip_vecs.append(((g * m[..., None]).sum(1) / m.sum(1, keepdim=True)).cpu().numpy())
            for i, text in enumerate(batch["text"]):
                L = int(m[i].sum())
                gi = gf[i, :L].cpu().numpy()
                clip_gate.append(float(gi.mean()))
                open_share.append(float((g[i, :L] > 0.5).float().mean()))
                t = nonmanual_tags(text)
                kinds.append("question" if t["question"] else "negation" if t["negation"] else "other")
                if L >= 5:
                    for store, mo in ((r_face, mf), (r_head, mh), (r_hands, mhd)):
                        c = corr(gi[1:], mo[i, 1:L].cpu().numpy())
                        if c is not None:
                            store.append(c)
    clip_gate, kinds = np.array(clip_gate), np.array(kinds)
    groups = {k: clip_gate[kinds == k] for k in ("question", "negation", "other")}
    cv = np.concatenate(clip_vecs)                          # (N, d)
    ch = cv.mean(0)
    adaptive = (ch > 0.05) & (ch < 0.95)                    # channels that are neither always shut nor always open
    ad = cv[:, adaptive].mean(1) if adaptive.any() else clip_gate
    ad_groups = {k: ad[kinds == k] for k in ("question", "negation", "other")}

    def channel_t(k):
        a, b = cv[kinds == k], cv[kinds == "other"]
        if len(a) < 2:
            return None
        t = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b) + 1e-12)
        return {"n_channels_t_gt_3": int((t > 3).sum()), "n_channels_t_lt_-3": int((t < -3).sum()),
                "max_t": float(t.max()), "min_t": float(t.min())}
    return {
        "n_clips": len(clip_gate),
        "mean_gate": float(clip_gate.mean()),
        "share_channels_open_gt_0.5": float(np.mean(open_share)),
        "channel_mean_gate": {"min": float(ch.min()), "median": float(np.median(ch)), "max": float(ch.max()),
                              "n_channels_mean_gt_0.5": int((ch > 0.5).sum()), "n_channels": len(ch)},
        "by_type": {k: {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None,
                        "std": float(v.std()) if len(v) else None} for k, v in groups.items()},
        "question_minus_other": boot_diff(groups["question"], groups["other"]),
        "negation_minus_other": boot_diff(groups["negation"], groups["other"]),
        "n_adaptive_channels": int(adaptive.sum()),
        "adaptive_by_type": {k: {"mean": float(v.mean()) if len(v) else None} for k, v in ad_groups.items()},
        "adaptive_question_minus_other": boot_diff(ad_groups["question"], ad_groups["other"]),
        "adaptive_negation_minus_other": boot_diff(ad_groups["negation"], ad_groups["other"]),
        "per_channel_question_vs_other": channel_t("question"),
        "per_channel_negation_vs_other": channel_t("negation"),
        "corr_gate_vs_motion": {k: {"mean_r": float(np.mean(v)), "n": len(v)}
                                for k, v in (("face", r_face), ("head", r_head), ("hands", r_hands))},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--speeds", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--limit", type=int, default=0, help="only the first N test clips (0 = all)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = torch.device(a.device) if a.device else pick_device()
    cfg = load_config(a.config)
    splits, get_raw = build_data(cfg)
    items = splits["test"][: a.limit] if a.limit else splits["test"]
    model, _ = load_model(a.checkpoint, device)
    tok = load_tokenizer()
    out = {f"speed_{s}": analyse(model, items, get_raw, tok, cfg, device, s) for s in a.speeds}
    path = Path(a.checkpoint).with_name("gate_analysis.json")
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
