"""
Paper figures (PDF, IEEE column width) from runs/runs_v2.

    python -m islt.figures runs/runs_v2 --out paper/figs

fig_speed.pdf      BLEU-4 vs replay speed, mean +- std over seeds (B0, full face, F-MBH)
fig_boundary.pdf   sentence-boundary F1: pause rule vs learned detector, per pause length and speed
fig_regions.pdf    facial-region ablation, BLEU-4 at 1x and 2x (seed 42)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# validated categorical slots (light mode); fixed order, never cycled
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL_W = 3.45  # IEEE single column, inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})


def bleu(runs, name, speed):
    return json.loads((runs / name / "results.json").read_text())[f"speed_{speed}"]["all"]["bleu4"]


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def fig_speed(runs, out):
    groups = [("Body + hands (B0), 3 seeds", ["B0_body_hands", "B0_seed2", "B0_seed3"], C1, "o"),
              ("Full face, gated (FaST-ISL), 3 seeds", ["FaST", "FaST_seed2", "FaST_seed3"], C2, "s"),
              ("Mouth + brows + head (F-MBH), 3 seeds", ["F_mouth_brows_head", "F_mouth_brows_head_seed2", "F_mouth_brows_head_seed3"], C3, "^")]
    speeds = ["1.0", "1.5", "2.0"]
    x = np.array([1.0, 1.5, 2.0])
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    for label, names, c, m in groups:
        v = np.array([[bleu(runs, n, s) for s in speeds] for n in names])
        mu, sd = v.mean(0), v.std(0, ddof=1)
        ax.errorbar(x, mu, yerr=sd, color=c, marker=m, markersize=5, linewidth=1.4, capsize=2.5,
                    elinewidth=0.8, label=label, markeredgecolor="white", markeredgewidth=0.6)
        ax.annotate(f"{mu[-1]:.2f}", (x[-1], mu[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    ax.set_xticks(x, ["1$\\times$", "1.5$\\times$", "2$\\times$"])
    ax.set_xlim(0.9, 2.18)
    ax.set_xlabel("Signing speed (test clips replayed faster)")
    ax.set_ylabel("BLEU-4 (mean $\\pm$ std over seeds)")
    style(ax)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper center", ncol=1,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.75))
    fig.savefig(out / "fig_speed.pdf")
    plt.close(fig)


def fig_boundary(runs, out, run="F_mouth_brows_head"):
    pa = json.loads((runs / run / "stream_results.json").read_text())
    le = json.loads((runs / run / "stream_results_learned.json").read_text())
    key = lambda r: (r["pause_s"], r["speed"])  # noqa: E731
    pa, le = {key(r): r["boundary_f1"] for r in pa}, {key(r): r["boundary_f1"] for r in le}
    pauses = [(0.8, "0.8 s pauses"), (0.4, "0.4 s pauses"), (0.0, "no pauses")]
    speeds = [1.0, 1.5, 2.0]
    fig, axes = plt.subplots(1, 3, figsize=(COL_W, 1.95), sharey=True)
    w = 0.38
    for ax, (p, title) in zip(axes, pauses):
        xs = np.arange(len(speeds))
        for off, d, c, lab, hatch in ((-w / 2, pa, C1, "Pause rule", None), (w / 2, le, C2, "Learned detector", None)):
            vals = [d[(p, s)] for s in speeds]
            bars = ax.bar(xs + off, vals, w, color=c, edgecolor="white", linewidth=0.8, label=lab, hatch=hatch)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=5.5, color=INK)
        ax.set_xticks(xs, ["1$\\times$", "1.5$\\times$", "2$\\times$"])
        ax.set_title(title, color=INK)
        ax.set_ylim(0, 105)
        style(ax)
    axes[0].set_ylabel("Boundary F1 (%)")
    axes[1].set_xlabel("Signing speed")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
    fig.savefig(out / "fig_boundary.pdf")
    plt.close(fig)


def fig_regions(runs, out):
    rows = [("No face (B1)", "B1_speedaug"), ("+ eyes", "F_eyes"), ("+ head pose", "F_head"),
            ("+ eyebrows", "F_eyebrows"), ("+ mouth", "F_mouth"), ("+ full face", "FaST"),
            ("+ mouth, brows, head\n(F-MBH, final)", "F_mouth_brows_head")]
    y = np.arange(len(rows))[::-1]
    h = 0.38
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    for off, s, c, lab in ((h / 2, "1.0", C1, "Normal speed (1$\\times$)"), (-h / 2, "2.0", C2, "Fast signing (2$\\times$)")):
        vals = [bleu(runs, n, s) for _, n in rows]
        bars = ax.barh(y + off, vals, h, color=c, edgecolor="white", linewidth=0.8, label=lab)
        for b, v in zip(bars, vals):
            ax.text(v + 0.03, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=6, color=INK)
    ax.set_yticks(y, [r for r, _ in rows])
    ax.set_xlabel("BLEU-4 (seed 42)")
    ax.set_xlim(0, 2.85)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93))
    fig.savefig(out / "fig_regions.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--out", default="paper/figs")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_speed(runs, out)
    fig_boundary(runs, out)
    fig_regions(runs, out)
    print("wrote", sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    main()
