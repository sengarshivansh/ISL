"""
Visual, learner-friendly slide deck for FaST-ISL phase 2 (same content as EXPLANATION_phase2.md).

Every short form is written as [[ABBR]]: the first use on each slide expands to "ABBR (full form)",
later uses on the same slide stay short. [[!ABBR]] is always short (for titles and chart labels);
the checker at the end fails if a slide shows a short form without its full form somewhere on it.

    python build_slides.py            # writes slides.html and ../pdf/FaST-ISL_visual_explanation.pdf
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_HTML = HERE / "slides.html"
OUT_PDF = HERE.parent / "pdf" / "FaST-ISL_visual_explanation.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

ABBR = {
    "ISL": "Indian Sign Language",
    "FaST-ISL": "Face-aware, Speed-robust, Streaming Translation of Indian Sign Language",
    "FaST": "full-Face, Speed-robust, Streaming model",
    "BLEU": "Bilingual Evaluation Understudy, a word-overlap translation score",
    "BLEU-4": "Bilingual Evaluation Understudy with up to 4-word sequences",
    "chrF": "character n-gram F-score",
    "ROUGE-L": "Recall-Oriented Understudy for Gisting Evaluation, Longest common sequence",
    "BERTScore": "Bidirectional Encoder Representations from Transformers Score, a meaning score",
    "B0": "Baseline 0: body + hands only",
    "B1": "Baseline 1: body + hands + speed training",
    "F-MBH": "Face: Mouth + eyeBrows + Head pose, our final model",
    "WSLP": "Workshop on Sign Language Processing",
    "GPU": "Graphics Processing Unit",
    "CPU": "Central Processing Unit",
    "GRU": "Gated Recurrent Unit, a small memory network",
    "T5": "Text-to-Text Transfer Transformer, a pretrained English writer",
    "fps": "frames per second",
    "std": "standard deviation, how much runs disagree",
    "CI": "Confidence Interval",
    "F1": "F1 score, the balance of finding all boundaries and not inventing extra ones",
    "ms": "milliseconds",
    "IEEE": "Institute of Electrical and Electronics Engineers",
    "RVCE": "R. V. College of Engineering",
    "InfoNCE": "Information Noise-Contrastive Estimation",
    "RGB": "Red-Green-Blue colour video",
    "ASL": "American Sign Language",
    "AI": "Artificial Intelligence",
    "COMET": "Crosslingual Optimized Metric for Evaluation of Translation",
    "RoBERTa": "Robustly optimized BERT approach, an English language model",
    "ISLiM": "the strongest earlier pose-based iSign translator, from the Workshop on Sign Language Processing 2026",
    "M3": "Apple M3 laptop chip",
    "TTS": "Text-To-Speech",
}

# chart colours: validated categorical slots 1-3 (blue, orange, aqua) + neutral grey for reference marks
C_B0, C_FMBH, C_FAST, C_REF = "#257de0", "#f47230", "#00b894", "#9a9a9a"
# a second validated pair for comparisons that are not models (speeds, segmenters)
C_A, C_B = "#6a4ce2", "#f2a600"
INK, INK2, GRID = "#191919", "#5c5c5c", "#e6e6e6"


# ---------------------------------------------------------------- abbreviation expansion
def expand(slide_html: str) -> str:
    seen: set[str] = set()

    def rep(m):
        bang, key = m.group(1), m.group(2)
        if key not in ABBR:
            raise KeyError(key)
        if bang or key in seen:
            return key
        seen.add(key)
        return f'{key} <span class="ab">({ABBR[key]})</span>'

    return re.sub(r"\[\[(!?)([A-Za-z0-9\-]+)\]\]", rep, slide_html)


def check(slides_html: list[str]):
    """Every short form visible on a slide must appear with its full form on that slide."""
    problems = []
    keys = sorted(ABBR, key=len, reverse=True)
    for i, s in enumerate(slides_html, 1):
        text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s)))
        for k in keys:
            pat = r"(?<![\w\-])" + re.escape(k) + r"(?![\w\-])"
            if re.search(pat, text) and f"{k} ({ABBR[k]})" not in text:
                # a longer key that contains this one (BLEU inside BLEU-4) is handled by the boundary rule
                problems.append((i, k))
    return problems


# ---------------------------------------------------------------- small SVG chart helpers
def _bar(x, y0, w, h, color, horizontal=False):
    """Bar with a 4px rounded data end, anchored square to the baseline."""
    r = min(4, w / 2, abs(h))
    if h <= 0:
        return ""
    if not horizontal:  # vertical: baseline at y0, grows up
        t = y0 - h
        return (f'<path d="M{x},{y0} L{x},{t + r} Q{x},{t} {x + r},{t} L{x + w - r},{t} '
                f'Q{x + w},{t} {x + w},{t + r} L{x + w},{y0} Z" fill="{color}"/>')
    # horizontal: baseline at x, grows right; y0 is top, w is thickness
    e = x + h
    return (f'<path d="M{x},{y0} L{e - r},{y0} Q{e},{y0} {e},{y0 + r} L{e},{y0 + w - r} '
            f'Q{e},{y0 + w} {e - r},{y0 + w} L{x},{y0 + w} Z" fill="{color}"/>')


def legend(items, x=0, y=14):
    out, cx = [], x
    for label, color, kind in items:
        if kind == "line":
            out.append(f'<line x1="{cx}" y1="{y - 4}" x2="{cx + 22}" y2="{y - 4}" stroke="{color}" stroke-width="2.5"/>'
                       f'<circle cx="{cx + 11}" cy="{y - 4}" r="4.5" fill="{color}" stroke="#fff" stroke-width="2"/>')
        else:
            out.append(f'<rect x="{cx}" y="{y - 11}" width="14" height="14" rx="3" fill="{color}"/>')
        out.append(f'<text x="{cx + 28}" y="{y}" class="lg">{label}</text>')
        cx += 40 + 8.2 * len(re.sub(r"<[^>]+>", "", label))
    return "".join(out)


def grouped_vbars(cats, series, w=560, h=300, ymax=None, fmt="{:.2f}", ylabel="", note=None):
    """cats: list of category labels; series: [(name, color, [values])]."""
    ml, mr, mt, mb = 46, 10, 34, 48
    pw, ph = w - ml - mr, h - mt - mb
    raw = ymax or max(v for _, _, vs in series for v in vs) * 1.18
    step = next(s for s in [0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50] if raw / s <= 5)
    nt = int(-(-raw // step))
    ymax = step * nt
    n, k = len(cats), len(series)
    gw = pw / n
    bw = min(46, (gw * 0.72) / k)
    gap = 2
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" class="chart">']
    out.append(legend([(nm, c, "bar") for nm, c, _ in series], x=ml, y=14))
    for i in range(nt + 1):
        v = step * i
        yy = mt + ph - ph * v / ymax
        lab = f"{v:g}" if step >= 1 else f"{v:.1f}" if step * 10 == int(step * 10) else f"{v:.2f}"
        out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{yy}" y2="{yy}" stroke="{GRID}"/>'
                   f'<text x="{ml - 6}" y="{yy + 4}" class="ax" text-anchor="end">{lab}</text>')
    for ci, cat in enumerate(cats):
        gx = ml + gw * ci + (gw - (bw * k + gap * (k - 1))) / 2
        for si, (_, color, vals) in enumerate(series):
            v = vals[ci]
            if v is None:
                continue
            bh = ph * v / ymax
            bx = gx + si * (bw + gap)
            out.append(_bar(bx, mt + ph, bw, bh, color))
            out.append(f'<text x="{bx + bw / 2}" y="{mt + ph - bh - 6}" class="val" text-anchor="middle">{fmt.format(v)}</text>')
        cx = ml + gw * ci + gw / 2
        for li, line in enumerate(cat.split("|")):
            out.append(f'<text x="{cx}" y="{mt + ph + 18 + 15 * li}" class="ax" text-anchor="middle">{line}</text>')
    out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{mt + ph}" y2="{mt + ph}" stroke="#bdbdbd"/>')
    if ylabel:
        out.append(f'<text x="12" y="{mt + ph / 2}" class="ax" transform="rotate(-90 12 {mt + ph / 2})" text-anchor="middle">{ylabel}</text>')
    out.append("</svg>")
    return "".join(out)


def hbars(rows, w=560, h=None, xmax=None, fmt="{:.2f}", label_w=210):
    """rows: [(label, value, color)]"""
    rh, gap = 34, 8
    h = h or len(rows) * (rh + gap) + 20
    xmax = xmax or max(v for _, v, _ in rows) * 1.15
    pw = w - label_w - 60
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" class="chart">']
    for i, (lab, v, color) in enumerate(rows):
        y = 6 + i * (rh + gap)
        out.append(f'<text x="{label_w - 10}" y="{y + rh / 2 + 5}" class="axb" text-anchor="end">{lab}</text>')
        bl = pw * v / xmax
        out.append(_bar(label_w, y, rh, bl, color, horizontal=True))
        out.append(f'<text x="{label_w + bl + 8}" y="{y + rh / 2 + 6}" class="valb">{fmt.format(v)}</text>')
    out.append(f'<line x1="{label_w}" x2="{label_w}" y1="0" y2="{h - 10}" stroke="#bdbdbd"/>')
    out.append("</svg>")
    return "".join(out)


def speed_lines(w=600, h=330):
    xs = ["1×", "1.5×", "2×"]
    series = [  # mean, std over 3 seeds (sample std)
        ("[[!B0]] (no face)", C_B0, [2.07, 1.95, 1.55], [0.27, 0.14, 0.02]),
        ("[[!FaST]] (full face)", C_FAST, [2.09, 2.06, 1.95], [0.04, 0.03, 0.05]),
        ("[[!F-MBH]] (final)", C_FMBH, [2.28, 2.28, 2.14], [0.16, 0.13, 0.09]),
    ]
    ml, mr, mt, mb = 46, 120, 36, 46
    pw, ph = w - ml - mr, h - mt - mb
    lo, hi = 1.2, 2.6
    Y = lambda v: mt + ph - ph * (v - lo) / (hi - lo)  # noqa: E731
    X = lambda i: ml + 30 + (pw - 60) * i / 2  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" class="chart">']
    out.append(legend([(n, c, "line") for n, c, _, _ in series], x=ml, y=14))
    for v in [1.2, 1.6, 2.0, 2.4]:
        out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{Y(v)}" y2="{Y(v)}" stroke="{GRID}"/>'
                   f'<text x="{ml - 6}" y="{Y(v) + 4}" class="ax" text-anchor="end">{v:.1f}</text>')
    for i, xl in enumerate(xs):
        out.append(f'<text x="{X(i)}" y="{mt + ph + 22}" class="axb" text-anchor="middle">{xl}</text>')
    out.append(f'<text x="{ml + pw / 2}" y="{h - 4}" class="ax" text-anchor="middle">signing replayed this many times faster</text>')
    for name, c, m, s in series:
        for i in range(3):  # error bars (± std)
            out.append(f'<line x1="{X(i)}" x2="{X(i)}" y1="{Y(m[i] - s[i])}" y2="{Y(m[i] + s[i])}" stroke="{c}" stroke-width="1.5" opacity=".45"/>')
        pts = " ".join(f"{X(i)},{Y(m[i])}" for i in range(3))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2.5"/>')
        for i in range(3):
            out.append(f'<circle cx="{X(i)}" cy="{Y(m[i])}" r="5.5" fill="{c}" stroke="#fff" stroke-width="2"/>')
    ends = [(1.55, "1.55", C_B0, "[[!B0]]"), (1.95, "1.95", C_FAST, "[[!FaST]]"), (2.14, "2.14", C_FMBH, "[[!F-MBH]]")]
    for v, t, c, n in ends:
        out.append(f'<text x="{X(2) + 14}" y="{Y(v) + 5}" class="valb">{t} {n}</text>')
    out.append("</svg>")
    return "".join(out)


def seed_dots(w=560, h=250):
    data = {
        "normal speed (1×)": {"[[!B0]]": [1.80, 2.35, 2.05], "[[!F-MBH]]": [2.40, 2.10, 2.34]},
        "twice as fast (2×)": {"[[!B0]]": [1.53, 1.57, 1.54], "[[!F-MBH]]": [2.17, 2.04, 2.20]},
    }
    lo, hi = 1.4, 2.5
    ml, mr = 150, 20
    pw = w - ml - mr
    X = lambda v: ml + pw * (v - lo) / (hi - lo)  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" class="chart">']
    y = 30
    for panel, rows in data.items():
        out.append(f'<text x="0" y="{y}" class="axb">{panel}</text>')
        for name, vals in rows.items():
            y += 30
            c = C_B0 if "B0" in name else C_FMBH
            out.append(f'<text x="{ml - 12}" y="{y + 5}" class="ax" text-anchor="end">{name} seeds</text>')
            out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{y}" y2="{y}" stroke="{GRID}"/>')
            for v in vals:
                out.append(f'<circle cx="{X(v)}" cy="{y}" r="8" fill="{c}" stroke="#fff" stroke-width="2" opacity=".9"/>')
        y += 42
    for v in [1.5, 1.8, 2.1, 2.4]:
        out.append(f'<text x="{X(v)}" y="{h - 6}" class="ax" text-anchor="middle">{v:.1f}</text>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- small visual pieces
def face_svg(brows_up=False, shake=False, size=120):
    by = 38 if brows_up else 46
    arrows = ""
    if shake:
        arrows = ('<path d="M8,60 l-6,0 m0,0 l6,-6 m-6,6 l6,6" stroke="#ec4647" stroke-width="3" fill="none"/>'
                  '<path d="M112,60 l6,0 m0,0 l-6,-6 m6,6 l-6,6" stroke="#ec4647" stroke-width="3" fill="none"/>')
    brow_c = "#f47230" if brows_up else "#555"
    return (f'<svg viewBox="0 0 120 120" width="{size}" height="{size}">{arrows}'
            '<circle cx="60" cy="62" r="44" fill="#fde7c9" stroke="#c9a37a" stroke-width="2"/>'
            f'<path d="M36,{by} q9,-7 18,0" stroke="{brow_c}" stroke-width="4" fill="none" stroke-linecap="round"/>'
            f'<path d="M66,{by} q9,-7 18,0" stroke="{brow_c}" stroke-width="4" fill="none" stroke-linecap="round"/>'
            '<circle cx="45" cy="58" r="4" fill="#333"/><circle cx="75" cy="58" r="4" fill="#333"/>'
            '<path d="M48,84 q12,6 24,0" stroke="#a0522d" stroke-width="3" fill="none" stroke-linecap="round"/></svg>')


def flow(steps, colors=None):
    """Horizontal box-and-arrow pipeline. steps: list of (title, sub)."""
    colors = colors or ["#eef4fd"] * len(steps)
    parts = []
    for i, ((t, s), c) in enumerate(zip(steps, colors)):
        parts.append(f'<div class="fbox" style="background:{c}"><b>{t}</b><span>{s}</span></div>')
        if i < len(steps) - 1:
            parts.append('<div class="farrow">➜</div>')
    return f'<div class="flow">{"".join(parts)}</div>'


def why(text, title="Why we did it"):
    return f'<div class="why"><div class="whyt">💡 {title}</div>{text}</div>'


def warn(text, title="Weakness / what a reviewer may ask"):
    return f'<div class="warn"><div class="whyt">⚠️ {title}</div>{text}</div>'


def ok(text, title="Strength"):
    return f'<div class="okb"><div class="whyt">✅ {title}</div>{text}</div>'


def big(num, label, color=INK):
    return f'<div class="big"><div class="bn" style="color:{color}">{num}</div><div class="bl">{label}</div></div>'


# ---------------------------------------------------------------- slides
S: list[tuple[str, str, str]] = []  # (section tag, title, body)


def slide(tag, title, body):
    S.append((tag, title, body))


slide("cover", "", f"""
<div class="cover">
  <div class="kicker">Visual explanation · phase 2 (journal version)</div>
  <h1>[[!FaST-ISL]]</h1>
  <div class="sub">[[FaST-ISL]]: turning continuous [[ISL]] signing into English text and speech, in real time</div>
  <div class="authors">Dr. Smriti Srivastava · Gauri · Shivansh Shekhar · Surjojoti Som<br><span>[[RVCE]], Bengaluru</span></div>
  <div class="howto">
    <b>How to use this deck</b>
    <ul>
      <li>Every short form is written out in brackets the first time it appears on a slide, so you never need to flip back.</li>
      <li>Yellow boxes 💡 = <b>why</b> we made a decision. Green ✅ = what makes it strong. Red ⚠️ = the weak spot and our answer.</li>
      <li>It follows the same order as the written explanation (the phase 2 explanation PDF).</li>
    </ul>
  </div>
</div>""")

slide("big picture", "The problem in one picture", f"""
{flow([("🧑‍🦱 Signer", "signs continuously"), ("📷 Camera", "ordinary webcam"), ("🤖 [[FaST-ISL]]", "our system"), ("📝 English text", "sentence by sentence"), ("🔊 Speech", "[[TTS]] voice")],
      ["#f3f3f3", "#f3f3f3", "#fff1e8", "#eef4fd", "#eef4fd"])}
<div class="cols3" style="margin-top:34px">
  <div class="card"><div class="ic">🔁</div><h3>Real signers don't stop</h3><p>One sentence flows into the next with no pause, so the system must find where each sentence ends by itself.</p></div>
  <div class="card"><div class="ic">⏩</div><h3>Real signers change speed</h3><p>Fluent or excited signers sign fast; a system trained on one speed breaks.</p></div>
  <div class="card"><div class="ic">🙂</div><h3>Real signers use the face</h3><p>In [[ISL]], eyebrows and head movements are <b>grammar</b>: they turn a statement into a question or a "not" sentence.</p></div>
</div>
<p class="foot">Our name lists the three answers: <b>Fa</b> = face, <b>S</b> = speed, <b>T</b> = streaming translation.</p>
""")

slide("big picture", "Why the face matters: same hands, different sentence", f"""
<div class="cols3">
  <div class="card center">{face_svg(False)}<h3>"You are going home."</h3><p>Neutral eyebrows → statement</p></div>
  <div class="card center">{face_svg(True)}<h3>"Are you going home?"</h3><p><b style="color:{C_FMBH}">Raised eyebrows</b> → yes/no question</p></div>
  <div class="card center">{face_svg(False, True)}<h3>"I am <u>not</u> going home."</h3><p><b style="color:#ec4647">Head shake</b> → negation, often with no hand sign for "not"</p></div>
</div>
<div class="callout">The hands can be <b>identical</b> in all three. A translator that sees only body and hands <b>cannot</b> tell these apart. This face and head grammar is called <b>non-manual markers</b> ("non-manual" = not made with the hands).</div>
""")

slide("big picture", "Three gaps in earlier work → our three ideas", f"""
<table class="tbl big">
<tr><th>Gap we found in recent [[ISL]] translation papers</th><th></th><th>Our answer</th><th>Where in the system</th></tr>
<tr><td>❌ <b>The face is missing</b>: pose-based translators use 33 body and 42 hand points and throw away the face</td><td class="arr">➜</td><td>✅ A <b>gated face + head-pose stream</b> that opens only when the face carries meaning</td><td>"Gated face fusion"</td></tr>
<tr><td>❌ <b>Speed is fixed</b>: no one tests faster signing</td><td class="arr">➜</td><td>✅ A <b>speed-robust encoder</b> trained on clips played at 0.5× to 2× speed</td><td>"Multi-rate encoder"</td></tr>
<tr><td>❌ <b>No streaming</b>: systems translate clips that a human has already cut into sentences</td><td class="arr">➜</td><td>✅ A <b>learned sentence-boundary detector</b> that cuts live signing into sentences</td><td>"Streaming segmentation"</td></tr>
</table>
{why("A journal paper must show a clear, checkable <b>research gap</b>. We read all [[WSLP]] 2026 papers and recent [[ISL]] work, so each of our contributions answers one named gap.")}
<p class="foot">Careful wording: "every recent <b>pose-based</b> translator ignores the face". One video-based system (8.58 [[BLEU]] on a 10,000-sentence subset) sees the face implicitly in its [[RGB]] frames.</p>
""")

slide("big picture", "Phase 1 vs phase 2: what changed", f"""
<div class="timeline">
  <div class="tl"><div class="tld">Phase 1</div><b>Conference version (frozen 7 Dec)</b><p>Backup copy kept untouched (folder <code>phase1_backup</code>). It is what we present if phase 2 is not ready.</p></div>
  <div class="tl now"><div class="tld">Phase 2</div><b>Journal version (target: [[IEEE]] Access)</b><p>Same system, much stronger evidence: more runs, fairer comparisons, honest limits.</p></div>
</div>
<table class="tbl">
<tr><th>#</th><th>Phase 2 addition</th><th>Weakness it fixes</th><th>Status</th></tr>
<tr><td>1</td><td>Train on <b>[[ISLiM]]'s own data split</b> (runs 11 + 12)</td><td>"Your scores can't be compared with the best system"</td><td class="g">Done: 4.82 vs their 5.85</td></tr>
<tr><td>2</td><td>Test on <b>naturally fast</b> real clips</td><td>"2× speed is artificial"</td><td class="g">Done (honest negative result)</td></tr>
<tr><td>3</td><td><b>Third training run</b> (seed) for the face models (run 10)</td><td>"Only 2 runs per model"</td><td class="g">Done: all claims hold</td></tr>
<tr><td>4</td><td><b>Meaning score</b> ([[BERTScore]])</td><td>"Does meaning improve, or only wording?"</td><td class="g">Done</td></tr>
<tr><td>5</td><td>Second dataset ([[ASL]] How2Sign); check by an [[ISL]] interpreter</td><td>"One dataset, automatic labels"</td><td class="o">Future work</td></tr>
</table>
""")

slide("basics", "Key words, part 1: data and model", f"""
<div class="gloss">
  <div><b>Keypoints / pose</b><p>Instead of raw video, free Google software (MediaPipe) finds body, hand and face points (x, y, z) in every frame. The model only sees these numbers.</p></div>
  <div><b>iSign</b><p>The big public [[ISL]] dataset: about 127,000 video clips, each with an English sentence. Our training and test data.</p></div>
  <div><b>Continuous translation</b><p>Whole signed sentences → whole English sentences (not single isolated signs).</p></div>
  <div><b>Baseline</b><p>The "normal" system we compare against: [[B0]], like current [[ISL]] work.</p></div>
  <div><b>Ablation</b><p>Change <b>one</b> part at a time and see how much that part matters.</p></div>
  <div><b>Gate</b><p>A learned valve (0 = closed, 1 = open) that decides how much face information to let in at each moment.</p></div>
  <div><b>Seed</b><p>The random starting number of a training run. Same model + different seed = slightly different result.</p></div>
  <div><b>[[T5]]-small</b><p>A pretrained English language model from Google that writes our English sentence.</p></div>
</div>
""")

slide("basics", "Key words, part 2: how a translation is scored", f"""
<div class="cols2">
<div>
  <h3>[[BLEU-4]]: counts shared word sequences</h3>
  <div class="ex"><span class="lbl">Correct</span> the <mark>train is late today</mark></div>
  <div class="ex"><span class="lbl">Ours</span> <mark>train is late today</mark> again</div>
  <p>It counts matching 1-, 2-, 3- and 4-word sequences (here "train is late today" all match). Scale 0–100. On iSign <b>every</b> system scores low (under 10), because exact wording is hard.</p>
  <h3>[[chrF]]</h3><p>Same idea on letters, so "going" vs "goes" still earns partial credit.</p>
</div>
<div>
  <h3>[[BERTScore]]: compares meaning</h3>
  <div class="ex"><span class="lbl">Correct</span> the meeting was cancelled</div>
  <div class="ex"><span class="lbl">Ours</span> they called off the meeting</div>
  <p>Almost no shared words, so the word-overlap score is near 0, but an [[AI]] language model ([[RoBERTa]]) sees the <b>same meaning</b>. Rescaled so 0 ≈ unrelated, 100 = identical.</p>
  <h3>[[ROUGE-L]]</h3><p>The longest run of words shared, in order, with the correct sentence.</p>
</div>
</div>
""")

slide("basics", "Key words, part 3: how we know a gain is real, not luck", f"""
<div class="cols2">
<div>
  <h3>🎲 Seeds and mean ± [[std]]</h3>
  <p>We train the same model 3 times with different seeds. We report the average ± the [[std]]. Small [[std]] = the runs agree.</p>
  <h3>🔁 Paired bootstrap test → p-value</h3>
  <ol class="steps">
    <li>Take the 5,325 test sentences, translated by model A and by model B.</li>
    <li>Draw a random sample of sentences (with repeats) 1,000 times.</li>
    <li>Each time, check which model scores higher on that sample.</li>
    <li>p-value = how often the "worse" model wins. <b>p &lt; 0.001</b> → it is extremely unlikely to be luck.</li>
  </ol>
</div>
<div>
  <h3>📏 95% [[CI]]</h3>
  <p>The range where the true difference probably lies. If it <b>does not include 0</b>, the difference is significant.</p>
  <div class="ci"><div class="ciaxis"></div><div class="cizero">0</div><div class="cibar" style="left:58%;width:22%"></div><div class="cilab" style="left:58%">e.g. +0.66 to +1.03 → real gain</div></div>
  <h3>🎯 Recall (question / negation)</h3>
  <p>Of all correct sentences that are questions (or contain "not"), how many did our output also make a question (or negate)?</p>
  {why("One lucky run can beat another by 0.5 [[BLEU]], more than many published gains. Several seeds + paired tests stop us from reporting luck.")}
</div>
</div>
""")

slide("data", "The data: iSign, as keypoints, split by video", f"""
<div class="cols2">
<div>
  <h3>From video to numbers</h3>
  <table class="tbl small">
  <tr><th>Part</th><th>Points MediaPipe finds</th><th>We keep</th></tr>
  <tr><td>Body</td><td>33</td><td>33</td></tr>
  <tr><td>Hands</td><td>21 + 21</td><td>42</td></tr>
  <tr><td>Face</td><td>468</td><td><b>152</b> (lips, eyes, eyebrows, outline, nose)</td></tr>
  <tr><td>Head pose</td><td>–</td><td>6 numbers (turn, tilt, nod)</td></tr>
  </table>
  {why("Keypoints are small and fast (laptop-friendly), keep no images (privacy), and are what iSign provides. Only 152 face points, because cheeks and forehead carry little grammar.")}
</div>
<div>
  <h3>Split by <u>video</u>, not by clip</h3>
  <div class="split">
    <div class="sp"><div class="spt">Training: 5,501 videos</div><div class="vids">{''.join('<i class="v tr"></i>' for _ in range(22))}</div><small>115,577 clips</small></div>
    <div class="sp"><div class="spt">Test: 275 videos</div><div class="vids">{''.join('<i class="v te"></i>' for _ in range(3))}</div><small>5,325 clips</small></div>
  </div>
  <p>Every clip of a video goes to <b>one</b> side only, so no test sentence comes from a recording the model has already seen.</p>
  {warn("It is our own split, not the official [[WSLP]] one. The official test answers are hidden (every system scored ≈ 0 on them), so no one can use them. We added a comparison on [[ISLiM]]'s split instead (later slides).")}
</div>
</div>
""")

slide("method", "The whole system on one slide", f"""
{flow([("📷 Video", "webcam, 10 frames per second"), ("📍 MediaPipe", "body, hands, face points"), ("✋ Hands + body", "manual stream"), ("🚪 Gate", "lets face in when useful"), ("⏱ Multi-rate encoder", "3 time scales + Transformer"), ("✍️ [[T5]]-small", "writes English"), ("🔊 Text + speech", "")],
      ["#f3f3f3", "#f3f3f3", "#eef4fd", "#fff1e8", "#e6f7f2", "#eef4fd", "#eef4fd"])}
<div class="under">
  <div class="fbox" style="background:#fff1e8;width:250px"><b>🙂 Face + head pose</b><span>non-manual stream → into the gate</span></div>
  <div class="fbox" style="background:#f4effd;width:420px"><b>✂️ Boundary detector (runs alongside)</b><span>a tiny [[GRU]] that says "a sentence just ended" frame by frame, so live signing is cut into sentences</span></div>
</div>
<div class="cols3" style="margin-top:18px">
  <div class="mini"><b>Fa</b> = the face stream + gate</div>
  <div class="mini"><b>S</b> = the multi-rate encoder + speed training</div>
  <div class="mini"><b>T</b> = the boundary detector for streaming</div>
</div>
""")

slide("method", "Step 1: five input streams, cleaned up", f"""
<div class="cols5">
  <div class="card c"><div class="ic">🧍</div><b>Body</b></div>
  <div class="card c"><div class="ic">🤲</div><b>Hands</b></div>
  <div class="card c"><div class="ic">🙂</div><b>Face (152 points)</b></div>
  <div class="card c"><div class="ic">↔️</div><b>Head pose (6)</b></div>
  <div class="card c"><div class="ic">✔️</div><b>"Present" flags</b></div>
</div>
<table class="tbl" style="margin-top:20px">
<tr><th>Clean-up step</th><th>💡 Why</th></tr>
<tr><td>Centre and scale each stream</td><td>Someone sitting closer to the camera, or more to the left, should give the same numbers.</td></tr>
<tr><td>Face measured from the face centre</td><td>The face stream should capture <b>expression</b>; where the head is goes into head pose.</td></tr>
<tr><td>Add motion (this frame − previous frame)</td><td>Signs are movements; giving the speed directly helps the model.</td></tr>
<tr><td>"Present" flags (was the hand found?)</td><td>MediaPipe sometimes loses a hand; "missing" must not look like "hand at position 0".</td></tr>
</table>
{warn("Face points get noisy when the hands cover the face, which happens a lot in [[ISL]]. Listed in Limitations.", "Weakness")}
""")

slide("method", "Step 2: the gate, a valve for the face", f"""
<div class="cols2">
<div>
  <div class="eq">h = m + <span style="color:{C_FMBH}">g</span> × f</div>
  <p><b>m</b> = body + hands information, <b>f</b> = face + head information, <b style="color:{C_FMBH}">g</b> = gate between 0 (closed) and 1 (open), learned separately for each of 256 channels.</p>
  <div class="valve">
    <div class="vbox" style="background:#eef4fd">✋ m</div><div class="vplus">+</div>
    <div class="vbox" style="background:#fff1e8">🚪 g ×</div><div class="vbox" style="background:#fff1e8">🙂 f</div><div class="vplus">=</div><div class="vbox" style="background:#e6f7f2">h</div>
  </div>
  {ok("Gate 2.07 vs simply gluing face numbers on (\"concatenation\") 1.64 [[BLEU-4]], p &lt; 0.001 (one seed).", "Evidence")}
</div>
<div>
  {why("<ul><li>Most of the time the face carries no grammar; only for a question or a \"not\" does it matter. A gate lets the model <b>open the face only when needed</b> instead of mixing noisy points into everything.</li><li><b>Starts closed</b>, so training begins like the baseline and the face is used only if it really helps.</li><li><b>Head pose gets its own input layer</b>: 6 head numbers next to 304 face numbers would be drowned out. In our toy test, negation (a head shake) only worked after this change.</li></ul>")}
</div>
</div>
""")

slide("method", "Step 3: a speed-robust encoder", f"""
<div class="cols2">
<div>
  <h3>Three filters at three time scales</h3>
  <div class="scales">
    <div><span>look at every frame</span>{''.join('<i class="tk on"></i>' for _ in range(12))}</div>
    <div><span>every 2nd frame</span>{''.join(f'<i class="tk {"on" if i % 2 == 0 else ""}"></i>' for i in range(12))}</div>
    <div><span>every 4th frame</span>{''.join(f'<i class="tk {"on" if i % 4 == 0 else ""}"></i>' for i in range(12))}</div>
  </div>
  <p>A sign made twice as fast still matches one of the three scales. Then a Transformer reads the whole sentence.</p>
  <h3>Speed training</h3>
  <p>In training, half of the clips are randomly played slower or faster (0.5× to 2×), the same trick used for speech recognition.</p>
</div>
<div>
  {why("If one filter is tuned to one speed, it misses the sign when the signer is fast. Multi-scale filters + random speed in training teach the model that <b>speed does not change meaning</b>.")}
  {ok("At 2× speed the face models lose only 6–7% of their score; the baseline loses 24%.", "Evidence")}
  {warn("Speed training costs a little at normal speed (2.21 without it vs 2.07 with it). We state this trade-off openly.", "Trade-off")}
</div>
</div>
""")

slide("method", "Step 4: writing English, and the \"Page number 76\" problem", f"""
<div class="cols2">
<div>
  <h3>[[T5]]-small writes the sentence</h3>
  <p>The encoder output goes into a pretrained English model that already "knows" English. It tries 4 candidate sentences at once (beam search) and is not allowed to repeat 3-word phrases.</p>
  {why("iSign is too small to learn English from scratch. Another [[WSLP]] 2026 paper also used [[T5]], so results are comparable, and the small version is fast enough for a laptop.")}
</div>
<div>
  <h3>The problem we hit</h3>
  <div class="ex bad">Every textbook clip → "Page number 76"</div>
  <p>The language model was so good at English that it guessed typical sentences and <b>ignored the signing</b>.</p>
  <h3>Two fixes</h3>
  <ol class="steps"><li><b>Word dropout</b>: hide 25% of the previous words in training, so it must look at the signing.</li><li><b>[[InfoNCE]] contrastive loss</b>: pull each clip's encoding towards its own sentence and away from the others.</li></ol>
  <div class="bigrow">{big("0.84", "before")}<div class="barrow">➜</div>{big("1.80", "after ([[BLEU-4]])", C_FMBH)}</div>
  <p class="foot">Used for <b>every</b> system, so comparisons stay fair.</p>
</div>
</div>
""")

slide("method", "Step 5: cutting live signing into sentences", f"""
<div class="cols2">
<div>
  <h3>Old way: the pause rule</h3>
  <p>Cut when the hands are still for 0.6 seconds.</p>
  <div class="tline"><span class="s1">sentence 1</span><span class="pz">0.8 s pause</span><span class="s2">sentence 2</span></div><p class="small">Normal speed: pause found ✅</p>
  <div class="tline"><span class="s1 h">sent. 1</span><span class="pz h">0.4 s</span><span class="s2 h">sent. 2</span></div><p class="small">At 2× the pause halves to 0.4 s: missed ❌</p>
  <div class="tline"><span class="s1">sentence 1</span><span class="s2">sentence 2</span></div><p class="small">Fluent signer, no pause at all: missed ❌</p>
</div>
<div>
  <h3>New way: a learned detector</h3>
  <p>A tiny network (0.4 million parameters, a [[GRU]]) answers "did a sentence just end?" at every frame, looking 0.3 s ahead. It is trained on joined iSign sentences with random speed and random, often zero, pauses.</p>
  {why("Live translation needs sentence boundaries, and no one in [[ISL]] had addressed this. The detector learns real end-of-sentence cues (hand positions, head movement) instead of relying on pauses.")}
  {warn("The test streams join clips from the same video; this is close to, but not the same as, natural uninterrupted signing.")}
</div>
</div>
""")

slide("setup", "How the experiments are designed", f"""
<h3>A ladder: each system changes exactly one thing</h3>
<div class="ladder">
  <div class="rung" style="border-color:{C_B0}"><b>[[B0]]</b><span>body + hands</span></div><div class="farrow">➜</div>
  <div class="rung"><b>[[B1]]</b><span>+ speed training</span></div><div class="farrow">➜</div>
  <div class="rung"><b>F-eyes, F-mouth, …</b><span>+ one face region</span></div><div class="farrow">➜</div>
  <div class="rung" style="border-color:{C_FAST}"><b>[[FaST]]</b><span>+ the whole face, gated</span></div><div class="farrow">➜</div>
  <div class="rung" style="border-color:{C_FMBH}"><b>[[F-MBH]]</b><span>mouth + eyebrows + head</span></div>
</div>
<p>Plus two checks: <b>[[FaST]]-concat</b> (no gate) and <b>[[FaST]] without speed training</b>.</p>
<div class="cols2">
{why("If two things change at once, we can't tell which one caused the difference. One change per step = every difference has one cause. Same optimiser, batch size and number of epochs for all, trained on Kaggle [[GPU]]s.")}
<div class="card"><h3>Speeds tested</h3><p>Every model is tested on the same clips played at <b>1×</b> (normal), <b>1.5×</b> and <b>2×</b> (twice as fast, by skipping every other frame).</p></div>
</div>
""")

slide("setup", "Why we report recall, not just accuracy", f"""
<div class="cols2">
<div>
  <p>100 test sentences: only about <b>3 are questions</b> and 10 contain "not".</p>
  <div class="dots">{''.join(f'<i class="d {"q" if i in (17, 52, 88) else ""}"></i>' for i in range(100))}</div>
  <p class="small"><i class="d q inl"></i> = question sentence</p>
</div>
<div>
  <div class="ex bad">A lazy model that <b>never</b> writes a question…</div>
  <div class="bigrow">{big("97%", "question accuracy 😮")}{big("0%", "question recall 😬", "#ec4647")}</div>
  {why("Accuracy is fooled by the 97 statements. <b>Recall</b> asks: of the real questions, how many did we produce as questions? That shows whether the face is actually used.")}
  {warn("The question and \"not\" tags come from the English text (a \"?\" or words like \"not\"), not from people labelling the signing.")}
</div>
</div>
""")

slide("results", "Main result: the face models survive fast signing", f"""
<div class="cols2w">
<div>{speed_lines()}
<p class="cap">[[BLEU-4]] (mean of 3 seeds; whiskers = ± [[std]]). [[B0]] = no face, [[FaST]] = full face, [[F-MBH]] = our final model.</p></div>
<div>
  {big("24%", "score lost by [[B0]] at 2×", C_B0)}
  {big("6–7%", "lost by the face models", C_FMBH)}
  {ok("We compared every face-model run with every baseline run: 18 pairs. <b>All 18</b> favour the face at 2×, each with p &lt; 0.001.", "Holds in every comparison")}
</div>
</div>
""")

slide("results", "What holds across all runs, and what does not", f"""
<div class="cols2">
<div class="okb tall"><div class="whyt">✅ Holds in every seed pair</div>
<ul class="bigl">
<li><b>Fast signing (2×)</b>: 2.14 vs 1.55 [[BLEU-4]], 18 of 18 pairs, p &lt; 0.001</li>
<li><b>Negation</b>: every face run keeps more "not" sentences (51–57%) than every baseline run (42–47%)</li>
<li><b>Meaning at 2×</b>: [[BERTScore]] 27.59 vs 26.46, 9 of 9 pairs</li>
<li><b>Live streams at 2×</b>: 3.58 and 3.35 vs 2.75</li>
</ul></div>
<div class="warn tall"><div class="whyt">❌ Does NOT hold, and the paper says so</div>
<ul class="bigl">
<li><b>Normal-speed [[BLEU]]</b>: runs differ too much ([[B0]] ranges 1.80–2.35). Of 18 pairs: 8 face wins, 6 ties, 4 baseline wins → <b>no claim</b></li>
<li><b>Question recall</b>: one baseline run is as good as the face models</li>
</ul></div>
</div>
{why("We first wrote \"+15% [[BLEU]]\" from one run. More runs showed that was partly luck. A paper should <b>lead with what is solid</b>; admitting the failed claims makes reviewers trust the rest.", "Why it is written this way")}
""")

slide("results", "See it: the runs overlap at normal speed, separate at 2×", f"""
<div class="cols2w">
<div>{seed_dots()}<p class="cap">Each dot is one training run (seed), scored in [[BLEU-4]]. <span style="color:{C_B0}">●</span> [[B0]] (no face), <span style="color:{C_FMBH}">●</span> [[F-MBH]] (final model).</p></div>
<div>
  <div class="card"><h3>Normal speed</h3><p>A baseline run (2.35) lands <b>between</b> the face runs. One run alone could "prove" anything, so we make <b>no claim</b> here.</p></div>
  <div class="card"><h3>Twice as fast</h3><p>All three baseline runs sit at ≈1.55; all face runs sit above 2.0. <b>No overlap</b>, so this is a real effect.</p></div>
  {ok("This is why the paper's headline is about fast signing, not normal speed.", "Take-away")}
</div>
</div>
""")

slide("results", "Which part of the face matters?", f"""
<div class="cols2w">
<div>{grouped_vbars(["no face|[[!B0]]", "eyes", "full|face", "head", "mouth+|brows+head", "mouth", "eye-|brows"],
                     [("normal speed (1×)", C_A, [1.80, 2.11, 2.07, 2.28, 2.40, 2.43, 2.44]), ("2× speed", C_B, [1.53, 1.97, 1.96, 2.06, 2.17, 2.26, 2.17])],
                     w=640, h=320, ymax=2.9, ylabel="[[!BLEU-4]]")}
<p class="cap">[[BLEU-4]], one run each (seed 42). "No face" = [[B0]].</p></div>
<div>
  <ul class="bigl">
  <li><b>Every</b> region beats no face (p &lt; 0.01).</li>
  <li><b>Mouth ≈ eyebrows</b> help most, then head; eyes ≈ full face least.</li>
  <li>The full face is best for grammar recall, but noisier for words.</li>
  <li><b>Mouth + eyebrows + head</b> gets both good [[BLEU]] and the best recall → our final model, [[F-MBH]].</li>
  </ul>
  {why("Reviewers always ask \"which part of the face?\". It also matches [[ISL]] linguistics: mouthing separates similar signs, eyebrows mark questions, head shakes mark negation.")}
  {warn("One run each, so differences under about 0.3 should not be over-read (the paper says so).", "Weakness")}
</div>
</div>
""")

slide("results", "Gate vs gluing, and why face + speed training must go together", f"""
<div class="cols2">
<div>
  <h3>Gate vs concatenation (gluing face numbers on)</h3>
  {grouped_vbars(["normal speed", "2× speed"], [("gate ([[!FaST]])", C_FAST, [2.07, 1.96]), ("concatenation", C_A, [1.64, 1.70])], w=480, h=270, ymax=2.5)}
  <p class="cap">[[BLEU-4]], both differences p &lt; 0.001 (one run each; a second run would make it stronger).</p>
</div>
<div>
  <h3>% of normal-speed score kept at 2×</h3>
  <div class="grid22">
    <div></div><div class="gh">no speed training</div><div class="gh">speed training</div>
    <div class="gh">no face</div><div class="gc">85% <small>[[!B0]]</small></div><div class="gc">87% <small>[[!B1]]</small></div>
    <div class="gh">face</div><div class="gc bad">76% <small>face only</small></div><div class="gc good">95% <small>[[!FaST]]</small></div>
  </div>
  {why("Face movements are short and vanish when frames are skipped, unless the model has <b>seen sped-up faces in training</b>. Only the combination is robust: an interesting finding, not just a number.", "What it means")}
</div>
</div>
<p class="foot">[[B0]], [[B1]], [[FaST]] as on the ladder slide.</p>
""")

slide("results", "Honest check: does the face help more for naturally fast signers?", f"""
<div class="cols2">
<div>
  <p>Our 2× test skips frames; real people sign fast differently. So we sorted the 5,325 <b>real</b> test clips by how fast they are signed (seconds of video per English word) into three equal groups.</p>
  {grouped_vbars(["slow|(1.15 s/word)", "middle", "fast|(0.44 s/word)"], [("gain of [[!F-MBH]] over [[!B0]] ([[!chrF]])", C_FMBH, [0.30, 0.47, 0.41])], w=480, h=260, ymax=0.6, fmt="+{:.2f}")}
  <p class="cap">Average over 3 runs per model.</p>
</div>
<div>
  <ul class="bigl">
  <li>[[F-MBH]] beats [[B0]] in <b>every</b> group (on [[chrF]]).</li>
  <li>But the gain in the fast group is <b>not bigger</b> than in the slow group (difference +0.09 [[BLEU-4]], not significant).</li>
  </ul>
  <div class="callout">So we narrowed the claim: the 2× result shows robustness to <b>dropped frames</b>. Robustness for genuinely fast signers is <b>not yet proven</b>.</div>
  {why("A reviewer would say \"2× is artificial\". We tested it ourselves first. It turns a hidden weakness into a measured, stated limit.")}
</div>
</div>
""")

slide("islim", "Why the best earlier system scores 5.85 and we score about 2.4", f"""
<p>[[ISLiM]] reports 5.85 [[BLEU-4]]. We measured two differences in how it was tested, using its own released files:</p>
<div class="cols2">
<div class="card">
  <h3>1. Test clips come from training videos</h3>
  <div class="split">
    <div class="sp"><div class="spt">their training</div><div class="vids">{''.join('<i class="v tr"></i>' for _ in range(10))}</div></div>
    <div class="sp"><div class="spt">their test</div><div class="vids">{''.join('<i class="v mix"></i>' for _ in range(3))}</div></div>
  </div>
  {big("98.2%", "of their test clips come from a video that is also in training (ours: 0%)", C_FMBH)}
  <p class="small">Same signer, recording and topic were already seen, which makes the test easier.</p>
</div>
<div class="card">
  <h3>2. The correct sentences are simplified</h3>
  <div class="ex">Dr. Rao didn't come at 10.</div><div class="arrowdown">⬇</div>
  <div class="ex">dr <mark>person</mark> did not come at 1 0</div>
  <p class="small">Lower case, no punctuation, digits split, rare words → "unknown", names → "person".</p>
  {big("+0.8", "[[BLEU-4]] just from scoring our existing outputs their way (2.40 → 3.36)", C_FMBH)}
</div>
</div>
""")

slide("islim", "So we trained on exactly their split (runs 11 + 12)", f"""
<div class="cols2w">
<div>
  <h3>Normal speed, [[BLEU-4]] (mean of 2 runs)</h3>
  {hbars([("[[!ISLiM]] (their paper)", 5.85, C_REF), ("[[!F-MBH]] (ours, face)", 4.82, C_FMBH), ("[[!B0]] (ours, no face)", 4.11, C_B0)], w=600, xmax=6.8)}
  <h3>Twice as fast (2×)</h3>
  {hbars([("[[!F-MBH]] (ours, face)", 4.07, C_FMBH), ("[[!B0]] (ours, no face)", 2.93, C_B0)], w=600, xmax=6.8)}
</div>
<div>
  <ul class="bigl">
  <li><b>Most of the gap was the test setup</b>: 2.40 on our strict split → 4.82 on theirs. About 1 point remains (they use a bigger encoder and 10× longer training).</li>
  <li><b>The face wins all 8 tests</b> (2 face runs × 2 baseline runs × 2 speeds), each p &lt; 0.001; [[BERTScore]] agrees, also 8 of 8.</li>
  <li>[[B0]] loses 29% at 2×, [[F-MBH]] only 16%.</li>
  </ul>
  {why("Without this, a reviewer sees \"2.4 vs 5.85\" and concludes our model is simply worse. Now the reader sees that the two numbers measure different things. We do <b>not</b> claim to beat [[ISLiM]].")}
</div>
</div>
""")

slide("islim", "Why the face helps even more on their split", f"""
<div class="cols2">
<div class="card"><h3>Our split: new recordings</h3><p>Test signers and videos were never seen in training. The face helps in the <b>grammar</b> part (negation, fast signing), which transfers to new people.</p></div>
<div class="card"><h3>Their split: known recordings</h3><p>98% of test clips come from videos seen in training. The face also helps at normal speed (+0.57 to +0.84 [[BLEU-4]]), perhaps because <b>signer-specific</b> facial habits become usable.</p></div>
</div>
<div class="callout">Reading: face cues are partly <b>grammar</b> (works on anyone) and partly <b>personal style</b> (works when the signer is known). Their split measures in-domain performance; ours measures generalisation.</div>
<div class="cols2">
{warn("Both models over-use the word \"person\" (8.6–9.3% of output words vs 4.9% in the references): a cheap way to match simplified text. We point this out to readers.", "Side note")}
{warn("2 runs per model here, against 3 on our split. Run 12 removed the bigger worry (just one run): the second runs landed within 0.15 [[BLEU]] of the first.", "Weakness")}
</div>
""")

slide("results", "Negation: examples where the face gets the \"not\" right", f"""
<table class="tbl ex2">
<tr><th></th><th>Sentence</th></tr>
<tr><td><b>Correct</b></td><td>This has <b>never</b> been done in the country.</td></tr>
<tr><td style="color:{C_B0}"><b>[[B0]]</b></td><td>This is the first time India has made such an announcement.</td></tr>
<tr><td style="color:{C_FMBH}"><b>[[F-MBH]]</b></td><td>This is <b>not</b> the first time in India.</td></tr>
<tr class="sep"><td><b>Correct</b></td><td>Uber tried selling UberEats to Swiggy but the deal did <b>not</b> happen.</td></tr>
<tr><td style="color:{C_B0}"><b>[[B0]]</b></td><td>PM Modi said that he was a part of the BJP and BJP.</td></tr>
<tr><td style="color:{C_FMBH}"><b>[[F-MBH]]</b></td><td>PM Modi said that he was <b>not</b> a member of the SBI.</td></tr>
</table>
<div class="cols2">
{ok("In 17 negated test sentences, all 3 final-model runs keep the \"not\" and all 3 baseline runs lose it; only 3 cases go the other way.", "Counted over all runs")}
{why("The second example is right about \"not\" but wrong about everything else. Reviewers distrust papers that show only perfect examples; this matches our low [[BLEU]] honestly.", "Why we show a failure")}
</div>
<p class="foot">(PM = Prime Minister; BJP, SBI = names that appear in the model's output.)</p>
""")

slide("results", "What does the gate actually do?", f"""
<p>We recorded how open the gate was at every frame of every test clip, for 9 face models (0 = face blocked, 1 = fully let in).</p>
<div class="cols4">
  <div class="card"><div class="ic">🚪</div><h3>Partly open</h3><p>About 0.30 on average; only ~30–50 of 256 channels are mostly open. Some face is always used, not all-or-nothing.</p></div>
  <div class="card"><div class="ic">❓</div><h3>Questions</h3><p>Slightly <b>more open</b> on question sentences in all 9 models.</p></div>
  <div class="card"><div class="ic">🚫</div><h3>Negation</h3><p>On average a bit <b>more closed</b>, but ~20–40 channels open more while others close: it changes <b>which</b> face channels pass.</p></div>
  <div class="card"><div class="ic">🌀</div><h3>Shaky tracking</h3><p>When the face outline jumps (fast turns, hands over the face), the gate <b>closes</b>: maybe a noise filter.</p></div>
</div>
<div class="cols2">
{why("Reviewers ask \"does the gate do anything sensible, or is it just extra parameters?\" This opens the black box. It ran on a Kaggle [[CPU]], no training needed.")}
{warn("The effects are small (≈0.01 on 0.30), so we call it a \"channel-selective mixer\", not an on/off grammar switch. The noise-filter idea is a hypothesis we did not test.")}
</div>
""")

slide("streaming", "Live signing: the learned detector vs the pause rule", f"""
<div class="cols2w">
<div>
{grouped_vbars(["0.8 s pauses|1×", "0.8 s|2×", "0.4 s pauses|1×", "0.4 s|2×", "no pauses|1×", "no pauses|2×"],
               [("pause rule", C_A, [63, 58, 62, 47, 32, 37]), ("learned detector", C_B, [85, 92, 85, 91, 74, 65])],
               w=660, h=320, ymax=100, fmt="{:.0f}", ylabel="boundary [[!F1]] (%)")}
<p class="cap">Boundary [[F1]] (%) on continuous iSign streams (5 sentences joined, 200 streams per setting).</p>
</div>
<div>
  {big("65–74%", "learned detector with <b>no pauses</b>", "#b77d00")}
  {big("32–37%", "pause rule with no pauses", C_A)}
  {ok("With the detector's cuts, the face models keep their lead in stream [[BLEU-4]] at 2×: 3.58 ([[F-MBH]]) and 3.35 ([[FaST]]) vs 2.75 ([[B0]]).", "Translation on live streams")}
</div>
</div>
""")

slide("streaming", "Does it really run live on a laptop?", f"""
<p>Measured on an [[M3]] laptop, <b>[[CPU]] only</b>:</p>
<div class="budget">
  <div class="bseg" style="flex:20.4;background:#eef4fd">MediaPipe 20.4 [[ms]]</div>
  <div class="bseg" style="flex:1.6;background:#fff1e8" title="detector">det.</div>
  <div class="bseg" style="flex:78;background:#f6f6f6;color:#777">spare time in a 100 [[ms]] frame (the model needs only 10 [[fps]])</div>
</div>
<p class="small">Per frame: MediaPipe 20.4 [[ms]] + boundary detector 0.6 [[ms]] → up to <b>47 [[fps]]</b>.</p>
<div class="bigrow">{big("47", "[[fps]] possible")}{big("180–240", "[[ms]] to translate a finished sentence", C_FMBH)}</div>
<div class="cols2">
{why("\"Real-time\" must hold on normal hardware, not only on a Kaggle [[GPU]]. The timing test used a webcam video of random hand movements; timing does not depend on which signs are made.")}
{warn("One laptop only; not yet measured on a cheap phone or an old computer.", "Weakness")}
</div>
""")

slide("checks", "Sanity check: a toy sign language (appendix)", f"""
<div class="cols2">
<div>
  <p>Before trusting real data, we built a fake language: 20 words, where questions are shown <b>only</b> by raised eyebrows and "not" <b>only</b> by a head shake.</p>
  {grouped_vbars(["question|accuracy", "negation|accuracy"], [("no face", C_A, [68, 69]), ("with face", C_B, [100, 100])], w=460, h=270, ymax=100, fmt="{:.0f}%")}
  <p class="cap">68–69% = chance (always guessing the most common form).</p>
</div>
<div>
  {why("It proves the code works as designed. If the face model had failed here, a bug would be the cause, not [[ISL]]. These numbers test our implementation, not real [[ISL]].")}
  <div class="card"><h3>Also from the toy test</h3><p>Speed training lifted 2× [[BLEU-4]] from 16.1 to 53.7. And negation only worked after head pose got its <b>own</b> input layer: that is how we found that design rule.</p></div>
</div>
</div>
""")

slide("discussion", "Discussion: what the field should learn", f"""
<div class="cols3">
  <div class="card"><div class="ic">1️⃣</div><h3>State the split</h3><p>Splitting by clip vs by video roughly <b>doubles</b> iSign scores.</p></div>
  <div class="card"><div class="ic">2️⃣</div><h3>State the text clean-up</h3><p>Simplifying the correct sentences adds ≈0.8 [[BLEU-4]] to the same outputs.</p></div>
  <div class="card"><div class="ic">3️⃣</div><h3>Report several runs</h3><p>One run can differ from another by more than 0.5 [[BLEU-4]], larger than many published gains.</p></div>
</div>
<div class="callout">Our recommendation: iSign papers should state the split and text processing, report several seeds with paired tests, and add a meaning score. Our code releases our video-level split and the clean-up used for the comparison.</div>
{why("This turns our [[ISLiM]] analysis into something useful for the whole field, and journals value that kind of contribution.")}
""")

slide("discussion", "Limitations and ethics, said openly", f"""
<div class="cols2">
<div class="warn tall"><div class="whyt">⚠️ Limitations</div><ul class="bigl">
<li>Face points are noisy when hands cover the face.</li>
<li>Question and "not" labels come from English text, not from people labelling the signing.</li>
<li>Live streams join clips from the same video.</li>
<li>The 2× test drops frames; on naturally fast clips the face gain is not larger.</li>
<li>One dataset, research use only; no study with Deaf users yet.</li>
</ul></div>
<div class="okb tall"><div class="whyt">✅ Ethics</div><ul class="bigl">
<li>Sign language technology should be built <b>with</b> Deaf communities.</li>
<li>The demo processes video on the laptop and keeps only keypoints.</li>
<li>Errors could mislead in health or legal settings, so it is a research prototype, <b>not a replacement for interpreters</b>.</li>
</ul></div>
</div>
{why("Most venues require these sections, and listing weaknesses ourselves stops reviewers from treating them as hidden flaws.")}
""")

slide("summary", "Strengths and weaknesses on one page", f"""
<div class="cols2">
<div class="okb tall"><div class="whyt">✅ Strengths</div><ol class="bigl">
<li>A clear, checked research gap (face, speed, streaming), all three addressed.</li>
<li>Main claims backed by 3 runs per model and significance tests.</li>
<li>Honest: failed claims (normal-speed [[BLEU]], question recall) are stated.</li>
<li>Clean ablations: each system changes one thing.</li>
<li>A working real-time system on a laptop [[CPU]].</li>
<li>A look inside the gate, consistent across 9 models.</li>
</ol></div>
<div class="warn tall"><div class="whyt">⚠️ Weaknesses → our plan</div><ol class="bigl">
<li>Low absolute [[BLEU]] (≈2 on our split, 4.82 on [[ISLiM]]'s vs 5.85) → no state-of-the-art claim; the gap is explained.</li>
<li>Our own split → official [[WSLP]] test answers are hidden.</li>
<li>One run for the region ablations, two on [[ISLiM]]'s split.</li>
<li>Speed claim covers dropped frames, not yet real fast signers.</li>
<li>Automatic grammar labels, no user study → future work.</li>
</ol></div>
</div>
""")

slide("summary", "Revision sheet: every decision and its reason", f"""
<table class="tbl small">
<tr><th>Decision</th><th>Why</th></tr>
<tr><td>Keypoints, not raw video</td><td>Small, fast, private, provided by iSign</td></tr>
<tr><td>152 face points, not 468</td><td>Keep the grammar regions; drop cheeks and forehead</td></tr>
<tr><td>A gate for the face, starting closed</td><td>Face matters only sometimes; no worse than the baseline at the start</td></tr>
<tr><td>Head pose gets its own input layer</td><td>6 numbers would be drowned by 304 face numbers</td></tr>
<tr><td>Three time scales + speed training</td><td>Signers vary speed; meaning should not change with speed</td></tr>
<tr><td>[[T5]]-small decoder</td><td>Already knows English; comparable with other work; fast</td></tr>
<tr><td>Word dropout + [[InfoNCE]] loss</td><td>Stop the decoder ignoring the signing ("Page number 76")</td></tr>
<tr><td>Learned boundary detector</td><td>Pauses vanish at speed or with fluent signers</td></tr>
<tr><td>Split by video</td><td>No memorising of signers or topics: an honest test</td></tr>
<tr><td>3 runs + paired tests</td><td>Separate real gains from luck</td></tr>
<tr><td>Recall, not just accuracy</td><td>Questions and "not" are rare; accuracy hides failures</td></tr>
<tr><td>[[BERTScore]], not [[COMET]]</td><td>Checks meaning; [[COMET]] needs a written source sentence, ours is video</td></tr>
<tr><td>Natural-speed check, [[ISLiM]]-split runs</td><td>Answer the obvious reviewer questions before they are asked</td></tr>
</table>
""")

slide("summary", "Where the paper stands now", f"""
<div class="cols3">
  <div class="card"><div class="ic">📄</div><h3>[[IEEE]] Access version</h3><p>Main journal paper in the official template, 10 pages, all runs (1–12) included.</p></div>
  <div class="card"><div class="ic">🗂</div><h3>[[IEEE]] conference version</h3><p>Same content in the two-column conference layout of the group's earlier paper.</p></div>
  <div class="card"><div class="ic">📘</div><h3>Explanations</h3><p>The written explanation, the complete project guide, and this visual deck.</p></div>
</div>
<h3 style="margin-top:26px">Still to do (team)</h3>
<ol class="bigl">
<li>Funding line and author biographies (red TODO markers in the [[IEEE]] Access PDF).</li>
<li>Decide on the [[IEEE]] Access publication fee (about US$2,000) with Dr. Smriti.</li>
<li>Full proofread, cover letter, team review.</li>
<li>Optional: an [[ISL]] teacher checks about 100 translations.</li>
</ol>
""")

# ---------------------------------------------------------------- page assembly
CSS = """
@page { size: 1280px 720px; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; color: #191919; }
.slide { width: 1280px; height: 720px; padding: 40px 56px 34px; position: relative; page-break-after: always; overflow: hidden; background: #fff; }
.slide:last-child { page-break-after: auto; }
.bar { position: absolute; left: 0; top: 0; bottom: 0; width: 10px; background: linear-gradient(#257de0, #f47230); }
.tag { position: absolute; top: 16px; right: 56px; font-size: 13px; letter-spacing: .08em; text-transform: uppercase; color: #8a8a8a; }
.num { position: absolute; bottom: 14px; right: 56px; font-size: 13px; color: #9a9a9a; }
h2 { font-size: 34px; margin: 4px 0 20px; letter-spacing: -.01em; }
h3 { font-size: 19px; margin: 10px 0 6px; }
p, li, td { font-size: 17px; line-height: 1.38; }
p { margin: 6px 0 10px; }
.ab { color: #6b6b6b; font-weight: normal; font-size: .86em; }
h2 .ab, h3 .ab { font-size: .6em; }
.small, .small p { font-size: 14.5px; color: #444; }
.foot { font-size: 14.5px; color: #555; margin-top: 14px; }
.cap { font-size: 13.5px; color: #555; margin: 2px 0 8px; }
code { background: #f2f2f2; padding: 1px 5px; border-radius: 4px; font-size: .9em; }
.cols2 { display: grid; grid-template-columns: 1fr 1fr; gap: 30px; }
.cols2w { display: grid; grid-template-columns: 1.25fr 1fr; gap: 30px; align-items: start; }
.cols3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 22px; }
.cols4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 14px; }
.cols5 { display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; }
.card { background: #fafafa; border: 1px solid #ececec; border-radius: 14px; padding: 14px 18px; margin-bottom: 12px; }
.card.center, .card.c { text-align: center; }
.card .ic { font-size: 34px; }
.card h3 { margin-top: 4px; }
.mini { background: #f6f6f6; border-radius: 10px; padding: 10px 14px; font-size: 16px; }
.why, .warn, .okb { border-radius: 12px; padding: 10px 16px; margin: 10px 0; font-size: 16px; line-height: 1.38; }
.why { background: #fff8e1; border-left: 6px solid #f2a600; }
.warn { background: #fdeeee; border-left: 6px solid #ec4647; }
.okb { background: #e9f7ef; border-left: 6px solid #008a17; }
.why ul, .warn ul, .okb ul { margin: 4px 0; padding-left: 20px; }
.why li, .warn li, .okb li { font-size: 16px; }
.whyt { font-weight: 700; margin-bottom: 3px; font-size: 15px; }
.tall { min-height: 300px; }
.bigl li { font-size: 17.5px; margin: 6px 0; }
.callout { background: #eef4fd; border-radius: 12px; padding: 14px 20px; font-size: 18px; margin: 18px 0 10px; }
.flow { display: flex; align-items: stretch; gap: 6px; }
.fbox { flex: 1; border-radius: 12px; padding: 12px 10px; text-align: center; display: flex; flex-direction: column; justify-content: center; border: 1px solid #e2e2e2; }
.fbox b { font-size: 17px; } .fbox span { font-size: 13.5px; color: #555; margin-top: 4px; }
.farrow { display: flex; align-items: center; font-size: 22px; color: #9a9a9a; }
.under { display: flex; gap: 40px; margin-top: 16px; justify-content: center; }
.under .fbox { flex: none; }
.tbl { border-collapse: collapse; width: 100%; margin: 6px 0 10px; }
.tbl th { text-align: left; font-size: 15px; color: #555; border-bottom: 2px solid #ddd; padding: 6px 10px; }
.tbl td { border-bottom: 1px solid #eee; padding: 7px 10px; vertical-align: top; }
.tbl.small td { font-size: 15px; padding: 5px 10px; }
.tbl.big td { font-size: 17px; }
.tbl td.arr { font-size: 24px; color: #9a9a9a; vertical-align: middle; }
.tbl td.g { color: #00701a; font-weight: 600; } .tbl td.o { color: #b56a00; font-weight: 600; }
.tbl.ex2 td { font-size: 17px; padding: 6px 10px; } .tbl.ex2 tr.sep td { border-top: 2px solid #ccc; }
.gloss { display: grid; grid-template-columns: 1fr 1fr; gap: 12px 28px; }
.gloss div { background: #fafafa; border-radius: 12px; padding: 10px 16px; border: 1px solid #eee; }
.gloss b { font-size: 18px; } .gloss p { margin: 3px 0 0; font-size: 15.5px; }
.ex { background: #f6f6f6; border-radius: 10px; padding: 8px 14px; margin: 6px 0; font-size: 17px; font-family: Georgia, serif; }
.ex.bad { background: #fdeeee; }
.ex mark { background: #ffe1c7; border-radius: 4px; padding: 0 3px; }
.lbl { display: inline-block; width: 70px; font-family: -apple-system, Helvetica, sans-serif; font-size: 13px; color: #777; }
.arrowdown { text-align: center; color: #999; }
.steps li { font-size: 16px; margin: 4px 0; }
.ci { position: relative; height: 70px; margin: 8px 0 14px; }
.ciaxis { position: absolute; left: 0; right: 0; top: 24px; height: 2px; background: #ccc; }
.cizero { position: absolute; left: 30%; top: 8px; height: 34px; border-left: 2px dashed #999; padding-left: 4px; font-size: 13px; color: #777; }
.cibar { position: absolute; top: 18px; height: 14px; background: #f47230; border-radius: 7px; }
.cilab { position: absolute; top: 40px; font-size: 13.5px; color: #444; }
.split { display: flex; gap: 22px; margin: 8px 0; }
.sp { background: #fafafa; border: 1px solid #eee; border-radius: 10px; padding: 8px 12px; }
.spt { font-size: 14px; font-weight: 600; margin-bottom: 6px; }
.vids { display: flex; flex-wrap: wrap; gap: 5px; max-width: 280px; }
.v { width: 22px; height: 16px; border-radius: 3px; display: inline-block; }
.v.tr { background: #257de0; } .v.te { background: #f47230; } .v.mix { background: linear-gradient(90deg, #257de0 50%, #f47230 50%); }
.eq { font-size: 40px; font-family: Georgia, serif; text-align: center; margin: 10px 0 8px; }
.valve { display: flex; align-items: center; justify-content: center; gap: 8px; margin: 14px 0; }
.vbox { border-radius: 10px; padding: 12px 16px; font-size: 20px; border: 1px solid #ddd; }
.vplus { font-size: 26px; color: #888; }
.scales div { display: flex; align-items: center; gap: 4px; margin: 7px 0; }
.scales span { width: 150px; font-size: 14.5px; color: #555; }
.tk { width: 22px; height: 22px; border-radius: 5px; background: #eee; display: inline-block; }
.tk.on { background: #00b894; }
.big { display: inline-block; margin: 6px 22px 8px 0; vertical-align: top; }
.bn { font-size: 46px; font-weight: 800; letter-spacing: -.02em; line-height: 1.05; }
.bl { font-size: 15px; color: #555; max-width: 260px; }
.bigrow { display: flex; align-items: center; gap: 10px; margin: 8px 0; }
.barrow { font-size: 30px; color: #999; margin-right: 18px; }
.tline { display: flex; height: 36px; margin: 10px 0 2px; font-size: 14px; }
.tline span { display: flex; align-items: center; justify-content: center; border-radius: 6px; color: #fff; }
.tline .s1 { background: #257de0; width: 200px; } .tline .s2 { background: #00b894; width: 200px; }
.tline .pz { background: repeating-linear-gradient(45deg, #eee, #eee 6px, #fafafa 6px, #fafafa 12px); color: #555; width: 110px; }
.tline .h { width: 100px; } .tline .pz.h { width: 55px; }
.ladder { display: flex; align-items: stretch; gap: 6px; margin: 10px 0 14px; }
.rung { flex: 1; border: 2px solid #ddd; border-radius: 12px; padding: 12px; text-align: center; background: #fff; }
.rung b { display: block; font-size: 17px; } .rung span { font-size: 14px; color: #555; }
.dots { display: grid; grid-template-columns: repeat(20, 22px); gap: 6px; margin: 10px 0; }
.d { width: 22px; height: 22px; border-radius: 50%; background: #d7e6f8; display: inline-block; }
.d.q { background: #f47230; } .d.inl { width: 14px; height: 14px; vertical-align: middle; }
.grid22 { display: grid; grid-template-columns: 110px 1fr 1fr; gap: 8px; margin: 8px 0 12px; }
.gh { font-size: 14.5px; color: #555; display: flex; align-items: center; justify-content: center; text-align: center; }
.gc { background: #f3f3f3; border-radius: 10px; text-align: center; font-size: 30px; font-weight: 800; padding: 10px; }
.gc small { display: block; font-size: 13px; font-weight: 500; color: #555; }
.gc.bad { background: #fdeeee; color: #c62828; } .gc.good { background: #e9f7ef; color: #00701a; }
.timeline { display: flex; gap: 20px; margin-bottom: 12px; }
.tl { flex: 1; border: 1px solid #e5e5e5; border-radius: 12px; padding: 10px 16px; background: #fafafa; }
.tl.now { background: #fff1e8; border-color: #f7c6a8; }
.tld { font-size: 13px; text-transform: uppercase; letter-spacing: .08em; color: #888; }
.tl p { margin: 2px 0; font-size: 15.5px; }
.budget { display: flex; height: 54px; border-radius: 10px; overflow: hidden; border: 1px solid #ddd; margin: 12px 0 4px; }
.bseg { display: flex; align-items: center; justify-content: center; font-size: 14.5px; padding: 0 8px; white-space: nowrap; }
.chart text { font-family: -apple-system, Helvetica, Arial, sans-serif; }
.chart .ax { font-size: 13px; fill: #5c5c5c; } .chart .axb { font-size: 14.5px; fill: #191919; font-weight: 600; }
.chart .val { font-size: 13px; fill: #191919; font-weight: 600; } .chart .valb { font-size: 15px; fill: #191919; font-weight: 700; }
.chart .lg { font-size: 14px; fill: #191919; }
.cover { height: 100%; display: flex; flex-direction: column; justify-content: center; }
.cover .kicker { font-size: 18px; color: #f47230; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }
.cover h1 { font-size: 88px; margin: 6px 0 4px; letter-spacing: -.03em; }
.cover .sub { font-size: 25px; color: #333; max-width: 1050px; }
.cover .authors { margin-top: 24px; font-size: 19px; } .cover .authors span { color: #666; font-size: 16px; }
.cover .howto { margin-top: 28px; background: #f6f6f6; border-radius: 14px; padding: 14px 22px; max-width: 1100px; }
.cover .howto li { font-size: 16.5px; }
"""


def build():
    pages = []
    for i, (tag, title, body) in enumerate(S, 1):
        inner = (f'<h2>{title}</h2>' if title else "") + body
        inner = expand(inner)
        pages.append(f'<section class="slide"><div class="bar"></div>'
                     f'{"<div class=tag>" + tag + "</div>" if tag != "cover" else ""}'
                     f'{inner}<div class="num">{i} / {len(S)}</div></section>')
    probs = check(pages)
    if probs:
        print("short forms without a full form on the same slide:", probs)
        sys.exit(1)
    OUT_HTML.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>FaST-ISL visual explanation</title>'
                        f'<style>{CSS}</style></head><body>{"".join(pages)}</body></html>', encoding="utf-8")
    OUT_PDF.parent.mkdir(exist_ok=True)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()], check=True, capture_output=True)
    print(f"{len(S)} slides → {OUT_PDF}")


if __name__ == "__main__":
    build()
