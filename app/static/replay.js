// FaST-ISL replay demo client.
const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const COL = { b0: "#257de0", fmbh: "#f47230", gate: "#00b894" };
const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [9, 10]];
const HAND = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const ASPECT = 1;   // iSign pose files are already in square units (face width/height ≈ 0.88 raw)
let FACE_USED = new Set();
let speed = 1, current = null, anim = null, reqId = 0;

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const el = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
};

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === t.dataset.tab));
  if (t.dataset.tab === "proof") loadProof();
}));

// ---------------------------------------------------------------- status
fetch("/api/status").then((r) => r.json()).then((s) => {
  $("liveLink").href = `${location.protocol}//${location.hostname}:${s.live_port || 8000}/`;
  FACE_USED = new Set(s.face_used);
  const m = s.models;
  const ok = (b) => b ? '<b class="ok">ready</b>' : '<b class="bad">missing</b>';
  $("status").innerHTML = `test clips: ${s.clips ? `<b class="ok">${s.clips}</b>` : '<b class="bad">missing</b>'} · ` +
    `B0: ${ok(m.b0.ready)} · F-MBH: ${ok(m.fmbh.ready)} · boundary detector: ${ok(s.boundary)}`;
  $("b0Label").textContent = m.b0.label;
  $("fmbhLabel").textContent = m.fmbh.label;
  if (!s.clips) $("stageMsg").textContent = "demo/data/demo_clips.npz is missing: run kaggle/3_demo_export.ipynb first";
});

// ---------------------------------------------------------------- drawing
function bbox(frames) {
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  for (const f of frames) for (const k of ["pose", "face", "left_hand", "right_hand"]) for (const p of f[k] || []) {
    if (p[0] <= 0 && p[1] <= 0) continue;
    x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]);
  }
  if (x1 <= x0) return [0, 0, 1, 1];
  return [x0, y0, x1, y1];
}

function makeDrawer(canvas, frames) {
  const g = canvas.getContext("2d");
  const [x0, y0, x1, y1] = bbox(frames);
  const W = canvas.width, H = canvas.height, pad = 30;
  const bw = (x1 - x0) * ASPECT, bh = (y1 - y0);
  const s = Math.min((W - 2 * pad) / bw, (H - 2 * pad) / bh);
  const ox = (W - bw * s) / 2, oy = (H - bh * s) / 2;
  const P = (p) => [ox + (p[0] - x0) * ASPECT * s, oy + (p[1] - y0) * s];
  const good = (p) => p && (p[0] > 0 || p[1] > 0);
  return (f) => {
    g.fillStyle = "#111318"; g.fillRect(0, 0, W, H);
    const lines = (pts, pairs, color, w) => {
      g.strokeStyle = color; g.lineWidth = w; g.lineCap = "round";
      for (const [a, b] of pairs) {
        if (!good(pts[a]) || !good(pts[b])) continue;
        const [ax, ay] = P(pts[a]), [bx, by] = P(pts[b]);
        g.beginPath(); g.moveTo(ax, ay); g.lineTo(bx, by); g.stroke();
      }
    };
    if (f.pose) lines(f.pose, BONES, "rgba(235,236,240,0.85)", 5);
    if (f.face) f.face.forEach((p, i) => {
      if (!good(p)) return;
      const [x, y] = P(p);
      const used = FACE_USED.has(i);
      g.fillStyle = used ? COL.fmbh : "rgba(200,203,210,0.55)";
      const r = used ? 2.6 : 1.6;
      g.beginPath(); g.arc(x, y, r, 0, 7); g.fill();
    });
    if (f.left_hand) lines(f.left_hand, HAND, "#7dd3fc", 3);
    if (f.right_hand) lines(f.right_hand, HAND, "#c4b5fd", 3);
  };
}

function play(canvas, frames, fps, onFrame, onEnd) {
  if (anim) cancelAnimationFrame(anim);
  const draw = makeDrawer(canvas, frames);
  const t0 = performance.now();
  const step = () => {
    const i = Math.min(frames.length - 1, Math.floor((performance.now() - t0) / 1000 * fps));
    draw(frames[i]);
    onFrame && onFrame(i);
    if (i < frames.length - 1) anim = requestAnimationFrame(step);
    else { anim = null; onEnd && onEnd(); }
  };
  step();
}

function speak(text) {
  if (!$("speak").checked || !text || !window.speechSynthesis) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  const v = speechSynthesis.getVoices().find((v) => v.lang === "en-IN") || speechSynthesis.getVoices().find((v) => v.lang.startsWith("en"));
  if (v) u.voice = v;
  speechSynthesis.speak(u);
}

// ---------------------------------------------------------------- 1. live demo
fetch("/api/clips").then((r) => r.json()).then((d) => {
  const box = $("picker");
  for (const g of d.groups) {
    const sec = document.createElement("div");
    sec.className = "group";
    sec.innerHTML = `<h4>${esc(g.title)}</h4><p>${esc(g.note)}</p>`;
    for (const c of g.clips) {
      const b = document.createElement("button");
      b.className = "clip"; b.disabled = !c.available; b.dataset.uid = c.uid;
      const tags = [c.tags.negation ? "negation" : "", c.tags.question ? "question" : ""].filter(Boolean).join(", ");
      b.innerHTML = `${esc(c.reference)}<small>${c.seconds ?? "?"} s${tags ? " · " + tags : ""}</small>`;
      b.addEventListener("click", () => pick(c.uid));
      sec.appendChild(b);
    }
    box.appendChild(sec);
  }
  const sp = $("streamPick");
  for (const s of d.streams) {
    const o = document.createElement("option");
    o.value = s.id; o.disabled = !s.available;
    o.textContent = `${s.title}: ${s.n} sentences`;
    sp.appendChild(o);
  }
});

document.querySelectorAll("[data-speed]").forEach((b) => b.addEventListener("click", () => {
  speed = +b.dataset.speed;
  document.querySelectorAll("[data-speed]").forEach((x) => x.classList.toggle("on", x === b));
  if (current) pick(current.uid);
}));
$("replay").addEventListener("click", () => current && show(current, true));

function setPending(msg) {
  for (const k of ["b0", "fmbh"]) {
    $(k + "Text").textContent = msg; $(k + "Text").className = "txt pending"; $(k + "Meta").innerHTML = "";
  }
}

async function pick(uid) {
  document.querySelectorAll(".clip").forEach((b) => b.classList.toggle("on", b.dataset.uid === uid));
  const my = ++reqId;
  $("stageMsg").hidden = false; $("stageMsg").textContent = "Both models are translating on this laptop…";
  setPending("translating…");
  $("refText").textContent = "–";
  $("replay").disabled = true;
  const r = await fetch(`/api/clip/${encodeURIComponent(uid)}?speed=${speed}`);
  if (my !== reqId) return;
  if (!r.ok) { $("stageMsg").textContent = "Could not load this clip"; return; }
  current = await r.json();
  show(current, false);
}

function show(c, isReplay) {
  $("stageMsg").hidden = true;
  $("replay").disabled = false;
  $("refText").textContent = c.reference;
  setPending("watching the signer…");
  drawGate(c);
  play($("canvas"), c.frames, c.fps, (i) => {
    $("clock").textContent = `${speed}× · ${(i / c.fps).toFixed(1)} s / ${((c.frames.length - 1) / c.fps).toFixed(1)} s`;
    moveGateHead(i, c.frames.length);
  }, () => {
    for (const k of ["b0", "fmbh"]) fillModel(k, c.models[k], c);
    if (c.models.fmbh && c.models.fmbh.available) speak(c.models.fmbh.text);
  });
}

function fillModel(k, m, c) {
  const t = $(k + "Text"), meta = $(k + "Meta");
  t.className = "txt";
  const tags = [];
  if (!m || !m.available) {
    if (!m || !m.saved) { t.className = "txt pending"; t.textContent = "model file not on this laptop"; meta.innerHTML = ""; return; }
    // no model file here: show the translation saved when this model was evaluated on Kaggle
    t.textContent = m.saved;
    if (m.chrf !== null && m.chrf !== undefined) tags.push(`<span class="tag">chrF ${m.chrf.toFixed(1)}</span>`);
    tags.push('<span class="tag">saved output from the Kaggle test run</span>');
  } else {
    t.textContent = m.text;
    if (m.chrf !== null) tags.push(`<span class="tag">chrF ${m.chrf.toFixed(1)}</span>`);
    tags.push(`<span class="tag">translated now: ${m.ms} ms on the laptop CPU</span>`);
    if (m.saved !== null && m.saved !== undefined && m.matches_saved) tags.push('<span class="tag ok">✓ same as the Kaggle test run</span>');
  }
  if (c.tags.negation) tags.push(m.negation ? '<span class="tag ok">keeps the negation</span>' : '<span class="tag bad">negation lost</span>');
  let html = tags.join("");
  if (m.available && m.saved && !m.matches_saved)
    html += `<div class="note">Kaggle test run (clips translated in batches): “${esc(m.saved)}”</div>`;
  meta.innerHTML = html;
}

// gate strip: one bar per frame, axis 0..1
function drawGate(c) {
  const g = c.models.fmbh && c.models.fmbh.gate;
  const svg = $("gate");
  svg.innerHTML = "";
  $("gateBox").hidden = !g;
  if (!g) return;
  const W = 640, H = 70, top = 6, bot = 64, left = 26;
  const y = (v) => bot - v * (bot - top);
  for (const v of [0, 0.5, 1]) {
    el("line", { x1: left, x2: W, y1: y(v), y2: y(v), stroke: "#e3e1da", "stroke-width": 1 }, svg);
    const t = el("text", { x: left - 4, y: y(v) + 4, "text-anchor": "end", "font-size": 10, fill: "#5f646d" }, svg);
    t.textContent = v;
  }
  const n = g.length, bw = (W - left) / n;
  g.forEach((v, i) => el("rect", { x: left + i * bw + 0.5, y: y(v), width: Math.max(1, bw - 1), height: bot - y(v), fill: COL.gate, rx: 1 }, svg));
  el("line", { id: "gateHead", x1: left, x2: left, y1: top - 4, y2: bot, stroke: "#1d1f24", "stroke-width": 2 }, svg);
  svg.dataset.left = left; svg.dataset.n = n;
}
function moveGateHead(i, nFrames) {
  const h = document.getElementById("gateHead");
  if (!h) return;
  const left = 26, W = 640;
  const x = left + (i + 0.5) / nFrames * (W - left);
  h.setAttribute("x1", x); h.setAttribute("x2", x);
}

// ---------------------------------------------------------------- 2. continuous signing
let sspeed = 1;
document.querySelectorAll("[data-sspeed]").forEach((b) => b.addEventListener("click", () => {
  sspeed = +b.dataset.sspeed;
  document.querySelectorAll("[data-sspeed]").forEach((x) => x.classList.toggle("on", x === b));
}));

$("streamGo").addEventListener("click", async () => {
  const id = $("streamPick").value;
  if (!id) return;
  $("streamGo").disabled = true;
  $("sMsg").hidden = false; $("sMsg").textContent = "Cutting the stream into sentences and translating each piece…";
  $("captions").innerHTML = "";
  $("streamInfo").textContent = "";
  const r = await fetch(`/api/stream/${encodeURIComponent(id)}?speed=${sspeed}`);
  $("streamGo").disabled = false;
  if (!r.ok) { $("sMsg").textContent = "Stream clips are not available"; return; }
  const s = await r.json();
  $("sMsg").hidden = true;
  const n = s.frames.length;
  drawTimeline(s);
  let shown = 0;
  play($("scanvas"), s.frames, s.fps, (i) => {
    $("sclock").textContent = `${sspeed}× · ${(i / s.fps).toFixed(1)} s`;
    const h = document.getElementById("tlHead");
    if (h) { const x = 10 + (i + 0.5) / n * 620; h.setAttribute("x1", x); h.setAttribute("x2", x); }
    while (shown < s.pieces.length && s.pieces[shown].end <= i + 1) addCaption(s, shown++);
  }, () => {
    while (shown < s.pieces.length) addCaption(s, shown++);
    const ch = s.chrf;
    $("streamInfo").textContent = `${s.pieces.length} pieces found for ${s.gold.length} true sentences (${s.segmenter} detector). ` +
      `Whole-stream chrF: F-MBH ${ch.fmbh ?? "–"}, B0 ${ch.b0 ?? "–"}.`;
    const li = document.createElement("li");
    li.innerHTML = `<b>Reference (what was signed)</b><br>${s.gold.map((g) => esc(g.text)).join(" ")}`;
    $("captions").appendChild(li);
  });
});

function addCaption(s, k) {
  const p = s.pieces[k];
  const li = document.createElement("li");
  let html = `<span class="small">piece ${k + 1} · ${(p.start / s.fps).toFixed(1)}–${(p.end / s.fps).toFixed(1)} s</span>`;
  if (p.fmbh) html += `<div class="row f"><b>F-MBH</b><span>${esc(p.fmbh.text)}</span></div>`;
  if (p.b0) html += `<div class="row b0"><b>B0</b><span>${esc(p.b0.text)}</span></div>`;
  li.innerHTML = html;
  $("captions").appendChild(li);
  if (p.fmbh) speak(p.fmbh.text);
}

function drawTimeline(s) {
  const svg = $("timeline");
  svg.innerHTML = "";
  const n = s.frames.length, X = (f) => 10 + f / n * 620;
  s.gold.forEach((g, i) => {
    const r = el("rect", { x: X(g.start), y: 14, width: Math.max(2, X(g.end) - X(g.start) - 2), height: 22, rx: 4, fill: "#c9c6bd" }, svg);
    el("title", {}, r).textContent = g.text;
    const t = el("text", { x: X(g.start) + 4, y: 29, "font-size": 11, fill: "#1d1f24" }, svg);
    t.textContent = i + 1;
  });
  s.pieces.forEach((p) => el("line", { x1: X(p.end), x2: X(p.end), y1: 8, y2: 42, stroke: COL.gate, "stroke-width": 3 }, svg));
  for (let sec = 0; sec <= n / s.fps; sec += 5) {
    const t = el("text", { x: X(sec * s.fps), y: 62, "font-size": 10, fill: "#5f646d", "text-anchor": "middle" }, svg);
    t.textContent = sec + " s";
  }
  el("line", { id: "tlHead", x1: 10, x2: 10, y1: 4, y2: 48, stroke: "#1d1f24", "stroke-width": 2 }, svg);
}

// ---------------------------------------------------------------- 3. behind the scenes
let proofLoaded = false, rcSpeed = 1;
const fmt = (d) => new Date(d + "T00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" });
async function loadProof() {
  if (proofLoaded) return;
  proofLoaded = true;
  const d = await (await fetch("/api/proof")).json();
  const first = d.commits[0], last = d.commits[d.commits.length - 1];
  const kpi = (v, l) => `<div class="kpi"><b>${v}</b><span>${l}</span></div>`;
  $("kpis").innerHTML = [
    kpi(d.runs.length, "models trained from scratch"),
    kpi(Math.round(d.gpu_hours), "GPU hours of training (Kaggle T4)"),
    kpi(d.epochs, "training epochs in total"),
    kpi("5,325", "unseen test sentences per model"),
    kpi(d.commits.length, `Git commits${first ? ` (${fmt(first.date)} – ${fmt(last.date)})` : ""}`),
  ].join("");

  curveChart(d.curves);

  const t = $("runsTable");
  t.innerHTML = `<tr><th>Model</th><th>What it tests</th><th class="num">Epochs</th><th class="num">GPU hours</th>
    <th class="num">BLEU-4 at 1×</th><th class="num">BLEU-4 at 2×</th><th class="num">chrF at 1×</th><th class="num">Test sentences</th></tr>` +
    d.runs.map((r) => `<tr class="${r.folder === "F_mouth_brows_head" ? "final" : r.folder === "B0_body_hands" ? "base" : ""}">
      <td>${esc(r.name)}</td><td>${esc(r.what)}</td><td class="num">${r.epochs}</td><td class="num">${r.hours.toFixed(1)}</td>
      <td class="num">${r.bleu4_1x.toFixed(2)}</td><td class="num">${r.bleu4_2x.toFixed(2)}</td><td class="num">${r.chrf_1x.toFixed(1)}</td><td class="num">${r.n_test.toLocaleString()}</td></tr>`).join("");

  // significance: count seed pairs where the face model is significantly better (p < 0.05)
  const groups = {};
  for (const s of d.significance) {
    const fam = s.B.replace(/_seed\d$/, "").replace("ISLIM_FMBH", "F-MBH").replace("F_mouth_brows_head", "F-MBH");
    const key = `${s.split}|${fam}|${s.speed}`;
    (groups[key] ||= { split: s.split, fam, speed: s.speed, n: 0, win: 0, d: [] });
    groups[key].n++; groups[key].d.push(s.delta);
    if (s.p < 0.05 && s.delta > 0) groups[key].win++;
  }
  $("sig").innerHTML = `<p>Each test compares one baseline run with one face-model run on the same test sentences (paired bootstrap, 1,000 resamples). With 3 seeds each, that is 9 pairs.</p>
    <table><tr><th>Data split</th><th>Face model vs baseline B0</th><th class="num">Speed</th><th class="num">Pairs significantly better</th><th class="num">BLEU-4 gain</th></tr>` +
    Object.values(groups).map((g) => `<tr><td>${g.split}</td><td>${g.fam}</td><td class="num">${g.speed}×</td>
      <td class="num"><b>${g.win} of ${g.n}</b></td><td class="num">${Math.min(...g.d).toFixed(2)} to ${Math.max(...g.d).toFixed(2)}</td></tr>`).join("") +
    `</table><p>At 2× every pair is significant; at normal speed the gain depends on the seed. The paper reports exactly this.</p>`;

  $("commits").innerHTML = d.commits.slice().reverse().map((c) => `<li><span>${c.date}</span><div>${esc(c.msg)}</div></li>`).join("");

  if (d.bench) {
    const b = d.bench, tr = b.translator_per_sentence;
    const keys = Object.keys(tr);
    $("bench").innerHTML = `Measured on this laptop's CPU (Apple M3, no GPU): keypoints ${b.mediapipe_per_frame.mean_ms} ms per frame, boundary detector ${b.boundary_per_frame.mean_ms} ms per frame, ` +
      `translation ${tr[keys[0]].mean_ms.toFixed(0)}–${tr[keys[keys.length - 1]].mean_ms.toFixed(0)} ms per sentence. Signing is read at 10 frames per second, so this keeps up in real time.`;
  }

  const sel = $("rcRun");
  sel.innerHTML = d.runs.map((r) => `<option value="${r.folder}" ${r.folder === "F_mouth_brows_head" ? "selected" : ""}>${esc(r.name)}</option>`).join("");
}

document.querySelectorAll("[data-rc]").forEach((b) => b.addEventListener("click", () => {
  rcSpeed = +b.dataset.rc;
  document.querySelectorAll("[data-rc]").forEach((x) => x.classList.toggle("on", x === b));
}));
$("rcGo").addEventListener("click", async () => {
  $("rcOut").textContent = "recomputing…";
  const r = await (await fetch(`/api/recheck/${$("rcRun").value}?speed=${rcSpeed}`)).json();
  const same = r.bleu4 === r.reported_bleu4;
  $("rcOut").innerHTML = `<p>From ${r.n.toLocaleString()} saved predictions (${r.ms} ms):
    <span class="big">BLEU-4 ${r.bleu4.toFixed(2)}</span> · chrF ${r.chrf.toFixed(2)}<br>
    Reported in results: BLEU-4 ${r.reported_bleu4.toFixed(2)} · chrF ${r.reported_chrf.toFixed(2)}
    ${same ? '<span class="tag ok">✓ identical</span>' : '<span class="tag bad">differs</span>'}</p>
    <p class="small">First examples:<br>${r.examples.map((e) => `reference: “${esc(e.reference)}” → model: “${esc(e.prediction)}”`).join("<br>")}</p>`;
});

function niceMax(v) {
  const steps = [0.5, 1, 2, 2.5, 5];
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const s of steps) if (s * p * 4 >= v) return { max: s * p * 4, step: s * p };
  return { max: v, step: v / 4 };
}

function curveChart(curves) {
  const series = [["B0_body_hands", "Baseline B0 (no face)", COL.b0], ["F_mouth_brows_head", "F-MBH (face)", COL.fmbh]];
  const W = 600, H = 280, L = 44, R = 130, T = 12, B = 36;
  const all = series.flatMap(([k]) => (curves[k] || []).map((e) => e.val_bleu4));
  if (!all.length) return;
  const nEp = Math.max(...series.map(([k]) => (curves[k] || []).length));
  const { max, step } = niceMax(Math.max(...all));
  const X = (e) => L + (e - 1) / (nEp - 1) * (W - L - R), Y = (v) => T + (1 - v / max) * (H - T - B);
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("class", "chart");
  for (let v = 0; v <= max + 1e-9; v += step) {
    el("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "#ecebe6" }, svg);
    el("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, svg).textContent = +v.toFixed(2);
  }
  for (let e = 1; e <= nEp; e += (nEp > 10 ? 2 : 1)) el("text", { x: X(e), y: H - B + 16, "text-anchor": "middle" }, svg).textContent = e;
  el("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, svg).textContent = "epoch";
  const tip = document.querySelector(".tip") || document.body.appendChild(Object.assign(document.createElement("div"), { className: "tip" }));
  const labels = [];
  for (const [k, name, c] of series) {
    const pts = curves[k] || [];
    if (!pts.length) continue;
    el("polyline", { points: pts.map((p) => `${X(p.epoch)},${Y(p.val_bleu4)}`).join(" "), fill: "none", stroke: c, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
    for (const p of pts) {
      el("circle", { cx: X(p.epoch), cy: Y(p.val_bleu4), r: 3, fill: c, stroke: "#fff", "stroke-width": 1.5 }, svg);
      const hit = el("circle", { cx: X(p.epoch), cy: Y(p.val_bleu4), r: 10, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", (ev) => { tip.style.display = "block"; tip.style.left = ev.clientX + 12 + "px"; tip.style.top = ev.clientY + 12 + "px";
        tip.textContent = `${name} · epoch ${p.epoch}: BLEU-4 ${p.val_bleu4.toFixed(2)}, chrF ${p.val_chrf.toFixed(1)}`; });
      hit.addEventListener("mouseleave", () => { tip.style.display = "none"; });
    }
    const lastP = pts[pts.length - 1];
    labels.push({ y: Y(lastP.val_bleu4), x: X(lastP.epoch), text: `${name.split(" (")[0]} ${lastP.val_bleu4.toFixed(2)}` });
  }
  labels.sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < 16) labels[i].y = labels[i - 1].y + 16;
  for (const l of labels) el("text", { x: l.x + 8, y: l.y + 4, class: "lab" }, svg).textContent = l.text;
  const box = $("curve");
  box.innerHTML = `<div class="legend">${series.map(([, n, c]) => `<span><i style="background:${c}"></i>${n}</span>`).join("")}</div>`;
  box.appendChild(svg);
}

// deep links, e.g. /#clip=9e2c92e2b0b0-73&speed=2  or  /#tab=proof  or  /#stream=PSUME_70xMs
(function deepLink() {
  const h = new URLSearchParams(location.hash.slice(1));
  if (h.get("speed")) { speed = +h.get("speed"); document.querySelectorAll("[data-speed]").forEach((x) => x.classList.toggle("on", +x.dataset.speed === speed)); }
  const tab = h.get("tab") || (h.get("stream") ? "stream" : null);
  if (tab) document.querySelector(`.tab[data-tab="${tab}"]`)?.click();
  if (h.get("clip")) setTimeout(() => pick(h.get("clip")), 300);
  if (h.get("stream")) setTimeout(() => { $("streamPick").value = h.get("stream"); $("streamGo").click(); }, 500);
})();
