// FaST-ISL live camera client: webcam -> JPEG frames over WebSocket -> keypoints + sentences back.
const $ = (id) => document.getElementById(id);
const FPS = 10;
const ORANGE = "#f47230";
let ws = null, stream = null, timer = null, waiting = false, modelLoaded = false;
let sent = 0, fpsT0 = performance.now(), sentences = 0, FACE_USED = new Set();

document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === t.dataset.tab));
}));

const status = fetch("/api/status").then((r) => r.json()).then((s) => {
  modelLoaded = s.model_loaded;
  FACE_USED = new Set(s.face_used || []);
  $("banner").hidden = modelLoaded;
  $("translateToggle").disabled = !modelLoaded;
  $("replayLink").href = `${location.protocol}//${location.hostname}:${s.replay_port}/`;
  return s;
});

function setPill(state, label) {
  const p = $("pill");
  p.className = "pill " + state;
  p.textContent = label;
}

function speak(text) {
  if (!$("speak").checked || !text || !window.speechSynthesis) return;
  const u = new SpeechSynthesisUtterance(text);
  const v = speechSynthesis.getVoices().find((v) => v.lang === "en-IN") ||
            speechSynthesis.getVoices().find((v) => v.lang.startsWith("en"));
  if (v) u.voice = v;
  speechSynthesis.speak(u);
}

function addLine(list, text, meta, cls) {
  const hint = list.querySelector(".hint");
  if (hint) hint.remove();
  const li = document.createElement("li");
  if (cls) li.className = cls;
  li.textContent = text;
  const s = document.createElement("small");
  s.textContent = meta;
  li.appendChild(s);
  list.appendChild(li);
  list.scrollTop = list.scrollHeight;
}

const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [9, 10]];
const HAND = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const good = (p) => p && (p[0] !== 0 || p[1] !== 0);

// Overlay on the camera image (landmarks in image units 0..1).
function drawOverlay(lm) {
  const c = $("overlay"), v = $("cam");
  c.width = v.videoWidth || 640;
  c.height = v.videoHeight || 480;
  const g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  const P = (p) => [p[0] * c.width, p[1] * c.height];
  const lines = (pts, pairs, color, w) => {
    g.strokeStyle = color; g.lineWidth = w; g.lineCap = "round";
    for (const [a, b] of pairs) {
      if (!good(pts[a]) || !good(pts[b])) continue;
      const [x1, y1] = P(pts[a]), [x2, y2] = P(pts[b]);
      g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
    }
  };
  if (lm.pose) lines(lm.pose, BONES, "rgba(255,255,255,0.75)", 3);
  if (lm.left_hand) lines(lm.left_hand, HAND, "#7dd3fc", 3);
  if (lm.right_hand) lines(lm.right_hand, HAND, "#c4b5fd", 3);
  if (lm.face) lm.face.forEach((p, i) => {
    const [x, y] = P(p);
    g.fillStyle = FACE_USED.has(i) ? ORANGE : "rgba(255,255,255,0.55)";
    const r = FACE_USED.has(i) ? 2.2 : 1.3;
    g.beginPath(); g.arc(x, y, r, 0, 7); g.fill();
  });
}

// "What the model reads": square units, centred on the shoulder midpoint, scaled by shoulder width
// (the normalisation in islt/features.py). Mirrored so it moves like a mirror, as the camera view does.
function drawModelView(m, emptyText = "no body in view") {
  const c = $("modelView"), g = c.getContext("2d");
  const W = c.width, H = c.height;
  g.fillStyle = "#111318"; g.fillRect(0, 0, W, H);
  const pose = m.pose;
  if (!pose || !good(pose[11]) || !good(pose[12])) {
    g.fillStyle = "#8a8f98"; g.font = "14px system-ui"; g.textAlign = "center";
    g.fillText(emptyText, W / 2, H / 2);
    return;
  }
  const cx = (pose[11][0] + pose[12][0]) / 2, cy = (pose[11][1] + pose[12][1]) / 2;
  const sw = Math.hypot(pose[11][0] - pose[12][0], pose[11][1] - pose[12][1]) || 1;
  const s = H / 3.4;                              // view spans about -1.5 .. +1.9 shoulder widths vertically
  const P = (p) => [W / 2 - ((p[0] - cx) / sw) * s, H * 0.45 + ((p[1] - cy) / sw) * s];
  const lines = (pts, pairs, color, w) => {
    g.strokeStyle = color; g.lineWidth = w; g.lineCap = "round";
    for (const [a, b] of pairs) {
      if (!good(pts[a]) || !good(pts[b])) continue;
      const [x1, y1] = P(pts[a]), [x2, y2] = P(pts[b]);
      g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
    }
  };
  lines(pose, BONES, "rgba(235,236,240,0.85)", 4);
  if (m.face) m.face.forEach((p, i) => {
    const [x, y] = P(p);
    const used = FACE_USED.has(i);
    g.fillStyle = used ? ORANGE : "rgba(200,203,210,0.5)";
    g.beginPath(); g.arc(x, y, used ? 2.2 : 1.3, 0, 7); g.fill();
  });
  if (m.left_hand) lines(m.left_hand, HAND, "#7dd3fc", 2.5);
  if (m.right_hand) lines(m.right_hand, HAND, "#c4b5fd", 2.5);
}

function setParts(parts) {
  document.querySelectorAll("#chips span").forEach((s) => s.classList.toggle("on", !!parts[s.dataset.part]));
}

function sendMode() {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ translate: $("translateToggle").checked }));
  $("modeNote").textContent = $("translateToggle").checked
    ? "Each detected sentence is translated by the final model (F-MBH). Experimental: the model learned from iSign's news signers, so expect wrong sentences for a new signer and room."
    : "Tracking only: every sentence you sign is detected and timed. Switch on translation to send each sentence to the model.";
}
$("translateToggle").onchange = sendMode;

async function start() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
  } catch (e) {
    $("stageEmpty").querySelector("p").textContent = "Camera permission was refused: " + e.message;
    return;
  }
  await status;
  $("cam").srcObject = stream;
  $("stageEmpty").hidden = true;
  $("startBtn").disabled = true;
  $("stopBtn").disabled = false;
  $("resetBtn").disabled = false;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "frame") {
      waiting = false;
      drawOverlay(m.landmarks);
      drawModelView(m.model);
      setParts(m.parts);
      $("trk").textContent = Math.round(m.track_ms);
      $("energy").style.width = Math.min(100, m.energy * 800) + "%";
      if (!$("pill").classList.contains("translating")) setPill(m.signing ? "signing" : "idle", m.signing ? "Signing…" : "Idle");
    } else if (m.type === "translating") {
      setPill("translating", "Translating…");
    } else if (m.type === "caption") {
      sentences += 1;
      $("count").textContent = sentences;
      if (m.translated) {
        addLine($("transcript"), m.text || "(no output)", `sentence ${sentences} · ${m.duration_s} s of signing · ${m.latency_ms} ms`);
        $("lat").textContent = m.latency_ms;
        speak(m.text);
      } else {
        addLine($("transcript"), `Sentence ${sentences} detected`, `${m.duration_s} s of signing`, "detected");
      }
      setPill("idle", "Idle");
    }
  };
  ws.onclose = () => stop();
  ws.onopen = () => { sendMode(); timer = setInterval(sendFrame, 1000 / FPS); };
}

const grab = document.createElement("canvas");
function sendFrame() {
  if (!ws || ws.readyState !== 1 || waiting) return;   // wait for the server: no frame pile-up
  const v = $("cam");
  if (!v.videoWidth) return;
  grab.width = 480;
  grab.height = Math.round(480 * v.videoHeight / v.videoWidth);
  grab.getContext("2d").drawImage(v, 0, 0, grab.width, grab.height);  // NOT mirrored: model expects raw view
  grab.toBlob(async (blob) => {
    if (!blob || !ws || ws.readyState !== 1) return;
    const head = new DataView(new ArrayBuffer(8));
    head.setFloat64(0, performance.now() / 1000, true);
    ws.send(await new Blob([head.buffer, blob]).arrayBuffer());
    waiting = true;
    sent += 1;
    const now = performance.now();
    if (now - fpsT0 > 1000) { $("fps").textContent = (sent * 1000 / (now - fpsT0)).toFixed(1); sent = 0; fpsT0 = now; }
  }, "image/jpeg", 0.7);
}

function stop() {
  clearInterval(timer);
  if (ws && ws.readyState <= 1) ws.close();
  ws = null;
  waiting = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  $("startBtn").disabled = false;
  $("stopBtn").disabled = true;
  $("resetBtn").disabled = true;
  $("stageEmpty").hidden = false;
  setPill("idle", "Idle");
  drawModelView({}, "camera off");
}

function reset() {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ reset: true }));
  sentences = 0;
  $("count").textContent = "0";
  $("lat").textContent = "–";
  $("transcript").innerHTML = '<li class="hint">Sign a sentence, then pause or carry on. Each detected sentence appears here.</li>';
}

$("startBtn").onclick = start;
$("stopBtn").onclick = stop;
$("resetBtn").onclick = reset;
$("file").onchange = () => { $("uploadBtn").disabled = !$("file").files.length; };
$("uploadBtn").onclick = async () => {
  const f = $("file").files[0];
  if (!f) return;
  $("uploadBtn").disabled = true;
  $("vresult").innerHTML = "";
  addLine($("vresult"), "Processing…", f.name);
  const body = new FormData();
  body.append("file", f);
  try {
    const r = await (await fetch("/api/video", { method: "POST", body })).json();
    $("vresult").innerHTML = "";
    if (!r.sentences.length) addLine($("vresult"), "No signing detected.", `${r.frames} frames`);
    r.sentences.forEach((s, i) => addLine($("vresult"),
      s.translated ? (s.text || "(no output)") : `Sentence ${i + 1} detected`,
      `${s.start_s}–${s.end_s} s` + (s.translated ? ` · ${s.latency_ms} ms` : "")));
    speak(r.sentences.filter((s) => s.translated).map((s) => s.text).join(". "));
  } catch (e) {
    $("vresult").innerHTML = "";
    addLine($("vresult"), "Failed: " + e.message, "");
  }
  $("uploadBtn").disabled = false;
};

drawModelView({}, "camera off");

// Test / presentation shortcuts: #autostart starts the camera, #translate also switches translation on.
if (location.hash.includes("translate")) $("translateToggle").checked = true;
if (location.hash.includes("autostart")) start();
