/* CLEAR web app. No build step, no dependencies. Talks to the API in clear_asr/server.py. */
"use strict";

const $ = (id) => document.getElementById(id);
const SR = 16000;
const HISTORY_KEY = "clear.history.v1";
const HISTORY_MAX = 100;

const state = {
  info: null,
  // selected input
  blob: null, name: "", pcm: null, duration: 0, previewUrl: null,
  // running job
  jobId: null, pollTimer: null, xhr: null,
  // result view
  current: null,
  media: new Map(),          // record id -> { url, peaks } (this session only)
  history: loadHistory(),
};

/* ------------------------------------------------------------------ utils */
function fmtTime(t, withMs = false) {
  t = Math.max(0, t || 0);
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = Math.floor(t % 60);
  const base = h ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}` : `${m}:${String(s).padStart(2, "0")}`;
  return withMs ? `${base}.${String(Math.floor((t % 1) * 10))}` : base;
}
function fmtBytes(n) { return n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`; }
function fmtDate(ms) {
  const d = new Date(ms), now = new Date();
  const sameDay = d.toDateString() === now.toDateString();
  return sameDay ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
                 : d.toLocaleDateString([], { day: "numeric", month: "short" });
}
function stem(name) { return (name || "transcript").replace(/\.[^.]+$/, "") || "transcript"; }
let toastTimer;
function toast(msg, isError = false) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.toggle("error", isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), isError ? 6000 : 2500);
}
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}

/* ---------------------------------------------------------------- history */
function loadHistory() {
  try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]"); } catch (_) { return []; }
}
function saveHistory() {
  state.history = state.history.slice(0, HISTORY_MAX);
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(state.history)); }
  catch (_) { toast("Could not save history (browser storage is full or blocked).", true); }
}
function renderHistory() {
  const ul = $("history");
  ul.innerHTML = "";
  for (const rec of state.history) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.setAttribute("aria-current", String(state.current && state.current.id === rec.id));
    b.innerHTML = `<span class="h-name"></span><span class="h-meta"></span>`;
    b.querySelector(".h-name").textContent = rec.title;
    b.querySelector(".h-meta").textContent = `${fmtDate(rec.created)} · ${fmtTime(rec.duration)}${rec.accurate ? " · accurate" : ""}`;
    b.onclick = () => { showResult(rec); closeSidebar(); };
    li.appendChild(b);
    ul.appendChild(li);
  }
  $("historyEmpty").hidden = state.history.length > 0;
}

/* ------------------------------------------------------------------ views */
function show(view) {
  for (const v of ["inputView", "workView", "resultView"]) $(v).hidden = v !== view;
  $("main").scrollTop = 0;
  if (view !== "resultView") { $("audio").pause(); state.current = null; renderHistory(); }
}
function openSidebar() { $("sidebar").classList.add("open"); $("scrim").hidden = false; }
function closeSidebar() { $("sidebar").classList.remove("open"); $("scrim").hidden = true; }

/* ---------------------------------------------------------------- server */
async function refreshInfo() {
  let info;
  try { info = await api("api/info"); }
  catch (e) { setStatus("error", "Server not reachable"); setTimeout(refreshInfo, 3000); return; }
  const first = !state.info;
  state.info = info;
  const model = info.model.split("/").pop();
  if (info.state === "ready") setStatus("ready", `Ready · ${model} · ${info.device.toUpperCase()}`);
  else if (info.state === "error") setStatus("error", `Model failed to load: ${info.error}`);
  else setStatus("loading", `Loading ${model}…`);
  if (first) applyDefaults(info);
  $("accurateLabel").classList.toggle("disabled", !info.accurate_available);
  $("accurateLabel").querySelector("input").disabled = !info.accurate_available;
  $("accurateLabel").title = info.accurate_available
    ? (info.accurate_tuned ? `Rescores the top guesses with ${info.lm}` : `Rescores with ${info.lm || "an LLM"} (weights not tuned for this model)`)
    : "Not available with the faster-whisper back-end";
  if (info.state !== "ready" && info.state !== "error") setTimeout(refreshInfo, 2000);
}
function setStatus(kind, text) {
  const el = $("status");
  el.className = `status ${kind}`;
  el.querySelector(".status-text").textContent = text;
  el.title = text;
}
function applyDefaults(info) {
  $("beams").value = info.default_beams;
  $("beamsOut").textContent = info.default_beams;
  $("prompt").value = info.default_prompt;
  $("prompt").placeholder = info.prompt_placeholder;
  $("maxMin").textContent = Math.round(info.max_audio_s / 60);
}

/* ------------------------------------------------------------ audio input */
async function decodeTo16k(blob) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  let buf;
  try { buf = await ctx.decodeAudioData(await blob.arrayBuffer()); }
  finally { ctx.close(); }
  const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(buf.duration * SR)), SR);
  const src = off.createBufferSource();
  src.buffer = buf;
  src.connect(off.destination);
  src.start();
  return (await off.startRendering()).getChannelData(0);
}
function encodeWav(pcm) {
  const out = new DataView(new ArrayBuffer(44 + pcm.length * 2));
  const w = (o, s) => [...s].forEach((c, i) => out.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); out.setUint32(4, 36 + pcm.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
  out.setUint32(24, SR, true); out.setUint32(28, SR * 2, true); out.setUint16(32, 2, true); out.setUint16(34, 16, true);
  w(36, "data"); out.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    out.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([out], { type: "audio/wav" });
}
function computePeaks(pcm, n = 1200) {
  const peaks = new Float32Array(n);
  const step = Math.max(1, Math.floor(pcm.length / n));
  let max = 1e-4;
  for (let i = 0; i < n; i++) {
    let p = 0;
    for (let j = i * step, e = Math.min(pcm.length, j + step); j < e; j += 4) p = Math.max(p, Math.abs(pcm[j]));
    peaks[i] = p; max = Math.max(max, p);
  }
  for (let i = 0; i < n; i++) peaks[i] = Math.sqrt(peaks[i] / max);   // sqrt so quiet speech stays visible
  return peaks;
}

async function selectInput(blob, name) {
  clearInput();
  state.blob = blob; state.name = name;
  state.previewUrl = URL.createObjectURL(blob);
  $("previewAudio").src = state.previewUrl;
  $("fileName").textContent = name;
  $("fileInfo").textContent = `${fmtBytes(blob.size)} · reading…`;
  $("selected").hidden = false;
  $("goBtn").disabled = true;
  const token = state.previewUrl;
  try {
    const pcm = await decodeTo16k(blob);
    if (state.previewUrl !== token) return;                     // another file was chosen meanwhile
    state.pcm = pcm; state.duration = pcm.length / SR;
    $("fileInfo").textContent = `${fmtTime(state.duration)} · ${fmtBytes(blob.size)}`;
  } catch (_) {
    if (state.previewUrl !== token) return;
    state.pcm = null; state.duration = 0;                        // the server will decode it with ffmpeg
    $("fileInfo").textContent = `${fmtBytes(blob.size)} · will be converted on the server`;
  }
  const max = state.info ? state.info.max_audio_s : Infinity;
  if (state.duration > max) {
    toast(`This audio is ${fmtTime(state.duration)} long; the limit is ${fmtTime(max)}.`, true);
    return;
  }
  $("goBtn").disabled = false;
  $("goBtn").focus();
}
function clearInput() {
  if (state.previewUrl && ![...state.media.values()].some((m) => m.url === state.previewUrl)) URL.revokeObjectURL(state.previewUrl);
  Object.assign(state, { blob: null, name: "", pcm: null, duration: 0, previewUrl: null });
  $("previewAudio").removeAttribute("src");
  $("selected").hidden = true;
  $("goBtn").disabled = true;
  $("fileInput").value = "";
}

/* -------------------------------------------------------------- recorder */
const rec = { mr: null, stream: null, chunks: [], t0: 0, timer: null, raf: null, analyser: null, ctx: null };

async function toggleRecording() {
  if (rec.mr) { rec.mr.stop(); return; }
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    toast("Recording needs a browser with microphone support, on localhost or HTTPS.", true); return;
  }
  try {
    rec.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
  } catch (e) {
    toast(e.name === "NotAllowedError" ? "Microphone access was blocked. Allow it in the browser's address bar." :
          "No microphone found.", true);
    return;
  }
  rec.chunks = [];
  rec.mr = new MediaRecorder(rec.stream);
  rec.mr.ondataavailable = (e) => e.data.size && rec.chunks.push(e.data);
  rec.mr.onstop = finishRecording;
  rec.mr.start(250);
  rec.t0 = performance.now();
  $("recorder").classList.add("recording");
  $("recBtn").setAttribute("aria-label", "Stop recording");
  $("recTitle").textContent = "Recording…";
  const maxS = state.info ? state.info.max_audio_s : 600;
  rec.timer = setInterval(() => {
    const s = (performance.now() - rec.t0) / 1000;
    $("recTime").textContent = `${fmtTime(s)} · click to stop`;
    if (s >= maxS) rec.mr && rec.mr.stop();
  }, 200);
  // level meter
  const Ctx = window.AudioContext || window.webkitAudioContext;
  rec.ctx = new Ctx();
  rec.analyser = rec.ctx.createAnalyser();
  rec.analyser.fftSize = 512;
  rec.ctx.createMediaStreamSource(rec.stream).connect(rec.analyser);
  const data = new Uint8Array(rec.analyser.fftSize), canvas = $("recLevel"), g = canvas.getContext("2d");
  const bars = [];
  const draw = () => {
    rec.analyser.getByteTimeDomainData(data);
    let peak = 0;
    for (const v of data) peak = Math.max(peak, Math.abs(v - 128) / 128);
    bars.push(Math.min(1, peak * 1.6)); if (bars.length > 48) bars.shift();
    g.clearRect(0, 0, canvas.width, canvas.height);
    g.fillStyle = cssVar("--rec");
    bars.forEach((b, i) => {
      const h = Math.max(2, b * canvas.height);
      g.fillRect(canvas.width - (bars.length - i) * 5, (canvas.height - h) / 2, 3, h);
    });
    rec.raf = requestAnimationFrame(draw);
  };
  draw();
}
function finishRecording() {
  clearInterval(rec.timer); cancelAnimationFrame(rec.raf);
  rec.stream.getTracks().forEach((t) => t.stop());
  rec.ctx && rec.ctx.close();
  const type = rec.mr.mimeType || "audio/webm";
  const blob = new Blob(rec.chunks, { type });
  rec.mr = null;
  $("recorder").classList.remove("recording");
  $("recBtn").setAttribute("aria-label", "Start recording");
  $("recTitle").textContent = "Record from microphone";
  $("recTime").textContent = "Click the red button to start";
  $("recLevel").getContext("2d").clearRect(0, 0, 240, 40);
  const ext = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
  const when = new Date().toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  if (blob.size) selectInput(blob, `Recording ${when}.${ext}`);
}

/* ------------------------------------------------------------ transcribe */
function startJob() {
  if (!state.blob || $("goBtn").disabled) return;
  const fd = new FormData();
  if (state.pcm) fd.append("file", encodeWav(state.pcm), `${stem(state.name)}.wav`);
  else fd.append("file", state.blob, state.name);
  const accurate = document.querySelector('input[name="mode"]:checked').value === "accurate";
  fd.append("accurate", String(accurate));
  fd.append("beams", $("beams").value);
  fd.append("prompt", $("prompt").value);

  const job = { name: state.name, url: state.previewUrl, peaks: state.pcm ? computePeaks(state.pcm) : null };
  $("workName").textContent = state.name;
  $("workEyebrow").textContent = accurate ? "Transcribing · accurate mode" : "Transcribing";
  $("liveSegments").innerHTML = "";
  setProgress(0, "Uploading…", true);
  show("workView");

  const xhr = new XMLHttpRequest();
  state.xhr = xhr;
  xhr.open("POST", "api/transcriptions");
  xhr.responseType = "json";
  xhr.upload.onprogress = (e) => e.lengthComputable && setProgress(0, `Uploading… ${Math.round((e.loaded / e.total) * 100)}%`, true);
  xhr.onload = () => {
    state.xhr = null;
    if (xhr.status >= 200 && xhr.status < 300) { state.jobId = xhr.response.id; onJobUpdate(xhr.response, job); }
    else failJob((xhr.response && xhr.response.detail) || `Upload failed (${xhr.status})`);
  };
  xhr.onerror = () => { state.xhr = null; failJob("Upload failed: the server is not reachable."); };
  xhr.send(fd);
}
function setProgress(frac, msg, indeterminate = false) {
  $("progress").classList.toggle("indeterminate", indeterminate);
  $("progressBar").style.width = `${Math.round(frac * 100)}%`;
  $("progress").setAttribute("aria-valuenow", String(Math.round(frac * 100)));
  $("workMsg").textContent = msg;
}
function onJobUpdate(j, job) {
  if (j.status === "queued") setProgress(0, j.queue_position > 1 ? `Waiting for ${j.queue_position - 1} other job(s)…` : "Starting…", true);
  else if (j.status === "running") setProgress(j.progress, j.message, j.progress === 0);
  renderLive(j.segments);
  if (j.status === "done") return finishJob(j, job);
  if (j.status === "error") return failJob(j.error || "Transcription failed.");
  if (j.status === "cancelled") return;
  state.pollTimer = setTimeout(async () => {
    try { onJobUpdate(await api(`api/transcriptions/${j.id}`), job); }
    catch (e) { failJob(e.message); }
  }, 600);
}
function renderLive(segs) {
  const ol = $("liveSegments");
  for (let i = ol.children.length; i < segs.length; i++) ol.appendChild(segmentEl(segs[i], i, false));
}
function finishJob(j, job) {
  state.jobId = null;
  const r = j.result;
  const record = {
    id: j.id, title: stem(job.name), filename: job.name, created: Date.now(), duration: r.duration,
    elapsed: r.elapsed, model: r.model, accurate: r.rescored, notes: j.notes || [],
    segments: r.segments.map((s) => ({ start: s.start, end: s.end, text: s.text })),
  };
  state.history.unshift(record);
  saveHistory();
  if (job.url) state.media.set(record.id, { url: job.url, peaks: job.peaks });
  state.previewUrl = null;                      // now owned by the result view
  clearInput();
  showResult(record);
}
function failJob(msg) {
  clearTimeout(state.pollTimer);
  state.jobId = null;
  toast(msg, true);
  show("inputView");
}
async function cancelJob() {
  clearTimeout(state.pollTimer);
  if (state.xhr) { state.xhr.abort(); state.xhr = null; }
  if (state.jobId) { try { await api(`api/transcriptions/${state.jobId}`, { method: "DELETE" }); } catch (_) {} }
  state.jobId = null;
  show("inputView");
  toast("Cancelled");
}

/* ----------------------------------------------------------------- result */
function segmentEl(seg, i, editable) {
  const li = document.createElement("li");
  li.className = "seg";
  li.dataset.i = i;
  const t = document.createElement("button");
  t.className = "seg-time";
  t.textContent = fmtTime(seg.start);
  t.title = `${fmtTime(seg.start, true)} – ${fmtTime(seg.end, true)}`;
  const tx = document.createElement("div");
  tx.className = "seg-text";
  tx.textContent = seg.text;
  if (editable) {
    tx.contentEditable = "true";
    tx.spellcheck = false;
    tx.addEventListener("input", () => { state.current.segments[i].text = tx.textContent.trim(); scheduleSave(); });
    tx.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); tx.blur(); } });
    t.onclick = () => seek(seg.start, true);
  } else t.disabled = true;
  li.append(t, tx);
  return li;
}
let saveTimer;
function scheduleSave() { clearTimeout(saveTimer); saveTimer = setTimeout(() => { saveHistory(); renderPlain(); }, 400); }
function transcriptText(rec) { return rec.segments.map((s) => s.text).filter(Boolean).join(" "); }
function renderPlain() { if (state.current) $("plain").textContent = transcriptText(state.current); }

function showResult(rec) {
  show("resultView");
  state.current = rec;
  renderHistory();
  $("resultTitle").value = rec.title;
  const speed = rec.elapsed > 0 ? ` (${(rec.duration / rec.elapsed).toFixed(1)}× real time)` : "";
  $("resultStats").textContent = `${fmtTime(rec.duration)} audio · transcribed in ${rec.elapsed.toFixed(1)} s${speed} · ` +
    `${rec.accurate ? "accurate" : "fast"} mode · ${rec.model.split("/").pop()} · ${rec.segments.length} segments`;
  $("resultNotes").hidden = !rec.notes.length;
  $("resultNotes").textContent = rec.notes.join(" ");
  const ol = $("segments");
  ol.innerHTML = "";
  rec.segments.forEach((s, i) => ol.appendChild(segmentEl(s, i, true)));
  if (!rec.segments.length) ol.innerHTML = `<li class="muted">No speech was detected.</li>`;
  renderPlain();
  selectTab("segments");

  const media = state.media.get(rec.id);
  const audio = $("audio");
  audio.pause();
  if (media) { audio.src = media.url; } else { audio.removeAttribute("src"); audio.load(); }
  $("player").classList.toggle("disabled", !media);
  $("noAudio").hidden = !!media;
  $("player").classList.remove("playing");
  updateTime();
  drawWave();
}
function selectTab(tab) {
  document.querySelectorAll(".view-tabs [role=tab]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  $("segments").hidden = tab !== "segments";
  $("plain").hidden = tab !== "text";
}

/* ------------------------------------------------------------- player */
function seek(t, play = false) {
  const a = $("audio");
  if (!a.src) return;
  a.currentTime = t;
  if (play) a.play();
  drawWave(); updateTime();
}
function updateTime() {
  const a = $("audio"), rec = state.current;
  const dur = (rec && rec.duration) || a.duration || 0;
  $("time").textContent = `${fmtTime(a.currentTime)} / ${fmtTime(dur)}`;
  if (!rec) return;
  const t = a.currentTime;
  let active = -1;
  rec.segments.forEach((s, i) => { if (t >= s.start && t < s.end) active = i; });
  document.querySelectorAll("#segments .seg").forEach((li) => {
    const on = Number(li.dataset.i) === active;
    if (on && !li.classList.contains("active") && !a.paused && !li.contains(document.activeElement)) {
      li.scrollIntoView({ block: "center", behavior: "smooth" });
    }
    li.classList.toggle("active", on);
  });
}
function drawWave() {
  const canvas = $("wave"), rec = state.current;
  if (!rec || canvas.offsetParent === null) return;
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const dur = rec.duration || 1, a = $("audio"), played = a.src ? a.currentTime / dur : 0;
  // speech segments
  g.fillStyle = cssVar("--seg-a");
  for (const s of rec.segments) g.fillRect((s.start / dur) * w, 0, Math.max(1, ((s.end - s.start) / dur) * w), h);
  // waveform bars
  const media = state.media.get(rec.id), peaks = media && media.peaks;
  const n = Math.floor(w / 3), cWave = cssVar("--wave"), cPlayed = cssVar("--wave-played");
  for (let i = 0; i < n; i++) {
    let v = 0.08;
    if (peaks) {
      const a0 = Math.floor((i / n) * peaks.length), a1 = Math.max(a0 + 1, Math.floor(((i + 1) / n) * peaks.length));
      for (let k = a0; k < a1; k++) v = Math.max(v, peaks[k]);
    }
    const bh = Math.max(2, v * (h - 6));
    g.fillStyle = i / n < played ? cPlayed : cWave;
    g.fillRect(i * 3, (h - bh) / 2, 2, bh);
  }
  if (a.src) { g.fillStyle = cPlayed; g.fillRect(played * w - 1, 0, 2, h); }
}
let rafId;
function loop() { drawWave(); updateTime(); if (!$("audio").paused) rafId = requestAnimationFrame(loop); }

/* ------------------------------------------------------------- export */
function pad(n, k = 2) { return String(n).padStart(k, "0"); }
function stamp(t, sep) {
  const ms = Math.round(t * 1000);
  return `${pad(Math.floor(ms / 3600000))}:${pad(Math.floor(ms / 60000) % 60)}:${pad(Math.floor(ms / 1000) % 60)}${sep}${pad(ms % 1000, 3)}`;
}
function exportAs(rec, fmt) {
  const segs = rec.segments.filter((s) => s.text);
  if (fmt === "txt") return transcriptText(rec) + "\n";
  if (fmt === "srt") return segs.map((s, i) => `${i + 1}\n${stamp(s.start, ",")} --> ${stamp(s.end, ",")}\n${s.text}\n`).join("\n");
  if (fmt === "vtt") return ["WEBVTT\n", ...segs.map((s) => `${stamp(s.start, ".")} --> ${stamp(s.end, ".")}\n${s.text}\n`)].join("\n");
  return JSON.stringify({ title: rec.title, text: transcriptText(rec), duration: rec.duration, model: rec.model,
                          rescored: rec.accurate, segments: rec.segments }, null, 2);
}
function download(fmt) {
  const rec = state.current;
  const types = { txt: "text/plain", srt: "application/x-subrip", vtt: "text/vtt", json: "application/json" };
  const url = URL.createObjectURL(new Blob([exportAs(rec, fmt)], { type: `${types[fmt]};charset=utf-8` }));
  const a = Object.assign(document.createElement("a"), { href: url, download: `${rec.title || "transcript"}.${fmt}` });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ------------------------------------------------------------- wiring */
function init() {
  // input
  const dz = $("dropzone"), fi = $("fileInput");
  dz.onclick = () => fi.click();
  dz.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fi.click(); } };
  fi.onchange = () => fi.files[0] && selectInput(fi.files[0], fi.files[0].name);
  ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, () => dz.classList.remove("over")));
  dz.addEventListener("drop", (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; f && selectInput(f, f.name); });
  // dropping a file anywhere on the input page works too
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => {
    e.preventDefault();
    const f = e.dataTransfer && e.dataTransfer.files[0];
    if (f && !$("inputView").hidden && !dz.contains(e.target)) selectInput(f, f.name);
  });
  $("recBtn").onclick = toggleRecording;
  $("clearFile").onclick = clearInput;
  $("beams").oninput = () => ($("beamsOut").textContent = $("beams").value);
  $("goBtn").onclick = startJob;
  $("cancelBtn").onclick = cancelJob;
  $("newBtn").onclick = () => { if (state.jobId) return toast("A transcription is still running."); show("inputView"); closeSidebar(); };
  $("historyToggle").onclick = openSidebar;
  $("scrim").onclick = closeSidebar;

  // result
  $("resultTitle").addEventListener("input", () => { state.current.title = $("resultTitle").value.trim() || "Untitled"; scheduleSave(); renderHistoryDebounced(); });
  $("copyBtn").onclick = async () => {
    try { await navigator.clipboard.writeText(transcriptText(state.current)); toast("Copied to clipboard"); }
    catch (_) { toast("Copy failed: select the text in Plain text and copy it.", true); }
  };
  const menu = $("dlMenu");
  $("dlBtn").onclick = (e) => { e.stopPropagation(); menu.hidden = !menu.hidden; $("dlBtn").setAttribute("aria-expanded", String(!menu.hidden)); };
  menu.querySelectorAll("button").forEach((b) => (b.onclick = () => { download(b.dataset.fmt); menu.hidden = true; }));
  document.addEventListener("click", () => { menu.hidden = true; $("dlBtn").setAttribute("aria-expanded", "false"); });
  $("deleteBtn").onclick = () => {
    const rec = state.current;
    if (!confirm(`Delete “${rec.title}” from history? This cannot be undone.`)) return;
    state.history = state.history.filter((r) => r.id !== rec.id);
    const m = state.media.get(rec.id);
    if (m) { URL.revokeObjectURL(m.url); state.media.delete(rec.id); }
    saveHistory();
    show("inputView");
  };
  document.querySelectorAll(".view-tabs [role=tab]").forEach((b) => (b.onclick = () => selectTab(b.dataset.tab)));

  // player
  const audio = $("audio");
  $("playBtn").onclick = () => (audio.paused ? audio.play() : audio.pause());
  audio.onplay = () => { $("player").classList.add("playing"); cancelAnimationFrame(rafId); loop(); };
  audio.onpause = audio.onended = () => { $("player").classList.remove("playing"); drawWave(); updateTime(); };
  audio.onseeked = () => { drawWave(); updateTime(); };
  $("wave").onclick = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    seek(((e.clientX - r.left) / r.width) * (state.current.duration || audio.duration || 0));
  };
  window.addEventListener("resize", drawWave);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawWave);

  // keyboard
  document.addEventListener("keydown", (e) => {
    const typing = e.target.isContentEditable || ["INPUT", "TEXTAREA"].includes(e.target.tagName);
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !$("inputView").hidden) { e.preventDefault(); startJob(); }
    else if (e.key === " " && !typing && !$("resultView").hidden && audio.src && e.target.tagName !== "BUTTON") {
      e.preventDefault(); audio.paused ? audio.play() : audio.pause();
    } else if (e.key === "Escape") closeSidebar();
  });

  renderHistory();
  refreshInfo();
  if ("serviceWorker" in navigator && location.protocol !== "file:") navigator.serviceWorker.register("sw.js").catch(() => {});
}
let histTimer;
function renderHistoryDebounced() { clearTimeout(histTimer); histTimer = setTimeout(renderHistory, 300); }

init();
