import { toSrt, toVtt, SR } from "./asr-core.js";

const $ = (id) => document.getElementById(id);
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let audio = null, name = "recording", segments = [], ready = false, busy = false, recorder = null;

const fmt = (t) => `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const setStatus = (msg, err = false) => { $("status").textContent = msg; $("status").className = err ? "error" : ""; };
const mb = (b) => (b / 1e6).toFixed(0);

function canGo() { $("go").disabled = !audio || busy; }

async function decode(blob) {
  const buf = await blob.arrayBuffer();
  const ctx = new AudioContext({ sampleRate: SR });
  try {
    const ab = await ctx.decodeAudioData(buf);
    const out = new Float32Array(ab.length);
    for (let c = 0; c < ab.numberOfChannels; c++) {
      const ch = ab.getChannelData(c);
      for (let i = 0; i < ch.length; i++) out[i] += ch[i] / ab.numberOfChannels;
    }
    return out;
  } finally { ctx.close(); }
}

async function useBlob(blob, label) {
  try {
    setStatus("Decoding audio…");
    audio = await decode(blob);
    name = label.replace(/\.[^.]+$/, "") || "recording";
    $("fileName").textContent = `${label} · ${fmt(audio.length / SR)}`;
    $("player").src = URL.createObjectURL(blob); $("player").hidden = false;
    setStatus(ready ? "Ready to transcribe." : "Audio loaded. The model is still downloading…");
  } catch (e) {
    audio = null;
    setStatus("This browser could not decode that file. Try a WAV, MP3, M4A or WebM file.", true);
  }
  canGo();
}

function render() {
  $("transcript").innerHTML = "";
  segments.forEach((s, i) => {
    const row = document.createElement("div"); row.className = "seg";
    const b = document.createElement("button"); b.className = "t"; b.textContent = fmt(s.start);
    b.onclick = () => { $("player").currentTime = s.start; $("player").play(); };
    const span = document.createElement("span"); span.contentEditable = "true"; span.textContent = s.text;
    span.oninput = () => { segments[i].text = span.textContent; };
    row.append(b, span); $("transcript").append(row);
  });
  for (const id of ["dlTxt", "dlSrt", "dlVtt", "dlJson"]) $(id).disabled = !segments.length || busy;
}

function download(text, ext, type = "text/plain") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: `${type};charset=utf-8` }));
  a.download = `${name}.${ext}`; a.click();
}

worker.onmessage = ({ data }) => {
  if (data.type === "download") {
    $("bar").hidden = false; $("bar").value = data.loaded / data.total;
    setStatus(`Downloading the model: ${mb(data.loaded)} / ${mb(data.total)} MB (only the first time)`);
  } else if (data.type === "ready") {
    ready = true; $("bar").hidden = true;
    setStatus(audio ? "Ready to transcribe." : "Model ready. Choose a file, record, or use the sample.");
  } else if (data.type === "segment") {
    segments.push(data.seg); render();
  } else if (data.type === "progress") {
    $("bar").hidden = false; $("bar").value = data.value;
    setStatus(`Transcribing… ${Math.round(100 * data.value)}%`);
  } else if (["done", "cancelled", "error"].includes(data.type)) {
    busy = false; $("cancel").hidden = true; $("bar").hidden = true; canGo(); render();
    if (data.type === "done") {
      const a = audio.length / SR;
      setStatus(`Done: ${fmt(a)} of audio in ${data.seconds.toFixed(0)} s (${(a / data.seconds).toFixed(1)}× real time), ${segments.length} segments.`);
    } else if (data.type === "cancelled") setStatus("Cancelled.");
    else setStatus("Error: " + data.message, true);
  }
};

$("file").onchange = (e) => { const f = e.target.files[0]; if (f) useBlob(f, f.name); };
$("sample").onclick = async () => {
  setStatus("Fetching the sample lecture…");
  const r = await fetch("demo/gradient_descent_lecture.wav");
  useBlob(await r.blob(), "gradient_descent_lecture.wav");
};
$("rec").onclick = async () => {
  if (recorder) { recorder.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const chunks = [];
    recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (e) => chunks.push(e.data);
    recorder.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      $("rec").classList.remove("on"); $("rec").textContent = "● Record"; recorder = null;
      useBlob(new Blob(chunks, { type: chunks[0]?.type || "audio/webm" }), "recording.webm");
    };
    recorder.start(); $("rec").classList.add("on"); $("rec").textContent = "■ Stop";
    setStatus("Recording… press Stop when done.");
  } catch (e) { setStatus("Microphone not available: " + e.message, true); }
};
$("go").onclick = () => {
  if (!audio) return;
  segments = []; render(); busy = true; canGo(); $("cancel").hidden = false;
  setStatus(ready ? "Transcribing…" : "Waiting for the model download to finish…");
  const copy = audio.slice();
  worker.postMessage({ type: "transcribe", audio: copy }, [copy.buffer]);
};
$("cancel").onclick = () => worker.postMessage({ type: "cancel" });
$("dlTxt").onclick = () => download(segments.map((s) => s.text).join("\n"), "txt");
$("dlSrt").onclick = () => download(toSrt(segments), "srt");
$("dlVtt").onclick = () => download(toVtt(segments), "vtt", "text/vtt");
$("dlJson").onclick = () => download(JSON.stringify({ source: name, asr: "CLEAR ASR (browser)", segments }, null, 2), "json", "application/json");

worker.postMessage({ type: "load" });
