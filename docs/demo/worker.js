// Web Worker: loads the fine-tuned Whisper model (8-bit ONNX) with transformers.js and transcribes chunk by chunk.
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
import { transcribe } from "./asr-core.js";

const MODEL = "Abhi2129/whisper-small-hinglish-mucs-onnx";
env.allowLocalModels = false;
let asr = null;
let controller = null;

async function load() {
  if (asr) return asr;
  const files = {};
  asr = await pipeline("automatic-speech-recognition", MODEL, {
    dtype: "q8",
    device: "wasm",
    progress_callback: (p) => {
      if (p.status === "progress" && p.total) {
        files[p.file] = [p.loaded, p.total];
        const [l, t] = Object.values(files).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
        self.postMessage({ type: "download", loaded: l, total: t });
      }
    },
  });
  self.postMessage({ type: "ready" });
  return asr;
}

self.onmessage = async ({ data }) => {
  if (data.type === "load") {
    try { await load(); } catch (e) { self.postMessage({ type: "error", message: String(e) }); }
  } else if (data.type === "transcribe") {
    controller = new AbortController();
    try {
      const model = await load();
      const t0 = performance.now();
      const result = await transcribe(model, data.audio, {
        signal: controller.signal,
        onSegment: (seg) => self.postMessage({ type: "segment", seg }),
        onProgress: (p) => self.postMessage({ type: "progress", value: p }),
      });
      self.postMessage({ type: "done", result, seconds: (performance.now() - t0) / 1000 });
    } catch (e) {
      self.postMessage({ type: e.name === "AbortError" ? "cancelled" : "error", message: String(e) });
    }
  } else if (data.type === "cancel") {
    controller?.abort();
  }
};
