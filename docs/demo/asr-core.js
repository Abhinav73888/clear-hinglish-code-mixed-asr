// In-browser CLEAR ASR: the same front end as clear_asr/segment.py, ported to JavaScript.
// Audio (16 kHz mono Float32Array) → energy VAD → speech chunks of at most 20 s cut at pauses →
// Whisper on each chunk (transformers.js) → repetition guard. Works in the browser and in Node.

export const SR = 16000;

function percentile(sorted, p) {
  const i = (sorted.length - 1) * p / 100, lo = Math.floor(i), hi = Math.ceil(i);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
}

/** Speech spans [start, end] in seconds: frames louder than noise floor + threshold (see energy_vad). */
export function energyVad(audio, { frameMs = 30, thresholdDb = 12, minSpeech = 0.25, minSilence = 0.3, pad = 0.1 } = {}) {
  const hop = Math.floor(SR * frameMs / 1000), n = Math.floor(audio.length / hop);
  if (n === 0) return [];
  const db = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let e = 0;
    for (let j = i * hop; j < (i + 1) * hop; j++) e += audio[j] * audio[j];
    db[i] = 10 * Math.log10(e / hop + 1e-10);
  }
  const sorted = Float64Array.from(db).sort();
  const floor = percentile(sorted, 10), loud = percentile(sorted, 95);
  const thr = Math.max(Math.min(floor + thresholdDb, loud - 20), loud - 50);
  const spans = [];
  let start = null;
  for (let i = 0; i <= n; i++) {
    const s = i < n && db[i] > thr;
    if (s && start === null) start = i;
    else if (!s && start !== null) { spans.push([start * hop / SR, i * hop / SR]); start = null; }
  }
  const merged = [];
  for (const [s, e] of spans) {
    if (merged.length && s - merged[merged.length - 1][1] < minSilence) merged[merged.length - 1][1] = e;
    else merged.push([s, e]);
  }
  const total = audio.length / SR;
  return merged.filter(([s, e]) => e - s >= minSpeech).map(([s, e]) => [Math.max(0, s - pad), Math.min(total, e + pad)]);
}

function splitLong(audio, [s, e], maxS) {
  const out = [];
  const hop = Math.floor(0.02 * SR);
  while (e - s > maxS) {
    const lo = Math.floor((s + 0.6 * maxS) * SR), hi = Math.floor((s + maxS) * SR);
    let best = lo, bestE = Infinity;
    for (let i = lo; i + hop <= hi; i += hop) {     // quietest 20 ms window between 60 % and 100 % of maxS
      let en = 0;
      for (let j = i; j < i + hop; j++) en += audio[j] * audio[j];
      if (en < bestE) { bestE = en; best = i; }
    }
    const cut = bestE === Infinity ? s + maxS : (best + hop / 2) / SR;
    out.push([s, cut]);
    s = cut;
  }
  out.push([s, e]);
  return out;
}

/** Chunks of at most maxS seconds, joining speech separated by short pauses (see segment_speech). */
export function segmentSpeech(audio, maxS = 20, joinGap = 0.5) {
  const spans = energyVad(audio);
  const chunks = [];
  for (const [s, e] of spans) {
    const last = chunks[chunks.length - 1];
    if (last && e - last[0] <= maxS && s - last[1] <= joinGap) last[1] = e;
    else chunks.push([s, e]);
  }
  return chunks.flatMap((c) => splitLong(audio, c, maxS));
}

/** Repetition guard: collapse an n-gram (1–6 words) repeated 3+ times in a row to a single copy. */
export function collapseRepeats(text) {
  let words = text.split(/\s+/).filter(Boolean);
  for (let n = 1; n <= 6; n++) {
    const out = [];
    let i = 0;
    while (i < words.length) {
      const gram = words.slice(i, i + n).join(" ");
      let k = 1;
      while (i + (k + 1) * n <= words.length && words.slice(i + k * n, i + (k + 1) * n).join(" ") === gram) k++;
      if (k >= 3) { out.push(...words.slice(i, i + n)); i += k * n; } else { out.push(words[i]); i++; }
    }
    words = out;
  }
  return words.join(" ");
}

/**
 * Transcribe with a transformers.js ASR pipeline. Calls onSegment({start, end, text}) as each chunk finishes.
 * Returns { segments, text }.
 */
export async function transcribe(asr, audio, { onSegment, onProgress, signal, maxS = 20 } = {}) {
  const chunks = segmentSpeech(audio, maxS);
  const segments = [];
  for (let i = 0; i < chunks.length; i++) {
    if (signal?.aborted) throw new DOMException("Cancelled", "AbortError");
    const [s, e] = chunks[i];
    const piece = audio.subarray(Math.floor(s * SR), Math.floor(e * SR));
    const out = await asr(piece, {
      language: "hindi", task: "transcribe",
      // no repetition_penalty / no_repeat_ngram_size: on this model they end chunks early (T-WER 46 vs 29 on
      // the sample lecture). Short chunks cut at pauses plus collapseRepeats() handle loops instead.
      max_new_tokens: 440,   // Devanagari costs several byte-level tokens per character; let Whisper finish
    });
    const text = collapseRepeats((out.text || "").trim());
    const seg = { start: +s.toFixed(2), end: +e.toFixed(2), text };
    if (text) { segments.push(seg); onSegment?.(seg); }
    onProgress?.((i + 1) / chunks.length);
  }
  return { segments, text: segments.map((x) => x.text).join(" ") };
}

const pad = (n, w = 2) => String(n).padStart(w, "0");
export function ts(t, sep = ".") {
  const ms = Math.round(t * 1000), h = Math.floor(ms / 3600000), m = Math.floor(ms / 60000) % 60,
        s = Math.floor(ms / 1000) % 60;
  return `${pad(h)}:${pad(m)}:${pad(s)}${sep}${pad(ms % 1000, 3)}`;
}
export const toSrt = (segs) => segs.map((x, i) => `${i + 1}\n${ts(x.start, ",")} --> ${ts(x.end, ",")}\n${x.text}\n`).join("\n");
export const toVtt = (segs) => "WEBVTT\n\n" + segs.map((x) => `${ts(x.start)} --> ${ts(x.end)}\n${x.text}\n`).join("\n");
