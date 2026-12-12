// Next-token sampling for the browser chat (tested by tools/onnx_chat/test_sample.mjs).
const STOP_IDS = new Set([10, 3, 7, 8, 9]);   // <|end|>, <EOS>, and a new <|system|>/<|user|>/<|assistant|> turn

export function isStop(id) {
  return STOP_IDS.has(id);
}

// logits: Float32Array over the full vocab. recent: ids already in the reply/prompt tail (for the penalty).
export function sampleNext(logits, recent, opts, rand = Math.random) {
  const { temperature = 0.7, topK = 40, repetitionPenalty = 1.1, vocabLimit = logits.length } = opts;
  const n = Math.min(vocabLimit, logits.length);
  const l = Float32Array.from(logits.subarray(0, n));
  if (repetitionPenalty !== 1) {
    for (const id of new Set(recent)) {
      if (id < n) l[id] = l[id] > 0 ? l[id] / repetitionPenalty : l[id] * repetitionPenalty;
    }
  }
  if (!(temperature > 0)) {
    let best = 0;
    for (let i = 1; i < n; i++) if (l[i] > l[best]) best = i;
    return best;
  }
  const k = Math.max(1, Math.min(topK || n, n));
  const kth = Float32Array.from(l).sort()[n - k];   // native numeric sort: fast even for a 32k vocab
  const idx = [];
  for (let i = 0; i < n; i++) if (l[i] >= kth) idx.push(i);
  idx.sort((a, b) => l[b] - l[a]);
  idx.length = Math.min(idx.length, k);
  const max = l[idx[0]];
  const w = idx.map((i) => Math.exp((l[i] - max) / temperature));
  let r = rand() * w.reduce((a, b) => a + b, 0);
  for (let j = 0; j < idx.length; j++) {
    r -= w[j];
    if (r <= 0) return idx[j];
  }
  return idx[idx.length - 1];
}
