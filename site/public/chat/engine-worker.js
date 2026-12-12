// ZYRNEXA browser engine (module Web Worker). Messages: see docs/superpowers/plans/2026-11-30-zyrnexa-browser-chat.md Task 4.
import { isStop, sampleNext } from "./sample.js";
import { loadParts, loadVariant } from "./loader.js";

const ORT_DIR = "/vendor/ort/";
const ORT_CACHE = "zyrnexa-ort-1.31.1";
let ort, session, man, info, aborted = false, busy = false;

const post = (m) => self.postMessage(m);
const tick = () => new Promise((r) => setTimeout(r, 0));   // lets an 'abort' message through between tokens

function halfToFloat(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

function toF32(t) {
  const d = t.data;
  if (t.type !== "float16") return d instanceof Float32Array ? d : Float32Array.from(d);
  if (d instanceof Uint16Array) return Float32Array.from(d, halfToFloat);
  return Float32Array.from(d);   // Float16Array where the browser has it
}

// Default = CPU (WASM) fp32: identical to PyTorch on every gate prompt and ~4x faster than WebGPU here (2026-11-30:
// WebGPU recompiles shaders as the KV cache grows; WebGPU fp16 drifted at token 6). WebGPU only on request (?gpu=1).
async function pickBackend(useGpu, forcePrecision) {
  if (useGpu && self.navigator.gpu) {
    try {
      const a = await navigator.gpu.requestAdapter();
      const prec = forcePrecision === "fp16" && a && a.features.has("shader-f16") && man.variants.fp16 ? "fp16" : "fp32";
      if (a) return { backend: "webgpu", precision: prec };
    } catch (_) { /* fall through to CPU */ }
  }
  return { backend: "wasm", precision: "fp32" };
}

async function load(model, useGpu, forcePrecision) {
  const base = new URL(`/models/${model}/`, self.location.href);
  man = await (await fetch(new URL("manifest.json", base), { cache: "no-cache" })).json();
  info = await pickBackend(useGpu, forcePrecision);
  const v = man.variants[info.precision];
  if (info.backend === "webgpu") {
    ort = await import(ORT_DIR + "ort.webgpu.min.mjs");
    const wasm = await loadParts([ORT_DIR + "asyncify.wasm.part0", ORT_DIR + "asyncify.wasm.part1"], ORT_CACHE);
    ort.env.wasm.wasmBinary = wasm.buffer;
  } else {
    ort = await import(ORT_DIR + "ort.wasm.min.mjs");
  }
  ort.env.wasm.wasmPaths = new URL(ORT_DIR, self.location.href).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;
  const graph = await loadParts([new URL(v.graph, base).href], "zyrnexa-models-v1");
  const { data } = await loadVariant(base, v, (done, total) => post({ type: "progress", done, total }));
  const opts = { executionProviders: [info.backend], externalData: [{ path: v.external_name, data }], graphOptimizationLevel: "all" };
  if (info.backend === "webgpu") opts.preferredOutputLocation = { present: "gpu-buffer" };
  session = await ort.InferenceSession.create(graph, opts);
  post({ type: "ready", ...info, contextLength: man.context_length, chatTrained: man.chat_trained, display: man.display });
}

function emptyPast() {
  const dims = [man.n_layers, 2, 1, man.n_heads, 0, man.head_dim];
  return info.precision === "fp16" ? new ort.Tensor("float16", new Uint16Array(0), dims)
                                   : new ort.Tensor("float32", new Float32Array(0), dims);
}

// Yields one sampled id per step; pick(logits) chooses it. Stops after maxNew ids (caller may stop earlier).
async function* decode(ids, maxNew, pick) {
  let past = emptyPast(), pastLen = 0, feed = ids;
  try {
    for (let i = 0; i < maxNew; i++) {
      const out = await session.run({
        input_ids: new ort.Tensor("int64", BigInt64Array.from(feed, BigInt), [1, feed.length]),
        past_len: new ort.Tensor("int64", BigInt64Array.of(BigInt(pastLen)), []),
        past,
      });
      if (pastLen > 0 && past.dispose) past.dispose();
      past = out.present;
      pastLen += feed.length;
      const id = pick(toF32(out.logits));
      if (out.logits.dispose) out.logits.dispose();
      feed = [id];
      yield id;
    }
  } finally {
    if (pastLen > 0 && past.dispose) past.dispose();
  }
}

async function generate(ids, opts) {
  aborted = false;
  const maxNew = Math.max(0, Math.min(opts.maxNew || 256, man.context_length - ids.length));
  const recent = ids.slice(-64);
  const sopts = { ...opts, vocabLimit: man.vocab_size };
  const t0 = performance.now();
  let n = 0, reason = "max";
  for await (const id of decode(ids, maxNew, (l) => sampleNext(l, recent.slice(-64), sopts))) {
    if (isStop(id)) { reason = "stop"; break; }
    recent.push(id);
    n++;
    post({ type: "token", id });
    await tick();
    if (aborted) { reason = "aborted"; break; }
  }
  post({ type: "done", reason, tokens: n, tokPerSec: n / Math.max(1e-3, (performance.now() - t0) / 1000) });
}

async function selftest() {
  const details = [];
  for (const [i, g] of man.gate.prompts.entries()) {
    const got = [], t0 = performance.now();
    post({ type: "selftest-progress", i, n: man.gate.prompts.length, stage: "start" });
    for await (const id of decode(g.ids, g.expect.length, (l) => sampleNext(l, [], { temperature: 0, repetitionPenalty: 1, vocabLimit: l.length }))) got.push(id);
    const firstDiff = got.findIndex((x, i) => x !== g.expect[i]);
    details.push({ ok: firstDiff === -1, firstDiff, ms: Math.round(performance.now() - t0) });
    post({ type: "selftest-progress", i, n: man.gate.prompts.length, stage: "done", ...details[details.length - 1] });
  }
  post({ type: "selftest", passed: details.every((d) => d.ok), details, ...info });
}

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === "abort") { aborted = true; return; }
  if (busy) return post({ type: "error", message: "busy" });
  busy = true;
  try {
    if (m.type === "load") await load(m.model, m.useGpu, m.forcePrecision);
    else if (m.type === "generate") await generate(m.ids, m.opts || {});
    else if (m.type === "selftest") await selftest();
  } catch (err) {
    post({ type: "error", message: String(err && err.message || err) });
  } finally {
    busy = false;
  }
};
