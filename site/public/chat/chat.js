// Chat page controller. Engine: /chat/engine-worker.js. Prompt layout: /chat/prompt.js (= chat_format_v7).
const DEFAULT_SYSTEM = "You are ZYRNEXA, a small AI built from scratch by Prince. Answer clearly and honestly.";
const params = new URLSearchParams(location.search);
const useGpu = params.get("gpu") === "1";   // opt-in; CPU is the default (see engine-worker.js)
const wantSelftest = params.get("selftest") === "1";
const forcePrecision = ["fp16", "fp32"].includes(params.get("prec")) ? params.get("prec") : null;
const $ = (id) => document.getElementById(id);

let tok, worker, ready = null, models = [], manifest = null;
let turns = [], generating = false, replyIds = [], replyEl = null;
let chatEpoch = 0, replyEpoch = 0;   // New chat bumps chatEpoch: a late reply never lands in the new chat

function setStatus(text, kind = "") {
  const s = $("status");
  s.textContent = text;
  s.className = "status" + (kind ? " " + kind : "");
}

function addMsg(role, text) {
  const el = document.createElement("div");
  el.className = "msg " + (role === "user" ? "user" : "bot");
  const who = document.createElement("span");
  who.className = "who";
  who.textContent = role === "user" ? "You" : "ZYRNEXA";
  const body = document.createElement("span");
  body.textContent = text;
  el.append(who, body);
  $("log").append(el);
  $("log").scrollTop = $("log").scrollHeight;
  return body;
}

async function gpuPrecision() {
  if (!useGpu || !navigator.gpu || forcePrecision !== "fp16") return "fp32";
  try {
    const a = await navigator.gpu.requestAdapter();
    return a && a.features.has("shader-f16") ? "fp16" : "fp32";
  } catch (_) { return "fp32"; }
}

async function isCached(m, v) {
  try {
    const c = await caches.open("zyrnexa-models-v1");
    return !!(await c.match(new URL(`/models/${m}/${v.chunks[0].file}`, location.href).href));
  } catch (_) { return false; }
}

async function describeModel() {
  const name = $("model").value;
  manifest = await (await fetch(`/models/${name}/manifest.json`, { cache: "no-cache" })).json();
  let prec = await gpuPrecision();
  if (!manifest.variants[prec]) prec = "fp32";
  const v = manifest.variants[prec];
  const mb = Math.round(v.total_bytes / 1e6);
  $("load").textContent = (await isCached(name, v)) ? "Load model (saved on this device)" : `Load model (${mb} MB)`;
  $("load").disabled = false;
  $("preview").classList.toggle("hidden", !!manifest.chat_trained);
}

function onWorker(e) {
  const m = e.data;
  if (m.type === "progress") {
    $("bar").firstElementChild.style.width = (100 * m.done / m.total).toFixed(1) + "%";
    setStatus(`Downloading ${Math.round(m.done / 1e6)} / ${Math.round(m.total / 1e6)} MB`);
  } else if (m.type === "ready") {
    ready = m;
    $("bar").classList.add("hidden");
    $("composer").classList.remove("hidden");
    $("loader").querySelector("p").textContent = `${m.display} is loaded and running on your ${m.backend === "webgpu" ? "GPU" : "CPU"}.`;
    setStatus(`Running on your ${m.backend === "webgpu" ? "GPU" : "CPU"} · ${m.precision}`, "ok");
    $("input").focus();
    if (wantSelftest) { setStatus("Self-test running…"); worker.postMessage({ type: "selftest" }); }
  } else if (m.type === "selftest-progress") {
    setStatus(`Self-test ${m.i + 1}/${m.n} ${m.stage === "done" ? (m.ok ? "identical" : "DIFFERS at token " + m.firstDiff) + " (" + m.ms + " ms)" : "running…"}`);
    console.log("[zx selftest]", JSON.stringify(m));
  } else if (m.type === "selftest") {
    console.log("[zx selftest] result", JSON.stringify(m));
    const bad = m.details.filter((d) => !d.ok).length;
    setStatus(m.passed ? `Self-test PASS (${m.details.length}/${m.details.length} identical) · ${m.backend} · ${m.precision}`
                    : `Self-test FAIL (${bad} of ${m.details.length} differ) · ${m.backend} · ${m.precision}`, m.passed ? "ok" : "err");
  } else if (m.type === "token") {
    if (!generating) return;
    replyIds.push(m.id);
    replyEl.textContent = tok.decode(replyIds);
    $("log").scrollTop = $("log").scrollHeight;
  } else if (m.type === "done") {
    finishReply(m);
  } else if (m.type === "error") {
    if (generating) finishReply({ reason: "error" });
    setStatus("Error: " + m.message, "err");
    if (!ready) { $("load").disabled = false; $("model").disabled = false; $("bar").classList.add("hidden"); }
  }
}

function finishReply(m) {
  generating = false;
  replyEl.parentElement.classList.remove("typing");
  const text = tok.decode(replyIds).trim();
  if (!text) replyEl.textContent = "(no reply)";
  if (replyEpoch === chatEpoch) turns.push({ role: "assistant", text });   // the next turn uses exactly the text shown
  $("send").disabled = false;
  $("stop").disabled = true;
  if (m.reason !== "error") {
    const why = m.reason === "aborted" ? " · stopped" : m.reason === "max" ? " · hit max reply length" : "";
    setStatus(`Running on your ${ready.backend === "webgpu" ? "GPU" : "CPU"} · ${ready.precision} · ${m.tokPerSec.toFixed(1)} tokens/s${why}`, "ok");
  }
}

const clamp = (v, lo, hi, dflt) => (Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : dflt);

function send() {
  const text = $("input").value.trim();
  if (!text || generating || !ready) return;
  $("input").value = "";
  turns.push({ role: "user", text });
  addMsg("user", text);
  const maxNew = Math.max(16, Math.min(1024, +$("maxnew").value || 256));
  const { ids, droppedTurns } = ZxPrompt.buildPrompt(tok, DEFAULT_SYSTEM, turns, ready.contextLength - maxNew);
  replyIds = [];
  replyEl = addMsg("bot", "");
  replyEl.parentElement.classList.add("typing");
  generating = true;
  replyEpoch = chatEpoch;
  $("send").disabled = true;
  $("stop").disabled = false;
  setStatus(droppedTurns ? `Thinking… (oldest ${droppedTurns} exchange(s) no longer fit and were left out)` : "Thinking…");
  worker.postMessage({ type: "generate", ids, opts: {
    temperature: clamp(+$("temperature").value, 0, 2, 0.7), topK: Math.round(clamp(+$("topk").value, 1, 500, 40)),
    repetitionPenalty: clamp(+$("penalty").value, 1, 2, 1.1), maxNew } });
}

async function init() {
  const d = await (await fetch("/tokenizer.json")).json();
  tok = ZyrnexaTokenizer.create(d.merges, d.byte_offset);
  models = await (await fetch("/models/models.json", { cache: "no-cache" })).json();
  for (const m of models) {
    const o = document.createElement("option");
    o.value = m.name;
    o.textContent = m.display;
    o.selected = !!m.default;
    $("model").append(o);
  }
  $("model").onchange = describeModel;
  await describeModel();
  $("load").onclick = () => {
    $("load").disabled = true;
    $("model").disabled = true;
    $("bar").classList.remove("hidden");
    setStatus("Starting…");
    if (worker) worker.terminate();   // retry after a failed load starts clean
    worker = new Worker("/chat/engine-worker.js", { type: "module" });
    worker.onmessage = onWorker;
    worker.onerror = (e) => setStatus("Engine failed to start: " + (e.message || "unknown error"), "err");
    worker.postMessage({ type: "load", model: $("model").value, useGpu, forcePrecision });
  };
  $("composer").onsubmit = (e) => { e.preventDefault(); send(); };
  $("input").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } };
  $("stop").onclick = () => worker && worker.postMessage({ type: "abort" });
  $("newchat").onclick = () => {
    if (generating) worker.postMessage({ type: "abort" });
    chatEpoch++;
    turns = [];
    $("log").replaceChildren();
    $("input").focus();
  };
}

init().catch((e) => setStatus("Could not start: " + e.message, "err"));
