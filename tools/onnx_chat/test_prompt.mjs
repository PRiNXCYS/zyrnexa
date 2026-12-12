// Run: node tools/onnx_chat/test_prompt.mjs
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import assert from "node:assert/strict";

const require = createRequire(import.meta.url);
const root = new URL("../../", import.meta.url);
const { create } = require(new URL("site/public/tokenizer.js", root).pathname.replace(/^\/(\w:)/, "$1"));
const { buildPrompt } = require(new URL("site/public/chat/prompt.js", root).pathname.replace(/^\/(\w:)/, "$1"));
const d = JSON.parse(readFileSync(new URL("site/public/tokenizer.json", root), "utf8"));
const tok = create(d.merges, d.byte_offset);
const fx = JSON.parse(readFileSync(new URL("tools/onnx_chat/prompt_fixtures.json", root), "utf8"));

function toTurns(history, question) {
  const t = [];
  for (const [u, a] of history) t.push({ role: "user", text: u }, { role: "assistant", text: a });
  t.push({ role: "user", text: question });
  return t;
}

// matches_python_fixtures
for (const c of fx.cases) {
  const { ids } = buildPrompt(tok, fx.system, toTurns(c.history, c.question), c.max_len);
  assert.deepEqual(ids, c.ids, `fixture mismatch for question ${JSON.stringify(c.question)}`);
}
console.log("matches_python_fixtures PASS");

// trims_oldest_turns
const long = [];
for (let i = 0; i < 15; i++) long.push({ role: "user", text: `question ${i} ` + "x ".repeat(20) },
                                       { role: "assistant", text: `answer ${i} ` + "y ".repeat(20) });
long.push({ role: "user", text: "final question" });
const r = buildPrompt(tok, fx.system, long, 200);
assert.ok(r.ids.length <= 200);
assert.deepEqual(r.ids.slice(0, 2), [2, 7]);
assert.deepEqual(r.ids.slice(-2), [10, 9]);
assert.ok(r.droppedTurns > 0);
assert.ok(tok.decode(r.ids).includes("final question"));
console.log("trims_oldest_turns PASS");
