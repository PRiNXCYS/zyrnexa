import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
const require = createRequire(import.meta.url);
const { score, zyrnexaScore } = require("./clean.js");

const S = [
  { id: "a", verdict: "keep", filter: null },
  { id: "b", verdict: "keep", filter: null },
  { id: "c", verdict: "drop", filter: "license" },
  { id: "d", verdict: "drop", filter: "secrets" },
  { id: "e", verdict: "drop", filter: "secrets" },
];

test("keeping everything scores only the keep samples", () => {
  const all = Object.fromEntries(S.map(s => [s.id, "keep"]));
  const r = score(all, S);
  assert.equal(r.correct, 2);
  assert.equal(r.total, 5);
});
test("all correct equals total", () => {
  const all = Object.fromEntries(S.map(s => [s.id, s.verdict]));
  assert.equal(score(all, S).correct, S.length);
});
test("missing answers are wrong", () => {
  assert.equal(score({}, S).correct, 0);
  assert.equal(score({ a: "keep" }, S).correct, 1);
});
test("byFilter counts add up", () => {
  const r = score({ c: "drop", d: "drop", e: "keep" }, S);
  assert.deepEqual(r.byFilter, { license: { caught: 1, total: 1 }, secrets: { caught: 1, total: 2 } });
  assert.equal(Object.values(r.byFilter).reduce((a, f) => a + f.total, 0), 3);
});
test("zyrnexa scores everything", () => {
  assert.deepEqual(zyrnexaScore(S), { correct: 5, total: 5 });
});
test("real samples: keep-all is not 100%", () => {
  const real = JSON.parse(readFileSync(new URL("./samples.json", import.meta.url)));
  const all = Object.fromEntries(real.map(s => [s.id, "keep"]));
  const r = score(all, real);
  assert.ok(r.correct < r.total);
  assert.equal(r.correct, real.filter(s => s.verdict === "keep").length);
});
