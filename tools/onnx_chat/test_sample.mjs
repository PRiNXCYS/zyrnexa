// Run: node tools/onnx_chat/test_sample.mjs
import assert from "node:assert/strict";
import { createHash } from "node:crypto";

const root = new URL("../../site/public/chat/", import.meta.url);
const { sampleNext, isStop } = await import(new URL("sample.js", root));
const { verifyChunk } = await import(new URL("loader.js", root));

// sample_and_stop_rules
const logits = new Float32Array([0.1, 3.0, 0.5, 9.0, 2.0]);   // id 3 is the max but >= vocabLimit 3
const opts = { temperature: 0, topK: 40, repetitionPenalty: 1.0, vocabLimit: 3 };
assert.equal(sampleNext(logits, [], opts, Math.random), 1, "argmax within vocabLimit");
let seed = 1;
const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
for (let i = 0; i < 100; i++) {
  assert.equal(sampleNext(logits, [], { ...opts, temperature: 1.0, topK: 1 }, rand), 1, "topK 1 = argmax");
  assert.ok(sampleNext(logits, [], { ...opts, temperature: 1.5 }, rand) < 3, "never >= vocabLimit");
}
// repetition penalty: with a strong penalty on id 1, greedy picks id 2
assert.equal(sampleNext(logits, [1], { ...opts, repetitionPenalty: 10 }, Math.random), 2);
for (const id of [10, 3, 7, 8, 9]) assert.equal(isStop(id), true);
for (const id of [11, 500]) assert.equal(isStop(id), false);
console.log("sample_and_stop_rules PASS");

// verify_chunk_rejects_bad_hash
const bytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
const hex = createHash("sha256").update(bytes).digest("hex");
assert.equal(await verifyChunk(bytes, hex), true);
const bad = bytes.slice(); bad[3] ^= 1;
assert.equal(await verifyChunk(bad, hex), false);
console.log("verify_chunk_rejects_bad_hash PASS");
