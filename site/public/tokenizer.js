// ZYRNEXA tokenizer in JavaScript (byte-level BPE).
// Mirrors tokenizer/v6/tokenizer_v6.py (and v4): same pre-tokenization rules, same merges, same ids.
// V6 ids: 0-15 special tokens, 16..271 raw bytes, 272+ merges. V4: byteOffset 4.
(function (root) {
  "use strict";
  // Python's [^\W\d] (letters + underscore) and \d (Unicode digits), written for JS.
  const PATTERN = /'(?:s|t|re|ve|m|ll|d)| ?[\p{L}\p{M}\p{Nl}\p{No}_]+| ?\p{Nd}{1,3}| ?[^\s\p{L}\p{M}\p{N}_]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

  function create(merges, byteOffset) {
    const BYTE_OFFSET = byteOffset == null ? 4 : byteOffset;
    const FIRST_MERGE_ID = BYTE_OFFSET + 256;
    const ranks = new Map();
    const bytesOf = [];
    for (let b = 0; b < 256; b++) bytesOf[BYTE_OFFSET + b] = [b];
    merges.forEach(([a, b], i) => {
      ranks.set(a * 65536 + b, i);
      bytesOf[FIRST_MERGE_ID + i] = bytesOf[a].concat(bytesOf[b]);
    });
    const enc = new TextEncoder();
    const dec = new TextDecoder("utf-8", { fatal: false });
    const cache = new Map();

    function encodeChunk(chunk) {
      if (cache.has(chunk)) return cache.get(chunk);
      let ids = Array.from(enc.encode(chunk), (b) => b + BYTE_OFFSET);
      while (ids.length >= 2) {
        let bestRank = Infinity, bestA = -1, bestB = -1;
        for (let i = 0; i < ids.length - 1; i++) {
          const r = ranks.get(ids[i] * 65536 + ids[i + 1]);
          if (r !== undefined && r < bestRank) { bestRank = r; bestA = ids[i]; bestB = ids[i + 1]; }
        }
        if (bestRank === Infinity) break;
        const merged = [];
        for (let i = 0; i < ids.length; i++) {
          if (i < ids.length - 1 && ids[i] === bestA && ids[i + 1] === bestB) { merged.push(FIRST_MERGE_ID + bestRank); i++; }
          else merged.push(ids[i]);
        }
        ids = merged;
      }
      if (cache.size < 20000) cache.set(chunk, ids);
      return ids;
    }

    function encode(text) {
      const out = [];
      for (const m of text.matchAll(PATTERN)) out.push(...encodeChunk(m[0]));
      return out;
    }

    function tokenText(id) {
      return dec.decode(new Uint8Array(bytesOf[id] || []));
    }

    function decode(ids) {
      const bytes = [];
      for (const id of ids) if (id >= BYTE_OFFSET && bytesOf[id]) bytes.push(...bytesOf[id]);
      return dec.decode(new Uint8Array(bytes));
    }

    return { encode, decode, tokenText, firstMergeId: FIRST_MERGE_ID, vocabSize: FIRST_MERGE_ID + merges.length };
  }

  const api = { create };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ZyrnexaTokenizer = api;
})(typeof self !== "undefined" ? self : this);
