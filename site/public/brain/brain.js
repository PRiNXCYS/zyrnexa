// ZYRNEXA version 1, running in your browser: tokenizer + the real 4-layer transformer (882,176 numbers).
// Same math as the PyTorch model: token + position embeddings, 4 x (LayerNorm -> causal attention -> LayerNorm -> GELU MLP).
// Returns the attention weights of every layer and head, plus the top next-token guesses.
(function (root) {
  function Brain(meta, buf) {
    const f = new Float32Array(buf), T = meta.tensors;
    const get = k => ({ shape: T[k].shape, data: f.subarray(T[k].offset, T[k].offset + T[k].shape.reduce((a, b) => a * b, 1)) });
    this.meta = meta; this.get = get; this.off = meta.byte_offset;
    this.vocab = T["lm_head.weight"].shape[0];
  }
  Brain.prototype.encode = function (text) {
    let seq = Array.from(new TextEncoder().encode(text), b => b + this.off);
    this.meta.merges.forEach((pair, i) => {
      const id = this.off + 256 + i, out = [];
      for (let j = 0; j < seq.length;) { if (j < seq.length - 1 && seq[j] === pair[0] && seq[j + 1] === pair[1]) { out.push(id); j += 2; } else { out.push(seq[j]); j++; } }
      seq = out;
    });
    return seq;
  };
  Brain.prototype.bytesOf = function (id, out = []) {
    if (id < this.off) return out;
    if (id < this.off + 256) { out.push(id - this.off); return out; }
    const p = this.meta.merges[id - this.off - 256]; this.bytesOf(p[0], out); this.bytesOf(p[1], out); return out;
  };
  Brain.prototype.decode = function (id) { return new TextDecoder().decode(new Uint8Array(this.bytesOf(id))); };

  // y = x W^T + b for every row; W is [out, in]
  function linear(x, n, inD, W, b) {
    const outD = W.shape[0], y = new Float32Array(n * outD), w = W.data, bb = b ? b.data : null;
    for (let r = 0; r < n; r++) for (let o = 0; o < outD; o++) {
      let s = bb ? bb[o] : 0; const xo = r * inD, wo = o * inD;
      for (let i = 0; i < inD; i++) s += x[xo + i] * w[wo + i];
      y[r * outD + o] = s;
    }
    return y;
  }
  function layerNorm(x, n, d, g, b) {
    const y = new Float32Array(n * d);
    for (let r = 0; r < n; r++) {
      let m = 0; for (let i = 0; i < d; i++) m += x[r * d + i]; m /= d;
      let v = 0; for (let i = 0; i < d; i++) { const z = x[r * d + i] - m; v += z * z; } v /= d;
      const s = 1 / Math.sqrt(v + 1e-5);
      for (let i = 0; i < d; i++) y[r * d + i] = (x[r * d + i] - m) * s * g.data[i] + b.data[i];
    }
    return y;
  }
  const erf = x => { // Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7), PyTorch GELU uses exact erf
    const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + .3275911 * x);
    return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-x * x));
  };
  const gelu = x => .5 * x * (1 + erf(x / Math.SQRT2));

  Brain.prototype.run = function (ids) {
    const m = this.meta, d = m.dim, H = m.n_heads, hd = d / H, n = ids.length, g = this.get;
    const te = g("embedding.token.embedding.weight").data, pe = g("embedding.position.embedding.weight").data;
    let x = new Float32Array(n * d);
    for (let r = 0; r < n; r++) for (let i = 0; i < d; i++) x[r * d + i] = te[ids[r] * d + i] + pe[r * d + i];
    const attn = [];
    for (let L = 0; L < m.n_layers; L++) {
      const p = `transformer_blocks.${L}.`;
      const h = layerNorm(x, n, d, g(p + "attention_norm.weight"), g(p + "attention_norm.bias"));
      const q = linear(h, n, d, g(p + "attention.query.weight"), g(p + "attention.query.bias"));
      const k = linear(h, n, d, g(p + "attention.key.weight"), g(p + "attention.key.bias"));
      const v = linear(h, n, d, g(p + "attention.value.weight"), g(p + "attention.value.bias"));
      const ctxv = new Float32Array(n * d), heads = [];
      for (let hh = 0; hh < H; hh++) {
        const A = [];
        for (let i = 0; i < n; i++) {
          const row = new Float32Array(n); let mx = -Infinity;
          for (let j = 0; j <= i; j++) { let s = 0; for (let e = 0; e < hd; e++) s += q[i * d + hh * hd + e] * k[j * d + hh * hd + e]; s /= Math.sqrt(hd); row[j] = s; if (s > mx) mx = s; }
          let sum = 0; for (let j = 0; j <= i; j++) { row[j] = Math.exp(row[j] - mx); sum += row[j]; }
          for (let j = 0; j <= i; j++) row[j] /= sum;
          for (let e = 0; e < hd; e++) { let s = 0; for (let j = 0; j <= i; j++) s += row[j] * v[j * d + hh * hd + e]; ctxv[i * d + hh * hd + e] = s; }
          A.push(row);
        }
        heads.push(A);
      }
      attn.push(heads);
      const o = linear(ctxv, n, d, g(p + "attention.output.weight"), g(p + "attention.output.bias"));
      for (let i = 0; i < x.length; i++) x[i] += o[i];
      const h2 = layerNorm(x, n, d, g(p + "feed_forward_norm.weight"), g(p + "feed_forward_norm.bias"));
      const W1 = g(p + "feed_forward.network.0.weight"), f1 = linear(h2, n, d, W1, g(p + "feed_forward.network.0.bias"));
      for (let i = 0; i < f1.length; i++) f1[i] = gelu(f1[i]);
      const f2 = linear(f1, n, W1.shape[0], g(p + "feed_forward.network.2.weight"), g(p + "feed_forward.network.2.bias"));
      for (let i = 0; i < x.length; i++) x[i] += f2[i];
    }
    const last = layerNorm(x.subarray((n - 1) * d, n * d), 1, d, g("final_norm.weight"), g("final_norm.bias"));
    const logits = linear(last, 1, d, g("lm_head.weight"), null);
    let mx = -Infinity; for (const z of logits) if (z > mx) mx = z;
    let sum = 0; const pr = Array.from(logits, z => { const e = Math.exp(z - mx); sum += e; return e; });
    const top = pr.map((p, i) => [i, p / sum]).sort((a, b) => b[1] - a[1]).slice(0, 5);
    return { attn, top };
  };
  root.ZyrnexaBrain = Brain;
  if (typeof module !== "undefined") module.exports = Brain;
})(typeof window !== "undefined" ? window : globalThis);
