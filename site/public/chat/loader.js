// Downloads model chunks once, verifies each sha256, keeps them in the Cache API (offline on the next visit).
export const MODEL_CACHE = "zyrnexa-models-v1";

export async function verifyChunk(bytes, sha256hex) {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("") === sha256hex;
}

async function fetchBytes(url, reload) {
  const r = await fetch(url, reload ? { cache: "reload" } : {});
  if (!r.ok) throw new Error(`Download failed (${r.status}): ${url}`);
  return new Uint8Array(await r.arrayBuffer());
}

// One chunk: cache hit if it verifies, else download (and once more on a bad hash), else throw.
async function getChunk(cache, url, sha) {
  const hit = cache && (await cache.match(url));
  if (hit) {
    const b = new Uint8Array(await hit.arrayBuffer());
    if (await verifyChunk(b, sha)) return { bytes: b, fromCache: true };
    await cache.delete(url);
  }
  for (const reload of [false, true]) {
    const b = await fetchBytes(url, reload);
    if (await verifyChunk(b, sha)) {
      if (cache) await cache.put(url, new Response(b));
      return { bytes: b, fromCache: false };
    }
  }
  throw new Error(`Model file damaged: ${url.split("/").pop()}`);
}

// variant: manifest.variants[x]. Returns all chunks joined into one Uint8Array (the ONNX external data).
export async function loadVariant(baseUrl, variant, onProgress = () => {}) {
  const cache = typeof caches !== "undefined" ? await caches.open(MODEL_CACHE) : null;
  const out = new Uint8Array(variant.total_bytes);
  let off = 0, cached = 0;
  for (const c of variant.chunks) {
    const { bytes, fromCache } = await getChunk(cache, new URL(c.file, baseUrl).href, c.sha256);
    if (bytes.length !== c.bytes) throw new Error(`Model file damaged: ${c.file}`);
    out.set(bytes, off);
    off += bytes.length;
    cached += fromCache ? 1 : 0;
    onProgress(off, variant.total_bytes);
  }
  return { data: out, allFromCache: cached === variant.chunks.length };
}

// Plain cached download (runtime files without a manifest hash), joined in order.
export async function loadParts(urls, cacheName) {
  const cache = typeof caches !== "undefined" ? await caches.open(cacheName) : null;
  const parts = [];
  for (const url of urls) {
    const href = new URL(url, self.location.href).href;
    const hit = cache && (await cache.match(href));
    let b;
    if (hit) b = new Uint8Array(await hit.arrayBuffer());
    else {
      b = await fetchBytes(href, false);
      if (cache) await cache.put(href, new Response(b));
    }
    parts.push(b);
  }
  const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.length; }
  return out;
}
