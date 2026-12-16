/**
 * `ablang2-safetensors-v1` bundle loading: safetensors parsing, manifest
 * validation, SHA-256 verification, row-split reassembly and dequantization.
 *
 * Zero dependencies: Web Crypto, `fetch`, the Cache API and OPFS are the only
 * platform APIs touched, and every storage path degrades to a plain fetch.
 */
export const BUNDLE_FORMAT = "ablang2-safetensors-v1";
export const SHARD_CAP_BYTES = 25_000_000;
const STORE_NAME = "ablang2-v1";
const ELEMENT_BYTES = { F32: 4, F16: 2, I8: 1, I32: 4 };

export function halfToFloat(h) {
  const s = h & 32768 ? -1 : 1,
    e = (h >>> 10) & 31,
    m = h & 1023;
  return (
    s *
    (e === 0
      ? m * 2 ** -24
      : e === 31
        ? m
          ? NaN
          : Infinity
        : (1 + m / 1024) * 2 ** (e - 15))
  );
}

export function parseSafetensors(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 10)
    throw new Error("Invalid safetensors buffer");
  const view = new DataView(buffer);
  const n = Number(view.getBigUint64(0, true));
  if (!Number.isSafeInteger(n) || n < 2 || n + 8 > buffer.byteLength)
    throw new Error("Invalid safetensors header");
  const header = JSON.parse(
    new TextDecoder().decode(new Uint8Array(buffer, 8, n)),
  );
  if (!header || typeof header !== "object" || Array.isArray(header))
    throw new Error("Invalid safetensors header");
  const tensors = {};
  for (const [name, rec] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const bytesPerElement = ELEMENT_BYTES[rec?.dtype];
    if (
      !bytesPerElement ||
      !Array.isArray(rec.shape) ||
      !rec.shape.length ||
      rec.shape.some((d) => !Number.isSafeInteger(d) || d <= 0) ||
      !Array.isArray(rec.data_offsets) ||
      rec.data_offsets.length !== 2
    )
      throw new Error(`Invalid tensor: ${name}`);
    const [a, b] = rec.data_offsets;
    if (
      !Number.isSafeInteger(a) ||
      !Number.isSafeInteger(b) ||
      a < 0 ||
      b < a ||
      8 + n + b > buffer.byteLength ||
      b - a !== rec.shape.reduce((x, y) => x * y, 1) * bytesPerElement
    )
      throw new Error(`Invalid tensor: ${name}`);
    tensors[name] = {
      dtype: rec.dtype,
      shape: rec.shape,
      bytes: new Uint8Array(buffer, 8 + n + a, b - a),
    };
  }
  return tensors;
}

/** Dequantize to F32. `I8` reads the per-output-row `scales` companion. */
export function decodeTensor(t) {
  const count = t.shape.reduce((a, b) => a * b, 1),
    out = new Float32Array(count),
    view = new DataView(t.bytes.buffer, t.bytes.byteOffset, t.bytes.byteLength),
    width = t.shape[1] ?? 1;
  if (t.dtype === "I8" && !(t.scales?.length >= Math.ceil(count / width)))
    throw new Error("I8 tensor is missing its per-row scales");
  for (let i = 0; i < count; i++)
    out[i] =
      t.dtype === "F32"
        ? view.getFloat32(i * 4, true)
        : t.dtype === "F16"
          ? halfToFloat(view.getUint16(i * 2, true))
          : t.dtype === "I32"
            ? view.getInt32(i * 4, true)
            : view.getInt8(i) * t.scales[(i / width) | 0];
  return out;
}

/** relRMS / maxAbs / Pearson r of `a` against reference `b` (see tools/upstream.py). */
export function diffStats(a, b) {
  if (a.length !== b.length) throw new Error("Shape mismatch");
  let d = 0,
    r = 0,
    maxAbs = 0,
    sa = 0,
    sb = 0,
    aa = 0,
    bb = 0,
    ab = 0;
  for (let i = 0; i < a.length; i++) {
    if (!Number.isFinite(a[i]) || !Number.isFinite(b[i]))
      throw new Error(`Nonfinite value at ${i}`);
    const e = a[i] - b[i];
    d += e * e;
    r += b[i] * b[i];
    maxAbs = Math.max(maxAbs, Math.abs(e));
    sa += a[i];
    sb += b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
    ab += a[i] * b[i];
  }
  return {
    relRms: Math.sqrt(d / Math.max(r, 1e-300)),
    maxAbs,
    correlation:
      a.length > 1
        ? (ab - (sa * sb) / a.length) /
          Math.sqrt(
            Math.max(
              1e-300,
              (aa - (sa * sa) / a.length) * (bb - (sb * sb) / a.length),
            ),
          )
        : 1,
  };
}

async function sha256Hex(data) {
  if (!globalThis.crypto?.subtle)
    throw new Error("Web Crypto SHA-256 is required to verify shards");
  return Array.from(
    new Uint8Array(await crypto.subtle.digest("SHA-256", data)),
    (x) => x.toString(16).padStart(2, "0"),
  ).join("");
}

/**
 * Open the requested persistent store. Returns `null` — never throws — when the
 * Cache API or OPFS is absent or refuses access (Safari Private Mode raises
 * `SecurityError`, a full origin raises `QuotaExceededError`).
 */
async function openStore(cache, warn) {
  try {
    if (cache === "cache" && globalThis.caches)
      return { kind: "cache", handle: await caches.open(STORE_NAME) };
    if (cache === "opfs" && globalThis.navigator?.storage?.getDirectory)
      return {
        kind: "opfs",
        handle: await (
          await navigator.storage.getDirectory()
        ).getDirectoryHandle(STORE_NAME, { create: true }),
      };
  } catch (e) {
    warn(`${e?.name ?? "Error"}: ${e?.message ?? e}`);
  }
  return null;
}

async function storeGet(store, url, warn) {
  if (!store) return null;
  try {
    if (store.kind === "cache") {
      const hit = await store.handle.match(url);
      return hit ? await hit.arrayBuffer() : null;
    }
    const name = await sha256Hex(new TextEncoder().encode(url));
    return await (await (await store.handle.getFileHandle(name)).getFile()).arrayBuffer();
  } catch (e) {
    if (e?.name !== "NotFoundError")
      warn(`${e?.name ?? "Error"}: ${e?.message ?? e}`, url);
    return null;
  }
}

async function storePut(store, url, data, warn) {
  if (!store) return;
  try {
    if (store.kind === "cache") {
      await store.handle.put(url, new Response(data));
      return;
    }
    const name = await sha256Hex(new TextEncoder().encode(url)),
      writer = await (
        await store.handle.getFileHandle(name, { create: true })
      ).createWritable();
    await writer.write(data);
    await writer.close();
  } catch (e) {
    warn(`${e?.name ?? "Error"}: ${e?.message ?? e}`, url);
  }
}

export function validateManifest(m) {
  if (m?.format !== BUNDLE_FORMAT)
    throw new Error(`Unsupported AbLang2 bundle format: ${m?.format}`);
  if (
    !m.tensors ||
    typeof m.tensors !== "object" ||
    !Array.isArray(m.shards) ||
    !m.shards.length ||
    Object.keys(m.tensors).length !== m.num_tensors
  )
    throw new Error("Invalid tensor manifest");
  if (!m.config || typeof m.config !== "object")
    throw new Error("Manifest is missing its config block");
  const shards = new Set();
  let bytes = 0,
    params = 0;
  for (const s of m.shards) {
    if (
      !/^[a-zA-Z0-9_.-]+\.safetensors$/.test(s.file) ||
      shards.has(s.file) ||
      !Number.isSafeInteger(s.byteLength) ||
      s.byteLength < 10 ||
      s.byteLength > SHARD_CAP_BYTES ||
      s.bytes !== s.byteLength ||
      !/^[0-9a-f]{64}$/.test(s.sha256)
    )
      throw new Error("Invalid shard manifest");
    shards.add(s.file);
    bytes += s.byteLength;
  }
  if (bytes !== m.total_bytes) throw new Error("Bundle byte count mismatch");
  for (const [name, r] of Object.entries(m.tensors)) {
    if (
      !["F32", "F16", "I8"].includes(r.dtype) ||
      !Array.isArray(r.shape) ||
      r.shape.length < 1 ||
      r.shape.length > 2 ||
      r.shape.some((d) => !Number.isSafeInteger(d) || d <= 0)
    )
      throw new Error(`Invalid tensor shape/dtype: ${name}`);
    params += r.shape.reduce((a, b) => a * b, 1);
    let row = 0;
    for (const p of r.parts ?? [r]) {
      if (
        !shards.has(p.shard) ||
        p.dtype !== r.dtype ||
        !Array.isArray(p.shape) ||
        p.shape.length !== r.shape.length ||
        p.shape.some((d) => !Number.isSafeInteger(d) || d <= 0) ||
        p.row_start !== row ||
        p.shape.slice(1).toString() !== r.shape.slice(1).toString()
      )
        throw new Error(`Invalid multipart rows: ${name}`);
      row += p.shape[0];
      if (
        r.dtype === "I8" &&
        (!p.quant ||
          p.quant.scheme !== "symmetric_per_row" ||
          p.quant.axis !== 0 ||
          typeof p.quant.scale_tensor !== "string" ||
          r.shape.length !== 2)
      )
        throw new Error(`Missing per-row quantization: ${name}`);
    }
    if (row !== r.shape[0]) throw new Error(`Incomplete tensor rows: ${name}`);
  }
  if (params !== m.total_params) throw new Error("Parameter count mismatch");
  return m;
}

/**
 * Fetch, verify and reassemble a bundle.
 *
 * `onProgress({ loadedBytes, totalBytes, shardIndex, totalShards, file })` fires
 * once per verified shard; cache trouble is reported as
 * `{ phase: "cache-warning", message, file }` and never aborts the load.
 * `onTensor(name, tensor)` streams completed tensors instead of collecting them.
 */
export async function loadWeights(
  baseUrl,
  { read, signal, onProgress, cache = "none", onTensor } = {},
) {
  if (!["none", "cache", "opfs"].includes(cache))
    throw new RangeError(`Unknown cache mode: ${cache}`);
  const warn = (message, file) =>
    onProgress?.({ phase: "cache-warning", message, file });
  const store = read || cache === "none" ? null : await openStore(cache, warn);
  const fetchBytes = async (url) => {
    signal?.throwIfAborted();
    if (read) return read(url);
    const hit = await storeGet(store, url, warn);
    if (hit) return hit;
    const response = await fetch(url, { signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}: ${url}`);
    const data = await response.arrayBuffer();
    await storePut(store, url, data, warn);
    return data;
  };

  const base = String(baseUrl).replace(/\/$/, "");
  const manifest = validateManifest(
    JSON.parse(
      new TextDecoder().decode(await fetchBytes(`${base}/manifest.json`)),
    ),
  );
  const byShard = new Map(),
    pending = new Map(),
    weights = {};
  for (const [name, rec] of Object.entries(manifest.tensors))
    for (const part of rec.parts ?? [rec]) {
      if (!byShard.has(part.shard)) byShard.set(part.shard, []);
      byShard.get(part.shard).push({ name, rec, part });
    }

  let loadedBytes = 0,
    completed = 0;
  for (const [shardIndex, shard] of manifest.shards.entries()) {
    signal?.throwIfAborted();
    const data = await fetchBytes(`${base}/${shard.file}`);
    signal?.throwIfAborted();
    if (data.byteLength !== shard.byteLength)
      throw new Error(
        `Shard size mismatch: ${shard.file} (${data.byteLength} vs ${shard.byteLength})`,
      );
    if ((await sha256Hex(data)) !== shard.sha256)
      throw new Error(`Shard checksum mismatch: ${shard.file}`);
    const parsed = parseSafetensors(data);
    for (const { name, rec, part } of byShard.get(shard.file) ?? []) {
      const raw = parsed[part.key ?? name];
      if (
        !raw ||
        raw.dtype !== part.dtype ||
        raw.shape.toString() !== part.shape.toString()
      )
        throw new Error(`Manifest mismatch: ${name}`);
      let t = pending.get(name);
      if (!t) {
        t = {
          dtype: rec.dtype,
          shape: rec.shape,
          bytes: new Uint8Array(
            rec.shape.reduce((a, b) => a * b, 1) * ELEMENT_BYTES[rec.dtype],
          ),
          remaining: (rec.parts ?? [rec]).length,
        };
        if (rec.dtype === "I8") t.scales = new Float32Array(rec.shape[0]);
        pending.set(name, t);
      }
      const row = part.row_start ?? 0,
        stride = (rec.shape[1] ?? 1) * ELEMENT_BYTES[rec.dtype];
      t.bytes.set(raw.bytes, row * stride);
      if (part.quant) {
        const scale = parsed[part.quant.scale_tensor];
        if (
          !scale ||
          scale.dtype !== "F32" ||
          scale.shape.length !== 1 ||
          scale.shape[0] !== part.shape[0]
        )
          throw new Error(`Invalid colocated scale: ${name}`);
        const values = decodeTensor(scale);
        if (values.some((v) => !Number.isFinite(v) || v <= 0))
          throw new Error(`Invalid scale value: ${name}`);
        t.scales.set(values, row);
      }
      if (--t.remaining === 0) {
        completed++;
        delete t.remaining;
        pending.delete(name);
        if (onTensor) await onTensor(name, t);
        else weights[name] = t;
      }
    }
    loadedBytes += shard.byteLength;
    onProgress?.({
      phase: "weights",
      loadedBytes,
      totalBytes: manifest.total_bytes,
      shardIndex,
      totalShards: manifest.shards.length,
      file: shard.file,
    });
  }
  signal?.throwIfAborted();
  if (pending.size || completed !== manifest.num_tensors)
    throw new Error("Incomplete bundle");
  return { manifest, config: manifest.config, weights };
}
