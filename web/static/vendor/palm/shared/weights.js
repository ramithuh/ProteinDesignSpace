/**
 * Sharded `palm-safetensors-v1` loader: browser `fetch` or an injected `read(url)`,
 * exact byteLength + SHA-256 verification, multipart row reassembly, optional
 * Cache API / OPFS persistence with graceful fallback, and F32/F16/I8 decoders.
 *
 * Zero npm dependencies and zero Node built-ins: Web Crypto, fetch, Cache API and
 * OPFS are the only platform APIs touched, and every one of them is optional or
 * injectable so the same module runs under Node's test runner.
 */
export const FORMAT = "palm-safetensors-v1";
export const SHARD_CAP = 25_000_000;
/** Bytes per element for every dtype the export format emits. */
export const DTYPE_BYTES = { F32: 4, F16: 2, I8: 1, I32: 4, I64: 8 };
const FLOAT_DTYPES = ["F32", "F16", "I8"];

/** IEEE-754 binary16 -> float64 (exact; binary16 is a strict subset of binary64). */
export function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1,
    e = (h >>> 10) & 0x1f,
    m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

export function numel(shape) {
  return shape.reduce((a, b) => a * b, 1);
}

function hex(buffer) {
  return Array.from(new Uint8Array(buffer), (x) =>
    x.toString(16).padStart(2, "0"),
  ).join("");
}

export async function sha256Hex(data) {
  if (!globalThis.crypto?.subtle)
    throw new Error("Web Crypto SHA-256 is required to verify weight shards");
  return hex(await crypto.subtle.digest("SHA-256", data));
}

/** Parse one `.safetensors` blob into `{dtype, shape, bytes}` views over `buffer`. */
export function parseSafetensors(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 10)
    throw new Error("Invalid safetensors buffer");
  const view = new DataView(buffer);
  const n = Number(view.getBigUint64(0, true));
  if (!Number.isSafeInteger(n) || n < 2 || n + 8 > buffer.byteLength)
    throw new Error("Invalid safetensors header");
  let header;
  try {
    header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, n)));
  } catch {
    throw new Error("Invalid safetensors header");
  }
  if (!header || typeof header !== "object" || Array.isArray(header))
    throw new Error("Invalid safetensors header");
  const tensors = {};
  for (const [name, rec] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const width = DTYPE_BYTES[rec?.dtype];
    if (
      !width ||
      !Array.isArray(rec.shape) ||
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
      b - a !== numel(rec.shape) * width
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

/**
 * Decode a loaded tensor to Float32Array.
 *
 * `I8` is symmetric per-output-channel: `axis === 0` means one scale per row of an
 * `[O, I]` Linear weight, `axis === 1` one scale per column of a `[K, CO]` Conv1d
 * weight (the `shaders.js scale[o]` convention the export format records).
 */
export function decodeTensor(t) {
  if (!FLOAT_DTYPES.includes(t.dtype))
    throw new Error(`Cannot decode ${t.dtype} to float32`);
  const count = numel(t.shape),
    out = new Float32Array(count),
    v = new DataView(t.bytes.buffer, t.bytes.byteOffset, t.bytes.byteLength);
  if (t.dtype === "F32") {
    for (let i = 0; i < count; i++) out[i] = v.getFloat32(i * 4, true);
    return out;
  }
  if (t.dtype === "F16") {
    for (let i = 0; i < count; i++) out[i] = halfToFloat(v.getUint16(i * 2, true));
    return out;
  }
  const width = t.shape.length > 1 ? t.shape[t.shape.length - 1] : 1,
    axis = t.quantAxis ?? 0;
  if (!t.scales) throw new Error("Quantized tensor is missing its scales");
  for (let i = 0; i < count; i++)
    out[i] = v.getInt8(i) * t.scales[axis === 0 ? Math.floor(i / width) : i % width];
  return out;
}

/** Relative RMS / max abs deviation / Pearson correlation between two arrays. */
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
    relRms: Math.sqrt(d / Math.max(r, 1e-30)),
    maxAbs,
    correlation:
      (ab - (sa * sb) / a.length) /
      Math.sqrt(
        Math.max(
          1e-30,
          (aa - (sa * sa) / a.length) * (bb - (sb * sb) / a.length),
        ),
      ),
  };
}

export function validateManifest(m) {
  if (!m || typeof m !== "object" || m.format !== FORMAT)
    throw new Error("Unsupported PALM bundle format");
  if (
    !m.tensors ||
    typeof m.tensors !== "object" ||
    !Array.isArray(m.shards) ||
    !m.shards.length ||
    Object.keys(m.tensors).length !== m.num_tensors
  )
    throw new Error("Invalid tensor manifest");
  const shards = new Set();
  let bytes = 0,
    params = 0;
  for (const s of m.shards) {
    if (
      !/^[a-zA-Z0-9_.-]+\.safetensors$/.test(s.file) ||
      shards.has(s.file) ||
      !Number.isSafeInteger(s.byteLength) ||
      s.byteLength < 10 ||
      s.byteLength > SHARD_CAP ||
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
      !DTYPE_BYTES[r.dtype] ||
      !Array.isArray(r.shape) ||
      r.shape.length > 2 ||
      r.shape.some((d) => !Number.isSafeInteger(d) || d <= 0)
    )
      throw new Error(`Invalid tensor shape/dtype: ${name}`);
    params += numel(r.shape);
    const rows = r.shape.length ? r.shape[0] : 1,
      parts = r.parts ?? [r];
    if (!Array.isArray(parts) || !parts.length)
      throw new Error(`Invalid multipart rows: ${name}`);
    if (r.parts && r.shape.length < 1)
      throw new Error(`Scalar tensors cannot be split: ${name}`);
    let row = 0;
    for (const p of parts) {
      if (
        !shards.has(p.shard) ||
        p.dtype !== r.dtype ||
        typeof (p.key ?? name) !== "string" ||
        !Array.isArray(p.shape) ||
        p.shape.length !== r.shape.length ||
        p.shape.some((d) => !Number.isSafeInteger(d) || d <= 0) ||
        (p.row_start ?? 0) !== row ||
        p.shape.slice(1).toString() !== r.shape.slice(1).toString()
      )
        throw new Error(`Invalid multipart rows: ${name}`);
      row += r.shape.length ? p.shape[0] : 1;
      if (r.dtype === "I8") {
        const q = p.quant;
        if (
          !q ||
          q.scheme !== "symmetric_per_output_channel" ||
          ![0, 1].includes(q.axis) ||
          typeof q.scale_tensor !== "string" ||
          q.scale_dtype !== "F32" ||
          r.shape.length !== 2
        )
          throw new Error(`Missing per-output-channel quantization: ${name}`);
      } else if (p.quant)
        throw new Error(`Unexpected quantization on ${r.dtype}: ${name}`);
    }
    if (row !== rows) throw new Error(`Incomplete tensor rows: ${name}`);
  }
  if (params !== m.total_params) throw new Error("Parameter count mismatch");
  return m;
}

/**
 * Storage-backed byte fetcher. Any `SecurityError`/`QuotaExceededError` (Safari
 * Private Mode denies both the Cache API and OPFS) degrades to a plain network
 * fetch and reports the reason through `onProgress`.
 */
function byteFetcher({ read, signal, onProgress, cache, cacheName }) {
  return async (url) => {
    signal?.throwIfAborted();
    if (read) return read(url);
    let storage = null,
      key = null,
      cached = null;
    try {
      if (cache === "cache" && globalThis.caches) {
        storage = await caches.open(cacheName);
        cached = await storage.match(url);
      }
      if (cache === "opfs" && globalThis.navigator?.storage?.getDirectory) {
        storage = await (
          await navigator.storage.getDirectory()
        ).getDirectoryHandle(cacheName, { create: true });
        key = await sha256Hex(new TextEncoder().encode(url));
        try {
          return await (
            await (await storage.getFileHandle(key)).getFile()
          ).arrayBuffer();
        } catch (e) {
          if (e.name !== "NotFoundError") throw e;
        }
      }
    } catch (e) {
      storage = null;
      key = null;
      onProgress?.({ phase: "cache-warning", message: e.message, name: e.name });
    }
    if (cached) return cached.arrayBuffer();
    if (!globalThis.fetch)
      throw new Error("No fetch available; pass read(url) to load weights");
    const response = await fetch(url, { signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}: ${url}`);
    const data = await response.arrayBuffer();
    if (storage) {
      try {
        if (key) {
          const writer = await (
            await storage.getFileHandle(key, { create: true })
          ).createWritable();
          await writer.write(data);
          await writer.close();
        } else await storage.put(url, new Response(data));
      } catch (e) {
        onProgress?.({
          phase: "cache-warning",
          message: e.message,
          name: e.name,
        });
      }
    }
    return data;
  };
}

/**
 * Load every shard of one bundle (`<baseUrl>/manifest.json` + `shard-NNN.safetensors`).
 *
 * Returns `{manifest, config, weights}` where each weight is
 * `{dtype, shape, bytes, scales?, quantAxis?, layout?, conv1d?}` — call `decodeTensor`
 * to materialise float32. Pass `onTensor` to stream tensors out instead of keeping
 * the whole bundle resident.
 */
export async function loadWeights(
  baseUrl,
  {
    read,
    signal,
    onProgress,
    cache = "none",
    cacheName = "palm-webgpu-v1",
    onTensor,
  } = {},
) {
  if (!["none", "cache", "opfs"].includes(cache))
    throw new RangeError("Unknown cache mode");
  const fetchBytes = byteFetcher({ read, signal, onProgress, cache, cacheName }),
    base = String(baseUrl).replace(/\/$/, "");
  let manifest;
  try {
    manifest = JSON.parse(
      new TextDecoder().decode(await fetchBytes(`${base}/manifest.json`)),
    );
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new Error(`Cannot read ${base}/manifest.json: ${e.message}`);
  }
  validateManifest(manifest);
  const byShard = new Map(),
    pending = new Map(),
    weights = {};
  for (const [name, rec] of Object.entries(manifest.tensors))
    for (const part of rec.parts ?? [rec]) {
      if (!byShard.has(part.shard)) byShard.set(part.shard, []);
      byShard.get(part.shard).push({ name, rec, part });
    }
  let loaded = 0,
    completed = 0;
  for (const shard of manifest.shards) {
    signal?.throwIfAborted();
    const data = await fetchBytes(`${base}/${shard.file}`);
    signal?.throwIfAborted();
    if (data.byteLength !== shard.byteLength)
      throw new Error(`Shard size mismatch: ${shard.file}`);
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
          bytes: new Uint8Array(numel(rec.shape) * DTYPE_BYTES[rec.dtype]),
          remaining: (rec.parts ?? [rec]).length,
        };
        if (rec.layout) t.layout = rec.layout;
        if (rec.conv1d) t.conv1d = rec.conv1d;
        if (rec.inference_unused) t.inferenceUnused = true;
        if (rec.dtype === "I8") {
          t.quantAxis = part.quant.axis;
          t.scales = new Float32Array(rec.shape[t.quantAxis]);
        }
        pending.set(name, t);
      }
      const row = part.row_start ?? 0,
        stride =
          (rec.shape.length > 1 ? rec.shape[1] : 1) * DTYPE_BYTES[rec.dtype];
      t.bytes.set(raw.bytes, row * stride);
      if (part.quant) {
        if (part.quant.axis !== t.quantAxis)
          throw new Error(`Inconsistent quantization axis: ${name}`);
        const scale = parsed[part.quant.scale_tensor],
          // axis 0 splits with the rows; axis 1 repeats the full column vector.
          expected = t.quantAxis === 0 ? part.shape[0] : rec.shape[1];
        if (
          !scale ||
          scale.dtype !== "F32" ||
          scale.shape.length !== 1 ||
          scale.shape[0] !== expected ||
          part.quant.scale_shape?.toString() !== scale.shape.toString()
        )
          throw new Error(`Invalid colocated scale: ${name}`);
        const values = decodeTensor(scale);
        if (values.some((v) => !Number.isFinite(v) || v <= 0))
          throw new Error(`Invalid scale value: ${name}`);
        t.scales.set(values, t.quantAxis === 0 ? row : 0);
      }
      if (--t.remaining === 0) {
        completed++;
        delete t.remaining;
        pending.delete(name);
        if (onTensor) await onTensor(name, t);
        else weights[name] = t;
      }
    }
    loaded += shard.byteLength;
    onProgress?.({
      phase: "weights",
      loaded,
      total: manifest.total_bytes,
      file: shard.file,
    });
  }
  signal?.throwIfAborted();
  if (pending.size || completed !== manifest.num_tensors)
    throw new Error("Incomplete bundle");
  return { manifest, config: manifest.config, weights };
}

/** Decode every float tensor of a bundle, skipping inference-unused integer buffers. */
export function decodeBundle(weights) {
  const out = {};
  for (const [name, t] of Object.entries(weights)) {
    if (!FLOAT_DTYPES.includes(t.dtype)) continue;
    out[name] = decodeTensor(t);
  }
  return out;
}
