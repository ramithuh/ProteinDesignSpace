export function checkAbort(signal) {
  if (signal?.aborted)
    throw signal.reason ?? new DOMException("Aborted", "AbortError");
}
// Exact IEEE-754 binary16 decode (subnormals, signed zero, inf and NaN).
export function halfToFloat(h) {
  const s = h >>> 15 ? -1 : 1,
    e = (h >>> 10) & 31,
    m = h & 1023;
  return e === 0
    ? (s * 2 ** -14 * m) / 1024
    : e === 31
      ? m
        ? NaN
        : s * Infinity
      : s * 2 ** (e - 15) * (1 + m / 1024);
}
export const FORMAT = "stabddg-safetensors-v1";
export const MODEL = "stab-ddg";
export const PRECISIONS = ["fp32", "fp16", "int8"];
const MAX_SHARD_BYTES = 25000000;
const CACHE_NAME = "stabddg-v1";
const sizeOf = { F32: 4, F16: 2, I8: 1, I32: 4 };
const sameShape = (a, b) =>
  a.length === b.length && a.every((x, i) => x === b[i]);
export function parseSafetensors(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 8)
    throw new Error("Invalid safetensors buffer");
  const v = new DataView(buffer),
    n = Number(v.getBigUint64(0, true));
  if (!Number.isSafeInteger(n) || n < 2 || n > buffer.byteLength - 8)
    throw new Error("Invalid safetensors header length");
  const header = JSON.parse(
      new TextDecoder().decode(new Uint8Array(buffer, 8, n)),
    ),
    out = {};
  const ranges = [];
  for (const [key, t] of Object.entries(header)) {
    if (key === "__metadata__") continue;
    const [a, b] = t.data_offsets ?? [],
      count = t.shape?.reduce((a, b) => a * b, 1);
    if (
      !sizeOf[t.dtype] ||
      !Array.isArray(t.shape) ||
      !t.shape.every((x) => Number.isSafeInteger(x) && x > 0) ||
      !Number.isSafeInteger(a) ||
      !Number.isSafeInteger(b) ||
      a < 0 ||
      b < a ||
      8 + n + b > buffer.byteLength ||
      b - a !== count * sizeOf[t.dtype]
    )
      throw new Error(`Invalid tensor: ${key}`);
    ranges.push([a, b]);
    out[key] = {
      shape: t.shape,
      dtype: t.dtype,
      bytes: new Uint8Array(buffer.slice(8 + n + a, 8 + n + b)),
    };
  }
  ranges.sort((a, b) => a[0] - b[0]);
  for (let i = 1; i < ranges.length; i++)
    if (ranges[i][0] < ranges[i - 1][1])
      throw new Error("Overlapping safetensors tensors");
  return out;
}
// F32 is copied, F16 is decoded exactly and I8 is dequantized as int8 * scale[row]
// with one fp32 multiply, the arithmetic of the PyTorch reload of the bundle.
export function tensorToFloat(t) {
  const n = t.shape.reduce((a, b) => a * b, 1),
    a = new Float32Array(n),
    v = new DataView(t.bytes.buffer, t.bytes.byteOffset, t.bytes.byteLength),
    rowSize = n / t.shape[0];
  if (t.dtype === "F32")
    for (let i = 0; i < n; i++) a[i] = v.getFloat32(i * 4, true);
  else if (t.dtype === "F16")
    for (let i = 0; i < n; i++) a[i] = halfToFloat(v.getUint16(i * 2, true));
  else if (t.dtype === "I8") {
    if (!t.scale) throw new Error("INT8 tensor without scales");
    for (let i = 0; i < n; i++)
      a[i] = v.getInt8(i) * t.scale[Math.floor(i / rowSize)];
  } else throw new Error(`Unsupported weight dtype ${t.dtype}`);
  return a;
}
async function digest(buffer) {
  if (!globalThis.crypto?.subtle)
    throw new Error("Web Crypto is required for SHA-256 validation");
  return [...new Uint8Array(await crypto.subtle.digest("SHA-256", buffer))]
    .map((x) => x.toString(16).padStart(2, "0"))
    .join("");
}
// Persistent storage is best effort: Private Mode (SecurityError), a full disk
// (QuotaExceededError) or a missing API all fall back to plain fetching.
async function storage(cache) {
  try {
    if (cache === "cache") {
      const c = await globalThis.caches.open(CACHE_NAME);
      return {
        get: async (u) => (await c.match(u))?.arrayBuffer(),
        put: async (u, b) => c.put(u, new Response(b)),
      };
    }
    if (cache === "opfs") {
      const root = await globalThis.navigator.storage.getDirectory(),
        dir = await root.getDirectoryHandle(CACHE_NAME, { create: true });
      const key = async (u) => digest(new TextEncoder().encode(u).buffer);
      return {
        get: async (u) =>
          (
            await (await dir.getFileHandle(await key(u))).getFile()
          ).arrayBuffer(),
        put: async (u, b) => {
          const f = await dir.getFileHandle(await key(u), { create: true }),
            w = await f.createWritable();
          try {
            await w.write(b);
            await w.close();
          } catch (e) {
            await w.abort().catch(() => {});
            throw e;
          }
        },
      };
    }
  } catch {
    /* fetching remains available */
  }
  return null;
}
function checkManifest(m, precision, variant) {
  if (
    m?.format !== FORMAT ||
    m.model !== MODEL ||
    m.precision !== precision ||
    !Array.isArray(m.shards) ||
    !m.shards.length ||
    !m.tensors ||
    typeof m.tensors !== "object"
  )
    throw new Error("Invalid StaB-ddG manifest");
  if (variant !== undefined && m.variant !== variant)
    throw new Error(
      `Manifest variant ${m.variant} does not match requested ${variant}`,
    );
  return m;
}
export async function loadWeights({
  baseUrl,
  precision = "fp32",
  variant,
  read,
  cache = "none",
  signal,
  onProgress,
} = {}) {
  if (!baseUrl) throw new Error("baseUrl is required");
  if (!PRECISIONS.includes(precision)) throw new Error("Invalid precision");
  if (!["none", "cache", "opfs"].includes(cache))
    throw new Error("Invalid cache");
  checkAbort(signal);
  const root = String(baseUrl).replace(/\/$/, ""),
    base = /(fp32|fp16|int8)$/.test(root) ? root : `${root}/${precision}`;
  const st = await storage(cache);
  const parseManifest = (b) =>
    checkManifest(
      JSON.parse(new TextDecoder().decode(b)),
      precision,
      variant,
    );
  async function get(url, expected) {
    checkAbort(signal);
    async function valid(b) {
      if (!(b instanceof ArrayBuffer))
        throw new Error("read(url) must return ArrayBuffer");
      if (!expected) parseManifest(b);
      else if (b.byteLength !== expected.byteLength)
        throw new Error(
          `Shard byteLength mismatch: ${url} (${b.byteLength} != ${expected.byteLength})`,
        );
      else if ((await digest(b)) !== expected.sha256)
        throw new Error(`Shard SHA-256 mismatch: ${url}`);
      return b;
    }
    if (st) {
      let hit;
      try {
        hit = await st.get(url);
      } catch {
        /* cache miss or storage failure */
      }
      if (hit) {
        try {
          return await valid(hit);
        } catch {
          /* corrupt or stale cache entry: refetch */
        }
      }
      checkAbort(signal);
    }
    let b;
    if (read) b = await read(url, { signal });
    else {
      const response = await fetch(url, { signal });
      if (!response.ok) throw new Error(`HTTP ${response.status}: ${url}`);
      b = await response.arrayBuffer();
    }
    checkAbort(signal);
    await valid(b);
    checkAbort(signal);
    if (st)
      try {
        await st.put(url, b);
      } catch {
        /* quota or security failure: keep the verified download */
      }
    return b;
  }
  const manifest = parseManifest(await get(`${base}/manifest.json`));
  const raw = new Map();
  let loaded = 0;
  onProgress?.({ phase: "weights", loaded, total: manifest.total_bytes });
  for (const shard of manifest.shards) {
    if (
      typeof shard.file !== "string" ||
      !/^[\w.-]+\.safetensors$/.test(shard.file) ||
      raw.has(shard.file) ||
      !Number.isSafeInteger(shard.byteLength) ||
      shard.byteLength <= 0 ||
      shard.byteLength > MAX_SHARD_BYTES ||
      !/^[a-f0-9]{64}$/.test(shard.sha256)
    )
      throw new Error("Invalid shard metadata");
    const b = await get(`${base}/${shard.file}`, shard);
    raw.set(shard.file, parseSafetensors(b));
    loaded += b.byteLength;
    onProgress?.({ phase: "weights", loaded, total: manifest.total_bytes });
    checkAbort(signal);
  }
  if (loaded !== manifest.total_bytes)
    throw new Error("Manifest byte total mismatch");
  const tensors = {};
  let params = 0;
  for (const [name, entry] of Object.entries(manifest.tensors)) {
    const parts = entry.parts ?? [entry],
      dtype = entry.dtype;
    if (!Array.isArray(parts) || !parts.length || !sizeOf[dtype])
      throw new Error(`Invalid tensor entry ${name}`);
    // A multipart tensor declares its full shape; a single part is the tensor.
    const shape = entry.shape;
    if (
      !Array.isArray(shape) ||
      !shape.length ||
      !shape.every((x) => Number.isSafeInteger(x) && x > 0)
    )
      throw new Error(`Invalid tensor shape ${name}`);
    const count = shape.reduce((a, b) => a * b, 1),
      bytes = new Uint8Array(count * sizeOf[dtype]);
    const scale = dtype === "I8" ? new Float32Array(shape[0]) : undefined;
    let row = 0,
      offset = 0;
    for (const part of parts) {
      const t = raw.get(part.shard)?.[part.key];
      if (
        !t ||
        part.dtype !== dtype ||
        t.dtype !== dtype ||
        part.row_start !== row ||
        !Array.isArray(part.shape) ||
        !sameShape(t.shape, part.shape) ||
        !sameShape(t.shape.slice(1), shape.slice(1))
      )
        throw new Error(`Invalid multipart tensor ${name}`);
      if (offset + t.bytes.byteLength > bytes.byteLength)
        throw new Error(`Oversized tensor ${name}`);
      bytes.set(t.bytes, offset);
      offset += t.bytes.byteLength;
      if (scale) {
        const s = raw.get(part.shard)?.[part.quant?.scale_tensor];
        if (
          !s ||
          s.dtype !== "F32" ||
          s.shape.length !== 1 ||
          s.shape[0] !== t.shape[0] ||
          part.quant.scheme !== "symmetric_per_row" ||
          part.quant.axis !== 0
        )
          throw new Error(`Missing colocated scales ${name}`);
        scale.set(tensorToFloat(s), row);
      }
      row += t.shape[0];
    }
    if (offset !== bytes.byteLength || row !== shape[0])
      throw new Error(`Incomplete tensor ${name}`);
    tensors[name] = { shape, dtype, bytes, scale };
    params += count;
  }
  if (
    params !== manifest.total_params ||
    Object.keys(tensors).length !== manifest.num_tensors
  )
    throw new Error("Manifest tensor totals mismatch");
  return { manifest, tensors };
}
