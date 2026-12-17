/**
 * Manifest + shard loader for the `aimnet2-webgpu-v1` weight format.
 *
 * Works unchanged in browsers and in Node >= 22: bytes come either from `fetch`
 * (global or injected) relative to `baseUrl`, or from a caller-supplied
 * `fetchShard(filename, shardMeta)` callback (Node `fs`, OPFS, Cache API, ...).
 */
import { makeD3Table } from "./d3.js";

export const WEIGHTS_FORMAT = "aimnet2-webgpu-v1";
/** No shard may exceed this many bytes (static hosting limit the format is designed for). */
export const MAX_SHARD_BYTES = 25_000_000;

const DTYPES = {
  float32: { ctor: Float32Array, size: 4 },
  float64: { ctor: Float64Array, size: 8 },
};

function joinUrl(baseUrl, filename) {
  if (typeof baseUrl !== "string" || baseUrl.length === 0) {
    throw new Error("loadWeights: pass `baseUrl` (string) or a `fetchShard(filename, shardMeta)` callback");
  }
  return baseUrl.endsWith("/") ? baseUrl + filename : `${baseUrl}/${filename}`;
}

function resolveFetch(fetchImpl) {
  const f = fetchImpl ?? globalThis.fetch;
  if (typeof f !== "function") throw new Error("loadWeights: no fetch implementation available; pass `fetch` or `fetchShard`");
  return f;
}

/** Normalise whatever a fetchShard callback returned into a Uint8Array. */
async function toBytes(value, filename, onChunk) {
  if (value instanceof Uint8Array) return value;
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  if (ArrayBuffer.isView(value)) return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
  if (value && typeof value.arrayBuffer === "function") {
    // Response-like (or Blob). Stream when possible so progress is reported while downloading.
    if ("ok" in value && !value.ok) throw new Error(`Failed to fetch ${filename}: HTTP ${value.status} ${value.statusText ?? ""}`.trim());
    const reader = value.body && typeof value.body.getReader === "function" ? value.body.getReader() : null;
    if (!reader) return new Uint8Array(await value.arrayBuffer());
    const chunks = [];
    let size = 0;
    for (;;) {
      const { done, value: chunk } = await reader.read();
      if (done) break;
      chunks.push(chunk);
      size += chunk.byteLength;
      if (onChunk) onChunk(size);
    }
    const out = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) {
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return out;
  }
  throw new Error(`fetchShard("${filename}") must return an ArrayBuffer, a typed array or a Response`);
}

/** Lower-case hex SHA-256 of `bytes` using Web Crypto (browser and Node >= 22). */
export async function sha256Hex(bytes) {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) throw new Error("Web Crypto (crypto.subtle) is unavailable; cannot verify shard hashes (pass verifyHash: false to skip)");
  const digest = new Uint8Array(await subtle.digest("SHA-256", bytes));
  let hex = "";
  for (const b of digest) hex += b.toString(16).padStart(2, "0");
  return hex;
}

function validateManifest(manifest) {
  if (!manifest || manifest.format !== WEIGHTS_FORMAT) {
    throw new Error(`Unsupported weight manifest format "${manifest?.format}" (expected "${WEIGHTS_FORMAT}")`);
  }
  for (const key of ["members", "shards", "d3_table", "implemented_species", "d3_params", "cutoff", "coulomb_sr_rc"]) {
    if (manifest[key] === undefined) throw new Error(`Weight manifest is missing "${key}"`);
  }
  for (const [name, meta] of Object.entries(manifest.shards)) {
    if (!Number.isInteger(meta.bytes) || meta.bytes <= 0 || meta.bytes > MAX_SHARD_BYTES || typeof meta.sha256 !== "string") {
      throw new Error(`Weight manifest has an invalid entry for shard "${name}"`);
    }
  }
  return manifest;
}

/**
 * Load and validate `manifest.json`.
 *
 * @param {object} [options]
 * @param {string} [options.baseUrl] directory URL holding manifest.json and the shards
 * @param {typeof fetch} [options.fetch] fetch implementation (defaults to the global)
 * @param {(filename: string, shardMeta: object|null) => Promise<ArrayBuffer|Uint8Array|Response|object>} [options.fetchShard]
 *   custom byte source; for the manifest it is called as `fetchShard("manifest.json", null)` and may
 *   also return the parsed object directly
 */
export async function loadManifest({ baseUrl, fetch: fetchImpl, fetchShard } = {}) {
  let manifest;
  if (fetchShard) {
    const value = await fetchShard("manifest.json", null);
    const isBytes = value instanceof ArrayBuffer || ArrayBuffer.isView(value) || typeof value?.arrayBuffer === "function";
    if (typeof value === "string") manifest = JSON.parse(value);
    else if (isBytes) manifest = JSON.parse(new TextDecoder().decode(await toBytes(value, "manifest.json")));
    else manifest = value;
  } else {
    const url = joinUrl(baseUrl, "manifest.json");
    const response = await resolveFetch(fetchImpl)(url);
    if (!response.ok) throw new Error(`Failed to fetch ${url}: HTTP ${response.status}`);
    manifest = await response.json();
  }
  return validateManifest(manifest);
}

function viewTensors(bytes, directory, shardName) {
  // Typed-array views need an aligned, exclusively owned buffer.
  const buffer = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength ? bytes.buffer : bytes.slice().buffer;
  const tensors = {};
  for (const [name, d] of Object.entries(directory)) {
    const dtype = DTYPES[d.dtype];
    if (!dtype) throw new Error(`${shardName}: tensor "${name}" has unsupported dtype "${d.dtype}"`);
    const count = d.shape.reduce((a, b) => a * b, 1);
    if (d.length !== count * dtype.size || d.offset % dtype.size !== 0 || d.offset + d.length > buffer.byteLength) {
      throw new Error(`${shardName}: tensor "${name}" has an inconsistent directory entry`);
    }
    tensors[name] = { offset: d.offset, length: d.length, shape: d.shape, dtype: d.dtype, data: new dtype.ctor(buffer, d.offset, count) };
  }
  return { buffer, tensors };
}

/**
 * Download (or read) the weight shards.
 *
 * @param {object} [options]
 * @param {string} [options.baseUrl] directory URL holding manifest.json and the shards
 * @param {object} [options.manifest] already loaded manifest (otherwise `loadManifest` is called)
 * @param {typeof fetch} [options.fetch] fetch implementation
 * @param {(filename: string, shardMeta: {bytes: number, sha256: string}) => Promise<ArrayBuffer|Uint8Array|Response>} [options.fetchShard]
 * @param {(p: {loaded: number, total: number, shard: string}) => void} [options.onProgress]
 *   byte progress over all requested shards
 * @param {number[]} [options.members=[0]] ensemble members to load: `[0]` (8.8 MB, the upstream
 *   default model) up to `[0, 1, 2, 3]` (35.3 MB, enables ensemble uncertainty)
 * @param {boolean} [options.verifyHash=true] check every shard against its SHA-256 in the manifest
 * @returns {Promise<object>} weights: `{ manifest, members: Map<index, member>, memberIndices, d3, d3Params,
 *   implementedSpecies, cutoff, coulombRc }`
 */
export async function loadWeights({ baseUrl, manifest, fetch: fetchImpl, fetchShard, onProgress, members = [0], verifyHash = true } = {}) {
  if (new Uint8Array(new Uint32Array([1]).buffer)[0] !== 1) throw new Error("aimnet2-webgpu requires a little-endian platform");
  manifest = manifest ? validateManifest(manifest) : await loadManifest({ baseUrl, fetch: fetchImpl, fetchShard });

  if (!Array.isArray(members) || members.length === 0) throw new Error("loadWeights: `members` must be a non-empty array of member indices");
  const memberIndices = [...new Set(members)].sort((a, b) => a - b);
  const memberMetas = memberIndices.map((index) => {
    const meta = manifest.members.find((m) => m.index === index);
    if (!meta) throw new Error(`loadWeights: ensemble member ${index} does not exist (available: ${manifest.members.map((m) => m.index).join(", ")})`);
    return meta;
  });

  const shardNames = [...memberMetas.map((m) => m.shard), manifest.d3_table.shard];
  const total = shardNames.reduce((sum, name) => sum + manifest.shards[name].bytes, 0);
  let finished = 0;
  const report = (shard, partial) => {
    if (onProgress) onProgress({ loaded: Math.min(total, finished + partial), total, shard });
  };

  const fetchOne = async (name) => {
    const meta = manifest.shards[name];
    if (!meta) throw new Error(`Weight manifest has no shard entry for "${name}"`);
    report(name, 0);
    const source = fetchShard ? await fetchShard(name, meta) : await resolveFetch(fetchImpl)(joinUrl(baseUrl, name));
    const bytes = await toBytes(source, name, (n) => report(name, n));
    if (bytes.byteLength !== meta.bytes) throw new Error(`Shard ${name} is ${bytes.byteLength} bytes, manifest says ${meta.bytes}`);
    if (verifyHash) {
      const hex = await sha256Hex(bytes);
      if (hex !== meta.sha256) throw new Error(`Shard ${name} failed SHA-256 verification (got ${hex}, expected ${meta.sha256})`);
    }
    finished += meta.bytes;
    report(name, 0);
    return bytes;
  };

  // Sequential on purpose: deterministic progress and no 35 MB burst of parallel buffers.
  const loaded = new Map();
  for (const meta of memberMetas) {
    const { buffer, tensors } = viewTensors(await fetchOne(meta.shard), meta.tensors, meta.shard);
    loaded.set(meta.index, { index: meta.index, name: meta.name, shard: meta.shard, buffer, tensors });
  }
  const d3Meta = manifest.d3_table;
  const d3Raw = viewTensors(await fetchOne(d3Meta.shard), d3Meta.tensors, d3Meta.shard).tensors;
  const d3 = makeD3Table({ species: d3Meta.species, c6ab: d3Raw.c6ab.data, rcov: d3Raw.rcov.data, r4r2: d3Raw.r4r2.data });

  return {
    manifest,
    members: loaded,
    memberIndices,
    d3,
    d3Params: { ...manifest.d3_params },
    implementedSpecies: [...manifest.implemented_species],
    cutoff: manifest.cutoff,
    coulombRc: manifest.coulomb_sr_rc,
  };
}
