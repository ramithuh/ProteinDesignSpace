// Weight loading: manifest, shards, SHA-256, optional Cache Storage, tensor binding.
//
// A shard body is read exactly once with arrayBuffer(). The response is never teed; what goes
// into the cache is a new Response built from the bytes that passed the hash check.

import { sha256Hex } from '../util/hex.js';
import { tensorData } from './dequant.js';
import { BINDABLE_SOURCES, parseManifest } from './manifest.js';

function resolveUrl(base, file) {
  if (base instanceof URL) return new URL(file, base).href;
  const text = String(base);
  const dir = text.endsWith('/') ? text : `${text}/`;
  // Absolute URLs go through URL so the result is normalized; relative ones stay relative.
  return /^[a-z][a-z0-9+.-]*:/i.test(dir) ? new URL(file, dir).href : dir + file;
}

async function fetchOk(fetchImpl, url, signal) {
  const res = await fetchImpl(url, signal ? { signal } : undefined);
  if (!res.ok) throw new Error(`fetch ${url}: HTTP ${res.status}`);
  return res;
}

/** Runs `worker` over `items` with at most `limit` in flight. Rejects on the first failure. */
async function runBounded(items, limit, worker) {
  let next = 0;
  let failed = false;
  const lane = async () => {
    while (!failed && next < items.length) {
      const index = next++;
      try {
        await worker(items[index], index);
      } catch (err) {
        failed = true;
        throw err;
      }
    }
  };
  await Promise.all(Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, lane));
}

/**
 * Bound view of a weight set. `get(name)` hands out a tensor and counts the binding, so a model
 * can prove that it consumed every tensor exactly once (see `bindingReport`).
 *
 * A tensor is { name, dtype, shape, rows, cols, colsPadded, data, scale }:
 *   dtype 'int8'     data is an Int8Array with row stride colsPadded, scale a Float32Array [rows]
 *   dtype 'float32'  data is a Float32Array, scale is null (float16 storage is decoded to this)
 */
export class WeightStore {
  constructor(parsed, shardBuffers, baseUrl) {
    this.manifest = parsed.manifest;
    this.config = parsed.manifest.config;
    this.model = parsed.manifest.model;
    this.precision = parsed.manifest.precision;
    this.baseUrl = baseUrl;
    this._byName = parsed.byName;
    this._shards = shardBuffers;
    this._tensors = new Map();
    this._bindCounts = new Map();
    for (const t of parsed.manifest.tensors) {
      if (BINDABLE_SOURCES.has(t.source)) this._bindCounts.set(t.name, 0);
    }
  }

  has(name) {
    return this._bindCounts.has(name);
  }

  /** Names of every tensor a model is expected to bind (checkpoint and derived). */
  names() {
    return [...this._bindCounts.keys()];
  }

  _build(name) {
    let tensor = this._tensors.get(name);
    if (tensor) return tensor;
    const entry = this._byName.get(name);
    if (!entry || !BINDABLE_SOURCES.has(entry.source)) throw new Error(`weights: no tensor named '${name}'`);
    const shape = [...entry.shape];
    const cols = shape.length ? shape[shape.length - 1] : 1;
    const elements = shape.reduce((a, b) => a * b, 1);
    let scale = null;
    if (entry.dtype === 'int8') {
      const s = this._byName.get(entry.quant.scale);
      scale = tensorData(s, this._shards[s.shard]);
    }
    tensor = {
      name,
      dtype: entry.dtype === 'int8' ? 'int8' : 'float32',
      storedDtype: entry.dtype,
      source: entry.source,
      shape,
      rows: cols ? elements / cols : 0,
      cols,
      colsPadded: entry.cols_padded ?? cols,
      data: tensorData(entry, this._shards[entry.shard]),
      scale,
    };
    this._tensors.set(name, tensor);
    return tensor;
  }

  /** Binds a tensor: returns it and records one consumption. */
  get(name) {
    const tensor = this._build(name);
    this._bindCounts.set(name, this._bindCounts.get(name) + 1);
    return tensor;
  }

  /** Returns a tensor without recording a consumption (inspection and tests). */
  peek(name) {
    return this._build(name);
  }

  /** Forgets all recorded bindings. */
  resetBindings() {
    for (const name of this._bindCounts.keys()) this._bindCounts.set(name, 0);
  }

  /** { total, bound, orphans, doubleBinds }: orphans were never bound, doubleBinds more than once. */
  bindingReport() {
    const orphans = [];
    const doubleBinds = [];
    for (const [name, n] of this._bindCounts) {
      if (n === 0) orphans.push(name);
      else if (n > 1) doubleBinds.push(name);
    }
    const total = this._bindCounts.size;
    return { total, bound: total - orphans.length, orphans, doubleBinds };
  }

  /** Throws unless every tensor was bound exactly once. */
  assertFullyBound() {
    const { total, orphans, doubleBinds } = this.bindingReport();
    if (orphans.length || doubleBinds.length) {
      throw new Error(`weights (${this.model}): ${orphans.length} of ${total} tensors unbound ` +
        `[${orphans.slice(0, 5).join(', ')}], ${doubleBinds.length} bound twice [${doubleBinds.slice(0, 5).join(', ')}]`);
    }
  }
}

async function loadShard(url, shard, { fetchImpl, cache, verifyCached, signal }) {
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      if (buf.byteLength === shard.bytes && (!verifyCached || (await sha256Hex(buf)) === shard.sha256)) {
        return { buf, fromCache: true };
      }
      await cache.delete?.(url); // stale or corrupt entry: fall through to the network
    }
  }
  const res = await fetchOk(fetchImpl, url, signal);
  const buf = await res.arrayBuffer(); // the body is consumed exactly once
  if (buf.byteLength !== shard.bytes) {
    throw new Error(`size mismatch: ${shard.file} is ${buf.byteLength} bytes, manifest says ${shard.bytes}`);
  }
  if ((await sha256Hex(buf)) !== shard.sha256) throw new Error(`SHA-256 mismatch: ${shard.file}`);
  if (cache) await cache.put(url, new Response(buf)); // a NEW Response from the verified bytes
  return { buf, fromCache: false };
}

/**
 * Loads a weight set from `baseUrl` (a directory holding manifest.json and its shards).
 *
 * options:
 *   fetchImpl     fetch-compatible function; defaults to globalThis.fetch
 *   cache         optional Cache (Cache Storage API); only verified bytes are stored
 *   verifyCached  re-hash shards read from the cache (default true)
 *   concurrency   shards in flight at once (default 3)
 *   onProgress    called with { file, bytes, loadedBytes, totalBytes, loadedShards, totalShards, fromCache }
 *   signal        AbortSignal handed to fetchImpl
 */
export async function loadWeights(baseUrl, options = {}) {
  const {
    fetchImpl = globalThis.fetch,
    cache = null,
    verifyCached = true,
    concurrency = 3,
    onProgress = null,
    signal,
  } = options;
  if (typeof fetchImpl !== 'function') throw new Error('loadWeights: no fetch implementation available');

  const manifestUrl = resolveUrl(baseUrl, 'manifest.json');
  const res = await fetchOk(fetchImpl, manifestUrl, signal);
  const parsed = parseManifest(JSON.parse(new TextDecoder().decode(await res.arrayBuffer())));
  const { shards } = parsed.manifest;

  const buffers = new Array(shards.length);
  const totalBytes = shards.reduce((n, s) => n + s.bytes, 0);
  let loadedBytes = 0;
  let loadedShards = 0;
  await runBounded(shards, concurrency, async (shard, index) => {
    const url = resolveUrl(baseUrl, shard.file);
    const { buf, fromCache } = await loadShard(url, shard, { fetchImpl, cache, verifyCached, signal });
    buffers[index] = buf;
    loadedBytes += shard.bytes;
    loadedShards += 1;
    onProgress?.({
      file: shard.file, bytes: shard.bytes, loadedBytes, totalBytes, loadedShards, totalShards: shards.length, fromCache,
    });
  });
  return new WeightStore(parsed, buffers, baseUrl);
}
