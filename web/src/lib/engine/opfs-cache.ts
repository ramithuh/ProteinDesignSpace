// OPFS + CacheStorage weight caching utilities with streaming progress.
// Runs in both Dedicated Web Workers (where OPFS is fastest) and main thread. In workers,
// downloads stream straight to OPFS through `createSyncAccessHandle`; concurrent loads of
// the same artifact share one download (`INFLIGHT_LOADS`).

import { ARTIFACT_DB_NAME, clearArtifactDatabase } from './artifact-store';
import {
  aggregatePluginCachePolicies,
  isManagedCacheStorageName,
} from '$lib/kernel/cache-manager';
import type { PluginRegistry } from '$lib/kernel/plugin-registry';

let activeCachePluginRegistry: PluginRegistry | null = null;

/** Bind a Layer 1 PluginRegistry so static `plugin.cachePolicy` namespaces join cache stats & clearing. */
export function setCachePluginRegistry(registry: PluginRegistry | null): void {
  activeCachePluginRegistry = registry;
}

function resolveEffectiveCacheNamespaces() {
  return aggregatePluginCachePolicies(activeCachePluginRegistry, {
    cacheStorageNames: VENDOR_CACHE_NAMES,
    cacheStoragePrefixes: VENDOR_CACHE_PREFIXES,
    opfsDirs: OPFS_WEIGHT_DIRS,
  });
}

const CACHE_NAME = 'denovo-run-weights-v1';
const CACHE_PUT_TIMEOUT_MS = 5000;

const VENDOR_CACHE_NAMES = new Set([
  'ligandmpnn-v1',
  'esmc-v1',
  'lasermpnn-v1',
  'thermompnn-v1',
  'protpardelle-v1',
  'rfdiffusion-v1',
  'rfd3-v1',
  'boltzgen-v1',
  'evodiff-v1',
  'la-proteina-v1',
  'proteina-v1',
  'genie2-v1',
  'frameflow-v1',
  'foldflow2-v1',
  'sid-protein-v1',
  'dyna1-v1',
  'gvp-transformer-v1',
  'gnina-v1',
]);

const VENDOR_CACHE_PREFIXES = [
  'denovo-run',
  'localfold-',
  'rfd4p-',
  'genie3-weights-',
];

const OPFS_WEIGHT_DIRS = [
  'denovo-weights',
  'esmc-v1',
  'thermompnn-v1',
  'protpardelle-v1',
  'rfdiffusion-v1',
  'rfd3-v1',
  'boltzgen-v1',
  'evodiff-v1',
  'la-proteina-v1',
  'proteina-v1',
  'genie2-v1',
  'frameflow-v1',
  'foldflow2-v1',
  'sid-protein-v1',
  'dyna1-v1',
  'gvp-transformer-v1',
  'gnina-v1',
];

function fnv1a(str: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

export interface FetchProgress {
  loaded: number;
  total: number;
  fromCache: boolean;
}

interface InflightLoad {
  key: string;
  promise: Promise<Uint8Array>;
  controller: AbortController;
  listeners: Set<(p: FetchProgress) => void>;
  last: FetchProgress | null;
  /** Callers still waiting; the shared download is aborted only once every one of them has aborted. */
  waiting: number;
}

/**
 * In-flight load dedup (Transformers.js `utils/hub.js` `INFLIGHT_LOADS`): concurrent
 * `fetchCachedBytes` calls for the same key + URL share one OPFS read / network download.
 */
const INFLIGHT_LOADS = new Map<string, InflightLoad>();

/**
 * Fetch a binary artifact with streaming progress, persisting it in OPFS
 * (falling back gracefully to Cache API / direct network in private mode).
 * Concurrent calls for the same key + URL coalesce into one load and resolve to the same
 * bytes, so callers must treat the result as read-only.
 */
export async function fetchCachedBytes(
  cacheKey: string,
  url: string,
  onProgress?: (p: FetchProgress) => void,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  signal?.throwIfAborted();
  const loadKey = `${cacheKey}\n${url}`;
  let load = INFLIGHT_LOADS.get(loadKey);
  if (!load) {
    const created = {
      key: loadKey,
      controller: new AbortController(),
      listeners: new Set<(p: FetchProgress) => void>(),
      last: null,
      waiting: 0,
    } as unknown as InflightLoad;
    const emit = (p: FetchProgress) => {
      created.last = p;
      for (const listener of created.listeners) {
        try {
          listener(p);
        } catch {
          /* one caller's progress callback must not fail the shared load */
        }
      }
    };
    created.promise = loadCachedBytes(cacheKey, url, emit, created.controller.signal).finally(() => {
      if (INFLIGHT_LOADS.get(loadKey) === created) INFLIGHT_LOADS.delete(loadKey);
    });
    INFLIGHT_LOADS.set(loadKey, created);
    load = created;
  }
  return joinInflightLoad(load, onProgress, signal);
}

function joinInflightLoad(
  load: InflightLoad,
  onProgress: ((p: FetchProgress) => void) | undefined,
  signal: AbortSignal | undefined,
): Promise<Uint8Array> {
  load.waiting++;
  if (onProgress) {
    load.listeners.add(onProgress);
    // A caller joining mid-download starts from the shared load's latest progress.
    if (load.last) {
      try {
        onProgress(load.last);
      } catch {
        /* one caller's progress callback must not fail the shared load */
      }
    }
  }
  return new Promise<Uint8Array>((resolve, reject) => {
    const leave = () => {
      signal?.removeEventListener('abort', onAbort);
      if (onProgress) load.listeners.delete(onProgress);
    };
    const onAbort = () => {
      leave();
      if (--load.waiting === 0) {
        if (INFLIGHT_LOADS.get(load.key) === load) INFLIGHT_LOADS.delete(load.key);
        load.controller.abort(signal?.reason);
      }
      reject(signal?.reason);
    };
    signal?.addEventListener('abort', onAbort, { once: true });
    load.promise.then(
      (bytes) => {
        leave();
        resolve(bytes);
      },
      (err) => {
        leave();
        reject(err);
      },
    );
  });
}

async function loadCachedBytes(
  cacheKey: string,
  url: string,
  onProgress: (p: FetchProgress) => void,
  signal: AbortSignal,
): Promise<Uint8Array> {
  // 1. Try OPFS read first
  const opfsHit = await readFromOpfs(cacheKey);
  if (opfsHit) {
    onProgress({ loaded: opfsHit.byteLength, total: opfsHit.byteLength, fromCache: true });
    return opfsHit;
  }

  // 2. Try Cache API fallback
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const buf = new Uint8Array(await hit.arrayBuffer());
        onProgress({ loaded: buf.byteLength, total: buf.byteLength, fromCache: true });
        return buf;
      }
    } catch {
      /* ignore cache errors */
    }
  }

  // 3. Stream from network
  const resp = await fetch(url, { signal });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
  const contentEncoding = resp.headers.get('content-encoding');
  const rawTotal = Number(resp.headers.get('content-length') ?? 0);
  const total = Number.isFinite(rawTotal) && rawTotal > 0 ? rawTotal : 0;
  // On cross-origin (CORS) responses, `Content-Encoding` is not a CORS-safelisted header and
  // reads as `null` even when a CDN (e.g. GitHub Pages / Fastly) gzips an already-compressed
  // `.cif.zst` binary—making the encoded `Content-Length` slightly LARGER than the decoded body.
  // Fetch already errors on true HTTP stream truncation; only enforce exact length when non-CORS.
  const canTrustContentLength = !contentEncoding && resp.type !== 'cors';

  let bytes: Uint8Array;
  let storedOpfs = false;
  if (resp.body) {
    // Dedicated workers stream chunks straight to OPFS instead of holding them all on the JS heap.
    signal.throwIfAborted();
    const sink = await openOpfsStreamSink(cacheKey, signal);
    const reader = resp.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    const abortRead = () => {
      // Begin sink teardown synchronously on abort so an immediate retry cannot race marker removal.
      void sink?.abort().catch(() => {});
      void reader.cancel(signal.reason).catch(() => {});
    };
    signal.addEventListener('abort', abortRead, { once: true });
    try {
      while (true) {
        signal.throwIfAborted();
        const { done, value } = await reader.read();
        signal.throwIfAborted();
        if (done) break;
        if (sink?.active) {
          const spilled = sink.write(value);
          if (spilled) chunks.push(...spilled);
        } else {
          chunks.push(value);
        }
        loaded += value.byteLength;
        // Keep reported total >= loaded so callers computing loaded / total stay <= 1 (e.g. gzipped bodies)
        onProgress({ loaded, total: Math.max(total, loaded), fromCache: false });
      }
      if (total > 0 && (loaded === 0 || (canTrustContentLength && loaded < total))) {
        chunks.length = 0;
        throw new Error(`Truncated download for ${url}: received ${loaded} of ${total} bytes`);
      }
    } catch (err) {
      await sink?.abort();
      throw err;
    } finally {
      signal.removeEventListener('abort', abortRead);
    }
    if (sink?.active) {
      bytes = await sink.commit(loaded);
      storedOpfs = true;
    } else {
      await sink?.abort();
      bytes = new Uint8Array(loaded);
      let off = 0;
      for (let i = 0; i < chunks.length; i++) {
        bytes.set(chunks[i], off);
        off += chunks[i].byteLength;
      }
      // Release chunk references before persisting to OPFS to avoid holding ~2x RAM during write
      chunks.length = 0;
    }
  } else {
    bytes = new Uint8Array(await resp.arrayBuffer());
    if (total > 0 && (bytes.byteLength === 0 || (canTrustContentLength && bytes.byteLength < total))) {
      throw new Error(
        `Truncated download for ${url}: received ${bytes.byteLength} of ${total} bytes`,
      );
    }
    onProgress({ loaded: bytes.byteLength, total: bytes.byteLength, fromCache: false });
  }

  // 4. Persist to OPFS (best-effort)
  if (!storedOpfs) storedOpfs = await writeToOpfs(cacheKey, bytes);
  if (!storedOpfs && typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(url, new Response(bytes as unknown as BodyInit, { status: 200 }));
    } catch {
      /* ignore quota / private-mode errors */
    }
  }

  return bytes;
}

async function withCacheLock<T>(url: string, fn: () => Promise<T>): Promise<T> {
  const locks = typeof navigator !== 'undefined' ? navigator.locks : undefined;
  if (!locks || typeof locks.request !== 'function') {
    return await fn();
  }
  const lockName = `denovo-weight-cache:${fnv1a(url)}`;
  let ran = false;
  try {
    return await locks.request(lockName, async () => {
      ran = true;
      return await fn();
    });
  } catch (err) {
    if (ran) throw err;
    return await fn();
  }
}

function getUrlPathname(url: string): string {
  try {
    return new URL(url, 'http://localhost').pathname.toLowerCase();
  } catch {
    return url.split(/[?#]/)[0].toLowerCase();
  }
}

export type SafetensorsValidationResult =
  | { ok: true; expectedBytes: number }
  | { ok: false; reason: string };

const MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024;

/**
 * Self-describing integrity check for `.safetensors` buffers (`8 + headerLen + maxDataOffset`).
 * Safe under cross-origin CDN `gzip`/`br` because it validates decoded bytes rather than HTTP `Content-Length`.
 */
export function validateSafetensorsBuffer(
  input: ArrayBuffer | Uint8Array,
): SafetensorsValidationResult {
  const byteLength = input.byteLength;
  if (byteLength < 8) {
    return { ok: false, reason: `truncated header length (${byteLength} bytes < 8)` };
  }
  const dv =
    input instanceof Uint8Array
      ? new DataView(input.buffer, input.byteOffset, input.byteLength)
      : new DataView(input);
  const rawHeaderLen = dv.getBigUint64(0, true);
  if (rawHeaderLen < 2n || rawHeaderLen > BigInt(MAX_SAFETENSORS_HEADER_BYTES)) {
    return { ok: false, reason: `invalid safetensors header length (${rawHeaderLen.toString()} bytes)` };
  }
  const headerLen = Number(rawHeaderLen);
  if (8 + headerLen > byteLength) {
    return {
      ok: false,
      reason: `truncated safetensors header (have ${byteLength} bytes, need at least ${8 + headerLen})`,
    };
  }
  const headerView =
    input instanceof Uint8Array
      ? input.subarray(8, 8 + headerLen)
      : new Uint8Array(input, 8, headerLen);
  let header: unknown;
  try {
    header = JSON.parse(new TextDecoder().decode(headerView));
  } catch (err) {
    return {
      ok: false,
      reason: `corrupt safetensors header JSON (${err instanceof Error ? err.message : String(err)})`,
    };
  }
  if (!header || typeof header !== 'object' || Array.isArray(header)) {
    return { ok: false, reason: 'safetensors header is not a JSON object' };
  }
  let maxEnd = 0;
  for (const [name, info] of Object.entries(header as Record<string, unknown>)) {
    if (name === '__metadata__') continue;
    const offsets = (info as { data_offsets?: unknown } | null)?.data_offsets;
    if (
      !Array.isArray(offsets) ||
      offsets.length !== 2 ||
      typeof offsets[0] !== 'number' ||
      typeof offsets[1] !== 'number' ||
      !Number.isSafeInteger(offsets[0]) ||
      !Number.isSafeInteger(offsets[1]) ||
      offsets[0] < 0 ||
      offsets[1] < offsets[0]
    ) {
      return { ok: false, reason: `invalid data_offsets for tensor "${name}"` };
    }
    if (offsets[1] > maxEnd) maxEnd = offsets[1];
  }
  const expectedBytes = 8 + headerLen + maxEnd;
  if (byteLength < expectedBytes) {
    return {
      ok: false,
      reason: `truncated safetensors payload (received ${byteLength} of ${expectedBytes} bytes)`,
    };
  }
  return { ok: true, expectedBytes };
}

export interface CachedFetchOptions {
  /** Optional integrity check (e.g. manifest byte size or SHA-256) run BEFORE `cache.put()` and on cache hits. */
  validate?: (url: string, buf: ArrayBuffer) => void | Promise<void>;
}

/**
 * True when `err` indicates a corrupt/truncated weight payload or manifest parse error
 * (and NOT a transient HTTP status / abort error whose URL happens to mention "manifest" or "safetensors").
 */
export function isWeightIntegrityError(err: unknown): boolean {
  if (err instanceof SyntaxError) return true;
  const msg = err instanceof Error ? err.message : String(err ?? '');
  if (/^\s*HTTP\s+\d{3}\b/i.test(msg) || /\bHTTP\s+[45]\d{2}\b/i.test(msg)) return false;
  if (/\b(?:abort(?:ed)?|cancel(?:led)?)\b/i.test(msg)) return false;
  return /integrity|sha-?256|checksum|digest|mismatch|truncated|incomplete|invalid safetensors|corrupt safetensors|invalid json manifest|unexpected token|unexpected end of json/i.test(
    msg,
  );
}

async function validateFetchedPayload(
  url: string,
  buf: ArrayBuffer,
  pathname: string,
  customValidate?: CachedFetchOptions['validate'],
): Promise<void> {
  if (pathname.endsWith('.safetensors')) {
    const check = validateSafetensorsBuffer(buf);
    if (!check.ok) {
      throw new Error(`Incomplete or invalid safetensors file for ${url}: ${check.reason}`);
    }
  } else if (pathname.endsWith('.json')) {
    try {
      JSON.parse(new TextDecoder().decode(new Uint8Array(buf)));
    } catch (err) {
      throw new Error(
        `Truncated or invalid JSON manifest for ${url}: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }
  if (customValidate) {
    await customValidate(url, buf);
  }
}

function buildDecodedResponse(buf: ArrayBuffer, source: Response): Response {
  const headers = new Headers(source.headers);
  headers.delete('content-encoding');
  headers.delete('content-length');
  return new Response(buf, {
    status: source.status,
    statusText: source.statusText,
    headers,
  });
}

async function cachePutSafe(cache: Cache, url: string, resp: Response): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const putPromise = cache.put(url, resp).catch(() => {});
    await Promise.race([
      putPromise,
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, CACHE_PUT_TIMEOUT_MS);
      }),
    ]);
  } catch {
    /* ignore quota / private-mode errors */
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

/** Evict one or more URLs from the Cache API weight cache (e.g. after integrity mismatch). */
export async function evictCachedUrls(urls: Iterable<string>): Promise<void> {
  if (typeof caches === 'undefined') return;
  try {
    const cache = await caches.open(CACHE_NAME);
    const unique = new Set(urls);
    await Promise.all(
      [...unique].map((u) =>
        withCacheLock(u, async () => {
          await cache.delete(u).catch(() => false);
        }),
      ),
    );
  } catch {
    /* ignore cache errors */
  }
}

/**
 * Drop-in `fetch` wrapper backed by Cache API (for libraries like proteinmpnn-web
 * that fetch small ONNX files & JSON manifests directly).
 *
 * Self-describing `.safetensors` shards, `.json` manifests, and callers supplying `opts.validate`
 * are verified BEFORE `cache.put()` (and on cache hits, auto-evicting corrupt entries) without
 * relying on cross-origin HTTP `Content-Length` headers.
 */
export function makeCachedFetch(
  onFile?: (url: string, fromCache: boolean) => void,
  opts?: CachedFetchOptions,
): typeof globalThis.fetch {
  return async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const pathname = getUrlPathname(url);
    const needsValidation =
      pathname.endsWith('.safetensors') || pathname.endsWith('.json') || Boolean(opts?.validate);

    let cache: Cache | undefined;
    let hit: Response | undefined;
    let evictedCorruptHit = false;

    if (typeof caches !== 'undefined') {
      try {
        cache = await caches.open(CACHE_NAME);
        hit = await withCacheLock(url, async () => {
          const matched = await cache!.match(url);
          if (!matched || !needsValidation) return matched;
          try {
            const hitBuf = await matched.arrayBuffer();
            await validateFetchedPayload(url, hitBuf, pathname, opts?.validate);
            return buildDecodedResponse(hitBuf, matched);
          } catch {
            // Self-heal poisoned cache entries automatically on read.
            await cache!.delete(url).catch(() => false);
            evictedCorruptHit = true;
            return undefined;
          }
        });
      } catch {
        /* storage unavailable; fetch normally */
      }
    }
    if (hit) {
      onFile?.(url, true);
      return hit; // Cache.match already returns an independently consumable response.
    }

    const fetchInit =
      evictedCorruptHit && (!init || !init.cache) ? { ...init, cache: 'reload' as RequestCache } : init;
    const resp = await fetch(input, fetchInit);
    if (!resp.ok) {
      onFile?.(url, false);
      return resp;
    }

    if (needsValidation) {
      const buf = await resp.arrayBuffer();
      await validateFetchedPayload(url, buf, pathname, opts?.validate);
      if (cache) {
        await withCacheLock(url, async () => {
          await cachePutSafe(cache!, url, buildDecodedResponse(buf, resp));
        });
      }
      onFile?.(url, false);
      return buildDecodedResponse(buf, resp);
    }

    if (cache) {
      const toCache = resp.clone();
      await withCacheLock(url, async () => {
        await cachePutSafe(cache!, url, toCache);
      });
    }
    onFile?.(url, false);
    return resp;
  };
}

function sanitizeKey(key: string): string {
  let safe = key.replace(/[^a-zA-Z0-9._-]/g, '_');
  if (!safe || safe === '.' || safe === '..') {
    safe = `k_${fnv1a(key)}`;
  }
  if (safe.length > 200) {
    safe = `${safe.slice(0, 191)}_${fnv1a(key)}`;
  }
  return safe;
}

async function getWeightsDir(create: boolean): Promise<FileSystemDirectoryHandle | null> {
  if (typeof navigator === 'undefined' || !navigator.storage?.getDirectory) return null;
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle('denovo-weights', { create });
  } catch {
    return null;
  }
}

/**
 * Marker file present while an entry is being streamed (`<name>.incomplete`). A crash or closed tab
 * mid-download leaves it behind, so the partial file reads as a miss; entries written before the
 * marker existed have none and stay valid.
 */
const INCOMPLETE_SUFFIX = '.incomplete';

/** Worker-only `FileSystemSyncAccessHandle` surface used for streaming writes. */
interface SyncAccessHandleLike {
  read(buffer: Uint8Array, opts?: { at: number }): number;
  write(buffer: Uint8Array, opts?: { at: number }): number;
  truncate(size: number): void;
  getSize(): number;
  flush(): void;
  close(): void;
}

interface OpfsStreamSink {
  /** False once the sink has failed over to memory (or been committed / aborted). */
  readonly active: boolean;
  /** Append a chunk; on a failed write, returns the bytes to keep buffering in memory instead. */
  write(chunk: Uint8Array): Uint8Array[] | null;
  /** Truncate, flush, verify the size, read the entry back, close, and clear the incomplete marker. */
  commit(nbytes: number): Promise<Uint8Array>;
  /** Close and delete the partial entry (and wait for a failed write's cleanup). */
  abort(): Promise<void>;
}

/** Per-entry OPFS sink teardown serialization so an aborted sink cannot delete a retry's `.incomplete` marker. */
const OPFS_SINK_TEARDOWNS = new Map<string, Promise<void>>();

function trackOpfsTeardown(safeName: string, fn: () => Promise<void>): Promise<void> {
  const prev = OPFS_SINK_TEARDOWNS.get(safeName) ?? Promise.resolve();
  const next = prev
    .catch(() => {})
    .then(fn)
    .finally(() => {
      if (OPFS_SINK_TEARDOWNS.get(safeName) === next) {
        OPFS_SINK_TEARDOWNS.delete(safeName);
      }
    });
  OPFS_SINK_TEARDOWNS.set(safeName, next);
  return next;
}

async function awaitOpfsTeardown(safeName: string): Promise<void> {
  while (OPFS_SINK_TEARDOWNS.has(safeName)) {
    await OPFS_SINK_TEARDOWNS.get(safeName)?.catch(() => {});
  }
}

/**
 * Open a streaming OPFS writer for `key` via `createSyncAccessHandle` (TVM `opfs_store.ts` pattern).
 * Returns null where sync access handles do not exist (main thread) or cannot be taken
 * (`NoModificationAllowedError` while another context holds the file), leaving the caller on the
 * buffered `createWritable()` / Cache API path.
 */
async function openOpfsStreamSink(key: string, signal?: AbortSignal): Promise<OpfsStreamSink | null> {
  const safeName = sanitizeKey(key);
  const markerName = `${safeName}${INCOMPLETE_SUFFIX}`;
  if (OPFS_SINK_TEARDOWNS.has(safeName)) await awaitOpfsTeardown(safeName);
  if (signal?.aborted) return null;
  const dir = await getWeightsDir(true);
  if (!dir || signal?.aborted) return null;
  if (OPFS_SINK_TEARDOWNS.has(safeName)) await awaitOpfsTeardown(safeName);
  if (signal?.aborted) return null;

  let handle: SyncAccessHandleLike | null = null;
  const setupTeardown: { resolve: (() => void) | null } = { resolve: null };
  let setupDone = false;
  const onSetupAbort = () => {
    if (setupDone || setupTeardown.resolve) return;
    let resolveDeferred!: () => void;
    const deferred = new Promise<void>((r) => {
      resolveDeferred = r;
    });
    setupTeardown.resolve = resolveDeferred;
    trackOpfsTeardown(safeName, () => deferred);
  };
  signal?.addEventListener('abort', onSetupAbort, { once: true });

  const discard = async () => {
    if (handle) {
      try {
        handle.close();
      } catch {
        /* already closed */
      }
    }
    await dir.removeEntry(safeName).catch(() => {});
    await dir.removeEntry(markerName).catch(() => {});
  };
  const rollbackSetup = () =>
    setupTeardown.resolve ? discard() : trackOpfsTeardown(safeName, discard);

  try {
    const fh = (await dir.getFileHandle(safeName, { create: true })) as unknown as {
      createSyncAccessHandle?: () => Promise<SyncAccessHandleLike>;
    };
    if (typeof fh.createSyncAccessHandle !== 'function') return null;
    // Exclusive per file: fails with NoModificationAllowedError while another context streams it,
    // in which case that context's marker must be left alone.
    handle = await fh.createSyncAccessHandle();
    if (signal?.aborted) {
      await rollbackSetup();
      return null;
    }
    // Mark the entry incomplete before its old bytes are truncated away.
    await dir.getFileHandle(markerName, { create: true });
    if (signal?.aborted) {
      await rollbackSetup();
      return null;
    }
    handle.truncate(0);
  } catch {
    if (handle) {
      await rollbackSetup();
    }
    return null;
  } finally {
    setupDone = true;
    signal?.removeEventListener('abort', onSetupAbort);
    setupTeardown.resolve?.();
  }

  const openedHandle = handle;
  let active = true;
  let offset = 0;
  let discarding: Promise<void> = Promise.resolve();

  return {
    get active() {
      return active;
    },
    write(chunk) {
      try {
        const written = openedHandle.write(chunk, { at: offset });
        if (written !== chunk.byteLength) {
          throw new Error(`Short OPFS write: ${written}/${chunk.byteLength} bytes`);
        }
        offset += written;
        return null;
      } catch {
        // Quota or I/O failure mid-stream: move what reached disk back into memory and keep downloading.
        active = false;
        const prefix = new Uint8Array(offset);
        let read = -1;
        try {
          read = openedHandle.read(prefix, { at: 0 });
        } catch {
          /* reported below */
        }
        discarding = trackOpfsTeardown(safeName, discard);
        if (read !== offset) {
          throw new Error(`OPFS read-back failed after a write error: ${read}/${offset} bytes`);
        }
        return [prefix, chunk];
      }
    },
    async commit(nbytes) {
      active = false;
      try {
        openedHandle.truncate(nbytes);
        openedHandle.flush();
        const size = openedHandle.getSize();
        if (size !== nbytes) throw new Error(`OPFS size mismatch: ${size}/${nbytes} bytes`);
        const out = new Uint8Array(nbytes);
        const read = openedHandle.read(out, { at: 0 });
        if (read !== nbytes) throw new Error(`Short OPFS read: ${read}/${nbytes} bytes`);
        openedHandle.close();
        // Complete from here on: drop the marker so later reads treat the entry as a hit.
        await trackOpfsTeardown(safeName, () => dir.removeEntry(markerName).catch(() => {}));
        return out;
      } catch (err) {
        await trackOpfsTeardown(safeName, discard);
        throw err;
      }
    },
    async abort() {
      if (active) {
        active = false;
        discarding = trackOpfsTeardown(safeName, discard);
      }
      // Also settles a discard started by a failed write, before the caller rewrites the entry.
      await discarding;
    },
  };
}

async function readFromOpfs(key: string): Promise<Uint8Array | null> {
  const safeName = sanitizeKey(key);
  if (OPFS_SINK_TEARDOWNS.has(safeName)) await awaitOpfsTeardown(safeName);
  const dir = await getWeightsDir(false);
  if (!dir) return null;
  try {
    const incomplete = await dir.getFileHandle(`${safeName}${INCOMPLETE_SUFFIX}`).then(
      () => true,
      () => false,
    );
    if (incomplete) return null;
    const fh = await dir.getFileHandle(safeName);
    const file = await fh.getFile();
    if (file.size === 0) return null;
    return new Uint8Array(await file.arrayBuffer());
  } catch {
    return null;
  }
}

/** A complete rewrite supersedes a marker left behind by an interrupted stream. */
async function clearIncompleteMarker(dir: FileSystemDirectoryHandle, safeName: string): Promise<void> {
  await dir.removeEntry(`${safeName}${INCOMPLETE_SUFFIX}`).catch(() => {});
}

async function writeToOpfs(key: string, bytes: Uint8Array): Promise<boolean> {
  const safeName = sanitizeKey(key);
  if (OPFS_SINK_TEARDOWNS.has(safeName)) await awaitOpfsTeardown(safeName);
  const dir = await getWeightsDir(true);
  if (!dir) return false;
  let writable: FileSystemWritableFileStream | null = null;
  try {
    const fh = await dir.getFileHandle(safeName, { create: true });
    // Prefer createWritable when available (works on main thread & modern workers)
    if (typeof fh.createWritable === 'function') {
      writable = await fh.createWritable();
      await writable.write(bytes as unknown as BufferSource);
      await writable.close();
      writable = null;
      await clearIncompleteMarker(dir, safeName);
      return true;
    }
    // Worker-only sync access handle fallback
    const syncHandle = await (
      fh as unknown as {
        createSyncAccessHandle?: () => Promise<{
          truncate(size: number): void;
          write(buf: BufferSource, opts?: { at: number }): number;
          flush(): void;
          close(): void;
        }>;
      }
    ).createSyncAccessHandle?.();
    if (syncHandle) {
      try {
        syncHandle.truncate(0);
        const written = syncHandle.write(bytes as unknown as BufferSource, { at: 0 });
        if (written !== bytes.byteLength) {
          throw new Error(`Short OPFS write: ${written}/${bytes.byteLength} bytes`);
        }
        syncHandle.flush();
      } finally {
        syncHandle.close();
      }
      await clearIncompleteMarker(dir, safeName);
      return true;
    }
    return false;
  } catch {
    if (writable) {
      await writable.abort().catch(() => {});
    }
    await dir.removeEntry(safeName).catch(() => {});
    return false;
  }
}

/** Return storage estimate + cached entry summary for the UI status bar. */
export async function getCacheStats(): Promise<{
  usedBytes: number;
  quotaBytes: number;
  opfsFiles: Array<{ name: string; bytes: number }>;
}> {
  let usedBytes = 0;
  let quotaBytes = 0;
  if (typeof navigator !== 'undefined' && navigator.storage?.estimate) {
    try {
      const est = await navigator.storage.estimate();
      usedBytes = est.usage ?? 0;
      quotaBytes = est.quota ?? 0;
    } catch {
      /* ignore */
    }
  }
  const namespaces = resolveEffectiveCacheNamespaces();
  const opfsFiles: Array<{ name: string; bytes: number }> = [];
  if (typeof navigator !== 'undefined' && navigator.storage?.getDirectory) {
    try {
      const root = await navigator.storage.getDirectory();
      for (const dirName of namespaces.opfsDirs) {
        const dir = await root.getDirectoryHandle(dirName, { create: false }).catch(() => null);
        if (!dir) continue;
        try {
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          for await (const [name, handle] of (dir as any).entries()) {
            if (handle.kind === 'file' && !name.endsWith(INCOMPLETE_SUFFIX)) {
              const f = await handle.getFile();
              opfsFiles.push({
                name: dirName === 'denovo-weights' ? name : `${dirName}/${name}`,
                bytes: f.size,
              });
            }
          }
        } catch {
          /* ignore */
        }
      }
    } catch {
      /* ignore */
    }
  }
  return { usedBytes, quotaBytes, opfsFiles };
}

const openCheckpointDbs = new Set<IDBDatabase>();

function closeAllOpenCheckpointDbs(): void {
  for (const db of openCheckpointDbs) {
    try {
      db.close();
    } catch {
      /* ignore */
    }
  }
  openCheckpointDbs.clear();
}

async function deleteIndexedDbSafe(dbName: string): Promise<void> {
  if (dbName === CHECKPOINT_DB_NAME) {
    closeAllOpenCheckpointDbs();
  }
  if (typeof indexedDB === 'undefined' || typeof indexedDB.deleteDatabase !== 'function') {
    return;
  }
  await new Promise<void>((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(finish, 2000);
    try {
      const req = indexedDB.deleteDatabase(dbName);
      if (!req || typeof req !== 'object') {
        finish();
        return;
      }
      req.onsuccess = finish;
      req.onerror = finish;
    } catch {
      finish();
    }
  });
}

/** Clear all denovo.run OPFS, CacheStorage, and IndexedDB weight/artifact caches across all vendor models.
 *  Note: persistent weight caches are managed independently of ExecutionScheduler's in-memory result-cache byte budget. */
export async function clearAllModelCaches(options?: { preserveCheckpoints?: boolean }): Promise<void> {
  const namespaces = resolveEffectiveCacheNamespaces();
  if (typeof navigator !== 'undefined' && navigator.storage?.getDirectory) {
    try {
      const root = await navigator.storage.getDirectory();
      await Promise.all(
        namespaces.opfsDirs.map((dirName) =>
          root.removeEntry(dirName, { recursive: true }).catch(() => {}),
        ),
      );
    } catch {
      /* ignore */
    }
  }
  if (typeof caches !== 'undefined') {
    try {
      const keys = await caches.keys();
      await Promise.all(
        keys
          .filter((k) => isManagedCacheStorageName(k, namespaces))
          .map((k) => caches.delete(k)),
      );
    } catch {
      /* ignore */
    }
  }
  for (const { store } of namespaces.customStores) {
    if (store.clear) {
      await store.clear().catch(() => {});
    }
  }

  const preserveCheckpoints = Boolean(options?.preserveCheckpoints);
  const idbPromises: Promise<void>[] = [];
  const handledDbNames = new Set<string>();
  if (!preserveCheckpoints) {
    idbPromises.push(clearArtifactDatabase(ARTIFACT_DB_NAME));
    handledDbNames.add(ARTIFACT_DB_NAME);
    idbPromises.push(deleteIndexedDbSafe(CHECKPOINT_DB_NAME));
    handledDbNames.add(CHECKPOINT_DB_NAME);
  }
  if (typeof indexedDB !== 'undefined' && typeof indexedDB.databases === 'function') {
    try {
      const dbs = await indexedDB.databases();
      for (const dbInfo of dbs ?? []) {
        const name = dbInfo?.name;
        if (
          name &&
          name.startsWith('denovo-run') &&
          !handledDbNames.has(name) &&
          !(preserveCheckpoints && (name === CHECKPOINT_DB_NAME || name === ARTIFACT_DB_NAME))
        ) {
          handledDbNames.add(name);
          idbPromises.push(deleteIndexedDbSafe(name));
        }
      }
    } catch {
      /* ignore */
    }
  }
  await Promise.all(idbPromises);
}

/** Storage adapter interface for durable workflow run checkpoints (independent of model weight caches). */
export interface CheckpointStorageAdapter {
  save(key: string, serialized: string): Promise<void> | void;
  load(key: string): Promise<string | null> | string | null;
  delete?(key: string): Promise<void> | void;
  listKeys?(): Promise<string[]> | string[];
}

/** In-memory checkpoint storage adapter for tests and headless sessions. */
export function createMemoryCheckpointStore(
  initial?: Record<string, string>,
): CheckpointStorageAdapter {
  const store = new Map<string, string>(Object.entries(initial ?? {}));
  return {
    save(key: string, serialized: string): void {
      store.set(key, serialized);
    },
    load(key: string): string | null {
      return store.get(key) ?? null;
    },
    delete(key: string): void {
      store.delete(key);
    },
    listKeys(): string[] {
      return [...store.keys()];
    },
  };
}

const CHECKPOINT_DB_NAME = 'denovo-run-checkpoints-v1';
const CHECKPOINT_STORE_NAME = 'checkpoints';

/** Browser IndexedDB-backed checkpoint storage adapter (falls back to in-memory map if IndexedDB is unavailable). */
export function createIndexedDbCheckpointStore(): CheckpointStorageAdapter {
  if (typeof indexedDB === 'undefined') {
    return createMemoryCheckpointStore();
  }

  const closeDb = (db: IDBDatabase) => {
    openCheckpointDbs.delete(db);
    try {
      db.close();
    } catch {
      /* ignore */
    }
  };

  const openDb = (): Promise<IDBDatabase> =>
    new Promise((resolve, reject) => {
      const req = indexedDB.open(CHECKPOINT_DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(CHECKPOINT_STORE_NAME)) {
          db.createObjectStore(CHECKPOINT_STORE_NAME);
        }
      };
      req.onsuccess = () => {
        const db = req.result;
        openCheckpointDbs.add(db);
        db.onversionchange = () => {
          openCheckpointDbs.delete(db);
          try {
            db.close();
          } catch {
            /* ignore */
          }
        };
        db.onclose = () => {
          openCheckpointDbs.delete(db);
        };
        resolve(db);
      };
      req.onerror = () => reject(req.error ?? new Error('Failed to open checkpoint IndexedDB'));
    });

  return {
    async save(key: string, serialized: string): Promise<void> {
      const db = await openDb();
      try {
        await new Promise<void>((resolve, reject) => {
          const tx = db.transaction(CHECKPOINT_STORE_NAME, 'readwrite');
          tx.objectStore(CHECKPOINT_STORE_NAME).put(serialized, key);
          tx.oncomplete = () => resolve();
          tx.onerror = () => reject(tx.error ?? new Error('Failed to save checkpoint'));
        });
      } finally {
        closeDb(db);
      }
    },
    async load(key: string): Promise<string | null> {
      const db = await openDb();
      try {
        return await new Promise<string | null>((resolve, reject) => {
          const tx = db.transaction(CHECKPOINT_STORE_NAME, 'readonly');
          const req = tx.objectStore(CHECKPOINT_STORE_NAME).get(key);
          req.onsuccess = () => resolve(typeof req.result === 'string' ? req.result : null);
          req.onerror = () => reject(req.error ?? new Error('Failed to load checkpoint'));
        });
      } finally {
        closeDb(db);
      }
    },
    async delete(key: string): Promise<void> {
      const db = await openDb();
      try {
        await new Promise<void>((resolve, reject) => {
          const tx = db.transaction(CHECKPOINT_STORE_NAME, 'readwrite');
          tx.objectStore(CHECKPOINT_STORE_NAME).delete(key);
          tx.oncomplete = () => resolve();
          tx.onerror = () => reject(tx.error ?? new Error('Failed to delete checkpoint'));
        });
      } finally {
        closeDb(db);
      }
    },
    async listKeys(): Promise<string[]> {
      const db = await openDb();
      try {
        return await new Promise<string[]>((resolve, reject) => {
          const tx = db.transaction(CHECKPOINT_STORE_NAME, 'readonly');
          const req = tx.objectStore(CHECKPOINT_STORE_NAME).getAllKeys();
          req.onsuccess = () => resolve((req.result ?? []).map((k) => String(k)));
          req.onerror = () => reject(req.error ?? new Error('Failed to list checkpoint keys'));
        });
      } finally {
        closeDb(db);
      }
    },
  };
}
