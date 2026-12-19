// Always-E2E-Encrypted Cloud Session Snapshots backed by Cloudflare R2 (`?s=<id>#k=<key>`).
//
// Privacy & security model (Excalidraw-style zero-knowledge):
// - Default workflow runs remain 100% local in the browser (zero network traffic).
// - When the user explicitly clicks Upload, the browser serializes the workflow graph +
//   computed outputs (`denovo.gist-session/v1`), gzips them into raw binary bytes, generates a
//   fresh random 256-bit AES-GCM key K + 96-bit IV, encrypts locally, and uploads ONLY opaque
//   ciphertext (`DNE1 || IV || ciphertext+tag`) to same-origin `POST /api/sessions`.
// - The decryption key K lives strictly in the URL fragment (`#k=<base64url>`), which browsers
//   never transmit over HTTP, in Referer headers, or in server access logs.
// - Server/R2 operators see only ciphertext, byte count, SHA-256 digest, and TTL class (7d/30d/90d).

import {
  compressGzipBytes,
  decompressGzipBytes,
  deserializeGistSession,
  serializeGistSession,
  type GistSessionPayload,
} from './gist-session';
import type { CanonicalArtifact, WorkflowGraph } from './types';

/** Binary wire magic for v1 E2E-encrypted gzip session blobs (`DNE1` = denovo-encrypted-v1). */
export const CLOUD_SESSION_MAGIC = new Uint8Array([0x44, 0x4e, 0x45, 0x31]);
export const CLOUD_SESSION_IV_BYTES = 12;
export const CLOUD_SESSION_KEY_BYTES = 32; // 256-bit AES-GCM
export const CLOUD_SESSION_TAG_BYTES = 16; // 128-bit GCM auth tag
export const CLOUD_SESSION_MIN_BYTES =
  CLOUD_SESSION_MAGIC.byteLength + CLOUD_SESSION_IV_BYTES + CLOUD_SESSION_TAG_BYTES + 18;

/** Hard maximum ciphertext upload size accepted by the Cloudflare Worker (4 MiB). */
export const MAX_CLOUD_SESSION_BYTES = 4 * 1024 * 1024;
/** Hard maximum inflated JSON size after decryption (32 MiB zip-bomb ceiling). */
export const MAX_CLOUD_INFLATED_BYTES = 32 * 1024 * 1024;

export const ALLOWED_CLOUD_TTLS = [7, 30, 90] as const;
export type CloudSessionTtlDays = (typeof ALLOWED_CLOUD_TTLS)[number];
export const DEFAULT_CLOUD_TTL_DAYS: CloudSessionTtlDays = 90;

/** 24 raw bytes (1B ver + 1B ttl + 16B CSPRNG + 6B HMAC-SHA256) = 32 base64url chars. */
export const CLOUD_SESSION_ID_RE = /^[A-Za-z0-9_-]{32}$/;
/** 32 raw bytes (256-bit AES key) = 43 base64url chars (no padding). */
export const CLOUD_SESSION_KEY_RE = /^[A-Za-z0-9_-]{43}$/;

export interface CloudSessionReference {
  id: string;
  key: string;
}

export interface PreparedCloudSession {
  ciphertext: Uint8Array;
  bytes: number;
  rawBytes: number;
  sha256Hex: string;
  keyBase64Url: string;
  nodeCount: number;
  resultCount: number;
  warnings: string[];
  exceedsLimit: boolean;
}

export interface UploadedCloudSession {
  id: string;
  key: string;
  shareUrl: string;
  expiresAt: string;
  ttlDays: CloudSessionTtlDays;
  bytes: number;
  digest: string;
  deleteToken: string;
}

export interface LoadedCloudSession {
  session: GistSessionPayload;
  ref: CloudSessionReference;
  bytes: number;
  expiresAt: string | null;
}

export interface UploadCloudSessionOptions {
  ttlDays?: CloudSessionTtlDays;
  origin?: string;
  pathname?: string;
  turnstileToken?: string;
  idempotencyKey?: string;
  fetchFn?: typeof fetch;
  signal?: AbortSignal;
}

export interface LoadCloudSessionOptions {
  fetchFn?: typeof fetch;
  signal?: AbortSignal;
  maxCiphertextBytes?: number;
  maxInflatedBytes?: number;
}

function getSubtleCrypto(): SubtleCrypto {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) {
    throw new Error(
      'Web Crypto API (crypto.subtle) is unavailable — encrypted cloud links require HTTPS or localhost.',
    );
  }
  return subtle;
}

export function bytesToBase64Url(bytes: Uint8Array): string {
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

export function base64UrlToBytes(input: string): Uint8Array {
  const padded = input.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (input.length % 4)) % 4);
  const binary = atob(padded);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

export async function sha256HexBytes(bytes: Uint8Array): Promise<string> {
  const subtle = getSubtleCrypto();
  const buf = await subtle.digest('SHA-256', bytes as unknown as BufferSource);
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
}

export function isValidCloudSessionId(id: string): boolean {
  return CLOUD_SESSION_ID_RE.test(id);
}

export function isValidCloudSessionKey(key: string): boolean {
  return CLOUD_SESSION_KEY_RE.test(key);
}

export function isAllowedCloudTtlDays(value: number): value is CloudSessionTtlDays {
  return value === 7 || value === 30 || value === 90;
}

export function buildCloudSessionShareUrl(
  origin: string,
  ref: CloudSessionReference,
  pathname = '/',
): string {
  if (!isValidCloudSessionId(ref.id)) {
    throw new Error('Invalid cloud session ID.');
  }
  if (!isValidCloudSessionKey(ref.key)) {
    throw new Error('Invalid cloud session decryption key.');
  }
  const cleanOrigin = origin.replace(/\/+$/, '');
  const cleanPath = pathname ? (pathname.startsWith('/') ? pathname : `/${pathname}`) : '/';
  return `${cleanOrigin}${cleanPath}?s=${ref.id}#k=${ref.key}`;
}

function extractKeyFromHash(hash: string): string | null {
  const clean = hash.replace(/^#/, '').trim();
  if (!clean) return null;
  if (clean.startsWith('k=')) {
    const val = clean.slice(2).split('&')[0]?.trim() ?? '';
    return isValidCloudSessionKey(val) ? val : null;
  }
  if (clean.includes('=')) {
    const params = new URLSearchParams(clean);
    const val = params.get('k')?.trim() ?? '';
    return isValidCloudSessionKey(val) ? val : null;
  }
  return isValidCloudSessionKey(clean) ? clean : null;
}

export type CloudSessionParseResult =
  | { kind: 'valid'; ref: CloudSessionReference }
  | { kind: 'missing-key'; id: string }
  | { kind: 'invalid-id'; rawId: string }
  | { kind: 'none' };

/**
 * Extract an encrypted cloud session reference (`?s=<id>` + `#k=<key>`) from the current
 * `window.location.search` and `window.location.hash`.
 */
export function extractCloudSessionFromLocation(
  search: string,
  hash: string,
): CloudSessionParseResult {
  const sp = new URLSearchParams(search.startsWith('?') ? search : `?${search}`);
  if (!sp.has('s')) return { kind: 'none' };
  const rawId = sp.get('s')?.trim() ?? '';
  if (!rawId || !isValidCloudSessionId(rawId)) {
    return { kind: 'invalid-id', rawId };
  }
  const key = extractKeyFromHash(hash);
  if (!key) return { kind: 'missing-key', id: rawId };
  return { kind: 'valid', ref: { id: rawId, key } };
}

/**
 * Parse and strictly validate a pasted cloud session link or shorthand:
 * - `https://denovo.run/?s=<32-char-id>#k=<43-char-key>` (or localhost dev URL)
 * - `?s=<32-char-id>#k=<43-char-key>` or `s=<32-char-id>#k=<43-char-key>`
 * - `<32-char-id>#k=<43-char-key>` or `<32-char-id>#<43-char-key>`
 *
 * Strictly extracts ONLY validated `(id, key)` — never fetches an arbitrary pasted URL.
 */
export function parseCloudSessionInput(input: string): CloudSessionParseResult {
  if (typeof input !== 'string') return { kind: 'none' };
  const trimmed = input.trim();
  if (!trimmed || trimmed.length > 2048 || /[\s<>"'`\\]/.test(trimmed)) {
    return { kind: 'none' };
  }

  if (/^https?:\/\//i.test(trimmed)) {
    let url: URL;
    try {
      url = new URL(trimmed);
    } catch {
      return { kind: 'none' };
    }
    const res = extractCloudSessionFromLocation(url.search, url.hash);
    return res.kind === 'invalid-id' ? { kind: 'none' } : res;
  }

  const hashIdx = trimmed.indexOf('#');
  const beforeHash = hashIdx >= 0 ? trimmed.slice(0, hashIdx) : trimmed;
  const hashPart = hashIdx >= 0 ? trimmed.slice(hashIdx) : '';

  if (beforeHash.startsWith('?') || beforeHash.startsWith('s=')) {
    const res = extractCloudSessionFromLocation(beforeHash, hashPart);
    return res.kind === 'invalid-id' ? { kind: 'none' } : res;
  }

  if (isValidCloudSessionId(beforeHash)) {
    const key = extractKeyFromHash(hashPart);
    if (!key) return { kind: 'missing-key', id: beforeHash };
    return { kind: 'valid', ref: { id: beforeHash, key } };
  }

  return { kind: 'none' };
}

/**
 * Encrypt raw plaintext bytes into `DNE1 || IV(12) || AES-256-GCM(plaintext, AAD="DNE1")`.
 * Generates a fresh 256-bit key and 96-bit IV via CSPRNG.
 */
export async function encryptSessionBytes(
  plaintext: Uint8Array,
): Promise<{ ciphertext: Uint8Array; keyBase64Url: string }> {
  const subtle = getSubtleCrypto();
  const keyBytes = new Uint8Array(CLOUD_SESSION_KEY_BYTES);
  const iv = new Uint8Array(CLOUD_SESSION_IV_BYTES);
  globalThis.crypto.getRandomValues(keyBytes);
  globalThis.crypto.getRandomValues(iv);

  const cryptoKey = await subtle.importKey(
    'raw',
    keyBytes as unknown as BufferSource,
    { name: 'AES-GCM' },
    false,
    ['encrypt'],
  );

  const encryptedBuf = await subtle.encrypt(
    {
      name: 'AES-GCM',
      iv: iv as unknown as BufferSource,
      additionalData: CLOUD_SESSION_MAGIC as unknown as BufferSource,
      tagLength: CLOUD_SESSION_TAG_BYTES * 8,
    },
    cryptoKey,
    plaintext as unknown as BufferSource,
  );

  const encryptedBytes = new Uint8Array(encryptedBuf);
  const out = new Uint8Array(
    CLOUD_SESSION_MAGIC.byteLength + CLOUD_SESSION_IV_BYTES + encryptedBytes.byteLength,
  );
  out.set(CLOUD_SESSION_MAGIC, 0);
  out.set(iv, CLOUD_SESSION_MAGIC.byteLength);
  out.set(encryptedBytes, CLOUD_SESSION_MAGIC.byteLength + CLOUD_SESSION_IV_BYTES);

  return {
    ciphertext: out,
    keyBase64Url: bytesToBase64Url(keyBytes),
  };
}

/**
 * Decrypt a `DNE1 || IV(12) || AES-256-GCM(...)` binary blob with the URL-fragment key.
 * Rejects tampered magic bytes, IV, ciphertext, or wrong key before decompression runs.
 */
export async function decryptSessionBytes(
  envelope: Uint8Array,
  keyBase64Url: string,
): Promise<Uint8Array> {
  if (!isValidCloudSessionKey(keyBase64Url)) {
    throw new Error('Invalid decryption key in link fragment (#k=...).');
  }
  const headerLen = CLOUD_SESSION_MAGIC.byteLength + CLOUD_SESSION_IV_BYTES;
  if (envelope.byteLength < headerLen + CLOUD_SESSION_TAG_BYTES + 1) {
    throw new Error('Encrypted cloud session payload is truncated or malformed.');
  }
  for (let i = 0; i < CLOUD_SESSION_MAGIC.byteLength; i++) {
    if (envelope[i] !== CLOUD_SESSION_MAGIC[i]) {
      throw new Error('Unrecognized encrypted session header (expected DNE1).');
    }
  }

  const keyBytes = base64UrlToBytes(keyBase64Url);
  if (keyBytes.byteLength !== CLOUD_SESSION_KEY_BYTES) {
    throw new Error('Invalid AES-256 key length in link fragment.');
  }

  const iv = envelope.subarray(CLOUD_SESSION_MAGIC.byteLength, headerLen);
  const body = envelope.subarray(headerLen);

  const subtle = getSubtleCrypto();
  const cryptoKey = await subtle.importKey(
    'raw',
    keyBytes as unknown as BufferSource,
    { name: 'AES-GCM' },
    false,
    ['decrypt'],
  );

  try {
    const plainBuf = await subtle.decrypt(
      {
        name: 'AES-GCM',
        iv: iv as unknown as BufferSource,
        additionalData: CLOUD_SESSION_MAGIC as unknown as BufferSource,
        tagLength: CLOUD_SESSION_TAG_BYTES * 8,
      },
      cryptoKey,
      body as unknown as BufferSource,
    );
    return new Uint8Array(plainBuf);
  } catch {
    throw new Error(
      'Decryption failed — the #k= key is incorrect or the encrypted snapshot was modified.',
    );
  }
}

/**
 * Serialize, gzip-compress, and locally AES-256-GCM encrypt a workflow graph + computed outputs.
 * Pure client-side operation (zero network calls); reports exact compressed ciphertext size and
 * whether it fits under the 4 MiB cloud upload limit.
 */
export async function prepareEncryptedCloudSession(
  graph: WorkflowGraph,
  nodeOutputs: Record<string, Record<string, CanonicalArtifact>>,
): Promise<PreparedCloudSession> {
  const base = serializeGistSession(graph, nodeOutputs);
  const rawJsonBytes = new TextEncoder().encode(base.json);
  const gzBytes = await compressGzipBytes(rawJsonBytes);
  const { ciphertext, keyBase64Url } = await encryptSessionBytes(gzBytes);
  const sha256Hex = await sha256HexBytes(ciphertext);
  return {
    ciphertext,
    bytes: ciphertext.byteLength,
    rawBytes: base.bytes,
    sha256Hex,
    keyBase64Url,
    nodeCount: base.nodeCount,
    resultCount: base.resultCount,
    warnings: base.warnings,
    exceedsLimit: ciphertext.byteLength > MAX_CLOUD_SESSION_BYTES,
  };
}

/**
 * Upload an already-encrypted `PreparedCloudSession` ciphertext blob to same-origin
 * `POST /api/sessions` and construct the shareable `/?s=<id>#k=<key>` URL locally.
 */
export async function uploadCloudSession(
  prepared: PreparedCloudSession,
  options: UploadCloudSessionOptions = {},
): Promise<UploadedCloudSession> {
  const ttlDays = options.ttlDays ?? DEFAULT_CLOUD_TTL_DAYS;
  if (!isAllowedCloudTtlDays(ttlDays)) {
    throw new Error(`Invalid expiry "${String(ttlDays)}". Allowed values are 7, 30, or 90 days.`);
  }
  if (prepared.bytes > MAX_CLOUD_SESSION_BYTES) {
    throw new Error(
      `Encrypted snapshot (${(prepared.bytes / 1024 / 1024).toFixed(2)} MiB) exceeds the 4.0 MiB quick cloud limit. Use GitHub Secret Gist or Download .json instead.`,
    );
  }

  const fetchImpl = options.fetchFn ?? fetch;
  const headers: Record<string, string> = {
    'Content-Type': 'application/octet-stream',
    'X-Content-SHA256': prepared.sha256Hex,
    'X-Session-TTL': String(ttlDays),
  };
  if (options.turnstileToken) {
    headers['X-Turnstile-Token'] = options.turnstileToken;
  }
  if (options.idempotencyKey) {
    headers['Idempotency-Key'] = options.idempotencyKey;
  }

  let resp: Response;
  try {
    resp = await fetchImpl('/api/sessions', {
      method: 'POST',
      headers,
      body: prepared.ciphertext as unknown as BodyInit,
      signal: options.signal,
    });
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') throw err;
    throw new Error('Could not reach denovo.run to upload — use Download .json instead.');
  }

  const ct = (resp.headers.get('content-type') ?? '').toLowerCase();
  let parsed: Record<string, unknown> | null = null;
  if (ct.includes('application/json')) {
    try {
      const raw = await resp.json();
      if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
        parsed = raw as Record<string, unknown>;
      }
    } catch {
      parsed = null;
    }
  }

  if (!resp.ok) {
    const serverMsg = typeof parsed?.error === 'string' ? parsed.error : '';
    const code = typeof parsed?.code === 'string' ? parsed.code : '';
    if (resp.status === 503 || code === 'R2_NOT_BOUND' || code === 'SESSIONS_WRITE_DISABLED') {
      throw new Error(
        serverMsg || 'Quick Cloud Links are unavailable on this host — use Download .json or GitHub Gist.',
      );
    }
    if (resp.status === 413) {
      throw new Error(serverMsg || 'Snapshot exceeds the 4.0 MiB cloud limit.');
    }
    if (resp.status === 429) {
      throw new Error(
        serverMsg || 'Daily cloud upload quota reached — please use Download .json or GitHub Gist.',
      );
    }
    if (resp.status === 404) {
      throw new Error(
        'Cloud session endpoint is not enabled on this server — use Download .json or GitHub Gist.',
      );
    }
    throw new Error(serverMsg || `Cloud upload failed (HTTP ${resp.status}).`);
  }

  // Defensive validation against SPA index.html 200 OK fallbacks on local/self-hosted servers
  if (!ct.includes('application/json') || !parsed || parsed.ok !== true) {
    throw new Error(
      'Unexpected server response (cloud sessions are unavailable on this host) — use Download .json instead.',
    );
  }

  const id = typeof parsed.id === 'string' ? parsed.id : '';
  const expiresAt = typeof parsed.expiresAt === 'string' ? parsed.expiresAt : '';
  const deleteToken = typeof parsed.deleteToken === 'string' ? parsed.deleteToken : '';
  const digest = typeof parsed.digest === 'string' ? parsed.digest : `sha256-${prepared.sha256Hex}`;
  if (!isValidCloudSessionId(id) || !expiresAt) {
    throw new Error('Server returned a malformed cloud session response.');
  }

  const origin =
    options.origin ?? (typeof window !== 'undefined' ? window.location.origin : 'https://denovo.run');
  const pathname =
    options.pathname ?? (typeof window !== 'undefined' ? window.location.pathname : '/');

  return {
    id,
    key: prepared.keyBase64Url,
    shareUrl: buildCloudSessionShareUrl(origin, { id, key: prepared.keyBase64Url }, pathname),
    expiresAt,
    ttlDays,
    bytes: prepared.bytes,
    digest,
    deleteToken,
  };
}

async function readBoundedBinaryResponse(
  resp: Response,
  maxBytes: number,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  const clHeader = resp.headers?.get?.('content-length');
  if (clHeader) {
    const cl = Number(clHeader);
    if (Number.isFinite(cl) && cl > maxBytes) {
      await resp.body?.cancel?.().catch(() => {});
      throw new Error(
        `Cloud session payload (${(cl / 1024 / 1024).toFixed(2)} MiB) exceeds maximum allowed size (${(maxBytes / 1024 / 1024).toFixed(1)} MiB).`,
      );
    }
  }

  if (resp.body && typeof resp.body.getReader === 'function') {
    const reader = resp.body.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    try {
      while (true) {
        if (signal?.aborted) {
          await reader.cancel(signal.reason).catch(() => {});
          throw signal.reason instanceof Error ? signal.reason : new Error('Aborted');
        }
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          total += value.byteLength;
          if (total > maxBytes) {
            await reader.cancel('Cloud session payload exceeds maximum allowed size').catch(() => {});
            throw new Error(
              `Cloud session payload exceeds maximum allowed size (${(maxBytes / 1024 / 1024).toFixed(1)} MiB).`,
            );
          }
          chunks.push(value);
        }
      }
    } finally {
      reader.releaseLock();
    }
    const merged = new Uint8Array(total);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.byteLength;
    }
    return merged;
  }

  const arr = new Uint8Array(await resp.arrayBuffer());
  if (arr.byteLength > maxBytes) {
    throw new Error(
      `Cloud session payload exceeds maximum allowed size (${(maxBytes / 1024 / 1024).toFixed(1)} MiB).`,
    );
  }
  return arr;
}

/**
 * Fetch an encrypted cloud session from same-origin `GET /api/sessions/:id`, decrypt locally
 * using the `#k=` key, inflate with a bounded zip-bomb ceiling (`<= 32 MiB`), and validate
 * into a hydrated `GistSessionPayload`.
 */
export async function loadCloudSession(
  inputOrRef: string | CloudSessionReference,
  options: LoadCloudSessionOptions = {},
): Promise<LoadedCloudSession> {
  let ref: CloudSessionReference;
  if (typeof inputOrRef === 'string') {
    const parsed = parseCloudSessionInput(inputOrRef);
    if (parsed.kind === 'missing-key') {
      throw new Error(
        'Missing decryption key (#k=...) — encrypted cloud links require the full URL including the #k= fragment.',
      );
    }
    if (parsed.kind !== 'valid') {
      throw new Error('Invalid encrypted cloud session link.');
    }
    ref = parsed.ref;
  } else {
    if (!isValidCloudSessionId(inputOrRef.id)) {
      throw new Error('Invalid cloud session ID.');
    }
    if (!isValidCloudSessionKey(inputOrRef.key)) {
      throw new Error('Missing or invalid decryption key (#k=...) in cloud session link.');
    }
    ref = inputOrRef;
  }

  const fetchImpl = options.fetchFn ?? fetch;
  const maxCiphertextBytes = options.maxCiphertextBytes ?? MAX_CLOUD_SESSION_BYTES;
  const maxInflatedBytes = options.maxInflatedBytes ?? MAX_CLOUD_INFLATED_BYTES;

  let resp: Response;
  try {
    resp = await fetchImpl(`/api/sessions/${ref.id}`, {
      method: 'GET',
      headers: { Accept: 'application/octet-stream' },
      signal: options.signal,
    });
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') throw err;
    throw new Error('Network error while fetching encrypted cloud snapshot.');
  }

  if (resp.status === 410) {
    throw new Error('This cloud snapshot has expired and is no longer available.');
  }
  if (resp.status === 404) {
    throw new Error('Cloud snapshot not found — it may have expired or been deleted.');
  }
  if (resp.status === 503) {
    throw new Error('Cloud session storage is unavailable on this host.');
  }
  if (!resp.ok) {
    throw new Error(`Failed to load cloud snapshot (HTTP ${resp.status}).`);
  }

  const ct = (resp.headers.get('content-type') ?? '').toLowerCase();
  if (ct && !ct.includes('application/octet-stream')) {
    throw new Error('Cloud session endpoint is not enabled on this host.');
  }

  const ciphertext = await readBoundedBinaryResponse(resp, maxCiphertextBytes, options.signal);
  const gzipped = await decryptSessionBytes(ciphertext, ref.key);
  const inflatedBytes = await decompressGzipBytes(gzipped, maxInflatedBytes, 'cloud session');
  const jsonText = new TextDecoder().decode(inflatedBytes);
  const session = deserializeGistSession(jsonText);

  return {
    session,
    ref,
    bytes: ciphertext.byteLength,
    expiresAt: resp.headers.get('x-session-expires-at'),
  };
}

/**
 * Self-service deletion of an uploaded cloud snapshot using the one-time `deleteToken`
 * returned at upload time.
 */
export async function deleteCloudSession(
  id: string,
  deleteToken: string,
  options: { fetchFn?: typeof fetch; signal?: AbortSignal } = {},
): Promise<void> {
  if (!isValidCloudSessionId(id) || !deleteToken.trim()) {
    throw new Error('Invalid session ID or delete token.');
  }
  const fetchImpl = options.fetchFn ?? fetch;
  const resp = await fetchImpl(`/api/sessions/${id}`, {
    method: 'DELETE',
    headers: {
      Authorization: `Bearer ${deleteToken.trim()}`,
    },
    signal: options.signal,
  });
  if (!resp.ok && resp.status !== 404) {
    let msg = `Delete failed (HTTP ${resp.status}).`;
    try {
      const body = (await resp.json()) as { error?: string };
      if (typeof body?.error === 'string' && body.error) msg = body.error;
    } catch {
      /* ignore */
    }
    throw new Error(msg);
  }
}
