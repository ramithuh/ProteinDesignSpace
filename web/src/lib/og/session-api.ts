/**
 * Zero-dependency Cloudflare Pages / Worker handler for Always-E2E-Encrypted R2 Cloud Sessions
 * (`POST /api/sessions`, `GET /api/sessions/:id`, `DELETE /api/sessions/:id`, plus reserved
 * `/api/campaigns/*` seam for future authenticated agent swarms).
 *
 * Security invariants:
 * - Zero external npm packages (bundled directly by esbuild into `web/build/_worker.js`).
 * - Zero Worker decompression (Cloudflare Free Workers have a 10 ms CPU cap): accepts and
 *   serves opaque `DNE1` AES-256-GCM ciphertext (`application/octet-stream`), verifying SHA-256
 *   natively inside `R2.put({ sha256 })` at 0 ms Worker CPU cost.
 * - Self-contained single-object anonymous keys (`anon/{7d,30d,90d}/<id>`) with zero cross-tenant
 *   anonymous dedup (no hash poisoning, no existence oracle, no dangling TTL refs).
 * - 128-bit CSPRNG + 48-bit HMAC-SHA256 signed 32-char IDs: forged IDs & scanner probes are
 *   rejected before any R2 Class B read (`0` R2 ops).
 * - Hardcoded sandbox / nosniff / attachment / no-store / zero-CORS headers on every response.
 * - Never touches Cloudflare KV (preserving the account-wide 1k/day KV write quota for FEEDBACK_KV).
 */

export interface CfR2ObjectBody {
  key: string;
  size: number;
  etag: string;
  uploaded: Date;
  httpMetadata?: Record<string, string | undefined>;
  customMetadata?: Record<string, string>;
  body: ReadableStream<Uint8Array>;
  arrayBuffer(): Promise<ArrayBuffer>;
}

export interface CfR2HeadObject {
  key: string;
  size: number;
  etag: string;
  uploaded: Date;
  httpMetadata?: Record<string, string | undefined>;
  customMetadata?: Record<string, string>;
}

export interface CfR2PutOptions {
  httpMetadata?: { contentType?: string; cacheControl?: string };
  customMetadata?: Record<string, string>;
  sha256?: string | ArrayBuffer;
  onlyIf?: { etagDoesNotMatch?: string };
}

export interface CfR2Bucket {
  put(
    key: string,
    value: ArrayBuffer | ArrayBufferView | ReadableStream<Uint8Array> | string,
    options?: CfR2PutOptions,
  ): Promise<CfR2HeadObject | null>;
  get(key: string): Promise<CfR2ObjectBody | null>;
  head(key: string): Promise<CfR2HeadObject | null>;
  delete(key: string | string[]): Promise<void>;
}

export interface CfDurableObjectStub {
  fetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response>;
}

export interface CfDurableObjectNamespace {
  idFromName(name: string): unknown;
  get(id: unknown): CfDurableObjectStub;
}

export interface SessionApiEnv {
  SESSIONS_R2?: CfR2Bucket;
  SESSIONS_DEPLOY_ENV?: string;
  SESSIONS_ALLOWED_HOSTS?: string;
  SESSIONS_ID_HMAC_SECRET?: string;
  SESSIONS_ADMIN_TOKEN?: string;
  SESSIONS_WRITE_DISABLED?: string;
  SESSIONS_TURNSTILE_SECRET?: string;
  SESSIONS_BUDGET_DO?: CfDurableObjectNamespace;
}

export type SessionTtlDays = 7 | 30 | 90;

export const MAX_SESSION_UPLOAD_BYTES = 4 * 1024 * 1024; // 4 MiB ciphertext hard ceiling
export const MIN_SESSION_UPLOAD_BYTES = 4 + 12 + 16 + 18; // DNE1 + IV + GCM tag + min gzip
export const DEFAULT_SESSION_TTL_DAYS: SessionTtlDays = 90;
export const SESSION_SCHEMA_META = 'denovo.session-object/v1' as const;
export const SESSION_ENC_META = 'aes-256-gcm-v1' as const;

const SESSION_ID_VERSION = 0x01;
const SESSION_ID_RAW_BYTES = 24; // 1B ver + 1B ttl + 16B CSPRNG + 6B HMAC-SHA256 = 32 base64url chars
const SESSION_ID_RE = /^[A-Za-z0-9_-]{32}$/;
const SHA256_HEX_RE = /^[a-f0-9]{64}$/;
const DNE1_MAGIC = [0x44, 0x4e, 0x45, 0x31] as const;

const RATE_WINDOW_MS = 10 * 60 * 1000;
const RATE_MAX_UPLOADS_PER_WINDOW = 10;
const RATE_MAX_TRACKED_IPS = 2048;

const BASE_SECURITY_HEADERS: Record<string, string> = {
  'X-Content-Type-Options': 'nosniff',
  'Cross-Origin-Resource-Policy': 'same-origin',
  'Referrer-Policy': 'no-referrer',
  'X-Robots-Tag': 'noindex, nofollow',
  'Strict-Transport-Security': 'max-age=31536000; includeSubDomains',
};

let isolateSecretCache: string | null = null;
let isolateSaltCache: string | null = null;
const uploadRateBuckets = new Map<string, number[]>();

export function resetSessionRateLimiterForTests(): void {
  uploadRateBuckets.clear();
}

function getIsolateSalt(): string {
  if (isolateSaltCache !== null) return isolateSaltCache;
  const bytes = new Uint8Array(16);
  globalThis.crypto.getRandomValues(bytes);
  isolateSaltCache = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  return isolateSaltCache;
}

function getDevFallbackHmacSecret(): string {
  if (isolateSecretCache !== null) return isolateSecretCache;
  const bytes = new Uint8Array(32);
  globalThis.crypto.getRandomValues(bytes);
  isolateSecretCache = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  return isolateSecretCache;
}

function resolveHmacSecret(env: SessionApiEnv): string | null {
  const configured = (env.SESSIONS_ID_HMAC_SECRET ?? '').trim();
  if (configured.length >= 16) return configured;
  if ((env.SESSIONS_DEPLOY_ENV ?? '').trim().toLowerCase() === 'production') {
    // Fail closed in production — never fall back to an ephemeral isolate secret
    return null;
  }
  return configured || getDevFallbackHmacSecret();
}

function jsonResponse(
  body: Record<string, unknown>,
  status: number,
  extraHeaders?: Record<string, string>,
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      ...BASE_SECURITY_HEADERS,
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      ...(extraHeaders ?? {}),
    },
  });
}

function bytesToBase64Url(bytes: Uint8Array): string {
  let binary = '';
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

function base64UrlToBytes(input: string): Uint8Array | null {
  try {
    const padded = input.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (input.length % 4)) % 4);
    const binary = atob(padded);
    const out = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      out[i] = binary.charCodeAt(i);
    }
    return out;
  } catch {
    return null;
  }
}

async function sha256Bytes(data: Uint8Array | string): Promise<Uint8Array> {
  const raw = typeof data === 'string' ? new TextEncoder().encode(data) : data;
  const buf = await crypto.subtle.digest('SHA-256', raw as unknown as BufferSource);
  return new Uint8Array(buf);
}

async function sha256Hex(data: Uint8Array | string): Promise<string> {
  const bytes = await sha256Bytes(data);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

async function constantTimeStringEquals(a: string, b: string): Promise<boolean> {
  if (!a || !b) return false;
  const [da, db] = await Promise.all([sha256Bytes(a), sha256Bytes(b)]);
  let diff = a.length === b.length ? 0 : 1;
  for (let i = 0; i < da.length; i++) {
    diff |= da[i] ^ db[i];
  }
  return diff === 0;
}

async function computeIdHmacTag(secret: string, payload: Uint8Array): Promise<Uint8Array> {
  const key = await crypto.subtle.importKey(
    'raw',
    new TextEncoder().encode(secret) as unknown as BufferSource,
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign'],
  );
  const sig = await crypto.subtle.sign('HMAC', key, payload as unknown as BufferSource);
  return new Uint8Array(sig).subarray(0, 6); // 48-bit tag
}

function isAllowedTtl(n: number): n is SessionTtlDays {
  return n === 7 || n === 30 || n === 90;
}

/**
 * Mint a 32-char base64url session ID encoding:
 * `[0]: version (0x01) | [1]: ttlDays (7|30|90) | [2..17]: 16B CSPRNG (128-bit) | [18..23]: 6B HMAC-SHA256`.
 */
export async function mintSignedSessionId(
  ttlDays: SessionTtlDays,
  secret: string,
): Promise<string> {
  const raw = new Uint8Array(SESSION_ID_RAW_BYTES);
  raw[0] = SESSION_ID_VERSION;
  raw[1] = ttlDays;
  globalThis.crypto.getRandomValues(raw.subarray(2, 18));
  const tag = await computeIdHmacTag(secret, raw.subarray(0, 18));
  raw.set(tag, 18);
  return bytesToBase64Url(raw);
}

/**
 * Verify a session ID's syntax, version, TTL class, and 48-bit HMAC tag in constant time
 * BEFORE touching R2 (forged IDs cost 0 R2 Class B ops).
 */
export async function verifySignedSessionId(
  id: string,
  secret: string,
): Promise<{ ok: true; ttlDays: SessionTtlDays; r2Key: string } | { ok: false }> {
  if (!SESSION_ID_RE.test(id)) return { ok: false };
  const raw = base64UrlToBytes(id);
  if (!raw || raw.byteLength !== SESSION_ID_RAW_BYTES) return { ok: false };
  if (raw[0] !== SESSION_ID_VERSION) return { ok: false };
  const ttlByte = raw[1];
  if (!isAllowedTtl(ttlByte)) return { ok: false };
  const expectedTag = await computeIdHmacTag(secret, raw.subarray(0, 18));
  let diff = 0;
  for (let i = 0; i < 6; i++) {
    diff |= raw[18 + i] ^ expectedTag[i];
  }
  if (diff !== 0) return { ok: false };
  return {
    ok: true,
    ttlDays: ttlByte,
    r2Key: `anon/${ttlByte}d/${id}`,
  };
}

function isAllowedHost(url: URL, env: SessionApiEnv): boolean {
  const customHosts = (env.SESSIONS_ALLOWED_HOSTS ?? '')
    .split(',')
    .map((h) => h.trim().toLowerCase())
    .filter(Boolean);
  if (customHosts.length > 0) {
    return customHosts.includes(url.hostname.toLowerCase());
  }
  if ((env.SESSIONS_DEPLOY_ENV ?? '').trim().toLowerCase() === 'production') {
    // Reject `<hash>.denovo-run.pages.dev` preview URLs that bypass WAF/zone controls
    return url.hostname.toLowerCase() === 'denovo.run';
  }
  return true;
}

function checkSameOriginWriteHeaders(request: Request, url: URL): Response | null {
  const secFetchSite = (request.headers.get('sec-fetch-site') ?? '').toLowerCase();
  if (secFetchSite === 'cross-site') {
    return jsonResponse(
      { ok: false, code: 'FORBIDDEN_ORIGIN', error: 'Cross-site requests are not permitted.' },
      403,
    );
  }
  const originHeader = request.headers.get('origin');
  if (originHeader && originHeader !== url.origin) {
    return jsonResponse(
      { ok: false, code: 'FORBIDDEN_ORIGIN', error: 'Origin mismatch.' },
      403,
    );
  }
  return null;
}

async function checkIsolateUploadRateLimit(clientIp: string, nowMs: number): Promise<boolean> {
  const digest = await sha256Bytes(`${getIsolateSalt()}:${clientIp}`);
  let bucketKey = '';
  for (let i = 0; i < 12; i++) {
    bucketKey += digest[i].toString(16).padStart(2, '0');
  }
  const cutoff = nowMs - RATE_WINDOW_MS;
  const prev = uploadRateBuckets.get(bucketKey);
  const recent = prev ? prev.filter((ts) => ts > cutoff) : [];
  if (recent.length >= RATE_MAX_UPLOADS_PER_WINDOW) {
    uploadRateBuckets.set(bucketKey, recent);
    return false;
  }
  recent.push(nowMs);
  uploadRateBuckets.delete(bucketKey);
  uploadRateBuckets.set(bucketKey, recent);
  if (uploadRateBuckets.size > RATE_MAX_TRACKED_IPS) {
    const oldest = uploadRateBuckets.keys().next().value;
    if (oldest !== undefined) uploadRateBuckets.delete(oldest);
  }
  return true;
}

async function verifyTurnstileToken(
  secret: string,
  token: string,
  expectedHostname: string,
  remoteIp: string,
  fetchImpl: typeof fetch,
): Promise<boolean> {
  if (!token || token.length > 2048) return false;
  const form = new URLSearchParams();
  form.set('secret', secret);
  form.set('response', token);
  if (remoteIp) form.set('remoteip', remoteIp);
  try {
    const res = await fetchImpl('https://challenges.cloudflare.com/turnstile/v0/siteverify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: form.toString(),
    });
    if (!res.ok) return false;
    const data = (await res.json()) as { success?: boolean; hostname?: string };
    if (data?.success !== true) return false;
    if (data.hostname && data.hostname.toLowerCase() !== expectedHostname.toLowerCase()) {
      return false;
    }
    return true;
  } catch {
    return false;
  }
}

async function readBoundedRequestBody(
  request: Request,
  maxBytes: number,
): Promise<{ ok: true; bytes: Uint8Array } | { ok: false; response: Response }> {
  const body = request.body;
  if (!body || typeof body.getReader !== 'function') {
    let buf: ArrayBuffer;
    try {
      buf = await request.arrayBuffer();
    } catch {
      return {
        ok: false,
        response: jsonResponse({ ok: false, code: 'EMPTY_BODY', error: 'Could not read request body.' }, 400),
      };
    }
    if (buf.byteLength === 0) {
      return {
        ok: false,
        response: jsonResponse({ ok: false, code: 'EMPTY_BODY', error: 'Request body is empty.' }, 400),
      };
    }
    if (buf.byteLength > maxBytes) {
      return {
        ok: false,
        response: jsonResponse(
          { ok: false, code: 'PAYLOAD_TOO_LARGE', error: `Payload exceeds maximum size (${maxBytes} bytes).` },
          413,
        ),
      };
    }
    return { ok: true, bytes: new Uint8Array(buf) };
  }

  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value) continue;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel('Payload too large').catch(() => {});
        return {
          ok: false,
          response: jsonResponse(
            { ok: false, code: 'PAYLOAD_TOO_LARGE', error: `Payload exceeds maximum size (${maxBytes} bytes).` },
            413,
          ),
        };
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }

  if (total === 0) {
    return {
      ok: false,
      response: jsonResponse({ ok: false, code: 'EMPTY_BODY', error: 'Request body is empty.' }, 400),
    };
  }

  const merged = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return { ok: true, bytes: merged };
}

function hasDne1Magic(bytes: Uint8Array): boolean {
  if (bytes.byteLength < MIN_SESSION_UPLOAD_BYTES) return false;
  for (let i = 0; i < DNE1_MAGIC.length; i++) {
    if (bytes[i] !== DNE1_MAGIC[i]) return false;
  }
  return true;
}

async function reserveBudgetIfBound(
  env: SessionApiEnv,
  bytes: number,
  ttlDays: SessionTtlDays,
  idempotencyKey: string,
): Promise<{ ok: true; reservationId?: string } | { ok: false; response: Response }> {
  if (!env.SESSIONS_BUDGET_DO) return { ok: true };
  try {
    const stub = env.SESSIONS_BUDGET_DO.get(env.SESSIONS_BUDGET_DO.idFromName('global-v1'));
    const res = await stub.fetch('https://budget.internal/reserve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ bytes, ttlDays, idempotencyKey }),
    });
    if (res.status === 429) {
      return {
        ok: false,
        response: jsonResponse(
          {
            ok: false,
            code: 'DAILY_QUOTA_EXCEEDED',
            error: 'Daily cloud storage budget reached — please use Download .json or GitHub Gist.',
          },
          429,
          { 'Retry-After': '3600' },
        ),
      };
    }
    if (!res.ok) {
      return {
        ok: false,
        response: jsonResponse(
          { ok: false, code: 'BUDGET_UNAVAILABLE', error: 'Cloud storage quota service unavailable.' },
          503,
        ),
      };
    }
    const data = (await res.json().catch(() => ({}))) as { reservationId?: string };
    return { ok: true, reservationId: data.reservationId };
  } catch {
    return {
      ok: false,
      response: jsonResponse(
        { ok: false, code: 'BUDGET_UNAVAILABLE', error: 'Cloud storage quota service unavailable.' },
        503,
      ),
    };
  }
}

async function refundBudgetIfBound(
  env: SessionApiEnv,
  bytes: number,
  reservationId?: string,
): Promise<void> {
  if (!env.SESSIONS_BUDGET_DO) return;
  try {
    const stub = env.SESSIONS_BUDGET_DO.get(env.SESSIONS_BUDGET_DO.idFromName('global-v1'));
    await stub.fetch('https://budget.internal/refund', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ bytes, reservationId }),
    });
  } catch {
    /* best effort refund */
  }
}

function generateDeleteToken(): string {
  const bytes = new Uint8Array(32);
  globalThis.crypto.getRandomValues(bytes);
  return bytesToBase64Url(bytes);
}

async function handleCreateSession(
  request: Request,
  url: URL,
  env: SessionApiEnv,
  fetchImpl: typeof fetch,
): Promise<Response> {
  if ((env.SESSIONS_WRITE_DISABLED ?? '').trim() === '1') {
    return jsonResponse(
      {
        ok: false,
        code: 'SESSIONS_WRITE_DISABLED',
        error: 'Cloud snapshot uploads are temporarily paused — use Download .json or GitHub Gist.',
      },
      503,
    );
  }

  const originErr = checkSameOriginWriteHeaders(request, url);
  if (originErr) return originErr;

  const rawCt = (request.headers.get('content-type') ?? '').split(';')[0].trim().toLowerCase();
  if (rawCt !== 'application/octet-stream') {
    return jsonResponse(
      { ok: false, code: 'UNSUPPORTED_MEDIA_TYPE', error: 'Expected Content-Type: application/octet-stream.' },
      415,
    );
  }

  const rawTtl = (request.headers.get('x-session-ttl') ?? String(DEFAULT_SESSION_TTL_DAYS)).trim();
  if (!/^(?:7|30|90)$/.test(rawTtl)) {
    return jsonResponse(
      { ok: false, code: 'INVALID_TTL', error: 'X-Session-TTL must be 7, 30, or 90 days.' },
      400,
    );
  }
  const ttlDays = Number(rawTtl) as SessionTtlDays;

  const claimedSha256 = (request.headers.get('x-content-sha256') ?? '').trim().toLowerCase();
  if (!SHA256_HEX_RE.test(claimedSha256)) {
    return jsonResponse(
      { ok: false, code: 'MISSING_DIGEST', error: 'Valid 64-hex X-Content-SHA256 header is required.' },
      400,
    );
  }

  const clHeader = request.headers.get('content-length');
  if (clHeader !== null) {
    const cl = Number(clHeader);
    if (!Number.isFinite(cl) || cl <= 0) {
      return jsonResponse({ ok: false, code: 'EMPTY_BODY', error: 'Request body is empty.' }, 400);
    }
    if (cl > MAX_SESSION_UPLOAD_BYTES) {
      return jsonResponse(
        {
          ok: false,
          code: 'PAYLOAD_TOO_LARGE',
          error: `Payload exceeds maximum size (${MAX_SESSION_UPLOAD_BYTES} bytes).`,
        },
        413,
      );
    }
  }

  if (!env.SESSIONS_R2) {
    return jsonResponse(
      {
        ok: false,
        code: 'R2_NOT_BOUND',
        error: 'Cloud session storage is not bound on this host — use Download .json or GitHub Gist.',
      },
      503,
    );
  }

  const hmacSecret = resolveHmacSecret(env);
  if (!hmacSecret) {
    return jsonResponse(
      {
        ok: false,
        code: 'SESSIONS_MISCONFIGURED',
        error: 'Cloud session signing secret is not configured on this host.',
      },
      503,
    );
  }

  const clientIp = (request.headers.get('cf-connecting-ip') ?? '').trim();
  const turnstileSecret = (env.SESSIONS_TURNSTILE_SECRET ?? '').trim();
  if (turnstileSecret) {
    const token = (request.headers.get('x-turnstile-token') ?? '').trim();
    const ok = await verifyTurnstileToken(turnstileSecret, token, url.hostname, clientIp, fetchImpl);
    if (!ok) {
      return jsonResponse(
        { ok: false, code: 'TURNSTILE_FAILED', error: 'Bot verification failed — please try again.' },
        403,
      );
    }
  }

  const nowMs = Date.now();
  if (clientIp) {
    const allowed = await checkIsolateUploadRateLimit(clientIp, nowMs);
    if (!allowed) {
      return jsonResponse(
        {
          ok: false,
          code: 'RATE_LIMITED',
          error: 'Too many uploads in a short window — please wait a few minutes or download .json.',
        },
        429,
        { 'Retry-After': '60' },
      );
    }
  }

  const bodyRes = await readBoundedRequestBody(request, MAX_SESSION_UPLOAD_BYTES);
  if (!bodyRes.ok) return bodyRes.response;

  const bytes = bodyRes.bytes;
  if (!hasDne1Magic(bytes)) {
    return jsonResponse(
      {
        ok: false,
        code: 'INVALID_ENVELOPE',
        error: 'Payload must be an encrypted DNE1 cloud session blob.',
      },
      400,
    );
  }

  const idempotencyKey = (request.headers.get('idempotency-key') ?? '').trim().slice(0, 128);
  const budgetRes = await reserveBudgetIfBound(env, bytes.byteLength, ttlDays, idempotencyKey);
  if (!budgetRes.ok) return budgetRes.response;

  const id = await mintSignedSessionId(ttlDays, hmacSecret);
  const r2Key = `anon/${ttlDays}d/${id}`;
  const deleteToken = generateDeleteToken();
  const deleteTokenHash = await sha256Hex(deleteToken);
  const createdAt = new Date(nowMs).toISOString();
  const expiresAt = new Date(nowMs + ttlDays * 24 * 60 * 60 * 1000).toISOString();

  try {
    const written = await env.SESSIONS_R2.put(r2Key, bytes, {
      sha256: claimedSha256,
      onlyIf: { etagDoesNotMatch: '*' },
      httpMetadata: {
        contentType: 'application/octet-stream',
      },
      customMetadata: {
        schema: SESSION_SCHEMA_META,
        digest: `sha256-${claimedSha256}`,
        actor: 'anon',
        provenance: 'claim',
        enc: SESSION_ENC_META,
        ttl_days: String(ttlDays),
        created_at: createdAt,
        expires_at: expiresAt,
        del: deleteTokenHash,
      },
    });
    if (!written) {
      await refundBudgetIfBound(env, bytes.byteLength, budgetRes.reservationId);
      return jsonResponse(
        { ok: false, code: 'CONFLICT', error: 'Session storage collision — please retry.' },
        409,
      );
    }
  } catch (err) {
    await refundBudgetIfBound(env, bytes.byteLength, budgetRes.reservationId);
    const msg = err instanceof Error ? err.message : String(err);
    if (/checksum|sha-?256|digest|mismatch/i.test(msg)) {
      return jsonResponse(
        { ok: false, code: 'DIGEST_MISMATCH', error: 'Uploaded ciphertext did not match X-Content-SHA256.' },
        400,
      );
    }
    return jsonResponse(
      { ok: false, code: 'STORAGE_ERROR', error: 'Failed to persist encrypted snapshot to R2.' },
      502,
    );
  }

  return jsonResponse(
    {
      ok: true,
      id,
      ttlDays,
      bytes: bytes.byteLength,
      createdAt,
      expiresAt,
      digest: `sha256-${claimedSha256}`,
      enc: SESSION_ENC_META,
      deleteToken,
    },
    201,
  );
}

async function handleGetSession(
  id: string,
  env: SessionApiEnv,
  nowMs = Date.now(),
): Promise<Response> {
  if (!env.SESSIONS_R2) {
    return jsonResponse(
      { ok: false, code: 'R2_NOT_BOUND', error: 'Cloud session storage is not bound on this host.' },
      503,
    );
  }
  const hmacSecret = resolveHmacSecret(env);
  if (!hmacSecret) {
    return jsonResponse(
      { ok: false, code: 'SESSIONS_MISCONFIGURED', error: 'Cloud session signing secret is not configured.' },
      503,
    );
  }

  // Verify HMAC BEFORE touching R2 -> 0 Class B reads for forged IDs or scanner probes
  const verified = await verifySignedSessionId(id, hmacSecret);
  if (!verified.ok) {
    return jsonResponse({ ok: false, code: 'NOT_FOUND', error: 'Cloud snapshot not found.' }, 404);
  }

  const obj = await env.SESSIONS_R2.get(verified.r2Key);
  if (!obj) {
    return jsonResponse({ ok: false, code: 'NOT_FOUND', error: 'Cloud snapshot not found.' }, 404);
  }

  const expiresAt = obj.customMetadata?.expires_at ?? '';
  if (expiresAt) {
    const expMs = Date.parse(expiresAt);
    if (Number.isFinite(expMs) && nowMs >= expMs) {
      return jsonResponse(
        { ok: false, code: 'EXPIRED', error: 'This cloud snapshot has expired.' },
        410,
      );
    }
  }

  const headers: Record<string, string> = {
    ...BASE_SECURITY_HEADERS,
    'Content-Type': 'application/octet-stream',
    'Content-Disposition': 'attachment; filename="denovo-session.bin"',
    'Content-Security-Policy': "default-src 'none'; sandbox; frame-ancestors 'none'",
    'Cache-Control': 'private, no-store',
    'X-Session-Enc': SESSION_ENC_META,
    'X-Session-Provenance': obj.customMetadata?.provenance === 'fact' ? 'fact' : 'claim',
  };
  if (expiresAt) {
    headers['X-Session-Expires-At'] = expiresAt;
  }
  if (Number.isFinite(obj.size) && obj.size >= 0) {
    headers['Content-Length'] = String(obj.size);
  }

  return new Response(obj.body, { status: 200, headers });
}

async function handleDeleteSession(
  request: Request,
  url: URL,
  id: string,
  env: SessionApiEnv,
): Promise<Response> {
  const originErr = checkSameOriginWriteHeaders(request, url);
  if (originErr) return originErr;

  if (!env.SESSIONS_R2) {
    return jsonResponse(
      { ok: false, code: 'R2_NOT_BOUND', error: 'Cloud session storage is not bound on this host.' },
      503,
    );
  }
  const hmacSecret = resolveHmacSecret(env);
  if (!hmacSecret) {
    return jsonResponse(
      { ok: false, code: 'SESSIONS_MISCONFIGURED', error: 'Cloud session signing secret is not configured.' },
      503,
    );
  }

  const verified = await verifySignedSessionId(id, hmacSecret);
  if (!verified.ok) {
    return jsonResponse({ ok: false, code: 'NOT_FOUND', error: 'Cloud snapshot not found.' }, 404);
  }

  const authHeader = request.headers.get('authorization') ?? '';
  const match = /^Bearer\s+(.+)$/i.exec(authHeader.trim());
  const providedToken = match?.[1]?.trim() ?? '';
  if (!providedToken) {
    return jsonResponse(
      { ok: false, code: 'UNAUTHORIZED', error: 'Missing Authorization: Bearer delete token.' },
      401,
    );
  }

  const adminToken = (env.SESSIONS_ADMIN_TOKEN ?? '').trim();
  const isAdmin = adminToken ? await constantTimeStringEquals(providedToken, adminToken) : false;

  const head = await env.SESSIONS_R2.head(verified.r2Key);
  if (!head) {
    return jsonResponse({ ok: false, code: 'NOT_FOUND', error: 'Cloud snapshot not found.' }, 404);
  }

  if (!isAdmin) {
    const storedHash = (head.customMetadata?.del ?? '').trim().toLowerCase();
    const providedHash = await sha256Hex(providedToken);
    if (!storedHash || !(await constantTimeStringEquals(providedHash, storedHash))) {
      return jsonResponse({ ok: false, code: 'FORBIDDEN', error: 'Invalid delete token.' }, 403);
    }
  }

  await env.SESSIONS_R2.delete(verified.r2Key);
  return jsonResponse({ ok: true, deleted: true, id }, 200);
}

/**
 * Main router for `/api/sessions`, `/api/sessions/:id`, and reserved `/api/campaigns/*`.
 */
export async function handleSessionApiRequest(
  request: Request,
  env: SessionApiEnv,
  opts?: { fetchImpl?: typeof fetch; nowMs?: number },
): Promise<Response> {
  const url = new URL(request.url);

  // Reserved seam for future authenticated Agentic Swarm Sandbox campaigns
  if (url.pathname === '/api/campaigns' || url.pathname.startsWith('/api/campaigns/')) {
    return jsonResponse(
      {
        ok: false,
        code: 'CAMPAIGNS_AUTH_REQUIRED',
        error: 'Swarm campaign endpoints require authenticated campaign runner credentials.',
      },
      401,
    );
  }

  if (!isAllowedHost(url, env)) {
    return jsonResponse(
      {
        ok: false,
        code: 'FORBIDDEN_HOST',
        error: 'Cloud session API is restricted to the canonical production hostname.',
      },
      403,
    );
  }

  // Exact match `/api/sessions`
  if (url.pathname === '/api/sessions') {
    if (request.method === 'POST') {
      return handleCreateSession(request, url, env, opts?.fetchImpl ?? fetch);
    }
    return jsonResponse(
      { ok: false, code: 'METHOD_NOT_ALLOWED', error: 'Method not allowed. Use POST.' },
      405,
      { Allow: 'POST' },
    );
  }

  // Strict anchored match `/api/sessions/<32-char-id>` (blocks `/api/sessions/<id>/evil.css` cache deception)
  const idMatch = /^\/api\/sessions\/([A-Za-z0-9_-]{32})$/.exec(url.pathname);
  if (idMatch) {
    const id = idMatch[1];
    if (request.method === 'GET') {
      return handleGetSession(id, env, opts?.nowMs);
    }
    if (request.method === 'DELETE') {
      return handleDeleteSession(request, url, id, env);
    }
    return jsonResponse(
      { ok: false, code: 'METHOD_NOT_ALLOWED', error: 'Method not allowed. Use GET or DELETE.' },
      405,
      { Allow: 'GET, DELETE' },
    );
  }

  // Any other `/api/sessions/...` path (invalid ID length/chars, extra path segments) -> 404 with 0 R2 reads
  return jsonResponse({ ok: false, code: 'NOT_FOUND', error: 'Cloud snapshot not found.' }, 404);
}

/**
 * Faithful in-memory `CfR2Bucket` double for Vitest and local `vite dev`.
 * Enforces `sha256` verification, `onlyIf.etagDoesNotMatch: '*'`, and tracks R2 op counts.
 */
export function createMemoryR2Bucket(): CfR2Bucket & {
  objects: Map<
    string,
    {
      bytes: Uint8Array;
      etag: string;
      uploaded: Date;
      httpMetadata?: Record<string, string | undefined>;
      customMetadata?: Record<string, string>;
    }
  >;
  stats: { puts: number; gets: number; heads: number; deletes: number };
} {
  const objects = new Map<
    string,
    {
      bytes: Uint8Array;
      etag: string;
      uploaded: Date;
      httpMetadata?: Record<string, string | undefined>;
      customMetadata?: Record<string, string>;
    }
  >();
  const stats = { puts: 0, gets: 0, heads: 0, deletes: 0 };

  async function toBytes(
    value: ArrayBuffer | ArrayBufferView | ReadableStream<Uint8Array> | string,
  ): Promise<Uint8Array> {
    if (typeof value === 'string') return new TextEncoder().encode(value);
    if (value instanceof ArrayBuffer) return new Uint8Array(value.slice(0));
    if (ArrayBuffer.isView(value)) {
      return new Uint8Array(value.buffer.slice(value.byteOffset, value.byteOffset + value.byteLength));
    }
    const reader = value.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    try {
      while (true) {
        const { done, value: chunk } = await reader.read();
        if (done) break;
        if (chunk) {
          chunks.push(chunk);
          total += chunk.byteLength;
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

  return {
    objects,
    stats,
    async put(key, value, options) {
      stats.puts += 1;
      if (options?.onlyIf?.etagDoesNotMatch === '*' && objects.has(key)) {
        return null;
      }
      const bytes = await toBytes(value);
      const actualSha = await sha256Hex(bytes);
      if (options?.sha256) {
        const expected =
          typeof options.sha256 === 'string'
            ? options.sha256.toLowerCase()
            : Array.from(new Uint8Array(options.sha256), (b) => b.toString(16).padStart(2, '0')).join('');
        if (expected !== actualSha) {
          throw new Error('R2 put failed: SHA-256 checksum mismatch.');
        }
      }
      const uploaded = new Date();
      const entry = {
        bytes,
        etag: actualSha.slice(0, 32),
        uploaded,
        httpMetadata: options?.httpMetadata,
        customMetadata: options?.customMetadata ? { ...options.customMetadata } : undefined,
      };
      objects.set(key, entry);
      return {
        key,
        size: bytes.byteLength,
        etag: entry.etag,
        uploaded,
        httpMetadata: entry.httpMetadata,
        customMetadata: entry.customMetadata,
      };
    },
    async get(key) {
      stats.gets += 1;
      const entry = objects.get(key);
      if (!entry) return null;
      const copy = new Uint8Array(entry.bytes);
      return {
        key,
        size: copy.byteLength,
        etag: entry.etag,
        uploaded: entry.uploaded,
        httpMetadata: entry.httpMetadata,
        customMetadata: entry.customMetadata ? { ...entry.customMetadata } : undefined,
        body: new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(copy);
            controller.close();
          },
        }),
        async arrayBuffer() {
          return copy.buffer.slice(copy.byteOffset, copy.byteOffset + copy.byteLength);
        },
      };
    },
    async head(key) {
      stats.heads += 1;
      const entry = objects.get(key);
      if (!entry) return null;
      return {
        key,
        size: entry.bytes.byteLength,
        etag: entry.etag,
        uploaded: entry.uploaded,
        httpMetadata: entry.httpMetadata,
        customMetadata: entry.customMetadata ? { ...entry.customMetadata } : undefined,
      };
    },
    async delete(key) {
      stats.deletes += 1;
      if (Array.isArray(key)) {
        for (const k of key) objects.delete(k);
      } else {
        objects.delete(key);
      }
    },
  };
}
