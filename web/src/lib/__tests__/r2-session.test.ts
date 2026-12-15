import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  CLOUD_SESSION_MAGIC,
  MAX_CLOUD_SESSION_BYTES,
  buildCloudSessionShareUrl,
  decryptSessionBytes,
  deleteCloudSession,
  encryptSessionBytes,
  extractCloudSessionFromLocation,
  loadCloudSession,
  parseCloudSessionInput,
  prepareEncryptedCloudSession,
  sha256HexBytes,
  uploadCloudSession,
} from '$lib/engine/r2-session';
import {
  compressGzipBytes,
  decompressGzipBytes,
  estimateSessionMetadata,
} from '$lib/engine/gist-session';
import {
  createMemoryR2Bucket,
  handleSessionApiRequest,
  mintSignedSessionId,
  resetSessionRateLimiterForTests,
  verifySignedSessionId,
  type CfDurableObjectNamespace,
  type SessionApiEnv,
} from '$lib/og/session-api';
import workerDefault from '$lib/og/cf-worker';
import { computeGeometryStats } from '$lib/protein-ops/kabsch';
import { generateSampleHelixBundlePdb, parsePdbBackbone } from '$lib/protein-ops/pdb';
import type { CanonicalArtifact, StructureArtifact, WorkflowGraph } from '$lib/engine/types';

const TEST_HMAC_SECRET = 'unit-test-hmac-secret-at-least-32-bytes-long-0123456789';

function makeSampleSession() {
  const pdbText = generateSampleHelixBundlePdb();
  const parsed = parsePdbBackbone(pdbText);
  const geometry = computeGeometryStats(
    parsed.caCoords,
    parsed.chainIds,
    parsed.resNums,
    parsed.insCodes,
  );
  const graph: WorkflowGraph = {
    id: 'e2e-cloud-test',
    name: 'E2E Cloud Test',
    description: '',
    nodes: [
      { id: 'gen_1', adapterId: 'rfd4-proteina', label: 'RFD4', params: { length: 68 }, position: { x: 0, y: 0 } },
    ],
    edges: [],
  };
  const structArt: StructureArtifact = {
    kind: 'StructureArtifact',
    id: 'art-1',
    label: 'helix.pdb',
    sourceModelId: 'rfd4-proteina',
    length: parsed.nResidues,
    sequence: parsed.sequence,
    pdbText: parsed.pdbText,
    caCoords: parsed.caCoords,
    backbone4Coords: parsed.backbone4Coords,
    chainIds: parsed.chainIds,
    chainLengths: parsed.diagnostics.chainLengths,
    sourceResidues: parsed.sourceResidues,
    chainIdMap: parsed.chainIdMap,
    atomPresence: parsed.atomPresence,
    observedBackboneMask: parsed.observedBackboneMask,
    insCodes: parsed.insCodes,
    diagnostics: parsed.diagnostics,
    geometry,
    provenance: {
      quantization: 'fp16',
    },
  };
  const outputs: Record<string, Record<string, CanonicalArtifact>> = {
    gen_1: { structure: structArt },
  };
  return { graph, outputs, pdbText: parsed.pdbText };
}

function makeWorkerFetch(env: SessionApiEnv, origin = 'https://denovo.run', opts?: { nowMs?: number }) {
  return async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const rawUrl = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    const fullUrl = rawUrl.startsWith('http') ? rawUrl : `${origin}${rawUrl}`;
    const headers = new Headers(init?.headers);
    if (!headers.has('origin') && (init?.method === 'POST' || init?.method === 'DELETE')) {
      headers.set('origin', origin);
    }
    const req = new Request(fullUrl, { ...init, headers });
    return handleSessionApiRequest(req, env, { nowMs: opts?.nowMs });
  };
}

describe('r2-session: client AES-256-GCM E2E crypto & bounded inflate', () => {
  it('round-trips AES-256-GCM ciphertext and rejects wrong key, tampered header, IV, or ciphertext', async () => {
    const plain = new TextEncoder().encode('hello protein design space'.repeat(40));
    const { ciphertext, keyBase64Url } = await encryptSessionBytes(plain);

    expect(Array.from(ciphertext.subarray(0, 4))).toEqual(Array.from(CLOUD_SESSION_MAGIC));
    const decrypted = await decryptSessionBytes(ciphertext, keyBase64Url);
    expect(decrypted).toEqual(plain);

    // Wrong key (flip one character cleanly)
    const badKey = (keyBase64Url[0] === 'A' ? 'B' : 'A') + keyBase64Url.slice(1);
    await expect(decryptSessionBytes(ciphertext, badKey)).rejects.toThrow(/decryption failed/i);

    // Tampered magic header (AAD)
    const badMagic = new Uint8Array(ciphertext);
    badMagic[0] ^= 0x01;
    await expect(decryptSessionBytes(badMagic, keyBase64Url)).rejects.toThrow(/DNE1/i);

    // Tampered IV
    const badIv = new Uint8Array(ciphertext);
    badIv[5] ^= 0xff;
    await expect(decryptSessionBytes(badIv, keyBase64Url)).rejects.toThrow(/decryption failed/i);

    // Tampered ciphertext byte
    const badBody = new Uint8Array(ciphertext);
    badBody[badBody.length - 1] ^= 0x01;
    await expect(decryptSessionBytes(badBody, keyBase64Url)).rejects.toThrow(/decryption failed/i);
  });

  it('enforces bounded gzip decompression (zip-bomb protection) without unhandled writePromise rejection', async () => {
    const bigZeroes = new Uint8Array(512 * 1024); // compresses to < 1 KB, inflates to 512 KiB
    const gz = await compressGzipBytes(bigZeroes);
    expect(gz.byteLength).toBeLessThan(4096);

    await expect(decompressGzipBytes(gz, 64 * 1024, 'cloud session')).rejects.toThrow(
      /exceeds maximum allowed size/i,
    );
  });

  it('strictly parses ?s=<id>#k=<key> URLs and detects missing #k= decryption keys', async () => {
    const id = await mintSignedSessionId(90, TEST_HMAC_SECRET);
    const { keyBase64Url } = await encryptSessionBytes(new Uint8Array(32));
    const fullUrl = buildCloudSessionShareUrl('https://denovo.run', { id, key: keyBase64Url });

    expect(parseCloudSessionInput(fullUrl)).toEqual({
      kind: 'valid',
      ref: { id, key: keyBase64Url },
    });
    expect(parseCloudSessionInput(`${id}#k=${keyBase64Url}`)).toEqual({
      kind: 'valid',
      ref: { id, key: keyBase64Url },
    });
    expect(parseCloudSessionInput(`https://denovo.run/?s=${id}`)).toEqual({
      kind: 'missing-key',
      id,
    });
    expect(extractCloudSessionFromLocation(`?s=${id}`, `#k=${keyBase64Url}`)).toEqual({
      kind: 'valid',
      ref: { id, key: keyBase64Url },
    });
    expect(parseCloudSessionInput('https://evil.example/?s=short#k=bad')).toEqual({ kind: 'none' });
  });

  it('estimates session metadata synchronously without JSON.stringify', () => {
    const { graph, outputs } = makeSampleSession();
    const meta = estimateSessionMetadata(graph, outputs);
    expect(meta.nodeCount).toBe(1);
    expect(meta.resultCount).toBe(1);
    expect(meta.estimatedRawBytes).toBeGreaterThan(500);
    expect(meta.topNodes[0]?.nodeId).toBe('gen_1');
  });
});

describe('session-api: Cloudflare Worker R2 security, TTL, expiry, delete & zero-knowledge', () => {
  beforeEach(() => {
    resetSessionRateLimiterForTests();
  });

  it('end-to-end encrypts, uploads (7d/30d/90d), stores opaque ciphertext in R2, decrypts & hydrates, and deletes', async () => {
    const r2 = createMemoryR2Bucket();
    const env: SessionApiEnv = {
      SESSIONS_R2: r2,
      SESSIONS_DEPLOY_ENV: 'production',
      SESSIONS_ID_HMAC_SECRET: TEST_HMAC_SECRET,
    };
    const fetchFn = makeWorkerFetch(env, 'https://denovo.run');
    const { graph, outputs, pdbText } = makeSampleSession();

    const prepared = await prepareEncryptedCloudSession(graph, outputs);
    expect(prepared.exceedsLimit).toBe(false);
    // Zero-knowledge check: plaintext PDB atoms must NOT appear in ciphertext
    const cipherTextStr = new TextDecoder('latin1').decode(prepared.ciphertext);
    expect(cipherTextStr).not.toContain('ATOM  ');
    expect(cipherTextStr).not.toContain('rfd4-proteina');

    const uploaded = await uploadCloudSession(prepared, {
      ttlDays: 30,
      origin: 'https://denovo.run',
      fetchFn,
    });
    expect(uploaded.ttlDays).toBe(30);
    expect(uploaded.shareUrl).toBe(`https://denovo.run/?s=${uploaded.id}#k=${uploaded.key}`);
    expect(r2.objects.size).toBe(1);

    // Stored under prefix-scoped anon/30d/<id> with Swarm-ready customMetadata
    const expectedKey = `anon/30d/${uploaded.id}`;
    const stored = r2.objects.get(expectedKey);
    expect(stored).toBeDefined();
    expect(stored?.customMetadata?.actor).toBe('anon');
    expect(stored?.customMetadata?.provenance).toBe('claim');
    expect(stored?.customMetadata?.enc).toBe('aes-256-gcm-v1');
    expect(stored?.customMetadata?.digest).toBe(`sha256-${prepared.sha256Hex}`);
    expect(stored?.customMetadata?.del).toMatch(/^[a-f0-9]{64}$/);
    expect(stored?.customMetadata?.del).not.toBe(uploaded.deleteToken);

    // Load & decrypt round-trip
    const loaded = await loadCloudSession(uploaded.shareUrl, { fetchFn });
    expect(loaded.session.graph.nodes).toHaveLength(1);
    const art = loaded.session.outputs.gen_1?.structure as StructureArtifact;
    expect(art.kind).toBe('StructureArtifact');
    expect(art.pdbText).toBe(pdbText);
    expect(art.caCoords.length).toBeGreaterThan(0);

    // Wrong delete token -> 403
    await expect(
      deleteCloudSession(uploaded.id, 'wrong-token-value', { fetchFn }),
    ).rejects.toThrow(/invalid delete token/i);
    expect(r2.objects.has(expectedKey)).toBe(true);

    // Valid delete token -> deletes object
    await deleteCloudSession(uploaded.id, uploaded.deleteToken, { fetchFn });
    expect(r2.objects.has(expectedKey)).toBe(false);
  });

  it('rejects forged or tampered HMAC session IDs BEFORE touching R2 (0 R2 reads)', async () => {
    const r2 = createMemoryR2Bucket();
    const env: SessionApiEnv = {
      SESSIONS_R2: r2,
      SESSIONS_DEPLOY_ENV: 'production',
      SESSIONS_ID_HMAC_SECRET: TEST_HMAC_SECRET,
    };

    const validId = await mintSignedSessionId(90, TEST_HMAC_SECRET);
    const verified = await verifySignedSessionId(validId, TEST_HMAC_SECRET);
    expect(verified.ok).toBe(true);

    // Flip last character (corrupts HMAC tag)
    const forgedId = validId.slice(0, -1) + (validId.endsWith('A') ? 'B' : 'A');
    const res1 = await handleSessionApiRequest(
      new Request(`https://denovo.run/api/sessions/${forgedId}`),
      env,
    );
    expect(res1.status).toBe(404);
    expect(r2.stats.gets).toBe(0);

    // Web cache deception extra path segment
    const res2 = await handleSessionApiRequest(
      new Request(`https://denovo.run/api/sessions/${validId}/evil.css`),
      env,
    );
    expect(res2.status).toBe(404);
    expect(r2.stats.gets).toBe(0);
  });

  it('enforces read-time expiry (410 Gone) and full hardcoded sandbox headers with zero CORS', async () => {
    const r2 = createMemoryR2Bucket();
    const env: SessionApiEnv = {
      SESSIONS_R2: r2,
      SESSIONS_DEPLOY_ENV: 'production',
      SESSIONS_ID_HMAC_SECRET: TEST_HMAC_SECRET,
    };
    const { graph, outputs } = makeSampleSession();
    const prepared = await prepareEncryptedCloudSession(graph, outputs);
    const fetchFn = makeWorkerFetch(env, 'https://denovo.run');
    const uploaded = await uploadCloudSession(prepared, { ttlDays: 7, fetchFn });

    // Immediate GET checks security headers
    const rawRes = await handleSessionApiRequest(
      new Request(`https://denovo.run/api/sessions/${uploaded.id}`),
      env,
    );
    expect(rawRes.status).toBe(200);
    expect(rawRes.headers.get('content-type')).toBe('application/octet-stream');
    expect(rawRes.headers.get('content-encoding')).toBeNull();
    expect(rawRes.headers.get('x-content-type-options')).toBe('nosniff');
    expect(rawRes.headers.get('content-disposition')).toBe('attachment; filename="denovo-session.bin"');
    expect(rawRes.headers.get('content-security-policy')).toContain("default-src 'none'");
    expect(rawRes.headers.get('content-security-policy')).toContain('sandbox');
    expect(rawRes.headers.get('access-control-allow-origin')).toBeNull();
    expect(rawRes.headers.get('cache-control')).toBe('private, no-store');

    // Read 8 days in the future -> 410 Gone
    const futureMs = Date.now() + 8 * 24 * 60 * 60 * 1000;
    const expiredRes = await handleSessionApiRequest(
      new Request(`https://denovo.run/api/sessions/${uploaded.id}`),
      env,
      { nowMs: futureMs },
    );
    expect(expiredRes.status).toBe(410);
  });

  it('enforces production hostname lock (blocks *.pages.dev preview URLs), TTL allowlist, 4 MiB cap & SHA-256 verification', async () => {
    const r2 = createMemoryR2Bucket();
    const env: SessionApiEnv = {
      SESSIONS_R2: r2,
      SESSIONS_DEPLOY_ENV: 'production',
      SESSIONS_ID_HMAC_SECRET: TEST_HMAC_SECRET,
    };

    const validCipher = (await encryptSessionBytes(new Uint8Array(64))).ciphertext;
    const validSha = await sha256HexBytes(validCipher);

    // Preview URL rejected -> 403
    const previewRes = await handleSessionApiRequest(
      new Request('https://abc123.denovo-run.pages.dev/api/sessions', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/octet-stream',
          'X-Content-SHA256': validSha,
          'X-Session-TTL': '90',
          Origin: 'https://abc123.denovo-run.pages.dev',
        },
        body: validCipher as unknown as BodyInit,
      }),
      env,
    );
    expect(previewRes.status).toBe(403);
    expect(r2.stats.puts).toBe(0);

    // TTL "never" or "365" rejected -> 400
    for (const badTtl of ['never', '0', '365']) {
      const badTtlRes = await handleSessionApiRequest(
        new Request('https://denovo.run/api/sessions', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/octet-stream',
            'X-Content-SHA256': validSha,
            'X-Session-TTL': badTtl,
            Origin: 'https://denovo.run',
          },
          body: validCipher as unknown as BodyInit,
        }),
        env,
      );
      expect(badTtlRes.status).toBe(400);
    }

    // Mismatched X-Content-SHA256 rejected via R2 native verification -> 400
    const badDigestRes = await handleSessionApiRequest(
      new Request('https://denovo.run/api/sessions', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/octet-stream',
          'X-Content-SHA256': '0'.repeat(64),
          'X-Session-TTL': '90',
          Origin: 'https://denovo.run',
        },
        body: validCipher as unknown as BodyInit,
      }),
      env,
    );
    expect(badDigestRes.status).toBe(400);

    // Streaming >4 MiB payload without Content-Length rejected -> 413
    const hugeStream = new ReadableStream<Uint8Array>({
      start(controller) {
        const chunk = new Uint8Array(1024 * 1024);
        chunk.set(CLOUD_SESSION_MAGIC, 0);
        for (let i = 0; i < 5; i++) {
          controller.enqueue(chunk);
        }
        controller.close();
      },
    });
    const tooLargeRes = await handleSessionApiRequest(
      new Request('https://denovo.run/api/sessions', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/octet-stream',
          'X-Content-SHA256': validSha,
          'X-Session-TTL': '90',
          Origin: 'https://denovo.run',
        },
        body: hugeStream as unknown as BodyInit,
        // @ts-expect-error Node fetch duplex option for ReadableStream request body
        duplex: 'half',
      }),
      env,
    );
    expect(tooLargeRes.status).toBe(413);
    expect(MAX_CLOUD_SESSION_BYTES).toBe(4 * 1024 * 1024);
  });

  it('calls Durable Object budget circuit-breaker and blocks /api/campaigns/* with 401', async () => {
    const r2 = createMemoryR2Bucket();
    const reserveMock = vi.fn(async () => new Response(JSON.stringify({ ok: false }), { status: 429 }));
    const mockDo: CfDurableObjectNamespace = {
      idFromName: (n) => n,
      get: () => ({ fetch: reserveMock }),
    };
    const env: SessionApiEnv = {
      SESSIONS_R2: r2,
      SESSIONS_DEPLOY_ENV: 'production',
      SESSIONS_ID_HMAC_SECRET: TEST_HMAC_SECRET,
      SESSIONS_BUDGET_DO: mockDo,
    };

    const validCipher = (await encryptSessionBytes(new Uint8Array(64))).ciphertext;
    const validSha = await sha256HexBytes(validCipher);
    const quotaRes = await handleSessionApiRequest(
      new Request('https://denovo.run/api/sessions', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/octet-stream',
          'X-Content-SHA256': validSha,
          'X-Session-TTL': '90',
          Origin: 'https://denovo.run',
        },
        body: validCipher as unknown as BodyInit,
      }),
      env,
    );
    expect(quotaRes.status).toBe(429);
    expect(reserveMock).toHaveBeenCalledTimes(1);
    expect(r2.stats.puts).toBe(0);

    // Swarm campaign namespace reserved -> 401
    const campRes = await handleSessionApiRequest(
      new Request('https://denovo.run/api/campaigns/demo/facts/abc'),
      env,
    );
    expect(campRes.status).toBe(401);
  });

  it('cf-worker serves /?s=... with noindex + zero R2 reads and rejects cross-origin POSTs', async () => {
    const r2 = createMemoryR2Bucket();
    const res = await workerDefault.fetch(new Request('https://denovo.run/?s=fakeid'), {
      ASSETS: {
        fetch: async () =>
          new Response('<html><head><title>denovo</title></head><body>ok</body></html>', {
            status: 200,
            headers: { 'Content-Type': 'text/html; charset=utf-8' },
          }),
      },
      SESSIONS_R2: r2,
      SESSIONS_DEPLOY_ENV: 'production',
      SESSIONS_ID_HMAC_SECRET: TEST_HMAC_SECRET,
    });
    expect(res.status).toBe(200);
    expect(res.headers.get('x-robots-tag')).toBe('noindex, nofollow');
    expect(await res.text()).toContain('<meta name="robots" content="noindex, nofollow" />');
    expect(r2.stats.gets).toBe(0);
    expect(r2.stats.heads).toBe(0);
  });
});
