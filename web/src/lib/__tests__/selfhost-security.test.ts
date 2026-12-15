import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { createRequire } from 'node:module';
import { decodeWireValue, encodeWireValue } from '$lib/engine/remote-codec';
import {
  COMPUTE_BACKEND_STORAGE_KEY,
  loadComputeBackendConfig,
  resolveNodeFoldLimitOptions,
  saveComputeBackendConfig,
  validateRemoteServerUrl,
  defaultComputeBackendConfig,
} from '$lib/engine/compute-backend';
import { ExecutionScheduler } from '$lib/engine/scheduler';
import { hydrateLegacyArtifactToEnvelope } from '$lib/kernel/artifacts';
import type { SequenceSet, WorkflowNode } from '$lib/engine/types';

async function loadSelfhostModule() {
  const serverPath = path.resolve(process.cwd(), '../server/selfhost-server.mjs');
  const req = createRequire(import.meta.url);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  return req(serverPath) as any;
}

function makeTempBuildDir() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'denovo-sec-test-'));
  const buildDir = path.join(root, 'build');
  const siblingSecret = path.join(root, 'build-secret');
  fs.mkdirSync(buildDir, { recursive: true });
  fs.mkdirSync(siblingSecret, { recursive: true });
  fs.writeFileSync(path.join(buildDir, 'index.html'), '<html>ok</html>');
  fs.writeFileSync(path.join(buildDir, 'runner.html'), '<html>runner</html>');
  fs.writeFileSync(path.join(siblingSecret, 'secret.txt'), 'TOP_SECRET');
  fs.symlinkSync(path.join(siblingSecret, 'secret.txt'), path.join(buildDir, 'escape-link.txt'));
  return { root, buildDir };
}

function rawHttpRequest(opts: {
  port: number;
  method?: string;
  path: string;
  headers?: Record<string, string>;
  body?: string;
}): Promise<{ status: number; headers: http.IncomingHttpHeaders; body: string }> {
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        host: '127.0.0.1',
        port: opts.port,
        method: opts.method ?? 'GET',
        path: opts.path,
        headers: opts.headers,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c) => chunks.push(Buffer.from(c)));
        res.on('end', () =>
          resolve({
            status: res.statusCode ?? 0,
            headers: res.headers,
            body: Buffer.concat(chunks).toString('utf8'),
          }),
        );
      },
    );
    req.on('error', reject);
    if (opts.body) req.write(opts.body);
    req.end();
  });
}

describe('Self-hosted WebGPU security hardening (Astra 6.2 audit gates)', () => {
  it('H1: refuses non-loopback bind without DENOVO_API_TOKEN', async () => {
    const { createSelfhostServer } = await loadSelfhostModule();
    const { root, buildDir } = makeTempBuildDir();
    try {
      expect(() =>
        createSelfhostServer({ host: '0.0.0.0', port: 0, buildDir, apiToken: '' }),
      ).toThrow(/Refusing to bind non-loopback/i);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('H1/H2/H3/H4/H5/M1/M2/M8/L1/L2: enforces auth, origin, static containment, queue caps, cancel ownership, and software-GPU policy over real HTTP', async () => {
    const { createSelfhostServer } = await loadSelfhostModule();
    const { root, buildDir } = makeTempBuildDir();
    const TOKEN = 'dnv_test_secret_token_987654321';

    let releaseJobA!: () => void;
    let activeJobCancelled = false;

    const inst = createSelfhostServer({
      host: '127.0.0.1',
      port: 0,
      buildDir,
      apiToken: TOKEN,
      allowedOrigins: 'https://denovo.run',
      maxQueueDepth: 1,
      maxBodyMB: 1,
      allowSoftwareGpu: false,
      hostGpuHw: { name: 'NVIDIA GeForce RTX 5090', shortName: 'RTX 5090', vramMB: 32607 },
    });

    const mockBridge = {
      getHealth: async () => ({
        ready: true,
        gpu: { vendor: 'nvidia', architecture: 'blackwell', description: 'nvidia (f16)', fallback: false },
        activeAdapter: null,
        error: null,
      }),
      runNode: async (jobId: string) => {
        activeJobCancelled = false;
        await new Promise<void>((r) => {
          releaseJobA = r;
        });
        if (activeJobCancelled) throw new Error('Workflow run cancelled');
        return { outputs: { ok: true, jobId }, elapsedMs: 12 };
      },
      cancel: async () => {
        activeJobCancelled = true;
        releaseJobA?.();
      },
      releaseGpu: async () => {},
    };
    inst.setRunnerBridge(mockBridge, await mockBridge.getHealth());

    await new Promise<void>((r) => inst.server.listen(0, '127.0.0.1', r));
    const addr = inst.server.address();
    const port = typeof addr === 'object' && addr ? addr.port : 0;

    try {
      // H1/L1: Auth & Origin admission
      const unauth = await rawHttpRequest({ port, path: '/api/health' });
      expect(unauth.status).toBe(401);

      const badToken = await rawHttpRequest({
        port,
        path: '/api/health',
        headers: { Authorization: 'Bearer wrong_token' },
      });
      expect(badToken.status).toBe(401);

      const badOrigin = await rawHttpRequest({
        port,
        path: '/api/health',
        headers: {
          Authorization: `Bearer ${TOKEN}`,
          Origin: 'https://evil.example',
        },
      });
      expect(badOrigin.status).toBe(403);

      const goodOrigin = await rawHttpRequest({
        port,
        path: '/api/health',
        headers: {
          Authorization: `Bearer ${TOKEN}`,
          Origin: 'https://denovo.run',
        },
      });
      expect(goodOrigin.status).toBe(200);
      expect(goodOrigin.headers['access-control-allow-origin']).toBe('https://denovo.run');
      expect(goodOrigin.headers['vary']).toContain('Origin');
      const healthJson = JSON.parse(goodOrigin.body);
      expect(healthJson.ok).toBe(true);
      expect(healthJson.gpu.shortName).toBe('RTX 5090');
      // M1: runningJobId must NEVER be disclosed in /api/health
      expect('runningJobId' in healthJson).toBe(false);

      // H1: Content-Type: application/json required on POST
      const badCt = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/release-gpu',
        headers: { Authorization: `Bearer ${TOKEN}`, 'Content-Type': 'text/plain' },
        body: '{}',
      });
      expect(badCt.status).toBe(415);

      // H2: Malformed URL encoding returns 400 and leaves server alive
      const badEnc = await rawHttpRequest({ port, path: '/%E0%A4%A' });
      expect(badEnc.status).toBe(400);

      // H3 & L2: Static containment blocks symlink escape & sibling prefix; sets security headers
      const symlinkEscape = await rawHttpRequest({ port, path: '/escape-link.txt' });
      expect(symlinkEscape.status).toBe(404);
      const siblingPrefix = await rawHttpRequest({ port, path: '/../build-secret/secret.txt' });
      expect(siblingPrefix.status).toBe(404);
      const runnerForwarded = await rawHttpRequest({
        port,
        path: '/runner',
        headers: { 'X-Forwarded-For': '100.100.100.100' },
      });
      expect(runnerForwarded.status).toBe(403);
      const indexResp = await rawHttpRequest({ port, path: '/' });
      expect(indexResp.status).toBe(200);
      expect(indexResp.headers['x-content-type-options']).toBe('nosniff');
      expect(indexResp.headers['x-frame-options']).toBe('DENY');

      // H4: Disallowed/unknown adapterId rejected with 400 before queueing
      const badAdapter = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/run-node',
        headers: { Authorization: `Bearer ${TOKEN}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ node: { adapterId: 'pdb-input', params: {} }, inputs: {} }),
      });
      expect(badAdapter.status).toBe(400);

      // H5: Oversized payload rejected with 413
      const tooBig = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/run-node',
        headers: { Authorization: `Bearer ${TOKEN}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          node: { adapterId: 'gnina', params: {} },
          inputs: { pad: 'x'.repeat(1_200_000) },
        }),
      });
      expect(tooBig.status).toBe(413);

      // M1 & M2 & H5: Two-client job lifecycle, queue cap (429), and owner-bound cancellation
      const clientA = await new Promise<{
        req: http.ClientRequest;
        started: { jobId: string; cancelToken: string };
        finished: Promise<string>;
      }>((resolve, reject) => {
        const req = http.request(
          {
            host: '127.0.0.1',
            port,
            method: 'POST',
            path: '/api/run-node',
            headers: {
              Authorization: `Bearer ${TOKEN}`,
              'Content-Type': 'application/json',
              Accept: 'text/event-stream',
            },
          },
          (res) => {
            let buf = '';
            let gotStarted = false;
            let resolveFinished!: (full: string) => void;
            const finished = new Promise<string>((r) => {
              resolveFinished = r;
            });
            res.on('data', (chunk) => {
              buf += chunk.toString('utf8');
              if (!gotStarted && buf.includes('event: started') && buf.includes('\n\n')) {
                const match = buf.match(/event: started\ndata: ([^\n]+)/);
                if (match) {
                  gotStarted = true;
                  resolve({ req, started: JSON.parse(match[1]), finished });
                }
              }
            });
            res.on('end', () => resolveFinished(buf));
          },
        );
        req.on('error', reject);
        req.write(JSON.stringify({ node: { id: 'g1', adapterId: 'gnina', params: {} }, inputs: {} }));
        req.end();
      });

      // Busy /api/release-gpu must return 409 Conflict (never 200 ok while a job holds the GPU)
      const busyRelease = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/release-gpu',
        headers: { Authorization: `Bearer ${TOKEN}`, 'Content-Type': 'application/json' },
        body: '{}',
      });
      expect(busyRelease.status).toBe(409);

      // Client B tries to cancel Client A's job with wrong cancelToken -> 403 Forbidden!
      const badCancel = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/cancel',
        headers: { Authorization: `Bearer ${TOKEN}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jobId: clientA.started.jobId, cancelToken: 'wrong-token' }),
      });
      expect(badCancel.status).toBe(403);

      // Client A cancels its own job with its server-issued cancelToken -> 200 & SSE ends cleanly (M2)
      const ownerCancel = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/cancel',
        headers: { Authorization: `Bearer ${TOKEN}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jobId: clientA.started.jobId,
          cancelToken: clientA.started.cancelToken,
        }),
      });
      expect(ownerCancel.status).toBe(200);
      const streamBody = await clientA.finished;
      expect(streamBody).toContain('Workflow run cancelled');

      // M8: Software-GPU fallback policy stays enforced even after raw health refresh
      inst.setRunnerBridge(
        {
          ...mockBridge,
          getHealth: async () => ({
            ready: true,
            gpu: { vendor: 'google', architecture: '', description: 'SwiftShader', fallback: true },
            activeAdapter: null,
            error: null,
          }),
        },
        {
          ready: true,
          gpu: { vendor: 'google', architecture: '', description: 'SwiftShader', fallback: true },
          activeAdapter: null,
          error: null,
        },
      );
      const swHealth = await rawHttpRequest({
        port,
        path: '/api/health',
        headers: { Authorization: `Bearer ${TOKEN}` },
      });
      expect(JSON.parse(swHealth.body).ok).toBe(false);
      expect(JSON.parse(swHealth.body).error).toMatch(/software WebGPU/i);

      // Crashed / unreachable runner must clear stale health and immediately return ok: false
      inst.setRunnerBridge(
        {
          ...mockBridge,
          getHealth: async () => {
            throw new Error('Target page, context or browser has been closed');
          },
        },
        {
          ready: true,
          gpu: { vendor: 'nvidia', architecture: 'blackwell', description: 'nvidia', fallback: false },
          activeAdapter: null,
          error: null,
        },
      );
      const crashedHealth = await rawHttpRequest({
        port,
        path: '/api/health',
        headers: { Authorization: `Bearer ${TOKEN}` },
      });
      expect(JSON.parse(crashedHealth.body).ok).toBe(false);
      expect(JSON.parse(crashedHealth.body).error).toMatch(/unreachable/i);

      // HttpOnly SameSite=Strict session cookie auth + logout + rate limiting
      const badAuth = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/auth',
        headers: { 'Content-Type': 'application/json', 'X-Forwarded-Proto': 'https' },
        body: JSON.stringify({ token: 'wrong_token' }),
      });
      expect(badAuth.status).toBe(401);

      const goodAuth = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/auth',
        headers: { 'Content-Type': 'application/json', 'X-Forwarded-Proto': 'https' },
        body: JSON.stringify({ token: TOKEN }),
      });
      expect(goodAuth.status).toBe(200);
      const setCookieRaw = Array.isArray(goodAuth.headers['set-cookie'])
        ? goodAuth.headers['set-cookie'][0]
        : String(goodAuth.headers['set-cookie'] ?? '');
      expect(setCookieRaw).toContain('denovo_session=');
      expect(setCookieRaw).toContain('HttpOnly');
      expect(setCookieRaw).toContain('SameSite=Strict');
      expect(setCookieRaw).toContain('Path=/api');
      expect(setCookieRaw).toContain('Secure');
      // Raw API token must NOT appear verbatim in the cookie value (HMAC-derived)
      expect(setCookieRaw).not.toContain(TOKEN);

      const cookiePair = setCookieRaw.split(';')[0];
      const cookieHealth = await rawHttpRequest({
        port,
        path: '/api/health',
        headers: { Cookie: cookiePair },
      });
      expect(cookieHealth.status).toBe(200);
      expect(JSON.parse(cookieHealth.body).authenticatedBy).toBe('cookie');

      const logoutResp = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/logout',
        headers: { 'Content-Type': 'application/json', Cookie: cookiePair },
        body: '{}',
      });
      expect(logoutResp.status).toBe(200);
      const clearCookie = Array.isArray(logoutResp.headers['set-cookie'])
        ? logoutResp.headers['set-cookie'][0]
        : String(logoutResp.headers['set-cookie'] ?? '');
      expect(clearCookie).toContain('Max-Age=0');

      // Rate-limit brute-force failures on /api/auth (>10/min -> 429)
      for (let i = 0; i < 10; i++) {
        const fail = await rawHttpRequest({
          port,
          method: 'POST',
          path: '/api/auth',
          headers: { 'Content-Type': 'application/json', 'X-Forwarded-For': '203.0.113.9' },
          body: JSON.stringify({ token: 'nope' }),
        });
        expect(fail.status).toBe(401);
      }
      const limited = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/auth',
        headers: { 'Content-Type': 'application/json', 'X-Forwarded-For': '203.0.113.9' },
        body: JSON.stringify({ token: TOKEN }),
      });
      expect(limited.status).toBe(429);
    } finally {
      await new Promise<void>((r) => inst.server.close(() => r()));
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('H4/H5/M3: rejects prototype pollution, unaligned TypedArrays, invalid host params, and >host-ceiling folds', async () => {
    // M3: remote-codec rejects __proto__ and inherited type-tag names
    const pollutedJson = JSON.parse('{"__proto__":{"polluted":true}}');
    expect(() => decodeWireValue(pollutedJson)).toThrow(/Forbidden property key/i);
    expect(() =>
      decodeWireValue({ __denovoTypedArray: 'Float32Array', b64: Buffer.from([1, 2, 3]).toString('base64') }),
    ).toThrow(/Invalid TypedArray byte length/i);
    // Inherited 'toString' must NOT be treated as a TypedArray constructor
    const spoofed = decodeWireValue<Record<string, unknown>>({ __denovoTypedArray: 'toString', b64: 'AAAA' });
    expect(spoofed.__denovoTypedArray).toBe('toString');

    // M3: kernel artifact hydration strips prototype keys
    const env = hydrateLegacyArtifactToEnvelope(
      JSON.parse('{"kind":"StructureArtifact","id":"s1","sourceModelId":"pdb-input","__proto__":{"x":1}}'),
    );
    expect(Object.prototype.hasOwnProperty.call(env.payload, '__proto__')).toBe(false);

    // H4: scheduler.runSingleGpuNode enforces server-owned maxFoldResidues on AF3!
    const scheduler = new ExecutionScheduler({ gpuIdleReleaseMs: 0 });
    const af3Node: WorkflowNode = {
      id: 'af3_1',
      adapterId: 'localfold-af2',
      params: { model: 'af3', msaMode: 'single' },
    };
    const bigSeq: SequenceSet = {
      kind: 'SequenceSet',
      id: 'big',
      parentStructureId: 'none',
      sourceModelId: 'sequence-input',
      candidates: [
        {
          id: 'huge_complex',
          sequence: 'A'.repeat(2500),
          score: null,
          globalScore: null,
          sourceModelId: 'sequence-input',
        },
      ],
    };
    await expect(
      scheduler.runSingleGpuNode(af3Node, { sequences: bigSeq }, () => {}, undefined, 2048),
    ).rejects.toThrow(/2048 residues/);

    // H4: Client ceiling on Host GPU clamps to min(userOverride, hostMax)
    const clamped = resolveNodeFoldLimitOptions(
      af3Node,
      { ...defaultComputeBackendConfig(), mode: 'remote', maxFoldResidues: 4096 },
      { ok: true, maxFoldResidues: 1024 },
    );
    expect(clamped.maxFoldResidues).toBe(1024);
  });

  it('H7/M5: validates HTTPS outside loopback, rejects URL credentials, and never persists apiToken in localStorage', () => {
    expect(validateRemoteServerUrl('http://127.0.0.1:8790').ok).toBe(true);
    expect(validateRemoteServerUrl('http://localhost:8790').ok).toBe(true);
    expect(validateRemoteServerUrl('https://gpu-box.example.ts.net:8790').ok).toBe(true);
    expect(validateRemoteServerUrl('http://100.64.0.10:8790').ok).toBe(false);
    expect(validateRemoteServerUrl('https://user:pass@gpu-box.example.ts.net:8790').ok).toBe(false);

    // M5: localStorage never stores apiToken and purges legacy saved tokens on load
    const mem = new Map<string, string>();
    const origLs = globalThis.localStorage;
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      value: {
        getItem: (k: string) => mem.get(k) ?? null,
        setItem: (k: string, v: string) => mem.set(k, v),
        removeItem: (k: string) => mem.delete(k),
      },
    });
    try {
      saveComputeBackendConfig({
        ...defaultComputeBackendConfig(),
        mode: 'remote',
        serverUrl: 'https://gpu-box.example.ts.net:8790',
        apiToken: 'dnv_super_secret',
      });
      expect(mem.get(COMPUTE_BACKEND_STORAGE_KEY)).not.toContain('dnv_super_secret');

      // Legacy entry containing apiToken gets purged on load
      mem.set(
        COMPUTE_BACKEND_STORAGE_KEY,
        JSON.stringify({ mode: 'remote', serverUrl: '', apiToken: 'legacy_secret' }),
      );
      const loaded = loadComputeBackendConfig();
      expect(loaded.apiToken).toBe('');
      expect(mem.get(COMPUTE_BACKEND_STORAGE_KEY)).not.toContain('legacy_secret');
    } finally {
      Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: origLs });
    }
  });

  it('blocks loopback DNS rebinding on tokenless servers, enforces nucleic/ligand fold tokens, and isolates downstream cross-backend memo', async () => {
    const { createSelfhostServer } = await loadSelfhostModule();
    const { root, buildDir } = makeTempBuildDir();
    const inst = createSelfhostServer({
      host: '127.0.0.1',
      port: 0,
      buildDir,
      apiToken: '',
    });
    await new Promise<void>((r) => inst.server.listen(0, '127.0.0.1', r));
    const addr = inst.server.address();
    const port = typeof addr === 'object' && addr ? addr.port : 0;
    try {
      // Tokenless loopback rejects non-loopback Host header (DNS rebinding defense)
      const rebind = await rawHttpRequest({
        port,
        path: '/api/health',
        headers: { Host: `evil.example:${port}`, Origin: `http://evil.example:${port}` },
      });
      expect(rebind.status).toBe(403);

      // Literal loopback Host + Origin succeeds
      const localOk = await rawHttpRequest({
        port,
        path: '/api/health',
        headers: { Host: `127.0.0.1:${port}`, Origin: `http://127.0.0.1:${port}` },
      });
      expect(localOk.status).toBe(200);
    } finally {
      await new Promise<void>((r) => inst.server.close(() => r()));
      fs.rmSync(root, { recursive: true, force: true });
    }

    // Protein + DNA total tokens enforced against maxFoldResidues ceiling
    const scheduler = new ExecutionScheduler({ gpuIdleReleaseMs: 0 });
    const af3DnaNode: WorkflowNode = {
      id: 'af3_dna',
      adapterId: 'localfold-af2',
      params: { model: 'af3', msaMode: 'single', dnaSequences: 'A'.repeat(100) },
    };
    const hybridSeq: SequenceSet = {
      kind: 'SequenceSet',
      id: 'prot450',
      parentStructureId: 'none',
      sourceModelId: 'sequence-input',
      candidates: [
        {
          id: 'prot_plus_dna',
          sequence: 'A'.repeat(450),
          score: null,
          globalScore: null,
          sourceModelId: 'sequence-input',
        },
      ],
    };
    await expect(
      scheduler.runSingleGpuNode(af3DnaNode, { sequences: hybridSeq }, () => {}, undefined, 512),
    ).rejects.toThrow(/550 tokens.*512 residues/);

    // Downstream CPU node (sequence-filter / top-k) does not reuse cached output when upstream provenance changes
    let activeHost = 'remote:https://host-a.example';
    let remoteScore = 1.0;
    const sched2 = new ExecutionScheduler({ gpuIdleReleaseMs: 0 });
    sched2.setExecutionProvenanceResolver((n) => (n.adapterId === 'web-protein-mpnn' ? activeHost : 'local'));
    sched2.setRemoteGpuExecutor(async () => ({
      outputs: {
        sequences: {
          kind: 'SequenceSet',
          id: 'same-deterministic-id',
          parentStructureId: 'none',
          sourceModelId: 'web-protein-mpnn',
          candidates: [
            {
              id: 'cand_1',
              sequence: 'ACDEFGHIKLMNPQRSTVWY',
              score: remoteScore,
              globalScore: remoteScore,
              sourceModelId: 'web-protein-mpnn',
            },
          ],
        },
      },
      elapsedMs: 5,
    }));

    const graph = {
      id: 'prov-test',
      name: 'Provenance Test',
      description: '',
      nodes: [
        {
          id: 'pdb1',
          adapterId: 'pdb-input',
          params: {
            pdbText:
              'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  \n' +
              'ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C  \n' +
              'ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C  \n' +
              'ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O  \n' +
              'END\n',
          },
        },
        { id: 'mpnn1', adapterId: 'web-protein-mpnn', params: { numSamples: 1 } },
        { id: 'topk1', adapterId: 'top-k-filter', params: { k: 1 } },
      ],
      edges: [
        { fromNode: 'pdb1', fromPort: 'structure', toNode: 'mpnn1', toPort: 'structure' },
        { fromNode: 'mpnn1', fromPort: 'sequences', toNode: 'topk1', toPort: 'sequences' },
      ],
    };

    const runA = await sched2.run(graph, () => {});
    const seqA = runA.outputsByNode.topk1.sequences as SequenceSet;
    expect(seqA.candidates[0].score).toBe(1.0);

    activeHost = 'remote:https://host-b.example';
    remoteScore = 2.0;
    const runB = await sched2.run(graph, () => {});
    const seqB = runB.outputsByNode.topk1.sequences as SequenceSet;
    expect(seqB.candidates[0].score).toBe(2.0);
  });

  it('M3 queue/cancel serialization: awaits bounded cancel settlement before pumping next job and recycles unresponsive runner', async () => {
    const { createSelfhostServer } = await loadSelfhostModule();
    const { root, buildDir } = makeTempBuildDir();
    const TOKEN = 'dnv_m3_queue_secret_token_123456';

    const events: string[] = [];
    let releaseCancel!: () => void;
    let releaseRunA!: () => void;
    let hangForever = false;
    let recycledCount = 0;

    const inst = createSelfhostServer({
      host: '127.0.0.1',
      port: 0,
      buildDir,
      apiToken: TOKEN,
      maxQueueDepth: 4,
      cancelGraceMs: 80,
      hostGpuHw: { name: 'NVIDIA GeForce RTX 5090', shortName: 'RTX 5090', vramMB: 32607 },
    });

    const healthyStatus = {
      ready: true,
      gpu: { vendor: 'nvidia', architecture: 'blackwell', description: 'nvidia (f16)', fallback: false },
      activeAdapter: null,
      error: null,
    };

    const bridge = {
      getHealth: async () => healthyStatus,
      runNode: async (jobId: string) => {
        events.push(`start:${jobId}`);
        if (events.filter((e) => e.startsWith('start:')).length === 1) {
          await new Promise<void>((r) => {
            releaseRunA = r;
          });
          events.push(`run-settled:${jobId}`);
          throw new Error('Workflow run cancelled');
        }
        if (hangForever) {
          await new Promise<void>(() => {});
        }
        events.push(`done:${jobId}`);
        return { outputs: { ok: true, jobId }, elapsedMs: 5 };
      },
      cancel: async (jobId: string) => {
        events.push(`cancel-begin:${jobId}`);
        if (hangForever) {
          await new Promise<void>(() => {});
        }
        await new Promise<void>((r) => {
          releaseCancel = r;
        });
        events.push(`cancel-done:${jobId}`);
        releaseRunA?.();
      },
      recycle: async () => {
        recycledCount++;
        events.push(`recycled:${recycledCount}`);
        hangForever = false;
        return healthyStatus;
      },
      releaseGpu: async () => {},
    };
    inst.setRunnerBridge(bridge, healthyStatus);

    await new Promise<void>((r) => inst.server.listen(0, '127.0.0.1', r));
    const addr = inst.server.address();
    const port = typeof addr === 'object' && addr ? addr.port : 0;

    const openSseJob = (label: string) =>
      new Promise<{
        req: http.ClientRequest;
        res: http.IncomingMessage;
        started: { jobId: string; cancelToken: string };
        finished: Promise<string>;
      }>((resolve, reject) => {
        const req = http.request(
          {
            host: '127.0.0.1',
            port,
            method: 'POST',
            path: '/api/run-node',
            headers: {
              Authorization: `Bearer ${TOKEN}`,
              'Content-Type': 'application/json',
              Accept: 'text/event-stream',
            },
          },
          (res) => {
            let buf = '';
            let resolved = false;
            let resolveFinished!: (s: string) => void;
            const finished = new Promise<string>((r) => {
              resolveFinished = r;
            });
            res.on('data', (chunk) => {
              buf += chunk.toString('utf8');
              if (!resolved && buf.includes('event: started') && buf.includes('\n\n')) {
                const match = buf.match(/event: started\ndata: ([^\n]+)/);
                if (match) {
                  resolved = true;
                  resolve({ req, res, started: JSON.parse(match[1]), finished });
                }
              }
            });
            res.on('end', () => resolveFinished(buf));
            res.on('close', () => resolveFinished(buf));
          },
        );
        req.on('error', reject);
        req.write(JSON.stringify({ node: { id: label, adapterId: 'gnina', params: {} }, inputs: {} }));
        req.end();
      });

    try {
      // Case 1: Client disconnect triggers cancel; Job 2 MUST NOT start until Job 1's cancel + runNode settle!
      const job1 = await openSseJob('j1');
      await new Promise((r) => setTimeout(r, 20));
      const job2 = await openSseJob('j2');
      await new Promise((r) => setTimeout(r, 20));

      // Disconnect Job 1 client
      job1.req.destroy();
      await new Promise((r) => setTimeout(r, 30));
      // cancel-begin fired, cancel has NOT released yet -> Job 2 MUST still wait!
      expect(events).toContain(`cancel-begin:${job1.started.jobId}`);
      expect(events).not.toContain(`start:${job2.started.jobId}`);

      // Now settle cancellation -> Job 2 runs and finishes cleanly
      releaseCancel();
      const job2Body = await job2.finished;
      expect(job2Body).toContain('event: result');
      const idxCancelDone = events.indexOf(`cancel-done:${job1.started.jobId}`);
      const idxJob2Start = events.indexOf(`start:${job2.started.jobId}`);
      expect(idxCancelDone).toBeGreaterThan(-1);
      expect(idxJob2Start).toBeGreaterThan(idxCancelDone);

      // Case 2: Hung runner on cancel -> recycles runner after cancelGraceMs before running next queued job
      hangForever = true;
      const hungJob = await openSseJob('j-hung');
      await new Promise((r) => setTimeout(r, 20));
      const nextAfterHung = await openSseJob('j-after-recycle');
      await new Promise((r) => setTimeout(r, 20));

      // Cancel hungJob via /api/cancel (returns boundedly without hanging) and wait for nextAfterHung
      const cancelResp = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/cancel',
        headers: { Authorization: `Bearer ${TOKEN}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jobId: hungJob.started.jobId,
          cancelToken: hungJob.started.cancelToken,
        }),
      });
      expect(cancelResp.status).toBe(200);
      const afterRecycleBody = await nextAfterHung.finished;
      expect(recycledCount).toBe(1);
      expect(afterRecycleBody).toContain('event: result');
    } finally {
      await new Promise<void>((r) => inst.server.close(() => r()));
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('locks down /api/internal/cuda-fold (secret, no-XFF, no-CORS, abort propagation) and injects hostKernel only when enabled', async () => {
    const { createSelfhostServer } = await loadSelfhostModule();
    const { root, buildDir } = makeTempBuildDir();
    const TOKEN = 'dnv_cuda_sec_token_123456';

    let capturedHostKernel: { endpoint: string; secret: string; models: string[] } | undefined;
    let foldAborted = false;
    let releaseFold!: () => void;
    let killAllCalls = 0;

    const mockCudaExecutor = {
      enabled: true,
      models: ['monomer', 'ef2-fast-600m'],
      weightsDir: '/tmp/mock-weights',
      killAll: () => {
        killAllCalls += 1;
      },
      runFold: async (body: { modelKey?: string }, { signal }: { signal?: AbortSignal }) => {
        if (body.modelKey === 'ef2-fast-600m') {
          await new Promise<void>((resolve, reject) => {
            const onAbort = () => {
              foldAborted = true;
              reject(new Error('Workflow run cancelled'));
            };
            signal?.addEventListener('abort', onAbort, { once: true });
            releaseFold = () => {
              signal?.removeEventListener('abort', onAbort);
              resolve();
            };
          });
        }
        return { ok: true, pdbText: 'END\n', plddt: [90], ptm: 0.8, iptm: null, elapsedMs: 5 };
      },
    };

    const inst = createSelfhostServer({
      host: '127.0.0.1',
      port: 0,
      buildDir,
      apiToken: TOKEN,
      allowedOrigins: 'https://denovo.run',
      cudaExecutor: mockCudaExecutor,
    });

    inst.setRunnerBridge(
      {
        getHealth: async () => ({
          ready: true,
          gpu: { vendor: 'nvidia', architecture: 'blackwell', description: 'nvidia', fallback: false },
          activeAdapter: null,
          error: null,
        }),
        runNode: async (_jobId: string, payload: { hostKernel?: { endpoint: string; secret: string; models: string[] } }) => {
          capturedHostKernel = payload.hostKernel;
          return { outputs: { ok: true }, elapsedMs: 1 };
        },
        cancel: async () => {},
        releaseGpu: async () => {},
      },
      {
        ready: true,
        gpu: { vendor: 'nvidia', architecture: 'blackwell', description: 'nvidia', fallback: false },
        activeAdapter: null,
        error: null,
      },
    );

    await new Promise<void>((r) => inst.server.listen(0, '127.0.0.1', r));
    const addr = inst.server.address();
    const port = typeof addr === 'object' && addr ? addr.port : 0;

    try {
      // 1. Trigger a run-node call so the server injects hostKernel (with its per-boot secret) into runnerBridge
      const runResp = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/run-node',
        headers: { Authorization: `Bearer ${TOKEN}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          node: { id: 'n1', adapterId: 'localfold-af2', params: { model: 'monomer' } },
          inputs: {},
        }),
      });
      expect(runResp.status).toBe(200);
      expect(capturedHostKernel?.endpoint).toBe('/api/internal/cuda-fold');
      expect(capturedHostKernel?.models).toEqual(['monomer', 'ef2-fast-600m']);
      expect(typeof capturedHostKernel?.secret).toBe('string');
      expect((capturedHostKernel?.secret ?? '').length).toBeGreaterThanOrEqual(32);

      // 2. Missing or wrong secret -> 403, no CORS headers even with allowed Origin
      const noSecret = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/internal/cuda-fold',
        headers: {
          Origin: 'https://denovo.run',
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ modelKey: 'monomer' }),
      });
      expect(noSecret.status).toBe(403);
      expect(noSecret.headers['access-control-allow-origin']).toBeUndefined();

      // 3. X-Forwarded-For spoofing -> 403 even with valid internal secret
      const withXff = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/internal/cuda-fold',
        headers: {
          'Content-Type': 'application/json',
          'X-Denovo-Internal-Secret': capturedHostKernel!.secret,
          'X-Forwarded-For': '203.0.113.5',
        },
        body: JSON.stringify({ modelKey: 'monomer' }),
      });
      expect(withXff.status).toBe(403);

      // 4. Non-POST method -> 405
      const getRes = await rawHttpRequest({
        port,
        method: 'GET',
        path: '/api/internal/cuda-fold',
        headers: { 'X-Denovo-Internal-Secret': capturedHostKernel!.secret },
      });
      expect(getRes.status).toBe(405);

      // 5. Valid loopback POST with per-boot secret -> 200
      const okRes = await rawHttpRequest({
        port,
        method: 'POST',
        path: '/api/internal/cuda-fold',
        headers: {
          'Content-Type': 'application/json',
          'X-Denovo-Internal-Secret': capturedHostKernel!.secret,
        },
        body: JSON.stringify({ modelKey: 'monomer' }),
      });
      expect(okRes.status).toBe(200);
      expect(JSON.parse(okRes.body).ok).toBe(true);

      // 6. Client disconnect mid-fold aborts cudaExecutor signal
      const req = http.request({
        host: '127.0.0.1',
        port,
        method: 'POST',
        path: '/api/internal/cuda-fold',
        headers: {
          'Content-Type': 'application/json',
          'X-Denovo-Internal-Secret': capturedHostKernel!.secret,
        },
      });
      req.on('error', () => {});
      req.write(JSON.stringify({ modelKey: 'ef2-fast-600m' }));
      req.end();
      await new Promise((r) => setTimeout(r, 30));
      req.destroy();
      await new Promise((r) => setTimeout(r, 40));
      expect(foldAborted).toBe(true);
      void releaseFold;
    } finally {
      await new Promise<void>((r) => inst.server.close(() => r()));
      expect(killAllCalls).toBeGreaterThanOrEqual(1);
      fs.rmSync(root, { recursive: true, force: true });
    }
  });
});
