import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import {
  decodeBase64Float32,
  invokeHostCudaFold,
  shouldUseHostCudaKernel,
} from '$lib/plugins/localfold-af2/localfold-cuda-kernel';

function loadCudaExecModule() {
  const modPath = path.resolve(process.cwd(), '../server/cuda-exec.mjs');
  const req = createRequire(import.meta.url);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  return req(modPath) as any;
}

function makeFakePdb(seq: string, plddtVals: number[], chainId = 'A'): string {
  const aa3: Record<string, string> = {
    A: 'ALA', C: 'CYS', D: 'ASP', E: 'GLU', F: 'PHE',
    G: 'GLY', H: 'HIS', I: 'ILE', K: 'LYS', L: 'LEU',
    M: 'MET', N: 'ASN', P: 'PRO', Q: 'GLN', R: 'ARG',
    S: 'SER', T: 'THR', V: 'VAL', W: 'TRP', Y: 'TYR',
  };
  const lines: string[] = [];
  let atomSerial = 1;
  for (let i = 0; i < seq.length; i++) {
    const resName = aa3[seq[i]] ?? 'ALA';
    const resNum = String(i + 1).padStart(4, ' ');
    const x = (i * 3.8).toFixed(3).padStart(8, ' ');
    const b = plddtVals[i].toFixed(2).padStart(6, ' ');
    for (const [atomName, dx, dy] of [
      ['N', -1.2, 0.0],
      ['CA', 0.0, 0.0],
      ['C', 1.2, 0.5],
      ['O', 1.5, 1.5],
    ] as const) {
      const serial = String(atomSerial++).padStart(5, ' ');
      const aname = ` ${atomName}`.padEnd(4, ' ');
      const ax = (i * 3.8 + dx).toFixed(3).padStart(8, ' ');
      const ay = dy.toFixed(3).padStart(8, ' ');
      const az = (0.0).toFixed(3).padStart(8, ' ');
      lines.push(
        `ATOM  ${serial} ${aname} ${resName} ${chainId}${resNum}    ${ax}${ay}${az}  1.00${b}           ${atomName[0]}`,
      );
    }
    void x;
  }
  lines.push('END');
  return `${lines.join('\n')}\n`;
}

describe('Host CUDA kernel routing & client validation', () => {
  const hostKernel = {
    endpoint: '/api/internal/cuda-fold',
    secret: 'test-secret-hex',
    models: ['monomer', 'multimer', 'ef2-fast-600m'],
  };

  it('enforces static v1 routing predicates without silent fallback', () => {
    expect(
      shouldUseHostCudaKernel({
        hostKernel: undefined,
        modelKey: 'monomer',
        isAf2Mono: true,
        isAf2Multi: false,
        isEsmfold2: false,
        hasTemplate: false,
        hasHoloContext: false,
        hasMultiChainTarget: false,
      }),
    ).toBe(false);

    expect(
      shouldUseHostCudaKernel({
        hostKernel,
        modelKey: 'monomer',
        isAf2Mono: true,
        isAf2Multi: false,
        isEsmfold2: false,
        hasTemplate: false,
        hasHoloContext: false,
        hasMultiChainTarget: false,
      }),
    ).toBe(true);

    // Template-conditioned AF2 stays on WebGPU in v1
    expect(
      shouldUseHostCudaKernel({
        hostKernel,
        modelKey: 'monomer',
        isAf2Mono: true,
        isAf2Multi: false,
        isEsmfold2: false,
        hasTemplate: true,
        hasHoloContext: false,
        hasMultiChainTarget: false,
      }),
    ).toBe(false);

    // AF2 monomer with >1 chain stays on WebGPU in v1
    expect(
      shouldUseHostCudaKernel({
        hostKernel,
        modelKey: 'monomer',
        isAf2Mono: true,
        isAf2Multi: false,
        isEsmfold2: false,
        hasTemplate: false,
        hasHoloContext: false,
        hasMultiChainTarget: true,
      }),
    ).toBe(false);

    // AF2 multimer with >1 chain routes to CUDA
    expect(
      shouldUseHostCudaKernel({
        hostKernel,
        modelKey: 'multimer',
        isAf2Mono: false,
        isAf2Multi: true,
        isEsmfold2: false,
        hasTemplate: false,
        hasHoloContext: false,
        hasMultiChainTarget: true,
      }),
    ).toBe(true);

    // ESMFold2 protein-only routes to CUDA, holo stays on WebGPU
    expect(
      shouldUseHostCudaKernel({
        hostKernel,
        modelKey: 'ef2-fast-600m',
        isAf2Mono: false,
        isAf2Multi: false,
        isEsmfold2: true,
        hasTemplate: false,
        hasHoloContext: false,
        hasMultiChainTarget: true,
      }),
    ).toBe(true);
    expect(
      shouldUseHostCudaKernel({
        hostKernel,
        modelKey: 'ef2-fast-600m',
        isAf2Mono: false,
        isAf2Multi: false,
        isEsmfold2: true,
        hasTemplate: false,
        hasHoloContext: true,
        hasMultiChainTarget: false,
      }),
    ).toBe(false);

    // Unlisted model (e.g. monomer-2 not in allowlist) stays on WebGPU
    expect(
      shouldUseHostCudaKernel({
        hostKernel,
        modelKey: 'monomer-2',
        isAf2Mono: true,
        isAf2Multi: false,
        isEsmfold2: false,
        hasTemplate: false,
        hasHoloContext: false,
        hasMultiChainTarget: false,
      }),
    ).toBe(false);
  });

  it('invokes mock kernel, sends internal secret header, decodes base64 PAE, and validates residue counts', async () => {
    const seq = 'ACDEFGH';
    const plddt = [80, 82, 85, 90, 88, 84, 79];
    const paeF32 = new Float32Array(seq.length * seq.length);
    for (let i = 0; i < paeF32.length; i++) paeF32[i] = (i % 7) * 0.5;
    const paeBase64 = Buffer.from(paeF32.buffer).toString('base64');

    let capturedHeaders: Record<string, string> = {};
    const mockFetch = (async (_url: string | URL | Request, init?: RequestInit) => {
      capturedHeaders = (init?.headers ?? {}) as Record<string, string>;
      return new Response(
        JSON.stringify({
          ok: true,
          pdbText: makeFakePdb(seq, plddt),
          plddt,
          paeBase64,
          ptm: 0.72,
          iptm: null,
          recyclesRun: 2,
          earlyStopped: true,
          elapsedMs: 95,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }) as typeof fetch;

    const ac = new AbortController();
    const out = await invokeHostCudaFold(
      hostKernel,
      { modelKey: 'monomer', chainSeqs: [seq], chainIds: ['A'], seed: 0, recycles: 3 },
      ac.signal,
      mockFetch,
    );

    expect(capturedHeaders['X-Denovo-Internal-Secret']).toBe('test-secret-hex');
    expect(out.caCoords.length).toBe(seq.length * 3);
    expect(out.plddt.length).toBe(seq.length);
    expect(out.meanPlddt).toBeCloseTo(84.0, 4);
    expect(out.pae?.length).toBe(seq.length * seq.length);
    expect(out.pae?.[3]).toBeCloseTo(1.5, 5);
    expect(out.recyclesRun).toBe(2);
    expect(out.earlyStopped).toBe(true);

    // Mismatched CA count in PDB must fail loud
    const badFetch = (async () =>
      new Response(
        JSON.stringify({
          ok: true,
          pdbText: makeFakePdb('ACDE', [80, 80, 80, 80]),
          plddt,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      )) as typeof fetch;

    await expect(
      invokeHostCudaFold(
        hostKernel,
        { modelKey: 'monomer', chainSeqs: [seq], chainIds: ['A'], seed: 0 },
        ac.signal,
        badFetch,
      ),
    ).rejects.toThrow(/residue count mismatch/i);

    // Base64 byte length mismatch fails loud
    expect(() => decodeBase64Float32(paeBase64, 4)).toThrow(/byte length mismatch/i);
  });
});

describe('server/cuda-exec.mjs probe, env isolation, mock execution & SIGKILL abort', () => {
  it('filters secrets out of child env and probes only binaries + pre-fetched weights', () => {
    const {
      buildMinimalCudaEnv,
      probeCudaConfig,
      validateCudaFoldRequest,
      parseAf2PassesRun,
      parseEf2StepsRun,
    } = loadCudaExecModule();

    const env = buildMinimalCudaEnv({
      PATH: '/usr/bin',
      HOME: '/home/test',
      CUDA_VISIBLE_DEVICES: '0',
      DENOVO_API_TOKEN: 'super-secret-token',
      AWS_SECRET_ACCESS_KEY: 'do-not-leak',
    });
    expect(env.PATH).toBe('/usr/bin');
    expect(env.CUDA_VISIBLE_DEVICES).toBe('0');
    expect(env.DENOVO_API_TOKEN).toBeUndefined();
    expect(env.AWS_SECRET_ACCESS_KEY).toBeUndefined();

    expect(parseAf2PassesRun('mean pLDDT 84.64 -> out.pdb  (3 passes, 84.1 ms)')).toBe(3);
    expect(parseEf2StepsRun('sampler 27.5 ms (11 steps)')).toBe(11);

    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'denovo-cuda-probe-'));
    try {
      const binDir = path.join(root, 'bin');
      const weightsDir = path.join(root, 'weights');
      fs.mkdirSync(binDir, { recursive: true });
      fs.mkdirSync(path.join(weightsDir, 'model'), { recursive: true });
      fs.writeFileSync(path.join(weightsDir, 'model', 'manifest.json'), '{}');
      fs.writeFileSync(path.join(binDir, 'cf-af2'), '#!/bin/sh\nexit 0\n', { mode: 0o755 });

      const probed = probeCudaConfig({ binDir, weightsDir });
      expect(probed.enabled).toBe(true);
      expect(probed.models).toEqual(['monomer']);
      expect(probed.missingWeights.multimer).toEqual(['model-multimer']);

      // Validate request guardrails
      expect(() =>
        validateCudaFoldRequest(
          { modelKey: 'monomer', chainSeqs: ['ACDEF', 'GHIKL'], seed: 0 },
          ['monomer'],
        ),
      ).toThrow(/routed to WebGPU/i);

      expect(() =>
        validateCudaFoldRequest(
          { modelKey: 'monomer', chainSeqs: ['ACDEF\n--out=/etc/passwd'], seed: 0 },
          ['monomer'],
        ),
      ).toThrow(/Invalid protein sequence/i);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('executes a mock cf-af2 binary cleanly and SIGKILLs detached process groups immediately on abort', async () => {
    const { createCudaExecutor } = loadCudaExecModule();
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'denovo-cuda-exec-'));
    try {
      const binDir = path.join(root, 'bin');
      const weightsDir = path.join(root, 'weights');
      fs.mkdirSync(binDir, { recursive: true });
      fs.mkdirSync(path.join(weightsDir, 'model'), { recursive: true });
      fs.writeFileSync(path.join(weightsDir, 'model', 'manifest.json'), '{}');

      const seq = 'ACDEFGH';
      const pdb = makeFakePdb(seq, [81, 82, 83, 84, 85, 86, 87]);
      const mockBin = path.join(binDir, 'cf-af2');
      // Mock binary checks --out= and either sleeps (if seed === 999) or writes valid outputs
      fs.writeFileSync(
        mockBin,
        `#!/usr/bin/env node
const fs = require('node:fs');
const args = process.argv.slice(2);
const get = (k) => { const f = args.find((a) => a.startsWith(k + '=')); return f ? f.slice(k.length + 1) : ''; };
const seed = Number(get('--seed'));
if (seed === 999) {
  setTimeout(() => process.exit(0), 60000);
  return;
}
const outPdb = get('--out');
const stem = outPdb.replace(/\\.pdb$/, '');
fs.writeFileSync(outPdb, ${JSON.stringify(pdb)});
const pae = Array.from({ length: 7 }, () => Array(7).fill(1.25));
fs.writeFileSync(stem + '_confidences.json', JSON.stringify({ pae, atom_plddts: [] }));
fs.writeFileSync(stem + '_summary_confidences.json', JSON.stringify({ ptm: 0.77, iptm: null, chain_ptm: [0.77], mean_plddt: 84 }));
console.log('mean pLDDT 84.00  pTM 0.7700  -> ' + outPdb + '  (3 passes, 42.0 ms)');
`,
        { mode: 0o755 },
      );

      const exec = createCudaExecutor({
        binDir,
        weightsDir,
        pidFilePath: path.join(root, '.cuda-children.pid'),
      });
      expect(exec.enabled).toBe(true);

      const res = await exec.runFold({
        modelKey: 'monomer',
        chainSeqs: [seq],
        chainIds: ['A'],
        seed: 0,
        recycles: 3,
      });
      expect(res.ok).toBe(true);
      expect(res.plddt).toEqual([81, 82, 83, 84, 85, 86, 87]);
      expect(res.ptm).toBeCloseTo(0.77, 4);
      expect(res.recyclesRun).toBe(2);
      expect(res.earlyStopped).toBe(true);
      expect(res.paeBase64).toBeTruthy();
      expect(exec.getActiveCount()).toBe(0);

      // Abort mid-run -> child SIGKILLed promptly (< 1 s) and active count returns to 0
      const ac = new AbortController();
      const t0 = Date.now();
      const runPromise = exec.runFold(
        { modelKey: 'monomer', chainSeqs: [seq], chainIds: ['A'], seed: 999, recycles: 3 },
        { signal: ac.signal },
      );
      setTimeout(() => ac.abort(), 80);
      await expect(runPromise).rejects.toThrow(/cancelled/i);
      expect(Date.now() - t0).toBeLessThan(1500);
      expect(exec.getActiveCount()).toBe(0);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });
});
