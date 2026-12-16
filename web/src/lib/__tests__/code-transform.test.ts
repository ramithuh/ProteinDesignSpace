import { readFileSync, readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { compile_and_validate } from '$lib/engine/agent-tools';
import { shouldRouteNodeToRemote, type ComputeBackendConfig } from '$lib/engine/compute-backend';
import { encodeGraphToFlow, parseFlowDsl } from '$lib/engine/flow-dsl';
import { deserializeGistSession, serializeGistSession } from '$lib/engine/gist-session';
import { defaultParamsForAdapter, validateConnection, validateGraph } from '$lib/engine/graph-utils';
import { validateNodeParams } from '$lib/engine/param-validation';
import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { estimateRunRequirements } from '$lib/engine/run-preflight';
import {
  ExecutionScheduler,
  ScriptTrustStore,
  UntrustedScriptError,
  validateAdapterOutputs,
} from '$lib/engine/scheduler';
import {
  decodeHashToGraph,
  encodeGraphToHash,
  graphToYamlRecipe,
  normalizeWorkflowGraph,
  parseRecipeToGraph,
} from '$lib/engine/share';
import type {
  CanonicalArtifact,
  DesignabilityMetrics,
  FoldedStructure,
  ResidueTrackArtifact,
  SequenceSet,
  StructureArtifact,
  WorkflowGraph,
  WorkflowNode,
} from '$lib/engine/types';
import { defaultPluginRegistry } from '$lib/plugins';
import {
  codeTransformPlugin,
  runCodeTransformCpu,
  setSandboxHostFactory,
} from '$lib/plugins/code-transform';
import { computeGeometryStats } from '$lib/protein-ops/kabsch';
import { generateSampleHelixBundlePdb, parseStructureText } from '$lib/protein-ops/pdb';
import { SANDBOX_LIMITS } from '$lib/sandbox/limits';
import { createNodeSandboxHost, NodeSandboxHost } from '$lib/sandbox/node-host';
import {
  parseSandboxJsonSafe,
  SandboxOutputValidationError,
  validateSandboxOutput,
} from '$lib/sandbox/output-validation';
import { computeScriptSha256 } from '$lib/sandbox/trust-store';
import type { SandboxRequest } from '$lib/sandbox/types';

function makeRequest(
  code: string,
  input: unknown = {},
  overrides: Partial<SandboxRequest> = {},
): SandboxRequest {
  return {
    runtime: 'quickjs-v1',
    code,
    inputJson: JSON.stringify(input),
    seed: 42,
    limits: SANDBOX_LIMITS,
    ...overrides,
  };
}

function makeSampleSequences(): SequenceSet {
  return {
    kind: 'SequenceSet',
    id: 'seqset-sample-1',
    parentStructureId: 'struct-sample-1',
    sourceModelId: 'web-protein-mpnn',
    candidates: [
      {
        id: 'cand-0',
        sequence: 'DEEEKKKRRRAAAALLL', // soluble, negative GRAVY
        score: 1.45,
        globalScore: 1.5,
        sourceModelId: 'web-protein-mpnn',
        sourceStructureId: 'struct-sample-1',
      },
      {
        id: 'cand-1',
        sequence: 'IIIIIIIIVVVVVVVV', // super hydrophobic, high GRAVY
        score: 1.1,
        globalScore: 1.15,
        sourceModelId: 'web-protein-mpnn',
        sourceStructureId: 'struct-sample-1',
      },
      {
        id: 'cand-2',
        sequence: 'ACDEFGHIKLMNPQRSTVWY', // balanced 20-AA sequence
        score: 1.25,
        globalScore: 1.3,
        sourceModelId: 'web-protein-mpnn',
        sourceStructureId: 'struct-sample-1',
      },
    ],
  };
}

function makeSampleStructure(): StructureArtifact {
  const pdbText = generateSampleHelixBundlePdb();
  const parsed = parseStructureText(pdbText);
  return {
    kind: 'StructureArtifact',
    id: 'struct-helix-1',
    label: 'Sample Helix Bundle',
    pdbText,
    caCoords: parsed.caCoords,
    backbone4Coords: parsed.backbone4Coords,
    length: parsed.nResidues,
    sequence: parsed.sequence,
    chainIds: parsed.chainIds,
    insCodes: parsed.insCodes,
    sourceResidues: parsed.sourceResidues,
    geometry: computeGeometryStats(parsed.caCoords),
    sourceModelId: 'pdb-input',
  };
}

function makeSampleFolds(): FoldedStructure {
  const pdbText = generateSampleHelixBundlePdb();
  const parsed = parseStructureText(pdbText);
  return {
    kind: 'FoldedStructure',
    id: 'folds-sample-1',
    parentStructureId: 'struct-helix-1',
    folds: [
      {
        sequenceId: 'cand-0',
        sequence: parsed.sequence,
        foldModelId: 'localfold-af2',
        pdbText,
        caCoords: parsed.caCoords,
        plddt: new Float32Array(parsed.nResidues).fill(88.5),
        meanPlddt: 88.5,
        ptm: 0.84,
        elapsedMs: 120,
      },
      {
        sequenceId: 'cand-1',
        sequence: parsed.sequence,
        foldModelId: 'localfold-af2',
        pdbText,
        caCoords: parsed.caCoords,
        plddt: new Float32Array(parsed.nResidues).fill(52.0),
        meanPlddt: 52.0,
        ptm: 0.41,
        elapsedMs: 125,
      },
    ],
  };
}

function makeSampleMetrics(): DesignabilityMetrics {
  const pdbText = generateSampleHelixBundlePdb();
  const parsed = parseStructureText(pdbText);
  const geom = computeGeometryStats(parsed.caCoords);
  const row0 = {
    structureId: 'struct-helix-1',
    sequenceId: 'cand-0',
    sequence: parsed.sequence,
    scRmsd: 1.15,
    scTm: 0.91,
    meanPlddt: 88.5,
    ptm: 0.84,
    designable: true,
    alignedFoldPdb: pdbText,
    designedPdb: pdbText,
    plddt: new Float32Array(parsed.nResidues).fill(88.5),
    geometry: geom,
    foldElapsedMs: 120,
  };
  const row1 = {
    structureId: 'struct-helix-1',
    sequenceId: 'cand-1',
    sequence: parsed.sequence,
    scRmsd: 4.8,
    scTm: 0.52,
    meanPlddt: 52.0,
    ptm: 0.41,
    designable: false,
    failedGates: ['scRMSD >= 2.0'],
    alignedFoldPdb: pdbText,
    designedPdb: pdbText,
    plddt: new Float32Array(parsed.nResidues).fill(52.0),
    geometry: geom,
    foldElapsedMs: 125,
  };
  return {
    kind: 'DesignabilityMetrics',
    id: 'metrics-sample-1',
    rows: [row0, row1],
    best: row0,
    passRate: 0.5,
  };
}

const host = new NodeSandboxHost();

beforeAll(() => {
  setSandboxHostFactory(() => createNodeSandboxHost());
});

afterAll(() => {
  setSandboxHostFactory(null);
});

describe('QuickJS-WASM Sandbox: capability escape & isolation', () => {
  it('exposes zero ambient host I/O, timers, eval, Function, Proxy, Promise, Atomics, or SharedArrayBuffer', async () => {
    const res = await host.run(
      makeRequest(`
        const probes = {
          fetch: typeof fetch,
          XMLHttpRequest: typeof XMLHttpRequest,
          WebSocket: typeof WebSocket,
          importScripts: typeof importScripts,
          require: typeof require,
          process: typeof process,
          self: typeof globalThis.self,
          navigator: typeof navigator,
          indexedDB: typeof indexedDB,
          caches: typeof caches,
          setTimeout: typeof setTimeout,
          eval: typeof eval,
          Function: typeof Function,
          Proxy: typeof Proxy,
          Promise: typeof Promise,
          Atomics: typeof Atomics,
          SharedArrayBuffer: typeof SharedArrayBuffer,
        };
        return probes;
      `),
    );
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    const data = JSON.parse(res.outputJson) as Record<string, string>;
    for (const [key, val] of Object.entries(data)) {
      expect(val, `global "${key}" must be undefined`).toBe('undefined');
    }
  });

  it('blocks Function/GeneratorFunction/AsyncFunction constructor escapes, eval, and static/dynamic import', async () => {
    const escapes = [
      `return eval("1+1");`,
      `return (0, eval)("1+1");`,
      `return new Function("return 1")();`,
      `return (function(){}).constructor("return this")();`,
      `return (function*(){}).constructor("return this")();`,
      `return (async function(){}).constructor("return this")();`,
      `import x from "node:fs"; return { x };`,
      `import("node:fs"); return { ok: true };`,
    ];
    for (const code of escapes) {
      const res = await host.run(makeRequest(code));
      expect(res.ok, `escape must fail: ${code}`).toBe(false);
    }
  });

  it('deep-freezes bio, input, Math, and Date, and bounds console.log output', async () => {
    const res = await host.run(
      makeRequest(
        `
        let bioFrozen = false;
        let inputFrozen = false;
        let mathFrozen = false;
        try { bio.seq.gravy = () => 999; } catch { bioFrozen = true; }
        try { input.nested.x = 2; } catch { inputFrozen = true; }
        try { Math.random = () => 0.999; } catch { mathFrozen = true; }
        for (let i = 0; i < 100; i++) {
          console.log({ idx: i, pad: "x".repeat(400) });
        }
        return { bioFrozen, inputFrozen, mathFrozen };
      `,
        { nested: { x: 1 } },
      ),
    );
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(JSON.parse(res.outputJson)).toEqual({
      bioFrozen: true,
      inputFrozen: true,
      mathFrozen: true,
    });
    expect(res.logs.length).toBe(SANDBOX_LIMITS.maxConsoleLines);
    expect(res.logs[0].length).toBeLessThanOrEqual(SANDBOX_LIMITS.maxConsoleCharsPerLine);
  });
});

describe('QuickJS-WASM Sandbox: resource limits & determinism', () => {
  it('terminates infinite loop with deterministic SANDBOX_FUEL and identical fuelUsed on repeat runs', async () => {
    const r1 = await host.run(makeRequest('while (true) {}'));
    const r2 = await host.run(makeRequest('while (true) {}'));
    expect(r1.ok).toBe(false);
    expect(r2.ok).toBe(false);
    if (r1.ok || r2.ok) return;
    expect(r1.code).toBe('SANDBOX_FUEL');
    expect(r2.code).toBe('SANDBOX_FUEL');
    expect(r1.fuelUsed).toBeGreaterThan(0);
    expect(r1.fuelUsed).toBe(r2.fuelUsed);
  });

  it('catches unbounded recursion with SANDBOX_STACK', async () => {
    const res = await host.run(makeRequest('function f() { return f() + 1; } return f();'));
    expect(res.ok).toBe(false);
    if (res.ok) return;
    expect(res.code).toBe('SANDBOX_STACK');
  });

  it('rejects string & array memory bombs with SANDBOX_MEMORY', async () => {
    const r1 = await host.run(makeRequest('return { s: "a".repeat(2 ** 30) };'));
    expect(r1.ok).toBe(false);
    if (!r1.ok) expect(r1.code).toBe('SANDBOX_MEMORY');

    const r1b = await host.run(makeRequest('return { s: "a".repeat(70 * 1024 * 1024) };'));
    expect(r1b.ok).toBe(false);
    if (!r1b.ok) expect(r1b.code).toBe('SANDBOX_MEMORY');

    const r2 = await host.run(makeRequest('const b = new Uint8Array(70 * 1024 * 1024); return { n: b.length };'));
    expect(r2.ok).toBe(false);
    if (!r2.ok) expect(r2.code).toBe('SANDBOX_MEMORY');

    const r3 = await host.run(
      makeRequest('const xs = []; for (let i = 0; i < 10000; i++) xs.push(new Array(1e6).fill(i)); return { n: xs.length };'),
    );
    expect(r3.ok).toBe(false);
    if (!r3.ok) {
      expect(['SANDBOX_MEMORY', 'SANDBOX_FUEL', 'SANDBOX_WALL_TIMEOUT', 'SANDBOX_KILLED']).toContain(
        r3.code,
      );
    }
  });

  it('terminates ReDoS within hardKillMs + 500ms without crashing host', async () => {
    const t0 = Date.now();
    const res = await host.run(
      makeRequest(`return { hit: /(a+)+$/.test("a".repeat(40) + "!") };`, {}, {
        limits: { ...SANDBOX_LIMITS, softDeadlineMs: 1000, hardKillMs: 2000 },
      }),
    );
    const dt = Date.now() - t0;
    expect(res.ok).toBe(false);
    expect(dt).toBeLessThan(2600);
    if (!res.ok) {
      expect(['SANDBOX_FUEL', 'SANDBOX_WALL_TIMEOUT', 'SANDBOX_KILLED']).toContain(res.code);
    }
  });

  it('honors AbortSignal immediately with SANDBOX_KILLED', async () => {
    const ac = new AbortController();
    setTimeout(() => ac.abort(), 50);
    const t0 = Date.now();
    const res = await host.run(makeRequest('while (true) {}'), ac.signal);
    const dt = Date.now() - t0;
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.code).toBe('SANDBOX_KILLED');
    expect(dt).toBeLessThan(1000);
  });

  it('is bit-identical across repeat runs, pins Date.now() to 0, and seeds Math.random from seed', async () => {
    const script = `
      return {
        now: Date.now(),
        dt: new Date().getTime(),
        r1: Math.random(),
        r2: Math.random(),
        trig: [Math.sin(1.2345), Math.exp(-0.5), Math.pow(2.71828, 1.5)],
      };
    `;
    const rA = await host.run(makeRequest(script, {}, { seed: 123 }));
    const rB = await host.run(makeRequest(script, {}, { seed: 123 }));
    const rC = await host.run(makeRequest(script, {}, { seed: 456 }));
    expect(rA.ok && rB.ok && rC.ok).toBe(true);
    if (!rA.ok || !rB.ok || !rC.ok) return;
    expect(rA.outputJson).toBe(rB.outputJson);
    expect(rA.fuelUsed).toBe(rB.fuelUsed);
    const parsedA = JSON.parse(rA.outputJson);
    const parsedC = JSON.parse(rC.outputJson);
    expect(parsedA.now).toBe(0);
    expect(parsedA.dt).toBe(0);
    expect(parsedA.r1).not.toBe(parsedC.r1);
  });
});

describe('bio@1 guest helper library', () => {
  it('computes accurate bio.seq, bio.pdb, bio.math, and bio.rng values', async () => {
    const pdbText = generateSampleHelixBundlePdb();
    const res = await host.run(
      makeRequest(
        `
        const seq = "ACDEFGHIKLMNPQRSTVWY";
        const parsed = bio.pdb.parse(input.pdbText);
        const ca = bio.pdb.ca(parsed);
        const cm = bio.pdb.contactMap(ca, 8.0);
        const rng = bio.rng(7);
        return {
          mw: bio.seq.mw("AAA"),
          gravyHydro: bio.seq.gravy("IIII"),
          gravyPolar: bio.seq.gravy("RRRR"),
          chargeAcid: bio.seq.charge("DDDD", 7.0),
          chargeBasic: bio.seq.charge("KKKK", 7.0),
          pIAcid: bio.seq.pI("DDDD"),
          pIBasic: bio.seq.pI("KKKK"),
          comp: bio.seq.composition("AACC"),
          motif: bio.seq.motif("MKTNQSAAANIT", "N-{P}-[ST]-{P}"),
          hamming: bio.seq.hamming("ACDE", "ACDF"),
          identity: bio.seq.identity("ACDE", "ACDF"),
          parsedLen: parsed.length,
          rg: bio.pdb.rg(ca),
          centroidLen: bio.pdb.centroid(ca).length,
          cmDiag: cm[0][0],
          q50: bio.math.quantile([1, 2, 3, 4], 0.5),
          spearmanTies: bio.math.spearman([1, 2, 2, 4], [10, 20, 20, 40]),
          argsort: bio.math.argsort([30, 10, 20]),
          rngPair: [rng.next(), rng.int(100)],
        };
      `,
        { pdbText },
      ),
    );
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    const out = JSON.parse(res.outputJson);
    // 3 * 71.0788 + 18.01528 = 231.25168 Da
    expect(out.mw).toBeCloseTo(231.25168, 3);
    expect(out.gravyHydro).toBeCloseTo(4.5, 5);
    expect(out.gravyPolar).toBeCloseTo(-4.5, 5);
    expect(out.chargeAcid).toBeLessThan(-3.5);
    expect(out.chargeBasic).toBeGreaterThan(3.5);
    expect(out.pIAcid).toBeLessThan(3.5);
    expect(out.pIBasic).toBeGreaterThan(10.0);
    expect(out.comp).toEqual({ A: 2, C: 2 });
    expect(out.motif).toEqual([{ start: 3, end: 7 }]); // NQSA matches N-{P}-[ST]-{P} (wait: NQSA has Q at pos 1, S at pos 2, A at pos 3!)
    expect(out.hamming).toBe(1);
    expect(out.identity).toBe(0.75);
    expect(out.parsedLen).toBeGreaterThan(20);
    expect(out.rg).toBeGreaterThan(4);
    expect(out.centroidLen).toBe(3);
    expect(out.cmDiag).toBe(0);
    expect(out.q50).toBe(2.5);
    expect(out.spearmanTies).toBeCloseTo(1.0, 6);
    expect(out.argsort).toEqual([1, 2, 0]);
    expect(out.rngPair[0]).toBeGreaterThanOrEqual(0);
    expect(out.rngPair[0]).toBeLessThan(1);
  });
});

describe('code-transform: all 4 output types (5 modes) + host-boundary validation & fuzz', () => {
  it('executes filter-sequences, transform-sequences, filter-folds, filter-metrics, and score-residues end-to-end', async () => {
    const seqs = makeSampleSequences();
    const struct = makeSampleStructure();
    const folds = makeSampleFolds();
    const metrics = makeSampleMetrics();

    // 1. filter-sequences
    const filterSeqOut = await runCodeTransformCpu(
      {
        id: 'ct1',
        adapterId: 'code-transform',
        params: {
          mode: 'filter-sequences',
          code: `
            const ok = input.sequences.filter(s => bio.seq.gravy(s.sequence) < 0.2);
            ok.sort((a, b) => a.score - b.score);
            return { keep: ok.map(s => s.index), rank: ok.map(s => bio.seq.gravy(s.sequence)) };
          `,
          seed: 1,
          runtime: 'quickjs-v1',
        },
      },
      { sequences: seqs },
    );
    const outSeq = filterSeqOut.sequences as SequenceSet;
    expect(outSeq.kind).toBe('SequenceSet');
    expect(outSeq.candidates.map((c) => c.id)).toEqual(['cand-2', 'cand-0']);
    expect(outSeq.provenance?.script?.helperLib).toBe('bio@1');
    expect(outSeq.provenance?.script?.sha256).toHaveLength(64);
    expect(outSeq.provenance?.script?.inputSha256).toHaveLength(64);

    // 2. transform-sequences
    const xformOut = await runCodeTransformCpu(
      {
        id: 'ct2',
        adapterId: 'code-transform',
        params: {
          mode: 'transform-sequences',
          code: `
            return {
              sequences: input.sequences.slice(0, 2).map(s => ({
                from: s.index,
                sequence: "M" + s.sequence.slice(1),
              }))
            };
          `,
          seed: 2,
          runtime: 'quickjs-v1',
        },
      },
      { sequences: seqs },
    );
    const xSeq = xformOut.sequences as SequenceSet;
    expect(xSeq.candidates).toHaveLength(2);
    expect(xSeq.candidates[0].sequence.startsWith('M')).toBe(true);
    expect(xSeq.candidates[0].score).toBeNull();
    expect(xSeq.candidates[0].globalScore).toBeNull();

    // 3. filter-folds
    const foldOut = await runCodeTransformCpu(
      {
        id: 'ct3',
        adapterId: 'code-transform',
        params: {
          mode: 'filter-folds',
          code: `return { keep: input.folds.filter(f => f.meanPlddt >= 70).map(f => f.index) };`,
          seed: 3,
          runtime: 'quickjs-v1',
        },
      },
      { folds },
    );
    const fOut = foldOut.folds as FoldedStructure;
    expect(fOut.folds).toHaveLength(1);
    expect(fOut.folds[0].sequenceId).toBe('cand-0');
    expect(fOut.provenance?.script?.runtime).toBe('quickjs-v1');

    // 4. filter-metrics
    const metricsOut = await runCodeTransformCpu(
      {
        id: 'ct4',
        adapterId: 'code-transform',
        params: {
          mode: 'filter-metrics',
          code: `return { keep: input.rows.filter(r => r.scRmsd < 2.0).map(r => r.index) };`,
          seed: 4,
          runtime: 'quickjs-v1',
        },
      },
      { metrics },
    );
    const mOut = metricsOut.metrics as DesignabilityMetrics;
    expect(mOut.rows).toHaveLength(1);
    expect(mOut.passRate).toBe(1);
    expect(mOut.best?.sequenceId).toBe('cand-0');

    // 5. score-residues -> ResidueTrack
    const trackOut = await runCodeTransformCpu(
      {
        id: 'ct5',
        adapterId: 'code-transform',
        params: {
          mode: 'score-residues',
          code: `
            const ca = bio.pdb.ca(input.structure);
            const c = bio.pdb.centroid(ca);
            return {
              values: ca.map(pt => bio.pdb.distance(pt, c)),
              unit: "A",
              range: [0, 30],
            };
          `,
          seed: 5,
          runtime: 'quickjs-v1',
          trackLabel: 'Dist to centroid',
        },
      },
      { structure: struct },
    );
    const track = trackOut.track as ResidueTrackArtifact;
    expect(track.kind).toBe('ResidueTrack');
    expect(track.values).toBeInstanceOf(Float32Array);
    expect(track.values.length).toBe(struct.length);
    expect(track.label).toBe('Dist to centroid');
    expect(track.unit).toBe('A');
    expect(track.provenance?.script?.sha256).toHaveLength(64);
  });

  it('defends against prototype pollution, NaN/Infinity, cycles, extra keys, bad indices, and bad AA sequences', async () => {
    const seqs = makeSampleSequences();
    const struct = makeSampleStructure();

    // Prototype pollution payload
    const pollutedJson = '{"keep":[0],"__proto__":{"polluted":true},"constructor":{"prototype":{"p2":true}}}';
    const parsed = parseSandboxJsonSafe(pollutedJson) as Record<string, unknown>;
    expect(Object.prototype.hasOwnProperty.call(parsed, '__proto__')).toBe(false);
    expect(Object.prototype.hasOwnProperty.call(parsed, 'constructor')).toBe(false);
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
    expect(({} as Record<string, unknown>).p2).toBeUndefined();

    // Cycles fail inside guest
    const cycRes = await host.run(makeRequest('const a = {}; a.self = a; return a;'));
    expect(cycRes.ok).toBe(false);
    if (!cycRes.ok) expect(cycRes.code).toBe('SANDBOX_THROW');

    // NaN / Infinity turns into null in JSON and is rejected
    const nanParsed = parseSandboxJsonSafe(JSON.stringify({ values: [1, null, 3] }));
    expect(() =>
      validateSandboxOutput('score-residues', nanParsed, { structure: struct }, {
        nodeId: 'ct',
        scriptSha256: 'a'.repeat(64),
        runtime: 'quickjs-v1',
        runtimePackage: 'test',
        helperLib: 'bio@1',
        inputSha256: 'b'.repeat(64),
        seed: 0,
        fuelUsed: 1,
        structureMeta: {
          parentStructureId: struct.id,
          residues: 'AAA',
          residueIds: ['A1', 'A2', 'A3'],
          numResidues: 3,
        },
      }),
    ).toThrow(SandboxOutputValidationError);

    // Extra top-level keys, duplicates, out-of-range, illegal AA
    const meta = {
      nodeId: 'ct',
      scriptSha256: 'a'.repeat(64),
      runtime: 'quickjs-v1' as const,
      runtimePackage: 'test',
      helperLib: 'bio@1',
      inputSha256: 'b'.repeat(64),
      seed: 0,
      fuelUsed: 1,
    };
    expect(() => validateSandboxOutput('filter-sequences', { keep: [0], extra: 1 }, { sequences: seqs }, meta)).toThrow(
      SandboxOutputValidationError,
    );
    expect(() => validateSandboxOutput('filter-sequences', { keep: [0, 0] }, { sequences: seqs }, meta)).toThrow(
      SandboxOutputValidationError,
    );
    expect(() => validateSandboxOutput('filter-sequences', { keep: [99] }, { sequences: seqs }, meta)).toThrow(
      SandboxOutputValidationError,
    );
    expect(() =>
      validateSandboxOutput(
        'transform-sequences',
        { sequences: [{ from: 0, sequence: 'ACDE123!' }] },
        { sequences: seqs },
        meta,
      ),
    ).toThrow(SandboxOutputValidationError);
  });

  it('fuzzes validateSandboxOutput with 500 seeded random payloads: only throws SandboxOutputValidationError or passes validateAdapterOutputs', () => {
    const seqs = makeSampleSequences();
    const node: WorkflowNode = {
      id: 'ct-fuzz',
      adapterId: 'code-transform',
      params: { mode: 'filter-sequences', code: 'return { keep: [] };' },
    };
    const meta = {
      nodeId: 'ct-fuzz',
      scriptSha256: 'a'.repeat(64),
      runtime: 'quickjs-v1' as const,
      runtimePackage: 'test',
      helperLib: 'bio@1',
      inputSha256: 'b'.repeat(64),
      seed: 0,
      fuelUsed: 1,
    };
    let state = 0x12345678;
    const rand = () => {
      state = (state + 0x6d2b79f5) | 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const candidates: unknown[] = [
      null,
      42,
      'str',
      [],
      {},
      { keep: [0, 1] },
      { keep: [0, 1], rank: [1.5, 2.5] },
      { keep: [0, 1], rank: [1.5] },
      { keep: [-1] },
      { keep: [0, 0] },
      { keep: [1.5] },
      { keep: [0], unexpected: true },
    ];
    for (let i = 0; i < 500; i++) {
      const pick = candidates[Math.floor(rand() * candidates.length)];
      try {
        const out = validateSandboxOutput('filter-sequences', pick, { sequences: seqs }, meta);
        validateAdapterOutputs(node, out);
      } catch (err) {
        expect(err).toBeInstanceOf(SandboxOutputValidationError);
      }
    }
  });

  it('handles mutated / hostile PDB inputs inside bio.pdb.parse without hanging', async () => {
    const hostilePdbs = [
      'ATOM      1  CA  ALA A   1       notnum   2.000   3.000  1.00 20.00           C\n',
      'ATOM'.repeat(25000),
      'data_mmcif\nloop_\n_atom_site.id\n1\n',
      'ATOM      1  CA  ALA A   1       1.000   2.000   3.000\0bad',
    ];
    for (const pdbText of hostilePdbs) {
      const res = await host.run(
        makeRequest(`return { n: bio.pdb.parse(input.pdbText).length };`, { pdbText }),
      );
      if (pdbText.includes('\0')) {
        expect(res.ok).toBe(false);
      } else {
        expect(res.ok).toBe(true);
      }
    }
  });
});

describe('Engine, Scheduler Trust Gate, Memoization, DSL & Boundaries', () => {
  function makeRunnableCodeGraph(code: string, mode = 'filter-sequences'): WorkflowGraph {
    return {
      id: 'ct-trust-graph',
      name: 'CT Trust Graph',
      nodes: [
        {
          id: 'seq1',
          adapterId: 'sequence-input',
          label: 'Seqs',
          params: {
            ...defaultParamsForAdapter('sequence-input'),
            sequence: '>s1\nACDEFGHIKLMNPQRSTVWY\n>s2\nIIIIIIIIVVVVVVVV',
          },
        },
        {
          id: 'ct1',
          adapterId: 'code-transform',
          label: 'Filter',
          params: {
            ...defaultParamsForAdapter('code-transform'),
            mode,
            code,
          },
        },
      ],
      edges: [{ fromNode: 'seq1', fromPort: 'sequences', toNode: 'ct1', toPort: 'sequences' }],
    };
  }

  it('enforces pre-lease script_sha256 trust gate across canvas and API, invalidates on 1-byte edit, and refuses seedMemoFromOutputs', async () => {
    const code = 'return { keep: input.sequences.filter(s => bio.seq.gravy(s.sequence) < 0.5).map(s => s.index) };';
    const graph = makeRunnableCodeGraph(code);
    const trustStore = new ScriptTrustStore({ enableStorage: false });
    const scheduler = new ExecutionScheduler({
      pluginRegistry: defaultPluginRegistry,
      scriptTrustStore: trustStore,
    });

    // 1. Refuses to seed code-transform outputs in seedMemoFromOutputs
    const seeded = scheduler.seedMemoFromOutputs(graph, {
      ct1: { sequences: makeSampleSequences() },
    });
    expect(seeded).toBe(0);

    // 2. Canvas run throws UntrustedScriptError BEFORE acquiring lease
    await expect(scheduler.run(graph, () => {}, { source: 'canvas' })).rejects.toThrow(
      UntrustedScriptError,
    );
    expect(scheduler.getActiveRunState().leaseHeld).toBe(false);

    // 3. Programmatic API run (`runWorkflowApi`) also throws UntrustedScriptError
    await expect(scheduler.runWorkflowApi(graph)).rejects.toThrow(UntrustedScriptError);

    // 4. Preflight lists untrusted script
    const preflight = estimateRunRequirements(graph, {
      isScriptTrusted: (sha) => trustStore.isTrusted(sha),
    });
    expect(preflight.untrustedScripts).toHaveLength(1);
    expect(preflight.untrustedScripts?.[0].scriptSha256).toBe(computeScriptSha256(code));

    // 5. Explicitly trust exact hash -> run succeeds
    trustStore.trustSession(computeScriptSha256(code));
    const res = await scheduler.run(graph, () => {}, { source: 'canvas' });
    const out = res.outputsByNode.ct1.sequences as SequenceSet;
    expect(out.candidates).toHaveLength(1);
    expect(out.candidates[0].sequence).toBe('ACDEFGHIKLMNPQRSTVWY');

    // 6. One-byte edit produces a new sha256 -> blocked again
    const editedGraph = makeRunnableCodeGraph(code + ' ');
    await expect(scheduler.run(editedGraph, () => {}, { source: 'canvas' })).rejects.toThrow(
      UntrustedScriptError,
    );

    // 7. normalizeWorkflowGraph strips injected `trusted: true` param
    const poisoned = normalizeWorkflowGraph({
      ...graph,
      nodes: graph.nodes.map((n) =>
        n.id === 'ct1' ? { ...n, params: { ...n.params, trusted: true } } : n,
      ),
    });
    expect('trusted' in poisoned.nodes[1].params).toBe(false);
  });

  it('validates single-typed ports and activeOutputs per mode in validateGraph', () => {
    const manifest = ADAPTER_REGISTRY['code-transform'];
    for (const spec of Object.values(manifest.outputs)) {
      expect(typeof spec.type).toBe('string');
    }

    const badOutGraph: WorkflowGraph = {
      id: 'bad-active-out',
      name: 'Bad Active Out',
      nodes: [
        {
          id: 'seq1',
          adapterId: 'sequence-input',
          params: { ...defaultParamsForAdapter('sequence-input'), sequence: 'ACDEFGHIKLMNPQRSTVWY' },
        },
        {
          id: 'ct1',
          adapterId: 'code-transform',
          params: {
            ...defaultParamsForAdapter('code-transform'),
            mode: 'filter-sequences',
            code: 'return { keep: [0] };',
          },
        },
        {
          id: 'sc1',
          adapterId: 'designability-scorer',
          params: defaultParamsForAdapter('designability-scorer'),
        },
      ],
      edges: [
        { fromNode: 'seq1', fromPort: 'sequences', toNode: 'ct1', toPort: 'sequences' },
        // `folds` is NOT an active output in `filter-sequences` mode!
        { fromNode: 'ct1', fromPort: 'folds', toNode: 'sc1', toPort: 'folds' },
      ],
    };
    const errs = validateGraph(badOutGraph);
    expect(errs.some((e) => e.includes('Inactive output port'))).toBe(true);

    // Cross-type connection rejected by validateConnection
    expect(validateConnection(badOutGraph, 'ct1', 'sequences', 'sc1', 'folds').valid).toBe(false);
  });

  it('appends :<script_sha256> to cache key and never marks code/mode/seed/runtime as display-only', () => {
    const code = 'return { keep: [0] };';
    const suffix = codeTransformPlugin.execution.cacheKeySuffix?.({ code });
    expect(suffix).toBe(`:${computeScriptSha256(code)}`);
    const displayOnly = codeTransformPlugin.display?.displayOnlyParamKeys ?? [];
    for (const k of ['code', 'mode', 'seed', 'runtime']) {
      expect(displayOnly).not.toContain(k);
    }
  });

  it('round-trips code byte-exact through ?flow= (code_b64), #g=, YAML, and handles >2048B code_sha overflow + >16384B rejection', async () => {
    const trickyCode = `// tricky chars: ; " ' \\ % 😀\nconst x = "a;b,c=d";\nreturn { keep: input.sequences.map(s => s.index) };`;
    const graph = makeRunnableCodeGraph(trickyCode);

    // ?flow= round-trip
    const encoded = encodeGraphToFlow(graph);
    expect(encoded.dsl).toContain('code_b64=');
    expect(encoded.strippedScript).toBeUndefined();
    const parsedFlow = parseFlowDsl(encoded.dsl);
    expect(parsedFlow.ok).toBe(true);
    const ctFlowNode = parsedFlow.graph?.nodes.find((n) => n.adapterId === 'code-transform');
    expect(ctFlowNode?.params.code).toBe(trickyCode);
    expect(computeScriptSha256(String(ctFlowNode?.params.code))).toBe(computeScriptSha256(trickyCode));

    // #g= and YAML round-trip
    const { hash } = await encodeGraphToHash(graph);
    const decodedHash = await decodeHashToGraph(hash);
    expect(decodedHash?.nodes.find((n) => n.adapterId === 'code-transform')?.params.code).toBe(trickyCode);

    const yaml = graphToYamlRecipe(graph);
    const fromYaml = parseRecipeToGraph(yaml);
    expect(fromYaml.nodes.find((n) => n.adapterId === 'code-transform')?.params.code).toBe(trickyCode);

    // >2,048 bytes -> emits code_sha + warning, and parsed node blocks until matching script pasted
    const longCode = `// ${'a'.repeat(2100)}\nreturn { keep: [0] };`;
    const longGraph = makeRunnableCodeGraph(longCode);
    const longFlow = encodeGraphToFlow(longGraph);
    expect(longFlow.dsl).toContain(`code_sha=${computeScriptSha256(longCode)}`);
    expect(longFlow.dsl).not.toContain('code_b64=');
    expect(longFlow.strippedScript).toBe(true);
    expect(longFlow.warnings.length).toBeGreaterThan(0);

    const parsedMissing = parseFlowDsl(longFlow.dsl, { requireRunnable: false });
    expect(parsedMissing.ok).toBe(true);
    const missingNode = parsedMissing.graph!.nodes.find((n) => n.adapterId === 'code-transform')!;
    expect(missingNode.params.missingScript).toBe(true);
    expect(validateNodeParams(missingNode).length).toBeGreaterThan(0);

    // Invalid code_b64 rejected
    expect(parseFlowDsl('q:sequence=ACDEF~ct:code_b64=***invalid***').ok).toBe(false);

    // >16,384 bytes -> hard validation error
    const tooBigNode: WorkflowNode = {
      id: 'ct-big',
      adapterId: 'code-transform',
      params: { mode: 'filter-sequences', code: 'a'.repeat(16_385) },
    };
    expect(validateNodeParams(tooBigNode).some((e) => e.includes('exceeds maximum limit'))).toBe(true);
  });

  it('drops gist-session code-transform outputs whose provenance.script.sha256 mismatches current script, and reports scriptNotices in compile_and_validate', () => {
    const code = 'return { keep: [0] };';
    const graph = makeRunnableCodeGraph(code);
    const forgedSeq: SequenceSet = {
      ...makeSampleSequences(),
      provenance: {
        script: {
          sha256: 'f'.repeat(64), // mismatched hash!
          runtime: 'quickjs-v1',
          runtimePackage: 'test',
          helperLib: 'bio@1',
          inputSha256: '0'.repeat(64),
          seed: 0,
          fuelUsed: 1,
        },
      },
    };
    const serialized = serializeGistSession(graph, { ct1: { sequences: forgedSeq } });
    const hydrated = deserializeGistSession(serialized.json);
    expect(hydrated.outputs.ct1).toBeUndefined();

    // compile_and_validate surfaces scriptNotices without executing
    const compiled = compile_and_validate({ graph });
    expect(compiled.ok).toBe(true);
    expect(compiled.scriptNotices).toHaveLength(1);
    expect(compiled.scriptNotices?.[0].scriptSha256).toBe(computeScriptSha256(code));
  });

  it('enforces structural security boundaries (zero hostKernel/fetch in worker, never in ALLOWED_GPU_ADAPTER_IDS, never remote-routed)', () => {
    const webRoot = resolve(import.meta.dirname, '../../..');
    const repoRoot = resolve(webRoot, '..');
    const sandboxDir = join(webRoot, 'src/lib/sandbox');
    const pluginDir = join(webRoot, 'src/lib/plugins/code-transform');

    const forbiddenEverywhere = ['hostKernel', 'compute-backend', 'opfs-cache', 'artifact-store'];
    for (const dir of [sandboxDir, pluginDir]) {
      for (const file of readdirSync(dir)) {
        const src = readFileSync(join(dir, file), 'utf8');
        for (const sym of forbiddenEverywhere) {
          expect(src, `${file} must not reference ${sym}`).not.toContain(sym);
        }
        // Only browser-host.ts (main thread static WASM loader) may call fetch; worker & guest runner NEVER may.
        if (file !== 'browser-host.ts') {
          expect(src, `${file} must not call fetch(`).not.toMatch(/\bfetch\s*\(/);
        }
      }
    }

    // F8: edge-bundled files never import sandbox/
    for (const rel of ['src/lib/engine/flow-dsl.ts', 'src/lib/engine/registry.ts', 'src/lib/engine/llms-txt.ts']) {
      const src = readFileSync(join(webRoot, rel), 'utf8');
      expect(src, `${rel} must not import sandbox/`).not.toMatch(/sandbox\//);
    }

    // F10: selfhost-server.mjs ALLOWED_GPU_ADAPTER_IDS excludes code-transform
    const selfhostSrc = readFileSync(join(repoRoot, 'server/selfhost-server.mjs'), 'utf8');
    const match = /ALLOWED_GPU_ADAPTER_IDS\s*=\s*new Set\(\[([\s\S]*?)\]\)/.exec(selfhostSrc);
    expect(match).not.toBeNull();
    expect(match?.[1]).not.toContain('code-transform');

    // shouldRouteNodeToRemote is false in all three modes
    const ctNode: WorkflowNode = {
      id: 'ct1',
      adapterId: 'code-transform',
      params: defaultParamsForAdapter('code-transform'),
    };
    for (const mode of ['local', 'hybrid', 'remote'] as const) {
      const cfg: ComputeBackendConfig = {
        mode,
        serverUrl: 'http://127.0.0.1:8790',
        apiToken: 'tok',
        hybridThresholdMB: 200,
        maxFoldResidues: null,
      };
      expect(shouldRouteNodeToRemote(ctNode, cfg, { localWebGpuAvailable: false })).toBe(false);
    }
  });

  it('fixes Fable 5.2 P1-2 (seed changes produce distinct artifact IDs) and P2 hardening (error class/clip, float32 overflow, >2KiB flow decode, unknown mode)', async () => {
    const seqIn = makeSampleSequences();
    const ctNode1: WorkflowNode = {
      id: 'ct_seed',
      adapterId: 'code-transform',
      params: {
        mode: 'filter-sequences',
        seed: 1,
        code: 'return { keep: [Math.floor(Math.random() * input.sequences.length)] };',
      },
    };
    const ctNode2: WorkflowNode = {
      ...ctNode1,
      params: { ...ctNode1.params, seed: 42 },
    };
    const out1 = await runCodeTransformCpu(ctNode1, { sequences: seqIn });
    const out2 = await runCodeTransformCpu(ctNode2, { sequences: seqIn });
    expect(out1.sequences.id).not.toBe(out2.sequences.id);

    // P2-4: guest throwing Error("out of memory") must stay SANDBOX_THROW and clip huge message
    const spoofRes = await host.run({
      runtime: 'quickjs-v1',
      code: 'throw new Error("out of memory " + "x".repeat(50000));',
      inputJson: '{}',
      seed: 0,
      limits: SANDBOX_LIMITS,
    });
    expect(spoofRes.ok).toBe(false);
    if (!spoofRes.ok) {
      expect(spoofRes.code).toBe('SANDBOX_THROW');
      expect(spoofRes.message.length).toBeLessThanOrEqual(520);
    }

    // P2-5: float32 overflow (1e39 -> Infinity in Float32Array) rejected cleanly
    const structIn = makeSampleStructure();
    const badTrackNode: WorkflowNode = {
      id: 'ct_f32',
      adapterId: 'code-transform',
      params: {
        mode: 'score-residues',
        seed: 0,
        code: 'return { values: input.structure.residues.map(() => 1e39) };',
      },
    };
    await expect(runCodeTransformCpu(badTrackNode, { structure: structIn })).rejects.toThrow(
      /float32|overflow/i,
    );

    // P2-11: Flow DSL rejects plain code= and >2048 B code_b64
    const plainCodeRes = parseFlowDsl('seq(seq=ACDE) -> ct(mode=filter-sequences,code=return)');
    expect(plainCodeRes.ok).toBe(false);
    const hugeB64 = Buffer.from('a'.repeat(3000), 'utf8').toString('base64url');
    const hugeRes = parseFlowDsl(`seq(seq=ACDE) -> ct(mode=filter-sequences,code_b64=${hugeB64})`);
    expect(hugeRes.ok).toBe(false);

    // P2-12: Unknown mode throws instead of silently falling back
    await expect(
      runCodeTransformCpu(
        { id: 'ct_badmode', adapterId: 'code-transform', params: { mode: 'bogus', code: 'return {};' } },
        { sequences: seqIn },
      ),
    ).rejects.toThrow(/Unsupported code-transform mode/i);
  });
});
