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
  MutationMatrixArtifact,
  PropertyTableArtifact,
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
import { BIO_LIB_VERSION } from '$lib/sandbox/bio-lib.source';
import { SANDBOX_LIMITS } from '$lib/sandbox/limits';
import { createNodeSandboxHost, NodeSandboxHost } from '$lib/sandbox/node-host';
import {
  parseSandboxJsonSafe,
  SandboxOutputValidationError,
  validateHydratedCodeTransformArtifact,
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
    // Isolate fuel exhaustion from wall-clock contention on slow/shared CI runners.
    const fuelOnlyLimits = {
      ...SANDBOX_LIMITS,
      fuelTicks: 2_000,
      softDeadlineMs: 10_000,
      hardKillMs: 15_000,
    };
    const r1 = await host.run(makeRequest('while (true) {}', {}, { limits: fuelOnlyLimits }));
    const r2 = await host.run(makeRequest('while (true) {}', {}, { limits: fuelOnlyLimits }));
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

describe('bio@2 guest helper library (bio@1-compatible core)', () => {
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

// ---- bio@2 all-atom biophysics helpers (bio.pdb.clashes / sasa / interface / kabsch / rnaPairs / rnaBackbone) ----

interface Bio2Atom {
  name: string;
  resName: string;
  chain: string;
  resSeq: number;
  x: number;
  y: number;
  z: number;
  element?: string;
  hetero?: boolean;
}

type Vec3 = [number, number, number];

const BIO2_VDW: Record<string, number> = { C: 1.7, N: 1.55, O: 1.52, S: 1.8, P: 1.8 };

function bio2Atom(
  name: string,
  resName: string,
  chain: string,
  resSeq: number,
  p: Vec3,
  element?: string,
): Bio2Atom {
  const atom: Bio2Atom = { name, resName, chain, resSeq, x: p[0], y: p[1], z: p[2] };
  if (element !== undefined) atom.element = element;
  return atom;
}

/** Fixed-column PDB record; `element: ''` leaves columns 77-78 blank to exercise inference. */
function bio2PdbLine(
  serial: number,
  a: Bio2Atom,
  opts: { element?: string; leftJustifyName?: boolean; record?: 'ATOM' | 'HETATM' } = {},
): string {
  const nameField =
    a.name.length >= 4 || opts.leftJustifyName ? a.name.padEnd(4) : ` ${a.name}`.padEnd(4);
  const coords = [a.x, a.y, a.z].map((v) => v.toFixed(3).padStart(8)).join('');
  return (
    (opts.record ?? 'ATOM').padEnd(6) +
    String(serial).padStart(5) +
    ' ' +
    nameField +
    ' ' +
    a.resName.padStart(3) +
    ' ' +
    a.chain +
    String(a.resSeq).padStart(4) +
    '    ' +
    coords +
    '  1.00 20.00' +
    '          ' +
    (opts.element ?? a.element ?? '').padStart(2)
  );
}

function bio2Pdb(atoms: Bio2Atom[], withElement = true): string {
  return (
    atoms
      .map((a, k) => bio2PdbLine(k + 1, a, withElement ? {} : { element: '' }))
      .join('\n') + '\nEND\n'
  );
}

function bio2Lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

const round3 = (v: number) => Math.round(v * 1000) / 1000;

/** Two loosely packed 5-atom-per-residue chains (A, B) laid out as interleaved random walks. */
function bio2Blob(residuesPerChain: number, seed = 7): Bio2Atom[] {
  const rnd = bio2Lcg(seed);
  const template: Array<[string, string, Vec3]> = [
    ['N', 'N', [-1.2, 0.3, 0.0]],
    ['CA', 'C', [0.0, 0.0, 0.0]],
    ['C', 'C', [1.2, 0.5, 0.2]],
    ['O', 'O', [1.6, 1.6, 0.3]],
    ['CB', 'C', [-0.3, -1.4, 0.6]],
  ];
  const resNames = ['ALA', 'SER', 'VAL', 'THR', 'LEU'];
  const atoms: Bio2Atom[] = [];
  for (const [chain, origin] of [
    ['A', [0, 0, 0]],
    ['B', [4.6, 1.5, 0.8]],
  ] as Array<[string, Vec3]>) {
    let c: Vec3 = [...origin];
    for (let r = 1; r <= residuesPerChain; r++) {
      const resName = resNames[Math.floor(rnd() * resNames.length)];
      for (const [name, element, off] of template) {
        atoms.push(
          bio2Atom(
            name,
            resName,
            chain,
            r,
            [
              round3(c[0] + off[0] + (rnd() - 0.5) * 0.6),
              round3(c[1] + off[1] + (rnd() - 0.5) * 0.6),
              round3(c[2] + off[2] + (rnd() - 0.5) * 0.6),
            ],
            element,
          ),
        );
      }
      const theta = rnd() * 2 * Math.PI;
      const u = rnd() * 0.6 + 0.4; // bias the walk along +z so the two chains stay side by side
      const rr = Math.sqrt(1 - u * u);
      c = [c[0] + 3.8 * rr * Math.cos(theta), c[1] + 3.8 * rr * Math.sin(theta), c[2] + 3.8 * u];
    }
  }
  return atoms;
}

/** Independent O(N^2) host-side reference for the pair-counting rules. */
function bio2BruteForce(atoms: Bio2Atom[]) {
  const dist = (a: Bio2Atom, b: Bio2Atom) => {
    const dx = a.x - b.x;
    const dy = a.y - b.y;
    const dz = a.z - b.z;
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  };
  const rad = (a: Bio2Atom) => BIO2_VDW[a.element ?? 'C'] ?? 1.7;
  const polar = (a: Bio2Atom) => a.element === 'N' || a.element === 'O' || a.element === 'S';
  let clashCount = 0;
  let worstOverlap = 0;
  let contactCount = 0;
  let hbondCount = 0;
  let interfaceClashCount = 0;
  const residuePairs = new Set<string>();
  for (let i = 0; i < atoms.length; i++) {
    for (let j = i + 1; j < atoms.length; j++) {
      const a = atoms[i];
      const b = atoms[j];
      const d = dist(a, b);
      const overlap = rad(a) + rad(b) - d;
      const sameChain = a.chain === b.chain;
      if (sameChain && a.resSeq === b.resSeq) continue;
      if (overlap > 0.4 && !(sameChain && Math.abs(a.resSeq - b.resSeq) <= 1)) {
        clashCount++;
        worstOverlap = Math.max(worstOverlap, overlap);
      }
      if (sameChain) continue;
      if (d <= 4.5) {
        contactCount++;
        residuePairs.add(`${a.chain}${a.resSeq}|${b.chain}${b.resSeq}`);
      }
      if (polar(a) && polar(b) && d <= 3.5) hbondCount++;
      if (overlap > 0.4) interfaceClashCount++;
    }
  }
  return {
    clashCount,
    worstOverlap,
    contactCount,
    residueContacts: residuePairs.size,
    hbondCount,
    interfaceClashCount,
  };
}

/** CA-only (or C1'-only) trace along a seeded 3.8 A random walk. */
function bio2Trace(n: number, opts: { atom?: string; resName?: string; chain?: string; seed?: number; firstResSeq?: number } = {}): Bio2Atom[] {
  const rnd = bio2Lcg(opts.seed ?? 11);
  const out: Bio2Atom[] = [];
  let p: Vec3 = [1.5, -2.25, 0.75];
  for (let k = 0; k < n; k++) {
    out.push(
      bio2Atom(opts.atom ?? 'CA', opts.resName ?? 'GLY', opts.chain ?? 'A', (opts.firstResSeq ?? 1) + k, p, 'C'),
    );
    const theta = rnd() * 2 * Math.PI;
    const u = rnd() * 1.6 - 0.8;
    const rr = Math.sqrt(1 - u * u);
    p = [p[0] + 3.8 * rr * Math.cos(theta), p[1] + 3.8 * rr * Math.sin(theta), p[2] + 3.8 * u];
  }
  return out;
}

function bio2Transform(atoms: Bio2Atom[], R: number[][], t: Vec3): Bio2Atom[] {
  return atoms.map((a) => ({
    ...a,
    x: R[0][0] * a.x + R[0][1] * a.y + R[0][2] * a.z + t[0],
    y: R[1][0] * a.x + R[1][1] * a.y + R[1][2] * a.z + t[1],
    z: R[2][0] * a.x + R[2][1] * a.y + R[2][2] * a.z + t[2],
  }));
}

/** Rodrigues rotation matrix about a (normalized) axis. */
function bio2Rotation(axis: Vec3, angle: number): number[][] {
  const n = Math.hypot(...axis);
  const [x, y, z] = [axis[0] / n, axis[1] / n, axis[2] / n];
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const k = 1 - c;
  return [
    [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
    [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
    [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
  ];
}

function bio2Det(R: number[][]): number {
  return (
    R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) -
    R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0]) +
    R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0])
  );
}

const BIO2_PAIR_ATOMS: Record<string, Array<[string, string]>> = {
  GC: [['O6', 'N4'], ['N1', 'N3'], ['N2', 'O2']],
  AU: [['N6', 'O4'], ['N1', 'N3']],
  GU: [['O6', 'N3'], ['N1', 'O2']],
};

/**
 * Synthetic RNA builder: every nucleotide gets a C1' (+ O3'/P when `backbone`), and `pair()` drops
 * the canonical H-bond atoms of two nucleotides 2.9 A apart with C1'-C1' = 10.5 A.
 */
function bio2Rna(sequence: string[], chainOf: (k: number) => string = () => 'A') {
  const perRes: Bio2Atom[][] = sequence.map(() => []);
  const resName = (k: number) => sequence[k];
  const aliases: Record<string, string> = { PSU: 'U', CYT: 'C', GUA: 'G', DG: 'G', DC: 'C' };
  const base = (k: number) => aliases[sequence[k]] ?? sequence[k];
  const placed = new Set<number>();
  let slab = 0;
  const add = (k: number, name: string, p: Vec3) => {
    perRes[k].push(bio2Atom(name, resName(k), chainOf(k), k + 1, p, name[0]));
  };
  return {
    /** Pair residues i and j (0-based) with `bonds` of the canonical H-bond atom pairs present. */
    pair(i: number, j: number, bonds?: number) {
      const z = 30 * slab++;
      const forward = BIO2_PAIR_ATOMS[base(i) + base(j)];
      const defs = forward ?? BIO2_PAIR_ATOMS[base(j) + base(i)];
      if (!defs) throw new Error(`no canonical pair ${base(i)}-${base(j)}`);
      const [first, second] = forward ? [i, j] : [j, i];
      add(i, "C1'", [0, 0, z]);
      add(j, "C1'", [10.5, 0, z]);
      placed.add(i).add(j);
      const xOf = (k: number) => (k === i ? 3.8 : 6.7);
      defs.slice(0, bonds ?? defs.length).forEach(([a, b], row) => {
        add(first, a, [xOf(first), 2.5 * (row - 1), z]);
        add(second, b, [xOf(second), 2.5 * (row - 1), z]);
      });
    },
    add,
    markPlaced(k: number) {
      placed.add(k);
    },
    atoms(): Bio2Atom[] {
      sequence.forEach((_, k) => {
        if (!placed.has(k)) add(k, "C1'", [200 + 40 * k, 300, -500]);
      });
      return perRes.flat();
    },
  };
}

async function runBio2<T>(code: string, input: unknown = {}): Promise<{ out: T; fuelUsed: number }> {
  const res = await host.run(makeRequest(code, input));
  if (!res.ok) throw new Error(`sandbox ${res.code}: ${res.message}`);
  return { out: JSON.parse(res.outputJson) as T, fuelUsed: res.fuelUsed };
}

describe('bio@2 all-atom biophysics helpers', () => {
  it('reports bio@2 and keeps the complete bio@1 surface next to the new bio.pdb helpers', async () => {
    expect(BIO_LIB_VERSION).toBe('bio@2');
    const { out } = await runBio2<{ version: string; keys: Record<string, string[]>; types: string[] }>(`
      return {
        version: bio.version,
        keys: { bio: Object.keys(bio), seq: Object.keys(bio.seq), pdb: Object.keys(bio.pdb), math: Object.keys(bio.math) },
        types: Object.keys(bio.pdb).map((k) => typeof bio.pdb[k]),
      };
    `);
    expect(out.version).toBe('bio@2');
    expect(out.keys.bio).toEqual(['version', 'seq', 'pdb', 'math', 'rng']);
    expect(out.keys.seq).toEqual(['mw', 'pI', 'charge', 'gravy', 'composition', 'motif', 'hamming', 'identity']);
    expect(out.keys.pdb).toEqual([
      'parse', 'ca', 'backbone', 'bfactors', 'chains', 'residues', 'distance', 'pairwise', 'centroid', 'rg', 'contactMap',
      'atoms', 'clashes', 'sasa', 'interface', 'kabsch', 'rnaPairs', 'rnaBackbone',
    ]);
    expect(out.keys.math).toEqual([
      'sum', 'mean', 'median', 'std', 'quantile', 'percentile', 'zscore', 'pearson', 'spearman', 'clamp', 'argsort',
    ]);
    expect(new Set(out.types)).toEqual(new Set(['function']));
  });

  it('parses all atoms (protein, nucleotides, ions) and infers elements when columns 77-78 are missing', async () => {
    const mk = (name: string, resName: string, resSeq: number, k: number) =>
      bio2Atom(name, resName, 'A', resSeq, [k * 5, 0, 0]);
    const lines = [
      bio2PdbLine(1, mk('CA', 'ALA', 1, 0), { element: '' }),
      bio2PdbLine(2, mk('1HB', 'ALA', 1, 1), { element: '', leftJustifyName: true }),
      bio2PdbLine(3, mk('HG', 'SER', 2, 2), { element: '' }),
      bio2PdbLine(4, mk("C1'", 'G', 3, 3), { element: '' }),
      bio2PdbLine(5, mk("O3'", 'G', 3, 4), { element: '' }),
      bio2PdbLine(6, mk('OP1', 'DA', 4, 5), { element: '' }),
      bio2PdbLine(7, mk('OP2', 'DT', 5, 6), { element: '' }),
      bio2PdbLine(8, mk('P', 'PSU', 6, 7), { element: '' }),
      bio2PdbLine(9, mk('N9', 'ADE', 7, 8), { element: '' }),
      bio2PdbLine(10, mk("C5'", 'U', 8, 9), { element: '' }),
      bio2PdbLine(11, mk("C4*", 'C', 9, 10), { element: '' }),
      bio2PdbLine(12, mk('CA', 'CA', 20, 11), { element: '', leftJustifyName: true, record: 'HETATM' }),
      bio2PdbLine(13, mk('CL', 'CL', 21, 12), { element: '', leftJustifyName: true, record: 'HETATM' }),
      bio2PdbLine(14, mk('BR', 'BR', 22, 13), { element: '', leftJustifyName: true, record: 'HETATM' }),
      bio2PdbLine(15, mk('FE', 'HEM', 23, 14), { element: '', leftJustifyName: true, record: 'HETATM' }),
      bio2PdbLine(16, mk('MG', 'MG', 24, 15), { element: '', leftJustifyName: true, record: 'HETATM' }),
      bio2PdbLine(17, mk('ZN', 'ZN', 25, 16), { element: '', leftJustifyName: true, record: 'HETATM' }),
      bio2PdbLine(18, mk('CA', 'LIG', 26, 17), { element: '', record: 'HETATM' }),
      bio2PdbLine(19, mk('O', 'HOH', 27, 18), { element: '', record: 'HETATM' }),
      bio2PdbLine(20, mk('SE', 'MSE', 28, 19), { element: '' }),
      bio2PdbLine(21, mk('CA', 'GLY', 29, 20), { element: 'C' }),
      'ENDMDL',
      bio2PdbLine(22, mk('CA', 'GLY', 30, 21), { element: 'C' }),
    ];
    const { out } = await runBio2<{
      atoms: Array<{ name: string; resName: string; element: string; hetero: boolean }>;
      heavy: number;
      sasaLetters: string;
      bio1Len: number;
    }>(
      `
      const atoms = bio.pdb.atoms(input.pdb);
      return {
        atoms,
        heavy: bio.pdb.clashes(atoms).totalHeavyAtoms,
        sasaLetters: bio.pdb.sasa(input.pdb).perResidue.map((r) => r.aa).join(""),
        bio1Len: bio.pdb.parse(input.pdb).length,
      };
    `,
      { pdb: lines.join('\n') },
    );
    expect(out.atoms.map((a) => `${a.resName}:${a.name}=${a.element}`)).toEqual([
      'ALA:CA=C', 'ALA:1HB=H', 'SER:HG=H', "G:C1'=C", "G:O3'=O", 'DA:OP1=O', 'DT:OP2=O', 'PSU:P=P', 'ADE:N9=N',
      "U:C5'=C", 'C:C4*=C', 'CA:CA=CA', 'CL:CL=CL', 'BR:BR=BR', 'HEM:FE=FE', 'MG:MG=MG', 'ZN:ZN=ZN', 'LIG:CA=C',
      'MSE:SE=SE', 'GLY:CA=C',
    ]); // water dropped, second MODEL ignored
    expect(out.atoms.filter((a) => a.hetero).length).toBe(7);
    expect(out.heavy).toBe(18); // two hydrogens excluded
    expect(out.sasaLetters).toBe('AGATUAUCXXXXXXXMG'); // SER 2 only has a hydrogen; MSE reads as M
    expect(out.bio1Len).toBe(5); // bio@1 parse() unchanged: every CA-bearing residue, across MODELs
  });

  it('clashes: Bondi overlap rule, bonded/disulfide exclusions, ordering, caps, and brute-force parity', async () => {
    const atoms: Bio2Atom[] = [
      bio2Atom('CA', 'ALA', 'A', 1, [0, 0, 0], 'C'),
      bio2Atom('CB', 'ALA', 'A', 1, [1.5, 0, 0], 'C'), // same residue: never a clash
      bio2Atom('N', 'ALA', 'A', 2, [0, 1.3, 0], 'N'), // |dResSeq| = 1 on the same chain: excluded
      bio2Atom('CA', 'GLY', 'A', 10, [0, 0, 2.9], 'C'), // overlap 0.5 with A1:CA
      bio2Atom('CA', 'GLY', 'B', 2, [0, 0, -3.1], 'C'), // overlap 0.3 with A1:CA -> below threshold
      bio2Atom('O', 'GLY', 'B', 1, [0, 2.2, 0], 'O'), // adjacent numbering but another chain: counts
      bio2Atom('H', 'GLY', 'B', 7, [0.3, 0.3, 0.3], 'H'), // hydrogens ignored
      bio2Atom('SG', 'CYS', 'C', 5, [50, 0, 0], 'S'),
      bio2Atom('SG', 'CYS', 'C', 30, [52.05, 0, 0], 'S'), // disulfide (2.05 A)
      bio2Atom('SG', 'CYS', 'C', 60, [50, 2.6, 0], 'S'), // 2.6 A from C5: too long for a disulfide -> clash (3.31 A from C30: overlap 0.29)
    ];
    interface Clash { chain1: string; resSeq1: number; resName1: string; atom1: string; chain2: string; resSeq2: number; resName2: string; atom2: string; distance: number; overlap: number }
    interface ClashOut { clashCount: number; clashScore: number; totalHeavyAtoms: number; worstOverlap: number; clashes: Clash[] }
    const { out } = await runBio2<{ def: ClashOut; withSS: ClashOut; top1: ClashOut; loose: ClashOut; wrapped: ClashOut; empty: ClashOut }>(
      `
      return {
        def: bio.pdb.clashes(input.atoms),
        withSS: bio.pdb.clashes(input.atoms, { excludeDisulfides: false }),
        top1: bio.pdb.clashes(input.atoms, { maxClashes: 1 }),
        loose: bio.pdb.clashes(input.atoms, { overlapThreshold: 0.25 }),
        wrapped: bio.pdb.clashes({ atoms: input.atoms }),
        empty: bio.pdb.clashes([]),
      };
    `,
      { atoms },
    );
    const label = (c: Clash) => `${c.chain1}${c.resSeq1}:${c.atom1}-${c.chain2}${c.resSeq2}:${c.atom2}`;
    // S-S 2.6 A: 3.6 - 2.6 = 1.0; N(A2)-O(B1): 3.07 - 0.9 = 2.17; C(A1)-O(B1): 3.22 - 2.2 = 1.02; C-C 2.9: 0.5
    expect(out.def.clashes.map(label)).toEqual([
      'A2:N-B1:O', 'A1:CA-B1:O', 'C5:SG-C60:SG', 'A1:CB-B1:O', 'A1:CA-A10:CA',
    ]);
    expect(out.def.clashCount).toBe(5);
    expect(out.def.totalHeavyAtoms).toBe(9);
    expect(out.def.clashScore).toBeCloseTo((5 * 1000) / 9, 9);
    expect(out.def.worstOverlap).toBeCloseTo(1.55 + 1.52 - 0.9, 9);
    expect(out.def.clashes[0]).toMatchObject({ resName1: 'ALA', resName2: 'GLY' });
    expect(out.def.clashes[0].distance).toBeCloseTo(0.9, 9);
    expect(out.def.clashes[4].overlap).toBeCloseTo(0.5, 9);
    for (let k = 1; k < out.def.clashes.length; k++) {
      expect(out.def.clashes[k - 1].overlap).toBeGreaterThanOrEqual(out.def.clashes[k].overlap);
    }
    expect(out.withSS.clashCount).toBe(6);
    expect(out.withSS.clashes.map(label)).toContain('C5:SG-C30:SG');
    expect(out.top1.clashCount).toBe(5);
    expect(out.top1.clashes.map(label)).toEqual(['A2:N-B1:O']);
    expect(out.loose.clashCount).toBe(7);
    expect(out.loose.clashes.map(label)).toContain('A1:CA-B2:CA');
    expect(out.loose.clashes.map(label)).toContain('C30:SG-C60:SG');
    expect(out.wrapped).toEqual(out.def);
    expect(out.empty).toEqual({ clashCount: 0, clashScore: 0, totalHeavyAtoms: 0, worstOverlap: 0, clashes: [] });

    const blob = bio2Blob(40);
    const ref = bio2BruteForce(blob);
    const big = await runBio2<{ text: ClashOut; arr: ClashOut; noElem: ClashOut }>(
      `return {
        text: bio.pdb.clashes(input.pdb, { maxClashes: 1000 }),
        arr: bio.pdb.clashes(input.atoms, { maxClashes: 1000 }),
        noElem: bio.pdb.clashes(input.pdbNoElem, { maxClashes: 1000 }),
      };`,
      { pdb: bio2Pdb(blob), pdbNoElem: bio2Pdb(blob, false), atoms: blob },
    );
    expect(ref.clashCount).toBeGreaterThan(20);
    expect(big.out.text.clashCount).toBe(ref.clashCount);
    expect(big.out.text.totalHeavyAtoms).toBe(blob.length);
    expect(big.out.text.worstOverlap).toBeCloseTo(ref.worstOverlap, 9);
    expect(big.out.text.clashes.length).toBe(Math.min(1000, ref.clashCount));
    expect(big.out.arr).toEqual(big.out.text);
    expect(big.out.noElem).toEqual(big.out.text);
  });

  it('sasa: exact isolated-atom areas, polar/apolar split, nPoints clamping, and occlusion', async () => {
    const lone = [bio2Atom('CA', 'ALA', 'A', 1, [0, 0, 0], 'C')];
    const pair = [...lone, bio2Atom('N', 'LYS', 'B', 5, [100, 0, 0], 'N')];
    const touching = [...lone, bio2Atom('O', 'GLY', 'A', 2, [3.0, 0, 0], 'O')];
    interface SasaOut { total: number; polar: number; apolar: number; perResidue: Array<{ chain: string; resSeq: number; resName: string; aa: string; sasa: number }> }
    const { out } = await runBio2<Record<string, SasaOut>>(
      `
      return {
        lone: bio.pdb.sasa(input.lone),
        pair: bio.pdb.sasa(input.pair),
        noProbe: bio.pdb.sasa(input.pair, { probeRadius: 0 }),
        touching: bio.pdb.sasa(input.touching),
        touchingLow: bio.pdb.sasa(input.touching, { nPoints: 3 }),
        touching12: bio.pdb.sasa(input.touching, { nPoints: 12 }),
        touchingHigh: bio.pdb.sasa(input.touching, { nPoints: 5000 }),
        touching92: bio.pdb.sasa(input.touching, { nPoints: 92.9 }),
        blobText: bio.pdb.sasa(input.blobPdb),
        blobArr: bio.pdb.sasa({ atoms: input.blob }),
        empty: bio.pdb.sasa([]),
      };
    `,
      { lone, pair, touching, blob: bio2Blob(30), blobPdb: bio2Pdb(bio2Blob(30)) },
    );
    const sphere = (r: number) => 4 * Math.PI * r * r;
    expect(out.lone.total).toBeCloseTo(sphere(1.7 + 1.4), 9);
    expect(out.lone.apolar).toBeCloseTo(out.lone.total, 12);
    expect(out.lone.polar).toBe(0);
    expect(out.pair.total).toBeCloseTo(sphere(3.1) + sphere(1.55 + 1.4), 9);
    expect(out.pair.polar).toBeCloseTo(sphere(2.95), 9);
    expect(out.pair.perResidue).toEqual([
      { chain: 'A', resSeq: 1, resName: 'ALA', aa: 'A', sasa: out.pair.apolar },
      { chain: 'B', resSeq: 5, resName: 'LYS', aa: 'K', sasa: out.pair.polar },
    ]);
    expect(out.noProbe.total).toBeCloseTo(sphere(1.7) + sphere(1.55), 9);
    // Two spheres 3.0 A apart occlude each other: analytic exposed cap fraction (1 + h/R)/2
    const capExposed = (ri: number, rj: number, d: number) =>
      sphere(ri) * 0.5 * (1 + (d * d + ri * ri - rj * rj) / (2 * d * ri));
    const analytic = capExposed(3.1, 2.92, 3.0) + capExposed(2.92, 3.1, 3.0);
    expect(out.touching.total).toBeLessThan(sphere(3.1) + sphere(2.92));
    expect(Math.abs(out.touching.total - analytic) / analytic).toBeLessThan(0.05);
    expect(Math.abs(out.touching92.total - analytic) / analytic).toBeLessThan(0.03);
    expect(out.touchingLow).toEqual(out.touching12); // clamped up to 12
    expect(out.touchingHigh).toEqual(out.touching92); // clamped down to 92
    expect(out.touching.total).toBeCloseTo(out.touching.polar + out.touching.apolar, 9);
    expect(out.blobArr).toEqual(out.blobText);
    expect(out.blobText.perResidue.length).toBe(60);
    expect(out.blobText.perResidue.reduce((s, r) => s + r.sasa, 0)).toBeCloseTo(out.blobText.total, 6);
    expect(out.blobText.total).toBeGreaterThan(1000);
    expect(out.empty).toEqual({ total: 0, polar: 0, apolar: 0, perResidue: [] });
  });

  it('interface: contacts, H-bonds, salt bridges, clashes, and exact buried SASA', async () => {
    const atoms: Bio2Atom[] = [
      bio2Atom('OD1', 'ASP', 'A', 10, [0, 0, 0], 'O'),
      bio2Atom('CG', 'ASP', 'A', 10, [-1.2, 0.3, 0], 'C'),
      bio2Atom('NZ', 'LYS', 'B', 20, [2.8, 0, 0], 'N'), // H-bond + salt bridge with ASP OD1
      bio2Atom('NE2', 'HIS', 'A', 11, [0, 20, 0], 'N'),
      bio2Atom('OE2', 'GLU', 'B', 21, [0, 23.8, 0], 'O'), // salt bridge (3.8 A) but beyond the 3.5 A H-bond cutoff
      bio2Atom('OG', 'SER', 'A', 12, [0, 40, 0], 'O'),
      bio2Atom('N', 'GLY', 'B', 22, [0, 43.1, 0], 'N'), // plain H-bond, no salt bridge
      bio2Atom('CB', 'ALA', 'A', 13, [0, 60, 0], 'C'),
      bio2Atom('CB', 'ALA', 'B', 23, [0, 62.0, 0], 'C'), // 2.0 A: steric clash (overlap 1.4)
      bio2Atom('CA', 'ALA', 'B', 24, [0, 64.4, 0], 'C'), // 4.4 A from A13:CB -> contact only
      bio2Atom('CA', 'GLY', 'C', 1, [0.5, 0.5, 0.5], 'C'), // third chain: ignored entirely
    ];
    interface Pair { chain1: string; resSeq1: number; atom1: string; chain2: string; resSeq2: number; atom2: string; distance: number; overlap?: number }
    interface IfaceOut {
      atomsA: number; atomsB: number; contactCount: number; residueContacts: number;
      interfaceResiduesA: Array<{ chain: string; resSeq: number; resName: string; aa: string }>;
      interfaceResiduesB: Array<{ chain: string; resSeq: number; resName: string; aa: string }>;
      buriedSasa: number; hbondCount: number; hbonds: Pair[]; saltBridgeCount: number; saltBridges: Pair[];
      interfaceClashCount: number; interfaceClashes: Pair[];
    }
    const { out } = await runBio2<{ ab: IfaceOut; ba: IfaceOut; capped: IfaceOut; errors: string[] }>(
      `
      const errors = [];
      for (const args of [[["A"], ["A"]], [["A", "B"], ["B"]], [[], ["B"]], [["A"], []], [["A"], ["Z"]], ["A", 5], [[""], ["B"]]]) {
        try { bio.pdb.interface(input.atoms, args[0], args[1]); errors.push("no-throw"); }
        catch (e) { errors.push(e.name); }
      }
      return {
        ab: bio.pdb.interface(input.atoms, ["A"], ["B"]),
        ba: bio.pdb.interface(input.atoms, "B", "A"),
        capped: bio.pdb.interface(input.atoms, ["A"], ["B"], { maxItems: 1, hbondCutoff: 4.0 }),
        errors,
      };
    `,
      { atoms },
    );
    const label = (p: Pair) => `${p.chain1}${p.resSeq1}:${p.atom1}-${p.chain2}${p.resSeq2}:${p.atom2}`;
    expect(out.ab.atomsA).toBe(5);
    expect(out.ab.atomsB).toBe(5);
    // contacts <= 4.5 A: OD1-NZ, CG-NZ (4.01), NE2-OE2, OG-N, CB-CB, A13:CB-B24:CA, and nothing else
    expect(out.ab.contactCount).toBe(6);
    expect(out.ab.residueContacts).toBe(5);
    expect(out.ab.interfaceResiduesA.map((r) => `${r.chain}${r.resSeq}${r.aa}`)).toEqual(['A10D', 'A11H', 'A12S', 'A13A']);
    expect(out.ab.interfaceResiduesB.map((r) => `${r.chain}${r.resSeq}${r.aa}`)).toEqual(['B20K', 'B21E', 'B22G', 'B23A', 'B24A']);
    expect(out.ab.hbondCount).toBe(2);
    expect(out.ab.hbonds.map(label)).toEqual(['A10:OD1-B20:NZ', 'A12:OG-B22:N']);
    expect(out.ab.hbonds[0].distance).toBeCloseTo(2.8, 9);
    expect(out.ab.saltBridgeCount).toBe(2);
    expect(out.ab.saltBridges.map(label)).toEqual(['A10:OD1-B20:NZ', 'A11:NE2-B21:OE2']);
    expect(out.ab.interfaceClashCount).toBe(1);
    expect(out.ab.interfaceClashes.map(label)).toEqual(['A13:CB-B23:CB']);
    expect(out.ab.interfaceClashes[0].overlap).toBeCloseTo(1.4, 9);
    expect(out.ab.buriedSasa).toBeGreaterThan(0);
    // Swapping the sets mirrors every pair and leaves the symmetric quantities unchanged
    expect(out.ba.contactCount).toBe(6);
    expect(out.ba.buriedSasa).toBeCloseTo(out.ab.buriedSasa, 9);
    expect(out.ba.saltBridges.map(label)).toEqual(['B20:NZ-A10:OD1', 'B21:OE2-A11:NE2']);
    expect(out.capped.hbondCount).toBe(3);
    expect(out.capped.hbonds.map(label)).toEqual(['A10:OD1-B20:NZ']);
    expect(out.errors).toEqual(['RangeError', 'RangeError', 'RangeError', 'RangeError', 'Error', 'TypeError', 'TypeError']);

    const blob = bio2Blob(40);
    const ref = bio2BruteForce(blob);
    const big = await runBio2<{ iface: IfaceOut; full: number; sasaA: number; sasaB: number; sasaAB: number; n92: number; full92: number }>(
      `
      const atoms = bio.pdb.atoms(input.pdb);
      const a = atoms.filter((x) => x.chain === "A");
      const b = atoms.filter((x) => x.chain === "B");
      const sasaA = bio.pdb.sasa(a).total, sasaB = bio.pdb.sasa(b).total, sasaAB = bio.pdb.sasa(atoms).total;
      const o92 = { nPoints: 92 };
      return {
        iface: bio.pdb.interface(input.pdb, ["A"], ["B"], { maxItems: 1000 }),
        sasaA, sasaB, sasaAB,
        full: (sasaA + sasaB - sasaAB) / 2,
        n92: bio.pdb.interface(atoms, ["A"], ["B"], o92).buriedSasa,
        full92: (bio.pdb.sasa(a, o92).total + bio.pdb.sasa(b, o92).total - bio.pdb.sasa(atoms, o92).total) / 2,
      };
    `,
      { pdb: bio2Pdb(blob) },
    );
    expect(ref.contactCount).toBeGreaterThan(50);
    expect(big.out.iface.contactCount).toBe(ref.contactCount);
    expect(big.out.iface.residueContacts).toBe(ref.residueContacts);
    expect(big.out.iface.hbondCount).toBe(ref.hbondCount);
    expect(big.out.iface.hbonds.length).toBe(ref.hbondCount);
    expect(big.out.iface.interfaceClashCount).toBe(ref.interfaceClashCount);
    expect(big.out.iface.buriedSasa).toBeGreaterThan(100);
    expect(big.out.iface.buriedSasa).toBeCloseTo(big.out.full, 6);
    expect(big.out.n92).toBeCloseTo(big.out.full92, 6);
    for (let k = 1; k < big.out.iface.hbonds.length; k++) {
      expect(big.out.iface.hbonds[k - 1].distance).toBeLessThanOrEqual(big.out.iface.hbonds[k].distance);
    }
  });

  it('kabsch: recovers rigid transforms, stays a proper rotation under reflection, and survives degenerate inputs', async () => {
    const a = bio2Trace(60);
    const R = bio2Rotation([1, -2, 0.5], 2.1);
    const t: Vec3 = [12.5, -40.25, 7];
    const b = bio2Transform(a, R, t);
    const mirrored = a.map((p) => ({ ...p, x: -p.x }));
    const planar = bio2Trace(30, { seed: 5 }).map((p) => ({ ...p, z: 0 }));
    const planarMirrored = planar.map((p) => ({ ...p, x: -p.x }));
    const line = Array.from({ length: 12 }, (_, k) => bio2Atom('CA', 'GLY', 'A', k + 1, [k * 3.8, 0, 0], 'C'));
    const lineRotated = bio2Transform(line, bio2Rotation([0, 1, 1], 1.1), [3, 4, 5]);
    const point = Array.from({ length: 5 }, (_, k) => bio2Atom('CA', 'GLY', 'A', k + 1, [1, 2, 3], 'C'));
    const noisy = b.map((p, k) => ({ ...p, x: p.x + 0.4 * Math.sin(k * 1.7), y: p.y + 0.4 * Math.cos(k * 2.3), z: p.z + 0.3 * Math.sin(k * 0.9 + 1) }));
    interface Kab { rmsd: number; tmScore: number; nAligned: number; d0: number; polymerType: string; atom: string; lengthNorm: number; alignBy: string; rotation: number[][]; translation: number[] }
    const { out } = await runBio2<Record<string, Kab>>(
      `
      const k = bio.pdb.kabsch;
      return {
        self: k(input.a, input.a),
        moved: k(input.a, input.b),
        noisy: k(input.a, input.noisy),
        mirrored: k(input.a, input.mirrored),
        planar: k(input.planar, input.planarMirrored),
        line: k(input.line, input.lineRotated),
        point: k(input.point, input.point),
        single: k(input.a.slice(0, 1), input.b.slice(0, 1)),
        two: k(input.a.slice(0, 2), input.b.slice(0, 2)),
        subset: k(input.a.slice(10, 40), input.b),
        subsetNorm: k(input.a.slice(10, 40), input.b, { lengthNorm: 30 }),
        byIndex: k(input.a.slice(10, 40), input.b, { alignBy: "index" }),
        text: k(input.pdbA, input.pdbB),
      };
    `,
      { a, b, noisy, mirrored, planar, planarMirrored, line, lineRotated, point, pdbA: bio2Pdb(a), pdbB: bio2Pdb(b.map((p) => ({ ...p, x: round3(p.x), y: round3(p.y), z: round3(p.z) }))) },
    );
    const d0 = 1.24 * Math.cbrt(60 - 15) - 1.8;
    expect(out.self.rmsd).toBeLessThan(1e-9);
    expect(out.self.tmScore).toBeCloseTo(1, 12);
    expect(out.self).toMatchObject({ nAligned: 60, polymerType: 'protein', atom: 'CA', lengthNorm: 60, alignBy: 'key' });
    expect(out.self.d0).toBeCloseTo(d0, 12);
    expect(out.moved.rmsd).toBeLessThan(1e-9);
    expect(out.moved.tmScore).toBeCloseTo(1, 9);
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) expect(out.moved.rotation[r][c]).toBeCloseTo(R[r][c], 9);
      expect(out.moved.translation[r]).toBeCloseTo(t[r], 8);
    }
    // Host-side check of the reported superposition: rmsd and TM-score recomputed from R, t
    const applied = bio2Transform(a, out.noisy.rotation, out.noisy.translation as Vec3);
    const d2 = applied.map((p, k) => (p.x - noisy[k].x) ** 2 + (p.y - noisy[k].y) ** 2 + (p.z - noisy[k].z) ** 2);
    expect(out.noisy.rmsd).toBeCloseTo(Math.sqrt(d2.reduce((s, v) => s + v, 0) / 60), 9);
    expect(out.noisy.tmScore).toBeCloseTo(d2.reduce((s, v) => s + 1 / (1 + v / (d0 * d0)), 0) / 60, 9);
    expect(out.noisy.rmsd).toBeGreaterThan(0.2);
    expect(out.noisy.rmsd).toBeLessThan(0.7);
    // A mirror image cannot be superposed by a proper rotation
    expect(out.mirrored.rmsd).toBeGreaterThan(1);
    expect(out.mirrored.tmScore).toBeLessThan(0.9);
    // ...but a planar point set can (a 3D flip), which exercises the rank-2 + reflection path
    expect(out.planar.rmsd).toBeLessThan(1e-6);
    expect(out.line.rmsd).toBeLessThan(1e-6);
    expect(out.point.rmsd).toBe(0);
    expect(out.single).toMatchObject({ rmsd: 0, nAligned: 1, d0: 0.5 });
    expect(out.single.tmScore).toBeCloseTo(1, 12);
    expect(out.two.rmsd).toBeLessThan(1e-9);
    for (const key of Object.keys(out)) {
      const k = out[key];
      const flat = [k.rmsd, k.tmScore, k.d0, ...k.rotation.flat(), ...k.translation];
      expect(flat.every((v) => typeof v === 'number' && Number.isFinite(v)), key).toBe(true);
      expect(bio2Det(k.rotation), key).toBeCloseTo(1, 9);
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          const dot = k.rotation[r][0] * k.rotation[c][0] + k.rotation[r][1] * k.rotation[c][1] + k.rotation[r][2] * k.rotation[c][2];
          expect(dot, key).toBeCloseTo(r === c ? 1 : 0, 9);
        }
      }
    }
    // Residue-key pairing: 30 of 60 residues matched by (chain, resSeq); TM normalised by lenB or lengthNorm
    expect(out.subset).toMatchObject({ nAligned: 30, alignBy: 'key', lengthNorm: 60 });
    expect(out.subset.rmsd).toBeLessThan(1e-9);
    expect(out.subset.tmScore).toBeCloseTo(0.5, 9);
    expect(out.subsetNorm.tmScore).toBeCloseTo(1, 9);
    expect(out.subsetNorm.d0).toBeCloseTo(1.24 * Math.cbrt(15) - 1.8, 12);
    expect(out.byIndex.alignBy).toBe('index');
    expect(out.byIndex.rmsd).toBeGreaterThan(1); // residues 11-40 forced onto 1-30
    expect(out.text.rmsd).toBeLessThan(2e-3); // 3-decimal PDB rounding only
    expect(out.text.nAligned).toBe(60);
  });

  it('kabsch: polymer auto-detection (CA vs RNA C1\'), d0 tables, pairing fallbacks, and option errors', async () => {
    const rna = (n: number) => bio2Trace(n, { atom: "C1'", resName: 'G', seed: 3 });
    const withCalcium = [
      bio2Atom('CA', 'CA', 'A', 900, [50, 50, 50], 'CA'),
      ...bio2Trace(25, { atom: "C1'", resName: 'A', seed: 9 }),
    ];
    const { out } = await runBio2<{
      rnaD0: number[]; proteinD0: number[]; rna: Record<string, unknown>; star: Record<string, unknown>;
      forcedProtein: number; pOverride: Record<string, unknown>; calcium: Record<string, unknown>;
      resSeqMatch: Record<string, unknown>; indexFallback: Record<string, unknown>; chainPick: Record<string, unknown>;
      errors: string[];
    }>(
      `
      const k = bio.pdb.kabsch;
      const pick = (r) => ({ rmsd: r.rmsd, nAligned: r.nAligned, polymerType: r.polymerType, atom: r.atom, alignBy: r.alignBy, d0: r.d0 });
      const errors = [];
      for (const f of [
        () => k(input.protein, input.rna[5]),
        () => k([], []),
        () => k(input.protein, input.protein, { polymerType: "dna" }),
        () => k(input.protein, input.protein, { alignBy: "sequence" }),
        () => k(input.protein, input.protein, { lengthNorm: 0 }),
        () => k(input.protein, input.protein, { lengthNorm: NaN }),
        () => k(input.protein, input.protein, { atom: 7 }),
        () => k(input.protein, input.protein, { chainA: "Q" }),
        () => k(input.protein, input.shifted, { alignBy: "key" }),
        () => k(input.protein),
      ]) { try { f(); errors.push("no-throw"); } catch (e) { errors.push(e.name); } }
      return {
        rnaD0: input.rna.map((r) => k(r, r).d0),
        proteinD0: [k(input.protein.slice(0, 20), input.protein.slice(0, 20)).d0, k(input.protein.slice(0, 22), input.protein.slice(0, 22)).d0, k(input.protein, input.protein).d0],
        rna: pick(k(input.rna[5], input.rna[5])),
        star: pick(k(input.star, input.rna[5])),
        forcedProtein: k(input.rna[5], input.rna[5], { polymerType: "protein", atom: "C1'" }).d0,
        pOverride: pick(k(input.phosphate, input.phosphate, { atom: "P" })),
        calcium: pick(k(input.withCalcium, input.withCalcium)),
        resSeqMatch: pick(k(input.protein, input.chainB)),
        indexFallback: pick(k(input.protein, input.shifted)),
        chainPick: pick(k(input.twoChains, input.twoChains, { chainA: "B", chainB: "B" })),
        errors,
      };
    `,
      {
        rna: [10, 14, 18, 22, 26, 40].map(rna),
        star: rna(40).map((p) => ({ ...p, name: 'C1*' })),
        phosphate: bio2Trace(40, { atom: 'P', resName: 'U' }).map((p) => ({ ...p, element: 'P' })),
        protein: bio2Trace(100),
        chainB: bio2Trace(100, { chain: 'B' }),
        shifted: bio2Trace(100, { chain: 'B', firstResSeq: 501 }),
        twoChains: [...bio2Trace(30), ...bio2Trace(12, { chain: 'B', seed: 4 })],
        withCalcium,
      },
    );
    const expectedRna = [0.3, 0.4, 0.5, 0.6, 0.7, 0.6 * Math.sqrt(40 - 0.5) - 2.5];
    out.rnaD0.forEach((v, k) => expect(v).toBeCloseTo(expectedRna[k], 12));
    expect(out.proteinD0[0]).toBe(0.5);
    expect(out.proteinD0[1]).toBeCloseTo(1.24 * Math.cbrt(7) - 1.8, 12);
    expect(out.proteinD0[2]).toBeCloseTo(1.24 * Math.cbrt(85) - 1.8, 12);
    expect(out.rna).toMatchObject({ polymerType: 'rna', atom: "C1'", nAligned: 40, alignBy: 'key' });
    expect(out.star).toMatchObject({ polymerType: 'rna', atom: "C1'", nAligned: 40 }); // legacy C1* naming
    expect(out.forcedProtein).toBeCloseTo(1.24 * Math.cbrt(25) - 1.8, 12);
    expect(out.pOverride).toMatchObject({ polymerType: 'rna', atom: 'P', nAligned: 40 });
    expect(out.calcium).toMatchObject({ polymerType: 'rna', atom: "C1'", nAligned: 25 }); // a calcium ion is not a CA trace
    expect(out.resSeqMatch).toMatchObject({ alignBy: 'resSeq', nAligned: 100 });
    expect(out.resSeqMatch.rmsd as number).toBeLessThan(1e-9);
    expect(out.indexFallback).toMatchObject({ alignBy: 'index', nAligned: 100 });
    expect(out.chainPick).toMatchObject({ nAligned: 12, d0: 0.5 });
    expect(out.errors).toEqual([
      'Error', 'Error', 'RangeError', 'RangeError', 'RangeError', 'RangeError', 'TypeError', 'Error', 'Error', 'TypeError',
    ]);
  });

  it('rnaPairs: Watson-Crick / wobble detection, greedy 1-to-1 choice, and pseudoknot dot-bracket', async () => {
    //            0    1    2    3    4    5    6      7    8    9    10   11   12   13   14   15
    const seq = ['G', 'A', 'A', 'A', 'A', 'G', 'CYT', 'A', 'A', 'PSU', 'C', 'A', 'A', 'A', 'GUA', 'U'];
    const kn = bio2Rna(seq);
    kn.pair(0, 10); // G-C, 3 H-bonds
    kn.pair(1, 9); // A-PSU (U), 2 H-bonds
    kn.pair(5, 15); // G-U wobble, crosses the first helix
    kn.pair(6, 14); // C-G written 5'-pyrimidine first (CYT / GUA aliases)
    const knot = kn.atoms();

    // Greedy: G0 can pair with C5 (3 H-bonds) or C9 (2 H-bonds); C9 must stay unpaired.
    const gr = bio2Rna(['G', 'A', 'A', 'A', 'A', 'C', 'A', 'A', 'A', 'C']);
    gr.pair(0, 5);
    gr.add(9, "C1'", [0, 0, 10]);
    gr.add(9, 'N4', [3.8, -2.5, 3.0]);
    gr.add(9, 'N3', [3.8, 0, 3.0]);
    gr.markPlaced(9);
    const greedy = gr.atoms();

    // Sequence-separation rule: i/i+2 on one chain is rejected, the same geometry across chains is kept.
    const near = bio2Rna(['G', 'A', 'C']);
    near.pair(0, 2);
    const cross = bio2Rna(['G', 'A', 'C'], (k) => (k === 2 ? 'B' : 'A'));
    cross.pair(0, 2);
    const weak = bio2Rna(['G', 'A', 'A', 'A', 'C']);
    weak.pair(0, 4, 1); // a single H-bond is not a pair
    const dna = bio2Rna(['DG', 'DA', 'DA', 'DA', 'DC']);
    dna.pair(0, 4);
    // Five crossing helices: the fifth cannot be drawn with four bracket families
    const deepSeq = Array.from({ length: 10 }, (_, k) => (k < 5 ? 'G' : 'C'));
    const deep = bio2Rna(deepSeq);
    for (let k = 0; k < 5; k++) deep.pair(k, 5 + k);

    interface RnaPair { i: number; j: number; chain1: string; resSeq1: number; base1: string; chain2: string; resSeq2: number; base2: string; type: string; c1Distance: number; hbondCount: number; meanHbondDistance: number }
    interface RnaOut { pairCount: number; wcCount: number; guCount: number; pairs: RnaPair[]; dotBracket: string; sequence: string }
    const { out } = await runBio2<Record<string, RnaOut>>(
      `
      const out = {};
      for (const k of Object.keys(input)) out[k] = bio.pdb.rnaPairs(input[k]);
      out.knotText = bio.pdb.rnaPairs(bio.pdb.atoms(input.knotPdb));
      out.knotStrict = bio.pdb.rnaPairs(input.knot, { hbondCutoff: 2.5 });
      out.knotNarrow = bio.pdb.rnaPairs(input.knot, { c1Min: 11, c1Max: 12 });
      delete out.knotPdb;
      return out;
    `,
      { knot, knotPdb: bio2Pdb(knot), greedy, near: near.atoms(), cross: cross.atoms(), weak: weak.atoms(), dna: dna.atoms(), deep: deep.atoms(), protein: bio2Blob(5) },
    );
    expect(out.knot.sequence).toBe('GAAAAGCAAUCAAAGU');
    expect(out.knot.dotBracket).toBe('((...[[..))...]]');
    expect(out.knot).toMatchObject({ pairCount: 4, wcCount: 3, guCount: 1 });
    expect(out.knot.pairs.map((p) => `${p.i}-${p.j}:${p.base1}${p.base2}:${p.type}:${p.hbondCount}`)).toEqual([
      '0-10:GC:WC:3', '1-9:AU:WC:2', '5-15:GU:GU:2', '6-14:CG:WC:3',
    ]);
    expect(out.knot.pairs[0]).toMatchObject({ chain1: 'A', resSeq1: 1, chain2: 'A', resSeq2: 11 });
    expect(out.knot.pairs[0].c1Distance).toBeCloseTo(10.5, 9);
    expect(out.knot.pairs[0].meanHbondDistance).toBeCloseTo(2.9, 9);
    expect(out.knotText).toEqual(out.knot);
    expect(out.knotStrict.pairCount).toBe(0);
    expect(out.knotStrict.dotBracket).toBe('................');
    expect(out.knotNarrow.pairCount).toBe(0);
    expect(out.greedy.pairs.map((p) => `${p.i}-${p.j}:${p.hbondCount}`)).toEqual(['0-5:3']);
    expect(out.greedy.dotBracket).toBe('(....)....');
    expect(out.near.pairCount).toBe(0);
    expect(out.cross.pairs.map((p) => `${p.chain1}${p.resSeq1}-${p.chain2}${p.resSeq2}`)).toEqual(['A1-B3']);
    expect(out.cross.dotBracket).toBe('(.)');
    expect(out.weak.pairCount).toBe(0);
    expect(out.dna).toMatchObject({ pairCount: 0, sequence: '', dotBracket: '' });
    expect(out.deep.pairCount).toBe(5);
    expect(out.deep.dotBracket).toBe('([{<.)]}>.');
    expect(out.protein).toEqual({ pairCount: 0, wcCount: 0, guCount: 0, pairs: [], dotBracket: '', sequence: '' });
  });

  it("rnaBackbone: O3'-P bond statistics and chain-break reporting", async () => {
    const atoms: Bio2Atom[] = [];
    const nt = (chain: string, resSeq: number, x: number, opts: { o3?: number | null; p?: boolean; resName?: string } = {}) => {
      const resName = opts.resName ?? 'A';
      if (opts.p !== false) atoms.push(bio2Atom('P', resName, chain, resSeq, [x, 0, 0], 'P'));
      atoms.push(bio2Atom("C1'", resName, chain, resSeq, [x + 2, 3, 0], 'C'));
      if (opts.o3 !== null) atoms.push(bio2Atom("O3'", resName, chain, resSeq, [x + 6 - (opts.o3 ?? 1.6), 0, 0], 'O'));
    };
    // chain A: bonds 1.6, 1.5, 1.7, then a 3.5 A stretch (long), a 1.0 A squeeze (short), a missing P, a missing O3'
    nt('A', 1, 0);
    nt('A', 2, 6, { o3: 1.5 });
    nt('A', 3, 12, { o3: 1.7 });
    nt('A', 4, 18, { o3: 3.5 });
    nt('A', 5, 24, { o3: 1.0 });
    nt('A', 6, 30);
    nt('A', 7, 36, { p: false, o3: null, resName: 'PSU' });
    nt('A', 8, 42);
    // numbering gap with atoms present is still measured (and far too long); gap without atoms is not a break
    nt('A', 20, 100, { o3: null });
    nt('A', 30, 106);
    // chain B (DNA): one clean bond; the A->B boundary is never bonded
    nt('B', 1, 200, { resName: 'DA' });
    nt('B', 2, 206, { resName: 'DT' });
    interface Bb { nBonds: number; median: number; min: number; max: number; mean: number; breakCount: number; breaks: Array<{ chain: string; resSeq1: number; resName1: string; resSeq2: number; resName2: string; distance: number | null; reason: string }> }
    const { out } = await runBio2<{ def: Bb; tight: Bb; capped: Bb; text: Bb; empty: Bb; protein: Bb; errors: string[] }>(
      `
      const errors = [];
      for (const o of [{ minBond: 3, maxBond: 2 }, { maxBond: Infinity }, { minBond: "1" }, 5]) {
        try { bio.pdb.rnaBackbone(input.atoms, o); errors.push("no-throw"); } catch (e) { errors.push(e.name); }
      }
      return {
        def: bio.pdb.rnaBackbone(input.atoms),
        tight: bio.pdb.rnaBackbone(input.atoms, { minBond: 1.55, maxBond: 1.65 }),
        capped: bio.pdb.rnaBackbone(input.atoms, { maxBreaks: 2 }),
        text: bio.pdb.rnaBackbone(input.pdb),
        empty: bio.pdb.rnaBackbone([]),
        protein: bio.pdb.rnaBackbone(input.protein),
        errors,
      };
    `,
      { atoms, pdb: bio2Pdb(atoms), protein: bio2Blob(5) },
    );
    // measured: 1-2 1.6, 2-3 1.5, 3-4 1.7, 4-5 3.5, 5-6 1.0, 8-20 (58 - 46.4 = 53.6... see below), B1-B2 1.6
    const lengths = [1.6, 1.5, 1.7, 3.5, 1.0, 100 - (42 + 6 - 1.6), 1.6].sort((p, q) => p - q);
    expect(out.def.nBonds).toBe(7);
    expect(out.def.min).toBeCloseTo(1.0, 9);
    expect(out.def.max).toBeCloseTo(lengths[6], 9);
    expect(out.def.median).toBeCloseTo(1.6, 9);
    expect(out.def.mean).toBeCloseTo(lengths.reduce((s, v) => s + v, 0) / 7, 9);
    expect(out.def.breaks.map((b) => `${b.chain}${b.resSeq1}-${b.resSeq2}:${b.reason}`)).toEqual([
      'A4-5:long', 'A5-6:short', 'A6-7:missing-atom', 'A7-8:missing-atom', 'A8-20:long',
    ]);
    expect(out.def.breakCount).toBe(5);
    expect(out.def.breaks[0].distance).toBeCloseTo(3.5, 9);
    expect(out.def.breaks[2]).toMatchObject({ distance: null, resName1: 'A', resName2: 'PSU' });
    expect(out.tight.breakCount).toBe(7); // + 2-3 (1.5 short) and 3-4 (1.7 long)
    expect(out.capped.breakCount).toBe(5);
    expect(out.capped.breaks.length).toBe(2);
    expect(out.text).toEqual(out.def);
    const zero = { nBonds: 0, median: 0, min: 0, max: 0, mean: 0, breakCount: 0, breaks: [] };
    expect(out.empty).toEqual(zero);
    expect(out.protein).toEqual(zero);
    expect(out.errors).toEqual(['RangeError', 'RangeError', 'RangeError', 'TypeError']);
  });

  it('is deterministic: identical output JSON and fuelUsed across repeated runs', async () => {
    const blob = bio2Blob(40);
    const kn = bio2Rna(['G', 'A', 'A', 'A', 'C']);
    kn.pair(0, 4);
    const code = `
      const p = bio.pdb.atoms(input.pdb);
      const first = bio.pdb.sasa(p);
      first.perResidue.length = 0; // results are plain fresh objects: mutating one cannot leak into the next call
      first.total = -1;
      return {
        clashes: bio.pdb.clashes(p),
        sasa: bio.pdb.sasa(p),
        iface: bio.pdb.interface(p, ["A"], ["B"]),
        kabsch: bio.pdb.kabsch(p, input.pdb),
        pairs: bio.pdb.rnaPairs(input.rna),
        backbone: bio.pdb.rnaBackbone(input.rna),
        frozenResult: Object.isFrozen(first),
      };
    `;
    const input = { pdb: bio2Pdb(blob), rna: kn.atoms() };
    const r1 = await host.run(makeRequest(code, input));
    const r2 = await host.run(makeRequest(code, input, { seed: 999 }));
    expect(r1.ok).toBe(true);
    expect(r2.ok).toBe(true);
    if (!r1.ok || !r2.ok) return;
    expect(r1.outputJson).toBe(r2.outputJson);
    expect(r1.fuelUsed).toBe(r2.fuelUsed);
    const out = JSON.parse(r1.outputJson);
    expect(out.sasa.total).toBeGreaterThan(0);
    expect(out.sasa.perResidue.length).toBe(80);
    expect(out.frozenResult).toBe(false);
    expect(out.kabsch.rmsd).toBeLessThan(1e-9);
    expect(out.pairs.dotBracket).toBe('(...)');
  });

  it('deep-freezes every new helper: bio.pdb.kabsch = null (and friends) throw', async () => {
    const { out } = await runBio2<{ errs: string[]; frozen: boolean[]; alive: string[] }>(`
      const names = ["atoms", "clashes", "sasa", "interface", "kabsch", "rnaPairs", "rnaBackbone"];
      const errs = [];
      const attempts = [
        () => { bio.pdb.kabsch = null; },
        () => { bio.pdb.clashes = () => ({ clashCount: 0 }); },
        () => { delete bio.pdb.sasa; },
        () => { bio.pdb.interface.backdoor = 1; },
        () => { bio.pdb.rnaPairs.call = null; },
        () => { bio.pdb.extra = 1; },
        () => { Object.defineProperty(bio.pdb, "rnaBackbone", { value: null }); },
        () => { Object.setPrototypeOf(bio.pdb, { evil: true }); },
        () => { bio.version = "bio@999"; },
      ];
      for (const f of attempts) {
        try { f(); errs.push("no-throw"); } catch (e) { errs.push(e instanceof TypeError ? "TypeError" : String(e)); }
      }
      return {
        errs,
        frozen: [Object.isFrozen(bio), Object.isFrozen(bio.pdb)].concat(names.map((n) => Object.isFrozen(bio.pdb[n]))),
        alive: names.map((n) => typeof bio.pdb[n]).concat([bio.version]),
      };
    `);
    expect(out.errs).toEqual(new Array(9).fill('TypeError'));
    expect(out.frozen).toEqual(new Array(9).fill(true));
    expect(out.alive).toEqual([...new Array(7).fill('function'), 'bio@2']);
  });

  it('rejects hostile inputs with ordinary typed errors and never corrupts lookup tables', async () => {
    const { out } = await runBio2<{ rows: Record<string, string[]>; weird: unknown; tooMany: string[]; after: number }>(
      `
      const good = input.good;
      const at = (patch) => [Object.assign({}, good[0], patch), good[1]];
      const bad = {
        number: 42, nul: null, undef: undefined, bool: true, emptyObj: {}, atomsNotArray: { atoms: "ATOM" },
        fn: () => 1, holes: [undefined, undefined], strings: ["ATOM"], nested: [[1, 2, 3]],
        nanCoord: at({ x: NaN }), infCoord: at({ y: Infinity }), hugeCoord: at({ z: 1e9 }), strCoord: at({ x: "1" }),
        noName: at({ name: undefined }), emptyName: at({ name: "   " }), longName: at({ name: "ABCDEFGHIJKLMNOP" }),
        fracResSeq: at({ resSeq: 1.5 }), nanResSeq: at({ resSeq: NaN }), strResSeq: at({ resSeq: "7" }),
        nulText: "ATOM\\u0000",
      };
      const calls = {
        clashes: (x) => bio.pdb.clashes(x),
        sasa: (x) => bio.pdb.sasa(x),
        interface: (x) => bio.pdb.interface(x, ["A"], ["B"]),
        kabschA: (x) => bio.pdb.kabsch(x, good),
        kabschB: (x) => bio.pdb.kabsch(good, x),
        rnaPairs: (x) => bio.pdb.rnaPairs(x),
        rnaBackbone: (x) => bio.pdb.rnaBackbone(x),
      };
      const rows = {};
      for (const c of Object.keys(calls)) {
        rows[c] = [];
        for (const b of Object.keys(bad)) {
          try { calls[c](bad[b]); rows[c].push(b + ":no-throw"); }
          catch (e) { rows[c].push(e instanceof TypeError || e instanceof RangeError || (e instanceof Error && e.name === "Error") ? "ok" : b + ":" + String(e)); }
        }
        for (const o of [[], "x", 7, { nPoints: NaN }, { nPoints: "42" }, { overlapThreshold: -1 }, { overlapThreshold: Infinity },
                         { probeRadius: 99 }, { contactCutoff: NaN }, { maxClashes: NaN }, { maxItems: "9" }, { hbondCutoff: 1e9 },
                         { c1Min: 20, c1Max: 5 }, { minBond: NaN }, { lengthNorm: -3 }, { atom: "" }]) {
          try {
            if (c === "interface") bio.pdb.interface(input.two, ["A"], ["B"], o);
            else if (c.startsWith("kabsch")) bio.pdb.kabsch(good, good, o);
            else bio.pdb[c](good, o);
          } catch (e) {
            if (!(e instanceof TypeError || e instanceof RangeError)) rows[c].push("opts:" + String(e));
          }
        }
      }
      // Prototype-shaped names must behave like any unknown residue / atom / chain
      const weirdAtoms = ["__proto__", "constructor", "toString", "hasOwnProperty", "valueOf"].map((w, k) => ({
        name: w.slice(0, 8), resName: w, chain: w, resSeq: k + 1, iCode: w, element: w, x: k * 1.0, y: 0, z: 0,
      }));
      const weird = {
        clashes: bio.pdb.clashes(weirdAtoms).totalHeavyAtoms,
        sasaLetters: bio.pdb.sasa(weirdAtoms).perResidue.map((r) => r.aa).join(""),
        pairs: bio.pdb.rnaPairs(weirdAtoms).pairCount,
        bonds: bio.pdb.rnaBackbone(weirdAtoms).nBonds,
        chains: (() => { try { return bio.pdb.interface(weirdAtoms, ["__proto__"], ["constructor"]).contactCount; } catch (e) { return e.name; } })(),
        polluted: ({}).evil === undefined && Object.prototype.x === undefined,
      };
      const tooMany = [];
      const many = new Array(50001).fill(good[0]);
      const manyRes = []; for (let k = 0; k < 5001; k++) manyRes.push({ name: "CA", resName: "GLY", chain: "A", resSeq: k, x: k * 4, y: 0, z: 0 });
      for (const f of [() => bio.pdb.clashes(many), () => bio.pdb.sasa({ atoms: many }), () => bio.pdb.kabsch(many, good),
                       () => bio.pdb.clashes(manyRes), () => bio.pdb.kabsch(manyRes, manyRes), () => bio.pdb.sasa(manyRes)]) {
        try { f(); tooMany.push("no-throw"); } catch (e) { tooMany.push(e.name); }
      }
      return { rows, weird, tooMany, after: bio.pdb.clashes(good).totalHeavyAtoms };
    `,
      { good: bio2Trace(6), two: bio2Blob(3) },
    );
    for (const [helper, row] of Object.entries(out.rows)) {
      expect(row.filter((r) => r !== 'ok'), helper).toEqual([]);
      expect(row.length, helper).toBe(21);
    }
    // "hasOwnPr" infers as hydrogen (dropped); chain IDs longer than 4 characters are a TypeError
    expect(out.weird).toEqual({ clashes: 4, sasaLetters: 'XXXX', pairs: 0, bonds: 0, chains: 'TypeError', polluted: true });
    expect(out.tooMany).toEqual(new Array(6).fill('RangeError'));
    expect(out.after).toBe(6);
  });

  it('stays far inside the fuel budget on a 3,000-atom complex and fails closed on pathological density', async () => {
    const blob = bio2Blob(300, 21); // 2 chains x 300 residues x 5 atoms
    const res = await host.run(
      makeRequest(
        `
        const p = bio.pdb.atoms(input.pdb);
        return {
          n: p.length,
          clashes: bio.pdb.clashes(p).clashCount,
          sasa: bio.pdb.sasa(p).total,
          buried: bio.pdb.interface(p, ["A"], ["B"]).buriedSasa,
          rmsd: bio.pdb.kabsch(p, p).rmsd,
          pairs: bio.pdb.rnaPairs(p).pairCount,
          bonds: bio.pdb.rnaBackbone(p).nBonds,
        };
      `,
        { pdb: bio2Pdb(blob) },
      ),
    );
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    const out = JSON.parse(res.outputJson);
    expect(out.n).toBe(3000);
    expect(out.sasa).toBeGreaterThan(out.buried);
    expect(out.buried).toBeGreaterThan(0);
    expect(res.fuelUsed).toBeLessThan(SANDBOX_LIMITS.fuelTicks / 8);

    // 4,000 coincident atoms defeat any spatial grid (8M clashing pairs): the sandbox budget, not the
    // helper, must bound the work, and the run has to end in a clean typed result either way.
    const dense = await host.run(
      makeRequest(
        `
        const atoms = [];
        for (let k = 0; k < 4000; k++) atoms.push({ name: "C", resName: "LIG", chain: "A", resSeq: 2 * k, x: 1, y: 2, z: 3 });
        const c = bio.pdb.clashes(atoms);
        const s = bio.pdb.sasa(atoms);
        return { clashCount: c.clashCount, listed: c.clashes.length, total: s.total };
      `,
      ),
    );
    if (dense.ok) {
      const d = JSON.parse(dense.outputJson);
      expect(d.clashCount).toBe((4000 * 3999) / 2);
      expect(d.listed).toBe(20);
      expect(d.total).toBe(0);
    } else {
      expect(['SANDBOX_FUEL', 'SANDBOX_WALL_TIMEOUT', 'SANDBOX_MEMORY']).toContain(dense.code);
    }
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
    expect(outSeq.provenance?.script?.helperLib).toBe('bio@2');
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
        helperLib: 'bio@2',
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
      helperLib: 'bio@2',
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
      helperLib: 'bio@2',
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
          helperLib: 'bio@2',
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

  it('executes multi-input assay mode (BindClaw holo-vs-apo folds + table + mutations + track -> PropertyTable) with console logs and determinism', async () => {
    const holoPdb = [
      'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 92.00           N',
      'ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 92.00           C',
      'ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 92.00           C',
      'ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 92.00           O',
      'ATOM      5  N   LYS B   1       5.500   0.000   0.000  1.00 89.00           N',
      'ATOM      6  CA  LYS B   1       6.958   0.000   0.000  1.00 89.00           C',
      'ATOM      7  NZ  LYS B   1       4.550   2.950   0.000  1.00 89.00           N',
      'END',
    ].join('\n');

    const apoPdb = [
      'ATOM      1  N   LYS B   1       0.000   0.000   0.000  1.00 78.00           N',
      'ATOM      2  CA  LYS B   1       1.458   0.000   0.000  1.00 78.00           C',
      'END',
    ].join('\n');

    const holoFolds: FoldedStructure = {
      kind: 'FoldedStructure',
      id: 'folds-holo-1',
      parentStructureId: 'struct-1',
      folds: [
        {
          sequenceId: 'binder-0',
          sequence: 'AK',
          foldModelId: 'localfold-af2',
          caCoords: new Float32Array([1.458, 0, 0, 5.658, 0, 0]),
          plddt: new Float32Array([92, 89]),
          meanPlddt: 90.5,
          ptm: 0.86,
          iptm: 0.84,
          ipsae: 0.72,
          chainLengths: [1, 1],
          chainIds: ['A', 'B'],
          chainPtm: { A: 0.88, B: 0.84 },
          chainIptm: { A: 0.84, B: 0.84 },
          elapsedMs: 120,
          pdbText: holoPdb,
        },
        {
          sequenceId: 'binder-1',
          sequence: 'AK',
          foldModelId: 'localfold-af2',
          caCoords: new Float32Array([1.458, 0, 0, 6.958, 0, 0]),
          plddt: new Float32Array([58, 55]),
          meanPlddt: 56.5,
          ptm: 0.49,
          iptm: 0.31,
          ipsae: 0.15,
          chainLengths: [1, 1],
          chainIds: ['A', 'B'],
          elapsedMs: 120,
          pdbText: holoPdb,
        },
      ],
    };

    const counterFolds: FoldedStructure = {
      kind: 'FoldedStructure',
      id: 'folds-counter-1',
      parentStructureId: 'struct-1',
      folds: [
        {
          sequenceId: 'binder-0',
          sequence: 'K',
          foldModelId: 'localfold-af2',
          caCoords: new Float32Array([1.458, 0, 0]),
          plddt: new Float32Array([78]),
          meanPlddt: 78.0,
          ptm: 0.72,
          iptm: 0.18,
          elapsedMs: 90,
          pdbText: apoPdb,
        },
        {
          sequenceId: 'binder-1',
          sequence: 'K',
          foldModelId: 'localfold-af2',
          caCoords: new Float32Array([1.458, 0, 0]),
          plddt: new Float32Array([82]),
          meanPlddt: 82.0,
          ptm: 0.79,
          iptm: 0.77,
          elapsedMs: 90,
          pdbText: apoPdb,
        },
      ],
    };

    const propTable: PropertyTableArtifact = {
      kind: 'PropertyTable',
      id: 'pt-admet-1',
      label: 'Stability / ADMET',
      sourceModelId: 'stab-ddg',
      entityKind: 'mutation',
      columns: [{ key: 'ddg', label: 'ddG', type: 'regression', units: 'kcal/mol' }],
      rows: [
        { id: 'binder-0', label: 'binder-0', input: 'AK', values: { ddg: -1.4 } },
        { id: 'binder-1', label: 'binder-1', input: 'AK', values: { ddg: 2.3 } },
      ],
    };

    const mutMat: MutationMatrixArtifact = {
      kind: 'MutationMatrix',
      id: 'mut-1',
      label: 'ThermoMPNN',
      sourceModelId: 'thermo-mpnn',
      parentStructureId: 'struct-1',
      metric: 'ddG',
      unit: 'kcal/mol',
      direction: 'lower-is-better',
      residues: 'AK',
      residueIds: ['A1', 'B1'],
      alphabet: 'ACDEFGHIKLMNPQRSTVWY',
      values: new Float32Array(40),
      targetedMutations: [
        { mutation: 'A1K', chainId: 'A', residueId: 'A1', wildType: 'A', mutant: 'K', score: -0.9 },
      ],
    };

    const trackArt: ResidueTrackArtifact = {
      kind: 'ResidueTrack',
      id: 'trk-1',
      label: 'p_exchange',
      sourceModelId: 'dyna-1',
      parentStructureId: 'struct-1',
      quantity: 'p_exchange',
      residues: 'AK',
      residueIds: ['A1', 'B1'],
      values: new Float32Array([0.12, 0.25]),
      summary: { mean: 0.185, min: 0.12, max: 0.25 },
    };

    const multiRowCode = [
      'console.log("connected:", input.connected.join(","));',
      'const counterById = Object.fromEntries((input.counterFolds || []).map(f => [f.sequenceId, f]));',
      'const ddgById = Object.fromEntries((input.table?.rows || []).map(r => [r.id, r.values.ddg]));',
      'const meanExch = bio.math.mean(input.track.values);',
      'const topMut = input.mutations.targetedMutations[0].score;',
      'const rows = input.folds.map((f) => {',
      '  const cf = counterById[f.sequenceId];',
      '  const iface = bio.pdb.interface(f.pdbText, ["A"], ["B"]);',
      '  const clashes = bio.pdb.clashes(f.pdbText);',
      '  const ddg = ddgById[f.sequenceId] ?? null;',
      '  const specGap = (f.iptm ?? 0) - (cf?.iptm ?? 0);',
      '  const pass = (f.iptm ?? 0) >= 0.7 && specGap >= 0.3 && clashes.clashCount === 0 && (ddg ?? 0) < 0;',
      '  return {',
      '    id: f.sequenceId,',
      '    label: f.sequenceId,',
      '    input: f.sequence,',
      '    pass,',
      '    composite: Number((specGap - (ddg ?? 0) * 0.1 - meanExch + Math.abs(topMut) * 0.05).toFixed(4)),',
      '    values: {',
      '      holo_iptm: f.iptm,',
      '      counter_iptm: cf?.iptm ?? null,',
      '      spec_gap: Number(specGap.toFixed(3)),',
      '      contacts: iface.contactCount,',
      '      clashes: clashes.clashCount,',
      '      ddg,',
      '    },',
      '  };',
      '});',
      'return { label: "BindClaw Multi-State Assay", rows };',
    ].join('\n');

    const assayNode: WorkflowNode = {
      id: 'ct_assay',
      adapterId: 'code-transform',
      params: { mode: 'assay', seed: 7, code: multiRowCode },
    };

    const inputs: Record<string, CanonicalArtifact> = {
      folds: holoFolds,
      counterFolds,
      table: propTable,
      mutations: mutMat,
      track: trackArt,
    };

    const outA = await runCodeTransformCpu(assayNode, inputs);
    const outB = await runCodeTransformCpu(assayNode, inputs);
    const tableA = outA.table as PropertyTableArtifact;
    const tableB = outB.table as PropertyTableArtifact;

    expect(tableA.kind).toBe('PropertyTable');
    expect(tableA.id).toBe(tableB.id);
    expect(tableA.entityKind).toBe('candidate');
    expect(tableA.label).toBe('BindClaw Multi-State Assay');
    expect(tableA.rows).toHaveLength(2);
    expect(tableA.rows[0].values.pass).toBe(1);
    expect(tableA.rows[1].values.pass).toBe(0);
    expect(tableA.rows[0].values.spec_gap).toBeCloseTo(0.66, 3);
    expect(tableA.rows[0].values.contacts).toBeGreaterThan(0);
    expect(tableA.rows[0].values.clashes).toBe(0);
    expect(tableA.rows[0].values.ddg).toBe(-1.4);
    expect(tableA.provenance?.script?.logs?.[0]).toContain('folds');
    expect(tableA.provenance?.script?.logs?.[0]).toContain('counterFolds');
    expect(tableA.provenance?.script?.logs?.[0]).toContain('table');
    expect(tableA.provenance?.script?.logs?.[0]).toContain('mutations');
    expect(tableA.provenance?.script?.logs?.[0]).toContain('track');

    // Single-verdict shorthand also produces a canonical 1-row PropertyTable
    const shorthandNode: WorkflowNode = {
      id: 'ct_verdict',
      adapterId: 'code-transform',
      params: {
        mode: 'assay',
        seed: 0,
        code: [
          'const top = input.folds[0];',
          'const off = input.counterFolds[0];',
          'return {',
          '  label: "Lead Gate",',
          '  summary: `${top.sequenceId}: holo ${top.iptm} vs off ${off.iptm}`,',
          '  pass: top.iptm >= 0.8 && off.iptm <= 0.3,',
          '  composite: Number((top.iptm - off.iptm).toFixed(3)),',
          '  gates: { holo_ok: top.iptm >= 0.8, off_target_clean: off.iptm <= 0.3, holo_ptm: top.ptm },',
          '};',
        ].join('\n'),
      },
    };
    const shortOut = await runCodeTransformCpu(shorthandNode, { folds: holoFolds, counterFolds });
    const shortTable = shortOut.table as PropertyTableArtifact;
    expect(shortTable.kind).toBe('PropertyTable');
    expect(shortTable.rows).toHaveLength(1);
    expect(shortTable.rows[0].id).toBe('verdict');
    expect(shortTable.rows[0].values.pass).toBe(1);
    expect(shortTable.rows[0].values.composite).toBeCloseTo(0.66, 3);
    expect(shortTable.rows[0].values.holo_ok).toBe(1);
    expect(shortTable.rows[0].values.off_target_clean).toBe(1);
    expect(shortTable.rows[0].values.holo_ptm).toBeCloseTo(0.86, 3);
    expect(shortTable.columns.find((c) => c.key === 'holo_ok')?.type).toBe('classification');
    expect(shortTable.columns.find((c) => c.key === 'holo_ptm')?.type).toBe('metric');

    // Zero inputs in assay mode fails loudly at runtime AND in graph validation
    await expect(runCodeTransformCpu(shorthandNode, {})).rejects.toThrow(
      /at least one connected input/i,
    );
    const disconnectedGraph: WorkflowGraph = {
      id: 'g-assay-empty',
      name: 'Empty Assay',
      nodes: [shorthandNode],
      edges: [],
    };
    expect(
      validateGraph(disconnectedGraph, { requireRunnable: true }).some((e) =>
        /at least one connected input/i.test(e),
      ),
    ).toBe(true);
  });

  it('extracts RNA C1-prime B-factors (pLDDT) accurately and ignores MODEL 2 in score-residues and assay', async () => {
    const rnaPdb = [
      'MODEL        1',
      "ATOM      1  P     G A   1       1.000   0.000   0.000  1.00 50.00           P",
      "ATOM      2  C1'   G A   1       2.000   1.000   0.000  1.00 88.50           C",
      "ATOM      3  C1'   C A   2       5.000   1.000   0.000  1.00 91.25           C",
      "ATOM      4  C4'   A A   3       8.000   1.000   0.000  1.00 76.40           C",
      "ATOM      5  P     U A   4      11.000   1.000   0.000  1.00 82.00           P",
      'ENDMDL',
      'MODEL        2',
      "ATOM      1  C1'   G A   1       9.000   9.000   9.000  1.00 11.11           C",
      'ENDMDL',
      'END',
    ].join('\n');

    const parsedRna = parseStructureText(rnaPdb, { includeNucleic: true });
    expect(parsedRna.nResidues).toBe(4);
    const rnaStruct: StructureArtifact = {
      kind: 'StructureArtifact',
      id: 'rna-struct-1',
      label: 'RNA Test',
      sequence: parsedRna.sequence,
      length: parsedRna.nResidues,
      caCoords: parsedRna.caCoords,
      backbone4Coords: parsedRna.backbone4Coords,
      pdbText: rnaPdb,
      geometry: computeGeometryStats(parsedRna.caCoords),
      sourceModelId: 'localfold-af2',
    };

    const scoreNode: WorkflowNode = {
      id: 'ct_rna_bfac',
      adapterId: 'code-transform',
      params: {
        mode: 'score-residues',
        seed: 0,
        trackLabel: 'RNA pLDDT',
        code: 'return { values: input.structure.residues.map(r => r.bfactor ?? -1), unit: "pLDDT" };',
      },
    };
    const out = await runCodeTransformCpu(scoreNode, { structure: rnaStruct });
    const track = out.track as ResidueTrackArtifact;
    expect(track.values.length).toBe(4);
    expect(track.values[0]).toBeCloseTo(88.5, 2);
    expect(track.values[1]).toBeCloseTo(91.25, 2);
    expect(track.values[2]).toBeCloseTo(76.4, 2);
    expect(track.values[3]).toBeCloseTo(82.0, 2);
  });

  it('hardens assay output validation and gist-session PropertyTable hydration against hostile payloads', async () => {
    const meta = {
      nodeId: 'ct_sec',
      scriptSha256: 'a'.repeat(64),
      runtime: 'quickjs-v1' as const,
      runtimePackage: 'test',
      helperLib: BIO_LIB_VERSION,
      inputSha256: 'b'.repeat(64),
      seed: 0,
      fuelUsed: 10,
    };

    // Hostile assay outputs must throw SandboxOutputValidationError
    const hostilePayloads: unknown[] = [
      {},
      { pass: 'yes' },
      { pass: true, rows: [] },
      { pass: true, extraKey: 1 },
      { pass: true, composite: Number.NaN },
      { pass: true, composite: Number.POSITIVE_INFINITY },
      { pass: true, gates: { ok: 'string-not-allowed' } },
      { rows: [{ id: 'dup', values: { x: 1 } }, { id: 'dup', values: { x: 2 } }] },
      { rows: [{ id: 'a', values: { x: Number.NaN } }] },
      { rows: Array.from({ length: 513 }, (_, i) => ({ id: `r${i}`, values: { x: i } })) },
      {
        rows: [
          {
            id: 'wide',
            values: Object.fromEntries(Array.from({ length: 65 }, (_, i) => [`c${i}`, i])),
          },
        ],
      },
      { pass: true, entityKind: 'evil' },
      { pass: true, label: 'bad\0label' },
    ];
    for (const payload of hostilePayloads) {
      expect(() => validateSandboxOutput('assay', payload, {}, meta)).toThrow(
        SandboxOutputValidationError,
      );
    }

    // Prototype pollution via JSON reviver is stripped cleanly without poisoning Object.prototype
    const parsedProto = parseSandboxJsonSafe(
      '{"pass":true,"gates":{"__proto__":{"polluted":1},"ok":true}}',
    );
    const cleanOut = validateSandboxOutput('assay', parsedProto, {}, meta);
    const cleanTable = cleanOut.table as PropertyTableArtifact;
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
    expect(cleanTable.columns.map((c) => c.key)).toEqual(['pass', 'ok']);

    // Hydrated table validation rejects tampered shapes
    expect(() =>
      validateHydratedCodeTransformArtifact('table', {
        kind: 'PropertyTable',
        id: 't1',
        entityKind: 'candidate',
        columns: [{ key: 'x', label: 'X', type: 'metric' }],
        rows: [{ id: 'r1', label: 'r1', input: 'A', values: { x: Number.NaN } }],
      }),
    ).toThrow(SandboxOutputValidationError);

    expect(() =>
      validateHydratedCodeTransformArtifact('table', {
        kind: 'PropertyTable',
        id: 't1',
        entityKind: 'candidate',
        columns: [{ key: 'x', label: 'X', type: 'metric' }],
        rows: [{ id: 'r1', label: 'r1', input: 'A', values: { undeclared: 1 } }],
      }),
    ).toThrow(SandboxOutputValidationError);

    // Gist session round-trip preserves valid assay PropertyTable with matching SHA and drops mismatched SHA
    const assayCode = 'return { pass: true, composite: 0.9, gates: { ok: true } };';
    const assayGraph: WorkflowGraph = {
      id: 'g-assay-rt',
      name: 'Assay Roundtrip',
      nodes: [
        { id: 'q1', adapterId: 'sequence-input', params: { sequence: 'ACDEFGHIK' } },
        { id: 'ct1', adapterId: 'code-transform', params: { mode: 'assay', seed: 0, code: assayCode } },
      ],
      edges: [{ fromNode: 'q1', fromPort: 'sequences', toNode: 'ct1', toPort: 'sequences' }],
    };
    const realOut = await runCodeTransformCpu(assayGraph.nodes[1], {
      sequences: makeSampleSequences(),
    });
    const serGood = serializeGistSession(assayGraph, { ct1: realOut });
    const hydGood = deserializeGistSession(serGood.json);
    expect((hydGood.outputs.ct1?.table as PropertyTableArtifact | undefined)?.kind).toBe(
      'PropertyTable',
    );
    expect((hydGood.outputs.ct1?.table as PropertyTableArtifact).rows[0].values.composite).toBe(0.9);

    const forgedTable: PropertyTableArtifact = {
      ...(realOut.table as PropertyTableArtifact),
      provenance: {
        script: {
          ...(realOut.table as PropertyTableArtifact).provenance!.script!,
          sha256: 'e'.repeat(64),
        },
      },
    };
    const serBad = serializeGistSession(assayGraph, { ct1: { table: forgedTable } });
    const hydBad = deserializeGistSession(serBad.json);
    expect(hydBad.outputs.ct1).toBeUndefined();
  });

  it('fixes Fable 5.2 P1 findings (protein+RNA B-factors, Flow DSL assay port wiring/round-trip, reserved verdict keys, per-fold log dedup, hydrated table hardening)', async () => {
    // P1-1: Protein+RNA complex parsed protein-only (pdb-input style) still extracts protein B-factors
    const mixedPdb = [
      'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 91.50           N',
      'ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 91.50           C',
      'ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 91.50           C',
      'ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 91.50           O',
      'ATOM      5  N   GLY A  0002     3.300   1.500   0.000  1.00 84.25           N',
      'ATOM      6  CA  GLY A  0002     3.900   2.800   0.000  1.00 84.25           C',
      'ATOM      7  C   GLY A  0002     5.400   2.700   0.000  1.00 84.25           C',
      'ATOM      8  O   GLY A  0002     6.000   1.650   0.000  1.00 84.25           O',
      "ATOM      9  C1'   G B   1      10.000  10.000  10.000  1.00 72.00           C",
      'END',
    ].join('\n');
    const proteinOnlyParsed = parseStructureText(mixedPdb, { includeNucleic: false });
    expect(proteinOnlyParsed.nResidues).toBe(2);
    const mixedStruct: StructureArtifact = {
      kind: 'StructureArtifact',
      id: 'mixed-prot-rna-1',
      label: 'Protein+RNA',
      sequence: proteinOnlyParsed.sequence,
      length: proteinOnlyParsed.nResidues,
      caCoords: proteinOnlyParsed.caCoords,
      backbone4Coords: proteinOnlyParsed.backbone4Coords,
      pdbText: mixedPdb,
      geometry: computeGeometryStats(proteinOnlyParsed.caCoords),
      sourceModelId: 'pdb-input',
    };
    const bfacOut = await runCodeTransformCpu(
      {
        id: 'ct_mixed_bfac',
        adapterId: 'code-transform',
        params: {
          mode: 'score-residues',
          seed: 0,
          code: 'return { values: input.structure.residues.map(r => r.bfactor ?? -1) };',
        },
      },
      { structure: mixedStruct },
    );
    const bfacTrack = bfacOut.track as ResidueTrackArtifact;
    expect(bfacTrack.values[0]).toBeCloseTo(91.5, 2);
    expect(bfacTrack.values[1]).toBeCloseTo(84.25, 2);

    // P1-2: Bare Flow DSL af2~ct:mode=assay wires folds->folds (not structure->structure)
    const bareAssay = parseFlowDsl('q:sequence=ACDEFGHIK~af2~ct:mode=assay');
    expect(bareAssay.ok).toBe(true);
    const afToCt = bareAssay.graph!.edges.find((e) => e.toNode.startsWith('ct'));
    expect(afToCt?.fromPort).toBe('folds');
    expect(afToCt?.toPort).toBe('folds');

    // P1-3: Multi-fold assay (holo + counter) round-trips through encodeGraphToFlow without swapping ports
    const holoCounterGraph: WorkflowGraph = {
      id: 'g-holo-counter',
      name: 'Holo vs Counter',
      nodes: [
        { id: 'q1', adapterId: 'sequence-input', params: { sequence: 'ACDEFGHIK' } },
        { id: 'holo', adapterId: 'localfold-af2', params: defaultParamsForAdapter('localfold-af2') },
        { id: 'apo', adapterId: 'localfold-af2', params: defaultParamsForAdapter('localfold-af2') },
        {
          id: 'ff',
          adapterId: 'code-transform',
          params: { mode: 'filter-folds', seed: 0, code: 'return { keep: [0] };' },
        },
        {
          id: 'ct1',
          adapterId: 'code-transform',
          params: { mode: 'assay', seed: 0, code: 'return { pass: true };' },
        },
      ],
      edges: [
        { fromNode: 'q1', fromPort: 'sequences', toNode: 'holo', toPort: 'sequences' },
        { fromNode: 'q1', fromPort: 'sequences', toNode: 'apo', toPort: 'sequences' },
        { fromNode: 'holo', fromPort: 'folds', toNode: 'ff', toPort: 'folds' },
        { fromNode: 'holo', fromPort: 'folds', toNode: 'ct1', toPort: 'folds' },
        { fromNode: 'apo', fromPort: 'folds', toNode: 'ct1', toPort: 'counterFolds' },
      ],
    };
    const encodedAssay = encodeGraphToFlow(holoCounterGraph);
    const parsedAssay = parseFlowDsl(encodedAssay.flow);
    expect(parsedAssay.errors).toEqual([]);
    expect(parsedAssay.ok).toBe(true);
    const rtEdges = parsedAssay.graph!.edges;
    const rtHoloToCt = rtEdges.find((e) => e.fromNode === 'holo' && e.toNode === 'ct1');
    const rtApoToCt = rtEdges.find((e) => e.fromNode === 'apo' && e.toNode === 'ct1');
    expect(rtHoloToCt?.toPort).toBe('folds');
    expect(rtApoToCt?.toPort).toBe('counterFolds');

    // P1-4: Reserved verdict keys and trimmed key collisions must be rejected
    const meta = {
      nodeId: 'ct_p14',
      scriptSha256: 'a'.repeat(64),
      runtime: 'quickjs-v1' as const,
      runtimePackage: 'test',
      helperLib: BIO_LIB_VERSION,
      inputSha256: 'b'.repeat(64),
      seed: 0,
      fuelUsed: 5,
    };
    for (const bad of [
      { pass: false, gates: { pass: true } },
      { pass: true, composite: 0.5, gates: { composite: 0.9 } },
      { pass: true, gates: { ' ok': true, ok: false } },
      { rows: [{ id: 'r1', pass: false, values: { pass: true } }] },
      { rows: [{ id: 'r1', composite: 0.1, values: { composite: 0.9 } }] },
      { rows: [{ id: 'r1', values: { ' x': 1, x: 2 } }] },
      { pass: true, label: 'bad\uD800surrogate' },
    ]) {
      expect(() => validateSandboxOutput('assay', bad, {}, meta)).toThrow(
        SandboxOutputValidationError,
      );
    }

    // P1-5: filter-folds keeps logs on top-level artifact only (never duplicated onto each fold)
    const foldArt: FoldedStructure = {
      kind: 'FoldedStructure',
      id: 'folds-p15',
      parentStructureId: 's1',
      folds: [
        {
          sequenceId: 'seq0',
          sequence: 'ACDE',
          foldModelId: 'localfold-af2',
          caCoords: new Float32Array(12),
          plddt: new Float32Array([90, 90, 90, 90]),
          meanPlddt: 90,
          ptm: 0.8,
          elapsedMs: 50,
          pdbText: '',
        },
      ],
    };
    const ffOut = await runCodeTransformCpu(
      {
        id: 'ct_ff_logs',
        adapterId: 'code-transform',
        params: { mode: 'filter-folds', seed: 0, code: 'console.log("kept 1"); return { keep: [0] };' },
      },
      { folds: foldArt },
    );
    const ffRes = ffOut.folds as FoldedStructure;
    expect(ffRes.provenance?.script?.logs).toEqual(['kept 1']);
    expect(ffRes.folds[0].provenance?.script?.logs).toBeUndefined();

    // P2-2: Hydrated PropertyTable forces sourceModelId='code-transform' and null-fills missing columns
    const hydClean = validateHydratedCodeTransformArtifact('table', {
      kind: 'PropertyTable',
      id: 'pt-hyd-1',
      sourceModelId: 'spoofed-admet',
      entityKind: 'candidate',
      columns: [
        { key: 'score', label: 'Score', type: 'metric' },
        { key: 'toString', label: 'ToStr', type: 'metric' },
      ],
      rows: [{ id: 'r1', label: 'r1', input: 'ACDE', values: { score: 0.75 } }],
    }) as PropertyTableArtifact;
    expect(hydClean.sourceModelId).toBe('code-transform');
    expect(Object.prototype.hasOwnProperty.call(hydClean.rows[0].values, 'toString')).toBe(true);
    expect(hydClean.rows[0].values.toString).toBeNull();
  });
});
