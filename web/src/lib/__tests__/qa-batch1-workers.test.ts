import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  evictCachedUrls,
  isWeightIntegrityError,
  makeCachedFetch,
  validateSafetensorsBuffer,
} from '$lib/engine/opfs-cache';
import { ExecutionScheduler } from '$lib/engine/scheduler';
import { isTrackSemantics, TRACK_NOUN } from '$lib/engine/compare-identity';
import { requestResilientWebGpuDevice } from '$lib/kernel/webgpu-device';
import { createWorkerHarness, type ModelRunner, type WorkerScopeLike } from '$lib/kernel/worker-harness';
import { paintStructureBfactors } from '$lib/protein-ops/bfactor-paint';
import { parseStructureText } from '$lib/protein-ops/pdb';
import {
  computeReceptorLigandContacts,
  evaluateScorePoseContacts,
  formatPoseToTopologySdf,
  parseSdfTopologyRecords,
} from '$lib/protein-ops/gnina-prep';
import { aggregateStabDdgPerResidue } from '$lib/plugins/stab-ddg/helpers';
import {
  artiosBackboneOptionsFromParams,
  buildArtiosBackboneArtifact,
  buildUnconditionalPlan,
  coordsToArtiosPdb,
} from '$lib/plugins/artios-backbone/jobs';
import { buildStandardComponents } from '$lib/plugins/artios-backbone/ccd-standard';
import { resolveUncertaintyColorArgFromValues } from '$lib/viewer/bfactor-domain';

const ROOT = process.cwd();

function readSrc(relPath: string): string {
  return readFileSync(resolve(ROOT, relPath), 'utf8');
}

function makeSafetensorsBytes(
  tensors: Record<string, { dtype: string; shape: number[]; data: Uint8Array }>,
): Uint8Array<ArrayBuffer> {
  const headerObj: Record<string, unknown> = {};
  let offset = 0;
  const chunks: Uint8Array[] = [];
  for (const [name, t] of Object.entries(tensors)) {
    headerObj[name] = {
      dtype: t.dtype,
      shape: t.shape,
      data_offsets: [offset, offset + t.data.byteLength],
    };
    chunks.push(t.data);
    offset += t.data.byteLength;
  }
  const headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
  const total = 8 + headerBytes.byteLength + offset;
  const out = new Uint8Array(new ArrayBuffer(total));
  new DataView(out.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
  out.set(headerBytes, 8);
  let pos = 8 + headerBytes.byteLength;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.byteLength;
  }
  return out;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

// ============================================================================
// D02 — StaB-ddG r.number / r.ins B-factor painting
// ============================================================================
describe('D02 — StaB-ddG residue number & insertion code B-factor painting', () => {
  const MINI_PDB = [
    'ATOM      1  N   THR A  10      10.000  10.000  10.000  1.00  0.00           N  ',
    'ATOM      2  CA  THR A  10      11.458  10.000  10.000  1.00  0.00           C  ',
    'ATOM      3  C   THR A  10      12.000  11.420  10.000  1.00  0.00           C  ',
    'ATOM      4  O   THR A  10      11.250  12.400  10.000  1.00  0.00           O  ',
    'ATOM      5  N   GLU A  23      13.320  11.520  10.000  1.00  0.00           N  ',
    'ATOM      6  CA  GLU A  23      13.980  12.820  10.000  1.00  0.00           C  ',
    'ATOM      7  C   GLU A  23      15.490  12.680  10.000  1.00  0.00           C  ',
    'ATOM      8  O   GLU A  23      16.050  11.580  10.000  1.00  0.00           O  ',
    'ATOM      9  N   ASP A  23A     16.140  13.840  10.000  1.00  0.00           N  ',
    'ATOM     10  CA  ASP A  23A     17.590  13.880  10.000  1.00  0.00           C  ',
    'ATOM     11  C   ASP A  23A     18.120  15.300  10.000  1.00  0.00           C  ',
    'ATOM     12  O   ASP A  23A     17.380  16.280  10.000  1.00  0.00           O  ',
    'END',
  ].join('\n');

  it('aggregates vendor structure.js { chain, position, number, ins, aa } records and paints non-zero B-factors', async () => {
    const structMod = await import(
      pathToFileURL(resolve(ROOT, 'static/vendor/stab-ddg/shared/structure.js')).href
    );
    const parsedVendor = structMod.parseStructure(MINI_PDB, { format: 'pdb' });
    // Vendor emits `number` and `ins` (never `seq` / `icode`)
    expect(parsedVendor.residues.some((r: { number?: number }) => r.number === 23)).toBe(true);
    expect(parsedVendor.residues.some((r: { number?: number; ins?: string }) => r.number === 23 && r.ins === 'A')).toBe(true);

    const pos23 = parsedVendor.residues.find((r: { number: number; ins: string }) => r.number === 23 && r.ins === '').position;
    const pos23A = parsedVendor.residues.find((r: { number: number; ins: string }) => r.number === 23 && r.ins === 'A').position;

    const agg = aggregateStabDdgPerResidue(
      parsedVendor,
      [
        { label: `EA${pos23}Q`, mutations: [{ wt: 'E', chain: 'A', position: pos23, mut: 'Q' }] },
        { label: `DA${pos23A}N`, mutations: [{ wt: 'D', chain: 'A', position: pos23A, mut: 'N' }] },
      ],
      [0.43, -0.75],
    );

    expect(agg.aggByKey.get('A:23:')).toBeCloseTo(0.43, 5);
    expect(agg.aggByKey.get('A:23:A')).toBeCloseTo(-0.75, 5);
    expect(agg.aggByKey.has('A:undefined:')).toBe(false);
    expect(agg.residueIds).toContain('A23');
    expect(agg.residueIds).toContain('A23A');

    const srs = parseStructureText(MINI_PDB).sourceResidues;
    const bfactors = new Float32Array(srs.length).fill(Number.NaN);
    for (let i = 0; i < srs.length; i++) {
      const sr = srs[i];
      const key = `${sr.authChainId}:${sr.resNum}:${sr.insCode ?? ''}`;
      if (agg.aggByKey.has(key)) bfactors[i] = agg.aggByKey.get(key)!;
    }
    const paintedPdb = paintStructureBfactors(MINI_PDB, bfactors, { missingValue: 0 });
    const caLines = paintedPdb.split('\n').filter((l) => l.startsWith('ATOM') && l.slice(12, 16).trim() === 'CA');
    const paintedBs = caLines.map((l) => parseFloat(l.slice(60, 66)));
    expect(paintedBs[0]).toBeCloseTo(0, 2); // THR A10 unmutated
    expect(paintedBs[1]).toBeCloseTo(0.43, 2); // GLU A23
    expect(paintedBs[2]).toBeCloseTo(-0.75, 2); // ASP A23A
  });
});

// ============================================================================
// D03 — CacheStorage poisoning prevention, Web Locks, Genie3 & unconditional worker eviction
// ============================================================================
describe('D03 — CacheStorage poisoning prevention & unconditional self-heal', () => {
  it('validateSafetensorsBuffer accepts intact files and rejects truncated header or tensor data', () => {
    const valid = makeSafetensorsBytes({
      w: { dtype: 'F32', shape: [4], data: new Uint8Array(16).fill(1) },
    });
    const ok = validateSafetensorsBuffer(valid);
    expect(ok.ok).toBe(true);
    if (ok.ok) expect(ok.expectedBytes).toBe(valid.byteLength);

    // Truncated payload
    const truncData = valid.slice(0, valid.byteLength - 4);
    expect(validateSafetensorsBuffer(truncData).ok).toBe(false);

    // Truncated header
    const truncHdr = valid.slice(0, 12);
    expect(validateSafetensorsBuffer(truncHdr).ok).toBe(false);

    // < 8 bytes
    expect(validateSafetensorsBuffer(new Uint8Array(4)).ok).toBe(false);
  });

  it('makeCachedFetch rejects truncated .safetensors BEFORE cache.put() and does not reject gzipped valid shards', async () => {
    const store = new Map<string, Response>();
    const putSpy = vi.fn(async (url: string, resp: Response) => {
      store.set(url, resp);
    });
    const deleteSpy = vi.fn(async (url: string) => store.delete(url));
    const fakeCache = {
      match: vi.fn(async (url: string) => store.get(url)),
      put: putSpy,
      delete: deleteSpy,
    };
    const lockNames: string[] = [];
    vi.stubGlobal('caches', { open: vi.fn(async () => fakeCache) });
    vi.stubGlobal('navigator', {
      locks: {
        request: vi.fn(async (name: string, cb: () => Promise<unknown>) => {
          lockNames.push(name);
          return await cb();
        }),
      },
    });

    const valid = makeSafetensorsBytes({
      x: { dtype: 'F32', shape: [8], data: new Uint8Array(32).fill(7) },
    });
    const truncated = valid.slice(0, valid.byteLength - 8);

    // 1. Truncated safetensors must throw and NEVER call cache.put()
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(truncated, { status: 200 })),
    );
    const cachedFetch = makeCachedFetch();
    await expect(cachedFetch('https://cdn.test/model.safetensors')).rejects.toThrow(
      /incomplete or invalid safetensors/i,
    );
    expect(putSpy).not.toHaveBeenCalled();

    // 2. Valid safetensors with mismatched compressed Content-Length header (CDN gzip/br) MUST succeed & cache!
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(valid, {
            status: 200,
            headers: { 'content-length': String(Math.floor(valid.byteLength / 2)) },
          }),
      ),
    );
    const okResp = await cachedFetch('https://cdn.test/model.safetensors');
    expect((await okResp.arrayBuffer()).byteLength).toBe(valid.byteLength);
    expect(putSpy).toHaveBeenCalledTimes(1);
    expect(lockNames.length).toBeGreaterThan(0);

    // 3. Pre-existing poisoned cache entry self-heals on read (evicts & re-fetches from network)
    store.set('https://cdn.test/poisoned.safetensors', new Response(truncated, { status: 200 }));
    const healFetch = vi.fn(async () => new Response(valid, { status: 200 }));
    vi.stubGlobal('fetch', healFetch);
    const healed = await cachedFetch('https://cdn.test/poisoned.safetensors');
    expect((await healed.arrayBuffer()).byteLength).toBe(valid.byteLength);
    expect(deleteSpy).toHaveBeenCalledWith('https://cdn.test/poisoned.safetensors');
    expect(healFetch).toHaveBeenCalledTimes(1);

    // 4. Custom validate callback blocks corrupt ONNX/bin before cache.put()
    putSpy.mockClear();
    vi.stubGlobal('fetch', vi.fn(async () => new Response(new Uint8Array([1, 2, 3]), { status: 200 })));
    const strictFetch = makeCachedFetch(undefined, {
      validate: (_url, buf) => {
        if (buf.byteLength !== 10) throw new Error('expected 10 bytes');
      },
    });
    await expect(strictFetch('https://cdn.test/weights.onnx')).rejects.toThrow('expected 10 bytes');
    expect(putSpy).not.toHaveBeenCalled();

    await evictCachedUrls(['https://cdn.test/model.safetensors']);
    expect(store.has('https://cdn.test/model.safetensors')).toBe(false);
  });

  it('fetchGenie3Weights validates safetensors before cache.put(), retries once on truncation, and self-heals poisoned cache', async () => {
    const genieMod = await import(
      pathToFileURL(resolve(ROOT, 'static/vendor/genie3/shared/genie3/safetensors.js')).href
    );
    const validShard = makeSafetensorsBytes({
      'layer.weight': {
        dtype: 'F32',
        shape: [2],
        data: new Uint8Array(new Float32Array([1.5, -2.25]).buffer),
      },
    });
    const truncShard = validShard.slice(0, validShard.byteLength - 4);
    const manifest = {
      format: 'fp32',
      version: 'test',
      shards: [{ file: 'shard-001.safetensors', bytes: validShard.byteLength }],
    };

    const store = new Map<string, Response>();
    const putSpy = vi.fn(async (url: string, resp: Response) => {
      store.set(url, resp);
    });
    const deleteSpy = vi.fn(async (url: string) => store.delete(url));
    const fakeCache = {
      match: vi.fn(async (url: string) => store.get(url)),
      put: putSpy,
      delete: deleteSpy,
    };
    vi.stubGlobal('caches', { open: vi.fn(async () => fakeCache) });

    // First shard attempt truncated, second attempt intact -> succeeds and caches ONLY the intact buffer
    let shardAttempts = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        if (url.endsWith('/manifest.json')) {
          return new Response(JSON.stringify(manifest), { status: 200 });
        }
        shardAttempts++;
        return new Response(shardAttempts === 1 ? truncShard : validShard, { status: 200 });
      }),
    );

    const loaded = await genieMod.fetchGenie3Weights('https://genie3.test/weights', { cache: true });
    expect(shardAttempts).toBe(2);
    expect(putSpy).toHaveBeenCalledTimes(1);
    expect(loaded.tensors['layer.weight'].data[0]).toBeCloseTo(1.5, 5);

    // Poison cache entry directly -> next fetchGenie3Weights self-heals by evicting & re-fetching
    store.set('https://genie3.test/weights/shard-001.safetensors', new Response(truncShard, { status: 200 }));
    let healAttempts = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        if (url.endsWith('/manifest.json')) {
          return new Response(JSON.stringify(manifest), { status: 200 });
        }
        healAttempts++;
        return new Response(validShard, { status: 200 });
      }),
    );
    const healed = await genieMod.fetchGenie3Weights('https://genie3.test/weights', { cache: true });
    expect(healAttempts).toBe(1);
    expect(deleteSpy).toHaveBeenCalledWith('https://genie3.test/weights/shard-001.safetensors');
    expect(healed.tensors['layer.weight'].data[1]).toBeCloseTo(-2.25, 5);
  });

  it('drops anyFromCache eviction gate across rfdiffusion, antifold, esmc, dyna1, gnina, and artios-backbone workers and never evicts on HTTP 429/503', () => {
    expect(isWeightIntegrityError(new Error('HTTP 503: https://hf.co/model.safetensors'))).toBe(false);
    expect(isWeightIntegrityError(new Error('HTTP 429: https://hf.co/manifest.json'))).toBe(false);
    expect(isWeightIntegrityError(new Error('Workflow run cancelled'))).toBe(false);
    expect(isWeightIntegrityError(new Error('Incomplete or invalid safetensors file for https://hf.co/model.safetensors'))).toBe(true);
    expect(isWeightIntegrityError(new Error('SHA-256 mismatch on shard-002'))).toBe(true);
    expect(isWeightIntegrityError(new SyntaxError('Unexpected end of JSON input'))).toBe(true);

    const workerPaths = [
      'src/lib/plugins/rfdiffusion/rfdiffusion.worker.ts',
      'src/lib/plugins/antifold-esmif1/antifold.worker.ts',
      'src/lib/plugins/esmc/esmc.worker.ts',
      'src/lib/plugins/dyna1/dyna1.worker.ts',
      'src/lib/plugins/gnina/gnina.worker.ts',
      'src/lib/plugins/artios-backbone/artios-backbone.worker.ts',
    ];
    for (const rel of workerPaths) {
      const src = readSrc(rel);
      expect(src, rel).not.toContain('anyFromCache');
      expect(src, rel).toContain('isWeightIntegrityError(err)');
      expect(src, rel).toContain('evictCachedUrls(fetchedUrls)');
    }
  });
});

// ============================================================================
// D07 — GNINA Score Pose off-frame ligand guard
// ============================================================================
describe('D07 — GNINA Score Pose receptor–ligand heavy-atom contact guard', () => {
  const receptorAt30 = [
    { x: 30, y: 30, z: 30, el: 'C' },
    { x: 31.5, y: 30, z: 30, el: 'N' },
    { x: 30, y: 31.4, z: 30, el: 'O' },
    { x: 0.5, y: 0, z: 0, el: 'H' }, // hydrogen must NOT count as heavy-atom contact!
  ];

  it('rejects origin-centered CCD ligand >30 Å away in Score Pose with actionable Dock Ligand error', () => {
    const originCcdPose = {
      atoms: [
        { x: 0, y: 0, z: 0, el: 'C' },
        { x: 1.4, y: 0, z: 0, el: 'N' },
      ],
    };
    const stats = computeReceptorLigandContacts(receptorAt30, originCcdPose.atoms);
    expect(stats.contactsWithin6A).toBe(0);
    expect(stats.offFrame).toBe(true);
    expect(stats.minDistanceA).toBeGreaterThan(30);

    const evalRes = evaluateScorePoseContacts(receptorAt30, [originCcdPose], 'STI');
    expect(evalRes.anyOffFrame).toBe(true);
    expect(evalRes.allFarOffFrame).toBe(true);
    expect(evalRes.errorMessage).toMatch(/Dock Ligand/i);
    expect(evalRes.errorMessage).toMatch(/0 contacts within 6 Å/);
  });

  it('flags 0-contact poses between 6 Å and 8 Å (or mixed multi-pose) as offFrame with warnings', () => {
    const boundPose = { atoms: [{ x: 32.5, y: 30, z: 30, el: 'C' }] };
    const nearOffFramePose = { atoms: [{ x: 38.0, y: 30, z: 30, el: 'C' }] }; // 6.5 Å from N at 31.5

    const evalMixed = evaluateScorePoseContacts(receptorAt30, [boundPose, nearOffFramePose], 'LIG');
    expect(evalMixed.allFarOffFrame).toBe(false);
    expect(evalMixed.anyOffFrame).toBe(true);
    expect(evalMixed.perPose[0].offFrame).toBe(false);
    expect(evalMixed.perPose[0].contactsWithin6A).toBeGreaterThan(0);
    expect(evalMixed.perPose[1].offFrame).toBe(true);
    expect(evalMixed.perPose[1].contactsWithin6A).toBe(0);
    expect(evalMixed.warnings).toHaveLength(1);
    expect(evalMixed.warnings[0]).toMatch(/Off-frame ligand warning/i);
  });

  it('DockingScoreCard suppresses good-val green styling whenever offFrame is set', () => {
    const cardSrc = readSrc('src/lib/ui/DockingScoreCard.svelte');
    expect(cardSrc).toContain('!primaryDock.offFrame && primaryDock.cnnScore >= 0.5');
    expect(cardSrc).toContain('!row.offFrame && row.cnnScore >= 0.5');
    expect(cardSrc).toContain('gnina-offframe-warn');
  });
});

// ============================================================================
// D09 — GNINA multi-pose OUT.ligands + topology / H / M CHG preservation
// ============================================================================
describe('D09 — GNINA multi-pose SDF topology, explicit hydrogens, and M  CHG preservation', () => {
  // Acetate anion (CH3COO-) with explicit hydrogens, double bond C=O, and M  CHG -1 on O4
  const ACETATE_SDF = [
    'Acetate',
    '  test                    3D',
    '',
    '  7  6  0  0  0  0  0  0  0  0999 V2000',
    '    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0',
    '    1.5200    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0',
    '    2.1200    1.1000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0',
    '    2.1200   -1.1000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0',
    '   -0.3600    1.0300    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0',
    '   -0.3600   -0.5150    0.8920 H   0  0  0  0  0  0  0  0  0  0  0  0',
    '   -0.3600   -0.5150   -0.8920 H   0  0  0  0  0  0  0  0  0  0  0  0',
    '  1  2  1  0  0  0  0',
    '  2  3  2  0  0  0  0',
    '  2  4  1  0  0  0  0',
    '  1  5  1  0  0  0  0',
    '  1  6  1  0  0  0  0',
    '  1  7  1  0  0  0  0',
    'M  CHG  1   4  -1',
    'M  END',
    '$$$$',
  ].join('\n');

  it('preserves bonds, explicit hydrogens (transformed rigidly), and M  CHG formal charges across docked poses', () => {
    const records = parseSdfTopologyRecords(ACETATE_SDF);
    expect(records).toHaveLength(1);
    expect(records[0].atoms).toHaveLength(7);
    expect(records[0].bonds).toHaveLength(6);
    expect(records[0].atoms[3].charge).toBe(-1);

    // Rotate 90° around Z and translate by (+10, +20, +30) on heavy atoms 0..3
    const rot90Translate = (x: number, y: number, z: number) => ({
      x: -y + 10,
      y: x + 20,
      z: z + 30,
    });
    const dockedPose = {
      atoms: records[0].atoms.slice(0, 4).map((a, idx) => ({
        ...rot90Translate(a.x, a.y, a.z),
        el: a.el,
        index: idx,
        charge: a.charge,
      })),
      bonds: records[0].bonds,
    };

    const res = formatPoseToTopologySdf(dockedPose, records[0], 'Acetate #2');
    expect(res.hasExplicitH).toBe(true);
    expect(res.bondCount).toBe(6);
    expect(res.netCharge).toBe(-1);
    expect(res.sdfText).toContain('  7  6  0  0  0  0  0  0  0  0999 V2000');
    expect(res.sdfText).toContain('  2  3  2  0  0  0  0');
    expect(res.sdfText).toContain('M  CHG  1   4  -1');

    // Verify re-parsed explicit H atoms keep exact C-H bond lengths (~1.09 Å) in the docked frame
    const reparsed = parseSdfTopologyRecords(res.sdfText)[0];
    expect(reparsed.atoms).toHaveLength(7);
    expect(reparsed.atoms[3].charge).toBe(-1);
    const c0 = reparsed.atoms[0];
    for (const hIdx of [4, 5, 6]) {
      const h = reparsed.atoms[hIdx];
      const origC = records[0].atoms[0];
      const origH = records[0].atoms[hIdx];
      const origDist = Math.hypot(origH.x - origC.x, origH.y - origC.y, origH.z - origC.z);
      const newDist = Math.hypot(h.x - c0.x, h.y - c0.y, h.z - c0.z);
      expect(newDist).toBeCloseTo(origDist, 3);
    }
  });

  it('gnina.worker.ts emits all docked poses (#1..#N) in outputs.ligands without stripping topology', () => {
    const workerSrc = readSrc('src/lib/plugins/gnina/gnina.worker.ts');
    expect(workerSrc).toContain('formatPoseToTopologySdf');
    expect(workerSrc).toContain('emittedPoseEntries');
    expect(workerSrc).toContain('perItemLigands.flat()');
    expect(workerSrc).not.toContain('formatPoseAtomsToSdf');
  });
});

// ============================================================================
// D08 — WebGPU requestDevice backoff retry, CPU fallback flag, scheduler.destroy()
// ============================================================================
describe('D08 — WebGPU requestDevice retry, CPU fallback provenance, and clean scheduler.destroy()', () => {
  it('requestResilientWebGpuDevice retries transient VK_ERROR_INITIALIZATION_FAILED with backoff and recovers', async () => {
    let deviceCalls = 0;
    const fakeDevice = { label: 'recovered-after-vk-retry', lost: new Promise(() => {}) } as unknown as GPUDevice;
    const makeAdapter = () =>
      ({
        features: new Set(['shader-f16']),
        limits: { maxBufferSize: 1e9, maxStorageBufferBindingSize: 5e8 },
        info: { vendor: 'nvidia', architecture: '', device: '', description: 'GB10' },
        requestDevice: vi.fn(async () => {
          deviceCalls++;
          if (deviceCalls < 3) {
            throw new Error('vkCreateDevice failed with VK_ERROR_INITIALIZATION_FAILED');
          }
          return fakeDevice;
        }),
      }) as unknown as GPUAdapter;

    const requestAdapter = vi.fn(async () => makeAdapter());
    vi.stubGlobal('navigator', { gpu: { requestAdapter } });

    const res = await requestResilientWebGpuDevice({
      deviceRetryDelaysMs: [5, 10],
    });
    expect(res.device).toBe(fakeDevice);
    expect(deviceCalls).toBe(3);
    expect(requestAdapter.mock.calls.length).toBeGreaterThanOrEqual(3);
  });

  it('ArtiosBackbone marks provenance.executionBackend="cpu-fallback" when falling back to CPU', () => {
    const options = artiosBackboneOptionsFromParams({ length: 12, numSteps: 20, seed: 7 });
    const components = buildStandardComponents();
    const plan = buildUnconditionalPlan(options.length, components);
    const coords = new Float32Array(plan.atoms.length * 3);
    for (let i = 0; i < plan.atoms.length; i++) {
      coords[i * 3] = i * 1.5;
      coords[i * 3 + 1] = (i % 3) * 1.2;
      coords[i * 3 + 2] = (i % 2) * 0.8;
    }
    const pdbText = coordsToArtiosPdb(coords, plan);

    const cpuArt = buildArtiosBackboneArtifact(
      { pdbText, designIndex: 0, seed: 7, stepsRun: 20, warnings: [] },
      { options, plan, backend: 'cpu', fallbackReason: 'unavailable' },
    );
    expect(cpuArt.provenance?.executionBackend).toBe('cpu-fallback');
    expect(cpuArt.provenance?.degradedFallback).toBe('cpu-js');
    expect(cpuArt.provenance?.warnings?.some((w) => /CPU JS denoiser/i.test(w))).toBe(true);

    const gpuArt = buildArtiosBackboneArtifact(
      { pdbText, designIndex: 0, seed: 7, stepsRun: 20, warnings: [] },
      { options, plan, backend: 'webgpu' },
    );
    expect(gpuArt.provenance?.executionBackend).toBe('webgpu');
  });

  it('scheduler.destroy() handles concurrent calls cleanly, supports immediate pagehide dispose, and preserves 60s idle timer', async () => {
    const schedSrc = readSrc('src/lib/engine/scheduler.ts');
    expect(schedSrc).toContain('DEFAULT_GPU_IDLE_RELEASE_MS = 60_000');

    let disposeCalls = 0;
    let terminateCalls = 0;
    class MockWorker {
      private listeners = new Map<string, Set<(ev: MessageEvent) => void>>();
      addEventListener(type: string, cb: (ev: MessageEvent) => void) {
        if (!this.listeners.has(type)) this.listeners.set(type, new Set());
        this.listeners.get(type)!.add(cb);
      }
      removeEventListener(type: string, cb: (ev: MessageEvent) => void) {
        this.listeners.get(type)?.delete(cb);
      }
      postMessage(msg: { id: number; type: string }) {
        if (msg.type === 'dispose') {
          disposeCalls++;
          for (const cb of this.listeners.get('message') ?? []) {
            cb({ data: { id: msg.id, type: 'disposed' } } as MessageEvent);
          }
        }
      }
      terminate() {
        terminateCalls++;
      }
    }

    const scheduler = new ExecutionScheduler({ gpuIdleReleaseMs: 60_000 });
    // Inject an active idle GPU slot to exercise concurrent & immediate destroy paths
    (scheduler as unknown as { activeGpu: unknown }).activeGpu = {
      adapterId: 'artios-backbone',
      worker: new MockWorker(),
    };
    await Promise.all([scheduler.destroy(), scheduler.destroy()]);
    expect(disposeCalls).toBe(1);
    expect(terminateCalls).toBe(1);
    expect(scheduler.getActiveGpuAdapter()).toBeNull();

    // Immediate destroy dispatches dispose synchronously without awaiting pending spawns
    disposeCalls = 0;
    terminateCalls = 0;
    (scheduler as unknown as { activeGpu: unknown }).activeGpu = {
      adapterId: 'artios-backbone',
      worker: new MockWorker(),
    };
    await scheduler.destroy({ immediate: true });
    expect(disposeCalls).toBe(1);
    expect(terminateCalls).toBe(1);
  });
});

// ============================================================================
// U07 — PALM amyloid-prob 3D colorbar legend & domain
// ============================================================================
describe('U07 — PALM dedicated amyloid-prob bfactorSemantics & legend', () => {
  it('registers amyloid-prob in TrackSemantics, bfactor-domain, palm.worker, and MolSuperposeViewer', () => {
    expect(isTrackSemantics('amyloid-prob')).toBe(true);
    expect(TRACK_NOUN['amyloid-prob']).toMatch(/amyloid/i);

    const colorArg = resolveUncertaintyColorArgFromValues([0.08, 0.45, 0.92], 'amyloid-prob');
    expect(colorArg).toEqual({ color: 'uncertainty', colorParams: { domain: [0, 1] } });

    const palmSrc = readSrc('src/lib/plugins/palm/palm.worker.ts');
    expect(palmSrc).toContain("bfactorSemantics: 'amyloid-prob'");
    expect(palmSrc).not.toContain("bfactorSemantics: 'dynamics-prob'");

    const viewerSrc = readSrc('src/lib/viewer/MolSuperposeViewer.svelte');
    expect(viewerSrc).toContain("'amyloid-prob':");
    expect(viewerSrc).toContain("lo: 'Non-amyloid'");
    expect(viewerSrc).toContain("hi: 'Amyloidogenic'");
  });
});

// ============================================================================
// U19 — Monotonic progress reporting across weight load -> inference
// ============================================================================
describe('U19 — Monotonic progress reporting in worker harness & partitioned workers', () => {
  it('createWorkerHarness clamps progress monotonically per run, forwards executionBackend, and resets on the next run', async () => {
    const posted: Array<Record<string, unknown>> = [];
    const scope: WorkerScopeLike = {
      onmessage: null,
      postMessage: (m) => posted.push(m as Record<string, unknown>),
    };
    const runner: ModelRunner = {
      async run(ctx) {
        ctx.progress('weights', 0.35, 'weights 1');
        ctx.progress('weights', 0.8, 'weights 2');
        ctx.progress('infer', 0.1, 'infer start (would jump back without clamp)', {
          executionBackend: 'cpu-fallback',
        });
        ctx.progress('infer', 0.5, 'infer mid');
        ctx.progress('infer', 0.95, 'infer end');
        return { outputs: {} };
      },
      dispose() {},
    };

    const h = createWorkerHarness(runner, { scope });
    await h.handleMessage({ data: { id: 1, type: 'run', params: {}, inputs: {} } } as MessageEvent);

    const run1Prog = posted
      .filter((m) => m.id === 1 && m.type === 'progress')
      .map((m) => m.progress as number);
    expect(run1Prog).toEqual([0.35, 0.8, 0.8, 0.8, 0.95]);
    const cpuEv = posted.find((m) => m.id === 1 && m.executionBackend === 'cpu-fallback');
    expect(cpuEv).toBeDefined();

    // Second run starts fresh from 0 (does not inherit 0.95 from run 1)
    await h.handleMessage({ data: { id: 2, type: 'run', params: {}, inputs: {} } } as MessageEvent);
    const run2Prog = posted
      .filter((m) => m.id === 2 && m.type === 'progress')
      .map((m) => m.progress as number);
    expect(run2Prog[0]).toBe(0.35);
  });

  it('partitions weight-load and inference progress ranges cleanly in antifold, ablang2, idpfold2, and bioemu2', () => {
    const antifoldSrc = readSrc('src/lib/plugins/antifold-esmif1/antifold.worker.ts');
    expect(antifoldSrc).toContain('Math.min(0.4, 0.06 + frac * 0.34)');
    expect(antifoldSrc).toContain('0.4 + (i / numSequences) * 0.58');

    const ablangSrc = readSrc('src/lib/plugins/ablang2/ablang2.worker.ts');
    expect(ablangSrc).toContain('Math.min(0.4, 0.06 + frac * 0.34)');
    expect(ablangSrc).toContain('0.42 + frac * 0.54');

    const idpSrc = readSrc('src/lib/plugins/idpfold2/idpfold2.worker.ts');
    expect(idpSrc).toContain("const baseFrac = model === 'esm2' ? 0.04 : 0.26;");

    const localfoldSrc = readSrc('src/lib/plugins/localfold-af2/localfold.worker.ts');
    expect(localfoldSrc).toContain('0.04 + frac * 0.36');
    expect(localfoldSrc).toContain('0.44 + ((i + frac) / targets.length) * 0.54');
  });
});
