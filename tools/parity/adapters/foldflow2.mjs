// FoldFlow 2 parity: the vendored WebGPU engine (web/static/vendor/foldflow2 — ESM-2 650M sequence
// encoder + FF2 ReFT trunk + SE(3) reverse integration) against the frozen PyTorch oracles of
// denovo-webgpu-models/models/foldflow2 (pinned DreamFold/FoldFlow 9d2c260; one oracle per exported
// precision, computed in eager FP32 from the identically dequantised weights, so every precision
// is held to the same bound):
//   forward  — unconditional (masked sequence), t = 0.6: raw ESM single/pair representations,
//              frames, psi, backbone atoms (atom37/atom14) and both vector fields; L = 32 and 64
//   sample   — the engine's own self-conditioned sampler, T = 2 and T = 3: whole frame trajectory,
//              final prediction, vector fields, psi, atoms; L = 32 and 64
//   sequence-conditioned forward (fp32 · L32 only — the one conditioned fixture): ESM tokens through
//              the GPU ESM-2, and the precomputed-embedding entry the plugin uses for batches.
// The engine is built exactly as foldflow2.worker.ts does (createFoldFlow2Engine with an external
// device, useF16 = device has shader-f16, custom `read`). The only shader-f16-dependent kernels are
// the F16 weight modes (F16_NATIVE vs packed-u32 F16), so the fp16 bundle runs on both a shader-f16
// device and one without; fp32 / int8 use the plugin's default device.
// The plugin UI ships int8 + fp16; fp32 is the engine's reference precision and is covered as well.
//
// Weights live behind a symlink into the remote SSHFS archive (/home/ruh/flame/...; fp32 2.6 GB,
// fp16 1.3 GB, int8 0.65 GB): each bundle is read exactly once per run (the fp16 shards are kept in
// memory for the second device variant).
//
// Isomorphic file: served to the page as /parity/adapters/foldflow2.mjs — no Node imports.

const PRECISIONS = ['int8', 'fp16', 'fp32'];
const LENGTHS = [32, 64];
// test/common.js `check`: every compared tensor must have relRMS < 1e-4 (test/gpu-suite.js).
const REL_RMS = 1e-4;
const SETUP = 'in denovo-webgpu-models/models/foldflow2: tools/bootstrap.sh (export_foldflow2.py → weights/, `python tools/dump_oracle.py --precision {fp32,fp16,int8}` → fixtures/ + .cache/fixtures/)';

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'denovo-webgpu-models/models/foldflow2');
  return {
    mounts: {
      '/foldflow2/fixtures/': env.join(root, 'fixtures'),
      '/foldflow2/.cache/fixtures/': env.join(root, '.cache/fixtures'),
      // Symlink → /home/ruh/flame/archive/denovo-webgpu-models/models/foldflow2/weights (SSHFS).
      '/foldflow2/weights/': env.join(root, 'weights'),
    },
    requires: PRECISIONS.flatMap((p) => LENGTHS.map((L) => ({ path: env.join(root, `fixtures/oracle_${p}_L${L}.json`), hint: SETUP }))),
    args: { weightsDir: env.join(root, 'weights') },
    timeoutMs: 40 * 60_000,
  };
}

const hex = async (buf) => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', buf)), (x) => x.toString(16).padStart(2, '0')).join('');

// Lazy, checksum-verified access to one oracle's tensors (same layout as test/common.js `fixture`).
async function openFixture(kit, precision, L) {
  const meta = await kit.fetchJson(`/foldflow2/fixtures/oracle_${precision}_L${L}.json`);
  const cache = new Map();
  return {
    meta,
    has: (name) => name in meta.tensors,
    async get(name) {
      if (cache.has(name)) return cache.get(name);
      const t = meta.tensors[name];
      if (!t) throw new Error(`oracle_${precision}_L${L}: no tensor ${name}`);
      const bytes = await kit.fetchBuffer(`/foldflow2/${t.file}`);
      if ((await hex(bytes)) !== t.sha256) throw new Error(`oracle SHA-256 failure: ${name}`);
      const v = new Float32Array(bytes);
      if (v.length !== t.shape.reduce((a, b) => a * b, 1)) throw new Error(`oracle shape: ${name}`);
      cache.set(name, v);
      return v;
    },
  };
}

// N, CA, C, CB, O of each residue out of an atom37 block (test/common.js `firstAtoms`).
function firstAtoms(a) {
  const L = a.length / 111;
  const r = new Float32Array(L * 15);
  for (let i = 0; i < L; i++) r.set(a.subarray(i * 111, i * 111 + 15), i * 15);
  return r;
}

export async function page(kit, args) {
  const gpuMod = await import('/vendor/foldflow2/webgpu/index.js');

  const devices = [];
  if (kit.hasF16()) devices.push({ label: 'shader-f16 on', device: await kit.requestDevice({ f16: true }) });
  else kit.skip({ condition: 'all cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  devices.push({ label: 'shader-f16 off', device: await kit.requestDevice({ f16: false }) });

  // One row per case: the worst tensor of the set the sibling suite checks, each at the same bound.
  const recordWorst = (condition, precision, pairs, coordsPair, ms) => {
    const worst = { relRMS: 0, maxAbs: 0, nanInfCount: 0, cosineSim: 1 };
    let worstKey = '';
    let n = 0;
    for (const [key, actual, expected] of pairs) {
      const m = kit.metrics.compare(actual, expected, { bits: false });
      n += m.n;
      worst.nanInfCount += m.nanInfCount;
      worst.maxAbs = Math.max(worst.maxAbs, m.maxAbs);
      worst.cosineSim = Math.min(worst.cosineSim, m.cosineSim);
      if (m.relRMS > worst.relRMS || Number.isNaN(m.relRMS)) {
        worst.relRMS = m.relRMS;
        worstKey = key;
      }
    }
    kit.record({
      condition,
      precision,
      metrics: { n, ...worst, rmsd: kit.metrics.rmsd(coordsPair[0], coordsPair[1]) },
      thresholds: { relRMS: REL_RMS },
      note: `worst of ${pairs.length} tensors: ${worstKey}`,
      ms,
    });
  };

  for (const precision of PRECISIONS) {
    // Only the F16 weight kernels differ between device kinds.
    const variants = precision === 'fp16' ? devices : devices.slice(0, 1);
    const names = (label) => [
      ...LENGTHS.flatMap((L) => [`unconditional · forward · L${L} · ${label}`, `unconditional · sample T=2 · L${L} · ${label}`, `unconditional · sample T=3 · L${L} · ${label}`]),
      ...(precision === 'fp32' ? ['tokens', 'precomputed embedding'].map((mode) => `sequence-conditioned · forward (${mode}) · L32 · ${label}`) : []),
    ];
    const wanted = variants.filter((d) => names(d.label).some((c) => kit.want(c, precision)));
    if (wanted.length === 0) continue;
    const base = `/foldflow2/weights/${precision}`;
    if (!(await kit.exists(`${base}/manifest.json`))) {
      kit.skip({ condition: '(all)', precision, reason: `missing weights: ${args.weightsDir}/${precision}/manifest.json — ${SETUP}` });
      continue;
    }
    const shardCache = wanted.length > 1 ? new Map() : null;
    const read = async (url) => {
      if (shardCache?.has(url)) return shardCache.get(url);
      const buf = await kit.fetchBuffer(url);
      shardCache?.set(url, buf);
      return buf;
    };

    for (const { label, device } of wanted) {
      const [engine, loadMs] = await kit.timed(() =>
        gpuMod.createFoldFlow2Engine({
          baseUrl: base,
          precision,
          device,
          useF16: device.features.has('shader-f16'),
          allowSoftwareFallback: false,
          cache: 'none',
          read,
        }),
      );
      kit.log(`loaded ${precision} on ${label} in ${(loadMs / 1000).toFixed(1)} s`);
      try {
        for (const L of LENGTHS) {
          const fx = await openFixture(kit, precision, L);
          const initial = await fx.get('initial');

          let condition = `unconditional · forward · L${L} · ${label}`;
          if (kit.want(condition, precision)) {
            const [r, ms] = await kit.timed(() => engine.forward({ length: L, initial, trace: true }));
            const atom37 = await fx.get('forward.atom37');
            recordWorst(condition, precision, [
              ['esm.single', r.trace['esm.single'], await fx.get('esm.single')],
              ['esm.pair', r.trace['esm.pair'], await fx.get('esm.pair')],
              ['rigids', r.rigids, await fx.get('forward.rigids')],
              ['psi', r.psi, await fx.get('forward.psi')],
              ['atoms', r.atoms, firstAtoms(atom37)],
              ['atom37', r.atom37, atom37],
              ['atom14', r.atom14, await fx.get('forward.atom14')],
              ['rotVF', r.rotVectorfield, await fx.get('forward.rot_vectorfield')],
              ['transVF', r.transVectorfield, await fx.get('forward.trans_vectorfield')],
            ], [r.atoms, firstAtoms(atom37)], ms);
          }

          for (const steps of [2, 3]) {
            condition = `unconditional · sample T=${steps} · L${L} · ${label}`;
            if (!kit.want(condition, precision)) continue;
            const [s, ms] = await kit.timed(() => engine.sample({ length: L, initial, trace: false, steps }));
            const trajectory = new Float32Array(steps * L * 7);
            s.trajectory.forEach((frames, i) => trajectory.set(frames, i * L * 7));
            const atoms = await fx.get(`T${steps}.atoms`);
            recordWorst(condition, precision, [
              ['trajectory', trajectory, await fx.get(`T${steps}.trajectory`)],
              ['rotVF', s.rotVectorfield, await fx.get(`T${steps}.rotVF`)],
              ['transVF', s.transVectorfield, await fx.get(`T${steps}.transVF`)],
              ['pred', s.rigids, await fx.get(`T${steps}.step${steps - 1}.pred`)],
              ['atoms', s.atoms, firstAtoms(atoms)],
              ['psi', s.psi, await fx.get(`T${steps}.psi`)],
              ['atom37', s.atom37, atoms],
            ], [s.atoms, firstAtoms(atoms)], ms);
          }

          if (fx.has('conditioned.rigids')) {
            for (const mode of ['tokens', 'precomputed embedding']) {
              condition = `sequence-conditioned · forward (${mode}) · L${L} · ${label}`;
              if (!kit.want(condition, precision)) continue;
              const conditioning = mode === 'tokens'
                ? { esmTokens: Array.from(await fx.get('conditioned.tokens')) }
                : { seqEmbed: { single: await fx.get('conditioned.single'), pair: await fx.get('conditioned.pair') } };
              const [c, ms] = await kit.timed(() => engine.forward({ length: L, initial, ...conditioning }));
              const atom37 = await fx.get('conditioned.atom37');
              recordWorst(condition, precision, [
                ['rigids', c.rigids, await fx.get('conditioned.rigids')],
                ['psi', c.psi, await fx.get('conditioned.psi')],
                ['atom37', c.atom37, atom37],
                ['atom14', c.atom14, await fx.get('conditioned.atom14')],
              ], [c.atom37, atom37], ms);
            }
          }
        }
      } finally {
        engine.destroy();
      }
    }
    shardCache?.clear();
  }
  for (const { device } of devices) device.destroy();
}
