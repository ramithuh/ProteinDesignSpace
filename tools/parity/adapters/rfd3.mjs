// RFdiffusion3 parity: the vendored WebGPU engine (web/static/vendor/rfd3) against the frozen PyTorch
// oracles of denovo-webgpu-models/models/rfd3 (upstream RFD3, real checkpoint, FP32 eager kernels):
//   (F) the JS featurizer the plugin drives (`buildInput`) against the upstream feature tensors;
//   (I) the token/atom initializer trunk (Q_L_init, C_L, P_LL, S_I, Z_II);
//   (D) one denoiser call (2 recycles) — coordinates, sequence logits, sequence argmax — for the 14
//       fixture conditions: unconditional monomer, cyclic, atomic/unindexed/triad motifs, ligand (ATP),
//       DNA, RNA, binder hotspot, multichain, fixed backbone, sequence redesign, partial diffusion, …;
//   (R) monomer with 1 and 3 recycles; (N) the kNN neighbour selection (multichain, exact);
//   (T) full sampler trajectories with the oracle's noise: monomer, motif re-alignment, C2 symmetry;
//   (Q) fp16 / int8: the denoiser against PyTorch run with the SAME quantised weights
//       (fixtures/quantized-oracle.json: monomer, atomic-motif, ligand, dna).
// Bounds are the sibling's test/model-gpu.test.mjs assertions (absolute, Å / logits) and
// test/input.test.mjs (featurizer). That suite only asserts finiteness for fp16/int8 rows compared with
// the FP32 oracle, so those comparisons have no validated bound and are not recorded here: at fp16/int8
// only the four quantised-oracle conditions are gated (RNA has no quantised oracle).
// The engine is built as rfd3.worker.ts does: architecture.json from the vendor dir, caller-supplied
// device, `read` hook, cache 'none'. ops.js has a packed-f16 panel path that needs shader-f16, so fp16 is
// run on both a shader-f16 device and a plain one; fp32/int8 on the shader-f16 device only.
//
// Isomorphic file: served to the page as /parity/adapters/rfd3.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
const ORACLE_DIR = { monomer: 'oracle', cyclic: 'oracle', 'atomic-motif': 'oracle' };
// test/model-worker.js case order; the label is the condition family used in the row name.
const CASES = [
  ['monomer', 'unconditional'],
  ['cyclic', 'unconditional cyclic'],
  ['atomic-motif', 'motif (indexed atomic)'],
  ['unindexed', 'motif (unindexed)'],
  ['atomic-triad', 'motif (catalytic triad)'],
  ['fixed-backbone', 'motif (fixed backbone)'],
  ['sequence-redesign', 'motif (sequence redesign)'],
  ['partial', 'partial diffusion'],
  ['ligand', 'ligand (ATP)'],
  ['dna', 'dna'],
  ['rna', 'rna'],
  ['binder-hotspot', 'binder hotspot'],
  ['hbond-exposure', 'hbond + exposure conditioning'],
  ['multichain', 'multichain'],
];
// test/model-gpu.test.mjs — fp32 rows: maxAbsDiff < 0.001 (initializer, X_L), < 0.02 (sequence logits),
// < 0.5 (sequence indices, i.e. exact); trajectory: maxAbsDiff < 0.02 and rmse < 0.005.
// quantized-denoiser rows: X_L < 0.001, logits < 0.1, indices < 0.5.
const ABS = 1e-3;
const LOGITS_FP32 = 0.02;
const LOGITS_QUANT = 0.1;
const INDEX = 0.5;
const TRAJ_ABS = 0.02;
const TRAJ_RMSE = 0.005;
// test/input.test.mjs: every feature tensor max |Δ| < 2e-6.
const FEATURE_ABS = 2e-6;

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'denovo-webgpu-models/models/rfd3');
  const gen = `in ${root}: python tools/generate_oracle.py && python tools/generate_sampler_oracle.py && python tools/generate_quantized_oracle.py && python tools/generate_neighbour_oracle.py`;
  return {
    // `weights` inside this root is a symlink to the /home/ruh/flame SSHFS archive; the engine fetches
    // only the manifest + shards it names.
    mounts: { '/rfd3/': root },
    requires: [
      { path: env.join(root, 'fixtures/oracle/monomer.json'), hint: gen },
      { path: env.join(root, 'fixtures/sampler-oracle.json'), hint: gen },
      { path: env.join(root, 'fixtures/quantized-oracle.json'), hint: gen },
    ],
    args: { root },
    timeoutMs: 30 * 60_000,
  };
}

function maxAbs(a, b) {
  if (a.length !== b.length || !a.length) return NaN;
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (!(d <= m)) m = d; // keeps NaN
  }
  return m;
}

function rmse(a, b) {
  if (a.length !== b.length || !a.length) return NaN;
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s / a.length);
}

function concat(parts) {
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.length;
  }
  return out;
}

const f32 = (t) => (t.data instanceof Float32Array ? t.data : Float32Array.from(t.data));

export async function page(kit, args) {
  const gpuMod = await import('/vendor/rfd3/webgpu/index.js');
  const { buildInput } = await import('/vendor/rfd3/shared/input.js');
  const architecture = await kit.fetchJson('/vendor/rfd3/fixtures/architecture.json');
  const samplerOracle = await kit.fetchJson('/rfd3/fixtures/sampler-oracle.json');
  const quantized = await kit.fetchJson('/rfd3/fixtures/quantized-oracle.json');
  const genHint = `in ${args.root}: python tools/generate_oracle.py`;

  // Fixtures are JSON (multichain is ~100 MB): parse each at most once and drop the big ones after use.
  const fixtures = new Map();
  const fixturePath = (name) => `fixtures/${ORACLE_DIR[name] ?? 'oracle-pass2'}/${name}.json`;
  const fixture = async (name) => {
    if (!fixtures.has(name)) fixtures.set(name, (await kit.exists(`/rfd3/${fixturePath(name)}`)) ? await kit.fetchJson(`/rfd3/${fixturePath(name)}`) : null);
    return fixtures.get(name);
  };
  const featuresOf = (fx) => Object.fromEntries(Object.entries(fx.features).map(([k, v]) => [k, k === 'sym_transform' ? v : new Float32Array(v.data)]));

  // --- (F) JS featurizer vs the upstream feature tensors (test/input.test.mjs) ----------------------
  for (const [name, label] of CASES) {
    const condition = `featurizer · ${label} [${name}]`;
    if (!kit.want(condition)) continue;
    const fx = await fixture(name);
    if (!fx) {
      kit.skip({ condition, reason: `missing oracle: ${args.root}/${fixturePath(name)} — ${genHint}` });
      continue;
    }
    const spec = { ...fx.specification };
    // The oracle records the absolute path of the conditioning structure; it lives next to the fixtures.
    if (spec.input) spec.input = await kit.fetchText(`/rfd3/fixtures/${spec.input.split('/').pop()}`);
    spec.cyclic = Boolean(spec.cyclic_chains);
    const [input, ms] = await kit.timed(async () => buildInput({ ...spec, cleanupGuideposts: false }));
    const keys = Object.keys(fx.features).sort();
    let worst = 0;
    let keyMismatch = Object.keys(input.features).sort().join() === keys.join() ? 0 : 1;
    const actual = [];
    const expected = [];
    for (const key of keys) {
      const a = input.features[key];
      const e = fx.features[key].data;
      if (!a || a.length !== e.length) {
        keyMismatch++;
        continue;
      }
      worst = Math.max(worst, maxAbs(a, e));
      actual.push(Float32Array.from(a));
      expected.push(Float32Array.from(e));
    }
    kit.record({ condition, backend: 'js', oracle: 'pytorch', actual: concat(actual), expected: concat(expected), metrics: { featureKeyMismatch: keyMismatch }, thresholds: { maxAbs: FEATURE_ABS, featureKeyMismatch: 0 }, ms });
    if (name === 'multichain') fixtures.delete(name);
  }
  if (kit.want('featurizer · symmetry C2')) {
    // test/input.test.mjs "C2 high-level symmetry features match upstream" (deepEqual → exact).
    const want = samplerOracle.symmetry.features;
    const [features, ms] = await kit.timed(async () => buildInput({ length: 4, symmetry: { id: 'C2' } }).features);
    const keys = Object.keys(want).filter((k) => k !== 'sym_transform');
    const missing = keys.filter((k) => !features[k] || features[k].length !== want[k].data.length).length;
    const ok = keys.filter((k) => features[k] && features[k].length === want[k].data.length);
    kit.record({ condition: 'featurizer · symmetry C2', backend: 'js', oracle: 'pytorch', actual: concat(ok.map((k) => Float32Array.from(features[k]))), expected: concat(ok.map((k) => Float32Array.from(want[k].data))), metrics: { featureKeyMismatch: missing }, thresholds: { maxAbs: 0, featureKeyMismatch: 0 }, ms });
  }

  const f16Device = kit.hasF16() ? await kit.requestDevice({ f16: true }) : null;
  const plainDevice = await kit.requestDevice({ f16: false });

  for (const precision of PRECISIONS) {
    const variants = [];
    if (f16Device) variants.push({ label: 'shader-f16 on', device: f16Device });
    else if (precision === 'fp16') kit.skip({ condition: 'all cases · shader-f16 on', precision, reason: 'adapter lacks shader-f16' });
    if (!f16Device || precision === 'fp16') variants.push({ label: 'shader-f16 off', device: plainDevice });

    // Row names for this precision, so --filter can be honoured before any weights are read.
    const fp32 = precision === 'fp32';
    const rowNames = (label) => {
      const names = [];
      for (const [name, family] of CASES) {
        if (fp32) names.push(`initializer · ${family} [${name}] · ${label}`, `denoiser · ${family} [${name}] · ${label}`);
        else if (quantized[precision]?.[name]) names.push(`denoiser (quantised-weights oracle) · ${family} [${name}] · ${label}`);
      }
      if (fp32) names.push(`denoiser · unconditional [monomer] 1 recycle · ${label}`, `denoiser · unconditional [monomer] 3 recycles · ${label}`, `neighbours · multichain atom kNN · ${label}`, `neighbours · multichain token kNN · ${label}`, `sampler trajectory · unconditional [monomer] · ${label}`, `sampler trajectory · motif re-alignment [aligned-motif] · ${label}`, `sampler trajectory · symmetry C2 · ${label}`);
      return names;
    };

    // Shards come over SSHFS: when two device variants need them (fp16), read each file once.
    const files = variants.length > 1 ? new Map() : null;
    const read = async (url) => {
      if (!files) return kit.fetchBuffer(url);
      if (!files.has(url)) files.set(url, await kit.fetchBuffer(url));
      return files.get(url);
    };

    for (const { label, device } of variants) {
      if (!rowNames(label).some((n) => kit.want(n, precision))) continue;
      if (!(await kit.exists(`/rfd3/weights/${precision}/manifest.json`))) {
        kit.skip({ condition: `all engine cases · ${label}`, precision, reason: `missing weights: ${args.root}/weights/${precision}/manifest.json — in ${args.root}: python tools/export_weights.py (weights/ is a symlink into the /home/ruh/flame SSHFS archive; check it is mounted)` });
        continue;
      }
      const [engine, loadMs] = await kit.timed(() =>
        gpuMod.createRfd3Engine({ architecture, baseURL: new URL('/rfd3/weights/', location.href).href, precision, device, allowSoftwareFallback: true, cache: 'none', read }),
      );
      kit.log(`${precision} · ${label}: engine ready in ${(loadMs / 1000).toFixed(1)} s`);
      const row = { precision, backend: 'webgpu', oracle: 'pytorch' };
      try {
        for (const [name, family] of CASES) {
          const cInit = `initializer · ${family} [${name}] · ${label}`;
          const cDen = `denoiser · ${family} [${name}] · ${label}`;
          const cQuant = `denoiser (quantised-weights oracle) · ${family} [${name}] · ${label}`;
          const cRec = (r) => `denoiser · unconditional [monomer] ${r} recycle${r > 1 ? 's' : ''} · ${label}`;
          const cNb = (token) => `neighbours · multichain ${token ? 'token' : 'atom'} kNN · ${label}`;
          const cTraj = `sampler trajectory · unconditional [monomer] · ${label}`;
          const q = quantized[precision]?.[name];
          const wants = {
            init: fp32 && kit.want(cInit, precision),
            den: fp32 && kit.want(cDen, precision),
            quant: Boolean(q) && kit.want(cQuant, precision),
            rec: fp32 && name === 'monomer' && [1, 3].filter((r) => kit.want(cRec(r), precision)),
            nb: fp32 && name === 'multichain' && [false, true].filter((t) => kit.want(cNb(t), precision)),
            traj: fp32 && name === 'monomer' && kit.want(cTraj, precision),
          };
          if (!wants.init && !wants.den && !wants.quant && !wants.rec?.length && !wants.nb?.length && !wants.traj) continue;
          const fx = await fixture(name);
          if (!fx) {
            kit.skip({ condition: `${family} [${name}] · ${label}`, precision, reason: `missing oracle: ${args.root}/${fixturePath(name)} — ${genHint}` });
            continue;
          }
          const features = featuresOf(fx);
          const X = new Float32Array(fx.X_noisy_L.data);
          const handle = await engine.initialize(features);
          try {
            // --- (I) initializer trunk --------------------------------------------------------------
            if (wants.init) {
              const [init, ms] = await kit.timed(() => engine.readInitializer(handle));
              const keys = Object.keys(fx.initializer);
              const missing = keys.filter((k) => !init[k]);
              if (missing.length) kit.fail({ condition: cInit, ...row, reason: `initializer lacks ${missing.join(', ')}`, ms });
              else kit.record({ condition: cInit, ...row, actual: concat(keys.map((k) => init[k].data)), expected: concat(keys.map((k) => f32(fx.initializer[k]))), thresholds: { maxAbs: ABS }, ms });
            }
            // --- (N) neighbour selection (exact) ----------------------------------------------------
            for (const token of wants.nb || []) {
              const nbOracle = (await kit.exists('/rfd3/fixtures/neighbour-oracle.json')) ? (await kit.fetchJson('/rfd3/fixtures/neighbour-oracle.json'))[token ? 'token' : 'atom'] : null;
              if (!nbOracle) {
                kit.skip({ condition: cNb(token), precision, reason: `missing oracle: ${args.root}/fixtures/neighbour-oracle.json — in ${args.root}: python tools/generate_neighbour_oracle.py` });
                continue;
              }
              const [actual, ms] = await kit.timed(() => engine.inspectNeighbours(handle, new Float32Array(nbOracle.coordinates), { token }));
              const n = nbOracle.tokens.length;
              const expected = new Float32Array(n * n);
              for (let i = 0; i < n; i++) for (const j of nbOracle.indices[0][i]) expected[i * n + j]++;
              let differenceCount = actual.length === expected.length ? 0 : NaN;
              for (let i = 0; i < expected.length; i++) if (actual[i] !== expected[i]) differenceCount++;
              kit.record({ condition: cNb(token), ...row, actual, expected, metrics: { differenceCount }, thresholds: { differenceCount: 0 }, ms });
            }
            // --- (D)/(Q) one denoiser call, 2 recycles ----------------------------------------------
            if (wants.den || wants.quant) {
              const [out, ms] = await kit.timed(() => engine.run({ features, X_noisy_L: X, t: fx.t.data, n_recycle: 2, initializer: handle }));
              const gateAgainst = (condition, want, logitsBound) =>
                kit.record({
                  condition,
                  ...row,
                  actual: out.X_L.data,
                  expected: f32(want.X_L),
                  coords: true,
                  metrics: { logitsMaxAbs: maxAbs(out.sequence_logits_I.data, want.sequence_logits_I.data), sequenceIndexMaxAbs: maxAbs(out.sequence_indices_I.data, want.sequence_indices_I.data) },
                  thresholds: { maxAbs: ABS, logitsMaxAbs: logitsBound, sequenceIndexMaxAbs: INDEX },
                  ms,
                });
              if (wants.den) gateAgainst(cDen, fx.output, LOGITS_FP32);
              if (wants.quant) gateAgainst(cQuant, q, LOGITS_QUANT);
            }
            // --- (R) other recycle counts -----------------------------------------------------------
            for (const r of wants.rec || []) {
              const [out, ms] = await kit.timed(() => engine.run({ features, X_noisy_L: X, t: fx.t.data, n_recycle: r, initializer: handle }));
              kit.record({ condition: cRec(r), ...row, actual: out.X_L.data, expected: f32(samplerOracle.recycles[r].X_L), coords: true, thresholds: { maxAbs: ABS }, ms });
            }
          } finally {
            engine.releaseInitializer(handle);
          }
          // --- (T) monomer trajectory with the oracle's draws ---------------------------------------
          if (wants.traj && fx.trajectory) {
            const tr = fx.trajectory;
            const [out, ms] = await kit.timed(() =>
              engine.sample({ features, coordinates: new Float32Array(tr.coordinates.data), schedule: tr.schedule.data, random: { initial: new Float32Array(tr.random[0].data), steps: tr.random.slice(1).map((v) => new Float32Array(v.data)) }, n_recycle: 2, seed: 0 }),
            );
            const want = f32(tr.output.X_L);
            kit.record({ condition: cTraj, ...row, actual: out.X_L.data, expected: want, coords: true, metrics: { rmse: rmse(out.X_L.data, want) }, thresholds: { maxAbs: TRAJ_ABS, rmse: TRAJ_RMSE }, ms });
          }
          if (name === 'multichain') fixtures.delete(name);
        }

        // --- (T) sampler-oracle trajectories: motif re-alignment and C2 symmetry (fp32) -------------
        for (const [name, condition] of fp32 ? [['aligned-motif', `sampler trajectory · motif re-alignment [aligned-motif] · ${label}`], ['symmetry', `sampler trajectory · symmetry C2 · ${label}`]] : []) {
          if (!kit.want(condition, precision)) continue;
          const fx = samplerOracle[name];
          const features = featuresOf(fx);
          const normals = fx.normal;
          const uniform = fx.uniform;
          const random = { initial: new Float32Array(normals[0].data), steps: normals.slice(1).filter((v) => v.shape[1] !== 1).map((v) => new Float32Array(v.data)) };
          if (name === 'aligned-motif') {
            // The saved [1,1,3] normals are the per-step rigid re-alignment translations, the uniforms
            // their Euler angles (test/model-worker.js).
            const translations = normals.filter((v) => v.shape[1] === 1);
            const aug = translations.map((v, i) => ({ translation: v.data, angles: [0, 1, 2].map((c) => Math.fround(uniform[i * 3 + c].data[0] * Math.fround(2 * Math.PI))) }));
            random.finalAugmentation = aug.pop();
            random.augmentations = aug;
          }
          const [out, ms] = await kit.timed(() => engine.sample({ features, coordinates: new Float32Array(fx.coordinates.data), schedule: fx.schedule.data, random, seed: 0, n_recycle: 2, allowRealignment: name === 'aligned-motif' }));
          const want = f32(fx.output.X_L);
          kit.record({ condition, ...row, actual: out.X_L.data, expected: want, coords: true, metrics: { rmse: rmse(out.X_L.data, want) }, thresholds: { maxAbs: TRAJ_ABS, rmse: TRAJ_RMSE }, ms });
        }
      } finally {
        engine.destroy();
      }
    }
    files?.clear();
  }
  f16Device?.destroy();
  plainDevice.destroy();
}
