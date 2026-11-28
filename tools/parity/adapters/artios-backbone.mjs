// ArtiosBackbone parity: the vendored WebGPU denoiser (web/static/vendor/artios-backbone) against
//   (A) the frozen PyTorch DiffusionModule step oracle (motif + ligand, cold and self-conditioned), and
//   (B) the vendored CPU-JS denoiser on conditions the PyTorch fixture does not cover
//       (unconditional / motif-only / ligand-only, S=1 and S=4, shared and per-sample noise levels).
// Each precision loads the bundle the plugin ships for it and builds the engine exactly as
// artios-backbone.worker.ts does; every case runs on a shader-f16 device and on one without it.
//
// Isomorphic file: served to the page as /parity/adapters/artios-backbone.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
// Bounds of artios-webgpu/test/real-oracle-gpu.test.mjs (relative RMS over all coordinates).
const REL_RMS = { fp32: 1e-4, fp16: 5e-3, int8: 5e-2 };
// GPU pair conditioning is FP32 at every precision and must reproduce the host z.
const PAIR_Z_REL_RMS = 1e-4;

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'artios-webgpu');
  const setup = 'in artios-webgpu: python tools/backbone/export_backbone.py && python tools/backbone/dump_oracle.py';
  return {
    mounts: { '/artios/': root },
    requires: [
      { path: env.join(root, 'fixtures/backbone/step_oracle.json'), hint: setup },
      ...PRECISIONS.map((p) => ({ path: env.join(root, `.cache/weights/backbone/export/${p}/manifest.json`), hint: setup })),
    ],
    timeoutMs: 30 * 60_000,
  };
}

function unpack(entry) {
  if (entry.dtype === 'bool') return Uint8Array.from(entry.data, (v) => (v ? 1 : 0));
  if (entry.dtype === 'int32') return Int32Array.from(entry.data);
  return Float32Array.from(entry.data);
}

// Deterministic normals for the extra samples of the batched cases.
function normals(seed, n) {
  let a = seed >>> 0;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.sqrt(-2 * Math.log(uniform() + 1e-12)) * Math.cos(2 * Math.PI * uniform());
  return out;
}

/**
 * Derive a feature block from the oracle's: keep the first `nToken` tokens / `nAtom` atoms and
 * optionally clear the motif conditioning. Rows are atom- or token-indexed by the fixture's shape[0].
 */
function deriveFeatures(oracle, { nToken, nAtom, clearMotif }) {
  const { n_atom: A, n_token: N } = oracle.dims;
  const out = {};
  for (const [name, entry] of Object.entries(oracle.features)) {
    const full = unpack(entry);
    const rows = entry.shape[0] === A ? [A, nAtom] : entry.shape[0] === N ? [N, nToken] : null;
    if (!rows) throw new Error(`feature ${name}: leading dim ${entry.shape[0]} is neither n_atom nor n_token`);
    out[name] = full.slice(0, (full.length / rows[0]) * rows[1]);
  }
  if (clearMotif) {
    for (const name of ['is_motif', 'is_motif_related', 'is_motif_token', 'is_motif_related_token', 'motif_restype', 'motif_coordinate']) out[name].fill(0);
    out.motif_depth_norm.fill(-1);
  }
  out.nAtom = nAtom;
  out.nToken = nToken;
  return out;
}

export async function page(kit) {
  const shared = await import('/vendor/artios-backbone/shared/index.js');
  const cpuMod = await import('/vendor/artios-backbone/cpu/index.js');
  const gpuMod = await import('/vendor/artios-backbone/webgpu/index.js');

  const oracle = await kit.fetchJson('/artios/fixtures/backbone/step_oracle.json');
  const { n_atom: A, n_token: N } = oracle.dims;
  const sigma = oracle.edm.noise_level;
  const motifAugmentation = {
    rotation: oracle.motif_augmentation.rotation,
    translation: oracle.motif_augmentation.translation,
    sTrans: oracle.motif_augmentation.s_trans,
  };
  const rNoisy = unpack(oracle.inputs.r_noisy);
  const prevPred = unpack(oracle.inputs.prev_pred);
  const wantCold = unpack(oracle.outputs.coords_pred);
  const wantSelfCond = unpack(oracle.outputs.coords_pred_self_conditioned);

  // Protein = tokens 0-3 / atoms 0-9 of the fixture (motif on tokens 2-3); ligand = tokens 4-7.
  const nProtToken = oracle.features.is_protein_token.data.filter(Boolean).length;
  const nProtAtom = oracle.features.is_protein.data.filter(Boolean).length;
  const variants = [
    { name: 'unconditional', nToken: nProtToken, nAtom: nProtAtom, clearMotif: true },
    { name: 'motif', nToken: nProtToken, nAtom: nProtAtom, clearMotif: false },
    { name: 'ligand', nToken: N, nAtom: A, clearMotif: true },
  ];
  const S = 4;
  const tPerSample = [sigma, 160.0, 21.3, 0.75];

  const devices = [];
  if (kit.hasF16()) devices.push({ label: 'shader-f16 on', device: await kit.requestDevice({ f16: true }) });
  else kit.skip({ condition: 'all cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  devices.push({ label: 'shader-f16 off', device: await kit.requestDevice({ f16: false }) });

  for (const precision of PRECISIONS) {
    const base = `/artios/.cache/weights/backbone/export/${precision}`;
    const bundle = await shared.loadWeightBundle({
      manifest: await kit.fetchJson(`${base}/manifest.json`),
      fetchShard: (name) => kit.fetchBytes(`${base}/${name}`),
      verify: true,
    });
    const cpuModel = cpuMod.createArtiosBackboneCPU({ weights: bundle, config: bundle.config });
    const tol = { relRMS: REL_RMS[precision] };

    // --- (A) PyTorch oracle: motif + ligand ------------------------------------------------------
    const features = deriveFeatures(oracle, { nToken: N, nAtom: A, clearMotif: false });
    const cache = cpuModel.conditioningCache(features, { motifAugmentation });

    if (kit.want('cpu-js', precision)) {
      const [cold, ms] = await kit.timed(() => cpuModel.denoise({ features, rNoisy, noiseLevel: sigma, cache }));
      kit.record({ condition: 'motif+ligand · cold · cpu-js', precision, backend: 'cpu-js', oracle: 'pytorch', actual: cold, expected: wantCold, thresholds: tol, coords: true, ms });
      const [sc, ms2] = await kit.timed(() => cpuModel.denoise({ features, rNoisy, noiseLevel: sigma, cache, prevPred }));
      kit.record({ condition: 'motif+ligand · self-cond · cpu-js', precision, backend: 'cpu-js', oracle: 'pytorch', actual: sc, expected: wantSelfCond, thresholds: tol, coords: true, ms: ms2 });
    }

    // --- (B) CPU-JS references for the conditions the fixture lacks -------------------------------
    const derived = [];
    for (const v of variants) {
      if (!kit.want(v.name, precision)) continue;
      const f = cpuMod.prepareFeatures(deriveFeatures(oracle, v));
      const aug = v.clearMotif ? undefined : { motifAugmentation };
      const vCache = cpuModel.conditioningCache(f, aug);
      const n = v.nAtom * 3;
      // Sample 0 is the fixture's noisy input; the rest are fresh draws at each sample's noise level.
      const xShared = new Float32Array(S * n);
      const xPer = new Float32Array(S * n);
      const prev = new Float32Array(S * n);
      const z = normals(0xa57105 + v.nAtom, 3 * S * n);
      for (let s = 0; s < S; s++) {
        for (let i = 0; i < n; i++) {
          xShared[s * n + i] = s === 0 ? rNoisy[i] : z[s * n + i] * sigma;
          xPer[s * n + i] = s === 0 ? rNoisy[i] : z[(S + s) * n + i] * tPerSample[s];
          prev[s * n + i] = s === 0 ? prevPred[i] : z[(2 * S + s) * n + i] * oracle.edm.sigma_data;
        }
      }
      const cpu = (x, t, p) => {
        const out = new Float32Array(S * n);
        for (let s = 0; s < S; s++) {
          out.set(cpuModel.denoise({ features: f, rNoisy: x.subarray(s * n, (s + 1) * n), noiseLevel: typeof t === 'number' ? t : t[s], cache: vCache, prevPred: p ? p.subarray(s * n, (s + 1) * n) : null }), s * n);
        }
        return out;
      };
      const [wantShared, cpuMs] = await kit.timed(() => cpu(xShared, sigma, null));
      kit.log(`cpu-js reference ${v.name} ${precision}: ${(cpuMs / S).toFixed(0)} ms/sample`);
      derived.push({ v, f, aug, n, xShared, xPer, prev, wantShared, wantPer: cpu(xPer, tPerSample, null), wantPerSelfCond: cpu(xPer, tPerSample, prev) });
    }

    for (const { label, device } of devices) {
      const tag = (s) => `${s} · ${label}`;
      const engine = await gpuMod.createArtiosBackboneGpu({ device, weights: bundle, config: bundle.config, precision });
      try {
        if (kit.want(tag('motif+ligand'), precision)) {
          const cond = await engine.prepareConditioning(cache);
          const [cold, ms] = await kit.timed(() => engine.denoiseStep(rNoisy, sigma, cond));
          kit.record({ condition: tag('motif+ligand · cold'), precision, actual: cold, expected: wantCold, thresholds: tol, coords: true, ms });
          const [sc, ms2] = await kit.timed(() => engine.denoiseStep(rNoisy, sigma, cond, { prevPred }));
          kit.record({ condition: tag('motif+ligand · self-cond'), precision, actual: sc, expected: wantSelfCond, thresholds: tol, coords: true, ms: ms2 });

          // The plugin's path: pair stack deferred to the GPU.
          const deferred = cpuModel.conditioningCache(features, { motifAugmentation, deferPair: true });
          const [condGpu, ms3] = await kit.timed(() => engine.prepareConditioning(deferred, { captureZ: true }));
          kit.record({ condition: tag('motif+ligand · pair z (GPU conditioning)'), precision, oracle: 'cpu-js', actual: condGpu.zHost, expected: cache.z, thresholds: { relRMS: PAIR_Z_REL_RMS }, ms: ms3 });
          const [coldGpu, ms4] = await kit.timed(() => engine.denoiseStep(rNoisy, sigma, condGpu));
          kit.record({ condition: tag('motif+ligand · cold · GPU conditioning'), precision, actual: coldGpu, expected: wantCold, thresholds: tol, coords: true, ms: ms4 });
          const [scGpu, ms5] = await kit.timed(() => engine.denoiseStep(rNoisy, sigma, condGpu, { prevPred }));
          kit.record({ condition: tag('motif+ligand · self-cond · GPU conditioning'), precision, actual: scGpu, expected: wantSelfCond, thresholds: tol, coords: true, ms: ms5 });
        }

        for (const d of derived) {
          const { v, n } = d;
          if (!kit.want(tag(v.name), precision)) continue;
          const cond = await engine.prepareConditioning(cpuModel.conditioningCache(d.f, { ...d.aug, deferPair: true }));
          const rec = (name, actual, expected, ms) => kit.record({ condition: tag(`${v.name} · ${name}`), precision, oracle: 'cpu-js', actual, expected, thresholds: tol, coords: true, ms });
          const [s1, ms1] = await kit.timed(() => engine.denoiseStep(d.xShared.slice(0, n), sigma, cond));
          rec('S=1 cold', s1, d.wantShared.subarray(0, n), ms1);
          const [s4, ms4] = await kit.timed(() => engine.denoiseStep(d.xShared, sigma, cond));
          rec('S=4 cold', s4, d.wantShared, ms4);
          const [s4t, ms4t] = await kit.timed(() => engine.denoiseStep(d.xPer, Float32Array.from(tPerSample), cond));
          rec('S=4 cold per-sample σ', s4t, d.wantPer, ms4t);
          const [s4sc, ms4sc] = await kit.timed(() => engine.denoiseStep(d.xPer, Float32Array.from(tPerSample), cond, { prevPred: d.prev }));
          rec('S=4 self-cond per-sample σ', s4sc, d.wantPerSelfCond, ms4sc);
        }
      } finally {
        engine.destroy();
      }
    }
  }
  for (const { device } of devices) device.destroy();
}
