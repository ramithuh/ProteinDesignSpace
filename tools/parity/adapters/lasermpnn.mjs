// LASErMPNN parity: the vendored WebGPU engine (web/static/vendor/lasermpnn) against the frozen
// PyTorch oracles of lasermpnn-webgpu, on upstream's protonated 4jnj holo example (115 residues,
// 31 ligand atoms, joint sequence design + all-atom side-chain packing):
//   fixtures/oracle_lasermpnn.{json,bin}       FP32: every traced module, sequence logits, the
//                                             uniform-driven sampled sequence, chi angles, the
//                                             rotamer-built coordinates and the per-residue log probs
//   fixtures/oracle_lasermpnn_fp16.{json,bin}  PyTorch re-run on the identically rounded FP16 weights
//   (regenerated) oracle_lasermpnn_int8        the same, on the INT8 bundle — see `plan().requires`
// The FP16/INT8 oracles replay the FP32 run's categorical choices, so for those precisions only the
// continuous outputs are a real comparison (the sampled sequence is forced and is NOT gated there).
//
// Engines are built the way lasermpnn.worker.ts builds them: createLaserMpnnEngine({ device, weights,
// precision, shaderF16: precision === 'fp16' && hasF16 }). The vendored engine only enables its
// shader-f16 kernels on the FP16 bundle, so the two shader paths are exercised as fp16 core vs
// fp16 shader-f16, and every other precision additionally runs on a device without shader-f16.
//
// Isomorphic file: served to the page as /parity/adapters/lasermpnn.mjs — no Node imports.

// lasermpnn-webgpu/test/webgpu_parity.test.mjs: FP32 runtime vs PyTorch at relRMS < 1e-4, the FP16
// core and shader-f16 paths vs the identically rounded FP16 PyTorch run at < 5e-4. INT8 dequantizes
// per row at load and then runs the same FP32 kernels, so it takes the matched-weights FP32 bound.
const TOL = { fp32: 1e-4, fp16: 5e-4, int8: 1e-4 };
const HEAD_TRACES = ['sequence_output_layer', 'chi_prediction_layers.0', 'chi_prediction_layers.1', 'chi_prediction_layers.2', 'chi_prediction_layers.3'];
const INT8_ORACLE = 'oracle_lasermpnn_int8';

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'lasermpnn-webgpu');
  const int8Dir = '/tmp/parity-oracles/lasermpnn';
  const oracle = 'in lasermpnn-webgpu: .venv/bin/python tools/dump_oracle.py';
  const weights = 'in lasermpnn-webgpu: .venv/bin/python tools/export_lasermpnn.py';
  return {
    mounts: { '/lasermpnn/': root, '/lasermpnn-int8/': int8Dir },
    requires: [
      ...['oracle_lasermpnn', 'oracle_lasermpnn_fp16'].flatMap((f) => ['json', 'bin'].map((ext) => ({ path: env.join(root, `fixtures/${f}.${ext}`), hint: oracle }))),
      { path: env.join(root, 'example_pdbs/4jnj-1_prot.pdb'), hint: 'ships with lasermpnn-webgpu (upstream example_pdbs/)' },
      ...['fp32', 'fp16', 'int8'].map((p) => ({ path: env.join(root, 'weights', p, 'manifest.json'), hint: weights })),
      // tools/dump_oracle.py only freezes the FP16 re-run; the INT8 one is generated the same way
      // (upstream loader + export_lasermpnn.reload + dump_oracle.trace replaying the FP32 choices).
      ...['json', 'bin'].map((ext) => ({
        path: env.join(int8Dir, `${INT8_ORACLE}.${ext}`),
        hint: `cd ${root} && .venv/bin/python -I ${env.join(env.repoRoot, 'tools/parity/oracles/dump_lasermpnn_int8.py')} ${root} ${int8Dir}/${INT8_ORACLE}`,
      })),
    ],
    timeoutMs: 25 * 60_000,
  };
}

async function loadOracle(kit, url) {
  const meta = await kit.fetchJson(`${url}.json`);
  const bin = await kit.fetchBuffer(`${url}.bin`);
  const read = (name) => {
    const r = meta.tensors[name];
    if (!r) throw new Error(`${url}: missing oracle tensor ${name}`);
    const b = bin.slice(r.byteOffset, r.byteOffset + r.byteLength);
    return r.dtype === 'I32' ? new Int32Array(b) : new Float32Array(b);
  };
  return { meta, read };
}

/**
 * Both oracle and runtime carry NaN placeholders (residues without a given chi, absent side-chain
 * atoms). Compare only where the reference is finite, and count every position whose finiteness
 * disagrees as a hard failure of its own instead of letting NaN poison the metrics.
 */
function finitePair(actual, expected) {
  if (actual.length !== expected.length) throw new Error(`length mismatch (${actual.length} vs ${expected.length})`);
  const a = [];
  const e = [];
  let nonfiniteMismatch = 0;
  for (let i = 0; i < expected.length; i++) {
    const okE = Number.isFinite(expected[i]);
    const okA = Number.isFinite(actual[i]);
    if (okE !== okA) nonfiniteMismatch++;
    if (okE && okA) {
      a.push(actual[i]);
      e.push(expected[i]);
    }
  }
  return { actual: Float32Array.from(a), expected: Float32Array.from(e), nonfiniteMismatch };
}

const mismatches = (a, b) => {
  if (a.length !== b.length) return Math.max(a.length, b.length);
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
  return n;
};

export async function page(kit) {
  const { GpuBackend, createLaserMpnnEngine } = await import('/vendor/lasermpnn/webgpu/index.js');
  const { LaserModel } = await import('/vendor/lasermpnn/shared/lasermpnn/model.js');
  const { loadWeights } = await import('/vendor/lasermpnn/shared/lasermpnn/weights.js');
  const { makeGeometry } = await import('/vendor/lasermpnn/shared/lasermpnn/geometry.js');
  const { relRMS } = kit.metrics;

  const fp32 = await loadOracle(kit, '/lasermpnn/fixtures/oracle_lasermpnn');
  const rounded = {
    fp16: await loadOracle(kit, '/lasermpnn/fixtures/oracle_lasermpnn_fp16'),
    int8: await loadOracle(kit, `/lasermpnn-int8/${INT8_ORACLE}`),
  };
  const pdbText = await kit.fetchText(`/lasermpnn/${fp32.meta.example}`);

  // The batch the sibling harness feeds the model: upstream's own featurized 4jnj holo graph.
  const r = fp32.read;
  const pair = (k) => {
    const a = r(k);
    const h = a.length / 2;
    return [Array.from(a.slice(0, h)), Array.from(a.slice(h))];
  };
  const batch = {
    length: fp32.meta.length,
    backbone: r('input.backbone_coords'),
    ligandCoords: r('ligand.lig_coords'),
    ligandNodes: r('ligand.lig_nodes'),
    pp: pair('input.pr_pr_edge_index'),
    lp: pair('input.lig_pr_edge_index'),
    ll: pair('ligand.lig_lig_edge_index'),
    ppDistances: r('input.pr_pr_edge_distance'),
    lpDistances: r('input.lig_pr_edge_distance'),
    llDistances: r('ligand.lig_lig_edge_distance'),
    sequence: r('input.sequence_indices'),
    chi: r('input.chi_angles'),
    fixed: r('input.chain_mask'),
    decodingOrder: Array.from(r('input.decoding_order')),
  };
  const uniforms = r('rng.categorical_uniforms');
  const choices = r('rng.categorical_indices');
  const wantSeq = r('output.sampled_sequence_indices');
  const wantChi = r('output.sampled_chi_degrees');
  const wantCoords = r('output.coords');
  const wantLogits = r('output.sequence_logits');

  const bundles = {};
  const getBundle = async (precision) => (bundles[precision] ??= await loadWeights(`/lasermpnn/weights/${precision}`, { cache: false }));

  /** One continuous-output row, NaN-masked against its oracle. */
  const recordFinite = ({ condition, precision, oracle, backend = 'webgpu', actual, expected, extra = {}, thresholds = {}, ms, note, classes, coords }) => {
    const f = finitePair(actual, expected);
    kit.record({
      condition, precision, backend, oracle, actual: f.actual, expected: f.expected, classes, coords, ms, note,
      metrics: { nonfiniteMismatch: f.nonfiniteMismatch, ...extra },
      thresholds: { relRMS: TOL[precision], nonfiniteMismatch: 0, ...thresholds },
    });
  };

  const devices = [];
  if (kit.hasF16()) devices.push({ label: 'shader-f16 on', device: await kit.requestDevice({ f16: true }), f16: true });
  else kit.skip({ condition: 'all cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  devices.push({ label: 'shader-f16 off', device: await kit.requestDevice({ f16: false }), f16: false });

  for (const { label, device, f16 } of devices) {
    const tag = (s) => `${s} · ${label}`;
    // The engine only compiles its f16 kernels for the FP16 bundle; on an f16 device that is the
    // extra variant, everything else runs the f32 kernels.
    const runs = [
      { precision: 'fp32', shaderF16: false, variant: '' },
      { precision: 'fp16', shaderF16: false, variant: ' · core kernels' },
      ...(f16 ? [{ precision: 'fp16', shaderF16: true, variant: ' · f16 kernels' }] : []),
      { precision: 'int8', shaderF16: false, variant: '' },
    ];

    for (const { precision, shaderF16, variant } of runs) {
      const name = (s) => tag(`${s}${variant}`);
      if (!kit.want(name('ligand-conditioned'), precision) && !kit.want(name('sequence design'), precision) && !kit.want(name('sidechain packing'), precision) && !kit.want(name('design()'), precision)) continue;
      const bundle = await getBundle(precision);
      const backend = await GpuBackend.create(device, bundle.tensors, { shaderF16 });
      const model = new LaserModel(backend, bundle.manifest.config);
      const mark = backend.mark?.();
      try {
        const isFp32 = precision === 'fp32';
        const oracle = isFp32 ? fp32 : rounded[precision];
        const note = isFp32 ? undefined : 'PyTorch on the same rounded weights; categorical choices replayed';
        // FP32 is driven by the recorded uniforms (sampling is a real comparison); the rounded-weight
        // oracles force the FP32 choices, so only the continuous outputs are compared there.
        const [out, ms] = await kit.timed(() => model.run(batch, { trace: true, uniforms, ...(isFp32 ? {} : { choices }) }));

        if (isFp32) {
          // Every traced module of the ligand encoder, the GVP protein encoder and both heads.
          let worst = 0;
          let worstName = '';
          let traced = 0;
          for (const [k, v] of Object.entries(out.traces)) {
            const f = finitePair(v, oracle.read(k));
            const e = relRMS(f.actual, f.expected);
            if (f.nonfiniteMismatch || e > worst) {
              if (e > worst) [worst, worstName] = [e, k];
            }
            traced++;
          }
          kit.record({ condition: tag('ligand-conditioned · encoder + head traces'), precision, oracle: 'pytorch', metrics: { traceWorstRelRMS: worst, tracedTensors: traced }, thresholds: { traceWorstRelRMS: TOL.fp32 }, ms, note: `${traced} tensors, worst ${worstName}` });

          // Upstream masks forbidden tokens with −FLT_MAX. Those entries would swamp a relRMS, so the
          // row gates maxAbs + argmax agreement over the raw rows and reports relRMS over the real
          // logits only, plus an exact check that both sides mask the same positions.
          const SENTINEL = 1e30;
          const realLogits = finitePair(
            Float32Array.from(out.sequenceLogits, (v, i) => (Math.abs(wantLogits[i]) >= SENTINEL ? NaN : v)),
            Float32Array.from(wantLogits, (v) => (Math.abs(v) >= SENTINEL ? NaN : v)),
          );
          let sentinelMismatch = 0;
          for (let i = 0; i < wantLogits.length; i++) {
            if ((Math.abs(wantLogits[i]) >= SENTINEL) !== (Math.abs(out.sequenceLogits[i]) >= SENTINEL)) sentinelMismatch++;
          }
          kit.record({
            condition: tag('sequence design · sequence logits'), precision, oracle: 'pytorch',
            actual: out.sequenceLogits, expected: wantLogits, classes: 21,
            metrics: { relRMSUnmasked: relRMS(realLogits.actual, realLogits.expected), sentinelMismatch },
            thresholds: { top1Match: 1, relRMSUnmasked: TOL.fp32, sentinelMismatch: 0 },
          });
          kit.record({ condition: tag('sequence design · sampled sequence (recorded uniforms)'), precision, oracle: 'pytorch', metrics: { seqMismatch: mismatches(out.sequence, wantSeq) }, thresholds: { seqMismatch: 0 } });
        } else {
          let worst = 0;
          let worstName = '';
          for (const k of HEAD_TRACES) {
            const f = finitePair(out.traces[k], oracle.read(k));
            const e = relRMS(f.actual, f.expected);
            if (e > worst) [worst, worstName] = [e, k];
          }
          kit.record({ condition: tag(`ligand-conditioned · sequence + chi heads${variant}`), precision, oracle: 'pytorch', metrics: { traceWorstRelRMS: worst }, thresholds: { traceWorstRelRMS: TOL[precision] }, ms, note: `${note} · worst ${worstName}` });
        }

        // Side-chain packing: the sampled chi angles and the rotamer builder's all-atom coordinates.
        recordFinite({ condition: name('sidechain packing · chi angles'), precision, oracle: 'pytorch', actual: out.chiAngles, expected: oracle.read('output.sampled_chi_degrees'), note });
        const built = makeGeometry(bundle.tensors).build(batch.backbone, out.sequence, out.chiAngles);
        // (Per-component NaN masking makes the atom-wise rmsd metric inapplicable here, so this is a
        // plain relRMS over the atoms both sides place.)
        recordFinite({ condition: name('sidechain packing · rotamer coordinates'), precision, oracle: 'pytorch', actual: built.coords, expected: oracle.read('output.coords'), note });

        // The plugin's entry point: createLaserMpnnEngine(...).design(pdbText, …) from the real PDB,
        // including the parser, featurizer, rotamer builder and per-residue log-likelihoods.
        if (isFp32 && kit.want(name('design()'), precision)) {
          const engine = await createLaserMpnnEngine({ device, weights: bundle, precision, shaderF16 });
          try {
            const [res, apiMs] = await kit.timed(() => engine.design(pdbText, { uniforms, decodingOrder: batch.decodingOrder }));
            const wantSeqText = Array.from(wantSeq, (i) => bundle.manifest.config.alphabet[i]).join('');
            const chiRef = fp32.read('output.chi_log_probs');
            const chiSums = Float32Array.from({ length: fp32.meta.length }, (_, i) => chiRef.slice(i * 4, i * 4 + 4).reduce((a, b) => a + b, 0));
            const apiChi = finitePair(res.chiAngles[0], wantChi);
            recordFinite({
              condition: tag('ligand-conditioned · design() sequence log-likelihoods'), precision, oracle: 'pytorch', ms: apiMs,
              actual: Float32Array.from(res.scores[0].perResidue, (x) => x.sequence), expected: fp32.read('output.sequence_log_probs'),
              extra: {
                seqMismatch: res.sequences[0] === wantSeqText ? 0 : 1,
                chiLogProbRelRMS: relRMS(Float32Array.from(res.scores[0].perResidue, (x) => x.chi), chiSums),
                chiRelRMS: relRMS(apiChi.actual, apiChi.expected),
                chiNonfiniteMismatch: apiChi.nonfiniteMismatch,
              },
              thresholds: { seqMismatch: 0, chiLogProbRelRMS: TOL.fp32, chiRelRMS: TOL.fp32, chiNonfiniteMismatch: 0 },
            });
          } finally {
            engine.destroy();
          }
        }
      } finally {
        if (mark !== undefined) backend.releaseSince?.(mark);
        backend.destroy();
      }
    }
  }
  for (const { device } of devices) device.destroy();
}
