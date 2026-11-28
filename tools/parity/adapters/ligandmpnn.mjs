// LigandMPNN parity: the vendored WebGPU engine (web/static/vendor/ligandmpnn) against
//   (A) the frozen PyTorch oracles of ligandmpnn-webgpu:
//         oracle_ligandmpnn      1BC8 holo crop (DNA + zinc context), FP32 checkpoint 010: teacher-forced
//                                score + seeded autoregressive replays (sample / tied / side-chain
//                                context / no atom context), every case with fixed positions C8,C9
//         oracle_precisions      PyTorch re-run on the identically rounded FP16 / INT8 weights (010 + 020)
//         oracle_small_molecule  3HS4 small-molecule + zinc holo crop
//   (B) the vendored CPU-JS engine for what the fixtures lack (020 FP32 score, INT8 sampling, the
//       plugin-shaped design() call); every CPU-JS reference is itself anchored against PyTorch below.
// Engines are built the way ligandmpnn.worker.ts builds them: createLigandMpnnEngine({ baseUrl, variant,
// precision, device, useF16: device has shader-f16 }), once on a shader-f16 device and once without.
//
// Isomorphic file: served to the page as /parity/adapters/ligandmpnn.mjs — no Node imports.

const VARIANTS = { '010': 'ligandmpnn_v_32_010_25', '020': 'ligandmpnn_v_32_020_25' };
const PRECISIONS = ['fp32', 'fp16', 'int8'];
// ligandmpnn-webgpu/test/gpu-harness.js + cpu_parity.test.mjs assert relRMS < 1e-4 for every traced
// tensor, logits, log_probs, sampling_probs and scores, at every precision (rounded-weight oracles),
// and exact sequence replay.
const TOL = 1e-4;
const REPLAYS = [
  { which: 'sample', label: 'ligand-conditioned · sample', opts: {} },
  { which: 'tied', label: 'ligand-conditioned · tied positions', opts: { tiedPositions: [[2, 3], [4, 5]] } },
  { which: 'sidechain', label: 'ligand-conditioned · side-chain context', opts: { useSideChainContext: true } },
  { which: 'no_context', label: 'protein-only (useAtomContext=false) · sample', opts: { useAtomContext: false } },
];

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'ligandmpnn-webgpu');
  const oracle = 'in ligandmpnn-webgpu: .venv/bin/python tools/dump_oracle.py && .venv/bin/python tools/dump_precision_oracle.py && .venv/bin/python tools/dump_small_molecule_oracle.py';
  const weights = 'in ligandmpnn-webgpu: .venv/bin/python tools/download_weights.py && .venv/bin/python tools/export_ligandmpnn.py';
  return {
    mounts: { '/ligandmpnn/': root },
    requires: [
      ...['oracle_ligandmpnn', 'oracle_precisions', 'oracle_small_molecule'].flatMap((f) => ['json', 'bin'].map((ext) => ({ path: env.join(root, `fixtures/${f}.${ext}`), hint: oracle }))),
      ...['holo_1BC8.pdb', 'holo_3HS4.pdb'].map((f) => ({ path: env.join(root, 'fixtures', f), hint: oracle })),
      ...Object.values(VARIANTS).flatMap((v) => PRECISIONS.map((p) => ({ path: env.join(root, 'weights', v, p, 'manifest.json'), hint: weights }))),
    ],
    timeoutMs: 20 * 60_000,
  };
}

async function loadOracle(kit, stem) {
  const meta = await kit.fetchJson(`/ligandmpnn/fixtures/${stem}.json`);
  const bin = await kit.fetchBuffer(`/ligandmpnn/fixtures/${stem}.bin`);
  const read = (name) => {
    const r = meta.tensors[name];
    if (!r) throw new Error(`${stem}: missing oracle tensor ${name}`);
    const b = bin.slice(r.byteOffset, r.byteOffset + r.byteLength);
    return r.dtype === 'I32' ? new Int32Array(b) : new Float32Array(b);
  };
  return { meta, read, has: (name) => Boolean(meta.tensors[name]) };
}

const mismatches = (a, b) => {
  if (a.length !== b.length) return Math.max(a.length, b.length);
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
  return n;
};

export async function page(kit) {
  const gpuMod = await import('/vendor/ligandmpnn/webgpu/index.js?v=4');
  const cpuMod = await import('/vendor/ligandmpnn/cpu/index.js?v=2');
  const shared = await import('/vendor/ligandmpnn/shared/ligandmpnn/index.js');
  const { relRMS } = kit.metrics;

  const main = await loadOracle(kit, 'oracle_ligandmpnn');
  const prec = await loadOracle(kit, 'oracle_precisions');
  const small = await loadOracle(kit, 'oracle_small_molecule');
  const holoText = await kit.fetchText(`/ligandmpnn/fixtures/${main.meta.structure}`);
  const smallText = await kit.fetchText(`/ligandmpnn/fixtures/${small.meta.structure}`);

  const parsed = shared.parseStructure(holoText);
  const input = shared.featurize(parsed, main.meta.options);
  const randn = main.read('input.randn');
  const L = input.L;
  const smallInput = shared.featurize(shared.parseStructure(smallText), small.meta.options);
  // Fixed residues (C8,C9 / A29,A30) are the two leading positions of both crops: chain_mask == 0 there.
  const fixedRows = (inp) => Array.from(inp.chain_mask, (m, i) => (m ? -1 : i)).filter((i) => i >= 0);
  const fixedMismatch = (inp, S) => fixedRows(inp).filter((i) => S[i] !== inp.S[i]).length;
  if (fixedRows(input).length !== 2 || fixedRows(smallInput).length !== 2) throw new Error('fixture no longer pins exactly two fixed positions');

  // The plugin's design() call shape (ligandmpnn.worker.ts): "chain:number" tokens, one sequence per call.
  const designOpts = { numSequences: 1, temperature: 0.1, seed: 42, useAtomContext: true, fixedPositions: ['C:8', 'C:9'], omitAAs: 'C' };
  const nativeFixed = Array.from(fixedRows(input), (i) => shared.ALPHABET[input.S[i]]).join('');

  /** Worst relRMS over the traced intermediates that the oracle also recorded. */
  const traceWorst = (trace, lookup) => {
    let worst = 0;
    let n = 0;
    for (const [key, value] of Object.entries(trace ?? {})) {
      const ref = lookup(key);
      if (!ref) continue;
      worst = Math.max(worst, relRMS(value, ref));
      n++;
    }
    return n ? { traceWorstRelRMS: worst } : {};
  };
  const traceTol = (m) => ('traceWorstRelRMS' in m ? { traceWorstRelRMS: TOL } : {});

  /** Teacher-forced score → logits row (argmax agreement over the 21-way logits). */
  async function scoreRow(model, { condition, precision, backend, oracle, inp, rnd, wantLogits, wantLogProbs, lookup, note }) {
    const [out, ms] = await kit.timed(() => model.score(inp, { randn: rnd, trace: Boolean(lookup) }));
    model.o.clear();
    const extra = { logProbsRelRMS: relRMS(out.log_probs, wantLogProbs), ...(lookup ? traceWorst(out.trace, lookup) : {}) };
    kit.record({ condition, precision, backend, oracle, actual: out.logits, expected: wantLogits, classes: 21, metrics: extra, thresholds: { relRMS: TOL, top1Match: 1, logProbsRelRMS: TOL, ...traceTol(extra) }, ms, note });
    return out;
  }

  /** Seeded autoregressive replay → log_probs row + exact sequence + sampling probabilities + scores. */
  async function sampleRow(model, { condition, precision, backend, oracle, inp, rnd, uniforms, want, lookup, note }) {
    const [out, ms] = await kit.timed(() => model.sample(inp, { randn: rnd, uniforms, temperature: 0.3, trace: Boolean(lookup) }));
    model.o.clear();
    const extra = { seqMismatch: mismatches(out.S, want.S), fixedMismatch: fixedMismatch(inp, out.S) };
    const thresholds = { relRMS: TOL, seqMismatch: 0, fixedMismatch: 0 };
    // PyTorch fixtures store the two scores as 1-element tensors; the CPU-JS reference returns plain numbers.
    const asVec = (v) => (typeof v === 'number' ? [v] : v);
    if (want.sampling_probs) Object.assign(extra, { samplingProbsRelRMS: relRMS(out.sampling_probs, want.sampling_probs) }), (thresholds.samplingProbsRelRMS = TOL);
    if (want.global_score != null) Object.assign(extra, { globalScoreRel: relRMS([out.global_score], asVec(want.global_score)) }), (thresholds.globalScoreRel = TOL);
    if (want.ligand_score != null) Object.assign(extra, { ligandScoreRel: relRMS([out.ligand_score], asVec(want.ligand_score)) }), (thresholds.ligandScoreRel = TOL);
    if (lookup) Object.assign(extra, traceWorst(out.trace, lookup)), Object.assign(thresholds, traceTol(extra));
    if (want.log_probs) kit.record({ condition, precision, backend, oracle, actual: out.log_probs, expected: want.log_probs, metrics: extra, thresholds, ms, note });
    else kit.record({ condition, precision, backend, oracle, metrics: extra, thresholds: { seqMismatch: 0, fixedMismatch: 0 }, ms, note });
    return out;
  }

  const replayWant = (which) => ({
    S: main.read(`${which}.output.S`),
    log_probs: main.read(`${which}.output.log_probs`),
    sampling_probs: main.read(`${which}.output.sampling_probs`),
    global_score: main.read(`${which}.global_score`),
    ligand_score: main.read(`${which}.ligand_score`),
  });
  // The sibling harness skips the `encoded.*` trace keys for replays (no oracle counterpart).
  const replayLookup = (which) => (key) => (key.startsWith('encoded.') ? null : main.read(`${which}.${key}`));
  const smallWant = () => ({ S: small.read('sample.S'), log_probs: small.read('sample.log_probs'), sampling_probs: small.read('sample.sampling_probs'), global_score: small.read('global_score'), ligand_score: small.read('ligand_score') });

  /** Every PyTorch-anchored case of one (checkpoint, precision); shared by the CPU-JS and WebGPU runs. */
  async function pytorchCases(model, { vk, precision, backend, tag }) {
    const name = (s) => tag(`${s} · ckpt ${vk}`);
    if (precision === 'fp32' && vk === '010') {
      if (kit.want(name('ligand-conditioned · score'), precision)) {
        await scoreRow(model, { condition: name('ligand-conditioned · score'), precision, backend, oracle: 'pytorch', inp: input, rnd: randn, wantLogits: main.read('score.output.logits'), wantLogProbs: main.read('score.output.log_probs'), lookup: (k) => main.read(`score.${k}`) });
      }
      for (const { which, label, opts } of REPLAYS) {
        if (!kit.want(name(label), precision)) continue;
        await sampleRow(model, { condition: name(label), precision, backend, oracle: 'pytorch', inp: shared.featurize(parsed, { ...main.meta.options, ...opts }), rnd: randn, uniforms: main.read(`${which}.uniforms`), want: replayWant(which), lookup: replayLookup(which) });
      }
      if (kit.want(name('small-molecule · score'), precision)) {
        await scoreRow(model, { condition: name('small-molecule · score'), precision, backend, oracle: 'pytorch', inp: smallInput, rnd: small.read('input.randn'), wantLogits: small.read('score.logits'), wantLogProbs: small.read('score.log_probs') });
      }
      if (kit.want(name('small-molecule · sample'), precision)) {
        await sampleRow(model, { condition: name('small-molecule · sample'), precision, backend, oracle: 'pytorch', inp: smallInput, rnd: small.read('input.randn'), uniforms: small.read('uniforms'), want: smallWant() });
      }
    } else if (precision !== 'fp32') {
      const p = `${vk}.${precision}`;
      if (kit.want(name('ligand-conditioned · score'), precision)) {
        await scoreRow(model, { condition: name('ligand-conditioned · score'), precision, backend, oracle: 'pytorch', inp: input, rnd: randn, wantLogits: prec.read(`${p}.logits`), wantLogProbs: prec.read(`${p}.log_probs`), lookup: (k) => (prec.has(`${p}.${k}`) ? prec.read(`${p}.${k}`) : null), note: 'PyTorch on the same rounded weights' });
      }
      // gpu-harness.js: the FP16 bundle must replay the FP32 PyTorch sequence exactly.
      if (precision === 'fp16' && vk === '010' && kit.want(name('ligand-conditioned · sample replay'), precision)) {
        await sampleRow(model, { condition: name('ligand-conditioned · sample replay'), precision, backend, oracle: 'pytorch', inp: input, rnd: randn, uniforms: main.read('sample.uniforms'), want: { S: main.read('sample.output.S') }, note: 'sequence vs FP32 PyTorch replay' });
      }
    }
  }

  // --- CPU-JS: anchored against PyTorch, then used as the reference for the uncovered cases ---------
  const cpuRefs = {};
  for (const [vk, variant] of Object.entries(VARIANTS)) {
    for (const precision of PRECISIONS) {
      if (!kit.want(`ckpt ${vk}`, precision) && !kit.want('cpu-js', precision)) continue;
      const weights = await shared.fetchWeights(`/ligandmpnn/weights/${variant}/${precision}`, { cache: false });
      const engine = await cpuMod.createLigandMpnnCpuEngine({ weights });
      const ref = (cpuRefs[`${vk}.${precision}`] = {});
      try {
        await pytorchCases(engine.model, { vk, precision, backend: 'cpu-js', tag: (s) => `${s} · cpu-js` });
        if (precision === 'fp32' && vk === '020') {
          ref.score = await engine.model.score(input, { randn });
          engine.model.o.clear();
        }
        if (precision === 'int8' && vk === '010') {
          ref.sample = await engine.model.sample(input, { randn, uniforms: main.read('sample.uniforms'), temperature: 0.3 });
          engine.model.o.clear();
        }
        if (vk === '020') ref.design = await engine.design(holoText, designOpts);
      } finally {
        engine.destroy();
      }
    }
  }

  // --- WebGPU ---------------------------------------------------------------------------------------
  const devices = [];
  if (kit.hasF16()) devices.push({ label: 'shader-f16 on', device: await kit.requestDevice({ f16: true }) });
  else kit.skip({ condition: 'all cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  devices.push({ label: 'shader-f16 off', device: await kit.requestDevice({ f16: false }) });

  for (const { label, device } of devices) {
    const tag = (s) => `${s} · ${label}`;
    for (const [vk, variant] of Object.entries(VARIANTS)) {
      for (const precision of PRECISIONS) {
        if (!kit.want(tag(`ckpt ${vk}`), precision)) continue;
        const engine = await gpuMod.createLigandMpnnEngine({ baseUrl: '/ligandmpnn/weights', variant, precision, device, useF16: device.features.has('shader-f16'), cache: false });
        const ref = cpuRefs[`${vk}.${precision}`] ?? {};
        const name = (s) => tag(`${s} · ckpt ${vk}`);
        try {
          await pytorchCases(engine.model, { vk, precision, backend: 'webgpu', tag });
          if (ref.score && kit.want(name('ligand-conditioned · score'), precision)) {
            await scoreRow(engine.model, { condition: name('ligand-conditioned · score'), precision, backend: 'webgpu', oracle: 'cpu-js', inp: input, rnd: randn, wantLogits: ref.score.logits, wantLogProbs: ref.score.log_probs });
          }
          if (ref.sample && kit.want(name('ligand-conditioned · sample'), precision)) {
            await sampleRow(engine.model, { condition: name('ligand-conditioned · sample'), precision, backend: 'webgpu', oracle: 'cpu-js', inp: input, rnd: randn, uniforms: main.read('sample.uniforms'), want: ref.sample });
          }
          // The plugin's own entry point (default checkpoint 020): seeded design() with fixed positions.
          if (ref.design && kit.want(name('fixed-positions · design()'), precision)) {
            const [out, ms] = await kit.timed(() => engine.design(holoText, designOpts));
            const seq = out.sequences[0];
            kit.record({
              condition: name('fixed-positions · design()'), precision, oracle: 'cpu-js', actual: out.logProbs[0], expected: ref.design.logProbs[0], ms,
              metrics: {
                seqMismatch: mismatches(seq, ref.design.sequences[0]),
                samplingProbsRelRMS: relRMS(out.samplingProbs[0], ref.design.samplingProbs[0]),
                globalScoreRel: relRMS([out.scores[0].global], [ref.design.scores[0].global]),
                fixedMismatch: mismatches(seq.slice(0, 2), nativeFixed) + (seq.length === L ? 0 : 1),
                omittedAAs: (seq.match(/C/g) ?? []).length,
              },
              thresholds: { relRMS: TOL, seqMismatch: 0, samplingProbsRelRMS: TOL, globalScoreRel: TOL, fixedMismatch: 0, omittedAAs: 0 },
            });
          }
        } finally {
          engine.destroy();
        }
      }
    }
  }
  for (const { device } of devices) device.destroy();
}
