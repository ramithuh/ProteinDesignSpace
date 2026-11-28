// ArtiosPotts parity: the vendored engine (web/static/vendor/artios-potts) against
//   (A) the frozen PyTorch FP32 oracle of artios-webgpu (fixtures/potts/oracle.json + oracle/*.bin), three cases
//       all dumped with the real checkpoint:
//         bundle     3 x 16-residue helices, 48 tokens, K=32, no ligand   -> "standard" (h, edges, scores; no J stored)
//         synthetic  8-residue helix + 4 ligand atoms, 12 tokens          -> "ligand-conditioned" (h, J, edges, scores)
//         real       1HEW pocket, 20 residues + 6 NAG atoms, 26 tokens    -> "ligand-conditioned" (h, J, edges, scores)
//   (B) the vendored CPU-JS engine at the SAME precision for everything the fixture lacks: J of the bundle case,
//       the ligand-free pass that classifier-free guidance blends in, and every sampler-level condition. The
//       CPU-JS engine is itself anchored against PyTorch below (rows with backend 'cpu-js').
//
// Engines are built the way artios-potts.worker.ts builds them: per precision,
//   bundle = shared.loadWeightBundle({ baseUrl, precision, read })
//   gpu    = createArtiosPottsGpu({ device, weights: bundle, config: bundle.config, precision: f32|f16|int8 })
//   params = gpu.computePottsParams(shared.featurize(spec))            (CPU: createArtiosPottsCPU().computeParams)
// once on a shader-f16 device and once on a device without it.
//
// Sampler-level conditions (CFG, fixed positions, multi-sweep) have no table to compare: CFG is a probability-space
// blend inside the pure-JS Gibbs/DLMC sampler, not a combined h/J. They are tested end to end and deterministically:
// the worker's exact sampler call (options from the plugin's own artiosPottsOptionsFromParams, mask from its
// buildFixedTokenMask, seeds 42 and 43 sharing one prepareSampleFromParams) is run once on the WebGPU tables and once
// on reference tables (CPU-JS at the same precision; for FP32 also the PyTorch h/J themselves), and the two sampled
// sequences, their energies and the frozen positions must agree. The sampler code is the same on both sides by
// construction — what is under test is that the WebGPU tables (and WebGPU ligand-free tables) drive it to the same
// design as the reference tables do.
//
// Isomorphic file: served to the page as /parity/adapters/artios-potts.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
// artios-potts.worker.ts :: gpuPrecision()
const GPU_PRECISION = { fp32: 'f32', fp16: 'f16', int8: 'int8' };

// Thresholds (all relRMS), taken from the artios-webgpu tests that validated the port:
//   test/real-oracle-gpu.test.mjs  WebGPU vs PyTorch FP32 oracle, h and J: f32 < 1e-4, f16 < 2e-3, int8 < 2e-2,
//                                  edgeMismatches == 0
//   test/potts-gpu.test.mjs        WebGPU vs CPU reference at the same (dequantised) precision: REL_RMS_TOL = 1e-4,
//                                  edge index mismatches == 0
//   test/potts-cpu.test.mjs        CPU-JS vs oracle: h, J, per-node energy, conditional logits < 1e-4; scalar scores
//                                  |got - want| <= 1e-4*|want| + 1e-6; quantised CPU bundles h/J within 5e-3 (fp16) /
//                                  5e-2 (int8) and pseudo-log-likelihood within 0.05; fixed positions preserved
//                                  exactly; same seed -> same sequence; cfgScale 1.0 reduces exactly to conditional.
const GPU_VS_TORCH = { fp32: 1e-4, fp16: 2e-3, int8: 2e-2 };
const CPU_VS_TORCH = { fp32: 1e-4, fp16: 5e-3, int8: 5e-2 };
const GPU_VS_CPU = 1e-4;
const PLL_ABS_QUANTISED = 0.05;
const scalarBudget = (want) => 1e-4 * Math.abs(want) + 1e-6;

const CASES = [
  { name: 'bundle', mode: 'standard' },
  { name: 'synthetic', mode: 'ligand-conditioned' },
  { name: 'real', mode: 'ligand-conditioned' },
];

// Design scenarios. `params` are plugin node params (run through artiosPottsOptionsFromParams, so everything not
// named is the plugin default: gibbs, 150 sweeps, T 1.0 -> 0.1, omit CM, complexity 0.6, seed 42). `fixed` are
// protein ordinals, the form resolveArtiosPottsConstraints hands to buildFixedTokenMask.
const SCENARIOS = [
  { id: 'standard · design (48 tok, no ligand)', kase: 'bundle', params: {}, torch: false },
  { id: 'ligand-conditioned · design', kase: 'real', params: {}, torch: true },
  { id: 'multi-sweep · 10 sweeps', kase: 'real', params: { numSteps: 10 }, torch: true },
  { id: 'multi-sweep · 500 sweeps', kase: 'real', params: { numSteps: 500 }, torch: true },
  { id: 'multi-sweep · DLMC 150 sweeps', kase: 'real', params: { sampler: 'dlmc' }, torch: true },
  { id: 'fixed-positions · 6 residues frozen', kase: 'real', params: {}, fixed: [0, 3, 4, 9, 14, 19], torch: true },
  { id: 'fixed-positions · ligand cutoff 6 Å', kase: 'real', params: { ligandCutoff: 6 }, torch: true },
  { id: 'cfg · scale 2.0 gibbs', kase: 'real', params: { cfgScale: 2 }, torch: false },
  { id: 'cfg · scale 0.5 gibbs', kase: 'real', params: { cfgScale: 0.5 }, torch: false },
  { id: 'cfg · scale 2.0 DLMC', kase: 'real', params: { cfgScale: 2, sampler: 'dlmc' }, torch: false },
  { id: 'cfg · scale 2.0 + fixed positions', kase: 'real', params: { cfgScale: 2 }, fixed: [0, 3, 4, 9, 14, 19], torch: false },
];
const NUM_SEQUENCES = 2;

export async function plan(env) {
  const root = env.join(env.siblingsRoot, 'artios-webgpu');
  const setup = 'in artios-webgpu: python tools/potts/export_potts.py && python tools/potts/dump_oracle.py';
  // The plugin's own option parser and fixed-mask builder (TypeScript) are bundled so the page calls the real ones.
  await env.bundle(env.join(env.repoRoot, 'web/src/lib/plugins/artios-potts/jobs.ts'), { name: 'artios-potts-jobs' });
  return {
    mounts: { '/artios/': root, '/artios-potts-plugin/': env.scratchDir() },
    requires: [
      { path: env.join(root, 'fixtures/potts/oracle.json'), hint: setup },
      ...['real.J.f32.bin', 'synthetic.J.f32.bin'].map((f) => ({ path: env.join(root, 'fixtures/potts/oracle', f), hint: setup })),
      { path: env.join(root, '.cache/weights/potts/export/manifest.json'), hint: setup },
      ...PRECISIONS.map((p) => ({ path: env.join(root, `.cache/weights/potts/export/${p}/model.safetensors`), hint: setup })),
    ],
    timeoutMs: 20 * 60_000,
  };
}

const mismatches = (a, b) => {
  if (a.length !== b.length) return Math.max(a.length, b.length);
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
  return n;
};

export async function page(kit) {
  const shared = await import('/vendor/artios-potts/shared/index.js');
  const cpuMod = await import('/vendor/artios-potts/cpu/index.js');
  const gpuMod = await import('/vendor/artios-potts/webgpu/index.js');
  const jobs = await import('/artios-potts-plugin/artios-potts-jobs.mjs');
  const { relRMS } = kit.metrics;

  const oracle = await kit.fetchJson('/artios/fixtures/potts/oracle.json');
  const baseUrl = '/artios/.cache/weights/potts/export';
  const read = (url) => kit.fetchBytes(url);

  const TYPED = { f32: Float32Array, i32: Int32Array, u8: Uint8Array };
  async function oracleArray(caseName, name) {
    const entry = oracle.cases[caseName].arrays[name];
    if (!entry) return null;
    if (entry.values) return Float64Array.from(entry.values.flat(Infinity));
    const Ctor = TYPED[entry.dtype];
    if (!Ctor) throw new Error(`${caseName}/${name}: unknown dtype ${entry.dtype}`);
    return kit.fetchArray(`/artios/fixtures/potts/${oracle.bin_dir}/${entry.file}`, Ctor);
  }

  // ---- fixtures: featurized context + PyTorch arrays per case ----
  const cases = {};
  for (const { name, mode } of CASES) {
    const meta = oracle.cases[name];
    const context = shared.featurize(meta.spec);
    const want = {};
    for (const key of ['h', 'J', 'edge_index', 'edge_mask', 'native_sequence', 'probe_sequence', 'native_energy_per_node', 'probe_energy_per_node', 'native_logits', 'probe_logits']) {
      want[key] = await oracleArray(name, key);
    }
    let ligandTokens = 0;
    for (let i = 0; i < context.nToken; i++) if (!context.isProteinToken[i]) ligandTokens++;
    // PyTorch h/J as a sampler-ready parameter set (only when the fixture stores J).
    const torchParams = want.J
      ? { h: Float32Array.from(want.h), J: Float32Array.from(want.J), edgeIndex: Int32Array.from(want.edge_index), edgeMask: Float32Array.from(want.edge_mask), nToken: meta.n_token, k: meta.n_neighbours, numResidueTypes: meta.num_residue_types }
      : null;
    cases[name] = { name, mode, meta, context, want, torchParams, hasLigand: ligandTokens > 0, uncondContext: ligandTokens > 0 ? shared.withoutLigand(context) : null };
    kit.log(`case ${name}: ${meta.n_token} tokens (${ligandTokens} ligand), K=${meta.n_neighbours}, J in fixture: ${Boolean(want.J)}`);
  }

  // ---- the worker's calls, mirrored ----
  // artios-potts.worker.ts :: buildBackend (webgpu branch) -> computeParams
  const gpuParams = async (engine, context) => {
    const out = await engine.computePottsParams(context);
    return { h: out.h, J: out.J, edgeIndex: out.edgeIndex, edgeMask: out.edgeMask, nToken: out.shape.nToken, k: out.shape.nNeighbours, numResidueTypes: out.shape.numResidueTypes };
  };
  // artios-potts.worker.ts :: samplerOptions (not exported, so reproduced field for field)
  const samplerOptions = (options, context, fixedMask, uncond) => {
    const alphabet = jobs.resolveArtiosPottsAlphabet(options.omitAAs);
    const energyBias = alphabet.energyBiasCodes.length > 0 ? Object.fromEntries(alphabet.energyBiasCodes.map((c) => [c, shared.ALPHABET_BIAS])) : null;
    return {
      context,
      fixedMask,
      proposal: options.sampler,
      nSweeps: options.numSteps,
      temperature: options.temperature,
      temperatureInit: options.temperatureInit,
      annealingFraction: 0.8,
      dt: 0.1,
      rejectionStep: options.sampler === 'dlmc',
      excludeCys: alphabet.excludeCys,
      excludeMet: alphabet.excludeMet,
      ...(energyBias ? { energyBias } : {}),
      complexityPenaltyWeight: options.complexityWeight,
      complexityWindowSize: 30,
      complexityEntropyMin: 2.32,
      activeSiteDistanceCutoff: 10.0,
      granularActiveSiteColoring: true,
      ...(uncond ? { uncond, cfgScale: options.cfgScale } : {}),
    };
  };
  // artios-potts.worker.ts :: runJob (design branch) for one backbone, given how to obtain cond / ligand-free tables.
  const design = (scenario, tables) => {
    const kase = cases[scenario.kase];
    const { context } = kase;
    const options = jobs.artiosPottsOptionsFromParams({ numSequences: NUM_SEQUENCES, ...scenario.params });
    const params = tables.cond;
    const uncond = options.cfgScale > 0 && kase.hasLigand ? tables.uncond : null;
    if (options.cfgScale > 0 && kase.hasLigand && !uncond) throw new Error(`${scenario.id}: ligand-free tables missing`);
    const proximity = options.ligandCutoff > 0 && kase.hasLigand ? shared.buildLigandProximityMask(context, options.ligandCutoff) : null;
    const fixedMask = jobs.buildFixedTokenMask(context, new Set(scenario.fixed ?? []), proximity);
    const designable = jobs.countDesignablePositions(context, fixedMask);
    if (designable === 0) throw new Error(`${scenario.id}: no designable residue`);
    const chainOptions = samplerOptions(options, context, fixedMask, uncond);
    const prepared = shared.prepareSampleFromParams(params, chainOptions);
    const sequences = new Int32Array(options.numSequences * context.nToken);
    const scores = [];
    for (let i = 0; i < options.numSequences; i++) {
      const result = shared.sampleFromParams(params, { ...chainOptions, seed: options.seed + i, prepared });
      sequences.set(result.sequence, i * context.nToken);
      const s = shared.scoreSequence(params, result.sequence, { isProteinToken: context.isProteinToken });
      scores.push({ totalEnergy: s.totalEnergy, proteinEnergy: s.proteinEnergy, pseudoLogLikelihood: s.pseudoLogLikelihood });
    }
    return { sequences, scores, fixedMask, designable, options, cfgActive: Boolean(uncond) && options.cfgScale !== 1.0 };
  };

  // ---- row helpers ----
  const tableRow = ({ condition, precision, backend, oracleKind, got, want, tol, ms }) => {
    // h or J, with the graph (edge index + mask) checked exactly on the same row.
    kit.record({
      condition, precision, backend, oracle: oracleKind, ms,
      actual: got.values, expected: want.values,
      metrics: got.edgeIndex ? { edgeIndexMismatches: mismatches(got.edgeIndex, want.edgeIndex), edgeMaskMismatches: mismatches(got.edgeMask, want.edgeMask) } : {},
      thresholds: got.edgeIndex ? { relRMS: tol, edgeIndexMismatches: 0, edgeMaskMismatches: 0 } : { relRMS: tol },
    });
  };

  // Energies / conditional logits / scalar scores of the fixture's native and probe sequences, from `params`.
  const scoreRows = ({ kase, params, precision, backend, tol, suffix }) => {
    for (const label of ['native', 'probe']) {
      const condition = `${kase.mode} · score ${label} · ${kase.name}${suffix}`;
      if (!kit.want(condition, precision)) continue;
      const sequence = Int32Array.from(kase.want[`${label}_sequence`]);
      const s = shared.scoreSequence(params, sequence, { isProteinToken: kase.context.isProteinToken });
      const want = kase.meta.scores[label];
      const scalars = [['total_energy', s.totalEnergy], ['protein_energy', s.proteinEnergy], ['pseudo_log_likelihood', s.pseudoLogLikelihood]];
      const metrics = {
        energyRelRMS: relRMS(s.perNodeEnergy, kase.want[`${label}_energy_per_node`]),
        // worst |got - want| / (1e-4*|want| + 1e-6) over total energy, protein energy and PLL: <= 1 is the sibling bound
        scalarBudgetRatio: Math.max(...scalars.map(([k, got]) => Math.abs(got - want[k]) / scalarBudget(want[k]))),
        pllAbs: Math.abs(s.pseudoLogLikelihood - want.pseudo_log_likelihood),
      };
      // FP32: the sibling's CPU-vs-oracle bounds, applied unchanged. Quantised bundles: the sibling only bounds the
      // PLL (0.05); per-node energies and logits are linear in h/J, so they are held to that precision's h/J budget.
      const thresholds = precision === 'fp32'
        ? { relRMS: tol, energyRelRMS: tol, scalarBudgetRatio: 1 }
        : { relRMS: tol, energyRelRMS: tol, pllAbs: PLL_ABS_QUANTISED };
      kit.record({ condition, precision, backend, oracle: 'pytorch', actual: s.logits, expected: kase.want[`${label}_logits`], metrics, thresholds });
    }
  };

  // One sampler scenario: the worker's design call on `tables` vs on `refTables`.
  const samplerRow = ({ scenario, precision, backend, oracleKind, tables, refTables, condition }) => {
    if (!kit.want(condition, precision)) return;
    const t0 = performance.now();
    let got;
    let ref;
    try {
      got = design(scenario, tables);
      ref = design(scenario, refTables);
    } catch (e) {
      kit.fail({ condition, precision, backend, oracle: oracleKind, reason: String(e?.stack ?? e) });
      return;
    }
    const { context } = cases[scenario.kase];
    const n = context.nToken;
    // Positions the run must not touch: every token outside the design set (fixed residues, ligand tokens).
    let frozen = 0;
    let frozenViolations = 0;
    let changedFromNative = 0;
    for (let i = 0; i < got.options.numSequences; i++) {
      for (let t = 0; t < n; t++) {
        const mutable = context.tokenMask[t] && context.isProteinToken[t] && !got.fixedMask[t];
        const now = got.sequences[i * n + t];
        if (!mutable) {
          frozen++;
          if (now !== context.restypeIndex[t]) frozenViolations++;
        } else if (now !== context.restypeIndex[t]) changedFromNative++;
      }
    }
    let scoreBudgetRatio = 0;
    for (let i = 0; i < got.scores.length; i++) {
      for (const k of ['totalEnergy', 'proteinEnergy', 'pseudoLogLikelihood']) {
        scoreBudgetRatio = Math.max(scoreBudgetRatio, Math.abs(got.scores[i][k] - ref.scores[i][k]) / scalarBudget(ref.scores[i][k]));
      }
    }
    const metrics = {
      sequenceMismatches: mismatches(got.sequences, ref.sequences),
      frozenViolations,
      scoreBudgetRatio,
      // informational (not gated): how much there was to get wrong
      designable: got.designable,
      frozenTokens: frozen / got.options.numSequences,
      changedFromNative,
      cfgBlendActive: got.cfgActive ? 1 : 0,
    };
    // A design run that leaves the native sequence untouched would make the sequence comparison vacuous.
    if (changedFromNative === 0) {
      kit.fail({ condition, precision, backend, oracle: oracleKind, reason: 'sampler changed no designable position: comparison would be vacuous' });
      return;
    }
    kit.record({
      condition, precision, backend, oracle: oracleKind, ms: performance.now() - t0,
      actual: got.sequences, expected: ref.sequences, metrics,
      // identical sequences (same seed, deterministic sampler), frozen positions bit-exact, and the scores of the
      // sampled designs within the sibling's scalar-score bound |got - want| <= 1e-4*|want| + 1e-6.
      thresholds: { maxAbs: 0, sequenceMismatches: 0, frozenViolations: 0, scoreBudgetRatio: 1 },
    });
    return got;
  };

  // ---- devices ----
  const devices = [];
  if (kit.hasF16()) devices.push({ label: 'shader-f16 on', device: await kit.requestDevice({ f16: true }) });
  else kit.skip({ condition: 'all WebGPU cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  devices.push({ label: 'shader-f16 off', device: await kit.requestDevice({ f16: false }) });

  for (const precision of PRECISIONS) {
    // ---- CPU-JS reference at this precision (the plugin's CPU fallback engine) ----
    const cpuEngine = await cpuMod.createArtiosPottsCPU({ baseUrl, precision, read });
    const cpu = {};
    for (const kase of Object.values(cases)) {
      const [cond, ms] = await kit.timed(() => cpuEngine.computeParams(kase.context));
      const uncond = kase.uncondContext ? cpuEngine.computeParams(kase.uncondContext) : null;
      cpu[kase.name] = { cond, uncond, ms };
    }

    // ---- anchor: CPU-JS vs PyTorch ----
    for (const kase of Object.values(cases)) {
      const c = cpu[kase.name].cond;
      const tol = CPU_VS_TORCH[precision];
      const graph = { edgeIndex: c.edgeIndex, edgeMask: c.edgeMask };
      const wantGraph = { edgeIndex: kase.want.edge_index, edgeMask: kase.want.edge_mask };
      let condition = `${kase.mode} · h · ${kase.name} · CPU-JS anchor`;
      if (kit.want(condition, precision)) tableRow({ condition, precision, backend: 'cpu-js', oracleKind: 'pytorch', got: { values: c.h, ...graph }, want: { values: kase.want.h, ...wantGraph }, tol, ms: cpu[kase.name].ms });
      condition = `${kase.mode} · J · ${kase.name} · CPU-JS anchor`;
      if (kase.want.J && kit.want(condition, precision)) tableRow({ condition, precision, backend: 'cpu-js', oracleKind: 'pytorch', got: { values: c.J }, want: { values: kase.want.J }, tol });
      scoreRows({ kase, params: c, precision, backend: 'cpu-js', tol, suffix: ' · CPU-JS anchor' });
    }

    // ---- WebGPU ----
    for (const { label, device } of devices) {
      let engine = null;
      try {
        const bundle = await shared.loadWeightBundle({ baseUrl, precision, read });
        engine = await gpuMod.createArtiosPottsGpu({ device, weights: bundle, config: bundle.config, precision: GPU_PRECISION[precision] });
        const gpu = {};
        for (const kase of Object.values(cases)) {
          const [cond, ms] = await kit.timed(() => gpuParams(engine, kase.context));
          const uncond = kase.uncondContext ? await gpuParams(engine, kase.uncondContext) : null;
          gpu[kase.name] = { cond, uncond, ms };
        }

        for (const kase of Object.values(cases)) {
          const g = gpu[kase.name].cond;
          const c = cpu[kase.name].cond;
          const graph = { edgeIndex: g.edgeIndex, edgeMask: g.edgeMask };
          const tol = GPU_VS_TORCH[precision];
          const at = `${kase.name} · ${label}`;

          // vs PyTorch: h (+ graph), J where the fixture stores it, and the derived scores
          let condition = `${kase.mode} · h · ${at}`;
          if (kit.want(condition, precision)) tableRow({ condition, precision, backend: 'webgpu', oracleKind: 'pytorch', got: { values: g.h, ...graph }, want: { values: kase.want.h, edgeIndex: kase.want.edge_index, edgeMask: kase.want.edge_mask }, tol, ms: gpu[kase.name].ms });
          condition = `${kase.mode} · J · ${at}`;
          if (kase.want.J && kit.want(condition, precision)) tableRow({ condition, precision, backend: 'webgpu', oracleKind: 'pytorch', got: { values: g.J }, want: { values: kase.want.J }, tol });
          scoreRows({ kase, params: g, precision, backend: 'webgpu', tol, suffix: ` · ${label}` });

          // vs CPU-JS at the same precision: isolates the kernels from the quantisation error
          condition = `${kase.mode} · h vs CPU-JS · ${at}`;
          if (kit.want(condition, precision)) tableRow({ condition, precision, backend: 'webgpu', oracleKind: 'cpu-js', got: { values: g.h, ...graph }, want: { values: c.h, edgeIndex: c.edgeIndex, edgeMask: c.edgeMask }, tol: GPU_VS_CPU });
          condition = `${kase.mode} · J vs CPU-JS · ${at}`;
          if (kit.want(condition, precision)) tableRow({ condition, precision, backend: 'webgpu', oracleKind: 'cpu-js', got: { values: g.J }, want: { values: c.J }, tol: GPU_VS_CPU });

          // CFG's ligand-free pass (shared.withoutLigand(context)): PyTorch fixture has none, so vs CPU-JS
          if (kase.uncondContext) {
            const gu = gpu[kase.name].uncond;
            const cu = cpu[kase.name].uncond;
            condition = `cfg · ligand-free pass h vs CPU-JS · ${at}`;
            if (kit.want(condition, precision)) tableRow({ condition, precision, backend: 'webgpu', oracleKind: 'cpu-js', got: { values: gu.h, edgeIndex: gu.edgeIndex, edgeMask: gu.edgeMask }, want: { values: cu.h, edgeIndex: cu.edgeIndex, edgeMask: cu.edgeMask }, tol: GPU_VS_CPU });
            condition = `cfg · ligand-free pass J vs CPU-JS · ${at}`;
            if (kit.want(condition, precision)) tableRow({ condition, precision, backend: 'webgpu', oracleKind: 'cpu-js', got: { values: gu.J }, want: { values: cu.J }, tol: GPU_VS_CPU });
            // The guidance signal itself must be non-trivial, or every CFG row below would be vacuous.
            condition = `cfg · ligand-free pass differs from conditional · ${at}`;
            if (kit.want(condition, precision) && relRMS(gu.h, g.h) < 1e-3) kit.fail({ condition, precision, backend: 'webgpu', oracle: 'cpu-js', reason: `ligand-free h is within ${relRMS(gu.h, g.h).toExponential(2)} of the conditional h: CFG would be a no-op` });
          }
        }

        // sampler-level conditions
        const designs = {};
        for (const scenario of SCENARIOS) {
          const tables = gpu[scenario.kase];
          designs[scenario.id] = samplerRow({ scenario, precision, backend: 'webgpu', oracleKind: 'cpu-js', tables, refTables: cpu[scenario.kase], condition: `${scenario.id} · vs CPU-JS tables · ${label}` });
          // FP32 only: the same run on the PyTorch h/J themselves (quantised tables legitimately sample differently).
          if (precision === 'fp32' && scenario.torch && cases[scenario.kase].torchParams) {
            samplerRow({ scenario, precision, backend: 'webgpu', oracleKind: 'pytorch', tables, refTables: { cond: cases[scenario.kase].torchParams, uncond: null }, condition: `${scenario.id} · vs PyTorch tables · ${label}` });
          }
        }

        // The sampler conditions must actually bite, otherwise the rows above compare the same run five times:
        // guidance must move the design, sweep count must move the design, and cfgScale 1.0 must reduce exactly to
        // the conditional run (sibling potts-cpu.test.mjs asserts all three for the CPU engine).
        const seqOf = (id) => designs[id]?.sequences;
        const base = seqOf('ligand-conditioned · design');
        const effect = (condition, a, b, wantDifferent) => {
          if (!kit.want(condition, precision) || !a || !b) return;
          const differing = mismatches(a, b);
          // gate: "differs" rows need >= 1 differing position (sameAsBaseline <= 0); the identity row needs 0.
          kit.record({
            condition, precision, backend: 'webgpu', oracle: 'invariant',
            metrics: wantDifferent ? { positionsDiffering: differing, sameAsBaseline: differing === 0 ? 1 : 0 } : { positionsDiffering: differing },
            thresholds: wantDifferent ? { sameAsBaseline: 0 } : { positionsDiffering: 0 },
          });
        };
        effect(`cfg · scale 2.0 changes the design · ${label}`, seqOf('cfg · scale 2.0 gibbs'), base, true);
        effect(`multi-sweep · 10 vs 500 sweeps change the design · ${label}`, seqOf('multi-sweep · 10 sweeps'), seqOf('multi-sweep · 500 sweeps'), true);
        {
          const condition = `cfg · scale 1.0 ≡ conditional · ${label}`;
          if (kit.want(condition, precision) && base) {
            const one = design({ kase: 'real', params: { cfgScale: 1 }, id: condition }, gpu.real);
            effect(condition, one.sequences, base, false);
          }
        }
      } catch (e) {
        kit.fail({ condition: `engine · ${label}`, precision, backend: 'webgpu', reason: String(e?.stack ?? e) });
      } finally {
        engine?.destroy();
      }
    }
  }
  for (const { device } of devices) device.destroy();
}
