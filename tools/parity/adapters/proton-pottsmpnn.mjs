// Proton-PottsMPNN parity: the vendored engine (web/static/vendor/proton-pottsmpnn) against
//   (A) the frozen PyTorch FP32 oracle of proton-pottsmpnn-webgpu (fixtures/oracle.json), two cases cut from
//       fixtures/pdl1_seed_binder.pdb:
//         crop24   residues [104, 128) with one protonation override, L=24 K=24   full h, J, candidate energies
//         complex  the whole two-chain file, L=229 K=48                            h, 4096 spot-checked J entries
//       each with E_global, the pH-selective gap E_P - E_D per centre, and temperature-0 block-descent
//       trajectories (lambda / blockSize / z-scale mode) with their final tokens and energies;
//   (B) the vendored CPU-JS engine at the SAME precision for what the fixture lacks: full J of the complex,
//       energies of the FP16 / INT8 bundles, and the plugin-shaped design runs (centre shell, kNN / energy sweep
//       order, fixed positions, seeded Boltzmann sampling). The CPU-JS engine is anchored against PyTorch below.
//
// Engines are built the way proton-pottsmpnn.worker.ts builds them:
//   gpu = createProtonPottsWebGPU({ baseUrl, precision, device, read })    cpu = createProtonPottsCPU({ baseUrl, precision, read })
//   out = await handle.run(handle.structureFromPDB(pdbText, { overrides }))
//   centres = handle.resolveCentres(out.structure, specs); handle.selectiveGap / candidateEnergies / optimize(out, {...})
// once on a shader-f16 device and once on a device without it. The MPNN encoder + Potts head are the WGSL part;
// energies, the selective gap and the lambda block descent are host JS over the tables the GPU produced, so those
// rows test that the WebGPU tables drive the same energies / the same optimised sequence as the reference tables.
// The teacher-forced decoder is not called by the plugin and is not exercised here.
//
// Isomorphic file: served to the page as /parity/adapters/proton-pottsmpnn.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];

// Thresholds, from the proton-pottsmpnn-webgpu tests that validated the port:
//   test/gpu.test.mjs  h, J relRMS < 1e-4 vs CPU and vs the oracle (FP32); E_global rel < 1e-4 vs CPU and oracle;
//                      gap sum rel < 1e-4 vs CPU, < 1e-3 vs oracle; descent tokens == oracle tokensOut, H rel < 1e-4;
//                      per precision: J vs same-precision CPU < 1e-4, J vs FP32 oracle fp16 < 1e-3, int8 < 5e-2
//   test/cpu.test.mjs  TOL = 1e-4 for h, J, E_global, candidate energies, gap sum, z-scales; per-centre gap and
//                      descent selective energy within 1e-3 absolute; edgeIdx exact; quantised CPU bundles
//                      J vs FP32 oracle fp16 < 1e-3, int8 < 5e-2
const TOL = 1e-4;
const VS_TORCH = { fp32: 1e-4, fp16: 1e-3, int8: 5e-2 };
const GAP_SUM_VS_TORCH = 1e-3;
const ABS_SELECTIVE = 1e-3;

// How each oracle case crops the source PDB (proton-pottsmpnn-webgpu/test/fixture.mjs :: CASE_SLICES).
const CASE_SLICES = { crop24: [104, 128], complex: null };

// Plugin-shaped design runs on the whole complex. `params` are node params run through the plugin's
// protonPottsOptionsFromParams (defaults: lambda 0.5, blockSize 2, block z-scales, centre shell 8/centre capped at
// 12, 10 rounds, position sweep, Temp 0, seed 42); protonationCentres is filled in from the oracle's centres.
const SCENARIOS = [
  { id: 'defaults (λ 0.5, B=2, centre shell)', params: {} },
  { id: 'λ 1.0, B=1 (pure selectivity)', params: { lambda: 1, blockSize: 1 } },
  { id: 'λ 0 all positions, cap 24, fixed A1-20', params: { lambda: 0, designScope: 'all-positions', maxDesignable: 24, fixedPositions: 'A1-20' } },
  { id: 'kNN sweep, single-mutation z-scales', params: { sweepOrder: 'knn', zscaleMode: 'single-mutation' } },
  { id: 'energy sweep, B=3, 3 rounds', params: { sweepOrder: 'energy', blockSize: 3, maxRounds: 3 } },
  { id: 'omit CM, explicit titratable states', params: { omitAAs: 'CM', titratableTokens: 'explicit-states' } },
  { id: 'Temp 0.3, 2 seeded samples', params: { temperature: 0.3, numSequences: 2 } },
];

export async function plan(env) {
  const root = env.join(env.siblingsRoot, 'proton-pottsmpnn-webgpu');
  const setup = 'in proton-pottsmpnn-webgpu: python tools/export_weights.py && python tools/dump_oracle.py';
  // The plugin's own option parser / centre / designable-set helpers (TypeScript), bundled for the page.
  await env.bundle(env.join(env.repoRoot, 'web/src/lib/plugins/proton-pottsmpnn/jobs.ts'), { name: 'proton-pottsmpnn-jobs' });
  return {
    mounts: { '/proton/': root, '/proton-pottsmpnn-plugin/': env.scratchDir() },
    requires: [
      { path: env.join(root, 'fixtures/oracle.json'), hint: setup },
      { path: env.join(root, 'fixtures/pdl1_seed_binder.pdb'), hint: setup },
      { path: env.join(root, '.cache/weights/manifest.json'), hint: setup },
      ...PRECISIONS.map((p) => ({ path: env.join(root, `.cache/weights/potts_v6-${p}.safetensors`), hint: setup })),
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
const rel = (got, want) => Math.abs(got - want) / Math.abs(want);

export async function page(kit) {
  const shared = await import('/vendor/proton-pottsmpnn/shared/index.js');
  const cpuMod = await import('/vendor/proton-pottsmpnn/cpu/index.js');
  const gpuMod = await import('/vendor/proton-pottsmpnn/webgpu/index.js');
  const jobs = await import('/proton-pottsmpnn-plugin/proton-pottsmpnn-jobs.mjs');

  const oracle = await kit.fetchJson('/proton/fixtures/oracle.json');
  if (!oracle.source.pdbLocal) throw new Error('oracle.source.pdbLocal missing: the fixture does not name its repo-local PDB');
  const pdbText = await kit.fetchText(`/proton/fixtures/${oracle.source.pdbLocal}`);
  const baseUrl = '/proton/.cache/weights';
  const read = (url) => kit.fetchBytes(url);

  // The plugin's own PDB reader; the worker insists it agrees with the vendored parser position for position.
  const pluginResidues = jobs.buildProtonPottsInput(pdbText).residues;

  const kases = oracle.cases.map((kase) => {
    if (!(kase.name in CASE_SLICES)) throw new Error(`oracle case "${kase.name}" has no known PDB slice`);
    return {
      kase,
      name: kase.name,
      slice: CASE_SLICES[kase.name],
      centreSpecs: kase.selective.centres.map((c) => ({ position: c.position, protonationType: c.protonationType })),
    };
  });

  // Structure for a case. The whole-file case goes through handle.structureFromPDB(pdbText, { overrides }) exactly
  // as the worker does; the crop has to slice the parsed residues first (the worker has no crop control).
  const structureFor = (handle, c) => (c.slice
    ? shared.buildStructure(shared.parseBackbonePDB(pdbText).slice(c.slice[0], c.slice[1]), { overrides: c.kase.overrides })
    : handle.structureFromPDB(pdbText, { overrides: c.kase.overrides }));

  // proton-pottsmpnn.worker.ts :: runJob's optimize() call shape, one temperature-0 trajectory of the oracle.
  const oracleDescent = (handle, out, c, want) => handle.optimize(out, {
    centres: handle.resolveCentres(out.structure, c.centreSpecs, c.kase.selective.depMap),
    designable: c.kase.designable,
    lambda: want.lambda,
    blockSize: want.blockSize,
    zscaleMode: want.zscaleMode === 'block' ? 'block' : 'single-mutation',
    sweepOrder: 'position',
    temperature: 0,
    maxRounds: want.maxRounds,
    forbiddenTokens: [...c.kase.forbiddenTokens],
    rng: shared.makeRng(42),
  });

  // proton-pottsmpnn.worker.ts :: runJob (design branch) on the whole complex, from node params.
  const pluginDesign = (handle, out, params) => {
    const options = jobs.protonPottsOptionsFromParams(params);
    const alphabet = jobs.resolveProtonPottsAlphabet(options.omitAAs, options.titratableTokens);
    if (out.L !== pluginResidues.length) throw new Error(`runtime featurized ${out.L} residues, plugin resolved ${pluginResidues.length}`);
    for (let i = 0; i < out.L; i++) {
      if (out.structure.resSeq[i] !== pluginResidues[i].number) throw new Error(`residue ${i}: plugin reader and vendored parser disagree`);
    }
    const centreSpec = jobs.resolveProtonPottsCentres(pluginResidues, options.protonationCentres);
    const centres = handle.resolveCentres(out.structure, centreSpec.specs);
    const { fixedPositions } = jobs.resolveProtonPottsConstraints(pluginResidues, options.fixedPositions, undefined);
    const useShell = options.designScope === 'centre-shell' && centres.length > 0;
    const candidates = useShell
      ? handle.centreNeighbourhood(out, centres, { perCentre: options.shellPerCentre, max: 0 })
      : Array.from({ length: out.L }, (_, i) => i);
    const designable = jobs.resolveDesignableSet({
      candidates,
      fixed: fixedPositions,
      centres: centres.map((c) => c.position),
      max: options.maxDesignable,
      ...(centres.length > 0 ? { rank: (positions) => shared.knnRank(out.tables, centres, positions) } : {}),
    });
    if (designable.length === 0) throw new Error('no designable residue left');
    const planned = options.temperature <= 0 ? 1 : options.numSequences;
    const tokens = new Int32Array(planned * out.L);
    const runs = [];
    for (let i = 0; i < planned; i++) {
      const result = handle.optimize(out, {
        centres,
        designable,
        lambda: options.lambda,
        blockSize: options.blockSize,
        zscaleMode: options.zscaleMode === 'block' ? 'block' : 'single-mutation',
        sweepOrder: options.sweepOrder,
        temperature: options.temperature,
        maxRounds: options.maxRounds,
        forbiddenTokens: [...alphabet.forbiddenTokens],
        rng: shared.makeRng(options.seed + i),
      });
      tokens.set(result.tokens, i * out.L);
      runs.push(result);
    }
    return { tokens, runs, designable, fixedPositions, centres, planned };
  };

  const centresAsParam = (c) => c.kase.selective.centres.map((ce) => `${c.kase.chain[ce.position]}${c.kase.resSeq[ce.position]}=${ce.protonationType}`).join(', ');

  // ---- devices ----
  const devices = [];
  if (kit.hasF16()) devices.push({ label: 'shader-f16 on', device: await kit.requestDevice({ f16: true }) });
  else kit.skip({ condition: 'all WebGPU cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  devices.push({ label: 'shader-f16 off', device: await kit.requestDevice({ f16: false }) });

  for (const precision of PRECISIONS) {
    // ---- CPU-JS reference at this precision (the plugin's CPU fallback engine) ----
    const cpu = await cpuMod.createProtonPottsCPU({ baseUrl, precision, read });
    const cpuOut = {};
    try {
      for (const c of kases) {
        const [out, ms] = await kit.timed(() => cpu.run(structureFor(cpu, c)));
        cpuOut[c.name] = out;
        const { kase } = c;
        const tol = VS_TORCH[precision];
        const sfx = `${c.name} · CPU-JS anchor`;

        // anchor: CPU-JS vs PyTorch. FP32 at the sibling's 1e-4; quantised bundles at its J budget (1e-3 / 5e-2).
        let condition = `potts tables · h · ${sfx}`;
        if (kit.want(condition, precision)) {
          kit.record({ condition, precision, backend: 'cpu-js', oracle: 'pytorch', actual: out.h, expected: kase.h, ms, metrics: { edgeIdxMismatches: mismatches(out.edgeIdx, kase.edgeIdx) }, thresholds: { relRMS: tol, edgeIdxMismatches: 0 } });
        }
        condition = `potts tables · J${kase.J ? '' : ' (4096 spot entries)'} · ${sfx}`;
        if (kit.want(condition, precision)) {
          if (kase.J) kit.record({ condition, precision, backend: 'cpu-js', oracle: 'pytorch', actual: out.J, expected: kase.J, thresholds: { relRMS: tol } });
          else kit.record({ condition, precision, backend: 'cpu-js', oracle: 'pytorch', actual: kase.JSpot.index.map((i) => out.J[i]), expected: kase.JSpot.value, thresholds: { relRMS: tol } });
        }
        if (precision === 'fp32') {
          const centres = cpu.resolveCentres(out.structure, c.centreSpecs, kase.selective.depMap);
          const report = cpu.selectiveGap(out, centres);
          condition = `energies · E_global + selective gap · ${sfx}`;
          if (kit.want(condition, precision)) {
            const metrics = {
              eGlobalRel: rel(out.energy, kase.E_global),
              gapSumRel: rel(report.gapSum, kase.selective.gapSum),
              centreGapMaxAbs: Math.max(...report.centres.map((ce, i) => Math.abs(ce.gap - kase.selective.centres[i].gap))),
            };
            const thresholds = { eGlobalRel: TOL, gapSumRel: TOL, centreGapMaxAbs: ABS_SELECTIVE };
            if (kase.candidateEnergies) kit.record({ condition, precision, backend: 'cpu-js', oracle: 'pytorch', actual: cpu.candidateEnergies(out), expected: kase.candidateEnergies, metrics, thresholds: { relRMS: TOL, ...thresholds } });
            else kit.record({ condition, precision, backend: 'cpu-js', oracle: 'pytorch', metrics, thresholds });
          }
          for (const want of kase.blockDescent) {
            condition = `block descent · λ=${want.lambda} B=${want.blockSize} ${want.zscaleMode} · ${sfx}`;
            if (!kit.want(condition, precision)) continue;
            const got = oracleDescent(cpu, out, c, want);
            const z = want.zscaleMode === 'block' ? kase.zscales[`block${want.blockSize}`] : kase.zscales.singleMutation;
            kit.record({
              condition, precision, backend: 'cpu-js', oracle: 'pytorch', actual: Int32Array.from(got.tokens), expected: want.tokensOut,
              metrics: { tokenMismatches: mismatches(got.tokens, want.tokensOut), pottsEnergyRel: rel(got.pottsEnergy, want.pottsEnergy), selectiveAbs: Math.abs(got.selectiveEnergy - want.selectiveEnergy), sdHRel: rel(got.zscales.sdH, z.sdH), sdSelRel: rel(got.zscales.sdSel, z.sdSel), mutations: got.nChanges },
              thresholds: { maxAbs: 0, tokenMismatches: 0, pottsEnergyRel: TOL, selectiveAbs: ABS_SELECTIVE, sdHRel: TOL, sdSelRel: TOL },
            });
          }
        }
      }

      // ---- WebGPU ----
      for (const { label, device } of devices) {
        let gpu = null;
        try {
          gpu = await gpuMod.createProtonPottsWebGPU({ baseUrl, precision, device, read });
          for (const c of kases) {
            const { kase } = c;
            const ref = cpuOut[c.name];
            const at = `${c.name} · ${label}`;
            const [out, ms] = await kit.timed(() => gpu.run(structureFor(gpu, c)));
            const centres = gpu.resolveCentres(out.structure, c.centreSpecs, kase.selective.depMap);
            const refCentres = cpu.resolveCentres(ref.structure, c.centreSpecs, kase.selective.depMap);
            const tol = VS_TORCH[precision];

            // -- Potts tables vs PyTorch (the sibling bounds J per precision; h is held to the same budget) --
            let condition = `potts tables · h · ${at}`;
            if (kit.want(condition, precision)) {
              kit.record({ condition, precision, backend: 'webgpu', oracle: 'pytorch', actual: out.h, expected: kase.h, ms, metrics: { edgeIdxMismatches: mismatches(out.edgeIdx, kase.edgeIdx) }, thresholds: { relRMS: tol, edgeIdxMismatches: 0 } });
            }
            condition = `potts tables · J${kase.J ? '' : ' (4096 spot entries)'} · ${at}`;
            if (kit.want(condition, precision)) {
              if (kase.J) kit.record({ condition, precision, backend: 'webgpu', oracle: 'pytorch', actual: out.J, expected: kase.J, thresholds: { relRMS: tol } });
              else kit.record({ condition, precision, backend: 'webgpu', oracle: 'pytorch', actual: kase.JSpot.index.map((i) => out.J[i]), expected: kase.JSpot.value, thresholds: { relRMS: tol } });
            }
            // -- Potts tables vs CPU-JS at the same precision (isolates the kernels from the quantisation) --
            condition = `potts tables · h vs CPU-JS · ${at}`;
            if (kit.want(condition, precision)) {
              kit.record({ condition, precision, backend: 'webgpu', oracle: 'cpu-js', actual: out.h, expected: ref.h, metrics: { edgeIdxMismatches: mismatches(out.edgeIdx, ref.edgeIdx) }, thresholds: { relRMS: TOL, edgeIdxMismatches: 0 } });
            }
            condition = `potts tables · J vs CPU-JS · ${at}`;
            if (kit.want(condition, precision)) kit.record({ condition, precision, backend: 'webgpu', oracle: 'cpu-js', actual: out.J, expected: ref.J, thresholds: { relRMS: TOL } });

            // -- energies: E_global, per-position candidate energies, pH-selective gap --
            const report = gpu.selectiveGap(out, centres);
            const refReport = cpu.selectiveGap(ref, refCentres);
            const candidate = gpu.candidateEnergies(out);
            condition = `energies · E_global + selective gap · ${at}`;
            if (precision === 'fp32' && kit.want(condition, precision)) {
              const metrics = {
                eGlobalRel: rel(out.energy, kase.E_global),
                gapSumRel: rel(report.gapSum, kase.selective.gapSum),
                centreGapMaxAbs: Math.max(...report.centres.map((ce, i) => Math.abs(ce.gap - kase.selective.centres[i].gap))),
              };
              const thresholds = { eGlobalRel: TOL, gapSumRel: GAP_SUM_VS_TORCH, centreGapMaxAbs: ABS_SELECTIVE };
              if (kase.candidateEnergies) kit.record({ condition, precision, backend: 'webgpu', oracle: 'pytorch', actual: candidate, expected: kase.candidateEnergies, metrics, thresholds: { relRMS: TOL, ...thresholds } });
              else kit.record({ condition, precision, backend: 'webgpu', oracle: 'pytorch', metrics, thresholds });
            }
            condition = `energies · E_global + candidates + gap vs CPU-JS · ${at}`;
            if (kit.want(condition, precision)) {
              kit.record({
                condition, precision, backend: 'webgpu', oracle: 'cpu-js', actual: candidate, expected: cpu.candidateEnergies(ref),
                metrics: { eGlobalRel: rel(out.energy, ref.energy), gapSumRel: rel(report.gapSum, refReport.gapSum), centreGapMaxAbs: Math.max(...report.centres.map((ce, i) => Math.abs(ce.gap - refReport.centres[i].gap))) },
                thresholds: { relRMS: TOL, eGlobalRel: TOL, gapSumRel: TOL, centreGapMaxAbs: ABS_SELECTIVE },
              });
            }

            // -- block descent: the oracle's temperature-0 trajectories --
            for (const want of kase.blockDescent) {
              const name = `block descent · λ=${want.lambda} B=${want.blockSize} ${want.zscaleMode}`;
              const wantTorch = precision === 'fp32' && kit.want(`${name} · ${at}`, precision);
              const wantCpu = kit.want(`${name} vs CPU-JS · ${at}`, precision);
              if (!wantTorch && !wantCpu) continue;
              const [got, dms] = await kit.timed(() => oracleDescent(gpu, out, c, want));
              if (wantTorch) {
                const z = want.zscaleMode === 'block' ? kase.zscales[`block${want.blockSize}`] : kase.zscales.singleMutation;
                kit.record({
                  condition: `${name} · ${at}`, precision, backend: 'webgpu', oracle: 'pytorch', ms: dms, actual: Int32Array.from(got.tokens), expected: want.tokensOut,
                  metrics: { tokenMismatches: mismatches(got.tokens, want.tokensOut), pottsEnergyRel: rel(got.pottsEnergy, want.pottsEnergy), selectiveAbs: Math.abs(got.selectiveEnergy - want.selectiveEnergy), sdHRel: rel(got.zscales.sdH, z.sdH), sdSelRel: rel(got.zscales.sdSel, z.sdSel), mutations: got.nChanges },
                  thresholds: { maxAbs: 0, tokenMismatches: 0, pottsEnergyRel: TOL, selectiveAbs: ABS_SELECTIVE, sdHRel: TOL, sdSelRel: TOL },
                });
              }
              if (wantCpu) {
                const refGot = oracleDescent(cpu, ref, c, want);
                kit.record({
                  condition: `${name} vs CPU-JS · ${at}`, precision, backend: 'webgpu', oracle: 'cpu-js', actual: Int32Array.from(got.tokens), expected: Int32Array.from(refGot.tokens),
                  metrics: { tokenMismatches: mismatches(got.tokens, refGot.tokens), pottsEnergyRel: rel(got.pottsEnergy, refGot.pottsEnergy), selectiveAbs: Math.abs(got.selectiveEnergy - refGot.selectiveEnergy), mutations: got.nChanges },
                  thresholds: { maxAbs: 0, tokenMismatches: 0, pottsEnergyRel: TOL, selectiveAbs: ABS_SELECTIVE },
                });
              }
            }

            // -- block descent: plugin-shaped design runs on the whole complex, WebGPU tables vs CPU-JS tables --
            if (!c.slice) {
              for (const scenario of SCENARIOS) {
                condition = `block descent · plugin run · ${scenario.id} · ${label}`;
                if (!kit.want(condition, precision)) continue;
                const params = { protonationCentres: centresAsParam(c), ...scenario.params };
                try {
                  const [got, dms] = await kit.timed(() => pluginDesign(gpu, out, params));
                  const refGot = pluginDesign(cpu, ref, params);
                  // Tokens outside the designable set may only change at the centres (pinned protonated).
                  const free = new Set([...got.designable, ...got.centres.map((ce) => ce.position)]);
                  let frozenViolations = 0;
                  let mutations = 0;
                  for (let s = 0; s < got.planned; s++) {
                    for (let i = 0; i < out.L; i++) {
                      const changed = got.tokens[s * out.L + i] !== out.structure.tokens[i];
                      if (changed) mutations++;
                      if (changed && !free.has(i)) frozenViolations++;
                    }
                  }
                  if (mutations === 0) {
                    kit.fail({ condition, precision, backend: 'webgpu', oracle: 'cpu-js', reason: 'descent changed no token: comparison would be vacuous' });
                    continue;
                  }
                  kit.record({
                    condition, precision, backend: 'webgpu', oracle: 'cpu-js', ms: dms, actual: got.tokens, expected: refGot.tokens,
                    metrics: {
                      tokenMismatches: mismatches(got.tokens, refGot.tokens),
                      designableMismatches: mismatches(got.designable, refGot.designable),
                      frozenViolations,
                      pottsEnergyRel: Math.max(...got.runs.map((r, i) => rel(r.pottsEnergy, refGot.runs[i].pottsEnergy))),
                      selectiveAbs: Math.max(...got.runs.map((r, i) => Math.abs(r.selectiveEnergy - refGot.runs[i].selectiveEnergy))),
                      // informational
                      designable: got.designable.length,
                      mutations,
                    },
                    thresholds: { maxAbs: 0, tokenMismatches: 0, designableMismatches: 0, frozenViolations: 0, pottsEnergyRel: TOL, selectiveAbs: ABS_SELECTIVE },
                  });
                  kit.log(`${condition} ${precision}: ${got.designable.length} designable, ${mutations} token changes, H=${got.runs.map((r) => r.pottsEnergy.toFixed(3)).join(' / ')}, selective=${got.runs.map((r) => r.selectiveEnergy.toFixed(4)).join(' / ')}`);
                } catch (e) {
                  kit.fail({ condition, precision, backend: 'webgpu', oracle: 'cpu-js', reason: String(e?.stack ?? e) });
                }
              }
            }
          }
        } catch (e) {
          kit.fail({ condition: `engine · ${label}`, precision, backend: 'webgpu', reason: String(e?.stack ?? e) });
        } finally {
          gpu?.destroy();
        }
      }
    } finally {
      cpu.destroy();
    }
  }
  for (const { device } of devices) device.destroy();
}
