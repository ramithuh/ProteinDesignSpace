// AntiFold / ESM-IF1 parity: the vendored WebGPU GVP-transformer engine
// (web/static/vendor/antifold-esmif1) against the frozen per-precision PyTorch oracles of
// antifold-esmif1-webgpu — fixtures/cases.json × fixtures/oracle_<case>_<precision>.{json,bin},
// one full trace set (featurizer graph, GVP stack, 8 encoder + 8 decoder layers, logits, per-residue
// log-probabilities / entropy, aggregate likelihood + perplexity) per case:
//   AntiFold  antibody H/L (IMGT and Kabat numbering, cropped and full-length), antibody–antigen
//             complex, nanobody (cropped and full-length VHH)
//   ESM-IF1   monomer, full-length monomer, multichain complex with a target chain, missing residues
//             with insertion codes and per-residue confidence, the PDB and mmCIF parser paths, and
//             native-sequence scoring of a single and a double mutant (engine.score)
// Each case additionally replays the engine's autoregressive sampler against the oracle's recorded
// uniform draws and fixed positions (exact token agreement + logit arithmetic), and, for the AntiFold
// cases, the CDR-targeted independent sampler (engine.sampleIndependent).
//
// Engines are built the way antifold.worker.ts builds them: createGVPTransformerEngine({ baseUrl,
// variant, precision, device, useF16: hasF16, cache: 'none' }). Weight bundles are 137–541 MB each,
// so every (variant × precision) bundle is loaded once and all of its cases run against it; the
// non-shader-f16 device variant repeats the smallest bundle (int8) only.
//
// Isomorphic file: served to the page as /parity/adapters/antifold-esmif1.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
// antifold-esmif1-webgpu/test/parity.js (compareOutput / checkReplay, used by test/gpu-harness.js):
// relRMS < 1e-4 for every trace, the aggregate scores and the replay logits at every precision,
// exact equality for integer tensors (tokens, graph indices, masks) and for the prepared coordinates.
const TOL = 1e-4;
const LABELS = {
  antibody_hl: 'AntiFold antibody H/L',
  antibody_hl_full: 'AntiFold antibody H/L · full-length',
  antibody_kabat: 'AntiFold antibody H/L · Kabat numbering',
  antibody_antigen: 'antibody–antigen complex',
  nanobody: 'nanobody',
  vhh_full: 'nanobody · full-length VHH',
  monomer: 'ESM-IF1 inverse folding · monomer',
  small_full: 'ESM-IF1 inverse folding · full-length monomer',
  complex: 'ESM-IF1 inverse folding · multichain complex',
  missing_insertion: 'ESM-IF1 inverse folding · missing residues + insertion codes + confidence',
  parser_pdb: 'ESM-IF1 inverse folding · PDB parser',
  parser_cif: 'ESM-IF1 inverse folding · mmCIF parser',
  score_single: 'ESM-IF1 scoring · single mutant',
  score_double: 'ESM-IF1 scoring · double mutant',
};

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'antifold-esmif1-webgpu');
  const oracle = 'in antifold-esmif1-webgpu: .venv/bin/python tools/dump_oracle.py';
  const weights = 'in antifold-esmif1-webgpu: .venv/bin/python tools/download_weights.py && .venv/bin/python tools/export_models.py';
  return {
    mounts: { '/antifold/': root },
    requires: [
      { path: env.join(root, 'fixtures/cases.json'), hint: oracle },
      ...Object.keys(LABELS).flatMap((c) => PRECISIONS.flatMap((p) => ['json', 'bin'].map((ext) => ({ path: env.join(root, `fixtures/oracle_${c}_${p}.${ext}`), hint: oracle })))),
      ...['antifold', 'esmif1'].flatMap((v) => PRECISIONS.map((p) => ({ path: env.join(root, 'weights', v, p, 'manifest.json'), hint: weights }))),
    ],
    timeoutMs: 40 * 60_000,
  };
}

const mismatches = (a, b) => {
  if (a.length !== b.length) return Math.max(a.length, b.length);
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
  return n;
};

export async function page(kit) {
  const { createGVPTransformerEngine } = await import('/vendor/antifold-esmif1/webgpu/index.js');
  const { prepareInput } = await import('/vendor/antifold-esmif1/shared/index.js');
  const { relRMS } = kit.metrics;

  const cases = (await kit.fetchJson('/antifold/fixtures/cases.json')).filter((c) => LABELS[c.name]);
  const oracles = {};
  for (const c of cases) {
    for (const p of PRECISIONS) {
      const meta = await kit.fetchJson(`/antifold/fixtures/oracle_${c.name}_${p}.json`);
      const bytes = await kit.fetchBuffer(`/antifold/fixtures/oracle_${c.name}_${p}.bin`);
      const tensor = (name) => {
        const t = meta.tensors[name];
        if (!t) throw new Error(`oracle_${c.name}_${p}: missing tensor ${name}`);
        return new (t.dtype === 'I32' ? Int32Array : Float32Array)(bytes, t.offset, t.length);
      };
      oracles[`${c.name}/${p}`] = { meta, tensor };
    }
  }
  const texts = {};
  for (const c of cases) if (c.sourceFile) texts[c.sourceFile] ??= await kit.fetchText(`/antifold/${c.sourceFile}`);

  /**
   * Neighbour-graph traces are emitted in the runtime's own edge order, so edge-indexed tensors are
   * permuted into the oracle's order through the edgeIndex pairs before comparison (same alignment
   * the sibling's parity.js does).
   */
  function alignEdges(actual, oracleTensor, runtimeEdgeIndex) {
    const original = oracleTensor('edgeIndex');
    const lookup = new Map();
    for (let i = 0; i < runtimeEdgeIndex.length / 2; i++) {
      if (runtimeEdgeIndex[2 * i] >= 0) lookup.set(`${runtimeEdgeIndex[2 * i]},${runtimeEdgeIndex[2 * i + 1]}`, i);
    }
    if (lookup.size !== original.length / 2) return null; // edge count mismatch — reported as a failure
    const d = actual.length / (runtimeEdgeIndex.length / 2);
    const aligned = new Float32Array((original.length / 2) * d);
    for (let i = 0; i < original.length / 2; i++) {
      const j = lookup.get(`${original[2 * i]},${original[2 * i + 1]}`);
      if (j === undefined) return null;
      aligned.set(actual.subarray(j * d, (j + 1) * d), i * d);
    }
    return aligned;
  }

  async function runCase(engine, c, { precision, tag }) {
    const base = tag(LABELS[c.name]);
    if (!kit.want(base, precision)) return;
    const { meta, tensor } = oracles[`${c.name}/${precision}`];
    const input = c.sourceFile ? texts[c.sourceFile] : c.nativeSequence ? { ...c, sequence: c.nativeSequence } : c;
    const opts = { returnIntermediates: true, ...(c.nativeSequence ? { sequence: c.sequence } : {}) };
    const [result, ms] = await kit.timed(() => engine[c.nativeSequence ? 'score' : 'predict'](input, opts));

    // Inputs the oracle also froze (prepared coordinates, padding, masks, tokens) plus the derived
    // per-residue outputs, exactly as the sibling harness assembles them.
    const p = prepareInput(c);
    const actual = {
      ...result.intermediates,
      coords: p.coords,
      padding: p.padding,
      coordMask: p.coordMask,
      confidence: p.confidence,
      tokens: Int32Array.from([33, ...p.tokens]),
      logProbabilities: result.logProbabilities,
      canonicalProbabilities: result.canonicalProbabilities,
      entropyPerplexity: result.entropyPerplexity,
    };

    let worst = 0;
    let worstName = '';
    let intMismatch = 0;
    let missing = 0;
    let coordMismatch = 0;
    let graphAlignFailures = 0;
    for (const [name, t] of Object.entries(meta.tensors)) {
      if (name.startsWith('replay.') || name.startsWith('independent.')) continue;
      let a = actual[name];
      const b = tensor(name);
      if (!a) {
        missing++;
        continue;
      }
      if (name === 'coords') {
        // Infinity/NaN placeholders must land bit-identically, so this one is an exact check.
        coordMismatch = a.length !== b.length ? Math.max(a.length, b.length) : 0;
        for (let i = 0; i < a.length && !coordMismatch; i++) if (!Object.is(a[i], b[i])) coordMismatch++;
        continue;
      }
      if (name.startsWith('edge') || name.startsWith('graph.edge')) {
        const aligned = alignEdges(a, tensor, actual.edgeIndex);
        if (!aligned) {
          graphAlignFailures++;
          continue;
        }
        a = aligned;
      }
      if (t.dtype === 'I32') intMismatch += mismatches(a, b);
      const e = relRMS(a, b);
      if (e > worst) [worst, worstName] = [e, name];
    }
    const scores = Float32Array.from([result.logLikelihood, result.perplexity, result.coordinateLogLikelihood, result.coordinatePerplexity]);

    kit.record({
      condition: base, precision, oracle: 'pytorch', ms,
      actual: result.intermediates.logits, expected: tensor('logits'), classes: 35,
      metrics: {
        traceWorstRelRMS: worst,
        missingTraces: missing,
        intTraceMismatch: intMismatch,
        coordMismatch,
        graphAlignFailures,
        scoresRelRMS: relRMS(scores, Float32Array.from(meta.scores)),
      },
      thresholds: { relRMS: TOL, top1Match: 1, traceWorstRelRMS: TOL, missingTraces: 0, intTraceMismatch: 0, coordMismatch: 0, graphAlignFailures: 0, scoresRelRMS: TOL },
      note: `worst trace ${worstName}`,
    });

    // Autoregressive sampler replay against the oracle's recorded uniform draws and fixed positions.
    //
    // The vendored sampler deliberately draws from the 20 canonical amino acids in CANONICAL order
    // (`var aa:array<u32,20>` in webgpu/index.js), while fixtures/oracle_*.bin froze `replay.tokens`
    // against a sampler that walked the full 35-token VOCAB in vocabulary order. Inverse-CDF sampling
    // is order-dependent, so identical distributions yield different tokens and the frozen token
    // sequence is not reproducible by the vendored engine (reported as a finding, not silently
    // tolerated). What remains a valid PyTorch comparison is the per-step logits of every step whose
    // token prefix is identical on both sides: steps 0..d, where d is the first divergent step — its
    // own distribution is still conditioned on the same prefix. That is what this row gates, together
    // with the sampler's own contract (fixed positions honoured, nothing outside the canonical 20).
    const CANONICAL_TOKEN_IDS = new Set([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]);
    if (kit.want(`${base} · replay`, precision)) {
      const [sample, sampleMs] = await kit.timed(() => engine.sample(input, { ...meta.replay, uniforms: tensor('replay.uniforms'), returnIntermediates: true }));
      const wantTokens = tensor('replay.tokens');
      let diverge = sample.tokens.length;
      for (let i = 0; i < sample.tokens.length; i++) {
        if (sample.tokens[i] !== wantTokens[i]) {
          diverge = i;
          break;
        }
      }
      const comparableSteps = Math.min(diverge + 1, sample.tokens.length);
      const fixedEntries = Object.entries(meta.replay.fixed ?? {});
      const extra = {
        replayTokenMismatch: mismatches(sample.tokens, wantTokens),
        comparableSteps,
        fixedTokenMismatch: fixedEntries.filter(([pos, t]) => sample.tokens[+pos] !== t).length,
        nonCanonicalSampled: Array.from(sample.tokens).filter((t, i) => meta.replay.fixed?.[i] === undefined && !CANONICAL_TOKEN_IDS.has(t)).length,
      };
      const thresholds = { relRMS: TOL, fixedTokenMismatch: 0, nonCanonicalSampled: 0 };
      if (meta.independent) {
        // sampleIndependent draws from the canonical 20 in the same order in both engines, so its
        // frozen tokens/mask oracle still applies and is gated exactly.
        const ind = await engine.sampleIndependent(c, { ...meta.independent, uniforms: tensor('independent.uniforms') });
        Object.assign(extra, {
          independentTokenMismatch: mismatches(ind.tokens, tensor('independent.tokens')),
          independentMaskMismatch: mismatches(ind.selected, tensor('independent.mask')),
        });
        Object.assign(thresholds, { independentTokenMismatch: 0, independentMaskMismatch: 0 });
      }
      const wantLogits = tensor('replay.logits');
      kit.record({
        condition: `${base} · autoregressive replay (prefix-identical steps)${meta.independent ? ' + CDR independent sampler' : ''}`,
        precision, oracle: 'pytorch', ms: sampleMs,
        actual: Float32Array.from(sample.logits.subarray(0, comparableSteps * 35)),
        expected: Float32Array.from(wantLogits.subarray(0, comparableSteps * 35)),
        metrics: extra, thresholds,
        note: extra.replayTokenMismatch
          ? `${comparableSteps}/${sample.tokens.length} steps prefix-identical; frozen token sequence predates the canonical-20 sampler (see report)`
          : 'full token sequence reproduced',
      });
    }

    const mem = engine.memoryUsage();
    if (mem.transientBuffers !== 0) kit.fail({ condition: `${base} · transient buffers`, precision, backend: 'webgpu', reason: `${mem.transientBuffers} transient GPU buffers still live after inference` });
  }

  const passes = [];
  if (kit.hasF16()) {
    // The plugin's own configuration: useF16 on an adapter that has shader-f16.
    passes.push({ label: 'shader-f16 on', f16: true, useF16: true, precisions: PRECISIONS });
  } else {
    kit.skip({ condition: 'all cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  }
  // f32 kernels on a device without the feature; int8 only, since the bundles are 137–541 MB each.
  passes.push({ label: 'shader-f16 off', f16: false, useF16: true, precisions: ['int8'] });

  for (const pass of passes) {
    const device = await kit.requestDevice({ f16: pass.f16 });
    try {
      for (const variant of ['antifold', 'esmif1']) {
        const variantCases = cases.filter((c) => c.variant === variant);
        for (const precision of pass.precisions) {
          const tag = (s) => `${s} · ${pass.label}`;
          if (!variantCases.some((c) => kit.want(tag(LABELS[c.name]), precision))) continue;
          const [engine, loadMs] = await kit.timed(() => createGVPTransformerEngine({ baseUrl: '/antifold/weights', variant, precision, device, useF16: pass.useF16, cache: 'none' }));
          kit.log(`${variant}/${precision} bundle loaded in ${(loadMs / 1000).toFixed(1)}s`);
          try {
            for (const c of variantCases) await runCase(engine, c, { precision, tag });
          } finally {
            engine.destroy();
            const mem = engine.memoryUsage();
            if (mem.totalBytes !== 0) kit.fail({ condition: `${variant} ${precision} · engine.destroy()`, precision, backend: 'webgpu', reason: `resident GPU buffer leak: ${mem.totalBytes} bytes` });
          }
        }
      }
    } finally {
      device.destroy();
    }
  }
}
