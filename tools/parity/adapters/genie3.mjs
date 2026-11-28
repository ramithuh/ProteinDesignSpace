// Genie 3 parity: the vendored WebGPU generator (web/static/vendor/genie3, `Genie3GeneratorGpu`) against the
// frozen PyTorch oracles of the sibling genie3-webgpu repo:
//   fixtures/conditioning/oracle_<mode>.{json,bin} — unconditional, multichain (3 chains, plus a sym_id/entity_id
//       probe), motif (Cα and atom14), sidechain, target (Cα and atom14): one V1Denoiser step, a seeded DDIM
//       trajectory (3 sampling steps + the final s=1 step) and the one-shot sequence decode;
//   fixtures/oracle_l16.{json,bin} — L=16 unconditional: every intermediate of one step, and the raw (non
//       canonical-quaternion) torch output through `overrideRelQuats`.
// All comparisons are against the `*_canonical_q.*` traces (canonicalised unit quaternions), which is what the
// engine computes by default (`canonicalQuat: true`).
//
// Those fixtures are PyTorch with the FP32 checkpoint. Every engine configuration whose weights are not the
// FP32 ones — the fp16 and int8 bundles, and `half: true`, which packs the even-K GEMM matrices to f16 — is
// compared with the SAME dumpers run on exactly the weights the engine holds
// (tools/parity/oracles/dump_genie3_quantized.py → /tmp/parity-oracles/genie3/<fp16|int8|fp32-half|int8-half>),
// so the rows measure the port and nothing else, at the FP32 bounds. What the weight rounding does to the
// network is a property of the bundle, not of the port; PyTorch alone (bundle weights vs FP32 checkpoint,
// relRMS) gives, per stage of one step: si_init 1.2e-4 → lt_out_si 4.3–5.5e-4 → struct_final_si 0.7–2.1e-3 →
// logits 0.4–1.3e-3, xl 1.8–4.6e-4 for fp16 (decode logits after 3 steps up to 1.5e-3, argmax identical in
// all 7 modes), and si_init 3.7e-2 → lt_block0_si 5.6–7.5e-2 → logits 1.6–4.1e-2 for int8 (decode logits up
// to 8.6e-2; argmax moves at 1–4 of 12–15 residues in multichain / motif_atom14 / target_atom14).
//
// Per weight bundle (fp32 / fp16 / int8) the generator is built the way genie3.worker.ts builds it
// (`fetchGenie3Weights` → `Genie3GeneratorGpu.create(device, bundle, bundle.config, { half })`) in three
// engine configurations, because they are three different GEMM shaders:
//   half=off             → gemm-f32 (f32 weights)
//   half=on, shader-f16  → gemm-h-b16 (f16 weight pairs through bitcast<vec2<f16>>; the plugin's configuration)
//   half=on, no f16      → core unpack2x16float path (device created without shader-f16)
// `generate()` is driven with the oracle's exact noise draws, with predictSequence on and off, and the
// engine options added by the relpos / chunk / pacing optimisation are exercised explicitly (pair chunking
// forced to several chunks, queue pacing forced to several submissions and to a single one) — each of
// those is compared with the PyTorch oracle, never with another GPU run.
//
// There is no vendored CPU-JS Genie 3 engine, so PyTorch is the only reference.
//
// Isomorphic file: served to the page as /parity/adapters/genie3.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];

// genie3-webgpu/test/helpers/conditioning_harness.mjs PARITY_TOLERANCES (FP32 weights, half=false):
// denoiserInit for fi_rots / fi_trans / si_init / zij_init, denoiserStep = ddimStep = seqDecode for the rest,
// exactInt (0 mismatches) for the decoded restype one-hot.
const INIT_TOL = { maxAbs: 1e-5, relRMS: 1e-5 };
const STEP_TOL = { maxAbs: 1e-4, relRMS: 1e-4 };

// Sequence logits. The sibling's absolute 1e-4 was validated on logits of magnitude ~10; the conditioned
// fixtures reach max|logit| 32–63, where one f32 ulp is 3.8e-6 and the port's ~2e-6 relative error (relRMS
// 1.5–2.6e-6, every tensor upstream of the head <= 6e-6, so no single op is off) is 1.0–1.5e-4 absolute.
// The absolute bound therefore scales with the logit magnitude beyond 10: maxAbs <= 1e-5 * max(10, max|ref|),
// which is the same 1e-4 for the tensors the sibling validated.
const LOGIT_TOL = { relRMS: 1e-4, maxAbsScaled: 1e-5, top1Match: 1 };
function maxAbsScaled(actual, expected) {
  let peak = 10;
  let worst = 0;
  for (let i = 0; i < expected.length; i++) {
    peak = Math.max(peak, Math.abs(expected[i]));
    const d = Math.abs(actual[i] - expected[i]);
    if (!(d <= worst)) worst = d;
  }
  return worst / peak;
}

// Tokens without a structure frame (token_struct_frame_mask = 0: tokens 4 and 5 of motif_atom14, no other
// fixture has any). Upstream's IPA adds inf * (mask_i * mask_j - 1) with inf = 1e5 to the attention logits,
// so for such a QUERY token every logit of the row sits at about -1e5, where f32 resolves 1/128: the row's
// attention is the softmax of the logits rounded to 7.8125e-3 steps. A last-bit difference before that
// addition flips a rounding (a 7.8e-3 logit step, measured: attention off by 6.6e-4), and the 8 structure
// layers cascade it. PyTorch does this to itself: a relative 1e-6 perturbation of the structure net's
// inputs moves xl by <= 5.5e-6 at every frame-valid token and by up to 3.6e-4 (20 seeds, fp16 weights; 7.4e-4
// seen) at tokens 4 and 5 — and frame-masked keys are masked out for every valid query, so nothing leaks.
// Those tokens are gated on their own, at a bound that a wrong mask / gather (O(0.1-1)) still fails.
const FRAME_MASKED_TOL = { maxAbs: 1e-2 };

/** Rows (leading dimension N) of a per-token tensor, for the tokens in `keep`. */
function tokenRows(values, N, keep) {
  const width = values.length / N;
  const out = new values.constructor(keep.length * width);
  keep.forEach((t, i) => out.set(values.subarray(t * width, (t + 1) * width), i * width));
  return out;
}

// Oracle set of one engine configuration: the frozen fixtures for FP32 weights, else the same-weights dump.
// `half` is a no-op on the fp16 bundle (its weights are f16 values already).
const QUANTIZED = '/tmp/parity-oracles/genie3';
const oracleSet = (precision, half) => (precision === 'fp16' ? 'fp16' : half ? `${precision}-half` : precision === 'fp32' ? null : precision);

const INT_BATCH_KEYS = new Set([
  'token_index', 'residue_index', 'asym_id', 'sym_id', 'entity_id', 'cond_group',
  'token_frame_lindex', 'token_frame_rindex', 'token_frame_cindex_adj', 'token_frame_lindex_adj', 'token_frame_rindex_adj',
]);
const NUM_RESTYPES = 20;

// The modes the task names (unconditional / multi-chain / motif); the other four run on the main configs only.
const CORE_MODES = ['unconditional', 'multichain', 'motif_calpha'];

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'genie3-webgpu');
  const oracle = 'in genie3-webgpu: .venv/bin/python tools/dump_oracle.py';
  const cond = 'in genie3-webgpu: .venv/bin/python tools/dump_conditioning_oracles.py';
  const weights = 'in genie3-webgpu: .venv/bin/python tools/export_genie3.py --ckpt .cache/genie3/pretrained/v1/checkpoints/step=600000.ckpt --outdir weights --precisions fp32 fp16 int8';
  return {
    mounts: { '/genie3/': root, '/genie3-quantized/': QUANTIZED },
    requires: [
      { path: env.join(root, 'fixtures/oracle_l16.json'), hint: oracle },
      { path: env.join(root, 'fixtures/oracle_l16.bin'), hint: oracle },
      { path: env.join(root, 'fixtures/conditioning/index.json'), hint: cond },
      ...PRECISIONS.map((p) => ({ path: env.join(root, `weights/${p}/manifest.json`), hint: weights })),
    ],
    args: { quantizedHint: `cd ${root} && .venv/bin/python -I ${env.join(env.repoRoot, 'tools/parity/oracles/dump_genie3_quantized.py')} ${root} ${QUANTIZED}` },
    timeoutMs: 30 * 60_000,
  };
}

async function sha256Hex(buffer) {
  return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', buffer)), (v) => v.toString(16).padStart(2, '0')).join('');
}

/** Load one `genie3-oracle-v1` fixture: `{ meta, has(name), tensor(name) }` (typed copies, checksum verified). */
async function loadOracle(kit, jsonUrl, binUrl) {
  const meta = await kit.fetchJson(jsonUrl);
  const buf = await kit.fetchBuffer(binUrl);
  const want = meta.binary?.sha256;
  if (want && (await sha256Hex(buf)) !== want) throw new Error(`${binUrl}: sha256 does not match ${jsonUrl}`);
  const has = (name) => Boolean(meta.tensors[name]);
  const tensor = (name) => {
    const t = meta.tensors[name];
    if (!t) throw new Error(`${jsonUrl}: missing oracle tensor ${name}`);
    const Ctor = t.dtype === 'I32' ? Int32Array : Float32Array;
    return new Ctor(buf.slice(t.byteOffset, t.byteOffset + t.byteLength));
  };
  return { meta, has, tensor };
}

/** The PyTorch feature batch, typed as the engine expects (test/helpers/conditioning_harness.mjs). */
function batchFromOracle(o) {
  const N = o.meta.num_tokens ?? o.meta.length;
  const batch = { length: N, nToken: N };
  for (const key of o.meta.batch_keys) {
    const raw = o.tensor(`batch.${key}`);
    batch[key] = INT_BATCH_KEYS.has(key) ? Int32Array.from(raw) : Float32Array.from(raw);
  }
  return batch;
}

function countDiff(a, b) {
  if (a.length !== b.length) return Math.max(a.length, b.length);
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
  return n;
}

export async function page(kit, args) {
  const g3 = await import('/vendor/genie3/webgpu/index.js');

  // --- oracles ---------------------------------------------------------------------------------
  // `base` holds conditioning/{index.json,oracle_<mode>.*} and oracle_l16.* (the sibling's fixtures layout).
  const loadSet = async (base) => {
    const index = await kit.fetchJson(`${base}/conditioning/index.json`);
    const modes = [];
    for (const entry of index.modes) {
      const o = await loadOracle(kit, `${base}/conditioning/oracle_${entry.mode}.json`, `${base}/conditioning/oracle_${entry.mode}.bin`);
      const N = o.meta.num_tokens;
      // Unconditional goes through the vendored feature builder, as the plugin does; every conditional mode
      // uses the PyTorch pipeline's batch (what createFeaturesFromSpec has to reproduce is not under test here).
      const batch = entry.mode === 'unconditional' ? g3.createFeaturesFromLength(N) : batchFromOracle(o);
      const frameMask = batch.token_struct_frame_mask;
      const tokens = Array.from({ length: N }, (_, t) => t);
      const framed = frameMask ? tokens.filter((t) => frameMask[t] > 0.5) : tokens;
      modes.push({ name: entry.mode, chains: entry.num_chains, N, o, batch, framed, frameMasked: tokens.filter((t) => !framed.includes(t)) });
    }
    return { modes, l16: await loadOracle(kit, `${base}/oracle_l16.json`, `${base}/oracle_l16.bin`) };
  };
  const frozen = await loadSet('/genie3/fixtures');
  const l16Batch = g3.createFeaturesFromLength(frozen.l16.meta.length);
  const setCache = new Map();
  /** The oracle set for one engine configuration, or null when its same-weights dump is missing. */
  const setFor = async (precision, half) => {
    const name = oracleSet(precision, half);
    if (!name) return frozen;
    if (!setCache.has(name)) setCache.set(name, (await kit.exists(`/genie3-quantized/${name}/conditioning/index.json`)) ? await loadSet(`/genie3-quantized/${name}`) : null);
    return setCache.get(name);
  };

  // --- devices ---------------------------------------------------------------------------------
  // Created through the vendored requestWebGpuDevice(), which is what genie3.worker.ts calls.
  const on = kit.hasF16() ? await g3.requestWebGpuDevice() : null;
  const off = await g3.requestWebGpuDevice({ exclude: ['shader-f16'] });
  if (!off) throw new Error('vendored requestWebGpuDevice() returned null');
  if (off.capabilities.hasF16) throw new Error('requestWebGpuDevice({ exclude: [shader-f16] }) still enabled shader-f16');
  if (on && !on.capabilities.hasF16) throw new Error('requestWebGpuDevice() did not enable shader-f16 on an adapter that has it');
  if (on) kit.log(`shader-f16 device: f16Bitcast=${on.capabilities.f16Bitcast}`);
  // half=off never touches f16 in WGSL (gemm-f32), so it runs once, on the device the plugin would get.
  const main = on ?? off;
  const mainLabel = on ? 'shader-f16 on' : 'shader-f16 off';

  /** One conditioning mode on one engine: single step, then generate() with predictSequence on and off. */
  async function runMode(gen, m, precision, tag) {
    const { o, batch } = m;
    const tol = STEP_TOL;
    const rec = (name, actual, expected, ms, extra = {}) =>
      kit.record({ condition: tag(`${m.name} · ${name}`), precision, actual, expected, thresholds: tol, ms, ...extra });
    const recLogits = (name, actual, expected, ms, extra = {}) =>
      rec(name, actual, expected, ms, { classes: NUM_RESTYPES, ...extra, metrics: { maxAbsScaled: maxAbsScaled(actual, expected), ...extra.metrics }, thresholds: { ...LOGIT_TOL, ...extra.thresholds } });
    // Coordinates: the frame-valid tokens at the step bound, the frame-masked ones (see FRAME_MASKED_TOL) apart.
    const recXl = (name, actual, expected, ms) => {
      rec(name, tokenRows(actual, m.N, m.framed), tokenRows(expected, m.N, m.framed), ms, { coords: true });
      if (m.frameMasked.length) {
        rec(`${name} · frame-masked tokens ${m.frameMasked.join(',')}`, tokenRows(actual, m.N, m.frameMasked), tokenRows(expected, m.N, m.frameMasked), ms, { coords: true, thresholds: FRAME_MASKED_TOL });
      }
    };

    // (1) one denoiser step at t = 0.5 — the plugin's fast path (single readback of ai + xl).
    const [step, msStep] = await kit.timed(() => gen.denoiseStep(batch, o.tensor('denoiser.xl_in'), o.meta.denoiser.t));
    recXl('step xl', step.xl, o.tensor('denoiser_canonical_q.xl_out'), msStep);
    recLogits('step logits', step.ai, o.tensor('denoiser_canonical_q.ai_out'), msStep);

    // (2) generate(): the oracle's 3 sampling steps + the final s=1 step, replayed with its noise draws.
    const d = o.meta.ddim;
    const sampling = {
      batch,
      nTimestep: d.n_timestep,
      nSampleStep: d.n_sample_step,
      steps: [...d.steps.map((s) => s.s), d.final_step.s],
      stepSize: d.step_size,
      directionScale: d.direction_scale,
      noiseScale: d.noise_scale,
      eta: d.eta,
      initNoise: o.tensor('ddim.x_init'),
      stepNoises: [...d.steps.map((s) => o.tensor(`${s.prefix}.z_noise`)), null],
      seqNoise: o.tensor('seq_decode.z_seq'),
      sequenceTemperature: o.meta.seq_decode_canonical_q?.temperature ?? 0.1,
      center: false,
      caOnly: true,
      yieldBetweenSteps: true,
    };
    const wantXl = o.tensor('ddim_canonical_q.final_step.xt_out');

    const [withSeq, msOn] = await kit.timed(() => gen.generate({ ...sampling, predictSequence: true }));
    recXl('generate predictSequence=on · xl', withSeq.xl, wantXl, msOn);
    const wantOneHot = o.tensor('seq_decode_canonical_q.restype_onehot');
    const restypeMismatch = withSeq.ai ? countDiff(withSeq.ai, wantOneHot) : wantOneHot.length;
    recLogits('generate predictSequence=on · seq logits', withSeq.seqLogits, o.tensor('seq_decode_canonical_q.ai_logits'), msOn, {
      metrics: { restypeMismatch },
      thresholds: { restypeMismatch: 0 },
    });

    const [noSeq, msOff] = await kit.timed(() => gen.generate({ ...sampling, predictSequence: false }));
    if (noSeq.ai !== null) kit.fail({ condition: tag(`${m.name} · generate predictSequence=off`), precision, reason: 'generate() returned a decoded restype one-hot with predictSequence=false' });
    recXl('generate predictSequence=off · xl', noSeq.xl, wantXl, msOff);
    // Without the one-shot decode `seqLogits` is the sequence head of the last sampling step.
    recLogits('generate predictSequence=off · last-step logits', noSeq.seqLogits, o.tensor('ddim_canonical_q.final_step.model_ai_out'), msOff);
  }

  /** Worst metrics over a list of [actual, expected] tensors, as one row. */
  function recordWorst(condition, precision, pairs, thresholds, ms) {
    const worst = { relRMS: 0, maxAbs: 0 };
    let worstName = '';
    for (const [name, actual, expected] of pairs) {
      const m = kit.metrics.compare(actual, expected);
      if (!(m.relRMS <= worst.relRMS)) {
        worst.relRMS = m.relRMS;
        worstName = name;
      }
      if (!(m.maxAbs <= worst.maxAbs)) worst.maxAbs = m.maxAbs;
    }
    kit.record({ condition, precision, metrics: worst, thresholds, ms, note: `worst relRMS: ${worstName}` });
  }

  const logitsRow = (condition, precision, actual, expected, ms) =>
    kit.record({ condition, precision, actual, expected, classes: NUM_RESTYPES, metrics: { maxAbsScaled: maxAbsScaled(actual, expected) }, thresholds: LOGIT_TOL, ms });

  /** Every intermediate of one step (the debug/parity path), on the FP32 bundle (half off and on). */
  async function runIntermediates(gen, { modes, l16 }, precision, tag) {
    for (const m of modes) {
      if (!kit.want(tag(`${m.name} · intermediates`), precision)) continue;
      const { o } = m;
      const [fwd, ms] = await kit.timed(() => gen.denoiseStep(m.batch, o.tensor('denoiser.xl_in'), o.meta.denoiser.t, { returnIntermediates: true }));
      const im = fwd.intermediates;
      const q = (k) => o.tensor(`denoiser_canonical_q.${k}`);
      recordWorst(tag(`${m.name} · intermediates · frames+embeddings (4 tensors)`), precision,
        ['fi_rots', 'fi_trans', 'si_init', 'zij_init'].map((k) => [k, im[k], q(k)]), INIT_TOL, ms);
      // The structure net's per-token outputs on the frame-valid tokens (the others: FRAME_MASKED_TOL, `step xl`).
      const framed = (k, actual) => [k, tokenRows(actual, m.N, m.framed), tokenRows(q(k), m.N, m.framed)];
      recordWorst(tag(`${m.name} · intermediates · trunk+structure (10 tensors)`), precision, [
        ...['lt_block0_si', 'lt_block0_zij', 'lt_out_si', 'lt_out_zij'].map((k) => [k, im[k], q(k)]),
        ...['struct_layer0_si', 'struct_layer0_fi_rots', 'struct_layer0_fi_trans', 'struct_final_si', 'struct_final_fi_rots'].map((k) => framed(k, im[k])),
        framed('xl_out', fwd.xl),
      ], STEP_TOL, ms);
      logitsRow(tag(`${m.name} · intermediates · logits`), precision, fwd.ai, q('ai_out'), ms);
    }

    if (kit.want(tag('L16'), precision)) {
      const o = l16;
      const xlIn = o.tensor('denoiser.xl_in');
      const [fwd, ms] = await kit.timed(() => gen.denoiseStep(l16Batch, xlIn, o.meta.denoiser.t, { returnIntermediates: true }));
      const im = fwd.intermediates;
      // webgpu_parity.test.mjs holds every L16 FP32 tensor to maxAbs / relRMS < 1e-4.
      recordWorst(tag('L16 unconditional · intermediates (12 tensors)'), precision, [
        ['fi_rots', im.fi_rots, o.tensor('denoiser.fi_rots')],
        ['fi_trans', im.fi_trans, o.tensor('denoiser.fi_trans')],
        ['si_init', im.si_init, o.tensor('denoiser.si_init')],
        ...['zij_init', 'lt_block0_si', 'lt_block0_zij', 'lt_out_si', 'lt_out_zij', 'struct_layer0_si', 'struct_layer0_fi_rots', 'struct_layer0_fi_trans'].map((k) => [k, im[k], o.tensor(`denoiser_canonical_q.${k}`)]),
        ['ai_out', fwd.ai, o.tensor('denoiser_canonical_q.ai_out')],
      ], STEP_TOL, ms);
      kit.record({ condition: tag('L16 unconditional · step xl'), precision, actual: fwd.xl, expected: o.tensor('denoiser_canonical_q.xl_out'), thresholds: STEP_TOL, coords: true, ms });

      // Unmodified torch (backend-dependent quaternion signs): feed its pair quaternions through the override.
      const [raw, msRaw] = await kit.timed(() => gen.denoiseStep(l16Batch, xlIn, o.meta.denoiser.t, { overrideRelQuats: o.tensor('denoiser.pair_rel_quats') }));
      kit.record({ condition: tag('L16 unconditional · raw-torch quats (overrideRelQuats) · step xl'), precision, actual: raw.xl, expected: o.tensor('denoiser.xl_out'), thresholds: STEP_TOL, coords: true, ms: msRaw });
      logitsRow(tag('L16 unconditional · raw-torch quats (overrideRelQuats) · step logits'), precision, raw.ai, o.tensor('denoiser.ai_out'), msRaw);

      // 3-step DDIM prefix of the L16 trajectory (its final_step starts from a separate tensor).
      const d = o.meta.ddim;
      const [traj, msTraj] = await kit.timed(() => gen.generate({
        batch: l16Batch,
        nTimestep: d.n_timestep,
        steps: d.steps.map((s) => s.s),
        stepSize: d.step_size,
        directionScale: d.direction_scale,
        noiseScale: d.noise_scale,
        eta: d.eta,
        initNoise: o.tensor('ddim.x_init'),
        stepNoises: d.steps.map((s) => o.tensor(`${s.prefix}.z_noise`)),
        predictSequence: false,
        center: false,
      }));
      kit.record({ condition: tag('L16 unconditional · generate 3 steps · xl'), precision, actual: traj.xl, expected: o.tensor(`ddim_canonical_q.step${d.steps.length - 1}.xt_out`), thresholds: STEP_TOL, coords: true, ms: msTraj });
    }
  }

  /** The multichain fixture with sym_id / entity_id set so rel_chain != 0 in the relpos gather. */
  async function runSymProbe(gen, { modes }, precision, tag) {
    const m = modes.find((x) => x.name === 'multichain');
    if (!m || !m.o.has('sym_probe.sym_id') || !kit.want(tag('multichain · sym probe'), precision)) return;
    const { o } = m;
    const tol = STEP_TOL;
    const batch = { ...m.batch, sym_id: Int32Array.from(o.tensor('sym_probe.sym_id')), entity_id: Int32Array.from(o.tensor('sym_probe.entity_id')) };
    const [fwd, ms] = await kit.timed(() => gen.denoiseStep(batch, o.tensor('denoiser.xl_in'), o.meta.denoiser.t, { returnIntermediates: true }));
    kit.record({ condition: tag('multichain · sym probe · zij_init (relpos)'), precision, actual: fwd.intermediates.zij_init, expected: o.tensor('sym_probe.zij_init'), thresholds: tol, ms });
    kit.record({ condition: tag('multichain · sym probe · step xl'), precision, actual: fwd.xl, expected: o.tensor('sym_probe.xl_out'), thresholds: tol, coords: true, ms });
    logitsRow(tag('multichain · sym probe · step logits'), precision, fwd.ai, o.tensor('sym_probe.ai_out'), ms);
  }

  /**
   * Engine options of the chunk / pacing optimisation, on the core modes. `check(gen)` returns a failure
   * string when the option did not actually take the path it is meant to exercise.
   */
  async function runVariant(device, bundle, precision, half, label, opts, check) {
    const tag = (s) => `${s} · ${label}`;
    const set = await setFor(precision, half);
    if (!set) return; // reported once by the main configuration loop
    const wanted = set.modes.filter((m) => CORE_MODES.includes(m.name) && kit.want(tag(m.name), precision));
    if (!wanted.length) return;
    const tol = STEP_TOL;
    const gen = await g3.Genie3GeneratorGpu.create(device, bundle, bundle.config ?? null, { half, ...opts });
    try {
      for (const m of wanted) {
        const { o } = m;
        const [step, ms] = await kit.timed(() => gen.denoiseStep(m.batch, o.tensor('denoiser.xl_in'), o.meta.denoiser.t));
        const problem = check(gen);
        if (problem) {
          kit.fail({ condition: tag(m.name), precision, reason: problem, ms });
          continue;
        }
        kit.record({ condition: tag(`${m.name} · step xl`), precision, actual: step.xl, expected: o.tensor('denoiser_canonical_q.xl_out'), thresholds: tol, coords: true, ms });
        logitsRow(tag(`${m.name} · step logits`), precision, step.ai, o.tensor('denoiser_canonical_q.ai_out'), ms);
      }
    } finally {
      gen.destroy();
    }
  }

  // --- precision × engine configuration ----------------------------------------------------------
  for (const precision of PRECISIONS) {
    // The plugin loads the fp16 bundle with half=on; the full mode list runs wherever that is the shipped
    // combination or the sibling-validated one (fp32), the core modes elsewhere.
    const full = (half) => precision === 'fp32' || (precision === 'fp16' && half);
    const configs = [{ half: false, dev: main, label: `half=off · ${mainLabel}` }];
    if (on) configs.push({ half: true, dev: on, label: 'half=on · shader-f16 on' });
    else kit.skip({ condition: 'all modes · half=on · shader-f16 on', precision, reason: 'adapter lacks shader-f16' });
    configs.push({ half: true, dev: off, label: 'half=on · shader-f16 off' });

    let bundle = await g3.fetchGenie3Weights(`/genie3/weights/${precision}`, { cache: false });
    for (const { half, dev, label } of configs) {
      const tag = (s) => `${s} · ${label}`;
      const set = await setFor(precision, half);
      if (!set) {
        kit.skip({ condition: tag('all modes'), precision, reason: `missing same-weights oracle ${QUANTIZED}/${oracleSet(precision, half)} — ${args.quantizedHint}` });
        continue;
      }
      const list = set.modes.filter((m) => (full(half) || CORE_MODES.includes(m.name)) && kit.want(tag(m.name), precision));
      const extras = precision === 'fp32';
      if (!list.length && !extras && !kit.want(tag('multichain · sym probe'), precision)) continue;
      const gen = await g3.Genie3GeneratorGpu.create(dev.device, bundle, bundle.config ?? null, { half });
      try {
        for (const m of list) await runMode(gen, m, precision, tag);
        if (!extras && kit.want(tag('L16 unconditional'), precision)) {
          const o = set.l16;
          const [step, ms] = await kit.timed(() => gen.denoiseStep(l16Batch, o.tensor('denoiser.xl_in'), o.meta.denoiser.t));
          kit.record({ condition: tag('L16 unconditional · step xl'), precision, actual: step.xl, expected: o.tensor('denoiser_canonical_q.xl_out'), thresholds: STEP_TOL, coords: true, ms });
          logitsRow(tag('L16 unconditional · step logits'), precision, step.ai, o.tensor('denoiser_canonical_q.ai_out'), ms);
        }
        if (full(half)) await runSymProbe(gen, set, precision, tag);
        if (extras) await runIntermediates(gen, set, precision, tag);
        const chunks = gen.denoiser.pairChunks?.length;
        kit.log(`${precision} ${label}: default pairChunkBytes=${gen.denoiser.pairChunkBytes} → ${chunks} pair chunk(s), last submit count ${gen.denoiser.ops.lastSubmitCount}`);
      } finally {
        gen.destroy();
      }
    }

    // Chunked pair stack (several row chunks instead of the single chunk small proteins get by default) and
    // queue pacing, in the plugin's configuration (half=on on the shader-f16 device) and in f32.
    for (const { half, dev, label } of configs.slice(0, 2)) {
      // 2048 B per extended pair row (denoiser.js: rowFloats = 512) → 200 rows per chunk; (N+10)^2 >= 361 rows.
      await runVariant(dev.device, bundle, precision, half, `${label} · chunked pair (pairChunkBytes=409600)`, { pairChunkBytes: 2048 * 200 },
        (gen) => (gen.denoiser.pairChunks.length > 1 ? null : `pairChunkBytes=409600 produced ${gen.denoiser.pairChunks.length} chunk — chunked path not exercised`));
      await runVariant(dev.device, bundle, precision, half, `${label} · paced queue (submitBudgetFlops=1e6)`, { submitBudgetFlops: 1e6 },
        (gen) => (gen.denoiser.ops.lastSubmitCount > 1 ? null : `submitBudgetFlops=1e6 ran in ${gen.denoiser.ops.lastSubmitCount} submission — pacing path not exercised`));
      await runVariant(dev.device, bundle, precision, half, `${label} · single submit (submitBudgetFlops=Infinity)`, { submitBudgetFlops: Infinity },
        (gen) => (gen.denoiser.ops.lastSubmitCount === 1 ? null : `submitBudgetFlops=Infinity ran in ${gen.denoiser.ops.lastSubmitCount} submissions`));
    }
    bundle = null;
  }

  on?.device.destroy();
  off.device.destroy();
}
