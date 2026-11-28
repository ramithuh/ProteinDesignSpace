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
// The oracles are PyTorch with the FP32 checkpoint (the sibling dumpers cannot load an exported bundle), so
// every row with f16-rounded or int8 weights measures port error PLUS quantisation drift.
// genie3-webgpu/test/webgpu_parity.test.mjs: `half: true` (f16-rounded weights) xl_out / ai_out relRMS < 1e-3,
// validated on the L16 single step only. The fp16 bundle carries the same f16-rounded weights. The bound is
// applied unchanged to every other mode and to the trajectories; rows that exceed it are left failing.
const HALF_REL_RMS = 1e-3;
// No sibling GPU test gates int8 outputs. test/cpu_parity.test.mjs:127 bounds the int8 dequantised-weight
// error at relRMS < 5e-2 and README_WEBGPU.md reports the measured forward error (xl 1.07e-2, ai 1.89e-2 at
// L=16); 5e-2 is the only int8 bound the port was validated at. (The plugin ships fp16 only.)
const INT8_REL_RMS = 5e-2;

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
    mounts: { '/genie3/': root },
    requires: [
      { path: env.join(root, 'fixtures/oracle_l16.json'), hint: oracle },
      { path: env.join(root, 'fixtures/oracle_l16.bin'), hint: oracle },
      { path: env.join(root, 'fixtures/conditioning/index.json'), hint: cond },
      ...PRECISIONS.map((p) => ({ path: env.join(root, `weights/${p}/manifest.json`), hint: weights })),
    ],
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

export async function page(kit) {
  const g3 = await import('/vendor/genie3/webgpu/index.js');

  // --- oracles ---------------------------------------------------------------------------------
  const index = await kit.fetchJson('/genie3/fixtures/conditioning/index.json');
  const modes = [];
  for (const entry of index.modes) {
    const o = await loadOracle(kit, `/genie3/${entry.json_path}`, `/genie3/${entry.bin_path}`);
    const N = o.meta.num_tokens;
    // Unconditional goes through the vendored feature builder, as the plugin does; every conditional mode
    // uses the PyTorch pipeline's batch (what createFeaturesFromSpec has to reproduce is not under test here).
    const batch = entry.mode === 'unconditional' ? g3.createFeaturesFromLength(N) : batchFromOracle(o);
    modes.push({ name: entry.mode, chains: entry.num_chains, N, o, batch });
  }
  const l16 = await loadOracle(kit, '/genie3/fixtures/oracle_l16.json', '/genie3/fixtures/oracle_l16.bin');
  const l16Batch = g3.createFeaturesFromLength(l16.meta.length);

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

  const tolFor = (precision, half) => {
    if (precision === 'int8') return { strict: false, tol: { relRMS: INT8_REL_RMS } };
    if (precision === 'fp32' && !half) return { strict: true, tol: STEP_TOL };
    return { strict: false, tol: { relRMS: HALF_REL_RMS } };
  };

  /** One conditioning mode on one engine: single step, then generate() with predictSequence on and off. */
  async function runMode(gen, m, precision, half, tag) {
    const { o, batch, N } = m;
    const { strict, tol } = tolFor(precision, half);
    const rec = (name, actual, expected, ms, extra = {}) =>
      kit.record({ condition: tag(`${m.name} · ${name}`), precision, actual, expected, thresholds: tol, ms, ...extra });
    const logitTol = strict ? { ...tol, top1Match: 1 } : tol;

    // (1) one denoiser step at t = 0.5 — the plugin's fast path (single readback of ai + xl).
    const [step, msStep] = await kit.timed(() => gen.denoiseStep(batch, o.tensor('denoiser.xl_in'), o.meta.denoiser.t));
    rec('step xl', step.xl, o.tensor('denoiser_canonical_q.xl_out'), msStep, { coords: true });
    rec('step logits', step.ai, o.tensor('denoiser_canonical_q.ai_out'), msStep, { classes: NUM_RESTYPES, thresholds: logitTol });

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
    rec('generate predictSequence=on · xl', withSeq.xl, wantXl, msOn, { coords: true });
    const wantOneHot = o.tensor('seq_decode_canonical_q.restype_onehot');
    const restypeMismatch = withSeq.ai ? countDiff(withSeq.ai, wantOneHot) : wantOneHot.length;
    rec('generate predictSequence=on · seq logits', withSeq.seqLogits, o.tensor('seq_decode_canonical_q.ai_logits'), msOn, {
      classes: NUM_RESTYPES,
      metrics: { restypeMismatch },
      thresholds: strict ? { ...logitTol, restypeMismatch: 0 } : tol,
    });
    if (!strict && restypeMismatch) kit.log(`${tag(m.name)} ${precision}: decoded restype one-hot differs from PyTorch in ${restypeMismatch} entries (not gated at this precision)`);

    const [noSeq, msOff] = await kit.timed(() => gen.generate({ ...sampling, predictSequence: false }));
    if (noSeq.ai !== null) kit.fail({ condition: tag(`${m.name} · generate predictSequence=off`), precision, reason: 'generate() returned a decoded restype one-hot with predictSequence=false' });
    rec('generate predictSequence=off · xl', noSeq.xl, wantXl, msOff, { coords: true });
    // Without the one-shot decode `seqLogits` is the sequence head of the last sampling step.
    rec('generate predictSequence=off · last-step logits', noSeq.seqLogits, o.tensor('ddim_canonical_q.final_step.model_ai_out'), msOff, { classes: NUM_RESTYPES, thresholds: logitTol });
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

  /** Every intermediate of one step (the debug/parity path), FP32 half=off only: sibling bounds are FP32 bounds. */
  async function runIntermediates(gen, precision, tag) {
    for (const m of modes) {
      if (!kit.want(tag(`${m.name} · intermediates`), precision)) continue;
      const { o } = m;
      const [fwd, ms] = await kit.timed(() => gen.denoiseStep(m.batch, o.tensor('denoiser.xl_in'), o.meta.denoiser.t, { returnIntermediates: true }));
      const im = fwd.intermediates;
      const q = (k) => o.tensor(`denoiser_canonical_q.${k}`);
      recordWorst(tag(`${m.name} · intermediates · frames+embeddings (4 tensors)`), precision,
        ['fi_rots', 'fi_trans', 'si_init', 'zij_init'].map((k) => [k, im[k], q(k)]), INIT_TOL, ms);
      recordWorst(tag(`${m.name} · intermediates · trunk+structure (11 tensors)`), precision, [
        ...['lt_block0_si', 'lt_block0_zij', 'lt_out_si', 'lt_out_zij', 'struct_layer0_si', 'struct_layer0_fi_rots', 'struct_layer0_fi_trans', 'struct_final_si', 'struct_final_fi_rots'].map((k) => [k, im[k], q(k)]),
        ['ai_out', fwd.ai, q('ai_out')],
        ['xl_out', fwd.xl, q('xl_out')],
      ], STEP_TOL, ms);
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
      kit.record({ condition: tag('L16 unconditional · raw-torch quats (overrideRelQuats) · step logits'), precision, actual: raw.ai, expected: o.tensor('denoiser.ai_out'), thresholds: { ...STEP_TOL, top1Match: 1 }, classes: NUM_RESTYPES, ms: msRaw });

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
  async function runSymProbe(gen, precision, half, tag) {
    const m = modes.find((x) => x.name === 'multichain');
    if (!m || !m.o.has('sym_probe.sym_id') || !kit.want(tag('multichain · sym probe'), precision)) return;
    const { o } = m;
    const { strict, tol } = tolFor(precision, half);
    const batch = { ...m.batch, sym_id: Int32Array.from(o.tensor('sym_probe.sym_id')), entity_id: Int32Array.from(o.tensor('sym_probe.entity_id')) };
    const [fwd, ms] = await kit.timed(() => gen.denoiseStep(batch, o.tensor('denoiser.xl_in'), o.meta.denoiser.t, { returnIntermediates: true }));
    kit.record({ condition: tag('multichain · sym probe · zij_init (relpos)'), precision, actual: fwd.intermediates.zij_init, expected: o.tensor('sym_probe.zij_init'), thresholds: tol, ms });
    kit.record({ condition: tag('multichain · sym probe · step xl'), precision, actual: fwd.xl, expected: o.tensor('sym_probe.xl_out'), thresholds: tol, coords: true, ms });
    kit.record({ condition: tag('multichain · sym probe · step logits'), precision, actual: fwd.ai, expected: o.tensor('sym_probe.ai_out'), thresholds: strict ? { ...tol, top1Match: 1 } : tol, classes: NUM_RESTYPES, ms });
  }

  /**
   * Engine options of the chunk / pacing optimisation, on the core modes. `check(gen)` returns a failure
   * string when the option did not actually take the path it is meant to exercise.
   */
  async function runVariant(device, bundle, precision, half, label, opts, check) {
    const tag = (s) => `${s} · ${label}`;
    const wanted = modes.filter((m) => CORE_MODES.includes(m.name) && kit.want(tag(m.name), precision));
    if (!wanted.length) return;
    const { strict, tol } = tolFor(precision, half);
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
        kit.record({ condition: tag(`${m.name} · step logits`), precision, actual: step.ai, expected: o.tensor('denoiser_canonical_q.ai_out'), thresholds: strict ? { ...tol, top1Match: 1 } : tol, classes: NUM_RESTYPES, ms });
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
      const list = modes.filter((m) => (full(half) || CORE_MODES.includes(m.name)) && kit.want(tag(m.name), precision));
      const extras = precision === 'fp32' && !half;
      if (!list.length && !extras && !kit.want(tag('multichain · sym probe'), precision)) continue;
      const gen = await g3.Genie3GeneratorGpu.create(dev.device, bundle, bundle.config ?? null, { half });
      try {
        for (const m of list) await runMode(gen, m, precision, half, tag);
        if (!extras && kit.want(tag('L16 unconditional'), precision)) {
          // The exact case behind the sibling's f16-weights bound (webgpu_parity.test.mjs: L16 xl_out / ai_out).
          const { tol } = tolFor(precision, half);
          const [step, ms] = await kit.timed(() => gen.denoiseStep(l16Batch, l16.tensor('denoiser.xl_in'), l16.meta.denoiser.t));
          kit.record({ condition: tag('L16 unconditional · step xl'), precision, actual: step.xl, expected: l16.tensor('denoiser_canonical_q.xl_out'), thresholds: tol, coords: true, ms });
          kit.record({ condition: tag('L16 unconditional · step logits'), precision, actual: step.ai, expected: l16.tensor('denoiser_canonical_q.ai_out'), thresholds: tol, classes: NUM_RESTYPES, ms });
        }
        if (full(half)) await runSymProbe(gen, precision, half, tag);
        if (extras) await runIntermediates(gen, precision, tag);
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
