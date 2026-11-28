// RFD4-Proteina parity: the vendored WebGPU engine (web/static/vendor/rfd4-proteina, pinned by upstream.lock.json)
// against the float32 CPU-JS reference that ships in the same vendored tree (cpu/rfd4p/{reference,decoder,encoder}.js),
// on IDENTICAL weights (the upstream-packed int8 shards, dequantised once on the host) and IDENTICAL inputs / noise
// (`seededRng(seed)` feeds both). Tier: cpu-ref.
//
// Why not a PyTorch oracle: upstream's own gates (tools/gpu/check-{trunk,decoder,encoder,generate}.js) replay
// `oracle-dumps/<case>.{json,safetensors}` produced by tools/oracle/dump_rfd4p.py from the released fp32
// `weights/model.safetensors`. Neither the dumps (gitignored, ~455 MB) nor the fp32 checkpoint exist on this machine,
// so the PyTorch anchor row is an explicit SKIP with that recipe; nothing here pretends to be it.
//
// The engine is built and driven exactly as rfd4.worker.ts does: `requestWebGpuDevice()` (LocalFold's device request),
// `fetchShardedWeights(dir, { includeEncoder })`, `Rfd4pGeneratorGpu.create(device, tensors, config, { half: true })`,
// PDS's own `installRfd4QueuePacing` (queue-pacing.ts, bundled from web/src) before every `generate()`, one
// `buildBatch(spec, { seed })` + `generator.generate(batch, { nsteps, recycleSchedule, earlyStop: false,
// inputFrame: true, seed, inputAtoms })` per design, and `releaseRfd4GeneratorActivations` (lifecycle.ts) once per job.
//
// Rows (per device: shader-f16 on / withheld — the engine keeps f16 intermediates only with the feature):
//   trunk      one network call at the step-0 noise: 1 pass (token + pair state) and 3 recycles (+ insertion head)
//   generate   short full trajectories (6 steps, 'low' recycle bands 4,3,2,1,1,1) → all-atom structure
//   decoder    autoencoder decoder on the CPU trajectory's final latents (both programs: sequence given / decoded)
//   encoder    autoencoder encoder (partial diffusion's clean-sample extraction)
//   multi      the plugin's multi-design reuse: several consecutive designs (new seed each, then a new length, then
//              back) on ONE generator without releasing activations, each against its own CPU reference; then the
//              job-end release and a fresh single design on the same generator.
// Lengths are kept small (n = 16–22 tokens): the CPU-JS trunk is O(n²·384·1536) per pass.
//
// Subgroup modes. The engine lays every kernel out as 32-lane rows and picks the row reduction per device
// (`subgroupMode`): on NVIDIA it is 'native' (the bare subgroup op). NVIDIA's Vulkan compiler (580.159.03, GB10)
// miscompiles the Cα-distance binning kernel in that mode (rows 1..3 of each 4-row group read row 0's bin weights), so
// the plugin selects the engine's portable 'xor' reduction there through upstream's own hook
// (`device.subgroupModeOverride`; PDS's `pinRfd4SubgroupMode`, subgroup-mode.ts, bundled from web/src). The two device
// variants above run with that pin exactly as the worker applies it. A third variant leaves the device as upstream
// configures it — NOT the path the plugin takes on NVIDIA — so the driver bug stays visible until the driver or
// upstream's kernel changes.
//
// Isomorphic file: served to the page as /parity/adapters/rfd4-proteina.mjs — no Node imports.

const PRECISION = 'int8 (upstream packed)';
const UPSTREAM = 'sokrypton/rfd4-proteina-webgpu';

// Thresholds: upstream's half-mode (FP16-on-GPU) gates, GPU vs a float32 reference. Where HANDOFF.md's gate column is
// tighter than the bound coded in tools/gpu/check-*.js, the tighter one is used.
const TOL = {
  // check-trunk.js `tol * 10` (half: 2e-2 * 10) for the cycle-0 token / pair state.
  state: { relRMS: 0.2 },
  // HANDOFF.md gate column: v bb_ca / v latents / seq logits relRms < 0.01 (check-trunk.js codes 0.2).
  out: { relRMS: 0.01 },
  // HANDOFF.md: insertion relRms < 0.015.
  insertion: { relRMS: 0.015 },
  // check-decoder.js half: maxAbs(coors nm) < 1e-2, rtDiff = 0, maskDiff = 0; HANDOFF.md: relRms < 0.005.
  decoder: { relRMS: 0.005, maxAbs: 1e-2 },
  // check-encoder.js half: mean / logScale / z relRms < 1e-2, emit mask identical.
  encoder: { relRMS: 1e-2 },
  // check-generate.js half: rmsdA < 0.5 Å, rtDiff = 0, maskDiff = 0; HANDOFF.md gate: rmsdA < 0.25 Å.
  generate: { rmsdA: 0.25, residueTypeDiff: 0, atomMaskDiff: 0 },
};

const NSTEPS = 6;
const RECYCLE = 'low';
const SEED = 7;

const sel = (s) => [{ select: `sel('${s}')` }];
/** Small versions of the upstream preset families (shared/rfd4p/presets.js), cut down so the CPU reference is cheap. */
const CASES = [
  { id: 'unconditional', spec: { contig: '16-16', conditions: {} } },
  {
    id: 'motif (indexed)',
    cif: 'motif_idx_1prw.cif.zst',
    spec: { contig: '2-2,A16-27,2-2', conditions: { C_CRDGRP: { 1: sel('A/*/16-27/*') }, C_SEQ: { true: sel('A/*/16-27/*') } } },
    trunkOnly: true,
  },
  {
    id: 'motif (unindexed, insertion head)',
    cif: 'motif_unidx_1prw.cif.zst',
    spec: { contig: '6-6,A16-27', conditions: { C_IDX: { false: [{ select: "sel('A/*/16-27/*')", group: 'm1' }] }, C_CRDGRP: { 1: sel('A/*/16-27/*') }, C_SEQ: { true: sel('A/*/16-27/*') } } },
    trunkOnly: true,
  },
  {
    id: 'binder (target + hotspots)',
    cif: 'ppi_pdl1.cif.zst',
    // The shipped example file is the already-cropped target: chain B, residues renumbered from 1.
    spec: { contig: 'B1-14,/0,8-8', conditions: { C_CRD: { true: sel('B/*/*/*') }, C_SEQ: { true: sel('B/*/*/*') }, C_HOT: { true: sel('B/*/2,4,12/*') } } },
  },
  {
    id: 'partial-diffusion',
    cif: 'motif_idx_1prw.cif.zst',
    spec: { contig: 'A16-31', conditions: {} },
    gen: { partialTrajectoryFractionSteps: 0.5 },
    encoder: true,
  },
];

export async function plan(env) {
  const weights = env.join(env.home, '.cache/localfold/model-rfd4p-int8');
  const examples = '/tmp/rfd4-proteina-webgpu/web/examples';
  const hint = `upstream int8 pack: fetch manifest.json, config.json and the 16 shards of https://github.com/${UPSTREAM}/tree/main/weights/int8 into ${weights}/ (shards under shards/, as LocalFold's cache lays them out)`;
  // PDS's own engine wrappers (TypeScript in web/src) — the plugin never calls generate() without them.
  const pluginDir = env.join(env.repoRoot, 'web/src/lib/plugins/rfd4-proteina');
  await env.bundle(env.join(pluginDir, 'queue-pacing.ts'), { name: 'rfd4-queue-pacing' });
  await env.bundle(env.join(pluginDir, 'lifecycle.ts'), { name: 'rfd4-lifecycle' });
  await env.bundle(env.join(pluginDir, 'subgroup-mode.ts'), { name: 'rfd4-subgroup-mode' });
  return {
    mounts: { '/rfd4w/': weights, '/rfd4-examples/': examples, '/rfd4-plugin/': env.scratchDir() },
    requires: [
      { path: env.join(weights, 'manifest.json'), hint },
      { path: env.join(weights, 'config.json'), hint },
      { path: env.join(weights, 'shards/shard_000.bin'), hint },
      { path: env.join(weights, 'shards/encoder_shard_000.bin'), hint },
    ],
    args: { examples },
    timeoutMs: 40 * 60_000,
  };
}

/** All-atom RMSD in Å over the reference atom mask, with no superposition (check-generate.js coordRmsdAngstrom). */
function coordRmsd(got, want, mask) {
  let ss = 0;
  let count = 0;
  for (let a = 0; a < mask.length; a += 1) {
    if (!mask[a]) continue;
    for (let k = 0; k < 3; k += 1) ss += (got[a * 3 + k] - want[a * 3 + k]) ** 2;
    count += 1;
  }
  return Math.sqrt(ss / Math.max(count, 1));
}

function diffCount(a, b) {
  if (a.length !== b.length) return Math.max(a.length, b.length);
  let d = 0;
  for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) d += 1;
  return d;
}

const data = (batch, key) => batch[key].data ?? batch[key];

export async function page(kit, args) {
  const rfd4 = await import('/vendor/rfd4-proteina/webgpu/index.js');
  const { installRfd4QueuePacing, setRfd4TrunkStepListener } = await import('/rfd4-plugin/rfd4-queue-pacing.mjs');
  const { releaseRfd4GeneratorActivations } = await import('/rfd4-plugin/rfd4-lifecycle.mjs');
  const { pinRfd4SubgroupMode } = await import('/rfd4-plugin/rfd4-subgroup-mode.mjs');
  const M = kit.metrics;

  // --- weights: the upstream int8 pack, loaded by the vendored loader ---------------------------------------------
  // LocalFold's cache keeps the shards under shards/ while `fetchShardedWeights` reads them next to manifest.json
  // (as the site serves them); route the shard URLs there for the duration of the load. Data layout only.
  const realFetch = globalThis.fetch;
  globalThis.fetch = (url, init) => realFetch(typeof url === 'string' ? url.replace(/\/rfd4w\/((?:encoder_)?shard_\d+\.bin)$/, '/rfd4w/shards/$1') : url, init);
  let bundle;
  try {
    bundle = await rfd4.fetchShardedWeights('/rfd4w', { includeEncoder: true, cache: false });
  } finally {
    globalThis.fetch = realFetch;
  }
  const cfg = bundle.config;
  const nnCfg = cfg.nn;
  // The CPU reference reads tensors by name many times; the lazy records re-decode large int8 tensors on every read,
  // so memoise the decoded float32 (the same `readShardedTensor` values the GPU upload gets).
  const memo = new Map();
  const cpuW = new Proxy(bundle.tensors, {
    get(target, key) {
      if (typeof key !== 'string' || !(key in target)) return target[key];
      let rec = memo.get(key);
      if (!rec) {
        rec = { shape: target[key].shape, dtype: 'F32', data: target[key].data };
        memo.set(key, rec);
      }
      return rec;
    },
  });

  kit.skip({
    condition: 'pytorch oracle anchor (trunk / decoder / encoder / 60-step generate)',
    precision: 'fp32 (released checkpoint)',
    reason: `no oracle-dumps/ and no fp32 weights/model.safetensors on this machine. Recipe: in a ${UPSTREAM} checkout with the upstream RFD4-Proteina python env and the released checkpoint at weights/model.safetensors, run \`python tools/oracle/dump_rfd4p.py\` and \`python tools/oracle/dump_encoder_cpu.py\` → oracle-dumps/{uncond_short,ppi_pdl1,sm_sam,dna_7m5w,motif_idx_1prw,motif_unidx_1prw}.{json,safetensors} + encoder_oracle.{json,safetensors}; gates: tools/gpu/check-rfd4p.js, tools/oracle/check-cpu-trunk.mjs`,
  });

  // --- inputs -------------------------------------------------------------------------------------------------------
  const cifs = new Map();
  async function build(c, seed, spec = c.spec) {
    let inputCif;
    if (c.cif) {
      if (!cifs.has(c.cif)) cifs.set(c.cif, (await kit.exists(`/rfd4-examples/${c.cif}`)) ? await kit.fetchBytes(`/rfd4-examples/${c.cif}`) : null);
      inputCif = cifs.get(c.cif);
      if (!inputCif) return null;
    }
    const built = rfd4.buildBatch(spec, inputCif ? { inputCif, seed } : { seed });
    const pad = data(built.batch, 'padding_mask');
    const n = built.batch.padding_mask?.shape ? built.batch.padding_mask.shape.at(-1) : pad.length;
    return { batch: built.batch, atoms: built.atoms, n, pad };
  }
  const genOpts = (c, seed, b) => ({ nsteps: NSTEPS, recycleSchedule: RECYCLE, earlyStop: false, inputFrame: true, ...(c.gen ?? {}), seed, ...(b.atoms ? { inputAtoms: b.atoms } : {}) });

  /**
   * Pre-projection trunk features at the step-0 noise of `seed` (the first network call generate() makes), in each
   * implementation's own input convention: `cpu` as generateRfd4pCpu builds them (full rows, Cα distance bins in the
   * pair features), `gpu` as Rfd4pGeneratorGpu.generate builds them (weight-stride rows, one conditioning row, and
   * the pair features WITHOUT the distance bins — the GPU init program bins the Cα distances itself from the
   * sequence features). Same batch, same x_t, same randperm draws.
   */
  function stepZeroFeatures(b, seed, trunk) {
    const { batch, n, pad } = b;
    const emit = rfd4.flowEmitMasks({ padding_mask: pad, is_in_context_conditioning: data(batch, 'is_in_context_conditioning'), supports_local_latent: data(batch, 'supports_local_latent') }, n);
    const sched = rfd4.sampleSchedule({ ...rfd4.DEFAULT_SAMPLING, nsteps: NSTEPS });
    const tt = { bb_ca: Math.fround(sched.bb_ca.ts[0]), local_latents: Math.fround(sched.local_latents.ts[0]) };
    const dist = { dim: nnCfg.xt_pair_dist_dim, min: nnCfg.xt_pair_dist_min, max: nnCfg.xt_pair_dist_max };
    const make = (gpu) => {
      const rng = rfd4.seededRng(seed);
      const xt = rfd4.sampleInitialNoise({ n, emit, coordCondMask: data(batch, 'coord_cond_mask'), moleculeIid: data(batch, 'molecule_iid'), rng, centeringScale: rfd4.DEFAULT_SAMPLING.centering.scale });
      const cache = gpu ? {} : undefined;
      const cond = (recycleRemaining) => rfd4.trunkCondFeatures(batch, { n, t: tt, recycleRemaining, feats: nnCfg.feats_cond_seq, weights: cpuW, ...(gpu ? { cache, singleRow: true } : {}) }).data;
      return {
        seq: rfd4.trunkSeqFeatures(batch, { n, xt, feats: nnCfg.feats_seq, weights: cpuW, randperm: (len) => rng.randperm(len, 0), noiseAlignChirality: nnCfg.noise_align_chirality, ...(gpu ? { cache, rowStride: trunk.w.seqLin.stride || 0 } : {}) }).data,
        cond0: cond(null),
        cond1: cond(1),
        pair: rfd4.pairFeatures(batch, { n, caNm: xt.bb_ca, feats: nnCfg.feats_pair_repr, dist, seqSepDim: nnCfg.seq_sep_dim, ...(gpu ? { cache, rowStride: trunk.w.pairLin.stride || 0, skipPairDists: true } : {}) }).data,
        pairCond: rfd4.pairCondFeatures(tt, nnCfg.feats_pair_cond),
      };
    };
    return { cpu: make(false), gpu: make(true), emit };
  }
  /** Upstream zeroes the flow outputs outside each modality's emit mask (the sequence logits are not masked). */
  function maskOut(out, emit, n) {
    const bb = Float32Array.from(out.bb_ca);
    const ll = Float32Array.from(out.local_latents);
    for (let i = 0; i < n; i += 1) {
      if (!emit.bb_ca[i]) bb.fill(0, i * 3, i * 3 + 3);
      if (!emit.local_latents[i]) ll.fill(0, i * 32, i * 32 + 32);
    }
    return { bb, ll };
  }

  // --- CPU-JS references (device independent: computed once, reused for every device variant) ---------------------
  const refs = new Map();
  async function reference(key, make) {
    if (!refs.has(key)) {
      const [value, ms] = await kit.timed(make);
      kit.log(`cpu-js reference ${key}: ${(ms / 1000).toFixed(1)} s`);
      refs.set(key, value);
    }
    return refs.get(key);
  }
  const D = nnCfg.token_dim ?? 768;
  const P = nnCfg.pair_repr_dim ?? 384;
  const DEPTH = 3;

  // --- device variants ------------------------------------------------------------------------------------------------
  const variants = [];
  if (kit.hasF16()) variants.push({ label: 'shader-f16 on', exclude: [] });
  else kit.skip({ condition: 'all cases · shader-f16 on', precision: PRECISION, reason: 'adapter lacks shader-f16' });
  variants.push({ label: 'shader-f16 off', exclude: ['shader-f16'] });
  variants.push({ label: 'upstream subgroup mode (no plugin pin, not the plugin path on NVIDIA)', exclude: [], upstreamMode: true });

  for (const { label, exclude, upstreamMode } of variants) {
    const want = (condition) => kit.want(`${condition} · ${label}`, PRECISION);
    const got = await rfd4.requestWebGpuDevice({ exclude });
    if (!got) throw new Error('requestWebGpuDevice() returned null');
    const { device } = got;
    const pinned = upstreamMode ? false : pinRfd4SubgroupMode(device);
    kit.log(`${label}: subgroup mode ${pinned ? "'xor' (plugin pin)" : 'as upstream picks it'}, vendor=${device.adapterInfo?.vendor ?? '?'}`);
    const hasF16 = device.features.has('shader-f16');
    if (hasF16 !== (exclude.length === 0)) kit.fail({ condition: `device features · ${label}`, precision: PRECISION, reason: `shader-f16=${hasF16}` });
    const generator = await rfd4.Rfd4pGeneratorGpu.create(device, bundle.tensors, cfg, { half: true });
    const rec = (condition, row) => kit.record({ condition: `${condition} · ${label}`, precision: PRECISION, oracle: 'cpu-js', ...row });

    /** One design the way the plugin's runOneDesign does it; returns the GPU result. */
    async function design(c, seed, b) {
      installRfd4QueuePacing(generator);
      let steps = 0;
      const paced = setRfd4TrunkStepListener(generator, () => { steps += 1; });
      try {
        const res = await generator.generate(b.batch, genOpts(c, seed, b));
        return { res, steps, paced };
      } finally {
        setRfd4TrunkStepListener(generator, null);
      }
    }
    function compareDesign(condition, gpu, ref, ms, extraNote = '') {
      const { res } = gpu;
      const m = {
        rmsdA: coordRmsd(res.coors, ref.coors, ref.atomMask),
        residueTypeDiff: diffCount(res.residueType, ref.residueType),
        atomMaskDiff: diffCount(res.atomMask, ref.atomMask),
        caRelRMS: M.relRMS(res.x.bb_ca, ref.x.bb_ca),
        latentsRelRMS: M.relRMS(res.x.local_latents, ref.x.local_latents),
        logitsRelRMS: M.relRMS(res.logits, ref.logits),
        nanInfCount: M.nanInfCount(res.coors) + M.nanInfCount(res.x.bb_ca) + M.nanInfCount(res.x.local_latents) + M.nanInfCount(res.logits),
      };
      rec(condition, { metrics: m, thresholds: TOL.generate, ms, note: `n=${res.n} steps=${res.stepsRun}/${res.nsteps}${gpu.paced ? ` paced-steps=${gpu.steps}` : ''} caRelRMS=${M.fmt(m.caRelRMS)} latentsRelRMS=${M.fmt(m.latentsRelRMS)}${extraNote}` });
    }

    try {
      for (const c of CASES) {
        const names = {
          state: `${c.id} · trunk 1 pass · token + pair state`,
          out: `${c.id} · trunk ${DEPTH} recycles · velocities + seq logits + insertion`,
          gen: `${c.id} · generate ${NSTEPS} steps (batch 1)`,
          dec: `${c.id} · decoder`,
          enc: `${c.id} · encoder`,
        };
        if (!Object.values(names).some(want)) continue;
        const b = await build(c, SEED);
        if (!b) {
          kit.skip({ condition: `${c.id} · ${label}`, precision: PRECISION, reason: `template ${args.examples}/${c.cif} missing — git clone https://github.com/${UPSTREAM} /tmp/rfd4-proteina-webgpu (web/examples/${c.cif})` });
          continue;
        }
        const { batch, n, pad } = b;

        // ---- trunk: one network call --------------------------------------------------------------------------------
        if (want(names.state) || want(names.out)) {
          const { cpu: fCpu, gpu: f, emit } = stepZeroFeatures(b, SEED, generator.trunk);
          const ref1 = await reference(`${c.id} trunk x1`, () => rfd4.forwardTrunkCpu(n, fCpu, pad, cpuW, nnCfg, 1));
          const refD = await reference(`${c.id} trunk x${DEPTH}`, () => rfd4.forwardTrunkCpu(n, fCpu, pad, cpuW, nnCfg, DEPTH, { insertion: true }));
          installRfd4QueuePacing(generator);
          if (want(names.state)) {
            const [, ms] = await kit.timed(() => generator.trunk.forward(n, f, 1));
            rec(`${c.id} · trunk 1 pass · token state s`, { actual: await generator.trunk.read('s', n * D), expected: ref1.s, thresholds: TOL.state, ms, note: `n=${n}` });
            rec(`${c.id} · trunk 1 pass · pair state z`, { actual: await generator.trunk.read('z', n * n * P), expected: ref1.z, thresholds: TOL.state });
          }
          if (want(names.out)) {
            const [out, ms] = await kit.timed(() => generator.trunk.forward(n, f, DEPTH, { insertion: true }));
            const a = maskOut(out, emit, n);
            const e = maskOut(refD, emit, n);
            rec(`${c.id} · trunk ${DEPTH} recycles · v bb_ca`, { actual: a.bb, expected: e.bb, thresholds: TOL.out, ms, note: `n=${n}` });
            rec(`${c.id} · trunk ${DEPTH} recycles · v latents`, { actual: a.ll, expected: e.ll, thresholds: TOL.out });
            rec(`${c.id} · trunk ${DEPTH} recycles · seq logits`, { actual: Float32Array.from(out.logits), expected: refD.logits, classes: refD.logits.length / n, thresholds: { ...TOL.out, top1Match: 1 } });
            if (refD.insertion) rec(`${c.id} · trunk ${DEPTH} recycles · insertion logits`, { actual: out.insertion, expected: refD.insertion, thresholds: TOL.insertion });
            else kit.fail({ condition: `${c.id} · insertion logits · ${label}`, precision: PRECISION, reason: 'CPU reference returned no insertion head output' });
          }
        }

        // ---- full trajectory, decoder, encoder --------------------------------------------------------------------
        if (c.trunkOnly || !(want(names.gen) || want(names.dec) || want(names.enc))) continue;
        const ref = await reference(`${c.id} generate seed ${SEED}`, () => rfd4.generateRfd4pCpu(batch, cpuW, cfg, genOpts(c, SEED, b)));
        if (want(names.gen)) {
          const [gpu, ms] = await kit.timed(() => design(c, SEED, b));
          compareDesign(names.gen, gpu, ref, ms);
        }
        if (want(names.dec)) {
          // Same inputs to both: the CPU trajectory's final sample and its sequence (every designed type known →
          // the fast program), then with no sequence given (the decoder's own logits pick the residue types).
          const decCfg = cfg.autoencoder_config.nn_ae.decoder;
          const condSeq = batch.condition_sequence_1_residue ? Int32Array.from(data(batch, 'condition_sequence_1_residue')) : new Int32Array(n);
          for (const [tag, seq] of [['sequence given', ref.seq], ['sequence from decoder head', condSeq]]) {
            const input = { n, caNm: ref.x.bb_ca, z: ref.x.local_latents, seq };
            const e = tag === 'sequence given' ? ref.decoded : await reference(`${c.id} decoder (${tag})`, () => rfd4.decodeLatentsCpu(batch, { ...input, weights: cpuW, cfg: decCfg }));
            const [a, ms] = await kit.timed(() => generator.decoder.decode(batch, input));
            rec(`${names.dec} · ${tag} · coords (nm)`, { actual: a.coorsNm, expected: e.coorsNm, thresholds: TOL.decoder, ms, note: `n=${n}` });
            rec(`${names.dec} · ${tag} · residue types + atom mask`, { metrics: { residueTypeDiff: diffCount(a.residueType, e.residueType), atomMaskDiff: diffCount(a.atomMask, e.atomMask) }, thresholds: { residueTypeDiff: 0, atomMaskDiff: 0 } });
          }
        }
        if (c.encoder && want(names.enc)) {
          const encCfg = cfg.autoencoder_config.nn_ae.encoder;
          const e = await reference(`${c.id} encoder`, () => rfd4.encodeLatentsCpu(batch, { n, weights: cpuW, cfg: encCfg, rng: rfd4.seededRng(SEED) }));
          installRfd4QueuePacing(generator);
          const [a, ms] = await kit.timed(() => generator.getEncoder().encode(batch, { n, rng: rfd4.seededRng(SEED) }));
          rec(`${names.enc} · mean`, { actual: a.mean, expected: e.mean, thresholds: TOL.encoder, ms, note: `n=${n}` });
          rec(`${names.enc} · log scale`, { actual: a.logScale, expected: e.logScale, thresholds: TOL.encoder });
          rec(`${names.enc} · sampled z`, { actual: a.zLatent, expected: e.zLatent, thresholds: TOL.encoder });
          rec(`${names.enc} · emit mask`, { metrics: { emitMaskDiff: diffCount(a.emitMask, e.emitMask) }, thresholds: { emitMaskDiff: 0 } });
        }
      }

      // ---- multi-design reuse (the plugin's numDesigns > 1 loop) ---------------------------------------------------
      // The per-mode runs above end a "job": release once, as the worker does when a job ends.
      releaseRfd4GeneratorActivations(generator);
      const multiName = 'multi-design reuse';
      if (want(multiName)) {
        const uncond = CASES[0];
        const longer = { id: 'unconditional', spec: { contig: '20-20', conditions: {} } };
        // Consecutive designs on one generator, no release in between: same length with new seeds (recorded programs
        // and buffers reused), a longer design (upstream re-records), then the first length again.
        const queue = [
          { c: uncond, seed: SEED + 1, tag: 'design 1/4 n=16' },
          { c: uncond, seed: SEED + 2, tag: 'design 2/4 n=16 (reused programs)' },
          { c: longer, seed: SEED + 3, tag: 'design 3/4 n=20 (length change)' },
          { c: uncond, seed: SEED + 1, tag: 'design 4/4 n=16 (seed of design 1, after length change)' },
        ];
        for (const { c, seed, tag } of queue) {
          const b = await build(c, seed);
          const ref = await reference(`${c.spec.contig} generate seed ${seed}`, () => rfd4.generateRfd4pCpu(b.batch, cpuW, cfg, genOpts(c, seed, b)));
          const [gpu, ms] = await kit.timed(() => design(c, seed, b));
          compareDesign(`${multiName} · ${tag}`, gpu, ref, ms);
        }
        // Job end → release → the next job's first design re-records everything (issue #96 path).
        releaseRfd4GeneratorActivations(generator);
        const b = await build(uncond, SEED);
        const ref = await reference(`${uncond.id} generate seed ${SEED}`, () => rfd4.generateRfd4pCpu(b.batch, cpuW, cfg, genOpts(uncond, SEED, b)));
        const [gpu, ms] = await kit.timed(() => design(uncond, SEED, b));
        compareDesign(`${multiName} · next job after release · batch 1 n=16`, gpu, ref, ms);
      }
    } finally {
      generator.destroy();
      device.destroy();
    }
  }
}
