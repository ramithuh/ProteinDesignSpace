// Protpardelle-1c parity: the vendored WebGPU engine (web/static/vendor/protpardelle) against the
// frozen PyTorch oracles of protpardelle-webgpu (upstream ProteinDesignLab/protpardelle-1c ee37840;
// every oracle is recorded per exported precision from the identically dequantised weights, so
// fp32 / fp16 / int8 are all held to the same bound). The monorepo copy
// (denovo-webgpu-models/models/protpardelle) carries byte-identical fixtures and symlinks its
// weights to this repo; the standalone repo is mounted because it owns the weights.
//
//   denoiser   — engine.denoise() layer traces (patch embed, 10 U-ViT blocks, output, denoised
//                coordinates) for every checkpoint the plugin ships: backbone (bb81), crop-
//                conditioned backbone (cc58, cc95) and all-atom (cc91, cc91_tip, cc94); modes
//                unconditional L32, masked partial, backbone / all-atom / sidechain / tip motif and
//                multichain hotspot (whichever the checkpoint supports).
//   mini-MPNN  — engine.sequence() traces of the cc58_epoch97 MiniMPNN (features, kNN graph,
//                encoder / decoder layers, logits, log-probs; also argmax agreement).
//   sampler    — engine.sample() replaying the upstream RNG tape for 4 steps: every denoiser call's
//                traces, the x_t trajectory, final coordinates, atom mask and the EXACT sampled
//                sequences. Presets: unconditional backbone / all-atom, motif scaffolding with
//                crop + replacement + reconstruction guidance (backbone, all-atom, sidechain-tip),
//                partial diffusion, recurrence, guidance schedules, stage 2, per-checkpoint smoke.
//                PDS's vendored sampler deliberately departs from upstream for rewound / all-atom
//                runs (absolute step index, clamped churn, sidechain state seeded from the start
//                coordinates) and keeps upstream's behaviour behind `legacyUpstreamSchedule`; the
//                oracle is upstream, so replays run with that flag. Where the plugin's default path
//                is mathematically the upstream one (backbone, no rewind, no stage 2) it is ALSO
//                replayed without the flag. The default path of all-atom / partial runs has no
//                PyTorch oracle and is not covered here.
//   motif atoms — prepareMotif also departs from upstream in which motif atoms take part in the crop
//                conditioning, the replacement and the reconstruction-guidance loss: upstream takes
//                every atom of the *current sequence's* residue type (a motif atom the structure
//                lacks is a zero, moved to the translation point), the vendored default only atoms
//                the motif structure has (60ec7e9). The two are bit-identical in PyTorch whenever the
//                mask holds no absent atom (backbone and tip-atom presets on a complete motif) and
//                differ for all-atom presets from the first step, where the sequence at the motif
//                positions is still a uniform draw. Upstream's behaviour is kept behind
//                `legacyUpstreamMotifAtoms`, which the replays of the frozen (upstream) fixtures set.
//                The vendored default is checked against upstream with the same three-hunk masking
//                patch (tools/parity/oracles/dump_protpardelle_motif_atoms.py → MOTIF_ATOM_SETS), on
//                the complete motif and on one with atoms removed; unpatched upstream on the
//                truncated motif covers the legacy path there as well.
// The engine is built exactly as protpardelle.worker.ts does (createProtpardelleEngine with an
// external device, useF16 = device has shader-f16, custom `read`, cache 'none'). The only
// shader-f16-dependent kernels are the F16 tiled-linear weight decodes, so the fp16 denoiser and
// MiniMPNN traces run on both a shader-f16 device and one without.
// The plugin UI ships int8 + fp16; fp32 is the engine's reference precision and is covered as well.
//
// Isomorphic file: served to the page as /parity/adapters/protpardelle.mjs — no Node imports.

const PRECISIONS = ['int8', 'fp16', 'fp32'];
// test/gpu.test.mjs + test/sampler-gpu.test.mjs: every trace / trajectory tensor relRMS < 1e-4,
// sampled sequences identical.
const REL_RMS = 1e-4;
const SETUP = 'in protpardelle-webgpu: .venv/bin/python tools/download_weights.py && tools/export_protpardelle.py (→ weights/), tools/dump_oracle.py + tools/dump_minimpnn.py + tools/dump_sampler.py (→ fixtures/)';

// VALID_CHECKPOINTS of protpardelle.worker.ts.
const PLUGIN_CHECKPOINTS = ['cc91_epoch383', 'cc91_tip_epoch480', 'cc58_epoch416', 'cc94_epoch3100', 'cc95_epoch3490', 'bb81_epoch450'];
const MINIMPNN = 'cc58_epoch97_minimpnn';

// test/gpu.test.mjs: engine input name → oracle input name.
const INPUT_MAP = {
  coords: 'noisy_coords',
  noiseLevel: 'noise_level',
  seqMask: 'seq_mask',
  residueIndex: 'residue_index',
  chainIndex: 'chain_index',
  hotspotMask: 'hotspot_mask',
  selfCond: 'struct_self_cond',
  cropCond: 'struct_crop_cond',
  seqCropCond: 'seq_crop_cond',
  neighborIndices: 'neighbor_indices',
};

// Oracle sets of dump_protpardelle_motif_atoms.py (same fixture layout as the sibling repo, one
// directory each). `upstream`: recorded from unpatched upstream → replay with legacyUpstreamMotifAtoms.
const MOTIF_ATOM_SETS = [
  { dir: 'upstream-partial', label: 'truncated motif · upstream motif atoms', upstream: true },
  { dir: 'masked-full', label: 'absent motif atoms masked', upstream: false },
  { dir: 'masked-partial', label: 'truncated motif · absent motif atoms masked', upstream: false },
];

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'protpardelle-webgpu');
  const motifAtoms = '/tmp/parity-oracles/protpardelle';
  return {
    mounts: {
      '/protpardelle/fixtures/': env.join(root, 'fixtures'),
      '/protpardelle/weights/': env.join(root, 'weights'),
      '/protpardelle/motif-atoms/': motifAtoms,
    },
    requires: [
      { path: env.join(root, 'fixtures/sampler_inventory.json'), hint: SETUP },
      { path: env.join(root, 'fixtures/sampler_motif.pdb'), hint: SETUP },
    ],
    args: {
      root,
      motifAtoms,
      motifAtomsHint: `cd ${root} && .venv/bin/python -I ${env.join(env.repoRoot, 'tools/parity/oracles/dump_protpardelle_motif_atoms.py')} ${root} ${motifAtoms}`,
    },
    timeoutMs: 30 * 60_000,
  };
}

// test/sampler-fixture.js `unpack`: replace {offset,length,dtype} leaves by typed arrays.
function unpack(value, binary) {
  if (value && typeof value === 'object' && 'offset' in value && 'dtype' in value) {
    return new (value.dtype === 'I32' ? Int32Array : Float32Array)(binary.slice(value.offset, value.offset + value.length * 4));
  }
  if (Array.isArray(value)) return value.map((v) => unpack(v, binary));
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, unpack(v, binary)]));
  return value;
}

// test/sampler-fixture.js `samplerOptions`: the 4-step replay of one recorded upstream run.
function samplerOptions(meta, record, structure) {
  const config = meta.config;
  const aa = config.allatom_cfg;
  const cc = config.conditional_cfg;
  const options = {
    seqMask: new Float32Array(8).fill(1),
    residueIndex: Float32Array.from({ length: 8 }, (_, i) => i + 1),
    chainIndex: new Int32Array(8),
    tipAtomConditioning: config.tip_atom_conditioning,
    temperature: config.temperature,
    topP: config.top_p,
    disallowAAs: config.disallow_aas,
    initialCoordinates: record.initial_coordinates,
    numSteps: 4,
    sChurn: 0.8,
    stepScale: config.step_scale,
    schedule: { sMin: 0.001, sMax: 2 },
    replay: record.rng_tape,
    sidechainMode: aa.sidechain_mode,
    skipMPNNProportion: aa.skip_mpnn_proportion,
    jumpSteps: aa.jump_steps,
    uniformSteps: aa.uniform_steps,
    annealSequence: aa.anneal_seq_resampling_rate,
    conditioning: {
      crop: cc.crop_conditional_guidance.enabled,
      cropStart: cc.crop_conditional_guidance.start,
      recurrence: cc.num_recurrence_steps,
      reconstruction: cc.reconstruction_guidance.enabled,
      reconstructionStart: cc.reconstruction_guidance.start,
      reconstructionEnd: cc.reconstruction_guidance.end,
      guidanceSchedule: cc.reconstruction_guidance.schedule,
      maxScale: cc.reconstruction_guidance.max_scale,
      lossWeight: cc.reconstruction_guidance.loss_weights.motif,
      replacement: cc.replacement_guidance.enabled,
      replacementStart: cc.replacement_guidance.start,
      replacementEnd: cc.replacement_guidance.end,
    },
  };
  if (record.inputs) {
    options.seqMask = record.inputs.seq_mask;
    options.residueIndex = record.inputs.residue_index;
    options.chainIndex = record.inputs.chain_index;
  }
  if (config.stage2_cfg.enabled) {
    options.stage2 = {
      numSteps: 4,
      rewindSteps: 3,
      sChurn: 0.8,
      stepScale: config.stage2_cfg.step_scale,
      skipMPNNProportion: config.stage2_cfg.skip_mpnn_proportion,
      sidechainMode: config.stage2_cfg.sidechain_mode,
    };
  }
  if (cc.enabled) {
    options.motif = {
      structure,
      hotspots: record.hotspots ? [1] : [],
      sourceIndices: [0, 1, 2],
      targetIndices: [2, 3, 4],
      strategy: cc.crop_conditional_guidance.strategy,
      translation: [config.dx, config.dy, config.dz],
    };
  }
  if (config.partial_diffusion.enabled) {
    options.partial = { structure, rewindSteps: 3, repack: config.partial_diffusion.repack };
  }
  return options;
}

// test/sampler-fixture.js `miniInput`.
function miniInput(call) {
  const d = call.mini_inputs;
  if (!d) return null;
  return {
    coords: d.denoised_coords,
    noiseLevel: new Float32Array(d.seq_mask.length).fill(d.noise_level[0]),
    seqMask: d.seq_mask,
    residueIndex: d.residue_index,
    chainIndex: new Int32Array(d.seq_mask.length),
    seqSelfCond: d.seq_self_cond,
    seqCropCond: d.seq_crop_cond,
  };
}

// The vendored sampler equals upstream without `legacyUpstreamSchedule` when nothing is rewound
// (no partial diffusion, no stage 2), there is no all-atom jump state, and the churn is unclamped.
const defaultPathIsUpstream = (meta, options) =>
  !meta.config.partial_diffusion.enabled && !meta.config.stage2_cfg.enabled && !options.jumpSteps && options.sChurn / options.numSteps <= Math.SQRT2 - 1;

// Inventory preset ids carry a `_fp16` / `_int8` suffix; the bare id names the recorded upstream run.
const baseName = (e) => e.preset.replace(/_(fp16|int8)$/, '');

export async function page(kit, args) {
  const gpuMod = await import('/vendor/protpardelle/webgpu/index.js');
  const { parseStructure } = await import('/vendor/protpardelle/shared/structure.js');

  const devices = [];
  if (kit.hasF16()) devices.push({ label: 'shader-f16 on', device: await kit.requestDevice({ f16: true }) });
  else kit.skip({ condition: 'all cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  devices.push({ label: 'shader-f16 off', device: await kit.requestDevice({ f16: false }) });

  // Sampler oracle sets: the sibling's frozen upstream fixtures, then the motif-atom sets.
  const loadSet = async (set, base) => ({
    ...set,
    base,
    inventory: (await kit.fetchJson(`${base}/sampler_inventory.json`)).filter((e) => e.upstream_status === 'executed'),
    structure: parseStructure(await kit.fetchText(`${base}/sampler_motif.pdb`)),
  });
  const samplerSets = [await loadSet({ label: '', upstream: true }, '/protpardelle/fixtures')];
  for (const set of MOTIF_ATOM_SETS) {
    const base = `/protpardelle/motif-atoms/${set.dir}/fixtures`;
    if (await kit.exists(`${base}/sampler_inventory.json`)) samplerSets.push(await loadSet(set, base));
    else kit.skip({ condition: `sampler · ${set.label}`, reason: `missing oracle: ${args.motifAtoms}/${set.dir}/fixtures/sampler_inventory.json — ${args.motifAtomsHint}` });
  }
  const inventory = samplerSets[0].inventory;

  // Worst-tensor accumulator: every tensor is held to the same relRMS bound.
  const tracker = () => {
    const worst = { relRMS: 0, maxAbs: 0, nanInfCount: 0, cosineSim: 1 };
    const state = { n: 0, count: 0, key: '', missing: [] };
    return {
      add(key, actual, expected) {
        if (!actual || actual.length !== expected.length) {
          state.missing.push(key);
          return;
        }
        const m = kit.metrics.compare(Float32Array.from(actual), Float32Array.from(expected), { bits: false });
        state.n += m.n;
        state.count++;
        worst.nanInfCount += m.nanInfCount;
        worst.maxAbs = Math.max(worst.maxAbs, m.maxAbs);
        if (Number.isFinite(m.cosineSim)) worst.cosineSim = Math.min(worst.cosineSim, m.cosineSim);
        if (m.relRMS > worst.relRMS || Number.isNaN(m.relRMS)) {
          worst.relRMS = m.relRMS;
          state.key = key;
        }
      },
      // A trace the oracle has but the engine did not produce is a failure, never silently dropped.
      metrics: () => ({ n: state.n, ...worst, ...(state.missing.length ? { relRMS: NaN } : {}) }),
      note: () => (state.missing.length ? `MISSING engine traces: ${state.missing.slice(0, 4).join(', ')}` : `worst of ${state.count} tensors: ${state.key}`),
    };
  };

  const variants = [...PLUGIN_CHECKPOINTS, MINIMPNN, ...new Set(inventory.map((e) => e.variant).filter((v) => !PLUGIN_CHECKPOINTS.includes(v)))];
  const oracleCache = new Map(); // variant → { meta, binary } (shared by the three precisions)
  const loadOracle = async (variant) => {
    if (!oracleCache.has(variant)) {
      const meta = await kit.fetchJson(`/protpardelle/fixtures/oracle_${variant}.json`);
      const parts = [];
      for (const name of meta.binary_parts ?? [`oracle_${variant}.bin`]) parts.push(await kit.fetchBytes(`/protpardelle/fixtures/${name}`));
      const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
      let offset = 0;
      for (const p of parts) {
        all.set(p, offset);
        offset += p.length;
      }
      oracleCache.set(variant, { meta, binary: all.buffer });
    }
    return oracleCache.get(variant);
  };

  for (const variant of variants) {
    const traced = PLUGIN_CHECKPOINTS.includes(variant) || variant === MINIMPNN;
    for (const precision of PRECISIONS) {
      // Sampler presets for this bundle: all `sampling_*` / `control_*` presets, and the
      // per-checkpoint smoke presets of the checkpoints the plugin ships.
      const presets = samplerSets.flatMap((set) =>
        set.inventory
          .filter((e) => e.variant === variant && e.precision === precision && (!baseName(e).startsWith('checkpoint_') || PLUGIN_CHECKPOINTS.includes(variant)))
          .map((e) => ({ ...e, set })),
      );
      const kind = variant === MINIMPNN ? 'mini-MPNN' : 'denoiser';
      const oracle = traced && (await kit.exists(`/protpardelle/fixtures/oracle_${variant}.json`)) ? await loadOracle(variant) : null;
      if (traced && !oracle) kit.skip({ condition: `${kind} · ${variant}`, precision, reason: `missing oracle ${args.root}/fixtures/oracle_${variant}.json — ${SETUP}` });
      const cases = oracle ? oracle.meta.cases.filter((c) => c.precision === precision) : [];
      const caseName = (c, label) => `${kind} · ${variant} · ${c.mode} · L${c.length} · ${label}`;
      const presetNames = (e) => {
        const name = `sampler · ${baseName(e)} (${variant})${e.set.label ? ` · ${e.set.label}` : ''}`;
        return [`${name} · upstream schedule`, `${name} · plugin default schedule`];
      };

      // Only the F16 weight kernels differ between device kinds; the sampler adds no new kernels
      // that depend on it, so replays run on the plugin's default device only.
      const todo = (precision === 'fp16' ? devices : devices.slice(0, 1))
        .map((d, i) => ({
          ...d,
          cases: cases.filter((c) => kit.want(caseName(c, d.label), precision)),
          presets: i === 0 ? presets.filter((e) => presetNames(e).some((n) => kit.want(n, precision))) : [],
        }))
        .filter((d) => d.cases.length + d.presets.length > 0);
      if (todo.length === 0) continue;
      if (!(await kit.exists(`/protpardelle/weights/${variant}/${precision}/manifest.json`))) {
        kit.skip({ condition: `(all) · ${variant}`, precision, reason: `missing weights: ${args.root}/weights/${variant}/${precision}/manifest.json — ${SETUP}` });
        continue;
      }
      const shardCache = new Map();
      const read = async (url) => {
        if (!shardCache.has(url)) shardCache.set(url, await kit.fetchBuffer(url));
        return shardCache.get(url);
      };

      for (const d of todo) {
        const engine = await gpuMod.createProtpardelleEngine({
          baseUrl: '/protpardelle/weights',
          variant,
          precision,
          device: d.device,
          useF16: d.device.features.has('shader-f16'),
          cache: 'none',
          read,
        });
        try {
          // ---- single-evaluation layer traces --------------------------------------------------
          for (const c of d.cases) {
            const data = unpack(c.inputs, oracle.binary);
            const expected = unpack(c.traces, oracle.binary);
            const input = Object.fromEntries(Object.entries(INPUT_MAP).map(([k, v]) => [k, data[v] ?? undefined]));
            const [out, ms] = await kit.timed(() => engine[variant === MINIMPNN ? 'sequence' : 'denoise'](input, { returnIntermediates: true }));
            const t = tracker();
            for (const [name, values] of Object.entries(expected)) t.add(name, out.intermediates[name], values);
            const metrics = t.metrics();
            const thresholds = { relRMS: REL_RMS };
            if (variant === MINIMPNN) {
              metrics.top1Match = kit.metrics.top1Match(out.logprobs, expected['mpnn.logprobs'], 21);
              thresholds.top1Match = 1;
            } else {
              metrics.rmsd = kit.metrics.rmsd(out.coords, expected.denoised_coords);
            }
            kit.record({ condition: caseName(c, d.label), precision, metrics, thresholds, note: t.note(), ms });
          }

          // ---- full sampler replays --------------------------------------------------------------
          for (const e of d.presets) {
            const meta = await kit.fetchJson(`${e.set.base}/sampler_${e.preset}.json`);
            const record = unpack(meta, await kit.fetchBuffer(`${e.set.base}/sampler_${e.preset}.bin`));
            const motifStructure = e.set.structure;
            const [legacyName, defaultName] = presetNames(e);
            // The oracle's motif-atom handling is selected explicitly; the schedule flag is independent.
            const motifAtoms = e.set.upstream ? { legacyUpstreamMotifAtoms: true } : {};
            const runs = [[legacyName, { legacyUpstreamSchedule: true, ...motifAtoms }]];
            // The frozen-fixture default-schedule replays set no flag at all (the plugin's exact call):
            // they are the backbone presets, where the two motif-atom rules coincide.
            if (defaultPathIsUpstream(meta, samplerOptions(meta, record, motifStructure))) runs.push([defaultName, e.set.label ? motifAtoms : {}]);
            for (const [condition, extra] of runs) {
              if (!kit.want(condition, precision)) continue;
              const options = { ...samplerOptions(meta, record, motifStructure), ...extra };
              const rec = options.conditioning.recurrence ?? 1;
              const [out, ms] = await kit.timed(() => engine.sample(options, { returnIntermediates: true }));
              const final = record.stage2_outputs ?? record.outputs;
              const t = tracker();
              // Stage boundary: upstream writes the stage-1 structure to a PDB (three decimals), so a
              // coordinate on a rounding tie enters stage 2 a full 1e-3 apart for a ~1e-6 stage-1
              // difference. Stage 1 is always compared free-running; when a tie rounds the other way
              // here, stage 2 is replayed from the oracle's boundary structure instead.
              let stage2 = out;
              let boundaryNote = '';
              if (record.stage2_outputs) {
                const last = record.outputs.xt_traj.length - 1;
                const here = out.intermediates[`trajectory.${last}.coords`];
                const torch = record.outputs.xt_traj[last];
                const boundary = new Float32Array(torch.length);
                const flips = [];
                for (let i = 0; i < torch.length; i++) {
                  const m = record.outputs.atom_mask[Math.floor(i / 111) * 37 + Math.floor((i % 111) / 3)];
                  boundary[i] = (Math.round(torch[i] * 1000) / 1000) * m;
                  if (m && Math.round(here[i] * 1000) !== Math.round(torch[i] * 1000)) flips.push(i);
                }
                if (flips.length) {
                  const i = flips[0];
                  boundaryNote = `stage boundary: ${flips.length} coordinate(s) round to another third decimal than PyTorch (residue ${Math.floor(i / 111)} atom37 ${Math.floor((i % 111) / 3)}: ${here[i]} here vs ${torch[i]}); stage 2 replayed from the oracle's boundary structure`;
                  stage2 = await engine.sample({ ...options, stage2: { ...options.stage2, boundaryCoords: boundary } }, { returnIntermediates: true });
                }
              }
              let seqMismatch = 0;
              const seqDiff = (a, b) => {
                if (!a || a.length !== b.length) return b.length;
                let k = 0;
                for (let i = 0; i < b.length; i++) k += a[i] !== b[i];
                return k;
              };
              t.add('final coords', stage2.coords, final.x);
              t.add('atom mask', stage2.atomMask, final.atom_mask);
              seqMismatch += seqDiff(out.aatype, record.outputs.s);
              for (const [prefix, calls] of [['', record.denoiser_calls], ['stage2.', record.stage2_denoiser_calls ?? []]]) {
                for (let step = 0; step < calls.length; step++) {
                  const mini = miniInput(calls[step]);
                  // MiniMPNN layer traces are checked on the recorded upstream MiniMPNN inputs.
                  const isolated = mini ? await engine.sequence(mini, { returnIntermediates: true }) : null;
                  for (const [name, expected] of Object.entries(calls[step].traces)) {
                    const actual = name.startsWith('mpnn.')
                      ? isolated?.intermediates[name]
                      : (prefix ? stage2 : out).intermediates[`${prefix}step.${Math.floor(step / rec)}.${step % rec}.${name}`];
                    t.add(`${prefix}call ${step}/${name}`, actual, expected);
                  }
                }
              }
              for (const [prefix, expected] of [['', record.outputs], ['stage2.', record.stage2_outputs]]) {
                if (!expected) continue;
                for (let step = 0; step < expected.xt_traj.length; step++) {
                  const run = prefix ? stage2 : out;
                  t.add(`${prefix}trajectory.${step}`, run.intermediates[`${prefix}trajectory.${step}.coords`], expected.xt_traj[step]);
                  seqMismatch += seqDiff(run.intermediates[`${prefix}trajectory.${step}.sequence`], expected.st_traj[step]);
                }
              }
              kit.record({
                condition,
                precision,
                metrics: { ...t.metrics(), rmsd: kit.metrics.rmsd(stage2.coords, final.x), seqMismatch },
                thresholds: { relRMS: REL_RMS, seqMismatch: 0 },
                note: [t.note(), boundaryNote].filter(Boolean).join(' — '),
                ms,
              });
            }
          }
        } finally {
          engine.destroy();
        }
      }
      shardCache.clear();
    }
    oracleCache.delete(variant);
  }
  for (const { device } of devices) device.destroy();
}
