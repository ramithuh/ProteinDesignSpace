// Complete model registry for the numerical parity suite.
//
// Every directory in web/static/vendor/ except `ort` (the onnxruntime wasm payload) MUST have an entry
// here — web/src/lib/__tests__/parity-runner.test.ts fails when a new vendor directory is unregistered.
//
// Fields
//   id           manifest id (== vendor directory name)
//   vendorDir    web/static/vendor/<vendorDir>/
//   plugin       web/src/lib/plugins/<plugin>/
//   paths        direct triggers: the model's own vendor engine + plugin code
//   sharedPaths  shared helpers this plugin imports that feed its numerical inputs (coordinate parsing,
//                motif placement, conditioning, step policy, device limits). Reported as "shared" matches.
//   tier         'python-oracle' — WebGPU vs frozen PyTorch (or reference C) oracle fixtures
//                'cpu-ref'       — WebGPU vs the vendor CPU-JS reference only
//                'planned'       — registered, oracle recipe documented, reports an explicit SKIP
//   conditions   what the adapter exercises (modes × precisions × batch …)
//   adapter      tools/parity/adapters/<id>.mjs (implemented tiers only)
//   oracle       where the reference comes from and how to regenerate / obtain it
//   knownIssues  diagnosed divergences: [{ condition: substring | [substrings], precision?, within?, reason }].
//                A FAIL they cover is reported as XFAIL (never PASS); see matchesKnownIssue in run.mjs.
//
// Sibling repos live next to this checkout ($PARITY_SIBLINGS_ROOT, default: the parent directory).
// Nothing here is copied into this repo: adapters read fixtures and weights in place.

export const TIERS = ['python-oracle', 'cpu-ref', 'planned'];

const VENDOR = 'web/static/vendor';
const PLUGINS = 'web/src/lib/plugins';
const OPS = 'web/src/lib/protein-ops';
const ENGINE = 'web/src/lib/engine';

const ops = (...names) => names.map((n) => `${OPS}/${n}.ts`);
const eng = (...names) => names.map((n) => `${ENGINE}/${n}.ts`);
// Template-conditioned generators whose contigs/benchmark inputs are seeded by benchmark-sync.
const BENCH = eng('benchmark-sync', 'benchmarks');
const DEVICE = [...eng('webgpu-device'), 'web/src/lib/kernel/webgpu-device.ts'];

const MONO = '$SIBLINGS/denovo-webgpu-models/models';

function model({ id, vendorDir = id, plugin = id, extraPaths = [], sharedPaths = [], ...rest }) {
  return {
    id,
    vendorDir,
    plugin,
    paths: [`${VENDOR}/${vendorDir}/`, `${PLUGINS}/${plugin}/`, `tools/parity/adapters/${id}.mjs`, ...extraPaths],
    sharedPaths,
    adapter: rest.tier === 'planned' ? null : `tools/parity/adapters/${id}.mjs`,
    ...rest,
  };
}

export const MODELS = [
  model({
    id: 'antifold-esmif1',
    tier: 'python-oracle',
    sharedPaths: [...eng('mpnn-spec'), ...DEVICE],
    conditions: { modes: ['esm-if1 inverse folding', 'esm-if1 scoring', 'antifold antibody H/L', 'antibody-antigen complex', 'nanobody', 'autoregressive replay', 'CDR sampler'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: '$SIBLINGS/antifold-esmif1-webgpu/fixtures/oracle_*_{fp32,fp16,int8}.{json,bin}', weights: '$SIBLINGS/antifold-esmif1-webgpu/weights/{antifold,esmif1}', setup: 'python tools/dump_oracle.py in $SIBLINGS/antifold-esmif1-webgpu (venv: .venv)' },
  }),
  model({
    id: 'artios-backbone',
    tier: 'python-oracle',
    sharedPaths: [...ops('kabsch', 'pdb'), ...BENCH, ...DEVICE],
    conditions: { modes: ['unconditional', 'motif', 'ligand', 'motif+ligand'], selfConditioning: ['cold', 'self-conditioned'], precisions: ['fp32', 'fp16', 'int8'], batch: [1, 4], shaderF16: [true, false], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixture + vendor CPU-JS', fixtures: '$SIBLINGS/artios-webgpu/fixtures/backbone/step_oracle.json', weights: '$SIBLINGS/artios-webgpu/.cache/weights/backbone/export/{fp32,fp16,int8}', setup: 'python tools/backbone/export_backbone.py && python tools/backbone/dump_oracle.py in $SIBLINGS/artios-webgpu' },
  }),
  model({
    id: 'artios-potts',
    tier: 'python-oracle',
    sharedPaths: [...ops('pdb'), ...eng('mpnn-spec'), ...DEVICE],
    conditions: { modes: ['standard', 'ligand-conditioned', 'cfg', 'fixed-positions', 'multi-sweep'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixture + vendor CPU-JS', fixtures: '$SIBLINGS/artios-webgpu/fixtures/potts/oracle.json', weights: '$SIBLINGS/artios-webgpu/.cache/weights/potts/export', setup: 'python tools/potts/export_potts.py && python tools/potts/dump_oracle.py in $SIBLINGS/artios-webgpu' },
  }),
  model({
    id: 'boltzgen',
    tier: 'python-oracle',
    sharedPaths: [...ops('kabsch', 'motif-placement', 'pdb'), ...eng('step-policy', 'mpnn-spec'), ...BENCH, ...DEVICE],
    conditions: { modes: ['unconditional', 'binder', 'motif'], checkpoints: ['diverse', 'adherence'], calls: ['run(oracle inputs)', 'generate(plugin call)'], precisions: ['fp32', 'fp16', 'int8'], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: `${MONO}/boltzgen/fixtures/dynamic_oracle_*.json`, weights: `${MONO}/boltzgen/weights (→ /home/ruh/flame archive)`, setup: `python tools/dump_oracle.py in ${MONO}/boltzgen` },
  }),
  model({
    id: 'cg2all',
    tier: 'python-oracle',
    extraPaths: ['tools/cg2all/'],
    sharedPaths: [...ops('kabsch', 'pdb'), ...DEVICE],
    conditions: { modes: ['ca', 'ca-fix'], inputs: ['helix16', 'crambin46', 'twochain'], precisions: ['fp16', 'int8', 'fp32 (SKIP unless exported)'], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixture (reference_forward.py) + exported checkpoints', fixtures: 'web/src/lib/__tests__/fixtures/cg2all-parity.json', weights: '$CG2ALL_WEIGHTS_DIR (default /tmp/cg2all-weights)/{ca,ca-fix}/{fp16,int8}', setup: 'python -I tools/cg2all/export_weights.py --ckpt CalphaBasedModel.ckpt --variant ca --out /tmp/cg2all-weights/ca (see tools/cg2all/README.md)' },
  }),
  model({
    id: 'dyna1',
    tier: 'python-oracle',
    sharedPaths: [...ops('bfactor-paint', 'pdb'), ...eng('dyna1-helpers', 'batch-flow'), ...DEVICE],
    conditions: { modes: ['sequence-only', 'structure encoder (VQ tokens)', 'seq+struct', 'struct-only'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: `${MONO}/dyna1/fixtures/oracle_dyna1{,_struct}.{json,bin}`, weights: `${MONO}/dyna1/weights`, setup: `python tools/dump_oracle.py && python tools/dump_struct_oracle.py in ${MONO}/dyna1` },
  }),
  model({
    id: 'esmc',
    tier: 'python-oracle',
    sharedPaths: [...ops('bfactor-paint', 'pdb'), ...eng('batch-flow'), ...DEVICE],
    conditions: { modes: ['embeddings', 'masked-lm logits', 'fill', 'masked sweep'], inputs: ['tokens packed', 'tokens padding', 'trp_cage', 'ubiquitin'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: '$SIBLINGS/esmc-webgpu/fixtures/oracle_{fp32,fp16,int8}_*.{json,bin}', weights: '$SIBLINGS/esmc-webgpu/weights/esmc-300m', setup: 'python tools/dump_oracle.py in $SIBLINGS/esmc-webgpu (venv: .venv)' },
  }),
  model({
    id: 'evodiff',
    tier: 'python-oracle',
    sharedPaths: [...DEVICE],
    conditions: { modes: ['OA-DM forward logits', 'unconditional generation', 'scaffold/inpaint'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: `${MONO}/evodiff/fixtures/oracle_{fp32,fp16,int8}.json`, weights: `${MONO}/evodiff/weights/oa_dm_38m (→ /home/ruh/flame archive)`, setup: `python tools/dump_oracle.py in ${MONO}/evodiff` },
  }),
  model({
    id: 'foldflow2',
    tier: 'python-oracle',
    sharedPaths: [...ops('kabsch', 'pdb'), ...eng('step-policy'), ...DEVICE],
    conditions: { modes: ['unconditional', 'sequence-conditioned'], calls: ['forward', 'sample T=2/3'], lengths: [32, 64], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: `${MONO}/foldflow2/fixtures/oracle_{fp32,fp16,int8}_L{32,64}.json`, weights: `${MONO}/foldflow2/weights (→ /home/ruh/flame archive)`, setup: `python tools/dump_oracle.py in ${MONO}/foldflow2` },
  }),
  model({
    id: 'frameflow',
    tier: 'python-oracle',
    sharedPaths: [...ops('kabsch', 'pdb'), ...eng('step-policy'), ...DEVICE],
    conditions: { modes: ['unconditional', 'motif'], selfConditioning: [false, true], calls: ['forward', 'sample'], lengths: [32, 64], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: `${MONO}/frameflow/fixtures/{fp32,fp16,int8}_*.json`, weights: `${MONO}/frameflow/weights (→ /home/ruh/flame archive)`, setup: `python tools/dump_oracle.py && python tools/dump_motif_oracle.py in ${MONO}/frameflow` },
  }),
  model({
    id: 'genie2',
    tier: 'python-oracle',
    sharedPaths: [...ops('kabsch', 'motif-placement', 'pdb'), ...eng('step-policy'), ...BENCH, ...DEVICE],
    conditions: { modes: ['unconditional', 'single motif', 'multi motif'], lengths: [24, 48], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: `${MONO}/genie2/fixtures/oracle_{fp32,fp16,int8}.json`, weights: `${MONO}/genie2/weights (→ /home/ruh/flame archive)`, setup: `python tools/dump_oracle.py in ${MONO}/genie2` },
  }),
  model({
    id: 'genie3',
    tier: 'python-oracle',
    sharedPaths: [...ops('hetatm-policy', 'kabsch', 'pdb'), ...eng('conditioning'), ...BENCH],
    conditions: { modes: ['unconditional', 'motif (calpha / atom14)', 'sidechain', 'target (calpha / atom14)', 'multichain'], predictSequence: [true, false], half: [true, false], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: '$SIBLINGS/genie3-webgpu/fixtures/{oracle_l16.{json,bin},conditioning/}', weights: '$SIBLINGS/genie3-webgpu/weights/{fp32,fp16,int8}', setup: '.venv/bin/python tools/dump_oracle.py && .venv/bin/python tools/dump_conditioning_oracles.py in $SIBLINGS/genie3-webgpu' },
    knownIssues: [
      { condition: ['motif_atom14', 'generate', '· xl ·', 'half=off'], precision: 'fp32', within: { maxAbs: 5e-4, relRMS: 1e-4 }, reason: 'fp32 3-step generate coords: maxAbs 2.3e-4 Å against the 1e-4 single-step bound; relRMS (2.9e-5) is within bound' },
      { condition: ['target_atom14', 'half=off'], precision: 'fp32', within: { maxAbs: 2e-4, relRMS: 1e-4 }, reason: 'fp32 maxAbs 1.04e-4 against the 1e-4 bound validated on L16 unconditional; relRMS within bound' },
      { condition: ['logits', 'half=on'], precision: 'fp32', within: { relRMS: 2e-3, top1Match: 1 }, reason: 'f16-rounded weights: logits relRMS 1.1–1.6e-3 on conditioned fixtures against the 1e-3 bound validated on L16 unconditional only; argmax identical' },
      { condition: 'logits', precision: 'fp16', within: { relRMS: 2e-3, top1Match: 1 }, reason: 'fp16 bundle (what the plugin ships): logits relRMS 1.0–1.5e-3 on conditioned / multichain fixtures against the 1e-3 L16 bound; argmax identical' },
      { condition: ['multichain', 'generate', 'logits'], precision: 'int8', within: { relRMS: 0.1 }, reason: 'int8 multichain generate logits relRMS 8.6e-2 against the 5e-2 bound, top1Match 0.83 (int8 is not the shipped precision)' },
    ],
  }),
  model({
    id: 'gnina',
    tier: 'python-oracle',
    sharedPaths: [...ops('gnina-prep', 'bfactor-paint', 'pdb'), ...DEVICE],
    conditions: { modes: ['atom-density grid', 'CNN score / affinity / VS', 'native vs decoy separation', 'Vina terms (SKIP: no independent reference)'], complexes: ['10gs', '184l'], precisions: ['fp32', 'fp16', 'int8'], references: ['pytorch'] },
    oracle: { kind: 'frozen gnina (C++/PyTorch) fixtures', fixtures: `${MONO}/gnina/{fixtures/oracle_scores.json,.cache/fixtures/*_{native,decoy}.json}`, weights: `${MONO}/gnina/weights/default (→ /home/ruh/flame archive)`, setup: `python tools/dump_oracle.py in ${MONO}/gnina` },
  }),
  model({
    id: 'la-proteina',
    tier: 'python-oracle',
    sharedPaths: [...ops('kabsch', 'pdb'), ...eng('step-policy'), ...DEVICE],
    conditions: { modes: ['unconditional', 'AE3 encode→decode', 'motif indexed (all-atom / tip atoms)', 'motif unindexed (all-atom / tip atoms)'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: `${MONO}/la-proteina/fixtures/{oracles,extended_oracles,long_oracles}.json`, weights: `${MONO}/la-proteina/weights (→ /home/ruh/flame archive)`, setup: `python tools/dump_oracle.py && python tools/dump_motif_oracle.py in ${MONO}/la-proteina` },
  }),
  model({
    id: 'lasermpnn',
    tier: 'python-oracle',
    sharedPaths: [...ops('kabsch', 'pdb'), ...eng('mpnn-spec'), ...DEVICE],
    conditions: { modes: ['sequence design', 'ligand-conditioned', 'sidechain packing'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: '$SIBLINGS/lasermpnn-webgpu/fixtures/oracle_lasermpnn{,_fp16}.{json,bin} + /tmp/parity-oracles/lasermpnn/oracle_lasermpnn_int8.{json,bin} (tools/parity/oracles/dump_lasermpnn_int8.py)', weights: '$SIBLINGS/lasermpnn-webgpu/weights/{fp32,fp16,int8}', setup: 'python tools/dump_oracle.py in $SIBLINGS/lasermpnn-webgpu (venv: .venv)' },
  }),
  model({
    id: 'ligandmpnn',
    tier: 'python-oracle',
    sharedPaths: [...ops('pdb'), ...eng('mpnn-spec'), ...DEVICE],
    conditions: { modes: ['protein-only', 'ligand-conditioned', 'small-molecule', 'fixed-positions'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: '$SIBLINGS/ligandmpnn-webgpu/fixtures/oracle_{ligandmpnn,precisions,small_molecule}.{json,bin}', weights: '$SIBLINGS/ligandmpnn-webgpu/weights', setup: 'python tools/dump_oracle.py in $SIBLINGS/ligandmpnn-webgpu (venv: .venv)' },
  }),
  model({
    id: 'localfold',
    plugin: 'localfold-af2',
    tier: 'cpu-ref',
    // The vendor directory is gitignored and recreated by tools/sync-upstream.mjs, so the pin is the trigger.
    extraPaths: ['upstream.lock.json', 'tools/sync-upstream.mjs'],
    sharedPaths: [...ops('ipsae', 'kabsch', 'pdb'), ...eng('conditioning', 'localfold-esmfold2', 'localfold-msa', 'localfold-template')],
    conditions: { modes: ['esmfold2 language model (ESM-C 600M tower): monomer, 2-chain complex'], skipped: ['af2 (single-seq / MSA / template)', 'esmfold2 full fold', 'af3-family'], precisions: ['int3 tower (upstream packed)'], shaderF16: [true, false], references: ['cpu-js'] },
    oracle: { kind: 'vendor CPU-JS reference (localfold/cpu/esmc)', fixtures: '~/.cache/localfold/{model,model-esmfold2-int5,…}', weights: '~/.cache/localfold', setup: 'upstream sokrypton/localfold ships webgpu/testing/*; wire webgpu vs cpu/ on the cached model packs' },
  }),
  model({
    id: 'proteina',
    tier: 'python-oracle',
    sharedPaths: [...ops('kabsch', 'pdb'), ...eng('step-policy'), ...DEVICE],
    conditions: { modes: ['unconditional', 'fold-conditioned + self-cond', 'sampler schedules', 'sampler trajectory'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: `${MONO}/proteina/fixtures/{oracle_{fp32,fp16,int8},sampler}.json`, weights: `${MONO}/proteina/weights (→ /home/ruh/flame archive)`, setup: `python tools/dump_oracle.py && python tools/dump_sampler.py in ${MONO}/proteina` },
    knownIssues: [
      { condition: 'sampler trajectory · L64 3 steps uniform sc self-cond · shader-f16 on', precision: 'fp32', within: { relRMS: 1e-3 }, reason: 'free-running self-conditioning: one Cα distance straddles a distogram bin edge, so the binned feature flips (relRMS 2.7e-4 vs 1e-4); the teacher-forced row for the same case passes at 4e-7' },
    ],
  }),
  model({
    id: 'proton-pottsmpnn',
    tier: 'python-oracle',
    sharedPaths: [...ops('pdb'), ...eng('mpnn-spec'), ...DEVICE],
    conditions: { modes: ['potts tables (h, J)', 'energies', 'block descent'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixture + vendor CPU-JS', fixtures: '$SIBLINGS/proton-pottsmpnn-webgpu/fixtures/oracle.json', weights: '$SIBLINGS/proton-pottsmpnn-webgpu/.cache/weights', setup: 'python tools/dump_oracle.py in $SIBLINGS/proton-pottsmpnn-webgpu' },
  }),
  model({
    id: 'protpardelle',
    tier: 'python-oracle',
    sharedPaths: [...ops('kabsch', 'motif-placement', 'pdb'), ...eng('conditioning', 'step-policy'), ...BENCH, ...DEVICE],
    conditions: { modes: ['denoiser (backbone / all-atom)', 'sampler presets', 'mini-MPNN'], schedules: ['upstream', 'plugin default'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: `${MONO}/protpardelle/fixtures/oracle_*.{json,bin}`, weights: '$SIBLINGS/protpardelle-webgpu/weights', setup: `python tools/dump_oracle.py in ${MONO}/protpardelle` },
    knownIssues: [
      // web/static/vendor/protpardelle/shared/sampler.js prepareMotif masks absent motif atoms (present > 0.5)
      // out of lossMask / crop since 60ec7e9; the frozen PyTorch oracles predate that and keep them in.
      ...['sampling_allatom_recon_rep_s1', 'sampling_sidechain_conditional_allatom_recon_rep', 'control_cubic', 'control_stage2_translation'].map((preset) => ({
        condition: ['sampler', preset],
        reason: 'all-atom reconstruction guidance diverges from the upstream PyTorch oracle by design since 60ec7e9 (absent motif atoms masked out of the guidance loss); the oracle needs regenerating against a reference with the same masking',
      })),
    ],
  }),
  model({
    id: 'pulchra',
    tier: 'python-oracle',
    extraPaths: ['tools/pack-pulchra-tables.mjs'],
    sharedPaths: [...ops('kabsch', 'pdb')],
    conditions: { modes: ['backbone reconstruction', 'side-chain rebuild', 'full pipeline'], inputs: ['1L2Y', '1UBQ', '4INS', '7RSA', '2LZM'], precisions: ['fp64 (CPU JS)'], references: ['reference-c', 'frozen-js-pin'] },
    oracle: { kind: 'reference PULCHRA 3.06 C binary output', fixtures: 'web/src/lib/__tests__/fixtures (reference-C outputs + frozen JS digests shared with pulchra.test.ts)', setup: 'build pulchra 3.06 and run `pulchra -c -e` on the fixture Cα traces' },
  }),
  model({
    id: 'rfd3',
    tier: 'python-oracle',
    sharedPaths: [...ops('kabsch', 'pdb'), ...eng('conditioning', 'step-policy'), ...BENCH, ...DEVICE],
    conditions: { modes: ['unconditional', 'cyclic', 'motif (indexed / unindexed / triad / fixed-backbone / sequence-redesign)', 'partial diffusion', 'ligand', 'dna', 'rna', 'binder hotspot', 'multichain', 'symmetry'], stages: ['featurizer', 'initializer', 'denoiser', 'sampler trajectory', 'neighbours'], precisions: ['fp32', 'fp16', 'int8'], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: `${MONO}/rfd3/fixtures/{oracle,oracle-pass2}/`, weights: `${MONO}/rfd3/weights (→ /home/ruh/flame archive)`, setup: `python tools/generate_oracle.py in ${MONO}/rfd3` },
  }),
  model({
    id: 'rfd4-proteina',
    tier: 'cpu-ref',
    // The vendor directory is gitignored and recreated by tools/sync-upstream.mjs, so the pin is the trigger.
    extraPaths: ['upstream.lock.json', 'tools/sync-upstream.mjs'],
    sharedPaths: [...ops('kabsch', 'pdb'), ...eng('conditioning', 'step-policy'), ...BENCH],
    conditions: { modes: ['unconditional', 'motif (indexed)', 'motif (unindexed)', 'binder', 'partial-diffusion', 'multi-design reuse'], stages: ['trunk', 'decoder', 'encoder', 'generate'], precisions: ['int8 (upstream packed)'], shaderF16: [true, false], subgroups: ['native (plugin path)', 'forced xor'], references: ['cpu-js'] },
    oracle: { kind: 'vendor CPU-JS reference (cpu/rfd4p/reference.js)', fixtures: '~/.cache/localfold/model-rfd4p-int8 + template CIFs from an upstream checkout at /tmp/rfd4-proteina-webgpu/web/examples', weights: '~/.cache/localfold/model-rfd4p-int8', setup: 'upstream sokrypton/rfd4-proteina-webgpu; compare webgpu/rfd4p vs cpu/rfd4p/reference.js on the cached int8 pack' },
    knownIssues: [
      { condition: ['partial-diffusion', 'decoder', 'coords (nm)'], reason: 'partial-diffusion decoder coords relRMS 3.1e-2 against 5e-3 in every device variant, including forced xor; not root-caused' },
      { condition: ['partial-diffusion', 'generate', 'forced subgroup xor'], reason: 'downstream of the partial-diffusion decoder divergence above' },
      // Vendor code is synced from upstream (tools/sync-upstream.mjs) and is not patched here.
      ...['trunk 3 recycles', 'generate 6 steps', 'multi-design reuse'].flatMap((stage) => ['shader-f16 on', 'shader-f16 off'].map((variant) => ({
        condition: [stage, variant],
        reason: 'native subgroupMax Cα-distance binning (webgpu/rfd4p/engine.js pairToBiasSource) picks wrong bins on NVIDIA GB10 (subgroup size 32): designs land 3–6.6 Å from the CPU reference; the forced-xor variant of the same case passes',
      }))),
    ],
  }),
  model({
    id: 'rfdiffusion',
    tier: 'python-oracle',
    sharedPaths: [...ops('kabsch', 'motif-placement', 'pdb'), ...eng('step-policy'), ...BENCH, ...DEVICE],
    conditions: { modes: ['unconditional', 'self-conditioned', 'motif', 'symmetric C3'], stages: ['denoiser', 'sampler trajectory'], lengths: [24, 64], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: `${MONO}/rfdiffusion/fixtures/oracle_{fp32,fp16,int8}_*.json`, weights: `${MONO}/rfdiffusion/weights/base (→ /home/ruh/flame archive)`, setup: `python tools/dump_oracle.py in ${MONO}/rfdiffusion` },
  }),
  model({
    id: 'sid-protein',
    tier: 'python-oracle',
    sharedPaths: [...ops('kabsch', 'pdb'), ...eng('step-policy'), ...DEVICE],
    conditions: { modes: ['unconditional', 'CATH-conditioned'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: `${MONO}/sid-protein/fixtures/oracle_{fp32,fp16,int8}.json`, weights: `${MONO}/sid-protein/weights (→ /home/ruh/flame archive)`, setup: `python tools/dump_oracle.py in ${MONO}/sid-protein` },
  }),
  model({
    id: 'thermompnn',
    tier: 'python-oracle',
    sharedPaths: [...ops('bfactor-paint', 'pdb'), ...DEVICE],
    conditions: { modes: ['monomer', 'multichain', 'chain-selection', 'residue edge cases', 'medium', 'full-length'], precisions: ['fp32', 'fp16', 'int8'], kernels: ['f32', 'f16'], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixtures', fixtures: '$SIBLINGS/thermompnn-webgpu/fixtures/oracle_*_{fp32,fp16,int8}.{json,bin}', weights: '$SIBLINGS/thermompnn-webgpu/weights/default', setup: 'python tools/dump_oracle.py in $SIBLINGS/thermompnn-webgpu (venv: .venv)' },
  }),
];

export const MODEL_IDS = MODELS.map((m) => m.id);
export const getModel = (id) => MODELS.find((m) => m.id === id) ?? null;

/** Vendor directories that are deliberately not models. */
export const NON_MODEL_VENDOR_DIRS = ['ort'];

/** "modes: a, b · precisions: fp32, fp16" */
export function describeConditions(conditions) {
  if (!conditions) return '—';
  if (Array.isArray(conditions)) return conditions.join(', ');
  return Object.entries(conditions).map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(', ') : v}`).join(' · ');
}
