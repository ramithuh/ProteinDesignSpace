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
    oracle: { kind: 'frozen PyTorch fixtures (FP32 weights) + same-weights PyTorch dumps for the fp16 / int8 bundles and half=on', fixtures: '$SIBLINGS/genie3-webgpu/fixtures/{oracle_l16.{json,bin},conditioning/} + /tmp/parity-oracles/genie3/{fp16,int8,fp32-half,int8-half}/ (tools/parity/oracles/dump_genie3_quantized.py)', weights: '$SIBLINGS/genie3-webgpu/weights/{fp32,fp16,int8}', setup: '.venv/bin/python tools/dump_oracle.py && .venv/bin/python tools/dump_conditioning_oracles.py in $SIBLINGS/genie3-webgpu; then .venv/bin/python -I <this repo>/tools/parity/oracles/dump_genie3_quantized.py . /tmp/parity-oracles/genie3' },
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
    conditions: { modes: ['denoiser (backbone / all-atom)', 'sampler presets', 'motif atoms (upstream / masked × complete / truncated motif)', 'mini-MPNN'], schedules: ['upstream', 'plugin default'], precisions: ['fp32', 'fp16', 'int8'], shaderF16: [true, false], references: ['pytorch'] },
    oracle: { kind: 'frozen PyTorch fixtures + absent-motif-atom sampler dumps', fixtures: `${MONO}/protpardelle/fixtures/oracle_*.{json,bin} + /tmp/parity-oracles/protpardelle/{upstream-partial,masked-full,masked-partial}/ (tools/parity/oracles/dump_protpardelle_motif_atoms.py)`, weights: '$SIBLINGS/protpardelle-webgpu/weights', setup: `python tools/dump_oracle.py in ${MONO}/protpardelle; then .venv/bin/python -I <this repo>/tools/parity/oracles/dump_protpardelle_motif_atoms.py . /tmp/parity-oracles/protpardelle in $SIBLINGS/protpardelle-webgpu` },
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
    vendorDir: 'localfold',
    tier: 'cpu-ref',
    // The vendor directory is gitignored and recreated by tools/sync-upstream.mjs, so the pin is the trigger.
    extraPaths: ['upstream.lock.json', 'tools/sync-upstream.mjs'],
    sharedPaths: [...ops('kabsch', 'pdb'), ...eng('conditioning', 'step-policy'), ...BENCH],
    conditions: { modes: ['unconditional', 'motif (indexed)', 'motif (unindexed)', 'binder', 'partial-diffusion', 'multi-design reuse'], stages: ['trunk', 'decoder', 'encoder', 'generate'], precisions: ['int8 (upstream packed)'], shaderF16: [true, false], references: ['cpu-js'] },
    oracle: { kind: 'vendor CPU-JS reference (cpu/rfd4p/reference.js)', fixtures: '~/.cache/localfold/model-rfd4p-int8 + vendored template CIFs in web/static/vendor/localfold/shared/rfd4p/examples', weights: '~/.cache/localfold/model-rfd4p-int8', setup: 'upstream sokrypton/colabfold-js; compare webgpu/rfd4p vs cpu/rfd4p/reference.js on the cached int8 pack' },
    knownIssues: [
      // Vendor code is synced from upstream (tools/sync-upstream.mjs) and is not patched here.
      {
        condition: ['partial-diffusion', 'decoder', 'sequence from decoder head', 'coords (nm)'],
        within: { relRMS: 0.05, maxAbs: 0.1 },
        reason: 'FP16 attention logits in the subgroup-matrix path (webgpu/rfd4p/blocks.js TokenBlocks.layer, qk GEMM cF16): decoder layer 3 logits reach |898|, where f16 resolves 0.5, and a 0.11-apart tie (840.34 vs 840.23) flips for one token. shader-f16 off passes (2.7e-4); without chromium-experimental-subgroup-matrix it is 2.4e-3',
      },
      {
        condition: ['partial-diffusion', 'generate', 'shader-f16 on'],
        within: { rmsdA: 2.5, residueTypeDiff: 1, atomMaskDiff: 11 },
        reason: 'FP16 trajectory drift (final latents relRMS 1.8e-2, 1.8e-3 with shader-f16 off, which passes) flips one near-tied residue type (res 6: GPU logits 4.719 vs 4.670); the other 15 residues are 0.11 Å from the CPU reference',
      },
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
  model({
    id: 'admet-ai',
    tier: 'planned',
    sharedPaths: [],
    conditions: { modes: ['41-endpoint Chemprop v2 D-MPNN'], precisions: ['fp32', 'fp16', 'int8'], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixtures (sibling repo)', fixtures: '$SIBLINGS/admet-ai-webgpu/fixtures/', weights: '$SIBLINGS/admet-ai-webgpu/weights/admet-ai', setup: 'run sibling repo parity suite in $SIBLINGS/admet-ai-webgpu' },
  }),
  model({
    id: 'aimnet2',
    tier: 'planned',
    sharedPaths: [],
    conditions: { modes: ['relax (L-BFGS/FIRE)', 'evaluate (4x wB97M-D3 ensemble)'], precisions: ['fp32'], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixtures (monorepo/sibling)', fixtures: `${MONO}/aimnet2/test/fixtures/oracle.json`, weights: '$SIBLINGS/aimnet2-webgpu/weights', setup: 'run flock /tmp/denovo-webgpu-gpu.lock npm test in $SIBLINGS/aimnet2-webgpu' },
  }),
  model({
    id: 'idpfold2',
    tier: 'planned',
    sharedPaths: [...ops('kabsch', 'pdb')],
    conditions: { modes: ['monomer (abeta40)', 'multimer (homodimer, 4mvl)', '200-step Euler ODE'], precisions: ['int8'], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixtures (monorepo/sibling)', fixtures: `${MONO}/idpfold2/test/fixtures/index.meta.json`, weights: '$SIBLINGS/idpfold2-webgpu/weights', setup: 'run flock /tmp/denovo-webgpu-gpu.lock npm test && node test/browser/run-chromium.mjs in $SIBLINGS/idpfold2-webgpu' },
  }),
  model({
    id: 'stab-ddg',
    tier: 'planned',
    sharedPaths: [...ops('bfactor-paint', 'pdb')],
    conditions: { modes: ['binding (stabddg)', 'stability (stability_finetuned)'], precisions: ['fp32', 'fp16', 'int8'], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixtures (sibling repo)', fixtures: '$SIBLINGS/stab-ddg-webgpu/fixtures/', weights: '$SIBLINGS/stab-ddg-webgpu/weights', setup: 'run sibling repo parity suite in $SIBLINGS/stab-ddg-webgpu' },
  }),
  model({
    id: 'palm',
    tier: 'planned',
    sharedPaths: [...ops('bfactor-paint', 'pdb')],
    conditions: { modes: ['PALM', 'PALM_NNK', 'PALM_NNK_OH'], precisions: ['fp16', 'int8'], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixtures (sibling repo)', fixtures: '$SIBLINGS/palm-webgpu/fixtures/', weights: '$SIBLINGS/palm-webgpu/weights', setup: 'run sibling repo parity suite in $SIBLINGS/palm-webgpu' },
  }),
  model({
    id: 'ablang2',
    tier: 'planned',
    sharedPaths: [...ops('bfactor-paint', 'pdb')],
    conditions: { modes: ['ablang2-paired', 'tcrlang-paired', 'cdr_llr', 'restore', 'confidence', 'pll', 'seqcoding', 'rescoding'], precisions: ['int8', 'fp16'], references: ['pytorch', 'cpu-js'] },
    oracle: { kind: 'frozen PyTorch fixtures (sibling repo)', fixtures: '$SIBLINGS/ablang2-webgpu/fixtures/', weights: '$SIBLINGS/ablang2-webgpu/weights', setup: 'run sibling repo parity suite in $SIBLINGS/ablang2-webgpu' },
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
