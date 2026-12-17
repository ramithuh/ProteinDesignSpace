// Scientific Model Card & Precision/Parity Disclosure registry for denovo.run.
// Every numerical parity value, bundle size, commit SHA, and HF revision below is sourced
// directly from measured repository artifacts and upstream manifests — never estimated or fabricated.

import { LOCALFOLD_MODEL_OPTIONS, MPNN_VARIANT_OPTIONS } from './registry';
import { getActivePluginRegistry } from '$lib/kernel/active-registry';
import { getModelStepPolicy, type ModelSamplingEnvelope } from './step-policy';

export interface ParityMeasurement {
  /** Measured quantity and comparison basis (e.g. "WebGPU ΔΔG relRMS vs PyTorch FP32"). */
  metric: string;
  /** Exact recorded numerical value or honest upstream-port disclosure string. */
  value: string;
  /** Optional recorded maximum absolute difference (maxAbsDiff). */
  maxAbsDiff?: string;
  /** Exact fixture, sequence length, and test scope for the measurement. */
  scope: string;
  /** Optional hardware / browser backend where parity was measured. */
  hardware?: string;
}

export interface PrecisionTierSpec {
  id: string;
  label: string;
  quantizationDetail: string;
  approxSizeMB: number;
  parityVsPytorchFp32: ParityMeasurement | null;
  latencyHint?: string;
  caveat?: string;
}

export interface ModelCardSpec {
  id: string;
  adapterId?: string;
  displayName: string;
  status: 'live' | 'weights-hosted';
  activePrecisionId: string;
  precisions: PrecisionTierSpec[];
  upstreamRepo: string;
  upstreamCommit?: string;
  weightsRepo?: string;
  weightsRevision?: string;
  paperUrl?: string;
  license: string;
  citation: string;
  limitations: string[];
  /** Model-Card-backed per-model sampling step operating envelope (populated for step-configurable generators). */
  samplingEnvelope?: ModelSamplingEnvelope;
}

export const HOSTED_PORT_CARD_IDS = [
  'thermompnn-webgpu',
  'ligandmpnn-webgpu',
  'lasermpnn-webgpu',
  'antifold-esmif1-webgpu',
  'esmc-webgpu',
  'protpardelle-webgpu',
  'rfdiffusion-webgpu',
  'rfd3-webgpu',
  'boltzgen-webgpu',
  'evodiff-webgpu',
  'dyna1-webgpu',
  'la-proteina-webgpu',
  'proteina-webgpu',
  'sid-protein-webgpu',
  'genie2-webgpu',
  'frameflow-webgpu',
  'foldflow2-webgpu',
  'gnina-webgpu',
] as const;

interface LocalFoldCheckpointMeta {
  weightsRevision: string;
  weightsRepo?: string;
  quantizationDetail: string;
  familyNote: string;
  citation: string;
  paperUrl?: string;
  parityVsPytorchFp32?: ParityMeasurement;
  clearCaveat?: boolean;
}

const AF2_MONOMER_CITATION =
  'Jumper, J. et al. (2021) "Highly accurate protein structure prediction with AlphaFold", Nature 596, 583–589. WebGPU runtime: Ovchinnikov, S. (sokrypton/localfold).';
const AF2_MONOMER_PAPER = 'https://www.nature.com/articles/s41586-021-03819-2';
const AF2_MULTIMER_CITATION =
  'Evans, R. et al. (2022) "Protein complex prediction with AlphaFold-Multimer", bioRxiv. WebGPU runtime: Ovchinnikov, S. (sokrypton/localfold).';
const AF2_MULTIMER_PAPER = 'https://www.biorxiv.org/content/10.1101/2021.10.04.463034v2';

const LOCALFOLD_CHECKPOINT_META: Record<string, LocalFoldCheckpointMeta> = {
  monomer: {
    weightsRevision: '8a8aa55554b7',
    quantizationDetail: '5-bit (INT5) quantized AlphaFold2 Model 1 (pTM) weights (~97 MB)',
    familyNote:
      'AF2 Monomer Model 1 (CC-BY-4.0): protein-only monomer predictor with template embedder; multi-chain ipTM from monomer weights is an approximation.',
    citation: AF2_MONOMER_CITATION,
    paperUrl: AF2_MONOMER_PAPER,
  },
  'monomer-2': {
    weightsRevision: '8a8aa55554b7',
    quantizationDetail: 'INT5 base Model 1 + ~43 MB delta bundle (~140 MB combined; within 0.01 Å of standalone on 5CAJ)',
    familyNote:
      'AF2 Monomer Model 2 (CC-BY-4.0): loaded as a delta on Model 1; protein-only monomer predictor.',
    citation: AF2_MONOMER_CITATION,
    paperUrl: AF2_MONOMER_PAPER,
  },
  'monomer-3': {
    weightsRevision: '8a8aa55554b7',
    quantizationDetail: 'INT5 base Model 1 + ~43 MB template-free delta bundle (~140 MB combined)',
    familyNote:
      'AF2 Monomer Model 3 (CC-BY-4.0): template-free checkpoint (67 template embedder tensors absent); protein-only.',
    citation: AF2_MONOMER_CITATION,
    paperUrl: AF2_MONOMER_PAPER,
  },
  'monomer-4': {
    weightsRevision: '8a8aa55554b7',
    quantizationDetail: 'INT5 base Model 1 + ~43 MB template-free delta bundle (~140 MB combined)',
    familyNote:
      'AF2 Monomer Model 4 (CC-BY-4.0): template-free checkpoint; LocalFold avoids 2-bit deltas because they cost ~24 pLDDT points in single-sequence mode.',
    citation: AF2_MONOMER_CITATION,
    paperUrl: AF2_MONOMER_PAPER,
  },
  'monomer-5': {
    weightsRevision: '8a8aa55554b7',
    quantizationDetail: 'INT5 base Model 1 + ~43 MB template-free delta bundle (~140 MB combined)',
    familyNote:
      'AF2 Monomer Model 5 (CC-BY-4.0): template-free checkpoint; protein-only monomer predictor.',
    citation: AF2_MONOMER_CITATION,
    paperUrl: AF2_MONOMER_PAPER,
  },
  multimer: {
    weightsRevision: 'b61b5a3ed564',
    quantizationDetail: '5-bit (INT5) quantized AlphaFold2-Multimer v3 Model 1 weights (~74 MB)',
    familyNote:
      'AF2-Multimer v3 Model 1 (CC-BY-4.0): native protein-protein complex predictor (ipTM + chain-pair pTM); protein chains only (no ligands or nucleic acids).',
    citation: AF2_MULTIMER_CITATION,
    paperUrl: AF2_MULTIMER_PAPER,
  },
  'multimer-2': {
    weightsRevision: 'e960ea140c77',
    quantizationDetail: 'INT5 Multimer Model 1 + ~44 MB delta bundle (~118 MB combined)',
    familyNote:
      'AF2-Multimer v3 Model 2 (CC-BY-4.0): protein complex predictor loaded as a delta on Multimer Model 1; no ligand or nucleic acid support.',
    citation: AF2_MULTIMER_CITATION,
    paperUrl: AF2_MULTIMER_PAPER,
  },
  'multimer-3': {
    weightsRevision: 'e960ea140c77',
    quantizationDetail: 'INT5 Multimer Model 1 + ~44 MB delta bundle (~118 MB combined)',
    familyNote:
      'AF2-Multimer v3 Model 3 (CC-BY-4.0): protein complex predictor loaded as a delta on Multimer Model 1; no ligand or nucleic acid support.',
    citation: AF2_MULTIMER_CITATION,
    paperUrl: AF2_MULTIMER_PAPER,
  },
  'multimer-4': {
    weightsRevision: 'e960ea140c77',
    quantizationDetail: 'INT5 Multimer Model 1 + ~44 MB delta bundle (~118 MB combined)',
    familyNote:
      'AF2-Multimer v3 Model 4 (CC-BY-4.0): protein complex predictor loaded as a delta on Multimer Model 1; no ligand or nucleic acid support.',
    citation: AF2_MULTIMER_CITATION,
    paperUrl: AF2_MULTIMER_PAPER,
  },
  'multimer-5': {
    weightsRevision: 'e960ea140c77',
    quantizationDetail: 'INT5 Multimer Model 1 + ~44 MB delta bundle (~118 MB combined)',
    familyNote:
      'AF2-Multimer v3 Model 5 (CC-BY-4.0): protein complex predictor loaded as a delta on Multimer Model 1; no ligand or nucleic acid support.',
    citation: AF2_MULTIMER_CITATION,
    paperUrl: AF2_MULTIMER_PAPER,
  },
  rosettafold3: {
    weightsRevision: '5e5d29485700',
    quantizationDetail: '446 tensors at INT5 across 16 shards (~266 MB); AF3-class diffusion trunk + confidence head',
    familyNote:
      'RoseTTAFold3 / RF3 (BSD-3-Clause, Baker Lab / RosettaCommons): all-atom AF3-class diffusion supporting proteins, DNA, RNA, and CCD ligands (upstream 6MRR check: 1.68 Å RMSD, TM 0.911, pLDDT 81.5).',
    citation:
      'Corley, N. et al. (2025) "Accelerating biomolecular modeling with atomistic RoseTTAFold3", Baker Lab / RosettaCommons. WebGPU runtime: Ovchinnikov, S. (sokrypton/localfold).',
  },
  boltz2: {
    weightsRevision: '651a25ba8a57',
    quantizationDetail: '442 tensors at INT5 across 8 shards (~364 MB); 384-ch trunk, 768-ch diffusion conditioning, 8-block confidence head',
    familyNote:
      'Boltz-2 (MIT): all-atom AF3-class diffusion supporting proteins, DNA, RNA, and CCD ligands with an 8-block confidence head.',
    citation:
      'Passaro, S. et al. (2025) "Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction", bioRxiv. WebGPU runtime: Ovchinnikov, S. (sokrypton/localfold).',
    paperUrl: 'https://www.biorxiv.org/content/10.1101/2025.06.14.659707v1',
  },
  openbind0: {
    weightsRevision: '71ece3571b80',
    quantizationDetail: 'INT5 quantized OpenBind-0 (OpenFold3 v0.5.0) AF3-class weights (~265 MB)',
    familyNote:
      'OpenBind-0 / OpenFold3 v0.5.0 (Apache-2.0): permissive all-atom AF3-class predictor (protein, DNA, RNA, CCD ligands) without AlphaFold 3 non-commercial restrictions.',
    citation:
      'OpenFold Consortium (2025) "OpenFold3 / OpenBind-0 (v0.5.0)", Apache-2.0. WebGPU runtime: Ovchinnikov, S. (sokrypton/localfold).',
  },
  protenix2: {
    weightsRevision: '068c905dfb0f',
    quantizationDetail: '404 tensors at INT5 across 8 shards (~334 MB); concatenated template pair projection',
    familyNote:
      'Protenix-v2 (Apache-2.0, ByteDance): all-atom AF3-class diffusion supporting proteins, nucleic acids, and CCD ligands.',
    citation:
      'ByteDance AML AI4Science Team (2025) "Protenix: Advancing Structure Prediction Through a Comprehensive AlphaFold3 Reproduction", bioRxiv. WebGPU runtime: Ovchinnikov, S. (sokrypton/localfold).',
    paperUrl: 'https://doi.org/10.1101/2025.01.08.631967',
  },
  opendde: {
    weightsRevision: '068c905dfb0f',
    quantizationDetail: '481 tensors (655.8M params) at INT5 across 12 shards (~473 MB); residue trunk + backbone/sidechain diffusion tokens',
    familyNote:
      'OpenDDE (Apache-2.0, Aureka Research): independent AF3-class implementation with two token spaces (upstream 6MRR check: 1.68 Å RMSD, TM 0.865).',
    citation:
      'Aureka Research (2026) "OpenDDE", Apache-2.0. WebGPU runtime: Ovchinnikov, S. (sokrypton/localfold).',
  },
  mol1: {
    weightsRevision: '32ffc3c1e4fb',
    quantizationDetail: '441 tensors at INT5 group-32 across 32 shards (~510 MB); trunk single transition2 retained in FP32 to prevent pLDDT collapse',
    familyNote:
      'Mol-1 (Apache-2.0, Molence Bio): 448-channel pair AF3-class model with 8 PairMixer blocks; keeps trunk single transition2 in FP32 for confidence calibration.',
    citation:
      'Molence Bio (2026) "Mol-1", Apache-2.0. WebGPU runtime: Ovchinnikov, S. (sokrypton/localfold).',
  },
  nucleo1: {
    weightsRevision: '6afda3104a49',
    weightsRepo: 'https://huggingface.co/ramithuh/nucleo1-webgpu',
    quantizationDetail: '484 tensors (293 INT5 group-32 + 191 FP32 norms/biases/conditioning) across 16 shards (~278.0 MiB) hosted at ramithuh/nucleo1-webgpu (model-nucleo1-cond-int5)',
    familyNote:
      "Nucleo nucleo_post_casp v1.0.3 (Apache-2.0, Stanford Das Lab / HHMI Janelia / NVIDIA; Protenix v1.0.0 backbone by ByteDance): RNA & RNA–protein/DNA/ligand 3D co-folding with US-align RNA ptm_rna confidence, ContactMapModule dot-bracket secondary structure (incl. pseudoknots), and RnaTemplateEmbedder RNA C1' 3D templates.",
    citation:
      'Joshi, C. K., Porebski, P. J., Lee, Y., Zouinkhi, M., Anand, R., Gao, S. M., ..., & Das, R. (2026) "Improved global accuracy in RNA structure prediction with Nucleo", bioRxiv (doi:10.64898/2026.12.07.771142). Builds on Protenix (ByteDance) & LocalFold WebGPU runtime (Ovchinnikov, S.).',
    paperUrl: 'https://www.biorxiv.org/content/10.64898/2026.12.07.771142v1',
    parityVsPytorchFp32: {
      metric: 'WebGPU FP32 & INT5-g32 vs PyTorch FP32 (nucleo_post_casp.pt)',
      value: "4.18e-2 INT5-g32 trunk relRMS (FP32 seams 1e-8–8.8e-6; 14/14 WC pairs, C1' lDDT 0.926–0.996)",
      scope: "4 core + 6 conditioning targets (hairpin, RNA MSA, homodimer+Mg, protein+RNA, dot-bracket SS, pseudoknot, RNA C1' templates); 10 recycles / 200 steps",
      hardware: 'NVIDIA GB10 WebGPU (f32 / f16 / int5-g32)',
    },
    clearCaveat: true,
  },
  intellifold2: {
    weightsRevision: '6634c1398a78',
    quantizationDetail: '406 tensors at INT5 across 40 shards (~612 MB); 512-ch trunk pair, 256-ch template stack',
    familyNote:
      'IntelliFold-2 (Apache-2.0, intelligenAI): wide-pair (512-ch) all-atom AF3-class model with highest download size (~612 MB).',
    citation:
      'IntelliGenAI (2025) "IntelliFold-2", Apache-2.0. WebGPU runtime: Ovchinnikov, S. (sokrypton/localfold).',
  },
  af3: {
    weightsRevision: '71ece3571b80',
    quantizationDetail: 'INT5 quantized AlphaFold 3 trunk, diffusion head & confidence head (~265 MB)',
    familyNote:
      'AlphaFold 3 (Google DeepMind Non-Commercial / Prohibited Use Policy): all-atom diffusion; strictly non-commercial use only (use OpenBind-0 or Boltz-2 for permissive commercial licensing).',
    citation:
      'Abramson, J. et al. (2024) "Accurate structure prediction of biomolecular interactions with AlphaFold 3", Nature 630, 493–500. WebGPU runtime: Ovchinnikov, S. (sokrypton/localfold).',
    paperUrl: 'https://www.nature.com/articles/s41586-024-07487-w',
  },
};

export const MODEL_CARDS: Record<string, ModelCardSpec> = {
  'rfd4-proteina': {
    id: 'rfd4-proteina',
    adapterId: 'rfd4-proteina',
    displayName: 'RFD4-Proteina',
    status: 'live',
    activePrecisionId: 'int8-fp16',
    precisions: [
      {
        id: 'int8-fp16',
        label: 'INT8 · FP16 GPU',
        quantizationDetail:
          'Block-64 INT8 sharded weights (~330 MB trunk + decoder; +138 MB lazy autoencoder encoder for partial diffusion / inverse folding) uploaded as packed FP16 on WebGPU ({ half: true })',
        approxSizeMB: 330,
        parityVsPytorchFp32: {
          metric: 'Upstream WebGPU port parity',
          value: 'Upstream block-64 INT8 / packed-FP16 port — no custom relRMS benchmark recorded in-repo',
          scope:
            'Matches upstream web.rfd4-proteina.org runtime ({ half: true }); trunk + decoder (~330 MB) and optional encoder (+138 MB)',
        },
        caveat:
          'Block-64 INT8 quantization and packed FP16 GPU execution trade storage/VRAM for precision; no scalar relRMS against NVIDIA PyTorch FP32 is published in the vendored bundle.',
      },
    ],
    upstreamRepo: 'https://github.com/sokrypton/rfd4-proteina-webgpu',
    upstreamCommit: '580da3043a44eaf7042d7804e179e3d05323c57a',
    weightsRepo: 'https://huggingface.co/nvidia/RFD4-Proteina',
    license: 'MIT (WebGPU runtime) · BSD-3-Clause (NVIDIA RFD4-Proteina weights)',
    citation:
      'Baker Lab & NVIDIA (2025/2026) RFD4-Proteina; WebGPU inference runtime by Sergey Ovchinnikov (sokrypton/rfd4-proteina-webgpu).',
    limitations: [
      'Block-64 INT8 weights unpacked to FP16 on GPU ({ half: true }); no custom relRMS benchmark vs PyTorch FP32 is recorded in this repository.',
      'Flow-matching convergence degrades below ~58 steps (default 60); if trunk logits collapse, the worker attempts recovery via the autoencoder decoder logit_linear head.',
      'Partial diffusion and inverse-folding modes lazily download an additional ~138 MB autoencoder encoder (~469 MB total).',
      'Non-protein ligand/ion conditioning fetches RCSB CCD component definitions when online and skips external CCD lookups offline.',
    ],
  },

  genie3: {
    id: 'genie3',
    adapterId: 'genie3',
    displayName: 'Genie 3',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          '209 F16 2D weight tensors + 295 F32 1D norms/biases (2 shards, 44.57 MB); packed FP16 GPU weights with FP32 accumulation',
        approxSizeMB: 45,
        parityVsPytorchFp32: {
          metric: 'Cα coords & sequence logits relRMS vs PyTorch FP32',
          value: 'Cα coords 2.243e-4 · seq logits 4.390e-4 (weights 1.968e-4)',
          scope: 'Unconditional L=16 V1Denoiser oracle (seed=42, canonicalized pairwise quaternions)',
        },
        caveat:
          'Pairwise quaternion eigenvector sign in rot_to_quat varies across linear-algebra backends; parity is measured on canonical-sign traces.',
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail: '504 F32 tensors (23,269,484 params, 4 shards, 88.82 MB); exact checkpoint weights',
        approxSizeMB: 89,
        parityVsPytorchFp32: {
          metric: 'Weight round-trip & forward relRMS vs PyTorch FP32',
          value: '0.000e+00 (weight round-trip); WebGPU trace gate < 1e-4',
          scope: 'Unconditional L=16 V1Denoiser + 3-step DDIM + 1-step SequenceNet oracle',
        },
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          '188 symmetric per-row I8 weights + colocated F32 scales, 316 F32 tensors (1 shard, 22.75 MB)',
        approxSizeMB: 23,
        parityVsPytorchFp32: {
          metric: 'Cα coords & sequence logits relRMS vs PyTorch FP32',
          value: 'Cα coords 1.065e-2 · seq logits 1.894e-2 (weights 9.383e-3)',
          scope: 'Unconditional L=16 V1Denoiser export quantization benchmark (not active in live worker)',
        },
        caveat:
          'Not enabled in the live browser worker; ~1–2% single-step relative error accumulates over 100-step DDIM sampling.',
      },
    ],
    upstreamRepo: 'https://github.com/aqlaboratory/genie3',
    upstreamCommit: '0c53b2e5b49d18f3c6d7722952ed1287a116509a',
    weightsRepo: 'https://huggingface.co/ramithuh/genie3-webgpu',
    license: 'Apache-2.0 (aqlaboratory/genie3 & ramithuh/genie3-webgpu)',
    paperUrl: 'https://www.biorxiv.org/content/10.64898/2026.05.01.722168v1',
    citation:
      'Lin et al. (2026) "Fast and Ultra-Capable Protein Design: Advancing the Frontier Through Atomistic SE(3)-Equivariance with Genie 3", bioRxiv (AlQuraishi Lab; weights yeqinglin/genie3 step=600000); WebGPU port ramithuh/genie3-webgpu.',
    limitations: [
      'Cα-only protein backbone diffusion model (23.3M params); pair with Cα-ProteinMPNN for sequence design.',
      'Cannot condition on small-molecule ligands, metals, or nucleic acids (use RFD4-Proteina for all-atom conditioning).',
      '1-step SequenceNet head is fast but lower recovery than iterative inverse folding; chain into Cα-ProteinMPNN before refolding.',
      'Oracle parity is verified on L=16 V1Denoiser/DDIM traces; multi-step stochastic trajectories diverge across different RNG implementations.',
    ],
  },

  'web-protein-mpnn': {
    id: 'web-protein-mpnn',
    adapterId: 'web-protein-mpnn',
    displayName: 'ProteinMPNN',
    status: 'live',
    activePrecisionId: 'onnx-fp32',
    precisions: [
      {
        id: 'onnx-fp32',
        label: 'ONNX FP32 · WebGPU/WASM',
        quantizationDetail:
          'Float32 ONNX weights (~9.5 MB per checkpoint) executed via ONNX Runtime Web (backend: auto — WebGPU when available, automatic WASM fallback)',
        approxSizeMB: 10,
        parityVsPytorchFp32: {
          metric: 'Upstream ONNX / WASM maxAbsDiff vs PyTorch FP32',
          value: '≤ 7.28e-5 (Python ORT) · ≤ 1e-4–2e-4 (WASM); no hardware WebGPU relRMS recorded upstream',
          maxAbsDiff: '7.28e-5 (Python ORT), 1e-4–2e-4 (WASM)',
          scope:
            '216 upstream checks across all 9 official checkpoints (L=1–55; ProteinMPNN, SolubleMPNN, Cα-only)',
          hardware: 'CPU / WASM (ORT Web 1.24.3; hardware WebGPU unbenchmarked upstream)',
        },
        caveat:
          'Upstream proteinmpnn-web validates Python ONNX and WASM sessions; no custom hardware WebGPU relRMS benchmark is published in-repo.',
      },
    ],
    upstreamRepo: 'https://github.com/MurrellGroup/webProteinMPNN',
    upstreamCommit: '8907e6671bfbfc92303b5f79c4b5e6ce47cdef57',
    weightsRepo: 'https://huggingface.co/MurrellLab/webports/tree/main/webProteinMPNN',
    license: 'MIT (MurrellGroup/webProteinMPNN & dauparas/ProteinMPNN)',
    paperUrl: 'https://doi.org/10.1126/science.add2187',
    citation:
      'Dauparas et al. (2022) Robust deep learning-based protein sequence design using ProteinMPNN, Science 378(6615):49–56; browser port MurrellGroup/webProteinMPNN.',
    limitations: [
      'Backbone-only inverse folding (N, CA, C, O — or Cα-only in the "ca" variant); ligands, metals, waters, nucleic acids, and sidechains are ignored.',
      'Upstream validation covers Python ONNX and WASM CPU sessions (maxAbsDiff ≤ 7.28e-5 / 2e-4) and does not publish a hardware WebGPU relRMS table.',
      'Built-in seeded PRNG is deterministic within the browser library but does not reproduce PyTorch RNG streams; FP32 differences can flip draws near boundaries.',
      'Neighbor graph construction runs in O(N²) on CPU, and incremental WebGPU decoding transfers neighbor caches through CPU memory.',
    ],
  },

  'localfold-af2': {
    id: 'localfold-af2',
    adapterId: 'localfold-af2',
    displayName: 'LocalFold',
    status: 'live',
    activePrecisionId: 'int5',
    precisions: [
      {
        id: 'int5',
        label: 'INT5',
        quantizationDetail:
          '5-bit weight quantization (INT5) for folding weights across 21 pinned checkpoints (74–612 MB; AF2/Multimer models 2–5 load as ~43–44 MB deltas on model 1; Mol-1 keeps trunk single transition2 in FP32)',
        approxSizeMB: 97,
        parityVsPytorchFp32: {
          metric: 'Upstream LocalFold INT5 port',
          value: 'Upstream INT5 WebGPU port — no custom relRMS benchmark recorded in-repo',
          scope:
            'Upstream sokrypton/localfold structural checks (e.g. AF2 deltas within 0.01 Å of standalone on 5CAJ; RF3 6MRR 1.68 Å / TM 0.911; OpenDDE 6MRR 1.68 Å / TM 0.865)',
        },
        caveat:
          'INT5 weight quantization enables 100–600 MB browser folding but has no custom relRMS parity table against upstream FP32 checkpoints in this repository.',
      },
    ],
    upstreamRepo: 'https://github.com/sokrypton/localfold',
    upstreamCommit: 'a5b25a3ebefed2c373de54cb163c90d17de5d270',
    weightsRepo: 'https://huggingface.co/sokrypton/localfold',
    weightsRevision: '8a8aa55554b7',
    license:
      'Beer-Ware (runtime); per-checkpoint weights (AF2/Multimer CC-BY-4.0, RF3 BSD-3-Clause, Boltz-2 MIT, OpenBind-0/Protenix-v2/OpenDDE/Mol-1/IntelliFold-2 Apache-2.0, BioEmu2 MIT, AF3 Non-Commercial)',
    citation:
      'Ovchinnikov, S. (sokrypton/localfold); Jumper et al. (2021) AlphaFold2, Nature; Abramson et al. (2024) AlphaFold 3, Nature; Passaro et al. (2025) Boltz-2; Baker Lab RoseTTAFold3; OpenFold3 / OpenBind-0.',
    limitations: [
      'AF2 Monomer (models 1–5, ~97–140 MB INT5, CC-BY-4.0): protein-only monomer folding; models 3–5 are template-free; multi-chain ipTM is an approximation.',
      'AF2-Multimer v3 (models 1–5, ~74–118 MB INT5, CC-BY-4.0): protein complexes only (no ligands, DNA, or RNA); models 2–5 load as ~44 MB deltas on model 1.',
      'RoseTTAFold3 / RF3 (~266 MB INT5, BSD-3-Clause): all-atom AF3-class diffusion (proteins, DNA, RNA, CCD ligands); diffusion outputs vary across seeds.',
      'Boltz-2 (~364 MB INT5, MIT): all-atom AF3-class diffusion with 768-ch diffusion conditioning and an 8-block confidence head.',
      'OpenBind-0 (~265 MB INT5, Apache-2.0): OpenFold3 v0.5.0 permissive all-atom AF3-class model (no AF3 Prohibited Use Policy); Protenix-v2 (334 MB), OpenDDE (473 MB), Mol-1 (510 MB, FP32 transition2), and IntelliFold-2 (612 MB) are also Apache-2.0; AlphaFold 3 (265 MB) is strictly non-commercial.',
      'Default single-sequence mode runs 100% locally; enabling MMseqs2 or Target-Only MSA queries api.colabfold.com with your sequence.',
      'No custom relRMS benchmark against PyTorch/JAX FP32 is recorded in-repo; numerical fidelity relies on upstream sokrypton/localfold INT5 bundles.',
    ],
  },

  'thermompnn-webgpu': {
    id: 'thermompnn-webgpu',
    adapterId: 'thermompnn',
    displayName: 'ThermoMPNN',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          '128 F32 tensors (1,835,740 inference params, 1 shard, 7.36 MB); full FP32 weights, activations & accumulation in WGSL',
        approxSizeMB: 7.4,
        parityVsPytorchFp32: {
          metric: 'WebGPU ΔΔG relRMS vs PyTorch FP32',
          value: '4.285e-7 – 1.426e-6 (all traces ≤ 2.044e-6; 194-aa 2OCJ 7.335e-7)',
          scope: '9 PDB/mmCIF mode fixtures + complete 194-aa 2OCJ chain A (SSM & targeted ΔΔG)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 153.0.8010.12',
        },
        latencyHint: '5.0 ms (12 aa) · 23.3 ms (76 aa) · 50.6 ms (194 aa) warm',
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'F16 2D weight storage (core unpack2x16float or shader-f16), F32 embeddings, norms, biases & accumulation (1 shard, 3.72 MB)',
        approxSizeMB: 3.7,
        parityVsPytorchFp32: {
          metric: 'ΔΔG relRMS vs original PyTorch FP32 (weight quant)',
          value: '3.711e-4 – 5.881e-4 (GPU vs FP16 oracle ≤ 1.298e-6)',
          maxAbsDiff: '0.0045 kcal/mol (194-aa 2OCJ)',
          scope: '9 PDB/mmCIF fixtures + 194-aa 2OCJ (weight relRMS 2.065e-4; r ≥ 0.9999998)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 153.0.8010.12',
        },
        latencyHint: '3.4 ms (12 aa) · 20.6 ms (76 aa) · 49.6 ms (194 aa) warm',
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-output-row I8 weights + colocated F32 scales; F32 embeddings, norms, biases & accumulation (1 shard, 1.93 MB)',
        approxSizeMB: 1.9,
        parityVsPytorchFp32: {
          metric: 'ΔΔG relRMS vs original PyTorch FP32 (weight quant)',
          value: '1.772e-2 – 4.657e-2 (GPU vs INT8 oracle ≤ 9.960e-7)',
          maxAbsDiff: '0.201 kcal/mol (194-aa 2OCJ)',
          scope: '9 PDB/mmCIF fixtures + 194-aa 2OCJ (weight relRMS 1.047e-2)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 153.0.8010.12',
        },
        latencyHint: '4.5 ms (12 aa) · 20.0 ms (76 aa) · 53.4 ms (194 aa) warm',
        caveat:
          'INT8 trades accuracy for ~1.9 MB size (up to 4.66% relative ΔΔG error, 0.201 kcal/mol maxAbsDiff); FP32 is only 7.4 MB and recommended.',
      },
    ],
    upstreamRepo: 'https://github.com/Kuhlman-Lab/ThermoMPNN',
    upstreamCommit: '370f76ec62bd929f7425e311d8df04a0d094990f',
    weightsRepo: 'https://huggingface.co/ramithuh/thermompnn-webgpu',
    weightsRevision: '9adab6c70209',
    license: 'MIT',
    paperUrl: 'https://doi.org/10.1073/pnas.2314853121',
    citation:
      'Dieckhaus et al. (2024) Transfer learning to leverage larger datasets for improving prediction of protein stability changes, PNAS 121(6):e2314853121.',
    limitations: [
      'Single point-mutation ΔΔG stability predictor only (kcal/mol; negative = stabilizing); double-mutant epistasis and indels require separate ThermoMPNN-D/I checkpoints.',
      'Backbone-only (N, CA, C, O + virtual Cβ); no ligand, ion, or nucleic-acid conditioning and no sequence-only scoring mode.',
      'Input capped at 2,048 positions including gaps; parity fixtures validate numerical fidelity against PyTorch rather than experimental ΔΔG accuracy.',
    ],
  },

  'cg2all-webgpu': {
    id: 'cg2all-webgpu',
    adapterId: 'cg2all',
    displayName: 'cg2all (CalphaBasedModel)',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'F16 radial-profile output layers (3.90 M of 4.05 M params), F32 embedding, LinearSE3 maps, norms & radial hidden layers; dequantized to F32, F32 WGSL compute (1 shard, 8.06 MiB)',
        approxSizeMB: 8.1,
        parityVsPytorchFp32: {
          metric: 'All-atom RMSD (Å) of WebGPU output vs PyTorch FP32 cg2all',
          value: '1.2e-4 – 4.3e-4 Å (CA & CA-FIX checkpoints; FP32 bundle ≤ 6.0e-5 Å)',
          maxAbsDiff: '4.6e-3 Å (single atom)',
          scope: '16-aa ideal helix, 46-aa crambin 1AB1 Cα trace (3 SSBONDs), 42-aa two-chain trace with a 14.6 Å break; secondary-structure classes identical',
          hardware: 'SwiftShader WebGPU (Playwright Chromium 1243, ARM64) and Node 22 float64 CPU path',
        },
        latencyHint: '0.35 s (16 aa) · 0.80 s (46 aa) on the SwiftShader software adapter',
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric I8 radial-profile output layers with one F16 scale per 16 consecutive weights (two per radial row); F32 everything else; dequantized to F32 on load (1 shard, 4.82 MiB)',
        approxSizeMB: 4.8,
        parityVsPytorchFp32: {
          metric: 'All-atom RMSD (Å) of WebGPU output vs PyTorch FP32 cg2all',
          value: '5.5e-3 – 5.8e-2 Å (heavy atoms ≤ 4.6e-2 Å)',
          maxAbsDiff: '0.544 Å (single atom, CA-FIX two-chain fixture)',
          scope: 'Same 3 fixtures × CA / CA-FIX checkpoints; 1 of 208 residue SS classes flips at a near-tie (crambin, CA)',
          hardware: 'SwiftShader WebGPU (Playwright Chromium 1243, ARM64) and Node 22 float64 CPU path',
        },
        caveat: 'INT8 saves 3.2 MB but moves a few side-chain atoms by up to ~0.5 Å; FP16 is within 5e-4 Å of PyTorch and recommended.',
      },
    ],
    upstreamRepo: 'https://github.com/huhlim/cg2all',
    upstreamCommit: 'a00b8816736c08852944f147e39164d0f5e1834e',
    weightsRepo: 'https://huggingface.co/ramithuh/cg2all-webgpu',
    weightsRevision: 'ab35079b1fab667ec00a23f6a6cf3fd863cb01e1',
    license: 'Apache-2.0 (code) · MIT (SE3Transformer) · CC-BY-4.0 (weights, Zenodo 8393343)',
    paperUrl: 'https://doi.org/10.1016/j.str.2023.10.013',
    citation:
      'Heo & Feig (2024) One particle per residue is sufficient to describe all-atom protein structures, Structure 32(1):97–111.e6.',
    limitations: [
      'Only the Cα-trace checkpoints (CalphaBasedModel and its FIX variant, Zenodo 8393343) are ported; Martini, PRIMO, backbone and residue-centre CG inputs are not.',
      'Histidine is always built as HSD (Nδ tautomer) for reproducibility; upstream cg2all picks HSD or HSE at random.',
      'Residues without a CHARMM template (non-standard amino acids) keep their input atoms unchanged; residues lacking a Cα are passed through.',
      'Weights are served from ramithuh/cg2all-webgpu (pinned revision ab35079b1fab667ec00a23f6a6cf3fd863cb01e1); parity was measured on a software WebGPU adapter and Node 22 CPU path pending hardware GPU verification.',
    ],
  },

  'ligandmpnn-webgpu': {
    id: 'ligandmpnn-webgpu',
    adapterId: 'ligandmpnn',
    displayName: 'LigandMPNN',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          '197 F32 tensors (2,618,693 params, 1 shard, 10.49 MB per variant v_32_010_25 / v_32_020_25); tiled 16×16 F32 GEMM in WGSL',
        approxSizeMB: 10.5,
        parityVsPytorchFp32: {
          metric: 'WebGPU logits relRMS vs PyTorch FP32',
          value: '1.392e-6 (1BC8 Zn+DNA) · 1.584e-6 (3HS4 ligand+Zn) · worst AR trace 3.483e-6',
          maxAbsDiff: '1.097e-5 (1BC8) · 9.403e-6 (3HS4)',
          scope: 'Holo 1BC8 (L=32, Zn+DNA) & 3HS4 (L=32, acetazolamide+Zn), teacher-forced + 4 exact AR replays',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: '260.7 ms/seq warm (L=32) · 632.9 ms warm (93-aa 1BC8)',
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'F16 2D weight matrices + F32 1D norms/biases (1 shard, 5.29 MB); F32 activations & accumulation',
        approxSizeMB: 5.3,
        parityVsPytorchFp32: {
          metric: 'Forward logits relRMS vs original PyTorch FP32',
          value: '5.951e-4 (010 GPU) · 4.968e-4 (020); GPU vs FP16 oracle 1.373e-6',
          maxAbsDiff: '4.676e-3 (010 GPU vs FP32) · 1.359e-5 (vs FP16 oracle)',
          scope: 'Holo 1BC8 (L=32) teacher-forced logits (log-probs relRMS 1.804e-4 / 1.523e-4)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        caveat:
          'v_32_010_25 FP16 weight rounding reaches 5.95e-4 logit relRMS vs FP32 in PyTorch itself (requestedLogitsToleranceMet=false); packed-half path currently keeps F32 copies in GPU memory.',
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-row I8 2D weights + colocated F32 scales, F32 1D tensors (1 shard, 2.75 MB); dequantized to F32 on GPU load',
        approxSizeMB: 2.8,
        parityVsPytorchFp32: {
          metric: 'Forward logits relRMS vs original PyTorch FP32',
          value: '2.390e-2 (010) · 2.658e-2 (020) (log-probs 7.880e-3 / 8.251e-3)',
          scope: 'Holo 1BC8 (L=32) teacher-forced reload into PyTorch FP32 (weight relRMS 7.667e-3 / 7.767e-3)',
        },
        caveat:
          '~2.4–2.7% logit relRMS vs FP32; dequantized to FP32 on load (reduces download size only, not GPU VRAM).',
      },
    ],
    upstreamRepo: 'https://github.com/dauparas/LigandMPNN',
    upstreamCommit: '26ec57ac976ade5379920dbd43c7f97a91cf82de',
    weightsRepo: 'https://huggingface.co/ramithuh/ligandmpnn-webgpu',
    weightsRevision: 'cecd9ee340dc',
    license: 'MIT',
    paperUrl: 'https://doi.org/10.1038/s41592-025-02626-1',
    citation:
      'Dauparas et al. (2025) Atomic context-conditioned protein sequence design using LigandMPNN, Nature Methods 22:717–723.',
    limitations: [
      'Sidechain packing model (ligandmpnn_sc) is deferred; fixed sidechain context is supported, but packed all-atom sidechains are not generated.',
      'RNA heavy atoms use the same context pathway as DNA; no independent RNA crystal-structure oracle was included in parity validation.',
      'Strict per-layer oracles cover 32-residue holo pockets (1BC8, 3HS4); full 93-residue 1BC8 is verified as a warm latency and determinism smoke check.',
      'JavaScript PRNG does not replicate PyTorch multinomial streams from the same seed (exact replay verified via saved CDF uniforms).',
    ],
  },

  'artios-potts-webgpu': {
    id: 'artios-potts-webgpu',
    adapterId: 'artios-potts',
    displayName: 'ArtiosPotts',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          '80 F32 tensors (2,602,338 params, 1 shard, 10.42 MB); tiled F32 WGSL GEMM, F32 activations and accumulation',
        approxSizeMB: 10.4,
        parityVsPytorchFp32: {
          metric: 'WebGPU Potts fields / couplings relRMS vs PyTorch FP32',
          value: 'h 1.81e-7 – 1.87e-7 · J 3.18e-7 – 3.77e-7 (0 kNN edge mismatches on all 3 cases)',
          maxAbsDiff: '3.65e-7 (h) · 1.48e-7 (J) vs the FP32 CPU reference on the 24-token case',
          scope: 'Three oracle cases from tools/potts/dump_oracle.py: 1HEW lysozyme pocket (20 aa + 6-atom NAG), synthetic helix + 4-atom ligand (8 aa), apo 3x16-aa helix bundle; full per-stage traces (featurizer, 3 encoder + 3 decoder layers, h, J, MPNN logits) all < 1.3e-6',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 headless-shell, Dawn Vulkan',
        },
        latencyHint:
          '4.1–14.7 ms warm median (24–40 tokens) · 70–119 ms cold first call incl. WGSL pipeline build · the pure-JS CPU reference takes 0.8–1.8 s for the same shapes',
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'F16 tiled-matmul weights packed two per u32 (39 of 80 tensors), F32 norms, biases and embeddings (1 shard, 5.21 MB); F32 activations and accumulation',
        approxSizeMB: 5.2,
        parityVsPytorchFp32: {
          metric: 'WebGPU Potts fields / couplings relRMS vs PyTorch FP32',
          value: 'h 1.11e-4 – 1.91e-4 · J 1.42e-4 – 1.75e-4',
          scope: 'Same 3 oracle cases (1HEW pocket, synthetic helix + ligand, apo helix bundle)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 headless-shell, Dawn Vulkan',
        },
        latencyHint: '4.2–13.9 ms warm GPU per Potts-parameter pass (24–40 tokens)',
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-output-row I8 tiled-matmul weights packed four per u32 with colocated F32 row scales, F32 1D tensors (1 shard, 2.68 MB)',
        approxSizeMB: 2.7,
        parityVsPytorchFp32: {
          metric: 'WebGPU Potts fields / couplings relRMS vs PyTorch FP32',
          value: 'h 1.22e-3 – 4.23e-3 · J 1.24e-2 – 1.46e-2',
          scope: 'Same 3 oracle cases (1HEW pocket, synthetic helix + ligand, apo helix bundle)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 headless-shell, Dawn Vulkan',
        },
        caveat:
          'Couplings J carry ~1.3% relRMS at INT8, which can flip individual residue choices in a tight pocket; FP16 is within 2e-4 of FP32 for only 2.5 MB more and is the default.',
      },
    ],
    upstreamRepo: 'https://github.com/Ligo-Biosciences/artios',
    weightsRepo: 'https://huggingface.co/ramithuh/artios-webgpu',
    license: 'Apache-2.0',
    citation:
      'Ligo Biosciences (2026) ArtiosPotts: all-atom ligand-aware Potts sequence design (Ligo-Biosciences/artios; checkpoint Ligo-Biosciences/ArtiosPotts @ c98b78ebcd76, 38400_ema_0.9999). Builds on Dauparas et al. (2022) ProteinMPNN message passing and the Protenix/AF3 feature stack.',
    limitations: [
      'Only the factorized (`parameterisation: "factor"`) GraphPotts head is ported; the dense parameterisation is not.',
      'The released inference config averages 50 noise-perturbed forward passes (ensemble_size=50, noise 0.25 Å); this port runs the single noise-free pass the oracle fixtures record, so h and J are slightly sharper than an upstream ensemble run.',
      'DNA/RNA chains are conditioned on as generic context atoms — ArtiosPotts’ dedicated nucleic entity-type and restype embeddings are not driven by this port’s PDB path.',
      'Side chains are never built: the model scores and designs sequence identity on a fixed backbone (pair with cg2all, PULCHRA or LASErMPNN for all-atom output).',
      'The MCMC sampler runs on the CPU in JS; one chain completes between cancellation checks.',
    ],
  },

  'proton-pottsmpnn-webgpu': {
    id: 'proton-pottsmpnn-webgpu',
    adapterId: 'proton-pottsmpnn',
    displayName: 'Proton-PottsMPNN',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          '120 F32 tensors (1,778,898 params, 1 shard, 7.13 MB); tiled F32 WGSL GEMM, F32 activations and FP32 accumulation',
        approxSizeMB: 7.1,
        parityVsPytorchFp32: {
          metric: 'WebGPU Potts coupling tensor J relRMS vs PyTorch FP32',
          value:
            'J 1.63e-7 (24-residue crop) · 1.87e-7 (229-residue two-chain complex) vs the reference; 1.7e-7 GPU vs the FP32 CPU backend at the same precision',
          scope:
            'Both oracle cases from tools/dump_oracle.py driving the real mpnn.model.pottsmpnn.PottsMPNN in CPU FP32; JS block-descent reproduces reference trajectories bit-exactly',
          hardware: 'NVIDIA GB10 (ARM64), Chrome for Testing 153 headless-shell, Dawn Vulkan',
        },
        latencyHint:
          '3.25 ms warm GPU (L=24, K=24) · 15.5 ms (L=229, K=48) for encoder + Potts head (median of 12) · ~232× faster than pure-JS CPU (208 ms / 3.54 s)',
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'IEEE binary16 2-D weights packed two per u32 and widened with unpack2x16float in-shader; 1-D biases and LayerNorm stay F32 (1 shard, 3.59 MB). shader-f16 is not required.',
        approxSizeMB: 3.6,
        parityVsPytorchFp32: {
          metric: 'WebGPU Potts coupling tensor J relRMS vs PyTorch FP32',
          value: 'J 1.1e-4 (weight rounding) · 1.8e-7 GPU vs the identically-quantized CPU backend',
          scope: 'Same two oracle cases (24-residue crop and 229-residue two-chain complex)',
          hardware: 'NVIDIA GB10 (ARM64), Chrome for Testing 153 headless-shell, Dawn Vulkan',
        },
        latencyHint: '3.25 / 15.5 ms warm GPU per Potts-table pass',
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Per-output-row symmetric I8 2-D weights packed four per u32 with colocated F32 row scales; 1-D tensors stay F32 (1 shard, 1.87 MB)',
        approxSizeMB: 1.87,
        parityVsPytorchFp32: {
          metric: 'WebGPU Potts coupling tensor J relRMS vs PyTorch FP32',
          value: 'J 6.2e-3 (weight rounding) · 1.7e-7 GPU vs the identically-quantized CPU backend',
          scope: 'Same two oracle cases',
          hardware: 'NVIDIA GB10 (ARM64), Chrome for Testing 153 headless-shell, Dawn Vulkan',
        },
        caveat:
          'Couplings carry ~0.6% relRMS at INT8; FP16 is within 1.1e-4 of FP32 for 1.7 MB more and is the default.',
      },
    ],
    upstreamRepo: 'https://github.com/christian-creator/ProtonPottsMPNN',
    weightsRepo: 'https://huggingface.co/ramithuh/proton-pottsmpnn-webgpu',
    weightsRevision: '37f33cce178c',
    license: 'MIT (ProtonPottsMPNN) · BSD-3-Clause (PottsMPNN from the bundled IPD rc-foundry mpnn package)',
    citation:
      'Jacobsen C. P. (2026) Proton-PottsMPNN: a pH-aware PottsMPNN for protonation-state-explicit scoring and pH-selective sequence design (christian-creator/ProtonPottsMPNN, MIT; checkpoint potts_v6_afdb_edge_his0.3_acid0.06/epoch-0125.ckpt, extended_vocab v6). PottsMPNN itself is the Institute for Protein Design rc-foundry mpnn package (BSD-3-Clause) and builds on Dauparas et al. (2022) ProteinMPNN.',
    limitations: [
      'The upstream HBPLUS/propka/FLAML protonation labeller is not bundled in-browser; unpinned ASP/GLU/HIS default to physiological state (ASP-D/GLU-D/HIS-S) and can be pinned via `protonationOverrides` (e.g. "A42=HIS-P, A58=ASP-P").',
      'Backbone-only (N/CA/C/O + virtual CB over a 48-NN Cα graph): no ligand/metal/nucleic-acid pathway and no side chains are built — pair with PULCHRA, cg2all or LASErMPNN for all-atom output.',
      'Block descent at Temp 0 is an exact argmin and deterministic (1 design per backbone); set Temp > 0 for multiple Boltzmann-sampled designs.',
      'Energies are Potts pseudo-energies and per-centre E_P − E_D is a selectivity score, not a calibrated physical ΔG or pKa.',
    ],
  },

  'lasermpnn-webgpu': {
    id: 'lasermpnn-webgpu',
    adapterId: 'lasermpnn',
    displayName: 'LASErMPNN',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          '492 F32 state tensors incl. embedded SPICE ligand encoder (20,599,412 params, 4 shards, 82.54 MB); full WGSL neural ops + double-precision rotamer geometry',
        approxSizeMB: 82.5,
        parityVsPytorchFp32: {
          metric: 'WebGPU AA / χ4 logits & protonated coords relRMS vs PyTorch FP32',
          value: 'AA 8.872e-7 · χ4 1.533e-6 · coords 1.144e-8 (API PDB coords 9.735e-6)',
          maxAbsDiff: 'AA 2.480e-5 · χ4 6.027e-4 · coords 3.815e-6 Å',
          scope: 'Full protonated holo example (115 residues, 31 ligand atoms; exact sequence & χ replay)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: '4.85–5.12 s full PDB→design (115 aa + 31 ligand atoms)',
      },
      {
        id: 'fp16',
        label: 'FP16 (experimental)',
        quantizationDetail:
          'F16 learned 2D matrices; F32 1D norms/biases, geometry buffers & higher-rank attention params (2 shards, 41.46 MB)',
        approxSizeMB: 41.5,
        parityVsPytorchFp32: {
          metric: 'AA / χ3 logits & coords relRMS vs original PyTorch FP32',
          value: 'AA 6.046e-4 · χ3 1.570e-3 · coords 2.393e-7 (GPU vs FP16 oracle AA 8.952e-7)',
          maxAbsDiff: 'AA 1.047e-2 · χ3 1.313e-1 · χ4 7.709e-1 · coords 8.736e-5 Å',
          scope: '115-aa / 31-ligand-atom holo fixture (fixed FP32 trajectory; weight relRMS 2.060e-4)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: '4.91 s (fp16-core) · 5.58 s (fp16-shader) encoder+decoder',
        caveat:
          'Experimental: FP16 weight rounding exceeds 5e-4 vs original FP32 on AA (6.046e-4) and χ3/χ4 (1.570e-3 / 1.430e-3) logits (fp16OriginalFp32LimitMet=false).',
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-row I8 learned 2D matrices + colocated F32 scales; F32 norms, biases, geometry & higher-rank params (1 shard, 21.12 MB)',
        approxSizeMB: 21.1,
        parityVsPytorchFp32: {
          metric: 'AA / χ4 logits & coords relRMS vs original PyTorch FP32',
          value: 'AA 3.457e-2 · χ4 9.351e-2 · coords 3.078e-5 (weights 1.012e-2)',
          maxAbsDiff: 'AA 6.408e-1 · χ4 53.17 · coords 1.187e-2 Å',
          scope: '115-aa / 31-ligand-atom holo fixture (export quantization benchmark; dequantized to F32 on load)',
        },
        caveat:
          'High χ-head logit drift (up to 9.35% relRMS on χ4); FP32 is strongly recommended for sidechain rotamer design.',
      },
    ],
    upstreamRepo: 'https://github.com/polizzilab/LASErMPNN',
    upstreamCommit: 'e70f2c6d765416f7e29d51bfd6d4e08496438878',
    weightsRepo: 'https://huggingface.co/ramithuh/lasermpnn-webgpu',
    weightsRevision: 'a9ae906fc718',
    license: 'MIT',
    paperUrl: 'https://www.nature.com/articles/s41586-026-10670-w',
    citation:
      'Fry, B. N. et al. (2026) "Zero-shot design of drug-binding proteins via neural iterative selection–expansion" (LASErMPNN, Polizzi Lab), Nature; checkpoint laser_weights_0p1A_nothing_heldout.pt.',
    limitations: [
      'Requires pre-protonated ligand coordinates matching upstream input expectations; no automatic protonation or bond-order inference is performed.',
      'Sequence and χ scores are untempered natural-log probabilities (over discrete 5° χ bins, not continuous offsets) and are not physical binding-energy predictions.',
      'FP16 weight rounding exceeds 5e-4 vs original FP32 on AA (6.05e-4) and χ3/χ4 (1.57e-3 / 1.43e-3) logits; use FP32 for exact parity.',
      'Parity and latency were measured on one complete 115-residue / 31-ligand-atom holo benchmark rather than a multi-length scaling suite.',
    ],
  },

  'antifold-esmif1-webgpu': {
    id: 'antifold-esmif1-webgpu',
    adapterId: 'antifold-esmif1',
    displayName: 'AntiFold & ESM-IF1',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          '141.7M-param GVP-Transformer (489 tensors); F16 2D weight storage (core unpack2x16float or shader-f16) + F32 embeddings, norms, biases & accumulation (14 shards, 283.84 MB per variant)',
        approxSizeMB: 284,
        parityVsPytorchFp32: {
          metric: 'Worst logit relRMS vs original PyTorch FP32 (all 14 modes)',
          value: '2.482e-4 (AntiFold) · 4.331e-4 (ESM-IF1); GPU vs FP16 oracle ≤ 9.68e-6 / 9.45e-5',
          scope: '14 modes incl. 236-aa antibody H/L, 105-aa VHH nanobody, complexes, single/double mutants (weight relRMS 2.064e-4)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Vulkan WebGPU)',
        },
        latencyHint: '395.3 ms (105-aa VHH) · 763.3 ms (236-aa H/L) · 161.7 ms (20-aa) warm',
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'All 489 tensors in F32 (141,662,150 params, 31 shards, 566.70 MB per variant); bit-identical reload vs PyTorch FP32',
        approxSizeMB: 567,
        parityVsPytorchFp32: {
          metric: 'WebGPU worst trace relRMS vs PyTorch FP32',
          value: '5.09e-6 – 9.68e-6 (AntiFold) · 9.03e-6 – 9.45e-5 (ESM-IF1)',
          scope: 'All 14 antibody, nanobody, monomer, complex & mutation modes (exact AR + CDR replay)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Vulkan WebGPU)',
        },
        latencyHint: '473.1 ms (105-aa VHH) · 656.8 ms (236-aa H/L) · 156.0 ms (20-aa) warm',
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-output-row I8 2D matrices + colocated F32 scales (6 shards, 143.01 MB AntiFold / 143.21 MB ESM-IF1; ESM-IF1 keeps one 256×256 GVP weight in F32 for norm-mask stability)',
        approxSizeMB: 143,
        parityVsPytorchFp32: {
          metric: 'Worst logit relRMS vs original PyTorch FP32 (all 14 modes)',
          value: '1.947e-2 (AntiFold) · 5.073e-2 (ESM-IF1); GPU vs INT8 oracle ≤ 9.45e-5',
          scope: 'All 14 modes (weight relRMS 1.258e-2 AntiFold / 1.259e-2 ESM-IF1)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Vulkan WebGPU)',
        },
        latencyHint: '326.3 ms (105-aa VHH) · 731.6 ms (236-aa H/L) · 146.9 ms (20-aa) warm',
        caveat:
          'INT8 can noticeably shift amino-acid preferences on missing-coordinate inputs (up to 5.07% worst logit relRMS on ESM-IF1).',
      },
    ],
    upstreamRepo: 'https://github.com/oxpig/AntiFold',
    upstreamCommit: '9918344067f34a6b026f2634fdba212fc3e6e986',
    weightsRepo: 'https://huggingface.co/ramithuh/antifold-esmif1-webgpu',
    weightsRevision: 'a85f8071d594',
    license: 'BSD-3-Clause (AntiFold) · MIT (Meta ESM-IF1 & GVP)',
    paperUrl: 'https://doi.org/10.1093/bioadv/vbae202',
    citation:
      'Høie et al. (2024) AntiFold: Improved antibody structure-based design using inverse folding, Bioinformatics Advances; Hsu et al. (2022) Learning inverse folding from millions of predicted structures (ESM-IF1), ICML.',
    limitations: [
      'Backbone-only (N, CA, C); ligands, waters, ions, nucleic acids, hydrogens, and sidechain atoms do not enter the model.',
      'IMGT or Kabat numbering must be supplied by the caller (--skip_anarcii_numbering contract); ANARCII auto-numbering is not bundled.',
      'Autoregressive decoding recomputes causal decoder prefixes without a KV cache to guarantee exact numerical parity.',
      'ESM-IF1 INT8 retains one 256×256 GVP projection in FP32 (+196 KB) to avoid crossing the hard 2e-4 vector-norm mask threshold.',
    ],
  },

  'esmc-webgpu': {
    id: 'esmc-webgpu',
    adapterId: 'esmc',
    displayName: 'ESM C 300M',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-output-row I8 transformer weights + colocated F32 scales; F32 embeddings, norms, biases & accumulation (15 shards, 334.95 MB)',
        approxSizeMB: 335,
        parityVsPytorchFp32: {
          metric: 'MLM logits / embeddings / masked LLR relRMS vs original FP32',
          value: 'logits 3.688e-3–8.403e-3 · emb 1.358e-2–2.012e-2 · masked LLR 8.581e-3–2.808e-2 (GPU vs INT8 oracle ≤ 7.132e-6)',
          maxAbsDiff: 'logits 0.347 (Trp-cage) / 1.539 (ubiquitin) · masked LLR 0.104 / 0.252',
          scope: 'Trp-cage (20 aa) & ubiquitin (76 aa), all 30 blocks + 96 single-mask sweeps (weight relRMS 8.558e-3)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: '23.0 ms (20 aa) · 42.8 ms (76 aa) warm; 1.31 s cold',
        caveat:
          'All 4 masked-fill top-1 predictions match FP32, but INT8 adds ~0.8–2.8% masked LLR quantization error (use FP16 for <0.08% LLR error).',
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'F16 2D weight storage (core unpack2x16float or shader-f16); F32 embeddings, norms, biases & accumulation (30 shards, 666.51 MB)',
        approxSizeMB: 667,
        parityVsPytorchFp32: {
          metric: 'MLM logits / embeddings / masked LLR relRMS vs original FP32',
          value: 'logits 1.416e-4–2.162e-4 · emb 2.988e-4–4.781e-4 · masked LLR 2.194e-4–7.613e-4 (GPU vs FP16 oracle ≤ 6.807e-6)',
          maxAbsDiff: 'logits 0.0117 (Trp-cage) / 0.0443 (ubiquitin) · masked LLR 0.0034 / 0.0080',
          scope: 'Trp-cage (20 aa) & ubiquitin (76 aa), all 30 blocks + 96 single-mask sweeps (weight relRMS 1.906e-4)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: '24.2 ms (20 aa) · 43.4 ms (76 aa) warm; 2.53 s cold',
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'All 308 tensors in F32 (332,997,184 params, 61 shards, 1,332.03 MB); bit-identical checkpoint reload',
        approxSizeMB: 1332,
        parityVsPytorchFp32: {
          metric: 'WebGPU max trace relRMS vs PyTorch FP32',
          value: '2.840e-6 (emb) · 2.937e-6 (MLM logits) · 7.834e-6 (masked LLR)',
          scope: 'Trp-cage (20 aa) & ubiquitin (76 aa), all 30 blocks, attention maps & 96 single-mask sweeps',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: '26.6 ms (20 aa) · 47.2 ms (76 aa) warm; 4.91 s cold',
      },
    ],
    upstreamRepo: 'https://github.com/Biohub/esm',
    upstreamCommit: '26b0bc2b771e3e419ea74f445a5f35cc094a1509',
    weightsRepo: 'https://huggingface.co/ramithuh/esmc-webgpu',
    weightsRevision: '773a9473acb5',
    license: 'MIT (Biohub ESM C 300M code & weights)',
    citation:
      'ESM Team (2024) ESM Cambrian: Revealing the mysteries of proteins with unsupervised learning (Biohub / EvolutionaryScale, biohub/esmc-300m-2024-12).',
    limitations: [
      'Sequence-only protein language model; 3D structure coordinates, ligands, and sidechain packing never condition ESM C.',
      'Input admission policy caps sequences at 1,022 internal residues (+ BOS/EOS); masked-marginal LLR and naturalness sweeps execute L forward passes.',
      'Multi-mutant LLR scoring sums single-site log-likelihood ratios additively and does not model epistasis.',
      'Full FP32 bundle is 1.33 GB (61 shards); INT8 (335 MB) is practical for interactive browser use with ~0.8–2.8% LLR quantization error.',
    ],
  },

  'protpardelle-webgpu': {
    id: 'protpardelle-webgpu',
    adapterId: 'protpardelle',
    displayName: 'ProtPardelle-1c',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Packed I8 matrices + per-output-row F32 scales; F32 norms, embeddings & activations (~25.5–36.0 MB per denoiser + ~28.9 MB MiniMPNN)',
        approxSizeMB: 26,
        parityVsPytorchFp32: {
          metric: 'GPU denoiser trace relRMS vs INT8 PyTorch oracle (all 16 checkpoints)',
          value: '1.32e-5 (uncond) · 6.63e-5 (motif) · 9.65e-5 (all-atom); weight relRMS 1.02e-2 vs FP32',
          scope: 'All 16 checkpoints & 111 sampler replay cases across unconditional, motif, tip-atom, partial & multichain modes',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: '8.7 ms (64 aa) · 11.1 ms (128 aa) per step warm; 1.03 s cold',
        caveat:
          'INT8 quantization can shift discrete MiniMPNN categorical choices during free sampling; switch to FP16 (~50 MB) for closer FP32 parity.',
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'F16 weight storage (core unpack2x16float or shader-f16) with F32 accumulation (~50.5–71.4 MB per denoiser + ~57.0 MB MiniMPNN)',
        approxSizeMB: 51,
        parityVsPytorchFp32: {
          metric: 'Neural-output quantization relRMS vs PyTorch FP32',
          value: '5.84e-3 (weight relRMS 2.03e-4; GPU vs FP16 oracle ≤ 9.65e-5)',
          scope: 'All 16 checkpoints & 111 sampler replay cases',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: '9.3 ms (64 aa) · 11.9 ms (128 aa) per step warm; 1.23 s cold',
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 tensors (~100.7–142.6 MB per denoiser); exact checkpoint reload',
        approxSizeMB: 101,
        parityVsPytorchFp32: {
          metric: 'GPU sampler replay final relRMS vs PyTorch FP32',
          value: '1.36e-6–5.95e-6 across all 16 presets (exact token & atom masks)',
          scope: '111 replay cases across 15 structural checkpoints + MiniMPNN',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: '9.2 ms (64 aa) · 11.4 ms (128 aa) per step warm; 1.41 s cold',
      },
    ],
    upstreamRepo: 'https://github.com/ProteinDesignLab/protpardelle-1c',
    upstreamCommit: 'ee378400f25b801fa481028000f9060183d7fb4c',
    weightsRepo: 'https://huggingface.co/ramithuh/protpardelle-webgpu',
    weightsRevision: 'dc2e820def02',
    license: 'MIT (code) · CC-BY-4.0 (ProtPardelle-1c weights)',
    paperUrl: 'https://doi.org/10.1073/pnas.2311500121',
    citation:
      'Chu et al. (2024) An all-atom protein generative model (ProtPardelle), PNAS / ProteinDesignLab protpardelle-1c.',
    limitations: [
      'Hosted on Hugging Face with INT8 (~26–36 MB) and FP16 (~50–71 MB) tiers across 6 structural denoisers + MiniMPNN.',
      'External full ProteinMPNN redesign inside the sampler loop is excluded (wire denovo.run’s ProteinMPNN/LigandMPNN blocks downstream instead).',
      'Secondary-structure and adjacency-conditioned weights were not released upstream.',
      'Released denoisers are protein-only; heteroatoms/ligands in input PDBs do not enter denoiser coordinates.',
    ],
  },

  'dyna1-webgpu': {
    id: 'dyna1-webgpu',
    adapterId: 'dyna1',
    displayName: 'Dyna-1',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-output-row I8 matrices + colocated F32 scales; F32 norms, biases & accumulation (43 shards, 843.63 MB; 23 ESM-3 blocks + 12 Dyna-1 classifier blocks)',
        approxSizeMB: 844,
        parityVsPytorchFp32: {
          metric: 'WebGPU probability / logit relRMS vs PyTorch FP32',
          value: 'prob 3.444e-3 (Trp-cage) · 5.799e-3 (ubiquitin); logit 5.465e-3 / 5.031e-3 (r ≥ 0.9995)',
          maxAbsDiff: 'prob 4.843e-3 (Trp-cage) / 8.755e-3 (ubiquitin) · logit 0.0203 / 0.0376',
          scope: 'Trp-cage (20 aa) & ubiquitin (76 aa), 23 ESM-3 blocks + 12 classifier blocks (weight relRMS 9.863e-3)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 153.0.8010.12 (Dawn Vulkan)',
        },
        latencyHint: '40.5 ms (20 aa) · 85.5 ms (76 aa) warm',
      },
      {
        id: 'fp16',
        label: 'FP16 mixed',
        quantizationDetail:
          'F16 matrices except Dyna-1 classifier blocks 0–1 retained in F32 (+62.9 MB accuracy exception); F32 norms, biases & accumulation (97 shards, 1,744.62 MB)',
        approxSizeMB: 1745,
        parityVsPytorchFp32: {
          metric: 'WebGPU probability / logit relRMS vs PyTorch FP32',
          value: 'prob 7.195e-5 (Trp-cage) · 1.511e-4 (ubiquitin); logit 1.227e-4 / 1.263e-4 (r ≥ 0.99999999)',
          maxAbsDiff: 'prob 7.653e-5 (Trp-cage) / 1.087e-4 (ubiquitin) · logit 3.209e-4 / 4.368e-4',
          scope: 'Trp-cage (20 aa) & ubiquitin (76 aa), core & shader-f16 paths (weight relRMS 3.172e-5)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 153.0.8010.12 (Dawn Vulkan)',
        },
        latencyHint: '42.2–43.4 ms (20 aa) · 87.6–89.6 ms (76 aa) warm',
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          '840,417,793 params in F32 (210 shards, 3,361.74 MB); bit-identical to full 48-block upstream ESM-3 + Dyna-1 forward',
        approxSizeMB: 3362,
        parityVsPytorchFp32: {
          metric: 'WebGPU probability / logit relRMS vs PyTorch FP32',
          value: 'prob 5.285e-7 (Trp-cage) · 6.453e-7 (ubiquitin); logit 8.054e-7 / 5.329e-7 (r = 1.0000)',
          scope: 'Trp-cage (20 aa) & ubiquitin (76 aa), all 35 retained transformer blocks verified < 1e-4',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 153.0.8010.12 (Dawn Vulkan)',
        },
        latencyHint: '59.1 ms (20 aa) · 116.6 ms (76 aa) warm',
        caveat: '3.36 GB weight download / GPU buffer footprint; intended for high-VRAM desktop GPUs and reference verification.',
      },
    ],
    upstreamRepo: 'https://github.com/WaymentSteeleLab/Dyna-1',
    upstreamCommit: '814a453fd85305536b919901e41062b91d5c9d86',
    weightsRepo: 'https://huggingface.co/ramithuh/dyna1-webgpu',
    weightsRevision: 'eec62e7debef',
    license: 'MIT (Dyna-1 classifier & port) · ESM-3 small open v1 backbone terms',
    paperUrl: 'https://doi.org/10.1038/s41586-026-10989-4',
    citation:
      'Wayment-Steele et al. (2026) Learning millisecond protein dynamics from what is missing in NMR spectra, Nature, doi:10.1038/s41586-026-10989-4.',
    limitations: [
      'Supports full sequence + 3D structure conditioning via ESM-3 VQ-VAE structure tokens (~88 MB cached once), plus sequence-only and structure-only modes (1–1,024 residues).',
      'Outputs prior-corrected conformational exchange probabilities and classifier logits, not calibrated physical exchange rates (s⁻¹).',
      'FP16 mixed keeps classifier blocks 0–1 in FP32 (+62.9 MB) because pure FP16 exceeded the 5e-4 logit/probability relRMS gate.',
      'Parity and latency were measured on Trp-cage (20 aa) and ubiquitin (76 aa), not across every accepted sequence length; INT8 GPU weight buffers require ~844 MB.',
    ],
  },

  'gnina-webgpu': {
    id: 'gnina-webgpu',
    adapterId: 'gnina',
    displayName: 'GNINA 1.3',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'Full 3-model default GNINA 1.3 3D CNN ensemble (dense_1.3, dense_1.3_PT_KD_3, crossdock_default2018_KD_4; 1,765,065 params, 178 tensors in 1 shard, 3.58 MB; F16 conv/FC weights with F32 accumulation)',
        approxSizeMB: 4,
        parityVsPytorchFp32: {
          metric: 'WebGPU 3D CNN ensemble output relRMS vs Python FP32 reference',
          value: '1.03e-6 (184L native) · 9.17e-7 (10GS native) · 5.00e-6..1.77e-5 (decoys)',
          maxAbsDiff: 'CNNscore native 0.900 vs decoy 0.075 (184L) · 0.967 vs 0.022 (10GS)',
          scope: '48×48×48×28 Gaussian atom-density gridding (0.5 Å) + all 3 ensemble CNNs on 184L & 10GS native/decoy poses',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 153 (Dawn Vulkan)',
        },
        latencyHint: '64.2–66.3 ms warm (3-model ensemble)',
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-output-row I8 weights + colocated F32 scales across all 3 GNINA 1.3 ensemble models (1 shard, 1.84 MB; 1.81 MB resident VRAM)',
        approxSizeMB: 2,
        parityVsPytorchFp32: {
          metric: 'WebGPU 3D CNN ensemble output relRMS vs Python FP32 reference',
          value: '2.17e-6 (184L native) · 1.08e-6 (10GS native) · 2.13e-5..4.45e-5 (decoys)',
          scope: 'All 3 ensemble CNNs on 184L & 10GS native and perturbed decoy poses',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 153 (Dawn Vulkan)',
        },
        latencyHint: '61.1–67.0 ms warm (3-model ensemble)',
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Full 3-model default GNINA 1.3 ensemble in F32 (1 shard, 7.08 MB; 7.06 MB resident VRAM, 72.15 MB peak VRAM)',
        approxSizeMB: 7,
        parityVsPytorchFp32: {
          metric: 'WebGPU 3D CNN ensemble output relRMS vs Python FP32 reference',
          value: '2.31e-6 (184L native) · 6.53e-7 (10GS native) · 1.53e-5..2.51e-5 (decoys)',
          scope: 'All 3 ensemble CNNs + 3D Gaussian gridding (grid relRMS 1.72e-7..1.35e-6)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 153 (Dawn Vulkan)',
        },
        latencyHint: '65.8–68.9 ms warm (3-model ensemble)',
      },
    ],
    upstreamRepo: 'https://github.com/gnina/gnina',
    upstreamCommit: '97fa6bcc465d62b40d87ccc85d3c53e9921a7cc0',
    weightsRepo: 'https://huggingface.co/ramithuh/gnina-webgpu',
    weightsRevision: 'a08e4c569af1',
    license: 'Dual Apache-2.0 / GPLv2 (gnina/gnina 1.3 · WebGPU port ramithuh/gnina-webgpu)',
    paperUrl: 'https://doi.org/10.1186/s13321-025-00973-x',
    citation:
      'McNutt, Li, Meli, Aggarwal & Koes (2025) GNINA 1.3: the next increment in molecular docking with deep learning, Journal of Cheminformatics 17, 28.',
    limitations: [
      'Flexible-ligand docking (MC + BFGS over rigid-body + rotatable torsions with 3-model WebGPU CNN rescoring) is verified on blinded redocking benchmarks (184L 2-rotor: 0.51 Å top-1 in 1.43 s; 10GS 13-rotor: 1.86 Å top-1 in 2.72 s on GB10) with a rigid receptor (flexible receptor sidechains are not enabled).',
      'Docking requires a 3D ligand conformer (holo ligand, RCSB CCD ideal 3D SDF code like BTN/ATP/I4B, or pasted 3D SDF/MOL2) — raw 2D SMILES strings are not converted to 3D conformers in-browser.',
      'CNN rescoring grids cover a 24 Å × 24 Å × 24 Å box (48³ voxels at 0.5 Å) centered on the ligand centroid; atoms outside the box do not enter the CNN grid.',
      'Water/buffer HETATMs are excluded automatically while monoatomic catalytic metals (e.g. ZN, MG, FE) are kept in the receptor by default.',
    ],
  },

  'rfdiffusion-webgpu': {
    id: 'rfdiffusion-webgpu',
    adapterId: 'rfdiffusion',
    displayName: 'RFdiffusion (Base)',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-output-row I8 linear matrices + colocated F32 scales; F32 embeddings, norms & SE(3) radial/fiber tensors (3 shards, 69.06 MB; 5,998 tensors, 59.81M params)',
        approxSizeMB: 69,
        parityVsPytorchFp32: {
          metric: 'WebGPU final xyz / N-CA-C-O relRMS vs matching-precision PyTorch/DGL',
          value: '0.000e+00 (xyz) · ≤ 3.2e-8 (N/CA/C/O) across unconditional, motif & C3 symmetry',
          scope: 'L=24 mode matrix + L=64 unconditional & 3-step trajectories (t=50,49,48)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: 'Hardware WebGPU packed I8 with F32 accumulation',
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'Packed F16 linear matrices decoded on the fly in WGSL with F32 accumulation (6 shards, 125.19 MB)',
        approxSizeMB: 125,
        parityVsPytorchFp32: {
          metric: 'WebGPU final xyz / N-CA-C-O relRMS vs matching-precision PyTorch/DGL',
          value: '0.000e+00 (xyz) · 2.49e-8 (N/CA/C/O)',
          scope: 'L=24 mode matrix + L=64 unconditional & 3-step trajectories',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 tensors (10 shards, 240.01 MB; 5,998 tensors); exact PyTorch/DGL parity baseline',
        approxSizeMB: 240,
        parityVsPytorchFp32: {
          metric: 'WebGPU final xyz / N-CA-C-O relRMS vs PyTorch/DGL FP32',
          value: '0.000e+00 (xyz) · 2.14e-8–3.14e-8 (N/CA/C/O) across unconditional, motif & C3 symmetry',
          scope: 'L=24 mode matrix + L=64 unconditional & 3-step trajectories',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/RosettaCommons/RFdiffusion',
    upstreamCommit: '86507b6538f51fce57b5a72477165f03999ed7ae',
    weightsRepo: 'https://huggingface.co/ramithuh/rfdiffusion-webgpu',
    weightsRevision: 'd98f06bf8256',
    license: 'BSD (University of Washington / Institute for Protein Design)',
    paperUrl: 'https://doi.org/10.1038/s41586-023-06415-8',
    citation:
      'Watson et al. (2023) De novo design of protein structure and function with RFdiffusion, Nature 620, 1089–1100.',
    limitations: [
      'Uses the Base_ckpt.pt backbone checkpoint; pair with ProteinMPNN / SolubleMPNN downstream for sequence design.',
      'Symmetry modes require total residue length divisible by the point-group copy count (auto-rounded in the worker).',
    ],
  },

  'rfd3-webgpu': {
    id: 'rfd3-webgpu',
    adapterId: 'rfd3',
    displayName: 'RFdiffusion3 (All-Atom)',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp16',
        label: 'FP16 (Recommended)',
        quantizationDetail:
          'Packed 2×F16 linear matrices decoded on the fly in WGSL with F32 accumulation; F32 norms, embeddings & Fourier parameters (14 shards, 336.89 MB; 168.04M params, 807 tensors)',
        approxSizeMB: 337,
        parityVsPytorchFp32: {
          metric: 'WebGPU all-atom coordinate maxAbsDiff / RMSE / cosineSim vs PyTorch FP32 (and matching FP16)',
          value: '4.53e-3 Å maxAbsDiff · 1.41e-3 Å RMSE · 0.99999978 min cosSim vs FP32 (2.74e-5 Å vs quantized PyTorch)',
          maxAbsDiff: '4.531860e-3 Å (vs FP32) · 2.741814e-5 Å (vs FP16 PyTorch)',
          scope: '14 conditioned modes (monomer, atomic motif, unindexed, binder, ligand/ATP, DNA, RNA, cyclic, H-bond, partial, Cn symmetry); 64 aa × 50 steps in 5.59 s (~99 ms/step, 1.45 GB peak buffers)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: '~99 ms/step on GB10 (64 aa, 50 steps in 5.6 s)',
      },
      {
        id: 'int8',
        label: 'INT8 (Compact / Experimental)',
        quantizationDetail:
          'Packed 4×I8 linear matrices + per-output-row F32 scales; F32 norms & embeddings (7 shards, 170.39 MB; 168.04M params)',
        approxSizeMB: 170,
        parityVsPytorchFp32: {
          metric: 'WebGPU all-atom coordinate maxAbsDiff vs PyTorch FP32 (and matching INT8 PyTorch)',
          value: '4.49e-1 Å maxAbsDiff · 1.24e-1 Å RMSE · 0.99860 min cosSim vs FP32 (1.75e-4 Å vs quantized PyTorch)',
          maxAbsDiff: '4.487474e-1 Å (vs FP32) · 1.749992e-4 Å (vs INT8 PyTorch)',
          scope: '64 aa × 50 steps in 5.54 s (~101 ms/step, 1.28 GB peak buffers); kernels match quantized PyTorch',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        caveat:
          'Experimental: INT8 kernels agree closely with quantized PyTorch, but weight quantization noticeably alters coordinates and predicted sequences compared to FP16/FP32. Use FP16 for best stereochemistry.',
      },
      {
        id: 'fp32',
        label: 'FP32 (Reference)',
        quantizationDetail:
          'Reference F32 tensors (29 shards, 672.28 MB; 806 sharded tensors + 1 manifest constant); exact PyTorch FP32 parity baseline',
        approxSizeMB: 672,
        parityVsPytorchFp32: {
          metric: 'WebGPU all-atom coordinate maxAbsDiff / RMSE / cosineSim vs PyTorch FP32',
          value: '1.91e-5 Å maxAbsDiff · 6.27e-6 Å RMSE · 0.99999999999569 min cosSim across all 14 conditioned tasks',
          maxAbsDiff: '1.907349e-5 Å',
          scope: 'Full 14-case conditioned denoiser matrix + shared-draw trajectories on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/RosettaCommons/foundry',
    upstreamCommit: 'a13b299a05897b951ea28b65e977eebb984380bc',
    weightsRepo: 'https://huggingface.co/ramithuh/rfd3-webgpu',
    weightsRevision: 'd318c4b6acb601f56b85b1a3e8fb565682cd7360',
    license: 'BSD-3-Clause (RosettaCommons Foundry / Baker Lab, IPD) · Apache-2.0 (kernel utilities)',
    paperUrl: 'https://doi.org/10.1101/2025.09.18.676967',
    citation:
      'Butcher et al. (2025) De novo design of all-atom biomolecular interactions with RFdiffusion3 (Baker Lab / RosettaCommons Foundry).',
    limitations: [
      'Dense all-atom pair activations scale quadratically with atom count (14 atoms/residue); browser runs are bounded by maxStorageBufferBindingSize (recommended ≤120–160 aa depending on GPU).',
      'FP16 (~337 MB) is recommended as default; INT8 (~170 MB) is experimental and alters coordinates/sequences due to quantization.',
      'Small-molecule conditioning uses explicit 3D ligand coordinates (or built-in reference conformers for ATP, ZN, DNA/RNA); raw 2D SMILES are not converted in-browser.',
    ],
  },

  'boltzgen-webgpu': {
    id: 'boltzgen-webgpu',
    adapterId: 'boltzgen',
    displayName: 'BoltzGen-1',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Packed 4×I8 matrices + per-output-row F32 scales; F32 norms & embeddings (diverse / adherence, 482 MB resident GPU weights, 64 Pairformer + 24 DiffusionTransformer blocks)',
        approxSizeMB: 482,
        parityVsPytorchFp32: {
          metric: 'WebGPU all-atom coordinate relRMS vs matching-precision PyTorch (no rigid alignment)',
          value: '2.514e-5 (uncond L=8) · 7.424e-6 (uncond L=24) · 8.907e-6 (binder 1CRN)',
          maxAbsDiff: '6.061e-4 Å (L=8) · 2.213e-4 Å (L=24) · 1.822e-4 Å (binder)',
          scope: 'Dynamic lengths, steps & recycles; 1,806 WGSL variants verified via wgpu/Naga + Chromium Vulkan',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'Packed 2×F16 matrices decoded on the fly in WGSL with F32 accumulation (diverse / adherence, 950 MB resident GPU weights)',
        approxSizeMB: 950,
        parityVsPytorchFp32: {
          metric: 'WebGPU all-atom coordinate relRMS vs matching-precision PyTorch',
          value: '2.503e-5 (uncond L=8) · 5.643e-6 (L=24) · 1.449e-5 (binder) · 7.502e-6 (motif L=16, r=1)',
          maxAbsDiff: '6.299e-4 Å (L=8) · 2.022e-4 Å (L=24) · 1.221e-4 Å (motif)',
          scope: 'Dynamic lengths, steps & recycles on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 tensors (1,986 MB resident GPU weights); exact upstream BoltzGen-1 parity baseline',
        approxSizeMB: 1986,
        parityVsPytorchFp32: {
          metric: 'WebGPU all-atom coordinate relRMS vs PyTorch FP32 (no rigid alignment)',
          value: '1.739e-5 / 2.748e-6 (diverse/adherence L=8) · 5.101e-6 / 6.034e-6 (L=24) · 2.395e-5 / 1.045e-5 (binder)',
          maxAbsDiff: '5.386e-4 Å (diverse binder) · 1.395e-4 Å (adherence binder)',
          scope: 'L=8, 24 dynamic lengths & multi-step trajectories on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/HannesStark/boltzgen',
    upstreamCommit: '6472b44e8072187e6eaa51271ae6838245206013',
    weightsRepo: 'https://huggingface.co/ramithuh/boltzgen-webgpu',
    weightsRevision: '6193f31710d0',
    license: 'MIT (Hannes Stärk / BoltzGen)',
    paperUrl: 'https://doi.org/10.1101/2025.11.20.689494',
    citation:
      'Stärk et al. (2025) BoltzGen: Toward Universal Binder Design (HannesStark/boltzgen).',
    limitations: [
      'Outputs backbone N/CA/C/O geometry for designed residues (plus full target sidechains); wire ProteinMPNN / LigandMPNN downstream for sequence assignment.',
      'Pairformer triangle attention scales cubically with total token count; keep binder + target lengths moderate in browser VRAM.',
    ],
  },

  'artios-backbone-webgpu': {
    id: 'artios-backbone-webgpu',
    adapterId: 'artios-backbone',
    displayName: 'ArtiosBackbone (All-Atom EDM Diffusion)',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-output-row I8 matrices + F32 scales, F32 norms/biases/embeddings (131.3 MiB; 6 shards ≤ 25 MiB, 270 tensors, 136.67M params, exported from Ligo-Biosciences/ArtiosBackbone @ 3b8939e37aff1544cb74937bad3516673c9914ad `280000_ema_0.9999.pt`)',
        approxSizeMB: 131.3,
        parityVsPytorchFp32: {
          metric: 'WebGPU denoised-coordinate relRMS vs the real PyTorch FP32 oracle',
          value: '8.10e-3 cold / 8.31e-3 with Kabsch-aligned self-conditioning',
          scope: 'Released 136.7M checkpoint, cold and self-conditioned denoise steps on the oracle motif+ligand fixture',
          hardware: 'NVIDIA GB10 (ARM64), Chromium headless (Dawn Vulkan)',
        },
        latencyHint: '13.7 ms median per denoise step at 256 tokens / 2048 atoms (≈2.7 s for a 200-step trajectory)',
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'Packed 2×F16 linear matrices + F32 norms/biases/embeddings (260.7 MiB; 11 shards, 270 tensors, 136.67M params)',
        approxSizeMB: 260.7,
        parityVsPytorchFp32: {
          metric: 'WebGPU denoised-coordinate relRMS vs the real PyTorch FP32 oracle',
          value: '2.95e-4 cold / 4.96e-4 with Kabsch-aligned self-conditioning',
          scope: 'Released 136.7M checkpoint, cold and self-conditioned denoise steps on the oracle motif+ligand fixture',
          hardware: 'NVIDIA GB10 (ARM64), Chromium headless (Dawn Vulkan)',
        },
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 tensors (521.4 MiB; 23 shards, 270 tensors, 136.67M params) — matches the released checkpoint bit-for-bit after dequantization',
        approxSizeMB: 521.4,
        parityVsPytorchFp32: {
          metric: 'WebGPU denoised-coordinate relRMS vs the real PyTorch FP32 oracle',
          value: '1.32e-6 cold / 1.11e-6 with Kabsch-aligned self-conditioning',
          scope: 'Released 136.7M checkpoint on the oracle motif+ligand fixture (full DiffusionModule forward, 16 DiT blocks)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium headless (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/Ligo-Biosciences/artios',
    weightsRepo: 'https://huggingface.co/ramithuh/artios-webgpu',
    license: 'Apache-2.0 (Ligo Biosciences / Artios; derivative of ByteDance Protenix, Apache-2.0)',
    citation:
      'Ligo Biosciences (2026) ArtiosBackbone: all-atom motif-scaffolding diffusion (Ligo-Biosciences/artios); builds on Chen et al. (2024) Protenix and Abramson et al. (2024) Accurate structure prediction of biomolecular interactions with AlphaFold 3, Nature 630, 493–500.',
    limitations: [
      'The released checkpoint is the diffusion module only (270 `diffusion_module.*` tensors, 136.67M params, 16 AdaLN DiT blocks × 16 heads): there is no confidence head, so designs carry no per-residue confidence and should be validated by folding (LocalFold) and scRMSD scoring downstream.',
      'Reference conformers come from wwPDB CCD ideal coordinates (`pdbx_model_Cartn_*_ideal`) rather than an RDKit ETKDGv3 embedding; for ligands without an ideal conformer, the input structure\'s own conformer is used.',
      'The timestep-independent conditioning cache is computed once per run and shared by every design in the batch.',
      'Generated scaffold positions are emitted as glycine backbone N/CA/C/O — pair with ArtiosPotts / LigandMPNN / ProteinMPNN downstream for sequence design.',
    ],
  },

  'evodiff-webgpu': {
    id: 'evodiff-webgpu',
    adapterId: 'evodiff',
    displayName: 'EvoDiff-Seq (38M)',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Packed 4×I8 Conv1D weights + per-channel F32 scales; F32 embeddings & LayerNorms (2 shards, 38.36 MB; 199 tensors, 37.89M params, 16 ByteNet blocks)',
        approxSizeMB: 38,
        parityVsPytorchFp32: {
          metric: 'WebGPU final logit relRMS vs matching-precision PyTorch',
          value: '1.04e-6 (forward) · 5.05e-7–5.73e-7 (full 24-step & infill replay; exact sequence match)',
          scope: 'Unconditional & motif-infill OA-DM replay; weight quantization logit relRMS 7.06e-3 vs FP32',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'Packed F16 Conv1D matrices decoded in WGSL with F32 accumulation (4 shards, 76.00 MB)',
        approxSizeMB: 76,
        parityVsPytorchFp32: {
          metric: 'WebGPU final logit relRMS vs matching-precision PyTorch',
          value: '9.97e-7 (forward) · 5.41e-7–6.60e-7 (full sampling replay); quantization drift 1.90e-4 vs FP32',
          scope: 'Unconditional & motif-infill OA-DM replay',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 tensors (7 shards, 151.58 MB; 199 tensors, 37.89M params)',
        approxSizeMB: 152,
        parityVsPytorchFp32: {
          metric: 'WebGPU final logit relRMS vs PyTorch FP32',
          value: '9.80e-7 (forward) · 3.90e-7–5.73e-7 (full 24-step & infill replay; exact sequence match)',
          scope: 'Unconditional & motif-infill OA-DM replay on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/microsoft/evodiff',
    upstreamCommit: '33206e99446f799ec11cf6e57d66ffaec837be91',
    weightsRepo: 'https://huggingface.co/ramithuh/evodiff-webgpu',
    weightsRevision: '682460d4262d',
    license: 'MIT (Microsoft EvoDiff code) · CC-BY-4.0 (OA_DM_38M weights, Zenodo 8045076)',
    paperUrl: 'https://doi.org/10.7554/elife.112029',
    citation:
      'Alamdari et al. (2023) Protein generation with evolutionary diffusion: sequence is all you need, bioRxiv / Microsoft Research.',
    limitations: [
      'Pure sequence-space generator (OA-DM 38M); wire into LocalFold (AF2 / Boltz-2 / ESMFold2) downstream to inspect 3D foldability.',
      'Automatically falls back to the pure-JS CPU backend when hardware WebGPU is unavailable.',
    ],
  },

  'la-proteina-webgpu': {
    id: 'la-proteina-webgpu',
    adapterId: 'la-proteina',
    displayName: 'La-Proteina (LD1–LD7 + AE1/AE3)',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Packed 4×I8 LD1+AE1 (~277 MB unconditional) or LD4–LD7+AE3 (~402 MB conditional motif scaffolding) with colocated F32 per-row scales (≤25 MB shards)',
        approxSizeMB: 277,
        parityVsPytorchFp32: {
          metric: 'WebGPU atom37 & sequence logit relRMS vs matching-precision PyTorch',
          value: '≤ 2.2e-5 (LD1+AE1 & LD4–LD7+AE3; 0.156–0.214 Å motif RMSD, 100% motif seq rec)',
          scope: 'LD1+AE1 unconditional + LD4–LD7+AE3 indexed/unindexed all-atom & tip-atom motif scaffolding (~17.6 ms/step on GB10)',
          hardware: 'NVIDIA GB10 (ARM64), Chrome (Dawn Vulkan)',
        },
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'Packed 2×F16 LD1+AE1 (~548 MB) or LD4–LD7+AE3 (~794 MB) matrices unpacked in WGSL with F32 accumulation',
        approxSizeMB: 548,
        parityVsPytorchFp32: {
          metric: 'WebGPU atom37 & sequence logit relRMS vs matching-precision PyTorch',
          value: '≤ 1.8e-5 (LD1+AE1 & LD4–LD7+AE3 end-to-end sampling)',
          scope: 'Unconditional and conditional atomistic motif scaffolding across dynamic lengths',
          hardware: 'NVIDIA GB10 (ARM64), Chrome (Dawn Vulkan)',
        },
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 tensors (~1,095 MB LD1 + AE1); exact upstream La-Proteina parity baseline',
        approxSizeMB: 1095,
        parityVsPytorchFp32: {
          metric: 'WebGPU atom37 & sequence logit relRMS vs PyTorch FP32',
          value: '2.18e-5 (max across LD1/AE1 & LD4–LD7/AE3 GPU parity suites)',
          scope: 'Full velocity network + autoencoder parity on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chrome (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/NVIDIA-BioNeMo/la-proteina',
    upstreamCommit: 'cde5de3ead6e4d76f367da6dc5174be9913ef6ca',
    weightsRepo: 'https://huggingface.co/ramithuh/la-proteina-webgpu',
    weightsRevision: '62b86a5f4531',
    license: 'Apache-2.0 (code) · NVIDIA Open Model License (weights)',
    paperUrl: 'https://arxiv.org/abs/2507.09466',
    citation: 'Geffner et al. (2025) La-Proteina: Atomistic Protein Generation via Partially Latent Flow Matching (NVIDIA BioNeMo).',
    limitations: [
      'Single-chain all-atom co-design (LD1 + AE1) and indexed/unindexed all-atom & tip-atom motif scaffolding (LD4–LD7 + AE3); triangular-attention LD2/LD3 checkpoints are outside this package.',
      'Default browser schedule uses 400 steps matching the upstream flow-matching schedule; lower step counts trade quality for speed.',
    ],
  },

  'proteina-webgpu': {
    id: 'proteina-webgpu',
    adapterId: 'proteina',
    displayName: 'Proteina v1.2 (200M)',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Packed 4×I8 matrices + colocated F32 per-row scales (186 MB; 490 tensors, 191.1M params, 15 transformer blocks)',
        approxSizeMB: 186,
        parityVsPytorchFp32: {
          metric: 'WebGPU Cα trajectory relRMS vs matching-precision PyTorch',
          value: '3.16e-5 (max across FP32/FP16/INT8, L=32/64 ODE & SDE)',
          scope: 'Full 15-block transformer flow matching with register tokens and self-conditioning',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'Packed 2×F16 matrices decoded in WGSL with F32 accumulation (366 MB)',
        approxSizeMB: 366,
        parityVsPytorchFp32: {
          metric: 'WebGPU Cα trajectory relRMS vs matching-precision PyTorch',
          value: '2.40e-5 (L=32/64 ODE & SDE trajectories)',
          scope: 'Proteina v1.2 200M no-triangle checkpoint on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 tensors (730 MB; 490 tensors, 191.1M params)',
        approxSizeMB: 730,
        parityVsPytorchFp32: {
          metric: 'WebGPU Cα trajectory relRMS vs PyTorch FP32',
          value: '3.16e-5 (max across L=32/64 ODE & SDE trajectories)',
          scope: 'Proteina v1.2 200M no-triangle checkpoint on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/NVIDIA-BioNeMo/proteina',
    upstreamCommit: 'a44b407daf6a5358e43cd68907f3e3f1cbc65fdc',
    weightsRepo: 'https://huggingface.co/ramithuh/proteina-webgpu',
    weightsRevision: '0f8cef02cec6',
    license: 'NVIDIA Source Code License (Non-Commercial Research / Evaluation)',
    paperUrl: 'https://arxiv.org/abs/2503.00710',
    citation: 'Geffner et al. (2025) Proteina: Scaling Flow-based Protein Structure Generative Models (NVIDIA BioNeMo).',
    limitations: [
      'Non-commercial research/evaluation license per NVIDIA Source Code License section 3.3.',
      'Generates Cα-only backbones; pair with Cα-ProteinMPNN (family="ca") downstream for sequence design.',
    ],
  },

  'sid-protein-webgpu': {
    id: 'sid-protein-webgpu',
    adapterId: 'sid-protein',
    displayName: 'SiD-Protein (16-Step Distilled)',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Packed 4×I8 matrices + colocated F32 scales (185 MB; 490 tensors, 191.1M params, 16-step distilled checkpoint)',
        approxSizeMB: 185,
        parityVsPytorchFp32: {
          metric: 'WebGPU 16-step Cα coordinate relRMS vs matching-precision PyTorch',
          value: '1.80e-5 (GPU) · 2.44e-5 (CPU)',
          scope: 'L=32/64 distilled 16-step sampling across FP32/FP16/INT8 on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'Packed 2×F16 matrices decoded in WGSL with F32 accumulation (366 MB)',
        approxSizeMB: 366,
        parityVsPytorchFp32: {
          metric: 'WebGPU 16-step Cα coordinate relRMS vs matching-precision PyTorch',
          value: '1.60e-5 (L=32/64 distilled 16-step trajectories)',
          scope: 'Distilled 16-step checkpoint on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 tensors (730 MB; 490 tensors, 191.1M params)',
        approxSizeMB: 730,
        parityVsPytorchFp32: {
          metric: 'WebGPU 16-step Cα coordinate relRMS vs PyTorch FP32',
          value: '1.80e-5 (GPU) · 2.44e-5 (CPU)',
          scope: 'L=32/64 distilled 16-step trajectories on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/LY-Xie/SiD_Protein',
    upstreamCommit: 'dfef6a29d975451144e8b0449c12cbea28b4ae15',
    weightsRepo: 'https://huggingface.co/ramithuh/sid-protein-webgpu',
    weightsRevision: 'd70503f83396',
    license: 'SiD-Protein / Proteina License (see LICENSE_SID and LICENSE_PROTEINA)',
    paperUrl: 'https://arxiv.org/abs/2510.03095',
    citation: 'Xie et al. (2025) SPID / SiD-Protein: Distilled Protein Backbone Generation, arXiv:2510.03095.',
    limitations: [
      'Generates Cα-only backbones; pair with Cα-ProteinMPNN (family="ca") downstream for sequence design.',
      'Trained for fast 16-step distilled sampling rather than multi-hundred-step ODE integration.',
    ],
  },

  'genie2-webgpu': {
    id: 'genie2-webgpu',
    adapterId: 'genie2',
    displayName: 'Genie 2',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'Packed 2×F16 2D linear matrices + F32 norms/biases/IPA heads (31 MB; 396 tensors, 15.73M params, epoch-40)',
        approxSizeMB: 31,
        parityVsPytorchFp32: {
          metric: 'WebGPU Cα coordinate relRMS vs canonical-quaternion PyTorch',
          value: '6.36e-7 (max across all 6 FP16 unconditional/single/multi-motif trajectories)',
          scope: 'L=24/48 unconditional, single-motif & multi-motif trajectories (canonical rot_to_quat sign)',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-row 4×I8 matrices + F32 scales (16 MB; single shard)',
        approxSizeMB: 16,
        parityVsPytorchFp32: {
          metric: 'WebGPU Cα coordinate relRMS vs canonical-quaternion PyTorch',
          value: '7.07e-7 (max across all 6 INT8 trajectories)',
          scope: 'L=24/48 unconditional, single-motif & multi-motif trajectories',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 tensors (61 MB; 396 tensors, 15.73M params, epoch-40)',
        approxSizeMB: 61,
        parityVsPytorchFp32: {
          metric: 'WebGPU Cα coordinate relRMS vs canonical-quaternion PyTorch FP32',
          value: '6.79e-7 (max across all 6 FP32 trajectories)',
          scope: 'L=24/48 unconditional, single-motif & multi-motif trajectories',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/aqlaboratory/genie2',
    upstreamCommit: '9a954578f7b5a39552545eebc6d4794447794c87',
    weightsRepo: 'https://huggingface.co/ramithuh/genie2-webgpu',
    weightsRevision: 'a0417d6d5d71',
    license: 'Apache-2.0 (AlQuraishi Lab / Genie 2)',
    paperUrl: 'https://arxiv.org/abs/2405.15489',
    citation: 'Lin et al. (2024) Out of Many, One: Designing and Scaffolding Proteins at the Scale of the Structural Universe with Genie 2, arXiv:2405.15489.',
    limitations: [
      'Generates Cα-only backbones; pair with Cα-ProteinMPNN (family="ca") downstream for sequence design.',
      'Uses deterministic quaternion sign canonicalization (matching genie3-webgpu) to eliminate LAPACK eigh sign flips.',
    ],
  },

  'frameflow-webgpu': {
    id: 'frameflow-webgpu',
    adapterId: 'frameflow',
    displayName: 'FrameFlow',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'Packed 2×F16 matrices + F32 norms/biases (33 MB; 382 tensors, 16.78M params, published PDB checkpoint)',
        approxSizeMB: 33,
        parityVsPytorchFp32: {
          metric: 'WebGPU SE(3) frame & backbone coordinate relRMS vs matching-precision PyTorch',
          value: '5.61e-5 (max across L=32/64, T=2/20, FP32/FP16/INT8 & fixed-frame motif)',
          scope: '8/8 CPU+GPU tests & 22/22 Naga-validated shaders on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-row 4×I8 matrices + colocated F32 scales (17 MB; single shard)',
        approxSizeMB: 17,
        parityVsPytorchFp32: {
          metric: 'WebGPU SE(3) backbone coordinate relRMS vs matching-precision PyTorch',
          value: '4.90e-5 (L=32/64 SE(3) flow trajectories)',
          scope: 'Published FrameFlow PDB checkpoint on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 tensors (64 MB; 382 tensors, 16.78M params)',
        approxSizeMB: 64,
        parityVsPytorchFp32: {
          metric: 'WebGPU SE(3) backbone coordinate relRMS vs PyTorch FP32',
          value: '5.61e-5 (max across L=32/64, T=2/20 & motif trajectories)',
          scope: 'Published FrameFlow PDB checkpoint on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/microsoft/protein-frame-flow',
    upstreamCommit: 'f50d8dbbdae827be291e9f73d732b61b195f8816',
    weightsRepo: 'https://huggingface.co/ramithuh/frameflow-webgpu',
    weightsRevision: '33f69a3d1e66',
    license: 'MIT (Microsoft FrameFlow) · Apache-2.0 (OpenFold utilities)',
    paperUrl: 'https://arxiv.org/abs/2310.05297',
    citation: 'Yim et al. (2023) Fast protein backbone generation with SE(3) flow matching, arXiv:2310.05297.',
    limitations: [
      'Outputs 5-atom alanine backbones (N, CA, C, O, CB); wire ProteinMPNN / SolubleMPNN downstream to design sequences.',
      'Unconditional PDB checkpoint; amortized motif scaffolding requires a separate upstream checkpoint.',
    ],
  },

  'foldflow2-webgpu': {
    id: 'foldflow2-webgpu',
    adapterId: 'foldflow2',
    displayName: 'FoldFlow 2 (ReFT + ESM-2)',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Packed 4×I8 FoldFlow 2 ReFT + frozen ESM-2 650M matrices with F32 scales (644 MB; 1,065 tensors, 670.5M params)',
        approxSizeMB: 644,
        parityVsPytorchFp32: {
          metric: 'WebGPU 5-atom backbone & ESM-2 representation relRMS vs matching-precision PyTorch',
          value: '8.91e-5 (GPU across 149 checks) · 7.06e-5 (CPU across 48 checks)',
          scope: 'Full ESM-2 650M + multimodal triangular trunk + SE(3) structure decoder on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'Packed 2×F16 FoldFlow 2 ReFT + frozen ESM-2 650M matrices (1,340 MB; 68 shards)',
        approxSizeMB: 1340,
        parityVsPytorchFp32: {
          metric: 'WebGPU 5-atom backbone relRMS vs matching-precision PyTorch',
          value: '7.40e-5 (unconditional & sequence-conditioned trajectories)',
          scope: 'Full FoldFlow 2 ReFT + ESM-2 650M on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 tensors (2,558 MB; 1,065 tensors, 670.5M params)',
        approxSizeMB: 2558,
        parityVsPytorchFp32: {
          metric: 'WebGPU 5-atom backbone & ESM-2 representation relRMS vs PyTorch FP32',
          value: '8.91e-5 (GPU across 149 checks) · 7.06e-5 (CPU across 48 checks)',
          scope: 'Full FoldFlow 2 ReFT + ESM-2 650M on hardware WebGPU',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/DreamFold/FoldFlow',
    upstreamCommit: '9d2c260813da3c9a2bc944973953f63ea6d71203',
    weightsRepo: 'https://huggingface.co/ramithuh/foldflow2-webgpu',
    weightsRevision: '59cd75ae7a8a',
    license: 'CC BY-NC 4.0 (DreamFold FoldFlow 2 weights) · MIT (ESM-2 650M)',
    paperUrl: 'https://doi.org/10.52202/079017-1039',
    citation: 'Huguet et al. (2024) Sequence-Augmented SE(3)-Flow Matching For Conditional Protein Generation, NeurIPS 2024.',
    limitations: [
      'Non-commercial CC BY-NC 4.0 license per DreamFold/FoldFlow.',
      'Includes frozen ESM-2 650M (~644 MB INT8 download); runs ESM-2 once per generation before the 50-step SE(3) flow loop.',
    ],
  },

  'admet-ai-webgpu': {
    id: 'admet-ai-webgpu',
    adapterId: 'admet-ai',
    displayName: 'ADMET-AI',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          '10-model Chemprop v2 D-MPNN ensemble (5 classification × 31 tasks + 5 regression × 10 tasks; 6 shards, 6.50 MB; F16 weights with F32 accumulation)',
        approxSizeMB: 6.5,
        parityVsPytorchFp32: {
          metric: 'WebGPU 41-endpoint output relRMS vs PyTorch FP32',
          value: '4.317e-5 (weight relRMS 2.100e-4; maxAbsErr 7.469e-3)',
          scope: 'All 41 ADMET endpoints across reference drug SMILES',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: '~4.6 ms warm (single molecule)',
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-output-row I8 weights + colocated F32 scales (2 shards, 3.31 MB)',
        approxSizeMB: 3.3,
        parityVsPytorchFp32: {
          metric: 'WebGPU 41-endpoint output relRMS vs PyTorch FP32',
          value: '2.167e-3 (weight relRMS 1.226e-2; maxAbsErr 3.487e-1 on PPBR_AZ scale)',
          scope: 'All 41 ADMET endpoints across reference drug SMILES',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 Chemprop v2 ensemble (10 shards, 12.97 MB; bit-exact checkpoint reload)',
        approxSizeMB: 13.0,
        parityVsPytorchFp32: {
          metric: 'WebGPU 41-endpoint output relRMS vs PyTorch FP32',
          value: '< 1e-4 (bit-exact export round-trip, relRMS 0.000e+00)',
          scope: 'All 41 ADMET endpoints across reference drug SMILES',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/swansonk14/admet_ai',
    upstreamCommit: 'c65bf0418e19c65d7228f9e40da5d0152aade756',
    weightsRepo: 'https://huggingface.co/ramithuh/admet-ai-webgpu',
    weightsRevision: 'cd5944faf439',
    license: 'MIT (swansonk14/admet_ai · WebGPU port ramithuh/admet-ai-webgpu)',
    paperUrl: 'https://doi.org/10.1093/bioinformatics/btae416',
    citation:
      'Swanson et al. (2024) ADMET-AI: a machine learning ADMET platform for evaluation of large-scale chemical libraries, Bioinformatics 40(7), btae416.',
    limitations: [
      'Accepts small-molecule SMILES strings; RDKit 2D physicochemical descriptors are not appended (uses the pure graph Chemprop v2 D-MPNN ensemble).',
      'Predictions are statistical TDC-trained estimates and should not replace experimental ADMET assays.',
    ],
  },

  'aimnet2-webgpu': {
    id: 'aimnet2-webgpu',
    adapterId: 'aimnet2',
    displayName: 'AIMNet2 (wB97M-D3 MLIP)',
    status: 'live',
    activePrecisionId: 'fp32',
    precisions: [
      {
        id: 'fp32',
        label: 'FP32 (4× Ensemble)',
        quantizationDetail:
          '4-member AIMNet2 ωB97M-D3 ensemble (4 × 8.82 MB FP32 WGSL shards + 117.8 KB DFT-D3BJ table = 35.4 MB; FP64 energy totals, SAE, and DFT-D3 on CPU; analytic VJP forces in 1 GPU submit)',
        approxSizeMB: 35.4,
        parityVsPytorchFp32: {
          metric: 'WebGPU 4-member ensemble vs live PyTorch FP32 (worst of 10 molecules, all 14 elements, Q ∈ {-1, 0, +1})',
          value: 'max |ΔE| = 5.51e-6 eV · max |ΔF| = 6.92e-6 eV/Å · max |Δq| = 3.09e-7 e · max |Δσ_E| = 3.07e-6 eV',
          scope: 'Aspirin, Pyridinium (+1), Acetate (-1), Glycine zwitterion, CFClBrI, Imatinib (N=68), B/Si/P/S/As/Se organoelements; L-BFGS relaxed aspirin |ΔE|=4.13e-6 eV, RMSD=1.32e-3 Å',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 153 (Dawn Vulkan)',
        },
        latencyHint: '~3.3 ms/step (m0) · ~6.6–10.9 ms/step (4× ens) · ~690 ms full 207-step aspirin L-BFGS',
      },
    ],
    upstreamRepo: 'https://github.com/isayevlab/aimnetcentral',
    upstreamCommit: 'isayevlab/aimnet2-wb97m-d3',
    weightsRepo: 'https://huggingface.co/ramithuh/aimnet2-webgpu',
    weightsRevision: 'b94a6f0bb7c1cd6662c2a55e275d2e52ebd45ed9',
    license: 'MIT (isayevlab/aimnetcentral · WebGPU port ramithuh/denovo-webgpu-models)',
    paperUrl: 'https://doi.org/10.1039/D4SC08572H',
    citation:
      'Anstine, D. M., Zubatyuk, R., & Isayev, O. (2025) AIMNet2: a neural network potential to meet your neutral, charged, organic, and elemental-organic needs, Chemical Science 16, 10228–10244.',
    limitations: [
      'Covers 14 elements (H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I) across neutral and charged closed-shell molecules; transition metals and open-shell radicals are not supported.',
      'Requires explicit hydrogens and accurate total net charge (structures missing hydrogens are rejected cleanly rather than returning polyradical energies).',
    ],
  },

  'idpfold2-webgpu': {
    id: 'idpfold2-webgpu',
    adapterId: 'idpfold2',
    displayName: 'IDPFold2 (Ensemble)',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8 (Shared ESM-2 650M + MoE Trunk)',
        quantizationDetail:
          'Per-row symmetric INT8 on large 2D linear weights, FP32 norms/biases/router/registers/embeddings/ODE state: shared ramithuh/esm2-650m-webgpu (33 shards, 622.5 MiB) + ramithuh/idpfold2-webgpu (21 shards, 317.9 MiB) = 940.4 MiB total; ESM-2 disposed before trunk load (peak VRAM 624.6 MiB).',
        approxSizeMB: 940.4,
        parityVsPytorchFp32: {
          metric: 'WebGPU INT8 vs PyTorch INT8 / FP32 (Aβ40 L=40 monomer, homodimer L=80, 4mvl L=228 multimer; 200 Euler steps)',
          value: '1-step relRMS 5.6e-7–3.0e-6 (vs INT8) · 200-step Cα RMSD 1.3e-5–4.0e-4 Å (vs INT8) / 0.040–0.252 Å (vs FP32)',
          scope: 'ESM-2 abeta40 relRMS 2.3e-6 vs INT8 (8.9e-3 vs FP32); Rg 17.17 Å (abeta40), 12.53 Å (homodimer), 16.55 Å (4mvl); mean Cα–Cα 3.80–3.82 Å; 0 NaNs; 0 B VRAM leaked',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 153 (Dawn Vulkan)',
        },
        latencyHint: 'ESM-2 39 ms (L=40) · 200-step sampling 3.66 s (L=40), 5.72 s (L=80), 16.98 s (L=228) on GB10',
      },
    ],
    upstreamRepo: 'https://github.com/Junjie-Zhu/IDPFold2',
    upstreamCommit: 'be66d6ea280e',
    weightsRepo: 'https://huggingface.co/ramithuh/idpfold2-webgpu',
    weightsRevision: 'e4ebdb238223',
    license: 'MIT (code: Junjie-Zhu/IDPFold2, Meta ESM-2 650M, ramithuh/denovo-webgpu-models) · CC BY 4.0 (weights: Zenodo 10.5281/zenodo.18239595)',
    paperUrl: 'https://doi.org/10.1038/s41586-026-11440-4',
    citation:
      'Zhu, J., von Bülow, S., Liu, H., Lindorff-Larsen, K., & Chen, H.-F. (2026) Conformational ensemble prediction for multidomain proteins and complexes, Nature. ESM-2 650M: Lin et al. (2023) Science 379, 1123–1130.',
    limitations: [
      'Outputs Cα-only conformational ensembles (chain into CG2All or PULCHRA for all-atom reconstruction).',
      'Supports canonical 20 amino acids only (no X/B/U/Z/O); separate multimer chains with ":" or "/".',
      'Shared ESM-2 650M encoder shards are fetched from ramithuh/esm2-650m-webgpu@327750502979 and cached in browser OPFS (~622.5 MiB) alongside the 317.9 MiB IDPFold2 trunk.',
    ],
  },

  'stab-ddg-webgpu': {
    id: 'stab-ddg-webgpu',
    adapterId: 'stab-ddg',
    displayName: 'StaB-ddG',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'ProteinMPNN-based StaB-ddG (1,660,485 params, 118 tensors, 1 shard, 3.36 MB per variant: stabddg / stability_finetuned; F16 weights decoded on GPU with F32 accumulation)',
        approxSizeMB: 3.4,
        parityVsPytorchFp32: {
          metric: 'WebGPU traces/dG relRMS vs matching PyTorch (and FP16 vs FP32 ddG)',
          value: '≤ 3.35e-6 vs matching oracle · 1.76e-4–4.30e-3 ddG relRMS vs FP32 (maxAbsDiff ≤ 0.0019 kcal/mol)',
          scope: 'Binding & stability ΔΔG across small_complex, 1C1Y, 1AO7',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: 'Antithetic MC (20 samples, noise 0.1 Å)',
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-output-row I8 weights + colocated F32 scales (1 shard, 1.75 MB per variant)',
        approxSizeMB: 1.8,
        parityVsPytorchFp32: {
          metric: 'WebGPU traces/dG relRMS vs matching PyTorch (and INT8 vs FP32 ddG)',
          value: '≤ 3.35e-6 vs matching oracle · 2.40e-2–1.71e-1 ddG relRMS vs FP32 (maxAbsDiff ≤ 0.173 kcal/mol)',
          scope: 'Binding & stability ΔΔG across small_complex, 1C1Y, 1AO7',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp32',
        label: 'FP32',
        quantizationDetail:
          'Reference F32 weights (1 shard, 6.65 MB per variant); exact PyTorch reload',
        approxSizeMB: 6.7,
        parityVsPytorchFp32: {
          metric: 'WebGPU traces/dG relRMS vs PyTorch FP32',
          value: '≤ 3.35e-6 across encoder, decoder, log_probs & dG',
          scope: 'Binding & stability ΔΔG across small_complex, 1C1Y, 1AO7',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/LDeng0205/StaB-ddG',
    upstreamCommit: 'b19a5d72637a6b581b16f38af39383658e5ae1a5',
    weightsRepo: 'https://huggingface.co/ramithuh/stab-ddg-webgpu',
    weightsRevision: 'd94bd1d5a15d',
    license: 'MIT (StaB-ddG · WebGPU port ramithuh/stab-ddg-webgpu)',
    paperUrl: 'https://arxiv.org/abs/2507.05502',
    citation:
      'Deng, A. et al. (2025) "Predicting mutational effects on protein binding from folding energy" (StaB-ddG), arXiv:2507.05502.',
    limitations: [
      'Mutation indices use 1-based positions within each parsed chain sequence (matching upstream PPIDataset.mutations_to_seq), not PDB author residue numbers when chains have gaps.',
      'Backbone-only estimator (N, Cα, C, O); does not model explicit sidechain repacking or non-protein ligands.',
    ],
  },

  'palm-webgpu': {
    id: 'palm-webgpu',
    adapterId: 'palm',
    displayName: 'PALM',
    status: 'live',
    activePrecisionId: 'fp16',
    precisions: [
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          'ESM-2 8M + 5-fold LightAttention ensemble (PALM / PALM_NNK: 25.3 MB; PALM_NNK_OH OneHot: 0.06 MB; F16 weights with F32 accumulation)',
        approxSizeMB: 25.3,
        parityVsPytorchFp32: {
          metric: 'WebGPU seq_score / residue_scores relRMS vs PyTorch FP32',
          value: 'seq_score 9.338e-5 · residue_scores 1.739e-4 (worst max|Δ| 5.113e-5)',
          scope: 'PALM, PALM_NNK & PALM_NNK_OH across WaltzDB / IAPP / KLVFFAE fixtures',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        latencyHint: 'Single GPU submission for embedder + all 5 folds',
      },
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          'Symmetric per-channel I8 weights + colocated F32 scales (PALM / PALM_NNK: 12.8 MB; PALM_NNK_OH: 0.04 MB)',
        approxSizeMB: 12.8,
        parityVsPytorchFp32: {
          metric: 'WebGPU seq_score / residue_scores relRMS vs PyTorch FP32',
          value: 'seq_score 4.168e-2 · residue_scores 4.601e-2 (binary calls unchanged on all fixtures)',
          scope: 'PALM, PALM_NNK & PALM_NNK_OH across WaltzDB / IAPP / KLVFFAE fixtures',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
        caveat: 'Size/quality trade-off (~2× smaller than FP16); use FP16 for tightest probability parity.',
      },
    ],
    upstreamRepo: 'https://github.com/novonordisk-research/PALM',
    upstreamCommit: '8cf063e614c920baf0398fbafdc4b5b19c9c0a87',
    weightsRepo: 'https://huggingface.co/ramithuh/palm-webgpu',
    weightsRevision: 'c82deba84ae5',
    license: 'MIT (novonordisk-research/PALM · facebook/esm2_t6_8M_UR50D · WebGPU port ramithuh/palm-webgpu)',
    paperUrl: 'https://pubs.acs.org/doi/10.1021/acs.jcim.6c00577',
    citation:
      'Eschbach, E., Deibler, K., Korani, D. & Swanson, S. R. (2025/2026) "Predicting peptide aggregation with protein language model embeddings" (PALM, Novo Nordisk Research), J. Chem. Inf. Model. / bioRxiv.',
    limitations: [
      'Hosted on Hugging Face in FP16 (default) and INT8 precisions across PALM (WaltzDB), PALM_NNK (CANYA), and PALM_NNK_OH (OneHot).',
      'Faithfully reproduces upstream ESM-2 [:seq_len] slicing and eval-mode token_dropout scaling for exact parity with upstream inference.py.',
    ],
  },

  'ablang2-webgpu': {
    id: 'ablang2-webgpu',
    adapterId: 'ablang2',
    displayName: 'AbLang2 / TCRLang',
    status: 'live',
    activePrecisionId: 'int8',
    precisions: [
      {
        id: 'int8',
        label: 'INT8',
        quantizationDetail:
          '44.81M-parameter 12-layer RoPE/SwiGLU paired LM (2 shards, 45.47 MB per variant: ablang2-paired / tcrlang-paired; symmetric per-row I8 + F32 scales & LayerNorm)',
        approxSizeMB: 45.5,
        parityVsPytorchFp32: {
          metric: 'Output relRMS & Pearson r across all Mode Matrix tasks vs PyTorch FP32',
          value: 'relRMS 1.35e-3–6.13e-2 · min Pearson r 0.997899 (GPU vs matching oracle < 1e-4)',
          scope: 'rescoding, seqcoding, likelihood, probability, restore, confidence, pll, cdr_llr on ablang2-paired & tcrlang-paired',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
      {
        id: 'fp16',
        label: 'FP16',
        quantizationDetail:
          '44.81M-parameter 12-layer RoPE/SwiGLU paired LM in F16 (4 shards, 89.86 MB per variant; F32 LayerNorm eps=1e-12 & accumulation)',
        approxSizeMB: 89.9,
        parityVsPytorchFp32: {
          metric: 'Output relRMS & Pearson r across all Mode Matrix tasks vs PyTorch FP32',
          value: 'relRMS 1.06e-5–1.17e-3 · min Pearson r 0.999999 (GPU vs matching oracle < 1e-4)',
          scope: 'rescoding, seqcoding, likelihood, probability, restore, confidence, pll, cdr_llr on ablang2-paired & tcrlang-paired',
          hardware: 'NVIDIA GB10 (ARM64), Chromium 1243 (Dawn Vulkan)',
        },
      },
    ],
    upstreamRepo: 'https://github.com/oxpig/AbLang2',
    upstreamCommit: '586af3083c32b5fb2f0a1c855f2ad4f1cad15ec3',
    weightsRepo: 'https://huggingface.co/ramithuh/ablang2-webgpu',
    weightsRevision: 'f8d2fc71bd47',
    license: 'BSD-3-Clause (oxpig/AbLang2 · WebGPU port ramithuh/ablang2-webgpu)',
    paperUrl: 'https://doi.org/10.1093/bioinformatics/btae618',
    citation:
      'Olsen, Moal & Deane (2024) Addressing the antibody germline bias and its effect on language models for improved antibody design, Bioinformatics 40(11), btae618.',
    limitations: [
      'Hosted on Hugging Face in INT8 (default, ~45.5 MB) and FP16 (~89.9 MB) for both ablang2-paired (VH|VL) and tcrlang-paired (α|β).',
      'Sequence-only paired language model; ANARCI/HMMER alignment (align=True) is not bundled.',
      'In cdr_llr mode, native AbLang2 amino-acid columns (MRHKDESTNQCGPAVIFYWL) are automatically reordered to canonical alphabetical order (ACDEFGHIKLMNPQRSTVWY).',
    ],
  },
};

for (const card of Object.values(MODEL_CARDS)) {
  if (card.adapterId) {
    const envelope = getModelStepPolicy(card.adapterId);
    if (envelope) {
      card.samplingEnvelope = envelope;
    }
  }
}

export function getActivePrecision(card: ModelCardSpec): PrecisionTierSpec {
  return card.precisions.find((p) => p.id === card.activePrecisionId) ?? card.precisions[0];
}

/**
 * Format a concise, zero-clutter trigger pill label for an active model card.
 * Extracts the leading numerical parity figure when verified, or shows an honest runtime badge.
 */
export function formatModelCardPillLabel(card: ModelCardSpec, compact = false): string {
  const active = getActivePrecision(card);
  if (compact) return active.label;

  const parity = active.parityVsPytorchFp32;
  if (!parity) return active.label;

  const sciMatch = parity.value.match(/\b\d+\.\d+e[+-]\d+\b/i);
  if (sciMatch) {
    const isMaxAbs = /maxAbsDiff/i.test(parity.metric);
    return `${active.label} · ${isMaxAbs ? 'maxAbs' : 'relRMS'} ${sciMatch[0]}`;
  }
  return `${active.label} · upstream port`;
}

/**
 * Legacy baseline ModelCardSpec resolver (used by legacy-bridge and as fallback
 * until each adapter extracts its own `plugins/<id>/model-card.ts`).
 */
export function getLegacyModelCardForAdapter(
  adapterId: string,
  params?: Record<string, unknown>,
): ModelCardSpec | null {
  const base =
    MODEL_CARDS[adapterId] ??
    Object.values(MODEL_CARDS).find((c) => c.adapterId === adapterId) ??
    null;
  if (!base) return null;

  let resolved: ModelCardSpec = {
    ...base,
    precisions: base.precisions.map((p) => ({
      ...p,
      parityVsPytorchFp32: p.parityVsPytorchFp32 ? { ...p.parityVsPytorchFp32 } : null,
    })),
    limitations: [...base.limitations],
  };

  if (adapterId === 'localfold-af2' && typeof params?.model === 'string') {
    const modelId = params.model.trim();
    const opt = LOCALFOLD_MODEL_OPTIONS.find((m) => m.id === modelId);
    const meta = LOCALFOLD_CHECKPOINT_META[modelId];
    if (opt) {
      resolved.displayName = `LocalFold · ${opt.shortLabel}`;
      resolved.license = `Beer-Ware (runtime) · ${opt.license} (${opt.shortLabel} weights)`;
      if (opt.family === 'esmfold2') {
        const tower = opt.id === 'ef2-fast-300m' ? '300M' : '600M';
        const size = tower === '300M' ? '257.5' : '351.4';
        resolved.weightsRevision = '7f265c212f30';
        resolved.citation = 'Biohub ESMFold2 Experimental Fast, base' + tower + '-step1500k, with matching ESM-C tower and Synthyra confidence head.';
        resolved.precisions = [{
          id: 'int5',
          label: 'INT5 trunk + INT3 ESM-C',
          approxSizeMB: opt.approxMB,
          quantizationDetail: `INT5 folding trunk with its matched INT3 ESM-C ${tower} tower (${size} MiB combined). Tower revision 71ece3571b80.`,
          parityVsPytorchFp32: null,
        }];
        resolved.limitations = [
          'Folds single/multi-chain proteins and holo complexes (DNA, RNA, and CCD ligands) directly from sequence with no MSA; holo or >2,048-aa inputs automatically raise diffusion to >=64 scheduled steps.',
          'The bundled Synthyra head estimates pLDDT, PAE, and pTM, with ipTM for multichain predictions.',
        ];
        return resolved;
      }
      if (opt.family === 'bioemu2') {
        resolved.weightsRevision = '22aeab93c72c';
        resolved.citation =
          'Microsoft Research BioEmu2 (bioemu2-preview, MIT), converted through af3-any-model and ported to WebGPU by Ovchinnikov, S. (sokrypton/localfold).';
        resolved.precisions = [{
          id: 'int5',
          label: 'INT5 · FP16 GPU',
          approxSizeMB: opt.approxMB,
          quantizationDetail:
            'INT5 little-endian (int5-le) quantized BioEmu2 trunk and dual-stream denoiser (~371 MB download; ~815 MiB resident as FP16 on WebGPU).',
          parityVsPytorchFp32: null,
        }];
        resolved.limitations = [
          'Samples conformational ensembles rather than one best structure: Equilibrium mode draws from the conformational equilibrium distribution, Structure mode sharpens sampling toward a single predicted structure. Every sample is returned as its own conformer.',
          'MD propagation mode starts from a supplied all-atom structure (template port or uploaded PDB/mmCIF whose atoms match the sequence and ligands) and chains frames one lag time apart: Trajectories × Trajectory steps frames, each superposed onto the starting structure. Lag times from 1 ps to 1 ms are accepted (the span of the bundled lag-time embedding); frames are generative samples of the learned propagator, not an integrated physical MD simulation, and no kinetics validation is recorded in-repo.',
          'Inputs: single/multi-chain proteins with optional CCD or SMILES ligands, folded from an MSA (MMseqs2, target-only, or custom .a3m) or single-sequence.',
          'No confidence head: BioEmu2 reports no pLDDT, PAE, pTM, or ipTM, so conformers are unranked and B-factors are written as 0.',
          'Diffusion sampling is stochastic; conformers vary with the seed. denovo.run defaults to 50 diffusion steps (upstream default: 200) and 4 trunk passes (3 recycles).',
          'Default single-sequence mode runs 100% locally; enabling MMseqs2 or Target-Only MSA queries api.colabfold.com with your sequence, and non-standard CCD ligand codes are fetched from files.rcsb.org.',
          'No custom relRMS benchmark against PyTorch FP32 is recorded in-repo; numerical fidelity relies on the upstream sokrypton/localfold INT5 bundle.',
        ];
        return resolved;
      }
      if (resolved.precisions[0]) {
        resolved.precisions[0].approxSizeMB = opt.approxMB;
        if (meta) {
          resolved.precisions[0].quantizationDetail = meta.quantizationDetail;
          if (meta.parityVsPytorchFp32) {
            resolved.precisions[0].parityVsPytorchFp32 = { ...meta.parityVsPytorchFp32 };
          }
          if (meta.clearCaveat) {
            delete resolved.precisions[0].caveat;
          }
        }
      }
      if (meta) {
        resolved.weightsRevision = meta.weightsRevision;
        if (meta.weightsRepo) {
          resolved.weightsRepo = meta.weightsRepo;
        }
        resolved.citation = meta.citation;
        if (meta.paperUrl) {
          resolved.paperUrl = meta.paperUrl;
        }
        resolved.limitations = [meta.familyNote, ...resolved.limitations];
      }
    }
  } else if (adapterId === 'web-protein-mpnn' && typeof params?.family === 'string') {
    const variant = MPNN_VARIANT_OPTIONS.find((v) => v.family === params.family);
    if (variant) {
      resolved.displayName = variant.label;
      if (variant.family === 'ca' && resolved.precisions[0]) {
        resolved.precisions[0].quantizationDetail =
          'Float32 ONNX Cα-only weights (~9.5 MB) executed via ONNX Runtime Web (backend: auto — WebGPU with WASM fallback)';
      }
    }
  } else if (
    adapterId === 'rfd4-proteina' &&
    (params?.mode === 'partial' || params?.mode === 'inverse-folding')
  ) {
    if (resolved.precisions[0]) {
      resolved.precisions[0].approxSizeMB = 469;
      resolved.precisions[0].quantizationDetail =
        'Block-64 INT8 sharded weights (~330 MB trunk + decoder + ~138 MB autoencoder encoder = ~469 MB) uploaded as packed FP16 on WebGPU ({ half: true })';
    }
  } else if (
    (adapterId === 'antifold-esmif1' || adapterId === 'antifold-esmif1-webgpu') &&
    typeof params?.variant === 'string'
  ) {
    if (params.variant === 'esmif1') {
      resolved.displayName = 'ESM-IF1';
      resolved.license = 'MIT (Meta ESM-IF1 & GVP · WebGPU port)';
      resolved.paperUrl = 'https://doi.org/10.1101/2022.04.10.487779';
      resolved.citation =
        'Hsu, C. et al. (2022) "Learning inverse folding from millions of predicted structures" (ESM-IF1), ICML.';
    } else if (params.variant === 'antifold') {
      resolved.displayName = 'AntiFold (Antibody CDRs)';
      resolved.license = 'BSD-3-Clause (AntiFold) · MIT (GVP & WebGPU port)';
      resolved.paperUrl = 'https://doi.org/10.1093/bioadv/vbae202';
      resolved.citation =
        'Høie, M. H. et al. (2024) "AntiFold: Improved antibody structure-based design using inverse folding", Bioinformatics Advances.';
    }
  } else if (
    (adapterId === 'ligandmpnn' || adapterId === 'ligandmpnn-webgpu') &&
    typeof params?.checkpoint === 'string' &&
    params.checkpoint.trim().length > 0
  ) {
    const ckptShort = params.checkpoint.trim().replace(/^ligandmpnn_/, '');
    resolved.displayName = `LigandMPNN (${ckptShort})`;
  }

  if (
    typeof params?.precision === 'string' &&
    resolved.precisions.some((p) => p.id === params.precision)
  ) {
    resolved.activePrecisionId = params.precision;
  }

  return resolved;
}

/**
 * Resolve a ModelCardSpec for a workflow adapter (or direct card ID) with optional
 * parameter-aware specialization. Consults the active PluginRegistry first (so native
 * plugins and future domain models work with zero edits here) and falls back to legacy
 * `MODEL_CARDS`. Returns null for non-ML built-in CPU utilities.
 */
export function getModelCardForAdapter(
  adapterId: string,
  params?: Record<string, unknown>,
): ModelCardSpec | null {
  const plugin = getActivePluginRegistry()?.getPlugin(adapterId);
  if (plugin?.modelCard) {
    const card = plugin.modelCard.resolveCard
      ? plugin.modelCard.resolveCard(params ?? {})
      : plugin.modelCard.staticCard;
    if (card) {
      return card as unknown as ModelCardSpec;
    }
  }
  return getLegacyModelCardForAdapter(adapterId, params);
}
