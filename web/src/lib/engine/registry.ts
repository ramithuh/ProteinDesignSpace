// Static registry of denovo.run node adapters + curated 1-click workflow presets.

import type { AdapterManifest, AdapterParamOption, CampaignState, WorkflowGraph } from './types';
import { validateResidueMappingSyntax } from './param-schema';
import {
  BIOEMU2_DEFAULT_LAG_NS,
  BIOEMU2_DEFAULT_PROPAGATION_STEPS,
  BIOEMU2_DEFAULT_SAMPLES,
  BIOEMU2_MAX_LAG_NS,
  BIOEMU2_MAX_PROPAGATION_STEPS,
  BIOEMU2_MAX_RECYCLES,
  BIOEMU2_MAX_SAMPLES,
  BIOEMU2_MAX_TRAJECTORIES,
  BIOEMU2_MIN_LAG_NS,
  BIOEMU2_MODES,
  isBioemu2PropagationParams,
} from './bioemu2-constants';
import {
  hasInlineTemplateOrExpectation,
  isLocalFoldTemplateCapable,
  localFoldTemplateFamily,
  LocalFoldTemplateError,
  parseRnaTemplateStructure,
  parseTemplateStructure,
  validateDotBracketSecondaryStructure,
} from './localfold-template';
import { ARTIOS_BACKBONE_MANIFEST } from '../plugins/artios-backbone/manifest';
import { ARTIOS_POTTS_MANIFEST } from '../plugins/artios-potts/manifest';
import { PROTON_POTTSMPNN_MANIFEST } from '../plugins/proton-pottsmpnn/manifest';
import { ADMET_AI_MANIFEST } from '../plugins/admet-ai/manifest';
import { AIMNET2_MANIFEST } from '../plugins/aimnet2/manifest';
import { MOLECULE_INPUT_MANIFEST } from '../plugins/molecule-input/manifest';
import { STAB_DDG_MANIFEST } from '../plugins/stab-ddg/manifest';
import { PALM_MANIFEST } from '../plugins/palm/manifest';
import { ABLANG2_MANIFEST } from '../plugins/ablang2/manifest';
import { IDPFOLD2_MANIFEST } from '../plugins/idpfold2/manifest';

export interface Rfd4BenchmarkMeta {
  id: string;
  label: string;
  category: string;
  needsEncoder?: boolean;
}

export const RFD4_BENCHMARK_OPTIONS: Rfd4BenchmarkMeta[] = [
  { id: 'custom_cath_monomer', label: 'CATH 3.40.50 Rossmann Fold (54 aa, α/β)', category: 'Fold' },
  { id: 'uncond_short', label: 'Unconditional Monomer (100 aa)', category: 'Unconditional' },
  { id: 'motif_idx_1prw', label: 'Indexed Motif — 1PRW EF-Hand (76 aa)', category: 'Motif' },
  { id: 'motif_unidx_1prw', label: 'Unindexed Motif — 1PRW EF-Hand', category: 'Motif' },
  { id: 'ppi_pdl1', label: 'PD-L1 PPI Binder with Hotspots', category: 'Binder' },
  { id: 'sm_sam', label: 'SAM Small-Molecule Pocket with H-Bonds', category: 'Ligand' },
  { id: 'dna_7m5w', label: 'DNA-Binding Protein Complex (B-DNA)', category: 'Nucleic Acid' },
  { id: 'partial_diffusion_1prw', label: 'Partial Diffusion — 1PRW (50% noise)', category: 'Partial', needsEncoder: true },
  { id: 'inverse_folding_1prw', label: 'RFD4 Inverse Folding — 1PRW', category: 'InvFold', needsEncoder: true },
];

export interface MpnnVariantMeta {
  id: 'solublempnn' | 'proteinmpnn' | 'ca';
  family: 'solublempnn' | 'proteinmpnn' | 'ca';
  modelName: string;
  label: string;
  shortLabel: string;
  description: string;
  approxMB: number;
  license: string;
}

export const MPNN_VARIANT_OPTIONS: MpnnVariantMeta[] = [
  {
    id: 'solublempnn',
    family: 'solublempnn',
    modelName: 'v_48_020',
    label: 'SolubleMPNN',
    shortLabel: 'SolubleMPNN',
    description: 'Soluble-surface optimized sequence design (recommended for soluble proteins)',
    approxMB: 10,
    license: 'MIT',
  },
  {
    id: 'proteinmpnn',
    family: 'proteinmpnn',
    modelName: 'v_48_020',
    label: 'ProteinMPNN',
    shortLabel: 'ProteinMPNN',
    description: 'Standard backbone-conditioned sequence design',
    approxMB: 10,
    license: 'MIT',
  },
  {
    id: 'ca',
    family: 'ca',
    modelName: 'v_48_020',
    label: 'ProteinMPNN (Cα-only)',
    shortLabel: 'Cα-ProteinMPNN',
    description: 'Sequence design from Cα backbone coordinates only',
    approxMB: 10,
    license: 'MIT',
  },
];

/** Per-family ProteinMPNN checkpoints matching `proteinmpnn-web`'s `MODEL_CATALOG`. */
export const MPNN_CHECKPOINTS_BY_FAMILY: Record<string, AdapterParamOption[]> = {
  solublempnn: [
    { value: 'v_48_020', label: 'v_48_020 (default · 0.20 Å noise)' },
    { value: 'v_48_010', label: 'v_48_010 (0.10 Å noise)' },
  ],
  proteinmpnn: [
    { value: 'v_48_020', label: 'v_48_020 (default · 0.20 Å noise)' },
    { value: 'v_48_010', label: 'v_48_010 (0.10 Å noise)' },
    { value: 'v_48_002', label: 'v_48_002 (0.02 Å noise)' },
    { value: 'v_48_030', label: 'v_48_030 (0.30 Å noise)' },
  ],
  ca: [
    { value: 'v_48_020', label: 'v_48_020 (default · 0.20 Å noise)' },
    { value: 'v_48_010', label: 'v_48_010 (0.10 Å noise)' },
    { value: 'v_48_002', label: 'v_48_002 (0.02 Å noise)' },
  ],
};

export const ESMFOLD2_STEPS = [15, 32, 64, 200] as const;

export {
  BIOEMU2_STEPS,
  BIOEMU2_UPSTREAM_STEPS,
  BIOEMU2_DEFAULT_STEPS,
  BIOEMU2_DEFAULT_RECYCLES,
  BIOEMU2_MAX_RECYCLES,
  BIOEMU2_DEFAULT_SAMPLES,
  BIOEMU2_MAX_SAMPLES,
  BIOEMU2_MODES,
  BIOEMU2_DEFAULT_TRAJECTORIES,
  BIOEMU2_MAX_TRAJECTORIES,
  BIOEMU2_DEFAULT_PROPAGATION_STEPS,
  BIOEMU2_MAX_PROPAGATION_STEPS,
  BIOEMU2_DEFAULT_LAG_NS,
  BIOEMU2_LAG_PRESETS_NS,
  BIOEMU2_MIN_LAG_NS,
  BIOEMU2_MAX_LAG_NS,
} from './bioemu2-constants';

export interface LocalFoldModelMeta {
  id: string;
  label: string;
  shortLabel: string;
  family: 'af2' | 'af2-multimer' | 'af3' | 'esmfold2' | 'bioemu2';
  approxMB: number;
  license: string;
  nonCommercial?: boolean;
  /** Pair-track channel width (`c_z`) governing storage-buffer binding ceiling. */
  pairChannels?: number;
  /** Diffusion/structural token multiplier relative to residue count (e.g. `2` for OpenDDE). */
  tokenExpansionFactor?: number;
}

export const LOCALFOLD_MODEL_OPTIONS: LocalFoldModelMeta[] = [
  { id: 'monomer', label: 'AlphaFold2 · Model 1 (pTM)', shortLabel: 'AF2 Model 1', family: 'af2', approxMB: 97, license: 'CC-BY-4.0', pairChannels: 128 },
  { id: 'monomer-2', label: 'AlphaFold2 · Model 2 (pTM)', shortLabel: 'AF2 Model 2', family: 'af2', approxMB: 140, license: 'CC-BY-4.0', pairChannels: 128 },
  { id: 'monomer-3', label: 'AlphaFold2 · Model 3 (pTM, template-free)', shortLabel: 'AF2 Model 3', family: 'af2', approxMB: 140, license: 'CC-BY-4.0', pairChannels: 128 },
  { id: 'monomer-4', label: 'AlphaFold2 · Model 4 (pTM, template-free)', shortLabel: 'AF2 Model 4', family: 'af2', approxMB: 140, license: 'CC-BY-4.0', pairChannels: 128 },
  { id: 'monomer-5', label: 'AlphaFold2 · Model 5 (pTM, template-free)', shortLabel: 'AF2 Model 5', family: 'af2', approxMB: 140, license: 'CC-BY-4.0', pairChannels: 128 },
  { id: 'multimer', label: 'AlphaFold2-Multimer v3 · Model 1', shortLabel: 'AF2-Multimer 1', family: 'af2-multimer', approxMB: 74, license: 'CC-BY-4.0', pairChannels: 128 },
  { id: 'multimer-2', label: 'AlphaFold2-Multimer v3 · Model 2', shortLabel: 'AF2-Multimer 2', family: 'af2-multimer', approxMB: 118, license: 'CC-BY-4.0', pairChannels: 128 },
  { id: 'multimer-3', label: 'AlphaFold2-Multimer v3 · Model 3', shortLabel: 'AF2-Multimer 3', family: 'af2-multimer', approxMB: 118, license: 'CC-BY-4.0', pairChannels: 128 },
  { id: 'multimer-4', label: 'AlphaFold2-Multimer v3 · Model 4', shortLabel: 'AF2-Multimer 4', family: 'af2-multimer', approxMB: 118, license: 'CC-BY-4.0', pairChannels: 128 },
  { id: 'multimer-5', label: 'AlphaFold2-Multimer v3 · Model 5', shortLabel: 'AF2-Multimer 5', family: 'af2-multimer', approxMB: 118, license: 'CC-BY-4.0', pairChannels: 128 },
  { id: 'rosettafold3', label: 'RoseTTAFold3 (RF3)', shortLabel: 'RoseTTAFold 3', family: 'af3', approxMB: 266, license: 'BSD-3-Clause', pairChannels: 128 },
  { id: 'boltz2', label: 'Boltz-2', shortLabel: 'Boltz-2', family: 'af3', approxMB: 364, license: 'MIT', pairChannels: 128 },
  { id: 'openbind0', label: 'OpenBind-0 (OpenFold3 v0.5.0)', shortLabel: 'OpenBind-0', family: 'af3', approxMB: 265, license: 'Apache-2.0', pairChannels: 128 },
  { id: 'protenix2', label: 'Protenix-v2', shortLabel: 'Protenix-v2', family: 'af3', approxMB: 334, license: 'Apache-2.0', pairChannels: 256 },
  { id: 'opendde', label: 'OpenDDE', shortLabel: 'OpenDDE', family: 'af3', approxMB: 473, license: 'Apache-2.0', pairChannels: 384, tokenExpansionFactor: 2 },
  { id: 'mol1', label: 'Mol-1', shortLabel: 'Mol-1', family: 'af3', approxMB: 510, license: 'Apache-2.0', pairChannels: 448 },
  { id: 'nucleo1', label: 'Nucleo (RNA 3D · post-CASP v1.0.3)', shortLabel: 'Nucleo (RNA)', family: 'af3', approxMB: 278, license: 'Apache-2.0', pairChannels: 128 },
  { id: 'intellifold2', label: 'IntelliFold-2', shortLabel: 'IntelliFold-2', family: 'af3', approxMB: 612, license: 'Apache-2.0', pairChannels: 512 },
  { id: 'af3', label: 'AlphaFold 3 (Non-Commercial)', shortLabel: 'AlphaFold 3', family: 'af3', approxMB: 265, license: 'AF3 Non-Commercial', nonCommercial: true, pairChannels: 128 },
  { id: 'ef2-fast-300m', label: 'ESMFold2 Experimental Fast · ESM-C 300M', shortLabel: 'EF2 Fast 300M', family: 'esmfold2', approxMB: 270, license: 'Biohub / Synthyra model terms', pairChannels: 256 },
  { id: 'ef2-fast-600m', label: 'ESMFold2 Experimental Fast · ESM-C 600M', shortLabel: 'EF2 Fast 600M', family: 'esmfold2', approxMB: 368, license: 'Biohub / Synthyra model terms', pairChannels: 256 },
  { id: 'bioemu2', label: 'BioEmu2 (Ensemble)', shortLabel: 'BioEmu2', family: 'bioemu2', approxMB: 371, license: 'MIT', pairChannels: 256 },
];

export const ADAPTER_REGISTRY: Record<string, AdapterManifest> = {
  'pdb-input': {
    id: 'pdb-input',
    displayName: 'Load Structure (PDB / mmCIF)',
    shortName: 'PDB Input',
    stage: 'source',
    runtime: 'cpu-ts',
    estimatedVramMB: 0,
    approxWeightsMB: 0,
    licenseNote: 'Built-in structure parser',
    description:
      'Start with the built-in 53-residue 3-helix bundle or upload/paste any PDB or mmCIF structure for sequence design and structure validation.',
    inputs: {},
    outputs: {
      structure: { type: 'StructureArtifact' },
      sequences: { type: 'SequenceSet', required: false },
    },
    modeParamKey: 'mode',
    modes: [
      {
        id: 'demo-bundle',
        label: 'Built-in 53 aa 3-helix bundle demo',
        description: 'Zero-download 53-residue α-helical demo backbone.',
        requiredInputs: [],
      },
      {
        id: 'pdb-id',
        label: 'Fetch from RCSB PDB ID',
        description: 'Download a PDB or mmCIF structure directly from RCSB PDB by 4-character ID.',
        requiredInputs: [],
      },
      {
        id: 'alphafold-db',
        label: 'Fetch from AlphaFold DB (UniProt ID)',
        description: 'Download a public predicted structure directly from EMBL-EBI AlphaFold DB by UniProt accession (CC-BY-4.0).',
        requiredInputs: [],
      },
      {
        id: 'custom',
        label: 'Upload or paste PDB / mmCIF',
        description: 'Load a local PDB or mmCIF coordinate file or paste ATOM records.',
        requiredInputs: [],
      },
    ],
    paramSchema: [
      {
        key: 'mode',
        label: 'Source',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'demo-bundle',
        options: [
          { value: 'demo-bundle', label: 'Built-in 53 aa 3-helix bundle demo' },
          { value: 'pdb-id', label: 'Fetch from RCSB PDB ID (e.g. 1PRW, 5O45)' },
          { value: 'alphafold-db', label: 'Fetch from AlphaFold DB (UniProt ID, e.g. P69905)' },
          { value: 'custom', label: 'Upload or paste PDB / mmCIF' },
        ],
      },
      {
        key: 'pdbId',
        label: 'RCSB PDB ID',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        placeholder: 'e.g. 1PRW, 5O45, 4JHW',
        modes: ['pdb-id'],
        description: '4-character RCSB PDB identifier to fetch and preview.',
      },
      {
        key: 'uniprotId',
        label: 'UniProt Accession',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        placeholder: 'e.g. P69905, P04637, Q9NZQ7',
        modes: ['alphafold-db'],
        description: 'UniProt accession to fetch from the public AlphaFold Protein Structure Database (CC-BY-4.0).',
      },
      {
        key: 'pdbText',
        label: 'PDB / mmCIF text',
        kind: 'textarea',
        tier: 'primary',
        defaultValue: '',
        placeholder: 'Paste ATOM lines or mmCIF _atom_site block…',
        modes: ['custom'],
        description: 'Raw PDB or mmCIF coordinate content.',
      },
      {
        key: 'cropSegments',
        label: 'Segment / Chain Crop',
        kind: 'residue-list',
        tier: 'primary',
        studioRole: 'crop',
        allowBareChain: true,
        defaultValue: '',
        placeholder: 'e.g. A163-181, A17-132',
        modes: ['pdb-id', 'alphafold-db', 'custom'],
        description: 'Extract exact chains or residue spans while preserving original PDB residue numbers.',
      },
      {
        key: 'filename',
        label: 'Filename',
        kind: 'text',
        tier: 'advanced',
        defaultValue: 'demo_3helix_53aa.pdb',
        modes: ['pdb-id', 'alphafold-db', 'custom'],
        description: 'Display filename for the loaded structure.',
      },
      {
        key: 'benchmarkId',
        label: 'Benchmark Target ID',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        modes: ['pdb-id'],
        description: 'Optional curated benchmark target preset identifier.',
      },
      {
        key: 'fetchedPdbId',
        label: 'Cached Fetched PDB ID',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        modes: ['pdb-id'],
        description: 'RCSB ID matching the currently cached structure text.',
      },
      {
        key: 'fetchedUniProtId',
        label: 'Cached Fetched UniProt ID',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        modes: ['alphafold-db'],
        description: 'UniProt accession matching the currently cached AlphaFold DB structure text.',
      },
    ],
  },
  'molecule-input': MOLECULE_INPUT_MANIFEST,
  'sequence-input': {
    id: 'sequence-input',
    displayName: 'Sequence Input (FASTA)',
    shortName: 'Sequence Input',
    stage: 'source',
    runtime: 'cpu-ts',
    estimatedVramMB: 0,
    approxWeightsMB: 0,
    licenseNote: 'Built-in sequence parser',
    description:
      'Paste one or more protein, RNA, or DNA sequences (plain text or FASTA) to fold directly with LocalFold (including Nucleo for RNA 3D) without running an upstream backbone generator.',
    inputs: {},
    outputs: {
      sequences: { type: 'SequenceSet' },
    },
    paramSchema: [
      {
        key: 'polymerType',
        label: 'Polymer Type',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'auto',
        options: [
          { value: 'auto', label: 'Auto (Protein / RNA)' },
          { value: 'protein', label: 'Protein (20 AA)' },
          { value: 'rna', label: 'RNA (A/C/G/U/N)' },
          { value: 'dna', label: 'DNA (A/C/G/T/N)' },
        ],
        description: 'Select polymer alphabet or auto-detect U-containing RNA chains alongside protein chains.',
      },
      {
        key: 'sequence',
        label: 'Sequence (plain or multi-FASTA)',
        kind: 'textarea',
        tier: 'primary',
        defaultValue: 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE',
        placeholder: '>seq1\nMKTAYIAKQRQISFVK... or GGCGUAAGCUUCGGCUGCUUACGGCC',
        description: 'Use standard 20 amino acids or RNA/DNA bases (A/C/G/U/N or A/C/G/T/N); separate multiple chains with ":" or "/".',
      },
      {
        key: 'label',
        label: 'Sequence Label',
        kind: 'text',
        tier: 'advanced',
        defaultValue: 'custom-seq-1',
        placeholder: 'custom-seq-1',
        description: 'Identifier assigned when pasting a plain (non-FASTA) sequence.',
      },
    ],
  },
  'rfd4-proteina': {
    id: 'rfd4-proteina',
    displayName: 'RFD4-Proteina',
    shortName: 'RFD4-Proteina',
    stage: 'generate',
    runtime: 'wgsl-custom',
    estimatedVramMB: 900,
    approxWeightsMB: 330,
    licenseNote: 'MIT code (sokrypton/rfd4-proteina-webgpu); NVIDIA RFD4-Proteina weights',
    description:
      'All-atom backbone and sequence co-design via flow matching (Baker Lab / NVIDIA). Supports unconditional monomers, motif scaffolding, PPI binders, H-bonds, CATH folds, partial diffusion, and inverse folding.',
    inputs: {
      structure: { type: 'StructureArtifact', required: false },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
      sequences: { type: 'SequenceSet' },
    },
    modeParamKey: 'mode',
    modes: [
      {
        id: 'unconditional',
        label: 'Unconditional Monomer',
        description: 'Generate a de novo monomer backbone and sequence (with optional CATH fold conditioning).',
        requiredInputs: [],
      },
      {
        id: 'motif',
        label: 'Motif Scaffolding (fixed residues)',
        description: 'Scaffold fixed functional motif spans from a wired template structure.',
        requiredInputs: ['structure'],
      },
      {
        id: 'binder',
        label: 'PPI Binder (target + hotspots)',
        description: 'Design a de novo binder against a locked target chain and binding hotspots.',
        requiredInputs: ['structure'],
      },
      {
        id: 'partial',
        label: 'Partial Diffusion (refine structure)',
        description: 'Encode and partially denoise a wired input backbone (+138 MB structure encoder).',
        requiredInputs: ['structure'],
      },
      {
        id: 'inverse-folding',
        label: 'Inverse Folding (design sequence)',
        description: 'Redesign sequence on a fixed wired input backbone (+138 MB structure encoder).',
        requiredInputs: ['structure'],
      },
      {
        id: 'preset',
        label: 'All-Atom / Built-In Task Preset',
        description: 'Run a curated upstream RFD4 benchmark task (PD-L1 binder, 1PRW motif, SAM pocket, DNA, CATH).',
        requiredInputs: [],
      },
      {
        id: 'conditioned',
        label: 'Conditioned Design (inline / spec)',
        description: 'Custom inline conditioning or external ConditionSpec task.',
        requiredInputs: [],
      },
    ],
    paramSchema: [
      {
        key: 'mode',
        label: 'Design Task',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'unconditional',
        options: [
          { value: 'unconditional', label: 'Unconditional Monomer' },
          { value: 'motif', label: 'Motif Scaffolding (fixed residues)' },
          { value: 'binder', label: 'PPI Binder (target + hotspots)' },
          { value: 'partial', label: 'Partial Diffusion (refine structure)' },
          { value: 'inverse-folding', label: 'Inverse Folding (design sequence)' },
          { value: 'preset', label: 'All-Atom / Built-In Task Preset' },
          { value: 'conditioned', label: 'Conditioned Design (inline / spec)' },
        ],
      },
      {
        key: 'length',
        label: 'Length',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 70,
        min: 30,
        max: 256,
        step: 1,
        unit: 'aa',
        modes: ['unconditional', 'binder', 'motif', 'conditioned'],
        description: 'Target monomer or binder chain length in amino acids.',
      },
      {
        key: 'numDesigns',
        label: 'Backbones',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 16,
        step: 1,
        description: 'Number of independent backbones generated sequentially (weights loaded once).',
      },
      {
        key: 'cathCode',
        label: 'CATH Fold (optional)',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        placeholder: 'e.g. 3.40.50',
        modes: ['unconditional', 'conditioned', 'partial', 'inverse-folding'],
        description: 'Optional CATH topology code to condition secondary-structure architecture.',
      },
      {
        key: 'motifSpan',
        label: 'Fixed Motif Spans',
        kind: 'residue-list',
        tier: 'primary',
        studioRole: 'motif',
        allowBareChain: false,
        defaultValue: '',
        placeholder: 'A16-35, A52-71',
        modes: ['motif', 'conditioned', 'partial', 'inverse-folding'],
        description: 'Template residue spans kept fixed during motif scaffolding.',
      },
      {
        key: 'unindexedMotif',
        label: 'Unindexed motif',
        kind: 'boolean',
        tier: 'primary',
        defaultValue: false,
        modes: ['motif', 'conditioned'],
        description: 'Auto-place catalytic/functional motif residues without fixed sequence positions.',
      },
      {
        key: 'motifAtoms',
        label: 'Motif Atom Subset (optional)',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        placeholder: 'e.g. A102:ND1,CG,CE1; A104:OE1,CD (or TIP / BKBN / ALL)',
        modes: ['motif', 'conditioned', 'partial', 'inverse-folding'],
        description: 'Per-residue catalytic tip-atom subset for coordinate conditioning (C_CRDGRP) while keeping residue-level sequence & index constraints.',
      },
      {
        key: 'lockChain',
        label: 'Target Chain',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        placeholder: 'A',
        modes: ['binder', 'conditioned', 'partial', 'inverse-folding'],
        description: 'Chain ID on the template structure held fixed as the binding target.',
      },
      {
        key: 'hotspots',
        label: 'Binding Hotspots',
        kind: 'residue-list',
        tier: 'primary',
        studioRole: 'hotspot',
        allowBareChain: false,
        defaultValue: '',
        placeholder: 'A54, A56, A66, A115',
        modes: ['binder', 'conditioned', 'partial', 'inverse-folding'],
        description: 'Target interface residues to contact during binder design.',
      },
      {
        key: 'presetId',
        label: 'Built-In All-Atom Task Preset',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'custom_cath_monomer',
        modes: ['preset'],
        options: [
          ...RFD4_BENCHMARK_OPTIONS.map((o) => ({
            value: o.id,
            label: `[${o.category}] ${o.label}`,
          })),
          { value: 'yaml_5o45_binder', label: '[Binder] 5O45 PD-L1 Binder (YAML)' },
        ],
      },
      {
        key: 'partialFraction',
        label: 'Denoising step fraction',
        kind: 'number',
        tier: 'primary',
        defaultValue: 0.5,
        min: 0.05,
        max: 0.95,
        step: 0.05,
        modes: ['partial'],
        upstreamDefaultHint: 'Nonlinear schedule (default: 0.5)',
        description: 'Fraction of the denoising trajectory run during partial diffusion.',
      },
      {
        key: 'contig',
        label: 'Contig (optional override)',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. A17-132,/0,70-70',
        modes: ['motif', 'binder', 'conditioned', 'partial', 'inverse-folding'],
        description: 'Explicit RFD4 contig string overriding automatic length/target synthesis.',
      },
      {
        key: 'nsteps',
        label: 'Steps',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 60,
        min: 50,
        max: 120,
        step: 1,
        upstreamDefaultHint: 'Upstream default: 60 (≥58 recommended)',
        warnBelow: {
          threshold: 58,
          message:
            'Fewer than 58 steps may reduce structure quality in RFD4-Proteina; set Recycle to None if you need faster sampling.',
          fixValue: 60,
        },
        description: 'Number of flow-matching integration steps.',
      },
      {
        key: 'recycleSchedule',
        label: 'Recycle',
        kind: 'select',
        tier: 'advanced',
        defaultValue: 'low',
        upstreamDefaultHint: 'Upstream default: low',
        options: [
          { value: 'none', label: 'None (fastest)' },
          { value: 'low', label: 'Low (balanced)' },
          { value: 'medium', label: 'Medium (higher quality)' },
          { value: 'high', label: 'High (highest fidelity)' },
        ],
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
      {
        key: 'earlyStop',
        label: 'Early stop on convergence',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: false,
        upstreamDefaultHint: 'Off by default',
        description: 'Stop denoising early if backbone Cα displacement converges (disabled in inverse-folding).',
      },
      {
        key: 'hbondMode',
        label: 'H-Bond Constraint',
        kind: 'select',
        tier: 'advanced',
        defaultValue: 'none',
        options: [
          { value: 'none', label: 'None' },
          { value: 'ACCEPTOR', label: 'Acceptor' },
          { value: 'DONOR', label: 'Donor' },
          { value: 'BOTH', label: 'Both' },
        ],
      },
      {
        key: 'hbondSelection',
        label: 'H-Bond Target Atoms',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'B/SAM/*/*',
        description: 'Atom selection string for hydrogen-bond conditioning.',
      },
      {
        key: 'hbondDonorSelection',
        label: 'H-Bond Donor Atoms',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: "A/SAM/*/[N,N6,O2',O3']",
        description: 'Multi-role H-bond donor atom selection (C_HB.DONOR).',
      },
      {
        key: 'hbondAcceptorSelection',
        label: 'H-Bond Acceptor Atoms',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: "A/SAM/*/[O,OXT,O4',N1,N3,N7]",
        description: 'Multi-role H-bond acceptor atom selection (C_HB.ACCEPTOR).',
      },
      {
        key: 'customSpecYaml',
        label: 'Custom constraint spec (YAML / JSON)',
        kind: 'textarea',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'Optional raw RFD4 YAML or JSON spec override.',
        description: 'Full raw RFD4 condition specification in YAML or JSON format.',
      },
    ],
    crossValidate: (p) => {
      const errs: string[] = [];
      const mode = String(p.mode ?? 'unconditional');
      if (
        mode === 'motif' &&
        !String(p.motifSpan ?? '').trim() &&
        !String(p.contig ?? '').trim() &&
        !String(p.customSpecYaml ?? '').trim()
      ) {
        errs.push(
          'RFD4-Proteina motif mode requires a motifSpan (e.g. A16-35), contig, or customSpecYaml specifying motif residues.',
        );
      }
      return errs;
    },
  },
  genie3: {
    id: 'genie3',
    displayName: 'Genie 3',
    shortName: 'Genie 3',
    stage: 'generate',
    runtime: 'wgsl-custom',
    estimatedVramMB: 220,
    approxWeightsMB: 45,
    licenseNote: 'Apache-2.0 (aqlaboratory/genie3 · WebGPU port ramithuh/genie3-webgpu)',
    description:
      'Fast de novo protein Cα backbone diffusion (AlQuraishi Lab · 23.3M parameters). Supports unconditional generation, motif scaffolding, and PPI binder design with Cα backbones and optional single-step sequence prediction.',
    inputs: {
      structure: { type: 'StructureArtifact', required: false },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
      sequences: { type: 'SequenceSet' },
    },
    modeParamKey: 'taskMode',
    modes: [
      {
        id: 'unconditional',
        label: 'Unconditional Monomer',
        description: 'Generate a de novo Cα backbone monomer from scratch.',
        requiredInputs: [],
      },
      {
        id: 'motif',
        label: 'Motif Scaffolding (fixed residues)',
        description: 'Scaffold fixed motif residue spans from a wired protein template.',
        requiredInputs: ['structure'],
      },
      {
        id: 'binder',
        label: 'PPI Binder (target + hotspots)',
        description: 'Design a de novo binder Cα backbone against a locked target chain and hotspots.',
        requiredInputs: ['structure'],
      },
    ],
    paramSchema: [
      {
        key: 'taskMode',
        label: 'Design Task',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'unconditional',
        options: [
          { value: 'unconditional', label: 'Unconditional Monomer' },
          { value: 'motif', label: 'Motif Scaffolding (fixed residues)' },
          { value: 'binder', label: 'PPI Binder (target + hotspots)' },
        ],
      },
      {
        key: 'length',
        label: 'Length',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 80,
        min: 30,
        max: 256,
        step: 1,
        unit: 'aa',
        modes: ['unconditional', 'binder'],
        description: 'Monomer or binder chain length in amino acids.',
      },
      {
        key: 'numDesigns',
        label: 'Backbones',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 16,
        step: 1,
        description: 'Number of independent backbones generated sequentially (weights loaded once).',
      },
      {
        key: 'motifSpan',
        label: 'Fixed Motif Spans',
        kind: 'residue-list',
        tier: 'primary',
        studioRole: 'motif',
        allowBareChain: false,
        defaultValue: '',
        placeholder: 'A16-35, A52-71',
        modes: ['motif'],
        description: 'Template residue ranges held fixed during motif scaffolding.',
      },
      {
        key: 'lockChain',
        label: 'Target Chain',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        placeholder: 'A',
        modes: ['binder'],
        description: 'Target chain ID on the wired template structure.',
      },
      {
        key: 'hotspots',
        label: 'Binding Hotspots',
        kind: 'residue-list',
        tier: 'primary',
        studioRole: 'hotspot',
        allowBareChain: false,
        defaultValue: '',
        placeholder: 'A54, A56, A66, A115',
        modes: ['binder'],
        description: 'Target interface residues to contact during binder design.',
      },
      {
        key: 'nSampleStep',
        label: 'Diffusion steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 100,
        min: 10,
        max: 250,
        step: 10,
        upstreamDefaultHint: 'Upstream default: 100',
        description: 'Number of DDIM reverse-diffusion sampling steps.',
      },
      {
        key: 'contig',
        label: 'Contig (optional override)',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. A17-132,/0,80-80',
        modes: ['motif', 'binder'],
        description: 'Optional explicit contig overriding auto-synthesized linker/binder spans.',
      },
      {
        key: 'directionScale',
        label: 'Direction scale',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 0.8,
        min: 0.0,
        max: 1.5,
        step: 0.1,
        upstreamDefaultHint: 'Upstream default: 0.8',
        description: 'Classifier-free / directional guidance weight (0.0 = unconditional).',
      },
      {
        key: 'noiseScale',
        label: 'Noise scale',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 1.0,
        min: 0,
        max: 1.5,
        step: 0.1,
        upstreamDefaultHint: 'Upstream default: 1.0',
        description: 'Stochastic noise temperature injected during reverse diffusion.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
      {
        key: 'predictSequence',
        label: 'Predict native 1-step sequence',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: true,
        upstreamDefaultHint: 'On by default',
        description: 'Run Genie 3 1-step SequenceNet head (off emits poly-ALA with locked residues preserved).',
      },
    ],
    crossValidate: (p) => {
      const errs: string[] = [];
      const taskMode = String(p.taskMode ?? 'unconditional');
      if (taskMode === 'motif' && !String(p.motifSpan ?? '').trim() && !String(p.contig ?? '').trim()) {
        errs.push(
          'Genie 3 motif mode requires a motifSpan (e.g. A16-35) or contig specifying motif residues.',
        );
      }
      return errs;
    },
  },
  protpardelle: {
    id: 'protpardelle',
    displayName: 'ProtPardelle-1c',
    shortName: 'ProtPardelle-1c',
    stage: 'generate',
    runtime: 'wgsl-custom',
    estimatedVramMB: 420,
    approxWeightsMB: 26,
    licenseNote: 'MIT (ProteinDesignLab/protpardelle-1c) · CC-BY-4.0 weights (ramithuh/protpardelle-webgpu)',
    description:
      'All-atom & backbone EDM protein diffusion supporting unconditional design, motif scaffolding (backbone, all-atom, or sidechain-tip), partial diffusion refinement, and MiniMPNN co-design.',
    inputs: {
      structure: { type: 'StructureArtifact', required: false },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
      sequences: { type: 'SequenceSet' },
    },
    modeParamKey: 'taskMode',
    modes: [
      {
        id: 'unconditional',
        label: 'Unconditional De Novo',
        description: 'Generate de novo all-atom or backbone proteins of a chosen length.',
        requiredInputs: [],
      },
      {
        id: 'motif',
        label: 'Motif Scaffolding',
        description: 'Scaffold selected motif residues from a connected template structure.',
        requiredInputs: ['structure'],
      },
      {
        id: 'partial',
        label: 'Partial Diffusion / Refine',
        description: 'Rewind and re-diffuse a connected input structure.',
        requiredInputs: ['structure'],
      },
    ],
    paramSchema: [
      {
        key: 'taskMode',
        label: 'Task Mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'unconditional',
        options: [
          { value: 'unconditional', label: 'Unconditional De Novo' },
          { value: 'motif', label: 'Motif Scaffolding' },
          { value: 'partial', label: 'Partial Diffusion / Refine' },
        ],
        description: 'Choose unconditional generation, motif scaffolding, or partial diffusion.',
      },
      {
        key: 'checkpoint',
        label: 'Checkpoint',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'cc91_epoch383',
        options: [
          { value: 'cc91_epoch383', label: 'cc91 (All-Atom Monomer & Motif · default)' },
          { value: 'cc91_tip_epoch480', label: 'cc91_tip (All-Atom Sidechain-Tip Motif)' },
          { value: 'cc58_epoch416', label: 'cc58 (Backbone & Motif Diffusion)' },
          { value: 'cc94_epoch3100', label: 'cc94 (Multichain All-Atom)' },
          { value: 'cc95_epoch3490', label: 'cc95 (Multichain Hotspot Backbone)' },
          { value: 'bb81_epoch450', label: 'bb81 (Unconditional Backbone)' },
        ],
        description: 'Published ProtPardelle-1c denoiser checkpoint.',
      },
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'int8',
        options: [
          { value: 'int8', label: 'INT8 (compact · ~26–36 MB)' },
          { value: 'fp16', label: 'FP16 (high parity · ~50–71 MB)' },
        ],
        description: 'Weight storage precision streamed into WebGPU.',
      },
      {
        key: 'length',
        label: 'Length',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 80,
        min: 20,
        max: 256,
        step: 1,
        unit: 'aa',
        modes: ['unconditional', 'motif'],
        description: 'Target total residue length for unconditional or motif-scaffolded designs.',
      },
      {
        key: 'numDesigns',
        label: 'Designs',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of independent protein designs to generate.',
      },
      {
        key: 'numSteps',
        label: 'Diffusion steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 200,
        min: 50,
        max: 500,
        step: 10,
        upstreamDefaultHint: 'Upstream default: 200',
        warnBelow: {
          threshold: 200,
          message:
            'ProtPardelle EDM reverse diffusion requires ≥200 steps to avoid fractured backbones and steric clashes (upstream default: 200; ≥50 allowed in Partial Diffusion mode).',
          fixValue: 200,
        },
        description: 'EDM reverse diffusion steps.',
      },
      {
        key: 'sidechainMode',
        label: 'All-atom sidechains (MiniMPNN)',
        kind: 'boolean',
        tier: 'primary',
        defaultValue: true,
        description: 'Enable MiniMPNN sequence & sidechain co-design on all-atom checkpoints.',
      },
      {
        key: 'motifSelection',
        label: 'Motif residues',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        modes: ['motif'],
        placeholder: 'Blank = all template residues, or e.g. A1-20',
        description: 'Comma-separated residue spans from the connected structure to scaffold.',
      },
      {
        key: 'motifGuidance',
        label: 'Motif guidance',
        kind: 'select',
        tier: 'advanced',
        defaultValue: 'replacement',
        modes: ['motif'],
        options: [
          { value: 'replacement', label: 'Crop + Replacement (default)' },
          { value: 'replacement+reconstruction', label: 'Crop + Replacement + Reconstruction' },
          { value: 'crop-only', label: 'Crop Conditioning Only' },
        ],
        description:
          'Motif conditioning guidance strategy during EDM sampling (replacement enforces motif coordinates; reconstruction adds gradient guidance).',
      },
      {
        key: 'rewindSteps',
        label: 'Rewind steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 40,
        min: 5,
        max: 200,
        step: 5,
        modes: ['partial'],
        description: 'Number of reverse diffusion steps to rewind from the input structure.',
      },
      {
        key: 'stepScale',
        label: 'Step scale',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 1.2,
        min: 0.5,
        max: 2.0,
        step: 0.1,
        upstreamDefaultHint: 'Upstream default: 1.2',
        description: 'Euler diffusion step scale multiplier.',
      },
      {
        key: 'temperature',
        label: 'MiniMPNN temp',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 0.1,
        min: 0.05,
        max: 2.0,
        step: 0.05,
        description: 'Sequence sampling temperature for MiniMPNN co-design.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
    crossValidate: (p) => {
      const errs: string[] = [];
      if (String(p.taskMode ?? 'unconditional') === 'partial') {
        const numSteps = Number(p.numSteps ?? 200);
        const rewindSteps = Number(p.rewindSteps ?? 40);
        if (Number.isFinite(numSteps) && Number.isFinite(rewindSteps) && rewindSteps >= numSteps) {
          errs.push(
            `rewindSteps (${rewindSteps}) must be strictly less than numSteps (${numSteps}).`,
          );
        }
      }
      return errs;
    },
  },
  rfdiffusion: {
    id: 'rfdiffusion',
    displayName: 'RFdiffusion (Base)',
    shortName: 'RFdiffusion',
    stage: 'generate',
    runtime: 'wgsl-custom',
    estimatedVramMB: 480,
    approxWeightsMB: 69,
    precisionWeightsMB: { int8: 69, fp16: 125 },
    licenseNote: 'BSD (RosettaCommons/RFdiffusion Base_ckpt.pt · WebGPU port ramithuh/rfdiffusion-webgpu)',
    description:
      'Original RFdiffusion rigid-frame backbone diffusion supporting unconditional de novo design, contig-based motif scaffolding, and Cn/Dn symmetric oligomers.',
    inputs: {
      structure: { type: 'StructureArtifact', required: false },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
      trajectory: { type: 'TrajectoryFrames' },
    },
    modeParamKey: 'taskMode',
    modes: [
      {
        id: 'unconditional',
        label: 'Unconditional De Novo',
        description: 'Generate de novo N/CA/C/O protein backbones of a chosen length.',
        requiredInputs: [],
      },
      {
        id: 'motif',
        label: 'Motif Scaffolding (Contig)',
        description: 'Scaffold a motif from a connected template PDB using an RFdiffusion contig string.',
        requiredInputs: ['structure'],
      },
      {
        id: 'symmetry',
        label: 'Symmetric Oligomer (Cn / Dn)',
        description: 'Generate cyclic or dihedral symmetric protein oligomers.',
        requiredInputs: [],
      },
    ],
    paramSchema: [
      {
        key: 'taskMode',
        label: 'Task Mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'unconditional',
        options: [
          { value: 'unconditional', label: 'Unconditional De Novo' },
          { value: 'motif', label: 'Motif Scaffolding (Contig)' },
          { value: 'symmetry', label: 'Symmetric Oligomer (Cn / Dn)' },
        ],
        description: 'Choose unconditional backbone generation, contig motif scaffolding, or Cn/Dn symmetry.',
      },
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'int8',
        options: [
          { value: 'int8', label: 'Compact (~69 MB)' },
          { value: 'fp16', label: 'High precision (~125 MB)' },
        ],
        description: 'Packed GPU weight precision streamed from Hugging Face.',
      },
      {
        key: 'length',
        label: 'Length',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 80,
        min: 16,
        max: 256,
        step: 1,
        unit: 'aa',
        modes: ['unconditional', 'symmetry'],
        description: 'Total backbone length (for symmetry, rounded to a multiple of group order).',
      },
      {
        key: 'contig',
        label: 'Contig',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        modes: ['motif'],
        placeholder: 'e.g. 10-20/A1-15/10-20 (blank = auto)',
        description: 'RFdiffusion contig string specifying generated spans and fixed motif ranges.',
      },
      {
        key: 'symmetry',
        label: 'Symmetry Group',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'c3',
        modes: ['symmetry'],
        options: [
          { value: 'c2', label: 'C2 (2-fold cyclic)' },
          { value: 'c3', label: 'C3 (3-fold cyclic)' },
          { value: 'c4', label: 'C4 (4-fold cyclic)' },
          { value: 'c6', label: 'C6 (6-fold cyclic)' },
          { value: 'd2', label: 'D2 (4-subunit dihedral)' },
          { value: 'd3', label: 'D3 (6-subunit dihedral)' },
        ],
        description: 'Point-group symmetry enforced during reverse diffusion.',
      },
      {
        key: 'numDesigns',
        label: 'Designs',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of independent backbones to diffuse.',
      },
      {
        key: 'numSteps',
        label: 'Diffusion steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 50,
        min: 20,
        max: 50,
        step: 5,
        upstreamDefaultHint: 'Upstream full schedule: 50',
        warnBelow: {
          threshold: 50,
          message:
            'RFdiffusion full reverse schedule is 50 steps; fewer than 20 steps degrade backbone coherence.',
          fixValue: 50,
        },
        description: 'Number of reverse 3D backbone denoising steps (up to 50).',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
  },
  rfd3: {
    id: 'rfd3',
    displayName: 'RFdiffusion3 (All-Atom)',
    shortName: 'RFdiffusion3',
    stage: 'generate',
    runtime: 'wgsl-custom',
    estimatedVramMB: 1400,
    approxWeightsMB: 337,
    precisionWeightsMB: { fp16: 337, int8: 170 },
    licenseNote: 'MIT / BSD-3-Clause (Foundry / Baker Lab · ramithuh/rfd3-webgpu)',
    description:
      'All-atom biomolecular diffusion (Baker Lab · Foundry · 168M params) co-designing protein backbones, sidechains, and sequences. Supports unconditional monomers, indexed/unindexed atomic & tip-atom motif scaffolding, PPI binders with hotspots, small-molecule/ligand/nucleic-acid conditioning, H-bond conditioning, partial diffusion, cyclic peptides, and Cn symmetry.',
    inputs: {
      structure: { type: 'StructureArtifact', required: false },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
      sequences: { type: 'SequenceSet' },
    },
    modeParamKey: 'mode',
    modes: [
      {
        id: 'unconditional',
        label: 'Unconditional Monomer',
        description: 'De novo all-atom monomer, cyclic peptide, or Cn symmetric oligomer co-design.',
        requiredInputs: [],
      },
      {
        id: 'motif',
        label: 'Motif / All-Atom Scaffolding',
        description:
          'Indexed or unindexed all-atom / tip-atom motif scaffolding with optional ligand & H-bond conditioning.',
        requiredInputs: ['structure'],
      },
      {
        id: 'binder',
        label: 'PPI Binder (target + hotspots)',
        description: 'Design an all-atom de novo binder against a connected target structure and hotspots.',
        requiredInputs: ['structure'],
      },
      {
        id: 'partial',
        label: 'Partial Diffusion (refine structure)',
        description: 'Refine or diversify a connected input structure starting from noise level partialT.',
        requiredInputs: ['structure'],
      },
    ],
    paramSchema: [
      {
        key: 'mode',
        label: 'Design Task',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'unconditional',
        options: [
          { value: 'unconditional', label: 'Unconditional Monomer / Cyclic / Cn Symmetry' },
          { value: 'motif', label: 'Motif / All-Atom & Ligand Scaffolding' },
          { value: 'binder', label: 'PPI Binder (Target + Hotspots)' },
          { value: 'partial', label: 'Partial Diffusion (Refine Structure)' },
        ],
        description: 'Select de novo, motif/enzyme, PPI binder, or partial-diffusion refinement mode.',
      },
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'fp16',
        options: [
          { value: 'fp16', label: 'FP16 · Recommended (~337 MB · 14 shards)' },
          { value: 'int8', label: 'INT8 · Compact / Experimental (~170 MB · 7 shards)' },
        ],
        description:
          'FP16 is the recommended default for best stereochemistry and numerical fidelity; INT8 is compact and experimental (quantization changes coordinates/sequences).',
      },
      {
        key: 'length',
        label: 'Length',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 80,
        min: 16,
        max: 200,
        step: 1,
        unit: 'aa',
        modes: ['unconditional', 'motif', 'binder'],
        description:
          'De novo chain length (per asymmetric unit when Cn symmetry is enabled, or auto-flank target in motif mode).',
      },
      {
        key: 'steps',
        label: 'Diffusion steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 50,
        min: 20,
        max: 200,
        step: 5,
        upstreamDefaultHint: 'Upstream default: 200 (50 recommended for fast browser runs)',
        warnBelow: {
          threshold: 50,
          message:
            'RFdiffusion3 browser default is 50 steps (upstream: 200); fewer than 20 steps degrade backbone geometry.',
          fixValue: 50,
        },
        description: 'Number of AF3/EDM reverse diffusion updates.',
      },
      {
        key: 'numDesigns',
        label: 'Designs',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of independent all-atom designs to generate sequentially (weights loaded once).',
      },
      {
        key: 'contig',
        label: 'Contig (optional)',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        modes: ['motif', 'binder', 'partial'],
        placeholder: 'e.g. 25,A16-35,25 or 64,/0,A1-40 (blank = auto)',
        description:
          'Comma-separated RFD3 contig with concrete lengths, source residue ranges, and /0 chain breaks (leave blank for automatic defaults).',
      },
      {
        key: 'unindex',
        label: 'Unindexed Motif (guideposts)',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        modes: ['motif'],
        placeholder: 'e.g. A102,A104,A108',
        description:
          'Unindexed catalytic/functional residues placed freely into the designed scaffold with automatic guidepost cleanup.',
      },
      {
        key: 'fixedAtoms',
        label: 'Fixed Atoms (tip-atom / BKBN)',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        modes: ['motif', 'binder', 'partial'],
        placeholder: 'e.g. A102:ND1,CG,CE1; A104:BKBN (or ALL / BKBN / false)',
        description:
          'Atom-level coordinate fixing (e.g. catalytic tip atoms or BKBN for N/CA/C/O; defaults to false in partial mode).',
      },
      {
        key: 'target',
        label: 'Target Contig (optional)',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        modes: ['binder'],
        placeholder: 'e.g. A1-60 (blank = all protein chains)',
        description: 'Target residue selection held fixed as the binding partner.',
      },
      {
        key: 'hotspots',
        label: 'Binding Hotspots',
        kind: 'residue-list',
        tier: 'primary',
        studioRole: 'hotspot',
        allowBareChain: false,
        defaultValue: '',
        modes: ['binder'],
        placeholder: 'e.g. A54, A56, A66',
        description: 'Target interface hotspot residues (also infers binder origin automatically).',
      },
      {
        key: 'ligand',
        label: 'Ligand / Cofactor (optional)',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        modes: ['motif', 'binder', 'partial'],
        placeholder: 'e.g. ATP, ZN (blank = auto-keep non-buffer ligands)',
        description: 'Comma-separated ligand residue names or chain:resId keys from the input structure.',
      },
      {
        key: 'partialT',
        label: 'Partial Noise Level (σ)',
        kind: 'number',
        tier: 'primary',
        defaultValue: 5.0,
        min: 0.5,
        max: 160,
        step: 0.5,
        modes: ['partial'],
        description: 'Noise cutoff σ (Å) for partial diffusion refinement (must leave ≥2 schedule points).',
      },
      {
        key: 'cyclic',
        label: 'Cyclic peptide',
        kind: 'boolean',
        tier: 'primary',
        defaultValue: false,
        modes: ['unconditional'],
        description: 'Encode head-to-tail cyclic peptide closure (one de novo chain, ≥3 aa).',
      },
      {
        key: 'symmetry',
        label: 'Symmetry Group',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'none',
        modes: ['unconditional'],
        options: [
          { value: 'none', label: 'None (Asymmetric monomer)' },
          { value: 'C2', label: 'C2 (2-fold cyclic)' },
          { value: 'C3', label: 'C3 (3-fold cyclic)' },
          { value: 'C4', label: 'C4 (4-fold cyclic)' },
          { value: 'C6', label: 'C6 (6-fold cyclic)' },
        ],
        description:
          'Cyclic Cn symmetry (Length is per asymmetric unit; requires cfgScale = 1.0 and gamma0 > 0.5).',
      },
      {
        key: 'unfixedSequence',
        label: 'Redesign Sequence on Fixed Coords',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        modes: ['motif', 'binder', 'partial'],
        placeholder: 'e.g. A16-35 or true',
        description: 'Unmask whole-residue sequence identity on fixed template coordinates.',
      },
      {
        key: 'hbondDonor',
        label: 'H-Bond Donor Atoms',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        modes: ['motif', 'binder', 'partial'],
        placeholder: 'e.g. B1:N6,O2\' or A10:OG',
        description: 'Atom-level hydrogen-bond donor conditioning selection.',
      },
      {
        key: 'hbondAcceptor',
        label: 'H-Bond Acceptor Atoms',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        modes: ['motif', 'binder', 'partial'],
        placeholder: 'e.g. B1:N1,N3,O4\' or A12:OD1',
        description: 'Atom-level hydrogen-bond acceptor conditioning selection.',
      },
      {
        key: 'isNonLoopy',
        label: 'Non-loopy bias',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: false,
        description: 'Condition de novo scaffold tokens toward structured secondary structure.',
      },
      {
        key: 'cfgScale',
        label: 'CFG Scale',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 1.0,
        min: 0.0,
        max: 4.0,
        step: 0.1,
        description: 'Classifier-free guidance scale (1.0 = off; must be 1.0 when Cn symmetry is enabled).',
      },
      {
        key: 'gamma0',
        label: 'Gamma0 (churn)',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 0.6,
        min: 0.0,
        max: 1.5,
        step: 0.05,
        upstreamDefaultHint: 'Upstream default: 0.6 (>0.5 required for Cn symmetry)',
        description: 'AF3/EDM stochastic churn parameter γ₀.',
      },
      {
        key: 'noiseScale',
        label: 'Noise scale',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 1.003,
        min: 0.0,
        max: 2.0,
        step: 0.01,
        upstreamDefaultHint: 'Upstream default: 1.003',
        description: 'Sampling noise scale multiplier.',
      },
      {
        key: 'stepScale',
        label: 'Step scale',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 1.5,
        min: 0.2,
        max: 3.0,
        step: 0.1,
        upstreamDefaultHint: 'Upstream default: 1.5',
        description: 'Euler update step scale multiplier.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
    crossValidate: (p) => {
      const errs: string[] = [];
      const mode = String(p.mode ?? 'unconditional').trim().toLowerCase();
      const sym = String(p.symmetry ?? 'none').trim().toUpperCase();
      if (mode === 'unconditional' && sym && sym !== 'NONE') {
        if (Boolean(p.cyclic)) {
          errs.push('RFdiffusion3 cannot combine cyclic peptide encoding with Cn symmetry.');
        }
        const cfgScale = Number(p.cfgScale ?? 1.0);
        if (Number.isFinite(cfgScale) && Math.abs(cfgScale - 1.0) > 1e-6) {
          errs.push(`RFdiffusion3 Cn symmetry requires cfgScale = 1.0 (got ${cfgScale}).`);
        }
        const gamma0 = Number(p.gamma0 ?? 0.6);
        if (Number.isFinite(gamma0) && gamma0 <= 0.5) {
          errs.push(`RFdiffusion3 Cn symmetry requires gamma0 > 0.5 (got ${gamma0}).`);
        }
      }
      return errs;
    },
  },
  boltzgen: {
    id: 'boltzgen',
    displayName: 'BoltzGen-1',
    shortName: 'BoltzGen-1',
    stage: 'generate',
    runtime: 'wgsl-custom',
    estimatedVramMB: 1400,
    approxWeightsMB: 482,
    precisionWeightsMB: { int8: 482, fp16: 950 },
    licenseNote: 'MIT (HannesStark/boltzgen · WebGPU port ramithuh/boltzgen-webgpu)',
    description:
      'All-atom generative protein diffusion model supporting unconditional de novo design, target-conditioned binder design, and motif scaffolding.',
    inputs: {
      structure: { type: 'StructureArtifact', required: false },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
      trajectory: { type: 'TrajectoryFrames' },
    },
    modeParamKey: 'taskMode',
    modes: [
      {
        id: 'unconditional',
        label: 'Unconditional De Novo',
        description: 'Generate all-atom de novo protein backbones of a chosen length.',
        requiredInputs: [],
      },
      {
        id: 'binder',
        label: 'Binder Design',
        description: 'Design a de novo binder chain against a connected target protein PDB.',
        requiredInputs: ['structure'],
      },
      {
        id: 'motif',
        label: 'Motif Scaffolding',
        description: 'Embed a connected motif structure inside a de novo scaffold.',
        requiredInputs: ['structure'],
      },
    ],
    paramSchema: [
      {
        key: 'taskMode',
        label: 'Task Mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'unconditional',
        options: [
          { value: 'unconditional', label: 'Unconditional De Novo' },
          { value: 'binder', label: 'Binder Design (Target PDB)' },
          { value: 'motif', label: 'Motif Scaffolding' },
        ],
        description: 'Choose unconditional generation, binder design against a target, or motif scaffolding.',
      },
      {
        key: 'variant',
        label: 'Checkpoint Variant',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'diverse',
        options: [
          { value: 'diverse', label: 'boltzgen1_diverse (broad structural diversity)' },
          { value: 'adherence', label: 'boltzgen1_adherence (strict constraint adherence)' },
        ],
        description: 'Published BoltzGen-1 checkpoint variant.',
      },
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'int8',
        options: [
          { value: 'int8', label: 'Compact (~482 MB)' },
          { value: 'fp16', label: 'High precision (~950 MB)' },
        ],
        description: 'Packed GPU weight precision streamed from Hugging Face.',
      },
      {
        key: 'length',
        label: 'Length',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 48,
        min: 12,
        max: 160,
        step: 1,
        unit: 'aa',
        description: 'Designed chain length (or total scaffold length in motif mode).',
      },
      {
        key: 'numDesigns',
        label: 'Designs',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 4,
        step: 1,
        description: 'Number of independent designs to sample.',
      },
      {
        key: 'numSteps',
        label: 'Diffusion steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 200,
        min: 200,
        max: 500,
        step: 1,
        upstreamDefaultHint: 'Upstream default: 200 steps, 3 recycles (design.yaml: 500)',
        warnBelow: {
          threshold: 200,
          message:
            'BoltzGen-1 EDM/AF3 diffusion requires ≥200 steps for coherent backbone geometry (upstream default: 200; design.yaml: 500).',
          fixValue: 200,
        },
        description: 'Number of reverse EDM/AF3 diffusion steps.',
      },
      {
        key: 'recyclingSteps',
        label: 'Trunk recycles',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 3,
        min: 0,
        max: 3,
        step: 1,
        description: 'Number of Pairformer trunk recycling passes before diffusion.',
      },
      {
        key: 'hotspots',
        label: 'Binding Hotspots',
        kind: 'residue-list',
        tier: 'primary',
        studioRole: 'hotspot',
        allowBareChain: false,
        defaultValue: '',
        placeholder: 'e.g. A54, A56, A66',
        modes: ['binder'],
        description: 'Target interface residues (sets binding_type = BINDING) to contact during binder design.',
      },
      {
        key: 'motifOffset',
        label: 'Motif start offset',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 10,
        min: 0,
        max: 120,
        step: 1,
        modes: ['motif'],
        description: 'Zero-based residue offset where the connected motif is placed inside the scaffold.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
  },
  'artios-backbone': ARTIOS_BACKBONE_MANIFEST,
  evodiff: {
    id: 'evodiff',
    displayName: 'EvoDiff-Seq (38M)',
    shortName: 'EvoDiff-38M',
    stage: 'inverse-fold',
    runtime: 'wgsl-custom',
    estimatedVramMB: 180,
    approxWeightsMB: 37,
    precisionWeightsMB: { int8: 37, fp16: 73 },
    licenseNote: 'MIT (microsoft/evodiff) · CC-BY-4.0 weights (OA_DM_38M · ramithuh/evodiff-webgpu)',
    description:
      'Order-agnostic discrete protein sequence diffusion (OA-DM 38M) for MSA-free de novo sequence generation and masked sequence inpainting (with automatic CPU fallback).',
    inputs: {
      sequences: { type: 'SequenceSet', required: false },
    },
    outputs: {
      sequences: { type: 'SequenceSet' },
    },
    modeParamKey: 'taskMode',
    modes: [
      {
        id: 'unconditional',
        label: 'Unconditional Sequence Diffusion',
        description: 'Generate novel protein sequences purely in sequence space without a backbone.',
        requiredInputs: [],
      },
      {
        id: 'infill',
        label: 'Sequence Motif Inpainting',
        description: 'Keep conserved sequence motifs fixed and diffuse masked (# or position-range) regions.',
        requiredInputs: [],
      },
    ],
    paramSchema: [
      {
        key: 'taskMode',
        label: 'Task Mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'unconditional',
        options: [
          { value: 'unconditional', label: 'Unconditional De Novo' },
          { value: 'infill', label: 'Masked Sequence Inpainting' },
        ],
        description: 'Generate completely de novo sequences or infill masked scaffold regions around a motif.',
      },
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'int8',
        options: [
          { value: 'int8', label: 'Compact (~37 MB)' },
          { value: 'fp16', label: 'High precision (~73 MB)' },
        ],
        description: 'Packed GPU weight precision streamed from Hugging Face.',
      },
      {
        key: 'length',
        label: 'Sequence length',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 64,
        min: 12,
        max: 512,
        step: 1,
        unit: 'aa',
        modes: ['unconditional'],
        description: 'Length of each unconditionally diffused protein sequence.',
      },
      {
        key: 'numSequences',
        label: 'Sequences',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 2,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of independent sequences to sample.',
      },
      {
        key: 'fixedSequence',
        label: 'Template (# = mask)',
        kind: 'text',
        tier: 'primary',
        role: 'inputFallback',
        boundByPort: 'sequences',
        defaultValue: '',
        modes: ['infill'],
        placeholder: 'e.g. ########ACDEFG######## (or connect SequenceSet)',
        description:
          'Inline sequence template with # at positions to diffuse when no SequenceSet is connected (connected SequenceSet overrides inline template).',
      },
      {
        key: 'maskPositions',
        label: 'Mask positions (1-based)',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        modes: ['infill'],
        placeholder: 'e.g. 1-10, 35-48',
        description: 'Optional 1-based residue indices or ranges to mask and regenerate.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
  },
  'la-proteina': {
    id: 'la-proteina',
    displayName: 'La-Proteina (LD1–LD7 + AE1/AE3)',
    shortName: 'La-Proteina',
    stage: 'generate',
    runtime: 'wgsl-custom',
    estimatedVramMB: 900,
    approxWeightsMB: 277,
    precisionWeightsMB: { int8: 277, fp16: 548 },
    licenseNote: 'Apache-2.0 (code) · NVIDIA Open Model License (weights · ramithuh/la-proteina-webgpu)',
    description:
      'All-atom latent protein diffusion supporting unconditional co-design (LD1 + AE1) and conditional indexed/unindexed all-atom or tip-atom motif scaffolding (LD4–LD7 + AE3).',
    inputs: {
      structure: { type: 'StructureArtifact', required: false },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
      sequences: { type: 'SequenceSet' },
    },
    paramSchema: [
      {
        key: 'variant',
        label: 'Checkpoint / Task',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'ld1',
        options: [
          { value: 'ld1', label: 'Unconditional (LD1 + AE1 · ~277 MB)' },
          { value: 'ld4', label: 'Motif · Indexed All-Atom (LD4 + AE3 · ~402 MB)' },
          { value: 'ld5', label: 'Motif · Indexed Tip-Atom (LD5 + AE3 · ~402 MB)' },
          { value: 'ld6', label: 'Motif · Unindexed All-Atom (LD6 + AE3 · ~402 MB)' },
          { value: 'ld7', label: 'Motif · Unindexed Tip-Atom (LD7 + AE3 · ~402 MB)' },
        ],
        description:
          'LD1 + AE1 generates unconditional all-atom proteins; LD4–LD7 + AE3 perform conditional all-atom or tip-atom motif scaffolding from a connected input structure.',
      },
      {
        key: 'contig',
        label: 'Motif Contig (LD4–LD7)',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        placeholder: 'e.g. 20/A16-35/20 (blank = auto flank)',
        description:
          'Slash-separated motif contig for LD4–LD7 (scaffold lengths and PDB spans like 20/A16-35/20 or 15-30/P254-277/15-30). Ignored for LD1; leave blank to auto-flank the connected structure.',
      },
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'int8',
        options: [
          { value: 'int8', label: 'Compact (INT8 · ~277–402 MB)' },
          { value: 'fp16', label: 'High precision (FP16 · ~548–794 MB)' },
        ],
        description: 'Packed GPU weight precision streamed from Hugging Face.',
      },
      {
        key: 'length',
        label: 'Length',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 80,
        min: 20,
        max: 300,
        step: 1,
        unit: 'aa',
        description: 'Target residue count (used for LD1 or auto-flank length when Motif Contig is blank).',
      },
      {
        key: 'steps',
        label: 'Sampling steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 400,
        min: 50,
        max: 400,
        step: 10,
        upstreamDefaultHint: 'Upstream full schedule: 400',
        warnBelow: {
          threshold: 350,
          modes: ['sde'],
          message:
            'La-Proteina SDE mode requires ~350–400 steps for Euler-Maruyama stability; fewer steps fracture Cα bonds (use ODE or SiD-Protein for fast runs).',
          fixValue: 400,
        },
        description: 'Number of reverse-sampling steps before AE1/AE3 all-atom decoding.',
      },
      {
        key: 'mode',
        label: 'Sampler Mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'sde',
        options: [
          { value: 'sde', label: 'Stochastic (SDE · upstream default)' },
          { value: 'ode', label: 'Deterministic (ODE velocity field)' },
        ],
        description: 'Stochastic SDE sampling (upstream default) or deterministic ODE integration.',
      },
      {
        key: 'numDesigns',
        label: 'Designs',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of independent all-atom proteins to generate.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
  },
  proteina: {
    id: 'proteina',
    displayName: 'Proteina v1.2 (200M)',
    shortName: 'Proteina 200M',
    stage: 'generate',
    runtime: 'wgsl-custom',
    estimatedVramMB: 720,
    approxWeightsMB: 186,
    precisionWeightsMB: { int8: 186, fp16: 366 },
    nonCommercial: true,
    licenseNote: 'NVIDIA Source Code License — Non-Commercial Research/Eval (ramithuh/proteina-webgpu)',
    description:
      'Scalable 200M-parameter transformer flow-matching generator for de novo Cα protein backbones (15 pair-biased transformer blocks with register tokens).',
    inputs: {},
    outputs: {
      structure: { type: 'StructureArtifact' },
    },
    paramSchema: [
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'int8',
        options: [
          { value: 'int8', label: 'Compact (~186 MB)' },
          { value: 'fp16', label: 'High precision (~366 MB)' },
        ],
        description: 'Packed GPU weight precision streamed from Hugging Face.',
      },
      {
        key: 'length',
        label: 'Length',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 80,
        min: 20,
        max: 300,
        step: 1,
        unit: 'aa',
        description: 'Backbone length in residues.',
      },
      {
        key: 'steps',
        label: 'Flow steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 400,
        min: 50,
        max: 400,
        step: 10,
        upstreamDefaultHint: 'Upstream full schedule: 400',
        warnBelow: {
          threshold: 350,
          modes: ['sc'],
          message:
            'Proteina 200M SDE (sc) mode requires ~350–400 steps for numerical stability; fewer steps break peptide bonds (use ODE or SiD-Protein for fast runs).',
          fixValue: 400,
        },
        description: 'Number of logarithmic flow-matching integration steps.',
      },
      {
        key: 'mode',
        label: 'Sampler Mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'sc',
        options: [
          { value: 'sc', label: 'Stochastic SDE (upstream default)' },
          { value: 'vf', label: 'Deterministic ODE velocity' },
        ],
        description: 'Stochastic SDE score-flow or deterministic ODE velocity integration.',
      },
      {
        key: 'noiseScale',
        label: 'Noise scale',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 0.45,
        min: 0.05,
        max: 1.0,
        step: 0.05,
        description: 'Stochastic noise multiplier during reverse integration.',
      },
      {
        key: 'selfCondition',
        label: 'Self-conditioning',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: true,
        description: 'Feed previous clean Cα prediction into the next flow step.',
      },
      {
        key: 'numDesigns',
        label: 'Designs',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of independent backbones to generate.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
  },
  'sid-protein': {
    id: 'sid-protein',
    displayName: 'SiD-Protein (16-Step Distilled)',
    shortName: 'SiD-Protein',
    stage: 'generate',
    runtime: 'wgsl-custom',
    estimatedVramMB: 720,
    approxWeightsMB: 185,
    precisionWeightsMB: { int8: 185, fp16: 366 },
    nonCommercial: true,
    licenseNote: 'SiD-Protein / Proteina License (LY-Xie/SiD_Protein · ramithuh/sid-protein-webgpu)',
    description:
      'Score-identity distilled 200M Proteina generator producing de novo Cα protein backbones in just 16 sampling steps (~25× fewer steps than standard flow matching).',
    inputs: {},
    outputs: {
      structure: { type: 'StructureArtifact' },
    },
    paramSchema: [
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'int8',
        options: [
          { value: 'int8', label: 'Compact (~185 MB)' },
          { value: 'fp16', label: 'High precision (~366 MB)' },
        ],
        description: 'Packed GPU weight precision streamed from Hugging Face.',
      },
      {
        key: 'length',
        label: 'Length',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 80,
        min: 20,
        max: 300,
        step: 1,
        unit: 'aa',
        description: 'Backbone length in residues.',
      },
      {
        key: 'steps',
        label: 'Distilled steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 16,
        min: 1,
        max: 32,
        step: 1,
        upstreamDefaultHint: 'Distilled checkpoint default: 16 steps',
        warnBelow: {
          threshold: 4,
          message:
            'SiD-Protein is a distilled few-step sampler (1–32 steps supported; 16 matches upstream, ≥4 recommended for best geometry).',
          fixValue: 16,
        },
        description: 'Number of distilled reverse steps (16 matches the upstream launcher).',
      },
      {
        key: 'noiseScale',
        label: 'Noise scale',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 0.45,
        min: 0.05,
        max: 1.0,
        step: 0.05,
        description: 'Noise scale applied at each distilled re-noising step.',
      },
      {
        key: 'numDesigns',
        label: 'Designs',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of independent backbones to generate.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 5,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
  },
  genie2: {
    id: 'genie2',
    displayName: 'Genie 2',
    shortName: 'Genie 2',
    stage: 'generate',
    runtime: 'wgsl-custom',
    estimatedVramMB: 360,
    approxWeightsMB: 31,
    precisionWeightsMB: { int8: 16, fp16: 31 },
    licenseNote: 'Apache-2.0 (aqlaboratory/genie2 epoch-40 · ramithuh/genie2-webgpu)',
    description:
      'Compact 15.7M-parameter Cα diffusion generator supporting unconditional backbone design and optional soft motif scaffolding from a template structure.',
    inputs: {
      template: { type: 'StructureArtifact', required: false },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
    },
    paramSchema: [
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'fp16',
        options: [
          { value: 'fp16', label: 'High precision (~31 MB)' },
          { value: 'int8', label: 'Compact (~16 MB)' },
        ],
        description: 'Packed GPU weight precision streamed from Hugging Face.',
      },
      {
        key: 'length',
        label: 'Length',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 80,
        min: 20,
        max: 256,
        step: 1,
        unit: 'aa',
        description: 'Total Cα backbone length in residues.',
      },
      {
        key: 'steps',
        label: 'Diffusion steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1000,
        min: 1000,
        max: 1000,
        step: 10,
        upstreamDefaultHint: 'Fixed full schedule: 1000',
        warnBelow: {
          threshold: 1000,
          message:
            'Genie 2 uses a fixed 1000-step cosine diffusion schedule; fewer steps are unsupported and yield distorted backbones (use Genie 3 or SiD-Protein for fast runs).',
          fixValue: 1000,
        },
        description:
          'Fixed 1000-step cosine reverse-diffusion schedule; fewer steps are unsupported (use Genie 3 or SiD-Protein for fast runs).',
      },
      {
        key: 'scale',
        label: 'Noise scale',
        kind: 'number',
        tier: 'primary',
        defaultValue: 0.6,
        min: 0.1,
        max: 1.0,
        step: 0.05,
        description: 'Reverse-step noise scale (0.6 unconditional, 0.4 motif scaffolding).',
      },
      {
        key: 'motifRange',
        label: 'Motif range (optional)',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. A16-35, A52-71 (with template connected)',
        description: 'Optional single or comma-separated multi-island residue ranges from a connected template PDB to scaffold softly.',
      },
      {
        key: 'numDesigns',
        label: 'Designs',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of independent backbones to sample.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
    crossValidate: (p) => {
      const errs: string[] = [];
      const motifRange = String(p.motifRange ?? '').trim();
      if (motifRange) {
        const tokens = motifRange.split(/[,;\s]+/).filter(Boolean);
        const invalid = tokens.filter((tok) => {
          const m = /^(?:([A-Za-z]):?)?(-?\d+)(?:-(-?\d+))?$/.exec(tok);
          if (!m) return true;
          const lo = Number(m[2]);
          const hi = m[3] !== undefined ? Number(m[3]) : lo;
          return !Number.isFinite(lo) || !Number.isFinite(hi) || hi < lo;
        });
        if (tokens.length === 0 || invalid.length > 0) {
          errs.push(
            `Invalid Genie 2 motifRange "${motifRange}" (expected residue spans like A10-25 or A16-35, A52-71).`,
          );
        }
      }
      return errs;
    },
  },
  frameflow: {
    id: 'frameflow',
    displayName: 'FrameFlow',
    shortName: 'FrameFlow',
    stage: 'generate',
    runtime: 'wgsl-custom',
    estimatedVramMB: 380,
    approxWeightsMB: 33,
    precisionWeightsMB: { int8: 17, fp16: 33 },
    licenseNote: 'MIT (microsoft/protein-frame-flow · ramithuh/frameflow-webgpu)',
    description:
      'Compact 16.8M-parameter rigid-frame flow matching generator producing 5-atom protein backbones (N, Cα, C, O, Cβ) with exponential rotation annealing.',
    inputs: {},
    outputs: {
      structure: { type: 'StructureArtifact' },
    },
    paramSchema: [
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'fp16',
        options: [
          { value: 'fp16', label: 'High precision (~33 MB)' },
          { value: 'int8', label: 'Compact (~17 MB)' },
        ],
        description: 'Packed GPU weight precision streamed from Hugging Face.',
      },
      {
        key: 'length',
        label: 'Length',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 80,
        min: 20,
        max: 300,
        step: 1,
        unit: 'aa',
        description: 'Backbone length in residues.',
      },
      {
        key: 'steps',
        label: 'Flow steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 100,
        min: 20,
        max: 200,
        step: 10,
        upstreamDefaultHint: 'Upstream default: 100',
        warnBelow: {
          threshold: 50,
          message:
            'FrameFlow SE(3) Euler integration needs ≥20 steps (and dt*expRate ≤ 1.0 in exponential mode); 100 steps match upstream.',
          fixValue: 100,
        },
        description: 'Number of rigid-frame Euler integration steps.',
      },
      {
        key: 'schedule',
        label: 'Rotation schedule',
        kind: 'select',
        tier: 'advanced',
        defaultValue: 'exp',
        options: [
          { value: 'exp', label: 'Exponential (upstream default)' },
          { value: 'linear', label: 'Linear' },
        ],
        description: 'Angular integration schedule for backbone frame rotations.',
      },
      {
        key: 'expRate',
        label: 'Exponential rate',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 10,
        min: 1,
        max: 30,
        step: 1,
        description: 'Exponential rotation annealing rate (upstream default: 10).',
      },
      {
        key: 'selfCondition',
        label: 'Self-conditioning',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: true,
        description: 'Condition each step on the previous clean backbone translation prediction.',
      },
      {
        key: 'numDesigns',
        label: 'Designs',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of independent backbones to generate.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
  },
  foldflow2: {
    id: 'foldflow2',
    displayName: 'FoldFlow 2 (ReFT + ESM-2)',
    shortName: 'FoldFlow 2',
    stage: 'generate',
    runtime: 'wgsl-custom',
    estimatedVramMB: 1400,
    approxWeightsMB: 644,
    precisionWeightsMB: { int8: 644, fp16: 1340 },
    nonCommercial: true,
    licenseNote: 'CC BY-NC 4.0 (DreamFold/FoldFlow ReFT + MIT ESM-2 650M · ramithuh/foldflow2-webgpu)',
    description:
      'Reinforcement-fine-tuned rigid-frame flow-matching generator paired with a frozen ESM-2 650M encoder for unconditional or sequence-conditioned 5-atom backbone generation.',
    inputs: {
      sequences: { type: 'SequenceSet', required: false },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
    },
    paramSchema: [
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'int8',
        options: [
          { value: 'int8', label: 'Compact (~644 MB)' },
          { value: 'fp16', label: 'High precision (~1,340 MB)' },
        ],
        description: 'Packed GPU weight precision (includes frozen ESM-2 650M).',
      },
      {
        key: 'length',
        label: 'Length',
        kind: 'integer',
        tier: 'primary',
        role: 'inputFallback',
        boundByPort: 'sequences',
        defaultValue: 80,
        min: 20,
        max: 256,
        step: 1,
        unit: 'aa',
        description: 'Backbone length for unconditional generation (derived from connected SequenceSet when wired).',
      },
      {
        key: 'steps',
        label: 'Flow steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 50,
        min: 20,
        max: 100,
        step: 5,
        upstreamDefaultHint: 'Upstream default: 50',
        warnBelow: {
          threshold: 50,
          message:
            'FoldFlow 2 SE(3) flow matching defaults to 50 steps; fewer than 20 steps degrade backbone geometry.',
          fixValue: 50,
        },
        description: 'Number of reverse flow-matching steps (upstream default: 50).',
      },
      {
        key: 'rotationScaling',
        label: 'Rotation scaling',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 10,
        min: 1,
        max: 20,
        step: 1,
        description: 'Rotation inference multiplier (upstream default: 10).',
      },
      {
        key: 'selfConditioning',
        label: 'Self-conditioning',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: true,
        description: 'Feed previous clean Cα coordinates into subsequent flow steps.',
      },
      {
        key: 'numDesigns',
        label: 'Designs',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 6,
        step: 1,
        description: 'Number of independent backbones to generate.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
  },
  'web-protein-mpnn': {
    id: 'web-protein-mpnn',
    displayName: 'ProteinMPNN',
    shortName: 'ProteinMPNN',
    stage: 'inverse-fold',
    runtime: 'ort-webgpu',
    estimatedVramMB: 120,
    approxWeightsMB: 10,
    licenseNote: 'MIT (MurrellGroup/webProteinMPNN & dauparas/ProteinMPNN)',
    description:
      'Structure-conditioned inverse folding supporting SolubleMPNN, ProteinMPNN, and Cα-only models with sampling temperature and fixed-residue controls.',
    inputs: {
      structure: { type: 'StructureArtifact' },
    },
    outputs: {
      sequences: { type: 'SequenceSet' },
    },
    paramSchema: [
      {
        key: 'family',
        label: 'Model Variant',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'solublempnn',
        options: MPNN_VARIANT_OPTIONS.map((v) => ({
          value: v.family,
          label: v.label,
          hint: v.description,
        })),
      },
      {
        key: 'numSequences',
        label: 'Sequences',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 2,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of candidate sequences to sample.',
      },
      {
        key: 'temperature',
        label: 'Temp',
        kind: 'number',
        tier: 'primary',
        defaultValue: 0.1,
        min: 0.01,
        max: 1.5,
        step: 0.05,
        upstreamDefaultHint: 'Upstream default: 0.1',
        description: 'Sampling temperature (lower = higher sequence recovery & tighter core).',
      },
      {
        key: 'fixedPositions',
        label: 'Fixed positions',
        kind: 'residue-list',
        tier: 'primary',
        studioRole: 'fixed',
        allowBareChain: true,
        defaultValue: '',
        placeholder: 'e.g. A5, A10-14',
        description: 'Residues or whole chains (e.g. "B", "A10-14") kept identical to the input structure.',
      },
      {
        key: 'modelName',
        label: 'Checkpoint',
        kind: 'select',
        tier: 'advanced',
        defaultValue: 'v_48_020',
        upstreamDefaultHint: 'Upstream default: v_48_020',
        options: [
          { value: 'v_48_020', label: 'v_48_020 (default · 0.20 Å noise)' },
          { value: 'v_48_010', label: 'v_48_010 (0.10 Å noise)' },
          { value: 'v_48_002', label: 'v_48_002 (0.02 Å noise)' },
          { value: 'v_48_030', label: 'v_48_030 (0.30 Å noise)' },
        ],
        description: 'Training backbone noise level; available checkpoints vary by model family.',
      },
      {
        key: 'omitAminoAcids',
        label: 'Omit amino acids',
        kind: 'aa-set',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. C (or C, M)',
        upstreamDefaultHint: 'Default: none (X always omitted)',
        description: '1-letter amino acid codes excluded during sampling (e.g. C to prevent unwanted disulfides).',
      },
      {
        key: 'tiedPositions',
        label: 'Tied positions (symmetry)',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. A10=B10; A11=B11',
        description: 'Groups of symmetry-linked residues that receive identical amino acids across chains.',
      },
      {
        key: 'designChains',
        label: 'Design chains',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. A (blank = auto from locks)',
        description: 'Explicit chain IDs to redesign; overrides inherited chain locks when specified.',
      },
      {
        key: 'backboneNoise',
        label: 'Backbone noise',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 0,
        min: 0,
        max: 1,
        step: 0.05,
        unit: 'Å',
        upstreamDefaultHint: 'Upstream default: 0 Å',
        description: 'Gaussian coordinate noise (Å) applied to backbone atoms before encoding (0–1 Å).',
      },
      {
        key: 'unlockInherited',
        label: 'Ignore inherited target/motif locks',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: false,
        description: 'Unlock fixed chains and motif residues propagated from upstream generators.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
    crossValidate: (p) => {
      const errs: string[] = [];
      const family = p.family !== undefined ? String(p.family) : 'solublempnn';
      const allowed = Object.hasOwn(MPNN_CHECKPOINTS_BY_FAMILY, family)
        ? MPNN_CHECKPOINTS_BY_FAMILY[family]
        : undefined;
      if (allowed && p.modelName !== undefined) {
        const modelName = String(p.modelName);
        if (!allowed.some((o) => o.value === modelName)) {
          errs.push(
            `Unknown ${family} modelName "${modelName}" (expected ${allowed.map((o) => o.value).join(', ')}).`,
          );
        }
      }
      return errs;
    },
  },
  ligandmpnn: {
    id: 'ligandmpnn',
    displayName: 'LigandMPNN',
    shortName: 'LigandMPNN',
    stage: 'inverse-fold',
    runtime: 'wgsl-custom',
    estimatedVramMB: 220,
    approxWeightsMB: 5,
    precisionWeightsMB: { int8: 2.8, fp16: 5.3, fp32: 10.5 },
    licenseNote: 'MIT (dauparas/LigandMPNN · WebGPU port ramithuh/ligandmpnn-webgpu)',
    description:
      'Atomic context-conditioned inverse folding that preserves small-molecule ligands, metal ions, and nucleic acids when designing protein sequences.',
    inputs: {
      structure: { type: 'StructureArtifact' },
    },
    outputs: {
      sequences: { type: 'SequenceSet' },
    },
    paramSchema: [
      {
        key: 'checkpoint',
        label: 'Checkpoint',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'ligandmpnn_v_32_020_25',
        upstreamDefaultHint: 'Upstream default: v_32_020_25',
        options: [
          { value: 'ligandmpnn_v_32_020_25', label: 'v_32_020_25 (default · 0.20 Å noise)' },
          { value: 'ligandmpnn_v_32_010_25', label: 'v_32_010_25 (0.10 Å noise)' },
        ],
        description: 'Training backbone noise level for atomic-context sequence design.',
      },
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'advanced',
        defaultValue: 'fp16',
        options: [
          { value: 'fp16', label: 'FP16 (default · ~5.3 MB)' },
          { value: 'int8', label: 'INT8 (compact · ~2.8 MB)' },
          { value: 'fp32', label: 'FP32 (reference · ~10.5 MB)' },
        ],
        description: 'Weight storage precision streamed into WebGPU.',
      },
      {
        key: 'numSequences',
        label: 'Sequences',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 2,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of candidate sequences to sample.',
      },
      {
        key: 'temperature',
        label: 'Temp',
        kind: 'number',
        tier: 'primary',
        defaultValue: 0.1,
        min: 0.01,
        max: 1.5,
        step: 0.05,
        upstreamDefaultHint: 'Upstream default: 0.1',
        description: 'Sampling temperature (lower = higher sequence recovery).',
      },
      {
        key: 'fixedPositions',
        label: 'Fixed positions',
        kind: 'residue-list',
        tier: 'primary',
        studioRole: 'fixed',
        allowBareChain: true,
        defaultValue: '',
        placeholder: 'e.g. A5, A10-14',
        description: 'Residues or whole chains held fixed during ligand-aware sequence design.',
      },
      {
        key: 'tiedPositions',
        label: 'Tied positions',
        kind: 'text',
        tier: 'advanced',
        studioRole: 'tied',
        defaultValue: '',
        placeholder: 'e.g. A10=B10, A12=B12',
        description: 'Symmetry-tied residue groups decoded jointly to share the same amino acid.',
      },
      {
        key: 'omitAminoAcids',
        label: 'Omit amino acids',
        kind: 'aa-set',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. C (or C, M)',
        description: '1-letter amino acid codes excluded during sampling.',
      },
      {
        key: 'useLigandContext',
        label: 'Use ligand / ion / DNA context',
        kind: 'boolean',
        tier: 'primary',
        defaultValue: true,
        upstreamDefaultHint: 'On by default',
        description: 'Condition sequence design on nearby small-molecule ligands, metals, and nucleic acid heavy atoms.',
      },
      {
        key: 'unlockInherited',
        label: 'Ignore inherited target/motif locks',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: false,
        description: 'Unlock fixed chains and motif residues propagated from upstream generators.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
  },
  lasermpnn: {
    id: 'lasermpnn',
    displayName: 'LASErMPNN',
    shortName: 'LASErMPNN',
    stage: 'inverse-fold',
    runtime: 'wgsl-custom',
    estimatedVramMB: 350,
    approxWeightsMB: 40,
    precisionWeightsMB: { int8: 21.1, fp16: 41.5, fp32: 82.5 },
    licenseNote: 'MIT (polizzilab/LASErMPNN · WebGPU port ramithuh/lasermpnn-webgpu)',
    description:
      'Ligand-aware all-atom sequence and sidechain rotamer (χ1–χ4) co-design with an embedded small-molecule encoder, outputting designed sequences and packed all-atom structures.',
    inputs: {
      structure: { type: 'StructureArtifact' },
    },
    outputs: {
      sequences: { type: 'SequenceSet' },
      structure: { type: 'StructureArtifact' },
    },
    paramSchema: [
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'advanced',
        defaultValue: 'fp16',
        options: [
          { value: 'fp16', label: 'FP16 (default · ~41.5 MB)' },
          { value: 'int8', label: 'INT8 (compact · ~21.1 MB)' },
          { value: 'fp32', label: 'FP32 (reference · ~82.5 MB)' },
        ],
        description: 'Weight storage precision streamed into WebGPU.',
      },
      {
        key: 'numSequences',
        label: 'Sequences',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 2,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of sequence and packed-sidechain designs to sample.',
      },
      {
        key: 'temperature',
        label: 'Temp',
        kind: 'number',
        tier: 'primary',
        defaultValue: 0.1,
        min: 0.01,
        max: 1.5,
        step: 0.05,
        upstreamDefaultHint: 'Upstream default: 0.1',
        description: 'Sampling temperature for amino-acid and rotamer decoding.',
      },
      {
        key: 'fixedPositions',
        label: 'Fixed positions',
        kind: 'residue-list',
        tier: 'primary',
        studioRole: 'fixed',
        allowBareChain: true,
        defaultValue: '',
        placeholder: 'e.g. A5, A10-14',
        description: 'Residues or whole chains held fixed during sequence and rotamer design.',
      },
      {
        key: 'omitAminoAcids',
        label: 'Omit amino acids',
        kind: 'aa-set',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. C (or C, M)',
        description: '1-letter amino acid codes excluded during sampling.',
      },
      {
        key: 'unlockInherited',
        label: 'Ignore inherited target/motif locks',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: false,
        description: 'Unlock fixed chains and motif residues propagated from upstream generators.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
  },
  'artios-potts': ARTIOS_POTTS_MANIFEST,
  'proton-pottsmpnn': PROTON_POTTSMPNN_MANIFEST,
  'antifold-esmif1': {
    id: 'antifold-esmif1',
    displayName: 'AntiFold / ESM-IF1',
    shortName: 'AntiFold / ESM-IF1',
    stage: 'inverse-fold',
    runtime: 'wgsl-custom',
    estimatedVramMB: 750,
    approxWeightsMB: 271,
    precisionWeightsMB: { int8: 137, fp16: 271, fp32: 567 },
    licenseNote: 'BSD-3-Clause (oxpig/AntiFold) · MIT (Meta ESM-IF1 & ramithuh/antifold-esmif1-webgpu)',
    description:
      'GVP-Transformer inverse folding supporting antibody/nanobody CDR redesign (AntiFold) and general protein inverse folding (ESM-IF1) with independent or autoregressive sampling.',
    inputs: {
      structure: { type: 'StructureArtifact' },
    },
    outputs: {
      sequences: { type: 'SequenceSet' },
    },
    modeParamKey: 'variant',
    modes: [
      {
        id: 'antifold',
        label: 'AntiFold (Antibody CDRs)',
        description: 'Fine-tuned on antibody and nanobody structures for IMGT/Kabat CDR sequence redesign.',
        requiredInputs: ['structure'],
      },
      {
        id: 'esmif1',
        label: 'ESM-IF1 (General Inverse Folding)',
        description: 'Meta AI 142M-parameter GVP-Transformer trained on millions of predicted protein backbones.',
        requiredInputs: ['structure'],
      },
    ],
    paramSchema: [
      {
        key: 'variant',
        label: 'Model Variant',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'antifold',
        options: [
          { value: 'antifold', label: 'AntiFold (Antibody CDRs)' },
          { value: 'esmif1', label: 'ESM-IF1 (General Inverse Folding)' },
        ],
        description: 'Choose antibody CDR-specialized AntiFold or general-purpose ESM-IF1 weights.',
      },
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'fp16',
        options: [
          { value: 'fp16', label: 'FP16 (default · ~271 MB)' },
          { value: 'int8', label: 'INT8 (compact · ~137 MB)' },
        ],
        description: 'Weight storage precision streamed into WebGPU.',
      },
      {
        key: 'numSequences',
        label: 'Sequences',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 2,
        min: 1,
        max: 8,
        step: 1,
        description: 'Number of candidate sequences to sample.',
      },
      {
        key: 'temperature',
        label: 'Temp',
        kind: 'number',
        tier: 'primary',
        defaultValue: 0.2,
        min: 0.01,
        max: 1.5,
        step: 0.05,
        upstreamDefaultHint: 'Upstream default: 0.2',
        description: 'Sampling temperature (lower = higher sequence recovery).',
      },
      {
        key: 'samplingMode',
        label: 'Sampling Mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'independent',
        options: [
          { value: 'independent', label: 'Independent (fast single-pass)' },
          { value: 'autoregressive', label: 'Autoregressive (causal decoding)' },
        ],
        description: 'Decode all masked positions in one pass or sequentially left-to-right.',
      },
      {
        key: 'targetChain',
        label: 'Target Chain',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        placeholder: 'Auto (first / heavy chain)',
        description: 'Chain ID to redesign (other chains stay fixed as structural context).',
      },
      {
        key: 'numbering',
        label: 'Numbering Scheme',
        kind: 'select',
        tier: 'primary',
        modes: ['antifold'],
        defaultValue: 'auto',
        options: [
          { value: 'auto', label: 'Auto-detect (IMGT / Kabat)' },
          { value: 'imgt', label: 'IMGT (CDR3: 105–117)' },
          { value: 'kabat', label: 'Kabat (CDR-H3: 95–102)' },
        ],
        description: 'Antibody residue numbering scheme for CDR1–3 and FW1–4 mapping.',
      },
      {
        key: 'regions',
        label: 'CDR Regions',
        kind: 'text',
        tier: 'primary',
        modes: ['antifold'],
        defaultValue: 'CDR1 CDR2 CDR3',
        placeholder: 'e.g. CDR1 CDR2 CDR3 or blank for full chain',
        description: 'Antibody CDR regions to redesign (requires IMGT/Kabat numbered input; blank = full chain).',
      },
      {
        key: 'fixedPositions',
        label: 'Fixed positions',
        kind: 'residue-list',
        tier: 'primary',
        studioRole: 'fixed',
        allowBareChain: true,
        defaultValue: '',
        placeholder: 'e.g. H95-102, A10',
        description: 'Residues or whole chains held fixed during inverse folding.',
      },
      {
        key: 'unlockInherited',
        label: 'Ignore inherited target/motif locks',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: false,
        description: 'Unlock fixed chains and motif residues propagated from upstream generators.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 42,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
    ],
  },
  'localfold-af2': {
    id: 'localfold-af2',
    displayName: 'LocalFold',
    shortName: 'LocalFold',
    stage: 'fold',
    runtime: 'wgsl-custom',
    estimatedVramMB: 1400,
    approxWeightsMB: 97,
    licenseNote: 'Beerware engine (sokrypton/localfold); model weights fetched per-checkpoint from Hugging Face (AF2 & AF2-Multimer CC-BY-4.0, RF3 BSD-3, Boltz-2 MIT, OpenBind-0/Protenix-2/OpenDDE/Mol-1/Nucleo/IF2 Apache-2.0, AF3 Non-Commercial, BioEmu2 MIT)',
    description:
      'In-browser biomolecular structure prediction supporting AlphaFold2 Monomer (models 1–5), AlphaFold2-Multimer v3 (models 1–5), RoseTTAFold3, Boltz-2, OpenBind-0, Protenix-v2, OpenDDE, Mol-1, Nucleo (RNA 3D co-folding), IntelliFold-2, AlphaFold 3, ESMFold2 Experimental Fast (300M and 600M), and BioEmu2 conformational-ensemble sampling.',
    inputs: {
      sequences: { type: 'SequenceSet' },
      template: { type: 'StructureArtifact', required: false },
    },
    outputs: {
      folds: { type: 'FoldedStructure' },
      structure: { type: 'StructureArtifact' },
    },
    modeParamKey: 'msaMode',
    modes: [
      {
        id: 'single',
        label: 'Single-sequence (100% local)',
        description: 'Query-only folding with zero external MSA calls (ideal for de novo monomers).',
        requiredInputs: ['sequences'],
      },
      {
        id: 'mmseqs2',
        label: 'MMseqs2 MSA (ColabFold API)',
        description: 'Queries api.colabfold.com for evolutionary alignments across all protein chains.',
        requiredInputs: ['sequences'],
      },
      {
        id: 'target-only',
        label: 'Target-only MSA (binders)',
        description: 'Builds MMseqs2 alignments only for locked target chains while keeping de novo binders query-only.',
        requiredInputs: ['sequences'],
      },
      {
        id: 'a3m',
        label: 'Custom .a3m alignment (local)',
        description: 'Supply a local .a3m alignment directly without external API calls.',
        requiredInputs: ['sequences'],
      },
    ],
    paramSchema: [
      {
        key: 'model',
        label: 'Model',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'monomer',
        options: LOCALFOLD_MODEL_OPTIONS.map((m) => ({
          value: m.id,
          label: m.label,
          hint: `~${m.approxMB} MB · ${m.license}`,
        })),
      },
      {
        key: 'msaMode',
        label: 'MSA Mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'single',
        upstreamDefaultHint: 'Default: single',
        options: [
          { value: 'single', label: 'Single-sequence (100% local)' },
          { value: 'mmseqs2', label: 'MMseqs2 MSA (ColabFold API)' },
          { value: 'target-only', label: 'Target-only MSA (binders — skips de novo chain)' },
          { value: 'a3m', label: 'Custom .a3m alignment (local)' },
        ],
      },
      {
        key: 'msaA3mText',
        label: 'Custom .a3m alignment',
        kind: 'textarea',
        tier: 'primary',
        defaultValue: '',
        modes: ['a3m'],
        placeholder: '>query\nMKTAYIAKQRQISFVK...\n>hit1\nMKTAYIAKQRQISFVK...',
        description: 'Raw .a3m multiple sequence alignment text.',
      },
      {
        key: 'recycles',
        label: 'Recycles',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 0,
        max: 20,
        step: 1,
        upstreamDefaultHint: 'AF2: 3 · AF3: 10 · Multimer: 20 · BioEmu2: 3',
        description: 'Number of structure trunk recycling iterations.',
      },
      {
        key: 'esmfold2Steps',
        label: 'ESMFold2 diffusion schedule',
        kind: 'select',
        tier: 'primary',
        defaultValue: ESMFOLD2_STEPS[0],
        options: ESMFOLD2_STEPS.map((steps) => ({ value: String(steps), label: `${steps} scheduled steps` })),
        description: 'Diffusion schedule for ESMFold2 Experimental Fast.',
      },
      {
        key: 'diffusionSteps',
        label: 'Diffusion steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 25,
        min: 10,
        max: 200,
        step: 5,
        upstreamDefaultHint: 'AF3-class: 25 · BioEmu2: 200 (denovo.run default 50)',
        description:
          'All-atom diffusion steps for AF3-lineage models (RF3, Boltz-2, OpenBind-0, AF3, etc.) and BioEmu2.',
      },
      {
        key: 'bioemu2Mode',
        label: 'BioEmu2 mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'equilibrium',
        options: [
          { value: 'equilibrium', label: 'Equilibrium ensemble' },
          { value: 'structure', label: 'Structure prediction' },
          { value: 'propagation', label: 'MD propagation' },
        ],
        description:
          'BioEmu2 only: sample the conformational equilibrium ensemble, sharpen sampling toward a single predicted structure, or propagate MD-like trajectories forward in time from an all-atom starting structure (template port or uploaded PDB).',
      },
      {
        key: 'numSamples',
        label: 'Samples (conformers)',
        kind: 'integer',
        tier: 'primary',
        defaultValue: BIOEMU2_DEFAULT_SAMPLES,
        min: 1,
        max: BIOEMU2_MAX_SAMPLES,
        step: 1,
        upstreamDefaultHint: 'BioEmu2 only (default: 5; MD propagation: 1 trajectory)',
        description:
          'BioEmu2 only: number of conformers sampled per input sequence. In MD propagation mode this is the number of independent trajectories (1–8).',
      },
      {
        key: 'propagationSteps',
        label: 'Trajectory steps',
        kind: 'integer',
        tier: 'primary',
        defaultValue: BIOEMU2_DEFAULT_PROPAGATION_STEPS,
        min: 1,
        max: BIOEMU2_MAX_PROPAGATION_STEPS,
        step: 1,
        upstreamDefaultHint: 'BioEmu2 MD propagation only (default: 5)',
        description:
          'BioEmu2 MD propagation only: frames per trajectory; each frame is one lag time after the previous one.',
      },
      {
        key: 'propagationLagNs',
        label: 'Lag time',
        kind: 'number',
        tier: 'primary',
        defaultValue: BIOEMU2_DEFAULT_LAG_NS,
        min: BIOEMU2_MIN_LAG_NS,
        max: BIOEMU2_MAX_LAG_NS,
        unit: 'ns',
        upstreamDefaultHint: 'BioEmu2 MD propagation only (upstream page: 1 ns; denovo.run: 10 ns)',
        description:
          'BioEmu2 MD propagation only: simulated time between consecutive trajectory frames, in nanoseconds.',
      },
      {
        key: 'capMode',
        label: 'Batch limit',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'follow-upstream',
        options: [
          { value: 'follow-upstream', label: 'Follow upstream (All, up to 8/backbone)' },
          { value: 'fixed', label: 'Fixed cap' },
        ],
        description: 'Follow upstream sequence counts automatically (bounded by Max total folds), or hold a fixed per-backbone cap.',
      },
      {
        key: 'maxSequences',
        label: 'Max seqs to fold',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 2,
        min: 1,
        max: 8,
        step: 1,
        description: 'Per-backbone fold cap used when Batch limit is set to Fixed cap.',
      },
      {
        key: 'ligandCcdCodes',
        label: 'Ligand CCD codes',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. SAM, ZN, ATP',
        description:
          'Comma-separated PDB Chemical Component Dictionary (CCD) IDs for AF3-class and BioEmu2 holo co-folding.',
      },
      {
        key: 'ligandSmiles',
        label: 'Ligand SMILES',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. CC(=O)Oc1ccccc1C(=O)O',
        description:
          'BioEmu2 only: ligand SMILES strings (separate multiple ligands with ; , or whitespace).',
      },
      {
        key: 'dnaSequences',
        label: 'DNA sequences',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. ACGTACGT (optional N)',
        description: 'DNA chain sequences (A/C/G/T/N; separate multiple chains with : or ,) for AF3-class co-folding.',
      },
      {
        key: 'rnaSequences',
        label: 'RNA sequences',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. AUGCAUGC (optional N)',
        description: 'RNA chain sequences (A/C/G/U/N; separate multiple chains with : or ,) for AF3-class co-folding.',
      },
      {
        key: 'secondaryStructure',
        label: 'Secondary structure (dot-bracket)',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. ((((....)))) or ((..[[..))..]]',
        description:
          'Nucleo (nucleo1) only: optional RNA dot-bracket secondary structure constraints ((), pseudoknots [] {} <> Aa–Zz, multi-chain : or &). Leave empty for unconditioned folding.',
      },
      {
        key: 'seed',
        label: 'Seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 0,
        min: 0,
        max: 2_147_483_647,
        step: 1,
      },
      {
        key: 'tolerance',
        label: 'Early-stop tolerance',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 0,
        min: 0,
        max: 5,
        step: 0.1,
        unit: 'Å',
        upstreamDefaultHint: 'AF2 mono: 0 Å · Multimer: 0.5 Å',
        description: 'Cα RMSD convergence threshold (Å) between recycles to stop early (0 disables).',
      },
      {
        key: 'maxTotalFolds',
        label: 'Max total folds',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 16,
        min: 1,
        max: 64,
        step: 1,
        description: 'Campaign-wide cap on total refolds across multi-backbone designs.',
      },
      {
        key: 'templatePdbText',
        label: 'Template PDB / mmCIF text',
        kind: 'textarea',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'ATOM      1  N   ALA A   1 ...',
        description:
          "Optional inline PDB or mmCIF structural template (used when no \"template\" port edge is wired). Supported by AF2 Models 1–2, AF2-Multimer, AF3-lineage models, and Nucleo (RNA C1' templates). In BioEmu2 MD propagation mode this is the all-atom starting structure (x0) instead.",
      },
      {
        key: 'templateFilename',
        label: 'Template filename',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. template.pdb or template.cif',
        description: 'Optional display filename for an uploaded inline structural template.',
      },
      {
        key: 'templateSpanChains',
        label: 'Preserve inter-chain template geometry',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: true,
        description:
          'When a single multi-chain template covers multiple query chains, preserve cross-chain interface distances for AF2-Multimer and AF3-family models.',
      },
    ],
    crossValidate: (p, ctx) => {
      const errs: string[] = [];
      const modelId = (p.model !== undefined ? String(p.model) : 'monomer').trim();
      const foldModel = LOCALFOLD_MODEL_OPTIONS.find((m) => m.id === modelId);

      const inlineTplText = typeof p.templatePdbText === 'string' ? p.templatePdbText.trim() : '';
      const hasTemplatePort = Boolean(ctx?.connectedInputs?.has('template'));
      const missingTplUpload = Boolean(p.missingTemplateUpload) && !inlineTplText && !hasTemplatePort;
      const hasAnyTemplate = hasTemplatePort || hasInlineTemplateOrExpectation(p);

      // BioEmu2 MD propagation reads the template port / inline upload as its starting structure
      // (x0), not as a template; it is matched against the featurised atoms at run time.
      const isPropagation = isBioemu2PropagationParams(p);
      if (isPropagation) {
        if (!hasAnyTemplate) {
          errs.push(
            'BioEmu2 MD propagation requires an all-atom starting structure: connect a Fold, PULCHRA, cg2all, or PDB node to the template port, or upload a PDB/mmCIF.',
          );
        }
        const trajectories = Number(p.numSamples);
        if (p.numSamples !== undefined && Number.isFinite(trajectories) && trajectories > BIOEMU2_MAX_TRAJECTORIES) {
          errs.push(`BioEmu2 MD propagation runs at most ${BIOEMU2_MAX_TRAJECTORIES} trajectories (numSamples).`);
        }
      } else if (hasAnyTemplate && !isLocalFoldTemplateCapable(modelId)) {
        errs.push(
          foldModel?.family === 'bioemu2'
            ? `Structural templates are not supported by "${modelId}" (${foldModel.shortLabel} is template-free). Switch BioEmu2 to MD propagation mode to use the structure as the starting point, or remove the template.`
            : `Structural templates are not supported by "${modelId}" (${foldModel?.shortLabel ?? modelId} is template-free). Switch to AF2 Model 1–2, AF2-Multimer, or an AF3-family model, or remove the template.`,
        );
      }
      if (!isPropagation && !hasTemplatePort && inlineTplText.length > 0) {
        try {
          if (localFoldTemplateFamily(modelId) === 'rna') {
            parseRnaTemplateStructure(inlineTplText);
          } else {
            parseTemplateStructure(inlineTplText);
          }
        } catch (err) {
          if (err instanceof LocalFoldTemplateError) {
            errs.push(`Invalid inline template structure: ${err.message}`);
          } else {
            errs.push(
              `Invalid inline template structure: ${err instanceof Error ? err.message : String(err)}`,
            );
          }
        }
      }
      if (p.secondaryStructure !== undefined && p.secondaryStructure !== null && p.secondaryStructure !== '') {
        const ssCheck = validateDotBracketSecondaryStructure(p.secondaryStructure);
        if (!ssCheck.valid && ssCheck.error) {
          errs.push(ssCheck.error);
        } else if (ssCheck.normalized.length > 0 && modelId !== 'nucleo1') {
          errs.push(
            `Secondary structure conditioning (secondaryStructure) is only supported by Nucleo ("nucleo1"), not "${modelId}".`,
          );
        }
      }
      if (missingTplUpload) {
        const expectedName =
          typeof p.expectedTemplateFilename === 'string' && p.expectedTemplateFilename.trim()
            ? p.expectedTemplateFilename.trim()
            : 'template PDB/mmCIF';
        errs.push(
          `Shared inline template (${expectedName}) was omitted for URL size; re-upload the template structure or clear it before running.`,
        );
      }

      if (foldModel?.family === 'esmfold2') {
        const steps = p.esmfold2Steps;
        if (steps !== undefined && !ESMFOLD2_STEPS.some((n) => steps === n || steps === String(n))) {
          errs.push(`ESMFold2 diffusion schedule must be one of ${ESMFOLD2_STEPS.join(', ')}.`);
        }
        if ((p.msaMode ?? 'single') !== 'single') {
          errs.push('ESMFold2 requires single-sequence mode.');
        }
        return errs;
      }
      if (foldModel?.family === 'bioemu2') {
        const mode = p.bioemu2Mode;
        if (mode !== undefined && !BIOEMU2_MODES.some((m) => m === mode)) {
          errs.push(`BioEmu2 mode must be one of ${BIOEMU2_MODES.join(', ')}.`);
        }
      }
      const maxRecycles =
        foldModel?.family === 'bioemu2'
          ? BIOEMU2_MAX_RECYCLES
          : modelId === 'mol1' || modelId.startsWith('multimer')
            ? 20
            : 10;
      if (p.recycles !== undefined) {
        const rec = Number(p.recycles);
        if (Number.isFinite(rec) && Number.isInteger(rec) && rec > maxRecycles && rec <= 20) {
          errs.push(
            foldModel?.family === 'bioemu2'
              ? `recycles must be <= ${maxRecycles} for "${modelId}" (BioEmu2 runs at most ${maxRecycles + 1} trunk passes).`
              : `recycles must be <= ${maxRecycles} for "${modelId}" (up to 20 allowed for mol1 and AF2-Multimer).`,
          );
        }
      }
      if (String(p.msaMode ?? 'single') === 'a3m' && !String(p.msaA3mText ?? '').trim()) {
        errs.push('Custom .a3m MSA mode requires non-empty msaA3mText alignment data.');
      }
      return errs;
    },
  },
  thermompnn: {
    id: 'thermompnn',
    displayName: 'ThermoMPNN (ΔΔG Stability)',
    shortName: 'ThermoMPNN',
    stage: 'score',
    runtime: 'wgsl-custom',
    estimatedVramMB: 180,
    approxWeightsMB: 4,
    precisionWeightsMB: { int8: 1.9, fp16: 3.7, fp32: 7.4 },
    licenseNote: 'MIT (Kuhlman-Lab/ThermoMPNN · WebGPU port ramithuh/thermompnn-webgpu)',
    description:
      'Predicts single point-mutation stability changes (ΔΔG in kcal/mol, negative = stabilizing) across all 20 amino acids from a 3D protein backbone and paints per-residue stability onto B-factors.',
    inputs: {
      structure: { type: 'StructureArtifact' },
    },
    outputs: {
      mutations: { type: 'MutationMatrix' },
      structure: { type: 'StructureArtifact' },
    },
    paramSchema: [
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'fp16',
        options: [
          { value: 'fp16', label: 'FP16 (default · ~3.7 MB)' },
          { value: 'int8', label: 'INT8 (compact · ~1.9 MB)' },
          { value: 'fp32', label: 'FP32 (reference · ~7.4 MB)' },
        ],
        description: 'Weight storage precision streamed into WebGPU.',
      },
      {
        key: 'chain',
        label: 'Target Chain (optional)',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        placeholder: 'Auto (all protein chains) or e.g. A',
        description: 'Optional protein chain ID to scan; leave blank to score all protein chains.',
      },
      {
        key: 'bfactorAggregate',
        label: '3D B-Factor Statistic',
        kind: 'select',
        tier: 'advanced',
        defaultValue: 'best-stabilizing',
        options: [
          { value: 'best-stabilizing', label: 'Best stabilizing mutation (min ΔΔG)' },
          { value: 'mean-ddg', label: 'Mean ΔΔG across all 20 amino acids' },
          { value: 'worst-destabilizing', label: 'Worst destabilizing mutation (max ΔΔG)' },
        ],
        description: 'Per-position ΔΔG statistic painted into the output structure B-factor column.',
      },
    ],
  },
  esmc: {
    id: 'esmc',
    displayName: 'ESM-C 300M (Zero-Shot LLR)',
    shortName: 'ESM-C 300M',
    stage: 'score',
    runtime: 'wgsl-custom',
    estimatedVramMB: 620,
    approxWeightsMB: 335,
    precisionWeightsMB: { int8: 335, fp16: 667 },
    licenseNote: 'MIT (Biohub/esm · biohub/esmc-300m-2024-12 · WebGPU port ramithuh/esmc-webgpu)',
    description:
      'Sequence-only 333M-parameter protein language model computing L×20 zero-shot mutation log-likelihood ratios (wild-type or masked-marginal), naturalness / pseudo-perplexity tracks, and masked-position sequence fill.',
    inputs: {
      sequences: { type: 'SequenceSet', required: false },
      structure: { type: 'StructureArtifact', required: false },
    },
    outputs: {
      mutations: { type: 'MutationMatrix' },
      track: { type: 'ResidueTrack' },
      structure: { type: 'StructureArtifact', required: false },
      sequences: { type: 'SequenceSet' },
    },
    modeParamKey: 'mode',
    modes: [
      {
        id: 'wildtype',
        label: 'Wild-Type LLR (1 pass · fast)',
        description: 'Single unmasked forward pass (~40 ms) producing a complete L×20 LLR heatmap and WT log-probability track.',
        requiredInputs: [],
      },
      {
        id: 'masked',
        label: 'Masked-Marginal LLR & Naturalness',
        description: 'Full L-pass single-mask sweep computing exact masked-marginal LLR and pseudo-perplexity.',
        requiredInputs: [],
      },
      {
        id: 'fill',
        label: 'Masked-Position Fill',
        description: 'Mask chosen 1-based sequence positions and predict top-1 canonical amino acids.',
        requiredInputs: [],
      },
    ],
    paramSchema: [
      {
        key: 'mode',
        label: 'Scoring Mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'wildtype',
        options: [
          { value: 'wildtype', label: 'Wild-Type LLR (1 pass · fast)' },
          { value: 'masked', label: 'Masked-Marginal LLR & Pseudo-Perplexity (L passes)' },
          { value: 'fill', label: 'Masked-Position Sequence Fill' },
        ],
        description: 'Choose fast 1-pass LLR, exact L-pass masked-marginal scoring, or masked sequence fill.',
      },
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'int8',
        options: [
          { value: 'int8', label: 'INT8 (default · ~335 MB)' },
          { value: 'fp16', label: 'FP16 (near-FP32 · ~667 MB)' },
        ],
        description: 'Weight storage precision streamed into WebGPU.',
      },
      {
        key: 'maskPositions',
        label: 'Mask positions (1-based)',
        kind: 'text',
        tier: 'primary',
        defaultValue: '',
        modes: ['fill'],
        placeholder: 'e.g. 5, 12-15',
        description: '1-based residue positions or ranges to mask and predict in Fill mode.',
      },
      {
        key: 'capMode',
        label: 'Batch limit',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'follow-upstream',
        options: [
          { value: 'follow-upstream', label: 'Follow upstream (All, up to 8)' },
          { value: 'fixed', label: 'Fixed cap' },
        ],
        description: 'Automatically score incoming sequences (bounded by masked pass budget), or hold a fixed cap.',
      },
      {
        key: 'maxSequences',
        label: 'Max sequences',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 8,
        step: 1,
        description: 'Maximum candidate sequences scored when Batch limit is set to Fixed cap.',
      },
    ],
    crossValidate: (_p, ctx) => {
      if (ctx?.connectedInputs !== undefined) {
        if (!ctx.connectedInputs.has('sequences') && !ctx.connectedInputs.has('structure')) {
          return ['ESM-C 300M requires at least one connected "sequences" or "structure" input.'];
        }
      }
      return [];
    },
  },
  dyna1: {
    id: 'dyna1',
    displayName: 'Dyna-1 (Conformational Dynamics)',
    shortName: 'Dyna-1',
    stage: 'score',
    runtime: 'wgsl-custom',
    estimatedVramMB: 1150,
    approxWeightsMB: 844,
    precisionWeightsMB: { int8: 844, fp16: 1745, fp32: 3362 },
    licenseNote: 'MIT (Dyna-1 classifier & port) · ESM-3 small open v1 backbone',
    description:
      'Predicts per-residue millisecond conformational exchange probabilities (0 = rigid, 1 = flexible) using ESM-3 small + VQ-VAE Structure Encoder + Dyna-1 in WebGPU. Automatically conditions on both sequence and 3D backbone coordinates when a structure is connected (matching upstream dyna1.py --use_pdb_seq), and paints dynamics onto 3D B-factors.',
    inputs: {
      sequences: { type: 'SequenceSet', required: false },
      structure: { type: 'StructureArtifact', required: false },
    },
    outputs: {
      track: { type: 'ResidueTrack' },
      structure: { type: 'StructureArtifact', required: false },
      sequences: { type: 'SequenceSet' },
    },
    paramSchema: [
      {
        key: 'inputMode',
        label: 'Conditioning Mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'auto',
        options: [
          { value: 'auto', label: 'Auto (Seq + Structure if wired)' },
          { value: 'seq+struct', label: 'Sequence + Structure (recommended)' },
          { value: 'seq-only', label: 'Sequence only (omits 3D structure)' },
          { value: 'struct-only', label: 'Structure only' },
        ],
        description:
          'Auto uses ESM-3 VQ-VAE 3D structure tokens + sequence whenever a full-backbone structure is connected (~88 MB encoder cached once). Sequence-only skips 3D geometry cues and is best reserved for sequences without an available 3D structure.',
      },
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'int8',
        options: [
          { value: 'int8', label: 'INT8 (default · ~844 MB)' },
          { value: 'fp16', label: 'FP16 mixed (high accuracy · ~1.7 GB)' },
          { value: 'fp32', label: 'FP32 (reference · ~3.4 GB)' },
        ],
        description: 'Weight storage precision streamed into WebGPU (INT8 achieves r ≥ 0.9995 vs FP32).',
      },
      {
        key: 'capMode',
        label: 'Batch limit',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'follow-upstream',
        options: [
          { value: 'follow-upstream', label: 'Follow upstream (All, up to 8)' },
          { value: 'fixed', label: 'Fixed cap' },
        ],
        description: 'Automatically score all incoming sequences (up to 8), or hold a fixed cap.',
      },
      {
        key: 'maxSequences',
        label: 'Max sequences',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 1,
        min: 1,
        max: 8,
        step: 1,
        description: 'Maximum candidate sequences scored when Batch limit is set to Fixed cap.',
      },
    ],
    crossValidate: (p, ctx) => {
      const errs: string[] = [];
      if (ctx?.connectedInputs !== undefined) {
        const hasSeq = ctx.connectedInputs.has('sequences');
        const hasStruct = ctx.connectedInputs.has('structure');
        const mode = String(p.inputMode ?? 'auto');
        if (!hasSeq && !hasStruct) {
          errs.push('Dyna-1 requires at least one connected "sequences" or "structure" input.');
        } else if ((mode === 'struct-only' || mode === 'seq+struct') && !hasStruct) {
          errs.push(`Dyna-1 (${mode}) requires a connected "structure" input.`);
        }
      }
      return errs;
    },
  },
  gnina: {
    id: 'gnina',
    displayName: 'GNINA 1.3 (Ligand Docking & Affinity)',
    shortName: 'GNINA 1.3',
    stage: 'score',
    runtime: 'wgsl-custom',
    estimatedVramMB: 96,
    approxWeightsMB: 4,
    precisionWeightsMB: { int8: 2, fp16: 4, fp32: 7 },
    licenseNote: 'Apache-2.0 / GPLv2 (gnina/gnina 1.3 · WebGPU port ramithuh/gnina-webgpu)',
    description:
      'Pure-WebGPU 3D CNN protein–ligand docking engine & scorer (full 3-model default GNINA 1.3 ensemble: dense_1.3, dense_1.3_PT_KD_3, crossdock_default2018_KD_4 + Vina affinity grids). Supports flexible-ligand Monte Carlo + BFGS docking search with CNN rescoring, fast pose scoring, binding-pocket residue ablation (ΔCNN_VS), and rigid-body pose minimization.',
    inputs: {
      structure: { type: 'StructureArtifact' },
      ligands: { type: 'SmallMoleculeArtifact', required: false },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
      ligands: { type: 'SmallMoleculeArtifact', required: false },
      track: { type: 'ResidueTrack', required: false },
    },
    modeParamKey: 'taskMode',
    modes: [
      {
        id: 'score',
        label: 'Score Pose',
        description:
          'Score holo ligand (or pasted SDF/MOL2 poses) with the 3-model GNINA 1.3 CNN ensemble (CNNscore, CNNaffinity pK, CNN_VS) + Vina energy breakdown (~65 ms warm).',
        requiredInputs: ['structure'],
      },
      {
        id: 'dock',
        label: 'Dock Ligand',
        description:
          'Flexible-ligand docking search (Vina 3D affinity grids + seeded Monte Carlo & BFGS over translations, rotations, and rotatable torsions) followed by WebGPU 3-model CNN rescoring & multi-pose ranking.',
        requiredInputs: ['structure'],
      },
      {
        id: 'pocket-scan',
        label: 'Pocket Contribution Scan',
        description:
          'Per-residue CNN ablation (ΔCNN_VS) across binding-pocket residues within pocketRadius Å — paints favorable/unfavorable contacts onto 3D B-factors and emits a ResidueTrack.',
        requiredInputs: ['structure'],
      },
      {
        id: 'minimize',
        label: 'Minimize Pose',
        description:
          'Rigid-body pose optimization minimizing Vina − cnnWeight·log(CNNscore) and emitting the refined holo 3D complex with before→after score deltas.',
        requiredInputs: ['structure'],
      },
    ],
    paramSchema: [
      {
        key: 'taskMode',
        label: 'Task Mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'score',
        options: [
          { value: 'score', label: 'Score Pose (CNN + Vina · ~65 ms)' },
          { value: 'dock', label: 'Dock Ligand (Flexible MC + BFGS + CNN)' },
          { value: 'pocket-scan', label: 'Pocket Contribution Scan (ΔCNN_VS)' },
          { value: 'minimize', label: 'Minimize Pose (Rigid-body refinement)' },
        ],
        description:
          'Choose fast ensemble scoring, flexible-ligand docking search, binding-pocket residue CNN ablation mapping, or rigid-body CNN+Vina pose minimization.',
      },
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'fp16',
        options: [
          { value: 'fp16', label: 'FP16 (default · 3.6 MB · relRMS ~1e-6)' },
          { value: 'int8', label: 'INT8 (compact · 1.8 MB · relRMS ~1e-5)' },
          { value: 'fp32', label: 'FP32 (reference · 7.1 MB)' },
        ],
        description: 'Weight precision streamed into WebGPU (all 3 ensemble models fit in a single <8 MB shard).',
      },
      {
        key: 'dockLigandCcd',
        label: 'Ligand CCD Code (RCSB)',
        kind: 'text',
        tier: 'primary',
        modes: ['dock'],
        role: 'inputFallback',
        boundByPort: 'ligands',
        defaultValue: '',
        placeholder: 'Auto (redock holo) or e.g. BTN, ATP, I4B, MK1',
        description:
          'Optional 1–5 char RCSB Chemical Component Dictionary code to fetch an ideal 3D ligand conformer and dock into the pocket. Leave blank to redock the structure’s holo ligand (or paste SDF/MOL2 in Advanced).',
      },
      {
        key: 'pocketResidues',
        label: 'Pocket Box Residues',
        kind: 'residue-list',
        tier: 'primary',
        modes: ['dock'],
        studioRole: 'hotspot',
        defaultValue: '',
        placeholder: 'Auto from holo ligand, or e.g. A45, A79, A90',
        description:
          'Receptor residues defining the docking autobox (+4 Å padding). Leave blank on holo complexes to autobox around the native ligand; required when docking into an apo structure.',
      },
      {
        key: 'exhaustiveness',
        label: 'Exhaustiveness',
        kind: 'integer',
        tier: 'primary',
        modes: ['dock'],
        defaultValue: 8,
        min: 1,
        max: 16,
        step: 1,
        description: 'Independent randomized Monte Carlo + BFGS search chains (8 = GNINA default).',
      },
      {
        key: 'numModes',
        label: 'Max Docked Poses',
        kind: 'integer',
        tier: 'primary',
        modes: ['dock'],
        defaultValue: 5,
        min: 1,
        max: 9,
        step: 1,
        description: 'Maximum distinct clustered poses returned and viewable in 3D (separated by ≥ 1.0 Å RMSD).',
      },
      {
        key: 'ligandCode',
        label: 'Target Ligand Code',
        kind: 'text',
        tier: 'primary',
        modes: ['score', 'pocket-scan', 'minimize'],
        defaultValue: '',
        placeholder: 'Auto-detect (e.g. BTN, DHZ, or A:300)',
        description:
          'Optional CCD code (e.g. BTN, DHZ) or chain:resnum selector to pick a specific organic ligand from a multi-ligand holo structure. Leave blank to auto-select the largest organic ligand.',
      },
      {
        key: 'pocketRadius',
        label: 'Pocket Radius',
        kind: 'number',
        tier: 'primary',
        modes: ['pocket-scan'],
        defaultValue: 5.0,
        min: 3.0,
        max: 8.0,
        step: 0.5,
        unit: 'Å',
        description: 'Heavy-atom distance cutoff around the ligand for per-residue CNN ablation.',
      },
      {
        key: 'minimizeIterations',
        label: 'Minimization Iterations',
        kind: 'integer',
        tier: 'primary',
        modes: ['minimize'],
        defaultValue: 4,
        min: 1,
        max: 12,
        step: 1,
        description: 'Number of rigid-body coordinate-descent refinement iterations (12 candidate steps per iteration).',
      },
      {
        key: 'ligandSdf',
        label: 'External Ligand (SDF / MOL2)',
        kind: 'textarea',
        tier: 'advanced',
        role: 'inputFallback',
        boundByPort: 'ligands',
        defaultValue: '',
        placeholder: 'Optional V2000/V3000 SDF (single or multi-pose) or MOL2 text to dock or score against the receptor',
        description:
          'When provided, uses these external ligand pose(s) instead of extracting a holo HETATM ligand or fetching a CCD code.',
      },
      {
        key: 'sortBy',
        label: 'Rank Poses By',
        kind: 'select',
        tier: 'advanced',
        modes: ['dock'],
        defaultValue: 'cnnScore',
        options: [
          { value: 'cnnScore', label: 'CNNscore (pose probability · default)' },
          { value: 'cnnVS', label: 'CNN_VS (virtual screening)' },
          { value: 'cnnAffinity', label: 'CNNaffinity (pK)' },
          { value: 'vina', label: 'Vina energy (kcal/mol)' },
        ],
        description: 'Criterion used to rank final docked poses.',
      },
      {
        key: 'autoboxAdd',
        label: 'Autobox Padding',
        kind: 'number',
        tier: 'advanced',
        modes: ['dock'],
        defaultValue: 4.0,
        min: 2.0,
        max: 12.0,
        step: 0.5,
        unit: 'Å',
        description: 'Padding added around the reference ligand or pocket residues on each box face.',
      },
      {
        key: 'seed',
        label: 'Random Seed',
        kind: 'integer',
        tier: 'advanced',
        modes: ['dock'],
        defaultValue: 42,
        min: 0,
        max: 999999,
        step: 1,
        description: 'Deterministic PRNG seed for reproducible Monte Carlo docking trajectories.',
      },
      {
        key: 'workers',
        label: 'MC Search Workers',
        kind: 'integer',
        tier: 'advanced',
        modes: ['dock'],
        defaultValue: 0,
        min: 0,
        max: 8,
        step: 1,
        upstreamDefaultHint: '0 = Auto (up to 8 CPU workers)',
        description:
          'Web Workers used for parallel Monte Carlo + BFGS search chains (0 = auto up to min(8, CPU cores, exhaustiveness); 1 = single-threaded). Automatically falls back to 1 if nested Workers are blocked.',
      },
      {
        key: 'includeMetals',
        label: 'Keep Metal Cofactors in Receptor',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: true,
        description:
          'Retain monoatomic catalytic/structural metal ions (e.g. ZN, MG, FE, CA) in the receptor during docking/scoring (recommended for metalloenzymes like 1CTT).',
      },
      {
        key: 'maxPocketResidues',
        label: 'Max Pocket Residues',
        kind: 'integer',
        tier: 'advanced',
        modes: ['pocket-scan'],
        defaultValue: 24,
        min: 4,
        max: 48,
        step: 1,
        description: 'Maximum closest pocket residues ablated during Pocket Contribution Scan.',
      },
      {
        key: 'cnnWeight',
        label: 'CNN Objective Weight',
        kind: 'number',
        tier: 'advanced',
        modes: ['minimize'],
        defaultValue: 1.0,
        min: 0,
        max: 5,
        step: 0.25,
        description: 'Weight w on −w·log(CNNscore) added to Vina score during rigid-body pose minimization.',
      },
    ],
    crossValidate: (_p, ctx) => {
      const errs: string[] = [];
      if (ctx?.connectedInputs !== undefined && !ctx.connectedInputs.has('structure')) {
        errs.push('GNINA 1.3 requires a connected "structure" input (holo complex or receptor).');
      }
      return errs;
    },
  },
  'top-k-filter': {
    id: 'top-k-filter',
    displayName: 'Sequence Filter / Top-K Ranker',
    shortName: 'Top-K Filter',
    stage: 'score',
    runtime: 'cpu-ts',
    estimatedVramMB: 0,
    approxWeightsMB: 0,
    licenseNote: 'Built-in deterministic sequence ranker and filter',
    description:
      'Ranks and filters candidate sequences per backbone or globally by inverse-folding score before structure prediction.',
    inputs: {
      sequences: { type: 'SequenceSet' },
    },
    outputs: {
      sequences: { type: 'SequenceSet' },
    },
    paramSchema: [
      {
        key: 'mode',
        label: 'Grouping mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'per-backbone',
        options: [
          { value: 'per-backbone', label: 'Per backbone (round-robin fair cap)' },
          { value: 'global', label: 'Global across all backbones' },
        ],
        description: 'Rank sequences independently within each backbone or globally across all candidates.',
      },
      {
        key: 'topK',
        label: 'Top K',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 2,
        min: 1,
        max: 16,
        step: 1,
        description: 'Maximum sequences kept per backbone (or overall in global mode).',
      },
      {
        key: 'maxTotal',
        label: 'Max total',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 8,
        min: 1,
        max: 64,
        step: 1,
        description: 'Campaign-wide cap on retained sequences passed downstream.',
      },
      {
        key: 'metric',
        label: 'Ranking metric',
        kind: 'select',
        tier: 'advanced',
        defaultValue: 'score',
        options: [
          { value: 'score', label: 'Designed-chain score' },
          { value: 'globalScore', label: 'Global sequence score' },
        ],
        description: 'Numeric candidate score used to rank sequences (missing scores sort last).',
      },
      {
        key: 'direction',
        label: 'Sort direction',
        kind: 'select',
        tier: 'advanced',
        defaultValue: 'min',
        options: [
          { value: 'min', label: 'Lowest first (best MPNN score)' },
          { value: 'max', label: 'Highest first' },
        ],
        description: 'Lowest first selects best ProteinMPNN negative log-likelihood scores.',
      },
    ],
  },
  'code-transform': {
    id: 'code-transform',
    displayName: 'Code Transform (sandboxed script)',
    shortName: 'Code',
    stage: 'score',
    runtime: 'cpu-ts',
    estimatedVramMB: 0,
    approxWeightsMB: 0,
    licenseNote: 'User script in a QuickJS WASM sandbox (MIT); no network or storage access',
    description:
      'Filter, rank, mutate, or score candidates with a short sandboxed JavaScript script in an isolated QuickJS-WASM worker.',
    inputs: {
      sequences: { type: 'SequenceSet', required: false },
      structure: { type: 'StructureArtifact', required: false },
      folds: { type: 'FoldedStructure', required: false },
      counterFolds: { type: 'FoldedStructure', required: false },
      metrics: { type: 'DesignabilityMetrics', required: false },
      table: { type: 'PropertyTable', required: false },
      mutations: { type: 'MutationMatrix', required: false },
      track: { type: 'ResidueTrack', required: false },
    },
    outputs: {
      sequences: { type: 'SequenceSet', required: false },
      folds: { type: 'FoldedStructure', required: false },
      metrics: { type: 'DesignabilityMetrics', required: false },
      track: { type: 'ResidueTrack', required: false },
      structure: { type: 'StructureArtifact', required: false },
      table: { type: 'PropertyTable', required: false },
    },
    modeParamKey: 'mode',
    modes: [
      {
        id: 'filter-sequences',
        label: 'Filter sequences',
        description: 'Select and optionally re-rank candidate sequences without mutating sequence strings.',
        requiredInputs: ['sequences'],
        activeOutputs: ['sequences'],
      },
      {
        id: 'transform-sequences',
        label: 'Transform sequences',
        description: 'Emit mutated or derived sequences referencing upstream candidates.',
        requiredInputs: ['sequences'],
        activeOutputs: ['sequences'],
      },
      {
        id: 'filter-folds',
        label: 'Filter folds',
        description: 'Select a subset of folded structures by pLDDT, pTM, geometry, or custom criteria.',
        requiredInputs: ['folds'],
        activeOutputs: ['folds'],
      },
      {
        id: 'filter-metrics',
        label: 'Filter metrics',
        description: 'Filter designability scoring rows and recompute pass rate / best candidate.',
        requiredInputs: ['metrics'],
        activeOutputs: ['metrics'],
      },
      {
        id: 'score-residues',
        label: 'Score residues',
        description: 'Compute a per-residue numeric ResidueTrack from input structure coordinates.',
        requiredInputs: ['structure'],
        activeOutputs: ['track', 'structure'],
      },
      {
        id: 'assay',
        label: 'Assay / Verdict',
        description:
          'Combine any subset of connected upstream artifacts (holo/apo folds, structures, metrics, tables, mutations, tracks) into a structured PropertyTable verdict.',
        requiredInputs: [],
        activeOutputs: ['table'],
      },
    ],
    paramSchema: [
      {
        key: 'mode',
        label: 'Transform mode',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'filter-sequences',
        options: [
          { value: 'filter-sequences', label: 'Filter sequences (SequenceSet → SequenceSet)' },
          { value: 'transform-sequences', label: 'Transform sequences (SequenceSet → SequenceSet)' },
          { value: 'filter-folds', label: 'Filter folds (FoldedStructure → FoldedStructure)' },
          { value: 'filter-metrics', label: 'Filter metrics (DesignabilityMetrics → DesignabilityMetrics)' },
          { value: 'score-residues', label: 'Score residues (Structure → ResidueTrack)' },
          { value: 'assay', label: 'Assay / Verdict (Multi-input → PropertyTable)' },
        ],
        description: 'Controls the required input port, active output port, and return-object contract.',
      },
      {
        key: 'code',
        label: 'Script (QuickJS sandbox)',
        kind: 'textarea',
        tier: 'primary',
        defaultValue:
          '// keep soluble-looking designs; best score first\n' +
          'const ok = input.sequences.filter(s =>\n' +
          '  bio.seq.gravy(s.sequence) < 0.2 && Math.abs(bio.seq.charge(s.sequence, 7)) <= 6);\n' +
          'ok.sort((a, b) => (a.score ?? 1e9) - (b.score ?? 1e9));\n' +
          'return { keep: ok.slice(0, 8).map(s => s.index) };',
        placeholder: 'return { keep: input.sequences.map(s => s.index) };',
        description:
          'JavaScript function body executed in an isolated QuickJS-WASM worker with `input`, `bio`, and `console.log`. Zero network or storage access.',
      },
      {
        key: 'seed',
        label: 'PRNG seed',
        kind: 'integer',
        tier: 'advanced',
        defaultValue: 0,
        min: 0,
        max: 4294967295,
        step: 1,
        description: 'Deterministic 32-bit seed backing Math.random() and bio.rng(seed).',
      },
      {
        key: 'runtime',
        label: 'Sandbox runtime',
        kind: 'select',
        tier: 'advanced',
        defaultValue: 'quickjs-v1',
        options: [{ value: 'quickjs-v1', label: 'QuickJS (JavaScript)' }],
        description: 'Pinned WASM interpreter build bound into cache keys and provenance.',
      },
      {
        key: 'trackLabel',
        label: 'Track label',
        kind: 'text',
        tier: 'advanced',
        defaultValue: 'Custom score',
        modes: ['score-residues'],
        description: 'Display label for the emitted ResidueTrack in score-residues mode.',
      },
    ],
    crossValidate: (p, ctx) => {
      const errs: string[] = [];
      if (ctx?.connectedInputs !== undefined) {
        const mode = typeof p.mode === 'string' && p.mode ? p.mode : 'filter-sequences';
        const reqMap: Record<string, string> = {
          'filter-sequences': 'sequences',
          'transform-sequences': 'sequences',
          'filter-folds': 'folds',
          'filter-metrics': 'metrics',
          'score-residues': 'structure',
        };
        const reqPort = reqMap[mode];
        if (reqPort && !ctx.connectedInputs.has(reqPort)) {
          errs.push(`Mode "${mode}" requires a connected "${reqPort}" input.`);
        } else if (mode === 'assay' && ctx.connectedInputs.size === 0) {
          errs.push(
            'Mode "assay" requires at least one connected input (folds, counterFolds, structure, sequences, metrics, table, mutations, or track).',
          );
        }
      }
      return errs;
    },
  },
  'structure-compare': {
    id: 'structure-compare',
    displayName: '3D Superpose / Compare',
    shortName: '3D Compare',
    stage: 'score',
    runtime: 'cpu-ts',
    estimatedVramMB: 0,
    approxWeightsMB: 0,
    licenseNote: 'Built-in multi-model Kabsch / Motif superposition viewer',
    description:
      'Superimposes multiple structures or predicted folds (up to 6) in distinct colors with automatic Full or Motif Substructure Kabsch alignment and pairwise Cα RMSD — persisted cleanly in shareable #g= links.',
    inputs: {
      reference: { type: 'StructureArtifact', required: false },
      structures: { type: 'StructureArtifact', multiple: true },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
    },
    paramSchema: [
      {
        key: 'layout',
        label: '3D Layout',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'overlay',
        options: [
          { value: 'overlay', label: 'Overlay (superposed)' },
          { value: 'side-by-side', label: 'Side-by-Side' },
        ],
        description: 'Superimpose all connected structures in one frame or arrange side-by-side.',
      },
      {
        key: 'colorMode',
        label: 'Color By',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'by-model',
        options: [
          { value: 'by-model', label: 'Distinct color per input' },
          { value: 'plddt', label: 'pLDDT confidence' },
          { value: 'track', label: 'Per-residue track (Dyna-1 / ΔΔG / LLR / GNINA)' },
        ],
        description:
          'Color each connected structure/motif distinctly, by per-residue pLDDT, or by its painted per-residue track (other inputs muted gray).',
      },
      {
        key: 'alignKabsch',
        label: 'Kabsch align (Full / Motif)',
        kind: 'boolean',
        tier: 'primary',
        defaultValue: true,
        description: 'Align structures onto the reference/first model using Full or Motif Substructure Kabsch.',
      },
      {
        key: 'mergeIdentical',
        label: 'Merge identical structures',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: true,
        description:
          'In Overlay, show inputs with identical coordinates (e.g. a Dyna-1 / ThermoMPNN painted copy and its parent backbone) as one cartoon instead of z-fighting duplicates.',
      },
    ],
  },
  pulchra: {
    id: 'pulchra',
    displayName: 'PULCHRA All-Atom Rebuild',
    shortName: 'PULCHRA',
    stage: 'score',
    runtime: 'cpu-ts',
    estimatedVramMB: 0,
    approxWeightsMB: 0,
    licenseNote: 'PULCHRA 3.06 (Rotkiewicz & Skolnick 2008), MIT; built-in TypeScript port',
    description:
      'Rebuilds an all-atom model (backbone N/C/O, side chains, optional amide H) from a Cα-only, backbone or partial trace with PULCHRA 3.06. Keeps input atoms, chain IDs and numbering; a connected sequence set is threaded onto the trace before side-chain packing.',
    inputs: {
      structure: { type: 'StructureArtifact' },
      sequences: { type: 'SequenceSet', required: false },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
    },
    paramSchema: [
      {
        key: 'reconstructBackbone',
        label: 'Rebuild backbone (N, C, O)',
        kind: 'boolean',
        tier: 'primary',
        defaultValue: true,
        description:
          'Place missing backbone N, C, O and the C-terminal OXT from Cα-geometry statistics. Input backbone atoms are kept.',
      },
      {
        key: 'reconstructSidechains',
        label: 'Rebuild side chains',
        kind: 'boolean',
        tier: 'primary',
        defaultValue: true,
        description: 'Place side-chain heavy atoms from the rotamer library. Off returns a backbone-only (N, Cα, C, O) model.',
      },
      {
        key: 'optimizeCa',
        label: 'Refine Cα trace',
        kind: 'boolean',
        tier: 'primary',
        defaultValue: false,
        description:
          'Relax distorted traces toward 3.8 Å Cα–Cα bonds, 80–150° angles and no Cα clashes before rebuilding; every non-Cα atom is then rebuilt from the refined trace.',
      },
      {
        key: 'optimizeHbonds',
        label: 'Optimize backbone H-bonds',
        kind: 'boolean',
        tier: 'primary',
        defaultValue: false,
        description: 'Rotate peptide plates (±10°) to improve the DSSP backbone hydrogen-bond energy.',
      },
      {
        key: 'fixClashes',
        label: 'Fix side-chain clashes',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: true,
        description: 'Swap rotamers among the 10 closest library bins to remove heavy-atom contacts under 1.6 Å.',
      },
      {
        key: 'maxCaShift',
        label: 'Max Cα shift',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 0.5,
        min: 0,
        max: 5,
        step: 0.1,
        unit: 'Å',
        description: 'Free Cα displacement before the restraint to the input trace engages (Cα refinement only).',
      },
      {
        key: 'detectCisProline',
        label: 'Detect cis-prolines',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: false,
        description: 'Treat prolines with a ~2.9 Å Cα–Cα distance as cis peptides during Cα refinement.',
      },
      {
        key: 'outputHydrogens',
        label: 'Add backbone amide H',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: false,
        description: 'Place amide hydrogens on non-proline residues, 1.08 Å from N and anti to the preceding C=O.',
      },
    ],
  },
  cg2all: {
    id: 'cg2all',
    displayName: 'cg2all All-Atom Backmapping',
    shortName: 'cg2all',
    stage: 'score',
    runtime: 'wgsl-custom',
    estimatedVramMB: 96,
    approxWeightsMB: 8.1,
    precisionWeightsMB: { fp16: 8.1, int8: 4.8 },
    licenseNote: 'Apache-2.0 (code) · MIT (SE3Transformer) · CC-BY-4.0 (weights, Zenodo 8393343 · ramithuh/cg2all-webgpu @ ab35079b1fab667ec00a23f6a6cf3fd863cb01e1)',
    description:
      'Neural Cα-trace → all-atom backmapping with the cg2all CalphaBasedModel (Heo & Feig 2024): a 6-layer rotation-equivariant graph transformer predicts per-residue backbone frames and torsion angles that place every heavy atom (and optional CHARMM hydrogens) by rigid-group assembly. Keeps chain IDs, numbering and B-factors; a connected sequence set is threaded onto the trace first.',
    inputs: {
      structure: { type: 'StructureArtifact' },
      sequences: { type: 'SequenceSet', required: false },
    },
    outputs: {
      structure: { type: 'StructureArtifact' },
    },
    paramSchema: [
      {
        key: 'variant',
        label: 'Checkpoint',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'ca',
        options: [
          { value: 'ca', label: 'CalphaBasedModel (Cα refined by the model)' },
          { value: 'ca-fix', label: 'CalphaBasedModel-FIX (input Cα kept exactly)' },
        ],
        description:
          'The FIX checkpoint pins every Cα to its input position (cg2all --fix); the default lets the network nudge Cα atoms for better backbone geometry.',
      },
      {
        key: 'precision',
        label: 'Weight Precision',
        kind: 'select',
        tier: 'primary',
        defaultValue: 'fp16',
        options: [
          { value: 'fp16', label: 'FP16 (default · ~8.1 MB)' },
          { value: 'int8', label: 'INT8 (compact · ~4.8 MB)' },
        ],
        description: 'Storage precision of the radial-profile weights (dequantized to FP32 on load; compute is FP32).',
      },
      {
        key: 'outputHydrogens',
        label: 'Output hydrogens',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: false,
        description: 'Write the hydrogens cg2all predicts (CHARMM36 topology, PDB names) instead of a heavy-atom model.',
      },
      {
        key: 'preserveLigands',
        label: 'Keep ligands',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: true,
        description: 'Copy non-water HETATM groups (and nucleic acids) from the input into the all-atom model unchanged.',
      },
    ],
  },
  'designability-scorer': {
    id: 'designability-scorer',
    displayName: 'Designability Scorer (Kabsch)',
    shortName: 'scRMSD / scTM',
    stage: 'score',
    runtime: 'cpu-ts',
    estimatedVramMB: 0,
    approxWeightsMB: 0,
    licenseNote: 'Built-in Kabsch superposition & geometry analysis',
    description:
      'Superimposes each predicted structure onto the designed backbone via exact Kabsch alignment and computes scRMSD (Å), scTM, mean pLDDT, pTM, radius of gyration (Rg), steric clashes, and pass rate.',
    inputs: {
      structure: { type: 'StructureArtifact' },
      folds: { type: 'FoldedStructure' },
    },
    outputs: {
      metrics: { type: 'DesignabilityMetrics' },
    },
    paramSchema: [
      {
        key: 'scRmsdThreshold',
        label: 'scRMSD <',
        kind: 'number',
        tier: 'primary',
        defaultValue: 2.0,
        min: 0.5,
        max: 10,
        step: 0.1,
        unit: 'Å',
        upstreamDefaultHint: 'Standard gate: < 2.0 Å',
        description: 'Maximum self-consistency Cα RMSD (Å) required to pass designability.',
      },
      {
        key: 'plddtThreshold',
        label: 'pLDDT ≥',
        kind: 'integer',
        tier: 'primary',
        defaultValue: 70,
        min: 10,
        max: 99,
        step: 5,
        upstreamDefaultHint: 'Standard gate: ≥ 70',
        description: 'Minimum mean pLDDT confidence score required to pass.',
      },
      {
        key: 'motifRmsdThreshold',
        label: 'Motif RMSD threshold',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 1.0,
        min: 0.1,
        max: 10,
        step: 0.1,
        unit: 'Å',
        upstreamDefaultHint: 'MotifBench gate: < 1.0 Å',
        description: 'Maximum refolded motif Cα RMSD (Å) against native template coordinates.',
      },
      {
        key: 'ipaeThreshold',
        label: 'iPAE threshold',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 10.0,
        min: 1,
        max: 31.75,
        step: 0.5,
        unit: 'Å',
        upstreamDefaultHint: 'RFdiffusion / BindCraft gate: < 10.0 Å',
        description: 'Maximum mean cross-chain interface PAE (Å) for multimer complexes.',
      },
      {
        key: 'ipsaeThreshold',
        label: 'ipSAE threshold (0 = off)',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 0,
        min: 0,
        max: 1,
        step: 0.05,
        upstreamDefaultHint: 'Optional Dunbrack gate (e.g. 0.6)',
        description: 'Minimum Dunbrack ipSAE interface score (0 disables this gate).',
      },
      {
        key: 'targetAlignedBinderRmsdThreshold',
        label: 'Target-aligned binder RMSD',
        kind: 'number',
        tier: 'advanced',
        defaultValue: 4.0,
        min: 0.5,
        max: 20,
        step: 0.5,
        unit: 'Å',
        upstreamDefaultHint: 'Default: 4.0 Å',
        description: 'Maximum binder Cα RMSD (Å) after superimposing the locked target chain.',
      },
      {
        key: 'allowExternalReference',
        label: 'Allow external reference comparison',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: false,
        description: 'Explicitly compare folds against a non-parent reference structure (self-consistency PASS remains off).',
      },
      {
        key: 'strictLineage',
        label: 'Strict lineage check (throw on mismatch)',
        kind: 'boolean',
        tier: 'advanced',
        defaultValue: false,
        description: 'Fail execution instead of emitting a warning when fold lineage mismatches the reference.',
      },
      {
        key: 'residueMapping',
        label: 'Explicit residue mapping',
        kind: 'text',
        tier: 'advanced',
        defaultValue: '',
        placeholder: 'e.g. 0:0, 1:1, 2:2',
        description: 'Optional 0-based "foldIdx:refIdx" pairs for external-reference Kabsch superposition.',
      },
    ],
    crossValidate: (p) => {
      const err = validateResidueMappingSyntax(p.residueMapping);
      return err ? [err] : [];
    },
  },
  'admet-ai': ADMET_AI_MANIFEST,
  aimnet2: AIMNET2_MANIFEST,
  'stab-ddg': STAB_DDG_MANIFEST,
  palm: PALM_MANIFEST,
  ablang2: ABLANG2_MANIFEST,
  idpfold2: IDPFOLD2_MANIFEST,
};

/**
 * Per-adapter output ports that act as passthrough relays rather than the node's primary
 * computed modality (e.g., AbLang2 relays `sequences` even in `seqcoding`/`rescoding` mode).
 * Used by the unified primary-output chooser so non-passthrough outputs win without changing
 * global `PORT_TYPE_PRIORITY`.
 */
export const PASSTHROUGH_OUTPUT_PORTS: Readonly<Record<string, ReadonlySet<string>>> = {
  ablang2: new Set(['sequences']),
};

/**
 * Adapters whose primary interactive output is a 3D conformational ensemble even when a
 * summary `PropertyTable` or `ResidueTrack` is emitted alongside `structure`.
 */
export const ENSEMBLE_3D_PRIMARY_ADAPTERS: ReadonlySet<string> = new Set(['idpfold2']);

export interface PresetDefinition {
  id: string;
  name: string;
  badge: string;
  summary: string;
  graph: WorkflowGraph;
}

export const WORKFLOW_PRESETS: PresetDefinition[] = [
  {
    id: 'genie3-mpnn-af2',
    name: 'Genie 3 → Cα-ProteinMPNN → LocalFold',
    badge: 'Fast Backbone Diffusion',
    summary:
      'Generate a de novo Cα protein backbone with Genie 3 (23.3M parameters), design sequences with Cα-ProteinMPNN, fold with LocalFold, and score scRMSD and scTM.',
    graph: {
      id: 'genie3-mpnn-af2',
      name: 'Genie 3 → Cα-ProteinMPNN → LocalFold',
      nodes: [
        {
          id: 'gen',
          adapterId: 'genie3',
          label: 'Genie 3',
          params: {
            length: 80,
            nSampleStep: 100,
            directionScale: 0.8,
            noiseScale: 1.0,
            predictSequence: true,
            seed: 42,
          },
        },
        {
          id: 'mpnn',
          adapterId: 'web-protein-mpnn',
          label: 'Cα-ProteinMPNN',
          params: { family: 'ca', modelName: 'v_48_020', numSequences: 2, temperature: 0.1, seed: 42 },
        },
        {
          id: 'fold',
          adapterId: 'localfold-af2',
          label: 'AF2 Model 1',
          params: { model: 'monomer', recycles: 1, capMode: 'follow-upstream', maxSequences: 2, seed: 0 },
        },
        {
          id: 'score',
          adapterId: 'designability-scorer',
          label: 'scRMSD / scTM',
          params: { scRmsdThreshold: 2.0, plddtThreshold: 70 },
        },
      ],
      edges: [
        { fromNode: 'gen', fromPort: 'structure', toNode: 'mpnn', toPort: 'structure' },
        { fromNode: 'mpnn', fromPort: 'sequences', toNode: 'fold', toPort: 'sequences' },
        { fromNode: 'gen', fromPort: 'structure', toNode: 'score', toPort: 'structure' },
        { fromNode: 'fold', fromPort: 'folds', toNode: 'score', toPort: 'folds' },
      ],
    },
  },
  {
    id: 'rfd4-refold-native',
    name: 'RFD4-Proteina → LocalFold',
    badge: 'All-Atom Co-Design + Designability',
    summary:
      'Generate a de novo protein (backbone and sequence) with RFD4-Proteina, fold its native designed sequence with LocalFold (AlphaFold2), and score scRMSD.',
    graph: {
      id: 'rfd4-refold-native',
      name: 'RFD4-Proteina → LocalFold',
      nodes: [
        {
          id: 'gen',
          adapterId: 'rfd4-proteina',
          label: 'RFD4-Proteina',
          params: {
            length: 70,
            nsteps: 60,
            recycleSchedule: 'low',
            earlyStop: true,
            seed: 42,
            customSpecYaml: '',
          },
        },
        {
          id: 'fold',
          adapterId: 'localfold-af2',
          label: 'AF2 Model 1',
          params: { recycles: 1, maxSequences: 1, seed: 0 },
        },
        {
          id: 'score',
          adapterId: 'designability-scorer',
          label: 'scRMSD / scTM',
          params: { scRmsdThreshold: 2.0, plddtThreshold: 70 },
        },
      ],
      edges: [
        { fromNode: 'gen', fromPort: 'sequences', toNode: 'fold', toPort: 'sequences' },
        { fromNode: 'gen', fromPort: 'structure', toNode: 'score', toPort: 'structure' },
        { fromNode: 'fold', fromPort: 'folds', toNode: 'score', toPort: 'folds' },
      ],
    },
  },
  {
    id: 'pdb-refold-qc',
    name: 'PDB → SolubleMPNN → LocalFold',
    badge: 'Quick Start Pipeline',
    summary:
      'Start from the built-in 53-residue 3-helix bundle (or any uploaded PDB/mmCIF), design sequences with SolubleMPNN, fold with LocalFold, and inspect Kabsch superposition and scRMSD.',
    graph: {
      id: 'pdb-refold-qc',
      name: 'PDB → SolubleMPNN → LocalFold',
      nodes: [
        {
          id: 'src',
          adapterId: 'pdb-input',
          label: 'Backbone Input',
          params: { mode: 'demo-bundle', pdbText: '', filename: 'demo_3helix_53aa.pdb' },
        },
        {
          id: 'mpnn',
          adapterId: 'web-protein-mpnn',
          label: 'SolubleMPNN',
          params: {
            family: 'solublempnn',
            modelName: 'v_48_020',
            numSequences: 2,
            temperature: 0.1,
            seed: 42,
            fixedPositions: '',
          },
        },
        {
          id: 'fold',
          adapterId: 'localfold-af2',
          label: 'AF2 Model 1',
          params: { recycles: 1, capMode: 'follow-upstream', maxSequences: 2, seed: 0 },
        },
        {
          id: 'score',
          adapterId: 'designability-scorer',
          label: 'scRMSD / scTM',
          params: { scRmsdThreshold: 2.0, plddtThreshold: 70 },
        },
      ],
      edges: [
        { fromNode: 'src', fromPort: 'structure', toNode: 'mpnn', toPort: 'structure' },
        { fromNode: 'mpnn', fromPort: 'sequences', toNode: 'fold', toPort: 'sequences' },
        { fromNode: 'src', fromPort: 'structure', toNode: 'score', toPort: 'structure' },
        { fromNode: 'fold', fromPort: 'folds', toNode: 'score', toPort: 'folds' },
      ],
    },
  },
  {
    id: 'rfd4-mpnn-refold',
    name: 'RFD4-Proteina → SolubleMPNN → LocalFold',
    badge: 'Full 3-Model Loop',
    summary:
      'Generate a backbone with RFD4-Proteina, re-sequence with SolubleMPNN, fold with LocalFold, and evaluate Kabsch superposition and pLDDT.',
    graph: {
      id: 'rfd4-mpnn-refold',
      name: 'RFD4-Proteina → SolubleMPNN → LocalFold',
      nodes: [
        {
          id: 'gen',
          adapterId: 'rfd4-proteina',
          label: 'RFD4-Proteina',
          params: {
            length: 70,
            nsteps: 60,
            recycleSchedule: 'low',
            earlyStop: true,
            seed: 42,
            customSpecYaml: '',
          },
        },
        {
          id: 'mpnn',
          adapterId: 'web-protein-mpnn',
          label: 'SolubleMPNN',
          params: {
            family: 'solublempnn',
            modelName: 'v_48_020',
            numSequences: 2,
            temperature: 0.1,
            seed: 42,
            fixedPositions: '',
          },
        },
        {
          id: 'fold',
          adapterId: 'localfold-af2',
          label: 'AF2 Model 1',
          params: { recycles: 1, capMode: 'follow-upstream', maxSequences: 2, seed: 0 },
        },
        {
          id: 'score',
          adapterId: 'designability-scorer',
          label: 'scRMSD / scTM',
          params: { scRmsdThreshold: 2.0, plddtThreshold: 70 },
        },
      ],
      edges: [
        { fromNode: 'gen', fromPort: 'structure', toNode: 'mpnn', toPort: 'structure' },
        { fromNode: 'mpnn', fromPort: 'sequences', toNode: 'fold', toPort: 'sequences' },
        { fromNode: 'gen', fromPort: 'structure', toNode: 'score', toPort: 'structure' },
        { fromNode: 'fold', fromPort: 'folds', toNode: 'score', toPort: 'folds' },
      ],
    },
  },
  {
    id: 'rfd4-branch-compare',
    name: 'RFD4 Fork: Native vs SolubleMPNN',
    badge: 'Branched Comparison',
    summary:
      'Fork one RFD4-Proteina backbone into two parallel evaluation branches: native co-designed sequence vs. SolubleMPNN re-sequencing, both folded by LocalFold.',
    graph: {
      id: 'rfd4-branch-compare',
      name: 'RFD4 Fork: Native vs SolubleMPNN',
      nodes: [
        {
          id: 'gen',
          adapterId: 'rfd4-proteina',
          label: 'RFD4-Proteina',
          params: { length: 65, nsteps: 60, recycleSchedule: 'low', earlyStop: true, seed: 42, customSpecYaml: '' },
          position: { x: 40, y: 24 },
        },
        {
          id: 'mpnn',
          adapterId: 'web-protein-mpnn',
          label: 'SolubleMPNN',
          params: { family: 'solublempnn', modelName: 'v_48_020', numSequences: 2, temperature: 0.1, seed: 42, fixedPositions: '' },
          position: { x: 340, y: 194 },
        },
        {
          id: 'fold_mpnn',
          adapterId: 'localfold-af2',
          label: 'AF2 Model 1 (MPNN)',
          params: { recycles: 1, capMode: 'follow-upstream', maxSequences: 2, seed: 0 },
          position: { x: 640, y: 194 },
        },
        {
          id: 'score_mpnn',
          adapterId: 'designability-scorer',
          label: 'Score (MPNN)',
          params: { scRmsdThreshold: 2.0, plddtThreshold: 70 },
          position: { x: 940, y: 24 },
        },
        {
          id: 'fold_native',
          adapterId: 'localfold-af2',
          label: 'AF2 Model 1 (Native)',
          params: { recycles: 1, maxSequences: 1, seed: 0 },
          position: { x: 340, y: 400 },
        },
        {
          id: 'score_native',
          adapterId: 'designability-scorer',
          label: 'Score (Native)',
          params: { scRmsdThreshold: 2.0, plddtThreshold: 70 },
          position: { x: 640, y: 400 },
        },
      ],
      edges: [
        { fromNode: 'gen', fromPort: 'sequences', toNode: 'fold_native', toPort: 'sequences' },
        { fromNode: 'gen', fromPort: 'structure', toNode: 'score_native', toPort: 'structure' },
        { fromNode: 'fold_native', fromPort: 'folds', toNode: 'score_native', toPort: 'folds' },
        { fromNode: 'gen', fromPort: 'structure', toNode: 'mpnn', toPort: 'structure' },
        { fromNode: 'mpnn', fromPort: 'sequences', toNode: 'fold_mpnn', toPort: 'sequences' },
        { fromNode: 'gen', fromPort: 'structure', toNode: 'score_mpnn', toPort: 'structure' },
        { fromNode: 'fold_mpnn', fromPort: 'folds', toNode: 'score_mpnn', toPort: 'folds' },
      ],
    },
  },
  {
    id: 'rfd4-conditioned-cath',
    name: 'Conditioned RFD4 (CATH Fold) → LocalFold',
    badge: 'Fold Conditioning',
    summary:
      'Design a CATH 3.40.50 Rossmann α/β fold directly with inline RFD4 conditioning fields, fold with LocalFold, and score scRMSD.',
    graph: {
      id: 'rfd4-conditioned-cath',
      name: 'Conditioned RFD4 → LocalFold',
      nodes: [
        {
          id: 'gen',
          adapterId: 'rfd4-proteina',
          label: 'RFD4-Proteina',
          params: {
            mode: 'conditioned',
            length: 70,
            nsteps: 60,
            recycleSchedule: 'low',
            earlyStop: true,
            seed: 42,
            presetId: 'custom_cath_monomer',
            partialFraction: 0.5,
            contig: 'h1:16-16P,l1:4-4P,s1:8-8P,l2:4-4P,h2:14-14P,s2:8-8P',
            lockChain: '',
            hotspots: '',
            motifSpan: '',
            unindexedMotif: false,
            hbondMode: 'none',
            hbondSelection: '',
            cathCode: '3.40.50',
            customSpecYaml: '',
          },
          position: { x: 40, y: 24 },
        },
        {
          id: 'fold',
          adapterId: 'localfold-af2',
          label: 'AF2 Model 1',
          params: { recycles: 1, maxSequences: 1, seed: 0 },
          position: { x: 340, y: 194 },
        },
        {
          id: 'score',
          adapterId: 'designability-scorer',
          label: 'scRMSD / scTM',
          params: { scRmsdThreshold: 2.0, plddtThreshold: 70 },
          position: { x: 640, y: 24 },
        },
      ],
      edges: [
        { fromNode: 'gen', fromPort: 'sequences', toNode: 'fold', toPort: 'sequences' },
        { fromNode: 'gen', fromPort: 'structure', toNode: 'score', toPort: 'structure' },
        { fromNode: 'fold', fromPort: 'folds', toNode: 'score', toPort: 'folds' },
      ],
    },
  },
  {
    id: 'rfd4-af2-vs-rf3',
    name: 'RFD4 Fork: AlphaFold2 vs RoseTTAFold3',
    badge: 'Cross-Folder Comparison',
    summary:
      'Generate one de novo protein with RFD4-Proteina, then cross-validate its native sequence with both AlphaFold2 (Model 1) and RoseTTAFold3 (RF3) in parallel branches.',
    graph: {
      id: 'rfd4-af2-vs-rf3',
      name: 'RFD4 Fork: AlphaFold2 vs RoseTTAFold3',
      nodes: [
        {
          id: 'gen',
          adapterId: 'rfd4-proteina',
          label: 'RFD4-Proteina',
          params: { length: 65, nsteps: 60, recycleSchedule: 'low', earlyStop: true, seed: 42, customSpecYaml: '' },
          position: { x: 40, y: 120 },
        },
        {
          id: 'fold_af2',
          adapterId: 'localfold-af2',
          label: 'AF2 Model 1',
          params: { model: 'monomer', recycles: 1, diffusionSteps: 25, maxSequences: 1, seed: 0 },
          position: { x: 350, y: 24 },
        },
        {
          id: 'score_af2',
          adapterId: 'designability-scorer',
          label: 'Score (AF2)',
          params: { scRmsdThreshold: 2.0, plddtThreshold: 70 },
          position: { x: 660, y: 24 },
        },
        {
          id: 'fold_rf3',
          adapterId: 'localfold-af2',
          label: 'RoseTTAFold 3',
          params: { model: 'rosettafold3', recycles: 1, diffusionSteps: 25, maxSequences: 1, seed: 0 },
          position: { x: 350, y: 230 },
        },
        {
          id: 'score_rf3',
          adapterId: 'designability-scorer',
          label: 'Score (RF3)',
          params: { scRmsdThreshold: 2.0, plddtThreshold: 70 },
          position: { x: 660, y: 230 },
        },
      ],
      edges: [
        { fromNode: 'gen', fromPort: 'sequences', toNode: 'fold_af2', toPort: 'sequences' },
        { fromNode: 'gen', fromPort: 'structure', toNode: 'score_af2', toPort: 'structure' },
        { fromNode: 'fold_af2', fromPort: 'folds', toNode: 'score_af2', toPort: 'folds' },
        { fromNode: 'gen', fromPort: 'sequences', toNode: 'fold_rf3', toPort: 'sequences' },
        { fromNode: 'gen', fromPort: 'structure', toNode: 'score_rf3', toPort: 'structure' },
        { fromNode: 'fold_rf3', fromPort: 'folds', toNode: 'score_rf3', toPort: 'folds' },
      ],
    },
  },
  {
    id: 'pdb-thermompnn',
    name: 'PDB → ThermoMPNN (ΔΔG Stability Scan)',
    badge: 'Stability Landscape',
    summary:
      'Load the built-in 53-residue 3-helix bundle (or any uploaded/RCSB PDB) and run a full L×20 site-saturation ΔΔG stability scan with ThermoMPNN, painting stabilizing hotspots directly onto 3D B-factors.',
    graph: {
      id: 'pdb-thermompnn',
      name: 'PDB → ThermoMPNN (ΔΔG Stability Scan)',
      nodes: [
        {
          id: 'src',
          adapterId: 'pdb-input',
          label: 'Backbone Input',
          params: { mode: 'demo-bundle', pdbText: '', filename: 'demo_3helix_53aa.pdb' },
        },
        {
          id: 'thermo',
          adapterId: 'thermompnn',
          label: 'ThermoMPNN',
          params: {
            precision: 'fp16',
            chain: '',
            bfactorAggregate: 'best-stabilizing',
          },
        },
      ],
      edges: [
        { fromNode: 'src', fromPort: 'structure', toNode: 'thermo', toPort: 'structure' },
      ],
    },
  },
  {
    id: 'molecule-dock-qm-admet',
    name: 'Small-Molecule Dock → QM Strain → ADMET (1IEP + STI)',
    summary:
      'Fetch Abl kinase (1IEP) and imatinib (CCD STI with canonical SMILES + 3D coords), dock with GNINA 1.3, relax & score conformational strain with AIMNet2 (ωB97M-D3), and profile 41 ADMET endpoints with ADMET-AI.',
    badge: 'Small Molecule · ~46 MB',
    graph: {
      id: 'preset-molecule-dock-qm-admet',
      name: 'Small-Molecule Dock → QM Strain → ADMET (1IEP + STI)',
      nodes: [
        {
          id: 'rec',
          adapterId: 'pdb-input',
          label: 'Abl Kinase (1IEP · Chain A)',
          position: { x: 40, y: 80 },
          params: { mode: 'pdb-id', pdbId: '1IEP', cropSegments: 'A, A:STI' },
        },
        {
          id: 'mol',
          adapterId: 'molecule-input',
          label: 'Imatinib (STI)',
          position: { x: 40, y: 310 },
          params: { mode: 'ccd', ccdCode: 'STI' },
        },
        {
          id: 'dock',
          adapterId: 'gnina',
          label: 'GNINA 1.3 Dock',
          position: { x: 360, y: 180 },
          params: { taskMode: 'dock', exhaustiveness: 4, numModes: 3 },
        },
        {
          id: 'qm',
          adapterId: 'aimnet2',
          label: 'AIMNet2 Relax',
          position: { x: 690, y: 180 },
          params: { taskMode: 'relax', ensembleMode: 'ensemble', maxForceTol: 0.01, maxSteps: 400 },
        },
        {
          id: 'admet',
          adapterId: 'admet-ai',
          label: 'ADMET-AI',
          position: { x: 1020, y: 180 },
          params: { precision: 'fp16', categoryFilter: 'all' },
        },
      ],
      edges: [
        { fromNode: 'rec', fromPort: 'structure', toNode: 'dock', toPort: 'structure' },
        { fromNode: 'mol', fromPort: 'ligands', toNode: 'dock', toPort: 'ligands' },
        { fromNode: 'dock', fromPort: 'ligands', toNode: 'qm', toPort: 'ligands' },
        { fromNode: 'qm', fromPort: 'ligands', toNode: 'admet', toPort: 'ligands' },
      ],
    },
  },
];

/** Sample multi-round BindClaw-style campaign for demonstrating the Campaign Inspector tab. */
export const SAMPLE_CAMPAIGN: CampaignState = {
  schema: 'denovo.campaign/v1',
  campaignId: 'demo-bindclaw-campaign-01',
  title: 'Example Multi-Round Campaign (BindClaw-style)',
  goal: 'Design a compact 60–80 aa de novo α-helical scaffold with scRMSD < 1.5 Å and pLDDT > 85 via iterative generator + MPNN tuning.',
  assay: {
    scRmsdThreshold: 2.0,
    plddtThreshold: 70,
    targetName: 'De novo monomer (single-sequence folding)',
  },
  rounds: [
    {
      round: 1,
      timestamp: '2026-11-20T12:00:00Z',
      label: 'Round 1 — Unconditional baseline (T=0.2)',
      generator: 'RFD4-Proteina (40 steps)',
      folder: 'LocalFold · AlphaFold2 (single-sequence, 1 recycle)',
      nDesigned: 4,
      nPassed: 1,
      hitRate: 0.25,
      bestScRmsd: 1.92,
      bestPlddt: 78.4,
      conditioningSummary: 'Unconditional L=70, SolubleMPNN T=0.2',
      agentNotes:
        'Loops between helices 2–3 showed elevated flexibility (pLDDT ~62). Increasing diffusion steps to 60 and lowering SolubleMPNN temperature to 0.1 for tighter core packing.',
    },
    {
      round: 2,
      timestamp: '2026-11-20T12:14:00Z',
      label: 'Round 2 — SolubleMPNN T=0.1 core tightening',
      generator: 'RFD4-Proteina (60 steps)',
      folder: 'LocalFold · AlphaFold2 (single-sequence, 2 recycles)',
      nDesigned: 4,
      nPassed: 3,
      hitRate: 0.75,
      bestScRmsd: 1.18,
      bestPlddt: 86.7,
      conditioningSummary: 'Unconditional L=70, SolubleMPNN T=0.1',
      agentNotes:
        'Hit rate jumped from 25% → 75%. Testing RFD4-Proteina native co-design in Round 3 to compare native co-designed sequences against SolubleMPNN re-sequencing.',
    },
    {
      round: 3,
      timestamp: '2026-11-20T12:28:00Z',
      label: 'Round 3 — RFD4-Proteina all-atom co-design',
      generator: 'RFD4-Proteina (60 steps)',
      folder: 'LocalFold · AlphaFold2 (single-sequence, 2 recycles)',
      nDesigned: 4,
      nPassed: 4,
      hitRate: 1.0,
      bestScRmsd: 0.84,
      bestPlddt: 91.2,
      conditioningSummary: '70-residue monomer (native co-designed sequence)',
      agentNotes:
        'All 4 candidates passed scRMSD < 1.5 Å and pLDDT > 88. Campaign goal met.',
    },
  ],
};
