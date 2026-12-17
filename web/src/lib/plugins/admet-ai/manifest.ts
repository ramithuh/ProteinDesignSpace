// Layer 3 Plugin manifest — admet-ai (ADMET-AI Chemprop v2 D-MPNN 41-endpoint predictor)

import type { AdapterManifest } from '$lib/engine/types';

export const ADMET_AI_WEIGHTS_BASE_URL =
  'https://huggingface.co/ramithuh/admet-ai-webgpu/resolve/main/admet-ai';

export const ADMET_AI_WEIGHTS_MB = { int8: 3.3, fp16: 6.5, fp32: 13.0 } as const;

export const ADMET_AI_DEFAULT_SMILES =
  'Aspirin\tCC(=O)Oc1ccccc1C(=O)O\nCaffeine\tCN1C=NC2=C1C(=O)N(C)C(=O)N2C';

export const ADMET_AI_MANIFEST: AdapterManifest = {
  id: 'admet-ai',
  displayName: 'ADMET-AI (41 Endpoints)',
  shortName: 'ADMET-AI',
  stage: 'score',
  runtime: 'wgsl-custom',
  estimatedVramMB: 96,
  approxWeightsMB: ADMET_AI_WEIGHTS_MB.fp16,
  precisionWeightsMB: { ...ADMET_AI_WEIGHTS_MB },
  licenseNote: 'MIT (swansonk14/admet_ai · WebGPU port ramithuh/admet-ai-webgpu)',
  description:
    'Predicts 41 ADMET small-molecule endpoints (31 classification probabilities + 10 physicochemical/PK regression properties) directly from SMILES using a 10-model Chemprop v2 D-MPNN ensemble in WebGPU.',
  inputs: {
    ligands: { type: 'SmallMoleculeArtifact', required: false },
  },
  outputs: {
    table: { type: 'PropertyTable' },
  },
  paramSchema: [
    {
      key: 'smiles',
      label: 'SMILES list',
      kind: 'textarea',
      tier: 'primary',
      role: 'inputFallback',
      boundByPort: 'ligands',
      defaultValue: '',
      samplePreset: {
        label: 'Load sample (Aspirin & Caffeine)',
        value: ADMET_AI_DEFAULT_SMILES,
      },
      placeholder: 'One SMILES per line (SMILES, name\\tSMILES, or SMILES name), or click Load sample',
      description:
        'Small-molecule SMILES strings to profile, one per line. Supports bare SMILES, tab-separated "name\\tSMILES", or space-separated "SMILES name". Lines starting with # are ignored.',
    },
    {
      key: 'precision',
      label: 'Weight Precision',
      kind: 'select',
      tier: 'primary',
      defaultValue: 'fp16',
      options: [
        { value: 'fp16', label: 'FP16 (default · ~6.5 MB)' },
        { value: 'int8', label: 'INT8 (compact · ~3.3 MB)' },
        { value: 'fp32', label: 'FP32 (reference · ~13.0 MB)' },
      ],
      description:
        'Weight storage precision for the 5+5 Chemprop v2 ensemble. Activations and accumulation remain FP32.',
    },
    {
      key: 'categoryFilter',
      label: 'Endpoint Category',
      kind: 'select',
      tier: 'advanced',
      defaultValue: 'all',
      options: [
        { value: 'all', label: 'All 41 ADMET endpoints' },
        { value: 'Absorption', label: 'Absorption' },
        { value: 'Distribution', label: 'Distribution' },
        { value: 'Metabolism', label: 'Metabolism' },
        { value: 'Excretion', label: 'Excretion' },
        { value: 'Toxicity', label: 'Toxicity' },
        { value: 'Physicochemical', label: 'Physicochemical' },
      ],
      description:
        'Optionally filter emitted table columns to a single ADMET category (the full ensemble always runs).',
    },
  ],
  crossValidate: (p, ctx) => {
    const hasUpstream = Boolean(ctx?.connectedInputs?.has('ligands'));
    const raw = String(p.smiles ?? '');
    const nonEmpty = raw
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0 && !l.startsWith('#'));
    if (ctx?.connectedInputs !== undefined && !hasUpstream && nonEmpty.length === 0) {
      return ['ADMET-AI requires at least one SMILES string — paste SMILES or click "Load sample".'];
    }
    return [];
  },
};
