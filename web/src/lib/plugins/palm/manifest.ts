// Layer 3 Plugin manifest — palm (PALM Peptide Amyloidogenicity Predictor)

import type { AdapterManifest } from '$lib/engine/types';

export const PALM_WEIGHTS_BASE_URL =
  'https://huggingface.co/ramithuh/palm-webgpu/resolve/main';

export const PALM_WEIGHTS_MB = { int8: 12.8, fp16: 25.3 } as const;
export const PALM_OH_WEIGHTS_MB = { int8: 0.04, fp16: 0.06 } as const;

export const PALM_MANIFEST: AdapterManifest = {
  id: 'palm',
  displayName: 'PALM (Amyloidogenicity)',
  shortName: 'PALM',
  stage: 'score',
  runtime: 'wgsl-custom',
  estimatedVramMB: 220,
  approxWeightsMB: PALM_WEIGHTS_MB.fp16,
  precisionWeightsMB: { ...PALM_WEIGHTS_MB },
  licenseNote:
    'MIT (novonordisk-research/PALM · facebook/esm2_t6_8M_UR50D · WebGPU port ramithuh/palm-webgpu)',
  description:
    'Predicts sequence-level and per-residue peptide/protein amyloidogenicity probabilities (0–1, cutoff ~0.35) using a 5-fold LightAttention ensemble over ESM-2 8M (PALM / PALM_NNK) or OneHot (PALM_NNK_OH) embeddings in WebGPU.',
  inputs: {
    sequences: { type: 'SequenceSet', required: false },
    structure: { type: 'StructureArtifact', required: false },
  },
  outputs: {
    track: { type: 'ResidueTrack' },
    sequences: { type: 'SequenceSet' },
    structure: { type: 'StructureArtifact', required: false },
  },
  modeParamKey: 'variant',
  modes: [
    {
      id: 'palm',
      label: 'PALM (WaltzDB · ESM-2 8M)',
      description: '5-fold LightAttention over ESM-2 8M trained on WaltzDB amyloid fibrillation.',
    },
    {
      id: 'palm_nnk',
      label: 'PALM_NNK (CANYA · ESM-2 8M)',
      description: '5-fold LightAttention over ESM-2 8M trained on CANYA NNK amyloid nucleation.',
    },
    {
      id: 'palm_nnk_oh',
      label: 'PALM_NNK_OH (OneHot · Fast)',
      description: 'Ultra-lightweight (~60 KB) 5-fold LightAttention over 20-AA one-hot encoding.',
    },
  ],
  paramSchema: [
    {
      key: 'variant',
      label: 'Model Variant',
      kind: 'select',
      tier: 'primary',
      defaultValue: 'palm',
      options: [
        { value: 'palm', label: 'PALM (WaltzDB · ESM-2 8M · ~25 MB)' },
        { value: 'palm_nnk', label: 'PALM_NNK (CANYA · ESM-2 8M · ~25 MB)' },
        { value: 'palm_nnk_oh', label: 'PALM_NNK_OH (OneHot · ~0.06 MB)' },
      ],
      description:
        'Select WaltzDB fibrillation (PALM), CANYA NNK nucleation (PALM_NNK), or lightweight OneHot (PALM_NNK_OH).',
    },
    {
      key: 'precision',
      label: 'Weight Precision',
      kind: 'select',
      tier: 'primary',
      defaultValue: 'fp16',
      options: [
        { value: 'fp16', label: 'FP16 (default · ~25.3 MB)' },
        { value: 'int8', label: 'INT8 (compact · ~12.8 MB)' },
      ],
      description:
        'Hosted weight storage precision (FP16 or INT8). Activations and fold ensembling stay FP32.',
    },
    {
      key: 'reductionMode',
      label: 'Sequence Reduction',
      kind: 'select',
      tier: 'advanced',
      defaultValue: 'weighted_mean_three',
      options: [
        { value: 'weighted_mean_three', label: 'Weighted mean (top-3 · upstream default)' },
        { value: 'weighted_mean_two', label: 'Weighted mean (top-2)' },
        { value: 'weighted_mean', label: 'Weighted mean' },
        { value: 'max', label: 'Max residue score' },
        { value: 'mean', label: 'Mean residue score' },
        { value: 'sum', label: 'Sum' },
      ],
      upstreamDefaultHint: 'Upstream default: weighted_mean_three',
      description: 'Pooling rule mapping per-residue logits to a sequence-level amyloid score.',
    },
    {
      key: 'maxSequences',
      label: 'Max Sequences',
      kind: 'integer',
      tier: 'primary',
      defaultValue: 8,
      min: 1,
      max: 64,
      step: 1,
      description: 'Maximum candidate sequences scored from a connected SequenceSet.',
    },
  ],
  crossValidate: (_p, ctx) => {
    if (ctx?.connectedInputs !== undefined) {
      if (!ctx.connectedInputs.has('sequences') && !ctx.connectedInputs.has('structure')) {
        return ['PALM requires at least one connected "sequences" or "structure" input.'];
      }
    }
    return [];
  },
};
