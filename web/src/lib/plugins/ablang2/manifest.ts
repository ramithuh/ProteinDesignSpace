// Layer 3 Plugin manifest — ablang2 (AbLang2 / TCRLang Paired Antibody & TCR LM)

import type { AdapterManifest } from '$lib/engine/types';

export const ABLANG2_WEIGHTS_BASE_URL =
  'https://huggingface.co/ramithuh/ablang2-webgpu/resolve/main';

export const ABLANG2_WEIGHTS_MB = { int8: 45.5, fp16: 89.9 } as const;

export const ABLANG2_MANIFEST: AdapterManifest = {
  id: 'ablang2',
  displayName: 'AbLang2 / TCRLang (Antibody & TCR LM)',
  shortName: 'AbLang2',
  stage: 'score',
  runtime: 'wgsl-custom',
  estimatedVramMB: 340,
  approxWeightsMB: ABLANG2_WEIGHTS_MB.int8,
  precisionWeightsMB: { ...ABLANG2_WEIGHTS_MB },
  licenseNote: 'BSD-3-Clause (oxpig/AbLang2 · WebGPU port ramithuh/ablang2-webgpu)',
  description:
    'Paired antibody (AbLang2, VH|VL) and T-cell receptor (TCRLang, α|β) masked language model (44.8M params, 12 RoPE/SwiGLU blocks) in WebGPU. Computes CDR mutational LLR landscapes, masked residue restoration, per-residue naturalness/confidence, pseudo-log-likelihood (PLL), and 480-dim sequence/residue embeddings.',
  inputs: {
    sequences: { type: 'SequenceSet', required: false },
    structure: { type: 'StructureArtifact', required: false },
  },
  outputs: {
    mutations: { type: 'MutationMatrix', required: false },
    track: { type: 'ResidueTrack', required: false },
    embedding: { type: 'SequenceEmbedding', required: false },
    sequences: { type: 'SequenceSet' },
    structure: { type: 'StructureArtifact', required: false },
  },
  modeParamKey: 'mode',
  modes: [
    {
      id: 'cdr_llr',
      label: 'CDR Mutational LLR',
      description: 'Log-likelihood ratios across all 20 canonical AAs for CDRs or full paired chains.',
    },
    {
      id: 'restore',
      label: 'Restore Masked Residues',
      description: 'Predict canonical residues at "*" masked positions (or specified maskPositions).',
    },
    {
      id: 'confidence',
      label: 'Confidence / Naturalness',
      description: 'Single-pass per-residue log-probabilities and perplexity across paired chains.',
    },
    {
      id: 'pll',
      label: 'Pseudo-Log-Likelihood (PLL)',
      description: 'Exact masked-marginal pseudo-log-likelihood and pseudo-perplexity.',
    },
    {
      id: 'seqcoding',
      label: 'Sequence Embedding (480-d)',
      description: 'Mean-pooled 480-dim paired antibody / TCR embedding.',
    },
    {
      id: 'rescoding',
      label: 'Residue Embeddings (L×480)',
      description: 'Per-residue hidden states [L×480] plus mean-pooled embedding.',
    },
  ],
  paramSchema: [
    {
      key: 'variant',
      label: 'Model Variant',
      kind: 'select',
      tier: 'primary',
      defaultValue: 'ablang2-paired',
      options: [
        { value: 'ablang2-paired', label: 'AbLang2 Paired (Antibody VH|VL)' },
        { value: 'tcrlang-paired', label: 'TCRLang Paired (TCR α|β)' },
      ],
      description: 'Select paired antibody (AbLang2) or paired T-cell receptor (TCRLang) weights.',
    },
    {
      key: 'mode',
      label: 'Task Mode',
      kind: 'select',
      tier: 'primary',
      defaultValue: 'cdr_llr',
      options: [
        { value: 'cdr_llr', label: 'CDR Mutational LLR (20-AA matrix)' },
        { value: 'restore', label: 'Restore Masked Residues (*)' },
        { value: 'confidence', label: 'Confidence / Naturalness (1 pass)' },
        { value: 'pll', label: 'Pseudo-Log-Likelihood (masked-marginal)' },
        { value: 'seqcoding', label: 'Sequence Embedding (480-d)' },
        { value: 'rescoding', label: 'Per-Residue Embeddings (L×480)' },
      ],
      description: 'Inference mode from the AbLang2 / TCRLang Mode Matrix.',
    },
    {
      key: 'precision',
      label: 'Weight Precision',
      kind: 'select',
      tier: 'primary',
      defaultValue: 'int8',
      options: [
        { value: 'int8', label: 'INT8 (default · ~45.5 MB)' },
        { value: 'fp16', label: 'FP16 (high precision · ~89.9 MB)' },
      ],
      description:
        'Hosted weight storage precision (INT8 or FP16). Activations and LayerNorm stay FP32.',
    },
    {
      key: 'heavyCdr',
      label: 'Heavy / α CDR Substring',
      kind: 'text',
      tier: 'primary',
      defaultValue: '',
      placeholder: 'Optional heavy CDR motif (blank = all residues)',
      modes: ['cdr_llr'],
      description: 'Optional substring inside the heavy/α chain to restrict LLR scanning.',
    },
    {
      key: 'lightCdr',
      label: 'Light / β CDR Substring',
      kind: 'text',
      tier: 'primary',
      defaultValue: '',
      placeholder: 'Optional light CDR motif (blank = all residues)',
      modes: ['cdr_llr'],
      description: 'Optional substring inside the light/β chain to restrict LLR scanning.',
    },
    {
      key: 'masked',
      label: 'Masked Marginal LLR',
      kind: 'boolean',
      tier: 'advanced',
      defaultValue: true,
      modes: ['cdr_llr'],
      description:
        'When enabled, masks each scanned position individually (higher accuracy, P forwards); disable for single-pass wildtype marginal LLR.',
    },
    {
      key: 'maskPositions',
      label: 'Mask Positions (1-based)',
      kind: 'text',
      tier: 'primary',
      defaultValue: '',
      placeholder: 'e.g. 5, 10-12 (blank = keep existing "*" masks)',
      modes: ['restore'],
      description:
        'Optional 1-based positions or ranges over the paired sequence to replace with "*" before restoration.',
    },
  ],
  crossValidate: (_p, ctx) => {
    if (ctx?.connectedInputs !== undefined) {
      if (!ctx.connectedInputs.has('sequences') && !ctx.connectedInputs.has('structure')) {
        return ['AbLang2 requires at least one connected "sequences" or "structure" input.'];
      }
    }
    return [];
  },
};
