// Layer 3 Plugin manifest — stab-ddg (StaB-ddG ProteinMPNN Binding & Folding ΔΔG)

import type { AdapterManifest } from '$lib/engine/types';
import { parseStabDdgMutationsInput } from './helpers';

export const STAB_DDG_WEIGHTS_BASE_URL =
  'https://huggingface.co/ramithuh/stab-ddg-webgpu/resolve/main';

export const STAB_DDG_WEIGHTS_MB = { int8: 1.8, fp16: 3.4, fp32: 6.7 } as const;

export const STAB_DDG_MANIFEST: AdapterManifest = {
  id: 'stab-ddg',
  displayName: 'StaB-ddG (Binding & Folding ΔΔG)',
  shortName: 'StaB-ddG',
  stage: 'score',
  runtime: 'wgsl-custom',
  estimatedVramMB: 180,
  approxWeightsMB: STAB_DDG_WEIGHTS_MB.fp16,
  precisionWeightsMB: { ...STAB_DDG_WEIGHTS_MB },
  licenseNote: 'MIT (StaB-ddG · WebGPU port ramithuh/stab-ddg-webgpu)',
  description:
    'Predicts protein–protein binding affinity ΔΔG (complex minus separated binders) and monomer folding stability ΔΔG for single or multi-point mutants using an antithetic Monte Carlo ProteinMPNN estimator in WebGPU. Negative ΔΔG (kcal/mol) indicates stabilization.',
  inputs: {
    structure: { type: 'StructureArtifact' },
    sequences: { type: 'SequenceSet', required: false },
  },
  outputs: {
    mutations: { type: 'MutationMatrix' },
    table: { type: 'PropertyTable' },
    structure: { type: 'StructureArtifact' },
  },
  modeParamKey: 'variant',
  modes: [
    {
      id: 'binding',
      label: 'Binding ΔΔG (Complex)',
      description:
        'Protein–protein interface binding ΔΔG (stabddg checkpoint): complex minus binder 1 and binder 2.',
    },
    {
      id: 'stability',
      label: 'Folding ΔΔG (Monomer)',
      description:
        'Monomer thermostability ΔΔG (stability_finetuned checkpoint) over a single chain or whole domain.',
    },
  ],
  paramSchema: [
    {
      key: 'variant',
      label: 'Model Variant',
      kind: 'select',
      tier: 'primary',
      defaultValue: 'binding',
      options: [
        { value: 'binding', label: 'Binding ΔΔG (stabddg · complex)' },
        { value: 'stability', label: 'Folding ΔΔG (stability_finetuned · monomer)' },
      ],
      description:
        'Select binding affinity ΔΔG across a two-binder interface or monomer folding stability ΔΔG.',
    },
    {
      key: 'chains',
      label: 'Binder Chains',
      kind: 'text',
      tier: 'primary',
      defaultValue: '',
      placeholder: 'e.g. A_B or AB_C (auto for 2-chain)',
      modes: ['binding'],
      description:
        'Two-binder partition separated by "_" (e.g. "A_B" or "HL_A"). Leave blank to auto-infer for 2-chain complexes.',
    },
    {
      key: 'chain',
      label: 'Target Chain(s)',
      kind: 'text',
      tier: 'primary',
      defaultValue: '',
      placeholder: 'e.g. A (blank = all chains)',
      modes: ['stability'],
      description:
        'Optional chain ID(s) to extract for folding stability ΔΔG. Leave blank to score the full structure.',
    },
    {
      key: 'mutations',
      label: 'Mutations',
      kind: 'textarea',
      tier: 'primary',
      role: 'inputFallback',
      boundByPort: 'sequences',
      defaultValue: '',
      placeholder: 'e.g. KB11M;NB10A;KB11M,NB10A (1-based chain index)',
      description:
        'Mutants in <WT><Chain><1-based-Pos><Mut> format (e.g. "KB11M"). Separate mutants by ";" or newline; join multi-mutants with ",". Connected SequenceSet overrides inline mutations.',
    },
    {
      key: 'precision',
      label: 'Weight Precision',
      kind: 'select',
      tier: 'primary',
      defaultValue: 'fp16',
      options: [
        { value: 'fp16', label: 'FP16 (default · ~3.4 MB)' },
        { value: 'int8', label: 'INT8 (compact · ~1.8 MB)' },
        { value: 'fp32', label: 'FP32 (reference · ~6.7 MB)' },
      ],
      description: 'Weight storage precision. Activations and Monte Carlo accumulation stay FP32.',
    },
    {
      key: 'mcSamples',
      label: 'MC Samples',
      kind: 'integer',
      tier: 'advanced',
      defaultValue: 20,
      min: 1,
      max: 100,
      step: 1,
      upstreamDefaultHint: 'Upstream default: 20',
      description: 'Number of antithetic Monte Carlo decoding-order draws averaged per mutant.',
    },
    {
      key: 'noiseLevel',
      label: 'Backbone Noise (Å)',
      kind: 'number',
      tier: 'advanced',
      defaultValue: 0.1,
      min: 0,
      max: 0.5,
      step: 0.05,
      upstreamDefaultHint: 'Upstream default: 0.1 Å',
      description: 'Gaussian backbone coordinate noise (Å) injected per Monte Carlo sample.',
    },
    {
      key: 'seed',
      label: 'Seed',
      kind: 'integer',
      tier: 'advanced',
      defaultValue: 1,
      min: 0,
      max: 2_147_483_647,
      step: 1,
      description: 'Deterministic PRNG seed for Monte Carlo decoding order and backbone noise.',
    },
  ],
  crossValidate: (p, ctx) => {
    const errs: string[] = [];
    const mutStr = String(p.mutations ?? '').trim();
    if (mutStr) {
      try {
        parseStabDdgMutationsInput(mutStr);
      } catch (e) {
        errs.push(e instanceof Error ? e.message : String(e));
      }
    } else if (ctx?.connectedInputs !== undefined && !ctx.connectedInputs.has('sequences')) {
      errs.push(
        'StaB-ddG requires either a "mutations" list (e.g. "KA11M") or a connected "sequences" input to diff against wild type.',
      );
    }
    return errs;
  },
};
