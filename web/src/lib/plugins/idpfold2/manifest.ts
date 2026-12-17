// Layer 3 Plugin manifest — idpfold2 (IDPFold2 Nature 2026: ESM-2 650M + 10-layer MoE flow matching)
// STRICT IMPORT RULE: Relative imports only so tools/build-cf-worker.mjs bundles registry.ts cleanly.

import type { AdapterManifest } from '../../engine/types';
import { IDPFOLD2_SAMPLE_ABETA40, normalizeIdpFold2Sequence } from './helpers';

export const IDPFOLD2_ESM2_HF_COMMIT = '3277505029799b5c6911ade7f350b5b57355111a';
export const IDPFOLD2_ESM2_WEIGHTS_BASE_URL = `https://huggingface.co/ramithuh/esm2-650m-webgpu/resolve/${IDPFOLD2_ESM2_HF_COMMIT}/int8`;

export const IDPFOLD2_TRUNK_HF_COMMIT = 'e4ebdb238223ed9f477b863869581153fa6e1caa';
export const IDPFOLD2_TRUNK_WEIGHTS_BASE_URL = `https://huggingface.co/ramithuh/idpfold2-webgpu/resolve/${IDPFOLD2_TRUNK_HF_COMMIT}/int8`;

export const IDPFOLD2_WEIGHTS_MB = {
  esm2: 622.5,
  trunk: 317.9,
  total: 940.4,
} as const;

export const IDPFOLD2_MANIFEST: AdapterManifest = {
  id: 'idpfold2',
  displayName: 'IDPFold2 (Ensemble)',
  shortName: 'IDPFold2',
  stage: 'fold',
  runtime: 'wgsl-custom',
  estimatedVramMB: 650,
  approxWeightsMB: Math.round(IDPFOLD2_WEIGHTS_MB.total),
  licenseNote:
    'MIT (code: Junjie-Zhu/IDPFold2, Meta ESM-2 650M, ramithuh/denovo-webgpu-models) · CC BY 4.0 (weights: Zenodo 10.5281/zenodo.18239595)',
  description:
    'Generates Cα conformational ensembles of intrinsically disordered proteins (IDPs), multidomain proteins, and protein complexes from sequence (ESM-2 650M + 10-layer MoE pair-biased flow matching, Nature 2026). Runs monomer or multimer (chainA:chainB) sequences natively in WebGPU; chain into CG2All for all-atom reconstruction.',
  inputs: {
    sequences: { type: 'SequenceSet', required: false },
  },
  outputs: {
    structure: { type: 'StructureArtifact' },
    table: { type: 'PropertyTable' },
  },
  paramSchema: [
    {
      key: 'sequence',
      label: 'Sequence (fallback when unwired)',
      kind: 'textarea',
      tier: 'primary',
      role: 'inputFallback',
      boundByPort: 'sequences',
      defaultValue: '',
      samplePreset: {
        label: 'Aβ40 (40 aa)',
        value: IDPFOLD2_SAMPLE_ABETA40,
      },
      placeholder:
        'Paste canonical 20-AA sequence (use : between chains for multimers, e.g. SEQA:SEQB) or connect Sequence Input...',
      description:
        'Used when no upstream SequenceSet is wired. Canonical 20 amino acids only (no X/B/U/Z/O); separate multimer chains with ":" or "/".',
    },
    {
      key: 'numSamples',
      label: 'Ensemble Conformers',
      kind: 'number',
      tier: 'primary',
      role: 'hyperparam',
      defaultValue: 3,
      min: 1,
      max: 32,
      step: 1,
      description:
        'Independent conformational ensemble samples per input sequence. ESM-2 650M runs once and is reused across all conformers.',
    },
    {
      key: 'steps',
      label: 'Flow Steps',
      kind: 'number',
      tier: 'primary',
      role: 'hyperparam',
      defaultValue: 200,
      min: 20,
      max: 400,
      step: 10,
      description:
        'R³ Euler flow-matching integration steps on a log schedule (p=2). Upstream Nature 2026 default is 200 steps.',
    },
    {
      key: 'samplingMode',
      label: 'Sampling Mode',
      kind: 'select',
      tier: 'advanced',
      role: 'hyperparam',
      defaultValue: 'vf',
      options: [
        { value: 'vf', label: 'Vector field ODE (vf · upstream default)' },
        { value: 'sc', label: 'Score-based SDE (sc · stochastic)' },
      ],
      description:
        'Deterministic Euler ODE along the learned vector field (vf, upstream default) or stochastic SDE score sampling (sc).',
    },
    {
      key: 'noiseScale',
      label: 'SDE Noise Scale',
      kind: 'number',
      tier: 'advanced',
      role: 'hyperparam',
      defaultValue: 0.4,
      min: 0,
      max: 2,
      step: 0.05,
      description: 'Stochastic noise multiplier (scScaleNoise) when Sampling Mode is SDE (sc).',
    },
    {
      key: 'seed',
      label: 'Random Seed',
      kind: 'number',
      tier: 'advanced',
      role: 'hyperparam',
      defaultValue: 42,
      min: 0,
      max: 2_147_483_647,
      step: 1,
      description: 'Base RNG seed; conformer k uses seed + k for reproducible ensemble sampling.',
    },
  ],
  crossValidate(params, ctx) {
    const errors: string[] = [];
    const hasWiredSequences = ctx?.connectedInputs?.has('sequences') === true;
    const rawSeq = String(params.sequence ?? '').trim();

    if (ctx?.connectedInputs !== undefined && !hasWiredSequences && !rawSeq) {
      errors.push(
        'Provide an amino-acid sequence (or click Load sample), or wire an upstream SequenceSet into the `sequences` port.',
      );
    }

    if (!hasWiredSequences && rawSeq) {
      const parsed = normalizeIdpFold2Sequence(rawSeq);
      if (parsed.totalLength === 0) {
        errors.push('Sequence contains no amino-acid residues.');
      } else if (parsed.invalidChars.length > 0) {
        errors.push(
          `IDPFold2 supports canonical 20 amino acids only (unsupported letters: ${parsed.invalidChars.join(', ')}).`,
        );
      } else if (parsed.totalLength < 4) {
        errors.push(`Sequence is too short (${parsed.totalLength} aa; minimum 4 aa).`);
      } else if (parsed.totalLength > 1024) {
        errors.push(`Sequence exceeds 1024 aa browser WebGPU safety limit (${parsed.totalLength} aa).`);
      }
    }

    const numSamples = Number(params.numSamples ?? 3);
    if (!Number.isFinite(numSamples) || numSamples < 1 || numSamples > 32) {
      errors.push('Ensemble Conformers must be between 1 and 32.');
    }

    const steps = Number(params.steps ?? 200);
    if (!Number.isFinite(steps) || steps < 20 || steps > 400) {
      errors.push('Flow Steps must be between 20 and 400.');
    }

    return errors;
  },
};
