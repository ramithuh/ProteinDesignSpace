// Pure, worker- and test-safe helpers for the palm Layer 3 plugin.

export type PalmVariant = 'palm' | 'palm_nnk' | 'palm_nnk_oh';
export type PalmPrecision = 'fp16' | 'int8';

export const PALM_AMYLOID_THRESHOLD = 0.35;

export function normalizePalmVariant(raw: unknown): PalmVariant {
  const v = String(raw ?? 'palm').trim().toLowerCase();
  if (v === 'palm_nnk' || v === 'palm-nnk') return 'palm_nnk';
  if (v === 'palm_nnk_oh' || v === 'palm-nnk-oh' || v === 'palm-oh') return 'palm_nnk_oh';
  return 'palm';
}

export function normalizePalmPrecision(raw: unknown): PalmPrecision {
  const v = String(raw ?? 'fp16').trim().toLowerCase();
  if (v === 'fp16' || v === 'int8') return v;
  throw new Error(`Unsupported PALM precision "${String(raw)}" (hosted precisions: fp16, int8).`);
}

export function cleanPalmSequence(raw: string, label: string, variant: PalmVariant): string {
  const seq = raw.replace(/[\s:/,-]+/g, '').toUpperCase();
  if (!seq.length) {
    throw new Error(`PALM received an empty sequence for "${label}".`);
  }
  if (variant === 'palm_nnk_oh' && !/^[ACDEFGHIKLMNPQRSTVWY]+$/.test(seq)) {
    throw new Error(
      `PALM_NNK_OH requires canonical 20-AA sequences in "${label}" (non-canonical letters found).`,
    );
  }
  return seq;
}

export function formatPalmSummary(params: Record<string, unknown>): string {
  const variant = normalizePalmVariant(params.variant);
  const prec = String(params.precision ?? 'fp16').toUpperCase();
  const reduction = String(params.reductionMode ?? 'weighted_mean_three');
  const vLabel =
    variant === 'palm_nnk' ? 'PALM_NNK' : variant === 'palm_nnk_oh' ? 'PALM_NNK_OH' : 'PALM';
  const redTag = reduction !== 'weighted_mean_three' ? ` · ${reduction}` : '';
  return `${vLabel}${redTag} · ${prec}`;
}
