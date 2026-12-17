// Pure helpers for IDPFold2 (Nature 2026 — ESM-2 650M + MoE flow-matching conformational ensembles).
// STRICT IMPORT RULE: Zero $lib/ runtime imports so manifest.ts stays CF-worker-bundleable.

export const IDPFOLD2_SAMPLE_ABETA40 = 'DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVV';

export const IDPFOLD2_SAMPLE_HOMODIMER =
  'DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVV:DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVV';

const CANONICAL_AA_SET = new Set('ACDEFGHIKLMNPQRSTVWY'.split(''));

export interface NormalizedIdpSequence {
  /** Canonical colon-delimited chain string (`SEQA` or `SEQA:SEQB:...`). */
  normalized: string;
  chains: string[];
  totalLength: number;
  isMultimer: boolean;
  invalidChars: string[];
}

/**
 * Normalize a raw sequence or FASTA block into IDPFold2's canonical `SEQA` / `SEQA:SEQB` form.
 * Supports `:`, `/`, and `|` as chain separators, and strips FASTA header lines (`>...`).
 */
export function normalizeIdpFold2Sequence(raw: string): NormalizedIdpSequence {
  const text = String(raw ?? '').trim();
  if (!text) {
    return { normalized: '', chains: [], totalLength: 0, isMultimer: false, invalidChars: [] };
  }

  // Strip FASTA headers; if multiple FASTA records appear without explicit `:`, treat each record as a chain.
  const lines = text.split(/\r?\n/);
  const blocks: string[] = [];
  let current = '';
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    if (trimmed.startsWith('>')) {
      if (current) {
        blocks.push(current);
        current = '';
      }
      continue;
    }
    current += trimmed;
  }
  if (current) blocks.push(current);

  const rawJoined = blocks.join(':');
  const rawChains = rawJoined
    .split(/[:/|]+/)
    .map((c) => c.replace(/\s+/g, '').toUpperCase())
    .filter((c) => c.length > 0);

  const invalidSet = new Set<string>();
  for (const chain of rawChains) {
    for (let i = 0; i < chain.length; i++) {
      const ch = chain[i];
      if (!CANONICAL_AA_SET.has(ch)) invalidSet.add(ch);
    }
  }

  const totalLength = rawChains.reduce((sum, c) => sum + c.length, 0);
  return {
    normalized: rawChains.join(':'),
    chains: rawChains,
    totalLength,
    isMultimer: rawChains.length > 1,
    invalidChars: [...invalidSet].sort(),
  };
}

export interface ConformerMetrics {
  rgA: number;
  reeA: number;
  caCaMeanA: number | null;
  caCaMinA: number | null;
  caCaMaxA: number | null;
}

/**
 * Compute per-conformer biophysical Cα metrics from flat `[L * 3]` Angstrom coordinates:
 * - Radius of gyration `rgA` (Å) across all residues
 * - End-to-end distance `reeA` (Å) of the first chain (or full monomer)
 * - Intra-chain consecutive Cα–Cα bond length mean/min/max (Å)
 */
export function computeConformerMetrics(
  coordsAngstrom: Float32Array,
  chainLengths: readonly number[],
): ConformerMetrics {
  const n = Math.floor(coordsAngstrom.length / 3);
  if (n === 0) {
    return { rgA: 0, reeA: 0, caCaMeanA: null, caCaMinA: null, caCaMaxA: null };
  }

  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (let i = 0; i < n; i++) {
    cx += coordsAngstrom[3 * i];
    cy += coordsAngstrom[3 * i + 1];
    cz += coordsAngstrom[3 * i + 2];
  }
  cx /= n;
  cy /= n;
  cz /= n;

  let rgSqSum = 0;
  for (let i = 0; i < n; i++) {
    const dx = coordsAngstrom[3 * i] - cx;
    const dy = coordsAngstrom[3 * i + 1] - cy;
    const dz = coordsAngstrom[3 * i + 2] - cz;
    rgSqSum += dx * dx + dy * dy + dz * dz;
  }
  const rgA = Math.sqrt(rgSqSum / n);

  const firstChainLen = Math.min(n, Math.max(1, chainLengths[0] ?? n));
  const lastIdx = firstChainLen - 1;
  const edx = coordsAngstrom[3 * lastIdx] - coordsAngstrom[0];
  const edy = coordsAngstrom[3 * lastIdx + 1] - coordsAngstrom[1];
  const edz = coordsAngstrom[3 * lastIdx + 2] - coordsAngstrom[2];
  const reeA = Math.sqrt(edx * edx + edy * edy + edz * edz);

  const lengths = chainLengths.length > 0 ? chainLengths : [n];
  let bondSum = 0;
  let bondCount = 0;
  let bondMin = Number.POSITIVE_INFINITY;
  let bondMax = 0;
  let offset = 0;
  for (const len of lengths) {
    const end = Math.min(n, offset + len);
    for (let i = offset; i + 1 < end; i++) {
      const dx = coordsAngstrom[3 * (i + 1)] - coordsAngstrom[3 * i];
      const dy = coordsAngstrom[3 * (i + 1) + 1] - coordsAngstrom[3 * i + 1];
      const dz = coordsAngstrom[3 * (i + 1) + 2] - coordsAngstrom[3 * i + 2];
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      bondSum += d;
      bondCount += 1;
      if (d < bondMin) bondMin = d;
      if (d > bondMax) bondMax = d;
    }
    offset = end;
  }

  return {
    rgA,
    reeA,
    caCaMeanA: bondCount > 0 ? bondSum / bondCount : null,
    caCaMinA: bondCount > 0 ? bondMin : null,
    caCaMaxA: bondCount > 0 ? bondMax : null,
  };
}

export function formatIdpFold2Summary(params: Record<string, unknown>): string {
  const numSamples = Math.max(1, Math.min(32, Math.round(Number(params.numSamples ?? 3) || 3)));
  const steps = Math.max(20, Math.min(400, Math.round(Number(params.steps ?? 200) || 200)));
  const mode = String(params.samplingMode ?? 'vf').toLowerCase() === 'sc' ? 'SDE' : 'ODE';
  return `${numSamples}× conf · ${steps}st · ${mode}`;
}
