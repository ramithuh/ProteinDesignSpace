// Pure, worker- and test-safe helpers for the ablang2 Layer 3 plugin.

export const ABLANG2_SOURCE_ALPHABET = 'MRHKDESTNQCGPAVIFYWL';
export const CANONICAL_AA_ALPHABET = 'ACDEFGHIKLMNPQRSTVWY';

export type AbLang2Variant = 'ablang2-paired' | 'tcrlang-paired';
export type AbLang2Mode =
  | 'cdr_llr'
  | 'restore'
  | 'confidence'
  | 'pll'
  | 'seqcoding'
  | 'rescoding';
export type AbLang2Precision = 'int8' | 'fp16';

// Permutation map: canonicalIdx -> ablang2ColumnIdx
const CANONICAL_TO_ABLANG2_IDX: readonly number[] = [...CANONICAL_AA_ALPHABET].map((aa) =>
  ABLANG2_SOURCE_ALPHABET.indexOf(aa),
);

/**
 * Reorder a row-major `[P, 20]` LLR matrix from AbLang2's native column order
 * (`MRHKDESTNQCGPAVIFYWL`) to canonical alphabetical order (`ACDEFGHIKLMNPQRSTVWY`).
 */
export function reorderAbLang2LlrToCanonical(
  llr: Float32Array | ArrayLike<number>,
  numPositions: number,
): Float32Array {
  const width = CANONICAL_AA_ALPHABET.length;
  if (llr.length !== numPositions * width) {
    throw new RangeError(
      `Expected LLR matrix of length ${numPositions * width}, got ${llr.length}.`,
    );
  }
  const out = new Float32Array(numPositions * width);
  for (let p = 0; p < numPositions; p++) {
    const srcOff = p * width;
    const dstOff = p * width;
    for (let c = 0; c < width; c++) {
      out[dstOff + c] = llr[srcOff + CANONICAL_TO_ABLANG2_IDX[c]];
    }
  }
  return out;
}

export function normalizeAbLang2Variant(raw: unknown): AbLang2Variant {
  const v = String(raw ?? 'ablang2-paired').trim().toLowerCase();
  if (v === 'tcrlang-paired' || v === 'tcrlang') return 'tcrlang-paired';
  return 'ablang2-paired';
}

export function normalizeAbLang2Mode(raw: unknown): AbLang2Mode {
  const v = String(raw ?? 'cdr_llr').trim().toLowerCase();
  if (
    v === 'cdr_llr' ||
    v === 'restore' ||
    v === 'confidence' ||
    v === 'pll' ||
    v === 'seqcoding' ||
    v === 'rescoding'
  ) {
    return v;
  }
  return 'cdr_llr';
}

export function normalizeAbLang2Precision(raw: unknown): AbLang2Precision {
  const v = String(raw ?? 'int8').trim().toLowerCase();
  if (v === 'int8' || v === 'fp16') return v;
  throw new Error(
    `Unsupported AbLang2 precision "${String(raw)}" (hosted precisions: int8, fp16).`,
  );
}

/**
 * Parse paired VH:VL / VH|VL / VH/VL or single-chain sequence into `[heavy, light]`.
 * Preserves `*` (mask) and `X` (unknown) characters for `restore` mode.
 */
export function parseAbLang2Pair(raw: string): [string, string] {
  const trimmed = String(raw ?? '')
    .trim()
    .replace(/[<>]/g, '');
  if (!trimmed) {
    throw new Error('AbLang2 requires a non-empty antibody or TCR sequence.');
  }
  const parts = trimmed
    .split(/[:|/]/)
    .map((p) => p.replace(/\s+/g, '').toUpperCase());
  const heavy = parts[0] ?? '';
  const light = parts.length > 1 ? parts[1] ?? '' : '';
  if (!heavy && !light) {
    throw new Error('AbLang2 requires at least one non-empty chain (heavy or light).');
  }
  return [heavy, light];
}

/**
 * Apply 1-based mask positions (e.g. `"5, 12-15"`) over concatenated `[heavy, light]` residues.
 */
export function applyAbLang2MaskPositions(
  pair: [string, string],
  rawMaskPositions: string,
): [string, string] {
  const text = String(rawMaskPositions ?? '').trim();
  if (!text) return pair;
  const [heavy, light] = pair;
  const totalLen = heavy.length + light.length;
  const chars = [...heavy, ...light];
  for (const tok of text.split(/[,\s]+/).filter(Boolean)) {
    const m = /^(\d+)(?:-(\d+))?$/.exec(tok);
    if (!m) {
      throw new Error(
        `Invalid mask position "${tok}". Use 1-based numbers or ranges like "5, 12-15".`,
      );
    }
    const lo = Number(m[1]);
    const hi = m[2] ? Number(m[2]) : lo;
    if (lo < 1 || hi < lo || hi > totalLen) {
      throw new Error(
        `Mask position "${tok}" is out of range for paired length ${totalLen}.`,
      );
    }
    for (let pos = lo; pos <= hi; pos++) {
      chars[pos - 1] = '*';
    }
  }
  return [chars.slice(0, heavy.length).join(''), chars.slice(heavy.length).join('')];
}

export function formatAbLang2Summary(params: Record<string, unknown>): string {
  const variant = normalizeAbLang2Variant(params.variant);
  const mode = normalizeAbLang2Mode(params.mode);
  const prec = String(params.precision ?? 'int8').toUpperCase();
  const vLabel = variant === 'tcrlang-paired' ? 'TCRLang' : 'AbLang2';
  const modeLabel: Record<AbLang2Mode, string> = {
    cdr_llr: 'CDR LLR',
    restore: 'Restore',
    confidence: 'Confidence',
    pll: 'Pseudo-LL',
    seqcoding: 'Seq Embed',
    rescoding: 'Res Embed',
  };
  return `${vLabel} · ${modeLabel[mode]} · ${prec}`;
}
