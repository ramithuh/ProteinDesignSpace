// IDPFold2 input features: index embedding, distance bins, relative-position codes, the
// sequence initial representation, and the pair representation in both of its forms: the
// literal dense one ([L, L, 512]) and the table reformulation (one row per distinct
// (distance bin, relative position) input).

import { layerNorm, linear } from '../reference/math.js';
import { toFloat32 } from '../weights/dequant.js';
import { linspaceF32 } from './schedule.js';

const { fround } = Math;

export const DIST_BINS = 64;
export const R_MAX = 32;
/** Relative-position codes: 0..64 within a chain, 65 between chains. */
export const REL_CODES = 2 * R_MAX + 2;
export const DIFF_CHAIN_CODE = 2 * R_MAX + 1;
/** Rows of the pair table for real residue pairs: u = bin * 66 + rel. */
export const PAIR_TABLE_ROWS = DIST_BINS * REL_CODES;
/** Extra row used for any pair that touches a register token; 4225 rows in total. */
export const REGISTER_PAIR_ROW = PAIR_TABLE_ROWS;

/**
 * get_index_embedding in float32: [sin(a_k)] ++ [cos(a_k)], a_k = ridx pi / maxLen^(2k / edim).
 * Rows are copied from `table` (the PyTorch-computed derived.idx_emb, [rows, edim]) where it
 * covers the index, and computed in JS beyond it.
 */
export function indexEmbedding(ridx, edim = 128, { table = null, maxLen = 2056 } = {}) {
  const half = edim >> 1;
  const out = new Float32Array(ridx.length * edim);
  const tableRows = table ? table.length / edim : 0;
  for (let i = 0; i < ridx.length; i++) {
    const r = ridx[i];
    if (r >= 0 && r < tableRows) {
      out.set(table.subarray(r * edim, (r + 1) * edim), i * edim);
      continue;
    }
    const scaled = fround(r * Math.PI);
    for (let k = 0; k < half; k++) {
      const arg = fround(scaled / fround(maxLen ** fround((2 * k) / edim)));
      out[i * edim + k] = Math.sin(arg);
      out[i * edim + half + k] = Math.cos(arg);
    }
  }
  return out;
}

/** The dim - 1 distance-bin limits, torch.linspace(minDist, maxDist, dim - 1), in nm. */
export function distBinLimits(minDist = 0.1, maxDist = 3.0, dim = DIST_BINS) {
  return linspaceF32(minDist, maxDist, dim - 1);
}

/**
 * torch.bucketize(v, limits) with right=False: the number of limits strictly below v.
 * A value exactly on a limit therefore falls in the lower bin.
 */
export function bucketize(v, limits) {
  let lo = 0;
  let hi = limits.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (limits[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Distance bin of every ordered pair, [L, L] row-major. Distances are formed in float32. */
export function distanceBins(x, L, limits, out = new Uint8Array(L * L)) {
  for (let i = 0; i < L; i++) {
    const xi = fround(x[3 * i]), yi = fround(x[3 * i + 1]), zi = fround(x[3 * i + 2]);
    for (let j = 0; j < L; j++) {
      const dx = fround(xi - fround(x[3 * j]));
      const dy = fround(yi - fround(x[3 * j + 1]));
      const dz = fround(zi - fround(x[3 * j + 2]));
      const d = fround(Math.sqrt(fround(fround(fround(dx * dx) + fround(dy * dy)) + fround(dz * dz))));
      out[i * L + j] = bucketize(d, limits);
    }
  }
  return out;
}

/**
 * Static relative-position code for query i (row) and key j (column):
 * clip(ridx_i - ridx_j + rMax, 0, 2 rMax) within a chain, 2 rMax + 1 between chains.
 */
export function relPosCodes(ridx, chain, rMax = R_MAX) {
  const L = ridx.length;
  const out = new Uint8Array(L * L);
  for (let i = 0; i < L; i++) {
    for (let j = 0; j < L; j++) {
      out[i * L + j] = chain[i] === chain[j]
        ? Math.min(Math.max(ridx[i] - ridx[j] + rMax, 0), 2 * rMax)
        : 2 * rMax + 1;
    }
  }
  return out;
}

/** Pair-table row of every ordered residue pair: u = bin * 66 + rel. */
export function pairTableIndex(bins, rel, out = new Uint16Array(bins.length)) {
  for (let i = 0; i < bins.length; i++) out[i] = bins[i] * REL_CODES + rel[i];
  return out;
}

/**
 * Static sequence representation s_i = W_init [relu(W_plm plm_i + b_plm) m_plm ++ onehot20(aa_i)
 * ++ iemb_i ++ brk_i], [L, 768]. m_plm is 0 only when the whole embedding sums to exactly 0.
 */
export function sequenceInitRepr({ plm, aa, iemb, brk }, { plmWeight, plmBias, initWeight }) {
  const L = aa.length;
  const P = plmWeight.rows;
  const E = iemb.length / L;
  const F = P + 20 + E + 1;
  if (initWeight.cols !== F) throw new Error(`sequence features are ${F} wide, weights expect ${initWeight.cols}`);
  const proj = linear(plmWeight, Float64Array.from(plm), L, plmBias);
  let plmSum = 0;
  for (let i = 0; i < plm.length; i++) plmSum += plm[i];
  const plmMask = plmSum !== 0 ? 1 : 0;
  const feat = new Float64Array(L * F);
  for (let i = 0; i < L; i++) {
    const o = i * F;
    for (let k = 0; k < P; k++) feat[o + k] = Math.max(proj[i * P + k], 0) * plmMask;
    feat[o + P + aa[i]] = 1;
    for (let k = 0; k < E; k++) feat[o + P + 20 + k] = iemb[i * E + k];
    feat[o + P + 20 + E] = brk[i];
  }
  return linear(initWeight, feat, L);
}

/** Column `c` of a [rows, cols] row-major matrix, added into `out`. */
function addColumn(w, rows, cols, c, out, o) {
  for (let r = 0; r < rows; r++) out[o + r] += w[r * cols + c];
}

/**
 * Writes W_pair . [onehot64(bin) ++ onehot66(rel) ++ onehot2(same)] into out[o ..]: the sum of
 * three columns of W_pair. Column 130 is "different chain", 131 "same chain".
 */
function pairInitRow(w, D, bin, rel, out, o) {
  const cols = DIST_BINS + REL_CODES + 2;
  out.fill(0, o, o + D);
  addColumn(w, D, cols, bin, out, o);
  addColumn(w, D, cols, DIST_BINS + rel, out, o);
  addColumn(w, D, cols, DIST_BINS + REL_CODES + (rel === DIFF_CHAIN_CODE ? 0 : 1), out, o);
}

/**
 * Literal dense initial pair representation r_ij = LN(W_pair . feat_ij; lnWeight, lnBias),
 * one row per ordered pair: [L * L, D].
 */
export function pairInitDense(bins, rel, pairWeight, lnWeight, lnBias) {
  const w = toFloat32(pairWeight);
  const D = pairWeight.rows;
  const n = bins.length;
  const out = new Float64Array(n * D);
  for (let p = 0; p < n; p++) pairInitRow(w, D, bins[p], rel[p], out, p * D);
  return layerNorm(out, n, D, lnWeight, lnBias, out);
}

/**
 * Table form of the same thing, already normalized for the pair AdaLN:
 * Rn[u] = LN0(LN(W_pair . feat(u); lnWeight, lnBias)) for u = bin * 66 + rel, [4224, D].
 * It depends on neither the sequence nor t, so it is built once.
 */
export function pairInitTable(pairWeight, lnWeight, lnBias) {
  const w = toFloat32(pairWeight);
  const D = pairWeight.rows;
  const out = new Float64Array(PAIR_TABLE_ROWS * D);
  for (let bin = 0; bin < DIST_BINS; bin++) {
    for (let rel = 0; rel < REL_CODES; rel++) pairInitRow(w, D, bin, rel, out, (bin * REL_CODES + rel) * D);
  }
  layerNorm(out, PAIR_TABLE_ROWS, D, lnWeight, lnBias, out);
  return layerNorm(out, PAIR_TABLE_ROWS, D, null, null, out);
}

/**
 * Pair AdaLN for `n` rows that are already LN0-normalized: out = rows * gamma + beta.
 * `rows` is [n, D]; `index` (optional) selects which rows of it to use.
 */
export function pairAdaLN(normed, D, gamma, beta, index = null, n = normed.length / D) {
  const out = new Float64Array(n * D);
  for (let p = 0; p < n; p++) {
    const so = (index ? index[p] : p) * D;
    const oo = p * D;
    for (let k = 0; k < D; k++) out[oo + k] = normed[so + k] * gamma[k] + beta[k];
  }
  return out;
}
