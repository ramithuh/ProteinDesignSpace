// Shared numerical metrics + threshold gate for the parity suite.
// Isomorphic on purpose: imported by Node (run.mjs, vitest) and served verbatim to the browser page
// (page-kit.mjs), so it must not import anything.

/** Metrics where larger is better; a threshold on these is a minimum. Everything else is a maximum. */
export const HIGHER_IS_BETTER = new Set(['cosineSim', 'top1Match']);

const isNum = (v) => typeof v === 'number';

function sameLength(actual, expected, what) {
  if (actual.length !== expected.length) {
    throw new Error(`${what}: length mismatch (actual ${actual.length} vs expected ${expected.length})`);
  }
}

/** Count of NaN / ±Inf entries. Any non-zero count is a hard failure in `gate()`. */
export function nanInfCount(values) {
  let n = 0;
  for (let i = 0; i < values.length; i++) if (!Number.isFinite(values[i])) n++;
  return n;
}

/** sqrt(Σ(a−e)² / Σe²); falls back to the plain RMS error when the reference is identically zero. */
export function relRMS(actual, expected) {
  sameLength(actual, expected, 'relRMS');
  let num = 0;
  let den = 0;
  for (let i = 0; i < actual.length; i++) {
    const d = actual[i] - expected[i];
    num += d * d;
    den += expected[i] * expected[i];
  }
  if (actual.length === 0) return 0;
  return den === 0 ? Math.sqrt(num / actual.length) : Math.sqrt(num / den);
}

export function maxAbs(actual, expected) {
  sameLength(actual, expected, 'maxAbs');
  let m = 0;
  for (let i = 0; i < actual.length; i++) {
    const d = Math.abs(actual[i] - expected[i]);
    if (d > m || d !== d) m = d;
  }
  return m;
}

export function meanAbs(actual, expected) {
  sameLength(actual, expected, 'meanAbs');
  if (actual.length === 0) return 0;
  let s = 0;
  for (let i = 0; i < actual.length; i++) s += Math.abs(actual[i] - expected[i]);
  return s / actual.length;
}

/**
 * Coordinate RMSD in the units of the input (Å for every model here), WITHOUT superposition: parity
 * runs feed both sides the same frame, so any rigid drift is a real discrepancy.
 * `mask` (optional, one entry per atom) restricts the atoms that count.
 */
export function rmsd(actual, expected, mask = null) {
  sameLength(actual, expected, 'rmsd');
  if (actual.length % 3 !== 0) throw new Error(`rmsd: length ${actual.length} is not a multiple of 3`);
  const atoms = actual.length / 3;
  let ss = 0;
  let n = 0;
  for (let a = 0; a < atoms; a++) {
    if (mask && !mask[a]) continue;
    for (let k = 0; k < 3; k++) {
      const d = actual[a * 3 + k] - expected[a * 3 + k];
      ss += d * d;
    }
    n++;
  }
  return n === 0 ? 0 : Math.sqrt(ss / n);
}

export function cosineSim(actual, expected) {
  sameLength(actual, expected, 'cosineSim');
  let dot = 0;
  let na = 0;
  let ne = 0;
  for (let i = 0; i < actual.length; i++) {
    dot += actual[i] * expected[i];
    na += actual[i] * actual[i];
    ne += expected[i] * expected[i];
  }
  if (na === 0 && ne === 0) return 1;
  if (na === 0 || ne === 0) return 0;
  return dot / Math.sqrt(na * ne);
}

/** Fraction of rows (of width `classes`) whose argmax agrees. Rows with `mask[row] == 0` are ignored. */
export function top1Match(actual, expected, classes, mask = null) {
  sameLength(actual, expected, 'top1Match');
  if (!(classes > 0) || actual.length % classes !== 0) {
    throw new Error(`top1Match: length ${actual.length} is not a multiple of classes=${classes}`);
  }
  const rows = actual.length / classes;
  let same = 0;
  let n = 0;
  for (let r = 0; r < rows; r++) {
    if (mask && !mask[r]) continue;
    let ia = 0;
    let ie = 0;
    for (let c = 1; c < classes; c++) {
      if (actual[r * classes + c] > actual[r * classes + ia]) ia = c;
      if (expected[r * classes + c] > expected[r * classes + ie]) ie = c;
    }
    if (ia === ie) same++;
    n++;
  }
  return n === 0 ? 1 : same / n;
}

/** Fraction of equal entries of two discrete (token / index) arrays. */
export function exactMatch(actual, expected) {
  sameLength(actual, expected, 'exactMatch');
  if (actual.length === 0) return 1;
  let same = 0;
  for (let i = 0; i < actual.length; i++) if (actual[i] === expected[i]) same++;
  return same / actual.length;
}

/**
 * Float32 bit-exactness: both sides are rounded to Float32 and XOR-ed.
 * Returns the total number of differing bits and the number of elements with any differing bit.
 * (+0 vs −0 and distinct NaN payloads count as differing — this is a bit test, not a value test.)
 */
export function differingBits(actual, expected) {
  sameLength(actual, expected, 'differingBits');
  const a = actual instanceof Float32Array ? actual : Float32Array.from(actual);
  const e = expected instanceof Float32Array ? expected : Float32Array.from(expected);
  const ua = new Uint32Array(a.buffer, a.byteOffset, a.length);
  const ue = new Uint32Array(e.buffer, e.byteOffset, e.length);
  let bits = 0;
  let elements = 0;
  for (let i = 0; i < ua.length; i++) {
    let x = (ua[i] ^ ue[i]) >>> 0;
    if (x === 0) continue;
    elements++;
    x -= (x >>> 1) & 0x55555555;
    x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
    bits += (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
  }
  return { bits, elements };
}

/**
 * All standard metrics for one (actual, expected) pair.
 *   opts.coords  — treat the pair as flat xyz coordinates and add `rmsd` (Å)
 *   opts.mask    — per-atom mask for `rmsd`
 *   opts.classes — row width; adds `top1Match` (opts.rowMask: per-row mask)
 *   opts.bits    — add `differingBits` (default: true)
 */
export function compare(actual, expected, opts = {}) {
  sameLength(actual, expected, 'compare');
  const out = {
    n: actual.length,
    nanInfCount: nanInfCount(actual) + nanInfCount(expected),
    relRMS: relRMS(actual, expected),
    maxAbs: maxAbs(actual, expected),
    meanAbs: meanAbs(actual, expected),
    cosineSim: cosineSim(actual, expected),
  };
  if (opts.coords) out.rmsd = rmsd(actual, expected, opts.mask ?? null);
  if (opts.classes) out.top1Match = top1Match(actual, expected, opts.classes, opts.rowMask ?? null);
  if (opts.bits !== false) out.differingBits = differingBits(actual, expected).bits;
  return out;
}

/**
 * Threshold gate. `thresholds` maps metric name → bound: a maximum for error metrics, a minimum for
 * the similarity metrics in HIGHER_IS_BETTER. Rules that cannot be relaxed by a threshold:
 *   - nanInfCount > 0 always fails;
 *   - a thresholded metric that is missing or NaN fails;
 *   - an empty threshold set fails (a row must assert something to be allowed to PASS).
 */
export function gate(metrics, thresholds) {
  const failures = [];
  if ((metrics?.nanInfCount ?? 0) > 0) failures.push(`nanInfCount=${metrics.nanInfCount} (NaN/Inf is always a hard failure)`);
  const names = Object.keys(thresholds ?? {});
  if (names.length === 0) failures.push('no thresholds declared');
  for (const name of names) {
    const bound = thresholds[name];
    const value = metrics?.[name];
    if (!isNum(value) || Number.isNaN(value)) {
      failures.push(`${name} missing/NaN (threshold ${fmt(bound)})`);
    } else if (HIGHER_IS_BETTER.has(name)) {
      if (!(value >= bound)) failures.push(`${name}=${fmt(value)} < ${fmt(bound)}`);
    } else if (!(value <= bound)) {
      failures.push(`${name}=${fmt(value)} > ${fmt(bound)}`);
    }
  }
  return { status: failures.length ? 'FAIL' : 'PASS', failures };
}

export function fmt(v) {
  if (v === undefined || v === null) return '—';
  if (!isNum(v)) return String(v);
  if (Number.isNaN(v)) return 'NaN';
  if (!Number.isFinite(v)) return v > 0 ? 'Inf' : '-Inf';
  if (v === 0) return '0';
  if (Number.isInteger(v) && Math.abs(v) < 1e6) return String(v);
  const a = Math.abs(v);
  return a >= 1e-3 && a < 1e4 ? String(Number(v.toPrecision(4))) : v.toExponential(2);
}

const METRIC_ORDER = ['relRMS', 'maxAbs', 'meanAbs', 'rmsd', 'cosineSim', 'top1Match', 'exactMatch', 'differingBits', 'nanInfCount'];

function metricCell(row) {
  const m = row.metrics ?? {};
  const names = [...METRIC_ORDER.filter((k) => k in m), ...Object.keys(m).filter((k) => !METRIC_ORDER.includes(k) && k !== 'n')];
  const shown = names.filter((k) => !(k === 'nanInfCount' && m[k] === 0) && !(k === 'differingBits' && !(row.thresholds && 'differingBits' in row.thresholds)) && k !== 'meanAbs');
  return shown.map((k) => `${k}=${fmt(m[k])}`).join(' ');
}

function thresholdCell(row) {
  const t = row.thresholds ?? {};
  return Object.keys(t).map((k) => `${k}${HIGHER_IS_BETTER.has(k) ? '≥' : '≤'}${fmt(t[k])}`).join(' ');
}

/**
 * Markdown/ASCII table: one line per model × condition × precision.
 * Row: { model, condition, precision, backend, oracle, status, metrics, thresholds, ms, note, failures }.
 */
export function formatTable(rows) {
  const header = ['model', 'condition', 'precision', 'backend → oracle', 'status', 'measured', 'thresholds', 'wall'];
  const body = rows.map((r) => [
    r.model ?? '',
    r.condition ?? '',
    r.precision ?? '—',
    r.status === 'SKIP' ? '—' : `${r.backend ?? '?'} → ${r.oracle ?? '?'}`,
    r.status,
    r.status === 'SKIP' ? (r.note ?? '') : [metricCell(r), (r.status === 'FAIL' || r.status === 'XFAIL') && r.failures?.length ? `✗ ${r.failures.join('; ')}` : '', r.note ?? ''].filter(Boolean).join(' · '),
    thresholdCell(r),
    isNum(r.ms) ? (r.ms >= 1000 ? `${(r.ms / 1000).toFixed(1)}s` : `${Math.round(r.ms)}ms`) : '—',
  ]);
  const widths = header.map((h, i) => Math.max(h.length, ...body.map((b) => String(b[i]).length)));
  const line = (cells) => `| ${cells.map((c, i) => String(c).padEnd(widths[i])).join(' | ')} |`;
  return [line(header), `|${widths.map((w) => '-'.repeat(w + 2)).join('|')}|`, ...body.map(line)].join('\n');
}

export function summarize(rows) {
  const out = { total: rows.length, PASS: 0, FAIL: 0, XFAIL: 0, SKIP: 0 };
  for (const r of rows) out[r.status] = (out[r.status] ?? 0) + 1;
  return out;
}
