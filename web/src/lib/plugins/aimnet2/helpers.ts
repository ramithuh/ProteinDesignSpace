// Pure, worker- and test-safe helpers for the aimnet2 Layer 3 plugin.

/**
 * Default multi-molecule V2000 SDF showcasing AIMNet2's neutral + anionic + cationic
 * drug-like chemical space (RDKit ETKDG + MMFF94 starting geometries with explicit H).
 */
export const AIMNET2_DEFAULT_SDF = [
  'Aspirin (neutral, Q=0)',
  '     RDKit          3D',
  '',
  ' 21 21  0  0  0  0  0  0  0  0999 V2000',
  '    3.4038    0.5543    0.0552 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '    2.0439    0.1391    0.5312 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '    1.6894    0.1441    1.7031 O   0  0  0  0  0  0  0  0  0  0  0  0',
  '    1.2884   -0.2659   -0.5636 O   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -0.0284   -0.5847   -0.2190 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -0.3282   -1.9424   -0.0674 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -1.6290   -2.3304    0.2478 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -2.6259   -1.3671    0.3983 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -2.3267   -0.0114    0.2273 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -1.0220    0.3968   -0.0914 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -0.7032    1.8334   -0.3031 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '    0.3609    2.3052   -0.6590 O   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -1.7563    2.6373   -0.0592 O   0  0  0  0  0  0  0  0  0  0  0  0',
  '    3.9239   -0.3054   -0.3741 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '    3.9844    0.9300    0.9025 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '    3.3109    1.3562   -0.6817 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '    0.4490   -2.6922   -0.1857 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -1.8659   -3.3836    0.3782 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -3.6405   -1.6701    0.6470 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -3.1244    0.7190    0.3429 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -1.4037    3.5378   -0.2188 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '  1  2  1  0',
  '  2  3  2  0',
  '  2  4  1  0',
  '  4  5  1  0',
  '  5  6  2  0',
  '  6  7  1  0',
  '  7  8  2  0',
  '  8  9  1  0',
  '  9 10  2  0',
  ' 10 11  1  0',
  ' 11 12  2  0',
  ' 11 13  1  0',
  ' 10  5  1  0',
  '  1 14  1  0',
  '  1 15  1  0',
  '  1 16  1  0',
  '  6 17  1  0',
  '  7 18  1  0',
  '  8 19  1  0',
  '  9 20  1  0',
  ' 13 21  1  0',
  'M  END',
  '$$$$',
  'Acetate (anion, Q=-1)',
  '     RDKit          3D',
  '',
  '  7  6  0  0  0  0  0  0  0  0999 V2000',
  '   -0.6360   -0.0778   -0.0011 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '    0.8723    0.1001    0.0008 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '    1.5408   -0.9635   -0.1223 O   0  0  0  0  0  0  0  0  0  0  0  0',
  '    1.2646    1.2942    0.1258 O   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -1.0540    0.2927    0.9397 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -0.9133   -1.1305   -0.1121 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -1.0745    0.4847   -0.8308 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '  1  2  1  0',
  '  2  3  2  0',
  '  2  4  1  0',
  '  1  5  1  0',
  '  1  6  1  0',
  '  1  7  1  0',
  'M  CHG  1   4  -1',
  'M  END',
  '$$$$',
  'Pyridinium (cation, Q=+1)',
  '     RDKit          3D',
  '',
  ' 12 12  0  0  0  0  0  0  0  0999 V2000',
  '    1.3912   -0.0082    0.0296 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '    0.6991    1.1991    0.0209 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -0.6894    1.1812   -0.0088 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -1.3432    0.0079   -0.0286 N   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -0.7030   -1.1730   -0.0208 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '    0.6852   -1.2072    0.0086 C   0  0  0  0  0  0  0  0  0  0  0  0',
  '    2.4809   -0.0146    0.0528 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '    1.2402    2.1429    0.0371 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -1.2941    2.0819   -0.0173 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -2.3640    0.0139   -0.0504 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '   -1.3181   -2.0665   -0.0384 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '    1.2153   -2.1574    0.0152 H   0  0  0  0  0  0  0  0  0  0  0  0',
  '  1  2  2  0',
  '  2  3  1  0',
  '  3  4  2  0',
  '  4  5  1  0',
  '  5  6  2  0',
  '  6  1  1  0',
  '  1  7  1  0',
  '  2  8  1  0',
  '  3  9  1  0',
  '  4 10  1  0',
  '  5 11  1  0',
  '  6 12  1  0',
  'M  CHG  1   4   1',
  'M  END',
  '$$$$',
].join('\n');

const ATOMIC_MASSES: Record<number, number> = {
  1: 1.008,
  5: 10.81,
  6: 12.011,
  7: 14.007,
  8: 15.999,
  9: 18.998,
  14: 28.085,
  15: 30.974,
  16: 32.06,
  17: 35.45,
  33: 74.922,
  34: 78.971,
  35: 79.904,
  53: 126.904,
};

/** 1 e·Å in Debye. */
export const E_ANGSTROM_TO_DEBYE = 4.803204712570263;

/**
 * Parse an optional net molecular charge parameter (`'auto'` / empty -> `null`, else integer in [-16, 16]).
 */
export function parseChargeOverride(raw: unknown): number | null {
  if (raw === null || raw === undefined) return null;
  const s = String(raw).trim().toLowerCase();
  if (!s || s === 'auto') return null;
  if (!/^[+-]?\d+$/.test(s)) {
    throw new Error(`Invalid AIMNet2 charge "${String(raw)}" (use "auto" or an integer such as -1, 0, +1).`);
  }
  const n = parseInt(s, 10);
  if (!Number.isInteger(n) || n < -16 || n > 16) {
    throw new Error(`AIMNet2 charge ${n} is outside supported range [-16, 16].`);
  }
  return n;
}

/**
 * Compute molecular electric dipole moment in Debye from atomic partial charges and coordinates,
 * referenced to the center of nuclear mass (origin-invariant for neutral molecules).
 */
export function computeDipoleDebye(
  numbers: ArrayLike<number>,
  coords: ArrayLike<number>,
  charges: ArrayLike<number>,
): number {
  const n = numbers.length;
  if (n === 0) return 0;
  let massSum = 0;
  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (let i = 0; i < n; i++) {
    const m = ATOMIC_MASSES[numbers[i]] ?? 12.0;
    massSum += m;
    cx += m * coords[3 * i];
    cy += m * coords[3 * i + 1];
    cz += m * coords[3 * i + 2];
  }
  if (massSum > 0) {
    cx /= massSum;
    cy /= massSum;
    cz /= massSum;
  }
  let dx = 0;
  let dy = 0;
  let dz = 0;
  for (let i = 0; i < n; i++) {
    const q = charges[i];
    dx += q * (coords[3 * i] - cx);
    dy += q * (coords[3 * i + 1] - cy);
    dz += q * (coords[3 * i + 2] - cz);
  }
  return Math.hypot(dx, dy, dz) * E_ANGSTROM_TO_DEBYE;
}

/**
 * Compute maximum atomic force magnitude (eV/Å) from flat 3N force array.
 */
export function computeMaxForce(forces: ArrayLike<number>): number {
  let fmax = 0;
  const n = Math.floor(forces.length / 3);
  for (let i = 0; i < n; i++) {
    const f = Math.hypot(forces[3 * i], forces[3 * i + 1], forces[3 * i + 2]);
    if (f > fmax) fmax = f;
  }
  return fmax;
}

/**
 * Compute centroid-centered RMSD (Å) between two coordinate arrays (optionally heavy-atoms only).
 */
export function computeCenteredRmsd(
  coordsA: ArrayLike<number>,
  coordsB: ArrayLike<number>,
  numbers?: ArrayLike<number>,
  heavyOnly = false,
): number {
  const nTotal = Math.floor(Math.min(coordsA.length, coordsB.length) / 3);
  const idx: number[] = [];
  for (let i = 0; i < nTotal; i++) {
    if (heavyOnly && numbers && numbers[i] === 1) continue;
    idx.push(i);
  }
  const n = idx.length;
  if (n === 0) return 0;

  let ax = 0, ay = 0, az = 0;
  let bx = 0, by = 0, bz = 0;
  for (const i of idx) {
    ax += coordsA[3 * i];
    ay += coordsA[3 * i + 1];
    az += coordsA[3 * i + 2];
    bx += coordsB[3 * i];
    by += coordsB[3 * i + 1];
    bz += coordsB[3 * i + 2];
  }
  ax /= n; ay /= n; az /= n;
  bx /= n; by /= n; bz /= n;

  let sumSq = 0;
  for (const i of idx) {
    const dx = (coordsA[3 * i] - ax) - (coordsB[3 * i] - bx);
    const dy = (coordsA[3 * i + 1] - ay) - (coordsB[3 * i + 1] - by);
    const dz = (coordsA[3 * i + 2] - az) - (coordsB[3 * i + 2] - bz);
    sumSq += dx * dx + dy * dy + dz * dz;
  }
  return Math.sqrt(sumSq / n);
}

/**
 * Compute radius of gyration and maximum atomic diameter for a small-molecule StructureArtifact.
 */
export function computeMoleculeGeometry(coords: ArrayLike<number>): {
  rg: number;
  maxDiameter: number;
} {
  const n = Math.floor(coords.length / 3);
  if (n === 0) return { rg: 0, maxDiameter: 0 };
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < n; i++) {
    cx += coords[3 * i];
    cy += coords[3 * i + 1];
    cz += coords[3 * i + 2];
  }
  cx /= n; cy /= n; cz /= n;
  let rgSq = 0;
  for (let i = 0; i < n; i++) {
    const dx = coords[3 * i] - cx;
    const dy = coords[3 * i + 1] - cy;
    const dz = coords[3 * i + 2] - cz;
    rgSq += dx * dx + dy * dy + dz * dz;
  }
  let maxD2 = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const dx = coords[3 * i] - coords[3 * j];
      const dy = coords[3 * i + 1] - coords[3 * j + 1];
      const dz = coords[3 * i + 2] - coords[3 * j + 2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > maxD2) maxD2 = d2;
    }
  }
  return { rg: Math.sqrt(rgSq / n), maxDiameter: Math.sqrt(maxD2) };
}

/**
 * Count approximate molecules inside an SDF or XYZ text input for preflight / canvas summary.
 */
export function estimateMoleculeCount(molText: string): number {
  const trimmed = String(molText ?? '').trim();
  if (!trimmed) return 0;
  if (trimmed.includes('M  END') || trimmed.includes('V2000')) {
    const matches = trimmed.match(/M {2}END/g);
    return matches ? Math.max(1, matches.length) : 1;
  }
  // Single or multi-frame XYZ: parse atom count headers
  const lines = trimmed.replace(/\r\n?/g, '\n').split('\n');
  let count = 0;
  let i = 0;
  while (i < lines.length) {
    while (i < lines.length && lines[i].trim() === '') i++;
    if (i >= lines.length) break;
    const n = parseInt(lines[i].trim(), 10);
    if (!Number.isInteger(n) || n <= 0) return Math.max(1, count);
    count++;
    i += 2 + n;
  }
  return Math.max(1, count);
}

/**
 * Split a multi-frame XYZ string into individual XYZ blocks.
 */
export function splitXyzFrames(text: string): string[] {
  const lines = String(text ?? '').replace(/\r\n?/g, '\n').split('\n');
  const frames: string[] = [];
  let i = 0;
  while (i < lines.length) {
    while (i < lines.length && lines[i].trim() === '') i++;
    if (i >= lines.length) break;
    const n = parseInt(lines[i].trim(), 10);
    if (!Number.isInteger(n) || n <= 0) {
      throw new Error(`Invalid XYZ atom count "${lines[i].trim()}" at line ${i + 1}.`);
    }
    if (i + 1 + n >= lines.length) {
      throw new Error(`Truncated XYZ frame starting at line ${i + 1} (expected ${n} atoms).`);
    }
    frames.push(lines.slice(i, i + 2 + n).join('\n'));
    i += 2 + n;
  }
  return frames;
}

/**
 * Format compact molecular formula string (Hill system: C, H, then alphabetical) for PropertyTable input column.
 */
export function formatMolecularFormula(symbols: readonly string[], charge: number): string {
  const counts = new Map<string, number>();
  for (const s of symbols) {
    counts.set(s, (counts.get(s) ?? 0) + 1);
  }
  const keys = [...counts.keys()].sort((a, b) => {
    if (a === 'C') return -1;
    if (b === 'C') return 1;
    if (a === 'H') return -1;
    if (b === 'H') return 1;
    return a.localeCompare(b);
  });
  let out = '';
  for (const k of keys) {
    const c = counts.get(k)!;
    out += c > 1 ? `${k}${c}` : k;
  }
  if (charge !== 0) {
    out += charge > 0 ? ` (${charge === 1 ? '+' : `+${charge}`})` : ` (${charge === -1 ? '-' : charge})`;
  }
  return out;
}

export function formatAimnet2Summary(params: Record<string, unknown>): string {
  const taskMode = String(params.taskMode ?? 'relax').trim().toLowerCase();
  const ensMode = String(params.ensembleMode ?? 'ensemble').trim().toLowerCase();
  const opt = String(params.optimizer ?? 'lbfgs').trim().toUpperCase();
  const ensTag = ensMode === 'single' ? '1× m0' : '4× ens';
  return taskMode === 'evaluate' ? `Eval · ${ensTag}` : `Relax (${opt}) · ${ensTag}`;
}
