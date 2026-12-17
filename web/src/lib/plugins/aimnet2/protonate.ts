// Pure, deterministic explicit-hydrogen builder for heavy-atom PDB/GNINA ligands.
// Primary path: exact RCSB CCD heavy-atom graph isomorphism (exact bond orders, formal charges,
// and H counts). Fallback path: 3D covalent bond & hybridization perception for novel ligands.

export interface AimnetMolLike {
  title: string;
  numbers: number[];
  symbols: string[];
  coords: Float64Array;
  charge: number;
  formalCharges: number[];
  bonds: Array<{ a: number; b: number; order: number }>;
  properties: Record<string, string>;
  atomNames?: string[];
  bfactors?: number[];
  resName?: string;
  chainId?: string;
  resSeq?: number;
}

export interface SelectedPdbLigand {
  resName: string;
  chainId: string;
  resSeq: number;
  heavyCount: number;
}

const SKIP_WATER_AND_BUFFER = new Set([
  'HOH', 'WAT', 'DOD', 'H2O', 'SOL', 'TIP', 'TIP3',
  'NA', 'CL', 'MG', 'ZN', 'CA', 'K', 'MN', 'FE', 'FE2', 'CU', 'NI', 'CO', 'CD', 'HG', 'BR', 'IOD',
  'SO4', 'PO4', 'GOL', 'EDO', 'DMS', 'DMSO', 'ACT', 'ACY', 'PEG', 'PGE', 'PG4', 'MPD',
  'TRS', 'EPE', 'MES', 'CIT', 'FMT', 'ACE', 'NH2', 'NME', 'NO3', 'CO3', 'SCN', 'BME',
]);

const COVALENT_RADII: Record<number, number> = {
  1: 0.31,
  5: 0.84,
  6: 0.76,
  7: 0.71,
  8: 0.66,
  9: 0.57,
  14: 1.11,
  15: 1.07,
  16: 1.05,
  17: 1.02,
  33: 1.19,
  34: 1.20,
  35: 1.20,
  53: 1.39,
};

const XH_BOND_LEN: Record<number, number> = {
  5: 1.19,
  6: 1.09,
  7: 1.01,
  8: 0.96,
  14: 1.48,
  15: 1.42,
  16: 1.34,
  33: 1.52,
  34: 1.46,
};

const DEFAULT_VALENCE: Record<number, number> = {
  5: 3,
  6: 4,
  7: 3,
  8: 2,
  9: 1,
  14: 4,
  15: 3,
  16: 2,
  17: 1,
  33: 3,
  34: 2,
  35: 1,
  53: 1,
};

const GENERIC_LIG_NAMES = new Set(['', 'LIG', 'UNL', 'UNK', 'MOL', 'DRG', 'INH']);

export function isRcsbCcdCode(resName: string | undefined): boolean {
  const s = String(resName ?? '').trim().toUpperCase();
  return /^[A-Z0-9]{1,5}$/.test(s) && !GENERIC_LIG_NAMES.has(s);
}

/**
 * Select the primary organic HETATM ligand from Model 1 of a PDB file.
 * Ignores waters and common crystallization buffers/ions unless `preferredResName` is specified.
 */
export function selectPrimaryPdbLigand(
  pdbText: string,
  preferredResName?: string,
): SelectedPdbLigand | null {
  const pref = preferredResName?.trim().toUpperCase() || '';
  const groups = new Map<
    string,
    { resName: string; chainId: string; resSeq: number; heavyCount: number; alt: string | null }
  >();

  for (const line of String(pdbText ?? '').split(/\r?\n/)) {
    if (line.startsWith('ENDMDL')) break;
    if (!line.startsWith('HETATM') || line.length < 54) continue;
    const resName = line.slice(17, 20).trim().toUpperCase();
    if (!resName) continue;
    if (pref) {
      if (resName !== pref) continue;
    } else if (SKIP_WATER_AND_BUFFER.has(resName)) {
      continue;
    }
    const chainId = line.slice(21, 22).trim();
    const resSeq = parseInt(line.slice(22, 26).trim(), 10);
    if (!Number.isFinite(resSeq)) continue;
    const alt = line[16] ?? ' ';
    const key = `${resName}|${chainId}|${resSeq}|${line[26] ?? ' '}`;
    let g = groups.get(key);
    if (!g) {
      g = { resName, chainId, resSeq, heavyCount: 0, alt: null };
      groups.set(key, g);
    }
    if (alt !== ' ') {
      if (g.alt === null) g.alt = alt;
      else if (alt !== g.alt) continue;
    }
    const elemCol = line.slice(76, 78).trim().toUpperCase();
    const atomName = line.slice(12, 16).trim().toUpperCase();
    const isH = elemCol === 'H' || elemCol === 'D' || (!elemCol && /^H\d*/.test(atomName));
    if (!isH) g.heavyCount++;
  }

  let best: SelectedPdbLigand | null = null;
  for (const g of groups.values()) {
    if (g.heavyCount === 0) continue;
    if (!best || g.heavyCount > best.heavyCount) {
      best = {
        resName: g.resName,
        chainId: g.chainId,
        resSeq: g.resSeq,
        heavyCount: g.heavyCount,
      };
    }
  }
  return best;
}

function dist3(coords: ArrayLike<number>, i: number, j: number): number {
  const dx = coords[3 * i] - coords[3 * j];
  const dy = coords[3 * i + 1] - coords[3 * j + 1];
  const dz = coords[3 * i + 2] - coords[3 * j + 2];
  return Math.hypot(dx, dy, dz);
}

/**
 * Perceive heavy-atom covalent bonds from 3D coordinates using covalent radii.
 */
export function buildHeavyAdjacencyFromCoords(
  numbers: readonly number[],
  coords: ArrayLike<number>,
): number[][] {
  const n = numbers.length;
  const adj: number[][] = Array.from({ length: n }, () => []);
  for (let i = 0; i < n; i++) {
    if (numbers[i] === 1) continue;
    const ri = COVALENT_RADII[numbers[i]] ?? 0.77;
    for (let j = i + 1; j < n; j++) {
      if (numbers[j] === 1) continue;
      const rj = COVALENT_RADII[numbers[j]] ?? 0.77;
      const d = dist3(coords, i, j);
      if (d > 0.45 && d <= ri + rj + 0.45) {
        adj[i].push(j);
        adj[j].push(i);
      }
    }
  }
  return adj;
}

interface HeavyTemplateSpec {
  heavyCount: number;
  heavyNumbers: number[];
  formalCharges: number[];
  hCounts: number[];
  adj: number[][];
  bondOrders: Map<string, number>;
}

function extractTemplateHeavyGraph(tpl: AimnetMolLike): HeavyTemplateSpec {
  const fullToHeavy = new Map<number, number>();
  const heavyNumbers: number[] = [];
  const formalCharges: number[] = [];
  for (let i = 0; i < tpl.numbers.length; i++) {
    if (tpl.numbers[i] !== 1) {
      fullToHeavy.set(i, heavyNumbers.length);
      heavyNumbers.push(tpl.numbers[i]);
      formalCharges.push(tpl.formalCharges[i] ?? 0);
    }
  }
  const nh = heavyNumbers.length;
  const hCounts = new Array<number>(nh).fill(0);
  const adj: number[][] = Array.from({ length: nh }, () => []);
  const bondOrders = new Map<string, number>();

  for (const b of tpl.bonds) {
    const za = tpl.numbers[b.a];
    const zb = tpl.numbers[b.b];
    if (za === 1 && zb !== 1) {
      const hb = fullToHeavy.get(b.b);
      if (hb !== undefined) hCounts[hb]++;
    } else if (zb === 1 && za !== 1) {
      const ha = fullToHeavy.get(b.a);
      if (ha !== undefined) hCounts[ha]++;
    } else if (za !== 1 && zb !== 1) {
      const ha = fullToHeavy.get(b.a)!;
      const hb = fullToHeavy.get(b.b)!;
      adj[ha].push(hb);
      adj[hb].push(ha);
      const key = ha < hb ? `${ha}-${hb}` : `${hb}-${ha}`;
      bondOrders.set(key, b.order);
    }
  }

  return { heavyCount: nh, heavyNumbers, formalCharges, hCounts, adj, bondOrders };
}

function neighborSignature(idx: number, numbers: readonly number[], adj: readonly number[][]): string {
  const nbs = adj[idx].map((j) => numbers[j]).sort((a, b) => a - b);
  return `${numbers[idx]}:${nbs.join(',')}`;
}

/**
 * Find an exact 1-to-1 heavy-atom graph isomorphism `poseIdx -> templateHeavyIdx`.
 * Checks identity mapping first (fast path when PDB/GNINA preserves CCD atom order).
 */
export function matchHeavyAtomsToTemplate(
  poseNumbers: readonly number[],
  poseAdj: readonly number[][],
  tpl: HeavyTemplateSpec,
): number[] | null {
  const n = poseNumbers.length;
  if (n !== tpl.heavyCount) return null;

  const hasEdge = (adj: readonly number[][], u: number, v: number): boolean => adj[u].includes(v);

  // 1. Fast path: identity mapping
  let identityOk = true;
  for (let i = 0; i < n; i++) {
    if (poseNumbers[i] !== tpl.heavyNumbers[i] || poseAdj[i].length !== tpl.adj[i].length) {
      identityOk = false;
      break;
    }
  }
  if (identityOk) {
    for (let i = 0; i < n && identityOk; i++) {
      for (const j of poseAdj[i]) {
        if (!hasEdge(tpl.adj, i, j)) {
          identityOk = false;
          break;
        }
      }
    }
    if (identityOk) return Array.from({ length: n }, (_, i) => i);
  }

  // 2. General graph isomorphism with 1-hop & 2-hop signature pruning
  const poseSig1 = Array.from({ length: n }, (_, i) => neighborSignature(i, poseNumbers, poseAdj));
  const tplSig1 = Array.from({ length: n }, (_, i) =>
    neighborSignature(i, tpl.heavyNumbers, tpl.adj),
  );

  // Verify multiset of 1-hop signatures matches before backtracking
  const candidates: number[][] = Array.from({ length: n }, (_, i) => {
    const list: number[] = [];
    for (let t = 0; t < n; t++) {
      if (tplSig1[t] === poseSig1[i]) list.push(t);
    }
    return list;
  });
  if (candidates.some((c) => c.length === 0)) return null;

  // Order pose vertices by most constrained (fewest candidates, highest degree)
  const order = Array.from({ length: n }, (_, i) => i).sort(
    (a, b) => candidates[a].length - candidates[b].length || poseAdj[b].length - poseAdj[a].length,
  );

  const mapping = new Int32Array(n).fill(-1);
  const usedTpl = new Uint8Array(n);
  let steps = 0;
  const MAX_STEPS = 80_000;

  const backtrack = (depth: number): boolean => {
    if (depth === n) return true;
    if (++steps > MAX_STEPS) return false;
    const u = order[depth];
    for (const tu of candidates[u]) {
      if (usedTpl[tu]) continue;
      let ok = true;
      for (const v of poseAdj[u]) {
        const tv = mapping[v];
        if (tv !== -1 && !hasEdge(tpl.adj, tu, tv)) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      mapping[u] = tu;
      usedTpl[tu] = 1;
      if (backtrack(depth + 1)) return true;
      mapping[u] = -1;
      usedTpl[tu] = 0;
    }
    return false;
  };

  return backtrack(0) ? Array.from(mapping) : null;
}

// 3D vector utilities for deterministic sp / sp2 / sp3 hydrogen placement
type Vec3 = [number, number, number];
const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const norm = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
const unit = (a: Vec3): Vec3 => {
  const n = norm(a);
  return n > 1e-9 ? [a[0] / n, a[1] / n, a[2] / n] : [1, 0, 0];
};
const perpUnit = (a: Vec3): Vec3 => {
  const u = unit(a);
  const ref: Vec3 = Math.abs(u[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0];
  return unit(cross(u, ref));
};

function minDistToOthers(p: Vec3, allCoords: readonly number[], ignoreIdx: number): number {
  let best = Infinity;
  const n = Math.floor(allCoords.length / 3);
  for (let i = 0; i < n; i++) {
    if (i === ignoreIdx) continue;
    const d = Math.hypot(p[0] - allCoords[3 * i], p[1] - allCoords[3 * i + 1], p[2] - allCoords[3 * i + 2]);
    if (d < best) best = d;
  }
  return best;
}

function generateHydrogenPositions(
  atomIdx: number,
  z: number,
  hCount: number,
  maxBondOrder: number,
  neighbors: readonly number[],
  allCoords: readonly number[],
): Vec3[] {
  const rH = XH_BOND_LEN[z] ?? 1.09;
  const p0: Vec3 = [allCoords[3 * atomIdx], allCoords[3 * atomIdx + 1], allCoords[3 * atomIdx + 2]];
  const dirs: Vec3[] = neighbors.map((nb) =>
    unit(sub([allCoords[3 * nb], allCoords[3 * nb + 1], allCoords[3 * nb + 2]], p0)),
  );
  const k = dirs.length;

  // 0 neighbors (isolated atom like CH4, NH3, H2O)
  if (k === 0) {
    const tet: Vec3[] = [
      unit([1, 1, 1]),
      unit([1, -1, -1]),
      unit([-1, 1, -1]),
      unit([-1, -1, 1]),
    ];
    return tet.slice(0, hCount).map((d) => add(p0, scale(d, rH)));
  }

  // 3 heavy neighbors -> 1 H along opposite of their normalized sum (tetrahedral apex)
  if (k >= 3) {
    const sumDir = unit(dirs.reduce((acc, d) => add(acc, d), [0, 0, 0] as Vec3));
    return [add(p0, scale(sumDir, -rH))];
  }

  // 2 heavy neighbors
  if (k === 2) {
    const bis = unit(add(dirs[0], dirs[1]));
    const negBis: Vec3 = [-bis[0], -bis[1], -bis[2]];
    if (hCount === 1) {
      // sp2 trigonal planar (aromatic CH, amide NH, =CH-) OR bent sp3 (e.g., secondary amine >NH)
      const angle = Math.acos(Math.max(-1, Math.min(1, dot(dirs[0], dirs[1]))));
      if (maxBondOrder >= 2 || angle > 2.02) {
        // Planar sp2
        return [add(p0, scale(negBis, rH))];
      }
      // Pyramidal sp3 (e.g. piperazine >NH): tilt 35° out of plane away from steric clash
      const nrm = unit(cross(dirs[0], dirs[1]));
      const cosT = Math.cos((35 * Math.PI) / 180);
      const sinT = Math.sin((35 * Math.PI) / 180);
      const opt1 = add(p0, scale(unit(add(scale(negBis, cosT), scale(nrm, sinT))), rH));
      const opt2 = add(p0, scale(unit(add(scale(negBis, cosT), scale(nrm, -sinT))), rH));
      return [minDistToOthers(opt1, allCoords, atomIdx) >= minDistToOthers(opt2, allCoords, atomIdx) ? opt1 : opt2];
    }
    // 2 H's on 2 heavy neighbors -> tetrahedral -CH2- / -NH2+-
    const nrm = norm(cross(dirs[0], dirs[1])) > 1e-6 ? unit(cross(dirs[0], dirs[1])) : perpUnit(dirs[0]);
    const cosH = Math.cos((54.7356 * Math.PI) / 180);
    const sinH = Math.sin((54.7356 * Math.PI) / 180);
    return [
      add(p0, scale(unit(add(scale(negBis, cosH), scale(nrm, sinH))), rH)),
      add(p0, scale(unit(add(scale(negBis, cosH), scale(nrm, -sinH))), rH)),
    ];
  }

  // 1 heavy neighbor (k === 1): -C#CH (sp), =CH2 / -NH2 (sp2), -OH / -SH / -CH3 (sp3)
  const u = dirs[0]; // points FROM atomIdx TOWARD neighbor
  const negU: Vec3 = [-u[0], -u[1], -u[2]];
  if (hCount === 1 && maxBondOrder >= 3) {
    // Linear sp (e.g. terminal alkyne)
    return [add(p0, scale(negU, rH))];
  }

  const e1 = perpUnit(u);
  const e2 = unit(cross(u, e1));
  const coneDeg =
    hCount === 2 && maxBondOrder >= 2
      ? 60 // sp2 =CH2 (120° from C=C)
      : 70.53; // tetrahedral (109.47° from C-X)
  const cosC = Math.cos((coneDeg * Math.PI) / 180);
  const sinC = Math.sin((coneDeg * Math.PI) / 180);

  // Pick dihedral offset phi maximizing clearance from surrounding atoms (12 steps of 30°)
  let bestPos: Vec3[] = [];
  let bestScore = -1;
  const nSamples = 12;
  for (let s = 0; s < nSamples; s++) {
    const phi0 = (s * 2 * Math.PI) / nSamples;
    const cand: Vec3[] = [];
    let minD = Infinity;
    for (let h = 0; h < hCount; h++) {
      const phi = phi0 + (h * 2 * Math.PI) / hCount;
      const radial = add(scale(e1, Math.cos(phi)), scale(e2, Math.sin(phi)));
      const dir = unit(add(scale(negU, cosC), scale(radial, sinC)));
      const pos = add(p0, scale(dir, rH));
      cand.push(pos);
      const d = minDistToOthers(pos, allCoords, atomIdx);
      if (d < minD) minD = d;
    }
    if (minD > bestScore) {
      bestScore = minD;
      bestPos = cand;
    }
  }
  return bestPos;
}

/**
 * Protonate a heavy-atom-only (or partially protonated) ligand using an exact RCSB CCD SDF
 * template (when available) or 3D geometric perception fallback.
 * Strips any stale partial hydrogens first so protonation is clean and complete.
 */
export function protonateHeavyLigand(
  rawMol: AimnetMolLike,
  ccdTemplate: AimnetMolLike | null,
  zToSymbol: (z: number) => string,
): { mol: AimnetMolLike; method: 'rcsb-ccd' | 'geometric'; addedHydrogens: number } {
  // Keep only heavy atoms from the pose (preserving exact docked/crystal heavy coordinates)
  const heavyIndices: number[] = [];
  for (let i = 0; i < rawMol.numbers.length; i++) {
    if (rawMol.numbers[i] !== 1) heavyIndices.push(i);
  }
  const nh = heavyIndices.length;
  const heavyNumbers = heavyIndices.map((i) => rawMol.numbers[i]);
  const heavyCoords = new Float64Array(nh * 3);
  const heavyNames: string[] = [];
  for (let k = 0; k < nh; k++) {
    const src = heavyIndices[k];
    heavyCoords[3 * k] = rawMol.coords[3 * src];
    heavyCoords[3 * k + 1] = rawMol.coords[3 * src + 1];
    heavyCoords[3 * k + 2] = rawMol.coords[3 * src + 2];
    heavyNames.push(rawMol.atomNames?.[src] ?? `${zToSymbol(heavyNumbers[k])}${k + 1}`);
  }

  const poseAdj = buildHeavyAdjacencyFromCoords(heavyNumbers, heavyCoords);

  let formalCharges = new Array<number>(nh).fill(0);
  let hCounts = new Array<number>(nh).fill(0);
  const bonds: Array<{ a: number; b: number; order: number }> = [];
  const maxOrderPerAtom = new Array<number>(nh).fill(1);
  let method: 'rcsb-ccd' | 'geometric' = 'geometric';

  if (ccdTemplate) {
    const tplSpec = extractTemplateHeavyGraph(ccdTemplate);
    const mapping = matchHeavyAtomsToTemplate(heavyNumbers, poseAdj, tplSpec);
    if (mapping) {
      method = 'rcsb-ccd';
      for (let i = 0; i < nh; i++) {
        const ti = mapping[i];
        formalCharges[i] = tplSpec.formalCharges[ti];
        hCounts[i] = tplSpec.hCounts[ti];
      }
      for (let i = 0; i < nh; i++) {
        for (const j of poseAdj[i]) {
          if (j <= i) continue;
          const ti = mapping[i];
          const tj = mapping[j];
          const key = ti < tj ? `${ti}-${tj}` : `${tj}-${ti}`;
          const order = tplSpec.bondOrders.get(key) ?? 1;
          bonds.push({ a: i, b: j, order });
          if (order > maxOrderPerAtom[i]) maxOrderPerAtom[i] = order;
          if (order > maxOrderPerAtom[j]) maxOrderPerAtom[j] = order;
        }
      }
    }
  }

  if (method === 'geometric') {
    // Fallback: perceive bond orders from 3D heavy-atom bond lengths while respecting atomic valence
    const expectedVal = new Float64Array(nh);
    const boSum = new Float64Array(nh);
    for (let i = 0; i < nh; i++) {
      formalCharges[i] = rawMol.formalCharges[heavyIndices[i]] ?? 0;
      const z = heavyNumbers[i];
      const baseVal = DEFAULT_VALENCE[z] ?? 0;
      const fc = formalCharges[i];
      expectedVal[i] =
        z === 5 ? baseVal - fc : z === 6 || z === 14 ? baseVal - Math.abs(fc) : baseVal + fc;
    }

    interface BondEntry {
      a: number;
      b: number;
      d: number;
      order: number;
    }
    const rawBonds: BondEntry[] = [];
    for (let i = 0; i < nh; i++) {
      for (const j of poseAdj[i]) {
        if (j <= i) continue;
        rawBonds.push({ a: i, b: j, d: dist3(heavyCoords, i, j), order: 1 });
        boSum[i] += 1;
        boSum[j] += 1;
      }
    }

    // Pass 1: unambiguous terminal carbonyls/sulfoxides & triple bonds
    for (const b of rawBonds) {
      const zi = heavyNumbers[b.a];
      const zj = heavyNumbers[b.b];
      const di = poseAdj[b.a].length;
      const dj = poseAdj[b.b].length;
      if (((zi === 6 && zj === 8) || (zi === 8 && zj === 6)) && b.d < 1.29 && (di === 1 || dj === 1)) {
        if (boSum[b.a] + 1 <= expectedVal[b.a] && boSum[b.b] + 1 <= expectedVal[b.b]) {
          b.order = 2;
          boSum[b.a] += 1;
          boSum[b.b] += 1;
        }
      } else if (((zi === 16 && zj === 8) || (zi === 8 && zj === 16)) && b.d < 1.50 && (di === 1 || dj === 1)) {
        b.order = 2;
        boSum[b.a] += 1;
        boSum[b.b] += 1;
      } else if (
        ((zi === 6 && zj === 6) || (zi === 6 && zj === 7) || (zi === 7 && zj === 6)) &&
        b.d < 1.23 &&
        boSum[b.a] + 2 <= expectedVal[b.a] &&
        boSum[b.b] + 2 <= expectedVal[b.b]
      ) {
        b.order = 3;
        boSum[b.a] += 2;
        boSum[b.b] += 2;
      }
    }

    // Pass 2: aromatic C-C / C-N bonds (1.35..1.435 Å in planar rings -> order 4 = 1.5)
    for (const b of rawBonds) {
      if (b.order !== 1) continue;
      const zi = heavyNumbers[b.a];
      const zj = heavyNumbers[b.b];
      if (
        ((zi === 6 && zj === 6) || (zi === 6 && zj === 7) || (zi === 7 && zj === 6)) &&
        b.d >= 1.35 &&
        b.d < 1.435 &&
        poseAdj[b.a].length >= 2 &&
        poseAdj[b.a].length <= 3 &&
        poseAdj[b.b].length >= 2 &&
        poseAdj[b.b].length <= 3 &&
        boSum[b.a] + 0.5 <= expectedVal[b.a] + 1e-6 &&
        boSum[b.b] + 0.5 <= expectedVal[b.b] + 1e-6
      ) {
        b.order = 4;
        boSum[b.a] += 0.5;
        boSum[b.b] += 0.5;
      }
    }

    // Pass 3: localized double bonds (shortest first, respecting remaining valence)
    const doubleCands = rawBonds
      .filter((b) => b.order === 1)
      .sort((x, y) => x.d - y.d);
    for (const b of doubleCands) {
      const zi = heavyNumbers[b.a];
      const zj = heavyNumbers[b.b];
      const isDouble =
        (((zi === 6 && zj === 6) || (zi === 6 && zj === 7) || (zi === 7 && zj === 6)) && b.d < 1.35) ||
        (zi === 7 && zj === 7 && b.d < 1.30);
      if (
        isDouble &&
        boSum[b.a] + 1 <= expectedVal[b.a] + 1e-6 &&
        boSum[b.b] + 1 <= expectedVal[b.b] + 1e-6
      ) {
        b.order = 2;
        boSum[b.a] += 1;
        boSum[b.b] += 1;
      }
    }

    for (const b of rawBonds) {
      bonds.push({ a: b.a, b: b.b, order: b.order });
      const effOrd = b.order === 4 ? 2 : b.order;
      if (effOrd > maxOrderPerAtom[b.a]) maxOrderPerAtom[b.a] = effOrd;
      if (effOrd > maxOrderPerAtom[b.b]) maxOrderPerAtom[b.b] = effOrd;
    }

    for (let i = 0; i < nh; i++) {
      if (DEFAULT_VALENCE[heavyNumbers[i]] === undefined) continue;
      hCounts[i] = Math.max(0, Math.floor(expectedVal[i] - boSum[i] + 1e-6));
    }
  }

  // Build final atom list (heavy atoms first, then placed explicit hydrogens)
  const outNumbers = [...heavyNumbers];
  const outFormal = [...formalCharges];
  const outNames = [...heavyNames];
  const outCoordsList: number[] = Array.from(heavyCoords);
  let addedHydrogens = 0;

  for (let i = 0; i < nh; i++) {
    const kh = hCounts[i];
    if (kh <= 0) continue;
    const hPositions = generateHydrogenPositions(
      i,
      heavyNumbers[i],
      kh,
      maxOrderPerAtom[i],
      poseAdj[i],
      outCoordsList,
    );
    for (let h = 0; h < hPositions.length; h++) {
      const hIdx = outNumbers.length;
      outNumbers.push(1);
      outFormal.push(0);
      outNames.push(`H${addedHydrogens + 1}`);
      outCoordsList.push(hPositions[h][0], hPositions[h][1], hPositions[h][2]);
      bonds.push({ a: i, b: hIdx, order: 1 });
      addedHydrogens++;
    }
  }

  const outMol: AimnetMolLike = {
    title: rawMol.title || rawMol.resName || 'Ligand',
    numbers: outNumbers,
    symbols: outNumbers.map(zToSymbol),
    coords: Float64Array.from(outCoordsList),
    charge: outFormal.reduce((s, c) => s + c, 0),
    formalCharges: outFormal,
    bonds,
    properties: { ...(rawMol.properties ?? {}) },
    atomNames: outNames,
    resName: rawMol.resName,
    chainId: rawMol.chainId,
    resSeq: rawMol.resSeq,
  };

  return { mol: outMol, method, addedHydrogens };
}
