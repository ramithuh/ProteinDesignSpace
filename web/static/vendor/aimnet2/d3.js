/**
 * DFT-D3(BJ) two-body dispersion energy and analytic gradient in float64.
 *
 * Follows what upstream AIMNet2 actually evaluates (the nvalchemiops `_dftd3` kernel),
 * which differs in several details from textbook D3 implementations:
 *
 *   - pairs within 15 angstrom, switched off between 12 and 15 angstrom with the quintic
 *     S5 switch  sw(t) = 1 - (10 t^3 - 15 t^4 + 6 t^5),  t = (r - r_on) / (r_off - r_on)
 *     (`smoothing` = 0.2 is the switched fraction of the cutoff);
 *   - coordination numbers  CN_i = sum_j 1 / (1 + exp(-16 ((Rcov_i + Rcov_j) / r - 1)))
 *     over the same pair list, with NO `cnmax` clamp;
 *   - C6 by Gaussian interpolation (k3 = -4) over the 5x5 reference grid, skipping
 *     zero references, with the exponent shifted by its maximum and terms below -12 dropped;
 *   - Becke-Johnson damping  r0 = a1 sqrt(3 r4r2_i r4r2_j) + a2,
 *     e_ij = -C6 (s6 / (r^6 + r0^6) + s8 * 3 r4r2_i r4r2_j / (r^8 + r0^8)) * sw.
 *
 * The gradient includes the full coordination-number chain rule. Internally everything
 * is in atomic units; inputs are angstrom, outputs eV and eV/angstrom.
 */
import { BOHR, D3_DEFAULTS, HARTREE } from "./constants.js";

const NREF = 5;
const K1 = 16.0;
const K3 = -4.0;
const EXP_FLOOR = -12.0;

/**
 * Wrap raw reference arrays into the table `computeD3` consumes.
 *
 * @param {object} raw
 * @param {ArrayLike<number>} raw.species atomic numbers, length S
 * @param {Float64Array} raw.c6ab shape (S, S, 5, 5, 3): [C6 ref, CN ref of first atom, CN ref of second atom]
 * @param {Float64Array} raw.rcov shape (S), bohr
 * @param {Float64Array} raw.r4r2 shape (S)
 */
export function makeD3Table({ species, c6ab, rcov, r4r2 }) {
  const S = species.length;
  if (c6ab.length !== S * S * NREF * NREF * 3 || rcov.length !== S || r4r2.length !== S) {
    throw new Error(`D3 table has inconsistent sizes for ${S} species`);
  }
  // The pair loop below visits each unordered pair once, which is only valid for a table
  // that is symmetric under exchange of the two atoms. Verify instead of assuming.
  const at = (i, j, a, b, k) => c6ab[(((i * S + j) * NREF + a) * NREF + b) * 3 + k];
  for (let i = 0; i < S; i++) {
    for (let j = 0; j < S; j++) {
      for (let a = 0; a < NREF; a++) {
        for (let b = 0; b < NREF; b++) {
          if (at(i, j, a, b, 0) !== at(j, i, b, a, 0) || at(i, j, a, b, 2) !== at(j, i, b, a, 1)) {
            throw new Error("D3 reference table is not symmetric under atom exchange");
          }
        }
      }
    }
  }
  // Compact list of non-zero references per species pair: [c6, cn_first, cn_second, ...].
  const refs = new Array(S * S);
  for (let i = 0; i < S; i++) {
    for (let j = 0; j < S; j++) {
      const list = [];
      for (let a = 0; a < NREF; a++) {
        for (let b = 0; b < NREF; b++) {
          const c6 = at(i, j, a, b, 0);
          if (c6 !== 0.0) list.push(c6, at(i, j, a, b, 1), at(i, j, a, b, 2));
        }
      }
      if (list.length === 0) throw new Error(`D3 table has no C6 reference for Z=${species[i]}, Z=${species[j]}`);
      refs[i * S + j] = Float64Array.from(list);
    }
  }
  const index = new Map();
  for (let i = 0; i < S; i++) index.set(Number(species[i]), i);
  return { species: Array.from(species, Number), nSpecies: S, index, refs, rcov: Float64Array.from(rcov), r4r2: Float64Array.from(r4r2) };
}

/**
 * DFT-D3(BJ) energy and forces.
 *
 * @param {object} args
 * @param {ArrayLike<number>} args.numbers atomic numbers, length N
 * @param {ArrayLike<number>} args.coords flat xyz in angstrom, length 3N
 * @param {object} args.table from `makeD3Table` (or `weights.d3`)
 * @param {object} [args.params] `{ s6, s8, a1, a2, cutoff, smoothing }`; defaults to wB97M-D3
 * @param {boolean} [args.forces=true]
 * @returns {{ energy: number, forces: Float64Array|null, gradient: Float64Array|null, cn: Float64Array }}
 *   energy in eV; forces = -gradient in eV/angstrom, flat (3N); `cn` are the coordination numbers.
 */
export function computeD3({ numbers, coords, table, params = {}, forces = true }) {
  const N = numbers.length;
  if (coords.length !== 3 * N) throw new Error(`computeD3: coords has ${coords.length} values, expected ${3 * N}`);
  const { s6, s8, a1, a2, cutoff, smoothing } = { ...D3_DEFAULTS, ...params };
  const S = table.nSpecies;
  const sp = new Int32Array(N);
  const x = new Float64Array(3 * N);
  for (let i = 0; i < N; i++) {
    const s = table.index.get(numbers[i]);
    if (s === undefined) throw new Error(`computeD3: no D3 parameters for atomic number ${numbers[i]} (atom ${i})`);
    sp[i] = s;
  }
  for (let k = 0; k < 3 * N; k++) {
    if (!Number.isFinite(coords[k])) throw new Error(`computeD3: non-finite coordinate at index ${k}`);
    x[k] = coords[k] / BOHR;
  }
  const rOff = cutoff / BOHR;
  const rOn = (cutoff * (1 - smoothing)) / BOHR;
  const rOff2 = rOff * rOff;

  // Pass 1: pair list and coordination numbers.
  const pi = [];
  const pj = [];
  const pr = [];
  const psg = [];
  const cn = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const xi = x[3 * i];
    const yi = x[3 * i + 1];
    const zi = x[3 * i + 2];
    const rci = table.rcov[sp[i]];
    for (let j = i + 1; j < N; j++) {
      const dx = x[3 * j] - xi;
      const dy = x[3 * j + 1] - yi;
      const dz = x[3 * j + 2] - zi;
      const r2 = dx * dx + dy * dy + dz * dz;
      if (!(r2 < rOff2)) continue;
      const r = Math.sqrt(r2);
      if (!(r < rOff)) continue;
      if (r === 0) throw new Error(`computeD3: atoms ${i} and ${j} coincide`);
      const sg = 1.0 / (1.0 + Math.exp(-K1 * ((rci + table.rcov[sp[j]]) / r - 1.0)));
      cn[i] += sg;
      cn[j] += sg;
      pi.push(i);
      pj.push(j);
      pr.push(r);
      psg.push(sg);
    }
  }

  // Pass 2: pair energies, radial derivatives and dE/dCN.
  const P = pi.length;
  let energy = 0.0;
  const dEdcn = new Float64Array(N);
  const dEdr = forces ? new Float64Array(P) : null;
  for (let p = 0; p < P; p++) {
    const i = pi[p];
    const j = pj[p];
    const r = pr[p];
    const ref = table.refs[sp[i] * S + sp[j]];
    const nref = ref.length;
    const cni = cn[i];
    const cnj = cn[j];
    let amax = -Infinity;
    for (let k = 0; k < nref; k += 3) {
      const di = cni - ref[k + 1];
      const dj = cnj - ref[k + 2];
      const arg = K3 * (di * di + dj * dj);
      if (arg > amax) amax = arg;
    }
    let w = 0.0;
    let zc = 0.0;
    let wi = 0.0;
    let zi = 0.0;
    let wj = 0.0;
    let zj = 0.0;
    for (let k = 0; k < nref; k += 3) {
      const di = cni - ref[k + 1];
      const dj = cnj - ref[k + 2];
      const arg = K3 * (di * di + dj * dj) - amax;
      if (arg < EXP_FLOOR) continue;
      const L = Math.exp(arg);
      const cL = ref[k] * L;
      w += L;
      zc += cL;
      wi += L * di;
      zi += cL * di;
      wj += L * dj;
      zj += cL * dj;
    }
    const c6 = zc / w;
    const dc6i = ((2.0 * K3) / w) * (zi - c6 * wi);
    const dc6j = ((2.0 * K3) / w) * (zj - c6 * wj);

    const rr = 3.0 * table.r4r2[sp[i]] * table.r4r2[sp[j]];
    const r0 = a1 * Math.sqrt(rr) + a2;
    const r2 = r * r;
    const r6 = r2 * r2 * r2;
    const r8 = r6 * r2;
    const r02 = r0 * r0;
    const r06 = r02 * r02 * r02;
    const den6 = r6 + r06;
    const den8 = r8 + r06 * r02;
    const D = s6 / den6 + (s8 * rr) / den8;
    let t = (r - rOn) / (rOff - rOn);
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    const t2 = t * t;
    const sw = 1.0 - t2 * t * (10.0 - 15.0 * t + 6.0 * t2);
    energy += -c6 * D * sw; // each unordered pair once == 0.5 * ordered sum
    dEdcn[i] += -D * sw * dc6i;
    dEdcn[j] += -D * sw * dc6j;
    if (forces) {
      const dD = (-6.0 * s6 * (r6 / r)) / (den6 * den6) - (8.0 * s8 * rr * (r8 / r)) / (den8 * den8);
      const dsw = (-t2 * (30.0 - 60.0 * t + 30.0 * t2)) / (rOff - rOn);
      dEdr[p] = -c6 * (dD * sw + D * dsw);
    }
  }

  let gradient = null;
  let f = null;
  if (forces) {
    gradient = new Float64Array(3 * N);
    const scale = HARTREE / BOHR;
    for (let p = 0; p < P; p++) {
      const i = pi[p];
      const j = pj[p];
      const r = pr[p];
      const sg = psg[p];
      const R = table.rcov[sp[i]] + table.rcov[sp[j]];
      const dsg = (-sg * (1.0 - sg) * K1 * R) / (r * r);
      const dE = ((dEdr[p] + (dEdcn[i] + dEdcn[j]) * dsg) * scale) / r;
      for (let c = 0; c < 3; c++) {
        const g = dE * (x[3 * i + c] - x[3 * j + c]);
        gradient[3 * i + c] += g;
        gradient[3 * j + c] -= g;
      }
    }
    f = new Float64Array(3 * N);
    for (let k = 0; k < 3 * N; k++) f[k] = -gradient[k];
  }
  return { energy: energy * HARTREE, forces: f, gradient, cn };
}
