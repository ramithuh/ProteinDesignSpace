// C-alpha PDB writer.
//
//   'standard' (default)  ' CA ' in the standard columns, chains A, B, ..., residue numbers
//                         restarting at 1 in each chain, a TER record after every chain.
//   'upstream'            byte-for-byte what IDPFold2's to_pdb_simple (monomer) and to_pdb
//                         (multimer) write. It exists for parity tests.

import { RESTYPES } from './sequence.js';

const THREE = {
  A: 'ALA', R: 'ARG', N: 'ASN', D: 'ASP', C: 'CYS', Q: 'GLN', E: 'GLU', G: 'GLY', H: 'HIS', I: 'ILE',
  L: 'LEU', K: 'LYS', M: 'MET', F: 'PHE', P: 'PRO', S: 'SER', T: 'THR', W: 'TRP', Y: 'TYR', V: 'VAL',
};
const RESNAMES = [...RESTYPES].map((c) => THREE[c]);

const LOWER = 'abcdefghijklmnopqrstuvwxyz';
const UPPER = LOWER.toUpperCase();
const DIGITS = '0123456789';
// Upstream indexes ascii_letters + digits + ' ' with the 1-based chain number, so chain 1 is 'b'.
const UPSTREAM_CHAIN_IDS = `${LOWER}${UPPER}${DIGITS} `;
const STANDARD_CHAIN_IDS = `${UPPER}${LOWER}${DIGITS}`;

/**
 * Python's f'{x:.3f}': correctly rounded with exact ties to even, and a kept sign on negative
 * zero and on negatives that round to zero. toFixed is exact too, but rounds ties away from zero
 * and prints -0 as '0.000'.
 */
export function formatFixed3(x) {
  if (!Number.isFinite(x)) throw new RangeError(`cannot format coordinate ${x}`);
  const negative = x < 0 || Object.is(x, -0);
  const a = Math.abs(x);
  // a is a tie exactly when a = n / 2000 with n odd. Such an n / 2000 is a binary fraction only
  // when 125 divides n, and then n / 2000 = (n / 125) / 16 is computed without rounding.
  const twice = Math.round(a * 2000);
  let digits;
  if (twice < 2 ** 52 && twice % 2 === 1 && twice % 125 === 0 && twice / 125 / 16 === a && ((twice - 1) / 2) % 2 === 0) {
    const k = (twice - 1) / 2; // the even neighbour
    digits = `${Math.floor(k / 1000)}.${String(k % 1000).padStart(3, '0')}`;
  } else {
    digits = a.toFixed(3);
  }
  return negative ? `-${digits}` : digits;
}

const coord = (x) => formatFixed3(x).padStart(8);

function upstreamAtom(i, resname, chainId, resSeq, xyz, o) {
  return `ATOM  ${String(i + 1).padStart(5)} CA   ${resname.padStart(3)} ${chainId}${String(resSeq).padStart(4)}    ` +
    `${coord(xyz[o])}${coord(xyz[o + 1])}${coord(xyz[o + 2])}  1.00  0.00           ${' C'}\n`;
}

function upstreamPdb(xyz, aa, chain, multimer, model) {
  const L = aa.length;
  let out = `MODEL ${model}\n`;
  for (let i = 0; i < L; i++) {
    const resname = RESNAMES[aa[i]];
    const chainId = multimer ? UPSTREAM_CHAIN_IDS[chain[i]] : 'A';
    if (chainId === undefined) throw new RangeError(`chain ${chain[i]} has no upstream chain letter`);
    out += upstreamAtom(i, resname, chainId, i + 1, xyz, 3 * i);
    if (multimer && (i === L - 1 || chain[i + 1] !== chain[i])) {
      out += `TER   ${String(i + 2).padStart(5)}      ${resname.padStart(3)} ${chainId}${String(i + 2).padStart(4)}\n`;
    }
  }
  return `${out}ENDMDL\nEND\n`;
}

function standardPdb(xyz, aa, chain, model) {
  const L = aa.length;
  let out = model == null ? '' : `MODEL     ${String(model).padStart(4)}\n`;
  let serial = 1;
  let resSeq = 0;
  let chainNo = 0;
  for (let i = 0; i < L; i++) {
    if (i === 0 || chain[i] !== chain[i - 1]) {
      chainNo += 1;
      resSeq = 0;
    }
    resSeq += 1;
    const chainId = STANDARD_CHAIN_IDS[chainNo - 1];
    if (chainId === undefined) throw new RangeError('more than 62 chains cannot be written as PDB');
    if (serial > 99999 || resSeq > 9999) throw new RangeError('structure too large for the PDB format');
    const resname = RESNAMES[aa[i]];
    const o = 3 * i;
    out += `ATOM  ${String(serial).padStart(5)}  CA  ${resname} ${chainId}${String(resSeq).padStart(4)}    ` +
      `${coord(xyz[o])}${coord(xyz[o + 1])}${coord(xyz[o + 2])}  1.00  0.00           C  \n`;
    serial += 1;
    if (i === L - 1 || chain[i + 1] !== chain[i]) {
      out += `TER   ${String(serial).padStart(5)}      ${resname} ${chainId}${String(resSeq).padStart(4)}\n`;
      serial += 1;
    }
  }
  return `${out}${model == null ? '' : 'ENDMDL\n'}END\n`;
}

/**
 * Writes a C-alpha trace.
 *
 * @param coords  [L, 3] flat array in ANGSTROM (model output in nm times 10)
 * @param seq     { aa, chain, multimer } as returned by parseSequence
 * @param options mode: 'standard' | 'upstream'; model: MODEL serial ('upstream' defaults to 1,
 *                'standard' writes no MODEL record unless one is given)
 */
export function toPdb(coords, seq, { mode = 'standard', model } = {}) {
  const { aa, chain } = seq;
  if (coords.length !== 3 * aa.length) {
    throw new Error(`toPdb: ${coords.length} coordinates for ${aa.length} residues`);
  }
  for (let i = 0; i < aa.length; i++) {
    if (!(aa[i] >= 0 && aa[i] < 20)) throw new RangeError(`toPdb: residue type ${aa[i]} at ${i}`);
  }
  if (mode === 'upstream') return upstreamPdb(coords, aa, chain, Boolean(seq.multimer), model ?? 1);
  if (mode === 'standard') return standardPdb(coords, aa, chain, model);
  throw new Error(`toPdb: unknown mode '${mode}'`);
}

/** nm to angstrom in float32, as upstream does (`pred * 10`) before formatting. */
export function nmToAngstrom(nm) {
  const out = new Float32Array(nm.length);
  for (let i = 0; i < nm.length; i++) out[i] = Math.fround(nm[i]) * 10;
  return out;
}
