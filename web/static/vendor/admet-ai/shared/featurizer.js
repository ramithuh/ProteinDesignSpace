/**
 * Chemprop v2's `SimpleMoleculeMolGraphFeaturizer` in pure JS.
 *
 * Atom features are `MultiHotAtomFeaturizer.v2` (72 dims) and bond features are
 * `MultiHotBondFeaturizer` (14 dims) -- the exact pair ADMET-AI's checkpoints
 * were trained with (`W_i` is 300 x 86 = 300 x (72 + 14)).
 *
 * Atom layout, each block carrying one trailing "unknown" slot:
 *   [ 0, 38)  atomic number, choices 1..36 then 53
 *   [38, 45)  total degree, choices 0..5
 *   [45, 51)  formal charge, choices -1, -2, +1, +2, 0   (that order)
 *   [51, 56)  chiral tag, choices 0..3
 *   [56, 62)  total number of hydrogens, choices 0..4
 *   [62, 70)  hybridization, choices S, SP, SP2, SP2D, SP3, SP3D, SP3D2
 *   [70, 71)  aromaticity (not one-hot, no unknown slot)
 *   [71, 72)  0.01 * atomic mass
 *
 * Bond layout (14 dims):
 *   [0]       null-bond flag
 *   [1, 5)    bond type, choices SINGLE, DOUBLE, TRIPLE, AROMATIC
 *   [5]       conjugated
 *   [6]       in ring
 *   [7, 14)   stereo, choices 0..5 then unknown
 * Note the upstream quirk this reproduces exactly: an unrecognised bond type
 * writes a 1 into index 5, which the conjugation flag then overwrites.
 */

import { molFromSmiles } from "./chem/molecule.js";
import { atomMass } from "./chem/elements.js";

export const ATOM_FDIM = 72;
export const BOND_FDIM = 14;

const ATOMIC_NUMS = [...Array.from({ length: 36 }, (_, i) => i + 1), 53];
const ATOMIC_NUM_INDEX = new Map(ATOMIC_NUMS.map((z, i) => [z, i]));
const FORMAL_CHARGES = [-1, -2, 1, 2, 0];
const FORMAL_CHARGE_INDEX = new Map(FORMAL_CHARGES.map((c, i) => [c, i]));
// RDKit HybridizationType values in Chemprop's v2 order.
const HYBRIDIZATIONS = [1, 2, 3, 5, 4, 6, 7];
const HYBRIDIZATION_INDEX = new Map(HYBRIDIZATIONS.map((h, i) => [h, i]));

const ATOM_OFFSETS = { num: 0, degree: 38, charge: 45, chiral: 51, hs: 56, hyb: 62,
  aromatic: 70, mass: 71 };

/** One atom's 72 features, written into `out` at `base`. */
export function featurizeAtom(atom, totalDegreeValue, totalHs, out, base) {
  const num = ATOMIC_NUM_INDEX.get(atom.z);
  out[base + ATOM_OFFSETS.num + (num === undefined ? ATOMIC_NUMS.length : num)] = 1;
  out[base + ATOM_OFFSETS.degree + (totalDegreeValue >= 0 && totalDegreeValue <= 5 ? totalDegreeValue : 6)] = 1;
  const charge = FORMAL_CHARGE_INDEX.get(atom.charge);
  out[base + ATOM_OFFSETS.charge + (charge === undefined ? FORMAL_CHARGES.length : charge)] = 1;
  out[base + ATOM_OFFSETS.chiral + (atom.chiralTag >= 0 && atom.chiralTag <= 3 ? atom.chiralTag : 4)] = 1;
  out[base + ATOM_OFFSETS.hs + (totalHs >= 0 && totalHs <= 4 ? totalHs : 5)] = 1;
  const hyb = HYBRIDIZATION_INDEX.get(atom.hybridization);
  out[base + ATOM_OFFSETS.hyb + (hyb === undefined ? HYBRIDIZATIONS.length : hyb)] = 1;
  out[base + ATOM_OFFSETS.aromatic] = atom.isAromatic ? 1 : 0;
  out[base + ATOM_OFFSETS.mass] = 0.01 * atomMass(atom.z, atom.isotope);
}

/** One bond's 14 features, written into `out` at `base`. */
export function featurizeBond(bond, out, base) {
  // bond_types = [SINGLE, DOUBLE, TRIPLE, AROMATIC]; anything else is "unknown",
  // which upstream writes at index 5 before the conjugation flag overwrites it.
  const order = bond.order;
  const btBit = bond.dative ? 4
    : order === 1 ? 0 : order === 2 ? 1 : order === 3 ? 2 : order === 1.5 ? 3 : 4;
  out[base + 1 + btBit] = 1;
  out[base + 5] = bond.isConjugated ? 1 : 0;
  out[base + 6] = bond.inRing ? 1 : 0;
  const stereo = bond.stereo;
  out[base + 7 + (stereo >= 0 && stereo <= 5 ? stereo : 6)] = 1;
}

/**
 * Featurize one SMILES into a Chemprop `MolGraph`.
 *
 * @returns {{numAtoms, numBonds, V: Float32Array, E: Float32Array,
 *            edgeSrc: Int32Array, edgeDst: Int32Array, revEdgeIndex: Int32Array}}
 *   `V` is `max(numAtoms, 1) x 72` -- upstream emits a single zero row for a
 *   molecule with no atoms -- and `E` is `2 * numBonds x 14`.
 */
export function featurizeMolecule(smiles) {
  const mol = molFromSmiles(smiles);
  const numAtoms = mol.atoms.length;
  const numBonds = mol.bonds.length;
  const rows = numAtoms === 0 ? 1 : numAtoms;
  const V = new Float32Array(rows * ATOM_FDIM);
  for (let i = 0; i < numAtoms; i += 1) {
    const atom = mol.atoms[i];
    const hs = atom.numExplicitHs + atom.numImplicitHs;
    featurizeAtom(atom, mol.atomBonds[i].length + hs, hs, V, i * ATOM_FDIM);
  }
  const E = new Float32Array(2 * numBonds * BOND_FDIM);
  const edgeSrc = new Int32Array(2 * numBonds);
  const edgeDst = new Int32Array(2 * numBonds);
  const revEdgeIndex = new Int32Array(2 * numBonds);
  for (let k = 0; k < numBonds; k += 1) {
    const bond = mol.bonds[k];
    featurizeBond(bond, E, 2 * k * BOND_FDIM);
    featurizeBond(bond, E, (2 * k + 1) * BOND_FDIM);
    edgeSrc[2 * k] = bond.begin;
    edgeDst[2 * k] = bond.end;
    edgeSrc[2 * k + 1] = bond.end;
    edgeDst[2 * k + 1] = bond.begin;
    revEdgeIndex[2 * k] = 2 * k + 1;
    revEdgeIndex[2 * k + 1] = 2 * k;
  }
  return { smiles, mol, numAtoms, numBonds, V, E, edgeSrc, edgeDst, revEdgeIndex };
}

/**
 * Batch molecules the way chemprop's `BatchMolGraph` does: concatenate the atom
 * and bond feature blocks, offset every edge index by the running atom count and
 * every reverse index by the running edge count, and label each atom row with
 * its parent molecule.
 */
export function batchMolecules(smilesList) {
  if (!Array.isArray(smilesList) || smilesList.length === 0) {
    throw new TypeError("batchMolecules requires a non-empty array of SMILES");
  }
  const graphs = smilesList.map((s) => featurizeMolecule(s));
  let totalRows = 0;
  let totalEdges = 0;
  for (const g of graphs) {
    totalRows += g.numAtoms === 0 ? 1 : g.numAtoms;
    totalEdges += 2 * g.numBonds;
  }
  const V = new Float32Array(totalRows * ATOM_FDIM);
  const E = new Float32Array(totalEdges * BOND_FDIM);
  const edgeSrc = new Int32Array(totalEdges);
  const edgeDst = new Int32Array(totalEdges);
  const revEdgeIndex = new Int32Array(totalEdges);
  const batch = new Int32Array(totalRows);
  const atomOffsets = new Int32Array(graphs.length);
  const atomCounts = new Int32Array(graphs.length);
  let rowBase = 0;
  let edgeBase = 0;
  graphs.forEach((g, i) => {
    const rows = g.numAtoms === 0 ? 1 : g.numAtoms;
    atomOffsets[i] = rowBase;
    atomCounts[i] = rows;
    V.set(g.V, rowBase * ATOM_FDIM);
    E.set(g.E, edgeBase * BOND_FDIM);
    for (let k = 0; k < g.edgeSrc.length; k += 1) {
      edgeSrc[edgeBase + k] = g.edgeSrc[k] + rowBase;
      edgeDst[edgeBase + k] = g.edgeDst[k] + rowBase;
      revEdgeIndex[edgeBase + k] = g.revEdgeIndex[k] + edgeBase;
    }
    for (let k = 0; k < rows; k += 1) batch[rowBase + k] = i;
    rowBase += rows;
    edgeBase += g.edgeSrc.length;
  });
  return { graphs, numMolecules: graphs.length, numRows: totalRows, numEdges: totalEdges,
    V, E, edgeSrc, edgeDst, revEdgeIndex, batch, atomOffsets, atomCounts };
}
