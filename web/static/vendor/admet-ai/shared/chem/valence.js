/**
 * RDKit's valence model (Code/GraphMol/Atom.cpp, RDKit 2025.9.5).
 *
 * `calculateExplicitValence` and `calculateImplicitValence` are ported branch
 * for branch, including the aromatic clamp ("if we're within 1.5 of an allowed
 * valence, take it"), Greg's +0.1 rounding trick, and the hypervalent-anion
 * exception for P/S/As/Se.
 */

import { defaultValence, effectiveAtomicNum, valenceList } from "./elements.js";

export class ValenceError extends Error {
  constructor(message, atomIndex) {
    super(message);
    this.name = "ValenceError";
    this.atomIndex = atomIndex;
  }
}

/**
 * Bond::getValenceContrib: the bond's order as seen from one of its atoms.
 * A dative bond contributes nothing to the atom it points away from.
 */
export const valenceContrib = (bond, atomIndex) =>
  (bond.dative && atomIndex === bond.begin ? 0 : bond.order);

/** Atom.cpp isAromaticAtom: the atom, or any bond on it, is flagged aromatic. */
export function isAromaticAtom(mol, index) {
  if (mol.atoms[index].isAromatic) return true;
  for (const b of mol.atomBonds[index]) {
    if (mol.bonds[b].isAromatic || mol.bonds[b].order === 1.5) return true;
  }
  return false;
}

/** Atom.cpp canBeHypervalent. */
const canBeHypervalent = (z, effZ) =>
  (effZ > 16 && (z === 15 || z === 16)) || (effZ > 34 && (z === 33 || z === 34));

export function calculateExplicitValence(mol, index, strict = true) {
  const atom = mol.atoms[index];
  let accum = 0;
  for (const b of mol.atomBonds[index]) accum += valenceContrib(mol.bonds[b], index);
  accum += atom.numExplicitHs;

  const ovalens = valenceList(atom.z);
  let effZ = atom.z;
  if (ovalens.length > 1 || ovalens[0] !== -1) effZ = effectiveAtomicNum(atom.z, atom.charge);
  const dv = defaultValence(effZ);
  const valens = valenceList(effZ);

  if (accum > dv && isAromaticAtom(mol, index)) {
    // An aromatic atom above its default valence takes no hydrogen; pull accum
    // down to the largest allowed valence not above it, when that is close.
    let pval = dv;
    for (const val of valens) {
      if (val === -1 || val > accum) break;
      pval = val;
    }
    if (accum - pval <= 1.5) accum = pval;
  }
  // A bond-order sum of x.5 should round UP (2.5 -> 3), so nudge before rounding.
  accum += 0.1;
  const res = Math.round(accum);

  if (strict) {
    let maxValence = valens[valens.length - 1];
    let offset = 0;
    if (canBeHypervalent(atom.z, effZ)) {
      maxValence = ovalens[ovalens.length - 1];
      offset -= atom.charge;
    }
    if (atom.z === 1 && atom.charge === -1) maxValence = 2;
    if (maxValence >= 0 && ovalens[ovalens.length - 1] >= 0 && res + offset > maxValence) {
      throw new ValenceError(
        `Explicit valence for atom # ${index} ${atom.symbol}, ${res}, is greater than permitted`,
        index,
      );
    }
  }
  return res;
}

export function calculateImplicitValence(mol, index, strict = true) {
  const atom = mol.atoms[index];
  if (atom.noImplicit) return 0;
  if (atom.z === 0) return 0;
  const explicitValence = atom.explicitValence;
  const numRadicalElectrons = atom.numRadicalElectrons ?? 0;

  if (explicitValence === 0 && numRadicalElectrons === 0 && atom.z === 1) {
    if (atom.charge === 1 || atom.charge === -1) return 0;
    if (atom.charge === 0) return 1;
    if (strict) throw new ValenceError(`Unreasonable formal charge on atom # ${index}.`, index);
    return 0;
  }

  let explicitPlusRadV = explicitValence + numRadicalElectrons;
  const ovalens = valenceList(atom.z);
  let effZ = atom.z;
  if (ovalens.length > 1 || ovalens[0] !== -1) effZ = effectiveAtomicNum(atom.z, atom.charge);
  if (effZ === 0) return 0;
  const dv = defaultValence(effZ);
  if (dv === -1) return 0;

  if (canBeHypervalent(atom.z, effZ)) {
    effZ = atom.z;
    explicitPlusRadV -= atom.charge;
  }
  const valens = valenceList(effZ);

  if (isAromaticAtom(mol, index)) {
    if (explicitPlusRadV <= dv) return dv - explicitPlusRadV;
    let satisfied = false;
    for (const v of valens) {
      if (v <= 0) break;
      if (explicitPlusRadV === v) { satisfied = true; break; }
    }
    if (!satisfied && strict) {
      throw new ValenceError(
        `Explicit valence for aromatic atom # ${index} not equal to any accepted valence`,
        index,
      );
    }
    return 0;
  }
  for (const v of valens) {
    if (v < 0) break;
    if (explicitPlusRadV <= v) return v - explicitPlusRadV;
  }
  if (strict && valens[valens.length - 1] !== -1 && ovalens[ovalens.length - 1] > 0) {
    throw new ValenceError(
      `Explicit valence for atom # ${index} ${atom.symbol} greater than permitted`,
      index,
    );
  }
  return 0;
}

/** MolOps::updatePropertyCache: recompute explicit then implicit valence. */
export function updatePropertyCache(mol, strict = true) {
  for (let i = 0; i < mol.atoms.length; i += 1) {
    mol.atoms[i].explicitValence = calculateExplicitValence(mol, i, strict);
  }
  for (let i = 0; i < mol.atoms.length; i += 1) {
    mol.atoms[i].numImplicitHs = calculateImplicitValence(mol, i, strict);
  }
}

export const totalNumHs = (atom) => atom.numExplicitHs + atom.numImplicitHs;
export const totalValence = (atom) => atom.explicitValence + atom.numImplicitHs;
export const totalDegree = (mol, index) =>
  mol.atomBonds[index].length + totalNumHs(mol.atoms[index]);
