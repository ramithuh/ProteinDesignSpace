/**
 * RDKit's conjugation and hybridization perception
 * (Code/GraphMol/ConjugHybrid.cpp, RDKit 2025.9.5), ported branch for branch.
 *
 * `setConjugation` seeds every bond from its aromatic flag then grows
 * conjugation through atoms that are candidates; `setHybridization` counts
 * bonds-plus-lone-pairs and maps the total onto S / SP / SP2 / SP3 / SP3D /
 * SP3D2, including the Issue276 step down to SP2 for a conjugated atom of
 * degree <= 3 and the chiral-tag shortcut.
 */

import { outerElectrons, valenceList } from "./elements.js";
import { totalDegree, totalNumHs, totalValence, valenceContrib } from "./valence.js";
import { countAtomElec } from "./aromaticity.js";

export const HYBRIDIZATION = {
  UNSPECIFIED: 0, S: 1, SP: 2, SP2: 3, SP3: 4, SP2D: 5, SP3D: 6, SP3D2: 7, OTHER: 8,
};
/** The names RDKit's `str(atom.GetHybridization())` prints. */
export const HYBRIDIZATION_NAMES = [
  "UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP2D", "SP3D", "SP3D2", "OTHER",
];

function isAtomConjugCand(mol, index, bondRingCount) {
  const atom = mol.atoms[index];
  const vals = valenceList(atom.z);
  if (!atom.charge && vals[0] >= 0 && totalValence(atom) > vals[0]) return false;
  const nouter = outerElectrons(atom.z);
  return (
    (atom.z <= 10 || (nouter !== 5 && nouter !== 6)
      || (nouter === 6 && totalDegree(mol, index) < 2))
    && countAtomElec(mol, index, bondRingCount) > 0
  );
}

function markConjAtomBonds(mol, index, bondRingCount) {
  if (!isAtomConjugCand(mol, index, bondRingCount)) return;
  let sbo = mol.atomBonds[index].length + totalNumHs(mol.atoms[index]);
  if (sbo < 2 || sbo > 3) return;
  for (const b1 of mol.atomBonds[index]) {
    const bond1 = mol.bonds[b1];
    const other1 = bond1.begin === index ? bond1.end : bond1.begin;
    if (valenceContrib(bond1, index) < 1.5 || !isAtomConjugCand(mol, other1, bondRingCount)) continue;
    for (const b2 of mol.atomBonds[index]) {
      if (b1 === b2) continue;
      const bond2 = mol.bonds[b2];
      const other2 = bond2.begin === index ? bond2.end : bond2.begin;
      sbo = mol.atomBonds[other2].length + totalNumHs(mol.atoms[other2]);
      if (sbo > 3) continue;
      if (isAtomConjugCand(mol, other2, bondRingCount)) {
        bond1.isConjugated = true;
        bond2.isConjugated = true;
      }
    }
  }
}

/** MolOps::setConjugation. */
export function setConjugation(mol, bondRingCount) {
  for (const bond of mol.bonds) bond.isConjugated = bond.isAromatic;
  for (let i = 0; i < mol.atoms.length; i += 1) markConjAtomBonds(mol, i, bondRingCount);
}

const atomHasConjugatedBond = (mol, index) =>
  mol.atomBonds[index].some((b) => mol.bonds[b].isConjugated);

/** ConjugHybrid.cpp numBondsPlusLonePairs. */
function numBondsPlusLonePairs(mol, index) {
  const atom = mol.atoms[index];
  let deg = totalDegree(mol, index);
  for (const b of mol.atomBonds[index]) {
    const bond = mol.bonds[b];
    if (bond.order === 0 || (bond.dative && index !== bond.end)) deg -= 1;
  }
  if (atom.z <= 1) return deg;
  const nouter = outerElectrons(atom.z);
  const tv = totalValence(atom);
  const chg = atom.charge;
  const numFreeElectrons = nouter - (tv + chg);
  const numRadicals = atom.numRadicalElectrons ?? 0;
  if (tv + nouter - chg < 8) {
    return deg + Math.trunc((numFreeElectrons - numRadicals) / 2) + numRadicals;
  }
  return deg + Math.trunc(numFreeElectrons / 2);
}

/** MolOps::setHybridization. */
export function setHybridization(mol) {
  for (let i = 0; i < mol.atoms.length; i += 1) {
    const atom = mol.atoms[i];
    if (atom.z === 0) { atom.hybridization = HYBRIDIZATION.UNSPECIFIED; continue; }
    // A tetrahedral tag on a four-coordinate atom settles it immediately.
    if ((atom.chiralTag === 1 || atom.chiralTag === 2) && totalDegree(mol, i) === 4) {
      atom.hybridization = HYBRIDIZATION.SP3;
      continue;
    }
    const norbs = atom.z < 89 ? numBondsPlusLonePairs(mol, i) : totalDegree(mol, i);
    switch (norbs) {
      case 0:
      case 1: atom.hybridization = HYBRIDIZATION.S; break;
      case 2: atom.hybridization = HYBRIDIZATION.SP; break;
      case 3: atom.hybridization = HYBRIDIZATION.SP2; break;
      case 4:
        // Issue276: step down to SP2 for a conjugated atom, but not past degree 3.
        atom.hybridization = (totalDegree(mol, i) > 3 || !atomHasConjugatedBond(mol, i))
          ? HYBRIDIZATION.SP3 : HYBRIDIZATION.SP2;
        break;
      case 5: atom.hybridization = HYBRIDIZATION.SP3D; break;
      case 6: atom.hybridization = HYBRIDIZATION.SP3D2; break;
      default: atom.hybridization = HYBRIDIZATION.UNSPECIFIED;
    }
  }
}
