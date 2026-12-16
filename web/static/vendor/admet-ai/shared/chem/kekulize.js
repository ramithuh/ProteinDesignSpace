/**
 * RDKit's kekulization (Code/GraphMol/Kekulize.cpp, RDKit 2025.9.5).
 *
 * Aromatic bonds in each fused ring system are first set SINGLE, the atoms that
 * can still take a double bond are marked (`markDbondCands`), and a perfect
 * matching over those candidates assigns the doubles. Run before aromaticity
 * perception, exactly as `sanitizeMol` does.
 */

import { defaultValence, isEarlyAtom, valenceList } from "./elements.js";
import { isAromaticAtom, totalNumHs, totalValence, valenceContrib } from "./valence.js";

export class KekulizeError extends Error {
  constructor(message) {
    super(message);
    this.name = "KekulizeError";
  }
}

/** Fused groups of rings: rings sharing at least one bond end up together. */
function fusedRingSystems(atomRings, bondRings, bondCount) {
  const parent = atomRings.map((_, i) => i);
  const find = (x) => (parent[x] === x ? x : (parent[x] = find(parent[x])));
  const union = (a, b) => { parent[find(a)] = find(b); };
  const owners = Array.from({ length: bondCount }, () => []);
  bondRings.forEach((ring, r) => ring.forEach((b) => owners[b].push(r)));
  for (const list of owners) for (let k = 1; k < list.length; k += 1) union(list[0], list[k]);
  const groups = new Map();
  atomRings.forEach((_, r) => {
    const key = find(r);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  });
  return [...groups.values()];
}

function markDbondCands(mol, allAtoms, ringIdsByAtom, numAtomRings, isRingNotCand) {
  const dBndCands = new Set();
  const inAllAtoms = new Set(allAtoms);
  const makeSingle = [];
  const hasAromatic = allAtoms.some((i) => !mol.atoms[i].z || isAromaticAtom(mol, i));
  if (!hasAromatic) return { dBndCands, makeSingle, skip: true };

  for (const index of allAtoms) {
    const atom = mol.atoms[index];
    if (atom.z && !isAromaticAtom(mol, index)) continue;
    let sbo = 0;
    let nToIgnore = 0;
    for (const b of mol.atomBonds[index]) {
      const bond = mol.bonds[b];
      if (bond.isAromatic && (bond.order === 1 || bond.order === 2 || bond.order === 1.5)) {
        sbo += 1;
        makeSingle.push(b);
      } else {
        const contrib = Math.round(valenceContrib(bond, index));
        sbo += contrib;
        if (!contrib) nToIgnore += 1;
      }
    }
    if (!atom.z) continue;   // dummy atoms are not produced by this port's parser

    sbo += totalNumHs(atom);
    let dv = defaultValence(atom.z);
    let chrg = atom.charge;
    if (isEarlyAtom(atom.z)) chrg = -chrg;
    if (atom.z === 6 && chrg > 0) chrg = -chrg;
    dv += chrg;
    const tbo = totalValence(atom);
    const nRadicals = atom.numRadicalElectrons ?? 0;
    const degree = mol.atomBonds[index].length + atom.numImplicitHs - nToIgnore;
    const valList = valenceList(atom.z);
    let vi = 1;
    while (tbo > dv && vi < valList.length && valList[vi] > 0) {
      dv = valList[vi] + chrg;
      vi += 1;
    }
    // Aromatic N-oxides (O=n1ccccc1) only reach here with cleanup disabled.
    if (tbo === 5 && sbo === 4 && dv === 3 && degree === 3 && nRadicals === 0
      && chrg === 0 && totalNumHs(atom) === 0
      && (atom.z === 7 || atom.z === 15 || atom.z === 33)) dv = 5;
    if (degree + nRadicals >= dv) continue;
    if (dv === sbo + 1 + nRadicals) dBndCands.add(index);
    else if (!nRadicals && atom.noImplicit && dv === sbo + 2) dBndCands.add(index);
  }
  void ringIdsByAtom; void numAtomRings; void isRingNotCand;
  return { dBndCands, makeSingle, skip: false };
}

/** Backtracking perfect matching over the candidate atoms of one fused system. */
function matchDoubleBonds(mol, candidates, systemBonds) {
  const neighbours = new Map();
  for (const a of candidates) neighbours.set(a, []);
  for (const b of systemBonds) {
    const { begin, end } = mol.bonds[b];
    if (candidates.has(begin) && candidates.has(end)) {
      neighbours.get(begin).push({ atom: end, bond: b });
      neighbours.get(end).push({ atom: begin, bond: b });
    }
  }
  const matched = new Set();
  const chosen = [];
  const order = [...candidates].sort(
    (a, b) => neighbours.get(a).length - neighbours.get(b).length || a - b,
  );
  const solve = (k) => {
    while (k < order.length && matched.has(order[k])) k += 1;
    if (k === order.length) return true;
    const atom = order[k];
    for (const { atom: other, bond } of neighbours.get(atom)) {
      if (matched.has(other)) continue;
      matched.add(atom);
      matched.add(other);
      chosen.push(bond);
      if (solve(k + 1)) return true;
      chosen.pop();
      matched.delete(atom);
      matched.delete(other);
    }
    return false;
  };
  if (!solve(0)) return null;
  return chosen;
}

/**
 * MolOps::Kekulize. Mutates `mol` in place: aromatic bond orders become 1 or 2
 * and (when `markAtomsBonds`) the aromatic flags on the system are cleared.
 */
export function kekulize(mol, rings, markAtomsBonds = true) {
  const { atomRings, bondRings } = rings;
  const groups = fusedRingSystems(atomRings, bondRings, mol.bonds.length);
  for (const group of groups) {
    const atomSet = new Set();
    const bondSet = new Set();
    for (const r of group) {
      for (const a of atomRings[r]) atomSet.add(a);
      for (const b of bondRings[r]) bondSet.add(b);
    }
    const allAtoms = [...atomSet].sort((a, b) => a - b);
    const { dBndCands, makeSingle, skip } = markDbondCands(mol, allAtoms);
    if (skip) continue;
    for (const b of makeSingle) mol.bonds[b].order = 1;
    // Aromatic bonds reaching outside the ring system (exocyclic `:`) belong to
    // the matching too; collect every aromatic-flagged bond on these atoms.
    const systemBonds = new Set(bondSet);
    for (const a of allAtoms) {
      for (const b of mol.atomBonds[a]) if (mol.bonds[b].isAromatic) systemBonds.add(b);
    }
    const chosen = matchDoubleBonds(mol, dBndCands, systemBonds);
    if (chosen === null) {
      const symbols = allAtoms.map((i) => `${mol.atoms[i].symbol}${i}`).join(", ");
      throw new KekulizeError(`Can't kekulize mol: aromatic ring system (${symbols})`);
    }
    for (const b of chosen) mol.bonds[b].order = 2;
    if (markAtomsBonds) {
      for (const a of allAtoms) mol.atoms[a].isAromatic = false;
      for (const b of systemBonds) mol.bonds[b].isAromatic = false;
    }
  }
  // Any aromatic bond outside every ring is unkekulizable.
  for (const bond of mol.bonds) {
    if (bond.order === 1.5) {
      throw new KekulizeError("Can't kekulize mol: aromatic bond outside any ring");
    }
  }
}
