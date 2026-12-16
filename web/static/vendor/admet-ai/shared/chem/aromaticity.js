/**
 * RDKit's default aromaticity model (Code/GraphMol/Aromaticity.cpp, 2025.9.5).
 *
 * `setAromaticity(mol, AROMATICITY_DEFAULT)` is
 * `aromaticityHelper(mol, symmSSSR, minRingSize=0, maxRingSize=0, includeFused=true)`:
 * classify every ring atom's electron-donor type, keep rings whose atoms are all
 * candidates, then walk each fused system applying Huckel's rule to every fused
 * subsystem of up to six rings. Only bonds appearing once across the aromatic
 * subsystem are marked -- the fusing bonds are not.
 */

import { defaultValence, moreElectroNegative, outerElectrons } from "./elements.js";
import { totalNumHs, totalValence, valenceContrib } from "./valence.js";

export const VACANT = 0;
export const ONE = 1;
export const TWO = 2;
export const ONE_OR_TWO = 3;
export const ANY = 4;
export const NONE = 5;

const MAX_FUSED_AROMATIC_RING_SIZE = 24;

/** MolOps::countAtomElec. */
export function countAtomElec(mol, index, bondRingCount) {
  const atom = mol.atoms[index];
  const dv = defaultValence(atom.z);
  if (dv <= 1) return -1;
  let degree = mol.atomBonds[index].length + totalNumHs(atom);
  for (const b of mol.atomBonds[index]) {
    if (!valenceContrib(mol.bonds[b], index)) degree -= 1;
  }
  if (degree > 3) return -1;
  let nlp = outerElectrons(atom.z) - dv;
  nlp = Math.max(nlp - atom.charge, 0);
  const nRadicals = atom.numRadicalElectrons ?? 0;
  let res = dv - degree + nlp - nRadicals;
  if (res > 1) {
    const unsaturations = atom.explicitValence - mol.atomBonds[index].length;
    if (unsaturations > 1) res = 1;
  }
  void bondRingCount;
  return res;
}

function incidentNonCyclicMultipleBond(mol, index, bondRingCount) {
  for (const b of mol.atomBonds[index]) {
    if (!bondRingCount[b] && valenceContrib(mol.bonds[b], index) >= 2.0) {
      const bond = mol.bonds[b];
      return bond.begin === index ? bond.end : bond.begin;
    }
  }
  return -1;
}

const incidentCyclicMultipleBond = (mol, index, bondRingCount) =>
  mol.atomBonds[index].some((b) => bondRingCount[b] && valenceContrib(mol.bonds[b], index) >= 2.0);

function incidentMultipleBond(mol, index) {
  const atom = mol.atoms[index];
  let deg = mol.atomBonds[index].length + atom.numExplicitHs;
  for (const b of mol.atomBonds[index]) {
    if (!Math.round(valenceContrib(mol.bonds[b], index))) deg -= 1;
  }
  return atom.explicitValence !== deg;
}

/** getAtomDonorTypeArom. */
export function atomDonorType(mol, index, bondRingCount) {
  const atom = mol.atoms[index];
  if (atom.z === 0) {
    return incidentCyclicMultipleBond(mol, index, bondRingCount) ? ONE : ANY;
  }
  let nelec = countAtomElec(mol, index, bondRingCount);
  if (nelec < 0) return NONE;
  if (nelec === 0) {
    if (incidentNonCyclicMultipleBond(mol, index, bondRingCount) >= 0) return VACANT;
    if (incidentCyclicMultipleBond(mol, index, bondRingCount)) return ONE;
    return NONE;
  }
  if (nelec === 1) {
    const who = incidentNonCyclicMultipleBond(mol, index, bondRingCount);
    if (who >= 0) {
      return moreElectroNegative(mol.atoms[who].z, atom.z) ? VACANT : ONE;
    }
    if (incidentMultipleBond(mol, index)) return ONE;
    if (atom.charge === 1) return VACANT;
    return NONE;
  }
  const who = incidentNonCyclicMultipleBond(mol, index, bondRingCount);
  if (who >= 0 && moreElectroNegative(mol.atoms[who].z, atom.z)) nelec -= 1;
  return nelec % 2 === 1 ? ONE : TWO;
}

/** isAtomCandForArom with the default-model flags. */
export function isAtomCandForArom(mol, index, edon) {
  const atom = mol.atoms[index];
  if (atom.z > 18 && atom.z !== 34 && atom.z !== 52) return false;
  if (edon === NONE) return false;
  const defVal = defaultValence(atom.z);
  if (defVal > 0 && totalValence(atom) > defaultValence(atom.z - atom.charge)) return false;
  if ((atom.numRadicalElectrons ?? 0) && (atom.z !== 6 || atom.charge)) return false;
  const unsaturations = atom.explicitValence - mol.atomBonds[index].length;
  if (unsaturations > 1) {
    let nMult = 0;
    for (const b of mol.atomBonds[index]) {
      const order = mol.bonds[b].order;
      if (order === 2 || order === 3) nMult += 1;
      if (nMult > 1) return false;
    }
  }
  return true;
}

const minMaxElecs = (dtype) => {
  switch (dtype) {
    case ANY:
    case ONE_OR_TWO: return [1, 2];
    case ONE: return [1, 1];
    case TWO: return [2, 2];
    default: return [0, 0];
  }
};

function applyHuckel(ring, edon) {
  let rlw = 0;
  let rup = 0;
  let anyCount = 0;
  for (const i of ring) {
    if (edon[i] === ANY) {
      anyCount += 1;
      if (anyCount > 1) return false;
    }
    const [lw, up] = minMaxElecs(edon[i]);
    rlw += lw;
    rup += up;
  }
  if (rup >= 6) {
    for (let rie = rlw; rie <= rup; rie += 1) if ((rie - 2) % 4 === 0) return true;
    return false;
  }
  return rup === 2;
}

/** RingUtils::makeRingNeighborMap(brings, maxSize=24, maxOverlapSize=1). */
function makeRingNeighborMap(bondRings, maxSize, maxOverlap) {
  const map = bondRings.map(() => []);
  for (let i = 0; i < bondRings.length; i += 1) {
    if (maxSize && bondRings[i].length > maxSize) continue;
    for (let j = i + 1; j < bondRings.length; j += 1) {
      if (maxSize && bondRings[j].length > maxSize) continue;
      const set = new Set(bondRings[j]);
      const shared = new Set(bondRings[i].filter((b) => set.has(b))).size;
      if (shared > 0 && (!maxOverlap || shared <= maxOverlap)) {
        map[i].push(j);
        map[j].push(i);
      }
    }
  }
  return map;
}

function pickFusedRings(start, map, done) {
  const fused = [];
  const stack = [start];
  done[start] = true;
  while (stack.length) {
    const curr = stack.shift();
    fused.push(curr);
    for (const n of map[curr]) if (!done[n]) { done[n] = true; stack.push(n); }
  }
  return fused;
}

function checkFused(rids, map) {
  const done = map.map((_, r) => !rids.includes(r));
  return pickFusedRings(rids[0], map, done).length === rids.length;
}

/** The C++ nextCombination: advance `comb` in place, or return -1 when done. */
function nextCombination(comb, tot) {
  const nelem = comb.length;
  let celem = nelem - 1;
  while (comb[celem] === tot - nelem + celem) {
    celem -= 1;
    if (celem < 0) return -1;
  }
  comb[celem] += 1;
  for (let i = celem + 1; i < nelem; i += 1) comb[i] = comb[i - 1] + 1;
  return celem;
}

function markAtomsBondsArom(mol, bondRings, ringIds, doneBonds) {
  const counts = new Map();
  for (const r of ringIds) for (const b of bondRings[r]) counts.set(b, (counts.get(b) ?? 0) + 1);
  for (const [b, count] of counts) {
    if (count !== 1) continue;
    const bond = mol.bonds[b];
    bond.isAromatic = true;
    if (bond.order === 1 || bond.order === 2) {
      bond.order = 1.5;
      mol.atoms[bond.begin].isAromatic = true;
      mol.atoms[bond.end].isAromatic = true;
    }
    doneBonds.add(b);
  }
}

function applyHuckelToFused(mol, atomRings, bondRings, fused, edon, map, maxFused) {
  const nrings = fused.length;
  const fusedBonds = new Set();
  for (const r of fused) for (const b of bondRings[r]) fusedBonds.add(b);
  const nRingBonds = fusedBonds.size;
  const doneBonds = new Set();
  let pos = -1;
  let curSize = 0;
  let comb = [];
  for (;;) {
    if (pos === -1) {
      if (curSize === 2 && nrings > 300) break;
      curSize += 1;
      if (curSize > Math.min(nrings, maxFused) || doneBonds.size >= nRingBonds) break;
      comb = Array.from({ length: curSize }, (_, k) => k);
      pos = 0;
    } else {
      pos = nextCombination(comb, nrings);
    }
    if (pos === -1) continue;
    const curRs = comb.map((k) => fused[k]);
    if (map.length && !checkFused(curRs, map)) continue;
    const inSystem = new Int32Array(mol.atoms.length);
    for (const r of curRs) for (const a of atomRings[r]) inSystem[a] += 1;
    const unon = [];
    for (let i = 0; i < inSystem.length; i += 1) {
      if (inSystem[i] === 1 || inSystem[i] === 2) unon.push(i);
    }
    if (applyHuckel(unon, edon)) markAtomsBondsArom(mol, bondRings, curRs, doneBonds);
  }
}

/** MolOps::setAromaticity, default model. Mutates atom/bond aromatic flags. */
export function setAromaticity(mol, rings, bondRingCount) {
  const { atomRings, bondRings } = rings;
  const n = mol.atoms.length;
  const acands = new Uint8Array(n);
  const aseen = new Uint8Array(n);
  const edon = new Array(n).fill(NONE);
  const cAtomRings = [];
  const cBondRings = [];

  atomRings.forEach((ring, r) => {
    let allAromatic = true;
    let allDummy = true;
    for (const i of ring) {
      if (mol.atoms[i].z) allDummy = false;
      if (aseen[i]) {
        if (!acands[i]) allAromatic = false;
        continue;
      }
      aseen[i] = 1;
      edon[i] = atomDonorType(mol, i, bondRingCount);
      acands[i] = isAtomCandForArom(mol, i, edon[i]) ? 1 : 0;
      if (!acands[i]) allAromatic = false;
    }
    if (allAromatic && !allDummy) {
      cAtomRings.push(ring);
      cBondRings.push(bondRings[r]);
    }
  });

  const map = makeRingNeighborMap(cBondRings, MAX_FUSED_AROMATIC_RING_SIZE, 1);
  const done = cAtomRings.map(() => false);
  let curr = 0;
  while (curr < cAtomRings.length) {
    const fused = pickFusedRings(curr, map, done);
    applyHuckelToFused(mol, cAtomRings, cBondRings, fused, edon, map, 6);
    let rix = 0;
    for (; rix < cAtomRings.length; rix += 1) if (!done[rix]) { curr = rix; break; }
    if (rix === cAtomRings.length) break;
  }
}
