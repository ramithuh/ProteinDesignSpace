/**
 * `Chem.MolFromSmiles(smiles)`: a SMILES read exactly as RDKit reads it.
 *
 * Runs MolOps::sanitizeMol's operations in RDKit's order --
 *   cleanUp -> updatePropertyCache -> symmetrizeSSSR -> Kekulize ->
 *   assignRadicals -> setAromaticity -> setConjugation -> setHybridization ->
 *   cleanupChirality -> adjustHs -> updatePropertyCache
 * -- and then `assignStereochemistry(cleanIt=true, force=true)`, which is what
 * `SmilesToMol` does and what removes a chiral tag from a non-stereocentre.
 *
 * Nothing here is approximate: every branch is ported from RDKit 2025.9.5.
 */

import { ELEMENT_SYMBOLS, isEarlyAtom, outerElectrons, valenceList } from "./elements.js";
import { SmilesError, parseSmiles } from "./smiles.js";
import { atomBondLists, symmetrizedSSSR } from "./rings.js";
import {
  ValenceError, calculateExplicitValence, calculateImplicitValence, updatePropertyCache,
} from "./valence.js";
import { KekulizeError, kekulize } from "./kekulize.js";
import { setAromaticity } from "./aromaticity.js";
import { HYBRIDIZATION, setConjugation, setHybridization } from "./hybridization.js";
import {
  CHI_TETRAHEDRAL_CCW, CHI_TETRAHEDRAL_CW, CHI_UNSPECIFIED,
  assignInitialChiralTags, legacyStereoPerception,
} from "./stereo.js";

export { SmilesError, ValenceError, KekulizeError };

function buildMolecule(parsed) {
  const atoms = parsed.atoms.map((a) => ({
    z: a.z,
    symbol: ELEMENT_SYMBOLS[a.z] ?? "*",
    charge: a.charge,
    isotope: a.isotope,
    mapNum: a.mapNum,
    noImplicit: a.noImplicit,
    numExplicitHs: a.bracket ? a.explicitHs : 0,
    numImplicitHs: 0,
    explicitValence: 0,
    numRadicalElectrons: 0,
    isAromatic: a.aromaticWritten,
    chiralTag: CHI_UNSPECIFIED,
    hybridization: HYBRIDIZATION.UNSPECIFIED,
  }));
  const bonds = parsed.bonds.map((b) => ({
    begin: b.begin,
    end: b.end,
    order: b.order,
    dative: Boolean(b.dative),
    // An unspecified bond between two aromatic atoms is written AROMATIC by
    // RDKit's parser; `-` between them stays SINGLE.
    isAromatic: b.order === 1.5,
    isConjugated: false,
    inRing: false,
    stereo: 0,
    dir: b.dir,
  }));
  return { atoms, bonds, atomBonds: atomBondLists(atoms.length, bonds) };
}

/** MolOps::cleanUp -- nitro/azide, phosphorus and halogen-oxide normalisation. */
function cleanUp(mol) {
  const neighbours = (i) => mol.atomBonds[i].map((b) => ({
    bond: b,
    atom: mol.bonds[b].begin === i ? mol.bonds[b].end : mol.bonds[b].begin,
  }));
  const recalc = (i) => { mol.atoms[i].explicitValence = calculateExplicitValence(mol, i, false); };

  const toConsider = [];
  for (let i = 0; i < mol.atoms.length; i += 1) {
    const atom = mol.atoms[i];
    if (atom.z !== 7 || atom.charge) continue;
    recalc(i);
    if (atom.explicitValence !== 5) continue;
    toConsider.push(i);
    const aromHolder = atom.isAromatic;
    atom.isAromatic = false;
    let updated = false;
    for (const { bond, atom: nbr } of neighbours(i)) {
      if (mol.atoms[nbr].z === 8 && mol.atoms[nbr].charge === 0 && mol.bonds[bond].order === 2) {
        mol.bonds[bond].order = 1;
        atom.charge = 1;
        mol.atoms[nbr].charge = -1;
        updated = true;
        break;
      }
    }
    atom.isAromatic = aromHolder;
    if (updated) recalc(i);
  }
  for (const i of toConsider) {
    const atom = mol.atoms[i];
    const aromHolder = atom.isAromatic;
    atom.isAromatic = false;
    let updated = false;
    for (const { bond, atom: nbr } of neighbours(i)) {
      if (mol.atoms[nbr].z === 7 && mol.atoms[nbr].charge === 0 && mol.bonds[bond].order === 3) {
        mol.bonds[bond].order = 2;
        atom.charge = 1;
        mol.atoms[nbr].charge = -1;
        updated = true;
        break;
      }
    }
    atom.isAromatic = aromHolder;
    if (updated) recalc(i);
  }

  for (let i = 0; i < mol.atoms.length; i += 1) {
    const atom = mol.atoms[i];
    if (atom.z === 15) {
      if (atom.charge) { recalc(i); continue; }
      recalc(i);
      if (atom.explicitValence === 5 && mol.atomBonds[i].length === 3) {
        let dblToO = -1;
        let oAtom = -1;
        let hasDoubleToCorN = false;
        for (const { bond, atom: nbr } of neighbours(i)) {
          if (mol.atoms[nbr].z === 8 && mol.atoms[nbr].charge === 0 && mol.bonds[bond].order === 2) {
            dblToO = bond;
            oAtom = nbr;
          } else if ((mol.atoms[nbr].z === 6 || mol.atoms[nbr].z === 7)
            && mol.atomBonds[nbr].length >= 2 && mol.bonds[bond].order === 2) {
            hasDoubleToCorN = true;
          }
        }
        if (hasDoubleToCorN && dblToO >= 0) {
          mol.atoms[oAtom].charge = -1;
          mol.bonds[dblToO].order = 1;
          atom.charge = 1;
        }
      }
      recalc(i);
    } else if (atom.z === 17 || atom.z === 35 || atom.z === 53) {
      recalc(i);
      const ev = atom.explicitValence;
      if (atom.charge === 0 && (ev === 7 || ev === 5 || ev === 3)) {
        const allO = neighbours(i).every(({ atom: nbr }) => mol.atoms[nbr].z === 8);
        if (allO) {
          let formalCharge = 0;
          for (const { bond, atom: nbr } of neighbours(i)) {
            if (mol.bonds[bond].order === 2) {
              mol.bonds[bond].order = 1;
              formalCharge += 1;
              mol.atoms[nbr].charge = -1;
              recalc(nbr);
            }
          }
          atom.charge = formalCharge;
          recalc(i);
        }
      }
    }
  }
}

/** MolOps::assignRadicals. */
function assignRadicals(mol) {
  for (let i = 0; i < mol.atoms.length; i += 1) {
    const atom = mol.atoms[i];
    if (!atom.noImplicit || !atom.z) continue;
    const valens = valenceList(atom.z);
    const chg = atom.charge;
    const nOuter = outerElectrons(atom.z);
    if (valens.length !== 1 || valens[0] !== -1) {
      let accum = 0;
      for (const b of mol.atomBonds[i]) accum += mol.bonds[b].order;
      accum += atom.numExplicitHs;
      const tv = Math.trunc(accum + 0.1);
      const baseCount = atom.z === 1 || atom.z === 2 ? 2 : 8;
      let numRadicals = baseCount - nOuter - tv + chg;
      if (numRadicals < 0) {
        numRadicals = 0;
        if (valens.length > 1) {
          for (const val of valens) {
            if (val - tv + chg >= 0) { numRadicals = val - tv + chg; break; }
          }
        }
      }
      const numRadicals2 = nOuter - tv - chg;
      if (numRadicals2 >= 0) numRadicals = Math.min(numRadicals, numRadicals2);
      atom.numRadicalElectrons = numRadicals;
    } else if (mol.atomBonds[i].length > 0) {
      atom.numRadicalElectrons = 0;
    } else {
      const nValence = Math.max(0, nOuter - chg);
      atom.numRadicalElectrons = nValence % 2;
    }
  }
}

/** MolOps::cleanupChirality: a tetrahedral tag needs SP3 hybridization. */
function cleanupChirality(mol) {
  for (const atom of mol.atoms) {
    if ((atom.chiralTag === CHI_TETRAHEDRAL_CW || atom.chiralTag === CHI_TETRAHEDRAL_CCW)
      && atom.hybridization !== HYBRIDIZATION.SP3) {
      atom.chiralTag = CHI_UNSPECIFIED;
    }
  }
}

/**
 * MolOps::adjustHs: a hydrogen that aromatic perception took away comes back as
 * an explicit one. (`O=C1NC=CC2=C1C=CC=C2` writes out as `n1ccc2ccccc2c1=O`,
 * whose N has no implicit H; RDKit restores it here.)
 */
function adjustHs(mol) {
  for (let i = 0; i < mol.atoms.length; i += 1) {
    const atom = mol.atoms[i];
    const origImplicit = atom.numImplicitHs;
    const origExplicit = atom.numExplicitHs;
    atom.explicitValence = calculateExplicitValence(mol, i, false);
    const newImplicit = calculateImplicitValence(mol, i, false);
    if (newImplicit < origImplicit) {
      atom.numExplicitHs = origExplicit + (origImplicit - newImplicit);
      atom.explicitValence = calculateExplicitValence(mol, i, false);
    }
  }
}

/**
 * Parse one SMILES into RDKit's sanitized molecule.
 *
 * @param {string} smiles
 * @returns {{atoms: object[], bonds: object[], atomBonds: number[][], rings: object}}
 */
export function molFromSmiles(smiles) {
  const parsed = parseSmiles(smiles);
  const mol = buildMolecule(parsed);
  if (mol.atoms.length === 0) {
    return { ...mol, rings: { atomRings: [], bondRings: [] }, bondRingCount: [], smiles };
  }
  cleanUp(mol);
  updatePropertyCache(mol, true);
  const rings = symmetrizedSSSR(mol.atoms.length, mol.bonds);

  const bondRingCount = new Int32Array(mol.bonds.length);
  const atomRingCount = new Int32Array(mol.atoms.length);
  const bondMinRing = new Int32Array(mol.bonds.length);
  const atomRingSizes = mol.atoms.map(() => new Set());
  rings.bondRings.forEach((ring, r) => {
    const size = rings.atomRings[r].length;
    for (const b of new Set(ring)) {
      bondRingCount[b] += 1;
      if (bondMinRing[b] === 0 || size < bondMinRing[b]) bondMinRing[b] = size;
    }
    for (const a of rings.atomRings[r]) {
      atomRingCount[a] += 1;
      atomRingSizes[a].add(size);
    }
  });
  for (let i = 0; i < mol.bonds.length; i += 1) mol.bonds[i].inRing = bondRingCount[i] > 0;

  // RDKit reads `@`/`@@` while building the molecule, before sanitization.
  assignInitialChiralTags(mol, parsed);

  kekulize(mol, rings, true);
  assignRadicals(mol);
  setAromaticity(mol, rings, bondRingCount);
  setConjugation(mol, bondRingCount);
  setHybridization(mol);
  cleanupChirality(mol);
  adjustHs(mol);
  updatePropertyCache(mol, true);

  const inRingOfSize = (i, size) => atomRingSizes[i].has(size);
  const isBridgehead = (i) => {
    if (mol.atomBonds[i].length < 3) return false;
    const ringBonds = mol.atomBonds[i].filter((b) => bondRingCount[b] > 0);
    if (ringBonds.length < 3) return false;
    const { bondRings } = rings;
    const overlap = new Array(bondRings.length).fill(false);
    for (let r = 0; r < bondRings.length; r += 1) {
      if (!bondRings[r].some((b) => ringBonds.includes(b))) continue;
      for (let s = r + 1; s < bondRings.length; s += 1) {
        let shared = 0;
        let inS = false;
        for (const b of bondRings[s]) {
          if (ringBonds.includes(b)) inS = true;
          if (bondRings[r].includes(b)) shared += 1;
          if (shared >= 2 && inS) { overlap[r] = true; overlap[s] = true; break; }
        }
      }
      if (!overlap[r]) return false;
    }
    return true;
  };

  legacyStereoPerception(mol, rings, {
    bondRingCount, bondMinRing, atomRingCount, inRingOfSize, isBridgehead,
  });

  return { ...mol, rings, bondRingCount, atomRingCount, smiles };
}
