/**
 * RDKit's legacy stereo perception (Code/GraphMol/Chirality.cpp, 2025.9.5).
 *
 * Three jobs, in RDKit's order:
 *   1. read `@` / `@@` into a chiral tag relative to RDKit's OWN bond order
 *      (its ring closures last, its implicit hydrogen last);
 *   2. assign CIP ranks and, from them, R/S codes and double-bond E/Z codes,
 *      re-ranking between rounds until nothing changes;
 *   3. clean: a tag with no CIP code and no ring-stereo partner is REMOVED,
 *      which is why `C[C@H](C)CC` comes back with no tag at all.
 *
 * The featurizer reads the surviving `chiralTag` and each bond's `stereo`.
 */

import { mostCommonIsotope } from "./elements.js";
import { totalNumHs } from "./valence.js";

export const CHI_UNSPECIFIED = 0;
export const CHI_TETRAHEDRAL_CW = 1;
export const CHI_TETRAHEDRAL_CCW = 2;
export const CHI_OTHER = 3;

export const STEREONONE = 0;
export const STEREOANY = 1;
export const STEREOZ = 2;
export const STEREOE = 3;

/** RDGeneral/utils.h countSwapsToInterconvert. */
export function countSwaps(ref, probeIn) {
  const probe = probeIn.slice();
  let swaps = 0;
  for (let i = 0; i < ref.length; i += 1) {
    if (probe[i] !== ref[i]) {
      let j = i;
      while (j < probe.length && probe[j] !== ref[i]) j += 1;
      if (j === probe.length) throw new Error("countSwaps: probe element missing");
      [probe[i], probe[j]] = [probe[j], probe[i]];
      swaps += 1;
    }
  }
  return swaps;
}

/** Insertion sort: std::sort's result for the comparators used here must be stable. */
function stableSort(list, compare) {
  for (let i = 1; i < list.length; i += 1) {
    const value = list[i];
    let j = i;
    while (j > 0 && compare(value, list[j - 1]) < 0) { list[j] = list[j - 1]; j -= 1; }
    list[j] = value;
  }
}

const lexCompare = (a, b) => {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i += 1) {
    if (a[i] !== b[i]) return a[i] < b[i] ? -1 : 1;
  }
  return a.length - b.length;
};

/** Chirality.cpp getTwiceBondType: twice the bond order, so aromatic is 3. */
const twiceBondType = (order) => Math.round(order * 2);

/** Chirality.cpp buildCIPInvariants. */
function buildCIPInvariants(mol) {
  return mol.atoms.map((atom) => {
    const num = atom.z % 128;
    let mass = 0;
    if (atom.isotope) {
      mass = atom.isotope - mostCommonIsotope(atom.z);
      if (mass >= 0) mass += 1;
    }
    mass += 512;
    mass = mass < 0 ? 0 : mass % 1024;
    const mapnum = ((atom.mapNum ? atom.mapNum : -1) + 1) % 1024;
    return (num * 1024 + mass) * 1024 + mapnum;
  });
}

/** Chirality.cpp iterateCIPRanks. Writes into `ranks` in place. */
export function iterateCIPRanks(mol, invars, ranks, seedWithInvars) {
  const numAtoms = mol.atoms.length;
  if (numAtoms === 0) return;
  const entries = invars.map((v) => [v]);
  const sortable = entries.map((_, i) => ({ atom: i, rank: -1 }));
  const cmp = (p, q) => lexCompare(entries[p.atom], entries[q.atom]);

  const findSegments = () => {
    const segments = [];
    let independent = sortable.length;
    let current = sortable[0];
    let running = 0;
    current.rank = running;
    let inEqual = false;
    for (let i = 1; i < sortable.length; i += 1) {
      const entry = sortable[i];
      if (cmp(current, entry) === 0) {
        entry.rank = running;
        independent -= 1;
        if (!inEqual) { inEqual = true; segments.push([i - 1, -1]); }
      } else {
        running += 1;
        entry.rank = running;
        current = entry;
        if (inEqual) { segments[segments.length - 1][1] = i; inEqual = false; }
      }
    }
    if (inEqual) segments[segments.length - 1][1] = sortable.length - 1;
    return { segments, independent };
  };
  const recompute = () => { for (const e of sortable) ranks[e.atom] = e.rank; };

  sortable.sort(cmp);
  let { segments, independent: numRanks } = findSegments();
  recompute();
  for (let i = 0; i < numAtoms; i += 1) {
    if (seedWithInvars) entries[i][0] = invars[i];
    else { entries[i][0] = mol.atoms[i].z; entries[i].push(ranks[i]); }
  }
  const cipRankIndex = seedWithInvars ? 1 : 2;
  const maxIts = Math.floor(numAtoms / 2) + 1;
  let numIts = 0;
  let lastNumRanks = -1;

  // computeBondFeatures: each neighbour repeated 2x its bond order, plus the
  // value-initialised {0, 0} entry the C++ sort range runs one past.
  const features = mol.atoms.map((_, i) => {
    const list = mol.atomBonds[i].map((b) => {
      const bond = mol.bonds[b];
      const nbr = bond.begin === i ? bond.end : bond.begin;
      const phosphorusCase = bond.order === 2 && mol.atoms[nbr].z === 15
        && (mol.atomBonds[nbr].length === 3 || mol.atomBonds[nbr].length === 4);
      return { count: phosphorusCase ? 1 : twiceBondType(bond.order), idx: nbr };
    });
    list.push({ count: 0, idx: 0 });
    return list;
  });

  while (segments.length > 0 && numIts < maxIts
    && (lastNumRanks < 0 || lastNumRanks < numRanks)) {
    for (let index = 0; index < numAtoms; index += 1) {
      const list = features[index];
      if (list.length - 1 > 1) stableSort(list, (p, q) => ranks[q.idx] - ranks[p.idx]);
      const entry = entries[index];
      for (const { count, idx } of list) {
        for (let c = 0; c < count; c += 1) entry.push(ranks[idx] + 1);
      }
      for (let h = 0; h < totalNumHs(mol.atoms[index]); h += 1) entry.push(0);
    }
    lastNumRanks = numRanks;
    for (const [first, last] of segments) {
      const part = sortable.slice(first, last + 1).sort(cmp);
      for (let k = 0; k < part.length; k += 1) sortable[first + k] = part[k];
    }
    ({ segments, independent: numRanks } = findSegments());
    recompute();
    if (lastNumRanks !== numRanks) {
      for (let i = 0; i < numAtoms; i += 1) {
        entries[i].length = cipRankIndex + 1;
        for (let k = 0; k <= cipRankIndex; k += 1) {
          if (entries[i][k] === undefined) entries[i][k] = 0;
        }
        entries[i][cipRankIndex] = ranks[i];
      }
    }
    numIts += 1;
  }
}

export function assignAtomCIPRanks(mol) {
  const ranks = new Array(mol.atoms.length).fill(0);
  iterateCIPRanks(mol, buildCIPInvariants(mol), ranks, false);
  return ranks;
}

/**
 * Read `@`/`@@` into RDKit's tag. RDKit orders an atom's bonds as its chain
 * bonds, then its ring closures, with the implicit hydrogen implicitly last;
 * the OpenSMILES written order puts ring closures where the digits appear and
 * the bracket hydrogen in its own place, so the two differ by some swaps.
 */
export function assignInitialChiralTags(mol, parsed) {
  mol.atoms.forEach((atom, index) => {
    atom.chiralTag = CHI_UNSPECIFIED;
    const spec = parsed.atoms[index].chirality;
    if (spec !== "@" && spec !== "@@") return;
    const written = parsed.writtenNeighbours[index];
    const hydrogens = written.filter((e) => e === "H").length;
    if (hydrogens !== totalNumHs(atom) || hydrogens > 1) return;
    const ref = mol.atomBonds[index].map((b) =>
      (mol.bonds[b].begin === index ? mol.bonds[b].end : mol.bonds[b].begin));
    if (hydrogens === 1) ref.push("H");
    if (ref.length !== written.length || ref.length < 3) return;
    let swaps = countSwaps(ref, written);
    // Canon.cpp chiralAtomNeedsTagInversion: a three-coordinate centre with no
    // fourth valence, exactly one ring-closure digit and no multiple bond takes
    // one extra swap -- "F[C@]1CCO1 must stay @ just as F[C@](Cl)CCO1 does".
    const entries = parsed.writtenNeighbours[index];
    const degree = entries.filter((e) => typeof e === "number" || e === "H").length;
    const bracketHs = parsed.atoms[index].explicitHs - hydrogens;
    const closures = parsed.bonds.filter(
      (b) => b.isRingClosure && (b.begin === index || b.end === index),
    ).length;
    const unsaturated = mol.atomBonds[index].some((b) => mol.bonds[b].order > 1);
    if (degree === 3 && bracketHs !== 1 && closures === 1 && !unsaturated) swaps += 1;
    let tag = spec === "@" ? CHI_TETRAHEDRAL_CCW : CHI_TETRAHEDRAL_CW;
    if (swaps % 2) {
      tag = tag === CHI_TETRAHEDRAL_CCW ? CHI_TETRAHEDRAL_CW : CHI_TETRAHEDRAL_CCW;
    }
    atom.chiralTag = tag;
  });
}

/**
 * MolOps::assignStereochemistry(cleanIt=true, force=true) via
 * `legacyStereoPerception`. Mutates `chiralTag` on atoms and `stereo` on bonds.
 */
export function legacyStereoPerception(mol, rings, context) {
  const { bondRingCount, bondMinRing, atomRingCount, inRingOfSize, isBridgehead } = context;
  const n = mol.atoms.length;
  const cip = new Array(n).fill(null);
  const degree = (i) => mol.atomBonds[i].length;
  const other = (b, i) => (mol.bonds[b].begin === i ? mol.bonds[b].end : mol.bonds[b].begin);
  const shouldDetect = (b) => bondRingCount[b] === 0 || bondMinRing[b] >= 8;

  // RDKit's ENDUPRIGHT '/' and ENDDOWNRIGHT '\' are relative to the bond's
  // begin atom; read from the other end they reverse.
  const direction = (b, atom) => {
    const dir = mol.bonds[b].dir;
    if (!dir) return null;
    if (mol.bonds[b].begin === atom) return dir;
    return dir === "/" ? "\\" : "/";
  };

  // RDKit asks a three-coordinate N for SP3 hybridization and no conjugated bond.
  const nConjugated = (i) => mol.atomBonds[i].some((b) => mol.bonds[b].isConjugated);

  const potentialCentre = (i, ranks) => {
    let legal = true;
    let dupes = false;
    const nz = degree(i);
    const tnz = nz + totalNumHs(mol.atoms[i]);
    const z = mol.atoms[i].z;
    if (tnz > 4) legal = false;
    else if (tnz < 3) legal = false;
    else if (nz < 3 && z !== 15 && z !== 33) legal = false;
    else if (nz === 3) {
      if (totalNumHs(mol.atoms[i]) === 1) {
        if (mol.atomBonds[i].some((b) => {
          const o = other(b, i);
          return mol.atoms[o].z === 1 && mol.atoms[o].isotope === 0;
        })) legal = false;
      } else {
        legal = false;
        if (z === 7) {
          if (!nConjugated(i) && (inRingOfSize(i, 3) || isBridgehead(i))) legal = true;
        } else if (z === 15 || z === 33) legal = true;
        else if (z === 16 || z === 34) {
          const ev = mol.atoms[i].explicitValence;
          if (ev === 4 || (ev === 3 && mol.atoms[i].charge === 1)) legal = true;
        }
      }
    }
    if (legal && ranks !== null) {
      const seen = new Set();
      for (const b of mol.atomBonds[i]) {
        const r = ranks[other(b, i)];
        if (seen.has(r)) { dupes = true; break; }
        seen.add(r);
      }
    }
    return { legal, dupes };
  };

  for (const bond of mol.bonds) bond.stereo = STEREONONE;

  let hasStereoAtoms = false;
  let hasPotentialStereoAtoms = false;
  for (let i = 0; i < n; i += 1) {
    if (!hasStereoAtoms && mol.atoms[i].chiralTag !== CHI_UNSPECIFIED
      && mol.atoms[i].chiralTag !== CHI_OTHER) hasStereoAtoms = true;
    else if (!hasPotentialStereoAtoms) {
      hasPotentialStereoAtoms = potentialCentre(i, null).legal;
    }
  }
  let hasStereoBonds = false;
  let hasPotentialStereoBonds = false;
  mol.bonds.forEach((bond, b) => {
    if (bond.order !== 2) return;
    let specified = false;
    for (const end of [bond.begin, bond.end]) {
      if (mol.atomBonds[end].some((c) => mol.bonds[c].dir)) {
        hasStereoBonds = true;
        specified = true;
        break;
      }
    }
    if (!hasPotentialStereoBonds && !specified && shouldDetect(b)) hasPotentialStereoBonds = true;
  });

  let ranks = null;
  const getRanks = () => {
    if (ranks === null) ranks = assignAtomCIPRanks(mol);
    return ranks;
  };

  const assignAtomCodes = () => {
    let changed = false;
    let unassigned = 0;
    for (let i = 0; i < n; i += 1) {
      if (mol.atoms[i].chiralTag === CHI_UNSPECIFIED || cip[i] !== null) continue;
      getRanks();
      const { legal, dupes } = potentialCentre(i, ranks);
      if (legal) unassigned += 1;
      if (legal && !dupes) {
        changed = true;
        unassigned -= 1;
        const nbrs = mol.atomBonds[i].map((b) => ({ rank: ranks[other(b, i)], bond: b }));
        stableSort(nbrs, (p, q) => p.rank - q.rank);
        let swaps = countSwaps(nbrs.map((x) => x.bond), mol.atomBonds[i]);
        if (nbrs.length === 3 && totalNumHs(mol.atoms[i]) === 1) swaps += 1;
        let t = mol.atoms[i].chiralTag;
        if (swaps % 2) {
          t = t === CHI_TETRAHEDRAL_CCW ? CHI_TETRAHEDRAL_CW : CHI_TETRAHEDRAL_CCW;
        }
        cip[i] = t === CHI_TETRAHEDRAL_CCW ? "S" : "R";
      }
    }
    return { pending: unassigned > 0, changed };
  };

  const neighbourDirs = (atom, ref) => {
    let seenDir = false;
    const list = [];
    for (const b of mol.atomBonds[atom]) {
      if (b === ref) continue;
      const dir = direction(b, atom);
      if (dir !== null) seenDir = true;
      list.push({ atom: other(b, atom), dir });
    }
    if (!seenDir) return [];
    if (list.length === 2 && ranks[list[0].atom] === ranks[list[1].atom]) return [];
    if (list[0].dir === null) list[0].dir = list[1].dir === "\\" ? "/" : "\\";
    else if (list.length > 1 && list[1].dir === null) {
      list[1].dir = list[0].dir === "\\" ? "/" : "\\";
    }
    return list;
  };

  const assignBondCodes = () => {
    let assigned = false;
    let unassigned = 0;
    mol.bonds.forEach((bond, b) => {
      if (bond.order !== 2 || bond.stereo !== STEREONONE) return;
      getRanks();
      if (!shouldDetect(b)) return;
      const da = degree(bond.begin);
      const db = degree(bond.end);
      if (!((da === 2 || da === 3) && (db === 2 || db === 3))) return;
      unassigned += 1;
      const begin = neighbourDirs(bond.begin, b);
      const end = neighbourDirs(bond.end, b);
      if (begin.length === 0 || end.length === 0) return;
      const pick = (list) =>
        (list.length === 1 || ranks[list[0].atom] > ranks[list[1].atom] ? list[0] : list[1]);
      const conflicting = (list) => list.length === 2 && list[0].dir === list[1].dir;
      if (!conflicting(begin) && !conflicting(end)) {
        bond.stereo = pick(begin).dir === pick(end).dir ? STEREOZ : STEREOE;
        assigned = true;
      }
      unassigned -= 1;
    });
    return { pending: unassigned > 0, assigned };
  };

  let keepGoing = hasStereoAtoms || hasStereoBonds;
  while (keepGoing) {
    let changedAtoms = false;
    let changedBonds = false;
    if (hasStereoAtoms || hasPotentialStereoAtoms) {
      const r = assignAtomCodes();
      hasStereoAtoms = r.pending;
      changedAtoms = r.changed;
    }
    if (hasStereoBonds || hasPotentialStereoBonds) {
      const r = assignBondCodes();
      hasStereoBonds = r.pending;
      changedBonds = r.assigned;
    }
    keepGoing = (hasStereoAtoms || hasStereoBonds) && (changedAtoms || changedBonds);
    if (keepGoing) {
      let factor = 100;
      while (factor < n) factor *= 10;
      const invars = mol.atoms.map((_, i) => {
        let value = ranks[i] * factor;
        if (cip[i] === "S") value += 10;
        else if (cip[i] === "R") value += 20;
        for (const c of mol.atomBonds[i]) {
          if (mol.bonds[c].order === 2) {
            if (mol.bonds[c].stereo === STEREOE) value += 1;
            else if (mol.bonds[c].stereo === STEREOZ) value += 2;
          }
        }
        return value;
      });
      iterateCIPRanks(mol, invars, ranks, true);
    }
  }

  // findChiralAtomSpecialCases: a tag with no CIP code survives only when it
  // has a ring-stereo partner reachable through ring bonds.
  getRanks();
  const ringCandidate = new Map();
  const candidateForRing = (i) => {
    if (ringCandidate.has(i)) return ringCandidate.get(i);
    let res = false;
    if (atomRingCount[i] > 0) {
      if (mol.atoms[i].z === 7 && degree(i) + totalNumHs(mol.atoms[i]) === 3
        && !inRingOfSize(i, 3) && !isBridgehead(i)) return false;
      const nonRing = [];
      const ringNbrs = [];
      const ringRanks = new Set();
      for (const b of mol.atomBonds[i]) {
        const o = other(b, i);
        if (bondRingCount[b] === 0) nonRing.push(o);
        else { ringNbrs.push(o); ringRanks.add(ranks[o]); }
      }
      if (nonRing.length === 2) {
        res = ranks[nonRing[0]] !== ranks[nonRing[1]] && ringNbrs.length !== ringRanks.size;
      } else if (nonRing.length === 1) {
        res = ringNbrs.length > ringRanks.size;
      } else if (nonRing.length === 0) {
        res = (ringNbrs.length === 4 && ringRanks.size === 3)
          || (ringNbrs.length === 3 && ringRanks.size === 2);
      }
    }
    ringCandidate.set(i, res);
    return res;
  };
  const possible = new Array(n).fill(false);
  const hasRingProp = new Array(n).fill(false);
  const atomsSeen = new Array(n).fill(false);
  const atomsUsed = new Array(n).fill(false);
  const bondsSeen = new Array(mol.bonds.length).fill(false);
  for (let i = 0; i < n; i += 1) {
    if (atomsSeen[i]) continue;
    if (mol.atoms[i].chiralTag === CHI_UNSPECIFIED || cip[i] !== null
      || atomRingCount[i] === 0 || !candidateForRing(i)) continue;
    const queue = [];
    for (const b of mol.atomBonds[i]) {
      if (bondsSeen[b]) continue;
      bondsSeen[b] = true;
      if (bondRingCount[b] > 0) {
        const o = other(b, i);
        if (!atomsSeen[o]) { queue.push(o); atomsUsed[o] = true; }
      }
    }
    let partners = 0;
    while (queue.length > 0) {
      const r = queue.shift();
      atomsSeen[r] = true;
      if (mol.atoms[r].chiralTag !== CHI_UNSPECIFIED && cip[r] === null
        && candidateForRing(r)) {
        partners += 1;
        hasRingProp[r] = true;
        possible[r] = true;
        possible[i] = true;
      }
      for (const b of mol.atomBonds[r]) {
        if (bondsSeen[b]) continue;
        bondsSeen[b] = true;
        if (bondRingCount[b] > 0) {
          const o = other(b, r);
          if (!atomsSeen[o] && !atomsUsed[o]) { queue.push(o); atomsUsed[o] = true; }
        }
      }
    }
    if (partners > 0) hasRingProp[i] = true;
    else possible[i] = false;
    atomsSeen[i] = true;
  }
  for (let i = 0; i < n; i += 1) {
    if (mol.atoms[i].chiralTag !== CHI_UNSPECIFIED && cip[i] === null
      && (!possible[i] || !hasRingProp[i])) {
      mol.atoms[i].chiralTag = CHI_UNSPECIFIED;
    }
  }
  void rings;
  return { cipCodes: cip, ranks };
}
