/**
 * Ring perception: RDKit's symmetrised SSSR (`GetSymmSSSR`).
 *
 * A connected fragment has `bonds - atoms + 1` independent cycles, so the basis
 * size is fixed before the search starts. Candidates come from Horton's
 * construction -- for every atom and every bond, the two shortest paths from
 * that atom to the bond's ends plus the bond -- which is guaranteed to contain
 * every ring of a minimum cycle basis; a per-bond BFS is not (cubane returns
 * four distinct faces where the circuit rank is five).
 *
 * Symmetrisation keeps a linearly dependent candidate only when reducing it
 * needs no SMALLER ring: adamantane's fourth six-ring is the GF(2) sum of the
 * other three and is just as real, while a lap around two fused faces reduces
 * the moment the smaller face is allowed in.
 */

/**
 * RDKit's `findSSSR` is called with `includeDativeBonds=false` and
 * `includeHydrogenBonds=false`, so zero-order and dative bonds are invisible to
 * ring perception -- the Pt chelate of a carboplatin-style SMILES genuinely has
 * fewer rings than its circuit rank suggests.
 */
export const isRingSearchBond = (bond) => !bond.dative && bond.order !== 0;

/** Neighbour lists as {atom, bond} pairs, in RDKit's bond order per atom. */
function adjacency(atomCount, bonds) {
  const lists = Array.from({ length: atomCount }, () => []);
  bonds.forEach((bond, index) => {
    if (!isRingSearchBond(bond)) return;
    lists[bond.begin].push({ atom: bond.end, bond: index });
    lists[bond.end].push({ atom: bond.begin, bond: index });
  });
  return lists;
}

/** Bond indices incident on each atom, in RDKit's bond order. */
export function atomBondLists(atomCount, bonds) {
  const lists = Array.from({ length: atomCount }, () => []);
  bonds.forEach((bond, index) => {
    lists[bond.begin].push(index);
    lists[bond.end].push(index);
  });
  return lists;
}

/** `bonds - atoms + fragments`: the number of independent cycles. */
function circuitRank(atomCount, bonds, lists) {
  const seen = new Uint8Array(atomCount);
  let fragments = 0;
  for (let start = 0; start < atomCount; start += 1) {
    if (seen[start]) continue;
    fragments += 1;
    const stack = [start];
    seen[start] = 1;
    while (stack.length) {
      const atom = stack.pop();
      for (const step of lists[atom]) {
        if (!seen[step.atom]) { seen[step.atom] = 1; stack.push(step.atom); }
      }
    }
  }
  return bonds.length - atomCount + fragments;
}

function breadthFirst(lists, root) {
  const previous = new Map([[root, -1]]);
  const queue = [root];
  for (let head = 0; head < queue.length; head += 1) {
    for (const step of lists[queue[head]]) {
      if (previous.has(step.atom)) continue;
      previous.set(step.atom, queue[head]);
      queue.push(step.atom);
    }
  }
  return previous;
}

function pathTo(previous, atom) {
  const path = [];
  for (let at = atom; at !== -1 && at !== undefined; at = previous.get(at)) path.push(at);
  return path.reverse();
}

function bondVector(ring, bondIndexByPair) {
  let vector = 0n;
  for (let i = 0; i < ring.length; i += 1) {
    const a = ring[i];
    const b = ring[(i + 1) % ring.length];
    const index = bondIndexByPair.get(a < b ? `${a}-${b}` : `${b}-${a}`);
    if (index === undefined) return null;
    vector |= 1n << BigInt(index);
  }
  return vector;
}

const sameRing = (a, b) =>
  a.length === b.length && new Set([...a, ...b]).size === a.length;

/**
 * @returns {{atomRings: number[][], bondRings: number[][]}} each ring as atom
 *   indices in cycle order, and as the bond indices that close it.
 */
export function symmetrizedSSSR(atomCount, bonds) {
  const lists = adjacency(atomCount, bonds);
  const bondIndexByPair = new Map();
  bonds.forEach((bond, index) => {
    if (!isRingSearchBond(bond)) return;
    const key = bond.begin < bond.end
      ? `${bond.begin}-${bond.end}` : `${bond.end}-${bond.begin}`;
    if (!bondIndexByPair.has(key)) bondIndexByPair.set(key, index);
  });
  const rank = circuitRank(atomCount, bonds.filter(isRingSearchBond), lists);
  if (rank <= 0) return { atomRings: [], bondRings: [] };

  const found = new Map();
  for (let root = 0; root < atomCount; root += 1) {
    const previous = breadthFirst(lists, root);
    for (const bond of bonds) {
      if (!isRingSearchBond(bond)) continue;
      if (!previous.has(bond.begin) || !previous.has(bond.end)) continue;
      const left = pathTo(previous, bond.begin);
      const right = pathTo(previous, bond.end);
      // Internally disjoint: the root must be the only shared atom.
      const seen = new Set(left);
      let shared = 0;
      for (const atom of right) if (seen.has(atom)) shared += 1;
      if (shared !== 1) continue;
      const atoms = [...left.slice().reverse(), ...right.slice(1)];
      if (atoms.length < 3) continue;
      const key = [...atoms].sort((a, b) => a - b).join(",");
      if (found.has(key)) continue;
      const vector = bondVector(atoms, bondIndexByPair);
      if (vector !== null) found.set(key, { atoms, vector });
    }
  }

  const candidates = [...found.values()].sort((a, b) => a.atoms.length - b.atoms.length);
  const basis = [];
  const chosen = [];
  let independent = 0;
  const reduce = (start, limit) => {
    let vector = start;
    for (const row of basis) {
      if (row.size > limit) continue;
      const next = vector ^ row.vector;
      if (next < vector) vector = next;
    }
    return vector;
  };
  for (const candidate of candidates) {
    const size = candidate.atoms.length;
    const full = reduce(candidate.vector, Infinity);
    if (full !== 0n) {
      if (independent >= rank) continue;
      basis.push({ vector: full, size });
      basis.sort((a, b) => (b.vector > a.vector ? 1 : b.vector < a.vector ? -1 : 0));
      chosen.push(candidate.atoms);
      independent += 1;
      continue;
    }
    if (reduce(candidate.vector, size - 1) === 0n) continue;
    if (chosen.some((ring) => sameRing(ring, candidate.atoms))) continue;
    chosen.push(candidate.atoms);
  }

  const bondRings = chosen.map((ring) => {
    const list = [];
    for (let i = 0; i < ring.length; i += 1) {
      const a = ring[i];
      const b = ring[(i + 1) % ring.length];
      list.push(bondIndexByPair.get(a < b ? `${a}-${b}` : `${b}-${a}`));
    }
    return list;
  });
  return { atomRings: chosen, bondRings };
}
