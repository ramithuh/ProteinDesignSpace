/**
 * SMILES -> raw molecular graph, in RDKit's own atom and bond order.
 *
 * RDKit numbers atoms in the order they are written. Bonds are the chain bonds
 * in written order followed by the ring closures sorted by ring-closure label
 * (ties broken by the order they were written), and a ring-closure bond begins
 * at the atom that CLOSED it -- both verified against RDKit 2025.9.5.
 *
 * `writtenNeighbours[i]` is the OpenSMILES neighbour order around atom `i`
 * (ring-closure digits at the position where they appear, the string `"H"` for
 * a bracket hydrogen in its specified place); tetrahedral parity is read off it.
 */

import { atomicNumberOf } from "./elements.js";

const ORGANIC_SUBSET = new Set(["B", "C", "N", "O", "P", "S", "F", "Cl", "Br", "I"]);
const AROMATIC_ORGANIC = new Set(["b", "c", "n", "o", "p", "s"]);
const BOND_ORDER = { "-": 1, "=": 2, "#": 3, $: 4, ":": 1.5, "/": 1, "\\": 1 };
// `A->B` and `A<-B` are RDKit dative bonds; `reverse` means the new atom
// becomes the bond's begin atom, which is how RDKit stores `<-`.
const DATIVE_SYMBOLS = { "->": { reverse: false }, "<-": { reverse: true } };

export class SmilesError extends Error {
  constructor(message, position) {
    super(position === undefined ? message : `${message} (position ${position})`);
    this.name = "SmilesError";
    this.position = position;
  }
}

function makeAtom(z, { aromatic = false, charge = 0, isotope = 0, bracket = false,
  explicitHs = 0, noImplicit = false, chirality = null, mapNum = 0 } = {}) {
  return { z, aromaticWritten: aromatic, charge, isotope, bracket, explicitHs, noImplicit,
    chirality, mapNum };
}

/** Read a bracket atom starting at `[`; returns [atom, nextIndex]. */
function parseBracketAtom(text, start) {
  let i = start + 1;
  const fail = (m) => { throw new SmilesError(m, i); };
  let isotope = 0;
  while (i < text.length && text[i] >= "0" && text[i] <= "9") {
    isotope = isotope * 10 + Number(text[i]);
    i += 1;
  }
  // Element symbol: a two-letter symbol wins over a one-letter one.
  let symbol = null;
  let aromatic = false;
  if (text[i] === "*") { symbol = "*"; i += 1; }
  else {
    const two = text.slice(i, i + 2);
    const one = text[i];
    if (/^[A-Z][a-z]$/.test(two) && atomicNumberOf(two) !== undefined) { symbol = two; i += 2; }
    else if (two === "se" || two === "as") { symbol = two[0].toUpperCase() + two[1]; aromatic = true; i += 2; }
    else if (one && /^[A-Z]$/.test(one) && atomicNumberOf(one) !== undefined) { symbol = one; i += 1; }
    else if (one && AROMATIC_ORGANIC.has(one)) { symbol = one.toUpperCase(); aromatic = true; i += 1; }
    else fail("Unrecognized element in bracket atom");
  }
  // Tetrahedral chirality. Extended classes are refused rather than misread.
  let chirality = null;
  if (text[i] === "@") {
    if (text.slice(i, i + 2) === "@@") { chirality = "@@"; i += 2; }
    else {
      const ext = text.slice(i + 1, i + 3);
      if (/^(TH|AL|SP|TB|OH)$/.test(ext)) {
        throw new SmilesError(`Unsupported stereo class @${ext}`, i);
      }
      chirality = "@"; i += 1;
    }
  }
  let explicitHs = 0;
  if (text[i] === "H") {
    i += 1;
    let n = "";
    while (i < text.length && text[i] >= "0" && text[i] <= "9") { n += text[i]; i += 1; }
    explicitHs = n === "" ? 1 : Number(n);
  }
  let charge = 0;
  while (text[i] === "+" || text[i] === "-") {
    const sign = text[i] === "+" ? 1 : -1;
    i += 1;
    let n = "";
    while (i < text.length && text[i] >= "0" && text[i] <= "9") { n += text[i]; i += 1; }
    if (n !== "") charge += sign * Number(n);
    else {
      charge += sign;
      while (text[i] === (sign === 1 ? "+" : "-")) { charge += sign; i += 1; }
    }
  }
  let mapNum = 0;
  if (text[i] === ":") {
    i += 1;
    let n = "";
    while (i < text.length && text[i] >= "0" && text[i] <= "9") { n += text[i]; i += 1; }
    if (n === "") fail("Empty atom map class");
    mapNum = Number(n);
  }
  if (text[i] !== "]") fail("Unterminated bracket atom");
  i += 1;
  const z = symbol === "*" ? 0 : atomicNumberOf(symbol);
  if (z === undefined) fail(`Unknown element '${symbol}'`);
  return [makeAtom(z, { aromatic, charge, isotope, bracket: true, explicitHs,
    noImplicit: true, chirality, mapNum }), i];
}

/**
 * Parse a SMILES string.
 *
 * @returns {{atoms: object[], bonds: object[], writtenNeighbours: Array<Array<number|"H">>}}
 *   `bonds` are already in RDKit's order; each carries `begin`, `end`, `order`
 *   (1/2/3/4, or 1.5 when written `:`), `aromaticWritten`, `dir` ("/"|"\\"|null),
 *   `isRingClosure` and `parseIndex`.
 */
export function parseSmiles(text) {
  if (typeof text !== "string") throw new TypeError("SMILES must be a string");
  if (/\s/.test(text)) throw new SmilesError("SMILES must not contain whitespace");
  if (/>>|>[^>]*>/.test(text.replace(/->/g, "")))
    throw new SmilesError("Reaction SMILES is not supported");
  const atoms = [];
  const chainBonds = [];
  const closureBonds = [];
  const writtenNeighbours = [];
  const branchStack = [];
  const openRings = new Map();
  let previous = -1;
  let pendingBond = null;      // {order, dir, symbol} awaiting its second atom
  let pendingDot = false;
  let i = 0;
  let parseIndex = 0;

  const addAtom = (atom) => {
    atoms.push(atom);
    writtenNeighbours.push([]);
    const index = atoms.length - 1;
    if (atom.bracket && atom.explicitHs > 0) {
      // OpenSMILES places a bracket hydrogen first among the neighbours, except
      // on the very first atom of the string where it follows the preceding bond.
      writtenNeighbours[index].push(...Array.from({ length: atom.explicitHs }, () => "H"));
    }
    if (previous >= 0 && !pendingDot) {
      const both = atoms[previous].aromaticWritten && atom.aromaticWritten;
      const order = pendingBond ? pendingBond.order : both ? 1.5 : 1;
      const dative = pendingBond?.dative ?? null;
      const bond = {
        begin: dative?.reverse ? index : previous,
        end: dative?.reverse ? previous : index,
        order,
        aromaticWritten: pendingBond ? pendingBond.symbol === ":" : both,
        dative: dative !== null,
        dir: pendingBond?.dir ?? null,
        isRingClosure: false, label: -1, parseIndex: parseIndex++,
      };
      chainBonds.push(bond);
      writtenNeighbours[previous].push(index);
      writtenNeighbours[index].unshift(index === 0 ? index : previous);
      // the entry pushed above is the neighbour index; fix the self-reference
      writtenNeighbours[index][0] = previous;
    } else if (atom.bracket && atom.explicitHs > 0 && index === 0) {
      // first atom, nothing precedes: the bracket H already sits first
    }
    previous = index;
    pendingBond = null;
    pendingDot = false;
    return index;
  };

  while (i < text.length) {
    const c = text[i];
    if (c === "[") {
      const [atom, next] = parseBracketAtom(text, i);
      addAtom(atom);
      i = next;
      continue;
    }
    if (c === "(") {
      if (previous < 0) throw new SmilesError("Branch opened before any atom", i);
      branchStack.push(previous);
      i += 1;
      continue;
    }
    if (c === ")") {
      if (branchStack.length === 0) throw new SmilesError("Unmatched ')'", i);
      previous = branchStack.pop();
      i += 1;
      continue;
    }
    if (c === ".") {
      if (pendingBond) throw new SmilesError("Bond symbol before '.'", i);
      pendingDot = true;
      i += 1;
      continue;
    }
    const pair = text.slice(i, i + 2);
    if (pair in DATIVE_SYMBOLS) {
      if (pendingBond) throw new SmilesError("Two consecutive bond symbols", i);
      pendingBond = { order: 1, symbol: pair, dir: null, dative: DATIVE_SYMBOLS[pair] };
      i += 2;
      continue;
    }
    if (c in BOND_ORDER) {
      if (pendingBond) throw new SmilesError("Two consecutive bond symbols", i);
      pendingBond = { order: BOND_ORDER[c], symbol: c, dir: c === "/" || c === "\\" ? c : null };
      i += 1;
      continue;
    }
    if (c === "%" || (c >= "0" && c <= "9")) {
      if (previous < 0) throw new SmilesError("Ring closure before any atom", i);
      let label;
      if (c === "%") {
        const digits = text.slice(i + 1, i + 3);
        if (!/^\d\d$/.test(digits)) throw new SmilesError("Malformed %nn ring closure", i);
        label = Number(digits);
        i += 3;
      } else {
        label = Number(c);
        i += 1;
      }
      const open = openRings.get(label);
      if (open === undefined) {
        openRings.set(label, { atom: previous, bond: pendingBond, order: openRings.size,
          position: i, sequence: parseIndex++ });
        writtenNeighbours[previous].push({ ring: label });
        pendingBond = null;
      } else {
        openRings.delete(label);
        if (open.atom === previous) throw new SmilesError(`Ring closure ${label} bonds an atom to itself`, i);
        if (closureBonds.some((b) => (b.begin === previous && b.end === open.atom)
          || (b.begin === open.atom && b.end === previous)))
          throw new SmilesError(`Duplicate ring closure between the same atoms`, i);
        const spec = pendingBond ?? open.bond;
        if (pendingBond && open.bond && pendingBond.order !== open.bond.order)
          throw new SmilesError(`Conflicting ring closure bond orders for ${label}`, i);
        const both = atoms[previous].aromaticWritten && atoms[open.atom].aromaticWritten;
        closureBonds.push({
          begin: previous, end: open.atom,
          dative: Boolean(spec?.dative),
          order: spec ? spec.order : both ? 1.5 : 1,
          aromaticWritten: spec ? spec.symbol === ":" : both,
          // A ring-closure direction written at the opening end is relative to
          // that end; RDKit stores the bond from the closing atom, so flip it.
          dir: pendingBond?.dir ?? (open.bond?.dir ? (open.bond.dir === "/" ? "\\" : "/") : null),
          isRingClosure: true, label, parseIndex: open.sequence,
        });
        const slot = writtenNeighbours[open.atom].findIndex(
          (e) => e && typeof e === "object" && e.ring === label,
        );
        if (slot >= 0) writtenNeighbours[open.atom][slot] = previous;
        writtenNeighbours[previous].push(open.atom);
        pendingBond = null;
      }
      continue;
    }
    // Organic subset atom
    const two = text.slice(i, i + 2);
    if (ORGANIC_SUBSET.has(two)) { addAtom(makeAtom(atomicNumberOf(two))); i += 2; continue; }
    if (ORGANIC_SUBSET.has(c)) { addAtom(makeAtom(atomicNumberOf(c))); i += 1; continue; }
    if (AROMATIC_ORGANIC.has(c)) {
      addAtom(makeAtom(atomicNumberOf(c.toUpperCase()), { aromatic: true }));
      i += 1;
      continue;
    }
    if (c === "*") { addAtom(makeAtom(0)); i += 1; continue; }
    throw new SmilesError(`Unexpected character '${c}'`, i);
  }
  if (branchStack.length) throw new SmilesError("Unclosed branch '('");
  if (openRings.size) throw new SmilesError(`Unclosed ring closure ${[...openRings.keys()].join(", ")}`);
  if (pendingBond) throw new SmilesError("Trailing bond symbol");

  closureBonds.sort((a, b) => a.label - b.label || a.parseIndex - b.parseIndex);
  const bonds = [...chainBonds, ...closureBonds];
  for (const list of writtenNeighbours) {
    for (const entry of list) {
      if (entry && typeof entry === "object") throw new SmilesError("Unclosed ring closure");
    }
  }
  return { atoms, bonds, writtenNeighbours };
}
