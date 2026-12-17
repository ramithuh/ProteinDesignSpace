/**
 * Small-molecule readers and writers: SDF / MOL (V2000), XYZ and PDB HETATM ligands.
 *
 * All parsers return the same plain molecule object:
 *
 *   {
 *     title:         string,
 *     numbers:       number[],        // atomic numbers
 *     symbols:       string[],        // element symbols
 *     coords:        Float64Array,    // flat xyz in angstrom, length 3N
 *     charge:        number,          // total molecular charge (what AIMNet2 needs)
 *     formalCharges: number[],        // per-atom formal charges (zeros when the format has none)
 *     bonds:         { a, b, order }[], // 0-based atom indices; order 4 = aromatic (SDF)
 *     properties:    { [key]: string }, // SDF data items
 *     atomNames?, bfactors?, resName?, chainId?, resSeq?   // PDB only
 *   }
 *
 * AIMNet2 has no implicit-hydrogen mode: structures must carry explicit hydrogens and
 * the correct total charge. `validateExplicitHydrogens` flags the common mistakes.
 */
import { symbolToZ, zToSymbol } from "./constants.js";

const lines = (text) => String(text).replace(/\r\n?/g, "\n").split("\n");

function makeMol(title, numbers, coords, formalCharges, bonds, properties, extra = {}) {
  return {
    title,
    numbers,
    symbols: numbers.map(zToSymbol),
    coords: Float64Array.from(coords),
    charge: formalCharges.reduce((s, c) => s + c, 0),
    formalCharges,
    bonds,
    properties,
    ...extra,
  };
}

function flatCoords(mol) {
  const n = mol.numbers.length;
  const c = mol.coords;
  if (c == null) throw new Error("molecule has no coordinates");
  const flat = typeof c[0] === "number" ? Array.from(c) : Array.from(c).flatMap((r) => Array.from(r));
  if (flat.length !== 3 * n) throw new Error(`molecule has ${n} atoms but ${flat.length} coordinate values`);
  for (const v of flat) if (!Number.isFinite(v)) throw new Error("molecule has non-finite coordinates");
  return flat;
}

const fixed = (v, width, digits) => v.toFixed(digits).padStart(width);
const int = (v, width) => String(v).padStart(width);

// ---------------------------------------------------------------------------
// SDF / MOL V2000
// ---------------------------------------------------------------------------

// Atom-block charge code -> formal charge (4 is "doublet radical", charge 0).
const CHARGE_CODES = [0, 3, 2, 1, 0, -1, -2, -3];
/** Data item used to carry a total charge that cannot be expressed as per-atom formal charges. */
const TOTAL_CHARGE_KEY = "TOTAL_CHARGE";

function parseMolBlock(ls, what) {
  if (ls.length < 4) throw new Error(`${what}: truncated MOL block (no counts line)`);
  const counts = ls[3];
  if (/V3000/.test(counts)) throw new Error(`${what}: V3000 MOL blocks are not supported (convert to V2000)`);
  let nAtoms = parseInt(counts.slice(0, 3), 10);
  let nBonds = parseInt(counts.slice(3, 6), 10);
  if (!Number.isInteger(nAtoms) || !Number.isInteger(nBonds)) {
    const tok = counts.trim().split(/\s+/);
    nAtoms = parseInt(tok[0], 10);
    nBonds = parseInt(tok[1], 10);
  }
  if (!Number.isInteger(nAtoms) || nAtoms <= 0 || !Number.isInteger(nBonds) || nBonds < 0) {
    throw new Error(`${what}: invalid counts line "${counts}"`);
  }
  if (ls.length < 4 + nAtoms + nBonds) throw new Error(`${what}: file ends before ${nAtoms} atoms and ${nBonds} bonds were read`);

  const numbers = [];
  const coords = [];
  const formal = [];
  for (let i = 0; i < nAtoms; i++) {
    const l = ls[4 + i];
    let x = Number(l.slice(0, 10));
    let y = Number(l.slice(10, 20));
    let z = Number(l.slice(20, 30));
    let symbol = l.slice(31, 34).trim();
    let code = parseInt(l.slice(36, 39), 10);
    const fixedOk = l.length >= 32 && l.slice(0, 30).trim() !== "" && [x, y, z].every(Number.isFinite) && /^[A-Za-z]{1,2}$/.test(symbol);
    if (!fixedOk) {
      // Tolerate writers that do not honour the fixed columns.
      const tok = l.trim().split(/\s+/);
      [x, y, z] = tok.slice(0, 3).map(Number);
      symbol = tok[3] ?? "";
      code = parseInt(tok[5], 10);
    }
    if (![x, y, z].every(Number.isFinite)) throw new Error(`${what}: bad coordinates on atom line ${i + 1}: "${l}"`);
    let zNum;
    try {
      zNum = symbolToZ(symbol);
    } catch {
      throw new Error(`${what}: unsupported atom symbol "${symbol}" on atom line ${i + 1} (query atoms, R-groups and dummies cannot be evaluated)`);
    }
    numbers.push(zNum);
    coords.push(x, y, z);
    formal.push(Number.isInteger(code) && code >= 0 && code < CHARGE_CODES.length ? CHARGE_CODES[code] : 0);
  }

  const bonds = [];
  for (let i = 0; i < nBonds; i++) {
    const l = ls[4 + nAtoms + i];
    let a = parseInt(l.slice(0, 3), 10);
    let b = parseInt(l.slice(3, 6), 10);
    let order = parseInt(l.slice(6, 9), 10);
    if (![a, b, order].every(Number.isInteger)) [a, b, order] = l.trim().split(/\s+/).slice(0, 3).map((t) => parseInt(t, 10));
    if (![a, b, order].every(Number.isInteger) || a < 1 || b < 1 || a > nAtoms || b > nAtoms || a === b) {
      throw new Error(`${what}: invalid bond line ${i + 1}: "${l}"`);
    }
    bonds.push({ a: a - 1, b: b - 1, order });
  }

  // Property block. A molecule with any "M  CHG" (or "M  RAD") line takes ALL of its formal
  // charges from those lines; the atom-block codes are then superseded (CTfile specification).
  let sawChargeProps = false;
  let end = 4 + nAtoms + nBonds;
  for (; end < ls.length; end++) {
    const l = ls[end];
    if (/^M {2}END/.test(l)) {
      end++;
      break;
    }
    if (l.startsWith("$$$$") || l.startsWith(">")) break;
    if (/^M {2}(CHG|RAD)/.test(l)) {
      if (!sawChargeProps) formal.fill(0);
      sawChargeProps = true;
      if (!l.startsWith("M  CHG")) continue;
      const n = parseInt(l.slice(6, 9), 10);
      const tok = l.slice(9).trim().split(/\s+/).map((t) => parseInt(t, 10));
      if (!Number.isInteger(n) || tok.length < 2 * n || tok.slice(0, 2 * n).some((t) => !Number.isInteger(t))) {
        throw new Error(`${what}: malformed charge line "${l}"`);
      }
      for (let k = 0; k < n; k++) {
        const atom = tok[2 * k];
        if (atom < 1 || atom > nAtoms) throw new Error(`${what}: charge line refers to atom ${atom} of ${nAtoms}`);
        formal[atom - 1] = tok[2 * k + 1];
      }
    }
  }
  return { mol: makeMol(ls[0].trim(), numbers, coords, formal, bonds, {}), next: end };
}

function parseDataItems(ls, start, mol) {
  let i = start;
  for (; i < ls.length; i++) {
    if (ls[i].startsWith("$$$$")) return i + 1;
    const m = /^>.*<([^>]+)>/.exec(ls[i]);
    if (!m) continue;
    const value = [];
    for (i++; i < ls.length && ls[i].trim() !== "" && !ls[i].startsWith("$$$$") && !ls[i].startsWith(">"); i++) value.push(ls[i]);
    mol.properties[m[1]] = value.join("\n");
    if (i < ls.length && (ls[i].startsWith("$$$$") || ls[i].startsWith(">"))) i--;
  }
  return i;
}

/**
 * Parse every record of an SDF file (or a single MOL block). V2000 only.
 * @returns {object[]} molecules (see module header)
 */
export function parseSDFAll(text) {
  const ls = lines(text);
  const mols = [];
  let i = 0;
  while (i < ls.length) {
    if (ls.slice(i).every((l) => l.trim() === "")) break;
    const { mol, next } = parseMolBlock(ls.slice(i), `SDF record ${mols.length + 1}`);
    i = parseDataItems(ls, i + next, mol);
    // A total charge that the writer could not place on atoms (see writeSDF).
    const extra = mol.properties[TOTAL_CHARGE_KEY];
    if (extra !== undefined && mol.formalCharges.every((c) => c === 0)) {
      const q = Number(extra);
      if (!Number.isInteger(q)) throw new Error(`SDF record ${mols.length + 1}: <${TOTAL_CHARGE_KEY}> must be an integer, got "${extra}"`);
      mol.charge = q;
    }
    mols.push(mol);
  }
  if (mols.length === 0) throw new Error("SDF: no molecule found");
  return mols;
}

/**
 * Parse the first record of an SDF / MOL V2000 text.
 * `charge` is the exact sum of the formal charges: "M  CHG" lines when present (they
 * supersede the atom block), otherwise the atom-block charge codes.
 */
export function parseSDF(text) {
  return parseSDFAll(text)[0];
}

/**
 * Write one SDF record (V2000 MOL block + data items + "$$$$").
 *
 * Formal charges go into "M  CHG" lines. If the molecule carries a total `charge`
 * that its `formalCharges` do not add up to (e.g. it came from an XYZ file), the
 * total is written as a `<TOTAL_CHARGE>` data item, which `parseSDF` reads back.
 *
 * @param {object} mol molecule (numbers + coords required)
 * @param {object} [options]
 * @param {string} [options.title] first header line (defaults to mol.title)
 * @param {object} [options.properties] data items; merged over mol.properties
 */
export function writeSDF(mol, { title, properties } = {}) {
  const n = mol.numbers.length;
  if (n === 0) throw new Error("writeSDF: molecule has no atoms");
  if (n > 999) throw new Error("writeSDF: V2000 MOL blocks hold at most 999 atoms");
  const xyz = flatCoords(mol);
  const bonds = mol.bonds ?? [];
  const formal = mol.formalCharges ?? new Array(n).fill(0);
  if (formal.length !== n) throw new Error("writeSDF: formalCharges length does not match the number of atoms");
  const formalSum = formal.reduce((s, c) => s + c, 0);
  const total = mol.charge ?? formalSum;
  const props = { ...(mol.properties ?? {}), ...(properties ?? {}) };
  delete props[TOTAL_CHARGE_KEY];
  const useFormal = formalSum === total;
  if (!useFormal) {
    if (!Number.isInteger(total)) throw new Error(`writeSDF: total charge must be an integer, got ${total}`);
    props[TOTAL_CHARGE_KEY] = String(total);
  }

  const out = [String(title ?? mol.title ?? "").split("\n")[0], "  aimnet2-webgpu          3D", ""];
  out.push(`${int(n, 3)}${int(bonds.length, 3)}  0  0  0  0  0  0  0  0999 V2000`);
  for (let i = 0; i < n; i++) {
    const s = zToSymbol(mol.numbers[i]);
    out.push(`${fixed(xyz[3 * i], 10, 4)}${fixed(xyz[3 * i + 1], 10, 4)}${fixed(xyz[3 * i + 2], 10, 4)} ${s.padEnd(3)} 0  0  0  0  0  0  0  0  0  0  0  0`);
  }
  for (const { a, b, order } of bonds) out.push(`${int(a + 1, 3)}${int(b + 1, 3)}${int(order, 3)}  0`);
  if (useFormal) {
    const charged = formal.map((c, i) => [i + 1, c]).filter(([, c]) => c !== 0);
    for (let k = 0; k < charged.length; k += 8) {
      const chunk = charged.slice(k, k + 8);
      out.push(`M  CHG${int(chunk.length, 3)}${chunk.map(([i, c]) => `${int(i, 4)}${int(c, 4)}`).join("")}`);
    }
  }
  out.push("M  END");
  for (const [key, value] of Object.entries(props)) out.push(`>  <${key}>`, String(value), "");
  out.push("$$$$");
  return `${out.join("\n")}\n`;
}

// ---------------------------------------------------------------------------
// XYZ
// ---------------------------------------------------------------------------

/**
 * Parse the first frame of an XYZ file. The first column may be an element symbol
 * or an atomic number. The total charge is read from `charge=<int>` in the comment
 * line when present (0 otherwise).
 */
export function parseXYZ(text) {
  const ls = lines(text);
  const n = parseInt((ls[0] ?? "").trim(), 10);
  if (!Number.isInteger(n) || n <= 0) throw new Error(`XYZ: first line must be the atom count, got "${ls[0] ?? ""}"`);
  if (ls.length < n + 2) throw new Error(`XYZ: expected ${n} atom lines, file has ${Math.max(0, ls.length - 2)}`);
  const comment = ls[1] ?? "";
  const numbers = [];
  const coords = [];
  for (let i = 0; i < n; i++) {
    const tok = ls[2 + i].trim().split(/\s+/);
    if (tok.length < 4) throw new Error(`XYZ: atom line ${i + 1} is malformed: "${ls[2 + i]}"`);
    const xyz = tok.slice(1, 4).map(Number);
    if (!xyz.every(Number.isFinite)) throw new Error(`XYZ: bad coordinates on atom line ${i + 1}: "${ls[2 + i]}"`);
    const z = /^\d+$/.test(tok[0]) ? parseInt(tok[0], 10) : symbolToZ(tok[0]);
    zToSymbol(z);
    numbers.push(z);
    coords.push(...xyz);
  }
  const mol = makeMol(comment.trim(), numbers, coords, new Array(n).fill(0), [], {});
  const m = /\bcharge\s*[=:]\s*([+-]?\d+(?:\.\d+)?)/i.exec(comment);
  if (m) mol.charge = Number(m[1]);
  return mol;
}

/**
 * Write an XYZ file. The comment line always ends up containing `charge=<Q>` so the
 * total charge survives a round trip.
 * @param {object} mol
 * @param {object} [options]
 * @param {string} [options.comment] comment line (defaults to mol.title)
 * @param {number} [options.digits=8] decimals for coordinates
 */
export function writeXYZ(mol, { comment, digits = 8 } = {}) {
  const n = mol.numbers.length;
  const xyz = flatCoords(mol);
  let c = String(comment ?? mol.title ?? "").split("\n")[0];
  if (!/\bcharge\s*[=:]/i.test(c)) c = `${c}${c ? " " : ""}charge=${mol.charge ?? 0}`;
  const out = [String(n), c];
  for (let i = 0; i < n; i++) {
    out.push(`${zToSymbol(mol.numbers[i]).padEnd(2)} ${fixed(xyz[3 * i], digits + 8, digits)} ${fixed(xyz[3 * i + 1], digits + 8, digits)} ${fixed(xyz[3 * i + 2], digits + 8, digits)}`);
  }
  return `${out.join("\n")}\n`;
}

// ---------------------------------------------------------------------------
// PDB HETATM ligands
// ---------------------------------------------------------------------------

const WATER = new Set(["HOH", "WAT", "DOD", "H2O"]);

function pdbElement(line) {
  const col = line.slice(76, 78).trim();
  if (col && /^[A-Za-z]{1,2}$/.test(col)) return symbolToZ(col);
  // Fall back to the atom name: a name starting in column 13 is a two-letter element
  // (e.g. "CL1 ", "BR  "), one starting in column 14 a one-letter element (" C1 ").
  const raw = line.slice(12, 16);
  const letters = raw.replace(/[^A-Za-z]/g, "");
  if (raw[0] !== " " && letters.length >= 2) {
    try {
      return symbolToZ(letters.slice(0, 2));
    } catch {
      /* fall through to the one-letter interpretation */
    }
  }
  if (!letters) throw new Error(`PDB: cannot determine the element of atom "${raw}"`);
  return symbolToZ(letters[0]);
}

function pdbCharge(line) {
  const s = line.slice(78, 80).trim();
  if (!s) return 0;
  const m = /^(\d)([+-])$/.exec(s) ?? /^([+-])(\d)$/.exec(s);
  if (!m) return 0;
  const digit = Number(/\d/.exec(s)[0]);
  return s.includes("-") ? -digit : digit;
}

/**
 * Extract one ligand (HETATM residue) from a PDB file.
 *
 * Waters are ignored. If more than one HETATM residue matches, the call fails and
 * lists the candidates: pass `resName` / `chainId` / `resSeq` to choose. The total
 * charge is the sum of the PDB charge column (cols 79-80), which most files leave
 * blank -- set `mol.charge` yourself for ionic ligands.
 *
 * @param {string} text
 * @param {object} [options]
 * @param {string} [options.resName] residue name to select (e.g. "LIG")
 * @param {string} [options.chainId]
 * @param {number} [options.resSeq]
 * @param {boolean} [options.includeAtom=false] also consider ATOM records (ligands exported as ATOM)
 */
export function parsePDBLigand(text, { resName, chainId, resSeq, includeAtom = false } = {}) {
  const ls = lines(text);
  const residues = new Map();
  const serialToKey = new Map();
  const conect = [];
  for (const l of ls) {
    if (l.startsWith("ENDMDL")) break; // first model only
    const isHet = l.startsWith("HETATM");
    if (!isHet && !(includeAtom && l.startsWith("ATOM  "))) {
      if (l.startsWith("CONECT")) conect.push(l);
      continue;
    }
    const rn = l.slice(17, 20).trim();
    const ch = l.slice(21, 22).trim();
    const rs = parseInt(l.slice(22, 26), 10);
    if (WATER.has(rn.toUpperCase()) && resName === undefined) continue;
    if (resName !== undefined && rn !== resName) continue;
    if (chainId !== undefined && ch !== chainId) continue;
    if (resSeq !== undefined && rs !== resSeq) continue;
    const alt = l[16];
    const key = `${rn}|${ch}|${rs}|${l[26] ?? " "}`;
    if (!residues.has(key)) residues.set(key, { resName: rn, chainId: ch, resSeq: rs, atoms: [], alt: null });
    const res = residues.get(key);
    if (alt !== " " && alt !== undefined) {
      if (res.alt === null) res.alt = alt; // keep the first alternate location only
      if (alt !== res.alt) continue;
    }
    const xyz = [Number(l.slice(30, 38)), Number(l.slice(38, 46)), Number(l.slice(46, 54))];
    if (l.length < 54 || !xyz.every(Number.isFinite)) throw new Error(`PDB: bad coordinates in line "${l}"`);
    const b = Number(l.slice(60, 66));
    const serial = parseInt(l.slice(6, 11), 10);
    res.atoms.push({ name: l.slice(12, 16).trim(), z: pdbElement(l), xyz, formal: pdbCharge(l), bfactor: l.slice(60, 66).trim() !== "" && Number.isFinite(b) ? b : 0 });
    serialToKey.set(serial, { key, index: res.atoms.length - 1 });
  }
  if (residues.size === 0) {
    throw new Error(`PDB: no ${includeAtom ? "ATOM/HETATM" : "HETATM"} ligand atoms found${resName ? ` for residue "${resName}"` : ""}`);
  }
  if (residues.size > 1) {
    const list = [...residues.values()].map((r) => `${r.resName}:${r.chainId || "-"}:${r.resSeq}`).join(", ");
    throw new Error(`PDB: ${residues.size} ligand residues match (${list}); select one with { resName, chainId, resSeq }`);
  }
  const [[key, res]] = [...residues];
  const bondCount = new Map();
  for (const l of conect) {
    const a = serialToKey.get(parseInt(l.slice(6, 11), 10));
    if (!a || a.key !== key) continue;
    for (let c = 11; c + 5 <= Math.max(l.length, 16); c += 5) {
      const b = serialToKey.get(parseInt(l.slice(c, c + 5), 10));
      if (!b || b.key !== key || b.index === a.index) continue;
      const k = a.index < b.index ? `${a.index}-${b.index}` : `${b.index}-${a.index}`;
      bondCount.set(k, (bondCount.get(k) ?? 0) + 1);
    }
  }
  // Every bond is listed from both atoms; a double bond is listed twice from each.
  const bonds = [...bondCount].map(([k, count]) => {
    const [a, b] = k.split("-").map(Number);
    return { a, b, order: Math.max(1, Math.round(count / 2)) };
  });
  return makeMol(
    res.resName,
    res.atoms.map((a) => a.z),
    res.atoms.flatMap((a) => a.xyz),
    res.atoms.map((a) => a.formal),
    bonds,
    {},
    { atomNames: res.atoms.map((a) => a.name), bfactors: res.atoms.map((a) => a.bfactor), resName: res.resName, chainId: res.chainId, resSeq: res.resSeq },
  );
}

/**
 * Write a ligand as PDB HETATM records.
 *
 * @param {object} mol
 * @param {object} [options]
 * @param {ArrayLike<number>} [options.bfactors] per-atom values for the B-factor column, e.g.
 *   AIMNet2 partial charges for colouring in a molecular viewer (default: mol.bfactors or 0)
 * @param {string} [options.resName="LIG"] residue name (max 3 characters)
 * @param {string} [options.chainId="A"]
 * @param {number} [options.resSeq=1]
 * @param {string} [options.title] written as a REMARK line
 */
export function writePDB(mol, { bfactors, resName, chainId, resSeq, title } = {}) {
  const n = mol.numbers.length;
  if (n === 0) throw new Error("writePDB: molecule has no atoms");
  if (n > 99999) throw new Error("writePDB: too many atoms for the PDB format");
  const xyz = flatCoords(mol);
  const b = bfactors ?? mol.bfactors ?? new Array(n).fill(0);
  if (b.length !== n) throw new Error(`writePDB: bfactors has ${b.length} values for ${n} atoms`);
  const rn = String(resName ?? mol.resName ?? "LIG");
  if (rn.length === 0 || rn.length > 3) throw new Error(`writePDB: resName "${rn}" must be 1-3 characters`);
  const ch = String(chainId ?? mol.chainId ?? "A").slice(0, 1) || "A";
  const rs = resSeq ?? mol.resSeq ?? 1;
  const formal = mol.formalCharges ?? [];
  const counters = new Map();
  const out = [];
  const t = title ?? mol.title;
  if (t) out.push(`REMARK   1 ${String(t).split("\n")[0]}`.slice(0, 80));
  for (let i = 0; i < n; i++) {
    const sym = zToSymbol(mol.numbers[i]).toUpperCase();
    if (!Number.isFinite(b[i]) || b[i] <= -100 || b[i] >= 1000) throw new Error(`writePDB: B-factor ${b[i]} of atom ${i} does not fit the PDB column`);
    const k = (counters.get(sym) ?? 0) + 1;
    counters.set(sym, k);
    let name = mol.atomNames?.[i] ?? `${sym}${k}`;
    if (name.length > 4) name = name.slice(0, 4);
    // Two-letter elements start in column 13, one-letter elements in column 14.
    const padded = sym.length === 2 || name.length === 4 ? name.padEnd(4) : ` ${name.padEnd(3)}`;
    const q = formal[i] ? `${Math.abs(formal[i])}${formal[i] > 0 ? "+" : "-"}` : "  ";
    out.push(
      `HETATM${int(i + 1, 5)} ${padded} ${rn.padStart(3)} ${ch}${int(rs, 4)}    ` +
        `${fixed(xyz[3 * i], 8, 3)}${fixed(xyz[3 * i + 1], 8, 3)}${fixed(xyz[3 * i + 2], 8, 3)}${fixed(1, 6, 2)}${fixed(b[i], 6, 2)}          ${sym.padStart(2)}${q}`,
    );
  }
  const neighbors = Array.from({ length: n }, () => []);
  for (const { a, b: bb, order } of mol.bonds ?? []) {
    const times = order === 2 || order === 3 ? order : 1;
    for (let k = 0; k < times; k++) {
      neighbors[a].push(bb);
      neighbors[bb].push(a);
    }
  }
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < neighbors[i].length; k += 4) {
      out.push(`CONECT${int(i + 1, 5)}${neighbors[i].slice(k, k + 4).map((j) => int(j + 1, 5)).join("")}`);
    }
  }
  out.push("END");
  return `${out.join("\n")}\n`;
}

// ---------------------------------------------------------------------------
// Explicit-hydrogen sanity check
// ---------------------------------------------------------------------------

// Allowed valences of the neutral element (smallest first).
const VALENCES = { 5: [3], 6: [4], 7: [3, 5], 8: [2], 9: [1], 14: [4], 15: [3, 5], 16: [2, 4, 6], 17: [1], 33: [3, 5], 34: [2, 4, 6], 35: [1], 53: [1] };

/**
 * Heuristic check that a structure carries explicit hydrogens.
 *
 * AIMNet2 silently returns meaningless energies for hydrogen-stripped structures
 * (they look like polyradicals to the network), so call this on user input.
 *
 *   - with bond information (SDF, PDB with CONECT): every heavy atom's bond-order sum
 *     (aromatic = 1.5) is compared with the lowest standard valence of the element, adjusted
 *     for its formal charge (N+ 4, O- 1, B- 4, ...); a deficit means missing hydrogens -> not ok
 *   - without bond information (XYZ): only "no hydrogen at all in a molecule containing
 *     C, N or O" can be detected -> not ok. This also flags the few genuinely hydrogen-free
 *     molecules (CO2, CCl4), so treat the result as a warning to show, not as a hard error.
 *
 * @returns {{ ok: boolean, warnings: string[], missing: {atom: number, symbol: string, deficit: number}[],
 *   hydrogenCount: number, heavyCount: number }}
 */
export function validateExplicitHydrogens(mol) {
  const n = mol.numbers.length;
  const hydrogenCount = mol.numbers.filter((z) => z === 1).length;
  const heavyCount = n - hydrogenCount;
  const warnings = [];
  const missing = [];
  const bonds = mol.bonds ?? [];
  if (bonds.length === 0) {
    if (hydrogenCount === 0 && mol.numbers.some((z) => z === 6 || z === 7 || z === 8)) {
      warnings.push("Structure has no hydrogen atoms. AIMNet2 requires explicit hydrogens; add them before evaluating.");
    }
  } else {
    const sum = new Float64Array(n);
    for (const { a, b, order } of bonds) {
      const o = order === 4 ? 1.5 : order >= 1 && order <= 3 ? order : 1;
      sum[a] += o;
      sum[b] += o;
    }
    for (let i = 0; i < n; i++) {
      const allowed = VALENCES[mol.numbers[i]];
      if (!allowed) continue;
      const fc = mol.formalCharges?.[i] ?? 0;
      // Group 15-17 cations gain a bond and anions lose one (N+ 4, O- 1); boron does the
      // opposite (B- 4); carbon and silicon lose a bond for either sign.
      const group = { 5: 13, 6: 14, 14: 14 }[mol.numbers[i]] ?? 15;
      const expected = group === 13 ? allowed[0] - fc : group === 14 ? allowed[0] - Math.abs(fc) : allowed[0] + fc;
      const have = Math.floor(sum[i] + 0.5 + 1e-9);
      if (have < expected) missing.push({ atom: i, symbol: zToSymbol(mol.numbers[i]), deficit: expected - have });
    }
    if (missing.length > 0) {
      const total = missing.reduce((s, m) => s + m.deficit, 0);
      const first = missing.slice(0, 5).map((m) => `${m.symbol}${m.atom + 1} (-${m.deficit})`).join(", ");
      warnings.push(
        `About ${total} hydrogen(s) appear to be missing on ${missing.length} atom(s): ${first}${missing.length > 5 ? ", ..." : ""}. ` +
          "AIMNet2 requires explicit hydrogens; add them before evaluating.",
      );
    }
  }
  return { ok: warnings.length === 0, warnings, missing, hydrogenCount, heavyCount };
}
