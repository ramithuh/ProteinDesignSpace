// PDB / mmCIF preprocessing that reproduces the upstream StaB-ddG pipeline:
//   complex  = stabddg.mpnn_utils.parse_PDB(file) + featurize
//   binders  = stabddg.utils.extract_chains (Biopython PDBParser + PDBIO) + parse_PDB + featurize
//   mutants  = stabddg.ppi_dataset.PPIDataset.mutations_to_seq
// Everything works on one structure string; no intermediate files are needed.
export const ALPHABET = "ACDEFGHIKLMNPQRSTVWYX";
const CANONICAL = ALPHABET.slice(0, 20);
// parse_PDB chain order: init_alphabet + extra_alphabet.
export const CHAIN_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
  .split("")
  .concat(Array.from({ length: 300 }, (_, i) => String(i)));
const CHAIN_RANK = new Map(CHAIN_ALPHABET.map((c, i) => [c, i]));
// parse_PDB_biounits alphabets: unknown residue names and numbering gaps become "-".
const AA3 = Object.fromEntries(
  "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL"
    .split(" ")
    .map((a, i) => [a, "ARNDCQEGHILKMFPSTWYV"[i]]),
);
const BACKBONE = ["N", "CA", "C", "O"];
export const DEFAULT_MAX_LENGTH = 8192;

const FLOAT = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
function pyFloat(s, what) {
  if (typeof s === "number") return s;
  const t = s.trim();
  if (!FLOAT.test(t)) throw new Error(`Invalid ${what}: "${s}"`);
  const x = Number(t);
  if (!Number.isFinite(x)) throw new Error(`Invalid ${what}: "${s}"`);
  return x;
}
function pyInt(s, what) {
  const t = s.trim();
  if (!/^[+-]?\d+$/.test(t)) throw new Error(`Invalid ${what}: "${s}"`);
  return Number(t);
}

// CIF 1.1 tokenization: quoted values, comments, and semicolon multiline fields.
export function cifTokens(text) {
  const out = [];
  const space = (c) => c === " " || c === "\n" || c === "\t" || c === "\r";
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (space(ch)) {
      i++;
      continue;
    }
    if (ch === "#") {
      while (i < text.length && text[i] !== "\n") i++;
      continue;
    }
    if (ch === ";" && (i === 0 || text[i - 1] === "\n")) {
      const start = ++i,
        end = text.indexOf("\n;", i);
      if (end < 0) throw new Error("Unterminated CIF text field");
      out.push(text.slice(start, end));
      i = end + 2;
      continue;
    }
    if (ch === '"' || ch === "'") {
      const start = ++i;
      while (
        i < text.length &&
        !(text[i] === ch && (i + 1 === text.length || space(text[i + 1])))
      )
        i++;
      if (i === text.length) throw new Error("Unterminated CIF quote");
      out.push(text.slice(start, i++));
      continue;
    }
    const start = i;
    while (i < text.length && !space(text[i])) i++;
    out.push(text.slice(start, i));
  }
  return out;
}
// _atom_site rows in file order. Author identifiers are preferred so that the
// numbering is the one a PDB file of the same entry carries.
function cifRows(text) {
  const t = cifTokens(text),
    rows = [];
  for (let i = 0; i < t.length; ) {
    if (t[i++] !== "loop_") continue;
    const cols = [];
    while (t[i]?.startsWith("_")) cols.push(t[i++]);
    if (!cols.length) throw new Error("Empty CIF loop");
    const atom = cols[0].startsWith("_atom_site.");
    const col = Object.fromEntries(
      cols.map((v, j) => [v.replace("_atom_site.", ""), j]),
    );
    while (i < t.length && !/^(loop_|stop_|data_|save_|_)/.test(t[i])) {
      if (i + cols.length > t.length)
        throw new Error("Incomplete CIF loop row");
      if (atom) {
        const get = (...names) => {
          for (const name of names) {
            const v = t[i + col[name]];
            if (v !== undefined && v !== "." && v !== "?") return v;
          }
          return "";
        };
        rows.push({
          het: get("group_PDB") === "HETATM",
          record: get("group_PDB"),
          atom: get("auth_atom_id", "label_atom_id"),
          altloc: get("label_alt_id") || " ",
          resname: get("auth_comp_id", "label_comp_id"),
          chain: get("auth_asym_id", "label_asym_id"),
          seq: get("auth_seq_id", "label_seq_id"),
          icode: get("pdbx_PDB_ins_code") || " ",
          xyz: [get("Cartn_x"), get("Cartn_y"), get("Cartn_z")],
          model: get("pdbx_PDB_model_num"),
        });
      }
      i += cols.length;
    }
  }
  return rows;
}

// ---- parse_PDB_biounits view of a file -------------------------------------
// Rows are { het, resname, chain, resField, atom, xyz } in file order.
function* pdbDirectRows(text) {
  for (let line of text.split("\n")) {
    line = line.trimEnd();
    if (line.slice(0, 6) === "HETATM" && line.slice(17, 20) === "MSE")
      line = line.replaceAll("HETATM", "ATOM  ").replaceAll("MSE", "MET");
    if (line.slice(0, 4) !== "ATOM") continue;
    yield {
      het: false,
      resname: line.slice(17, 20),
      chain: line.slice(21, 22),
      resField: line.slice(22, 27).trim(),
      atom: line.slice(12, 16).trim(),
      xyz: [line.slice(30, 38), line.slice(38, 46), line.slice(46, 54)],
    };
  }
}
function* cifDirectRows(rows) {
  for (const r of rows) {
    if (r.record !== "ATOM" && r.record !== "HETATM") continue;
    yield {
      het: r.het,
      resname: r.resname,
      chain: r.chain,
      resField: r.seq + r.icode.trim(),
      atom: r.atom,
      xyz: r.xyz,
    };
  }
}
// One pass of parse_PDB_biounits for every chain at once: first occurrence of a
// residue fixes its name, first occurrence of an atom fixes its coordinates.
function collectChains(rows, anyChain) {
  const chains = new Map();
  for (const r of rows) {
    let resname = r.resname;
    if (r.het) {
      if (resname.trim() !== "MSE" || resname.length > 3) continue;
      resname = "MET";
    }
    // parse_PDB only ever asks for chain IDs of its alphabet.
    if (!anyChain && !CHAIN_RANK.has(r.chain)) continue;
    const xyz = r.xyz.map((v) => pyFloat(v, "coordinate"));
    const field = r.resField;
    if (!field) throw new Error("Missing residue number");
    const alpha = /\p{L}$/u.test(field),
      resa = alpha ? field.slice(-1) : "",
      resn = pyInt(alpha ? field.slice(0, -1) : field, "residue number") - 1;
    let c = chains.get(r.chain);
    if (!c)
      chains.set(
        r.chain,
        (c = { min: Infinity, max: -Infinity, residues: new Map() }),
      );
    if (resn < c.min) c.min = resn;
    if (resn > c.max) c.max = resn;
    let group = c.residues.get(resn);
    if (!group) c.residues.set(resn, (group = new Map()));
    let res = group.get(resa);
    if (!res) group.set(resa, (res = { resname, atoms: new Map() }));
    if (!res.atoms.has(r.atom)) res.atoms.set(r.atom, xyz);
  }
  return chains;
}

// ---- Biopython view (extract_chains) ---------------------------------------
// Events are { type: "atom" | "model" | "endmdl" } in file order; parsing stops at
// the first END / CONECT record exactly like Bio.PDB.PDBParser.
function* pdbBioEvents(text) {
  for (const line of text.split(/\r\n|\r|\n/)) {
    if (!line.trim()) continue;
    const type = line.slice(0, 6);
    if (type === "ATOM  " || type === "HETATM") {
      if (line.length < 27) throw new Error(`Truncated atom record: "${line}"`);
      const seq = line.slice(22, 26).trim().split(/\s+/)[0];
      yield {
        type: "atom",
        het: type === "HETATM",
        fullname: line.slice(12, 16),
        altloc: line[16],
        resname: line.slice(17, 20).trim(),
        chain: line[21],
        resseq: pyInt(seq ?? "", "residue number"),
        icode: line[26],
        xyz: [line.slice(30, 38), line.slice(38, 46), line.slice(46, 54)],
      };
    } else if (type === "MODEL ") yield { type: "model" };
    else if (type === "ENDMDL") yield { type: "endmdl" };
    else if (type === "END   " || type === "CONECT") return;
  }
}
function* cifBioEvents(rows) {
  let model;
  for (const r of rows) {
    if (r.record !== "ATOM" && r.record !== "HETATM") continue;
    if (r.model !== model) {
      model = r.model;
      yield { type: "model" };
    }
    yield {
      type: "atom",
      het: r.het,
      fullname: r.atom,
      altloc: r.altloc[0],
      resname: r.resname,
      chain: r.chain,
      resseq: pyInt(r.seq, "residue number"),
      icode: r.icode[0],
      xyz: r.xyz,
    };
  }
}
// Python "%8.3f" % numpy.float32(x), parsed back the way parse_PDB reads it.
function pdbRoundTrip(value) {
  const x = Math.fround(value),
    v = Math.abs(x) * 1000, // exact: 24-bit significand times 1000
    floor = Math.floor(v),
    frac = v - floor;
  let n = frac > 0.5 || (frac === 0.5 && floor % 2 === 1) ? floor + 1 : floor;
  const negative = x < 0 || Object.is(x, -0);
  if (String(Math.floor(n / 1000)).length + 4 + (negative ? 1 : 0) > 8)
    throw new Error(`Coordinate ${value} does not fit a PDB column`);
  n /= 1000;
  return negative ? -n : n;
}
// Bio.PDB.StructureBuilder + PDBIO.save(select=chain.id in chains), expressed as
// the ATOM/HETATM rows that parse_PDB then reads from the written file.
function* extractRows(events, selected) {
  const models = [];
  let model = null,
    chain = null,
    chainId = null,
    residueKey = null,
    resname = null,
    residue = null; // variant receiving atoms; null/orphan drops them
  const newVariant = (name) => ({ resname: name, atoms: new Map() });
  function initResidue(e, field, key) {
    const slot = chain.get(key);
    if (field === " " && slot) {
      if (slot.disordered) {
        if (slot.variants.has(e.resname)) {
          // Biopython re-adds the residue here, fails, and keeps an orphan.
          residue = newVariant(e.resname);
        } else {
          residue = newVariant(e.resname);
          slot.variants.set(e.resname, residue);
        }
        return;
      }
      const only = slot.variants.values().next().value;
      if (only.resname === e.resname) {
        residue = only;
        return;
      }
      for (const entry of only.atoms.values())
        if (entry.plain || entry.alt.has(" ")) {
          residue = null; // "Blank altlocs in duplicate residue"
          return;
        }
      // Point mutation: the slot becomes a DisorderedResidue at the chain end.
      chain.delete(key);
      residue = newVariant(e.resname);
      slot.disordered = true;
      slot.variants.set(e.resname, residue);
      chain.set(key, slot);
      return;
    }
    residue = newVariant(e.resname);
    // A repeated hetero residue is "defined twice": its atoms go to an orphan.
    if (!slot)
      chain.set(key, {
        het: field !== " ",
        resseq: e.resseq,
        icode: e.icode,
        disordered: false,
        variants: new Map([[e.resname, residue]]),
      });
  }
  function initAtom(e) {
    if (!residue) return;
    const xyz = e.xyz.map((v) => pyFloat(v, "coordinate"));
    const stripped = e.fullname.trim();
    let name = stripped.split(/\s+/).length === 1 ? stripped : e.fullname;
    const atom = { name: stripped, fullname: e.fullname, xyz };
    let entry = residue.atoms.get(name);
    if (entry && entry.fullname !== e.fullname) {
      name = e.fullname;
      entry = residue.atoms.get(name);
    }
    if (e.altloc !== " ") {
      if (!entry)
        residue.atoms.set(name, {
          fullname: e.fullname,
          alt: new Map([[e.altloc, atom]]),
        });
      else if (entry.alt) entry.alt.set(e.altloc, atom);
      else {
        // Blank altLoc first, then a labelled one: both kept, moved to the end.
        residue.atoms.delete(name);
        residue.atoms.set(name, {
          fullname: e.fullname,
          alt: new Map([
            [e.altloc, atom],
            [" ", entry.plain],
          ]),
        });
      }
    } else if (!entry) residue.atoms.set(name, { fullname: e.fullname, plain: atom });
    // else "Atom defined twice": dropped
  }
  for (const e of events) {
    if (e.type === "model") {
      models.push((model = new Map()));
      chainId = residueKey = null;
      continue;
    }
    if (e.type === "endmdl") {
      model = null;
      chainId = residueKey = null;
      continue;
    }
    if (!model) models.push((model = new Map()));
    const field = !e.het
        ? " "
        : e.resname === "HOH" || e.resname === "WAT"
          ? "W"
          : "H_" + e.resname,
      // The parser tracks hetero residues as "H" regardless of their name.
      key = `${e.het ? (field === "W" ? "W" : "H") : " "}|${e.resseq}|${e.icode}`,
      slotKey = `${field}|${e.resseq}|${e.icode}`;
    // Coordinates are validated before any structure is built.
    e.xyz = e.xyz.map((v) => pyFloat(v, "coordinate"));
    if (chainId !== e.chain) {
      chainId = e.chain;
      if (!model.has(chainId)) model.set(chainId, new Map());
      chain = model.get(chainId);
      residueKey = key;
      resname = e.resname;
      initResidue(e, field, slotKey);
    } else if (residueKey !== key || resname !== e.resname) {
      residueKey = key;
      resname = e.resname;
      initResidue(e, field, slotKey);
    }
    initAtom(e);
  }
  const wanted = new Set(selected);
  for (const m of models)
    for (const [id, residues] of m) {
      if (!wanted.has(id)) continue;
      for (const slot of residues.values()) {
        if (slot.resseq > 9999 || slot.resseq < -999)
          throw new Error(
            `Residue number ${slot.resseq} exceeds the PDB format limit`,
          );
        const resField = (String(slot.resseq).padStart(4) + slot.icode).trim();
        for (const variant of slot.variants.values())
          for (const entry of variant.atoms.values()) {
            // DisorderedAtom children are written sorted by altLoc code.
            const atoms = entry.plain
              ? [entry.plain]
              : [...entry.alt.entries()]
                  .sort((a, b) => a[0].codePointAt(0) - b[0].codePointAt(0))
                  .map((x) => x[1]);
            for (const a of atoms)
              yield {
                het: slot.het,
                resname: variant.resname.padStart(3),
                chain: id,
                resField,
                atom: a.name,
                xyz: a.xyz.map(pdbRoundTrip),
              };
          }
      }
    }
}

// ---- featurize --------------------------------------------------------------
function normalizeChainList(chains, what = "chains") {
  const ids = typeof chains === "string" ? [...chains] : chains;
  if (
    !Array.isArray(ids) ||
    !ids.length ||
    ids.some((x) => typeof x !== "string" || !x || /[\s_]/.test(x)) ||
    new Set(ids).size !== ids.length
  )
    throw new Error(`${what} must be a nonempty list of distinct chain IDs`);
  return ids;
}
function detectFormat(text, format) {
  if (typeof text !== "string" || !text.trim())
    throw new Error("Structure text is empty");
  format = String(
    format ??
      (/^\s*(data_|#.*\n\s*data_)/.test(text) || text.includes("_atom_site.")
        ? "cif"
        : "pdb"),
  ).toLowerCase();
  if (!["pdb", "cif", "mmcif"].includes(format))
    throw new Error("Expected PDB or mmCIF");
  return format === "pdb" ? "pdb" : "cif";
}
function checkMaxLength(maxLength) {
  if (!Number.isSafeInteger(maxLength) || maxLength < 1)
    throw new Error("maxLength must be a positive integer");
}
// A reusable reader: the text is tokenized once for the complex and both binders.
export function readStructure(text, { format } = {}) {
  format = detectFormat(text, format);
  const rows = format === "cif" ? cifRows(text) : null;
  return {
    format,
    direct: () => (rows ? cifDirectRows(rows) : pdbDirectRows(text)),
    events: () => (rows ? cifBioEvents(rows) : pdbBioEvents(text)),
  };
}
function featurize(chainMap, anyChain, maxLength, source) {
  // parse_PDB visits its chain alphabet in order; mmCIF-only IDs follow in file order.
  const ids = [...chainMap.keys()].sort((a, b) => {
    const ai = CHAIN_RANK.get(a),
      bi = CHAIN_RANK.get(b);
    return ai !== undefined && bi !== undefined
      ? ai - bi
      : ai !== undefined
        ? -1
        : bi !== undefined
          ? 1
          : 0;
  });
  if (!ids.length) throw new Error("No protein ATOM records");
  let total = 0;
  for (const id of ids) {
    const c = chainMap.get(id);
    total += c.max - c.min + 1;
    if (total > maxLength)
      throw new Error(
        `Structure exceeds maxLength ${maxLength} (including numbering gaps)`,
      );
  }
  const L = total,
    X = new Float32Array(L * 12),
    atomMask = new Uint8Array(L * 4),
    S = new Int32Array(L),
    mask = new Float32Array(L),
    residue_idx = new Int32Array(L),
    chain_encoding_all = new Int32Array(L),
    residues = [],
    chainSeqs = {},
    chainOffsets = {};
  let sequence = "";
  // Insertion codes lengthen a chain beyond its numbering span.
  const grow = () => {
    throw new Error(`Structure exceeds maxLength ${maxLength}`);
  };
  const out = { X, atomMask, S, mask, residue_idx, chain_encoding_all };
  let index = 0;
  const push = (id, c, number, ins, res) => {
    if (index >= out.S.length) {
      if (index >= maxLength) grow();
      const n = Math.min(maxLength, Math.max(16, out.S.length * 2));
      for (const [k, per] of [
        ["X", 12],
        ["atomMask", 4],
        ["S", 1],
        ["mask", 1],
        ["residue_idx", 1],
        ["chain_encoding_all", 1],
      ]) {
        const next = new out[k].constructor(n * per);
        next.set(out[k]);
        out[k] = next;
      }
    }
    const aa = res ? (AA3[res.resname] ?? "-") : "-";
    let valid = true;
    for (let a = 0; a < 4; a++) {
      const xyz = res?.atoms.get(BACKBONE[a]);
      if (xyz) {
        out.X.set(xyz, index * 12 + a * 3);
        out.atomMask[index * 4 + a] = 1;
      } else valid = false;
    }
    // featurize: mask = isfinite(sum of the 12 coordinates), missing atoms zeroed.
    out.mask[index] = valid ? 1 : 0;
    out.S[index] = ALPHABET.includes(aa) ? ALPHABET.indexOf(aa) : 20;
    out.chain_encoding_all[index] = c;
    residues.push({
      index,
      chain: id,
      position: index - chainOffsets[id] + 1,
      number,
      ins,
      aa,
      missing: !res,
      valid,
    });
    sequence += aa;
    index++;
  };
  ids.forEach((id, ci) => {
    const c = chainMap.get(id),
      l0 = index;
    chainOffsets[id] = l0;
    for (let resn = c.min; resn <= c.max; resn++) {
      const group = c.residues.get(resn);
      if (!group) push(id, ci + 1, resn + 1, "", null);
      else
        for (const k of [...group.keys()].sort())
          push(id, ci + 1, resn + 1, k, group.get(k));
    }
    chainSeqs[id] = sequence.slice(l0);
    // residue_idx = 100*(c-1) + arange(l0, l1)
    for (let i = l0; i < index; i++) out.residue_idx[i] = 100 * ci + i;
  });
  const cut = (a, per) => (a.length === index * per ? a : a.slice(0, index * per));
  return {
    length: index,
    sequence,
    chains: ids,
    chainSeqs,
    chainOffsets,
    residues,
    source,
    X: cut(out.X, 12),
    atomMask: cut(out.atomMask, 4),
    S: cut(out.S, 1),
    mask: cut(out.mask, 1),
    chain_M: new Float32Array(index).fill(1),
    residue_idx: cut(out.residue_idx, 1),
    chain_encoding_all: cut(out.chain_encoding_all, 1),
  };
}
function fromReader(reader, chains, maxLength) {
  checkMaxLength(maxLength);
  const anyChain = reader.format === "cif";
  if (chains === undefined)
    return featurize(
      collectChains(reader.direct(), anyChain),
      anyChain,
      maxLength,
      "parse_PDB",
    );
  const ids = normalizeChainList(chains);
  if (!anyChain && ids.some((id) => id.length !== 1))
    throw new Error("PDB chain IDs are single characters");
  const map = collectChains(extractRows(reader.events(), ids), anyChain);
  for (const id of ids)
    if (!map.has(id)) throw new Error(`Chain not found: ${id}`);
  return featurize(map, anyChain, maxLength, "extract_chains+parse_PDB");
}
// chains omitted: the whole file as parse_PDB reads it (the upstream "complex").
// chains given: those chains as extract_chains writes them, then parse_PDB.
export function parseStructure(
  text,
  { format, chains, maxLength = DEFAULT_MAX_LENGTH } = {},
) {
  return fromReader(readStructure(text, { format }), chains, maxLength);
}
// "ABC_DE", ["ABC", "DE"] or [["A", "B", "C"], ["D", "E"]]
export function parseBindingChains(chains) {
  const parts = typeof chains === "string" ? chains.split("_") : chains;
  if (!Array.isArray(parts) || parts.length !== 2)
    throw new Error(
      'chains must name two binders, e.g. "AB_C" or [["A","B"],["C"]]',
    );
  const [a, b] = parts.map((p, i) => normalizeChainList(p, `binder${i + 1}`));
  if (a.some((id) => b.includes(id)))
    throw new Error("A chain cannot belong to both binders");
  return [a, b];
}
export function prepareBinding(
  text,
  { chains, format, maxLength = DEFAULT_MAX_LENGTH } = {},
) {
  const [chains1, chains2] = parseBindingChains(chains),
    reader = readStructure(text, { format }),
    complex = fromReader(reader, undefined, maxLength);
  for (const id of [...chains1, ...chains2])
    if (!complex.chains.includes(id)) throw new Error(`Chain not found: ${id}`);
  return {
    complex,
    binder1: fromReader(reader, chains1, maxLength),
    binder2: fromReader(reader, chains2, maxLength),
    chains: [chains1, chains2],
  };
}
export function prepareStability(
  text,
  { chains, format, maxLength = DEFAULT_MAX_LENGTH } = {},
) {
  return {
    domain: fromReader(readStructure(text, { format }), chains, maxLength),
  };
}

// ---- mutations ---------------------------------------------------------------
function parsePoint(m) {
  let wt, chain, position, mut;
  if (typeof m === "string") {
    // Upstream: wt = mut[0], chain = mut[1], position = int(mut[2:-1]), mutant = mut[-1].
    const match = /^([A-Za-z])(\S)(-?\d+)([A-Za-z])$/.exec(m.trim());
    if (!match)
      throw new Error(
        `Invalid mutation "${m}": expected <wt><chain><position><mut>, e.g. EA63Q`,
      );
    [, wt, chain, position, mut] = match;
    position = Number(position);
  } else if (m && typeof m === "object" && !Array.isArray(m)) {
    wt = m.wt ?? m.wildtype ?? m.from;
    chain = m.chain;
    position = m.position ?? m.pos;
    mut = m.mut ?? m.mutation ?? m.to;
  } else throw new Error("Mutation must be a string or an object");
  if (typeof chain !== "string" || !chain || /[\s_]/.test(chain))
    throw new Error(`Invalid mutation chain: ${JSON.stringify(chain)}`);
  for (const [aa, what] of [
    [wt, "wild-type"],
    [mut, "mutant"],
  ])
    if (typeof aa !== "string" || aa.length !== 1 || !CANONICAL.includes(aa))
      throw new Error(
        `Invalid ${what} amino acid ${JSON.stringify(aa)}: expected one of ${CANONICAL}`,
      );
  if (!Number.isSafeInteger(position) || position < 1)
    throw new Error(
      `Invalid mutation position ${JSON.stringify(position)}: expected a 1-based index into the chain sequence`,
    );
  return { wt, chain, position, mut, label: `${wt}${chain}${position}${mut}` };
}
// One entry per mutant. A string is a comma-separated multi-mutant ("EA63Q,QD30V");
// several mutants are separated by ";" or newlines, or given as an array whose
// items are strings, point objects { wt, chain, position, mut } or arrays of those.
export function parseMutations(spec) {
  let items;
  if (typeof spec === "string")
    items = spec
      .split(/[;\n]/)
      .map((s) => s.trim())
      .filter(Boolean);
  else if (Array.isArray(spec)) items = spec;
  else throw new Error("mutations must be a string or an array");
  if (!items.length) throw new Error("mutations must not be empty");
  return items.map((item) => {
    const points = (
      typeof item === "string"
        ? item.split(",")
        : Array.isArray(item)
          ? item
          : [item]
    ).map(parsePoint);
    if (!points.length) throw new Error("A mutant needs at least one mutation");
    const seen = new Set();
    for (const p of points) {
      const key = `${p.chain}|${p.position}`;
      if (seen.has(key))
        throw new Error(`Position mutated twice in one mutant: ${p.label}`);
      seen.add(key);
    }
    return { label: points.map((p) => p.label).join(","), mutations: points };
  });
}
function checkPoint(structure, p) {
  const seq = structure.chainSeqs[p.chain];
  if (p.position > seq.length)
    throw new Error(
      `Mutation ${p.label}: chain ${p.chain} has ${seq.length} residues`,
    );
  const found = seq[p.position - 1];
  if (found !== p.wt)
    throw new Error(
      `Mutation ${p.label}: wild-type mismatch, chain ${p.chain} position ${p.position} is ${found === "-" ? "a gap/unknown residue" : found}`,
    );
  return structure.chainOffsets[p.chain] + p.position - 1;
}
// Every mutated chain must exist in the structure the mutants are defined on.
export function validateMutations(structure, mutants) {
  if (!Array.isArray(mutants) || !mutants.length)
    throw new Error("mutations must not be empty");
  for (const mutant of mutants)
    for (const p of mutant.mutations) {
      if (!(p.chain in structure.chainSeqs))
        throw new Error(
          `Mutation ${p.label}: chain ${p.chain} is not in the structure (chains: ${structure.chains.join(", ")})`,
        );
      checkPoint(structure, p);
    }
  return mutants;
}
// mutations_to_seq: [N, L] alphabet indices; mutations on chains that are not part
// of this structure are skipped, exactly like the upstream binder sequences.
export function mutantSequences(structure, mutants) {
  const L = structure.length,
    S = new Int32Array(mutants.length * L);
  mutants.forEach((mutant, n) => {
    S.set(structure.S, n * L);
    for (const p of mutant.mutations) {
      if (!(p.chain in structure.chainSeqs)) continue;
      S[n * L + checkPoint(structure, p)] = ALPHABET.indexOf(p.mut);
    }
  });
  return S;
}
