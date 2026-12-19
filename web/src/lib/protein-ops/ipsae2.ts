// Pure-TS port of DunbrackLab/IPSAE2 (ipSAE2: directional PAE-based confidence scoring
// for biomolecular complexes — proteins, nucleic acids, small-molecule ligands, and ions).
//
// Upstream reference:
//   https://github.com/DunbrackLab/IPSAE2 (MIT License, Copyright (c) 2025-2026 Roland L. Dunbrack, Jr.)
//   Preprint: "Rēs ipSAE adhūc loquuntur: What the directionality of predicted aligned error
//   in cofolding models can tell us about scoring diverse molecular complexes" (Dunbrack Lab).
//
// Zero Node builtins, zero external dependencies — browser & Cloudflare Worker safe.

export type Ipsae2EntityType = 'prot' | 'nuc' | 'lig' | 'ion';

export const IPSAE2_TYPE_ORDER: Readonly<Record<Ipsae2EntityType, number>> = {
  prot: 0,
  nuc: 1,
  lig: 2,
  ion: 3,
};

export const IPSAE2_PROT_RESNAMES: ReadonlySet<string> = new Set([
  'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
  'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
  'SEC', 'PYL',
]);

export const IPSAE2_NUC_RESNAMES: ReadonlySet<string> = new Set([
  'A', 'C', 'G', 'U', 'I', 'N', 'DA', 'DC', 'DG', 'DT', 'DI', 'DU', 'DN',
]);

export const IPSAE2_DNA_RESNAMES: ReadonlySet<string> = new Set([
  'DA', 'DC', 'DG', 'DT', 'DI', 'DU', 'DN',
]);

export const IPSAE2_RNA_RESNAMES: ReadonlySet<string> = new Set([
  'A', 'C', 'G', 'U', 'I', 'N',
]);

export const IPSAE2_ION_NAMES: ReadonlySet<string> = new Set([
  'LI', 'NA', 'K', 'RB', 'CS', 'MG', 'CA', 'SR', 'BA', 'MN', 'FE', 'FE2', 'FE3',
  'CO', 'NI', 'CU', 'CU1', 'CU2', 'ZN', 'CD', 'AL', 'GA', 'HG', 'PB',
  'F', 'CL', 'BR', 'IOD', 'I',
]);

export const IPSAE2_WATER_RESNAMES: ReadonlySet<string> = new Set(['HOH', 'WAT', 'DOD']);

export interface Ipsae2Atom {
  record: 'ATOM' | 'HETATM';
  chain: string;
  resnum: string;
  resname: string;
  atomName: string;
  element: string;
  x: number;
  y: number;
  z: number;
  type?: Ipsae2EntityType;
  tokenId?: number;
  unitKey?: string;
}

export interface Ipsae2Token {
  /** 1-based token identifier (1..N) matching PAE row/column index + 1. */
  tokenId: number;
  chain: string;
  resnum: string;
  resname: string;
  type: Ipsae2EntityType;
  atomName: string;
  frameValid: boolean;
  /** Optional explicit unit key; defaults to `scoredUnitKey(token)`. */
  unitKey?: string;
  tokenization?: 'atom' | 'residue';
  element?: string;
  x?: number;
  y?: number;
  z?: number;
}

export interface Ipsae2TokenMetadata {
  tokenChainIds?: readonly string[];
  tokenAsymId?: ArrayLike<number | string>;
  asymId?: ArrayLike<number | string>;
  atomToTokenIdx?: ArrayLike<number>;
  tokenHasFrame?: ArrayLike<boolean | number>;
  frameMask?: ArrayLike<boolean | number>;
}

export interface Ipsae2NativePair {
  chainI: string;
  chainJ: string;
  nativeIptm: number;
  directional: boolean;
}

export interface Ipsae2DirectionResult {
  score: number | null;
  ipae: number | null;
  n0: number | null;
  d0: number | null;
  nScoredContact: number | null;
  alignToken: string | null;
}

export interface Ipsae2PairRow {
  chn1: string;
  chn2: string;
  type1: string;
  type2: string;
  mol1: string;
  mol2: string;
  iptm: number | null;
  ipsae: number | null;
  ipsae12: number | null;
  ipsae21: number | null;
  ipsaeSource: 'ipsae12' | 'ipsae21' | 'NA';
  alignToken12: string | null;
  alignToken21: string | null;
  iPAE12: number | null;
  iPAE21: number | null;
  n0_12: number | null;
  n0_21: number | null;
  d0_12: number | null;
  d0_21: number | null;
  nScoredContact12: number | null;
  nScoredContact21: number | null;
  paeCutoff12: number | 'none' | 'NA';
  paeCutoff21: number | 'none' | 'NA';
  nativeIptm12: number | null;
  nativeIptm21: number | null;
  /** True when heavy-atom contact <= contactCutoff exists; null when contactsComputed is false. */
  inContact: boolean | null;
}

export interface Ipsae2Options {
  /** PAE cutoff in Å for scored protein/nucleic-acid units (default 10.0). Ignored for ligand/ion-only scored side. */
  paeCutoff?: number;
  /** Heavy-atom distance cutoff in Å for reporting contacting pairs (default 5.0). */
  contactCutoff?: number;
  /** Fixed d0 in Å for nucleic acids, ligands, and ions (default 2.0). */
  fixedD0?: number;
  /** Minimum protein d0 in Å (ipSAE2 default 2.0; legacy ipSAE v1 was 1.0). */
  proteinMinD0?: number;
  /** Optional fixed protein d0 override in Å (default null = length-dependent Yang & Skolnick formula). */
  proteinFixedD0?: number | null;
  /** Include non-contacting molecule pairs (default false; automatically true when no 3D atoms are supplied). */
  allPairs?: boolean;
  /** Virtual molecule groups (e.g. `['H+L']`, `['B+C']`, or extended `['H1+H2=Helix']`). */
  groups?: readonly string[];
  /** Named polymer region selections (e.g. `['A,B:1-2=PH', 'A:3-4=Kinase']`). */
  regions?: readonly string[];
  /** Optional native predictor pair ipTM records. */
  nativePairs?: readonly Ipsae2NativePair[];
}

export interface Ipsae2Result {
  pairs: Ipsae2PairRow[];
  /** False when no 3D atom coordinates were supplied (graceful allPairs fallback, never fake contacts). */
  contactsComputed: boolean;
  /** Highest directional pair `ipsae` across reported pairs, or null if none defined. */
  maxIpsae: number | null;
  /** Lowest directional pair `ipsae` across reported pairs, or null if none defined. */
  minIpsae: number | null;
  paeCutoff: number;
  contactCutoff: number;
  fixedD0: number;
  proteinMinD0: number;
  tokenPolicy?: string;
  framePolicy?: string;
}

export interface Ipsae2MoleculeGeometry {
  /** Flat interleaved [x0, y0, z0, x1, y1, z1, ...] heavy-atom coordinates. */
  xyz: Float64Array;
  /** Parallel array of scored unit keys (length = xyz.length / 3). */
  unitIds: string[];
  /** Axis-aligned bounding box minimum [minX, minY, minZ]. */
  lo: [number, number, number];
  /** Axis-aligned bounding box maximum [maxX, maxY, maxZ]. */
  hi: [number, number, number];
}

export interface Ipsae2MolecularObject {
  chn: string;
  mol: string;
  type: string;
  kind: 'chain' | 'region' | 'group';
  indices: number[];
  chains: string[];
  selection: string;
  name: string | null;
  key: string;
}

export type Ipsae2PaeInput = Float32Array | ArrayLike<number> | readonly (readonly number[])[];

interface PaeAccessor {
  dim: number;
  get(i: number, j: number): number;
}

function makePaeAccessor(pae: Ipsae2PaeInput): PaeAccessor {
  if (Array.isArray(pae) && pae.length > 0 && Array.isArray(pae[0])) {
    const rows = pae as readonly (readonly number[])[];
    const dim = rows.length;
    for (let i = 0; i < dim; i++) {
      if (!Array.isArray(rows[i]) || rows[i].length !== dim) {
        throw new Error(`PAE must be a nonempty square matrix; ragged row ${i}`);
      }
    }
    return {
      dim,
      get: (i, j) => Number(rows[i][j]),
    };
  }
  const flat = pae as ArrayLike<number>;
  if (!flat || flat.length === 0) {
    throw new Error('PAE must be a nonempty square matrix');
  }
  const dim = Math.round(Math.sqrt(flat.length));
  if (dim <= 0 || dim * dim !== flat.length) {
    throw new Error(`PAE must be a nonempty square matrix; got length ${flat.length}`);
  }
  return {
    dim,
    get: (i, j) => Number(flat[i * dim + j]),
  };
}

/**
 * Compute ipSAE2 protein length-dependent d0(n) in Å:
 *   d0(n) = max(minimum, 1.24 * cbrt(n - 15) - 1.8)
 * Returns `minimum` (default 2.0 Å in ipSAE2) when n < 1.
 */
export function computeProteinD0(n: number, minimum = 2.0): number {
  if (n < 1) return minimum;
  return Math.max(minimum, 1.24 * Math.cbrt(n - 15.0) - 1.8);
}

/**
 * Canonical scoring unit key: weights modified polymer residues once even when atom-tokenized,
 * while giving each ligand/ion token its own unit key.
 */
export function scoredUnitKey(
  token: Pick<Ipsae2Token, 'type' | 'chain' | 'resnum' | 'resname' | 'tokenId'>,
): string {
  if (token.type === 'prot' || token.type === 'nuc') {
    return `${token.chain}:res:${token.resnum}:${token.resname}`;
  }
  return `${token.chain}:token:${Math.trunc(token.tokenId)}`;
}

/**
 * Classify a single molecular chain given its distinct residue names and heavy-atom elements.
 * Matches `readers.py:classify` semantics.
 */
export function classifyEntityType(
  resnames: readonly string[],
  atomElements: readonly string[] = [],
  chainLabel = '?',
): Ipsae2EntityType {
  const hasProt = resnames.some((n) => IPSAE2_PROT_RESNAMES.has(n));
  const hasNuc = resnames.some((n) => IPSAE2_NUC_RESNAMES.has(n));
  if (hasProt && !hasNuc) return 'prot';
  if (hasNuc && !hasProt) return 'nuc';
  if (hasProt && hasNuc) {
    throw new Error(`Chain ${chainLabel} mixes protein and nucleic acid residues`);
  }
  if (resnames.length > 1) {
    throw new Error(
      `Chain ${chainLabel} has multiple nonpolymer residues. Split the molecules into unique chain IDs (one per ligand/ion).`,
    );
  }
  const resUpper = (resnames[0] ?? '').toUpperCase();
  const elUpper = (atomElements[0] ?? '').trim().toUpperCase();
  const isSingleAtom = atomElements.length === 1 || (atomElements.length === 0 && IPSAE2_ION_NAMES.has(resUpper));
  if (isSingleAtom && (IPSAE2_ION_NAMES.has(resUpper) || IPSAE2_ION_NAMES.has(elUpper))) {
    return 'ion';
  }
  return 'lig';
}

/**
 * Compact modeled-molecule description matching `scores.py:molecule_label`:
 *   prot -> `AA_${nResidues}`
 *   nuc  -> `DNA_${n}` | `RNA_${n}` | `NUC_${n}` | `NA_${n}`
 *   lig/ion -> unique resnames joined by `+` (or `-`)
 */
export function moleculeLabel(
  tokens: readonly Ipsae2Token[],
  chain: string,
  molType: Ipsae2EntityType,
): string {
  if (molType === 'prot' || molType === 'nuc') {
    const seenUnits = new Set<string>();
    const resnameSet = new Set<string>();
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      if (tok.chain !== chain) continue;
      const uk = tok.unitKey ?? scoredUnitKey(tok);
      if (seenUnits.has(uk)) continue;
      seenUnits.add(uk);
      resnameSet.add(String(tok.resname).toUpperCase());
    }
    const length = seenUnits.size;
    if (molType === 'prot') return `AA_${length}`;
    let hasDna = false;
    let hasRna = false;
    for (const rn of resnameSet) {
      if (IPSAE2_DNA_RESNAMES.has(rn)) hasDna = true;
      if (IPSAE2_RNA_RESNAMES.has(rn)) hasRna = true;
    }
    const kind = hasDna && hasRna ? 'NUC' : hasDna ? 'DNA' : hasRna ? 'RNA' : 'NA';
    return `${kind}_${length}`;
  }
  const seenRes: string[] = [];
  const seenSet = new Set<string>();
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok.chain !== chain) continue;
    const rn = String(tok.resname);
    if (!seenSet.has(rn)) {
      seenSet.add(rn);
      seenRes.push(rn);
    }
  }
  return seenRes.length > 0 ? seenRes.join('+') : '-';
}

function inferElementFromAtom(atomName: string, resname: string): string {
  const stripped = atomName.toUpperCase().replace(/^[0-9]+/, '');
  if (stripped.startsWith('H') || stripped.startsWith('D')) return 'H';
  const rnUpper = resname.toUpperCase();
  if (IPSAE2_ION_NAMES.has(rnUpper)) return rnUpper;
  return stripped.slice(0, 1);
}

function finalizeParsedAtoms(raw: Ipsae2Atom[]): Ipsae2Atom[] {
  if (raw.length === 0) {
    throw new Error('No coordinate atoms found in structure');
  }
  const heavy: Ipsae2Atom[] = [];
  for (let i = 0; i < raw.length; i++) {
    const a = raw[i];
    let el = a.element.trim();
    if (!el) {
      el = inferElementFromAtom(a.atomName, a.resname);
    }
    const elUpper = el.toUpperCase();
    if (elUpper === 'H' || elUpper === 'D') continue;
    heavy.push({ ...a, element: el });
  }
  if (heavy.length === 0) {
    throw new Error('No heavy coordinate atoms found in structure');
  }
  return heavy;
}

/**
 * Parse heavy atoms from a PDB string following `readers.py:read_atoms` rules:
 * stops at `ENDMDL`, keeps altLoc `"" | "A" | "1"`, drops water (`HOH/WAT/DOD`),
 * infers missing element symbols, and removes hydrogens/deuterium (`H`/`D`).
 */
export function parsePdbAtomsForIpsae2(pdbText: string): Ipsae2Atom[] {
  const lines = pdbText.split(/\r?\n/);
  const rows: Ipsae2Atom[] = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const rec = line.slice(0, 6).trim();
    if (rec === 'ENDMDL') break;
    if (rec !== 'ATOM' && rec !== 'HETATM') continue;
    const alt = line.slice(16, 17).trim();
    if (alt !== '' && alt !== 'A' && alt !== '1') continue;
    const resname = line.slice(17, 20).trim();
    if (IPSAE2_WATER_RESNAMES.has(resname)) continue;
    const chain = line.slice(21, 22).trim() || '_';
    const resnum = line.slice(22, 27).trim() || '1';
    const atomName = line.slice(12, 16).trim();
    const element = line.length >= 77 ? line.slice(76, 78).trim() : '';
    const x = parseFloat(line.slice(30, 38));
    const y = parseFloat(line.slice(38, 46));
    const z = parseFloat(line.slice(46, 54));
    rows.push({
      record: rec,
      chain,
      resnum,
      resname,
      atomName,
      element,
      x,
      y,
      z,
    });
  }
  return finalizeParsedAtoms(rows);
}

function cleanCifValue(raw: string | undefined): string {
  if (raw === undefined || raw === '.' || raw === '?') return '';
  if (
    raw.length >= 2 &&
    ((raw[0] === '"' && raw[raw.length - 1] === '"') ||
      (raw[0] === "'" && raw[raw.length - 1] === "'"))
  ) {
    return raw.slice(1, -1);
  }
  return raw;
}

function tokenizeCifLine(line: string): string[] {
  const out: string[] = [];
  const n = line.length;
  let i = 0;
  while (i < n) {
    while (i < n && (line[i] === ' ' || line[i] === '\t')) i++;
    if (i >= n || line[i] === '#') break;
    const ch = line[i];
    if (ch === '"' || ch === "'") {
      const quote = ch;
      const start = i;
      i++;
      while (i < n) {
        if (line[i] === quote && (i + 1 === n || line[i + 1] === ' ' || line[i + 1] === '\t')) {
          i++;
          break;
        }
        i++;
      }
      out.push(line.slice(start, i));
    } else {
      const start = i;
      while (i < n && line[i] !== ' ' && line[i] !== '\t') i++;
      out.push(line.slice(start, i));
    }
  }
  return out;
}

/**
 * Parse heavy atoms from an mmCIF `_atom_site` loop following `readers.py:read_atoms` rules.
 * Properly decodes quoted atom names (e.g., `"C1'"` -> `C1'`) and uses `label_asym_id` / `label_seq_id`.
 */
export function parseCifAtomsForIpsae2(cifText: string): Ipsae2Atom[] {
  const lines = cifText.split(/\r?\n/);
  const headers: string[] = [];
  let inAtomSiteLoop = false;
  let readingData = false;
  const rows: Ipsae2Atom[] = [];

  let idxGroup = -1;
  let idxAtom = -1;
  let idxComp = -1;
  let idxAsym = -1;
  let idxAuthAsym = -1;
  let idxSeq = -1;
  let idxAuthSeq = -1;
  let idxEl = -1;
  let idxAlt = -1;
  let idxX = -1;
  let idxY = -1;
  let idxZ = -1;

  const initIndices = () => {
    idxGroup = headers.indexOf('_atom_site.group_PDB');
    idxAtom = headers.indexOf('_atom_site.label_atom_id');
    idxComp = headers.indexOf('_atom_site.label_comp_id');
    idxAsym = headers.indexOf('_atom_site.label_asym_id');
    idxAuthAsym = headers.indexOf('_atom_site.auth_asym_id');
    idxSeq = headers.indexOf('_atom_site.label_seq_id');
    idxAuthSeq = headers.indexOf('_atom_site.auth_seq_id');
    idxEl = headers.indexOf('_atom_site.type_symbol');
    idxAlt = headers.indexOf('_atom_site.label_alt_id');
    idxX = headers.indexOf('_atom_site.Cartn_x');
    idxY = headers.indexOf('_atom_site.Cartn_y');
    idxZ = headers.indexOf('_atom_site.Cartn_z');
    if (
      idxGroup < 0 ||
      idxAtom < 0 ||
      idxComp < 0 ||
      idxAsym < 0 ||
      idxX < 0 ||
      idxY < 0 ||
      idxZ < 0
    ) {
      throw new Error('mmCIF missing required _atom_site fields');
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    if (trimmed === 'loop_') {
      if (readingData && inAtomSiteLoop) break;
      headers.length = 0;
      inAtomSiteLoop = false;
      readingData = false;
      continue;
    }
    if (trimmed.startsWith('_')) {
      if (readingData && inAtomSiteLoop) break;
      headers.push(trimmed.split(/\s+/)[0]);
      if (trimmed.startsWith('_atom_site.')) {
        inAtomSiteLoop = true;
      }
      continue;
    }
    if (!inAtomSiteLoop) continue;
    if (!readingData) {
      initIndices();
      readingData = true;
    }
    if (trimmed.startsWith('data_') || trimmed === 'stop_') break;
    const toks = tokenizeCifLine(trimmed);
    if (toks.length < headers.length) continue;

    const recordRaw = cleanCifValue(toks[idxGroup]);
    const record: 'ATOM' | 'HETATM' = recordRaw === 'HETATM' ? 'HETATM' : 'ATOM';
    const resname = cleanCifValue(toks[idxComp]);
    if (IPSAE2_WATER_RESNAMES.has(resname)) continue;
    const alt = idxAlt >= 0 ? cleanCifValue(toks[idxAlt]) : '';
    if (alt !== '' && alt !== 'A' && alt !== '1') continue;
    let seq = idxSeq >= 0 ? cleanCifValue(toks[idxSeq]) : '';
    if (!seq && idxAuthSeq >= 0) seq = cleanCifValue(toks[idxAuthSeq]);
    const chain =
      cleanCifValue(toks[idxAsym]) ||
      (idxAuthAsym >= 0 ? cleanCifValue(toks[idxAuthAsym]) : '') ||
      '_';
    const atomName = cleanCifValue(toks[idxAtom]);
    const element = idxEl >= 0 ? cleanCifValue(toks[idxEl]) : '';
    const x = parseFloat(cleanCifValue(toks[idxX]));
    const y = parseFloat(cleanCifValue(toks[idxY]));
    const z = parseFloat(cleanCifValue(toks[idxZ]));

    rows.push({
      record,
      chain,
      resnum: seq || '1',
      resname,
      atomName,
      element,
      x,
      y,
      z,
    });
  }

  return finalizeParsedAtoms(rows);
}

function residueKeyOf(atom: Pick<Ipsae2Atom, 'chain' | 'resnum' | 'resname'>): string {
  return `${atom.chain}\0${atom.resnum}\0${atom.resname}`;
}

/**
 * Classify all atoms by chain molecular type (`prot` | `nuc` | `lig` | `ion`), matching `readers.py:classify`.
 */
export function classifyAtomsForIpsae2(atoms: readonly Ipsae2Atom[]): Ipsae2Atom[] {
  // Collect unique residues per chain in appearance order, plus atom lists per chain & per residue.
  const chainOrder: string[] = [];
  const chainResKeys = new Map<string, string[]>();
  const chainResSet = new Map<string, Set<string>>();
  const chainResNames = new Map<string, string[]>();
  const chainAtoms = new Map<string, Ipsae2Atom[]>();
  const resAtoms = new Map<string, Ipsae2Atom[]>();

  for (let i = 0; i < atoms.length; i++) {
    const a = atoms[i];
    const rk = residueKeyOf(a);
    let ca = chainAtoms.get(a.chain);
    if (!ca) {
      ca = [];
      chainAtoms.set(a.chain, ca);
      chainOrder.push(a.chain);
      chainResKeys.set(a.chain, []);
      chainResSet.set(a.chain, new Set());
      chainResNames.set(a.chain, []);
    }
    ca.push(a);

    let ra = resAtoms.get(rk);
    if (!ra) {
      ra = [];
      resAtoms.set(rk, ra);
    }
    ra.push(a);

    const rset = chainResSet.get(a.chain)!;
    if (!rset.has(rk)) {
      rset.add(rk);
      chainResKeys.get(a.chain)!.push(rk);
      chainResNames.get(a.chain)!.push(a.resname);
    }
  }

  const chainTypes = new Map<string, Ipsae2EntityType>();
  for (const chain of chainOrder) {
    const names = chainResNames.get(chain)!;
    const g = chainAtoms.get(chain)!;
    const ctype = classifyEntityType(
      names,
      g.map((a) => a.element),
      chain,
    );
    chainTypes.set(chain, ctype);
  }

  // Reject single-atom HETATM ions sharing a protein chain.
  for (const chain of chainOrder) {
    if (chainTypes.get(chain) !== 'prot') continue;
    const rkeys = chainResKeys.get(chain)!;
    for (const rk of rkeys) {
      const g = resAtoms.get(rk)!;
      const rn = g[0].resname;
      if (
        !IPSAE2_PROT_RESNAMES.has(rn) &&
        g.length === 1 &&
        g[0].record === 'HETATM' &&
        IPSAE2_ION_NAMES.has(g[0].element.trim().toUpperCase())
      ) {
        throw new Error(
          `Ion ${rn} shares protein chain ${chain}; use unique per-molecule chain IDs`,
        );
      }
    }
  }

  return atoms.map((a) => ({
    ...a,
    type: chainTypes.get(a.chain)!,
  }));
}

interface TokenCandidateBuild {
  tokens: Ipsae2Token[];
  atomToToken: Int32Array; // 1-based token_id per atom
}

function buildTokenCandidates(
  atoms: readonly Ipsae2Atom[],
  modMode: 'atom' | 'residue',
  ligandMode: 'atom' | 'residue' | 'chain',
): TokenCandidateBuild {
  // Group atom indices by residue_key in appearance order (matching pandas groupby(sort=False))
  const resOrder: string[] = [];
  const resIndices = new Map<string, number[]>();
  for (let i = 0; i < atoms.length; i++) {
    const rk = residueKeyOf(atoms[i]);
    let list = resIndices.get(rk);
    if (!list) {
      list = [];
      resIndices.set(rk, list);
      resOrder.push(rk);
    }
    list.push(i);
  }

  const tokens: Ipsae2Token[] = [];
  const atomToToken = new Int32Array(atoms.length);

  for (const rk of resOrder) {
    const idxs = resIndices.get(rk)!;
    const first = atoms[idxs[0]];
    const ctype = first.type!;
    const modified =
      (ctype === 'prot' && !IPSAE2_PROT_RESNAMES.has(first.resname)) ||
      (ctype === 'nuc' && !IPSAE2_NUC_RESNAMES.has(first.resname));

    let atomTokens =
      ((ctype === 'lig' || ctype === 'ion') && ligandMode === 'atom') ||
      (modified && modMode === 'atom');
    if ((ctype === 'lig' || ctype === 'ion') && ligandMode === 'chain') {
      atomTokens = false;
    }

    const chunks: number[][] = atomTokens ? idxs.map((idx) => [idx]) : [idxs];
    for (const chunk of chunks) {
      let rep = atoms[chunk[0]];
      if (chunk.length > 1) {
        const choices =
          ctype === 'prot' ? ['CA', 'C', 'N'] : ctype === 'nuc' ? ["C3'", 'C3*', 'P'] : [];
        for (const wanted of choices) {
          const found = chunk.find((idx) => atoms[idx].atomName === wanted);
          if (found !== undefined) {
            rep = atoms[found];
            break;
          }
        }
      }
      const tokenId = tokens.length + 1;
      const tokenization: 'atom' | 'residue' =
        chunk.length === 1 && (atomTokens || ctype === 'lig' || ctype === 'ion')
          ? 'atom'
          : 'residue';
      const tok: Ipsae2Token = {
        tokenId,
        chain: first.chain,
        resnum: first.resnum,
        resname: first.resname,
        type: ctype,
        tokenization,
        atomName: rep.atomName,
        element: rep.element,
        x: rep.x,
        y: rep.y,
        z: rep.z,
        frameValid: false,
      };
      tok.unitKey = scoredUnitKey(tok);
      tokens.push(tok);
      for (const idx of chunk) {
        atomToToken[idx] = tokenId;
      }
    }
  }

  return { tokens, atomToToken };
}

function extractMetadataChains(
  metadata: Ipsae2TokenMetadata | undefined,
  n: number,
): { values: string[]; mode: 'names' | 'index' } | null {
  if (!metadata) return null;
  if (metadata.tokenChainIds && metadata.tokenChainIds.length === n) {
    return { values: Array.from(metadata.tokenChainIds, String), mode: 'names' };
  }
  for (const asym of [metadata.tokenAsymId, metadata.asymId]) {
    if (asym && asym.length === n) {
      const values: string[] = new Array(n);
      for (let i = 0; i < n; i++) values[i] = String(asym[i]);
      return { values, mode: 'index' };
    }
  }
  return null;
}

function computeFrameValidity(
  atoms: readonly Ipsae2Atom[],
  tokens: Ipsae2Token[],
  metadata?: Ipsae2TokenMetadata,
): string {
  const candidates: Array<[string, ArrayLike<boolean | number> | undefined]> = [
    ['token_has_frame', metadata?.tokenHasFrame],
    ['frame_mask', metadata?.frameMask],
  ];
  for (const [sourceKey, sourceMask] of candidates) {
    if (sourceMask && sourceMask.length === tokens.length) {
      for (let i = 0; i < tokens.length; i++) {
        tokens[i].frameValid = Boolean(sourceMask[i]) && tokens[i].type !== 'ion';
      }
      return `source:${sourceKey}`;
    }
  }

  const byRes = new Map<string, Ipsae2Atom[]>();
  for (let i = 0; i < atoms.length; i++) {
    const rk = residueKeyOf(atoms[i]);
    let list = byRes.get(rk);
    if (!list) {
      list = [];
      byRes.set(rk, list);
    }
    list.push(atoms[i]);
  }

  for (let t = 0; t < tokens.length; t++) {
    const tok = tokens[t];
    if (tok.type === 'ion') {
      tok.frameValid = false;
      continue;
    }
    const g = byRes.get(residueKeyOf(tok));
    if (!g || g.length < 3) {
      tok.frameValid = false;
      continue;
    }
    let p0x = 0;
    let p0y = 0;
    let p0z = 0;
    let p1x = 0;
    let p1y = 0;
    let p1z = 0;
    let p2x = 0;
    let p2y = 0;
    let p2z = 0;

    if (tok.tokenization === 'residue' && (tok.type === 'prot' || tok.type === 'nuc')) {
      const req = tok.type === 'prot' ? (['N', 'CA', 'C'] as const) : (["C1'", "C3'", "C4'"] as const);
      const pos = new Map<string, Ipsae2Atom>();
      for (let i = 0; i < g.length; i++) {
        pos.set(g[i].atomName, g[i]);
      }
      const a0 = pos.get(req[0]);
      const a1 = pos.get(req[1]);
      const a2 = pos.get(req[2]);
      if (!a0 || !a1 || !a2) {
        tok.frameValid = false;
        continue;
      }
      p0x = a0.x; p0y = a0.y; p0z = a0.z;
      p1x = a1.x; p1y = a1.y; p1z = a1.z;
      p2x = a2.x; p2y = a2.y; p2z = a2.z;
    } else {
      const ox = tok.x ?? g[0].x;
      const oy = tok.y ?? g[0].y;
      const oz = tok.z ?? g[0].z;
      const others: Array<{ dist: number; x: number; y: number; z: number }> = [];
      for (let i = 0; i < g.length; i++) {
        const dx = g[i].x - ox;
        const dy = g[i].y - oy;
        const dz = g[i].z - oz;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 1e-5) {
          others.push({ dist, x: g[i].x, y: g[i].y, z: g[i].z });
        }
      }
      if (others.length < 2) {
        tok.frameValid = false;
        continue;
      }
      others.sort((a, b) => a.dist - b.dist);
      p0x = ox; p0y = oy; p0z = oz;
      p1x = others[0].x; p1y = others[0].y; p1z = others[0].z;
      p2x = others[1].x; p2y = others[1].y; p2z = others[1].z;
    }

    const ux = p1x - p0x;
    const uy = p1y - p0y;
    const uz = p1z - p0z;
    const vx = p2x - p0x;
    const vy = p2y - p0y;
    const vz = p2z - p0z;
    const cx = uy * vz - uz * vy;
    const cy = uz * vx - ux * vz;
    const cz = ux * vy - uy * vx;
    tok.frameValid = Math.sqrt(cx * cx + cy * cy + cz * cz) > 1e-4;
  }

  return 'inferred:geometry';
}

/**
 * Reconstruct predictor token table and frame validity from classified heavy atoms + PAE dimension,
 * matching `readers.py:infer_tokens` + `_frame_validity`.
 */
export function inferTokensFromAtomsAndPae(
  classifiedAtoms: readonly Ipsae2Atom[],
  paeDim: number,
  metadata?: Ipsae2TokenMetadata,
): {
  atoms: Ipsae2Atom[];
  tokens: Ipsae2Token[];
  tokenPolicy: string;
  framePolicy: string;
} {
  const atoms = classifiedAtoms.every((a) => a.type !== undefined)
    ? classifiedAtoms
    : classifyAtomsForIpsae2(classifiedAtoms);

  const chainMeta = extractMetadataChains(metadata, paeDim);

  // Count residue sizes and canonical/modified/ligand totals
  const resOrder: string[] = [];
  const resCounts = new Map<string, number>();
  const resFirst = new Map<string, Ipsae2Atom>();
  for (let i = 0; i < atoms.length; i++) {
    const a = atoms[i];
    const rk = residueKeyOf(a);
    const prev = resCounts.get(rk);
    if (prev === undefined) {
      resOrder.push(rk);
      resCounts.set(rk, 1);
      resFirst.set(rk, a);
    } else {
      resCounts.set(rk, prev + 1);
    }
  }

  let nCanonical = 0;
  let modCount = 0;
  let modAtoms = 0;
  let ligCount = 0;
  let ligAtoms = 0;
  for (const rk of resOrder) {
    const first = resFirst.get(rk)!;
    const size = resCounts.get(rk)!;
    if (first.type === 'prot' || first.type === 'nuc') {
      const isCanon =
        first.type === 'prot'
          ? IPSAE2_PROT_RESNAMES.has(first.resname)
          : IPSAE2_NUC_RESNAMES.has(first.resname);
      if (!isCanon) {
        modCount++;
        modAtoms += size;
      } else {
        nCanonical++;
      }
    } else {
      ligCount++;
      ligAtoms += size;
    }
  }

  const built = new Map<string, TokenCandidateBuild>();
  const matches: Array<{
    m: 'atom' | 'residue';
    l: 'atom' | 'residue' | 'chain';
    build: TokenCandidateBuild;
  }> = [];
  const descriptions: string[] = [];

  for (const m of ['atom', 'residue'] as const) {
    for (const l of ['atom', 'residue', 'chain'] as const) {
      const estimated =
        nCanonical + (m === 'atom' ? modAtoms : modCount) + (l === 'atom' ? ligAtoms : ligCount);
      descriptions.push(`modified=${m},ligand=${l}: ${estimated} tokens`);
      if (estimated !== paeDim) continue;
      const effKey = `${modCount ? m : 'none'}|${ligCount ? l : 'none'}`;
      let build = built.get(effKey);
      if (!build) {
        build = buildTokenCandidates(atoms, m, l);
        built.set(effKey, build);
      }
      if (chainMeta) {
        const chainSeq = build.tokens.map((t) => t.chain);
        if (chainMeta.mode === 'names') {
          let same = true;
          for (let i = 0; i < chainSeq.length; i++) {
            if (chainSeq[i] !== chainMeta.values[i]) {
              same = false;
              break;
            }
          }
          if (!same) continue;
        } else {
          const seenMeta: string[] = [];
          const seenMetaSet = new Set<string>();
          for (const c of chainMeta.values) {
            if (!seenMetaSet.has(c)) {
              seenMetaSet.add(c);
              seenMeta.push(c);
            }
          }
          const seenChains: string[] = [];
          const seenChainSet = new Set<string>();
          for (const c of chainSeq) {
            if (!seenChainSet.has(c)) {
              seenChainSet.add(c);
              seenChains.push(c);
            }
          }
          if (seenMeta.length !== seenChains.length) continue;
          const expected = new Map<string, string>();
          for (let i = 0; i < seenMeta.length; i++) {
            expected.set(seenMeta[i], seenChains[i]);
          }
          let same = true;
          for (let i = 0; i < chainSeq.length; i++) {
            if (expected.get(chainMeta.values[i]) !== chainSeq[i]) {
              same = false;
              break;
            }
          }
          if (!same) continue;
        }
      }
      matches.push({ m, l, build });
    }
  }

  if (matches.length === 0) {
    throw new Error(
      `No token mapping matches PAE dimensions/chain metadata (PAE=${paeDim}): ${descriptions.join('; ')}`,
    );
  }

  const signatures = new Set<string>();
  for (const { build } of matches) {
    const sig = build.tokens
      .map((t) => `${t.chain}\0${t.resnum}\0${t.resname}\0${t.atomName}`)
      .join('\n');
    signatures.add(sig);
  }
  if (signatures.size !== 1) {
    throw new Error(
      `Ambiguous token order: ${signatures.size} count-compatible mappings. Provide source token metadata.`,
    );
  }

  const chosen = matches[0];
  const tokens = chosen.build.tokens.map((t) => ({ ...t }));
  const atomToToken = chosen.build.atomToToken;

  if (metadata?.atomToTokenIdx && metadata.atomToTokenIdx.length === atoms.length) {
    let minVal = Infinity;
    let maxVal = -Infinity;
    let allInt = true;
    for (let i = 0; i < atoms.length; i++) {
      const v = Number(metadata.atomToTokenIdx[i]);
      if (!Number.isInteger(v)) {
        allInt = false;
        break;
      }
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
    if (allInt && minVal >= 0 && maxVal < tokens.length) {
      for (let i = 0; i < atoms.length; i++) {
        if (Number(metadata.atomToTokenIdx[i]) !== atomToToken[i] - 1) {
          throw new Error(
            'Predictor atom_to_token_idx metadata disagrees with inferred PAE token ordering',
          );
        }
      }
    }
  }

  const tokenUnitMap = new Map<number, string>();
  for (let i = 0; i < tokens.length; i++) {
    const uk = tokens[i].unitKey ?? scoredUnitKey(tokens[i]);
    tokens[i].unitKey = uk;
    tokenUnitMap.set(tokens[i].tokenId, uk);
  }

  const enrichedAtoms: Ipsae2Atom[] = atoms.map((a, idx) => {
    const tid = atomToToken[idx];
    return {
      ...a,
      tokenId: tid,
      unitKey: tokenUnitMap.get(tid)!,
    };
  });

  const framePolicy = computeFrameValidity(enrichedAtoms, tokens, metadata);
  return {
    atoms: enrichedAtoms,
    tokens,
    tokenPolicy: `modified=${chosen.m};ligand=${chosen.l}`,
    framePolicy,
  };
}

/**
 * Prepare heavy-atom geometry per chain for fast contact detection (`contacts.py:prepare_geometry`).
 */
export function prepareMoleculeGeometries(
  atoms: readonly Ipsae2Atom[],
  tokens?: readonly Ipsae2Token[],
): Map<string, Ipsae2MoleculeGeometry> {
  // Optional fallback lookup for unitKey when caller passes atoms without precomputed unitKey.
  let tokenLookupByAtom: Map<string, string> | null = null;
  let tokenLookupByRes: Map<string, string> | null = null;
  if (tokens && atoms.some((a) => !a.unitKey)) {
    tokenLookupByAtom = new Map();
    tokenLookupByRes = new Map();
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      const uk = tok.unitKey ?? scoredUnitKey(tok);
      const rk = `${tok.chain}\0${tok.resnum}\0${tok.resname}`;
      if (!tokenLookupByRes.has(rk)) tokenLookupByRes.set(rk, uk);
      tokenLookupByAtom.set(`${rk}\0${tok.atomName}`, uk);
    }
  }

  const byChain = new Map<string, Array<{ x: number; y: number; z: number; uk: string }>>();
  const chainOrder: string[] = [];

  for (let i = 0; i < atoms.length; i++) {
    const a = atoms[i];
    if (!byChain.has(a.chain)) {
      byChain.set(a.chain, []);
      chainOrder.push(a.chain);
    }
    const el = a.element.trim().toUpperCase();
    if (el === 'H' || el === 'D') continue;
    if (!Number.isFinite(a.x) || !Number.isFinite(a.y) || !Number.isFinite(a.z)) continue;

    let uk = a.unitKey;
    if (!uk) {
      const rk = `${a.chain}\0${a.resnum}\0${a.resname}`;
      if (a.type === 'prot' || a.type === 'nuc') {
        uk = `${a.chain}:res:${a.resnum}:${a.resname}`;
      } else if (tokenLookupByAtom?.has(`${rk}\0${a.atomName}`)) {
        uk = tokenLookupByAtom.get(`${rk}\0${a.atomName}`)!;
      } else if (tokenLookupByRes?.has(rk)) {
        uk = tokenLookupByRes.get(rk)!;
      } else if (a.tokenId !== undefined) {
        uk = `${a.chain}:token:${Math.trunc(a.tokenId)}`;
      } else {
        uk = `${a.chain}:res:${a.resnum}:${a.resname}`;
      }
    }
    byChain.get(a.chain)!.push({ x: a.x, y: a.y, z: a.z, uk });
  }

  const geometries = new Map<string, Ipsae2MoleculeGeometry>();
  for (const chain of chainOrder) {
    const list = byChain.get(chain)!;
    if (list.length === 0) {
      throw new Error(`Molecule ${chain} has no finite heavy-atom coordinates`);
    }
    const n = list.length;
    const xyz = new Float64Array(n * 3);
    const unitIds: string[] = new Array(n);
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < n; i++) {
      const p = list[i];
      xyz[i * 3] = p.x;
      xyz[i * 3 + 1] = p.y;
      xyz[i * 3 + 2] = p.z;
      unitIds[i] = p.uk;
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.z < minZ) minZ = p.z;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
      if (p.z > maxZ) maxZ = p.z;
    }
    geometries.set(chain, {
      xyz,
      unitIds,
      lo: [minX, minY, minZ],
      hi: [maxX, maxY, maxZ],
    });
  }
  return geometries;
}

/**
 * Exact inclusive heavy-atom contact units (`dist <= cutoff`) between two geometries
 * (`contacts.py:contact_units`). Uses AABB rejection + spatial hash grid for large complexes.
 */
export function resolveContactUnits(
  a: Ipsae2MoleculeGeometry,
  b: Ipsae2MoleculeGeometry,
  cutoff = 5.0,
): { contactsA: Set<string>; contactsB: Set<string> } {
  const contactsA = new Set<string>();
  const contactsB = new Set<string>();
  if (cutoff < 0) return { contactsA, contactsB };

  if (
    a.hi[0] + cutoff < b.lo[0] ||
    a.hi[1] + cutoff < b.lo[1] ||
    a.hi[2] + cutoff < b.lo[2] ||
    b.hi[0] + cutoff < a.lo[0] ||
    b.hi[1] + cutoff < a.lo[1] ||
    b.hi[2] + cutoff < a.lo[2]
  ) {
    return { contactsA, contactsB };
  }

  const nA = a.unitIds.length;
  const nB = b.unitIds.length;
  const aXyz = a.xyz;
  const bXyz = b.xyz;

  // Compute overlap region expanded by cutoff so we skip out-of-range atoms immediately.
  const ovMinX = Math.max(a.lo[0], b.lo[0]) - cutoff;
  const ovMinY = Math.max(a.lo[1], b.lo[1]) - cutoff;
  const ovMinZ = Math.max(a.lo[2], b.lo[2]) - cutoff;
  const ovMaxX = Math.min(a.hi[0], b.hi[0]) + cutoff;
  const ovMaxY = Math.min(a.hi[1], b.hi[1]) + cutoff;
  const ovMaxZ = Math.min(a.hi[2], b.hi[2]) + cutoff;

  if (nA * nB <= 65536) {
    for (let i = 0; i < nA; i++) {
      const ax = aXyz[i * 3];
      const ay = aXyz[i * 3 + 1];
      const az = aXyz[i * 3 + 2];
      if (ax < ovMinX || ax > ovMaxX || ay < ovMinY || ay > ovMaxY || az < ovMinZ || az > ovMaxZ) {
        continue;
      }
      const ua = a.unitIds[i];
      for (let j = 0; j < nB; j++) {
        const ub = b.unitIds[j];
        if (contactsA.has(ua) && contactsB.has(ub)) continue;
        const dx = ax - bXyz[j * 3];
        if (dx > cutoff || dx < -cutoff) continue;
        const dy = ay - bXyz[j * 3 + 1];
        if (dy > cutoff || dy < -cutoff) continue;
        const dz = az - bXyz[j * 3 + 2];
        if (dz > cutoff || dz < -cutoff) continue;
        if (Math.sqrt(dx * dx + dy * dy + dz * dz) <= cutoff) {
          contactsA.add(ua);
          contactsB.add(ub);
        }
      }
    }
    return { contactsA, contactsB };
  }

  // Spatial hash on the smaller overlap-filtered set with cell size = max(cutoff, 1e-6).
  const cellSize = Math.max(cutoff, 1e-6);
  const invCell = 1 / cellSize;
  const buildA = nA <= nB;
  const small = buildA ? a : b;
  const large = buildA ? b : a;
  const smallContacts = buildA ? contactsA : contactsB;
  const largeContacts = buildA ? contactsB : contactsA;

  const grid = new Map<string, number[]>();
  const sXyz = small.xyz;
  const nS = small.unitIds.length;
  for (let i = 0; i < nS; i++) {
    const sx = sXyz[i * 3];
    const sy = sXyz[i * 3 + 1];
    const sz = sXyz[i * 3 + 2];
    if (sx < ovMinX || sx > ovMaxX || sy < ovMinY || sy > ovMaxY || sz < ovMinZ || sz > ovMaxZ) {
      continue;
    }
    const cx = Math.floor(sx * invCell);
    const cy = Math.floor(sy * invCell);
    const cz = Math.floor(sz * invCell);
    const key = `${cx},${cy},${cz}`;
    let bucket = grid.get(key);
    if (!bucket) {
      bucket = [];
      grid.set(key, bucket);
    }
    bucket.push(i);
  }
  if (grid.size === 0) return { contactsA, contactsB };

  const lXyz = large.xyz;
  const nL = large.unitIds.length;
  for (let j = 0; j < nL; j++) {
    const lx = lXyz[j * 3];
    const ly = lXyz[j * 3 + 1];
    const lz = lXyz[j * 3 + 2];
    if (lx < ovMinX || lx > ovMaxX || ly < ovMinY || ly > ovMaxY || lz < ovMinZ || lz > ovMaxZ) {
      continue;
    }
    const ul = large.unitIds[j];
    const cx = Math.floor(lx * invCell);
    const cy = Math.floor(ly * invCell);
    const cz = Math.floor(lz * invCell);
    for (let dxC = -1; dxC <= 1; dxC++) {
      for (let dyC = -1; dyC <= 1; dyC++) {
        for (let dzC = -1; dzC <= 1; dzC++) {
          const bucket = grid.get(`${cx + dxC},${cy + dyC},${cz + dzC}`);
          if (!bucket) continue;
          for (let k = 0; k < bucket.length; k++) {
            const i = bucket[k];
            const us = small.unitIds[i];
            if (smallContacts.has(us) && largeContacts.has(ul)) continue;
            const dx = lx - sXyz[i * 3];
            const dy = ly - sXyz[i * 3 + 1];
            const dz = lz - sXyz[i * 3 + 2];
            if (Math.sqrt(dx * dx + dy * dy + dz * dz) <= cutoff) {
              smallContacts.add(us);
              largeContacts.add(ul);
            }
          }
        }
      }
    }
  }

  return { contactsA, contactsB };
}

function formatAlignToken(tok: Ipsae2Token, includeChain: boolean): string {
  const base = `${tok.resname}:${tok.resnum}:${tok.atomName}`;
  return includeChain ? `${tok.chain}/${base}` : base;
}

/**
 * Score a single direction: align on `alignedIdx` (filtering to `frameValid === true`),
 * score `scoredIdx` (grouping multi-token modified residues by `unitKey`).
 * Exact port of `scores.py:score_direction`.
 */
export function scoreIpsae2Direction(
  paeInput: Ipsae2PaeInput,
  tokens: readonly Ipsae2Token[],
  alignedIdx: readonly number[],
  scoredIdx: readonly number[],
  scoredContactUnits: ReadonlySet<string> | null,
  options: {
    paeCutoff?: number;
    fixedD0?: number;
    proteinMinD0?: number;
    includeChain?: boolean;
    proteinFixedD0?: number | null;
  } = {},
): Ipsae2DirectionResult {
  const pae = makePaeAccessor(paeInput);
  return scoreDirectionInternal(
    pae,
    tokens,
    alignedIdx,
    scoredIdx,
    scoredContactUnits,
    options.paeCutoff ?? 10.0,
    options.fixedD0 ?? 2.0,
    options.proteinMinD0 ?? 2.0,
    options.includeChain ?? false,
    options.proteinFixedD0 ?? null,
  );
}

function scoreDirectionInternal(
  pae: PaeAccessor,
  tokens: readonly Ipsae2Token[],
  alignedIdx: readonly number[],
  scoredIdx: readonly number[],
  scoredContactUnits: ReadonlySet<string> | null,
  paeCutoff: number,
  fixedD0: number,
  proteinMinD0: number,
  includeChain: boolean,
  proteinFixedD0: number | null,
): Ipsae2DirectionResult {
  const possible: number[] = [];
  for (let k = 0; k < alignedIdx.length; k++) {
    const i = alignedIdx[k];
    if (tokens[i]?.frameValid) possible.push(i);
  }
  if (possible.length === 0) {
    return { score: null, ipae: null, n0: null, d0: null, nScoredContact: null, alignToken: null };
  }

  const m = scoredIdx.length;
  const unitKeys: string[] = new Array(m);
  const uniqueUnits = new Set<string>();
  let useCutoff = false;
  let hasProtein = false;
  for (let k = 0; k < m; k++) {
    const tok = tokens[scoredIdx[k]];
    const uk = tok.unitKey ?? scoredUnitKey(tok);
    unitKeys[k] = uk;
    uniqueUnits.add(uk);
    if (tok.type === 'prot' || tok.type === 'nuc') useCutoff = true;
    if (tok.type === 'prot') hasProtein = true;
  }

  // Fast path: all scored units are distinct (standard polymer tokens + atom-tokenized ligands).
  if (uniqueUnits.size === m) {
    let bestScore = -1;
    let bestPosIdx = 0;
    let bestN0 = 0;
    let bestD0 = fixedD0;
    let bestIpae: number | null = null;
    let bestContacts: number | null = scoredContactUnits ? 0 : null;

    for (let p = 0; p < possible.length; p++) {
      const i = possible[p];
      let count = 0;
      let protCount = 0;

      // Pass 1: validate finiteness & count qualifying scored units (needed for d0).
      for (let k = 0; k < m; k++) {
        const j = scoredIdx[k];
        const v = pae.get(i, j);
        if (useCutoff) {
          if (Number.isFinite(v) && v <= paeCutoff) {
            count++;
            if (tokens[j].type === 'prot') protCount++;
          }
        } else {
          if (!Number.isFinite(v)) {
            throw new Error('Nonfinite ligand/ion PAE: cannot score the whole molecule');
          }
          count++;
          if (tokens[j].type === 'prot') protCount++;
        }
      }

      const d0 = hasProtein
        ? proteinFixedD0 !== null
          ? proteinFixedD0
          : computeProteinD0(protCount, proteinMinD0)
        : fixedD0;

      let mean = 0;
      let paeSum = 0;
      let contactCount = 0;
      if (count > 0) {
        let tmSum = 0;
        for (let k = 0; k < m; k++) {
          const j = scoredIdx[k];
          const v = pae.get(i, j);
          if (useCutoff && !(Number.isFinite(v) && v <= paeCutoff)) continue;
          const r = v / d0;
          tmSum += 1 / (1 + r * r);
          paeSum += v;
          if (scoredContactUnits && scoredContactUnits.has(unitKeys[k])) {
            contactCount++;
          }
        }
        mean = tmSum / count;
      }

      if (p === 0 || mean > bestScore) {
        bestScore = mean;
        bestPosIdx = p;
        bestN0 = count;
        bestD0 = d0;
        bestIpae = count > 0 ? paeSum / count : null;
        bestContacts = scoredContactUnits ? contactCount : null;
      }
    }

    const bestTok = tokens[possible[bestPosIdx]];
    return {
      score: bestScore,
      ipae: bestIpae,
      n0: bestN0,
      d0: bestD0,
      nScoredContact: bestContacts,
      alignToken: formatAlignToken(bestTok, includeChain),
    };
  }

  // Grouped path: modified polymer residues represented by multiple atom tokens share one unit_key.
  const groups = new Map<string, number[]>();
  const groupTypes = new Map<string, Ipsae2EntityType>();
  for (let k = 0; k < m; k++) {
    const j = scoredIdx[k];
    const key = unitKeys[k];
    let list = groups.get(key);
    if (!list) {
      list = [];
      groups.set(key, list);
      groupTypes.set(key, tokens[j].type);
    }
    list.push(j);
  }

  let best: Ipsae2DirectionResult | null = null;
  for (let p = 0; p < possible.length; p++) {
    const i = possible[p];
    const selectedVals: number[][] = [];
    const selectedKeys: string[] = [];

    for (const [key, idxs] of groups) {
      const vals: number[] = [];
      for (let q = 0; q < idxs.length; q++) {
        const v = pae.get(i, idxs[q]);
        if (useCutoff) {
          if (Number.isFinite(v) && v <= paeCutoff) vals.push(v);
        } else {
          if (!Number.isFinite(v)) {
            throw new Error('Nonfinite ligand/ion PAE: cannot score the whole molecule');
          }
          vals.push(v);
        }
      }
      if (vals.length > 0) {
        selectedVals.push(vals);
        selectedKeys.push(key);
      }
    }

    const n0 = selectedVals.length;
    let d0: number;
    if (hasProtein) {
      if (proteinFixedD0 !== null) {
        d0 = proteinFixedD0;
      } else {
        let nProtein = 0;
        for (let k = 0; k < selectedKeys.length; k++) {
          if (groupTypes.get(selectedKeys[k]) === 'prot') nProtein++;
        }
        d0 = computeProteinD0(nProtein, proteinMinD0);
      }
    } else {
      d0 = fixedD0;
    }

    let score = 0.0;
    let ipae: number | null = null;
    if (n0 > 0) {
      let scoreSum = 0;
      let valSum = 0;
      for (let k = 0; k < n0; k++) {
        const vals = selectedVals[k];
        let unitScore = 0;
        let unitVal = 0;
        for (let q = 0; q < vals.length; q++) {
          const r = vals[q] / d0;
          unitScore += 1 / (1 + r * r);
          unitVal += vals[q];
        }
        scoreSum += unitScore / vals.length;
        valSum += unitVal / vals.length;
      }
      score = scoreSum / n0;
      ipae = valSum / n0;
    }

    let nScoredContact: number | null = null;
    if (scoredContactUnits) {
      let c = 0;
      for (let k = 0; k < selectedKeys.length; k++) {
        if (scoredContactUnits.has(selectedKeys[k])) c++;
      }
      nScoredContact = c;
    }

    const tok = tokens[i];
    const rec: Ipsae2DirectionResult = {
      score,
      ipae,
      n0,
      d0,
      nScoredContact,
      alignToken: formatAlignToken(tok, includeChain),
    };
    if (best === null || rec.score! > best.score!) {
      best = rec;
    }
  }

  return best!;
}

function lookupNativePair(
  nativePairs: readonly Ipsae2NativePair[] | undefined,
  chain1: string,
  chain2: string,
): { iptm: number | null; native12: number | null; native21: number | null } {
  if (!nativePairs || nativePairs.length === 0) {
    return { iptm: null, native12: null, native21: null };
  }
  const matching = nativePairs.filter(
    (p) =>
      (p.chainI === chain1 && p.chainJ === chain2) ||
      (p.chainI === chain2 && p.chainJ === chain1),
  );
  if (matching.length === 0) {
    return { iptm: null, native12: null, native21: null };
  }
  let maxVal = -Infinity;
  let anyDir = false;
  let v12: number | null = null;
  let v21: number | null = null;
  for (const m of matching) {
    if (m.nativeIptm > maxVal) maxVal = m.nativeIptm;
    if (m.directional) anyDir = true;
    if (m.chainI === chain1 && m.chainJ === chain2 && v12 === null) v12 = m.nativeIptm;
    if (m.chainI === chain2 && m.chainJ === chain1 && v21 === null) v21 = m.nativeIptm;
  }
  const iptm = Number.isFinite(maxVal) ? maxVal : null;
  if (!anyDir) return { iptm, native12: null, native21: null };
  return { iptm, native12: v12, native21: v21 };
}

/**
 * Validate disjoint legacy virtual-molecule groups (`scores.py:resolve_groups`).
 */
export function resolveIpsae2Groups(
  tokens: readonly Ipsae2Token[],
  groups: readonly string[] = [],
): Map<string, string[]> {
  const chains: string[] = [];
  const known = new Set<string>();
  for (let i = 0; i < tokens.length; i++) {
    const c = String(tokens[i].chain);
    if (!known.has(c)) {
      known.add(c);
      chains.push(c);
    }
  }
  const used = new Set<string>();
  const entities = new Map<string, string[]>();

  for (const spec of groups) {
    const members = String(spec).split('+');
    if (members.length < 2 || members.some((m) => !m || m !== m.trim())) {
      throw new Error(
        `Invalid --group ${JSON.stringify(spec)}; use two or more chain IDs joined by '+', e.g. H+L`,
      );
    }
    if (new Set(members).size !== members.length) {
      throw new Error(
        `Invalid --group ${JSON.stringify(spec)}: a chain cannot appear twice in one group`,
      );
    }
    const unknown = members.filter((m) => !known.has(m)).sort();
    if (unknown.length > 0) {
      throw new Error(
        `Unknown chain(s) ${unknown.join(', ')} in --group ${JSON.stringify(spec)}. Available chain IDs: ${chains.join(', ')}.`,
      );
    }
    const overlap = members.filter((m) => used.has(m)).sort();
    if (overlap.length > 0) {
      throw new Error(`Chain(s) ${overlap.join(', ')} occur in multiple --group options`);
    }
    entities.set(String(spec), members);
    for (const m of members) used.add(m);
  }

  for (const chain of chains) {
    if (!used.has(chain)) {
      entities.set(chain, [chain]);
    }
  }
  return entities;
}

function isExtendedMode(regions: readonly string[], groups: readonly string[]): boolean {
  return regions.length > 0 || groups.some((g) => g.includes('=') || g.includes(':'));
}

function splitObjectName(spec: string): { selection: string; name: string | null } {
  const eq = spec.indexOf('=');
  if (eq < 0) return { selection: spec, name: null };
  const selection = spec.slice(0, eq);
  const name = spec.slice(eq + 1);
  if (!/^[A-Za-z0-9_.]+$/.test(name)) {
    throw new Error(
      `Invalid object name ${JSON.stringify(name)}; use letters, digits, underscores or dots`,
    );
  }
  return { selection, name };
}

/**
 * Construct chain, region, and virtual-group molecular objects (`objects.py:build_objects`).
 */
export function buildIpsae2Objects(
  tokens: readonly Ipsae2Token[],
  regions: readonly string[] = [],
  groups: readonly string[] = [],
): Ipsae2MolecularObject[] {
  const chains: string[] = [];
  const types = new Map<string, Ipsae2EntityType>();
  const chainIndices = new Map<string, number[]>();

  for (let i = 0; i < tokens.length; i++) {
    const c = String(tokens[i].chain);
    if (!types.has(c)) {
      chains.push(c);
      types.set(c, tokens[i].type);
      chainIndices.set(c, []);
    }
    chainIndices.get(c)!.push(i);
  }

  const original = new Map<string, Ipsae2MolecularObject>();
  for (const c of chains) {
    const t = types.get(c)!;
    const mol = moleculeLabel(tokens, c, t);
    original.set(c, {
      chn: c,
      mol,
      type: t,
      kind: 'chain',
      indices: chainIndices.get(c)!,
      chains: [c],
      selection: c,
      name: c,
      key: `${c}\0${mol}`,
    });
  }

  const sortedChains = [...chains].sort(
    (a, b) => IPSAE2_TYPE_ORDER[types.get(a)!] - IPSAE2_TYPE_ORDER[types.get(b)!],
  );
  const objects: Ipsae2MolecularObject[] = sortedChains.map((c) => original.get(c)!);
  const keys = new Set<string>(objects.map((o) => o.key));

  const append = (o: Ipsae2MolecularObject) => {
    if (keys.has(o.key)) {
      throw new Error(`Duplicate molecular object ${o.chn}:${o.mol}`);
    }
    if (o.name !== null && original.has(o.name)) {
      throw new Error(`Object name ${JSON.stringify(o.name)} conflicts with a full-chain ID`);
    }
    keys.add(o.key);
    objects.push(o);
  };

  if (!isExtendedMode(regions, groups)) {
    const entities = resolveIpsae2Groups(tokens, groups);
    for (const [label, members] of entities) {
      if (members.length > 1) {
        const memberSet = new Set(members);
        const indices: number[] = [];
        for (let i = 0; i < tokens.length; i++) {
          if (memberSet.has(String(tokens[i].chain))) indices.push(i);
        }
        const mol = members.map((c) => original.get(c)!.mol).join('+');
        objects.push({
          chn: label,
          mol,
          type: members.map((c) => types.get(c)!).join('+'),
          kind: 'group',
          indices,
          chains: [...members],
          selection: label,
          name: label,
          key: `${label}\0${mol}`,
        });
      }
    }
    return objects;
  }

  for (const spec of regions) {
    const { selection, name } = splitObjectName(spec);
    const colonParts = selection.split(':');
    if (colonParts.length !== 2) {
      throw new Error(`Invalid --region ${JSON.stringify(spec)}; use CHAINS:RANGES[=NAME]`);
    }
    const [chainSpec, ranges] = colonParts;
    const members = chainSpec.split(',');
    if (new Set(members).size !== members.length || members.some((c) => !original.has(c))) {
      throw new Error(
        `Unknown or repeated chain in --region ${JSON.stringify(spec)}; available: ${chains.join(', ')}`,
      );
    }
    const wanted = new Set<number>();
    for (const part of ranges.split('+')) {
      const m = /^([1-9][0-9]*)(?:-([1-9][0-9]*))?$/.exec(part);
      if (!m) {
        throw new Error(`Invalid residue range ${JSON.stringify(part)} in --region ${JSON.stringify(spec)}`);
      }
      const start = Number(m[1]);
      const end = m[2] ? Number(m[2]) : start;
      if (end < start) {
        throw new Error(`Reversed residue range ${JSON.stringify(part)}`);
      }
      if (end - start + 1 > tokens.length) {
        throw new Error(`Residue range ${JSON.stringify(part)} exceeds modeled token count`);
      }
      for (let r = start; r <= end; r++) wanted.add(r);
    }
    const wantedStrings = new Set<string>(Array.from(wanted, String));

    for (const c of members) {
      const t = types.get(c)!;
      if (t !== 'prot' && t !== 'nuc') {
        throw new Error(`--region requires a polymer; chain ${c} is ${t}`);
      }
      const origIndices = original.get(c)!.indices;
      const selected: number[] = [];
      const foundInts = new Set<number>();
      for (let k = 0; k < origIndices.length; k++) {
        const idx = origIndices[k];
        const p = String(tokens[idx].resnum);
        const insMatch = /^([0-9]+)[A-Za-z]+$/.exec(p);
        if (insMatch && wanted.has(Number(insMatch[1]))) {
          throw new Error(`Insertion-coded residue ${c}:${p} is not supported by --region`);
        }
        if (wantedStrings.has(p)) {
          selected.push(idx);
          foundInts.add(Number(p));
        }
      }
      const missing: number[] = [];
      for (const w of wanted) {
        if (!foundInts.has(w)) missing.push(w);
      }
      if (missing.length > 0) {
        missing.sort((a, b) => a - b);
        throw new Error(
          `--region ${JSON.stringify(spec)}: chain ${c} missing modeled residue(s) ${missing.slice(0, 10).join(',')}`,
        );
      }
      const label = name ?? ranges;
      append({
        chn: c,
        mol: label,
        type: t,
        kind: 'region',
        indices: selected,
        chains: [c],
        selection: `${c}:${ranges}`,
        name: label,
        key: `${c}\0${label}`,
      });
    }
  }

  const resolveRef = (ref: string): Ipsae2MolecularObject => {
    const orig = original.get(ref);
    if (orig) return orig;
    let matches: Ipsae2MolecularObject[];
    const colon = ref.indexOf(':');
    if (colon >= 0) {
      const c = ref.slice(0, colon);
      const n = ref.slice(colon + 1);
      matches = objects.filter((o) => o.kind !== 'chain' && o.chn === c && o.name === n);
    } else {
      matches = objects.filter((o) => o.kind !== 'chain' && o.name === ref);
    }
    if (matches.length !== 1) {
      throw new Error(
        `${matches.length > 1 ? 'Ambiguous' : 'Unknown'} --group member ${JSON.stringify(ref)}; use CHAIN:NAME for ambiguous names; define groups before referring to them`,
      );
    }
    return matches[0];
  };

  for (const spec of groups) {
    const { selection, name } = splitObjectName(spec);
    const refs = selection.split('+');
    if (refs.length < 2 || refs.some((r) => !r) || new Set(refs).size !== refs.length) {
      throw new Error(
        `Invalid --group ${JSON.stringify(spec)}; use two or more distinct objects joined by +`,
      );
    }
    const members = refs.map(resolveRef);
    if (new Set(members.map((o) => o.key)).size !== members.length) {
      throw new Error(`Invalid --group ${JSON.stringify(spec)}: repeated molecular object`);
    }
    const cs: string[] = [];
    const csSet = new Set<string>();
    const idxSet = new Set<number>();
    for (const o of members) {
      for (const c of o.chains) {
        if (!csSet.has(c)) {
          csSet.add(c);
          cs.push(c);
        }
      }
      for (const idx of o.indices) idxSet.add(idx);
    }
    const idx = Array.from(idxSet).sort((a, b) => a - b);
    const defaultMol = members.map((o) => o.mol).join('+');
    const chn = cs.join('+');
    const mol = name ?? defaultMol;
    append({
      chn,
      mol,
      type: cs.map((c) => types.get(c)!).join('+'),
      kind: 'group',
      indices: idx,
      chains: cs,
      selection,
      name: name ?? selection,
      key: `${chn}\0${mol}`,
    });
  }

  return objects;
}

function indicesIntersect(a: readonly number[], b: readonly number[]): boolean {
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) return true;
    if (a[i] < b[j]) i++;
    else j++;
  }
  return false;
}

function buildObjectPairs(objects: readonly Ipsae2MolecularObject[]): Array<[Ipsae2MolecularObject, Ipsae2MolecularObject]> {
  const groups = objects.filter((o) => o.kind === 'group');
  const others = objects
    .filter((o) => o.kind !== 'group')
    .sort(
      (a, b) =>
        IPSAE2_TYPE_ORDER[a.type as Ipsae2EntityType] -
        IPSAE2_TYPE_ORDER[b.type as Ipsae2EntityType],
    );
  const ordered = [...groups, ...others];
  const pairs: Array<[Ipsae2MolecularObject, Ipsae2MolecularObject]> = [];
  for (let i = 0; i < ordered.length; i++) {
    const a = ordered[i];
    for (let j = i + 1; j < ordered.length; j++) {
      const b = ordered[j];
      if (a.kind === 'chain' && b.kind === 'chain') continue;
      if (indicesIntersect(a.indices, b.indices)) continue;
      pairs.push([a, b]);
    }
  }
  return pairs;
}

function buildObjectGeometry(
  obj: Ipsae2MolecularObject,
  tokens: readonly Ipsae2Token[],
  geometries: Map<string, Ipsae2MoleculeGeometry>,
  cache: Map<string, Ipsae2MoleculeGeometry | null>,
): Ipsae2MoleculeGeometry | null {
  if (cache.has(obj.key)) return cache.get(obj.key)!;
  if (obj.kind === 'chain') {
    const g = geometries.get(obj.chn) ?? null;
    cache.set(obj.key, g);
    return g;
  }
  const wantedKeys = new Set<string>();
  for (let k = 0; k < obj.indices.length; k++) {
    const tok = tokens[obj.indices[k]];
    wantedKeys.add(tok.unitKey ?? scoredUnitKey(tok));
  }
  const keptXyz: number[] = [];
  const keptUnits: string[] = [];
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const c of obj.chains) {
    const g = geometries.get(c);
    if (!g) continue;
    for (let i = 0; i < g.unitIds.length; i++) {
      const uk = g.unitIds[i];
      if (!wantedKeys.has(uk)) continue;
      const x = g.xyz[i * 3];
      const y = g.xyz[i * 3 + 1];
      const z = g.xyz[i * 3 + 2];
      keptXyz.push(x, y, z);
      keptUnits.push(uk);
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
  }
  const out: Ipsae2MoleculeGeometry | null =
    keptUnits.length > 0
      ? {
          xyz: Float64Array.from(keptXyz),
          unitIds: keptUnits,
          lo: [minX, minY, minZ],
          hi: [maxX, maxY, maxZ],
        }
      : null;
  cache.set(obj.key, out);
  return out;
}

function entityContacts(
  geometries: Map<string, Ipsae2MoleculeGeometry>,
  leftChains: readonly string[],
  rightChains: readonly string[],
  cutoff: number,
): { contactsA: Set<string>; contactsB: Set<string> } {
  const a = new Set<string>();
  const b = new Set<string>();
  for (const c1 of leftChains) {
    const g1 = geometries.get(c1);
    if (!g1) continue;
    for (const c2 of rightChains) {
      const g2 = geometries.get(c2);
      if (!g2) continue;
      const { contactsA, contactsB } = resolveContactUnits(g1, g2, cutoff);
      for (const u of contactsA) a.add(u);
      for (const u of contactsB) b.add(u);
    }
  }
  return { contactsA: a, contactsB: b };
}

function hasPolymerType(typeLabel: string): boolean {
  const parts = typeLabel.split('+');
  for (let i = 0; i < parts.length; i++) {
    if (parts[i] === 'prot' || parts[i] === 'nuc') return true;
  }
  return false;
}

/**
 * Compute full DunbrackLab/IPSAE2 directional scores for all molecular pairs (plus optional
 * virtual groups and polymer regions).
 *
 * When `atoms` is supplied, performs exact 5.0 Å heavy-atom contact filtering (`contactsComputed: true`).
 * When `atoms` is omitted/null, falls back gracefully to `allPairs: true` with `contactsComputed: false`
 * and `nScoredContact12/21 = null` (never faking spatial contacts).
 */
export function computeIpsae2(
  paeInput: Ipsae2PaeInput,
  tokensInput: readonly Ipsae2Token[],
  atoms?: readonly Ipsae2Atom[] | null,
  options: Ipsae2Options = {},
): Ipsae2Result {
  const pae = makePaeAccessor(paeInput);
  if (tokensInput.length !== pae.dim) {
    throw new Error(`PAE/token count mismatch: tokens=${tokensInput.length}, pae=${pae.dim}`);
  }

  const paeCutoff = options.paeCutoff ?? 10.0;
  const contactCutoff = options.contactCutoff ?? 5.0;
  const fixedD0 = options.fixedD0 ?? 2.0;
  const proteinMinD0 = options.proteinMinD0 ?? 2.0;
  const proteinFixedD0 = options.proteinFixedD0 ?? null;
  const groups = options.groups ?? [];
  const regions = options.regions ?? [];

  const tokens: Ipsae2Token[] = tokensInput.map((t) => ({
    ...t,
    unitKey: t.unitKey ?? scoredUnitKey(t),
  }));

  const contactsComputed = Boolean(atoms && atoms.length > 0);
  const effectiveAllPairs = contactsComputed ? Boolean(options.allPairs) : true;
  const geometries = contactsComputed ? prepareMoleculeGeometries(atoms!, tokens) : null;

  // Determine first-seen chain order and types, then stable-sort by TYPE_ORDER.
  const moleculeOrder: string[] = [];
  const moleculeType = new Map<string, Ipsae2EntityType>();
  const tokenIdxs = new Map<string, number[]>();
  for (let i = 0; i < tokens.length; i++) {
    const c = String(tokens[i].chain);
    if (!moleculeType.has(c)) {
      moleculeOrder.push(c);
      moleculeType.set(c, tokens[i].type);
      tokenIdxs.set(c, []);
    }
    tokenIdxs.get(c)!.push(i);
  }

  const molecules = [...moleculeOrder].sort(
    (a, b) => IPSAE2_TYPE_ORDER[moleculeType.get(a)!] - IPSAE2_TYPE_ORDER[moleculeType.get(b)!],
  );

  const rows: Ipsae2PairRow[] = [];

  for (let ai = 0; ai < molecules.length; ai++) {
    const chain1 = molecules[ai];
    for (let bi = ai + 1; bi < molecules.length; bi++) {
      const chain2 = molecules[bi];

      let c1: Set<string> | null = null;
      let c2: Set<string> | null = null;
      let inContact: boolean | null = null;
      if (geometries) {
        const g1 = geometries.get(chain1);
        const g2 = geometries.get(chain2);
        if (!g1 || !g2) {
          throw new Error(`Missing geometry for chain ${!g1 ? chain1 : chain2}`);
        }
        const contacts = resolveContactUnits(g1, g2, contactCutoff);
        c1 = contacts.contactsA;
        c2 = contacts.contactsB;
        inContact = c1.size > 0 && c2.size > 0;
        if (!inContact && !effectiveAllPairs) continue;
      }

      const type1 = moleculeType.get(chain1)!;
      const type2 = moleculeType.get(chain2)!;
      if (type1 === 'ion' && type2 === 'ion') continue;

      const a = scoreDirectionInternal(
        pae,
        tokens,
        tokenIdxs.get(chain1)!,
        tokenIdxs.get(chain2)!,
        c2,
        paeCutoff,
        fixedD0,
        proteinMinD0,
        false,
        proteinFixedD0,
      );
      const b = scoreDirectionInternal(
        pae,
        tokens,
        tokenIdxs.get(chain2)!,
        tokenIdxs.get(chain1)!,
        c1,
        paeCutoff,
        fixedD0,
        proteinMinD0,
        false,
        proteinFixedD0,
      );

      let score: number | null;
      let source: 'ipsae12' | 'ipsae21' | 'NA';
      if (type1 === type2) {
        if (b.score !== null && (a.score === null || b.score > a.score)) {
          score = b.score;
          source = 'ipsae21';
        } else {
          score = a.score;
          source = a.score !== null ? 'ipsae12' : 'NA';
        }
      } else {
        score = a.score;
        source = a.score !== null ? 'ipsae12' : 'NA';
      }

      const { iptm, native12, native21 } = lookupNativePair(options.nativePairs, chain1, chain2);
      const cutoff12: number | 'none' | 'NA' =
        a.score !== null ? (type2 === 'prot' || type2 === 'nuc' ? paeCutoff : 'none') : 'NA';
      const cutoff21: number | 'none' | 'NA' =
        b.score !== null ? (type1 === 'prot' || type1 === 'nuc' ? paeCutoff : 'none') : 'NA';

      rows.push({
        chn1: chain1,
        chn2: chain2,
        type1,
        type2,
        mol1: moleculeLabel(tokens, chain1, type1),
        mol2: moleculeLabel(tokens, chain2, type2),
        iptm,
        ipsae: score,
        ipsae12: a.score,
        ipsae21: b.score,
        ipsaeSource: source,
        alignToken12: a.alignToken,
        alignToken21: b.alignToken,
        iPAE12: a.ipae,
        iPAE21: b.ipae,
        n0_12: a.n0,
        n0_21: b.n0,
        d0_12: a.d0,
        d0_21: b.d0,
        nScoredContact12: a.nScoredContact,
        nScoredContact21: b.nScoredContact,
        paeCutoff12: cutoff12,
        paeCutoff21: cutoff21,
        nativeIptm12: native12,
        nativeIptm21: native21,
        inContact,
      });
    }
  }

  // Append virtual group and/or region rows matching `scores.py:_object_scores` & `_group_scores`.
  if (isExtendedMode(regions, groups)) {
    const objects = buildIpsae2Objects(tokens, regions, groups);
    const geomCache = new Map<string, Ipsae2MoleculeGeometry | null>();
    for (const [left, right] of buildObjectPairs(objects)) {
      let c1: Set<string> | null = null;
      let c2: Set<string> | null = null;
      let inContact: boolean | null = null;
      if (geometries) {
        const ga = buildObjectGeometry(left, tokens, geometries, geomCache);
        const gb = buildObjectGeometry(right, tokens, geometries, geomCache);
        if (ga && gb) {
          const contacts = resolveContactUnits(ga, gb, contactCutoff);
          c1 = contacts.contactsA;
          c2 = contacts.contactsB;
        } else {
          c1 = new Set();
          c2 = new Set();
        }
        inContact = c1.size > 0 && c2.size > 0;
        if (!inContact && !effectiveAllPairs) continue;
      }

      const a = scoreDirectionInternal(
        pae,
        tokens,
        left.indices,
        right.indices,
        c2,
        paeCutoff,
        fixedD0,
        proteinMinD0,
        left.chains.length > 1,
        proteinFixedD0,
      );
      const b = scoreDirectionInternal(
        pae,
        tokens,
        right.indices,
        left.indices,
        c1,
        paeCutoff,
        fixedD0,
        proteinMinD0,
        right.chains.length > 1,
        proteinFixedD0,
      );

      const useMax = left.type === right.type || left.kind === 'group' || right.kind === 'group';
      let value: number | null;
      let source: 'ipsae12' | 'ipsae21' | 'NA';
      if (useMax && b.score !== null && (a.score === null || b.score > a.score)) {
        value = b.score;
        source = 'ipsae21';
      } else {
        value = a.score;
        source = a.score !== null ? 'ipsae12' : 'NA';
      }

      rows.push({
        chn1: left.chn,
        chn2: right.chn,
        type1: left.type,
        type2: right.type,
        mol1: left.mol,
        mol2: right.mol,
        iptm: null,
        ipsae: value,
        ipsae12: a.score,
        ipsae21: b.score,
        ipsaeSource: source,
        alignToken12: a.alignToken,
        alignToken21: b.alignToken,
        iPAE12: a.ipae,
        iPAE21: b.ipae,
        n0_12: a.n0,
        n0_21: b.n0,
        d0_12: a.d0,
        d0_21: b.d0,
        nScoredContact12: a.nScoredContact,
        nScoredContact21: b.nScoredContact,
        paeCutoff12: a.score !== null ? (hasPolymerType(right.type) ? paeCutoff : 'none') : 'NA',
        paeCutoff21: b.score !== null ? (hasPolymerType(left.type) ? paeCutoff : 'none') : 'NA',
        nativeIptm12: null,
        nativeIptm21: null,
        inContact,
      });
    }
  } else if (groups.length > 0) {
    const entities = resolveIpsae2Groups(tokens, groups);
    const names = Array.from(entities.keys());
    const nGroups = groups.length;
    const entityIdxs = new Map<string, number[]>();
    const entityLabels = new Map<string, string>();
    const entityMols = new Map<string, string>();
    for (const [name, members] of entities) {
      const mSet = new Set(members);
      const idxs: number[] = [];
      for (let i = 0; i < tokens.length; i++) {
        if (mSet.has(String(tokens[i].chain))) idxs.push(i);
      }
      entityIdxs.set(name, idxs);
      entityLabels.set(name, members.map((c) => moleculeType.get(c)!).join('+'));
      entityMols.set(name, members.map((c) => moleculeLabel(tokens, c, moleculeType.get(c)!)).join('+'));
    }

    for (let ai = 0; ai < nGroups; ai++) {
      const name1 = names[ai];
      const m1 = entities.get(name1)!;
      for (let bi = ai + 1; bi < names.length; bi++) {
        const name2 = names[bi];
        const m2 = entities.get(name2)!;

        let c1: Set<string> | null = null;
        let c2: Set<string> | null = null;
        let inContact: boolean | null = null;
        if (geometries) {
          const contacts = entityContacts(geometries, m1, m2, contactCutoff);
          c1 = contacts.contactsA;
          c2 = contacts.contactsB;
          inContact = c1.size > 0 && c2.size > 0;
          if (!inContact && !effectiveAllPairs) continue;
        }

        const a = scoreDirectionInternal(
          pae,
          tokens,
          entityIdxs.get(name1)!,
          entityIdxs.get(name2)!,
          c2,
          paeCutoff,
          fixedD0,
          proteinMinD0,
          m1.length > 1,
          proteinFixedD0,
        );
        const b = scoreDirectionInternal(
          pae,
          tokens,
          entityIdxs.get(name2)!,
          entityIdxs.get(name1)!,
          c1,
          paeCutoff,
          fixedD0,
          proteinMinD0,
          m2.length > 1,
          proteinFixedD0,
        );

        let value: number | null;
        let source: 'ipsae12' | 'ipsae21' | 'NA';
        if (b.score !== null && (a.score === null || b.score > a.score)) {
          value = b.score;
          source = 'ipsae21';
        } else {
          value = a.score;
          source = a.score !== null ? 'ipsae12' : 'NA';
        }

        const t1Label = entityLabels.get(name1)!;
        const t2Label = entityLabels.get(name2)!;
        rows.push({
          chn1: name1,
          chn2: name2,
          type1: t1Label,
          type2: t2Label,
          mol1: entityMols.get(name1)!,
          mol2: entityMols.get(name2)!,
          iptm: null,
          ipsae: value,
          ipsae12: a.score,
          ipsae21: b.score,
          ipsaeSource: source,
          alignToken12: a.alignToken,
          alignToken21: b.alignToken,
          iPAE12: a.ipae,
          iPAE21: b.ipae,
          n0_12: a.n0,
          n0_21: b.n0,
          d0_12: a.d0,
          d0_21: b.d0,
          nScoredContact12: a.nScoredContact,
          nScoredContact21: b.nScoredContact,
          paeCutoff12: a.score !== null ? (hasPolymerType(t2Label) ? paeCutoff : 'none') : 'NA',
          paeCutoff21: b.score !== null ? (hasPolymerType(t1Label) ? paeCutoff : 'none') : 'NA',
          nativeIptm12: null,
          nativeIptm21: null,
          inContact,
        });
      }
    }
  }

  let maxIpsae: number | null = null;
  let minIpsae: number | null = null;
  for (let i = 0; i < rows.length; i++) {
    const v = rows[i].ipsae;
    if (v === null || !Number.isFinite(v)) continue;
    if (maxIpsae === null || v > maxIpsae) maxIpsae = v;
    if (minIpsae === null || v < minIpsae) minIpsae = v;
  }

  return {
    pairs: rows,
    contactsComputed,
    maxIpsae,
    minIpsae,
    paeCutoff,
    contactCutoff,
    fixedD0,
    proteinMinD0,
  };
}

export interface FoldIpsae2Summary {
  /** Best directional ipSAE2 score across contacting entity pairs (null when zero contacts or unavailable). */
  ipsae: number | null;
  /** Minimum directional ipSAE2 score across contacting entity pairs (null when zero contacts or unavailable). */
  ipsaeMin: number | null;
  /** Per-pair ipSAE2 diagnostics (contacting pairs <= contactCutoff by default; all-pairs fallback if zero contacts). */
  pairs: Ipsae2PairRow[];
  /** True when 3D heavy-atom contacts were computed from structure coordinates. */
  contactsComputed: boolean;
  /** True when zero entity pairs had heavy atoms within contactCutoff (headline ipsae is null; pairs are PAE-only diagnostics). */
  noContactsWithinCutoff?: boolean;
  /** Explicit diagnostic reason when a multi-entity fold could not be scored by ipSAE2 (never silently hidden). */
  unavailableReason?: string;
  paeCutoff: number;
  contactCutoff: number;
}

/**
 * End-to-end convenience entry point: parse PDB or mmCIF structure text, classify molecules,
 * infer predictor token ordering & 3-atom reference frames, compute 5.0 Å heavy-atom contacts,
 * and score all molecular pairs with ipSAE2.
 */
export function computeIpsae2FromStructureAndPae(
  structureText: string,
  paeInput: Ipsae2PaeInput,
  options: Ipsae2Options & {
    format?: 'pdb' | 'cif';
    metadata?: Ipsae2TokenMetadata;
  } = {},
): Ipsae2Result {
  const pae = makePaeAccessor(paeInput);
  const format =
    options.format ??
    (/^\s*data_/m.test(structureText) && structureText.includes('_atom_site.') ? 'cif' : 'pdb');
  const rawAtoms =
    format === 'cif'
      ? parseCifAtomsForIpsae2(structureText)
      : parsePdbAtomsForIpsae2(structureText);
  const classified = classifyAtomsForIpsae2(rawAtoms);
  const { atoms, tokens, tokenPolicy, framePolicy } = inferTokensFromAtomsAndPae(
    classified,
    pae.dim,
    options.metadata,
  );
  const result = computeIpsae2(paeInput, tokens, atoms, options);
  return {
    ...result,
    tokenPolicy,
    framePolicy,
  };
}

/**
 * Compute a compact, serializable `FoldIpsae2Summary` from a folded PDB/mmCIF structure and
 * square PAE matrix.
 *
 * Runs a single contact-aware pass: reports only contacting entity pairs (`<= contactCutoff`,
 * default 5.0 Å) matching upstream `DunbrackLab/IPSAE2` defaults; when a multi-entity fold has
 * zero pairs within `contactCutoff`, preserves the PAE-only pair diagnostics with
 * `noContactsWithinCutoff: true` so the UI explains why no interface met the contact threshold.
 * Returns `null` for single-entity folds, ion-ion-only inputs, or mismatched structure/PAE dims.
 */
export function computeFoldIpsae2Summary(
  structureText: string | undefined,
  paeInput: Ipsae2PaeInput | undefined,
  options: {
    paeCutoff?: number;
    contactCutoff?: number;
    metadata?: Ipsae2TokenMetadata;
    nativePairs?: readonly Ipsae2NativePair[];
  } = {},
): FoldIpsae2Summary | null {
  if (!structureText || !structureText.trim() || !paeInput) return null;
  const paeCutoff = options.paeCutoff ?? 10.0;
  const contactCutoff = options.contactCutoff ?? 5.0;
  let paeDim: number;
  try {
    paeDim = makePaeAccessor(paeInput).dim;
  } catch {
    return null;
  }
  const format: 'pdb' | 'cif' =
    /^\s*data_/m.test(structureText) && structureText.includes('_atom_site.') ? 'cif' : 'pdb';
  let rawAtoms: Ipsae2Atom[];
  try {
    rawAtoms =
      format === 'cif'
        ? parseCifAtomsForIpsae2(structureText)
        : parsePdbAtomsForIpsae2(structureText);
  } catch {
    return null;
  }

  // Single-chain monomers cleanly return null without reporting an error.
  const distinctChains = new Set<string>();
  for (let i = 0; i < rawAtoms.length; i++) distinctChains.add(rawAtoms[i].chain);
  if (distinctChains.size < 2) return null;

  let atoms: Ipsae2Atom[];
  let tokens: Ipsae2Token[];
  try {
    const classified = classifyAtomsForIpsae2(rawAtoms);
    const inferred = inferTokensFromAtomsAndPae(classified, paeDim, options.metadata);
    atoms = inferred.atoms;
    tokens = inferred.tokens;
  } catch (err) {
    return {
      ipsae: null,
      ipsaeMin: null,
      pairs: [],
      contactsComputed: false,
      unavailableReason: err instanceof Error ? err.message : String(err),
      paeCutoff,
      contactCutoff,
    };
  }

  let res: Ipsae2Result;
  try {
    res = computeIpsae2(paeInput, tokens, atoms, {
      paeCutoff,
      contactCutoff,
      allPairs: false,
      nativePairs: options.nativePairs,
    });
  } catch (err) {
    return {
      ipsae: null,
      ipsaeMin: null,
      pairs: [],
      contactsComputed: false,
      unavailableReason: err instanceof Error ? err.message : String(err),
      paeCutoff,
      contactCutoff,
    };
  }

  if (res.pairs.length > 0) {
    return {
      ipsae: res.maxIpsae,
      ipsaeMin: res.minIpsae,
      pairs: res.pairs,
      contactsComputed: res.contactsComputed,
      paeCutoff,
      contactCutoff,
    };
  }

  // Zero contacting pairs: check whether multi-entity non-contacting pairs exist (allPairs diagnostic).
  // Headline ipsae stays null (matching upstream default: no contacting interface within contactCutoff).
  let allRes: Ipsae2Result;
  try {
    allRes = computeIpsae2(paeInput, tokens, atoms, {
      paeCutoff,
      contactCutoff,
      allPairs: true,
      nativePairs: options.nativePairs,
    });
  } catch (err) {
    return {
      ipsae: null,
      ipsaeMin: null,
      pairs: [],
      contactsComputed: false,
      unavailableReason: err instanceof Error ? err.message : String(err),
      paeCutoff,
      contactCutoff,
    };
  }
  if (allRes.pairs.length === 0) return null;

  return {
    ipsae: null,
    ipsaeMin: null,
    pairs: allRes.pairs,
    contactsComputed: allRes.contactsComputed,
    noContactsWithinCutoff: true,
    paeCutoff,
    contactCutoff,
  };
}
