// BioEmu2 (Microsoft Research, MIT) runner for the localfold-af2 worker.
// Mirrors upstream `web/bioemu2-model.js`: the bundle is read through an HttpTensorStore, the
// network stays resident per GPUDevice between folds, and the job goes through the vendored
// AF3-style job JSON -> `bioemu2JobFromAf3Json` -> `featuriseBioemu2` path. Vendor modules are
// imported lazily through `importVendor` (never bundled by Vite); the pure helpers below take the
// vendor modules as arguments so Node tests can exercise the real featuriser and PDB writer.

import { kabschAlign } from '$lib/protein-ops/kabsch';
import { mmcifToPdb, parsePdbBackbone } from '$lib/protein-ops/pdb';
import { formatBioemu2LagNs, type Bioemu2Mode } from '$lib/engine/bioemu2-constants';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type VendorModule = Record<string, any>;
type ImportVendor = (path: string) => Promise<VendorModule>;

/** PDB chain column is one character; BioEmu2's writer keeps only the first character of an id. */
export const BIOEMU2_CHAIN_ALPHABET =
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';

export interface Bioemu2JobInput {
  proteinChains: readonly string[];
  dnaSeqs?: readonly string[];
  rnaSeqs?: readonly string[];
  ligandCcdCodes?: readonly string[];
  ligandSmiles?: readonly string[];
}

export type Bioemu2Alignment =
  | null
  | string
  | { paired?: string | null; unpaired: string | null; unpairedProfile?: string | null };

export interface Bioemu2JobJson {
  name: string;
  modelSeeds: number[];
  sequences: Array<Record<string, Record<string, unknown>>>;
  dialect: 'alphafold3';
  version: 1;
}

/**
 * The fold as an AlphaFold 3 job JSON (what `bioemu2JobFromAf3Json` reads): proteins first, then
 * DNA, RNA, CCD ligands, and SMILES ligands, each with a single-character chain id in that order.
 */
export function buildBioemu2JobJson(
  input: Bioemu2JobInput,
  opts: { name?: string; seed?: number } = {},
): { json: Bioemu2JobJson; chainIds: string[]; proteinChainIds: string[] } {
  const proteins = input.proteinChains.map((s) => s.toUpperCase()).filter((s) => s.length > 0);
  const dna = [...(input.dnaSeqs ?? [])];
  const rna = [...(input.rnaSeqs ?? [])];
  const ccd = [...(input.ligandCcdCodes ?? [])];
  const smiles = [...(input.ligandSmiles ?? [])];
  if (proteins.length === 0) throw new Error('BioEmu2 needs at least one protein chain.');
  const total = proteins.length + dna.length + rna.length + ccd.length + smiles.length;
  if (total > BIOEMU2_CHAIN_ALPHABET.length) {
    throw new Error(
      `BioEmu2 supports at most ${BIOEMU2_CHAIN_ALPHABET.length} chains/ligands per fold (got ${total}).`,
    );
  }
  const chainIds: string[] = [];
  const nextId = () => {
    const id = BIOEMU2_CHAIN_ALPHABET[chainIds.length];
    chainIds.push(id);
    return id;
  };
  const sequences: Bioemu2JobJson['sequences'] = [];
  const proteinChainIds: string[] = [];
  for (const sequence of proteins) {
    const id = nextId();
    proteinChainIds.push(id);
    sequences.push({ protein: { id, sequence } });
  }
  for (const sequence of dna) sequences.push({ dna: { id: nextId(), sequence } });
  for (const sequence of rna) sequences.push({ rna: { id: nextId(), sequence } });
  for (const code of ccd) sequences.push({ ligand: { id: nextId(), ccdCodes: [code] } });
  for (const smi of smiles) sequences.push({ ligand: { id: nextId(), smiles: smi } });
  return {
    json: {
      name: opts.name ?? 'denovo-bioemu2',
      modelSeeds: [opts.seed ?? 1],
      sequences,
      dialect: 'alphafold3',
      version: 1,
    },
    chainIds,
    proteinChainIds,
  };
}

/** Coarse pre-download token estimate: one per polymer residue plus ~1 per ligand (refined after featurising). */
export function estimateBioemu2Tokens(input: Bioemu2JobInput): number {
  const len = (xs?: readonly string[]) => (xs ?? []).reduce((sum, s) => sum + s.length, 0);
  return (
    len(input.proteinChains) +
    len(input.dnaSeqs) +
    len(input.rnaSeqs) +
    (input.ligandCcdCodes?.length ?? 0) +
    (input.ligandSmiles?.length ?? 0)
  );
}

export interface Bioemu2FeatureModules {
  /** `shared/bioemu2/featurise.js` */
  featurise: VendorModule;
  /** `shared/bioemu2/inputs.js` */
  inputs: VendorModule;
}

export interface Bioemu2Featurised {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  job: any;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  features: any;
  atomKeys: Array<[string, number, string]>;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  topology: any;
  tokens: number;
  atoms: number;
  msaRows: number;
  chainIds: string[];
  proteinChainIds: string[];
}

/**
 * Job rows + merged alignment -> BioEmu2 features (upstream `bioemu2Features`): each protein chain
 * gets its own columns of the merged A3M back, matched by sequence so a homomer's copies share one.
 */
export async function featuriseBioemu2Job(
  mods: Bioemu2FeatureModules,
  input: Bioemu2JobInput,
  opts: {
    mode: Bioemu2Mode;
    alignment?: Bioemu2Alignment;
    seed?: number;
    name?: string;
    signal?: AbortSignal;
    /** Optional pre-resolved CCD reader (tests); defaults to the vendored `fetchComponents`. */
    ccd?: (code: string) => string | undefined;
  },
): Promise<Bioemu2Featurised> {
  const { json, chainIds, proteinChainIds } = buildBioemu2JobJson(input, {
    seed: opts.seed,
    name: opts.name,
  });
  const job = mods.featurise.bioemu2JobFromAf3Json(json);
  const alignment = opts.alignment ?? null;
  const unpairedText = alignment === null ? null : typeof alignment === 'string' ? alignment : alignment.unpaired;
  const pairedText =
    alignment !== null && typeof alignment !== 'string' ? (alignment.paired ?? null) : null;
  const proteins = input.proteinChains.map((s) => s.toUpperCase()).filter((s) => s.length > 0);
  if (unpairedText !== null && proteins.length > 0) {
    const lengths = proteins.map((chain) => chain.length);
    const unpaired: string[] = mods.inputs.splitA3mByChains(unpairedText, lengths);
    const paired: string[] | null =
      pairedText === null ? null : mods.inputs.splitA3mByChains(pairedText, lengths);
    const bySequence = new Map(
      proteins.map((chain, at) => [chain, { unpaired: unpaired[at], paired: paired?.[at] ?? null }]),
    );
    for (const chain of job.chains) {
      if (chain.kind !== 'protein') continue;
      const found = bySequence.get(String(chain.sequence).toUpperCase());
      if (found === undefined) continue;
      chain.unpairedMsa = found.unpaired;
      chain.pairedMsa = found.paired;
    }
  }
  const ccd = opts.ccd ?? (await mods.inputs.fetchComponents(job, { signal: opts.signal }));
  const templates = await mods.inputs.smilesTemplates(job);
  const out = mods.featurise.featuriseBioemu2(job, {
    ccd,
    mode: opts.mode,
    contacts: null,
    smilesTemplates: templates,
  });
  return {
    job,
    features: out.features,
    atomKeys: out.atomKeys,
    topology: out.topology,
    tokens: out.tokens,
    atoms: out.atoms,
    msaRows: out.msaRows,
    chainIds,
    proteinChainIds,
  };
}

/**
 * The featuriser lays atoms out entity by entity (identical chains adjacent), which can differ
 * from job order (A, B, A' -> A, A', B). PDB records are written in job chain order instead.
 */
export function bioemu2AtomOrder(
  atomKeys: ReadonlyArray<readonly [string, number, string]>,
  chainIds: readonly string[],
): Int32Array {
  const rank = new Map(chainIds.map((id, i) => [id, i]));
  const order = Int32Array.from(atomKeys, (_, i) => i);
  let sorted = true;
  let prev = -1;
  for (const key of atomKeys) {
    const r = rank.get(key[0]) ?? chainIds.length;
    if (r < prev) {
      sorted = false;
      break;
    }
    prev = r;
  }
  if (sorted) return order;
  return Int32Array.from(
    Array.from(order).sort(
      (a, b) =>
        (rank.get(atomKeys[a][0]) ?? chainIds.length) - (rank.get(atomKeys[b][0]) ?? chainIds.length) ||
        a - b,
    ),
  );
}

/** One sample's real atoms as a PDB (records in job chain order, B-factors 0: no confidence head). */
export function bioemu2SampleToPdb(
  structure: VendorModule,
  feat: Pick<Bioemu2Featurised, 'atomKeys' | 'topology' | 'job' | 'chainIds'>,
  coords: ArrayLike<number>,
): string {
  const n = feat.atomKeys.length;
  if (coords.length < n * 3) {
    throw new Error(`BioEmu2 sample has ${Math.floor(coords.length / 3)} atoms, expected ${n}.`);
  }
  const order = bioemu2AtomOrder(feat.atomKeys, feat.chainIds);
  const keys = new Array<[string, number, string]>(n);
  const labels = new Array<string>(n);
  const molType = new Array<number>(n);
  const element = new Array<number>(n);
  const xyz = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const a = order[i];
    keys[i] = feat.atomKeys[a];
    labels[i] = feat.topology.labels[a];
    molType[i] = feat.topology.molType[a];
    element[i] = feat.topology.element[a];
    xyz[i * 3] = coords[a * 3];
    xyz[i * 3 + 1] = coords[a * 3 + 1];
    xyz[i * 3 + 2] = coords[a * 3 + 2];
  }
  return structure.bioemu2Pdb(keys, { labels, molType, element }, xyz, {
    links: feat.job.bondedAtomPairs ?? [],
  }) as string;
}

/** Atom indices (featuriser order) of each protein residue's CA, in job chain order. */
export function bioemu2ProteinCaAtoms(
  feat: Pick<Bioemu2Featurised, 'atomKeys' | 'topology' | 'chainIds'>,
): Int32Array {
  const order = bioemu2AtomOrder(feat.atomKeys, feat.chainIds);
  const out: number[] = [];
  for (const a of order) {
    if (feat.topology.molType[a] === 0 && feat.atomKeys[a][2] === 'CA') out.push(a);
  }
  return Int32Array.from(out);
}

function gatherCoords(coords: ArrayLike<number>, atoms: Int32Array): Float32Array {
  const out = new Float32Array(atoms.length * 3);
  for (let i = 0; i < atoms.length; i++) {
    out[i * 3] = coords[atoms[i] * 3];
    out[i * 3 + 1] = coords[atoms[i] * 3 + 1];
    out[i * 3 + 2] = coords[atoms[i] * 3 + 2];
  }
  return out;
}

/**
 * Rigidly superpose `coords` onto `reference` over the protein CA atoms so an ensemble steps
 * through one frame in the viewer. Internal geometry is untouched.
 */
export function superposeBioemu2Sample(
  coords: Float32Array,
  reference: Float32Array,
  caAtoms: Int32Array,
  nAtoms: number,
): Float32Array {
  if (caAtoms.length < 3) return coords;
  const fit = kabschAlign(gatherCoords(coords, caAtoms), gatherCoords(reference, caAtoms));
  if (!Number.isFinite(fit.rmsd)) return coords;
  const R = fit.rotation;
  const t = fit.translation;
  const out = new Float32Array(coords.length);
  for (let a = 0; a < nAtoms; a++) {
    const x = coords[a * 3];
    const y = coords[a * 3 + 1];
    const z = coords[a * 3 + 2];
    out[a * 3] = R[0] * x + R[1] * y + R[2] * z + t[0];
    out[a * 3 + 1] = R[3] * x + R[4] * y + R[5] * z + t[1];
    out[a * 3 + 2] = R[6] * x + R[7] * y + R[8] * z + t[2];
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// MD propagation: starting structure (x0) extraction
// ---------------------------------------------------------------------------------------------

/** The supplied starting structure cannot seed a propagation run for this job. */
export class Bioemu2StartStructureError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'Bioemu2StartStructureError';
  }
}

export interface Bioemu2X0ChainMatch {
  /** Job chain id. */
  chainId: string;
  /** Chain id the atoms were read from in the supplied structure. */
  structureChainId: string;
  /** `exact`: (chain, resSeq, atom) keys matched; `sequential`: residues matched by order. */
  method: 'exact' | 'sequential';
  kind: 'polymer' | 'ligand';
  residues: number;
}

export interface Bioemu2X0 {
  /** Real atoms x 3 in the featuriser's atom order (what `foldBioemu2`'s `propagation.x0` takes). */
  x0: Float32Array;
  chains: Bioemu2X0ChainMatch[];
  warnings: string[];
}

interface X0Residue {
  chain: string;
  resSeq: number;
  iCode: string;
  resName: string;
  het: boolean;
  atoms: Map<string, [number, number, number]>;
}

/** Protonation-state / force-field residue names an MD-prepared structure may carry. */
const X0_RESNAME_ALIASES: Record<string, string> = {
  HID: 'HIS', HIE: 'HIS', HIP: 'HIS', HSD: 'HIS', HSE: 'HIS', HSP: 'HIS',
  CYX: 'CYS', CYM: 'CYS', ASH: 'ASP', GLH: 'GLU', LYN: 'LYS',
};
const X0_LIGAND_MOL_TYPE = 3;

function x0ResName(name: string): string {
  const up = name.trim().toUpperCase();
  return X0_RESNAME_ALIASES[up] ?? up;
}

function x0AtomName(raw: string, resName: string): string {
  const name = raw.trim().toUpperCase().replace(/\*/g, "'");
  if (name === 'O1P') return 'OP1';
  if (name === 'O2P') return 'OP2';
  if (name === 'OT1') return 'O';
  if (name === 'OT2') return 'OXT';
  if (name === 'CD' && resName === 'ILE') return 'CD1';
  return name;
}

/** First model's heavy atoms grouped by residue in file order (first altLoc of each atom wins). */
function parseX0Residues(structureText: string): X0Residue[] {
  const trimmed = structureText.trim();
  const isCif = /^data_\S*/im.test(trimmed) || /^\s*(?:loop_\s+)?_atom_site\./im.test(trimmed);
  const pdbText = isCif ? mmcifToPdb(structureText, { firstModelOnly: true }) : structureText;
  const residues: X0Residue[] = [];
  const byKey = new Map<string, X0Residue>();
  for (const line of pdbText.split(/\r?\n/)) {
    if (line.startsWith('ENDMDL')) break;
    const het = line.startsWith('HETATM');
    if (!het && !line.startsWith('ATOM  ')) continue;
    if (line.length < 54) continue;
    const element = line.length >= 78 ? line.slice(76, 78).trim().toUpperCase() : '';
    const rawName = line.slice(12, 16);
    const bare = rawName.trim().toUpperCase();
    if (element === 'H' || element === 'D') continue;
    if (element === '' && /^\d?[HD]/.test(bare)) continue;
    const resName = x0ResName(line.slice(17, 20));
    if (resName === 'HOH' || resName === 'WAT' || resName === 'DOD') continue;
    const chain = line[21] === ' ' ? '' : line[21];
    const resSeq = Number.parseInt(line.slice(22, 26), 10);
    const iCode = line[26] === ' ' ? '' : line[26];
    const x = Number.parseFloat(line.slice(30, 38));
    const y = Number.parseFloat(line.slice(38, 46));
    const z = Number.parseFloat(line.slice(46, 54));
    if (!Number.isFinite(resSeq) || !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    const key = `${chain}|${resSeq}|${iCode}`;
    let residue = byKey.get(key);
    if (residue === undefined) {
      residue = { chain, resSeq, iCode, resName, het, atoms: new Map() };
      byKey.set(key, residue);
      residues.push(residue);
    } else if (residue.resName !== resName) {
      continue; // microheterogeneity: keep the first residue identity
    }
    const name = x0AtomName(rawName, resName);
    if (!residue.atoms.has(name)) residue.atoms.set(name, [x, y, z]);
  }
  return residues;
}

/**
 * Chain ids in the featuriser's layout order (upstream `entitiesOf`): chains are grouped entity
 * by entity, identical chains adjacent, which is what `topology.atomAsym` indexes.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function bioemu2LayoutChainIds(job: any): string[] {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const pairs: any[] = job?.bondedAtomPairs ?? [];
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const bonded = new Set(pairs.flatMap((pair: any[]) => pair.map((end: any[]) => end[0])));
  const entities: string[][] = [];
  const index = new Map<string, number>();
  for (const chain of job?.chains ?? []) {
    const mods = [...(chain.modifications ?? [])]
      .map((m: { code: string; position: number }) => [m.code, m.position] as [string, number])
      .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] - b[1]));
    let key: unknown;
    if (chain.kind === 'protein' || chain.kind === 'rna' || chain.kind === 'dna') {
      key = [chain.kind, chain.sequence, mods];
    } else if (chain.smiles != null) key = ['smiles', chain.smiles, []];
    else if (chain.ccdCodes.length === 1 && !bonded.has(chain.id)) key = ['ccd', chain.ccdCodes[0], []];
    else key = ['branched', chain.ccdCodes, []];
    const text = JSON.stringify(key);
    let at = index.get(text);
    if (at === undefined) {
      at = entities.length;
      index.set(text, at);
      entities.push([]);
    }
    entities[at].push(String(chain.id));
  }
  return entities.flat();
}

interface X0TargetResidue {
  label: string;
  atoms: number[];
}
interface X0TargetChain {
  chainId: string;
  ligand: boolean;
  residues: X0TargetResidue[];
}

/**
 * Starting coordinates for BioEmu2 MD propagation: the supplied PDB/mmCIF's heavy atoms laid out
 * in the featuriser's atom order.
 *
 * Each job chain is matched (a) exactly, by `(chain, resSeq, atomName)` with the featuriser's
 * 1-based residue numbering (what a BioEmu2/LocalFold-written PDB has), else (b) sequentially: a
 * polymer chain's residues are taken in file order, so author numbering that does not start at 1
 * or carries insertion codes still lines up, provided the residue count and every residue name
 * agree. Ligands fall back to an unused residue with the same component code and atom names.
 * Every atom of the job must be found; hydrogens, OXT, waters and unused chains are ignored.
 */
export function extractBioemu2X0(
  structureText: string,
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  topology: any,
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  job: any,
): Bioemu2X0 {
  const hint =
    'Connect a Fold, PULCHRA, cg2all, or PDB node to the template/structure port.';
  const fail: (detail: string) => never = (detail) => {
    throw new Bioemu2StartStructureError(
      `Propagation requires an all-atom starting structure matching this sequence (${detail}). ${hint}`,
    );
  };
  if (typeof structureText !== 'string' || structureText.trim().length === 0) {
    fail('no starting structure was supplied');
  }
  const names: string[] = topology.names;
  const nAtoms = names.length;
  const layoutIds = bioemu2LayoutChainIds(job);

  // Job chains -> residues -> atom indices, straight from the featuriser's topology.
  const targets: X0TargetChain[] = [];
  const chainOfAsym = new Map<number, X0TargetChain>();
  let lastResidue = -1;
  let lastAsym = -1;
  for (let a = 0; a < nAtoms; a++) {
    const asym = Number(topology.atomAsym[a]);
    let chain = chainOfAsym.get(asym);
    if (chain === undefined) {
      const chainId = layoutIds[asym];
      if (chainId === undefined) throw new Error('BioEmu2 topology and job disagree on the chain layout.');
      chain = { chainId, ligand: topology.molType[a] === X0_LIGAND_MOL_TYPE, residues: [] };
      chainOfAsym.set(asym, chain);
      targets.push(chain);
    }
    const residue = Number(topology.residueIdx[a]);
    if (residue !== lastResidue || asym !== lastAsym) {
      chain.residues.push({ label: x0ResName(String(topology.labels[a])), atoms: [] });
      lastResidue = residue;
      lastAsym = asym;
    }
    chain.residues[chain.residues.length - 1].atoms.push(a);
  }

  const parsed = parseX0Residues(structureText);
  if (parsed.length === 0) fail('the structure has no ATOM/HETATM records');
  const byChain = new Map<string, X0Residue[]>();
  for (const r of parsed) {
    let list = byChain.get(r.chain);
    if (list === undefined) byChain.set(r.chain, (list = []));
    list.push(r);
  }
  const polymerOf = (id: string) => (byChain.get(id) ?? []).filter((r) => !r.het);
  const claimed = new Set<X0Residue>();
  const assigned = new Map<X0TargetChain, { residues: X0Residue[]; match: Bioemu2X0ChainMatch }>();
  const problems: string[] = [];
  const warnings: string[] = [];
  // PDB residue names hold three characters, so a longer CCD code arrives truncated.
  const sameCode = (label: string, resName: string) =>
    resName === label || (label.length > 3 && resName === label.slice(0, 3));
  const namesAgree = (target: X0TargetResidue, r: X0Residue) =>
    target.label === 'UNK' || sameCode(target.label, r.resName);
  const hasAllAtoms = (target: X0TargetResidue, r: X0Residue) =>
    target.atoms.every((a) => r.atoms.has(names[a]));
  const assign = (
    chain: X0TargetChain,
    residues: X0Residue[],
    method: Bioemu2X0ChainMatch['method'],
  ) => {
    for (const r of residues) claimed.add(r);
    assigned.set(chain, {
      residues,
      match: {
        chainId: chain.chainId,
        structureChainId: residues[0]?.chain ?? '',
        method,
        kind: chain.ligand ? 'ligand' : 'polymer',
        residues: residues.length,
      },
    });
  };

  // (a) exact: chain id + 1-based residue number + residue name.
  for (const chain of targets) {
    const pool = byChain.get(chain.chainId);
    if (pool === undefined) continue;
    const plain = new Map<number, X0Residue>();
    for (const r of pool) if (r.iCode === '' && !plain.has(r.resSeq)) plain.set(r.resSeq, r);
    const picked: X0Residue[] = [];
    for (let i = 0; i < chain.residues.length; i++) {
      const r = plain.get(i + 1);
      if (r === undefined || claimed.has(r) || !namesAgree(chain.residues[i], r)) break;
      if (chain.ligand && !hasAllAtoms(chain.residues[i], r)) break;
      picked.push(r);
    }
    if (picked.length !== chain.residues.length) continue;
    assign(chain, picked, 'exact');
    if (!chain.ligand) {
      const extra = polymerOf(chain.chainId).length - picked.length;
      if (extra > 0) {
        warnings.push(
          `Starting structure chain ${chain.chainId} has ${extra} residue(s) beyond the ${picked.length}-residue sequence; they were ignored.`,
        );
      }
    }
  }

  // (b) sequential: polymer residues in file order; ligands by component code + atom names.
  const usedStructureChains = () =>
    new Set([...assigned.values()].filter((v) => v.match.kind === 'polymer').map((v) => v.match.structureChainId));
  for (const chain of targets) {
    if (assigned.has(chain)) continue;
    if (chain.ligand) {
      const picked: X0Residue[] = [];
      for (const target of chain.residues) {
        const found = parsed.find(
          (r) =>
            !claimed.has(r) &&
            !picked.includes(r) &&
            (target.label === 'UNK'
              ? r.het && r.atoms.size === target.atoms.length
              : sameCode(target.label, r.resName)) &&
            hasAllAtoms(target, r),
        );
        if (found === undefined) break;
        picked.push(found);
      }
      if (picked.length === chain.residues.length) {
        assign(chain, picked, 'sequential');
      } else {
        const label = chain.residues[picked.length]?.label ?? 'ligand';
        const partial = parsed.find((r) => !claimed.has(r) && sameCode(label, r.resName));
        problems.push(
          partial
            ? `ligand ${label} (chain ${chain.chainId}) is in the structure but lacks atoms ${chain.residues[picked.length].atoms
                .map((a) => names[a])
                .filter((n) => !partial.atoms.has(n))
                .slice(0, 4)
                .join(', ')}`
            : `ligand ${label} (chain ${chain.chainId}) is not in the structure`,
        );
      }
      continue;
    }
    const used = usedStructureChains();
    const fits = (pool: X0Residue[]) =>
      pool.length === chain.residues.length && pool.every((r, i) => namesAgree(chain.residues[i], r));
    const own = polymerOf(chain.chainId);
    let pick: X0Residue[] | null = !used.has(chain.chainId) && own.length > 0 && fits(own) ? own : null;
    if (pick === null) {
      for (const id of byChain.keys()) {
        if (used.has(id)) continue;
        const pool = polymerOf(id);
        if (pool.length > 0 && fits(pool)) {
          pick = pool;
          break;
        }
      }
    }
    if (pick !== null) {
      assign(chain, pick, 'sequential');
      continue;
    }
    if (own.length === 0 || used.has(chain.chainId)) {
      problems.push(`no structure chain matches the ${chain.residues.length}-residue chain ${chain.chainId}`);
    } else if (own.length !== chain.residues.length) {
      problems.push(
        `chain ${chain.chainId} has ${own.length} residues in the structure but ${chain.residues.length} in the sequence`,
      );
    } else {
      const at = own.findIndex((r, i) => !namesAgree(chain.residues[i], r));
      problems.push(
        `chain ${chain.chainId} residue ${at + 1} is ${own[at].resName} (${own[at].resSeq}${own[at].iCode}) in the structure but ${chain.residues[at].label} in the sequence`,
      );
    }
  }

  // Every job atom must now be present.
  const x0 = new Float32Array(nAtoms * 3);
  const missing: string[] = [];
  let missingCount = 0;
  let mappedResidues = 0;
  let caOnlyResidues = 0;
  for (const chain of targets) {
    const got = assigned.get(chain);
    for (let i = 0; i < chain.residues.length; i++) {
      const target = chain.residues[i];
      const r = got?.residues[i];
      if (r !== undefined && !chain.ligand) {
        mappedResidues += 1;
        if (r.atoms.size <= 1 && target.atoms.length > 1) caOnlyResidues += 1;
      }
      for (const a of target.atoms) {
        const xyz = r?.atoms.get(names[a]);
        if (xyz === undefined) {
          missingCount += 1;
          if (missing.length < 4) missing.push(`${chain.chainId}:${target.label}${i + 1}:${names[a]}`);
          continue;
        }
        x0[a * 3] = xyz[0];
        x0[a * 3 + 1] = xyz[1];
        x0[a * 3 + 2] = xyz[2];
      }
    }
  }
  if (missingCount > 0) {
    const parts = [`missing ${missingCount} atom${missingCount === 1 ? '' : 's'}, e.g. ${missing.join(', ')}`];
    if (problems.length > 0) parts.push(problems.slice(0, 3).join('; '));
    if (mappedResidues > 0 && caOnlyResidues > mappedResidues / 2) {
      parts.push('the structure looks Cα-only or backbone-only: rebuild side chains with PULCHRA or cg2all first');
    }
    fail(parts.join('; '));
  }
  return { x0, chains: targets.map((chain) => assigned.get(chain)!.match), warnings };
}

/**
 * Frame label of a propagation run. Frames are numbered 1..steps (the supplied x0 is not
 * re-emitted) and frame k sits `k * lagNs` after the start:
 * `"<label> · BioEmu2 MD · t=10ns (1/5)"`, or with several trajectories
 * `"<label> · BioEmu2 MD · Traj 1 · t=10ns (1/5)"`.
 */
export function bioemu2PropagationFrameLabel(
  label: string,
  frame: { trajectoryIndex: number; frameIndex: number },
  run: { trajectories: number; steps: number; lagNs: number },
): string {
  const step = frame.frameIndex + 1;
  const traj = run.trajectories > 1 ? ` · Traj ${frame.trajectoryIndex + 1}` : '';
  return `${label} · BioEmu2 MD${traj} · t=${formatBioemu2LagNs(step * run.lagNs)} (${step}/${run.steps})`;
}

export interface Bioemu2Conformer {
  /** 0-based sample index (propagation: `trajectoryIndex * steps + frameIndex`). */
  sampleIndex: number;
  /** MD propagation only: 0-based trajectory this frame belongs to. */
  trajectoryIndex?: number;
  /** MD propagation only: 0-based frame within its trajectory (frame k is `(k + 1) * lagNs` after x0). */
  frameIndex?: number;
  pdbText: string;
  /** Protein CA coordinates [L * 3] in input chain order. */
  caCoords: Float32Array;
  chainIds: string[];
  resNums: number[];
}

export interface Bioemu2PredictInput extends Bioemu2JobInput {
  alignment?: Bioemu2Alignment;
  name?: string;
}

export interface Bioemu2PropagationOptions {
  /** All-atom starting structure (PDB or mmCIF text) matching the job. */
  structureText: string;
  /** Lag time between consecutive frames, in ns. */
  lagNs: number;
  /** Frames per trajectory. */
  steps: number;
}

export interface Bioemu2PredictOptions {
  /** Conformers to sample; with `propagation`, the number of independent trajectories. */
  samples: number;
  steps: number;
  /** Trunk recycles; BioEmu2 runs `recycles + 1` trunk passes. */
  recycles: number;
  seed: number;
  mode: Bioemu2Mode;
  /** MD propagation (`mode: 'propagation'`): `samples` trajectories of `steps` frames from x0. */
  propagation?: Bioemu2PropagationOptions;
  signal?: AbortSignal;
  /** Hard token ceiling checked against the featurised job before any GPU work. */
  maxTokens?: number;
  onProgress?: (fraction: number, stage: string) => void;
  /** Fired as each diffusion batch lands (`done` conformers out of `total`). */
  onSamples?: (done: number, total: number) => void;
}

export interface Bioemu2PredictResult {
  conformers: Bioemu2Conformer[];
  sequence: string;
  chainLengths: number[];
  tokens: number;
  atoms: number;
  msaRows: number;
  mode: Bioemu2Mode;
  /** MD propagation only: how the starting structure was matched and what the run produced. */
  propagation?: {
    trajectories: number;
    steps: number;
    lagNs: number;
    chains: Bioemu2X0ChainMatch[];
    warnings: string[];
  };
  stepScale: number;
  passes: number;
  steps: number;
  denoiserCalls: number;
  deviceMiB: { activations: number; weights: number } | null;
  timings: Record<string, number>;
}

function abortError(): DOMException {
  return new DOMException('BioEmu2 fold aborted', 'AbortError');
}

export async function loadBioemu2(
  importVendor: ImportVendor,
  onWeights: (p: { loadedBytes: number; totalBytes: number }) => void,
) {
  const [storeMod, dtypeMod, manifests, featurise, inputs, structure, foldMod, networkMod] =
    await Promise.all([
      importVendor('shared/bundles/http-tensor-store.js'),
      importVendor('shared/weights/dtype.js'),
      importVendor('shared/bundles/manifests/index.js'),
      importVendor('shared/bioemu2/featurise.js'),
      importVendor('shared/bioemu2/inputs.js'),
      importVendor('shared/bioemu2/structure.js'),
      importVendor('webgpu/bioemu2/fold.js'),
      importVendor('webgpu/bioemu2/network.js'),
    ]);

  const manifest = await manifests.loadManifest('bioemu2');
  const store = await storeMod.HttpTensorStore.fromManifest(
    manifests.bundleBaseUrl('bioemu2'),
    manifest,
    onWeights,
  );
  store.prefetch?.();
  // The reader webgpu/bioemu2 takes (upstream loadBioemu2Weights).
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const read: any = (name: string) => store.tensor(name);
  read.source = async (name: string) => {
    await store.open(name);
    return store.tensorSource(name);
  };
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  read.decode = (source: any) =>
    dtypeMod.readTensor(source.record, source.buffer, source.byteOffset, true);
  read.has = async (name: string) => manifest.tensors[name] !== undefined;
  read.manifest = async () => manifest;

  // One network a device, its ~815 MiB of FP16 weights resident between folds.
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const networks = new WeakMap<GPUDevice, any>();
  const networkFor = (device: GPUDevice) => {
    let network = networks.get(device);
    if (network === undefined || network.read !== read) {
      network?.ops.destroyWeights();
      network = new networkMod.Bioemu2Gpu(device, read);
      networks.set(device, network);
    }
    return network;
  };

  /** Give the device back (model switch / dispose); returns the GPU bytes released. */
  function release(device: GPUDevice | null): number {
    let bytes = 0;
    if (device) {
      const network = networks.get(device);
      if (network !== undefined) {
        bytes = Number(network.ops.weightBytes ?? 0) + Number(network.ops.bytes ?? 0);
        try {
          network.ops.destroyWeights();
        } catch {
          /* device already lost */
        }
        networks.delete(device);
      }
    }
    try {
      store.releaseDecoded?.();
    } catch {
      /* ignore */
    }
    return bytes;
  }

  async function predict(
    device: GPUDevice,
    input: Bioemu2PredictInput,
    opts: Bioemu2PredictOptions,
  ): Promise<Bioemu2PredictResult> {
    const { signal } = opts;
    if (signal?.aborted) throw abortError();
    const progress = opts.onProgress ?? (() => {});
    const propagating = opts.mode === 'propagation';
    if (propagating && !opts.propagation) {
      throw new Bioemu2StartStructureError(
        'BioEmu2 MD propagation requires an all-atom starting structure. Connect a Fold, PULCHRA, cg2all, or PDB node to the template/structure port.',
      );
    }
    // Propagation conditions the equilibrium sampler on x0 and a lag time (upstream featurises it so).
    const samplerMode = propagating ? 'equilibrium' : (opts.mode as 'equilibrium' | 'structure');
    progress(0, 'featurising');
    const feat = await featuriseBioemu2Job(
      { featurise, inputs },
      input,
      { mode: samplerMode, alignment: input.alignment ?? null, seed: opts.seed, name: input.name, signal },
    );
    if (opts.maxTokens !== undefined && feat.tokens > opts.maxTokens) {
      throw new Error(
        `BioEmu2 job has ${feat.tokens} tokens (${feat.atoms} atoms), exceeding the WebGPU memory ceiling (${opts.maxTokens} tokens). Ligands and modified residues cost one token per heavy atom.`,
      );
    }
    if (signal?.aborted) throw abortError();

    // The starting structure is checked against the featurised atoms before any GPU work.
    const trajSteps = propagating ? Math.max(1, Math.round(opts.propagation!.steps)) : 1;
    const start = propagating
      ? extractBioemu2X0(opts.propagation!.structureText, feat.topology, feat.job)
      : null;
    const lagNs = propagating ? opts.propagation!.lagNs : 0;
    if (propagating && !(Number.isFinite(lagNs) && lagNs > 0)) {
      throw new Error(`BioEmu2 MD propagation needs a positive lag time (got ${lagNs} ns).`);
    }

    const passes = Math.max(1, Math.round(opts.recycles) + 1);
    const runs = Math.max(1, Math.round(opts.samples));
    // Propagation returns `runs` trajectories of `trajSteps` frames, trajectory by trajectory.
    const total = runs * trajSteps;
    const result = await foldMod.foldBioemu2(device, read, feat.features, {
      network: networkFor(device),
      samples: runs,
      steps: opts.steps,
      passes,
      seed: opts.seed,
      mode: samplerMode,
      ...(start ? { propagation: { x0: start.x0, lagNs, steps: trajSteps } } : {}),
      onProgress: (stage: string, done: number, of: number) => {
        // Throwing AbortError from the callback is how upstream's sampler is stopped.
        if (signal?.aborted) throw abortError();
        const frac = of > 0 ? done / of : 0;
        if (stage === 'trunk') progress(0.02 + 0.13 * frac, `trunk ${done}/${of}`);
        else progress(0.15 + 0.85 * frac, `diffusion ${done}/${of}`);
      },
      onSamples: (landed: Float32Array[], first: number) => {
        opts.onSamples?.(Math.min(total, first + landed.length), total);
      },
    });
    // A stop mid-ensemble returns the finished batches; a cancelled run emits nothing partial.
    if (result.stopped || signal?.aborted) throw abortError();
    const frames = result.samples as Float32Array[];
    if (frames.length !== total) {
      throw new Error(`BioEmu2 returned ${frames.length} samples, expected ${total}.`);
    }

    const proteins = input.proteinChains.map((s) => s.toUpperCase()).filter((s) => s.length > 0);
    const sequence = proteins.join('');
    const chainLengths = proteins.map((s) => s.length);
    const nAtoms = feat.atomKeys.length;
    const caAtoms = bioemu2ProteinCaAtoms(feat);
    const conformers: Bioemu2Conformer[] = [];
    // Ensembles are superposed onto their first sample; trajectory frames onto the start x0, so
    // every trajectory plays in the starting structure's frame.
    let reference: Float32Array | null = start ? start.x0 : null;
    for (let k = 0; k < frames.length; k++) {
      const raw = frames[k].subarray(0, nAtoms * 3);
      for (let i = 0; i < raw.length; i++) {
        if (!Number.isFinite(raw[i])) {
          throw new Error(`Nonfinite coordinates in BioEmu2 sample ${k + 1}.`);
        }
      }
      const coords: Float32Array =
        reference === null ? raw : superposeBioemu2Sample(raw, reference, caAtoms, nAtoms);
      if (reference === null) reference = coords;
      const pdbText = bioemu2SampleToPdb(structure, feat, coords);
      const parsed = parsePdbBackbone(pdbText);
      const exact = parsed.nResidues === sequence.length;
      conformers.push({
        sampleIndex: k,
        ...(start ? { trajectoryIndex: Math.floor(k / trajSteps), frameIndex: k % trajSteps } : {}),
        pdbText,
        caCoords: exact ? parsed.caCoords : gatherCoords(coords, caAtoms),
        chainIds: exact
          ? parsed.chainIds
          : Array.from(caAtoms, (a) => feat.atomKeys[a][0]),
        resNums: exact ? parsed.resNums : Array.from(caAtoms, (a) => feat.atomKeys[a][1]),
      });
      if (conformers[k].caCoords.length !== sequence.length * 3) {
        throw new Error('BioEmu2 exported protein residues inconsistent with the input.');
      }
    }
    return {
      conformers,
      sequence,
      chainLengths,
      tokens: feat.tokens,
      atoms: feat.atoms,
      msaRows: feat.msaRows,
      mode: propagating ? 'propagation' : result.mode,
      ...(start
        ? {
            propagation: {
              trajectories: runs,
              steps: trajSteps,
              lagNs,
              chains: start.chains,
              warnings: start.warnings,
            },
          }
        : {}),
      stepScale: result.stepScale,
      passes,
      steps: opts.steps,
      denoiserCalls: Number(result.calls ?? 0),
      deviceMiB: result.deviceMiB ?? null,
      timings: result.timings ?? {},
    };
  }

  return { predict, release, megabytes: Number(store.totalBytes ?? 0) / 1048576 };
}

export type LoadedBioemu2 = Awaited<ReturnType<typeof loadBioemu2>>;
