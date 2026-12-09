// BioEmu2 (Microsoft Research, MIT) runner for the localfold-af2 worker.
// Mirrors upstream `web/bioemu2-model.js`: the bundle is read through an HttpTensorStore, the
// network stays resident per GPUDevice between folds, and the job goes through the vendored
// AF3-style job JSON -> `bioemu2JobFromAf3Json` -> `featuriseBioemu2` path. Vendor modules are
// imported lazily through `importVendor` (never bundled by Vite); the pure helpers below take the
// vendor modules as arguments so Node tests can exercise the real featuriser and PDB writer.

import { kabschAlign } from '$lib/protein-ops/kabsch';
import { parsePdbBackbone } from '$lib/protein-ops/pdb';
import type { Bioemu2Mode } from '$lib/engine/bioemu2-constants';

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

export interface Bioemu2Conformer {
  /** 0-based sample index. */
  sampleIndex: number;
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

export interface Bioemu2PredictOptions {
  samples: number;
  steps: number;
  /** Trunk recycles; BioEmu2 runs `recycles + 1` trunk passes. */
  recycles: number;
  seed: number;
  mode: Bioemu2Mode;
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
    progress(0, 'featurising');
    const feat = await featuriseBioemu2Job(
      { featurise, inputs },
      input,
      { mode: opts.mode, alignment: input.alignment ?? null, seed: opts.seed, name: input.name, signal },
    );
    if (opts.maxTokens !== undefined && feat.tokens > opts.maxTokens) {
      throw new Error(
        `BioEmu2 job has ${feat.tokens} tokens (${feat.atoms} atoms), exceeding the WebGPU memory ceiling (${opts.maxTokens} tokens). Ligands and modified residues cost one token per heavy atom.`,
      );
    }
    if (signal?.aborted) throw abortError();

    const passes = Math.max(1, Math.round(opts.recycles) + 1);
    const total = Math.max(1, Math.round(opts.samples));
    const result = await foldMod.foldBioemu2(device, read, feat.features, {
      network: networkFor(device),
      samples: total,
      steps: opts.steps,
      passes,
      seed: opts.seed,
      mode: opts.mode,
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
    let reference: Float32Array | null = null;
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
      mode: result.mode,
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
