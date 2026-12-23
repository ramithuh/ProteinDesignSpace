// Pure-TS multi-block 3D comparison & structural alignment helper.
// Builds color-coded Mol* multi-model overlays (Kabsch-aligned when same length or
// sharing a designed backbone, with chain-role/sequence matching for multi-chain complexes,
// or clean +X side-by-side offset when Side-by-Side layout is toggled) + pairwise inter-model
// Cα RMSD/TM-score and all-atom mmCIF preservation for holo/DNA structures.

import {
  applyTransformToPdb,
  computeGeometryStats,
  kabschAlign,
  kabschAlignSubstructure,
  type GeometryStats,
  type KabschResult,
} from '$lib/protein-ops/kabsch';
import { parseStructureText, type ParsedStructure } from '$lib/protein-ops/pdb';
import { computeIpsae, sliceProteinPae } from '$lib/protein-ops/ipsae';
import {
  joinKeyedCollections,
  type ComparisonPairingMode,
  type JoinedBranchEntry,
  type JoinedCollectionRow,
  type KeyedCollectionBranch,
  type KeyedCollectionItem,
  type KeyedCollectionJoinResult,
} from '$lib/kernel/compare-kernel';
import { ADAPTER_REGISTRY } from './registry';
import { resolveFoldConfidence, selectFoldRepresentative } from './bio-capabilities';
import { analyzeSequence, type SequenceAnalysis } from './peek';
import {
  buildStructureParentIndex,
  findLineageMismatches,
  lineageMemberRoots,
  resolveLineageSelections,
  type LineageBranchInput,
  type LineageResolution,
} from './compare-lineage';
import {
  TRACK_NOUN,
  branchRepresentsStructure,
  deriveResidueTrackFromStructure,
  findIdenticalTrackGroups,
  isTrackSemantics,
  type TrackMergeGroup,
} from './compare-identity';
import type {
  AtomGranularity,
  BfactorSemantics,
  CanonicalArtifact,
  CollectionKind,
  DesignabilityMetrics,
  FoldedStructure,
  MutationMatrixArtifact,
  PropertyTableArtifact,
  ResidueTrackArtifact,
  SequenceSet,
  StructureArtifact,
  TrajectoryFramesArtifact,
  WorkflowGraph,
} from './types';

export {
  joinKeyedCollections,
  type ComparisonPairingMode,
  type JoinedBranchEntry,
  type JoinedCollectionRow,
  type KeyedCollectionBranch,
  type KeyedCollectionItem,
  type KeyedCollectionJoinResult,
};

export interface BranchCandidateRef {
  nodeId: string;
  kind: 'metrics' | 'fold' | 'structure' | 'trajectory' | 'sequence';
  index: number;
  key: string;
  sequenceId: string;
  sequence: string;
  /** Optional human-readable label (e.g. `Design 1`) for multi-design structure collections. */
  displayLabel?: string;
  /** Artifact id of this member's own structure (lineage join key; never `designKey`). */
  selfStructureId?: string;
  /** Artifact id of the structure this member was derived from. */
  parentStructureId?: string;
  /** 0-based parent design ordinal, when the producer recorded one. */
  designIndex?: number;
}

export interface CompareColorSlot {
  badge: string;
  css: string;
  hex: number;
}

export const COMPARE_PALETTE: CompareColorSlot[] = [
  { badge: 'A', css: '#38bdf8', hex: 0x38bdf8 }, // Sky
  { badge: 'B', css: '#f59e0b', hex: 0xf59e0b }, // Amber
  { badge: 'C', css: '#c084fc', hex: 0xc084fc }, // Violet
  { badge: 'D', css: '#34d399', hex: 0x34d399 }, // Emerald
  { badge: 'E', css: '#fb7185', hex: 0xfb7185 }, // Rose
  { badge: 'F', css: '#22d3ee', hex: 0x22d3ee }, // Cyan
];

export const REFERENCE_BACKBONE_COLOR = {
  css: '#94a3b8',
  hex: 0x94a3b8,
};

export type CompareColorMode = 'by-model' | 'plddt' | 'track';

/** One selectable track on a merged cartoon (Dyna-1 + ThermoMPNN on the same backbone). */
export interface MergedTrackOption {
  nodeId: string;
  modelId: string;
  badge: string;
  label: string;
  semantics: BfactorSemantics;
}

/** How a viewer model stands in for identical branches that were merged into it. */
export interface ViewerMergeInfo {
  groupId: string;
  /** `primary` = the visible cartoon with the legend chip; `secondary` = an alternative track kept hidden. */
  role: 'primary' | 'secondary';
  /** Labels of plain branches (and the `Designed` ghost) dropped because this model already shows them. */
  absorbedLabels: string[];
  /** e.g. `Dyna-1 flexibility painted on Design Backbone`. */
  caption: string;
  rmsd: number;
  evidence: 'lineage' | 'geometry';
  tracks: MergedTrackOption[];
  activeTrackNodeId: string | null;
}

export interface ViewerModelSpec {
  id: string;
  nodeId: string | null;
  badge?: string;
  label: string;
  pdbText: string;
  colorHex: number;
  colorCss: string;
  alpha: number;
  colorByPlddt?: boolean;
  /** Paint this model by its per-residue track B-factors (Track color mode). */
  colorByTrack?: boolean;
  /** Semantic meaning of this model's B-factors (drives track coloring & hover units). */
  bfactorSemantics?: BfactorSemantics;
  isReference?: boolean;
  visible: boolean;
  metricSummary?: string;
  mergedFrom?: ViewerMergeInfo;
}

export interface CompareBranchSummary {
  nodeId: string;
  label: string;
  adapterId: string;
  badge: string;
  colorCss: string;
  colorHex: number;
  hasOutputs: boolean;
  has3D: boolean;
  kind: 'metrics' | 'fold' | 'structure' | 'sequence' | 'track' | 'table' | 'none';
  structureId: string | null;
  designedPdb: string | null;
  pdbText: string | null;
  cifText?: string | null;
  caCoords: Float32Array | null;
  resNums: number[] | null;
  chainIds?: string[] | null;
  chainLengths?: number[] | null;
  chainRoles?: Record<string, 'target' | 'binder' | 'scaffold'> | null;
  sequence?: string | null;
  motifIndices?: number[] | null;
  nativeMotifCoords?: number[][] | null;
  benchmarkId?: string | null;
  hasNonProtein3D?: boolean;
  /** Semantic meaning of the rendered B-factors (track-bearing when Dyna-1 / ΔΔG / LLR / GNINA). */
  bfactorSemantics?: BfactorSemantics | null;
  parentStructureId?: string | null;
  /** Per-residue 1D track emitted by the same node (ResidueTrack, or MutationMatrix mean per position). */
  residueTrack?: ResidueTrackArtifact | null;
  /** Tabular property/assay output emitted by the same node (e.g. code-transform assay, StaB-ddG, AIMNet2, ADMET-AI). */
  propertyTable?: PropertyTableArtifact | null;
  atomGranularity?: AtomGranularity | null;
  /** Chain IDs parsed from the rendered text (cifText || pdbText). */
  renderedChainIds?: string[] | null;
  /** Non-protein content of the rendered text (identity guard for holo / docked poses). */
  ligandNames?: string[] | null;
  nucleicAcidChains?: string[] | null;
  /** Polymer `ATOM` record count of the rendered text (identity guard for Cα-only vs rebuilt). */
  renderedAtomCount?: number | null;
  length: number | null;
  sequenceId: string | null;
  candidateKey?: string | null;
  /** Branch-local candidate / artifact identifier (kept separate from shared `candidateKey` pairing key). */
  branchCandidateLabel?: string | null;
  missingSelectedCandidate?: boolean;
  rankingPolicy?: string;
  branchRank?: number | null;
  confidenceAvailable?: boolean;
  collectionKind?: CollectionKind;
  /** Root design this branch currently shows (e.g. `Design 2`) when it belongs to a lineage family. */
  designTag?: string | null;
  /** How lineage linking settled this branch's candidate (`null` when it has no compared relatives). */
  lineage?: {
    via: LineageResolution['via'];
    anchorNodeId: string | null;
    familyNodeIds: string[];
    mismatch: boolean;
  } | null;
  candidateCount: number;
  selectedIndex: number;
  scRmsd: number | null;
  scTm: number | null;
  meanPlddt: number | null;
  ptm: number | null;
  ptmRna: number | null;
  iptm: number | null;
  ipae: number | null;
  ipsae: number | null;
  ipsaeMin: number | null;
  binderPlddt: number | null;
  targetPlddt: number | null;
  binderScRmsd: number | null;
  targetAlignedBinderRmsd: number | null;
  genMotifRmsd: number | null;
  refoldMotifRmsd: number | null;
  designable: boolean | null;
  foldElapsedMs: number | null;
  geometry: GeometryStats | null;
  pae: Float32Array | null;
  mpnnScore: number | null;
  globalScore: number | null;
  seqRecoveryPct: number | null;
  seqAnalysis: SequenceAnalysis | null;
}

export type CompareBranchMetrics = CompareBranchSummary;

export interface PairwiseAgreement {
  nodeIdA?: string;
  nodeIdB?: string;
  labelA: string;
  labelB: string;
  badgeA: string;
  badgeB: string;
  rmsd: number;
  tmScore: number;
  alignedResidues?: number;
  isSubstructure?: boolean;
  /** True when both compared branches share an upstream template/structure ancestor. */
  hasSharedTemplate?: boolean;
  /** Qualified alignment method label (e.g. 'Motif Kabsch' vs 'Substructure Kabsch'). */
  alignmentLabel?: string;
}

export interface ComparisonState {
  branches: CompareBranchSummary[];
  models: ViewerModelSpec[];
  effectiveLayout: 'overlay' | 'side-by-side';
  forcedSideBySide: boolean;
  kabschAligned: boolean;
  /** True when all compared branches are scorer outputs sharing the exact same pre-aligned designed backbone. */
  isPreAlignedSharedBackbone: boolean;
  sharedReferenceLabel: string | null;
  pairwise: PairwiseAgreement | null;
  /** Pairwise agreements across all alignable pairs (for 3–4 block comparisons). */
  allPairwise: PairwiseAgreement[];
  /** Active candidate pairing mode across compared branches. */
  pairingMode: ComparisonPairingMode;
  /** Human-readable label distinguishing candidate-identity pairing vs branch-best ranking. */
  pairingLabel: string;
  /** Currently paired candidate key when in `'by-candidate'` mode (or `null` when unavailable). */
  selectedCandidateKey: string | null;
  /** Ordered union of candidate keys across compared branches. */
  candidateKeys: string[];
  /** Keyed join rows across all compared branches, explicitly flagging missing members. */
  pairedCandidates: JoinedCollectionRow<BranchCandidateRef>[];
  /** Color mode actually applied (`null` request → `track` when any track branch exists). */
  effectiveColorMode: CompareColorMode;
  /** Distinct per-residue track semantics among renderable branches (gates the `Track` button). */
  trackSemantics: BfactorSemantics[];
  /** Identical-structure merge groups applied to `models` (Overlay only). */
  mergeGroups: CompareMergeGroup[];
  /** Model ID that absorbed the synthetic `ref-designed` ghost, or `null`. */
  ghostAbsorbedBy: string | null;
  /** Number of models hidden or dropped by merging (`· N merged` in the viewer label). */
  mergedModelCount: number;
  /** Number of models that WOULD merge in Overlay (non-zero while split, to offer re-merging). */
  mergeableModelCount: number;
  /** Whether lineage linking was applied (`followLineage` option, default `true`). */
  followLineage: boolean;
  /** Explains a lineage-linked selection (e.g. `A shows Design 2, the parent of B's top fold`). */
  lineageNote: string | null;
  /** Set when two compared branches of one lineage family show different designs. */
  lineageWarning: string | null;
  /** Per-branch dropdown labels by candidate index (e.g. `#3 · Design 2`). */
  candidateLabels: Record<string, string[]>;
}

export interface CompareMergeGroup extends TrackMergeGroup {
  /** Model shown for the group (the active track). */
  primaryModelId: string;
  /** `branch-<nodeId>` for every member (hide / solo toggle all of them together). */
  memberModelIds: string[];
  caption: string;
}

interface ChainSegment {
  chainId: string;
  start: number;
  length: number;
  role?: 'target' | 'binder' | 'scaffold';
  seq: string;
}

const IDENTITY_ROT = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);

function isMmcifText(text: string): boolean {
  return /^\s*(data_|loop_|_atom_site\.)/m.test(text);
}

function centroidOf(coords: Float32Array): [number, number, number] {
  const n = Math.floor(coords.length / 3);
  if (n === 0) return [0, 0, 0];
  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (let i = 0; i < n; i++) {
    cx += coords[i * 3];
    cy += coords[i * 3 + 1];
    cz += coords[i * 3 + 2];
  }
  return [cx / n, cy / n, cz / n];
}

interface CifTokSpan {
  value: string;
  start: number;
  end: number;
}

function tokenizeCifLineWithSpans(line: string): CifTokSpan[] {
  const out: CifTokSpan[] = [];
  let i = 0;
  const len = line.length;
  while (i < len) {
    while (i < len && (line[i] === ' ' || line[i] === '\t' || line[i] === '\r')) i++;
    if (i >= len || line[i] === '#') break;
    const start = i;
    if (line[i] === "'" || line[i] === '"') {
      const q = line[i++];
      while (
        i < len &&
        !(
          line[i] === q &&
          (i + 1 === len || line[i + 1] === ' ' || line[i + 1] === '\t' || line[i + 1] === '\r')
        )
      ) {
        i++;
      }
      if (i < len) i++;
      out.push({ value: line.slice(start + 1, i - 1), start, end: i });
    } else {
      while (i < len && line[i] !== ' ' && line[i] !== '\t' && line[i] !== '\r') i++;
      out.push({ value: line.slice(start, i), start, end: i });
    }
  }
  return out;
}

/** Apply rigid rotation R + translation t to every `_atom_site` row of an mmCIF string. */
function applyTransformToCif(cifText: string, R: Float64Array, t: Float64Array): string {
  const lines = cifText.split('\n');
  const out = lines.slice();
  let inLoop = false;
  let cols: string[] = [];
  let inAtomSiteData = false;
  let iX = -1;
  let iY = -1;
  let iZ = -1;
  let maxCoordCol = -1;

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (trimmed === 'loop_') {
      inLoop = true;
      cols = [];
      inAtomSiteData = false;
      iX = iY = iZ = maxCoordCol = -1;
      continue;
    }
    if (inLoop && trimmed.startsWith('_')) {
      cols.push(trimmed.split(/\s+/)[0]);
      continue;
    }
    if (inLoop && cols.length > 0 && !inAtomSiteData) {
      if (cols[0].startsWith('_atom_site.')) {
        iX = cols.indexOf('_atom_site.Cartn_x');
        iY = cols.indexOf('_atom_site.Cartn_y');
        iZ = cols.indexOf('_atom_site.Cartn_z');
        maxCoordCol = Math.max(iX, iY, iZ);
        inAtomSiteData = iX >= 0 && iY >= 0 && iZ >= 0;
      }
      inLoop = false;
    }
    if (inAtomSiteData) {
      if (
        trimmed === '' ||
        trimmed.startsWith('#') ||
        trimmed.startsWith('loop_') ||
        trimmed.startsWith('data_') ||
        trimmed.startsWith('_')
      ) {
        inAtomSiteData = false;
        if (trimmed === 'loop_') {
          inLoop = true;
          cols = [];
        }
        continue;
      }
      const toks = tokenizeCifLineWithSpans(lines[i]);
      if (toks.length <= maxCoordCol) continue;
      const x = parseFloat(toks[iX].value);
      const y = parseFloat(toks[iY].value);
      const z = parseFloat(toks[iZ].value);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      const nx = R[0] * x + R[1] * y + R[2] * z + t[0];
      const ny = R[3] * x + R[4] * y + R[5] * z + t[1];
      const nz = R[6] * x + R[7] * y + R[8] * z + t[2];

      const replacements = [
        { span: toks[iX], text: nx.toFixed(3) },
        { span: toks[iY], text: ny.toFixed(3) },
        { span: toks[iZ], text: nz.toFixed(3) },
      ].sort((a, b) => b.span.start - a.span.start);

      let line = lines[i];
      for (const rep of replacements) {
        line = line.slice(0, rep.span.start) + rep.text + line.slice(rep.span.end);
      }
      out[i] = line;
    }
  }
  return out.join('\n');
}

function applyTransformToStructureText(text: string, R: Float64Array, t: Float64Array): string {
  return isMmcifText(text) ? applyTransformToCif(text, R, t) : applyTransformToPdb(text, R, t);
}

function centroidOfStructureText(text: string): [number, number, number] {
  let sx = 0;
  let sy = 0;
  let sz = 0;
  let count = 0;
  if (isMmcifText(text)) {
    const lines = text.split('\n');
    let inLoop = false;
    let cols: string[] = [];
    let inData = false;
    let iX = -1;
    let iY = -1;
    let iZ = -1;
    let maxCol = -1;
    for (const raw of lines) {
      const trimmed = raw.trim();
      if (trimmed === 'loop_') {
        inLoop = true;
        cols = [];
        inData = false;
        continue;
      }
      if (inLoop && trimmed.startsWith('_')) {
        cols.push(trimmed.split(/\s+/)[0]);
        continue;
      }
      if (inLoop && cols.length > 0 && !inData) {
        if (cols[0].startsWith('_atom_site.')) {
          iX = cols.indexOf('_atom_site.Cartn_x');
          iY = cols.indexOf('_atom_site.Cartn_y');
          iZ = cols.indexOf('_atom_site.Cartn_z');
          maxCol = Math.max(iX, iY, iZ);
          inData = iX >= 0 && iY >= 0 && iZ >= 0;
        }
        inLoop = false;
      }
      if (inData) {
        if (
          trimmed === '' ||
          trimmed.startsWith('#') ||
          trimmed.startsWith('loop_') ||
          trimmed.startsWith('data_') ||
          trimmed.startsWith('_')
        ) {
          inData = false;
          continue;
        }
        const toks = tokenizeCifLineWithSpans(raw);
        if (toks.length <= maxCol) continue;
        const x = parseFloat(toks[iX].value);
        const y = parseFloat(toks[iY].value);
        const z = parseFloat(toks[iZ].value);
        if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
          sx += x;
          sy += y;
          sz += z;
          count++;
        }
      }
    }
  } else {
    for (const line of text.split('\n')) {
      if ((line.startsWith('ATOM  ') || line.startsWith('HETATM')) && line.length >= 54) {
        const x = parseFloat(line.slice(30, 38));
        const y = parseFloat(line.slice(38, 46));
        const z = parseFloat(line.slice(46, 54));
        if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
          sx += x;
          sy += y;
          sz += z;
          count++;
        }
      }
    }
  }
  return count > 0 ? [sx / count, sy / count, sz / count] : [0, 0, 0];
}

function findStructureArtifactById(
  outputsByNode: Record<string, Record<string, CanonicalArtifact>>,
  structureId: string | null | undefined,
): StructureArtifact | null {
  if (!structureId) return null;
  for (const outs of Object.values(outputsByNode)) {
    for (const art of Object.values(outs)) {
      if (art.kind === 'StructureArtifact' && art.id === structureId) {
        return art;
      }
    }
  }
  return null;
}

function findUpstreamStructureArtifact(
  graph: WorkflowGraph,
  nodeId: string,
  outputsByNode: Record<string, Record<string, CanonicalArtifact>>,
): StructureArtifact | null {
  const visited = new Set<string>([nodeId]);
  const queue = [nodeId];
  while (queue.length > 0) {
    const cur = queue.shift()!;
    const incoming = graph.edges
      .filter((e) => e.toNode === cur)
      .sort((a, b) => (a.toPort === 'structure' ? -1 : b.toPort === 'structure' ? 1 : 0));
    for (const e of incoming) {
      if (visited.has(e.fromNode)) continue;
      visited.add(e.fromNode);
      const outs = outputsByNode[e.fromNode];
      if (outs) {
        const st = Object.values(outs).find(
          (a): a is StructureArtifact => a.kind === 'StructureArtifact',
        );
        if (st) return st;
      }
      queue.push(e.fromNode);
    }
  }
  return null;
}

function getAncestorNodeIds(graph: WorkflowGraph, nodeId: string): Set<string> {
  const visited = new Set<string>([nodeId]);
  const queue = [nodeId];
  while (queue.length > 0) {
    const cur = queue.shift()!;
    for (const e of graph.edges) {
      if (e.toNode === cur && !visited.has(e.fromNode)) {
        visited.add(e.fromNode);
        queue.push(e.fromNode);
      }
    }
  }
  return visited;
}

function computeIpaeFromMatrix(pae: Float32Array, chainLengths: readonly number[]): number | null {
  if (chainLengths.length < 2) return null;
  const L = chainLengths.reduce((a, b) => a + b, 0);
  if (L <= 0 || pae.length < L * L) return null;
  const paeDim = Math.round(Math.sqrt(pae.length));
  if (paeDim < L || paeDim * paeDim !== pae.length) return null;
  const chainOf = new Int32Array(L);
  let off = 0;
  for (let c = 0; c < chainLengths.length; c++) {
    for (let k = 0; k < chainLengths[c]; k++) chainOf[off++] = c;
  }
  let sum = 0;
  let count = 0;
  for (let i = 0; i < L; i++) {
    const ci = chainOf[i];
    for (let j = 0; j < L; j++) {
      if (ci === chainOf[j]) continue;
      const v = pae[i * paeDim + j];
      if (Number.isFinite(v)) {
        sum += v;
        count++;
      }
    }
  }
  return count > 0 ? sum / count : null;
}

function computeIpsaeFromFoldMatrix(
  pae: Float32Array,
  chainLengths: readonly number[],
  chainIds?: readonly string[],
): { ipsae: number; ipsaeMin: number } | null {
  const L =
    chainIds && chainIds.length > 0
      ? chainIds.length
      : chainLengths.reduce((a, b) => a + b, 0);
  if (L <= 0) return null;
  let perResChains: string[];
  if (chainIds && chainIds.length === L) {
    perResChains = [...chainIds];
  } else if (chainLengths.length > 1 && chainLengths.reduce((a, b) => a + b, 0) === L) {
    const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
    perResChains = [];
    for (let c = 0; c < chainLengths.length; c++) {
      const cid = alphabet[c % alphabet.length];
      for (let k = 0; k < chainLengths[c]; k++) perResChains.push(cid);
    }
  } else {
    return null;
  }
  if (new Set(perResChains).size < 2) return null;
  const sliced = sliceProteinPae(pae, L);
  if (!sliced) return null;
  const res = computeIpsae(sliced, perResChains, 10);
  return res ? { ipsae: res.ipsae, ipsaeMin: res.ipsaeMin } : null;
}

function getStructureItems(struct: StructureArtifact): StructureArtifact[] {
  const items = struct.collection?.items;
  return Array.isArray(items) && items.length > 0 ? items : [struct];
}

function structureItemKey(item: StructureArtifact, idx: number): string {
  return item.designKey ?? item.representativeSelection?.selectedKey ?? item.id ?? `design-${idx + 1}`;
}

function resolveDefaultStructureIndex(
  struct: StructureArtifact,
  items: readonly StructureArtifact[],
): number {
  const raw =
    struct.representativeSelection?.selectedIndex ??
    struct.collection?.representativeSelection?.selectedIndex ??
    0;
  if (items.length <= 0 || !Number.isFinite(raw)) return 0;
  return Math.max(0, Math.min(items.length - 1, Math.trunc(raw)));
}

function hasRenderableTrajectory(traj: TrajectoryFramesArtifact | undefined): boolean {
  if (!traj) return false;
  if (traj.cifText || traj.pdbText) return true;
  return Boolean(traj.frames?.some((fr) => Boolean(fr.cifText || fr.pdbText)));
}

function isGloballyUniqueStructureKey(key: string): boolean {
  return /^design:[a-f0-9]{6,}:d\d+$/i.test(key);
}

function extractBranchCandidateItems(
  graph: WorkflowGraph,
  nodeId: string,
  outputsByNode: Record<string, Record<string, CanonicalArtifact>>,
): KeyedCollectionBranch<BranchCandidateRef, CollectionKind> {
  const node = graph.nodes.find((n) => n.id === nodeId);
  const label =
    node?.label || (node ? ADAPTER_REGISTRY[node.adapterId]?.shortName : undefined) || nodeId;
  const outs = outputsByNode[nodeId];
  if (!outs) return { branchId: nodeId, label, items: [] };
  const values = Object.values(outs);

  const metrics = values.find((a): a is DesignabilityMetrics => a.kind === 'DesignabilityMetrics');
  if (metrics && metrics.rows.length > 0) {
    return {
      branchId: nodeId,
      label,
      collectionKind: metrics.collectionKind ?? 'independent-candidates',
      items: metrics.rows.map((row, idx) => {
        const key = row.candidateKey ?? row.sequenceId;
        const hasConf = row.confidenceAvailable !== false && Number.isFinite(row.meanPlddt);
        return {
          key,
          sequence: row.sequence,
          rank: idx + 1,
          score: Number.isFinite(row.scRmsd) ? row.scRmsd : null,
          confidence: hasConf ? row.meanPlddt : null,
          confidenceAvailable: hasConf,
          ipsae: typeof row.ipsae === 'number' && Number.isFinite(row.ipsae) ? row.ipsae : null,
          value: {
            nodeId,
            kind: 'metrics' as const,
            index: idx,
            key,
            sequenceId: row.sequenceId,
            sequence: row.sequence,
            parentStructureId: row.sourceStructureId ?? row.structureId,
            ...(row.designIndex !== undefined ? { designIndex: row.designIndex } : {}),
          },
        };
      }),
    };
  }

  const folds = values.find((a): a is FoldedStructure => a.kind === 'FoldedStructure');
  if (folds && folds.folds.length > 0) {
    // Sibling per-fold StructureArtifact items (same order) carry each fold's own artifact id.
    const foldStruct = values.find((a): a is StructureArtifact => a.kind === 'StructureArtifact');
    const foldStructItems = foldStruct ? getStructureItems(foldStruct) : [];
    const foldSelfIds =
      foldStructItems.length === folds.folds.length ? foldStructItems.map((it) => it.id) : null;
    return {
      branchId: nodeId,
      label,
      collectionKind: folds.collectionKind ?? 'independent-candidates',
      items: folds.folds.map((f, idx) => {
        const key =
          f.key ??
          (f.sampleIndex !== undefined && f.sampleIndex !== null
            ? `${f.sequenceId}#sample-${f.sampleIndex}`
            : f.sequenceId);
        const conf = resolveFoldConfidence(f);
        const foldIpsae =
          typeof f.ipsae === 'number' && Number.isFinite(f.ipsae)
            ? f.ipsae
            : f.pae && ((f.chainLengths && f.chainLengths.length > 1) || (f.chainIds && new Set(f.chainIds).size > 1))
              ? (computeIpsaeFromFoldMatrix(f.pae, f.chainLengths ?? [], f.chainIds)?.ipsae ?? null)
              : null;
        return {
          key,
          sequence: f.sequence,
          rank: idx + 1,
          score: conf,
          confidence: conf,
          confidenceAvailable: conf !== null,
          ipsae: foldIpsae,
          value: {
            nodeId,
            kind: 'fold' as const,
            index: idx,
            key,
            sequenceId: f.sequenceId,
            sequence: f.sequence,
            ...(foldSelfIds?.[idx] ? { selfStructureId: foldSelfIds[idx] } : {}),
            parentStructureId:
              f.sourceStructureId ?? folds.sourceStructureId ?? folds.parentStructureId,
            ...(f.designIndex !== undefined ? { designIndex: f.designIndex } : {}),
          },
        };
      }),
    };
  }

  const traj = values.find((a): a is TrajectoryFramesArtifact => a.kind === 'TrajectoryFrames');
  if (traj && hasRenderableTrajectory(traj)) {
    const frames = traj.frames ?? [];
    if (frames.length > 0) {
      return {
        branchId: nodeId,
        label,
        collectionKind: 'ordered-frames',
        items: frames.map((fr, idx) => ({
          key: fr.key,
          rank: fr.frameIndex + 1,
          score: null,
          confidence: typeof fr.confidence === 'number' && Number.isFinite(fr.confidence) ? fr.confidence : null,
          confidenceAvailable: typeof fr.confidence === 'number' && Number.isFinite(fr.confidence),
          value: {
            nodeId,
            kind: 'trajectory' as const,
            index: idx,
            key: fr.key,
            sequenceId: fr.key,
            sequence: '',
          },
        })),
      };
    }
    return {
      branchId: nodeId,
      label,
      collectionKind: 'ordered-frames',
      items: [
        {
          key: traj.id,
          rank: 1,
          score: null,
          confidence: null,
          confidenceAvailable: false,
          value: {
            nodeId,
            kind: 'trajectory',
            index: 0,
            key: traj.id,
            sequenceId: traj.label ?? traj.id,
            sequence: '',
          },
        },
      ],
    };
  }

  const seqSet = values.find((a): a is SequenceSet => a.kind === 'SequenceSet');
  const struct = values.find((a): a is StructureArtifact => a.kind === 'StructureArtifact');
  const structItems = struct ? getStructureItems(struct) : [];
  if (struct && structItems.length > 1) {
    const cands = seqSet?.candidates ?? [];
    return {
      branchId: nodeId,
      label,
      collectionKind: struct.collection?.collectionKind ?? 'independent-candidates',
      items: structItems.map((item, idx) => {
        const key = structureItemKey(item, idx);
        // Match sibling SequenceSet score strictly by lineage/designKey (never by raw index)
        const matchedCand = cands.find(
          (c) =>
            (item.designKey && (c.designKey === item.designKey || c.key === item.designKey)) ||
            (item.parentStructureId && c.sourceStructureId === item.parentStructureId) ||
            c.sourceStructureId === item.id,
        );
        const topDockCnn = item.dockingMetrics?.rows?.[0]?.cnnScore;
        const dockScore =
          typeof topDockCnn === 'number' && Number.isFinite(topDockCnn) ? topDockCnn : null;
        const candScore =
          matchedCand && typeof matchedCand.score === 'number' && Number.isFinite(matchedCand.score)
            ? matchedCand.score
            : null;
        return {
          key,
          sequence: item.sequence,
          rank: idx + 1,
          score: dockScore ?? candScore,
          confidence: item.representativeSelection?.scoreValue ?? null,
          confidenceAvailable:
            typeof item.representativeSelection?.scoreValue === 'number' &&
            Number.isFinite(item.representativeSelection.scoreValue),
          value: {
            nodeId,
            kind: 'structure' as const,
            index: idx,
            key,
            sequenceId: item.label,
            sequence: item.sequence,
            displayLabel: `Design ${idx + 1}`,
            selfStructureId: item.id,
            ...(item.parentStructureId ? { parentStructureId: item.parentStructureId } : {}),
            designIndex: item.designIndex ?? idx,
          },
        };
      }),
    };
  }

  if (seqSet && seqSet.candidates.length > 0) {
    return {
      branchId: nodeId,
      label,
      collectionKind: seqSet.collectionKind ?? 'independent-candidates',
      items: seqSet.candidates.map((c, idx) => {
        const key =
          c.key ??
          (c.sampleIndex !== undefined && c.sampleIndex !== null
            ? `${c.id}#sample-${c.sampleIndex}`
            : c.id);
        return {
          key,
          sequence: c.sequence,
          rank: idx + 1,
          score: c.score,
          confidence: null,
          confidenceAvailable: false,
          value: {
            nodeId,
            kind: 'sequence' as const,
            index: idx,
            key,
            sequenceId: c.id,
            sequence: c.sequence,
            parentStructureId:
              c.sourceStructureId ?? seqSet.sourceStructureId ?? seqSet.parentStructureId,
            ...(c.designIndex !== undefined ? { designIndex: c.designIndex } : {}),
          },
        };
      }),
    };
  }

  if (struct) {
    const key = structureItemKey(struct, 0);
    return {
      branchId: nodeId,
      label,
      items: [
        {
          key,
          sequence: struct.sequence,
          rank: 1,
          score: null,
          confidence: struct.representativeSelection?.scoreValue ?? null,
          confidenceAvailable:
            typeof struct.representativeSelection?.scoreValue === 'number' &&
            Number.isFinite(struct.representativeSelection.scoreValue),
          value: {
            nodeId,
            kind: 'structure',
            index: 0,
            key,
            sequenceId: struct.label,
            sequence: struct.sequence,
            selfStructureId: struct.id,
            ...(struct.parentStructureId ? { parentStructureId: struct.parentStructureId } : {}),
            ...(struct.designIndex !== undefined ? { designIndex: struct.designIndex } : {}),
          },
        },
      ],
    };
  }

  return { branchId: nodeId, label, items: [] };
}

/**
 * A branch can be lineage-linked only when the kind listed by `extractBranchCandidateItems`
 * is the kind `extractBranch` renders. They differ for trajectories and for a node with one
 * renderable structure plus a SequenceSet (items are sequences, the structure is drawn).
 */
function isLineageEligibleBranch(
  branch: KeyedCollectionBranch<BranchCandidateRef, CollectionKind>,
  outs: Record<string, CanonicalArtifact> | undefined,
): boolean {
  const kind = branch.items[0]?.value.kind;
  if (!kind || kind === 'trajectory') return false;
  if (kind === 'sequence') {
    return !Object.values(outs ?? {}).some((a) => a.kind === 'StructureArtifact');
  }
  return true;
}

/** Index `extractBranch` picks for a branch when the user has not chosen a candidate. */
function defaultBranchCandidateIndex(
  branch: KeyedCollectionBranch<BranchCandidateRef, CollectionKind>,
  outs: Record<string, CanonicalArtifact> | undefined,
): number {
  const kind = branch.items[0]?.value.kind;
  const values = Object.values(outs ?? {});
  if (kind === 'fold') {
    const folds = values.find((a): a is FoldedStructure => a.kind === 'FoldedStructure');
    if (!folds) return 0;
    return (
      selectFoldRepresentative(folds.folds, { collectionKind: folds.collectionKind })?.selection
        .selectedIndex ?? 0
    );
  }
  if (kind === 'structure') {
    const struct = values.find((a): a is StructureArtifact => a.kind === 'StructureArtifact');
    return struct ? resolveDefaultStructureIndex(struct, getStructureItems(struct)) : 0;
  }
  return 0;
}

/**
 * Join multiple workflow branch outputs (metrics, folds, sequence sets, trajectory frames, or structures)
 * into candidate-keyed comparison rows with explicit missing-member markers.
 */
export function joinBranchArtifacts(
  graph: WorkflowGraph,
  branchNodeIds: readonly string[],
  outputsByNode: Record<string, Record<string, CanonicalArtifact>>,
  opts: { matchBySequenceFallback?: boolean } = {},
): KeyedCollectionJoinResult<BranchCandidateRef> {
  const branches = branchNodeIds.map((id) => extractBranchCandidateItems(graph, id, outputsByNode));
  return joinKeyedCollections(branches, opts);
}

/**
 * Export a keyed multi-branch join result as a clean CSV table with explicit
 * `MISSING` markers for absent branch members and `N/A` for confidence-less samples.
 */
export function exportJoinedCollectionCsv<T = unknown>(
  joined: KeyedCollectionJoinResult<T>,
): string {
  const esc = (v: string): string => {
    // Neutralize spreadsheet formula injection on non-numeric text cells while preserving negative numbers.
    const isNumeric = /^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(v);
    const safe = !isNumeric && /^[=+\-@\t\r]/.test(v) ? `'${v}` : v;
    return /[",\n\r]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
  };
  const includeIpsae = joined.rows.some((r) =>
    joined.branchIds.some((bid) => {
      const val = r.byBranch[bid]?.ipsae;
      return typeof val === 'number' && Number.isFinite(val);
    }),
  );
  const headers = [
    'candidate_key',
    'present_count',
    'missing_branches',
    ...joined.branchIds.flatMap((id) => [
      `${id}_status`,
      `${id}_rank`,
      `${id}_score`,
      `${id}_confidence`,
      ...(includeIpsae ? [`${id}_ipsae`] : []),
    ]),
  ];
  const lines = [headers.map(esc).join(',')];
  for (const row of joined.rows) {
    const cols: string[] = [
      row.key,
      String(row.presentCount),
      row.missingBranchIds.join(';'),
    ];
    for (const bid of joined.branchIds) {
      const entry = row.byBranch[bid];
      if (!entry || !entry.present) {
        cols.push('MISSING', '', '', '');
        if (includeIpsae) cols.push('');
      } else {
        cols.push(
          'PRESENT',
          entry.rank !== null ? String(entry.rank) : '',
          entry.score !== null ? String(entry.score) : '',
          entry.confidenceAvailable && entry.confidence !== null ? String(entry.confidence) : 'N/A',
        );
        if (includeIpsae) {
          cols.push(
            typeof entry.ipsae === 'number' && Number.isFinite(entry.ipsae)
              ? String(entry.ipsae)
              : 'N/A',
          );
        }
      }
    }
    lines.push(cols.map(esc).join(','));
  }
  return lines.join('\n');
}

function branchesShareAncestry(
  aId: string,
  bId: string,
  ancestorsByNode: ReadonlyMap<string, Set<string>>,
): boolean {
  const ancA = ancestorsByNode.get(aId);
  const ancB = ancestorsByNode.get(bId);
  if (!ancA || !ancB) return false;
  if (ancA.has(bId) || ancB.has(aId)) return true;
  for (const id of ancA) {
    if (ancB.has(id)) return true;
  }
  return false;
}

function branchesShareCandidateIdentity(
  branchItems: readonly KeyedCollectionBranch<BranchCandidateRef>[],
  ancestorsByNode?: ReadonlyMap<string, Set<string>>,
): { hasSharedKey: boolean; hasSharedSequence: boolean } {
  const keyBranches = new Map<string, Array<{ branchId: string; isStruct: boolean }>>();
  const keyDistinctSeqs = new Map<string, Set<string>>();
  const seqBranchCount = new Map<string, number>();
  for (const br of branchItems) {
    const localKeys = new Map<string, boolean>();
    const localSeqs = new Set<string>();
    for (const item of br.items) {
      const seq = item.sequence?.trim().toUpperCase();
      if (item.key) {
        if (!localKeys.has(item.key)) localKeys.set(item.key, item.value.kind === 'structure');
        if (seq && seq.length >= 3) {
          let s = keyDistinctSeqs.get(item.key);
          if (!s) {
            s = new Set<string>();
            keyDistinctSeqs.set(item.key, s);
          }
          s.add(seq);
        }
      }
      if (seq && seq.length >= 3) localSeqs.add(seq);
    }
    for (const [k, isStruct] of localKeys.entries()) {
      let arr = keyBranches.get(k);
      if (!arr) {
        arr = [];
        keyBranches.set(k, arr);
      }
      arr.push({ branchId: br.branchId, isStruct });
    }
    for (const s of localSeqs) seqBranchCount.set(s, (seqBranchCount.get(s) ?? 0) + 1);
  }
  let hasSharedKey = false;
  for (const [k, holders] of keyBranches.entries()) {
    if (holders.length < 2) continue;
    // Do not treat generic auto-label collisions (e.g. "seq-1" from two unrelated MPNN runs
    // with completely different amino acid sequences) as the same candidate identity.
    const seqs = keyDistinctSeqs.get(k);
    if (seqs && seqs.size > 1) continue;
    // Non-hashed generic structure keys (e.g. "d1..dN" / "design-1..N" from two unrelated
    // generators with identical placeholder poly-ALA sequences) only count as shared identity
    // when the branches share graph ancestry.
    const allStruct = holders.every((h) => h.isStruct);
    if (allStruct && !isGloballyUniqueStructureKey(k) && ancestorsByNode) {
      let linked = false;
      for (let i = 0; i < holders.length && !linked; i++) {
        for (let j = i + 1; j < holders.length; j++) {
          if (branchesShareAncestry(holders[i].branchId, holders[j].branchId, ancestorsByNode)) {
            linked = true;
            break;
          }
        }
      }
      if (!linked) continue;
    }
    hasSharedKey = true;
    break;
  }
  let hasSharedSequence = false;
  for (const count of seqBranchCount.values()) {
    if (count >= 2) {
      hasSharedSequence = true;
      break;
    }
  }
  return { hasSharedKey, hasSharedSequence };
}

function countRenderedPolymerAtoms(text: string): number {
  let count = 0;
  const re = /^ATOM[ \t]/gm;
  while (re.exec(text) !== null) count++;
  return count;
}

/** Identity-guard fields describing exactly what the viewer will draw for `text`. */
function renderedIdentityFields(
  parsed: ParsedStructure,
  text: string,
): Pick<
  CompareBranchSummary,
  'renderedChainIds' | 'ligandNames' | 'nucleicAcidChains' | 'renderedAtomCount'
> {
  return {
    renderedChainIds: parsed.chainIds,
    ligandNames: parsed.diagnostics.ligandNames ?? [],
    nucleicAcidChains: parsed.diagnostics.nucleicAcidChains ?? [],
    renderedAtomCount: countRenderedPolymerAtoms(text),
  };
}

function inferAtomGranularity(parsed: ParsedStructure): AtomGranularity | null {
  const presence = parsed.atomPresence ?? [];
  if (presence.length > 0 && presence.every((p) => p.hasCA && !p.hasN && !p.hasC)) {
    return 'ca-only';
  }
  return null;
}

function wrapMeanPerPositionTrack(mm: MutationMatrixArtifact): ResidueTrackArtifact {
  return {
    kind: 'ResidueTrack',
    id: `${mm.id}-mean-per-position`,
    label: `${mm.label ?? mm.sourceModelId} · mean per position`,
    sourceModelId: mm.sourceModelId,
    ...(mm.parentStructureId ? { parentStructureId: mm.parentStructureId } : {}),
    quantity: mm.metric,
    ...(mm.unit ? { unit: mm.unit } : {}),
    residues: mm.residues,
    residueIds: mm.residueIds,
    values: mm.meanPerPosition!,
  };
}

/**
 * Pick the per-residue 1D track matching what the 3D model is painted with. ESM-C paints the
 * mean non-WT LLR (`llr-fitness`), so its `MutationMatrix.meanPerPosition` wins over the
 * sibling `wt-log-prob` ResidueTrack; otherwise prefer an emitted ResidueTrack, then any
 * matrix mean. Tracks whose length doesn't match the selected candidate are dropped.
 */
function resolveBranchResidueTrack(
  values: readonly CanonicalArtifact[],
  expected?: { length: number; sequence?: string | null },
): ResidueTrackArtifact | null {
  const mm = values.find((a): a is MutationMatrixArtifact => a.kind === 'MutationMatrix');
  const track = values.find((a): a is ResidueTrackArtifact => a.kind === 'ResidueTrack');
  const hasMean = Boolean(mm?.meanPerPosition && mm.meanPerPosition.length > 0);
  let chosen: ResidueTrackArtifact | null = null;
  if (mm && hasMean && mm.metric === 'llr-fitness') {
    chosen = wrapMeanPerPositionTrack(mm);
  } else if (track && track.values && track.values.length > 0) {
    chosen = track;
  } else if (mm && hasMean) {
    chosen = wrapMeanPerPositionTrack(mm);
  }
  if (!chosen || chosen.values.length === 0) return null;
  if (!expected) return chosen;
  if (expected.length <= 0 || chosen.values.length !== expected.length) return null;
  const expSeq = (expected.sequence ?? '').trim().toUpperCase();
  const trackSeq = (chosen.residues ?? '').trim().toUpperCase();
  if (expSeq && trackSeq && trackSeq.length === expSeq.length && trackSeq !== expSeq) return null;
  return chosen;
}

function extractBranch(
  graph: WorkflowGraph,
  nodeId: string,
  slotIdx: number,
  outputsByNode: Record<string, Record<string, CanonicalArtifact>>,
  branchCandidateIdx: Record<string, number>,
  overrideSelection?: { index: number | null; candidateKey: string | null; missing?: boolean },
): CompareBranchSummary {
  const node = graph.nodes.find((n) => n.id === nodeId);
  const slot = COMPARE_PALETTE[slotIdx % COMPARE_PALETTE.length];
  const label =
    node?.label ||
    (node ? ADAPTER_REGISTRY[node.adapterId]?.shortName : undefined) ||
    nodeId;
  const adapterId = node?.adapterId ?? 'unknown';

  const empty: CompareBranchSummary = {
    nodeId,
    label,
    adapterId,
    badge: slot.badge,
    colorCss: slot.css,
    colorHex: slot.hex,
    hasOutputs: false,
    has3D: false,
    kind: 'none',
    structureId: null,
    designedPdb: null,
    pdbText: null,
    cifText: null,
    caCoords: null,
    resNums: null,
    chainIds: null,
    chainLengths: null,
    chainRoles: null,
    sequence: null,
    motifIndices: null,
    nativeMotifCoords: null,
    benchmarkId: null,
    hasNonProtein3D: false,
    bfactorSemantics: null,
    parentStructureId: null,
    residueTrack: null,
    propertyTable: null,
    atomGranularity: null,
    renderedChainIds: null,
    ligandNames: null,
    nucleicAcidChains: null,
    renderedAtomCount: null,
    length: null,
    sequenceId: null,
    candidateKey: overrideSelection?.candidateKey ?? null,
    branchCandidateLabel: null,
    missingSelectedCandidate: Boolean(overrideSelection?.missing),
    branchRank: null,
    candidateCount: 0,
    selectedIndex: 0,
    scRmsd: null,
    scTm: null,
    meanPlddt: null,
    ptm: null,
    ptmRna: null,
    iptm: null,
    ipae: null,
    ipsae: null,
    ipsaeMin: null,
    binderPlddt: null,
    targetPlddt: null,
    binderScRmsd: null,
    targetAlignedBinderRmsd: null,
    genMotifRmsd: null,
    refoldMotifRmsd: null,
    designable: null,
    foldElapsedMs: null,
    geometry: null,
    pae: null,
    mpnnScore: null,
    globalScore: null,
    seqRecoveryPct: null,
    seqAnalysis: null,
  };

  const outs = outputsByNode[nodeId];
  if (!outs) return empty;
  const values = Object.values(outs);
  if (values.length === 0) return empty;
  const propertyTableArt =
    values.find((a): a is PropertyTableArtifact => a.kind === 'PropertyTable') ?? null;

  const metrics = values.find((a): a is DesignabilityMetrics => a.kind === 'DesignabilityMetrics');
  if (metrics && metrics.rows.length > 0) {
    if (overrideSelection?.missing) {
      return {
        ...empty,
        hasOutputs: true,
        kind: 'metrics',
        candidateCount: metrics.rows.length,
        selectedIndex: -1,
        candidateKey: overrideSelection.candidateKey,
        missingSelectedCandidate: true,
        rankingPolicy: 'lowest-scRmsd',
        collectionKind: metrics.collectionKind ?? 'independent-candidates',
      };
    }
    const rawIdx =
      overrideSelection?.index !== undefined && overrideSelection.index !== null
        ? overrideSelection.index
        : (branchCandidateIdx[nodeId] ?? 0);
    const idx = Math.max(0, Math.min(metrics.rows.length - 1, rawIdx));
    const row = metrics.rows[idx] ?? metrics.best ?? metrics.rows[0];
    const parsed = parseStructureText(row.alignedFoldPdb);
    const upstreamStruct =
      findStructureArtifactById(outputsByNode, row.structureId) ??
      findUpstreamStructureArtifact(graph, nodeId, outputsByNode);
    const designedHasNonProt = Boolean(
      upstreamStruct?.diagnostics?.hasLigands || upstreamStruct?.diagnostics?.hasNucleicAcids,
    );
    const designedDisplay =
      designedHasNonProt && upstreamStruct?.cifText ? upstreamStruct.cifText : row.designedPdb;
    const confAvail = row.confidenceAvailable !== false && Number.isFinite(row.meanPlddt);
    return {
      ...empty,
      hasOutputs: true,
      has3D: parsed.nResidues > 0,
      kind: 'metrics',
      structureId: row.structureId,
      designedPdb: designedDisplay,
      pdbText: row.alignedFoldPdb,
      cifText: null,
      ...renderedIdentityFields(parsed, row.alignedFoldPdb),
      caCoords: parsed.caCoords,
      resNums: parsed.resNums,
      chainIds: parsed.chainIds,
      chainLengths: upstreamStruct?.chainLengths ?? parsed.diagnostics.chainLengths,
      chainRoles: upstreamStruct?.chainRoles ?? null,
      sequence: row.sequence || parsed.sequence,
      motifIndices: upstreamStruct?.motifIndices ?? null,
      nativeMotifCoords: upstreamStruct?.nativeMotifCoords ?? null,
      benchmarkId: upstreamStruct?.benchmarkId ?? null,
      length: parsed.nResidues,
      sequenceId: row.sequenceId,
      candidateKey: row.candidateKey ?? row.sequenceId,
      branchCandidateLabel: row.candidateKey ?? row.sequenceId,
      propertyTable: propertyTableArt,
      missingSelectedCandidate: false,
      rankingPolicy: 'lowest-scRmsd',
      branchRank: idx + 1,
      confidenceAvailable: confAvail,
      collectionKind: metrics.collectionKind ?? 'independent-candidates',
      candidateCount: metrics.rows.length,
      selectedIndex: idx,
      scRmsd: row.scRmsd,
      scTm: row.scTm,
      meanPlddt: confAvail ? row.meanPlddt : null,
      ptm: row.ptm,
      ptmRna: typeof row.ptmRna === 'number' && Number.isFinite(row.ptmRna) ? row.ptmRna : null,
      iptm: row.iptm ?? null,
      ipae: row.ipae ?? null,
      ipsae: typeof row.ipsae === 'number' && Number.isFinite(row.ipsae) ? row.ipsae : null,
      ipsaeMin: typeof row.ipsaeMin === 'number' && Number.isFinite(row.ipsaeMin) ? row.ipsaeMin : null,
      binderPlddt: row.binderPlddt ?? null,
      targetPlddt: row.targetPlddt ?? null,
      binderScRmsd: row.binderScRmsd ?? null,
      targetAlignedBinderRmsd: row.targetAlignedBinderRmsd ?? null,
      genMotifRmsd: row.genMotifRmsd ?? null,
      refoldMotifRmsd: row.refoldMotifRmsd ?? null,
      designable: row.designable,
      foldElapsedMs: row.foldElapsedMs,
      geometry: row.geometry,
      pae: row.pae ?? null,
    };
  }

  const folds = values.find((a): a is FoldedStructure => a.kind === 'FoldedStructure');
  if (folds && folds.folds.length > 0) {
    if (overrideSelection?.missing) {
      return {
        ...empty,
        hasOutputs: true,
        kind: 'fold',
        candidateCount: folds.folds.length,
        selectedIndex: -1,
        candidateKey: overrideSelection.candidateKey,
        missingSelectedCandidate: true,
        rankingPolicy: 'branch-order',
        collectionKind: folds.collectionKind ?? 'independent-candidates',
      };
    }
    const hasExplicitIdx =
      overrideSelection?.index !== undefined && overrideSelection.index !== null
        ? true
        : branchCandidateIdx[nodeId] !== undefined;
    let rawIdx: number;
    let rankingPolicy = 'branch-order';
    if (overrideSelection?.index !== undefined && overrideSelection.index !== null) {
      rawIdx = overrideSelection.index;
    } else if (branchCandidateIdx[nodeId] !== undefined) {
      rawIdx = branchCandidateIdx[nodeId];
    } else {
      // Branch-best default for FoldedStructure: pick the true representative winner
      // (highest confidence when available, deterministic fallback when confidence-less)
      const rep = selectFoldRepresentative(folds.folds, {
        collectionKind: folds.collectionKind,
      });
      rawIdx = rep?.selection.selectedIndex ?? 0;
      rankingPolicy = rep?.selection.criterion ?? 'branch-order';
    }
    const idx = Math.max(0, Math.min(folds.folds.length - 1, rawIdx));
    const f = folds.folds[idx] ?? folds.folds[0];
    const parsed = parseStructureText(f.pdbText);
    const geom =
      parsed.nResidues > 0
        ? computeGeometryStats(parsed.caCoords, parsed.chainIds, parsed.resNums)
        : null;
    const upstreamStruct =
      findStructureArtifactById(outputsByNode, folds.parentStructureId) ??
      findUpstreamStructureArtifact(graph, nodeId, outputsByNode);
    const chainLengths = f.chainLengths ?? parsed.diagnostics.chainLengths;
    const effectiveChainIds = f.chainIds ?? parsed.chainIds;
    const ipae = f.pae && chainLengths.length > 1 ? computeIpaeFromMatrix(f.pae, chainLengths) : null;
    const computedIpsae =
      typeof f.ipsae === 'number' && Number.isFinite(f.ipsae)
        ? {
            ipsae: f.ipsae,
            ipsaeMin: typeof f.ipsaeMin === 'number' && Number.isFinite(f.ipsaeMin) ? f.ipsaeMin : null,
          }
        : f.pae && chainLengths.length > 1
          ? computeIpsaeFromFoldMatrix(f.pae, chainLengths, effectiveChainIds)
          : null;
    const conf = resolveFoldConfidence(f);
    // Compute confidence rank (1 = highest confidence) when not explicitly overridden
    const branchRank =
      !hasExplicitIdx && rankingPolicy === 'highest-mean-plddt' ? 1 : idx + 1;
    return {
      ...empty,
      hasOutputs: true,
      has3D: parsed.nResidues > 0,
      kind: 'fold',
      structureId: null,
      designedPdb: null,
      pdbText: f.pdbText,
      cifText: null,
      ...renderedIdentityFields(parsed, f.pdbText),
      caCoords: parsed.caCoords,
      resNums: parsed.resNums,
      chainIds: effectiveChainIds,
      chainLengths,
      chainRoles: upstreamStruct?.chainRoles ?? null,
      sequence: f.sequence || parsed.sequence,
      motifIndices: upstreamStruct?.motifIndices ?? null,
      nativeMotifCoords: upstreamStruct?.nativeMotifCoords ?? null,
      benchmarkId: upstreamStruct?.benchmarkId ?? null,
      length: parsed.nResidues,
      sequenceId: f.sequenceId,
      candidateKey: f.key ?? f.sequenceId,
      branchCandidateLabel: f.key ?? f.sequenceId,
      propertyTable: propertyTableArt,
      missingSelectedCandidate: false,
      rankingPolicy,
      branchRank,
      confidenceAvailable: conf !== null,
      collectionKind: folds.collectionKind ?? 'independent-candidates',
      candidateCount: folds.folds.length,
      selectedIndex: idx,
      meanPlddt: conf,
      ptm: f.ptm,
      ptmRna: typeof f.ptmRna === 'number' && Number.isFinite(f.ptmRna) ? f.ptmRna : null,
      iptm: f.iptm ?? null,
      ipae,
      ipsae: computedIpsae?.ipsae ?? null,
      ipsaeMin: computedIpsae?.ipsaeMin ?? null,
      foldElapsedMs: f.elapsedMs,
      geometry: geom,
      pae: f.pae ?? null,
    };
  }

  const traj = values.find((a): a is TrajectoryFramesArtifact => a.kind === 'TrajectoryFrames');
  if (traj && hasRenderableTrajectory(traj)) {
    if (overrideSelection?.missing) {
      return {
        ...empty,
        hasOutputs: true,
        kind: 'structure',
        candidateCount: traj.frames?.length || traj.frameCount,
        selectedIndex: -1,
        candidateKey: overrideSelection.candidateKey,
        missingSelectedCandidate: true,
        rankingPolicy: 'ordered-frames',
        collectionKind: 'ordered-frames',
      };
    }
    const frames = traj.frames ?? [];
    const rawIdx =
      overrideSelection?.index !== undefined && overrideSelection.index !== null
        ? overrideSelection.index
        : (branchCandidateIdx[nodeId] ?? Math.max(0, frames.length - 1));
    const idx = frames.length > 0 ? Math.max(0, Math.min(frames.length - 1, rawIdx)) : 0;
    const frame = frames[idx];
    const text = frame?.cifText || frame?.pdbText || traj.cifText || traj.pdbText || '';
    if (text) {
      const parsed = parseStructureText(text);
      const geom =
        parsed.nResidues > 0
          ? computeGeometryStats(parsed.caCoords, parsed.chainIds, parsed.resNums)
          : null;
      return {
        ...empty,
        hasOutputs: true,
        has3D: parsed.nResidues > 0,
        kind: 'structure',
        structureId: traj.id,
        pdbText: parsed.nResidues > 0 ? parsed.pdbText : text,
        cifText: isMmcifText(text) ? text : null,
        ...renderedIdentityFields(parsed, text),
        caCoords: parsed.caCoords,
        resNums: parsed.resNums,
        chainIds: parsed.chainIds,
        chainLengths: parsed.diagnostics.chainLengths,
        sequence: parsed.sequence,
        length: parsed.nResidues,
        sequenceId: frame?.key ?? traj.label ?? traj.id,
        candidateKey: frame?.key ?? traj.id,
        branchCandidateLabel: frame?.key ?? traj.label ?? traj.id,
        propertyTable: propertyTableArt,
        missingSelectedCandidate: false,
        rankingPolicy: 'ordered-frames',
        branchRank: idx + 1,
        confidenceAvailable: typeof frame?.confidence === 'number' && Number.isFinite(frame.confidence),
        meanPlddt:
          typeof frame?.confidence === 'number' && Number.isFinite(frame.confidence)
            ? frame.confidence
            : null,
        collectionKind: 'ordered-frames',
        candidateCount: frames.length || traj.frameCount,
        selectedIndex: idx,
        geometry: geom,
      };
    }
  }

  const struct = values.find((a): a is StructureArtifact => a.kind === 'StructureArtifact');
  if (struct) {
    const structItems = getStructureItems(struct);
    const isMultiStruct = structItems.length > 1;
    const defaultIdx = resolveDefaultStructureIndex(struct, structItems);
    const rankingPolicy =
      struct.representativeSelection?.criterion ??
      struct.collection?.representativeSelection?.criterion ??
      (isMultiStruct ? 'design-index' : 'single-structure');
    const collectionKind = struct.collection?.collectionKind ?? undefined;

    if (overrideSelection?.missing) {
      return {
        ...empty,
        hasOutputs: true,
        kind: 'structure',
        candidateCount: structItems.length,
        selectedIndex: -1,
        candidateKey: overrideSelection.candidateKey,
        missingSelectedCandidate: true,
        rankingPolicy,
        ...(collectionKind ? { collectionKind } : {}),
      };
    }

    const rawIdx =
      overrideSelection?.index !== undefined && overrideSelection.index !== null
        ? overrideSelection.index
        : (branchCandidateIdx[nodeId] ?? defaultIdx);
    const idx = Math.max(0, Math.min(structItems.length - 1, rawIdx));
    const selectedStruct = structItems[idx] ?? struct;
    const displayStructText = selectedStruct.cifText || selectedStruct.pdbText || '';

    if (displayStructText) {
      let resNums: number[] | null = null;
      let parsedChainIds: string[] | null = selectedStruct.chainIds ?? null;
      let parsedChainLengths: number[] | null = selectedStruct.chainLengths ?? null;
      let identity: ReturnType<typeof renderedIdentityFields> | null = null;
      let inferredGranularity: AtomGranularity | null = null;
      try {
        // Parse the text the viewer actually renders (cifText wins) so identity checks see
        // re-normalized receptors (e.g. GNINA) rather than a stale copied pdbText.
        const parsed = parseStructureText(displayStructText);
        resNums = parsed.resNums;
        identity = renderedIdentityFields(parsed, displayStructText);
        inferredGranularity = inferAtomGranularity(parsed);
        if (!parsedChainIds || parsedChainIds.length !== selectedStruct.length) {
          // Projected 1-char IDs match `chainRoles` keys even when the rendered mmCIF uses auth IDs.
          parsedChainIds = parsed.projectedChainIds ?? parsed.chainIds;
        }
        if (!parsedChainLengths || parsedChainLengths.length === 0) {
          parsedChainLengths = parsed.diagnostics.chainLengths;
        }
      } catch {
        resNums = null;
      }
      const hasNonProtein3D = Boolean(
        selectedStruct.diagnostics?.hasLigands || selectedStruct.diagnostics?.hasNucleicAcids,
      );
      // For multi-design structure collections, node-level `outputs.track` only holds item 0;
      // derive the per-item track from `selectedStruct` so Design 1..N each plot their own values.
      const hasExplicitTrackArt = values.some(
        (a) => a.kind === 'ResidueTrack' || a.kind === 'MutationMatrix',
      );
      const residueTrack = isMultiStruct
        ? (deriveResidueTrackFromStructure(selectedStruct) ??
            (idx === 0
              ? resolveBranchResidueTrack(values, {
                  length: selectedStruct.length,
                  sequence: selectedStruct.sequence,
                })
              : null))
        : hasExplicitTrackArt
          ? resolveBranchResidueTrack(values, {
              length: selectedStruct.length,
              sequence: selectedStruct.sequence,
            })
          : deriveResidueTrackFromStructure(selectedStruct);

      return {
        ...empty,
        hasOutputs: true,
        has3D: selectedStruct.length > 0 || hasNonProtein3D,
        kind: 'structure',
        structureId: selectedStruct.id,
        designedPdb: null,
        pdbText: selectedStruct.pdbText || null,
        cifText: selectedStruct.cifText ?? null,
        caCoords: selectedStruct.caCoords,
        resNums,
        chainIds: parsedChainIds,
        chainLengths: parsedChainLengths,
        chainRoles: selectedStruct.chainRoles ?? null,
        sequence: selectedStruct.sequence || null,
        motifIndices: selectedStruct.motifIndices ?? null,
        nativeMotifCoords: selectedStruct.nativeMotifCoords ?? null,
        benchmarkId: selectedStruct.benchmarkId ?? struct.benchmarkId ?? null,
        hasNonProtein3D,
        ...(identity ?? {}),
        bfactorSemantics: selectedStruct.bfactorSemantics ?? null,
        parentStructureId: selectedStruct.parentStructureId ?? null,
        residueTrack,
        propertyTable: propertyTableArt,
        atomGranularity: selectedStruct.atomGranularity ?? inferredGranularity,
        length: selectedStruct.length,
        sequenceId: selectedStruct.label,
        candidateKey: overrideSelection?.candidateKey ?? structureItemKey(selectedStruct, idx),
        branchCandidateLabel: structureItemKey(selectedStruct, idx),
        missingSelectedCandidate: false,
        rankingPolicy,
        ...(collectionKind ? { collectionKind } : {}),
        branchRank: idx + 1,
        candidateCount: structItems.length,
        selectedIndex: idx,
        geometry: selectedStruct.geometry,
      };
    }
  }

  const seqSet = values.find((a): a is SequenceSet => a.kind === 'SequenceSet');
  if (seqSet && seqSet.candidates.length > 0) {
    if (overrideSelection?.missing) {
      return {
        ...empty,
        hasOutputs: true,
        kind: 'sequence',
        candidateCount: seqSet.candidates.length,
        selectedIndex: -1,
        candidateKey: overrideSelection.candidateKey,
        missingSelectedCandidate: true,
        rankingPolicy: 'sequence-score',
        collectionKind: seqSet.collectionKind ?? 'independent-candidates',
      };
    }
    const rawIdx =
      overrideSelection?.index !== undefined && overrideSelection.index !== null
        ? overrideSelection.index
        : (branchCandidateIdx[nodeId] ?? 0);
    const idx = Math.max(0, Math.min(seqSet.candidates.length - 1, rawIdx));
    const cand = seqSet.candidates[idx] ?? seqSet.candidates[0];
    const upstreamStruct =
      findStructureArtifactById(outputsByNode, cand.sourceStructureId ?? seqSet.parentStructureId) ??
      findUpstreamStructureArtifact(graph, nodeId, outputsByNode);
    const isSelfGen =
      adapterId.startsWith('rfd4-proteina') ||
      adapterId.startsWith('genie3') ||
      cand.sourceModelId.startsWith('rfd4-proteina') ||
      cand.sourceModelId.startsWith('genie3');
    const trimmedCandSeq = cand.sequence.trim();
    const trimmedRefSeq = upstreamStruct?.sequence?.trim() ?? '';
    const refSeq =
      !isSelfGen && trimmedRefSeq && trimmedRefSeq.length === trimmedCandSeq.length
        ? trimmedRefSeq
        : undefined;
    const seqAnalysis = analyzeSequence(trimmedCandSeq, refSeq);
    const candKey =
      cand.key ??
      (cand.sampleIndex !== undefined && cand.sampleIndex !== null
        ? `${cand.id}#sample-${cand.sampleIndex}`
        : cand.id);
    const mpnnScore =
      typeof cand.score === 'number' && Number.isFinite(cand.score) ? cand.score : null;
    const globalScore =
      typeof cand.globalScore === 'number' && Number.isFinite(cand.globalScore)
        ? cand.globalScore
        : null;
    return {
      ...empty,
      hasOutputs: true,
      has3D: false,
      kind: 'sequence',
      structureId: cand.sourceStructureId ?? seqSet.parentStructureId ?? null,
      chainLengths: cand.chainLengths ?? upstreamStruct?.chainLengths ?? null,
      chainRoles: upstreamStruct?.chainRoles ?? null,
      sequence: trimmedCandSeq,
      length: trimmedCandSeq.length,
      sequenceId: cand.id,
      candidateKey: candKey,
      branchCandidateLabel: candKey,
      propertyTable: propertyTableArt,
      missingSelectedCandidate: false,
      rankingPolicy: 'sequence-score',
      branchRank: idx + 1,
      confidenceAvailable: false,
      collectionKind: seqSet.collectionKind ?? 'independent-candidates',
      candidateCount: seqSet.candidates.length,
      selectedIndex: idx,
      mpnnScore,
      globalScore,
      seqRecoveryPct: seqAnalysis.recoveryPct,
      seqAnalysis,
      // 1D-only: a sequence branch never enables 3D Track mode (bfactorSemantics stays null).
      residueTrack: resolveBranchResidueTrack(values, {
        length: trimmedCandSeq.length,
        sequence: trimmedCandSeq,
      }),
    };
  }

  const standaloneTrack = resolveBranchResidueTrack(values);
  if (standaloneTrack && standaloneTrack.values.length > 0) {
    const trackLabel = standaloneTrack.label ?? standaloneTrack.quantity ?? standaloneTrack.id;
    return {
      ...empty,
      hasOutputs: true,
      has3D: false,
      kind: 'track',
      structureId: standaloneTrack.parentStructureId ?? null,
      sequence: standaloneTrack.residues || null,
      length: standaloneTrack.values.length,
      sequenceId: trackLabel,
      candidateKey: overrideSelection?.candidateKey ?? standaloneTrack.id,
      branchCandidateLabel: trackLabel,
      missingSelectedCandidate: false,
      rankingPolicy: 'residue-track',
      branchRank: 1,
      candidateCount: 1,
      selectedIndex: 0,
      residueTrack: standaloneTrack,
      propertyTable: propertyTableArt,
    };
  }

  if (propertyTableArt) {
    const tableLabel =
      propertyTableArt.label ??
      `${propertyTableArt.rows.length} row${propertyTableArt.rows.length === 1 ? '' : 's'}`;
    return {
      ...empty,
      hasOutputs: true,
      has3D: false,
      kind: 'table',
      sequenceId: tableLabel,
      candidateKey: overrideSelection?.candidateKey ?? propertyTableArt.id,
      branchCandidateLabel: tableLabel,
      missingSelectedCandidate: false,
      rankingPolicy: 'property-table',
      branchRank: 1,
      candidateCount: propertyTableArt.rows.length,
      selectedIndex: 0,
      propertyTable: propertyTableArt,
    };
  }

  return { ...empty, hasOutputs: true };
}

function getBranchChainSegments(b: CompareBranchSummary): ChainSegment[] {
  const L = b.length ?? 0;
  if (L <= 0) return [];
  const seq = b.sequence ?? '';
  const roles = b.chainRoles ?? undefined;

  if (b.chainIds && b.chainIds.length === L) {
    const segs: ChainSegment[] = [];
    let start = 0;
    for (let i = 1; i <= L; i++) {
      if (i === L || b.chainIds[i] !== b.chainIds[start]) {
        const cid = b.chainIds[start];
        segs.push({
          chainId: cid,
          start,
          length: i - start,
          role: roles?.[cid],
          seq: seq.slice(start, i),
        });
        start = i;
      }
    }
    if (segs.length > 0) return segs;
  }

  if (b.chainLengths && b.chainLengths.length > 0 && b.chainLengths.reduce((x, y) => x + y, 0) === L) {
    const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
    let start = 0;
    return b.chainLengths.map((len, idx) => {
      const cid = alphabet[idx % alphabet.length];
      const seg: ChainSegment = {
        chainId: cid,
        start,
        length: len,
        role: roles?.[cid],
        seq: seq.slice(start, start + len),
      };
      start += len;
      return seg;
    });
  }

  return [{ chainId: 'A', start: 0, length: L, role: roles?.A, seq: seq.slice(0, L) }];
}

function sequenceIdentity(a: string, b: string): number {
  if (!a || !b || a.length !== b.length) return 0;
  let matches = 0;
  let valid = 0;
  for (let i = 0; i < a.length; i++) {
    const ca = a[i];
    const cb = b[i];
    if (ca === 'X' || cb === 'X') continue;
    valid++;
    if (ca === cb) matches++;
  }
  return valid > 0 ? matches / valid : 0;
}

function isValidKabschResult(res: KabschResult): boolean {
  if (!Number.isFinite(res.rmsd) || !Number.isFinite(res.tmScore)) return false;
  for (let i = 0; i < 9; i++) {
    if (!Number.isFinite(res.rotation[i])) return false;
  }
  for (let i = 0; i < 3; i++) {
    if (!Number.isFinite(res.translation[i])) return false;
  }
  return true;
}

function scoreChainPairCore(anchorSeg: ChainSegment, mobileSeg: ChainSegment): number {
  let score = 0;
  if (anchorSeg.role && mobileSeg.role) {
    score += anchorSeg.role === mobileSeg.role ? 1000 : -1000;
  }
  if (anchorSeg.length === mobileSeg.length) {
    score += 50;
    const id = sequenceIdentity(anchorSeg.seq, mobileSeg.seq);
    score += id * 100;
  } else {
    score -= Math.abs(anchorSeg.length - mobileSeg.length);
  }
  return score;
}

function scoreChainPair(anchorSeg: ChainSegment, mobileSeg: ChainSegment, sameIndex: boolean): number {
  return scoreChainPairCore(anchorSeg, mobileSeg) + (sameIndex ? 1 : 0);
}

/**
 * Return all chain permutations achieving the maximum intrinsic (role + length + sequence) score
 * so symmetric homodimers / homomers can break ties by lowest 3D Kabsch RMSD rather than
 * arbitrarily locking chain indices.
 */
function topChainPermutations(
  anchorSegs: ChainSegment[],
  mobileSegs: ChainSegment[],
  maxTied = 24,
): number[][] {
  const C = anchorSegs.length;
  if (C <= 6) {
    let bestScore = -Infinity;
    let bestPerms: Array<{ perm: number[]; sameCount: number }> = [];
    const used = new Uint8Array(C);
    const cur = new Array<number>(C);
    const dfs = (aIdx: number, acc: number, sameCount: number) => {
      if (aIdx === C) {
        if (acc > bestScore + 1e-6) {
          bestScore = acc;
          bestPerms = [{ perm: cur.slice(), sameCount }];
        } else if (Math.abs(acc - bestScore) <= 1e-6 && bestPerms.length < maxTied) {
          bestPerms.push({ perm: cur.slice(), sameCount });
        }
        return;
      }
      for (let mIdx = 0; mIdx < C; mIdx++) {
        if (used[mIdx]) continue;
        used[mIdx] = 1;
        cur[aIdx] = mIdx;
        dfs(
          aIdx + 1,
          acc + scoreChainPairCore(anchorSegs[aIdx], mobileSegs[mIdx]),
          sameCount + (aIdx === mIdx ? 1 : 0),
        );
        used[mIdx] = 0;
      }
    };
    dfs(0, 0, 0);
    bestPerms.sort((a, b) => b.sameCount - a.sameCount);
    return bestPerms.map((p) => p.perm);
  }

  // Greedy fallback for very large complexes (>6 chains)
  const used = new Uint8Array(C);
  const perm = new Array<number>(C);
  for (let aIdx = 0; aIdx < C; aIdx++) {
    let bestM = 0;
    let bestS = -Infinity;
    for (let mIdx = 0; mIdx < C; mIdx++) {
      if (used[mIdx]) continue;
      const s = scoreChainPair(anchorSegs[aIdx], mobileSegs[mIdx], aIdx === mIdx);
      if (s > bestS) {
        bestS = s;
        bestM = mIdx;
      }
    }
    used[bestM] = 1;
    perm[aIdx] = bestM;
  }
  return [perm];
}

interface BranchAlignOutcome {
  result: KabschResult;
  alignedResidues: number;
  isSubstructure: boolean;
  alignmentLabel?: string;
}

/**
 * Detect matching equal-length `target` chain pairs across two multi-chain complexes when
 * their `target` chain order/offset differs (e.g., RFD4 `A=target, B=binder` vs BoltzGen-1 /
 * Genie 3 `A=binder, B=target` on a shared target like 5O45 PD-L1).
 */
function findReorderedTargetChainPairs(
  anchorSegs: readonly ChainSegment[],
  mobileSegs: readonly ChainSegment[],
): Array<{ aSeg: ChainSegment; mSeg: ChainSegment }> {
  if (anchorSegs.length < 2 || mobileSegs.length < 2) return [];

  const matchByRole = (
    aList: readonly ChainSegment[],
    mList: readonly ChainSegment[],
  ): Array<{ aSeg: ChainSegment; mSeg: ChainSegment }> => {
    const usedMobile = new Set<number>();
    const pairs: Array<{ aSeg: ChainSegment; mSeg: ChainSegment }> = [];
    for (const aSeg of aList) {
      if (aSeg.length < 3) continue;
      let bestIdx = -1;
      let bestScore = -Infinity;
      for (let j = 0; j < mList.length; j++) {
        if (usedMobile.has(j)) continue;
        const mSeg = mList[j];
        if (mSeg.length !== aSeg.length) continue;
        const seqId = sequenceIdentity(aSeg.seq, mSeg.seq);
        const score = seqId * 100 + (aSeg.chainId === mSeg.chainId ? 1 : 0);
        if (score > bestScore) {
          bestScore = score;
          bestIdx = j;
        }
      }
      if (bestIdx >= 0) {
        usedMobile.add(bestIdx);
        pairs.push({ aSeg, mSeg: mList[bestIdx] });
      }
    }
    return pairs;
  };

  // 1. Explicit `chainRoles` target matching
  const anchorTargets = anchorSegs.filter((s) => s.role === 'target');
  const mobileTargets = mobileSegs.filter((s) => s.role === 'target');
  if (anchorTargets.length > 0 && mobileTargets.length > 0) {
    const rolePairs = matchByRole(anchorTargets, mobileTargets);
    if (
      rolePairs.length > 0 &&
      rolePairs.some(({ aSeg, mSeg }) => aSeg.start !== mSeg.start || aSeg.chainId !== mSeg.chainId)
    ) {
      return rolePairs;
    }
    return [];
  }

  // 2. Fallback when chainRoles are absent: match a conserved shared target chain (>=10 aa, >=80% seq id)
  // that sits at a different offset/chain while the remaining chain(s) are distinct de novo binders (<50% seq id).
  const usedMobile = new Set<number>();
  const highIdPairs: Array<{ aSeg: ChainSegment; mSeg: ChainSegment; aIdx: number; mIdx: number }> = [];
  for (let i = 0; i < anchorSegs.length; i++) {
    const aSeg = anchorSegs[i];
    if (aSeg.length < 10) continue;
    let bestJ = -1;
    let bestId = 0;
    for (let j = 0; j < mobileSegs.length; j++) {
      if (usedMobile.has(j)) continue;
      const mSeg = mobileSegs[j];
      if (mSeg.length !== aSeg.length) continue;
      const id = sequenceIdentity(aSeg.seq, mSeg.seq);
      if (id >= 0.8 && id > bestId) {
        bestId = id;
        bestJ = j;
      }
    }
    if (bestJ >= 0) {
      usedMobile.add(bestJ);
      highIdPairs.push({ aSeg, mSeg: mobileSegs[bestJ], aIdx: i, mIdx: bestJ });
    }
  }

  if (
    highIdPairs.length > 0 &&
    highIdPairs.length < Math.min(anchorSegs.length, mobileSegs.length) &&
    highIdPairs.some(({ aSeg, mSeg }) => aSeg.start !== mSeg.start || aSeg.chainId !== mSeg.chainId)
  ) {
    const matchedAnchor = new Set(highIdPairs.map((p) => p.aIdx));
    const matchedMobile = new Set(highIdPairs.map((p) => p.mIdx));
    const remAnchor = anchorSegs.filter((_, idx) => !matchedAnchor.has(idx));
    const remMobile = mobileSegs.filter((_, idx) => !matchedMobile.has(idx));
    const hasDivergentPartner = remAnchor.some((ra) =>
      remMobile.every((rm) => ra.length !== rm.length || sequenceIdentity(ra.seq, rm.seq) < 0.5),
    );
    if (hasDivergentPartner) {
      return highIdPairs.map(({ aSeg, mSeg }) => ({ aSeg, mSeg }));
    }
  }

  return [];
}

/**
 * Align `mobile` onto `anchor`, matching multi-chain complexes by `chainRoles` / sequence
 * similarity / chain length (#9, #84) with target-chain Kabsch alignment when heterodimer
 * target chain ordering differs, and a Kabsch RMSD tie-breaker for symmetric equal-sequence
 * homodimers/homomers so opposite chain ordering superimposes cleanly.
 */
function alignBranchPair(
  mobile: CompareBranchSummary,
  anchor: CompareBranchSummary,
  hasSharedTemplate: boolean,
): BranchAlignOutcome {
  const mLen = mobile.length ?? 0;
  const aLen = anchor.length ?? 0;
  const mobileCoords = mobile.caCoords!;
  const anchorCoords = anchor.caCoords!;

  const mobileSegs = getBranchChainSegments(mobile);
  const anchorSegs = getBranchChainSegments(anchor);

  // Case 0 (#84): Both are multi-chain heterodimers/complexes with matching equal-length target
  // chain(s) at different offsets/orders (e.g. RFD4 [Target=A, Binder=B] vs BoltzGen-1/Genie 3
  // [Binder=A, Target=B]): align Kabsch strictly on the matching target chain residues so the
  // shared target superimposes cleanly and de novo binders are shown in their true relative poses.
  const reorderedTargetPairs = findReorderedTargetChainPairs(anchorSegs, mobileSegs);
  if (reorderedTargetPairs.length > 0) {
    const totalMatched = reorderedTargetPairs.reduce((sum, p) => sum + p.aSeg.length, 0);
    const subMob = new Float32Array(totalMatched * 3);
    const subTgt = new Float32Array(totalMatched * 3);
    let cursor = 0;
    for (const { aSeg, mSeg } of reorderedTargetPairs) {
      subMob.set(
        mobileCoords.subarray(mSeg.start * 3, (mSeg.start + mSeg.length) * 3),
        cursor * 3,
      );
      subTgt.set(
        anchorCoords.subarray(aSeg.start * 3, (aSeg.start + aSeg.length) * 3),
        cursor * 3,
      );
      cursor += aSeg.length;
    }
    return {
      result: kabschAlign(subMob, subTgt),
      alignedResidues: totalMatched,
      isSubstructure: totalMatched < Math.max(mLen, aLen),
      alignmentLabel: 'Target-chain Kabsch',
    };
  }

  // Case 1: Both are multi-chain with matching chain count and equal per-matched-chain lengths
  if (mobileSegs.length > 1 && mobileSegs.length === anchorSegs.length) {
    const candidatePerms = topChainPermutations(anchorSegs, mobileSegs);
    const matchingLenPerms =
      mLen === aLen
        ? candidatePerms.filter((perm) =>
            anchorSegs.every((aSeg, aIdx) => mobileSegs[perm[aIdx]].length === aSeg.length),
          )
        : [];

    if (matchingLenPerms.length > 0) {
      let bestResult: KabschResult | null = null;
      const reorderedMobile = new Float32Array(aLen * 3);
      for (const perm of matchingLenPerms) {
        for (let aIdx = 0; aIdx < anchorSegs.length; aIdx++) {
          const aSeg = anchorSegs[aIdx];
          const mSeg = mobileSegs[perm[aIdx]];
          reorderedMobile.set(
            mobileCoords.subarray(mSeg.start * 3, (mSeg.start + mSeg.length) * 3),
            aSeg.start * 3,
          );
        }
        const cand = kabschAlign(reorderedMobile, anchorCoords);
        if (!bestResult) {
          bestResult = cand;
        } else if (
          Number.isFinite(cand.rmsd) &&
          (!Number.isFinite(bestResult.rmsd) || cand.rmsd < bestResult.rmsd - 1e-6)
        ) {
          bestResult = cand;
        }
      }
      return {
        result: bestResult!,
        alignedResidues: aLen,
        isSubstructure: false,
      };
    }

    const perm = candidatePerms[0];

    // Different binder lengths on a shared multi-chain target: align on matched equal-length target chain(s)
    const matchedPairs: Array<{ aSeg: ChainSegment; mSeg: ChainSegment }> = [];
    for (let aIdx = 0; aIdx < anchorSegs.length; aIdx++) {
      const aSeg = anchorSegs[aIdx];
      const mSeg = mobileSegs[perm[aIdx]];
      if (aSeg.length !== mSeg.length || aSeg.length < 3) continue;
      const bothTarget = aSeg.role === 'target' && mSeg.role === 'target';
      const highSeqId = aSeg.length >= 10 && sequenceIdentity(aSeg.seq, mSeg.seq) >= 0.8;
      if (bothTarget || highSeqId) {
        matchedPairs.push({ aSeg, mSeg });
      }
    }
    if (matchedPairs.length > 0) {
      const totalMatched = matchedPairs.reduce((sum, p) => sum + p.aSeg.length, 0);
      const subMob = new Float32Array(totalMatched * 3);
      const subTgt = new Float32Array(totalMatched * 3);
      let cursor = 0;
      for (const { aSeg, mSeg } of matchedPairs) {
        subMob.set(
          mobileCoords.subarray(mSeg.start * 3, (mSeg.start + mSeg.length) * 3),
          cursor * 3,
        );
        subTgt.set(
          anchorCoords.subarray(aSeg.start * 3, (aSeg.start + aSeg.length) * 3),
          cursor * 3,
        );
        cursor += aSeg.length;
      }
      return {
        result: kabschAlign(subMob, subTgt),
        alignedResidues: totalMatched,
        isSubstructure: true,
        alignmentLabel: 'Target-chain Kabsch',
      };
    }
  }

  // Case 2: Equal-length single-chain (or non-bijective multichain) direct Kabsch
  if (mLen === aLen) {
    return {
      result: kabschAlign(mobileCoords, anchorCoords),
      alignedResidues: aLen,
      isSubstructure: false,
    };
  }

  // Case 3: Different lengths -> substructure / motif Kabsch
  if (mLen <= aLen) {
    const knownIndices =
      hasSharedTemplate && anchor.motifIndices && anchor.motifIndices.length === mLen
        ? anchor.motifIndices
        : null;
    const knownNativeCoords =
      knownIndices && anchor.nativeMotifCoords && anchor.nativeMotifCoords.length === mLen
        ? anchor.nativeMotifCoords
        : null;
    const sub = kabschAlignSubstructure(mobileCoords, anchorCoords, mobile.resNums, {
      shortChainIds: mobile.chainIds,
      longChainIds: anchor.chainIds,
      knownIndices,
      knownNativeCoords,
      shortSeq: mobile.sequence,
      longSeq: anchor.sequence,
    });
    return { result: sub, alignedResidues: sub.alignedResidues, isSubstructure: true };
  }

  // mobile is longer than anchor: invert transform from aligning anchor -> mobile
  const knownIndices =
    hasSharedTemplate && mobile.motifIndices && mobile.motifIndices.length === aLen
      ? mobile.motifIndices
      : null;
  const knownNativeCoords =
    knownIndices && mobile.nativeMotifCoords && mobile.nativeMotifCoords.length === aLen
      ? mobile.nativeMotifCoords
      : null;
  const rev = kabschAlignSubstructure(anchorCoords, mobileCoords, anchor.resNums, {
    shortChainIds: anchor.chainIds,
    longChainIds: mobile.chainIds,
    knownIndices,
    knownNativeCoords,
    shortSeq: anchor.sequence,
    longSeq: mobile.sequence,
  });
  const R = rev.rotation;
  const t = rev.translation;
  // R_inv = R^T, t_inv = -R^T * t
  const Rinv = new Float64Array([
    R[0], R[3], R[6],
    R[1], R[4], R[7],
    R[2], R[5], R[8],
  ]);
  const tinv = new Float64Array([
    -(Rinv[0] * t[0] + Rinv[1] * t[1] + Rinv[2] * t[2]),
    -(Rinv[3] * t[0] + Rinv[4] * t[1] + Rinv[5] * t[2]),
    -(Rinv[6] * t[0] + Rinv[7] * t[1] + Rinv[8] * t[2]),
  ]);
  const transform4x4 = new Float64Array([
    Rinv[0], Rinv[3], Rinv[6], 0,
    Rinv[1], Rinv[4], Rinv[7], 0,
    Rinv[2], Rinv[5], Rinv[8], 0,
    tinv[0], tinv[1], tinv[2], 1,
  ]);
  return {
    result: {
      rmsd: rev.rmsd,
      tmScore: rev.tmScore,
      rotation: Rinv,
      translation: tinv,
      transform4x4,
      aligned: mobileCoords,
    },
    alignedResidues: rev.alignedResidues,
    isSubstructure: true,
  };
}

function branchesShareUpstreamTemplate(
  a: CompareBranchSummary,
  b: CompareBranchSummary,
  ancestorsByNode: Map<string, Set<string>>,
): boolean {
  if (a.structureId && b.structureId && a.structureId === b.structureId) return true;
  if (a.benchmarkId && b.benchmarkId && a.benchmarkId === b.benchmarkId) return true;
  const ancA = ancestorsByNode.get(a.nodeId);
  const ancB = ancestorsByNode.get(b.nodeId);
  if (!ancA || !ancB) return false;
  if (ancA.has(b.nodeId) || ancB.has(a.nodeId)) return true;
  for (const id of ancA) {
    if (ancB.has(id)) return true;
  }
  return false;
}

const MULTI_DESIGN_PALETTE: ReadonlyArray<{ hex: number; css: string }> = [
  { hex: 0x3b82f6, css: '#3b82f6' }, // blue
  { hex: 0x10b981, css: '#10b981' }, // emerald
  { hex: 0xf59e0b, css: '#f59e0b' }, // amber
  { hex: 0xa855f7, css: '#a855f7' }, // purple
  { hex: 0xef4444, css: '#ef4444' }, // red
  { hex: 0x06b6d4, css: '#06b6d4' }, // cyan
  { hex: 0xec4899, css: '#ec4899' }, // pink
  { hex: 0x84cc16, css: '#84cc16' }, // lime
];

/**
 * Build multi-model `ViewerModelSpec[]` for rendering all generated backbones from a
 * `StructureArtifact.collection` simultaneously in a single Mol* canvas — either arranged
 * in a centered 2D X-Y gallery (`grid`) or centered/superposed together (`overlay`).
 */
export function buildMultiDesignViewerModels(
  items: readonly StructureArtifact[],
  mode: 'grid' | 'overlay' = 'grid',
  hiddenIds: ReadonlySet<string> = new Set(),
): ViewerModelSpec[] {
  if (items.length === 0) return [];
  const cols = mode === 'grid' ? Math.ceil(Math.sqrt(items.length)) : 1;
  const rows = mode === 'grid' ? Math.ceil(items.length / cols) : 1;
  let maxRg = 12;
  for (const item of items) {
    if (item.geometry?.rg && Number.isFinite(item.geometry.rg)) {
      maxRg = Math.max(maxRg, item.geometry.rg);
    }
  }
  const spacing = maxRg * 3.1 + 12;

  const anchor = items[0];
  const anchorText = anchor.cifText || anchor.pdbText;
  const anchorCenter =
    anchor.caCoords && anchor.length > 0
      ? centroidOf(anchor.caCoords)
      : centroidOfStructureText(anchorText);

  const out: ViewerModelSpec[] = [];
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    const rawText = item.cifText || item.pdbText;
    if (!rawText) continue;
    const pal = MULTI_DESIGN_PALETTE[i % MULTI_DESIGN_PALETTE.length];
    const [cx, cy, cz] =
      item.caCoords && item.length > 0
        ? centroidOf(item.caCoords)
        : centroidOfStructureText(rawText);

    let transformedText: string;
    if (mode === 'grid') {
      const col = i % cols;
      const row = Math.floor(i / cols);
      const tx = (col - (cols - 1) / 2) * spacing;
      const ty = ((rows - 1) / 2 - row) * spacing;
      const shift = new Float64Array([tx - cx, ty - cy, -cz]);
      transformedText = applyTransformToStructureText(rawText, IDENTITY_ROT, shift);
    } else if (
      i > 0 &&
      anchor.caCoords &&
      item.caCoords &&
      anchor.length === item.length &&
      item.length >= 3
    ) {
      // Kabsch-align equal-length backbones onto Design 1 centered at origin
      try {
        const centeredAnchor = new Float32Array(anchor.caCoords.length);
        for (let k = 0; k < anchor.length; k++) {
          centeredAnchor[k * 3 + 0] = anchor.caCoords[k * 3 + 0] - anchorCenter[0];
          centeredAnchor[k * 3 + 1] = anchor.caCoords[k * 3 + 1] - anchorCenter[1];
          centeredAnchor[k * 3 + 2] = anchor.caCoords[k * 3 + 2] - anchorCenter[2];
        }
        const fit = kabschAlign(item.caCoords, centeredAnchor);
        if (isValidKabschResult(fit)) {
          transformedText = applyTransformToStructureText(rawText, fit.rotation, fit.translation);
        } else {
          transformedText = applyTransformToStructureText(
            rawText,
            IDENTITY_ROT,
            new Float64Array([-cx, -cy, -cz]),
          );
        }
      } catch {
        transformedText = applyTransformToStructureText(
          rawText,
          IDENTITY_ROT,
          new Float64Array([-cx, -cy, -cz]),
        );
      }
    } else {
      const shift = new Float64Array([-cx, -cy, -cz]);
      transformedText = applyTransformToStructureText(rawText, IDENTITY_ROT, shift);
    }

    const id = `design-${item.designKey ?? item.id ?? i}`;
    const rgTxt = item.geometry?.rg ? `Rg ${item.geometry.rg.toFixed(1)} Å` : '';
    out.push({
      id,
      nodeId: null,
      badge: `D${i + 1}`,
      label: `Design ${i + 1}`,
      pdbText: transformedText,
      colorHex: pal.hex,
      colorCss: pal.css,
      alpha: mode === 'overlay' ? 0.85 : 1.0,
      colorByPlddt: false,
      visible: !hiddenIds.has(id),
      metricSummary: rgTxt ? `${item.length} aa · ${rgTxt}` : `${item.length} aa`,
    });
  }
  return out;
}

export function buildComparisonState(
  graph: WorkflowGraph,
  selectedNodeIds: readonly string[],
  outputsByNode: Record<string, Record<string, CanonicalArtifact>>,
  opts: {
    layout: 'overlay' | 'side-by-side';
    /** `null` / omitted = auto (`track` when any branch carries a per-residue track, else `by-model`). */
    colorMode?: CompareColorMode | null;
    alignKabsch?: boolean;
    branchCandidateIdx?: Record<string, number>;
    hiddenModelIds?: ReadonlySet<string>;
    pairingMode?: ComparisonPairingMode;
    selectedCandidateKey?: string | null;
    referenceNodeId?: string | null;
    /** Merge branches that render the exact same structure into one cartoon (Overlay only; default `true`). */
    mergeIdentical?: boolean;
    /** Active track per merge group ID (`merge-<nodeId>`) when several tracks share one backbone. */
    activeTrackNodeIds?: Readonly<Record<string, string>>;
    /** Keep every branch of a lineage family on the same design (default `true`). */
    followLineage?: boolean;
  },
): ComparisonState {
  const capped = selectedNodeIds.slice(0, COMPARE_PALETTE.length);
  const candIdx = opts.branchCandidateIdx ?? {};
  const hidden = opts.hiddenModelIds ?? new Set<string>();
  const wantKabsch = opts.alignKabsch !== false;

  const branchCollections = capped.map((id) => extractBranchCandidateItems(graph, id, outputsByNode));
  const branchById = new Map(branchCollections.map((b) => [b.branchId, b]));
  const ancestorsByNode = new Map<string, Set<string>>();
  for (const id of capped) {
    ancestorsByNode.set(id, getAncestorNodeIds(graph, id));
  }
  const hasSingleStructOnly = (nid: string): boolean => {
    const outs = outputsByNode[nid];
    if (!outs) return false;
    const vals = Object.values(outs);
    const hasStruct = vals.some(
      (a) => a.kind === 'StructureArtifact' && Boolean(a.cifText || a.pdbText),
    );
    const hasMulti = vals.some(
      (a) =>
        (a.kind === 'StructureArtifact' && (a.collection?.items?.length ?? 0) > 1) ||
        (a.kind === 'DesignabilityMetrics' && a.rows.length > 1) ||
        (a.kind === 'FoldedStructure' && a.folds.length > 1) ||
        (a.kind === 'TrajectoryFrames' &&
          hasRenderableTrajectory(a) &&
          (a.frames?.length ?? a.frameCount) > 1),
    );
    return hasStruct && !hasMulti;
  };
  const hasPeerMultiOrNonStruct = branchCollections.some(
    (b) => b.items.length > 1 || (b.items.length === 1 && b.items[0].value.kind !== 'structure'),
  );
  const pinnedRefSet = new Set<string>();
  for (const br of branchCollections) {
    if (opts.referenceNodeId && br.branchId === opts.referenceNodeId) {
      if (br.items.length === 1 || hasSingleStructOnly(br.branchId)) {
        pinnedRefSet.add(br.branchId);
      }
    } else if (
      !opts.referenceNodeId &&
      hasPeerMultiOrNonStruct &&
      ((br.items.length === 1 && br.items[0].value.kind === 'structure') ||
        hasSingleStructOnly(br.branchId))
    ) {
      pinnedRefSet.add(br.branchId);
    }
  }

  const compareCollections = branchCollections.filter((b) => !pinnedRefSet.has(b.branchId));
  const hasPopulatedCompare = compareCollections.some((b) => b.items.length > 0);
  const joinInputCollections =
    pinnedRefSet.size > 0 && hasPopulatedCompare ? compareCollections : branchCollections;

  const { hasSharedKey, hasSharedSequence } = branchesShareCandidateIdentity(
    joinInputCollections,
    ancestorsByNode,
  );
  const hasSharedIdentity = hasSharedKey || hasSharedSequence;

  // Allow sequence fallback whenever sequences overlap; joinKeyedCollections guards against
  // stealing items that already have exact-key peers across multiple branches.
  const joined = joinKeyedCollections(joinInputCollections, {
    matchBySequenceFallback: hasSharedSequence,
  });

  if (pinnedRefSet.size > 0 && hasPopulatedCompare) {
    for (const row of joined.rows) {
      for (const refId of pinnedRefSet) {
        const refCol = branchById.get(refId);
        const refItem = refCol?.items[0];
        if (refItem) {
          row.byBranch[refId] = {
            branchId: refId,
            present: true,
            rank: 1,
            score: null,
            confidence: null,
            confidenceAvailable: false,
            ipsae: null,
            item: refItem,
          };
          row.presentCount++;
        } else {
          row.missingBranchIds.push(refId);
          row.byBranch[refId] = {
            branchId: refId,
            present: false,
            missingReason: `Reference "${refCol?.label ?? refId}" has no structure`,
            rank: null,
            score: null,
            confidence: null,
            confidenceAvailable: false,
            ipsae: null,
            item: null,
          };
        }
      }
    }
    joined.branchIds = [...capped];
    let completeRowCount = 0;
    let partialRowCount = 0;
    for (const r of joined.rows) {
      if (r.missingBranchIds.length === 0) completeRowCount++;
      else partialRowCount++;
    }
    joined.completeRowCount = completeRowCount;
    joined.partialRowCount = partialRowCount;
  }

  // Default to 'by-candidate' when branches share a genuine candidate identity — EXCEPT when
  // comparing mixed artifact kinds (e.g. generator `structure` + refold `fold` branches like
  // RFD4 + AF2(RFD4) + Genie3 + AF2(Genie3) wired into one 3D Compare) without a full-overlap
  // candidate, in which case default to 'branch-best' so every branch renders in 3D!
  const populated = joinInputCollections.filter((b) => b.items.length > 0);
  const populatedKinds = new Set(populated.map((b) => b.items[0]?.value.kind));
  const hasMixedKinds = populatedKinds.size > 1;
  const hasFullOverlapRow =
    populated.length >= 2 &&
    joined.rows.some(
      (r) => populated.every((b) => r.byBranch[b.branchId]?.present),
    );

  const pairingMode: ComparisonPairingMode =
    opts.pairingMode ??
    (hasSharedIdentity && (!hasMixedKinds || hasFullOverlapRow) ? 'by-candidate' : 'branch-best');
  const pairingLabel =
    pairingMode === 'by-candidate'
      ? 'Same candidate (by identity)'
      : 'Branch best (independently ranked winners)';

  let selectedCandidateKey: string | null = null;
  if (pairingMode === 'by-candidate') {
    if (opts.selectedCandidateKey && joined.keys.includes(opts.selectedCandidateKey)) {
      selectedCandidateKey = opts.selectedCandidateKey;
    } else if (opts.selectedCandidateKey) {
      // Caller explicitly requested a key (even if missing in some or all branches)
      selectedCandidateKey = opts.selectedCandidateKey;
    } else {
      const firstBranch = joinInputCollections[0];
      const firstExplicitIdx = firstBranch ? candIdx[firstBranch.branchId] : undefined;
      if (
        firstBranch &&
        firstExplicitIdx !== undefined &&
        firstExplicitIdx >= 0 &&
        firstExplicitIdx < firstBranch.items.length
      ) {
        selectedCandidateKey = firstBranch.items[firstExplicitIdx].key;
      } else {
        // Prefer the first row with maximum branch coverage so multi-branch comparisons
        // don't accidentally default to a single-branch orphan candidate.
        let bestRow = joined.rows[0] ?? null;
        for (const row of joined.rows) {
          if (bestRow && row.presentCount > bestRow.presentCount) {
            bestRow = row;
          }
        }
        selectedCandidateKey = bestRow?.key ?? joined.keys[0] ?? null;
      }
    }
  }

  const selectedRow =
    selectedCandidateKey !== null
      ? joined.rows.find((r) => r.key === selectedCandidateKey) ?? null
      : null;

  // Lineage linking: keep every branch of a family (generator collection + its descendants) on
  // the same design by following artifact ids. By-candidate rows only use it to fill a branch
  // that would otherwise be MISSING with the direct ancestor/descendant of the row's members.
  const followLineage = opts.followLineage !== false;
  const byCandidateActive = pairingMode === 'by-candidate' && selectedCandidateKey !== null;
  const parentIndex = buildStructureParentIndex(graph, outputsByNode);
  const lineageInputs: LineageBranchInput[] = branchCollections.map((bc) => {
    const id = bc.branchId;
    const eligible = isLineageEligibleBranch(bc, outputsByNode[id]);
    const clampIdx = (raw: number) =>
      Math.max(0, Math.min(bc.items.length - 1, Math.trunc(raw)));
    let explicitIndex: number | null = null;
    if (byCandidateActive && !pinnedRefSet.has(id)) {
      const entry = selectedRow?.byBranch[id];
      explicitIndex = entry?.present && entry.item ? entry.item.value.index : null;
    } else if (candIdx[id] !== undefined && bc.items.length > 0) {
      explicitIndex = clampIdx(candIdx[id]);
    }
    return {
      nodeId: id,
      members: eligible
        ? bc.items.map((it) => ({
            index: it.value.index,
            key: it.key,
            selfId: it.value.selfStructureId ?? null,
            parentId: it.value.parentStructureId ?? null,
            score:
              it.value.kind === 'fold'
                ? (it.confidence ?? null)
                : it.value.kind === 'metrics' && typeof it.score === 'number'
                  ? -it.score
                  : null,
            designIndex: it.value.designIndex,
          }))
        : [],
      defaultIndex: eligible ? defaultBranchCandidateIndex(bc, outputsByNode[id]) : 0,
      explicitIndex,
      frozen: pinnedRefSet.has(id) || bc.items.length <= 1 || !eligible,
    };
  });
  const lineageById: Map<string, LineageResolution> = followLineage
    ? resolveLineageSelections(lineageInputs, parentIndex, {
        strictDirectLineOnly: byCandidateActive,
      })
    : new Map();
  // By-candidate branches lacking the selected key that were filled from their direct lineage line.
  const lineageFilledIds = new Set<string>();
  const lineageMoved = (id: string): LineageResolution | null => {
    const res = lineageById.get(id);
    return res && (res.via === 'lineage' || lineageFilledIds.has(id)) ? res : null;
  };

  const branches = capped.map((id, idx) => {
    if (pinnedRefSet.has(id)) {
      return extractBranch(graph, id, idx, outputsByNode, candIdx);
    }
    if (pairingMode === 'by-candidate' && selectedCandidateKey !== null) {
      const entry = selectedRow?.byBranch[id];
      if (entry?.present && entry.item) {
        return extractBranch(graph, id, idx, outputsByNode, candIdx, {
          index: entry.item.value.index,
          candidateKey: selectedCandidateKey,
          missing: false,
        });
      }
      const filled = lineageById.get(id);
      if (filled?.matched) {
        lineageFilledIds.add(id);
        return extractBranch(graph, id, idx, outputsByNode, candIdx, {
          index: filled.index,
          candidateKey: null,
          missing: false,
        });
      }
      return extractBranch(graph, id, idx, outputsByNode, candIdx, {
        index: null,
        candidateKey: selectedCandidateKey,
        missing: true,
      });
    }
    const linked = lineageMoved(id);
    return extractBranch(
      graph,
      id,
      idx,
      outputsByNode,
      linked ? { ...candIdx, [id]: linked.index } : candIdx,
    );
  });

  // Attach lineage annotations, dropdown labels and the cross-design safety net.
  const lineageInputById = new Map(lineageInputs.map((li) => [li.nodeId, li]));
  const memberRoots = lineageMemberRoots(lineageInputs, parentIndex);
  const candidateLabels: Record<string, string[]> = {};
  for (const bc of branchCollections) {
    const input = lineageInputById.get(bc.branchId);
    if (!input || input.members.length < 2) continue;
    const roots = memberRoots.get(bc.branchId) ?? [];
    candidateLabels[bc.branchId] = bc.items.map((it, i) => {
      if (it.value.kind === 'structure') return it.value.displayLabel ?? `Design ${i + 1}`;
      const root = roots[i];
      const ordinal =
        root && root.rootNodeId !== bc.branchId ? root.rootOrdinal : (it.value.designIndex ?? null);
      return ordinal !== null ? `#${i + 1} · Design ${ordinal + 1}` : `#${i + 1}`;
    });
  }
  const selectedIndexByNode: Record<string, number> = {};
  for (const b of branches) {
    if (b.hasOutputs && !b.missingSelectedCandidate && b.selectedIndex >= 0) {
      selectedIndexByNode[b.nodeId] = b.selectedIndex;
    }
  }
  const lineageMismatches = findLineageMismatches(lineageInputs, selectedIndexByNode, parentIndex);
  for (const b of branches) {
    const selIdx = selectedIndexByNode[b.nodeId];
    if (selIdx === undefined) continue;
    const input = lineageInputById.get(b.nodeId);
    const pos = input ? input.members.findIndex((m) => m.index === selIdx) : -1;
    const root = pos >= 0 ? memberRoots.get(b.nodeId)?.[pos] : null;
    const inFamily =
      root != null &&
      lineageInputs.some(
        (li) =>
          li.nodeId !== b.nodeId &&
          (memberRoots.get(li.nodeId) ?? []).some((r) => r?.rootNodeId === root.rootNodeId),
      );
    if (root && inFamily) b.designTag = `Design ${root.rootOrdinal + 1}`;
    const res = lineageById.get(b.nodeId);
    if (res && res.familyNodeIds.length > 1) {
      b.lineage = {
        via: lineageFilledIds.has(b.nodeId) ? 'lineage' : res.via,
        anchorNodeId: res.anchorNodeId,
        familyNodeIds: res.familyNodeIds,
        mismatch:
          res.mismatch ||
          lineageMismatches.some((m) => m.nodeIdA === b.nodeId || m.nodeIdB === b.nodeId),
      };
      if (b.lineage.via === 'lineage' && input && selIdx !== input.defaultIndex) {
        b.rankingPolicy = 'lineage-match';
      }
    }
  }
  const branchByNodeId = new Map(branches.map((b) => [b.nodeId, b]));
  let lineageWarning: string | null = null;
  if (lineageMismatches.length > 0) {
    const m = lineageMismatches[0];
    const a = branchByNodeId.get(m.nodeIdA);
    const b = branchByNodeId.get(m.nodeIdB);
    const more = lineageMismatches.length > 1 ? ` (+${lineageMismatches.length - 1} more pair${lineageMismatches.length > 2 ? 's' : ''})` : '';
    lineageWarning =
      `${a?.badge ?? m.nodeIdA} (Design ${m.rootOrdinalA + 1}) and ${b?.badge ?? m.nodeIdB} ` +
      `(Design ${m.rootOrdinalB + 1}) are different designs; this RMSD is not self-consistency.${more}`;
  }
  const lineageNotes: string[] = [];
  for (const b of branches) {
    const res = lineageMoved(b.nodeId);
    const anchor = res?.anchorNodeId ? branchByNodeId.get(res.anchorNodeId) : null;
    if (!res || !anchor || !b.designTag || b.lineage?.mismatch) continue;
    const anchorExplicit = lineageById.get(anchor.nodeId)?.via === 'explicit';
    const noun =
      anchor.kind === 'fold' ? 'fold' : anchor.kind === 'structure' ? 'design' : 'candidate';
    const relation = byCandidateActive
      ? `in line with ${anchor.badge}'s selected candidate`
      : anchorExplicit
        ? `following your pick in ${anchor.badge}`
        : `${res.rootNodeId === b.nodeId ? 'the parent of' : 'matching'} ${anchor.badge}'s top ${noun}`;
    lineageNotes.push(`${b.badge} shows ${b.designTag}, ${relation}`);
  }
  const lineageNote =
    lineageNotes.length > 0 ? `Lineage-linked: ${lineageNotes.join('; ')}.` : null;

  // All branches with renderable 3D (protein >= 3 aa OR pure ligand/DNA mmCIF/PDB)
  const renderable = branches.filter(
    (b) =>
      b.has3D &&
      Boolean(b.cifText || b.pdbText) &&
      ((b.length ?? 0) >= 3 || Boolean(b.hasNonProtein3D)),
  );
  // Branches eligible for Cα Kabsch superposition & pairwise RMSD
  const alignable = renderable.filter((b) => b.caCoords && (b.length ?? 0) >= 3);

  // Check if 2+ scorer branches share the exact same upstream designed backbone
  // (excluding any pinned single-structure reference branch so ref+scoreA+scoreB keeps shared frame)
  const nonRefRenderable = renderable.filter((b) => !pinnedRefSet.has(b.nodeId));
  const metricBranches = alignable.filter((b) => b.kind === 'metrics' && b.structureId && b.designedPdb);
  const sharedStructIds = new Set(metricBranches.map((b) => b.structureId));
  const hasSharedDesigned =
    metricBranches.length >= 2 &&
    metricBranches.length === nonRefRenderable.length &&
    sharedStructIds.size === 1;

  // Check if all alignable 3D models share the same residue count
  const lengths = new Set(alignable.map((b) => b.length));
  const sameLength = alignable.length >= 2 && lengths.size === 1;
  const forcedSideBySide = false;
  const effectiveLayout: 'overlay' | 'side-by-side' =
    opts.layout === 'side-by-side' ? 'side-by-side' : 'overlay';

  // Pick anchor frame: when branches share a designed frame, anchor onto metricBranches[0];
  // for same-length use model 0; for different-length use the longest model
  // so shorter motifs/targets snap onto the larger scaffold/complex cleanly.
  let anchorBranch: CompareBranchSummary | null = hasSharedDesigned
    ? (metricBranches[0] ?? alignable[0] ?? null)
    : (alignable[0] ?? null);
  if (!hasSharedDesigned && !sameLength && alignable.length >= 2) {
    let maxLen = alignable[0].length ?? 0;
    for (let i = 1; i < alignable.length; i++) {
      if ((alignable[i].length ?? 0) > maxLen) {
        maxLen = alignable[i].length ?? 0;
        anchorBranch = alignable[i];
      }
    }
  }

  // Compute pairwise agreements across all alignable pairs (A↔B primary, plus A↔C, B↔C, etc. for 3–4 blocks)
  // Cache alignments targeting `anchorBranch` so the overlay loop reuses them without duplicating Kabsch work.
  const allPairwise: PairwiseAgreement[] = [];
  const cachedAlignToAnchor = new Map<string, BranchAlignOutcome>();
  for (let i = 0; i < alignable.length; i++) {
    for (let j = i + 1; j < alignable.length; j++) {
      const a = alignable[i];
      const b = alignable[j];
      const sharedTpl = branchesShareUpstreamTemplate(a, b, ancestorsByNode);
      try {
        // Align directly onto `anchorBranch` whenever either endpoint is the anchor so the
        // exact (rotation, translation) transform is ready for reuse in the overlay loop.
        const bIsAnchor = anchorBranch !== null && b.nodeId === anchorBranch.nodeId;
        const aIsAnchor = anchorBranch !== null && a.nodeId === anchorBranch.nodeId;
        const outcome = bIsAnchor
          ? alignBranchPair(a, b, sharedTpl)
          : alignBranchPair(b, a, sharedTpl);
        if (!isValidKabschResult(outcome.result)) continue;
        if (aIsAnchor) {
          cachedAlignToAnchor.set(b.nodeId, outcome);
        } else if (bIsAnchor) {
          cachedAlignToAnchor.set(a.nodeId, outcome);
        }
        allPairwise.push({
          nodeIdA: a.nodeId,
          nodeIdB: b.nodeId,
          labelA: a.label,
          labelB: b.label,
          badgeA: a.badge,
          badgeB: b.badge,
          rmsd: outcome.result.rmsd,
          tmScore: outcome.result.tmScore,
          alignedResidues: outcome.alignedResidues,
          isSubstructure: outcome.isSubstructure,
          hasSharedTemplate: sharedTpl,
          alignmentLabel:
            outcome.alignmentLabel ??
            (outcome.isSubstructure
              ? sharedTpl
                ? 'Motif Kabsch'
                : 'Substructure Kabsch'
              : 'Inter-model Kabsch'),
        });
      } catch {
        /* skip degenerate pair */
      }
    }
  }
  const pairwise = allPairwise[0] ?? null;

  // Track color mode: an explicit request falls back to by-model when no track branch remains.
  const trackSemantics: BfactorSemantics[] = [];
  for (const b of renderable) {
    if (isTrackSemantics(b.bfactorSemantics) && !trackSemantics.includes(b.bfactorSemantics)) {
      trackSemantics.push(b.bfactorSemantics);
    }
  }
  const requestedColorMode = opts.colorMode ?? null;
  const effectiveColorMode: CompareColorMode =
    requestedColorMode === null || requestedColorMode === 'track'
      ? trackSemantics.length > 0
        ? 'track'
        : 'by-model'
      : requestedColorMode;

  // Identical-structure merging (Overlay only): painted copies of the same backbone collapse onto
  // one cartoon. Geometry is always required; lineage is only recorded as evidence. Candidates are
  // detected even when merging is switched off so the UI can offer to re-merge.
  const mergeEligible = effectiveLayout === 'overlay';
  const mergeActive = mergeEligible && opts.mergeIdentical !== false;
  const identityGroups = mergeEligible
    ? findIdenticalTrackGroups(renderable, allPairwise, {
        requireRawCoords: !wantKabsch,
        activeTrackNodeIds: opts.activeTrackNodeIds,
      })
    : [];

  // The synthetic `ref-designed` ghost is redundant when a selected branch already draws that
  // exact designed structure (same artifact, or a painted child with unchanged coordinates).
  const designedRepresentatives = new Map<string, 'id' | 'lineage'>();
  if (mergeEligible && hasSharedDesigned && metricBranches[0]?.designedPdb) {
    let designedParsed: ParsedStructure | null = null;
    try {
      designedParsed = parseStructureText(metricBranches[0].designedPdb);
    } catch {
      designedParsed = null;
    }
    const designedTarget = {
      structureId: metricBranches[0].structureId,
      caCoords: designedParsed?.caCoords ?? null,
      length: designedParsed?.nResidues ?? null,
    };
    for (const b of renderable) {
      if (b.kind === 'metrics') continue;
      const how = branchRepresentsStructure(b, designedTarget);
      if (how) designedRepresentatives.set(b.nodeId, how);
    }
  }
  const mergeableModelCount =
    identityGroups.reduce((n, g) => n + g.memberNodeIds.length - 1, 0) +
    (designedRepresentatives.size > 0 ? 1 : 0);
  const appliedGroups = mergeActive ? identityGroups : [];
  const appliedRepresentatives = mergeActive
    ? designedRepresentatives
    : new Map<string, 'id' | 'lineage'>();

  const modelColoring = (
    b: CompareBranchSummary,
  ): Pick<
    ViewerModelSpec,
    'colorHex' | 'colorCss' | 'alpha' | 'colorByPlddt' | 'colorByTrack' | 'bfactorSemantics'
  > => {
    const sem = isTrackSemantics(b.bfactorSemantics) ? b.bfactorSemantics : undefined;
    if (effectiveColorMode === 'track') {
      if (sem) {
        return {
          colorHex: b.colorHex,
          colorCss: b.colorCss,
          alpha: 1.0,
          colorByPlddt: false,
          colorByTrack: true,
          bfactorSemantics: sem,
        };
      }
      return {
        colorHex: REFERENCE_BACKBONE_COLOR.hex,
        colorCss: REFERENCE_BACKBONE_COLOR.css,
        alpha: effectiveLayout === 'overlay' ? 0.45 : 1.0,
        colorByPlddt: false,
        colorByTrack: false,
      };
    }
    return {
      colorHex: b.colorHex,
      colorCss: b.colorCss,
      alpha: 1.0,
      colorByPlddt: effectiveColorMode === 'plddt' && (b.kind === 'metrics' || b.kind === 'fold'),
      ...(sem ? { bfactorSemantics: sem } : {}),
    };
  };

  const models: ViewerModelSpec[] = [];
  let sharedReferenceLabel: string | null = null;
  let kabschAligned = false;
  const isPreAlignedSharedBackbone = hasSharedDesigned;

  const formatMetricBits = (b: CompareBranchSummary): string | undefined => {
    const metricBits: string[] = [];
    const tag = b.designTag ? `${b.designTag} · ` : '';
    if (b.scRmsd !== null) metricBits.push(`${b.scRmsd.toFixed(2)} Å`);
    if (b.meanPlddt !== null) metricBits.push(`pLDDT ${b.meanPlddt.toFixed(0)}`);
    if (b.iptm !== null) metricBits.push(`ipTM ${b.iptm.toFixed(2)}`);
    if (b.ipsae !== null) metricBits.push(`ipSAE ${b.ipsae.toFixed(2)}`);
    if (metricBits.length > 0) return `${tag}${metricBits.join(' · ')}`;
    if (b.length && b.length > 0) return `${tag}${b.length} aa`;
    if (b.hasNonProtein3D) return `${tag}ligand/DNA`;
    return b.designTag ?? undefined;
  };

  if (effectiveLayout === 'overlay') {
    // 1. Optional ghosted shared designed backbone (only claim kabschAligned when wantKabsch is enabled)
    if (hasSharedDesigned && metricBranches[0].designedPdb) {
      sharedReferenceLabel = 'Designed Backbone';
      if (wantKabsch) {
        kabschAligned = true;
      }
    }
    if (hasSharedDesigned && metricBranches[0].designedPdb && appliedRepresentatives.size === 0) {
      models.push({
        id: 'ref-designed',
        nodeId: null,
        label: 'Designed',
        pdbText: metricBranches[0].designedPdb,
        colorHex: REFERENCE_BACKBONE_COLOR.hex,
        colorCss: REFERENCE_BACKBONE_COLOR.css,
        alpha: 0.35,
        isReference: true,
        visible: !hidden.has('ref-designed'),
      });
    }

    for (const b of renderable) {
      let structText = b.cifText || b.pdbText!;
      const canAlign = Boolean(b.caCoords && (b.length ?? 0) >= 3);
      // A painted child with unchanged coordinates already sits in the designed frame
      // regardless of whether visual merging/ghost absorption is toggled on.
      const isExternalPinnedRef =
        hasSharedDesigned &&
        pinnedRefSet.has(b.nodeId) &&
        Boolean(metricBranches[0]) &&
        b.structureId !== metricBranches[0].structureId &&
        designedRepresentatives.get(b.nodeId) !== 'lineage';
      // If Kabsch align is enabled: align non-anchor models onto anchor when not in a shared
      // pre-aligned frame, or align an external pinned reference onto the shared frame.
      if (
        wantKabsch &&
        canAlign &&
        anchorBranch &&
        b.nodeId !== anchorBranch.nodeId &&
        (!hasSharedDesigned || isExternalPinnedRef)
      ) {
        try {
          const targetBranch = isExternalPinnedRef ? metricBranches[0] : anchorBranch;
          const outcome =
            (!isExternalPinnedRef ? cachedAlignToAnchor.get(b.nodeId) : undefined) ??
            alignBranchPair(
              b,
              targetBranch,
              branchesShareUpstreamTemplate(b, targetBranch, ancestorsByNode),
            );
          if (isValidKabschResult(outcome.result)) {
            structText = applyTransformToStructureText(
              structText,
              outcome.result.rotation,
              outcome.result.translation,
            );
            kabschAligned = true;
          }
        } catch {
          /* keep original coordinates on degenerate alignment */
        }
      }
      models.push({
        id: `branch-${b.nodeId}`,
        nodeId: b.nodeId,
        badge: b.badge,
        label: b.label,
        pdbText: structText,
        ...modelColoring(b),
        visible: !hidden.has(`branch-${b.nodeId}`),
        metricSummary: formatMetricBits(b),
      });
    }
  } else {
    // Side-by-side inside a single Mol* scene via centroid-centered +X translation
    let xCursor = 0;
    let prevRg = 0;
    for (let i = 0; i < renderable.length; i++) {
      const b = renderable[i];
      const rawText = b.cifText || b.pdbText!;
      const rg = Math.max(8, b.geometry?.rg ?? 14);
      if (i > 0) {
        xCursor += (prevRg + rg) * 1.65 + 10;
      }
      prevRg = rg;

      const [cx, cy, cz] =
        b.caCoords && (b.length ?? 0) > 0
          ? centroidOf(b.caCoords)
          : centroidOfStructureText(rawText);
      const shift = new Float64Array([xCursor - cx, -cy, -cz]);
      const shiftedText = applyTransformToStructureText(rawText, IDENTITY_ROT, shift);

      models.push({
        id: `branch-${b.nodeId}`,
        nodeId: b.nodeId,
        badge: b.badge,
        label: b.label,
        pdbText: shiftedText,
        ...modelColoring(b),
        visible: !hidden.has(`branch-${b.nodeId}`),
        metricSummary: formatMetricBits(b),
      });
    }
  }

  const { models: mergedModels, mergeGroups, ghostAbsorbedBy } = applyIdentityMerges(
    models,
    branches,
    appliedGroups,
    appliedRepresentatives,
    hidden,
  );
  const mergedModelCount =
    mergeGroups.reduce((n, g) => n + g.memberNodeIds.length - 1, 0) + (ghostAbsorbedBy ? 1 : 0);

  return {
    branches,
    models: mergedModels,
    effectiveLayout,
    forcedSideBySide,
    kabschAligned,
    isPreAlignedSharedBackbone,
    sharedReferenceLabel,
    pairwise,
    allPairwise,
    pairingMode,
    pairingLabel,
    selectedCandidateKey,
    candidateKeys: joined.keys,
    pairedCandidates: joined.rows,
    effectiveColorMode,
    trackSemantics,
    mergeGroups,
    ghostAbsorbedBy,
    mergedModelCount,
    mergeableModelCount,
    followLineage,
    lineageNote,
    lineageWarning,
    candidateLabels,
  };
}

function mergedCaption(
  sem: BfactorSemantics | null | undefined,
  onto: readonly string[],
  otherTracks: readonly string[],
): string {
  const noun = isTrackSemantics(sem) ? TRACK_NOUN[sem] : 'Track';
  if (onto.length > 0) return `${noun} painted on ${onto.join(' + ')}`;
  if (otherTracks.length > 0) return `${noun} · shares backbone with ${otherTracks.join(' + ')}`;
  return noun;
}

/**
 * Collapse identical branches onto one cartoon: the active track model stays visible, other
 * tracks of the group stay in the scene hidden (instant switching, eye/solo still work), and
 * plain members plus a redundant `ref-designed` ghost are dropped.
 */
function applyIdentityMerges(
  models: ViewerModelSpec[],
  branches: readonly CompareBranchSummary[],
  groups: readonly TrackMergeGroup[],
  designedRepresentatives: ReadonlyMap<string, 'id' | 'lineage'>,
  hidden: ReadonlySet<string>,
): { models: ViewerModelSpec[]; mergeGroups: CompareMergeGroup[]; ghostAbsorbedBy: string | null } {
  const branchById = new Map(branches.map((b) => [b.nodeId, b]));
  const modelIdOf = (nodeId: string) => `branch-${nodeId}`;
  const dropped = new Set<string>();
  const patches = new Map<string, Partial<ViewerModelSpec>>();
  const mergeGroups: CompareMergeGroup[] = [];

  for (const g of groups) {
    const present = g.memberNodeIds.filter((id) => models.some((m) => m.id === modelIdOf(id)));
    if (present.length < 2 || !present.includes(g.activeTrackNodeId)) continue;
    const memberModelIds = g.memberNodeIds.map(modelIdOf);
    const absorbedLabels = g.absorbedNodeIds.map((id) => branchById.get(id)?.label ?? id);
    // Hide/solo toggle every member together, so the active track's flag speaks for the group.
    const groupHidden = hidden.has(modelIdOf(g.activeTrackNodeId));
    const tracks: MergedTrackOption[] = g.trackNodeIds.map((id) => {
      const b = branchById.get(id)!;
      return {
        nodeId: id,
        modelId: modelIdOf(id),
        badge: b.badge,
        label: b.label,
        semantics: b.bfactorSemantics as BfactorSemantics,
      };
    });
    const captionFor = (trackId: string): string =>
      mergedCaption(
        branchById.get(trackId)?.bfactorSemantics,
        absorbedLabels,
        tracks.filter((t) => t.nodeId !== trackId).map((t) => t.label),
      );
    const primaryModelId = modelIdOf(g.activeTrackNodeId);
    for (const id of g.absorbedNodeIds) dropped.add(modelIdOf(id));
    for (const t of tracks) {
      const isActive = t.nodeId === g.activeTrackNodeId;
      patches.set(t.modelId, {
        visible: isActive && !groupHidden,
        mergedFrom: {
          groupId: g.id,
          role: isActive ? 'primary' : 'secondary',
          absorbedLabels: [...absorbedLabels],
          caption: captionFor(t.nodeId),
          rmsd: g.rmsd,
          evidence: g.evidence,
          tracks,
          activeTrackNodeId: g.activeTrackNodeId,
        },
      });
    }
    mergeGroups.push({
      ...g,
      primaryModelId,
      memberModelIds,
      caption: captionFor(g.activeTrackNodeId),
    });
  }

  // Ghost absorption: prefer a visible (non-dropped) representative, then any representative.
  let ghostAbsorbedBy: string | null = null;
  if (designedRepresentatives.size > 0) {
    const reps = [...designedRepresentatives.keys()].map(modelIdOf);
    const resolveShown = (modelId: string): string | null => {
      if (!dropped.has(modelId)) {
        const patch = patches.get(modelId);
        if (!patch?.mergedFrom || patch.mergedFrom.role === 'primary') return modelId;
      }
      const g = mergeGroups.find((mg) => mg.memberModelIds.includes(modelId));
      return g ? g.primaryModelId : null;
    };
    for (const r of reps) {
      const shown = resolveShown(r);
      if (shown && models.some((m) => m.id === shown)) {
        ghostAbsorbedBy = shown;
        break;
      }
    }
    if (ghostAbsorbedBy) {
      const absorber = ghostAbsorbedBy;
      const patch = patches.get(absorber) ?? {};
      const base = models.find((m) => m.id === absorber)!;
      const prev = patch.mergedFrom;
      const absorbedLabels = [...(prev?.absorbedLabels ?? []), 'Designed'];
      const sem = base.bfactorSemantics;
      patch.mergedFrom = {
        groupId: prev?.groupId ?? `merge-ghost-${base.nodeId ?? absorber}`,
        role: 'primary',
        absorbedLabels,
        caption: isTrackSemantics(sem)
          ? mergedCaption(
              sem,
              absorbedLabels,
              (prev?.tracks ?? []).filter((t) => t.modelId !== absorber).map((t) => t.label),
            )
          : `${base.label} · shown in place of the Designed backbone`,
        rmsd: prev?.rmsd ?? 0,
        evidence: prev?.evidence ?? 'lineage',
        tracks: prev?.tracks ?? [],
        activeTrackNodeId: prev?.activeTrackNodeId ?? null,
      };
      patches.set(absorber, patch);
      const g = mergeGroups.find((mg) => mg.primaryModelId === absorber);
      if (g) g.caption = patch.mergedFrom.caption;
    }
  }

  if (dropped.size === 0 && patches.size === 0) {
    return { models, mergeGroups, ghostAbsorbedBy };
  }
  const out: ViewerModelSpec[] = [];
  for (const m of models) {
    if (dropped.has(m.id)) continue;
    const patch = patches.get(m.id);
    out.push(patch ? { ...m, ...patch } : m);
  }
  return { models: out, mergeGroups, ghostAbsorbedBy };
}

/** Model ID that currently draws `nodeId` (its merge group's active track when merged), or `null`. */
export function resolveCompareDisplayModelId(
  state: Pick<ComparisonState, 'models' | 'mergeGroups'>,
  nodeId: string,
): string | null {
  const own = `branch-${nodeId}`;
  const group = state.mergeGroups.find((g) => g.memberModelIds.includes(own));
  if (group) return group.primaryModelId;
  if (state.models.some((m) => m.id === own)) return own;
  return null;
}

export interface SequencePairDiff {
  badgeA: string;
  badgeB: string;
  labelA: string;
  labelB: string;
  seqA: string;
  seqB: string;
  comparableLength: number;
  identicalCount: number;
  identityPct: number;
  mismatchIndices: number[];
  lengthDiffers: boolean;
}

export function computePairwiseSequenceDiff(
  branches: readonly CompareBranchSummary[],
): SequencePairDiff[] {
  const withSeq = branches.filter((b) => Boolean(b.sequence && b.sequence.trim().length > 0));
  const diffs: SequencePairDiff[] = [];
  for (let i = 0; i < withSeq.length; i++) {
    for (let j = i + 1; j < withSeq.length; j++) {
      const a = withSeq[i];
      const b = withSeq[j];
      const seqA = a.sequence!.trim().toUpperCase();
      const seqB = b.sequence!.trim().toUpperCase();
      const comparableLength = Math.min(seqA.length, seqB.length);
      if (comparableLength === 0) continue;
      const mismatchIndices: number[] = [];
      let identicalCount = 0;
      for (let k = 0; k < comparableLength; k++) {
        if (seqA[k] === seqB[k]) identicalCount++;
        else mismatchIndices.push(k);
      }
      diffs.push({
        badgeA: a.badge,
        badgeB: b.badge,
        labelA: a.label,
        labelB: b.label,
        seqA,
        seqB,
        comparableLength,
        identicalCount,
        identityPct: (identicalCount / comparableLength) * 100,
        mismatchIndices,
        lengthDiffers: seqA.length !== seqB.length,
      });
    }
  }
  return diffs;
}
