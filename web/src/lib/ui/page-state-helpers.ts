import { validateBioCapabilities, type BioFoldLimitOptions } from '$lib/engine/bio-capabilities';
import { validateGraph } from '$lib/engine/graph-utils';
import { parseStructureText } from '$lib/protein-ops/pdb';
import type {
  BioCompatibilityIssue,
  CanonicalArtifact,
  MutationMatrixArtifact,
  ResidueTrackArtifact,
  StructureArtifact,
  WorkflowGraph,
  WorkflowNode,
} from '$lib/engine/types';
import type { PlannedWorkflowResult } from '$lib/engine/workflow-planner';

export {
  UI_TRACKING_PARAM_HINTS,
  UI_TRACKING_PARAM_KEYS,
  buildBenchmarkPdbParams,
  computeBenchmarkAutoSeedPatches,
  detectQuickPdbBenchmarkMatch,
  getBenchmarksForPdbId,
  parseLengthFromContig,
  reconcileBenchmarkSeeding,
  switchBenchmark,
  type BenchmarkReconcileResult,
} from '$lib/engine/benchmark-sync';

export interface PreviewChecksResult {
  displayedValidationErrors: string[];
  bioIssues: BioCompatibilityIssue[];
  hideBioFixes: boolean;
  hideRunError: boolean;
}

/**
 * Evaluate Workflow Check validation errors and Bio Compatibility issues against either
 * the active Draft preview graph (R5) or the committed graph, preventing stale banners
 * from leaking across unrelated workflow previews.
 */
export function computePreviewChecks(
  committedGraph: WorkflowGraph,
  activeDraftPreview: PlannedWorkflowResult | null,
  outputsByNode: Record<string, Record<string, CanonicalArtifact>>,
  inputPreviewErrorsByNode: Record<string, string>,
  foldLimitOpts?: BioFoldLimitOptions,
): PreviewChecksResult {
  if (!activeDraftPreview) {
    const inputErrs = Object.values(inputPreviewErrorsByNode);
    return {
      displayedValidationErrors: [...validateGraph(committedGraph), ...inputErrs],
      bioIssues: validateBioCapabilities(committedGraph, outputsByNode, foldLimitOpts),
      hideBioFixes: false,
      hideRunError: false,
    };
  }

  const previewGraph = activeDraftPreview.graph;
  if (!activeDraftPreview.isIncrementalEdit) {
    return {
      displayedValidationErrors: validateGraph(previewGraph),
      bioIssues: validateBioCapabilities(previewGraph, {}, foldLimitOpts),
      hideBioFixes: true,
      hideRunError: true,
    };
  }

  const committedAdapterById = new Map(committedGraph.nodes.map((n) => [n.id, n.adapterId]));
  const filteredOutputs: Record<string, Record<string, CanonicalArtifact>> = {};
  const filteredInputErrs: string[] = [];

  for (const node of previewGraph.nodes) {
    const prevAdapterId = committedAdapterById.get(node.id);
    if (prevAdapterId !== node.adapterId) continue;
    const nodeOut = outputsByNode[node.id];
    if (nodeOut) {
      filteredOutputs[node.id] = nodeOut;
    }
    const err = inputPreviewErrorsByNode[node.id];
    if (err) {
      filteredInputErrs.push(err);
    }
  }

  return {
    displayedValidationErrors: [...validateGraph(previewGraph), ...filteredInputErrs],
    bioIssues: validateBioCapabilities(previewGraph, filteredOutputs, foldLimitOpts),
    hideBioFixes: true,
    hideRunError: false,
  };
}

export function isSharedWorkflowHash(rawHash: string): boolean {
  const trimmed = rawHash.trim();
  if (!trimmed) return false;
  if (
    trimmed.startsWith('#g=') ||
    trimmed.startsWith('#p=') ||
    trimmed.startsWith('#flow=') ||
    trimmed.startsWith('#recipe=') ||
    trimmed.startsWith('?g=') ||
    trimmed.startsWith('?p=') ||
    trimmed.startsWith('?flow=') ||
    trimmed.startsWith('?recipe=')
  ) {
    return true;
  }
  const hasKeyInPart = (rawPart: string): boolean => {
    const body = rawPart.replace(/^[?#]/, '');
    if (!body.includes('=')) return false;
    const params = new URLSearchParams(body);
    return params.has('flow') || params.has('recipe') || params.has('g') || params.has('p');
  };
  if (/^https?:\/\//i.test(trimmed) || (trimmed.startsWith('/') && !trimmed.startsWith('//'))) {
    try {
      const u = trimmed.startsWith('/')
        ? new URL(trimmed, 'https://denovo.run')
        : new URL(trimmed);
      return hasKeyInPart(u.search) || hasKeyInPart(u.hash);
    } catch {
      return false;
    }
  }
  if (trimmed.startsWith('?') && trimmed.includes('#')) {
    const hashIdx = trimmed.indexOf('#');
    return hasKeyInPart(trimmed.slice(1, hashIdx)) || hasKeyInPart(trimmed.slice(hashIdx + 1));
  }
  if (!trimmed.startsWith('?') && !trimmed.startsWith('#')) {
    return false;
  }
  return hasKeyInPart(trimmed);
}

export function shouldSuppressOnboardingForHash(
  loadedFromHash: boolean,
  attemptedSharedHash: boolean,
): boolean {
  return loadedFromHash || attemptedSharedHash;
}

export interface ElementLikeForUndoGuard {
  tagName?: string;
  type?: string;
  disabled?: boolean;
  readOnly?: boolean;
  isContentEditable?: boolean;
  classList?: { contains(cls: string): boolean };
  className?: string;
}

const NON_TEXT_INPUT_TYPES = new Set([
  'checkbox',
  'radio',
  'range',
  'file',
  'button',
  'submit',
  'reset',
  'color',
]);

/**
 * Return `true` only when native browser text undo (`Cmd/Ctrl+Z`) should stay active
 * (textareas, contenteditable regions, and standard text inputs—NOT `<select>`,
 * checkboxes, sliders, file inputs, or `.num-input` NumericInput controls).
 */
export function shouldAllowNativeTextUndo(el: unknown): boolean {
  if (!el || typeof el !== 'object') return false;
  if (typeof HTMLElement !== 'undefined' && !(el instanceof HTMLElement)) {
    return false;
  }
  const elem = el as ElementLikeForUndoGuard;
  const tag = String(elem.tagName ?? '').toUpperCase();
  if (!tag) return false;
  if (elem.disabled || elem.readOnly) return false;
  if (elem.isContentEditable) return true;
  if (tag === 'TEXTAREA') return true;
  if (tag === 'SELECT') return false;
  if (tag !== 'INPUT') return false;

  const inputType = String(elem.type ?? 'text').toLowerCase();
  if (NON_TEXT_INPUT_TYPES.has(inputType)) return false;
  const hasNumClass =
    Boolean(elem.classList?.contains('num-input')) ||
    (typeof elem.className === 'string' && /\bnum-input\b/.test(elem.className));
  if (hasNumClass) return false;
  return true;
}

export function shouldSyncNumericDraft(focused: boolean, isSelfEcho: boolean): boolean {
  return !focused || !isSelfEcho;
}

export function computeChangedParamKeys(
  prevParams: Record<string, unknown> | undefined,
  nextParams: Record<string, unknown>,
): string[] {
  const prev = prevParams ?? {};
  const keys = new Set([...Object.keys(prev), ...Object.keys(nextParams)]);
  const changed: string[] = [];
  for (const k of keys) {
    if (k === 'userEditedTask' || k === 'userEditedLength') continue;
    if (!Object.is(prev[k], nextParams[k])) {
      changed.push(k);
    }
  }
  changed.sort();
  return changed;
}

export interface ParamUndoMarker {
  nodeId: string;
  paramKey: string;
  at: number;
}

export interface LabelUndoMarker {
  nodeId: string;
  at: number;
}

export const GRAPH_PARAM_UNDO_COALESCE_MS = 800;
export const GRAPH_LABEL_PARAM_ATOMIC_MS = 25;

export function classifyParamUndoAction(
  nodeId: string,
  paramSignature: string,
  now: number,
  lastParamUndo: ParamUndoMarker | null,
  lastLabelUndo: LabelUndoMarker | null,
): 'merge-with-label' | 'coalesce' | 'push' {
  if (
    lastLabelUndo &&
    lastLabelUndo.nodeId === nodeId &&
    now - lastLabelUndo.at < GRAPH_LABEL_PARAM_ATOMIC_MS
  ) {
    return 'merge-with-label';
  }
  if (
    lastParamUndo &&
    lastParamUndo.nodeId === nodeId &&
    lastParamUndo.paramKey === paramSignature &&
    now - lastParamUndo.at < GRAPH_PARAM_UNDO_COALESCE_MS
  ) {
    return 'coalesce';
  }
  return 'push';
}

/** Must stay in parity with `structureComparePlugin.display.displayOnlyParamKeys`. */
export const COMPARE_DISPLAY_ONLY_PARAM_KEYS: ReadonlySet<string> = new Set([
  'layout',
  'colorMode',
  'alignKabsch',
  'mergeIdentical',
]);

/**
 * Return `true` when editing `structure-compare` only changes display-only parameters
 * (`layout`, `colorMode`, `alignKabsch`, `mergeIdentical`), which must not invalidate cached outputs.
 */
export function isCompareDisplayOnlyParamChange(
  prevNode: Pick<WorkflowNode, 'adapterId' | 'params'> | undefined,
  nextParams: Record<string, unknown>,
): boolean {
  if (!prevNode || prevNode.adapterId !== 'structure-compare') return false;
  const changedKeys = computeChangedParamKeys(prevNode.params, nextParams);
  return (
    changedKeys.length > 0 &&
    changedKeys.every((k) => COMPARE_DISPLAY_ONLY_PARAM_KEYS.has(k))
  );
}

/**
 * Record a Compare candidate pick. With lineage linking on, the newest pick wins inside its
 * family: older picks of related blocks are dropped so they follow the new one. Pass an empty
 * family (Link lineage off) to let picks accumulate independently.
 */
export function applyBranchCandidatePick(
  prev: Record<string, number>,
  nodeId: string,
  idx: number,
  familyNodeIds: readonly string[],
): Record<string, number> {
  const next = { ...prev };
  for (const id of familyNodeIds) delete next[id];
  next[nodeId] = idx;
  return next;
}

export interface DesignGroupPill {
  key: string;
  index: number;
  label: string;
  count: number;
  passedCount?: number;
}

export function inferCanonicalDesignIndex(designKey: string, explicitIndex?: number): number | null {
  if (typeof explicitIndex === 'number' && Number.isInteger(explicitIndex) && explicitIndex >= 0) {
    return explicitIndex;
  }
  const trimmed = designKey.trim();
  // 1-based suffixes: `design-3`, `d3`, `..._d3`, `...:d3`
  const oneBased = trimmed.match(/(?:^|[:_/-])d(?:esign)?[-_]?(\d+)(?:$|[/-])/i);
  if (oneBased) {
    const n = Number(oneBased[1]);
    if (Number.isInteger(n) && n >= 1) return n - 1;
  }
  // 0-based canonical member key suffix: `genie3:abc123:2`
  const zeroBased = trimmed.match(/:(\d+)$/);
  if (zeroBased) {
    const n = Number(zeroBased[1]);
    if (Number.isInteger(n) && n >= 0) return n;
  }
  return null;
}

/** Group candidates by parent design into the `Design N` pills shown above the Outputs table. */
export function buildDesignPills(
  entries: readonly { designKey: string; designIndex?: number; passed?: boolean }[],
): DesignGroupPill[] {
  const order: string[] = [];
  const counts = new Map<
    string,
    { count: number; passed: number; hasPassTrack: boolean; firstSeen: number; canonicalIdx: number | null }
  >();
  for (const entry of entries) {
    const k = entry.designKey.trim();
    if (!k) continue;
    let rec = counts.get(k);
    const inferred = inferCanonicalDesignIndex(k, entry.designIndex);
    if (!rec) {
      rec = {
        count: 0,
        passed: 0,
        hasPassTrack: entry.passed !== undefined,
        firstSeen: order.length,
        canonicalIdx: inferred,
      };
      counts.set(k, rec);
      order.push(k);
    } else if (rec.canonicalIdx === null && inferred !== null) {
      rec.canonicalIdx = inferred;
    }
    rec.count++;
    if (entry.passed === true) rec.passed++;
  }
  const sortedKeys = [...order].sort((a, b) => {
    const ra = counts.get(a)!;
    const rb = counts.get(b)!;
    if (ra.canonicalIdx !== null && rb.canonicalIdx !== null && ra.canonicalIdx !== rb.canonicalIdx) {
      return ra.canonicalIdx - rb.canonicalIdx;
    }
    if (ra.canonicalIdx !== null && rb.canonicalIdx === null) return -1;
    if (ra.canonicalIdx === null && rb.canonicalIdx !== null) return 1;
    return ra.firstSeen - rb.firstSeen;
  });
  return sortedKeys.map((key, idx) => {
    const rec = counts.get(key)!;
    const displayIdx = rec.canonicalIdx ?? idx;
    return {
      key,
      index: displayIdx,
      label: `Design ${displayIdx + 1}`,
      count: rec.count,
      ...(rec.hasPassTrack ? { passedCount: rec.passed } : {}),
    };
  });
}

/** Parent-design key of a scorer row / fold, as used by the `Design N` pills. */
export function peekDesignKeyForRow(row: {
  designKey?: string;
  sourceStructureId?: string;
  structureId?: string;
}): string {
  return (row.designKey ?? row.sourceStructureId ?? row.structureId ?? '').trim();
}

export function peekDesignKeyForFold(fold: { designKey?: string; sourceStructureId?: string }): string {
  return (fold.designKey ?? fold.sourceStructureId ?? '').trim();
}

export interface PeekCandidateEntry {
  designKey: string;
  designIndex?: number;
}

/**
 * Candidate the 3D viewer should jump to when a `Design N` pill is clicked: the current
 * candidate when it already belongs to that design, else the design's first (top) row.
 * `'all'` keeps the current candidate, or restores `fallbackIdx` (the overall best) when
 * the current index is out of range.
 */
export function resolveDesignPillCandidate(
  entries: readonly PeekCandidateEntry[],
  designKey: string,
  currentIdx: number,
  fallbackIdx = 0,
): number {
  const inRange = (i: number) => Number.isInteger(i) && i >= 0 && i < entries.length;
  const fallback = inRange(fallbackIdx) ? fallbackIdx : 0;
  if (designKey === 'all') return inRange(currentIdx) ? currentIdx : fallback;
  if (inRange(currentIdx) && entries[currentIdx].designKey.trim() === designKey) return currentIdx;
  const first = entries.findIndex((e) => e.designKey.trim() === designKey);
  if (first >= 0) return first;
  return inRange(currentIdx) ? currentIdx : fallback;
}

export interface PeekCandidateStepper {
  /** Candidate indices the stepper walks, in table order (honors the active `Design N` filter). */
  scope: number[];
  /** 0-based position of the current candidate in `scope` (`-1` when it is filtered out). */
  position: number;
  /** Compact text between the arrows, e.g. `2/4`, `D2 · 3/4` or `D2/2 · 1/2`. */
  label: string;
  title: string;
}

/**
 * Compact prev/next stepper state for a peeked multi-candidate artifact, kept in sync with the
 * Outputs table's active row and `Design N` filter. `null` when there is nothing to step.
 */
export function buildPeekCandidateStepper(
  entries: readonly PeekCandidateEntry[],
  currentIdx: number,
  designFilter: string,
): PeekCandidateStepper | null {
  if (entries.length < 2) return null;
  const pills = buildDesignPills(entries);
  const multiDesign = pills.length > 1;
  const activePill =
    multiDesign && designFilter !== 'all' ? pills.find((p) => p.key === designFilter) : undefined;
  const scope: number[] = [];
  entries.forEach((e, i) => {
    if (!activePill || e.designKey.trim() === activePill.key) scope.push(i);
  });
  const position = scope.indexOf(currentIdx);
  const posTxt = `${position >= 0 ? position + 1 : '–'}/${scope.length}`;
  if (activePill) {
    return {
      scope,
      position,
      label: `D${activePill.index + 1}/${pills.length} · ${posTxt}`,
      title: `${activePill.label} of ${pills.length} · candidate ${posTxt} in this design`,
    };
  }
  const curPill = multiDesign
    ? pills.find((p) => p.key === entries[currentIdx]?.designKey.trim())
    : undefined;
  return {
    scope,
    position,
    label: curPill ? `D${curPill.index + 1} · ${posTxt}` : posTxt,
    title: curPill
      ? `Candidate ${posTxt} across all designs (${curPill.label})`
      : `Candidate ${posTxt}`,
  };
}

/** Next candidate index when stepping by `delta` (wraps; enters the scope when filtered out). */
export function stepPeekCandidate(stepper: PeekCandidateStepper, delta: number): number | null {
  const n = stepper.scope.length;
  if (n === 0) return null;
  if (stepper.position < 0) return stepper.scope[delta > 0 ? 0 : n - 1];
  return stepper.scope[(((stepper.position + delta) % n) + n) % n];
}

/**
 * Map a clicked per-residue position/ID from a `MutationMatrix` or `ResidueTrack`
 * to a Mol*-resolvable residue focus token (handling non-1-based PDBs, multi-chain complexes,
 * insertion codes, and multi-char / lowercase mmCIF chain IDs).
 */
export function resolveResidueFocusToken(
  positionIndex: number,
  residueId: string,
  artifact: MutationMatrixArtifact | ResidueTrackArtifact | null,
  structure: StructureArtifact | null,
): string | null {
  let sourceResidues = structure?.sourceResidues ?? [];
  if (sourceResidues.length === 0 && structure && (structure.cifText || structure.pdbText)) {
    try {
      sourceResidues = parseStructureText(structure.cifText || structure.pdbText).sourceResidues ?? [];
    } catch {
      sourceResidues = [];
    }
  }

  const useAuthChain = Boolean(structure?.cifText);
  const formatSrToken = (sr: (typeof sourceResidues)[number]): string => {
    const chain = (useAuthChain ? sr.authChainId : sr.projectedChainId) || sr.authChainId || 'A';
    return chain.length > 1 || /[a-z]/.test(chain)
      ? `${chain}:${sr.resNum}${sr.insCode}`
      : `${chain}${sr.resNum}${sr.insCode}`;
  };

  const artifactLength =
    artifact?.kind === 'MutationMatrix'
      ? artifact.residueIds && artifact.residueIds.length > 0
        ? artifact.residueIds.length
        : (artifact.residues?.length ?? 0)
      : artifact?.kind === 'ResidueTrack'
        ? artifact.residueIds && artifact.residueIds.length > 0
          ? artifact.residueIds.length
          : (artifact.values?.length ?? artifact.residues?.length ?? 0)
        : 0;

  if (
    artifact?.sourceModelId === 'esmc' &&
    sourceResidues.length > 0 &&
    sourceResidues.length === artifactLength &&
    positionIndex >= 0 &&
    positionIndex < sourceResidues.length
  ) {
    return formatSrToken(sourceResidues[positionIndex]);
  }

  const raw = (residueId ?? '').trim();
  if (raw && sourceResidues.length > 0) {
    for (const sr of sourceResidues) {
      const authCompact = `${sr.authChainId}${sr.resNum}${sr.insCode}`;
      const authColon = `${sr.authChainId}:${sr.resNum}${sr.insCode}`;
      const projCompact = `${sr.projectedChainId}${sr.resNum}${sr.insCode}`;
      const projColon = `${sr.projectedChainId}:${sr.resNum}${sr.insCode}`;
      if (
        raw === authCompact ||
        raw === authColon ||
        raw === projCompact ||
        raw === projColon
      ) {
        return formatSrToken(sr);
      }
    }
    const rawLower = raw.toLowerCase();
    for (const sr of sourceResidues) {
      const authCompact = `${sr.authChainId}${sr.resNum}${sr.insCode}`.toLowerCase();
      const authColon = `${sr.authChainId}:${sr.resNum}${sr.insCode}`.toLowerCase();
      const projCompact = `${sr.projectedChainId}${sr.resNum}${sr.insCode}`.toLowerCase();
      const projColon = `${sr.projectedChainId}:${sr.resNum}${sr.insCode}`.toLowerCase();
      if (
        rawLower === authCompact ||
        rawLower === authColon ||
        rawLower === projCompact ||
        rawLower === projColon
      ) {
        return formatSrToken(sr);
      }
    }
  }

  if (
    sourceResidues.length > 0 &&
    sourceResidues.length === artifactLength &&
    positionIndex >= 0 &&
    positionIndex < sourceResidues.length
  ) {
    return formatSrToken(sourceResidues[positionIndex]);
  }

  if (raw) return raw;
  return positionIndex >= 0 ? `A${positionIndex + 1}` : null;
}
