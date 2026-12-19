<script lang="ts">
  import { onDestroy } from 'svelte';
  import {
    ADAPTER_REGISTRY,
    LOCALFOLD_MODEL_OPTIONS,
    MPNN_CHECKPOINTS_BY_FAMILY,
    MPNN_VARIANT_OPTIONS,
    RFD4_BENCHMARK_OPTIONS,
  } from '$lib/engine/registry';
  import {
    getActiveModeSpec,
    getVisibleParamFields,
    isValidResidueSelectorToken,
  } from '$lib/engine/param-schema';
  import { STAGE_COLORS, sanitizeParamsOnModeSwitch } from '$lib/engine/graph-utils';
  import {
    NUMERIC_SPECS,
    computeUploadDigest,
    isValidSha256Hex,
    validatePdbId,
    normalizeSequencePolymerMode,
    validateSequenceText,
    validateStructureText,
    validateUniProtId,
    type NumericFieldSpec,
  } from '$lib/engine/param-validation';
  import {
    QUICK_PDB_EXAMPLES,
    fetchStructureByPdbId,
    normalizePdbId,
  } from '$lib/protein-ops/rcsb';
  import {
    QUICK_ALPHAFOLD_DB_EXAMPLES,
    fetchStructureByUniProtId,
    normalizeUniProtId,
  } from '$lib/protein-ops/alphafold-db';
  import { cropRawAllAtomStructure, parseStructureText, type ParsedStructure } from '$lib/protein-ops/pdb';
  import { isSilentProteinOnlyHetatm } from '$lib/protein-ops/hetatm-policy';
  import { resolveMotifSourceResidues, type SelectedMotifSourceResidue } from '$lib/engine/conditioning';
  import {
    ALL_ATOM_MOTIF_BENCHMARK_IDS,
    BENCHMARK_TARGETS,
    FEATURED_AME_BENCHMARK_IDS,
    FEATURED_MOTIF_BENCHMARK_IDS,
    getBenchmarkById,
    type BenchmarkTargetMeta,
  } from '$lib/engine/benchmarks';
  import AmeBenchmarkSubmenu from './AmeBenchmarkSubmenu.svelte';
  import {
    BENCHMARK_SYNC_ADAPTER_IDS,
    buildBenchmarkPdbParams,
    buildResetToBenchmarkParams,
    detectQuickPdbBenchmarkMatch,
    isBenchmarkSupportedForAdapter,
  } from '$lib/engine/benchmark-sync';
  import { MAX_DESIGNS } from '$lib/engine/work-plan';
  import {
    resolveSequenceCapMode,
    type DownstreamImpactNotice,
    type NodeFlowInfo,
  } from '$lib/engine/batch-flow';
  import InspectorHeader from './InspectorHeader.svelte';
  import CodeParamEditor from './CodeParamEditor.svelte';
  import LocalFoldWidget from './inspector/LocalFoldWidget.svelte';
  import NumericInput from './NumericInput.svelte';
  import SchemaParamFields from './SchemaParamFields.svelte';
  import SequenceEditor from './SequenceEditor.svelte';
  import {
    buildInspectorTextParamUpdate,
    resolveAutoModelLabelOnChange,
    resolveLocalFoldModelMeta,
    type UpstreamLockSummary,
  } from './node-display-helpers';
  import type {
    CanonicalArtifact,
    ConnectedInputSourceInfo,
    MsaMode,
    NodeProgressEvent,
    SequenceSet,
    StructureArtifact,
    WorkflowNode,
  } from '$lib/engine/types';

  interface Props {
    node: WorkflowNode;
    disabled?: boolean;
    embedded?: boolean;
    nodeOutput?: Record<string, CanonicalArtifact>;
    nodeState?: NodeProgressEvent;
    upstreamStructure?: StructureArtifact | null;
    upstreamSequences?: SequenceSet | null;
    upstreamLockSummary?: UpstreamLockSummary | null;
    upstreamBenchmarkId?: string | null;
    flowInfo?: NodeFlowInfo | null;
    downstreamImpacts?: DownstreamImpactNotice[];
    hasStructureInput?: boolean;
    connectedInputSources?: Record<string, ConnectedInputSourceInfo>;
    onDisconnectInputPort?: (nodeId: string, portName: string) => void;
    siblingGeneratorIds?: string[];
    onUpdate: (nodeId: string, params: Record<string, unknown>) => void;
    onUpdateLabel?: (nodeId: string, label: string) => void;
    onSelectNode?: (nodeId: string) => void;
    onSyncTaskToSiblings?: (nodeId: string) => void;
    onRunUpTo?: (nodeId: string) => void;
    onOpenStudio?: () => void;
    onNotify?: (message: string, tone?: 'ok' | 'error') => void;
    scriptTrustScope?: 'untrusted' | 'session' | 'device';
    onTrustLocalScriptEdit?: (nodeId: string, code: string) => void;
    onOpenScriptReview?: (nodeId: string) => void;
  }

  let {
    node,
    disabled = false,
    embedded = false,
    nodeOutput = undefined,
    nodeState = undefined,
    upstreamStructure = null,
    upstreamSequences = null,
    upstreamLockSummary = null,
    upstreamBenchmarkId = null,
    flowInfo = null,
    downstreamImpacts = [],
    hasStructureInput = false,
    connectedInputSources = undefined,
    onDisconnectInputPort = undefined,
    siblingGeneratorIds = [],
    onUpdate,
    onUpdateLabel = undefined,
    onSelectNode = undefined,
    onSyncTaskToSiblings = undefined,
    onRunUpTo = undefined,
    onOpenStudio = undefined,
    onNotify = undefined,
    scriptTrustScope = 'untrusted',
    onTrustLocalScriptEdit = undefined,
    onOpenScriptReview = undefined,
  }: Props = $props();

  const NUM_DESIGNS_SPEC: NumericFieldSpec = {
    min: 1,
    max: MAX_DESIGNS,
    step: 1,
    integer: true,
    defaultValue: 1,
  };
  const MAX_TOTAL_FOLDS_SPEC: NumericFieldSpec = {
    min: 1,
    max: 64,
    step: 1,
    integer: true,
    defaultValue: 16,
  };

  function getStructureBackboneCount(struct: StructureArtifact | null | undefined): number {
    if (!struct) return 0;
    const raw = struct as StructureArtifact & {
      collection?: { items?: unknown[]; members?: unknown[]; collectionKind?: string };
      structureCollection?: { items?: unknown[]; members?: unknown[]; collectionKind?: string };
      collectionKind?: string;
    };
    const items =
      raw.collection?.items ??
      raw.collection?.members ??
      raw.structureCollection?.items ??
      raw.structureCollection?.members;
    if (Array.isArray(items) && items.length > 0) {
      return items.length;
    }
    const repTotal = struct.representativeSelection?.totalMembers;
    const colKind = raw.collection?.collectionKind ?? raw.structureCollection?.collectionKind ?? raw.collectionKind;
    if (
      colKind === 'multi-design' &&
      typeof repTotal === 'number' &&
      Number.isFinite(repTotal) &&
      repTotal > 1
    ) {
      return Math.round(repTotal);
    }
    return 1;
  }

  function countDistinctBackbonesFromItems(
    items: readonly { sourceStructureId?: string; designKey?: string }[] | undefined,
  ): number {
    if (!items || items.length === 0) return 0;
    const keys = new Set<string>();
    for (const item of items) {
      const k = (item.designKey ?? item.sourceStructureId ?? '').trim();
      if (k) keys.add(k);
    }
    return keys.size;
  }

  let upstreamBackboneCount = $derived.by((): number => {
    const fromStruct = getStructureBackboneCount(upstreamStructure);
    if (fromStruct > 1) return fromStruct;
    const seqOut = nodeOutput?.sequences?.kind === 'SequenceSet' ? nodeOutput.sequences : null;
    if (seqOut) {
      const fromSeqOut = countDistinctBackbonesFromItems(
        seqOut.candidates as Array<{ sourceStructureId?: string; designKey?: string }>,
      );
      if (fromSeqOut > 1) return fromSeqOut;
    }
    return fromStruct;
  });

  let lfMultiDesignInfo = $derived.by((): { backboneCount: number; sequenceCount: number | null } | null => {
    if (node.adapterId !== 'localfold-af2') return null;
    if (upstreamSequences && upstreamSequences.candidates.length > 0) {
      const nBackbones = countDistinctBackbonesFromItems(
        upstreamSequences.candidates as Array<{ sourceStructureId?: string; designKey?: string }>,
      );
      if (nBackbones > 1) {
        return { backboneCount: nBackbones, sequenceCount: upstreamSequences.candidates.length };
      }
    }
    const foldOut = nodeOutput?.folds?.kind === 'FoldedStructure' ? nodeOutput.folds : null;
    if (foldOut && foldOut.folds.length > 0) {
      const nBackbones = countDistinctBackbonesFromItems(
        foldOut.folds as Array<{ sourceStructureId?: string; designKey?: string }>,
      );
      if (nBackbones > 1) {
        return { backboneCount: nBackbones, sequenceCount: null };
      }
    }
    const fromStruct = getStructureBackboneCount(upstreamStructure);
    if (fromStruct > 1) {
      return { backboneCount: fromStruct, sequenceCount: null };
    }
    return null;
  });

  let liveStructure = $derived<StructureArtifact | null>(
    nodeOutput?.structure?.kind === 'StructureArtifact' ? nodeOutput.structure : null,
  );

  let manifest = $derived(ADAPTER_REGISTRY[node.adapterId]);
  let stageColor = $derived(STAGE_COLORS[manifest?.stage ?? 'source'] ?? '#64748b');
  let inferredTemplateChain = $derived(
    (upstreamStructure?.chainIds?.[0] || 'A').toUpperCase(),
  );
  const rfd4PresetOptions =
    ADAPTER_REGISTRY['rfd4-proteina'].paramSchema?.find((f) => f.key === 'presetId')?.options ?? [];

  // Lightweight cache for parsed upstream template structure so typing motif/hotspot tokens
  // never re-parses large mmCIF/PDB texts on every keystroke.
  let cachedTemplateKey = '';
  let cachedParsedTemplate: ParsedStructure | null = null;
  function getParsedUpstreamTemplate(struct: StructureArtifact | null): ParsedStructure | null {
    if (!struct) return null;
    const raw = struct.cifText || struct.pdbText || '';
    if (!raw.trim()) return null;
    const key = `${struct.id}:${raw.length}`;
    if (key === cachedTemplateKey) return cachedParsedTemplate;
    try {
      cachedParsedTemplate = parseStructureText(raw);
      cachedTemplateKey = key;
    } catch {
      cachedParsedTemplate = null;
      cachedTemplateKey = key;
    }
    return cachedParsedTemplate;
  }

  function formatResidueId(r: SelectedMotifSourceResidue): string {
    return `${r.authChainId}${r.resNum}${r.insCode || ''}`;
  }

  function summarizeSourceResidues(list: SelectedMotifSourceResidue[]): string {
    if (list.length === 0) return '';
    if (list.length <= 5) {
      return list.map(formatResidueId).join(', ');
    }
    const first = formatResidueId(list[0]);
    const second = formatResidueId(list[1]);
    const last = formatResidueId(list[list.length - 1]);
    return `${first}, ${second}, … ${last}`;
  }

  let conditioningSourceSummary = $derived.by((): {
    active: boolean;
    kindLabel: string;
    count: number;
    preview: string;
    hasTemplate: boolean;
  } | null => {
    const p = node.params ?? {};
    let mode = '';
    if (node.adapterId === 'rfd4-proteina') {
      mode = String(p.mode ?? 'unconditional');
    } else if (node.adapterId === 'genie3') {
      mode = String(p.taskMode ?? 'unconditional');
    } else {
      return null;
    }
    if (mode !== 'motif' && mode !== 'binder') return null;

    let spec = '';
    let kindLabel = 'motif';
    if (mode === 'motif') {
      spec = String(p.motifSpan ?? '').trim() || String(p.contig ?? '').trim();
      kindLabel = 'motif';
    } else {
      const hot = String(p.hotspots ?? '').trim();
      if (hot) {
        spec = hot;
        kindLabel = 'hotspot';
      } else {
        const contig = String(p.contig ?? '').trim();
        const beforeBreak = contig.includes('/0') ? contig.split('/0')[0].trim() : '';
        spec = beforeBreak;
        kindLabel = 'target';
      }
    }
    if (!spec) return null;

    const parsed = getParsedUpstreamTemplate(upstreamStructure);
    if (!parsed || parsed.nResidues === 0) {
      return { active: true, kindLabel, count: 0, preview: '', hasTemplate: false };
    }
    const resolved = resolveMotifSourceResidues(parsed, spec);
    return {
      active: true,
      kindLabel,
      count: resolved.length,
      preview: summarizeSourceResidues(resolved),
      hasTemplate: true,
    };
  });

  let selectedLocalFoldMeta = $derived.by(() => {
    if (node.adapterId !== 'localfold-af2') return null;
    return resolveLocalFoldModelMeta(node.params);
  });

  let rfd4NeedsEncoder = $derived.by((): boolean => {
    if (node.adapterId !== 'rfd4-proteina') return false;
    const mode = String(node.params?.mode ?? 'unconditional');
    return (
      mode === 'partial' ||
      mode === 'inverse-folding' ||
      (mode === 'preset' &&
        Boolean(
          RFD4_BENCHMARK_OPTIONS.find((o) => o.id === String(node.params?.presetId ?? ''))
            ?.needsEncoder,
        ))
    );
  });

  // Provenance pill & 1-click reset for benchmark-seeded downstream generators (`WF-04`, `WF-06`)
  let benchmarkSyncInfo = $derived.by((): {
    benchId: string;
    benchLabel: string;
    state: 'synced' | 'edited';
    canReset: boolean;
  } | null => {
    if (!BENCHMARK_SYNC_ADAPTER_IDS.has(node.adapterId)) return null;
    const upstreamBench = upstreamBenchmarkId ? getBenchmarkById(upstreamBenchmarkId) : undefined;
    const applicableUpstream =
      upstreamBench && isBenchmarkSupportedForAdapter(node.adapterId, upstreamBench)
        ? upstreamBench
        : undefined;
    const seededId = String(
      node.params.autoSeededBenchmarkId ?? node.params.autoSeededFromBenchmark ?? '',
    ).trim();
    const seededBench = seededId ? getBenchmarkById(seededId) : undefined;
    const userLocked = Boolean(node.params.userEditedTask);
    const userEditedLen = Boolean(node.params.userEditedLength);
    if (applicableUpstream) {
      const isSynced = !userLocked && seededId === applicableUpstream.id;
      return {
        benchId: applicableUpstream.id,
        benchLabel: applicableUpstream.shortLabel || applicableUpstream.name,
        state: isSynced ? 'synced' : 'edited',
        canReset: !isSynced || userEditedLen,
      };
    }
    if (seededBench) {
      return {
        benchId: seededBench.id,
        benchLabel: seededBench.shortLabel || seededBench.name,
        state: userLocked ? 'edited' : 'synced',
        canReset: false,
      };
    }
    return null;
  });

  function handleResetToBenchmark() {
    if (!BENCHMARK_SYNC_ADAPTER_IDS.has(node.adapterId)) return;
    onUpdate(node.id, buildResetToBenchmarkParams(node.adapterId, node.params));
  }

  let titleDraft = $state('');
  $effect(() => {
    void node.id;
    titleDraft = node.label ?? '';
  });

  // Debounced textarea drafts for large `pdbText`, `templatePdbText`, `sequence`, and `msaA3mText` inputs (200 ms)
  let pdbTextDraft = $state('');
  let templatePdbTextDraft = $state('');
  let sequenceDraft = $state('');
  let msaA3mDraft = $state('');
  let pendingTextCommit: {
    timer: ReturnType<typeof setTimeout>;
    nodeId: string;
    key: 'pdbText' | 'templatePdbText' | 'sequence' | 'msaA3mText';
    value: string;
    baseParams: Record<string, unknown>;
  } | null = null;

  function buildTextParamUpdate(
    baseParams: Record<string, unknown>,
    key: 'pdbText' | 'templatePdbText' | 'sequence' | 'msaA3mText',
    value: string,
  ): Record<string, unknown> {
    return buildInspectorTextParamUpdate(baseParams, key, value);
  }

  function flushPendingTextCommit(): { nodeId: string; params: Record<string, unknown> } | null {
    if (!pendingTextCommit) return null;
    const pending = pendingTextCommit;
    clearTimeout(pending.timer);
    pendingTextCommit = null;
    const nextParams = buildTextParamUpdate(pending.baseParams, pending.key, pending.value);
    onUpdate(pending.nodeId, nextParams);
    return { nodeId: pending.nodeId, params: nextParams };
  }

  function scheduleTextParam(
    key: 'pdbText' | 'templatePdbText' | 'sequence' | 'msaA3mText',
    value: string,
  ) {
    if (key === 'pdbText') {
      pdbTextDraft = value;
      patchPdbStatus(node.id, { error: null, summary: null });
    } else if (key === 'templatePdbText') {
      templatePdbTextDraft = value;
      patchTemplateStatus(node.id, { error: null, summary: null });
    } else if (key === 'sequence') {
      sequenceDraft = value;
    } else {
      msaA3mDraft = value;
    }
    const targetNodeId = node.id;
    let baseParams = { ...node.params };
    if (pendingTextCommit) {
      if (pendingTextCommit.nodeId !== targetNodeId || pendingTextCommit.key !== key) {
        const flushed = flushPendingTextCommit();
        if (flushed && flushed.nodeId === targetNodeId) {
          baseParams = { ...flushed.params };
        }
      } else {
        clearTimeout(pendingTextCommit.timer);
        pendingTextCommit = null;
      }
    }
    // Commit normal-sized sequence edits immediately so canvas badges & Workflow check stay in lockstep
    if (key === 'sequence' && value.length <= 8000) {
      onUpdate(targetNodeId, { ...baseParams, [key]: value });
      return;
    }
    if (key === 'pdbText' && value.length <= 8000) {
      if (
        !value.trim() &&
        !baseParams.missingUpload &&
        isAutoPdbLabel(node.label, String(baseParams.filename ?? ''))
      ) {
        onUpdateLabel?.(targetNodeId, 'PDB Input');
      }
      onUpdate(targetNodeId, buildTextParamUpdate(baseParams, key, value));
      return;
    }
    if (key === 'templatePdbText' && value.length <= 8000) {
      onUpdate(targetNodeId, buildTextParamUpdate(baseParams, key, value));
      return;
    }
    const timer = setTimeout(() => {
      if (pendingTextCommit?.timer === timer) {
        pendingTextCommit = null;
      }
      onUpdate(targetNodeId, buildTextParamUpdate(baseParams, key, value));
    }, 200);
    pendingTextCommit = { timer, nodeId: targetNodeId, key, value, baseParams };
  }

  $effect(() => {
    const id = node.id;
    const extPdb = String(node.params.pdbText ?? '');
    const extTplPdb = String(node.params.templatePdbText ?? '');
    const extSeq = String(node.params.sequence ?? '');
    const extA3m = String(node.params.msaA3mText ?? '');
    if (!pendingTextCommit || pendingTextCommit.nodeId !== id || pendingTextCommit.key !== 'pdbText') {
      pdbTextDraft = extPdb;
    }
    if (
      !pendingTextCommit ||
      pendingTextCommit.nodeId !== id ||
      pendingTextCommit.key !== 'templatePdbText'
    ) {
      templatePdbTextDraft = extTplPdb;
    }
    if (!pendingTextCommit || pendingTextCommit.nodeId !== id || pendingTextCommit.key !== 'sequence') {
      sequenceDraft = extSeq;
    }
    if (!pendingTextCommit || pendingTextCommit.nodeId !== id || pendingTextCommit.key !== 'msaA3mText') {
      msaA3mDraft = extA3m;
    }
  });

  onDestroy(() => {
    flushPendingTextCommit();
  });

  function formatLocalFoldMsaBadge(modeRaw: unknown): string {
    const mode = String(modeRaw ?? 'single') as MsaMode;
    if (mode === 'mmseqs2') return 'MMseqs2 MSA';
    if (mode === 'target-only') return 'Target-only MSA';
    if (mode === 'a3m') return 'Custom .a3m MSA';
    return 'Single-sequence (no MSA)';
  }

  async function handleA3mFileUpload(ev: Event) {
    const input = ev.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    const flushed = flushPendingTextCommit();
    const targetNodeId = node.id;
    const baseParams =
      flushed && flushed.nodeId === targetNodeId ? { ...flushed.params } : { ...node.params };
    try {
      const text = await file.text();
      msaA3mDraft = text;
      onUpdate(targetNodeId, { ...baseParams, msaMode: 'a3m', msaA3mText: text });
    } finally {
      input.value = '';
    }
  }

  function isAutoPdbLabel(label: string | undefined, prevFilename?: string): boolean {
    const raw = (label ?? '').trim();
    if (!raw) return true;
    if (
      raw === 'PDB Input' ||
      raw === 'AlphaFold DB' ||
      raw === 'Load Structure (PDB / mmCIF)' ||
      raw === 'Demo 3-Helix (53 aa)' ||
      /^PDB:\s/i.test(raw) ||
      /^RCSB\s+[A-Z0-9]{4}$/i.test(raw) ||
      /^AFDB(?::|\s)/i.test(raw) ||
      /^Custom:\s/i.test(raw)
    ) {
      return true;
    }
    if (prevFilename && raw === prevFilename.trim()) return true;
    return false;
  }

  let activeModelBadge = $derived.by((): string => {
    const p = node.params ?? {};
    switch (node.adapterId) {
      case 'localfold-af2':
        return `${selectedLocalFoldMeta?.label ?? LOCALFOLD_MODEL_OPTIONS[0].label} · ${formatLocalFoldMsaBadge(selectedLocalFoldMeta?.family === 'esmfold2' ? 'single' : p.msaMode)}`;
      case 'rfd4-proteina':
        return rfd4NeedsEncoder
          ? 'RFD4-Proteina · Conditioned + structure encoder'
          : 'RFD4-Proteina · All-atom co-design';
      case 'genie3':
        return 'Genie 3 · Backbone diffusion';
      case 'web-protein-mpnn': {
        const famMeta =
          MPNN_VARIANT_OPTIONS.find((v) => v.family === p.family) ?? MPNN_VARIANT_OPTIONS[0];
        const ckpt = String(p.modelName ?? 'v_48_020');
        return `${famMeta.label} · ${ckpt}`;
      }
      case 'designability-scorer':
        return 'Kabsch alignment · scRMSD / scTM';
      case 'pdb-input':
        return 'PDB / mmCIF structure input';
      case 'sequence-input':
        return 'FASTA sequence input';
      default: {
        const activeMode = getActiveModeSpec(manifest, p);
        return activeMode
          ? `${manifest?.shortName ?? node.adapterId} · ${activeMode.label}`
          : (manifest?.shortName ?? node.adapterId);
      }
    }
  });

  function setParam(key: string, value: unknown) {
    const flushed = flushPendingTextCommit();
    const baseParams = flushed && flushed.nodeId === node.id ? flushed.params : node.params;
    const next: Record<string, unknown> = { ...baseParams, [key]: value };
    if (BENCHMARK_SYNC_ADAPTER_IDS.has(node.adapterId)) {
      if (key === 'length') {
        next.userEditedLength = true;
      }
      if (
        [
          'mode',
          'taskMode',
          'contig',
          'lockChain',
          'hotspots',
          'motifSpan',
          'motifAtoms',
          'motifSelection',
          'motifRange',
          'unindex',
          'fixedAtoms',
          'target',
          'ligand',
          'hbondDonor',
          'hbondAcceptor',
          'unfixedSequence',
          'unindexedMotif',
          'hbondMode',
          'hbondSelection',
          'hbondDonorSelection',
          'hbondAcceptorSelection',
          'cathCode',
          'customSpecYaml',
          'presetId',
        ].includes(key)
      ) {
        next.userEditedTask = true;
      }
    }
    if (node.adapterId === 'antifold-esmif1' && key === 'variant') {
      const nextLabel = resolveAutoModelLabelOnChange(
        'antifold-esmif1',
        node.label,
        String(value ?? ''),
      );
      if (nextLabel) {
        onUpdateLabel?.(node.id, nextLabel);
      }
    }
    onUpdate(node.id, next);
  }

  /**
   * Update ONLY numeric binder length token(s) after `/0`, leaving internal target linker
   * spans before `/0` untouched (e.g. `A1-50,5-5,A60-120,/0,70-70` -> `A1-50,5-5,A60-120,/0,90-90`).
   */
  function updateBinderLengthInContig(
    prevContig: string,
    newLen: number,
    clearBareLength: boolean,
  ): string {
    const trimmed = prevContig.trim();
    if (!trimmed) return '';
    if (trimmed.includes('/0')) {
      const tokens = trimmed.split(/[,\s]+/).filter(Boolean);
      const breakIdx = tokens.lastIndexOf('/0');
      if (breakIdx >= 0) {
        return tokens
          .map((tok, idx) =>
            idx > breakIdx && /^\d+(?:-\d+)?$/.test(tok) ? `${newLen}-${newLen}` : tok,
          )
          .join(',');
      }
      const slashIdx = trimmed.lastIndexOf('/0');
      const before = trimmed.slice(0, slashIdx + 2);
      const afterTokens = trimmed
        .slice(slashIdx + 2)
        .split(/[,\s]+/)
        .filter(Boolean)
        .map((tok) => (/^\d+(?:-\d+)?$/.test(tok) ? `${newLen}-${newLen}` : tok));
      return afterTokens.length > 0 ? `${before},${afterTokens.join(',')}` : trimmed;
    }
    if (clearBareLength && /^\d+(?:-\d+)?$/.test(trimmed)) {
      return '';
    }
    return trimmed;
  }

  function parseResidueTokens(raw: unknown): string[] {
    return String(raw ?? '')
      .split(/[,\s]+/)
      .map((s) => s.trim())
      .filter(Boolean);
  }

  function removeResidueTokenAt(key: string, idx: number) {
    const tokens = parseResidueTokens(node.params[key]);
    tokens.splice(idx, 1);
    setParam(key, tokens.join(', '));
  }

  // Per-node PDB fetch & upload status so two `pdb-input` nodes never bleed busy/error/summary state
  interface PdbNodeStatus {
    busy: boolean;
    error: string | null;
    summary: string | null;
  }
  let pdbFetchStateByNode = $state<Record<string, PdbNodeStatus>>({});
  let curPdbStatus = $derived<PdbNodeStatus>(
    pdbFetchStateByNode[node.id] ?? { busy: false, error: null, summary: null },
  );

  function patchPdbStatus(targetNodeId: string, patch: Partial<PdbNodeStatus>) {
    const prev = pdbFetchStateByNode[targetNodeId] ?? { busy: false, error: null, summary: null };
    pdbFetchStateByNode = {
      ...pdbFetchStateByNode,
      [targetNodeId]: { ...prev, ...patch },
    };
  }

  async function handleFetchPdbId(overrideId?: string, benchmarkIdOverride?: string) {
    const rawId = overrideId ?? String(node.params.pdbId ?? '');
    const normId = normalizePdbId(rawId);
    const check = validatePdbId(normId);
    const targetNodeId = node.id;
    if (check.status === 'error') {
      patchPdbStatus(targetNodeId, { error: check.message ?? 'Invalid PDB ID' });
      return;
    }
    const baseParams = { ...node.params };
    const prevNormId = normalizePdbId(String(baseParams.pdbId ?? ''));
    const shouldClearCrop = overrideId !== undefined || normId !== prevNormId;
    const prevLabel = node.label;
    const prevFilename = String(baseParams.filename ?? '');
    const nextBenchId =
      benchmarkIdOverride !== undefined
        ? benchmarkIdOverride
        : overrideId
          ? ''
          : String(baseParams.benchmarkId ?? '');
    patchPdbStatus(targetNodeId, { busy: true, error: null, summary: null });
    try {
      const res = await fetchStructureByPdbId(normId);
      if (isAutoPdbLabel(prevLabel, prevFilename)) {
        const quickEx = QUICK_PDB_EXAMPLES.find((ex) => ex.id === res.pdbId);
        onUpdateLabel?.(
          targetNodeId,
          quickEx ? `PDB: ${quickEx.name} (${res.pdbId})` : `RCSB ${res.pdbId}`,
        );
      }
      onUpdate(targetNodeId, {
        ...baseParams,
        mode: 'pdb-id',
        pdbId: res.pdbId,
        fetchedPdbId: res.pdbId,
        filename: res.filename,
        pdbText: res.text,
        benchmarkId: nextBenchId,
        ...(shouldClearCrop ? { cropSegments: '' } : {}),
      });
      const extras = [
        res.ligandNames.length > 0 ? `ligands: ${res.ligandNames.join(', ')}` : '',
        res.nucleicAcidChains.length > 0 ? `NA chains: ${res.nucleicAcidChains.join(', ')}` : '',
      ].filter(Boolean);
      patchPdbStatus(targetNodeId, {
        summary:
          `Loaded ${res.filename} · ${res.nResidues} aa · ${res.chainCount} chain${res.chainCount === 1 ? '' : 's'}` +
          (extras.length > 0 ? ` · ${extras.join(' · ')}` : ''),
      });
    } catch (err) {
      patchPdbStatus(targetNodeId, {
        error: err instanceof Error ? err.message : String(err),
      });
    } finally {
      patchPdbStatus(targetNodeId, { busy: false });
    }
  }

  async function handleFetchUniProtId(overrideId?: string) {
    const rawId = overrideId ?? String(node.params.uniprotId ?? '');
    const normId = normalizeUniProtId(rawId);
    const check = validateUniProtId(normId);
    const targetNodeId = node.id;
    if (check.status === 'error') {
      patchPdbStatus(targetNodeId, { error: check.message ?? 'Invalid UniProt accession' });
      return;
    }
    const baseParams = { ...node.params };
    const prevNormId = normalizeUniProtId(String(baseParams.uniprotId ?? ''));
    const shouldClearCrop = overrideId !== undefined || normId !== prevNormId;
    const prevLabel = node.label;
    const prevFilename = String(baseParams.filename ?? '');
    patchPdbStatus(targetNodeId, { busy: true, error: null, summary: null });
    try {
      const res = await fetchStructureByUniProtId(normId);
      if (isAutoPdbLabel(prevLabel, prevFilename)) {
        const quickEx = QUICK_ALPHAFOLD_DB_EXAMPLES.find((ex) => ex.id === res.uniprotId);
        const displayName = quickEx?.name || res.gene;
        onUpdateLabel?.(
          targetNodeId,
          displayName ? `AFDB: ${displayName} (${res.uniprotId})` : `AFDB ${res.uniprotId}`,
        );
      }
      onUpdate(targetNodeId, {
        ...baseParams,
        mode: 'alphafold-db',
        uniprotId: res.uniprotId,
        fetchedUniProtId: res.uniprotId,
        fetchedPdbId: '',
        benchmarkId: '',
        filename: res.filename,
        pdbText: res.text,
        ...(shouldClearCrop ? { cropSegments: '' } : {}),
      });
      const extras = [
        res.meanPlddt !== undefined ? `pLDDT ${res.meanPlddt.toFixed(1)}` : '',
        res.gene ? res.gene : '',
        res.organism ? res.organism : '',
      ].filter(Boolean);
      patchPdbStatus(targetNodeId, {
        summary:
          `Loaded ${res.entryId}${res.version ? ` v${res.version}` : ''} · ${res.nResidues} aa` +
          (extras.length > 0 ? ` · ${extras.join(' · ')}` : ''),
      });
    } catch (err) {
      patchPdbStatus(targetNodeId, {
        error: err instanceof Error ? err.message : String(err),
      });
    } finally {
      patchPdbStatus(targetNodeId, { busy: false });
    }
  }

  function clearMissingUploadExpectation() {
    flushPendingTextCommit();
    const next: Record<string, unknown> = { ...node.params };
    next.missingUpload = false;
    delete next.expectedPdbSha256;
    delete next.expectedFilename;
    delete next.missingUploadFilename;
    delete next.missingUploadSha256;
    patchPdbStatus(node.id, { error: null, summary: 'Cleared expected upload digest.' });
    onUpdate(node.id, next);
  }

  interface TemplateUploadStatus {
    error: string | null;
    summary: string | null;
  }
  let templateStatusByNode = $state<Record<string, TemplateUploadStatus>>({});
  let curTemplateStatus = $derived<TemplateUploadStatus>(
    templateStatusByNode[node.id] ?? { error: null, summary: null },
  );

  function patchTemplateStatus(targetNodeId: string, patch: Partial<TemplateUploadStatus>) {
    const prev = templateStatusByNode[targetNodeId] ?? { error: null, summary: null };
    templateStatusByNode = {
      ...templateStatusByNode,
      [targetNodeId]: { ...prev, ...patch },
    };
  }

  function clearTemplateMissingExpectation() {
    const flushed = flushPendingTextCommit();
    const targetNodeId = node.id;
    const baseParams =
      flushed && flushed.nodeId === targetNodeId ? flushed.params : node.params;
    const next: Record<string, unknown> = { ...baseParams };
    delete next.missingTemplateUpload;
    delete next.expectedTemplateSha256;
    delete next.expectedTemplateFilename;
    if (!String(next.templatePdbText ?? '').trim()) {
      delete next.templatePdbText;
      delete next.templateFilename;
    }
    patchTemplateStatus(targetNodeId, { error: null, summary: 'Cleared expected template digest.' });
    onUpdate(targetNodeId, next);
  }

  function clearInlineTemplate() {
    const flushed = flushPendingTextCommit();
    const targetNodeId = node.id;
    const baseParams =
      flushed && flushed.nodeId === targetNodeId ? flushed.params : node.params;
    const next: Record<string, unknown> = { ...baseParams };
    delete next.templatePdbText;
    delete next.templateFilename;
    delete next.missingTemplateUpload;
    delete next.expectedTemplateSha256;
    delete next.expectedTemplateFilename;
    templatePdbTextDraft = '';
    patchTemplateStatus(targetNodeId, { error: null, summary: null });
    onUpdate(targetNodeId, next);
  }

  async function handleTemplateFileUpload(ev: Event) {
    const input = ev.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    const flushed = flushPendingTextCommit();
    const targetNodeId = node.id;
    const baseParams =
      flushed && flushed.nodeId === targetNodeId ? { ...flushed.params } : { ...node.params };
    const expectedShaRaw = String(baseParams.expectedTemplateSha256 ?? '')
      .trim()
      .toLowerCase();
    try {
      const text = await file.text();
      const nextParams: Record<string, unknown> = {
        ...baseParams,
        templateFilename: file.name,
        templatePdbText: text,
      };
      if (expectedShaRaw && isValidSha256Hex(expectedShaRaw)) {
        const actualSha = computeUploadDigest(text);
        if (actualSha === expectedShaRaw) {
          delete nextParams.missingTemplateUpload;
          delete nextParams.expectedTemplateSha256;
          delete nextParams.expectedTemplateFilename;
          patchTemplateStatus(targetNodeId, {
            error: null,
            summary: `Verified ${file.name} (SHA-256 ${actualSha.slice(0, 12)}…)`,
          });
        } else {
          nextParams.missingTemplateUpload = true;
          patchTemplateStatus(targetNodeId, {
            error: `Digest mismatch: uploaded ${file.name} (${actualSha.slice(0, 12)}…) does not match expected ${expectedShaRaw.slice(0, 12)}…. Re-upload the matching file or click Clear expectation.`,
            summary: null,
          });
        }
      } else {
        delete nextParams.missingTemplateUpload;
        delete nextParams.expectedTemplateSha256;
        delete nextParams.expectedTemplateFilename;
        patchTemplateStatus(targetNodeId, { error: null, summary: `Loaded ${file.name}` });
      }
      templatePdbTextDraft = text;
      onUpdate(targetNodeId, nextParams);
    } finally {
      input.value = '';
    }
  }

  async function handleFileUpload(ev: Event) {
    const input = ev.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    const flushed = flushPendingTextCommit();
    const targetNodeId = node.id;
    const baseParams =
      flushed && flushed.nodeId === targetNodeId ? { ...flushed.params } : { ...node.params };
    const prevLabel = node.label;
    const prevFilename = String(baseParams.filename ?? '');
    const expectedShaRaw = String(
      baseParams.expectedPdbSha256 ?? baseParams.missingUploadSha256 ?? '',
    )
      .trim()
      .toLowerCase();
    try {
      const text = await file.text();
      if (isAutoPdbLabel(prevLabel, prevFilename)) {
        onUpdateLabel?.(targetNodeId, `PDB: ${file.name}`);
      }
      const nextParams: Record<string, unknown> = {
        ...baseParams,
        mode: 'custom',
        filename: file.name,
        pdbText: text,
        cropSegments: '',
        benchmarkId: '',
      };
      if (expectedShaRaw && isValidSha256Hex(expectedShaRaw)) {
        const actualSha = computeUploadDigest(text);
        if (actualSha === expectedShaRaw) {
          nextParams.missingUpload = false;
          delete nextParams.expectedPdbSha256;
          delete nextParams.expectedFilename;
          delete nextParams.missingUploadFilename;
          delete nextParams.missingUploadSha256;
          patchPdbStatus(targetNodeId, {
            error: null,
            summary: `Verified ${file.name} (SHA-256 ${actualSha.slice(0, 12)}…)`,
          });
        } else {
          nextParams.missingUpload = true;
          patchPdbStatus(targetNodeId, {
            error: `Digest mismatch: uploaded ${file.name} (${actualSha.slice(0, 12)}…) does not match expected ${expectedShaRaw.slice(0, 12)}…. Re-upload the matching file or click Clear expectation.`,
            summary: null,
          });
        }
      } else {
        nextParams.missingUpload = false;
        delete nextParams.expectedPdbSha256;
        delete nextParams.expectedFilename;
        delete nextParams.missingUploadFilename;
        delete nextParams.missingUploadSha256;
        patchPdbStatus(targetNodeId, { error: null, summary: `Loaded ${file.name}` });
      }
      pdbTextDraft = text;
      onUpdate(targetNodeId, nextParams);
    } finally {
      input.value = '';
    }
  }
</script>

<div class="inspector" class:embedded>
  <InspectorHeader
    nodeId={node.id}
    {stageColor}
    {titleDraft}
    placeholder={manifest?.shortName || node.adapterId}
    displayTitle={node.label || manifest?.displayName || node.adapterId}
    {activeModelBadge}
    {disabled}
    host={embedded ? 'studio' : 'sidebar'}
    onTitleDraftChange={(next) => (titleDraft = next)}
    {onUpdateLabel}
    onFlushTextCommit={flushPendingTextCommit}
    {onOpenStudio}
    {onRunUpTo}
  />

  <!-- Primary Scientific Parameters -->
  <div class="fields">
    {#if node.adapterId === 'pdb-input'}
      <label class="wide">
        Source
        <select
          {disabled}
          value={String(node.params.mode ?? 'demo-bundle')}
          onchange={(e) => {
            flushPendingTextCommit();
            const prevMode = String(node.params.mode ?? 'demo-bundle');
            const nextMode = e.currentTarget.value;
            patchPdbStatus(node.id, { error: null, summary: null });
            const rawFn = String(node.params.filename ?? '').trim();
            const customFn = rawFn && rawFn !== 'demo_3helix_53aa.pdb' ? rawFn : '';
            if (isAutoPdbLabel(node.label, rawFn)) {
              if (nextMode === 'demo-bundle') {
                onUpdateLabel?.(node.id, 'PDB Input');
              } else if (nextMode === 'pdb-id') {
                const norm = normalizePdbId(String(node.params.pdbId ?? ''));
                onUpdateLabel?.(
                  node.id,
                  validatePdbId(norm).status === 'ok' ? `RCSB ${norm}` : 'PDB Input',
                );
              } else if (nextMode === 'alphafold-db') {
                const norm = normalizeUniProtId(String(node.params.uniprotId ?? ''));
                const quickEx = QUICK_ALPHAFOLD_DB_EXAMPLES.find((ex) => ex.id === norm);
                onUpdateLabel?.(
                  node.id,
                  validateUniProtId(norm).status === 'ok'
                    ? quickEx
                      ? `AFDB: ${quickEx.name} (${norm})`
                      : `AFDB ${norm}`
                    : 'AlphaFold DB',
                );
              } else if (nextMode === 'custom') {
                const keepFn = prevMode === 'custom' && Boolean(customFn);
                onUpdateLabel?.(node.id, keepFn ? `PDB: ${customFn}` : 'PDB Input');
              }
            }
            const nextParams: Record<string, unknown> = {
              ...node.params,
              mode: nextMode,
            };
            if (nextMode === 'demo-bundle') {
              nextParams.filename = 'demo_3helix_53aa.pdb';
              nextParams.pdbText = '';
              nextParams.fetchedPdbId = '';
              nextParams.fetchedUniProtId = '';
              nextParams.benchmarkId = '';
              nextParams.cropSegments = '';
              nextParams.missingUpload = false;
              pdbTextDraft = '';
            } else if (nextMode === 'pdb-id') {
              if (prevMode !== 'pdb-id') {
                nextParams.filename = '';
                nextParams.pdbText = '';
                nextParams.fetchedPdbId = '';
                nextParams.fetchedUniProtId = '';
                nextParams.benchmarkId = '';
                nextParams.cropSegments = '';
                nextParams.missingUpload = false;
                pdbTextDraft = '';
              }
            } else if (nextMode === 'alphafold-db') {
              if (prevMode !== 'alphafold-db') {
                nextParams.filename = '';
                nextParams.pdbText = '';
                nextParams.fetchedPdbId = '';
                nextParams.fetchedUniProtId = '';
                nextParams.benchmarkId = '';
                nextParams.cropSegments = '';
                nextParams.missingUpload = false;
                pdbTextDraft = '';
              }
            } else if (nextMode === 'custom') {
              if (prevMode !== 'custom') {
                nextParams.filename = '';
                nextParams.fetchedPdbId = '';
                nextParams.fetchedUniProtId = '';
                nextParams.benchmarkId = '';
                nextParams.cropSegments = '';
                if (prevMode === 'pdb-id' || prevMode === 'alphafold-db') {
                  nextParams.pdbText = '';
                  pdbTextDraft = '';
                }
              } else if (rawFn === 'demo_3helix_53aa.pdb') {
                nextParams.filename = '';
              }
            }
            onUpdate(node.id, nextParams);
          }}
        >
          <option value="demo-bundle">Built-in 53 aa 3-helix bundle demo</option>
          <option value="pdb-id">Fetch from RCSB PDB ID (e.g. 1PRW, 5O45)</option>
          <option value="alphafold-db">Fetch from AlphaFold DB (UniProt ID, e.g. P69905)</option>
          <option value="custom">Upload or paste PDB / mmCIF</option>
        </select>
      </label>

      {#if node.params.mode === 'pdb-id'}
        {@const pdbIdVal = String(node.params.pdbId ?? '')}
        {@const pdbIdCheck = validatePdbId(pdbIdVal)}
        {@const activeBenchId = String(node.params.benchmarkId ?? '').trim()}
        {@const quickBenchMatch = !activeBenchId
          ? detectQuickPdbBenchmarkMatch(normalizePdbId(pdbIdVal))
          : null}
        {@const isAutoFetching = nodeState?.status === 'loading'}
        {@const isBusy = curPdbStatus.busy || isAutoFetching}
        {@const isAlreadyLoaded =
          pdbIdCheck.status === 'ok' &&
          (Boolean(liveStructure) ||
            (normalizePdbId(String(node.params.fetchedPdbId ?? '')) === normalizePdbId(pdbIdVal) &&
              String(node.params.pdbText ?? '').trim().length > 0))}
        <div class="full pdb-fetch-wrap">
          <span class="field-lbl">RCSB PDB ID</span>
          <div class="pdb-fetch-row">
            <input
              type="text"
              class:input-error={pdbIdVal.trim().length > 0 && pdbIdCheck.status === 'error'}
              disabled={disabled || isBusy}
              placeholder="e.g. 1PRW, 5O45, 4JHW"
              maxlength="12"
              value={pdbIdVal}
              oninput={(e) => {
                const nextPdbId = e.currentTarget.value.toUpperCase();
                patchPdbStatus(node.id, { error: null, summary: null });
                const norm = normalizePdbId(nextPdbId);
                if (isAutoPdbLabel(node.label, String(node.params.filename ?? ''))) {
                  onUpdateLabel?.(
                    node.id,
                    validatePdbId(norm).status === 'ok' ? `RCSB ${norm}` : 'PDB Input',
                  );
                }
                const fetchedNorm = normalizePdbId(String(node.params.fetchedPdbId ?? ''));
                onUpdate(node.id, {
                  ...node.params,
                  pdbId: nextPdbId,
                  benchmarkId: '',
                  cropSegments: '',
                  ...(norm !== fetchedNorm ? { filename: '' } : {}),
                });
              }}
              onkeydown={(e) => {
                if (e.key === 'Enter' && pdbIdCheck.status === 'ok' && !disabled && !isBusy) {
                  e.preventDefault();
                  void handleFetchPdbId();
                }
              }}
            />
            <button
              type="button"
              class="fetch-btn"
              disabled={disabled || isBusy || pdbIdCheck.status === 'error'}
              onclick={() => void handleFetchPdbId()}
            >
              {isBusy ? 'Fetching…' : isAlreadyLoaded ? '↻ Refetch' : '↓ Fetch'}
            </button>
          </div>
          <div class="quick-chips">
            <span class="quick-lbl">Examples:</span>
            {#each QUICK_PDB_EXAMPLES as ex (ex.id)}
              <button
                type="button"
                class="quick-chip"
                disabled={disabled || isBusy}
                onclick={() => void handleFetchPdbId(ex.id, '')}
                title={`Fetch ${ex.id} (${ex.name}) from RCSB PDB`}
              >
                {ex.id} · {ex.name}
              </button>
            {/each}
          </div>
          {#if quickBenchMatch}
            <div class="bench-match-row" role="status">
              <span class="bench-match-hint">
                Curated benchmark available for <code>{quickBenchMatch.pdbId}</code>
              </span>
              <button
                type="button"
                class="bench-apply-btn"
                disabled={disabled || isBusy}
                onclick={() => {
                  patchPdbStatus(node.id, { error: null, summary: null });
                  if (isAutoPdbLabel(node.label, String(node.params.filename ?? ''))) {
                    onUpdateLabel?.(node.id, `PDB: ${quickBenchMatch.name} (${quickBenchMatch.pdbId})`);
                  }
                  onUpdate(node.id, buildBenchmarkPdbParams(node.params, quickBenchMatch));
                }}
                title={`Apply ${quickBenchMatch.shortLabel} crop & auto-seed downstream generators without re-fetching`}
              >
                Apply {quickBenchMatch.shortLabel} benchmark
              </button>
            </div>
          {/if}
          <label class="bench-pick">
            <span>Or pick a curated benchmark target</span>
            <select
              disabled={disabled || isBusy}
              value={String(node.params.benchmarkId ?? '')}
              onchange={(e) => {
                const benchId = e.currentTarget.value;
                const bench = getBenchmarkById(benchId);
                if (!bench) return;
                patchPdbStatus(node.id, { error: null, summary: null });
                if (isAutoPdbLabel(node.label, String(node.params.filename ?? ''))) {
                  onUpdateLabel?.(node.id, `PDB: ${bench.name} (${bench.pdbId})`);
                }
                onUpdate(node.id, buildBenchmarkPdbParams(node.params, bench));
              }}
            >
              <option value="">Select a curated benchmark PDB…</option>
              <optgroup label="PPI Binders (RFdiffusion / Genie 3 / BindCraft)">
                {#each BENCHMARK_TARGETS.filter((b) => b.category === 'binder') as b (b.id)}
                  <option value={b.id}>{b.pdbId} — {b.name} (~{b.approxTokens} tok)</option>
                {/each}
              </optgroup>
              <optgroup label="Motif Scaffolding · Curated (RFdiffusion / MotifBench)">
                {#each BENCHMARK_TARGETS.filter(
                  (b) => b.category === 'motif' && FEATURED_MOTIF_BENCHMARK_IDS.has(b.id),
                ) as b (b.id)}
                  <option value={b.id}>{b.pdbId} — {b.name} (~{b.approxTokens} tok)</option>
                {/each}
              </optgroup>
              <optgroup label="Motif Scaffolding · RFdiffusion 25 (Full Suite)">
                {#each BENCHMARK_TARGETS.filter(
                  (b) =>
                    b.category === 'motif' &&
                    !FEATURED_MOTIF_BENCHMARK_IDS.has(b.id) &&
                    !ALL_ATOM_MOTIF_BENCHMARK_IDS.has(b.id),
                ) as b (b.id)}
                  <option value={b.id}>{b.pdbId} — {b.name} (~{b.approxTokens} tok)</option>
                {/each}
              </optgroup>
              <optgroup label="Motif Scaffolding · All-Atom Sites (RFD4 / Proteina)">
                {#each BENCHMARK_TARGETS.filter(
                  (b) => b.category === 'motif' && ALL_ATOM_MOTIF_BENCHMARK_IDS.has(b.id),
                ) as b (b.id)}
                  <option value={b.id}>{b.pdbId} — {b.name} (~{b.approxTokens} tok)</option>
                {/each}
              </optgroup>
              <optgroup label="AME Enzymes (Featured · RFD4 All-Atom)">
                {#each BENCHMARK_TARGETS.filter(
                  (b) =>
                    b.category === 'enzyme-ligand' &&
                    b.id.startsWith('ame_') &&
                    (FEATURED_AME_BENCHMARK_IDS.has(b.id) || b.id === activeBenchId),
                ) as b (b.id)}
                  <option value={b.id}>{b.pdbId} — {b.name} (~{b.approxTokens} tok)</option>
                {/each}
              </optgroup>
              <optgroup label="Small-Molecule & DNA Binders (RFD4 All-Atom)">
                {#each BENCHMARK_TARGETS.filter((b) => b.category === 'enzyme-ligand' && !b.id.startsWith('ame_')) as b (b.id)}
                  <option value={b.id}>{b.pdbId} — {b.name} (~{b.approxTokens} tok)</option>
                {/each}
              </optgroup>
            </select>
          </label>
          <AmeBenchmarkSubmenu
            selectedId={activeBenchId}
            disabled={disabled || isBusy}
            triggerLabel="AME 41 Benchmarks"
            onSelect={(bench: BenchmarkTargetMeta) => {
              patchPdbStatus(node.id, { error: null, summary: null });
              if (isAutoPdbLabel(node.label, String(node.params.filename ?? ''))) {
                onUpdateLabel?.(node.id, `PDB: ${bench.name} (${bench.pdbId})`);
              }
              onUpdate(node.id, buildBenchmarkPdbParams(node.params, bench));
            }}
          />
          {#if curPdbStatus.error}
            <span class="field-hint err">{curPdbStatus.error}</span>
          {:else if nodeState?.status === 'error' && nodeState.error}
            <span class="field-hint err">{nodeState.error}</span>
          {:else if isBusy}
            <span class="field-hint">Fetching {normalizePdbId(pdbIdVal) || 'structure'} from RCSB PDB for 3D preview…</span>
          {:else if curPdbStatus.summary}
            <span class="field-hint ok">✓ {curPdbStatus.summary}</span>
          {:else if liveStructure}
            <span class="field-hint ok">
              ✓ Loaded {liveStructure.label} · {liveStructure.diagnostics?.chainCount ?? 1} chain{(liveStructure.diagnostics?.chainCount ?? 1) === 1 ? '' : 's'} (previewed in 3D)
            </span>
          {:else if isAlreadyLoaded}
            <span class="field-hint ok">✓ Ready ({String(node.params.filename || `${normalizePdbId(pdbIdVal)}.cif`)} loaded)</span>
          {:else if pdbIdCheck.status === 'error'}
            <span class="field-hint" class:err={pdbIdVal.trim().length > 0}>{pdbIdCheck.message}</span>
          {:else}
            <span class="field-hint">Enter a 4-character PDB ID to auto-preview in 3D.</span>
          {/if}
        </div>
      {:else if node.params.mode === 'alphafold-db'}
        {@const uniprotVal = String(node.params.uniprotId ?? '')}
        {@const normUniProt = normalizeUniProtId(uniprotVal)}
        {@const uniCheck = validateUniProtId(uniprotVal)}
        {@const isAutoFetching = nodeState?.status === 'loading'}
        {@const isBusy = curPdbStatus.busy || isAutoFetching}
        {@const isAlreadyLoaded =
          uniCheck.status === 'ok' &&
          (Boolean(liveStructure) ||
            (normalizeUniProtId(String(node.params.fetchedUniProtId ?? '')) === normUniProt &&
              String(node.params.pdbText ?? '').trim().length > 0))}
        <div class="full pdb-fetch-wrap">
          <span class="field-lbl">UniProt Accession (AlphaFold DB)</span>
          <div class="pdb-fetch-row">
            <input
              type="text"
              class:input-error={uniprotVal.trim().length > 0 && uniCheck.status === 'error'}
              disabled={disabled || isBusy}
              placeholder="e.g. P69905, P04637, Q9NZQ7"
              maxlength="80"
              value={uniprotVal}
              oninput={(e) => {
                const rawNext = e.currentTarget.value;
                const norm = normalizeUniProtId(rawNext);
                const nextVal = rawNext.includes('alphafold.ebi.ac.uk') || /^AF-/i.test(rawNext.trim())
                  ? norm
                  : rawNext.toUpperCase();
                patchPdbStatus(node.id, { error: null, summary: null });
                if (isAutoPdbLabel(node.label, String(node.params.filename ?? ''))) {
                  const quickEx = QUICK_ALPHAFOLD_DB_EXAMPLES.find((ex) => ex.id === norm);
                  onUpdateLabel?.(
                    node.id,
                    validateUniProtId(norm).status === 'ok'
                      ? quickEx
                        ? `AFDB: ${quickEx.name} (${norm})`
                        : `AFDB ${norm}`
                      : 'AlphaFold DB',
                  );
                }
                const fetchedNorm = normalizeUniProtId(String(node.params.fetchedUniProtId ?? ''));
                onUpdate(node.id, {
                  ...node.params,
                  uniprotId: nextVal,
                  benchmarkId: '',
                  cropSegments: '',
                  ...(norm !== fetchedNorm ? { filename: '' } : {}),
                });
              }}
              onkeydown={(e) => {
                if (e.key === 'Enter' && uniCheck.status === 'ok' && !disabled && !isBusy) {
                  e.preventDefault();
                  void handleFetchUniProtId();
                }
              }}
            />
            <button
              type="button"
              class="fetch-btn"
              disabled={disabled || isBusy || uniCheck.status === 'error'}
              onclick={() => void handleFetchUniProtId()}
            >
              {isBusy ? 'Fetching…' : isAlreadyLoaded ? '↻ Refetch' : '↓ Fetch'}
            </button>
          </div>
          <div class="quick-chips">
            <span class="quick-lbl">Examples:</span>
            {#each QUICK_ALPHAFOLD_DB_EXAMPLES as ex (ex.id)}
              <button
                type="button"
                class="quick-chip"
                disabled={disabled || isBusy}
                onclick={() => void handleFetchUniProtId(ex.id)}
                title={`Fetch ${ex.id} (${ex.name}, ${ex.organism}, ${ex.length} aa) from AlphaFold DB`}
              >
                {ex.id} · {ex.name}
              </button>
            {/each}
          </div>
          {#if curPdbStatus.error}
            <span class="field-hint err">{curPdbStatus.error}</span>
          {:else if nodeState?.status === 'error' && nodeState.error}
            <span class="field-hint err">{nodeState.error}</span>
          {:else if isBusy}
            <span class="field-hint">Fetching {normUniProt || 'structure'} from EMBL-EBI AlphaFold DB…</span>
          {:else if curPdbStatus.summary}
            <span class="field-hint ok">✓ {curPdbStatus.summary}</span>
          {:else if liveStructure}
            <span class="field-hint ok">
              ✓ Loaded {liveStructure.label} · pLDDT in B-factors (previewed in 3D)
            </span>
          {:else if isAlreadyLoaded}
            <span class="field-hint ok">✓ Ready ({String(node.params.filename || `AF-${normUniProt}-F1.cif`)} loaded)</span>
          {:else if uniCheck.status === 'error'}
            <span class="field-hint" class:err={uniprotVal.trim().length > 0}>{uniCheck.message}</span>
          {:else}
            <span class="field-hint">Public EMBL-EBI AlphaFold DB (CC-BY-4.0) — enter a UniProt ID or paste an AlphaFold DB URL.</span>
          {/if}
          {#if uniCheck.status === 'ok'}
            <span class="field-hint">
              Public CC-BY-4.0 · <a href={`https://alphafold.ebi.ac.uk/entry/${encodeURIComponent(normUniProt)}`} target="_blank" rel="noopener noreferrer">View {normUniProt} on AlphaFold DB ↗</a>
            </span>
          {/if}
        </div>
      {:else if node.params.mode === 'custom'}
        {@const pdbCheck = validateStructureText(pdbTextDraft)}
        {@const expectedFilename = String(
          node.params.expectedFilename ?? node.params.missingUploadFilename ?? node.params.filename ?? '',
        ).trim()}
        {@const expectedSha = String(
          node.params.expectedPdbSha256 ?? node.params.missingUploadSha256 ?? '',
        ).trim()}
        {@const showMissingUploadCard = Boolean(node.params.missingUpload) || Boolean(expectedSha)}
        {#if showMissingUploadCard}
          <div class="missing-upload-card full" role="alert">
            <div class="mu-head">
              <span class="mu-title">⚠ Missing Uploaded File</span>
              {#if expectedSha}
                <code class="mu-sha" title={`Expected SHA-256: ${expectedSha}`}>
                  SHA-256 {expectedSha.slice(0, 12)}…
                </code>
              {/if}
            </div>
            <p class="mu-body">
              This shared recipe expects custom structure
              {#if expectedFilename}
                <code class="filename-wrap">{expectedFilename}</code>
              {:else}
                an omitted local PDB/mmCIF upload
              {/if}.
              Re-upload the matching file to verify integrity, or clear the expectation to use a different input.
            </p>
            <div class="mu-actions">
              <label class="mu-upload-btn" class:is-disabled={disabled}>
                <span>Re-upload matching file</span>
                <input
                  type="file"
                  accept=".pdb,.cif,.mmcif,.ent,.txt"
                  hidden
                  {disabled}
                  onchange={handleFileUpload}
                />
              </label>
              <button
                type="button"
                class="mu-clear-btn"
                {disabled}
                onclick={clearMissingUploadExpectation}
              >
                Clear expectation
              </button>
            </div>
          </div>
        {/if}
        <label class="file-row full">
          <span>Upload .pdb / .cif</span>
          <input type="file" accept=".pdb,.cif,.mmcif,.ent,.txt" {disabled} onchange={handleFileUpload} />
        </label>
        {@const rawFn = String(node.params.filename ?? '').trim()}
        {@const customFilename = rawFn && rawFn !== 'demo_3helix_53aa.pdb' ? rawFn : ''}
        <label class="full">
          <span class="filename-wrap">
            PDB / mmCIF text{customFilename ? ` (${customFilename})` : ''}
          </span>
          <textarea
            rows="4"
            spellcheck="false"
            class:input-error={pdbCheck.status === 'error'}
            {disabled}
            placeholder="Paste ATOM lines or mmCIF _atom_site block…"
            value={pdbTextDraft}
            oninput={(e) => scheduleTextParam('pdbText', e.currentTarget.value)}
            onblur={flushPendingTextCommit}
          ></textarea>
          {#if curPdbStatus.error}
            <span class="field-hint err">{curPdbStatus.error}</span>
          {:else if nodeState?.status === 'error' && nodeState.error && nodeState.error !== pdbCheck.message}
            <span class="field-hint err">{nodeState.error}</span>
          {:else if curPdbStatus.summary}
            <span class="field-hint ok">✓ {curPdbStatus.summary}</span>
          {/if}
          {#if pdbCheck.message}
            <span class="field-hint" class:err={pdbCheck.status === 'error'} class:ok={pdbCheck.status === 'ok'}>
              {pdbCheck.message}
            </span>
          {/if}
        </label>
      {/if}

      {#if node.params.mode === 'pdb-id' || node.params.mode === 'alphafold-db' || node.params.mode === 'custom'}
        {@const cropVal = String(node.params.cropSegments ?? '')}
        {@const droppedCropLigands = (() => {
          const trimCrop = cropVal.trim();
          if (!trimCrop) return [] as string[];
          if (nodeState?.status === 'error') return [] as string[];
          const benchId = String(node.params.benchmarkId ?? '').trim() || undefined;
          const pdbId = normalizePdbId(String(node.params.pdbId ?? '')) || undefined;
          const cropExplicitCodes = new Set(
            trimCrop
              .split(/[,\s]+/)
              .map((t) => {
                const tok = t.trim().toUpperCase();
                if (!tok) return '';
                const colon = tok.lastIndexOf(':');
                return colon >= 0 ? tok.slice(colon + 1) : tok;
              })
              .filter(Boolean),
          );
          const keepNonSilent = (ligs: readonly string[]) =>
            ligs.filter(
              (l) =>
                !cropExplicitCodes.has(l.toUpperCase()) &&
                !isSilentProteinOnlyHetatm(l, { pdbId, benchmarkId: benchId }),
            );
          const rawTxt = String(node.params.pdbText ?? '').trim();
          if (rawTxt) {
            try {
              const cropped = cropRawAllAtomStructure(rawTxt, trimCrop);
              if (cropped.keptAtomLines <= 0) return [] as string[];
              const fullLigs = parseStructureText(rawTxt).diagnostics.ligandNames;
              if (fullLigs.length === 0) return [] as string[];
              const keptLigs = new Set(
                parseStructureText(cropped.text).diagnostics.ligandNames.map((l) => l.toUpperCase()),
              );
              return keepNonSilent(fullLigs.filter((l) => !keptLigs.has(l.toUpperCase())));
            } catch {
              return [] as string[];
            }
          }
          if (
            liveStructure &&
            liveStructure.length === 0 &&
            (liveStructure.diagnostics?.ligandNames?.length ?? 0) === 0
          ) {
            return [] as string[];
          }
          const liveOmitted = liveStructure?.diagnostics?.omittedLigands;
          if (Array.isArray(liveOmitted) && liveOmitted.length > 0) {
            return keepNonSilent(liveOmitted);
          }
          return [] as string[];
        })()}
        <div class="full pdb-fetch-wrap">
          <span class="field-lbl">Segment / Chain Crop (optional)</span>
          <div class="pdb-fetch-row">
            <input
              type="text"
              id="pdb-crop-segments"
              name="cropSegments"
              {disabled}
              placeholder="Full structure (or e.g. A, A:BEN, A:CA)"
              value={cropVal}
              oninput={(e) => setParam('cropSegments', e.currentTarget.value)}
            />
            {#if cropVal.trim().length > 0}
              <button
                type="button"
                class="fetch-btn"
                {disabled}
                onclick={() => setParam('cropSegments', '')}
                title="Clear crop and show the full RCSB structure"
              >
                Full PDB
              </button>
            {/if}
          </div>
          {#if droppedCropLigands.length > 0}
            <div class="crop-lig-warn" role="status">
              <span>
                ⚠ Crop omits ligands/ions: <b>{droppedCropLigands.join(', ')}</b> (downstream LigandMPNN/LASErMPNN will run apo).
              </span>
              <button
                type="button"
                class="fetch-btn"
                {disabled}
                onclick={() =>
                  setParam(
                    'cropSegments',
                    `${cropVal.trim()}, ${droppedCropLigands.join(', ')}`,
                  )}
                title="Append omitted ligands/ions to the crop"
              >
                + Keep {droppedCropLigands.join(', ')}
              </button>
            </div>
          {/if}
          <span class="field-hint">
            Extracts exact chains or residue spans while preserving original PDB residue numbers; include ligand codes (e.g. <code>A, BEN, CA</code>) to retain holo ligands.
          </span>
        </div>
      {/if}

    {:else if node.adapterId === 'sequence-input'}
      {@const seqPolymerMode = normalizeSequencePolymerMode(node.params.polymerType)}
      {@const seqCheck = validateSequenceText(sequenceDraft, seqPolymerMode)}
      <label class="full">
        Polymer Type
        <select
          {disabled}
          value={seqPolymerMode}
          onchange={(e) => setParam('polymerType', e.currentTarget.value)}
        >
          <option value="auto">Auto (Protein / RNA)</option>
          <option value="protein">Protein (20 AA)</option>
          <option value="rna">RNA (A/C/G/U/N)</option>
          <option value="dna">DNA (A/C/G/T/N)</option>
        </select>
      </label>
      <div class="full">
        <SequenceEditor
          nodeId={node.id}
          value={sequenceDraft}
          polymerType={seqPolymerMode}
          {disabled}
          validation={seqCheck}
          onChange={(nextVal) => scheduleTextParam('sequence', nextVal)}
          onBlur={flushPendingTextCommit}
          {onNotify}
        />
      </div>

      <details class="adv-details full">
        <summary>Advanced parameters</summary>
        <div class="adv-fields">
          <label class="wide">
            Label
            <input
              type="text"
              {disabled}
              value={String(node.params.label ?? 'custom-seq-1')}
              oninput={(e) => setParam('label', e.currentTarget.value)}
            />
          </label>
        </div>
      </details>

    {:else if node.adapterId === 'rfd4-proteina'}
      {@const rfdMode = String(node.params.mode ?? 'unconditional')}
      {@const rfdNumDesigns = Math.max(1, Math.min(MAX_DESIGNS, Math.round(Number(node.params.numDesigns ?? 1)) || 1))}
      {@const hotspotTokens = parseResidueTokens(node.params.hotspots)}
      {@const motifTokens = parseResidueTokens(node.params.motifSpan)}
      {@const hasCustomContig =
        (rfdMode === 'motif' ||
          rfdMode === 'binder' ||
          rfdMode === 'conditioned' ||
          rfdMode === 'partial' ||
          rfdMode === 'inverse-folding') &&
        String(node.params.contig ?? '').trim().length > 0}
      <label class="full">
        Design Task
        <select
          {disabled}
          value={rfdMode}
          onchange={(e) => {
            const nextMode = e.currentTarget.value;
            const sanitized = sanitizeParamsOnModeSwitch('rfd4-proteina', node.params, nextMode);
            onUpdate(node.id, { ...sanitized, userEditedTask: true });
          }}
        >
          <option value="unconditional">Unconditional Monomer</option>
          <option value="motif">Motif Scaffolding (fixed residues)</option>
          <option value="binder">PPI Binder (target + hotspots)</option>
          <option value="conditioned">Conditioned Design (inline / spec)</option>
          <option value="partial">Partial Diffusion (refine structure)</option>
          <option value="inverse-folding">Inverse Folding (design sequence)</option>
          <option value="preset">All-Atom / Built-In Task Preset</option>
        </select>
      </label>

      {#if benchmarkSyncInfo}
        <div class="bench-sync-pill full" class:is-edited={benchmarkSyncInfo.state === 'edited'} role="status">
          <span class="bench-sync-lbl">
            {benchmarkSyncInfo.state === 'synced'
              ? `Synced from ${benchmarkSyncInfo.benchLabel}`
              : `Custom task · ${benchmarkSyncInfo.benchLabel}`}
          </span>
          {#if benchmarkSyncInfo.canReset}
            <button
              type="button"
              class="bench-reset-btn"
              {disabled}
              onclick={handleResetToBenchmark}
              title={`Reset task parameters and re-sync from ${benchmarkSyncInfo.benchLabel}`}
            >
              ↺ Reset to benchmark
            </button>
          {/if}
        </div>
      {/if}

      {#if siblingGeneratorIds.length > 0 && onSyncTaskToSiblings}
        <div class="full">
          <button
            type="button"
            class="sync-sib-btn"
            {disabled}
            onclick={() => onSyncTaskToSiblings(node.id)}
            title="Copy shared task settings (mode, contig, hotspots, motifs) to sibling generator(s) on the same structure"
          >
            ⇄ Apply task to sibling generator{siblingGeneratorIds.length > 1 ? 's' : ''} ({siblingGeneratorIds.length})
          </button>
        </div>
      {/if}

      {#if rfdMode === 'unconditional'}
        <label>
          Length (aa)
          <NumericInput
            {disabled}
            ariaLabel="Length (aa)"
            spec={NUMERIC_SPECS['rfd4-proteina'].length}
            value={Number(node.params.length ?? 70)}
            onChange={(v) => setParam('length', v)}
          />
        </label>
        <label>
          CATH Fold (optional)
          <input
            type="text"
            {disabled}
            placeholder="e.g. 3.40.50"
            value={String(node.params.cathCode ?? '')}
            oninput={(e) => setParam('cathCode', e.currentTarget.value)}
          />
        </label>
      {:else if rfdMode === 'motif'}
        <label>
          Scaffold Length (aa)
          <NumericInput
            {disabled}
            ariaLabel="Scaffold Length (aa)"
            spec={NUMERIC_SPECS['rfd4-proteina'].length}
            value={Number(node.params.length ?? 70)}
            onChange={(v) => setParam('length', v)}
          />
        </label>
        <div class="chip-field full">
          <label>
            Fixed Motif Spans (click 3D residues or enter e.g. A16-35, A52-71)
            <input
              type="text"
              {disabled}
              placeholder="A16-35, A52-71"
              value={String(node.params.motifSpan ?? '')}
              oninput={(e) => setParam('motifSpan', e.currentTarget.value)}
            />
          </label>
          {#if motifTokens.length > 0}
            <div class="res-chips">
              {#each motifTokens as tok, i (`rfd_motif_${tok}_${i}`)}
                {@const badTok = !isValidResidueSelectorToken(tok, { allowBareChain: false })}
                <span class="res-chip" class:invalid-chip={badTok}>
                  {tok}
                  <button type="button" class="chip-x" {disabled} aria-label={`Remove motif ${tok}`} onclick={() => removeResidueTokenAt('motifSpan', i)}>×</button>
                </span>
              {/each}
            </div>
          {/if}
        </div>
        <label class="inline-check full">
          <input
            type="checkbox"
            {disabled}
            checked={Boolean(node.params.unindexedMotif)}
            onchange={(e) => setParam('unindexedMotif', e.currentTarget.checked)}
          />
          Unindexed motif (auto-place catalytic residues, e.g. AME enzymes)
        </label>
        <label class="full">
          Motif Atom Subset (optional · tip atoms or TIP / BKBN / ALL)
          <input
            type="text"
            {disabled}
            placeholder="e.g. A102:ND1,CG,CE1; A104:OE1,CD"
            value={String(node.params.motifAtoms ?? '')}
            oninput={(e) => setParam('motifAtoms', e.currentTarget.value)}
          />
        </label>
      {:else if rfdMode === 'binder'}
        <label>
          Target Chain
          <input
            type="text"
            {disabled}
            placeholder={`Auto (${inferredTemplateChain})`}
            value={String(node.params.lockChain ?? '')}
            oninput={(e) => setParam('lockChain', e.currentTarget.value.toUpperCase())}
          />
        </label>
        <label>
          Binder Length (aa)
          <NumericInput
            {disabled}
            ariaLabel="Binder Length (aa)"
            spec={NUMERIC_SPECS['rfd4-proteina'].length}
            value={Number(node.params.length ?? 70)}
            onChange={(v) => {
              const prevContig = String(node.params.contig ?? '');
              const nextContig = updateBinderLengthInContig(prevContig, v, true);
              onUpdate(node.id, {
                ...node.params,
                length: v,
                contig: nextContig,
                userEditedLength: true,
                userEditedTask: true,
              });
            }}
          />
        </label>
        <div class="chip-field full">
          <label>
            Binding Hotspots (click 3D residues or enter e.g. A54, A56, A115)
            <input
              type="text"
              {disabled}
              placeholder="A54, A56, A66, A115"
              value={String(node.params.hotspots ?? '')}
              oninput={(e) => setParam('hotspots', e.currentTarget.value)}
            />
          </label>
          {#if hotspotTokens.length > 0}
            <div class="res-chips">
              {#each hotspotTokens as tok, i (`rfd_hot_${tok}_${i}`)}
                {@const badTok = !isValidResidueSelectorToken(tok, { allowBareChain: false })}
                <span class="res-chip" class:invalid-chip={badTok}>
                  {tok}
                  <button type="button" class="chip-x" {disabled} aria-label={`Remove hotspot ${tok}`} onclick={() => removeResidueTokenAt('hotspots', i)}>×</button>
                </span>
              {/each}
            </div>
          {/if}
        </div>
      {:else if rfdMode === 'conditioned'}
        <label>
          Length (aa)
          <NumericInput
            {disabled}
            ariaLabel="Length (aa)"
            spec={NUMERIC_SPECS['rfd4-proteina'].length}
            value={Number(node.params.length ?? 70)}
            onChange={(v) => setParam('length', v)}
          />
        </label>
        <label>
          CATH Fold (optional)
          <input
            type="text"
            {disabled}
            placeholder="e.g. 3.40.50"
            value={String(node.params.cathCode ?? '')}
            oninput={(e) => setParam('cathCode', e.currentTarget.value)}
          />
        </label>
        <label>
          Target Chain
          <input
            type="text"
            {disabled}
            placeholder={`Auto (${inferredTemplateChain})`}
            value={String(node.params.lockChain ?? '')}
            oninput={(e) => setParam('lockChain', e.currentTarget.value.toUpperCase())}
          />
        </label>
        <div class="chip-field full">
          <label>
            Fixed Motif Spans (optional)
            <input
              type="text"
              {disabled}
              placeholder="A16-35, A52-71"
              value={String(node.params.motifSpan ?? '')}
              oninput={(e) => setParam('motifSpan', e.currentTarget.value)}
            />
          </label>
          {#if motifTokens.length > 0}
            <div class="res-chips">
              {#each motifTokens as tok, i (`rfd_cond_motif_${tok}_${i}`)}
                {@const badTok = !isValidResidueSelectorToken(tok, { allowBareChain: false })}
                <span class="res-chip" class:invalid-chip={badTok}>
                  {tok}
                  <button type="button" class="chip-x" {disabled} aria-label={`Remove motif ${tok}`} onclick={() => removeResidueTokenAt('motifSpan', i)}>×</button>
                </span>
              {/each}
            </div>
          {/if}
        </div>
        <label class="inline-check full">
          <input
            type="checkbox"
            {disabled}
            checked={Boolean(node.params.unindexedMotif)}
            onchange={(e) => setParam('unindexedMotif', e.currentTarget.checked)}
          />
          Unindexed motif (auto-place catalytic residues)
        </label>
        <label class="full">
          Motif Atom Subset (optional · tip atoms or TIP / BKBN / ALL)
          <input
            type="text"
            {disabled}
            placeholder="e.g. A102:ND1,CG,CE1; A104:OE1,CD"
            value={String(node.params.motifAtoms ?? '')}
            oninput={(e) => setParam('motifAtoms', e.currentTarget.value)}
          />
        </label>
        <div class="chip-field full">
          <label>
            Binding Hotspots (optional)
            <input
              type="text"
              {disabled}
              placeholder="A54, A56, A66, A115"
              value={String(node.params.hotspots ?? '')}
              oninput={(e) => setParam('hotspots', e.currentTarget.value)}
            />
          </label>
          {#if hotspotTokens.length > 0}
            <div class="res-chips">
              {#each hotspotTokens as tok, i (`rfd_cond_hot_${tok}_${i}`)}
                {@const badTok = !isValidResidueSelectorToken(tok, { allowBareChain: false })}
                <span class="res-chip" class:invalid-chip={badTok}>
                  {tok}
                  <button type="button" class="chip-x" {disabled} aria-label={`Remove hotspot ${tok}`} onclick={() => removeResidueTokenAt('hotspots', i)}>×</button>
                </span>
              {/each}
            </div>
          {/if}
        </div>
      {:else if rfdMode === 'preset'}
        <label class="full">
          Built-In All-Atom Task Preset
          <select
            {disabled}
            value={String(node.params.presetId ?? 'custom_cath_monomer')}
            onchange={(e) => setParam('presetId', e.currentTarget.value)}
          >
            {#each rfd4PresetOptions as opt (opt.value)}
              <option value={opt.value}>{opt.label}</option>
            {/each}
          </select>
        </label>
      {:else if rfdMode === 'partial'}
        <label class="full">
          Denoising step fraction (nonlinear schedule)
          <NumericInput
            {disabled}
            ariaLabel="Denoising step fraction"
            spec={NUMERIC_SPECS['rfd4-proteina'].partialFraction}
            value={Number(node.params.partialFraction ?? 0.5)}
            onChange={(v) => setParam('partialFraction', v)}
          />
        </label>
      {:else if rfdMode === 'inverse-folding'}
        <span class="field-hint full">
          Redesigns sequence for the wired input backbone using RFD4's structure encoder (~138 MB lazy load).
        </span>
      {/if}

      {#if conditioningSourceSummary?.active && conditioningSourceSummary.hasTemplate}
        <div
          class="source-res-badge full"
          class:is-warn={conditioningSourceSummary.count === 0}
        >
          {#if conditioningSourceSummary.count > 0}
            ✓ Resolved <b>{conditioningSourceSummary.count}</b> source {conditioningSourceSummary.kindLabel} residue{conditioningSourceSummary.count === 1 ? '' : 's'}
            {#if conditioningSourceSummary.preview}
              <span class="source-res-list">({conditioningSourceSummary.preview})</span>
            {/if}
          {:else}
            ⚠ 0 template residues matched current {conditioningSourceSummary.kindLabel} selection
          {/if}
        </div>
      {/if}

      {#if !hasStructureInput && (rfdMode === 'motif' || rfdMode === 'binder' || rfdMode === 'partial' || rfdMode === 'inverse-folding')}
        <span class="field-hint err full">
          Wire a PDB Input (or upstream structure) into RFD4's <code>structure</code> port for {rfdMode} mode.
        </span>
      {/if}

      <label>
        Backbones
        <NumericInput
          {disabled}
          ariaLabel="Backbones (numDesigns)"
          spec={NUM_DESIGNS_SPEC}
          value={rfdNumDesigns}
          onChange={(v) => setParam('numDesigns', v)}
        />
      </label>
      {#if rfdNumDesigns > 1}
        <div class="fanout-chip full" role="status">
          <span class="fanout-dot" aria-hidden="true"></span>
          <span>
            <b>{rfdNumDesigns} backbones</b> · weights loaded once (B=1 sequential loop)
          </span>
        </div>
      {/if}

      <details class="adv-details full">
        <summary>
          Advanced parameters
          {#if hasCustomContig}
            <span class="adv-badge" title={`Custom contig: ${String(node.params.contig).trim()}`}>Custom contig</span>
          {/if}
        </summary>
        <div class="adv-fields">
          {#if rfdMode === 'motif' || rfdMode === 'binder' || rfdMode === 'conditioned' || rfdMode === 'partial' || rfdMode === 'inverse-folding'}
            <label class="full">
              {rfdMode === 'binder' ? 'Binder Contig (optional override)' : 'Contig (optional override)'}
              <input
                type="text"
                {disabled}
                placeholder={rfdMode === 'binder'
                  ? 'Auto from template (or e.g. A17-132,/0,70-70)'
                  : 'e.g. 10-10,A16-35,16-16,A52-71,10-10'}
                value={String(node.params.contig ?? '')}
                oninput={(e) => setParam('contig', e.currentTarget.value)}
              />
            </label>
          {/if}
          <label>
            Steps
            <NumericInput
              {disabled}
              ariaLabel="Diffusion steps"
              spec={NUMERIC_SPECS['rfd4-proteina'].nsteps}
              value={Number(node.params.nsteps ?? 60)}
              onChange={(v) => setParam('nsteps', v)}
            />
          </label>
          <label>
            Recycle
            <select
              {disabled}
              value={String(node.params.recycleSchedule ?? 'low')}
              onchange={(e) => setParam('recycleSchedule', e.currentTarget.value)}
            >
              <option value="none">None (fastest)</option>
              <option value="low">Low (balanced)</option>
              <option value="medium">Medium (higher quality)</option>
              <option value="high">High (highest fidelity)</option>
            </select>
          </label>
          <label>
            Seed
            <NumericInput
              {disabled}
              ariaLabel="Seed"
              spec={NUMERIC_SPECS['rfd4-proteina'].seed}
              value={Number(node.params.seed ?? 42)}
              onChange={(v) => setParam('seed', v)}
            />
          </label>
          <label
            class="inline-check"
            class:is-muted={rfdMode === 'inverse-folding'}
            title={rfdMode === 'inverse-folding'
              ? 'Early stop is disabled in inverse-folding because the backbone coordinates are fixed.'
              : 'Stop denoising early if backbone Cα displacement converges'}
          >
            <input
              type="checkbox"
              disabled={disabled || rfdMode === 'inverse-folding'}
              checked={rfdMode === 'inverse-folding' ? false : Boolean(node.params.earlyStop)}
              onchange={(e) => setParam('earlyStop', e.currentTarget.checked)}
            />
            Early stop on convergence
            {#if rfdMode === 'inverse-folding'}
              <span class="field-hint">(disabled in inverse-folding)</span>
            {/if}
          </label>
          <label>
            H-Bond Constraint
            <select
              {disabled}
              value={String(node.params.hbondMode ?? 'none')}
              onchange={(e) => setParam('hbondMode', e.currentTarget.value)}
            >
              <option value="none">None</option>
              <option value="ACCEPTOR">Acceptor</option>
              <option value="DONOR">Donor</option>
              <option value="BOTH">Both</option>
            </select>
          </label>
          {#if String(node.params.hbondMode ?? 'none') !== 'none'}
            <label class="full">
              H-Bond Target Atoms (e.g. <code>B/SAM/*/*</code>)
              <input
                type="text"
                {disabled}
                placeholder="B/SAM/*/*"
                value={String(node.params.hbondSelection ?? '')}
                oninput={(e) => setParam('hbondSelection', e.currentTarget.value)}
              />
            </label>
          {/if}
          <label class="full">
            H-Bond Donor Atoms (optional · <code>C_HB.DONOR</code>)
            <input
              type="text"
              {disabled}
              placeholder="A/SAM/*/[N,N6,O2',O3']"
              value={String(node.params.hbondDonorSelection ?? '')}
              oninput={(e) => setParam('hbondDonorSelection', e.currentTarget.value)}
            />
          </label>
          <label class="full">
            H-Bond Acceptor Atoms (optional · <code>C_HB.ACCEPTOR</code>)
            <input
              type="text"
              {disabled}
              placeholder="A/SAM/*/[O,OXT,O4',N1,N3,N7]"
              value={String(node.params.hbondAcceptorSelection ?? '')}
              oninput={(e) => setParam('hbondAcceptorSelection', e.currentTarget.value)}
            />
          </label>
          <label class="full">
            Custom constraint spec (YAML / JSON)
            <textarea
              rows="3"
              spellcheck="false"
              {disabled}
              placeholder="Optional raw RFD4 YAML or JSON spec override."
              value={String(node.params.customSpecYaml ?? '')}
              oninput={(e) => setParam('customSpecYaml', e.currentTarget.value)}
            ></textarea>
          </label>
        </div>
      </details>

    {:else if node.adapterId === 'genie3'}
      {@const g3Mode = String(node.params.taskMode ?? 'unconditional')}
      {@const g3NumDesigns = Math.max(1, Math.min(MAX_DESIGNS, Math.round(Number(node.params.numDesigns ?? 1)) || 1))}
      {@const g3Hotspots = parseResidueTokens(node.params.hotspots)}
      {@const g3Motifs = parseResidueTokens(node.params.motifSpan)}
      {@const g3HasCustomContig =
        (g3Mode === 'motif' || g3Mode === 'binder') && String(node.params.contig ?? '').trim().length > 0}
      <label class="full">
        Design Task
        <select
          {disabled}
          value={g3Mode}
          onchange={(e) => {
            const nextMode = e.currentTarget.value;
            const sanitized = sanitizeParamsOnModeSwitch('genie3', node.params, nextMode);
            onUpdate(
              node.id,
              nextMode === 'unconditional' ? sanitized : { ...sanitized, userEditedTask: true },
            );
          }}
        >
          <option value="unconditional">Unconditional Monomer</option>
          <option value="motif">Motif Scaffolding (fixed residues)</option>
          <option value="binder">PPI Binder (target + hotspots)</option>
        </select>
      </label>

      {#if benchmarkSyncInfo}
        <div class="bench-sync-pill full" class:is-edited={benchmarkSyncInfo.state === 'edited'} role="status">
          <span class="bench-sync-lbl">
            {benchmarkSyncInfo.state === 'synced'
              ? `Synced from ${benchmarkSyncInfo.benchLabel}`
              : `Custom task · ${benchmarkSyncInfo.benchLabel}`}
          </span>
          {#if benchmarkSyncInfo.canReset}
            <button
              type="button"
              class="bench-reset-btn"
              {disabled}
              onclick={handleResetToBenchmark}
              title={`Reset task parameters and re-sync from ${benchmarkSyncInfo.benchLabel}`}
            >
              ↺ Reset to benchmark
            </button>
          {/if}
        </div>
      {/if}

      {#if siblingGeneratorIds.length > 0 && onSyncTaskToSiblings}
        <div class="full">
          <button
            type="button"
            class="sync-sib-btn"
            {disabled}
            onclick={() => onSyncTaskToSiblings(node.id)}
            title="Copy shared task settings (mode, contig, hotspots, motifs) to sibling generator(s) on the same structure"
          >
            ⇄ Apply task to sibling generator{siblingGeneratorIds.length > 1 ? 's' : ''} ({siblingGeneratorIds.length})
          </button>
        </div>
      {/if}

      {#if g3Mode === 'unconditional'}
        <label>
          Length (aa)
          <NumericInput
            {disabled}
            ariaLabel="Length (aa)"
            spec={NUMERIC_SPECS.genie3.length}
            value={Number(node.params.length ?? 80)}
            onChange={(v) => setParam('length', v)}
          />
        </label>
      {:else if g3Mode === 'motif'}
        <label>
          Scaffold Length (aa)
          <NumericInput
            {disabled}
            ariaLabel="Scaffold Length (aa)"
            spec={NUMERIC_SPECS.genie3.length}
            value={Number(node.params.length ?? 80)}
            onChange={(v) => setParam('length', v)}
          />
        </label>
        <div class="chip-field full">
          <label>
            Fixed Motif Spans (click 3D residues or enter e.g. A16-35, A52-71)
            <input
              type="text"
              {disabled}
              placeholder="A16-35, A52-71"
              value={String(node.params.motifSpan ?? '')}
              oninput={(e) => setParam('motifSpan', e.currentTarget.value)}
            />
          </label>
          {#if g3Motifs.length > 0}
            <div class="res-chips">
              {#each g3Motifs as tok, i (`g3_motif_${tok}_${i}`)}
                {@const badTok = !isValidResidueSelectorToken(tok, { allowBareChain: false })}
                <span class="res-chip" class:invalid-chip={badTok}>
                  {tok}
                  <button type="button" class="chip-x" {disabled} aria-label={`Remove motif ${tok}`} onclick={() => removeResidueTokenAt('motifSpan', i)}>×</button>
                </span>
              {/each}
            </div>
          {/if}
        </div>
      {:else if g3Mode === 'binder'}
        <label>
          Binder Length (aa)
          <NumericInput
            {disabled}
            ariaLabel="Binder Length (aa)"
            spec={NUMERIC_SPECS.genie3.length}
            value={Number(node.params.length ?? 80)}
            onChange={(v) => {
              const prevContig = String(node.params.contig ?? '');
              const nextContig = updateBinderLengthInContig(prevContig, v, true);
              onUpdate(node.id, {
                ...node.params,
                length: v,
                contig: nextContig,
                userEditedLength: true,
                userEditedTask: true,
              });
            }}
          />
        </label>
        <label>
          Target Chain
          <input
            type="text"
            {disabled}
            placeholder={`Auto (${inferredTemplateChain})`}
            value={String(node.params.lockChain ?? '')}
            oninput={(e) => setParam('lockChain', e.currentTarget.value.toUpperCase())}
          />
        </label>
        <div class="chip-field full">
          <label>
            Binding Hotspots (click 3D residues or enter e.g. A54, A56, A115)
            <input
              type="text"
              {disabled}
              placeholder="A54, A56, A66, A115"
              value={String(node.params.hotspots ?? '')}
              oninput={(e) => setParam('hotspots', e.currentTarget.value)}
            />
          </label>
          {#if g3Hotspots.length > 0}
            <div class="res-chips">
              {#each g3Hotspots as tok, i (`g3_hot_${tok}_${i}`)}
                {@const badTok = !isValidResidueSelectorToken(tok, { allowBareChain: false })}
                <span class="res-chip" class:invalid-chip={badTok}>
                  {tok}
                  <button type="button" class="chip-x" {disabled} aria-label={`Remove hotspot ${tok}`} onclick={() => removeResidueTokenAt('hotspots', i)}>×</button>
                </span>
              {/each}
            </div>
          {/if}
        </div>
      {/if}

      {#if conditioningSourceSummary?.active && conditioningSourceSummary.hasTemplate}
        <div
          class="source-res-badge full"
          class:is-warn={conditioningSourceSummary.count === 0}
        >
          {#if conditioningSourceSummary.count > 0}
            ✓ Resolved <b>{conditioningSourceSummary.count}</b> source {conditioningSourceSummary.kindLabel} residue{conditioningSourceSummary.count === 1 ? '' : 's'}
            {#if conditioningSourceSummary.preview}
              <span class="source-res-list">({conditioningSourceSummary.preview})</span>
            {/if}
          {:else}
            ⚠ 0 template residues matched current {conditioningSourceSummary.kindLabel} selection
          {/if}
        </div>
      {/if}

      {#if !hasStructureInput && (g3Mode === 'motif' || g3Mode === 'binder')}
        <span class="field-hint err full">
          Wire a PDB Input into Genie 3's <code>structure</code> port for {g3Mode} design.
        </span>
      {/if}

      <label>
        Diffusion steps
        <NumericInput
          {disabled}
          ariaLabel="Diffusion sampling steps"
          spec={NUMERIC_SPECS.genie3.nSampleStep}
          value={Number(node.params.nSampleStep ?? 100)}
          onChange={(v) => setParam('nSampleStep', v)}
        />
      </label>
      <label>
        Backbones
        <NumericInput
          {disabled}
          ariaLabel="Backbones (numDesigns)"
          spec={NUM_DESIGNS_SPEC}
          value={g3NumDesigns}
          onChange={(v) => setParam('numDesigns', v)}
        />
      </label>
      {#if g3NumDesigns > 1}
        <div class="fanout-chip full" role="status">
          <span class="fanout-dot" aria-hidden="true"></span>
          <span>
            <b>{g3NumDesigns} backbones</b> · weights loaded once (B=1 sequential loop)
          </span>
        </div>
      {/if}

      <details class="adv-details full">
        <summary>
          Advanced parameters
          {#if g3HasCustomContig}
            <span class="adv-badge" title={`Custom contig: ${String(node.params.contig).trim()}`}>Custom contig</span>
          {/if}
        </summary>
        <div class="adv-fields">
          {#if g3Mode === 'motif' || g3Mode === 'binder'}
            <label class="full">
              {g3Mode === 'binder' ? 'Binder Contig (optional override)' : 'Contig (optional override)'}
              <input
                type="text"
                {disabled}
                placeholder={g3Mode === 'binder'
                  ? 'Auto from template (or e.g. A17-132,/0,80-80)'
                  : 'e.g. 25-25,A163-181,30-30'}
                value={String(node.params.contig ?? '')}
                oninput={(e) => setParam('contig', e.currentTarget.value)}
              />
            </label>
          {/if}
          <label>
            Direction scale
            <NumericInput
              {disabled}
              ariaLabel="Diffusion direction scale"
              spec={NUMERIC_SPECS.genie3.directionScale}
              value={Number(node.params.directionScale ?? 0.8)}
              onChange={(v) => setParam('directionScale', v)}
            />
          </label>
          <label>
            Noise scale
            <NumericInput
              {disabled}
              ariaLabel="Diffusion noise scale"
              spec={NUMERIC_SPECS.genie3.noiseScale}
              value={Number(node.params.noiseScale ?? 1.0)}
              onChange={(v) => setParam('noiseScale', v)}
            />
          </label>
          <label>
            Seed
            <NumericInput
              {disabled}
              ariaLabel="Seed"
              spec={NUMERIC_SPECS.genie3.seed}
              value={Number(node.params.seed ?? 42)}
              onChange={(v) => setParam('seed', v)}
            />
          </label>
          <label class="inline-check">
            <input
              type="checkbox"
              {disabled}
              checked={node.params.predictSequence !== false}
              onchange={(e) => setParam('predictSequence', e.currentTarget.checked)}
            />
            Predict native 1-step sequence
          </label>
        </div>
      </details>

    {:else if node.adapterId === 'web-protein-mpnn'}
      {@const fixedTokens = parseResidueTokens(node.params.fixedPositions)}
      {@const mpnnFamily = String(node.params.family ?? 'solublempnn')}
      {@const mpnnCheckpoints = MPNN_CHECKPOINTS_BY_FAMILY[mpnnFamily] ?? MPNN_CHECKPOINTS_BY_FAMILY.solublempnn}
      {@const mpnnModelName = String(node.params.modelName ?? 'v_48_020')}
      {@const mpnnAdvFields = getVisibleParamFields(manifest, node.params, 'advanced')}
      {@const mpnnHasCustomAdv =
        mpnnModelName !== 'v_48_020' ||
        Boolean(String(node.params.omitAminoAcids ?? '').trim()) ||
        Boolean(String(node.params.tiedPositions ?? '').trim()) ||
        Boolean(String(node.params.designChains ?? '').trim()) ||
        Number(node.params.backboneNoise ?? 0) > 0 ||
        Boolean(node.params.unlockInherited)}
      <label class="wide">
        Model Variant
        <select
          {disabled}
          value={mpnnFamily}
          onchange={(e) => {
            const nextFamily = e.currentTarget.value;
            const nextLabel = resolveAutoModelLabelOnChange(
              'web-protein-mpnn',
              node.label,
              nextFamily,
            );
            if (nextLabel) {
              onUpdateLabel?.(node.id, nextLabel);
            }
            const validList = MPNN_CHECKPOINTS_BY_FAMILY[nextFamily] ?? MPNN_CHECKPOINTS_BY_FAMILY.solublempnn;
            const reconciledModel = validList.some((c) => c.value === mpnnModelName)
              ? mpnnModelName
              : 'v_48_020';
            onUpdate(node.id, {
              ...node.params,
              family: nextFamily,
              modelName: reconciledModel,
            });
          }}
        >
          {#each MPNN_VARIANT_OPTIONS as v (v.id)}
            <option value={v.family}>{v.label}</option>
          {/each}
        </select>
      </label>
      <label>
        Sequences
        <NumericInput
          {disabled}
          ariaLabel="Number of sequences"
          spec={NUMERIC_SPECS['web-protein-mpnn'].numSequences}
          value={Number(node.params.numSequences ?? 2)}
          onChange={(v) => setParam('numSequences', v)}
        />
      </label>
      <label>
        Temp
        <NumericInput
          {disabled}
          ariaLabel="Sampling temperature"
          spec={NUMERIC_SPECS['web-protein-mpnn'].temperature}
          value={Number(node.params.temperature ?? 0.1)}
          onChange={(v) => setParam('temperature', v)}
        />
      </label>
      {#if upstreamBackboneCount > 1}
        {@const mpnnPerBackbone = Math.max(1, Math.min(8, Math.round(Number(node.params.numSequences ?? 2)) || 2))}
        <div class="fanout-chip full" role="status">
          <span class="fanout-dot" aria-hidden="true"></span>
          <span>
            Runs per backbone (<b>{upstreamBackboneCount} × {mpnnPerBackbone} = {upstreamBackboneCount * mpnnPerBackbone} total sequences</b> · weights loaded once)
          </span>
        </div>
      {/if}

      {#if downstreamImpacts.length > 0}
        {#each downstreamImpacts as imp (imp.targetNodeId)}
          <div class="full flow-warn-banner" role="status">
            <span>Downstream cap: <b>{imp.message}</b></span>
            {#if onSelectNode}
              <button
                type="button"
                class="mini-btn"
                onclick={() => onSelectNode?.(imp.targetNodeId)}
              >
                Inspect {imp.targetLabel}
              </button>
            {/if}
          </div>
        {/each}
      {/if}

      {#if upstreamLockSummary}
        <div
          class="source-res-badge full"
          class:is-warn={upstreamLockSummary.status === 'warning'}
          role="status"
        >
          {upstreamLockSummary.detailText}
        </div>
      {/if}

      <div class="chip-field full">
        <label>
          Fixed positions (click residues in 3D viewer or enter e.g. A10, A12-15)
          <input
            type="text"
            {disabled}
            placeholder="e.g. A5, A10-14"
            value={String(node.params.fixedPositions ?? '')}
            oninput={(e) => setParam('fixedPositions', e.currentTarget.value)}
          />
        </label>
        {#if fixedTokens.length > 0}
          <div class="res-chips">
            {#each fixedTokens as tok, i (`fix_${tok}_${i}`)}
              {@const badTok = !isValidResidueSelectorToken(tok, { allowBareChain: true })}
              <span class="res-chip" class:invalid-chip={badTok} title={badTok ? 'Expected format like A, AA, A10, or A12-15' : undefined}>
                {tok}
                <button
                  type="button"
                  class="chip-x"
                  {disabled}
                  aria-label={`Remove fixed position ${tok}`}
                  onclick={() => removeResidueTokenAt('fixedPositions', i)}
                >×</button>
              </span>
            {/each}
          </div>
        {/if}
      </div>

      <details class="adv-details full">
        <summary>
          Advanced parameters
          {#if mpnnHasCustomAdv}
            <span class="adv-badge">Custom</span>
          {/if}
        </summary>
        <div class="adv-fields">
          <SchemaParamFields
            fields={mpnnAdvFields}
            params={node.params}
            adapterId={node.adapterId}
            {disabled}
            optionOverrides={{ modelName: mpnnCheckpoints }}
            onChange={(key, value) => setParam(key, value)}
          />
        </div>
      </details>

    {:else if node.adapterId === 'localfold-af2'}
      <LocalFoldWidget
        {node}
        {disabled}
        {selectedLocalFoldMeta}
        {msaA3mDraft}
        {lfMultiDesignInfo}
        {upstreamSequences}
        hasTemplatePort={hasStructureInput}
        upstreamTemplate={hasStructureInput ? upstreamStructure : null}
        {templatePdbTextDraft}
        templateUploadError={curTemplateStatus.error}
        templateUploadSummary={curTemplateStatus.summary}
        {flowInfo}
        maxTotalFoldsSpec={MAX_TOTAL_FOLDS_SPEC}
        {onUpdate}
        {onUpdateLabel}
        onSetParam={setParam}
        onScheduleTextParam={(key, value) => scheduleTextParam(key, value)}
        onFlushPendingTextCommit={flushPendingTextCommit}
        onA3mFileUpload={handleA3mFileUpload}
        onTemplateFileUpload={handleTemplateFileUpload}
        onClearInlineTemplate={clearInlineTemplate}
        onClearTemplateMissingExpectation={clearTemplateMissingExpectation}
      />

    {:else if node.adapterId === 'code-transform'}
      <CodeParamEditor
        {node}
        {disabled}
        trustScope={scriptTrustScope}
        {onUpdate}
        onTrustLocalEdit={onTrustLocalScriptEdit}
        onOpenReview={onOpenScriptReview}
      />

    {:else if node.adapterId === 'designability-scorer'}
      {@const scorerAdvFields = getVisibleParamFields(manifest, node.params, 'advanced')}
      {@const hasCustomAdvGate =
        Number(node.params.motifRmsdThreshold ?? 1.0) !== 1.0 ||
        Number(node.params.ipaeThreshold ?? 10.0) !== 10.0 ||
        Number(node.params.ipsaeThreshold ?? 0) > 0 ||
        (node.params.targetAlignedBinderRmsdThreshold !== undefined &&
          Number(node.params.targetAlignedBinderRmsdThreshold) !== 4.0) ||
        Boolean(node.params.allowExternalReference) ||
        Boolean(node.params.strictLineage) ||
        Boolean(String(node.params.residueMapping ?? '').trim())}
      <label>
        scRMSD &lt; Å
        <NumericInput
          {disabled}
          ariaLabel="scRMSD threshold"
          spec={NUMERIC_SPECS['designability-scorer'].scRmsdThreshold}
          value={Number(node.params.scRmsdThreshold ?? 2.0)}
          onChange={(v) => setParam('scRmsdThreshold', v)}
        />
      </label>
      <label>
        pLDDT &ge;
        <NumericInput
          {disabled}
          ariaLabel="pLDDT threshold"
          spec={NUMERIC_SPECS['designability-scorer'].plddtThreshold}
          value={Number(node.params.plddtThreshold ?? 70)}
          onChange={(v) => setParam('plddtThreshold', v)}
        />
      </label>
      <details class="adv-details full">
        <summary>
          Advanced thresholds &amp; reference options
          {#if hasCustomAdvGate}
            <span class="adv-badge">Custom</span>
          {/if}
        </summary>
        <div class="adv-fields">
          <SchemaParamFields
            fields={scorerAdvFields}
            params={node.params}
            adapterId={node.adapterId}
            {disabled}
            onChange={(key, value) => setParam(key, value)}
          />
        </div>
      </details>

    {:else if manifest && (manifest.modes?.length || manifest.paramSchema?.length)}
      {@const schemaModeKey = manifest.modeParamKey}
      {@const schemaActiveMode = getActiveModeSpec(manifest, node.params)}
      {@const schemaPrimaryFields = getVisibleParamFields(manifest, node.params, 'primary').filter(
        (f) => !(manifest.modes?.length && schemaModeKey && f.key === schemaModeKey),
      )}
      {@const schemaAdvancedFields = getVisibleParamFields(manifest, node.params, 'advanced').filter(
        (f) => !(manifest.modes?.length && schemaModeKey && f.key === schemaModeKey),
      )}
      {#if manifest.modes?.length && schemaModeKey}
        <label class="full">
          Mode
          <select
            {disabled}
            value={schemaActiveMode?.id ?? manifest.modes[0].id}
            onchange={(e) => {
              const nextMode = e.currentTarget.value;
              const sanitized = sanitizeParamsOnModeSwitch(node.adapterId, node.params, nextMode);
              if (BENCHMARK_SYNC_ADAPTER_IDS.has(node.adapterId)) {
                sanitized.userEditedTask = true;
              }
              onUpdate(node.id, sanitized);
            }}
          >
            {#each manifest.modes as modeSpec (modeSpec.id)}
              <option value={modeSpec.id}>{modeSpec.label}</option>
            {/each}
          </select>
          {#if schemaActiveMode?.description}
            <span class="field-hint">{schemaActiveMode.description}</span>
          {/if}
        </label>
      {/if}
      {#if benchmarkSyncInfo}
        <div class="bench-sync-pill full" class:is-edited={benchmarkSyncInfo.state === 'edited'} role="status">
          <span class="bench-sync-lbl">
            {benchmarkSyncInfo.state === 'synced'
              ? `Synced from ${benchmarkSyncInfo.benchLabel}`
              : `Custom task · ${benchmarkSyncInfo.benchLabel}`}
          </span>
          {#if benchmarkSyncInfo.canReset}
            <button
              type="button"
              class="bench-reset-btn"
              {disabled}
              onclick={handleResetToBenchmark}
              title={`Reset task parameters and re-sync from ${benchmarkSyncInfo.benchLabel}`}
            >
              ↺ Reset to benchmark
            </button>
          {/if}
        </div>
      {/if}
      {#if siblingGeneratorIds.length > 0 && onSyncTaskToSiblings}
        <div class="full">
          <button
            type="button"
            class="sync-sib-btn"
            {disabled}
            onclick={() => onSyncTaskToSiblings?.(node.id)}
          >
            ⇄ Apply task to {siblingGeneratorIds.length} sibling generator{siblingGeneratorIds.length > 1 ? 's' : ''}
          </button>
        </div>
      {/if}
      {#if upstreamLockSummary}
        <div
          class="source-res-badge full"
          class:is-warn={upstreamLockSummary.status === 'warning'}
          role="status"
        >
          {upstreamLockSummary.detailText}
        </div>
      {/if}
      {#if schemaPrimaryFields.length > 0}
        {@const filteredPrimaryFields =
          node.adapterId === 'esmc' || node.adapterId === 'dyna1'
            ? schemaPrimaryFields.filter(
                (f) =>
                  f.key !== 'maxSequences' ||
                  resolveSequenceCapMode(node.adapterId, node.params) === 'fixed',
              )
            : schemaPrimaryFields}
        {#if node.adapterId === 'evodiff' && (schemaActiveMode?.id ?? 'unconditional') === 'unconditional' && connectedInputSources?.sequences}
          <div class="full flow-warn-banner" role="status">
            <span>
              Wired <code>sequences</code> port (from <b>{connectedInputSources.sequences.fromLabel}</b>) is only used in <b>Masked Sequence Inpainting</b> mode.
            </span>
            <button
              type="button"
              class="mini-btn"
              {disabled}
              onclick={() => setParam('taskMode', 'infill')}
            >
              Switch to Infill
            </button>
          </div>
        {/if}
        <SchemaParamFields
          fields={filteredPrimaryFields}
          params={node.params}
          adapterId={node.adapterId}
          activeMode={schemaActiveMode?.id}
          {disabled}
          {connectedInputSources}
          onDisconnectPort={onDisconnectInputPort
            ? (portName) => onDisconnectInputPort(node.id, portName)
            : undefined}
          onChange={(key, value) => {
            if ((node.adapterId === 'esmc' || node.adapterId === 'dyna1') && key === 'maxSequences') {
              onUpdate(node.id, { ...node.params, capMode: 'fixed', maxSequences: value });
              return;
            }
            setParam(key, value);
          }}
        />
      {/if}
      {#if (node.adapterId === 'esmc' || node.adapterId === 'dyna1') && flowInfo && flowInfo.droppedCount > 0}
        <div class="full flow-warn-banner" role="status">
          <span>
            {flowInfo.isEstimate ? 'Will score ' : 'Scoring '}<b>{flowInfo.processedCount} of {flowInfo.incomingCount}</b> upstream sequences
            {#if flowInfo.dropKind === 'latency-budget'}
              (masked pass budget)
            {:else if flowInfo.capMode === 'fixed'}
              (fixed cap {flowInfo.effectiveCap})
            {:else}
              (max {flowInfo.effectiveCap})
            {/if}
          </span>
          {#if flowInfo.capMode === 'fixed'}
            <button
              type="button"
              class="mini-btn"
              {disabled}
              onclick={() =>
                onUpdate(node.id, { ...node.params, capMode: 'follow-upstream' })}
            >
              Follow upstream
            </button>
          {/if}
        </div>
      {/if}
      {#if (node.adapterId === 'esmc' || node.adapterId === 'dyna1') && flowInfo && flowInfo.processedCount > 1}
        <div class="fanout-chip full" role="status">
          <span class="fanout-dot" aria-hidden="true"></span>
          <span>
            Scores all <b>{flowInfo.processedCount} sequences</b>; {node.adapterId === 'esmc' ? 'mutation matrix, residue track, and 3D paint' : 'residue track and 3D paint'} reflect sequence #1.
          </span>
        </div>
      {/if}
      {#if downstreamImpacts.length > 0}
        {#each downstreamImpacts as imp (imp.targetNodeId)}
          <div class="full flow-warn-banner" role="status">
            <span>Downstream cap: <b>{imp.message}</b></span>
            {#if onSelectNode}
              <button
                type="button"
                class="mini-btn"
                onclick={() => onSelectNode?.(imp.targetNodeId)}
              >
                Inspect {imp.targetLabel}
              </button>
            {/if}
          </div>
        {/each}
      {/if}
      {#if schemaAdvancedFields.length > 0}
        <details class="adv-details full">
          <summary>Advanced parameters</summary>
          <div class="adv-fields">
            <SchemaParamFields
              fields={schemaAdvancedFields}
              params={node.params}
              adapterId={node.adapterId}
              activeMode={schemaActiveMode?.id}
              {disabled}
              {connectedInputSources}
              onDisconnectPort={onDisconnectInputPort
                ? (portName) => onDisconnectInputPort(node.id, portName)
                : undefined}
              onChange={(key, value) => setParam(key, value)}
            />
          </div>
        </details>
      {/if}
    {/if}
  </div>

  {#if manifest}
    <footer class="info-footer">
      <p class="desc">{manifest.description}</p>
      <div class="foot-meta">
        <span>{manifest.runtime === 'cpu-ts' ? 'Runs locally in browser (CPU)' : 'Runs locally in browser (WebGPU)'}</span>
        {#if selectedLocalFoldMeta}
          <span>· ~{selectedLocalFoldMeta.approxMB} MB ({selectedLocalFoldMeta.shortLabel})</span>
          <span>· {selectedLocalFoldMeta.license}</span>
        {:else if node.adapterId === 'rfd4-proteina' && rfd4NeedsEncoder}
          <span>· ~{(manifest.approxWeightsMB || 330) + 138} MB (trunk + encoder)</span>
          {#if manifest.licenseNote}
            <span>· {manifest.licenseNote}</span>
          {/if}
        {:else}
          {#if manifest.approxWeightsMB > 0}
            <span>· ~{manifest.approxWeightsMB} MB</span>
          {/if}
          {#if manifest.licenseNote}
            <span>· {manifest.licenseNote}</span>
          {/if}
        {/if}
      </div>
    </footer>
  {/if}
</div>

<style>
  .inspector {
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .inspector.embedded {
    background: transparent;
    border: none;
    border-radius: 0;
    padding: 12px 14px 14px;
  }
  .fields {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 12px;
    align-items: flex-start;
  }
  label {
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 11px;
    color: var(--text-muted);
  }
  label.wide {
    min-width: 180px;
    flex: 1;
  }
  .full {
    width: 100%;
  }
  label.inline-check {
    flex-direction: row;
    align-items: center;
    gap: 6px;
    padding-bottom: 6px;
    cursor: pointer;
    flex-wrap: wrap;
  }
  label.inline-check.is-muted {
    opacity: 0.72;
    cursor: not-allowed;
  }
  .chip-field {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .res-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .res-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10.5px;
    color: var(--accent-soft);
    background: var(--bg-pill);
    border: 1px solid var(--border-strong);
    border-radius: 999px;
    padding: 2px 6px 2px 8px;
  }
  .chip-x {
    background: none;
    border: none;
    color: var(--text-muted);
    cursor: pointer;
    font-size: 12px;
    line-height: 1;
    padding: 0 2px;
    border-radius: 50%;
  }
  .chip-x:hover:not(:disabled) {
    color: var(--err-strong);
  }
  .chip-x:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }
  .adv-details {
    border-top: 1px solid var(--border-subtle);
    padding-top: 8px;
    margin-top: 2px;
  }
  .adv-details summary {
    cursor: pointer;
    font-size: 11px;
    font-weight: 500;
    color: var(--text-muted);
    user-select: none;
    padding: 2px 0;
  }
  .adv-details summary:hover {
    color: var(--text-primary);
  }
  .adv-fields {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 12px;
    align-items: flex-start;
    margin-top: 10px;
  }
  input[type='text'],
  select,
  textarea {
    background: var(--bg-input);
    color: var(--text-primary);
    border: 1px solid var(--border-strong);
    border-radius: 5px;
    padding: 6px 8px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12px;
  }
  .input-error {
    border-color: var(--err-strong) !important;
  }
  .field-hint {
    font-size: 10.5px;
    line-height: 1.35;
    color: var(--text-dim);
  }
  .field-hint.err {
    color: var(--err-strong);
  }
  .field-hint.ok {
    color: var(--ok-text, #10b981);
  }
  .res-chip.invalid-chip {
    border-color: var(--err-strong);
    color: var(--err-strong);
    background: color-mix(in srgb, var(--err-strong) 10%, transparent);
  }
  .pdb-fetch-wrap {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .field-lbl {
    font-size: 11px;
    color: var(--text-muted);
  }
  .pdb-fetch-row {
    display: flex;
    gap: 6px;
    align-items: center;
  }
  .pdb-fetch-row input {
    flex: 1;
    min-width: 0;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  .fetch-btn {
    flex-shrink: 0;
    background: var(--bg-pill);
    color: var(--accent-soft);
    border: 1px solid var(--accent);
    border-radius: 5px;
    padding: 6px 11px;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    font-family: inherit;
    white-space: nowrap;
  }
  .fetch-btn:hover:not(:disabled) {
    background: var(--accent);
    color: #fff;
  }
  .fetch-btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .quick-chips {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px;
  }
  .quick-lbl {
    font-size: 10px;
    color: var(--text-dim);
    margin-right: 2px;
  }
  .quick-chip {
    background: var(--bg-surface-2);
    color: var(--text-secondary);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 2px 7px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
    cursor: pointer;
  }
  .quick-chip:hover:not(:disabled) {
    border-color: var(--accent);
    color: var(--text-primary);
  }
  .quick-chip:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .bench-match-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
    padding: 5px 8px;
    border-radius: 6px;
    background: var(--bg-pill);
    border: 1px solid color-mix(in srgb, var(--accent) 42%, var(--border-strong));
    font-size: 10.5px;
    color: var(--text-secondary);
  }
  .bench-match-hint {
    line-height: 1.3;
  }
  .bench-apply-btn {
    background: var(--bg-surface);
    color: var(--accent-soft);
    border: 1px solid var(--accent);
    border-radius: 999px;
    padding: 2px 9px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }
  .bench-apply-btn:hover:not(:disabled) {
    background: var(--accent);
    color: #fff;
  }
  .bench-apply-btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .bench-sync-pill {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
    padding: 4px 8px;
    border-radius: 6px;
    background: var(--ok-bg);
    border: 1px solid var(--ok-border);
    color: var(--ok-text);
    font-size: 10.5px;
    line-height: 1.3;
  }
  .bench-sync-pill.is-edited {
    background: var(--bg-surface-2);
    border-color: var(--border-strong);
    color: var(--text-secondary);
  }
  .bench-sync-lbl {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
    font-weight: 600;
  }
  .bench-reset-btn {
    background: var(--bg-surface);
    color: var(--accent-soft);
    border: 1px solid var(--border-strong);
    border-radius: 999px;
    padding: 2px 8px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }
  .bench-reset-btn:hover:not(:disabled) {
    border-color: var(--accent);
    background: var(--accent);
    color: #fff;
  }
  .bench-reset-btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .bench-pick {
    display: flex;
    flex-direction: column;
    gap: 3px;
    margin-top: 2px;
  }
  .bench-pick span {
    font-size: 10px;
    color: var(--text-dim);
  }
  textarea {
    width: 100%;
    box-sizing: border-box;
    resize: vertical;
  }
  code {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10.5px;
  }
  .info-footer {
    margin-top: 4px;
    padding-top: 10px;
    border-top: 1px solid var(--border-subtle);
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .desc {
    margin: 0;
    font-size: 11px;
    color: var(--text-dim);
    line-height: 1.45;
  }
  .foot-meta {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
    color: var(--text-dim);
    opacity: 0.85;
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }
  .sync-sib-btn {
    width: 100%;
    padding: 6px 10px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: var(--bg-pill);
    color: var(--accent-soft);
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
    text-align: center;
  }
  .sync-sib-btn:hover:not(:disabled) {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  .sync-sib-btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }
  .file-row {
    min-width: 0;
    max-width: 100%;
    overflow-wrap: anywhere;
    word-break: break-word;
  }
  .file-row input[type='file'] {
    max-width: 100%;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .filename-wrap {
    overflow-wrap: anywhere;
    word-break: break-word;
  }
  .adv-badge {
    display: inline-block;
    margin-left: 6px;
    padding: 1px 6px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 9.5px;
    font-weight: 600;
    background: var(--bg-pill);
    color: var(--accent-soft);
    border: 1px solid var(--border-strong);
    vertical-align: middle;
  }
  .source-res-badge {
    font-size: 10.5px;
    line-height: 1.4;
    padding: 5px 8px;
    border-radius: 5px;
    background: var(--ok-bg);
    color: var(--ok-text);
    border: 1px solid var(--ok-border);
    overflow-wrap: anywhere;
  }
  .source-res-badge.is-warn {
    background: var(--warn-bg);
    color: var(--warn-text);
    border-color: var(--warn-border);
  }
  .fanout-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10.5px;
    line-height: 1.4;
    padding: 5px 8px;
    border-radius: 5px;
    background: var(--bg-pill);
    color: var(--accent-soft);
    border: 1px solid var(--border-strong);
    box-sizing: border-box;
  }
  .fanout-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent);
    flex-shrink: 0;
  }
  .source-res-list {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
    margin-left: 4px;
    opacity: 0.9;
  }
  .missing-upload-card {
    display: flex;
    flex-direction: column;
    gap: 7px;
    padding: 9px 10px;
    border-radius: 6px;
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    color: var(--warn-text);
  }
  .mu-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
  }
  .mu-title {
    font-size: 11.5px;
    font-weight: 700;
  }
  .mu-sha {
    font-size: 10px;
    padding: 1px 6px;
    border-radius: 4px;
    background: rgba(0, 0, 0, 0.14);
  }
  .mu-body {
    margin: 0;
    font-size: 11px;
    line-height: 1.45;
  }
  .mu-actions {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .mu-upload-btn {
    display: inline-flex;
    flex-direction: row;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 5px;
    background: var(--accent);
    color: #fff;
    border: 1px solid var(--accent);
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
  }
  .mu-upload-btn.is-disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }
  .mu-clear-btn {
    padding: 4px 9px;
    border-radius: 5px;
    background: var(--bg-surface);
    color: var(--text-secondary);
    border: 1px solid var(--border-strong);
    font-size: 11px;
    font-weight: 500;
    cursor: pointer;
    font-family: inherit;
  }
  .mu-clear-btn:hover:not(:disabled) {
    color: var(--text-primary);
    border-color: var(--accent);
  }
  .mu-clear-btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }
  .crop-lig-warn {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 4px;
    padding: 6px 8px;
    border-radius: 6px;
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    color: var(--warn-text);
    font-size: 11px;
    line-height: 1.35;
  }
  .flow-warn-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 10.5px;
    color: var(--warn-text);
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    padding: 6px 8px;
    border-radius: 5px;
  }
  .flow-warn-banner .mini-btn {
    background: var(--bg-surface);
    color: var(--text-primary);
    border: 1px solid var(--border-strong);
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 10.5px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    cursor: pointer;
  }
</style>
