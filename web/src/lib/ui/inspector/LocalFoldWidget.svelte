<script lang="ts">
  import { ESMFOLD2_STEPS, LOCALFOLD_MODEL_OPTIONS } from '$lib/engine/registry';
  import {
    BIOEMU2_DEFAULT_LAG_NS,
    BIOEMU2_DEFAULT_PROPAGATION_STEPS,
    BIOEMU2_DEFAULT_RECYCLES,
    BIOEMU2_DEFAULT_SAMPLES,
    BIOEMU2_DEFAULT_STEPS,
    BIOEMU2_DEFAULT_TRAJECTORIES,
    BIOEMU2_LAG_PRESETS_NS,
    BIOEMU2_MAX_PROPAGATION_STEPS,
    BIOEMU2_MAX_RECYCLES,
    BIOEMU2_MAX_TRAJECTORIES,
    BIOEMU2_STEPS,
    BIOEMU2_UPSTREAM_STEPS,
    formatBioemu2LagNs,
    type Bioemu2Mode,
  } from '$lib/engine/bioemu2-constants';
  import { sanitizeParamsOnModeSwitch, switchBioemu2Mode } from '$lib/engine/graph-utils';
  import { resolveSequenceCapMode, type NodeFlowInfo } from '$lib/engine/batch-flow';
  import {
    parseCandidatePolymerChains,
    parseCandidateProteinChains,
    validateAndParseA3mText,
  } from '$lib/engine/localfold-msa';
  import {
    alignQueryToTemplate,
    estimateRnaTemplateCoverage,
    getLocalFoldTemplateDialectPolicy,
    isLocalFoldTemplateCapable,
    localFoldTemplateFamily,
    parseRnaTemplateStructure,
    parseTemplateStructure,
    resolveAf3PolymerChainIds,
    resolveLocalFoldTemplateSource,
    suggestTemplateCapableModel,
    validateDotBracketSecondaryStructure,
  } from '$lib/engine/localfold-template';
  import {
    NUMERIC_SPECS,
    validateHoloLigandCcdCodes,
    validateHoloNucleicSequences,
    type NumericFieldSpec,
  } from '$lib/engine/param-validation';
  import {
    resolveAutoModelLabelOnChange,
    resolveSequenceSetUnit,
  } from '../node-display-helpers';
  import NumericInput from '../NumericInput.svelte';
  import type { MsaMode, SequenceSet, StructureArtifact, WorkflowNode } from '$lib/engine/types';

  interface Props {
    node: WorkflowNode;
    disabled?: boolean;
    selectedLocalFoldMeta: (typeof LOCALFOLD_MODEL_OPTIONS)[number] | null;
    msaA3mDraft: string;
    lfMultiDesignInfo: { backboneCount: number; sequenceCount: number | null } | null;
    upstreamSequences: SequenceSet | null;
    hasTemplatePort?: boolean;
    upstreamTemplate?: StructureArtifact | null;
    templatePdbTextDraft?: string;
    templateUploadError?: string | null;
    templateUploadSummary?: string | null;
    flowInfo?: NodeFlowInfo | null;
    maxTotalFoldsSpec: NumericFieldSpec;
    onUpdate: (nodeId: string, params: Record<string, unknown>) => void;
    onUpdateLabel?: (nodeId: string, label: string) => void;
    onSetParam: (key: string, value: unknown) => void;
    onScheduleTextParam: (key: 'msaA3mText' | 'templatePdbText', value: string) => void;
    onFlushPendingTextCommit: () => { nodeId: string; params: Record<string, unknown> } | null | void;
    onA3mFileUpload: (ev: Event) => void;
    onTemplateFileUpload?: (ev: Event) => void;
    onClearInlineTemplate?: () => void;
    onClearTemplateMissingExpectation?: () => void;
  }

  let {
    node,
    disabled = false,
    selectedLocalFoldMeta,
    msaA3mDraft,
    lfMultiDesignInfo,
    upstreamSequences,
    hasTemplatePort = false,
    upstreamTemplate = null,
    templatePdbTextDraft = '',
    templateUploadError = null,
    templateUploadSummary = null,
    flowInfo = null,
    maxTotalFoldsSpec,
    onUpdate,
    onUpdateLabel = undefined,
    onSetParam,
    onScheduleTextParam,
    onFlushPendingTextCommit,
    onA3mFileUpload,
    onTemplateFileUpload = undefined,
    onClearInlineTemplate = undefined,
    onClearTemplateMissingExpectation = undefined,
  }: Props = $props();

  function commitPatch(patch: Record<string, unknown>) {
    const flushed = onFlushPendingTextCommit();
    const baseParams = flushed && flushed.nodeId === node.id ? flushed.params : node.params;
    onUpdate(node.id, { ...baseParams, ...patch });
  }

  function localFoldMaxRecycles(modelId: string, family: string): number {
    if (family === 'bioemu2') return BIOEMU2_MAX_RECYCLES;
    return modelId === 'mol1' || family === 'af2-multimer' ? 20 : 10;
  }

  function localFoldDefaultRecyclesHint(modelId: string, family: string): string {
    if (family === 'bioemu2') return 'Upstream default: 3 (4 trunk passes; max 3)';
    if (family === 'af2-multimer') return 'Upstream default: 20 (max 20)';
    if (modelId === 'mol1') return 'Upstream default: 10 (max 20)';
    if (modelId === 'nucleo1') return 'Upstream default: 9 (10 trunk passes; max 10)';
    if (family === 'af3') return 'Upstream default: 10 (max 10)';
    return 'Upstream default: 3 (max 10)';
  }

  function formatLocalFoldMsaBadge(modeRaw: unknown): string {
    const mode = String(modeRaw ?? 'single') as MsaMode;
    if (mode === 'mmseqs2') return 'MMseqs2 MSA';
    if (mode === 'target-only') return 'Target-only MSA';
    if (mode === 'a3m') return 'Custom .a3m MSA';
    return 'Single-sequence (no MSA)';
  }

  type A3mLiveCheck =
    | { status: 'empty' }
    | { status: 'ok'; seqCount: number; distinctDepth: number; queryLength: number }
    | { status: 'error'; message: string };

  let lfModelId = $derived(String(node.params.model ?? 'monomer').trim());
  let lfCapMode = $derived(resolveSequenceCapMode('localfold-af2', node.params));
  let lfMeta = $derived(selectedLocalFoldMeta ?? LOCALFOLD_MODEL_OPTIONS[0]);
  let lfMsaMode = $derived(String(node.params.msaMode ?? 'single') as MsaMode);
  let lfMaxRecycles = $derived(localFoldMaxRecycles(lfModelId, lfMeta.family));
  let lfRecyclesSpec = $derived({
    ...NUMERIC_SPECS['localfold-af2'].recycles,
    max: lfMaxRecycles,
  });
  let lfDefaultTol = $derived(lfMeta.family === 'af2-multimer' ? 0.5 : 0);
  let lfTolSpec = $derived({
    min: 0,
    max: 5,
    step: 0.1,
    integer: false,
    defaultValue: lfDefaultTol,
    unit: 'Å',
  });
  let lfA3mCheck = $derived.by((): A3mLiveCheck | null => {
    if (lfMsaMode !== 'a3m') return null;
    if (!msaA3mDraft.trim()) return { status: 'empty' };
    let expectedChains: string[] | undefined;
    let expectedChainKinds: Array<'protein' | 'rna' | 'dna'> | undefined;
    let preserveUracil = lfModelId === 'nucleo1';
    if (upstreamSequences?.candidates?.length === 1) {
      const c = upstreamSequences.candidates[0];
      const parsedCand = parseCandidatePolymerChains(
        c.sequence,
        c.chainLengths,
        c.chainKinds,
        c.polymerType ?? upstreamSequences.polymerType,
      );
      if (parsedCand.chainSeqs.length > 0) {
        expectedChains = parsedCand.chainSeqs;
        expectedChainKinds = parsedCand.chainKinds;
        preserveUracil = parsedCand.chainKinds.includes('rna');
      }
    }
    const extraDnaSeqs =
      lfMeta.family === 'af3'
        ? String(node.params.dnaSequences ?? '')
            .split(/[:,;\s]+/)
            .map((s) => s.toUpperCase().replace(/[^ACGTN]/g, ''))
            .filter(Boolean)
        : [];
    const extraRnaSeqs =
      lfMeta.family === 'af3'
        ? String(node.params.rnaSequences ?? '')
            .split(/[:,;\s]+/)
            .map((s) => s.toUpperCase().replace(/[^ACGUN]/g, ''))
            .filter(Boolean)
        : [];
    try {
      const parsed = validateAndParseA3mText(msaA3mDraft, expectedChains, {
        preserveUracil,
        ...(expectedChainKinds ? { chainKinds: expectedChainKinds } : {}),
        ...(extraDnaSeqs.length > 0 ? { extraDnaSeqs } : {}),
        ...(extraRnaSeqs.length > 0 ? { extraRnaSeqs } : {}),
      });
      return {
        status: 'ok',
        seqCount: parsed.depth,
        distinctDepth: parsed.distinctDepth,
        queryLength: parsed.length,
      };
    } catch (err) {
      return {
        status: 'error',
        message: err instanceof Error ? err.message : String(err),
      };
    }
  });
  let lfHasHoloContext = $derived(
    Boolean(String(node.params.ligandCcdCodes ?? '').trim()) ||
      Boolean(String(node.params.dnaSequences ?? '').trim()) ||
      Boolean(String(node.params.rnaSequences ?? '').trim()) ||
      (lfMeta.family === 'bioemu2' && Boolean(String(node.params.ligandSmiles ?? '').trim())),
  );
  let lfHoloCcdCheck = $derived(validateHoloLigandCcdCodes(node.params.ligandCcdCodes));
  let lfHoloDnaCheck = $derived(validateHoloNucleicSequences(node.params.dnaSequences, 'dna'));
  let lfHoloRnaCheck = $derived(validateHoloNucleicSequences(node.params.rnaSequences, 'rna'));

  // U16: Keep Holo accordion open while the user edits or clears fields (never force-collapse mid-edit)
  let holoDetailsOpen = $state(false);
  let lastHoloNodeId = $state('');
  let prevHasHoloContext = $state(false);

  $effect(() => {
    if (node.id !== lastHoloNodeId) {
      lastHoloNodeId = node.id;
      holoDetailsOpen = lfHasHoloContext;
      prevHasHoloContext = lfHasHoloContext;
    } else if (lfHasHoloContext && !prevHasHoloContext) {
      holoDetailsOpen = true;
      prevHasHoloContext = true;
    } else if (!lfHasHoloContext && prevHasHoloContext) {
      prevHasHoloContext = false;
    }
  });
  let lfIsBioemu2 = $derived(lfMeta.family === 'bioemu2');
  let lfBioemu2Steps = $derived(Number(node.params.diffusionSteps ?? BIOEMU2_DEFAULT_STEPS));
  // Keep a hand-edited / imported step count selectable alongside the preset dial.
  let lfBioemu2StepOptions = $derived(
    (BIOEMU2_STEPS as readonly number[]).includes(lfBioemu2Steps)
      ? [...BIOEMU2_STEPS]
      : [...BIOEMU2_STEPS, lfBioemu2Steps].sort((a, b) => a - b),
  );
  let lfBioemu2Mode = $derived<Bioemu2Mode>(
    node.params.bioemu2Mode === 'structure' || node.params.bioemu2Mode === 'propagation'
      ? node.params.bioemu2Mode
      : 'equilibrium',
  );
  // MD propagation reads the template port / inline upload as its starting structure x0.
  let lfIsPropagation = $derived(lfIsBioemu2 && lfBioemu2Mode === 'propagation');
  let lfTrajectoriesSpec = $derived({
    ...NUMERIC_SPECS['localfold-af2'].numSamples,
    max: BIOEMU2_MAX_TRAJECTORIES,
    defaultValue: BIOEMU2_DEFAULT_TRAJECTORIES,
  });
  let lfTrajectories = $derived(Number(node.params.numSamples ?? BIOEMU2_DEFAULT_TRAJECTORIES));
  let lfPropagationSteps = $derived(
    Number(node.params.propagationSteps ?? BIOEMU2_DEFAULT_PROPAGATION_STEPS),
  );
  let lfLagNs = $derived(Number(node.params.propagationLagNs ?? BIOEMU2_DEFAULT_LAG_NS));
  let lfIsTemplateCapable = $derived(isLocalFoldTemplateCapable(lfModelId));
  let lfTemplateFamily = $derived(localFoldTemplateFamily(lfModelId));
  let lfIsNucleo = $derived(lfModelId === 'nucleo1');
  let lfSecondaryStructure = $derived(String(node.params.secondaryStructure ?? ''));
  let lfSecondaryStructureCheck = $derived.by(() => {
    if (!lfIsNucleo || !lfSecondaryStructure.trim()) return null;
    const rep = upstreamSequences?.candidates?.[0];
    let expectedLengths: number[] | undefined;
    if (rep) {
      const parsedCand = parseCandidatePolymerChains(
        rep.sequence,
        rep.chainLengths,
        rep.chainKinds,
        rep.polymerType ?? upstreamSequences?.polymerType,
      );
      const extraDna = String(node.params.dnaSequences ?? '')
        .split(/[:,;\s]+/)
        .map((s) => s.replace(/[^ACGTN]/gi, ''))
        .filter(Boolean)
        .map((s) => s.length);
      const extraRna = String(node.params.rnaSequences ?? '')
        .split(/[:,;\s]+/)
        .map((s) => s.replace(/[^ACGUN]/gi, ''))
        .filter(Boolean)
        .map((s) => s.length);
      const all = [...parsedCand.chainLengths, ...extraDna, ...extraRna].filter((l) => l > 0);
      if (all.length > 0) expectedLengths = all;
    }
    return validateDotBracketSecondaryStructure(lfSecondaryStructure, expectedLengths);
  });
  let hasConnectedTemplatePort = $derived(Boolean(hasTemplatePort));
  let hasInlineTemplate = $derived(templatePdbTextDraft.trim().length > 0);
  let expectedTemplateSha = $derived(String(node.params.expectedTemplateSha256 ?? '').trim());
  let expectedTemplateName = $derived(
    String(node.params.expectedTemplateFilename ?? node.params.templateFilename ?? '').trim(),
  );
  let hasMissingTemplateUpload = $derived(
    !hasConnectedTemplatePort &&
      (Boolean(node.params.missingTemplateUpload) || Boolean(expectedTemplateSha)),
  );
  let hasAnyTemplate = $derived(
    hasConnectedTemplatePort || hasInlineTemplate || hasMissingTemplateUpload,
  );
  let suggestedTemplateModel = $derived.by(() => {
    const rep = upstreamSequences?.candidates?.[0];
    const isMultimer =
      Boolean(rep?.chainLengths && rep.chainLengths.length > 1) ||
      Boolean(rep?.sequence && /[:/]/.test(rep.sequence));
    return suggestTemplateCapableModel(lfModelId, {
      isMultimer,
      hasHolo: lfHasHoloContext,
    });
  });

  type TemplatePreviewState =
    | { kind: 'none' }
    | { kind: 'pending-port' }
    | {
        kind: 'ready';
        sourceKind: 'port' | 'inline';
        format: 'pdb' | 'mmcif';
        chainCount: number;
        totalResidues: number;
        bothProvided: boolean;
        matchedResidues: number | null;
        totalQueryResidues: number | null;
        coveragePct: number | null;
        warnings: string[];
      }
    | { kind: 'error'; message: string };

  let templatePreview = $derived.by((): TemplatePreviewState => {
    if (hasConnectedTemplatePort && !upstreamTemplate && !hasInlineTemplate) {
      return { kind: 'pending-port' };
    }
    try {
      const src = resolveLocalFoldTemplateSource({
        templateInput: hasConnectedTemplatePort ? upstreamTemplate : null,
        params: {
          templatePdbText: templatePdbTextDraft,
          templateFilename: node.params.templateFilename,
          templateSpanChains: node.params.templateSpanChains,
        },
      });
      if (!src) return { kind: 'none' };
      if (lfIsPropagation) {
        // x0 is matched atom-by-atom when the node runs; here only the cheap checks.
        const granularity = hasConnectedTemplatePort ? upstreamTemplate?.atomGranularity : undefined;
        if (granularity && granularity !== 'all-atom') {
          return {
            kind: 'error',
            message: `MD propagation needs an all-atom starting structure, but the connected structure is ${granularity}. Rebuild side chains with PULCHRA or cg2all first.`,
          };
        }
        const x0 = parseTemplateStructure(src.text);
        return {
          kind: 'ready',
          sourceKind: src.sourceKind,
          format: x0.format,
          chainCount: x0.chains.length,
          totalResidues: x0.totalResidues,
          bothProvided: src.bothProvided,
          matchedResidues: null,
          totalQueryResidues: null,
          coveragePct: null,
          warnings: [...src.warnings],
        };
      }
      if (lfTemplateFamily === 'rna') {
        const parsedRna = parseRnaTemplateStructure(src.text);
        let matchedResidues: number | null = null;
        let totalQueryResidues: number | null = null;
        let coveragePct: number | null = null;
        const warnings = [...src.warnings];
        const rep = upstreamSequences?.candidates?.[0];
        if (rep) {
          const parsedCand = parseCandidatePolymerChains(
            rep.sequence,
            rep.chainLengths,
            rep.chainKinds,
            rep.polymerType ?? upstreamSequences?.polymerType,
          );
          const extraDna = String(node.params.dnaSequences ?? '')
            .split(/[:,;\s]+/)
            .map((s) => s.replace(/[^ACGTN]/gi, ''))
            .filter(Boolean)
            .map((s) => s.length);
          const extraRna = String(node.params.rnaSequences ?? '')
            .split(/[:,;\s]+/)
            .map((s) => s.replace(/[^ACGUN]/gi, ''))
            .filter(Boolean)
            .map((s) => s.length);
          const queryLengths = [...parsedCand.chainLengths, ...extraDna, ...extraRna];
          const queryKinds: Array<'protein' | 'rna' | 'dna'> = [
            ...parsedCand.chainKinds,
            ...extraDna.map(() => 'dna' as const),
            ...extraRna.map(() => 'rna' as const),
          ];
          const queryChainIds = resolveAf3PolymerChainIds(
            rep.chainIds,
            parsedCand.chainLengths.length,
            extraDna.length + extraRna.length,
          );
          if (queryLengths.some((l) => l > 0)) {
            const cov = estimateRnaTemplateCoverage(parsedRna, queryLengths, {
              queryChainKinds: queryKinds,
              queryChainIds,
            });
            matchedResidues = cov.matchedResidues;
            totalQueryResidues = cov.totalQueryResidues;
            coveragePct =
              cov.totalQueryResidues > 0 ? Math.round(cov.coverage * 100) : 0;
            warnings.push(...cov.warnings);
          }
        }
        return {
          kind: 'ready',
          sourceKind: src.sourceKind,
          format: parsedRna.format,
          chainCount: parsedRna.chains.length,
          totalResidues: parsedRna.totalC1Residues,
          bothProvided: src.bothProvided,
          matchedResidues,
          totalQueryResidues,
          coveragePct,
          warnings,
        };
      }
      const policy = getLocalFoldTemplateDialectPolicy(lfModelId);
      const parsed = parseTemplateStructure(src.text, {
        altlocFirst: policy.altlocFirst,
        arginines: lfTemplateFamily === 'af3',
      });
      let matchedResidues: number | null = null;
      let totalQueryResidues: number | null = null;
      let coveragePct: number | null = null;
      const warnings = [...src.warnings];
      const rep = upstreamSequences?.candidates?.[0];
      if (rep) {
        const parsedCand = parseCandidateProteinChains(rep.sequence, rep.chainLengths);
        const queryChains = parsedCand.chainSeqs
          .map((seq, idx) => ({
            chainId:
              rep.chainIds?.[idx]?.trim() ||
              (idx < 26 ? String.fromCharCode(65 + idx) : `C${idx + 1}`),
            sequence: seq,
          }))
          .filter((c) => c.sequence.length > 0);
        if (queryChains.length > 0) {
          const alignment = alignQueryToTemplate(queryChains, parsed);
          matchedResidues = alignment.matchedQueryResidues;
          totalQueryResidues = alignment.totalQueryResidues;
          coveragePct =
            alignment.totalQueryResidues > 0
              ? Math.round(alignment.overallCoverage * 100)
              : 0;
          warnings.push(...alignment.warnings);
        }
      }
      return {
        kind: 'ready',
        sourceKind: src.sourceKind,
        format: parsed.format,
        chainCount: parsed.chains.length,
        totalResidues: parsed.totalResidues,
        bothProvided: src.bothProvided,
        matchedResidues,
        totalQueryResidues,
        coveragePct,
        warnings,
      };
    } catch (err) {
      return {
        kind: 'error',
        message: err instanceof Error ? err.message : String(err),
      };
    }
  });
</script>

<label class="wide">
  Model
  <select
    {disabled}
    value={lfModelId}
    onchange={(e) => {
      const flushed = onFlushPendingTextCommit();
      const baseParams = flushed && flushed.nodeId === node.id ? flushed.params : node.params;
      const nextModel = e.currentTarget.value;
      const nextLabel = resolveAutoModelLabelOnChange('localfold-af2', node.label, nextModel);
      if (nextLabel) {
        onUpdateLabel?.(node.id, nextLabel);
      }
      const sanitized = sanitizeParamsOnModeSwitch('localfold-af2', baseParams, nextModel);
      onUpdate(node.id, sanitized);
    }}
  >
    <optgroup label="AlphaFold2-Class (Monomer)">
      {#each LOCALFOLD_MODEL_OPTIONS.filter((m) => m.family === 'af2') as opt (opt.id)}
        <option value={opt.id}>{opt.label}</option>
      {/each}
    </optgroup>
    <optgroup label="AlphaFold2-Multimer v3 (Complexes)">
      {#each LOCALFOLD_MODEL_OPTIONS.filter((m) => m.family === 'af2-multimer') as opt (opt.id)}
        <option value={opt.id}>{opt.label}</option>
      {/each}
    </optgroup>
    <optgroup label="AF3-Class (All-Atom)">
      {#each LOCALFOLD_MODEL_OPTIONS.filter((m) => m.family === 'af3') as opt (opt.id)}
        <option value={opt.id}>{opt.label}</option>
      {/each}
    </optgroup>
    <optgroup label="ESMFold2 Experimental Fast">
      {#each LOCALFOLD_MODEL_OPTIONS.filter((m) => m.family === 'esmfold2') as opt (opt.id)}
        <option value={opt.id}>{opt.label}</option>
      {/each}
    </optgroup>
    <optgroup label="BioEmu2 (Conformational Ensembles)">
      {#each LOCALFOLD_MODEL_OPTIONS.filter((m) => m.family === 'bioemu2') as opt (opt.id)}
        <option value={opt.id}>{opt.label}</option>
      {/each}
    </optgroup>
  </select>
  <span class="field-hint">
    {formatLocalFoldMsaBadge(lfMeta.family === 'esmfold2' ? 'single' : lfMsaMode)} · Weights: ~{lfMeta.approxMB} MB · License: {lfMeta.license}
  </span>
</label>

{#if lfIsBioemu2}
  <label class="full">
    Mode
    <select
      {disabled}
      value={lfBioemu2Mode}
      onchange={(e) => {
        const flushed = onFlushPendingTextCommit();
        const baseParams = flushed && flushed.nodeId === node.id ? flushed.params : node.params;
        onUpdate(node.id, switchBioemu2Mode(baseParams, e.currentTarget.value as Bioemu2Mode));
      }}
    >
      <option value="equilibrium">Equilibrium ensemble</option>
      <option value="structure">Structure prediction</option>
      <option value="propagation">MD Propagation</option>
    </select>
    <span class="field-hint">
      {#if lfIsPropagation}
        MD Propagation steps forward in time from an all-atom starting structure (x₀): each frame is one lag time after the previous. No confidence head (no pLDDT / PAE).
      {:else}
        Equilibrium samples the conformational ensemble; Structure sharpens sampling toward one predicted fold. No confidence head (no pLDDT / PAE).
      {/if}
    </span>
  </label>
  {#if lfIsPropagation}
    <label>
      Trajectories
      <NumericInput
        {disabled}
        ariaLabel="BioEmu2 trajectories"
        spec={lfTrajectoriesSpec}
        value={lfTrajectories}
        onChange={(v) => onSetParam('numSamples', v)}
      />
      <span class="field-hint">Independent trajectories from x₀ (1–{BIOEMU2_MAX_TRAJECTORIES}).</span>
    </label>
    <label>
      Trajectory steps
      <NumericInput
        {disabled}
        ariaLabel="BioEmu2 trajectory steps"
        spec={NUMERIC_SPECS['localfold-af2'].propagationSteps}
        value={lfPropagationSteps}
        onChange={(v) => onSetParam('propagationSteps', v)}
      />
      <span class="field-hint">
        Frames per trajectory (1–{BIOEMU2_MAX_PROPAGATION_STEPS}); {lfTrajectories} × {lfPropagationSteps} = {lfTrajectories * lfPropagationSteps} structures.
      </span>
    </label>
    <label class="full">
      Lag time (ns)
      <NumericInput
        {disabled}
        ariaLabel="BioEmu2 lag time in nanoseconds"
        spec={NUMERIC_SPECS['localfold-af2'].propagationLagNs}
        value={lfLagNs}
        onChange={(v) => onSetParam('propagationLagNs', v)}
      />
      <span class="field-hint">
        Simulated time between frames; the last frame is {formatBioemu2LagNs(lfLagNs * lfPropagationSteps)} after x₀.
      </span>
    </label>
    <div class="full lag-presets" role="group" aria-label="Lag time presets">
      {#each BIOEMU2_LAG_PRESETS_NS as preset (preset)}
        <button
          type="button"
          class="mini-btn"
          class:is-active={lfLagNs === preset}
          aria-pressed={lfLagNs === preset}
          {disabled}
          onclick={() => onSetParam('propagationLagNs', preset)}
        >
          {formatBioemu2LagNs(preset)}
        </button>
      {/each}
    </div>
  {:else}
    <label>
      Samples (conformers)
      <NumericInput
        {disabled}
        ariaLabel="BioEmu2 samples"
        spec={NUMERIC_SPECS['localfold-af2'].numSamples}
        value={Number(node.params.numSamples ?? BIOEMU2_DEFAULT_SAMPLES)}
        onChange={(v) => onSetParam('numSamples', v)}
      />
      <span class="field-hint">Conformers per sequence (1–16); each becomes its own structure.</span>
    </label>
  {/if}
  <label>
    Diffusion steps
    <select
      {disabled}
      value={lfBioemu2Steps}
      onchange={(e) => onSetParam('diffusionSteps', Number(e.currentTarget.value))}
    >
      {#each lfBioemu2StepOptions as steps (steps)}
        <option value={steps}>
          {steps} steps{steps === BIOEMU2_UPSTREAM_STEPS
            ? ' (upstream default)'
            : steps === BIOEMU2_DEFAULT_STEPS
              ? ' (default)'
              : ''}
        </option>
      {/each}
    </select>
  </label>
{/if}

{#if lfMeta.family === 'esmfold2'}
  <label>
    Diffusion schedule
    <select
      {disabled}
      value={Number(node.params.esmfold2Steps ?? ESMFOLD2_STEPS[0])}
      onchange={(e) => onSetParam('esmfold2Steps', Number(e.currentTarget.value))}
    >
      {#each ESMFOLD2_STEPS as steps (steps)}
        <option value={steps}>{steps} scheduled steps</option>
      {/each}
    </select>
    <span class="field-hint">
      Single-sequence ESM-C + all-atom diffusion. The default 15-step schedule executes 11 diffusion updates.
    </span>
  </label>
  {#if lfMsaMode !== 'single'}
    <div class="full">
      <span class="field-hint warn">This checkpoint runs in single-sequence mode without an external MSA.</span>
      <button
        type="button"
        {disabled}
        onclick={() => commitPatch({ msaMode: 'single' })}
      >
        Switch to single-sequence
      </button>
    </div>
  {/if}
{:else}
  <label class="full">
    MSA Mode
    <select
      {disabled}
      value={lfMsaMode}
      onchange={(e) => {
        onFlushPendingTextCommit();
        onSetParam('msaMode', e.currentTarget.value);
      }}
    >
      <option value="single">Single-sequence (100% local)</option>
      <option value="mmseqs2">
        {lfIsNucleo ? 'MMseqs2 MSA (protein chains only)' : 'MMseqs2 MSA (ColabFold API)'}
      </option>
      <option value="target-only">
        {lfIsNucleo
          ? 'Target-only MSA (protein chains only)'
          : 'Target-only MSA (binders — skips de novo chain)'}
      </option>
      <option value="a3m">Custom .a3m alignment (local)</option>
    </select>
    {#if lfMsaMode === 'mmseqs2' || lfMsaMode === 'target-only'}
      {#if lfIsNucleo}
        <span class="field-hint warn">
          ColabFold MMseqs2 is protein-only: protein chains in protein+RNA complexes are searched,
          while RNA chains stay single-sequence. Use Custom .a3m for RNA MSAs.
        </span>
      {:else}
        <span class="field-hint">
          Queries api.colabfold.com for evolutionary alignments; cached across candidates
        </span>
      {/if}
    {/if}
  </label>

  {#if lfMsaMode === 'a3m'}
    <div class="a3m-box full">
      <div class="a3m-head">
        <label class="mu-upload-btn a3m-upload-btn" class:is-disabled={disabled}>
          <span>↑ Upload .a3m file</span>
          <input
            type="file"
            accept=".a3m,.fas,.fasta,.txt"
            hidden
            {disabled}
            onchange={onA3mFileUpload}
          />
        </label>
        {#if lfA3mCheck && lfA3mCheck.status === 'ok'}
          {@const a3mUnit = resolveSequenceSetUnit(upstreamSequences, upstreamSequences?.candidates?.[0])}
          <span class="field-hint ok">
            ✓ {lfA3mCheck.seqCount} sequence{lfA3mCheck.seqCount === 1 ? '' : 's'} parsed{lfA3mCheck.queryLength > 0 ? ` · ${lfA3mCheck.queryLength} ${a3mUnit} query` : ''}
          </span>
        {:else if lfA3mCheck && lfA3mCheck.status === 'error'}
          <span class="field-hint err">Invalid .a3m alignment</span>
        {:else}
          <span class="field-hint warn">Paste or upload a .a3m alignment</span>
        {/if}
      </div>
      <textarea
        rows="4"
        spellcheck="false"
        class:input-error={!lfA3mCheck || lfA3mCheck.status !== 'ok'}
        aria-invalid={lfA3mCheck?.status === 'error' ? 'true' : undefined}
        {disabled}
        placeholder=">query&#10;MKTAYIAKQRQISFVK...&#10;>hit1&#10;MKTAYIAKQRQISFVK..."
        value={msaA3mDraft}
        oninput={(e) => onScheduleTextParam('msaA3mText', e.currentTarget.value)}
        onblur={onFlushPendingTextCommit}
      ></textarea>
      {#if lfA3mCheck && lfA3mCheck.status === 'error'}
        <span class="field-hint err" role="alert">{lfA3mCheck.message}</span>
      {/if}
    </div>
  {/if}

  <label>
    Recycles
    <NumericInput
      {disabled}
      ariaLabel="Recycles"
      spec={lfRecyclesSpec}
      value={Number(node.params.recycles ?? (lfIsBioemu2 ? BIOEMU2_DEFAULT_RECYCLES : 1))}
      onChange={(v) => onSetParam('recycles', v)}
    />
    <span class="field-hint">{localFoldDefaultRecyclesHint(lfModelId, lfMeta.family)}</span>
  </label>
{/if}

{#if lfMeta.family === 'af3'}
  <label>
    Diffusion steps
    <NumericInput
      {disabled}
      ariaLabel="Diffusion steps"
      spec={NUMERIC_SPECS['localfold-af2'].diffusionSteps}
      value={Number(node.params.diffusionSteps ?? 25)}
      onChange={(v) => onSetParam('diffusionSteps', v)}
    />
  </label>
{/if}

{#if lfIsNucleo}
  <label class="full">
    Secondary structure (dot-bracket)
    <input
      type="text"
      spellcheck="false"
      class:input-error={Boolean(lfSecondaryStructureCheck && !lfSecondaryStructureCheck.valid)}
      {disabled}
      placeholder="e.g. ((((....)))) or ((..[[..))..]]"
      value={lfSecondaryStructure}
      oninput={(e) => onSetParam('secondaryStructure', e.currentTarget.value)}
    />
    {#if lfSecondaryStructureCheck && !lfSecondaryStructureCheck.valid && lfSecondaryStructureCheck.error}
      <span class="field-hint err" role="alert">{lfSecondaryStructureCheck.error}</span>
    {:else if lfSecondaryStructureCheck && lfSecondaryStructureCheck.valid}
      <span class="field-hint ok">
        ✓ {lfSecondaryStructureCheck.pairCount} base pair{lfSecondaryStructureCheck.pairCount === 1 ? '' : 's'} ({lfSecondaryStructureCheck.normalized.replace(/[&:]/g, '').length} nt)
      </span>
    {:else}
      <span class="field-hint">
        Optional RNA base-pairing constraints for ContactMapModule (<code>()</code>, pseudoknots <code>[] {'{}'} &lt;&gt; Aa</code>, multi-chain <code>:</code>/<code>&amp;</code>). Leave blank for unconditioned folding.
      </span>
    {/if}
  </label>
{/if}

<label>
  Batch limit
  <select
    {disabled}
    value={lfCapMode}
    onchange={(e) => {
      const nextMode = e.currentTarget.value === 'fixed' ? 'fixed' : 'follow-upstream';
      commitPatch({ capMode: nextMode });
    }}
  >
    <option value="follow-upstream">Follow upstream (≤8)</option>
    <option value="fixed">Fixed cap</option>
  </select>
</label>

{#if lfCapMode === 'fixed'}
  <label>
    Max seqs to fold
    <NumericInput
      {disabled}
      ariaLabel="Max sequences to fold"
      spec={NUMERIC_SPECS['localfold-af2'].maxSequences}
      value={Number(node.params.maxSequences ?? 2)}
      onChange={(v) => commitPatch({ capMode: 'fixed', maxSequences: v })}
    />
  </label>
{/if}

{#if flowInfo && flowInfo.droppedCount > 0}
  <div class="full lf-warn-banner" role="status">
    <span>
      {flowInfo.isEstimate ? 'Will fold ' : 'Folding '}<b>{flowInfo.processedCount} of {flowInfo.incomingCount}</b> upstream sequences
      {#if flowInfo.dropKind === 'cap-campaign'}
        (campaign cap {flowInfo.maxTotalFolds ?? 16})
      {:else if flowInfo.capMode === 'fixed'}
        (fixed cap {flowInfo.effectiveCap})
      {:else}
        (max {flowInfo.effectiveCap}/backbone)
      {/if}
    </span>
    {#if flowInfo.dropKind === 'cap-campaign' && flowInfo.incomingCount <= 64}
      <button
        type="button"
        class="mini-btn"
        {disabled}
        onclick={() =>
          onSetParam('maxTotalFolds', Math.min(64, flowInfo.incomingCount))}
      >
        Raise cap to {Math.min(64, flowInfo.incomingCount)}
      </button>
    {:else if flowInfo.capMode === 'fixed'}
      <button
        type="button"
        class="mini-btn"
        {disabled}
        onclick={() => commitPatch({ capMode: 'follow-upstream' })}
      >
        Fold all{flowInfo.incomingCount <= 8 ? ` ${flowInfo.incomingCount}` : ''} (auto)
      </button>
    {/if}
  </div>
{:else if lfMultiDesignInfo}
  {@const lfPerBackboneCap = lfCapMode === 'follow-upstream' ? 8 : Math.max(1, Math.min(8, Math.round(Number(node.params.maxSequences ?? 2)) || 2))}
  {@const lfCampaignCap = Math.max(1, Math.min(64, Math.round(Number(node.params.maxTotalFolds ?? 16)) || 16))}
  {@const lfPlanned = Math.min(
    lfCampaignCap,
    lfMultiDesignInfo.backboneCount * lfPerBackboneCap,
    lfMultiDesignInfo.sequenceCount ?? lfCampaignCap,
  )}
  <div class="fanout-chip full" role="status">
    <span class="fanout-dot" aria-hidden="true"></span>
    <span>
      <b>{lfMultiDesignInfo.backboneCount} backbones</b>
      {#if lfMultiDesignInfo.sequenceCount !== null}
        → {lfMultiDesignInfo.sequenceCount} sequences
      {/if}
      → up to <b>{lfPlanned} refold{lfPlanned === 1 ? '' : 's'}</b>
      (≤{lfPerBackboneCap}/backbone, cap {lfCampaignCap})
    </span>
  </div>
{:else if flowInfo && flowInfo.incomingCount > 1 && lfCapMode === 'follow-upstream'}
  <div class="fanout-chip full" role="status">
    <span class="fanout-dot" aria-hidden="true"></span>
    <span>
      Following upstream: {flowInfo.isEstimate ? '~' : ''}<b>{flowInfo.processedCount} sequence{flowInfo.processedCount === 1 ? '' : 's'}</b> will be folded sequentially (weights loaded once).
    </span>
  </div>
{:else if upstreamSequences && lfCapMode === 'fixed' && upstreamSequences.candidates.length > Math.max(1, Math.min(8, Math.round(Number(node.params.maxSequences ?? 2)) || 2))}
  {@const lfCapNow = Math.max(1, Math.min(8, Math.round(Number(node.params.maxSequences ?? 2)) || 2))}
  {@const lfUpCount = upstreamSequences.candidates.length}
  <div class="full lf-warn-banner" role="status">
    <span>Folding <b>{lfCapNow} of {lfUpCount}</b> upstream sequences</span>
    <button
      type="button"
      class="mini-btn"
      {disabled}
      onclick={() => commitPatch({ capMode: 'follow-upstream' })}
    >
      Follow upstream
    </button>
  </div>
{/if}

{#if lfMeta.nonCommercial}
  <div class="full lf-warn-note">
    AlphaFold 3 weights are subject to DeepMind's Non-Commercial Academic Terms. For permissive open weights, use <b>RoseTTAFold3</b> (BSD-3), <b>Boltz-2</b> (MIT), or <b>OpenBind-0</b> (Apache-2.0).
  </div>
{/if}

{#if hasAnyTemplate && !lfIsTemplateCapable && !lfIsPropagation}
  <div class="full lf-err-banner" role="alert">
    <span>
      <b>{lfMeta.shortLabel}</b> is template-free and cannot use structural templates.
    </span>
    {#if lfIsBioemu2}
      <button
        type="button"
        class="mini-btn"
        {disabled}
        onclick={() => {
          const flushed = onFlushPendingTextCommit();
          const baseParams = flushed && flushed.nodeId === node.id ? flushed.params : node.params;
          onUpdate(node.id, switchBioemu2Mode(baseParams, 'propagation'));
        }}
      >
        Use as MD starting structure
      </button>
    {/if}
    <button
      type="button"
      class="mini-btn"
      {disabled}
      onclick={() => {
        const flushed = onFlushPendingTextCommit();
        const baseParams = flushed && flushed.nodeId === node.id ? flushed.params : node.params;
        const nextLabel = resolveAutoModelLabelOnChange(
          'localfold-af2',
          node.label,
          suggestedTemplateModel.modelId,
        );
        if (nextLabel) {
          onUpdateLabel?.(node.id, nextLabel);
        }
        onUpdate(
          node.id,
          sanitizeParamsOnModeSwitch('localfold-af2', baseParams, suggestedTemplateModel.modelId),
        );
      }}
    >
      Switch to {suggestedTemplateModel.label}
    </button>
  </div>
{/if}

{#if !lfIsBioemu2 || hasAnyTemplate || lfIsPropagation}
<details class="adv-details full" open={hasAnyTemplate || lfIsPropagation}>
  <summary>
    {lfIsPropagation ? 'Starting structure (x₀)' : 'Structural template (PDB / mmCIF)'}
    {#if hasConnectedTemplatePort}
      <span class="adv-badge">Port</span>
    {:else if hasMissingTemplateUpload}
      <span class="adv-badge">Missing</span>
    {:else if hasInlineTemplate}
      <span class="adv-badge">Inline</span>
    {/if}
  </summary>
  <div class="adv-fields tpl-fields">
    {#if lfIsPropagation}
      {#if hasAnyTemplate}
        <span class="field-hint full">
          Trajectories start from this structure. It must be all-atom and match the sequence (and any ligands) of this node.
        </span>
      {:else}
        <span class="field-hint warn full" role="alert">
          No starting structure yet: connect a Fold, PULCHRA, cg2all, or PDB node to the <code>template</code> port, or upload a PDB / mmCIF below. It must be all-atom and match the sequence.
        </span>
      {/if}
    {/if}
    {#if hasConnectedTemplatePort}
      <div class="full tpl-port-banner" role="status">
        <span>
          Connected <code>template</code> port:
          <b>{upstreamTemplate?.label || 'Waiting for upstream structure'}</b>
        </span>
        {#if hasInlineTemplate}
          <span class="field-hint">
            Wired <code>template</code> port overrides inline template text.
          </span>
          {#if onClearInlineTemplate}
            <button
              type="button"
              class="mini-btn"
              {disabled}
              onclick={onClearInlineTemplate}
            >
              Clear inline template
            </button>
          {/if}
        {/if}
      </div>
    {/if}

    {#if hasMissingTemplateUpload}
      <div class="missing-upload-card full" role="alert">
        <div class="mu-head">
          <span class="mu-title">⚠ Missing Shared Template</span>
          {#if expectedTemplateSha}
            <code class="mu-sha" title={`Expected SHA-256: ${expectedTemplateSha}`}>
              SHA-256 {expectedTemplateSha.slice(0, 12)}…
            </code>
          {/if}
        </div>
        <p class="mu-body">
          This shared recipe expects inline template
          {#if expectedTemplateName}
            <code class="filename-wrap">{expectedTemplateName}</code>
          {:else}
            an omitted PDB/mmCIF structure
          {/if}. Re-upload the matching file or clear the expectation.
        </p>
        <div class="mu-actions">
          <label class="mu-upload-btn" class:is-disabled={disabled}>
            <span>Re-upload matching file</span>
            <input
              type="file"
              accept=".pdb,.cif,.mmcif,.ent,.txt"
              hidden
              {disabled}
              onchange={onTemplateFileUpload}
            />
          </label>
          {#if onClearTemplateMissingExpectation}
            <button
              type="button"
              class="mu-clear-btn"
              {disabled}
              onclick={onClearTemplateMissingExpectation}
            >
              Clear expectation
            </button>
          {/if}
        </div>
      </div>
    {/if}

    <div class="a3m-box full">
      {#if !hasConnectedTemplatePort}
      <div class="a3m-head">
        <label class="mu-upload-btn a3m-upload-btn" class:is-disabled={disabled}>
          <span>↑ Upload .pdb / .cif</span>
          <input
            type="file"
            accept=".pdb,.cif,.mmcif,.ent,.txt"
            hidden
            {disabled}
            onchange={onTemplateFileUpload}
          />
        </label>
        {#if (hasInlineTemplate || Boolean(String(node.params.templateFilename ?? '').trim()) || Boolean(node.params.missingTemplateUpload)) && onClearInlineTemplate}
          <button
            type="button"
            class="mini-btn"
            {disabled}
            onclick={onClearInlineTemplate}
          >
            Clear inline
          </button>
        {/if}
        {#if node.params.templateFilename}
          <span class="field-hint filename-wrap">{String(node.params.templateFilename)}</span>
        {/if}
      </div>
      <textarea
        rows="3"
        spellcheck="false"
        class:input-error={templatePreview.kind === 'error' || Boolean(templateUploadError)}
        {disabled}
        placeholder={lfIsPropagation
          ? 'All-atom PDB ATOM or mmCIF _atom_site starting structure (used when no template port is wired)…'
          : lfTemplateFamily === 'rna'
            ? "Optional inline RNA PDB or mmCIF template with C1' atoms (used when no template port is wired)…"
            : 'Optional inline PDB ATOM or mmCIF _atom_site template (used when no template port is wired)…'}
        value={templatePdbTextDraft}
        oninput={(e) => onScheduleTextParam('templatePdbText', e.currentTarget.value)}
        onblur={onFlushPendingTextCommit}
      ></textarea>
      {#if templateUploadError}
        <span class="field-hint err">{templateUploadError}</span>
      {:else if templateUploadSummary}
        <span class="field-hint ok">✓ {templateUploadSummary}</span>
      {/if}
      {/if}
      {#if templatePreview.kind === 'error'}
        <span class="field-hint err" role="alert">{templatePreview.message}</span>
      {:else if templatePreview.kind === 'pending-port'}
        <span class="field-hint">
          {lfIsPropagation ? 'Starting structure' : 'Template'} will be resolved when the upstream structure runs.
        </span>
      {:else if templatePreview.kind === 'ready'}
        <span class="field-hint ok">
          ✓ {templatePreview.format.toUpperCase()} ({templatePreview.sourceKind}) ·
          {templatePreview.chainCount} chain{templatePreview.chainCount === 1 ? '' : 's'},
          {templatePreview.totalResidues} {lfTemplateFamily === 'rna' ? "C1' nt" : 'residues'}
          {#if templatePreview.matchedResidues !== null && templatePreview.totalQueryResidues !== null}
            · Matched {templatePreview.matchedResidues}/{templatePreview.totalQueryResidues} ({templatePreview.coveragePct}%)
          {/if}
        </span>
        {#if templatePreview.warnings.length > 0}
          <span class="field-hint warn">{templatePreview.warnings[0]}</span>
        {/if}
      {/if}
    </div>

    {#if lfTemplateFamily === 'af2-multimer' || lfTemplateFamily === 'af3'}
      <label class="checkbox-row full">
        <input
          type="checkbox"
          {disabled}
          checked={node.params.templateSpanChains !== false}
          onchange={(e) => onSetParam('templateSpanChains', e.currentTarget.checked)}
        />
        <span>Preserve inter-chain template geometry (<code>templateSpanChains</code>)</span>
      </label>
    {:else if lfTemplateFamily === 'rna'}
      <span class="field-hint full">
        Nucleo reads RNA <code>C1'</code> 3D coordinates from PDB or mmCIF templates via <code>RnaTemplateEmbedder</code> (matched by chain ID and 1-based residue number).
      </span>
    {:else if lfTemplateFamily === 'af2-monomer'}
      <span class="field-hint full">
        AF2 Monomer Models 1–2 always preserve all pair geometry; cross-chain template masking (<code>templateSpanChains</code>) requires AF2-Multimer or an AF3-family model.
      </span>
    {/if}
  </div>
</details>
{/if}

{#if lfMeta.family === 'af3' || lfMeta.family === 'esmfold2' || lfIsBioemu2}
  <details class="adv-details full" bind:open={holoDetailsOpen}>
    <summary>
      {lfIsBioemu2 ? 'Ligands (CCD / SMILES) & nucleic acids' : 'Holo co-folding (ligands / DNA / RNA)'}
      {#if lfHasHoloContext}
        <span class="adv-badge">Active</span>
      {/if}
    </summary>
    <div class="adv-fields">
      <label class="full">
        Ligand CCD codes
        <input
          type="text"
          class:input-error={!lfHoloCcdCheck.valid}
          aria-invalid={!lfHoloCcdCheck.valid ? 'true' : undefined}
          {disabled}
          placeholder="e.g. SAM, ZN, ATP"
          value={String(node.params.ligandCcdCodes ?? '')}
          oninput={(e) => onSetParam('ligandCcdCodes', e.currentTarget.value)}
        />
        {#if !lfHoloCcdCheck.valid && lfHoloCcdCheck.error}
          <span class="field-hint err" role="alert">{lfHoloCcdCheck.error}</span>
        {:else}
          <span class="field-hint">Comma-separated PDB Chemical Component Dictionary (CCD) IDs.</span>
        {/if}
      </label>
      {#if lfIsBioemu2}
        <label class="full">
          Ligand SMILES
          <input
            type="text"
            spellcheck="false"
            {disabled}
            placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O"
            value={String(node.params.ligandSmiles ?? '')}
            oninput={(e) => onSetParam('ligandSmiles', e.currentTarget.value)}
          />
          <span class="field-hint">Separate multiple ligands with ; , or a space. Each costs one token per heavy atom.</span>
        </label>
      {/if}
      <label class="full">
        DNA sequences
        <input
          type="text"
          class:input-error={!lfHoloDnaCheck.valid}
          aria-invalid={!lfHoloDnaCheck.valid ? 'true' : undefined}
          {disabled}
          placeholder="e.g. ACGTACGT (separate multiple chains with : or ,)"
          value={String(node.params.dnaSequences ?? '')}
          oninput={(e) => onSetParam('dnaSequences', e.currentTarget.value)}
        />
        {#if !lfHoloDnaCheck.valid && lfHoloDnaCheck.error}
          <span class="field-hint err" role="alert">{lfHoloDnaCheck.error}</span>
        {/if}
      </label>
      <label class="full">
        RNA sequences
        <input
          type="text"
          class:input-error={!lfHoloRnaCheck.valid}
          aria-invalid={!lfHoloRnaCheck.valid ? 'true' : undefined}
          {disabled}
          placeholder="e.g. AUGCAUGC (separate multiple chains with : or ,)"
          value={String(node.params.rnaSequences ?? '')}
          oninput={(e) => onSetParam('rnaSequences', e.currentTarget.value)}
        />
        {#if !lfHoloRnaCheck.valid && lfHoloRnaCheck.error}
          <span class="field-hint err" role="alert">{lfHoloRnaCheck.error}</span>
        {/if}
      </label>
    </div>
  </details>
{/if}

<details class="adv-details full">
  <summary>
    Advanced parameters
    {#if Number(node.params.maxTotalFolds ?? 16) !== 16}
      <span class="adv-badge">Cap {Number(node.params.maxTotalFolds ?? 16)}</span>
    {/if}
  </summary>
  <div class="adv-fields">
    <label>
      Max total folds
      <NumericInput
        {disabled}
        ariaLabel="Max total folds across designs"
        spec={maxTotalFoldsSpec}
        value={Number(node.params.maxTotalFolds ?? 16)}
        onChange={(v) => onSetParam('maxTotalFolds', v)}
      />
      <span class="field-hint">
        {#if lfCapMode === 'follow-upstream'}
          Campaign cap across multi-backbone batches (Follow upstream (up to 8/backbone)).
        {:else}
          Campaign cap across multi-backbone batches (round-robin up to {Math.max(1, Math.min(8, Math.round(Number(node.params.maxSequences ?? 2)) || 2))}/backbone).
        {/if}
      </span>
    </label>
    <label>
      Seed
      <NumericInput
        {disabled}
        ariaLabel="Seed"
        spec={NUMERIC_SPECS['localfold-af2'].seed}
        value={Number(node.params.seed ?? 0)}
        onChange={(v) => onSetParam('seed', v)}
      />
    </label>
    {#if lfMeta.family === 'af2' || lfMeta.family === 'af2-multimer'}
      <label>
        Early-stop tolerance (Å)
        <NumericInput
          {disabled}
          ariaLabel="Early-stop tolerance (Å)"
          spec={lfTolSpec}
          value={Number(node.params.tolerance ?? lfDefaultTol)}
          onChange={(v) => onSetParam('tolerance', v)}
        />
        <span class="field-hint">
          0 = run all recycles on AF2 monomer (0.5 Å default on AF2-Multimer).
        </span>
      </label>
    {/if}
  </div>
</details>

<style>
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
  select,
  input[type='text'],
  textarea {
    background: var(--bg-input);
    color: var(--text-body);
    border: 1px solid var(--border-strong);
    border-radius: 5px;
    padding: 5px 8px;
    font-size: 12px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
  }
  textarea {
    resize: vertical;
    width: 100%;
    box-sizing: border-box;
  }
  .input-error {
    border-color: var(--err-strong) !important;
  }
  .field-hint {
    font-size: 10.5px;
    color: var(--text-muted);
    line-height: 1.35;
  }
  .field-hint.ok {
    color: var(--ok-text);
  }
  .field-hint.warn {
    color: var(--warn-text);
  }
  .field-hint.err {
    color: var(--err-text, var(--err-strong));
  }
  .lf-err-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 10.5px;
    color: var(--err-text, #fecaca);
    background: var(--err-bg, rgba(185, 28, 28, 0.16));
    border: 1px solid var(--err-strong, #ef4444);
    padding: 6px 8px;
    border-radius: 5px;
  }
  .tpl-fields {
    flex-direction: column;
    align-items: stretch;
  }
  .tpl-port-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
    font-size: 10.5px;
    padding: 6px 8px;
    border-radius: 5px;
    background: var(--bg-pill, rgba(59, 130, 246, 0.12));
    border: 1px solid var(--border-strong);
    color: var(--text-primary);
  }
  .checkbox-row {
    display: flex;
    flex-direction: row;
    align-items: center;
    gap: 7px;
    font-size: 11px;
    color: var(--text-secondary);
    cursor: pointer;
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
  .filename-wrap {
    overflow-wrap: anywhere;
  }
  .a3m-box {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .a3m-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }
  .mu-upload-btn {
    display: inline-flex;
    flex-direction: row;
    align-items: center;
    gap: 5px;
    padding: 4px 9px;
    border-radius: 5px;
    background: var(--bg-surface-2);
    border: 1px solid var(--border-strong);
    color: var(--accent-soft);
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
  }
  .mu-upload-btn.is-disabled {
    opacity: 0.5;
    pointer-events: none;
  }
  .fanout-chip {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 11px;
    color: var(--text-secondary);
    background: var(--bg-surface-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 9px;
  }
  .fanout-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
    flex-shrink: 0;
  }
  .lf-warn-banner {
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
  .lf-warn-note {
    font-size: 10.5px;
    color: var(--warn-text);
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    padding: 6px 8px;
    border-radius: 5px;
  }
  .lag-presets {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .lag-presets .mini-btn.is-active {
    border-color: var(--accent, var(--text-primary));
    font-weight: 600;
  }
  .mini-btn {
    background: var(--bg-surface);
    color: var(--text-primary);
    border: 1px solid var(--border-strong);
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 10.5px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    cursor: pointer;
  }
  .adv-details {
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 6px 9px;
    background: var(--bg-surface-2);
  }
  .adv-details summary {
    cursor: pointer;
    font-size: 11px;
    font-weight: 600;
    color: var(--text-secondary);
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .adv-badge {
    font-size: 9.5px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    padding: 1px 6px;
    border-radius: 999px;
    background: var(--bg-pill);
    color: var(--accent-soft);
    border: 1px solid var(--border-strong);
  }
  .adv-fields {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 12px;
    margin-top: 8px;
  }
</style>
