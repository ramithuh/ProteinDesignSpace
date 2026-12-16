// Pure TypeScript composable seams for agentic workflow design tools:
//   1. `query_catalog(query?)` — search adapters, roles, ports, params, checkpoints & benchmarks
//   2. `inspect_structure(input)` — normalize chain inventory, numbering, gaps, ligands & selectors
//   3. `compile_and_validate(input)` — compile DSL/JSON/YAML/WorkflowPlan/Graph + validate + bio report
//
// Boundary rule: MUST NEVER be imported by `flow-dsl.ts` or `llms-txt.ts` (CF edge worker).
// Layer 2 rule: Composes Layer 1 (`$lib/kernel`) & Layer 2 (`$lib/engine`, `$lib/protein-ops`) cleanly.

import type { KernelPlannerRole } from '$lib/kernel';
import { classifyHetatmCompId } from '$lib/protein-ops/hetatm-policy';
import {
  getMissingBackboneResidues,
  parseStructureText,
  type ParsedStructure,
} from '$lib/protein-ops/pdb';
import { BENCHMARK_TARGETS } from './benchmarks';
import {
  validateBioCapabilities,
  validateBioCapabilitiesReport,
} from './bio-capabilities';
import {
  extractRfd4TemplateContext,
  isCrystallizationBuffer,
  verifyConditioningAgainstTemplate,
  type ConditioningDiagnostic,
  type ConditioningVerificationResult,
} from './conditioning';
import { ADAPTER_TO_SHORT, encodeGraphToFlow, parseFlowDsl, parseRecipeSafe } from './flow-dsl';
import { validateGraph } from './graph-utils';
import { computeUploadDigest } from './param-validation';
import { isLocalFoldTemplateCapable } from './localfold-template';
import { ADAPTER_REGISTRY, LOCALFOLD_MODEL_OPTIONS } from './registry';
import type {
  AdapterManifest,
  AtomGranularity,
  BioCompatibilityIssue,
  BioDiagnostic,
  BioEntityKind,
  BioValidationReport,
  CanonicalArtifact,
  InferredArtifactProfile,
  StructureArtifact,
  WorkflowGraph,
} from './types';

export type {
  BioDiagnostic,
  BioValidationReport,
  ConditioningDiagnostic,
  ConditioningVerificationResult,
  InferredArtifactProfile,
};
import {
  compileWorkflowPlanToGraph,
  getActivePlannerCatalogIndex,
  reconcilePlannedWorkflow,
  repairDraftedWorkflowFromBioFeedback,
  type WorkflowPlan,
} from './workflow-planner';

// ---------------------------------------------------------------------------
// 1. query_catalog
// ---------------------------------------------------------------------------

export interface CatalogQuery {
  role?: KernelPlannerRole;
  keyword?: string;
  adapterId?: string;
  includeParams?: boolean;
  includeBenchmarks?: boolean;
}

export interface CatalogBenchmarkSummary {
  id: string;
  label: string;
  shortLabel: string;
  category: string;
  pdbId: string;
  approxTokens: number;
  supportsGenie3: boolean;
}

export interface CatalogEntrySummary {
  id: string;
  shortCode: string;
  name: string;
  role: KernelPlannerRole;
  roles: KernelPlannerRole[];
  runtime: string;
  inputs: Record<string, { type: string | string[]; required?: boolean; multiple?: boolean }>;
  outputs: Record<string, { type: string | string[] }>;
  capabilities: string[];
  params?: Record<
    string,
    { type: string; default: unknown; range?: [number, number]; enumValues?: string[] }
  >;
  foldModels?: Array<{
    id: string;
    label: string;
    family: string;
    supportsTemplates: boolean;
    supportsHolo: boolean;
  }>;
  benchmarks?: CatalogBenchmarkSummary[];
}

const STAGE_TO_ROLE: Readonly<Record<string, KernelPlannerRole>> = {
  source: 'source',
  condition: 'conditioner',
  generate: 'generator',
  'inverse-fold': 'sequence-designer',
  fold: 'predictor',
  score: 'scorer',
};

const SPECIALIZED_ROLES_BY_ADAPTER: Readonly<Record<string, readonly KernelPlannerRole[]>> = {
  'top-k-filter': ['filter'],
  'structure-compare': ['comparator'],
  cg2all: ['optimizer'],
  pulchra: ['optimizer'],
  'artios-potts': ['sequence-designer', 'scorer'],
  'proton-pottsmpnn': ['sequence-designer', 'scorer'],
};

const BENCHMARK_RELEVANT_ADAPTERS = new Set([
  'pdb-input',
  'rfd4-proteina',
  'genie3',
  'rfd3',
  'artios-backbone',
  'protpardelle',
  'rfdiffusion',
  'boltzgen',
]);

function inferRolesForManifest(manifest: AdapterManifest): KernelPlannerRole[] {
  const specialized = SPECIALIZED_ROLES_BY_ADAPTER[manifest.id];
  const idx = getActivePlannerCatalogIndex();
  const pluginSummary = idx?.plugins.find((p) => p.id === manifest.id);
  const roles: KernelPlannerRole[] = [];
  const push = (r: KernelPlannerRole) => {
    if (!roles.includes(r)) roles.push(r);
  };
  if (specialized && specialized.length > 0) {
    for (const r of specialized) push(r);
  }
  if (pluginSummary && pluginSummary.roles.length > 0) {
    for (const r of pluginSummary.roles) push(r);
  }
  if (roles.length === 0) {
    push(STAGE_TO_ROLE[manifest.stage] ?? 'scorer');
  }
  return roles;
}

function formatManifestParams(
  manifest: AdapterManifest,
): Record<
  string,
  { type: string; default: unknown; range?: [number, number]; enumValues?: string[] }
> {
  const out: Record<
    string,
    { type: string; default: unknown; range?: [number, number]; enumValues?: string[] }
  > = {};
  for (const field of manifest.paramSchema ?? []) {
    const entry: {
      type: string;
      default: unknown;
      range?: [number, number];
      enumValues?: string[];
    } = {
      type: field.kind,
      default: field.defaultValue,
    };
    if (typeof field.min === 'number' && typeof field.max === 'number') {
      entry.range = [field.min, field.max];
    }
    if (field.options && field.options.length > 0) {
      entry.enumValues = field.options.map((o) => o.value);
    }
    out[field.key] = entry;
  }
  return out;
}

function formatFoldModels(): CatalogEntrySummary['foldModels'] {
  return LOCALFOLD_MODEL_OPTIONS.map((m) => ({
    id: m.id,
    label: m.label,
    family: m.family,
    supportsTemplates: isLocalFoldTemplateCapable(m.id),
    supportsHolo: m.family === 'af3' || m.family === 'bioemu2',
  }));
}

function formatBenchmarks(): CatalogBenchmarkSummary[] {
  return BENCHMARK_TARGETS.map((b) => ({
    id: b.id,
    label: b.name,
    shortLabel: b.shortLabel,
    category: b.category,
    pdbId: b.pdbId,
    approxTokens: b.approxTokens,
    supportsGenie3: b.supportsGenie3,
  }));
}

/**
 * Pure catalog discovery tool backed by `PlannerCatalogIndex`, `ADAPTER_REGISTRY`,
 * `LOCALFOLD_MODEL_OPTIONS`, and `BENCHMARK_TARGETS`.
 */
export function query_catalog(query: CatalogQuery = {}): CatalogEntrySummary[] {
  const idx = getActivePlannerCatalogIndex();
  const pluginById = new Map((idx?.plugins ?? []).map((p) => [p.id, p]));

  const manifests: AdapterManifest[] = [];
  if (idx && idx.plugins.length > 0) {
    for (const summary of idx.plugins) {
      const plugin = idx.getPlugin(summary.id);
      if (plugin) {
        manifests.push(plugin.manifest as unknown as AdapterManifest);
      } else if (Object.hasOwn(ADAPTER_REGISTRY, summary.id)) {
        manifests.push(ADAPTER_REGISTRY[summary.id]);
      }
    }
  } else {
    manifests.push(...Object.values(ADAPTER_REGISTRY));
  }

  let filtered = manifests;

  if (query.adapterId) {
    const target = query.adapterId.trim().toLowerCase();
    filtered = filtered.filter((m) => m.id.toLowerCase() === target);
  }

  if (query.role) {
    filtered = filtered.filter((m) => inferRolesForManifest(m).includes(query.role!));
  }

  if (query.keyword && query.keyword.trim()) {
    const q = query.keyword.trim();
    const qLower = q.toLowerCase();
    const qNorm = qLower.replace(/[^a-z0-9]+/g, '');
    const idxMatchedIds = new Set((idx?.findByKeyword(q) ?? []).map((p) => p.id));

    filtered = filtered.filter((m) => {
      if (idxMatchedIds.has(m.id)) return true;
      const plugin = idx?.getPlugin(m.id);
      const shortCode = plugin?.share?.shortCode ?? ADAPTER_TO_SHORT[m.id] ?? '';
      const searchFields = [
        m.id,
        shortCode,
        m.shortName,
        m.displayName,
        m.description,
        ...(plugin?.planner?.keywords ?? []),
        ...(plugin?.planner?.capabilities ?? []),
        ...(plugin?.catalog?.searchKeywords ?? []),
      ];
      if (m.id === 'localfold-af2') {
        for (const opt of LOCALFOLD_MODEL_OPTIONS) {
          searchFields.push(opt.id, opt.label, opt.shortLabel, opt.family);
        }
      }
      return searchFields.some((f) => {
        const fl = f.toLowerCase();
        if (fl.includes(qLower)) return true;
        return qNorm.length >= 3 && fl.replace(/[^a-z0-9]+/g, '').includes(qNorm);
      });
    });
  }

  const benchmarkCache = query.includeBenchmarks ? formatBenchmarks() : undefined;

  return filtered.map((m) => {
    const summary = pluginById.get(m.id);
    const plugin = idx?.getPlugin(m.id);
    const roles = inferRolesForManifest(m);
    const shortCode = summary?.shortCode ?? plugin?.share?.shortCode ?? ADAPTER_TO_SHORT[m.id] ?? m.id;
    const capabilities = [
      ...(summary?.capabilities ?? plugin?.planner?.capabilities ?? []),
    ];
    if (capabilities.length === 0) {
      if (m.modes?.length) {
        capabilities.push(...m.modes.map((mode) => mode.id));
      } else {
        capabilities.push(m.stage);
      }
    }

    const inputs: CatalogEntrySummary['inputs'] = {};
    for (const [portName, spec] of Object.entries(m.inputs ?? {})) {
      inputs[portName] = {
        type: Array.isArray(spec.type) ? [...spec.type] : spec.type,
        ...(spec.required !== undefined ? { required: spec.required } : {}),
        ...(spec.multiple !== undefined ? { multiple: spec.multiple } : {}),
      };
    }

    const outputs: CatalogEntrySummary['outputs'] = {};
    for (const [portName, spec] of Object.entries(m.outputs ?? {})) {
      outputs[portName] = {
        type: Array.isArray(spec.type) ? [...spec.type] : spec.type,
      };
    }

    const entry: CatalogEntrySummary = {
      id: m.id,
      shortCode,
      name: m.displayName,
      role: roles[0] ?? 'scorer',
      roles,
      runtime: m.runtime,
      inputs,
      outputs,
      capabilities,
      ...(query.includeParams ? { params: formatManifestParams(m) } : {}),
      ...(m.id === 'localfold-af2' ? { foldModels: formatFoldModels() } : {}),
      ...(benchmarkCache && BENCHMARK_RELEVANT_ADAPTERS.has(m.id)
        ? { benchmarks: benchmarkCache }
        : {}),
    };
    return entry;
  });
}

// ---------------------------------------------------------------------------
// 2. inspect_structure
// ---------------------------------------------------------------------------

export interface StructureInspectionInput {
  text?: string;
  structure?: StructureArtifact;
  pdbId?: string;
  benchmarkId?: string;
  conditioning?: {
    contig?: string;
    motifSpan?: string;
    motifAtoms?: string;
    hotspots?: string;
    lockChain?: string;
    fixedPositions?: string;
  };
}

export interface StructureChainInventory {
  chainId: string;
  labelChainId?: string;
  projectedChainId: string;
  length: number;
  minAuthSeqId: number;
  maxAuthSeqId: number;
  minLabelSeqId?: number;
  maxLabelSeqId?: number;
  hasNegativeAuthSeqId: boolean;
  hasInsertionCodes: boolean;
  insCodeResidues: string[];
  gaps: Array<{ afterAuthSeqId: number; beforeAuthSeqId: number }>;
  selectorSpan: string;
  sampleSelectors: string[];
}

export interface StructureInspectionResult {
  format: 'pdb' | 'mmcif' | 'artifact';
  nResidues: number;
  sequence: string;
  atomGranularity: AtomGranularity;
  chains: StructureChainInventory[];
  hasNegativeAuthSeqId: boolean;
  hasInsertionCodes: boolean;
  missingBackbone: Array<{
    index: number;
    chainId: string;
    resNum: number;
    insCode: string;
    selector: string;
    missingAtoms: string[];
  }>;
  ligands: Array<{
    compId: string;
    authChain: string;
    labelChain: string;
    resId: number;
    isBuffer: boolean;
  }>;
  nonBufferLigands: string[];
  buffers: string[];
  nucleicAcids: Array<{ chainId: string; length: number }>;
  validSelectors: string[];
  conditioningCheck?: ConditioningVerificationResult;
}

const BACKBONE_HEAVY_ATOMS = new Set(['N', 'CA', 'C', 'O', 'OXT']);

function formatResidueSelector(chainId: string, resNum: number, insCode = ''): string {
  const prefix = chainId.length > 1 || /[^A-Za-z]/.test(chainId) ? `${chainId}:` : chainId;
  return `${prefix}${resNum}${insCode}`;
}

function detectTextAtomGranularity(rawText: string, parsed: ParsedStructure): AtomGranularity {
  const isCif = /^\s*(?:data_|loop_|_atom_site\.)/m.test(rawText);
  let hasSidechainHeavy = false;

  if (isCif) {
    const lines = rawText.split(/\r?\n/);
    const cols: string[] = [];
    let inAtomSite = false;
    for (const raw of lines) {
      const tr = raw.trim();
      if (tr.startsWith('_atom_site.')) {
        inAtomSite = true;
        cols.push(tr.slice('_atom_site.'.length));
        continue;
      }
      if (!inAtomSite) continue;
      if (!tr || tr.startsWith('#') || tr.startsWith('loop_') || tr.startsWith('_')) {
        if (cols.length > 0 && !tr.startsWith('_atom_site.')) break;
        continue;
      }
      const toks = tr.split(/\s+/);
      if (toks.length < cols.length) continue;
      const groupIdx = cols.indexOf('group_PDB');
      const atomIdx = cols.indexOf('label_atom_id') >= 0 ? cols.indexOf('label_atom_id') : cols.indexOf('auth_atom_id');
      const elemIdx = cols.indexOf('type_symbol');
      const group = groupIdx >= 0 ? toks[groupIdx] : 'ATOM';
      if (group !== 'ATOM') continue;
      const atomName = (atomIdx >= 0 ? toks[atomIdx] : '').replace(/^["']|["']$/g, '').toUpperCase();
      const elem = (elemIdx >= 0 ? toks[elemIdx] : '').toUpperCase();
      if (!atomName || elem === 'H' || elem === 'D' || atomName.startsWith('H')) continue;
      if (!BACKBONE_HEAVY_ATOMS.has(atomName)) {
        hasSidechainHeavy = true;
        break;
      }
    }
  } else {
    for (const line of rawText.split(/\r?\n/)) {
      if (line.startsWith('ENDMDL')) break;
      if (!line.startsWith('ATOM  ')) continue;
      const atomName = line.slice(12, 16).trim().toUpperCase();
      const elem = line.slice(76, 78).trim().toUpperCase();
      if (!atomName || elem === 'H' || elem === 'D' || /^[0-9]?H/.test(atomName)) continue;
      if (!BACKBONE_HEAVY_ATOMS.has(atomName)) {
        hasSidechainHeavy = true;
        break;
      }
    }
  }

  if (hasSidechainHeavy) return 'all-atom';

  const hasFullBackbone4 =
    parsed.nResidues > 0 &&
    parsed.atomPresence.some((p) => p.hasN && p.hasCA && p.hasC && (p.hasO || p.oReconstructed));
  return hasFullBackbone4 ? 'backbone4' : 'ca-only';
}

function resolveStructureTextFromInput(input: StructureInspectionInput): string {
  if (typeof input.text === 'string' && input.text.trim()) {
    return input.text;
  }
  if (input.structure) {
    if (typeof input.structure.cifText === 'string' && input.structure.cifText.trim()) {
      return input.structure.cifText;
    }
    if (typeof input.structure.pdbText === 'string' && input.structure.pdbText.trim()) {
      return input.structure.pdbText;
    }
  }
  return '';
}

/**
 * Pure structure inspection seam over `parseStructureText`, `extractRfd4TemplateContext`,
 * `getMissingBackboneResidues`, and (when available) `verifyConditioningAgainstTemplate`.
 */
export function inspect_structure(input: StructureInspectionInput): StructureInspectionResult {
  const rawText = resolveStructureTextFromInput(input);
  if (!rawText) {
    if (!input.structure) {
      throw new Error('inspect_structure requires either raw PDB/mmCIF `text` or a `StructureArtifact`.');
    }
    const art = input.structure;
    const len = art.length || art.sequence.length;
    const chainIds = art.chainIds ?? Array.from({ length: len }, () => 'A');
    const resNums = art.sourceResidues?.map((s) => s.resNum) ?? Array.from({ length: len }, (_, i) => i + 1);
    const chainMap = new Map<string, number[]>();
    for (let i = 0; i < len; i++) {
      const ch = chainIds[i] ?? 'A';
      const arr = chainMap.get(ch) ?? [];
      arr.push(resNums[i] ?? i + 1);
      chainMap.set(ch, arr);
    }
    const chains: StructureChainInventory[] = [];
    const validSelectors: string[] = [];
    let hasNegativeAuthSeqId = false;
    for (const [chainId, nums] of chainMap.entries()) {
      const minAuth = Math.min(...nums);
      const maxAuth = Math.max(...nums);
      if (minAuth < 0) hasNegativeAuthSeqId = true;
      const prefix = chainId.length > 1 || /[^A-Za-z]/.test(chainId) ? `${chainId}:` : chainId;
      const selectorSpan = nums.length === 1 ? `${prefix}${nums[0]}` : `${prefix}${nums[0]}-${nums[nums.length - 1]}`;
      validSelectors.push(selectorSpan);
      chains.push({
        chainId,
        projectedChainId: chainId[0] ?? 'A',
        length: nums.length,
        minAuthSeqId: minAuth,
        maxAuthSeqId: maxAuth,
        hasNegativeAuthSeqId: minAuth < 0,
        hasInsertionCodes: false,
        insCodeResidues: [],
        gaps: [],
        selectorSpan,
        sampleSelectors: [formatResidueSelector(chainId, nums[0])],
      });
    }
    return {
      format: 'artifact',
      nResidues: len,
      sequence: art.sequence,
      atomGranularity: art.atomGranularity ?? 'ca-only',
      chains,
      hasNegativeAuthSeqId,
      hasInsertionCodes: false,
      missingBackbone: [],
      ligands: [],
      nonBufferLigands: [],
      buffers: [],
      nucleicAcids: [],
      validSelectors,
    };
  }

  const parsed = parseStructureText(rawText);
  const ctx = extractRfd4TemplateContext(rawText);
  const atomGranularity =
    input.structure?.atomGranularity ?? detectTextAtomGranularity(rawText, parsed);

  const missingRaw = getMissingBackboneResidues(parsed, ['N', 'CA', 'C', 'O']);
  const missingBackbone = missingRaw.map((m) => ({
    index: m.index,
    chainId: m.source.authChainId,
    resNum: m.source.resNum,
    insCode: m.source.insCode,
    selector: formatResidueSelector(m.source.authChainId, m.source.resNum, m.source.insCode),
    missingAtoms: [...m.missingAtoms],
  }));

  type ChainAcc = {
    chainId: string;
    labelChainId?: string;
    projectedChainId: string;
    residues: Array<{
      resNum: number;
      insCode: string;
      labelSeqId?: number;
    }>;
  };
  const chainOrder: string[] = [];
  const byChain = new Map<string, ChainAcc>();

  for (let i = 0; i < parsed.nResidues; i++) {
    const src = parsed.sourceResidues[i];
    const chainId = src?.authChainId ?? parsed.chainIds[i] ?? 'A';
    const resNum = src?.resNum ?? parsed.resNums[i] ?? i + 1;
    const insCode = src?.insCode ?? parsed.insCodes?.[i] ?? '';
    const projectedChainId = src?.projectedChainId ?? parsed.projectedChainIds?.[i] ?? chainId[0] ?? 'A';
    let acc = byChain.get(chainId);
    if (!acc) {
      acc = {
        chainId,
        labelChainId: src?.labelChainId,
        projectedChainId,
        residues: [],
      };
      byChain.set(chainId, acc);
      chainOrder.push(chainId);
    }
    acc.residues.push({ resNum, insCode, labelSeqId: src?.labelSeqId });
  }

  const chains: StructureChainInventory[] = [];
  const validSelectors: string[] = [];
  let hasNegativeAuthSeqId = false;
  let hasInsertionCodes = false;

  for (const chainId of chainOrder) {
    const acc = byChain.get(chainId)!;
    const resList = acc.residues;
    let minAuthSeqId = Infinity;
    let maxAuthSeqId = -Infinity;
    let minLabelSeqId: number | undefined;
    let maxLabelSeqId: number | undefined;
    const insCodeResidues: string[] = [];
    const gaps: Array<{ afterAuthSeqId: number; beforeAuthSeqId: number }> = [];
    const sampleSelectors: string[] = [];

    for (let i = 0; i < resList.length; i++) {
      const r = resList[i];
      if (r.resNum < minAuthSeqId) minAuthSeqId = r.resNum;
      if (r.resNum > maxAuthSeqId) maxAuthSeqId = r.resNum;
      if (r.labelSeqId !== undefined) {
        minLabelSeqId = minLabelSeqId === undefined ? r.labelSeqId : Math.min(minLabelSeqId, r.labelSeqId);
        maxLabelSeqId = maxLabelSeqId === undefined ? r.labelSeqId : Math.max(maxLabelSeqId, r.labelSeqId);
      }
      const sel = formatResidueSelector(chainId, r.resNum, r.insCode);
      if (r.insCode) {
        insCodeResidues.push(sel);
        hasInsertionCodes = true;
      }
      if (r.resNum < 0) {
        hasNegativeAuthSeqId = true;
        if (!sampleSelectors.includes(sel)) sampleSelectors.push(sel);
      }
      if (i > 0) {
        const prev = resList[i - 1];
        if (r.resNum - prev.resNum > 1) {
          gaps.push({ afterAuthSeqId: prev.resNum, beforeAuthSeqId: r.resNum });
        }
      }
    }

    const first = resList[0];
    const last = resList[resList.length - 1];
    const prefix = chainId.length > 1 || /[^A-Za-z]/.test(chainId) ? `${chainId}:` : chainId;
    const selectorSpan =
      resList.length === 1
        ? `${prefix}${first.resNum}${first.insCode}`
        : `${prefix}${first.resNum}${first.insCode}-${last.resNum}${last.insCode}`;

    validSelectors.push(selectorSpan);
    for (const s of insCodeResidues) {
      if (!validSelectors.includes(s)) validSelectors.push(s);
    }
    for (const s of sampleSelectors) {
      if (!validSelectors.includes(s)) validSelectors.push(s);
    }
    if (sampleSelectors.length === 0 && first) {
      sampleSelectors.push(formatResidueSelector(chainId, first.resNum, first.insCode));
    }

    chains.push({
      chainId,
      ...(acc.labelChainId ? { labelChainId: acc.labelChainId } : {}),
      projectedChainId: acc.projectedChainId,
      length: resList.length,
      minAuthSeqId: Number.isFinite(minAuthSeqId) ? minAuthSeqId : 1,
      maxAuthSeqId: Number.isFinite(maxAuthSeqId) ? maxAuthSeqId : resList.length,
      ...(minLabelSeqId !== undefined ? { minLabelSeqId, maxLabelSeqId } : {}),
      hasNegativeAuthSeqId: minAuthSeqId < 0,
      hasInsertionCodes: insCodeResidues.length > 0,
      insCodeResidues,
      gaps,
      selectorSpan,
      sampleSelectors,
    });
  }

  const ligands: StructureInspectionResult['ligands'] = [];
  const nonBufferSet = new Set<string>();
  const bufferSet = new Set<string>();

  for (const lig of ctx.ligands) {
    const hetKind = classifyHetatmCompId(lig.compId);
    const isBuf =
      isCrystallizationBuffer(lig.compId) ||
      hetKind === 'buffer-or-solvent';
    ligands.push({
      compId: lig.compId,
      authChain: lig.authChain,
      labelChain: lig.labelChain,
      resId: lig.resId,
      isBuffer: isBuf,
    });
    if (isBuf) bufferSet.add(lig.compId);
    else nonBufferSet.add(lig.compId);
  }

  const nucleicAcids = ctx.nucleicChains.map((nc) => ({
    chainId: nc.authChain,
    length: nc.residues.length,
  }));

  let conditioningCheck: ConditioningVerificationResult | undefined;
  if (input.conditioning) {
    conditioningCheck = verifyConditioningAgainstTemplate(
      {
        contig: input.conditioning.contig,
        motifSpan: input.conditioning.motifSpan,
        motifAtoms: input.conditioning.motifAtoms,
        hotspots: input.conditioning.hotspots,
        lockChain: input.conditioning.lockChain,
        fixedPositions: input.conditioning.fixedPositions,
      },
      ctx,
    );
  }

  return {
    format: parsed.format,
    nResidues: parsed.nResidues,
    sequence: parsed.sequence,
    atomGranularity,
    chains,
    hasNegativeAuthSeqId,
    hasInsertionCodes,
    missingBackbone,
    ligands,
    nonBufferLigands: [...nonBufferSet],
    buffers: [...bufferSet],
    nucleicAcids,
    validSelectors,
    ...(conditioningCheck ? { conditioningCheck } : {}),
  };
}

// ---------------------------------------------------------------------------
// 3. compile_and_validate
// ---------------------------------------------------------------------------

export interface CompileAndValidateInput {
  flow?: string;
  recipe?: string;
  plan?: WorkflowPlan;
  graph?: WorkflowGraph;
  currentGraph?: WorkflowGraph;
  prompt?: string;
  autoRepair?: boolean;
  origin?: string;
  liveOutputs?: Record<string, Record<string, CanonicalArtifact>>;
  bioOptions?: Parameters<typeof validateBioCapabilities>[2];
  templateText?: string;
}

export interface ScriptNotice {
  nodeId: string;
  scriptSha256: string;
  bytes: number;
  lines: number;
  staticWarnings: string[];
}

export interface CompileAndValidateResult {
  ok: boolean;
  graph: WorkflowGraph | null;
  flowUrl?: string;
  graphErrors: string[];
  bioIssues: BioCompatibilityIssue[];
  bioReport?: BioValidationReport;
  notes: string[];
  repairedFrom?: string[];
  conditioningChecks?: Record<string, ConditioningVerificationResult>;
  scriptNotices?: ScriptNotice[];
}

function runBioReport(
  graph: WorkflowGraph,
  liveOutputs?: Record<string, Record<string, CanonicalArtifact>>,
  bioOptions?: Parameters<typeof validateBioCapabilities>[2],
): { bioIssues: BioCompatibilityIssue[]; bioReport: BioValidationReport } {
  const bioReport = validateBioCapabilitiesReport(graph, liveOutputs, bioOptions);
  return { bioIssues: bioReport.issues, bioReport };
}

/**
 * Unified pure compilation + structural validation + biological capability report seam.
 * Accepts `?flow=` DSL, JSON/YAML `?recipe=`, `WorkflowPlan`, or a raw `WorkflowGraph`.
 */
export function compile_and_validate(input: CompileAndValidateInput): CompileAndValidateResult {
  const notes: string[] = [];
  const graphErrors: string[] = [];
  const repairedFrom: string[] = [];
  let candidateGraph: WorkflowGraph | null = null;

  if (typeof input.flow === 'string') {
    const parsed = parseFlowDsl(input.flow);
    if (!parsed.ok || !parsed.graph) {
      return {
        ok: false,
        graph: null,
        graphErrors: parsed.errors.map((e) => e.message),
        bioIssues: [],
        notes,
      };
    }
    candidateGraph = parsed.graph;
  } else if (typeof input.recipe === 'string') {
    const parsed = parseRecipeSafe(input.recipe);
    if (!parsed.ok || !parsed.graph) {
      return {
        ok: false,
        graph: null,
        graphErrors: parsed.errors.map((e) => e.message),
        bioIssues: [],
        notes,
      };
    }
    candidateGraph = parsed.graph;
  } else if (input.plan) {
    try {
      const effectivePlan = input.prompt
        ? reconcilePlannedWorkflow(input.plan, input.prompt, input.currentGraph)
        : input.plan;
      const compiled = compileWorkflowPlanToGraph(effectivePlan, input.currentGraph, {
        lenient: true,
      });
      candidateGraph = compiled.graph;
      notes.push(...compiled.notes);
      if (compiled.unsupported.length > 0) {
        notes.push(`Unsupported models omitted: ${compiled.unsupported.join(', ')}`);
      }
    } catch (err) {
      return {
        ok: false,
        graph: null,
        graphErrors: [err instanceof Error ? err.message : String(err)],
        bioIssues: [],
        notes,
      };
    }
  } else if (input.graph) {
    candidateGraph = input.graph;
  } else {
    return {
      ok: false,
      graph: null,
      graphErrors: ['compile_and_validate requires one of: flow, recipe, plan, or graph.'],
      bioIssues: [],
      notes,
    };
  }

  if (input.autoRepair) {
    const preIssues = validateBioCapabilities(candidateGraph, input.liveOutputs, input.bioOptions);
    const repaired = repairDraftedWorkflowFromBioFeedback(candidateGraph);
    candidateGraph = repaired.graph;
    if (repaired.notes.length > 0) {
      notes.push(...repaired.notes);
      repairedFrom.push(...preIssues.map((i) => i.code));
    }
  }

  graphErrors.push(...validateGraph(candidateGraph));
  const { bioIssues, bioReport } = runBioReport(
    candidateGraph,
    input.liveOutputs,
    input.bioOptions,
  );

  const origin = (input.origin || 'https://denovo.run').replace(/\/+$/, '');
  const encoded = encodeGraphToFlow(candidateGraph);
  const flowUrl = encoded.query ? `${origin}/?${encoded.query}` : undefined;

  let conditioningChecks: Record<string, ConditioningVerificationResult> | undefined;
  if (input.templateText && input.templateText.trim()) {
    conditioningChecks = {};
    for (const node of candidateGraph.nodes) {
      const p = node.params ?? {};
      if (
        p.contig ||
        p.motifSpan ||
        p.motifAtoms ||
        p.motifContig ||
        p.hotspots ||
        p.lockChain ||
        p.fixedPositions
      ) {
        conditioningChecks[node.id] = verifyConditioningAgainstTemplate(
          {
            contig: typeof p.contig === 'string' ? p.contig : undefined,
            motifSpan:
              typeof p.motifSpan === 'string'
                ? p.motifSpan
                : typeof p.motifContig === 'string'
                  ? p.motifContig
                  : undefined,
            motifAtoms: typeof p.motifAtoms === 'string' ? p.motifAtoms : undefined,
            hotspots: typeof p.hotspots === 'string' ? p.hotspots : undefined,
            lockChain: typeof p.lockChain === 'string' ? p.lockChain : undefined,
            fixedPositions: typeof p.fixedPositions === 'string' ? p.fixedPositions : undefined,
          },
          input.templateText,
        );
      }
    }
    if (Object.keys(conditioningChecks).length === 0) {
      conditioningChecks = undefined;
    }
  }

  const scriptNotices: ScriptNotice[] = [];
  const utf8Enc = new TextEncoder();
  for (const node of candidateGraph.nodes) {
    if (node.adapterId !== 'code-transform') continue;
    const code = typeof node.params?.code === 'string' ? node.params.code : '';
    const bytes = utf8Enc.encode(code).byteLength;
    const lines = code ? code.split(/\r?\n/).length : 0;
    const staticWarnings: string[] = [];
    if (/\b(fetch|XMLHttpRequest|WebSocket|indexedDB|localStorage|importScripts)\b/.test(code)) {
      staticWarnings.push('References browser network/storage API unavailable inside QuickJS sandbox.');
    }
    if (/\b(eval|Function)\s*\(/.test(code)) {
      staticWarnings.push('References dynamic eval/Function which is disabled inside QuickJS sandbox.');
    }
    if (/\bwhile\s*\(\s*true\s*\)/.test(code)) {
      staticWarnings.push('Contains an unconditional while(true) loop (subject to deterministic fuel limit).');
    }
    if (bytes > 2_048) {
      staticWarnings.push('Exceeds 2,048-byte ?flow= inline limit; share via #g= or encrypted snapshot.');
    }
    scriptNotices.push({
      nodeId: node.id,
      scriptSha256: computeUploadDigest(code),
      bytes,
      lines,
      staticWarnings,
    });
  }

  const ok = graphErrors.length === 0 && bioReport.ok;

  return {
    ok,
    graph: candidateGraph,
    ...(flowUrl ? { flowUrl } : {}),
    graphErrors,
    bioIssues,
    bioReport,
    notes,
    ...(repairedFrom.length > 0 ? { repairedFrom } : {}),
    ...(conditioningChecks ? { conditioningChecks } : {}),
    ...(scriptNotices.length > 0 ? { scriptNotices } : {}),
  };
}
