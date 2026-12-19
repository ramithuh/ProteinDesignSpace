// Strict guest -> host boundary validation and fresh canonical artifact construction.
// PRINCIPLE: Nothing guest-shaped ever becomes a host object. Every artifact is freshly
// constructed field-by-field after prototype-pollution stripping and exact schema checks.

import type {
  ArtifactProvenance,
  BfactorSemantics,
  CanonicalArtifact,
  DesignabilityMetrics,
  DesignabilityRow,
  FoldedCandidate,
  FoldedStructure,
  PropertyTableArtifact,
  PropertyTableColumn,
  PropertyTableRow,
  ResidueTrackArtifact,
  SequenceCandidate,
  SequenceSet,
  StructureArtifact,
} from '$lib/engine/types';
import { computeUploadDigest } from '$lib/engine/param-validation';
import { paintStructureBfactors } from '$lib/protein-ops/bfactor-paint';
import { SANDBOX_LIMITS } from './limits';
import type { CodeTransformMode } from './types';

const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const VALID_AA_SEQUENCE_RE = /^[ACDEFGHIKLMNPQRSTVWYX]{1,4096}$/;
const VALID_RNA_SEQUENCE_RE = /^[ACGUN]{1,4096}$/;
const VALID_DNA_SEQUENCE_RE = /^[ACGTN]{1,4096}$/;
const VALID_MIXED_POLYMER_SEQUENCE_RE = /^[ACDEFGHIKLMNPQRSTVWYUX]{1,4096}$/;
const MAX_TRANSFORMED_SEQUENCES = 256;
const MAX_TRACK_UNIT_CHARS = 16;
const MAX_TRACK_LABEL_CHARS = 64;
const MAX_ASSAY_ROWS = 512;
const MAX_ASSAY_COLUMNS = 64;
const MAX_ASSAY_KEY_CHARS = 64;
const MAX_ASSAY_LABEL_CHARS = 128;
const MAX_ASSAY_INPUT_CHARS = 4096;
const MAX_ASSAY_CATEGORY_CHARS = 64;
const MAX_ASSAY_UNITS_CHARS = 32;
const VALID_ASSAY_ENTITY_KINDS = new Set<PropertyTableArtifact['entityKind']>([
  'candidate',
  'small-molecule',
  'mutation',
]);
const VALID_ASSAY_COL_TYPES = new Set<PropertyTableColumn['type']>([
  'classification',
  'regression',
  'metric',
]);
const utf8Encoder = new TextEncoder();

export class SandboxOutputValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SandboxOutputValidationError';
  }
}

function hasLoneSurrogate(str: string): boolean {
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = i + 1 < str.length ? str.charCodeAt(i + 1) : 0;
      if (next < 0xdc00 || next > 0xdfff) return true;
      i++;
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      return true;
    }
  }
  return false;
}

function isPlainRecord(val: unknown): val is Record<string, unknown> {
  if (!val || typeof val !== 'object' || Array.isArray(val)) return false;
  const proto = Object.getPrototypeOf(val);
  return proto === Object.prototype || proto === null;
}

/**
 * Strip forbidden prototype-pollution keys and copy into clean null-prototype-safe objects.
 */
function stripDangerousKeysDeep(val: unknown, depth = 0): unknown {
  if (depth > 32) {
    throw new SandboxOutputValidationError('Sandbox output exceeds maximum nesting depth.');
  }
  if (val === null || typeof val !== 'object') return val;
  if (Array.isArray(val)) {
    const out: unknown[] = new Array(val.length);
    for (let i = 0; i < val.length; i++) {
      if (!Object.prototype.hasOwnProperty.call(val, i)) {
        throw new SandboxOutputValidationError('Sparse arrays are not permitted in sandbox output.');
      }
      out[i] = stripDangerousKeysDeep(val[i], depth + 1);
    }
    return out;
  }
  const clean: Record<string, unknown> = Object.create(null);
  for (const key of Object.keys(val as Record<string, unknown>)) {
    if (FORBIDDEN_KEYS.has(key)) continue;
    clean[key] = stripDangerousKeysDeep((val as Record<string, unknown>)[key], depth + 1);
  }
  return clean;
}

/**
 * Bounded JSON.parse with prototype-pollution reviver.
 */
export function parseSandboxJsonSafe(
  rawJson: string,
  maxBytes = SANDBOX_LIMITS.maxOutputJsonBytes,
): unknown {
  if (typeof rawJson !== 'string') {
    throw new SandboxOutputValidationError('Sandbox output must be a JSON string.');
  }
  const bytes = utf8Encoder.encode(rawJson).byteLength;
  if (bytes > maxBytes) {
    throw new SandboxOutputValidationError(
      `Sandbox output (${bytes} bytes) exceeds maximum allowed size (${maxBytes} bytes).`,
    );
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson, (key, value) => {
      if (FORBIDDEN_KEYS.has(key)) return undefined;
      return value;
    });
  } catch (err) {
    throw new SandboxOutputValidationError(
      `Sandbox output is not valid JSON: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  return stripDangerousKeysDeep(parsed, 0);
}

function assertAllowedTopLevelKeys(
  obj: Record<string, unknown>,
  allowed: ReadonlySet<string>,
  mode: string,
): void {
  for (const key of Object.keys(obj)) {
    if (!allowed.has(key)) {
      throw new SandboxOutputValidationError(
        `Unexpected top-level key "${key}" in "${mode}" output (allowed: ${[...allowed].join(', ')}).`,
      );
    }
  }
}

function validateKeepIndices(keepRaw: unknown, maxLen: number, mode: string): number[] {
  if (!Array.isArray(keepRaw)) {
    throw new SandboxOutputValidationError(`Mode "${mode}" requires "keep" to be an integer array.`);
  }
  if (keepRaw.length > maxLen) {
    throw new SandboxOutputValidationError(
      `Mode "${mode}" returned ${keepRaw.length} indices in "keep", exceeding input length ${maxLen}.`,
    );
  }
  const seen = new Set<number>();
  const out: number[] = [];
  for (let i = 0; i < keepRaw.length; i++) {
    if (!Object.prototype.hasOwnProperty.call(keepRaw, i)) {
      throw new SandboxOutputValidationError(`Mode "${mode}" "keep" array must not be sparse.`);
    }
    const idx = keepRaw[i];
    if (typeof idx !== 'number' || !Number.isInteger(idx) || idx < 0 || idx >= maxLen) {
      throw new SandboxOutputValidationError(
        `Mode "${mode}" "keep[${i}]" must be an integer in [0, ${Math.max(0, maxLen - 1)}] (got ${String(idx)}).`,
      );
    }
    if (seen.has(idx)) {
      throw new SandboxOutputValidationError(
        `Mode "${mode}" "keep" contains duplicate index ${idx}.`,
      );
    }
    seen.add(idx);
    out.push(idx);
  }
  return out;
}

export interface ScriptProvenanceMeta {
  nodeId: string;
  scriptSha256: string;
  runtime: NonNullable<ArtifactProvenance['script']>['runtime'];
  runtimePackage: string;
  helperLib: string;
  inputSha256: string;
  seed: number;
  fuelUsed: number;
  logs?: string[];
  trackLabel?: string;
  structureMeta?: {
    parentStructureId: string;
    residues: string;
    residueIds: string[];
    numResidues: number;
  };
}

function sanitizeLogs(rawLogs: unknown): string[] | undefined {
  if (!Array.isArray(rawLogs) || rawLogs.length === 0) return undefined;
  const capped = rawLogs.slice(0, SANDBOX_LIMITS.maxConsoleLines);
  const out: string[] = [];
  for (const entry of capped) {
    if (typeof entry !== 'string') continue;
    out.push(entry.replace(/\0/g, '').slice(0, SANDBOX_LIMITS.maxConsoleCharsPerLine));
  }
  return out.length > 0 ? out : undefined;
}

function buildScriptProvenance(meta: ScriptProvenanceMeta): NonNullable<ArtifactProvenance['script']> {
  const logs = sanitizeLogs(meta.logs);
  return {
    sha256: meta.scriptSha256,
    runtime: meta.runtime,
    runtimePackage: meta.runtimePackage,
    helperLib: meta.helperLib,
    inputSha256: meta.inputSha256,
    seed: meta.seed,
    fuelUsed: meta.fuelUsed,
    ...(logs ? { logs } : {}),
  };
}

function makeDerivedArtifactId(
  prefix: string,
  meta: ScriptProvenanceMeta,
  validatedContentSeed: unknown,
): string {
  const contentHash = computeUploadDigest(
    JSON.stringify({
      nodeId: meta.nodeId,
      scriptSha256: meta.scriptSha256,
      inputSha256: meta.inputSha256,
      seed: meta.seed,
      runtime: meta.runtime,
      runtimePackage: meta.runtimePackage,
      helperLib: meta.helperLib,
      trackLabel: meta.trackLabel ?? '',
      content: validatedContentSeed,
    }),
  );
  return `${prefix}-${meta.nodeId}-${meta.scriptSha256.slice(0, 8)}-${contentHash.slice(0, 16)}`;
}

function cloneSequenceCandidate(c: SequenceCandidate): SequenceCandidate {
  return {
    id: c.id,
    ...(c.key !== undefined ? { key: c.key } : {}),
    ...(c.sequenceKey !== undefined ? { sequenceKey: c.sequenceKey } : {}),
    ...(c.designKey !== undefined ? { designKey: c.designKey } : {}),
    ...(c.designIndex !== undefined ? { designIndex: c.designIndex } : {}),
    sequence: c.sequence,
    score: c.score,
    globalScore: c.globalScore,
    sourceModelId: c.sourceModelId,
    ...(c.sourceStructureId !== undefined ? { sourceStructureId: c.sourceStructureId } : {}),
    ...(c.sampleIndex !== undefined ? { sampleIndex: c.sampleIndex } : {}),
    ...(c.temperature !== undefined ? { temperature: c.temperature } : {}),
    ...(c.seed !== undefined ? { seed: c.seed } : {}),
    ...(c.chainLengths ? { chainLengths: [...c.chainLengths] } : {}),
    ...(c.chainIds ? { chainIds: [...c.chainIds] } : {}),
    ...(c.polymerType ? { polymerType: c.polymerType } : {}),
    ...(c.chainKinds ? { chainKinds: [...c.chainKinds] } : {}),
  };
}

function cloneFoldCandidate(
  f: FoldedCandidate,
  scriptProv: NonNullable<ArtifactProvenance['script']>,
): FoldedCandidate {
  return {
    ...f,
    caCoords: new Float32Array(f.caCoords),
    plddt: new Float32Array(f.plddt),
    ...(f.pae ? { pae: new Float32Array(f.pae) } : {}),
    ...(f.chainLengths ? { chainLengths: [...f.chainLengths] } : {}),
    ...(f.chainIds ? { chainIds: [...f.chainIds] } : {}),
    ...(f.resNums ? { resNums: [...f.resNums] } : {}),
    provenance: {
      ...(f.provenance ?? {}),
      script: scriptProv,
    },
  };
}

function cloneDesignabilityRow(r: DesignabilityRow): DesignabilityRow {
  return {
    ...r,
    plddt: new Float32Array(r.plddt),
    ...(r.pae ? { pae: new Float32Array(r.pae) } : {}),
    ...(r.chainLengths ? { chainLengths: [...r.chainLengths] } : {}),
    ...(r.failedGates ? { failedGates: [...r.failedGates] } : {}),
    geometry: { ...r.geometry },
  };
}

/**
 * Strictly validate parsed guest JSON for the active mode and construct fresh canonical artifacts
 * for ONLY that mode's active output port.
 */
export function validateSandboxOutput(
  mode: CodeTransformMode,
  parsed: unknown,
  inputs: Record<string, CanonicalArtifact>,
  meta: ScriptProvenanceMeta,
): Record<string, CanonicalArtifact> {
  if (!isPlainRecord(parsed)) {
    throw new SandboxOutputValidationError(
      `Mode "${mode}" script must return a plain JSON object.`,
    );
  }

  const scriptProv = buildScriptProvenance(meta);

  if (mode === 'filter-sequences') {
    assertAllowedTopLevelKeys(parsed, new Set(['keep', 'rank']), mode);
    const seqIn = inputs.sequences as SequenceSet | undefined;
    if (!seqIn || seqIn.kind !== 'SequenceSet') {
      throw new SandboxOutputValidationError('Missing upstream SequenceSet input.');
    }
    const keep = validateKeepIndices(parsed.keep, seqIn.candidates.length, mode);
    let rankScores: number[] | null = null;
    if (parsed.rank !== undefined) {
      if (!Array.isArray(parsed.rank) || parsed.rank.length !== keep.length) {
        throw new SandboxOutputValidationError(
          `Mode "filter-sequences" optional "rank" must be a finite number array matching keep.length (${keep.length}).`,
        );
      }
      rankScores = [];
      for (let i = 0; i < parsed.rank.length; i++) {
        const v = parsed.rank[i];
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          throw new SandboxOutputValidationError(
            `Mode "filter-sequences" rank[${i}] must be a finite number (got ${String(v)}).`,
          );
        }
        rankScores.push(v);
      }
    }

    const keptCandidates: SequenceCandidate[] = keep.map((idx, pos) => {
      const cloned = cloneSequenceCandidate(seqIn.candidates[idx]);
      if (rankScores) {
        cloned.score = rankScores[pos];
      }
      return cloned;
    });

    const outSeq: SequenceSet = {
      kind: 'SequenceSet',
      id: makeDerivedArtifactId('ct-seq', meta, { keep, rank: rankScores }),
      parentStructureId: seqIn.parentStructureId,
      ...(seqIn.sourceStructureId ? { sourceStructureId: seqIn.sourceStructureId } : {}),
      ...(seqIn.sourceStructureIds ? { sourceStructureIds: [...seqIn.sourceStructureIds] } : {}),
      sourceModelId: 'code-transform',
      ...(seqIn.polymerType ? { polymerType: seqIn.polymerType } : {}),
      ...(seqIn.collectionKind ? { collectionKind: seqIn.collectionKind } : {}),
      ...(seqIn.lockedChains ? { lockedChains: [...seqIn.lockedChains] } : {}),
      ...(seqIn.chainRoles ? { chainRoles: { ...seqIn.chainRoles } } : {}),
      provenance: { script: scriptProv },
      candidates: keptCandidates,
    };

    return { sequences: outSeq };
  }

  if (mode === 'transform-sequences') {
    assertAllowedTopLevelKeys(parsed, new Set(['sequences']), mode);
    const seqIn = inputs.sequences as SequenceSet | undefined;
    if (!seqIn || seqIn.kind !== 'SequenceSet') {
      throw new SandboxOutputValidationError('Missing upstream SequenceSet input.');
    }
    const items = parsed.sequences;
    if (!Array.isArray(items)) {
      throw new SandboxOutputValidationError(
        'Mode "transform-sequences" requires "sequences" to be an array of { from, sequence }.',
      );
    }
    if (items.length > MAX_TRANSFORMED_SEQUENCES) {
      throw new SandboxOutputValidationError(
        `Mode "transform-sequences" returned ${items.length} sequences, exceeding cap of ${MAX_TRANSFORMED_SEQUENCES}.`,
      );
    }
    const candidates: SequenceCandidate[] = [];
    for (let i = 0; i < items.length; i++) {
      const entry = items[i];
      if (!isPlainRecord(entry)) {
        throw new SandboxOutputValidationError(
          `Mode "transform-sequences" sequences[${i}] must be an object { from, sequence }.`,
        );
      }
      for (const k of Object.keys(entry)) {
        if (k !== 'from' && k !== 'sequence') {
          throw new SandboxOutputValidationError(
            `Unexpected key "${k}" in transform-sequences item ${i} (allowed: from, sequence).`,
          );
        }
      }
      const from = entry.from;
      if (
        typeof from !== 'number' ||
        !Number.isInteger(from) ||
        from < 0 ||
        from >= seqIn.candidates.length
      ) {
        throw new SandboxOutputValidationError(
          `Mode "transform-sequences" sequences[${i}].from must be an integer in [0, ${Math.max(0, seqIn.candidates.length - 1)}].`,
        );
      }
      const rawSeq = entry.sequence;
      if (typeof rawSeq !== 'string') {
        throw new SandboxOutputValidationError(
          `Mode "transform-sequences" sequences[${i}].sequence must be a string.`,
        );
      }
      const cleanSeq = rawSeq.toUpperCase();
      const base = cloneSequenceCandidate(seqIn.candidates[from]);
      const candPolymer = base.polymerType ?? seqIn.polymerType;
      const validSeqRe =
        candPolymer === 'rna'
          ? VALID_RNA_SEQUENCE_RE
          : candPolymer === 'dna'
            ? VALID_DNA_SEQUENCE_RE
            : candPolymer === 'mixed' || Boolean(base.chainKinds?.some((k) => k !== 'protein'))
              ? VALID_MIXED_POLYMER_SEQUENCE_RE
              : VALID_AA_SEQUENCE_RE;
      if (!validSeqRe.test(cleanSeq)) {
        throw new SandboxOutputValidationError(
          `Mode "transform-sequences" sequences[${i}].sequence contains invalid residue characters or invalid length (must match ${validSeqRe.source}).`,
        );
      }

      const derivedId = `${base.id}-ct${i}`;
      candidates.push({
        ...base,
        id: derivedId,
        key: derivedId,
        sequenceKey: `${derivedId}-${meta.scriptSha256.slice(0, 8)}`,
        sequence: cleanSeq,
        // Clear stale inverse-folding scores because sequence was modified
        score: null,
        globalScore: null,
        sourceModelId: 'code-transform',
        // Drop chainLengths if sequence length changed so downstream doesn't mismatch
        ...(base.chainLengths &&
        base.chainLengths.reduce((a, b) => a + b, 0) === cleanSeq.length
          ? { chainLengths: [...base.chainLengths] }
          : { chainLengths: undefined, chainIds: undefined, chainKinds: undefined }),
      });
    }

    const outSeq: SequenceSet = {
      kind: 'SequenceSet',
      id: makeDerivedArtifactId(
        'ct-xform',
        meta,
        candidates.map((c) => c.sequence),
      ),
      parentStructureId: seqIn.parentStructureId,
      ...(seqIn.sourceStructureId ? { sourceStructureId: seqIn.sourceStructureId } : {}),
      ...(seqIn.sourceStructureIds ? { sourceStructureIds: [...seqIn.sourceStructureIds] } : {}),
      sourceModelId: 'code-transform',
      ...(seqIn.polymerType ? { polymerType: seqIn.polymerType } : {}),
      ...(seqIn.collectionKind ? { collectionKind: seqIn.collectionKind } : {}),
      ...(seqIn.lockedChains ? { lockedChains: [...seqIn.lockedChains] } : {}),
      ...(seqIn.chainRoles ? { chainRoles: { ...seqIn.chainRoles } } : {}),
      provenance: { script: scriptProv },
      candidates,
    };

    return { sequences: outSeq };
  }

  if (mode === 'filter-folds') {
    assertAllowedTopLevelKeys(parsed, new Set(['keep']), mode);
    const foldIn = inputs.folds as FoldedStructure | undefined;
    if (!foldIn || foldIn.kind !== 'FoldedStructure') {
      throw new SandboxOutputValidationError('Missing upstream FoldedStructure input.');
    }
    const keep = validateKeepIndices(parsed.keep, foldIn.folds.length, mode);
    const foldScriptProv: NonNullable<ArtifactProvenance['script']> = {
      sha256: scriptProv.sha256,
      runtime: scriptProv.runtime,
      runtimePackage: scriptProv.runtimePackage,
      helperLib: scriptProv.helperLib,
      inputSha256: scriptProv.inputSha256,
      seed: scriptProv.seed,
      fuelUsed: scriptProv.fuelUsed,
    };
    const outFolds: FoldedStructure = {
      kind: 'FoldedStructure',
      id: makeDerivedArtifactId('ct-folds', meta, keep),
      parentStructureId: foldIn.parentStructureId,
      ...(foldIn.sourceStructureId ? { sourceStructureId: foldIn.sourceStructureId } : {}),
      ...(foldIn.collectionKind ? { collectionKind: foldIn.collectionKind } : {}),
      provenance: { script: scriptProv },
      folds: keep.map((idx) => cloneFoldCandidate(foldIn.folds[idx], foldScriptProv)),
    };
    return { folds: outFolds };
  }

  if (mode === 'filter-metrics') {
    assertAllowedTopLevelKeys(parsed, new Set(['keep']), mode);
    const metricsIn = inputs.metrics as DesignabilityMetrics | undefined;
    if (!metricsIn || metricsIn.kind !== 'DesignabilityMetrics') {
      throw new SandboxOutputValidationError('Missing upstream DesignabilityMetrics input.');
    }
    const keep = validateKeepIndices(parsed.keep, metricsIn.rows.length, mode);
    const rows = keep.map((idx) => cloneDesignabilityRow(metricsIn.rows[idx]));
    const passed = rows.filter((r) => r.designable).length;
    const passRate = rows.length > 0 ? passed / rows.length : 0;
    const best =
      rows.length > 0
        ? rows.reduce((acc, r) => (r.scRmsd < acc.scRmsd ? r : acc), rows[0])
        : null;

    const outMetrics: DesignabilityMetrics = {
      kind: 'DesignabilityMetrics',
      id: makeDerivedArtifactId('ct-metrics', meta, keep),
      rows,
      best,
      passRate,
      ...(metricsIn.referenceStructureId
        ? { referenceStructureId: metricsIn.referenceStructureId }
        : {}),
      ...(metricsIn.foldParentStructureId
        ? { foldParentStructureId: metricsIn.foldParentStructureId }
        : {}),
      ...(metricsIn.referenceMode ? { referenceMode: metricsIn.referenceMode } : {}),
      ...(metricsIn.referenceRelation ? { referenceRelation: metricsIn.referenceRelation } : {}),
      ...(metricsIn.referenceLabel ? { referenceLabel: metricsIn.referenceLabel } : {}),
      ...(metricsIn.selfConsistencyValid !== undefined
        ? { selfConsistencyValid: metricsIn.selfConsistencyValid }
        : {}),
      ...(metricsIn.lineageStatus ? { lineageStatus: metricsIn.lineageStatus } : {}),
      ...(metricsIn.lineageMismatch !== undefined
        ? { lineageMismatch: metricsIn.lineageMismatch }
        : {}),
      ...(metricsIn.lineageWarning ? { lineageWarning: metricsIn.lineageWarning } : {}),
      ...(metricsIn.collectionKind ? { collectionKind: metricsIn.collectionKind } : {}),
      provenance: { script: scriptProv },
    };

    return { metrics: outMetrics };
  }

  if (mode === 'score-residues') {
    assertAllowedTopLevelKeys(parsed, new Set(['values', 'unit', 'range']), mode);
    const sm = meta.structureMeta;
    if (!sm) {
      throw new SandboxOutputValidationError(
        'Missing host structure metadata for "score-residues" output validation.',
      );
    }
    const rawVals = parsed.values;
    if (!Array.isArray(rawVals)) {
      throw new SandboxOutputValidationError(
        'Mode "score-residues" requires "values" to be an array of finite numbers.',
      );
    }
    if (rawVals.length !== sm.numResidues) {
      throw new SandboxOutputValidationError(
        `Mode "score-residues" returned ${rawVals.length} values, expected ${sm.numResidues} (matching input residues).`,
      );
    }
    const values = new Float32Array(sm.numResidues);
    const f32List: number[] = new Array(sm.numResidues);
    let sum = 0;
    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let i = 0; i < sm.numResidues; i++) {
      const v = rawVals[i];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        throw new SandboxOutputValidationError(
          `Mode "score-residues" values[${i}] must be a finite number (got ${String(v)}).`,
        );
      }
      const f32 = Math.fround(v);
      if (!Number.isFinite(f32)) {
        throw new SandboxOutputValidationError(
          `Mode "score-residues" values[${i}] overflows float32 range (got ${String(v)}).`,
        );
      }
      values[i] = f32;
      f32List[i] = f32;
      sum += f32;
      if (f32 < minVal) minVal = f32;
      if (f32 > maxVal) maxVal = f32;
    }

    let unit: string | undefined;
    if (parsed.unit !== undefined) {
      if (typeof parsed.unit !== 'string' || parsed.unit.length > MAX_TRACK_UNIT_CHARS) {
        throw new SandboxOutputValidationError(
          `Mode "score-residues" optional "unit" must be a string of at most ${MAX_TRACK_UNIT_CHARS} characters.`,
        );
      }
      unit = parsed.unit.trim() || undefined;
    }

    let range: [number, number] | undefined;
    if (parsed.range !== undefined) {
      if (
        !Array.isArray(parsed.range) ||
        parsed.range.length !== 2 ||
        typeof parsed.range[0] !== 'number' ||
        typeof parsed.range[1] !== 'number' ||
        !Number.isFinite(Math.fround(parsed.range[0])) ||
        !Number.isFinite(Math.fround(parsed.range[1])) ||
        parsed.range[0] > parsed.range[1]
      ) {
        throw new SandboxOutputValidationError(
          'Mode "score-residues" optional "range" must be [min, max] with finite float32 numbers and min <= max.',
        );
      }
      range = [Math.fround(parsed.range[0]), Math.fround(parsed.range[1])];
    }

    const label =
      typeof meta.trackLabel === 'string' && meta.trackLabel.trim()
        ? meta.trackLabel.trim().slice(0, MAX_TRACK_LABEL_CHARS)
        : 'Custom score';

    const meanVal =
      sm.numResidues > 0 && Number.isFinite(sum) ? sum / sm.numResidues : 0;

    const outTrack: ResidueTrackArtifact = {
      kind: 'ResidueTrack',
      id: makeDerivedArtifactId('ct-track', meta, { values: f32List, unit, range }),
      label,
      sourceModelId: 'code-transform',
      parentStructureId: sm.parentStructureId,
      quantity: 'custom-script-score',
      ...(unit ? { unit } : {}),
      ...(range ? { range } : {}),
      residues: sm.residues,
      residueIds: [...sm.residueIds],
      values,
      summary: {
        mean: Number.isFinite(meanVal) ? meanVal : 0,
        max: sm.numResidues > 0 ? maxVal : 0,
        min: sm.numResidues > 0 ? minVal : 0,
      },
      provenance: { script: scriptProv },
    };

    // Paint upstream structure B-factors with the custom residue scores so 3D coloring works
    // out of the box (clamping to PDB fixed-width %6.2f bounds [-99.99, 999.99]).
    const upstreamStruct =
      inputs.structure?.kind === 'StructureArtifact' ? inputs.structure : undefined;
    let paintedStruct: StructureArtifact | undefined;
    if (upstreamStruct && (upstreamStruct.pdbText || upstreamStruct.cifText)) {
      const hasSignedRange =
        (range && range[0] < 0) || (sm.numResidues > 0 && minVal < 0);
      const bfactorSemantics: BfactorSemantics = hasSignedRange
        ? 'ddg-stability'
        : 'dynamics-prob';
      const paintOpts = { clampMin: -99.99, clampMax: 999.99, missingValue: 0 };
      const paintedPdb = upstreamStruct.pdbText
        ? paintStructureBfactors(upstreamStruct.pdbText, values, paintOpts)
        : '';
      const paintedCif = upstreamStruct.cifText
        ? paintStructureBfactors(upstreamStruct.cifText, values, paintOpts)
        : undefined;
      const {
        collection: _dropCollection,
        representativeSelection: _dropRep,
        trajectoryPdb: _dropTrajPdb,
        trajectoryFrameCount: _dropTrajCount,
        ...baseStruct
      } = upstreamStruct;
      paintedStruct = {
        ...baseStruct,
        id: makeDerivedArtifactId('ct-struct', meta, { values: f32List, unit, range }),
        label: `${upstreamStruct.label} (${label})`,
        sourceModelId: 'code-transform',
        parentStructureId: upstreamStruct.id,
        pdbText: paintedPdb,
        ...(paintedCif ? { cifText: paintedCif } : {}),
        bfactorSemantics,
        provenance: {
          ...(upstreamStruct.provenance ?? {}),
          script: scriptProv,
        },
      };
    }

    return paintedStruct ? { track: outTrack, structure: paintedStruct } : { track: outTrack };
  }

  if (mode === 'assay') {
    assertAllowedTopLevelKeys(
      parsed,
      new Set(['rows', 'columns', 'pass', 'composite', 'gates', 'label', 'summary', 'entityKind']),
      mode,
    );

    const validateStringField = (
      val: unknown,
      fieldName: string,
      maxChars: number,
      allowEmpty = false,
    ): string => {
      if (typeof val !== 'string') {
        throw new SandboxOutputValidationError(`Mode "assay" ${fieldName} must be a string.`);
      }
      if (val.includes('\0') || hasLoneSurrogate(val)) {
        throw new SandboxOutputValidationError(
          `Mode "assay" ${fieldName} must not contain NUL bytes or lone UTF-16 surrogates.`,
        );
      }
      const trimmed = val.trim();
      if (!allowEmpty && trimmed.length === 0) {
        throw new SandboxOutputValidationError(`Mode "assay" ${fieldName} must be a non-empty string.`);
      }
      if (trimmed.length > maxChars) {
        throw new SandboxOutputValidationError(
          `Mode "assay" ${fieldName} exceeds maximum length of ${maxChars} characters.`,
        );
      }
      return trimmed;
    };

    const validateCellValue = (
      val: unknown,
      fieldPath: string,
    ): { num: number | null; wasBool: boolean } => {
      if (val === null) return { num: null, wasBool: false };
      if (typeof val === 'boolean') return { num: val ? 1 : 0, wasBool: true };
      if (typeof val === 'number' && Number.isFinite(val)) {
        return { num: val, wasBool: false };
      }
      throw new SandboxOutputValidationError(
        `Mode "assay" ${fieldPath} must be a finite number, boolean, or null (got ${String(val)}).`,
      );
    };

    const tableLabel =
      parsed.label !== undefined
        ? validateStringField(parsed.label, 'label', MAX_ASSAY_LABEL_CHARS)
        : 'Assay Verdict';

    let entityKind: PropertyTableArtifact['entityKind'] = 'candidate';
    if (parsed.entityKind !== undefined) {
      if (
        typeof parsed.entityKind !== 'string' ||
        !VALID_ASSAY_ENTITY_KINDS.has(parsed.entityKind as PropertyTableArtifact['entityKind'])
      ) {
        throw new SandboxOutputValidationError(
          `Mode "assay" entityKind must be one of: ${[...VALID_ASSAY_ENTITY_KINDS].join(', ')}.`,
        );
      }
      entityKind = parsed.entityKind as PropertyTableArtifact['entityKind'];
    }

    const columnsByKey = new Map<string, PropertyTableColumn>();
    const colOrder: string[] = [];
    const registerCol = (col: PropertyTableColumn): void => {
      if (FORBIDDEN_KEYS.has(col.key)) {
        throw new SandboxOutputValidationError(`Mode "assay" column key "${col.key}" is forbidden.`);
      }
      if (columnsByKey.has(col.key)) return;
      if (colOrder.length >= MAX_ASSAY_COLUMNS) {
        throw new SandboxOutputValidationError(
          `Mode "assay" exceeds maximum of ${MAX_ASSAY_COLUMNS} columns.`,
        );
      }
      columnsByKey.set(col.key, col);
      colOrder.push(col.key);
    };

    if (parsed.columns !== undefined) {
      if (!Array.isArray(parsed.columns)) {
        throw new SandboxOutputValidationError('Mode "assay" optional "columns" must be an array.');
      }
      if (parsed.columns.length > MAX_ASSAY_COLUMNS) {
        throw new SandboxOutputValidationError(
          `Mode "assay" returned ${parsed.columns.length} columns, exceeding cap of ${MAX_ASSAY_COLUMNS}.`,
        );
      }
      const explicitKeys = new Set<string>();
      for (let i = 0; i < parsed.columns.length; i++) {
        const rawCol = parsed.columns[i];
        if (!isPlainRecord(rawCol)) {
          throw new SandboxOutputValidationError(`Mode "assay" columns[${i}] must be a plain object.`);
        }
        for (const k of Object.keys(rawCol)) {
          if (k !== 'key' && k !== 'label' && k !== 'category' && k !== 'type' && k !== 'units') {
            throw new SandboxOutputValidationError(
              `Unexpected key "${k}" in assay columns[${i}] (allowed: key, label, category, type, units).`,
            );
          }
        }
        const key = validateStringField(rawCol.key, `columns[${i}].key`, MAX_ASSAY_KEY_CHARS);
        if (FORBIDDEN_KEYS.has(key)) {
          throw new SandboxOutputValidationError(`Mode "assay" columns[${i}].key "${key}" is forbidden.`);
        }
        if (explicitKeys.has(key)) {
          throw new SandboxOutputValidationError(`Mode "assay" columns contains duplicate key "${key}".`);
        }
        explicitKeys.add(key);
        const label =
          rawCol.label !== undefined
            ? validateStringField(rawCol.label, `columns[${i}].label`, MAX_ASSAY_LABEL_CHARS)
            : key;
        let type: PropertyTableColumn['type'] = 'metric';
        if (rawCol.type !== undefined) {
          if (
            typeof rawCol.type !== 'string' ||
            !VALID_ASSAY_COL_TYPES.has(rawCol.type as PropertyTableColumn['type'])
          ) {
            throw new SandboxOutputValidationError(
              `Mode "assay" columns[${i}].type must be one of: ${[...VALID_ASSAY_COL_TYPES].join(', ')}.`,
            );
          }
          type = rawCol.type as PropertyTableColumn['type'];
        }
        const category =
          rawCol.category !== undefined
            ? validateStringField(rawCol.category, `columns[${i}].category`, MAX_ASSAY_CATEGORY_CHARS)
            : undefined;
        const units =
          rawCol.units !== undefined
            ? validateStringField(rawCol.units, `columns[${i}].units`, MAX_ASSAY_UNITS_CHARS)
            : undefined;
        registerCol({
          key,
          label,
          type,
          ...(category ? { category } : {}),
          ...(units ? { units } : {}),
        });
      }
    }

    const rawRowsDraft: Array<{
      id: string;
      label: string;
      input: string;
      values: Map<string, number | null>;
    }> = [];
    const seenRowIds = new Set<string>();
    const inferredBoolOnly = new Map<string, boolean>();

    if (parsed.rows !== undefined) {
      if (
        parsed.pass !== undefined ||
        parsed.composite !== undefined ||
        parsed.gates !== undefined ||
        parsed.summary !== undefined
      ) {
        throw new SandboxOutputValidationError(
          'Mode "assay" cannot mix multi-row "rows" with top-level single-verdict fields (pass, composite, gates, summary).',
        );
      }
      if (!Array.isArray(parsed.rows)) {
        throw new SandboxOutputValidationError('Mode "assay" "rows" must be an array.');
      }
      if (parsed.rows.length > MAX_ASSAY_ROWS) {
        throw new SandboxOutputValidationError(
          `Mode "assay" returned ${parsed.rows.length} rows, exceeding cap of ${MAX_ASSAY_ROWS}.`,
        );
      }

      for (let i = 0; i < parsed.rows.length; i++) {
        const entry = parsed.rows[i];
        if (!isPlainRecord(entry)) {
          throw new SandboxOutputValidationError(`Mode "assay" rows[${i}] must be a plain object.`);
        }
        for (const k of Object.keys(entry)) {
          if (
            k !== 'id' &&
            k !== 'label' &&
            k !== 'input' &&
            k !== 'pass' &&
            k !== 'composite' &&
            k !== 'values'
          ) {
            throw new SandboxOutputValidationError(
              `Unexpected key "${k}" in assay rows[${i}] (allowed: id, label, input, pass, composite, values).`,
            );
          }
        }
        const id =
          entry.id !== undefined
            ? validateStringField(entry.id, `rows[${i}].id`, MAX_ASSAY_LABEL_CHARS)
            : `row-${i}`;
        if (seenRowIds.has(id)) {
          throw new SandboxOutputValidationError(`Mode "assay" rows contains duplicate id "${id}".`);
        }
        seenRowIds.add(id);

        const label =
          entry.label !== undefined
            ? validateStringField(entry.label, `rows[${i}].label`, MAX_ASSAY_LABEL_CHARS)
            : id;
        const inputStr =
          entry.input !== undefined
            ? validateStringField(entry.input, `rows[${i}].input`, MAX_ASSAY_INPUT_CHARS, true)
            : label;

        const valMap = new Map<string, number | null>();
        if (entry.pass !== undefined) {
          if (typeof entry.pass !== 'boolean') {
            throw new SandboxOutputValidationError(`Mode "assay" rows[${i}].pass must be a boolean.`);
          }
          registerCol({ key: 'pass', label: 'Pass', category: 'Verdict', type: 'classification' });
          valMap.set('pass', entry.pass ? 1 : 0);
        }
        if (entry.composite !== undefined) {
          const cv = validateCellValue(entry.composite, `rows[${i}].composite`);
          if (cv.wasBool) {
            throw new SandboxOutputValidationError(
              `Mode "assay" rows[${i}].composite must be a finite number or null.`,
            );
          }
          registerCol({ key: 'composite', label: 'Composite', category: 'Verdict', type: 'metric' });
          valMap.set('composite', cv.num);
        }
        if (entry.values !== undefined) {
          if (!isPlainRecord(entry.values)) {
            throw new SandboxOutputValidationError(`Mode "assay" rows[${i}].values must be a plain object.`);
          }
          for (const rawKey of Object.keys(entry.values)) {
            const key = validateStringField(rawKey, `rows[${i}].values key`, MAX_ASSAY_KEY_CHARS);
            if (FORBIDDEN_KEYS.has(key)) {
              throw new SandboxOutputValidationError(
                `Mode "assay" rows[${i}].values key "${key}" is forbidden.`,
              );
            }
            if (valMap.has(key)) {
              throw new SandboxOutputValidationError(
                `Mode "assay" rows[${i}].values key "${key}" duplicates an existing key or reserved field.`,
              );
            }
            const cv = validateCellValue(entry.values[rawKey], `rows[${i}].values.${key}`);
            if (!columnsByKey.has(key)) {
              inferredBoolOnly.set(key, cv.wasBool);
              registerCol({
                key,
                label: key,
                type: cv.wasBool ? 'classification' : 'metric',
              });
            } else if (inferredBoolOnly.has(key) && !cv.wasBool && cv.num !== null) {
              inferredBoolOnly.set(key, false);
              const existing = columnsByKey.get(key)!;
              if (existing.type === 'classification') {
                columnsByKey.set(key, { ...existing, type: 'metric' });
              }
            }
            valMap.set(key, cv.num);
          }
        }
        rawRowsDraft.push({ id, label, input: inputStr, values: valMap });
      }
    } else {
      // Single-verdict shorthand: { pass: boolean, composite?: number|null, gates?: Record<string, boolean|number|null>, label?, summary? }
      if (typeof parsed.pass !== 'boolean') {
        throw new SandboxOutputValidationError(
          'Mode "assay" must return either { rows: [...] } or a single verdict { pass: boolean, composite?, gates? }.',
        );
      }
      const summary =
        parsed.summary !== undefined
          ? validateStringField(parsed.summary, 'summary', MAX_ASSAY_INPUT_CHARS, true)
          : tableLabel;
      const valMap = new Map<string, number | null>();
      registerCol({ key: 'pass', label: 'Pass', category: 'Verdict', type: 'classification' });
      valMap.set('pass', parsed.pass ? 1 : 0);

      if (parsed.composite !== undefined) {
        const cv = validateCellValue(parsed.composite, 'composite');
        if (cv.wasBool) {
          throw new SandboxOutputValidationError('Mode "assay" composite must be a finite number or null.');
        }
        registerCol({ key: 'composite', label: 'Composite', category: 'Verdict', type: 'metric' });
        valMap.set('composite', cv.num);
      }

      if (parsed.gates !== undefined) {
        if (!isPlainRecord(parsed.gates)) {
          throw new SandboxOutputValidationError('Mode "assay" optional "gates" must be a plain object.');
        }
        for (const rawKey of Object.keys(parsed.gates)) {
          const key = validateStringField(rawKey, 'gates key', MAX_ASSAY_KEY_CHARS);
          if (FORBIDDEN_KEYS.has(key)) {
            throw new SandboxOutputValidationError(`Mode "assay" gates key "${key}" is forbidden.`);
          }
          if (key === 'pass' || key === 'composite') {
            throw new SandboxOutputValidationError(
              `Mode "assay" gates key "${key}" is reserved for top-level verdict fields.`,
            );
          }
          if (valMap.has(key)) {
            throw new SandboxOutputValidationError(
              `Mode "assay" gates contains duplicate key "${key}".`,
            );
          }
          const cv = validateCellValue(parsed.gates[rawKey], `gates.${key}`);
          registerCol({
            key,
            label: key,
            category: 'Gate',
            type: cv.wasBool ? 'classification' : 'metric',
          });
          valMap.set(key, cv.num);
        }
      }

      rawRowsDraft.push({
        id: 'verdict',
        label: tableLabel,
        input: summary,
        values: valMap,
      });
    }

    const columns: PropertyTableColumn[] = colOrder.map((k) => {
      const col = columnsByKey.get(k)!;
      return {
        key: col.key,
        label: col.label,
        ...(col.category ? { category: col.category } : {}),
        type: col.type,
        ...(col.units ? { units: col.units } : {}),
      };
    });

    const rows: PropertyTableRow[] = rawRowsDraft.map((draft) => {
      const values: Record<string, number | null> = {};
      for (const col of columns) {
        const v = draft.values.has(col.key) ? draft.values.get(col.key)! : null;
        Object.defineProperty(values, col.key, {
          value: v,
          enumerable: true,
          writable: true,
          configurable: true,
        });
      }
      return {
        id: draft.id,
        label: draft.label,
        input: draft.input,
        values,
      };
    });

    const outTable: PropertyTableArtifact = {
      kind: 'PropertyTable',
      id: makeDerivedArtifactId('ct-assay', meta, {
        label: tableLabel,
        entityKind,
        columns,
        rows,
      }),
      label: tableLabel,
      sourceModelId: 'code-transform',
      entityKind,
      columns,
      rows,
      provenance: { script: scriptProv },
    };

    return { table: outTable };
  }

  throw new SandboxOutputValidationError(`Unsupported code-transform mode "${String(mode)}".`);
}

/**
 * Shape-only deep validator for hydrated `code-transform` session outputs (Gist / R2 / memo).
 * Rejects tampered artifacts even when upstream inputs are absent.
 */
export function validateHydratedCodeTransformArtifact(
  portName: string,
  raw: unknown,
): CanonicalArtifact {
  if (!isPlainRecord(raw)) {
    throw new SandboxOutputValidationError(`Hydrated "${portName}" artifact must be an object.`);
  }
  const kind = raw.kind;
  const id = raw.id;
  if (typeof id !== 'string' || !id.trim()) {
    throw new SandboxOutputValidationError(`Hydrated "${portName}" artifact missing valid id.`);
  }

  if (portName === 'sequences' && kind === 'SequenceSet') {
    const candidates = raw.candidates;
    if (!Array.isArray(candidates) || candidates.length > 2048) {
      throw new SandboxOutputValidationError('Hydrated SequenceSet has invalid candidates list.');
    }
    for (let i = 0; i < candidates.length; i++) {
      const c = candidates[i];
      if (
        !isPlainRecord(c) ||
        typeof c.id !== 'string' ||
        typeof c.sequence !== 'string' ||
        !VALID_AA_SEQUENCE_RE.test(c.sequence.toUpperCase())
      ) {
        throw new SandboxOutputValidationError(
          `Hydrated SequenceSet candidate[${i}] has invalid shape or sequence.`,
        );
      }
      if (c.score !== null && c.score !== undefined && (typeof c.score !== 'number' || !Number.isFinite(c.score))) {
        throw new SandboxOutputValidationError(`Hydrated SequenceSet candidate[${i}] has non-finite score.`);
      }
    }
    return raw as unknown as SequenceSet;
  }

  if (portName === 'folds' && kind === 'FoldedStructure') {
    const folds = raw.folds;
    if (!Array.isArray(folds) || folds.length > 512) {
      throw new SandboxOutputValidationError('Hydrated FoldedStructure has invalid folds list.');
    }
    for (let i = 0; i < folds.length; i++) {
      const f = folds[i];
      if (!isPlainRecord(f) || typeof f.sequenceId !== 'string' || typeof f.sequence !== 'string') {
        throw new SandboxOutputValidationError(`Hydrated FoldedStructure folds[${i}] is malformed.`);
      }
    }
    return raw as unknown as FoldedStructure;
  }

  if (portName === 'metrics' && kind === 'DesignabilityMetrics') {
    const rows = raw.rows;
    if (!Array.isArray(rows) || rows.length > 2048) {
      throw new SandboxOutputValidationError('Hydrated DesignabilityMetrics has invalid rows list.');
    }
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      if (
        !isPlainRecord(r) ||
        typeof r.sequenceId !== 'string' ||
        typeof r.scRmsd !== 'number' ||
        !Number.isFinite(r.scRmsd)
      ) {
        throw new SandboxOutputValidationError(`Hydrated DesignabilityMetrics rows[${i}] is malformed.`);
      }
    }
    return raw as unknown as DesignabilityMetrics;
  }

  if (portName === 'track' && kind === 'ResidueTrack') {
    const residues = raw.residues;
    const vals = raw.values;
    if (typeof residues !== 'string' || residues.length > 5000) {
      throw new SandboxOutputValidationError('Hydrated ResidueTrack has invalid residues string.');
    }
    const arr =
      vals instanceof Float32Array
        ? vals
        : Array.isArray(vals)
          ? new Float32Array(vals as number[])
          : null;
    if (!arr || arr.length !== residues.length) {
      throw new SandboxOutputValidationError('Hydrated ResidueTrack values length mismatch.');
    }
    for (let i = 0; i < arr.length; i++) {
      if (!Number.isFinite(arr[i])) {
        throw new SandboxOutputValidationError(`Hydrated ResidueTrack values[${i}] is non-finite.`);
      }
    }
    return {
      ...(raw as unknown as ResidueTrackArtifact),
      values: arr,
    };
  }

  if (portName === 'table' && kind === 'PropertyTable') {
    const checkHydratedStr = (val: unknown, maxChars: number, allowEmpty = false): val is string =>
      typeof val === 'string' &&
      (allowEmpty || val.trim().length > 0) &&
      val.length <= maxChars &&
      !val.includes('\0') &&
      !hasLoneSurrogate(val);

    if (!checkHydratedStr(id, MAX_ASSAY_LABEL_CHARS)) {
      throw new SandboxOutputValidationError('Hydrated PropertyTable has invalid id.');
    }
    const entityKind = raw.entityKind;
    if (
      typeof entityKind !== 'string' ||
      !VALID_ASSAY_ENTITY_KINDS.has(entityKind as PropertyTableArtifact['entityKind'])
    ) {
      throw new SandboxOutputValidationError('Hydrated PropertyTable has invalid entityKind.');
    }
    const rawCols = raw.columns;
    const rawRows = raw.rows;
    if (!Array.isArray(rawCols) || rawCols.length > MAX_ASSAY_COLUMNS) {
      throw new SandboxOutputValidationError('Hydrated PropertyTable has invalid columns list.');
    }
    if (!Array.isArray(rawRows) || rawRows.length > MAX_ASSAY_ROWS) {
      throw new SandboxOutputValidationError('Hydrated PropertyTable has invalid rows list.');
    }
    const colKeys = new Set<string>();
    const columns: PropertyTableColumn[] = [];
    for (let i = 0; i < rawCols.length; i++) {
      const c = rawCols[i];
      if (
        !isPlainRecord(c) ||
        !checkHydratedStr(c.key, MAX_ASSAY_KEY_CHARS) ||
        FORBIDDEN_KEYS.has(c.key) ||
        colKeys.has(c.key) ||
        !checkHydratedStr(c.label, MAX_ASSAY_LABEL_CHARS) ||
        typeof c.type !== 'string' ||
        !VALID_ASSAY_COL_TYPES.has(c.type as PropertyTableColumn['type'])
      ) {
        throw new SandboxOutputValidationError(`Hydrated PropertyTable columns[${i}] is malformed.`);
      }
      if (c.category !== undefined && !checkHydratedStr(c.category, MAX_ASSAY_CATEGORY_CHARS)) {
        throw new SandboxOutputValidationError(
          `Hydrated PropertyTable columns[${i}].category is malformed.`,
        );
      }
      if (c.units !== undefined && !checkHydratedStr(c.units, MAX_ASSAY_UNITS_CHARS)) {
        throw new SandboxOutputValidationError(`Hydrated PropertyTable columns[${i}].units is malformed.`);
      }
      colKeys.add(c.key);
      columns.push({
        key: c.key,
        label: c.label,
        ...(typeof c.category === 'string' ? { category: c.category } : {}),
        type: c.type as PropertyTableColumn['type'],
        ...(typeof c.units === 'string' ? { units: c.units } : {}),
      });
    }

    const rowIds = new Set<string>();
    const rows: PropertyTableRow[] = [];
    for (let i = 0; i < rawRows.length; i++) {
      const r = rawRows[i];
      if (
        !isPlainRecord(r) ||
        !checkHydratedStr(r.id, MAX_ASSAY_LABEL_CHARS) ||
        rowIds.has(r.id) ||
        !checkHydratedStr(r.label, MAX_ASSAY_LABEL_CHARS) ||
        !checkHydratedStr(r.input, MAX_ASSAY_INPUT_CHARS, true) ||
        !isPlainRecord(r.values)
      ) {
        throw new SandboxOutputValidationError(`Hydrated PropertyTable rows[${i}] is malformed.`);
      }
      rowIds.add(r.id);
      const rowKeys = Object.keys(r.values);
      if (rowKeys.length > MAX_ASSAY_COLUMNS) {
        throw new SandboxOutputValidationError(
          `Hydrated PropertyTable rows[${i}].values exceeds column limit.`,
        );
      }
      for (const k of rowKeys) {
        if (FORBIDDEN_KEYS.has(k) || !colKeys.has(k)) {
          throw new SandboxOutputValidationError(
            `Hydrated PropertyTable rows[${i}].values has invalid key "${k}".`,
          );
        }
        const v = r.values[k];
        if (v !== null && (typeof v !== 'number' || !Number.isFinite(v))) {
          throw new SandboxOutputValidationError(
            `Hydrated PropertyTable rows[${i}].values.${k} must be a finite number or null.`,
          );
        }
      }
      // Explicitly populate every declared column key via Object.defineProperty (null-filled)
      // so prototype properties (e.g. a column named "toString") can never leak through.
      const cleanValues: Record<string, number | null> = {};
      for (const col of columns) {
        const v = Object.prototype.hasOwnProperty.call(r.values, col.key)
          ? (r.values[col.key] as number | null)
          : null;
        Object.defineProperty(cleanValues, col.key, {
          value: v,
          enumerable: true,
          writable: true,
          configurable: true,
        });
      }
      rows.push({
        id: r.id,
        label: r.label,
        input: r.input,
        values: cleanValues,
      });
    }

    const label = checkHydratedStr(raw.label, MAX_ASSAY_LABEL_CHARS) ? raw.label : undefined;
    // Always pin hydrated code-transform PropertyTable sourceModelId to 'code-transform'
    const sourceModelId = 'code-transform';
    const rawProv = isPlainRecord(raw.provenance) ? raw.provenance : undefined;
    const rawScriptProv = rawProv && isPlainRecord(rawProv.script) ? rawProv.script : undefined;
    let provenance: ArtifactProvenance | undefined;
    if (
      rawScriptProv &&
      typeof rawScriptProv.sha256 === 'string' &&
      rawScriptProv.sha256.length === 64 &&
      rawScriptProv.runtime === 'quickjs-v1' &&
      typeof rawScriptProv.runtimePackage === 'string' &&
      typeof rawScriptProv.helperLib === 'string' &&
      typeof rawScriptProv.inputSha256 === 'string' &&
      typeof rawScriptProv.seed === 'number' &&
      Number.isFinite(rawScriptProv.seed) &&
      typeof rawScriptProv.fuelUsed === 'number' &&
      Number.isFinite(rawScriptProv.fuelUsed)
    ) {
      const logs = sanitizeLogs(rawScriptProv.logs);
      provenance = {
        script: {
          sha256: rawScriptProv.sha256,
          runtime: rawScriptProv.runtime,
          runtimePackage: rawScriptProv.runtimePackage,
          helperLib: rawScriptProv.helperLib,
          inputSha256: rawScriptProv.inputSha256,
          seed: rawScriptProv.seed,
          fuelUsed: rawScriptProv.fuelUsed,
          ...(logs ? { logs } : {}),
        },
      };
    }

    return {
      kind: 'PropertyTable',
      id,
      ...(label ? { label } : {}),
      sourceModelId,
      entityKind: entityKind as PropertyTableArtifact['entityKind'],
      columns,
      rows,
      ...(provenance ? { provenance } : {}),
    };
  }

  if (portName === 'structure' && kind === 'StructureArtifact') {
    const MAX_HYDRATED_STRUCT_CHARS = 8 * 1024 * 1024;
    if (
      typeof raw.pdbText !== 'string' ||
      raw.pdbText.length > MAX_HYDRATED_STRUCT_CHARS ||
      (raw.cifText !== undefined &&
        (typeof raw.cifText !== 'string' || raw.cifText.length > MAX_HYDRATED_STRUCT_CHARS)) ||
      typeof raw.sequence !== 'string' ||
      raw.sequence.length > 5000 ||
      typeof raw.length !== 'number' ||
      !Number.isFinite(raw.length) ||
      raw.length < 0
    ) {
      throw new SandboxOutputValidationError('Hydrated StructureArtifact has invalid shape.');
    }
    const toFloat32 = (v: unknown): Float32Array => {
      if (v instanceof Float32Array) return v;
      if (Array.isArray(v)) {
        const out = new Float32Array(v.length);
        for (let i = 0; i < v.length; i++) {
          const n = Number(v[i]);
          out[i] = Number.isFinite(n) ? n : 0;
        }
        return out;
      }
      return new Float32Array(0);
    };
    const {
      collection: _dropCollection,
      representativeSelection: _dropRep,
      trajectoryPdb: _dropTrajPdb,
      trajectoryFrameCount: _dropTrajCount,
      ...safeRaw
    } = raw as unknown as StructureArtifact;
    return {
      ...safeRaw,
      caCoords: toFloat32(raw.caCoords),
      backbone4Coords: toFloat32(raw.backbone4Coords),
      sourceModelId: 'code-transform',
    };
  }

  throw new SandboxOutputValidationError(
    `Hydrated code-transform output port "${portName}" has unexpected kind "${String(kind)}".`,
  );
}

export function extractArtifactScriptSha256(artifact: CanonicalArtifact | undefined): string | null {
  if (!artifact || typeof artifact !== 'object') return null;
  const prov = (artifact as { provenance?: ArtifactProvenance }).provenance;
  const sha = prov?.script?.sha256;
  return typeof sha === 'string' && sha.length === 64 ? sha : null;
}
