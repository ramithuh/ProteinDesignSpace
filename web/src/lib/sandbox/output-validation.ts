// Strict guest -> host boundary validation and fresh canonical artifact construction.
// PRINCIPLE: Nothing guest-shaped ever becomes a host object. Every artifact is freshly
// constructed field-by-field after prototype-pollution stripping and exact schema checks.

import type {
  ArtifactProvenance,
  CanonicalArtifact,
  DesignabilityMetrics,
  DesignabilityRow,
  FoldedCandidate,
  FoldedStructure,
  ResidueTrackArtifact,
  SequenceCandidate,
  SequenceSet,
} from '$lib/engine/types';
import { computeUploadDigest } from '$lib/engine/param-validation';
import { SANDBOX_LIMITS } from './limits';
import type { CodeTransformMode } from './types';

const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const VALID_AA_SEQUENCE_RE = /^[ACDEFGHIKLMNPQRSTVWYX]{1,4096}$/;
const MAX_TRANSFORMED_SEQUENCES = 256;
const MAX_TRACK_UNIT_CHARS = 16;
const MAX_TRACK_LABEL_CHARS = 64;
const utf8Encoder = new TextEncoder();

export class SandboxOutputValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SandboxOutputValidationError';
  }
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
  trackLabel?: string;
  structureMeta?: {
    parentStructureId: string;
    residues: string;
    residueIds: string[];
    numResidues: number;
  };
}

function buildScriptProvenance(meta: ScriptProvenanceMeta): NonNullable<ArtifactProvenance['script']> {
  return {
    sha256: meta.scriptSha256,
    runtime: meta.runtime,
    runtimePackage: meta.runtimePackage,
    helperLib: meta.helperLib,
    inputSha256: meta.inputSha256,
    seed: meta.seed,
    fuelUsed: meta.fuelUsed,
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
      if (!VALID_AA_SEQUENCE_RE.test(cleanSeq)) {
        throw new SandboxOutputValidationError(
          `Mode "transform-sequences" sequences[${i}].sequence contains invalid residue characters or invalid length (must match ^[ACDEFGHIKLMNPQRSTVWYX]{1,4096}$).`,
        );
      }

      const base = cloneSequenceCandidate(seqIn.candidates[from]);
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
          : { chainLengths: undefined, chainIds: undefined }),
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
    const outFolds: FoldedStructure = {
      kind: 'FoldedStructure',
      id: makeDerivedArtifactId('ct-folds', meta, keep),
      parentStructureId: foldIn.parentStructureId,
      ...(foldIn.sourceStructureId ? { sourceStructureId: foldIn.sourceStructureId } : {}),
      ...(foldIn.collectionKind ? { collectionKind: foldIn.collectionKind } : {}),
      provenance: { script: scriptProv },
      folds: keep.map((idx) => cloneFoldCandidate(foldIn.folds[idx], scriptProv)),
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

    return { track: outTrack };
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
