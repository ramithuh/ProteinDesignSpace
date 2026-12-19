// Allow-listed host -> guest JSON projection builder for `code-transform`.
// Drops upstream graphs, host tokens, and typed-array buffers; converts coordinates
// to plain JSON number arrays and enforces `maxInputJsonBytes`.

import { computeUploadDigest } from '$lib/engine/param-validation';
import { parseStructureText } from '$lib/protein-ops/pdb';
import type {
  CanonicalArtifact,
  DesignabilityMetrics,
  FoldedStructure,
  MutationMatrixArtifact,
  PropertyTableArtifact,
  ResidueTrackArtifact,
  SequenceSet,
  StructureArtifact,
} from '$lib/engine/types';
import { SANDBOX_LIMITS } from './limits';
import type { CodeTransformMode } from './types';

const utf8Encoder = new TextEncoder();

export interface ProjectedSandboxInput {
  inputJson: string;
  inputSha256: string;
  byteLength: number;
  /** Host-side metadata needed to reconstruct ResidueTrack without trusting guest residue labels. */
  structureMeta?: {
    parentStructureId: string;
    residues: string;
    residueIds: string[];
    numResidues: number;
  };
}

function finiteOrNull(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function projectStructureForGuest(struct: StructureArtifact): {
  payload: Record<string, unknown>;
  meta: NonNullable<ProjectedSandboxInput['structureMeta']>;
} {
  const rawLen = struct.length || Math.floor((struct.caCoords?.length ?? 0) / 3);
  if (rawLen > 5000) {
    throw new Error(
      `Structure has ${rawLen} residues, exceeding the sandbox projection limit of 5000 residues.`,
    );
  }
  const numResidues = Math.max(0, rawLen);
  const caCoords = struct.caCoords ?? new Float32Array(0);
  const bb4 = struct.backbone4Coords;

  // Attempt to extract B-factors & residue numbering from pdbText via host parser if available
  let parsedBfactors: Float32Array | null = null;
  let parsedChainIds: string[] | null = null;
  let parsedResNums: number[] | null = null;
  let parsedICodes: string[] | null = null;
  let parsedSeq: string | null = null;

  if (typeof struct.pdbText === 'string' && struct.pdbText.trim().length > 0) {
    try {
      // Try nucleic-inclusive parse first (handles RNA/DNA and full complexes), then fall back
      // to protein-only parse (handles pdb-input artifacts on protein+RNA complexes where
      // struct.length counts protein residues only).
      let parsed = parseStructureText(struct.pdbText, { includeNucleic: true });
      if (!parsed || parsed.nResidues !== numResidues) {
        const proteinOnly = parseStructureText(struct.pdbText, { includeNucleic: false });
        if (proteinOnly && proteinOnly.nResidues === numResidues) {
          parsed = proteinOnly;
        }
      }
      if (parsed && parsed.nResidues === numResidues) {
        parsedChainIds = parsed.chainIds;
        parsedResNums = parsed.resNums;
        parsedICodes = parsed.insCodes ?? null;
        parsedSeq = parsed.sequence;
        // Extract primary-altLoc polymer B-factors aligned to parsed (chain, resNum, insCode):
        // CA for protein residues, C1'/C1* (fallback C4'/C4* -> P) for RNA/DNA residues.
        // Stop at ENDMDL so multi-model PDBs never mix Model 2 atoms into Model 1.
        const altScore = (ch: string): number => {
          if (ch === ' ') return 5;
          if (ch === 'A') return 4;
          if (ch === '1') return 3;
          if (ch === 'B') return 2;
          if (ch === '2') return 1;
          return 0;
        };
        const bByResKey = new Map<string, { prio: number; b: number }>();
        const lines = struct.pdbText.split(/\r?\n/);
        for (const line of lines) {
          if (line.startsWith('ENDMDL')) break;
          const isAtom = line.startsWith('ATOM  ');
          const isHet = !isAtom && line.startsWith('HETATM');
          if (!isAtom && !isHet) continue;
          const atomName = line.slice(12, 16).trim();
          let atomPrio = 0;
          if (atomName === 'CA' || atomName === "C1'" || atomName === 'C1*') atomPrio = 3;
          else if (atomName === "C4'" || atomName === 'C4*') atomPrio = 2;
          else if (atomName === 'P') atomPrio = 1;
          else continue;
          const altLoc = line[16] ?? ' ';
          const aScore = altScore(altLoc);
          if (aScore === 0) continue;
          const chain = line[21]?.trim() || 'A';
          const rawResNumStr = line.slice(22, 26).trim();
          const parsedResNum = parseInt(rawResNumStr, 10);
          const normResNum = Number.isFinite(parsedResNum) ? String(parsedResNum) : rawResNumStr;
          const insCode = (line[26] ?? ' ').trim();
          const resKey = `${chain}:${normResNum}:${insCode}`;
          const bRaw = Number(line.slice(60, 66).trim());
          const b = Number.isFinite(bRaw) ? bRaw : 0;
          // Prefer ATOM over HETATM, then higher atom priority, then higher altLoc priority
          const prio = (isAtom ? 1000 : 0) + atomPrio * 100 + aScore;
          const prev = bByResKey.get(resKey);
          if (!prev || prio > prev.prio) {
            bByResKey.set(resKey, { prio, b });
          }
        }
        let matched = 0;
        const bList = new Float32Array(numResidues);
        for (let k = 0; k < numResidues; k++) {
          const resKey = `${parsed.chainIds[k] ?? 'A'}:${parsed.resNums[k]}:${parsed.insCodes?.[k] ?? ''}`;
          const hit = bByResKey.get(resKey);
          if (hit) {
            bList[k] = hit.b;
            matched++;
          }
        }
        if (matched === numResidues) {
          parsedBfactors = bList;
        }
      }
    } catch {
      // Fallback to artifact fields directly
    }
  }

  const seqSource =
    (typeof struct.sequence === 'string' && struct.sequence.length >= numResidues
      ? struct.sequence
      : parsedSeq) ?? 'A'.repeat(numResidues);
  const residuesSeq = seqSource.slice(0, numResidues).padEnd(numResidues, 'X');

  const residues: Array<Record<string, unknown>> = [];
  const residueIds: string[] = [];

  for (let i = 0; i < numResidues; i++) {
    const chain =
      struct.sourceResidues?.[i]?.authChainId ??
      struct.chainIds?.[i] ??
      parsedChainIds?.[i] ??
      'A';
    const resSeq =
      struct.sourceResidues?.[i]?.resNum ??
      parsedResNums?.[i] ??
      i + 1;
    const iCode = struct.insCodes?.[i] ?? parsedICodes?.[i] ?? '';
    const aa = residuesSeq[i] ?? 'X';
    const ca =
      i * 3 + 2 < caCoords.length
        ? [Number(caCoords[i * 3]), Number(caCoords[i * 3 + 1]), Number(caCoords[i * 3 + 2])]
        : null;

    let n: number[] | null = null;
    let c: number[] | null = null;
    let o: number[] | null = null;
    if (bb4 && i * 12 + 11 < bb4.length) {
      const base = i * 12;
      n = [Number(bb4[base]), Number(bb4[base + 1]), Number(bb4[base + 2])];
      c = [Number(bb4[base + 6]), Number(bb4[base + 7]), Number(bb4[base + 8])];
      o = [Number(bb4[base + 9]), Number(bb4[base + 10]), Number(bb4[base + 11])];
    }

    const bfactor = parsedBfactors ? Number(parsedBfactors[i]) : null;
    residueIds.push(`${chain}${resSeq}${iCode}`);
    residues.push({
      index: i,
      chain,
      resSeq,
      iCode,
      aa,
      ca,
      n,
      c,
      o,
      bfactor,
    });
  }

  const includePdbText =
    typeof struct.pdbText === 'string' &&
    struct.pdbText.length > 0 &&
    struct.pdbText.length <= 2 * 1024 * 1024;

  return {
    payload: {
      id: struct.id,
      numResidues,
      sequence: residuesSeq,
      residues,
      ...(includePdbText ? { pdbText: struct.pdbText } : {}),
    },
    meta: {
      parentStructureId: struct.id,
      residues: residuesSeq,
      residueIds,
      numResidues,
    },
  };
}

function projectSequencesForGuest(seqArt: SequenceSet): Array<Record<string, unknown>> {
  return seqArt.candidates.map((c, index) => ({
    index,
    id: c.id,
    sequence: c.sequence,
    score: finiteOrNull(c.score),
    globalScore: finiteOrNull(c.globalScore),
    backboneId: c.sourceStructureId ?? seqArt.parentStructureId ?? null,
    designIndex: finiteOrNull(c.designIndex),
    sampleIndex: finiteOrNull(c.sampleIndex),
    chainLengths: Array.isArray(c.chainLengths) ? c.chainLengths.map(Number) : null,
    chainIds: Array.isArray(c.chainIds) ? c.chainIds.map(String) : null,
    polymerType: c.polymerType ?? seqArt.polymerType ?? 'protein',
    chainKinds: Array.isArray(c.chainKinds) ? c.chainKinds.map(String) : null,
  }));
}

function projectFoldsForGuest(
  foldArt: FoldedStructure,
  opts: { includePdbText?: boolean; maxTotalPdbBytes?: number } = {},
): Array<Record<string, unknown>> {
  const maxTotalPdbBytes = opts.maxTotalPdbBytes ?? 2 * 1024 * 1024;
  let pdbBytesUsed = 0;
  return foldArt.folds.map((f, index) => {
    let pdbText: string | undefined;
    let pdbTextOmitted = false;
    if (opts.includePdbText && typeof f.pdbText === 'string' && f.pdbText.length > 0) {
      const sz = f.pdbText.length;
      if (pdbBytesUsed + sz <= maxTotalPdbBytes) {
        pdbText = f.pdbText;
        pdbBytesUsed += sz;
      } else {
        pdbTextOmitted = true;
      }
    }
    return {
      index,
      sequenceId: f.sequenceId,
      sequence: f.sequence,
      meanPlddt: finiteOrNull(f.meanPlddt),
      ptm: finiteOrNull(f.ptm),
      ptmRna: finiteOrNull(f.ptmRna),
      iptm: finiteOrNull(f.iptm),
      ipsae: finiteOrNull(f.ipsae),
      multimerScore: finiteOrNull(f.multimerScore),
      foldModelId: f.foldModelId,
      sourceStructureId: f.sourceStructureId ?? foldArt.parentStructureId ?? null,
      ca: f.caCoords ? Array.from(f.caCoords, Number) : [],
      plddt: f.plddt ? Array.from(f.plddt, Number) : [],
      chainLengths: Array.isArray(f.chainLengths) ? f.chainLengths.map(Number) : null,
      chainIds: Array.isArray(f.chainIds) ? f.chainIds.map(String) : null,
      ...(f.chainPtm && typeof f.chainPtm === 'object'
        ? {
            chainPtm: Object.fromEntries(
              Object.entries(f.chainPtm).map(([k, v]) => [String(k), finiteOrNull(v)]),
            ),
          }
        : {}),
      ...(f.chainIptm && typeof f.chainIptm === 'object'
        ? {
            chainIptm: Object.fromEntries(
              Object.entries(f.chainIptm).map(([k, v]) => [String(k), finiteOrNull(v)]),
            ),
          }
        : {}),
      ...(pdbText !== undefined ? { pdbText } : {}),
      ...(pdbTextOmitted ? { pdbTextOmitted: true } : {}),
    };
  });
}

function projectMetricsForGuest(metricsArt: DesignabilityMetrics): Array<Record<string, unknown>> {
  return metricsArt.rows.map((r, index) => ({
    index,
    structureId: r.structureId,
    sequenceId: r.sequenceId,
    sequence: r.sequence,
    scRmsd: finiteOrNull(r.scRmsd),
    scTm: finiteOrNull(r.scTm),
    meanPlddt: finiteOrNull(r.meanPlddt),
    ptm: finiteOrNull(r.ptm),
    iptm: finiteOrNull(r.iptm),
    ipae: finiteOrNull(r.ipae),
    ipsae: finiteOrNull(r.ipsae),
    binderPlddt: finiteOrNull(r.binderPlddt),
    targetPlddt: finiteOrNull(r.targetPlddt),
    binderScRmsd: finiteOrNull(r.binderScRmsd),
    targetAlignedBinderRmsd: finiteOrNull(r.targetAlignedBinderRmsd),
    genMotifRmsd: finiteOrNull(r.genMotifRmsd),
    refoldMotifRmsd: finiteOrNull(r.refoldMotifRmsd),
    designable: Boolean(r.designable),
    failedGates: Array.isArray(r.failedGates) ? r.failedGates.map(String) : [],
    chainLengths: Array.isArray(r.chainLengths) ? r.chainLengths.map(Number) : null,
  }));
}

function projectPropertyTableForGuest(tableArt: PropertyTableArtifact): Record<string, unknown> {
  return {
    id: tableArt.id,
    label: tableArt.label ?? null,
    sourceModelId: tableArt.sourceModelId,
    entityKind: tableArt.entityKind,
    columns: tableArt.columns.map((c) => ({
      key: c.key,
      label: c.label,
      ...(c.category ? { category: c.category } : {}),
      type: c.type,
      ...(c.units ? { units: c.units } : {}),
    })),
    rows: tableArt.rows.map((r, index) => ({
      index,
      id: r.id,
      label: r.label,
      input: r.input,
      values: Object.fromEntries(
        Object.entries(r.values ?? {}).map(([k, v]) => [String(k), finiteOrNull(v)]),
      ),
    })),
  };
}

function projectMutationMatrixForGuest(mutArt: MutationMatrixArtifact): Record<string, unknown> {
  const numVals = mutArt.values ? mutArt.values.length : 0;
  // Cap dense matrix projection at 120,000 entries (~6,000 residues x 20 AA) to stay within JSON budget
  const includeDense = numVals > 0 && numVals <= 120_000;
  return {
    id: mutArt.id,
    label: mutArt.label ?? null,
    sourceModelId: mutArt.sourceModelId,
    metric: mutArt.metric,
    unit: mutArt.unit ?? null,
    direction: mutArt.direction,
    residues: mutArt.residues,
    residueIds: Array.isArray(mutArt.residueIds) ? mutArt.residueIds.map(String) : [],
    alphabet: mutArt.alphabet,
    ...(mutArt.meanPerPosition
      ? { meanPerPosition: Array.from(mutArt.meanPerPosition, (v) => finiteOrNull(v)) }
      : {}),
    ...(Array.isArray(mutArt.targetedMutations)
      ? {
          targetedMutations: mutArt.targetedMutations.map((tm) => ({
            mutation: tm.mutation,
            ...(tm.chainId ? { chainId: tm.chainId } : {}),
            ...(tm.residueId ? { residueId: tm.residueId } : {}),
            wildType: tm.wildType,
            mutant: tm.mutant,
            score: finiteOrNull(tm.score),
          })),
        }
      : {}),
    ...(includeDense
      ? { values: Array.from(mutArt.values, (v) => finiteOrNull(v)) }
      : numVals > 120_000
        ? { valuesOmitted: true }
        : {}),
  };
}

function projectResidueTrackForGuest(trackArt: ResidueTrackArtifact): Record<string, unknown> {
  return {
    id: trackArt.id,
    label: trackArt.label ?? null,
    sourceModelId: trackArt.sourceModelId,
    quantity: trackArt.quantity,
    unit: trackArt.unit ?? null,
    range: Array.isArray(trackArt.range) ? [Number(trackArt.range[0]), Number(trackArt.range[1])] : null,
    threshold: finiteOrNull(trackArt.threshold),
    residues: trackArt.residues,
    residueIds: Array.isArray(trackArt.residueIds) ? trackArt.residueIds.map(String) : [],
    values: trackArt.values ? Array.from(trackArt.values, (v) => finiteOrNull(v)) : [],
  };
}

export function buildSandboxInputProjection(
  mode: CodeTransformMode,
  inputs: Record<string, CanonicalArtifact>,
  maxInputJsonBytes = SANDBOX_LIMITS.maxInputJsonBytes,
): ProjectedSandboxInput {
  let root: Record<string, unknown>;
  let structureMeta: ProjectedSandboxInput['structureMeta'];

  if (mode === 'filter-sequences' || mode === 'transform-sequences') {
    const seqArt = inputs.sequences as SequenceSet | undefined;
    if (!seqArt || seqArt.kind !== 'SequenceSet') {
      throw new Error(`Mode "${mode}" requires a connected "sequences" (SequenceSet) input.`);
    }
    root = {
      mode,
      sequences: projectSequencesForGuest(seqArt),
    };
  } else if (mode === 'filter-folds') {
    const foldArt = inputs.folds as FoldedStructure | undefined;
    if (!foldArt || foldArt.kind !== 'FoldedStructure') {
      throw new Error('Mode "filter-folds" requires a connected "folds" (FoldedStructure) input.');
    }
    root = {
      mode,
      folds: projectFoldsForGuest(foldArt),
    };
  } else if (mode === 'filter-metrics') {
    const metricsArt = inputs.metrics as DesignabilityMetrics | undefined;
    if (!metricsArt || metricsArt.kind !== 'DesignabilityMetrics') {
      throw new Error(
        'Mode "filter-metrics" requires a connected "metrics" (DesignabilityMetrics) input.',
      );
    }
    root = {
      mode,
      rows: projectMetricsForGuest(metricsArt),
    };
  } else if (mode === 'score-residues') {
    const structArt = inputs.structure as StructureArtifact | undefined;
    if (!structArt || structArt.kind !== 'StructureArtifact') {
      throw new Error(
        'Mode "score-residues" requires a connected "structure" (StructureArtifact) input.',
      );
    }
    const projected = projectStructureForGuest(structArt);
    structureMeta = projected.meta;
    root = {
      mode,
      structure: projected.payload,
    };
  } else if (mode === 'assay') {
    const connected: string[] = [];
    const assayRoot: Record<string, unknown> = { mode, connected };

    const seqArt = inputs.sequences as SequenceSet | undefined;
    if (seqArt && seqArt.kind === 'SequenceSet') {
      connected.push('sequences');
      assayRoot.sequences = projectSequencesForGuest(seqArt);
    }
    const structArt = inputs.structure as StructureArtifact | undefined;
    if (structArt && structArt.kind === 'StructureArtifact') {
      connected.push('structure');
      const projected = projectStructureForGuest(structArt);
      structureMeta = projected.meta;
      assayRoot.structure = projected.payload;
    }
    const foldArt = inputs.folds as FoldedStructure | undefined;
    if (foldArt && foldArt.kind === 'FoldedStructure') {
      connected.push('folds');
      assayRoot.folds = projectFoldsForGuest(foldArt, { includePdbText: true, maxTotalPdbBytes: 1_500_000 });
    }
    const counterFoldArt = inputs.counterFolds as FoldedStructure | undefined;
    if (counterFoldArt && counterFoldArt.kind === 'FoldedStructure') {
      connected.push('counterFolds');
      assayRoot.counterFolds = projectFoldsForGuest(counterFoldArt, { includePdbText: true, maxTotalPdbBytes: 1_500_000 });
    }
    const metricsArt = inputs.metrics as DesignabilityMetrics | undefined;
    if (metricsArt && metricsArt.kind === 'DesignabilityMetrics') {
      connected.push('metrics');
      assayRoot.metrics = projectMetricsForGuest(metricsArt);
    }
    const tableArt = inputs.table as PropertyTableArtifact | undefined;
    if (tableArt && tableArt.kind === 'PropertyTable') {
      connected.push('table');
      assayRoot.table = projectPropertyTableForGuest(tableArt);
    }
    const mutArt = inputs.mutations as MutationMatrixArtifact | undefined;
    if (mutArt && mutArt.kind === 'MutationMatrix') {
      connected.push('mutations');
      assayRoot.mutations = projectMutationMatrixForGuest(mutArt);
    }
    const trackArt = inputs.track as ResidueTrackArtifact | undefined;
    if (trackArt && trackArt.kind === 'ResidueTrack') {
      connected.push('track');
      assayRoot.track = projectResidueTrackForGuest(trackArt);
    }

    if (connected.length === 0) {
      throw new Error(
        'Mode "assay" requires at least one connected input port (folds, counterFolds, structure, sequences, metrics, table, mutations, or track).',
      );
    }
    root = assayRoot;
  } else {
    throw new Error(`Unsupported code-transform mode "${String(mode)}".`);
  }

  const inputJson = JSON.stringify(root);
  const byteLength = utf8Encoder.encode(inputJson).byteLength;
  if (byteLength > maxInputJsonBytes) {
    throw new Error(
      `Projected sandbox input (${byteLength} bytes) exceeds maximum allowed size (${maxInputJsonBytes} bytes).`,
    );
  }
  const inputSha256 = computeUploadDigest(inputJson);
  return { inputJson, inputSha256, byteLength, ...(structureMeta ? { structureMeta } : {}) };
}
