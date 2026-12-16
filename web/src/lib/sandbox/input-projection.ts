// Allow-listed host -> guest JSON projection builder for `code-transform`.
// Drops upstream graphs, host tokens, and typed-array buffers; converts coordinates
// to plain JSON number arrays and enforces `maxInputJsonBytes`.

import { computeUploadDigest } from '$lib/engine/param-validation';
import { parseStructureText } from '$lib/protein-ops/pdb';
import type {
  CanonicalArtifact,
  DesignabilityMetrics,
  FoldedStructure,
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
      const parsed = parseStructureText(struct.pdbText);
      if (parsed && parsed.nResidues === numResidues) {
        parsedChainIds = parsed.chainIds;
        parsedResNums = parsed.resNums;
        parsedICodes = parsed.insCodes ?? null;
        parsedSeq = parsed.sequence;
        // Extract primary-altLoc polymer ATOM CA B-factors (excluding HETATM calcium ions / altLoc B+)
        const bList = new Float32Array(numResidues);
        const seenRes = new Set<string>();
        let bIdx = 0;
        const lines = struct.pdbText.split(/\r?\n/);
        for (const line of lines) {
          if (bIdx >= numResidues) break;
          if (!line.startsWith('ATOM  ')) continue;
          if (line.slice(12, 16).trim() !== 'CA') continue;
          const altLoc = line[16] ?? ' ';
          if (altLoc !== ' ' && altLoc !== 'A') continue;
          const resKey = `${line[21] ?? ' '}:${line.slice(22, 27)}`;
          if (seenRes.has(resKey)) continue;
          seenRes.add(resKey);
          const b = Number(line.slice(60, 66).trim());
          bList[bIdx++] = Number.isFinite(b) ? b : 0;
        }
        if (bIdx === numResidues) parsedBfactors = bList;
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
      sequences: seqArt.candidates.map((c, index) => ({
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
      })),
    };
  } else if (mode === 'filter-folds') {
    const foldArt = inputs.folds as FoldedStructure | undefined;
    if (!foldArt || foldArt.kind !== 'FoldedStructure') {
      throw new Error('Mode "filter-folds" requires a connected "folds" (FoldedStructure) input.');
    }
    root = {
      mode,
      folds: foldArt.folds.map((f, index) => ({
        index,
        sequenceId: f.sequenceId,
        sequence: f.sequence,
        meanPlddt: finiteOrNull(f.meanPlddt),
        ptm: finiteOrNull(f.ptm),
        iptm: finiteOrNull(f.iptm),
        ipsae: finiteOrNull(f.ipsae),
        multimerScore: finiteOrNull(f.multimerScore),
        foldModelId: f.foldModelId,
        sourceStructureId: f.sourceStructureId ?? foldArt.parentStructureId ?? null,
        ca: f.caCoords ? Array.from(f.caCoords, Number) : [],
        plddt: f.plddt ? Array.from(f.plddt, Number) : [],
        chainLengths: Array.isArray(f.chainLengths) ? f.chainLengths.map(Number) : null,
        chainIds: Array.isArray(f.chainIds) ? f.chainIds.map(String) : null,
      })),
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
      rows: metricsArt.rows.map((r, index) => ({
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
      })),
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
