// Pure, worker- and test-safe helpers for the stab-ddg Layer 3 plugin.

export interface ParsedPointMutation {
  wt: string;
  chain: string;
  position: number;
  mut: string;
  label: string;
}

export interface ParsedMutantSpec {
  label: string;
  mutations: ParsedPointMutation[];
}

const CANONICAL_AA_SET = new Set([...'ACDEFGHIKLMNPQRSTVWY']);

/**
 * Parse StaB-ddG mutation list strings (`KB11M;NB10A;KB11M,NB10A` or newline-separated).
 * Ignores blank lines and `#` comments.
 */
export function parseStabDdgMutationsInput(raw: string): ParsedMutantSpec[] {
  const cleanedLines = String(raw ?? '')
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !line.startsWith('#'));

  const rawItems = cleanedLines
    .flatMap((line) => line.split(';'))
    .map((item) => item.trim())
    .filter(Boolean);

  return rawItems.map((item) => {
    const pointStrs = item
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    if (pointStrs.length === 0) {
      throw new Error(`Empty mutant entry in "${item}".`);
    }
    const seen = new Set<string>();
    const points: ParsedPointMutation[] = pointStrs.map((tok) => {
      const m = /^([A-Za-z])(\S)(-?\d+)([A-Za-z])$/.exec(tok);
      if (!m) {
        throw new Error(
          `Invalid StaB-ddG mutation "${tok}": expected <wt><chain><1-based-pos><mut>, e.g. KA11M.`,
        );
      }
      const wt = m[1].toUpperCase();
      const chain = m[2];
      const position = Number(m[3]);
      const mut = m[4].toUpperCase();
      if (!CANONICAL_AA_SET.has(wt) || !CANONICAL_AA_SET.has(mut)) {
        throw new Error(`Invalid amino acid in mutation "${tok}" (must be canonical 20 AA).`);
      }
      if (!Number.isSafeInteger(position) || position < 1) {
        throw new Error(`Invalid 1-based residue index in mutation "${tok}".`);
      }
      const key = `${chain}|${position}`;
      if (seen.has(key)) {
        throw new Error(`Position ${chain}${position} mutated twice in "${item}".`);
      }
      seen.add(key);
      return { wt, chain, position, mut, label: `${wt}${chain}${position}${mut}` };
    });
    return {
      label: points.map((p) => p.label).join(','),
      mutations: points,
    };
  });
}

/**
 * Resolve binding chains spec (`"A_B"`). Auto-infers for 2+ chain complexes if blank.
 */
export function resolveBindingChainsSpec(
  structureChains: readonly string[],
  rawChains: string,
): string {
  const trimmed = String(rawChains ?? '').trim();
  if (trimmed) return trimmed;
  if (structureChains.length < 2) {
    throw new Error(
      `StaB-ddG binding mode requires at least 2 chains in the input structure (found ${structureChains.length}: [${structureChains.join(', ')}]). Switch variant to "stability" for monomers.`,
    );
  }
  if (structureChains.length === 2) {
    return `${structureChains[0]}_${structureChains[1]}`;
  }
  return `${structureChains[0]}_${structureChains.slice(1).join('')}`;
}

/**
 * Auto-diff candidate sequences against WT chain sequences to produce StaB-ddG mutation specs.
 */
export function diffSequencesToStabMutations(
  wtChainSeqs: Record<string, string>,
  chainOrder: readonly string[],
  candidateSequences: readonly string[],
): string[] {
  const concatWt = chainOrder.map((c) => wtChainSeqs[c] ?? '').join('');
  const mutations: string[] = [];

  for (const rawCand of candidateSequences) {
    const cleanParts = rawCand
      .split(/[:/]+/)
      .map((p) => p.replace(/\s+/g, '').toUpperCase())
      .filter(Boolean);
    const flat = cleanParts.join('');
    if (flat.length !== concatWt.length) continue;

    const diffs: string[] = [];
    let off = 0;
    for (const c of chainOrder) {
      const wtSeq = wtChainSeqs[c] ?? '';
      for (let i = 0; i < wtSeq.length; i++) {
        const wt = wtSeq[i];
        const mut = flat[off + i];
        if (wt !== mut && CANONICAL_AA_SET.has(wt) && CANONICAL_AA_SET.has(mut)) {
          diffs.push(`${wt}${c}${i + 1}${mut}`);
        }
      }
      off += wtSeq.length;
    }
    if (diffs.length > 0) {
      mutations.push(diffs.join(','));
    }
  }
  return mutations;
}

export interface StabDdgResidueMetaLike {
  chain?: string;
  position?: number;
  number?: number;
  ins?: string;
  /** Legacy fallback aliases (older parsers). */
  seq?: number;
  icode?: string;
  aa?: string;
}

export interface StabDdgMutantInputLike {
  label: string;
  mutations: ReadonlyArray<{ wt: string; chain: string; position: number; mut: string }>;
}

export interface StabDdgResidueAggregation {
  residueIds: string[];
  wtChars: string[];
  meanPerPosition: Float32Array;
  /** Keyed by `${chain}:${resNum}:${ins}` to match `StructureArtifact.sourceResidues`. */
  aggByKey: Map<string, number>;
  chainPosToIdx: Map<string, number>;
}

/**
 * Aggregate per-mutant ΔΔG values onto per-residue positions and PDB `(chain, number, ins)` keys.
 * Supports `vendor/stab-ddg/shared/structure.js` (`{ chain, position, number, ins, aa }`) as well
 * as legacy `{ seq, icode }` metadata fields.
 */
function formatStabResidueId(chain: string, resNum: number, ins: string): string {
  if (!chain) return `${resNum}${ins}`;
  return chain.length > 1 || !/^[A-Za-z]$/.test(chain)
    ? `${chain}:${resNum}${ins}`
    : `${chain}${resNum}${ins}`;
}

export function aggregateStabDdgPerResidue(
  refStruct: {
    length: number;
    sequence?: string;
    residues?: ReadonlyArray<StabDdgResidueMetaLike>;
  },
  mutants: ReadonlyArray<StabDdgMutantInputLike>,
  ddgValues: ArrayLike<number>,
): StabDdgResidueAggregation {
  const residuesMeta = refStruct.residues ?? [];
  const L = refStruct.length;
  const residueIds: string[] = new Array(L);
  const wtChars: string[] = new Array(L);
  const resolvedChains: string[] = new Array(L);
  const resolvedNums: number[] = new Array(L);
  const resolvedIns: string[] = new Array(L);

  const chainPosToIdx = new Map<string, number>();
  const chainCounters = new Map<string, number>();
  for (let i = 0; i < L; i++) {
    const r = residuesMeta[i];
    const chain = r?.chain ?? 'A';
    const prev = chainCounters.get(chain) ?? 0;
    const pos1 = prev + 1;
    chainCounters.set(chain, pos1);
    const num = r?.number ?? r?.seq ?? pos1;
    const ins = (r?.ins ?? r?.icode ?? '').trim();
    resolvedChains[i] = chain;
    resolvedNums[i] = num;
    resolvedIns[i] = ins;
    chainPosToIdx.set(`${chain}|${pos1}`, i);
    residueIds[i] = formatStabResidueId(chain, num, ins);
    wtChars[i] = (r?.aa ?? refStruct.sequence?.[i] ?? 'X').toUpperCase();
  }

  const posSum = new Float64Array(L);
  const posCount = new Int32Array(L);
  for (let n = 0; n < mutants.length; n++) {
    const score = Number(ddgValues[n]);
    if (!Number.isFinite(score)) continue;
    for (const pt of mutants[n].mutations) {
      const idx = chainPosToIdx.get(`${pt.chain}|${pt.position}`);
      if (idx !== undefined) {
        posSum[idx] += score;
        posCount[idx] += 1;
      }
    }
  }

  const meanPerPosition = new Float32Array(L).fill(Number.NaN);
  const aggByKey = new Map<string, number>();
  for (let i = 0; i < L; i++) {
    if (posCount[i] > 0) {
      const avg = posSum[i] / posCount[i];
      meanPerPosition[i] = avg;
      aggByKey.set(`${resolvedChains[i]}:${resolvedNums[i]}:${resolvedIns[i]}`, avg);
    }
  }

  return {
    residueIds,
    wtChars,
    meanPerPosition,
    aggByKey,
    chainPosToIdx,
  };
}

export function formatStabDdgSummary(params: Record<string, unknown>): string {
  const variant = String(params.variant ?? 'binding');
  const prec = String(params.precision ?? 'fp16').toUpperCase();
  const mc = Number(params.mcSamples ?? 20) || 20;
  const mutCount = String(params.mutations ?? '')
    .split(/[;\r\n]+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0 && !s.startsWith('#')).length;
  const modeLabel = variant === 'stability' ? 'Stability ΔΔG' : 'Binding ΔΔG';
  const mutLabel = mutCount > 0 ? `${mutCount} mut${mutCount === 1 ? '' : 's'}` : 'from seqs';
  const chainInfo =
    variant === 'binding'
      ? String(params.chains ?? '').trim()
      : String(params.chain ?? '').trim();
  const chainTag = chainInfo ? ` · ${chainInfo}` : '';
  return `${modeLabel}${chainTag} · ${mutLabel} · MC=${mc} · ${prec}`;
}
