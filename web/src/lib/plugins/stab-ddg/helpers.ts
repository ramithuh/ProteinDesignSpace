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
