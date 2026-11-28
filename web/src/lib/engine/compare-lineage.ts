// Pure-TS lineage resolver for Compare: keeps every compared branch on the same design by
// following artifact ids (`parentStructureId` / `sourceStructureId`), never `designKey`
// (which collides across unrelated generators and is reused as a fold/sequence key downstream).

import type { CanonicalArtifact, StructureArtifact, WorkflowGraph } from './types';

export interface LineageMember {
  index: number;
  key: string;
  selfId: string | null;
  parentId: string | null;
  /** Higher is better; null sorts last. */
  score: number | null;
  designIndex?: number;
}

export interface LineageBranchInput {
  nodeId: string;
  members: LineageMember[];
  defaultIndex: number;
  explicitIndex: number | null;
  /** Pinned references and single-member branches are passed with frozen = true. */
  frozen?: boolean;
}

export interface LineageResolution {
  index: number;
  via: 'explicit' | 'default' | 'lineage';
  anchorNodeId: string | null;
  rootNodeId: string | null;
  /** 0-based ordinal of the root member in its owning branch (designIndex ?? index). */
  rootOrdinal: number | null;
  familyNodeIds: string[];
  mismatch: boolean;
  /** True when a lineage tier placed this branch (even if that confirmed its default member). */
  matched: boolean;
}

/** Two selected members of one family that descend from different root designs. */
export interface LineageMismatch {
  nodeIdA: string;
  nodeIdB: string;
  rootNodeId: string;
  rootOrdinalA: number;
  rootOrdinalB: number;
}

/**
 * `structureId -> parentStructureId` over every StructureArtifact in `outputsByNode`
 * (collection items first, then top-level), including nodes that are not being compared.
 * `structure-compare` nodes are skipped: they re-emit the primary structure under its own id
 * with a rewritten parent. First write wins.
 */
export function buildStructureParentIndex(
  graph: WorkflowGraph,
  outputsByNode: Record<string, Record<string, CanonicalArtifact>>,
): Map<string, string> {
  const index = new Map<string, string>();
  const skipped = new Set(
    graph.nodes.filter((n) => n.adapterId === 'structure-compare').map((n) => n.id),
  );
  const add = (s: StructureArtifact) => {
    if (!s.id || !s.parentStructureId || s.parentStructureId === s.id) return;
    if (!index.has(s.id)) index.set(s.id, s.parentStructureId);
  };
  const structs: StructureArtifact[] = [];
  for (const [nodeId, outs] of Object.entries(outputsByNode)) {
    if (skipped.has(nodeId) || !outs) continue;
    for (const art of Object.values(outs)) {
      if (art.kind === 'StructureArtifact') structs.push(art);
    }
  }
  for (const s of structs) {
    for (const item of s.collection?.items ?? []) add(item);
  }
  for (const s of structs) add(s);
  return index;
}

/** `[startId, parent(startId), ...]`, cycle-safe and capped at `maxDepth` hops. */
export function ancestorChain(
  startId: string | null,
  parentIndex: ReadonlyMap<string, string>,
  maxDepth = 32,
): string[] {
  const chain: string[] = [];
  const visited = new Set<string>();
  let cur: string | null | undefined = startId;
  while (cur && !visited.has(cur) && chain.length < maxDepth) {
    visited.add(cur);
    chain.push(cur);
    cur = parentIndex.get(cur);
  }
  return chain;
}

interface MemberInfo {
  member: LineageMember;
  /** `[selfId?, ...ancestors]`. */
  line: string[];
  ancestors: Set<string>;
  depth: number;
  rootId: string | null;
  rootNodeId: string | null;
  rootOrdinal: number | null;
}

interface BranchInfo {
  input: LineageBranchInput;
  order: number;
  infos: MemberInfo[];
  familyId: string | null;
}

function analyzeBranches(
  branches: readonly LineageBranchInput[],
  parentIndex: ReadonlyMap<string, string>,
): BranchInfo[] {
  // Root owners: members of compared, re-resolvable multi-member branches.
  const owners = new Map<string, { nodeId: string; ordinal: number }>();
  for (const b of branches) {
    if (b.frozen || b.members.length < 2) continue;
    for (const m of b.members) {
      if (m.selfId && !owners.has(m.selfId)) {
        owners.set(m.selfId, { nodeId: b.nodeId, ordinal: m.designIndex ?? m.index });
      }
    }
  }
  return branches.map((input, order) => {
    const infos = input.members.map((member): MemberInfo => {
      const ancestors = ancestorChain(member.parentId, parentIndex);
      const line =
        member.selfId && !ancestors.includes(member.selfId)
          ? [member.selfId, ...ancestors]
          : ancestors;
      let rootId: string | null = null;
      for (let i = line.length - 1; i >= 0; i--) {
        if (owners.has(line[i])) {
          rootId = line[i];
          break;
        }
      }
      const owner = rootId ? owners.get(rootId)! : null;
      // Hops below the root design, so ancestry above the root (e.g. a shared motif) never counts.
      const depth = rootId
        ? line.indexOf(rootId) + (member.selfId && line[0] === member.selfId ? 0 : 1)
        : ancestors.length;
      return {
        member,
        line,
        ancestors: new Set(ancestors),
        depth,
        rootId,
        rootNodeId: owner?.nodeId ?? null,
        rootOrdinal: owner?.ordinal ?? null,
      };
    });
    const at = (idx: number | null) =>
      idx === null ? undefined : infos.find((mi) => mi.member.index === idx);
    const familyId =
      at(input.explicitIndex)?.rootNodeId ??
      at(input.defaultIndex)?.rootNodeId ??
      infos.find((mi) => mi.rootNodeId !== null)?.rootNodeId ??
      null;
    return { input, order, infos, familyId };
  });
}

/** Directional relation only: one is an ancestor of the other (siblings sharing a parent are not linked). */
function inDirectLine(a: MemberInfo, b: MemberInfo): boolean {
  const aId = a.member.selfId;
  const bId = b.member.selfId;
  if (aId && bId && aId === bId) return true;
  if (bId && a.ancestors.has(bId)) return true;
  if (aId && b.ancestors.has(aId)) return true;
  return false;
}

function pickWithin(tier: readonly MemberInfo[], defaultIndex: number): number {
  if (tier.some((mi) => mi.member.index === defaultIndex)) return defaultIndex;
  let best = tier[0];
  for (const mi of tier) {
    const s = mi.member.score ?? -Infinity;
    const bs = best.member.score ?? -Infinity;
    if (s > bs || (s === bs && mi.member.index < best.member.index)) best = mi;
  }
  return best.member.index;
}

/**
 * Resolve which member each compared branch shows so that every branch of a lineage family
 * (a generator collection plus everything descended from it) lands on the same root design.
 * Explicit picks are never overridden; frozen branches are never re-resolved.
 */
export function resolveLineageSelections(
  branches: readonly LineageBranchInput[],
  parentIndex: ReadonlyMap<string, string>,
  opts: { strictDirectLineOnly?: boolean } = {},
): Map<string, LineageResolution> {
  const analyzed = analyzeBranches(branches, parentIndex);
  const out = new Map<string, LineageResolution>();
  const chosen = new Map<string, MemberInfo | undefined>();
  const memberAt = (b: BranchInfo, idx: number) => b.infos.find((mi) => mi.member.index === idx);

  for (const b of analyzed) {
    const index = b.input.explicitIndex ?? b.input.defaultIndex;
    chosen.set(b.input.nodeId, memberAt(b, index));
    out.set(b.input.nodeId, {
      index,
      via: b.input.explicitIndex !== null ? 'explicit' : 'default',
      anchorNodeId: null,
      rootNodeId: null,
      rootOrdinal: null,
      familyNodeIds: [],
      mismatch: false,
      matched: false,
    });
  }

  const familyIds = [...new Set(analyzed.map((b) => b.familyId).filter((f): f is string => !!f))];
  for (const familyId of familyIds) {
    const family = analyzed.filter((b) => b.familyId === familyId);
    const familyNodeIds = family.map((b) => b.input.nodeId);
    const rooted = (b: BranchInfo) => chosen.get(b.input.nodeId)?.rootNodeId === familyId;
    const isFixed = (b: BranchInfo) => b.input.explicitIndex !== null || Boolean(b.input.frozen);

    // Focus: first explicit pick, else a frozen member that cannot move, else the
    // most-downstream free branch (so the best fold dictates the generator's design).
    const explicit = family.filter((b) => b.input.explicitIndex !== null && rooted(b));
    const frozen = family.filter((b) => b.input.frozen && rooted(b));
    const free = family
      .filter((b) => !isFixed(b) && rooted(b))
      .sort(
        (x, y) =>
          (chosen.get(y.input.nodeId)?.depth ?? 0) - (chosen.get(x.input.nodeId)?.depth ?? 0) ||
          x.order - y.order,
      );
    const anchor = explicit[0] ?? frozen[0] ?? free[0] ?? null;
    const anchorMember = anchor ? chosen.get(anchor.input.nodeId) : undefined;

    for (const b of family) {
      const res = out.get(b.input.nodeId)!;
      res.familyNodeIds = familyNodeIds;
      res.rootNodeId = familyId;
      res.anchorNodeId = anchor?.input.nodeId ?? null;
    }
    if (!anchor || !anchorMember || family.length < 2) {
      for (const b of family) {
        out.get(b.input.nodeId)!.rootOrdinal = chosen.get(b.input.nodeId)?.rootOrdinal ?? null;
      }
      continue;
    }

    // Members already settled on the focus design; later branches prefer staying in line with all of them.
    const settled: MemberInfo[] = [anchorMember];
    for (const b of family) {
      if (b === anchor || !isFixed(b)) continue;
      const mi = chosen.get(b.input.nodeId);
      if (mi && mi.rootId === anchorMember.rootId) settled.push(mi);
    }

    const toResolve = family
      .filter((b) => b !== anchor && !isFixed(b) && b.input.members.length > 1)
      .sort(
        (x, y) =>
          Math.max(...y.infos.map((mi) => mi.depth)) - Math.max(...x.infos.map((mi) => mi.depth)) ||
          x.order - y.order,
      );
    for (const b of toResolve) {
      const res = out.get(b.input.nodeId)!;
      const sameRoot = b.infos.filter(
        (mi) => mi.rootNodeId === familyId && mi.rootId === anchorMember.rootId,
      );
      const t1 = sameRoot.filter((mi) => inDirectLine(mi, anchorMember));
      const t1All = t1.filter((mi) => settled.every((s) => inDirectLine(mi, s)));
      const t2 = opts.strictDirectLineOnly
        ? []
        : sameRoot.filter((mi) => mi.member.key === anchorMember.member.key);
      const t3 = opts.strictDirectLineOnly ? [] : sameRoot;
      const tier = [t1All, t1, t2, t3].find((t) => t.length > 0);
      if (!tier) continue;
      const index = pickWithin(tier, b.input.defaultIndex);
      res.matched = true;
      if (index !== res.index) {
        res.index = index;
        res.via = 'lineage';
      }
      const mi = memberAt(b, index);
      chosen.set(b.input.nodeId, mi);
      if (mi) settled.push(mi);
    }

    let fixedConflict = false;
    for (const b of family) {
      const res = out.get(b.input.nodeId)!;
      const mi = chosen.get(b.input.nodeId);
      res.rootOrdinal = mi?.rootOrdinal ?? null;
      if (b === anchor || !mi || mi.rootNodeId !== familyId) continue;
      if (mi.rootId !== anchorMember.rootId) {
        res.mismatch = true;
        if (isFixed(b)) fixedConflict = true;
      }
    }
    if (fixedConflict) out.get(anchor.input.nodeId)!.mismatch = true;
  }
  return out;
}

/**
 * Safety net, independent of how the indices were chosen: pairs of selected members that
 * belong to the same family but descend from different root designs.
 */
export function findLineageMismatches(
  branches: readonly LineageBranchInput[],
  selectedIndexByNode: Readonly<Record<string, number>>,
  parentIndex: ReadonlyMap<string, string>,
): LineageMismatch[] {
  const analyzed = analyzeBranches(branches, parentIndex);
  const selected: Array<{ nodeId: string; mi: MemberInfo }> = [];
  for (const b of analyzed) {
    const idx = selectedIndexByNode[b.input.nodeId];
    const mi = idx === undefined ? undefined : b.infos.find((m) => m.member.index === idx);
    if (mi && mi.rootId && mi.rootNodeId) selected.push({ nodeId: b.input.nodeId, mi });
  }
  const out: LineageMismatch[] = [];
  for (let i = 0; i < selected.length; i++) {
    for (let j = i + 1; j < selected.length; j++) {
      const a = selected[i];
      const b = selected[j];
      if (a.mi.rootNodeId !== b.mi.rootNodeId || a.mi.rootId === b.mi.rootId) continue;
      out.push({
        nodeIdA: a.nodeId,
        nodeIdB: b.nodeId,
        rootNodeId: a.mi.rootNodeId!,
        rootOrdinalA: a.mi.rootOrdinal ?? 0,
        rootOrdinalB: b.mi.rootOrdinal ?? 0,
      });
    }
  }
  return out;
}

/** Per-branch root design of every member (aligned with `members`), `null` when unrooted. */
export function lineageMemberRoots(
  branches: readonly LineageBranchInput[],
  parentIndex: ReadonlyMap<string, string>,
): Map<string, Array<{ rootNodeId: string; rootOrdinal: number } | null>> {
  const out = new Map<string, Array<{ rootNodeId: string; rootOrdinal: number } | null>>();
  for (const b of analyzeBranches(branches, parentIndex)) {
    out.set(
      b.input.nodeId,
      b.infos.map((mi) =>
        mi.rootNodeId !== null
          ? { rootNodeId: mi.rootNodeId, rootOrdinal: mi.rootOrdinal ?? 0 }
          : null,
      ),
    );
  }
  return out;
}
