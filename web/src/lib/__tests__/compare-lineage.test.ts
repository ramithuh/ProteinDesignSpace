import { describe, expect, it } from 'vitest';
import {
  ancestorChain,
  buildStructureParentIndex,
  findLineageMismatches,
  resolveLineageSelections,
  type LineageBranchInput,
  type LineageMember,
} from '$lib/engine/compare-lineage';
import type { CanonicalArtifact, StructureArtifact, WorkflowGraph } from '$lib/engine/types';

const NO_PARENTS = new Map<string, string>();

/** Structure-like members: each owns its artifact id. */
function structs(ids: string[], parents: Array<string | null> = [], keys?: string[]): LineageMember[] {
  return ids.map((id, index) => ({
    index,
    key: keys?.[index] ?? `design-${index + 1}`,
    selfId: id,
    parentId: parents[index] ?? null,
    score: null,
  }));
}

/** Fold-like members: no artifact id of their own, only a parent and a score. */
function folds(parents: string[], scores: Array<number | null>, keys?: string[]): LineageMember[] {
  return parents.map((parentId, index) => ({
    index,
    key: keys?.[index] ?? `seq-${index + 1}`,
    selfId: null,
    parentId,
    score: scores[index],
  }));
}

function branch(
  nodeId: string,
  members: LineageMember[],
  defaultIndex = 0,
  explicitIndex: number | null = null,
  frozen = false,
): LineageBranchInput {
  return { nodeId, members, defaultIndex, explicitIndex, frozen };
}

/** Gen(2) + folds(4): folds 0/1 refold Design 1, folds 2/3 refold Design 2; fold 2 scores best. */
function genAndFolds(genExplicit: number | null = null, foldExplicit: number | null = null) {
  return [
    branch('gen', structs(['g0', 'g1']), 0, genExplicit),
    branch('fold', folds(['g0', 'g0', 'g1', 'g1'], [0.5, 0.6, 0.9, 0.7]), 2, foldExplicit),
  ];
}

describe('resolveLineageSelections', () => {
  it('moves the generator onto the parent design of the best fold when nothing is picked', () => {
    const res = resolveLineageSelections(genAndFolds(), NO_PARENTS);
    expect(res.get('gen')).toMatchObject({
      index: 1,
      via: 'lineage',
      anchorNodeId: 'fold',
      rootNodeId: 'gen',
      rootOrdinal: 1,
      familyNodeIds: ['gen', 'fold'],
      mismatch: false,
    });
    expect(res.get('fold')).toMatchObject({ index: 2, via: 'default', rootOrdinal: 1, mismatch: false });
  });

  it('follows an explicit generator pick to the best-scoring fold of that design', () => {
    const res = resolveLineageSelections(genAndFolds(0), NO_PARENTS);
    expect(res.get('gen')).toMatchObject({ index: 0, via: 'explicit', anchorNodeId: 'gen' });
    expect(res.get('fold')).toMatchObject({ index: 1, via: 'lineage', rootOrdinal: 0, mismatch: false });
  });

  it('keeps two conflicting explicit picks and flags both as mismatched', () => {
    const res = resolveLineageSelections(genAndFolds(0, 2), NO_PARENTS);
    expect(res.get('gen')).toMatchObject({ index: 0, via: 'explicit', mismatch: true });
    expect(res.get('fold')).toMatchObject({ index: 2, via: 'explicit', mismatch: true });
  });

  it('links through an intermediate structure that is not being compared', () => {
    const parentIndex = new Map([
      ['r0', 'g0'],
      ['r1', 'g1'],
    ]);
    const res = resolveLineageSelections(
      [
        branch('gen', structs(['g0', 'g1'])),
        branch('fold', folds(['r0', 'r1'], [0.4, 0.9]), 1),
      ],
      parentIndex,
    );
    expect(res.get('gen')).toMatchObject({ index: 1, via: 'lineage', anchorNodeId: 'fold' });
  });

  it('puts a compared intermediate on the exact parent of the anchor, not just the same design', () => {
    const parentIndex = new Map([
      ['r0', 'g0'],
      ['r1', 'g1'],
      ['r2', 'g1'],
      ['r3', 'g0'],
    ]);
    const res = resolveLineageSelections(
      [
        branch('gen', structs(['g0', 'g1'])),
        branch('refine', structs(['r0', 'r1', 'r2', 'r3'], ['g0', 'g1', 'g1', 'g0'])),
        branch('fold', folds(['r0', 'r1', 'r2', 'r3'], [0.3, 0.5, 0.9, 0.4]), 2),
      ],
      parentIndex,
    );
    expect(res.get('fold')).toMatchObject({ index: 2, via: 'default' });
    // r1 and r2 both descend from Design 2; only r2 is the anchor fold's parent.
    expect(res.get('refine')).toMatchObject({ index: 2, via: 'lineage', rootNodeId: 'gen', rootOrdinal: 1 });
    expect(res.get('gen')).toMatchObject({ index: 1, via: 'lineage' });
    expect([...res.values()].every((r) => !r.mismatch)).toBe(true);
  });

  it('aligns a second fold branch with the first: same key when present, else best of the design', () => {
    const fold2Scores = [0.95, 0.2, 0.3, 0.6];
    const sameKeys = resolveLineageSelections(
      [
        branch('gen', structs(['g0', 'g1'])),
        branch('fold1', folds(['g0', 'g0', 'g1', 'g1'], [0.5, 0.6, 0.9, 0.7]), 2),
        branch('fold2', folds(['g0', 'g0', 'g1', 'g1'], fold2Scores), 0),
      ],
      NO_PARENTS,
    );
    expect(sameKeys.get('gen')).toMatchObject({ index: 1, anchorNodeId: 'fold1' });
    expect(sameKeys.get('fold1')).toMatchObject({ index: 2, via: 'default' });
    // seq-3 matches fold1's key even though seq-4 scores higher.
    expect(sameKeys.get('fold2')).toMatchObject({ index: 2, via: 'lineage', mismatch: false });

    const otherKeys = resolveLineageSelections(
      [
        branch('gen', structs(['g0', 'g1'])),
        branch('fold1', folds(['g0', 'g0', 'g1', 'g1'], [0.5, 0.6, 0.9, 0.7]), 2),
        branch('fold2', folds(['g0', 'g0', 'g1', 'g1'], fold2Scores, ['x1', 'x2', 'x3', 'x4']), 0),
      ],
      NO_PARENTS,
    );
    expect(otherKeys.get('fold2')).toMatchObject({ index: 3, via: 'lineage', mismatch: false });
  });

  it('does not link sibling generators that merely share a motif parent', () => {
    const res = resolveLineageSelections(
      [
        branch('motif', structs(['motif']), 0, null, true),
        branch('genA', structs(['a0', 'a1'], ['motif', 'motif'])),
        branch('genB', structs(['b0', 'b1'], ['motif', 'motif']), 0, 1),
      ],
      NO_PARENTS,
    );
    expect(res.get('genA')).toMatchObject({ index: 0, via: 'default', familyNodeIds: ['genA'], mismatch: false });
    expect(res.get('genB')).toMatchObject({ index: 1, via: 'explicit', familyNodeIds: ['genB'], mismatch: false });
    expect(res.get('motif')).toMatchObject({ index: 0, via: 'default', familyNodeIds: [] });
  });

  it('never cross-links unrelated generators whose members share design-1/design-2 keys', () => {
    const res = resolveLineageSelections(
      [
        branch('genA', structs(['a0', 'a1'])),
        branch('foldA', folds(['a0', 'a1'], [0.2, 0.9]), 1),
        branch('genB', structs(['b0', 'b1'])),
        branch('foldB', folds(['b0', 'b1'], [0.9, 0.2]), 0),
      ],
      NO_PARENTS,
    );
    expect(res.get('genA')).toMatchObject({ index: 1, via: 'lineage', familyNodeIds: ['genA', 'foldA'] });
    expect(res.get('genB')).toMatchObject({ index: 0, via: 'default', familyNodeIds: ['genB', 'foldB'] });
    expect(res.get('foldA')!.index).toBe(1);
    expect(res.get('foldB')!.index).toBe(0);
  });

  it('never anchors on or re-resolves an unrooted single-member branch (PDB Input)', () => {
    const res = resolveLineageSelections(
      [
        branch('pdb', structs(['pdb']), 0, null, true),
        branch('gen', structs(['g0', 'g1'], ['pdb', 'pdb'])),
        branch('fold', folds(['g0', 'g0', 'g1', 'g1'], [0.5, 0.6, 0.9, 0.7]), 2),
      ],
      NO_PARENTS,
    );
    expect(res.get('pdb')).toMatchObject({
      index: 0,
      via: 'default',
      anchorNodeId: null,
      familyNodeIds: [],
      mismatch: false,
    });
    expect(res.get('gen')).toMatchObject({ index: 1, via: 'lineage', anchorNodeId: 'fold' });
    expect(res.get('gen')!.familyNodeIds).toEqual(['gen', 'fold']);
  });

  it('lets a frozen single fold that descends from the generator dictate the design', () => {
    const res = resolveLineageSelections(
      [
        branch('gen', structs(['g0', 'g1'])),
        branch('fold', folds(['g1'], [0.9]), 0, null, true),
      ],
      NO_PARENTS,
    );
    expect(res.get('gen')).toMatchObject({ index: 1, via: 'lineage', anchorNodeId: 'fold' });
    expect(res.get('fold')).toMatchObject({ index: 0, via: 'default', mismatch: false });
  });

  it('leaves folds whose parent is the batch id unrooted: defaults kept, no mismatch', () => {
    const res = resolveLineageSelections(
      [
        branch('gen', structs(['g0', 'g1'])),
        branch('fold', folds(['batch', 'batch', 'batch'], [0.2, 0.9, 0.5]), 1),
      ],
      NO_PARENTS,
    );
    expect(res.get('gen')).toMatchObject({ index: 0, via: 'default', mismatch: false });
    expect(res.get('fold')).toMatchObject({
      index: 1,
      via: 'default',
      rootNodeId: null,
      familyNodeIds: [],
      mismatch: false,
    });
  });

  it('keeps the default and flags a mismatch when no member belongs to the focus design (Top-K)', () => {
    const branches = [
      branch('gen', structs(['g0', 'g1']), 0, 1),
      branch('fold', folds(['g0', 'g0'], [0.9, 0.4]), 0),
    ];
    const res = resolveLineageSelections(branches, NO_PARENTS);
    expect(res.get('gen')).toMatchObject({ index: 1, via: 'explicit' });
    expect(res.get('fold')).toMatchObject({ index: 0, via: 'default', mismatch: true });
    expect(findLineageMismatches(branches, { gen: 1, fold: 0 }, NO_PARENTS)).toEqual([
      { nodeIdA: 'gen', nodeIdB: 'fold', rootNodeId: 'gen', rootOrdinalA: 1, rootOrdinalB: 0 },
    ]);
    expect(findLineageMismatches(branches, { gen: 0, fold: 0 }, NO_PARENTS)).toEqual([]);
  });

  it('only uses direct-line matches when strictDirectLineOnly is set', () => {
    const input = [
      branch('gen', structs(['g0', 'g1'])),
      branch('fold1', folds(['g0', 'g0', 'g1', 'g1'], [0.5, 0.6, 0.9, 0.7]), 2),
      branch('fold2', folds(['g0', 'g0', 'g1', 'g1'], [0.95, 0.2, 0.3, 0.6]), 0),
    ];
    const res = resolveLineageSelections(input, NO_PARENTS, { strictDirectLineOnly: true });
    expect(res.get('gen')).toMatchObject({ index: 1, via: 'lineage' });
    // Sibling folds are not in a direct line, so fold2 is left on its default and flagged.
    expect(res.get('fold2')).toMatchObject({ index: 0, via: 'default', mismatch: true });
  });

  it('terminates on parent cycles and self-parents', () => {
    const cyclic = new Map([
      ['a', 'b'],
      ['b', 'a'],
      ['x', 'x'],
    ]);
    expect(ancestorChain('a', cyclic)).toEqual(['a', 'b']);
    expect(ancestorChain('x', cyclic)).toEqual(['x']);
    expect(ancestorChain(null, cyclic)).toEqual([]);
    const long = new Map(Array.from({ length: 100 }, (_, i) => [`n${i}`, `n${i + 1}`] as [string, string]));
    expect(ancestorChain('n0', long)).toHaveLength(32);

    const res = resolveLineageSelections(
      [
        branch('gen', structs(['a', 'b'], ['b', 'a'])),
        branch('fold', folds(['a', 'x', 'b'], [0.1, 0.5, 0.9]), 2),
      ],
      cyclic,
    );
    expect(res.get('gen')!.index).toBeGreaterThanOrEqual(0);
    expect(res.get('fold')!.index).toBe(2);
  });
});

describe('buildStructureParentIndex', () => {
  const struct = (id: string, parentStructureId?: string, items?: StructureArtifact[]): StructureArtifact =>
    ({
      kind: 'StructureArtifact',
      id,
      parentStructureId,
      ...(items
        ? {
            collection: {
              kind: 'Collection',
              id: `${id}-col`,
              collectionKind: 'independent-candidates',
              requestedCount: items.length,
              items,
            },
          }
        : {}),
    }) as unknown as StructureArtifact;

  it('indexes collection items and top-level structures but ignores structure-compare outputs', () => {
    const graph: WorkflowGraph = {
      id: 'g',
      name: 'g',
      nodes: [
        { id: 'gen', adapterId: 'genie3', label: 'Gen', params: {} },
        { id: 'refine', adapterId: 'pdb-input', label: 'Refine', params: {} },
        { id: 'cmp', adapterId: 'structure-compare', label: 'Compare', params: {} },
      ],
      edges: [],
    };
    const outputs: Record<string, Record<string, CanonicalArtifact>> = {
      // The compare node re-emits a design under its own id with a rewritten parent.
      cmp: { structure: struct('d1', 'cmp-rewritten') },
      gen: { structure: struct('batch', 'motif', [struct('d1', 'motif'), struct('d2', 'motif')]) },
      refine: { structure: struct('r1', 'd2'), other: struct('self', 'self') },
    };
    const index = buildStructureParentIndex(graph, outputs);
    expect(Object.fromEntries(index)).toEqual({ d1: 'motif', d2: 'motif', batch: 'motif', r1: 'd2' });
    expect(ancestorChain('r1', index)).toEqual(['r1', 'd2', 'motif']);
  });
});
