import { coordsToBackbonePdb, generateSampleHelixBundlePdb, parsePdbBackbone } from '$lib/protein-ops/pdb';
import { computeGeometryStats } from '$lib/protein-ops/kabsch';
import type {
  CanonicalArtifact,
  FoldedStructure,
  StructureArtifact,
  WorkflowGraph,
} from '$lib/engine/types';

/**
 * Generator emitting two geometrically different backbones (Design 1 = helix bundle,
 * Design 2 = a non-rigidly stretched copy) plus a fold node with two refolds per design.
 * Each refold reproduces its parent backbone exactly, and the best-scoring fold (index 2)
 * is a refold of Design 2 while the generator's default member is Design 1.
 */
export function makeTwoDesignLineageFixture(): {
  graph: WorkflowGraph;
  outputs: Record<string, Record<string, CanonicalArtifact>>;
} {
  const pdb1 = generateSampleHelixBundlePdb();
  const p1 = parsePdbBackbone(pdb1);
  const n = p1.nResidues;
  const stretched = new Float32Array(p1.backbone4Coords);
  for (let i = 0; i < stretched.length; i += 3) {
    stretched[i] = stretched[i] * 2.5 + 0.2 * stretched[i + 2];
  }
  const pdb2 = coordsToBackbonePdb(stretched, n, { atomsPerRes: 4, sequence: p1.sequence });
  const p2 = parsePdbBackbone(pdb2);
  const parsed = [p1, p2];
  const pdbs = [pdb1, pdb2];

  const items: StructureArtifact[] = parsed.map((p, i) => ({
    kind: 'StructureArtifact',
    id: `gen-d${i + 1}`,
    label: `Design ${i + 1}`,
    sourceModelId: 'genie3',
    designKey: `design-${i + 1}`,
    designIndex: i,
    length: n,
    sequence: p.sequence,
    caCoords: p.caCoords,
    backbone4Coords: p.backbone4Coords,
    geometry: computeGeometryStats(p.caCoords),
    pdbText: pdbs[i],
  }));
  const structure: StructureArtifact = {
    ...items[0],
    id: 'gen-batch',
    collection: {
      kind: 'Collection',
      id: 'gen-collection',
      collectionKind: 'independent-candidates',
      requestedCount: 2,
      items,
    },
  };

  const foldPlddt = [70, 75, 92, 80];
  const folds: FoldedStructure = {
    kind: 'FoldedStructure',
    id: 'fold-out',
    parentStructureId: 'gen-batch',
    collectionKind: 'independent-candidates',
    folds: foldPlddt.map((plddt, i) => {
      const d = i < 2 ? 0 : 1;
      return {
        sequenceId: `seq-${i + 1}`,
        key: `seq-${i + 1}`,
        designKey: `design-${d + 1}`,
        designIndex: d,
        sourceStructureId: items[d].id,
        sequence: parsed[d].sequence,
        foldModelId: 'localfold-af2-monomer-int5',
        pdbText: pdbs[d],
        caCoords: parsed[d].caCoords,
        plddt: new Float32Array(n).fill(plddt),
        meanPlddt: plddt,
        ptm: 0.8,
        elapsedMs: 100,
      };
    }),
  };

  const graph: WorkflowGraph = {
    id: 'lineage-fixture',
    name: 'Lineage fixture',
    nodes: [
      { id: 'gen', adapterId: 'genie3', label: 'Genie 3', params: {} },
      { id: 'fold', adapterId: 'localfold-af2', label: 'AF2', params: {} },
    ],
    edges: [],
  };
  return { graph, outputs: { gen: { structure }, fold: { folds } } };
}
