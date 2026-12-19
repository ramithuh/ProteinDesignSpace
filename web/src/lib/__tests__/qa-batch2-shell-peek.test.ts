import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  computeIpaeFromPae,
  computePartialRunInvalidationIds,
  extractSubgraphUpTo,
  getNodePeekSlots,
  isMultiConformer3DArtifact,
  pickDefaultPeekSlot,
  resolveFoldIpae,
  selectPrimaryOutputPort,
} from '$lib/engine/peek';
import { buildComparisonState } from '$lib/engine/compare';
import { encodeGraphToFlow } from '$lib/engine/share';
import { extractCloudSessionFromLocation } from '$lib/engine/r2-session';
import { ADAPTER_REGISTRY, WORKFLOW_PRESETS } from '$lib/engine/registry';
import { validateSandboxOutput } from '$lib/sandbox/output-validation';
import { formatCcdDisplayName } from '$lib/plugins/molecule-input/cpu-runner';
import { generateSampleHelixBundlePdb, parsePdbBackbone } from '$lib/protein-ops/pdb';
import { computeGeometryStats } from '$lib/protein-ops/kabsch';
import type {
  CanonicalArtifact,
  FoldedCandidate,
  NodeProgressEvent,
  PropertyTableArtifact,
  ResidueTrackArtifact,
  SequenceEmbeddingArtifact,
  SequenceSet,
  SmallMoleculeArtifact,
  StructureArtifact,
  WorkflowGraph,
} from '$lib/engine/types';

function readWebFile(relPath: string): string {
  return fs.readFileSync(path.resolve(__dirname, '../../..', relPath), 'utf8');
}

function makeSampleStructure(id = 's1', sourceModelId = 'pdb-input'): StructureArtifact {
  const pdbText = generateSampleHelixBundlePdb();
  const parsed = parsePdbBackbone(pdbText);
  const geometry = computeGeometryStats(
    parsed.caCoords,
    parsed.chainIds,
    parsed.resNums,
    parsed.insCodes,
  );
  return {
    kind: 'StructureArtifact',
    id,
    label: `${id}.pdb`,
    sourceModelId,
    length: parsed.nResidues,
    sequence: parsed.sequence,
    pdbText: parsed.pdbText,
    caCoords: parsed.caCoords,
    backbone4Coords: parsed.backbone4Coords,
    chainIds: parsed.chainIds,
    chainLengths: parsed.diagnostics.chainLengths,
    sourceResidues: parsed.sourceResidues,
    chainIdMap: parsed.chainIdMap,
    atomPresence: parsed.atomPresence,
    observedBackboneMask: parsed.observedBackboneMask,
    insCodes: parsed.insCodes,
    diagnostics: parsed.diagnostics,
    geometry,
  };
}

function makeSeqSet(id = 'seq-1', sourceModelId = 'ablang2'): SequenceSet {
  return {
    kind: 'SequenceSet',
    id,
    parentStructureId: 'parent-1',
    sourceModelId,
    candidates: [
      {
        id: 'cand-1',
        sequence: 'EVQLVESGGGLVQPGGSLRLSCAAS',
        score: 0.5,
        globalScore: 0.5,
        sourceModelId,
      },
    ],
  };
}

function makeEmbedding(id = 'emb-1', sourceModelId = 'ablang2'): SequenceEmbeddingArtifact {
  return {
    kind: 'SequenceEmbedding',
    id,
    sourceModelId,
    sequence: 'EVQLVESGGGLVQPGGSLRLSCAAS',
    dim: 480,
    pooled: new Float32Array(480).fill(0.1),
  };
}

function makePropertyTable(
  id = 'tbl-1',
  sourceModelId = 'code-transform',
  rows: PropertyTableArtifact['rows'] = [
    { id: 'r1', label: 'cand_1', input: 'ACDE', values: { score: 0.85, pass: 1 } },
  ],
): PropertyTableArtifact {
  return {
    kind: 'PropertyTable',
    id,
    label: `${id} summary`,
    sourceModelId,
    entityKind: 'candidate',
    columns: [
      { key: 'score', label: 'Score', type: 'regression' },
      { key: 'pass', label: 'Pass', type: 'metric' },
    ],
    rows,
  };
}

function makeResidueTrack(
  id = 'trk-1',
  sourceModelId = 'code-transform',
  vals = [1.0, 2.5, 4.0, 1.5],
): ResidueTrackArtifact {
  return {
    kind: 'ResidueTrack',
    id,
    label: `${id} track`,
    sourceModelId,
    quantity: 'custom-script-score',
    unit: 'Å',
    residues: 'ACDE'.slice(0, vals.length),
    residueIds: vals.map((_, i) => `A${i + 1}`),
    values: new Float32Array(vals),
    summary: {
      min: Math.min(...vals),
      max: Math.max(...vals),
      mean: vals.reduce((a, b) => a + b, 0) / vals.length,
    },
  };
}

describe('QA Batch 2: Page Shell, Peek & Compare Regressions', () => {
  it('D01: SmallMoleculePeekView passes (text, filename) to onDownloadText matching +page.svelte', () => {
    const src = readWebFile('src/lib/ui/peek/SmallMoleculePeekView.svelte');
    expect(src).toContain('onDownloadText?: (text: string, filename: string) => void;');
    expect(src).toContain('onDownloadText(body, `${stem}.sdf`);');
    expect(src).toContain('onDownloadText(`${lines.join(\'\\n\')}\\n`, `${stem}.smi`);');
    expect(src).not.toContain("onDownloadText(`${safeFilename");
  });

  it('D05: +page.svelte imports encodeGraphToFlow from $lib/engine/share and does not double-encode flowUrl', () => {
    const pageSrc = readWebFile('src/routes/+page.svelte');
    expect(pageSrc).not.toContain("from '$lib/engine/flow-dsl'");
    expect(pageSrc).toMatch(/import\s*\{[^}]*encodeGraphToFlow[^}]*\}\s*from\s*['"]\$lib\/engine\/share['"]/);
    expect(pageSrc).not.toContain('encodeURIComponent(encoded.flow)');

    const graph: WorkflowGraph = {
      id: 'g-d05',
      name: 'Test',
      nodes: [
        {
          id: 'mol',
          adapterId: 'molecule-input',
          label: 'Imatinib (STI)',
          params: { mode: 'smiles', smiles: 'CC(=O)Nc1ccc(O)cc1' },
        },
      ],
      edges: [],
    };
    const encoded = encodeGraphToFlow(graph);
    expect(encoded.query).toMatch(/^flow=/);
    expect(encoded.query).not.toContain('%25');
  });

  it('D06: partial run invalidation preserves untouched sibling branches of cached shared ancestors', () => {
    const graph: WorkflowGraph = {
      id: 'fanout',
      name: 'Fanout',
      nodes: [
        { id: 'pdb_r', adapterId: 'pdb-input', params: { mode: 'pdb-id', pdbId: '1CRN' } },
        { id: 'mpnn1', adapterId: 'web-protein-mpnn', params: { temperature: 0.1 } },
        { id: 'mpnn2', adapterId: 'web-protein-mpnn', params: { temperature: 0.75 } },
        { id: 'fold2', adapterId: 'localfold-af2', params: {} },
      ],
      edges: [
        { fromNode: 'pdb_r', fromPort: 'structure', toNode: 'mpnn1', toPort: 'structure' },
        { fromNode: 'pdb_r', fromPort: 'structure', toNode: 'mpnn2', toPort: 'structure' },
        { fromNode: 'mpnn2', fromPort: 'sequences', toNode: 'fold2', toPort: 'sequences' },
      ],
    };
    const targetGraph = extractSubgraphUpTo(graph, 'mpnn2');
    const struct = makeSampleStructure('1crn');
    const outputs: Record<string, Record<string, CanonicalArtifact>> = {
      pdb_r: { structure: struct },
      mpnn1: { sequences: makeSeqSet('s-mpnn1', 'web-protein-mpnn') },
    };
    const states: Record<string, NodeProgressEvent> = {
      pdb_r: { nodeId: 'pdb_r', status: 'done' },
      mpnn1: { nodeId: 'mpnn1', status: 'done' },
      mpnn2: { nodeId: 'mpnn2', status: 'idle' },
    };

    const toClear = computePartialRunInvalidationIds(graph, targetGraph, 'mpnn2', outputs, states, false);
    expect(toClear.has('mpnn2')).toBe(true);
    expect(toClear.has('fold2')).toBe(true);
    expect(toClear.has('pdb_r')).toBe(false);
    expect(toClear.has('mpnn1')).toBe(false);

    // When shared root is NOT cached/done, it IS seeded along with its downstream nodes
    const toClearUncached = computePartialRunInvalidationIds(
      graph,
      targetGraph,
      'mpnn2',
      {},
      { pdb_r: { nodeId: 'pdb_r', status: 'idle' } },
      false,
    );
    expect(toClearUncached.has('pdb_r')).toBe(true);
    expect(toClearUncached.has('mpnn2')).toBe(true);
  });

  it('D08: +page.svelte removes beforeunload, uses pagehide immediate destroy + pageshow bfcache handler, and ProteinNode renders CPU fallback badge', () => {
    const pageSrc = readWebFile('src/routes/+page.svelte');
    expect(pageSrc).not.toContain("'beforeunload'");
    expect(pageSrc).toContain('scheduler.destroy({ immediate: true })');
    expect(pageSrc).toContain("'pageshow'");
    expect(pageSrc).toContain('ev.persisted');

    const nodeSrc = readWebFile('src/lib/ui/ProteinNode.svelte');
    expect(nodeSrc).toContain("executionBackend === 'cpu-fallback'");
    expect(nodeSrc).toContain('CPU fallback');
  });

  it('D10: code-transform score-residues paints upstream structure B-factors and emits sibling StructureArtifact', () => {
    const struct = makeSampleStructure('wt-helix');
    const values = Array.from({ length: struct.length }, (_, i) => i + 1);
    const out = validateSandboxOutput(
      'score-residues',
      { values, unit: 'Å', range: [0, 60] },
      { structure: struct },
      {
        nodeId: 'ct_score',
        scriptSha256: 'a'.repeat(64),
        runtime: 'quickjs-v1',
        runtimePackage: 'quickjs-emscripten@0.31.0',
        helperLib: 'bio@2',
        inputSha256: 'b'.repeat(64),
        seed: 0,
        fuelUsed: 100,
        trackLabel: 'Dist to centroid',
        structureMeta: {
          parentStructureId: struct.id,
          residues: struct.sequence,
          residueIds: Array.from({ length: struct.length }, (_, i) => `A${i + 1}`),
          numResidues: struct.length,
        },
      },
    );
    expect(out.track?.kind).toBe('ResidueTrack');
    expect(out.structure?.kind).toBe('StructureArtifact');
    const painted = out.structure as StructureArtifact;
    expect(painted.bfactorSemantics).toBe('dynamics-prob');
    expect(painted.pdbText).not.toBe(struct.pdbText);
    // First residue should be painted with 1.00 and second with 2.00
    const caLines = painted.pdbText
      .split('\n')
      .filter((l) => l.startsWith('ATOM  ') && l.slice(12, 16).trim() === 'CA');
    expect(Number(caLines[0].slice(60, 66).trim())).toBeCloseTo(1.0, 2);
    expect(Number(caLines[1].slice(60, 66).trim())).toBeCloseTo(2.0, 2);

    // Stripping upstream collection/trajectory fields prevents leaking unpainted upstream designs
    const multiUpstream: StructureArtifact = {
      ...struct,
      trajectoryFrameCount: 4,
      collection: {
        kind: 'Collection',
        schema: 'denovo.collection/v1',
        id: 'up-col',
        collectionKind: 'independent-candidates',
        requestedCount: 2,
        complete: true,
        items: [struct, { ...struct, id: 's2' }],
        keys: ['s1', 's2'],
      },
    };
    const outFromMulti = validateSandboxOutput(
      'score-residues',
      { values, unit: 'Å', range: [0, 60] },
      { structure: multiUpstream },
      {
        nodeId: 'ct_score2',
        scriptSha256: 'a'.repeat(64),
        runtime: 'quickjs-v1',
        runtimePackage: 'quickjs-emscripten@0.31.0',
        helperLib: 'bio@2',
        inputSha256: 'b'.repeat(64),
        seed: 0,
        fuelUsed: 100,
        structureMeta: {
          parentStructureId: multiUpstream.id,
          residues: multiUpstream.sequence,
          residueIds: Array.from({ length: multiUpstream.length }, (_, i) => `A${i + 1}`),
          numResidues: multiUpstream.length,
        },
      },
    );
    const paintedSingle = outFromMulti.structure as StructureArtifact;
    expect(paintedSingle.collection).toBeUndefined();
    expect(paintedSingle.trajectoryFrameCount).toBeUndefined();
    expect(selectPrimaryOutputPort(outFromMulti, 'code-transform')?.portName).toBe('track');
  });

  it('U04 & U08: unified primary-output chooser opens IDPFold2 ensemble in 3D and AbLang2 seqcoding in embedding without reordering global priorities', () => {
    const idpStruct: StructureArtifact = {
      ...makeSampleStructure('idp-ens', 'idpfold2'),
      trajectoryFrameCount: 5,
    };
    const idpTable = makePropertyTable('idp-tbl', 'idpfold2');
    expect(isMultiConformer3DArtifact(idpStruct)).toBe(true);
    expect(selectPrimaryOutputPort({ table: idpTable, structure: idpStruct }, 'idpfold2')).toMatchObject({
      portName: 'structure',
      is3D: true,
    });

    const idpGraph: WorkflowGraph = {
      id: 'g-idp',
      name: 'IDP',
      nodes: [{ id: 'idp', adapterId: 'idpfold2', params: {} }],
      edges: [],
    };
    const idpSlots = getNodePeekSlots(idpGraph, 'idp', {
      idp: { table: idpTable, structure: idpStruct },
    });
    expect(pickDefaultPeekSlot(idpSlots)).toBe('out:structure');

    // AbLang2 seqcoding: embedding beats passthrough sequences
    const abSeqs = makeSeqSet('ab-seqs', 'ablang2');
    const abEmb = makeEmbedding('ab-emb', 'ablang2');
    expect(selectPrimaryOutputPort({ sequences: abSeqs, embedding: abEmb }, 'ablang2')).toMatchObject({
      portName: 'embedding',
      is3D: false,
    });
    const abGraph: WorkflowGraph = {
      id: 'g-ab',
      name: 'AbLang2',
      nodes: [{ id: 'ab', adapterId: 'ablang2', params: { mode: 'seqcoding' } }],
      edges: [],
    };
    const abSlots = getNodePeekSlots(abGraph, 'ab', {
      ab: { sequences: abSeqs, embedding: abEmb },
    });
    expect(pickDefaultPeekSlot(abSlots)).toBe('out:embedding');

    // AbLang2 restore mode (sequences + painted structure, no embedding): sequences stays primary
    const abStruct = makeSampleStructure('ab-s', 'ablang2');
    expect(
      selectPrimaryOutputPort({ sequences: abSeqs, structure: abStruct }, 'ablang2'),
    ).toMatchObject({
      portName: 'structure',
      is3D: true,
    });
    expect(selectPrimaryOutputPort({ sequences: abSeqs }, 'ablang2')).toMatchObject({
      portName: 'sequences',
      is3D: false,
    });

    // Multi-molecule AIMNet2 (independent-candidates collection + PropertyTable): table stays primary
    const aimBase = makeSampleStructure('aim-1', 'aimnet2');
    aimBase.length = 0;
    const aimMulti: StructureArtifact = {
      ...aimBase,
      collection: {
        kind: 'Collection',
        schema: 'denovo.collection/v1',
        id: 'aim-col',
        collectionKind: 'independent-candidates',
        requestedCount: 2,
        complete: true,
        items: [aimBase, { ...aimBase, id: 'aim-2' }],
        keys: ['m1', 'm2'],
      },
    };
    const aimTable = makePropertyTable('aim-tbl', 'aimnet2');
    expect(selectPrimaryOutputPort({ table: aimTable, structure: aimMulti }, 'aimnet2')).toMatchObject({
      portName: 'table',
      is3D: false,
    });

    // MPNN-style node (non-passthrough sequences + embedding) still prefers sequences
    const mpnnSeqs = makeSeqSet('m-seqs', 'web-protein-mpnn');
    const mpnnEmb = makeEmbedding('m-emb', 'web-protein-mpnn');
    expect(
      selectPrimaryOutputPort({ sequences: mpnnSeqs, embedding: mpnnEmb }, 'web-protein-mpnn'),
    ).toMatchObject({ portName: 'sequences' });
  });

  it('U05 & U06: BioEmu2 badge shows conformer + pLDDT N/A and PaePlot is guarded against 0x0 PAE', () => {
    const nodeSrc = readWebFile('src/lib/ui/ProteinNode.svelte');
    expect(nodeSrc).toContain('confidenceAvailable !== false');
    expect(nodeSrc).toContain("const noun = hasConfidence ? 'fold' : 'conformer'");
    expect(nodeSrc).toContain('pLDDT N/A');

    const peekSrc = readWebFile('src/lib/ui/ArtifactPeekPanel.svelte');
    expect(peekSrc).toContain('{#if activeFold.pae && activeFold.pae.length > 0}');

    const paeSrc = readWebFile('src/lib/viewer/PaePlot.svelte');
    const ifIdx = paeSrc.indexOf('{#if pae && L > 0}');
    const headIdx = paeSrc.indexOf('class="pae-head"');
    expect(ifIdx).toBeGreaterThan(-1);
    expect(headIdx).toBeGreaterThan(ifIdx);
  });

  it('U09: Compare By-candidate keeps each branch own branchCandidateLabel separate from shared pairingKey', () => {
    const sA = makeSampleStructure('cg2all-1', 'cg2all');
    const sB = makeSampleStructure('pulchra-1', 'pulchra');
    sA.parentStructureId = 'gen-root';
    sB.parentStructureId = 'gen-root';
    const graph: WorkflowGraph = {
      id: 'g-cmp',
      name: 'Cmp',
      nodes: [
        { id: 'bA', adapterId: 'cg2all', label: 'cg2all', params: {} },
        { id: 'bB', adapterId: 'pulchra', label: 'PULCHRA', params: {} },
      ],
      edges: [],
    };
    const cmp = buildComparisonState(
      graph,
      ['bA', 'bB'],
      { bA: { structure: sA }, bB: { structure: sB } },
      { layout: 'overlay', pairingMode: 'by-candidate' },
    );
    expect(cmp.branches[0].branchCandidateLabel).toBe('cg2all-1');
    expect(cmp.branches[1].branchCandidateLabel).toBe('pulchra-1');
    expect(cmp.branches[0].branchCandidateLabel).not.toBe(cmp.branches[1].branchCandidateLabel);

    const cmpPanelSrc = readWebFile('src/lib/ui/ComparePeekPanel.svelte');
    expect(cmpPanelSrc).toContain('b.branchCandidateLabel');
  });

  it('U10: Compare supports standalone ResidueTrack (score-residues) and PropertyTable (assay) branches', () => {
    const graph: WorkflowGraph = {
      id: 'g-ct-cmp',
      name: 'CT Compare',
      nodes: [
        { id: 't1', adapterId: 'code-transform', label: 'Track A', params: { mode: 'score-residues' } },
        { id: 't2', adapterId: 'code-transform', label: 'Track B', params: { mode: 'score-residues' } },
        { id: 'a1', adapterId: 'code-transform', label: 'Assay A', params: { mode: 'assay' } },
        { id: 'a2', adapterId: 'code-transform', label: 'Assay B', params: { mode: 'assay' } },
      ],
      edges: [],
    };
    const cmpTracks = buildComparisonState(
      graph,
      ['t1', 't2'],
      {
        t1: { track: makeResidueTrack('trk-a', 'code-transform', [1, 2, 3, 4]) },
        t2: { track: makeResidueTrack('trk-b', 'code-transform', [2, 3, 4, 5]) },
      },
      { layout: 'overlay' },
    );
    expect(cmpTracks.branches[0].kind).toBe('track');
    expect(cmpTracks.branches[0].residueTrack?.values.length).toBe(4);
    expect(cmpTracks.branches[1].kind).toBe('track');

    const cmpTables = buildComparisonState(
      graph,
      ['a1', 'a2'],
      {
        a1: { table: makePropertyTable('assay-a', 'code-transform') },
        a2: {
          table: makePropertyTable('assay-b', 'code-transform', [
            { id: 'r1', label: 'cand_1', input: 'ACDE', values: { score: 0.92, pass: 1 } },
          ]),
        },
      },
      { layout: 'overlay' },
    );
    expect(cmpTables.branches[0].kind).toBe('table');
    expect(cmpTables.branches[0].propertyTable?.rows).toHaveLength(1);
    expect(cmpTables.branches[1].kind).toBe('table');
    expect(cmpTables.branches[1].propertyTable?.rows[0].values.score).toBe(0.92);
  });

  it('U11: resolveFoldIpae resolves protein+ligand co-fold iPAE via ipsae2 and ligand-token PAE spans', () => {
    // 53 protein residues + 28 ligand tokens = 81x81 PAE matrix
    const dim = 81;
    const pae = new Float32Array(dim * dim).fill(1.0);
    for (let i = 0; i < 53; i++) {
      for (let j = 53; j < 81; j++) {
        pae[i * dim + j] = 2.5;
        pae[j * dim + i] = 2.5;
      }
    }
    expect(computeIpaeFromPae(pae, [53])).toBeCloseTo(2.5, 4);

    // When ipsae2 best pair provides directional iPAE (0.98 Å), resolveFoldIpae prefers it
    const foldWithIpsae2: Pick<FoldedCandidate, 'pae' | 'chainLengths' | 'ipsae2'> = {
      pae,
      chainLengths: [53],
      ipsae2: {
        ipsae: 0.84,
        ipsaeMin: 0.84,
        contactsComputed: true,
        paeCutoff: 10,
        contactCutoff: 5,
        pairs: [
          {
            chn1: 'A',
            chn2: 'B',
            mol1: 'protein',
            mol2: 'ligand',
            type1: 'protein',
            type2: 'ligand',
            ipsae: 0.84,
            ipsaeSource: 'ipsae12',
            ipsae12: 0.84,
            ipsae21: 0.72,
            iPAE12: 0.98,
            iPAE21: 1.45,
            n0_12: 12,
            n0_21: 12,
            d0_12: 2,
            d0_21: 2,
            paeCutoff12: 10,
            paeCutoff21: 10,
            inContact: true,
          } as NonNullable<FoldedCandidate['ipsae2']>['pairs'][number],
        ],
      },
    };
    expect(resolveFoldIpae(foldWithIpsae2)).toBeCloseTo(0.98, 4);

    // Pure monomer (53x53 PAE, single chain) still returns null
    expect(computeIpaeFromPae(new Float32Array(53 * 53).fill(1.0), [53])).toBeNull();
  });

  it('U12 & U13: multi-molecule selection, AIMNet2 collection export, ligand-only suppression, and decoupled 3D viewport', () => {
    const smSrc = readWebFile('src/lib/ui/peek/SmallMoleculePeekView.svelte');
    expect(smSrc).toContain('selectedIdx?: number;');
    expect(smSrc).toContain('onSelectIdx?: (idx: number) => void;');

    const aimSrc = readWebFile('src/lib/plugins/aimnet2/aimnet2.worker.ts');
    expect(aimSrc).toContain('const allStructures = evaluated.map');
    expect(aimSrc).toContain("type: 'metric' as const");

    const peekSrc = readWebFile('src/lib/ui/ArtifactPeekPanel.svelte');
    expect(peekSrc).toContain('isLigandOnlyStruct');
    expect(peekSrc).toContain('{#if !isLigandOnlyStruct || activeStruct.sequence.length > 0}');

    const pageSrc = readWebFile('src/routes/+page.svelte');
    expect(pageSrc).toContain('activePeekMolItem');
    expect(pageSrc).toContain('non3dContextDisplay');
    expect(pageSrc).toContain('This output is tabular — no 3D structure on this node.');

    // Verify SmallMoleculeArtifact is3D reflects presence of 3D coordinates
    const mol3d: SmallMoleculeArtifact = {
      kind: 'SmallMoleculeArtifact',
      id: 'm1',
      sourceModelId: 'molecule-input',
      sourceFormat: 'sdf',
      items: [{ id: 'i1', name: 'STI', sdfText: 'STI\n  demo\n\n  1  0\nM  END\n' }],
    };
    expect(selectPrimaryOutputPort({ ligands: mol3d })?.is3D).toBe(true);
  });

  it('U14: rfd4-branch-compare preset separates fold_mpnn and score_native by >= 180px vertically', () => {
    const preset = WORKFLOW_PRESETS.find((p) => p.id === 'rfd4-branch-compare');
    expect(preset).toBeDefined();
    const foldMpnn = preset!.graph.nodes.find((n) => n.id === 'fold_mpnn')!;
    const scoreNative = preset!.graph.nodes.find((n) => n.id === 'score_native')!;
    expect(Math.abs(scoreNative.position!.y - foldMpnn.position!.y)).toBeGreaterThanOrEqual(180);
  });

  it('U17: PropertyTablePeekView formatting, CCD display-name truncation, and AIMNet2 preset maxSteps', () => {
    // CCD IUPAC name never leaves mid-token or dangling unmatched bracket
    const stiIupac =
      '4-(4-METHYL-PIPERAZIN-1-YLMETHYL)-N-[4-METHYL-3-(4-PYRIDIN-3-YL-PYRIMIDIN-2-YLAMINO)-PHENYL]-BENZAMIDE';
    const formatted = formatCcdDisplayName('STI', stiIupac, 40);
    expect(formatted).toMatch(/^STI \(.+…\)$/);
    expect(formatted).not.toContain('[4-M');
    expect(formatCcdDisplayName('ATP', 'ADENOSINE-5\'-TRIPHOSPHATE', 40)).toBe(
      "ATP (ADENOSINE-5'-TRIPHOSPHATE)",
    );

    const ptSrc = readWebFile('src/lib/ui/peek/PropertyTablePeekView.svelte');
    expect(ptSrc).toContain("return val >= 0.5 ? 'Yes' : 'No';");
    expect(ptSrc).toContain("if (col.type === 'metric' && Number.isInteger(val))");
    expect(ptSrc).toContain('text-transform: none;');
    expect(ptSrc).not.toContain('text-transform: uppercase;');
    expect(ptSrc).toContain("? 'candidate'");

    const preset = WORKFLOW_PRESETS.find((p) => p.id === 'molecule-dock-qm-admet');
    const qmNode = preset?.graph.nodes.find((n) => n.adapterId === 'aimnet2');
    expect(Number(qmNode?.params.maxSteps)).toBeGreaterThanOrEqual(400);
  });

  it('U18: ProteinNode collapses inactive unconnected code-transform ports in non-assay modes', () => {
    const nodeSrc = readWebFile('src/lib/ui/ProteinNode.svelte');
    expect(nodeSrc).toContain("data.adapterId === 'code-transform'");
    expect(nodeSrc).toContain("activeModeSpec.id !== 'assay'");
    expect(nodeSrc).toContain('connectedOutputPorts.has(portName)');
    expect(nodeSrc).toContain('ports-toggle-btn');

    const ctManifest = ADAPTER_REGISTRY['code-transform'];
    expect(ctManifest.outputs.structure?.type).toBe('StructureArtifact');
    const scoreMode = ctManifest.modes?.find((m) => m.id === 'score-residues');
    expect(scoreMode?.activeOutputs).toContain('structure');
  });

  it('V08, V11, V12 & H01: Recipe/Import undo preservation, invalid-id cloud session error, returning-visitor copy + draft persistence, and gated /api/health probe', () => {
    // V11
    expect(extractCloudSessionFromLocation('?s=invalid_id', '#k=badkey')).toEqual({
      kind: 'invalid-id',
      rawId: 'invalid_id',
    });
    expect(extractCloudSessionFromLocation('?s=', '')).toEqual({
      kind: 'invalid-id',
      rawId: '',
    });
    expect(extractCloudSessionFromLocation('?p=genie3-mpnn-af2', '')).toEqual({ kind: 'none' });

    const pageSrc = readWebFile('src/routes/+page.svelte');
    // V08
    expect(pageSrc).toContain('recordUndo?: boolean;');
    expect(pageSrc).toContain('loadFullWorkflowGraph(normalized, { clearOutputs: true, recordUndo: true });');
    expect(pageSrc).toContain('onApplyGraph={(next) => loadFullWorkflowGraph(next, { clearOutputs: true, recordUndo: true })}');
    // V11
    expect(pageSrc).toContain("initialCloudParsed.kind === 'invalid-id'");
    // V12
    expect(pageSrc).toContain('Could not decode shared workflow link — opened blank canvas.');
    expect(pageSrc).toContain('denovo-tab-draft-v1');
    // H01
    expect(pageSrc).toContain("window.location.port === '8790'");
  });
});
