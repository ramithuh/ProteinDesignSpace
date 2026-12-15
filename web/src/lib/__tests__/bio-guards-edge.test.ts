import { describe, expect, it } from 'vitest';
import {
  validateBioCapabilities,
  validateBioCapabilitiesReport,
  validateRuntimeNodeInputs,
  verifyRuntimeNodeInputs,
} from '$lib/engine/bio-capabilities';
import {
  buildCanonicalConditionIntent,
  compileConditionToRfd4,
  extractRfd4TemplateContext,
  parseResidueRangeTokens,
  parseResidueRangeTokensDetailed,
  verifyConditioningAgainstTemplate,
} from '$lib/engine/conditioning';
import { compileNodeInputPreview } from '$lib/engine/input-preview';
import { parseFixedPositionsAndChains, type OrderedStructureResidue } from '$lib/engine/mpnn-spec';
import { BioRuntimeValidationError, type CanonicalArtifact, type SequenceSet, type StructureArtifact, type WorkflowGraph } from '$lib/engine/types';
import { computeGeometryStats } from '$lib/protein-ops/kabsch';
import { parseStructureText } from '$lib/protein-ops/pdb';

function makeGraph(
  nodes: WorkflowGraph['nodes'],
  edges: WorkflowGraph['edges'],
): WorkflowGraph {
  return { id: 'g-m2-edge', name: 'M2 Edge Test', nodes, edges };
}

function makeAllAtomPdb(chain = 'A', startRes = 1, count = 6, withLigand = false): string {
  const lines: string[] = [];
  let atomIdx = 1;
  for (let i = 0; i < count; i++) {
    const resNum = startRes + i;
    const x = i * 3.8;
    const pad = String(resNum).padStart(4, ' ');
    lines.push(
      `ATOM  ${String(atomIdx++).padStart(5)}  N   ALA ${chain}${pad}    ${x.toFixed(3).padStart(8)}   0.000   0.000  1.00 50.00           N`,
      `ATOM  ${String(atomIdx++).padStart(5)}  CA  ALA ${chain}${pad}    ${(x + 1.2).toFixed(3).padStart(8)}   0.500   0.000  1.00 50.00           C`,
      `ATOM  ${String(atomIdx++).padStart(5)}  C   ALA ${chain}${pad}    ${(x + 2.4).toFixed(3).padStart(8)}   0.000   0.000  1.00 50.00           C`,
      `ATOM  ${String(atomIdx++).padStart(5)}  O   ALA ${chain}${pad}    ${(x + 2.8).toFixed(3).padStart(8)}  -1.100   0.000  1.00 50.00           O`,
      `ATOM  ${String(atomIdx++).padStart(5)}  CB  ALA ${chain}${pad}    ${(x + 1.2).toFixed(3).padStart(8)}   1.800   0.000  1.00 50.00           C`,
    );
  }
  if (withLigand) {
    lines.push(
      `HETATM${String(atomIdx++).padStart(5)}  C1  ATP ${chain}  99     10.000   5.000   0.000  1.00 50.00           C`,
      `HETATM${String(atomIdx++).padStart(5)}  N1  ATP ${chain}  99     11.400   5.000   0.000  1.00 50.00           N`,
    );
  }
  lines.push('END');
  return lines.join('\n');
}

function makeCaOnlyPdb(chain = 'A', count = 6): string {
  const lines: string[] = [];
  for (let i = 0; i < count; i++) {
    const x = i * 3.8;
    lines.push(
      `ATOM  ${String(i + 1).padStart(5)}  CA  ALA ${chain}${String(i + 1).padStart(4)}    ${x.toFixed(3).padStart(8)}   0.000   0.000  1.00 50.00           C`,
    );
  }
  lines.push('END');
  return lines.join('\n');
}

function makeBackbone4Pdb(chain = 'A', count = 6): string {
  const lines: string[] = [];
  let atomIdx = 1;
  for (let i = 0; i < count; i++) {
    const x = i * 3.8;
    const pad = String(i + 1).padStart(4, ' ');
    lines.push(
      `ATOM  ${String(atomIdx++).padStart(5)}  N   ALA ${chain}${pad}    ${x.toFixed(3).padStart(8)}   0.000   0.000  1.00 50.00           N`,
      `ATOM  ${String(atomIdx++).padStart(5)}  CA  ALA ${chain}${pad}    ${(x + 1.2).toFixed(3).padStart(8)}   0.500   0.000  1.00 50.00           C`,
      `ATOM  ${String(atomIdx++).padStart(5)}  C   ALA ${chain}${pad}    ${(x + 2.4).toFixed(3).padStart(8)}   0.000   0.000  1.00 50.00           C`,
      `ATOM  ${String(atomIdx++).padStart(5)}  O   ALA ${chain}${pad}    ${(x + 2.8).toFixed(3).padStart(8)}  -1.100   0.000  1.00 50.00           O`,
    );
  }
  lines.push('END');
  return lines.join('\n');
}

function makeStructureArtifact(
  id: string,
  pdbText: string,
  opts: Partial<StructureArtifact> = {},
): StructureArtifact {
  const parsed = parseStructureText(pdbText);
  return {
    kind: 'StructureArtifact',
    id,
    label: opts.label ?? id,
    sequence: parsed.sequence,
    length: parsed.nResidues,
    caCoords: parsed.caCoords,
    backbone4Coords: parsed.backbone4Coords,
    pdbText,
    sourceModelId: opts.sourceModelId ?? 'pdb-input',
    diagnostics: parsed.diagnostics,
    geometry: computeGeometryStats(parsed.caCoords, parsed.chainIds),
    ...opts,
  };
}

describe('M2 Track 2: Bio-Guards, Backmapping, Conditioning & Preview Verifier', () => {
  describe('New model bio-guards & output profile propagation', () => {
    it('flags artios-potts and proton-pottsmpnn on Ca-only upstream in Layer 1 & Layer 2 and recommends cg2all/PULCHRA', () => {
      for (const adapterId of ['artios-potts', 'proton-pottsmpnn'] as const) {
        const g = makeGraph(
          [
            { id: 'gen', adapterId: 'genie3', params: { taskMode: 'unconditional', length: 80 } },
            { id: 'inv', adapterId, params: {} },
          ],
          [{ fromNode: 'gen', fromPort: 'structure', toNode: 'inv', toPort: 'structure' }],
        );
        const report = validateBioCapabilitiesReport(g);
        const caErr = report.issues.find(
          (i) => i.nodeId === 'inv' && i.code === 'mpnn-ca-only-backbone',
        );
        expect(caErr).toBeDefined();
        expect(caErr?.severity).toBe('error');
        expect(caErr?.category).toBe('backbone');
        expect(caErr?.message).toMatch(/PULCHRA|cg2all/);

        const caStruct = makeStructureArtifact('ca-struct', makeCaOnlyPdb('A', 6), {
          atomGranularity: 'ca-only',
          sourceModelId: 'genie3',
        });
        const rt = verifyRuntimeNodeInputs(
          { id: 'inv', adapterId, params: {} },
          { structure: caStruct },
        );
        expect(rt.ok).toBe(false);
        expect(rt.errors[0].code).toBe('mpnn-ca-only-backbone');
        expect(() =>
          validateRuntimeNodeInputs(
            { id: 'inv', adapterId, params: {} },
            { structure: caStruct },
          ),
        ).toThrow(BioRuntimeValidationError);
      }
    });

    it('clears mpnn-ca-only-backbone when cg2all or pulchra sits downstream of Ca-only generators', () => {
      const gCg2all = makeGraph(
        [
          { id: 'g3', adapterId: 'genie3', params: { taskMode: 'unconditional', length: 80 } },
          { id: 'bm', adapterId: 'cg2all', params: { preserveLigands: true } },
          { id: 'mpnn', adapterId: 'web-protein-mpnn', params: { family: 'solublempnn' } },
        ],
        [
          { fromNode: 'g3', fromPort: 'structure', toNode: 'bm', toPort: 'structure' },
          { fromNode: 'bm', fromPort: 'structure', toNode: 'mpnn', toPort: 'structure' },
        ],
      );
      const r1 = validateBioCapabilitiesReport(gCg2all);
      expect(r1.issues.some((i) => i.code === 'mpnn-ca-only-backbone')).toBe(false);
      expect(r1.nodeProfiles.bm.isCaOnly).toBe(false);
      expect(r1.nodeProfiles.bm.atomGranularity).toBe('all-atom');

      const gPulchra = makeGraph(
        [
          { id: 'g2', adapterId: 'genie2', params: { length: 80 } },
          { id: 'pu', adapterId: 'pulchra', params: { reconstructSidechains: true } },
          { id: 'th', adapterId: 'thermompnn', params: {} },
        ],
        [
          { fromNode: 'g2', fromPort: 'structure', toNode: 'pu', toPort: 'structure' },
          { fromNode: 'pu', fromPort: 'structure', toNode: 'th', toPort: 'structure' },
        ],
      );
      const r2 = validateBioCapabilitiesReport(gPulchra);
      expect(r2.issues.some((i) => i.code === 'mpnn-ca-only-backbone')).toBe(false);
      expect(r2.nodeProfiles.pu.atomGranularity).toBe('all-atom');
    });

    it('enforces ligand/nucleic preservation semantics for pulchra, cg2all, artios-backbone, artios-potts & proton-pottsmpnn', () => {
      const holoPdb = makeAllAtomPdb('A', 1, 6, true);
      // 1. cg2all with preserveLigands: false strips ligand; pulchra preserves it
      const gCgStrip = makeGraph(
        [
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: holoPdb } },
          { id: 'cg', adapterId: 'cg2all', params: { preserveLigands: false } },
          { id: 'lmp', adapterId: 'ligandmpnn', params: {} },
        ],
        [
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'cg', toPort: 'structure' },
          { fromNode: 'cg', fromPort: 'structure', toNode: 'lmp', toPort: 'structure' },
        ],
      );
      const repStrip = validateBioCapabilitiesReport(gCgStrip);
      expect(repStrip.nodeProfiles.cg.entities).toEqual(['protein']);
      expect(repStrip.nodeProfiles.cg.strippedNonProtein).toContain('ligand');

      const gPulchraHolo = makeGraph(
        [
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: holoPdb } },
          { id: 'pu', adapterId: 'pulchra', params: { reconstructSidechains: true } },
          { id: 'gn', adapterId: 'gnina', params: { taskMode: 'score' } },
        ],
        [
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'pu', toPort: 'structure' },
          { fromNode: 'pu', fromPort: 'structure', toNode: 'gn', toPort: 'structure' },
        ],
      );
      const repPu = validateBioCapabilitiesReport(gPulchraHolo);
      expect(repPu.nodeProfiles.pu.entities).toContain('ligand');
      expect(repPu.issues.some((i) => i.code === 'gnina-no-organic-ligand')).toBe(false);

      // 2. pulchra with reconstructSidechains: false -> backbone4 -> gnina-backbone-only-receptor
      const gPuBb = makeGraph(
        [
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: holoPdb } },
          { id: 'pu', adapterId: 'pulchra', params: { reconstructSidechains: false } },
          { id: 'gn', adapterId: 'gnina', params: { taskMode: 'score' } },
        ],
        [
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'pu', toPort: 'structure' },
          { fromNode: 'pu', fromPort: 'structure', toNode: 'gn', toPort: 'structure' },
        ],
      );
      const repPuBb = validateBioCapabilitiesReport(gPuBb);
      expect(repPuBb.nodeProfiles.pu.atomGranularity).toBe('backbone4');
      expect(repPuBb.issues.some((i) => i.code === 'gnina-backbone-only-receptor')).toBe(true);

      // 3. artios-backbone: missing template when motifContig set, backbone4 -> gnina-backbone-only-receptor, preserves ligands when includeLigand=true
      const gAbMissing = makeGraph(
        [{ id: 'ab', adapterId: 'artios-backbone', params: { motifContig: 'A1-4', length: 80 } }],
        [],
      );
      expect(validateBioCapabilities(gAbMissing).some((i) => i.code === 'artios-backbone-missing-template')).toBe(true);

      const gAb = makeGraph(
        [
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: holoPdb } },
          { id: 'ab', adapterId: 'artios-backbone', params: { length: 80, includeLigand: true, motifContig: 'A1-4' } },
          { id: 'gn', adapterId: 'gnina', params: { taskMode: 'score' } },
        ],
        [
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'ab', toPort: 'structure' },
          { fromNode: 'ab', fromPort: 'structure', toNode: 'gn', toPort: 'structure' },
        ],
      );
      const repAb = validateBioCapabilitiesReport(gAb);
      expect(repAb.nodeProfiles.ab.atomGranularity).toBe('backbone4');
      expect(repAb.nodeProfiles.ab.entities).toContain('ligand');
      expect(repAb.issues.some((i) => i.code === 'gnina-backbone-only-receptor')).toBe(true);

      // 4. proton-pottsmpnn strips ligands/nucleic and warns mpnn-non-protein-stripped; artios-potts retains & warns only when cfg/cutoff > 0 on apo
      const gPotts = makeGraph(
        [
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: holoPdb } },
          { id: 'pm', adapterId: 'proton-pottsmpnn', params: {} },
          { id: 'ap', adapterId: 'artios-potts', params: { cfgScale: 0, ligandCutoff: 0 } },
        ],
        [
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'pm', toPort: 'structure' },
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'ap', toPort: 'structure' },
        ],
      );
      const repPotts = validateBioCapabilitiesReport(gPotts);
      expect(repPotts.issues.some((i) => i.nodeId === 'pm' && i.code === 'mpnn-non-protein-stripped')).toBe(true);
      expect(repPotts.issues.some((i) => i.nodeId === 'ap' && i.code === 'mpnn-non-protein-stripped')).toBe(false);
      expect(repPotts.nodeProfiles.pm.strippedNonProtein).toContain('ligand');

      const apoPdb = makeAllAtomPdb('A', 1, 6, false);
      const gApApoCtx = makeGraph(
        [
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: apoPdb } },
          { id: 'ap', adapterId: 'artios-potts', params: { cfgScale: 1.5, ligandCutoff: 6 } },
        ],
        [{ fromNode: 'pdb', fromPort: 'structure', toNode: 'ap', toPort: 'structure' }],
      );
      expect(validateBioCapabilities(gApApoCtx).some((i) => i.code === 'artios-potts-no-context-atoms')).toBe(true);
    });
  });

  describe('BioEmu2 propagation vs equilibrium & holo/MSA scoping', () => {
    it('statically flags Ca-only x0 in BioEmu2 propagation mode, clears after cg2all, and exempts propagation from single-seq MSA warnings', () => {
      const gCaProp = makeGraph(
        [
          { id: 'seq', adapterId: 'sequence-input', params: { sequence: 'M'.repeat(40) } },
          { id: 'g3', adapterId: 'genie3', params: { taskMode: 'unconditional', length: 40 } },
          { id: 'be', adapterId: 'localfold-af2', params: { model: 'bioemu2', bioemu2Mode: 'propagation', msaMode: 'single' } },
        ],
        [
          { fromNode: 'seq', fromPort: 'sequences', toNode: 'be', toPort: 'sequences' },
          { fromNode: 'g3', fromPort: 'structure', toNode: 'be', toPort: 'template' },
        ],
      );
      const repCa = validateBioCapabilitiesReport(gCaProp);
      expect(repCa.issues.some((i) => i.code === 'bioemu2-propagation-not-all-atom')).toBe(true);
      expect(repCa.issues.some((i) => i.code === 'natural-single-seq-msa')).toBe(false);

      // With cg2all between genie3 and bioemu2 propagation, static check passes
      const gFixedProp = makeGraph(
        [
          { id: 'seq', adapterId: 'sequence-input', params: { sequence: 'M'.repeat(40) } },
          { id: 'g3', adapterId: 'genie3', params: { taskMode: 'unconditional', length: 40 } },
          { id: 'cg', adapterId: 'cg2all', params: {} },
          { id: 'be', adapterId: 'localfold-af2', params: { model: 'bioemu2', bioemu2Mode: 'propagation', msaMode: 'single' } },
        ],
        [
          { fromNode: 'seq', fromPort: 'sequences', toNode: 'be', toPort: 'sequences' },
          { fromNode: 'g3', fromPort: 'structure', toNode: 'cg', toPort: 'structure' },
          { fromNode: 'cg', fromPort: 'structure', toNode: 'be', toPort: 'template' },
        ],
      );
      expect(validateBioCapabilities(gFixedProp).some((i) => i.code === 'bioemu2-propagation-not-all-atom')).toBe(false);

      // In equilibrium mode (non-propagation), natural-single-seq-msa still fires when msaMode=single
      const gEquil = makeGraph(
        [
          { id: 'seq', adapterId: 'sequence-input', params: { sequence: 'MKFLVLLFNILCLFPVLAADNHGVGPQGAS' } },
          { id: 'be', adapterId: 'localfold-af2', params: { model: 'bioemu2', bioemu2Mode: 'equilibrium', msaMode: 'single' } },
        ],
        [{ fromNode: 'seq', fromPort: 'sequences', toNode: 'be', toPort: 'sequences' }],
      );
      expect(validateBioCapabilities(gEquil).some((i) => i.code === 'natural-single-seq-msa')).toBe(true);

      // Runtime verification rejects explicit ca-only / backbone4 template artifact in propagation mode
      const seqSet: SequenceSet = {
        kind: 'SequenceSet',
        id: 'seq1',
        parentStructureId: 's1',
        sourceModelId: 'sequence-input',
        candidates: [{ id: 'c1', sequence: 'AAAAAA', sourceModelId: 'sequence-input', score: null, globalScore: null }],
      };
      const bb4 = makeStructureArtifact('bb4', makeBackbone4Pdb('A', 6), { atomGranularity: 'backbone4' });
      const rt = verifyRuntimeNodeInputs(
        { id: 'be', adapterId: 'localfold-af2', params: { model: 'bioemu2', bioemu2Mode: 'propagation' } },
        { sequences: seqSet, template: bb4 },
      );
      expect(rt.ok).toBe(false);
      expect(rt.errors.some((e) => e.code === 'bioemu2-propagation-not-all-atom')).toBe(true);
    });

    it('detects stale ligandSmiles / rnaSequences on apo sequences without false positives from template port x0', () => {
      const apoPdb = makeAllAtomPdb('A', 1, 10, false);
      const gStale = makeGraph(
        [
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: apoPdb } },
          { id: 'mpnn', adapterId: 'web-protein-mpnn', params: {} },
          {
            id: 'be',
            adapterId: 'localfold-af2',
            params: { model: 'bioemu2', bioemu2Mode: 'equilibrium', ligandSmiles: 'CCO' },
          },
        ],
        [
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'mpnn', toPort: 'structure' },
          { fromNode: 'mpnn', fromPort: 'sequences', toNode: 'be', toPort: 'sequences' },
        ],
      );
      expect(validateBioCapabilities(gStale).some((i) => i.code === 'af3-stale-holo-on-apo')).toBe(true);

      // Sequence-input -> bioemu2 propagation with apo x0 on template port & ligandSmiles must NOT trigger af3-stale-holo-on-apo
      const gPropSmiles = makeGraph(
        [
          { id: 'seq', adapterId: 'sequence-input', params: { sequence: 'MKFLVLLFNILCLFPVLAAD' } },
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: apoPdb } },
          {
            id: 'be',
            adapterId: 'localfold-af2',
            params: { model: 'bioemu2', bioemu2Mode: 'propagation', ligandSmiles: 'CCO' },
          },
        ],
        [
          { fromNode: 'seq', fromPort: 'sequences', toNode: 'be', toPort: 'sequences' },
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'be', toPort: 'template' },
        ],
      );
      expect(validateBioCapabilities(gPropSmiles).some((i) => i.code === 'af3-stale-holo-on-apo')).toBe(false);
    });
  });

  describe('Conditioning & selector shifted/insertion-code edge cases', () => {
    it('supports repeated chain IDs (A10-A20, 1A:10-20, A-5--1) and rejects mismatched chains (A10-B20) & inverted insCodes (A100A-100)', () => {
      const ok = parseResidueRangeTokensDetailed('A10-A20, 1A:10-1A:20, A-5--1');
      expect(ok.diagnostics).toEqual([]);
      expect(ok.ranges).toHaveLength(3);
      expect(ok.ranges[0]).toMatchObject({ chain: 'A', start: 10, end: 20 });
      expect(ok.ranges[1]).toMatchObject({ chain: '1A', start: 10, end: 20 });
      expect(ok.ranges[2]).toMatchObject({ chain: 'A', start: -5, end: -1 });
      expect(parseResidueRangeTokens('A10-A20')).toHaveLength(1);

      const bad = parseResidueRangeTokensDetailed('A10-B20, A100A-100');
      expect(bad.ranges).toHaveLength(0);
      expect(bad.diagnostics.map((d) => d.code)).toEqual([
        'conditioning-mismatched-range-chain',
        'conditioning-inverted-range',
      ]);
    });

    it('prevents A99-100 from leaking 100A/100B in both conditioning.ts and mpnn-spec.ts', () => {
      const ordered: OrderedStructureResidue[] = [
        { chain: 'A', number: 99, insertionCode: '' },
        { chain: 'A', number: 100, insertionCode: '' },
        { chain: 'A', number: 100, insertionCode: 'A' },
        { chain: 'A', number: 100, insertionCode: 'B' },
        { chain: 'A', number: 101, insertionCode: '' },
      ];
      const mpnnStrict = parseFixedPositionsAndChains('A99-100', 'A', ordered);
      expect(mpnnStrict.fixedPositions).toEqual([
        { chain: 'A', number: 99 },
        { chain: 'A', number: 100 },
      ]);
      const mpnnExplicitIns = parseFixedPositionsAndChains('A99-100B', 'A', ordered);
      expect(mpnnExplicitIns.fixedPositions).toHaveLength(4);

      const cif = [
        'data_ins_boundary',
        'loop_',
        '_atom_site.group_PDB',
        '_atom_site.id',
        '_atom_site.label_atom_id',
        '_atom_site.label_comp_id',
        '_atom_site.label_asym_id',
        '_atom_site.label_seq_id',
        '_atom_site.auth_asym_id',
        '_atom_site.auth_seq_id',
        '_atom_site.pdbx_PDB_ins_code',
        '_atom_site.Cartn_x',
        '_atom_site.Cartn_y',
        '_atom_site.Cartn_z',
        'ATOM 1 N ALA A 1 A 99 ? 0 0 0',
        'ATOM 2 CA ALA A 1 A 99 ? 1.2 0 0',
        'ATOM 3 C ALA A 1 A 99 ? 2.4 0 0',
        'ATOM 4 CA CYS A 2 A 100 ? 4 0 0',
        'ATOM 5 CA ASP A 3 A 100 A 8 0 0',
        'ATOM 6 CA GLU A 4 A 100 B 12 0 0',
        'ATOM 7 CA GLY A 5 A 101 ? 16 0 0',
        '#',
      ].join('\n');
      const boundaryCtx = extractRfd4TemplateContext(cif);
      const compiledStrict = compileConditionToRfd4(
        buildCanonicalConditionIntent({ contig: 'A99-100,5-5', motifSpan: 'A99-100', motifAtoms: 'TIP' }),
        boundaryCtx,
      );
      expect(compiledStrict.selectedSourceResidues?.map((r) => `${r.resNum}${r.insCode}`)).toEqual(['99', '100']);
      // TIP shorthand on shifted numbering (auth_seq 99 -> label_seq 1, 100 -> 2) uses labelSeqId, NOT 99/100!
      const crdSel = JSON.stringify(compiledStrict.conditions.C_CRDGRP ?? {});
      expect(crdSel).not.toContain('/*/99/');
      expect(crdSel).not.toContain('/*/100/');
      expect(crdSel).toContain('A/*/1/');
      expect(crdSel).toContain('A/*/2/');
    });

    it('supports negative auth_seq_id, shifted chain offsets, and omitContig mapping in compileConditionToRfd4 & verifyConditioningAgainstTemplate', () => {
      const cif = [
        'data_neg_shifted',
        'loop_',
        '_atom_site.group_PDB',
        '_atom_site.id',
        '_atom_site.label_atom_id',
        '_atom_site.label_comp_id',
        '_atom_site.label_asym_id',
        '_atom_site.label_seq_id',
        '_atom_site.auth_asym_id',
        '_atom_site.auth_seq_id',
        '_atom_site.pdbx_PDB_ins_code',
        '_atom_site.Cartn_x',
        '_atom_site.Cartn_y',
        '_atom_site.Cartn_z',
        'ATOM 1 CA ALA A 1 A -5 ? 0 0 0',
        'ATOM 2 CA CYS A 2 A -2 ? 3.8 0 0',
        'ATOM 3 CA ASP A 3 A -1 ? 7.6 0 0',
        'ATOM 4 CA GLU B 1 B 101 ? 12 0 0',
        'ATOM 5 CA GLY B 2 B 101 A 15.8 0 0',
        '#',
      ].join('\n');
      const ctx = extractRfd4TemplateContext(cif);
      const verification = verifyConditioningAgainstTemplate(
        {
          contig: '5-5,A-5--1,B101-101A,5-5',
          motifAtoms: 'B101A:TIP',
        },
        ctx,
      );
      expect(verification.ok).toBe(true);
      expect(verification.coordinateBasis).toBe('auth');
      expect(verification.chainOffsets).toEqual({
        A: { firstAuthSeqId: -5, length: 3, hasInsertionCodes: false, hasNegativeAuthSeqId: true },
        B: { firstAuthSeqId: 101, length: 2, hasInsertionCodes: true, hasNegativeAuthSeqId: false },
      });
      expect(verification.resolvedResidues.map((r) => [r.templateIndex, `${r.authChainId}:${r.resNum}${r.insCode}`])).toEqual([
        [0, 'A:-5'],
        [1, 'A:-2'],
        [2, 'A:-1'],
        [3, 'B:101'],
        [4, 'B:101A'],
      ]);

      const compiledShift = compileConditionToRfd4(
        buildCanonicalConditionIntent({ contig: '5-5,A-5--1,B101-101A,5-5', motifAtoms: 'B101A:TIP' }),
        ctx,
      );
      expect(compiledShift.selectedSourceResidues?.map((r) => [r.outputIndex, r.templateIndex, `${r.authChainId}:${r.resNum}${r.insCode}`])).toEqual([
        [5, 0, 'A:-5'],
        [6, 1, 'A:-2'],
        [7, 2, 'A:-1'],
        [8, 3, 'B:101'],
        [9, 4, 'B:101A'],
      ]);

      // omitContig: true sets outputIndex === templateIndex cleanly including insertion codes
      const invFold = compileConditionToRfd4(
        buildCanonicalConditionIntent({ contig: 'B101A', motifSpan: 'B101A', motifAtoms: 'TIP' }),
        ctx,
        { omitContig: true },
      );
      expect(invFold.selectedSourceResidues?.map((r) => [r.outputIndex, r.templateIndex, r.insCode])).toEqual([
        [4, 4, 'A'],
      ]);

      // Invalid range inside verifyConditioningAgainstTemplate reports structured diagnostic error
      const badVer = verifyConditioningAgainstTemplate({ contig: 'A10-B20' }, ctx);
      expect(badVer.ok).toBe(false);
      expect(badVer.diagnostics.some((d) => d.code === 'conditioning-mismatched-range-chain')).toBe(true);
    });
  });

  describe('JSON-serializable BioValidationReport & Input Preview parity for M2 adapters', () => {
    it('returns JSON-serializable InferredArtifactProfile arrays in BioValidationReport and structured RuntimeInputVerificationResult', () => {
      const g = makeGraph(
        [
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: makeAllAtomPdb('A', 1, 6, true) } },
          { id: 'ab', adapterId: 'artios-backbone', params: { length: 80, motifContig: 'A1-4', includeLigand: true } },
        ],
        [{ fromNode: 'pdb', fromPort: 'structure', toNode: 'ab', toPort: 'structure' }],
      );
      const report = validateBioCapabilitiesReport(g);
      expect(Array.isArray(report.nodeProfiles.pdb.entities)).toBe(true);
      expect(Array.isArray(report.nodeProfiles.ab.entities)).toBe(true);
      const roundTripped = JSON.parse(JSON.stringify(report)) as typeof report;
      expect(roundTripped.nodeProfiles.ab.entities).toContain('protein');
      expect(roundTripped.nodeProfiles.ab.entities).toContain('ligand');
      expect(roundTripped.ok).toBe(true);
      expect(roundTripped.errorCount).toBe(0);

      const rtMissing = verifyRuntimeNodeInputs(
        { id: 'cg', adapterId: 'cg2all', params: {} },
        {},
      );
      expect(rtMissing.ok).toBe(false);
      expect(rtMissing.errors[0].code).toBe('backmapper-missing-structure');
    });

    it('compiles NodeInputPreview payloads for artios-backbone, artios-potts, proton-pottsmpnn, cg2all, and pulchra', () => {
      const holoPdb = makeAllAtomPdb('A', 1, 6, true);
      const caPdb = makeCaOnlyPdb('A', 6);
      const holoStruct = makeStructureArtifact('s-holo', holoPdb);
      const caStruct = makeStructureArtifact('s-ca', caPdb, { atomGranularity: 'ca-only', sourceModelId: 'genie3' });

      const g = makeGraph(
        [
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: holoPdb } },
          { id: 'g3', adapterId: 'genie3', params: { taskMode: 'unconditional', length: 6 } },
          { id: 'ab', adapterId: 'artios-backbone', params: { length: 90, motifContig: 'A1-4', includeLigand: true, precision: 'int8' } },
          { id: 'ap', adapterId: 'artios-potts', params: { mode: 'design', sampler: 'gibbs', fixedPositions: 'A1-2', cfgScale: 1.5, ligandCutoff: 6 } },
          { id: 'pm', adapterId: 'proton-pottsmpnn', params: { fixedPositions: 'A1', protonationCentres: 'A4=HIS-P' } },
          { id: 'cg', adapterId: 'cg2all', params: { variant: 'ca-fix', preserveLigands: true } },
          { id: 'pu', adapterId: 'pulchra', params: { reconstructSidechains: true } },
        ],
        [
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'ab', toPort: 'structure' },
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'ap', toPort: 'structure' },
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'pm', toPort: 'structure' },
          { fromNode: 'g3', fromPort: 'structure', toNode: 'cg', toPort: 'structure' },
          { fromNode: 'g3', fromPort: 'structure', toNode: 'pu', toPort: 'structure' },
        ],
      );

      const outputsByNode: Record<string, Record<string, CanonicalArtifact>> = {
        pdb: { structure: holoStruct },
        g3: { structure: caStruct },
      };

      const pAb = compileNodeInputPreview(g, 'ab', outputsByNode);
      expect(pAb.payload.format).toBe('rfd4-spec');
      expect(pAb.payload.compiledSummary.motifResidues).toBe(4);
      expect(pAb.entities.includedLigands).toContain('ATP');

      const pAp = compileNodeInputPreview(g, 'ap', outputsByNode);
      expect(pAp.payload.format).toBe('mpnn-masks');
      expect(pAp.budget.fixedResidues).toBe(2);
      expect(pAp.budget.designedResidues).toBe(4);
      expect(pAp.entities.includedLigands).toContain('ATP');

      const pPm = compileNodeInputPreview(g, 'pm', outputsByNode);
      expect(pPm.payload.format).toBe('mpnn-masks');
      expect(pPm.budget.fixedResidues).toBe(1);
      expect(pPm.issues.some((i) => i.code === 'mpnn-non-protein-stripped' && i.metadata?.category === 'backbone')).toBe(true);

      const pCg = compileNodeInputPreview(g, 'cg', outputsByNode);
      expect(pCg.payload.format).toBe('raw-input');
      expect(pCg.payload.compiledSummary.targetGranularity).toBe('all-atom');

      const pPu = compileNodeInputPreview(g, 'pu', outputsByNode);
      expect(pPu.payload.format).toBe('raw-input');
      expect(pPu.payload.compiledSummary.targetGranularity).toBe('all-atom');

      // Parity: artios-backbone handles chainless motifContig and flags motifCount > length
      const longChainBPdb = makeAllAtomPdb('B', 1, 35, false);
      const longStruct = makeStructureArtifact('s-b35', longChainBPdb);
      const gAbOverflow = makeGraph(
        [
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: longChainBPdb } },
          { id: 'ab', adapterId: 'artios-backbone', params: { length: 30, motifContig: '1-32' } },
        ],
        [{ fromNode: 'pdb', fromPort: 'structure', toNode: 'ab', toPort: 'structure' }],
      );
      const pAbOverflow = compileNodeInputPreview(gAbOverflow, 'ab', { pdb: { structure: longStruct } });
      expect(pAbOverflow.payload.compiledSummary.motifResidues).toBe(32);
      expect(pAbOverflow.issues.some((i) => i.code === 'artios-backbone-motif-exceeds-length')).toBe(true);
    });
  });

  describe('Gate 2 regression coverage', () => {
    it('detects backbone4 and Ca-only pdb-input, inline templatePdbText, and unset-atomGranularity x0 in BioEmu2 propagation and sets genie3 atomGranularity', () => {
      const bb4Pdb = makeBackbone4Pdb('A', 6);
      const allAtomPdb = makeAllAtomPdb('A', 1, 6, false);

      const gStaticBb4 = makeGraph(
        [
          { id: 'seq', adapterId: 'sequence-input', params: { sequence: 'AAAAAA' } },
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: bb4Pdb } },
          { id: 'g3', adapterId: 'genie3', params: { taskMode: 'unconditional', length: 6 } },
          { id: 'be', adapterId: 'localfold-af2', params: { model: 'bioemu2', bioemu2Mode: 'propagation' } },
        ],
        [
          { fromNode: 'seq', fromPort: 'sequences', toNode: 'be', toPort: 'sequences' },
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'be', toPort: 'template' },
        ],
      );
      const repBb4 = validateBioCapabilitiesReport(gStaticBb4);
      expect(repBb4.nodeProfiles.g3.atomGranularity).toBe('ca-only');
      expect(repBb4.issues.some((i) => i.code === 'bioemu2-propagation-not-all-atom')).toBe(true);

      // Minimal N/CA/C/O pdb-input into gnina dock+pocket must NOT false-positive gnina-backbone-only-receptor
      const gPdbGnina = makeGraph(
        [
          { id: 'pdb', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: bb4Pdb } },
          { id: 'gn', adapterId: 'gnina', params: { taskMode: 'dock', ligandCcd: 'BTN', pocketResidues: 'A1,A2,A3' } },
        ],
        [{ fromNode: 'pdb', fromPort: 'structure', toNode: 'gn', toPort: 'structure' }],
      );
      expect(validateBioCapabilities(gPdbGnina).some((i) => i.code === 'gnina-backbone-only-receptor')).toBe(false);

      // Inline templatePdbText with backbone4-only coordinates triggers Layer 1 & Layer 2
      const gInlineBb4 = makeGraph(
        [
          { id: 'seq', adapterId: 'sequence-input', params: { sequence: 'AAAAAA' } },
          {
            id: 'be',
            adapterId: 'localfold-af2',
            params: { model: 'bioemu2', bioemu2Mode: 'propagation', templatePdbText: bb4Pdb },
          },
        ],
        [{ fromNode: 'seq', fromPort: 'sequences', toNode: 'be', toPort: 'sequences' }],
      );
      expect(validateBioCapabilities(gInlineBb4).some((i) => i.code === 'bioemu2-propagation-not-all-atom')).toBe(true);

      const seqSet: SequenceSet = {
        kind: 'SequenceSet',
        id: 'seq-bb4',
        parentStructureId: 's1',
        sourceModelId: 'sequence-input',
        candidates: [{ id: 'c1', sequence: 'AAAAAA', sourceModelId: 'sequence-input', score: null, globalScore: null }],
      };
      const rtInlineBb4 = verifyRuntimeNodeInputs(
        {
          id: 'be',
          adapterId: 'localfold-af2',
          params: { model: 'bioemu2', bioemu2Mode: 'propagation', templatePdbText: bb4Pdb },
        },
        { sequences: seqSet },
      );
      expect(rtInlineBb4.ok).toBe(false);
      expect(rtInlineBb4.errors.some((e) => e.code === 'bioemu2-propagation-not-all-atom')).toBe(true);

      // Wired StructureArtifact with atomGranularity omitted still rejects backbone4/ca-only via pdbText coverage
      const unsetBb4Struct = makeStructureArtifact('s-bb4-unset', bb4Pdb);
      delete unsetBb4Struct.atomGranularity;
      const rtWiredUnset = verifyRuntimeNodeInputs(
        { id: 'be', adapterId: 'localfold-af2', params: { model: 'bioemu2', bioemu2Mode: 'propagation' } },
        { sequences: seqSet, template: unsetBb4Struct },
      );
      expect(rtWiredUnset.ok).toBe(false);
      expect(rtWiredUnset.errors.some((e) => e.code === 'bioemu2-propagation-not-all-atom')).toBe(true);

      // All-atom templatePdbText passes both Layer 1 and Layer 2
      const rtInlineAllAtom = verifyRuntimeNodeInputs(
        {
          id: 'be',
          adapterId: 'localfold-af2',
          params: { model: 'bioemu2', bioemu2Mode: 'propagation', templatePdbText: allAtomPdb },
        },
        { sequences: seqSet },
      );
      expect(rtInlineAllAtom.ok).toBe(true);
    });

    it('preserves colon delimiter for digit-leading multi-char chains (1A), verifies fixedPositions, and matches auth space on omitContig: true', () => {
      const digitChainCif = [
        'data_digit_chain',
        'loop_',
        '_atom_site.group_PDB',
        '_atom_site.id',
        '_atom_site.label_atom_id',
        '_atom_site.label_comp_id',
        '_atom_site.label_asym_id',
        '_atom_site.label_seq_id',
        '_atom_site.auth_asym_id',
        '_atom_site.auth_seq_id',
        '_atom_site.pdbx_PDB_ins_code',
        '_atom_site.Cartn_x',
        '_atom_site.Cartn_y',
        '_atom_site.Cartn_z',
        'ATOM 1 CA ALA 1A 1 1A 101 ? 0 0 0',
        'ATOM 2 CA CYS 1A 2 1A 102 ? 3.8 0 0',
        'ATOM 3 CA ASP 1A 3 1A 103 ? 7.6 0 0',
        'ATOM 4 CA GLU B 1 B 201 ? 12 0 0',
        '#',
      ].join('\n');
      const ctx = extractRfd4TemplateContext(digitChainCif);
      expect(ctx.remapContig('5-5,1A:101-103,5-5')).toBe('5-5,1A:1-3,5-5');
      expect(ctx.remapResidueList(['1A:101-102'])).toEqual(['1A:1-2']);
      expect(ctx.synthesizeBinderContig('1A', 50)).toBe('1A:1-3,/0,50-50');

      // omitContig: true matches auth_seq_id even without insertion codes (B:201 -> templateIndex 3)
      const omitAuth = compileConditionToRfd4(
        buildCanonicalConditionIntent({ contig: 'B201', motifSpan: 'B201' }),
        ctx,
        { omitContig: true },
      );
      expect(omitAuth.selectedSourceResidues?.map((r) => [r.outputIndex, r.templateIndex, r.resNum])).toEqual([
        [3, 3, 201],
      ]);

      // verifyConditioningAgainstTemplate validates fixedPositions against template chains/residues
      const fpOk = verifyConditioningAgainstTemplate({ fixedPositions: '1A:101-102, B' }, ctx);
      expect(fpOk.ok).toBe(true);
      expect(fpOk.resolvedResidues.map((r) => `${r.authChainId}:${r.resNum}`)).toEqual([
        '1A:101',
        '1A:102',
        'B:201',
      ]);

      const fpBadRes = verifyConditioningAgainstTemplate({ fixedPositions: '1A:999' }, ctx);
      expect(fpBadRes.ok).toBe(false);
      expect(fpBadRes.diagnostics.some((d) => d.code === 'conditioning-unmatched-selector')).toBe(true);

      const fpBadChain = verifyConditioningAgainstTemplate({ fixedPositions: 'Z' }, ctx);
      expect(fpBadChain.ok).toBe(false);
      expect(fpBadChain.diagnostics.some((d) => d.code === 'conditioning-unmatched-selector')).toBe(true);
    });
  });
});
