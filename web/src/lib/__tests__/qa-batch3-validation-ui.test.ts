import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { validateBioCapabilities } from '../engine/bio-capabilities';
import { filterCatalogCategories } from '../engine/catalog';
import { resolveLocalFoldEffectiveConfig } from '../engine/conditioning';
import {
  NUMERIC_SPECS,
  commitNumericDraft,
  resolveEntryChainPolymerKinds,
  sanitizeNumericDraft,
  validateContigSyntax,
  validateHoloLigandCcdCodes,
  validateHoloNucleicSequences,
  validateNodeParams,
  validateNumericDraft,
  validateRfd3HotspotsSyntax,
} from '../engine/param-validation';
import {
  mutateResidueInRaw,
  parseMutationCommand,
  parseSequenceEntries,
} from '../engine/sequence-editor';
import { parseSmilesInput, validateSmilesSyntax } from '../plugins/admet-ai/helpers';
import { AIMNET2_DEFAULT_SDF } from '../plugins/aimnet2/helpers';
import { resolveStructureArtifactUnit } from '../ui/node-display-helpers';
import type { WorkflowGraph } from '../engine/types';

const UI_DIR = resolve(__dirname, '../ui');

describe('QA Batch 3 (Wave B1) — Validation, Inputs & Catalog (13 Bugs)', () => {
  describe('D04: GNINA wired Molecule Input on apo receptors + format/frame guards', () => {
    it('allows apo Dock Ligand when a valid organic Molecule Input + Pocket Box Residues are provided', () => {
      const graph: WorkflowGraph = {
        id: 'd04-apo-dock-ok',
        name: 'Apo Dock Wired STI',
        nodes: [
          { id: 'pdb', adapterId: 'pdb-input', label: 'Apo Demo', params: { mode: 'demo-bundle' } },
          { id: 'mol', adapterId: 'molecule-input', label: 'Imatinib', params: { mode: 'ccd', ccdCode: 'STI' } },
          {
            id: 'gnina',
            adapterId: 'gnina',
            label: 'GNINA 1.3',
            params: { taskMode: 'dock', pocketResidues: 'A1-5' },
          },
        ],
        edges: [
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'gnina', toPort: 'structure' },
          { fromNode: 'mol', fromPort: 'ligands', toNode: 'gnina', toPort: 'ligands' },
        ],
      };

      const issues = validateBioCapabilities(graph);
      expect(issues.filter((i) => i.severity === 'error')).toEqual([]);
      expect(issues.some((i) => i.code === 'gnina-no-organic-ligand')).toBe(false);
    });

    it('requires pocket residues when docking a wired ligand into an apo receptor', () => {
      const graph: WorkflowGraph = {
        id: 'd04-apo-dock-no-pocket',
        name: 'Apo Dock Missing Pocket',
        nodes: [
          { id: 'pdb', adapterId: 'pdb-input', label: 'Apo Demo', params: { mode: 'demo-bundle' } },
          { id: 'mol', adapterId: 'molecule-input', label: 'Imatinib', params: { mode: 'ccd', ccdCode: 'STI' } },
          { id: 'gnina', adapterId: 'gnina', label: 'GNINA 1.3', params: { taskMode: 'dock', pocketResidues: '' } },
        ],
        edges: [
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'gnina', toPort: 'structure' },
          { fromNode: 'mol', fromPort: 'ligands', toNode: 'gnina', toPort: 'ligands' },
        ],
      };

      const issues = validateBioCapabilities(graph);
      expect(issues.some((i) => i.code === 'gnina-dock-missing-pocket' && i.severity === 'error')).toBe(true);
      expect(issues.some((i) => i.code === 'gnina-no-organic-ligand')).toBe(false);
    });

    it('rejects SMILES-only and inorganic ion CCD Molecule Inputs wired into GNINA', () => {
      const smilesGraph: WorkflowGraph = {
        id: 'd04-smiles-gate',
        name: 'GNINA SMILES Gate',
        nodes: [
          { id: 'pdb', adapterId: 'pdb-input', label: 'Apo Demo', params: { mode: 'demo-bundle' } },
          { id: 'mol', adapterId: 'molecule-input', label: 'Aspirin SMILES', params: { mode: 'smiles', smiles: 'CC(=O)Oc1ccccc1C(=O)O' } },
          { id: 'gnina', adapterId: 'gnina', label: 'GNINA 1.3', params: { taskMode: 'dock', pocketResidues: 'A1-5' } },
        ],
        edges: [
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'gnina', toPort: 'structure' },
          { fromNode: 'mol', fromPort: 'ligands', toNode: 'gnina', toPort: 'ligands' },
        ],
      };
      expect(
        validateBioCapabilities(smilesGraph).some(
          (i) => i.code === 'gnina-smiles-only-ligands' && i.severity === 'error',
        ),
      ).toBe(true);

      for (const ion of ['MG', 'ZN', 'CA', 'NA', 'CL', 'FE', 'SO4', 'PO4', 'HOH']) {
        const ionGraph: WorkflowGraph = {
          id: `d04-ion-${ion}`,
          name: `GNINA Ion ${ion}`,
          nodes: [
            { id: 'pdb', adapterId: 'pdb-input', label: 'Apo Demo', params: { mode: 'demo-bundle' } },
            { id: 'mol', adapterId: 'molecule-input', label: ion, params: { mode: 'ccd', ccdCode: ion } },
            { id: 'gnina', adapterId: 'gnina', label: 'GNINA 1.3', params: { taskMode: 'dock', pocketResidues: 'A1-5' } },
          ],
          edges: [
            { fromNode: 'pdb', fromPort: 'structure', toNode: 'gnina', toPort: 'structure' },
            { fromNode: 'mol', fromPort: 'ligands', toNode: 'gnina', toPort: 'ligands' },
          ],
        };
        expect(
          validateBioCapabilities(ionGraph).some(
            (i) => i.code === 'gnina-non-organic-wired-ligand' && i.severity === 'error',
          ),
          `Expected ${ion} to be rejected`,
        ).toBe(true);
      }
    });

    it('warns early when undocked CCD Molecule Input is wired into Score Pose, without blocking docked SDFs', () => {
      const ccdScoreGraph: WorkflowGraph = {
        id: 'd04-ccd-score',
        name: 'CCD into Score Pose',
        nodes: [
          { id: 'pdb', adapterId: 'pdb-input', label: 'Apo Demo', params: { mode: 'demo-bundle' } },
          { id: 'mol', adapterId: 'molecule-input', label: 'Imatinib', params: { mode: 'ccd', ccdCode: 'STI' } },
          { id: 'gnina', adapterId: 'gnina', label: 'GNINA 1.3', params: { taskMode: 'score' } },
        ],
        edges: [
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'gnina', toPort: 'structure' },
          { fromNode: 'mol', fromPort: 'ligands', toNode: 'gnina', toPort: 'ligands' },
        ],
      };
      const ccdIssues = validateBioCapabilities(ccdScoreGraph);
      const warn = ccdIssues.find((i) => i.code === 'gnina-undocked-ccd-score-pose');
      expect(warn).toBeDefined();
      expect(warn!.severity).toBe('warning');
      expect(warn!.fix?.paramsPatch).toEqual({ taskMode: 'dock' });

      const sdfScoreGraph: WorkflowGraph = {
        id: 'd04-sdf-score',
        name: 'Docked SDF into Score Pose',
        nodes: [
          { id: 'pdb', adapterId: 'pdb-input', label: 'Apo Demo', params: { mode: 'demo-bundle' } },
          { id: 'mol', adapterId: 'molecule-input', label: 'Docked Pose', params: { mode: 'sdf-xyz', molText: AIMNET2_DEFAULT_SDF } },
          { id: 'gnina', adapterId: 'gnina', label: 'GNINA 1.3', params: { taskMode: 'score' } },
        ],
        edges: [
          { fromNode: 'pdb', fromPort: 'structure', toNode: 'gnina', toPort: 'structure' },
          { fromNode: 'mol', fromPort: 'ligands', toNode: 'gnina', toPort: 'ligands' },
        ],
      };
      const sdfIssues = validateBioCapabilities(sdfScoreGraph);
      expect(sdfIssues.filter((i) => i.severity === 'error')).toEqual([]);
      expect(sdfIssues.some((i) => i.code === 'gnina-undocked-ccd-score-pose')).toBe(false);
    });
  });

  describe('V01: Boltz-2 / AF3 Holo raw DNA, RNA, and Ligand CCD validation', () => {
    it('rejects illegal characters and wrong nucleic bases without silent stripping', () => {
      const badDna = validateHoloNucleicSequences('UUUU123!@#', 'dna');
      expect(badDna.valid).toBe(false);
      expect(badDna.illegalChars).toContain('U');
      expect(badDna.error).toMatch(/uracil/i);

      const badRna = validateHoloNucleicSequences('TTTT123!@#', 'rna');
      expect(badRna.valid).toBe(false);
      expect(badRna.illegalChars).toContain('T');
      expect(badRna.error).toMatch(/thymine/i);

      const badCcd = validateHoloLigandCcdCodes('XXXXX, !!!');
      expect(badCcd.valid).toBe(false);
      expect(badCcd.invalidTokens).toEqual(['!!!']);

      const tooLongCcd = validateHoloLigandCcdCodes('ATP, ABCDEF');
      expect(tooLongCcd.valid).toBe(false);
      expect(tooLongCcd.invalidTokens).toEqual(['ABCDEF']);

      const onlySepCcd = validateHoloLigandCcdCodes(',,, ; ');
      expect(onlySepCcd.valid).toBe(false);

      // Valid inputs pass cleanly
      expect(validateHoloNucleicSequences('ACGTN:TGCAN', 'dna')).toMatchObject({
        valid: true,
        sequences: ['ACGTN', 'TGCAN'],
      });
      expect(validateHoloNucleicSequences('ACGUN, GCUU', 'rna')).toMatchObject({
        valid: true,
        sequences: ['ACGUN', 'GCUU'],
      });
      expect(validateHoloLigandCcdCodes('ATP, STI, HEM, MG, 5GP')).toMatchObject({
        valid: true,
        codes: ['ATP', 'STI', 'HEM', 'MG', '5GP'],
      });
    });

    it('blocks Run in bio-capabilities and validateNodeParams instead of shifting register', () => {
      const cfg = resolveLocalFoldEffectiveConfig({
        modelKey: 'boltz2',
        params: { dnaSequences: 'UUUU123!@#', ligandCcdCodes: 'XXXXX, !!!' },
      });
      expect(cfg.dnaSeqs).toEqual(['UUUU123!@#']);
      expect(cfg.ligandCcdCodes).toEqual(['XXXXX', '!!!']);

      const badGraph: WorkflowGraph = {
        id: 'v01-boltz2-bad',
        name: 'Boltz-2 Bad Holo',
        nodes: [
          { id: 'seq', adapterId: 'sequence-input', label: 'Seq', params: { sequence: 'MKTAYIAKQRQISFVK' } },
          {
            id: 'fold',
            adapterId: 'localfold-af2',
            label: 'Boltz-2',
            params: {
              model: 'boltz2',
              dnaSequences: 'UUUU123!@#',
              rnaSequences: 'ACGT99',
              ligandCcdCodes: 'XXXXX, !!!',
            },
          },
        ],
        edges: [{ fromNode: 'seq', fromPort: 'sequences', toNode: 'fold', toPort: 'sequences' }],
      };

      const issues = validateBioCapabilities(badGraph);
      expect(issues.some((i) => i.code === 'localfold-invalid-ligand-ccd' && i.severity === 'error')).toBe(true);
      expect(issues.some((i) => i.code === 'localfold-invalid-dna-sequence' && i.severity === 'error')).toBe(true);
      expect(issues.some((i) => i.code === 'localfold-invalid-rna-sequence' && i.severity === 'error')).toBe(true);

      const paramErrs = validateNodeParams(badGraph.nodes[1]);
      expect(paramErrs.length).toBeGreaterThanOrEqual(3);
    });
  });

  describe('V02 & V10 (placeholder): Per-chain polymer kind in SequenceEditor', () => {
    it('resolves per-chain polymer kinds for RNA:DNA and Protein:RNA mixed complexes', () => {
      const rnaDnaEntries = parseSequenceEntries('NACGNUACGUN:NACGNTACGTN');
      expect(resolveEntryChainPolymerKinds(rnaDnaEntries[0].residues, 'auto')).toEqual(['rna', 'dna']);

      const protRnaEntries = parseSequenceEntries('MKTAYIAKQRQISFV:NACGNUACGUN');
      expect(resolveEntryChainPolymerKinds(protRnaEntries[0].residues, 'auto')).toEqual(['protein', 'rna']);

      // AA mutation command `1W` is rejected on RNA chain 0, while valid RNA mutation `1G` succeeds
      const badCmd = parseMutationCommand('1W', 'rna');
      expect(badCmd.kind).toBe('error');
      expect(mutateResidueInRaw('NACGNUACGUN:NACGNTACGTN', 0, 1, 'W', 'rna')).toBeNull();
      expect(mutateResidueInRaw('NACGNUACGUN:NACGNTACGTN', 0, 1, 'G', 'rna')).toBe('GACGNUACGUN:NACGNTACGTN');
    });

    it('wires per-chain resolution and polymer-aware placeholder into SequenceEditor.svelte', () => {
      const src = readFileSync(resolve(UI_DIR, 'SequenceEditor.svelte'), 'utf8');
      expect(src).toContain('resolveEntryChainPolymerKinds');
      expect(src).toContain('polymerKindForCell');
      expect(src).toContain('Mutate or jump (e.g. U5C)');
      expect(src).toContain('Mutate or jump (e.g. T5C)');
      expect(src).toContain('Mutate or jump (e.g. Y45L)');
    });
  });

  describe('U01: BlockCatalogPopover viewport clamping & sticky search', () => {
    it('clamps max-height to availableSpace - 12 and uses actual height threshold instead of 310px', () => {
      const src = readFileSync(resolve(UI_DIR, 'BlockCatalogPopover.svelte'), 'utf8');
      expect(src).toContain('Math.max(200, Math.floor(availableSpace - 12))');
      expect(src).toContain('max-height: {mainMaxHeight}px;');
      expect(src).toContain('position: sticky;');
      expect(src).not.toContain('spaceAbove >= 310');
    });
  });

  describe('U02: + Add Block search puts IDPFold2, AIMNet2, and AlphaFold 3 at the top', () => {
    it('filters directly to IDPFold2, AIMNet2, and AlphaFold 3 instead of showing unfiltered categories', () => {
      const idpRes = filterCatalogCategories('IDPFold2');
      expect(idpRes[0].category.id).toBe('prediction');
      expect(idpRes[0].hasNarrowedSubMatch).toBe(true);
      expect(idpRes[0].matchingSubItems.map((s) => s.key)).toEqual(['idpfold2']);

      const aimRes = filterCatalogCategories('AIMNet2');
      expect(aimRes[0].category.id).toBe('property-prediction');
      expect(aimRes[0].hasNarrowedSubMatch).toBe(true);
      expect(aimRes[0].matchingSubItems.map((s) => s.key)).toEqual(['aimnet2']);

      const af3Space = filterCatalogCategories('AlphaFold 3');
      expect(af3Space[0].category.id).toBe('prediction');
      expect(af3Space[0].hasNarrowedSubMatch).toBe(true);
      expect(af3Space[0].matchingSubItems[0].key).toBe('af3');

      const af3Compact = filterCatalogCategories('alphafold3');
      expect(af3Compact[0].category.id).toBe('prediction');
      expect(af3Compact[0].matchingSubItems.map((s) => s.key)).toEqual(['af3']);

      // Pure category searches still show all sub-items unfiltered
      const catPred = filterCatalogCategories('structure prediction');
      expect(catPred[0].category.id).toBe('prediction');
      expect(catPred[0].hasNarrowedSubMatch).toBe(false);

      const catProp = filterCatalogCategories('property prediction');
      expect(catProp[0].category.id).toBe('property-prediction');
      expect(catProp[0].hasNarrowedSubMatch).toBe(false);
    });
  });

  describe('U03: Protein+RNA/DNA complexes with equal chain counts (9RVP) display res, not nt', () => {
    it('returns res for 9RVP (1 protein chain + 1 RNA chain), aa for protein-only, and nt for nucleic-only', () => {
      // 9RVP parsed with default protein-only chainCount=1 and rnaChains=['B']
      expect(
        resolveStructureArtifactUnit({
          diagnostics: {
            chainCount: 1,
            chainLengths: [123],
            hasLigands: false,
            ligandNames: [],
            hasNucleicAcids: true,
            nucleicAcidChains: ['B'],
            rnaChains: ['B'],
          },
        }),
      ).toBe('res');

      // Same with explicit protein chainIds
      expect(
        resolveStructureArtifactUnit({
          chainIds: ['A', 'A', 'A'],
          diagnostics: {
            chainCount: 1,
            chainLengths: [123],
            hasLigands: false,
            ligandNames: [],
            hasNucleicAcids: true,
            nucleicAcidChains: ['B'],
            rnaChains: ['B'],
          },
        }),
      ).toBe('res');

      // Protein-only stays 'aa'
      expect(
        resolveStructureArtifactUnit({
          diagnostics: {
            chainCount: 1,
            chainLengths: [53],
            hasLigands: false,
            ligandNames: [],
            hasNucleicAcids: false,
            nucleicAcidChains: [],
          },
        }),
      ).toBe('aa');

      // Pure nucleic (0 protein chains/residues) returns 'nt'
      expect(
        resolveStructureArtifactUnit({
          diagnostics: {
            chainCount: 0,
            chainLengths: [],
            hasLigands: false,
            ligandNames: [],
            hasNucleicAcids: true,
            nucleicAcidChains: ['A'],
            rnaChains: ['A'],
          },
        }),
      ).toBe('nt');

      // Mixed RNA+DNA with no protein returns 'nt'
      expect(
        resolveStructureArtifactUnit({
          polymerType: 'mixed',
          chainKinds: { A: 'rna', B: 'dna' },
        }),
      ).toBe('nt');
    });
  });

  describe('U16: Clearing Ligand CCD codes keeps Holo accordion open', () => {
    it('uses user-controlled bind:open={holoDetailsOpen} instead of reactive open={lfHasHoloContext}', () => {
      const src = readFileSync(resolve(UI_DIR, 'inspector/LocalFoldWidget.svelte'), 'utf8');
      expect(src).toContain('bind:open={holoDetailsOpen}');
      expect(src).not.toContain('open={lfHasHoloContext}');
    });
  });

  describe('V03: Malformed custom .a3m validation in pre-run check and LocalFoldWidget', () => {
    it('flags missing FASTA header, invalid residues, and query mismatch pre-run while accepting valid .a3m', () => {
      const makeGraph = (msaA3mText: string): WorkflowGraph => ({
        id: 'v03-a3m',
        name: 'A3M Test',
        nodes: [
          { id: 'seq', adapterId: 'sequence-input', label: 'Seq', params: { sequence: 'MKTAYIAKQRQISFVK' } },
          {
            id: 'fold',
            adapterId: 'localfold-af2',
            label: 'Boltz-2',
            params: { model: 'boltz2', msaMode: 'a3m', msaA3mText },
          },
        ],
        edges: [{ fromNode: 'seq', fromPort: 'sequences', toNode: 'fold', toPort: 'sequences' }],
      });

      // Missing FASTA header
      expect(
        validateBioCapabilities(makeGraph('MKTAYIAKQRQISFVK')).some(
          (i) => i.code === 'localfold-invalid-a3m' && i.severity === 'error',
        ),
      ).toBe(true);

      // Illegal characters
      expect(
        validateBioCapabilities(makeGraph('>query\nMKT123!@#')).some(
          (i) => i.code === 'localfold-invalid-a3m' && i.severity === 'error',
        ),
      ).toBe(true);

      // Query sequence mismatch
      expect(
        validateBioCapabilities(makeGraph('>query\nACDEFGHIKLMNPQRS\n>hit1\nACDEFGHIKLMNPQRS\n')).some(
          (i) => i.code === 'localfold-invalid-a3m' && i.severity === 'error',
        ),
      ).toBe(true);

      // Valid A3M matching upstream sequence
      expect(
        validateBioCapabilities(makeGraph('>query\nMKTAYIAKQRQISFVK\n>hit1\nMKTAYIAKQRQISFVR\n')).some(
          (i) => i.code === 'localfold-invalid-a3m',
        ),
      ).toBe(false);

      // LocalFoldWidget uses real parser
      const widgetSrc = readFileSync(resolve(UI_DIR, 'inspector/LocalFoldWidget.svelte'), 'utf8');
      expect(widgetSrc).toContain('validateAndParseA3mText');
      expect(widgetSrc).not.toContain('parseA3mSequenceSummary');
    });
  });

  describe('V04: Malformed RFdiffusion & RFD3 contigs and RFD3 hotspots validation', () => {
    it('validates contig syntax and numeric ranges cleanly', () => {
      for (const bad of ['garbage', 'A50-10', '0-0', '0', '50-10', '/0', 'A10-20//30-40']) {
        expect(validateContigSyntax(bad, 'rfdiffusion').valid, `RFdiffusion should reject "${bad}"`).toBe(false);
        expect(validateContigSyntax(bad, 'rfd3').valid, `RFD3 should reject "${bad}"`).toBe(false);
      }
      for (const ok of ['10-20/A1-15/10-20', 'A1-50/0 50-100', '50-100', 'A10-20/30-50']) {
        expect(validateContigSyntax(ok, 'rfdiffusion').valid, `RFdiffusion should accept "${ok}"`).toBe(true);
      }
      for (const ok of ['25,A16-35,25', '64,/0,A1-40', '25-25,A16-35,25-25', 'A1-40/0 60-80']) {
        expect(validateContigSyntax(ok, 'rfd3').valid, `RFD3 should accept "${ok}"`).toBe(true);
      }

      expect(validateRfd3HotspotsSyntax('garbage!!!').valid).toBe(false);
      expect(validateRfd3HotspotsSyntax('123').valid).toBe(false);
      expect(validateRfd3HotspotsSyntax('A50-10').valid).toBe(false);
      expect(validateRfd3HotspotsSyntax('A54, A56, A66').valid).toBe(true);
    });

    it('cross-checks RFdiffusion contigs and RFD3 hotspots against connected upstream PDB chains/ranges', () => {
      const rfdBadGraph: WorkflowGraph = {
        id: 'v04-rfd-bad',
        name: 'RFdiffusion Bad Contig',
        nodes: [
          { id: 'pdb', adapterId: 'pdb-input', label: 'Demo 53aa', params: { mode: 'demo-bundle' } },
          { id: 'rfd', adapterId: 'rfdiffusion', label: 'RFdiffusion', params: { taskMode: 'motif', contig: 'A50-10' } },
        ],
        edges: [{ fromNode: 'pdb', fromPort: 'structure', toNode: 'rfd', toPort: 'structure' }],
      };
      expect(
        validateBioCapabilities(rfdBadGraph).some(
          (i) => i.code === 'rfdiffusion-invalid-contig' && i.severity === 'error',
        ),
      ).toBe(true);

      const rfd3HotBadGraph: WorkflowGraph = {
        id: 'v04-rfd3-hot-bad',
        name: 'RFD3 Bad Hotspots',
        nodes: [
          { id: 'pdb', adapterId: 'pdb-input', label: 'Demo 53aa', params: { mode: 'demo-bundle' } },
          { id: 'rfd3', adapterId: 'rfd3', label: 'RFD3', params: { mode: 'binder', hotspots: 'Z999' } },
        ],
        edges: [{ fromNode: 'pdb', fromPort: 'structure', toNode: 'rfd3', toPort: 'structure' }],
      };
      expect(
        validateBioCapabilities(rfd3HotBadGraph).some(
          (i) => i.code === 'rfd3-hotspot-out-of-range' && i.severity === 'error',
        ),
      ).toBe(true);

      const rfd3HotGarbage: WorkflowGraph = {
        ...rfd3HotBadGraph,
        nodes: [
          rfd3HotBadGraph.nodes[0],
          { id: 'rfd3', adapterId: 'rfd3', label: 'RFD3', params: { mode: 'binder', hotspots: 'garbage!!!' } },
        ],
      };
      expect(
        validateBioCapabilities(rfd3HotGarbage).some(
          (i) => i.code === 'rfd3-invalid-hotspots' && i.severity === 'error',
        ),
      ).toBe(true);

      const rfd3Valid: WorkflowGraph = {
        ...rfd3HotBadGraph,
        nodes: [
          rfd3HotBadGraph.nodes[0],
          { id: 'rfd3', adapterId: 'rfd3', label: 'RFD3', params: { mode: 'binder', hotspots: 'A10, A20' } },
        ],
      };
      expect(
        validateBioCapabilities(rfd3Valid).filter(
          (i) => i.code.startsWith('rfd3-invalid-') || i.code.endsWith('-out-of-range'),
        ),
      ).toEqual([]);
    });
  });

  describe('V05: SMILES syntax validator, AIMNet2 element/H guards, and SchemaParamFields inline errors', () => {
    it('accepts valid drug/salt/chiral SMILES and rejects malformed SMILES', () => {
      const validSmiles = [
        'CC(=O)Oc1ccccc1C(=O)O', // Aspirin
        'CN1C=NC2=C1C(=O)N(C)C(=O)N2C', // Caffeine
        'Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1', // Imatinib
        '[NH4+]',
        '[O-]C(=O)C',
        'C/C=C/C',
        'c1ccccc1',
        'N[C@@H](C)C(=O)O',
        'CC(=O)[O-].[Na+]',
        'C%10CCCCC%10',
      ];
      for (const smi of validSmiles) {
        expect(validateSmilesSyntax(smi), `Expected valid SMILES: ${smi}`).toBeNull();
      }

      const invalidSmiles = ['not_a_smiles', 'C((C', 'C)C', 'C1CC', '[Fake]', '[]', '12345', 'C='];
      for (const smi of invalidSmiles) {
        expect(validateSmilesSyntax(smi), `Expected invalid SMILES: ${smi}`).not.toBeNull();
        expect(() => parseSmilesInput(smi)).toThrow();
      }
    });

    it('flags invalid SMILES on ADMET-AI and unsupported elements / missing H on AIMNet2', () => {
      const badAdmetGraph: WorkflowGraph = {
        id: 'v05-bad-admet',
        name: 'Bad SMILES ADMET',
        nodes: [{ id: 'admet', adapterId: 'admet-ai', label: 'ADMET-AI', params: { smiles: 'not_a_smiles' } }],
        edges: [],
      };
      expect(
        validateBioCapabilities(badAdmetGraph).some((i) => i.code === 'invalid-smiles' && i.severity === 'error'),
      ).toBe(true);

      const mgAimGraph: WorkflowGraph = {
        id: 'v05-mg-aimnet2',
        name: 'MG into AIMNet2',
        nodes: [
          { id: 'mol', adapterId: 'molecule-input', label: 'Magnesium', params: { mode: 'ccd', ccdCode: 'MG' } },
          { id: 'am2', adapterId: 'aimnet2', label: 'AIMNet2', params: {} },
        ],
        edges: [{ fromNode: 'mol', fromPort: 'ligands', toNode: 'am2', toPort: 'ligands' }],
      };
      expect(
        validateBioCapabilities(mgAimGraph).some(
          (i) => i.code === 'aimnet2-unsupported-element' && i.severity === 'error',
        ),
      ).toBe(true);

      const heavyOnlyXyz = '2\nno hydrogens\nC 0.0 0.0 0.0\nO 1.2 0.0 0.0\n';
      const noHAimGraph: WorkflowGraph = {
        id: 'v05-noh-aimnet2',
        name: 'No-H AIMNet2',
        nodes: [{ id: 'am2', adapterId: 'aimnet2', label: 'AIMNet2', params: { molText: heavyOnlyXyz } }],
        edges: [],
      };
      expect(
        validateBioCapabilities(noHAimGraph).some(
          (i) => i.code === 'aimnet2-missing-hydrogens' && i.severity === 'warning',
        ),
      ).toBe(true);

      const feXyz = '2\niron\nFe 0.0 0.0 0.0\nH 1.5 0.0 0.0\n';
      const feAimGraph: WorkflowGraph = {
        id: 'v05-fe-aimnet2',
        name: 'Fe AIMNet2',
        nodes: [{ id: 'am2', adapterId: 'aimnet2', label: 'AIMNet2', params: { molText: feXyz } }],
        edges: [],
      };
      expect(
        validateBioCapabilities(feAimGraph).some(
          (i) => i.code === 'aimnet2-unsupported-element' && i.severity === 'error',
        ),
      ).toBe(true);

      // SchemaParamFields renders inline crossValidate / CCD / SMILES errors
      const schemaSrc = readFileSync(resolve(UI_DIR, 'SchemaParamFields.svelte'), 'utf8');
      expect(schemaSrc).toContain('crossValidateErrors');
      expect(schemaSrc).toContain('resolveFieldInlineError');
      expect(schemaSrc).toContain("field.key === 'ccdCode'");
    });
  });

  describe('V09: Empty node label "" falls back cleanly in AIMNet2 / ADMET-AI / GNINA error banners', () => {
    it('never renders empty quotes "" when upstream Molecule Input has an empty label', () => {
      const aimGraph: WorkflowGraph = {
        id: 'v09-aimnet2',
        name: 'Empty Label AIMNet2',
        nodes: [
          { id: 'mol_1', adapterId: 'molecule-input', label: '', params: { mode: 'smiles', smiles: 'CCO' } },
          { id: 'am2', adapterId: 'aimnet2', label: '', params: {} },
        ],
        edges: [{ fromNode: 'mol_1', fromPort: 'ligands', toNode: 'am2', toPort: 'ligands' }],
      };
      const aimIssue = validateBioCapabilities(aimGraph).find((i) => i.code === 'aimnet2-smiles-only-ligands');
      expect(aimIssue).toBeDefined();
      expect(aimIssue!.message).not.toContain('""');
      expect(aimIssue!.message).toContain('Molecule Input');

      const admetGraph: WorkflowGraph = {
        id: 'v09-admet',
        name: 'Empty Label ADMET',
        nodes: [
          { id: 'mol_2', adapterId: 'molecule-input', label: '   ', params: { mode: 'sdf-xyz', molText: AIMNET2_DEFAULT_SDF } },
          { id: 'admet', adapterId: 'admet-ai', label: '', params: {} },
        ],
        edges: [{ fromNode: 'mol_2', fromPort: 'ligands', toNode: 'admet', toPort: 'ligands' }],
      };
      const admetIssue = validateBioCapabilities(admetGraph).find((i) => i.code === 'admet-missing-smiles');
      expect(admetIssue).toBeDefined();
      expect(admetIssue!.message).not.toContain('""');
      expect(admetIssue!.message).toContain('Molecule Input');
    });
  });

  describe('V10: NumericInput sanitization (-5 / 1.5) & NodeInspector stale + Keep chip', () => {
    it('preserves minus and decimal during draft editing and validates/clamps cleanly without mangling digits', () => {
      const intSpec = NUMERIC_SPECS['rfd4-proteina'].numDesigns; // min: 1, max: 8, integer: true
      expect(sanitizeNumericDraft('-5', true)).toBe('-5');
      expect(sanitizeNumericDraft('1.5', true)).toBe('1.5');
      expect(sanitizeNumericDraft('-5', false)).toBe('-5');

      const negFeedback = validateNumericDraft('-5', intSpec);
      expect(negFeedback.status).toBe('error');
      expect(negFeedback.message).toMatch(/Min 1/);

      const decFeedback = validateNumericDraft('1.5', intSpec);
      expect(decFeedback.status).toBe('error');
      expect(decFeedback.message).toMatch(/Whole number required/);

      expect(commitNumericDraft('-5', intSpec, 4)).toBe(1);
      expect(commitNumericDraft('1.5', intSpec, 4)).toBe(2);
      expect(commitNumericDraft('-', intSpec, 4)).toBe(4);
    });

    it('guards NodeInspector + Keep chip against errored or 0-atom crops', () => {
      const src = readFileSync(resolve(UI_DIR, 'NodeInspector.svelte'), 'utf8');
      expect(src).toContain('cropRawAllAtomStructure');
      expect(src).toContain('cropped.keptAtomLines <= 0');
      expect(src).toContain("nodeState?.status === 'error'");
    });
  });

  describe('U15: WorkflowPlannerBar prompt chips clear zoom controls and scroll with fade mask', () => {
    it('offsets chip row width clear of .svelte-flow__controls and applies edge fade mask', () => {
      const src = readFileSync(resolve(UI_DIR, 'WorkflowPlannerBar.svelte'), 'utf8');
      expect(src).toContain('calc(100vw - 128px)');
      expect(src).toContain('mask-image: linear-gradient');
      expect(src).toContain('chipCanScrollRight');
    });
  });
});
