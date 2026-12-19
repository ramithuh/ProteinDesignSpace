import { describe, expect, it, vi } from 'vitest';
import {
  parseMmcifBackbone,
  parsePdbBackbone,
  parsePolymerBackbone,
  parseStructureText,
} from '$lib/protein-ops/pdb';
import { computeGeometryStats, computeRnaTmD0, kabschAlign } from '$lib/protein-ops/kabsch';
import { validateNodeParams, validateSequenceText } from '$lib/engine/param-validation';
import { materializeSequenceInputNode } from '$lib/plugins/sequence-input/cpu-runner';
import { runPdbInputCpu } from '$lib/plugins/pdb-input/cpu-runner';
import {
  createMsaSearchCache,
  parseCandidatePolymerChains,
  prepareAf3AlignmentForBatch,
  resolveMsaForCandidate,
  validateAndParseA3mText,
  type MmseqsApi,
} from '$lib/engine/localfold-msa';
import { LOCALFOLD_MODEL_OPTIONS } from '$lib/engine/registry';
import { getLegacyModelCardForAdapter } from '$lib/engine/model-cards';
import { CATALOG_CATEGORIES } from '$lib/engine/catalog';
import {
  estimateRnaTemplateCoverage,
  isLocalFoldTemplateCapable,
  localFoldTemplateFamily,
  parseRnaTemplateStructure,
  validateDotBracketSecondaryStructure,
} from '$lib/engine/localfold-template';
import { resolveLocalFoldEffectiveConfig } from '$lib/engine/conditioning';
import { encodeGraphToFlow, parseFlowDsl } from '$lib/engine/flow-dsl';
import { validateBioCapabilities, verifyRuntimeNodeInputs } from '$lib/engine/bio-capabilities';
import { summarizeArtifactForMcp } from '$lib/engine/mcp-live-bridge';
import { formatNodeParamSummary } from '$lib/ui/node-display-helpers';
import { localfoldAf2Plugin } from '$lib/plugins/localfold-af2';
import type { FoldedStructure, SequenceSet, StructureArtifact, WorkflowGraph, WorkflowNode } from '$lib/engine/types';

function makeRnaPdb(): string {
  // 4-nt RNA (G, C, U, PSU) where:
  // res 1 (G) has P, C4', C1', O2'
  // res 2 (C) has P, C4', C1', O2'
  // res 3 (U) has C4', P (no C1' -> falls back to C4')
  // res 4 (PSU, HETATM modified RNA) has P only (falls back to P)
  return [
    "ATOM      1  P     G A   1       0.000   0.000   0.000  1.00 88.50           P  ",
    "ATOM      2  C4'   G A   1       2.000   0.000   0.000  1.00 88.50           C  ",
    "ATOM      3  C1'   G A   1       3.500   1.000   0.000  1.00 88.50           C  ",
    "ATOM      4  O2'   G A   1       4.200   1.500   0.500  1.00 88.50           O  ",
    "ATOM      5  P     C A   2       6.000   0.000   0.000  1.00 91.00           P  ",
    "ATOM      6  C4'   C A   2       7.500   0.000   0.000  1.00 91.00           C  ",
    "ATOM      7  C1'   C A   2       9.000   1.000   0.000  1.00 91.00           C  ",
    "ATOM      8  O2'   C A   2       9.500   1.500   0.500  1.00 91.00           O  ",
    "ATOM      9  P     U A   3      12.000   0.000   0.000  1.00 85.00           P  ",
    "ATOM     10  C4'   U A   3      14.500   1.000   0.000  1.00 85.00           C  ",
    "HETATM   11  P   PSU A   4      20.000   1.000   0.000  1.00 79.00           P  ",
    'END',
  ].join('\n');
}

function makeProteinRnaComplexMmcif(): string {
  return [
    'data_prot_rna',
    'loop_',
    '_atom_site.group_PDB',
    '_atom_site.id',
    '_atom_site.label_atom_id',
    '_atom_site.label_comp_id',
    '_atom_site.auth_asym_id',
    '_atom_site.auth_seq_id',
    '_atom_site.Cartn_x',
    '_atom_site.Cartn_y',
    '_atom_site.Cartn_z',
    'ATOM 1 N ALA A 1 0.000 0.000 0.000',
    'ATOM 2 CA ALA A 1 1.458 0.000 0.000',
    'ATOM 3 C ALA A 1 2.009 1.420 0.000',
    'ATOM 4 O ALA A 1 1.251 2.390 0.000',
    'ATOM 5 N GLY A 2 3.320 1.500 0.000',
    'ATOM 6 CA GLY A 2 4.000 2.800 0.000',
    'ATOM 7 C GLY A 2 5.500 2.600 0.000',
    'ATOM 8 O GLY A 2 6.000 1.500 0.000',
    "ATOM 9 P G B 1 15.000 0.000 0.000",
    "ATOM 10 C1' G B 1 16.500 1.000 0.000",
    "ATOM 11 O2' G B 1 17.000 1.500 0.000",
    "ATOM 12 P U B 2 20.500 0.000 0.000",
    "ATOM 13 C1' U B 2 22.000 1.000 0.000",
    "ATOM 14 O2' U B 2 22.500 1.500 0.000",
    "ATOM 15 P A B 3 26.000 0.000 0.000",
    "ATOM 16 C1' A B 3 27.500 1.000 0.000",
    '#',
  ].join('\n');
}

describe('Nucleo & first-class RNA support', () => {
  it('parses RNA monomer & RNA+protein complexes via C1’/C4’/P while preserving protein-only defaults', () => {
    const rnaPdb = makeRnaPdb();
    // Default protein-only mode preserves legacy zero-protein behavior while tagging rnaChains
    const proteinOnly = parsePdbBackbone(rnaPdb);
    expect(proteinOnly.nResidues).toBe(0);
    expect(proteinOnly.diagnostics.hasNucleicAcids).toBe(true);
    expect(proteinOnly.diagnostics.rnaChains).toEqual(['A']);

    // Nucleic-aware parsing extracts all 4 RNA nucleotides with C1' -> C4' -> P fallback
    const parsedRna = parsePolymerBackbone(rnaPdb);
    expect(parsedRna.nResidues).toBe(4);
    expect(parsedRna.sequence).toBe('GCUU');
    expect(parsedRna.polymerType).toBe('rna');
    expect(parsedRna.chainKinds).toEqual({ A: 'rna' });
    expect(parsedRna.residueKinds).toEqual(['rna', 'rna', 'rna', 'rna']);
    expect(parsedRna.caCoords.length).toBe(12);
    // Res 1: C1' = (3.5, 1, 0), Res 3 fallback C4' = (14.5, 1, 0), Res 4 fallback P = (20, 1, 0)
    expect(parsedRna.caCoords[0]).toBeCloseTo(3.5, 3);
    expect(parsedRna.caCoords[6]).toBeCloseTo(14.5, 3);
    expect(parsedRna.caCoords[9]).toBeCloseTo(20.0, 3);

    // mmCIF RNA+protein complex
    const cif = makeProteinRnaComplexMmcif();
    const defaultCif = parseStructureText(cif);
    expect(defaultCif.nResidues).toBe(2);
    expect(defaultCif.sequence).toBe('AG');
    expect(defaultCif.diagnostics.rnaChains).toEqual(['B']);

    const fullCif = parseMmcifBackbone(cif, { includeNucleic: true });
    expect(fullCif.nResidues).toBe(5);
    expect(fullCif.sequence).toBe('AGGUA');
    expect(fullCif.polymerType).toBe('mixed');
    expect(fullCif.chainKinds).toEqual({ A: 'protein', B: 'rna' });
    expect(fullCif.residueKinds).toEqual(['protein', 'protein', 'rna', 'rna', 'rna']);
    expect(fullCif.caCoords.length).toBe(15);
    // Protein CA(1) = 1.458, RNA C1'(1) = 16.5
    expect(fullCif.caCoords[0]).toBeCloseTo(1.458, 3);
    expect(fullCif.caCoords[6]).toBeCloseTo(16.5, 3);
  });

  it('computes RNA geometry stats with 9.5 Å C1’-C1’ trace threshold and US-align RNA d0 superposition', () => {
    // 6-nt RNA trace including an 8.83 Å sharp-turn C1'-C1' step (valid intact covalent O3'-P bond, must not trigger false break!)
    const coords = new Float32Array([
      0.0, 0.0, 0.0,
      5.8, 0.5, 0.0,
      11.6, 0.0, 0.5,
      20.43, 0.0, 0.5, // 8.83 Å sharp turn (<= 9.5 Å)
      26.2, 0.8, 0.0,
      31.9, 0.2, 0.4,
    ]);
    const rnaGeom = computeGeometryStats(coords, undefined, undefined, undefined, {
      polymerType: 'rna',
    });
    expect(rnaGeom.length).toBe(6);
    expect(rnaGeom.chainBreaks).toBe(0);
    expect(rnaGeom.helixPct).toBe(0);
    expect(rnaGeom.sheetPct).toBe(0);
    expect(rnaGeom.coilPct).toBe(0);

    // Real RNA break (> 9.5 Å) is still flagged, and protein CA-CA threshold (4.5 Å) is unchanged
    const brokenRna = new Float32Array([0, 0, 0, 5.8, 0, 0, 16.0, 0, 0]);
    expect(computeGeometryStats(brokenRna, undefined, undefined, undefined, { polymerType: 'rna' }).chainBreaks).toBe(1);
    const brokenProt = new Float32Array([0, 0, 0, 3.8, 0, 0, 8.9, 0, 0]);
    expect(computeGeometryStats(brokenProt, undefined, undefined, undefined, { polymerType: 'protein' }).chainBreaks).toBe(1);

    // US-align RNA d0 piecewise curve
    expect(computeRnaTmD0(10)).toBeCloseTo(0.3, 6);
    expect(computeRnaTmD0(14)).toBeCloseTo(0.4, 6);
    expect(computeRnaTmD0(18)).toBeCloseTo(0.5, 6);
    expect(computeRnaTmD0(22)).toBeCloseTo(0.6, 6);
    expect(computeRnaTmD0(28)).toBeCloseTo(0.7, 6);
    expect(computeRnaTmD0(32)).toBeCloseTo(0.6 * Math.sqrt(31.5) - 2.5, 6);

    // Superposition on RNA with slight perturbation uses RNA d0 (< protein d0 for L=32)
    const n = 32;
    const tgt = new Float32Array(n * 3);
    const mob = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      tgt[i * 3 + 0] = i * 5.5;
      tgt[i * 3 + 1] = Math.sin(i) * 4.0;
      tgt[i * 3 + 2] = Math.cos(i) * 4.0;
      mob[i * 3 + 0] = tgt[i * 3 + 0] + 10.0 + (i % 2 === 0 ? 0.5 : -0.5);
      mob[i * 3 + 1] = tgt[i * 3 + 1] - 5.0;
      mob[i * 3 + 2] = tgt[i * 3 + 2] + 3.0;
    }
    const rnaRes = kabschAlign(mob, tgt, { polymerType: 'rna' });
    const protRes = kabschAlign(mob, tgt, { polymerType: 'protein' });
    expect(rnaRes.rmsd).toBeLessThan(1.0);
    expect(rnaRes.tmScore).toBeGreaterThan(0);
    expect(rnaRes.tmScore).toBeLessThanOrEqual(1);
    // RNA d0(32) ≈ 0.8675 vs protein d0(32) ≈ 1.388 -> RNA TM-score is stricter on the same perturbation
    expect(rnaRes.tmScore).toBeLessThan(protRes.tmScore);
  });

  it('validates & materializes RNA, DNA, and mixed Protein:RNA sequences while preserving strict protein checks', () => {
    const rnaSeq = 'GGCGUAAGCUUCGGCUGCUUACGGCC';
    const autoCheck = validateSequenceText(rnaSeq);
    expect(autoCheck.status).toBe('ok');
    expect(autoCheck.detectedPolymer).toBe('rna');
    expect(autoCheck.totalResidues).toBe(26);
    expect(autoCheck.message).toContain('26 nt');

    // Explicit protein mode still rejects U
    const strictProt = validateSequenceText(rnaSeq, 'protein');
    expect(strictProt.status).toBe('error');
    expect(strictProt.illegalChars).toContain('U');

    // Explicit RNA mode accepts A/C/G/U and rejects protein letters
    expect(validateSequenceText(rnaSeq, 'rna').status).toBe('ok');
    expect(validateSequenceText('MKTAYIAKQR', 'rna').status).toBe('error');

    // Mixed Protein:RNA multi-chain sequence in auto mode
    const mixedSeq = `MKTAYIAKQR:${rnaSeq}`;
    const mixedCheck = validateSequenceText(mixedSeq, 'auto');
    expect(mixedCheck.status).toBe('ok');
    expect(mixedCheck.detectedPolymer).toBe('mixed');
    expect(mixedCheck.chainsInFirst).toBe(2);

    const node: WorkflowNode = {
      id: 'seq-rna',
      adapterId: 'sequence-input',
      params: { polymerType: 'auto', sequence: mixedSeq, label: 'prot-rna' },
    };
    const seqSet = materializeSequenceInputNode(node);
    expect(seqSet.polymerType).toBe('mixed');
    expect(seqSet.candidates).toHaveLength(1);
    expect(seqSet.candidates[0].sequence).toBe(`MKTAYIAKQR${rnaSeq}`);
    expect(seqSet.candidates[0].chainLengths).toEqual([10, 26]);
    expect(seqSet.candidates[0].chainKinds).toEqual(['protein', 'rna']);

    const parsedCand = parseCandidatePolymerChains(
      seqSet.candidates[0].sequence,
      seqSet.candidates[0].chainLengths,
      seqSet.candidates[0].chainKinds,
    );
    expect(parsedCand.chainSeqs).toEqual(['MKTAYIAKQR', rnaSeq]);
    expect(parsedCand.chainKinds).toEqual(['protein', 'rna']);

    // RNA .a3m preserves U without converting U -> C
    const rnaA3m = `>query\n${rnaSeq}\n>hit1\n${rnaSeq.replace('G', 'A')}\n`;
    const validatedA3m = validateAndParseA3mText(rnaA3m, [rnaSeq], { preserveUracil: true });
    expect(validatedA3m.query).toBe(rnaSeq);
    expect(validatedA3m.depth).toBe(2);
  });

  it('round-trips ?flow= DSL for Nucleo RNA workflows and registers model card, catalog, and MCP ptmRna summary', async () => {
    const rnaSeq = 'GGCGUAAGCUUCGGCUGCUUACGGCC';
    const parsed = parseFlowDsl(`q:polymerType=rna,sequence=${rnaSeq}~nucleo`);
    expect(parsed.errors).toEqual([]);
    expect(parsed.graph).not.toBeNull();
    expect(parsed.graph!.nodes).toHaveLength(2);
    expect(parsed.graph!.nodes[0].adapterId).toBe('sequence-input');
    expect(parsed.graph!.nodes[0].params.polymerType).toBe('rna');
    expect(parsed.graph!.nodes[0].params.sequence).toBe(rnaSeq);
    expect(parsed.graph!.nodes[1].adapterId).toBe('localfold-af2');
    expect(parsed.graph!.nodes[1].params.model).toBe('nucleo1');

    const encoded = encodeGraphToFlow(parsed.graph!);
    expect(encoded.flow.length).toBeGreaterThan(0);
    const reparsed = parseFlowDsl(encoded.dsl);
    expect(reparsed.errors).toEqual([]);
    expect(reparsed.graph!.nodes[1].params.model).toBe('nucleo1');

    // Primary RNA Sequence Input -> Nucleo must not emit false-positive "set to apo (protein-only)" warning
    const bioIssues = validateBioCapabilities(parsed.graph!);
    expect(bioIssues.some((i) => i.code === 'af3-apo-refold-note')).toBe(false);

    // Registry, config, RNA template capability, model card, and catalog checks
    const opt = LOCALFOLD_MODEL_OPTIONS.find((m) => m.id === 'nucleo1');
    expect(opt).toBeDefined();
    expect(opt!.family).toBe('af3');
    expect(opt!.approxMB).toBe(278);
    expect(opt!.license).toBe('Apache-2.0');
    expect(opt!.pairChannels).toBe(128);
    expect(resolveLocalFoldEffectiveConfig({ modelKey: 'nucleo1' }).isAf3).toBe(true);
    expect(localFoldTemplateFamily('nucleo1')).toBe('rna');
    expect(isLocalFoldTemplateCapable('nucleo1')).toBe(true);

    const card = getLegacyModelCardForAdapter('localfold-af2', { model: 'nucleo1' });
    expect(card).toBeDefined();
    expect(JSON.stringify(card)).toContain('Nucleo');
    expect(JSON.stringify(card)).toContain('6afda3104a49');

    const predCat = CATALOG_CATEGORIES.find((c) => c.id === 'prediction');
    expect(predCat?.subGroups.flatMap((g) => g.items).some((i) => i.key === 'nucleo1')).toBe(true);

    // MCP bridge surfaces ptmRna on FoldedStructure
    const foldArt: FoldedStructure = {
      kind: 'FoldedStructure',
      id: 'fold-nucleo-1',
      parentStructureId: 'none',
      folds: [
        {
          sequenceId: 'hairpin',
          sequence: rnaSeq,
          foldModelId: 'localfold-nucleo1-int5',
          pdbText: makeRnaPdb(),
          caCoords: new Float32Array(12),
          plddt: new Float32Array(26).fill(85),
          meanPlddt: 85,
          ptm: 0.72,
          ptmRna: 0.61,
          iptm: null,
          polymerType: 'rna',
          elapsedMs: 1200,
        },
      ],
    };
    const mcpSummary = summarizeArtifactForMcp(foldArt) as {
      folds: Array<{ ptm: number | null; ptmRna?: number | null }>;
    };
    expect(mcpSummary.folds[0].ptm).toBe(0.72);
    expect(mcpSummary.folds[0].ptmRna).toBe(0.61);

    // pdb-input labels RNA chains as RNA(...) instead of DNA(...)
    const pdbOut = await runPdbInputCpu({
      id: 'pdb-rna',
      adapterId: 'pdb-input',
      params: { mode: 'custom', pdbText: makeRnaPdb(), filename: 'hairpin.pdb' },
    });
    const rnaStruct = pdbOut.structure as StructureArtifact;
    expect(rnaStruct.label).toContain('RNA(A)');
    expect(rnaStruct.label).not.toContain('DNA(A)');
  });

  it('validates Nucleo PR #2 dot-bracket secondaryStructure, RNA C1’ templates, ?flow= DSL round-trip, and +SS/+tpl summaries', async () => {
    // 1. Dot-bracket syntax validation: empty (unconditioned), hairpin, pseudoknots, letter pairs, multi-chain
    expect(validateDotBracketSecondaryStructure('').valid).toBe(true);
    expect(validateDotBracketSecondaryStructure('   ').normalized).toBe('');

    const hairpin = validateDotBracketSecondaryStructure('((((....))))');
    expect(hairpin.valid).toBe(true);
    expect(hairpin.pairCount).toBe(4);

    const pseudoknot = validateDotBracketSecondaryStructure('((..[[..))..]]');
    expect(pseudoknot.valid).toBe(true);
    expect(pseudoknot.pairCount).toBe(4);

    const letterPk = validateDotBracketSecondaryStructure('((..AA..))..aa');
    expect(letterPk.valid).toBe(true);
    expect(letterPk.pairCount).toBe(4);

    const multiChain = validateDotBracketSecondaryStructure('(((...))) : (((...)))', [9, 9]);
    expect(multiChain.valid).toBe(true);
    expect(multiChain.pairCount).toBe(6);

    const multiAmp = validateDotBracketSecondaryStructure('((..))&((..))', [6, 6]);
    expect(multiAmp.valid).toBe(true);

    // Invalid dot-bracket cases fail clearly
    expect(validateDotBracketSecondaryStructure('((((....)))').valid).toBe(false);
    expect(validateDotBracketSecondaryStructure('(((....))))').valid).toBe(false);
    expect(validateDotBracketSecondaryStructure('((..[[..))').valid).toBe(false);
    expect(validateDotBracketSecondaryStructure('(((?)))').valid).toBe(false);
    expect(validateDotBracketSecondaryStructure('((((....))))', [10]).valid).toBe(false);

    // validateNodeParams enforces secondaryStructure syntax & nucleo1-only scope
    expect(
      validateNodeParams({
        id: 'n1',
        adapterId: 'localfold-af2',
        params: { model: 'nucleo1', secondaryStructure: '((..[[..))..]]' },
      }),
    ).toEqual([]);
    expect(
      validateNodeParams({
        id: 'n2',
        adapterId: 'localfold-af2',
        params: { model: 'nucleo1', secondaryStructure: '((..[[' },
      }).length,
    ).toBeGreaterThan(0);
    expect(
      validateNodeParams({
        id: 'n3',
        adapterId: 'localfold-af2',
        params: { model: 'boltz2', secondaryStructure: '((((....))))' },
      }).length,
    ).toBeGreaterThan(0);

    // 2. ?flow= DSL round-trip with dot-bracket pseudoknot & Markdown-safe percent encoding
    const pkSeq = 'GGCGUAAGCUUCGGCUGCUUACGGCCAA';
    const pkDbn = '((((..[[[[....))))....]]]]..';
    const pkGraph: WorkflowGraph = {
      id: 'nucleo-pk-test',
      name: 'Nucleo Pseudoknot',
      nodes: [
        {
          id: 'seq1',
          adapterId: 'sequence-input',
          params: { polymerType: 'rna', sequence: pkSeq },
        },
        {
          id: 'fold1',
          adapterId: 'localfold-af2',
          params: { model: 'nucleo1', secondaryStructure: pkDbn, recycles: 2, diffusionSteps: 25 },
        },
      ],
      edges: [
        { fromNode: 'seq1', fromPort: 'sequences', toNode: 'fold1', toPort: 'sequences' },
      ],
    };
    const encoded = encodeGraphToFlow(pkGraph);
    // Markdown-safe URL must not contain raw (, ), [, ], <, >
    expect(encoded.flow).not.toMatch(/[()[\]<>]/);
    const decoded = parseFlowDsl(decodeURIComponent(encoded.flow));
    expect(decoded.errors).toEqual([]);
    expect(decoded.graph!.nodes[1].params.model).toBe('nucleo1');
    expect(decoded.graph!.nodes[1].params.secondaryStructure).toBe(pkDbn);

    // 3. RNA C1' template validation (PDB & mmCIF) + bio-capabilities static & runtime checks
    const rnaTplPdb = makeRnaPdb();
    const parsedRnaTpl = parseRnaTemplateStructure(rnaTplPdb);
    expect(parsedRnaTpl.format).toBe('pdb');
    expect(parsedRnaTpl.totalC1Residues).toBe(2); // res 1 & 2 carry C1'
    const cov = estimateRnaTemplateCoverage(parsedRnaTpl, [4]);
    expect(cov.matchedResidues).toBe(2);
    expect(cov.totalQueryResidues).toBe(4);

    // Empty / non-C1' PDB fails clearly
    expect(() => parseRnaTemplateStructure('')).toThrow();
    expect(() =>
      parseRnaTemplateStructure(
        'ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \nEND\n',
      ),
    ).toThrow(/C1'/);

    // Static + runtime bio-capabilities: wiring RNA PDB -> Nucleo template port succeeds without false protein error
    const rnaTplGraph: WorkflowGraph = {
      id: 'nucleo-tpl-test',
      name: 'Nucleo RNA Template',
      nodes: [
        { id: 'seq1', adapterId: 'sequence-input', params: { polymerType: 'rna', sequence: 'GCUUGC' } },
        { id: 'pdb1', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: rnaTplPdb, filename: 'rna_tpl.pdb' } },
        { id: 'fold1', adapterId: 'localfold-af2', params: { model: 'nucleo1' } },
      ],
      edges: [
        { fromNode: 'seq1', fromPort: 'sequences', toNode: 'fold1', toPort: 'sequences' },
        { fromNode: 'pdb1', fromPort: 'structure', toNode: 'fold1', toPort: 'template' },
      ],
    };
    const staticIssues = validateBioCapabilities(rnaTplGraph);
    expect(
      staticIssues.filter((i) => i.severity === 'error' && i.code.startsWith('localfold-template')),
    ).toEqual([]);

    const pdbArtifact = (await runPdbInputCpu(rnaTplGraph.nodes[1])).structure as StructureArtifact;
    const seqArtifact: SequenceSet = materializeSequenceInputNode(rnaTplGraph.nodes[0]);
    const runtimeRes = verifyRuntimeNodeInputs(
      rnaTplGraph.nodes[2],
      { sequences: seqArtifact, template: pdbArtifact },
    );
    expect(runtimeRes.errors).toEqual([]);

    // Protein-only PDB wired to Nucleo template port fails cleanly with C1' diagnostic
    const badTplArtifact: StructureArtifact = {
      ...pdbArtifact,
      pdbText: 'ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \nEND\n',
    };
    const badRuntimeRes = verifyRuntimeNodeInputs(
      rnaTplGraph.nodes[2],
      { sequences: seqArtifact, template: badTplArtifact },
    );
    expect(badRuntimeRes.errors.some((e) => e.code === 'localfold-template-invalid')).toBe(true);

    // 4. Node display helpers & plugin canvas summary surface +SS and +tpl cleanly
    const ssSummary = formatNodeParamSummary('localfold-af2', {
      model: 'nucleo1',
      secondaryStructure: '((((....))))',
    });
    expect(ssSummary).toContain('+SS');
    expect(
      formatNodeParamSummary('localfold-af2', {
        model: 'nucleo1',
        secondaryStructure: '',
      }),
    ).not.toContain('+SS');
    expect(
      formatNodeParamSummary('localfold-af2', {
        model: 'nucleo1',
        secondaryStructure: '((((....))))',
        templatePdbText: rnaTplPdb,
      }),
    ).toContain('+SS +tpl');
    expect(
      localfoldAf2Plugin.display?.formatCanvasSummary?.({
        model: 'nucleo1',
        secondaryStructure: '((((....))))',
      }),
    ).toContain('+SS');
  });

  it('passes msaColumnKinds to af3BatchFromA3m so custom RNA .a3m homolog rows are preserved (not dropped to query copies)', async () => {
    const q = 'UGAGUUUUCUGCGACUGACGGAUUAUUGCAGAGCACUGCAAGGGAACAGAAAAACUCUUUUUCAGCCGACCGUCUGGGCACACCUG';
    const hit1 = 'UCAGCGUGUCGUGACUGGCGAACA--GGUGGGCCACCACCGGGGAGCGACGCGUCGGCAUcGAUAGCCGCCCGCCUGGGCUAGAGGC';
    const hit2 = 'CAGAUUCCCUGCAACUGACGGACACAGGUGGAGCgcaaACCACCGGGGAGCAGGGAGUUCCGUAaucagaugcaccgugaaguguaucuCAAUGCCGACCGUCUGGGCAGUGUCG';
    const rnaA3m = `>BAAV01000055.1\n${q}\n>BABF01003966.1\n${hit1}\n>BAAY01013765.1\n${hit2}\n`;

    const validated = validateAndParseA3mText(rnaA3m, [q], { preserveUracil: true });
    const prepared = prepareAf3AlignmentForBatch({
      msaMode: 'a3m',
      af3Alignment: validated.a3m,
      candChainSeqs: [q],
      candChainKinds: ['rna'],
    });
    expect(prepared.msaColumnKinds).toHaveLength(q.length);
    expect(prepared.msaColumnKinds?.every((k) => k === 'rna')).toBe(true);

    // Protein-only and single-seq paths remain untouched (no msaColumnKinds injected)
    expect(
      prepareAf3AlignmentForBatch({
        msaMode: 'a3m',
        af3Alignment: '>q\nMKTAYIAK\n',
        candChainSeqs: ['MKTAYIAK'],
        candChainKinds: ['protein'],
      }).msaColumnKinds,
    ).toBeUndefined();
    expect(
      prepareAf3AlignmentForBatch({
        msaMode: 'single',
        af3Alignment: null,
        candChainSeqs: [q],
        candChainKinds: ['rna'],
      }).msaColumnKinds,
    ).toBeUndefined();

    // End-to-end against vendored LocalFold af3BatchFromA3m(NUCLEO1): homolog rows must differ from query
    const batchModPath = '../../../static/vendor/localfold/shared/af3/featurise/batch.js';
    const dialectModPath = '../../../static/vendor/localfold/shared/af3/dialect.js';
    const { af3BatchFromA3m } = await import(/* @vite-ignore */ batchModPath);
    const { NUCLEO1, featuriserDialect } = await import(/* @vite-ignore */ dialectModPath);

    const { batch } = af3BatchFromA3m(q, prepared.alignment, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ['rna'],
      msaColumnKinds: prepared.msaColumnKinds,
      modelName: 'nucleo1',
    });
    const T = batch.shape.tokens;
    expect(T).toBe(q.length);
    const row0 = Array.from(batch.msa.slice(0, 8));
    // Nucleo duplicates query in row 0+1 (or row 0..1) then appends real homologs:
    // find the homolog rows corresponding to hit1 ('UCAGCGUG' -> [25,24,22,23,24,23,25,23])
    // and hit2 ('CAGAUUCC' -> [24,22,23,22,25,25,24,24]).
    const rowPrefixes: number[][] = [];
    for (let r = 0; r < batch.msa.length / T; r += 1) {
      rowPrefixes.push(Array.from(batch.msa.slice(r * T, r * T + 8)));
    }
    expect(row0).toEqual([25, 23, 22, 23, 25, 25, 25, 25]);
    expect(rowPrefixes).toContainEqual([25, 24, 22, 23, 24, 23, 25, 23]);
    expect(rowPrefixes).toContainEqual([24, 22, 23, 22, 25, 25, 24, 24]);

    // Extra side RNA chain appends query + gaps cleanly without length mismatch
    const sideRna = 'GGCCGGCC';
    const withSide = prepareAf3AlignmentForBatch({
      msaMode: 'a3m',
      af3Alignment: validated.a3m,
      candChainSeqs: [q],
      candChainKinds: ['rna'],
      extraRnaSeqs: [sideRna],
    });
    expect(withSide.msaColumnKinds).toHaveLength(q.length + sideRna.length);
    const { batch: sideBatch } = af3BatchFromA3m(`${q}:${sideRna}`, withSide.alignment, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ['rna', 'rna'],
      msaColumnKinds: withSide.msaColumnKinds,
      modelName: 'nucleo1',
    });
    expect(sideBatch.shape.tokens).toBe(q.length + sideRna.length);
    const sidePrefixes: number[][] = [];
    const Ts = sideBatch.shape.tokens;
    for (let r = 0; r < sideBatch.msa.length / Ts; r += 1) {
      sidePrefixes.push(Array.from(sideBatch.msa.slice(r * Ts, r * Ts + 8)));
    }
    expect(sidePrefixes).toContainEqual([25, 24, 22, 23, 24, 23, 25, 23]);
  });

  it('P0-F1: preserves RNA U (no U -> C rewrite) across # and NUL per-chain blocks and mmseqs2/target-only merges', async () => {
    const mmseqsModPath = '../../../static/vendor/localfold/shared/input/mmseqs2-api.js';
    const a3mModPath = '../../../static/vendor/localfold/shared/input/a3m.js';
    const manifestsModPath = '../../../static/vendor/localfold/shared/bundles/manifests/index.js';
    const batchModPath = '../../../static/vendor/localfold/shared/af3/featurise/batch.js';
    const dialectModPath = '../../../static/vendor/localfold/shared/af3/dialect.js';
    const [mmseqsMod, a3mMod, manifestsMod, batchMod, dialectMod] = await Promise.all([
      import(/* @vite-ignore */ mmseqsModPath),
      import(/* @vite-ignore */ a3mModPath),
      import(/* @vite-ignore */ manifestsModPath),
      import(/* @vite-ignore */ batchModPath),
      import(/* @vite-ignore */ dialectModPath),
    ]);

    const rnaA = 'GGCGUAAGCU';
    const rnaB = 'UUCGAUGCCA';
    const protA = 'MKTAYIAKQR';
    const protB = 'ACDEFGHIKL';

    const makeMmseqsApi = (overrides: Partial<MmseqsApi> = {}): MmseqsApi => ({
      generateMmseqs2Msa: vi.fn(async (seq: string) => ({
        a3m: `>101\n${seq}\n>hit1\n${seq.slice(0, -1)}A\n`,
        depth: 2,
      })),
      generateMmseqs2ComplexMsa: vi.fn(async (seqs: readonly string[]) => {
        const chainA3ms = seqs.map((s) => `>101\n${s}\n>hit1\n${s.slice(0, -1)}A\n`);
        const pairedA3ms = new Map(
          seqs.map((s) => [s, `>101\n${s}\n>sp1\n${s.slice(0, -1)}V\n`]),
        );
        return {
          a3m: chainA3ms[0],
          chainA3ms,
          pairedA3ms,
          depth: 2,
          pairedDepth: 2,
        };
      }),
      expandSearchedChains: mmseqsMod.expandSearchedChains,
      mergeSearchedChains: mmseqsMod.mergeSearchedChains,
      singleSequenceA3m: mmseqsMod.singleSequenceA3m,
      parseA3m: a3mMod.parseA3m,
      graphFamily: manifestsMod.graphFamily,
      ...overrides,
    });

    // 1. `#`-separated per-chain RNA blocks: U must stay U (and U-vs-C homologs stay distinct)
    const hashPerChainRna = [
      '#chain A',
      '>qA',
      rnaA,
      '>hA_u',
      'GGCGUUAGCU',
      '>hA_c',
      'GGCGUCAGCU',
      '#chain B',
      '>qB',
      rnaB,
      '>hB_u',
      'UUCGUUGCCA',
    ].join('\n');
    const resHash = await resolveMsaForCandidate({
      msaMode: 'a3m',
      modelKey: 'nucleo1',
      chainSeqs: [rnaA, rnaB],
      chainIds: ['A', 'B'],
      chainKinds: ['rna', 'rna'],
      msaA3mText: hashPerChainRna,
      mmseqsApi: makeMmseqsApi(),
    });
    expect(resHash.a3m).toContain(`${rnaA}${rnaB}`);
    expect(resHash.a3m).toContain('GGCGUUAGCU');
    expect(resHash.a3m).toContain('UUCGUUGCCA');
    expect(resHash.msaDepth).toBe(3);
    expect(resHash.distinctDepth).toBe(3);

    // 2. NUL (`\0`)-separated per-chain RNA blocks: U stays U through merge & af3BatchFromA3m(NUCLEO1)
    const nulPerChainRna = `>qA\n${rnaA}\n>hA1\nAGCGUAAGCU\n\0>qB\n${rnaB}\n>hB1\nAUCGAUGCCA\n`;
    const resNul = await resolveMsaForCandidate({
      msaMode: 'a3m',
      modelKey: 'nucleo1',
      chainSeqs: [rnaA, rnaB],
      chainIds: ['A', 'B'],
      chainKinds: ['rna', 'rna'],
      msaA3mText: nulPerChainRna,
      mmseqsApi: makeMmseqsApi(),
    });
    expect(resNul.a3m).toContain(`${rnaA}${rnaB}`);
    expect(resNul.a3m).toContain('AGCGUAAGCU');
    expect(resNul.a3m).toContain('AUCGAUGCCA');
    const preparedNul = prepareAf3AlignmentForBatch({
      msaMode: 'a3m',
      af3Alignment: resNul.af3Alignment,
      candChainSeqs: [rnaA, rnaB],
      candChainKinds: ['rna', 'rna'],
    });
    const { batch: nulBatch } = batchMod.af3BatchFromA3m(`${rnaA}:${rnaB}`, preparedNul.alignment, {
      ...dialectMod.featuriserDialect(dialectMod.NUCLEO1),
      chainKinds: ['rna', 'rna'],
      msaColumnKinds: preparedNul.msaColumnKinds,
      modelName: 'nucleo1',
    });
    // Position 4 of rnaA is 'U' (RNA code 25, NOT 'C' = 24); position 10 (start of rnaB) is 'U' (25)
    expect(nulBatch.msa[4]).toBe(25);
    expect(nulBatch.msa[10]).toBe(25);

    // 3. `mmseqs2` on RNA:protein (1 searched protein + 1 skipped RNA) preserves U in merged A3M
    const resMmseqsMix = await resolveMsaForCandidate({
      msaMode: 'mmseqs2',
      modelKey: 'nucleo1',
      chainSeqs: [rnaA, protA],
      chainIds: ['A', 'B'],
      chainKinds: ['rna', 'protein'],
      mmseqsApi: makeMmseqsApi(),
      cache: createMsaSearchCache(),
    });
    expect(resMmseqsMix.offMask).toEqual([true, false]);
    expect(resMmseqsMix.a3m).toContain(`${rnaA}${protA}`);
    expect(resMmseqsMix.a3m).not.toContain(rnaA.replaceAll('U', 'C'));

    // 4. `mmseqs2` on protein1:protein2:RNA (2 searched proteins + 1 skipped RNA) preserves U
    const resMmseqsTri = await resolveMsaForCandidate({
      msaMode: 'mmseqs2',
      modelKey: 'nucleo1',
      chainSeqs: [protA, protB, rnaA],
      chainIds: ['A', 'B', 'C'],
      chainKinds: ['protein', 'protein', 'rna'],
      mmseqsApi: makeMmseqsApi(),
      cache: createMsaSearchCache(),
    });
    expect(resMmseqsTri.offMask).toEqual([false, false, true]);
    expect(resMmseqsTri.a3m).toContain(`${protA}${protB}${rnaA}`);
    expect(resMmseqsTri.a3m).not.toContain(rnaA.replaceAll('U', 'C'));
  });

  it('P0-F2: emits msaColumnKinds across mmseqs2 & target-only for both RNA:protein and protein:RNA orders and extra nucleic chains', async () => {
    const mmseqsModPath = '../../../static/vendor/localfold/shared/input/mmseqs2-api.js';
    const a3mModPath = '../../../static/vendor/localfold/shared/input/a3m.js';
    const manifestsModPath = '../../../static/vendor/localfold/shared/bundles/manifests/index.js';
    const batchModPath = '../../../static/vendor/localfold/shared/af3/featurise/batch.js';
    const dialectModPath = '../../../static/vendor/localfold/shared/af3/dialect.js';
    const [mmseqsMod, a3mMod, manifestsMod, batchMod, dialectMod] = await Promise.all([
      import(/* @vite-ignore */ mmseqsModPath),
      import(/* @vite-ignore */ a3mModPath),
      import(/* @vite-ignore */ manifestsModPath),
      import(/* @vite-ignore */ batchModPath),
      import(/* @vite-ignore */ dialectModPath),
    ]);

    const rna = 'GGCGUAAGCU'; // 10 nt (G=23, C=24, U=25, A=22)
    const prot = 'MKTAYIAKQR'; // 10 aa; homolog substitutes pos 9 R(1) -> V(19)
    const protHit = 'MKTAYIAKQV';

    const mmseqsApi: MmseqsApi = {
      generateMmseqs2Msa: vi.fn(async () => ({
        a3m: `>101\n${prot}\n>hit1\n${protHit}\n`,
        depth: 2,
      })),
      generateMmseqs2ComplexMsa: vi.fn(),
      expandSearchedChains: mmseqsMod.expandSearchedChains,
      mergeSearchedChains: mmseqsMod.mergeSearchedChains,
      singleSequenceA3m: mmseqsMod.singleSequenceA3m,
      parseA3m: a3mMod.parseA3m,
      graphFamily: manifestsMod.graphFamily,
    };

    for (const mode of ['mmseqs2', 'target-only'] as const) {
      // Case A: RNA:protein order
      const rnaProtMsa = await resolveMsaForCandidate({
        msaMode: mode,
        modelKey: 'nucleo1',
        chainSeqs: [rna, prot],
        chainIds: ['A', 'B'],
        chainKinds: ['rna', 'protein'],
        ...(mode === 'target-only' ? { lockedChains: ['B'], chainRoles: { A: 'binder', B: 'target' } } : {}),
        mmseqsApi,
        cache: createMsaSearchCache(),
      });
      const prepRp = prepareAf3AlignmentForBatch({
        msaMode: mode,
        af3Alignment: rnaProtMsa.af3Alignment,
        candChainSeqs: [rna, prot],
        candChainKinds: ['rna', 'protein'],
      });
      expect(prepRp.msaColumnKinds).toEqual([
        ...Array(rna.length).fill('rna'),
        ...Array(prot.length).fill('protein'),
      ]);
      const { batch: batchRp } = batchMod.af3BatchFromA3m(`${rna}:${prot}`, prepRp.alignment, {
        ...dialectMod.featuriserDialect(dialectMod.NUCLEO1),
        chainKinds: ['rna', 'protein'],
        msaColumnKinds: prepRp.msaColumnKinds,
        modelName: 'nucleo1',
      });
      const T = batchRp.shape.tokens;
      expect(T).toBe(20);
      // Row 0: RNA cols 0..9 are RNA codes (22..25), protein col 10 is M(12), col 19 is R(1)
      const rnaQueryCodes = [23, 23, 24, 23, 25, 22, 22, 23, 24, 25];
      expect(Array.from(batchRp.msa.slice(0, 10))).toEqual(rnaQueryCodes);
      expect(batchRp.msa[10]).toBe(12); // M
      expect(batchRp.msa[19]).toBe(1); // R
      // Homolog row: Nucleo repeats unaligned RNA query IDs (NOT protein amino acid IDs!), protein col 19 is V(19)
      const rpRows: number[][] = [];
      for (let r = 0; r < batchRp.msa.length / T; r += 1) {
        rpRows.push(Array.from(batchRp.msa.slice(r * T, (r + 1) * T)));
      }
      expect(
        rpRows.some(
          (row) =>
            row.slice(0, 10).every((v, idx) => v === rnaQueryCodes[idx]) &&
            row[10] === 12 &&
            row[19] === 19,
        ),
      ).toBe(true);
      // Stock AF3 (nativeNonproteinMsa=false) gaps RNA cols on the protein homolog row (21) and aligns protein cols
      const { batch: batchRpAf3 } = batchMod.af3BatchFromA3m(`${rna}:${prot}`, prepRp.alignment, {
        ...dialectMod.featuriserDialect(dialectMod.ALPHAFOLD3),
        chainKinds: ['rna', 'protein'],
        msaColumnKinds: prepRp.msaColumnKinds,
        modelName: 'af3',
      });
      const rpAf3Rows: number[][] = [];
      for (let r = 0; r < batchRpAf3.msa.length / T; r += 1) {
        rpAf3Rows.push(Array.from(batchRpAf3.msa.slice(r * T, (r + 1) * T)));
      }
      expect(
        rpAf3Rows.some(
          (row) =>
            row.slice(0, 10).every((v) => v === 21) && row[10] === 12 && row[19] === 19,
        ),
      ).toBe(true);

      // Case B: protein:RNA order
      const protRnaMsa = await resolveMsaForCandidate({
        msaMode: mode,
        modelKey: 'nucleo1',
        chainSeqs: [prot, rna],
        chainIds: ['A', 'B'],
        chainKinds: ['protein', 'rna'],
        ...(mode === 'target-only' ? { lockedChains: ['A'], chainRoles: { A: 'target', B: 'binder' } } : {}),
        mmseqsApi,
        cache: createMsaSearchCache(),
      });
      const prepPr = prepareAf3AlignmentForBatch({
        msaMode: mode,
        af3Alignment: protRnaMsa.af3Alignment,
        candChainSeqs: [prot, rna],
        candChainKinds: ['protein', 'rna'],
      });
      expect(prepPr.msaColumnKinds).toEqual([
        ...Array(prot.length).fill('protein'),
        ...Array(rna.length).fill('rna'),
      ]);
      const { batch: batchPr } = batchMod.af3BatchFromA3m(`${prot}:${rna}`, prepPr.alignment, {
        ...dialectMod.featuriserDialect(dialectMod.NUCLEO1),
        chainKinds: ['protein', 'rna'],
        msaColumnKinds: prepPr.msaColumnKinds,
        modelName: 'nucleo1',
      });
      expect(batchPr.msa[0]).toBe(12); // M
      expect(batchPr.msa[9]).toBe(1); // R
      expect(Array.from(batchPr.msa.slice(10, 20))).toEqual(rnaQueryCodes);
      const prRows: number[][] = [];
      for (let r = 0; r < batchPr.msa.length / T; r += 1) {
        prRows.push(Array.from(batchPr.msa.slice(r * T, (r + 1) * T)));
      }
      expect(
        prRows.some(
          (row) =>
            row[0] === 12 &&
            row[9] === 19 &&
            row.slice(10, 20).every((v, idx) => v === rnaQueryCodes[idx]),
        ),
      ).toBe(true);
    }

    // Case C: Pure-protein candidate + extraRnaSeqs under mmseqs2 emits msaColumnKinds & trims trailing insertions
    const extraRna = 'GGCCUUAA';
    const prepExtra = prepareAf3AlignmentForBatch({
      msaMode: 'mmseqs2',
      af3Alignment: `>101\n${prot}\n>hit1\n${protHit}abc.\n`,
      candChainSeqs: [prot],
      candChainKinds: ['protein'],
      extraRnaSeqs: [extraRna],
    });
    expect(prepExtra.msaColumnKinds).toEqual([
      ...Array(prot.length).fill('protein'),
      ...Array(extraRna.length).fill('rna'),
    ]);
    expect(typeof prepExtra.alignment).toBe('string');
    expect(prepExtra.alignment).toContain(`${prot}${extraRna}`);
    expect(prepExtra.alignment).toContain(`${protHit}${'-'.repeat(extraRna.length)}`);
    const { batch: batchExtra } = batchMod.af3BatchFromA3m(`${prot}:${extraRna}`, prepExtra.alignment, {
      ...dialectMod.featuriserDialect(dialectMod.NUCLEO1),
      chainKinds: ['protein', 'rna'],
      msaColumnKinds: prepExtra.msaColumnKinds,
      modelName: 'nucleo1',
    });
    expect(batchExtra.shape.tokens).toBe(prot.length + extraRna.length);
    // Trailing insertions on chain 1 must not bleed into chain 2 col 0 deletion count
    const Te = batchExtra.shape.tokens;
    for (let r = 0; r < batchExtra.deletionMatrix.length / Te; r += 1) {
      expect(batchExtra.deletionMatrix[r * Te + prot.length]).toBe(0);
    }
  });

  it('P1-F8, P1-F9, P2-a: accepts Stockholm . markers, >-split RNA blocks, RNA with N auto-detect, and single-seq RNA U preservation', async () => {
    const mmseqsModPath = '../../../static/vendor/localfold/shared/input/mmseqs2-api.js';
    const a3mModPath = '../../../static/vendor/localfold/shared/input/a3m.js';
    const manifestsModPath = '../../../static/vendor/localfold/shared/bundles/manifests/index.js';
    const batchModPath = '../../../static/vendor/localfold/shared/af3/featurise/batch.js';
    const dialectModPath = '../../../static/vendor/localfold/shared/af3/dialect.js';
    const [mmseqsMod, a3mMod, manifestsMod, batchMod, dialectMod] = await Promise.all([
      import(/* @vite-ignore */ mmseqsModPath),
      import(/* @vite-ignore */ a3mModPath),
      import(/* @vite-ignore */ manifestsModPath),
      import(/* @vite-ignore */ batchModPath),
      import(/* @vite-ignore */ dialectModPath),
    ]);

    // P1-F8: Stockholm/Infernal '.' markers are accepted, do not advance aligned columns, and match upstream deletions
    const qDot = 'GGCGUAAG';
    const a3mWithDots = [
      '>query',
      qDot,
      '>h_dot',
      'G.Gu.CGaa.UAAG',
      '>h_dots_only',
      'G..GC..GUAAG..',
    ].join('\n');
    const parsedDot = validateAndParseA3mText(a3mWithDots, [qDot], { preserveUracil: true });
    expect(parsedDot.query).toBe(qDot);
    expect(parsedDot.length).toBe(8);
    expect(parsedDot.depth).toBe(3);
    expect(parsedDot.a3m).toContain('G.Gu.CGaa.UAAG');

    const prepDot = prepareAf3AlignmentForBatch({
      msaMode: 'a3m',
      af3Alignment: parsedDot.a3m,
      candChainSeqs: [qDot],
      candChainKinds: ['rna'],
    });
    const { batch: bDot } = batchMod.af3BatchFromA3m(qDot, prepDot.alignment, {
      ...dialectMod.featuriserDialect(dialectMod.NUCLEO1),
      chainKinds: ['rna'],
      msaColumnKinds: prepDot.msaColumnKinds,
      modelName: 'nucleo1',
    });
    // Upstream Nucleo MSACore.sequences_to_array counts both lowercase letters and preserved '.' as deletions:
    // h_dot ('G.Gu.CGaa.UAAG') -> [0, 1, 2, 0, 3, 0, 0, 0]; h_dots_only ('G..GC..GUAAG..') -> [0, 2, 0, 2, 0, 0, 0, 0]
    const delRows: number[][] = [];
    for (let r = 0; r < bDot.deletionMatrix.length / 8; r += 1) {
      delRows.push(Array.from(bDot.deletionMatrix.slice(r * 8, (r + 1) * 8)));
    }
    expect(delRows).toContainEqual([0, 1, 2, 0, 3, 0, 0, 0]);
    expect(delRows).toContainEqual([0, 2, 0, 2, 0, 0, 0, 0]);

    // P1-F9a: `>`-split per-chain RNA blocks preserve U without falling back to mismatch error
    const rna1 = 'GGCGUAAG';
    const rna2 = 'UUCGAUGCCA';
    const fastaSplitRna = `>q1\n${rna1}\n>h1\nAGCGUAAG\n>q2\n${rna2}\n>h2\nAUCGAUGCCA\n`;
    const parsedFastaRna = validateAndParseA3mText(fastaSplitRna, [rna1, rna2], { preserveUracil: true });
    expect(parsedFastaRna.wasPerChainBlocks).toBe(true);
    expect(parsedFastaRna.perChainA3ms).toHaveLength(2);
    expect(parsedFastaRna.query).toBe(`${rna1}${rna2}`);
    expect(parsedFastaRna.perChainA3ms![0]).toContain(rna1);
    expect(parsedFastaRna.perChainA3ms![1]).toContain(rna2);

    // P1-F9b: RNA containing unknown N is auto-detected as 'rna' (not misclassified as 'protein' turning U -> X)
    const rnaWithN = parseCandidatePolymerChains('NACGNUACGUN');
    expect(rnaWithN.chainKinds).toEqual(['rna']);
    expect(rnaWithN.polymerType).toBe('rna');
    expect(rnaWithN.chainSeqs).toEqual(['NACGNUACGUN']);

    const mixedWithN = parseCandidatePolymerChains('MKTAYIAKQR:NACGNUACGUN');
    expect(mixedWithN.chainKinds).toEqual(['protein', 'rna']);
    expect(mixedWithN.polymerType).toBe('mixed');
    expect(mixedWithN.chainSeqs).toEqual(['MKTAYIAKQR', 'NACGNUACGUN']);

    // P2-a: single-sequence and pure-RNA mmseqs2 (keptSeqs=0) preserve U on multi-chain RNA & mixed complexes
    const spyMmseqs = vi.fn();
    const mmseqsApi: MmseqsApi = {
      generateMmseqs2Msa: spyMmseqs,
      generateMmseqs2ComplexMsa: spyMmseqs,
      expandSearchedChains: mmseqsMod.expandSearchedChains,
      mergeSearchedChains: mmseqsMod.mergeSearchedChains,
      singleSequenceA3m: mmseqsMod.singleSequenceA3m,
      parseA3m: a3mMod.parseA3m,
      graphFamily: manifestsMod.graphFamily,
    };

    const singleRnaComplex = await resolveMsaForCandidate({
      msaMode: 'single',
      modelKey: 'nucleo1',
      chainSeqs: [rna1, rna2],
      chainIds: ['A', 'B'],
      chainKinds: ['rna', 'rna'],
      mmseqsApi,
    });
    expect(singleRnaComplex.af3Alignment).toBeNull();
    expect(singleRnaComplex.a3m).toContain(`${rna1}${rna2}`);
    expect(singleRnaComplex.a3m).not.toContain(rna1.replaceAll('U', 'C'));

    const pureRnaMmseqs = await resolveMsaForCandidate({
      msaMode: 'mmseqs2',
      modelKey: 'nucleo1',
      chainSeqs: [rna1, rna2],
      chainIds: ['A', 'B'],
      chainKinds: ['rna', 'rna'],
      mmseqsApi,
    });
    expect(spyMmseqs).not.toHaveBeenCalled();
    expect(pureRnaMmseqs.af3Alignment).toBeNull();
    expect(pureRnaMmseqs.offMask).toEqual([true, true]);
    expect(pureRnaMmseqs.a3m).toContain(`${rna1}${rna2}`);
    expect(pureRnaMmseqs.a3m).not.toContain(rna2.replaceAll('U', 'C'));
  });

  it('vendored af3BatchFromA3m(NUCLEO1) selects C1’ representative atoms [11,11,11,12,12,12] on NACGNTACGTN:NACGNUACGUN', async () => {
    const batchModPath = '../../../static/vendor/localfold/shared/af3/featurise/batch.js';
    const dialectModPath = '../../../static/vendor/localfold/shared/af3/dialect.js';
    const [{ af3BatchFromA3m }, { ALPHAFOLD3, NUCLEO1, PROTENIX2, featuriserDialect }] = await Promise.all([
      import(/* @vite-ignore */ batchModPath),
      import(/* @vite-ignore */ dialectModPath),
    ]);

    const seq = 'NACGNTACGTN:NACGNUACGUN';
    const nTokenIndices = [0, 4, 10, 11, 15, 21];
    const slotOf = (b: { tokenAtomsToPseudoBeta: { indices: ArrayLike<number> }; dense: number }, tok: number) =>
      Number(b.tokenAtomsToPseudoBeta.indices[tok]) - tok * b.dense;

    const { batch: nucleoBatch } = af3BatchFromA3m(seq, null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ['dna', 'rna'],
      modelName: 'nucleo1',
    });
    expect(nTokenIndices.map((t) => slotOf(nucleoBatch, t))).toEqual([11, 11, 11, 12, 12, 12]);

    // Stock AF3 & Protenix-2 remain unchanged (5'/internal/3' P/O5' slots [0, 1, 1, 0, 1, 1])
    for (const dialect of [ALPHAFOLD3, PROTENIX2]) {
      const { batch } = af3BatchFromA3m(seq, null, {
        ...featuriserDialect(dialect),
        chainKinds: ['dna', 'rna'],
      });
      expect(nTokenIndices.map((t) => slotOf(batch, t))).toEqual([0, 1, 1, 0, 1, 1]);
    }
  });
});
