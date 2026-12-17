import { describe, expect, it } from 'vitest';
import {
  parseMmcifBackbone,
  parsePdbBackbone,
  parsePolymerBackbone,
  parseStructureText,
} from '$lib/protein-ops/pdb';
import { computeGeometryStats, computeRnaTmD0, kabschAlign } from '$lib/protein-ops/kabsch';
import { validateSequenceText } from '$lib/engine/param-validation';
import { materializeSequenceInputNode } from '$lib/plugins/sequence-input/cpu-runner';
import { runPdbInputCpu } from '$lib/plugins/pdb-input/cpu-runner';
import { parseCandidatePolymerChains, validateAndParseA3mText } from '$lib/engine/localfold-msa';
import { LOCALFOLD_MODEL_OPTIONS } from '$lib/engine/registry';
import { getLegacyModelCardForAdapter } from '$lib/engine/model-cards';
import { CATALOG_CATEGORIES } from '$lib/engine/catalog';
import { isLocalFoldTemplateCapable, localFoldTemplateFamily } from '$lib/engine/localfold-template';
import { resolveLocalFoldEffectiveConfig } from '$lib/engine/conditioning';
import { encodeGraphToFlow, parseFlowDsl } from '$lib/engine/flow-dsl';
import { validateBioCapabilities } from '$lib/engine/bio-capabilities';
import { summarizeArtifactForMcp } from '$lib/engine/mcp-live-bridge';
import type { FoldedStructure, StructureArtifact, WorkflowNode } from '$lib/engine/types';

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

  it('computes RNA geometry stats with 8.0 Å trace threshold and US-align RNA d0 superposition', () => {
    // 6-nt RNA trace spaced 5.8 Å apart (typical C1'-C1' distance; would be flagged as breaks under 4.5 Å protein threshold!)
    const coords = new Float32Array(6 * 3);
    for (let i = 0; i < 6; i++) {
      coords[i * 3 + 0] = i * 5.8;
      coords[i * 3 + 1] = Math.sin(i * 0.5) * 1.5;
      coords[i * 3 + 2] = Math.cos(i * 0.5) * 1.5;
    }
    const rnaGeom = computeGeometryStats(coords, undefined, undefined, undefined, {
      polymerType: 'rna',
    });
    expect(rnaGeom.length).toBe(6);
    expect(rnaGeom.chainBreaks).toBe(0);
    expect(rnaGeom.helixPct).toBe(0);
    expect(rnaGeom.sheetPct).toBe(0);
    expect(rnaGeom.coilPct).toBe(0);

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

    // Registry, config, template-free, model card, and catalog checks
    const opt = LOCALFOLD_MODEL_OPTIONS.find((m) => m.id === 'nucleo1');
    expect(opt).toBeDefined();
    expect(opt!.family).toBe('af3');
    expect(opt!.license).toBe('Apache-2.0');
    expect(opt!.pairChannels).toBe(128);
    expect(resolveLocalFoldEffectiveConfig({ modelKey: 'nucleo1' }).isAf3).toBe(true);
    expect(localFoldTemplateFamily('nucleo1')).toBe('none');
    expect(isLocalFoldTemplateCapable('nucleo1')).toBe(false);

    const card = getLegacyModelCardForAdapter('localfold-af2', { model: 'nucleo1' });
    expect(card).toBeDefined();
    expect(JSON.stringify(card)).toContain('Nucleo');
    expect(JSON.stringify(card)).toContain('7a2c381f48b2');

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
});
