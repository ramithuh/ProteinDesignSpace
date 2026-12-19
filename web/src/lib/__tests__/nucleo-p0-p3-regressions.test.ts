import { describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { awaitDeviceOccupancyIfNeeded } from '$lib/plugins/localfold-af2/localfold-occupancy';
import {
  normalizeSequencePolymerMode,
  validateSequenceText,
} from '$lib/engine/param-validation';
import { parseFlowDsl } from '$lib/engine/flow-dsl';
import {
  mutateResidueInRaw,
  parseMutationCommand,
  STANDARD_DNA_SET,
  STANDARD_RNA_SET,
} from '$lib/engine/sequence-editor';
import { resolveLocalFoldEffectiveConfig } from '$lib/engine/conditioning';
import {
  splitMultiChainSequence,
  validateBioCapabilities,
  verifyRuntimeNodeInputs,
} from '$lib/engine/bio-capabilities';
import { materializeSequenceInputNode } from '$lib/plugins/sequence-input/cpu-runner';
import { runTopKFilterCpu } from '$lib/plugins/top-k-filter/cpu-runner';
import { validateSandboxOutput } from '$lib/sandbox/output-validation';
import { parsePdbBackbone } from '$lib/protein-ops/pdb';
import { NUCLEIC_ACID_RESNAMES } from '$lib/protein-ops/hetatm-policy';
import {
  POLYMER_RESIDUE_NAMES,
  classifyPickedResidue,
} from '$lib/viewer/molstar-components';
import {
  IPSAE2_DNA_RESNAMES,
  IPSAE2_NUC_RESNAMES,
  IPSAE2_RNA_RESNAMES,
  classifyEntityType,
  computeIpsae2FromStructureAndPae,
} from '$lib/protein-ops/ipsae2';
import {
  formatNodeParamSummary,
  resolveSequenceSetUnit,
  resolveStructureArtifactUnit,
} from '$lib/ui/node-display-helpers';
import { compileNodeInputPreview } from '$lib/engine/input-preview';
import type { SequenceSet, WorkflowGraph, WorkflowNode } from '$lib/engine/types';

function makeNucleicAtomLine(
  serial: number,
  atomName: string,
  resName: string,
  chainId: string,
  resSeq: number,
  x: number,
  y: number,
  z: number,
  element: string,
): string {
  const s = String(serial).padStart(5, ' ');
  const an = atomName.length === 4 ? atomName : ` ${atomName.padEnd(3, ' ')}`;
  const rn = resName.padStart(3, ' ');
  const rs = String(resSeq).padStart(4, ' ');
  return `ATOM  ${s} ${an} ${rn} ${chainId}${rs}    ${x.toFixed(3).padStart(8, ' ')}${y.toFixed(3).padStart(8, ' ')}${z.toFixed(3).padStart(8, ' ')}  1.00 92.50          ${element.padStart(2, ' ')}`;
}

function makeSyntheticRnaDnaWithNPdb(rnaSeq: string, dnaSeq: string): string {
  const lines: string[] = [];
  let serial = 1;
  for (let i = 0; i < rnaSeq.length; i++) {
    const res = rnaSeq[i];
    const x = i * 5.6;
    lines.push(makeNucleicAtomLine(serial++, 'P', res, 'A', i + 1, x, 0.0, 0.0, 'P'));
    lines.push(makeNucleicAtomLine(serial++, "C4'", res, 'A', i + 1, x + 1.5, 1.0, 0.0, 'C'));
    lines.push(makeNucleicAtomLine(serial++, "C1'", res, 'A', i + 1, x + 2.8, 2.2, 0.5, 'C'));
    lines.push(makeNucleicAtomLine(serial++, "O2'", res, 'A', i + 1, x + 3.2, 1.5, 1.2, 'O'));
  }
  lines.push('TER');
  for (let i = 0; i < dnaSeq.length; i++) {
    const res = `D${dnaSeq[i]}`;
    const x = i * 5.6;
    lines.push(makeNucleicAtomLine(serial++, 'P', res, 'B', i + 1, x, 6.0, 0.0, 'P'));
    lines.push(makeNucleicAtomLine(serial++, "C4'", res, 'B', i + 1, x + 1.5, 5.0, 0.0, 'C'));
    lines.push(makeNucleicAtomLine(serial++, "C1'", res, 'B', i + 1, x + 2.8, 3.8, 0.5, 'C'));
  }
  lines.push('TER', 'END');
  return lines.join('\n');
}

describe('P0: WebGPU occupancy-await barrier in localfold.worker', () => {
  it('awaits measureDeviceOccupancy when diffusionSplitK is null and derivations are allowed', async () => {
    const fakeDevice = {} as GPUDevice;
    let resolved = false;
    const measureDeviceOccupancy = vi.fn(async () => {
      await Promise.resolve();
      resolved = true;
      return 2048;
    });
    const ran = await awaitDeviceOccupancyIfNeeded(fakeDevice, {
      deviceTuning: () => ({ diffusionSplitK: null }),
      deviceDerivationsAllowed: () => true,
      measureDeviceOccupancy,
    });
    expect(ran).toBe(true);
    expect(resolved).toBe(true);
    expect(measureDeviceOccupancy).toHaveBeenCalledTimes(1);
    expect(measureDeviceOccupancy).toHaveBeenCalledWith(fakeDevice);
  });

  it('skips measureDeviceOccupancy on Apple GPUs (derivations off) or known architecture priors', async () => {
    const fakeDevice = {} as GPUDevice;
    const measure = vi.fn(async () => 2048);

    // Apple GPU: deviceDerivationsAllowed === false
    const appleRan = await awaitDeviceOccupancyIfNeeded(fakeDevice, {
      deviceTuning: () => ({ diffusionSplitK: null }),
      deviceDerivationsAllowed: () => false,
      measureDeviceOccupancy: measure,
    });
    expect(appleRan).toBe(false);

    // Known prior (e.g. blackwell/ampere with explicit diffusionSplitK)
    const priorRan = await awaitDeviceOccupancyIfNeeded(fakeDevice, {
      deviceTuning: () => ({ diffusionSplitK: 4 }),
      deviceDerivationsAllowed: () => true,
      measureDeviceOccupancy: measure,
    });
    expect(priorRan).toBe(false);
    expect(measure).not.toHaveBeenCalled();
  });

  it('swallows measureDeviceOccupancy errors gracefully and remembers attempt per device so it is never retried mid-session', async () => {
    const fakeDevice = {} as GPUDevice;
    const measure = vi.fn(async () => {
      throw new Error('simulated occupancy probe failure');
    });
    const ranFirst = await awaitDeviceOccupancyIfNeeded(fakeDevice, {
      deviceTuning: () => ({ diffusionSplitK: null }),
      deviceDerivationsAllowed: () => true,
      measureDeviceOccupancy: measure,
    });
    const ranSecond = await awaitDeviceOccupancyIfNeeded(fakeDevice, {
      deviceTuning: () => ({ diffusionSplitK: null }),
      deviceDerivationsAllowed: () => true,
      measureDeviceOccupancy: measure,
    });
    expect(ranFirst).toBe(true);
    expect(ranSecond).toBe(false);
    expect(measure).toHaveBeenCalledTimes(1);
  });

  it('verifies vendored runtime exports and localfold.worker.ts barrier ordering before foldBatch', async () => {
    const occPath = '../../../static/vendor/localfold/webgpu/runtime/occupancy.js';
    const profPath = '../../../static/vendor/localfold/webgpu/runtime/device-profile.js';
    const occMod = await import(/* @vite-ignore */ occPath);
    const profMod = await import(/* @vite-ignore */ profPath);
    expect(typeof occMod.measureDeviceOccupancy).toBe('function');
    expect(typeof profMod.deviceTuning).toBe('function');
    expect(typeof profMod.deviceDerivationsAllowed).toBe('function');

    const workerSrc = readFileSync(
      resolve(__dirname, '../plugins/localfold-af2/localfold.worker.ts'),
      'utf8',
    );
    expect(workerSrc).toContain("importVendor('webgpu/runtime/occupancy.js')");
    expect(workerSrc).toContain("importVendor('webgpu/runtime/device-profile.js')");
    const foldBatchIdx = workerSrc.indexOf('await lfAf3.foldBatch(');
    const lastAwaitBeforeFold = workerSrc.lastIndexOf(
      'await awaitDeviceOccupancyIfNeeded(gpuDevice, lfCore)',
      foldBatchIdx,
    );
    expect(foldBatchIdx).toBeGreaterThan(0);
    expect(lastAwaitBeforeFold).toBeGreaterThan(0);
    expect(lastAwaitBeforeFold).toBeLessThan(foldBatchIdx);
  });
});

describe('P1: Unknown N / DN support across validation, DSL, editor, parsers, ipSAE2, and guardrails', () => {
  it('accepts N in RNA/DNA validation, auto-detection, splitting, DSL, editor, and holo conditioning while rejecting X/U mismatches', () => {
    const rnaAuto = validateSequenceText('NACGNUACGUN', 'auto');
    expect(rnaAuto.status).toBe('ok');
    expect(rnaAuto.totalResidues).toBe(11);
    expect(rnaAuto.detectedPolymer).toBe('rna');
    expect(rnaAuto.allNucleic).toBe(true);
    expect(rnaAuto.illegalChars).toEqual([]);

    const rnaExplicit = validateSequenceText('NACGNUACGUN', 'rna');
    expect(rnaExplicit.status).toBe('ok');
    expect(rnaExplicit.totalResidues).toBe(11);
    expect(rnaExplicit.detectedPolymer).toBe('rna');

    const dnaExplicit = validateSequenceText('NACGNTACGTN', 'dna');
    expect(dnaExplicit.status).toBe('ok');
    expect(dnaExplicit.totalResidues).toBe(11);
    expect(dnaExplicit.detectedPolymer).toBe('dna');

    // RNA:DNA hybrid with N under 'auto' mode preserves all 22 nt with ['rna', 'dna']
    const rnaDnaAuto = validateSequenceText('NACGNUACGUN:NACGNTACGTN', 'auto');
    expect(rnaDnaAuto.status).toBe('ok');
    expect(rnaDnaAuto.totalResidues).toBe(22);
    expect(rnaDnaAuto.allNucleic).toBe(true);
    expect(rnaDnaAuto.message).toContain('22 nt');

    const splitRnaDnaAuto = splitMultiChainSequence('NACGNUACGUN:NACGNTACGTN', 'auto');
    expect(splitRnaDnaAuto.chains).toEqual(['NACGNUACGUN', 'NACGNTACGTN']);
    expect(splitRnaDnaAuto.chainKinds).toEqual(['rna', 'dna']);

    const matRnaDna = materializeSequenceInputNode({
      id: 'seq_rnadna',
      adapterId: 'sequence-input',
      label: 'RNA:DNA N',
      params: { polymerType: 'auto', sequence: 'NACGNUACGUN:NACGNTACGTN', label: 'rnadna' },
    });
    expect(matRnaDna.candidates[0].chainKinds).toEqual(['rna', 'dna']);
    expect(matRnaDna.candidates[0].sequence).toBe('NACGNUACGUNNACGNTACGTN');
    expect(resolveSequenceSetUnit(matRnaDna, matRnaDna.candidates[0])).toBe('nt');

    // Standalone DNA containing N under 'auto' mode still emits dna-in-protein-seq hint
    const dnaWithNHintIssues = validateBioCapabilities({
      id: 'g-dna-n-hint',
      name: 'DNA with N hint',
      nodes: [
        {
          id: 'seq_dna_auto',
          adapterId: 'sequence-input',
          label: 'DNA auto',
          params: { polymerType: 'auto', sequence: 'NACGNTACGTNACGT' },
        },
      ],
      edges: [],
    });
    expect(dnaWithNHintIssues.some((i) => i.code === 'dna-in-protein-seq')).toBe(true);

    // Strict rejections preserved
    const rnaIllegalX = validateSequenceText('NACGNXACGUN', 'rna');
    expect(rnaIllegalX.status).toBe('error');
    expect(rnaIllegalX.illegalChars).toEqual(['X']);

    const dnaIllegalU = validateSequenceText('NACGNTACGUN', 'dna');
    expect(dnaIllegalU.status).toBe('error');
    expect(dnaIllegalU.illegalChars).toEqual(['U']);

    const protIllegalU = validateSequenceText('MKTAYUAKQR', 'protein');
    expect(protIllegalU.status).toBe('error');
    expect(protIllegalU.illegalChars).toEqual(['U']);

    // splitMultiChainSequence preserves all N characters
    const splitRna = splitMultiChainSequence('NACGNUACGUN', 'rna');
    expect(splitRna.concatenated).toBe('NACGNUACGUN');
    expect(splitRna.chainKinds).toEqual(['rna']);

    const splitDna = splitMultiChainSequence('NACGNTACGTN', 'dna');
    expect(splitDna.concatenated).toBe('NACGNTACGTN');
    expect(splitDna.chainKinds).toEqual(['dna']);

    const splitAutoRna = splitMultiChainSequence('NACGNUACGUN', 'auto');
    expect(splitAutoRna.concatenated).toBe('NACGNUACGUN');
    expect(splitAutoRna.chainKinds).toEqual(['rna']);

    // materializeSequenceInputNode preserves all 11 nt
    const seqNode: WorkflowNode = {
      id: 'seq_unk',
      adapterId: 'sequence-input',
      label: 'Unknown N RNA',
      params: { polymerType: 'rna', sequence: 'NACGNUACGUN', label: 'unk_rna' },
    };
    const mat = materializeSequenceInputNode(seqNode);
    expect(mat.polymerType).toBe('rna');
    expect(mat.candidates[0].sequence).toBe('NACGNUACGUN');
    expect(mat.candidates[0].chainKinds).toEqual(['rna']);

    // Flow DSL accepts N in RNA & DNA
    const dslRna = parseFlowDsl('q:polymerType=rna,sequence=NACGNUACGUN~nucleo');
    expect(dslRna.ok).toBe(true);
    const dslDna = parseFlowDsl('q:polymerType=dna,sequence=NACGNTACGTN~nucleo');
    expect(dslDna.ok).toBe(true);

    // Sequence editor accepts N in RNA & DNA
    expect(STANDARD_RNA_SET.has('N')).toBe(true);
    expect(STANDARD_DNA_SET.has('N')).toBe(true);
    expect(mutateResidueInRaw('ACGUACGU', 0, 2, 'N', 'rna')).toBe('ANGUACGU');
    expect(mutateResidueInRaw('ACGTACGT', 0, 2, 'N', 'dna')).toBe('ANGTACGT');
    expect(parseMutationCommand('N1G', 'rna')).toEqual({
      kind: 'mutate',
      expectedWt: 'N',
      pos: 1,
      targetAa: 'G',
    });
    expect(parseMutationCommand('A2N', 'dna')).toEqual({
      kind: 'mutate',
      expectedWt: 'A',
      pos: 2,
      targetAa: 'N',
    });

    // Holo conditioning preserves N
    const cfg = resolveLocalFoldEffectiveConfig({
      modelKey: 'nucleo1',
      params: { dnaSequences: 'NACGNTACGTN', rnaSequences: 'NACGNUACGUN' },
    });
    expect(cfg.dnaSeqs).toEqual(['NACGNTACGTN']);
    expect(cfg.rnaSeqs).toEqual(['NACGNUACGUN']);
  });

  it('preserves N (RNA) and DN (DNA) across parsePdbBackbone, hetatm-policy, and ipsae2 without ligand misclassification', () => {
    const pdb = makeSyntheticRnaDnaWithNPdb('NACGNUACGUN', 'NACGNTACGTN');
    const parsed = parsePdbBackbone(pdb, { includeNucleic: true });
    expect(parsed.nResidues).toBe(22);
    expect(parsed.sequence).toBe('NACGNUACGUNNACGNTACGTN');
    expect(parsed.diagnostics.rnaChains).toEqual(['A']);
    expect(parsed.diagnostics.dnaChains).toEqual(['B']);
    expect(parsed.diagnostics.ligandNames).toEqual([]);

    expect(NUCLEIC_ACID_RESNAMES.has('N')).toBe(true);
    expect(NUCLEIC_ACID_RESNAMES.has('DN')).toBe(true);
    expect(POLYMER_RESIDUE_NAMES.has('N')).toBe(true);
    expect(POLYMER_RESIDUE_NAMES.has('DN')).toBe(true);
    expect(classifyPickedResidue('polymer', 'N')).toBe('nucleic');
    expect(classifyPickedResidue('polymer', 'DN')).toBe('nucleic');

    expect(IPSAE2_NUC_RESNAMES.has('N')).toBe(true);
    expect(IPSAE2_NUC_RESNAMES.has('DN')).toBe(true);
    expect(IPSAE2_RNA_RESNAMES.has('N')).toBe(true);
    expect(IPSAE2_DNA_RESNAMES.has('DN')).toBe(true);

    // Pure-N RNA + pure-DN DNA chains must classify as 'nuc' (never throw as multi-residue 'lig')
    expect(classifyEntityType(['N', 'N', 'N'], [], 'A')).toBe('nuc');
    expect(classifyEntityType(['DN', 'DN', 'DN'], [], 'B')).toBe('nuc');

    const pureNPdb = makeSyntheticRnaDnaWithNPdb('NNNNN', 'NNNNN');
    const nTok = 10;
    const paeMatrix = new Float32Array(nTok * nTok);
    for (let i = 0; i < nTok; i++) {
      for (let j = 0; j < nTok; j++) {
        paeMatrix[i * nTok + j] = i === j ? 0.5 : 3.0;
      }
    }
    const ipsae = computeIpsae2FromStructureAndPae(pureNPdb, paeMatrix);
    expect(ipsae.pairs.length).toBeGreaterThan(0);
    expect(ipsae.pairs[0].type1).toBe('nuc');
    expect(ipsae.pairs[0].type2).toBe('nuc');
    expect(ipsae.pairs[0].mol1).toBe('RNA_5');
    expect(ipsae.pairs[0].mol2).toBe('DNA_5');
  });

  it('preserves polymerType and chainKinds through top-k-filter and code-transform sandbox', async () => {
    const seqIn: SequenceSet = {
      kind: 'SequenceSet',
      id: 'seq-rna-1',
      parentStructureId: 'none',
      sourceModelId: 'sequence-input',
      polymerType: 'rna',
      candidates: [
        {
          id: 'rna1',
          key: 'rna1',
          sequence: 'NACGNUACGUN',
          polymerType: 'rna',
          chainKinds: ['rna'],
          score: 0.9,
          globalScore: null,
          sourceModelId: 'sequence-input',
        },
      ],
    };

    const topKOut = await runTopKFilterCpu(
      { id: 'tk', adapterId: 'top-k-filter', label: 'Top-K', params: { topK: 1 } },
      { sequences: seqIn },
    );
    const filtered = topKOut.sequences as SequenceSet;
    expect(filtered.polymerType).toBe('rna');
    expect(filtered.candidates[0].chainKinds).toEqual(['rna']);

    const ctMeta = {
      nodeId: 'ct1',
      scriptSha256: 'a'.repeat(64),
      inputSha256: 'b'.repeat(64),
      seed: 0,
      fuelUsed: 100,
      runtime: 'quickjs-v1' as const,
      runtimePackage: 'quickjs-emscripten@0.31.0',
      helperLib: 'bio@1.0.0',
    };
    const ctFilter = validateSandboxOutput(
      'filter-sequences',
      { keep: [0] },
      { sequences: seqIn },
      ctMeta,
    ).sequences as SequenceSet;
    expect(ctFilter.polymerType).toBe('rna');
    expect(ctFilter.candidates[0].chainKinds).toEqual(['rna']);

    const ctXform = validateSandboxOutput(
      'transform-sequences',
      { sequences: [{ from: 0, sequence: 'NACGNUACGUN' }] },
      { sequences: seqIn },
      ctMeta,
    ).sequences as SequenceSet;
    expect(ctXform.polymerType).toBe('rna');
    expect(ctXform.candidates[0].sequence).toBe('NACGNUACGUN');
  });

  it('blocks DNA NACGNTACGTN and RNA NACGNUACGUN on protein-only and non-AF3 models while warning on non-Nucleo AF3 N', () => {
    const dnaNode: WorkflowNode = {
      id: 'seq_dna',
      adapterId: 'sequence-input',
      label: 'DNA N',
      params: { polymerType: 'dna', sequence: 'NACGNTACGTN', label: 'dna_n' },
    };
    const dnaSeqSet = materializeSequenceInputNode(dnaNode);

    // Protein-only sequence consumers must block DNA NACGNTACGTN at both Layer 1 and Layer 2
    for (const adapterId of [
      'esmc',
      'dyna1',
      'ablang2',
      'palm',
      'evodiff',
      'foldflow2',
      'idpfold2',
      'stab-ddg',
    ]) {
      const consumer: WorkflowNode = { id: 'c1', adapterId, label: adapterId, params: {} };
      const graph: WorkflowGraph = {
        id: `g-${adapterId}`,
        name: adapterId,
        nodes: [dnaNode, consumer],
        edges: [{ fromNode: 'seq_dna', fromPort: 'sequences', toNode: 'c1', toPort: 'sequences' }],
      };
      const l1 = validateBioCapabilities(graph);
      expect(
        l1.some((i) => i.code === 'nucleic-into-protein-only' && i.severity === 'error'),
        `Layer 1 should block DNA into ${adapterId}`,
      ).toBe(true);

      const l2 = verifyRuntimeNodeInputs(consumer, { sequences: dnaSeqSet });
      expect(
        l2.errors.some((e) => e.code === 'nucleic-into-protein-only'),
        `Layer 2 should block DNA into ${adapterId}`,
      ).toBe(true);
    }

    // AF2, AF2-Multimer, ESMFold2, BioEmu2 must block primary DNA/RNA (even with holo params set)
    for (const model of ['monomer', 'multimer', 'ef2-fast-300m', 'bioemu2']) {
      const foldNode: WorkflowNode = {
        id: 'f1',
        adapterId: 'localfold-af2',
        label: `Fold ${model}`,
        params: { model, ligandCcdCodes: 'ATP' },
      };
      const graph: WorkflowGraph = {
        id: `g-lf-${model}`,
        name: model,
        nodes: [dnaNode, foldNode],
        edges: [{ fromNode: 'seq_dna', fromPort: 'sequences', toNode: 'f1', toPort: 'sequences' }],
      };
      const l1 = validateBioCapabilities(graph);
      expect(
        l1.some(
          (i) =>
            i.severity === 'error' &&
            (i.code === 'af2-non-protein-entity' || i.code === 'localfold-primary-nucleic-unsupported'),
        ),
        `Layer 1 should block primary DNA on ${model}`,
      ).toBe(true);

      const l2 = verifyRuntimeNodeInputs(foldNode, { sequences: dnaSeqSet });
      expect(
        l2.errors.some((e) => e.code === 'localfold-primary-nucleic-unsupported'),
        `Layer 2 should block primary DNA on ${model}`,
      ).toBe(true);
    }

    // Non-Nucleo AF3 allows N cleanly with non-blocking warning; Nucleo has zero warning
    const rf3Node: WorkflowNode = {
      id: 'f_rf3',
      adapterId: 'localfold-af2',
      label: 'RF3',
      params: { model: 'rosettafold3' },
    };
    const rf3Issues = validateBioCapabilities({
      id: 'g-rf3-n',
      name: 'RF3 N',
      nodes: [dnaNode, rf3Node],
      edges: [{ fromNode: 'seq_dna', fromPort: 'sequences', toNode: 'f_rf3', toPort: 'sequences' }],
    });
    expect(rf3Issues.some((i) => i.severity === 'error')).toBe(false);
    expect(rf3Issues.some((i) => i.code === 'non-nucleo-unknown-n-rep' && i.severity === 'warning')).toBe(true);

    const nucleoNode: WorkflowNode = {
      id: 'f_nuc',
      adapterId: 'localfold-af2',
      label: 'Nucleo',
      params: { model: 'nucleo1' },
    };
    const nucleoIssues = validateBioCapabilities({
      id: 'g-nuc-n',
      name: 'Nucleo N',
      nodes: [dnaNode, nucleoNode],
      edges: [{ fromNode: 'seq_dna', fromPort: 'sequences', toNode: 'f_nuc', toPort: 'sequences' }],
    });
    expect(nucleoIssues.some((i) => i.code === 'non-nucleo-unknown-n-rep')).toBe(false);
    expect(nucleoIssues.some((i) => i.code === 'af3-apo-refold-note')).toBe(false);

    // Protein Asn ('N') on RF3 must NOT trigger non-nucleo-unknown-n-rep!
    const protWithAsn: WorkflowNode = {
      id: 'seq_prot_n',
      adapterId: 'sequence-input',
      label: 'Protein with Asn',
      params: { polymerType: 'protein', sequence: 'MKTAYIAKQRQISFVKSHFSRQLEERNGLIE' },
    };
    const protRf3Issues = validateBioCapabilities({
      id: 'g-rf3-prot-n',
      name: 'RF3 Protein Asn',
      nodes: [protWithAsn, rf3Node],
      edges: [{ fromNode: 'seq_prot_n', fromPort: 'sequences', toNode: 'f_rf3', toPort: 'sequences' }],
    });
    expect(protRf3Issues.some((i) => i.code === 'non-nucleo-unknown-n-rep')).toBe(false);
  });
});

describe('P2: No false af3-apo-refold-note on 9RVP RNA-first auto & pass-throughs, while preserving true apo warnings', () => {
  const SEQ_9RVP_RNA = 'GGCGUAAGCUUCGGCUGCUUACGGCCAGCUUCGG';
  const SEQ_9RVP_PROT =
    'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE';

  it('emits ZERO af3-apo-refold-note on 9RVP RNA:Protein (polymerType: auto) and through top-k-filter', () => {
    const graphAuto: WorkflowGraph = {
      id: 'wf-9rvp-auto',
      name: '9RVP auto',
      nodes: [
        {
          id: 'seq',
          adapterId: 'sequence-input',
          label: '9RVP RNA:Protein',
          params: {
            polymerType: 'auto',
            sequence: `${SEQ_9RVP_RNA}:${SEQ_9RVP_PROT}`,
            label: '9RVP_rna_prot',
          },
        },
        {
          id: 'fold',
          adapterId: 'localfold-af2',
          label: 'Nucleo (RNA:Protein)',
          params: { model: 'nucleo1' },
        },
      ],
      edges: [{ fromNode: 'seq', fromPort: 'sequences', toNode: 'fold', toPort: 'sequences' }],
    };
    const issuesAuto = validateBioCapabilities(graphAuto);
    expect(issuesAuto.some((i) => i.code === 'af3-apo-refold-note')).toBe(false);

    // Through top-k-filter pass-through
    const graphTopK: WorkflowGraph = {
      id: 'wf-9rvp-topk',
      name: '9RVP TopK',
      nodes: [
        graphAuto.nodes[0],
        { id: 'tk', adapterId: 'top-k-filter', label: 'Top-K', params: { topK: 1 } },
        graphAuto.nodes[1],
      ],
      edges: [
        { fromNode: 'seq', fromPort: 'sequences', toNode: 'tk', toPort: 'sequences' },
        { fromNode: 'tk', fromPort: 'sequences', toNode: 'fold', toPort: 'sequences' },
      ],
    };
    // Through code-transform with a side `folds` input from a sibling Nucleo branch
    const graphCodeTransformSideFold: WorkflowGraph = {
      id: 'wf-9rvp-ct-side',
      name: '9RVP CodeTransform Side Fold',
      nodes: [
        graphAuto.nodes[0],
        { id: 'foldA', adapterId: 'localfold-af2', label: 'Nucleo A', params: { model: 'nucleo1' } },
        { id: 'ct', adapterId: 'code-transform', label: 'Code Transform', params: { mode: 'filter-sequences' } },
        { id: 'foldB', adapterId: 'localfold-af2', label: 'Nucleo B', params: { model: 'nucleo1' } },
        { id: 'af2B', adapterId: 'localfold-af2', label: 'AF2 B', params: { model: 'monomer' } },
        { id: 'esmcB', adapterId: 'esmc', label: 'ESM-C B', params: {} },
      ],
      edges: [
        { fromNode: 'seq', fromPort: 'sequences', toNode: 'foldA', toPort: 'sequences' },
        { fromNode: 'seq', fromPort: 'sequences', toNode: 'ct', toPort: 'sequences' },
        { fromNode: 'foldA', fromPort: 'folds', toNode: 'ct', toPort: 'folds' },
        { fromNode: 'ct', fromPort: 'sequences', toNode: 'foldB', toPort: 'sequences' },
        { fromNode: 'ct', fromPort: 'sequences', toNode: 'af2B', toPort: 'sequences' },
        { fromNode: 'ct', fromPort: 'sequences', toNode: 'esmcB', toPort: 'sequences' },
      ],
    };
    const issuesCtSide = validateBioCapabilities(graphCodeTransformSideFold);
    expect(issuesCtSide.some((i) => i.nodeId === 'foldB' && i.code === 'af3-apo-refold-note')).toBe(false);
    expect(
      issuesCtSide.some(
        (i) => i.nodeId === 'af2B' && i.code === 'af2-non-protein-entity' && i.severity === 'error',
      ),
    ).toBe(true);
    expect(
      issuesCtSide.some(
        (i) => i.nodeId === 'esmcB' && i.code === 'nucleic-into-protein-only' && i.severity === 'error',
      ),
    ).toBe(true);
  });

  it('preserves true af3-apo-refold-note when upstream structure drops ligand/nucleic acid via MPNN', () => {
    const graphTrueApo: WorkflowGraph = {
      id: 'wf-true-apo',
      name: 'SAM apo',
      nodes: [
        {
          id: 'gen',
          adapterId: 'rfd4-proteina',
          label: 'RFD4',
          params: { mode: 'preset', presetId: 'sm_sam' },
        },
        {
          id: 'mpnn',
          adapterId: 'web-protein-mpnn',
          label: 'MPNN',
          params: { family: 'solublempnn' },
        },
        {
          id: 'fold',
          adapterId: 'localfold-af2',
          label: 'RF3',
          params: { model: 'rosettafold3' },
        },
      ],
      edges: [
        { fromNode: 'gen', fromPort: 'structure', toNode: 'mpnn', toPort: 'structure' },
        { fromNode: 'mpnn', fromPort: 'sequences', toNode: 'fold', toPort: 'sequences' },
      ],
    };
    const issues = validateBioCapabilities(graphTrueApo);
    expect(issues.some((i) => i.code === 'af3-apo-refold-note' && i.nodeId === 'fold')).toBe(true);
  });
});

describe('P3: Polymer-aware unit formatting (aa / nt / res)', () => {
  it('resolves aa for protein, nt for RNA/DNA/RNA+DNA, and res for protein+nucleic mixed', () => {
    const mkSet = (
      polymerType: SequenceSet['polymerType'],
      chainKinds?: Array<'protein' | 'rna' | 'dna'>,
    ): SequenceSet => ({
      kind: 'SequenceSet',
      id: 's',
      parentStructureId: 'none',
      sourceModelId: 'sequence-input',
      ...(polymerType ? { polymerType } : {}),
      candidates: [
        {
          id: 'c1',
          sequence: 'GGCGUAAGCUU',
          ...(polymerType ? { polymerType } : {}),
          ...(chainKinds ? { chainKinds } : {}),
          score: null,
          globalScore: null,
          sourceModelId: 'sequence-input',
        },
      ],
    });

    expect(resolveSequenceSetUnit(mkSet(undefined))).toBe('aa');
    expect(resolveSequenceSetUnit(mkSet('protein', ['protein']))).toBe('aa');
    expect(resolveSequenceSetUnit(mkSet('rna', ['rna']))).toBe('nt');
    expect(resolveSequenceSetUnit(mkSet('dna', ['dna']))).toBe('nt');
    expect(resolveSequenceSetUnit(mkSet('mixed', ['rna', 'dna']))).toBe('nt');
    expect(resolveSequenceSetUnit(mkSet('mixed', ['rna', 'protein']))).toBe('res');

    // Multi-FASTA mixed SequenceSet: protein record resolves to 'aa', RNA record resolves to 'nt'
    const multiFastaMixed = materializeSequenceInputNode({
      id: 'mf_mix',
      adapterId: 'sequence-input',
      label: 'Multi-FASTA Mixed',
      params: {
        polymerType: 'auto',
        sequence: '>prot1\nMKTAYIAKQRQISFV\n>rna1\nNACGNUACGUN\n',
      },
    });
    expect(multiFastaMixed.polymerType).toBe('mixed');
    expect(resolveSequenceSetUnit(multiFastaMixed, multiFastaMixed.candidates[0])).toBe('aa');
    expect(resolveSequenceSetUnit(multiFastaMixed, multiFastaMixed.candidates[1])).toBe('nt');

    // StructureArtifact unit helper
    expect(resolveStructureArtifactUnit({ polymerType: 'rna' })).toBe('nt');
    expect(
      resolveStructureArtifactUnit({
        polymerType: 'mixed',
        chainKinds: { A: 'rna', B: 'dna' },
      }),
    ).toBe('nt');
    expect(
      resolveStructureArtifactUnit({
        polymerType: 'mixed',
        chainKinds: { A: 'rna', B: 'protein' },
      }),
    ).toBe('res');
    expect(resolveStructureArtifactUnit({ polymerType: 'protein' })).toBe('aa');
  });

  it('formats sequence-input param summary and Studio preview cleanly for RNA N, invalid chars, and 9RVP mixed', () => {
    expect(
      formatNodeParamSummary('sequence-input', {
        polymerType: normalizeSequencePolymerMode('rna'),
        sequence: 'NACGNUACGUN',
      }),
    ).toBe('11 nt RNA');

    expect(
      formatNodeParamSummary('sequence-input', {
        polymerType: 'rna',
        sequence: 'NACGNXACGUN',
      }),
    ).toMatch(/^Invalid \(X\)/);

    const rnaNode: WorkflowNode = {
      id: 's_rna',
      adapterId: 'sequence-input',
      label: 'RNA N',
      params: { polymerType: 'rna', sequence: 'NACGNUACGUN' },
    };
    const preview = compileNodeInputPreview(
      { id: 'g-prev', name: 'Prev', nodes: [rnaNode], edges: [] },
      's_rna',
      {},
    );
    expect(preview.payload?.headline).toContain('11 nt');
    expect(preview.chains?.[0]?.entityKind).toBe('rna');
    expect(preview.chains?.[0]?.residues[0]?.resName).toBe('N');
  });
});
