import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { validateBioCapabilities, verifyRuntimeNodeInputs } from '$lib/engine/bio-capabilities';
import { normalizeToCollection } from '$lib/engine/collections';
import { buildComparisonState } from '$lib/engine/compare';
import { exportCollectionCsv } from '$lib/engine/export-collection';
import { parseFlowDsl } from '$lib/engine/flow-dsl';
import { compileNodeInputPreview } from '$lib/engine/input-preview';
import {
  prepareAf3AlignmentForBatch,
  resolveMsaForCandidate,
  validateAndParseA3mText,
  type MmseqsApi,
} from '$lib/engine/localfold-msa';
import {
  estimateRnaTemplateCoverage,
  parseRnaTemplateStructure,
  resolveAf3PolymerChainIds,
} from '$lib/engine/localfold-template';
import { inspectArtifactForMcp, summarizeArtifactForMcp } from '$lib/engine/mcp-live-bridge';
import type {
  DesignabilityMetrics,
  FoldedStructure,
  SequenceSet,
  StructureArtifact,
  WorkflowGraph,
} from '$lib/engine/types';
import { runPdbInputCpu } from '$lib/plugins/pdb-input/cpu-runner';
import { materializeSequenceInputNode } from '$lib/plugins/sequence-input/cpu-runner';
import { computeGeometryStats } from '$lib/protein-ops/kabsch';
import { computeFoldIpsae2Summary } from '$lib/protein-ops/ipsae2';

const REPO_ROOT = resolve(import.meta.dirname, '../../../..');

function pdbAtomLine(opts: {
  record?: 'ATOM' | 'HETATM';
  serial: number;
  atomName: string;
  resName: string;
  chain: string;
  resSeq: number;
  x: number;
  y: number;
  z: number;
  occ?: number;
  elem?: string;
}): string {
  const rec = (opts.record ?? 'ATOM').padEnd(6, ' ');
  const serial = String(opts.serial).padStart(5, ' ');
  const name = opts.atomName.length === 4 ? opts.atomName : ` ${opts.atomName.padEnd(3, ' ')}`;
  const res = opts.resName.padStart(3, ' ');
  const chain = opts.chain.slice(0, 1) || ' ';
  const seq = String(opts.resSeq).padStart(4, ' ');
  const x = opts.x.toFixed(3).padStart(8, ' ');
  const y = opts.y.toFixed(3).padStart(8, ' ');
  const z = opts.z.toFixed(3).padStart(8, ' ');
  const occ = (opts.occ ?? 1.0).toFixed(2).padStart(6, ' ');
  const bf = '50.00'.padStart(6, ' ');
  const el = (opts.elem ?? 'C').padStart(2, ' ');
  return `${rec}${serial} ${name} ${res} ${chain}${seq}    ${x}${y}${z}${occ}${bf}          ${el}  `;
}

function makeRnaChainLines(chain: string, count: number, startRes = 1, startSerial = 1, yOffset = 0): string[] {
  const bases = ['G', 'C', 'A', 'U'];
  const lines: string[] = [];
  let serial = startSerial;
  for (let i = 0; i < count; i++) {
    const resSeq = startRes + i;
    const base = bases[i % bases.length];
    const x = i * 5.6;
    lines.push(
      pdbAtomLine({ serial: serial++, atomName: 'P', resName: base, chain, resSeq, x, y: yOffset, z: 0, elem: 'P' }),
      pdbAtomLine({ serial: serial++, atomName: "C1'", resName: base, chain, resSeq, x, y: yOffset + 2.0, z: 0.5, elem: 'C' }),
      pdbAtomLine({ serial: serial++, atomName: "C3'", resName: base, chain, resSeq, x, y: yOffset + 1.0, z: 1.0, elem: 'C' }),
      pdbAtomLine({ serial: serial++, atomName: "C4'", resName: base, chain, resSeq, x, y: yOffset + 1.5, z: -0.5, elem: 'C' }),
    );
  }
  return lines;
}

function makeProteinChainLines(chain: string, count: number, startSerial = 1, yOffset = 15): string[] {
  const aas = ['ALA', 'GLY', 'VAL', 'LEU', 'SER', 'THR', 'LYS', 'ASP'];
  const lines: string[] = [];
  let serial = startSerial;
  for (let i = 0; i < count; i++) {
    const resSeq = i + 1;
    const aa = aas[i % aas.length];
    const x = i * 3.8;
    lines.push(
      pdbAtomLine({ serial: serial++, atomName: 'N', resName: aa, chain, resSeq, x: x - 0.8, y: yOffset, z: 0, elem: 'N' }),
      pdbAtomLine({ serial: serial++, atomName: 'CA', resName: aa, chain, resSeq, x, y: yOffset, z: 0, elem: 'C' }),
      pdbAtomLine({ serial: serial++, atomName: 'C', resName: aa, chain, resSeq, x: x + 0.8, y: yOffset, z: 0, elem: 'C' }),
    );
  }
  return lines;
}

describe('NB-22: Nucleo RNA template preflight 100% parity with vendored rna-template.js@dabe903', () => {
  it('matches runtime rnaTemplateSlotFromStructure on RNP PDB (Chain A=Prot, Chain B=RNA) and Protein:RNA + RNA-only PDB', async () => {
    const rnaTplModPath = '../../../static/vendor/localfold/shared/af3/featurise/rna-template.js';
    const batchModPath = '../../../static/vendor/localfold/shared/af3/featurise/batch.js';
    const dialectModPath = '../../../static/vendor/localfold/shared/af3/dialect.js';
    const [rnaTplMod, batchMod, dialectMod] = await Promise.all([
      import(/* @vite-ignore */ rnaTplModPath),
      import(/* @vite-ignore */ batchModPath),
      import(/* @vite-ignore */ dialectModPath),
    ]);
    const nucleoOpts = dialectMod.featuriserDialect(dialectMod.NUCLEO1);

    // 1. Vendored dabe903 single-seq RNA MSA depth sanity (PR #1: 2-row single-seq MSA on Nucleo)
    const { batch: singleBatch } = batchMod.af3BatchFromA3m('GGCGUAAGCU', null, {
      ...nucleoOpts,
      chainKinds: ['rna'],
      modelName: 'nucleo1',
    });
    expect(singleBatch.msa.length / singleBatch.tokens).toBe(2);

    // 2. RNP PDB (Chain A = Protein, Chain B = RNA len 6) into Nucleo single-chain RNA query
    const rnpPdb = [
      ...makeProteinChainLines('A', 8, 1),
      'TER',
      ...makeRnaChainLines('B', 6, 1, 100),
      'END',
    ].join('\n');

    const parsedRnp = parseRnaTemplateStructure(rnpPdb);
    expect(parsedRnp.chains.map((c) => c.chainId)).toEqual(['B']);
    expect(parsedRnp.totalC1Residues).toBe(6);

    const covRnp = estimateRnaTemplateCoverage(parsedRnp, [6], { queryChainKinds: ['rna'] });
    expect(covRnp.matchedResidues).toBe(6);
    expect(covRnp.totalQueryResidues).toBe(6);
    expect(covRnp.coverage).toBe(1);

    const { batch: rnaOnlyBatch } = batchMod.af3BatchFromA3m('GCAUGC', null, {
      ...nucleoOpts,
      chainKinds: ['rna'],
      modelName: 'nucleo1',
    });
    const runtimeRnpSlot = rnaTplMod.rnaTemplateSlotFromStructure(rnpPdb, rnaOnlyBatch);
    expect(runtimeRnpSlot.covered).toBe(covRnp.matchedResidues);

    // Static, runtime, and preview preflights all agree with runtime (100% matched, zero errors)
    const rnpGraph: WorkflowGraph = {
      id: 'nb22-rnp',
      name: 'NB-22 RNP',
      nodes: [
        { id: 'seq1', adapterId: 'sequence-input', params: { polymerType: 'rna', sequence: 'GCAUGC' } },
        { id: 'pdb1', adapterId: 'pdb-input', params: { mode: 'custom', pdbText: rnpPdb, filename: 'rnp.pdb' } },
        { id: 'fold1', adapterId: 'localfold-af2', params: { model: 'nucleo1' } },
      ],
      edges: [
        { fromNode: 'seq1', fromPort: 'sequences', toNode: 'fold1', toPort: 'sequences' },
        { fromNode: 'pdb1', fromPort: 'structure', toNode: 'fold1', toPort: 'template' },
      ],
    };
    expect(
      validateBioCapabilities(rnpGraph).filter((i) => i.severity === 'error'),
    ).toEqual([]);
    const rnpPdbArt = (await runPdbInputCpu(rnpGraph.nodes[1])).structure as StructureArtifact;
    const rnpSeqArt = materializeSequenceInputNode(rnpGraph.nodes[0]);
    const rtCheck = verifyRuntimeNodeInputs(rnpGraph.nodes[2], {
      sequences: rnpSeqArt,
      template: rnpPdbArt,
    });
    expect(rtCheck.errors).toEqual([]);
    const preview = compileNodeInputPreview(rnpGraph, 'fold1', {
      seq1: { sequences: rnpSeqArt },
      pdb1: { structure: rnpPdbArt },
    });
    expect(preview.availability).toBe('ready');
    expect(preview.payload?.compiledSummary.templateCoverage).toBe('6/6 (100%)');

    // 3. Protein:RNA query + RNA-only PDB (Chain A = RNA): protein stays unconditioned, RNA conditioned 100%
    const rnaOnlyPdb = [...makeRnaChainLines('A', 6, 1, 1), 'END'].join('\n');
    const parsedRnaOnly = parseRnaTemplateStructure(rnaOnlyPdb);
    const covMixed = estimateRnaTemplateCoverage(parsedRnaOnly, [8, 6], {
      queryChainKinds: ['protein', 'rna'],
    });
    expect(covMixed.matchedResidues).toBe(6);
    expect(covMixed.totalQueryResidues).toBe(6);
    expect(covMixed.coverage).toBe(1);

    const { batch: mixedBatch } = batchMod.af3BatchFromA3m('AGVLSTKD:GCAUGC', null, {
      ...nucleoOpts,
      chainKinds: ['protein', 'rna'],
      modelName: 'nucleo1',
    });
    const runtimeMixedSlot = rnaTplMod.rnaTemplateSlotFromStructure(rnaOnlyPdb, mixedBatch);
    expect(runtimeMixedSlot.covered).toBe(6);
    // Protein tokens 0..7 MUST stay unconditioned (mask=0); RNA tokens 8..13 conditioned (mask=1)
    expect(Array.from(runtimeMixedSlot.mask.slice(0, 8))).toEqual([0, 0, 0, 0, 0, 0, 0, 0]);
    expect(Array.from(runtimeMixedSlot.mask.slice(8, 14))).toEqual([1, 1, 1, 1, 1, 1]);

    // 4. Protein-only query + RNA-only PDB fails loudly in BOTH preflight and runtime
    expect(() =>
      estimateRnaTemplateCoverage(parsedRnaOnly, [8], { queryChainKinds: ['protein'] }),
    ).toThrow(/no RNA chains/i);
    const { batch: protOnlyBatch } = batchMod.af3BatchFromA3m('AGVLSTKD', null, {
      ...nucleoOpts,
      chainKinds: ['protein'],
      modelName: 'nucleo1',
    });
    expect(() => rnaTplMod.rnaTemplateSlotFromStructure(rnaOnlyPdb, protOnlyBatch)).toThrow(
      /no RNA chains/i,
    );

    // 5. Explicit custom chainIds forwarded consistently to both preflight & runtime
    const twoRnaPdb = [
      ...makeRnaChainLines('Q', 4, 1, 1),
      'TER',
      ...makeRnaChainLines('R', 6, 1, 50),
      'END',
    ].join('\n');
    const parsedTwoRna = parseRnaTemplateStructure(twoRnaPdb);
    const resolvedIds = resolveAf3PolymerChainIds(['R'], 1, 0);
    expect(resolvedIds).toEqual(['R']);
    const covCustomId = estimateRnaTemplateCoverage(parsedTwoRna, [6], {
      queryChainKinds: ['rna'],
      queryChainIds: resolvedIds,
    });
    expect(covCustomId.matchedResidues).toBe(6);
    const runtimeCustomSlot = rnaTplMod.rnaTemplateSlotFromStructure(twoRnaPdb, rnaOnlyBatch, {
      chainIds: resolvedIds,
    });
    expect(runtimeCustomSlot.covered).toBe(6);
  });

  it('rejects HETATM cofactors (ATP/GTP/NAD/FAD), excludes DNA (DA/DC/DG/DT/DN/DI/DU), and reads Model 1 only (PDB & mmCIF)', async () => {
    const rnaTplModPath = '../../../static/vendor/localfold/shared/af3/featurise/rna-template.js';
    const batchModPath = '../../../static/vendor/localfold/shared/af3/featurise/batch.js';
    const dialectModPath = '../../../static/vendor/localfold/shared/af3/dialect.js';
    const [rnaTplMod, batchMod, dialectMod] = await Promise.all([
      import(/* @vite-ignore */ rnaTplModPath),
      import(/* @vite-ignore */ batchModPath),
      import(/* @vite-ignore */ dialectModPath),
    ]);
    const { batch } = batchMod.af3BatchFromA3m('GCAUGC', null, {
      ...dialectMod.featuriserDialect(dialectMod.NUCLEO1),
      chainKinds: ['rna'],
      modelName: 'nucleo1',
    });

    // 1. HETATM ATP/GTP/NAD/FAD carrying C1' MUST be excluded in both PDB and mmCIF
    const hetAtpPdb = [
      ...makeProteinChainLines('A', 4, 1),
      pdbAtomLine({ record: 'HETATM', serial: 50, atomName: "C1'", resName: 'ATP', chain: 'A', resSeq: 1, x: 1, y: 2, z: 3 }),
      pdbAtomLine({ record: 'HETATM', serial: 51, atomName: "C1'", resName: 'GTP', chain: 'A', resSeq: 2, x: 4, y: 5, z: 6 }),
      pdbAtomLine({ record: 'HETATM', serial: 52, atomName: "C1'", resName: 'NAD', chain: 'A', resSeq: 3, x: 7, y: 8, z: 9 }),
      pdbAtomLine({ record: 'HETATM', serial: 53, atomName: "C1'", resName: 'FAD', chain: 'A', resSeq: 4, x: 10, y: 11, z: 12 }),
      'END',
    ].join('\n');
    expect(() => parseRnaTemplateStructure(hetAtpPdb)).toThrow(/C1'/);
    expect(() => rnaTplMod.rnaTemplateSlotFromStructure(hetAtpPdb, batch)).toThrow(/C1'/);

    const hetAtpCif = [
      'data_atp',
      'loop_',
      '_atom_site.group_PDB',
      '_atom_site.id',
      '_atom_site.auth_atom_id',
      '_atom_site.auth_comp_id',
      '_atom_site.auth_asym_id',
      '_atom_site.auth_seq_id',
      '_atom_site.Cartn_x',
      '_atom_site.Cartn_y',
      '_atom_site.Cartn_z',
      '_atom_site.occupancy',
      '_atom_site.pdbx_PDB_model_num',
      "HETATM 1 \"C1'\" ATP A 1 1.0 2.0 3.0 1.0 1",
      "HETATM 2 \"C1'\" GTP A 2 4.0 5.0 6.0 1.0 1",
    ].join('\n');
    expect(() => parseRnaTemplateStructure(hetAtpCif)).toThrow(/C1'/);
    expect(() => rnaTplMod.rnaTemplateSlotFromStructure(hetAtpCif, batch)).toThrow(/C1'/);

    // 2. DNA-only PDB and mmCIF (DA/DC/DG/DT/DN/DI/DU with C1') MUST be excluded
    const dnaPdb = [
      pdbAtomLine({ serial: 1, atomName: "C1'", resName: 'DA', chain: 'A', resSeq: 1, x: 0, y: 0, z: 0 }),
      pdbAtomLine({ serial: 2, atomName: "C1'", resName: 'DC', chain: 'A', resSeq: 2, x: 5, y: 0, z: 0 }),
      pdbAtomLine({ serial: 3, atomName: "C1'", resName: 'DG', chain: 'A', resSeq: 3, x: 10, y: 0, z: 0 }),
      pdbAtomLine({ serial: 4, atomName: "C1'", resName: 'DT', chain: 'A', resSeq: 4, x: 15, y: 0, z: 0 }),
      pdbAtomLine({ serial: 5, atomName: "C1'", resName: 'DU', chain: 'A', resSeq: 5, x: 20, y: 0, z: 0 }),
      'END',
    ].join('\n');
    expect(() => parseRnaTemplateStructure(dnaPdb)).toThrow(/C1'/);
    expect(() => rnaTplMod.rnaTemplateSlotFromStructure(dnaPdb, batch)).toThrow(/C1'/);

    const dnaCif = [
      'data_dna',
      'loop_',
      '_atom_site.group_PDB',
      '_atom_site.id',
      '_atom_site.auth_atom_id',
      '_atom_site.auth_comp_id',
      '_atom_site.auth_asym_id',
      '_atom_site.auth_seq_id',
      '_atom_site.Cartn_x',
      '_atom_site.Cartn_y',
      '_atom_site.Cartn_z',
      '_atom_site.occupancy',
      '_atom_site.pdbx_PDB_model_num',
      "ATOM 1 \"C1'\" DA A 1 0.0 0.0 0.0 1.0 1",
      "ATOM 2 \"C1'\" DT A 2 5.0 0.0 0.0 1.0 1",
    ].join('\n');
    expect(() => parseRnaTemplateStructure(dnaCif)).toThrow(/C1'/);
    expect(() => rnaTplMod.rnaTemplateSlotFromStructure(dnaCif, batch)).toThrow(/C1'/);

    // 3. NMR multi-model PDB & mmCIF: strictly Model 1 only (never leaks Model 2)
    const nmrPdb = [
      'MODEL        1',
      ...makeRnaChainLines('A', 4, 1, 1),
      'ENDMDL',
      'MODEL        2',
      ...makeRnaChainLines('A', 2, 5, 50),
      ...makeRnaChainLines('C', 4, 1, 80),
      'ENDMDL',
      'END',
    ].join('\n');
    const parsedNmrPdb = parseRnaTemplateStructure(nmrPdb);
    expect(parsedNmrPdb.chains.map((c) => c.chainId)).toEqual(['A']);
    expect(parsedNmrPdb.totalC1Residues).toBe(4);
    const covNmrPdb = estimateRnaTemplateCoverage(parsedNmrPdb, [6], { queryChainKinds: ['rna'] });
    const slotNmrPdb = rnaTplMod.rnaTemplateSlotFromStructure(nmrPdb, batch);
    expect(covNmrPdb.matchedResidues).toBe(4);
    expect(slotNmrPdb.covered).toBe(4);

    // Model 1 has ONLY protein (0 RNA), Model 2 has RNA -> MUST reject (no Model 2 leak!)
    const nmrModel1NoRna = [
      'MODEL        1',
      ...makeProteinChainLines('A', 4, 1),
      'ENDMDL',
      'MODEL        2',
      ...makeRnaChainLines('B', 6, 1, 50),
      'ENDMDL',
      'END',
    ].join('\n');
    expect(() => parseRnaTemplateStructure(nmrModel1NoRna)).toThrow(/C1'/);
    expect(() => rnaTplMod.rnaTemplateSlotFromStructure(nmrModel1NoRna, batch)).toThrow(/C1'/);

    const nmrCif = [
      'data_nmr',
      'loop_',
      '_atom_site.group_PDB',
      '_atom_site.id',
      '_atom_site.auth_atom_id',
      '_atom_site.auth_comp_id',
      '_atom_site.auth_asym_id',
      '_atom_site.auth_seq_id',
      '_atom_site.Cartn_x',
      '_atom_site.Cartn_y',
      '_atom_site.Cartn_z',
      '_atom_site.occupancy',
      '_atom_site.pdbx_PDB_model_num',
      "ATOM 1 \"C1'\" G A 1 0.0 0.0 0.0 1.0 1",
      "ATOM 2 \"C1'\" C A 2 5.0 0.0 0.0 1.0 1",
      "ATOM 3 \"C1'\" A A 3 10.0 0.0 0.0 1.0 1",
      "ATOM 4 \"C1'\" U A 4 15.0 0.0 0.0 1.0 2",
      "ATOM 5 \"C1'\" G B 1 0.0 5.0 0.0 1.0 2",
    ].join('\n');
    const parsedNmrCif = parseRnaTemplateStructure(nmrCif);
    expect(parsedNmrCif.chains.map((c) => c.chainId)).toEqual(['A']);
    expect(parsedNmrCif.totalC1Residues).toBe(3);
    const slotNmrCif = rnaTplMod.rnaTemplateSlotFromStructure(nmrCif, batch);
    expect(slotNmrCif.covered).toBe(3);
  });
});

describe('NB-23: Flow DSL unquoted dot-bracket secondaryStructure & multi-chain ":" separator', () => {
  it('parses unquoted colon-syntax secondaryStructure without stripping parens or corrupting to leading comma', () => {
    const simple = parseFlowDsl(
      'seq(sequence=GGGAAACCCUUUG,polymerType=rna)->nucleo:secondaryStructure=((((.....))))',
    );
    expect(simple.ok).toBe(true);
    expect(simple.errors).toEqual([]);
    expect(simple.graph!.nodes[1].params.secondaryStructure).toBe('((((.....))))');

    // Two hairpins in a row (multiple top-level paren groups in one value)
    const twoHairpin = parseFlowDsl(
      'seq(sequence=GGGAAACCCUUUGGGAAACCCUUU,polymerType=rna)->nucleo:secondaryStructure=((((....))))....((((....))))',
    );
    expect(twoHairpin.ok).toBe(true);
    expect(twoHairpin.graph!.nodes[1].params.secondaryStructure).toBe(
      '((((....))))....((((....))))',
    );

    // Trailing unpaired dots & balanced pseudoknot angle brackets preserved
    const trailingDots = parseFlowDsl(
      'seq(sequence=GGCGUAAGCUUCGGCUGCUUACGGCCAA,polymerType=rna)->nucleo:secondaryStructure=((((..[[[[....))))....]]]]..',
    );
    expect(trailingDots.ok).toBe(true);
    expect(trailingDots.graph!.nodes[1].params.secondaryStructure).toBe(
      '((((..[[[[....))))....]]]]..',
    );

    const pseudoknotAngle = parseFlowDsl(
      'seq(sequence=GGGGAAAACCCC,polymerType=rna)->nucleo:secondaryStructure=..<<<<..>>>>',
    );
    expect(pseudoknotAngle.ok).toBe(true);
    expect(pseudoknotAngle.graph!.nodes[1].params.secondaryStructure).toBe('..<<<<..>>>>');

    // Combined with other params before and after
    const withRecBefore = parseFlowDsl(
      'seq(sequence=GGGAAACCCUUUG,polymerType=rna)->nucleo:recycles=2,secondaryStructure=((((.....))))',
    );
    expect(withRecBefore.ok).toBe(true);
    expect(withRecBefore.graph!.nodes[1].params.recycles).toBe(2);
    expect(withRecBefore.graph!.nodes[1].params.secondaryStructure).toBe('((((.....))))');

    const withRecAfter = parseFlowDsl(
      'seq(sequence=GGGAAACCCUUUG,polymerType=rna)->nucleo:secondaryStructure=((((.....)))),recycles=2',
    );
    expect(withRecAfter.ok).toBe(true);
    expect(withRecAfter.graph!.nodes[1].params.recycles).toBe(2);
    expect(withRecAfter.graph!.nodes[1].params.secondaryStructure).toBe('((((.....))))');
  });

  it('supports multi-chain ":" separator inside unquoted, quoted, explicit-ID, and paren-syntax secondaryStructure', () => {
    const unquotedColon = parseFlowDsl(
      'seq(sequence=GGGAAACCC:GGGAAACCC,polymerType=rna)->nucleo:secondaryStructure=(((...))):(((...)))',
    );
    expect(unquotedColon.ok).toBe(true);
    expect(unquotedColon.graph!.nodes[1].params.secondaryStructure).toBe('(((...))):(((...)))');

    const quotedColon = parseFlowDsl(
      'seq(sequence=GGGAAACCC:GGGAAACCC,polymerType=rna)->nucleo:secondaryStructure="(((...))):(((...)))"',
    );
    expect(quotedColon.ok).toBe(true);
    expect(quotedColon.graph!.nodes[1].params.secondaryStructure).toBe('(((...))):(((...)))');

    const explicitIdColon = parseFlowDsl(
      'q1:seq:sequence=GGGAAACCC:GGGAAACCC,polymerType=rna~f1:nucleo:secondaryStructure=(((...))):(((...)))',
    );
    expect(explicitIdColon.ok).toBe(true);
    expect(explicitIdColon.graph!.nodes[1].params.secondaryStructure).toBe('(((...))):(((...)))');

    const parenSyntax = parseFlowDsl(
      'seq(sequence=GGGAAACCC:GGGAAACCC,polymerType=rna)->nucleo(secondaryStructure=(((...))):(((...))))',
    );
    expect(parenSyntax.ok).toBe(true);
    expect(parenSyntax.graph!.nodes[1].params.secondaryStructure).toBe('(((...))):(((...)))');

    // Trailing prose punctuation after paren-syntax secondaryStructure(...) is still stripped cleanly
    const parenWithTrailingPeriod = parseFlowDsl(
      'seq(sequence=GGGAAACCC,polymerType=rna) -> nucleo(secondaryStructure=(((...)))).',
    );
    expect(parenWithTrailingPeriod.ok).toBe(true);
    expect(parenWithTrailingPeriod.graph!.nodes[1].params.secondaryStructure).toBe('(((...)))');

    // Truly unbalanced paren-call syntax still fails with INVALID_NODE_SYNTAX
    const badParenCall = parseFlowDsl(
      'seq(sequence=GGGAAACCCUUUG,polymerType=rna)->nucleo(secondaryStructure=((((.....))))',
    );
    expect(badParenCall.ok).toBe(false);
    expect(badParenCall.errors.some((e) => e.code === 'INVALID_NODE_SYNTAX')).toBe(true);
  });
});

describe('NB-24: Holo rnaSequences custom .a3m & per-chain preserveUracil', () => {
  it('accepts combined Protein + Holo RNA custom .a3m without false chain-count mismatch or double-appending', async () => {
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

    const mmseqsApi: MmseqsApi = {
      generateMmseqs2Msa: vi.fn(),
      generateMmseqs2ComplexMsa: vi.fn(),
      expandSearchedChains: mmseqsMod.expandSearchedChains,
      mergeSearchedChains: mmseqsMod.mergeSearchedChains,
      singleSequenceA3m: mmseqsMod.singleSequenceA3m,
      parseA3m: a3mMod.parseA3m,
      graphFamily: manifestsMod.graphFamily,
    };

    const prot = 'MKTAYIAKQR';
    const protHit = 'MKTAYIAKQV';
    const holoRna = 'GGCGUAAGCU';
    const rnaHit = 'AGCGUAAGCU';

    // 1. Combined 2-chain per-chain A3M covering primary Protein + Holo rnaSequences
    const combinedPerChainA3m = [
      '#prot',
      '>p_q',
      prot,
      '>p_h1',
      protHit,
      '#rna',
      '>r_q',
      holoRna,
      '>r_h1',
      rnaHit,
    ].join('\n');

    const resCombined = await resolveMsaForCandidate({
      msaMode: 'a3m',
      modelKey: 'nucleo1',
      chainSeqs: [prot],
      chainIds: ['A'],
      chainKinds: ['protein'],
      extraRnaSeqs: [holoRna],
      msaA3mText: combinedPerChainA3m,
      mmseqsApi,
    });
    expect(resCombined.includesExtraChains).toBe(true);
    expect(resCombined.msaDepth).toBe(2);
    expect(resCombined.a3m).toContain(protHit);
    expect(resCombined.a3m).toContain(rnaHit);

    const prepCombined = prepareAf3AlignmentForBatch({
      msaMode: 'a3m',
      af3Alignment: resCombined.af3Alignment,
      candChainSeqs: [prot],
      candChainKinds: ['protein'],
      extraRnaSeqs: [holoRna],
      includesExtraChains: resCombined.includesExtraChains,
    });
    expect(prepCombined.msaColumnKinds).toEqual([
      ...Array(prot.length).fill('protein'),
      ...Array(holoRna.length).fill('rna'),
    ]);
    const { batch: batchCombined } = batchMod.af3BatchFromA3m(
      `${prot}:${holoRna}`,
      prepCombined.alignment,
      {
        ...dialectMod.featuriserDialect(dialectMod.NUCLEO1),
        chainKinds: ['protein', 'rna'],
        msaColumnKinds: prepCombined.msaColumnKinds,
        modelName: 'nucleo1',
      },
    );
    expect(batchCombined.tokens).toBe(prot.length + holoRna.length);
    // RNA column 4 (index 14) is 'U' (25), NOT 'C' (24)
    expect(batchCombined.msa[prot.length + 4]).toBe(25);

    // Static bio-capabilities & input-preview also accept the combined Protein + Holo RNA .a3m
    const holoA3mGraph: WorkflowGraph = {
      id: 'nb24-holo-a3m',
      name: 'NB-24 Holo A3M',
      nodes: [
        { id: 'seq1', adapterId: 'sequence-input', params: { polymerType: 'protein', sequence: prot } },
        {
          id: 'fold1',
          adapterId: 'localfold-af2',
          params: {
            model: 'nucleo1',
            msaMode: 'a3m',
            msaA3mText: combinedPerChainA3m,
            rnaSequences: holoRna,
          },
        },
      ],
      edges: [{ fromNode: 'seq1', fromPort: 'sequences', toNode: 'fold1', toPort: 'sequences' }],
    };
    expect(
      validateBioCapabilities(holoA3mGraph).filter((i) => i.code === 'localfold-invalid-a3m'),
    ).toEqual([]);
    const seqArt = materializeSequenceInputNode(holoA3mGraph.nodes[0]);
    const prev = compileNodeInputPreview(holoA3mGraph, 'fold1', { seq1: { sequences: seqArt } });
    expect(prev.availability).toBe('ready');

    // 2. Primary-only protein A3M + Holo rnaSequences STILL works and appends unaligned RNA columns
    const protOnlyA3m = `>q\n${prot}\n>h1\n${protHit}\n`;
    const resProtOnly = await resolveMsaForCandidate({
      msaMode: 'a3m',
      modelKey: 'nucleo1',
      chainSeqs: [prot],
      chainIds: ['A'],
      chainKinds: ['protein'],
      extraRnaSeqs: [holoRna],
      msaA3mText: protOnlyA3m,
      mmseqsApi,
    });
    expect(resProtOnly.includesExtraChains).toBeFalsy();
    const prepProtOnly = prepareAf3AlignmentForBatch({
      msaMode: 'a3m',
      af3Alignment: resProtOnly.af3Alignment,
      candChainSeqs: [prot],
      candChainKinds: ['protein'],
      extraRnaSeqs: [holoRna],
      includesExtraChains: resProtOnly.includesExtraChains,
    });
    expect(typeof prepProtOnly.alignment).toBe('string');
    expect(prepProtOnly.alignment as string).toContain(`${prot}${holoRna}`);
    expect(prepProtOnly.alignment as string).toContain(`${protHit}${'-'.repeat(holoRna.length)}`);
  });

  it('applies preserveUracil strictly per-chain (normalizes selenocysteine U->C on protein while keeping U on RNA)', () => {
    const protWithSec = 'MKTUAK'; // selenocysteine U at idx 3 -> normalizes to MKTCK? -> MKTCAK
    const protNormalized = 'MKTCAK';
    const rnaWithU = 'GGCGUA';

    // 1. Per-chain `#`-separated blocks: protein U -> C, RNA U -> U
    const perChainA3m = [
      '#prot',
      '>p_q',
      protWithSec,
      '>p_h1',
      'MKTUAR',
      '#rna',
      '>r_q',
      rnaWithU,
      '>r_h1',
      'AGCGUA',
    ].join('\n');
    const parsedPerChain = validateAndParseA3mText(perChainA3m, [protWithSec, rnaWithU], {
      chainKinds: ['protein', 'rna'],
    });
    expect(parsedPerChain.wasPerChainBlocks).toBe(true);
    expect(parsedPerChain.perChainA3ms![0]).toContain(protNormalized);
    expect(parsedPerChain.perChainA3ms![0]).toContain('MKTCAR');
    expect(parsedPerChain.perChainA3ms![0]).not.toContain('MKTU');
    expect(parsedPerChain.perChainA3ms![1]).toContain(rnaWithU);
    expect(parsedPerChain.perChainA3ms![1]).toContain('AGCGUA');

    // 2. Single concatenated mixed block: column-wise U->C on protein cols 0..5, U->U on RNA cols 6..11
    const concatA3m = [
      '>q',
      `${protWithSec}${rnaWithU}`,
      '>h_prot',
      'MKTUAR------',
      '>h_rna',
      '------AGCGUA',
    ].join('\n');
    const parsedConcat = validateAndParseA3mText(concatA3m, [protWithSec, rnaWithU], {
      chainKinds: ['protein', 'rna'],
    });
    expect(parsedConcat.wasPerChainBlocks).toBe(false);
    expect(parsedConcat.query).toBe(`${protNormalized}${rnaWithU}`);
    expect(parsedConcat.a3m).toContain('MKTCAR------');
    expect(parsedConcat.a3m).toContain('------AGCGUA');

    // 3. Accepts IUPAC RNA ambiguity codes (Rfam/Infernal/nhmmer hits: R/Y/S/W/K/M/B/D/H/V/I -> N)
    const iupacRnaA3m = `>q\nGGGAAACCC\n>h_rfam\nGGRAAAYCC\n`;
    const parsedIupac = validateAndParseA3mText(iupacRnaA3m, ['GGGAAACCC'], {
      chainKinds: ['rna'],
      preserveUracil: true,
    });
    expect(parsedIupac.depth).toBe(2);
    expect(parsedIupac.a3m).toContain('GGNAAANCC');

    // 4. Rejects non-IUPAC protein-only amino acid letters (e.g. E/F/L/P/Q) inside RNA chain columns
    const badRnaColA3m = `>q\n${protNormalized}${rnaWithU}\n>bad\n------GGLPUA\n`;
    expect(() =>
      validateAndParseA3mText(badRnaColA3m, [protNormalized, rnaWithU], {
        chainKinds: ['protein', 'rna'],
      }),
    ).toThrow(/invalid residue/i);
  });
});

describe('NB-25: ptmRna CSV/Compare, ipsae2 MCP summaries, and denovo-mcp.mjs RNA example', () => {
  it('exports ptm_rna in CSV and surfaces ptmRna in CompareBranchSummary for Nucleo folds and metrics', () => {
    const rnaPdb = [...makeRnaChainLines('A', 6, 1, 1), 'END'].join('\n');
    const caCoords = new Float32Array(18);
    for (let i = 0; i < 6; i++) {
      caCoords[i * 3] = i * 5.6;
      caCoords[i * 3 + 1] = 2.0;
      caCoords[i * 3 + 2] = 0.5;
    }
    const geom = computeGeometryStats(caCoords, undefined, undefined, undefined, { polymerType: 'rna' });

    const folded: FoldedStructure = {
      kind: 'FoldedStructure',
      id: 'nucleo-fold-1',
      parentStructureId: 'none',
      folds: [
        {
          sequenceId: 'rna-1',
          key: 'rna-1',
          sequence: 'GCAUGC',
          foldModelId: 'localfold-nucleo1-int5',
          pdbText: rnaPdb,
          caCoords,
          plddt: new Float32Array([82, 84, 86, 85, 83, 81]),
          meanPlddt: 83.5,
          ptm: 0.71,
          ptmRna: 0.6842,
          iptm: null,
          polymerType: 'rna',
          chainLengths: [6],
          chainIds: ['A', 'A', 'A', 'A', 'A', 'A'],
          elapsedMs: 1200,
        },
      ],
    };

    const metricsRow = {
      sequenceId: 'rna-1',
      sequence: 'GCAUGC',
      structureId: 'ref-1',
      scRmsd: 1.12,
      scTm: 0.89,
      meanPlddt: 83.5,
      ptm: 0.71,
      ptmRna: 0.6842,
      designable: true,
      alignedFoldPdb: rnaPdb,
      designedPdb: rnaPdb,
      plddt: new Float32Array([82, 84, 86, 85, 83, 81]),
      geometry: geom,
      foldElapsedMs: 1200,
    };
    const metrics: DesignabilityMetrics = {
      kind: 'DesignabilityMetrics',
      id: 'nucleo-metrics-1',
      passRate: 1,
      best: metricsRow,
      rows: [metricsRow],
    };

    // CSV export includes ptm_rna column & formatted value for both FoldCollection and DesignabilityCollection
    for (const csv of [
      exportCollectionCsv(normalizeToCollection(folded)),
      exportCollectionCsv(normalizeToCollection(metrics)),
    ]) {
      const [headerLine, rowLine] = csv.trim().split('\n');
      const headers = headerLine.split(',');
      const cells = rowLine.split(',');
      const ptmRnaIdx = headers.indexOf('ptm_rna');
      expect(ptmRnaIdx).toBeGreaterThan(-1);
      expect(cells[ptmRnaIdx]).toBe('0.6842');
    }

    // Compare branch summary surfaces ptmRna for both fold and metrics branches
    const cmpGraph: WorkflowGraph = {
      id: 'cmp-rna',
      name: 'Compare RNA',
      nodes: [
        { id: 'fold1', adapterId: 'localfold-af2', params: { model: 'nucleo1' } },
        { id: 'score1', adapterId: 'designability-scorer', params: {} },
        { id: 'cmp1', adapterId: 'structure-compare', params: {} },
      ],
      edges: [
        { fromNode: 'fold1', fromPort: 'folds', toNode: 'cmp1', toPort: 'structures' },
        { fromNode: 'score1', fromPort: 'metrics', toNode: 'cmp1', toPort: 'structures' },
      ],
    };
    const cmp = buildComparisonState(
      cmpGraph,
      ['fold1', 'score1'],
      {
        fold1: { folds: folded },
        score1: { metrics },
      },
      { layout: 'side-by-side' },
    );
    expect(cmp.branches).toHaveLength(2);
    expect(cmp.branches[0].ptmRna).toBeCloseTo(0.6842, 4);
    expect(cmp.branches[1].ptmRna).toBeCloseTo(0.6842, 4);
  });

  it('includes ipsae2 summary metrics in MCP summarizeArtifactForMcp and inspectArtifactForMcp', () => {
    const complexPdb = [
      ...makeProteinChainLines('A', 4, 1, 0),
      'TER',
      ...makeRnaChainLines('B', 4, 1, 50, 2.5),
      'END',
    ].join('\n');
    const pae = new Float32Array(8 * 8);
    for (let i = 0; i < 8; i++) {
      for (let j = 0; j < 8; j++) {
        pae[i * 8 + j] = i === j ? 0.5 : (i < 4) === (j < 4) ? 1.5 : 3.2;
      }
    }
    const ipsae2 = computeFoldIpsae2Summary(complexPdb, pae);
    expect(ipsae2).not.toBeNull();
    expect(ipsae2!.pairs.length).toBeGreaterThan(0);

    const folded: FoldedStructure = {
      kind: 'FoldedStructure',
      id: 'rnp-fold-1',
      parentStructureId: 'none',
      folds: [
        {
          sequenceId: 'rnp-1',
          sequence: 'AGVLGCAU',
          foldModelId: 'localfold-nucleo1-int5',
          pdbText: complexPdb,
          caCoords: new Float32Array(24),
          plddt: new Float32Array(8).fill(84),
          meanPlddt: 84,
          ptm: 0.78,
          ptmRna: 0.74,
          iptm: 0.69,
          ipsae: 0.62,
          ipsae2: ipsae2!,
          polymerType: 'mixed',
          chainLengths: [4, 4],
          chainKinds: ['protein', 'rna'],
          chainIds: ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B'],
          elapsedMs: 900,
        },
      ],
    };

    const summary = summarizeArtifactForMcp(folded) as {
      folds: Array<{
        ptmRna?: number;
        ipsae2?: { ipsae: number | null; pairCount: number; contactsComputed: boolean };
      }>;
    };
    expect(summary.folds[0].ptmRna).toBe(0.74);
    expect(summary.folds[0].ipsae2).toBeDefined();
    expect(summary.folds[0].ipsae2!.pairCount).toBe(ipsae2!.pairs.length);
    expect(summary.folds[0].ipsae2!.contactsComputed).toBe(true);
    expect(summary.folds[0].ipsae2!.ipsae).toBeCloseTo(ipsae2!.ipsae!, 4);

    const inspected = inspectArtifactForMcp(folded, { index: 0 }) as {
      metrics: {
        ptmRna?: number;
        ipsae2?: {
          ipsae: number | null;
          pairCount: number;
          pairs?: Array<{ chn1: string; chn2: string; type1: string; type2: string }>;
        };
      };
    };
    expect(inspected.metrics.ptmRna).toBe(0.74);
    expect(inspected.metrics.ipsae2).toBeDefined();
    expect(inspected.metrics.ipsae2!.pairs?.length).toBeGreaterThan(0);
    expect(inspected.metrics.ipsae2!.pairs![0].chn1).toBe('A');
    expect(inspected.metrics.ipsae2!.pairs![0].chn2).toBe('B');
  });

  it('keeps server/denovo-mcp.mjs and web/static/denovo-mcp.mjs byte-identical with explicit RNA polymerType example', () => {
    const serverSrc = readFileSync(resolve(REPO_ROOT, 'server/denovo-mcp.mjs'), 'utf8');
    const staticSrc = readFileSync(resolve(REPO_ROOT, 'web/static/denovo-mcp.mjs'), 'utf8');
    expect(staticSrc).toBe(serverSrc);

    const exampleMatch = /Flow DSL string \(e\.g\. "([^"]+)"\)\./.exec(serverSrc);
    expect(exampleMatch).not.toBeNull();
    const exampleFlow = exampleMatch![1];
    const parsed = parseFlowDsl(exampleFlow);
    expect(parsed.ok).toBe(true);
    expect(parsed.errors).toEqual([]);
    const seqNode = parsed.graph!.nodes.find((n) => n.adapterId === 'sequence-input')!;
    expect(seqNode.params.polymerType).toBe('rna');
    const seqSet: SequenceSet = materializeSequenceInputNode(seqNode);
    expect(seqSet.polymerType).toBe('rna');
    expect(seqSet.candidates[0].chainKinds).toEqual(['rna']);
  });
});
