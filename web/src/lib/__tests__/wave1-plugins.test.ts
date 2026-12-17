import { describe, expect, it } from 'vitest';
import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { ADAPTER_TO_SHORT, SHORT_TO_ADAPTER, parseFlowDsl, resolveFlowModelAlias } from '$lib/engine/flow-dsl';
import { getModelCardForAdapter } from '$lib/engine/model-cards';
import { getPortTypePriority } from '$lib/engine/peek';
import { summarizeArtifactForMcp } from '$lib/engine/mcp-live-bridge';
import { formatNodeParamSummary } from '$lib/ui/node-display-helpers';
import { defaultPluginRegistry } from '$lib/plugins';
import { ADMET_AI_MANIFEST } from '$lib/plugins/admet-ai/manifest';
import { STAB_DDG_MANIFEST } from '$lib/plugins/stab-ddg/manifest';
import { PALM_MANIFEST } from '$lib/plugins/palm/manifest';
import { ABLANG2_MANIFEST } from '$lib/plugins/ablang2/manifest';
import { parseSmilesInput } from '$lib/plugins/admet-ai/helpers';
import {
  diffSequencesToStabMutations,
  parseStabDdgMutationsInput,
  resolveBindingChainsSpec,
} from '$lib/plugins/stab-ddg/helpers';
import {
  ABLANG2_SOURCE_ALPHABET,
  CANONICAL_AA_ALPHABET,
  applyAbLang2MaskPositions,
  parseAbLang2Pair,
  reorderAbLang2LlrToCanonical,
} from '$lib/plugins/ablang2/helpers';
import type { PropertyTableArtifact } from '$lib/engine/types';

describe('Wave 1 WebGPU plugins (admet-ai, stab-ddg, palm, ablang2)', () => {
  it('registers all 4 manifests identically in ADAPTER_REGISTRY and defaultPluginRegistry with short codes', () => {
    expect(ADAPTER_REGISTRY['admet-ai']).toBe(ADMET_AI_MANIFEST);
    expect(ADAPTER_REGISTRY['stab-ddg']).toBe(STAB_DDG_MANIFEST);
    expect(ADAPTER_REGISTRY.palm).toBe(PALM_MANIFEST);
    expect(ADAPTER_REGISTRY.ablang2).toBe(ABLANG2_MANIFEST);

    const expectedCodes: Record<string, string> = {
      'admet-ai': 'ad',
      'stab-ddg': 'sd',
      palm: 'pl',
      ablang2: 'a2',
    };
    for (const [id, code] of Object.entries(expectedCodes)) {
      const plugin = defaultPluginRegistry.getPlugin(id);
      expect(plugin, `Missing plugin ${id}`).toBeDefined();
      expect(plugin!.cachePolicy.usesSharedOpfsStore).toBe(true);
      expect(plugin!.execution.supportsCooperativeAbort).toBe(true);
      expect(plugin!.execution.fallback.kind).toBe('cpu-js');
      expect(defaultPluginRegistry.resolveShortCode(code)).toBe(id);
      expect(ADAPTER_TO_SHORT[id]).toBe(code);
      expect(SHORT_TO_ADAPTER[code]).toBe(id);
      expect(getModelCardForAdapter(id)).not.toBeNull();
    }
  });

  it('never exposes fp32 precision on palm or ablang2 manifests (only hosted fp16/int8)', () => {
    const palmPrec = (PALM_MANIFEST.paramSchema ?? [])
      .find((f) => f.key === 'precision')
      ?.options?.map((o) => o.value);
    expect(palmPrec).toEqual(['fp16', 'int8']);

    const abPrec = (ABLANG2_MANIFEST.paramSchema ?? [])
      .find((f) => f.key === 'precision')
      ?.options?.map((o) => o.value);
    expect(abPrec).toEqual(['int8', 'fp16']);
  });

  it('round-trips Flow DSL aliases and short codes for all 4 Wave 1 adapters', () => {
    expect(resolveFlowModelAlias('admet')?.adapterId).toBe('admet-ai');
    expect(resolveFlowModelAlias('stab-folding')).toEqual({
      adapterId: 'stab-ddg',
      presetParams: { variant: 'stability' },
    });
    expect(resolveFlowModelAlias('palm-oh')).toEqual({
      adapterId: 'palm',
      presetParams: { variant: 'palm_nnk_oh' },
    });
    expect(resolveFlowModelAlias('tcrlang')).toEqual({
      adapterId: 'ablang2',
      presetParams: { variant: 'tcrlang-paired' },
    });

    const adFlow = parseFlowDsl('ad:precision=fp16', { requireRunnable: false });
    expect(adFlow.ok).toBe(true);
    expect(adFlow.graph?.nodes[0].adapterId).toBe('admet-ai');
    const adRunnable = parseFlowDsl('ad:precision=fp16,smiles=CCO');
    expect(adRunnable.ok).toBe(true);
    expect(adRunnable.graph?.nodes[0].adapterId).toBe('admet-ai');

    const sdFlow = parseFlowDsl('src:p:pdbId=1c1y~sd:variant=binding,mutations=KA11M');
    expect(sdFlow.ok).toBe(true);
    expect(sdFlow.graph?.nodes.map((n) => n.adapterId)).toEqual(['pdb-input', 'stab-ddg']);

    const plFlow = parseFlowDsl('q:sequence=KLVFFAE~pl:variant=palm_nnk_oh');
    expect(plFlow.ok).toBe(true);
    expect(plFlow.graph?.nodes.map((n) => n.adapterId)).toEqual(['sequence-input', 'palm']);

    const a2Flow = parseFlowDsl('q:sequence=EVQLVESGG:DIQMTQSPSS~a2:mode=confidence');
    expect(a2Flow.ok).toBe(true);
    expect(a2Flow.graph?.nodes.map((n) => n.adapterId)).toEqual(['sequence-input', 'ablang2']);
  });

  it('handles PropertyTable peek priority and compact MCP summarization', () => {
    expect(getPortTypePriority('PropertyTable')).toBe(72);
    const table: PropertyTableArtifact = {
      kind: 'PropertyTable',
      id: 'admet-test-1',
      label: 'ADMET-AI (FP16)',
      sourceModelId: 'admet-ai',
      entityKind: 'small-molecule',
      columns: [
        { key: 'AMES', label: 'AMES Mutagenicity', category: 'Toxicity', type: 'classification' },
        { key: 'Solubility_AqSolDB', label: 'Solubility', category: 'Physicochemical', type: 'regression', units: 'logS' },
      ],
      rows: [
        {
          id: 'mol-1',
          label: 'Aspirin',
          input: 'CC(=O)Oc1ccccc1C(=O)O',
          values: { AMES: 0.123456, Solubility_AqSolDB: -2.34567 },
        },
      ],
    };
    const summary = summarizeArtifactForMcp(table);
    expect(summary.kind).toBe('PropertyTable');
    expect(summary.rowCount).toBe(1);
    expect(summary.columnCount).toBe(2);
    expect(summary.entityKind).toBe('small-molecule');
  });

  it('formats concise canvas parameter summaries for all 4 plugins', () => {
    expect(
      formatNodeParamSummary('admet-ai', {
        smiles: 'Aspirin\tCC(=O)Oc1ccccc1C(=O)O\nCaffeine\tCN1C=NC2=C1C(=O)N(C)C(=O)N2C',
        precision: 'fp16',
      }),
    ).toBe('2 mols · 41 endpoints · FP16');
    expect(
      formatNodeParamSummary('stab-ddg', {
        variant: 'binding',
        chains: 'A_B',
        mutations: 'KB11M;NB10A',
        mcSamples: 20,
        precision: 'fp16',
      }),
    ).toBe('Binding ΔΔG · A_B · 2 muts · MC=20 · FP16');
    expect(
      formatNodeParamSummary('palm', { variant: 'palm_nnk', precision: 'int8' }),
    ).toBe('PALM_NNK · INT8');
    expect(
      formatNodeParamSummary('ablang2', {
        variant: 'tcrlang-paired',
        mode: 'restore',
        precision: 'fp16',
      }),
    ).toBe('TCRLang · Restore · FP16');
  });

  it('parses ADMET-AI SMILES lists (bare, tab-named, space-named, comments) and rejects empty/invalid', () => {
    const parsed = parseSmilesInput(
      '# header comment\n\nAspirin\tCC(=O)Oc1ccccc1C(=O)O\nCCO Ethanol\nCN1C=NC2=C1C(=O)N(C)C(=O)N2C\n',
    );
    expect(parsed).toEqual([
      { id: 'mol-1', label: 'Aspirin', smiles: 'CC(=O)Oc1ccccc1C(=O)O' },
      { id: 'mol-2', label: 'Ethanol', smiles: 'CCO' },
      { id: 'mol-3', label: 'mol_3', smiles: 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C' },
    ]);
    expect(() => parseSmilesInput('  \n# only comment\n')).toThrow(/at least one SMILES/i);
  });

  it('parses StaB-ddG mutations, infers 2-chain binding splits, and diffs candidate sequences', () => {
    const muts = parseStabDdgMutationsInput('# test\nKB11M;NB10A\nKB11M,NB10A');
    expect(muts.map((m) => m.label)).toEqual(['KB11M', 'NB10A', 'KB11M,NB10A']);
    expect(muts[2].mutations).toHaveLength(2);
    expect(() => parseStabDdgMutationsInput('KB11M,KB11A')).toThrow(/mutated twice/i);
    expect(() => parseStabDdgMutationsInput('BADMUT')).toThrow(/Invalid StaB-ddG mutation/i);

    expect(resolveBindingChainsSpec(['A', 'B'], '')).toBe('A_B');
    expect(resolveBindingChainsSpec(['H', 'L', 'A'], 'HL_A')).toBe('HL_A');
    expect(() => resolveBindingChainsSpec(['A'], '')).toThrow(/at least 2 chains/i);

    const diffed = diffSequencesToStabMutations(
      { A: 'ACDE', B: 'FGHI' },
      ['A', 'B'],
      ['AWDE:FGHK', 'ACDE:FGHI'],
    );
    expect(diffed).toEqual(['CA2W,IB4K']);
  });

  it('reorders AbLang2 LLR columns from MRHKDESTNQCGPAVIFYWL to canonical ACDEFGHIKLMNPQRSTVWY', () => {
    const P = 2;
    const raw = new Float32Array(P * 20);
    for (let p = 0; p < P; p++) {
      for (let j = 0; j < 20; j++) {
        // Encode unique value per (position, amino acid) using source column index
        raw[p * 20 + j] = p * 100 + j;
      }
    }
    const reordered = reorderAbLang2LlrToCanonical(raw, P);
    for (let p = 0; p < P; p++) {
      for (let c = 0; c < 20; c++) {
        const aa = CANONICAL_AA_ALPHABET[c];
        const expectedSrcCol = ABLANG2_SOURCE_ALPHABET.indexOf(aa);
        expect(reordered[p * 20 + c]).toBe(p * 100 + expectedSrcCol);
      }
    }
    // Check paired parsing and masking helpers
    expect(parseAbLang2Pair('EVQL:DIQM')).toEqual(['EVQL', 'DIQM']);
    expect(parseAbLang2Pair('EVQL|DIQM')).toEqual(['EVQL', 'DIQM']);
    expect(parseAbLang2Pair('EVQL')).toEqual(['EVQL', '']);
    expect(applyAbLang2MaskPositions(['EVQL', 'DIQM'], '2, 5-6')).toEqual(['E*QL', '**QM']);
  });
});
