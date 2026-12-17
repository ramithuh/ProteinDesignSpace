import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { defaultPluginRegistry } from '$lib/plugins';
import { setActivePluginRegistry } from '$lib/kernel';
import {
  compile_and_validate,
  inspect_structure,
  query_catalog,
} from '$lib/engine/agent-tools';
import { ADAPTER_REGISTRY, LOCALFOLD_MODEL_OPTIONS } from '$lib/engine/registry';

const ENGINE_DIR = resolve(__dirname, '../engine');

describe('engine/agent-tools (query_catalog, inspect_structure, compile_and_validate)', () => {
  it('query_catalog returns all 32 live adapters with roles, shortCodes, params, foldModels, and benchmarks', () => {
    setActivePluginRegistry(defaultPluginRegistry);
    const all = query_catalog();
    expect(all).toHaveLength(Object.keys(ADAPTER_REGISTRY).length);
    expect(all).toHaveLength(40);

    const generators = query_catalog({ role: 'generator' });
    expect(generators.map((e) => e.id)).toContain('artios-backbone');
    expect(generators.map((e) => e.id)).toContain('rfd3');

    const seqDesigners = query_catalog({ role: 'sequence-designer' });
    expect(seqDesigners.map((e) => e.id)).toContain('artios-potts');
    expect(seqDesigners.map((e) => e.id)).toContain('proton-pottsmpnn');

    const optimizers = query_catalog({ role: 'optimizer' });
    expect(optimizers.map((e) => e.id)).toEqual(expect.arrayContaining(['cg2all', 'pulchra']));

    const filters = query_catalog({ role: 'filter' });
    expect(filters.map((e) => e.id)).toContain('top-k-filter');

    const comparators = query_catalog({ role: 'comparator' });
    expect(comparators.map((e) => e.id)).toContain('structure-compare');

    const bioemuHits = query_catalog({ keyword: 'bioemu2', includeParams: true });
    expect(bioemuHits.some((e) => e.id === 'localfold-af2')).toBe(true);
    const lf = bioemuHits.find((e) => e.id === 'localfold-af2')!;
    expect(lf.foldModels).toHaveLength(LOCALFOLD_MODEL_OPTIONS.length);
    const bioModel = lf.foldModels!.find((m) => m.id === 'bioemu2')!;
    expect(bioModel.family).toBe('bioemu2');
    expect(bioModel.supportsTemplates).toBe(false);
    expect(bioModel.supportsHolo).toBe(true);
    expect(lf.params?.bioemu2Mode?.enumValues).toEqual(['equilibrium', 'structure', 'propagation']);

    const pdbEntries = query_catalog({ adapterId: 'pdb-input', includeBenchmarks: true, includeParams: true });
    expect(pdbEntries).toHaveLength(1);
    expect(pdbEntries[0].shortCode).toBe('p');
    expect(pdbEntries[0].benchmarks?.length).toBeGreaterThanOrEqual(80);
  });

  it('inspect_structure extracts shifted/negative numbering, insertion codes, gaps, granularity, ligands, and valid selectors', () => {
    const pdbLines = [
      'ATOM      1  N   ALA A  -2       0.000   0.000   0.000  1.00 20.00           N  ',
      'ATOM      2  CA  ALA A  -2       1.458   0.000   0.000  1.00 20.00           C  ',
      'ATOM      3  C   ALA A  -2       2.000   1.400   0.000  1.00 20.00           C  ',
      'ATOM      4  O   ALA A  -2       1.300   2.400   0.000  1.00 20.00           O  ',
      'ATOM      5  N   GLY A  -1       3.400   1.400   0.000  1.00 20.00           N  ',
      'ATOM      6  CA  GLY A  -1       4.100   2.600   0.000  1.00 20.00           C  ',
      'ATOM      7  C   GLY A  -1       5.600   2.500   0.000  1.00 20.00           C  ',
      'ATOM      8  O   GLY A  -1       6.200   1.400   0.000  1.00 20.00           O  ',
      // Gap from -1 -> 10
      'ATOM      9  N   VAL A  10       7.000   3.600   0.000  1.00 20.00           N  ',
      'ATOM     10  CA  VAL A  10       8.400   3.600   0.000  1.00 20.00           C  ',
      'ATOM     11  C   VAL A  10       9.000   5.000   0.000  1.00 20.00           C  ',
      'ATOM     12  O   VAL A  10       8.300   6.000   0.000  1.00 20.00           O  ',
      'ATOM     13  CB  VAL A  10       9.000   2.500   1.000  1.00 20.00           C  ',
      // Chain H with insertion code H100A
      'ATOM     14  N   TYR H 100      10.000   0.000   0.000  1.00 20.00           N  ',
      'ATOM     15  CA  TYR H 100      11.400   0.000   0.000  1.00 20.00           C  ',
      'ATOM     16  C   TYR H 100      12.000   1.400   0.000  1.00 20.00           C  ',
      'ATOM     17  O   TYR H 100      11.300   2.400   0.000  1.00 20.00           O  ',
      'ATOM     18  N   SER H 100A     13.400   1.400   0.000  1.00 20.00           N  ',
      'ATOM     19  CA  SER H 100A     14.100   2.600   0.000  1.00 20.00           C  ',
      'ATOM     20  C   SER H 100A     15.600   2.500   0.000  1.00 20.00           C  ',
      'ATOM     21  O   SER H 100A     16.200   1.400   0.000  1.00 20.00           O  ',
      // One non-buffer ligand (BTN) and one crystallization buffer (SO4)
      'HETATM   22  C1  BTN A 301      20.000  20.000  20.000  1.00 20.00           C  ',
      'HETATM   23  S   SO4 A 302      25.000  25.000  25.000  1.00 20.00           S  ',
      'END',
    ].join('\n');

    const res = inspect_structure({ text: pdbLines });
    expect(res.format).toBe('pdb');
    expect(res.nResidues).toBe(5);
    expect(res.atomGranularity).toBe('all-atom');
    expect(res.hasNegativeAuthSeqId).toBe(true);
    expect(res.hasInsertionCodes).toBe(true);
    expect(res.chains).toHaveLength(2);

    const chainA = res.chains.find((c) => c.chainId === 'A')!;
    expect(chainA.minAuthSeqId).toBe(-2);
    expect(chainA.maxAuthSeqId).toBe(10);
    expect(chainA.gaps).toEqual([{ afterAuthSeqId: -1, beforeAuthSeqId: 10 }]);
    expect(chainA.selectorSpan).toBe('A-2-10');

    const chainH = res.chains.find((c) => c.chainId === 'H')!;
    expect(chainH.insCodeResidues).toEqual(['H100A']);
    expect(chainH.selectorSpan).toBe('H100-100A');

    expect(res.nonBufferLigands).toContain('BTN');
    expect(res.buffers).toContain('SO4');
    expect(res.validSelectors).toEqual(expect.arrayContaining(['A-2-10', 'H100-100A', 'H100A', 'A-2']));

    // Also verify Cα-only vs backbone4 granularity detection
    const caOnlyPdb = [
      'ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C  ',
      'ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00 20.00           C  ',
      'END',
    ].join('\n');
    expect(inspect_structure({ text: caOnlyPdb }).atomGranularity).toBe('ca-only');

    const bb4Pdb = [
      'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  ',
      'ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C  ',
      'ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00 20.00           C  ',
      'ATOM      4  O   ALA A   1       1.300   2.400   0.000  1.00 20.00           O  ',
      'END',
    ].join('\n');
    expect(inspect_structure({ text: bb4Pdb }).atomGranularity).toBe('backbone4');

    const condCheck = inspect_structure({
      text: bb4Pdb,
      conditioning: { motifSpan: 'A1-1', fixedPositions: 'A1' },
    });
    expect(condCheck.conditioningCheck?.ok).toBe(true);
    expect(condCheck.conditioningCheck?.chainOffsets.A?.length).toBe(1);

    const badFixedCheck = inspect_structure({
      text: bb4Pdb,
      conditioning: { fixedPositions: 'Z99' },
    });
    expect(badFixedCheck.conditioningCheck).toBeDefined();
    expect(badFixedCheck.conditioningCheck?.ok).toBe(false);
  });

  it('compile_and_validate compiles flow DSL, YAML recipes, and WorkflowPlans, and enforces edge-safe import isolation', () => {
    const flowRes = compile_and_validate({
      flow: 'ab:length=80,steps=100~ap:numSequences=4~bioemu2:numSamples=4',
    });
    expect(flowRes.ok).toBe(true);
    expect(flowRes.graphErrors).toEqual([]);
    expect(flowRes.bioReport?.ok).toBe(true);
    expect(flowRes.flowUrl).toContain('https://denovo.run/?flow=');

    // Invalid Cα -> ProteinMPNN (proteinmpnn family instead of ca) flagged by bioReport and repaired when autoRepair: true
    const badCaFlow = compile_and_validate({
      flow: 'g3:length=70~m:family=solublempnn~af2~s',
      autoRepair: false,
    });
    expect(badCaFlow.ok).toBe(false);
    expect(badCaFlow.bioIssues.some((i) => i.severity === 'error')).toBe(true);

    const repairedCaFlow = compile_and_validate({
      flow: 'g3:length=70~m:family=solublempnn~af2~s',
      autoRepair: true,
    });
    expect(repairedCaFlow.ok).toBe(true);
    expect(repairedCaFlow.repairedFrom?.length).toBeGreaterThan(0);

    // YAML recipe compilation (denovo: v1 format)
    const yamlRecipe = [
      'denovo: v1',
      'name: "Artios Check"',
      'nodes:',
      '  src: {"model":"pdb-input","pdbId":"1UBQ"}',
      '  pm: {"model":"proton-pottsmpnn","protonationCentres":"A42=HIS-P"}',
      'wires:',
      '  - src.structure -> pm.structure',
    ].join('\n');
    const recipeRes = compile_and_validate({ recipe: yamlRecipe });
    expect(recipeRes.ok).toBe(true);
    expect(recipeRes.graph?.nodes.map((n) => n.adapterId)).toEqual(['pdb-input', 'proton-pottsmpnn']);

    const fixedTemplatePdb = [
      'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  ',
      'ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C  ',
      'ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00 20.00           C  ',
      'ATOM      4  O   ALA A   1       1.300   2.400   0.000  1.00 20.00           O  ',
      'END',
    ].join('\n');
    const fixedCheck = compile_and_validate({
      flow: 'pdb:pdbId=1UBQ~m:fixedPositions=Z99',
      templateText: fixedTemplatePdb,
    });
    expect(fixedCheck.conditioningChecks?.['web-protein-mpnn_1']?.ok ?? fixedCheck.conditioningChecks?.m?.ok).toBe(
      false,
    );

    // Edge-worker isolation check: flow-dsl.ts & llms-txt.ts MUST NEVER import $lib/ or agent-tools
    const flowDslSrc = readFileSync(resolve(ENGINE_DIR, 'flow-dsl.ts'), 'utf8');
    const llmsTxtSrc = readFileSync(resolve(ENGINE_DIR, 'llms-txt.ts'), 'utf8');
    for (const [name, src] of [
      ['flow-dsl.ts', flowDslSrc],
      ['llms-txt.ts', llmsTxtSrc],
    ] as const) {
      expect(src, `${name} must not import $lib/`).not.toMatch(/from\s+['"]\$lib\//);
      expect(src, `${name} must not import agent-tools`).not.toContain('agent-tools');
    }
  });
});
