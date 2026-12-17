import { existsSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { validateBioCapabilities } from '$lib/engine/bio-capabilities';
import { parseFlowDsl } from '$lib/engine/flow-dsl';
import { getModelCardForAdapter } from '$lib/engine/model-cards';
import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { estimateRunRequirements } from '$lib/engine/run-preflight';
import { defaultPluginRegistry } from '$lib/plugins';
import { ADMET_AI_DEFAULT_SMILES, ADMET_AI_MANIFEST } from '$lib/plugins/admet-ai/manifest';
import { smallMoleculeItemToPdbText } from '$lib/plugins/molecule-input';
import { STAB_DDG_MANIFEST } from '$lib/plugins/stab-ddg/manifest';
import { buildNodePreviewSignature } from '$lib/ui/workbench-controller';
import {
  AIMNET2_HF_COMMIT,
  AIMNET2_MANIFEST,
  AIMNET2_WEIGHTS_BASE_URL,
  aimnet2Plugin,
} from '$lib/plugins/aimnet2';
import {
  AIMNET2_DEFAULT_SDF,
  computeCenteredRmsd,
  computeDipoleDebye,
  computeMaxForce,
  computeMoleculeGeometry,
  estimateMoleculeCount,
  formatAimnet2Summary,
  formatMolecularFormula,
  parseChargeOverride,
  splitXyzFrames,
} from '$lib/plugins/aimnet2/helpers';
import {
  isRcsbCcdCode,
  protonateHeavyLigand,
  selectPrimaryPdbLigand,
  type AimnetMolLike,
} from '$lib/plugins/aimnet2/protonate';

describe('aimnet2 Layer 3 plugin wiring, helpers & vendored runtime', () => {
  it('registers cleanly in PluginRegistry, ADAPTER_REGISTRY, ModelCard, Flow DSL, and selfhost allowlist', () => {
    expect(defaultPluginRegistry.getPlugin('aimnet2')).toBe(aimnet2Plugin);
    expect(ADAPTER_REGISTRY.aimnet2).toBe(AIMNET2_MANIFEST);
    expect(AIMNET2_WEIGHTS_BASE_URL).toContain(AIMNET2_HF_COMMIT);

    const card = getModelCardForAdapter('aimnet2');
    expect(card).not.toBeNull();
    expect(card!.weightsRepo).toBe('https://huggingface.co/ramithuh/aimnet2-webgpu');
    expect(card!.weightsRevision).toBe(AIMNET2_HF_COMMIT);
    expect(card!.paperUrl).toBe('https://doi.org/10.1039/D4SC08572H');
    expect(card!.citation).toContain('Anstine');

    const flowRes = parseFlowDsl('p:pdbId=1IEP~am2:taskMode=evaluate,ensembleMode=single');
    expect(flowRes.ok).toBe(true);
    expect(flowRes.graph!.nodes[1].adapterId).toBe('aimnet2');
    expect(flowRes.graph!.nodes[1].params.taskMode).toBe('evaluate');

    const aliasRes = parseFlowDsl('aimnet2-relax', { requireRunnable: false });
    expect(aliasRes.ok).toBe(true);
    expect(aliasRes.graph!.nodes[0].adapterId).toBe('aimnet2');
    expect(aliasRes.graph!.nodes[0].params.taskMode).toBe('relax');

    const repoRoot = resolve(import.meta.dirname, '../../../..');
    const selfhostSrc = readFileSync(join(repoRoot, 'server/selfhost-server.mjs'), 'utf8');
    expect(selfhostSrc).toContain("'aimnet2'");
    expect(existsSync(join(repoRoot, 'web/static/vendor/aimnet2/LICENSE'))).toBe(true);
    expect(existsSync(join(repoRoot, 'web/static/vendor/aimnet2/NOTICE'))).toBe(true);
    expect(existsSync(join(repoRoot, 'web/static/vendor/aimnet2/weights'))).toBe(false);
  });

  it('validates helpers, default multi-charge SDF, dipole, RMSD, and XYZ splitting', async () => {
    expect(estimateMoleculeCount(AIMNET2_DEFAULT_SDF)).toBe(3);
    expect(parseChargeOverride('auto')).toBeNull();
    expect(parseChargeOverride('')).toBeNull();
    expect(parseChargeOverride('-1')).toBe(-1);
    expect(parseChargeOverride('+2')).toBe(2);
    expect(() => parseChargeOverride('abc')).toThrow(/Invalid AIMNet2 charge/i);
    expect(() => parseChargeOverride('99')).toThrow(/outside supported range/i);

    expect(formatAimnet2Summary({ taskMode: 'relax', optimizer: 'lbfgs', ensembleMode: 'ensemble' })).toBe(
      'Relax (LBFGS) · 4× ens',
    );
    expect(formatAimnet2Summary({ taskMode: 'evaluate', ensembleMode: 'single' })).toBe(
      'Eval · 1× m0',
    );

    expect(formatMolecularFormula(['C', 'C', 'O', 'O', 'H', 'H', 'H'], -1)).toBe('C2H3O2 (-)');
    expect(formatMolecularFormula(['C', 'N', 'H', 'H'], 1)).toBe('CH2N (+)');

    // Simple HCl dipole: +0.2 e at +0.64 Å and -0.2 e at -0.64 Å -> 0.256 e·Å * 4.8032 = 1.2296 D
    const dip = computeDipoleDebye([1, 17], [0.64, 0, 0, -0.64, 0, 0], [0.2, -0.2]);
    expect(dip).toBeCloseTo(0.256 * 4.803204712570263, 4);

    expect(computeMaxForce([3, 4, 0, 0, 0, 1])).toBeCloseTo(5.0, 6);
    expect(computeCenteredRmsd([0, 0, 0, 1, 0, 0], [10, 0, 0, 11, 0, 0])).toBeCloseTo(0, 6);
    expect(computeMoleculeGeometry([0, 0, 0, 2, 0, 0])).toEqual({ rg: 1, maxDiameter: 2 });

    const twoXyz = '2\nH2 a\nH 0 0 0\nH 0.74 0 0\n2\nH2 b\nH 0 0 0\nH 0.80 0 0\n';
    expect(splitXyzFrames(twoXyz)).toHaveLength(2);

    // Vendored pure-ESM runtime parses all 3 default molecules with valid explicit hydrogens
    const vendorPath = resolve(import.meta.dirname, '../../../static/vendor/aimnet2/index.js');
    const mod = await import(/* @vite-ignore */ vendorPath);
    const mols = mod.parseSDFAll(AIMNET2_DEFAULT_SDF);
    expect(mols).toHaveLength(3);
    expect(mols.map((m: { charge: number }) => m.charge)).toEqual([0, -1, 1]);
    for (const m of mols) {
      expect(mod.validateExplicitHydrogens(m).ok).toBe(true);
    }
  });

  it('selects primary organic PDB ligand, auto-protonates heavy-atom poses via CCD template or geometry, and wires PDB -> GNINA -> AIMNet2 Flow DSL', async () => {
    expect(isRcsbCcdCode('STI')).toBe(true);
    expect(isRcsbCcdCode('MK1')).toBe(true);
    expect(isRcsbCcdCode('LIG')).toBe(false);
    expect(isRcsbCcdCode('UNL')).toBe(false);

    const samplePdb = [
      'MODEL        1',
      'HETATM    1  O   HOH A 101       1.000   2.000   3.000  1.00  0.00           O',
      'HETATM    2  S   SO4 A 102       4.000   5.000   6.000  1.00  0.00           S',
      'HETATM    3  C1  STI A 201       0.000   0.000   0.000  1.00  0.00           C',
      'HETATM    4  C2  STI A 201       1.400   0.000   0.000  1.00  0.00           C',
      'HETATM    5  N1  STI A 201       2.800   0.000   0.000  1.00  0.00           N',
      'HETATM    6  C1  EDO A 202       9.000   9.000   9.000  1.00  0.00           C',
      'ENDMDL',
      'MODEL        2',
      'HETATM    7  C1  BIG B 301       0.000   0.000   0.000  1.00  0.00           C',
      'HETATM    8  C2  BIG B 301       1.400   0.000   0.000  1.00  0.00           C',
      'HETATM    9  C3  BIG B 301       2.800   0.000   0.000  1.00  0.00           C',
      'HETATM   10  C4  BIG B 301       4.200   0.000   0.000  1.00  0.00           C',
      'ENDMDL',
    ].join('\n');

    expect(selectPrimaryPdbLigand(samplePdb)).toEqual({
      resName: 'STI',
      chainId: 'A',
      resSeq: 201,
      heavyCount: 3,
    });
    expect(selectPrimaryPdbLigand(samplePdb, 'SO4')?.resName).toBe('SO4');

    // Strip hydrogens AND reverse heavy-atom order from each default molecule, then protonate
    // using the original SDF as the RCSB CCD template (proves isomorphism + formal charge + 3D H placement).
    const vendorPath = resolve(import.meta.dirname, '../../../static/vendor/aimnet2/index.js');
    const mod = await import(/* @vite-ignore */ vendorPath);
    const fullMols: AimnetMolLike[] = mod.parseSDFAll(AIMNET2_DEFAULT_SDF);

    for (const full of fullMols) {
      const heavyIndices: number[] = [];
      for (let i = 0; i < full.numbers.length; i++) {
        if (full.numbers[i] !== 1) heavyIndices.push(i);
      }
      // Reverse heavy-atom order to mimic GNINA / PDB atom reordering
      const rev = [...heavyIndices].reverse();
      const heavyCoords = new Float64Array(rev.length * 3);
      rev.forEach((origIdx, newIdx) => {
        heavyCoords[3 * newIdx] = full.coords[3 * origIdx];
        heavyCoords[3 * newIdx + 1] = full.coords[3 * origIdx + 1];
        heavyCoords[3 * newIdx + 2] = full.coords[3 * origIdx + 2];
      });
      const stripped: AimnetMolLike = {
        title: full.title,
        numbers: rev.map((i) => full.numbers[i]),
        symbols: rev.map((i) => full.symbols[i]),
        coords: heavyCoords,
        charge: 0,
        formalCharges: new Array(rev.length).fill(0),
        bonds: [],
        properties: {},
      };

      const res = protonateHeavyLigand(stripped, full, mod.zToSymbol);
      expect(res.method).toBe('rcsb-ccd');
      expect(res.mol.numbers.length).toBe(full.numbers.length);
      expect(res.mol.charge).toBe(full.charge);
      expect(res.addedHydrogens).toBe(full.numbers.length - rev.length);
      expect(mod.validateExplicitHydrogens(res.mol).ok).toBe(true);

      // Heavy atoms remain bit-exact locked at input coordinates
      for (let k = 0; k < rev.length * 3; k++) {
        expect(res.mol.coords[k]).toBe(heavyCoords[k]);
      }

      // No steric clashes among placed atoms
      let minDist = Number.POSITIVE_INFINITY;
      for (let a = 0; a < res.mol.numbers.length; a++) {
        for (let b = a + 1; b < res.mol.numbers.length; b++) {
          const dx = res.mol.coords[3 * a] - res.mol.coords[3 * b];
          const dy = res.mol.coords[3 * a + 1] - res.mol.coords[3 * b + 1];
          const dz = res.mol.coords[3 * a + 2] - res.mol.coords[3 * b + 2];
          minDist = Math.min(minDist, Math.hypot(dx, dy, dz));
        }
      }
      expect(minDist).toBeGreaterThan(0.85);
    }

    // Geometric fallback path (novel ligand without CCD template) on H-stripped Aspirin
    const aspirin = fullMols[0];
    const aspHeavyIdx = aspirin.numbers.map((z, i) => (z !== 1 ? i : -1)).filter((i) => i >= 0);
    const aspCoords = new Float64Array(aspHeavyIdx.length * 3);
    aspHeavyIdx.forEach((orig, j) => {
      aspCoords[3 * j] = aspirin.coords[3 * orig];
      aspCoords[3 * j + 1] = aspirin.coords[3 * orig + 1];
      aspCoords[3 * j + 2] = aspirin.coords[3 * orig + 2];
    });
    const geomRes = protonateHeavyLigand(
      {
        title: 'novel-aspirin',
        numbers: aspHeavyIdx.map((i) => aspirin.numbers[i]),
        symbols: aspHeavyIdx.map((i) => aspirin.symbols[i]),
        coords: aspCoords,
        charge: 0,
        formalCharges: new Array(aspHeavyIdx.length).fill(0),
        bonds: [],
        properties: {},
      },
      null,
      mod.zToSymbol,
    );
    expect(geomRes.method).toBe('geometric');
    expect(geomRes.mol.numbers.length).toBe(aspirin.numbers.length);
    expect(mod.validateExplicitHydrogens(geomRes.mol).ok).toBe(true);

    // 2-branch Flow DSL: crystal ligand -> AIMNet2 alongside GNINA dock -> AIMNet2
    const dag = parseFlowDsl(
      'src:p:mode=pdb-id,pdbId=1IEP;src~cryst:am2:taskMode=relax;src~gn:taskMode=dock~docked:am2:taskMode=relax',
    );
    expect(dag.ok).toBe(true);
    expect(dag.graph!.nodes.map((n) => n.adapterId)).toEqual([
      'pdb-input',
      'aimnet2',
      'gnina',
      'aimnet2',
    ]);
    expect(dag.graph!.edges).toHaveLength(3);
  });

  it('enforces Phase 1 input-role honesty, opt-in sample presets, wired preflight, and apo-PDB bio-capabilities', () => {
    // AIMNet2 & ADMET-AI start empty with explicit samplePreset instead of hardcoded default text blobs
    const am2Mol = AIMNET2_MANIFEST.paramSchema!.find((f) => f.key === 'molText');
    expect(am2Mol?.defaultValue).toBe('');
    expect(am2Mol?.role).toBe('inputFallback');
    expect(am2Mol?.boundByPort).toEqual(['ligands', 'structure']);
    expect(am2Mol?.samplePreset?.value).toBe(AIMNET2_DEFAULT_SDF);

    const am2Res = AIMNET2_MANIFEST.paramSchema!.find((f) => f.key === 'ligandResName');
    const am2AddH = AIMNET2_MANIFEST.paramSchema!.find((f) => f.key === 'addHydrogens');
    expect(am2Res?.role).toBe('portExtractor');
    expect(am2Res?.boundByPort).toBe('structure');
    expect(am2AddH?.role).toBe('portExtractor');
    expect(am2AddH?.boundByPort).toEqual(['structure', 'ligands']);

    const adSmiles = ADMET_AI_MANIFEST.paramSchema!.find((f) => f.key === 'smiles');
    expect(adSmiles?.defaultValue).toBe('');
    expect(adSmiles?.role).toBe('inputFallback');
    expect(adSmiles?.boundByPort).toBe('ligands');
    expect(adSmiles?.samplePreset?.value).toBe(ADMET_AI_DEFAULT_SMILES);

    // Universal Port > Inline schema tagging on foldflow2, evodiff, stab-ddg
    const ffLen = ADAPTER_REGISTRY.foldflow2.paramSchema!.find((f) => f.key === 'length');
    expect(ffLen?.role).toBe('inputFallback');
    expect(ffLen?.boundByPort).toBe('sequences');
    const evoFixed = ADAPTER_REGISTRY.evodiff.paramSchema!.find((f) => f.key === 'fixedSequence');
    expect(evoFixed?.role).toBe('inputFallback');
    expect(evoFixed?.boundByPort).toBe('sequences');
    const stabMuts = STAB_DDG_MANIFEST.paramSchema!.find((f) => f.key === 'mutations');
    expect(stabMuts?.role).toBe('inputFallback');
    expect(stabMuts?.boundByPort).toBe('sequences');

    // Preflight: wired AIMNet2 ignores saved inline molText count (1 item, not 3) and respects single vs ensemble MB
    const wiredPre = estimateRunRequirements(
      {
        id: 't-wired',
        name: 'wired',
        nodes: [
          { id: 'p', adapterId: 'pdb-input', params: { mode: 'pdb-id', pdbId: '1IEP' } },
          {
            id: 'am',
            adapterId: 'aimnet2',
            params: { ensembleMode: 'single', molText: AIMNET2_DEFAULT_SDF },
          },
        ],
        edges: [{ fromNode: 'p', fromPort: 'structure', toNode: 'am', toPort: 'structure' }],
      },
      { registry: defaultPluginRegistry },
    );
    const amEntry = wiredPre.models.find((m) => m.key.startsWith('aimnet2:'));
    expect(amEntry?.plannedItems).toBe(1);
    expect(amEntry?.approxMB).toBeCloseTo(8.9, 1);

    const standalonePre = estimateRunRequirements(
      {
        id: 't-standalone',
        name: 'standalone',
        nodes: [
          {
            id: 'am',
            adapterId: 'aimnet2',
            params: { ensembleMode: 'ensemble', molText: AIMNET2_DEFAULT_SDF },
          },
        ],
        edges: [],
      },
      { registry: defaultPluginRegistry },
    );
    const amStandalone = standalonePre.models.find((m) => m.key.startsWith('aimnet2:'));
    expect(amStandalone?.plannedItems).toBe(3);
    expect(amStandalone?.approxMB).toBeCloseTo(35.4, 1);

    // Bio-capabilities: wiring apo demo-bundle or alphafold-db into AIMNet2 flags aimnet2-apo-structure error
    const apoIssues = validateBioCapabilities({
      id: 't-apo',
      name: 'apo',
      nodes: [
        { id: 'p', adapterId: 'pdb-input', params: { mode: 'demo-bundle' } },
        { id: 'am', adapterId: 'aimnet2', params: {} },
      ],
      edges: [{ fromNode: 'p', fromPort: 'structure', toNode: 'am', toPort: 'structure' }],
    });
    expect(apoIssues.some((i) => i.code === 'aimnet2-apo-structure' && i.severity === 'error')).toBe(true);

    const holoIssues = validateBioCapabilities({
      id: 't-holo',
      name: 'holo',
      nodes: [
        { id: 'p', adapterId: 'pdb-input', params: { mode: 'pdb-id', pdbId: '1IEP' } },
        { id: 'am', adapterId: 'aimnet2', params: {} },
      ],
      edges: [{ fromNode: 'p', fromPort: 'structure', toNode: 'am', toPort: 'structure' }],
    });
    expect(holoIssues.some((i) => i.code === 'aimnet2-apo-structure')).toBe(false);

    // Phase 2: Molecule Input -> AIMNet2 -> ADMET-AI Flow DSL & format-gate checks
    const molFlow = parseFlowDsl('mi:mode=ccd,ccdCode=STI~am2:taskMode=relax~ad:precision=fp16');
    expect(molFlow.ok).toBe(true);
    expect(molFlow.graph!.nodes.map((n) => n.adapterId)).toEqual([
      'molecule-input',
      'aimnet2',
      'admet-ai',
    ]);
    expect(molFlow.graph!.edges.map((e) => `${e.fromPort}->${e.toPort}`)).toEqual([
      'ligands->ligands',
      'ligands->ligands',
    ]);

    // Format gate: SMILES-only molecule-input -> AIMNet2 blocked cleanly
    const smilesToAm2 = validateBioCapabilities({
      id: 't-smi-am2',
      name: 'smi-am2',
      nodes: [
        { id: 'mi', adapterId: 'molecule-input', params: { mode: 'smiles', smiles: 'CCO' } },
        { id: 'am', adapterId: 'aimnet2', params: {} },
      ],
      edges: [{ fromNode: 'mi', fromPort: 'ligands', toNode: 'am', toPort: 'ligands' }],
    });
    expect(smilesToAm2.some((i) => i.code === 'aimnet2-smiles-only-ligands' && i.severity === 'error')).toBe(true);

    // Format gate: 3D-only SDF molecule-input -> ADMET-AI blocked cleanly
    const sdfToAdmet = validateBioCapabilities({
      id: 't-sdf-ad',
      name: 'sdf-ad',
      nodes: [
        { id: 'mi', adapterId: 'molecule-input', params: { mode: 'sdf-xyz', molText: AIMNET2_DEFAULT_SDF } },
        { id: 'ad', adapterId: 'admet-ai', params: {} },
      ],
      edges: [{ fromNode: 'mi', fromPort: 'ligands', toNode: 'ad', toPort: 'ligands' }],
    });
    expect(sdfToAdmet.some((i) => i.code === 'admet-missing-smiles' && i.severity === 'error')).toBe(true);

    // Auto-preview signature & 3D PDB conversion for Molecule Input
    expect(buildNodePreviewSignature({ adapterId: 'molecule-input', params: { mode: 'ccd', ccdCode: 'sti' } })).toBe('mol-ccd|STI');
    expect(buildNodePreviewSignature({ adapterId: 'molecule-input', params: { mode: 'ccd', ccdCode: '' } })).toBeNull();
    const pdbPreview = smallMoleculeItemToPdbText({
      id: 'asp-1',
      name: 'Aspirin',
      ccdCode: 'AIN',
      sdfText: AIMNET2_DEFAULT_SDF.split('$$$$')[0],
    });
    expect(pdbPreview).not.toBeNull();
    expect(pdbPreview!).toContain('HETATM    1');
    expect(pdbPreview!).toContain(' AIN L   1');
    expect(pdbPreview!).toContain('CONECT    1');
  });
});
