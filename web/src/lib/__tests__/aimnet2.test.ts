import { existsSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { parseFlowDsl } from '$lib/engine/flow-dsl';
import { getModelCardForAdapter } from '$lib/engine/model-cards';
import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { defaultPluginRegistry } from '$lib/plugins';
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

    const flowRes = parseFlowDsl('am2:taskMode=evaluate,ensembleMode=single');
    expect(flowRes.ok).toBe(true);
    expect(flowRes.graph!.nodes[0].adapterId).toBe('aimnet2');
    expect(flowRes.graph!.nodes[0].params.taskMode).toBe('evaluate');

    const aliasRes = parseFlowDsl('aimnet2-relax');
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
});
