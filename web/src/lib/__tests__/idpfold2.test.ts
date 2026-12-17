import { describe, expect, it } from 'vitest';
import {
  IDPFOLD2_ESM2_WEIGHTS_BASE_URL,
  IDPFOLD2_MANIFEST,
  IDPFOLD2_TRUNK_WEIGHTS_BASE_URL,
  IDPFOLD2_WEIGHTS_MB,
} from '$lib/plugins/idpfold2/manifest';
import {
  IDPFOLD2_SAMPLE_ABETA40,
  computeConformerMetrics,
  formatIdpFold2Summary,
  normalizeIdpFold2Sequence,
} from '$lib/plugins/idpfold2/helpers';
import { idpfold2Plugin } from '$lib/plugins/idpfold2';
import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { getModelCardForAdapter } from '$lib/engine/model-cards';
import { ADAPTER_TO_SHORT, parseFlowDsl } from '$lib/engine/flow-dsl';

describe('IDPFold2 plugin & helpers', () => {
  it('registers IDPFold2 in ADAPTER_REGISTRY, flow-dsl, and model-cards with split HF weight URLs', () => {
    expect(ADAPTER_REGISTRY.idpfold2).toBe(IDPFOLD2_MANIFEST);
    expect(IDPFOLD2_MANIFEST.stage).toBe('fold');
    expect(ADAPTER_TO_SHORT.idpfold2).toBe('i2');
    expect(IDPFOLD2_ESM2_WEIGHTS_BASE_URL).toContain('ramithuh/esm2-650m-webgpu/resolve/');
    expect(IDPFOLD2_TRUNK_WEIGHTS_BASE_URL).toContain('ramithuh/idpfold2-webgpu/resolve/');
    expect(IDPFOLD2_WEIGHTS_MB.total).toBeCloseTo(940.4, 1);

    const card = getModelCardForAdapter('idpfold2');
    expect(card).not.toBeNull();
    expect(card?.adapterId).toBe('idpfold2');
    expect(card?.paperUrl).toBe('https://doi.org/10.1038/s41586-026-11440-4');
    expect(card?.citation).toContain('Zhu');
    expect(card?.license).toContain('CC BY 4.0');
  });

  it('normalizes monomer, multimer (:, /, |), and FASTA sequences while flagging non-canonical AAs', () => {
    const mono = normalizeIdpFold2Sequence(`>abeta40\n${IDPFOLD2_SAMPLE_ABETA40.toLowerCase()}\n`);
    expect(mono.normalized).toBe(IDPFOLD2_SAMPLE_ABETA40);
    expect(mono.chains).toEqual([IDPFOLD2_SAMPLE_ABETA40]);
    expect(mono.totalLength).toBe(40);
    expect(mono.isMultimer).toBe(false);
    expect(mono.invalidChars).toEqual([]);

    const multi = normalizeIdpFold2Sequence('ACDEFG / HIKLMN | PQRSTV');
    expect(multi.normalized).toBe('ACDEFG:HIKLMN:PQRSTV');
    expect(multi.chains).toEqual(['ACDEFG', 'HIKLMN', 'PQRSTV']);
    expect(multi.totalLength).toBe(18);
    expect(multi.isMultimer).toBe(true);
    expect(multi.invalidChars).toEqual([]);

    const bad = normalizeIdpFold2Sequence('ACDXBZ');
    expect(bad.invalidChars).toEqual(['B', 'X', 'Z']);
  });

  it('computes Rg, end-to-end distance, and intra-chain Cα–Cα bond metrics accurately', () => {
    // Two chains of 2 residues each separated by 100 Å — inter-chain jump must NOT enter Cα–Cα bond stats
    const coords = new Float32Array([
      0, 0, 0,
      3.8, 0, 0,
      100, 0, 0,
      103.8, 0, 0,
    ]);
    const m = computeConformerMetrics(coords, [2, 2]);
    expect(m.caCaMeanA).toBeCloseTo(3.8, 5);
    expect(m.caCaMinA).toBeCloseTo(3.8, 5);
    expect(m.caCaMaxA).toBeCloseTo(3.8, 5);
    expect(m.reeA).toBeCloseTo(3.8, 5);
    expect(m.rgA).toBeGreaterThan(40);
  });

  it('enforces wire-aware crossValidate (empty draft allowed, unwired empty blocked on run, wired allowed)', () => {
    const cv = IDPFOLD2_MANIFEST.crossValidate!;
    // Draft (no connectedInputs context) allows empty fallback so ?flow=i2 loads cleanly
    expect(cv({ sequence: '', numSamples: 3, steps: 200 })).toEqual([]);
    // Unwired at run-preflight time requires a sequence
    expect(
      cv({ sequence: '', numSamples: 3, steps: 200 }, { connectedInputs: new Set() }).length,
    ).toBeGreaterThan(0);
    // Wired upstream SequenceSet passes even when inline sequence is empty
    expect(
      cv({ sequence: '', numSamples: 3, steps: 200 }, { connectedInputs: new Set(['sequences']) }),
    ).toEqual([]);
    // Non-canonical inline amino acid rejected
    expect(
      cv({ sequence: 'ACDEFGX', numSamples: 2, steps: 200 }, { connectedInputs: new Set() }).join(' '),
    ).toMatch(/canonical 20 amino acids/i);
  });

  it('formats canvas summaries and parses flow-dsl recipes (q -> i2 -> cg2all)', () => {
    expect(formatIdpFold2Summary({ numSamples: 5, steps: 200, samplingMode: 'vf' })).toBe(
      '5× conf · 200st · ODE',
    );
    expect(formatIdpFold2Summary({ numSamples: 2, steps: 100, samplingMode: 'sc' })).toBe(
      '2× conf · 100st · SDE',
    );

    const parsed = parseFlowDsl('q -> i2:numSamples=4,steps=100 -> cg2all', { requireRunnable: false });
    expect(parsed.ok, JSON.stringify(parsed.errors)).toBe(true);
    expect(parsed.graph?.nodes.map((n) => n.adapterId)).toEqual([
      'sequence-input',
      'idpfold2',
      'cg2all',
    ]);
    expect(
      idpfold2Plugin.preflight?.({
        params: { numSamples: 4 },
        connectedInputs: new Set(['sequences']),
        upstreamProfiles: {},
      }).workItems,
    ).toBe(4);
  });
});
