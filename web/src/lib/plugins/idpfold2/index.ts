// Layer 3 Native ModelPlugin — idpfold2 (IDPFold2 Nature 2026: ESM-2 650M + MoE flow matching)

import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { getLegacyModelCardForAdapter } from '$lib/engine/model-cards';
import { PROTEIN_DOMAIN_ID } from '$lib/domains/protein-biopolymer';
import type { KernelAdapterManifest, KernelModelCardSpec, ModelPlugin } from '$lib/kernel';
import { formatIdpFold2Summary } from './helpers';
import { IDPFOLD2_MANIFEST, IDPFOLD2_WEIGHTS_MB } from './manifest';

const manifest = ((ADAPTER_REGISTRY as Record<string, unknown>).idpfold2 ??
  IDPFOLD2_MANIFEST) as unknown as KernelAdapterManifest;

export {
  IDPFOLD2_MANIFEST,
  IDPFOLD2_ESM2_HF_COMMIT,
  IDPFOLD2_ESM2_WEIGHTS_BASE_URL,
  IDPFOLD2_TRUNK_HF_COMMIT,
  IDPFOLD2_TRUNK_WEIGHTS_BASE_URL,
} from './manifest';

export const idpfold2Plugin: ModelPlugin = {
  id: 'idpfold2',
  domainId: PROTEIN_DOMAIN_ID,
  manifest,
  execution: {
    runtime: 'wgsl-custom',
    fallback: { kind: 'none', reason: 'Requires WebGPU (or Host GPU server)' },
    createWorker: async () => new (await import('./idpfold2.worker?worker')).default(),
    supportsCooperativeAbort: true,
    abortGraceMs: 1500,
    vramLeaseMode: 'exclusive',
  },
  cachePolicy: {
    usesSharedOpfsStore: true,
  },
  share: {
    shortCode: 'i2',
  },
  catalog: {
    categoryId: 'prediction',
    conciseRole:
      'Cα conformational ensembles of IDPs, multidomain proteins & complexes (ESM-2 650M + MoE flow matching)',
    searchKeywords: [
      'idpfold2',
      'idp',
      'intrinsically disordered',
      'disordered protein',
      'conformational ensemble',
      'multidomain',
      'complex',
      'esm2',
      'esm-2',
      'flow matching',
      'moe',
      'ca trace',
      'folding',
      'nature 2026',
    ],
  },
  planner: {
    plannerRole: 'predictor',
    plannerRoles: ['predictor'],
    keywords: [
      'idpfold2',
      'idp',
      'intrinsically disordered protein',
      'conformational ensemble',
      'ensemble prediction',
      'multidomain ensemble',
      'disordered complex',
    ],
    capabilities: [
      'structure-prediction',
      'conformational-ensemble',
      'idp-folding',
      'multimer-ensemble',
    ],
  },
  modelCard: {
    resolveCard: (params) =>
      getLegacyModelCardForAdapter('idpfold2', params) as unknown as KernelModelCardSpec,
  },
  display: {
    formatCanvasSummary: (params) => formatIdpFold2Summary(params),
    compareEligible: true,
  },
  preflight: (ctx) => {
    const numSamples = Math.max(1, Math.min(32, Math.round(Number(ctx.params.numSamples ?? 3) || 3)));
    return {
      estimatedVramMB: manifest.estimatedVramMB,
      estimatedDownloadMB: Math.round(IDPFOLD2_WEIGHTS_MB.total),
      workItems: numSamples,
      outputCardinality: { structure: numSamples, table: 1 },
      stageBreakdown: { fold: numSamples },
    };
  },
};
