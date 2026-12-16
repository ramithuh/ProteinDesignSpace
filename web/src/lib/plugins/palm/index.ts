// Layer 3 Native ModelPlugin — palm (PALM Amyloidogenicity Predictor)

import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { getLegacyModelCardForAdapter } from '$lib/engine/model-cards';
import { PROTEIN_DOMAIN_ID } from '$lib/domains/protein-biopolymer';
import type { KernelAdapterManifest, KernelModelCardSpec, ModelPlugin } from '$lib/kernel';
import { formatPalmSummary, normalizePalmVariant } from './helpers';
import { PALM_MANIFEST, PALM_OH_WEIGHTS_MB, PALM_WEIGHTS_MB } from './manifest';

const manifest = ((ADAPTER_REGISTRY as Record<string, unknown>)['palm'] ??
  PALM_MANIFEST) as unknown as KernelAdapterManifest;

export { PALM_MANIFEST } from './manifest';

export const palmPlugin: ModelPlugin = {
  id: 'palm',
  domainId: PROTEIN_DOMAIN_ID,
  manifest,
  execution: {
    runtime: 'wgsl-custom',
    fallback: {
      kind: 'cpu-js',
      moduleUrl: '/vendor/palm/cpu/index.js',
      degradedWarning:
        'Running PALM on the CPU JS fallback (WebGPU unavailable).',
    },
    createWorker: async () => new (await import('./palm.worker?worker')).default(),
    supportsCooperativeAbort: true,
    abortGraceMs: 1500,
    vramLeaseMode: 'exclusive',
  },
  cachePolicy: {
    usesSharedOpfsStore: true,
  },
  share: {
    shortCode: 'pl',
  },
  catalog: {
    categoryId: 'property-prediction',
    conciseRole:
      'Sequence & per-residue amyloidogenicity / aggregation propensity (5-fold LightAttention over ESM-2 8M)',
    searchKeywords: [
      'palm',
      'amyloid',
      'amyloidogenicity',
      'aggregation',
      'fibrillation',
      'waltzdb',
      'canya',
      'peptide',
      'developability',
      'esm2',
      'lightattention',
      'hotspot',
    ],
    buildSubGroups: () => [
      {
        id: 'palm-waltzdb',
        label: 'PALM · WaltzDB Fibrillation (ESM-2 8M)',
        description: '5-fold LightAttention over ESM-2 8M for peptide/protein amyloidogenicity (~25 MB)',
        paramsPatch: { variant: 'palm', precision: 'fp16' },
        nodeLabel: 'PALM',
        approxMB: 25.3,
      },
      {
        id: 'palm-nnk',
        label: 'PALM_NNK · CANYA Nucleation (ESM-2 8M)',
        description: '5-fold LightAttention over ESM-2 8M trained on CANYA NNK (~25 MB)',
        paramsPatch: { variant: 'palm_nnk', precision: 'fp16' },
        nodeLabel: 'PALM_NNK',
        approxMB: 25.3,
      },
      {
        id: 'palm-nnk-oh',
        label: 'PALM_NNK_OH · Fast OneHot',
        description: 'Ultra-compact (~60 KB) OneHot 5-fold LightAttention amyloid predictor',
        paramsPatch: { variant: 'palm_nnk_oh', precision: 'fp16' },
        nodeLabel: 'PALM (OneHot)',
        approxMB: 0.06,
      },
    ],
  },
  planner: {
    plannerRole: 'scorer',
    plannerRoles: ['scorer'],
    keywords: [
      'palm',
      'amyloid',
      'aggregation propensity',
      'fibrillation risk',
      'peptide aggregation',
      'developability',
    ],
    capabilities: [
      'amyloid-prediction',
      'aggregation-scoring',
      'per-residue-track',
      'sequence-scoring',
    ],
  },
  modelCard: {
    resolveCard: (params) =>
      getLegacyModelCardForAdapter('palm', params) as unknown as KernelModelCardSpec,
  },
  display: {
    formatCanvasSummary: (params) => formatPalmSummary(params),
    compareEligible: true,
  },
  preflight: (ctx) => {
    const variant = normalizePalmVariant(ctx.params.variant);
    const precision = String(ctx.params.precision ?? 'fp16').toLowerCase() === 'int8' ? 'int8' : 'fp16';
    const downloadMB =
      variant === 'palm_nnk_oh' ? PALM_OH_WEIGHTS_MB[precision] : PALM_WEIGHTS_MB[precision];
    const maxSeqs = Math.max(1, Math.min(64, Math.round(Number(ctx.params.maxSequences ?? 8) || 8)));
    const upSeqs = ctx.upstreamProfiles.sequences?.itemCount ?? 1;
    const count = Math.min(upSeqs, maxSeqs);
    return {
      estimatedVramMB: variant === 'palm_nnk_oh' ? 64 : manifest.estimatedVramMB,
      estimatedDownloadMB: downloadMB,
      workItems: count,
      outputCardinality: {
        track: 1,
        sequences: count,
        ...(ctx.upstreamProfiles.structure ? { structure: 1 } : {}),
      },
      stageBreakdown: { score: count },
    };
  },
};
