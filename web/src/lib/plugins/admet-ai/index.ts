// Layer 3 Native ModelPlugin — admet-ai (Chemprop v2 D-MPNN 41-endpoint ADMET predictor)

import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { getLegacyModelCardForAdapter } from '$lib/engine/model-cards';
import { PROTEIN_DOMAIN_ID } from '$lib/domains/protein-biopolymer';
import type { KernelAdapterManifest, KernelModelCardSpec, ModelPlugin } from '$lib/kernel';
import { formatAdmetAiSummary } from './helpers';
import { ADMET_AI_MANIFEST } from './manifest';

const manifest = ((ADAPTER_REGISTRY as Record<string, unknown>)['admet-ai'] ??
  ADMET_AI_MANIFEST) as unknown as KernelAdapterManifest;

export { ADMET_AI_MANIFEST } from './manifest';

export const admetAiPlugin: ModelPlugin = {
  id: 'admet-ai',
  domainId: PROTEIN_DOMAIN_ID,
  manifest,
  execution: {
    runtime: 'wgsl-custom',
    fallback: {
      kind: 'cpu-js',
      moduleUrl: '/vendor/admet-ai/cpu/index.js',
      degradedWarning:
        'Running ADMET-AI on the CPU JS fallback (WebGPU unavailable).',
    },
    createWorker: async () => new (await import('./admet-ai.worker?worker')).default(),
    supportsCooperativeAbort: true,
    abortGraceMs: 1500,
    vramLeaseMode: 'exclusive',
  },
  cachePolicy: {
    usesSharedOpfsStore: true,
  },
  share: {
    shortCode: 'ad',
  },
  catalog: {
    categoryId: 'property-prediction',
    conciseRole:
      '41-endpoint small-molecule ADMET profiling from SMILES (Chemprop v2 D-MPNN ensemble)',
    searchKeywords: [
      'admet',
      'admet-ai',
      'admetai',
      'chemprop',
      'dmpnn',
      'smiles',
      'small molecule',
      'toxicity',
      'solubility',
      'bbb',
      'herg',
      'cyp',
      'ames',
      'pk',
      'pharmacokinetics',
      'drug-likeness',
    ],
  },
  planner: {
    plannerRole: 'scorer',
    plannerRoles: ['scorer'],
    keywords: [
      'admet',
      'admet-ai',
      'small molecule admet',
      'smiles toxicity',
      'solubility prediction',
      'bbb permeability',
      'chemprop',
    ],
    capabilities: [
      'admet-prediction',
      'small-molecule-scoring',
      'smiles-property-table',
      'toxicity-screening',
    ],
  },
  modelCard: {
    resolveCard: (params) =>
      getLegacyModelCardForAdapter('admet-ai', params) as unknown as KernelModelCardSpec,
  },
  display: {
    formatCanvasSummary: (params) => formatAdmetAiSummary(params),
    compareEligible: false,
  },
  preflight: (ctx) => {
    const precision = String(ctx.params.precision ?? 'fp16').toLowerCase();
    const raw = String(ctx.params.smiles ?? '');
    const molCount = Math.max(
      1,
      raw
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter((l) => l.length > 0 && !l.startsWith('#')).length,
    );
    return {
      estimatedVramMB: manifest.estimatedVramMB,
      estimatedDownloadMB: manifest.precisionWeightsMB?.[precision] ?? manifest.approxWeightsMB,
      workItems: molCount,
      outputCardinality: { table: 1 },
      stageBreakdown: { score: molCount },
    };
  },
};
