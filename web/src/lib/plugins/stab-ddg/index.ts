// Layer 3 Native ModelPlugin — stab-ddg (StaB-ddG Binding & Folding ΔΔG)

import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { getLegacyModelCardForAdapter } from '$lib/engine/model-cards';
import { PROTEIN_DOMAIN_ID } from '$lib/domains/protein-biopolymer';
import type { KernelAdapterManifest, KernelModelCardSpec, ModelPlugin } from '$lib/kernel';
import { formatStabDdgSummary } from './helpers';
import { STAB_DDG_MANIFEST } from './manifest';

const manifest = ((ADAPTER_REGISTRY as Record<string, unknown>)['stab-ddg'] ??
  STAB_DDG_MANIFEST) as unknown as KernelAdapterManifest;

export { STAB_DDG_MANIFEST } from './manifest';

export const stabDdgPlugin: ModelPlugin = {
  id: 'stab-ddg',
  domainId: PROTEIN_DOMAIN_ID,
  manifest,
  execution: {
    runtime: 'wgsl-custom',
    fallback: {
      kind: 'cpu-js',
      moduleUrl: '/vendor/stab-ddg/cpu/index.js',
      degradedWarning:
        'Running StaB-ddG on the CPU JS fallback (WebGPU unavailable).',
    },
    createWorker: async () => new (await import('./stab-ddg.worker?worker')).default(),
    supportsCooperativeAbort: true,
    abortGraceMs: 1500,
    vramLeaseMode: 'exclusive',
  },
  cachePolicy: {
    usesSharedOpfsStore: true,
  },
  share: {
    shortCode: 'sd',
  },
  catalog: {
    categoryId: 'property-prediction',
    conciseRole:
      'Protein–protein binding affinity & monomer folding ΔΔG via Monte Carlo ProteinMPNN',
    searchKeywords: [
      'stab-ddg',
      'stabddg',
      'ddg',
      'binding',
      'binding affinity',
      'ppi',
      'interface',
      'stability',
      'folding',
      'mutation',
      'multi-mutant',
      'proteinmpnn',
      'skempi',
    ],
    buildSubGroups: () => [
      {
        id: 'stab-ddg-binding',
        label: 'StaB-ddG · Binding ΔΔG (Complex)',
        description:
          'Protein–protein binding ΔΔG (complex − binder1 − binder2) for single or multi-mutants',
        paramsPatch: { variant: 'binding', precision: 'fp16', mcSamples: 20 },
        nodeLabel: 'StaB-ddG (Binding)',
        approxMB: 3.4,
      },
      {
        id: 'stab-ddg-stability',
        label: 'StaB-ddG · Folding ΔΔG (Monomer)',
        description:
          'Monomer folding stability ΔΔG (stability_finetuned) for single or multi-mutants',
        paramsPatch: { variant: 'stability', precision: 'fp16', mcSamples: 20 },
        nodeLabel: 'StaB-ddG (Stability)',
        approxMB: 3.4,
      },
    ],
  },
  planner: {
    plannerRole: 'scorer',
    plannerRoles: ['scorer'],
    keywords: [
      'stab-ddg',
      'binding ddg',
      'protein-protein binding affinity',
      'interface mutation',
      'folding ddg',
      'multi-mutant ddg',
    ],
    capabilities: [
      'binding-ddg',
      'stability-ddg',
      'multi-mutant-scoring',
      'interface-mutagenesis',
      'property-table',
    ],
  },
  modelCard: {
    resolveCard: (params) =>
      getLegacyModelCardForAdapter('stab-ddg', params) as unknown as KernelModelCardSpec,
  },
  display: {
    formatCanvasSummary: (params) => formatStabDdgSummary(params),
    compareEligible: true,
  },
  preflight: (ctx) => {
    const precision = String(ctx.params.precision ?? 'fp16').toLowerCase();
    const mcSamples = Math.max(1, Math.min(100, Math.round(Number(ctx.params.mcSamples ?? 20) || 20)));
    const mutCount = Math.max(
      1,
      String(ctx.params.mutations ?? '')
        .split(/[;\r\n]+/)
        .map((s) => s.trim())
        .filter((s) => s.length > 0 && !s.startsWith('#')).length ||
        (ctx.upstreamProfiles.sequences?.itemCount ?? 1),
    );
    return {
      estimatedVramMB: manifest.estimatedVramMB,
      estimatedDownloadMB: manifest.precisionWeightsMB?.[precision] ?? manifest.approxWeightsMB,
      workItems: mutCount * mcSamples,
      outputCardinality: { mutations: 1, table: 1, structure: 1 },
      stageBreakdown: { score: mutCount },
    };
  },
};
