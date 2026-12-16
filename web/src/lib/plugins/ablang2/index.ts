// Layer 3 Native ModelPlugin — ablang2 (AbLang2 / TCRLang Paired Antibody & TCR LM)

import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { getLegacyModelCardForAdapter } from '$lib/engine/model-cards';
import { PROTEIN_DOMAIN_ID } from '$lib/domains/protein-biopolymer';
import type { KernelAdapterManifest, KernelModelCardSpec, ModelPlugin } from '$lib/kernel';
import { formatAbLang2Summary, normalizeAbLang2Mode } from './helpers';
import { ABLANG2_MANIFEST, ABLANG2_WEIGHTS_MB } from './manifest';

const manifest = ((ADAPTER_REGISTRY as Record<string, unknown>)['ablang2'] ??
  ABLANG2_MANIFEST) as unknown as KernelAdapterManifest;

export { ABLANG2_MANIFEST } from './manifest';

export const ablang2Plugin: ModelPlugin = {
  id: 'ablang2',
  domainId: PROTEIN_DOMAIN_ID,
  manifest,
  execution: {
    runtime: 'wgsl-custom',
    fallback: {
      kind: 'cpu-js',
      moduleUrl: '/vendor/ablang2/cpu/index.js',
      degradedWarning:
        'Running AbLang2 on the CPU JS fallback (WebGPU unavailable).',
    },
    createWorker: async () => new (await import('./ablang2.worker?worker')).default(),
    supportsCooperativeAbort: true,
    abortGraceMs: 1500,
    vramLeaseMode: 'exclusive',
  },
  cachePolicy: {
    usesSharedOpfsStore: true,
  },
  share: {
    shortCode: 'a2',
  },
  catalog: {
    categoryId: 'property-prediction',
    conciseRole:
      'Paired antibody (VH|VL) & TCR (α|β) language model: CDR LLR, residue restoration, naturalness & embeddings',
    searchKeywords: [
      'ablang2',
      'ablang',
      'tcrlang',
      'antibody',
      'tcr',
      'cdr',
      'vh',
      'vl',
      'humanness',
      'naturalness',
      'llr',
      'restore',
      'infill',
      'embedding',
      'oxpig',
    ],
    buildSubGroups: () => [
      {
        id: 'ablang2-cdr-llr',
        label: 'AbLang2 · CDR Mutational LLR (Antibody)',
        description: 'Paired VH|VL log-likelihood ratios over 20 canonical AAs (~45.5 MB)',
        paramsPatch: { variant: 'ablang2-paired', mode: 'cdr_llr', precision: 'int8' },
        nodeLabel: 'AbLang2 (LLR)',
        approxMB: 45.5,
      },
      {
        id: 'ablang2-restore',
        label: 'AbLang2 · Restore Masked Residues',
        description: 'Fill "*" masked antibody positions in paired VH|VL context',
        paramsPatch: { variant: 'ablang2-paired', mode: 'restore', precision: 'int8' },
        nodeLabel: 'AbLang2 (Restore)',
        approxMB: 45.5,
      },
      {
        id: 'tcrlang-paired',
        label: 'TCRLang · Paired TCR α|β',
        description: 'Paired T-cell receptor scoring, restoration & embeddings (~45.5 MB)',
        paramsPatch: { variant: 'tcrlang-paired', mode: 'confidence', precision: 'int8' },
        nodeLabel: 'TCRLang',
        approxMB: 45.5,
      },
    ],
  },
  planner: {
    plannerRole: 'scorer',
    plannerRoles: ['scorer'],
    keywords: [
      'ablang2',
      'tcrlang',
      'antibody language model',
      'cdr llr',
      'antibody humanness',
      'antibody restoration',
      'paired vh vl',
    ],
    capabilities: [
      'antibody-scoring',
      'tcr-scoring',
      'mutation-landscape',
      'masked-restoration',
      'sequence-embedding',
      'per-residue-track',
    ],
  },
  modelCard: {
    resolveCard: (params) =>
      getLegacyModelCardForAdapter('ablang2', params) as unknown as KernelModelCardSpec,
  },
  display: {
    formatCanvasSummary: (params) => formatAbLang2Summary(params),
    compareEligible: true,
    resolveSlots: (params) => {
      const mode = normalizeAbLang2Mode(params.mode);
      const mutActive = mode === 'cdr_llr';
      const trackActive = mode === 'confidence' || mode === 'pll' || mode === 'cdr_llr';
      const embActive = mode === 'seqcoding' || mode === 'rescoding';
      return [
        {
          portName: 'mutations',
          direction: 'out',
          availability: mutActive ? 'active' : 'inactive-in-mode',
          ...(!mutActive
            ? { inactiveReason: 'Switch AbLang2 mode to CDR Mutational LLR to emit a MutationMatrix.' }
            : {}),
        },
        {
          portName: 'track',
          direction: 'out',
          availability: trackActive ? 'active' : 'inactive-in-mode',
          ...(!trackActive
            ? {
                inactiveReason:
                  'Switch AbLang2 mode to Confidence, PLL, or CDR LLR to emit a ResidueTrack.',
              }
            : {}),
        },
        {
          portName: 'embedding',
          direction: 'out',
          availability: embActive ? 'active' : 'inactive-in-mode',
          ...(!embActive
            ? {
                inactiveReason:
                  'Switch AbLang2 mode to Sequence Embedding or Per-Residue Embeddings to emit a SequenceEmbedding.',
              }
            : {}),
        },
        {
          portName: 'sequences',
          direction: 'out',
          availability: 'active',
        },
      ];
    },
  },
  preflight: (ctx) => {
    const mode = normalizeAbLang2Mode(ctx.params.mode);
    const precision = String(ctx.params.precision ?? 'int8').toLowerCase() === 'fp16' ? 'fp16' : 'int8';
    return {
      estimatedVramMB: manifest.estimatedVramMB,
      estimatedDownloadMB: ABLANG2_WEIGHTS_MB[precision],
      workItems: 1,
      outputCardinality: {
        sequences: 1,
        ...(mode === 'cdr_llr' ? { mutations: 1, track: 1 } : {}),
        ...(mode === 'confidence' || mode === 'pll' ? { track: 1 } : {}),
        ...(mode === 'seqcoding' || mode === 'rescoding' ? { embedding: 1 } : {}),
        ...(ctx.upstreamProfiles.structure ? { structure: 1 } : {}),
      },
      stageBreakdown: { score: 1 },
    };
  },
};
