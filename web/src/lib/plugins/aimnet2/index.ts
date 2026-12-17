// Layer 3 Native ModelPlugin — aimnet2 (AIMNet2 wB97M-D3 Neural Network Potential)

import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { getLegacyModelCardForAdapter } from '$lib/engine/model-cards';
import { PROTEIN_DOMAIN_ID } from '$lib/domains/protein-biopolymer';
import type { KernelAdapterManifest, KernelModelCardSpec, ModelPlugin } from '$lib/kernel';
import { estimateMoleculeCount, formatAimnet2Summary } from './helpers';
import { AIMNET2_MANIFEST, AIMNET2_WEIGHTS_MB } from './manifest';

const manifest = ((ADAPTER_REGISTRY as Record<string, unknown>).aimnet2 ??
  AIMNET2_MANIFEST) as unknown as KernelAdapterManifest;

export { AIMNET2_MANIFEST, AIMNET2_WEIGHTS_BASE_URL, AIMNET2_HF_COMMIT } from './manifest';

export const aimnet2Plugin: ModelPlugin = {
  id: 'aimnet2',
  domainId: PROTEIN_DOMAIN_ID,
  manifest,
  execution: {
    runtime: 'wgsl-custom',
    fallback: {
      kind: 'cpu-js',
      moduleUrl: '/vendor/aimnet2/cpu.js',
      degradedWarning: 'Running AIMNet2 on the pure-JS float64 CPU fallback (hardware WebGPU unavailable).',
    },
    createWorker: async () => new (await import('./aimnet2.worker?worker')).default(),
    supportsCooperativeAbort: true,
    abortGraceMs: 1500,
    vramLeaseMode: 'exclusive',
  },
  cachePolicy: {
    usesSharedOpfsStore: true,
  },
  share: {
    shortCode: 'am2',
  },
  catalog: {
    categoryId: 'property-prediction',
    conciseRole:
      'DFT-accurate (ωB97M-D3) MLIP energies, analytic forces, partial charges & ligand relaxation (AIMNet2)',
    searchKeywords: [
      'aimnet',
      'aimnet2',
      'mlip',
      'dft',
      'wb97m',
      'wb97m-d3',
      'isayev',
      'force field',
      'quantum',
      'relax',
      'minimize',
      'lbfgs',
      'fire',
      'conformer',
      'strain',
      'charges',
      'dipole',
      'small molecule',
      'ligand',
      'sdf',
      'xyz',
    ],
  },
  planner: {
    plannerRole: 'scorer',
    plannerRoles: ['scorer'],
    keywords: [
      'aimnet2',
      'quantum energy',
      'ligand relaxation',
      'ligand strain',
      'conformer ranking',
      'neural network potential',
      'mlip',
      'partial charges',
    ],
    capabilities: [
      'small-molecule-energy',
      'ligand-geometry-optimization',
      'conformer-ranking',
      'partial-charges',
      'ensemble-uncertainty',
    ],
  },
  modelCard: {
    resolveCard: (params) =>
      getLegacyModelCardForAdapter('aimnet2', params) as unknown as KernelModelCardSpec,
  },
  display: {
    formatCanvasSummary: (params) => formatAimnet2Summary(params),
    compareEligible: false,
  },
  preflight: (ctx) => {
    const ensMode = String(ctx.params.ensembleMode ?? 'ensemble').toLowerCase();
    const hasUpstream = ctx.connectedInputs.has('structure') || ctx.connectedInputs.has('ligands');
    const molCount = hasUpstream
      ? 1
      : Math.max(1, estimateMoleculeCount(String(ctx.params.molText ?? '')));
    return {
      estimatedVramMB: manifest.estimatedVramMB,
      estimatedDownloadMB:
        ensMode === 'single' ? AIMNET2_WEIGHTS_MB.single : AIMNET2_WEIGHTS_MB.ensemble,
      workItems: molCount,
      outputCardinality: { table: 1, structure: 1, ligands: molCount },
      stageBreakdown: { score: molCount },
    };
  },
};
