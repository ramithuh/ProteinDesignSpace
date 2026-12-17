// Layer 3 Native ModelPlugin — localfold-af2 (AlphaFold2, AF2-Multimer, RF3, Boltz-2, AF3, ESMFold2, BioEmu2)

import { ADAPTER_REGISTRY, LOCALFOLD_MODEL_OPTIONS } from '$lib/engine/registry';
import {
  BIOEMU2_DEFAULT_LAG_NS,
  BIOEMU2_DEFAULT_PROPAGATION_STEPS,
  BIOEMU2_DEFAULT_RECYCLES,
  BIOEMU2_DEFAULT_SAMPLES,
  BIOEMU2_DEFAULT_STEPS,
  BIOEMU2_DEFAULT_TRAJECTORIES,
  BIOEMU2_MAX_LAG_NS,
  BIOEMU2_MAX_PROPAGATION_STEPS,
  BIOEMU2_MAX_SAMPLES,
  BIOEMU2_MAX_TRAJECTORIES,
  BIOEMU2_MIN_LAG_NS,
  formatBioemu2LagNs,
} from '$lib/engine/bioemu2-constants';
import { getLegacyModelCardForAdapter } from '$lib/engine/model-cards';
import { computeUploadDigest, isValidSha256Hex } from '$lib/engine/param-validation';
import { PROTEIN_DOMAIN_ID } from '$lib/domains/protein-biopolymer';
import type { KernelAdapterManifest, KernelModelCardSpec, ModelPlugin } from '$lib/kernel';

const manifest = ADAPTER_REGISTRY['localfold-af2'] as unknown as KernelAdapterManifest;
const TEMPLATE_UPLOAD_META_KEYS = new Set([
  'missingTemplateUpload',
  'expectedTemplateSha256',
  'expectedTemplateFilename',
]);
const INLINE_TEMPLATE_SHARE_LIMIT = 1500;

/**
 * BioEmu2 conformers per sequence (1 for every other LocalFold family). In MD propagation
 * mode the same param counts trajectories (default 1, at most 8).
 */
function bioemu2Samples(params: Record<string, unknown>): number {
  const propagation = params.bioemu2Mode === 'propagation';
  const fallback = propagation ? BIOEMU2_DEFAULT_TRAJECTORIES : BIOEMU2_DEFAULT_SAMPLES;
  const max = propagation ? BIOEMU2_MAX_TRAJECTORIES : BIOEMU2_MAX_SAMPLES;
  return Math.max(1, Math.min(max, Math.round(numOr(params.numSamples, fallback))));
}

/** Frames per BioEmu2 propagation trajectory (frames 1..steps; the start x0 is not re-emitted). */
function bioemu2PropagationSteps(params: Record<string, unknown>): number {
  if (params.bioemu2Mode !== 'propagation') return 1;
  return Math.max(
    1,
    Math.min(
      BIOEMU2_MAX_PROPAGATION_STEPS,
      Math.round(numOr(params.propagationSteps, BIOEMU2_DEFAULT_PROPAGATION_STEPS)),
    ),
  );
}

function bioemu2LagNs(params: Record<string, unknown>): number {
  const lag = numOr(params.propagationLagNs, BIOEMU2_DEFAULT_LAG_NS);
  return lag > 0 ? Math.max(BIOEMU2_MIN_LAG_NS, Math.min(BIOEMU2_MAX_LAG_NS, lag)) : BIOEMU2_DEFAULT_LAG_NS;
}

function numOr(val: unknown, fallback: number): number {
  if (val === undefined || val === null || typeof val === 'boolean') return fallback;
  if (typeof val === 'string' && val.trim() === '') return fallback;
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

export const localfoldAf2Plugin: ModelPlugin = {
  id: 'localfold-af2',
  domainId: PROTEIN_DOMAIN_ID,
  manifest,
  execution: {
    runtime: 'wgsl-custom',
    fallback: { kind: 'none', reason: 'Requires WebGPU (or Host GPU server)' },
    createWorker: async () => new (await import('./localfold.worker?worker')).default(),
    vramLeaseMode: 'shared-if-fits',
    getWorkerIsolationKey: (params) => {
      const modelId = String(params.model ?? '').trim();
      // ESMFold2 and BioEmu2 (~815 MiB resident FP16 weights) each get a dedicated worker.
      return LOCALFOLD_MODEL_OPTIONS.find(
        (m) => m.id === modelId && (m.family === 'esmfold2' || m.family === 'bioemu2'),
      )?.id;
    },
  },
  cachePolicy: {
    cacheStoragePrefixes: ['localfold-'],
  },
  share: {
    shortCode: 'f',
    yamlKeyAliases: { model: 'foldModel' },
    prepareForShare: (params, { stripLargeUploads }) => {
      const next: Record<string, unknown> = {};
      let stripped = false;
      let strippedTemplateText: string | null = null;

      for (const [k, v] of Object.entries(params)) {
        if (TEMPLATE_UPLOAD_META_KEYS.has(k)) continue;
        if (
          k === 'templatePdbText' &&
          typeof v === 'string' &&
          v.length > INLINE_TEMPLATE_SHARE_LIMIT &&
          stripLargeUploads
        ) {
          stripped = true;
          strippedTemplateText = v;
          continue;
        }
        next[k] = v;
      }

      const existingShaRaw = String(params.expectedTemplateSha256 ?? '').trim().toLowerCase();
      const existingExpName = String(params.expectedTemplateFilename ?? '').trim();
      const curFilename = String(params.templateFilename ?? '').trim();
      let uploadDigest: string | undefined;
      let expectedFilename: string | undefined;

      if (stripped && stripLargeUploads && strippedTemplateText !== null) {
        delete next.templatePdbText;
        const computedSha = computeUploadDigest(strippedTemplateText);
        const expectedSha = existingShaRaw ? existingShaRaw : computedSha;
        next.missingTemplateUpload = true;
        next.expectedTemplateSha256 = expectedSha;
        uploadDigest = expectedSha;
        const expName = existingExpName || curFilename;
        if (expName) {
          next.expectedTemplateFilename = expName;
          expectedFilename = expName;
        }
      } else {
        const rawTpl = typeof params.templatePdbText === 'string' ? params.templatePdbText : '';
        const hasMissingFlag = Boolean(params.missingTemplateUpload);
        if (!rawTpl.trim() && (hasMissingFlag || existingShaRaw)) {
          stripped = true;
          delete next.templatePdbText;
          if (hasMissingFlag) next.missingTemplateUpload = true;
          if (existingShaRaw) {
            next.expectedTemplateSha256 = existingShaRaw;
            uploadDigest = existingShaRaw;
          }
          const expName = existingExpName || curFilename;
          if (expName) {
            next.expectedTemplateFilename = expName;
            expectedFilename = expName;
          }
        } else if (rawTpl.trim() && existingShaRaw) {
          const actualSha = computeUploadDigest(rawTpl);
          if (!isValidSha256Hex(existingShaRaw) || actualSha !== existingShaRaw) {
            if (isValidSha256Hex(existingShaRaw) && hasMissingFlag) {
              next.missingTemplateUpload = true;
            }
            next.expectedTemplateSha256 = existingShaRaw;
            uploadDigest = existingShaRaw;
            if (existingExpName) {
              next.expectedTemplateFilename = existingExpName;
              expectedFilename = existingExpName;
            }
          }
        }
      }

      return {
        params: next,
        stripped,
        ...(uploadDigest ? { uploadDigest } : {}),
        ...(expectedFilename ? { expectedFilename } : {}),
      };
    },
    restoreOmittedInlineAsset: (prevParams, nextParams) => {
      if (String(nextParams.templatePdbText ?? '').trim()) return null;
      const prevTplText = prevParams.templatePdbText;
      if (typeof prevTplText !== 'string' || prevTplText.length <= INLINE_TEMPLATE_SHARE_LIMIT) {
        return null;
      }
      const hasMissingMarker =
        Boolean(nextParams.missingTemplateUpload) ||
        Boolean(String(nextParams.expectedTemplateSha256 ?? '').trim());
      if (!hasMissingMarker) return null;

      const expectedSha = String(nextParams.expectedTemplateSha256 ?? '')
        .trim()
        .toLowerCase();
      if (expectedSha) {
        if (!isValidSha256Hex(expectedSha)) return null;
        if (computeUploadDigest(prevTplText) !== expectedSha) return null;
      }

      const restored: Record<string, unknown> = {
        ...nextParams,
        templatePdbText: prevTplText,
      };
      const restoredFilename =
        String(nextParams.templateFilename ?? '').trim() ||
        String(nextParams.expectedTemplateFilename ?? '').trim() ||
        String(prevParams.templateFilename ?? '').trim();
      if (restoredFilename) {
        restored.templateFilename = restoredFilename;
      }
      delete restored.missingTemplateUpload;
      delete restored.expectedTemplateSha256;
      delete restored.expectedTemplateFilename;
      return restored;
    },
  },
  catalog: {
    categoryId: 'fold',
    conciseRole: 'Predict 3D structures (AlphaFold2, RF3, Boltz-2, Nucleo RNA, AlphaFold 3 & more)',
    searchKeywords: [
      'localfold',
      'alphafold',
      'alphafold2',
      'af2',
      'multimer',
      'af3',
      'alphafold3',
      'rosettafold3',
      'rf3',
      'boltz2',
      'openbind0',
      'protenix2',
      'opendde',
      'mol1',
      'nucleo',
      'nucleo1',
      'rna',
      'rna3d',
      'intellifold2',
      'esmfold2',
      'bioemu2',
      'ensemble',
      'conformational',
      'md',
      'dynamics',
      'trajectory',
      'propagation',
      'fold',
    ],
    buildSubGroups: () =>
      LOCALFOLD_MODEL_OPTIONS.map((opt) => ({
        id: opt.id,
        label: opt.label,
        paramsPatch:
          opt.family === 'esmfold2'
            ? { model: opt.id, msaMode: 'single' }
            : opt.family === 'bioemu2'
              ? {
                  model: opt.id,
                  bioemu2Mode: 'equilibrium',
                  numSamples: BIOEMU2_DEFAULT_SAMPLES,
                  diffusionSteps: BIOEMU2_DEFAULT_STEPS,
                  recycles: BIOEMU2_DEFAULT_RECYCLES,
                }
              : { model: opt.id },
        nodeLabel: opt.shortLabel,
        approxMB: opt.approxMB,
        ...(opt.nonCommercial ? { badge: 'Non-Commercial' } : {}),
      })),
  },
  modelCard: {
    resolveCard: (params) =>
      getLegacyModelCardForAdapter('localfold-af2', params) as unknown as KernelModelCardSpec,
  },
  display: {
    formatCanvasSummary: (params) => {
      const modelId = String(params.model ?? 'monomer').trim();
      const meta =
        LOCALFOLD_MODEL_OPTIONS.find((m) => m.id === modelId) ?? LOCALFOLD_MODEL_OPTIONS[0];
      const rec = numOr(params.recycles, 1);
      const msaMode = String(params.msaMode ?? 'single');
      const msaTag =
        msaMode === 'mmseqs2'
          ? 'MMseqs2'
          : msaMode === 'target-only'
            ? 'target MSA'
            : msaMode === 'a3m'
              ? '.a3m'
              : 'single-seq';
      if (meta.family === 'esmfold2') {
        return `${meta.shortLabel} · single-seq · ${numOr(params.esmfold2Steps, 15)} scheduled steps`;
      }
      if (meta.family === 'bioemu2') {
        const samples = bioemu2Samples(params);
        const steps = numOr(params.diffusionSteps, BIOEMU2_DEFAULT_STEPS);
        if (params.bioemu2Mode === 'propagation') {
          // e.g. `BioEmu2 MD · 5×10ns · 50 steps` (frames × lag, then diffusion steps per frame)
          const trajTag = samples === 1 ? '' : ` · ${samples} traj`;
          return `${meta.shortLabel} MD${trajTag} · ${bioemu2PropagationSteps(params)}×${formatBioemu2LagNs(bioemu2LagNs(params))} · ${steps} steps`;
        }
        const mode = params.bioemu2Mode === 'structure' ? 'structure' : 'equilibrium';
        const bioRec = numOr(params.recycles, BIOEMU2_DEFAULT_RECYCLES);
        return `${meta.shortLabel} · ${mode} · ${samples} sample${samples === 1 ? '' : 's'} · ${steps} steps · ${bioRec} rec · ${msaTag}`;
      }
      if (meta.family === 'af3') {
        const steps = numOr(params.diffusionSteps, 25);
        const condTags: string[] = [];
        if (
          modelId === 'nucleo1' &&
          typeof params.secondaryStructure === 'string' &&
          params.secondaryStructure.trim().length > 0
        ) {
          condTags.push('+SS');
        }
        if (typeof params.templatePdbText === 'string' && params.templatePdbText.trim().length > 0) {
          condTags.push('+tpl');
        }
        const condSuffix = condTags.length > 0 ? ` · ${condTags.join(' ')}` : '';
        return `LocalFold · ${msaTag} · ${steps} steps · ${rec} rec${condSuffix}`;
      }
      return `LocalFold · ${msaTag} · ${rec} rec`;
    },
  },
  preflight: (ctx) => {
    const modelId = String(ctx.params.model ?? 'monomer').trim();
    const meta =
      LOCALFOLD_MODEL_OPTIONS.find((m) => m.id === modelId) ?? LOCALFOLD_MODEL_OPTIONS[0];
    const upSeqs = ctx.upstreamProfiles.sequences?.itemCount ?? 1;
    const isFollowUpstream =
      String(ctx.params.capMode ?? 'follow-upstream') === 'follow-upstream';
    const maxSeqs = isFollowUpstream
      ? 8
      : Math.max(1, Math.min(8, Math.round(numOr(ctx.params.maxSequences, 2))));
    const maxTotalFolds = Math.max(1, Math.min(64, Math.round(numOr(ctx.params.maxTotalFolds, 16))));
    const workItems = Math.max(1, Math.min(upSeqs, maxTotalFolds, Math.max(maxSeqs, 1)));
    const msaMode = String(ctx.params.msaMode ?? 'single');
    const usesColabFold =
      meta.family !== 'esmfold2' && (msaMode === 'mmseqs2' || msaMode === 'target-only');
    // BioEmu2 emits one fold + structure per sampled conformer of every folded sequence; MD
    // propagation emits `propagationSteps` frames for each of its `numSamples` trajectories.
    const conformers =
      meta.family === 'bioemu2' ? bioemu2Samples(ctx.params) * bioemu2PropagationSteps(ctx.params) : 1;
    return {
      estimatedVramMB: manifest.estimatedVramMB,
      estimatedDownloadMB: meta.approxMB,
      workItems,
      outputCardinality: { folds: workItems * conformers, structure: workItems * conformers },
      stageBreakdown: { fold: workItems },
      ...(usesColabFold
        ? {
            remoteTransfers: [
              {
                destination: 'api.colabfold.com',
                purpose: 'MMseqs2 evolutionary MSA search',
                mode: msaMode,
              },
            ],
          }
        : {}),
    };
  },
  inspector: {
    customWidgetId: 'localfold-checkpoint-msa-holo',
  },
};
