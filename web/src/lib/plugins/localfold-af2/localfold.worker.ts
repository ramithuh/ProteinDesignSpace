/// <reference lib="webworker" />
// Layer 3 Plugin Worker — localfold-af2 (sokrypton/localfold)
// Wrapped in Layer 1 `createWorkerHarness()` for standardized lifecycle, progress, and disposal.
// Supports AlphaFold2 monomer (models 1–5), AlphaFold2-Multimer v3 (models 1–5),
// ESMFold2 Experimental Fast (300M / 600M), BioEmu2 (conformational ensembles), and all AF3-lineage
// models (RoseTTAFold3, Boltz-2, OpenBind-0, Protenix-v2, OpenDDE, Mol-1, IntelliFold-2, AF3) loaded
// directly from /vendor/localfold/.

import { atom37ToPdb, chainIdsFromLengths, parsePdbBackbone } from '$lib/protein-ops/pdb';
import { computeGeometryStats } from '$lib/protein-ops/kabsch';
import {
  normalizeLocalFoldChainScores,
  resolveLocalFoldEffectiveConfig,
} from '$lib/engine/conditioning';
import {
  alignQueryToTemplate,
  assertInlineTemplateIntegrity,
  buildAf2TemplatePayload,
  buildAf3TemplateSlots,
  getLocalFoldTemplateDialectPolicy,
  hasInlineTemplateOrExpectation,
  LocalFoldTemplateError,
  parseRnaTemplateStructure,
  parseTemplateStructure,
  resolveAf3PolymerChainIds,
  validateDotBracketSecondaryStructure,
  type ParsedRnaTemplateStructure,
  type ParsedTemplateStructure,
  type ResolvedLocalFoldTemplateSource,
  type TemplateAlignmentResult,
} from '$lib/engine/localfold-template';
import { esmfold2Chains, esmfold2ParamIssue } from '$lib/engine/localfold-esmfold2';
import {
  computeCandidateIpsae,
  computeCandidateIpsae2,
  loadEsmfold2,
  tokenChainIdsFromBatchAsymId,
} from './localfold-esmfold2';
import {
  invokeHostCudaFold,
  shouldUseHostCudaKernel,
  toLocalFoldChainScoreInput,
} from './localfold-cuda-kernel';
import {
  bioemu2PropagationFrameLabel,
  estimateBioemu2Tokens,
  loadBioemu2,
  type LoadedBioemu2,
} from './localfold-bioemu2';
import { awaitDeviceOccupancyIfNeeded } from './localfold-occupancy';
import { formatBioemu2LagNs } from '$lib/engine/bioemu2-constants';
import { LOCALFOLD_MODEL_OPTIONS } from '$lib/engine/registry';
import { selectFoldWorkItems } from '$lib/engine/bio-capabilities';
import {
  clampLocalFoldRecycles,
  computeAf2MsaBudgets,
  createMsaSearchCache,
  parseCandidatePolymerChains,
  prepareAf3AlignmentForBatch,
  resolveAf2Tolerance,
  resolveMsaChainIdsSafely,
  resolveMsaForCandidate,
  selectLocalFoldRepresentative,
  type MmseqsApi,
} from '$lib/engine/localfold-msa';
import { fetchCachedBytes } from '$lib/engine/opfs-cache';
import { sha256Hex, type CollectionMember } from '$lib/engine/collections';
import { planLocalFoldFanout } from '$lib/engine/work-plan';
import { createDeviceLostGuard, createWorkerHarness, fnv1a, type WorkerRunContext } from '$lib/kernel';
import type {
  ArtifactProvenance,
  CollectionItemOutcome,
  ExcludedCandidateRecord,
  FoldedCandidate,
  FoldedStructure,
  SequenceCandidate,
  SequenceSet,
  StructureArtifact,
} from '$lib/engine/types';

declare const self: DedicatedWorkerGlobalScope;

const AF2_MODELS = new Set(['monomer', 'monomer-2', 'monomer-3', 'monomer-4', 'monomer-5']);
const AF2_MULTIMER_MODELS = new Set([
  'multimer',
  'multimer-2',
  'multimer-3',
  'multimer-4',
  'multimer-5',
]);
const ESMFOLD2_MODELS = new Set(['ef2-fast-300m', 'ef2-fast-600m']);
const BIOEMU2_MODELS = new Set(['bioemu2']);
const AF3_MODELS = new Set([
  'rosettafold3',
  'boltz2',
  'openbind0',
  'protenix2',
  'opendde',
  'mol1',
  'nucleo1',
  'intellifold2',
  'af3',
]);

// Pinned immutable Hugging Face revision for Nucleo (nucleo_post_casp v1.0.3, Apache-2.0) PR #2
// conditioned INT5-g32 bundle (484 tensors: ContactMapModule + RnaTemplateEmbedder, 278.0 MiB).
const NUCLEO1_REMOTE_WEIGHTS_BASE =
  'https://huggingface.co/ramithuh/nucleo1-webgpu/resolve/6afda3104a4980a330f38e73249ef7514b4b46c8/model-nucleo1-cond-int5/';

function collectOwnedTransferables(views: Array<ArrayBufferView | undefined>): Transferable[] {
  const seen = new Set<ArrayBuffer>();
  const out: Transferable[] = [];
  for (const v of views) {
    if (!v) continue;
    const buf = v.buffer;
    if (!(buf instanceof ArrayBuffer)) continue;
    if (v.byteOffset !== 0 || v.byteLength !== buf.byteLength) continue;
    if (seen.has(buf)) continue;
    seen.add(buf);
    out.push(buf);
  }
  return out;
}

function sequentialResNumsFromChainLengths(chainLengths: readonly number[]): number[] {
  const out: number[] = [];
  for (const len of chainLengths) {
    for (let k = 1; k <= len; k++) out.push(k);
  }
  return out;
}

/**
 * Safari omits `navigator.deviceMemory`, which would cause LocalFold's default `budgetForDevice()`
 * to assume a 4 GiB mobile phone (~1.33 GiB ceiling) on Apple Silicon / macOS desktops.
 * Provide a sensible desktop macOS fallback while preserving Chromium `deviceMemory` and mobile caps.
 */
function resolveLocalFoldMemoryBudgetBytes(): number | null {
  const nav =
    typeof navigator === 'object' && navigator !== null
      ? (navigator as Navigator & { deviceMemory?: number })
      : null;
  if (
    nav &&
    typeof nav.deviceMemory === 'number' &&
    Number.isFinite(nav.deviceMemory) &&
    nav.deviceMemory > 0
  ) {
    return null;
  }
  const ua = nav?.userAgent ?? '';
  const isMobile = /iPhone|iPad|iPod|Android|Mobile/i.test(ua);
  const isMacDesktop = !isMobile && /Macintosh|Mac OS X/i.test(ua);
  if (isMacDesktop) {
    const cores = typeof nav?.hardwareConcurrency === 'number' ? nav.hardwareConcurrency : 8;
    const estGiB = cores >= 10 ? 16 : 8;
    return Math.round((estGiB * 1024 * 1024 * 1024) / 3);
  }
  return null;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let lfCore: any = null;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let lfAf3: any = null;
let gpuDevice: GPUDevice | null = null;
// Intentional `gpuDevice.destroy()` on dispose must not run the device-lost recovery path.
const deviceLostGuard = createDeviceLostGuard();
let loadedModelKey: string | null = null;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let loadedAf2: any = null;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let loadedAf3: any = null;
let predictEsmfold2: Awaited<ReturnType<typeof loadEsmfold2>> | null = null;
let esmfold2Abort: AbortController | null = null;
let loadedBioemu2: LoadedBioemu2 | null = null;

async function importVendor(relPath: string) {
  const url = `${self.location.origin}/vendor/localfold/${relPath}`;
  return await import(/* @vite-ignore */ url);
}

async function ensureCoreModules(ctx: WorkerRunContext) {
  if (lfCore) return;
  ctx.progress('init', 0.02, 'Loading LocalFold WebGPU modules...');
  const [
    monomerMod,
    unifiedMod,
    chainsMod,
    a3mMod,
    a3mFeaturesMod,
    mmseqsMod,
    fixtureMod,
    storeMod,
    deltaStoreMod,
    manifestsMod,
    deviceMod,
    residentMod,
    occupancyMod,
    deviceProfileMod,
  ] = await Promise.all([
    importVendor('webgpu/af2/model/monomer.js'),
    importVendor('webgpu/af2/multimer/model.js'),
    importVendor('shared/input/chains.js'),
    importVendor('shared/input/a3m.js'),
    importVendor('webgpu/input/a3m-features.js'),
    importVendor('shared/input/mmseqs2-api.js'),
    importVendor('shared/bundles/alphafold-fixture.js'),
    importVendor('shared/bundles/http-tensor-store.js'),
    importVendor('shared/bundles/delta-tensor-store.js'),
    importVendor('shared/bundles/manifests/index.js'),
    importVendor('webgpu/runtime/device.js'),
    importVendor('webgpu/runtime/resident.js'),
    importVendor('webgpu/runtime/occupancy.js').catch((err) => {
      console.warn('[localfold] optional occupancy module unavailable:', err);
      return null;
    }),
    importVendor('webgpu/runtime/device-profile.js').catch((err) => {
      console.warn('[localfold] optional device-profile module unavailable:', err);
      return null;
    }),
  ]);
  lfCore = {
    AlphaFoldMonomerGpu: monomerMod.AlphaFoldMonomerGpu,
    AlphaFoldUnifiedGpu: unifiedMod.AlphaFoldUnifiedGpu,
    mergeChainA3ms: chainsMod.mergeChainA3ms,
    mergeUnpairedChainA3ms: chainsMod.mergeUnpairedChainA3ms,
    parseA3m: a3mMod.parseA3m,
    makeA3mFeaturesFor: a3mFeaturesMod.makeA3mFeaturesFor,
    generateMmseqs2Msa: mmseqsMod.generateMmseqs2Msa,
    generateMmseqs2ComplexMsa: mmseqsMod.generateMmseqs2ComplexMsa,
    expandSearchedChains: mmseqsMod.expandSearchedChains,
    mergeSearchedChains: mmseqsMod.mergeSearchedChains,
    singleSequenceA3m: mmseqsMod.singleSequenceA3m,
    AlphaFoldFixture: fixtureMod.AlphaFoldFixture,
    HttpTensorStore: storeMod.HttpTensorStore,
    DeltaTensorStore: deltaStoreMod.DeltaTensorStore,
    MODEL_BUNDLES: manifestsMod.MODEL_BUNDLES,
    graphFamily: manifestsMod.graphFamily,
    bundleBaseUrl: manifestsMod.bundleBaseUrl,
    loadManifest: manifestsMod.loadManifest,
    requestAlphaFoldDevice: deviceMod.requestAlphaFoldDevice,
    releaseAllWeights: residentMod.releaseAllWeights,
    releaseResidentWeights: residentMod.releaseResidentWeights,
    measureDeviceOccupancy: occupancyMod?.measureDeviceOccupancy,
    deviceTuning: deviceProfileMod?.deviceTuning,
    deviceDerivationsAllowed: deviceProfileMod?.deviceDerivationsAllowed,
  };
}

async function ensureAf3Modules(ctx: WorkerRunContext) {
  if (lfAf3) return;
  ctx.progress('init', 0.04, 'Loading LocalFold AF3 / RF3 / Boltz-2 WebGPU kernels...');
  const [
    foldMod,
    diffWeightsMod,
    weightsMod,
    featuriseMod,
    batchMod,
    dialectMod,
    residentMod,
    ccdMod,
    rnaTplMod,
    constraintsMod,
  ] = await Promise.all([
    importVendor('webgpu/af3/fold.js'),
    importVendor('shared/af3/weights/diffusion-weights.js'),
    importVendor('shared/af3/weights/weights.js'),
    importVendor('shared/af3/featurise/featurise.js'),
    importVendor('shared/af3/featurise/batch.js'),
    importVendor('shared/af3/dialect.js'),
    importVendor('webgpu/runtime/resident.js'),
    importVendor('shared/af3/featurise/ccd-component.js'),
    importVendor('shared/af3/featurise/rna-template.js'),
    importVendor('shared/af3/featurise/constraints.js'),
  ]);
  lfAf3 = {
    foldBatch: foldMod.foldBatch,
    foldWeights: diffWeightsMod.foldWeights,
    releaseWeights: weightsMod.releaseWeights,
    featuriseProtein: featuriseMod.featuriseProtein,
    af3BatchFromA3m: batchMod.af3BatchFromA3m,
    featuriserDialect: dialectMod.featuriserDialect,
    releaseResidentWeights: residentMod.releaseResidentWeights,
    ccdUrl: ccdMod.ccdUrl,
    parseCcdComponent: ccdMod.parseCcdComponent,
    rnaTemplateSlotFromStructure: rnaTplMod.rnaTemplateSlotFromStructure,
    normalizeRnaTemplateSlots: rnaTplMod.normalizeRnaTemplateSlots,
    hasContactMap: constraintsMod.hasContactMap,
    normalizeSecondaryStructure: constraintsMod.normalizeSecondaryStructure,
  };
}

function releaseCurrentModel() {
  try {
    loadedAf2?.store?.releaseDecoded?.();
    loadedAf2?.baseStore?.releaseDecoded?.();
  } catch {
    /* ignore */
  }
  try {
    if (loadedAf3?.weights && lfAf3?.releaseWeights) {
      lfAf3.releaseWeights(loadedAf3.weights);
    }
    loadedAf3?.store?.releaseDecoded?.();
  } catch {
    /* ignore */
  }
  try {
    // Release resident & streamed GPU weight buffers for BOTH AF2 and AF3 models
    if (gpuDevice && lfCore?.releaseAllWeights) {
      lfCore.releaseAllWeights(gpuDevice);
    } else if (gpuDevice && lfAf3?.releaseResidentWeights) {
      lfAf3.releaseResidentWeights(gpuDevice);
    }
  } catch {
    /* ignore */
  }
  try {
    // BioEmu2 keeps its network (~815 MiB FP16 weights) resident per device; give it back here.
    loadedBioemu2?.release(gpuDevice);
  } catch {
    /* ignore */
  }
  loadedBioemu2 = null;
  esmfold2Abort?.abort();
  esmfold2Abort = null;
  predictEsmfold2 = null;
  loadedAf2 = null;
  loadedAf3 = null;
  loadedModelKey = null;
}

async function ensureDevice() {
  if (gpuDevice) return;
  if (!('gpu' in navigator) || !navigator.gpu) {
    throw new Error('WebGPU is required for LocalFold but is not available in this browser');
  }
  const adapter =
    (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
    (await navigator.gpu.requestAdapter());
  if (!adapter) throw new Error('No compatible WebGPU adapter found for LocalFold');
  const dev: GPUDevice = await lfCore.requestAlphaFoldDevice(adapter, {
    memoryBudgetBytes: resolveLocalFoldMemoryBudgetBytes(),
  });
  gpuDevice = dev;
  deviceLostGuard.watch(dev, () => {
    if (gpuDevice === dev) {
      releaseCurrentModel();
      gpuDevice = null;
    }
  });
}

async function ensureModelLoaded(ctx: WorkerRunContext, modelKey: string, maxTargetTokens = 0) {
  await ensureCoreModules(ctx);

  if (loadedModelKey && loadedModelKey !== modelKey) {
    // Checkpoint switch: release only the previous model's weights (releaseAllWeights, upstream's
    // change-of-model path) and keep gpuDevice, so its ComputePipelineCache survives the switch.
    releaseCurrentModel();
  }

  await ensureDevice();

  if (!ESMFOLD2_MODELS.has(modelKey) && maxTargetTokens > 0 && gpuDevice) {
    const maxBindingBytes = Number(gpuDevice.limits?.maxStorageBufferBindingSize ?? 0);
    if (Number.isFinite(maxBindingBytes) && maxBindingBytes > 0) {
      const modelMeta = LOCALFOLD_MODEL_OPTIONS.find((m) => m.id === modelKey);
      const pairChannels = modelMeta?.pairChannels ?? 128;
      const tokenExpansionFactor = modelMeta?.tokenExpansionFactor ?? 1;
      const effectiveTokens = maxTargetTokens * tokenExpansionFactor;
      const requiredPairBytes = effectiveTokens * effectiveTokens * pairChannels * 4;
      if (requiredPairBytes > maxBindingBytes) {
        const bindingCeiling = Math.floor(
          Math.floor(Math.sqrt(maxBindingBytes / (pairChannels * 4))) / tokenExpansionFactor,
        );
        const reqMiB = (requiredPairBytes / (1024 * 1024)).toFixed(0);
        const limitMiB = (maxBindingBytes / (1024 * 1024)).toFixed(0);
        throw new Error(
          `Refusing to download ${modelMeta?.shortLabel ?? modelKey} weights: ${maxTargetTokens} tokens requires ~${reqMiB} MiB pair storage buffer (${pairChannels}-ch${tokenExpansionFactor > 1 ? `, ${tokenExpansionFactor}x structural tokens` : ''}), exceeding this WebGPU device's maxStorageBufferBindingSize (${limitMiB} MiB; hardware ceiling ~${bindingCeiling} residues).`,
        );
      }
    }
  }

  if (loadedModelKey === modelKey && (loadedAf2 || loadedAf3 || predictEsmfold2 || loadedBioemu2)) {
    await awaitDeviceOccupancyIfNeeded(gpuDevice, lfCore);
    return;
  }

  const makeWeightProgress = (label: string) => (prog: { loadedBytes: number; totalBytes: number }) => {
    const frac = prog.totalBytes > 0 ? prog.loadedBytes / prog.totalBytes : 0;
    const mb = (prog.loadedBytes / 1024 / 1024).toFixed(1);
    const totMb = (prog.totalBytes / 1024 / 1024).toFixed(0);
    ctx.progress('weights', frac, `${label} weights: ${mb} / ${totMb} MB`);
  };

  if (AF2_MODELS.has(modelKey) || AF2_MULTIMER_MODELS.has(modelKey)) {
    const isMultimer = AF2_MULTIMER_MODELS.has(modelKey);
    const labelPrefix = isMultimer ? 'AF2-Multimer v3' : 'AlphaFold2';
    const bundleMeta = lfCore.MODEL_BUNDLES[modelKey];
    let store;
    let baseStore = null;

    if (bundleMeta?.delta?.base) {
      const baseKey = bundleMeta.delta.base;
      const [baseManifest, deltaManifest] = await Promise.all([
        lfCore.loadManifest(baseKey),
        lfCore.loadManifest(modelKey),
      ]);
      baseStore = await lfCore.HttpTensorStore.fromManifest(
        lfCore.bundleBaseUrl(baseKey),
        baseManifest,
        makeWeightProgress(`${labelPrefix} base`),
      );
      baseStore.prefetch?.();
      const deltaStore = await lfCore.HttpTensorStore.fromManifest(
        lfCore.bundleBaseUrl(modelKey),
        deltaManifest,
        makeWeightProgress(`${labelPrefix} (${modelKey})`),
      );
      deltaStore.prefetch?.();
      store = new lfCore.DeltaTensorStore(baseStore, deltaStore);
    } else {
      const manifest = await lfCore.loadManifest(modelKey);
      store = await lfCore.HttpTensorStore.fromManifest(
        lfCore.bundleBaseUrl(modelKey),
        manifest,
        makeWeightProgress(labelPrefix),
      );
      store.prefetch?.();
    }

    const fixture = lfCore.AlphaFoldFixture.fromStore(store);
    try {
      const [
        embedding,
        templateTrack,
        extraStack,
        mainStack,
        structure,
        confidence,
        geometry,
        featureTables,
        paeBreaks,
      ] = await Promise.all([
        fixture.embeddingWeights(),
        isMultimer ? fixture.templateEmbeddingWeights() : fixture.templateWeights(),
        fixture.extraStackWeights(),
        fixture.mainStackWeights(),
        fixture.structureWeights(),
        fixture.confidenceWeights(),
        fixture.geometryTables(),
        fixture.queryOnlyFeatureTables(),
        fixture.tensor('confidencePaeBreaks'),
      ]);

      loadedAf2 = {
        store,
        baseStore,
        featureTables,
        paeBreaks,
        isMultimer,
        weights: {
          embedding,
          template: isMultimer ? undefined : templateTrack,
          templateEmbedding: isMultimer ? templateTrack : undefined,
          extraStack,
          mainStack,
          structure,
          lddt: confidence.lddt,
          pae: confidence.pae,
          geometry,
          distogram: undefined,
        },
      };
      loadedModelKey = modelKey;
    } catch (err) {
      try {
        store?.releaseDecoded?.();
        baseStore?.releaseDecoded?.();
      } catch {
        /* ignore */
      }
      throw err;
    }
    return;
  }

  if (ESMFOLD2_MODELS.has(modelKey)) {
    predictEsmfold2 = await loadEsmfold2(modelKey, importVendor, makeWeightProgress(modelKey));
    loadedModelKey = modelKey;
    return;
  }

  if (BIOEMU2_MODELS.has(modelKey)) {
    const makeBioemu2WeightProgress = (prog: { loadedBytes: number; totalBytes: number }) => {
      const frac = prog.totalBytes > 0 ? Math.min(1, prog.loadedBytes / prog.totalBytes) : 0;
      const mb = (prog.loadedBytes / 1024 / 1024).toFixed(1);
      const totMb = (prog.totalBytes / 1024 / 1024).toFixed(0);
      ctx.progress('weights', 0.04 + frac * 0.36, `BioEmu2 weights: ${mb} / ${totMb} MB`);
    };
    loadedBioemu2 = await loadBioemu2(importVendor, makeBioemu2WeightProgress);
    loadedModelKey = modelKey;
    return;
  }

  if (AF3_MODELS.has(modelKey)) {
    await ensureAf3Modules(ctx);
    const manifest = await lfCore.loadManifest(modelKey);
    let base = lfCore.bundleBaseUrl(modelKey);
    if (modelKey === 'nucleo1' && !/^https?:\/\//i.test(String(base ?? ''))) {
      base = NUCLEO1_REMOTE_WEIGHTS_BASE;
    }
    const store = await lfCore.HttpTensorStore.fromManifest(
      base,
      manifest,
      makeWeightProgress(`LocalFold ${modelKey}`),
    );
    store.prefetch?.();

    ctx.progress('weights', 0.96, `Preparing ${modelKey} weights...`);
    try {
      const weights = await lfAf3.foldWeights(store);
      loadedAf3 = { store, weights };
      loadedModelKey = modelKey;
    } catch (err) {
      try {
        store?.releaseDecoded?.();
      } catch {
        /* ignore */
      }
      throw err;
    }
    await awaitDeviceOccupancyIfNeeded(gpuDevice, lfCore);
    return;
  }

  throw new Error(`Unsupported LocalFold model "${modelKey}"`);
}

function splitChainSequences(cleanSeq: string, chainLengths: number[]): string[] {
  if (chainLengths.length <= 1) return [cleanSeq];
  const parts: string[] = [];
  let offset = 0;
  for (const len of chainLengths) {
    parts.push(cleanSeq.slice(offset, offset + len));
    offset += len;
  }
  return parts;
}

function buildTemplateProvenance(
  templateSource: ResolvedLocalFoldTemplateSource,
  alignment: TemplateAlignmentResult,
  templateSpanChains: boolean,
): Partial<ArtifactProvenance> {
  const warnings = [...templateSource.warnings, ...alignment.warnings];
  return {
    templateUsed: true,
    templateFormat: templateSource.format,
    templateDigest: templateSource.digest,
    templateMatchedResidues: alignment.matchedQueryResidues,
    templateTotalResidues: alignment.totalQueryResidues,
    templateSpanChains,
    ...(warnings.length > 0 ? { warnings } : {}),
  };
}

createWorkerHarness({
  async run(ctx) {
    const seqSet = ctx.inputs?.sequences as SequenceSet | undefined;
    if (!seqSet?.candidates?.length) {
      throw new Error('LocalFold requires an upstream SequenceSet with at least one sequence');
    }

    const templateInput = ctx.inputs?.template as StructureArtifact | undefined;
    const hasTemplatePortInput = templateInput !== undefined && templateInput !== null;
    const p = ctx.params ?? {};
    const modelKey = String(p.model ?? 'monomer').trim();
    const baseConfig = resolveLocalFoldEffectiveConfig({
      modelKey,
      templateInput,
      params: {
        model: modelKey,
        recycles: p.recycles,
        tolerance: p.tolerance,
        diffusionSteps: p.diffusionSteps,
        msaMode: p.msaMode,
        msaA3mText: p.msaA3mText,
        ligandCcdCodes: p.ligandCcdCodes,
        dnaSequences: p.dnaSequences,
        rnaSequences: p.rnaSequences,
        secondaryStructure: p.secondaryStructure,
        esmfold2Steps: p.esmfold2Steps,
        bioemu2Mode: p.bioemu2Mode,
        numSamples: p.numSamples,
        propagationSteps: p.propagationSteps,
        propagationLagNs: p.propagationLagNs,
        ligandSmiles: p.ligandSmiles,
        templatePdbText: p.templatePdbText,
        templateFilename: p.templateFilename,
        templateSpanChains: p.templateSpanChains,
      },
    });
    const {
      isAf2Mono,
      isAf2Multi,
      isAf3,
      isEsmfold2,
      isBioemu2,
      diffusionSteps,
      msaMode,
      msaA3mText,
      ligandCcdCodes,
      dnaSeqs,
      rnaSeqs,
      secondaryStructure,
      ligandSmiles,
      bioemu2Mode,
      numSamples,
      isBioemu2Propagation,
      propagationSteps,
      propagationLagNs,
      templateSpanChains,
      templateSource,
      templateSourceError,
    } = baseConfig;
    const effectiveTemplateSpanChains = isAf2Multi || isAf3 ? templateSpanChains : true;
    const recycles = clampLocalFoldRecycles(modelKey, baseConfig.recycles, isBioemu2 ? 3 : 1);
    const tolerance = resolveAf2Tolerance(modelKey, baseConfig.tolerance);
    if (!isAf2Mono && !isAf2Multi && !isAf3 && !isEsmfold2 && !isBioemu2) {
      throw new Error(`Unsupported LocalFold model "${modelKey}"`);
    }
    const hasRawTemplate = hasTemplatePortInput || hasInlineTemplateOrExpectation(p);
    // BioEmu2 MD propagation takes the template port / inline upload as its starting structure
    // x0 (matched atom-by-atom in the runner); every other BioEmu2 mode stays template-free.
    if (isBioemu2Propagation && !hasRawTemplate) {
      throw new Error(
        'BioEmu2 MD propagation requires an all-atom starting structure. Connect a Fold, PULCHRA, cg2all, or PDB node to the template port, or upload a PDB/mmCIF.',
      );
    }
    if (hasRawTemplate && !isBioemu2Propagation && !baseConfig.isTemplateCapable) {
      const modelShort =
        LOCALFOLD_MODEL_OPTIONS.find((m) => m.id === modelKey)?.shortLabel ?? modelKey;
      throw new LocalFoldTemplateError(
        'TEMPLATE_FREE_MODEL',
        isBioemu2
          ? `Structural templates are not supported by "${modelKey}" (${modelShort} is template-free). Switch BioEmu2 to MD propagation mode to start from this structure, or remove the template.`
          : `Structural templates are not supported by "${modelKey}" (${modelShort} is template-free). Switch to AF2 Model 1–2, AF2-Multimer, or an AF3-family model, or remove the template.`,
      );
    }
    assertInlineTemplateIntegrity(p, hasTemplatePortInput);
    if (templateSourceError) {
      throw new Error(templateSourceError);
    }
    const isRnaTemplateModel = baseConfig.templateFamily === 'rna';
    const parsedRnaTemplate: ParsedRnaTemplateStructure | null =
      templateSource && !isBioemu2Propagation && isRnaTemplateModel
        ? parseRnaTemplateStructure(templateSource.text)
        : null;
    const parsedTemplate: ParsedTemplateStructure | null =
      templateSource && !isBioemu2Propagation && !isRnaTemplateModel
        ? parseTemplateStructure(templateSource.text, {
            altlocFirst: getLocalFoldTemplateDialectPolicy(modelKey).altlocFirst,
            arginines: baseConfig.templateFamily === 'af3',
          })
        : null;
    const rawSecondaryStructure = p.secondaryStructure;
    if (
      rawSecondaryStructure !== undefined &&
      rawSecondaryStructure !== null &&
      String(rawSecondaryStructure).trim().length > 0
    ) {
      if (modelKey !== 'nucleo1') {
        throw new Error(
          `Secondary structure conditioning (secondaryStructure) is only supported by Nucleo ("nucleo1"), not "${modelKey}".`,
        );
      }
      const ssCheck = validateDotBracketSecondaryStructure(rawSecondaryStructure);
      if (!ssCheck.valid && ssCheck.error) {
        throw new Error(ssCheck.error);
      }
    }
    // Reject non-canonical DNA/RNA letters explicitly instead of silently stripping them (e.g. ACNGT -> ACGT)
    if (isAf3 || isEsmfold2 || isBioemu2) {
      const rawDnaTokens = Array.isArray(p.dnaSequences)
        ? (p.dnaSequences as unknown[]).map((s) => String(s ?? '').trim()).filter(Boolean)
        : String(p.dnaSequences ?? '')
            .split(/[:,;\s]+/)
            .map((s) => s.trim())
            .filter(Boolean);
      for (let dIdx = 0; dIdx < rawDnaTokens.length; dIdx++) {
        const bad = rawDnaTokens[dIdx].toUpperCase().match(/[^ACGTN]/);
        if (bad) {
          throw new Error(
            `Invalid DNA base "${bad[0]}" in DNA chain #${dIdx + 1} ("${rawDnaTokens[dIdx]}"). Only A, C, G, T, or unknown N are supported.`,
          );
        }
      }
      const rawRnaTokens = Array.isArray(p.rnaSequences)
        ? (p.rnaSequences as unknown[]).map((s) => String(s ?? '').trim()).filter(Boolean)
        : String(p.rnaSequences ?? '')
            .split(/[:,;\s]+/)
            .map((s) => s.trim())
            .filter(Boolean);
      for (let rIdx = 0; rIdx < rawRnaTokens.length; rIdx++) {
        const bad = rawRnaTokens[rIdx].toUpperCase().match(/[^ACGUN]/);
        if (bad) {
          throw new Error(
            `Invalid RNA base "${bad[0]}" in RNA chain #${rIdx + 1} ("${rawRnaTokens[rIdx]}"). Only A, C, G, U, or unknown N are supported.`,
          );
        }
      }
    }
    const lockedChains: string[] | undefined = Array.isArray(seqSet.lockedChains)
      ? seqSet.lockedChains
      : Array.isArray(p.lockedChains)
        ? (p.lockedChains as unknown[]).map((c) => String(c).trim()).filter(Boolean)
        : undefined;
    const chainRoles: Record<string, 'target' | 'binder' | 'scaffold'> | undefined =
      seqSet.chainRoles ??
      (p.chainRoles && typeof p.chainRoles === 'object'
        ? (p.chainRoles as Record<string, 'target' | 'binder' | 'scaffold'>)
        : undefined);
    const work = selectFoldWorkItems(seqSet, p);
    const maxSeqs = work.maxSequences;
    const rawMaxTotalFolds = Number(p.maxTotalFolds ?? 16);
    const maxTotalFolds = Number.isFinite(rawMaxTotalFolds)
      ? Math.max(1, Math.min(64, Math.round(rawMaxTotalFolds)))
      : 16;
    const seed = Number(p.seed ?? 0);

    if (isEsmfold2) {
      const issue = esmfold2ParamIssue(p);
      if (issue) throw new Error(issue);
    }

    interface ResolvedFoldTarget {
      cand: SequenceCandidate;
      seed: number;
      designKey?: string;
      designIndex?: number;
      sequenceKey?: string;
      foldKey?: string;
    }

    // Detect multi-backbone SequenceSet via distinct non-empty designKey / sourceStructureId anchors
    const distinctParentAnchors = new Set<string>();
    for (const cand of seqSet.candidates) {
      const anchor = (cand.designKey ?? cand.sourceStructureId ?? '').trim();
      if (anchor && anchor.toLowerCase() !== 'none') {
        distinctParentAnchors.add(anchor);
      }
    }
    const isMultiBackbone = distinctParentAnchors.size > 1;

    let targets: ResolvedFoldTarget[];
    let excludedCandidates: ExcludedCandidateRecord[];

    if (!isMultiBackbone) {
      // Legacy single-backbone path: exact selectFoldWorkItems slice & seed + i semantics
      targets = work.selected.map((cand, i) => ({
        cand,
        seed: seed + i,
        ...(cand.designKey ? { designKey: cand.designKey } : {}),
        ...(cand.designIndex !== undefined ? { designIndex: cand.designIndex } : {}),
        ...(cand.sequenceKey ? { sequenceKey: cand.sequenceKey } : {}),
      }));
      excludedCandidates = work.excludedCandidates;
    } else {
      // Multi-backbone fan-out via authoritative planLocalFoldFanout (round-robin across backbones, capped at maxTotalFolds)
      const groupOrder = new Map<string, number>();
      const origIndexByKey = new Map<string, number>();
      const origIdByKey = new Map<string, string>();
      const usedKeys = new Set<string>();

      const seqMembers: CollectionMember<SequenceCandidate>[] = seqSet.candidates.map((cand, idx) => {
        const designAnchor = (cand.designKey ?? cand.sourceStructureId ?? '').trim();
        const hasDesign = designAnchor.length > 0 && designAnchor.toLowerCase() !== 'none';
        const designKey = hasDesign ? designAnchor : undefined;
        let designIndex = cand.designIndex;
        if (designKey !== undefined && designIndex === undefined) {
          if (!groupOrder.has(designKey)) groupOrder.set(designKey, groupOrder.size);
          designIndex = groupOrder.get(designKey);
        }
        let seqKey = (cand.sequenceKey ?? cand.key ?? cand.id).trim() || `seq-${idx}`;
        if (usedKeys.has(seqKey)) {
          seqKey = `${seqKey}::${idx}`;
        }
        usedKeys.add(seqKey);
        origIndexByKey.set(seqKey, idx);
        origIdByKey.set(seqKey, cand.id);
        const ordinal =
          typeof cand.sampleIndex === 'number' && Number.isInteger(cand.sampleIndex) && cand.sampleIndex >= 0
            ? cand.sampleIndex
            : idx;
        return {
          key: seqKey,
          ordinal,
          memberKind: 'SequenceCandidate',
          lineage: {
            ...(designKey ? { designKey, designIndex } : {}),
            sequenceKey: seqKey,
            sequenceIndex: ordinal,
            ...(cand.sourceStructureId && cand.sourceStructureId.toLowerCase() !== 'none'
              ? {
                  sourceStructure: {
                    artifactId: cand.sourceStructureId,
                    payloadDigest: '',
                    ...(designKey ? { designKey } : {}),
                  },
                }
              : {}),
            parentKeys: designKey ? [designKey] : [],
          },
          payload: cand,
          summary: {
            label: cand.id,
            residueCount: cand.sequence.length,
            sequenceDigest: sha256Hex(cand.sequence),
            score: cand.score,
            globalScore: cand.globalScore,
          },
        };
      });

      const fanoutPlan = planLocalFoldFanout(seqMembers, {
        foldModelId: modelKey,
        baseSeed: seed,
        perDesignTopK: maxSeqs,
        samplesPerSequence: 1,
        maxFolds: maxTotalFolds,
        ranking: 'mpnn-score',
      });

      targets = fanoutPlan.selected.map((planned) => ({
        cand: planned.sequenceMember.payload!,
        seed: planned.seed,
        designKey: planned.designKey ?? planned.sequenceMember.payload?.designKey,
        designIndex: planned.designIndex ?? planned.sequenceMember.payload?.designIndex,
        sequenceKey: planned.sequenceKey,
        foldKey: planned.foldKey,
      }));

      excludedCandidates = fanoutPlan.excluded.map((ex, exIdx) => {
        const refKey = ex.lineage?.sequenceKey ?? ex.key;
        return {
          key: ex.key,
          id: origIdByKey.get(refKey) ?? ex.key,
          index: origIndexByKey.get(refKey) ?? targets.length + exIdx,
          reason: ex.reason ?? `Excluded by LocalFold fan-out policy (maxSequences=${maxSeqs}, maxTotalFolds=${maxTotalFolds})`,
        };
      });
    }

    const modelMeta = LOCALFOLD_MODEL_OPTIONS.find((m) => m.id === modelKey);
    const defaultMaxFoldResidues = isAf2Mono || isAf2Multi ? 768 : 512;
    const rawMaxFoldResidues = Number(ctx.maxFoldResidues);
    const maxFoldResidues =
      Number.isFinite(rawMaxFoldResidues) && rawMaxFoldResidues >= 64
        ? Math.round(rawMaxFoldResidues)
        : defaultMaxFoldResidues;
    const extraPolymerTokens = isBioemu2
      ? estimateBioemu2Tokens({ proteinChains: [], dnaSeqs, rnaSeqs, ligandCcdCodes, ligandSmiles })
      : isAf3 || isEsmfold2
        ? dnaSeqs.reduce((sum, s) => sum + s.length, 0) +
          rnaSeqs.reduce((sum, s) => sum + s.length, 0) +
          ligandCcdCodes.length
        : 0;
    let maxTargetTokens = 0;
    for (const { cand } of targets) {
      const proteinLen = cand.sequence.replace(/[\s/:,]+/g, '').length;
      if (proteinLen === 0) {
        throw new Error(`Refusing to fold "${cand.id}": sequence is empty`);
      }
      const totalTokens = proteinLen + extraPolymerTokens;
      if (totalTokens > maxFoldResidues) {
        const candPoly = cand.polymerType ?? seqSet.polymerType;
        const candAllNucleic =
          Array.isArray(cand.chainKinds) && cand.chainKinds.length > 0
            ? cand.chainKinds.every((k) => k === 'rna' || k === 'dna')
            : candPoly === 'rna' || candPoly === 'dna';
        const candUnit = candAllNucleic
          ? 'nt'
          : candPoly === 'mixed' || Boolean(cand.chainKinds?.some((k) => k !== 'protein'))
            ? 'res'
            : 'aa';
        const sizeDesc =
          extraPolymerTokens > 0
            ? `${proteinLen} ${candUnit} + ${extraPolymerTokens} nucleic/ligand = ${totalTokens} tokens`
            : `${proteinLen} ${candUnit}`;
        throw new Error(
          `Refusing to fold "${cand.id}" (${sizeDesc}) with ${modelMeta?.shortLabel ?? modelKey}: exceeds WebGPU memory ceiling (${maxFoldResidues} residues). Raise "Max fold len" in the GPU / Compute menu or crop the target domain before running.`,
        );
      }
      if (totalTokens > maxTargetTokens) maxTargetTokens = totalTokens;
    }
    const parsedCandsByTarget: Array<ReturnType<typeof parseCandidatePolymerChains>> = [];
    const alignmentsByTarget: Array<TemplateAlignmentResult | null> = [];
    for (let i = 0; i < targets.length; i++) {
      const { cand } = targets[i];
      const parsedCand = parseCandidatePolymerChains(
        cand.sequence,
        cand.chainLengths,
        cand.chainKinds,
        cand.polymerType ?? seqSet.polymerType,
      );
      parsedCandsByTarget.push(parsedCand);
      const hasPrimaryNucleic = parsedCand.chainKinds.some((k) => k !== 'protein');
      if (hasPrimaryNucleic && !isAf3) {
        if (isEsmfold2 || isBioemu2) {
          throw new Error(
            `Refusing to fold primary nucleic acid chain(s) in "${cand.id}" with ${modelMeta?.shortLabel ?? modelKey}: ${modelMeta?.shortLabel ?? modelKey} requires protein-only primary sequences (supply nucleic strands via DNA/RNA holo parameters, or switch to Nucleo / an AF3-class model).`,
          );
        }
        throw new Error(
          `Refusing to fold nucleic acid chain(s) in "${cand.id}" with ${modelMeta?.shortLabel ?? modelKey}: AlphaFold2 only folds protein chains. Switch to Nucleo (RNA) or an AF3-class model.`,
        );
      }
      if (!isEsmfold2) {
        const cleanSeq = parsedCand.cleanSeq;
        if (cleanSeq.length === 0) {
          throw new Error(`Refusing to fold "${cand.id}": sequence is empty`);
        }
        // Inspect raw (pre-coercion) chain segments so genuine 'N' counts as valid in RNA/DNA
        // while invalid letters (e.g. 'Z'/'X') that parseCandidatePolymerChains coerced to 'N' are still caught.
        const rawStripped = cand.sequence.toUpperCase().replace(/[\s/:,]+/g, '');
        let rawOffset = 0;
        for (let cIdx = 0; cIdx < parsedCand.chainSeqs.length; cIdx++) {
          const cSeq = parsedCand.chainSeqs[cIdx];
          const rawSeg =
            rawOffset + cSeq.length <= rawStripped.length
              ? rawStripped.slice(rawOffset, rawOffset + cSeq.length)
              : cSeq;
          rawOffset += cSeq.length;
          const cKind = parsedCand.chainKinds[cIdx];
          if (cKind === 'rna') {
            const validCount = (rawSeg.match(/[ACGUN]/g) ?? []).length;
            if (validCount / rawSeg.length < 0.5) {
              throw new Error(
                `Refusing to fold "${cand.id}": RNA chain #${cIdx + 1} has ${rawSeg.length - validCount}/${rawSeg.length} non-canonical bases.`,
              );
            }
          } else if (cKind === 'dna') {
            const validCount = (rawSeg.match(/[ACGTN]/g) ?? []).length;
            if (validCount / rawSeg.length < 0.5) {
              throw new Error(
                `Refusing to fold "${cand.id}": DNA chain #${cIdx + 1} has ${rawSeg.length - validCount}/${rawSeg.length} non-canonical bases.`,
              );
            }
          } else {
            const validCount = (rawSeg.match(/[ACDEFGHIKLMNPQRSTVWY]/g) ?? []).length;
            if (validCount / rawSeg.length < 0.5) {
              throw new Error(
                `Refusing to fold "${cand.id}": ${rawSeg.length - validCount}/${rawSeg.length} residues are unknown/non-canonical (>50% unknown). Check the upstream generator output.`,
              );
            }
          }
        }
      }
      if (parsedTemplate) {
        const queryChains = parsedCand.chainSeqs
          .map((seq, idx) => ({
            chainId:
              cand.chainIds?.[idx]?.trim() ||
              (idx < 26 ? String.fromCharCode(65 + idx) : `C${idx + 1}`),
            sequence: seq,
          }))
          .filter((c) => c.sequence.length > 0);
        alignmentsByTarget.push(alignQueryToTemplate(queryChains, parsedTemplate));
      } else {
        alignmentsByTarget.push(null);
      }
    }

    const ef2Chains = isEsmfold2 ? targets.map(({ cand }) => esmfold2Chains(cand, maxFoldResidues)) : [];
    const maxEf2ResidueLength = isEsmfold2
      ? ef2Chains.reduce((mx, chs) => Math.max(mx, chs.join('').length), 0)
      : 0;
    const effectiveConfig = isEsmfold2
      ? resolveLocalFoldEffectiveConfig({
          modelKey,
          params: p,
          maxResidueLength: maxEf2ResidueLength,
        })
      : baseConfig;
    const effectiveEsmfold2Steps = effectiveConfig.effectiveEsmfold2Steps;
    const hasPrimaryNucleicTarget = parsedCandsByTarget.some((pc) =>
      pc.chainKinds.some((k) => k !== 'protein'),
    );
    const hasHoloContext =
      hasPrimaryNucleicTarget ||
      dnaSeqs.length > 0 ||
      rnaSeqs.length > 0 ||
      ligandCcdCodes.length > 0 ||
      ligandSmiles.length > 0;
    const hasMultiChainTarget = parsedCandsByTarget.some((pc) => pc.chainLengths.length > 1);
    const useHostCuda = shouldUseHostCudaKernel({
      hostKernel: ctx.hostKernel,
      modelKey,
      isAf2Mono,
      isAf2Multi,
      isEsmfold2,
      hasTemplate: Boolean(parsedTemplate || parsedRnaTemplate),
      hasHoloContext,
      hasMultiChainTarget,
    });
    if (useHostCuda) {
      // Release any previously resident WebGPU weights so the host GPU has clean headroom for CUDA.
      if (loadedModelKey) {
        releaseCurrentModel();
      }
      if (!isEsmfold2) {
        await ensureCoreModules(ctx);
      }
    } else {
      await ensureModelLoaded(ctx, modelKey, maxTargetTokens);
    }
    if (ctx.signal.aborted) {
      throw new Error('Workflow run cancelled');
    }
    const folds: FoldedCandidate[] = [];
    const sourceStructureId = seqSet.sourceStructureId ?? seqSet.parentStructureId;
    const msaCache = createMsaSearchCache();
    const mmseqsApi: MmseqsApi = lfCore
      ? {
          generateMmseqs2Msa: lfCore.generateMmseqs2Msa,
          generateMmseqs2ComplexMsa: lfCore.generateMmseqs2ComplexMsa,
          expandSearchedChains: lfCore.expandSearchedChains,
          mergeSearchedChains: lfCore.mergeSearchedChains,
          singleSequenceA3m: lfCore.singleSequenceA3m,
          parseA3m: lfCore.parseA3m,
          graphFamily: lfCore.graphFamily,
        }
      : (undefined as unknown as MmseqsApi);

    if (isBioemu2) {
      if (!gpuDevice || !loadedBioemu2) throw new Error('BioEmu2 was not initialized');
      // MD propagation emits `propagationSteps` frames for each of its `numSamples` trajectories.
      const totalConformers = targets.length * numSamples * propagationSteps;
      if (isBioemu2Propagation && !templateSource) {
        throw new Error('BioEmu2 MD propagation requires an all-atom starting structure.');
      }
      for (let i = 0; i < targets.length; i++) {
        if (ctx.signal.aborted) {
          throw new Error('Workflow run cancelled');
        }
        const target = targets[i];
        const cand = target.cand;
        const parsedCand = parsedCandsByTarget[i];
        const { chainSeqs } = parsedCand;
        const msaChainInfo = resolveMsaChainIdsSafely({
          chainCount: chainSeqs.length,
          candidateChainIds: cand.chainIds,
          lockedChains,
          chainRoles,
        });
        const msa = await resolveMsaForCandidate({
          msaMode,
          modelKey,
          chainSeqs,
          chainIds: msaChainInfo.chainIds,
          lockedChains: msaChainInfo.ambiguous ? undefined : lockedChains,
          chainRoles: msaChainInfo.ambiguous ? undefined : chainRoles,
          msaA3mText,
          mmseqsApi,
          cache: msaCache,
          signal: ctx.signal,
          onProgress: (ev) => {
            ctx.progress('msa', 0.4 + (i / targets.length) * 0.04, `${cand.id}: ${ev.detail}`);
          },
        });
        const foldStart = performance.now();
        const holoTag = `${ligandCcdCodes.length ? ` + ${ligandCcdCodes.join(',')}` : ''}${ligandSmiles.length ? ` + ${ligandSmiles.length} SMILES` : ''}${dnaSeqs.length ? ` + ${dnaSeqs.length} DNA` : ''}${rnaSeqs.length ? ` + ${rnaSeqs.length} RNA` : ''}`;
        ctx.progress(
          'fold',
          0.44 + (i / targets.length) * 0.54,
          isBioemu2Propagation
            ? `Propagating ${numSamples} BioEmu2 MD trajector${numSamples === 1 ? 'y' : 'ies'} × ${propagationSteps} frame${propagationSteps === 1 ? '' : 's'} (lag ${formatBioemu2LagNs(propagationLagNs)}) for ${cand.id} (${parsedCand.cleanSeq.length} aa${holoTag}, ${recycles} rec, ${diffusionSteps} steps${msa.msaDepth > 1 ? `, MSA ${msa.msaDepth}` : ''})...`
            : `Sampling ${numSamples} BioEmu2 ${bioemu2Mode} conformer${numSamples === 1 ? '' : 's'} for ${cand.id} (${parsedCand.cleanSeq.length} aa${holoTag}, ${recycles} rec, ${diffusionSteps} steps${msa.msaDepth > 1 ? `, MSA ${msa.msaDepth}` : ''})...`,
        );
        const result = await loadedBioemu2.predict(
          gpuDevice,
          {
            proteinChains: chainSeqs,
            dnaSeqs,
            rnaSeqs,
            ligandCcdCodes,
            ligandSmiles,
            alignment: msa.af3Alignment,
            name: cand.id,
          },
          {
            samples: numSamples,
            steps: diffusionSteps,
            recycles,
            seed: target.seed,
            mode: bioemu2Mode,
            ...(isBioemu2Propagation && templateSource
              ? {
                  propagation: {
                    structureText: templateSource.text,
                    lagNs: propagationLagNs,
                    steps: propagationSteps,
                  },
                }
              : {}),
            signal: ctx.signal,
            maxTokens: maxFoldResidues,
            onProgress: (frac, stage) =>
              ctx.progress(
                'fold',
                0.44 + ((i + frac) / targets.length) * 0.54,
                `BioEmu2 ${cand.id}: ${stage}`,
              ),
          },
        );
        const elapsedMs = (performance.now() - foldStart) / result.conformers.length;
        const baseFoldKey = target.foldKey ?? target.sequenceKey ?? cand.key ?? cand.id;
        const x0Warnings = result.propagation
          ? [...(templateSource?.warnings ?? []), ...result.propagation.warnings]
          : [];
        for (const conformer of result.conformers) {
          folds.push({
            sequenceId: cand.id,
            key: target.sequenceKey ?? cand.key ?? cand.id,
            ...(target.designKey ? { designKey: target.designKey } : {}),
            ...(target.designIndex !== undefined ? { designIndex: target.designIndex } : {}),
            ...(target.sequenceKey ? { sequenceKey: target.sequenceKey } : {}),
            // One fold per conformer: a distinct foldKey keeps every sample addressable downstream.
            foldKey:
              conformer.trajectoryIndex !== undefined && conformer.frameIndex !== undefined
                ? `${baseFoldKey}::bioemu2-t${conformer.trajectoryIndex + 1}-f${conformer.frameIndex + 1}`
                : `${baseFoldKey}::bioemu2-s${conformer.sampleIndex + 1}`,
            seed: target.seed,
            sequence: result.sequence,
            foldModelId: `localfold-${modelKey}-int5`,
            sourceStructureId: cand.sourceStructureId ?? sourceStructureId,
            sampleIndex: conformer.sampleIndex,
            pdbText: conformer.pdbText,
            caCoords: conformer.caCoords,
            // BioEmu2 has no confidence head: no pLDDT / PAE / pTM.
            plddt: new Float32Array(result.sequence.length),
            meanPlddt: 0,
            confidence: null,
            confidenceAvailable: false,
            ptm: null,
            chainLengths: result.chainLengths,
            chainIds: conformer.chainIds,
            resNums: conformer.resNums,
            msaMode,
            msaDepth: msa.msaDepth,
            provenance: {
              quantization: 'int5',
              gpuWeightPrecision: 'fp16',
              diffusionStepsScheduled: diffusionSteps,
              diffusionStepsRun: diffusionSteps,
              recyclesRun: recycles,
              msaMode,
              msaDepth: msa.msaDepth,
              ...(x0Warnings.length > 0 ? { warnings: x0Warnings } : {}),
            },
            elapsedMs,
          });
        }
        ctx.progress(
          'fold',
          (i + 1) / targets.length,
          `BioEmu2 ${cand.id}: ${folds.length}/${totalConformers} ${isBioemu2Propagation ? 'frames' : 'conformers'}`,
        );
      }
    } else if (isEsmfold2 && useHostCuda && ctx.hostKernel) {
      for (const [i, target] of targets.entries()) {
        if (ctx.signal.aborted) {
          throw new Error('Workflow run cancelled');
        }
        const { cand } = target;
        const chains = ef2Chains[i];
        const chainLengths = chains.map((c) => c.length);
        const expectedChainIds = chainIdsFromLengths(chainLengths);
        const uniqueChainIds = [...new Set(expectedChainIds)];
        const sequence = chains.join('');
        const start = performance.now();
        ctx.progress(
          'fold',
          i / targets.length,
          `${modelKey} ${cand.id}: folding via native CUDA (${sequence.length} aa)...`,
        );
        const cudaRes = await invokeHostCudaFold(
          ctx.hostKernel,
          {
            modelKey,
            chainSeqs: chains,
            chainIds: uniqueChainIds,
            seed: target.seed,
            steps: effectiveEsmfold2Steps,
          },
          ctx.signal,
        );
        const chainScores = normalizeLocalFoldChainScores(
          toLocalFoldChainScoreInput(cudaRes),
          uniqueChainIds,
          0,
        );
        const ipsaeRes = computeCandidateIpsae(cudaRes.pae, chainLengths, cudaRes.chainIds);
        const ipsae2Res = computeCandidateIpsae2(cudaRes.pdbText, cudaRes.pae, {
          ...(cudaRes.chainIds?.length ? { tokenChainIds: cudaRes.chainIds } : {}),
        });
        folds.push({
          sequenceId: cand.id,
          key: target.sequenceKey ?? cand.key ?? cand.id,
          ...(target.designKey ? { designKey: target.designKey } : {}),
          ...(target.designIndex !== undefined ? { designIndex: target.designIndex } : {}),
          ...(target.sequenceKey ? { sequenceKey: target.sequenceKey } : {}),
          ...(target.foldKey ? { foldKey: target.foldKey } : {}),
          seed: target.seed,
          sequence,
          foldModelId: `localfold-${modelKey}-int5`,
          sourceStructureId: cand.sourceStructureId ?? sourceStructureId,
          ...(cand.sampleIndex !== undefined ? { sampleIndex: cand.sampleIndex } : {}),
          pdbText: cudaRes.pdbText,
          caCoords: cudaRes.caCoords,
          plddt: cudaRes.plddt,
          meanPlddt: cudaRes.meanPlddt,
          confidence: Number.isFinite(cudaRes.meanPlddt) ? cudaRes.meanPlddt : null,
          confidenceAvailable: Number.isFinite(cudaRes.meanPlddt),
          ptm: cudaRes.ptm,
          iptm: chains.length > 1 ? cudaRes.iptm : null,
          ...chainScores,
          chainIds: cudaRes.chainIds,
          chainLengths,
          resNums: cudaRes.resNums,
          ...(cudaRes.pae ? { pae: cudaRes.pae } : {}),
          ...(ipsaeRes ? { ipsae: ipsaeRes.ipsae, ipsaeMin: ipsaeRes.ipsaeMin } : {}),
          ...(ipsae2Res ? { ipsae2: ipsae2Res } : {}),
          provenance: {
            quantization: 'int5',
            executionTier: 'cuda',
            languageModelQuantization: 'int3',
            confidenceHead: 'Synthyra',
            diffusionStepsScheduled: effectiveEsmfold2Steps,
            ...(cudaRes.diffusionStepsRun !== undefined
              ? { diffusionStepsRun: cudaRes.diffusionStepsRun }
              : {}),
          },
          elapsedMs: performance.now() - start,
        });
        ctx.progress(
          'fold',
          (i + 1) / targets.length,
          `${modelKey} ${cand.id}: done (CUDA)`,
        );
      }
    } else if (isEsmfold2) {
      if (!gpuDevice || !predictEsmfold2) throw new Error('ESMFold2 was not initialized');
      const parsedLigands: unknown[] = [];
      if (ligandCcdCodes.length > 0) {
        const ccdMod = await importVendor('shared/af3/featurise/ccd-component.js');
        if (!ccdMod?.ccdUrl || !ccdMod?.parseCcdComponent) {
          throw new Error(
            `Cannot co-fold requested CCD ligand(s) [${ligandCcdCodes.join(', ')}]: LocalFold CCD component parser is unavailable.`,
          );
        }
        const textDec = new TextDecoder();
        for (const code of ligandCcdCodes) {
          try {
            const url = ccdMod.ccdUrl(code);
            const bytes = await fetchCachedBytes(`lf-ccd-${code}`, url);
            parsedLigands.push(ccdMod.parseCcdComponent(textDec.decode(bytes)));
          } catch (err) {
            throw new Error(
              `Failed to fetch/parse requested CCD ligand "${code}" for ESMFold2 holo co-folding (${err instanceof Error ? err.message : String(err)}). Verify the CCD code or remove it to fold apo.`,
            );
          }
        }
      }
      const controller = new AbortController();
      const onHarnessAbort = () => controller.abort();
      ctx.signal.addEventListener('abort', onHarnessAbort, { once: true });
      esmfold2Abort = controller;
      try {
        for (const [i, target] of targets.entries()) {
          if (ctx.signal.aborted) {
            throw new Error('Workflow run cancelled');
          }
          const { cand } = target;
          const start = performance.now();
          const result = await predictEsmfold2(
            gpuDevice,
            ef2Chains[i],
            effectiveEsmfold2Steps,
            target.seed,
            controller.signal,
            (progress, stage) =>
              ctx.progress('fold', (i + progress) / targets.length, `${modelKey} ${cand.id}: ${stage}`),
            { dnaSeqs, rnaSeqs, parsedLigands },
          );
          folds.push({
            ...result, sequenceId: cand.id, key: target.sequenceKey ?? cand.key ?? cand.id,
            designKey: target.designKey, designIndex: target.designIndex,
            sequenceKey: target.sequenceKey, foldKey: target.foldKey, seed: target.seed,
            sourceStructureId: cand.sourceStructureId ?? sourceStructureId,
            sampleIndex: cand.sampleIndex, foldModelId: `localfold-${modelKey}-int5`,
            elapsedMs: performance.now() - start,
          });
        }
      } finally {
        ctx.signal.removeEventListener('abort', onHarnessAbort);
        if (esmfold2Abort === controller) esmfold2Abort = null;
      }
    } else if (!isAf3) {
      const runner = useHostCuda
        ? null
        : isAf2Multi
          ? new lfCore.AlphaFoldUnifiedGpu(gpuDevice)
          : new lfCore.AlphaFoldMonomerGpu(gpuDevice);
      for (let i = 0; i < targets.length; i++) {
        if (ctx.signal.aborted) {
          throw new Error('Workflow run cancelled');
        }
        const target = targets[i];
        const cand = target.cand;
        const itemSeed = target.seed;
        const parsedCand = parsedCandsByTarget[i];
        const cleanSeq = parsedCand.cleanSeq;
        const alignment = alignmentsByTarget[i];
        const { chainLengths, chainSeqs } = parsedCand;
        const chainIds = chainIdsFromLengths(chainLengths);
        const uniqueChains = [...new Set(chainIds)];
        const msaChainInfo = resolveMsaChainIdsSafely({
          chainCount: chainSeqs.length,
          candidateChainIds: cand.chainIds,
          lockedChains,
          chainRoles,
        });

        const msa = await resolveMsaForCandidate({
          msaMode,
          modelKey,
          chainSeqs,
          chainIds: msaChainInfo.chainIds,
          lockedChains: msaChainInfo.ambiguous ? undefined : lockedChains,
          chainRoles: msaChainInfo.ambiguous ? undefined : chainRoles,
          msaA3mText,
          mmseqsApi,
          cache: msaCache,
          signal: ctx.signal,
          onProgress: (ev) => {
            ctx.progress('msa', i / targets.length, `${cand.id}: ${ev.detail}`);
          },
        });
        if (ctx.signal.aborted) {
          throw new Error('Workflow run cancelled');
        }
        const a3m = msa.a3m;
        const msaBudgets = computeAf2MsaBudgets(msa.msaDepth, chainSeqs.length, msa.distinctDepth);
        const foldStart = performance.now();

        ctx.progress(
          'fold',
          i / targets.length,
          `Folding ${cand.id} with ${isAf2Multi ? 'AF2-Multimer' : 'AF2'} ${modelKey} (${cleanSeq.length} aa${chainLengths.length > 1 ? `, ${chainLengths.length} chains` : ''}, ${recycles} rec${msa.msaDepth > 1 ? `, MSA ${msa.msaDepth}` : ''})...`,
        );

        const af2Payload = alignment
          ? buildAf2TemplatePayload(
              chainSeqs,
              alignment,
              isAf2Multi ? 'af2-multimer' : 'af2-monomer',
              { spanChains: effectiveTemplateSpanChains },
            )
          : null;

        const predictOpts = isAf2Multi
          ? {
              recycles,
              randomSeed: itemSeed,
              maxMsaSequences: msaBudgets.maxMsaSequences,
              maxExtraSequences: msaBudgets.maxExtraSequences,
              maskFraction: msaBudgets.maskFraction,
              chainLengths,
              chainSequences: chainSeqs,
              chainAware: true,
              outerProductMeanFirst: true,
              positionScale: 20,
              tolerance,
              ...(af2Payload ? { template: af2Payload.template } : {}),
            }
          : {
              recycles,
              randomSeed: itemSeed,
              maxMsaSequences: msaBudgets.maxMsaSequences,
              maxExtraSequences: msaBudgets.maxExtraSequences,
              maskFraction: msaBudgets.maskFraction,
              chainLengths,
              tolerance,
              ...(af2Payload ? { template: af2Payload.template } : {}),
            };

        const onFoldProgress = (prog: { completed: number; total: number }) => {
          const sub = prog.total > 0 ? Math.min(1, Math.max(0, prog.completed / prog.total)) : 0;
          ctx.progress(
            'fold',
            (i + sub) / targets.length,
            `Folding ${cand.id} (${i + 1}/${targets.length}): ${(sub * 100).toFixed(0)}%`,
          );
        };

        if (useHostCuda && ctx.hostKernel) {
          const cudaRes = await invokeHostCudaFold(
            ctx.hostKernel,
            {
              modelKey,
              chainSeqs,
              chainIds: uniqueChains,
              seed: itemSeed,
              recycles,
              maxMsaSequences: msaBudgets.maxMsaSequences,
              maxExtraSequences: msaBudgets.maxExtraSequences,
              maskFraction: msaBudgets.maskFraction,
              tolerance,
              a3m,
            },
            ctx.signal,
          );
          const recyclesRun = cudaRes.recyclesRun ?? recycles;
          const earlyStopped = cudaRes.earlyStopped ?? recyclesRun < recycles;
          const chainScores = normalizeLocalFoldChainScores(
            toLocalFoldChainScoreInput(cudaRes),
            uniqueChains,
            0,
          );
          const ipsaeRes = computeCandidateIpsae(cudaRes.pae, chainLengths, cudaRes.chainIds);
          const ipsae2Res = computeCandidateIpsae2(cudaRes.pdbText, cudaRes.pae, {
            ...(cudaRes.chainIds?.length ? { tokenChainIds: cudaRes.chainIds } : {}),
          });
          folds.push({
            sequenceId: cand.id,
            key: target.sequenceKey ?? cand.key ?? cand.id,
            ...(target.designKey ? { designKey: target.designKey } : {}),
            ...(target.designIndex !== undefined ? { designIndex: target.designIndex } : {}),
            ...(target.sequenceKey ? { sequenceKey: target.sequenceKey } : {}),
            ...(target.foldKey ? { foldKey: target.foldKey } : {}),
            seed: itemSeed,
            sequence: cleanSeq,
            foldModelId: `localfold-af2-${modelKey}-int5`,
            sourceStructureId: cand.sourceStructureId ?? sourceStructureId,
            ...(cand.sampleIndex !== undefined ? { sampleIndex: cand.sampleIndex } : {}),
            pdbText: cudaRes.pdbText,
            caCoords: cudaRes.caCoords,
            plddt: cudaRes.plddt,
            meanPlddt: cudaRes.meanPlddt,
            confidence: Number.isFinite(cudaRes.meanPlddt) ? cudaRes.meanPlddt : null,
            confidenceAvailable: Number.isFinite(cudaRes.meanPlddt),
            ptm: cudaRes.ptm,
            iptm: cudaRes.iptm,
            ...chainScores,
            chainLengths,
            chainIds: cudaRes.chainIds,
            resNums: cudaRes.resNums,
            ...(cudaRes.pae ? { pae: cudaRes.pae } : {}),
            ...(ipsaeRes ? { ipsae: ipsaeRes.ipsae, ipsaeMin: ipsaeRes.ipsaeMin } : {}),
            ...(ipsae2Res ? { ipsae2: ipsae2Res } : {}),
            msaMode,
            msaDepth: msa.msaDepth,
            provenance: {
              quantization: 'int5',
              executionTier: 'cuda',
              recyclesRun,
              ...(earlyStopped ? { earlyStopped: true } : {}),
              msaMode,
              msaDepth: msa.msaDepth,
            },
            elapsedMs: performance.now() - foldStart,
          });
          ctx.progress(
            'fold',
            (i + 1) / targets.length,
            `Folded ${cand.id} (${i + 1}/${targets.length}) via CUDA`,
          );
          continue;
        }

        let prediction;
        if (isAf2Multi && af2Payload) {
          const featuresByRecycle = await lfCore.makeA3mFeaturesFor(
            gpuDevice,
            a3m,
            loadedAf2.featureTables,
            {
              ...predictOpts,
              multimerClustering:
                'outerProductMeanFirst' in predictOpts &&
                predictOpts.outerProductMeanFirst === true,
            },
          );
          for (const feat of featuresByRecycle) {
            if (feat && feat.asymId === undefined) {
              feat.asymId = af2Payload.asymId;
            }
          }
          prediction = await runner.predict(
            featuresByRecycle,
            loadedAf2.weights,
            loadedAf2.paeBreaks,
            undefined,
            onFoldProgress,
            predictOpts,
          );
        } else {
          prediction = await runner.predictA3m(
            a3m,
            loadedAf2.weights,
            loadedAf2.featureTables,
            predictOpts,
            loadedAf2.paeBreaks,
            undefined,
            onFoldProgress,
          );
        }

        const fin = prediction.final;
        const passesRun =
          Array.isArray(prediction.recycles) && prediction.recycles.length > 0
            ? prediction.recycles.length
            : recycles + 1;
        const recyclesRun = Math.max(0, passesRun - 1);
        const earlyStopped = recyclesRun < recycles;
        const plddt = new Float32Array(fin.confidence.plddt as Float32Array);
        let sumPlddt = 0;
        for (let k = 0; k < plddt.length; k++) sumPlddt += plddt[k];
        const meanPlddt = plddt.length ? sumPlddt / plddt.length : 0;

        const { pdbText, caCoords } = atom37ToPdb(
          fin.structure.atom37 as Float32Array,
          fin.structure.atom37Mask as Float32Array,
          cleanSeq,
          plddt,
          chainIds,
        );

        const paeRaw = fin.confidence.predictedAlignedError as Float32Array | undefined;
        const ptmVal =
          typeof fin.confidence.ptm === 'number'
            ? fin.confidence.ptm
            : typeof fin.confidence.predictedTmScore === 'number'
              ? fin.confidence.predictedTmScore
              : null;
        const iptmVal =
          typeof fin.confidence.iptm === 'number' && Number.isFinite(fin.confidence.iptm)
            ? fin.confidence.iptm
            : null;
        const chainScores = normalizeLocalFoldChainScores(
          {
            ptm: ptmVal,
            iptm: iptmVal,
            multimerScore: fin.confidence.multimerScore,
            chainPtm: fin.confidence.chainPtm,
            chainIptm: fin.confidence.chainIptm,
            chainPairIptm: fin.confidence.chainPairIptm,
          },
          uniqueChains,
          0,
        );
        const iptmIsMonomerApprox = isAf2Mono && chainLengths.length > 1 && iptmVal !== null;
        const ipsaeRes = computeCandidateIpsae(paeRaw, chainLengths, chainIds);
        const ipsae2Res = computeCandidateIpsae2(pdbText, paeRaw, {
          ...(chainIds.length ? { tokenChainIds: chainIds } : {}),
        });

        folds.push({
          sequenceId: cand.id,
          key: target.sequenceKey ?? cand.key ?? cand.id,
          ...(target.designKey ? { designKey: target.designKey } : {}),
          ...(target.designIndex !== undefined ? { designIndex: target.designIndex } : {}),
          ...(target.sequenceKey ? { sequenceKey: target.sequenceKey } : {}),
          ...(target.foldKey ? { foldKey: target.foldKey } : {}),
          seed: itemSeed,
          sequence: cleanSeq,
          foldModelId: `localfold-af2-${modelKey}-int5`,
          sourceStructureId: cand.sourceStructureId ?? sourceStructureId,
          ...(cand.sampleIndex !== undefined ? { sampleIndex: cand.sampleIndex } : {}),
          pdbText,
          caCoords,
          plddt,
          meanPlddt,
          confidence: Number.isFinite(meanPlddt) ? meanPlddt : null,
          confidenceAvailable: Number.isFinite(meanPlddt),
          ptm: ptmVal,
          iptm: iptmVal,
          ...chainScores,
          ...(iptmIsMonomerApprox ? { iptmIsMonomerApprox: true } : {}),
          chainLengths,
          chainIds,
          resNums: sequentialResNumsFromChainLengths(chainLengths),
          pae: paeRaw ? new Float32Array(paeRaw) : undefined,
          ...(ipsaeRes ? { ipsae: ipsaeRes.ipsae, ipsaeMin: ipsaeRes.ipsaeMin } : {}),
          ...(ipsae2Res ? { ipsae2: ipsae2Res } : {}),
          msaMode,
          msaDepth: msa.msaDepth,
          provenance: {
            quantization: 'int5',
            recyclesRun,
            ...(earlyStopped ? { earlyStopped: true } : {}),
            msaMode,
            msaDepth: msa.msaDepth,
            ...(templateSource && alignment
              ? buildTemplateProvenance(templateSource, alignment, effectiveTemplateSpanChains)
              : {}),
          },
          elapsedMs: performance.now() - foldStart,
        });
      }
    } else {
      // AF3-lineage unified driver (RF3, Boltz-2, OpenBind-0, Protenix-v2, OpenDDE, Mol-1, IntelliFold-2, AF3)
      const dialect = loadedAf3.weights.trunk.dialect;
      const featOpts = lfAf3.featuriserDialect(dialect);

      // Optional ligand CCD passthrough for AF3-lineage holo refolding (fail loud — never silently fold apo!)
      const parsedLigands: unknown[] = [];
      if (ligandCcdCodes.length > 0) {
        if (!lfAf3.ccdUrl || !lfAf3.parseCcdComponent) {
          throw new Error(
            `Cannot co-fold requested CCD ligand(s) [${ligandCcdCodes.join(', ')}]: LocalFold CCD component parser is unavailable.`,
          );
        }
        const textDec = new TextDecoder();
        for (const code of ligandCcdCodes) {
          try {
            const url = lfAf3.ccdUrl(code);
            const bytes = await fetchCachedBytes(`lf-ccd-${code}`, url);
            parsedLigands.push(lfAf3.parseCcdComponent(textDec.decode(bytes)));
          } catch (err) {
            throw new Error(
              `Failed to fetch/parse requested CCD ligand "${code}" for holo co-folding (${err instanceof Error ? err.message : String(err)}). Verify the CCD code or remove it to fold apo.`,
            );
          }
        }
      }

      for (let i = 0; i < targets.length; i++) {
        if (ctx.signal.aborted) {
          throw new Error('Workflow run cancelled');
        }
        const target = targets[i];
        const cand = target.cand;
        const itemSeed = target.seed;
        const parsedCand = parsedCandsByTarget[i];
        const candCleanSeq = parsedCand.cleanSeq;
        const alignment = alignmentsByTarget[i];
        const { chainLengths: candChainLengths, chainSeqs: candChainSeqs, chainKinds: candChainKinds } = parsedCand;
        const msaChainInfo = resolveMsaChainIdsSafely({
          chainCount: candChainSeqs.length,
          candidateChainIds: cand.chainIds,
          lockedChains,
          chainRoles,
        });

        const msa = await resolveMsaForCandidate({
          msaMode,
          modelKey,
          chainSeqs: candChainSeqs,
          chainIds: msaChainInfo.chainIds,
          chainKinds: candChainKinds,
          extraDnaSeqs: dnaSeqs,
          extraRnaSeqs: rnaSeqs,
          lockedChains: msaChainInfo.ambiguous ? undefined : lockedChains,
          chainRoles: msaChainInfo.ambiguous ? undefined : chainRoles,
          msaA3mText,
          mmseqsApi,
          cache: msaCache,
          signal: ctx.signal,
          onProgress: (ev) => {
            ctx.progress('msa', i / targets.length, `${cand.id}: ${ev.detail}`);
          },
        });
        if (ctx.signal.aborted) {
          throw new Error('Workflow run cancelled');
        }

        const allPolymerSeqs = [...candChainSeqs, ...dnaSeqs, ...rnaSeqs];
        const chainKinds: Array<'protein' | 'dna' | 'rna'> = [
          ...candChainKinds,
          ...dnaSeqs.map(() => 'dna' as const),
          ...rnaSeqs.map(() => 'rna' as const),
        ];
        const hasNucleicChains = chainKinds.some((k) => k !== 'protein');
        const colonSeq = allPolymerSeqs.join(':');
        const hasExtraContext = hasNucleicChains || parsedLigands.length > 0;
        const foldStart = performance.now();
        const primaryAllNucleic =
          candChainKinds.length > 0 && candChainKinds.every((k) => k === 'rna' || k === 'dna');
        const primaryUnit = primaryAllNucleic
          ? 'nt'
          : parsedCand.polymerType === 'mixed'
            ? 'res'
            : 'aa';

        ctx.progress(
          'fold',
          i / targets.length,
          `Folding ${cand.id} with ${modelKey} (${candCleanSeq.length} ${primaryUnit}${parsedLigands.length ? ` + ${ligandCcdCodes.join(',')}` : ''}${dnaSeqs.length ? ` + ${dnaSeqs.length} DNA` : ''}${rnaSeqs.length ? ` + ${rnaSeqs.length} RNA` : ''}, ${recycles} rec, ${diffusionSteps} steps${msa.msaDepth > 1 ? `, MSA ${msa.msaDepth}` : ''})...`,
        );

        // Use upstream af3BatchFromA3m for BOTH single-sequence (alignment = null) and MSA paths:
        // it enforces dialect boundary inversions (`dedupeSelfMsa === false` -> `duplicateQueryRow: true`
        // for AF3/OpenBind-0 depth-2 parity, `dropTerminalAtoms` -> `terminalAtoms`, `seed` -> `conformerSeed`).
        const normalizedSs =
          modelKey === 'nucleo1' && lfAf3.normalizeSecondaryStructure
            ? lfAf3.normalizeSecondaryStructure(secondaryStructure)
            : undefined;
        const preparedMsa = prepareAf3AlignmentForBatch({
          msaMode,
          af3Alignment: msa.af3Alignment,
          candChainSeqs,
          candChainKinds,
          extraDnaSeqs: dnaSeqs,
          extraRnaSeqs: rnaSeqs,
          includesExtraChains: msa.includesExtraChains,
        });
        const af3ChainIds = resolveAf3PolymerChainIds(
          cand.chainIds,
          candChainSeqs.length,
          dnaSeqs.length + rnaSeqs.length,
        );
        const { batch } = lfAf3.af3BatchFromA3m(colonSeq, preparedMsa.alignment, {
          ...featOpts,
          seed: itemSeed,
          conformerSeed: itemSeed,
          ...(af3ChainIds ? { chainIds: af3ChainIds } : {}),
          ...(hasExtraContext
            ? {
                chainKinds,
                ...(parsedLigands.length > 0 ? { ligands: parsedLigands } : {}),
              }
            : {}),
          ...(preparedMsa.msaColumnKinds !== undefined
            ? { msaColumnKinds: preparedMsa.msaColumnKinds }
            : {}),
          ...(normalizedSs !== undefined
            ? {
                secondaryStructure: normalizedSs,
                modelName: dialect?.name ?? modelKey,
              }
            : {}),
        });
        const usedContactMap = Boolean(lfAf3.hasContactMap?.(batch));
        if (usedContactMap && !loadedAf3.weights?.trunk?.contactMap) {
          throw new Error(
            'This Nucleo weight bundle has no ContactMapModule weights and cannot accept secondaryStructure conditioning.',
          );
        }
        let templateSlots: unknown;
        let rnaTemplateProvenance: Partial<ArtifactProvenance> | null = null;
        if (dialect?.rnaTemplateEmbedder === true && templateSource) {
          if (!loadedAf3.weights?.trunk?.template) {
            throw new Error(
              'This Nucleo weight bundle has no RnaTemplateEmbedder weights and cannot accept RNA templates.',
            );
          }
          const rnaSlot = lfAf3.rnaTemplateSlotFromStructure(
            templateSource.text,
            batch,
            af3ChainIds ? { chainIds: af3ChainIds } : undefined,
          );
          templateSlots = lfAf3.normalizeRnaTemplateSlots([rnaSlot], batch.tokens);
          const totalRnaResidues = allPolymerSeqs.reduce(
            (sum, s, idx) => sum + (chainKinds[idx] === 'rna' ? s.length : 0),
            0,
          );
          rnaTemplateProvenance = {
            templateUsed: true,
            templateFormat: templateSource.format,
            templateDigest: templateSource.digest,
            templateMatchedResidues: Number(rnaSlot.covered ?? 0),
            templateTotalResidues:
              totalRnaResidues > 0
                ? totalRnaResidues
                : Number(batch.tokens ?? allPolymerSeqs.reduce((sum, s) => sum + s.length, 0)),
            ...(templateSource.warnings.length > 0 ? { warnings: templateSource.warnings } : {}),
          };
        } else if (alignment) {
          templateSlots = buildAf3TemplateSlots(
            { tokens: batch.tokens, residueOfToken: batch.residueOfToken },
            alignment,
            modelKey,
            { spanChains: templateSpanChains },
          );
        }
        await awaitDeviceOccupancyIfNeeded(gpuDevice, lfCore);
        const result = await lfAf3.foldBatch(gpuDevice, batch, loadedAf3.weights, {
          mode: 'diffusion',
          steps: diffusionSteps,
          recycles,
          seed: itemSeed,
          ...(templateSlots ? { templateSlots } : {}),
          onStage: (name: string, detail: Record<string, unknown> = {}) => {
            let sub = 0.1;
            let label = name;
            if (name === 'pairformer-block') {
              const idx = Number(detail.index ?? 0);
              const tot = Math.max(1, Number(detail.total ?? 48));
              const pass = Number(detail.pass ?? 0);
              const passes = Math.max(1, Number(detail.passes ?? 1));
              sub = 0.05 + 0.55 * ((pass + idx / tot) / passes);
              label = `trunk ${pass + 1}/${passes} (${idx + 1}/${tot})`;
            } else if (name === 'trunk-done') {
              sub = 0.62;
              label = 'trunk done';
            } else if (name === 'confidence') {
              sub = 0.94;
              label = 'confidence head';
            }
            ctx.progress('fold', (i + sub) / targets.length, `${modelKey} ${cand.id}: ${label}`);
          },
          onStep: (stepInfo: { step?: number; total?: number }) => {
            const s = Number(stepInfo.step ?? 0) + 1;
            const tot = Math.max(1, Number(stepInfo.total ?? diffusionSteps));
            const sub = 0.62 + 0.3 * Math.min(1, s / tot);
            ctx.progress(
              'fold',
              (i + sub) / targets.length,
              `${modelKey} ${cand.id}: diffusion ${s}/${tot}`,
            );
          },
        });

        const recyclesRun =
          typeof result.reusable?.recycles === 'number' && Number.isFinite(result.reusable.recycles)
            ? result.reusable.recycles
            : recycles;
        const earlyStopped = recyclesRun < recycles;
        const pdbText = String(result.pdb ?? '');
        const includeNucleicInFold = hasNucleicChains || modelKey === 'nucleo1';
        const parsed = parsePdbBackbone(pdbText, { includeNucleic: includeNucleicInFold });
        const allPolymerLengths = allPolymerSeqs.map((s) => s.length);
        const cleanSeq = includeNucleicInFold ? allPolymerSeqs.join('') : candCleanSeq;
        const foldChainLengths = includeNucleicInFold ? allPolymerLengths : candChainLengths;
        const L = cleanSeq.length;
        const plddt = new Float32Array(L);
        if (Array.isArray(result.perResiduePlddt)) {
          for (let k = 0; k < L; k++) {
            const v = result.perResiduePlddt[k];
            plddt[k] = typeof v === 'number' && Number.isFinite(v) ? v : 0;
          }
        }
        let sumPlddt = 0;
        for (let k = 0; k < plddt.length; k++) sumPlddt += plddt[k];
        // Keep meanPlddt mathematically consistent with the per-residue polymer plddt array
        // (upstream AF3/RF3 result.meanPlddt averages over ligand atoms too, which caused mean < min(range)).
        const meanPlddt =
          plddt.length > 0 && sumPlddt > 0
            ? sumPlddt / plddt.length
            : typeof result.meanPlddt === 'number' && Number.isFinite(result.meanPlddt)
              ? result.meanPlddt
              : 0;

        const paeRaw = result.scores?.pae as Float32Array | undefined;
        const ptmVal =
          typeof result.ptm === 'number' && Number.isFinite(result.ptm) ? result.ptm : null;
        const rawPtmRna = result.ptmRna ?? result.scores?.ptmRna;
        const ptmRnaVal =
          typeof rawPtmRna === 'number' && Number.isFinite(rawPtmRna) ? rawPtmRna : null;
        const rawIptm = result.iptm ?? result.scores?.iptm;
        const iptmVal = typeof rawIptm === 'number' && Number.isFinite(rawIptm) ? rawIptm : null;
        const chainIds =
          parsed.chainIds.length === L
            ? parsed.chainIds
            : chainIdsFromLengths(foldChainLengths);
        const uniqueChains = [...new Set(chainIds)];
        // Build distinct labels for EVERY polymer & ligand entity (1-based asymId order: polymer chains, ligands)
        const entityLabels: string[] = [...uniqueChains];
        if (!includeNucleicInFold) {
          for (let d = 0; d < dnaSeqs.length; d++) entityLabels.push(`DNA${d + 1}`);
          for (let r = 0; r < rnaSeqs.length; r++) entityLabels.push(`RNA${r + 1}`);
        }
        const ligLabelCounts = new Map<string, number>();
        for (let lIdx = 0; lIdx < parsedLigands.length; lIdx++) {
          const base = (ligandCcdCodes[lIdx] || `LIG${lIdx + 1}`).trim();
          const seen = (ligLabelCounts.get(base) ?? 0) + 1;
          ligLabelCounts.set(base, seen);
          entityLabels.push(seen > 1 ? `${base}#${seen}` : base);
        }
        const chainScores = normalizeLocalFoldChainScores(
          {
            ptm: ptmVal,
            iptm: iptmVal,
            chainPtm: result.chainPtm,
            chainIptm: result.chainIptm,
            chainPairIptm: result.chainPairIptm,
          },
          entityLabels,
          1,
        );

        // For AF3/RF3/Nucleo protein+DNA/RNA/ligand complexes, preserve per-entity chain IDs from batch.asymId
        // so distinct non-protein entities are NEVER pooled into one synthetic 'LIG' chain for ipSAE!
        let ipsaeChainLengths = foldChainLengths;
        let ipsaeChainIds = chainIds;
        if (paeRaw && paeRaw.length > cleanSeq.length * cleanSeq.length) {
          const paeDim = Math.round(Math.sqrt(paeRaw.length));
          if (paeDim * paeDim === paeRaw.length && paeDim > cleanSeq.length) {
            const asymArr = batch?.asymId as ArrayLike<number> | undefined;
            if (asymArr && asymArr.length === paeDim) {
              const tokenLabels: string[] = new Array(paeDim);
              const entityLens: number[] = [];
              let prevLabel = '';
              for (let t = 0; t < paeDim; t++) {
                const asymIdx = Number(asymArr[t]) - 1;
                const lbl =
                  t < chainIds.length
                    ? chainIds[t]
                    : entityLabels[asymIdx] ?? `ENT${asymIdx + 1}`;
                tokenLabels[t] = lbl;
                if (lbl !== prevLabel) {
                  entityLens.push(1);
                  prevLabel = lbl;
                } else {
                  entityLens[entityLens.length - 1] += 1;
                }
              }
              ipsaeChainIds = tokenLabels;
              ipsaeChainLengths = entityLens;
            } else {
              const extraTokens = paeDim - cleanSeq.length;
              ipsaeChainLengths = [...foldChainLengths, extraTokens];
              ipsaeChainIds = [...chainIds, ...Array<string>(extraTokens).fill('LIG')];
            }
          }
        }
        const ipsaeRes = computeCandidateIpsae(paeRaw, ipsaeChainLengths, ipsaeChainIds);
        const af3PaeDim = paeRaw ? Math.round(Math.sqrt(paeRaw.length)) : 0;
        const af3TokenChains =
          af3PaeDim > 0 && af3PaeDim * af3PaeDim === (paeRaw?.length ?? 0)
            ? tokenChainIdsFromBatchAsymId(
                (batch?.outputAsymId ?? batch?.asymId) as ArrayLike<number> | undefined,
                af3PaeDim,
              )
            : undefined;
        const ipsae2Res = computeCandidateIpsae2(pdbText, paeRaw, {
          ...(af3TokenChains ? { tokenChainIds: af3TokenChains } : {}),
        });

        folds.push({
          sequenceId: cand.id,
          key: target.sequenceKey ?? cand.key ?? cand.id,
          ...(target.designKey ? { designKey: target.designKey } : {}),
          ...(target.designIndex !== undefined ? { designIndex: target.designIndex } : {}),
          ...(target.sequenceKey ? { sequenceKey: target.sequenceKey } : {}),
          ...(target.foldKey ? { foldKey: target.foldKey } : {}),
          seed: itemSeed,
          sequence: cleanSeq,
          foldModelId: `localfold-${modelKey}-int5`,
          sourceStructureId: cand.sourceStructureId ?? sourceStructureId,
          ...(cand.sampleIndex !== undefined ? { sampleIndex: cand.sampleIndex } : {}),
          pdbText,
          caCoords: parsed.caCoords,
          plddt,
          meanPlddt,
          confidence: Number.isFinite(meanPlddt) ? meanPlddt : null,
          confidenceAvailable: Number.isFinite(meanPlddt),
          ptm: ptmVal,
          ...(ptmRnaVal !== null ? { ptmRna: ptmRnaVal } : {}),
          iptm: iptmVal,
          ...(parsed.polymerType ? { polymerType: parsed.polymerType } : {}),
          ...(includeNucleicInFold ? { chainKinds } : {}),
          ...chainScores,
          chainLengths: foldChainLengths,
          chainIds,
          resNums:
            parsed.resNums.length === L
              ? parsed.resNums
              : sequentialResNumsFromChainLengths(foldChainLengths),
          pae: paeRaw ? new Float32Array(paeRaw) : undefined,
          ...(ipsaeRes ? { ipsae: ipsaeRes.ipsae, ipsaeMin: ipsaeRes.ipsaeMin } : {}),
          ...(ipsae2Res ? { ipsae2: ipsae2Res } : {}),
          msaMode,
          msaDepth: msa.msaDepth,
          provenance: {
            quantization: 'int5',
            recyclesRun,
            ...(earlyStopped ? { earlyStopped: true } : {}),
            msaMode,
            msaDepth: msa.msaDepth,
            ...(usedContactMap ? { secondaryStructureUsed: true } : {}),
            ...(rnaTemplateProvenance
              ? rnaTemplateProvenance
              : templateSource && alignment
                ? buildTemplateProvenance(templateSource, alignment, effectiveTemplateSpanChains)
                : {}),
          },
          elapsedMs: performance.now() - foldStart,
        });
      }
    }

    const runHash = fnv1a(
      JSON.stringify({
        seqSetId: seqSet.id,
        modelKey,
        recycles: isEsmfold2 ? null : recycles,
        ...(isEsmfold2 ? { esmfold2Steps: effectiveEsmfold2Steps } : {}),
        tolerance: isAf3 || isEsmfold2 || isBioemu2 ? null : tolerance,
        diffusionSteps: isAf3 || isBioemu2 ? diffusionSteps : null,
        ...(isBioemu2 ? { bioemu2Mode, numSamples, ligandSmiles } : {}),
        ...(isBioemu2Propagation ? { propagationSteps, propagationLagNs } : {}),
        maxSequences: maxSeqs,
        ...(isMultiBackbone ? { maxTotalFolds } : {}),
        seed,
        msaMode,
        msaA3mHash: msaMode === 'a3m' ? fnv1a(msaA3mText) : null,
        ligandCcdCodes: isAf3 || isEsmfold2 || isBioemu2 ? ligandCcdCodes : [],
        dnaSeqs: isAf3 || isEsmfold2 || isBioemu2 ? dnaSeqs : [],
        rnaSeqs: isAf3 || isEsmfold2 || isBioemu2 ? rnaSeqs : [],
        ...(modelKey === 'nucleo1' && secondaryStructure ? { secondaryStructure } : {}),
        ...(templateSource
          ? {
              templateDigest: templateSource.digest,
              templateFormat: templateSource.format,
              ...(isAf2Multi || isAf3
                ? { templateSpanChains: effectiveTemplateSpanChains }
                : {}),
            }
          : {}),
      }),
    );

    const collectionKind = seqSet.collectionKind ?? 'independent-candidates';
    const rep = selectLocalFoldRepresentative(folds, { collectionKind });
    const itemOutcomes: CollectionItemOutcome[] = [
      ...folds.map((f): CollectionItemOutcome => ({
        key: f.foldKey ?? f.key ?? f.sequenceId,
        status: 'completed',
      })),
      ...excludedCandidates.map((ex): CollectionItemOutcome => ({
        key: ex.key,
        status: 'excluded',
        reason: ex.reason,
      })),
    ];

    const out: FoldedStructure = {
      kind: 'FoldedStructure',
      id: `folds-${modelKey}-${seqSet.id}-${isEsmfold2 ? `d${effectiveEsmfold2Steps}` : isBioemu2 ? `n${numSamples}${isBioemu2Propagation ? `x${propagationSteps}` : ''}-d${diffusionSteps}-r${recycles}` : `r${recycles}`}-${runHash}`,
      parentStructureId: seqSet.parentStructureId,
      sourceStructureId,
      collectionKind,
      ...(excludedCandidates.length > 0 ? { excludedCandidates } : {}),
      itemOutcomes,
      ...(rep ? { representativeSelection: rep.selection } : {}),
      folds,
    };

    // Also export every folded candidate as a StructureArtifact (with the selected
    // representative at the top level and all N folds in `collection.items` when N > 1)
    // so downstream GNINA / ProteinMPNN / LigandMPNN / Dyna-1 / ESM-C / Compare blocks
    // can operate across all folds rather than collapsing to #1.
    const buildFoldStructure = (
      fold: FoldedCandidate,
      idx: number,
      selection?: NonNullable<typeof rep>['selection'],
    ): StructureArtifact => {
      const foldHasNucleic =
        fold.polymerType === 'rna' ||
        fold.polymerType === 'dna' ||
        fold.polymerType === 'mixed' ||
        Boolean(fold.chainKinds?.some((k) => k !== 'protein')) ||
        modelKey === 'nucleo1';
      const parsedFold = parsePdbBackbone(fold.pdbText, { includeNucleic: foldHasNucleic });
      const foldChainIds =
        fold.chainIds && fold.chainIds.length === parsedFold.nResidues
          ? fold.chainIds
          : parsedFold.chainIds;
      const scoreVal =
        selection?.scoreValue !== undefined
          ? selection.scoreValue
          : Number.isFinite(fold.meanPlddt)
            ? fold.meanPlddt
            : null;
      const confTag =
        scoreVal !== null
          ? selection?.criterion === 'highest-multimer-score'
            ? `score ${scoreVal.toFixed(2)}`
            : `pLDDT ${scoreVal.toFixed(1)}`
          : 'no confidence';
      // BioEmu2 emits one conformer per sample: keep ids unique and label each "Sample k/N".
      // MD propagation frames are laid out trajectory by trajectory and labelled by simulated time.
      const sampleNo = (fold.sampleIndex ?? 0) + 1;
      const bioemu2Label = isBioemu2Propagation
        ? bioemu2PropagationFrameLabel(
            fold.sequenceId,
            {
              trajectoryIndex: Math.floor((fold.sampleIndex ?? 0) / propagationSteps),
              frameIndex: (fold.sampleIndex ?? 0) % propagationSteps,
            },
            { trajectories: numSamples, steps: propagationSteps, lagNs: propagationLagNs },
          )
        : `${fold.sequenceId} · BioEmu2 · Sample ${sampleNo}/${numSamples}`;
      return {
        kind: 'StructureArtifact',
        id: isBioemu2
          ? `foldstruct-${modelKey}-${fold.sequenceId}-s${sampleNo}-${runHash}`
          : `foldstruct-${modelKey}-${fold.sequenceId}-${runHash}`,
        label: isBioemu2
          ? bioemu2Label
          : `${fold.sequenceId} (${modelKey}, ${confTag})`,
        sourceModelId: 'localfold-af2',
        parentStructureId: fold.sourceStructureId ?? sourceStructureId,
        designKey: fold.foldKey ?? fold.designKey ?? fold.key ?? fold.sequenceId,
        designIndex: fold.designIndex ?? idx,
        ...(selection ? { representativeSelection: selection } : {}),
        // BioEmu2 has no confidence head, so its B-factor column carries nothing.
        ...(isBioemu2
          ? { bfactorSemantics: 'none' as const }
          : { bfactorSemantics: 'plddt-0-100' as const }),
        atomGranularity: 'all-atom',
        ...(fold.provenance ? { provenance: fold.provenance } : {}),
        length: parsedFold.nResidues,
        sequence: fold.sequence,
        caCoords: parsedFold.caCoords,
        backbone4Coords: parsedFold.backbone4Coords,
        pdbText: fold.pdbText,
        chainIds: foldChainIds,
        chainLengths: fold.chainLengths ?? parsedFold.diagnostics.chainLengths,
        insCodes: parsedFold.insCodes,
        sourceResidues: parsedFold.sourceResidues,
        chainIdMap: parsedFold.chainIdMap,
        atomPresence: parsedFold.atomPresence,
        observedBackboneMask: parsedFold.observedBackboneMask,
        ...(parsedFold.polymerType ? { polymerType: parsedFold.polymerType } : {}),
        ...(parsedFold.chainKinds ? { chainKinds: parsedFold.chainKinds } : {}),
        ...(parsedFold.residueKinds ? { residueKinds: parsedFold.residueKinds } : {}),
        diagnostics: parsedFold.diagnostics,
        geometry: computeGeometryStats(
          parsedFold.caCoords,
          foldChainIds,
          parsedFold.resNums,
          parsedFold.insCodes,
          {
            polymerType: parsedFold.polymerType,
            residueKinds: parsedFold.residueKinds,
          },
        ),
      };
    };

    let bestStructure: StructureArtifact | undefined;
    const foldStructures: StructureArtifact[] = [];
    if (rep) {
      const bestIdx = Math.max(0, folds.indexOf(rep.fold));
      for (let i = 0; i < folds.length; i++) {
        foldStructures.push(
          buildFoldStructure(folds[i], i, i === bestIdx ? rep.selection : undefined),
        );
      }
      const primaryStruct = foldStructures[bestIdx] ?? buildFoldStructure(rep.fold, 0, rep.selection);
      if (foldStructures.length > 1) {
        bestStructure = {
          ...primaryStruct,
          representativeSelection: rep.selection,
          collection: {
            kind: 'Collection',
            schema: 'denovo.collection/v1',
            id: `foldstruct-col-${modelKey}-${runHash}`,
            familyKey: `localfold-${modelKey}-${runHash}`,
            collectionKind,
            requestedCount: foldStructures.length + excludedCandidates.length,
            complete: excludedCandidates.length === 0,
            items: foldStructures,
            keys: foldStructures.map((s) => s.designKey ?? s.id),
            representativeSelection: rep.selection,
          },
        };
      } else {
        bestStructure = primaryStruct;
      }
    }

    const transferViews: Array<ArrayBufferView | undefined> = [];
    for (const f of folds) {
      transferViews.push(f.caCoords, f.plddt, f.pae);
    }
    for (const s of foldStructures) {
      transferViews.push(s.caCoords, s.backbone4Coords, s.observedBackboneMask);
    }
    if (bestStructure) {
      transferViews.push(
        bestStructure.caCoords,
        bestStructure.backbone4Coords,
        bestStructure.observedBackboneMask,
      );
    }
    const transferables = collectOwnedTransferables(transferViews);
    return {
      outputs: bestStructure ? { folds: out, structure: bestStructure } : { folds: out },
      transferables,
    };
  },

  async dispose() {
    releaseCurrentModel();
    deviceLostGuard.destroy(gpuDevice);
    gpuDevice = null;
  },
});

export {};
