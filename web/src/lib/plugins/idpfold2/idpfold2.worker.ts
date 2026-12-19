/// <reference lib="webworker" />
// Layer 3 Plugin Worker — idpfold2 (IDPFold2 Nature 2026: ESM-2 650M + 10-layer MoE flow matching)
// Runs monomer and multimer Cα conformational ensemble generation natively on WebGPU.
// Uses shared `ramithuh/esm2-650m-webgpu` + `ramithuh/idpfold2-webgpu` INT8 shards with OPFS caching.
// Wrapped in Layer 1 `createWorkerHarness()`.

import { createWorkerHarness, fnv1a, type WorkerRunContext } from '$lib/kernel';
import { computeGeometryStats } from '$lib/protein-ops/kabsch';
import { parseStructureText } from '$lib/protein-ops/pdb';
import type {
  PropertyTableArtifact,
  PropertyTableColumn,
  PropertyTableRow,
  SequenceSet,
  StructureArtifact,
} from '$lib/engine/types';
import {
  computeConformerMetrics,
  normalizeIdpFold2Sequence,
} from './helpers';
import {
  IDPFOLD2_ESM2_WEIGHTS_BASE_URL,
  IDPFOLD2_TRUNK_WEIGHTS_BASE_URL,
} from './manifest';

declare const self: DedicatedWorkerGlobalScope;

const RETRYABLE_HTTP_STATUSES = new Set([408, 425, 429, 500, 502, 503, 504]);
const MAX_FETCH_ATTEMPTS = 6;
const MAX_EMBEDDING_CACHE_ENTRIES = 8;

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let idpMod: any = null;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let pipeline: any = null;
let loadedEsm2Url: string | null = null;
let loadedTrunkUrl: string | null = null;

// Cache computed ESM-2 650M embeddings per normalized sequence so repeated runs / re-seeding
// skip ESM-2 completely without holding ESM-2 weights in VRAM.
const embeddingCache = new Map<string, Float32Array>();

function rememberEmbedding(key: string, emb: Float32Array): void {
  embeddingCache.delete(key);
  embeddingCache.set(key, emb);
  while (embeddingCache.size > MAX_EMBEDDING_CACHE_ENTRIES) {
    const oldest = embeddingCache.keys().next().value;
    if (oldest !== undefined) embeddingCache.delete(oldest);
  }
}

function disposePipeline(): void {
  try {
    pipeline?.dispose?.();
  } catch {
    /* ignore */
  }
  pipeline = null;
  loadedEsm2Url = null;
  loadedTrunkUrl = null;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

const SHARED_WEIGHT_CACHE_NAME = 'denovo-run-weights-v1';

function makeRetryFetch(): (input: RequestInfo | URL, init?: RequestInit) => Promise<Response> {
  return async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    let lastError: unknown = null;
    for (let attempt = 0; attempt < MAX_FETCH_ATTEMPTS; attempt++) {
      try {
        const fetchInit: RequestInit =
          attempt > 0 ? { ...init, cache: 'reload' } : { ...init };
        const resp = await fetch(input, fetchInit);
        if (!resp.ok) {
          if (!RETRYABLE_HTTP_STATUSES.has(resp.status) || attempt === MAX_FETCH_ATTEMPTS - 1) {
            return resp;
          }
          lastError = new Error(`HTTP ${resp.status}`);
        } else {
          // Materialize the body inside the retry loop so truncated HTTP/2 / proxy streams
          // (where received bytes < Content-Length) retry this single shard automatically.
          const buf = await resp.arrayBuffer();
          const expectedLen = Number(resp.headers.get('content-length') ?? 0);
          if (
            Number.isFinite(expectedLen) &&
            expectedLen > 0 &&
            buf.byteLength !== expectedLen &&
            !resp.headers.get('content-encoding')
          ) {
            lastError = new Error(
              `Truncated shard response (${buf.byteLength} of ${expectedLen} bytes)`,
            );
            if (attempt === MAX_FETCH_ATTEMPTS - 1) {
              throw lastError;
            }
          } else {
            return new Response(buf, {
              status: resp.status,
              statusText: resp.statusText,
              headers: resp.headers,
            });
          }
        }
      } catch (err) {
        if (init?.signal?.aborted) throw err;
        lastError = err;
        if (attempt === MAX_FETCH_ATTEMPTS - 1) throw err;
      }
      await sleep(300 * 2 ** attempt);
    }
    throw lastError instanceof Error ? lastError : new Error(String(lastError));
  };
}

async function openSharedWeightCache(): Promise<Cache | null> {
  if (typeof caches === 'undefined') return null;
  try {
    return await caches.open(SHARED_WEIGHT_CACHE_NAME);
  } catch {
    return null;
  }
}

interface SequenceTarget {
  id: string;
  label: string;
  normalized: string;
  chains: string[];
  totalLength: number;
}

function collectInputTargets(
  inputs: Record<string, unknown>,
  params: Record<string, unknown>,
): SequenceTarget[] {
  const seqSet = inputs.sequences as SequenceSet | undefined;
  const targets: SequenceTarget[] = [];

  if (seqSet && seqSet.kind === 'SequenceSet' && Array.isArray(seqSet.candidates) && seqSet.candidates.length > 0) {
    for (let i = 0; i < seqSet.candidates.length; i++) {
      const item = seqSet.candidates[i];
      const raw = String(item.sequence ?? '').trim();
      if (!raw) continue;
      const parsed = normalizeIdpFold2Sequence(raw);
      if (parsed.totalLength === 0) continue;
      if (parsed.invalidChars.length > 0) {
        throw new Error(
          `IDPFold2 supports canonical 20 amino acids only; sequence "${item.id || `#${i + 1}`}" contains unsupported letters: ${parsed.invalidChars.join(', ')}.`,
        );
      }
      if (parsed.totalLength < 4 || parsed.totalLength > 1024) {
        throw new Error(
          `IDPFold2 sequence "${item.id || `#${i + 1}`}" length ${parsed.totalLength} aa is outside supported range [4, 1024].`,
        );
      }
      targets.push({
        id: item.id || `seq_${i + 1}`,
        label: item.id || `Sequence ${i + 1}`,
        normalized: parsed.normalized,
        chains: parsed.chains,
        totalLength: parsed.totalLength,
      });
    }
    if (targets.length === 0) {
      throw new Error('Upstream SequenceSet contains no valid amino-acid sequences.');
    }
    return targets;
  }

  const inlineRaw = String(params.sequence ?? '').trim();
  if (!inlineRaw) {
    throw new Error(
      'No sequence supplied. Connect an upstream SequenceSet into `sequences`, or paste a sequence in IDPFold2 Params.',
    );
  }
  const parsed = normalizeIdpFold2Sequence(inlineRaw);
  if (parsed.totalLength === 0) {
    throw new Error('Inline sequence contains no amino-acid residues.');
  }
  if (parsed.invalidChars.length > 0) {
    throw new Error(
      `IDPFold2 supports canonical 20 amino acids only (unsupported letters: ${parsed.invalidChars.join(', ')}).`,
    );
  }
  if (parsed.totalLength < 4 || parsed.totalLength > 1024) {
    throw new Error(
      `IDPFold2 sequence length ${parsed.totalLength} aa is outside supported range [4, 1024].`,
    );
  }
  targets.push({
    id: 'query',
    label: parsed.isMultimer
      ? `Complex (${parsed.chains.length}ch · ${parsed.totalLength} aa)`
      : `Query (${parsed.totalLength} aa)`,
    normalized: parsed.normalized,
    chains: parsed.chains,
    totalLength: parsed.totalLength,
  });
  return targets;
}

createWorkerHarness({
  async run(ctx: WorkerRunContext) {
    const inputs = (ctx.inputs ?? {}) as Record<string, unknown>;
    const params = (ctx.params ?? {}) as Record<string, unknown>;
    const targets = collectInputTargets(inputs, params);
    const numSamples = Math.max(1, Math.min(32, Math.round(Number(params.numSamples ?? 3) || 3)));
    const steps = Math.max(20, Math.min(400, Math.round(Number(params.steps ?? 200) || 200)));
    const samplingMode = String(params.samplingMode ?? 'vf').toLowerCase() === 'sc' ? 'sc' : 'vf';
    const noiseScale = Math.max(0, Math.min(2, Number(params.noiseScale ?? 0.4) || 0.4));
    const baseSeed = Math.max(0, Math.floor(Number(params.seed ?? 42) || 42));

    if (!idpMod) {
      ctx.progress('init', 0.02, 'Loading IDPFold2 WebGPU runtime...');
      const base = `${self.location.origin}/vendor/idpfold2/src`;
      idpMod = await import(/* @vite-ignore */ `${base}/index.js`);
    }

    const envEsm2Url = (import.meta.env.VITE_IDPFOLD2_ESM2_WEIGHTS_URL as string | undefined)?.trim();
    const envTrunkUrl = (import.meta.env.VITE_IDPFOLD2_WEIGHTS_URL as string | undefined)?.trim();
    const esm2Url = (envEsm2Url || IDPFOLD2_ESM2_WEIGHTS_BASE_URL).replace(/\/$/, '');
    const trunkUrl = (envTrunkUrl || IDPFOLD2_TRUNK_WEIGHTS_BASE_URL).replace(/\/$/, '');

    const totalWork = targets.length * numSamples;
    const structureItems: StructureArtifact[] = [];
    const tableRows: PropertyTableRow[] = [];

    const retryFetch = makeRetryFetch();
    const weightCache = await openSharedWeightCache();

    let activeSeqIdx = 0;
    let activeSampleIdx = 0;
    let activeTargetLabel = targets[0].label;

    const handleProgress = (ev: Record<string, unknown>) => {
      const stage = String(ev.stage ?? '');
      if (stage === 'weights') {
        const model = String(ev.model ?? 'weights');
        const loaded = Number(ev.loadedBytes ?? 0);
        const total = Number(ev.totalBytes ?? 0);
        const frac = total > 0 ? Math.min(1, loaded / total) : 0.3;
        const mb = (loaded / 1048576).toFixed(1);
        const totMb = total > 0 ? (total / 1048576).toFixed(1) : '?';
        const tag = model === 'esm2' ? 'ESM-2 650M (shared INT8)' : 'IDPFold2 trunk (INT8)';
        const baseFrac = model === 'esm2' ? 0.04 : 0.26;
        const spanFrac = model === 'esm2' ? 0.18 : 0.16;
        ctx.progress('weights', baseFrac + frac * spanFrac, `Loading ${tag}: ${mb} / ${totMb} MB`);
      } else if (stage === 'esm2') {
        ctx.progress('esm2', 0.24, `IDPFold2 · Running ESM-2 650M encoder on ${activeTargetLabel}...`);
      } else if (stage === 'sampling') {
        const step = Number(ev.step ?? 0);
        const nsteps = Math.max(1, Number(ev.nsteps ?? steps));
        const completedBefore = activeSeqIdx * numSamples + activeSampleIdx;
        const overallFrac = (completedBefore + step / nsteps) / Math.max(1, totalWork);
        ctx.progress(
          'sample',
          0.45 + overallFrac * 0.52,
          `IDPFold2 · ${activeTargetLabel} conformer ${activeSampleIdx + 1}/${numSamples} · step ${step}/${nsteps}`,
        );
      }
    };

    const ensurePipeline = async () => {
      if (pipeline && loadedEsm2Url === esm2Url && loadedTrunkUrl === trunkUrl) {
        return pipeline;
      }
      disposePipeline();
      pipeline = await idpMod.createIDPFold2({
        weights: { esm2: esm2Url, idpfold2: trunkUrl },
        fetchImpl: retryFetch,
        cache: weightCache,
        onProgress: handleProgress,
      });
      loadedEsm2Url = esm2Url;
      loadedTrunkUrl = trunkUrl;
      return pipeline;
    };

    const runOneSample = async (
      target: SequenceTarget,
      sampleIndex: number,
      retried: boolean,
    ) => {
      try {
        const pipe = await ensurePipeline();
        const cachedEmb = embeddingCache.get(target.normalized) ?? null;
        const seed = (baseSeed + activeSeqIdx * 1009 + sampleIndex) >>> 0;
        const result = await pipe.run(target.normalized, {
          ...(cachedEmb ? { plmEmb: cachedEmb } : {}),
          nsteps: steps,
          samplingMode,
          ...(samplingMode === 'sc' ? { scScaleNoise: noiseScale } : {}),
          seed,
        });
        if (!cachedEmb && result.plmEmb instanceof Float32Array) {
          rememberEmbedding(target.normalized, result.plmEmb);
        }
        return { result, seed };
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (
          !retried &&
          /sha-?256|size mismatch|integrity|manifest|corrupt/i.test(msg)
        ) {
          disposePipeline();
          return await runOneSample(target, sampleIndex, true);
        }
        throw err;
      }
    };

    let globalOrd = 0;
    for (let tIdx = 0; tIdx < targets.length; tIdx++) {
      const target = targets[tIdx];
      activeSeqIdx = tIdx;
      activeTargetLabel = target.label;

      for (let sIdx = 0; sIdx < numSamples; sIdx++) {
        if (ctx.signal.aborted) {
          throw new DOMException('IDPFold2 sampling aborted', 'AbortError');
        }
        activeSampleIdx = sIdx;
        const { result, seed } = await runOneSample(target, sIdx, false);
        if (result.nonFinite > 0) {
          throw new Error(
            `IDPFold2 produced ${result.nonFinite} non-finite coordinates on ${target.label} sample ${sIdx + 1}.`,
          );
        }

        const pdbText = String(result.pdb);
        const parsedPdb = parseStructureText(pdbText);
        const geom = computeGeometryStats(parsedPdb.caCoords, parsedPdb.chainIds);
        const chainLengths = target.chains.map((c) => c.length);
        const metrics = computeConformerMetrics(result.coords as Float32Array, chainLengths);
        const runHash = fnv1a(
          JSON.stringify({
            seq: target.normalized,
            steps,
            samplingMode,
            noiseScale: samplingMode === 'sc' ? noiseScale : null,
            seed,
          }),
        );

        const designKey = `${target.id}-c${sIdx + 1}`;
        const label =
          totalWork > 1
            ? `${target.label} · Conformer ${sIdx + 1}/${numSamples} (Rg ${metrics.rgA.toFixed(1)} Å)`
            : `IDPFold2 · ${target.label} (Rg ${metrics.rgA.toFixed(1)} Å)`;

        structureItems.push({
          kind: 'StructureArtifact',
          id: `idpfold2-${designKey}-${runHash}`,
          label,
          sourceModelId: 'idpfold2',
          pdbText,
          length: parsedPdb.nResidues || target.totalLength,
          chainIds:
            parsedPdb.chainIds.length === (parsedPdb.nResidues || target.totalLength)
              ? parsedPdb.chainIds
              : Array<string>(target.totalLength).fill('A'),
          chainLengths,
          sequence: target.normalized,
          caCoords: parsedPdb.caCoords,
          backbone4Coords: parsedPdb.backbone4Coords,
          atomGranularity: 'ca-only',
          bfactorSemantics: 'none',
          atomPresence: parsedPdb.atomPresence,
          diagnostics: parsedPdb.diagnostics,
          geometry: geom,
          provenance: {
            quantization: 'int8',
            diffusionStepsScheduled: steps,
            diffusionStepsRun: result.steps ?? steps,
          },
          designKey,
          designIndex: globalOrd,
        });

        const samplingSec = Number(result.timings?.samplingMs ?? 0) / 1000;
        tableRows.push({
          id: designKey,
          label:
            targets.length > 1
              ? `${target.label} #${sIdx + 1}`
              : `Conformer #${sIdx + 1} (seed ${seed})`,
          input:
            target.normalized.length > 48
              ? `${target.normalized.slice(0, 45)}… (${target.totalLength} aa)`
              : target.normalized,
          values: {
            rg_a: Number.isFinite(metrics.rgA) ? Number(metrics.rgA.toFixed(2)) : null,
            ree_a: Number.isFinite(metrics.reeA) ? Number(metrics.reeA.toFixed(2)) : null,
            ca_ca_mean_a:
              metrics.caCaMeanA !== null ? Number(metrics.caCaMeanA.toFixed(3)) : null,
            ca_ca_min_a:
              metrics.caCaMinA !== null ? Number(metrics.caCaMinA.toFixed(3)) : null,
            steps: result.steps ?? steps,
            time_s: Number.isFinite(samplingSec) ? Number(samplingSec.toFixed(2)) : null,
          },
        });
        globalOrd += 1;
      }
    }

    const primary = structureItems[0];
    const batchHash = fnv1a(`${structureItems.map((it) => it.id).join('|')}:${structureItems.length}`);
    const repSelection = {
      selectedKey: primary.designKey ?? primary.id,
      criterion: 'lowest-creation-ordinal',
      totalMembers: structureItems.length,
      selectedIndex: 0,
      scoreValue: null,
    };

    const structureOut: StructureArtifact =
      structureItems.length > 1
        ? {
            ...primary,
            id: `idpfold2-ens-${structureItems.length}-${batchHash}`,
            representativeSelection: repSelection,
            collection: {
              kind: 'Collection',
              schema: 'denovo.collection/v1',
              id: `idpfold2-col-${batchHash}`,
              familyKey: `idpfold2-${batchHash}`,
              collectionKind: 'multi-sample',
              requestedCount: totalWork,
              complete: true,
              items: structureItems,
              keys: structureItems.map((it) => it.designKey ?? it.id),
              representativeSelection: repSelection,
            },
          }
        : primary;

    const columns: PropertyTableColumn[] = [
      { key: 'rg_a', label: 'Rg', category: 'Geometry', type: 'metric', units: 'Å' },
      { key: 'ree_a', label: 'End-to-End (Ree)', category: 'Geometry', type: 'metric', units: 'Å' },
      { key: 'ca_ca_mean_a', label: 'Mean Cα–Cα', category: 'Geometry', type: 'metric', units: 'Å' },
      { key: 'ca_ca_min_a', label: 'Min Cα–Cα', category: 'Geometry', type: 'metric', units: 'Å' },
      { key: 'steps', label: 'Steps', category: 'Sampling', type: 'metric' },
      { key: 'time_s', label: 'Sample Time', category: 'Performance', type: 'metric', units: 's' },
    ];

    const tableOut: PropertyTableArtifact = {
      kind: 'PropertyTable',
      id: `idpfold2-table-${batchHash}`,
      label: `IDPFold2 Ensemble (${structureItems.length} conformer${structureItems.length === 1 ? '' : 's'})`,
      sourceModelId: 'idpfold2',
      entityKind: 'candidate',
      columns,
      rows: tableRows,
      provenance: {
        quantization: 'int8',
        diffusionStepsScheduled: steps,
        diffusionStepsRun: steps,
      },
    };

    ctx.progress(
      'done',
      1,
      `IDPFold2 complete (${structureItems.length} Cα conformer${structureItems.length === 1 ? '' : 's'}).`,
    );

    return {
      outputs: {
        structure: structureOut,
        table: tableOut,
      },
      transferables: [],
    };
  },

  async dispose() {
    disposePipeline();
    embeddingCache.clear();
  },
});

export {};
