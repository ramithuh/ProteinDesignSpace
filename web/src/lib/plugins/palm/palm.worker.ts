/// <reference lib="webworker" />
// Layer 3 Plugin Worker — palm (ramithuh/palm-webgpu, MIT · PALM Amyloidogenicity)
// Wrapped in Layer 1 `createWorkerHarness()` for standardized lifecycle, progress, and disposal.

import { evictCachedUrls, fetchCachedBytes } from '$lib/engine/opfs-cache';
import {
  collectOwnedTransferables,
  createWorkerHarness,
  fnv1a,
  type WorkerRunContext,
} from '$lib/kernel';
import { paintStructureBfactors } from '$lib/protein-ops/bfactor-paint';
import { parseStructureText } from '$lib/protein-ops/pdb';
import type {
  ResidueTrackArtifact,
  SequenceCandidate,
  SequenceSet,
  StructureArtifact,
} from '$lib/engine/types';
import {
  cleanPalmSequence,
  normalizePalmPrecision,
  normalizePalmVariant,
  PALM_AMYLOID_THRESHOLD,
  type PalmPrecision,
  type PalmVariant,
} from './helpers';
import { PALM_WEIGHTS_BASE_URL } from './manifest';

declare const self: DedicatedWorkerGlobalScope;

const VENDOR_VERSION = 1;
type Backend = 'webgpu' | 'cpu';

/* eslint-disable @typescript-eslint/no-explicit-any */
let gpuMod: any = null;
let cpuMod: any = null;
let engine: any = null;
let loadedKey: string | null = null;
let activeBackend: Backend = 'webgpu';

function vendorUrl(rel: string): string {
  return new URL(`/vendor/palm/${rel}?v=${VENDOR_VERSION}`, self.location.origin).href;
}

function webGpuAvailable(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean(navigator.gpu);
}

function resolveVariantBaseUrl(params: Record<string, unknown>, variant: PalmVariant): string {
  const override = String(params.weightsBaseUrl ?? '').trim();
  const envUrl = (import.meta.env.VITE_PALM_WEIGHTS_URL as string | undefined)?.trim();
  const root = (override || envUrl || PALM_WEIGHTS_BASE_URL).replace(/\/+$/, '');
  if (root.endsWith(`/${variant}`)) return root;
  return `${root}/${variant}`;
}

function releaseEngine(): void {
  try {
    engine?.destroy?.();
  } catch {
    /* ignore */
  }
  engine = null;
  loadedKey = null;
}

async function evictOpfsKey(cacheKey: string): Promise<void> {
  if (typeof navigator === 'undefined' || !navigator.storage?.getDirectory) return;
  try {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle('denovo-weights', { create: false });
    await dir.removeEntry(cacheKey).catch(() => {});
  } catch {
    /* ignore */
  }
}

function makeArrayBufferReader(
  ctx: WorkerRunContext,
  tag: string,
  onFile: (url: string, fromCache: boolean, cacheKey: string) => void,
  bypassCache = false,
): (url: string) => Promise<ArrayBuffer> {
  return async (url: string): Promise<ArrayBuffer> => {
    ctx.signal.throwIfAborted();
    const cacheKey = `palm_${fnv1a(url)}_${url.split('/').pop() ?? 'blob'}`.replace(/[^a-zA-Z0-9._-]/g, '_');
    const isSafetensors = url.endsWith('.safetensors');

    if (!bypassCache) {
      let reportedCache = false;
      let expectedTotal = 0;
      const bytes = await fetchCachedBytes(
        cacheKey,
        url,
        (p) => {
          if (!reportedCache) {
            reportedCache = true;
            onFile(url, p.fromCache, cacheKey);
          }
          if (p.total > expectedTotal) expectedTotal = p.total;
          if (p.total > 256 * 1024) {
            ctx.progress(
              'weights',
              Math.min(0.65, 0.06 + (p.loaded / p.total) * 0.56),
              `PALM weights (${tag}): ${(p.loaded / 2 ** 20).toFixed(1)} / ${(p.total / 2 ** 20).toFixed(1)} MiB`,
            );
          }
        },
        ctx.signal,
      );
      if (!isSafetensors || expectedTotal === 0 || bytes.byteLength === expectedTotal) {
        return bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
          ? (bytes.buffer as ArrayBuffer)
          : bytes.slice().buffer;
      }
      await evictOpfsKey(cacheKey);
      await evictCachedUrls([url]);
    }

    onFile(url, false, cacheKey);
    for (let attempt = 0; attempt < 3; attempt++) {
      ctx.signal.throwIfAborted();
      const resp = await fetch(url, { signal: ctx.signal, cache: 'no-store' });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${url}`);
      const cl = Number(resp.headers.get('content-length') ?? 0);
      const ab = await resp.arrayBuffer();
      if (!isSafetensors || cl <= 0 || ab.byteLength === cl) return ab;
    }
    throw new Error(`Truncated download for ${url} after 3 attempts`);
  };
}

async function ensureEngine(
  ctx: WorkerRunContext,
  baseUrl: string,
  precision: PalmPrecision,
  backend: Backend,
): Promise<any> {
  const key = `${baseUrl}|${precision}|${backend}`;
  if (engine && loadedKey === key) return engine;
  releaseEngine();

  const tag = `${precision.toUpperCase()}${backend === 'cpu' ? ' · CPU fallback' : ''}`;
  const loadOnce = async (attempt: number): Promise<any> => {
    const fetchedUrls: string[] = [];
    const fetchedKeys: string[] = [];
    const read = makeArrayBufferReader(
      ctx,
      tag,
      (url, _fromCache, cacheKey) => {
        fetchedUrls.push(url);
        fetchedKeys.push(cacheKey);
      },
      attempt > 0,
    );
    const onProgress = (ev: any) => {
      if (ev?.phase === 'weights' && ev.total > 0) {
        const frac = ev.loaded / ev.total;
        ctx.progress('weights', 0.06 + frac * 0.56, `PALM weights (${tag}): ${Math.round(frac * 100)}%`);
      }
    };
    try {
      if (backend === 'webgpu') {
        if (!gpuMod) {
          ctx.progress('init', 0.03, 'Loading PALM WebGPU runtime...');
          gpuMod = await import(/* @vite-ignore */ vendorUrl('webgpu/index.js'));
        }
        return await gpuMod.createPalmEngine({
          baseUrl,
          precision,
          cache: 'none',
          useF16: true,
          read,
          signal: ctx.signal,
          onProgress,
        });
      }
      if (!cpuMod) {
        ctx.progress('init', 0.03, 'WebGPU unavailable — loading PALM CPU fallback...');
        cpuMod = await import(/* @vite-ignore */ vendorUrl('cpu/index.js'));
      }
      return await cpuMod.createPalmCpuEngine({
        baseUrl,
        precision,
        cache: 'none',
        read,
        signal: ctx.signal,
        onProgress,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (
        attempt < 2 &&
        !ctx.signal.aborted &&
        (err instanceof SyntaxError ||
          /checksum|truncated|manifest|mismatch|json|syntaxerror|unexpected token|safetensors/i.test(msg))
      ) {
        await Promise.all(fetchedKeys.map((k) => evictOpfsKey(k)));
        await evictCachedUrls(fetchedUrls);
        return await loadOnce(attempt + 1);
      }
      throw err;
    }
  };

  engine = await loadOnce(0);
  loadedKey = key;
  activeBackend = backend;
  return engine;
}

function formatResidueId(chain: string, resNum: number, ins: string): string {
  if (!chain) return `${resNum}${ins}`;
  return chain.length > 1 || !/^[A-Za-z]$/.test(chain)
    ? `${chain}:${resNum}${ins}`
    : `${chain}${resNum}${ins}`;
}

createWorkerHarness({
  async run(ctx) {
    const seqSet = ctx.inputs.sequences as SequenceSet | undefined;
    const structure = ctx.inputs.structure as StructureArtifact | undefined;
    if (!seqSet && !structure) {
      throw new Error('PALM requires at least one connected "sequences" or "structure" input.');
    }

    const variant = normalizePalmVariant(ctx.params.variant);
    const precision = normalizePalmPrecision(ctx.params.precision);
    const reductionMode = String(ctx.params.reductionMode ?? 'weighted_mean_three').trim();
    const maxSequences = Math.max(1, Math.min(64, Math.round(Number(ctx.params.maxSequences ?? 8) || 8)));

    const items: Array<{ id: string; name: string; sequence: string; rawCandidate?: SequenceCandidate }> = [];
    let structResidueIds: string[] | undefined;

    if (seqSet && seqSet.candidates.length > 0) {
      for (const cand of seqSet.candidates.slice(0, maxSequences)) {
        const clean = cleanPalmSequence(cand.sequence, cand.id, variant);
        items.push({ id: cand.id, name: cand.id, sequence: clean, rawCandidate: cand });
      }
    } else if (structure) {
      const structText = (structure.cifText || structure.pdbText || '').trim();
      const parsed = structure.sourceResidues?.length ? null : parseStructureText(structText);
      const seq = cleanPalmSequence(structure.sequence, structure.label || structure.id, variant);
      items.push({ id: structure.id, name: structure.label || structure.id, sequence: seq });
      const srs = structure.sourceResidues?.length ? structure.sourceResidues : parsed?.sourceResidues;
      if (srs && srs.length === seq.length) {
        structResidueIds = srs.map((r) => formatResidueId(r.authChainId, r.resNum, r.insCode ?? ''));
      }
    }

    if (items.length === 0) {
      throw new Error('PALM received zero sequences to score.');
    }

    const baseUrl = resolveVariantBaseUrl(ctx.params, variant);
    const backend: Backend = webGpuAvailable() ? 'webgpu' : 'cpu';
    const onAbort = () => releaseEngine();
    ctx.signal.addEventListener('abort', onAbort, { once: true });

    try {
      const model = await ensureEngine(ctx, baseUrl, precision, backend);
      ctx.signal.throwIfAborted();

      ctx.progress(
        'score',
        0.7,
        `Scoring ${items.length} sequence${items.length === 1 ? '' : 's'} with ${variant.toUpperCase()} (${precision.toUpperCase()})...`,
      );
      const fasta = items.map((it) => `>${it.name}\n${it.sequence}`).join('\n');
      const result = await model.score(fasta, {
        inputType: 'fasta',
        reductionMode,
        signal: ctx.signal,
      });
      ctx.signal.throwIfAborted();

      const results: Array<{
        name: string;
        sequence: string;
        seqScore: number;
        residueScores: Float32Array;
        summary: { meanResidueScore: number; maxResidueScore: number; minResidueScore: number };
      }> = result.results ?? [];

      if (results.length === 0) {
        throw new Error('PALM produced no prediction results.');
      }

      const provenance = {
        quantization: precision,
        ...(activeBackend === 'cpu'
          ? {
              executionBackend: 'cpu-fallback' as const,
              degradedFallback: 'CPU JS fallback (WebGPU unavailable)',
            }
          : { executionBackend: 'webgpu' as const }),
      } as const;

      const runHash = fnv1a(
        JSON.stringify({
          variant,
          precision,
          reductionMode,
          seqs: items.map((i) => i.sequence),
        }),
      );

      // Primary track from the first sequence
      const primary = results[0];
      const values = new Float32Array(primary.residueScores);
      let above = 0;
      for (let i = 0; i < values.length; i++) {
        if (values[i] >= PALM_AMYLOID_THRESHOLD) above++;
      }

      const track: ResidueTrackArtifact = {
        kind: 'ResidueTrack',
        id: `palm-track-${variant}-${precision}-${runHash}`,
        label: `PALM Amyloid Propensity (${variant.toUpperCase()} · seq=${primary.seqScore.toFixed(3)})`,
        sourceModelId: 'palm',
        ...(structure ? { parentStructureId: structure.id } : {}),
        quantity: 'amyloid-prob',
        unit: 'prob',
        range: [0, 1],
        threshold: PALM_AMYLOID_THRESHOLD,
        residues: primary.sequence,
        ...(structResidueIds && structResidueIds.length === primary.sequence.length
          ? { residueIds: structResidueIds }
          : {}),
        values,
        summary: {
          mean: primary.summary.meanResidueScore,
          max: primary.summary.maxResidueScore,
          min: primary.summary.minResidueScore,
          fractionAboveThreshold: values.length > 0 ? above / values.length : 0,
        },
        provenance,
      };

      const scoredCandidates: SequenceCandidate[] = results.map((r, idx) => {
        const src = items[idx]?.rawCandidate;
        return {
          ...(src ?? {}),
          id: src?.id ?? items[idx]?.id ?? r.name,
          sequence: r.sequence,
          score: r.seqScore,
          globalScore: src?.globalScore ?? r.seqScore,
          sourceModelId: 'palm',
          sourceStructureId: src?.sourceStructureId ?? structure?.id,
        };
      });

      const sequencesOut: SequenceSet = {
        kind: 'SequenceSet',
        id: `palm-seqs-${variant}-${precision}-${runHash}`,
        parentStructureId: structure?.id ?? seqSet?.parentStructureId ?? 'none',
        sourceModelId: 'palm',
        ...(structure ? { sourceStructureId: structure.id } : {}),
        candidates: scoredCandidates,
        provenance,
      };

      const outputs: Record<string, unknown> = {
        track,
        sequences: sequencesOut,
      };
      const transferList: ArrayBufferView[] = [track.values];

      // Optional painted StructureArtifact when a structure is wired
      if (structure && primary.residueScores.length > 0) {
        const structText = (structure.cifText || structure.pdbText || '').trim();
        const srs =
          structure.sourceResidues && structure.sourceResidues.length > 0
            ? structure.sourceResidues
            : parseStructureText(structText).sourceResidues;
        const bfactors = new Float32Array(srs.length).fill(Number.NaN);
        const nCopy = Math.min(bfactors.length, primary.residueScores.length);
        for (let i = 0; i < nCopy; i++) {
          bfactors[i] = primary.residueScores[i];
        }
        const paintedPdb = structure.pdbText
          ? paintStructureBfactors(structure.pdbText, bfactors, { missingValue: 0 })
          : structure.pdbText;
        const paintedCif = structure.cifText
          ? paintStructureBfactors(structure.cifText, bfactors, { missingValue: 0 })
          : undefined;
        const caCoordsCopy = new Float32Array(structure.caCoords);
        const backbone4Copy = new Float32Array(structure.backbone4Coords);
        const obsMaskCopy = structure.observedBackboneMask
          ? new Uint8Array(structure.observedBackboneMask)
          : undefined;

        const paintedStructure: StructureArtifact = {
          ...structure,
          id: `palm-struct-${structure.id}-${variant}-${runHash}`,
          label: `${structure.label} (PALM Amyloid · ${primary.seqScore.toFixed(2)})`,
          parentStructureId: structure.id,
          caCoords: caCoordsCopy,
          backbone4Coords: backbone4Copy,
          ...(obsMaskCopy ? { observedBackboneMask: obsMaskCopy } : {}),
          pdbText: paintedPdb,
          ...(paintedCif !== undefined ? { cifText: paintedCif } : {}),
          bfactorSemantics: 'amyloid-prob',
          provenance: {
            ...structure.provenance,
            ...provenance,
          },
        };
        outputs.structure = paintedStructure;
        transferList.push(
          paintedStructure.caCoords,
          paintedStructure.backbone4Coords,
          ...(paintedStructure.observedBackboneMask ? [paintedStructure.observedBackboneMask] : []),
        );
      }

      ctx.progress(
        'done',
        1,
        `PALM complete (${results.length} seq · score=${primary.seqScore.toFixed(3)}).`,
      );
      return {
        outputs,
        transferables: collectOwnedTransferables(transferList),
      };
    } catch (err) {
      if (ctx.signal.aborted) releaseEngine();
      throw err;
    } finally {
      ctx.signal.removeEventListener('abort', onAbort);
    }
  },
  dispose() {
    releaseEngine();
  },
});
