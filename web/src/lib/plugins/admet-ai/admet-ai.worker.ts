/// <reference lib="webworker" />
// Layer 3 Plugin Worker — admet-ai (ramithuh/admet-ai-webgpu, MIT · Chemprop v2 D-MPNN)
// Wrapped in Layer 1 `createWorkerHarness()` for standardized lifecycle, progress, and disposal.

import { evictCachedUrls, fetchCachedBytes } from '$lib/engine/opfs-cache';
import { createWorkerHarness, fnv1a, type WorkerRunContext } from '$lib/kernel';
import type {
  PropertyTableArtifact,
  PropertyTableColumn,
  PropertyTableRow,
  SmallMoleculeArtifact,
} from '$lib/engine/types';
import { parseSmilesInput } from './helpers';
import { ADMET_AI_WEIGHTS_BASE_URL } from './manifest';

declare const self: DedicatedWorkerGlobalScope;

const VENDOR_VERSION = 1;
type Precision = 'fp16' | 'int8' | 'fp32';
type Backend = 'webgpu' | 'cpu';

/* eslint-disable @typescript-eslint/no-explicit-any */
let gpuMod: any = null;
let cpuMod: any = null;
let engine: any = null;
let loadedKey: string | null = null;
let activeBackend: Backend = 'webgpu';

function vendorUrl(rel: string): string {
  return new URL(`/vendor/admet-ai/${rel}?v=${VENDOR_VERSION}`, self.location.origin).href;
}

function normalizePrecision(raw: unknown): Precision {
  const v = String(raw ?? 'fp16').trim().toLowerCase();
  if (v === 'fp16' || v === 'int8' || v === 'fp32') return v;
  throw new Error(`Unsupported ADMET-AI precision "${String(raw)}" (supported: fp16, int8, fp32).`);
}

function webGpuAvailable(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean(navigator.gpu);
}

function resolveBaseUrl(params: Record<string, unknown>): string {
  const override = String(params.weightsBaseUrl ?? '').trim();
  const envUrl = (import.meta.env.VITE_ADMET_AI_WEIGHTS_URL as string | undefined)?.trim();
  return (override || envUrl || ADMET_AI_WEIGHTS_BASE_URL).replace(/\/+$/, '');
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
    const cacheKey = `admet-ai_${fnv1a(url)}_${url.split('/').pop() ?? 'blob'}`.replace(/[^a-zA-Z0-9._-]/g, '_');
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
              Math.min(0.65, 0.08 + (p.loaded / p.total) * 0.55),
              `ADMET-AI weights (${tag}): ${(p.loaded / 2 ** 20).toFixed(1)} / ${(p.total / 2 ** 20).toFixed(1)} MiB`,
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
  precision: Precision,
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
        ctx.progress('weights', 0.08 + frac * 0.58, `ADMET-AI weights (${tag}): ${Math.round(frac * 100)}%`);
      }
    };
    try {
      if (backend === 'webgpu') {
        if (!gpuMod) {
          ctx.progress('init', 0.04, 'Loading ADMET-AI WebGPU runtime...');
          gpuMod = await import(/* @vite-ignore */ vendorUrl('webgpu/index.js'));
        }
        return await gpuMod.createAdmetAiEngine({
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
        ctx.progress('init', 0.04, 'WebGPU unavailable — loading ADMET-AI CPU fallback...');
        cpuMod = await import(/* @vite-ignore */ vendorUrl('cpu/index.js'));
      }
      // Note: createAdmetAiCpuModel expects the precision directory URL directly.
      const cpuUrl = baseUrl.endsWith(`/${precision}`) ? baseUrl : `${baseUrl}/${precision}`;
      return await cpuMod.createAdmetAiCpuModel({
        baseUrl: cpuUrl,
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

createWorkerHarness({
  async run(ctx) {
    const precision = normalizePrecision(ctx.params.precision);
    const categoryFilter = String(ctx.params.categoryFilter ?? 'all').trim();
    const upstreamLigands = ctx.inputs?.ligands as SmallMoleculeArtifact | undefined;
    let entries: Array<{ id: string; label: string; smiles: string }>;
    if (upstreamLigands && upstreamLigands.kind === 'SmallMoleculeArtifact') {
      const missingSmiles = upstreamLigands.items.filter((it) => !it.smiles || !it.smiles.trim());
      if (missingSmiles.length > 0) {
        throw new Error(
          `ADMET-AI requires SMILES strings, but "${missingSmiles[0].name}" from upstream ligands has only 3D coordinates without SMILES metadata. Switch Molecule Input to RCSB CCD or SMILES mode.`,
        );
      }
      entries = upstreamLigands.items.map((it, idx) => ({
        id: it.id || `mol-${idx + 1}`,
        label: it.name?.trim() || `mol_${idx + 1}`,
        smiles: it.smiles!.trim(),
      }));
      if (entries.length === 0) {
        throw new Error('Upstream SmallMoleculeArtifact contains zero molecules.');
      }
    } else {
      entries = parseSmilesInput(String(ctx.params.smiles ?? ''));
    }
    const baseUrl = resolveBaseUrl(ctx.params);

    const backend: Backend = webGpuAvailable() ? 'webgpu' : 'cpu';
    const onAbort = () => releaseEngine();
    ctx.signal.addEventListener('abort', onAbort, { once: true });

    try {
      const model = await ensureEngine(ctx, baseUrl, precision, backend);
      ctx.signal.throwIfAborted();

      ctx.progress(
        'predict',
        0.72,
        `Running ADMET-AI (${precision.toUpperCase()}) on ${entries.length} molecule${entries.length === 1 ? '' : 's'}...`,
      );
      const smilesList = entries.map((e) => e.smiles);
      const result = await model.predict(smilesList, { signal: ctx.signal });
      ctx.signal.throwIfAborted();

      const tasks: any[] = result.tasks ?? [];
      const predictions: Float32Array = result.predictions;
      const nEndpoints = tasks.length;

      const selectedTaskIndices: number[] = [];
      const columns: PropertyTableColumn[] = [];
      for (let j = 0; j < nEndpoints; j++) {
        const t = tasks[j];
        const cat = t.category ? String(t.category) : undefined;
        if (categoryFilter && categoryFilter !== 'all' && cat !== categoryFilter) continue;
        selectedTaskIndices.push(j);
        columns.push({
          key: String(t.name),
          label: String(t.display_name ?? t.name),
          ...(cat ? { category: cat } : {}),
          type: t.type === 'classification' ? 'classification' : 'regression',
          ...(t.units ? { units: String(t.units) } : {}),
        });
      }

      const rows: PropertyTableRow[] = entries.map((entry, rowIdx) => {
        const values: Record<string, number | null> = {};
        const rowOff = rowIdx * nEndpoints;
        for (const j of selectedTaskIndices) {
          const v = predictions[rowOff + j];
          values[String(tasks[j].name)] = Number.isFinite(v) ? v : null;
        }
        return {
          id: entry.id,
          label: entry.label,
          input: entry.smiles,
          values,
        };
      });

      const runHash = fnv1a(JSON.stringify({ smilesList, precision, categoryFilter }));
      const table: PropertyTableArtifact = {
        kind: 'PropertyTable',
        id: `admet-ai-${precision}-${runHash}`,
        label: `ADMET-AI (${precision.toUpperCase()} · ${rows.length} mol · ${columns.length} endpoints)`,
        sourceModelId: 'admet-ai',
        entityKind: 'small-molecule',
        columns,
        rows,
        provenance: {
          quantization: precision,
          ...(activeBackend === 'cpu'
            ? { degradedFallback: 'CPU JS fallback (WebGPU unavailable)' }
            : {}),
        },
      };

      ctx.progress('done', 1, `ADMET-AI complete (${rows.length} mol × ${columns.length} endpoints).`);
      return {
        outputs: { table },
        transferables: [],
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
