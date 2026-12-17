/// <reference lib="webworker" />
// Layer 3 Plugin Worker — stab-ddg (ramithuh/stab-ddg-webgpu, MIT · StaB-ddG)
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
  MutationMatrixArtifact,
  PropertyTableArtifact,
  PropertyTableColumn,
  PropertyTableRow,
  SequenceSet,
  StructureArtifact,
  TargetedMutationScore,
} from '$lib/engine/types';
import {
  diffSequencesToStabMutations,
  parseStabDdgMutationsInput,
  resolveBindingChainsSpec,
} from './helpers';
import { STAB_DDG_WEIGHTS_BASE_URL } from './manifest';

declare const self: DedicatedWorkerGlobalScope;

const VENDOR_VERSION = 1;
const CANONICAL_ALPHABET = 'ACDEFGHIKLMNPQRSTVWY';

type Variant = 'binding' | 'stability';
type Precision = 'fp16' | 'int8' | 'fp32';
type Backend = 'webgpu' | 'cpu';

/* eslint-disable @typescript-eslint/no-explicit-any */
let gpuMod: any = null;
let cpuMod: any = null;
let sharedStructMod: any = null;
let engine: any = null;
let loadedKey: string | null = null;
let activeBackend: Backend = 'webgpu';

function vendorUrl(rel: string): string {
  return new URL(`/vendor/stab-ddg/${rel}?v=${VENDOR_VERSION}`, self.location.origin).href;
}

function normalizeVariant(raw: unknown): Variant {
  const v = String(raw ?? 'binding').trim().toLowerCase();
  return v === 'stability' ? 'stability' : 'binding';
}

function normalizePrecision(raw: unknown): Precision {
  const v = String(raw ?? 'fp16').trim().toLowerCase();
  if (v === 'fp16' || v === 'int8' || v === 'fp32') return v;
  throw new Error(`Unsupported StaB-ddG precision "${String(raw)}" (supported: fp16, int8, fp32).`);
}

function webGpuAvailable(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean(navigator.gpu);
}

function resolveVariantBaseUrl(params: Record<string, unknown>, variant: Variant): string {
  const override = String(params.weightsBaseUrl ?? '').trim();
  const envUrl = (import.meta.env.VITE_STAB_DDG_WEIGHTS_URL as string | undefined)?.trim();
  const root = (override || envUrl || STAB_DDG_WEIGHTS_BASE_URL).replace(/\/+$/, '');
  const subdir = variant === 'stability' ? 'stability_finetuned' : 'stabddg';
  if (root.endsWith('/stabddg') || root.endsWith('/stability_finetuned')) return root;
  return `${root}/${subdir}`;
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
): (url: string, init?: { signal?: AbortSignal }) => Promise<ArrayBuffer> {
  return async (url: string, init?: { signal?: AbortSignal }): Promise<ArrayBuffer> => {
    const signal = init?.signal ?? ctx.signal;
    signal?.throwIfAborted();
    const cacheKey = `stab-ddg_${fnv1a(url)}_${url.split('/').pop() ?? 'blob'}`.replace(/[^a-zA-Z0-9._-]/g, '_');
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
              Math.min(0.45, 0.06 + (p.loaded / p.total) * 0.38),
              `StaB-ddG weights (${tag}): ${(p.loaded / 2 ** 20).toFixed(1)} / ${(p.total / 2 ** 20).toFixed(1)} MiB`,
            );
          }
        },
        signal,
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
      signal?.throwIfAborted();
      const resp = await fetch(url, { signal, cache: 'no-store' });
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
        ctx.progress('weights', 0.06 + frac * 0.38, `StaB-ddG weights (${tag}): ${Math.round(frac * 100)}%`);
      }
    };
    try {
      if (backend === 'webgpu') {
        if (!gpuMod) {
          ctx.progress('init', 0.03, 'Loading StaB-ddG WebGPU runtime...');
          gpuMod = await import(/* @vite-ignore */ vendorUrl('webgpu/index.js'));
        }
        return await gpuMod.createStabDdgEngine({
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
        ctx.progress('init', 0.03, 'WebGPU unavailable — loading StaB-ddG CPU fallback...');
        cpuMod = await import(/* @vite-ignore */ vendorUrl('cpu/index.js'));
      }
      return await cpuMod.createStabDdgCpuEngine({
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
    const structure = ctx.inputs.structure as StructureArtifact | undefined;
    if (!structure) {
      throw new Error('StaB-ddG requires a connected StructureArtifact input.');
    }
    const seqSet = ctx.inputs.sequences as SequenceSet | undefined;
    const structureText = (structure.cifText || structure.pdbText || '').trim();
    const format = structure.cifText ? 'cif' : 'pdb';
    if (!structureText) {
      throw new Error('StaB-ddG input structure has neither PDB nor mmCIF coordinates.');
    }

    const variant = normalizeVariant(ctx.params.variant);
    const precision = normalizePrecision(ctx.params.precision);
    const mcSamples = Math.max(1, Math.min(100, Math.round(Number(ctx.params.mcSamples ?? 20) || 20)));
    const noiseLevel = Math.max(0, Math.min(0.5, Number(ctx.params.noiseLevel ?? 0.1)));
    const seed = Math.max(0, Math.floor(Number(ctx.params.seed ?? 1) || 1));

    if (!sharedStructMod) {
      sharedStructMod = await import(/* @vite-ignore */ vendorUrl('shared/structure.js'));
    }
    const parsedStruct = sharedStructMod.parseStructure(structureText, { format });

    const rawMutText = String(ctx.params.mutations ?? '').trim();
    let mutationSpecs: string[];
    // Universal Port > Inline precedence: wired SequenceSet diffing overrides inline mutations
    if (seqSet && seqSet.candidates.length > 0) {
      mutationSpecs = diffSequencesToStabMutations(
        parsedStruct.chainSeqs,
        parsedStruct.chains,
        seqSet.candidates.map((c) => c.sequence),
      );
      if (mutationSpecs.length === 0) {
        throw new Error(
          'StaB-ddG found no canonical point differences between connected sequences and the input structure.',
        );
      }
    } else if (rawMutText) {
      mutationSpecs = parseStabDdgMutationsInput(rawMutText).map((m) => m.label);
    } else {
      throw new Error(
        'StaB-ddG requires either a "mutations" parameter (e.g. "KA11M") or a connected SequenceSet input.',
      );
    }

    const baseUrl = resolveVariantBaseUrl(ctx.params, variant);
    const backend: Backend = webGpuAvailable() ? 'webgpu' : 'cpu';
    const onAbort = () => releaseEngine();
    ctx.signal.addEventListener('abort', onAbort, { once: true });

    try {
      const model = await ensureEngine(ctx, baseUrl, precision, backend);
      ctx.signal.throwIfAborted();

      const onDecodeProgress = (ev: any) => {
        if (ev?.phase === 'decode' && ev.total > 0) {
          const frac = ev.completed / ev.total;
          ctx.progress(
            'infer',
            0.48 + frac * 0.48,
            `StaB-ddG ${variant} MC ${ev.sample + 1}/${ev.samples} (${Math.round(frac * 100)}%)`,
          );
        }
      };

      let result: any;
      if (variant === 'binding') {
        const chains = resolveBindingChainsSpec(
          parsedStruct.chains,
          String(ctx.params.chains ?? ''),
        );
        ctx.progress('infer', 0.48, `Running StaB-ddG binding ΔΔG (${chains}, MC=${mcSamples})...`);
        result = await model.predictBinding(structureText, {
          format,
          chains,
          mutations: mutationSpecs,
          mcSamples,
          noiseLevel,
          seed,
          signal: ctx.signal,
          onProgress: onDecodeProgress,
        });
      } else {
        const chainFilter = String(ctx.params.chain ?? '').trim();
        ctx.progress('infer', 0.48, `Running StaB-ddG folding ΔΔG (MC=${mcSamples})...`);
        result = await model.predictStability(structureText, {
          format,
          ...(chainFilter ? { chains: chainFilter } : {}),
          mutations: mutationSpecs,
          mcSamples,
          noiseLevel,
          seed,
          signal: ctx.signal,
          onProgress: onDecodeProgress,
        });
      }
      ctx.signal.throwIfAborted();

      const refStruct =
        variant === 'binding' ? result.structures.complex : result.structures.domain;
      const residuesMeta: Array<{ chain: string; seq: number; icode: string; aa: string }> =
        refStruct.residues ?? [];
      const L = refStruct.length;
      const residueIds: string[] = new Array(L);
      const wtChars: string[] = new Array(L);

      // Build map from (chain, 1-based position in chain) -> global index & residueId
      const chainPosToIdx = new Map<string, number>();
      const chainCounters = new Map<string, number>();
      for (let i = 0; i < L; i++) {
        const r = residuesMeta[i];
        const chain = r?.chain ?? 'A';
        const prev = chainCounters.get(chain) ?? 0;
        const pos1 = prev + 1;
        chainCounters.set(chain, pos1);
        chainPosToIdx.set(`${chain}|${pos1}`, i);
        residueIds[i] = formatResidueId(chain, r?.seq ?? pos1, (r?.icode ?? '').trim());
        wtChars[i] = (r?.aa ?? refStruct.sequence?.[i] ?? 'X').toUpperCase();
      }

      const targetedMutations: TargetedMutationScore[] = [];
      const posSum = new Float64Array(L);
      const posCount = new Int32Array(L);

      const mutants: Array<{ label: string; mutations: Array<{ wt: string; chain: string; position: number; mut: string }> }> =
        result.mutants ?? [];
      for (let n = 0; n < mutants.length; n++) {
        const m = mutants[n];
        const score = Number(result.ddg[n]);
        const first = m.mutations[0];
        const firstIdx = first ? chainPosToIdx.get(`${first.chain}|${first.position}`) : undefined;
        targetedMutations.push({
          mutation: m.label,
          ...(m.mutations.length === 1 && first
            ? {
                chainId: first.chain,
                residueId: firstIdx !== undefined ? residueIds[firstIdx] : `${first.chain}${first.position}`,
              }
            : {}),
          wildType: m.mutations.map((p) => p.wt).join(','),
          mutant: m.mutations.map((p) => p.mut).join(','),
          score,
        });
        if (Number.isFinite(score)) {
          for (const pt of m.mutations) {
            const idx = chainPosToIdx.get(`${pt.chain}|${pt.position}`);
            if (idx !== undefined) {
              posSum[idx] += score;
              posCount[idx] += 1;
            }
          }
        }
      }

      const meanPerPosition = new Float32Array(L).fill(Number.NaN);
      const aggByKey = new Map<string, number>();
      for (let i = 0; i < L; i++) {
        if (posCount[i] > 0) {
          const avg = posSum[i] / posCount[i];
          meanPerPosition[i] = avg;
          const r = residuesMeta[i];
          if (r) {
            aggByKey.set(`${r.chain}:${r.seq}:${(r.icode ?? '').trim()}`, avg);
          }
        }
      }

      const runHash = fnv1a(
        JSON.stringify({
          structureId: structure.id,
          variant,
          precision,
          mutations: mutationSpecs,
          mcSamples,
          noiseLevel,
          seed,
        }),
      );
      const provenance = {
        quantization: precision,
        ...(activeBackend === 'cpu'
          ? { degradedFallback: 'CPU JS fallback (WebGPU unavailable)' }
          : {}),
      } as const;

      const mutationsArtifact: MutationMatrixArtifact = {
        kind: 'MutationMatrix',
        id: `stab-ddg-mut-${structure.id}-${variant}-${runHash}`,
        label: `StaB-ddG ${variant === 'binding' ? 'Binding' : 'Stability'} ΔΔG (${precision.toUpperCase()})`,
        sourceModelId: 'stab-ddg',
        parentStructureId: structure.id,
        metric: 'ddg-kcal-mol',
        unit: 'kcal/mol',
        direction: 'lower-is-better',
        residues: wtChars.join(''),
        residueIds,
        alphabet: CANONICAL_ALPHABET,
        values: new Float32Array(0),
        targetedMutations,
        meanPerPosition,
        provenance,
      };

      const columns: PropertyTableColumn[] =
        variant === 'binding'
          ? [
              { key: 'ddg', label: 'ΔΔG', category: 'Binding', type: 'metric', units: 'kcal/mol' },
              { key: 'ddgStd', label: 'SD', category: 'Binding', type: 'metric', units: 'kcal/mol' },
              { key: 'complexDdG', label: 'Complex ΔΔG', category: 'Components', type: 'metric', units: 'kcal/mol' },
              { key: 'binder1DdG', label: 'Binder 1 ΔΔG', category: 'Components', type: 'metric', units: 'kcal/mol' },
              { key: 'binder2DdG', label: 'Binder 2 ΔΔG', category: 'Components', type: 'metric', units: 'kcal/mol' },
            ]
          : [
              { key: 'ddg', label: 'ΔΔG', category: 'Stability', type: 'metric', units: 'kcal/mol' },
              { key: 'ddgStd', label: 'SD', category: 'Stability', type: 'metric', units: 'kcal/mol' },
              { key: 'foldingDdG', label: 'Folding ΔΔG (raw)', category: 'Components', type: 'metric', units: 'kcal/mol' },
            ];

      const rows: PropertyTableRow[] = mutants.map((m, n) => {
        const values: Record<string, number | null> =
          variant === 'binding'
            ? {
                ddg: Number.isFinite(result.ddg[n]) ? result.ddg[n] : null,
                ddgStd: Number.isFinite(result.ddgStd[n]) ? result.ddgStd[n] : null,
                complexDdG: Number.isFinite(result.complexDdG[n]) ? result.complexDdG[n] : null,
                binder1DdG: Number.isFinite(result.binder1DdG[n]) ? result.binder1DdG[n] : null,
                binder2DdG: Number.isFinite(result.binder2DdG[n]) ? result.binder2DdG[n] : null,
              }
            : {
                ddg: Number.isFinite(result.ddg[n]) ? result.ddg[n] : null,
                ddgStd: Number.isFinite(result.ddgStd[n]) ? result.ddgStd[n] : null,
                foldingDdG: Number.isFinite(result.foldingDdG[n]) ? result.foldingDdG[n] : null,
              };
        return {
          id: `mut-${n + 1}`,
          label: m.label,
          input: m.label,
          values,
        };
      });

      const table: PropertyTableArtifact = {
        kind: 'PropertyTable',
        id: `stab-ddg-table-${structure.id}-${variant}-${runHash}`,
        label: `StaB-ddG ${variant === 'binding' ? 'Binding' : 'Stability'} Breakdown (${rows.length} mut)`,
        sourceModelId: 'stab-ddg',
        entityKind: 'mutation',
        columns,
        rows,
        provenance,
      };

      // Paint mutated residues onto B-factors of the output structure
      const sourceResidues =
        structure.sourceResidues && structure.sourceResidues.length > 0
          ? structure.sourceResidues
          : parseStructureText(structureText).sourceResidues;
      const bfactors = new Float32Array(sourceResidues.length).fill(Number.NaN);
      for (let i = 0; i < sourceResidues.length; i++) {
        const sr = sourceResidues[i];
        const ins = sr.insCode ?? '';
        const authKey = `${sr.authChainId}:${sr.resNum}:${ins}`;
        const projKey = `${sr.projectedChainId}:${sr.resNum}:${ins}`;
        const val = aggByKey.has(authKey)
          ? aggByKey.get(authKey)!
          : aggByKey.has(projKey)
            ? aggByKey.get(projKey)!
            : Number.NaN;
        bfactors[i] = val;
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
        id: `stab-ddg-struct-${structure.id}-${variant}-${runHash}`,
        label: `${structure.label} (StaB-ddG ${variant} ΔΔG)`,
        parentStructureId: structure.id,
        caCoords: caCoordsCopy,
        backbone4Coords: backbone4Copy,
        ...(obsMaskCopy ? { observedBackboneMask: obsMaskCopy } : {}),
        pdbText: paintedPdb,
        ...(paintedCif !== undefined ? { cifText: paintedCif } : {}),
        bfactorSemantics: 'ddg-stability',
        provenance: {
          ...structure.provenance,
          ...provenance,
        },
      };

      const transferables = collectOwnedTransferables([
        mutationsArtifact.values,
        mutationsArtifact.meanPerPosition,
        paintedStructure.caCoords,
        paintedStructure.backbone4Coords,
        paintedStructure.observedBackboneMask,
      ]);

      ctx.progress('done', 1, `StaB-ddG complete (${rows.length} mutant${rows.length === 1 ? '' : 's'}).`);
      return {
        outputs: {
          mutations: mutationsArtifact,
          table,
          structure: paintedStructure,
        },
        transferables,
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
