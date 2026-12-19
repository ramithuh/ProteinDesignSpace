/// <reference lib="webworker" />
// Layer 3 Plugin Worker — ablang2 (ramithuh/ablang2-webgpu, BSD-3-Clause · AbLang2 / TCRLang)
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
  ResidueTrackArtifact,
  SequenceCandidate,
  SequenceEmbeddingArtifact,
  SequenceSet,
  StructureArtifact,
} from '$lib/engine/types';
import {
  applyAbLang2MaskPositions,
  CANONICAL_AA_ALPHABET,
  normalizeAbLang2Mode,
  normalizeAbLang2Precision,
  normalizeAbLang2Variant,
  parseAbLang2Pair,
  reorderAbLang2LlrToCanonical,
  type AbLang2Precision,
  type AbLang2Variant,
} from './helpers';
import { ABLANG2_WEIGHTS_BASE_URL } from './manifest';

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
  return new URL(`/vendor/ablang2/${rel}?v=${VENDOR_VERSION}`, self.location.origin).href;
}

function webGpuAvailable(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean(navigator.gpu);
}

function resolveVariantBaseUrl(params: Record<string, unknown>, variant: AbLang2Variant): string {
  const override = String(params.weightsBaseUrl ?? '').trim();
  const envUrl = (import.meta.env.VITE_ABLANG2_WEIGHTS_URL as string | undefined)?.trim();
  const root = (override || envUrl || ABLANG2_WEIGHTS_BASE_URL).replace(/\/+$/, '');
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
    const cacheKey = `ablang2_${fnv1a(url)}_${url.split('/').pop() ?? 'blob'}`.replace(/[^a-zA-Z0-9._-]/g, '_');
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
              Math.min(0.4, 0.06 + (p.loaded / p.total) * 0.34),
              `AbLang2 weights (${tag}): ${(p.loaded / 2 ** 20).toFixed(1)} / ${(p.total / 2 ** 20).toFixed(1)} MiB`,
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
  precision: AbLang2Precision,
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
      if (ev?.phase === 'weights' && ev.totalBytes > 0) {
        const frac = ev.loadedBytes / ev.totalBytes;
        ctx.progress('weights', Math.min(0.4, 0.06 + frac * 0.34), `AbLang2 weights (${tag}): ${Math.round(frac * 100)}%`);
      }
    };
    try {
      if (backend === 'webgpu') {
        if (!gpuMod) {
          ctx.progress('init', 0.03, 'Loading AbLang2 WebGPU runtime...');
          gpuMod = await import(/* @vite-ignore */ vendorUrl('webgpu/index.js'));
        }
        return await gpuMod.createAbLang2Engine({
          baseUrl,
          precision,
          cache: 'none',
          useF16: true,
          allowSoftwareFallback: false,
          read,
          signal: ctx.signal,
          onProgress,
        });
      }
      if (!cpuMod) {
        ctx.progress('init', 0.03, 'WebGPU unavailable — loading AbLang2 CPU fallback...');
        cpuMod = await import(/* @vite-ignore */ vendorUrl('cpu/index.js'));
      }
      return await cpuMod.createCpuEngine({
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

function extractPairFromStructure(structure: StructureArtifact): {
  pair: [string, string];
  residueIds: string[];
  chainTags: string[];
} {
  const structText = (structure.cifText || structure.pdbText || '').trim();
  const parsed = structure.sourceResidues?.length ? null : parseStructureText(structText);
  const srs = structure.sourceResidues?.length ? structure.sourceResidues : parsed?.sourceResidues ?? [];
  const seq = structure.sequence;
  if (srs.length === seq.length && srs.length > 0) {
    const byChain = new Map<string, { chars: string[]; ids: string[] }>();
    const order: string[] = [];
    for (let i = 0; i < srs.length; i++) {
      const c = srs[i].authChainId || 'A';
      if (!byChain.has(c)) {
        byChain.set(c, { chars: [], ids: [] });
        order.push(c);
      }
      const bucket = byChain.get(c)!;
      bucket.chars.push(seq[i] ?? 'X');
      bucket.ids.push(`${c}${srs[i].resNum}${srs[i].insCode ?? ''}`);
    }
    // Prefer H/L chains when present, otherwise first two chains
    let firstChain = order[0];
    let secondChain = order.length > 1 ? order[1] : '';
    if (byChain.has('H') && byChain.has('L')) {
      firstChain = 'H';
      secondChain = 'L';
    }
    const h = byChain.get(firstChain)!;
    const l = secondChain ? byChain.get(secondChain)! : { chars: [], ids: [] };
    return {
      pair: [h.chars.join(''), l.chars.join('')],
      residueIds: [...h.ids, ...l.ids],
      chainTags: secondChain ? [firstChain, secondChain] : [firstChain],
    };
  }
  const pair = parseAbLang2Pair(seq);
  const ids = [
    ...Array.from(pair[0], (_, i) => `H${i + 1}`),
    ...Array.from(pair[1], (_, i) => `L${i + 1}`),
  ];
  return { pair, residueIds: ids, chainTags: pair[1] ? ['H', 'L'] : ['H'] };
}

createWorkerHarness({
  async run(ctx) {
    const seqSet = ctx.inputs.sequences as SequenceSet | undefined;
    const structure = ctx.inputs.structure as StructureArtifact | undefined;
    if (!seqSet && !structure) {
      throw new Error('AbLang2 requires at least one connected "sequences" or "structure" input.');
    }

    const variant = normalizeAbLang2Variant(ctx.params.variant);
    const mode = normalizeAbLang2Mode(ctx.params.mode);
    const precision = normalizeAbLang2Precision(ctx.params.precision);
    const heavyCdr = String(ctx.params.heavyCdr ?? '').trim();
    const lightCdr = String(ctx.params.lightCdr ?? '').trim();
    const masked = ctx.params.masked !== false;
    const maskPositions = String(ctx.params.maskPositions ?? '').trim();

    let pair: [string, string];
    let label = 'seq-1';
    let sourceResidueIds: string[] | undefined;

    if (seqSet && seqSet.candidates.length > 0) {
      const cand = seqSet.candidates[0];
      label = cand.id;
      pair = parseAbLang2Pair(cand.sequence);
    } else if (structure) {
      label = structure.label || structure.id;
      const extracted = extractPairFromStructure(structure);
      pair = extracted.pair;
      sourceResidueIds = extracted.residueIds;
    } else {
      throw new Error('AbLang2 received no sequence or structure input.');
    }

    if (mode === 'restore' && maskPositions) {
      pair = applyAbLang2MaskPositions(pair, maskPositions);
    }

    const baseUrl = resolveVariantBaseUrl(ctx.params, variant);
    const backend: Backend = webGpuAvailable() ? 'webgpu' : 'cpu';
    const onAbort = () => releaseEngine();
    ctx.signal.addEventListener('abort', onAbort, { once: true });

    try {
      const model = await ensureEngine(ctx, baseUrl, precision, backend);
      ctx.signal.throwIfAborted();

      const taskOptions: Record<string, unknown> = {
        mode,
        signal: ctx.signal,
        onProgress: (ev: any) => {
          if (ev?.total > 0) {
            const frac = ev.loaded / ev.total;
            ctx.progress(
              'infer',
              0.42 + frac * 0.54,
              `AbLang2 ${mode} (${ev.loaded}/${ev.total})...`,
            );
          }
        },
      };
      if (mode === 'cdr_llr') {
        taskOptions.masked = masked;
        if (heavyCdr) taskOptions.heavyCdr = heavyCdr;
        if (lightCdr) taskOptions.lightCdr = lightCdr;
      }

      ctx.progress('infer', 0.42, `Running ${variant} (${mode}, ${precision.toUpperCase()})...`);
      const res = await model.run(pair, taskOptions);
      ctx.signal.throwIfAborted();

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
        JSON.stringify({ variant, mode, precision, pair, heavyCdr, lightCdr, masked }),
      );

      // Build residue ID mapping for formatted string positions -> residue label
      const formatted: string = res.formatted;
      const nonSpecialPosToResIdx = new Map<number, number>();
      const allResidueChars: string[] = [];
      const allResidueIds: string[] = [];
      {
        let hIdx = 0;
        let lIdx = 0;
        let inLight = false;
        let flatIdx = 0;
        for (let p = 0; p < formatted.length; p++) {
          const ch = formatted[p];
          if (ch === '|') {
            inLight = true;
            continue;
          }
          if (ch === '<' || ch === '>' || ch === '-') continue;
          nonSpecialPosToResIdx.set(p, flatIdx);
          allResidueChars.push(ch);
          if (sourceResidueIds && flatIdx < sourceResidueIds.length) {
            allResidueIds.push(sourceResidueIds[flatIdx]);
          } else if (!inLight) {
            hIdx++;
            allResidueIds.push(`H${hIdx}`);
          } else {
            lIdx++;
            allResidueIds.push(`L${lIdx}`);
          }
          flatIdx++;
        }
      }

      const outputs: Record<string, unknown> = {};
      const transferList: ArrayBufferView[] = [];
      let trackValuesForPaint: Float32Array | null = null;
      let candidateScore: number | undefined;
      let candidateSeq = pair[1] ? `${pair[0]}:${pair[1]}` : pair[0];

      if (mode === 'cdr_llr') {
        const positions: Int32Array = res.positions;
        const P = positions.length;
        const canonicalLlr = reorderAbLang2LlrToCanonical(res.llr, P);
        const posResidues: string[] = new Array(P);
        const posIds: string[] = new Array(P);
        const meanPerPosition = new Float32Array(P);
        const wtLogProbs = new Float32Array(res.wtLogProbs);
        let lpSum = 0;
        for (let i = 0; i < P; i++) {
          const p = positions[i];
          posResidues[i] = formatted[p] ?? 'X';
          const flatIdx = nonSpecialPosToResIdx.get(p);
          posIds[i] = flatIdx !== undefined ? allResidueIds[flatIdx] : `P${p}`;
          let rowSum = 0;
          const off = i * 20;
          for (let j = 0; j < 20; j++) rowSum += canonicalLlr[off + j];
          meanPerPosition[i] = rowSum / 20;
          lpSum += wtLogProbs[i];
        }
        const meanLp = P > 0 ? lpSum / P : 0;
        candidateScore = meanLp;

        const mutations: MutationMatrixArtifact = {
          kind: 'MutationMatrix',
          id: `ablang2-llr-${variant}-${precision}-${runHash}`,
          label: `${variant === 'tcrlang-paired' ? 'TCRLang' : 'AbLang2'} LLR (${precision.toUpperCase()})`,
          sourceModelId: 'ablang2',
          ...(structure ? { parentStructureId: structure.id } : {}),
          metric: 'llr-fitness',
          unit: 'LLR',
          direction: 'higher-is-better',
          residues: posResidues.join(''),
          residueIds: posIds,
          alphabet: CANONICAL_AA_ALPHABET,
          values: canonicalLlr,
          meanPerPosition,
          provenance,
        };
        outputs.mutations = mutations;
        transferList.push(mutations.values, meanPerPosition);

        let minV = Infinity;
        let maxV = -Infinity;
        for (let i = 0; i < P; i++) {
          if (wtLogProbs[i] < minV) minV = wtLogProbs[i];
          if (wtLogProbs[i] > maxV) maxV = wtLogProbs[i];
        }
        const track: ResidueTrackArtifact = {
          kind: 'ResidueTrack',
          id: `ablang2-track-${variant}-${mode}-${runHash}`,
          label: `${variant === 'tcrlang-paired' ? 'TCRLang' : 'AbLang2'} WT Log-Prob`,
          sourceModelId: 'ablang2',
          ...(structure ? { parentStructureId: structure.id } : {}),
          quantity: 'wt-log-prob',
          unit: 'nats',
          residues: posResidues.join(''),
          residueIds: posIds,
          values: wtLogProbs,
          summary: {
            mean: meanLp,
            min: Number.isFinite(minV) ? minV : 0,
            max: Number.isFinite(maxV) ? maxV : 0,
            pseudoPerplexity: Math.exp(-meanLp),
          },
          provenance,
        };
        outputs.track = track;
        transferList.push(track.values);
        trackValuesForPaint = meanPerPosition;
      } else if (mode === 'confidence' || mode === 'pll') {
        const positions: Int32Array = res.positions;
        const lp = new Float32Array(res.positionLogProbs);
        const P = positions.length;
        const posResidues: string[] = new Array(P);
        const posIds: string[] = new Array(P);
        let minV = Infinity;
        let maxV = -Infinity;
        let sum = 0;
        for (let i = 0; i < P; i++) {
          const p = positions[i];
          posResidues[i] = formatted[p] ?? 'X';
          const flatIdx = nonSpecialPosToResIdx.get(p);
          posIds[i] = flatIdx !== undefined ? allResidueIds[flatIdx] : `P${p}`;
          sum += lp[i];
          if (lp[i] < minV) minV = lp[i];
          if (lp[i] > maxV) maxV = lp[i];
        }
        const mean = P > 0 ? sum / P : 0;
        const ppl = mode === 'pll' ? Number(res.pseudoPerplexity) : Number(res.perplexity);
        candidateScore = mode === 'pll' ? Number(res.pseudoLogLikelihood) : Number(res.confidence);

        const track: ResidueTrackArtifact = {
          kind: 'ResidueTrack',
          id: `ablang2-track-${variant}-${mode}-${runHash}`,
          label: `${variant === 'tcrlang-paired' ? 'TCRLang' : 'AbLang2'} ${mode === 'pll' ? 'PLL' : 'Confidence'} (PPL=${ppl.toFixed(2)})`,
          sourceModelId: 'ablang2',
          ...(structure ? { parentStructureId: structure.id } : {}),
          quantity: mode === 'pll' ? 'pseudo-log-likelihood' : 'confidence-log-prob',
          unit: 'nats',
          residues: posResidues.join(''),
          residueIds: posIds,
          values: lp,
          summary: {
            mean,
            min: Number.isFinite(minV) ? minV : 0,
            max: Number.isFinite(maxV) ? maxV : 0,
            pseudoPerplexity: ppl,
          },
          provenance,
        };
        outputs.track = track;
        transferList.push(track.values);
        trackValuesForPaint = lp;
      } else if (mode === 'restore') {
        const restoredFormatted = String(res.restored ?? '').replace(/[<>]/g, '');
        const restoredParts = restoredFormatted.split('|').filter(Boolean);
        candidateSeq = restoredParts.join(':');
      } else if (mode === 'seqcoding' || mode === 'rescoding') {
        const dim = Number(model.config?.d_model ?? 480);
        let pooled: Float32Array;
        let perResidue: Float32Array | undefined;
        if (mode === 'seqcoding') {
          pooled = new Float32Array(res.embedding);
        } else {
          const hs: Float32Array = res.hiddenStates;
          const rows = Math.floor(hs.length / dim);
          pooled = new Float32Array(dim);
          for (let r = 0; r < rows; r++) {
            const off = r * dim;
            for (let d = 0; d < dim; d++) pooled[d] += hs[off + d];
          }
          if (rows > 0) {
            for (let d = 0; d < dim; d++) pooled[d] /= rows;
          }
          perResidue = new Float32Array(hs);
        }
        const emb: SequenceEmbeddingArtifact = {
          kind: 'SequenceEmbedding',
          id: `ablang2-emb-${variant}-${mode}-${runHash}`,
          label: `${variant === 'tcrlang-paired' ? 'TCRLang' : 'AbLang2'} ${mode === 'rescoding' ? 'Per-Residue' : 'Pooled'} (${dim}-d)`,
          sourceModelId: 'ablang2',
          ...(structure ? { parentStructureId: structure.id } : {}),
          sequenceId: label,
          sequence: allResidueChars.join(''),
          dim,
          pooled,
          ...(perResidue ? { perResidue } : {}),
          provenance,
        };
        outputs.embedding = emb;
        transferList.push(emb.pooled, ...(emb.perResidue ? [emb.perResidue] : []));
      }

      const candidate: SequenceCandidate = {
        id: mode === 'restore' ? `${label}-restored` : label,
        sequence: candidateSeq,
        score: candidateScore !== undefined && Number.isFinite(candidateScore) ? candidateScore : null,
        globalScore:
          candidateScore !== undefined && Number.isFinite(candidateScore) ? candidateScore : null,
        sourceModelId: 'ablang2',
        ...(structure ? { sourceStructureId: structure.id } : {}),
      };
      const sequencesOut: SequenceSet = {
        kind: 'SequenceSet',
        id: `ablang2-seq-${variant}-${mode}-${runHash}`,
        parentStructureId: structure?.id ?? seqSet?.parentStructureId ?? 'none',
        sourceModelId: 'ablang2',
        ...(structure ? { sourceStructureId: structure.id } : {}),
        candidates: [candidate],
        provenance,
      };
      outputs.sequences = sequencesOut;

      if (structure && trackValuesForPaint && trackValuesForPaint.length > 0) {
        const structText = (structure.cifText || structure.pdbText || '').trim();
        const srs =
          structure.sourceResidues && structure.sourceResidues.length > 0
            ? structure.sourceResidues
            : parseStructureText(structText).sourceResidues;
        const bfactors = new Float32Array(srs.length).fill(Number.NaN);
        const nCopy = Math.min(bfactors.length, trackValuesForPaint.length);
        for (let i = 0; i < nCopy; i++) {
          bfactors[i] = trackValuesForPaint[i];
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
          id: `ablang2-struct-${structure.id}-${mode}-${runHash}`,
          label: `${structure.label} (AbLang2 ${mode})`,
          parentStructureId: structure.id,
          caCoords: caCoordsCopy,
          backbone4Coords: backbone4Copy,
          ...(obsMaskCopy ? { observedBackboneMask: obsMaskCopy } : {}),
          pdbText: paintedPdb,
          ...(paintedCif !== undefined ? { cifText: paintedCif } : {}),
          bfactorSemantics: 'llr-fitness',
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

      ctx.progress('done', 1, `${variant} (${mode}) complete.`);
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
