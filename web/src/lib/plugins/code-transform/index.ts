// Layer 3 Native ModelPlugin — code-transform (Sandboxed QuickJS-WASM Script Block)

import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { PROTEIN_DOMAIN_ID } from '$lib/domains/protein-biopolymer';
import type { ArtifactEnvelope, KernelAdapterManifest, ModelPlugin } from '$lib/kernel';
import type { CanonicalArtifact, WorkflowNode } from '$lib/engine/types';
import { SANDBOX_LIMITS } from '$lib/sandbox/limits';
import { computeScriptSha256 } from '$lib/sandbox/trust-store';
import {
  computeCodeTransformVersion,
  resolveCodeTransformMode,
  runCodeTransformCpu,
  setSandboxHostFactory,
} from './cpu-runner';

export { runCodeTransformCpu, setSandboxHostFactory, computeCodeTransformVersion };

const ALLOWED_PARAM_KEYS = new Set([
  'mode',
  'code',
  'seed',
  'runtime',
  'trackLabel',
  'missingScript',
  'expectedScriptSha256',
]);

const utf8Encoder = new TextEncoder();

function hasLoneSurrogate(str: string): boolean {
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = i + 1 < str.length ? str.charCodeAt(i + 1) : 0;
      if (next < 0xdc00 || next > 0xdfff) return true;
      i++;
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      return true;
    }
  }
  return false;
}

export function sanitizeCodeTransformParamsOnImport(
  rawParams: Record<string, unknown>,
): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(rawParams)) {
    if (!ALLOWED_PARAM_KEYS.has(k)) continue;
    out[k] = v;
  }

  if (out.code !== undefined && out.code !== null && typeof out.code !== 'string') {
    out.code = String(out.code);
  }
  if (typeof out.code === 'string') {
    if (out.code.includes('\0') || hasLoneSurrogate(out.code)) {
      throw new Error('Code Transform script contains illegal NUL bytes or lone UTF-16 surrogates.');
    }
  }

  return out;
}

export const codeTransformPlugin: ModelPlugin = {
  id: 'code-transform',
  domainId: PROTEIN_DOMAIN_ID,
  manifest: ADAPTER_REGISTRY['code-transform'] as unknown as KernelAdapterManifest,
  execution: {
    runtime: 'cpu-ts',
    fallback: { kind: 'none', reason: 'QuickJS-WASM isolated sandbox worker (browser CPU)' },
    vramLeaseMode: 'exclusive',
    computeVersion: (params) => computeCodeTransformVersion(params),
    cacheKeySuffix: (params) => {
      const code = typeof params.code === 'string' ? params.code : '';
      return `:${computeScriptSha256(code)}`;
    },
    executeCpu: async (ctx) => {
      const out = await runCodeTransformCpu(
        ctx.node as unknown as WorkflowNode,
        ctx.inputs as unknown as Record<string, CanonicalArtifact>,
        {
          abortSignal: ctx.abortSignal,
          onProgress: (ev) => ctx.onProgress(ev),
        },
      );
      return out as unknown as Record<string, ArtifactEnvelope>;
    },
  },
  cachePolicy: {},
  share: {
    shortCode: 'ct',
    sanitizeOnImport: sanitizeCodeTransformParamsOnImport,
    prepareForShare: (params, opts) => {
      const next: Record<string, unknown> = { ...params };
      const code = typeof next.code === 'string' ? next.code : '';
      const bytes = utf8Encoder.encode(code).byteLength;
      if (opts.stripLargeUploads && bytes > SANDBOX_LIMITS.maxScriptBytes) {
        const digest = computeScriptSha256(code);
        next.code = '';
        next.missingScript = true;
        next.expectedScriptSha256 = digest;
        return { params: next, stripped: true, uploadDigest: digest };
      }
      if (code.trim()) {
        delete next.missingScript;
        if (
          typeof next.expectedScriptSha256 === 'string' &&
          next.expectedScriptSha256.trim().toLowerCase() === computeScriptSha256(code)
        ) {
          delete next.expectedScriptSha256;
        }
      }
      return { params: next, stripped: false };
    },
  },
  catalog: {
    categoryId: 'score',
    conciseRole: 'Filter, mutate, score, or run multi-input assays with a sandboxed QuickJS-WASM script',
    searchKeywords: [
      'code',
      'script',
      'transform',
      'filter',
      'assay',
      'verdict',
      'bindclaw',
      'custom',
      'quickjs',
      'wasm',
      'js',
    ],
  },
  display: {
    formatCanvasSummary: (params) => {
      const mode = resolveCodeTransformMode(params);
      const code = typeof params.code === 'string' ? params.code : '';
      const lines = code ? code.split(/\r?\n/).length : 0;
      const modeLabel: Record<string, string> = {
        'filter-sequences': 'Filter seqs',
        'transform-sequences': 'Transform seqs',
        'filter-folds': 'Filter folds',
        'filter-metrics': 'Filter metrics',
        'score-residues': 'Score residues',
        assay: 'Assay',
      };
      return `${modeLabel[mode] ?? mode} · ${lines}L`;
    },
    // IMPORTANT: `code`, `mode`, `seed`, `runtime`, `trackLabel` are NEVER display-only!
    displayOnlyParamKeys: [],
  },
  preflight: (ctx) => {
    const mode = resolveCodeTransformMode(ctx.params);
    const upSeqs = ctx.upstreamProfiles.sequences?.itemCount ?? 1;
    const upFolds = ctx.upstreamProfiles.folds?.itemCount ?? 1;
    const upMetrics = ctx.upstreamProfiles.metrics?.itemCount ?? 1;
    const outputCardinality: Record<string, number> =
      mode === 'filter-sequences' || mode === 'transform-sequences'
        ? { sequences: upSeqs }
        : mode === 'filter-folds'
          ? { folds: upFolds }
          : mode === 'filter-metrics'
            ? { metrics: upMetrics }
            : mode === 'assay'
              ? { table: 1 }
              : { track: 1 };
    return {
      estimatedVramMB: 0,
      estimatedDownloadMB: 0,
      workItems: 1,
      outputCardinality,
      stageBreakdown: { score: 1 },
    };
  },
};
