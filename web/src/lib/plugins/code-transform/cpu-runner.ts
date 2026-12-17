// CPU execution orchestrator for `code-transform`.
// Runs user scripts exclusively inside an isolated QuickJS-WASM SandboxHost worker,
// projecting only allow-listed input fields and constructing fresh validated artifacts.

import type { CanonicalArtifact, WorkflowNode } from '$lib/engine/types';
import { BIO_LIB_VERSION } from '$lib/sandbox/bio-lib.source';
import { buildSandboxInputProjection } from '$lib/sandbox/input-projection';
import { SANDBOX_LIMITS } from '$lib/sandbox/limits';
import {
  parseSandboxJsonSafe,
  validateSandboxOutput,
} from '$lib/sandbox/output-validation';
import { computeScriptSha256 } from '$lib/sandbox/trust-store';
import {
  QUICKJS_RUNTIME_ID,
  QUICKJS_RUNTIME_PACKAGE,
  type CodeTransformMode,
  type SandboxHost,
  type SandboxRuntimeId,
} from '$lib/sandbox/types';

export type SandboxHostFactory = () => Promise<SandboxHost> | SandboxHost;

let customHostFactory: SandboxHostFactory | null = null;
let defaultBrowserHostPromise: Promise<SandboxHost> | null = null;

/**
 * Override the SandboxHost factory (used by Vitest / Node CLI tools to inject NodeSandboxHost
 * without pulling `node:worker_threads` into browser bundles). Pass `null` to restore default.
 */
export function setSandboxHostFactory(factory: SandboxHostFactory | null): void {
  customHostFactory = factory;
}

async function resolveSandboxHost(): Promise<SandboxHost> {
  if (customHostFactory) {
    return await customHostFactory();
  }
  if (!defaultBrowserHostPromise) {
    defaultBrowserHostPromise = import('$lib/sandbox/browser-host').then((m) =>
      m.createBrowserSandboxHost(),
    );
  }
  return await defaultBrowserHostPromise;
}

export function resolveCodeTransformMode(params: Record<string, unknown>): CodeTransformMode {
  const raw = typeof params.mode === 'string' ? params.mode.trim() : '';
  if (!raw) return 'filter-sequences';
  switch (raw) {
    case 'filter-sequences':
    case 'transform-sequences':
    case 'filter-folds':
    case 'filter-metrics':
    case 'score-residues':
    case 'assay':
      return raw;
    default:
      throw new Error(`Unsupported code-transform mode "${raw}".`);
  }
}

export function resolveCodeTransformRuntime(params: Record<string, unknown>): SandboxRuntimeId {
  const raw = typeof params.runtime === 'string' ? params.runtime.trim() : '';
  if (!raw || raw === 'quickjs-v1') return QUICKJS_RUNTIME_ID;
  throw new Error(`Unsupported code-transform runtime "${raw}".`);
}

export function computeCodeTransformVersion(params: Record<string, unknown>): string {
  const runtime = resolveCodeTransformRuntime(params);
  return `${runtime}|${QUICKJS_RUNTIME_PACKAGE}|${BIO_LIB_VERSION}`;
}

export async function runCodeTransformCpu(
  node: WorkflowNode,
  inputs: Record<string, CanonicalArtifact>,
  opts?: {
    abortSignal?: AbortSignal;
    onProgress?: (ev: { status: 'running'; progress: number; detail: string }) => void;
  },
): Promise<Record<string, CanonicalArtifact>> {
  const params = node.params ?? {};
  const mode = resolveCodeTransformMode(params);
  const runtime = resolveCodeTransformRuntime(params);
  const code = typeof params.code === 'string' ? params.code : '';
  const seedRaw = Number(params.seed ?? 0);
  const seed = Number.isFinite(seedRaw) ? (Math.floor(seedRaw) >>> 0) : 0;
  const trackLabel = typeof params.trackLabel === 'string' ? params.trackLabel : undefined;

  if (!code.trim()) {
    throw new Error('Code Transform script is empty.');
  }

  const scriptSha256 = computeScriptSha256(code);

  opts?.onProgress?.({
    status: 'running',
    progress: 0.15,
    detail: `Projecting input for ${mode}...`,
  });

  // 1. Build allow-listed JSON projection of ONLY the active mode's required input port
  const projected = buildSandboxInputProjection(mode, inputs, SANDBOX_LIMITS.maxInputJsonBytes);

  opts?.onProgress?.({
    status: 'running',
    progress: 0.35,
    detail: `Running ${runtime} sandbox...`,
  });

  // 2. Run inside isolated QuickJS-WASM SandboxHost worker
  const host = await resolveSandboxHost();
  const res = await host.run(
    {
      runtime,
      code,
      inputJson: projected.inputJson,
      seed,
      limits: SANDBOX_LIMITS,
    },
    opts?.abortSignal,
  );

  if (!res.ok) {
    const loc = res.line !== undefined ? ` (line ${res.line})` : '';
    throw new Error(`[${res.code}]${loc} ${res.message}`);
  }

  opts?.onProgress?.({
    status: 'running',
    progress: 0.85,
    detail: 'Validating sandbox output...',
  });

  // 3. Bounded prototype-safe JSON parse + strict per-mode fresh artifact construction
  const parsed = parseSandboxJsonSafe(res.outputJson, SANDBOX_LIMITS.maxOutputJsonBytes);
  return validateSandboxOutput(mode, parsed, inputs, {
    nodeId: node.id,
    scriptSha256,
    runtime,
    runtimePackage: QUICKJS_RUNTIME_PACKAGE,
    helperLib: BIO_LIB_VERSION,
    inputSha256: projected.inputSha256,
    seed,
    fuelUsed: res.fuelUsed,
    ...(res.logs.length > 0 ? { logs: res.logs } : {}),
    ...(trackLabel ? { trackLabel } : {}),
    ...(projected.structureMeta ? { structureMeta: projected.structureMeta } : {}),
  });
}
