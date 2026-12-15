// Pure-TypeScript host CUDA kernel-swap helpers for `localfold.worker.ts`.
// Active ONLY when running inside `server/selfhost-server.mjs`'s loopback `/runner` with
// `DENOVO_CUDA_BIN_DIR` configured; completely absent/no-op in public browser builds.

import { parsePdbBackbone } from '$lib/protein-ops/pdb';
import type { HostKernelDescriptor } from '$lib/kernel/worker-harness';

export interface HostCudaRoutingInput {
  hostKernel?: HostKernelDescriptor;
  modelKey: string;
  isAf2Mono: boolean;
  isAf2Multi: boolean;
  isEsmfold2: boolean;
  hasTemplate: boolean;
  hasHoloContext: boolean;
  hasMultiChainTarget: boolean;
}

/**
 * Static v1 routing rule (no silent runtime fallback):
 * - hostKernel must be present and explicitly allowlist `modelKey`
 * - AF2 monomer/multimer: no structural template, and no multi-chain AF2 monomer
 * - ESMFold2: protein-only (no DNA/RNA/ligands)
 */
export function shouldUseHostCudaKernel(input: HostCudaRoutingInput): boolean {
  const hk = input.hostKernel;
  if (!hk || typeof hk.endpoint !== 'string' || !hk.endpoint || typeof hk.secret !== 'string' || !hk.secret) {
    return false;
  }
  if (!Array.isArray(hk.models) || !hk.models.includes(input.modelKey)) {
    return false;
  }
  if (input.isAf2Mono || input.isAf2Multi) {
    if (input.hasTemplate) return false;
    if (input.isAf2Mono && input.hasMultiChainTarget) return false;
    return true;
  }
  if (input.isEsmfold2) {
    return !input.hasHoloContext;
  }
  return false;
}

export interface HostCudaFoldRequest {
  modelKey: string;
  chainSeqs: string[];
  chainIds: string[];
  seed: number;
  // AF2 options
  recycles?: number;
  maxMsaSequences?: number;
  maxExtraSequences?: number;
  maskFraction?: number;
  tolerance?: number;
  a3m?: string;
  // ESMFold2 options
  steps?: number;
}

export interface HostCudaFoldResponse {
  pdbText: string;
  caCoords: Float32Array;
  plddt: Float32Array;
  meanPlddt: number;
  pae?: Float32Array;
  ptm: number | null;
  iptm: number | null;
  chainPtm?: number[];
  chainIptm?: number[];
  chainPairIptm?: number[][];
  chainIds: string[];
  resNums: number[];
  recyclesRun?: number;
  earlyStopped?: boolean;
  diffusionStepsRun?: number;
  elapsedMs: number;
}

export function decodeBase64Float32(b64: string, expectedLength: number): Float32Array {
  let bytes: Uint8Array;
  if (typeof atob === 'function') {
    const bin = atob(b64);
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
  } else {
    const buf = Buffer.from(b64, 'base64');
    bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  if (bytes.byteLength !== expectedLength * 4) {
    throw new Error(
      `CUDA PAE payload byte length mismatch: got ${bytes.byteLength} bytes, expected ${expectedLength * 4}.`,
    );
  }
  // Copy into a properly aligned buffer for Float32Array safety
  const aligned = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(aligned).set(bytes);
  return new Float32Array(aligned);
}

/**
 * Invoke the self-hosted loopback `/api/internal/cuda-fold` kernel endpoint and strictly validate
 * PDB residue count, chain structure, pLDDT finiteness, and PAE dimensions.
 */
export async function invokeHostCudaFold(
  hostKernel: HostKernelDescriptor,
  req: HostCudaFoldRequest,
  signal: AbortSignal,
  fetchImpl: typeof fetch = fetch,
): Promise<HostCudaFoldResponse> {
  const expectedSeq = req.chainSeqs.join('');
  const expectedLen = expectedSeq.length;

  const res = await fetchImpl(hostKernel.endpoint, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Denovo-Internal-Secret': hostKernel.secret,
    },
    body: JSON.stringify(req),
    signal,
  });

  const data = (await res.json().catch(() => null)) as Record<string, unknown> | null;
  if (!res.ok || !data || data.ok !== true) {
    const msg =
      typeof data?.error === 'string' && data.error.trim()
        ? data.error.trim()
        : `CUDA kernel HTTP ${res.status}`;
    throw new Error(msg);
  }

  const pdbText = typeof data.pdbText === 'string' ? data.pdbText : '';
  if (!pdbText) {
    throw new Error(`CUDA kernel returned empty PDB for ${req.modelKey}.`);
  }

  const parsed = parsePdbBackbone(pdbText);
  if (parsed.nResidues !== expectedLen) {
    throw new Error(
      `CUDA kernel PDB residue count mismatch for ${req.modelKey}: got ${parsed.nResidues} CA atoms, expected ${expectedLen}.`,
    );
  }
  if (parsed.diagnostics.chainCount !== req.chainSeqs.length) {
    throw new Error(
      `CUDA kernel PDB chain count mismatch for ${req.modelKey}: got ${parsed.diagnostics.chainCount}, expected ${req.chainSeqs.length}.`,
    );
  }

  const rawPlddt = data.plddt;
  if (!Array.isArray(rawPlddt) || rawPlddt.length !== expectedLen) {
    throw new Error(
      `CUDA kernel pLDDT length mismatch for ${req.modelKey}: got ${Array.isArray(rawPlddt) ? rawPlddt.length : 0}, expected ${expectedLen}.`,
    );
  }
  const plddt = new Float32Array(expectedLen);
  let sumPlddt = 0;
  for (let i = 0; i < expectedLen; i++) {
    const v = Number(rawPlddt[i]);
    if (!Number.isFinite(v)) {
      throw new Error(`Nonfinite pLDDT at residue ${i + 1} from CUDA ${req.modelKey}.`);
    }
    plddt[i] = v;
    sumPlddt += v;
  }
  const meanPlddt = expectedLen > 0 ? sumPlddt / expectedLen : 0;

  let pae: Float32Array | undefined;
  if (typeof data.paeBase64 === 'string' && data.paeBase64.length > 0) {
    pae = decodeBase64Float32(data.paeBase64, expectedLen * expectedLen);
    for (let i = 0; i < pae.length; i++) {
      if (!Number.isFinite(pae[i])) {
        throw new Error(`Nonfinite PAE value from CUDA ${req.modelKey}.`);
      }
    }
  }

  const ptm = typeof data.ptm === 'number' && Number.isFinite(data.ptm) ? data.ptm : null;
  const iptm = typeof data.iptm === 'number' && Number.isFinite(data.iptm) ? data.iptm : null;
  const chainPtm = Array.isArray(data.chainPtm) ? (data.chainPtm as number[]) : undefined;
  const chainIptm = Array.isArray(data.chainIptm) ? (data.chainIptm as number[]) : undefined;
  const chainPairIptm = Array.isArray(data.chainPairIptm)
    ? (data.chainPairIptm as number[][])
    : undefined;
  const recyclesRun =
    typeof data.recyclesRun === 'number' && Number.isFinite(data.recyclesRun)
      ? Math.round(data.recyclesRun)
      : undefined;
  const earlyStopped = typeof data.earlyStopped === 'boolean' ? data.earlyStopped : undefined;
  const diffusionStepsRun =
    typeof data.diffusionStepsRun === 'number' && Number.isFinite(data.diffusionStepsRun)
      ? Math.round(data.diffusionStepsRun)
      : undefined;
  const elapsedMs =
    typeof data.elapsedMs === 'number' && Number.isFinite(data.elapsedMs) ? data.elapsedMs : 0;

  return {
    pdbText,
    caCoords: parsed.caCoords,
    plddt,
    meanPlddt,
    ...(pae ? { pae } : {}),
    ptm,
    iptm,
    ...(chainPtm ? { chainPtm } : {}),
    ...(chainIptm ? { chainIptm } : {}),
    ...(chainPairIptm ? { chainPairIptm } : {}),
    chainIds: parsed.chainIds,
    resNums: parsed.resNums,
    ...(recyclesRun !== undefined ? { recyclesRun } : {}),
    ...(earlyStopped !== undefined ? { earlyStopped } : {}),
    ...(diffusionStepsRun !== undefined ? { diffusionStepsRun } : {}),
    elapsedMs,
  };
}

/** Convert cf-af2 / cf-ef2 summary arrays into the 0-indexed Record maps expected by normalizeLocalFoldChainScores. */
export function toLocalFoldChainScoreInput(res: HostCudaFoldResponse): {
  ptm: number | null;
  iptm: number | null;
  chainPtm?: Record<string, number>;
  chainIptm?: Record<string, number>;
  chainPairIptm?: Record<string, number>;
} {
  let chainPtm: Record<string, number> | undefined;
  if (Array.isArray(res.chainPtm) && res.chainPtm.length > 0) {
    chainPtm = {};
    for (let i = 0; i < res.chainPtm.length; i++) {
      const v = Number(res.chainPtm[i]);
      if (Number.isFinite(v)) chainPtm[String(i)] = v;
    }
  }
  let chainIptm: Record<string, number> | undefined;
  if (Array.isArray(res.chainIptm) && res.chainIptm.length > 0) {
    chainIptm = {};
    for (let i = 0; i < res.chainIptm.length; i++) {
      const v = Number(res.chainIptm[i]);
      if (Number.isFinite(v)) chainIptm[String(i)] = v;
    }
  }
  let chainPairIptm: Record<string, number> | undefined;
  if (Array.isArray(res.chainPairIptm) && res.chainPairIptm.length > 0) {
    chainPairIptm = {};
    for (let i = 0; i < res.chainPairIptm.length; i++) {
      const row = res.chainPairIptm[i];
      if (!Array.isArray(row)) continue;
      for (let j = 0; j < row.length; j++) {
        const v = Number(row[j]);
        if (Number.isFinite(v)) chainPairIptm[`${i}|${j}`] = v;
      }
    }
  }
  return {
    ptm: res.ptm,
    iptm: res.iptm,
    ...(chainPtm ? { chainPtm } : {}),
    ...(chainIptm ? { chainIptm } : {}),
    ...(chainPairIptm ? { chainPairIptm } : {}),
  };
}
