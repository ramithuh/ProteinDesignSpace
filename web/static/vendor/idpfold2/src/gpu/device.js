// WebGPU device acquisition and the per-device context shared by both models.

import { BufferTracker } from './buffers.js';
import { PipelineCache } from './pipeline-cache.js';

/** WGSL language feature that provides unpack4xI8 for the packed INT8 weights. */
export const PACKED_4X8 = 'packed_4x8_integer_dot_product';

const GIB = 1024 ** 3;

/**
 * Requests a device and returns the context every GPU module takes:
 *
 *   { adapter, device, info, isFallbackAdapter, wgslFeatures, hasPacked4x8, unpack, limits,
 *     buffers (BufferTracker), pipelines (PipelineCache), lost (Promise), destroy() }
 *
 * options.unpack forces the INT8 decode path ('builtin' or 'shift'); by default the builtin is
 * used when the WGSL feature is present.
 */
export async function createGpu({ unpack = null } = {}) {
  if (!globalThis.navigator?.gpu) throw new Error('WebGPU is not available (navigator.gpu is missing)');
  const adapter =
    (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
    (await navigator.gpu.requestAdapter());
  if (!adapter) throw new Error('WebGPU adapter unavailable');

  // The defaults are enough for every weight buffer; long sequences only need larger activations.
  const requiredLimits = {
    maxBufferSize: Math.min(adapter.limits.maxBufferSize, 2 * GIB),
    maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, GIB),
  };
  const device = await adapter.requestDevice({ requiredLimits });

  const raw = adapter.info ?? (await adapter.requestAdapterInfo?.()) ?? {};
  const info = {
    vendor: raw.vendor ?? '',
    architecture: raw.architecture ?? '',
    device: raw.device ?? '',
    description: raw.description ?? '',
  };
  const isFallbackAdapter = raw.isFallbackAdapter ?? adapter.isFallbackAdapter ?? null;
  const wgslFeatures = [...(navigator.gpu.wgslLanguageFeatures ?? [])].sort();
  const hasPacked4x8 = wgslFeatures.includes(PACKED_4X8);
  if (unpack !== null && unpack !== 'builtin' && unpack !== 'shift') throw new Error(`createGpu: unknown unpack mode '${unpack}'`);
  if (unpack === 'builtin' && !hasPacked4x8) throw new Error(`createGpu: ${PACKED_4X8} is not supported here`);

  const gpu = {
    adapter,
    device,
    info,
    isFallbackAdapter,
    wgslFeatures,
    hasPacked4x8,
    unpack: unpack ?? (hasPacked4x8 ? 'builtin' : 'shift'),
    limits: {
      maxBufferSize: device.limits.maxBufferSize,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
      maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
      adapterMaxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      adapterMaxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
    },
    buffers: new BufferTracker(device),
    pipelines: new PipelineCache(device),
    lost: device.lost,
    destroy() {
      gpu.pipelines.clear();
      device.destroy();
    },
  };
  return gpu;
}

/** Resolves once everything submitted so far has finished executing. */
export function workDone(gpu) {
  return gpu.device.queue.onSubmittedWorkDone();
}
