import { loadWeights, checkAbort } from "../shared/loader.js";
import { createPredictor } from "../shared/graph.js";
import { GPUOps } from "./ops.js";
import { geluTable } from "./shaders.js";
export function assertHardware(adapter) {
  if (!adapter) throw new Error("Hardware WebGPU adapter is required");
  const info = adapter.info ?? adapter.adapterInfo ?? {};
  if (
    adapter.isFallbackAdapter ||
    info.isFallbackAdapter ||
    /swiftshader|llvmpipe|lavapipe|software|\bwarp\b|basic render/i.test(
      [info.vendor, info.architecture, info.device, info.description].join(" "),
    )
  )
    throw new Error("Software WebGPU adapters are not supported");
  return info;
}
// baseUrl is one model variant, e.g. ".../weights/stabddg" (binding) or
// ".../weights/stability_finetuned" (monomer stability); precision picks the
// fp32 / fp16 / int8 bundle below it. Weights stay on the GPU in the bundle
// encoding. `device` is an existing hardware GPUDevice to share (it is left
// alive by destroy()); `useF16` reads fp16 weights as f16 when the device has
// the shader-f16 feature instead of unpacking them from u32.
export async function createStabDdgEngine(options = {}) {
  const { baseUrl, precision = "fp32", variant, cache = "none", signal, onProgress, read } = options;
  checkAbort(signal);
  let device = options.device;
  const ownsDevice = !device;
  let info;
  if (!device) {
    if (!globalThis.navigator?.gpu)
      throw new Error("Hardware WebGPU is unavailable");
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    info = assertHardware(adapter);
    device = await adapter.requestDevice({
      requiredFeatures:
        options.useF16 && adapter.features.has("shader-f16") ? ["shader-f16"] : [],
      requiredLimits: {
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      },
    });
  } else info = assertHardware(device);
  const owned = new Map(),
    pipelines = new Map(),
    zeros = new Map(),
    STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  let destroyed = false,
    busy = false,
    lost = null;
  device.lost.then((reason) => {
    lost = reason.message || reason.reason || "unknown";
  });
  const engine = {
    device,
    w: {},
    gelu: null,
    // The all-zero uniform of webgpu/shaders.js (never written: buffers start zeroed).
    opaque: null,
    live: new Set(),
    useF16: !!options.useF16 && device.features.has("shader-f16"),
    ensureAlive() {
      if (destroyed) throw new Error("Engine is destroyed");
      if (lost) throw new Error(`WebGPU device lost: ${lost}`);
    },
    // Every buffer is admitted against the device limits before it is created
    // or bound.
    admit(size, storage = true) {
      if (
        !Number.isSafeInteger(size) ||
        size < 4 ||
        size > device.limits.maxBufferSize ||
        (storage && size > device.limits.maxStorageBufferBindingSize)
      )
        throw new Error(
          `WebGPU buffer admission failed: ${size} bytes exceeds ${storage ? "maxStorageBufferBindingSize / " : ""}maxBufferSize (${device.limits.maxStorageBufferBindingSize} / ${device.limits.maxBufferSize})`,
        );
    },
    buffer(size, usage, type) {
      engine.admit(size, !!(usage & GPUBufferUsage.STORAGE));
      const b = device.createBuffer({ size: Math.ceil(size / 4) * 4, usage });
      owned.set(b, { size: b.size, type });
      return b;
    },
    release(b) {
      if (owned.has(b)) {
        b.destroy();
        owned.delete(b);
      }
    },
    resident(data) {
      const size = Math.ceil(data.byteLength / 4) * 4,
        buffer = engine.buffer(size, STORAGE, "resident");
      let bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
      if (size !== data.byteLength) {
        bytes = new Uint8Array(size);
        bytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      }
      device.queue.writeBuffer(buffer, 0, bytes);
      return { buffer, size };
    },
    // All-zero stand-in for a missing bias.
    zero(n) {
      if (!zeros.has(n))
        zeros.set(n, { buffer: engine.buffer(n * 4, STORAGE, "resident"), size: n * 4 });
      return zeros.get(n);
    },
    pipeline(code) {
      if (!pipelines.has(code)) {
        const module = device.createShaderModule({ code }),
          entries = [
            ...code.matchAll(/@binding\((\d+)\) var<(storage,read_write|storage,read|uniform)>/g),
          ].map((m) => ({
            binding: Number(m[1]),
            visibility: GPUShaderStage.COMPUTE,
            buffer: { type: { "storage,read": "read-only-storage", "storage,read_write": "storage", uniform: "uniform" }[m[2]] },
          })),
          layout = device.createPipelineLayout({
            bindGroupLayouts: [device.createBindGroupLayout({ entries })],
          });
        pipelines.set(
          code,
          device.createComputePipeline({
            layout,
            compute: { module, entryPoint: "main" },
          }),
        );
      }
      return pipelines.get(code);
    },
  };
  function cleanup() {
    for (const ops of [...engine.live]) ops.dispose();
    for (const b of [...owned.keys()]) engine.release(b);
    pipelines.clear();
    zeros.clear();
    engine.w = {};
    engine.gelu = null;
    engine.opaque = null;
    if (ownsDevice) device.destroy();
  }
  // Uncaptured GPU errors of the enclosed work, as one Error (or null).
  async function scoped(work) {
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    let failure = null;
    try {
      await work();
    } catch (error) {
      failure = error;
    }
    let gpu = null;
    try {
      const validation = await device.popErrorScope(),
        memory = await device.popErrorScope();
      if (validation || memory)
        gpu = new Error(
          `WebGPU ${validation ? "validation" : "out-of-memory"} error: ${(validation ?? memory).message}`,
        );
    } catch {
      /* the device is gone; `failure` or ensureAlive() reports it */
    }
    return { failure, gpu };
  }
  let manifest;
  {
    const { failure, gpu } = await scoped(async () => {
      const weights = await loadWeights({ baseUrl, precision, variant, cache, signal, onProgress, read });
      checkAbort(signal);
      manifest = weights.manifest;
      for (const [name, t] of Object.entries(weights.tensors)) {
        const record = { ...engine.resident(t.bytes), shape: t.shape, dtype: t.dtype };
        if (t.scale) record.scale = engine.resident(t.scale);
        engine.w[name] = record;
      }
      engine.gelu = engine.resident(geluTable());
      engine.opaque = { buffer: engine.buffer(16, GPUBufferUsage.UNIFORM, "resident"), size: 16 };
    });
    if (failure || gpu) {
      destroyed = true;
      cleanup();
      throw failure ?? gpu;
    }
  }
  const predictor = createPredictor((runOptions) => {
    const ops = new GPUOps(engine, runOptions);
    engine.live.add(ops);
    return ops;
  });
  // One prediction at a time: the buffer pool and the error scopes are per run.
  const exclusive = (predict) => async (structureText, runOptions = {}) => {
    engine.ensureAlive();
    if (busy) throw new Error("Inference already in progress");
    checkAbort(runOptions.signal);
    busy = true;
    let result;
    try {
      const { failure, gpu } = await scoped(async () => {
        try {
          result = await predict(structureText, runOptions);
        } finally {
          // Normal return, thrown error or cancellation: no buffer outlives the run.
          for (const ops of [...engine.live]) ops.dispose();
        }
      });
      // A GPU error invalidates the numbers even when the run "completed".
      // (cancellation drops pending passes, so it is reported as itself).
      if (failure && runOptions.signal?.aborted) throw failure;
      if (gpu) throw gpu;
      if (failure) throw failure;
    } finally {
      busy = false;
    }
    return result;
  };
  return {
    backend: "webgpu",
    manifest,
    precision: manifest.precision,
    variant: manifest.variant,
    useF16: engine.useF16,
    device,
    adapterInfo: {
      vendor: info.vendor ?? "",
      architecture: info.architecture ?? "",
      device: info.device ?? "",
      description: info.description ?? "",
    },
    predictBinding: exclusive(predictor.predictBinding),
    predictStability: exclusive(predictor.predictStability),
    // Backend operations for shared/graph.js, for kernel-level tests and tools.
    // The caller owns the returned GPUOps and must dispose() it.
    createOps(runOptions = {}) {
      engine.ensureAlive();
      const ops = new GPUOps(engine, runOptions);
      engine.live.add(ops);
      return ops;
    },
    memoryUsage() {
      let residentBytes = 0,
        transientBytes = 0,
        residentBuffers = 0,
        transientBuffers = 0;
      for (const { size, type } of owned.values()) {
        if (type === "resident") {
          residentBytes += size;
          residentBuffers++;
        } else {
          transientBytes += size;
          transientBuffers++;
        }
      }
      return {
        residentBytes,
        residentBuffers,
        transientBytes,
        transientBuffers,
        totalBytes: residentBytes + transientBytes,
      };
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      cleanup();
    },
  };
}
