/**
 * Pure-WGSL WebGPU engine for the ADMET-AI Chemprop v2 D-MPNN ensemble.
 *
 * All neural arithmetic -- the `W_i` / `W_h` / `W_o` projections, the directed
 * edge-to-edge message aggregation, atom-to-graph pooling, both FFN layers, the
 * activations, the sigmoid / output-transform and the ensemble average -- runs
 * as compute shaders. The CPU only parses SMILES, uploads weights, encodes
 * commands and reads results back.
 *
 * Both batch axes are packed: `B` molecules share one batched graph, and all `K`
 * members of a head run in `workgroup_id.z` of the same dispatch.
 */

import { loadWeights } from "../shared/weights.js";
import { batchMolecules, ATOM_FDIM, BOND_FDIM } from "../shared/featurizer.js";
import { structurePredictions } from "../shared/tasks.js";
import {
  addReluSource, atomInputSource, edgeInputSource, finalizeSource, matmulSource,
  messageSource, poolSource, reluSource, scatterEdgesSource,
} from "./shaders.js";

export async function requestWebGpuDevice({ useF16 = true } = {}) {
  if (!globalThis.navigator?.gpu) {
    throw new Error("WebGPU requires a supported browser and HTTPS or localhost");
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter");
  const info = adapter.info ?? (await adapter.requestAdapterInfo?.());
  if (adapter.isFallbackAdapter || info?.isFallbackAdapter
    || /swiftshader|llvmpipe|lavapipe|software|\bcpu\b/i.test(JSON.stringify(info ?? {}))) {
    throw new Error("Hardware WebGPU is required; software adapter rejected");
  }
  const hasF16 = adapter.features.has("shader-f16");
  const device = await adapter.requestDevice({
    requiredFeatures: useF16 && hasF16 ? ["shader-f16"] : [],
  });
  return { adapter, device, hasF16, info };
}

class Engine {
  constructor(device, { ownsDevice = false, useF16 = true } = {}) {
    this.device = device;
    this.ownsDevice = ownsDevice;
    this.useF16 = useF16 && device.features.has("shader-f16");
    this.weights = {};
    this.buffers = new Set();
    this.temporary = new Set();
    this.pipelines = new Map();
    this.destroyed = false;
    this.busy = false;
    this.lost = null;
    device.lost.then((info) => { this.lost = info.message || "Device lost"; });
    this.zero = this.buffer(new Float32Array(1));
  }

  /**
   * Allocate a storage buffer. A zero-length request still yields the 4-byte
   * minimum, so a single-atom molecule with no bonds binds a valid buffer
   * instead of tripping WebGPU's zero-size validation.
   */
  buffer(dataOrSize, temporary = false) {
    if (this.destroyed) throw new Error("Engine destroyed");
    const data = typeof dataOrSize === "number" ? null : dataOrSize;
    const size = Math.max(4, Math.ceil((data?.byteLength ?? dataOrSize) / 4) * 4);
    if (size > this.device.limits.maxBufferSize
      || size > this.device.limits.maxStorageBufferBindingSize) {
      throw new RangeError(
        `GPU buffer ${size} bytes exceeds maxBufferSize/maxStorageBufferBindingSize`,
      );
    }
    const buffer = this.device.createBuffer({
      size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    if (data) {
      const bytes = new Uint8Array(size);
      bytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      this.device.queue.writeBuffer(buffer, 0, bytes);
    }
    this.buffers.add(buffer);
    if (temporary) this.temporary.add(buffer);
    return buffer;
  }

  memoryUsage() {
    return {
      bufferCount: this.buffers.size,
      transientBuffers: [...this.temporary].filter((b) => this.buffers.has(b)).length,
      residentBytes: [...this.buffers]
        .filter((b) => !this.temporary.has(b))
        .reduce((n, b) => n + b.size, 0),
      transientBytes: [...this.temporary]
        .filter((b) => this.buffers.has(b))
        .reduce((n, b) => n + b.size, 0),
      totalBytes: [...this.buffers].reduce((n, b) => n + b.size, 0),
    };
  }

  upload(name, t) {
    if (this.destroyed) throw new Error("Engine destroyed");
    this.weights[name] = {
      buffer: this.buffer(t.bytes),
      dtype: t.dtype,
      shape: t.shape,
      scales: t.scales ? this.buffer(t.scales) : this.zero,
    };
  }

  async pipeline(code, count) {
    let promise = this.pipelines.get(code);
    if (!promise) {
      promise = (async () => {
        const module = this.device.createShaderModule({ code });
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter((m) => m.type === "error");
        if (errors.length) {
          throw new Error(errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join("\n"));
        }
        const layout = this.device.createBindGroupLayout({
          entries: Array.from({ length: count }, (_, binding) => ({
            binding,
            visibility: GPUShaderStage.COMPUTE,
            buffer: { type: binding === count - 1 ? "storage" : "read-only-storage" },
          })),
        });
        const pipeline = await this.device.createComputePipelineAsync({
          layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
          compute: { module, entryPoint: "main" },
        });
        return { pipeline, layout };
      })();
      this.pipelines.set(code, promise);
    }
    return promise;
  }

  /** Encode one dispatch writing `n` floats into a fresh transient buffer. */
  async dispatch(code, inputs, n, groups) {
    const y = this.buffer(n * 4, true);
    const buffers = [...inputs, y];
    const { pipeline, layout } = await this.pipeline(code, buffers.length);
    const bind = this.device.createBindGroup({
      layout,
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const pass = this.encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(...groups);
    pass.end();
    return y;
  }

  begin() {
    if (this.destroyed) throw new Error("Engine destroyed");
    if (this.lost) throw new Error(this.lost);
    if (this.busy) throw new Error("An inference is already running");
    this.busy = true;
    this.encoder = this.device.createCommandEncoder();
    this.device.pushErrorScope("validation");
  }

  async end() {
    const validation = await this.device.popErrorScope();
    for (const b of this.temporary) {
      b.destroy();
      this.buffers.delete(b);
    }
    this.temporary.clear();
    this.busy = false;
    if (validation) throw new Error(`WebGPU validation: ${validation.message}`);
  }

  /** Copy a set of GPU buffers into one mapped readback buffer. */
  async read(outputs, signal) {
    const size = Object.values(outputs).reduce((a, t) => a + t.n * 4, 0);
    if (size > this.device.limits.maxBufferSize) {
      throw new RangeError("Readback exceeds maxBufferSize; reduce the batch or the traces");
    }
    const readback = this.device.createBuffer({
      size: Math.max(4, size),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.buffers.add(readback);
    this.temporary.add(readback);
    let offset = 0;
    for (const t of Object.values(outputs)) {
      t.offset = offset;
      this.encoder.copyBufferToBuffer(t.buffer, 0, readback, offset, t.n * 4);
      offset += t.n * 4;
    }
    signal?.throwIfAborted();
    this.device.queue.submit([this.encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    try {
      const mapped = readback.getMappedRange();
      const values = {};
      for (const [name, t] of Object.entries(outputs)) {
        values[name] = new Float32Array(mapped.slice(t.offset, t.offset + t.n * 4));
      }
      signal?.throwIfAborted();
      for (const [name, a] of Object.entries(values)) {
        for (const v of a) if (!Number.isFinite(v)) throw new Error(`Nonfinite GPU output in ${name}`);
      }
      return values;
    } finally {
      readback.unmap();
    }
  }

  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const b of this.buffers) b.destroy();
    this.buffers.clear();
    this.temporary.clear();
    this.pipelines.clear();
    this.weights = {};
    if (this.ownsDevice) this.device.destroy();
  }
}

class AdmetAiEngine extends Engine {
  constructor(device, options, manifest) {
    super(device, options);
    this.manifest = manifest;
    this.config = manifest.config;
    this.tasks = manifest.tasks;
    this.precision = manifest.precision;
    this.dV = this.config.d_v;
    this.dE = this.config.d_e;
    this.dH = this.config.d_h;
    this.depth = this.config.depth;
    this.aggNorm = this.config.agg_norm;
    if (this.dV !== ATOM_FDIM || this.dE !== BOND_FDIM) {
      throw new Error(`Bundle featurizer dims ${this.dV}/${this.dE} do not match this build`);
    }
  }

  get nEndpoints() { return this.tasks.length; }

  /** Admission check before any dispatch, so limits fail loudly and early. */
  checkAdmission(graph) {
    const K = Math.max(...this.config.heads.map((h) => h.n_models));
    const bytes = (n) => n * 4;
    const biggest = Math.max(
      bytes(K * graph.numEdges * this.dH),
      bytes(K * graph.numRows * this.dH),
      bytes(graph.numEdges * (this.dV + this.dE)),
    );
    const limit = Math.min(
      this.device.limits.maxBufferSize,
      this.device.limits.maxStorageBufferBindingSize,
    );
    if (biggest > limit) {
      throw new RangeError(
        `Batch needs a ${biggest}-byte buffer, over the device limit of ${limit}; `
        + "split the batch into smaller groups",
      );
    }
  }

  /** Run one head over the batched graph; returns the per-model logits buffer. */
  async runHead(head, graph, gpu, save) {
    const { dV, dE, dH, depth } = this;
    const K = head.n_models;
    const M = graph.numEdges;
    const N = graph.numRows;
    const B = graph.numMolecules;
    const w = (name) => this.weights[`${head.key}.${name}`];
    const opts = { useF16: this.useF16 };
    const tiles = (rows, cols) => [Math.ceil(cols / 16), Math.ceil(rows / 16), K];
    const lanes = (n, size = 256) => [Math.ceil(n / size), 1, K];

    let H = this.zero;
    let h0 = this.zero;
    if (M > 0) {
      const edgeInput = await this.dispatch(
        edgeInputSource(M, dV, dE),
        [gpu.V, gpu.E, gpu.src],
        M * (dV + dE),
        [Math.ceil((M * (dV + dE)) / 256), 1, 1],
      );
      const wi = w("W_i");
      h0 = await this.dispatch(
        matmulSource(M, dV + dE, dH, K, { ...opts, dtype: wi.dtype }),
        [edgeInput, wi.buffer, this.zero, wi.scales],
        K * M * dH,
        tiles(M, dH),
      );
      save(head.key, "h_0", h0, K * M * dH);
      H = await this.dispatch(reluSource(K * M * dH), [h0], K * M * dH,
        [Math.ceil((K * M * dH) / 256), 1, 1]);
      save(head.key, "h_1", H, K * M * dH);

      for (let t = 1; t < depth; t += 1) {
        const scatter = await this.dispatch(
          scatterEdgesSource(N, M, dH),
          [H, gpu.incomingOffsets, gpu.incomingEdges],
          K * N * dH,
          lanes(N * dH),
        );
        const message = await this.dispatch(
          messageSource(N, M, dH),
          [scatter, H, gpu.src, gpu.rev],
          K * M * dH,
          lanes(M * dH),
        );
        const wh = w("W_h");
        const projected = await this.dispatch(
          matmulSource(M, dH, dH, K, { ...opts, dtype: wh.dtype, perModelInput: true }),
          [message, wh.buffer, this.zero, wh.scales],
          K * M * dH,
          tiles(M, dH),
        );
        H = await this.dispatch(addReluSource(K * M * dH), [h0, projected], K * M * dH,
          [Math.ceil((K * M * dH) / 256), 1, 1]);
        save(head.key, `h_${t + 1}`, H, K * M * dH);
      }
    } else {
      // Every molecule in the batch is bond-free: there are no edge states at
      // all, so each h_t is empty and Mv stays zero. The dummy 4-byte `zero`
      // buffer keeps the bindings valid without a zero-length binding.
      save(head.key, "h_0", h0, 0);
      for (let t = 0; t < depth; t += 1) save(head.key, `h_${t + 1}`, H, 0);
    }

    // Mv[k,v,c] = sum of the incoming edge states; with no edges the CSR ranges
    // are all empty and the kernel writes zeros.
    const Mv = await this.dispatch(
      scatterEdgesSource(N, Math.max(M, 1), dH),
      [H, gpu.incomingOffsets, gpu.incomingEdges],
      K * N * dH,
      lanes(N * dH),
    );
    save(head.key, "M_v", Mv, K * N * dH);

    const atomInput = await this.dispatch(
      atomInputSource(N, dV, dH),
      [gpu.V, Mv],
      K * N * (dV + dH),
      lanes(N * (dV + dH)),
    );
    const wo = w("W_o");
    const Hatom = await this.dispatch(
      matmulSource(N, dV + dH, dH, K, {
        ...opts, dtype: wo.dtype, perModelInput: true, hasBias: true, act: "relu",
      }),
      [atomInput, wo.buffer, w("W_o.bias").buffer, wo.scales],
      K * N * dH,
      tiles(N, dH),
    );
    save(head.key, "H", Hatom, K * N * dH);

    const hG = await this.dispatch(
      poolSource(N, B, dH, this.aggNorm),
      [Hatom, gpu.moleculeOffsets],
      K * B * dH,
      lanes(B * dH),
    );
    save(head.key, "h_G", hG, K * B * dH);

    const f0 = w("ffn0.weight");
    const hidden = await this.dispatch(
      matmulSource(B, dH, dH, K, {
        ...opts, dtype: f0.dtype, perModelInput: true, hasBias: true,
      }),
      [hG, f0.buffer, w("ffn0.bias").buffer, f0.scales],
      K * B * dH,
      tiles(B, dH),
    );
    save(head.key, "ffn_hidden", hidden, K * B * dH);
    const activated = await this.dispatch(reluSource(K * B * dH), [hidden], K * B * dH,
      [Math.ceil((K * B * dH) / 256), 1, 1]);

    const T = head.n_tasks;
    const f1 = w("ffn1.weight");
    const logits = await this.dispatch(
      matmulSource(B, dH, T, K, {
        ...opts, dtype: f1.dtype, perModelInput: true, hasBias: true,
      }),
      [activated, f1.buffer, w("ffn1.bias").buffer, f1.scales],
      K * B * T,
      tiles(B, T),
    );
    save(head.key, "logits", logits, K * B * T);
    return logits;
  }

  /**
   * Predict all 41 endpoints for one or many SMILES.
   *
   * @param {string|string[]} smiles
   * @param {{returnIntermediates?: boolean, signal?: AbortSignal}} options
   */
  async predict(smiles, { returnIntermediates = false, signal } = {}) {
    signal?.throwIfAborted();
    const list = typeof smiles === "string" ? [smiles] : smiles;
    const graph = batchMolecules(list);
    this.checkAdmission(graph);
    const B = graph.numMolecules;
    const total = this.nEndpoints;

    // CSR incoming-edge lists: atom v receives the edges whose destination is v.
    const counts = new Int32Array(graph.numRows + 1);
    for (let e = 0; e < graph.numEdges; e += 1) counts[graph.edgeDst[e] + 1] += 1;
    for (let v = 0; v < graph.numRows; v += 1) counts[v + 1] += counts[v];
    const incomingOffsets = Int32Array.from(counts);
    const cursor = Int32Array.from(counts);
    const incomingEdges = new Int32Array(graph.numEdges);
    for (let e = 0; e < graph.numEdges; e += 1) {
      incomingEdges[cursor[graph.edgeDst[e]]++] = e;
    }
    const moleculeOffsets = new Int32Array(B + 1);
    for (let b = 0; b < B; b += 1) moleculeOffsets[b + 1] = moleculeOffsets[b] + graph.atomCounts[b];

    this.begin();
    const started = typeof performance !== "undefined" ? performance.now() : Date.now();
    const traces = {};
    const emptyTraces = [];
    const save = (headKey, name, buffer, n) => {
      if (!returnIntermediates) return;
      if (n === 0) emptyTraces.push(`${headKey}.${name}`);
      else traces[`${headKey}.${name}`] = { buffer, n };
    };
    try {
      const gpu = {
        V: this.buffer(graph.V, true),
        E: this.buffer(graph.E, true),
        src: this.buffer(graph.edgeSrc, true),
        rev: this.buffer(graph.revEdgeIndex, true),
        incomingOffsets: this.buffer(incomingOffsets, true),
        incomingEdges: this.buffer(incomingEdges, true),
        moleculeOffsets: this.buffer(moleculeOffsets, true),
      };
      const predictions = this.buffer(B * total * 4, true);
      let column = 0;
      for (const head of this.config.heads) {
        signal?.throwIfAborted();
        const logits = await this.runHead(head, graph, gpu, save);
        const omean = head.kind === "regression"
          ? this.weights[`${head.key}.out_mean`].buffer : this.zero;
        const oscale = head.kind === "regression"
          ? this.weights[`${head.key}.out_scale`].buffer : this.zero;
        const { pipeline, layout } = await this.pipeline(
          finalizeSource(B, head.n_tasks, head.n_models, total, column, head.kind), 4,
        );
        const bind = this.device.createBindGroup({
          layout,
          entries: [logits, omean, oscale, predictions]
            .map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        const pass = this.encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bind);
        pass.dispatchWorkgroups(Math.ceil((B * head.n_tasks) / 64), 1, 1);
        pass.end();
        column += head.n_tasks;
      }
      signal?.throwIfAborted();
      const outputs = { predictions: { buffer: predictions, n: B * total }, ...traces };
      const values = await this.read(outputs, signal);
      const intermediates = {};
      if (returnIntermediates) {
        for (const key of Object.keys(traces)) {
          const [headKey, name] = key.split(".");
          (intermediates[headKey] ??= {})[name] = values[key];
        }
        for (const key of emptyTraces) {
          const [headKey, name] = key.split(".");
          (intermediates[headKey] ??= {})[name] = new Float32Array(0);
        }
      }
      return {
        smiles: list,
        predictions: values.predictions,
        tasks: this.tasks,
        batchSize: B,
        nEndpoints: total,
        precision: this.precision,
        timingMs: (typeof performance !== "undefined" ? performance.now() : Date.now()) - started,
        graph,
        ...(returnIntermediates ? { intermediates } : {}),
        byMolecule: () => structurePredictions(values.predictions, this.tasks, list),
      };
    } finally {
      await this.end();
    }
  }
}

/**
 * Create a WebGPU ADMET-AI engine.
 *
 * @param {{baseUrl: string, precision?: "fp32"|"fp16"|"int8", device?: GPUDevice,
 *          cache?: "none"|"cache"|"opfs", useF16?: boolean, signal?: AbortSignal,
 *          onProgress?: Function, read?: Function}} options
 */
export async function createAdmetAiEngine({
  baseUrl, precision = "fp32", device, cache = "none", useF16 = true, signal, onProgress, read,
} = {}) {
  if (typeof baseUrl !== "string" || !baseUrl) throw new TypeError("baseUrl is required");
  if (!["fp32", "fp16", "int8"].includes(precision)) throw new RangeError("Unknown precision");
  let ownsDevice = false;
  let gpuDevice = device;
  if (!gpuDevice) {
    ({ device: gpuDevice } = await requestWebGpuDevice({ useF16 }));
    ownsDevice = true;
  }
  const base = baseUrl.replace(/\/$/, "");
  const url = base.endsWith(`/${precision}`) ? base : `${base}/${precision}`;
  let engine = null;
  try {
    await loadWeights(url, {
      read,
      signal,
      onProgress,
      cache,
      // The manifest always arrives first, so the engine exists before any
      // tensor does and every tensor streams straight to the GPU.
      onManifest: (manifest) => {
        if (manifest.precision !== precision) {
          throw new Error(`Bundle precision ${manifest.precision} != requested ${precision}`);
        }
        engine = new AdmetAiEngine(gpuDevice, { ownsDevice, useF16 }, manifest);
      },
      onTensor: (name, t) => engine.upload(name, t),
    });
    if (!engine) throw new Error("Bundle produced no engine");
    return engine;
  } catch (e) {
    if (engine) engine.destroy();
    else if (ownsDevice) gpuDevice.destroy();
    throw e;
  }
}
