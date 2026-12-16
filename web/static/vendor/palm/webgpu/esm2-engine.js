/**
 * Reusable, config-driven MIT ESM-2 WebGPU engine.
 *
 * Parameterised entirely by `config.esm2`, so the same WGSL and the same host code
 * run the published `8M / 35M / 150M / 650M` checkpoints with no hardcoded layer,
 * width or head counts. Mirrors `cpu/esm2.js` (and therefore
 * `transformers.models.esm.modeling_esm`) exactly:
 *
 *   - `token_dropout` with no `self.training` guard, active in eval mode
 *   - split-half RoPE driven by the checkpoint's own persistent `inv_freq` buffer
 *   - pre-LN attention with `head_dim**-0.5` applied to Q BEFORE RoPE
 *   - pre-LN FFN with the exact-erf GELU
 *   - a final `emb_layer_norm_after`, then the `[:L]` (PALM) or `[1:L+1]` slice
 *
 * Zero npm dependencies and zero Node built-ins: WebGPU, `fetch`/`read` and Web
 * Crypto are the only platform APIs touched.
 */
import {
  decodeTensor,
  loadWeights,
  normalizeSequenceInput,
  numel,
  resolveEsm2Config,
  tokenizeSequences,
  validateEsm2Config,
} from "../shared/index.js";
import {
  PARAM_SLOTS,
  STREAMING_MAX_HEAD_DIM,
  contextSource,
  embeddingSource,
  geluSource,
  matmulSource,
  meanPoolSource,
  normSource,
  residualSource,
  ropeSource,
  scaleSource,
  scoresSource,
  softmaxSource,
  streamingAttentionSource,
  tokenStatsSource,
} from "./esm2-shaders.js";

export const PRECISIONS = ["fp32", "fp16", "int8"];
export const ATTENTION_MODES = ["auto", "materialized", "streaming"];
/** Above this many bytes of attention logits, `auto` switches to the streaming kernel. */
export const MATERIALIZED_ATTENTION_LIMIT = 16 * 1024 * 1024;

const PARAM_BYTES = PARAM_SLOTS * 4;
const SOFTWARE_ADAPTER = /swiftshader|llvmpipe|lavapipe|software|\bcpu\b|basic render/i;

/**
 * Request a hardware WebGPU device, rejecting software adapters explicitly: a
 * silently-substituted CPU rasteriser would turn every parity test into a fake pass.
 */
export async function requestWebGpuDevice({ useF16 = true, signal } = {}) {
  signal?.throwIfAborted();
  if (!globalThis.navigator?.gpu)
    throw new Error("WebGPU requires a supported browser and HTTPS or localhost");
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: "high-performance",
  });
  if (!adapter) throw new Error("No WebGPU adapter");
  const info = adapter.info ?? (await adapter.requestAdapterInfo?.()) ?? {};
  const fingerprint = JSON.stringify({
    vendor: info.vendor,
    architecture: info.architecture,
    device: info.device,
    description: info.description,
  });
  if (adapter.isFallbackAdapter || info.isFallbackAdapter)
    throw new Error("Hardware WebGPU is required; fallback adapter rejected");
  if (SOFTWARE_ADAPTER.test(fingerprint))
    throw new Error(`Hardware WebGPU is required; software adapter rejected: ${fingerprint}`);
  const hasF16 = adapter.features.has("shader-f16");
  const device = await adapter.requestDevice({
    requiredFeatures: useF16 && hasF16 ? ["shader-f16"] : [],
    requiredLimits: {
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    },
  });
  return { adapter, device, hasF16, info };
}

/** Workgroup grid for `n` invocations, splitting into Y when X overflows. */
function grid(n, workgroupSize, maxDimension) {
  const groups = Math.max(1, Math.ceil(n / workgroupSize)),
    x = Math.min(maxDimension, groups),
    y = Math.ceil(groups / x);
  return { groups: [x, y, 1], stride: x * workgroupSize };
}

/**
 * Tracked GPU resource manager: every buffer the stack allocates goes through
 * `buffer()`, transients are pooled by size inside one inference and destroyed in
 * `end()` (including on thrown errors and `AbortSignal` cancellation).
 */
export class GpuRuntime {
  constructor(device, { ownsDevice = false, useF16 = true } = {}) {
    this.device = device;
    this.ownsDevice = ownsDevice;
    this.useF16 = !!useF16 && device.features.has("shader-f16");
    this.limits = device.limits;
    this.uniformAlign = Math.max(
      PARAM_BYTES,
      device.limits.minUniformBufferOffsetAlignment || 256,
    );
    this.uniformSlots = 256;
    this.resident = new Set();
    this.transient = new Set();
    this.pinned = new Set();
    this.pool = new Map();
    this.pipelines = new Map();
    this.uniformChunks = [];
    this.uniformIndex = 0;
    this.destroyed = false;
    this.busy = false;
    this.lost = null;
    this.dispatches = 0;
    device.lost.then((info) => {
      this.lost = info?.message || "WebGPU device lost";
    });
    this.zero = this.buffer(new Float32Array(4));
  }

  /** `maxBufferSize` / `maxStorageBufferBindingSize` admission, before any dispatch. */
  admit(bytes, what) {
    if (!Number.isFinite(bytes) || bytes < 0)
      throw new RangeError(`Invalid allocation size for ${what}`);
    if (bytes > this.limits.maxBufferSize)
      throw new RangeError(
        `${what} needs ${bytes} bytes, above maxBufferSize ${this.limits.maxBufferSize}`,
      );
    if (bytes > this.limits.maxStorageBufferBindingSize)
      throw new RangeError(
        `${what} needs ${bytes} bytes, above maxStorageBufferBindingSize ` +
          `${this.limits.maxStorageBufferBindingSize}`,
      );
    return bytes;
  }

  buffer(dataOrSize, transient = false) {
    if (this.destroyed) throw new Error("Engine destroyed");
    const data = typeof dataOrSize === "number" ? null : dataOrSize,
      size = Math.max(4, Math.ceil((data?.byteLength ?? dataOrSize) / 4) * 4);
    this.admit(size, "GPU buffer");
    const pooled = transient && !data ? this.pool.get(size)?.pop() : null,
      buffer =
        pooled ??
        this.device.createBuffer({
          size,
          usage:
            GPUBufferUsage.STORAGE |
            GPUBufferUsage.COPY_DST |
            GPUBufferUsage.COPY_SRC,
        });
    if (data) {
      const bytes = new Uint8Array(size);
      bytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      this.device.queue.writeBuffer(buffer, 0, bytes);
    }
    (transient ? this.transient : this.resident).add(buffer);
    return buffer;
  }

  /**
   * Mark a transient buffer as holding a value that must survive until readback
   * (a requested intermediate trace, or an output). Pinned buffers are never
   * handed back out by `recycle`, so a trace can never be overwritten by a later
   * scratch allocation.
   */
  pin(buffer) {
    if (buffer) this.pinned.add(buffer);
    return buffer;
  }

  /** Release a pin once the value has been consumed (copied out or read back). */
  unpin(buffer) {
    if (buffer) this.pinned.delete(buffer);
    return buffer;
  }

  /** Return a transient buffer to the scratch pool for reuse inside this inference. */
  recycle(...buffers) {
    for (const b of buffers) {
      if (!b || !this.transient.has(b) || this.pinned.has(b)) continue;
      if (!this.pool.has(b.size)) this.pool.set(b.size, []);
      const bucket = this.pool.get(b.size);
      if (!bucket.includes(b)) bucket.push(b);
    }
  }

  /** Keep only `keep` live; everything else transient returns to the pool. */
  recycleExcept(keep) {
    const retained = new Set(keep.filter(Boolean));
    for (const b of this.transient) if (!retained.has(b)) this.recycle(b);
  }

  /** One uniform slot per dispatch; chunks are resident and reused across runs. */
  writeParams(values) {
    const perChunk = this.uniformSlots,
      index = this.uniformIndex++,
      chunk = Math.floor(index / perChunk),
      slot = index % perChunk;
    while (this.uniformChunks.length <= chunk) {
      const size = perChunk * this.uniformAlign,
        buffer = this.device.createBuffer({
          size,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
      this.resident.add(buffer);
      this.uniformChunks.push(buffer);
    }
    const words = new Uint32Array(PARAM_SLOTS),
      floats = new Float32Array(words.buffer);
    for (let i = 0; i < PARAM_SLOTS; i++) {
      const v = values[i] ?? 0;
      if (i < 8) words[i] = v >>> 0;
      else floats[i] = v;
    }
    this.device.queue.writeBuffer(
      this.uniformChunks[chunk],
      slot * this.uniformAlign,
      words,
    );
    return {
      buffer: this.uniformChunks[chunk],
      offset: slot * this.uniformAlign,
      size: PARAM_BYTES,
    };
  }

  async pipeline(code, reads, writes) {
    let promise = this.pipelines.get(code);
    if (!promise) {
      promise = (async () => {
        const module = this.device.createShaderModule({ code }),
          info = await module.getCompilationInfo(),
          errors = info.messages.filter((m) => m.type === "error");
        if (errors.length)
          throw new Error(
            `WGSL compilation failed:\n${errors
              .map((e) => `${e.lineNum}:${e.linePos} ${e.message}`)
              .join("\n")}`,
          );
        const entries = [];
        for (let i = 0; i < reads + writes; i++)
          entries.push({
            binding: i,
            visibility: GPUShaderStage.COMPUTE,
            buffer: { type: i < reads ? "read-only-storage" : "storage" },
          });
        entries.push({
          binding: reads + writes,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "uniform" },
        });
        const layout = this.device.createBindGroupLayout({ entries }),
          pipeline = await this.device.createComputePipelineAsync({
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
            compute: { module, entryPoint: "main" },
          });
        return { pipeline, layout };
      })();
      this.pipelines.set(code, promise);
    }
    return promise;
  }

  /**
   * Encode one compute dispatch. `reads` are read-only storage bindings, `writes`
   * read_write storage bindings, and the uniform block always comes last.
   */
  async encode(code, reads, writes, values, groups) {
    if (this.destroyed) throw new Error("Engine destroyed");
    const { pipeline, layout } = await this.pipeline(code, reads.length, writes.length),
      uniform = this.writeParams(values),
      entries = [...reads, ...writes].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      }));
    entries.push({
      binding: reads.length + writes.length,
      resource: {
        buffer: uniform.buffer,
        offset: uniform.offset,
        size: uniform.size,
      },
    });
    const bind = this.device.createBindGroup({ layout, entries }),
      pass = this.encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(...groups);
    pass.end();
    this.dispatches++;
  }

  /** Allocate the output buffer, dispatch, and hand the output back. */
  async run(code, reads, outputs, values, groups) {
    const writes = outputs.map((n) =>
      typeof n === "number" ? this.buffer(n * 4, true) : n,
    );
    await this.encode(code, reads, writes, values, groups);
    return writes.length === 1 ? writes[0] : writes;
  }

  grid(n, workgroupSize) {
    return grid(n, workgroupSize, this.limits.maxComputeWorkgroupsPerDimension);
  }

  /**
   * Submit everything encoded so far and continue on a fresh encoder. `wait`
   * additionally blocks until the GPU has finished, which is what separates the
   * embedder and head phases in `timing: 'split'` mode.
   */
  async flush({ wait = false } = {}) {
    if (!this.busy) throw new Error("flush() outside an inference");
    this.device.queue.submit([this.encoder.finish()]);
    this.encoder = this.device.createCommandEncoder();
    if (wait) await this.device.queue.onSubmittedWorkDone();
  }

  begin() {
    if (this.destroyed) throw new Error("Engine destroyed");
    if (this.lost) throw new Error(this.lost);
    if (this.busy) throw new Error("An inference is already running on this engine");
    this.busy = true;
    this.uniformIndex = 0;
    this.dispatches = 0;
    this.pool.clear();
    this.pinned.clear();
    this.encoder = this.device.createCommandEncoder();
    this.device.pushErrorScope("validation");
  }

  async end() {
    if (!this.busy) return;
    let validation = null;
    try {
      validation = await this.device.popErrorScope();
    } catch {
      validation = null;
    }
    for (const b of this.transient) b.destroy();
    this.transient.clear();
    this.pinned.clear();
    this.pool.clear();
    this.encoder = null;
    this.busy = false;
    if (validation) throw new Error(`WebGPU validation: ${validation.message}`);
  }

  /** Copy every trace into one MAP_READ buffer, submit once, and map it. */
  async readOutputs(traces, signal) {
    const entries = Object.entries(traces),
      size = entries.reduce((a, [, t]) => a + Math.ceil((t.n * 4) / 4) * 4, 0);
    if (!size) {
      signal?.throwIfAborted();
      this.device.queue.submit([this.encoder.finish()]);
      this.encoder = this.device.createCommandEncoder();
      return {};
    }
    this.admit(size, "Trace readback");
    const readback = this.device.createBuffer({
      size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.transient.add(readback);
    let offset = 0;
    for (const [, t] of entries) {
      this.encoder.copyBufferToBuffer(t.buffer, t.byteOffset ?? 0, readback, offset, t.n * 4);
      t.readOffset = offset;
      offset += t.n * 4;
    }
    signal?.throwIfAborted();
    this.device.queue.submit([this.encoder.finish()]);
    this.encoder = this.device.createCommandEncoder();
    await readback.mapAsync(GPUMapMode.READ);
    try {
      const mapped = readback.getMappedRange(),
        values = {};
      for (const [name, t] of entries)
        values[name] =
          t.dtype === "i32"
            ? new Int32Array(mapped.slice(t.readOffset, t.readOffset + t.n * 4))
            : new Float32Array(mapped.slice(t.readOffset, t.readOffset + t.n * 4));
      signal?.throwIfAborted();
      return values;
    } finally {
      readback.unmap();
    }
  }

  memoryUsage() {
    const total = (set) => {
      let bytes = 0;
      for (const b of set) bytes += b.size;
      return bytes;
    };
    const residentBytes = total(this.resident),
      transientBytes = total(this.transient);
    return {
      liveBuffers: this.resident.size + this.transient.size,
      liveBytes: residentBytes + transientBytes,
      residentBuffers: this.resident.size,
      residentBytes,
      transientBuffers: this.transient.size,
      transientBytes,
    };
  }

  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const b of this.transient) b.destroy();
    for (const b of this.resident) b.destroy();
    this.transient.clear();
    this.resident.clear();
    this.pinned.clear();
    this.pool.clear();
    this.pipelines.clear();
    this.uniformChunks = [];
    this.encoder = null;
    this.busy = false;
    if (this.ownsDevice) this.device.destroy();
  }
}

/** Upload one loader tensor to the GPU, keeping its dtype/shape and I8 scales. */
export function uploadTensor(runtime, t) {
  if (t.inferenceUnused || !["F32", "F16", "I8"].includes(t.dtype)) return null;
  return {
    buffer: runtime.buffer(t.bytes),
    scales: t.scales ? runtime.buffer(t.scales) : runtime.zero,
    dtype: t.dtype,
    shape: t.shape,
    elements: numel(t.shape),
  };
}

/**
 * The GPU ESM-2 stack. Holds no device state of its own — every allocation goes
 * through the shared `GpuRuntime`, so a PALM engine can fuse the backbone and the
 * LightAttention head into a single command submission.
 */
export class Esm2Gpu {
  constructor(runtime, { config, weights, prefix = "esm2.", embeddingsAttentionMask = false }) {
    this.runtime = runtime;
    this.config = validateEsm2Config({ ...resolveEsm2Config(config) });
    this.prefix = prefix;
    this.embeddingsAttentionMask = !!embeddingsAttentionMask;
    this.w = {};
    for (const [name, value] of Object.entries(weights)) {
      if (!name.startsWith(prefix)) continue;
      this.w[name.slice(prefix.length)] = value;
    }
    for (let i = 0; i < this.config.num_layers; i++)
      for (const suffix of [
        "attention.LayerNorm.weight",
        "attention.LayerNorm.bias",
        "attention.self.query.weight",
        "attention.self.key.weight",
        "attention.self.value.weight",
        "attention.output.dense.weight",
        "intermediate.dense.weight",
        "output.dense.weight",
        "LayerNorm.weight",
      ])
        this.get(`encoder.layer.${i}.${suffix}`);
    this.get("embeddings.word_embeddings.weight");
    this.get("encoder.emb_layer_norm_after.weight");
    this.invFreqFallback = null;
  }

  get(name) {
    const t = this.w[name];
    if (!t) throw new Error(`Missing ESM-2 weight ${this.prefix}${name}`);
    return t;
  }

  /**
   * `inv_freq` is a PERSISTENT buffer, so `from_pretrained` overwrites the closed
   * form with the checkpoint's FP16-rounded values; recomputing it instead moves
   * `last_hidden_state` by relRMS 1.5e-4. Fall back only when a bundle omits it.
   */
  invFreq(layer) {
    const name = `encoder.layer.${layer}.attention.self.rotary_embeddings.inv_freq`;
    if (this.w[name]) return this.w[name].buffer;
    if (!this.invFreqFallback) {
      const half = this.config.head_dim >> 1,
        values = new Float32Array(half);
      for (let j = 0; j < half; j++)
        values[j] = Math.fround(
          1 / this.config.rope_theta ** ((2 * j) / this.config.head_dim),
        );
      this.invFreqFallback = this.runtime.buffer(values);
    }
    return this.invFreqFallback;
  }

  /** Bytes the activation stack needs for one `[batch, width]` token grid. */
  plan(batch, width, attentionMode) {
    const cfg = this.config,
      rows = batch * width,
      activation = rows * cfg.hidden_size * 4,
      intermediate = rows * cfg.intermediate_size * 4,
      logits = batch * cfg.num_heads * width * width * 4,
      streamingCapable =
        cfg.head_dim <= STREAMING_MAX_HEAD_DIM && cfg.head_dim % 2 === 0,
      wantStreaming =
        attentionMode === "streaming" ||
        (attentionMode === "auto" &&
          (logits > MATERIALIZED_ATTENTION_LIMIT ||
            logits > this.runtime.limits.maxStorageBufferBindingSize));
    if (attentionMode === "streaming" && !streamingCapable)
      throw new RangeError(
        `Streaming attention supports even head_dim <= ${STREAMING_MAX_HEAD_DIM}; ` +
          `this checkpoint has head_dim ${cfg.head_dim}`,
      );
    const streaming = wantStreaming && streamingCapable;
    return { rows, activation, intermediate, logits, streaming };
  }

  /** Validate shapes and admit every buffer this run needs BEFORE encoding anything. */
  check(batch, width, attentionMode) {
    if (!Number.isSafeInteger(batch) || batch < 1)
      throw new RangeError("batch must be a positive integer");
    if (!Number.isSafeInteger(width) || width < 1)
      throw new RangeError("width must be a positive integer");
    const plan = this.plan(batch, width, attentionMode),
      rt = this.runtime,
      maxGroups = rt.limits.maxComputeWorkgroupsPerDimension;
    if (plan.rows > maxGroups)
      throw new RangeError(
        `batch * width = ${plan.rows} exceeds maxComputeWorkgroupsPerDimension ${maxGroups}`,
      );
    rt.admit(plan.activation, `ESM-2 activations for batch ${batch} x width ${width}`);
    rt.admit(plan.intermediate, `ESM-2 FFN activations for batch ${batch} x width ${width}`);
    if (!plan.streaming)
      rt.admit(
        plan.logits,
        `ESM-2 attention logits for batch ${batch} x width ${width} ` +
          `(use attentionMode 'streaming' for long sequences)`,
      );
    return plan;
  }

  /**
   * Encode the whole backbone into the runtime's open command encoder.
   *
   * @returns {{output: GPUBuffer, traces: object, plan: object}} `output` is the
   *   `[batch, width, hidden_size]` `last_hidden_state`.
   */
  async encode(
    tokens,
    attentionMask,
    { batch, width, save, signal, onProgress, attentionMode = "auto" } = {},
  ) {
    const cfg = this.config,
      rt = this.runtime,
      D = cfg.hidden_size,
      H = cfg.num_heads,
      dh = cfg.head_dim,
      F = cfg.intermediate_size,
      rows = batch * width,
      plan = this.check(batch, width, attentionMode);
    const trace = (name, buffer, n) => {
      if (!save) return;
      rt.pin(buffer);
      save(name, buffer, n);
    };
    const mask = attentionMask ?? new Int32Array(rows).fill(1),
      tokenBuffer = rt.buffer(Int32Array.from(tokens), true),
      maskBuffer = rt.buffer(Int32Array.from(mask), true),
      hasMask = attentionMask ? 1 : 0;
    const pack = (v) => [
      v.batch ?? 0,
      v.len ?? 0,
      v.dim ?? 0,
      v.outDim ?? 0,
      v.kernel ?? 0,
      v.heads ?? 0,
      v.stride ?? 0,
      v.flags ?? 0,
      v.eps ?? 0,
      v.scale ?? 0,
      v.alpha ?? 0,
      v.beta ?? 0,
    ];
    const elem = (code, reads, n, values, workgroupSize = 256) => {
      const g = rt.grid(n, workgroupSize);
      return rt.run(code, reads, [n], pack({ ...values, stride: g.stride }), g.groups);
    };
    const ln = async (x, name, { stride = D, offset = 0 } = {}) => {
      const w = this.get(`${name}.weight`),
        b = this.w[`${name}.bias`];
      return rt.run(
        normSource(),
        [x, w.buffer, b?.buffer ?? rt.zero],
        [rows * D],
        pack({
          len: rows,
          dim: D,
          stride,
          kernel: offset,
          eps: cfg.layer_norm_eps,
          flags: b ? 1 : 0,
        }),
        [rows, 1, 1],
      );
    };
    const linear = async (x, name, K, N, M = rows) => {
      const w = this.get(`${name}.weight`),
        b = this.w[`${name}.bias`];
      return rt.run(
        matmulSource(w.dtype, rt.useF16),
        [x, w.buffer, b?.buffer ?? rt.zero, w.scales],
        [M * N],
        pack({ len: M, dim: K, outDim: N, flags: b ? 1 : 0 }),
        [Math.ceil(N / 16), Math.ceil(M / 16), 1],
      );
    };

    signal?.throwIfAborted();
    // token_dropout: `(1 - mask_ratio_train) / (1 - n_mask / src_lengths)` scales
    // EVERY embedding, so the factor is computed even when no mask is present.
    const factor = await rt.run(
      tokenStatsSource(),
      [tokenBuffer, maskBuffer],
      [batch],
      pack({
        batch,
        len: width,
        kernel: cfg.mask_token_id,
        flags: this.embeddingsAttentionMask && hasMask ? 1 : 0,
      }),
      [batch, 1, 1],
    );
    let x = await elem(
      embeddingSource(),
      [
        tokenBuffer,
        this.get("embeddings.word_embeddings.weight").buffer,
        factor,
        maskBuffer,
      ],
      rows * D,
      {
        batch,
        len: width,
        dim: D,
        kernel: cfg.mask_token_id,
        scale: Math.fround(1 - cfg.mask_ratio_train),
        flags:
          (this.embeddingsAttentionMask && hasMask ? 1 : 0) |
          (cfg.token_dropout ? 2 : 0),
      },
    );
    rt.recycle(factor);
    trace("embedding", x, rows * D);

    for (let layer = 0; layer < cfg.num_layers; layer++) {
      signal?.throwIfAborted();
      if (rt.destroyed) throw new Error("Engine destroyed");
      const p = `encoder.layer.${layer}.`,
        hLn = await ln(x, p + "attention.LayerNorm");
      let q = await linear(hLn, p + "attention.self.query", D, D);
      const k = await linear(hLn, p + "attention.self.key", D, D),
        v = await linear(hLn, p + "attention.self.value", D, D);
      rt.recycle(hLn);
      // ESM scales Q (not the logits) and does it BEFORE RoPE; `scaling = 1.0`.
      const qScaled = await elem(scaleSource(), [q], rows * D, {
        len: rows * D,
        scale: Math.fround(dh ** -0.5),
      });
      rt.recycle(q);
      q = qScaled;
      const invFreq = this.invFreq(layer),
        ropeParams = {
          batch,
          len: width,
          dim: D,
          kernel: dh,
        };
      const qRot = await elem(ropeSource(), [q, invFreq], rows * D, ropeParams),
        kRot = await elem(ropeSource(), [k, invFreq], rows * D, ropeParams);
      rt.recycle(q, k);
      let context;
      if (plan.streaming) {
        context = await rt.run(
          streamingAttentionSource(),
          [qRot, kRot, v, maskBuffer],
          [rows * D],
          pack({
            batch,
            len: width,
            dim: D,
            kernel: dh,
            heads: H,
            flags: hasMask,
          }),
          [Math.ceil(width / 64), H, batch],
        );
      } else {
        const n = batch * H * width * width,
          g = rt.grid(n, 64),
          scores = await rt.run(
            scoresSource(),
            [qRot, kRot, maskBuffer],
            [n],
            pack({
              batch,
              len: width,
              dim: D,
              kernel: dh,
              heads: H,
              stride: g.stride,
              flags: hasMask,
            }),
            g.groups,
          );
        const scoreRows = batch * H * width,
          sg = rt.grid(scoreRows, 1),
          prob = await rt.run(
            softmaxSource(),
            [scores],
            [n],
            pack({ batch: scoreRows, len: width, stride: sg.stride }),
            sg.groups,
          );
        rt.recycle(scores);
        const cg = rt.grid(rows * D, 64);
        context = await rt.run(
          contextSource(),
          [prob, v],
          [rows * D],
          pack({
            batch,
            len: width,
            dim: D,
            kernel: dh,
            heads: H,
            stride: cg.stride,
          }),
          cg.groups,
        );
        rt.recycle(prob);
      }
      rt.recycle(qRot, kRot, v);
      const attnOut = await linear(context, p + "attention.output.dense", D, D);
      rt.recycle(context);
      const attnResidual = await elem(residualSource(), [attnOut, x], rows * D, {
        len: rows * D,
      });
      rt.recycle(attnOut, x);
      const ffnLn = await ln(attnResidual, p + "LayerNorm"),
        inter = await linear(ffnLn, p + "intermediate.dense", D, F);
      rt.recycle(ffnLn);
      const act = await elem(geluSource(), [inter], rows * F, { len: rows * F });
      rt.recycle(inter);
      const down = await linear(act, p + "output.dense", F, D);
      rt.recycle(act);
      x = await elem(residualSource(), [down, attnResidual], rows * D, {
        len: rows * D,
      });
      rt.recycle(down, attnResidual);
      trace(`layer.${layer}`, x, rows * D);
      onProgress?.({ phase: "layer", loaded: layer + 1, total: cfg.num_layers });
    }
    const lastHiddenState = rt.pin(await ln(x, "encoder.emb_layer_norm_after"));
    rt.recycle(x);
    trace("emb_layer_norm_after", lastHiddenState, rows * D);
    trace("last_hidden_state", lastHiddenState, rows * D);
    return { output: lastHiddenState, plan, tokenBuffer, maskBuffer };
  }

  /** `mean(x[start : start + count])` over rows of a `[*, D]` block. */
  async meanPool(x, start, count) {
    const rt = this.runtime,
      D = this.config.hidden_size,
      g = rt.grid(D, 256);
    return rt.run(
      meanPoolSource(),
      [x],
      [D],
      [0, count, D, 0, start, 0, g.stride, 0, 0, 0, 0, 0],
      g.groups,
    );
  }
}

/**
 * Standalone reusable ESM-2 backbone engine (`weights/esm2_t6_8M/<precision>` and
 * any other `esm2.*`-only bundle).
 */
export class Esm2Engine {
  constructor(runtime, bundle, { embeddingsAttentionMask, attentionMode = "auto" } = {}) {
    if (!ATTENTION_MODES.includes(attentionMode))
      throw new RangeError(`Unknown attentionMode: ${attentionMode}`);
    this.runtime = runtime;
    this.manifest = bundle.manifest;
    this.precision = bundle.manifest?.precision ?? "fp32";
    this.attentionMode = attentionMode;
    this.model = new Esm2Gpu(runtime, {
      config: bundle.config?.esm2 ?? bundle.config,
      weights: bundle.weights,
      embeddingsAttentionMask,
    });
    this.config = this.model.config;
    this.adapterInfo = bundle.adapterInfo;
  }

  get useF16() {
    return this.runtime.useF16;
  }

  get destroyed() {
    return this.runtime.destroyed;
  }

  get device() {
    return this.runtime.device;
  }

  /**
   * Embed sequences and return both residue windows: `residueEmbeddings` is the
   * conventional `[:, 1:L+1]`, `palmInput` the upstream PALM `[:, :L]` slice that
   * keeps `<cls>` and drops the final residue.
   */
  async embed(input, options = {}) {
    if (this.runtime.destroyed) throw new Error("Engine destroyed");
    const {
      inputType,
      maskPlaceholder = null,
      padded = false,
      returnIntermediates = false,
      attentionMode = this.attentionMode,
      signal,
      onProgress,
      sequenceColumn,
      nameColumn,
    } = options;
    if (!ATTENTION_MODES.includes(attentionMode))
      throw new RangeError(`Unknown attentionMode: ${attentionMode}`);
    signal?.throwIfAborted();
    const started = performance.now(),
      records = normalizeSequenceInput(input, { inputType, sequenceColumn, nameColumn }),
      sequences = records.map((r) => r.sequence),
      groups = padded ? [sequences] : sequences.map((s) => [s]),
      D = this.config.hidden_size,
      rt = this.runtime;
    rt.begin();
    try {
      const traces = {},
        plans = [],
        tokenGrids = [],
        layout = [];
      let index = 0;
      for (let gi = 0; gi < groups.length; gi++) {
        signal?.throwIfAborted();
        const tok = tokenizeSequences(groups[gi], { maskPlaceholder }),
          esmTraces = {},
          save = returnIntermediates
            ? (name, buffer, n) => {
                esmTraces[name] = { buffer, n };
              }
            : undefined;
        const { output, plan } = await this.model.encode(tok.tokens, tok.attentionMask, {
          batch: tok.batch,
          width: tok.width,
          save,
          signal,
          onProgress,
          attentionMode,
        });
        plans.push(plan);
        tokenGrids.push(tok);
        for (const [name, t] of Object.entries(esmTraces))
          traces[`esm.${gi}.${name}`] = t;
        for (let b = 0; b < tok.batch; b++) {
          const length = tok.seqLens[b],
            base = b * tok.width * D * 4,
            pooled = await this.model.meanPool(output, b * tok.width + 1, length);
          traces[`seq.${index}.lastHiddenState`] = {
            buffer: output,
            n: tok.width * D,
            byteOffset: base,
          };
          traces[`seq.${index}.residueEmbeddings`] = {
            buffer: output,
            n: length * D,
            byteOffset: base + D * 4,
          };
          traces[`seq.${index}.palmInput`] = {
            buffer: output,
            n: length * D,
            byteOffset: base,
          };
          traces[`seq.${index}.meanPooled`] = { buffer: pooled, n: D };
          layout.push({ group: gi, batchIndex: b, length, width: tok.width });
          index++;
        }
      }
      const values = await rt.readOutputs(traces, signal);
      const sequencesOut = layout.map((entry, i) => {
        const tok = tokenGrids[entry.group];
        return {
          name: records[i].name,
          sequence: sequences[i],
          length: entry.length,
          tokens: tok.tokens.slice(
            entry.batchIndex * tok.width,
            (entry.batchIndex + 1) * tok.width,
          ),
          lastHiddenState: values[`seq.${i}.lastHiddenState`],
          residueEmbeddings: values[`seq.${i}.residueEmbeddings`],
          palmInput: values[`seq.${i}.palmInput`],
          meanPooled: values[`seq.${i}.meanPooled`],
        };
      });
      const out = {
        model: this.config.model_name,
        precision: this.precision,
        attentionMode: plans.every((p) => p.streaming)
          ? "streaming"
          : plans.some((p) => p.streaming)
            ? "mixed"
            : "materialized",
        sequences: sequencesOut,
        timingMs: performance.now() - started,
      };
      if (returnIntermediates)
        out.intermediates = groups.map((group, gi) => {
          const tok = tokenGrids[gi],
            entry = { tokens: tok.tokens, attention_mask: tok.attentionMask };
          for (const [key, value] of Object.entries(values)) {
            const prefix = `esm.${gi}.`;
            if (key.startsWith(prefix)) entry[key.slice(prefix.length)] = value;
          }
          return entry;
        });
      return out;
    } finally {
      await rt.end();
    }
  }

  memoryUsage() {
    return this.runtime.memoryUsage();
  }

  destroy() {
    this.runtime.destroy();
  }
}

/** Shared bundle loader: streams tensors straight onto the GPU as they decode. */
export async function openGpuBundle({
  baseUrl,
  precision = "fp32",
  device,
  useF16 = true,
  cache = "none",
  cacheName,
  read,
  signal,
  onProgress,
}) {
  if (typeof baseUrl !== "string" || !baseUrl)
    throw new TypeError("baseUrl is required to load weights");
  if (!PRECISIONS.includes(precision))
    throw new RangeError(`Unknown precision ${precision}`);
  signal?.throwIfAborted();
  const ownsDevice = !device;
  let adapterInfo, hasF16;
  if (!device) ({ device, info: adapterInfo, hasF16 } = await requestWebGpuDevice({ useF16, signal }));
  const runtime = new GpuRuntime(device, { ownsDevice, useF16 });
  try {
    const weights = {},
      scalars = {};
    const bundle = await loadWeights(`${baseUrl.replace(/\/$/, "")}/${precision}`, {
      read,
      signal,
      onProgress,
      cache,
      cacheName,
      onTensor: (name, t) => {
        const uploaded = uploadTensor(runtime, t);
        if (uploaded) weights[name] = uploaded;
        // 0-D/1-D F32 scalars the host needs (temperature) decode once here.
        if (t.dtype === "F32" && numel(t.shape) <= 4 && t.shape.length <= 1)
          scalars[name] = decodeTensor(t);
      },
    });
    // `loadWeights` streams through `onTensor`, so its own `weights` map is empty:
    // the spread must not clobber the uploaded GPU tensors.
    return { ...bundle, runtime, weights, scalars, adapterInfo, hasF16 };
  } catch (e) {
    runtime.destroy();
    throw e;
  }
}

/**
 * Load `<baseUrl>/<precision>` and build the standalone reusable ESM-2 engine.
 *
 * Pass `device` to share an externally owned `GPUDevice`: the engine then owns only
 * its own buffers and leaves the caller's device alive on `destroy()`.
 */
export async function createEsm2Engine({
  baseUrl,
  precision = "fp32",
  device,
  useF16 = true,
  cache = "none",
  cacheName,
  read,
  signal,
  onProgress,
  embeddingsAttentionMask,
  attentionMode = "auto",
} = {}) {
  const bundle = await openGpuBundle({
    baseUrl,
    precision,
    device,
    useF16,
    cache,
    cacheName,
    read,
    signal,
    onProgress,
  });
  try {
    if (!bundle.config?.esm2)
      throw new Error("Bundle manifest has no ESM-2 config");
    return new Esm2Engine(bundle.runtime, bundle, {
      embeddingsAttentionMask,
      attentionMode,
    });
  } catch (e) {
    bundle.runtime.destroy();
    throw e;
  }
}
