import { loadWeights } from "../shared/weights.js";
import {
  prepareInput,
  unpaddedLengths,
  MAX_SEQUENCE_LENGTH,
} from "../shared/input.js";
import { runTask, runBatch } from "../shared/tasks.js";
import {
  contextSource,
  copyRowsSource,
  dispatchGroups,
  gatherSource,
  geluSource,
  matmulSource,
  normSource,
  residualSource,
  ropeSource,
  rowGroups,
  scoresSource,
  softmaxSource,
  swigluSource,
} from "./shaders.js";

/**
 * Pure-WGSL AbLang2 / TCRLang runtime.
 *
 * `forward()` is byte-for-byte interface-compatible with `cpu/index.js`, so
 * `shared/tasks.js` and `test/parity.js::verifyCase` drive either backend
 * unchanged. Every upstream quirk from ARCHITECTURE.md §2.1 lives in the
 * shader generators; this file is buffer lifetime, admission control and
 * dispatch ordering.
 */

const REQUIRED = ["embed.weight", "final_ln.weight", "head.fc.weight", "head.bias"];
const PRECISIONS = ["fp32", "fp16", "int8"];
/** Adapter descriptions that mean "not a real GPU". */
const SOFTWARE_ADAPTER =
  /swiftshader|llvmpipe|lavapipe|software|\bwarp\b|basic render/i;

function adapterDescriptor(adapter, info) {
  return {
    vendor: info?.vendor ?? "",
    architecture: info?.architecture ?? "",
    device: info?.device ?? "",
    description: info?.description ?? "",
    isFallbackAdapter: Boolean(adapter?.isFallbackAdapter ?? info?.isFallbackAdapter),
  };
}

/** Analytic `rotary_embedding_torch` 'lang' frequencies, only used if the bundle omits them. */
function ropeInvFreq(headDim, theta = 10000) {
  const half = headDim >> 1,
    freqs = new Float32Array(half);
  for (let j = 0; j < half; j++) freqs[j] = 1 / theta ** ((2 * j) / headDim);
  return freqs;
}

/**
 * Request a WebGPU device.
 *
 * `allowSoftwareFallback: false` rejects fallback adapters and anything whose
 * adapter info names a software rasterizer, so a test can never silently pass
 * on SwiftShader. `useF16` requests `shader-f16` when the adapter has it.
 */
export async function requestWebGpuDevice({
  useF16 = true,
  allowSoftwareFallback = false,
} = {}) {
  if (!globalThis.navigator?.gpu)
    throw new Error("WebGPU requires a supported browser and HTTPS or localhost");
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: "high-performance",
  });
  if (!adapter) throw new Error("No WebGPU adapter");
  const raw = adapter.info ?? (await adapter.requestAdapterInfo?.()) ?? {},
    info = adapterDescriptor(adapter, raw);
  if (
    !allowSoftwareFallback &&
    (info.isFallbackAdapter || SOFTWARE_ADAPTER.test(JSON.stringify(info)))
  )
    throw new Error(
      `Hardware WebGPU is required; software adapter rejected: ${JSON.stringify(info)}`,
    );
  const hasF16 = adapter.features.has("shader-f16"),
    device = await adapter.requestDevice({
      requiredFeatures: useF16 && hasF16 ? ["shader-f16"] : [],
    });
  return { adapter, device, hasF16, info };
}

class AbLang2WebGPU {
  constructor(device, { ownsDevice = false, useF16 = true } = {}) {
    this.device = device;
    this.ownsDevice = ownsDevice;
    this.useF16 = useF16 && device.features.has("shader-f16");
    this.supportsRowOnly = true;
    this.weights = {};
    this.buffers = new Set();
    this.temporary = new Set();
    this.liveTemps = new Set();
    this.pool = new Map();
    this.pipelines = new Map();
    this.destroyed = false;
    this.busy = false;
    this.taskBusy = false;
    this.lost = null;
    device.lost.then((reason) => {
      if (!this.destroyed) this.lost = reason?.message || "WebGPU device lost";
    });
    this.zero = this.buffer(new Float32Array(1));
  }

  /**
   * Allocate (or recycle) a storage buffer. `temporary` buffers are pooled
   * across blocks and destroyed wholesale in `end()`.
   */
  buffer(dataOrSize, temporary = false) {
    if (this.destroyed) throw new Error("Engine destroyed");
    const data = typeof dataOrSize === "number" ? null : dataOrSize,
      size = Math.max(4, Math.ceil((data?.byteLength ?? dataOrSize) / 4) * 4),
      limits = this.device.limits;
    if (!Number.isSafeInteger(size) || size <= 0)
      throw new RangeError(`Invalid GPU buffer size: ${dataOrSize}`);
    if (size > limits.maxBufferSize)
      throw new RangeError(
        `GPU buffer of ${size} bytes exceeds maxBufferSize ${limits.maxBufferSize}`,
      );
    if (size > limits.maxStorageBufferBindingSize)
      throw new RangeError(
        `GPU buffer of ${size} bytes exceeds maxStorageBufferBindingSize ${limits.maxStorageBufferBindingSize}`,
      );
    const recycled = temporary && !data ? this.pool.get(size)?.pop() : null,
      buffer =
        recycled ??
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
    this.buffers.add(buffer);
    if (temporary) {
      this.temporary.add(buffer);
      this.liveTemps.add(buffer);
    }
    return buffer;
  }

  /** Return every live scratch buffer except `keep` to the size-keyed pool. */
  releaseExcept(keep) {
    for (const b of this.liveTemps)
      if (!keep.has(b)) {
        if (!this.pool.has(b.size)) this.pool.set(b.size, []);
        this.pool.get(b.size).push(b);
        this.liveTemps.delete(b);
      }
  }

  /** `residentBytes` is the weight working set; `transientBuffers` must be 0 at rest. */
  memoryUsage() {
    let totalBytes = 0,
      transientBytes = 0,
      transientBuffers = 0;
    for (const b of this.buffers) {
      totalBytes += b.size;
      if (this.temporary.has(b)) {
        transientBuffers++;
        transientBytes += b.size;
      }
    }
    return {
      bufferCount: this.buffers.size,
      transientBuffers,
      totalBytes,
      residentBytes: totalBytes - transientBytes,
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

  /** Compile (once per WGSL source) and cache a compute pipeline + bind layout. */
  async pipeline(code, count) {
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
        const layout = this.device.createBindGroupLayout({
            entries: Array.from({ length: count }, (_, binding) => ({
              binding,
              visibility: GPUShaderStage.COMPUTE,
              buffer: {
                type: binding === count - 1 ? "storage" : "read-only-storage",
              },
            })),
          }),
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

  /** Encode one dispatch, allocating its `n`-float output from the scratch pool. */
  async dispatch(code, inputs, n, groups) {
    if (this.destroyed) throw new Error("Engine destroyed");
    const y = this.buffer(n * 4, true),
      buffers = [...inputs, y],
      { pipeline, layout } = await this.pipeline(code, buffers.length),
      bind = this.device.createBindGroup({
        layout,
        entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
      }),
      pass = this.encoder.beginComputePass();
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
    this.temporary = new Set();
    this.liveTemps = new Set();
    this.pool = new Map();
    this.encoder = this.device.createCommandEncoder();
    this.device.pushErrorScope("validation");
  }

  /** Destroy every per-inference buffer, then surface any captured validation error. */
  async end() {
    const validation = this.destroyed ? null : await this.device.popErrorScope();
    for (const b of this.temporary) {
      b.destroy();
      this.buffers.delete(b);
    }
    this.temporary.clear();
    this.liveTemps.clear();
    this.pool.clear();
    this.encoder = undefined;
    this.busy = false;
    if (validation) throw new Error(`WebGPU validation: ${validation.message}`);
  }

  /**
   * Submit the encoded work and map every requested trace back in one readback
   * buffer. Traces that share a GPU buffer are copied once.
   */
  async readOutputs(traces, signal) {
    const slots = [];
    for (const [name, t] of Object.entries(traces)) {
      let slot = slots.find((s) => s.buffer === t.buffer && s.n === t.n);
      if (!slot) slots.push((slot = { buffer: t.buffer, n: t.n, names: [] }));
      slot.names.push(name);
    }
    const size = Math.max(4, slots.reduce((a, s) => a + s.n * 4, 0));
    if (size > this.device.limits.maxBufferSize)
      throw new RangeError(
        `Readback of ${size} bytes exceeds maxBufferSize ${this.device.limits.maxBufferSize}; reduce the sequence length, batch or trace set`,
      );
    const readback = this.device.createBuffer({
      size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.buffers.add(readback);
    this.temporary.add(readback);
    let offset = 0;
    for (const s of slots) {
      s.offset = offset;
      this.encoder.copyBufferToBuffer(s.buffer, 0, readback, offset, s.n * 4);
      offset += s.n * 4;
    }
    signal?.throwIfAborted();
    this.device.queue.submit([this.encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    try {
      signal?.throwIfAborted();
      const mapped = readback.getMappedRange(),
        values = {};
      for (const s of slots) {
        const view = new Float32Array(mapped.slice(s.offset, s.offset + s.n * 4));
        for (let i = 0; i < view.length; i++)
          if (!Number.isFinite(view[i]))
            throw new Error(
              `Nonfinite GPU output in ${s.names.join("/")} at index ${i}`,
            );
        for (const name of s.names) values[name] = view;
      }
      return values;
    } finally {
      readback.unmap();
    }
  }

  /**
   * Run the stack.
   *
   * `input` is a token row (`Int32Array` / number array, with `batch` for a
   * `[batch, length]` block) or anything `prepareInput` accepts.
   * `rowOnly` (a position, or one per batch row) evaluates the MLM head only
   * there and returns `logits` as `[batch, vocabSize]`.
   * `traceRow` slices recorded intermediates to a single token row.
   */
  async forward(input, options = {}) {
    if (this.destroyed) throw new Error("Engine destroyed");
    const {
      batch: batchOption,
      returnIntermediates = false,
      returnAttentions = false,
      rowOnly,
      traceRow,
      maxLength,
      fragmented = false,
      signal,
    } = options;
    signal?.throwIfAborted();
    const config = this.config,
      w = this.weights,
      {
        d_model: D,
        n_heads: H,
        head_dim: dh,
        n_layers: layers,
        vocab_size: V,
        layer_norm_eps: eps,
        attn_scale: attnScale,
        residual_scale: residualScale,
        pad_token_id: pad,
        ffn_hidden: ffnHidden,
        head_hidden: headHidden,
      } = config;

    // --- input resolution and validation, all before a single buffer exists ---
    let tokens, formatted, prepared;
    if (
      input instanceof Int32Array ||
      input instanceof Uint32Array ||
      input instanceof Int16Array ||
      input instanceof Uint16Array ||
      input instanceof Uint8Array ||
      (Array.isArray(input) && input.every((t) => typeof t === "number"))
    )
      tokens = Int32Array.from(input);
    else {
      prepared = prepareInput(input, {
        maxLength: maxLength ?? config.max_sequence_length ?? MAX_SEQUENCE_LENGTH,
        fragmented,
      });
      tokens = prepared.tokens;
      formatted = prepared.formatted;
    }
    const batch = batchOption ?? 1;
    if (!Number.isInteger(batch) || batch < 1)
      throw new RangeError("batch must be a positive integer");
    if (!tokens.length || tokens.length % batch)
      throw new RangeError(`${tokens.length} tokens do not divide into ${batch} rows`);
    const length = tokens.length / batch,
      rows = batch * length;
    if (length > (config.max_sequence_length ?? MAX_SEQUENCE_LENGTH))
      throw new RangeError(`Sequence of ${length} tokens exceeds the model limit`);
    for (let i = 0; i < rows; i++)
      if (!Number.isInteger(tokens[i]) || tokens[i] < 0 || tokens[i] >= V)
        throw new RangeError(`Invalid token id ${tokens[i]} at index ${i}`);
    if (
      traceRow !== undefined &&
      (!Number.isInteger(traceRow) || traceRow < 0 || traceRow >= length || batch !== 1)
    )
      throw new RangeError("traceRow must be a token position of a single-row batch");
    let headRows = null;
    if (rowOnly !== undefined) {
      const list =
        Array.isArray(rowOnly) || ArrayBuffer.isView(rowOnly)
          ? Array.from(rowOnly)
          : [rowOnly];
      if (list.length !== 1 && list.length !== batch)
        throw new RangeError("rowOnly must be one position, or one per batch row");
      headRows = Int32Array.from({ length: batch }, (_, b) =>
        list.length === 1 ? list[0] : list[b],
      );
      for (const p of headRows)
        if (!Number.isInteger(p) || p < 0 || p >= length)
          throw new RangeError(`Invalid rowOnly position ${p}`);
    }
    if (returnAttentions !== false && !Array.isArray(returnAttentions) && returnAttentions !== true)
      throw new RangeError("returnAttentions must be true, false or an array of layer indices");
    const missing = REQUIRED.filter((name) => !w[name]);
    if (missing.length) throw new Error(`Engine is missing tensors: ${missing.join(", ")}`);

    const padMask = new Uint32Array(rows);
    for (let i = 0; i < rows; i++) padMask[i] = tokens[i] === pad ? 1 : 0;
    const wantLayer = (i) =>
      returnAttentions === true ||
      (Array.isArray(returnAttentions) && returnAttentions.includes(i));
    const activatedDim = (dim) => (config.activation === "swiglu" ? dim >> 1 : dim);

    this.begin();
    const started = globalThis.performance?.now?.() ?? Date.now(),
      traces = {},
      keep = new Set();
    try {
      /** Record a trace, slicing to `traceRow` when one was requested. */
      const save = (name, buffer, count, dim, perRow = true) => {
        if (!returnIntermediates) return;
        if (perRow && traceRow !== undefined) {
          const b = this.buffer(dim * 4, true);
          this.encoder.copyBufferToBuffer(buffer, traceRow * dim * 4, b, 0, dim * 4);
          traces[name] = { buffer: b, n: dim };
          keep.add(b);
        } else traces[name] = { buffer, n: count };
      };
      // Head traces follow a single row already when `rowOnly` collapsed them.
      const saveHead = (name, buffer, count, dim) =>
        save(name, buffer, count, dim, !headRows);
      const element = (code, inputs, n, perGroup = 256) =>
        this.dispatch(code, inputs, n, dispatchGroups(n, perGroup));
      const ln = (x, prefix, { rows: r = rows, dim = D, stride = dim, offset = 0 } = {}) => {
        const gain = w[`${prefix}.weight`];
        if (!gain) throw new Error(`Engine is missing tensor: ${prefix}.weight`);
        return this.dispatch(
          normSource(r, dim, { stride, offset, eps, bias: !!w[`${prefix}.bias`] }),
          [x, gain.buffer, w[`${prefix}.bias`]?.buffer ?? this.zero],
          r * dim,
          rowGroups(r),
        );
      };
      const linear = (x, prefix, K, N, M = rows, biasName = `${prefix}.bias`) => {
        const weight = w[`${prefix}.weight`] ?? w[prefix],
          bias = w[biasName];
        if (!weight) throw new Error(`Engine is missing tensor: ${prefix}.weight`);
        return this.dispatch(
          matmulSource(M, N, K, weight.dtype, !!bias, this.useF16),
          [x, weight.buffer, bias?.buffer ?? this.zero, weight.scales],
          M * N,
          [Math.ceil(N / 16), Math.ceil(M / 16)],
        );
      };
      const residual = (x, y) => element(residualSource(rows * D, residualScale), [x, y], rows * D);
      const activate = (x, count, dim) => {
        if (config.activation === "swiglu")
          return element(
            swigluSource(count, dim, config.swiglu_gate_second !== false),
            [x],
            count * (dim >> 1),
          );
        if (config.activation === "gelu")
          return element(geluSource(count * dim), [x], count * dim);
        throw new Error(`Unsupported activation: ${config.activation}`);
      };

      const tokenBuffer = this.buffer(Uint32Array.from(tokens), true),
        maskBuffer = this.buffer(padMask, true),
        invFreqBuffer = w["rope.inv_freq"]?.buffer ?? this.invFreqFallback(dh);
      keep.add(tokenBuffer);
      keep.add(maskBuffer);
      keep.add(invFreqBuffer);
      keep.add(this.zero);

      // Token lookup. Row 21 is NOT zero: the tied head trained it (§2.1.11).
      let x = await element(
        gatherSource(rows, D),
        [tokenBuffer, w["embed.weight"].buffer],
        rows * D,
      );
      save("embedding", x, rows * D, D);

      for (let i = 0; i < layers; i++) {
        signal?.throwIfAborted();
        if (this.destroyed) throw new Error("Engine destroyed");
        const p = `blocks.${i}.`,
          qkv = await linear(await ln(x, `${p}attn_ln`), `${p}attn.qkv`, D, 3 * D);
        let q, k;
        if (config.use_qk_layernorm) {
          // Generalization hook; AbLang2 / TCRLang set `use_qk_layernorm: false`.
          q = await ln(qkv, `${p}attn.q_ln`, { stride: 3 * D, offset: 0 });
          k = await ln(qkv, `${p}attn.k_ln`, { stride: 3 * D, offset: D });
          q = await element(ropeSource(batch, length, D, H), [q, invFreqBuffer], rows * D);
          k = await element(ropeSource(batch, length, D, H), [k, invFreqBuffer], rows * D);
        } else {
          q = await element(
            ropeSource(batch, length, D, H, { stride: 3 * D, offset: 0 }),
            [qkv, invFreqBuffer],
            rows * D,
          );
          k = await element(
            ropeSource(batch, length, D, H, { stride: 3 * D, offset: D }),
            [qkv, invFreqBuffer],
            rows * D,
          );
        }
        const maps = batch * H * length * length,
          scores = await this.dispatch(
            scoresSource(batch, length, D, H, attnScale),
            [q, k, maskBuffer],
            maps,
            dispatchGroups(maps, 64),
          ),
          prob = await this.dispatch(
            softmaxSource(batch, length, H),
            [scores],
            maps,
            rowGroups(batch * H * length),
          );
        if (wantLayer(i)) {
          traces[`attention.${i}`] = { buffer: prob, n: maps };
          keep.add(prob);
        }
        const context = await this.dispatch(
          contextSource(batch, length, D, H, { stride: 3 * D, offset: 2 * D }),
          [prob, qkv],
          rows * D,
          dispatchGroups(rows * D, 64),
        );
        x = await residual(x, await linear(context, `${p}attn.out_proj`, D, D));
        const wide = await linear(
            await ln(x, `${p}ffn_ln`),
            `${p}ffn.fc1`,
            D,
            ffnHidden,
          ),
          act = await activate(wide, rows, ffnHidden);
        x = await residual(x, await linear(act, `${p}ffn.fc2`, activatedDim(ffnHidden), D));
        save(`block.${i}`, x, rows * D, D);
        keep.add(x);
        for (const t of Object.values(traces)) keep.add(t.buffer);
        this.releaseExcept(keep);
        keep.delete(x);
      }

      signal?.throwIfAborted();
      x = await ln(x, "final_ln");
      save("final_ln", x, rows * D, D);
      traces.$hidden = { buffer: x, n: rows * D };

      let headInput = x,
        headRowCount = rows;
      if (headRows) {
        const index = this.buffer(
          Uint32Array.from(headRows, (p, b) => b * length + p),
          true,
        );
        keep.add(index);
        headInput = await element(copyRowsSource(batch, D), [x, index], batch * D);
        headRowCount = batch;
      }
      let g = await linear(headInput, "head.fc", D, headHidden, headRowCount);
      saveHead("head.fc", g, headRowCount * headHidden, headHidden);
      g = await activate(g, headRowCount, headHidden);
      const actDim = activatedDim(headHidden);
      saveHead("head.act", g, headRowCount * actDim, actDim);
      g = await ln(g, "head.ln", { rows: headRowCount, dim: actDim });
      saveHead("head.ln", g, headRowCount * actDim, actDim);
      // Tied output projection: `g @ embed.weight^T + head.bias` (§2.1.4).
      const logits = await linear(
        g,
        "embed.weight",
        actDim,
        V,
        headRowCount,
        "head.bias",
      );
      saveHead("logits", logits, headRowCount * V, V);
      traces.$logits = { buffer: logits, n: headRowCount * V };

      const values = await this.readOutputs(traces, signal);
      signal?.throwIfAborted();
      const out = {
        tokens,
        formatted,
        batch,
        length,
        lengths: prepared
          ? Int32Array.of(prepared.unpaddedLength)
          : unpaddedLengths(tokens, batch, length),
        paddingMask: Uint8Array.from(padMask),
        hiddenStates: values.$hidden,
        logits: values.$logits,
        logitPositions: headRows,
        timingMs: (globalThis.performance?.now?.() ?? Date.now()) - started,
      };
      if (returnAttentions !== false)
        out.attentions = Array.from({ length: layers }, (_, i) =>
          values[`attention.${i}`],
        );
      if (returnIntermediates) {
        const { $hidden, $logits, ...rest } = values;
        out.intermediates = { tokens, ...rest };
      }
      return out;
    } finally {
      await this.end();
    }
  }

  /** Analytic `inv_freq`, uploaded once, for bundles that omit `rope.inv_freq`. */
  invFreqFallback(headDim) {
    if (!this.invFreq)
      this.invFreq = this.buffer(ropeInvFreq(headDim, this.config.rope_theta ?? 10000));
    return this.invFreq;
  }

  async run(input, options) {
    if (this.taskBusy) throw new Error("An inference task is already running");
    this.taskBusy = true;
    try {
      return await runTask(this, input, options);
    } finally {
      this.taskBusy = false;
    }
  }

  async batch(inputs, options) {
    if (this.taskBusy) throw new Error("An inference task is already running");
    this.taskBusy = true;
    try {
      return await runBatch(this, inputs, options);
    } finally {
      this.taskBusy = false;
    }
  }

  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const b of this.buffers) b.destroy();
    this.buffers.clear();
    this.temporary.clear();
    this.liveTemps.clear();
    this.pool.clear();
    this.weights = {};
    this.pipelines.clear();
    this.invFreq = undefined;
    if (this.ownsDevice) this.device.destroy();
  }
}

/**
 * Load an `ablang2-safetensors-v1` bundle onto the GPU.
 *
 * `baseUrl` holds `fp32/`, `fp16/` and `int8/` subdirectories. Pass `device` to
 * share a caller-owned device (it survives `destroy()`); otherwise the engine
 * requests and owns one.
 */
export async function createAbLang2Engine({
  baseUrl,
  precision = "int8",
  device,
  cache = "cache",
  useF16 = true,
  allowSoftwareFallback = false,
  signal,
  onProgress,
  read,
} = {}) {
  if (typeof baseUrl !== "string" || !baseUrl)
    throw new TypeError(
      "createAbLang2Engine requires a baseUrl containing fp32/, fp16/ and int8/ bundles",
    );
  if (!PRECISIONS.includes(precision))
    throw new RangeError(`Unknown precision: ${precision}`);
  signal?.throwIfAborted();
  const ownsDevice = !device;
  let info, adapter, hasF16;
  if (ownsDevice)
    ({ adapter, device, hasF16, info } = await requestWebGpuDevice({
      useF16,
      allowSoftwareFallback,
    }));
  const engine = new AbLang2WebGPU(device, { ownsDevice, useF16 });
  engine.adapter = adapter;
  engine.adapterInfo = info;
  engine.hasF16 = hasF16 ?? device.features.has("shader-f16");
  engine.precision = precision;
  try {
    const bundle = await loadWeights(`${baseUrl.replace(/\/$/, "")}/${precision}`, {
      read,
      cache,
      onProgress,
      signal,
      onTensor: (name, t) => engine.upload(name, t),
    });
    engine.config = bundle.config;
    engine.manifest = bundle.manifest;
    const missing = REQUIRED.filter((name) => !engine.weights[name]);
    if (missing.length) throw new Error(`Bundle is missing tensors: ${missing.join(", ")}`);
    return engine;
  } catch (e) {
    engine.destroy();
    throw e;
  }
}

export const createEngine = createAbLang2Engine;
