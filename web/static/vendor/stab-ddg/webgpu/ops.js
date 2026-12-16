import * as S from "./shaders.js";
import { checkAbort } from "../shared/loader.js";
const H = 128;
// WebGPU backend for shared/graph.js: every operation is a compute pass appended
// to one command encoder, submitted when a value is read back (once per decode).
// Tensors are { buffer, rows, cols, size, type }; buffers are pooled for the
// whole prediction and destroyed by dispose().
export class GPUOps {
  constructor(engine, options = {}) {
    this.engine = engine;
    this.device = engine.device;
    this.options = options;
    this.buffers = new Set();
    this.pool = [];
    this.staging = [];
    this.inputs = new Map();
    this.sequences = new Map();
    this.encoder = null;
    this.last = performance.now();
    this.disposed = false;
  }
  // ---- buffers --------------------------------------------------------------------
  alloc(rows, cols = 1, type = "f32") {
    if (this.disposed) throw new Error("GPUOps is disposed");
    const size = rows * cols * 4;
    this.engine.admit(size);
    // Best fit; a much larger buffer is left for the tensor that needs it.
    let best = -1;
    for (let i = 0; i < this.pool.length; i++) {
      const s = this.pool[i].size;
      if (s >= size && s <= 2 * size && (best < 0 || s < this.pool[best].size))
        best = i;
    }
    let buffer;
    if (best >= 0) buffer = this.pool.splice(best, 1)[0];
    else {
      buffer = this.engine.buffer(
        size,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        "transient",
      );
      this.buffers.add(buffer);
    }
    return { buffer, rows, cols, size, type, freed: false };
  }
  // Queue writes are not ordered with the passes still in the encoder, so those
  // are submitted before a pooled buffer is overwritten.
  upload(data, rows = data.length, cols = 1) {
    const t = this.alloc(rows, cols, data instanceof Float32Array ? "f32" : "i32");
    this.flush();
    this.device.queue.writeBuffer(t.buffer, 0, data.buffer, data.byteOffset, data.byteLength);
    return t;
  }
  zeros(rows, cols) {
    const t = this.alloc(rows, cols);
    this.commands().clearBuffer(t.buffer, 0, t.size);
    return t;
  }
  // Accepts a tensor or a decoder context (whose only own buffer is the rank).
  free(t) {
    if (!t) return;
    if (!t.buffer) return this.free(t.rank);
    if (t.freed || this.disposed) return;
    t.freed = true;
    this.pool.push(t.buffer);
  }
  commands() {
    return (this.encoder ??= this.device.createCommandEncoder());
  }
  flush() {
    if (!this.encoder) return;
    this.device.queue.submit([this.encoder.finish()]);
    this.encoder = null;
  }
  weight(name) {
    const w = this.engine.w[name];
    if (!w) throw new Error(`Missing weight: ${name}`);
    return w;
  }
  // ---- dispatch -------------------------------------------------------------------
  run(code, bindings, x, y) {
    // Shaders with exactly rounded arithmetic end with the zero uniform.
    if (code.includes("var<uniform>")) bindings = [...bindings, this.engine.opaque];
    const pipeline = this.engine.pipeline(code),
      group = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: bindings.map((t, binding) => ({
          binding,
          resource: { buffer: t.buffer, size: t.size },
        })),
      }),
      pass = this.commands().beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x, y);
    pass.end();
  }
  // `count` invocations along id.x; wraps into a second dimension when the
  // workgroup count exceeds the device limit (every shader bounds-checks id.x).
  dispatch(code, bindings, count) {
    const size = Number(/@workgroup_size\((\d+)\)/.exec(code)[1]),
      limit = this.device.limits.maxComputeWorkgroupsPerDimension;
    let x = Math.ceil(count / size),
      y = 1;
    if (x > limit) {
      y = Math.ceil(x / limit);
      if (y > limit) throw new Error("Compute dispatch exceeds device limits");
      code = code.replaceAll("id.x", `(id.x+id.y*${limit * size}u)`);
      x = limit;
    }
    this.run(code, bindings, x, y);
  }
  // ---- inputs ---------------------------------------------------------------------
  inputFor(input) {
    let g = this.inputs.get(input);
    if (!g) {
      g = {
        X: this.upload(Float32Array.from(input.X), input.length, 12),
        mask: this.upload(Float32Array.from(input.mask)),
        residue: this.upload(Int32Array.from(input.residue_idx)),
        chain: this.upload(Int32Array.from(input.chain_encoding_all)),
      };
      this.inputs.set(input, g);
    }
    return g;
  }
  sequence(S) {
    let t = this.sequences.get(S);
    if (!t) this.sequences.set(S, (t = this.upload(Int32Array.from(S))));
    return t;
  }
  // ---- features -------------------------------------------------------------------
  coordinates(input, noise) {
    const g = this.inputFor(input),
      L = input.length,
      xyz = this.alloc(L, 15);
    if (noise) {
      const n = this.upload(Float32Array.from(noise), L, 12);
      this.dispatch(S.xyzShader(true), [g.X, n, xyz], L);
      this.free(n);
    } else this.dispatch(S.xyzShader(false), [g.X, xyz], L);
    return xyz;
  }
  distances(xyz, input) {
    const L = input.length,
      dist = this.alloc(L, L);
    this.dispatch(S.distanceShader(L), [xyz, this.inputFor(input).mask, dist], L);
    return dist;
  }
  // Row-wise k smallest of values [rows, n] in torch.topk order.
  topk(values, K) {
    const indices = this.alloc(values.rows, K, "i32");
    this.dispatch(S.topkShader(values.cols, K), [values, indices], values.rows);
    return indices;
  }
  geometry(input, noise) {
    const L = input.length,
      K = Math.min(48, L);
    // Admission of the largest tensors of this structure (the complex comes
    // first) before any of its buffers or dispatches exist.
    for (const size of [L * L * 4, L * K * 416 * 4, L * K * 512 * 4])
      this.engine.admit(size);
    const g = this.inputFor(input),
      xyz = this.coordinates(input, noise),
      dist = this.distances(xyz, input),
      indices = this.topk(dist, K),
      geometry = this.alloc(L * K, 416);
    this.dispatch(
      S.geometryShader(L, K),
      [
        xyz,
        dist,
        indices,
        g.residue,
        g.chain,
        this.weight("features.embeddings.linear.weight"),
        this.weight("features.embeddings.linear.bias"),
        geometry,
      ],
      L * K * 26,
    );
    this.free(xyz);
    this.free(dist);
    return { geometry, indices };
  }
  // ---- layers ---------------------------------------------------------------------
  dense(x, name, activation = "none") {
    const w = this.weight(name + ".weight"),
      [O, I] = w.shape,
      gelu = activation === "gelu";
    if (w.shape.length !== 2 || I !== x.cols)
      throw new Error(`Weight shape mismatch: ${name}`);
    const out = this.alloc(x.rows, O),
      bindings = [x, w, this.engine.w[name + ".bias"] ?? this.engine.zero(O)];
    if (w.dtype === "I8") bindings.push(w.scale);
    if (gelu) bindings.push(this.engine.gelu);
    bindings.push(out);
    this.run(
      S.denseShader(I, O, w.dtype, gelu, this.engine.useF16),
      bindings,
      Math.ceil(O / 8),
      Math.ceil(x.rows / 8),
    );
    return out;
  }
  // LayerNorm(x + delta), optionally multiplied by the residue mask.
  norm(x, delta, name, input) {
    if (x.cols !== H) throw new Error(`LayerNorm width mismatch: ${name}`);
    const out = this.alloc(x.rows, H),
      bindings = [x];
    if (delta) bindings.push(delta);
    bindings.push(this.weight(name + ".weight"), this.weight(name + ".bias"));
    if (input) bindings.push(this.inputFor(input).mask);
    bindings.push(out);
    this.dispatch(S.normShader(!!delta, !!input), bindings, x.rows);
    return out;
  }
  // gelu(Wb(gelu(Wa [h_V_i, h_E_ij, h_V_j] + ba)) + bb), one row per edge.
  encoderMessage(nodes, edges, indices, prefix, first, second) {
    const L = nodes.rows,
      K = indices.cols,
      joined = this.alloc(L * K, 3 * H);
    this.dispatch(S.concatShader(L, K), [nodes, edges, indices, joined], L * K * 96);
    const hidden = this.dense(joined, `${prefix}.${first}`, "gelu");
    this.free(joined);
    const out = this.dense(hidden, `${prefix}.${second}`, "gelu");
    this.free(hidden);
    return out;
  }
  // sum_k m_ik (W x_ik + b) / 30; m_ik = mask_i * mask_j when masked (encoder).
  aggregate(x, name, indices, input, masked) {
    const L = indices.rows,
      K = indices.cols,
      message = this.dense(x, name),
      out = this.alloc(L, H);
    this.dispatch(
      S.reduceShader(L, K, masked),
      masked
        ? [message, indices, this.inputFor(input).mask, out]
        : [message, out],
      L * H,
    );
    this.free(message);
    return out;
  }
  embed(sequence, name) {
    const out = this.alloc(sequence.length, H);
    this.dispatch(
      S.embedShader(),
      [this.sequence(sequence), this.weight(name), out],
      sequence.length * 32,
    );
    return out;
  }
  // The decoder context of one decoding order: only the ranks are uploaded, the
  // autoregressive masks are evaluated inside arDecodeConcatShader.
  context(nodes, edges, indices, rank, input) {
    return { nodes, edges, indices, input, rank: this.upload(Int32Array.from(rank)) };
  }
  // gelu(W2(gelu(W1 [h_V_i, mask_bw*[h_E, h_S_j, h_V_j] + h_EXV_encoder_fw] + b1)) + b2)
  decoderMessage(ctx, layer, nodes, embedding) {
    const L = nodes.rows,
      K = ctx.indices.cols,
      prefix = `decoder_layers.${layer}`,
      joined = this.alloc(L * K, 4 * H);
    this.dispatch(
      S.arDecodeConcatShader(L, K),
      [
        nodes,
        ctx.edges,
        ctx.indices,
        embedding,
        ctx.nodes,
        ctx.rank,
        this.inputFor(ctx.input).mask,
        joined,
      ],
      L * K * H,
    );
    const hidden = this.dense(joined, prefix + ".W1", "gelu");
    this.free(joined);
    const out = this.dense(hidden, prefix + ".W2", "gelu");
    this.free(hidden);
    return out;
  }
  logSoftmax(x) {
    if (x.cols !== 21) throw new Error("logSoftmax expects 21 tokens");
    const out = this.alloc(x.rows, 21);
    this.dispatch(S.logSoftmaxShader(x.rows), [x, out], x.rows);
    return out;
  }
  // dG = sum_i log_probs[i, S_i], reduced on the GPU and read back as one float.
  async score(logProbs, sequence) {
    const out = this.alloc(1);
    this.dispatch(
      S.dgReduceShader(logProbs.rows),
      [logProbs, this.sequence(sequence), out],
      1,
    );
    const value = (await this.read(out))[0];
    this.free(out);
    return value;
  }
  // ---- readback -------------------------------------------------------------------
  async read(t) {
    this.engine.admit(t.size, false);
    let staging = this.staging.find((b) => b.size === t.size);
    if (staging) this.staging.splice(this.staging.indexOf(staging), 1);
    else {
      staging = this.engine.buffer(
        t.size,
        GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        "transient",
      );
      this.buffers.add(staging);
    }
    this.commands().copyBufferToBuffer(t.buffer, 0, staging, 0, t.size);
    this.flush();
    await staging.mapAsync(GPUMapMode.READ, 0, t.size);
    if (this.disposed) throw new Error("GPUOps is disposed");
    const data = staging.getMappedRange(0, t.size).slice(0);
    staging.unmap();
    this.staging.push(staging);
    checkAbort(this.options.signal);
    this.engine.ensureAlive();
    return t.type === "i32" ? new Int32Array(data) : new Float32Array(data);
  }
  // Intermediate tensors are read back on request (returnIntermediates).
  trace(t) {
    return this.read(t);
  }
  // Abort/progress point; yields to the event loop now and then so that an
  // AbortSignal fired by a timer or a message can be observed.
  async checkpoint(info) {
    checkAbort(this.options.signal);
    this.engine.ensureAlive();
    if (info) this.options.onProgress?.(info);
    const now = performance.now();
    if (now - this.last > 50) {
      await new Promise((resolve) => setTimeout(resolve, 0));
      this.last = performance.now();
      checkAbort(this.options.signal);
      this.engine.ensureAlive();
    }
  }
  // Destroys every buffer of this prediction; pending passes are dropped.
  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    for (const b of this.buffers) this.engine.release(b);
    this.buffers.clear();
    this.pool = [];
    this.staging = [];
    this.inputs.clear();
    this.sequences.clear();
    this.encoder = null;
    this.engine.live?.delete(this);
  }
  destroy() {
    this.dispose();
  }
}
