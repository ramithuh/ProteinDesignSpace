// ESM-2 650M encoder (fair-esm `esm2_t33_650M_UR50D`) on WebGPU.
//
//   x = E[tokens] * 0.88                     token dropout rescale; the port never emits <mask>
//   33 x:  y = LN(x);  q = (Wq y + bq) / 8;  k = Wk y + bk;  v = Wv y + bv
//          q, k <- RoPE;  x += Wo (softmax(q k^T) v) + bo
//          x += W2 gelu(W1 LN(x) + b1) + b2
//   x = LN(x);  embedding = x[1 : L + 1]
//
// Same algebra as the CPU reference (src/reference/esm2-ref.js). The INT8 matrices of a layer
// sit in one packed buffer, every small vector of the model in one float buffer V. The token
// embedding lookup and the rotary angle tables are computed on the CPU, the latter from the
// checkpoint's own inv_freq with the angle formed in float32 as upstream does.

import { PackedUpload, Readback } from '../gpu/buffers.js';
import { VecTable, createOp, encodeOps, tapOp } from '../gpu/kernel.js';
import { pairBiasAttn, ropeApply } from '../gpu/kernels/attention.wgsl.js';
import { matmul, matmulSpec } from '../gpu/kernels/matmul.wgsl.js';
import { ln } from '../gpu/kernels/norms.wgsl.js';
import { toFloat32 } from '../weights/dequant.js';
import { assertAlphabet, encode } from './tokenizer.js';

const PREFIX = 'encoder.sentence_encoder.';
const ceil = Math.ceil;
/** Layers submitted between two waits for the queue to drain. */
const LAYERS_PER_WAIT = 8;

export class Esm2Gpu {
  /** Uploads an ESM-2 weight store, binding every tensor exactly once. The store can be dropped afterwards. */
  constructor(gpu, store) {
    if (store.model !== 'esm2') throw new Error(`Esm2Gpu: weight set is for '${store.model}'`);
    const cfg = store.config;
    assertAlphabet(cfg);
    this.gpu = gpu;
    this.config = cfg;
    this.numLayers = cfg.num_layers;
    this.dim = cfg.embed_dim;
    this.heads = cfg.attention_heads;
    this.headDim = cfg.head_dim;
    this.ffnDim = cfg.ffn_dim;
    if (this.heads * this.headDim !== this.dim) throw new Error('Esm2Gpu: heads * head_dim != embed_dim');
    if (this.dim % 4 || this.ffnDim % 4 || this.headDim % 8) throw new Error('Esm2Gpu: feature sizes must be multiples of 4');
    this.embedScale = Math.fround(cfg.token_dropout ? cfg.embed_scale_at_inference : 1);

    const { dim: D, ffnDim: F } = this;
    const scope = gpu.buffers.scope('esm2');
    this.scope = scope;
    const vt = new VecTable();
    const get = (name) => store.get(PREFIX + name);
    const vec = (name) => get(name).data;
    const int8 = (name, rows, cols) => {
      const tensor = get(name);
      if (tensor.dtype !== 'int8' || tensor.rows !== rows || tensor.colsPadded !== cols) {
        throw new Error(`Esm2Gpu: ${tensor.name} is not an int8 [${rows}, ${cols}] matrix`);
      }
      return tensor;
    };

    this.embedTokens = toFloat32(get('embed_tokens.weight'));
    this.W = [];
    this.off = { layers: [] };
    for (let i = 0; i < this.numLayers; i++) {
      const p = `layers.${i}.`;
      const pack = new PackedUpload();
      const lo = {};
      lo.attnNormW = vt.add(vec(`${p}self_attn_layer_norm.weight`));
      lo.attnNormB = vt.add(vec(`${p}self_attn_layer_norm.bias`));
      // q, k and v read the same input: one [3D, D] matmul
      const qkv = ['q', 'k', 'v'].map((n) => int8(`${p}self_attn.${n}_proj.weight`, D, D));
      lo.qkv = pack.add(qkv[0].data);
      pack.add(qkv[1].data);
      pack.add(qkv[2].data);
      lo.qkvScale = vt.addAll(qkv.map((w) => w.scale));
      lo.qkvBias = vt.addAll(['q', 'k', 'v'].map((n) => vec(`${p}self_attn.${n}_proj.bias`)));
      const out = int8(`${p}self_attn.out_proj.weight`, D, D);
      lo.out = pack.add(out.data);
      lo.outScale = vt.add(out.scale);
      lo.outBias = vt.add(vec(`${p}self_attn.out_proj.bias`));
      lo.finalNormW = vt.add(vec(`${p}final_layer_norm.weight`));
      lo.finalNormB = vt.add(vec(`${p}final_layer_norm.bias`));
      const fc1 = int8(`${p}fc1.weight`, F, D);
      lo.fc1 = pack.add(fc1.data);
      lo.fc1Scale = vt.add(fc1.scale);
      lo.fc1Bias = vt.add(vec(`${p}fc1.bias`));
      const fc2 = int8(`${p}fc2.weight`, D, F);
      lo.fc2 = pack.add(fc2.data);
      lo.fc2Scale = vt.add(fc2.scale);
      lo.fc2Bias = vt.add(vec(`${p}fc2.bias`));
      this.W.push(pack.upload(scope, `layer${i}`));
      this.off.layers.push(lo);
    }
    this.off.afterNormW = vt.add(vec('emb_layer_norm_after.weight'));
    this.off.afterNormB = vt.add(vec('emb_layer_norm_after.bias'));
    // The exporter stores the checkpoint's own inv_freq buffer (identical in all 33 layers).
    this.invFreq = store.get('derived.rot_inv_freq').data;
    if (this.invFreq.length * 2 !== this.headDim) throw new Error('Esm2Gpu: inv_freq does not match head_dim');

    store.assertFullyBound();
    this.bindingReport = store.bindingReport();
    this.V = scope.upload(vt.build(), 'vectors');
    this.weightBytes = scope.liveBytes;
  }

  /** [T][cos (headDim / 2), sin (headDim / 2)]; the angle pos * inv_freq is formed in float32 as upstream. */
  _rotaryTable(T) {
    const half = this.invFreq.length;
    const rot = new Float32Array(T * 2 * half);
    for (let pos = 0; pos < T; pos++) {
      for (let m = 0; m < half; m++) {
        const angle = Math.fround(pos * this.invFreq[m]);
        rot[pos * 2 * half + m] = Math.cos(angle);
        rot[pos * 2 * half + half + m] = Math.sin(angle);
      }
    }
    return rot;
  }

  /**
   * Runs the encoder on one token sequence (as produced by the tokenizer).
   *
   * `taps` names hidden states to read back besides the result, all [T, dim]: `h<n>` after
   * layer n (n < numLayers) and `h<numLayers>_pre_ln` before the final LayerNorm.
   * Returns { hidden: Float32Array [T, dim], taps, ms }.
   */
  async forward(tokens, { taps = [] } = {}) {
    const { gpu, dim: D, ffnDim: F, heads: H, headDim, numLayers: NL, V } = this;
    const { device } = gpu;
    const T = tokens.length;
    const d4 = D / 4;
    const x0 = new Float32Array(T * D);
    for (let i = 0; i < T; i++) {
      const tok = tokens[i];
      if (!(tok >= 0 && tok < this.embedTokens.length / D)) throw new RangeError(`ESM-2 token ${tok} out of range`);
      for (let d = 0; d < D; d++) x0[i * D + d] = Math.fround(this.embedTokens[tok * D + d] * this.embedScale);
    }

    const t0 = performance.now();
    const scope = gpu.buffers.scope('esm2.forward');
    try {
      const b = {
        X: scope.upload(x0, 'X'),
        HN: scope.storage(4 * T * D, 'HN'),
        QKV: scope.storage(4 * T * 3 * D, 'QKV'),
        AO: scope.storage(4 * T * D, 'AO'),
        FH: scope.storage(4 * T * F, 'FH'),
        ROT: scope.upload(this._rotaryTable(T), 'ROT'),
      };
      const wanted = new Set(taps);
      const readback = new Readback(gpu.buffers);
      const op = (kernel, spec) => createOp(gpu, scope, kernel, spec);
      const norm = (label, X, Y, w, bias) => op(ln, {
        label,
        params: { M: T, d4, x_stride4: d4, y_stride4: d4, w_off4: w, b_off4: bias },
        buffers: { X, V, Y },
        dispatch: [ceil(T / 16)],
      });
      const mm = (spec) => op(matmul, matmulSpec({ V, M: T, ...spec }));

      for (let l = 0; l < NL; l++) {
        const lo = this.off.layers[l];
        const W = this.W[l];
        const tag = `layer${l}`;
        const ops = [
          norm(`${tag}.attn_ln`, b.X, b.HN, lo.attnNormW, lo.attnNormB),
          mm({
            label: `${tag}.qkv`, K: D, R: 3 * D, X: b.HN, W, Y: b.QKV, bias: true,
            params: { w_off: lo.qkv, s_off4: lo.qkvScale, b_off4: lo.qkvBias },
          }),
          op(ropeApply, {
            label: `${tag}.rope`,
            defines: { HEAD_DIM: headDim },
            params: { T, heads: H, stride4: 3 * d4, q_off4: 0, k_off4: d4, q_scale: headDim ** -0.5 },
            buffers: { ROT: b.ROT, Y: b.QKV },
            dispatch: [ceil(T / 8), ceil(H / 8)],
          }),
          op(pairBiasAttn, {
            label: `${tag}.attn`,
            defines: { HEAD_DIM: headDim, BIAS: 'none', GATE: false },
            params: { N: T, heads: H, stride4: 3 * d4, q_off4: 0, k_off4: d4, v_off4: 2 * d4, o_stride4: d4, scale: 1 },
            buffers: { QKV: b.QKV, O: b.AO },
            dispatch: [ceil(T / 8), ceil(H / 4)],
          }),
          mm({
            label: `${tag}.attn_out`, K: D, R: D, X: b.AO, W, Y: b.X, bias: true, epi: 'residual',
            params: { w_off: lo.out, s_off4: lo.outScale, b_off4: lo.outBias },
          }),
          norm(`${tag}.ffn_ln`, b.X, b.HN, lo.finalNormW, lo.finalNormB),
          mm({
            label: `${tag}.fc1`, K: D, R: F, X: b.HN, W, Y: b.FH, bias: true, act: 'gelu_erf',
            params: { w_off: lo.fc1, s_off4: lo.fc1Scale, b_off4: lo.fc1Bias },
          }),
          mm({
            label: `${tag}.fc2`, K: F, R: D, X: b.FH, W, Y: b.X, bias: true, epi: 'residual',
            params: { w_off: lo.fc2, s_off4: lo.fc2Scale, b_off4: lo.fc2Bias },
          }),
        ];
        const name = l + 1 < NL ? `h${l + 1}` : `h${NL}_pre_ln`;
        if (wanted.has(name)) ops.push(tapOp(name, b.X, 4 * T * D));
        if (l + 1 === NL) {
          ops.push(norm('after_ln', b.X, b.HN, this.off.afterNormW, this.off.afterNormB));
          ops.push(tapOp('hidden', b.HN, 4 * T * D));
        }
        const encoder = device.createCommandEncoder();
        encodeOps(encoder, ops, readback);
        device.queue.submit([encoder.finish()]);
        if ((l + 1) % LAYERS_PER_WAIT === 0) await device.queue.onSubmittedWorkDone();
      }
      const { hidden, ...rest } = await readback.read();
      return { hidden, taps: rest, ms: performance.now() - t0 };
    } finally {
      scope.destroyAll();
    }
  }

  /**
   * Layer-33 embedding of one chain: tokenizes, runs the encoder and drops <cls> / <eos>.
   * Returns a Float32Array [L, dim].
   */
  async embed(sequence, options) {
    const tokens = encode(sequence);
    const { hidden } = await this.forward(tokens, options);
    return hidden.slice(this.dim, (tokens.length - 1) * this.dim);
  }

  /**
   * Embeds each chain independently and concatenates, as upstream does for multimers.
   * Identical chains share one encoder run. Returns a Float32Array [sum L_c, dim].
   */
  async embedChains(chains) {
    const cache = new Map();
    const parts = [];
    for (const seq of chains) {
      if (!cache.has(seq)) cache.set(seq, await this.embed(seq));
      parts.push(cache.get(seq));
    }
    const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0;
    for (const p of parts) {
      out.set(p, o);
      o += p.length;
    }
    return out;
  }

  /** Destroys every weight buffer. Activations are released at the end of each forward call. */
  dispose() {
    this.scope.destroyAll();
  }
}
