// CPU reference for the ESM-2 650M encoder (fair-esm `esm2_t33_650M_UR50D`), float64 arithmetic.
//
//   x = E[tokens] * 0.88                     token dropout rescale; the port never emits <mask>
//   33 x:  y = LN(x);  q = (Wq y + bq) / 8;  k = Wk y + bk;  v = Wv y + bv
//          q, k <- RoPE;  x += Wo (softmax(q k^T) v) + bo
//          x += W2 gelu(W1 LN(x) + b1) + b2
//   x = LN(x);  embedding = x[1 : L + 1]

import { encode, assertAlphabet } from '../esm2/tokenizer.js';
import { toFloat32 } from '../weights/dequant.js';
import { geluInPlace, layerNorm, linear, softmaxInPlace } from './math.js';

const PREFIX = 'encoder.sentence_encoder.';

export class Esm2Reference {
  /** Binds every tensor of an ESM-2 weight store exactly once. */
  constructor(store) {
    if (store.model !== 'esm2') throw new Error(`Esm2Reference: weight set is for '${store.model}'`);
    const cfg = store.config;
    assertAlphabet(cfg);
    this.config = cfg;
    this.numLayers = cfg.num_layers;
    this.dim = cfg.embed_dim;
    this.heads = cfg.attention_heads;
    this.headDim = cfg.head_dim;
    if (this.heads * this.headDim !== this.dim) throw new Error('Esm2Reference: heads * head_dim != embed_dim');
    this.embedScale = Math.fround(cfg.token_dropout ? cfg.embed_scale_at_inference : 1);

    const get = (name) => store.get(PREFIX + name);
    const vec = (name) => get(name).data;
    this.embedTokens = toFloat32(get('embed_tokens.weight'));
    this.layers = [];
    for (let i = 0; i < this.numLayers; i++) {
      const p = `layers.${i}.`;
      this.layers.push({
        attnNormW: vec(`${p}self_attn_layer_norm.weight`),
        attnNormB: vec(`${p}self_attn_layer_norm.bias`),
        qW: get(`${p}self_attn.q_proj.weight`),
        qB: vec(`${p}self_attn.q_proj.bias`),
        kW: get(`${p}self_attn.k_proj.weight`),
        kB: vec(`${p}self_attn.k_proj.bias`),
        vW: get(`${p}self_attn.v_proj.weight`),
        vB: vec(`${p}self_attn.v_proj.bias`),
        outW: get(`${p}self_attn.out_proj.weight`),
        outB: vec(`${p}self_attn.out_proj.bias`),
        finalNormW: vec(`${p}final_layer_norm.weight`),
        finalNormB: vec(`${p}final_layer_norm.bias`),
        fc1W: get(`${p}fc1.weight`),
        fc1B: vec(`${p}fc1.bias`),
        fc2W: get(`${p}fc2.weight`),
        fc2B: vec(`${p}fc2.bias`),
      });
    }
    this.afterNormW = vec('emb_layer_norm_after.weight');
    this.afterNormB = vec('emb_layer_norm_after.bias');
    // The exporter stores the checkpoint's own inv_freq buffer (identical in all 33 layers).
    this.invFreq = store.get('derived.rot_inv_freq').data;
    if (this.invFreq.length * 2 !== this.headDim) throw new Error('Esm2Reference: inv_freq does not match head_dim');
  }

  /** cos / sin tables [T, headDim / 2]; the angle pos * inv_freq is formed in float32 as upstream. */
  _rotaryTables(T) {
    const half = this.invFreq.length;
    const cos = new Float64Array(T * half);
    const sin = new Float64Array(T * half);
    for (let pos = 0; pos < T; pos++) {
      for (let m = 0; m < half; m++) {
        const angle = Math.fround(pos * this.invFreq[m]);
        cos[pos * half + m] = Math.cos(angle);
        sin[pos * half + m] = Math.sin(angle);
      }
    }
    return { cos, sin };
  }

  /** In place: z * cos + rotate_half(z) * sin per head, rotate_half([z1, z2]) = [-z2, z1]. */
  _rotate(z, T, { cos, sin }) {
    const half = this.headDim >> 1;
    for (let pos = 0; pos < T; pos++) {
      for (let h = 0; h < this.heads; h++) {
        const o = pos * this.dim + h * this.headDim;
        for (let m = 0; m < half; m++) {
          const c = cos[pos * half + m];
          const s = sin[pos * half + m];
          const z1 = z[o + m];
          const z2 = z[o + half + m];
          z[o + m] = z1 * c - z2 * s;
          z[o + half + m] = z2 * c + z1 * s;
        }
      }
    }
  }

  _attention(q, k, v, T) {
    const { dim: D, heads: H, headDim: dh } = this;
    const out = new Float64Array(T * D);
    const probs = new Float64Array(T);
    for (let h = 0; h < H; h++) {
      const ho = h * dh;
      for (let i = 0; i < T; i++) {
        const qo = i * D + ho;
        for (let j = 0; j < T; j++) {
          const ko = j * D + ho;
          let s = 0;
          for (let d = 0; d < dh; d++) s += q[qo + d] * k[ko + d];
          probs[j] = s;
        }
        softmaxInPlace(probs, 0, T);
        for (let j = 0; j < T; j++) {
          const a = probs[j];
          const vo = j * D + ho;
          for (let d = 0; d < dh; d++) out[qo + d] += a * v[vo + d];
        }
      }
    }
    return out;
  }

  /**
   * Runs the encoder on one token sequence (as produced by the tokenizer).
   *
   * `taps` is an optional object that receives intermediate hidden states, all [T, dim]:
   * `embed` (after the 0.88 scale), `h<n>` after layer n for each n in `tapLayers`,
   * `h<numLayers>_pre_ln` before the final LayerNorm and `h<numLayers>` after it.
   * Returns the final hidden state [T, dim] as a Float64Array.
   */
  forward(tokens, { taps = null, tapLayers = [] } = {}) {
    const T = tokens.length;
    const D = this.dim;
    const x = new Float64Array(T * D);
    for (let i = 0; i < T; i++) {
      const tok = tokens[i];
      if (!(tok >= 0 && tok < this.embedTokens.length / D)) throw new RangeError(`ESM-2 token ${tok} out of range`);
      for (let d = 0; d < D; d++) x[i * D + d] = Math.fround(this.embedTokens[tok * D + d] * this.embedScale);
    }
    if (taps) taps.embed = x.slice();

    const rotary = this._rotaryTables(T);
    const scaling = this.headDim ** -0.5;
    const y = new Float64Array(T * D);
    for (let l = 0; l < this.numLayers; l++) {
      const w = this.layers[l];
      layerNorm(x, T, D, w.attnNormW, w.attnNormB, y);
      const q = linear(w.qW, y, T, w.qB);
      for (let i = 0; i < q.length; i++) q[i] *= scaling;
      const k = linear(w.kW, y, T, w.kB);
      const v = linear(w.vW, y, T, w.vB);
      this._rotate(q, T, rotary);
      this._rotate(k, T, rotary);
      const attn = linear(w.outW, this._attention(q, k, v, T), T, w.outB);
      for (let i = 0; i < x.length; i++) x[i] += attn[i];

      layerNorm(x, T, D, w.finalNormW, w.finalNormB, y);
      const ffn = linear(w.fc2W, geluInPlace(linear(w.fc1W, y, T, w.fc1B)), T, w.fc2B);
      for (let i = 0; i < x.length; i++) x[i] += ffn[i];

      if (taps && tapLayers.includes(l + 1) && l + 1 < this.numLayers) taps[`h${l + 1}`] = x.slice();
    }
    if (taps) taps[`h${this.numLayers}_pre_ln`] = x.slice();
    layerNorm(x, T, D, this.afterNormW, this.afterNormB, x);
    if (taps) taps[`h${this.numLayers}`] = x.slice();
    return x;
  }

  /**
   * Layer-33 embedding of one chain: tokenizes, runs the encoder and drops <cls> / <eos>.
   * Returns a Float32Array [L, dim].
   */
  embed(sequence, options) {
    const tokens = encode(sequence);
    const hidden = this.forward(tokens, options);
    return Float32Array.from(hidden.subarray(this.dim, (tokens.length - 1) * this.dim));
  }

  /**
   * Embeds each chain independently and concatenates, as upstream does for multimers.
   * Identical chains share one encoder run. Returns a Float32Array [sum L_c, dim].
   */
  embedChains(chains) {
    const cache = new Map();
    const parts = chains.map((seq) => {
      if (!cache.has(seq)) cache.set(seq, this.embed(seq));
      return cache.get(seq);
    });
    const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0;
    for (const p of parts) {
      out.set(p, o);
      o += p.length;
    }
    return out;
  }
}
