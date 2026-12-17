// CPU reference for IDPFold2's ProteinTransformerAF3 trunk, float64 arithmetic.
//
// Tokens are [10 registers] ++ [L residues]. The conditioning c is one vector per step: residue
// rows see c, register rows see c = 0. Each conditioned module (1 attention block and 6 experts
// per layer) therefore reduces to three 768-vectors per row type:
//
//   AdaLN(x, c)    = LN0(x) * gamma + beta,   gamma = sigmoid(Wg LN(c) + bg),  beta = Wb LN(c)
//   OutScale(y, c) = y * z,                   z     = sigmoid(Wz c + bz)
//
// and for c = 0, LN(0) = b_c exactly, so the register vectors are static.
//
// The pair bias comes in two interchangeable forms (`pairBias` option): 'table' evaluates the
// pair stack once per distinct (distance bin, relative position) input, 'dense' evaluates the
// literal [L, L, 512] pair representation.

import {
  REGISTER_PAIR_ROW, distanceBins, indexEmbedding, pairAdaLN, pairInitDense,
  pairInitTable, pairTableIndex, relPosCodes, sequenceInitRepr,
} from '../idpfold2/features.js';
import { timeEmbedding } from '../idpfold2/schedule.js';
import { toFloat32 } from '../weights/dequant.js';
import { denseWeight, layerNorm, linear, sigmoidInPlace, softmaxInPlace, swiglu } from './math.js';

/**
 * The weight upstream applies to BOTH routed experts of token `i`: entry `i` of the flattened
 * [N, top_k] normalized-weight array, i.e. the weight of token i >> 1, slot i & 1. See _moe.
 */
export function expertWeightOfToken(weights, i) {
  return weights[i];
}

export class IdpFold2Reference {
  /**
   * Binds every tensor of an IDPFold2 weight store exactly once.
   * options.pairBias: 'table' (default) or 'dense'; can be overridden per forward call.
   */
  constructor(store, { pairBias = 'table' } = {}) {
    if (store.model !== 'idpfold2') throw new Error(`IdpFold2Reference: weight set is for '${store.model}'`);
    const cfg = store.config;
    this.config = cfg;
    this.pairBias = pairBias;
    this.dim = cfg.token_dim;
    this.condDim = cfg.dim_cond;
    this.pairDim = cfg.pair_repr_dim;
    this.heads = cfg.nheads;
    this.headDim = this.dim / this.heads;
    this.numLayers = cfg.nlayers;
    this.numRegisters = cfg.num_registers;
    this.numExperts = cfg.n_experts;
    this.topK = cfg.n_activated_experts;
    if (this.topK !== 2) throw new Error('IdpFold2Reference: only top-2 expert routing is implemented');
    if (cfg.r_max !== 32 || cfg.xt_pair_dist_dim !== 64) throw new Error('IdpFold2Reference: unexpected pair feature sizes');

    const get = (name) => store.get(name);
    const vec = (name) => store.get(name).data;

    this.registers = toFloat32(get('registers'));
    this.embed3d = get('linear_3d_embed.weight');
    this.seqInit = {
      plmWeight: get('init_repr_factory.feat_creators.0.linear.weight'),
      plmBias: vec('init_repr_factory.feat_creators.0.linear.bias'),
      initWeight: get('init_repr_factory.linear_out.weight'),
    };
    this.condWeight = get('cond_factory.linear_out.weight');
    this.condTransitions = [1, 2].map((i) => ({
      swish: get(`transition_c_${i}.swish_linear.0.weight`),
      out: get(`transition_c_${i}.linear_out.weight`),
    }));

    const pb = 'pair_repr_builder.';
    this.pair = {
      initWeight: get(`${pb}init_repr_factory.linear_out.weight`),
      initNormW: vec(`${pb}init_repr_factory.ln_out.weight`),
      initNormB: vec(`${pb}init_repr_factory.ln_out.bias`),
      condWeight: get(`${pb}cond_factory.linear_out.weight`),
      condNormW: vec(`${pb}cond_factory.ln_out.weight`),
      condNormB: vec(`${pb}cond_factory.ln_out.bias`),
      adaNormW: vec(`${pb}adaln.norm_cond.weight`),
      adaNormB: vec(`${pb}adaln.norm_cond.bias`),
      gammaW: get(`${pb}adaln.to_gamma.0.weight`),
      gammaB: vec(`${pb}adaln.to_gamma.0.bias`),
      betaW: get(`${pb}adaln.to_beta.weight`),
    };

    // A conditioned module: AdaLN in front, OutScale behind.
    const condModule = (p) => {
      const mod = {
        normW: vec(`${p}adaln.norm_cond.weight`),
        normB: vec(`${p}adaln.norm_cond.bias`),
        gammaW: get(`${p}adaln.to_gamma.0.weight`),
        gammaB: vec(`${p}adaln.to_gamma.0.bias`),
        betaW: get(`${p}adaln.to_beta.weight`),
        zW: get(`${p}scale_output.to_adaln_zero_gamma.0.weight`),
        zB: vec(`${p}scale_output.to_adaln_zero_gamma.0.bias`),
      };
      mod.register = this._registerCondVectors(mod);
      return mod;
    };
    const expert = (p) => ({
      ...condModule(p),
      swish: get(`${p}transition.swish_linear.0.weight`),
      out: get(`${p}transition.linear_out.weight`),
    });

    this.layers = [];
    for (let i = 0; i < this.numLayers; i++) {
      const p = `transformer_layers.${i}.`;
      const a = `${p}mhba.mha.`;
      const layer = {
        attn: {
          ...condModule(`${p}mhba.`),
          nodeNormW: vec(`${a}node_norm.weight`),
          nodeNormB: vec(`${a}node_norm.bias`),
          qkvW: get(`${a}to_qkv.weight`),
          qkvB: vec(`${a}to_qkv.bias`),
          qNormW: vec(`${a}q_layer_norm.weight`),
          qNormB: vec(`${a}q_layer_norm.bias`),
          kNormW: vec(`${a}k_layer_norm.weight`),
          kNormB: vec(`${a}k_layer_norm.bias`),
          gateW: get(`${a}to_g.weight`),
          gateB: vec(`${a}to_g.bias`),
          outW: get(`${a}to_out_node.weight`),
          outB: vec(`${a}to_out_node.bias`),
          pairNormW: vec(`${a}pair_norm.weight`),
          pairNormB: vec(`${a}pair_norm.bias`),
          biasW: get(`${a}to_bias.weight`),
        },
        router: get(`${p}transition.router_linear.0.weight`),
        shared: expert(`${p}transition.shared_expert.`),
        experts: [],
      };
      for (let e = 0; e < this.numExperts; e++) layer.experts.push(expert(`${p}transition.experts.expert.${e}.`));
      this.layers.push(layer);
    }

    this.decoder = {
      normW: vec('coors_3d_decoder.0.weight'),
      normB: vec('coors_3d_decoder.0.bias'),
      weight: get('coors_3d_decoder.1.weight'),
    };

    // Tables PyTorch computed at export time, so the default path has no float32 trig mismatch.
    this.derived = {
      idxEmb: vec('derived.idx_emb'),
      ts: vec('derived.ts_log_p2_n200'),
      timeEmb: vec('derived.time_emb_n200'),
      distBinLimits: vec('derived.dist_bin_limits'),
    };

    this._buildPairTables();
  }

  // -------------------------------------------------------------------------------------------
  // Conditioning
  // -------------------------------------------------------------------------------------------

  /** { gamma, beta, z } of one module for a conditioning vector c (the literal AdaLN algebra). */
  condVectors(mod, c) {
    const nc = layerNorm(c, 1, this.condDim, mod.normW, mod.normB);
    return {
      gamma: sigmoidInPlace(linear(mod.gammaW, nc, 1, mod.gammaB)),
      beta: linear(mod.betaW, nc, 1),
      z: sigmoidInPlace(linear(mod.zW, c, 1, mod.zB)),
    };
  }

  /** The same three vectors for c = 0, using LN(0; w, b) = b and Wz 0 = 0. */
  _registerCondVectors(mod) {
    const bc = Float64Array.from(mod.normB);
    return {
      gamma: sigmoidInPlace(linear(mod.gammaW, bc, 1, mod.gammaB)),
      beta: linear(mod.betaW, bc, 1),
      z: sigmoidInPlace(Float64Array.from(mod.zB)),
    };
  }

  /** Every conditioned module, in the order [layer][attn, shared, expert 0..4]. */
  condModules() {
    return this.layers.map((layer) => [layer.attn, layer.shared, ...layer.experts]);
  }

  /** c = T2(T1(W_c temb)) with T(u) = W_out swiglu(W_sw u). */
  conditioning(temb) {
    let c = linear(this.condWeight, Float64Array.from(temb), 1);
    for (const t of this.condTransitions) {
      const hidden = linear(t.swish, c, 1);
      c = linear(t.out, swiglu(hidden, 1, hidden.length), 1);
    }
    return c;
  }

  /** gamma and beta of the pair AdaLN, shared by every pair. */
  pairConditioning(temb) {
    const p = this.pair;
    const D = this.pairDim;
    const cp = layerNorm(linear(p.condWeight, Float64Array.from(temb), 1), 1, D, p.condNormW, p.condNormB);
    const ncp = layerNorm(cp, 1, D, p.adaNormW, p.adaNormB);
    return {
      gamma: sigmoidInPlace(linear(p.gammaW, ncp, 1, p.gammaB)),
      beta: linear(p.betaW, ncp, 1),
    };
  }

  /** Time embedding: row `step` of the shipped table when given, else float32-emulated in JS. */
  timeEmbedding(t, step = null) {
    const E = this.config.t_emb_dim;
    if (step != null) {
      if (!(step >= 0 && step < this.derived.timeEmb.length / E)) throw new RangeError(`no shipped time embedding for step ${step}`);
      return this.derived.timeEmb.subarray(step * E, (step + 1) * E);
    }
    return timeEmbedding(t, E);
  }

  // -------------------------------------------------------------------------------------------
  // Pair bias
  // -------------------------------------------------------------------------------------------

  _buildPairTables() {
    const { pair, pairDim: D, heads: H, numLayers } = this;
    // Rn[u] = LN0(LN(W_pair feat(u))), u = bin * 66 + rel: independent of sequence and of t.
    this.pairTable = pairInitTable(pair.initWeight, pair.initNormW, pair.initNormB);
    // Per layer, fold the pair LayerNorm's affine into the bias projection:
    //   W_bias (LN0(P) * w_pn + b_pn) = (W_bias * w_pn) LN0(P) + W_bias b_pn
    const folded = new Float64Array(numLayers * H * D);
    const offset = new Float64Array(numLayers * H);
    this.layers.forEach(({ attn }, l) => {
      const w = toFloat32(attn.biasW);
      for (let h = 0; h < H; h++) {
        let c = 0;
        for (let k = 0; k < D; k++) {
          folded[(l * H + h) * D + k] = w[h * D + k] * attn.pairNormW[k];
          c += w[h * D + k] * attn.pairNormB[k];
        }
        offset[l * H + h] = c;
      }
    });
    this.pairBiasFolded = denseWeight('pair_bias_folded', folded, numLayers * H, D);
    this.pairBiasOffset = offset; // also the bias of any pair that touches a register
  }

  /** Pair representation after the pair AdaLN for table rows `rows`: Rn[u] * gamma + beta, [n, 512]. */
  pairReprRows(rows, pairCond) {
    return pairAdaLN(this.pairTable, this.pairDim, pairCond.gamma, pairCond.beta, rows, rows.length);
  }

  /**
   * Table form. Returns the attention bias of every layer as [layer][N, N, H]. Only the table
   * rows that occur in `bins` are evaluated.
   */
  _pairBiasTable(ctx, bins, pairCond) {
    const { pairDim: D, heads: H, numLayers, numRegisters: R } = this;
    const { L, N } = ctx;
    const u = pairTableIndex(bins, ctx.rel);
    const slot = new Int32Array(REGISTER_PAIR_ROW).fill(-1);
    const rows = [];
    for (let p = 0; p < u.length; p++) {
      if (slot[u[p]] < 0) {
        slot[u[p]] = rows.length;
        rows.push(u[p]);
      }
    }
    // Z[u] = LN0(Rn[u] * gamma + beta), then all layers and heads in one matmul.
    const z = this.pairReprRows(rows, pairCond);
    layerNorm(z, rows.length, D, null, null, z);
    const LH = numLayers * H;
    const table = linear(this.pairBiasFolded, z, rows.length, this.pairBiasOffset);

    const out = [];
    for (let l = 0; l < numLayers; l++) {
      const bias = new Float64Array(N * N * H);
      for (let i = 0; i < N; i++) {
        for (let j = 0; j < N; j++) {
          const o = (i * N + j) * H;
          if (i < R || j < R) {
            for (let h = 0; h < H; h++) bias[o + h] = this.pairBiasOffset[l * H + h];
          } else {
            const t = slot[u[(i - R) * L + (j - R)]] * LH + l * H;
            for (let h = 0; h < H; h++) bias[o + h] = table[t + h];
          }
        }
      }
      out.push(bias);
    }
    return out;
  }

  /** Literal dense pair representation after the pair AdaLN, [L * L, 512] (no registers). */
  densePairRepr(ctx, bins, pairCond) {
    const { pair, pairDim: D } = this;
    const r = pairInitDense(bins, ctx.rel, pair.initWeight, pair.initNormW, pair.initNormB);
    layerNorm(r, bins.length, D, null, null, r);
    return pairAdaLN(r, D, pairCond.gamma, pairCond.beta);
  }

  /**
   * Literal dense form: the pair representation is zero-padded for registers AFTER its AdaLN,
   * then each layer applies its own pair LayerNorm and bias projection to all N * N pairs.
   */
  _pairBiasDense(ctx, bins, pairCond) {
    const { pairDim: D, numRegisters: R } = this;
    const { L, N } = ctx;
    const repr = this.densePairRepr(ctx, bins, pairCond);
    const padded = new Float64Array(N * N * D);
    for (let i = 0; i < L; i++) {
      padded.set(repr.subarray(i * L * D, (i + 1) * L * D), ((i + R) * N + R) * D);
    }
    const normed = new Float64Array(N * N * D);
    return this.layers.map(({ attn }) => {
      layerNorm(padded, N * N, D, attn.pairNormW, attn.pairNormB, normed);
      return linear(attn.biasW, normed, N * N);
    });
  }

  // -------------------------------------------------------------------------------------------
  // Trunk
  // -------------------------------------------------------------------------------------------

  /**
   * Static per-sequence inputs.
   * @param seq  { aa, chain, ridx, brk } as returned by parseSequence
   * @param plm  ESM-2 embedding [L, 1280], chains concatenated
   */
  prepare(seq, plm) {
    const L = seq.aa.length;
    if (plm.length !== L * this.seqInit.plmWeight.cols) {
      throw new Error(`prepare: plm has ${plm.length} values for ${L} residues`);
    }
    const iemb = indexEmbedding(seq.ridx, this.config.idx_emb_dim, { table: this.derived.idxEmb });
    const sInit = sequenceInitRepr({ plm, aa: seq.aa, iemb, brk: seq.brk }, this.seqInit);
    const rel = relPosCodes(seq.ridx, seq.chain, this.config.r_max);
    return { L, N: L + this.numRegisters, seq, iemb, sInit, rel };
  }

  /** x * gamma + beta per row, with register rows using the static c = 0 vectors. */
  _modulate(ln0, N, mod, cond, rowIds = null) {
    const D = this.dim;
    const n = rowIds ? rowIds.length : N;
    const out = new Float64Array(n * D);
    for (let m = 0; m < n; m++) {
      const row = rowIds ? rowIds[m] : m;
      const { gamma, beta } = row < this.numRegisters ? mod.register : cond;
      const so = row * D;
      const oo = m * D;
      for (let k = 0; k < D; k++) out[oo + k] = ln0[so + k] * gamma[k] + beta[k];
    }
    return out;
  }

  _attention(x, N, attn, cond, bias) {
    const { dim: D, heads: H, headDim: dh, numRegisters: R } = this;
    const ln0 = layerNorm(x, N, D);
    const a = this._modulate(ln0, N, attn, cond);
    const n = layerNorm(a, N, D, attn.nodeNormW, attn.nodeNormB, a);
    const qkv = linear(attn.qkvW, n, N, attn.qkvB);
    const q = new Float64Array(N * D);
    const k = new Float64Array(N * D);
    const v = new Float64Array(N * D);
    for (let i = 0; i < N; i++) {
      const o = i * 3 * D;
      q.set(qkv.subarray(o, o + D), i * D);
      k.set(qkv.subarray(o + D, o + 2 * D), i * D);
      v.set(qkv.subarray(o + 2 * D, o + 3 * D), i * D);
    }
    layerNorm(q, N, D, attn.qNormW, attn.qNormB, q); // over the full 768 vector, not per head
    layerNorm(k, N, D, attn.kNormW, attn.kNormB, k);
    const gate = sigmoidInPlace(linear(attn.gateW, n, N, attn.gateB));

    const scale = dh ** -0.5;
    const merged = new Float64Array(N * D);
    const probs = new Float64Array(N);
    for (let h = 0; h < H; h++) {
      const ho = h * dh;
      for (let i = 0; i < N; i++) {
        const qo = i * D + ho;
        const bo = i * N * H + h;
        for (let j = 0; j < N; j++) {
          const ko = j * D + ho;
          let s = 0;
          for (let d = 0; d < dh; d++) s += q[qo + d] * k[ko + d];
          probs[j] = s * scale + bias[bo + j * H];
        }
        softmaxInPlace(probs, 0, N);
        for (let j = 0; j < N; j++) {
          const p = probs[j];
          const vo = j * D + ho;
          for (let d = 0; d < dh; d++) merged[qo + d] += p * v[vo + d];
        }
        for (let d = 0; d < dh; d++) merged[qo + d] *= gate[qo + d];
      }
    }
    const y = linear(attn.outW, merged, N, attn.outB);
    for (let i = 0; i < N; i++) {
      const z = i < R ? attn.register.z : cond.z;
      for (let d = 0; d < D; d++) y[i * D + d] *= z[d];
    }
    return y;
  }

  /** E(x) = OutScale(W2 swiglu(W1 AdaLN(x))) for the rows in `rowIds` (all rows when null). */
  _expert(ln0, N, exp, cond, rowIds = null) {
    const D = this.dim;
    const n = rowIds ? rowIds.length : N;
    const a = this._modulate(ln0, N, exp, cond, rowIds);
    const hidden = linear(exp.swish, a, n);
    const y = linear(exp.out, swiglu(hidden, n, exp.swish.rows), n);
    for (let m = 0; m < n; m++) {
      const z = (rowIds ? rowIds[m] : m) < this.numRegisters ? exp.register.z : cond.z;
      for (let d = 0; d < D; d++) y[m * D + d] *= z[d];
    }
    return y;
  }

  /**
   * Router: softmax(W_r x), top-2 (ties: lowest index first), weights normalized to sum to 1.
   * `minMargin` is the smallest relative gap (p2 - p3) / p2 over all tokens: how close any token
   * came to a different top-2 set.
   */
  route(x, N, router) {
    const E = this.numExperts;
    const probs = linear(router, x, N);
    const top2 = new Uint8Array(N * 2);
    const weights = new Float64Array(N * 2);
    let minMargin = Infinity;
    for (let i = 0; i < N; i++) {
      softmaxInPlace(probs, i * E, E);
      let e1 = 0;
      for (let e = 1; e < E; e++) if (probs[i * E + e] > probs[i * E + e1]) e1 = e;
      let e2 = -1;
      let e3 = -1;
      for (let e = 0; e < E; e++) {
        if (e === e1) continue;
        if (e2 < 0 || probs[i * E + e] > probs[i * E + e2]) {
          e3 = e2;
          e2 = e;
        } else if (e3 < 0 || probs[i * E + e] > probs[i * E + e3]) e3 = e;
      }
      const p1 = probs[i * E + e1];
      const p2 = probs[i * E + e2];
      top2[2 * i] = e1;
      top2[2 * i + 1] = e2;
      weights[2 * i] = p1 / (p1 + p2);
      weights[2 * i + 1] = p2 / (p1 + p2);
      if (e3 >= 0) minMargin = Math.min(minMargin, (p2 - probs[i * E + e3]) / p2);
    }
    return { probs, top2, weights, minMargin };
  }

  /**
   * MoE(x)_i = (E_shared(x_i) + 2 * omega_i * (E_e1(x_i) + E_e2(x_i))) / 3, where e1, e2 are token
   * i's top-2 experts. Only routed (token, expert) pairs are evaluated.
   *
   * omega_i is NOT token i's own normalized routing weight. Upstream's binned_scatter looks the
   * weight up with the TOKEN index in the flattened [N, 2] weight array
   * (`index_select(expert_weights, 0, indices)` with indices = slot // top_k), so both experts of
   * token i are scaled by the same number, weights.flat[i] = weight[i >> 1][i & 1]. The
   * checkpoint was trained with this, so it is part of the model and is reproduced literally
   * (`expertWeightOfToken`). The fixtures confirm it: per-slot weights are off by ~1e-2 relRMS
   * after one layer, this form agrees to ~1e-6.
   */
  _moe(x, N, layer, conds, taps, tag) {
    const D = this.dim;
    const routing = this.route(x, N, layer.router);
    const ln0 = layerNorm(x, N, D); // shared by all six experts
    const shared = this._expert(ln0, N, layer.shared, conds[1]);
    const routed = new Float64Array(N * D);
    for (let e = 0; e < this.numExperts; e++) {
      const rowIds = [];
      for (let i = 0; i < N; i++) {
        if (routing.top2[2 * i] === e || routing.top2[2 * i + 1] === e) rowIds.push(i);
      }
      if (!rowIds.length) continue;
      const y = this._expert(ln0, N, layer.experts[e], conds[2 + e], rowIds);
      for (let m = 0; m < rowIds.length; m++) {
        const o = rowIds[m] * D;
        const w = expertWeightOfToken(routing.weights, rowIds[m]);
        for (let d = 0; d < D; d++) routed[o + d] += w * y[m * D + d];
      }
    }
    const k = this.topK;
    for (let i = 0; i < routed.length; i++) routed[i] = (shared[i] + routed[i] * k) / (k + 1);
    if (taps) {
      taps[`${tag}.router_probs`] = routing.probs;
      taps[`${tag}.router_top2`] = routing.top2;
      taps[`${tag}.router_weights`] = routing.weights;
      taps[`${tag}.router_min_margin`] = routing.minMargin;
    }
    return routed;
  }

  /**
   * One network evaluation.
   *
   * @param ctx   from prepare()
   * @param x     coordinates [L, 3] in nm
   * @param temb  time embedding [256] (see timeEmbedding)
   * @param options.taps      object that receives intermediates under the fixture names:
   *                          c, dist_bin, layer<i>.attn_bias (N, N, H), layer<i>.x_attn,
   *                          layer<i>.router_probs / router_top2 / router_weights, layer<i>.x_out
   * @param options.pairBias  'table' | 'dense', overriding the constructor option
   * @returns the network output o (`coors_pred`) [L, 3] as a Float64Array
   */
  forward(ctx, x, temb, { taps = null, pairBias = this.pairBias } = {}) {
    const { dim: D, numRegisters: R } = this;
    const { L, N } = ctx;
    if (x.length !== 3 * L) throw new Error(`forward: x has ${x.length} values for ${L} residues`);

    const c = this.conditioning(temb);
    const pairCond = this.pairConditioning(temb);
    const bins = distanceBins(x, L, this.derived.distBinLimits);
    let biases;
    if (pairBias === 'table') biases = this._pairBiasTable(ctx, bins, pairCond);
    else if (pairBias === 'dense') biases = this._pairBiasDense(ctx, bins, pairCond);
    else throw new Error(`forward: unknown pairBias '${pairBias}'`);
    if (taps) {
      taps.c = c;
      taps.dist_bin = bins;
      taps.pair_cond = pairCond;
    }

    // tokens = registers ++ (W_3d x + s_init)
    const tokens = new Float64Array(N * D);
    tokens.set(this.registers);
    tokens.set(linear(this.embed3d, Float64Array.from(x, Math.fround), L), R * D);
    for (let i = 0; i < L * D; i++) tokens[R * D + i] += ctx.sInit[i];

    for (let l = 0; l < this.numLayers; l++) {
      const layer = this.layers[l];
      const conds = [layer.attn, layer.shared, ...layer.experts].map((mod) => this.condVectors(mod, c));
      const attn = this._attention(tokens, N, layer.attn, conds[0], biases[l]);
      for (let i = 0; i < tokens.length; i++) tokens[i] += attn[i];
      if (taps) {
        taps[`layer${l}.attn_bias`] = biases[l];
        taps[`layer${l}.x_attn`] = tokens.slice();
      }
      const moe = this._moe(tokens, N, layer, conds, taps, `layer${l}`);
      for (let i = 0; i < tokens.length; i++) tokens[i] += moe[i];
      if (taps) taps[`layer${l}.x_out`] = tokens.slice();
    }

    const residues = tokens.subarray(R * D);
    const out = linear(this.decoder.weight, layerNorm(residues, L, D, this.decoder.normW, this.decoder.normB), L);
    if (taps) taps.coors_pred = out;
    return out;
  }
}
