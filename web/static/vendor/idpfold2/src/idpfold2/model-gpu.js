// IDPFold2's ProteinTransformerAF3 trunk on WebGPU.
//
// The algebra is the CPU reference's (src/reference/idpfold2-ref.js): per-step conditioning
// collapsed to three vectors per conditioned module and row type, the pair bias as a 4225-row
// table, experts evaluated only for routed (token, expert) pairs. What differs is where state
// lives:
//
//   model  weights. One packed buffer per layer, one for the small matrices, and one float
//          buffer V holding every small vector (row scales, biases, norm weights, ...)
//   ctx    one prepared sequence: its static inputs, all activations, and the op list of a step
//   run    one sampling schedule loaded into a ctx: per-step table, time embeddings, noise
//
// A sampling step is a fixed list of dispatches that reads the step index from a GPU-side
// counter, so any number of steps can be encoded back to back without touching the CPU.

import { PackedUpload, Readback, writeTyped } from '../gpu/buffers.js';
import { VecTable, createOp, encodeOps, tapOp } from '../gpu/kernel.js';
import { pairBiasAttn } from '../gpu/kernels/attention.wgsl.js';
import { matmul, matmulSpec } from '../gpu/kernels/matmul.wgsl.js';
import { ROUTE_STRIDE, moeDownCombine, moeRouteAdaln } from '../gpu/kernels/moe.wgsl.js';
import { adalnLn, ln, qkLn } from '../gpu/kernels/norms.wgsl.js';
import {
  STATE_WORDS, STEP_STRIDE4, condNorm, condVectors, decode, distIndex, embed3d, euler, pairTable,
  selectStep,
} from '../gpu/kernels/prelude.wgsl.js';
import { createRun } from '../reference/flow-ref.js';
import { linear, sigmoidInPlace } from '../reference/math.js';
import { toFloat32 } from '../weights/dequant.js';
import {
  PAIR_TABLE_ROWS, REGISTER_PAIR_ROW, REL_CODES, indexEmbedding, pairInitTable, relPosCodes,
  sequenceInitRepr,
} from './features.js';
import { timeEmbedding } from './schedule.js';

const { fround } = Math;
const ceil = Math.ceil;

/** Conditioned modules per layer: the attention block, experts 0..4, the shared expert. */
const MODULES = 7;
/** Vectors per conditioned module: gamma, beta, z. */
const KINDS = 3;

/** [L, 3] -> [L] vec4 (w = 0). */
function toVec4(x, L) {
  const out = new Float32Array(4 * L);
  for (let i = 0; i < L; i++) {
    out[4 * i] = x[3 * i];
    out[4 * i + 1] = x[3 * i + 1];
    out[4 * i + 2] = x[3 * i + 2];
  }
  return out;
}

/** [L] vec4 -> [L, 3]. */
function fromVec4(v, L) {
  const out = new Float32Array(3 * L);
  for (let i = 0; i < L; i++) {
    out[3 * i] = v[4 * i];
    out[3 * i + 1] = v[4 * i + 1];
    out[3 * i + 2] = v[4 * i + 2];
  }
  return out;
}

export class IdpFold2Gpu {
  /**
   * Uploads an IDPFold2 weight store, binding every tensor exactly once. The store can be
   * dropped afterwards; the model keeps only the few small tensors `prepare` needs on the CPU.
   */
  constructor(gpu, store) {
    if (store.model !== 'idpfold2') throw new Error(`IdpFold2Gpu: weight set is for '${store.model}'`);
    const cfg = store.config;
    this.gpu = gpu;
    this.config = cfg;
    this.dim = cfg.token_dim;
    this.condDim = cfg.dim_cond;
    this.pairDim = cfg.pair_repr_dim;
    this.heads = cfg.nheads;
    this.headDim = this.dim / this.heads;
    this.numLayers = cfg.nlayers;
    this.numRegisters = cfg.num_registers;
    this.numExperts = cfg.n_experts;
    if (cfg.n_activated_experts !== 2) throw new Error('IdpFold2Gpu: only top-2 expert routing is implemented');
    if (cfg.r_max !== 32 || cfg.xt_pair_dist_dim !== 64) throw new Error('IdpFold2Gpu: unexpected pair feature sizes');
    if (this.dim % 16 || this.condDim % 4 || this.pairDim % 4 || cfg.t_emb_dim % 4 || this.headDim % 4) {
      throw new Error('IdpFold2Gpu: feature sizes must be multiples of 4');
    }

    const { dim: D, condDim: C, pairDim: P, heads: H, numLayers: NL, numExperts: NE } = this;
    const scope = gpu.buffers.scope('idpfold2');
    this.scope = scope;
    this._contexts = new Set();
    const vt = new VecTable();
    const get = (name) => store.get(name);
    const vec = (name) => store.get(name).data;
    const int8 = (tensor, rows, cols) => {
      if (tensor.dtype !== 'int8' || tensor.rows !== rows || tensor.colsPadded !== cols) {
        throw new Error(`IdpFold2Gpu: ${tensor.name} is not an int8 [${rows}, ${cols}] matrix`);
      }
      return tensor;
    };
    /** Adds an int8 matrix to a pack: { w: word offset, s: vec4 offset of its row scales }. */
    const packed = (pack, tensor, rows, cols) => {
      int8(tensor, rows, cols);
      return { w: pack.add(tensor.data), s: vt.add(tensor.scale) };
    };
    const off = {};
    this.off = off;

    // --- tokens ---------------------------------------------------------------------------------
    off.registers = vt.add(toFloat32(get('registers')));
    const w3d = toFloat32(get('linear_3d_embed.weight')); // [D, 3] -> 3 columns
    const w3dCols = new Float32Array(3 * D);
    for (let r = 0; r < D; r++) for (let a = 0; a < 3; a++) w3dCols[a * D + r] = w3d[r * 3 + a];
    off.w3d = vt.add(w3dCols);
    // s_init is static per sequence and computed on the CPU in prepare()
    this.seqInit = {
      plmWeight: get('init_repr_factory.feat_creators.0.linear.weight'),
      plmBias: vec('init_repr_factory.feat_creators.0.linear.bias'),
      initWeight: get('init_repr_factory.linear_out.weight'),
    };

    // --- conditioning ---------------------------------------------------------------------------
    const small = new PackedUpload();
    const E = cfg.t_emb_dim;
    off.cond = packed(small, get('cond_factory.linear_out.weight'), C, E);
    off.condT = [1, 2].map((i) => {
      const swish = get(`transition_c_${i}.swish_linear.0.weight`);
      const out = get(`transition_c_${i}.linear_out.weight`);
      return { swish: packed(small, swish, swish.rows, C), out: packed(small, out, C, swish.rows / 2), hidden: swish.rows };
    });

    // --- pair representation --------------------------------------------------------------------
    const pb = 'pair_repr_builder.';
    const pairInitWeight = get(`${pb}init_repr_factory.linear_out.weight`);
    const pairInitNormW = vec(`${pb}init_repr_factory.ln_out.weight`);
    const pairInitNormB = vec(`${pb}init_repr_factory.ln_out.bias`);
    off.pairCond = packed(small, get(`${pb}cond_factory.linear_out.weight`), P, E);
    off.pairCondNormW = vt.add(vec(`${pb}cond_factory.ln_out.weight`));
    off.pairCondNormB = vt.add(vec(`${pb}cond_factory.ln_out.bias`));
    off.pairAdaNormW = vt.add(vec(`${pb}adaln.norm_cond.weight`));
    off.pairAdaNormB = vt.add(vec(`${pb}adaln.norm_cond.bias`));
    off.pairGamma = packed(small, get(`${pb}adaln.to_gamma.0.weight`), P, P);
    off.pairGammaB = vt.add(vec(`${pb}adaln.to_gamma.0.bias`));
    off.pairBeta = packed(small, get(`${pb}adaln.to_beta.weight`), P, P);
    // Rn[u] = LN0(LN(W_pair feat(u))): independent of sequence and of t
    this.RN = scope.upload(Float32Array.from(pairInitTable(pairInitWeight, pairInitNormW, pairInitNormB)), 'pair_init_table');

    // --- layers ---------------------------------------------------------------------------------
    // Register rows see c = 0, so LN(c) = b_c and their gamma / beta / z are constants.
    this.registerCond = new Float32Array(NL * MODULES * KINDS * D);
    const condNormVecs = [];
    const biasFolded = new Float32Array(NL * H * P);
    const biasOffset = new Float32Array(NL * H);
    const zeros = new Float32Array(D);
    this.W = [];
    off.layers = [];
    for (let l = 0; l < NL; l++) {
      const p = `transformer_layers.${l}.`;
      const a = `${p}mhba.mha.`;
      const pack = new PackedUpload();
      const lo = {};

      // the 21 conditioning matrices, module-major: attention, experts 0..4, shared
      const modulePrefixes = [`${p}mhba.`];
      for (let e = 0; e < NE; e++) modulePrefixes.push(`${p}transition.experts.expert.${e}.`);
      modulePrefixes.push(`${p}transition.shared_expert.`);
      const condScales = [];
      const condBiases = [];
      modulePrefixes.forEach((mp, m) => {
        const normW = vec(`${mp}adaln.norm_cond.weight`);
        const normB = vec(`${mp}adaln.norm_cond.bias`);
        const gammaW = int8(get(`${mp}adaln.to_gamma.0.weight`), D, C);
        const gammaB = vec(`${mp}adaln.to_gamma.0.bias`);
        const betaW = int8(get(`${mp}adaln.to_beta.weight`), D, C);
        const zW = int8(get(`${mp}scale_output.to_adaln_zero_gamma.0.weight`), D, C);
        const zB = vec(`${mp}scale_output.to_adaln_zero_gamma.0.bias`);
        condNormVecs.push(normW, normB);
        for (const w of [gammaW, betaW, zW]) {
          const at = pack.add(w.data);
          if (m === 0 && w === gammaW) lo.cond = at;
          condScales.push(w.scale);
        }
        condBiases.push(gammaB, zeros, zB);
        const bc = Float64Array.from(normB);
        const reg = (l * MODULES + m) * KINDS * D;
        this.registerCond.set(sigmoidInPlace(linear(gammaW, bc, 1, gammaB)), reg);
        this.registerCond.set(linear(betaW, bc, 1), reg + D);
        this.registerCond.set(sigmoidInPlace(Float64Array.from(zB)), reg + 2 * D);
      });
      lo.condScale = vt.addAll(condScales);
      lo.condBias = vt.addAll(condBiases);

      // attention
      lo.nodeNormW = vt.add(vec(`${a}node_norm.weight`));
      lo.nodeNormB = vt.add(vec(`${a}node_norm.bias`));
      const qkv = int8(get(`${a}to_qkv.weight`), 3 * D, D);
      const qkvB = vec(`${a}to_qkv.bias`);
      lo.qNormW = vt.add(vec(`${a}q_layer_norm.weight`));
      lo.qNormB = vt.add(vec(`${a}q_layer_norm.bias`));
      lo.kNormW = vt.add(vec(`${a}k_layer_norm.weight`));
      lo.kNormB = vt.add(vec(`${a}k_layer_norm.bias`));
      const gate = int8(get(`${a}to_g.weight`), D, D);
      const gateB = vec(`${a}to_g.bias`);
      // q, k, v and the gate read the same input: one [4D, D] matmul
      lo.qkvg = pack.add(qkv.data);
      pack.add(gate.data);
      lo.qkvgScale = vt.addAll([qkv.scale, gate.scale]);
      lo.qkvgBias = vt.addAll([qkvB, gateB]);
      lo.out = packed(pack, get(`${a}to_out_node.weight`), D, D);
      lo.outBias = vt.add(vec(`${a}to_out_node.bias`));
      // fold the pair LayerNorm's affine into the bias projection:
      //   W_bias (LN0(P) * w_pn + b_pn) = (W_bias * w_pn) LN0(P) + W_bias b_pn
      const pairNormW = vec(`${a}pair_norm.weight`);
      const pairNormB = vec(`${a}pair_norm.bias`);
      const biasW = toFloat32(get(`${a}to_bias.weight`));
      for (let h = 0; h < H; h++) {
        let c = 0;
        for (let k = 0; k < P; k++) {
          biasFolded[(l * H + h) * P + k] = biasW[h * P + k] * pairNormW[k];
          c += biasW[h * P + k] * pairNormB[k];
        }
        biasOffset[l * H + h] = c;
      }

      // experts: blocks 0..4, the shared expert is block NE
      lo.router = vt.add(toFloat32(get(`${p}transition.router_linear.0.weight`)));
      const expertPrefixes = modulePrefixes.slice(1);
      const ups = expertPrefixes.map((ep) => get(`${ep}transition.swish_linear.0.weight`));
      const downs = expertPrefixes.map((ep) => get(`${ep}transition.linear_out.weight`));
      this.hidden = ups[0].rows / 2;
      ups.forEach((w, e) => {
        const at = pack.add(int8(w, 2 * this.hidden, D).data);
        if (e === 0) lo.up = at;
      });
      lo.upScale = vt.addAll(ups.map((w) => w.scale));
      downs.forEach((w, e) => {
        const at = pack.add(int8(w, D, this.hidden).data);
        if (e === 0) lo.down = at;
      });
      lo.downScale = vt.addAll(downs.map((w) => w.scale));

      this.W.push(pack.upload(scope, `layer${l}`));
      off.layers.push(lo);
    }
    off.condNorm = vt.addAll(condNormVecs);
    off.biasOffset = vt.add(biasOffset);
    this.biasOffset = biasOffset; // also the bias of any pair that touches a register
    this.WF = scope.upload(biasFolded, 'pair_bias_folded');

    // --- decoder --------------------------------------------------------------------------------
    off.decNormW = vt.add(vec('coors_3d_decoder.0.weight'));
    off.decNormB = vt.add(vec('coors_3d_decoder.0.bias'));
    off.decW = vt.add(toFloat32(get('coors_3d_decoder.1.weight')));

    // Tables PyTorch computed at export time, so the default path has no float32 trig mismatch.
    this.derived = {
      idxEmb: vec('derived.idx_emb'),
      ts: vec('derived.ts_log_p2_n200'),
      timeEmb: vec('derived.time_emb_n200'),
      distBinLimits: vec('derived.dist_bin_limits'),
    };
    off.distLimits = vt.add(this.derived.distBinLimits);

    store.assertFullyBound();
    this.bindingReport = store.bindingReport();
    this.WS = small.upload(scope, 'small');
    this.V = scope.upload(vt.build(), 'vectors');
    this.weightBytes = scope.liveBytes;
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

  /**
   * Static per-sequence inputs, activation buffers and the op list of one step.
   * @param seq  { aa, chain, ridx, brk } as returned by parseSequence
   * @param plm  ESM-2 embedding [L, 1280], chains concatenated
   * @returns ctx, to be released with ctx.dispose()
   */
  prepare(seq, plm) {
    const { gpu, off, dim: D, condDim: C, pairDim: P, heads: H, numLayers: NL, numRegisters: R, numExperts: NE } = this;
    const L = seq.aa.length;
    const N = L + R;
    if (plm.length !== L * this.seqInit.plmWeight.cols) throw new Error(`prepare: plm has ${plm.length} values for ${L} residues`);
    const E = this.config.t_emb_dim;
    const d4 = D / 4;
    const c4 = C / 4;
    const p4 = P / 4;
    const LH = NL * H;
    const hidden = this.hidden;

    const iemb = indexEmbedding(seq.ridx, this.config.idx_emb_dim, { table: this.derived.idxEmb });
    const sInit = Float32Array.from(sequenceInitRepr({ plm, aa: seq.aa, iemb, brk: seq.brk }, this.seqInit));
    const rel = relPosCodes(seq.ridx, seq.chain, this.config.r_max);

    const scope = gpu.buffers.scope('idpfold2.ctx');
    const f32 = (name, floats) => scope.storage(4 * floats, name);
    const ctBlock = NL * MODULES * KINDS * d4; // vec4s per row type
    const b = {
      SI: scope.upload(sInit, 'SI'),
      REL: scope.upload(Uint32Array.from(rel), 'REL'),
      XC: f32('XC', 4 * L),
      O: f32('O', 4 * L),
      STATE: scope.storage(4 * STATE_WORDS, 'STATE'),
      TEMB: f32('TEMB', E),
      C0: f32('C0', C),
      C1: f32('C1', C),
      C2: f32('C2', C),
      CH: f32('CH', Math.max(...off.condT.map((t) => t.hidden / 2))),
      NC: f32('NC', (NL * MODULES + 1) * C),
      CT: f32('CT', 2 * ctBlock * 4),
      P0: f32('P0', P),
      P1: f32('P1', P),
      P2: f32('P2', P),
      PC: f32('PC', 2 * P),
      Z: f32('Z', PAIR_TABLE_ROWS * P),
      T: f32('T', (PAIR_TABLE_ROWS + 1) * LH),
      U: scope.storage(4 * L * L, 'U'),
      X: f32('X', N * D),
      HN: f32('HN', N * D),
      QKVG: f32('QKVG', N * 4 * D),
      AO: f32('AO', N * D),
      RT: scope.storage(4 * N * ROUTE_STRIDE, 'RT'),
      H: f32('H', 3 * N * D),
      A: f32('A', 3 * N * hidden),
    };
    // residue rows of CT are rewritten every step; register rows are static
    writeTyped(gpu.device, b.CT, ctBlock * 16, this.registerCond);
    // table row 4224: the bias of any pair that touches a register
    writeTyped(gpu.device, b.T, REGISTER_PAIR_ROW * LH * 4, this.biasOffset);

    const body = [];
    const op = (kernel, spec) => body.push(createOp(gpu, scope, kernel, spec));
    const mm = (spec) => op(matmul, matmulSpec({ V: this.V, ...spec }));
    const { V, WS } = this;

    // c = T2(T1(W_c temb))
    mm({ label: 'cond', K: E, R: C, M: 1, X: b.TEMB, W: WS, Y: b.C0, params: { w_off: off.cond.w, s_off4: off.cond.s } });
    const chain = [b.C0, b.C1, b.C2];
    off.condT.forEach((t, i) => {
      mm({
        label: `cond.t${i + 1}.swish`, K: C, R: t.hidden, M: 1, X: chain[i], W: WS, Y: b.CH, swiglu: true,
        params: { w_off: t.swish.w, s_off4: t.swish.s },
      });
      mm({
        label: `cond.t${i + 1}.out`, K: t.hidden / 2, R: C, M: 1, X: b.CH, W: WS, Y: chain[i + 1],
        params: { w_off: t.out.w, s_off4: t.out.s },
      });
    });
    const tap = (name, buffer, bytes, Type) => body.push(tapOp(name, buffer, bytes, Type));
    tap('c', b.C2, 4 * C);

    // gamma / beta / z of every conditioned module for the residue rows
    op(condNorm, {
      params: { M: NL * MODULES, d4: c4, w_off4: off.condNorm },
      buffers: { X: b.C2, V, Y: b.NC },
      dispatch: [ceil((NL * MODULES + 1) / 8)],
    });
    const ctRes = (l) => l * MODULES * KINDS * d4;
    const ctReg = (l) => ctBlock + ctRes(l);
    for (let l = 0; l < NL; l++) {
      const lo = off.layers[l];
      op(condVectors, {
        label: `layer${l}.cond_vectors`,
        overrides: { K4: c4, R: D },
        params: {
          J: MODULES * KINDS, nc_row: l * MODULES, raw_row: NL * MODULES, w_off: lo.cond, s_off4: lo.condScale,
          b_off4: lo.condBias, ct_off4: ctRes(l),
        },
        buffers: { NC: b.NC, W: this.W[l], V, CT: b.CT },
        dispatch: [ceil(d4 / 8), ceil((MODULES * KINDS) / 4)],
      });
    }

    // pair AdaLN vectors, then the bias table of every layer and head in one matmul
    mm({ label: 'pair.cond', K: E, R: P, M: 1, X: b.TEMB, W: WS, Y: b.P0, params: { w_off: off.pairCond.w, s_off4: off.pairCond.s } });
    const ln1 = (label, X, Y, w, bias) => op(ln, {
      label,
      params: { M: 1, d4: p4, x_stride4: p4, y_stride4: p4, w_off4: w, b_off4: bias },
      buffers: { X, V, Y },
      dispatch: [1],
    });
    ln1('pair.cond.ln', b.P0, b.P1, off.pairCondNormW, off.pairCondNormB);
    ln1('pair.adaln.norm_cond', b.P1, b.P2, off.pairAdaNormW, off.pairAdaNormB);
    mm({
      label: 'pair.gamma', K: P, R: P, M: 1, X: b.P2, W: WS, Y: b.PC, bias: true, act: 'sigmoid',
      params: { w_off: off.pairGamma.w, s_off4: off.pairGamma.s, b_off4: off.pairGammaB },
    });
    mm({
      label: 'pair.beta', K: P, R: P, M: 1, X: b.P2, W: WS, Y: b.PC,
      params: { w_off: off.pairBeta.w, s_off4: off.pairBeta.s, y_off4: p4 },
    });
    op(pairTable, {
      params: { M: PAIR_TABLE_ROWS, d4: p4, g_off4: 0, b_off4: p4 },
      buffers: { RN: this.RN, PC: b.PC, Z: b.Z },
      dispatch: [ceil(PAIR_TABLE_ROWS / 16)],
    });
    mm({
      label: 'pair.bias_table', fmt: 'f32', K: P, R: LH, M: PAIR_TABLE_ROWS, X: b.Z, W: this.WF, Y: b.T, bias: true,
      params: { b_off4: off.biasOffset },
    });
    op(distIndex, {
      params: { L, n_limits: this.derived.distBinLimits.length, lim_off4: off.distLimits, rel_codes: REL_CODES },
      buffers: { XC: b.XC, REL: b.REL, V, U: b.U },
      dispatch: [ceil(L / 8), ceil(L / 8)],
    });
    tap('dist_index', b.U, 4 * L * L, Uint32Array);

    // tokens = registers ++ (W_3d x + s_init)
    op(embed3d, {
      params: { N, d4, n_reg: R, reg_off4: off.registers, w_off4: off.w3d },
      buffers: { XC: b.XC, SI: b.SI, V, X: b.X },
      dispatch: [ceil(d4 / 16), ceil(N / 4)],
    });

    for (let l = 0; l < NL; l++) {
      const lo = off.layers[l];
      const W = this.W[l];
      const tag = `layer${l}`;
      const res = ctRes(l);
      const reg = ctReg(l);

      // attention: module 0 of the layer's conditioning block
      op(adalnLn, {
        label: `${tag}.adaln`,
        params: {
          M: N, d4, n_reg: R, g_res4: res, g_reg4: reg, b_res4: res + d4, b_reg4: reg + d4,
          w_off4: lo.nodeNormW, bias_off4: lo.nodeNormB,
        },
        buffers: { X: b.X, CT: b.CT, V, Y: b.HN },
        dispatch: [ceil(N / 16)],
      });
      mm({
        label: `${tag}.qkvg`, K: D, R: 4 * D, M: N, X: b.HN, W, Y: b.QKVG, bias: true,
        params: { w_off: lo.qkvg, s_off4: lo.qkvgScale, b_off4: lo.qkvgBias },
      });
      op(qkLn, {
        label: `${tag}.qk_ln`,
        params: {
          M: N, d4, stride4: 4 * d4, q_off4: 0, k_off4: d4, wq4: lo.qNormW, bq4: lo.qNormB, wk4: lo.kNormW, bk4: lo.kNormB,
        },
        buffers: { V, Y: b.QKVG },
        dispatch: [ceil(N / 16), 2],
      });
      op(pairBiasAttn, {
        label: `${tag}.attn`,
        defines: { HEAD_DIM: this.headDim, BIAS: 'table', GATE: true },
        params: {
          N, heads: H, stride4: 4 * d4, q_off4: 0, k_off4: d4, v_off4: 2 * d4, g_off4: 3 * d4, o_stride4: d4,
          scale: this.headDim ** -0.5, n_reg: R, L, bias_stride: LH, bias_off: l * H, reg_row: REGISTER_PAIR_ROW,
        },
        buffers: { QKV: b.QKVG, T: b.T, U: b.U, O: b.AO },
        dispatch: [ceil(N / 8), ceil(H / 4)],
      });
      mm({
        label: `${tag}.attn_out`, K: D, R: D, M: N, X: b.AO, W, Y: b.X, Z: b.CT, bias: true, epi: 'scale_residual',
        params: {
          w_off: lo.out.w, s_off4: lo.out.s, b_off4: lo.outBias, z_res4: res + 2 * d4, z_reg4: reg + 2 * d4, n_reg: R,
        },
      });
      tap(`${tag}.x_attn`, b.X, 4 * N * D);

      // mixture of experts: slot rows m = 3 * token + (shared, e1, e2)
      op(moeRouteAdaln, {
        label: `${tag}.route`,
        defines: { EXPERTS: NE },
        params: { N, d4, n_reg: R, r_off4: lo.router, ct_res4: res, ct_reg4: reg, shared_expert: NE },
        buffers: { X: b.X, V, CT: b.CT, RT: b.RT, H: b.H },
        dispatch: [ceil(N / 16)],
      });
      mm({
        label: `${tag}.expert_up`, K: D, R: 2 * hidden, M: 3 * N, X: b.H, W, Y: b.A, RT: b.RT, swiglu: true, expert: true,
        params: { w_off: lo.up, s_off4: lo.upScale, shared_expert: NE },
      });
      op(moeDownCombine, {
        label: `${tag}.expert_down`,
        overrides: { K4: hidden / 4, R: D },
        params: { N, n_reg: R, w_off: lo.down, s_off4: lo.downScale, ct_res4: res, ct_reg4: reg, shared_expert: NE },
        buffers: { A: b.A, W, V, CT: b.CT, RT: b.RT, X: b.X },
        dispatch: [ceil(d4 / 8), ceil(N / 8)],
      });
      tap(`${tag}.route`, b.RT, 4 * N * ROUTE_STRIDE, Uint32Array);
      tap(`${tag}.x_out`, b.X, 4 * N * D);
    }

    op(decode, {
      params: { L, d4, n_reg: R, norm_w4: off.decNormW, norm_b4: off.decNormB, w_off4: off.decW },
      buffers: { X: b.X, V, O: b.O },
      dispatch: [ceil(L / 16)],
    });
    tap('coors_pred', b.O, 16 * L);

    const ctx = {
      L, N, seq, sInit, rel, scope, buffers: b, body, run: null, runScope: null, head: null, tail: null,
      dispose: () => {
        ctx.runScope?.destroyAll();
        scope.destroyAll();
        this._contexts.delete(ctx);
      },
    };
    this._contexts.add(ctx);
    return ctx;
  }

  /**
   * Loads a sampling run (from flow-ref's createRun) into a context: the per-step table, the time
   * embeddings and, for stochastic steps, the noise, drawn from run.rng in the reference's order.
   */
  loadRun(ctx, run) {
    const { gpu } = this;
    const { L, buffers: b } = ctx;
    const E = this.config.t_emb_dim;
    const { nsteps, ts } = run;
    ctx.runScope?.destroyAll();
    const scope = gpu.buffers.scope('idpfold2.run');

    const tt = new Float32Array(nsteps * E);
    const st = new Float32Array(nsteps * STEP_STRIDE4 * 4);
    const stochastic = new Uint8Array(nsteps);
    let mode = run.mode;
    if (mode !== 'vf' && mode !== 'sc') throw new Error(`loadRun: invalid sampling mode '${mode}'`);
    for (let s = 0; s < nsteps; s++) {
      const t = ts[s];
      const dt = fround(ts[s + 1] - t);
      tt.set(this.timeEmbedding(t, run.shipped ? s : null), s * E);
      // The last few steps are always plain Euler.
      if (t > 0.99 || ((run.scheduleMode === 'cos_sch_v_snr' || run.scheduleMode === 'edm') && t > 0.985)) mode = 'vf';
      stochastic[s] = mode === 'sc' ? 1 : 0;
      const o = s * STEP_STRIDE4 * 4;
      st[o] = t;
      st[o + 1] = fround(1 - t);
      st[o + 2] = dt;
      st[o + 3] = stochastic[s];
      st[o + 4] = run.gt[s];
      st[o + 5] = fround(Math.sqrt(fround(2 * run.gt[s] * run.scScaleNoise * dt)));
      st[o + 6] = fround(fround(1 - t) * run.scaleRef ** 2);
    }
    let NZ;
    if (stochastic.some(Boolean)) {
      const nz = new Float32Array(nsteps * L * 4);
      for (let s = 0; s < nsteps; s++) {
        if (!stochastic[s]) continue;
        for (let i = 0; i < L; i++) for (let a = 0; a < 3; a++) nz[(s * L + i) * 4 + a] = run.rng.normal();
      }
      NZ = scope.upload(nz, 'NZ');
    } else {
      NZ = scope.storage(16, 'NZ');
    }
    const TT = scope.upload(tt, 'TT');
    const ST = scope.upload(st, 'ST');

    ctx.head = createOp(gpu, scope, selectStep, {
      params: { d4: E / 4 },
      buffers: { STATE: b.STATE, TT, TEMB: b.TEMB },
      dispatch: [Math.ceil(E / 4 / 64)],
    });
    ctx.tail = createOp(gpu, scope, euler, {
      params: { L },
      buffers: { O: b.O, ST, NZ, XC: b.XC, STATE: b.STATE },
      dispatch: [1],
    });
    ctx.runScope = scope;
    ctx.run = run;
    return ctx;
  }

  /** Sets the coordinates [L, 3] (nm) and the step counter; clears the non-finite count. */
  setState(ctx, x, step = 0) {
    if (x.length !== 3 * ctx.L) throw new Error(`setState: x has ${x.length} values for ${ctx.L} residues`);
    writeTyped(this.gpu.device, ctx.buffers.XC, 0, toVec4(x, ctx.L));
    writeTyped(this.gpu.device, ctx.buffers.STATE, 0, new Uint32Array([step, 0, 0, 0]));
  }

  /**
   * Encodes `count` consecutive sampling steps. `taps` (a Set of tap names) and `readback`
   * select intermediates to copy out; they only make sense for a single step.
   */
  encodeSteps(ctx, encoder, count = 1, readback = null, taps = null) {
    if (!ctx.run) throw new Error('encodeSteps: no run loaded (call loadRun first)');
    const ops = [ctx.head, ...ctx.body.filter((op) => !op.tap || taps?.has(op.tap)), ctx.tail];
    for (let i = 0; i < count; i++) encodeOps(encoder, ops, readback);
  }

  /** Schedules copies of the coordinates and the state words; resolve them with readback.read(). */
  copyState(ctx, encoder, readback) {
    readback.copy(encoder, 'x', ctx.buffers.XC, 16 * ctx.L);
    readback.copy(encoder, 'state', ctx.buffers.STATE, 4 * STATE_WORDS, Uint32Array);
  }

  /** Coordinates [L, 3] from the vec4 layout of the XC and O buffers. */
  unpackCoords(ctx, v) {
    return fromVec4(v, ctx.L);
  }

  /**
   * One sampling step from given coordinates, for parity tests: evaluates the network at
   * ts[step] and applies the Euler update. Uses the loaded run, or the model's default one.
   *
   * @param options.taps  names of intermediates to read back: 'c', 'dist_index',
   *                      'layer<i>.x_attn', 'layer<i>.route', 'layer<i>.x_out'
   * @returns { o, xNext, nonFinite, taps } with o the network output `coors_pred` [L, 3]
   */
  async forwardStep(ctx, x, step, { taps = [] } = {}) {
    if (!ctx.run) this.loadRun(ctx, createRun(this));
    if (!(step >= 0 && step < ctx.run.nsteps)) throw new RangeError(`forwardStep: step ${step} outside the run`);
    this.setState(ctx, x, step);
    const readback = new Readback(this.gpu.buffers);
    const encoder = this.gpu.device.createCommandEncoder();
    this.encodeSteps(ctx, encoder, 1, readback, new Set([...taps, 'coors_pred']));
    this.copyState(ctx, encoder, readback);
    this.gpu.device.queue.submit([encoder.finish()]);
    const { x: xNext, state, coors_pred: o, ...rest } = await readback.read();
    return { o: fromVec4(o, ctx.L), xNext: fromVec4(xNext, ctx.L), nonFinite: state[1], taps: rest };
  }

  /** Destroys every weight buffer and every context still alive. */
  dispose() {
    for (const ctx of [...this._contexts]) ctx.dispose();
    this.scope.destroyAll();
  }
}

/**
 * Splits a `layer<i>.route` tap ([N, ROUTE_STRIDE] u32) into the fixture's arrays:
 * { top2 Uint8Array [N, 2], weights Float32Array [N, 2], probs Float32Array [N, experts] }.
 */
export function decodeRoute(route, experts = 5) {
  const N = route.length / ROUTE_STRIDE;
  const f = new Float32Array(route.buffer, route.byteOffset, route.length);
  const top2 = new Uint8Array(2 * N);
  const weights = new Float32Array(2 * N);
  const probs = new Float32Array(experts * N);
  for (let i = 0; i < N; i++) {
    const o = i * ROUTE_STRIDE;
    top2[2 * i] = route[o];
    top2[2 * i + 1] = route[o + 1];
    weights[2 * i] = f[o + 2];
    weights[2 * i + 1] = f[o + 3];
    for (let e = 0; e < experts; e++) probs[i * experts + e] = f[o + 4 + e];
  }
  return { top2, weights, probs };
}
