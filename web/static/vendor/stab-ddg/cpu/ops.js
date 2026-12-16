import { topk } from "./topk.js";
import { checkAbort } from "../shared/loader.js";
const f = Math.fround;
const H = 128,
  SCALE = 30;
const tensor = (data, rows, cols) => ({ data, rows, cols });

// erf to double precision: Maclaurin series near zero, Lentz continued fraction
// for erfc in the tails. Only used to tabulate GELU once.
function erf(x) {
  const a = Math.abs(x);
  let y;
  if (a < 3) {
    let term = a,
      sum = a;
    for (let n = 1; n < 200; n++) {
      term *= (-a * a) / n;
      const d = term / (2 * n + 1);
      sum += d;
      if (Math.abs(d) < 1e-17 * Math.abs(sum)) break;
    }
    y = (2 / Math.sqrt(Math.PI)) * sum;
  } else {
    // erfc(a) = exp(-a^2)/sqrt(pi) * 1/(a + (1/2)/(a + 1/(a + (3/2)/(a + ...))))
    let cf = a;
    for (let n = 60; n >= 1; n--) cf = a + n / 2 / cf;
    y = 1 - Math.exp(-a * a) / Math.sqrt(Math.PI) / cf;
  }
  return x < 0 ? -y : y;
}
// torch.nn.GELU() = x * Phi(x), as a cubic Hermite table (error < 1e-11).
const G_LIM = 8,
  G_INV = 256,
  G_N = 2 * G_LIM * G_INV,
  G_VAL = new Float64Array(G_N + 1),
  G_DER = new Float64Array(G_N + 1);
for (let i = 0; i <= G_N; i++) {
  const x = -G_LIM + i / G_INV,
    cdf = 0.5 * (1 + erf(x / Math.SQRT2));
  G_VAL[i] = x * cdf;
  G_DER[i] = (cdf + (x * Math.exp(-0.5 * x * x)) / Math.sqrt(2 * Math.PI)) / G_INV;
}
export function gelu(x) {
  if (!(x > -G_LIM)) return x < 0 ? 0 : x; // NaN propagates
  if (x >= G_LIM) return x;
  const u = (x + G_LIM) * G_INV,
    i = Math.floor(u),
    t = u - i,
    p0 = G_VAL[i],
    p1 = G_VAL[i + 1],
    m0 = G_DER[i],
    m1 = G_DER[i + 1],
    d = p1 - p0;
  return p0 + t * (m0 + t * (3 * d - 2 * m0 - m1 + t * (m0 + m1 - 2 * d)));
}
// y[r, o] = act(sum_c x[r, c] * w[o, c] + b[o]) for row-major w [O, I].
// Products are accumulated in double precision, two output rows at a time.
const WIDE = new WeakMap();
function linear(x, rows, I, w, b, O, act) {
  let W = WIDE.get(w);
  if (!W) WIDE.set(w, (W = Float64Array.from(w)));
  const y = new Float32Array(rows * O),
    xr = new Float64Array(I),
    I2 = I - (I % 2),
    O2 = O - (O % 2);
  for (let r = 0; r < rows; r++) {
    const xo = r * I,
      yo = r * O;
    for (let c = 0; c < I; c++) xr[c] = x[xo + c];
    for (let o = 0; o < O2; o += 2) {
      const w0 = o * I,
        w1 = w0 + I;
      let s0 = 0,
        s1 = 0,
        t0 = 0,
        t1 = 0;
      for (let c = 0; c < I2; c += 2) {
        const p = xr[c],
          q = xr[c + 1];
        s0 += p * W[w0 + c];
        s1 += q * W[w0 + c + 1];
        t0 += p * W[w1 + c];
        t1 += q * W[w1 + c + 1];
      }
      if (I2 < I) {
        s0 += xr[I2] * W[w0 + I2];
        t0 += xr[I2] * W[w1 + I2];
      }
      const s = s0 + s1 + (b ? b[o] : 0),
        t = t0 + t1 + (b ? b[o + 1] : 0);
      y[yo + o] = act ? gelu(s) : s;
      y[yo + o + 1] = act ? gelu(t) : t;
    }
    if (O2 < O) {
      const w0 = O2 * I;
      let s = 0;
      for (let c = 0; c < I; c++) s += xr[c] * W[w0 + c];
      s += b ? b[O2] : 0;
      y[yo + O2] = act ? gelu(s) : s;
    }
  }
  return y;
}
// RBF atom pairs in the upstream order (0 N, 1 CA, 2 C, 3 O, 4 virtual CB).
const PAIRS = [
  [1, 1],
  [0, 0],
  [2, 2],
  [3, 3],
  [4, 4],
  [1, 0],
  [1, 2],
  [1, 3],
  [1, 4],
  [0, 2],
  [0, 3],
  [0, 4],
  [4, 2],
  [4, 3],
  [3, 2],
  [0, 1],
  [2, 1],
  [3, 1],
  [4, 1],
  [2, 0],
  [3, 0],
  [4, 0],
  [2, 4],
  [3, 4],
  [2, 3],
];
// FP32 reference backend for shared/graph.js. Weights are Float32Arrays that
// were dequantized once (fp16 exactly, int8 as q * scale[row]).
export class CPUOps {
  constructor(weights, options = {}) {
    this.w = weights;
    this.options = options;
    this.parts = new Map();
    this.last = 0;
  }
  weight(name) {
    const w = this.w[name];
    if (!w) throw new Error(`Missing weight: ${name}`);
    return w;
  }
  // Columns [index*H, (index+1)*H) of a [H, n*H] weight as a contiguous [H, H] matrix.
  part(name, index) {
    const key = `${name}|${index}`;
    let p = this.parts.get(key);
    if (!p) {
      const w = this.weight(name),
        I = w.length / H;
      p = new Float32Array(H * H);
      for (let o = 0; o < H; o++)
        p.set(w.subarray(o * I + index * H, o * I + (index + 1) * H), o * H);
      this.parts.set(key, p);
    }
    return p;
  }
  read(t) {
    return t.data.slice();
  }
  free() {}
  // Abort/progress point; yields to the event loop now and then so that an
  // AbortSignal fired by a timer or a message can be observed.
  async checkpoint(info) {
    checkAbort(this.options.signal);
    if (info) this.options.onProgress?.(info);
    const now = performance.now();
    if (now - this.last > 50) {
      await new Promise((resolve) => setTimeout(resolve, 0));
      this.last = performance.now();
      checkAbort(this.options.signal);
    }
  }
  zeros(rows, cols) {
    return tensor(new Float32Array(rows * cols), rows, cols);
  }
  // ProteinFeatures up to the concatenated [positional(16), RBF(25*16)] edge input.
  // Elementary float32 operations follow the PyTorch expressions one by one.
  geometry(input, noise) {
    const { length: L, mask, residue_idx } = input,
      chain = input.chain_encoding_all,
      K = Math.min(48, L),
      xyz = new Float32Array(L * 15);
    let X = input.X;
    if (noise) {
      X = new Float32Array(L * 12);
      for (let i = 0; i < L * 12; i++) X[i] = input.X[i] + noise[i];
    }
    for (let i = 0; i < L; i++) {
      xyz.set(X.subarray(i * 12, i * 12 + 12), i * 15);
      const b = [],
        c = [];
      for (let d = 0; d < 3; d++) {
        b.push(f(X[i * 12 + 3 + d] - X[i * 12 + d]));
        c.push(f(X[i * 12 + 6 + d] - X[i * 12 + 3 + d]));
      }
      for (let d = 0; d < 3; d++) {
        const d1 = (d + 1) % 3,
          d2 = (d + 2) % 3,
          cross = f(f(b[d1] * c[d2]) - f(b[d2] * c[d1]));
        xyz[i * 15 + 12 + d] = f(
          f(
            f(f(f(-0.58273431) * cross) + f(f(0.56802827) * b[d])) -
              f(f(0.54067466) * c[d]),
          ) + X[i * 12 + 3 + d],
        );
      }
    }
    const dist = (i, j, a, b) => {
      let sum = 0;
      for (let c = 0; c < 3; c++) {
        const d = f(xyz[i * 15 + a * 3 + c] - xyz[j * 15 + b * 3 + c]);
        sum = f(sum + f(d * d));
      }
      return f(Math.sqrt(f(sum + f(1e-6))));
    };
    const idx = new Int32Array(L * K),
      D = new Float32Array(L * K),
      d = new Float32Array(L);
    for (let i = 0; i < L; i++) {
      let max = 0;
      for (let j = 0; j < L; j++) {
        d[j] = mask[i] * mask[j] * dist(i, j, 1, 1);
        if (d[j] > max) max = d[j];
      }
      for (let j = 0; j < L; j++) d[j] = d[j] + (1 - mask[i] * mask[j]) * max;
      const selected = topk(d, K);
      idx.set(selected, i * K);
      for (let k = 0; k < K; k++) D[i * K + k] = d[selected[k]];
    }
    const g = this.zeros(L * K, 416),
      pos = this.weight("features.embeddings.linear.weight"),
      bias = this.weight("features.embeddings.linear.bias"),
      step = f(20 / 15),
      mu = Array.from({ length: 16 }, (_, i) =>
        i < 8 ? f(2 + f(i * step)) : f(22 - f((15 - i) * step)),
      );
    for (let i = 0; i < L; i++)
      for (let k = 0; k < K; k++) {
        const r = i * K + k,
          j = idx[r],
          off =
            chain[i] === chain[j]
              ? Math.min(64, Math.max(0, residue_idx[i] - residue_idx[j] + 32))
              : 65;
        for (let c = 0; c < 16; c++)
          g.data[r * 416 + c] = pos[c * 66 + off] + bias[c];
        for (let p = 0; p < 25; p++) {
          const dp = p === 0 ? D[r] : dist(i, j, PAIRS[p][0], PAIRS[p][1]);
          for (let c = 0; c < 16; c++) {
            const z = f(f(dp - mu[c]) / 1.25);
            g.data[r * 416 + 16 + p * 16 + c] = Math.exp(-f(z * z));
          }
        }
      }
    return { geometry: g, indices: tensor(idx, L, K) };
  }
  dense(x, name, activation = "none") {
    const w = this.weight(name + ".weight"),
      O = w.length / x.cols;
    return tensor(
      linear(
        x.data,
        x.rows,
        x.cols,
        w,
        this.w[name + ".bias"],
        O,
        activation === "gelu",
      ),
      x.rows,
      O,
    );
  }
  // LayerNorm(x + delta), optionally multiplied by the residue mask.
  norm(x, delta, name, input) {
    const y = this.zeros(x.rows, x.cols),
      w = this.weight(name + ".weight"),
      b = this.weight(name + ".bias"),
      C = x.cols,
      xd = x.data,
      dd = delta?.data,
      yd = y.data;
    for (let r = 0; r < x.rows; r++) {
      const o = r * C;
      let mean = 0;
      for (let c = 0; c < C; c++) {
        const v = f(xd[o + c] + (dd ? dd[o + c] : 0));
        yd[o + c] = v;
        mean += v;
      }
      mean /= C;
      let v = 0;
      for (let c = 0; c < C; c++) v += (yd[o + c] - mean) ** 2;
      const inv = 1 / Math.sqrt(v / C + 1e-5),
        m = input ? input.mask[r] : 1;
      for (let c = 0; c < C; c++)
        yd[o + c] = ((yd[o + c] - mean) * inv * w[c] + b[c]) * m;
    }
    return y;
  }
  // gelu(Wb(gelu(Wa [h_V_i, h_E_ij, h_V_j] + ba)) + bb), one row per edge.
  // Wa is applied per block so the node terms cost O(L) instead of O(L*K).
  encoderMessage(nodes, edges, indices, prefix, first, second) {
    const L = nodes.rows,
      K = indices.cols,
      idx = indices.data,
      name = `${prefix}.${first}`,
      own = linear(nodes.data, L, H, this.part(name + ".weight", 0), null, H),
      nbr = linear(nodes.data, L, H, this.part(name + ".weight", 2), null, H),
      h = linear(
        edges.data,
        L * K,
        H,
        this.part(name + ".weight", 1),
        this.weight(name + ".bias"),
        H,
      );
    for (let r = 0; r < L * K; r++) {
      const i = Math.floor(r / K) * H,
        j = idx[r] * H,
        o = r * H;
      for (let c = 0; c < H; c++) h[o + c] = gelu(h[o + c] + own[i + c] + nbr[j + c]);
    }
    return this.dense(tensor(h, L * K, H), `${prefix}.${second}`, "gelu");
  }
  // sum_k m_ik (W x_ik + b) / 30 = (W sum_k m_ik x_ik + count_i b) / 30
  // masked: m_ik = mask_i * mask_j (encoder); otherwise 1 (decoder).
  aggregate(x, name, indices, input, masked) {
    const L = indices.rows,
      K = indices.cols,
      idx = indices.data,
      mask = input.mask,
      sum = new Float64Array(H),
      pooled = new Float32Array(L * H),
      count = new Float32Array(L);
    for (let i = 0; i < L; i++) {
      sum.fill(0);
      for (let k = 0; k < K; k++) {
        const r = i * K + k;
        if (masked && !(mask[i] && mask[idx[r]])) continue;
        count[i]++;
        for (let c = 0; c < H; c++) sum[c] += x.data[r * H + c];
      }
      pooled.set(sum, i * H);
    }
    const y = linear(pooled, L, H, this.weight(name + ".weight"), null, H),
      b = this.weight(name + ".bias");
    for (let i = 0; i < L; i++)
      for (let c = 0; c < H; c++)
        y[i * H + c] = (y[i * H + c] + count[i] * b[c]) / SCALE;
    return tensor(y, L, H);
  }
  embed(S, name) {
    const y = this.zeros(S.length, H),
      w = this.weight(name);
    for (let i = 0; i < S.length; i++)
      y.data.set(w.subarray(S[i] * H, (S[i] + 1) * H), i * H);
    return y;
  }
  // Everything of the decoder input that does not depend on the sequence:
  //   mask_bw = mask_i * [rank_j < rank_i], mask_fw = mask_i * (1 - [rank_j < rank_i])
  //   h_EXV_encoder_fw = mask_fw * [h_E, 0, h_V_encoder_j]
  context(nodes, edges, indices, rank, input) {
    const L = nodes.rows,
      K = indices.cols,
      bw = new Uint8Array(L * K);
    for (let r = 0; r < L * K; r++) {
      const i = Math.floor(r / K);
      bw[r] = input.mask[i] && rank[indices.data[r]] < rank[i] ? 1 : 0;
    }
    return { nodes, edges, indices, mask: input.mask, bw, base: [] };
  }
  // gelu(W2(gelu(W1 [h_V_i, mask_bw*[h_E, h_S_j, h_V_j] + h_EXV_encoder_fw] + b1)) + b2)
  // With W1 = [A | B | C | D] the sequence-independent part
  //   b1 + mask_i * (B h_E_ij + (1 - bw_ij) D h_V_encoder_j)
  // is computed once per layer and reused by the wild type and every mutant.
  decoderMessage(ctx, layer, nodes, embedding) {
    const { indices, mask, bw } = ctx,
      L = nodes.rows,
      K = indices.cols,
      idx = indices.data,
      prefix = `decoder_layers.${layer}`,
      W1 = prefix + ".W1.weight",
      D = this.part(W1, 3);
    let base = ctx.base[layer];
    if (!base) {
      const bias = this.weight(prefix + ".W1.bias"),
        enc = linear(ctx.nodes.data, L, H, D, null, H);
      base = linear(ctx.edges.data, L * K, H, this.part(W1, 1), null, H);
      for (let r = 0; r < L * K; r++) {
        const i = Math.floor(r / K),
          j = idx[r] * H,
          o = r * H;
        if (!mask[i]) for (let c = 0; c < H; c++) base[o + c] = bias[c];
        else if (bw[r]) for (let c = 0; c < H; c++) base[o + c] += bias[c];
        else for (let c = 0; c < H; c++) base[o + c] += bias[c] + enc[j + c];
      }
      ctx.base[layer] = base;
    }
    const own = linear(nodes.data, L, H, this.part(W1, 0), null, H),
      seq = linear(embedding.data, L, H, this.part(W1, 2), null, H),
      nbr = linear(nodes.data, L, H, D, null, H),
      h = new Float32Array(L * K * H);
    for (let i = 0; i < L * H; i++) nbr[i] += seq[i];
    for (let r = 0; r < L * K; r++) {
      const i = Math.floor(r / K) * H,
        j = idx[r] * H,
        o = r * H;
      if (bw[r])
        for (let c = 0; c < H; c++)
          h[o + c] = gelu(base[o + c] + own[i + c] + nbr[j + c]);
      else for (let c = 0; c < H; c++) h[o + c] = gelu(base[o + c] + own[i + c]);
    }
    return this.dense(tensor(h, L * K, H), prefix + ".W2", "gelu");
  }
  logSoftmax(x) {
    const y = this.zeros(x.rows, x.cols),
      C = x.cols;
    for (let r = 0; r < x.rows; r++) {
      let max = -Infinity,
        sum = 0;
      for (let c = 0; c < C; c++) max = Math.max(max, x.data[r * C + c]);
      for (let c = 0; c < C; c++) sum += Math.exp(x.data[r * C + c] - max);
      const lse = max + Math.log(sum);
      for (let c = 0; c < C; c++) y.data[r * C + c] = x.data[r * C + c] - lse;
    }
    return y;
  }
  // dG = sum_i log_probs[i, S_i] over every position (mask = 0 included).
  score(logProbs, S) {
    let sum = 0;
    for (let i = 0; i < S.length; i++) sum += logProbs.data[i * logProbs.cols + S[i]];
    return f(sum);
  }
}
