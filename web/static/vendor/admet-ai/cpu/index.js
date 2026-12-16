/**
 * FP32 CPU reference for the ADMET-AI Chemprop v2 D-MPNN ensemble.
 *
 * One forward pass per ensemble member, exactly as chemprop runs it:
 *
 *   h0[e]      = W_i . [ V[src(e)] ; E[e] ]                       (no bias)
 *   H[e]       = relu(h0[e])
 *   repeat depth-1 times:
 *     M[e]     = sum_{dst(f)=src(e)} H[f]  -  H[rev(e)]
 *     H[e]     = relu(h0[e] + W_h . M[e])                         (no bias)
 *   Mv[v]      = sum_{dst(e)=v} H[e]
 *   Hatom[v]   = relu(W_o . [ V[v] ; Mv[v] ] + b_o)
 *   hG[mol]    = (sum over the molecule's atoms of Hatom) / 100   (NormAggregation)
 *   a[mol]     = W_ffn0 . hG + b_ffn0
 *   out[mol]   = W_ffn1 . relu(a) + b_ffn1
 *
 * then `sigmoid` for the classification head or `out * scale + mean` for the
 * regression head, and the five members are averaged. Outputs are the 31
 * classification endpoints followed by the 10 regression endpoints.
 */

import { loadWeights, decodeTensor } from "../shared/weights.js";
import { batchMolecules, ATOM_FDIM, BOND_FDIM } from "../shared/featurizer.js";
import { structurePredictions } from "../shared/tasks.js";

const relu = (x) => (x > 0 ? x : 0);
const sigmoid = (x) => 1 / (1 + Math.exp(-x));

/**
 * y[row, out] = sum_k x[row, k] * w[(modelBase + out), k] (+ bias)
 * `w` is the ensemble-packed `[K*rows, cols]` matrix, so `modelBase = k * rows`.
 */
function matmul(x, rows, inner, w, modelBase, outDim, bias, biasBase, out) {
  for (let r = 0; r < rows; r += 1) {
    const xb = r * inner;
    const ob = r * outDim;
    for (let o = 0; o < outDim; o += 1) {
      const wb = (modelBase + o) * inner;
      let sum = 0;
      for (let k = 0; k < inner; k += 1) sum += x[xb + k] * w[wb + k];
      out[ob + o] = bias ? sum + bias[biasBase + o] : sum;
    }
  }
}

export class AdmetAiCpuModel {
  constructor(manifest, weights) {
    this.manifest = manifest;
    this.config = manifest.config;
    this.tasks = manifest.tasks;
    this.weights = weights;
    this.dH = this.config.d_h;
    this.dV = this.config.d_v;
    this.dE = this.config.d_e;
    this.depth = this.config.depth;
    this.aggNorm = this.config.agg_norm;
    if (this.dV !== ATOM_FDIM || this.dE !== BOND_FDIM) {
      throw new Error(`Bundle featurizer dims ${this.dV}/${this.dE} do not match this build`);
    }
  }

  get nEndpoints() { return this.tasks.length; }

  /** Message passing + readout for one member of one head over a batched graph. */
  forwardMember(graph, head, k, { returnIntermediates = false } = {}) {
    const { dH, dV, dE, depth } = this;
    const w = this.weights;
    const N = graph.numRows;
    const M = graph.numEdges;
    const B = graph.numMolecules;
    const base = k * dH;

    const W_i = w[`${head}.W_i`];
    const W_h = w[`${head}.W_h`];
    const W_o = w[`${head}.W_o`];
    const b_o = w[`${head}.W_o.bias`];
    const ffn0 = w[`${head}.ffn0.weight`];
    const ffn0b = w[`${head}.ffn0.bias`];
    const ffn1 = w[`${head}.ffn1.weight`];
    const ffn1b = w[`${head}.ffn1.bias`];

    // h0 = W_i [V[src]; E]
    const edgeInput = new Float32Array(M * (dV + dE));
    for (let e = 0; e < M; e += 1) {
      const src = graph.edgeSrc[e];
      edgeInput.set(graph.V.subarray(src * dV, src * dV + dV), e * (dV + dE));
      edgeInput.set(graph.E.subarray(e * dE, e * dE + dE), e * (dV + dE) + dV);
    }
    const h0 = new Float32Array(M * dH);
    matmul(edgeInput, M, dV + dE, W_i, base, dH, null, 0, h0);

    const traces = {};
    if (returnIntermediates) traces.h_0 = Float32Array.from(h0);

    let H = new Float32Array(M * dH);
    for (let i = 0; i < H.length; i += 1) H[i] = relu(h0[i]);
    if (returnIntermediates) traces.h_1 = Float32Array.from(H);

    const scatter = new Float32Array(N * dH);
    const message = new Float32Array(M * dH);
    const projected = new Float32Array(M * dH);
    for (let t = 1; t < depth; t += 1) {
      scatter.fill(0);
      for (let e = 0; e < M; e += 1) {
        const dst = graph.edgeDst[e] * dH;
        const hb = e * dH;
        for (let c = 0; c < dH; c += 1) scatter[dst + c] += H[hb + c];
      }
      for (let e = 0; e < M; e += 1) {
        const src = graph.edgeSrc[e] * dH;
        const rev = graph.revEdgeIndex[e] * dH;
        const mb = e * dH;
        for (let c = 0; c < dH; c += 1) message[mb + c] = scatter[src + c] - H[rev + c];
      }
      matmul(message, M, dH, W_h, base, dH, null, 0, projected);
      const next = new Float32Array(M * dH);
      for (let i = 0; i < next.length; i += 1) next[i] = relu(h0[i] + projected[i]);
      H = next;
      if (returnIntermediates) traces[`h_${t + 1}`] = Float32Array.from(H);
    }

    // Mv[v] = sum of incoming edge states
    const Mv = new Float32Array(N * dH);
    for (let e = 0; e < M; e += 1) {
      const dst = graph.edgeDst[e] * dH;
      const hb = e * dH;
      for (let c = 0; c < dH; c += 1) Mv[dst + c] += H[hb + c];
    }
    if (returnIntermediates) traces.M_v = Float32Array.from(Mv);

    const atomInput = new Float32Array(N * (dV + dH));
    for (let v = 0; v < N; v += 1) {
      atomInput.set(graph.V.subarray(v * dV, v * dV + dV), v * (dV + dH));
      atomInput.set(Mv.subarray(v * dH, v * dH + dH), v * (dV + dH) + dV);
    }
    const Hatom = new Float32Array(N * dH);
    matmul(atomInput, N, dV + dH, W_o, base, dH, b_o, base, Hatom);
    for (let i = 0; i < Hatom.length; i += 1) Hatom[i] = relu(Hatom[i]);
    if (returnIntermediates) traces.H = Float32Array.from(Hatom);

    const hG = new Float32Array(B * dH);
    for (let v = 0; v < N; v += 1) {
      const mol = graph.batch[v] * dH;
      const ab = v * dH;
      for (let c = 0; c < dH; c += 1) hG[mol + c] += Hatom[ab + c];
    }
    for (let i = 0; i < hG.length; i += 1) hG[i] /= this.aggNorm;
    if (returnIntermediates) traces.h_G = Float32Array.from(hG);

    const hidden = new Float32Array(B * dH);
    matmul(hG, B, dH, ffn0, base, dH, ffn0b, base, hidden);
    if (returnIntermediates) traces.ffn_hidden = Float32Array.from(hidden);
    const activated = new Float32Array(B * dH);
    for (let i = 0; i < activated.length; i += 1) activated[i] = relu(hidden[i]);

    const headConfig = this.config.heads.find((h) => h.key === head);
    const T = headConfig.n_tasks;
    const logits = new Float32Array(B * T);
    matmul(activated, B, dH, ffn1, k * T, T, ffn1b, k * T, logits);
    if (returnIntermediates) traces.logits = Float32Array.from(logits);

    const outputs = new Float32Array(B * T);
    if (headConfig.kind === "classification") {
      for (let i = 0; i < outputs.length; i += 1) outputs[i] = sigmoid(logits[i]);
    } else {
      const mean = this.weights[`${head}.out_mean`];
      const scale = this.weights[`${head}.out_scale`];
      for (let b = 0; b < B; b += 1) {
        for (let j = 0; j < T; j += 1) {
          outputs[b * T + j] = logits[b * T + j] * scale[k * T + j] + mean[k * T + j];
        }
      }
    }
    return { outputs, traces, nTasks: T };
  }

  /**
   * Full 41-endpoint ensemble prediction.
   *
   * @param {string|string[]} smiles
   * @param {{returnIntermediates?: boolean, signal?: AbortSignal}} options
   */
  predict(smiles, { returnIntermediates = false, signal } = {}) {
    signal?.throwIfAborted();
    const list = typeof smiles === "string" ? [smiles] : smiles;
    const graph = batchMolecules(list);
    const B = graph.numMolecules;
    const total = this.nEndpoints;
    const predictions = new Float32Array(B * total);
    const perModel = {};
    const intermediates = {};
    let column = 0;
    for (const head of this.config.heads) {
      const T = head.n_tasks;
      const stacked = new Float32Array(head.n_models * B * T);
      for (let k = 0; k < head.n_models; k += 1) {
        signal?.throwIfAborted();
        const wantTrace = returnIntermediates && k === 0;
        const { outputs, traces } = this.forwardMember(graph, head.key, k, {
          returnIntermediates: wantTrace,
        });
        stacked.set(outputs, k * B * T);
        if (wantTrace) intermediates[head.key] = traces;
      }
      for (let b = 0; b < B; b += 1) {
        for (let j = 0; j < T; j += 1) {
          let sum = 0;
          for (let k = 0; k < head.n_models; k += 1) sum += stacked[k * B * T + b * T + j];
          predictions[b * total + column + j] = sum / head.n_models;
        }
      }
      perModel[head.key] = stacked;
      column += T;
    }
    return {
      smiles: list,
      predictions,
      tasks: this.tasks,
      batchSize: B,
      nEndpoints: total,
      perModel,
      graph,
      ...(returnIntermediates ? { intermediates } : {}),
      byMolecule: () => structurePredictions(predictions, this.tasks, list),
    };
  }
}

/**
 * Load an exported bundle into a CPU model.
 *
 * @param {{baseUrl: string, precision?: string, read?: Function, signal?: AbortSignal,
 *          onProgress?: Function, cache?: string}} options
 */
export async function createAdmetAiCpuModel({ baseUrl, read, signal, onProgress, cache } = {}) {
  if (typeof baseUrl !== "string" || !baseUrl) throw new TypeError("baseUrl is required");
  const { manifest, weights } = await loadWeights(baseUrl, { read, signal, onProgress, cache });
  const decoded = {};
  for (const [name, t] of Object.entries(weights)) decoded[name] = decodeTensor(t);
  return new AdmetAiCpuModel(manifest, decoded);
}
