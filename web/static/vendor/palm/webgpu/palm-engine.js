/**
 * PALM LightAttention WebGPU head and the end-to-end PALM engine.
 *
 * Reproduces upstream `src/cli/inference.py` on the GPU for `PALM`, `PALM_NNK` and
 * `PALM_NNK_OH`: embedder, 5-fold LightAttention ensemble, per-fold `optimal_cutoff`
 * calls and the residue summary, at FP32 / FP16 / INT8 weight precision, over single
 * or batched variable-length sequences.
 *
 * The embedder and all five folds are encoded into ONE command submission, so a warm
 * inference costs a single GPU round trip.
 *
 * Zero npm dependencies and zero Node built-ins.
 */
import {
  AA20,
  REDUCTION_MODES,
  aggregateFolds,
  convOutputDim,
  normalizeSequenceInput,
  oneHotEncode,
  resolveHeadConfig,
  tokenizeSequences,
  validateHeadConfig,
  validateMaskPlaceholder,
} from "../shared/index.js";
import {
  ATTENTION_MODES,
  Esm2Gpu,
  openGpuBundle,
} from "./esm2-engine.js";
import { matmulSource } from "./esm2-shaders.js";
import {
  BATCHNORM_EPS,
  REDUCTION_IDS,
  applyAttentionSource,
  batchNormSource,
  convolutionSource,
  logitMeanSource,
  maskFillSource,
  maskedSoftmaxSource,
  oneHotSource,
  permuteSource,
  reduceSource,
  reluSource,
} from "./palm-shaders.js";

export const ESM_BATCHING = ["sequential", "padded"];
export const TIMING_MODES = ["total", "split"];

const PARAM_ORDER = [
  "batch",
  "len",
  "dim",
  "outDim",
  "kernel",
  "heads",
  "stride",
  "flags",
  "eps",
  "scale",
  "alpha",
  "beta",
];

const pack = (v) => PARAM_ORDER.map((k) => v[k] ?? 0);

/** Zero-padded `[B, T]` geometry for a batch of variable-length sequences. */
function collate(lengths) {
  const length = Math.max(...lengths),
    batch = lengths.length,
    mask = new Int32Array(batch * length);
  for (let b = 0; b < batch; b++) mask.fill(1, b * length, b * length + lengths[b]);
  return { mask, batch, length };
}

/**
 * One fold of the LightAttention head, encoded into the runtime's open encoder.
 *
 * `paddedInput` is `[B, dim, T]` (the `padded_input` trace), `maskBuffer` is
 * `[B, T]`; outputs are the `mlp_logits`, `residue_probs` and `seq_score` buffers
 * plus every intermediate when `save` is supplied.
 */
export async function encodeLightAttention(
  runtime,
  paddedInput,
  maskBuffer,
  {
    weights,
    prefix,
    config,
    batch,
    length,
    reductionMode,
    temperature,
    hasMask,
    save,
    signal,
  },
) {
  const rt = runtime,
    dim = config.embeddings_dim,
    channels = convOutputDim(config),
    kernel = config.kernel_size,
    outputDim = config.output_dim,
    rows = batch * length,
    mode = REDUCTION_IDS[reductionMode];
  if (mode === undefined) throw new RangeError(`Unknown reduction mode: ${reductionMode}`);
  const get = (name) => {
    const t = weights[prefix + name];
    if (!t) throw new Error(`Missing head weight ${prefix}${name}`);
    return t;
  };
  const trace = (name, buffer, n) => {
    if (!save) return;
    rt.pin(buffer);
    save(name, buffer, n);
  };
  const elem = (code, reads, n, values, workgroupSize = 256) => {
    const g = rt.grid(n, workgroupSize);
    return rt.run(code, reads, [n], pack({ ...values, stride: g.stride }), g.groups);
  };
  const linear = async (x, index, K, N, M = rows) => {
    const w = get(`mlp.${index}.weight`),
      b = weights[`${prefix}mlp.${index}.bias`];
    return rt.run(
      matmulSource(w.dtype, rt.useF16),
      [x, w.buffer, b?.buffer ?? rt.zero, w.scales],
      [M * N],
      pack({ len: M, dim: K, outDim: N, flags: b ? 1 : 0 }),
      [Math.ceil(N / 16), Math.ceil(M / 16), 1],
    );
  };
  const conv = async (name) => {
    const w = get(`${name}.weight`),
      b = get(`${name}.bias`);
    if (w.elements !== dim * kernel * channels)
      throw new RangeError(
        `${prefix}${name}.weight does not match [in_channels * kernel_size, out_channels]`,
      );
    return rt.run(
      convolutionSource(w.dtype, rt.useF16),
      [paddedInput, w.buffer, b.buffer, w.scales, maskBuffer],
      [batch * channels * length],
      pack({
        batch,
        len: length,
        dim,
        outDim: channels,
        kernel,
        flags: hasMask ? 1 : 0,
      }),
      [Math.ceil(channels / 32), Math.ceil(length / 8), batch],
    );
  };
  const batchNorm = async (x, index, width) => {
    const g = rt.grid(rows * width, 256);
    return rt.run(
      batchNormSource(),
      [
        x,
        get(`mlp.${index}.weight`).buffer,
        get(`mlp.${index}.bias`).buffer,
        get(`mlp.${index}.running_mean`).buffer,
        get(`mlp.${index}.running_var`).buffer,
      ],
      [rows * width],
      pack({ len: rows, dim: width, stride: g.stride, eps: BATCHNORM_EPS }),
      g.groups,
    );
  };

  signal?.throwIfAborted();
  const featureConv = await conv("feature_convolution"),
    attentionConv = await conv("attention_convolution");
  trace("feature_conv", featureConv, batch * channels * length);
  trace("attention_conv", attentionConv, batch * channels * length);
  if (save) {
    const masked = await elem(
      maskFillSource(),
      [attentionConv, maskBuffer],
      batch * channels * length,
      { batch, len: length, outDim: channels, flags: hasMask ? 1 : 0 },
    );
    trace("attention_masked", masked, batch * channels * length);
  }
  const attentionWeights = await rt.run(
    maskedSoftmaxSource(),
    [attentionConv, maskBuffer],
    [batch * channels * length],
    pack({ len: length, outDim: channels, flags: hasMask ? 1 : 0 }),
    [channels, batch, 1],
  );
  trace("attention_weights", attentionWeights, batch * channels * length);
  const attentionApplied = await elem(
    applyAttentionSource(),
    [featureConv, attentionWeights],
    batch * channels * length,
    { batch, len: length, outDim: channels },
  );
  trace("attention_applied", attentionApplied, batch * channels * length);
  if (!save) rt.recycle(featureConv, attentionConv, attentionWeights);

  signal?.throwIfAborted();
  // nn.Sequential slots: the inert Dropout and the ReLU carry no weights.
  let raw;
  if (config.post_attention === "linear") {
    raw = await linear(attentionApplied, 0, channels, outputDim);
  } else if (config.post_attention === "mlp") {
    const dense = await linear(attentionApplied, 0, channels, 32),
      activated = await elem(reluSource(), [dense], rows * 32, { len: rows * 32 });
    rt.recycle(dense);
    const normed = await batchNorm(activated, 3, 32);
    rt.recycle(activated);
    raw = await linear(normed, 4, 32, outputDim);
    rt.recycle(normed);
  } else {
    let h = await linear(attentionApplied, 0, channels, 256);
    for (const [index, inDim, outDimension] of [
      [0, 256, 256],
      [3, 256, 64],
      [6, 64, 32],
    ]) {
      if (index !== 0) {
        const next = await linear(h, index, inDim, outDimension);
        rt.recycle(h);
        h = next;
      }
      const activated = await elem(reluSource(), [h], rows * outDimension, {
        len: rows * outDimension,
      });
      rt.recycle(h);
      h = activated;
    }
    const normed = await batchNorm(h, 8, 32);
    rt.recycle(h);
    raw = await linear(normed, 9, 32, outputDim);
    rt.recycle(normed);
  }
  if (!save) rt.recycle(attentionApplied);
  const mlpLogits = rt.pin(raw);
  trace("mlp_logits", mlpLogits, rows * outputDim);
  const logits =
    outputDim === 1
      ? mlpLogits
      : await elem(logitMeanSource(), [mlpLogits], rows, { len: rows, dim: outputDim });

  signal?.throwIfAborted();
  const [residueProbs, seqScore] = await rt.run(
    reduceSource(),
    [logits, maskBuffer],
    [rows, batch],
    pack({
      batch,
      len: length,
      flags: mode | (hasMask ? 8 : 0),
      alpha: temperature,
      // `mean` NaN-fills padding (torch.nanmean); WGSL has no NaN literal.
      beta: NaN,
    }),
    [batch, 1, 1],
  );
  rt.pin(residueProbs);
  rt.pin(seqScore);
  trace("residue_probs", residueProbs, rows);
  trace("seq_score", seqScore, batch);
  if (logits !== mlpLogits) rt.recycle(logits);
  return {
    channels,
    mlpLogits: { buffer: mlpLogits, n: rows * outputDim },
    residueProbs: { buffer: residueProbs, n: rows },
    seqScore: { buffer: seqScore, n: batch },
  };
}

export class PalmEngine {
  constructor(
    bundle,
    {
      reductionMode,
      maskPlaceholder,
      folds,
      embeddingsAttentionMask,
      attentionMode = "auto",
    } = {},
  ) {
    if (!ATTENTION_MODES.includes(attentionMode))
      throw new RangeError(`Unknown attentionMode: ${attentionMode}`);
    const config = bundle.config ?? {};
    this.runtime = bundle.runtime;
    this.manifest = bundle.manifest;
    this.precision = bundle.manifest?.precision ?? "fp32";
    this.adapterInfo = bundle.adapterInfo;
    this.attentionMode = attentionMode;
    this.head = validateHeadConfig({ ...resolveHeadConfig(config.head ?? {}) });
    this.variant = this.head.variant;
    this.w = bundle.weights;
    this.scalars = bundle.scalars;
    this.folds = this.#resolveFolds(folds);
    if (reductionMode !== undefined && !REDUCTION_MODES.includes(reductionMode))
      throw new RangeError(`Unknown reduction mode: ${reductionMode}`);
    this.reductionMode = reductionMode ?? this.head.reduction_mode;
    this.maskPlaceholder =
      maskPlaceholder === undefined
        ? validateMaskPlaceholder(this.head.mask_placeholder ?? null)
        : validateMaskPlaceholder(maskPlaceholder);
    this.esm2 = config.esm2
      ? new Esm2Gpu(this.runtime, {
          config: config.esm2,
          weights: this.w,
          embeddingsAttentionMask,
        })
      : null;
    if (!this.esm2 && this.head.embedder !== "onehot")
      throw new Error(
        `Bundle for ${this.variant} is missing its ${this.head.embedder} backbone`,
      );
    for (const fold of this.folds)
      if (!this.w[`head.${fold}.feature_convolution.weight`])
        throw new Error(`Bundle is missing weights for ${fold}`);
  }

  get config() {
    return { esm2: this.esm2?.config ?? null, head: this.head };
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

  #resolveFolds(folds) {
    if (folds === undefined) return [...this.head.folds];
    const list = Array.isArray(folds) ? folds : [folds];
    if (!list.length) throw new RangeError("Expected at least one fold");
    for (const fold of list)
      if (!this.head.folds.includes(fold))
        throw new RangeError(`Unknown fold ${fold}; expected one of ${this.head.folds}`);
    return [...list];
  }

  /** `temperature` is a learnable scalar read off the host at load time. */
  #temperature(fold, mode) {
    if (mode !== "weighted_mean_three") return 1;
    const t = this.scalars[`head.${fold}.temperature`];
    if (!t) throw new Error(`Missing head weight head.${fold}.temperature`);
    return t[0];
  }

  /**
   * Score sequences. `input` is a sequence string, an array of sequences or
   * `{name, sequence}` records, or FASTA/CSV text with `inputType`.
   */
  async score(input, options = {}) {
    if (this.runtime.destroyed) throw new Error("Engine destroyed");
    const {
      inputType,
      folds,
      reductionMode,
      maskPlaceholder,
      esmBatching = "sequential",
      attentionMode = this.attentionMode,
      returnIntermediates = false,
      timing = "total",
      signal,
      onProgress,
      sequenceColumn,
      nameColumn,
      modelName = this.variant,
    } = options;
    if (!ESM_BATCHING.includes(esmBatching))
      throw new RangeError(`Unknown esmBatching mode: ${esmBatching}`);
    if (!ATTENTION_MODES.includes(attentionMode))
      throw new RangeError(`Unknown attentionMode: ${attentionMode}`);
    if (!TIMING_MODES.includes(timing))
      throw new RangeError(`Unknown timing mode: ${timing}`);
    signal?.throwIfAborted();
    const started = performance.now(),
      records = normalizeSequenceInput(input, { inputType, sequenceColumn, nameColumn }),
      sequences = records.map((r) => r.sequence),
      activeFolds = folds === undefined ? this.folds : this.#resolveFolds(folds),
      mode = reductionMode ?? this.reductionMode,
      placeholder =
        maskPlaceholder === undefined
          ? this.maskPlaceholder
          : validateMaskPlaceholder(maskPlaceholder);
    if (!REDUCTION_MODES.includes(mode))
      throw new RangeError(`Unknown reduction mode: ${mode}`);
    const rt = this.runtime,
      dim = this.esm2 ? this.esm2.config.hidden_size : AA20.length;
    rt.begin();
    try {
      const traces = {},
        esmTraceSets = [],
        tokenGrids = [];
      // Upstream `get_batches()` yields ONE sequence per ESM batch on CPU
      // (`abstract_components.py:231-236`), so only the head ever sees padding.
      const groups = this.esm2
        ? esmBatching === "padded"
          ? [sequences]
          : sequences.map((s) => [s])
        : [];
      let lengths;
      if (this.esm2) {
        lengths = [];
        for (const group of groups)
          for (const sequence of group) lengths.push([...sequence].length);
      } else lengths = sequences.map((s) => [...s].length);
      const { mask, batch, length } = collate(lengths),
        rows = batch * length;
      rt.admit(rows * dim * 4, `PALM head input for batch ${batch} x length ${length}`);
      rt.admit(
        batch * convOutputDim({ ...this.head, embeddings_dim: dim }) * length * 4,
        `PALM convolution output for batch ${batch} x length ${length}`,
      );
      if (length > rt.limits.maxComputeWorkgroupsPerDimension)
        throw new RangeError(
          `Padded length ${length} exceeds maxComputeWorkgroupsPerDimension ` +
            `${rt.limits.maxComputeWorkgroupsPerDimension}`,
        );
      const maskBuffer = rt.pin(rt.buffer(mask, true)),
        hasMask = mask.some((v) => v === 0);
      let headInput;

      if (this.esm2) {
        headInput = rt.pin(rt.buffer(rows * dim * 4, true));
        rt.encoder.clearBuffer(headInput);
        let sequenceIndex = 0;
        for (let gi = 0; gi < groups.length; gi++) {
          signal?.throwIfAborted();
          const tok = tokenizeSequences(groups[gi], { maskPlaceholder: placeholder }),
            esmTraces = {},
            save = returnIntermediates
              ? (name, buffer, n) => {
                  esmTraces[name] = { buffer, n };
                }
              : undefined;
          const { output } = await this.esm2.encode(tok.tokens, tok.attentionMask, {
            batch: tok.batch,
            width: tok.width,
            save,
            signal,
            onProgress,
            attentionMode,
          });
          tokenGrids.push(tok);
          for (const [name, t] of Object.entries(esmTraces))
            traces[`esm.${gi}.${name}`] = t;
          esmTraceSets.push(gi);
          // `last_hidden_state[b, :s_len]` (`embedders.py:177`): PALM keeps <cls> at
          // row 0 and drops the final residue and <eos>. Rows are contiguous, so the
          // slice is a straight buffer copy into the zero-padded head input.
          for (let b = 0; b < tok.batch; b++) {
            const L = tok.seqLens[b];
            rt.encoder.copyBufferToBuffer(
              output,
              b * tok.width * dim * 4,
              headInput,
              sequenceIndex * length * dim * 4,
              L * dim * 4,
            );
            sequenceIndex++;
          }
          // The slice is encoded, so the backbone output may back the next group.
          if (!returnIntermediates) {
            rt.unpin(output);
            rt.recycleExcept([maskBuffer, headInput]);
          }
        }
        onProgress?.({ phase: "embedder", loaded: sequences.length, total: sequences.length });
      } else {
        // OneHot 20-AA encoding: residue indices on the host, the one-hot grid in WGSL.
        const indices = new Int32Array(rows).fill(-1);
        sequences.forEach((sequence, b) => {
          const residues = [...sequence];
          for (let t = 0; t < residues.length; t++) {
            const j = AA20.indexOf(residues[t]);
            // Delegate the rejection message to the shared encoder, verbatim.
            if (j < 0) oneHotEncode(sequence, b);
            indices[b * length + t] = j;
          }
        });
        const indexBuffer = rt.buffer(indices, true),
          g = rt.grid(rows * dim, 256);
        headInput = rt.pin(
          await rt.run(
            oneHotSource(),
            [indexBuffer],
            [rows * dim],
            pack({ batch, len: length, dim, stride: g.stride }),
            g.groups,
          ),
        );
        rt.recycle(indexBuffer);
        onProgress?.({ phase: "embedder", loaded: sequences.length, total: sequences.length });
      }

      let esmMs = performance.now() - started;
      if (timing === "split") await rt.flush({ wait: true });
      const headStarted = performance.now();
      if (timing === "split") esmMs = headStarted - started;

      // LA_custom_collate hands the module [B, H, T]; this is the one permute.
      const pg = rt.grid(rows * dim, 256),
        paddedInput = rt.pin(
          await rt.run(
            permuteSource(),
            [headInput, maskBuffer],
            [rows * dim],
            pack({
              batch,
              len: length,
              dim,
              stride: pg.stride,
              flags: hasMask ? 1 : 0,
            }),
            pg.groups,
          ),
        );
      const headConfig = { ...this.head, embeddings_dim: dim },
        perFoldOut = {};
      for (let i = 0; i < activeFolds.length; i++) {
        signal?.throwIfAborted();
        const fold = activeFolds[i],
          headTraces = {},
          save = returnIntermediates
            ? (name, buffer, n) => {
                headTraces[name] = { buffer, n };
              }
            : undefined;
        if (returnIntermediates) {
          save("padded_input", paddedInput, rows * dim);
        }
        const out = await encodeLightAttention(rt, paddedInput, maskBuffer, {
          weights: this.w,
          prefix: `head.${fold}.`,
          config: headConfig,
          batch,
          length,
          reductionMode: mode,
          temperature: this.#temperature(fold, mode),
          hasMask,
          save,
          signal,
        });
        perFoldOut[fold] = out;
        traces[`fold.${fold}.mlpLogits`] = out.mlpLogits;
        traces[`fold.${fold}.residueProbs`] = out.residueProbs;
        traces[`fold.${fold}.seqScore`] = out.seqScore;
        for (const [name, t] of Object.entries(headTraces))
          traces[`head.${fold}.${name}`] = t;
        onProgress?.({ phase: "folds", loaded: i + 1, total: activeFolds.length });
      }
      for (let b = 0; b < batch; b++)
        traces[`embedding.${b}`] = {
          buffer: headInput,
          n: lengths[b] * dim,
          byteOffset: b * length * dim * 4,
        };

      const values = await rt.readOutputs(traces, signal),
        headMs = performance.now() - headStarted;
      const embeddings = lengths.map((_, b) => values[`embedding.${b}`]),
        perFold = {};
      for (const fold of activeFolds) {
        const temperature = this.#temperature(fold, mode);
        perFold[fold] = {
          batch,
          length,
          channels: perFoldOut[fold].channels,
          reductionMode: mode,
          mask,
          mlpLogits: values[`fold.${fold}.mlpLogits`],
          residueProbs: values[`fold.${fold}.residueProbs`],
          seqScore: values[`fold.${fold}.seqScore`],
          ...(mode === "weighted_mean_three" ? { temperature } : {}),
        };
      }
      const results = records.map((record, b) => {
        const perFoldSeqScore = {},
          perFoldResidueScores = {};
        for (const fold of activeFolds) {
          perFoldSeqScore[fold] = perFold[fold].seqScore[b];
          // `inference.py:218` reports o_unflattened[j, :seq_len].
          perFoldResidueScores[fold] = perFold[fold].residueProbs.slice(
            b * length,
            b * length + lengths[b],
          );
        }
        return aggregateFolds({
          name: record.name,
          sequence: record.sequence,
          perFoldSeqScore,
          perFoldResidueScores,
          optimalCutoff: this.head.optimal_cutoff,
          folds: activeFolds,
        });
      });
      const out = {
        variant: this.variant,
        modelName,
        precision: this.precision,
        folds: activeFolds,
        reductionMode: mode,
        esmBatching,
        embeddings,
        embeddingsDim: dim,
        batch,
        paddedLength: length,
        lengths,
        mask,
        perFold,
        results,
        seqScore: Float32Array.from(results, (r) => r.seqScore),
        timingMs: {
          esmMs,
          headMs,
          totalMs: performance.now() - started,
          phase: timing,
        },
      };
      if (returnIntermediates) {
        const esm = esmTraceSets.map((gi) => {
          const tok = tokenGrids[gi],
            entry = { tokens: tok.tokens, attention_mask: tok.attentionMask },
            prefix = `esm.${gi}.`;
          for (const [key, value] of Object.entries(values))
            if (key.startsWith(prefix)) entry[key.slice(prefix.length)] = value;
          return entry;
        });
        const head = {};
        for (const fold of activeFolds) {
          const prefix = `head.${fold}.`,
            entry = { mask };
          for (const [key, value] of Object.entries(values))
            if (key.startsWith(prefix)) entry[key.slice(prefix.length)] = value;
          if (mode === "weighted_mean_three")
            entry.temperature = Float32Array.of(this.#temperature(fold, mode));
          head[fold] = entry;
        }
        out.intermediates = { esm, head };
      }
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

/**
 * Load `<baseUrl>/<precision>` and build the PALM WebGPU engine.
 *
 * `baseUrl` points at a bundle directory (`weights/palm`, `weights/palm_nnk`,
 * `weights/palm_nnk_oh`); the variant comes from the manifest, so swapping the URL
 * is the only difference between the three heads.
 */
export async function createPalmEngine({
  baseUrl,
  precision = "fp32",
  device,
  useF16 = true,
  cache = "none",
  cacheName,
  read,
  signal,
  onProgress,
  reductionMode,
  maskPlaceholder,
  folds,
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
    if (!bundle.config?.head)
      throw new Error("Bundle manifest has no PALM head config");
    return new PalmEngine(bundle, {
      reductionMode,
      maskPlaceholder,
      folds,
      embeddingsAttentionMask,
      attentionMode,
    });
  } catch (e) {
    bundle.runtime.destroy();
    throw e;
  }
}
