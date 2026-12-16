/**
 * CPU reference engines: the full PALM pipeline and the standalone ESM-2 backbone.
 *
 * `createPalmCpuEngine` reproduces upstream `inference.py` end to end — embedder,
 * 5-fold LightAttention ensemble, per-fold `optimal_cutoff` calls and the residue
 * summary — for `PALM`, `PALM_NNK` and `PALM_NNK_OH`, at FP32/FP16/INT8 weight
 * precision, over single or batched variable-length sequences.
 *
 * Zero npm dependencies and zero Node built-ins.
 */
import {
  aggregateFolds,
  decodeBundle,
  loadWeights,
  normalizeSequenceInput,
  oneHotEncode,
  resolveEsm2Config,
  resolveHeadConfig,
  tokenizeSequences,
  validateHeadConfig,
  validateMaskPlaceholder,
  AA20,
  REDUCTION_MODES,
} from "../shared/index.js";
import {
  Esm2Cpu,
  meanPool,
  palmInputSlice,
  residueEmbeddings,
  sliceRows,
} from "./esm2.js";
import { lightAttentionForward } from "./light-attention.js";

export * from "./esm2.js";
export * from "./light-attention.js";

const ESM_BATCHING = ["sequential", "padded"];

async function openBundle(baseUrl, precision, options) {
  if (typeof baseUrl !== "string" || !baseUrl)
    throw new TypeError("baseUrl is required to load weights");
  if (!["fp32", "fp16", "int8"].includes(precision))
    throw new RangeError(`Unknown precision ${precision}`);
  const bundle = await loadWeights(
    `${baseUrl.replace(/\/$/, "")}/${precision}`,
    options,
  );
  return { ...bundle, weights: decodeBundle(bundle.weights) };
}

/** Zero-pad `[L_b, D]` embedding blocks into one `[B, T, D]` batch plus its mask. */
function collate(blocks, dim) {
  const lengths = blocks.map((b) => b.length / dim);
  if (lengths.some((l) => !Number.isInteger(l) || l < 1))
    throw new RangeError("Embedding block does not match the embedding width");
  const length = Math.max(...lengths),
    batch = blocks.length,
    padded = new Float32Array(batch * length * dim),
    mask = new Int32Array(batch * length);
  for (let b = 0; b < batch; b++) {
    padded.set(blocks[b], b * length * dim);
    mask.fill(1, b * length, b * length + lengths[b]);
  }
  return { padded, mask, batch, length, lengths };
}

export class PalmCpuEngine {
  constructor(bundle, { reductionMode, maskPlaceholder, folds, embeddingsAttentionMask } = {}) {
    const config = bundle.config ?? {};
    this.manifest = bundle.manifest;
    this.precision = bundle.manifest?.precision ?? "fp32";
    this.head = validateHeadConfig({ ...resolveHeadConfig(config.head ?? {}) });
    this.variant = this.head.variant;
    this.w = bundle.weights;
    this.folds = this.#resolveFolds(folds);
    if (reductionMode !== undefined && !REDUCTION_MODES.includes(reductionMode))
      throw new RangeError(`Unknown reduction mode: ${reductionMode}`);
    this.reductionMode = reductionMode ?? this.head.reduction_mode;
    this.maskPlaceholder =
      maskPlaceholder === undefined
        ? validateMaskPlaceholder(this.head.mask_placeholder ?? null)
        : validateMaskPlaceholder(maskPlaceholder);
    this.esm2 = config.esm2
      ? new Esm2Cpu({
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
    this.destroyed = false;
  }

  get config() {
    return { esm2: this.esm2?.config ?? null, head: this.head };
  }

  #resolveFolds(folds) {
    if (folds === undefined) return [...this.head.folds];
    const list = Array.isArray(folds) ? folds : [folds];
    if (!list.length) throw new RangeError("Expected at least one fold");
    for (const fold of list)
      if (!this.head.folds.includes(fold))
        throw new RangeError(
          `Unknown fold ${fold}; expected one of ${this.head.folds}`,
        );
    return [...list];
  }

  /** Variant-appropriate embedder; OneHot variants never touch ESM-2. */
  embed(sequences, { esmBatching = "sequential", returnIntermediates = false, maskPlaceholder, signal } = {}) {
    if (!ESM_BATCHING.includes(esmBatching))
      throw new RangeError(`Unknown esmBatching mode: ${esmBatching}`);
    const placeholder =
      maskPlaceholder === undefined
        ? this.maskPlaceholder
        : validateMaskPlaceholder(maskPlaceholder);
    if (!this.esm2)
      return {
        blocks: sequences.map((s, i) => oneHotEncode(s, i)),
        traces: [],
        dim: AA20.length,
      };
    const traces = [],
      blocks = [];
    if (esmBatching === "padded") {
      const tok = tokenizeSequences(sequences, { maskPlaceholder: placeholder }),
        out = this.esm2.forward(tok.tokens, tok.attentionMask, {
          batch: tok.batch,
          width: tok.width,
          returnIntermediates,
          signal,
        });
      for (let b = 0; b < tok.batch; b++)
        blocks.push(palmInputSlice(out, b, tok.seqLens[b]));
      traces.push(out);
    } else
      // Upstream `get_batches()` yields ONE sequence per ESM batch on CPU
      // (`abstract_components.py:231-236`), so only the head ever sees padding.
      for (let i = 0; i < sequences.length; i++) {
        const tok = tokenizeSequences([sequences[i]], {
            maskPlaceholder: placeholder,
          }),
          out = this.esm2.forward(tok.tokens, tok.attentionMask, {
            batch: 1,
            width: tok.width,
            returnIntermediates,
            signal,
          });
        blocks.push(palmInputSlice(out, 0, tok.seqLens[0]));
        traces.push(out);
      }
    return { blocks, traces, dim: this.esm2.config.hidden_size };
  }

  /**
   * Score sequences. `input` is a sequence string, an array of sequences or
   * `{name, sequence}` records, or FASTA/CSV text with `inputType`.
   */
  score(input, options = {}) {
    if (this.destroyed) throw new Error("Engine destroyed");
    const {
      inputType,
      folds,
      reductionMode,
      maskPlaceholder,
      esmBatching = "sequential",
      returnIntermediates = false,
      signal,
      onProgress,
      sequenceColumn,
      nameColumn,
      modelName = this.variant,
    } = options;
    signal?.throwIfAborted();
    const start = performance.now(),
      records = normalizeSequenceInput(input, {
        inputType,
        sequenceColumn,
        nameColumn,
      }),
      sequences = records.map((r) => r.sequence),
      activeFolds = folds === undefined ? this.folds : this.#resolveFolds(folds),
      mode = reductionMode ?? this.reductionMode;
    if (!REDUCTION_MODES.includes(mode))
      throw new RangeError(`Unknown reduction mode: ${mode}`);
    const { blocks, traces, dim } = this.embed(sequences, {
      esmBatching,
      returnIntermediates,
      maskPlaceholder,
      signal,
    });
    onProgress?.({ phase: "embedder", loaded: sequences.length, total: sequences.length });
    const { padded, mask, batch, length, lengths } = collate(blocks, dim);
    const perFold = {},
      headTraces = {};
    for (let i = 0; i < activeFolds.length; i++) {
      signal?.throwIfAborted();
      const fold = activeFolds[i],
        out = lightAttentionForward(padded, mask, {
          weights: this.w,
          prefix: `head.${fold}.`,
          config: { ...this.head, embeddings_dim: dim },
          batch,
          length,
          reductionMode: mode,
          returnIntermediates,
          signal,
        });
      perFold[fold] = out;
      if (returnIntermediates) headTraces[fold] = out.intermediates;
      onProgress?.({ phase: "folds", loaded: i + 1, total: activeFolds.length });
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
    const seqScore = Float32Array.from(results, (r) => r.seqScore);
    return {
      variant: this.variant,
      modelName,
      precision: this.precision,
      folds: activeFolds,
      reductionMode: mode,
      esmBatching,
      embeddings: blocks,
      embeddingsDim: dim,
      batch,
      paddedLength: length,
      lengths,
      mask,
      perFold,
      results,
      seqScore,
      ...(returnIntermediates
        ? { intermediates: { esm: traces.map((t) => t.intermediates), head: headTraces } }
        : {}),
      timingMs: performance.now() - start,
    };
  }

  destroy() {
    this.w = {};
    this.esm2 = null;
    this.destroyed = true;
  }
}

/** Standalone reusable ESM-2 backbone (no PALM head in the bundle). */
export class Esm2CpuEngine {
  constructor(bundle, { embeddingsAttentionMask } = {}) {
    const config = bundle.config?.esm2 ?? bundle.config;
    this.manifest = bundle.manifest;
    this.precision = bundle.manifest?.precision ?? "fp32";
    this.config = resolveEsm2Config(config);
    this.model = new Esm2Cpu({
      config,
      weights: bundle.weights,
      embeddingsAttentionMask,
    });
    this.destroyed = false;
  }

  /**
   * Embed sequences and return both residue windows:
   * `residueEmbeddings` is the conventional `[:, 1:L+1]`, `palmInput` the upstream
   * PALM `[:, :L]` slice that keeps `<cls>` and drops the final residue.
   */
  embed(input, options = {}) {
    if (this.destroyed) throw new Error("Engine destroyed");
    const {
      inputType,
      maskPlaceholder = null,
      padded = false,
      returnIntermediates = false,
      signal,
      sequenceColumn,
      nameColumn,
    } = options;
    signal?.throwIfAborted();
    const start = performance.now(),
      records = normalizeSequenceInput(input, {
        inputType,
        sequenceColumn,
        nameColumn,
      }),
      sequences = records.map((r) => r.sequence),
      runs = padded ? [sequences] : sequences.map((s) => [s]),
      out = [],
      traces = [];
    for (const group of runs) {
      const tok = tokenizeSequences(group, { maskPlaceholder }),
        result = this.model.forward(tok.tokens, tok.attentionMask, {
          batch: tok.batch,
          width: tok.width,
          returnIntermediates,
          signal,
        });
      traces.push(result);
      for (let b = 0; b < tok.batch; b++) {
        const length = tok.seqLens[b],
          residues = residueEmbeddings(result, b, length);
        out.push({
          name: records[out.length].name,
          sequence: group[b],
          length,
          tokens: tok.tokens.slice(b * tok.width, (b + 1) * tok.width),
          lastHiddenState: sliceRows(result.lastHiddenState, result, b, 0, tok.width),
          residueEmbeddings: residues,
          palmInput: palmInputSlice(result, b, length),
          meanPooled: meanPool(residues, length, this.config.hidden_size),
        });
      }
    }
    return {
      model: this.config.model_name,
      precision: this.precision,
      sequences: out,
      ...(returnIntermediates
        ? { intermediates: traces.map((t) => t.intermediates) }
        : {}),
      timingMs: performance.now() - start,
    };
  }

  destroy() {
    this.model = null;
    this.destroyed = true;
  }
}

/**
 * Load `<baseUrl>/<precision>` and build the PALM CPU engine.
 *
 * `baseUrl` points at a bundle directory (`weights/palm`, `weights/palm_nnk`,
 * `weights/palm_nnk_oh`); the variant comes from the manifest, so swapping the URL
 * is the only difference between the three heads.
 */
export async function createPalmCpuEngine({
  baseUrl,
  precision = "fp32",
  reductionMode,
  maskPlaceholder,
  folds,
  embeddingsAttentionMask,
  ...options
} = {}) {
  const bundle = await openBundle(baseUrl, precision, options);
  if (!bundle.config?.head)
    throw new Error("Bundle manifest has no PALM head config");
  return new PalmCpuEngine(bundle, {
    reductionMode,
    maskPlaceholder,
    folds,
    embeddingsAttentionMask,
  });
}

/** Load `<baseUrl>/<precision>` and build the standalone ESM-2 CPU engine. */
export async function createEsm2CpuEngine({
  baseUrl,
  precision = "fp32",
  embeddingsAttentionMask,
  ...options
} = {}) {
  const bundle = await openBundle(baseUrl, precision, options);
  if (!bundle.config?.esm2)
    throw new Error("Bundle manifest has no ESM-2 config");
  return new Esm2CpuEngine(bundle, { embeddingsAttentionMask });
}
