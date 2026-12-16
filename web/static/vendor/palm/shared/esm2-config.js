/**
 * Reusable MIT ESM-2 configuration presets plus the PALM head defaults.
 *
 * Every field here is what the four published ESM-2 checkpoints actually differ in,
 * so one config-driven backbone covers `8M / 35M / 150M / 650M` with no hardcoded
 * layer, width or head counts anywhere in `cpu/` or `webgpu/`.
 */

/** Shared across all ESM-2 UR50D releases (`config.json` of each checkpoint). */
const ESM2_COMMON = {
  vocab_size: 33,
  layer_norm_eps: 1e-5,
  hidden_act: "gelu",
  position_embedding_type: "rotary",
  emb_layer_norm_before: false,
  token_dropout: true,
  mask_token_id: 32,
  bos_token_id: 0,
  eos_token_id: 2,
  pad_token_id: 1,
  unk_token_id: 3,
  rope_theta: 10000.0,
  // EsmEmbeddings hardcodes 0.15 * 0.8 as the training mask ratio.
  mask_ratio_train: 0.15 * 0.8,
};

export const ESM2_PRESETS = {
  esm2_t6_8M: {
    ...ESM2_COMMON,
    model_name: "esm2_t6_8M_UR50D",
    num_layers: 6,
    hidden_size: 320,
    num_heads: 20,
    head_dim: 16,
    intermediate_size: 1280,
  },
  esm2_t12_35M: {
    ...ESM2_COMMON,
    model_name: "esm2_t12_35M_UR50D",
    num_layers: 12,
    hidden_size: 480,
    num_heads: 20,
    head_dim: 24,
    intermediate_size: 1920,
  },
  esm2_t30_150M: {
    ...ESM2_COMMON,
    model_name: "esm2_t30_150M_UR50D",
    num_layers: 30,
    hidden_size: 640,
    num_heads: 20,
    head_dim: 32,
    intermediate_size: 2560,
  },
  esm2_t33_650M: {
    ...ESM2_COMMON,
    model_name: "esm2_t33_650M_UR50D",
    num_layers: 33,
    hidden_size: 1280,
    num_heads: 20,
    head_dim: 64,
    intermediate_size: 5120,
  },
};

/** Embedding width per PALM embedder name (`predictors.py:380-387`). */
export const EMBEDDING_DIMS = {
  esm2_t6_8M_UR50D: 320,
  esm2_t12_35M_UR50D: 480,
  esm2_t30_150M_UR50D: 640,
  esm2_t33_650M_UR50D: 1280,
  onehot: 20,
  zscale: 5,
};

export const REDUCTION_MODES = [
  "weighted_mean_three",
  "weighted_mean_two",
  "weighted_mean",
  "max",
  "mean",
  "sum",
];

export const POST_ATTENTION_MODES = ["mlp", "mlp_deep", "linear"];

export const FOLDS = ["fold1", "fold2", "fold3", "fold4", "fold5"];

/**
 * Head hyper-parameters shared by all 15 published checkpoints; only
 * `optimal_cutoff` differs per fold (each `model.yaml` under `PALM_models`).
 */
const HEAD_COMMON = {
  output_dim: 1,
  kernel_size: 5,
  padding: 2,
  post_attention: "mlp",
  conv1d_output_dim: -1,
  reduction_mode: "weighted_mean_three",
  penalty_weight: 0.0,
  residue_prediction_mode: false,
  mean_pool: false,
  n_copies: 1,
  folds: FOLDS,
};

export const PALM_HEAD_PRESETS = {
  PALM: {
    ...HEAD_COMMON,
    variant: "PALM",
    embedder: "esm2_t6_8M_UR50D",
    embeddings_dim: 320,
    mask_placeholder: "#",
    optimal_cutoff: {
      fold1: 0.42,
      fold2: 0.34,
      fold3: 0.34,
      fold4: 0.35000000000000003,
      fold5: 0.42,
    },
  },
  PALM_NNK: {
    ...HEAD_COMMON,
    variant: "PALM_NNK",
    embedder: "esm2_t6_8M_UR50D",
    embeddings_dim: 320,
    mask_placeholder: "#",
    optimal_cutoff: {
      fold1: 0.37,
      fold2: 0.31,
      fold3: 0.39,
      fold4: 0.33,
      fold5: 0.35000000000000003,
    },
  },
  PALM_NNK_OH: {
    ...HEAD_COMMON,
    variant: "PALM_NNK_OH",
    embedder: "onehot",
    embeddings_dim: 20,
    mask_placeholder: null,
    optimal_cutoff: {
      fold1: 0.35000000000000003,
      fold2: 0.32,
      fold3: 0.33,
      fold4: 0.31,
      fold5: 0.36,
    },
  },
};

/** Bundle directory name -> head variant, for `weights/<bundle>/<precision>`. */
export const BUNDLE_VARIANTS = {
  palm: "PALM",
  palm_nnk: "PALM_NNK",
  palm_nnk_oh: "PALM_NNK_OH",
};

const POSITIVE_INTS = [
  "num_layers",
  "hidden_size",
  "num_heads",
  "head_dim",
  "intermediate_size",
  "vocab_size",
];

export function validateEsm2Config(config) {
  if (!config || typeof config !== "object")
    throw new TypeError("Expected an ESM-2 config object");
  for (const key of POSITIVE_INTS)
    if (!Number.isSafeInteger(config[key]) || config[key] <= 0)
      throw new RangeError(`ESM-2 config.${key} must be a positive integer`);
  if (config.head_dim * config.num_heads !== config.hidden_size)
    throw new RangeError("ESM-2 config: num_heads * head_dim != hidden_size");
  if (config.head_dim % 2)
    throw new RangeError("ESM-2 config: head_dim must be even for split-half RoPE");
  if (config.position_embedding_type !== "rotary")
    throw new RangeError("Only rotary ESM-2 checkpoints are supported");
  if (config.hidden_act !== "gelu")
    throw new RangeError("Only the exact-erf GELU activation is supported");
  if (!(config.layer_norm_eps > 0))
    throw new RangeError("ESM-2 config.layer_norm_eps must be positive");
  if (!(config.rope_theta > 0))
    throw new RangeError("ESM-2 config.rope_theta must be positive");
  if (typeof config.token_dropout !== "boolean")
    throw new TypeError("ESM-2 config.token_dropout must be a boolean");
  if (config.emb_layer_norm_before)
    throw new RangeError("emb_layer_norm_before checkpoints are not supported");
  for (const key of ["mask_token_id", "bos_token_id", "eos_token_id", "pad_token_id"])
    if (
      !Number.isSafeInteger(config[key]) ||
      config[key] < 0 ||
      config[key] >= config.vocab_size
    )
      throw new RangeError(`ESM-2 config.${key} is outside the vocabulary`);
  if (!(config.mask_ratio_train >= 0 && config.mask_ratio_train < 1))
    throw new RangeError("ESM-2 config.mask_ratio_train must be in [0, 1)");
  return config;
}

export function validateHeadConfig(config) {
  if (!config || typeof config !== "object")
    throw new TypeError("Expected a PALM head config object");
  if (!Number.isSafeInteger(config.embeddings_dim) || config.embeddings_dim < 1)
    throw new RangeError("Head config.embeddings_dim must be a positive integer");
  if (!Number.isSafeInteger(config.output_dim) || config.output_dim < 1)
    throw new RangeError("Head config.output_dim must be a positive integer");
  if (!Number.isSafeInteger(config.kernel_size) || config.kernel_size % 2 === 0)
    throw new RangeError("Even-sized convolutional filters are not supported");
  if (!POST_ATTENTION_MODES.includes(config.post_attention))
    throw new RangeError(
      `Provided option for post-attention ${config.post_attention} is not supported`,
    );
  if (!REDUCTION_MODES.includes(config.reduction_mode))
    throw new RangeError(`Unknown reduction mode: ${config.reduction_mode}`);
  if (config.residue_prediction_mode) throw new RangeError("not supported");
  if (!Array.isArray(config.folds) || !config.folds.length)
    throw new RangeError("Head config.folds must be a non-empty array");
  for (const fold of config.folds)
    if (
      typeof fold !== "string" ||
      !config.optimal_cutoff ||
      typeof config.optimal_cutoff[fold] !== "number"
    )
      throw new RangeError(`Missing optimal_cutoff for fold ${fold}`);
  if (
    config.mask_placeholder !== null &&
    config.mask_placeholder !== undefined &&
    typeof config.mask_placeholder !== "string"
  )
    throw new TypeError("Head config.mask_placeholder must be a string or null");
  return config;
}

/** Accept a preset name or a full config object, always returning a validated clone. */
export function resolveEsm2Config(nameOrConfig) {
  if (typeof nameOrConfig === "string") {
    const preset = ESM2_PRESETS[nameOrConfig];
    if (!preset)
      throw new RangeError(
        `Unknown ESM-2 preset ${nameOrConfig}; expected one of ${Object.keys(ESM2_PRESETS)}`,
      );
    return validateEsm2Config({ ...preset });
  }
  return validateEsm2Config({ ...nameOrConfig });
}

export function resolveHeadConfig(nameOrConfig) {
  if (typeof nameOrConfig === "string") {
    const preset =
      PALM_HEAD_PRESETS[nameOrConfig] ??
      PALM_HEAD_PRESETS[BUNDLE_VARIANTS[nameOrConfig]];
    if (!preset)
      throw new RangeError(
        `Unknown PALM variant ${nameOrConfig}; expected one of ${Object.keys(PALM_HEAD_PRESETS)}`,
      );
    return validateHeadConfig({ ...preset });
  }
  return validateHeadConfig({ ...nameOrConfig });
}

/** `conv1d_output_dim <= 0` means "same width as the embeddings" (`light_attention.py:68`). */
export function convOutputDim(config) {
  return config.conv1d_output_dim > 0
    ? config.conv1d_output_dim
    : config.embeddings_dim;
}
