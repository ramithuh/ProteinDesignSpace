import {
  prepareInput,
  decodeTokens,
  validatePositions,
  locateCdrPositions,
  CANONICAL_AAS,
  CANONICAL_AA_IDS,
  SPECIAL_TOKEN_SET,
  MASK_TOKEN_ID,
  PAD_TOKEN_ID,
  MAX_SEQUENCE_LENGTH,
} from "./input.js";

/**
 * Backend-agnostic task orchestration for the complete AbLang2 Mode Matrix
 * (ARCHITECTURE.md §3). All neural arithmetic lives in the engine; everything
 * here is masking, truncation and the upstream probability post-processing.
 *
 * Engine contract:
 *   `engine.config`                       the manifest config block
 *   `engine.forward(tokens, options)`     `{ hiddenStates, logits, ... }`
 *   `engine.supportsRowOnly`              opt-in single-row logit extraction
 */
export const TASK_MODES = Object.freeze([
  "rescoding",
  "seqcoding",
  "likelihood",
  "probability",
  "restore",
  "confidence",
  "pseudo_log_likelihood",
  "llr",
]);
const MODE_ALIASES = Object.freeze({
  pll: "pseudo_log_likelihood",
  cdr_llr: "llr",
});
/** Modes upstream resolves with one padded forward over the whole batch. */
const SINGLE_FORWARD_MODES = Object.freeze(
  new Set(["rescoding", "seqcoding", "likelihood", "probability", "restore", "confidence"]),
);

const now = () => globalThis.performance?.now?.() ?? Date.now();

export function resolveMode(mode) {
  const resolved = MODE_ALIASES[mode] ?? mode;
  if (!TASK_MODES.includes(resolved))
    throw new RangeError(
      `Unknown inference mode: ${mode}. Expected one of ${TASK_MODES.join(", ")}`,
    );
  return resolved;
}

/** `softmax` over the trailing vocab axis, exactly upstream's `logits.softmax(-1)`. */
export function softmaxRows(logits, rows, vocabSize) {
  const out = new Float32Array(rows * vocabSize);
  for (let r = 0; r < rows; r++) {
    const off = r * vocabSize;
    let max = -Infinity;
    for (let j = 0; j < vocabSize; j++) max = Math.max(max, logits[off + j]);
    let sum = 0;
    for (let j = 0; j < vocabSize; j++) sum += Math.exp(logits[off + j] - max);
    for (let j = 0; j < vocabSize; j++)
      out[off + j] = Math.exp(logits[off + j] - max) / sum;
  }
  return out;
}

/**
 * `log_softmax(logits)[token]` with the six special columns forced to `-inf`
 * when `maskSpecial` — upstream's `confidence` / `pseudo_log_likelihood` do this
 * *after* the forward pass and before `cross_entropy` (ARCHITECTURE §2.1.10).
 */
function logProbAt(logits, offset, vocabSize, token, maskSpecial) {
  let max = -Infinity;
  for (let j = 0; j < vocabSize; j++)
    if (!(maskSpecial && SPECIAL_TOKEN_SET.has(j)))
      max = Math.max(max, logits[offset + j]);
  let sum = 0;
  for (let j = 0; j < vocabSize; j++)
    if (!(maskSpecial && SPECIAL_TOKEN_SET.has(j)))
      sum += Math.exp(logits[offset + j] - max);
  return logits[offset + token] - max - Math.log(sum);
}

/** Upstream `restore`: `argmax(logits[:, :, 1:21]) + 1`, never a special token. */
function restorePrediction(logits, offset) {
  let best = 0,
    bestValue = -Infinity;
  for (let j = 0; j < CANONICAL_AA_IDS.length; j++) {
    const value = logits[offset + CANONICAL_AA_IDS[j]];
    if (value > bestValue) {
      bestValue = value;
      best = j;
    }
  }
  return CANONICAL_AA_IDS[best];
}

function resolvePositions(positionOption, prepared, extra = {}) {
  const locator =
    positionOption && !Array.isArray(positionOption) && !ArrayBuffer.isView(positionOption)
      ? positionOption
      : extra.heavyCdr !== undefined || extra.lightCdr !== undefined
        ? extra
        : null;
  if (locator)
    return validatePositions(
      locateCdrPositions(prepared.formatted, locator),
      prepared.length,
    );
  if (positionOption)
    return validatePositions(positionOption, prepared.length);
  return prepared.nonSpecialIndices;
}

/** Shared reduction for the one-forward modes, reused by `runTask` and `runBatch`. */
function reduceSingleForward(mode, logits, hidden, prepared, config, options = {}) {
  const { vocab_size: V, d_model: D } = config,
    { tokens, formatted, unpaddedLength: U } = prepared;
  if (mode === "rescoding")
    return { hiddenStates: hidden.slice(0, U * D), shape: [U, D] };
  if (mode === "seqcoding") {
    // `embedding` is upstream `res_to_seq(..., 'mean')`: the mean over
    // `0..len(seq)-1` with special tokens included and `-` padding excluded.
    // `residueMean` is the same pool restricted to actual residues, which
    // upstream does not expose but downstream consumers usually want.
    const embedding = new Float32Array(D),
      residueMean = new Float32Array(D),
      residues = Array.from(prepared.nonSpecialIndices).filter((p) => p < U);
    for (let r = 0; r < U; r++)
      for (let d = 0; d < D; d++) embedding[d] += hidden[r * D + d];
    for (let d = 0; d < D; d++) embedding[d] /= U;
    for (const p of residues)
      for (let d = 0; d < D; d++) residueMean[d] += hidden[p * D + d];
    for (let d = 0; d < D; d++) residueMean[d] /= Math.max(1, residues.length);
    return { embedding, residueMean, shape: [D] };
  }
  if (mode === "likelihood")
    return { logits: logits.slice(0, U * V), shape: [U, V] };
  if (mode === "probability")
    return {
      probabilities: softmaxRows(logits.subarray(0, U * V), U, V),
      shape: [U, V],
    };
  if (mode === "restore") {
    const restoredTokens = new Int32Array(U),
      predictedTokens = new Int32Array(U);
    for (let r = 0; r < U; r++) {
      predictedTokens[r] = restorePrediction(logits, r * V);
      // `*` (23) only. `X` (24) is an ordinary unknown residue and survives.
      restoredTokens[r] =
        tokens[r] === MASK_TOKEN_ID ? predictedTokens[r] : tokens[r];
    }
    return {
      restored: decodeTokens(restoredTokens),
      restoredTokens,
      predictedTokens,
      logits: logits.slice(0, U * V),
      shape: [U, V],
    };
  }
  if (mode === "confidence") {
    const positions = options.positions ?? prepared.nonSpecialIndices,
      positionLogProbs = new Float32Array(positions.length);
    let total = 0;
    for (let i = 0; i < positions.length; i++) {
      positionLogProbs[i] = logProbAt(
        logits,
        positions[i] * V,
        V,
        tokens[positions[i]],
        true,
      );
      total += positionLogProbs[i];
    }
    const confidence = total / positions.length;
    return {
      confidence,
      perplexity: Math.exp(-confidence),
      positionLogProbs,
      positions,
    };
  }
  throw new RangeError(`${mode} is not a single-forward mode`);
}

/**
 * Run one Mode Matrix task against any engine.
 *
 * Options: `mode`, `stepwiseMasking`, `masked` (LLR), `positions` (array or
 * `{ heavyCdr, lightCdr }` substring locator), `fragmented`, `maxLength`,
 * `onProgress`, `signal`; anything else is forwarded to `engine.forward`.
 *
 * The LLR result also carries `positionLogits` — the raw `[P, vocabSize]` rows
 * the ratios were taken from, masked or not according to `masked`.
 */
export async function runTask(engine, input, options = {}) {
  const {
    mode: requestedMode = "rescoding",
    stepwiseMasking = false,
    masked = true,
    positions: positionOption,
    heavyCdr,
    lightCdr,
    onProgress,
    signal,
    fragmented = false,
    maxLength,
    ...forwardOptions
  } = options;
  const mode = resolveMode(requestedMode),
    config = engine?.config;
  if (!config) throw new TypeError("Engine is missing its config block");
  const V = config.vocab_size,
    start = now();
  signal?.throwIfAborted();
  const prepared = prepareInput(input, {
      maxLength: maxLength ?? config.max_sequence_length ?? MAX_SEQUENCE_LENGTH,
      fragmented,
    }),
    { tokens, formatted, unpaddedLength: U } = prepared;
  const identity = { tokens, formatted };

  /** One masked forward per position, extracting only the masked row's logits. */
  const sweep = async (positions, phase) => {
    const rows = [];
    for (let i = 0; i < positions.length; i++) {
      signal?.throwIfAborted();
      const p = positions[i],
        row = Int32Array.from(tokens);
      row[p] = MASK_TOKEN_ID;
      const out = await engine.forward(row, {
        signal,
        ...(engine.supportsRowOnly ? { rowOnly: p } : {}),
      });
      rows.push(
        engine.supportsRowOnly
          ? out.logits.subarray(0, V)
          : out.logits.subarray(p * V, (p + 1) * V),
      );
      onProgress?.({
        phase,
        loaded: i + 1,
        total: positions.length,
        position: p,
      });
    }
    return rows;
  };

  const stepwise =
    stepwiseMasking && (mode === "likelihood" || mode === "probability");
  if (SINGLE_FORWARD_MODES.has(mode) && !stepwise) {
    const out = await engine.forward(tokens, { signal, ...forwardOptions });
    signal?.throwIfAborted();
    return {
      mode,
      ...reduceSingleForward(mode, out.logits, out.hiddenStates, prepared, config, {
        positions: positionOption
          ? validatePositions(positionOption, prepared.length)
          : undefined,
      }),
      ...identity,
      ...(out.intermediates ? { intermediates: out.intermediates } : {}),
      ...(out.attentions ? { attentions: out.attentions } : {}),
      timingMs: now() - start,
    };
  }

  if (stepwise) {
    // `_predict_logits_with_step_masking`: mask *every* position, including
    // specials, and keep the diagonal.
    const positions = Int32Array.from({ length: U }, (_, i) => i),
      rows = await sweep(positions, "stepwise-masking"),
      logits = new Float32Array(U * V);
    rows.forEach((row, i) => logits.set(row, i * V));
    return {
      mode,
      stepwiseMasking: true,
      ...(mode === "likelihood"
        ? { logits }
        : { probabilities: softmaxRows(logits, U, V) }),
      shape: [U, V],
      ...identity,
      timingMs: now() - start,
    };
  }

  if (mode === "pseudo_log_likelihood") {
    const positions = validatePositions(
        positionOption ?? prepared.nonSpecialIndices,
        prepared.length,
        { allowSpecial: false, tokens },
      ),
      rows = await sweep(positions, "masked-marginal"),
      positionLogProbs = new Float32Array(positions.length);
    let total = 0;
    for (let i = 0; i < positions.length; i++) {
      positionLogProbs[i] = logProbAt(rows[i], 0, V, tokens[positions[i]], true);
      total += positionLogProbs[i];
    }
    const pll = total / positions.length;
    return {
      mode,
      pseudoLogLikelihood: pll,
      pseudoPerplexity: Math.exp(-pll),
      positionLogProbs,
      positions,
      ...identity,
      timingMs: now() - start,
    };
  }

  // mode === "llr"
  const positions = resolvePositions(positionOption, prepared, { heavyCdr, lightCdr });
  let rows;
  if (masked) rows = await sweep(positions, "masked-llr");
  else {
    const out = await engine.forward(tokens, { signal });
    rows = Array.from(positions, (p) => out.logits.subarray(p * V, (p + 1) * V));
  }
  const width = CANONICAL_AA_IDS.length,
    llr = new Float32Array(positions.length * width),
    wtLogProbs = new Float32Array(positions.length),
    positionLogits = new Float32Array(positions.length * V);
  for (let i = 0; i < positions.length; i++) {
    const wt = tokens[positions[i]],
      reference = rows[i][wt];
    for (let j = 0; j < width; j++)
      llr[i * width + j] = rows[i][CANONICAL_AA_IDS[j]] - reference;
    wtLogProbs[i] = logProbAt(rows[i], 0, V, wt, false);
    positionLogits.set(rows[i].subarray(0, V), i * V);
  }
  return {
    mode,
    masked,
    llr,
    shape: [positions.length, width],
    positions,
    canonicalAas: CANONICAL_AAS,
    wtLogProbs,
    positionLogits,
    ...identity,
    timingMs: now() - start,
  };
}

/**
 * Batch helper. `batched: true` reproduces upstream's `pad_sequence` chunk — one
 * padded forward over every input — for the single-forward modes; the
 * mask-sweep modes (`pseudo_log_likelihood`, stepwise masking, LLR) are looped
 * per sequence because upstream loops over them too.
 */
export async function runBatch(engine, inputs, options = {}) {
  const {
    batched = false,
    mode: requestedMode = "rescoding",
    stepwiseMasking = false,
    positions: positionOption,
    signal,
    fragmented = false,
    maxLength,
    onProgress,
    ...forwardOptions
  } = options;
  if (!Array.isArray(inputs) || !inputs.length)
    throw new RangeError("Expected a non-empty array of inputs");
  const mode = resolveMode(requestedMode),
    config = engine?.config;
  if (!config) throw new TypeError("Engine is missing its config block");
  const padded =
    batched && SINGLE_FORWARD_MODES.has(mode) && !stepwiseMasking;
  if (!padded) {
    const perSequence = { ...options };
    delete perSequence.batched;
    const out = [];
    for (let i = 0; i < inputs.length; i++) {
      out.push(await runTask(engine, inputs[i], perSequence));
      onProgress?.({ phase: "batch", loaded: i + 1, total: inputs.length });
    }
    return out;
  }
  const limit = maxLength ?? config.max_sequence_length ?? MAX_SEQUENCE_LENGTH,
    prepared = inputs.map((input) => prepareInput(input, { maxLength: limit, fragmented })),
    length = Math.max(...prepared.map((p) => p.length)),
    batch = prepared.length,
    tokens = new Int32Array(batch * length).fill(PAD_TOKEN_ID);
  prepared.forEach((p, r) => tokens.set(p.tokens, r * length));
  const start = now();
  signal?.throwIfAborted();
  const out = await engine.forward(tokens, { batch, signal, ...forwardOptions }),
    V = config.vocab_size,
    D = config.d_model,
    timingMs = now() - start;
  return prepared.map((p, r) => ({
    mode,
    ...reduceSingleForward(
      mode,
      out.logits.subarray(r * length * V, (r + 1) * length * V),
      out.hiddenStates.subarray(r * length * D, (r + 1) * length * D),
      p,
      config,
      {
        positions: positionOption
          ? validatePositions(positionOption, p.length)
          : undefined,
      },
    ),
    tokens: p.tokens,
    formatted: p.formatted,
    batchIndex: r,
    batchLength: length,
    timingMs,
  }));
}
