/**
 * The AbLang2 / TCRLang tokenizer, byte-for-byte equivalent to upstream
 * `ablang2/models/ablang2/{vocab,tokenizers}.py`.
 *
 * 26 tokens: `<`=0, the 20 canonical residues `M R H K D E S T N Q C G P A V I
 * F Y W L` = 1..20, `-`=21, `>`=22, `*`=23, `X`=24, `|`=25.
 */
export const ABLANG_VOCAB = Object.freeze(
  Object.assign(Object.create(null), {
    "<": 0,
    M: 1,
    R: 2,
    H: 3,
    K: 4,
    D: 5,
    E: 6,
    S: 7,
    T: 8,
    N: 9,
    Q: 10,
    C: 11,
    G: 12,
    P: 13,
    A: 14,
    V: 15,
    I: 16,
    F: 17,
    Y: 18,
    W: 19,
    L: 20,
    "-": 21,
    ">": 22,
    "*": 23,
    X: 24,
    "|": 25,
  }),
);
/** `token_to_aa`: the inverse table, indexed by token id. */
export const TOKEN_TO_AA = Object.freeze(
  Object.entries(ABLANG_VOCAB).reduce((table, [aa, id]) => {
    table[id] = aa;
    return table;
  }, new Array(26).fill(undefined)),
);
/** Tokens 1..20 — the only columns `restore` and LLR scoring ever emit. */
export const CANONICAL_AAS = Object.freeze([..."MRHKDESTNQCGPAVIFYWL"]);
export const CANONICAL_AA_IDS = Int32Array.from(
  CANONICAL_AAS,
  (aa) => ABLANG_VOCAB[aa],
);
export const BOS_TOKEN_ID = 0;
export const PAD_TOKEN_ID = 21;
export const EOS_TOKEN_ID = 22;
export const MASK_TOKEN_ID = 23;
export const UNK_TOKEN_ID = 24;
export const SEP_TOKEN_ID = 25;
/** `ABtokenizer.all_special_tokens`, in upstream order. */
export const SPECIAL_TOKEN_IDS = Object.freeze([
  PAD_TOKEN_ID,
  BOS_TOKEN_ID,
  EOS_TOKEN_ID,
  SEP_TOKEN_ID,
  MASK_TOKEN_ID,
  UNK_TOKEN_ID,
]);
export const SPECIAL_TOKEN_SET = Object.freeze(new Set(SPECIAL_TOKEN_IDS));
export const MAX_SEQUENCE_LENGTH = 8192;

/**
 * Upstream `add_extra_tokens` / `ABtokenizer.encode(w_extra_tkns=True)`:
 * `` `<${heavy}>|<${light}>`.replace("<>", "") ``, so one empty chain collapses
 * (`[heavy, ""] -> "<heavy>|"`, `["", light] -> "|<light>"`) and the `|` always
 * survives. `fragmented` drops the terminators entirely (`"heavy|light"`).
 *
 * Accepts `[heavy, light]`, `{ heavy, light }` or an already-formatted string.
 */
export function formatSequence(input, { fragmented = false } = {}) {
  if (typeof input === "string") {
    if (!input.length)
      throw new TypeError("Expected a non-empty sequence string");
    if (!/[|<>]/.test(input))
      throw new TypeError(
        'Ambiguous sequence: pass [heavy, light], { heavy, light }, or a formatted "<heavy>|<light>" string',
      );
    return input;
  }
  const pair = Array.isArray(input)
    ? input
    : input && typeof input === "object" && ("heavy" in input || "light" in input)
      ? [input.heavy ?? "", input.light ?? ""]
      : null;
  if (!pair || pair.length !== 2 || pair.some((s) => typeof s !== "string"))
    throw new TypeError(
      "Expected [heavy, light], { heavy, light }, or a formatted sequence string",
    );
  const [heavy, light] = pair;
  if (!heavy.length && !light.length)
    throw new TypeError("Expected at least one non-empty chain");
  // `String.prototype.replace` with a string pattern replaces only the first
  // match; exactly one `<>` can exist here, so this matches Python's `replace`.
  return fragmented
    ? `${heavy}|${light}`
    : `<${heavy}>|<${light}>`.replace("<>", "");
}

/** Tokenize an already-formatted string. One character -> one token, no extras. */
export function tokenize(formatted, maxLength = MAX_SEQUENCE_LENGTH) {
  if (typeof formatted !== "string")
    throw new TypeError("Expected a formatted sequence string");
  if (!Number.isSafeInteger(maxLength) || maxLength < 1)
    throw new RangeError("maxLength must be a positive integer");
  if (!formatted.length)
    throw new RangeError("Expected a non-empty formatted sequence");
  if (formatted.length > maxLength)
    throw new RangeError(
      `Sequence of ${formatted.length} tokens exceeds maxLength ${maxLength}`,
    );
  const tokens = new Int32Array(formatted.length);
  for (let i = 0; i < formatted.length; i++) {
    const id = ABLANG_VOCAB[formatted[i]];
    if (id === undefined)
      throw new TypeError(
        `Unknown character ${JSON.stringify(formatted[i])} at position ${i}`,
      );
    tokens[i] = id;
  }
  return tokens;
}

/** Upstream `ABtokenizer.decode`. */
export function decodeTokens(tokens) {
  let out = "";
  for (const t of tokens) {
    const aa = TOKEN_TO_AA[t];
    if (aa === undefined) throw new RangeError(`Invalid token id ${t}`);
    out += aa;
  }
  return out;
}

/**
 * Format, tokenize and derive the masks every mode needs.
 *
 * `unpaddedLength` strips the trailing `-` run, which is what upstream's
 * `res_to_list` / `res_to_seq` truncate to: writing literal `-` characters and
 * letting `pad_sequence` pad produce the identical token row (ARCHITECTURE §3 #18).
 * `nonSpecialIndices` are the positions `confidence` and
 * `pseudo_log_likelihood` score — every token outside `all_special_tokens`.
 */
export function prepareInput(
  input,
  { maxLength = MAX_SEQUENCE_LENGTH, fragmented = false } = {},
) {
  const formatted = formatSequence(input, { fragmented }),
    tokens = tokenize(formatted, maxLength),
    length = tokens.length,
    paddingMask = new Uint8Array(length);
  let unpaddedLength = length;
  for (let i = 0; i < length; i++)
    paddingMask[i] = tokens[i] === PAD_TOKEN_ID ? 1 : 0;
  while (unpaddedLength > 0 && tokens[unpaddedLength - 1] === PAD_TOKEN_ID)
    unpaddedLength--;
  if (!unpaddedLength)
    throw new RangeError("Sequence contains only padding tokens");
  const nonSpecial = [];
  for (let i = 0; i < length; i++)
    if (!SPECIAL_TOKEN_SET.has(tokens[i])) nonSpecial.push(i);
  return {
    formatted,
    tokens,
    paddingMask,
    nonSpecialIndices: Int32Array.from(nonSpecial),
    length,
    unpaddedLength,
  };
}

/** Per-row trailing-pad-stripped lengths of an already-tokenized `[batch, length]` row block. */
export function unpaddedLengths(tokens, batch, length) {
  const lengths = new Int32Array(batch);
  for (let b = 0; b < batch; b++) {
    let n = length;
    while (n > 0 && tokens[b * length + n - 1] === PAD_TOKEN_ID) n--;
    lengths[b] = n;
  }
  return lengths;
}

/** Validate a user-supplied zero-based token-position subset. */
export function validatePositions(positions, length, { allowSpecial = true, tokens } = {}) {
  const list =
    positions instanceof Int32Array ? Array.from(positions) : positions;
  if (!Array.isArray(list) || !list.length)
    throw new RangeError("positions must be a non-empty array of token indices");
  if (new Set(list).size !== list.length)
    throw new RangeError("positions must be unique");
  for (const p of list) {
    if (!Number.isInteger(p) || p < 0 || p >= length)
      throw new RangeError(
        `position ${p} is outside the 0..${length - 1} token range`,
      );
    if (!allowSpecial && tokens && SPECIAL_TOKEN_SET.has(tokens[p]))
      throw new RangeError(
        `position ${p} holds special token ${tokens[p]} and cannot be scored`,
      );
  }
  return Int32Array.from(list);
}

/**
 * Locate CDR loops by exact substring match inside each chain of a formatted
 * sequence, returning absolute token positions. Chains are split on `|`, so the
 * returned indices already account for `<`, `>` and the separator.
 */
export function locateCdrPositions(formatted, { heavyCdr, lightCdr } = {}) {
  const bar = formatted.indexOf("|");
  if (bar < 0)
    throw new RangeError("Formatted sequence has no '|' chain separator");
  const chains = [
    [0, formatted.slice(0, bar)],
    [bar + 1, formatted.slice(bar + 1)],
  ];
  const out = [];
  for (const [motif, [offset, chain]] of [
    [heavyCdr, chains[0]],
    [lightCdr, chains[1]],
  ]) {
    if (motif === undefined || motif === null) continue;
    if (typeof motif !== "string" || !motif.length)
      throw new TypeError("CDR motifs must be non-empty strings");
    const at = chain.indexOf(motif);
    if (at < 0) throw new RangeError(`CDR motif ${JSON.stringify(motif)} not found`);
    if (chain.indexOf(motif, at + 1) >= 0)
      throw new RangeError(`CDR motif ${JSON.stringify(motif)} is ambiguous`);
    for (let i = 0; i < motif.length; i++) out.push(offset + at + i);
  }
  if (!out.length)
    throw new RangeError("Expected heavyCdr and/or lightCdr motifs");
  return Int32Array.from(out);
}
