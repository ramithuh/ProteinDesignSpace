/**
 * Pure-JS ESM-2 tokenizer, OneHot featurizer and input parsers.
 *
 * Matches HuggingFace `EsmTokenizer` over the spaced sequence that PALM feeds it
 * (`embedders.py:114-158`) and upstream `OneHot.aa_feature_mapping`
 * (`embedders.py:246-264`) bit-for-bit, including the `[:L]` slice the embedder
 * applies afterwards and the `#` mask placeholder substitution.
 */
/** `vocab.txt` order of every ESM-2 UR50D checkpoint. */
export const ESM2_VOCAB = [
  "<cls>",
  "<pad>",
  "<eos>",
  "<unk>",
  ..."LAGVSERTIDPKQNFYMHWC",
  ..."XBUZO",
  ".",
  "-",
  "<null_1>",
  "<mask>",
];
export const ESM2_TOKEN_IDS = Object.freeze(
  Object.fromEntries(ESM2_VOCAB.map((t, i) => [t, i])),
);
export const SPECIAL_TOKENS = Object.freeze({
  cls: 0,
  pad: 1,
  eos: 2,
  unk: 3,
  mask: 32,
});
/** The 20 canonical amino acids, in upstream `OneHot.aa_list` order. */
export const AA20 = "ACDEFGHIKLMNPQRSTVWY";
export const DEFAULT_MASK_PLACEHOLDER = "#";

function tokenId(piece) {
  const id = ESM2_TOKEN_IDS[piece];
  return id === undefined ? SPECIAL_TOKENS.unk : id;
}

/**
 * Validate a mask placeholder exactly as `ESM._validate_mask_placeholder` does:
 * a single non-amino-acid character, or `null` to disable substitution.
 */
export function validateMaskPlaceholder(placeholder) {
  if (placeholder === null || placeholder === undefined) return null;
  if (typeof placeholder !== "string" || [...placeholder].length !== 1)
    throw new TypeError("Mask placeholder must be a single character or null");
  if (AA20.includes(placeholder))
    throw new RangeError(
      `Mask placeholder '${placeholder}' cannot be a valid amino acid. ` +
        "Use a character like '#' or '*' instead.",
    );
  return placeholder;
}

export function validateSequence(sequence, index = 0) {
  if (typeof sequence !== "string")
    throw new TypeError(`Sequence ${index} must be a string`);
  if (!sequence.length)
    throw new RangeError(`Sequence ${index} is empty`);
  if (/\s/.test(sequence))
    throw new RangeError(`Sequence ${index} contains whitespace`);
  return sequence;
}

/**
 * Tokenize one sequence to `[<cls>, r_1 … r_L, <eos>]`.
 *
 * Upstream joins the residues with spaces before tokenizing, so each character is
 * looked up on its own and anything outside the 33-token vocabulary becomes `<unk>`.
 */
export function tokenizeSequence(
  sequence,
  { maskPlaceholder = DEFAULT_MASK_PLACEHOLDER, index = 0 } = {},
) {
  validateSequence(sequence, index);
  const placeholder = validateMaskPlaceholder(maskPlaceholder),
    residues = [...sequence],
    ids = new Int32Array(residues.length + 2);
  ids[0] = SPECIAL_TOKENS.cls;
  for (let i = 0; i < residues.length; i++)
    ids[i + 1] =
      placeholder !== null && residues[i] === placeholder
        ? SPECIAL_TOKENS.mask
        : tokenId(residues[i]);
  ids[residues.length + 1] = SPECIAL_TOKENS.eos;
  return ids;
}

/**
 * Tokenize a batch with `padding='longest'`, returning the flat `[B, T]` token and
 * attention-mask grids plus the RAW sequence lengths PALM slices with.
 */
export function tokenizeSequences(sequences, options = {}) {
  const list = Array.isArray(sequences) ? sequences : [sequences];
  if (!list.length) throw new RangeError("Expected at least one sequence");
  const perSequence = list.map((s, index) =>
      tokenizeSequence(s, { ...options, index }),
    ),
    width = Math.max(...perSequence.map((t) => t.length)),
    batch = perSequence.length,
    tokens = new Int32Array(batch * width).fill(SPECIAL_TOKENS.pad),
    attentionMask = new Int32Array(batch * width);
  for (let b = 0; b < batch; b++) {
    tokens.set(perSequence[b], b * width);
    attentionMask.fill(1, b * width, b * width + perSequence[b].length);
  }
  return {
    tokens,
    attentionMask,
    batch,
    width,
    // `seq_lens` is len() of the raw string (embedders.py:146), which is what the
    // `[:s_len]` slice is indexed with — not the token count.
    seqLens: list.map((s) => [...s].length),
  };
}

/**
 * Strict OneHot 20-AA encoding. Rejects anything outside `ACDEFGHIKLMNPQRSTVWY`
 * with upstream's message, so `#` raises here instead of becoming `<mask>`.
 */
export function oneHotEncode(sequence, index = 0) {
  validateSequence(sequence, index);
  const residues = [...sequence],
    out = new Float32Array(residues.length * AA20.length);
  for (let i = 0; i < residues.length; i++) {
    const j = AA20.indexOf(residues[i]);
    if (j < 0)
      throw new RangeError(
        `Sequence ${index} contains a character ${residues[i]} that is not in the alphabet: ` +
          `{${AA20.split("").join(", ")}}`,
      );
    out[i * AA20.length + j] = 1;
  }
  return out;
}

export function oneHotEncodeAll(sequences) {
  const list = Array.isArray(sequences) ? sequences : [sequences];
  if (!list.length) throw new RangeError("Expected at least one sequence");
  return list.map((s, i) => oneHotEncode(s, i));
}

/** Minimal FASTA parser: `>name description` headers, sequence lines concatenated. */
export function parseFasta(text) {
  if (typeof text !== "string") throw new TypeError("Expected FASTA text");
  const records = [];
  let current = null;
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    if (line.startsWith(">")) {
      current = { name: line.slice(1).trim().split(/\s+/)[0] || `seq_${records.length}`, sequence: "" };
      records.push(current);
    } else if (line.startsWith(";")) {
      continue;
    } else {
      if (!current) throw new SyntaxError("FASTA text does not start with a '>' header");
      current.sequence += line.replace(/\s+/g, "").toUpperCase();
    }
  }
  if (!records.length) throw new SyntaxError("FASTA text contains no records");
  records.forEach((r, i) => validateSequence(r.sequence, i));
  return records;
}

function splitCsvLine(line) {
  const cells = [];
  let cell = "",
    quoted = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (quoted) {
      if (c === '"') {
        if (line[i + 1] === '"') {
          cell += '"';
          i++;
        } else quoted = false;
      } else cell += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") {
      cells.push(cell);
      cell = "";
    } else cell += c;
  }
  cells.push(cell);
  return cells.map((v) => v.trim());
}

/**
 * CSV sequence-column parser mirroring `inference.py:prepare_input_data`:
 * a `sequence` column is required, `name` defaults to `seq_<i>`.
 */
export function parseCsvSequences(
  text,
  { sequenceColumn = "sequence", nameColumn = "name" } = {},
) {
  if (typeof text !== "string") throw new TypeError("Expected CSV text");
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length);
  if (!lines.length) throw new SyntaxError("CSV text is empty");
  const header = splitCsvLine(lines[0]),
    seqIndex = header.indexOf(sequenceColumn),
    nameIndex = header.indexOf(nameColumn);
  if (seqIndex < 0)
    throw new SyntaxError(`CSV must contain '${sequenceColumn}' column`);
  const records = lines.slice(1).map((line, i) => {
    const cells = splitCsvLine(line);
    return {
      name: nameIndex >= 0 && cells[nameIndex] ? cells[nameIndex] : `seq_${i}`,
      sequence: (cells[seqIndex] ?? "").toUpperCase(),
    };
  });
  if (!records.length) throw new SyntaxError("CSV text contains no rows");
  records.forEach((r, i) => validateSequence(r.sequence, i));
  return records;
}

export const INPUT_TYPES = ["sequences", "fasta", "csv"];

/**
 * Normalise any accepted input to `[{name, sequence}]`.
 *
 * `inputType` defaults to `sequences` for a string / array of strings, matching
 * `inference.py`'s `'sequences'` branch (names become `seq_0 … seq_n`).
 */
export function normalizeSequenceInput(input, { inputType, ...options } = {}) {
  if (inputType !== undefined && !INPUT_TYPES.includes(inputType))
    throw new RangeError(`Unknown input type: ${inputType}`);
  if (inputType === "fasta") return parseFasta(input);
  if (inputType === "csv") return parseCsvSequences(input, options);
  const list = typeof input === "string" ? [input] : input;
  if (!Array.isArray(list))
    throw new TypeError(
      "Expected a sequence string, an array of sequences, or {name, sequence} records",
    );
  if (!list.length) throw new RangeError("Expected at least one sequence");
  return list.map((entry, i) => {
    if (typeof entry === "string")
      return { name: `seq_${i}`, sequence: validateSequence(entry, i) };
    if (entry && typeof entry === "object" && typeof entry.sequence === "string")
      return {
        name: typeof entry.name === "string" && entry.name ? entry.name : `seq_${i}`,
        sequence: validateSequence(entry.sequence, i),
      };
    throw new TypeError(`Sequence ${i} must be a string or {name, sequence}`);
  });
}
