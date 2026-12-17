// fair-esm ESM-2 alphabet ("ESM-1b" layout): 4 specials, 25 residue symbols, '.', '-',
// then <null_1> and <mask>.

export const ESM2_ALPHABET = Object.freeze([
  '<cls>', '<pad>', '<eos>', '<unk>',
  'L', 'A', 'G', 'V', 'S', 'E', 'R', 'T', 'I', 'D', 'P', 'K', 'Q', 'N', 'F', 'Y', 'M', 'H', 'W', 'C',
  'X', 'B', 'U', 'Z', 'O', '.', '-',
  '<null_1>', '<mask>',
]);

export const CLS_IDX = 0;
export const PAD_IDX = 1;
export const EOS_IDX = 2;
export const UNK_IDX = 3;
export const MASK_IDX = 32;

const CANONICAL = 'ARNDCQEGHILKMFPSTWYV';
const TOKEN_OF = new Map([...CANONICAL].map((c) => [c, ESM2_ALPHABET.indexOf(c)]));

/**
 * Encodes one chain as [<cls>, ...residues, <eos>] (Int32Array, length L + 2). Only the 20
 * canonical amino acids are accepted, so <unk>, <mask> and <pad> are never produced.
 */
export function encode(sequence) {
  const tokens = new Int32Array(sequence.length + 2);
  tokens[0] = CLS_IDX;
  for (let i = 0; i < sequence.length; i++) {
    const token = TOKEN_OF.get(sequence[i]);
    if (token === undefined) throw new Error(`ESM-2 tokenizer: unsupported residue '${sequence[i]}' at position ${i + 1}`);
    tokens[i + 1] = token;
  }
  tokens[sequence.length + 1] = EOS_IDX;
  return tokens;
}

/** Throws unless a weight manifest's ESM-2 config describes this exact alphabet. */
export function assertAlphabet(config) {
  const a = config?.alphabet;
  if (!Array.isArray(a) || a.length !== ESM2_ALPHABET.length || a.some((tok, i) => tok !== ESM2_ALPHABET[i])) {
    throw new Error('ESM-2 weights were exported with a different alphabet');
  }
  if (config.cls_idx !== CLS_IDX || config.padding_idx !== PAD_IDX || config.eos_idx !== EOS_IDX || config.mask_idx !== MASK_IDX) {
    throw new Error('ESM-2 weights were exported with different special-token indices');
  }
}
