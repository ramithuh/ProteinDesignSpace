// Sequence parsing: one chain, or several joined with ':'.

export const RESTYPES = 'ARNDCQEGHILKMFPSTWYV';

const AA_INDEX = new Map([...RESTYPES].map((c, i) => [c, i]));

/**
 * Parses 'SEQ' or 'SEQA:SEQB:...' into the per-residue model inputs.
 *
 * Whitespace is ignored and lower case is accepted. Anything outside the 20 canonical amino
 * acids (X, B, Z, U, O, gaps, ...) is rejected: the model has no embedding for it.
 *
 * Returns { chains, multimer, length, chainLengths, aa, chain, ridx, brk } with
 *   aa     Int32Array    index into RESTYPES
 *   chain  Int32Array    1-based chain number
 *   ridx   Int32Array    0-based position within its own chain
 *   brk    Float32Array  1 where the next residue belongs to another chain, else 0
 */
export function parseSequence(input) {
  if (typeof input !== 'string') throw new TypeError('sequence must be a string');
  const chains = input.replace(/\s+/g, '').toUpperCase().split(':');
  if (chains.some((c) => c.length === 0)) {
    throw new Error(chains.length === 1 ? 'sequence is empty' : 'sequence has an empty chain');
  }
  const length = chains.reduce((n, c) => n + c.length, 0);
  const aa = new Int32Array(length);
  const chain = new Int32Array(length);
  const ridx = new Int32Array(length);
  const brk = new Float32Array(length);
  let i = 0;
  chains.forEach((seq, c) => {
    for (let k = 0; k < seq.length; k++, i++) {
      const index = AA_INDEX.get(seq[k]);
      if (index === undefined) {
        throw new Error(`unsupported residue '${seq[k]}' at chain ${c + 1}, position ${k + 1}; ` +
          `only the 20 canonical amino acids (${RESTYPES}) are accepted`);
      }
      aa[i] = index;
      chain[i] = c + 1;
      ridx[i] = k;
    }
  });
  for (let k = 0; k + 1 < length; k++) brk[k] = chain[k + 1] !== chain[k] ? 1 : 0;
  return {
    chains,
    multimer: chains.length > 1,
    length,
    chainLengths: chains.map((c) => c.length),
    aa,
    chain,
    ridx,
    brk,
  };
}
