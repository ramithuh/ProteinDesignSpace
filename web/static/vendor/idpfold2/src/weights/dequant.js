// Views over shard bytes and dequantization.
//
// INT8 weights are per-row symmetric: W[r, k] = scale[r] * q[r, k]. Rows are stored with a
// stride of `cols_padded` (a multiple of 4, zero padded) so a GPU kernel can read them as
// packed words. The CPU reference multiplies the int8 rows directly and applies the scale
// once per row, so it never materializes a float copy.

import { float16ToFloat32Array, isLittleEndian } from '../util/f32.js';
import { storedElements } from './manifest.js';

/**
 * Typed-array view of one manifest tensor inside its shard. int8 and float32 are zero-copy
 * (offsets are 4-byte aligned); float16 is decoded into a new Float32Array.
 */
export function tensorData(entry, shardBuffer) {
  if (!isLittleEndian()) throw new Error('weight shards are little-endian; big-endian hosts are unsupported');
  const n = storedElements(entry);
  switch (entry.dtype) {
    case 'int8': return new Int8Array(shardBuffer, entry.offset, n);
    case 'float32': return new Float32Array(shardBuffer, entry.offset, n);
    case 'float16': return float16ToFloat32Array(new Uint16Array(shardBuffer, entry.offset, n));
    default: throw new Error(`${entry.name}: unknown dtype '${entry.dtype}'`);
  }
}

/** Expands an int8 per-row-symmetric matrix to a dense Float32Array [rows, cols]. */
export function dequantizeRows(q, scale, rows, cols, colsPadded = cols) {
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const s = scale[r];
    const qo = r * colsPadded;
    const oo = r * cols;
    for (let k = 0; k < cols; k++) out[oo + k] = s * q[qo + k];
  }
  return out;
}

/** Dense float32 copy of a bound tensor (see WeightStore.get), whatever its storage. */
export function toFloat32(tensor) {
  if (tensor.dtype === 'int8') {
    return dequantizeRows(tensor.data, tensor.scale, tensor.rows, tensor.cols, tensor.colsPadded);
  }
  if (tensor.colsPadded === tensor.cols) return new Float32Array(tensor.data);
  const out = new Float32Array(tensor.rows * tensor.cols);
  for (let r = 0; r < tensor.rows; r++) {
    out.set(tensor.data.subarray(r * tensor.colsPadded, r * tensor.colsPadded + tensor.cols), r * tensor.cols);
  }
  return out;
}
