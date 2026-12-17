// Weight manifest parsing and validation. Nothing here touches tensor bytes.

export const MANIFEST_FORMAT = 'idpfold2-webgpu/weights/1';
export const ITEM_BYTES = { int8: 1, float16: 2, float32: 4 };

/** Tensor sources that a model must bind. Quantization scales travel with their weight. */
export const BINDABLE_SOURCES = new Set(['checkpoint', 'derived']);

const fail = (message) => {
  throw new Error(`weights manifest: ${message}`);
};

const isCount = (n) => Number.isInteger(n) && n >= 0;

/** Stored element count: the last axis is padded to `cols_padded` when that is present. */
export function storedElements(tensor) {
  const shape = [...tensor.shape];
  if (tensor.cols_padded) shape[shape.length - 1] = tensor.cols_padded;
  return shape.reduce((a, b) => a * b, 1);
}

/**
 * Validates a parsed manifest.json and returns it with a name index.
 *
 * Checks the format tag, shard sizes against the shard limit, every tensor's byte length,
 * 4-byte alignment, that tensor ranges stay in bounds and never overlap, that each quantized
 * weight has its scale vector, and that the accounting block agrees with the tensor list and
 * leaves nothing unaccounted.
 */
export function parseManifest(manifest) {
  if (manifest === null || typeof manifest !== 'object') fail('not an object');
  if (manifest.format !== MANIFEST_FORMAT) {
    fail(`format '${manifest.format}' is not '${MANIFEST_FORMAT}'`);
  }
  const { shards, tensors, accounting } = manifest;
  if (!Array.isArray(shards) || shards.length === 0) fail('no shards');
  if (!Array.isArray(tensors) || tensors.length === 0) fail('no tensors');
  if (accounting === null || typeof accounting !== 'object') fail('no accounting block');

  const limit = manifest.shard_limit_bytes;
  let total = 0;
  const files = new Set();
  shards.forEach((shard, i) => {
    if (typeof shard.file !== 'string' || !shard.file || /[\\/]|^\.\.?$/.test(shard.file)) {
      fail(`shard ${i}: bad file name`);
    }
    if (files.has(shard.file)) fail(`shard ${i}: duplicate file '${shard.file}'`);
    files.add(shard.file);
    if (!isCount(shard.bytes) || shard.bytes === 0) fail(`${shard.file}: bad byte length`);
    if (limit !== undefined && shard.bytes > limit) fail(`${shard.file}: larger than the shard limit`);
    if (!/^[0-9a-f]{64}$/.test(shard.sha256)) fail(`${shard.file}: bad sha256`);
    total += shard.bytes;
  });
  if (manifest.total_bytes !== undefined && manifest.total_bytes !== total) {
    fail(`total_bytes ${manifest.total_bytes} != sum of shards ${total}`);
  }

  const byName = new Map();
  for (const t of tensors) {
    if (typeof t.name !== 'string' || !t.name) fail('tensor without a name');
    if (byName.has(t.name)) fail(`${t.name}: duplicate tensor name`);
    byName.set(t.name, t);
    if (!(t.dtype in ITEM_BYTES)) fail(`${t.name}: unknown dtype '${t.dtype}'`);
    if (!Array.isArray(t.shape) || !t.shape.every(isCount)) fail(`${t.name}: bad shape`);
    if (!Number.isInteger(t.shard) || t.shard < 0 || t.shard >= shards.length) fail(`${t.name}: bad shard index`);
    if (!isCount(t.offset) || !isCount(t.bytes)) fail(`${t.name}: bad byte range`);
    if (t.cols_padded !== undefined) {
      if (!isCount(t.cols_padded) || t.cols_padded < t.shape[t.shape.length - 1]) fail(`${t.name}: bad cols_padded`);
    }
    if (t.bytes !== storedElements(t) * ITEM_BYTES[t.dtype]) fail(`${t.name}: byte length does not match shape`);
    if (t.offset % 4 !== 0) fail(`${t.name}: offset is not 4-byte aligned`);
    if (t.offset + t.bytes > shards[t.shard].bytes) fail(`${t.name}: range runs past the end of its shard`);
  }

  const ends = shards.map(() => 0);
  const ordered = [...tensors].sort((a, b) => a.shard - b.shard || a.offset - b.offset);
  for (const t of ordered) {
    if (t.offset < ends[t.shard]) fail(`${t.name}: range overlaps the previous tensor`);
    ends[t.shard] = t.offset + t.bytes;
  }

  const usedScales = new Set();
  for (const t of tensors) {
    if (t.dtype === 'int8') {
      if (t.quant?.scheme !== 'per_row_symmetric') fail(`${t.name}: int8 without per_row_symmetric quant`);
      if (t.shape.length !== 2) fail(`${t.name}: quantized tensor is not a matrix`);
      const scale = byName.get(t.quant.scale);
      if (!scale || scale.source !== 'quant_scale' || scale.dtype !== 'float32') fail(`${t.name}: missing scale tensor`);
      if (scale.shape.length !== 1 || scale.shape[0] !== t.shape[0]) fail(`${t.name}: scale shape mismatch`);
      if (usedScales.has(scale.name)) fail(`${scale.name}: scale used by two tensors`);
      usedScales.add(scale.name);
    } else if (t.quant) {
      fail(`${t.name}: quant block on a ${t.dtype} tensor`);
    }
  }

  const count = (source) => tensors.filter((t) => t.source === source).length;
  const counts = {
    checkpoint: count('checkpoint'),
    derived: count('derived'),
    quant_scale: count('quant_scale'),
  };
  if (counts.checkpoint + counts.derived + counts.quant_scale !== tensors.length) fail('tensor with an unknown source');
  if (usedScales.size !== counts.quant_scale) fail('scale tensor that no weight refers to');

  const sourceDerived = accounting.source_derived ?? [];
  const excluded = accounting.excluded ?? [];
  if (accounting.exported !== counts.checkpoint) fail(`accounting.exported ${accounting.exported} != ${counts.checkpoint} checkpoint tensors`);
  if (accounting.derived_tensors !== undefined && accounting.derived_tensors !== counts.derived) fail('accounting.derived_tensors mismatch');
  if (accounting.scale_tensors !== undefined && accounting.scale_tensors !== counts.quant_scale) fail('accounting.scale_tensors mismatch');
  const unaccounted = accounting.source_tensors - counts.checkpoint - sourceDerived.length - excluded.length;
  if (unaccounted !== 0 || accounting.unaccounted !== 0) {
    fail(`${unaccounted} source tensors unaccounted (manifest says ${accounting.unaccounted})`);
  }
  for (const d of sourceDerived) {
    if (!byName.has(d.as)) fail(`source tensor ${d.name} is said to be derived as missing '${d.as}'`);
  }

  return { manifest, byName, counts };
}
