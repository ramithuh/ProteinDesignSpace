// WGSL compute kernels for the ArtiosBackbone diffusion module.
//
// Every generator returns { key, code, bindings, fields }:
//   key      - pipeline cache key (one pipeline per specialisation)
//   code     - WGSL source
//   bindings - ordered [{ name, type }] for an explicit bind group layout;
//              type is 'uniform' | 'read-only-storage' | 'storage'
//   fields   - ordered [[name, 'u32' | 'f32']] of the uniform Params struct
//
// Shapes that size register / workgroup arrays (attention head dim, tile
// sizes) are baked into the source; everything else is a uniform so a single
// pipeline serves every layer of the same kind.

export const ELEMWISE_WG = 256;
export const LN_WG = 128;
// Matmul output tile of one workgroup: rows x columns.
export const MATMUL_TILE_M = 64;
export const MATMUL_TILE_N = 64;

function paramsStruct(fields) {
  return `struct Params {\n${fields.map(([n, t]) => `  ${n}: ${t},`).join('\n')}\n}`;
}

function bindingDecls(bindings, types) {
  return bindings
    .map(({ name, type }, i) => {
      if (type === 'uniform') return `@group(0) @binding(${i}) var<uniform> ${name}: Params;`;
      const access = type === 'storage' ? 'read_write' : 'read';
      return `@group(0) @binding(${i}) var<storage, ${access}> ${name}: array<${types[name] ?? 'f32'}>;`;
    })
    .join('\n');
}

function kernel(key, fields, bindings, types, body, f16 = false) {
  const code = `${f16 ? 'enable f16;\n' : ''}${paramsStruct(fields)}\n${bindingDecls(bindings, types)}\n${body}`;
  return { key, code, bindings, fields };
}

const u32Fields = (names) => names.map((n) => [n, 'u32']);

// ---------------------------------------------------------------------------
// Matmul: Y[M, N] = X[M, K] . W[N, K]^T with FP32 accumulation.
//
// 64x64 output tile per workgroup, 256 threads, 4x4 register tile each
// (rows 4 ty .. + 3, columns 4 tx .. + 3), K staged through workgroup memory
// 16 at a time and consumed by an unrolled vec4 fma chain. Staging is
// [k][quad] of vec4s with an odd stride (17) so the 16 threads that read one
// k never land a power of two apart. Every thread stores whole vec4s at
// indices no other thread writes; single components of a shared vector are
// never written (Metal miscompiles that).
// Weights may be FP32, packed FP16 or packed INT8 with a per-row scale.
// f16 (opt-in, needs shader-f16): packed weights are staged as f16 (exact
// for both packed formats) and FP16 words are read as vec2<f16>. X and the
// accumulators stay f32 either way, so results are bit-identical.
//
// Fused epilogue, in order:
//   * int8 row scale, + bias
//   * act 'sigmoid' on columns [sigFrom, sigTo), or 'swiglu': weight rows are
//     interleaved (a0, b0, a1, b1, ...) so output col p = silu(y[2p]) * y[2p+1]
//   * * gate[r, goff + c]                   (AdaLN-Zero gated residual)
//     gate 'mod' reads gate[r % gMod, ...]: one gate row set shared by samples
//   * + out[r, c] ('inplace') or + res[(r % resMod), roff + c] ('buffer')
//   * * rowScale[r]                         (token mask)
//   * store row-major, or transposed out[c * ldo + ooff + r]
//     outF16: OUT is array<f16> (needs shader-f16), values saturate at f16 max
// xMod reads input row (r % xMod), broadcasting an [xMod, K] input over the
// M output rows (conditioning shared by every sample of a batch).
// ---------------------------------------------------------------------------
export function matmulKernel({
  wfmt = 'f32',
  bias = false,
  act = 'none',
  gate = false,
  residual = 'none',
  rowScale = false,
  transposeOut = false,
  xMod = false,
  f16 = false,
  outF16 = false,
} = {}) {
  if (!['f32', 'f16', 'i8'].includes(wfmt)) throw new Error(`matmul: bad wfmt ${wfmt}`);
  if (!['none', 'sigmoid', 'swiglu'].includes(act)) throw new Error(`matmul: bad act ${act}`);
  if (!['none', 'inplace', 'buffer'].includes(residual)) throw new Error(`matmul: bad residual ${residual}`);
  if (transposeOut && residual === 'inplace') throw new Error('matmul: transposed in-place residual unsupported');
  if (outF16 && residual === 'inplace') throw new Error('matmul: f16 in-place residual unsupported');
  const gateMod = gate === 'mod';
  const stage16 = f16 && wfmt !== 'f32';
  const key = `matmul:${wfmt}:${bias ? 'b' : ''}:${act}:${gate ? (gateMod ? 'gm' : 'g') : ''}:${residual}:${rowScale ? 'rs' : ''}:${transposeOut ? 't' : ''}${xMod ? ':xm' : ''}${stage16 ? ':s16' : ''}${outF16 ? ':o16' : ''}`;
  const fields = u32Fields([
    'M', 'N', 'K', 'ldx', 'xoff', 'ldw', 'wrow', 'ldo', 'ooff',
    'ldg', 'goff', 'ldr', 'roff', 'resMod', 'sigFrom', 'sigTo', 'scaleOff', 'biasOff', 'xMod', 'gMod',
  ]);
  const useAux = bias || wfmt === 'i8';
  const bindings = [
    { name: 'P', type: 'uniform' },
    { name: 'X', type: 'read-only-storage' },
    { name: 'W', type: 'read-only-storage' },
    ...(useAux ? [{ name: 'AUX', type: 'read-only-storage' }] : []),
    { name: 'OUT', type: 'storage' },
    ...(gate ? [{ name: 'G', type: 'read-only-storage' }] : []),
    ...(residual === 'buffer' ? [{ name: 'RES', type: 'read-only-storage' }] : []),
    ...(rowScale ? [{ name: 'RS', type: 'read-only-storage' }] : []),
  ];
  const EB = stage16 ? 'f16' : 'f32';
  const types = {
    W: wfmt === 'f32' ? 'f32' : wfmt === 'f16' && stage16 ? 'vec2<f16>' : 'u32',
    OUT: outF16 ? 'f16' : 'f32',
  };

  // Four weight rows (one column quad) of the same k / word, zero past N.
  const loadRows = (dst) => `
        if (bFull) {
          ${dst} = vec4(W[o], W[o + P.ldw], W[o + 2u * P.ldw], W[o + 3u * P.ldw]);
        } else {
          if (bn < P.N) { ${dst}.x = W[o]; }
          if (bn + 1u < P.N) { ${dst}.y = W[o + P.ldw]; }
          if (bn + 2u < P.N) { ${dst}.z = W[o + 2u * P.ldw]; }
        }`;
  let stageSetup;
  let stageB;
  if (wfmt === 'f32') {
    // One (k, column quad) slot per thread: W column k0 + tx of rows bn .. bn + 3.
    stageSetup = `
  let bn = bn0 + ty * 4u;
  let bFull = bn + 3u < P.N;
  let bw = (P.wrow + bn) * P.ldw + tx;`;
    stageB = `
    {
      var bv = vec4<f32>(0.0);
      if (k0 + tx < P.K) {
        let o = bw + k0;${loadRows('bv')}
      }
      Bs[tx * 17u + ty] = bv;
    }`;
  } else if (wfmt === 'f16') {
    // One word (k pair) of four rows -> two slots, on half of the threads.
    const word = stage16 ? 'vec2<f16>' : 'u32';
    const half = (c) => (stage16
      ? `vec4<f16>(w0.${c}, w1.${c}, w2.${c}, w3.${c})`
      : `vec4<f32>(h0.${c}, h1.${c}, h2.${c}, h3.${c})`);
    stageSetup = `
  let bk = (li & 7u) * 2u;
  let bq = li >> 3u;
  let bn = bn0 + bq * 4u;
  let bFull = bn + 3u < P.N;
  let bw = (P.wrow + bn) * P.ldw + (bk >> 1u);`;
    stageB = `
    if (li < 128u) {
      var w0 = ${word}();
      var w1 = ${word}();
      var w2 = ${word}();
      var w3 = ${word}();
      if (k0 + bk < P.K) {
        let o = bw + (k0 >> 1u);
        if (bFull) {
          w0 = W[o];
          w1 = W[o + P.ldw];
          w2 = W[o + 2u * P.ldw];
          w3 = W[o + 3u * P.ldw];
        } else {
          if (bn < P.N) { w0 = W[o]; }
          if (bn + 1u < P.N) { w1 = W[o + P.ldw]; }
          if (bn + 2u < P.N) { w2 = W[o + 2u * P.ldw]; }
        }
      }
      ${stage16 ? '' : `let h0 = unpack2x16float(w0);
      let h1 = unpack2x16float(w1);
      let h2 = unpack2x16float(w2);
      let h3 = unpack2x16float(w3);`}
      Bs[bk * 17u + bq] = ${half('x')};
      Bs[(bk + 1u) * 17u + bq] = ${half('y')};
    }`;
  } else {
    // One word (k quad) of four rows -> four slots, on a quarter of the threads.
    stageSetup = `
  let bk = (li & 3u) * 4u;
  let bq = (li >> 2u) & 15u;
  let bn = bn0 + bq * 4u;
  let bFull = bn + 3u < P.N;
  let bw = (P.wrow + bn) * P.ldw + (bk >> 2u);`;
    stageB = `
    if (li < 64u) {
      var w = vec4<u32>(0u);
      if (k0 + bk < P.K) {
        let o = bw + (k0 >> 2u);${loadRows('w')}
      }
      let q = vec4<i32>(w);
      let c = bk * 17u + bq;
      Bs[c] = vec4<${EB}>(extractBits(q, 0u, 8u));
      Bs[c + 17u] = vec4<${EB}>(extractBits(q, 8u, 8u));
      Bs[c + 34u] = vec4<${EB}>(extractBits(q, 16u, 8u));
      Bs[c + 51u] = vec4<${EB}>(extractBits(q, 24u, 8u));
    }`;
  }

  const pre = [];
  if (wfmt === 'i8') pre.push('v = v * AUX[P.scaleOff + P.wrow + n];');
  if (bias) pre.push('v = v + AUX[P.biasOff + P.wrow + n];');
  if (act === 'sigmoid') pre.push('if (n >= P.sigFrom && n < P.sigTo) { v = 1.0 / (1.0 + exp(-v)); }');

  const post = [];
  if (gate) post.push(`v = v * G[${gateMod ? '(r % P.gMod)' : 'r'} * P.ldg + P.goff + c];`);
  if (residual === 'inplace') post.push('v = v + OUT[r * P.ldo + P.ooff + c];');
  if (residual === 'buffer') post.push('v = v + RES[(r % P.resMod) * P.ldr + P.roff + c];');
  if (rowScale) post.push('v = v * RS[r];');
  const outIdx = transposeOut ? 'c * P.ldo + P.ooff + r' : 'r * P.ldo + P.ooff + c';

  const epilogue =
    act === 'swiglu'
      ? `
  for (var jp = 0u; jp < 2u; jp++) {
    let n = n0 + 2u * jp;
    if (n >= P.N) { continue; }
    let a = epiPre(acc[2u * jp], n);
    let b = epiPre(acc[2u * jp + 1u], n + 1u);
    epiStore(r, n >> 1u, a / (1.0 + exp(-a)) * b);
  }`
      : `
  for (var j = 0u; j < 4u; j++) {
    let n = n0 + j;
    if (n >= P.N) { continue; }
    epiStore(r, n, epiPre(acc[j], n));
  }`;

  const xRow = (i) => (xMod ? `(ar + ${i}u) % P.xMod` : `ar + ${i}u`);
  const rows = [0, 1, 2, 3];

  const body = `
const BM = ${MATMUL_TILE_M}u;
const BN = ${MATMUL_TILE_N}u;
const BK = 16u;
var<workgroup> As: array<vec4<f32>, ${16 * 17}>;
var<workgroup> Bs: array<vec4<${EB}>, ${16 * 17}>;

fn epiPre(acc: f32, n: u32) -> f32 {
  var v = acc;
  ${pre.join('\n  ')}
  return v;
}

fn epiStore(r: u32, c: u32, val: f32) {
  var v = val;
  ${post.join('\n  ')}
  OUT[${outIdx}] = ${outF16 ? 'f16(clamp(v, -65504.0, 65504.0))' : 'v'};
}

// One register row: output row r, columns n0 .. n0 + 3.
fn epiRow(r: u32, n0: u32, acc: vec4<f32>) {${epilogue}
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let bm0 = wid.y * BM;
  let bn0 = wid.x * BN;
  let tx = li & 15u;
  let ty = li >> 4u;
  // X staging slot of this thread: column k0 + tx of rows ar .. ar + 3.
  let ar = bm0 + ty * 4u;
  let aFull = ar + 3u < P.M;
  let ao = vec4<u32>(${rows.map(xRow).join(', ')}) * P.ldx + P.xoff + tx;${stageSetup}
  ${rows.map((i) => `var acc${i} = vec4<f32>(0.0);`).join(' ')}
  for (var k0 = 0u; k0 < P.K; k0 += BK) {
    var av = vec4<f32>(0.0);
    if (k0 + tx < P.K) {
      if (aFull) {
        av = vec4<f32>(X[ao.x + k0], X[ao.y + k0], X[ao.z + k0], X[ao.w + k0]);
      } else {
        if (ar < P.M) { av.x = X[ao.x + k0]; }
        if (ar + 1u < P.M) { av.y = X[ao.y + k0]; }
        if (ar + 2u < P.M) { av.z = X[ao.z + k0]; }
      }
    }
    As[tx * 17u + ty] = av;${stageB}
    workgroupBarrier();
    ${Array.from({ length: 16 }, (_, kk) => `{
      let a = As[${kk * 17}u + ty];
      let b = ${stage16 ? `vec4<f32>(Bs[${kk * 17}u + tx])` : `Bs[${kk * 17}u + tx]`};
      ${rows.map((i) => `acc${i} = fma(vec4<f32>(a.${'xyzw'[i]}), b, acc${i});`).join('\n      ')}
    }`).join('\n    ')}
    workgroupBarrier();
  }
  let nLo = bn0 + tx * 4u;
  ${rows.map((i) => `if (ar + ${i}u < P.M) { epiRow(ar + ${i}u, nLo, acc${i}); }`).join('\n  ')}
}`;
  return kernel(key, fields, bindings, types, body, stage16 || outF16);
}

// ---------------------------------------------------------------------------
// LayerNorm over the last dim (biased variance, eps = 1e-5), one workgroup
// per row. mode 'ln'   : y = LN(x * rowScale[r]) * gamma + beta
//            'adaln': y = shift[r, soff + c] + scale[r, coff + c] * LN(x)
//                     (rowMod: shift / scale rows are r % rowMod)
// The 'adaln' form covers both AdaLN-Zero modulation (DiT blocks, scale/shift
// precomputed by the fused modulation matmul) and AdaptiveLayerNorm
// (scale = sigmoid(linear_s(s)), shift = linear_nobias_s(s)).
// ---------------------------------------------------------------------------
export function layerNormKernel({ mode = 'ln', affine = true, bias = false, rowScale = false, rowMod = false } = {}) {
  if (mode !== 'ln' && mode !== 'adaln') throw new Error(`layerNorm: bad mode ${mode}`);
  const key = `layernorm:${mode}:${affine ? 'a' : ''}:${bias ? 'b' : ''}:${rowScale ? 'rs' : ''}${rowMod ? ':m' : ''}`;
  const fields = [
    ...u32Fields(['M', 'D', 'ldx', 'ldo', 'ooff', 'lds', 'soff', 'ldc', 'coff', 'gridX', 'rowMod']),
    ['eps', 'f32'],
  ];
  const isLn = mode === 'ln';
  const bindings = [
    { name: 'P', type: 'uniform' },
    { name: 'X', type: 'read-only-storage' },
    ...(isLn && affine ? [{ name: 'GAMMA', type: 'read-only-storage' }] : []),
    ...(isLn && bias ? [{ name: 'BETA', type: 'read-only-storage' }] : []),
    ...(!isLn ? [{ name: 'SHIFT', type: 'read-only-storage' }, { name: 'SCALE', type: 'read-only-storage' }] : []),
    ...(rowScale ? [{ name: 'RS', type: 'read-only-storage' }] : []),
    { name: 'OUT', type: 'storage' },
  ];
  let finish = 'var y = (x - mean) * rstd;';
  if (isLn && affine) finish += ' y = y * GAMMA[c];';
  if (isLn && bias) finish += ' y = y + BETA[c];';
  const mr = rowMod ? '(r % P.rowMod)' : 'r';
  if (!isLn) finish += ` y = SHIFT[${mr} * P.lds + P.soff + c] + SCALE[${mr} * P.ldc + P.coff + c] * y;`;
  const body = `
const WG = ${LN_WG}u;
var<workgroup> red: array<f32, WG>;

fn reduceSum(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (lid < s) { red[lid] = red[lid] + red[lid + s]; }
    workgroupBarrier();
  }
  let total = red[0];
  workgroupBarrier();
  return total;
}

@compute @workgroup_size(${LN_WG})
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let r = wid.x + wid.y * P.gridX;
  if (r >= P.M) { return; }
  let base = r * P.ldx;
  let rs = ${rowScale ? 'RS[r]' : '1.0'};
  var s = 0.0;
  for (var c = lid; c < P.D; c += WG) { s += X[base + c] * rs; }
  let mean = reduceSum(s, lid) / f32(P.D);
  var s2 = 0.0;
  for (var c = lid; c < P.D; c += WG) { let d = X[base + c] * rs - mean; s2 += d * d; }
  let rstd = 1.0 / sqrt(reduceSum(s2, lid) / f32(P.D) + P.eps);
  for (var c = lid; c < P.D; c += WG) {
    let x = X[base + c] * rs;
    ${finish}
    OUT[r * P.ldo + P.ooff + c] = y;
  }
}`;
  return kernel(key, fields, bindings, {}, body);
}

// ---------------------------------------------------------------------------
// Multi-head attention with additive per-head pair bias, flash-style online
// softmax over key tiles. Q/K/V/G are column ranges of one fused projection
// buffer (row stride ld). Output is sigmoid-gated: out = G * softmax(.) V.
//
// local = false (token DiT):  workgroup = BQ queries x (head, sample);
//   logits = q.k / sqrt(D) + bias[h, i, j] where tokenMask[i] * tokenMask[j]
//   else -1e9 (masked_fill), exactly as attention_with_bias.
// local = true (atom windows): workgroup = one query block of NQ atoms;
//   keys are the NK-wide window starting at block * NQ - pad, zero-padded
//   outside [0, A) like rearrange_to_key_subset; bias / mask are trunked
//   [n_subsets, NQ, NK] tensors.
// biasF16: BIAS is array<f16> (needs shader-f16), widened to f32 per logit.
// ---------------------------------------------------------------------------
export function attentionKernel({ headDim, bq, bkt, tpr, local = false, gating = true, biasF16 = false }) {
  const D = headDim;
  if (D % tpr !== 0) throw new Error(`attention: headDim ${D} not divisible by tpr ${tpr}`);
  const key = `attn:${local ? 'local' : 'global'}:${D}:${bq}:${bkt}:${tpr}:${gating ? 'g' : ''}${biasF16 ? ':b16' : ''}`;
  const fields = [
    ...u32Fields(['nRows', 'nKeys', 'ld', 'offQ', 'offK', 'offV', 'offG', 'ldo', 'nq', 'pad']),
    ['scale', 'f32'],
  ];
  const bindings = [
    { name: 'P', type: 'uniform' },
    { name: 'QKV', type: 'read-only-storage' },
    { name: 'BIAS', type: 'read-only-storage' },
    { name: 'MASK', type: 'read-only-storage' },
    { name: 'OUT', type: 'storage' },
  ];
  const biasAt = (idx) => (biasF16 ? `f32(BIAS[${idx}])` : `BIAS[${idx}]`);
  const rowSetup = local
    ? `let i = wid.x * P.nq + qi;
  let rowValid = qi < P.nq && i < P.nRows;
  let nKeys = P.nKeys;`
    : `let i = wid.x * BQ + qi;
  let rowValid = i < P.nRows;
  let nKeys = P.nRows;`;
  const keyRow = local
    ? `let ka = i32(wid.x * P.nq + j) - i32(P.pad);
      let valid = j < nKeys && ka >= 0 && ka < i32(P.nRows);
      let krow = s * P.nRows + u32(max(ka, 0));`
    : `let valid = j < nKeys;
      let krow = s * P.nRows + j;`;
  const score = local
    ? `if (j < nKeys && rowValid) {
        let pidx = (wid.x * P.nq + qi) * nKeys + j;
        if (MASK[pidx] > 0.5) {
          sc = dotK(jj) + ${biasAt('h * P.nRows * nKeys + pidx')};
        } else {
          sc = -1e9;
        }
      }`
    : `if (j < nKeys && rowValid) {
        if (MASK[i] * MASK[j] > 0.5) {
          sc = dotK(jj) + ${biasAt('(h * P.nRows + i) * P.nRows + j')};
        } else {
          sc = -1e9;
        }
      }`;
  const body = `
const D = ${D}u;
const BQ = ${bq}u;
const BKT = ${bkt}u;
const TPR = ${tpr}u;
const DPT = ${D / tpr}u;
const NT = ${bq * tpr}u;
const NEG = -3.0e38;
var<workgroup> Ks: array<f32, ${bkt * D}>;
var<workgroup> Vs: array<f32, ${bkt * D}>;
var<workgroup> Ss: array<f32, ${bq * bkt}>;
var<private> q: array<f32, ${D}>;

fn dotK(jj: u32) -> f32 {
  var acc = 0.0;
  for (var d = 0u; d < D; d++) { acc = fma(q[d], Ks[jj * D + d], acc); }
  return acc;
}

@compute @workgroup_size(${bq * tpr})
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let qi = t / TPR;
  let lane = t % TPR;
  let h = wid.y;
  let s = wid.z;
  ${rowSetup}
  let qrow = s * P.nRows + i;
  if (rowValid) {
    for (var d = 0u; d < D; d++) { q[d] = QKV[qrow * P.ld + P.offQ + h * D + d] * P.scale; }
  }
  var m = NEG;
  var l = 0.0;
  var acc: array<f32, DPT>;
  let nTiles = (nKeys + BKT - 1u) / BKT;
  for (var kt = 0u; kt < nTiles; kt++) {
    for (var e = t; e < BKT * D; e += NT) {
      let jj = e / D;
      let d = e % D;
      let j = kt * BKT + jj;
      ${keyRow}
      var kv = 0.0;
      var vv = 0.0;
      if (valid) {
        kv = QKV[krow * P.ld + P.offK + h * D + d];
        vv = QKV[krow * P.ld + P.offV + h * D + d];
      }
      Ks[e] = kv;
      Vs[e] = vv;
    }
    workgroupBarrier();
    for (var jj = lane; jj < BKT; jj += TPR) {
      let j = kt * BKT + jj;
      var sc = NEG;
      ${score}
      Ss[qi * BKT + jj] = sc;
    }
    workgroupBarrier();
    var mt = m;
    for (var jj = 0u; jj < BKT; jj++) { mt = max(mt, Ss[qi * BKT + jj]); }
    let alpha = exp(m - mt);
    l = l * alpha;
    for (var u = 0u; u < DPT; u++) { acc[u] = acc[u] * alpha; }
    for (var jj = 0u; jj < BKT; jj++) {
      let p = exp(Ss[qi * BKT + jj] - mt);
      l += p;
      for (var u = 0u; u < DPT; u++) { acc[u] = fma(p, Vs[jj * D + lane + u * TPR], acc[u]); }
    }
    m = mt;
    workgroupBarrier();
  }
  if (rowValid) {
    let inv = 1.0 / l;
    for (var u = 0u; u < DPT; u++) {
      let d = lane + u * TPR;
      var o = acc[u] * inv;
      ${gating ? 'o = o * QKV[qrow * P.ld + P.offG + h * D + d];' : ''}
      OUT[qrow * P.ldo + h * D + d] = o;
    }
  }
}`;
  return kernel(key, fields, bindings, biasF16 ? { BIAS: 'f16' } : {}, body, biasF16);
}

// ---------------------------------------------------------------------------
// average_atom_to_token: out[s, t] = sum_{a in token t, mask[a]} x[s, a] /
// ((count_t > 0 ? 1 : 0) + 1e-4) — matches PyTorch bool scatter_add_ saturation.
// Deterministic CSR gather (no float atomics):
// META = [offsets (nTok + 1) | atom ids], DENOM[t] = (count_t > 0 ? 1 : 0) + 1e-4.
// ---------------------------------------------------------------------------
export function scatterMeanKernel() {
  const fields = u32Fields(['nTok', 'nAtom', 'C', 'ldx', 'ldo', 'ooff']);
  const bindings = [
    { name: 'P', type: 'uniform' },
    { name: 'X', type: 'read-only-storage' },
    { name: 'META', type: 'read-only-storage' },
    { name: 'DENOM', type: 'read-only-storage' },
    { name: 'OUT', type: 'storage' },
  ];
  const body = `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let c = gid.x;
  let t = wid.y;
  let s = wid.z;
  if (c >= P.C) { return; }
  let start = META[t];
  let end = META[t + 1u];
  var acc = 0.0;
  for (var e = start; e < end; e++) {
    let a = META[P.nTok + 1u + e];
    acc += X[(s * P.nAtom + a) * P.ldx + c];
  }
  OUT[(s * P.nTok + t) * P.ldo + P.ooff + c] = acc / DENOM[t];
}`;
  return kernel('scatter_mean', fields, bindings, { META: 'u32' }, body);
}

const linearIndex = `let e = gid.x + gid.y * P.gridX * ${ELEMWISE_WG}u;
  if (e >= P.total) { return; }`;

// broadcast_token_to_atom + skip: out[s, a] = tok[s, idx[a]] + q[s, a]
export function gatherAddKernel() {
  const fields = u32Fields(['total', 'nTok', 'nAtom', 'C', 'ldq', 'gridX']);
  const bindings = [
    { name: 'P', type: 'uniform' },
    { name: 'TOK', type: 'read-only-storage' },
    { name: 'IDX', type: 'read-only-storage' },
    { name: 'Q', type: 'read-only-storage' },
    { name: 'OUT', type: 'storage' },
  ];
  const body = `
@compute @workgroup_size(${ELEMWISE_WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${linearIndex}
  let c = e % P.C;
  let sa = e / P.C;
  let a = sa % P.nAtom;
  let s = sa / P.nAtom;
  let t = min(IDX[a], P.nTok - 1u);
  OUT[e] = TOK[(s * P.nTok + t) * P.C + c] + Q[sa * P.ldq + c];
}`;
  return kernel('gather_add', fields, bindings, { IDX: 'u32' }, body);
}

// out[s, n, c] = base[n, c] + vec[s, c]   (s_base + linear_t(LN(fourier(t))))
export function broadcastAddKernel() {
  const fields = u32Fields(['total', 'nRows', 'C', 'gridX']);
  const bindings = [
    { name: 'P', type: 'uniform' },
    { name: 'BASE', type: 'read-only-storage' },
    { name: 'VEC', type: 'read-only-storage' },
    { name: 'OUT', type: 'storage' },
  ];
  const body = `
@compute @workgroup_size(${ELEMWISE_WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${linearIndex}
  let c = e % P.C;
  let n = (e / P.C) % P.nRows;
  let s = e / (P.C * P.nRows);
  OUT[e] = BASE[n * P.C + c] + VEC[s * P.C + c];
}`;
  return kernel('broadcast_add', fields, bindings, {}, body);
}

// FourierEmbedding: cos(2 pi (t' w + b)), t' = log(t_hat / sigma_data) / 4
// read from EDM[s * 4 + 3]. The argument is range-reduced to [-pi, pi].
export function fourierKernel() {
  const fields = u32Fields(['total', 'C', 'gridX']);
  const bindings = [
    { name: 'P', type: 'uniform' },
    { name: 'EDM', type: 'read-only-storage' },
    { name: 'FW', type: 'read-only-storage' },
    { name: 'FB', type: 'read-only-storage' },
    { name: 'OUT', type: 'storage' },
  ];
  const body = `
@compute @workgroup_size(${ELEMWISE_WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${linearIndex}
  let c = e % P.C;
  let s = e / P.C;
  let x = EDM[s * 4u + 3u] * FW[c] + FB[c];
  OUT[e] = cos(6.283185307179586 * (x - round(x)));
}`;
  return kernel('fourier', fields, bindings, {}, body);
}

// EDM preconditioning: r_unit = x * c_in(t); prev_unit = prev / sigma_data.
// EDM[s * 4 + {0, 1, 2, 3}] = c_in, c_skip, c_out, t'.
export function edmPrecondKernel({ prev = false } = {}) {
  const fields = [...u32Fields(['total', 'perSample', 'gridX']), ['invSigma', 'f32']];
  const bindings = [
    { name: 'P', type: 'uniform' },
    { name: 'XN', type: 'read-only-storage' },
    { name: 'EDM', type: 'read-only-storage' },
    { name: 'RU', type: 'storage' },
    ...(prev ? [{ name: 'PREV', type: 'read-only-storage' }, { name: 'PU', type: 'storage' }] : []),
  ];
  const body = `
@compute @workgroup_size(${ELEMWISE_WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${linearIndex}
  let s = e / P.perSample;
  RU[e] = XN[e] * EDM[s * 4u];
  ${prev ? 'PU[e] = PREV[e] * P.invSigma;' : ''}
}`;
  return kernel(`edm_precond:${prev ? 'p' : ''}`, fields, bindings, {}, body);
}

// EDM output: r_pred = x * c_skip(t) + F * c_out(t)
export function edmCombineKernel() {
  const fields = u32Fields(['total', 'perSample', 'gridX']);
  const bindings = [
    { name: 'P', type: 'uniform' },
    { name: 'XN', type: 'read-only-storage' },
    { name: 'F', type: 'read-only-storage' },
    { name: 'EDM', type: 'read-only-storage' },
    { name: 'OUT', type: 'storage' },
  ];
  const body = `
@compute @workgroup_size(${ELEMWISE_WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${linearIndex}
  let s = e / P.perSample;
  OUT[e] = XN[e] * EDM[s * 4u + 1u] + F[e] * EDM[s * 4u + 2u];
}`;
  return kernel('edm_combine', fields, bindings, {}, body);
}
