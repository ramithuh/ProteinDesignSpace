/**
 * WGSL generators for the batched D-MPNN. Every kernel accumulates in F32 and
 * applies activations in F32 whatever the storage precision, and every kernel
 * carries an ensemble-model axis `k` in `workgroup_id.z`, so one dispatch covers
 * all five members of a head at once.
 *
 * Weight matrices are stored ensemble-packed as `[K*rows, cols]`, which makes the
 * INT8 scale index simply the packed output row `k*outDim + o`.
 */

const decl = (i, name, type = "f32", rw = false) =>
  `@group(0) @binding(${i}) var<storage,${rw ? "read_write" : "read"}> ${name}: array<${type}>;\n`;

/** The storage type a weight buffer binds as for a given precision. */
export const weightType = (dtype, useF16) =>
  (dtype === "F32" ? "f32" : dtype === "F16" && useF16 ? "f16" : "u32");

/** WGSL body for `weight(i, row) -> f32`, reading element `i` of packed row `row`. */
function weightAccessor(dtype, useF16) {
  if (dtype === "F32") return "return w[i];";
  if (dtype === "F16") {
    return useF16 ? "return f32(w[i]);" : "return unpack2x16float(w[i/2u])[i%2u];";
  }
  return "let q=i32((w[i/4u] >> ((i%4u)*8u)) & 255u); "
    + "return f32(select(q,q-256,q>=128))*scale[row];";
}

/**
 * y[k, row, o] = act(sum_j x[k*xModelStride + row*inner + j] * W[(k*outDim+o)*inner + j] + bias)
 *
 * `xModelStride = 0` feeds every model the same input (the edge features going
 * into `W_i`); `rows*inner` gives each model its own slice (the messages going
 * into `W_h`, and both FFN layers).
 */
export function matmulSource(rows, inner, outDim, K, {
  dtype = "F32", useF16 = false, hasBias = false, perModelInput = false, act = "none",
} = {}) {
  const native = dtype === "F16" && useF16;
  const xStride = perModelInput ? rows * inner : 0;
  const activation = act === "relu" ? "max(sum,0.0)" : "sum";
  return `${native ? "enable f16;" : ""}
${decl(0, "x")}${decl(1, "w", weightType(dtype, useF16))}${decl(2, "bias")}${decl(3, "scale")}${decl(4, "y", "f32", true)}
fn weight(i:u32,row:u32)->f32 {${weightAccessor(dtype, useF16)}}
var<workgroup> at: array<f32,256>;
var<workgroup> bt: array<f32,256>;
@compute @workgroup_size(16,16)
fn main(@builtin(local_invocation_id) tid:vec3<u32>,@builtin(workgroup_id) gid:vec3<u32>) {
 let k=gid.z;
 let row=gid.y*16u+tid.y;
 let col=gid.x*16u+tid.x;
 let idx=tid.y*16u+tid.x;
 let xbase=k*${xStride}u;
 let wbase=k*${outDim}u;
 var sum=0.0;
 for(var base=0u;base<${inner}u;base+=16u) {
  var av=0.0; var bv=0.0;
  if(row<${rows}u && base+tid.x<${inner}u) {av=x[xbase+row*${inner}u+base+tid.x];}
  if(col<${outDim}u && base+tid.y<${inner}u) {bv=weight((wbase+col)*${inner}u+base+tid.y,wbase+col);}
  at[idx]=av; bt[idx]=bv;
  workgroupBarrier();
  for(var t=0u;t<16u;t++) {sum=sum+at[tid.y*16u+t]*bt[t*16u+tid.x];}
  workgroupBarrier();
 }
 if(row<${rows}u && col<${outDim}u) {
  ${hasBias ? "sum=sum+bias[wbase+col];" : ""}
  y[(k*${rows}u+row)*${outDim}u+col]=${activation};
 }
}`;
}

/** X[e, 0:dV+dE] = [ V[src(e)] ; E[e] ] -- the input every model shares for W_i. */
export function edgeInputSource(M, dV, dE) {
  return `${decl(0, "V")}${decl(1, "E")}${decl(2, "src", "i32")}${decl(3, "y", "f32", true)}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g:vec3<u32>) {
 let i=g.x;
 if(i>=${M * (dV + dE)}u) {return;}
 let e=i/${dV + dE}u;
 let c=i%${dV + dE}u;
 if(c<${dV}u) {y[i]=V[u32(src[e])*${dV}u+c];}
 else {y[i]=E[e*${dE}u+(c-${dV}u)];}
}`;
}

/** H[k,e,c] = relu(h0[k,e,c] + proj[k,e,c]) */
export function addReluSource(n) {
  return `${decl(0, "a")}${decl(1, "b")}${decl(2, "y", "f32", true)}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g:vec3<u32>) {
 let i=g.x;
 if(i<${n}u) {y[i]=max(a[i]+b[i],0.0);}
}`;
}

/**
 * scatter[k, v, c] = sum over directed edges with dst(e)=v of H[k, e, c].
 *
 * The incoming-edge lists are precomputed CSR on the CPU, so this is a plain
 * gather: no float atomics (which core WGSL lacks) and a bit-identical
 * accumulation order on every run.
 */
export function scatterEdgesSource(N, M, dH) {
  return `${decl(0, "H")}${decl(1, "offsets", "i32")}${decl(2, "edges", "i32")}${decl(3, "y", "f32", true)}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g:vec3<u32>,@builtin(workgroup_id) gid:vec3<u32>) {
 let k=gid.z;
 let i=g.x;
 if(i>=${N * dH}u) {return;}
 let v=i/${dH}u;
 let c=i%${dH}u;
 let lo=u32(offsets[v]);
 let hi=u32(offsets[v+1u]);
 var sum=0.0;
 for(var p=lo;p<hi;p++) {sum=sum+H[k*${M * dH}u+u32(edges[p])*${dH}u+c];}
 y[k*${N * dH}u+i]=sum;
}`;
}

/** msg[k,e,c] = scatter[k, src(e), c] - H[k, rev(e), c] */
export function messageSource(N, M, dH) {
  return `${decl(0, "scatter")}${decl(1, "H")}${decl(2, "src", "i32")}${decl(3, "rev", "i32")}${decl(4, "y", "f32", true)}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g:vec3<u32>,@builtin(workgroup_id) gid:vec3<u32>) {
 let k=gid.z;
 let i=g.x;
 if(i>=${M * dH}u) {return;}
 let e=i/${dH}u;
 let c=i%${dH}u;
 y[k*${M * dH}u+i]=scatter[k*${N * dH}u+u32(src[e])*${dH}u+c]
   - H[k*${M * dH}u+u32(rev[e])*${dH}u+c];
}`;
}

/**
 * atomInput[k, v, 0:dV+dH] = [ V[v] ; Mv[k, v] ] -- the input to `W_o`.
 *
 * Materialising the concatenation lets the readout reuse the tiled matmul
 * instead of a naive per-element kernel; `V` is shared across models while `Mv`
 * is per model, so the result carries the model axis.
 */
export function atomInputSource(N, dV, dH) {
  const inner = dV + dH;
  return `${decl(0, "V")}${decl(1, "Mv")}${decl(2, "y", "f32", true)}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g:vec3<u32>,@builtin(workgroup_id) gid:vec3<u32>) {
 let k=gid.z;
 let i=g.x;
 if(i>=${N * inner}u) {return;}
 let v=i/${inner}u;
 let c=i%${inner}u;
 if(c<${dV}u) {y[k*${N * inner}u+i]=V[v*${dV}u+c];}
 else {y[k*${N * inner}u+i]=Mv[k*${N * dH}u+v*${dH}u+(c-${dV}u)];}
}`;
}

/** hG[k,b,c] = (sum over the molecule's atom rows of Hatom[k, v, c]) / norm */
export function poolSource(N, B, dH, norm) {
  return `${decl(0, "H")}${decl(1, "offsets", "i32")}${decl(2, "y", "f32", true)}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g:vec3<u32>,@builtin(workgroup_id) gid:vec3<u32>) {
 let k=gid.z;
 let i=g.x;
 if(i>=${B * dH}u) {return;}
 let b=i/${dH}u;
 let c=i%${dH}u;
 let lo=u32(offsets[b]);
 let hi=u32(offsets[b+1u]);
 var sum=0.0;
 for(var v=lo;v<hi;v++) {sum=sum+H[k*${N * dH}u+v*${dH}u+c];}
 y[k*${B * dH}u+i]=sum/${norm.toFixed(1)};
}`;
}

/**
 * Apply the head's output transform to every member and average across the
 * ensemble, writing into column `column` of the `[B, total]` prediction block.
 *
 * classification: `mean_k sigmoid(logits[k,b,t])`
 * regression:     `mean_k (logits[k,b,t] * scale[k,t] + mean[k,t])`
 */
export function finalizeSource(B, T, K, total, column, kind) {
  const perModel = kind === "classification"
    ? "1.0/(1.0+exp(-z))"
    : "z*oscale[k*" + T + "u+t]+omean[k*" + T + "u+t]";
  return `${decl(0, "logits")}${decl(1, "omean")}${decl(2, "oscale")}${decl(3, "y", "f32", true)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g:vec3<u32>) {
 let i=g.x;
 if(i>=${B * T}u) {return;}
 let b=i/${T}u;
 let t=i%${T}u;
 var sum=0.0;
 for(var k=0u;k<${K}u;k++) {
  let z=logits[(k*${B}u+b)*${T}u+t];
  sum=sum+(${perModel});
 }
 y[b*${total}u+${column}u+t]=sum/${K}.0;
}`;
}

/** relu applied in place over a packed `[K, rows, dim]` block. */
export function reluSource(n) {
  return `${decl(0, "x")}${decl(1, "y", "f32", true)}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g:vec3<u32>) {
 let i=g.x;
 if(i<${n}u) {y[i]=max(x[i],0.0);}
}`;
}
