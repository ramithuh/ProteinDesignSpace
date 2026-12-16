// WGSL compute shaders of the StaB-ddG graph. Every shader is one bind group:
// its storage buffers in declaration order, then (where the shader needs exactly
// rounded arithmetic) the engine's all-zero uniform `uz` (see webgpu/ops.js).
//
// Numerics. A ddG is a difference of two float32 sums of magnitude 1e2..2e3, so
// the kernels are written to return the correctly rounded float32 result of the
// exact expression instead of a chain of float32 roundings:
//   - long sums (dense rows, LayerNorm statistics, neighbour sums, the dG sum)
//     carry a float32 error term (two_sum / two_prod, i.e. Dot2 / Sum2);
//   - GELU is a cubic Hermite table of double precision values split in hi + lo;
//   - exp, log, sqrt and division are refined to (hi, lo) pairs or to the
//     correctly rounded float32, since the driver's are several ulps off;
//   - the geometry that selects neighbours rounds every operation like PyTorch
//     does, so E_idx is reproduced exactly.
//
// GPU shader compilers contract a*b+c into one fused operation and simplify
// floating point algebra (the error term of two_sum "is" zero), and WGSL has no
// switch for either. A value that passes through an integer XOR with `uz.x`, a
// zero the compiler cannot know (it is read from a uniform buffer), is a
// rounded float32 that later operations cannot be merged with: r1 / r3 / r4.
// Measured on NVIDIA / Vulkan: without it two_sum(a, -b) returns a zero error
// term for 77% of random inputs, a*b+c is always fused, and (1 - hi) - lo is
// reassociated to 1 - (hi + lo). So every cancellation and every low-order sum
// that must stay separate from its high part goes through r1.
const bind = (n, name, type = "f32", write = false) =>
  `@group(0) @binding(${n}) var<storage,${write ? "read_write" : "read"}> ${name}:array<${type}>;`;
const storage = (list) =>
  list
    .filter(Boolean)
    .map(([name, type, write], n) => bind(n, name, type, write))
    .join("\n");
const binds = (...list) =>
  `${storage(list)}
@group(0) @binding(${list.filter(Boolean).length}) var<uniform> uz:vec4<u32>;
fn r1(x:f32)->f32{return bitcast<f32>(bitcast<u32>(x)^uz.x);}
fn r3(x:vec3<f32>)->vec3<f32>{return bitcast<vec3<f32>>(bitcast<vec3<u32>>(x)^uz.xxx);}
fn r4(x:vec4<f32>)->vec4<f32>{return bitcast<vec4<f32>>(bitcast<vec4<u32>>(x)^uz.xxxx);}`;
// A float32 value as a WGSL literal that converts back to exactly that value.
const lit = (v) => {
  const s = String(Math.fround(v));
  return /[.e]/.test(s) ? s : s + ".0";
};
const ID = "@builtin(global_invocation_id) id:vec3<u32>";
// Error-free transformations: a + b = s + e and a * b = p + e exactly.
const exact = `
fn two_sum(x:f32,y:f32)->vec2<f32>{let a=r1(x);let b=r1(y);let s=r1(a+b);let t=r1(s-a);return vec2<f32>(s,r1(a-r1(s-t))+r1(b-t));}
fn two_prod(x:f32,y:f32)->vec2<f32>{let a=r1(x);let b=r1(y);let p=r1(a*b);return vec2<f32>(p,fma(a,b,-p));}`;
// a / b to the nearest float32 (the remainder of the driver's quotient is exact).
const divide = `
fn divide(a:f32,b:f32)->f32{let q=r1(a/b);return q+fma(-q,b,a)/b;}`;
// sqrt(x) to the nearest float32 for normal x > 0, in integers: x is scaled by a
// power of four to X in [2^46, 2^48), so that the root S is a 24 bit integer and
// X - S*S is exact; S is then moved until -S < X - S*S <= S.
const sqrtCode = `
fn csqrt(x:f32)->f32{
 let e=i32((bitcast<u32>(x)>>23u)&255u)-127;let h=(46-e+(e&1))/2;
 let c=bitcast<f32>(u32(127+h)<<23u);let X=(x*c)*c;
 var S=clamp(i32(sqrt(X)),8388608,16777216);
 let Sf=f32(S);let P=r1(Sf*Sf);var R=i32(X-P)-i32(fma(Sf,Sf,-P));
 for(var n=0;n<8;n++){if(R>S){R-=2*S+1;S++;}else if(R<=-S){R+=2*S-1;S--;}else{break;}}
 return f32(S)*bitcast<f32>(u32(127-h)<<23u);
}`;
// exp(xh + xl) as hi + lo with a relative error near 1e-9 (the driver's exp is
// several ulps off): x = n ln2 + r, exp(r) = 1 + r + r^2/2 + r^3 P(r).
const LN2_HI = 0.693145751953125,
  expCode = `
fn exp2(xh:f32,xl:f32)->vec2<f32>{
 if(!(xh>-87.0)){return vec2<f32>(0.0);}
 let n=round(min(xh,88.0)*1.4426950408889634);
 let r=two_sum(fma(-n,${LN2_HI},xh),fma(-n,${lit(Math.LN2 - LN2_HI)},xl));
 let q=two_prod(r.x,r.x);
 let t=r.x*q.x*(0.16666666666666666+r.x*(0.041666666666666664+r.x*(0.008333333333333333+r.x*(0.001388888888888889+r.x*(0.0001984126984126984+r.x*(0.0000248015873015873+r.x*(0.0000027557319223985893+r.x*0.00000027557319223985888)))))));
 let a=two_sum(1.0,r.x);let b=two_sum(a.x,0.5*q.x);
 let lo=((((r.y+0.5*q.y)+r.x*r.y)+t)+a.y)+b.y;
 let s=bitcast<f32>(u32(i32(n)+127)<<23u);
 return vec2<f32>(b.x*s,lo*s);
}`;

// ---- GELU table ----------------------------------------------------------------
// erf to double precision: Maclaurin series near zero, continued fraction of
// erfc in the tails.
function erf(x) {
  const a = Math.abs(x);
  let y;
  if (a < 3) {
    let term = a,
      sum = a;
    for (let n = 1; n < 200; n++) {
      term *= (-a * a) / n;
      const d = term / (2 * n + 1);
      sum += d;
      if (Math.abs(d) < 1e-17 * Math.abs(sum)) break;
    }
    y = (2 / Math.sqrt(Math.PI)) * sum;
  } else {
    let cf = a;
    for (let n = 60; n >= 1; n--) cf = a + n / 2 / cf;
    y = 1 - Math.exp(-a * a) / Math.sqrt(Math.PI) / cf;
  }
  return x < 0 ? -y : y;
}
export const GELU_LIMIT = 8,
  GELU_STEPS = 256;
// torch.nn.GELU() = x * Phi(x) on [-8, 8) in steps of 1/256. Interval i holds
// [p_hi, p_lo, a1_hi, a2, a3, a1_lo, 0, 0] with gelu(x_i + t/256) = p + t*(a1 + t*(a2 + t*a3)).
export function geluTable() {
  const n = 2 * GELU_LIMIT * GELU_STEPS,
    value = new Float64Array(n + 1),
    slope = new Float64Array(n + 1),
    table = new Float32Array(n * 8);
  for (let i = 0; i <= n; i++) {
    const x = -GELU_LIMIT + i / GELU_STEPS,
      cdf = 0.5 * (1 + erf(x / Math.SQRT2));
    value[i] = x * cdf;
    slope[i] =
      (cdf + (x * Math.exp(-0.5 * x * x)) / Math.sqrt(2 * Math.PI)) / GELU_STEPS;
  }
  for (let i = 0; i < n; i++) {
    const d = value[i + 1] - value[i],
      hi = Math.fround(value[i]),
      a1 = Math.fround(slope[i]);
    table.set(
      [
        hi,
        value[i] - hi,
        a1,
        3 * d - 2 * slope[i] - slope[i + 1],
        slope[i] + slope[i + 1] - 2 * d,
        slope[i] - a1,
      ],
      i * 8,
    );
  }
  return table;
}
// gelu(xh + xl): the value and the leading slope are carried as hi + lo, so the
// result is rounded once. The interval right of zero also serves [-1/256, 0),
// where x - x_i would not be exact.
const geluCode = `
fn gelu(xh:f32,xl:f32)->f32{
 if(!(xh>-${GELU_LIMIT}.0)){return select(xh,0.0,xh<0.0);}
 if(xh>=${GELU_LIMIT}.0){return xh+xl;}
 var i=u32(clamp(floor((xh+${GELU_LIMIT}.0)*${GELU_STEPS}.0),0.0,${2 * GELU_LIMIT * GELU_STEPS - 1}.0));
 if(xh<0.0&&xh>=${lit(-1 / GELU_STEPS)}){i=${GELU_LIMIT * GELU_STEPS}u;}
 let x0=f32(i)*${lit(1 / GELU_STEPS)}-${GELU_LIMIT}.0;
 let d=two_sum(xh-x0,xl)*${GELU_STEPS}.0;
 let p=table[2u*i];let q=table[2u*i+1u];
 let u=p.w+d.x*q.x;let m=two_prod(d.x,p.z);
 let low=((d.x*q.y+d.y*p.z)+d.x*d.x*u)+m.y;
 let h=two_sum(p.x,m.x);
 return h.x+r1((h.y+p.y)+low);
}`;

// ---- dense ---------------------------------------------------------------------
// y[r, o] = act(sum_c x[r, c] * w[o, c] + bias[o]), one invocation per output,
// four columns per step. Weights stay in their bundle encoding:
//   F32 as stored; F16 through unpack2x16float (core) or as f16 (shader-f16);
//   I8 as four int8 per u32, dequantized as int8 * scale[o] in one fp32 multiply.
// Bindings: x, w, bias, [scale if I8], [table if gelu], y.
export function denseShader(I, O, dtype, gelu, useF16) {
  if (I % 4) throw new Error("denseShader: input width must be a multiple of 4");
  const half = dtype === "F16" && useF16,
    [type, stride, load] =
      dtype === "F32"
        ? ["vec4<f32>", I / 4, "w[wo+k]"]
        : dtype === "F16"
          ? half
            ? ["vec4<f16>", I / 4, "vec4<f32>(w[wo+k])"]
            : [
                "u32",
                I / 2,
                "vec4<f32>(unpack2x16float(w[wo+2u*k]),unpack2x16float(w[wo+2u*k+1u]))",
              ]
          : dtype === "I8"
            ? [
                "u32",
                I / 4,
                "r4(vec4<f32>((vec4<i32>(i32(w[wo+k]))<<vec4<u32>(24u,16u,8u,0u))>>vec4<u32>(24u))*scale[o])",
              ]
            : [];
  if (!type) throw new Error(`denseShader: unsupported weight dtype ${dtype}`);
  return `${half ? "enable f16;" : ""}
${binds(["x", "vec4<f32>"], ["w", type], ["bias"], dtype === "I8" && ["scale"], gelu && ["table", "vec4<f32>"], ["y", "f32", true])}
${exact}${gelu ? geluCode : ""}
@compute @workgroup_size(8,8) fn main(${ID}){
 let o=id.x;let r=id.y;if(o>=${O}u||r>=arrayLength(&y)/${O}u){return;}
 let xo=r*${I / 4}u;let wo=o*${stride}u;
 var s=vec4<f32>(0.0);var c=vec4<f32>(0.0);
 for(var k=0u;k<${I / 4}u;k++){
  let a=x[xo+k];let b=${load};
  let p=r4(a*b);let e=fma(a,b,-p);
  let t=r4(s+p);let v=r4(t-s);
  c+=(r4(s-r4(t-v))+r4(p-v))+e;s=t;
 }
 var h=two_sum(s.x,s.y);var lo=((c.x+c.y)+(c.z+c.w))+h.y;
 h=two_sum(h.x,s.z);lo+=h.y;h=two_sum(h.x,s.w);lo+=h.y;h=two_sum(h.x,bias[o]);lo+=h.y;
 ${gelu ? "let n=two_sum(h.x,lo);y[r*" + O + "u+o]=gelu(n.x,n.y);" : "y[r*" + O + "u+o]=h.x+lo;"}
}`;
}

// ---- LayerNorm -------------------------------------------------------------------
// y = LayerNorm_128(x [+ d]) [* mask[row]], eps = 1e-5, one invocation per row.
// Mean, variance and 1/sqrt are carried as hi + lo pairs.
// Bindings: x, [d if delta], w, b, [mask if masked], y.
export function normShader(delta, masked) {
  const eps = Math.fround(1e-5),
    value = delta ? "r1(x[o+k]+d[o+k])" : "x[o+k]";
  return `${binds(["x"], delta && ["d"], ["w"], ["b"], masked && ["mask"], ["y", "f32", true])}
${exact}
@compute @workgroup_size(64) fn main(${ID}){
 let r=id.x;if(r>=arrayLength(&y)/128u){return;}let o=r*128u;
 var s=0.0;var c=0.0;
 for(var k=0u;k<128u;k++){let t=two_sum(s,${value});s=t.x;c+=t.y;}
 let m=two_sum(s,c)*0.0078125;
 s=0.0;c=0.0;
 for(var k=0u;k<128u;k++){
  let u=two_sum(${value},-m.x);let ul=u.y-m.y;
  let p=two_prod(u.x,u.x);let t=two_sum(s,p.x);s=t.x;c+=(t.y+p.y)+2.0*u.x*ul;
 }
 let q=two_sum(s,c)*0.0078125;
 let g=two_sum(q.x,${lit(eps)});let v=two_sum(g.x,g.y+q.y);
 // One Newton step on 1/sqrt(v) with an exactly evaluated residual.
 let i0=r1(inverseSqrt(v.x));let a=two_prod(i0,i0);let e=two_prod(v.x,a.x);
 let il=i0*0.5*(((r1(1.0-e.x)-e.y)-v.x*a.y)-v.y*a.x);
 for(var k=0u;k<128u;k++){
  let u=two_sum(${value},-m.x);let ul=u.y-m.y;
  let p=two_prod(u.x,i0);let pl=(p.y+u.x*il)+ul*i0;
  let f=two_prod(p.x,w[k]);let z=two_sum(f.x,b[k]);
  y[o+k]=(z.x+r1(z.y+(f.y+pl*w[k])))${masked ? "*mask[r]" : ""};
 }
}`;
}

// ---- geometry ----------------------------------------------------------------------
// [N, CA, C, O] (+ backbone noise) -> [N, CA, C, O, virtual CB], [L, 15].
// Bindings: x, [noise], y.
export function xyzShader(noise) {
  return `${binds(["x"], noise && ["noise"], ["y", "f32", true])}
@compute @workgroup_size(64) fn main(${ID}){
 let i=id.x;if(i>=arrayLength(&y)/15u){return;}
 var p:array<f32,12>;
 for(var k=0u;k<12u;k++){let v=x[i*12u+k]${noise ? "+noise[i*12u+k]" : ""};p[k]=v;y[i*15u+k]=v;}
 let ca=vec3<f32>(p[3],p[4],p[5]);
 let b=ca-vec3<f32>(p[0],p[1],p[2]);let c=vec3<f32>(p[6],p[7],p[8])-ca;
 let a=vec3<f32>(r1(b.y*c.z)-r1(b.z*c.y),r1(b.z*c.x)-r1(b.x*c.z),r1(b.x*c.y)-r1(b.y*c.x));
 let cb=((r3(-0.58273431*a)+r3(0.56802827*b))-r3(0.54067466*c))+ca;
 y[i*15u+12u]=cb.x;y[i*15u+13u]=cb.y;y[i*15u+14u]=cb.z;
}`;
}
// D[i, j] = mask_2D * |CA_i - CA_j| + (1 - mask_2D) * max_j(D[i, :]).
// Bindings: xyz, mask, d.
export function distanceShader(L) {
  return `${binds(["xyz"], ["mask"], ["d", "f32", true])}
${sqrtCode}
@compute @workgroup_size(64) fn main(${ID}){
 let i=id.x;if(i>=${L}u){return;}
 let a=vec3<f32>(xyz[i*15u+3u],xyz[i*15u+4u],xyz[i*15u+5u]);let mi=mask[i];var top=0.0;
 for(var j=0u;j<${L}u;j++){
  let u=a-vec3<f32>(xyz[j*15u+3u],xyz[j*15u+4u],xyz[j*15u+5u]);let q=r3(u*u);
  let v=(mi*mask[j])*csqrt(r1(r1(q.x+q.y)+q.z)+0.000001);d[i*${L}u+j]=v;top=max(top,v);
 }
 for(var j=0u;j<${L}u;j++){d[i*${L}u+j]+=(1.0-mi*mask[j])*top;}
}`;
}
// torch.topk(D, K, largest=False) as libstdc++ executes it (cpu/topk.js):
// std::partial_sort when K*64 <= L, otherwise introselect + introsort.
// Bindings: d [rows, L], indices [rows, K]; one invocation per row.
export function topkShader(L, K) {
  if (!Number.isInteger(K) || K < 1 || K > L)
    throw new Error("topkShader: K out of range");
  const select =
    K * 64 <= L
      ? `heap(0u,${K}u);
 for(var i=${K}u;i<${L}u;i++){if(less(q[i],q[0])){let v=q[i];q[i]=q[0];adjust(0u,0u,${K}u,v);}}
 sortheap(0u,${K}u);`
      : `var lo=0u;var hi=${L}u;var depth=${2 * Math.floor(Math.log2(L))}u;
 while(hi-lo>3u){
  if(depth==0u){heap(lo,${K}u);for(var i=${K}u;i<hi;i++){if(less(q[i],q[lo])){let v=q[i];q[i]=q[lo];adjust(lo,0u,${K}u-lo,v);}}swap(lo,${K - 1}u);break;}
  depth--;let cut=split(lo,hi);if(cut<=${K - 1}u){lo=cut;}else{hi=cut;}
 }
 if(hi-lo<=3u){insertion(lo,hi);}
 var stack:array<vec3<u32>,64>;var size=1u;stack[0]=vec3<u32>(0u,${K - 1}u,${2 * Math.floor(Math.log2(Math.max(1, K - 1)))}u);
 while(size>0u){size--;let s=stack[size];lo=s.x;hi=s.y;depth=s.z;
  while(hi-lo>16u){if(depth==0u){heap(lo,hi);sortheap(lo,hi);break;}depth--;let cut=split(lo,hi);stack[size]=vec3<u32>(cut,hi,depth);size++;hi=cut;}
 }
 insertion(0u,${K - 1}u);`;
  return `${storage([["d"], ["indices", "u32", true]])}
var<private> q:array<u32,${L}>;var<private> base:u32;
fn less(a:u32,b:u32)->bool{return d[base+a]<d[base+b];}
fn swap(a:u32,b:u32){let t=q[a];q[a]=q[b];q[b]=t;}
fn median(out:u32,a:u32,b:u32,c:u32){
 if(less(q[a],q[b])){if(less(q[b],q[c])){swap(out,b);}else if(less(q[a],q[c])){swap(out,c);}else{swap(out,a);}}
 else if(less(q[a],q[c])){swap(out,a);}else if(less(q[b],q[c])){swap(out,c);}else{swap(out,b);}
}
fn split(lo:u32,hi:u32)->u32{
 median(lo,lo+1u,lo+(hi-lo)/2u,hi-1u);let pivot=q[lo];var a=lo+1u;var b=hi;
 loop{while(less(q[a],pivot)){a++;}b--;while(less(pivot,q[b])){b--;}if(a>=b){return a;}swap(a,b);a++;}
}
fn insertion(lo:u32,hi:u32){for(var i=lo+1u;i<hi;i++){let value=q[i];var j=i;while(j>lo){if(!less(value,q[j-1u])){break;}q[j]=q[j-1u];j--;}q[j]=value;}}
fn adjust(lo:u32,h:u32,len:u32,value:u32){
 let top=h;var hole=h;var child=hole;
 while(child<(len-1u)/2u){child=2u*(child+1u);if(less(q[lo+child],q[lo+child-1u])){child--;}q[lo+hole]=q[lo+child];hole=child;}
 if(len%2u==0u&&child==(len-2u)/2u){child=2u*(child+1u);q[lo+hole]=q[lo+child-1u];hole=child-1u;}
 var parent=(hole-1u)/2u;
 while(hole>top){if(!less(q[lo+parent],value)){break;}q[lo+hole]=q[lo+parent];hole=parent;parent=(hole-1u)/2u;}
 q[lo+hole]=value;
}
fn heap(lo:u32,hi:u32){let n=hi-lo;if(n<2u){return;}var p=i32((n-2u)/2u);while(p>=0){adjust(lo,u32(p),n,q[lo+u32(p)]);p--;}}
fn sortheap(lo:u32,hi:u32){var end=hi;while(end-lo>1u){let v=q[end-1u];q[end-1u]=q[lo];end--;adjust(lo,0u,end-lo,v);}}
@compute @workgroup_size(1) fn main(${ID}){
 let row=id.x;if(row>=arrayLength(&indices)/${K}u){return;}
 base=row*${L}u;for(var i=0u;i<${L}u;i++){q[i]=i;}
 ${select}
 for(var k=0u;k<${K}u;k++){indices[row*${K}u+k]=q[k];}
}`;
}
// RBF atom pairs in the upstream order (0 N, 1 CA, 2 C, 3 O, 4 virtual CB).
const PAIR_A = [1, 0, 2, 3, 4, 1, 1, 1, 1, 0, 0, 0, 4, 4, 3, 0, 2, 3, 4, 2, 3, 4, 2, 3, 2],
  PAIR_B = [1, 0, 2, 3, 4, 0, 2, 3, 4, 2, 3, 4, 2, 3, 2, 1, 1, 1, 1, 0, 0, 0, 4, 4, 3];
// Edge input [L*K, 416] = [positional(16), RBF(25 pairs * 16)]. One invocation
// writes 16 channels: group 0 is the positional encoding, group 1 + p is pair p
// (pair 0 is the masked CA-CA distance that selected the neighbours).
// Bindings: xyz, dist, idx, residue, chain, w, b, out.
export function geometryShader(L, K) {
  const f = Math.fround,
    step = f(20 / 15),
    mu = Array.from({ length: 16 }, (_, i) =>
      i < 8 ? f(2 + f(i * step)) : f(22 - f((15 - i) * step)),
    );
  return `${binds(["xyz"], ["dist"], ["idx", "u32"], ["residue", "i32"], ["chain", "i32"], ["w"], ["b"], ["out", "f32", true])}
${exact}${divide}${sqrtCode}${expCode}
const pa=array<u32,25>(${PAIR_A.join(",")});
const pb=array<u32,25>(${PAIR_B.join(",")});
const mu=array<f32,16>(${mu.map(lit).join(",")});
fn atom(i:u32,a:u32)->vec3<f32>{let o=i*15u+a*3u;return vec3<f32>(xyz[o],xyz[o+1u],xyz[o+2u]);}
@compute @workgroup_size(64) fn main(${ID}){
 let x=id.x;if(x>=${L * K * 26}u){return;}
 let r=x/26u;let g=x%26u;let i=r/${K}u;let j=idx[r];let o=r*416u+g*16u;
 if(g==0u){
  let offset=select(65u,u32(clamp(residue[i]-residue[j]+32,0,64)),chain[i]==chain[j]);
  for(var c=0u;c<16u;c++){out[o+c]=w[c*66u+offset]+b[c];}
  return;
 }
 var distance=dist[i*${L}u+j];
 if(g>1u){let u=atom(i,pa[g-1u])-atom(j,pb[g-1u]);let q=r3(u*u);distance=csqrt(r1(r1(q.x+q.y)+q.z)+0.000001);}
 for(var c=0u;c<16u;c++){let z=divide(r1(distance-mu[c]),1.25);let v=exp2(-r1(z*z),0.0);out[o+c]=v.x+v.y;}
}`;
}

// ---- message passing -----------------------------------------------------------------
// Encoder message input [v_i, e_ik, v_j] -> [L*K, 384], one vec4 per invocation.
// Bindings: v, e, idx, out.
export function concatShader(L, K) {
  return `${storage([["v", "vec4<f32>"], ["e", "vec4<f32>"], ["idx", "u32"], ["out", "vec4<f32>", true]])}
@compute @workgroup_size(64) fn main(${ID}){
 let x=id.x;if(x>=${L * K * 96}u){return;}let r=x/96u;let c=x%96u;
 if(c<32u){out[x]=v[(r/${K}u)*32u+c];}else if(c<64u){out[x]=e[r*32u+c-32u];}else{out[x]=v[idx[r]*32u+c-64u];}
}`;
}
// Autoregressive decoder input [L*K, 512] for one decoding order:
//   [v_i, mask_i * e_ik, bw * s_j, bw * v_j + fw * v_enc_j]
//   bw = mask_i * [rank_j < rank_i], fw = mask_i * (1 - [rank_j < rank_i])
// The masks are evaluated from the ranks in place; no mask or masked copy of
// the sequence / encoder tensors is materialized.
// Bindings: v, e, idx, s, venc, rank, mask, out.
export function arDecodeConcatShader(L, K) {
  return `${storage([["v", "vec4<f32>"], ["e", "vec4<f32>"], ["idx", "u32"], ["s", "vec4<f32>"], ["venc", "vec4<f32>"], ["rank", "i32"], ["mask"], ["out", "vec4<f32>", true]])}
@compute @workgroup_size(64) fn main(${ID}){
 let x=id.x;if(x>=${L * K * 128}u){return;}let r=x/128u;let c=x%128u;let part=c/32u;let cc=c%32u;
 let i=r/${K}u;let j=idx[r];let m=mask[i];
 if(part==0u){out[x]=v[i*32u+cc];return;}
 if(part==1u){out[x]=e[r*32u+cc]*m;return;}
 let bw=select(0.0,m,rank[j]<rank[i]);let fw=m-bw;
 if(part==2u){out[x]=s[j*32u+cc]*bw;return;}
 out[x]=v[j*32u+cc]*bw+venc[j*32u+cc]*fw;
}`;
}
// out[i] = sum_k m_ik * x[i, k] / 30 with m_ik = mask_i * mask_j in the encoder
// and 1 in the decoder. Bindings: x, [idx, mask if encoder], out.
export function reduceShader(L, K, encoder) {
  return `${binds(["x"], encoder && ["idx", "u32"], encoder && ["mask"], ["out", "f32", true])}
${exact}${divide}
const scale=30.0;
@compute @workgroup_size(64) fn main(${ID}){
 let x0=id.x;if(x0>=${L * 128}u){return;}let i=x0/128u;let c=x0%128u;var s=0.0;var e=0.0;
 for(var k=0u;k<${K}u;k++){
  let r=i*${K}u+k;let t=two_sum(s,x[r*128u+c]${encoder ? "*(mask[i]*mask[idx[r]])" : ""});s=t.x;e+=t.y;
 }
 let n=two_sum(s,e);let q=r1(n.x/scale);out[x0]=q+r1(fma(-q,scale,n.x)+n.y)/scale;
}`;
}
// h_S = W_s[S], one vec4 per invocation. Bindings: s, w, out.
export function embedShader() {
  return `${storage([["s", "u32"], ["w", "vec4<f32>"], ["out", "vec4<f32>", true]])}
@compute @workgroup_size(64) fn main(${ID}){
 let x=id.x;if(x>=arrayLength(&out)){return;}out[x]=w[s[x/32u]*32u+x%32u];
}`;
}
// log_softmax over the 21 tokens of every position. The sum of exponentials is
// a (hi, lo) pair and its logarithm one Newton step on the driver's log.
// Bindings: x, y.
export function logSoftmaxShader(L) {
  return `${binds(["x"], ["y", "f32", true])}
${exact}${expCode}
@compute @workgroup_size(64) fn main(${ID}){
 let r=id.x;if(r>=${L}u){return;}let o=r*21u;
 var m=x[o];for(var c=1u;c<21u;c++){m=max(m,x[o+c]);}
 var s=0.0;var e=0.0;
 for(var c=0u;c<21u;c++){let u=two_sum(x[o+c],-m);let v=exp2(u.x,u.y);let t=two_sum(s,v.x);s=t.x;e+=t.y+v.y;}
 let n=two_sum(s,e);let y0=r1(log(n.x));let g=exp2(-y0,0.0);
 let p=two_prod(n.x,g.x);let d=r1(p.x-1.0)+((p.y+n.x*g.y)+n.y*g.x);
 let l=two_sum(y0,d-0.5*d*d);
 for(var c=0u;c<21u;c++){let u=two_sum(x[o+c],-m);let v=two_sum(u.x,-l.x);y[o+c]=v.x+r1((v.y+u.y)-l.y);}
}`;
}
// dG = sum_i log_probs[i, S_i] over every position. Bindings: lp, s, out.
export function dgReduceShader(L) {
  return `${binds(["lp"], ["s", "u32"], ["out", "f32", true])}
${exact}
@compute @workgroup_size(1) fn main(${ID}){
 if(id.x>0u){return;}var a=0.0;var e=0.0;
 for(var i=0u;i<${L}u;i++){let t=two_sum(a,lp[i*21u+s[i]]);a=t.x;e+=t.y;}
 out[0]=a+e;
}`;
}
