/**
 * Pure-JS reference engine for AIMNet2 (wB97M-D3): energy, analytic forces, charges.
 *
 * This is a direct port of the dense NumPy reference (forward pass + hand-coded
 * reverse pass). Every network tensor and activation is stored in Float32Array, so
 * the arithmetic follows upstream's float32 model; dot products use float64
 * accumulators before being rounded back to float32. Per-atom energies, the
 * self-atomic energies (SAE), the long-range Coulomb sum and DFT-D3 are accumulated
 * in float64, because totals of -1e4..-1e5 eV cannot be summed in float32.
 *
 * Pipeline (N atoms, all ordered pairs i != j, d_ij = |r_j - r_i|, u_ij = (r_j - r_i) / d_ij):
 *   AEV       gs_ij[g] = exp(-eta (d - shift_g)^2) * (0.5 cos(pi d / rc) + 0.5),  d < rc = 5 A
 *             G_ij[g] = gs_ij[g] * (1, u_ij)
 *   ConvSV    T_i[a,g,:] = sum_j feat_j[a,g] G_ij[g,:];  out = [T[..,0],  sum_d (sum_g agh[a,g,h] T[a,g,1+d])^2]
 *   pass 0    MLP0([a, conv_a(a)])                     -> [q, f, delta a]
 *   pass 1    MLP1([a, conv_a(a), q, conv_q(q)])       -> GELU -> [delta q, f, delta a]
 *   pass 2    MLP2([a, conv_a(a), q, conv_q(q)])       -> GELU -> aim
 *   NSE       after passes 0 and 1: q <- q + f^2 / (sum f^2 + 1e-6) * (Q - sum q);  a <- a + delta a
 *   energy    sum_i MLP_E(aim_i) + sum_i SAE[Z_i] + KC sum_{i != j} (1 - fexp(d_ij)) q_i q_j / d_ij + D3(BJ)
 */
import { KC } from "./constants.js";
import { computeD3 } from "./d3.js";
import { ARCH, aggregateMembers, buildModel, dgelu, gelu, memberResult, normalizeInput, resolveMembers } from "./common.js";

const NG = ARCH.NSHIFTS;
const NH = ARCH.NCOMB;

// ---------------------------------------------------------------------------
// MLP
// ---------------------------------------------------------------------------

/** y[m] = b[m] + sum_k x[k] w[m, k]; float64 accumulation, result stored as float32. */
function affine(layer, x, xOff, z, zOff) {
  const { nin, nout, w, b } = layer;
  const n4 = nin - (nin % 4);
  for (let m = 0; m < nout; m++) {
    const row = m * nin;
    let s0 = 0.0;
    let s1 = 0.0;
    let s2 = 0.0;
    let s3 = 0.0;
    let k = 0;
    for (; k < n4; k += 4) {
      s0 += x[xOff + k] * w[row + k];
      s1 += x[xOff + k + 1] * w[row + k + 1];
      s2 += x[xOff + k + 2] * w[row + k + 2];
      s3 += x[xOff + k + 3] * w[row + k + 3];
    }
    for (; k < nin; k++) s0 += x[xOff + k] * w[row + k];
    z[zOff + m] = b[m] + (s0 + s1) + (s2 + s3);
  }
}

/**
 * Forward through an MLP for all atoms. Returns the output (N x nout_last) and the
 * pre-activations `zs[k]` (N x nout_k) needed by the reverse pass.
 */
function mlpForward(mlp, x, N) {
  const L = mlp.layers.length;
  const zs = [];
  let h = x;
  for (let k = 0; k < L; k++) {
    const layer = mlp.layers[k];
    const z = new Float32Array(N * layer.nout);
    for (let n = 0; n < N; n++) affine(layer, h, n * layer.nin, z, n * layer.nout);
    zs.push(z);
    if (k < L - 1 || mlp.finalAct) {
      const a = new Float32Array(z.length);
      for (let i = 0; i < z.length; i++) a[i] = gelu(z[i]);
      h = a;
    } else {
      h = z;
    }
  }
  return { out: h, zs };
}

/** Vector-Jacobian product of an MLP: g (N x nout_last) -> dE/d input (N x nin_0). */
function mlpBackward(mlp, g, zs, N) {
  const L = mlp.layers.length;
  for (let k = L - 1; k >= 0; k--) {
    const { nin, nout, w } = mlp.layers[k];
    const act = k < L - 1 || mlp.finalAct;
    const z = zs[k];
    const out = new Float32Array(N * nin);
    const acc = new Float64Array(nin);
    for (let n = 0; n < N; n++) {
      acc.fill(0.0);
      for (let m = 0; m < nout; m++) {
        let gm = g[n * nout + m];
        if (act) gm *= dgelu(z[n * nout + m]);
        if (gm === 0.0) continue;
        const row = m * nin;
        for (let kk = 0; kk < nin; kk++) acc[kk] += gm * w[row + kk];
      }
      out.set(acc, n * nin);
    }
    g = out;
  }
  return g;
}

// ---------------------------------------------------------------------------
// Pair geometry + radial AEV
// ---------------------------------------------------------------------------

function buildGeometry(model, N, x) {
  const { rc, eta, shifts } = model;
  const dist = new Float32Array(N * N); // all ordered pairs (Coulomb is not cut off)
  const unit = new Float32Array(N * N * 3);
  const start = new Int32Array(N + 1);
  const nbrJ = [];
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      if (i === j) continue;
      const dx = x[3 * j] - x[3 * i];
      const dy = x[3 * j + 1] - x[3 * i + 1];
      const dz = x[3 * j + 2] - x[3 * i + 2];
      const d = Math.fround(Math.sqrt(dx * dx + dy * dy + dz * dz));
      const p = i * N + j;
      dist[p] = d;
      unit[3 * p] = dx / d;
      unit[3 * p + 1] = dy / d;
      unit[3 * p + 2] = dz / d;
      if (d < rc) nbrJ.push(j);
    }
    start[i + 1] = nbrJ.length;
  }
  const P = nbrJ.length;
  const gs = new Float32Array(P * NG); // exp * fc
  const ex = new Float32Array(P * NG); // exp only (needed for d gs / d d)
  const pairD = new Float32Array(P);
  const pairU = new Float32Array(P * 3);
  for (let i = 0; i < N; i++) {
    for (let p = start[i]; p < start[i + 1]; p++) {
      const q = i * N + nbrJ[p];
      const d = dist[q];
      pairD[p] = d;
      pairU[3 * p] = unit[3 * q];
      pairU[3 * p + 1] = unit[3 * q + 1];
      pairU[3 * p + 2] = unit[3 * q + 2];
      const fc = Math.fround(0.5 * (Math.cos(Math.max(d, 1e-6) * (Math.PI / rc)) + 1.0));
      for (let g = 0; g < NG; g++) {
        const t = d - shifts[g];
        const e = Math.fround(Math.exp(-eta * t * t));
        ex[p * NG + g] = e;
        gs[p * NG + g] = e * fc;
      }
    }
  }
  return { N, P, dist, unit, start, nbrJ: Int32Array.from(nbrJ), gs, ex, pairD, pairU };
}

// ---------------------------------------------------------------------------
// ConvSV
// ---------------------------------------------------------------------------

/**
 * ConvSV forward. `feat` holds per-atom features at feat[j * featStride + featOff + a * 16 + g];
 * with `broadcast` (charge channel, A = 1) the single value feat[j * featStride + featOff] is
 * used for every g. Writes [scalar (A*16), vector (A*12)] to out[i * outStride + outOff + ...].
 */
function convForward(geo, feat, featStride, featOff, A, broadcast, agh, out, outStride, outOff) {
  const { N, start, nbrJ, gs, pairU } = geo;
  const T = new Float32Array(N * A * NG * 4);
  const V = new Float32Array(N * A * NH * 3);
  const acc = new Float64Array(A * NG * 4);
  const nS = A * NG;
  for (let i = 0; i < N; i++) {
    acc.fill(0.0);
    for (let p = start[i]; p < start[i + 1]; p++) {
      const fj = nbrJ[p] * featStride + featOff;
      const ux = pairU[3 * p];
      const uy = pairU[3 * p + 1];
      const uz = pairU[3 * p + 2];
      for (let g = 0; g < NG; g++) {
        const g0 = gs[p * NG + g];
        const gx = g0 * ux;
        const gy = g0 * uy;
        const gz = g0 * uz;
        for (let a = 0; a < A; a++) {
          const f = broadcast ? feat[fj] : feat[fj + a * NG + g];
          const o = (a * NG + g) * 4;
          acc[o] += f * g0;
          acc[o + 1] += f * gx;
          acc[o + 2] += f * gy;
          acc[o + 3] += f * gz;
        }
      }
    }
    const tBase = i * A * NG * 4;
    T.set(acc, tBase);
    const oBase = i * outStride + outOff;
    for (let s = 0; s < nS; s++) out[oBase + s] = T[tBase + 4 * s];
    for (let a = 0; a < A; a++) {
      for (let h = 0; h < NH; h++) {
        let v0 = 0.0;
        let v1 = 0.0;
        let v2 = 0.0;
        for (let g = 0; g < NG; g++) {
          const w = agh[(a * NG + g) * NH + h];
          const t = tBase + (a * NG + g) * 4;
          v0 += w * T[t + 1];
          v1 += w * T[t + 2];
          v2 += w * T[t + 3];
        }
        const vBase = (i * A * NH + a * NH + h) * 3;
        V[vBase] = v0;
        V[vBase + 1] = v1;
        V[vBase + 2] = v2;
        const f0 = V[vBase];
        const f1 = V[vBase + 1];
        const f2 = V[vBase + 2];
        out[oBase + nS + a * NH + h] = f0 * f0 + f1 * f1 + f2 * f2;
      }
    }
  }
  return { V };
}

/**
 * ConvSV reverse. `gOut` holds dE/d out at gOut[i * gStride + gOff + ...]. Accumulates
 * dE/dG into dG (P x 16 x 4) and, when `dFeat` is given, dE/d feat into
 * dFeat[j * A * 16 + a * 16 + g] (broadcast: dFeat[j], summed over g).
 */
function convBackward(geo, V, feat, featStride, featOff, A, broadcast, agh, gOut, gStride, gOff, dG, dFeat) {
  const { N, start, nbrJ, gs, pairU } = geo;
  const nS = A * NG;
  const dT = new Float64Array(A * NG * 4);
  const dv = new Float64Array(A * NH * 3);
  for (let i = 0; i < N; i++) {
    const gBase = i * gStride + gOff;
    for (let a = 0; a < A; a++) {
      for (let h = 0; h < NH; h++) {
        const gv = 2.0 * gOut[gBase + nS + a * NH + h];
        const vBase = (i * A * NH + a * NH + h) * 3;
        const o = (a * NH + h) * 3;
        dv[o] = gv * V[vBase];
        dv[o + 1] = gv * V[vBase + 1];
        dv[o + 2] = gv * V[vBase + 2];
      }
      for (let g = 0; g < NG; g++) {
        let t1 = 0.0;
        let t2 = 0.0;
        let t3 = 0.0;
        for (let h = 0; h < NH; h++) {
          const w = agh[(a * NG + g) * NH + h];
          const o = (a * NH + h) * 3;
          t1 += w * dv[o];
          t2 += w * dv[o + 1];
          t3 += w * dv[o + 2];
        }
        const o = (a * NG + g) * 4;
        dT[o] = gOut[gBase + a * NG + g];
        dT[o + 1] = t1;
        dT[o + 2] = t2;
        dT[o + 3] = t3;
      }
    }
    for (let p = start[i]; p < start[i + 1]; p++) {
      const j = nbrJ[p];
      const fj = j * featStride + featOff;
      const ux = pairU[3 * p];
      const uy = pairU[3 * p + 1];
      const uz = pairU[3 * p + 2];
      for (let g = 0; g < NG; g++) {
        const g0 = gs[p * NG + g];
        let s0 = 0.0;
        let s1 = 0.0;
        let s2 = 0.0;
        let s3 = 0.0;
        for (let a = 0; a < A; a++) {
          const f = broadcast ? feat[fj] : feat[fj + a * NG + g];
          const o = (a * NG + g) * 4;
          s0 += dT[o] * f;
          s1 += dT[o + 1] * f;
          s2 += dT[o + 2] * f;
          s3 += dT[o + 3] * f;
          if (dFeat) {
            const df = g0 * (dT[o] + dT[o + 1] * ux + dT[o + 2] * uy + dT[o + 3] * uz);
            if (broadcast) dFeat[j] += df;
            else dFeat[j * nS + a * NG + g] += df;
          }
        }
        const q = (p * NG + g) * 4;
        dG[q] += s0;
        dG[q + 1] += s1;
        dG[q + 2] += s2;
        dG[q + 3] += s3;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// One ensemble member: forward + reverse
// ---------------------------------------------------------------------------

/** NSE charge equilibration: q = qu + f / F * (Q - sum qu), f = fr^2, F = sum f + 1e-6. */
function nseForward(N, qu, fr, Q) {
  const f = new Float32Array(N);
  let fsum = 0.0;
  let qsum = 0.0;
  for (let n = 0; n < N; n++) {
    f[n] = fr[n] * fr[n];
    fsum += f[n];
    qsum += qu[n];
  }
  const F = Math.fround(fsum + 1e-6);
  const dQ = Math.fround(Q - qsum);
  const q = new Float32Array(N);
  for (let n = 0; n < N; n++) q[n] = qu[n] + (f[n] / F) * dQ;
  return { q, f, F, dQ };
}

/** Reverse of nseForward: returns dE/d qu and dE/d fr given dE/d q. */
function nseBackward(N, gq, nse, fr) {
  const { f, F, dQ } = nse;
  let s = 0.0;
  for (let n = 0; n < N; n++) s += gq[n] * f[n];
  s /= F;
  const gQu = new Float64Array(N);
  const gFr = new Float64Array(N);
  for (let n = 0; n < N; n++) {
    gQu[n] = gq[n] - s;
    gFr[n] = 2.0 * fr[n] * ((gq[n] - s) * dQ) / F;
  }
  return { gQu, gFr };
}

function column(arr, N, stride, off) {
  const out = new Float32Array(N);
  for (let n = 0; n < N; n++) out[n] = arr[n * stride + off];
  return out;
}

/**
 * Network + long-range Coulomb for one member.
 * @returns {{ eNN: number, eCoul: number, charges: Float64Array, gradient: Float64Array|null }}
 *   energies in eV (float64 sums of float32 per-atom terms), gradient dE/dx in eV/angstrom.
 */
function evaluateMember(model, N, numbers, x, Q, wantForces) {
  const { IN0, IN1, AFV, OUT01, CONV_A } = ARCH;
  const QCOL = AFV + CONV_A; // 704: charge column of the pass-1/2 inputs
  const geo = buildGeometry(model, N, x);

  // ---- pass 0 ----
  const in0 = new Float32Array(N * IN0);
  for (let n = 0; n < N; n++) in0.set(model.afv.subarray(numbers[n] * AFV, (numbers[n] + 1) * AFV), n * IN0);
  const ca0 = convForward(geo, in0, IN0, 0, 16, false, model.aghA, in0, IN0, AFV);
  const m0 = mlpForward(model.mlps[0], in0, N);
  const fr0 = column(m0.out, N, OUT01, 1);
  const nse0 = nseForward(N, column(m0.out, N, OUT01, 0), fr0, Q);

  // ---- pass 1 ----
  const in1 = new Float32Array(N * IN1);
  for (let n = 0; n < N; n++) {
    for (let k = 0; k < AFV; k++) in1[n * IN1 + k] = in0[n * IN0 + k] + m0.out[n * OUT01 + 2 + k];
    in1[n * IN1 + QCOL] = nse0.q[n];
  }
  const ca1 = convForward(geo, in1, IN1, 0, 16, false, model.aghA, in1, IN1, AFV);
  const cq1 = convForward(geo, in1, IN1, QCOL, 1, true, model.aghQ, in1, IN1, QCOL + 1);
  const m1 = mlpForward(model.mlps[1], in1, N);
  const fr1 = column(m1.out, N, OUT01, 1);
  const qu1 = new Float32Array(N);
  for (let n = 0; n < N; n++) qu1[n] = nse0.q[n] + m1.out[n * OUT01];
  const nse1 = nseForward(N, qu1, fr1, Q);

  // ---- pass 2 ----
  const in2 = new Float32Array(N * IN1);
  for (let n = 0; n < N; n++) {
    for (let k = 0; k < AFV; k++) in2[n * IN1 + k] = in1[n * IN1 + k] + m1.out[n * OUT01 + 2 + k];
    in2[n * IN1 + QCOL] = nse1.q[n];
  }
  const ca2 = convForward(geo, in2, IN1, 0, 16, false, model.aghA, in2, IN1, AFV);
  const cq2 = convForward(geo, in2, IN1, QCOL, 1, true, model.aghQ, in2, IN1, QCOL + 1);
  const m2 = mlpForward(model.mlps[2], in2, N);
  const me = mlpForward(model.emlp, m2.out, N);

  let eNN = 0.0;
  for (let n = 0; n < N; n++) eNN += me.out[n];

  // ---- long-range Coulomb: KC * sum_{i != j} (1 - fexp(d)) q_i q_j / d ----
  const q2 = nse1.q;
  const rcCoul = model.rcCoul;
  const XMAX = 1.0 - 1e-6;
  let coul = 0.0;
  const gq2 = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    let wq = 0.0;
    for (let j = 0; j < N; j++) {
      if (i === j) continue;
      const d = geo.dist[i * N + j];
      const xr = Math.min(d / rcCoul, XMAX);
      const fexp = Math.exp(1.0 - 1.0 / (1.0 - xr * xr));
      wq += ((1.0 - fexp) / d) * q2[j];
    }
    coul += wq * q2[i];
    gq2[i] = 2.0 * KC * wq;
  }
  const eCoul = KC * coul;
  const charges = Float64Array.from(q2);
  if (!wantForces) return { eNN, eCoul, charges, gradient: null };

  // ================= reverse pass =================
  const dG = new Float32Array(geo.P * NG * 4);
  const ones = new Float32Array(N).fill(1.0);
  const gAim = mlpBackward(model.emlp, ones, me.zs, N);

  // pass 2
  const gIn2 = mlpBackward(model.mlps[2], gAim, m2.zs, N);
  const ga = new Float64Array(N * AFV); // dE/d a, carried down the passes
  const gq = new Float64Array(N); // dE/d q
  convBackward(geo, ca2.V, in2, IN1, 0, 16, false, model.aghA, gIn2, IN1, AFV, dG, ga);
  convBackward(geo, cq2.V, in2, IN1, QCOL, 1, true, model.aghQ, gIn2, IN1, QCOL + 1, dG, gq);
  for (let n = 0; n < N; n++) {
    for (let k = 0; k < AFV; k++) ga[n * AFV + k] += gIn2[n * IN1 + k];
    gq[n] += gq2[n] + gIn2[n * IN1 + QCOL];
  }

  // charge update 1 (delta-q form: qu1 = q1 + out1[0]) and MLP 1
  const b1 = nseBackward(N, gq, nse1, fr1);
  const gOut1 = new Float32Array(N * OUT01);
  for (let n = 0; n < N; n++) {
    gOut1[n * OUT01] = b1.gQu[n];
    gOut1[n * OUT01 + 1] = b1.gFr[n];
    for (let k = 0; k < AFV; k++) gOut1[n * OUT01 + 2 + k] = ga[n * AFV + k];
  }
  const gIn1 = mlpBackward(model.mlps[1], gOut1, m1.zs, N);
  gq.set(b1.gQu);
  convBackward(geo, ca1.V, in1, IN1, 0, 16, false, model.aghA, gIn1, IN1, AFV, dG, ga);
  convBackward(geo, cq1.V, in1, IN1, QCOL, 1, true, model.aghQ, gIn1, IN1, QCOL + 1, dG, gq);
  for (let n = 0; n < N; n++) {
    for (let k = 0; k < AFV; k++) ga[n * AFV + k] += gIn1[n * IN1 + k];
    gq[n] += gIn1[n * IN1 + QCOL];
  }

  // charge update 0 and MLP 0 (the embedding a0 does not depend on coordinates)
  const b0 = nseBackward(N, gq, nse0, fr0);
  const gOut0 = new Float32Array(N * OUT01);
  for (let n = 0; n < N; n++) {
    gOut0[n * OUT01] = b0.gQu[n];
    gOut0[n * OUT01 + 1] = b0.gFr[n];
    for (let k = 0; k < AFV; k++) gOut0[n * OUT01 + 2 + k] = ga[n * AFV + k];
  }
  const gIn0 = mlpBackward(model.mlps[0], gOut0, m0.zs, N);
  convBackward(geo, ca0.V, in0, IN0, 0, 16, false, model.aghA, gIn0, IN0, AFV, dG, null);

  // ---- geometry: G -> (d, u) -> x ----
  const gx = new Float64Array(3 * N);
  const { rc, eta, shifts } = model;
  const scatter = (i, j, gd, ux, uy, uz, dux, duy, duz, d) => {
    // dE/d r_ij = gd * u + (du - (du . u) u) / d, with r_ij = x_j - x_i
    const dot = dux * ux + duy * uy + duz * uz;
    const rx = gd * ux + (dux - dot * ux) / d;
    const ry = gd * uy + (duy - dot * uy) / d;
    const rz = gd * uz + (duz - dot * uz) / d;
    gx[3 * j] += rx;
    gx[3 * j + 1] += ry;
    gx[3 * j + 2] += rz;
    gx[3 * i] -= rx;
    gx[3 * i + 1] -= ry;
    gx[3 * i + 2] -= rz;
  };
  for (let i = 0; i < N; i++) {
    for (let p = geo.start[i]; p < geo.start[i + 1]; p++) {
      const d = geo.pairD[p];
      const ux = geo.pairU[3 * p];
      const uy = geo.pairU[3 * p + 1];
      const uz = geo.pairU[3 * p + 2];
      const dfc = -0.5 * Math.sin(d * (Math.PI / rc)) * (Math.PI / rc);
      let gd = 0.0;
      let dux = 0.0;
      let duy = 0.0;
      let duz = 0.0;
      for (let g = 0; g < NG; g++) {
        const o = (p * NG + g) * 4;
        const g0 = geo.gs[p * NG + g];
        const dgs = dG[o] + dG[o + 1] * ux + dG[o + 2] * uy + dG[o + 3] * uz;
        gd += dgs * (g0 * (-2.0 * eta * (d - shifts[g])) + geo.ex[p * NG + g] * dfc);
        dux += dG[o + 1] * g0;
        duy += dG[o + 2] * g0;
        duz += dG[o + 3] * g0;
      }
      scatter(i, geo.nbrJ[p], gd, ux, uy, uz, dux, duy, duz, d);
    }
    for (let j = 0; j < N; j++) {
      if (i === j) continue;
      const p = i * N + j;
      const d = geo.dist[p];
      const xr = Math.min(d / rcCoul, XMAX);
      const om = 1.0 - xr * xr;
      const fexp = Math.exp(1.0 - 1.0 / om);
      const dfexp = xr < XMAX ? (fexp * ((-2.0 * xr) / (om * om))) / rcCoul : 0.0;
      const gd = KC * q2[i] * q2[j] * (-dfexp / d - (1.0 - fexp) / (d * d));
      scatter(i, j, gd, geo.unit[3 * p], geo.unit[3 * p + 1], geo.unit[3 * p + 2], 0.0, 0.0, 0.0, d);
    }
  }
  return { eNN, eCoul, charges, gradient: gx };
}

// ---------------------------------------------------------------------------
// Public engine
// ---------------------------------------------------------------------------

/**
 * Create the pure-JS AIMNet2 engine.
 *
 * @param {object} weights result of `loadWeights`
 * @returns {object} engine with `evaluate`, `evaluateSync`, `energy`, `energyForces`, `destroy`, `memoryUsage`
 */
export function createAimnet2CPU(weights) {
  if (!weights || !weights.members || weights.members.size === 0) throw new Error("createAimnet2CPU: no member weights loaded");
  const models = new Map();
  for (const [index, member] of weights.members) models.set(index, buildModel(member));
  const implemented = weights.implementedSpecies;
  let destroyed = false;

  /**
   * Synchronous evaluation.
   *
   * @param {object} input
   * @param {ArrayLike<number>} input.numbers atomic numbers (explicit hydrogens required)
   * @param {ArrayLike<number>|number[][]} input.coords angstrom, flat (3N) or N x 3
   * @param {number} [input.charge=0] total molecular charge
   * @param {boolean} [input.forces=true] also compute forces (-dE/dR)
   * @param {boolean} [input.ensemble=false] use every ensemble member
   * @param {number[]|null} [input.members=null] explicit member list (overrides `ensemble`)
   * @param {boolean} [input.withD3=true] include DFT-D3(BJ)
   * @returns {object} `{ energy, energyNoSae, energyStd, forces, forcesStd, charges, chargesStd,
   *   components: { nn, sae, coulombLr, d3 }, membersUsed, perMember }` -- eV, eV/angstrom, e;
   *   arrays are flat Float64Array; std fields are population std (ddof=0) or null for one member.
   */
  function evaluateSync(input = {}) {
    if (destroyed) throw new Error("AIMNet2 CPU engine was destroyed");
    const { forces = true, ensemble = false, members = null, withD3 = true } = input;
    const { N, numbers, coords, charge } = normalizeInput(input, implemented);
    const used = resolveMembers(weights, { ensemble, members });
    const x32 = Float32Array.from(coords); // the network sees float32 coordinates, like upstream
    const d3 = withD3 ? computeD3({ numbers, coords, table: weights.d3, params: weights.d3Params, forces }) : null;
    const perMember = used.map((m) => {
      const model = models.get(m);
      const r = evaluateMember(model, N, numbers, x32, Math.fround(charge), forces);
      let sae = 0.0;
      for (let n = 0; n < N; n++) sae += model.sae[numbers[n]];
      let f = null;
      if (forces) {
        f = new Float64Array(3 * N);
        for (let k = 0; k < 3 * N; k++) f[k] = -r.gradient[k] + (d3 ? d3.forces[k] : 0.0);
      }
      return memberResult(m, { nn: r.eNN, sae, coulombLr: r.eCoul, d3: d3 ? d3.energy : 0.0 }, r.charges, f);
    });
    return aggregateMembers(perMember, N, forces);
  }

  const evaluate = async (input) => evaluateSync(input);
  return {
    backend: "cpu",
    implementedSpecies: [...implemented],
    evaluate,
    evaluateSync,
    /** Energy only (no reverse pass). */
    energy: (input) => evaluate({ ...input, forces: false }),
    /** Energy + forces. */
    energyForces: (input) => evaluate({ ...input, forces: true }),
    memoryUsage: () => ({
      weightBytes: [...weights.members.values()].reduce((s, m) => s + m.buffer.byteLength, 0),
      gpuBytes: 0,
    }),
    destroy: () => {
      destroyed = true;
      models.clear();
    },
  };
}
