// CPU reference for R3NFlowMatcher sampling (Euler, zero centre of mass), in nm.
//
// The state is carried in float32 and every upstream tensor operation is rounded with
// Math.fround, so a trajectory tracks PyTorch's instead of drifting in float64.
//
//   x1 = x + (1 - t) o                         prediction_to_x_clean, target 'v'
//   v  = (center(x1) - center(x)) / (1 - t)    xt_dot, kept in this literal form
//   vf: x <- center(x + v dt)
//   sc: s = (t v - x) / ((1 - t) scale_ref^2)
//       x <- center(x + (v + g s) dt + sqrt(2 g sc_scale_noise dt) eps)

import { getGt, getSchedule, numSteps } from '../idpfold2/schedule.js';
import { createRng } from '../util/rng.js';

const { fround } = Math;

/** x minus its mean over residues ([L, 3] in, new Float32Array out). */
export function center(x) {
  const L = x.length / 3;
  const out = new Float32Array(x.length);
  for (let a = 0; a < 3; a++) {
    let sum = 0;
    for (let i = 0; i < L; i++) sum += x[3 * i + a];
    const mean = fround(sum / L);
    for (let i = 0; i < L; i++) out[3 * i + a] = x[3 * i + a] - mean;
  }
  return out;
}

/** Centred Gaussian reference sample [L, 3] from the seeded generator. */
export function sampleReference(L, rng, scaleRef = 1) {
  const x = new Float32Array(3 * L);
  for (let i = 0; i < x.length; i++) x[i] = rng.normal() * scaleRef;
  return center(x);
}

/** xt_dot: (center(x1) - center(xt)) / (1 - t). */
export function xtDot(x1, xt, t) {
  const c1 = center(x1);
  const c0 = center(xt);
  const oneMinusT = fround(1 - t);
  const v = new Float32Array(xt.length);
  for (let i = 0; i < v.length; i++) v[i] = fround(c1[i] - c0[i]) / oneMinusT;
  return v;
}

/** From the network output o ('v' parameterization): the clean-sample estimate x1 and v. */
export function predictCleanAndV(o, xt, t) {
  const oneMinusT = fround(1 - t);
  const x1 = new Float32Array(xt.length);
  for (let i = 0; i < x1.length; i++) x1[i] = xt[i] + fround(oneMinusT * fround(o[i]));
  return { x1, v: xtDot(x1, xt, t) };
}

/**
 * simulation_step: one Euler update followed by re-centring.
 * mode 'vf' is deterministic. mode 'sc' needs { gt, scScaleNoise, scaleRef, rng }.
 */
export function simulationStep(xt, v, t, dt, mode = 'vf', sc = {}) {
  const next = new Float32Array(xt.length);
  if (mode === 'vf' || t > 1) {
    for (let i = 0; i < next.length; i++) next[i] = xt[i] + fround(v[i] * dt);
  } else if (mode === 'sc') {
    const { gt, scScaleNoise = 0, scaleRef = 1, rng } = sc;
    const denom = fround(fround(1 - t) * scaleRef ** 2);
    const std = fround(Math.sqrt(fround(2 * gt * scScaleNoise * dt)));
    for (let i = 0; i < next.length; i++) {
      const score = fround(fround(t * v[i]) - xt[i]) / denom;
      const eps = rng.normal(); // drawn even when std is 0, as upstream does
      const delta = fround(fround(fround(v[i] + fround(gt * fround(score))) * dt) + fround(std * eps));
      next[i] = xt[i] + delta;
    }
  } else {
    throw new Error(`simulationStep: invalid sampling mode '${mode}'`);
  }
  return center(next);
}

/**
 * The time grid for a run. The exported weights carry PyTorch's own 200-step 'log' (p = 2)
 * schedule; any other setting is computed in JS. Returns { ts, shipped }.
 */
export function resolveSchedule(model, { mode, p, nsteps }) {
  const cfg = model.config;
  const shipped = model.derived.ts;
  if (mode === 'log' && p === 2 && nsteps === shipped.length - 1 &&
      cfg.schedule.schedule_mode === 'log' && cfg.schedule.schedule_p === 2) {
    return { ts: shipped, shipped: true };
  }
  return { ts: getSchedule({ mode, nsteps, p }), shipped: false };
}

/**
 * One sampling step: evaluates the network at ts[step] and advances x.
 * Returns { t, dt, o, x1, v, xNext } (o in float64 as the network produced it).
 */
export function flowStep(model, ctx, x, step, run, taps = null) {
  const { ts, shipped } = run;
  const t = ts[step];
  const dt = fround(ts[step + 1] - t);
  const temb = model.timeEmbedding(t, shipped ? step : null);
  const o = model.forward(ctx, x, temb, { taps, pairBias: run.pairBias });
  const { x1, v } = predictCleanAndV(o, x, t);
  // The last few steps are always plain Euler.
  if (t > 0.99 || ((run.scheduleMode === 'cos_sch_v_snr' || run.scheduleMode === 'edm') && t > 0.985)) run.mode = 'vf';
  const xNext = simulationStep(x, v, t, dt, run.mode, {
    gt: run.gt[step], scScaleNoise: run.scScaleNoise, scaleRef: run.scaleRef, rng: run.rng,
  });
  return { t, dt, o, x1, v, xNext };
}

/**
 * Sets up a run from the model's shipped sampling config, with optional overrides:
 * { nsteps, dt, scheduleMode, scheduleP, samplingMode, scScaleNoise, gtMode, gtP, gtClampVal,
 *   scaleRef, seed, pairBias }.
 */
export function createRun(model, options = {}) {
  const cfg = model.config;
  const nsteps = options.nsteps ?? numSteps(options.dt ?? cfg.dt);
  const scheduleMode = options.scheduleMode ?? cfg.schedule.schedule_mode;
  const scheduleP = options.scheduleP ?? cfg.schedule.schedule_p;
  const { ts, shipped } = resolveSchedule(model, { mode: scheduleMode, p: scheduleP, nsteps });
  const gt = getGt(ts.subarray(0, nsteps), {
    mode: options.gtMode ?? cfg.sampling.gt_mode,
    p: options.gtP ?? cfg.sampling.gt_p,
    clampVal: options.gtClampVal ?? cfg.sampling.gt_clamp_val,
  });
  return {
    nsteps,
    ts,
    shipped,
    gt,
    scheduleMode,
    mode: options.samplingMode ?? cfg.sampling.sampling_mode,
    scScaleNoise: options.scScaleNoise ?? cfg.sampling.sc_scale_noise,
    scaleRef: options.scaleRef ?? 1,
    rng: createRng(options.seed ?? 0),
    pairBias: options.pairBias,
  };
}

/**
 * Full sampling loop.
 *
 * @param model    IdpFold2Reference
 * @param ctx      model.prepare(seq, plm)
 * @param options  createRun overrides, plus
 *                   x0         starting coordinates [L, 3] in nm (default: seeded Gaussian, centred)
 *                   startStep  first step to run (default 0), endStep one past the last (default nsteps)
 *                   onStep     called with (step, { t, dt, o, x1, v, xNext }) after every step
 * @returns { x, run } with x the final coordinates in nm (Float32Array [L, 3])
 */
export function sample(model, ctx, options = {}) {
  const run = createRun(model, options);
  let x = options.x0 ? Float32Array.from(options.x0) : sampleReference(ctx.L, run.rng, run.scaleRef);
  const end = options.endStep ?? run.nsteps;
  for (let step = options.startStep ?? 0; step < end; step++) {
    const result = flowStep(model, ctx, x, step, run);
    x = result.xNext;
    options.onStep?.(step, result);
  }
  return { x, run };
}
