// GPU-resident flow-matching sampler (Euler, zero centre of mass), in nm.
//
// The whole trajectory stays on the GPU: the coordinates, the step counter and the per-step
// tables live in buffers, so the loop only encodes dispatches. Steps are submitted a few at a
// time and the queue is drained between chunks, which bounds the work in flight and gives the
// page a chance to report progress. The coordinates are read back once, at the end.

import { Readback } from '../gpu/buffers.js';
import { createRun, sampleReference } from '../reference/flow-ref.js';

/** Steps encoded per submit. */
export const STEPS_PER_SUBMIT = 8;

/**
 * Full sampling loop.
 *
 * @param model    IdpFold2Gpu
 * @param ctx      model.prepare(seq, plm)
 * @param options  createRun overrides ({ nsteps, dt, scheduleMode, scheduleP, samplingMode,
 *                 scScaleNoise, gtMode, gtP, gtClampVal, scaleRef, seed }), plus
 *                   x0              starting coordinates [L, 3] in nm (default: seeded Gaussian, centred)
 *                   startStep       first step to run (default 0), endStep one past the last (default nsteps)
 *                   stepsPerSubmit  steps per queue submit (default 8)
 *                   onProgress      called with ({ step, nsteps }) after each chunk has executed
 * @returns { x, run, steps, nonFinite, ms } with x the final coordinates in nm (Float32Array
 *          [L, 3]) and nonFinite the number of NaN / Inf values the steps produced
 */
export async function sample(model, ctx, options = {}) {
  const { device } = model.gpu;
  const run = createRun(model, options);
  // x0 is drawn before the run is loaded, so stochastic noise follows it in the stream as on the CPU
  const x0 = options.x0 ? Float32Array.from(options.x0) : sampleReference(ctx.L, run.rng, run.scaleRef);
  model.loadRun(ctx, run);
  const start = options.startStep ?? 0;
  const end = options.endStep ?? run.nsteps;
  if (!(start >= 0 && start <= end && end <= run.nsteps)) throw new RangeError(`sample: steps ${start}..${end} outside the run`);
  const chunk = options.stepsPerSubmit ?? STEPS_PER_SUBMIT;
  model.setState(ctx, x0, start);

  const t0 = performance.now();
  for (let step = start; step < end;) {
    const count = Math.min(chunk, end - step);
    const encoder = device.createCommandEncoder();
    model.encodeSteps(ctx, encoder, count);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    step += count;
    options.onProgress?.({ step, nsteps: run.nsteps });
  }

  const readback = new Readback(model.gpu.buffers);
  const encoder = device.createCommandEncoder();
  model.copyState(ctx, encoder, readback);
  device.queue.submit([encoder.finish()]);
  const { x, state } = await readback.read();
  if (state[0] !== end) throw new Error(`sample: the GPU step counter is ${state[0]}, expected ${end}`);
  return { x: model.unpackCoords(ctx, x), run, steps: end - start, nonFinite: state[1], ms: performance.now() - t0 };
}
