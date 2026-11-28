// Queue pacing for RFD4-Proteina's WebGPU engines, installed on the upstream engine instances from the worker.
//
// `Rfd4pEngine.run` / `runAndRead` (static/vendor/rfd4-proteina/webgpu/rfd4p/engine.js) record one command buffer per
// program (two trunk layers) but hand a whole trunk step — every recycle, 2.8 s to 13.6 s at n=280 by upstream's own
// note — to ONE `queue.submit`. While it runs, macOS gives WindowServer no GPU time and the desktop freezes. The vendor
// tree is re-synced verbatim from upstream on every build (tools/sync-upstream.mjs), so the fix lives here: the same
// recorded dispatches are replayed in the same order, cut into submissions of about SUBMISSION_MS each, with about
// QUEUED_WORK_MS of work queued — LocalFold's rule (vendor/localfold-*/webgpu/runtime/queue-pacing.js). LocalFold's
// QueuePacer learns the cuts from a stack of identical blocks, which an RFD4 step is not, so here each
// (pipeline, grid) is timed once, alone on an idle queue, and submissions are filled by summing those times.
//
// A new length changes every grid, so step 0 used to send each dispatch alone behind two fences. A pipeline already
// timed at another grid now seeds the new grid's cost from a work model (`seededCost`): small seeded dispatches are
// packed straight away, and only the ones big enough to matter to SUBMISSION_MS are still timed alone. A dispatch is
// the smallest unit that can be submitted, so one that is longer than SUBMISSION_MS by itself still goes alone and
// overruns: upstream's `triProjG` does above about n = 200.
//
// A trunk step that upstream does not read back (`trunk.forward` with `simBuf` and `readback: false`, the fixed-step
// GPU loop without `onStep`) reaches `engine.run`, which cannot wait. `installRfd4QueuePacing` holds that step's
// programs until `forward` returns and then submits them paced, so a whole trajectory is never queued at once, and
// reports each step through `setRfd4TrunkStepListener` when the GPU finishes it — progress without a per-step map.

import type { Rfd4GeneratorLike } from './lifecycle';

/** The longest a submission should run: Windows reset its driver at 35 ms in LocalFold's measurements, never at 26. */
export const SUBMISSION_MS = 15;
/** About a second queued: Stop and closing the tab wait for whatever is already committed. */
export const QUEUED_WORK_MS = 1000;

const PACED = Symbol.for('pds.rfd4.queuePaced');
const HELD = Symbol.for('pds.rfd4.heldPrograms');
const STEP_LISTENER = Symbol.for('pds.rfd4.trunkStepListener');

/** A seeded dispatch at least this long is timed alone instead of packed: its error would decide a submission's length. */
export const SEED_TRUST_MS = SUBMISSION_MS / 2;

/** One recorded dispatch, as `Rfd4pEngine.step` returns it. */
export interface Rfd4Dispatch {
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
  x: number;
  y?: number;
}

/** A recorded program (`Rfd4pEngine.program`): its flat dispatches, and the replay upstream encodes them with. */
export interface Rfd4Program {
  steps?: Rfd4Dispatch[];
  run(pass: GPUComputePassEncoder): void;
}

export type Rfd4Programs = Rfd4Program | readonly Rfd4Programs[];

type Piece = Rfd4Dispatch | Rfd4Program;

interface Rfd4EngineLike {
  device: GPUDevice;
  run(...programs: Rfd4Programs[]): void;
  runAndRead(
    programs: Rfd4Programs,
    buffer: GPUBuffer,
    floats?: number,
    offsetFloats?: number,
    Type?: unknown,
  ): Promise<unknown>;
  write?(...args: unknown[]): unknown;
  read?(...args: unknown[]): unknown;
  [PACED]?: true;
  /** Programs `run` was given while a deferred trunk step is open; null when `run` submits at once. */
  [HELD]?: Rfd4Programs[] | null;
}

function isDispatch(piece: Piece): piece is Rfd4Dispatch {
  return (piece as Rfd4Dispatch).pipeline !== undefined;
}

/** Programs flattened to dispatches, in order; a program without `steps` stays whole. */
function piecesOf(programs: Rfd4Programs, out: Piece[] = []): Piece[] {
  if (Array.isArray(programs)) {
    for (const p of programs as readonly Rfd4Programs[]) piecesOf(p, out);
  } else {
    const p = programs as Rfd4Program;
    if (Array.isArray(p.steps)) out.push(...p.steps);
    else out.push(p);
  }
  return out;
}

const gridKey = (d: Rfd4Dispatch) => `${d.x},${d.y ?? 1}`;
const groupsOf = (d: Rfd4Dispatch) => Math.max(1, d.x * (d.y ?? 1));

/**
 * The cost of a grid `ratio` times the workgroups of one measured at `ms`. RFD4's kernels do between O(1) work per
 * workgroup (maps, GEMMs: time ∝ workgroups) and O(n) per workgroup on an n² grid (triangle and attention sums:
 * time ∝ workgroups^1.5). The estimate takes whichever is larger, so it errs toward shorter submissions.
 */
export function seededCost(ms: number, ratio: number): number {
  return ms * (ratio >= 1 ? ratio ** 1.5 : ratio);
}

interface GridCost {
  groups: number;
  ms: number;
}

/** One submission being filled. */
class Submission {
  private encoder: GPUCommandEncoder | null = null;
  private pass: GPUComputePassEncoder | null = null;
  private ms = 0;

  constructor(private readonly device: GPUDevice) {}

  fits(ms: number): boolean {
    return this.pass === null || this.ms + ms <= SUBMISSION_MS;
  }

  add(piece: Piece, ms: number): void {
    if (!this.pass) {
      this.encoder = this.device.createCommandEncoder({ label: 'rfd4p' });
      this.pass = this.encoder.beginComputePass({ label: 'rfd4p' });
    }
    if (isDispatch(piece)) {
      this.pass.setPipeline(piece.pipeline);
      this.pass.setBindGroup(0, piece.bindGroup);
      this.pass.dispatchWorkgroups(piece.x, piece.y);
    } else {
      piece.run(this.pass);
    }
    this.ms += ms;
  }

  /** Submits what is open and returns its expected time, or null when nothing was open. */
  flush(): number | null {
    if (!this.pass || !this.encoder) return null;
    this.pass.end();
    this.device.queue.submit([this.encoder.finish()]);
    const ms = this.ms;
    this.encoder = null;
    this.pass = null;
    this.ms = 0;
    return ms;
  }
}

/** How long the page takes to hear a fence on an idle queue, which a timed dispatch's fence also includes. */
async function idleFenceMs(device: GPUDevice): Promise<number> {
  let best = Infinity;
  for (let i = 0; i < 3; i++) {
    const t0 = performance.now();
    await device.queue.onSubmittedWorkDone();
    best = Math.min(best, performance.now() - t0);
  }
  return best;
}

export class Rfd4QueuePacer {
  /** Measured ms per pipeline and grid. Pipelines outlive `releaseActivations`, so a length is timed once per worker. */
  private readonly costs = new WeakMap<GPUComputePipeline, Map<string, GridCost>>();
  private fenceMs: number | undefined;
  private inflight: Array<{ done: Promise<unknown>; ms: number }> = [];
  private queuedMs = 0;
  private lastFence: Promise<unknown> | null = null;

  constructor(readonly device: GPUDevice) {}

  /** The measured cost of `piece`, if this exact (pipeline, grid) was timed. */
  costOf(piece: Piece): number | undefined {
    return isDispatch(piece) ? this.costs.get(piece.pipeline)?.get(gridKey(piece))?.ms : undefined;
  }

  /**
   * A cost for a (pipeline, grid) not timed yet, seeded from the same pipeline's nearest measured grid. Undefined
   * when the pipeline was never timed. Seeds are not stored, so one estimate never feeds another.
   */
  seedOf(piece: Piece): number | undefined {
    if (!isDispatch(piece)) return undefined;
    const grids = this.costs.get(piece.pipeline);
    if (!grids?.size) return undefined;
    const groups = groupsOf(piece);
    let nearest: GridCost | undefined;
    let distance = Infinity;
    for (const grid of grids.values()) {
      const d = Math.abs(Math.log(groups / grid.groups));
      if (d < distance) {
        distance = d;
        nearest = grid;
      }
    }
    return nearest ? seededCost(nearest.ms, groups / nearest.groups) : undefined;
  }

  /**
   * Submits `programs` in order, cut by what is known or seeded (anything else goes alone), without waiting: for
   * upstream's synchronous `run`, whose caller goes on to write buffers the queue must see after this work.
   */
  submitNow(programs: Rfd4Programs): void {
    const sub = new Submission(this.device);
    for (const piece of piecesOf(programs)) {
      const ms = this.costOf(piece) ?? this.seedOf(piece) ?? SUBMISSION_MS;
      if (!sub.fits(ms)) sub.flush();
      sub.add(piece, ms);
    }
    sub.flush();
  }

  /**
   * Submits `programs` in order, keeping about QUEUED_WORK_MS queued. A dispatch not seen before is timed alone,
   * unless its pipeline seeds a cost under SEED_TRUST_MS for it: then it is packed at that cost.
   */
  async submitPaced(programs: Rfd4Programs): Promise<void> {
    const sub = new Submission(this.device);
    for (const piece of piecesOf(programs)) {
      let known = this.costOf(piece);
      if (known === undefined && isDispatch(piece)) {
        const seed = this.seedOf(piece);
        if (seed === undefined || seed >= SEED_TRUST_MS) {
          this.queued(sub.flush());
          await this.time(piece);
          continue;
        }
        known = seed;
      }
      const ms = known ?? SUBMISSION_MS;
      if (!sub.fits(ms)) {
        this.queued(sub.flush());
        await this.room();
      }
      sub.add(piece, ms);
    }
    this.queued(sub.flush());
  }

  /** Everything submitted so far has finished (a readback returned). */
  settled(): void {
    this.inflight = [];
    this.queuedMs = 0;
    this.lastFence = null;
  }

  /** Resolves when everything submitted through `submitPaced` so far has run. Never rejects. */
  whenDone(): Promise<void> {
    return Promise.resolve(this.lastFence).then(
      () => {},
      () => {},
    );
  }

  private queued(ms: number | null): void {
    if (ms === null) return;
    const done = this.device.queue.onSubmittedWorkDone();
    done.catch(() => {});
    this.lastFence = done;
    this.inflight.push({ done, ms });
    this.queuedMs += ms;
  }

  private async room(): Promise<void> {
    while (this.inflight.length > 1 && this.queuedMs > QUEUED_WORK_MS) {
      const oldest = this.inflight.shift()!;
      this.queuedMs -= oldest.ms;
      await oldest.done;
    }
  }

  /** Runs `piece` alone on an idle queue and records how long it took. */
  private async time(piece: Rfd4Dispatch): Promise<void> {
    await this.device.queue.onSubmittedWorkDone();
    this.settled();
    this.fenceMs ??= await idleFenceMs(this.device);
    const sub = new Submission(this.device);
    const t0 = performance.now();
    sub.add(piece, 0);
    sub.flush();
    await this.device.queue.onSubmittedWorkDone();
    const ms = Math.max(performance.now() - t0 - this.fenceMs, 0);
    let grids = this.costs.get(piece.pipeline);
    if (!grids) this.costs.set(piece.pipeline, (grids = new Map()));
    grids.set(gridKey(piece), { groups: groupsOf(piece), ms });
  }
}

const pacers = new WeakMap<GPUDevice, Rfd4QueuePacer>();

function pacerFor(device: GPUDevice): Rfd4QueuePacer {
  let pacer = pacers.get(device);
  if (!pacer) pacers.set(device, (pacer = new Rfd4QueuePacer(device)));
  return pacer;
}

function isEngine(engine: unknown): engine is Rfd4EngineLike {
  const e = engine as Partial<Rfd4EngineLike> | null | undefined;
  return Boolean(e?.device) && typeof e?.run === 'function' && typeof e?.runAndRead === 'function';
}

/** Routes one engine's `run` / `runAndRead` through the device's pacer. Upstream's readback is kept: it gets no programs. */
export function paceRfd4Engine(engine: unknown): void {
  if (!isEngine(engine) || engine[PACED]) return;
  const pacer = pacerFor(engine.device);
  const runAndRead = engine.runAndRead;
  // Held programs must reach the queue before anything upstream queues after its `run`: submit them unpaced.
  const releaseHeld = () => {
    const held = engine[HELD];
    if (!held?.length) return;
    engine[HELD] = [];
    pacer.submitNow(held);
  };
  engine.run = (...programs: Rfd4Programs[]) => {
    const held = engine[HELD];
    if (held) held.push(programs);
    else pacer.submitNow(programs);
  };
  for (const name of ['write', 'read'] as const) {
    const original = engine[name];
    if (typeof original !== 'function') continue;
    engine[name] = function (this: unknown, ...args: unknown[]) {
      releaseHeld();
      return original.apply(this, args);
    };
  }
  engine.runAndRead = async (programs, buffer, floats, offsetFloats, Type) => {
    releaseHeld();
    await pacer.submitPaced(programs);
    try {
      return await runAndRead.call(engine, [], buffer, floats, offsetFloats, Type);
    } finally {
      pacer.settled();
    }
  };
  engine[PACED] = true;
}

/** Called with the 0-based index of each trunk step since the listener was set, once the GPU has finished it. */
export type Rfd4TrunkStepListener = (step: number) => void;

interface TrunkStepState {
  listener: Rfd4TrunkStepListener;
  next: number;
}

type PacedTrunk = NonNullable<Rfd4GeneratorLike['trunk']> & {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  forward?: (...args: any[]) => Promise<unknown>;
  [PACED]?: true;
  [STEP_LISTENER]?: TrunkStepState | null;
};

type PacedGenerator = Rfd4GeneratorLike & {
  getEncoder?: () => { engine?: unknown } | null | undefined;
  [PACED]?: true;
};

/**
 * Wraps `trunk.forward` so a step upstream does not read back is submitted paced, and so each step is reported.
 * Upstream's deferred step ends in one `engine.run(passes)` after all of its buffer writes; `generate()` awaits
 * `forward` before it writes anything else, so submitting those passes once `forward` returns keeps queue order.
 */
function paceRfd4Trunk(trunk: PacedTrunk | null | undefined): void {
  if (!trunk || trunk[PACED] || typeof trunk.forward !== 'function') return;
  const engine = trunk.engine as unknown;
  if (!isEngine(engine) || !engine[PACED]) return;
  const pacer = pacerFor(engine.device);
  const forward = trunk.forward;
  trunk.forward = async function (this: unknown, ...args: unknown[]) {
    const opts = args[3] as { simBuf?: unknown; readback?: boolean } | undefined;
    const deferred = Boolean(opts?.simBuf) && opts?.readback === false;
    let out: unknown;
    if (deferred) {
      engine[HELD] = [];
      let held: Rfd4Programs[] = [];
      try {
        out = await forward.apply(this, args);
        held = engine[HELD] ?? [];
      } finally {
        engine[HELD] = null;
      }
      await pacer.submitPaced(held);
    } else {
      out = await forward.apply(this, args);
    }
    const state = trunk[STEP_LISTENER];
    if (state) {
      const step = state.next++;
      const notify = () => {
        if (trunk[STEP_LISTENER] !== state) return;
        try {
          state.listener(step);
        } catch {
          /* progress must never fail a run */
        }
      };
      // A readback step has finished already; a deferred one is reported when the queue reaches its last submission.
      if (deferred) void pacer.whenDone().then(notify);
      else notify();
    }
    return out;
  };
  trunk[PACED] = true;
}

/**
 * Reports trunk steps of the next `generate()` to `listener` (null to stop), counting from 0. Returns false when the
 * trunk is not paced (call `installRfd4QueuePacing` first), in which case the caller should fall back to `onStep`.
 */
export function setRfd4TrunkStepListener(
  generator: Rfd4GeneratorLike | null | undefined,
  listener: Rfd4TrunkStepListener | null,
): boolean {
  const trunk = generator?.trunk as PacedTrunk | null | undefined;
  if (!trunk) return false;
  trunk[STEP_LISTENER] = listener ? { listener, next: 0 } : null;
  return Boolean(trunk[PACED]);
}

/**
 * Paces every engine `generator` has, and the encoder it creates later (`getEncoder`, on the first partial-diffusion
 * or inverse-folding run). Safe to call before every `generate()`.
 */
export function installRfd4QueuePacing(generator: PacedGenerator | null | undefined): void {
  if (!generator) return;
  paceRfd4Engine(generator.trunk?.engine);
  paceRfd4Trunk(generator.trunk);
  paceRfd4Engine(generator.decoder?.engine);
  paceRfd4Engine(generator.encoder?.engine);
  if (generator[PACED] || typeof generator.getEncoder !== 'function') return;
  const getEncoder = generator.getEncoder;
  generator.getEncoder = function (this: unknown) {
    const encoder = getEncoder.call(this);
    paceRfd4Engine(encoder?.engine);
    return encoder;
  };
  generator[PACED] = true;
}
