// Proteina v1.2 200M (no-tri) parity: the vendored WebGPU engine (web/static/vendor/proteina) against
// the frozen PyTorch oracles of denovo-webgpu-models/models/proteina:
//   (A) single denoiser calls — unconditional (L32/L64) and fold-conditioned + self-conditioned (L32/L64);
//   (B) full sampler trajectories driven by the oracle's saved noise draws — uniform/log/power schedules,
//       vf and sc modes, self-conditioning, and fold-conditioned classifier-free guidance (w=1.6);
//   (C) the pure-JS sampler pieces the plugin drives (time schedules, g(t), the 400-step sc→vf cutoff).
// Every precision has its OWN PyTorch oracle (the reference ran with the same quantised weights), so the
// bound is 1e-4 at fp32, fp16 and int8 alike (test/parity.js `parity()` default, used by test/gpu-suite.js).
// A self-conditioned trajectory whose own previous estimate puts a Cα–Cα distance within FP32 error of a
// self-conditioning distogram edge (one bucket, distances agreeing to 1e-5 relative) has that step replayed
// from the oracle's estimate — see (B); the teacher-forced rows gate the network on the oracle's inputs.
// The engine is built as proteina.worker.ts does: caller-supplied device + `read`, cache 'none',
// useF16 = device has shader-f16. `useF16` only changes the shaders that read packed F16 weights, so the
// "shader-f16 off" device variant is run for fp16 only — at fp32/int8 the WGSL is byte-identical.
//
// Isomorphic file: served to the page as /parity/adapters/proteina.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
// test/parity.js: parity(a, b, label, tolerance = 1e-4) — every denoise output, every trajectory step.
const REL_RMS = 1e-4;
// test/shared.test.mjs: schedules 2e-6, g(t) 1e-5, 400-step scalar simulation 1e-4.
const SCHEDULE_REL_RMS = 2e-6;
const GT_REL_RMS = 1e-5;

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'denovo-webgpu-models/models/proteina');
  const dump = `in ${root}: .venv/bin/python tools/dump_oracle.py && .venv/bin/python tools/dump_sampler.py`;
  return {
    // `weights` inside this root is a symlink to the /home/ruh/flame SSHFS archive; the engine fetches
    // only the manifest + shards it names.
    mounts: { '/proteina/': root },
    requires: [
      ...PRECISIONS.flatMap((p) => [
        { path: env.join(root, `fixtures/oracle_${p}.json`), hint: dump },
        { path: env.join(root, `.cache/fixtures/oracle_${p}.bin`), hint: dump },
      ]),
      { path: env.join(root, 'fixtures/sampler.json'), hint: dump },
      { path: env.join(root, 'fixtures/sampler_400.json'), hint: dump },
    ],
    args: { weightsDir: env.join(root, 'weights') },
    timeoutMs: 30 * 60_000,
  };
}

function relRMS(a, b) {
  let num = 0;
  let den = 0;
  for (let i = 0; i < a.length; i++) {
    num += (a[i] - b[i]) ** 2;
    den += b[i] * b[i];
  }
  return Math.sqrt(num / Math.max(den, 1e-30));
}

function concat(parts) {
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.length;
  }
  return out;
}

async function loadOracle(kit, shared, precision) {
  const meta = await kit.fetchJson(`/proteina/fixtures/oracle_${precision}.json`);
  const data = await kit.fetchBuffer(`/proteina/${meta.binary}`);
  if ((await shared.sha256(data)) !== meta.sha256) throw new Error(`oracle_${precision}.bin SHA-256 does not match oracle_${precision}.json`);
  return {
    meta,
    tensor(name) {
      const t = meta.tensors[name];
      if (!t) throw new Error(`oracle_${precision}: missing tensor ${name}`);
      return new Float32Array(data, t.offset, t.length);
    },
  };
}

const denoiseName = (c) => `${c.fold ? 'fold-conditioned' : 'unconditional'}${c.xSC ? ' + self-cond' : ''} · denoise L${c.length}`;
const sampleName = (c) =>
  `sampler trajectory · L${c.length} ${c.steps} steps ${c.schedule} ${c.mode}${c.selfCondition ? ' self-cond' : ''}${c.fold ? ` fold CFG w=${c.guidanceWeight}` : ''}`;

// A flipped distogram bucket is a bin-edge effect only if the two distances agree to this relative gap
// (the port's own FP32 error on a predicted coordinate is ~1e-6); anything wider is a wrong distance.
const BIN_EDGE_REL_GAP = 1e-5;

/** The sampler step a `forward` call belongs to (with guidance: two calls per step, conditional first). */
const stepCounter = (c) => {
  let call = 0;
  return () => (c.guidanceWeight !== 1 ? call++ >> 1 : call++);
};

/**
 * For a failing free-running trajectory: replay the sampler with a recording `forward` and list the
 * pair-distance one-hot buckets (x_t and self-conditioning distograms — the discontinuous network inputs,
 * bucket = number of edges < d, as torch.bucketize and the `pairs` shader) that land in another bin than
 * the oracle's inputs.
 */
async function bucketFlips(shared, engine, ref, c) {
  const { xtBins, scBins } = engine.manifest.constants;
  const f = Math.fround;
  const bucket = (a, i, j, bins) => {
    let s = 0;
    for (let k = 0; k < 3; k++) {
      const d = f(a[i * 3 + k] - a[j * 3 + k]);
      s = f(s + f(d * d));
    }
    const d = f(Math.sqrt(s));
    let b = 0;
    while (b < bins.length && d > bins[b]) b++;
    return [b, d];
  };
  const seen = [];
  const stepOf = stepCounter(c);
  await shared.sampleWith(
    async (x, o) => {
      const step = stepOf();
      if (o.fold || c.guidanceWeight === 1) seen[step] = { x: x.slice(), sc: o.xSC?.slice() };
      return engine.forward(x, o);
    },
    { ...c, noise: c.noise.map((n) => ref.tensor(n)) },
  );
  const flips = [];
  for (let step = 0; step < c.steps; step++) {
    const pairs = [['x_t', seen[step].x, ref.tensor(c.inputs[step]), xtBins]];
    if (seen[step].sc) pairs.push(['x_sc', seen[step].sc, ref.tensor(c.clean[step - 1]), scBins]);
    for (const [name, ours, theirs, bins] of pairs) {
      for (let i = 0; i < c.length; i++) {
        for (let j = i + 1; j < c.length; j++) {
          const [ba, da] = bucket(ours, i, j, bins);
          const [bb, db] = bucket(theirs, i, j, bins);
          if (ba !== bb) flips.push({ step, name, here: da, torch: db, bins: Math.abs(ba - bb), text: `step ${step} ${name} pair (${i},${j}): d=${da} here vs ${db} in PyTorch, bin edge ${bins[Math.min(ba, bb)]} nm (bucket ${ba} vs ${bb})` });
        }
      }
    }
  }
  return flips;
}

/**
 * The free-running sampler with the oracle's self-conditioning estimate substituted at `steps` (x_t stays
 * the port's own): pins the self-conditioning distogram of those steps to PyTorch's buckets.
 */
function samplePinned(shared, engine, ref, c, steps) {
  const stepOf = stepCounter(c);
  return shared.sampleWith(
    (x, o) => {
      const step = stepOf();
      return engine.forward(x, steps.has(step) && o.xSC ? { ...o, xSC: ref.tensor(c.clean[step - 1]) } : o);
    },
    { ...c, noise: c.noise.map((n) => ref.tensor(n)), trajectory: true },
  );
}

/** (C) Pure-JS sampler maths against the PyTorch flow-matching module (no weights involved). */
async function samplerRows(kit, shared) {
  if (kit.want('sampler schedules')) {
    const cases = await kit.fetchJson('/proteina/fixtures/sampler.json');
    const times = { actual: [], expected: [], worst: 0 };
    const gts = { actual: [], expected: [], worst: 0 };
    for (const c of cases) {
      const ts = shared.schedule(c.steps, c.mode, c.power);
      times.actual.push(ts);
      times.expected.push(Float32Array.from(c.times));
      times.worst = Math.max(times.worst, relRMS(ts, c.times));
      for (const n of c.noise) {
        const g = shared.noiseSchedule(ts.subarray(0, c.steps), n.mode, n.power, n.clamp);
        gts.actual.push(g);
        gts.expected.push(Float32Array.from(n.values));
        gts.worst = Math.max(gts.worst, relRMS(g, n.values));
      }
    }
    kit.record({ condition: `sampler schedules · t (${cases.length} cases: 6 modes × 3/7/400 steps)`, backend: 'js', actual: concat(times.actual), expected: concat(times.expected), metrics: { maxCaseRelRMS: times.worst }, thresholds: { relRMS: SCHEDULE_REL_RMS, maxCaseRelRMS: SCHEDULE_REL_RMS } });
    kit.record({ condition: `sampler schedules · g(t) (${gts.actual.length} cases: 1/t, us, tan)`, backend: 'js', actual: concat(gts.actual), expected: concat(gts.expected), metrics: { maxCaseRelRMS: gts.worst }, thresholds: { relRMS: GT_REL_RMS, maxCaseRelRMS: GT_REL_RMS } });
  }
  if (kit.want('sampler 400-step')) {
    // The upstream 400-step simulation with a zero-velocity network: checks the FP32 t>0.99 sc→vf cutoff
    // (the number of noise draws consumed) and the scalar update arithmetic.
    const ref = await kit.fetchJson('/proteina/fixtures/sampler_400.json');
    let draws = 0;
    const noise = new Proxy(ref.noise, {
      get(target, key) {
        if (/^\d+$/.test(String(key))) draws++;
        return target[key];
      },
    });
    const [out, ms] = await kit.timed(() =>
      shared.sampleWith(async (x) => ({ coordinates: new Float32Array(x.length) }), { length: 4, steps: 400, schedule: 'uniform', mode: 'sc', noiseScale: 0.45, gtClamp: 10, selfCondition: false, noise }),
    );
    kit.record({ condition: 'sampler 400-step sc simulation (zero-velocity net, saved draws)', backend: 'js', actual: out.coordinates, expected: Float32Array.from(ref.output), metrics: { noiseDrawMismatch: Math.abs(draws - ref.draw_count) }, thresholds: { relRMS: REL_RMS, noiseDrawMismatch: 0 }, ms });
  }
}

export async function page(kit, args) {
  const shared = await import('/vendor/proteina/shared/index.js');
  const gpuMod = await import('/vendor/proteina/webgpu/index.js');

  await samplerRows(kit, shared);

  const f16Device = kit.hasF16() ? await kit.requestDevice({ f16: true }) : null;
  const plainDevice = await kit.requestDevice({ f16: false });

  for (const precision of PRECISIONS) {
    // Decide from the fixture's case list (not the weights) whether --filter selects anything here.
    const ref = await loadOracle(kit, shared, precision);
    const names = [...ref.meta.denoise.map(denoiseName), ...ref.meta.samples.map(sampleName)];
    if (!names.some((n) => ['shader-f16 on', 'shader-f16 off'].some((l) => kit.want(`${n} · ${l}`, precision)))) continue;
    if (!(await kit.exists(`/proteina/weights/${precision}/manifest.json`))) {
      kit.skip({ condition: '(all engine cases)', precision, reason: `missing weights: ${args.weightsDir}/${precision}/manifest.json — in the proteina monorepo dir: python tools/download_weights.py && python tools/export_proteina.py (or remount /home/ruh/flame)` });
      continue;
    }
    // fp16 has two shader paths (packed-f16 reads with `enable f16` vs. unpack-in-f32); the others have one.
    const variants = [];
    if (f16Device) variants.push({ label: 'shader-f16 on', device: f16Device });
    else if (precision === 'fp16') kit.skip({ condition: 'all cases · shader-f16 on', precision, reason: 'adapter lacks shader-f16' });
    if (!f16Device || precision === 'fp16') variants.push({ label: 'shader-f16 off', device: plainDevice });

    // Shards come over SSHFS: read each once per precision and share them between the device variants.
    const files = new Map();
    const read = async (url) => {
      if (!files.has(url)) files.set(url, await kit.fetchBuffer(url));
      return files.get(url);
    };

    for (const { label, device } of variants) {
      const [engine, loadMs] = await kit.timed(() =>
        gpuMod.createProteinaEngine({ baseUrl: '/proteina/weights', precision, device, useF16: device.features.has('shader-f16'), allowSoftwareFallback: true, cache: 'none', read }),
      );
      kit.log(`${precision} · ${label}: engine ready in ${(loadMs / 1000).toFixed(1)} s`);
      try {
        // --- (A) denoiser calls -------------------------------------------------------------------
        for (const c of ref.meta.denoise) {
          const condition = `${denoiseName(c)} · ${label}`;
          if (!kit.want(condition, precision)) continue;
          const [out, ms] = await kit.timed(() => engine.forward(ref.tensor(c.x), { t: c.t, xSC: c.xSC ? ref.tensor(c.xSC) : undefined, fold: c.fold ?? undefined }));
          kit.record({ condition, precision, actual: out.coordinates, expected: ref.tensor(c.output), thresholds: { relRMS: REL_RMS }, ms });
        }
        // --- (B) sampler trajectories with the oracle's noise draws --------------------------------
        for (const c of ref.meta.samples) {
          const condition = `${sampleName(c)} · ${label}`;
          if (!kit.want(condition, precision)) continue;
          const [out, ms] = await kit.timed(() => engine.sample({ ...c, noise: c.noise.map((n) => ref.tensor(n)), trajectory: true }));
          if (out.trajectory.length !== c.steps) {
            kit.fail({ condition, precision, backend: 'webgpu', oracle: 'pytorch', reason: `trajectory has ${out.trajectory.length} frames, oracle has ${c.steps}`, ms });
            continue;
          }
          const want = c.trajectory.map((n) => ref.tensor(n));
          // The sibling suite gates every step separately, so the worst step is gated here too; the
          // final frame is additionally compared with the oracle's separately stored `output`.
          const maxStepRelRMS = Math.max(...out.trajectory.map((frame, i) => relRMS(frame, want[i])));
          const finalRelRMS = relRMS(out.coordinates, ref.tensor(c.output));
          const thresholds = { relRMS: REL_RMS, maxStepRelRMS: REL_RMS, finalRelRMS: REL_RMS };
          const free = { relRMS: relRMS(concat(out.trajectory), concat(want)), maxStepRelRMS, finalRelRMS };
          let flips = [];
          if (Object.values(free).some((v) => !(v <= REL_RMS))) flips = await bucketFlips(shared, engine, ref, c);
          // The self-conditioning distogram one-hots the port's own previous estimate: a distance within
          // FP32 error of a bin edge lands in the neighbouring bucket and the network sees a different
          // (discrete) input from there on. Such a step is replayed from the oracle's estimate, so the row
          // gates the sampler and the network instead of the edge. Any other flip is left to fail.
          const edge = flips.length > 0 && flips.every((x) => x.name === 'x_sc' && x.bins === 1 && Math.abs(x.here - x.torch) <= BIN_EDGE_REL_GAP * x.torch);
          if (edge) {
            const steps = new Set(flips.map((x) => x.step));
            const pinned = await samplePinned(shared, engine, ref, c, steps);
            const note = `self-conditioning bin edge: ${flips.map((x) => x.text).join('; ')} — free-running relRMS ${kit.metrics.fmt(free.relRMS)} (worst step ${kit.metrics.fmt(free.maxStepRelRMS)}); step ${[...steps].join(',')} replayed with the oracle's self-conditioning estimate`;
            kit.record({ condition, precision, actual: concat(pinned.trajectory), expected: concat(want), metrics: { maxStepRelRMS: Math.max(...pinned.trajectory.map((frame, i) => relRMS(frame, want[i]))), finalRelRMS: relRMS(pinned.coordinates, ref.tensor(c.output)) }, thresholds, ms, note });
          } else {
            const row = kit.record({ condition, precision, actual: concat(out.trajectory), expected: concat(want), metrics: { maxStepRelRMS, finalRelRMS }, thresholds, ms });
            if (row.status === 'FAIL') {
              row.note = flips.length
                ? `diagnosis: ${flips.length} distogram one-hot bucket flip(s) vs the oracle's inputs, not all a self-conditioning bin edge — ${flips.slice(0, 2).map((x) => x.text).join('; ')}`
                : 'diagnosis: no distogram bucket flips vs the oracle inputs — divergence is not a bin-edge effect';
            }
          }

          // Teacher-forced: the network alone on the oracle's own per-step inputs (x_t, previous clean
          // estimate), so a free-running divergence can be told apart from a denoiser discrepancy.
          const forced = `${condition} · teacher-forced network outputs`;
          if (!kit.want(forced, precision)) continue;
          const [preds, ms2] = await kit.timed(async () => {
            const outs = [];
            for (let i = 0; i < c.steps; i++) {
              outs.push((await engine.forward(ref.tensor(c.inputs[i]), { t: c.times[i], xSC: i > 0 && c.selfCondition ? ref.tensor(c.clean[i - 1]) : undefined, fold: c.fold ?? undefined })).coordinates);
            }
            return outs;
          });
          const wantPreds = c.predictions.map((n) => ref.tensor(n));
          kit.record({ condition: forced, precision, actual: concat(preds), expected: concat(wantPreds), metrics: { maxStepRelRMS: Math.max(...preds.map((y, i) => relRMS(y, wantPreds[i]))) }, thresholds: { relRMS: REL_RMS, maxStepRelRMS: REL_RMS }, ms: ms2 });
        }
      } finally {
        engine.destroy();
      }
    }
    files.clear();
  }
  f16Device?.destroy();
  plainDevice.destroy();
}
