// RFdiffusion (Base checkpoint) parity: the vendored WebGPU engine (web/static/vendor/rfdiffusion)
// against the frozen PyTorch oracles of denovo-webgpu-models/models/rfdiffusion:
//   (A) one denoiser step with every recorded intermediate trace (256 tensors: embeddings, each
//       template/main block, SE(3) refinement, px0, backbone, …) — unconditional L24, self-conditioned
//       L24, motif L24, C3-symmetric L24 and unconditional L64;
//   (B) 3-step reverse-diffusion trajectories driven by the oracle's recorded noise (px0, xyz, backbone
//       coords and rotations at every step) — unconditional, motif and C3-symmetric at L24.
// Every precision has its OWN PyTorch oracle (the reference ran with the same quantised weights), so the
// bound is relRMS < 1e-4 on every tensor at fp32, fp16 and int8 alike (test/parity.js `check()`, used by
// test/gpu.test.mjs and test/length64.test.mjs).
// The engine is built as rfdiffusion.worker.ts does: caller-supplied device + `read`, cache 'none',
// useF16 = device has shader-f16. `useF16` only switches the F16-weight GEMM kernels to native f16
// (webgpu/algebra.js), so the "shader-f16 off" device variant is run for fp16 only.
//
// Isomorphic file: served to the page as /parity/adapters/rfdiffusion.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
// test/parity.js: check() → relRMS < 1e-4 for every trace / trajectory tensor.
const REL_RMS = 1e-4;
// fixtures/mode_matrix.json (gpu.test.mjs) + the L64 case of length64.test.mjs.
const DENOISE = [
  ['unconditional_L24', 'unconditional L24'],
  ['unconditional_L24_selfcond', 'self-conditioned L24'],
  ['motif_L24', 'motif L24'],
  ['symmetric_L24', 'symmetric C3 L24'],
  ['unconditional_L64', 'unconditional L64'],
];
const TRAJECTORY = [
  ['unconditional_L24', 'unconditional L24'],
  ['motif_L24', 'motif L24'],
  ['symmetric_L24', 'symmetric C3 L24'],
];

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'denovo-webgpu-models/models/rfdiffusion');
  const dump = `in ${root}: python tools/dump_oracle.py && python tools/dump_trajectory.py`;
  return {
    // `weights` inside this root is a symlink to the /home/ruh/flame SSHFS archive; the engine fetches
    // only the manifest + shards it names.
    mounts: { '/rfdiffusion/': root },
    requires: PRECISIONS.map((p) => ({ path: env.join(root, `fixtures/oracle_${p}_unconditional_L24.json`), hint: dump })),
    args: { root },
    timeoutMs: 30 * 60_000,
  };
}

function relRMS(a, b) {
  if (!a || a.length !== b.length) return NaN;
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

export async function page(kit, args) {
  const gpuMod = await import('/vendor/rfdiffusion/webgpu/index.js');
  const { sha256 } = await import('/vendor/rfdiffusion/shared/loader.js');
  const dumpHint = `in ${args.root}: python tools/dump_oracle.py && python tools/dump_trajectory.py`;

  /** Fixture JSON + its integrity-checked binary (`binary` is relative to fixtures/). null → reason. */
  const load = async (jsonName) => {
    if (!(await kit.exists(`/rfdiffusion/fixtures/${jsonName}`))) return { missing: `${args.root}/fixtures/${jsonName}` };
    const meta = await kit.fetchJson(`/rfdiffusion/fixtures/${jsonName}`);
    const binPath = new URL(meta.binary, 'http://x/rfdiffusion/fixtures/').pathname;
    if (!(await kit.exists(binPath))) return { missing: `${args.root}${binPath.replace('/rfdiffusion', '')}` };
    const bin = await kit.fetchBuffer(binPath);
    if (bin.byteLength !== meta.binary_byteLength || (await sha256(bin)) !== meta.binary_sha256) throw new Error(`oracle binary integrity failure: ${meta.name}`);
    return { meta, array: (v) => new Float32Array(bin, v.offset, v.length) };
  };
  const arrays = (fx, entries) => Object.fromEntries(Object.entries(entries).map(([k, v]) => [k, fx.array(v)]));

  const f16Device = kit.hasF16() ? await kit.requestDevice({ f16: true }) : null;
  const plainDevice = await kit.requestDevice({ f16: false });

  for (const precision of PRECISIONS) {
    // fp16 has two GEMM paths (native f16 reads vs. unpack-in-f32); the others have one.
    const variants = [];
    if (f16Device) variants.push({ label: 'shader-f16 on', device: f16Device });
    else if (precision === 'fp16') kit.skip({ condition: 'all cases · shader-f16 on', precision, reason: 'adapter lacks shader-f16' });
    if (!f16Device || precision === 'fp16') variants.push({ label: 'shader-f16 off', device: plainDevice });

    // Shards come over SSHFS: when two device variants need them (fp16), read each file once.
    const files = variants.length > 1 ? new Map() : null;
    const read = async (url) => {
      if (!files) return kit.fetchBuffer(url);
      if (!files.has(url)) files.set(url, await kit.fetchBuffer(url));
      return files.get(url);
    };

    for (const { label, device } of variants) {
      const denoiseName = (l) => `denoiser · ${l} · ${label}`;
      const trajName = (l) => `sampler trajectory (3 steps, recorded noise) · ${l} · ${label}`;
      const denoise = DENOISE.filter(([, l]) => kit.want(denoiseName(l), precision));
      const trajectories = TRAJECTORY.filter(([, l]) => kit.want(trajName(l), precision));
      if (!denoise.length && !trajectories.length) continue;
      if (!(await kit.exists(`/rfdiffusion/weights/base/${precision}/manifest.json`))) {
        kit.skip({ condition: `all engine cases · ${label}`, precision, reason: `missing weights: ${args.root}/weights/base/${precision}/manifest.json — in ${args.root}: python tools/download_weights.py && python tools/export_rfdiffusion.py (weights/ is a symlink into the /home/ruh/flame SSHFS archive; check it is mounted)` });
        continue;
      }
      const [engine, loadMs] = await kit.timed(() => gpuMod.createRFdiffusionEngine({ baseUrl: '/rfdiffusion/weights', precision, device, useF16: device.features.has('shader-f16'), cache: 'none', read }));
      kit.log(`${precision} · ${label}: engine ready in ${(loadMs / 1000).toFixed(1)} s`);
      const row = { precision, backend: 'webgpu', oracle: 'pytorch' };
      try {
        // --- (A) one denoiser step, all recorded traces (test/parity.js verifyDenoiser) --------------
        for (const [suffix, l] of denoise) {
          const condition = denoiseName(l);
          const fx = await load(`oracle_${precision}_${suffix}.json`);
          if (fx.missing) {
            kit.skip({ condition, precision, reason: `missing oracle: ${fx.missing} — ${dumpHint}` });
            continue;
          }
          const input = { length: fx.meta.length, symmetry: fx.meta.mode === 'symmetric' ? 'c3' : undefined, ...arrays(fx, fx.meta.inputs) };
          const expected = arrays(fx, fx.meta.traces);
          const [out, ms] = await kit.timed(() => engine.denoiseStep(input, { returnIntermediates: true }));
          let worst = 0;
          let worstName = '';
          let traceCount = 0;
          let missingTraces = 0;
          for (const [name, want] of Object.entries(expected)) {
            const got = out.intermediates[name];
            if (!got || got.length !== want.length) {
              missingTraces++;
              continue;
            }
            traceCount++;
            const r = relRMS(got, want);
            if (!(r <= worst)) {
              worst = r;
              worstName = name;
            }
          }
          if (!out.intermediates.px0 || !expected.px0) {
            kit.fail({ condition, ...row, reason: 'engine or oracle has no px0 trace', ms });
            continue;
          }
          // Row tensor: the predicted x0 trace; the gate also covers the worst of all traces.
          kit.record({ condition, ...row, actual: out.intermediates.px0, expected: expected.px0, coords: true, metrics: { maxTraceRelRMS: worst, missingTraces, backboneRelRMS: relRMS(out.coords, expected.backbone) }, thresholds: { relRMS: REL_RMS, maxTraceRelRMS: REL_RMS, missingTraces: 0, backboneRelRMS: REL_RMS }, ms }).note = `${traceCount} traces, worst: ${worstName}`;
        }
        // --- (B) 3-step trajectories with the oracle's recorded noise (verifyTrajectory) -------------
        for (const [suffix, l] of trajectories) {
          const condition = trajName(l);
          const fx = await load(`trajectory_${precision}_${suffix}.json`);
          if (fx.missing) {
            kit.skip({ condition, precision, reason: `missing oracle: ${fx.missing} — ${dumpHint}` });
            continue;
          }
          const m = fx.meta;
          const noise = { initialCoords: fx.array(m.initial), sequence: fx.array(m.sequence), diffusionMask: fx.array(m.mask), steps: m.steps.map((s) => ({ translation: fx.array(s.translation), rotation: fx.array(s.rotationNoise) })) };
          const [out, ms] = await kit.timed(() => engine.sample({ length: m.length, symmetry: m.mode === 'symmetric' ? 'c3' : undefined, numSteps: 3, recordedNoise: noise }));
          const actual = [];
          const expected = [];
          let worst = 0;
          let worstName = '';
          let missing = 0;
          for (let j = 0; j < 3; j++) {
            for (const key of ['px0', 'xyz', 'coords', 'rotation']) {
              const want = fx.array(m.steps[j][key]);
              const got = out.trajectory?.[j]?.[key];
              if (!got || got.length !== want.length) {
                missing++;
                continue;
              }
              actual.push(Float32Array.from(got));
              expected.push(want);
              const r = relRMS(got, want);
              if (!(r <= worst)) {
                worst = r;
                worstName = `step ${j} ${key}`;
              }
            }
          }
          if (!actual.length) {
            kit.fail({ condition, ...row, reason: 'engine returned no trajectory tensors', ms });
            continue;
          }
          kit.record({ condition, ...row, actual: concat(actual), expected: concat(expected), metrics: { maxTensorRelRMS: worst, missingTensors: missing }, thresholds: { relRMS: REL_RMS, maxTensorRelRMS: REL_RMS, missingTensors: 0 }, ms }).note = `worst: ${worstName}`;
        }
      } finally {
        engine.destroy();
      }
    }
    files?.clear();
  }
  f16Device?.destroy();
  plainDevice.destroy();
}
