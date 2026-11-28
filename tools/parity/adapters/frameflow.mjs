// FrameFlow parity: the vendored WebGPU engine (web/static/vendor/frameflow) against the frozen
// PyTorch oracles of denovo-webgpu-models/models/frameflow (pinned microsoft/protein-frame-flow
// f50d8db, one oracle per exported precision — the oracle network is rebuilt from the dequantised
// bundle, so every precision is held to the same bound):
//   forward  — unconditional, self-conditioning off (sc0) / on (sc1), fixed-frame motif; L=32 and 64
//   sample   — the engine's own sampler (GPU network + WGSL Euler R3/SO(3) step, self-conditioned):
//              unconditional T=2 and T=20, fixed-frame motif T=3; every step's prediction is compared.
// The engine is built exactly as frameflow.worker.ts does (createFrameFlowEngine with an external
// device, useF16 = device has shader-f16, custom `read`). The only shader-f16-dependent code in the
// vendored GPUOps is the F16 weight path (native f16 storage vs packed-u32 decode), so the fp16
// bundle runs on both a shader-f16 device and one without; fp32 / int8 use the plugin's default.
// The plugin UI ships fp16 + int8; fp32 is the engine's reference precision and is covered as well.
//
// Weights live behind a symlink into the remote SSHFS archive (/home/ruh/flame/...): each shard is
// fetched once per run and reused across device variants.
//
// Isomorphic file: served to the page as /parity/adapters/frameflow.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
// test/parity.js `verify`: every output tensor (and every trajectory step) must have relRMS < 1e-4.
const REL_RMS = 1e-4;
const SETUP = 'in denovo-webgpu-models/models/frameflow: tools/prepare.sh (export_frameflow.py → weights/, dump_oracle.py + dump_motif_oracle.py → fixtures/ + .cache/fixtures/)';

// [fixture suffix, condition label]
const CASES = [
  ['L32_sc0', 'unconditional · forward · self-cond off · L32'],
  ['L32_sc1', 'unconditional · forward · self-cond on · L32'],
  ['L64_sc0', 'unconditional · forward · self-cond off · L64'],
  ['L64_sc1', 'unconditional · forward · self-cond on · L64'],
  ['motif_L32', 'motif · forward · L32'],
  ['motif_L64', 'motif · forward · L64'],
  ['L32_T2', 'unconditional · sample T=2 · L32'],
  ['L64_T2', 'unconditional · sample T=2 · L64'],
  ['L32_T20', 'unconditional · sample T=20 · L32'],
  ['L64_T20', 'unconditional · sample T=20 · L64'],
  ['motif_L32_T3', 'motif · sample T=3 · L32'],
  ['motif_L64_T3', 'motif · sample T=3 · L64'],
];

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'denovo-webgpu-models/models/frameflow');
  return {
    mounts: {
      '/frameflow/fixtures/': env.join(root, 'fixtures'),
      '/frameflow/bin/': env.join(root, '.cache/fixtures'),
      // Symlink → /home/ruh/flame/archive/denovo-webgpu-models/models/frameflow/weights (SSHFS).
      '/frameflow/weights/': env.join(root, 'weights'),
    },
    requires: [
      { path: env.join(root, 'fixtures/matrix.json'), hint: SETUP },
      { path: env.join(root, 'fixtures/motif_matrix.json'), hint: SETUP },
    ],
    args: { weightsDir: env.join(root, 'weights') },
    timeoutMs: 20 * 60_000,
  };
}

// Same layout as the sibling's test/parity.js `fixture()`, including the SHA-256 check of the blob.
async function loadFixture(kit, name) {
  const meta = await kit.fetchJson(`/frameflow/fixtures/${name}.json`);
  const data = await kit.fetchBuffer(`/frameflow/bin/${meta.file.split('/').pop()}`);
  const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data)), (x) => x.toString(16).padStart(2, '0')).join('');
  if (hash !== meta.sha256) throw new Error(`fixture checksum mismatch: ${name}`);
  const input = { length: meta.length };
  const output = {};
  for (const [key, r] of Object.entries(meta.tensors)) {
    const v = new Float32Array(data.slice(r.offset, r.offset + r.count * 4));
    if (key.startsWith('input.')) input[key.slice(6)] = ['so3_t', 'r3_t'].includes(key.slice(6)) ? v[0] : v;
    else output[key.slice(7)] = v;
  }
  return { meta, input, output };
}

export async function page(kit, args) {
  const gpuMod = await import('/vendor/frameflow/webgpu/index.js');

  const devices = [];
  if (kit.hasF16()) devices.push({ label: 'shader-f16 on', f16: true, device: await kit.requestDevice({ f16: true }) });
  else kit.skip({ condition: 'all cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  devices.push({ label: 'shader-f16 off', f16: false, device: await kit.requestDevice({ f16: false }) });

  for (const precision of PRECISIONS) {
    if (!CASES.some(([, label]) => devices.some((d) => kit.want(`${label} · ${d.label}`, precision)))) continue;
    if (!(await kit.exists(`/frameflow/weights/${precision}/manifest.json`))) {
      kit.skip({ condition: '(all)', precision, reason: `missing weights: ${args.weightsDir}/${precision}/manifest.json — ${SETUP}` });
      continue;
    }
    // Only the F16 weight path differs between device kinds; fp32 / int8 run on the plugin default.
    const variants = precision === 'fp16' ? devices : devices.slice(0, 1);
    const shardCache = new Map(); // one SSHFS read per file per run
    const read = async (url) => {
      if (!shardCache.has(url)) shardCache.set(url, await kit.fetchBuffer(url));
      return shardCache.get(url);
    };

    for (const { label, device } of variants) {
      const engine = await gpuMod.createFrameFlowEngine({
        baseUrl: '/frameflow/weights',
        precision,
        device,
        useF16: device.features.has('shader-f16'),
        allowSoftwareFallback: false,
        cache: 'none',
        read,
      });
      try {
        for (const [suffix, caseLabel] of CASES) {
          const condition = `${caseLabel} · ${label}`;
          if (!kit.want(condition, precision)) continue;
          const name = `${precision}_${suffix}`;
          if (!(await kit.exists(`/frameflow/fixtures/${name}.json`))) {
            kit.skip({ condition, precision, reason: `missing oracle fixtures/${name}.json — ${SETUP}` });
            continue;
          }
          const f = await loadFixture(kit, name);
          const [actual, ms] = await kit.timed(() =>
            f.meta.kind === 'forward'
              ? engine.forward(f.input)
              : engine.sample({ initial: f.input, steps: f.meta.steps, keepTrajectory: true }),
          );
          // Worst tensor over every oracle output (final prediction, 5-atom backbone, each step).
          const worst = { relRMS: 0, maxAbs: 0, nanInfCount: 0, cosineSim: 1 };
          let worstKey = '';
          let n = 0;
          for (const [key, expected] of Object.entries(f.output)) {
            let got = actual[key];
            if (key.startsWith('step')) {
              const [s, field] = key.split('.');
              got = actual.trajectory[Number(s.slice(4))][field];
            }
            const m = kit.metrics.compare(got, expected, { bits: false });
            n += m.n;
            worst.nanInfCount += m.nanInfCount;
            worst.maxAbs = Math.max(worst.maxAbs, m.maxAbs);
            worst.cosineSim = Math.min(worst.cosineSim, m.cosineSim);
            if (m.relRMS > worst.relRMS || Number.isNaN(m.relRMS)) {
              worst.relRMS = m.relRMS;
              worstKey = key;
            }
          }
          const rmsd = kit.metrics.rmsd(actual.coords, f.output.coords);
          kit.record({
            condition,
            precision,
            metrics: { n, ...worst, rmsd },
            thresholds: { relRMS: REL_RMS },
            note: `worst of ${Object.keys(f.output).length} tensors: ${worstKey}`,
            ms,
          });
        }
      } finally {
        engine.destroy();
      }
    }
    shardCache.clear();
  }
  for (const { device } of devices) device.destroy();
}
