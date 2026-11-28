// SiD-Protein parity: the vendored WebGPU engine (web/static/vendor/sid-protein — score-identity
// distilled Proteina, Cα-only) against the frozen PyTorch oracles of
// denovo-webgpu-models/models/sid-protein (pinned LY-Xie/SiD_Protein dfef6a2; one oracle per exported
// precision, CPU FP32 arithmetic on the identically dequantised weights, so every precision is
// held to the same bound; raw unaligned coordinates, identical recorded Gaussian draws):
//   forward   — one network evaluation at t = 0.37 on the recorded input
//   generate  — the engine's own multistep sampler fed the oracle's noise draws: the plugin's
//               default 16 steps (L32, L64), 8 steps (L64), 4 steps (L32), 1 step (L32, the
//               onestepGamma path) and 4 steps with CATH fold-class indices [0,0,0]; the final
//               coordinates and the whole predicted-coordinate trajectory are compared.
//               `generate` has two code paths in the vendored engine — the fused single-session
//               path the plugin worker takes (no onStep/onTrace; PDS adds queue pacing there) and
//               the per-step readback path (onStep) — both are exercised.
// The engine is built exactly as sidprotein.worker.ts does (createSidProteinEngine with an external
// device, useF16 = device has shader-f16, custom `read`). The only shader-f16-dependent kernels are
// the F16 weight decodes (`native = dtype === "F16" && useF16`), so the fp16 bundle runs on both a
// shader-f16 device and one without; fp32 / int8 use the plugin's default device.
// The plugin UI ships int8 + fp16; fp32 is the engine's reference precision and is covered as well.
//
// Weights live behind a symlink into the remote SSHFS archive (/home/ruh/flame/...; fp32 375 MB,
// fp16 190 MB, int8 190 MB): each shard is fetched once per run and reused across device variants.
//
// Isomorphic file: served to the page as /parity/adapters/sid-protein.mjs — no Node imports.

const PRECISIONS = ['int8', 'fp16', 'fp32'];
// test/gpu-suite.js: forward, final sample and full trajectory must each have relRms < 1e-4
// (fixtures/mode_matrix.json `maximumParityRelRms`: 0.0001).
const REL_RMS = 1e-4;
const SETUP = 'in denovo-webgpu-models/models/sid-protein: tools/bootstrap.sh (download_weights.py + export_sid_protein.py → weights/, `.venv/bin/python tools/dump_oracle.py` → fixtures/ + .cache/fixtures/)';

const describe = (c) =>
  `${c.cathIndices ? `CATH-conditioned [${c.cathIndices.join(',')}]` : 'unconditional'} · ${c.steps}-step · L${c.length}`;

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'denovo-webgpu-models/models/sid-protein');
  return {
    mounts: {
      '/sid-protein/fixtures/': env.join(root, 'fixtures'),
      '/sid-protein/.cache/fixtures/': env.join(root, '.cache/fixtures'),
      // Symlink → /home/ruh/flame/archive/denovo-webgpu-models/models/sid-protein/weights (SSHFS).
      '/sid-protein/weights/': env.join(root, 'weights'),
    },
    requires: PRECISIONS.map((p) => ({ path: env.join(root, `fixtures/oracle_${p}.json`), hint: SETUP })),
    args: { weightsDir: env.join(root, 'weights') },
    timeoutMs: 20 * 60_000,
  };
}

// Same checks as the sibling's test/gpu-suite.js `floats` (byte length + SHA-256).
async function floats(kit, rec) {
  const data = await kit.fetchBuffer(`/sid-protein/${rec.file}`);
  const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data)), (x) => x.toString(16).padStart(2, '0')).join('');
  if (data.byteLength !== rec.byteLength || hash !== rec.sha256) throw new Error(`fixture checksum mismatch: ${rec.file}`);
  return new Float32Array(data);
}

export async function page(kit, args) {
  const gpuMod = await import('/vendor/sid-protein/webgpu/index.js');

  const devices = [];
  if (kit.hasF16()) devices.push({ label: 'shader-f16 on', device: await kit.requestDevice({ f16: true }) });
  else kit.skip({ condition: 'all cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  devices.push({ label: 'shader-f16 off', device: await kit.requestDevice({ f16: false }) });

  for (const precision of PRECISIONS) {
    const oracle = await kit.fetchJson(`/sid-protein/fixtures/oracle_${precision}.json`);
    // Only the F16 weight kernels differ between device kinds.
    const variants = precision === 'fp16' ? devices : devices.slice(0, 1);
    const rowsOf = (c, label) => [
      `${describe(c)} · forward · ${label}`,
      `${describe(c)} · generate · ${label}`,
      ...(c.name === 'L32_T4' ? [`${describe(c)} · generate (per-step readback) · ${label}`] : []),
    ];
    const wanted = variants.filter((d) => oracle.cases.some((c) => rowsOf(c, d.label).some((r) => kit.want(r, precision))));
    if (wanted.length === 0) continue;
    const base = `/sid-protein/weights/${precision}`;
    if (!(await kit.exists(`${base}/manifest.json`))) {
      kit.skip({ condition: '(all)', precision, reason: `missing weights: ${args.weightsDir}/${precision}/manifest.json — ${SETUP}` });
      continue;
    }
    const shardCache = new Map(); // one SSHFS read per file per run
    const read = async (url) => {
      if (!shardCache.has(url)) shardCache.set(url, await kit.fetchBuffer(url));
      return shardCache.get(url);
    };

    for (const { label, device } of wanted) {
      const engine = await gpuMod.createSidProteinEngine({
        baseUrl: base,
        precision,
        device,
        useF16: device.features.has('shader-f16'),
        allowSoftwareFallback: false,
        cache: 'none',
        read,
      });
      try {
        for (const c of oracle.cases) {
          const [fwd, gen, genStep] = rowsOf(c, label);
          const cathIndices = c.cathIndices ?? undefined;

          if (kit.want(fwd, precision)) {
            const input = await floats(kit, c.forwardInput);
            const expected = await floats(kit, c.forward);
            const [actual, ms] = await kit.timed(() => engine.forward(input, 0.37, { cathIndices }));
            kit.record({ condition: fwd, precision, actual, expected, coords: [actual, expected], thresholds: { relRMS: REL_RMS }, ms });
          }

          const sample = async (condition, extra) => {
            if (!condition || !kit.want(condition, precision)) return;
            const noise = await floats(kit, c.noise);
            const trajectory = await floats(kit, c.trajectory);
            const [r, ms] = await kit.timed(() =>
              engine.generate({ length: c.length, steps: c.steps, noiseScale: c.noiseScale, cathIndices, noise, ...extra }),
            );
            const all = new Float32Array(c.steps * c.length * 3);
            r.trajectory.forEach((x, i) => all.set(x, i * c.length * 3));
            const final = trajectory.slice(-c.length * 3);
            const mFinal = kit.metrics.compare(r.coordinates, final, { bits: false });
            const mAll = kit.metrics.compare(all, trajectory, { bits: false });
            const finalWorse = !(mFinal.relRMS <= mAll.relRMS);
            kit.record({
              condition,
              precision,
              metrics: {
                n: mAll.n,
                relRMS: finalWorse ? mFinal.relRMS : mAll.relRMS,
                maxAbs: Math.max(mFinal.maxAbs, mAll.maxAbs),
                nanInfCount: mFinal.nanInfCount + mAll.nanInfCount,
                cosineSim: Math.min(mFinal.cosineSim, mAll.cosineSim),
                rmsd: kit.metrics.rmsd(r.coordinates, final),
              },
              thresholds: { relRMS: REL_RMS },
              note: `worst of final coordinates / ${c.steps}-step trajectory: ${finalWorse ? 'final' : 'trajectory'} (nm)`,
              ms,
            });
          };
          await sample(gen, {});
          await sample(genStep, { onStep: () => {} });
        }
      } finally {
        engine.destroy();
      }
    }
    shardCache.clear();
  }
  for (const { device } of devices) device.destroy();
}
