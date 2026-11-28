// Genie 2 parity: the vendored engine (web/static/vendor/genie2) against the frozen PyTorch oracles of
// denovo-webgpu-models/models/genie2 (tools/dump_oracle.py: the pinned upstream Denoiser, run with the weights
// reloaded from each exported bundle, exact noise draws saved for every step).
//   fixtures/oracle_<precision>.json + .cache/fixtures/<precision>_<mode>_L<L>_T<steps>.bin, 6 cases per
//   precision: unconditional / single_motif / multi_motif at L=24 (2 steps) and L=48 (3 steps).
// Because each oracle is PyTorch with that bundle's dequantised weights, fp16 and int8 are held to the same
// bound as fp32 — the comparison measures the port, not the quantisation.
//
// Per precision the engine is created the way genie2.worker.ts creates it (`createGenie2Engine({ baseUrl,
// precision, device, useF16, read, cache: 'none' })`) on a shader-f16 device and on one without it (the F16
// weight loader in the GEMM kernels has a shader-f16 and a core path). Rows:
//   · full reverse-diffusion trajectory (`sample` with the oracle's noises) → final Cα coordinates;
//   · one denoiser call (`forward`) → predicted noise z of the first step;
//   · motif cases again through `sample({ length, motifs })`, the call shape the plugin uses, with the
//     features the engine builds from those motifs checked exactly against the oracle's;
//   · the vendored CPU-JS engine on two fp32 cases, so the non-GPU path is anchored to PyTorch as well.
//
// The weights directory is a symlink into the remote /home/ruh/flame archive; only manifest.json and the
// shards it names are fetched.
//
// Isomorphic file: served to the page as /parity/adapters/genie2.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
// denovo-webgpu-models/models/genie2/test/gpu-suite.js (`records.every(r => r.final.relRms < 1e-4)`, all three
// precisions, all six cases) and test/cpu.test.mjs (same bound, CPU-JS, fp32).
const REL_RMS = 1e-4;
const CASES_PER_PRECISION = 6;
// CPU-JS takes ~13 s per L=24 trajectory; the L=48 ones take over a minute each.
const CPU_CASES = ['unconditional', 'single_motif'];
const RESTYPES = 'ARNDCQEGHILKMFPSTWYV';

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'denovo-webgpu-models/models/genie2');
  const weights = env.join(root, 'weights');
  const dump = 'in denovo-webgpu-models/models/genie2: .venv/bin/python tools/dump_oracle.py';
  const exportCmd = 'in denovo-webgpu-models/models/genie2: .venv/bin/python tools/download_weights.py && .venv/bin/python tools/export_genie2.py (weights/ is a symlink into /home/ruh/flame/archive — the mount must be up)';
  return {
    mounts: { '/genie2/': root, '/genie2-weights/': weights },
    requires: [
      ...PRECISIONS.map((p) => ({ path: env.join(root, `fixtures/oracle_${p}.json`), hint: dump })),
      ...PRECISIONS.map((p) => ({ path: env.join(weights, `${p}/manifest.json`), hint: exportCmd })),
    ],
    timeoutMs: 30 * 60_000,
  };
}

async function sha256Hex(buffer) {
  return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', buffer)), (v) => v.toString(16).padStart(2, '0')).join('');
}

/** One oracle case (test/browser-fixture.js `loadFixture`): `{ c, get(name), features }`, checksum verified. */
async function loadCase(kit, c) {
  const buf = await kit.fetchBuffer(`/genie2/${c.file}`);
  if ((await sha256Hex(buf)) !== c.sha256) throw new Error(`${c.file}: sha256 does not match the oracle index`);
  const get = (k) => {
    const t = c.tensors[k];
    if (!t) throw new Error(`${c.name}: missing oracle tensor ${k}`);
    return new Float32Array(buf, t.offset, t.byteLength / 4).slice();
  };
  const features = Object.fromEntries(Object.keys(c.tensors).filter((k) => k.startsWith('features.')).map((k) => [k.slice(9), get(k)]));
  return { c, get, features };
}

/** The motif list (`buildFeatures({ motifs })` input, i.e. what the plugin passes) equivalent to oracle features. */
function motifsFromFeatures(f, L) {
  const groups = new Map();
  for (let i = 0; i < L; i++) {
    if (!f.fixed_sequence_mask[i]) continue;
    const g = f.fixed_group[i];
    if (!groups.has(g)) groups.set(g, { group: g, indices: [], coordinates: [], sequence: '' });
    const m = groups.get(g);
    m.indices.push(i);
    m.coordinates.push(f.atom_positions[i * 3], f.atom_positions[i * 3 + 1], f.atom_positions[i * 3 + 2]);
    let aa = 0;
    for (let k = 1; k < 20; k++) if (f.aatype[i * 20 + k] > f.aatype[i * 20 + aa]) aa = k;
    m.sequence += RESTYPES[aa];
  }
  return [...groups.values()].map((m) => ({ ...m, coordinates: Float32Array.from(m.coordinates) }));
}

function featureMismatch(built, want) {
  let n = 0;
  for (const [k, w] of Object.entries(want)) {
    const b = built[k];
    if (!b || b.length !== w.length) {
      n += w.length;
      continue;
    }
    for (let i = 0; i < w.length; i++) if (b[i] !== w[i]) n++;
  }
  return n;
}

export async function page(kit) {
  const gpuMod = await import('/vendor/genie2/webgpu/index.js');
  const cpuMod = await import('/vendor/genie2/cpu/index.js');
  const read = (url) => kit.fetchBuffer(url);

  const devices = [];
  if (kit.hasF16()) devices.push({ label: 'shader-f16 on', device: await kit.requestDevice({ f16: true }) });
  else kit.skip({ condition: 'all cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  devices.push({ label: 'shader-f16 off', device: await kit.requestDevice({ f16: false }) });

  const sampleArgs = (c, get) => ({
    length: c.length,
    steps: c.steps,
    scale: c.scale,
    initialNoise: get('initial'),
    noises: Array.from({ length: c.steps }, (_, k) => get(`step${c.steps - k}.noise`)),
    trajectory: true,
  });
  /** Worst per-step relRMS along the trajectory (reported, not gated: the sibling gates the final coordinates). */
  const trajectoryWorst = (out, c, get) => out.trajectory.reduce((w, x, k) => Math.max(w, kit.metrics.relRMS(x, get(`step${c.steps - k}.output`))), 0);

  for (const precision of PRECISIONS) {
    const index = await kit.fetchJson(`/genie2/fixtures/oracle_${precision}.json`);
    if (index.precision !== precision) throw new Error(`oracle_${precision}.json is for precision ${index.precision}`);
    if (index.cases.length !== CASES_PER_PRECISION) kit.log(`oracle_${precision}.json lists ${index.cases.length} cases (expected ${CASES_PER_PRECISION})`);
    const baseUrl = `/genie2-weights/${precision}`;
    const name = (c) => `${c.mode} L${c.length} T${c.steps}`;

    // Fetch only the cases that will run; a missing binary is a visible SKIP with the command that makes it.
    const cases = [];
    for (const c of index.cases) {
      if (!kit.want(name(c), precision)) continue;
      if (!(await kit.exists(`/genie2/${c.file}`))) {
        kit.skip({ condition: name(c), precision, reason: `missing oracle binary ${c.file} — in denovo-webgpu-models/models/genie2: .venv/bin/python tools/dump_oracle.py` });
        continue;
      }
      cases.push(await loadCase(kit, c));
    }

    for (const { label, device } of devices) {
      const tag = (s) => `${s} · ${label}`;
      const wanted = cases.filter(({ c }) => kit.want(tag(name(c)), precision));
      if (!wanted.length) continue;
      // genie2.worker.ts ensureEngine(): its own device, useF16 from the device, weights through `read`.
      const engine = await gpuMod.createGenie2Engine({
        baseUrl,
        precision,
        device,
        useF16: device.features.has('shader-f16'),
        allowSoftwareFallback: true,
        cache: 'none',
        read,
      });
      try {
        if (engine.isFallbackAdapter) kit.fail({ condition: tag('engine'), precision, reason: `engine reports a fallback adapter: ${JSON.stringify(engine.adapterInfo)}` });
        if (engine.useF16 !== device.features.has('shader-f16')) kit.fail({ condition: tag('engine'), precision, reason: `engine.useF16=${engine.useF16} on a device with shader-f16=${device.features.has('shader-f16')}` });
        for (const { c, get, features } of wanted) {
          const [out, ms] = await kit.timed(() => engine.sample({ ...sampleArgs(c, get), features }));
          kit.record({
            condition: tag(`${name(c)} · final coords`), precision, actual: out.coordinates, expected: get('final'),
            thresholds: { relRMS: REL_RMS }, coords: true, ms, metrics: { trajectoryWorstRelRMS: trajectoryWorst(out, c, get) },
          });

          // One denoiser call at the first (noisiest) step: predicted noise.
          const [fwd, msFwd] = await kit.timed(() => engine.forward({ coordinates: get('initial'), features, timestep: c.steps, steps: c.steps }));
          kit.record({ condition: tag(`${name(c)} · forward z (t=${c.steps})`), precision, actual: fwd.z, expected: get(`step${c.steps}.z`), thresholds: { relRMS: REL_RMS }, ms: msFwd });

          // The plugin never passes `features`: it passes `motifs` and lets the engine build them.
          if (c.mode !== 'unconditional') {
            const motifs = motifsFromFeatures(features, c.length);
            const [viaMotifs, msM] = await kit.timed(() => engine.sample({ ...sampleArgs(c, get), motifs }));
            const { length: _len, ...built } = viaMotifs.features;
            kit.record({
              condition: tag(`${name(c)} · plugin motifs API · final coords`), precision, actual: viaMotifs.coordinates, expected: get('final'),
              thresholds: { relRMS: REL_RMS, featureMismatch: 0 }, coords: true, ms: msM, metrics: { featureMismatch: featureMismatch(built, features) },
            });
          }
          const leaked = engine.memoryUsage().transientBuffers;
          if (leaked) kit.fail({ condition: tag(`${name(c)} · transient buffers`), precision, reason: `${leaked} transient GPU buffers left after the case` });
        }
      } finally {
        engine.destroy();
      }
    }

    // CPU-JS anchor (the sibling validates CPU-JS at fp32 only; each case is a full JS trajectory).
    if (precision === 'fp32') {
      const wanted = cases.filter(({ c }) => c.length === 24 && CPU_CASES.includes(c.mode) && kit.want(`${name(c)} · cpu-js`, precision));
      if (wanted.length) {
        const cpu = await cpuMod.createGenie2CPUEngine({ baseUrl, precision, read });
        try {
          for (const { c, get, features } of wanted) {
            const [out, ms] = await kit.timed(() => cpu.sample({ ...sampleArgs(c, get), features }));
            kit.record({
              condition: `${name(c)} · final coords · cpu-js`, precision, backend: 'cpu-js', actual: out.coordinates, expected: get('final'),
              thresholds: { relRMS: REL_RMS }, coords: true, ms, metrics: { trajectoryWorstRelRMS: trajectoryWorst(out, c, get) },
            });
          }
        } finally {
          cpu.destroy();
        }
      }
    }
  }
  for (const { device } of devices) device.destroy();
}
