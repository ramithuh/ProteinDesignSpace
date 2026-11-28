// BoltzGen-1 parity: the vendored WebGPU all-atom diffusion engine (web/static/vendor/boltzgen) against
// the frozen PyTorch oracles of denovo-webgpu-models/models/boltzgen (tools/dump_oracle.py: the
// unmodified pinned upstream model with each precision's exported bundle reloaded, torch.randn replaced
// by the frozen draws; final coordinates, every sampler trajectory frame and every denoised x0).
//   python-oracle  diverse × fp32 / fp16 / int8 and adherence × fp32:
//                    unconditional L=8 (3 steps), unconditional L=24 (5 steps), binder L=8 vs 12-residue
//                    1CRN target (3 steps); motif scaffolding L=16 (5 steps, 1 recycle) exists for
//                    diverse fp16 only. Each case two ways, as models/boltzgen/test/gpu.test.mjs does:
//                      run       engine.run({ inputsUrl }) — the oracle's own features + noise draws;
//                      generate  engine.generate({ mode, L, numSteps, seed, targetPDB, motifIndices })
//                                — the call boltzgen.worker.ts makes; the vendored featurizer and
//                                seeded RNG must reproduce the oracle inputs for this to match.
//   cpu-ref        what the plugin ships but PyTorch never dumped: motif on int8 (the plugin default)
//                  and the adherence checkpoint at fp16 / int8 are WebGPU vs the vendored CPU-JS engine
//                  (cpu/index.js), which is itself anchored to PyTorch on diverse int8 unconditional L=8.
// Engines are built the way boltzgen.worker.ts does (createBoltzGenEngine({ baseUrl, precision, device,
// cache: 'none', read }) on a device with the adapter's storage/buffer limits). Only FP16-encoded
// weights have a distinct shader-f16 path (the f16 GEMM panel), so diverse fp16 also runs on a device
// without shader-f16.
//
// Weights AND the oracle tensors (weights/dynamic/*.safetensors) sit behind the `weights` symlink into
// the /home/ruh/flame SSHFS archive: every file is addressed by name, each bundle is streamed once
// (fp32 ≈ 1.9 GB, fp16 ≈ 0.97 GB, int8 ≈ 0.49 GB per checkpoint), nothing is listed or copied.
//
// Isomorphic file: served to the page as /parity/adapters/boltzgen.mjs — no Node imports.

// models/boltzgen/test/verify.js: relRMS < 1e-4 over real (unpadded) atoms for atom_coords, every
// trajectory.i and every denoised.i, at every precision (each oracle dumped from its own bundle).
const REL_RMS = 1e-4;
const BASE_CASES = ['unconditional_l8_s3', 'unconditional_l24_s5', 'binder_l8_t12_s3'];
const MOTIF = 'motif_l16_s5_r1';
// models/boltzgen/test/cases.js `configurations` / `casesFor`.
const ORACLE_CONFIGS = [
  { variant: 'diverse', precision: 'fp32', cases: BASE_CASES },
  { variant: 'diverse', precision: 'fp16', cases: [...BASE_CASES, MOTIF], f16Off: true },
  { variant: 'diverse', precision: 'int8', cases: BASE_CASES, cpuAnchor: ['unconditional_l8_s3'], cpuRef: [{ name: MOTIF, optionsFrom: 'diverse_fp16' }] },
  { variant: 'adherence', precision: 'fp32', cases: BASE_CASES },
  // No PyTorch dump exists for these two shipped bundles: CPU-JS reference only (smallest case —
  // the CPU engine needs ~15 s for it and ~1 min for the larger ones).
  { variant: 'adherence', precision: 'fp16', cases: [], cpuRef: [{ name: 'unconditional_l8_s3', optionsFrom: 'adherence_fp32' }] },
  { variant: 'adherence', precision: 'int8', cases: [], cpuRef: [{ name: 'unconditional_l8_s3', optionsFrom: 'adherence_fp32' }] },
];

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'denovo-webgpu-models/models/boltzgen');
  const present = {};
  const check = (rel) => { present[rel] = env.exists(env.join(root, rel)); };
  for (const c of ORACLE_CONFIGS) {
    check(`weights/${c.variant}/${c.precision}/manifest.json`);
    for (const name of c.cases) {
      check(`fixtures/dynamic_oracle_${c.variant}_${c.precision}_${name}.json`);
      check(`weights/dynamic/${c.variant}_${c.precision}_${name}.inputs.safetensors`);
      check(`weights/dynamic/${c.variant}_${c.precision}_${name}.outputs.safetensors`);
    }
    for (const r of c.cpuRef ?? []) check(`fixtures/dynamic_oracle_${r.optionsFrom}_${r.name}.json`);
  }
  return {
    // `weights` is a symlink into the /home/ruh/flame SSHFS archive: mounted, never traversed.
    mounts: { '/boltzgen/': root },
    requires: [{ path: env.join(root, 'fixtures/1crn-12.pdb'), hint: `restore ${root}/fixtures from the denovo-webgpu-models checkout` }],
    args: {
      root,
      present,
      exportHint: `in ${root}: .venv/bin/python tools/export_boltzgen.py (or remount /home/ruh/flame)`,
    },
    timeoutMs: 40 * 60_000,
  };
}

const oracleHint = (args, v, p, name) => `in ${args.root}: node tools/prepare_inputs.mjs && .venv/bin/python tools/dump_oracle.py --variant ${v} --precision ${p} --cases ${name}`;

export async function page(kit, args) {
  const gpuMod = await import('/vendor/boltzgen/webgpu/index.js?v=2');
  const cpuMod = await import('/vendor/boltzgen/cpu/index.js');
  const { parseSafetensors, decodeTensor } = await import('/vendor/boltzgen/shared/loader.js');
  const origin = `${location.origin}/boltzgen`;
  const targetPdbs = new Map();
  const targetPDB = async (file) => {
    if (!file) return undefined;
    if (!targetPdbs.has(file)) targetPdbs.set(file, await kit.fetchText(`/boltzgen/${file}`));
    return targetPdbs.get(file);
  };
  /** The generate() options of a frozen case, exactly as the oracle metadata records them. */
  const generateOptions = async (meta) => ({
    mode: meta.mode, L: meta.L, numSteps: meta.numSteps, recyclingSteps: meta.recyclingSteps ?? 0, seed: meta.seed,
    ...(meta.motifIndices ? { motifIndices: meta.motifIndices } : {}),
    ...(meta.targetFile ? { targetPDB: await targetPDB(meta.targetFile) } : {}),
  });

  /** Frames of a result as { atom_coords, 'trajectory.i', 'denoised.i' } over real atoms only. */
  const framesOfGenerate = (r) => {
    const out = { atom_coords: r.atom_coords };
    r.trajectory.forEach((t, i) => { out[`trajectory.${i}`] = t; });
    r.denoised.forEach((t, i) => { out[`denoised.${i}`] = t; });
    return out;
  };
  const trim = (data, mask) => {
    let n = 0;
    for (let i = 0; i < mask.length; i++) if (mask[i]) n++;
    const out = new Float32Array(n * 3);
    let j = 0;
    for (let i = 0; i < mask.length; i++) if (mask[i]) { out.set(data.subarray(i * 3, i * 3 + 3), j); j += 3; }
    return out;
  };

  /** Two rows: the final coordinates, and the worst trajectory / denoised frame. */
  function compare({ condition, precision, backend, oracle, actual, expected, wantFrames, ms, note }) {
    const keys = Object.keys(expected).filter((k) => k !== 'atom_coords');
    kit.record({ condition: `${condition} · final atom_coords`, precision, backend, oracle, actual: actual.atom_coords, expected: expected.atom_coords, thresholds: { relRMS: REL_RMS }, coords: true, ms, note });
    const m = { relRMS: 0, maxAbs: 0, nanInfCount: 0, n: 0, frameMismatches: Math.abs(Object.keys(actual).length - Object.keys(expected).length) };
    if (wantFrames !== undefined && keys.length !== wantFrames) m.frameMismatches += 1;
    let worst = '';
    for (const k of keys) {
      const a = actual[k];
      const e = expected[k];
      if (!a || a.length !== e.length) { m.frameMismatches += 1; continue; }
      const r = kit.metrics.relRMS(a, e);
      if (r >= m.relRMS) { m.relRMS = r; worst = k; }
      m.maxAbs = Math.max(m.maxAbs, kit.metrics.maxAbs(a, e));
      m.nanInfCount += kit.metrics.nanInfCount(a) + kit.metrics.nanInfCount(e);
      m.n += a.length;
    }
    kit.record({ condition: `${condition} · worst of ${keys.length} trajectory + denoised frames`, precision, backend, oracle, metrics: m, thresholds: { relRMS: REL_RMS, frameMismatches: 0 }, note: `worst ${worst}` });
  }

  for (const cfg of ORACLE_CONFIGS) {
    const { variant, precision } = cfg;
    const P = precision;
    const manifestRel = `weights/${variant}/${precision}/manifest.json`;
    if (!args.present[manifestRel]) {
      if (kit.want(`${variant} · (all cases)`, P)) kit.skip({ condition: `${variant} · (all cases)`, precision: P, reason: `missing weights: ${args.root}/${manifestRel} — ${args.exportHint}` });
      continue;
    }

    // Resolve what can run before paying for the bundle.
    const oracleCases = [];
    for (const name of cfg.cases) {
      const rels = [`fixtures/dynamic_oracle_${variant}_${precision}_${name}.json`, `weights/dynamic/${variant}_${precision}_${name}.inputs.safetensors`, `weights/dynamic/${variant}_${precision}_${name}.outputs.safetensors`];
      const missing = rels.find((r) => !args.present[r]);
      if (!kit.want(`${variant} · ${name}`, P)) continue;
      if (missing) kit.skip({ condition: `${variant} · ${name}`, precision: P, reason: `missing oracle: ${args.root}/${missing} — ${oracleHint(args, variant, precision, name)}` });
      else oracleCases.push(name);
    }
    const cpuRef = [];
    for (const r of cfg.cpuRef ?? []) {
      const rel = `fixtures/dynamic_oracle_${r.optionsFrom}_${r.name}.json`;
      if (!kit.want(`${variant} · ${r.name} · cpu-js`, P)) continue;
      if (!args.present[rel]) kit.skip({ condition: `${variant} · ${r.name} · cpu-js reference`, precision: P, reason: `missing case definition: ${args.root}/${rel}` });
      else cpuRef.push({ ...r, meta: await kit.fetchJson(`/boltzgen/${rel}`) });
    }
    const cpuAnchor = (cfg.cpuAnchor ?? []).filter((name) => oracleCases.includes(name) && kit.want(`${variant} · ${name} · cpu-js`, P));
    if (!cfg.cases.includes(MOTIF) && !(cfg.cpuRef ?? []).some((r) => r.name === MOTIF) && kit.want(`${variant} · ${MOTIF}`, P)) {
      kit.skip({ condition: `${variant} · ${MOTIF}`, precision: P, reason: `no PyTorch motif oracle for ${variant}/${precision} (dumped for diverse/fp16 only; diverse/int8 motif is covered against CPU-JS) — ${oracleHint(args, variant, precision, MOTIF)}` });
    }
    if (!oracleCases.length && !cpuRef.length) continue;
    const gpuCases = oracleCases.filter((name) => kit.want(`${variant} · ${name}`, P));

    // Bundles that feed more than one engine are kept in page memory so they cross SSHFS once.
    const engines = 1 + (cfg.f16Off ? 1 : 0) + (cpuRef.length || cpuAnchor.length ? 1 : 0);
    const kept = engines > 1 ? new Map() : null;
    const read = (url) => {
      if (!kept || !url.includes(`/weights/${variant}/${precision}/`)) return kit.fetchBuffer(url);
      if (!kept.has(url)) kept.set(url, kit.fetchBuffer(url));
      return kept.get(url);
    };
    const baseUrl = `${origin}/weights/${variant}/${precision}/`;

    // Oracle tensors, decoded once per case and shared by every engine of this bundle.
    const oracles = new Map();
    const oracleOf = async (name) => {
      if (!oracles.has(name)) {
        const prefix = `/boltzgen/weights/dynamic/${variant}_${precision}_${name}`;
        const meta = await kit.fetchJson(`/boltzgen/fixtures/dynamic_oracle_${variant}_${precision}_${name}.json`);
        const inputs = parseSafetensors(await kit.fetchBuffer(`${prefix}.inputs.safetensors`));
        const outputs = parseSafetensors(await kit.fetchBuffer(`${prefix}.outputs.safetensors`));
        const mask = decodeTensor(inputs['f:atom_pad_mask']);
        const expected = {};
        for (const [k, t] of Object.entries(outputs)) if (k === 'atom_coords' || /^(trajectory|denoised)\.\d+$/.test(k)) expected[k] = trim(decodeTensor(t), mask);
        oracles.set(name, { meta, mask, expected, inputsUrl: `${location.origin}${prefix}.inputs.safetensors`, wantFrames: 2 * meta.numSteps + 2 });
      }
      return oracles.get(name);
    };

    const gpuForCpu = new Map(); // case name → WebGPU generate() frames, for the CPU-JS comparison
    const variants = [{ label: 'shader-f16 on', f16: 'auto' }];
    if (cfg.f16Off) variants.push({ label: 'shader-f16 off', f16: false });
    for (const v of variants) {
      const label = v.f16 === 'auto' && !kit.hasF16() ? 'shader-f16 off (adapter lacks it)' : v.label;
      if (v.f16 === false && !kit.hasF16()) continue; // already the only path on this adapter
      const device = await kit.requestDevice({ f16: v.f16 });
      let engine;
      try {
        const [e, loadMs] = await kit.timed(() => gpuMod.createBoltzGenEngine({ baseUrl, precision, device, cache: 'none', read }));
        engine = e;
        kit.log(`[boltzgen] ${variant}/${precision} ${label}: bundle loaded in ${(loadMs / 1000).toFixed(1)} s`);
        for (const name of gpuCases) {
          const o = await oracleOf(name);
          const condition = `${variant} · ${name}`;
          try {
            const [res, runMs] = await kit.timed(() => engine.run({ inputsUrl: o.inputsUrl, numSteps: o.meta.numSteps, recyclingSteps: o.meta.recyclingSteps ?? 0 }));
            const actual = {};
            for (const k of ['atom_coords', ...res.structure.trajectory.map((r) => r.ref), ...res.structure.denoised.map((r) => r.ref)]) actual[k] = trim(res.outputs[k], o.mask);
            compare({ condition: `${condition} · run(oracle inputs) · ${label}`, precision: P, backend: 'webgpu', oracle: 'pytorch', actual, expected: o.expected, wantFrames: o.wantFrames, ms: runMs });
          } catch (err) {
            kit.fail({ condition: `${condition} · run(oracle inputs) · ${label}`, precision: P, backend: 'webgpu', oracle: 'pytorch', reason: String(err?.message ?? err) });
          }
          try {
            const [gen, genMs] = await kit.timed(async () => engine.generate(await generateOptions(o.meta)));
            const actual = framesOfGenerate(gen);
            compare({ condition: `${condition} · generate(plugin call) · ${label}`, precision: P, backend: 'webgpu', oracle: 'pytorch', actual, expected: o.expected, wantFrames: o.wantFrames, ms: genMs, note: `${gen.nAtoms} atoms` });
          } catch (err) {
            kit.fail({ condition: `${condition} · generate(plugin call) · ${label}`, precision: P, backend: 'webgpu', oracle: 'pytorch', reason: String(err?.message ?? err) });
          }
        }
        if (v.f16 === 'auto') {
          for (const r of cpuRef) gpuForCpu.set(r.name, framesOfGenerate(await engine.generate(await generateOptions(r.meta))));
        }
      } finally {
        engine?.destroy();
        device.destroy();
      }
    }

    if (cpuRef.length || cpuAnchor.length) {
      const cpu = await cpuMod.createBoltzGenCPUEngine({ baseUrl, precision, cache: 'none', read });
      try {
        // Anchor first: the CPU-JS engine itself against PyTorch.
        for (const name of cpuAnchor) {
          const o = await oracleOf(name);
          const [gen, ms] = await kit.timed(async () => cpu.generate(await generateOptions(o.meta)));
          compare({ condition: `${variant} · ${name} · generate · cpu-js anchor`, precision: P, backend: 'cpu-js', oracle: 'pytorch', actual: framesOfGenerate(gen), expected: o.expected, wantFrames: o.wantFrames, ms });
        }
        for (const r of cpuRef) {
          const gpu = gpuForCpu.get(r.name);
          if (!gpu) continue;
          const [gen, ms] = await kit.timed(async () => cpu.generate(await generateOptions(r.meta)));
          compare({ condition: `${variant} · ${r.name} · generate(plugin call) · shader-f16 on`, precision: P, backend: 'webgpu', oracle: 'cpu-js', actual: gpu, expected: framesOfGenerate(gen), wantFrames: 2 * r.meta.numSteps + 2, ms, note: `cpu-js ${(ms / 1000).toFixed(0)} s` });
        }
      } finally {
        cpu.destroy();
      }
    }
    kept?.clear();
    oracles.clear();
  }
}
