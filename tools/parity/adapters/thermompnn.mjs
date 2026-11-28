// ThermoMPNN parity: the vendored WebGPU ΔΔG engine (web/static/vendor/thermompnn) against the frozen
// per-precision PyTorch oracles of thermompnn-webgpu (fixtures/oracle_<case>_<precision>.{json,bin},
// one full trace set per case of fixtures/cases.json):
//   monomer (small.pdb, 12 res) · medium (76 res) · multichain (complex.pdb) · chain-selection
//   (complex.pdb restricted to chain B) · residue edge cases (stress.pdb) · full-length (full.pdb,
//   194 res, ΔΔG only), each additionally through the mmCIF parser where the fixture set has a
//   `same_as` CIF twin (same oracle, different input path).
// Every shipped precision has its own PyTorch run, so all three are compared at the same bound.
// Rows are recorded for the WebGPU engine on a shader-f16 device (useF16 on and off — the engine's
// two distinct kernel families), on a device without shader-f16, and for the vendored CPU-JS engine,
// which is anchored against the same PyTorch oracles.
//
// Engines are built the way thermompnn.worker.ts builds them: createThermoMPNNEngine({ baseUrl,
// precision, cache: 'none', useF16: true }) / createThermoMPNNCPU({ baseUrl, precision }).
//
// Isomorphic file: served to the page as /parity/adapters/thermompnn.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
// thermompnn-webgpu/test/browser-suite.js and test/cpu.test.mjs both assert relRMS < 1e-4 on every
// traced tensor at every precision, exact equality for the integer traces, and exact agreement
// between targeted mode and the corresponding full-scan ΔΔG entry.
const TOL = 1e-4;
// cases.json entries exercised here, in ascending cost. `oracle` is the fixture stem (CIF twins reuse
// the PDB case's oracle through `same_as`), `chains` is what predict() is given.
const CASES = [
  { id: 'monomer', input: 'small.pdb', oracle: 'monomer', condition: 'monomer' },
  { id: 'monomer_cif', input: 'small.cif', oracle: 'monomer', condition: 'monomer · mmCIF input' },
  { id: 'residue_edge_cases', input: 'stress.pdb', oracle: 'residue_edge_cases', condition: 'residue edge cases' },
  { id: 'multichain', input: 'complex.pdb', oracle: 'multichain', condition: 'multichain' },
  { id: 'multichain_cif', input: 'complex.cif', oracle: 'multichain', condition: 'multichain · mmCIF input' },
  { id: 'chain_selection', input: 'complex.pdb', oracle: 'chain_selection', chains: ['B'], condition: 'chain-selection (chain B)' },
  { id: 'chain_selection_cif', input: 'complex.cif', oracle: 'chain_selection', chains: ['Beta'], condition: 'chain-selection · mmCIF input' },
  { id: 'medium', input: 'medium.pdb', oracle: 'medium', condition: 'medium (76 residues)' },
  // full.pdb's oracle holds ΔΔG only (no intermediates), which is what the sibling suite checks too.
  { id: 'full_length', input: 'full.pdb', oracle: 'full_length', condition: 'full-length (194 residues)', ddgOnly: true },
];
const CPU_CASES = new Set(['monomer', 'monomer_cif', 'multichain', 'chain_selection']);

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'thermompnn-webgpu');
  const oracle = 'in thermompnn-webgpu: .venv/bin/python tools/dump_oracle.py';
  const weights = 'in thermompnn-webgpu: .venv/bin/python tools/download_weights.py && .venv/bin/python tools/export_thermompnn.py';
  const stems = [...new Set(CASES.map((c) => c.oracle))];
  return {
    mounts: { '/thermompnn/': root },
    requires: [
      { path: env.join(root, 'fixtures/cases.json'), hint: oracle },
      ...stems.flatMap((s) => PRECISIONS.flatMap((p) => ['json', 'bin'].map((ext) => ({ path: env.join(root, `fixtures/oracle_${s}_${p}.${ext}`), hint: oracle })))),
      ...[...new Set(CASES.map((c) => c.input))].map((f) => ({ path: env.join(root, 'fixtures', f), hint: oracle })),
      ...PRECISIONS.map((p) => ({ path: env.join(root, 'weights/default', p, 'manifest.json'), hint: weights })),
    ],
    timeoutMs: 35 * 60_000,
  };
}

async function loadOracle(kit, stem) {
  const meta = await kit.fetchJson(`/thermompnn/fixtures/oracle_${stem}.json`);
  const bin = await kit.fetchBuffer(`/thermompnn/fixtures/oracle_${stem}.bin`);
  const traces = {};
  for (const [name, t] of Object.entries(meta.tensors)) {
    traces[name] = new (t.dtype === 'I32' ? Int32Array : Float32Array)(bin, t.offset, t.byteLength / 4);
  }
  return { meta, traces };
}

const mismatches = (a, b) => {
  if (a.length !== b.length) return Math.max(a.length, b.length);
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
  return n;
};

export async function page(kit) {
  const gpuMod = await import('/vendor/thermompnn/webgpu/index.js?v=4');
  const cpuMod = await import('/vendor/thermompnn/cpu/index.js');
  const { relRMS } = kit.metrics;

  const texts = {};
  for (const c of CASES) texts[c.input] ??= await kit.fetchText(`/thermompnn/fixtures/${c.input}`);
  const oracles = {};
  for (const stem of new Set(CASES.map((c) => c.oracle))) {
    for (const p of PRECISIONS) oracles[`${stem}_${p}`] = await loadOracle(kit, `${stem}_${p}`);
  }

  /**
   * One case against its PyTorch oracle: ΔΔG (with the per-residue argmax of the 20 substitutions),
   * the worst relRMS over every traced tensor, exact equality for the integer traces, and the
   * targeted-mutation path agreeing with the full scan.
   */
  async function runCase(engine, c, { precision, backend, tag }) {
    const condition = tag(c.condition);
    if (!kit.want(condition, precision)) return;
    const { traces } = oracles[`${c.oracle}_${precision}`];
    const options = { ...(c.chains ? { chains: c.chains } : {}), returnIntermediates: !c.ddgOnly };
    const [actual, ms] = await kit.timed(() => engine.predict(texts[c.input], options));

    const extra = {};
    const thresholds = { relRMS: TOL, top1Match: 1 };
    if (!c.ddgOnly) {
      let worst = 0;
      let worstName = '';
      let intMismatch = 0;
      let missing = 0;
      for (const [name, expected] of Object.entries(traces)) {
        const got = actual.intermediates?.[name];
        if (!got) {
          missing++;
          continue;
        }
        if (expected instanceof Int32Array) intMismatch += mismatches(got, expected);
        const e = relRMS(got, expected);
        if (e > worst) [worst, worstName] = [e, name];
      }
      Object.assign(extra, { traceWorstRelRMS: worst, missingTraces: missing, intTraceMismatch: intMismatch });
      Object.assign(thresholds, { traceWorstRelRMS: TOL, missingTraces: 0, intTraceMismatch: 0 });

      // Targeted mode must return exactly the full-scan entry (mutation to A) and 0 for the wildtype.
      const r = actual.residues.find((x) => x.aa !== 'X');
      const targeted = await engine.predict(texts[c.input], {
        ...(c.chains ? { chains: c.chains } : {}),
        mode: 'targeted',
        mutations: [{ chain: r.chain, number: r.number, ins: r.ins, wildtype: r.aa, mutation: 'A' }, { index: r.index, mutation: r.aa }],
      });
      Object.assign(extra, { targetedMismatch: (targeted.scores[0] === actual.ddg[r.index * 20] ? 0 : 1) + (targeted.scores[1] === 0 ? 0 : 1) });
      thresholds.targetedMismatch = 0;
    }
    kit.record({ condition, precision, backend, oracle: 'pytorch', actual: actual.ddg, expected: traces.ddg, classes: 20, metrics: extra, thresholds, ms });
  }

  // --- vendored CPU-JS engine, anchored on the same PyTorch oracles -------------------------------
  for (const precision of PRECISIONS) {
    const cases = CASES.filter((c) => CPU_CASES.has(c.id));
    if (!cases.some((c) => kit.want(`${c.condition} · cpu-js`, precision))) continue;
    const engine = await cpuMod.createThermoMPNNCPU({ baseUrl: '/thermompnn/weights/default', precision });
    try {
      for (const c of cases) await runCase(engine, c, { precision, backend: 'cpu-js', tag: (s) => `${s} · cpu-js` });
    } finally {
      engine.destroy();
    }
  }

  // --- WebGPU -------------------------------------------------------------------------------------
  const variants = [];
  if (kit.hasF16()) {
    variants.push({ label: 'shader-f16 on · f32 kernels', f16Device: true, useF16: false });
    // The plugin always asks for useF16: true, but shaders.js only emits `enable f16` kernels for F16
    // weight tensors (`half = dtype === 'F16' && useF16`), so the second kernel family exists for the
    // fp16 bundle alone — running it at fp32/int8 would re-run the identical f32 shaders.
    variants.push({ label: 'shader-f16 on · f16 kernels', f16Device: true, useF16: true, onlyPrecision: 'fp16' });
  } else {
    kit.skip({ condition: 'all cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  }
  variants.push({ label: 'shader-f16 off', f16Device: false, useF16: true, subset: true });

  for (const v of variants) {
    const device = await kit.requestDevice({ f16: v.f16Device });
    try {
      for (const precision of PRECISIONS) {
        if (v.onlyPrecision && v.onlyPrecision !== precision) continue;
        // The no-f16 device repeats only the cheapest case per precision: same kernels, different
        // device feature set, and weight loading dominates the cost here.
        const cases = v.subset ? CASES.filter((c) => c.id === 'monomer' || c.id === 'multichain') : CASES;
        const tag = (s) => `${s} · ${v.label}`;
        if (!cases.some((c) => kit.want(tag(c.condition), precision))) continue;
        const engine = await gpuMod.createThermoMPNNEngine({ baseUrl: '/thermompnn/weights/default', precision, cache: 'none', device, useF16: v.useF16 });
        try {
          if (v.useF16 && v.f16Device && !engine.useF16) throw new Error('engine did not enable its shader-f16 kernels on an f16 device');
          for (const c of cases) await runCase(engine, c, { precision, backend: 'webgpu', tag });
          const mem = engine.memoryUsage();
          if (mem.transientBuffers !== 0) kit.fail({ condition: tag('transient buffer leak'), precision, backend: 'webgpu', reason: `${mem.transientBuffers} transient buffers still live after inference` });
        } finally {
          engine.destroy();
        }
      }
    } finally {
      device.destroy();
    }
  }
}
