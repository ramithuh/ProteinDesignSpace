// cg2all parity: the vendored Cα → all-atom engine (web/static/vendor/cg2all) against the PyTorch FP32
// forward of the unmodified huhlim/cg2all CalphaBasedModel / CalphaBasedModel-FIX
// (tools/cg2all/reference_forward.py), on the three parity inputs of tools/cg2all/make_parity_inputs.py:
// helix16 (16-aa ideal helix), crambin46 (1AB1 Cα trace, three SSBONDs), twochain (42 aa, two chains,
// a 14.6 Å break and a Zn HETATM).
//
// For every (variant × precision × input) it records
//   (A) WebGPU  → PyTorch : all-atom RMSD (Å, same frame, no superposition) over cg2all's output-atom mask,
//   (B) CPU-JS  → PyTorch : the vendored float64 fallback (cpu/index.js) against the same golden,
//   (C) WebGPU  → CPU-JS  : same weights on both sides, so this isolates the WGSL float32 path from the
//                           weight quantisation that (A) and (B) both carry.
// The engine is built and driven the way cg2all.worker.ts does it: loadWeights(base, { read }) →
// createCg2allEngine({ device, weights }) → prepareInput(pdb) → engine.predict(prep) →
// assemble(prep, out, { fixAtom, hydrogens }). The WGSL is float32-only (no shader-f16 path), so one
// device is enough; it is requested like the plugin does (shader-f16 enabled when available).
//
// Oracle = web/src/lib/__tests__/fixtures/cg2all-parity.json (tools/cg2all/build_test_fixture.py): it
// carries the input PDB text, the output-atom mask and the PyTorch coordinates R (nm) rounded to
// 5 significant digits, i.e. a noise floor of up to ~5e-4 Å RMSD — far below the gates used here.
//
// Isomorphic file: served to the page as /parity/adapters/cg2all.mjs — no Node imports.

const VARIANTS = ['ca', 'ca-fix'];
const INPUTS = ['helix16', 'crambin46', 'twochain'];
// Bounds of web/src/lib/__tests__/cg2all.test.ts ("cg2all full-network parity vs PyTorch"): all-atom RMSD
// in Å, and the number of residues whose secondary-structure argmax may differ (INT8 noise can flip one
// near-tied logit; fp16 none). An unquantised fp32 bundle is held to the fp16 bound (it has no own gate).
const RMSD_A = { fp32: 0.05, fp16: 0.05, int8: 0.15 };
const SS_FLIPS = { fp32: 0, fp16: 0, int8: 1 };
// ca-fix keeps the input Cα: cg2all.test.ts asserts toBeCloseTo(pos, 9) in nm → |Δ| < 5e-10 nm = 5e-9 Å.
const FIXED_CA_MAX_ABS_A = 5e-9;
const ATOMS = 24; // cg2all MAX_ATOM slots per residue

export function plan(env) {
  const penv = globalThis.process?.env ?? {};
  const weights = penv.CG2ALL_WEIGHTS_DIR ?? penv.CG2ALL_WEIGHTS ?? '/tmp/cg2all-weights';
  const fp32Alt = penv.CG2ALL_WEIGHTS_FP32 ?? '/tmp/cg2all-weights-fp32'; // layout of tools/cg2all/webgpu-parity.mjs
  const fixtures = env.join(env.repoRoot, 'web/src/lib/__tests__/fixtures');
  const exportCmd = (variant, extra = '') =>
    `python -I tools/cg2all/export_weights.py --ckpt ${variant === 'ca' ? 'CalphaBasedModel' : 'CalphaBasedModel-FIX'}.ckpt --variant ${variant} --out ${weights}/${variant}${extra} (checkpoints: https://zenodo.org/record/8393343; see tools/cg2all/README.md)`;
  // fp32 bundles are optional reference exports: run them when present, otherwise the page SKIPs them.
  const fp32 = {};
  for (const variant of VARIANTS) {
    if (env.exists(env.join(weights, variant, 'fp32/manifest.json'))) fp32[variant] = `/cg2all-weights/${variant}/fp32`;
    else if (env.exists(env.join(fp32Alt, variant, 'fp32/manifest.json'))) fp32[variant] = `/cg2all-weights-fp32/${variant}/fp32`;
    else fp32[variant] = null;
  }
  const mounts = { '/cg2all-weights/': weights, '/cg2all-fixture/': fixtures };
  if (Object.values(fp32).some((b) => b?.startsWith('/cg2all-weights-fp32/'))) mounts['/cg2all-weights-fp32/'] = fp32Alt;
  return {
    mounts,
    requires: [
      { path: env.join(fixtures, 'cg2all-parity.json'), hint: 'python -I tools/cg2all/build_test_fixture.py --inputs /tmp/cg2all-inputs --golden /tmp/cg2all-golden --manifest /tmp/cg2all-weights/ca/fp16/manifest.json --out web/src/lib/__tests__/fixtures/cg2all-parity.json (goldens: tools/cg2all/reference_forward.py, see tools/cg2all/README.md)' },
      ...VARIANTS.flatMap((variant) => ['fp16', 'int8'].flatMap((p) => ['manifest.json', 'weights.bin'].map((f) => ({ path: env.join(weights, variant, p, f), hint: exportCmd(variant) })))),
    ],
    args: { fp32, fp32Hint: Object.fromEntries(VARIANTS.map((v) => [v, exportCmd(v, ' --precisions fp32,fp16,int8')])) },
    timeoutMs: 20 * 60_000,
  };
}

export async function page(kit, args) {
  const gpuMod = await import('/vendor/cg2all/webgpu/index.js');
  const cpuMod = await import('/vendor/cg2all/cpu/index.js');
  const { AMINO_ACIDS } = await import('/vendor/cg2all/shared/constants.js');
  const fixture = await kit.fetchJson('/cg2all-fixture/cg2all-parity.json');

  // The plugin's device: shader-f16 optional (the cg2all WGSL never uses it).
  const device = await kit.requestDevice({ f16: 'auto' });

  /** Compact Å coordinates of the atoms the PyTorch golden defines (output_atom_mask, known residues). */
  const maskedAtoms = (c, prep) => {
    const idx = [];
    for (let i = 0; i < prep.n; i++) {
      if (AMINO_ACIDS[prep.residueType[i]] === 'UNK') continue;
      for (let a = 0; a < ATOMS; a++) if (c.mask[i * ATOMS + a] === '1') idx.push(i * ATOMS + a);
    }
    return idx;
  };
  const pick = (R, idx) => {
    const out = new Float64Array(idx.length * 3);
    idx.forEach((a, j) => {
      for (let k = 0; k < 3; k++) out[j * 3 + k] = 10 * R[a * 3 + k]; // nm → Å
    });
    return out;
  };
  const flips = (a, b) => {
    let n = a.length === b.length ? 0 : Math.max(a.length, b.length);
    for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) n++;
    return n;
  };
  const maxAbsDiff = (a, b) => {
    if (a.length !== b.length) return NaN;
    let m = 0;
    for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
    return m;
  };
  /** ca-fix only: largest |Cα_out − Cα_in| in Å (atom slot 1 is CA). */
  const fixedCaDrift = (prep, R) => {
    let m = 0;
    for (let i = 0; i < prep.n; i++) for (let k = 0; k < 3; k++) m = Math.max(m, 10 * Math.abs(R[(i * ATOMS + 1) * 3 + k] - prep.pos[3 * i + k]));
    return m;
  };

  try {
    for (const variant of VARIANTS) {
      for (const precision of ['fp32', 'fp16', 'int8']) {
        if (!kit.want(variant, precision) && !INPUTS.some((name) => kit.want(`${variant} · ${name}`, precision))) continue;
        const base = precision === 'fp32' ? args.fp32[variant] : `/cg2all-weights/${variant}/${precision}`;
        if (!base) {
          kit.skip({ condition: `${variant} · all inputs`, precision, reason: `no fp32 bundle (optional unquantised reference export) — ${args.fp32Hint[variant]}` });
          continue;
        }
        // loadWeights verifies byte length + SHA-256 of weights.bin against the manifest.
        const weights = await gpuMod.loadWeights(base, { read: (name) => kit.fetchBytes(`${base}/${name}`) });
        const fixAtom = Boolean(weights.manifest.fixAtom);
        if (weights.manifest.precision !== precision || weights.manifest.variant !== variant || fixAtom !== (variant === 'ca-fix')) {
          kit.fail({ condition: `${variant} · bundle identity`, precision, reason: `manifest at ${base} says variant=${weights.manifest.variant} precision=${weights.manifest.precision} fixAtom=${fixAtom}` });
          continue;
        }
        const engine = await gpuMod.createCg2allEngine({ device, weights });
        const cpuEngine = await cpuMod.createCg2allCpuEngine({ weights });
        const thresholds = { rmsd: RMSD_A[precision], ssFlips: SS_FLIPS[precision] };
        try {
          for (const name of INPUTS) {
            const condition = (s) => `${variant} · ${name} · ${s}`;
            if (!kit.want(condition(''), precision)) continue;
            const c = fixture.cases[name];
            const golden = c[variant];
            const prep = gpuMod.prepareInput(c.pdb);
            if (prep.n !== c.n || prep.e !== c.e) {
              kit.fail({ condition: condition('graph'), precision, reason: `graph mismatch: N=${prep.n} E=${prep.e}, PyTorch N=${c.n} E=${c.e}` });
              continue;
            }
            const idx = maskedAtoms(c, prep);
            const want = pick(golden.R, idx);
            const shape = `N=${prep.n} E=${prep.e} atoms=${idx.length}`;
            const fixedCa = (R) => (fixAtom ? { metrics: { fixedCaMaxAbs: fixedCaDrift(prep, R) }, thresholds: { fixedCaMaxAbs: FIXED_CA_MAX_ABS_A } } : { metrics: {}, thresholds: {} });

            // (A) WebGPU → PyTorch. max|Δs| / max|Δv| on the raw structure-module outputs are informational.
            const [out, ms] = await kit.timed(() => engine.predict(prep));
            const res = gpuMod.assemble(prep, out, { fixAtom, hydrogens: true });
            const gpuCa = fixedCa(res.R);
            kit.record({
              condition: condition('webgpu'), precision, backend: 'webgpu', oracle: 'pytorch',
              actual: pick(res.R, idx), expected: want, coords: true,
              metrics: { ssFlips: flips(res.ss, golden.ss), sMaxAbs: maxAbsDiff(out.s, golden.s), vMaxAbs: maxAbsDiff(out.v, golden.v), ...gpuCa.metrics },
              thresholds: { ...thresholds, ...gpuCa.thresholds }, note: shape, ms,
            });

            // (B) CPU-JS → PyTorch anchors the reference used in (C).
            const [cpuOut, cpuMs] = await kit.timed(() => cpuEngine.predict(prep));
            const cpuRes = cpuMod.assemble(prep, cpuOut, { fixAtom, hydrogens: true });
            const cpuCa = fixedCa(cpuRes.R);
            kit.record({
              condition: condition('cpu-js'), precision, backend: 'cpu-js', oracle: 'pytorch',
              actual: pick(cpuRes.R, idx), expected: want, coords: true,
              metrics: { ssFlips: flips(cpuRes.ss, golden.ss), sMaxAbs: maxAbsDiff(cpuOut.s, golden.s), vMaxAbs: maxAbsDiff(cpuOut.v, golden.v), ...cpuCa.metrics },
              thresholds: { ...thresholds, ...cpuCa.thresholds }, note: shape, ms: cpuMs,
            });

            // (C) WebGPU → CPU-JS, identical dequantised weights.
            kit.record({
              condition: condition('webgpu vs cpu-js'), precision, backend: 'webgpu', oracle: 'cpu-js',
              actual: pick(res.R, idx), expected: pick(cpuRes.R, idx), coords: true,
              metrics: { ssFlips: flips(res.ss, cpuRes.ss), sMaxAbs: maxAbsDiff(out.s, cpuOut.s), vMaxAbs: maxAbsDiff(out.v, cpuOut.v) },
              thresholds, note: shape, ms,
            });
          }
        } finally {
          engine.destroy();
          cpuEngine.destroy();
        }
      }
    }
  } finally {
    device.destroy();
  }
}
