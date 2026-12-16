// Option validation, result assembly and export helpers shared by every backend.
export const TRACE_NAMES = [
  "E_idx",
  "E",
  "enc_0_hV",
  "enc_0_hE",
  "enc_1_hV",
  "enc_1_hE",
  "enc_2_hV",
  "enc_2_hE",
  "dec_0_hV",
  "dec_1_hV",
  "dec_2_hV",
  "logits",
  "log_probs",
];
export const DEFAULT_MC_SAMPLES = 20; // run_stabddg.py --mc_samples
export const DEFAULT_NOISE_LEVEL = 0.1; // run_stabddg.py --noise_level
export const MAX_MC_SAMPLES = 1000;
const f = Math.fround;

// Normalizes the options of predictBinding / predictStability.
export function validateRunOptions(options = {}) {
  const {
    mcSamples,
    noiseLevel = DEFAULT_NOISE_LEVEL,
    antithetic = true,
    seed,
    schedule,
    returnIntermediates = false,
    signal,
    onProgress,
  } = options;
  if (schedule !== undefined && (!Array.isArray(schedule) || !schedule.length))
    throw new Error("schedule must be a nonempty array with one entry per MC sample");
  if (schedule?.some((entry) => !entry || typeof entry !== "object"))
    throw new Error("schedule entries must be objects");
  const samples = mcSamples ?? schedule?.length ?? DEFAULT_MC_SAMPLES;
  if (!Number.isSafeInteger(samples) || samples < 1 || samples > MAX_MC_SAMPLES)
    throw new Error(`mcSamples must be an integer in [1, ${MAX_MC_SAMPLES}]`);
  if (schedule && schedule.length !== samples)
    throw new Error(
      `schedule has ${schedule.length} entries but mcSamples is ${samples}`,
    );
  if (typeof noiseLevel !== "number" || !Number.isFinite(noiseLevel) || noiseLevel < 0)
    throw new Error("noiseLevel must be a finite number >= 0");
  if (typeof antithetic !== "boolean")
    throw new Error("antithetic must be a boolean");
  if (seed !== undefined && (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff))
    throw new Error("seed must be an integer in [0, 2^32)");
  let keep = false;
  if (Array.isArray(returnIntermediates)) {
    for (const name of returnIntermediates)
      if (!TRACE_NAMES.includes(name))
        throw new Error(
          `Unknown intermediate "${name}" (known: ${TRACE_NAMES.join(", ")})`,
        );
    keep = new Set(returnIntermediates);
  } else if (typeof returnIntermediates === "boolean") keep = returnIntermediates;
  else throw new Error("returnIntermediates must be a boolean or a list of names");
  if (onProgress !== undefined && typeof onProgress !== "function")
    throw new Error("onProgress must be a function");
  return {
    samples,
    noiseLevel,
    antithetic,
    seed: seed ?? Math.floor(Math.random() * 4294967296),
    schedule,
    keep,
    signal,
  };
}

// Mean and sample standard deviation over MC samples, per mutant.
function stats(rows, N) {
  const mean = new Float32Array(N),
    std = new Float32Array(N);
  for (let n = 0; n < N; n++) {
    let sum = 0;
    for (const row of rows) sum += row[n];
    const m = sum / rows.length;
    let ss = 0;
    for (const row of rows) ss += (row[n] - m) ** 2;
    mean[n] = m;
    std[n] = rows.length > 1 ? Math.sqrt(ss / (rows.length - 1)) : 0;
  }
  return { mean, std };
}
const describe = (s) => ({
  chains: s.chains.slice(),
  length: s.length,
  sequence: s.sequence,
  chainSeqs: { ...s.chainSeqs },
  residues: s.residues,
  mask: s.mask,
});
const common = (mutants, run, timingMs) => ({
  mutations: mutants.map((m) => m.label),
  mutants,
  mcSamples: run.samples,
  noiseLevel: run.antithetic ? run.noiseLevel : 0,
  antithetic: run.antithetic,
  seed: run.seed,
  scheduled: Boolean(run.schedule),
  timingMs,
});
// samples[s] = { complex, binder1, binder2 } each { wtDG, mutDG, ddG }.
export function bindingResult(prepared, mutants, samples, run, timingMs) {
  const N = mutants.length,
    fold = (name) => samples.map((s) => s[name].ddG),
    // StaBddG.binding_ddG: complex - (binder1 + binder2), in float32 like upstream.
    raw = samples.map((s) =>
      Float32Array.from(
        { length: N },
        (_, n) => s.complex.ddG[n] - f(s.binder1.ddG[n] + s.binder2.ddG[n]),
      ),
    ),
    rawStats = stats(raw, N),
    negate = (a) => a.map((v) => -v);
  const result = {
    mode: "binding",
    ...common(mutants, run, timingMs),
    chains: prepared.chains,
    // run_stabddg.py output: -mean over MC samples; negative = stabilizing.
    ddg: negate(rawStats.mean),
    ddgStd: rawStats.std,
    // Model-native sign (positive = stabilizing), mean over MC samples.
    rawBindingDdG: rawStats.mean,
    complexDdG: stats(fold("complex"), N).mean,
    binder1DdG: stats(fold("binder1"), N).mean,
    binder2DdG: stats(fold("binder2"), N).mean,
    // Same sign as `ddg`: ddg is the mean of these rows.
    perSampleDdG: raw.map(negate),
    perSample: {
      rawBindingDdG: raw,
      complexDdG: fold("complex"),
      binder1DdG: fold("binder1"),
      binder2DdG: fold("binder2"),
    },
    structures: {
      complex: describe(prepared.complex),
      binder1: describe(prepared.binder1),
      binder2: describe(prepared.binder2),
    },
  };
  if (run.keep) {
    raw.forEach((row, s) => (run.intermediates[`s${s}.binding_ddG`] = row));
    run.intermediates.binding_ddG_mean = result.rawBindingDdG;
    run.intermediates.prediction = result.ddg;
    result.intermediates = run.intermediates;
  }
  return result;
}
// samples[s] = { domain: { wtDG, mutDG, ddG } }
export function stabilityResult(prepared, mutants, samples, run, timingMs) {
  const N = mutants.length,
    fold = samples.map((s) => s.domain.ddG),
    foldStats = stats(fold, N),
    negate = (a) => a.map((v) => -v);
  const result = {
    mode: "stability",
    ...common(mutants, run, timingMs),
    // StaBddG.folding_ddG = mut_dG - wt_dG (positive = stabilizing), MC mean.
    foldingDdG: foldStats.mean,
    foldingDdGStd: foldStats.std,
    // Conventional sign, ddg = -foldingDdG: negative = stabilizing, like the
    // binding `ddg`.
    ddg: negate(foldStats.mean),
    ddgStd: foldStats.std,
    perSampleFoldingDdG: fold,
    perSampleDdG: fold.map(negate),
    perSample: {
      foldingDdG: fold,
      wtDG: Float32Array.from(samples, (s) => s.domain.wtDG),
      mutDG: samples.map((s) => s.domain.mutDG),
    },
    structures: { domain: describe(prepared.domain) },
  };
  if (run.keep) {
    run.intermediates["domain.folding_ddG_mean"] = result.foldingDdG;
    result.intermediates = run.intermediates;
  }
  return result;
}

// ---- formatting / export ----------------------------------------------------------
export function formatDdG(value, digits = 3) {
  if (!Number.isFinite(value)) return "n/a";
  const s = Math.abs(value).toFixed(digits);
  return (Number(s) === 0 ? "" : value < 0 ? "-" : "+") + s;
}
// One plain object per mutant, in input order.
export function toRows(result) {
  return result.mutations.map((mutation, n) =>
    result.mode === "binding"
      ? {
          mutation,
          ddG: result.ddg[n],
          ddG_std: result.ddgStd[n],
          raw_binding_ddG: result.rawBindingDdG[n],
          complex_folding_ddG: result.complexDdG[n],
          binder1_folding_ddG: result.binder1DdG[n],
          binder2_folding_ddG: result.binder2DdG[n],
          mc_samples: result.mcSamples,
        }
      : {
          mutation,
          ddG: result.ddg[n],
          ddG_std: result.ddgStd[n],
          folding_ddG: result.foldingDdG[n],
          mc_samples: result.mcSamples,
        },
  );
}
const csv = (x) => {
  const s = String(x);
  return /[",\n\r]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
};
export function toCSV(result) {
  const rows = toRows(result),
    columns = Object.keys(rows[0]);
  return (
    [columns, ...rows.map((row) => columns.map((c) => row[c]))]
      .map((row) => row.map(csv).join(","))
      .join("\n") + "\n"
  );
}
// Mutants sorted from most stabilizing (most negative ddG) to most destabilizing.
export function rankMutants(result) {
  return toRows(result).sort((a, b) => a.ddG - b.ddG);
}
