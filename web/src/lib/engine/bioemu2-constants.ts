// BioEmu2 (LocalFold `bioemu2`) sampler dials shared by the registry, the effective-config
// resolver, the worker, and the inspector. Dependency-free so every layer can import it.

/** BioEmu2 step dial; 200 is the upstream sampler default, 50 is the denovo.run default. */
export const BIOEMU2_STEPS = [25, 50, 100, 200] as const;
export const BIOEMU2_UPSTREAM_STEPS = 200;
export const BIOEMU2_DEFAULT_STEPS = 50;
/** Trunk passes = recycles + 1; upstream runs 4 passes. */
export const BIOEMU2_DEFAULT_RECYCLES = 3;
export const BIOEMU2_MAX_RECYCLES = 3;
export const BIOEMU2_DEFAULT_SAMPLES = 5;
export const BIOEMU2_MAX_SAMPLES = 16;
export const BIOEMU2_MODES = ['equilibrium', 'structure', 'propagation'] as const;
export type Bioemu2Mode = (typeof BIOEMU2_MODES)[number];

// MD propagation (`bioemu2Mode: 'propagation'`): each trajectory starts at a supplied all-atom
// structure x0 and chains `propagationSteps` frames, each one lag time after the previous.
// In this mode `numSamples` counts independent trajectories.
export const BIOEMU2_DEFAULT_TRAJECTORIES = 1;
export const BIOEMU2_MAX_TRAJECTORIES = 8;
export const BIOEMU2_DEFAULT_PROPAGATION_STEPS = 5;
export const BIOEMU2_MAX_PROPAGATION_STEPS = 20;
export const BIOEMU2_DEFAULT_LAG_NS = 10;
export const BIOEMU2_LAG_PRESETS_NS = [1, 10, 100, 1000] as const;
/** The bundle's lag-time embedding (`dt_embed/taus`) spans 1 ps … 1 ms; lags outside it are refused. */
export const BIOEMU2_MIN_LAG_NS = 0.001;
export const BIOEMU2_MAX_LAG_NS = 1e6;

export function isBioemu2Mode(value: unknown): value is Bioemu2Mode {
  return BIOEMU2_MODES.some((m) => m === value);
}

/** True when a LocalFold node's params select BioEmu2 MD propagation (the template port then carries x0). */
export function isBioemu2PropagationParams(params: Record<string, unknown> | null | undefined): boolean {
  return String(params?.model ?? '').trim() === 'bioemu2' && params?.bioemu2Mode === 'propagation';
}

/** Compact lag label for node summaries and frame labels: 0.5 → `500ps`, 10 → `10ns`, 1000 → `1µs`. */
export function formatBioemu2LagNs(ns: number): string {
  const trim = (v: number) => String(Number(v.toPrecision(3)));
  if (!Number.isFinite(ns) || ns <= 0) return `${ns}ns`;
  if (ns < 1) return `${trim(ns * 1000)}ps`;
  if (ns < 1000) return `${trim(ns)}ns`;
  if (ns < 1e6) return `${trim(ns / 1000)}µs`;
  return `${trim(ns / 1e6)}ms`;
}
