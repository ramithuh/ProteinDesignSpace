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
export const BIOEMU2_MODES = ['equilibrium', 'structure'] as const;
export type Bioemu2Mode = (typeof BIOEMU2_MODES)[number];
