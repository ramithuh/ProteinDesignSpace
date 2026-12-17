/**
 * Physical constants and element tables for AIMNet2 (wB97M-D3).
 *
 * Units throughout the runtime: energies in eV, lengths in angstrom, charges in e,
 * forces in eV/angstrom. The numerical values are the ones upstream aimnet uses, so
 * they must not be "improved" to newer CODATA digits.
 */

/** Hartree in eV (upstream aimnet value). */
export const HARTREE = 27.211386024367243;
/** Bohr radius in angstrom (upstream aimnet value). */
export const BOHR = 0.5291772105638411;
/**
 * Coulomb constant for a sum over ORDERED pairs i != j, in eV*angstrom:
 * E = KC * sum_{i != j} q_i q_j / d_ij, i.e. KC = (Hartree * Bohr) / 2 = 14.3996 / 2.
 */
export const KC = 0.5 * HARTREE * BOHR;
/** 1 eV in kcal/mol. */
export const EV_TO_KCAL_MOL = 23.060547830619026;

/** Atomic numbers the wB97M-D3 model was trained on. Everything else must be rejected. */
export const IMPLEMENTED_SPECIES = Object.freeze([1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53]);

/** Neural-network (AEV) cutoff in angstrom. */
export const NN_CUTOFF = 5.0;

/** DFT-D3(BJ) defaults for wB97M-D3 as evaluated by upstream (nvalchemiops conventions). */
export const D3_DEFAULTS = Object.freeze({
  s6: 1.0,
  s8: 0.3908,
  a1: 0.566,
  a2: 3.128,
  /** Pair cutoff in angstrom. */
  cutoff: 15.0,
  /** Fraction of the cutoff over which pairs are switched off (12 -> 15 angstrom). */
  smoothing: 0.2,
});

/** Element symbols indexed by atomic number (index 0 is a placeholder). */
export const ELEMENT_SYMBOLS = Object.freeze([
  "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
  "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
  "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe",
  "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
  "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
]);

const SYMBOL_TO_Z = new Map(ELEMENT_SYMBOLS.map((s, z) => [s.toUpperCase(), z]));
SYMBOL_TO_Z.delete("X");
SYMBOL_TO_Z.set("D", 1); // deuterium / tritium are hydrogen for the potential
SYMBOL_TO_Z.set("T", 1);

/**
 * Element symbol -> atomic number (case-insensitive, "CL" and "Cl" both work).
 * Throws on anything that is not a known element symbol.
 */
export function symbolToZ(symbol) {
  const z = SYMBOL_TO_Z.get(String(symbol).trim().toUpperCase());
  if (z === undefined) throw new Error(`Unknown element symbol "${symbol}"`);
  return z;
}

/** Atomic number -> element symbol. Throws when Z is outside the table. */
export function zToSymbol(z) {
  const s = Number.isInteger(z) && z > 0 ? ELEMENT_SYMBOLS[z] : undefined;
  if (s === undefined) throw new Error(`No element symbol for atomic number ${z}`);
  return s;
}

/** True when the wB97M-D3 model has parameters for atomic number `z`. */
export function isImplementedSpecies(z) {
  return IMPLEMENTED_SPECIES.includes(z);
}
