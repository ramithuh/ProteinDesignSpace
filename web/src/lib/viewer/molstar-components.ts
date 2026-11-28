/**
 * Viewer-side partition of a Mol* structure into the components MolSuperposeViewer draws:
 * polymer (cartoon / primary rep), ligand (ball-and-stick), metal / halide ion (small spheres)
 * and water (not drawn).
 *
 * Replaces Mol*'s static `ligand` / `non-standard` / `ion` components:
 * - Mol*'s CCD-derived `IonNames` puts polyatomic species (OAA, ACT, PO4, PER, ATH) into `ion`.
 * - Saccharides (FBP, RIB, CAP) and lipids (APC) land in `branched` / `lipid`, which were never built.
 * - PDB-format cofactors that Mol* folds into the polymer entity (FAD, U5P, DAL, ORN, ...) only
 *   showed up via `non-standard`, and still received the polymer cartoon color.
 *
 * Kept free of runtime Mol* imports so the viewer can keep lazy-loading Mol*: callers pass in
 * `MolScriptBuilder`.
 */
import {
  MODIFIED_AMINO_ACID_RESNAMES,
  MONOATOMIC_ION_RESNAMES,
  NUCLEIC_ACID_RESNAMES,
  STANDARD_AA_RESNAMES,
} from '$lib/protein-ops/hetatm-policy';
import type { Bond, StructureElement } from 'molstar/lib/mol-model/structure';
import type { MolScriptBuilder } from 'molstar/lib/mol-script/language/builder';
import type { Expression } from 'molstar/lib/mol-script/language/expression';
import type { Color } from 'molstar/lib/mol-util/color';

/** Free AME substrate (1C0P ornithine), never a covalently linked polymer residue. */
const FREE_LIGAND_MODIFIED_AA: ReadonlySet<string> = new Set(['ORN']);

/**
 * Amino-acid residue names kept in the polymer when they sit on a `polymer` entity: the 20
 * standard L-amino acids, UNK, and linked modified residues (MSE, SEP, TPO, PTR, KCX, SEC, PYL,
 * CSO, caps ...) so crystal structures with selenomethionine or PTMs keep a continuous ribbon.
 */
export const PROTEIN_POLYMER_RESNAMES: ReadonlySet<string> = new Set([
  ...STANDARD_AA_RESNAMES,
  'UNK',
  ...[...MODIFIED_AMINO_ACID_RESNAMES].filter((c) => !FREE_LIGAND_MODIFIED_AA.has(c)),
]);

/** Every residue name kept in the polymer component of a `polymer` entity. */
export const POLYMER_RESIDUE_NAMES: ReadonlySet<string> = new Set([
  ...PROTEIN_POLYMER_RESNAMES,
  ...NUCLEIC_ACID_RESNAMES,
]);

export interface ViewerComponentExpressions {
  /** `polymer` entities restricted to {@link POLYMER_RESIDUE_NAMES}. */
  polymerExpr: Expression;
  /**
   * Non-polymer / branched (non-water, non-metal) residues, plus cofactors Mol* folded into a
   * `polymer` entity (any name outside {@link POLYMER_RESIDUE_NAMES}).
   */
  ligandExpr: Expression;
  /** Monoatomic metal / halide ions on non-polymer entities (RNA uracil `U` is never uranium). */
  metalExpr: Expression;
  waterExpr: Expression;
}

/**
 * Build the four disjoint component expressions. Together they cover every atom exactly once:
 * a `polymer` entity residue is polymer or ligand, a `water` entity is water, and anything else
 * is metal or ligand.
 */
export function buildViewerComponentExpressions(
  MS: typeof MolScriptBuilder,
): ViewerComponentExpressions {
  const entityType = MS.ammp('entityType');
  const compId = MS.ammp('label_comp_id');
  const isPolymerEntity = MS.core.rel.eq([entityType, 'polymer']);
  const isWaterEntity = MS.core.rel.eq([entityType, 'water']);
  const isHeteroEntity = MS.core.logic.and([
    MS.core.rel.neq([entityType, 'polymer']),
    MS.core.rel.neq([entityType, 'water']),
  ]);
  const isPolymerResidueName = MS.core.set.has([MS.set(...POLYMER_RESIDUE_NAMES), compId]);
  const isMetalName = MS.core.set.has([MS.set(...MONOATOMIC_ION_RESNAMES), compId]);

  const polymerExpr = MS.struct.generator.atomGroups({
    'entity-test': isPolymerEntity,
    'residue-test': isPolymerResidueName,
  });
  const metalExpr = MS.struct.generator.atomGroups({
    'entity-test': isHeteroEntity,
    'residue-test': isMetalName,
  });
  const waterExpr = MS.struct.generator.atomGroups({ 'entity-test': isWaterEntity });
  // Each branch is unioned first so merge() combines two structures instead of hashing
  // per-atom singletons.
  const ligandExpr = MS.struct.combinator.merge([
    MS.struct.modifier.union([
      MS.struct.generator.atomGroups({
        'entity-test': isHeteroEntity,
        'residue-test': MS.core.logic.not([isMetalName]),
      }),
    ]),
    MS.struct.modifier.union([
      MS.struct.generator.atomGroups({
        'entity-test': isPolymerEntity,
        'residue-test': MS.core.logic.not([isPolymerResidueName]),
      }),
    ]),
  ]);
  return { polymerExpr, ligandExpr, metalExpr, waterExpr };
}

/**
 * Count residues in a Mol* component (e.g. the `pds-polymer` component) by walking its atomic
 * units. Unlike `Structure.polymerResidueCount`, which counts N−1 for gap-separated residues
 * (a 1-residue crop reads 0), this is exact for discontiguous crops, and because it counts the
 * polymer component it excludes cofactors Mol* folded into the polymer entity.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function countPolymerResidues(polyComp: any): number {
  const units = polyComp?.data?.units;
  if (!units) return 0;
  let n = 0;
  for (const u of units) {
    // Unit.Kind.Atomic = 0 (coarse sphere / gaussian units carry no residue segments)
    if (u?.kind !== 0 || !(u.elements?.length > 0)) continue;
    const residueIndex = u.residueIndex ?? u.model?.atomicHierarchy?.residueAtomSegments?.index;
    if (!residueIndex) continue;
    // Unit elements are sorted and residues are contiguous atom ranges, so each change of
    // residue index starts a new distinct residue.
    const elements = u.elements;
    let prev = -1;
    for (let i = 0; i < elements.length; i++) {
      const ri = residueIndex[elements[i]];
      if (ri !== prev) {
        n++;
        prev = ri;
      }
    }
  }
  return n;
}

export type PickedResidueKind = 'protein' | 'nucleic' | 'ligand';

/**
 * Classify a hovered / clicked residue. A residue on a `polymer` entity is only protein or
 * nucleic when its name is a polymer residue, so PDB-format cofactors that Mol* folds into the
 * polymer entity (FAD, U5P, DAL, ORN ...) are reported as ligands, matching what is drawn.
 */
export function classifyPickedResidue(rawEntityType: string, compId: string): PickedResidueKind {
  if (rawEntityType !== 'polymer') return 'ligand';
  const comp = compId.trim().toUpperCase();
  if (PROTEIN_POLYMER_RESNAMES.has(comp)) return 'protein';
  if (NUCLEIC_ACID_RESNAMES.has(comp)) return 'nucleic';
  return 'ligand';
}

/**
 * First atom under a Mol* hover / click pick, or `null` when the pick is not on a structure.
 *
 * Spheres, cartoons, spacefill and surfaces pick a `StructureElement.Loci`, but ball-and-stick
 * sticks and the dashed cartoon chain-gap links pick a `Bond.Loci`. Its first bond is the
 * directed half under the cursor, so `Bond.toFirstStructureElementLoci` yields the atom that
 * half-stick belongs to (the nearer residue on a peptide or ligand-protein link).
 */
export function resolvePickedLocation(
  loci: unknown,
  mol: { StructureElement: typeof StructureElement; Bond: typeof Bond },
): StructureElement.Location | null {
  let elementLoci: StructureElement.Loci;
  if (mol.Bond.isLoci(loci)) {
    if (mol.Bond.isLociEmpty(loci)) return null;
    elementLoci = mol.Bond.toFirstStructureElementLoci(loci);
  } else if (mol.StructureElement.Loci.is(loci)) {
    elementLoci = loci;
  } else {
    return null;
  }
  if (elementLoci.elements.length === 0) return null;
  return mol.StructureElement.Loci.getFirstLocation(elementLoci) ?? null;
}

/**
 * `element-symbol` color params with uniform carbons. Mol* only shallow-merges `colorParams`,
 * so the uniform sub-params must carry `saturation` / `lightness`: when omitted they stay
 * `undefined`, `Color.saturate` returns NaN, and every carbon renders black.
 */
export function uniformCarbonColorParams(value: Color) {
  return {
    carbonColor: { name: 'uniform' as const, params: { value, saturation: 0, lightness: 0 } },
  };
}
