import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CIF } from 'molstar/lib/mol-io/reader/cif';
import { parsePDB } from 'molstar/lib/mol-io/reader/pdb/parser';
import { trajectoryFromMmCIF } from 'molstar/lib/mol-model-formats/structure/mmcif';
import { trajectoryFromPDB } from 'molstar/lib/mol-model-formats/structure/pdb';
import { Structure, StructureElement, StructureSelection } from 'molstar/lib/mol-model/structure';
import { MolScriptBuilder as MS } from 'molstar/lib/mol-script/language/builder';
import type { Expression } from 'molstar/lib/mol-script/language/expression';
import { Script } from 'molstar/lib/mol-script/script';
import {
  ElementSymbolColorTheme,
  ElementSymbolColorThemeParams,
} from 'molstar/lib/mol-theme/color/element-symbol';
import { Color } from 'molstar/lib/mol-util/color';
import { ParamDefinition as PD } from 'molstar/lib/mol-util/param-definition';
import {
  buildViewerComponentExpressions,
  classifyPickedResidue,
  countPolymerResidues,
  POLYMER_RESIDUE_NAMES,
  uniformCarbonColorParams,
} from '$lib/viewer/molstar-components';
import { MONOATOMIC_ION_RESNAMES, NUCLEIC_ACID_RESNAMES } from '$lib/protein-ops/hetatm-policy';

// --- fixtures -------------------------------------------------------------------------------

type CifAtom = {
  entity: string;
  asym: string;
  comp: string;
  seq: number | '.';
  atom: string;
  el: string;
};

/** Minimal mmCIF with explicit `_entity.type` so uracil vs uranium and branched sugars are exact. */
function buildCif(entities: Array<[string, string]>, polySubtypes: Array<[string, string]>, atoms: CifAtom[]): string {
  const lines = ['data_test', 'loop_', '_entity.id', '_entity.type'];
  for (const [id, type] of entities) lines.push(`${id} ${type}`);
  lines.push('loop_', '_entity_poly.entity_id', '_entity_poly.type');
  for (const [id, type] of polySubtypes) lines.push(`${id} ${type}`);
  lines.push(
    'loop_',
    '_atom_site.group_PDB',
    '_atom_site.id',
    '_atom_site.type_symbol',
    '_atom_site.label_atom_id',
    '_atom_site.label_alt_id',
    '_atom_site.label_comp_id',
    '_atom_site.label_asym_id',
    '_atom_site.label_entity_id',
    '_atom_site.label_seq_id',
    '_atom_site.Cartn_x',
    '_atom_site.Cartn_y',
    '_atom_site.Cartn_z',
    '_atom_site.occupancy',
    '_atom_site.B_iso_or_equiv',
    '_atom_site.auth_seq_id',
    '_atom_site.auth_asym_id',
    '_atom_site.pdbx_PDB_model_num',
  );
  atoms.forEach((a, i) => {
    const polymer = entities.find(([id]) => id === a.entity)?.[1] === 'polymer';
    const group = polymer ? 'ATOM' : 'HETATM';
    const authSeq = a.seq === '.' ? 900 + i : a.seq;
    const atomId = a.atom.includes("'") ? `"${a.atom}"` : a.atom;
    lines.push(
      `${group} ${i + 1} ${a.el} ${atomId} . ${a.comp} ${a.asym} ${a.entity} ${a.seq} ${(i * 1.5).toFixed(3)} 0.000 0.000 1.00 20.00 ${authSeq} ${a.asym} 1`,
    );
  });
  return lines.join('\n') + '\n';
}

async function structureFromCif(text: string): Promise<Structure> {
  const parsed = await CIF.parseText(text).run();
  if (parsed.isError) throw new Error(parsed.message);
  const traj = await trajectoryFromMmCIF(parsed.result.blocks[0], parsed.result).run();
  return Structure.ofModel(traj.representative);
}

function pdbAtomLine(
  rec: 'ATOM  ' | 'HETATM',
  serial: number,
  name: string,
  resName: string,
  chain: string,
  resSeq: number,
  x: number,
  elem: string,
): string {
  const paddedName = name.length < 4 ? ` ${name}`.padEnd(4) : name.slice(0, 4);
  return (
    rec +
    String(serial).padStart(5) +
    ' ' +
    paddedName +
    ' ' +
    resName.padStart(3).slice(0, 3) +
    ' ' +
    chain +
    String(resSeq).padStart(4) +
    '    ' +
    x.toFixed(3).padStart(8) +
    (0).toFixed(3).padStart(8) +
    (0).toFixed(3).padStart(8) +
    '  1.00 20.00          ' +
    elem.padStart(2)
  );
}

/** Backbone-only ALA residues at the given sequence numbers (gaps make a discontiguous crop). */
function alaResidues(chain: string, seqIds: number[], startSerial = 1): { lines: string[]; next: number } {
  const lines: string[] = [];
  let s = startSerial;
  for (const r of seqIds) {
    const x0 = r * 3.8;
    lines.push(pdbAtomLine('ATOM  ', s++, 'N', 'ALA', chain, r, x0, 'N'));
    lines.push(pdbAtomLine('ATOM  ', s++, 'CA', 'ALA', chain, r, x0 + 1.45, 'C'));
    lines.push(pdbAtomLine('ATOM  ', s++, 'C', 'ALA', chain, r, x0 + 2.45, 'C'));
    lines.push(pdbAtomLine('ATOM  ', s++, 'O', 'ALA', chain, r, x0 + 2.9, 'O'));
  }
  return { lines, next: s };
}

/** Ribose-bearing cofactor: Mol*'s PDB parser infers 'rna linking' and folds it into the polymer entity. */
function dhzLigand(chain: string, resSeq: number, startSerial: number): string[] {
  const atoms: Array<[string, string]> = [
    ["C4'", 'C'], ["C3'", 'C'], ["O3'", 'O'], ["C2'", 'C'], ["O2'", 'O'], ["C1'", 'C'],
    ["O4'", 'O'], ["C5'", 'C'], ["O5'", 'O'], ['N1', 'N'], ['C2', 'C'], ['O2', 'O'],
  ];
  return atoms.map(([name, el], i) =>
    pdbAtomLine('HETATM', startSerial + i, name, 'DHZ', chain, resSeq, 200 + i * 1.4, el),
  );
}

async function structureFromPdb(text: string): Promise<Structure> {
  const parsed = await parsePDB(text, 'test').run();
  if (parsed.isError) throw new Error(parsed.message);
  const traj = await trajectoryFromPDB(parsed.result).run();
  return Structure.ofModel(traj.representative);
}

function select(structure: Structure, expr: Expression): Structure {
  return StructureSelection.unionStructure(Script.getStructureSelection(expr, structure));
}

function compIds(structure: Structure): string[] {
  const out = new Set<string>();
  for (const u of structure.units) {
    const col = u.model.atomicHierarchy.atoms.label_comp_id;
    for (let i = 0; i < u.elements.length; i++) out.add(col.value(u.elements[i]));
  }
  return [...out].sort();
}

/** Mirror of how the viewer hands a Mol* component selector to `countPolymerResidues`. */
const asComponent = (structure: Structure) => ({ data: structure });

const exprs = buildViewerComponentExpressions(MS);

// --- tests ----------------------------------------------------------------------------------

describe('viewer component partition (polymer / ligand / metal / water)', () => {
  // RNA (A U G), protein with MSE/SEP, uranium U, ZN, polyatomic "ion" OAA, free ORN,
  // branched RIB, FBP and water.
  const cif = buildCif(
    [
      ['1', 'polymer'],
      ['2', 'polymer'],
      ['3', 'non-polymer'],
      ['4', 'non-polymer'],
      ['5', 'non-polymer'],
      ['6', 'non-polymer'],
      ['7', 'branched'],
      ['8', 'non-polymer'],
      ['9', 'water'],
    ],
    [
      ['1', 'polyribonucleotide'],
      ['2', "'polypeptide(L)'"],
    ],
    [
      ...['A', 'U', 'G'].flatMap((comp, i) => [
        { entity: '1', asym: 'A', comp, seq: i + 1, atom: 'P', el: 'P' },
        { entity: '1', asym: 'A', comp, seq: i + 1, atom: "C4'", el: 'C' },
      ]),
      ...['ALA', 'MSE', 'SEP', 'ALA'].flatMap((comp, i) => [
        { entity: '2', asym: 'B', comp, seq: i + 1, atom: 'N', el: 'N' },
        { entity: '2', asym: 'B', comp, seq: i + 1, atom: 'CA', el: 'C' },
        { entity: '2', asym: 'B', comp, seq: i + 1, atom: 'C', el: 'C' },
      ]),
      { entity: '3', asym: 'C', comp: 'U', seq: '.', atom: 'U', el: 'U' },
      { entity: '4', asym: 'D', comp: 'ZN', seq: '.', atom: 'ZN', el: 'ZN' },
      ...['C1', 'O1', 'C2', 'O2'].map((atom) => ({
        entity: '5', asym: 'E', comp: 'OAA', seq: '.' as const, atom, el: atom[0],
      })),
      ...['N', 'CA', 'C', 'NE'].map((atom) => ({
        entity: '6', asym: 'F', comp: 'ORN', seq: '.' as const, atom, el: atom[0],
      })),
      ...['C1', 'C2', 'O5'].map((atom) => ({
        entity: '7', asym: 'G', comp: 'RIB', seq: '.' as const, atom, el: atom[0],
      })),
      ...['C1', 'P1', 'O1'].map((atom) => ({
        entity: '8', asym: 'H', comp: 'FBP', seq: '.' as const, atom, el: atom[0],
      })),
      { entity: '9', asym: 'I', comp: 'HOH', seq: '.', atom: 'O', el: 'O' },
    ],
  );

  it('keeps RNA uracil U in the polymer and routes uranium U to the metal component', async () => {
    const s = await structureFromCif(cif);
    // Both names really collide in the shared policy sets
    expect(NUCLEIC_ACID_RESNAMES.has('U')).toBe(true);
    expect(MONOATOMIC_ION_RESNAMES.has('U')).toBe(true);

    const polymer = select(s, exprs.polymerExpr);
    const metal = select(s, exprs.metalExpr);
    expect(compIds(polymer)).toEqual(['A', 'ALA', 'G', 'MSE', 'SEP', 'U']);
    expect(compIds(metal)).toEqual(['U', 'ZN']);
    // Only the lone uranium atom is a metal; the 2 uracil atoms stay on the RNA ribbon
    expect(metal.elementCount).toBe(2);
    expect(countPolymerResidues(asComponent(polymer))).toBe(7);
  });

  it('retains MSE / SEP in the polymer and routes ORN / OAA / FBP / RIB to the ligand component', async () => {
    const s = await structureFromCif(cif);
    expect(POLYMER_RESIDUE_NAMES.has('MSE')).toBe(true);
    expect(POLYMER_RESIDUE_NAMES.has('SEP')).toBe(true);
    expect(POLYMER_RESIDUE_NAMES.has('ORN')).toBe(false);

    const ligand = select(s, exprs.ligandExpr);
    expect(compIds(ligand)).toEqual(['FBP', 'OAA', 'ORN', 'RIB']);
    expect(compIds(select(s, exprs.waterExpr))).toEqual(['HOH']);
  });

  it('partitions every atom into exactly one component', async () => {
    const s = await structureFromCif(cif);
    const all = [exprs.polymerExpr, exprs.ligandExpr, exprs.metalExpr, exprs.waterExpr];
    // Sizes sum to the atom count and the union covers every atom, so no atom is in two parts
    const sizes = all.map((e) => select(s, e).elementCount);
    expect(sizes.reduce((n, k) => n + k, 0)).toBe(s.elementCount);
    const union = select(s, MS.struct.combinator.merge(all.map((e) => MS.struct.modifier.union([e]))));
    expect(union.elementCount).toBe(s.elementCount);
  });

  it('moves PDB-format cofactors that Mol* folds into the polymer entity out of the polymer', async () => {
    const prot = alaResidues('A', [1, 2, 3, 4]);
    const pdb = [
      ...prot.lines,
      'TER',
      ...dhzLigand('B', 1, prot.next),
      pdbAtomLine('HETATM', prot.next + 20, 'ZN', 'ZN', 'C', 1, 300, 'ZN'),
      pdbAtomLine('HETATM', prot.next + 21, 'O', 'HOH', 'D', 1, 320, 'O'),
      'END',
    ].join('\n');
    const s = await structureFromPdb(pdb);

    // Precondition: Mol* really puts DHZ on a polymer entity in PDB format
    const dhzOnPolymer = select(
      s,
      MS.struct.generator.atomGroups({
        'entity-test': MS.core.rel.eq([MS.ammp('entityType'), 'polymer']),
        'residue-test': MS.core.rel.eq([MS.ammp('label_comp_id'), 'DHZ']),
      }),
    );
    expect(dhzOnPolymer.elementCount).toBe(12);

    const polymer = select(s, exprs.polymerExpr);
    expect(compIds(polymer)).toEqual(['ALA']);
    expect(compIds(select(s, exprs.ligandExpr))).toEqual(['DHZ']);
    expect(compIds(select(s, exprs.metalExpr))).toEqual(['ZN']);
    expect(countPolymerResidues(asComponent(polymer))).toBe(4);
  });
});

describe('countPolymerResidues', () => {
  it('counts a 1-residue crop as 1 (Mol* polymerResidueCount reads 0)', async () => {
    const s = await structureFromPdb([...alaResidues('A', [102]).lines, 'END'].join('\n'));
    const polymer = select(s, exprs.polymerExpr);
    expect(countPolymerResidues(asComponent(polymer))).toBe(1);
    expect(s.polymerResidueCount).toBe(0);
  });

  it('counts every residue of a discontiguous crop (Mol* counts N−1)', async () => {
    const a = alaResidues('A', [102, 129, 132]);
    const b = alaResidues('B', [65], a.next);
    const s = await structureFromPdb([...a.lines, 'TER', ...b.lines, 'END'].join('\n'));
    const polymer = select(s, exprs.polymerExpr);
    expect(countPolymerResidues(asComponent(polymer))).toBe(4);
    expect(s.polymerResidueCount).toBeLessThan(4);
  });

  it('returns 0 for missing or empty components', () => {
    expect(countPolymerResidues(undefined)).toBe(0);
    expect(countPolymerResidues({ data: { units: [] } })).toBe(0);
    expect(countPolymerResidues({ data: { units: [{ kind: 0, elements: [] }, { kind: 1, elements: [0] }] } })).toBe(0);
  });
});

describe('classifyPickedResidue (click / hover)', () => {
  it('keeps polymer amino acids, UNK and linked modified residues as protein', () => {
    for (const comp of ['ALA', 'UNK', 'MSE', 'SEP', 'TPO', 'PTR', 'KCX', 'SEC', 'PYL', 'CSO', 'mse']) {
      expect(classifyPickedResidue('polymer', comp)).toBe('protein');
    }
  });

  it('reports nucleotides as nucleic and polymer-folded cofactors / ORN as ligand', () => {
    for (const comp of ['A', 'U', 'DA', 'DT']) expect(classifyPickedResidue('polymer', comp)).toBe('nucleic');
    for (const comp of ['FAD', 'U5P', 'DAL', 'ORN', 'DHZ']) {
      expect(classifyPickedResidue('polymer', comp)).toBe('ligand');
    }
  });

  it('reports every non-polymer entity as ligand', () => {
    expect(classifyPickedResidue('non-polymer', 'ALA')).toBe('ligand');
    expect(classifyPickedResidue('branched', 'RIB')).toBe('ligand');
  });
});

describe('uniformCarbonColorParams', () => {
  async function carbonColor(colorParams: Record<string, unknown>): Promise<number> {
    const s = await structureFromPdb([...alaResidues('A', [1]).lines, 'END'].join('\n'));
    // Same shallow merge Mol*'s createStructureRepresentationParams applies to `colorParams`
    const props = Object.assign(PD.getDefaultValues(ElementSymbolColorThemeParams), colorParams);
    const theme = ElementSymbolColorTheme({ structure: s }, props);
    const unit = s.units[0];
    const ca = StructureElement.Location.create(s, unit, unit.elements[1]);
    return theme.color(ca, false) as number;
  }

  it('carries saturation 0 and lightness 0 alongside the uniform value', () => {
    const value = Color(0xf59e0b);
    expect(uniformCarbonColorParams(value)).toEqual({
      carbonColor: { name: 'uniform', params: { value, saturation: 0, lightness: 0 } },
    });
  });

  it('renders carbons in the requested color, where a bare { value } turns them black', async () => {
    expect(await carbonColor(uniformCarbonColorParams(Color(0xf59e0b)))).toBe(0xf59e0b);
    const bare = await carbonColor({ carbonColor: { name: 'uniform', params: { value: Color(0xf59e0b) } } });
    expect(bare === 0 || Number.isNaN(bare)).toBe(true);
  });
});

describe('MolSuperposeViewer component wiring', () => {
  const viewerSrc = readFileSync(
    resolve(process.cwd(), 'src/lib/viewer/MolSuperposeViewer.svelte'),
    'utf8',
  );

  it('targets the polymer component with every primary rep and guards ligand-only structures', () => {
    expect(viewerSrc.match(/'pds-polymer'/g)).toHaveLength(3);
    expect(viewerSrc.match(/if \(polyComp\) \{\s*await ctx\.builders\.structure\.representation\.addRepresentation\(polyComp, \{/g)).toHaveLength(3);
    expect(viewerSrc).not.toMatch(/addRepresentation\(struct,/);
    expect(viewerSrc).toContain('const refs = [...(polyComp ? [polyComp.ref] : []), ...extraRefs];');
  });

  it('draws sparse-crop sticks outside the ligand toggle and drops polymerResidueCount', () => {
    const fn = viewerSrc.match(/async function addAccessoryRepresentations\([\s\S]*?\n {2}\}\n/)?.[0] ?? '';
    const ligandBlockEnd = fn.indexOf('if (!polyComp) return refs;');
    expect(ligandBlockEnd).toBeGreaterThan(0);
    expect(fn.indexOf('isSparseTheozyme && opts.primaryRep')).toBeGreaterThan(ligandBlockEnd);
    expect(fn).toContain('countPolymerResidues(polyComp)');
    expect(viewerSrc).not.toContain('polymerResidueCount');
  });

  it('wires illustrative shading through rep params and the style key, not postprocessing', () => {
    expect(viewerSrc).toContain("return on ? { ignoreLight: true } : {};");
    expect(viewerSrc).toMatch(/\$\{styleOpts\.illustrative \? 1 : 0\}/);
    const pp = viewerSrc.match(/function buildPostprocessingProps\([\s\S]*?\n {2}\}\n/)?.[0] ?? '';
    expect(pp).toContain('outline: illustrativeOn');
    expect(pp).not.toMatch(/^\s*illustrative:/m);
  });
});
