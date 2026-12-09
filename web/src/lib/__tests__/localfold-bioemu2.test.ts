import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { describe, expect, it } from 'vitest';
import { resolveLocalFoldEffectiveConfig } from '$lib/engine/conditioning';
import { sanitizeParamsOnModeSwitch } from '$lib/engine/graph-utils';
import { getLegacyModelCardForAdapter } from '$lib/engine/model-cards';
import { maxRecyclesForLocalFoldModel } from '$lib/engine/localfold-msa';
import { validateNodeParams } from '$lib/engine/param-validation';
import { parsePdbBackbone } from '$lib/protein-ops/pdb';
import type { WorkflowNode } from '$lib/engine/types';
import {
  ADAPTER_REGISTRY,
  BIOEMU2_DEFAULT_RECYCLES,
  BIOEMU2_DEFAULT_SAMPLES,
  BIOEMU2_DEFAULT_STEPS,
  BIOEMU2_MAX_SAMPLES,
  BIOEMU2_STEPS,
  BIOEMU2_UPSTREAM_STEPS,
  LOCALFOLD_MODEL_OPTIONS,
} from '$lib/engine/registry';
import { localFoldTemplateFamily } from '$lib/engine/localfold-template';
import { localfoldAf2Plugin } from '$lib/plugins/localfold-af2';
import {
  bioemu2AtomOrder,
  bioemu2ProteinCaAtoms,
  bioemu2SampleToPdb,
  buildBioemu2JobJson,
  estimateBioemu2Tokens,
  featuriseBioemu2Job,
  superposeBioemu2Sample,
  type Bioemu2Featurised,
} from '$lib/plugins/localfold-af2/localfold-bioemu2';

const VENDOR_ROOT = resolve(__dirname, '../../../static/vendor/localfold');
const importVendor = (relPath: string) =>
  import(pathToFileURL(resolve(VENDOR_ROOT, relPath)).href);

const loadMods = async () => {
  const [featurise, inputs, structure, weights] = await Promise.all([
    importVendor('shared/bioemu2/featurise.js'),
    importVendor('shared/bioemu2/inputs.js'),
    importVendor('shared/bioemu2/structure.js'),
    importVendor('shared/bioemu2/weights.js'),
  ]);
  return { featurise, inputs, structure, weights };
};

// Standard residues only, so no chemical component is ever fetched from the PDB.
const noCcd = (code: string): string | undefined => {
  throw new Error(`unexpected CCD lookup for ${code}`);
};

const SEQ_A = 'MKTAYIAKQRQISFVKSHFSRQ';
const SEQ_B = 'GSHMLEDPVDAFK';

/** Deterministic, well-separated fake coordinates for every featurised atom. */
function fakeCoords(nAtoms: number, phase = 0): Float32Array {
  const out = new Float32Array(nAtoms * 3);
  for (let a = 0; a < nAtoms; a++) {
    out[a * 3] = 1.5 * a + phase;
    out[a * 3 + 1] = 3 * Math.sin(a * 0.7 + phase);
    out[a * 3 + 2] = 3 * Math.cos(a * 0.7 + phase);
  }
  return out;
}

const atomLines = (pdb: string) =>
  pdb.split('\n').filter((l) => l.startsWith('ATOM') || l.startsWith('HETATM'));

describe('LocalFold BioEmu2 — registry, model card, and plugin wiring', () => {
  const plugin = localfoldAf2Plugin;

  it('registers the bioemu2 checkpoint with its own family and ensemble params', () => {
    const meta = LOCALFOLD_MODEL_OPTIONS.find((m) => m.id === 'bioemu2');
    expect(meta).toMatchObject({
      id: 'bioemu2',
      label: 'BioEmu2 (Ensemble)',
      shortLabel: 'BioEmu2',
      family: 'bioemu2',
      approxMB: 371,
      license: 'MIT',
    });
    expect(LOCALFOLD_MODEL_OPTIONS.filter((m) => m.family === 'bioemu2')).toHaveLength(1);

    expect([...BIOEMU2_STEPS]).toEqual([25, 50, 100, 200]);
    expect(BIOEMU2_DEFAULT_STEPS).toBe(50);
    expect(BIOEMU2_UPSTREAM_STEPS).toBe(200);
    expect(BIOEMU2_DEFAULT_RECYCLES).toBe(3);
    expect(BIOEMU2_DEFAULT_SAMPLES).toBe(5);
    expect(BIOEMU2_MAX_SAMPLES).toBe(16);

    const params = ADAPTER_REGISTRY['localfold-af2'].paramSchema ?? [];
    const byKey = new Map(params.map((p) => [p.key, p]));
    expect(byKey.get('bioemu2Mode')).toMatchObject({ defaultValue: 'equilibrium' });
    expect(byKey.get('numSamples')).toMatchObject({ defaultValue: 5, min: 1, max: 16 });
    expect(byKey.has('ligandSmiles')).toBe(true);
    for (const reused of ['diffusionSteps', 'recycles', 'msaMode', 'seed', 'ligandCcdCodes']) {
      expect(byKey.has(reused)).toBe(true);
    }

    // BioEmu2 is template-free and caps recycles at upstream's 3 (4 trunk passes).
    expect(localFoldTemplateFamily('bioemu2')).toBe('none');
    expect(maxRecyclesForLocalFoldModel('bioemu2')).toBe(3);
  });

  it('pins the upstream sampler default the widget labels as "upstream default"', async () => {
    const { weights } = await loadMods();
    expect(weights.BIOEMU2_SAMPLER.steps).toBe(BIOEMU2_UPSTREAM_STEPS);
    const manifests = await importVendor('shared/bundles/manifests/index.js');
    expect(manifests.MODEL_BUNDLES.bioemu2).toBeDefined();
  });

  it('validates BioEmu2 params and rejects out-of-range values', () => {
    const check = (params: Record<string, unknown>) =>
      validateNodeParams({ id: 'lf', adapterId: 'localfold-af2', params } as WorkflowNode);
    expect(
      check({
        model: 'bioemu2',
        bioemu2Mode: 'structure',
        numSamples: 16,
        diffusionSteps: 200,
        recycles: 3,
        ligandSmiles: 'CCO',
      }),
    ).toEqual([]);
    expect(check({ model: 'bioemu2' })).toEqual([]);

    expect(check({ model: 'bioemu2', bioemu2Mode: 'dynamics' }).length).toBeGreaterThan(0);
    expect(check({ model: 'bioemu2', numSamples: 17 }).length).toBeGreaterThan(0);
    expect(check({ model: 'bioemu2', recycles: 4 }).join(' ')).toMatch(/BioEmu2/);
  });

  it('resolves the effective config with BioEmu2 defaults, clamps, and SMILES ligands', () => {
    const def = resolveLocalFoldEffectiveConfig({ params: { model: 'bioemu2' } });
    expect(def.isBioemu2).toBe(true);
    expect(def.bioemu2Mode).toBe('equilibrium');
    expect(def.numSamples).toBe(5);
    expect(def.diffusionSteps).toBe(50);
    expect(def.recycles).toBe(3);
    expect(def.ligandSmiles).toEqual([]);

    const custom = resolveLocalFoldEffectiveConfig({
      params: {
        model: 'bioemu2',
        bioemu2Mode: 'structure',
        numSamples: 99,
        recycles: 12,
        diffusionSteps: 200,
        ligandCcdCodes: 'ATP',
        ligandSmiles: 'CCO; c1ccccc1',
      },
    });
    expect(custom.bioemu2Mode).toBe('structure');
    expect(custom.numSamples).toBe(16);
    expect(custom.recycles).toBe(3);
    expect(custom.diffusionSteps).toBe(200);
    expect(custom.ligandCcdCodes).toEqual(['ATP']);
    expect(custom.ligandSmiles).toEqual(['CCO', 'c1ccccc1']);
    expect(custom.hasHoloContext).toBe(true);

    // Other families never sample an ensemble or read SMILES.
    const af3 = resolveLocalFoldEffectiveConfig({
      params: { model: 'af3', numSamples: 8, ligandSmiles: 'CCO' },
    });
    expect(af3.isBioemu2).toBe(false);
    expect(af3.numSamples).toBe(1);
    expect(af3.ligandSmiles).toEqual([]);
  });

  it('applies and clears BioEmu2 defaults when the checkpoint is switched', () => {
    const into = sanitizeParamsOnModeSwitch(
      'localfold-af2',
      { model: 'af3', recycles: 10, diffusionSteps: 25 },
      'bioemu2',
    );
    expect(into).toMatchObject({
      bioemu2Mode: 'equilibrium',
      numSamples: 5,
      diffusionSteps: 50,
      recycles: 3,
    });

    const out = sanitizeParamsOnModeSwitch(
      'localfold-af2',
      { ...into, model: 'bioemu2', ligandSmiles: 'CCO' },
      'monomer',
    );
    expect(out.bioemu2Mode).toBeUndefined();
    expect(out.numSamples).toBeUndefined();
    expect(out.ligandSmiles).toBeUndefined();
  });

  it('describes BioEmu2 in its model card', () => {
    const card = getLegacyModelCardForAdapter('localfold-af2', { model: 'bioemu2' })!;
    expect(card).toBeTruthy();
    expect(card.displayName).toContain('BioEmu2');
    expect(card.license).toContain('MIT');
    expect(card.citation).toContain('Microsoft Research');
    expect(card.citation).toContain('BioEmu2');
    expect(card.precisions).toHaveLength(1);
    expect(card.precisions[0].approxSizeMB).toBe(371);
    expect(card.precisions[0].quantizationDetail).toContain('int5-le');
    const text = JSON.stringify(card);
    expect(text).toMatch(/equilibrium/i);
    expect(text).toMatch(/structure/i);
    expect(text).toContain('CCD');
    expect(text).toContain('SMILES');
    expect(text).toMatch(/MSA/);
    expect(text).toMatch(/single-sequence/i);

    // Other checkpoints keep their own cards.
    const af3 = getLegacyModelCardForAdapter('localfold-af2', { model: 'af3' })!;
    expect(af3.displayName).not.toContain('BioEmu2');
  });

  it('isolates BioEmu2 in a dedicated worker', () => {
    const key = plugin.execution.getWorkerIsolationKey!;
    expect(key({ model: 'bioemu2' })).toBe('bioemu2');
    expect(key({ model: 'ef2-fast-300m' })).toBe('ef2-fast-300m');
    expect(key({ model: 'af3' })).toBeUndefined();
    expect(key({ model: 'monomer' })).toBeUndefined();
    expect(key({})).toBeUndefined();
  });

  it('formats the canvas summary for BioEmu2', () => {
    const fmt = plugin.display!.formatCanvasSummary!;
    expect(fmt({ model: 'bioemu2' })).toBe(
      'BioEmu2 · equilibrium · 5 samples · 50 steps · 3 rec · single-seq',
    );
    expect(
      fmt({
        model: 'bioemu2',
        bioemu2Mode: 'structure',
        numSamples: 1,
        diffusionSteps: 200,
        recycles: 0,
        msaMode: 'mmseqs2',
      }),
    ).toBe('BioEmu2 · structure · 1 sample · 200 steps · 0 rec · MMseqs2');
    expect(fmt({ model: 'af3' })).toBe('LocalFold · single-seq · 25 steps · 1 rec');
  });

  it('reports download size, per-conformer cardinality, and remote MSA transfers in preflight', () => {
    const ctx = (params: Record<string, unknown>, itemCount = 1) => ({
      params,
      upstreamProfiles: {
        sequences: { portName: 'sequences', typeId: 'SequenceSet', itemCount },
      },
      connectedInputs: new Set(['sequences']),
    });

    const def = plugin.preflight!(ctx({ model: 'bioemu2' }) as never);
    expect(def.estimatedDownloadMB).toBe(371);
    expect(def.workItems).toBe(1);
    expect(def.outputCardinality).toEqual({ folds: 5, structure: 5 });
    expect(def.remoteTransfers).toBeUndefined();

    const many = plugin.preflight!(
      ctx({ model: 'bioemu2', numSamples: 3, msaMode: 'mmseqs2' }, 2) as never,
    );
    expect(many.workItems).toBe(2);
    expect(many.outputCardinality).toEqual({ folds: 6, structure: 6 });
    expect(many.remoteTransfers).toEqual([
      {
        destination: 'api.colabfold.com',
        purpose: 'MMseqs2 evolutionary MSA search',
        mode: 'mmseqs2',
      },
    ]);

    // Sample count is clamped the same way the worker clamps it.
    const clamped = plugin.preflight!(ctx({ model: 'bioemu2', numSamples: 400 }) as never);
    expect(clamped.outputCardinality).toEqual({ folds: 16, structure: 16 });

    // Non-ensemble checkpoints are unaffected by a stale numSamples.
    const af3 = plugin.preflight!(ctx({ model: 'af3', numSamples: 7 }, 2) as never);
    expect(af3.outputCardinality).toEqual({ folds: 2, structure: 2 });
  });

  it('surfaces BioEmu2 in catalog search and the sub-group picker', () => {
    const keywords = plugin.catalog!.searchKeywords!;
    for (const kw of ['bioemu2', 'ensemble', 'conformational']) expect(keywords).toContain(kw);
  });
});

describe('LocalFold BioEmu2 — vendored job, featuriser, and PDB writer', () => {
  it('builds an AF3-dialect job the vendored reader accepts', async () => {
    const { featurise } = await loadMods();
    const built = buildBioemu2JobJson(
      {
        proteinChains: [SEQ_A, SEQ_B],
        dnaSeqs: ['ACGT'],
        ligandCcdCodes: ['ATP'],
        ligandSmiles: ['CCO'],
      },
      { name: 'demo', seed: 7 },
    );
    expect(built.json).toMatchObject({ name: 'demo', modelSeeds: [7], dialect: 'alphafold3' });
    expect(built.chainIds).toEqual(['A', 'B', 'C', 'D', 'E']);
    expect(built.proteinChainIds).toEqual(['A', 'B']);
    expect(built.json.sequences).toEqual([
      { protein: { id: 'A', sequence: SEQ_A } },
      { protein: { id: 'B', sequence: SEQ_B } },
      { dna: { id: 'C', sequence: 'ACGT' } },
      { ligand: { id: 'D', ccdCodes: ['ATP'] } },
      { ligand: { id: 'E', smiles: 'CCO' } },
    ]);

    const job = featurise.bioemu2JobFromAf3Json(built.json);
    expect(job.chains.map((c: { id: string }) => c.id)).toEqual(['A', 'B', 'C', 'D', 'E']);
    expect(job.chains.map((c: { kind: string }) => c.kind)).toEqual([
      'protein',
      'protein',
      'dna',
      'ligand',
      'ligand',
    ]);
    expect(job.chains[4].smiles).toBe('CCO');

    expect(() => buildBioemu2JobJson({ proteinChains: [] }, {})).toThrow(/protein/i);
    expect(() =>
      buildBioemu2JobJson({ proteinChains: Array.from({ length: 63 }, () => 'ACDE') }, {}),
    ).toThrow(/62/);
  });

  it('featurises a monomer and writes a parseable PDB', async () => {
    const { featurise, inputs, structure } = await loadMods();
    const feat = await featuriseBioemu2Job(
      { featurise, inputs },
      { proteinChains: [SEQ_A] },
      { mode: 'equilibrium', ccd: noCcd, name: 'mono', seed: 1 },
    );
    expect(feat.tokens).toBe(SEQ_A.length);
    expect(feat.tokens).toBe(estimateBioemu2Tokens({ proteinChains: [SEQ_A] }));
    expect(feat.atoms).toBe(feat.atomKeys.length);
    expect(feat.atoms).toBeGreaterThan(SEQ_A.length * 4);
    expect(feat.msaRows).toBe(1);
    expect(feat.chainIds).toEqual(['A']);

    const pdb = bioemu2SampleToPdb(structure, feat, fakeCoords(feat.atoms));
    const lines = atomLines(pdb);
    expect(lines).toHaveLength(feat.atoms);
    expect(lines.every((l) => l.startsWith('ATOM') && l[21] === 'A')).toBe(true);
    expect(pdb.trimEnd().endsWith('END')).toBe(true);

    const parsed = parsePdbBackbone(pdb);
    expect(parsed.nResidues).toBe(SEQ_A.length);
    expect(parsed.sequence).toBe(SEQ_A);
    expect(parsed.caCoords).toHaveLength(SEQ_A.length * 3);
    expect(Array.from(parsed.caCoords).every(Number.isFinite)).toBe(true);
    expect(bioemu2ProteinCaAtoms(feat)).toHaveLength(SEQ_A.length);

    // The mode is a featuriser input, not just a sampler knob.
    const structureMode = await featuriseBioemu2Job(
      { featurise, inputs },
      { proteinChains: [SEQ_A] },
      { mode: 'structure', ccd: noCcd },
    );
    expect(structureMode.tokens).toBe(feat.tokens);
    expect(structureMode.atoms).toBe(feat.atoms);
  });

  it('splits a merged A3M per chain and featurises a two-chain complex in job chain order', async () => {
    const { featurise, inputs, structure } = await loadMods();
    const gapA = '-'.repeat(SEQ_A.length);
    const gapB = '-'.repeat(SEQ_B.length);
    const homA = `A${SEQ_A.slice(1)}`;
    const homB = `A${SEQ_B.slice(1)}`;
    const merged = [
      '>query',
      SEQ_A + SEQ_B,
      '>homolog_of_A',
      homA + gapB,
      '>homolog_of_B',
      gapA + homB,
      '',
    ].join('\n');

    const split: string[] = inputs.splitA3mByChains(merged, [SEQ_A.length, SEQ_B.length]);
    expect(split).toHaveLength(2);
    expect(split[0]).toContain(SEQ_A);
    expect(split[0]).toContain(homA);
    expect(split[0]).not.toContain(SEQ_B);
    expect(split[1]).toContain(SEQ_B);
    expect(split[1]).toContain(homB);
    expect(split[1]).not.toContain(SEQ_A);

    const single = await featuriseBioemu2Job(
      { featurise, inputs },
      { proteinChains: [SEQ_A, SEQ_B] },
      { mode: 'equilibrium', ccd: noCcd },
    );
    const withMsa = await featuriseBioemu2Job(
      { featurise, inputs },
      { proteinChains: [SEQ_A, SEQ_B] },
      { mode: 'equilibrium', ccd: noCcd, alignment: { paired: null, unpaired: merged } },
    );
    expect(single.tokens).toBe(SEQ_A.length + SEQ_B.length);
    expect(withMsa.tokens).toBe(single.tokens);
    expect(withMsa.atoms).toBe(single.atoms);
    expect(single.msaRows).toBe(1);
    expect(withMsa.msaRows).toBeGreaterThan(single.msaRows);
    expect(withMsa.job.chains[0].unpairedMsa).toBe(split[0]);
    expect(withMsa.job.chains[1].unpairedMsa).toBe(split[1]);
    // A plain merged-A3M string is accepted the same way.
    const asString = await featuriseBioemu2Job(
      { featurise, inputs },
      { proteinChains: [SEQ_A, SEQ_B] },
      { mode: 'equilibrium', ccd: noCcd, alignment: merged },
    );
    expect(asString.msaRows).toBe(withMsa.msaRows);

    const pdb = bioemu2SampleToPdb(structure, withMsa, fakeCoords(withMsa.atoms));
    const parsed = parsePdbBackbone(pdb);
    expect(parsed.nResidues).toBe(SEQ_A.length + SEQ_B.length);
    expect(parsed.diagnostics.chainLengths).toEqual([SEQ_A.length, SEQ_B.length]);
    expect(parsed.sequence.replace(/[^A-Z]/g, '')).toBe(SEQ_A + SEQ_B);
    expect([...new Set(parsed.chainIds)]).toEqual(['A', 'B']);
    expect(pdb.match(/^TER/gm)?.length).toBeGreaterThanOrEqual(2);
  });

  it('keeps PDB records in job chain order when the featuriser groups identical chains', async () => {
    const { featurise, inputs, structure } = await loadMods();
    // A, B, A': the featuriser lays the two copies of A side by side.
    const feat = await featuriseBioemu2Job(
      { featurise, inputs },
      { proteinChains: [SEQ_A, SEQ_B, SEQ_A] },
      { mode: 'equilibrium', ccd: noCcd },
    );
    expect(feat.chainIds).toEqual(['A', 'B', 'C']);
    const order = bioemu2AtomOrder(feat.atomKeys, feat.chainIds);
    expect([...order].sort((a, b) => a - b)).toEqual(feat.atomKeys.map((_, i) => i));
    const chainRun = [...order].map((a) => feat.atomKeys[a][0]);
    expect([...new Set(chainRun)]).toEqual(['A', 'B', 'C']);
    expect(chainRun.join('')).toMatch(/^A+B+C+$/);

    const coords = fakeCoords(feat.atoms);
    const pdb = bioemu2SampleToPdb(structure, feat, coords);
    const parsed = parsePdbBackbone(pdb);
    expect(parsed.diagnostics.chainLengths).toEqual([SEQ_A.length, SEQ_B.length, SEQ_A.length]);

    // Every record still carries its own atom's coordinates after the reorder.
    const lines = atomLines(pdb);
    for (const i of [0, Math.floor(lines.length / 2), lines.length - 1]) {
      const a = order[i];
      expect(lines[i][21]).toBe(feat.atomKeys[a][0]);
      expect(Number(lines[i].slice(22, 26))).toBe(feat.atomKeys[a][1]);
      expect(lines[i].slice(12, 16).trim()).toBe(feat.atomKeys[a][2]);
      expect(Number(lines[i].slice(30, 38))).toBeCloseTo(coords[a * 3], 2);
    }
  });

  it('featurises a protein + SMILES ligand and writes the ligand as HETATM', async () => {
    const { featurise, inputs, structure } = await loadMods();
    const smiles = 'CC(=O)Oc1ccccc1C(=O)O'; // aspirin: 13 heavy atoms
    const input = { proteinChains: [SEQ_A], ligandSmiles: [smiles] };
    const feat = await featuriseBioemu2Job(
      { featurise, inputs },
      input,
      { mode: 'equilibrium', ccd: noCcd },
    );
    expect(feat.chainIds).toEqual(['A', 'B']);
    expect(feat.proteinChainIds).toEqual(['A']);
    expect(feat.tokens).toBe(SEQ_A.length + 13);
    // The pre-download estimate is a coarse lower bound (one token per ligand); the real count
    // (one per heavy atom) is enforced after featurising.
    expect(estimateBioemu2Tokens(input)).toBe(SEQ_A.length + 1);
    expect(estimateBioemu2Tokens(input)).toBeLessThanOrEqual(feat.tokens);

    const ligandAtoms = feat.atomKeys.filter(([chain]) => chain === 'B');
    expect(ligandAtoms).toHaveLength(13);

    const pdb = bioemu2SampleToPdb(structure, feat, fakeCoords(feat.atoms));
    const lines = atomLines(pdb);
    const het = lines.filter((l) => l.startsWith('HETATM'));
    expect(het).toHaveLength(13);
    expect(het.every((l) => l[21] === 'B')).toBe(true);
    expect(lines.filter((l) => l.startsWith('ATOM')).every((l) => l[21] === 'A')).toBe(true);
    const elements = het.map((l) => l.slice(76, 78).trim());
    expect(elements.filter((e) => e === 'C')).toHaveLength(9);
    expect(elements.filter((e) => e === 'O')).toHaveLength(4);

    // The protein backbone is untouched by the ligand, and CA selection skips it.
    const parsed = parsePdbBackbone(pdb);
    expect(parsed.nResidues).toBe(SEQ_A.length);
    expect(bioemu2ProteinCaAtoms(feat)).toHaveLength(SEQ_A.length);
  });

  it('superposes a sample onto the first conformer without changing its geometry', async () => {
    const { featurise, inputs } = await loadMods();
    const feat: Bioemu2Featurised = await featuriseBioemu2Job(
      { featurise, inputs },
      { proteinChains: [SEQ_A] },
      { mode: 'equilibrium', ccd: noCcd },
    );
    const reference = fakeCoords(feat.atoms);
    // Rigidly move the reference: rotate 90° about z, then translate.
    const moved = new Float32Array(reference.length);
    for (let a = 0; a < feat.atoms; a++) {
      moved[a * 3] = -reference[a * 3 + 1] + 40;
      moved[a * 3 + 1] = reference[a * 3] - 25;
      moved[a * 3 + 2] = reference[a * 3 + 2] + 10;
    }
    const ca = bioemu2ProteinCaAtoms(feat);
    const fitted = superposeBioemu2Sample(moved, reference, ca, feat.atoms);
    let worst = 0;
    for (let i = 0; i < reference.length; i++) worst = Math.max(worst, Math.abs(fitted[i] - reference[i]));
    expect(worst).toBeLessThan(1e-2);
  });
});
