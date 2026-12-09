import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { describe, expect, it } from 'vitest';
import { resolveLocalFoldEffectiveConfig } from '$lib/engine/conditioning';
import { validateBioCapabilities, validateRuntimeNodeInputs } from '$lib/engine/bio-capabilities';
import { formatBioemu2LagNs } from '$lib/engine/bioemu2-constants';
import { sanitizeParamsOnModeSwitch, switchBioemu2Mode } from '$lib/engine/graph-utils';
import { getLegacyModelCardForAdapter } from '$lib/engine/model-cards';
import { maxRecyclesForLocalFoldModel } from '$lib/engine/localfold-msa';
import { validateNodeParams } from '$lib/engine/param-validation';
import { parsePdbBackbone } from '$lib/protein-ops/pdb';
import type {
  CanonicalArtifact,
  SequenceSet,
  StructureArtifact,
  WorkflowGraph,
  WorkflowNode,
} from '$lib/engine/types';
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
  Bioemu2StartStructureError,
  bioemu2AtomOrder,
  bioemu2LayoutChainIds,
  bioemu2PropagationFrameLabel,
  bioemu2ProteinCaAtoms,
  bioemu2SampleToPdb,
  buildBioemu2JobJson,
  estimateBioemu2Tokens,
  extractBioemu2X0,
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

describe('LocalFold BioEmu2 — MD propagation wiring', () => {
  const plugin = localfoldAf2Plugin;
  const check = (params: Record<string, unknown>) =>
    validateNodeParams({ id: 'lf', adapterId: 'localfold-af2', params } as WorkflowNode);
  const X0_PDB = 'ATOM      1  N   MET A   1       0.000   0.000   0.000  1.00  0.00           N\nEND\n';

  it('validates propagation params and their ranges', () => {
    const base = { model: 'bioemu2', bioemu2Mode: 'propagation', templatePdbText: X0_PDB };
    expect(check(base)).toEqual([]);
    expect(
      check({ ...base, numSamples: 8, propagationSteps: 20, propagationLagNs: 1000 }),
    ).toEqual([]);
    expect(check({ ...base, propagationLagNs: 0.001 })).toEqual([]);

    expect(check({ ...base, propagationSteps: 0 }).length).toBeGreaterThan(0);
    expect(check({ ...base, propagationSteps: 21 }).length).toBeGreaterThan(0);
    expect(check({ ...base, propagationSteps: 2.5 }).length).toBeGreaterThan(0);
    expect(check({ ...base, propagationLagNs: 0 }).length).toBeGreaterThan(0);
    expect(check({ ...base, propagationLagNs: 1e7 }).length).toBeGreaterThan(0);
    expect(check({ ...base, numSamples: 9 }).join(' ')).toMatch(/at most 8 trajectories/);
    expect(check({ ...base, bioemu2Mode: 'dynamics' }).length).toBeGreaterThan(0);
  });

  it('accepts a starting structure in propagation and refuses templates in other modes', () => {
    // Propagation needs the structure...
    expect(check({ model: 'bioemu2', bioemu2Mode: 'propagation' }).join(' ')).toMatch(
      /requires an all-atom starting structure/,
    );
    expect(
      check({ model: 'bioemu2', bioemu2Mode: 'propagation', templatePdbText: X0_PDB }),
    ).toEqual([]);
    // ...while equilibrium / structure sampling stays template-free.
    for (const bioemu2Mode of ['equilibrium', 'structure']) {
      const errs = check({ model: 'bioemu2', bioemu2Mode, templatePdbText: X0_PDB }).join(' ');
      expect(errs).toMatch(/template-free/);
      expect(errs).toMatch(/MD propagation/);
    }
  });

  it('gates the template port on the BioEmu2 mode statically and at run time', () => {
    const graph = (params: Record<string, unknown>, wired: boolean): WorkflowGraph =>
      ({
        nodes: [
          { id: 'pdb1', adapterId: 'pdb-input', params: { mode: 'demo-bundle' } },
          { id: 'seq1', adapterId: 'sequence-input', params: { sequence: SEQ_A } },
          { id: 'lf1', adapterId: 'localfold-af2', params },
        ],
        edges: [
          { fromNode: 'seq1', fromPort: 'sequences', toNode: 'lf1', toPort: 'sequences' },
          ...(wired
            ? [{ fromNode: 'pdb1', fromPort: 'structure', toNode: 'lf1', toPort: 'template' }]
            : []),
        ],
      }) as WorkflowGraph;
    const codes = (g: WorkflowGraph) => validateBioCapabilities(g).map((i) => i.code);

    const prop = { model: 'bioemu2', bioemu2Mode: 'propagation' };
    expect(codes(graph(prop, true))).not.toContain('localfold-template-unsupported-model');
    expect(codes(graph(prop, true))).not.toContain('bioemu2-propagation-missing-structure');
    expect(codes(graph(prop, false))).toContain('bioemu2-propagation-missing-structure');
    expect(codes(graph({ model: 'bioemu2' }, true))).toContain(
      'localfold-template-unsupported-model',
    );
    expect(codes(graph({ model: 'bioemu2', bioemu2Mode: 'structure' }, true))).toContain(
      'localfold-template-unsupported-model',
    );

    const seqSet: SequenceSet = {
      kind: 'SequenceSet',
      id: 'seqset_1',
      parentStructureId: 'struct_src',
      sourceModelId: 'sequence-input',
      candidates: [
        { id: 'c1', sequence: SEQ_A, sourceModelId: 'sequence-input', score: null, globalScore: null },
      ],
    };
    const structure: StructureArtifact = {
      kind: 'StructureArtifact',
      id: 'struct_x0',
      label: 'Start',
      sequence: SEQ_A,
      length: SEQ_A.length,
      caCoords: new Float32Array(SEQ_A.length * 3),
      backbone4Coords: new Float32Array(SEQ_A.length * 12),
      pdbText: X0_PDB,
      sourceModelId: 'pdb-input',
      geometry: {
        length: SEQ_A.length,
        rg: 10,
        meanCaDist: 3.8,
        chainBreaks: 0,
        clashes: 0,
        helixPct: 50,
        sheetPct: 0,
        coilPct: 50,
      },
    };
    const run = (params: Record<string, unknown>, withTemplate: boolean) =>
      validateRuntimeNodeInputs(
        { id: 'lf1', adapterId: 'localfold-af2', params },
        (withTemplate
          ? { sequences: seqSet, template: structure }
          : { sequences: seqSet }) as Record<string, CanonicalArtifact>,
      );
    expect(() => run(prop, true)).not.toThrow();
    expect(() => run(prop, false)).toThrow(/without a starting structure/);
    expect(() => run({ model: 'bioemu2' }, true)).toThrow(/template-free/);
    expect(() => run({ model: 'bioemu2', bioemu2Mode: 'structure' }, true)).toThrow(
      /MD propagation/,
    );
  });

  it('resolves the effective config for propagation', () => {
    const def = resolveLocalFoldEffectiveConfig({
      params: { model: 'bioemu2', bioemu2Mode: 'propagation' },
    });
    expect(def.isBioemu2Propagation).toBe(true);
    expect(def.bioemu2Mode).toBe('propagation');
    expect(def.numSamples).toBe(1);
    expect(def.propagationSteps).toBe(5);
    expect(def.propagationLagNs).toBe(10);

    const clamped = resolveLocalFoldEffectiveConfig({
      params: {
        model: 'bioemu2',
        bioemu2Mode: 'propagation',
        numSamples: 99,
        propagationSteps: 400,
        propagationLagNs: 1e9,
      },
    });
    expect(clamped.numSamples).toBe(8);
    expect(clamped.propagationSteps).toBe(20);
    expect(clamped.propagationLagNs).toBe(1e6);

    // Outside propagation a stale step count never multiplies the ensemble.
    const eq = resolveLocalFoldEffectiveConfig({
      params: { model: 'bioemu2', propagationSteps: 12 },
    });
    expect(eq.isBioemu2Propagation).toBe(false);
    expect(eq.propagationSteps).toBe(1);
    expect(eq.numSamples).toBe(5);
  });

  it('swaps sample and trajectory defaults when the BioEmu2 mode changes', () => {
    const into = switchBioemu2Mode({ model: 'bioemu2', numSamples: 5 }, 'propagation');
    expect(into).toMatchObject({
      bioemu2Mode: 'propagation',
      numSamples: 1,
      propagationSteps: 5,
      propagationLagNs: 10,
    });
    expect(switchBioemu2Mode({ model: 'bioemu2', numSamples: 12 }, 'propagation').numSamples).toBe(8);
    expect(switchBioemu2Mode({ model: 'bioemu2', numSamples: 3 }, 'propagation').numSamples).toBe(3);

    const out = switchBioemu2Mode(into, 'equilibrium');
    expect(out.bioemu2Mode).toBe('equilibrium');
    expect(out.numSamples).toBe(5);
    expect(out.propagationSteps).toBeUndefined();
    expect(out.propagationLagNs).toBeUndefined();

    const left = sanitizeParamsOnModeSwitch('localfold-af2', into, 'monomer');
    expect(left.propagationSteps).toBeUndefined();
    expect(left.propagationLagNs).toBeUndefined();
  });

  it('formats lag times, the canvas summary, and frame labels', () => {
    expect(formatBioemu2LagNs(0.5)).toBe('500ps');
    expect(formatBioemu2LagNs(10)).toBe('10ns');
    expect(formatBioemu2LagNs(1000)).toBe('1µs');
    expect(formatBioemu2LagNs(1e6)).toBe('1ms');

    const fmt = plugin.display!.formatCanvasSummary!;
    expect(fmt({ model: 'bioemu2', bioemu2Mode: 'propagation' })).toBe(
      'BioEmu2 MD · 5×10ns · 50 steps',
    );
    expect(
      fmt({
        model: 'bioemu2',
        bioemu2Mode: 'propagation',
        numSamples: 3,
        propagationSteps: 8,
        propagationLagNs: 1000,
        diffusionSteps: 100,
      }),
    ).toBe('BioEmu2 MD · 3 traj · 8×1µs · 100 steps');

    const one = { trajectories: 1, steps: 5, lagNs: 10 };
    expect(bioemu2PropagationFrameLabel('seq1', { trajectoryIndex: 0, frameIndex: 0 }, one)).toBe(
      'seq1 · BioEmu2 MD · t=10ns (1/5)',
    );
    expect(bioemu2PropagationFrameLabel('seq1', { trajectoryIndex: 0, frameIndex: 4 }, one)).toBe(
      'seq1 · BioEmu2 MD · t=50ns (5/5)',
    );
    const many = { trajectories: 2, steps: 5, lagNs: 10 };
    expect(bioemu2PropagationFrameLabel('seq1', { trajectoryIndex: 0, frameIndex: 0 }, many)).toBe(
      'seq1 · BioEmu2 MD · Traj 1 · t=10ns (1/5)',
    );
    expect(bioemu2PropagationFrameLabel('seq1', { trajectoryIndex: 1, frameIndex: 2 }, many)).toBe(
      'seq1 · BioEmu2 MD · Traj 2 · t=30ns (3/5)',
    );
  });

  it('counts trajectories × steps frames in preflight and surfaces MD search keywords', () => {
    const ctx = (params: Record<string, unknown>, itemCount = 1) => ({
      params,
      upstreamProfiles: {
        sequences: { portName: 'sequences', typeId: 'SequenceSet', itemCount },
      },
      connectedInputs: new Set(['sequences', 'template']),
    });
    const prop = { model: 'bioemu2', bioemu2Mode: 'propagation' };
    expect(plugin.preflight!(ctx(prop) as never).outputCardinality).toEqual({
      folds: 5,
      structure: 5,
    });
    expect(
      plugin.preflight!(ctx({ ...prop, numSamples: 3, propagationSteps: 4 }, 2) as never)
        .outputCardinality,
    ).toEqual({ folds: 24, structure: 24 });
    // Clamped like the worker: 8 trajectories × 20 steps.
    expect(
      plugin.preflight!(ctx({ ...prop, numSamples: 99, propagationSteps: 99 }) as never)
        .outputCardinality,
    ).toEqual({ folds: 160, structure: 160 });

    const keywords = plugin.catalog!.searchKeywords!;
    for (const kw of ['md', 'dynamics', 'trajectory', 'propagation']) expect(keywords).toContain(kw);
    const card = getLegacyModelCardForAdapter('localfold-af2', { model: 'bioemu2' })!;
    expect(JSON.stringify(card)).toMatch(/propagation/i);
  });
});

describe('LocalFold BioEmu2 — MD propagation starting structure (x0)', () => {
  /** Rewrites chain id / residue number / insertion code of every coordinate record. */
  const rewriteAtoms = (
    pdb: string,
    edit: (rec: { chain: string; resSeq: number; line: string }) =>
      | { chain?: string; resSeq?: number; iCode?: string }
      | null,
  ): string =>
    pdb
      .split('\n')
      .flatMap((line) => {
        if (!line.startsWith('ATOM') && !line.startsWith('HETATM')) return [line];
        const next = edit({ chain: line[21], resSeq: Number(line.slice(22, 26)), line });
        if (next === null) return [];
        const chain = next.chain ?? line[21];
        const resSeq = String(next.resSeq ?? Number(line.slice(22, 26))).padStart(4);
        return [`${line.slice(0, 21)}${chain}${resSeq}${next.iCode ?? line[26]}${line.slice(27)}`];
      })
      .join('\n');

  const expectClose = (got: Float32Array, want: Float32Array) => {
    expect(got).toHaveLength(want.length);
    let worst = 0;
    for (let i = 0; i < want.length; i++) worst = Math.max(worst, Math.abs(got[i] - want[i]));
    // PDB coordinates carry three decimals.
    expect(worst).toBeLessThan(2e-3);
  };

  const setup = async (input: Parameters<typeof featuriseBioemu2Job>[1]) => {
    const { featurise, inputs, structure } = await loadMods();
    const feat = await featuriseBioemu2Job({ featurise, inputs }, input, {
      mode: 'equilibrium',
      ccd: noCcd,
    });
    const coords = fakeCoords(feat.atoms);
    return { feat, coords, pdb: bioemu2SampleToPdb(structure, feat, coords) };
  };

  it('extracts x0 exactly from a BioEmu2-written PDB, in featuriser atom order', async () => {
    // A, B, A': the featuriser groups the two copies of A, the PDB keeps job chain order.
    const { feat, coords, pdb } = await setup({ proteinChains: [SEQ_A, SEQ_B, SEQ_A] });
    const layout = bioemu2LayoutChainIds(feat.job);
    expect(layout).toEqual(['A', 'C', 'B']);
    expect([...new Set(feat.atomKeys.map(([chain]) => chain))]).toEqual(layout);

    const got = extractBioemu2X0(pdb, feat.topology, feat.job);
    expectClose(got.x0, coords);
    expect(got.warnings).toEqual([]);
    expect(got.chains.map((c) => [c.chainId, c.structureChainId, c.method, c.residues])).toEqual([
      ['A', 'A', 'exact', SEQ_A.length],
      ['C', 'C', 'exact', SEQ_A.length],
      ['B', 'B', 'exact', SEQ_B.length],
    ]);
  });

  it('falls back to sequential matching for RCSB-style numbering and insertion codes', async () => {
    const { feat, coords, pdb } = await setup({ proteinChains: [SEQ_A] });

    // Author numbering starting at 27.
    const offset = rewriteAtoms(pdb, ({ resSeq }) => ({ resSeq: resSeq + 26 }));
    const shifted = extractBioemu2X0(offset, feat.topology, feat.job);
    expectClose(shifted.x0, coords);
    expect(shifted.chains[0]).toMatchObject({ method: 'sequential', residues: SEQ_A.length });

    // Insertion codes: residues 5 and 6 become 4A and 4B, the rest shift down.
    const inserted = rewriteAtoms(pdb, ({ resSeq }) =>
      resSeq === 5
        ? { resSeq: 4, iCode: 'A' }
        : resSeq === 6
          ? { resSeq: 4, iCode: 'B' }
          : resSeq > 6
            ? { resSeq: resSeq - 2 }
            : {},
    );
    const withICodes = extractBioemu2X0(inserted, feat.topology, feat.job);
    expectClose(withICodes.x0, coords);
    expect(withICodes.chains[0].method).toBe('sequential');

    // A differently named chain with the same residues is still found.
    const renamed = rewriteAtoms(pdb, ({ resSeq }) => ({ chain: 'X', resSeq: resSeq + 100 }));
    const other = extractBioemu2X0(renamed, feat.topology, feat.job);
    expectClose(other.x0, coords);
    expect(other.chains[0]).toMatchObject({ chainId: 'A', structureChainId: 'X', method: 'sequential' });
  });

  it('extracts a multichain complex with a ligand', async () => {
    const smiles = 'CC(=O)Oc1ccccc1C(=O)O';
    const { feat, coords, pdb } = await setup({
      proteinChains: [SEQ_A, SEQ_B],
      ligandSmiles: [smiles],
    });
    expect(feat.chainIds).toEqual(['A', 'B', 'C']);
    const got = extractBioemu2X0(pdb, feat.topology, feat.job);
    expectClose(got.x0, coords);
    expect(got.chains.map((c) => [c.chainId, c.kind])).toEqual([
      ['A', 'polymer'],
      ['B', 'polymer'],
      ['C', 'ligand'],
    ]);

    // Renumbered proteins and a ligand moved to another chain / residue number still line up.
    const moved = rewriteAtoms(pdb, ({ chain, resSeq }) =>
      chain === 'C' ? { chain: 'L', resSeq: 501 } : { resSeq: resSeq + 10 },
    );
    const refit = extractBioemu2X0(moved, feat.topology, feat.job);
    expectClose(refit.x0, coords);
    expect(refit.chains.find((c) => c.kind === 'ligand')).toMatchObject({
      chainId: 'C',
      structureChainId: 'L',
      method: 'sequential',
    });

    // Without the ligand the structure no longer covers the job.
    const apo = rewriteAtoms(pdb, ({ chain }) => (chain === 'C' ? null : {}));
    expect(() => extractBioemu2X0(apo, feat.topology, feat.job)).toThrow(Bioemu2StartStructureError);
  });

  it('rejects Cα-only, mismatched, and empty starting structures with an actionable error', async () => {
    const { feat, pdb } = await setup({ proteinChains: [SEQ_A] });
    const hint = 'Connect a Fold, PULCHRA, cg2all, or PDB node to the template/structure port.';

    const caOnly = rewriteAtoms(pdb, ({ line }) => (line.slice(12, 16).trim() === 'CA' ? {} : null));
    let message = '';
    try {
      extractBioemu2X0(caOnly, feat.topology, feat.job);
    } catch (err) {
      expect(err).toBeInstanceOf(Bioemu2StartStructureError);
      message = (err as Error).message;
    }
    expect(message).toContain(
      'Propagation requires an all-atom starting structure matching this sequence (missing ',
    );
    expect(message).toMatch(/missing \d+ atoms, e\.g\. A:MET1:/);
    expect(message).toMatch(/PULCHRA or cg2all/);
    expect(message.endsWith(hint)).toBe(true);

    // A structure of a different protein.
    const other = await setup({ proteinChains: [SEQ_B] });
    expect(() => extractBioemu2X0(other.pdb, feat.topology, feat.job)).toThrow(
      /Propagation requires an all-atom starting structure matching this sequence/,
    );
    // Same length, one residue's side chain missing.
    const trimmed = rewriteAtoms(pdb, ({ resSeq, line }) =>
      resSeq === 2 && !['N', 'CA', 'C', 'O'].includes(line.slice(12, 16).trim()) ? null : {},
    );
    expect(() => extractBioemu2X0(trimmed, feat.topology, feat.job)).toThrow(/A:LYS2:CB/);
    expect(() => extractBioemu2X0('', feat.topology, feat.job)).toThrow(Bioemu2StartStructureError);
    expect(() => extractBioemu2X0('not a structure', feat.topology, feat.job)).toThrow(
      Bioemu2StartStructureError,
    );
  });
});
