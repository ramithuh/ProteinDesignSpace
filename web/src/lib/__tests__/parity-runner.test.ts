// Numerical parity suite (tools/parity/): registry completeness, change detection (changed path → model),
// the metric implementations and the PASS/FAIL gate. The live WebGPU-vs-oracle runs are `npm run test:parity`;
// nothing here launches a browser or touches a GPU.

import { readdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { beforeAll, describe, expect, it } from 'vitest';

const REPO = resolve(__dirname, '../../../..');
// Loaded through a computed URL so the .mjs sources stay outside the svelte-check program.
const load = (name: string) => import(/* @vite-ignore */ pathToFileURL(resolve(REPO, 'tools/parity', name)).href);

/* eslint-disable @typescript-eslint/no-explicit-any */
let manifest: any;
let changed: any;
let metrics: any;
let runner: any;

beforeAll(async () => {
  [manifest, changed, metrics, runner] = await Promise.all([load('manifest.mjs'), load('git-changed.mjs'), load('metrics.mjs'), load('run.mjs')]);
});

const ids = (files: string[], opts?: { shared?: boolean }) => changed.mapFilesToModels(files, manifest.MODELS, opts).map((m: any) => m.id);

describe('parity manifest', () => {
  it('registers every vendor model directory except ort', () => {
    const vendorDirs = readdirSync(resolve(REPO, 'web/static/vendor'), { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name)
      .filter((d) => !manifest.NON_MODEL_VENDOR_DIRS.includes(d))
      .sort();
    const registered = manifest.MODELS.map((m: any) => m.vendorDir).sort();
    expect(manifest.NON_MODEL_VENDOR_DIRS).toEqual(['ort']);
    expect(vendorDirs.filter((d) => !registered.includes(d))).toEqual([]);
    // localfold and rfd4-proteina share web/static/vendor/localfold (unified sokrypton/colabfold-js)
    expect(vendorDirs.length).toBeGreaterThanOrEqual(25);
    expect(manifest.MODELS.length).toBeGreaterThanOrEqual(26);
  });

  it('gives every model a unique id, a valid tier, conditions, and an oracle recipe', () => {
    expect(new Set(manifest.MODEL_IDS).size).toBe(manifest.MODELS.length);
    for (const m of manifest.MODELS) {
      expect(manifest.TIERS, m.id).toContain(m.tier);
      expect(m.paths, m.id).toContain(`web/static/vendor/${m.vendorDir}/`);
      expect(Object.keys(m.conditions ?? {}).length, m.id).toBeGreaterThan(0);
      expect(m.oracle?.setup, m.id).toBeTruthy();
      // Planned models carry no adapter (they SKIP); implemented tiers must point at one.
      if (m.tier === 'planned') expect(m.adapter, m.id).toBeNull();
      else expect(m.adapter, m.id).toBe(`tools/parity/adapters/${m.id}.mjs`);
      for (const k of m.knownIssues ?? []) {
        expect(k.condition, m.id).toBeTruthy();
        expect(k.reason, m.id).toBeTruthy();
      }
    }
  });

  it('has an adapter file for every implemented model', () => {
    const files = readdirSync(resolve(REPO, 'tools/parity/adapters'));
    for (const m of manifest.MODELS) if (m.adapter) expect(files, m.id).toContain(`${m.id}.mjs`);
  });
});

describe('parity change detection', () => {
  it('maps a single vendor or plugin edit to exactly that model', () => {
    expect(ids(['web/static/vendor/genie3/engine.js'])).toEqual(['genie3']);
    expect(ids(['web/src/lib/plugins/artios-backbone/worker.ts'])).toEqual(['artios-backbone']);
    expect(ids(['tools/parity/adapters/pulchra.mjs'])).toEqual(['pulchra']);
    // Plugin directory differs from the vendor directory.
    expect(ids(['web/src/lib/plugins/localfold-af2/index.ts'])).toEqual(['localfold']);
  });

  it('maps a multi-model change to every touched model, in registry order', () => {
    expect(ids(['web/static/vendor/rfd3/shaders/attn.wgsl', 'web/static/vendor/genie3/model.js', 'web/src/lib/plugins/cg2all/engine.ts', 'README.md'])).toEqual(['cg2all', 'genie3', 'rfd3']);
    // The upstream pin recreates both gitignored vendor directories.
    expect(ids(['upstream.lock.json'])).toEqual(['localfold', 'rfd4-proteina']);
  });

  it('selects nothing for non-model UI edits', () => {
    const ui = ['web/src/routes/+page.svelte', 'web/src/lib/og/raster.ts', 'web/src/lib/components/Canvas.svelte', 'web/static/og-default.png', 'docs/PORTING_A_MODEL.md', 'web/package.json', 'web/static/vendor/ort/ort-wasm-simd-threaded.wasm'];
    expect(ids(ui)).toEqual([]);
    const sel = changed.selectModels(changed.parseArgs([]), manifest.MODELS, { files: ui });
    expect(sel.selected).toEqual([]);
    expect(sel.unmatchedFiles).toEqual(ui);
  });

  it('fans shared protein-ops edits out to the models that import them', () => {
    const kabsch = changed.mapFilesToModels(['web/src/lib/protein-ops/kabsch.ts'], manifest.MODELS);
    expect(kabsch.length).toBeGreaterThan(5);
    expect(kabsch.every((m: any) => m.matches.every((x: any) => x.kind === 'shared'))).toBe(true);
    const kabschIds = kabsch.map((m: any) => m.id);
    expect(kabschIds).toEqual(expect.arrayContaining(['artios-backbone', 'genie3', 'cg2all', 'pulchra']));
    expect(kabschIds).not.toContain('esmc');
    expect(ids(['web/src/lib/protein-ops/gnina-prep.ts'])).toEqual(['gnina']);
    // --no-shared restricts the selection to direct matches.
    expect(ids(['web/src/lib/protein-ops/kabsch.ts'], { shared: false })).toEqual([]);
    const sel = changed.selectModels(changed.parseArgs([]), manifest.MODELS, { files: ['web/src/lib/protein-ops/gnina-prep.ts', 'web/static/vendor/esmc/engine.js'] });
    expect(sel.selected.map((s: any) => [s.model.id, s.reason])).toEqual([['esmc', 'direct'], ['gnina', 'shared']]);
  });

  it('matches prefix, exact and glob patterns', () => {
    expect(changed.matchPath('web/static/vendor/esmc/a/b.js', 'web/static/vendor/esmc/')).toBe(true);
    expect(changed.matchPath('web/static/vendor/esmc2/a.js', 'web/static/vendor/esmc/')).toBe(false);
    expect(changed.matchPath('a/b.ts', 'a/b.ts')).toBe(true);
    expect(changed.matchPath('a/b.tsx', 'a/b.ts')).toBe(false);
    expect(changed.matchPath('a/x/y/b.ts', 'a/**/b.ts')).toBe(true);
    expect(changed.matchPath('a/x/y/b.ts', 'a/*/b.ts')).toBe(false);
  });

  it('parses the CLI', () => {
    expect(changed.parseArgs([]).mode).toBe('changed');
    expect(changed.parseArgs(['--since', '@{u}'])).toMatchObject({ mode: 'since', since: '@{u}' });
    expect(changed.parseArgs(['--commit=abc123'])).toMatchObject({ mode: 'commit', commit: 'abc123' });
    expect(changed.parseArgs(['--model', 'genie3,cg2all', '--json', 'out.json', '--allow-software', '--strict-skips', '--strict-known'])).toMatchObject({
      mode: 'model',
      models: ['genie3', 'cg2all'],
      json: 'out.json',
      allowSoftware: true,
      strictSkips: true,
      strictKnown: true,
    });
    expect(changed.parseArgs(['--all', '--list', '--dry-run'])).toMatchObject({ mode: 'all', list: true, dryRun: true });
    expect(changed.parseArgs([]).allowSoftware).toBe(false);
    expect(() => changed.parseArgs(['--all', '--changed'])).toThrow(/conflicting/);
    expect(() => changed.parseArgs(['--since'])).toThrow(/needs a value/);
    expect(() => changed.parseArgs(['--bogus'])).toThrow(/unknown argument/);
    expect(() => changed.selectModels(changed.parseArgs(['--model', 'nope']), manifest.MODELS)).toThrow(/unknown model/);
  });
});

describe('parity metrics', () => {
  it('relRMS', () => {
    expect(metrics.relRMS([1, 2, 3], [1, 2, 3])).toBe(0);
    // sqrt((0.1² + 0.2²) / (1² + 2²)) = sqrt(0.05 / 5) = 0.1
    expect(metrics.relRMS([1.1, 2.2], [1, 2])).toBeCloseTo(0.1, 12);
    // Zero reference falls back to the plain RMS error.
    expect(metrics.relRMS([3, 4], [0, 0])).toBeCloseTo(Math.sqrt(12.5), 12);
    expect(() => metrics.relRMS([1], [1, 2])).toThrow(/length mismatch/);
  });

  it('maxAbs and meanAbs', () => {
    expect(metrics.maxAbs([1, 5, -2], [1, 2, -2.5])).toBe(3);
    expect(metrics.meanAbs([1, 5, -2], [1, 2, -2.5])).toBeCloseTo(3.5 / 3, 12);
    expect(Number.isNaN(metrics.maxAbs([NaN, 1], [0, 1]))).toBe(true);
  });

  it('rmsd (no superposition, optional atom mask)', () => {
    const ref = [0, 0, 0, 1, 0, 0];
    expect(metrics.rmsd(ref, ref)).toBe(0);
    // Atom 0 moved by 3 Å, atom 1 by 4 Å → sqrt((9 + 16) / 2)
    expect(metrics.rmsd([3, 0, 0, 1, 4, 0], ref)).toBeCloseTo(Math.sqrt(12.5), 12);
    expect(metrics.rmsd([3, 0, 0, 1, 4, 0], ref, [1, 0])).toBeCloseTo(3, 12);
    // A rigid shift is a real discrepancy: nothing is superposed away.
    expect(metrics.rmsd([1, 0, 0, 2, 0, 0], ref)).toBeCloseTo(1, 12);
    expect(() => metrics.rmsd([1, 2], [1, 2])).toThrow(/multiple of 3/);
  });

  it('cosineSim and top1Match', () => {
    expect(metrics.cosineSim([1, 0], [2, 0])).toBeCloseTo(1, 12);
    expect(metrics.cosineSim([1, 0], [0, 1])).toBe(0);
    expect(metrics.cosineSim([1, 2], [-1, -2])).toBeCloseTo(-1, 12);
    // Rows of 3 classes: argmax agrees on rows 0 and 2, disagrees on row 1.
    const a = [0.1, 0.9, 0, 0.5, 0.4, 0.1, 0, 0, 1];
    const e = [0.2, 0.7, 0.1, 0.1, 0.8, 0.1, 0.1, 0.2, 0.7];
    expect(metrics.top1Match(a, e, 3)).toBeCloseTo(2 / 3, 12);
    expect(metrics.top1Match(a, e, 3, [1, 0, 1])).toBe(1);
    expect(metrics.exactMatch([1, 2, 3, 4], [1, 2, 0, 4])).toBe(0.75);
  });

  it('differingBits', () => {
    const base = new Float32Array([1, 2, 3]);
    expect(metrics.differingBits(base, new Float32Array([1, 2, 3]))).toEqual({ bits: 0, elements: 0 });
    // One ulp above 1.0 flips exactly the lowest mantissa bit.
    const ulp = new Float32Array([1, 2, 3]);
    new Uint32Array(ulp.buffer)[0] += 1;
    expect(metrics.differingBits(ulp, base)).toEqual({ bits: 1, elements: 1 });
    // The sign bit is the only difference between x and −x, and between +0 and −0.
    expect(metrics.differingBits(new Float32Array([-1, -2, 3]), base)).toEqual({ bits: 2, elements: 2 });
    expect(metrics.differingBits(new Float32Array([-0]), new Float32Array([0]))).toEqual({ bits: 1, elements: 1 });
  });

  it('counts NaN/Inf and hard-fails the gate on them regardless of thresholds', () => {
    expect(metrics.nanInfCount([1, NaN, Infinity, -Infinity, 0])).toBe(3);
    expect(metrics.nanInfCount(new Float32Array([1, 2]))).toBe(0);
    const m = metrics.compare([1, NaN, 3], [1, 2, 3]);
    expect(m.nanInfCount).toBe(1);
    const lax = metrics.gate(m, { relRMS: 1e9, maxAbs: 1e9 });
    expect(lax.status).toBe('FAIL');
    expect(lax.failures.join(' ')).toMatch(/NaN|Inf/i);
    expect(metrics.gate(metrics.compare([1, Infinity], [1, 2]), { relRMS: 1e9 }).status).toBe('FAIL');
    // A NaN metric can never satisfy a threshold either.
    expect(metrics.gate({ relRMS: NaN, nanInfCount: 0 }, { relRMS: 1 }).status).toBe('FAIL');
  });

  it('gates thresholds: maxima for error metrics, minima for agreement metrics', () => {
    const m = metrics.compare([1.001, 2, 3], [1, 2, 3]);
    expect(m.maxAbs).toBeCloseTo(1e-3, 9);
    expect(metrics.gate(m, { relRMS: 1e-3, maxAbs: 2e-3 }).status).toBe('PASS');
    const tight = metrics.gate(m, { relRMS: 1e-3, maxAbs: 1e-4 });
    expect(tight.status).toBe('FAIL');
    expect(tight.failures).toHaveLength(1);
    expect(tight.failures[0]).toMatch(/maxAbs/);
    expect(metrics.gate({ cosineSim: 0.9999, top1Match: 1, nanInfCount: 0 }, { cosineSim: 0.999, top1Match: 1 }).status).toBe('PASS');
    expect(metrics.gate({ cosineSim: 0.99, nanInfCount: 0 }, { cosineSim: 0.999 }).status).toBe('FAIL');
    expect(metrics.gate({ top1Match: 0.95, nanInfCount: 0 }, { top1Match: 1 }).status).toBe('FAIL');
    // No thresholds, or a threshold on a metric that was never measured, is not a PASS.
    expect(metrics.gate(m, {}).status).toBe('FAIL');
    expect(metrics.gate({ relRMS: 0, nanInfCount: 0 }, { rmsd: 0.1 }).status).toBe('FAIL');
  });

  it('summarizes and tabulates rows without promoting anything to PASS', () => {
    const rows = [
      { model: 'a', condition: 'c1', precision: 'fp32', backend: 'webgpu', oracle: 'pytorch', status: 'PASS', metrics: { relRMS: 1e-6 }, thresholds: { relRMS: 1e-4 }, failures: [] },
      { model: 'a', condition: 'c2', precision: 'fp16', backend: 'webgpu', oracle: 'pytorch', status: 'FAIL', metrics: { relRMS: 1 }, thresholds: { relRMS: 1e-4 }, failures: ['relRMS 1 > 1e-4'] },
      { model: 'b', condition: '(all)', precision: '—', status: 'SKIP', note: 'missing oracle: /x', metrics: {}, thresholds: {}, failures: [] },
    ];
    expect(metrics.summarize(rows)).toEqual({ total: 3, PASS: 1, FAIL: 1, XFAIL: 0, SKIP: 1 });
    const table = metrics.formatTable(rows);
    expect(table).toMatch(/PASS/);
    expect(table).toMatch(/FAIL/);
    expect(table).toMatch(/missing oracle: \/x/);
  });
});

describe('parity known issues', () => {
  const model = { id: 'm', knownIssues: [{ condition: 'int8 multichain', precision: 'int8', reason: 'documented' }, { condition: 'never matches', reason: 'stale' }] };
  const row = (over: object) => ({ model: 'm', condition: 'int8 multichain logits', precision: 'int8', backend: 'webgpu', status: 'FAIL', failures: ['relRMS'], metrics: {}, thresholds: {}, ...over });

  it('turns a matching FAIL into XFAIL, never into PASS', () => {
    const { rows, stale } = runner.applyKnownIssues(model, [row({})]);
    expect(rows[0].status).toBe('XFAIL');
    expect(rows[0].note).toMatch(/known issue: documented/);
    expect(stale.map((k: any) => k.condition)).toEqual(['never matches']);
    expect(metrics.summarize(rows)).toMatchObject({ PASS: 0, FAIL: 0, XFAIL: 1 });
  });

  it('leaves non-matching failures, passes, skips and harness errors alone', () => {
    const input = [row({ precision: 'fp32' }), row({ condition: 'something else' }), row({ status: 'PASS', failures: [] }), row({ status: 'SKIP' }), row({ backend: 'harness' })];
    const { rows } = runner.applyKnownIssues(model, input);
    expect(rows.map((r: any) => r.status)).toEqual(['FAIL', 'FAIL', 'PASS', 'SKIP', 'FAIL']);
    expect(runner.applyKnownIssues({ id: 'x' }, [row({})]).rows[0].status).toBe('FAIL');
  });

  it('supports multi-substring conditions and a metric envelope that re-fails a worsening drift', () => {
    const issue = { condition: ['multichain', 'logits'], within: { relRMS: 2e-3, top1Match: 1 }, reason: 'drift' };
    const drift = (metrics: object, over: object = {}) => row({ metrics, ...over });
    expect(runner.matchesKnownIssue(issue, drift({ relRMS: 1.5e-3, top1Match: 1 }))).toBe(true);
    expect(runner.matchesKnownIssue(issue, drift({ relRMS: 5e-3, top1Match: 1 }))).toBe(false);
    expect(runner.matchesKnownIssue(issue, drift({ relRMS: 1.5e-3, top1Match: 0.9 }))).toBe(false);
    expect(runner.matchesKnownIssue(issue, drift({ top1Match: 1 }))).toBe(false);
    expect(runner.matchesKnownIssue(issue, drift({ relRMS: 1.5e-3, top1Match: 1 }, { condition: 'multichain · step xl' }))).toBe(false);
  });

  it('keeps every registered known issue scoped to a condition with a reason', () => {
    for (const m of manifest.MODELS) {
      for (const k of m.knownIssues ?? []) {
        expect([k.condition].flat().every((part: unknown) => typeof part === 'string' && part.length > 3), m.id).toBe(true);
        expect(k.reason.length, m.id).toBeGreaterThan(20);
      }
    }
  });
});
