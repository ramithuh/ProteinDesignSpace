#!/usr/bin/env node
// Change-aware numerical parity runner: WebGPU (real GPU, headless Chromium) vs Python/PyTorch oracle
// fixtures and/or the vendor CPU-JS reference. See tools/parity/README.md.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { MODELS, TIERS, describeConditions } from './manifest.mjs';
import { USAGE, formatSelection, parseArgs, selectModels } from './git-changed.mjs';
import { HIGHER_IS_BETTER, formatTable, gate, summarize } from './metrics.mjs';
import { createKit } from './page-kit.mjs';
import { formatAdapterInfo, launchBrowser } from './webgpu-browser.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(HERE, '../..');
const MODEL_TIMEOUT_MS = Number(process.env.PARITY_MODEL_TIMEOUT_MS ?? 45 * 60 * 1000);

function makeEnv(opts) {
  let scratch = null;
  const env = {
    repoRoot: REPO,
    vendorRoot: join(REPO, 'web/static/vendor'),
    /** Sibling port repos (artios-webgpu, genie3-webgpu, denovo-webgpu-models, …) hold the frozen oracles + weights. */
    siblingsRoot: process.env.PARITY_SIBLINGS_ROOT ? resolve(process.env.PARITY_SIBLINGS_ROOT) : resolve(REPO, '..'),
    home: homedir(),
    opts,
    join,
    exists: (p) => existsSync(p),
    readJson: (p) => JSON.parse(readFileSync(p, 'utf8')),
    readText: (p) => readFileSync(p, 'utf8'),
    readBytes: (p) => new Uint8Array(readFileSync(p)),
    scratchDir() {
      if (!scratch) scratch = mkdtempSync(join(tmpdir(), 'parity-'));
      return scratch;
    },
    /** Bundle a TypeScript/ESM entry from web/src into one browser/Node-loadable ES module (esbuild from web/node_modules). */
    async bundle(entry, { name = 'bundle' } = {}) {
      const esbuild = await import(pathToFileURL(join(REPO, 'web/node_modules/esbuild/lib/main.js')).href);
      const outfile = join(env.scratchDir(), `${name}.mjs`);
      await esbuild.build({ entryPoints: [entry], bundle: true, format: 'esm', platform: 'neutral', target: 'es2022', outfile, logLevel: 'silent', alias: { $lib: join(REPO, 'web/src/lib') } });
      return outfile;
    },
    cleanup() {
      if (scratch) rmSync(scratch, { recursive: true, force: true });
    },
  };
  return env;
}

function printList() {
  const rows = MODELS.map((m) => [m.id, m.tier, m.adapter ?? '—', describeConditions(m.conditions)]);
  const header = ['id', 'tier', 'adapter', 'conditions'];
  const widths = header.map((h, i) => Math.max(h.length, ...rows.map((r) => r[i].length)));
  const line = (cells) => `| ${cells.map((c, i) => (i === cells.length - 1 ? c : c.padEnd(widths[i]))).join(' | ')} |`;
  console.log(line(header));
  console.log(`|${widths.map((w) => '-'.repeat(w + 2)).join('|')}|`);
  for (const r of rows) console.log(line(r));
  const counts = Object.fromEntries(TIERS.map((t) => [t, MODELS.filter((m) => m.tier === t).length]));
  console.log(`\n${MODELS.length} models: ${TIERS.map((t) => `${counts[t]} ${t}`).join(', ')}`);
}

const skipRow = (model, note) => ({ model: model.id, condition: '(all)', precision: '—', status: 'SKIP', note, metrics: {}, thresholds: {}, failures: [] });
const failRow = (model, condition, reason, ms) => ({ model: model.id, condition, precision: '—', backend: 'harness', oracle: '—', status: 'FAIL', metrics: {}, thresholds: {}, failures: [reason], ms });

/** Status is always re-derived here from the measured metrics; an adapter cannot hand back a bare PASS. */
function regate(row) {
  if (row.status === 'SKIP') return row;
  if (row.status === 'FAIL' && Object.keys(row.thresholds ?? {}).length === 0) return row; // kit.fail()
  const { status, failures } = gate(row.metrics, row.thresholds);
  return { ...row, status, failures: status === 'FAIL' ? (failures.length ? failures : row.failures) : [] };
}

/**
 * `knownIssues` entry → does it cover this row?
 *   condition  substring, or an array of substrings that must all occur in the row's condition
 *   precision  optional, exact
 *   within     optional envelope { metric: bound }: the waiver only holds while the measured value stays
 *              inside it (max for error metrics, min for cosineSim / top1Match), so a known drift that
 *              gets worse is a FAIL again
 */
export function matchesKnownIssue(issue, row) {
  if (issue.precision && issue.precision !== row.precision) return false;
  const condition = String(row.condition ?? '');
  if (![issue.condition].flat().every((part) => condition.includes(part))) return false;
  for (const [name, bound] of Object.entries(issue.within ?? {})) {
    const value = row.metrics?.[name];
    if (typeof value !== 'number' || Number.isNaN(value)) return false;
    if (HIGHER_IS_BETTER.has(name) ? !(value >= bound) : !(value <= bound)) return false;
  }
  return true;
}

/**
 * A FAIL covered by a manifest `knownIssues` entry is reported as XFAIL: still listed with its measured
 * numbers, never counted as PASS, non-fatal unless --strict-known. Harness rows (crashes, GPU errors)
 * are never waived. Returns the entries that waived nothing, so stale ones get called out.
 */
export function applyKnownIssues(model, rows) {
  const issues = model.knownIssues ?? [];
  const used = new Set();
  const out = rows.map((row) => {
    if (row.status !== 'FAIL' || row.backend === 'harness') return row;
    const issue = issues.find((k) => matchesKnownIssue(k, row));
    if (!issue) return row;
    used.add(issue);
    return { ...row, status: 'XFAIL', note: [row.note, `known issue: ${issue.reason}`].filter(Boolean).join(' · ') };
  });
  return { rows: out, stale: issues.filter((k) => !used.has(k)) };
}

// A busy GPU can refuse a new logical device; that is infrastructure, not a parity result.
const TRANSIENT_GPU = /vkCreateDevice failed|VK_ERROR_INITIALIZATION_FAILED|VK_ERROR_OUT_OF_DEVICE_MEMORY/;

async function runModel(model, env, state) {
  for (let attempt = 1; ; attempt++) {
    const rows = await runModelOnce(model, env, state);
    const transient = rows.find((r) => r.backend === 'harness' && r.status === 'FAIL' && TRANSIENT_GPU.test(r.failures.join(' ')));
    if (!transient || attempt >= 3) return rows;
    console.log(`  transient GPU device failure (${transient.failures[0].split('\n')[0].slice(0, 160)}); retrying ${model.id} (${attempt}/2)`);
    await new Promise((r) => setTimeout(r, 5000));
  }
}

async function runModelOnce(model, env, state) {
  const opts = env.opts;
  if (model.tier === 'planned') {
    return [skipRow(model, `planned — ${model.oracle?.setup ?? 'no oracle recipe documented'}`)];
  }
  const mod = await import(pathToFileURL(join(REPO, model.adapter)).href);
  const plan = (await mod.plan?.(env)) ?? {};
  const missing = (plan.requires ?? []).filter((r) => !existsSync(r.path));
  if (missing.length) {
    return [skipRow(model, `missing oracle: ${missing[0].path}${missing.length > 1 ? ` (+${missing.length - 1} more)` : ''} — ${missing[0].hint ?? model.oracle?.setup ?? 'see tools/parity/README.md'}`)];
  }
  const rows = [];
  const log = (line) => console.log(`  ${line}`);

  if (typeof mod.node === 'function') {
    const kit = createKit({ model: model.id, filter: opts.filter, log });
    const t0 = performance.now();
    try {
      await mod.node(kit, plan.args ?? {}, env);
    } catch (e) {
      rows.push(failRow(model, 'node-adapter-crash', e?.stack ?? String(e), performance.now() - t0));
    }
    rows.push(...kit.rows);
  }

  if (typeof mod.page === 'function') {
    const mounts = { '/parity/': HERE, '/vendor/': env.vendorRoot, ...(plan.mounts ?? {}) };
    let browser;
    const t0 = performance.now();
    try {
      browser = await launchBrowser({
        mounts,
        allowSoftware: opts.allowSoftware,
        chromePath: opts.chrome,
        ignoreConsoleErrors: plan.ignoreConsoleErrors ?? [],
        onConsole: ({ level, text }) => {
          if (opts.verbose || /^\[[a-z0-9-]+\] (PASS|FAIL|SKIP) /.test(text)) log(level === 'error' ? `[console.error] ${text}` : text);
        },
      });
    } catch (e) {
      if (e.code === 'PARITY_ADAPTER_REJECTED') throw e;
      rows.push(failRow(model, 'browser-launch', e.message));
      return rows.map(regate);
    }
    try {
      if (!state.adapterInfo) {
        state.adapterInfo = browser.adapterInfo;
        console.log(`  WebGPU adapter: ${formatAdapterInfo(browser.adapterInfo)}${browser.software ? '  ⚠ SOFTWARE (--allow-software)' : ''}`);
      } else if (browser.adapterInfo.description !== state.adapterInfo.description || browser.adapterInfo.isFallbackAdapter !== state.adapterInfo.isFallbackAdapter) {
        console.log(`  ⚠ adapter changed between launches: ${formatAdapterInfo(browser.adapterInfo)}`);
      }
      state.software ||= browser.software;
      const payload = { adapterUrl: `/${model.adapter.replace(/^tools\/parity\//, 'parity/')}`, model: model.id, args: plan.args ?? {}, filter: opts.filter, adapterInfo: browser.adapterInfo };
      try {
        const rawRows = await browser.callFunction(
          'async function(arg) { const m = await import("/parity/page-kit.mjs"); return JSON.stringify(await m.runAdapterPage(arg)); }',
          [payload],
          { timeoutMs: plan.timeoutMs ?? MODEL_TIMEOUT_MS },
        );
        rows.push(...JSON.parse(rawRows));
      } catch (e) {
        // Keep whatever the adapter measured before it died, then record the crash as a failure.
        try {
          rows.push(...JSON.parse(await browser.evaluate('JSON.stringify(globalThis.__parityRows ?? [])', { timeoutMs: 10000 })));
        } catch { /* page is gone */ }
        rows.push(failRow(model, 'page-adapter-crash', e.message, performance.now() - t0));
      }
      if (browser.errors.length) {
        const text = browser.errors.slice(0, 5).map((e) => `${e.kind}: ${e.text.split('\n')[0].slice(0, 300)}`).join(' | ');
        rows.push(failRow(model, 'browser-errors', `${browser.errors.length} console/page/WebGPU error(s): ${text}`));
      }
    } finally {
      await browser.close();
    }
  }

  if (rows.length === 0) {
    rows.push(opts.filter.length ? skipRow(model, `no case matches --filter ${opts.filter.join(',')}`) : failRow(model, 'no-rows', 'adapter ran but recorded no comparison'));
  }
  return rows.map(regate);
}

async function main() {
  let opts;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (e) {
    console.error(`error: ${e.message}\n\n${USAGE}`);
    return 2;
  }
  if (opts.help) {
    console.log(USAGE);
    return 0;
  }
  if (opts.list) {
    printList();
    return 0;
  }

  let selection;
  try {
    selection = selectModels(opts, MODELS, { cwd: REPO });
  } catch (e) {
    console.error(`error: ${e.message}`);
    return 2;
  }
  console.log(formatSelection(selection));
  if (selection.selected.length === 0) {
    console.log('\nNo model code changed — nothing to verify.');
    if (opts.json) writeReport(opts.json, { selection: serializeSelection(selection), rows: [], summary: summarize([]) });
    return 0;
  }
  if (opts.dryRun) {
    console.log('\n--dry-run: nothing executed.');
    for (const s of selection.selected) console.log(`  would run ${s.model.id} [${s.model.tier}]: ${describeConditions(s.model.conditions)}`);
    if (opts.json) writeReport(opts.json, { selection: serializeSelection(selection), rows: [], summary: summarize([]), dryRun: true });
    return 0;
  }

  const env = makeEnv(opts);
  const state = { adapterInfo: null, software: false };
  const rows = [];
  const stale = [];
  const started = performance.now();
  try {
    for (const { model } of selection.selected) {
      const t0 = performance.now();
      console.log(`\n▶ ${model.id}  [${model.tier}]`);
      let modelRows;
      try {
        modelRows = await runModel(model, env, state);
      } catch (e) {
        if (e.code === 'PARITY_ADAPTER_REJECTED') {
          console.error(`\nABORT: ${e.message}`);
          return 2;
        }
        modelRows = [failRow(model, 'adapter-load', e?.stack ?? String(e))];
      }
      const known = applyKnownIssues(model, modelRows);
      modelRows = known.rows;
      if (!opts.filter.length) stale.push(...known.stale.map((k) => ({ model: model.id, ...k })));
      rows.push(...modelRows);
      const s = summarize(modelRows);
      console.log(`  ${model.id}: ${counts(s)} in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
    }
  } finally {
    env.cleanup();
  }

  const summary = summarize(rows);
  console.log(`\n${formatTable(rows)}\n`);
  if (state.adapterInfo) console.log(`WebGPU adapter: ${formatAdapterInfo(state.adapterInfo)}${state.software ? '  ⚠ SOFTWARE ADAPTER — not a real-GPU result' : ''}`);
  console.log(`Parity: ${counts(summary)} across ${selection.selected.length} model(s) in ${((performance.now() - started) / 1000).toFixed(1)}s`);
  if (summary.XFAIL > 0) console.log(`XFAIL = real failures waived by knownIssues in tools/parity/manifest.mjs (not PASSes; --strict-known makes them fatal).`);
  for (const k of stale) console.log(`⚠ stale known issue for ${k.model}: "${k.condition}"${k.precision ? ` [${k.precision}]` : ''} matched no failing row — remove it from the manifest.`);
  if (opts.json) writeReport(opts.json, { generatedAt: new Date().toISOString(), adapter: state.adapterInfo, software: state.software, selection: serializeSelection(selection), rows, summary, staleKnownIssues: stale });
  if (summary.FAIL > 0) return 1;
  if (summary.XFAIL > 0 && opts.strictKnown) {
    console.log('--strict-known: XFAILs are treated as failures.');
    return 1;
  }
  if (summary.SKIP > 0 && opts.strictSkips) {
    console.log('--strict-skips: SKIPs are treated as failures.');
    return 1;
  }
  return 0;
}

const counts = (s) => `${s.PASS} PASS, ${s.FAIL} FAIL${s.XFAIL ? `, ${s.XFAIL} XFAIL` : ''}, ${s.SKIP} SKIP`;

function serializeSelection(sel) {
  return { description: sel.description, files: sel.files, unmatchedFiles: sel.unmatchedFiles, models: sel.selected.map((s) => ({ id: s.model.id, tier: s.model.tier, reason: s.reason, matches: s.matches })) };
}

function writeReport(path, report) {
  const abs = resolve(process.env.INIT_CWD ?? process.cwd(), path);
  mkdirSync(dirname(abs), { recursive: true });
  writeFileSync(abs, `${JSON.stringify(report, null, 2)}\n`);
  console.log(`Report written to ${abs}`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) process.exitCode = await main();
