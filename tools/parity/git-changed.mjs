// Change detection for the parity suite: CLI parsing, "which files changed" (git), and the pure
// "which models do these files touch" mapping (unit-tested in web/src/lib/__tests__/parity-runner.test.ts).
import { execFileSync } from 'node:child_process';

export const USAGE = `Usage: node tools/parity/run.mjs [selection] [options]

Selection (default: --changed)
  --changed            models touched by the working tree: staged + unstaged vs HEAD, plus untracked files
  --since <ref>        models touched by <ref>...HEAD plus the working tree   (e.g. origin/main, HEAD~3, @{u})
  --commit <sha>       models touched by exactly that commit
  --model <a,b>        named models (comma separated, repeatable)
  --all                every registered model

Options
  --list               print the registry (id, tier, conditions) and exit
  --dry-run            print the selection and why each model matched; run nothing
  --json <path>        also write the full machine-readable report
  --filter <substr>    only run cases whose "condition precision" contains the substring (repeatable)
  --no-shared          ignore shared-helper matches (web/src/lib/protein-ops, engine helpers); direct paths only
  --allow-software     permit a software WebGPU adapter (SwiftShader). Off by default: a fallback adapter aborts the run
  --strict-skips       exit non-zero when anything is SKIPped (missing oracle, planned tier)
  --strict-known       exit non-zero on XFAIL rows too (failures matching a manifest knownIssues entry)
  --chrome <path>      Chromium binary (default: $PARITY_CHROME or the newest Playwright chrome-headless-shell)
  --verbose            echo page console output
  -h, --help           this text`;

export function parseArgs(argv) {
  const opts = {
    mode: null, // 'changed' | 'since' | 'commit' | 'model' | 'all'
    since: null,
    commit: null,
    models: [],
    list: false,
    dryRun: false,
    json: null,
    filter: [],
    shared: true,
    allowSoftware: false,
    strictSkips: false,
    strictKnown: false,
    chrome: null,
    verbose: false,
    help: false,
  };
  const setMode = (mode) => {
    if (opts.mode && opts.mode !== mode) throw new Error(`conflicting selection: --${opts.mode} and --${mode}`);
    opts.mode = mode;
  };
  const args = [...argv];
  const value = (flag) => {
    const v = args.shift();
    if (v === undefined || v.startsWith('--')) throw new Error(`${flag} needs a value`);
    return v;
  };
  while (args.length) {
    let a = args.shift();
    const eq = a.startsWith('--') ? a.indexOf('=') : -1;
    if (eq > 0) {
      args.unshift(a.slice(eq + 1));
      a = a.slice(0, eq);
    }
    switch (a) {
      case '--changed': setMode('changed'); break;
      case '--since': setMode('since'); opts.since = value(a); break;
      case '--commit': setMode('commit'); opts.commit = value(a); break;
      case '--model': case '--models': setMode('model'); opts.models.push(...value(a).split(',').map((s) => s.trim()).filter(Boolean)); break;
      case '--all': setMode('all'); break;
      case '--list': opts.list = true; break;
      case '--dry-run': opts.dryRun = true; break;
      case '--json': opts.json = value(a); break;
      case '--filter': opts.filter.push(value(a)); break;
      case '--no-shared': opts.shared = false; break;
      case '--allow-software': opts.allowSoftware = true; break;
      case '--strict-skips': opts.strictSkips = true; break;
      case '--strict-known': opts.strictKnown = true; break;
      case '--chrome': opts.chrome = value(a); break;
      case '--verbose': opts.verbose = true; break;
      case '-h': case '--help': opts.help = true; break;
      default: throw new Error(`unknown argument: ${a}`);
    }
  }
  if (!opts.mode) opts.mode = 'changed';
  return opts;
}

function git(cwd, args) {
  return execFileSync('git', args, { cwd, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, stdio: ['ignore', 'pipe', 'pipe'] });
}

const lines = (out) => out.split('\n').map((l) => l.trim()).filter(Boolean);

/** Staged + unstaged changes against HEAD, plus untracked (non-ignored) files. Repo-relative paths. */
export function workingTreeFiles(cwd) {
  return [...new Set([...lines(git(cwd, ['diff', '--name-only', 'HEAD'])), ...lines(git(cwd, ['ls-files', '--others', '--exclude-standard']))])];
}

/**
 * Changed files for a selection mode. Returns { files, description }.
 *   changed → working tree only
 *   since   → `git diff --name-only <ref>...HEAD` ∪ working tree
 *   commit  → `git diff-tree --no-commit-id --name-only -r <sha>`
 */
export function changedFiles({ mode, since, commit, cwd }) {
  if (mode === 'changed') return { files: workingTreeFiles(cwd), description: 'working tree (staged + unstaged vs HEAD, plus untracked)' };
  if (mode === 'since') {
    const committed = lines(git(cwd, ['diff', '--name-only', `${since}...HEAD`]));
    return { files: [...new Set([...committed, ...workingTreeFiles(cwd)])], description: `${since}...HEAD plus working tree` };
  }
  if (mode === 'commit') {
    return { files: lines(git(cwd, ['diff-tree', '--no-commit-id', '--name-only', '-r', '--root', commit])), description: `commit ${commit}` };
  }
  throw new Error(`changedFiles: mode ${mode} has no file list`);
}

function globToRegExp(glob) {
  let re = '';
  for (let i = 0; i < glob.length; i++) {
    const c = glob[i];
    if (c === '*') {
      if (glob[i + 1] === '*') {
        re += '.*';
        i++;
        if (glob[i + 1] === '/') i++;
      } else re += '[^/]*';
    } else if (c === '?') re += '[^/]';
    else re += c.replace(/[.+^${}()|[\]\\]/g, '\\$&');
  }
  return new RegExp(`^${re}$`);
}

/**
 * Pattern forms: "dir/" (prefix — everything below), "path/file.ts" (exact),
 * or a glob with `*` (one path segment) / `**` (any depth).
 */
export function matchPath(file, pattern) {
  if (pattern.includes('*') || pattern.includes('?')) return globToRegExp(pattern).test(file);
  if (pattern.endsWith('/')) return file.startsWith(pattern);
  return file === pattern;
}

/**
 * Pure mapping from changed files to registry entries.
 * Returns [{ id, matches: [{ file, pattern, kind: 'direct' | 'shared' }] }] in registry order.
 * `kind: 'direct'` = the model's own vendor/plugin code; `'shared'` = a helper several models import.
 */
export function mapFilesToModels(files, models, { shared = true } = {}) {
  const out = [];
  for (const model of models) {
    const matches = [];
    for (const file of files) {
      const direct = (model.paths ?? []).find((p) => matchPath(file, p));
      if (direct) {
        matches.push({ file, pattern: direct, kind: 'direct' });
        continue;
      }
      if (!shared) continue;
      const viaShared = (model.sharedPaths ?? []).find((p) => matchPath(file, p));
      if (viaShared) matches.push({ file, pattern: viaShared, kind: 'shared' });
    }
    if (matches.length) out.push({ id: model.id, matches });
  }
  return out;
}

/**
 * Resolve the CLI selection to registry entries.
 * Returns { selected: [{ model, matches, reason }], files, description, unmatchedFiles }.
 */
export function selectModels(opts, models, { cwd, files: injectedFiles } = {}) {
  if (opts.mode === 'all') {
    return { selected: models.map((model) => ({ model, matches: [], reason: '--all' })), files: [], description: 'all registered models', unmatchedFiles: [] };
  }
  if (opts.mode === 'model') {
    const byId = new Map(models.map((m) => [m.id, m]));
    const unknown = opts.models.filter((id) => !byId.has(id));
    if (unknown.length) throw new Error(`unknown model id(s): ${unknown.join(', ')}. Known: ${models.map((m) => m.id).join(', ')}`);
    return { selected: [...new Set(opts.models)].map((id) => ({ model: byId.get(id), matches: [], reason: '--model' })), files: [], description: `--model ${opts.models.join(',')}`, unmatchedFiles: [] };
  }
  const { files, description } = injectedFiles ? { files: injectedFiles, description: 'injected file list' } : changedFiles({ ...opts, cwd });
  const mapped = mapFilesToModels(files, models, { shared: opts.shared });
  const byId = new Map(models.map((m) => [m.id, m]));
  const matched = new Set(mapped.flatMap((m) => m.matches.map((x) => x.file)));
  return {
    selected: mapped.map(({ id, matches }) => ({ model: byId.get(id), matches, reason: matches.some((m) => m.kind === 'direct') ? 'direct' : 'shared' })),
    files,
    description,
    unmatchedFiles: files.filter((f) => !matched.has(f)),
  };
}

export function formatSelection(sel) {
  const out = [`Change source: ${sel.description}`];
  if (sel.files.length) out.push(`Changed files: ${sel.files.length} (${sel.unmatchedFiles.length} touch no model)`);
  if (sel.selected.length === 0) {
    out.push('Models selected: none');
    return out.join('\n');
  }
  out.push(`Models selected: ${sel.selected.map((s) => s.model.id).join(', ')}`);
  for (const s of sel.selected) {
    out.push(`  ${s.model.id}  [${s.model.tier}]${s.matches.length ? `  (${s.reason} match)` : `  (${s.reason})`}`);
    for (const m of s.matches.slice(0, 12)) out.push(`    ${m.kind === 'direct' ? '•' : '◦'} ${m.file}   ← ${m.kind} pattern ${m.pattern}`);
    if (s.matches.length > 12) out.push(`    … ${s.matches.length - 12} more`);
  }
  return out.join('\n');
}
