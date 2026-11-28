# Numerical parity suite

Checks that the WebGPU engines vendored in `web/static/vendor/<model>/` still compute what their
references compute: frozen PyTorch oracle fixtures where they exist, the vendor's CPU-JS reference
otherwise. It runs locally, on the real GPU, and only for the models a change touches.

```sh
cd web
npm run test:parity                      # models touched by the working tree (default: --changed)
npm run test:parity -- --since origin/main
npm run test:parity -- --commit 45181a4
npm run test:parity -- --model genie3,cg2all
npm run test:parity -- --all --json /tmp/parity.json
npm run test:parity -- --list            # registry: id, tier, adapter, conditions
npm run test:parity -- --dry-run --since HEAD~3   # what would run, and which file selected each model
```

(`node tools/parity/run.mjs …` from the repo root is the same thing.)

Exit code: `0` all rows PASS (SKIP / XFAIL allowed unless `--strict-skips` / `--strict-known`),
`1` any FAIL, `2` usage or harness error (including a software WebGPU adapter).

## Layout

| file | role |
|---|---|
| `manifest.mjs` | Registry: every `web/static/vendor/*` model (all but `ort`) with `id`, `paths`, `sharedPaths`, `tier`, `conditions`, `adapter`, `oracle`, `knownIssues`. |
| `git-changed.mjs` | CLI parsing, changed-file discovery (git), and the pure changed-path → model mapping. |
| `webgpu-browser.mjs` | Headless Chromium over a CDP pipe, ephemeral localhost server, adapter validation, error capture. |
| `page-kit.mjs` | The `kit` handed to adapters in the page (`record`, `skip`, `fail`, `want`, `timed`, fetch helpers, `requestDevice`). |
| `metrics.mjs` | `relRMS`, `maxAbs`, `meanAbs`, `rmsd`, `cosineSim`, `top1Match`, `exactMatch`, `differingBits`, `nanInfCount`, the threshold `gate`, and the table printer. Isomorphic (Node + page). |
| `run.mjs` | Entry point: selection → per-model run → re-gate → table / JSON / exit code. |
| `adapters/<id>.mjs` | One adapter per model. |

Unit tests for the registry, the path mapping and the metrics live in
`web/src/lib/__tests__/parity-runner.test.ts` (part of `npm test`; no GPU needed).

## What is under test, and against what

The code under test is always the engine vendored in this repo, imported from `/vendor/<id>/…` and
driven the way the plugin drives it. Sibling checkouts (`$PARITY_SIBLINGS_ROOT`, default: the parent
directory of this repo) contribute **data only**: frozen oracle fixtures and exported weight bundles,
read in place. Nothing is copied here and nothing is downloaded.

Tiers:

- `python-oracle` — WebGPU output vs fixtures dumped from the original PyTorch model (or, for
  PULCHRA, the reference C binary). Several adapters additionally compare against the vendor CPU-JS
  reference for modes the fixtures do not cover, with CPU-JS itself anchored to PyTorch.
- `cpu-ref` — WebGPU vs the vendor CPU-JS reference only (no local PyTorch oracle).
- `planned` — registered with an oracle recipe, no adapter yet. Reports an explicit `SKIP`; never a PASS.

Row statuses:

- `PASS` — every declared threshold holds. `run.mjs` re-derives the status from the measured metrics;
  an adapter cannot hand back a bare PASS, a row with no thresholds fails, and any NaN/Inf fails
  regardless of thresholds.
- `FAIL` — a threshold is exceeded, or the harness saw a GPU `uncapturederror`, a page error or an
  unexpected console error while the model ran.
- `XFAIL` — a FAIL that matches a `knownIssues` entry in the manifest (condition substrings, optional
  precision, optional `within` envelope on the measured metrics, and the reason). It is still a
  failure: it is printed with its numbers, counted separately, and fatal under `--strict-known`. If
  the measured value leaves the `within` envelope the row is a plain FAIL again. A known issue that no longer matches a failing row is
  reported as stale so it gets removed.
- `SKIP` — the oracle or weights are not on this machine. The note names the exact missing path and
  the command that produces it. `--strict-skips` makes skips fatal.

Thresholds are the ones each port was validated at in its own repo (the adapter comments cite the
test file). Do not loosen one to make a row pass; record a known issue with the reason instead.

## GPU requirements

The suite refuses to run on a software adapter. `webgpu-browser.mjs` launches Chromium headless with
Vulkan WebGPU, reads `adapter.info`, and aborts (exit 2) when `isFallbackAdapter` is set or the
adapter is SwiftShader/llvmpipe, unless `--allow-software` is passed (numbers from a software adapter
are not parity evidence for the shipped GPU paths). The adapter line is printed at the start of every
run, e.g. `vendor=nvidia … device="NVIDIA GB10" isFallbackAdapter=false shader-f16=true`.

Chromium is `$PARITY_CHROME`, `--chrome <path>`, or the newest Playwright `chrome-headless-shell`.
A transient `vkCreateDevice` failure (GPU busy) is retried twice before it counts.

## Change detection

`paths` are a model's own code: its vendor directory, its plugin directory and its adapter.
`sharedPaths` are helpers that feed its numerical inputs (`web/src/lib/protein-ops/*`, selected
`web/src/lib/engine/*`); an edit there selects every model that lists it and is reported as a
`shared` match (`--no-shared` ignores those). UI, docs and tooling edits select nothing, and the run
exits 0 with "No model code changed". `localfold` and `rfd4-proteina` are gitignored vendor
directories recreated from `upstream.lock.json`, so the pin (and `tools/sync-upstream.mjs`) is their
trigger.

`--dry-run` prints, per selected model, each changed file and the pattern it matched.

## Pre-push hook (opt-in)

```sh
git config core.hooksPath .githooks
```

`.githooks/pre-push` runs `node tools/parity/run.mjs --since @{u}`: nothing happens when the pushed
commits touch no model, otherwise the affected models are verified before the push. Skip once with
`git push --no-verify` or `PARITY_SKIP=1 git push`.

## Adding or changing an adapter

1. Add the model to `manifest.mjs` (the vitest registry test fails until every vendor directory is
   registered). With no oracle yet, use `tier: 'planned'` and fill in `oracle.setup`.
2. Write `adapters/<id>.mjs`. It is served to the page as-is, so no top-level Node imports.
   - `plan(env)` → `{ mounts, requires: [{ path, hint }], args, timeoutMs }`. A missing `requires`
     path becomes `SKIP (missing oracle: <path> — <hint>)`.
   - `page(kit, args)` runs in the browser; record one row per condition × precision × device variant
     with `kit.record({ condition, precision, backend, oracle, actual, expected, thresholds, … })`.
   - Optional `node(kit, args, env)` for pure-CPU checks (no browser is launched for node-only adapters).
3. Guard expensive cases with `kit.want(condition, precision)` so `--filter <substr>` works.
4. `node tools/parity/run.mjs --model <id>` and keep the thresholds at the port's validated bounds.

`adapters/artios-backbone.mjs` is the reference example.
