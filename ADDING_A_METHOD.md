# Adding a New Method to `denovo.run`

`denovo.run` runs protein, RNA, and small-molecule design, structure prediction, docking, and property prediction models **100% locally in the browser** via WebGPU (WGSL compute shaders or ONNX Runtime WebGPU/WASM), streaming sharded weights on demand from Hugging Face into OPFS / CacheStorage.

The cleanest workflow is **two-stage**:
1. Build and verify a zero-dependency pure-ESM WebGPU port + public HF weight shards (`≤ 25 MiB` each) in a standalone repo against the **real upstream PyTorch/JAX checkpoint**.
2. Vendor the minimal runtime into `web/static/vendor/<model>/` and wire a cohesive **Layer 3 `ModelPlugin`** under `web/src/lib/plugins/<id>/`.

---

## Copy-Paste Prompt for a Coding Agent

```text
Add a new browser-native WebGPU ModelPlugin for <MODEL_NAME> (<PAPER_OR_REPO_URL>) to denovo.run (ProteinDesignSpace).

Before writing code, inspect recent Layer 3 plugins under `web/src/lib/plugins/` (for example `admet-ai/`, `stab-ddg/`, `palm/`, `ablang2/`, `cg2all/`, `gnina/`, or `pdb-input/` for CPU plugins) and follow the exact same patterns:

1. Standalone Conversion, Weights & Licensing:
   - Never commit model weights to git (CI fails via `npm run check:deploy` if any `web/static/vendor/*/weights` directory exists).
   - Write a converter that loads checkpoints with `weights_only=True` by default, enforces strict 100% tensor accounting (`0` unaccounted tensors; explicitly name any skipped auxiliary tensors), and shards binary weights to <= 25 MiB per file on Hugging Face pinned to an immutable HF commit SHA.
   - Choose precision honestly: FP16/INT8/INT5 are fine when verified against real PyTorch outputs, while force/energy potentials, LayerNorms/biases, and sensitive confidence heads often require FP32.
   - Include upstream `LICENSE` and `NOTICE` files under `web/static/vendor/<model>/` and verify commercial/non-commercial license terms.

2. Browser WebGPU Runtime & Hard-Won Landmines (`web/static/vendor/<model>/`):
   - Vendor only minimal zero-dependency pure-ESM JS/WGSL runtime files (or use `onnxruntime-web/webgpu` via `web/static/vendor/ort/`). Keep every static asset strictly under 25 MiB (Cloudflare Pages limit).
   - Streaming cache only: NEVER use `Response.clone()` + `cache.put()` for shards > 16 MiB (Chromium silently truncates large cloned bodies). Stream via `fetchCachedBytes` from `web/src/lib/engine/opfs-cache.ts` with `Content-Length` verification, corrupt-entry eviction, and retry.
   - Adapter fallback: NEVER call `navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })` without falling back to `?? navigator.gpu.requestAdapter()` (Linux/NVIDIA Chromium can return `null` for `high-performance`).
   - WGSL portability across Dawn (Chrome/Edge) and Naga (Firefox/Safari): check `adapter.features.has('shader-f16')` before enabling `f16`; avoid unparenthesized negative literals like `x - -1.23`; stay within 8 storage buffers per stage where possible; include ALL WGSL specialization constants (tile sizes, workgroup sizes, dtype) in pipeline cache keys to prevent cross-input collisions.

3. Layer 3 Plugin & Required Wiring Touchpoints:
   - Create `web/src/lib/plugins/<id>/<id>.worker.ts` wrapped in `createWorkerHarness()` from `$lib/kernel/worker-harness`:
     - Implement `init(runtimeCtx)` (propagating `runtimeCtx.signal` into fetches), `run(ctx)` (checking `ctx.signal.aborted` between steps), `abort?(runId)`, and `dispose()`.
     - Only list freshly owned buffers in `transferables` (never cached weight buffers).
     - Emit canonical typed artifacts (`StructureArtifact`, `SequenceSet`, `FoldedStructure`, `PropertyTable`, `ResidueTrack`, `MutationMatrix`, `TrajectoryFrames`, `SequenceEmbedding`, etc.) with provenance and zero NaNs.
   - Create `web/src/lib/plugins/<id>/manifest.ts` and `web/src/lib/plugins/<id>/index.ts` exporting a `ModelPlugin` (`id`, `domainId: PROTEIN_DOMAIN_ID`, `manifest`, `execution`, `cachePolicy`, `share`, `catalog`, `display`, `preflight`, `modelCard`, `guards`, `planner`).
   - Wire all integration points:
     1. `web/src/lib/plugins/index.ts` — register the plugin.
     2. `web/src/lib/engine/registry.ts` — register adapter entry (`ADAPTER_REGISTRY`).
     3. `web/src/lib/engine/catalog.ts` — add to `CATALOG_STAGE_GROUPS` and `CONCISE_BLOCK_ROLES`.
     4. `web/src/lib/engine/model-cards.ts` — add `ModelCardSpec` with REAL measured PyTorch FP32 parity, pinned HF repo + commit SHA, license, original paper `citation`, and verified clickable `paperUrl`.
     5. `web/src/lib/engine/flow-dsl.ts` — register short alias for `?flow=` URLs.
     6. `server/selfhost-server.mjs` — add `<id>` to `ALLOWED_GPU_ADAPTER_IDS` so self-hosted GPU servers accept it.
     7. `web/tests/e2e-smoke.mjs` — add vendored ESM import smoke check.
     8. `MODELS_AND_CREDITS.md` — add row to summary table and full paper/license attribution.

4. Verification (required before opening a PR):
   - Measure numerical parity (`relRMS` / `maxAbsDiff` / Spearman) against the REAL upstream PyTorch/JAX checkpoint on deterministic seeds (never synthetic random weights).
   - Run offline checks:
     `cd web && npx svelte-check --tsconfig ./tsconfig.json --threshold warning && npx vitest run && npm run build && npm run check:deploy`
   - Run a real hardware Chromium WebGPU E2E test (NEVER SwiftShader — assert `adapterInfo.isFallbackAdapter === false`; on Linux Vulkan use `--headless=new --enable-unsafe-webgpu --ignore-gpu-blocklist --enable-features=Vulkan --use-angle=vulkan --use-vulkan=native --disable-vulkan-surface`), verifying weight download, GPU execution, 0 console/WGSL errors, and valid output. Add a parity adapter under `tools/parity/` where applicable.
```

---

## Architecture Map (3-Layer Unifying Engine)

| Layer | Directory / File | Responsibility |
| :--- | :--- | :--- |
| **Layer 1 · Core Kernel** | `web/src/lib/kernel/` | Domain-agnostic DAG/plugin contracts (`PluginRegistry`, `createWorkerHarness`, `compare-kernel`, `planner-catalog-index`, `iterative-loop`). Zero biopolymer-domain imports. |
| **Layer 2 · Domain Pack** | `web/src/lib/domains/protein-biopolymer/` | Shared protein/RNA/small-molecule `PortType`s (`StructureArtifact`, `SequenceSet`, `FoldedStructure`, `PropertyTable`, `ResidueTrack`, `MutationMatrix`, etc.), stages, and preflight summaries. |
| **Layer 3 · Model Plugins** | `web/src/lib/plugins/<id>/` | Self-contained plugin folder (`index.ts`, `manifest.ts`, `<id>.worker.ts` or `cpu-runner.ts`). |
| **WebGPU Vendor Runtime** | `web/static/vendor/<model>/` | Vendored zero-dep pure-ESM JS/WGSL inference code + `LICENSE`/`NOTICE` (never weights; checked by `tools/check-deploy.mjs`). |
| **Self-Host & Parity** | `server/selfhost-server.mjs`, `tools/parity/` | Host-GPU allowlist (`ALLOWED_GPU_ADAPTER_IDS`), `/api/health` capability reporting, and real-browser WebGPU parity harness. |
| **UI Shell** | `web/src/lib/ui/` | Svelte 5 components (`InspectorHeader`, `SchemaParamFields`, `PropertyTablePeekView`, `ModelCardPopover`, `ArtifactPeekPanel`, `WorkflowCanvas`). |

---

## Reference WebGPU Ports

For clean, zero-dependency WebGPU/WGSL implementations and weight-sharding scripts, see:
- [`ramithuh/denovo-webgpu-models`](https://github.com/ramithuh/denovo-webgpu-models) & [`huggingface.co/ramithuh`](https://huggingface.co/ramithuh) — standalone WebGPU ports including `rfdiffusion`, `rfd3`, `boltzgen`, `la-proteina`, `proteina`, `sid-protein`, `genie2`, `genie3`, `frameflow`, `foldflow2`, `protpardelle`, `artios`, `ligandmpnn`, `lasermpnn`, `proton-pottsmpnn`, `thermompnn`, `dyna1`, `antifold-esmif1`, `evodiff`, `gnina`, `cg2all`, `admet-ai`, `stab-ddg`, `palm`, `ablang2`, and `nucleo1`.

---

## Opening a PR

1. Fork this repository and create a feature branch.
2. Confirm `svelte-check`, `vitest run` (including contract & security suites), `npm run build`, and `npm run check:deploy` all pass cleanly.
3. Include upstream license attribution, original paper citation + URL, pinned HF weight repo/revision, and real hardware WebGPU parity & smoke-test numbers in the PR description.
4. **Sync the Describe/Draft planner (`planner-worker`):** Whenever you add a new block or `LocalFold` model, also update `../planner-worker/src/{schema.ts,index.ts}`, bump `CACHE_VERSION`, verify `npm test` (including `test/catalog-parity.test.mjs`), and run `npx wrangler deploy` so natural-language drafting on `denovo.run` recognizes the new method immediately.
