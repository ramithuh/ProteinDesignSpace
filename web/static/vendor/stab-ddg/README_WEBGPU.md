# StaB-ddG WebGPU

Dependency-free browser port of [StaB-ddG](README.md) (ProteinMPNN-based binding and folding ΔΔG prediction). Every neural-network operation runs as a WGSL compute shader; a pure-JavaScript CPU engine with the same API serves as the reference backend. Upstream commit: `b19a5d72637a6b581b16f38af39383658e5ae1a5`. The upstream Python, checkpoints, examples and README are untouched.

```
shared/   structure parsing (PDB/mmCIF), mutations, weight loader + caches, MC scheduling, results/CSV
cpu/      Float32 reference engine (createStabDdgCpuEngine)
webgpu/   shaders.js (WGSL), ops.js (buffer pool + dispatch), index.js (engine), worker.js (module worker)
demo/     static demo page            tools/   export, oracle and server scripts
test/     shared, CPU, vendor and hardware-GPU suites        fixtures/   inputs, PyTorch oracles, metrics
```

`shared/`, `cpu/` and `webgpu/` are plain ES modules with no npm runtime dependency and no Node built-in import (enforced by `test/shared.test.mjs` and `test/vendor.test.mjs`). The only devDependency is `playwright-core` 1.58.2, used to drive Chromium in the GPU suite.

## API

```js
import { createStabDdgEngine } from "./webgpu/index.js";

const engine = await createStabDdgEngine({
  baseUrl: "/weights/stabddg", // or /weights/stability_finetuned
  precision: "fp32",           // "fp32" | "fp16" | "int8"
  cache: "none",               // "none" | "cache" (Cache API) | "opfs"
  device, useF16, signal, onProgress, read, // all optional
});
const binding = await engine.predictBinding(pdbOrCifText, {
  chains: "A_B",               // binder 1 chains _ binder 2 chains
  mutations: "KB11M;NB10A;KB11M,NB10A",
  mcSamples: 20, noiseLevel: 0.1, seed: 1, signal, onProgress,
});
const folding = await engine.predictStability(pdbOrCifText, { chain: "A", mutations: "EA3A" });
engine.memoryUsage(); // { residentBytes, residentBuffers, transientBytes, transientBuffers, totalBytes }
engine.destroy();     // idempotent; totalBytes becomes 0
```

- **Mutations** follow upstream: wild type, chain, 1-based index into the parsed chain sequence, mutant (`KB11M`). `;` or a newline separates mutants; commas join the substitutions of one multi-mutant.
- **Results**: `ddg` (upstream `run_stabddg.py` sign: negative = stabilizing) and `ddgStd` per mutant; for binding also `rawBindingDdG`, `complexDdG`, `binder1DdG`, `binder2DdG`, `perSampleDdG`. `toRows` / `toCSV` / `rankMutants` live in `shared/results.js`.
- **Run options**: `mcSamples` (default 20), `noiseLevel` (default 0.1 Å), `antithetic` (default true), `seed`, `schedule` (explicit decoding orders and backbone noise, used to replay PyTorch draws), `returnIntermediates`.
- **Device ownership**: a `device` passed in is used as is and left alive by `destroy()`; otherwise the engine requests a high-performance adapter and owns the device. Software adapters (SwiftShader, llvmpipe, lavapipe, WARP, `isFallbackAdapter`) are rejected with an error; there is no CPU fallback inside the WebGPU engine.
- **`useF16`** binds fp16 weights as `array<f16>` when the device has `shader-f16`; otherwise they are unpacked from `u32` in core WGSL. Both paths are tested.
- **Safety**: every buffer is admitted against `maxBufferSize` / `maxStorageBufferBindingSize` before creation; each load and each prediction runs inside validation and out-of-memory error scopes; transient buffers are released in `finally` on success, error and cancellation; one prediction at a time per engine.
- **Worker**: `webgpu/worker.js` is a module worker (`init | predictBinding | predictStability | memoryUsage | destroy | cancel`) that transfers result typed arrays back without copying.
- **Weight caches** fall back to plain fetching when storage throws (Safari private mode `SecurityError`, `QuotaExceededError`); cached shards are re-verified by SHA-256 on every load.

## Architecture audit

StaB-ddG scores a mutant as the difference of ProteinMPNN sequence log-likelihoods, `dG = Σ_i log p(s_i | structure, s_decoded-before-i)`, averaged over Monte Carlo draws of the decoding order and of Gaussian backbone noise. Binding ΔΔG is `ddG(complex) − (ddG(binder 1) + ddG(binder 2))`; the stability variant reports the folding ΔΔG of one chain.

| Stage | Upstream | WGSL shaders (`webgpu/shaders.js`) |
| --- | --- | --- |
| Geometry | virtual Cβ, 25 atom-pair distances, 16 RBFs each, relative-position/chain one-hot | `xyz`, `distance`, `geometry` |
| Graph | k-NN (k = 48) on Cα distances, `torch.topk` tie order | `topk` (exact index order, ties included) |
| Edge features | `edge_embedding` (416→128), LayerNorm, `W_e` | `dense`, `norm` |
| Encoder ×3 | message MLP W1–W3, node update, edge MLP W11–W13, 3 LayerNorms | `concat`, `dense`, `reduce`, `norm` |
| Decoder ×3 | random order, `mask_bw` / `mask_fw` split of sequence and structure context | `embed` (`W_s`), `concat`, `arDecodeConcat`, `dense`, `reduce`, `norm` |
| Head | `W_out` (128→21), `log_softmax`, gather at the sequence, sum over residues | `dense`, `logSoftmax`, `dgReduce` |

Only structure parsing, the random draws and the final means over MC samples (a handful of float32 operations on dG scalars) run in JavaScript.

**Not ported, because inference never reaches it:**

- `stabddg.model.LinearModel` and the training / fine-tuning / evaluation code (`*_finetune.py`, `skempi_eval.py`, losses, data loaders, `baselines/`).
- ProteinMPNN sampling paths (`sample`, `tied_sample`, `conditional_probs`, `unconditional_probs`), dropout (identity at evaluation) and `augment_eps` (0 upstream; StaB-ddG injects its own backbone noise, which is ported).
- `model_ckpts/proteinmpnn.pt` (the starting point of fine-tuning) is not exported; only `stabddg.pt` and `stability_finetuned.pt` are.
- All 118 tensors of each exported checkpoint are used: nothing in the bundle is dead weight.

**Encoder reuse.** The encoder sees only the structure and the backbone noise, never the sequence. It therefore runs once per structure unit (complex, binder 1, binder 2) and MC sample, and its output serves the wild type and every mutant. With `noiseLevel: 0` the same encoder output serves all MC samples as well. Antithetic variates (the upstream default) share one decoding order and one noise draw between the wild type and all mutants.

**Numerics.** The shaders are written to reproduce PyTorch float32 results, not just to be close. Measured on this NVIDIA Vulkan driver: `a*b+c` is always fused, zero derived from `arrayLength` is constant-folded, error-free transforms are simplified away and cancellations reassociated, and `sqrt`, `/`, `exp`, `log`, `inverseSqrt` are not correctly rounded. The shaders therefore (1) pass intermediates that must be rounded through an XOR with a zero read from a uniform buffer, which the compiler cannot fold, (2) accumulate dense layers with compensated (two-sum / two-product) arithmetic, and (3) replace the driver functions with corrected versions (integer-corrected `sqrt`, fma-remainder division, double-word `exp`, Newton-corrected `log`, a table-driven GELU). Result: dense and LayerNorm kernels stay within 0.62 (fp32), 0.66 (fp16) and 0.86 (int8) ulps of exact arithmetic; backbone coordinates and all distances are bit-exact.

## Export

```bash
.venv/bin/python tools/verify_checkpoints.py        # pinned SHA-256 and tensor schema
.venv/bin/python tools/export_stabddg.py            # weights/<variant>/<precision>/
.venv/bin/python tools/dump_oracle.py               # fixtures/oracle_*.{json,bin}
.venv/bin/python tools/test_export.py               # bundle and oracle checks
```

Bundles use the `stabddg-safetensors-v1` format: a `manifest.json` with per-shard byte length and SHA-256 plus capped safetensors shards. Both variants have 1,660,485 parameters in 118 tensors. `W_s.weight` and `features.embeddings.linear.weight` stay F32 at every precision; int8 uses one scale per output row. Weights stay on the GPU in the bundle encoding and are decoded in the shader. `weights/` is generated locally and is not committed.

<!-- EXPORT_START -->
| Variant | Precision | Shards | Bytes | Weight relRMS vs fp32 | ddG relRMS vs fp32 (range over modes) | ddG max abs diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `stabddg` | fp32 | 1 | 6,653,068 | 0 | 0 | 0.0000 |
| `stabddg` | fp16 | 1 | 3,362,404 | 2.06e-04 | 1.12e-03 – 4.30e-03 | 0.0019 |
| `stabddg` | int8 | 1 | 1,751,568 | 9.62e-03 | 4.70e-02 – 1.71e-01 | 0.1727 |
| `stability_finetuned` | fp32 | 1 | 6,653,068 | 0 | 0 | 0.0000 |
| `stability_finetuned` | fp16 | 1 | 3,362,404 | 2.06e-04 | 1.76e-04 – 2.56e-03 | 0.0009 |
| `stability_finetuned` | int8 | 1 | 1,751,568 | 9.62e-03 | 2.40e-02 – 1.41e-01 | 0.1421 |
<!-- EXPORT_END -->

"ddG relRMS vs fp32" is the quantization error of the PyTorch model itself (binding and folding ΔΔG on small_complex and 1C1Y, noise 0 and 0.1). It is separate from the port's fidelity below, which is always measured against the PyTorch oracle of the same precision.

## Mode matrix

Each row replays a PyTorch oracle (unmodified upstream model, dequantized bundle weights, the oracle's own decoding orders and noise) through both engines. Pass criteria, identical for CPU and GPU (`test/parity.js`):

- every float trace, `log_probs`, `wt_dG`, `mut_dG`: relRMS < 1e-4;
- integer tensors (`E_idx`, decoding orders, sequences): exact;
- ddG tensors: relRMS < 1e-4, **or** every element within a fixed number of float32 ulps of the dG values it is the difference of (8 for folding, 4 for binding). The second rule is needed because a ddG of large proteins is a difference of two dG ≈ −10³ and can be 0 or one ulp; a single-ulp disagreement then has relRMS up to 1. Such tensors are counted as "ulp-limited" below and are never silently dropped.

<!-- MATRIX_START -->
| Fixture | Precision | Tensors (exact) | CPU worst relRMS | GPU worst relRMS | ddG max dG-ulps CPU / GPU | ddG ulp-limited CPU / GPU | GPU vs CPU dG relRMS | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| small_ppi on small_complex.pdb | fp32 | 149 (63) | 2.96e-06 | 2.97e-06 | 3 / 3 | 0 / 0 | 9.87e-08 | PASS |
| small_ppi on small_complex.pdb | fp16 | 82 (6) | 8.03e-07 | 8.04e-07 | 5 / 5 | 0 / 0 | 8.62e-08 | PASS |
| small_ppi on small_complex.pdb | int8 | 82 (6) | 8.35e-07 | 8.38e-07 | 4 / 4 | 0 / 0 | 9.86e-08 | PASS |
| 1c1y_ppi on 1C1Y.pdb | fp32 | 71 (39) | 3.37e-07 | 3.37e-07 | 2 / 2 | 4 / 4 | 0.00e+00 | PASS |
| 1c1y_ppi on 1C1Y.pdb | fp16 | 32 (0) | 3.24e-07 | 2.43e-07 | 2 / 2 | 5 / 5 | 8.11e-08 | PASS |
| 1c1y_ppi on 1C1Y.pdb | int8 | 32 (0) | 2.43e-07 | 2.43e-07 | 2 / 2 | 4 / 4 | 8.49e-08 | PASS |
| 1ao7_ppi on 1AO7.pdb | fp32 | 55 (33) | 1.89e-07 | 1.48e-07 | 2 / 2 | 6 / 6 | 8.03e-08 | PASS |
| 1ao7_ppi on 1AO7.pdb | fp16 | 22 (0) | 1.98e-07 | 1.98e-07 | 3 / 3 | 8 / 8 | 0.00e+00 | PASS |
| 1ao7_ppi on 1AO7.pdb | int8 | 22 (0) | 1.48e-07 | 1.48e-07 | 1 / 1 | 5 / 4 | 6.74e-08 | PASS |
| stability | fp32 | 74 (32) | 3.34e-06 | 3.34e-06 | 2 / 2 | 0 / 0 | 7.05e-08 | PASS |
| stability | fp16 | 41 (2) | 3.34e-06 | 3.35e-06 | 2 / 2 | 0 / 0 | 4.40e-08 | PASS |
| stability | int8 | 41 (2) | 3.28e-06 | 3.30e-06 | 2 / 2 | 0 / 0 | 8.53e-08 | PASS |
| edge_case on edge_case.pdb | fp32 | 107 (51) | 8.10e-07 | 8.07e-07 | 4 / 4 | 0 / 0 | 8.37e-08 | PASS |
| edge_case on edge_case.cif | fp32 | 107 (51) | 8.10e-07 | 8.07e-07 | 4 / 4 | 0 / 0 | 8.37e-08 | PASS |
| small_ppi on small_complex.pdb | fp16 (shader-f16) | 82 (6) | 8.03e-07 | 8.04e-07 | 5 / 5 | 0 / 0 | 8.62e-08 | PASS |
| 1c1y_ppi on 1C1Y.pdb | fp16 (shader-f16) | 32 (0) | 3.24e-07 | 2.43e-07 | 2 / 2 | 5 / 5 | 8.11e-08 | PASS |
| 1ao7_ppi on 1AO7.pdb | fp16 (shader-f16) | 22 (0) | 1.98e-07 | 1.98e-07 | 3 / 3 | 8 / 8 | 0.00e+00 | PASS |
| stability | fp16 (shader-f16) | 41 (2) | 3.34e-06 | 3.35e-06 | 2 / 2 | 0 / 0 | 4.40e-08 | PASS |

"Worst relRMS" covers traces, `log_probs` and dG. Worst case overall: CPU 3.34e-06, GPU 3.35e-06 (both `dec_2_hV` of the stability fixture). ddG tensors accepted by the ulp bound only: 32 of the CPU replays, 44 of the GPU replays (the 18 GPU rows include the fp16 fixtures twice), all on 1C1Y / 1AO7; the largest ddG deviation anywhere is 5 dG-ulps.
<!-- MATRIX_END -->

Fixtures: `small_ppi` is a 32-residue interface cut from 1C1Y (16 + 16) with full encoder/decoder traces; `1c1y_ppi` is 1C1Y A_B (244 residues); `1ao7_ppi` is 1AO7 ABC_DE (707 residues: 383 + 324); `stability` scores chain A of both with the `stability_finetuned` variant; `edge_case` (gaps, MSE, missing atoms, insertion codes, chain order) is run from PDB and from mmCIF and must give identical predictions. Fixtures measure numerical fidelity to PyTorch, not experimental accuracy.

## Tests

The GPU is shared on this host: wrap every command that starts Chromium with the lock.

```bash
flock /tmp/denovo-webgpu-gpu.lock npm test           # shared + vendor, CPU, hardware GPU
node --test test/shared.test.mjs test/vendor.test.mjs
npm run test:cpu                                     # CPU engine vs every oracle
flock /tmp/denovo-webgpu-gpu.lock npm run test:gpu   # = node test/gpu.mjs; add a regex argument to filter
npm run vendor:smoke                                 # sync-upstream.mjs into .cache/vendor-smoke
npm run demo                                         # prints a loopback URL; open /demo/
```

<!-- TESTS_START -->
Last run (2026-12-15): shared + vendor 24/24, CPU 26/26, GPU 68/68; 0 failed, 0 skipped.
<!-- TESTS_END -->

Beyond the matrix, the GPU suite checks: rejection of six software-adapter descriptions; GPU-vs-CPU agreement on every fixture and on seeded draws with all intermediates; 263 `torch.topk` vectors (168 with ties); kernel ulp bounds; zero transient buffers after a normal run, an invalid mutation, a thrown callback error, cancellation (immediate and mid-run), an admission overflow, a validation error and an allocation failure; `destroy()` → `totalBytes === 0`, idempotent, also during inference; survival of a caller-supplied device; a module worker with progress, cancellation and zero-copy results; worker predictions from the Cache API and from OPFS with `context.setOffline(true)`, a confirmed blocked fetch and zero server requests; storage fault injection (`SecurityError`, `QuotaExceededError`); and the demo end to end. A missing fixture, bundle or hardware adapter is a failure; nothing is skipped. Results are written to `fixtures/cpu_metrics.json` and `fixtures/gpu_metrics.json`.

`test/gpu.mjs` is a small TAP runner of its own (the tests execute inside the browser page, so `node --test` cannot host them); it exits non-zero on any failure.

## Hardware and latency

Validated on arm64 **NVIDIA GB10**, driver **580.159.03** (Vulkan 1.4.312), Chromium **153.0.8010.12**, Node **22.21.1**. Chromium is `/home/ruh/.cache/ms-playwright/chromium-1243/chrome-linux-arm64/chrome` (`CHROME_PATH` overrides). The harness disables Playwright's default arguments, uses a fresh profile and an ephemeral loopback port, keeps profile/cache/temp files inside this checkout, selects `/usr/share/vulkan/icd.d/nvidia_icd.json`, and unsets `DISPLAY` / `WAYLAND_DISPLAY`. Flags:

```text
--headless=new --no-sandbox --disable-gpu-sandbox --ozone-platform=headless
--enable-unsafe-webgpu --ignore-gpu-blocklist --enable-features=Vulkan
--use-angle=vulkan --use-vulkan=native --disable-vulkan-surface
--enable-dawn-features=vulkan_enable_f16_on_nvidia
```

Warm latency is the wall time of one `predictBinding` call with one single-point mutant and the upstream defaults (20 MC samples, noise 0.1): 120 decoder passes and 60 encoder passes over complex + two binders. It is the median of five calls after one warm-up call. Cold load covers fetch, SHA-256 verification and upload of the weights, not first-use shader compilation.

<!-- BENCH_START -->
| Weights | Cold load (ms) | small_complex 32 aa warm (ms) [ms/decode] | 1C1Y 244 aa warm (ms) [ms/decode] | 1AO7 707 aa warm (ms) [ms/decode] | Resident GPU bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp32 | 272 | 509 [4.2] | 1829 [15.2] | 4800 [40.0] | 6,773,540 |
| fp16 | 279 | 488 [4.1] | 1421 [11.8] | 3721 [31.0] | 3,483,172 |
| fp16-f16 | 273 | 487 [4.1] | 1423 [11.9] | 3644 [30.4] | 3,483,172 |
| int8 | 271 | 486 [4.1] | 1647 [13.7] | 4324 [36.0] | 1,868,280 |

Transient buffers left after every benchmark, replay, error, cancellation and admission-overflow case: 0; bytes after `destroy()`: 0.
<!-- BENCH_END -->

## Demo and vendor contract

`demo/` (served by `npm run demo`) offers: model variant (binding `stabddg` / monomer `stability_finetuned`) and precision selectors, an example loader (1C1Y, 1AO7, small complex) or file upload/paste, chains and mutations inputs, MC samples and noise level, a progress bar with Cancel, an SVG bar chart and a table with the complex / binder 1 / binder 2 terms, CSV download, and Release GPU. It needs exported weights in `weights/`.

```bash
node sync-upstream.mjs <destination>            # dry run: lists what would be copied
node sync-upstream.mjs <destination> --write    # copy; add --no-cpu to leave cpu/ out
```

The sync script copies **only** `shared/*.js`, `webgpu/*.js`, `cpu/*.js` (unless `--no-cpu`), `LICENSE` and this file. It refuses symlinked sources or destinations, the repository itself or one of its ancestors, and unknown flags. No weights, fixtures, Python, demo, tests or dependencies are copied. `test/vendor.test.mjs` checks that the copied tree is exactly that list, byte-identical, free of Node built-ins and external imports, importable, and that the vendored CPU engine still passes strict oracle parity. No other repository is modified by this port.

Proposed `denovo.run` ports:

| Port | Contract |
| --- | --- |
| `StructureArtifact` input | PDB/mmCIF text; binder partition (`"A_B"`) for binding, one chain ID for stability |
| `SequenceSet` / mutation list input | Mutants relative to the structure's wild-type sequence, converted to `KB11M`-style descriptors and validated against it; no sequence-only prediction |
| Parameters | `variant` (`stabddg` / `stability_finetuned`), `precision`, `mcSamples`, `noiseLevel`, `seed` |
| `Collection` output | One record per mutant: `{ mutations, ddg, ddgStd, complexDdG, binder1DdG, binder2DdG }` (stability: `{ mutations, ddg, ddgStd }`) |
| `Table` / download | `toCSV(result)`; the uploaded structure is passed through unchanged, no coordinates are generated |
| Worker transport | `webgpu/worker.js` messages; result `Float32Array`s are transferred, progress events are structured-clone data |
| Lifecycle | One engine per (variant, precision); `memoryUsage()` for the resource panel, `destroy()` on node disposal, `AbortSignal` for cancel |

The package exports `stab-ddg-webgpu`, `stab-ddg-webgpu/webgpu`, `stab-ddg-webgpu/cpu` and `stab-ddg-webgpu/shared`. The upstream README and Python utilities remain as provenance; browser users should follow this file.
