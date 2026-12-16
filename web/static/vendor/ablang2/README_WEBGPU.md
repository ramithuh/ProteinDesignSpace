# AbLang2 / TCRLang WebGPU

Complete browser-native **AbLang2** (paired antibody) and **TCRLang** (paired TCR)
inference in dependency-free ES modules and pure WGSL. All
**44,810,918 parameters in 153 canonical tensors** are retained — 12 encoder
blocks, 20 attention heads, the SwiGLU FFN and the tied MLM head. Ships a
JavaScript CPU correctness reference, a static demo, and committed PyTorch
oracles covering every row of the Mode Matrix.

Upstream code: [oxpig/AbLang2 at `586af3083c32b5fb2f0a1c855f2ad4f1cad15ec3`](https://github.com/oxpig/AbLang2/tree/586af3083c32b5fb2f0a1c855f2ad4f1cad15ec3),
BSD-3-Clause, © 2021 Tobias Hegelund Olsen. Weights: `ablang2-paired`
([Zenodo 10185169](https://zenodo.org/records/10185169), archive SHA-256
`7acb23b8…1252ac5`) and `tcrlang-paired`
([Zenodo 11208211](https://zenodo.org/records/11208211), archive SHA-256
`027e32a0…f2f1626`). Both checkpoints carry 213 keys / 44,823,530 parameters;
the canonical bundle holds 153 tensors / 44,810,918 parameters after dropping
the duplicate `AbHead.weights` alias, 11 of the 12 identical `rotary_emb.freqs`
copies, and fusing `q/k/v` into one `qkv` matrix. See [LICENSE](LICENSE) and the
full audit in [ARCHITECTURE.md](ARCHITECTURE.md).

## Architecture

480 channels · **12** pre-LN encoder blocks · **20 heads × 24 channels** ·
SwiGLU FFN `480 → 3840 → 1920 → 480` · split-half rotary embeddings over
contiguous positions `0..L-1` · final affine LayerNorm · biased `480 → 960`
SwiGLU + LayerNorm MLM head tied to the embedding table · **26-token** vocabulary
· `layer_norm_eps = 1e-12`.

Five upstream quirks the port reproduces exactly, each pinned by a committed
oracle (details and source evidence in ARCHITECTURE.md §2.1):

| Quirk | Manifest field | Why it matters |
| --- | --- | --- |
| Attention is scaled **twice**, so the effective scale is `1 / head_dim = 1/24` | `attn_scale` | The usual `1/sqrt(24)` is 4.9× too large |
| SwiGLU gates on the **second** half: `silu(second) * first` | `swiglu_gate_second: true` | The common convention is the opposite |
| `layer_norm_eps = 1e-12` | `layer_norm_eps` | `1e-12` underflows FP16; all LayerNorm statistics accumulate in F32 |
| Embedding row 21 (`-`) is **not** zero (max-abs `2.3523`) | — | The tied MLM head trained it; hard-zeroing diverges |
| Padding masks **keys only**; pad query rows are still computed | — | Skipping pad rows breaks batched results |

Rotary embeddings are interleaved upstream. The exporter permutes every
block's `q_proj`/`k_proj` output rows to `[0, 2, …, 22, 1, 3, …, 23]` per head so
the runtime can use a split-half rotation; since attention only consumes
`q · k` and the permutation is identical on both sides, the logits are
unchanged (asserted numerically at `relRMS < 1e-6` on every export, and
inverted bit-for-bit on the FP32 round trip).

**Out of scope, with reasons:** `ablang1-heavy` / `ablang1-light` (a different
architecture — learned positional embeddings, `fairseq_mha`, GELU FFN, separate
vocabulary, no shared code), every `align=True` mode and
`restore(align=True)`'s spread search (external ANARCI/HMMER CLI plus pandas;
alignment is pure post-processing and never conditions the model), and
`random_init=True` (debug-only constructor). `batch_size` is input chunking,
not a model mode. AbLang2 is sequence-only: `|` is a chain-separator *token*,
not a structural complex.

## Reproduce the bundles and oracles

Everything downloaded or built stays inside this checkout.

```bash
uv venv .venv
VIRTUAL_ENV=.venv uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
VIRTUAL_ENV=.venv uv pip install -r tools/requirements-export.txt
.venv/bin/python -I tools/download_weights.py     # verifies pinned archive SHA-256
.venv/bin/python -I tools/export_ablang2.py       # reproducible, byte-for-byte
.venv/bin/python -I tools/dump_oracle.py
.venv/bin/python -I tools/verify_canonical.py
.venv/bin/python -I tools/summarize_milestone1.py
```

`ablang2-safetensors-v1` manifests record the model/precision, upstream commit,
parameter and tensor counts, the full `config` block, per-shard `byteLength` +
SHA-256, and the tensor→shard map. Shards include their header in the
**25,000,000-byte** cap. Row-split matrices use contiguous `parts` with
`row_start`; no AbLang2 tensor needs it, so the exporter additionally proves the
path at a forced 2,000,000-byte cap. `embed.weight` (the tied output
projection), `head.bias`, every LayerNorm affine and every 1-D bias stay **F32
in all precisions**; the five weight matrices per block are F32, F16, or
symmetric per-output-row I8 with a colocated F32 scale tensor in the same shard.
Activations and accumulation are F32 in every GPU variant.

| Precision | Shards | Total bytes | Max shard | Weight relRMS (ablang2 / tcrlang) | Output relRMS range | Min Pearson r |
| --- | --- | --- | --- | --- | --- | --- |
| `fp32` | 9 | 179,258,896 | 22,170,480 | 0.000e+00 / 0.000e+00 | 0.00e+00 … 0.00e+00 | 1.000000 |
| `fp16` | 4 | 89,862,488 | 24,129,040 | 2.056e-04 / 1.753e-04 | 1.06e-05 … 1.17e-03 | 0.999999 |
| `int8` | 2 | 45,472,800 | 23,468,552 | 7.622e-03 / 5.412e-03 | 1.35e-03 … 6.13e-02 | 0.997899 |

Identical shard geometry for both variants. The FP32 round trip reloads into a
fresh upstream `AbLang()` with `strict=True` and is **bit-exact**. The output
relRMS range and Pearson r span every mode of every fixture in
[`fixtures/export_metrics.json`](fixtures/export_metrics.json) and measure
*storage quantization alone*, independently of runtime arithmetic: FP16 and
INT8 bundles are dequantized back into the same CPU FP32 upstream model.

## Runtime API

```js
import { createAbLang2Engine } from "./webgpu/index.js";

const controller = new AbortController();
const engine = await createAbLang2Engine({
  baseUrl: "/weights/ablang2-paired", // contains fp32/, fp16/, int8/
  precision: "int8",
  cache: "cache",                     // "opfs" or "none" also supported
  useF16: false,                      // true uses shader-f16 when available
  allowSoftwareFallback: false,       // reject SwiftShader/llvmpipe adapters
  signal: controller.signal,
  onProgress: ({ phase, loadedBytes, totalBytes }) => {},
});
try {
  const result = await engine.run(["EVQLVESGGG…", "DIQMTQSPSS…"], {
    mode: "cdr_llr",
    positions: { heavyCdr: "SRWGGDGFYAMDY", lightCdr: "QQHYTTPPT" },
    signal: controller.signal,
    onProgress: ({ loaded, total }) => {},
  });
  console.log(result.llr, result.positions, result.wtLogProbs);
} finally {
  engine.destroy();
}
```

`createEngine` is an exported alias. `engine.run(input, options)` covers the
whole Mode Matrix; `engine.batch(inputs, options)` adds `batched: true` for one
padded forward over several sequences; `engine.forward(tokensOrPair, options)`
is the raw stack.

| Mode | Returns |
| --- | --- |
| `rescoding` | `hiddenStates` `[L, 480]` — post-final-LayerNorm residue embeddings |
| `seqcoding` | `embedding` `[480]` (upstream mean, special tokens included) and `residueMean` |
| `likelihood` | `logits` `[L, 26]`, unmasked |
| `probability` | `probabilities` `[L, 26]` |
| `restore` | `restored` string, `restoredTokens`, `predictedTokens`, `logits` |
| `confidence` | `confidence`, `perplexity`, `positionLogProbs`, `positions` |
| `pseudo_log_likelihood` (`pll`) | `pseudoLogLikelihood`, `pseudoPerplexity`, per-position log p |
| `llr` (`cdr_llr`) | `llr` `[P, 20]` in `MRHKDESTNQCGPAVIFYWL` order, `wtLogProbs`, `positionLogits` |

`stepwiseMasking: true` turns `likelihood`/`probability` into upstream's
`_predict_logits_with_step_masking` diagonal (every position masked, including
specials). `masked: false` takes LLRs from one unmasked pass instead of a
sweep. `positions` accepts an index array or a `{ heavyCdr, lightCdr }`
substring locator that returns absolute token positions across `|`.

`forward()` returns flat typed arrays — `hiddenStates` `[B*L, 480]`, `logits`
`[B*L, 26]`, `tokens`, `paddingMask`, `lengths`, `timingMs` — whose
`ArrayBuffer`s are independent of GPU residency and can be transferred to
another thread. `batch: n` runs a `[batch, length]` token block in one pass.
`rowOnly` (an integer, or one position per batch row) evaluates the MLM head at
those positions only and returns `logits` as `[batch, 26]`; that is what makes
masked-marginal PLL and CDR LLR sweeps cheap, and it is bit-identical to
slicing the full logits. `returnIntermediates: true` records the embedding, all
12 block outputs, the final LayerNorm and every head stage;
`returnAttentions: true` (or an array of layer indices) returns
`[B, 20, L, L]` post-softmax maps; `traceRow` narrows recorded traces to one
token.

`createCpuEngine({ baseUrl, precision, read })` from `cpu/index.js` exposes the
identical task interface with a synchronous FP32 `forward()`. It is a
correctness reference, not a fast path. Node-specific file reading lives in the
caller (`read(url) → ArrayBuffer`), never in the runtime.

The loader validates manifest dtypes, shapes, contiguous multipart rows,
parameter counts, shard lengths and SHA-256 through Web Crypto, and supports an
injected `read()`, browser `fetch`, the Cache API and OPFS. Storage denial or
quota errors degrade to a plain network fetch and surface as
`onProgress({ phase: "cache-warning" })`; missing or corrupt data fail hard.
Cache entries are keyed by bundle URL, so deployed weights want revisioned URLs.

A caller-supplied `device` is borrowed, not owned: `destroy()` releases only the
engine's own buffers and leaves the device usable. Otherwise the engine requests
a hardware adapter and destroys its own device. Software adapters are rejected
when `allowSoftwareFallback: false`. `destroy()` is idempotent.
`memoryUsage()` returns `{ bufferCount, transientBuffers, totalBytes,
residentBytes }`: resident weights survive inference, transients must be zero
at rest, and destruction must reach zero bytes. Scratch buffers are pooled by
size across blocks and destroyed in `finally` — including on thrown errors and
`AbortSignal` cancellation. Every allocation is checked against `maxBufferSize`
and `maxStorageBufferBindingSize` with a `RangeError` before any dispatch, and
each inference runs inside a WebGPU validation error scope. Concurrent
`forward()` or `run()` calls reject; device loss rejects every later forward;
non-finite GPU output throws rather than propagating silently.

## Mode Matrix verification

Every entry is the **worst measured relRMS** across all fixtures covering that
row. The gate is `relRMS < 1e-4` everywhere (ARCHITECTURE.md §6.1 explains why
`1e-6` applies to the weight round trip but not to a reimplemented FP32 stack).
FP32 columns compare against the original upstream FP32 oracles; FP16/INT8
columns compare against identically-quantized upstream oracles, so GPU
arithmetic error stays separable from weight-rounding error.

| Mode / coverage | Matrix row | CPU FP32 | CPU FP16 | CPU INT8 | GPU FP32 | GPU FP16 core | GPU FP16 `shader-f16` | GPU INT8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Intermediate traces: embedding, 12 blocks, final LN, head stages, logits | §3 #2 | 3.974e-06 | 2.872e-06 | 2.662e-06 | 4.533e-06 | 3.020e-06 | 3.020e-06 | 3.191e-06 |
| Post-softmax attention maps (layers 0 and 11) | §3 #3 | 2.772e-06 | — | — | 3.026e-06 | — | — | — |
| `rescoding` — residue embeddings `[L, 480]` | §3 #1 | 2.786e-06 | 2.872e-06 | 2.662e-06 | 3.148e-06 | 3.020e-06 | 3.020e-06 | 3.191e-06 |
| `seqcoding` — mean sequence embedding `[480]` | §3 #4 | 1.395e-06 | 1.520e-06 | 1.084e-06 | 1.554e-06 | 1.303e-06 | 1.303e-06 | 1.311e-06 |
| `likelihood` — unmasked logits `[L, 26]` | §3 #5 | 1.340e-06 | 1.419e-06 | 1.395e-06 | 1.571e-06 | 1.592e-06 | 1.592e-06 | 1.685e-06 |
| `probability` — softmax over all 26 tokens | §3 #6 | 3.614e-06 | 3.572e-06 | 3.107e-06 | 4.509e-06 | 3.943e-06 | 3.943e-06 | 4.193e-06 |
| `confidence` — special-masked mean log p | §3 #7 | 1.089e-06 | 2.580e-07 | 1.173e-06 | 1.311e-06 | 5.894e-07 | 5.894e-07 | 1.443e-06 |
| `pseudo_log_likelihood` — masked-marginal sweep | §3 #8 | 4.817e-07 | 1.970e-07 | 1.445e-07 | 7.100e-07 | 4.022e-07 | 4.022e-07 | 7.864e-07 |
| `likelihood`/`probability` with `stepwiseMasking` | §3 #9, 10 | 5.576e-06 | 1.826e-06 | 1.544e-06 | 6.174e-06 | 2.006e-06 | 2.006e-06 | 1.783e-06 |
| CDR-subset masked LLR over the 20 canonical residues | §3 #11 | 4.730e-06 | 6.934e-06 | 4.138e-06 | 4.756e-06 | 6.755e-06 | 6.755e-06 | 4.845e-06 |
| `restore` — `argmax(logits[:, 1:21]) + 1` at every `*` | §3 #12, 17 | 2.650e-06 | 8.854e-07 | 8.903e-07 | 2.956e-06 | 3.128e-06 | 3.128e-06 | 3.460e-06 |
| Padded 2-sequence batch (`-` key-side mask only) | §3 #18, 19 | 2.786e-06 | — | — | 3.143e-06 | — | — | — |

Worst over everything: **CPU 6.934e-06**, **GPU 6.755e-06** — both
far inside `1e-4`. Dashes mark coverage a precision's fixtures do not carry
(attention maps and the padded batch are FP32-only fixtures; their omitted keys
are listed in each fixture's `omitted_tensors`). GPU FP16 core and native
`shader-f16` agree to the last bit: `unpack2x16float` and `f32(f16)` are both
exact widenings, so the F32 accumulation that follows is identical.

Beyond the numbers, every run also re-checks the tokenizer against the fixture
(formatted string, token ids, `decodeTokens` round trip, the explicit-`-` /
`pad_sequence` equivalence, and the `fragmented=True` public-API quirk), that
`probability` rows sum to 1, that the wild-type LLR column is exactly zero, that
`restore` never replaces an `X` and never emits a special token, and that the
`restore_probe` keeps its mask tokens. A fixture tensor that stops being
compared fails the run.

End-to-end quantization quality — GPU output against the **original FP32**
oracle (`relRMS / Pearson r` of the full logits):

| Case | GPU FP32 | GPU FP16 core | GPU FP16 `shader-f16` | GPU INT8 |
| --- | --- | --- | --- | --- |
| `paired_compact` | 1.518e-06 / 1.000000 | 4.919e-04 / 1.000000 | 4.919e-04 / 1.000000 | 1.779e-02 / 0.999726 |
| `paired_short` | 4.347e-07 / 1.000000 | 9.009e-05 / 1.000000 | 9.009e-05 / 1.000000 | 3.745e-03 / 0.999988 |
| `restore_masked` | 1.391e-06 / 1.000000 | 4.814e-04 / 1.000000 | 4.814e-04 / 1.000000 | 2.146e-02 / 0.999622 |
| `tcrlang_paired` | 6.939e-07 / 1.000000 | 1.673e-04 / 1.000000 | 1.673e-04 / 1.000000 | 4.885e-03 / 0.999987 |

The widest relative errors land on the shortest inputs, as expected: fewer
positions, less averaging.

## Hardware WebGPU verification on NVIDIA GB10

```bash
npm run test:cpu                                     # 16/16
flock /tmp/denovo-webgpu-gpu.lock npm run test:gpu   # 6/6,  3.6 min
flock /tmp/denovo-webgpu-gpu.lock npm test           # 43/43, 71.3 min
```

Recorded: **`npm test` 43/43**, **`npm run test:gpu` 6/6**, **`npm run test:cpu`
16/16** — zero failures, zero cancellations, zero skips. The CPU case walks the
entire Mode Matrix including both 227-position masked-marginal sweeps, which is
what takes the hour.

Every hardware run must hold `/tmp/denovo-webgpu-gpu.lock` so parallel suites
cannot contend for the GPU. Tests **fail, never skip**, when Chromium, hardware
WebGPU, `shader-f16` (for its own explicit configuration), weights or fixtures
are missing. There are no npm dependencies and no install step.

Adapter, as reported by `GPUAdapter.info` inside headless Chromium:
`vendor: "nvidia"`, `description: "NVIDIA GB10"`, `device: "0x2e12"`,
`isFallbackAdapter: false`; `nvidia-smi` confirms **NVIDIA GB10**, driver
`580.159.03`, Node 22.21.1, aarch64. Limits in use:
`maxBufferSize = 268,435,456`, `maxStorageBufferBindingSize = 134,217,728`,
`maxComputeWorkgroupsPerDimension = 65,535`. The harness rejects
`isFallbackAdapter` and any adapter whose info matches
`swiftshader|llvmpipe|lavapipe|software|warp|basic render`, and asserts the
vendor is NVIDIA before loading a single weight.

Browser harnesses bind `127.0.0.1` on **port 0** only. The tested executable is
`~/.cache/ms-playwright/chromium-1243/chrome-linux-arm64/chrome`; `CHROME_PATH`
overrides it. Profiles, XDG directories and temporary files stay in the ignored
project-local `.cache/`.

```text
--headless=new --no-sandbox --disable-gpu-sandbox --ozone-platform=headless
--no-first-run --no-default-browser-check --disable-background-networking
--disable-component-update --disable-sync --disable-default-apps
--enable-unsafe-webgpu --enable-webgpu-developer-features --ignore-gpu-blocklist
--enable-features=Vulkan --use-angle=vulkan --use-vulkan=native
--disable-vulkan-surface --enable-dawn-features=vulkan_enable_f16_on_nvidia
```

`DISPLAY`/`WAYLAND_DISPLAY` are unset and
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` is used when present.
No exclusive GPU reservation is taken.

**Buffer and memory hygiene** — verified for all four configurations:

| Check | Result |
| --- | --- |
| `transientBuffers` after every normal inference | **0**, with `totalBytes` back to the resident weight total |
| `transientBuffers` after an invalid input (`TypeError`/`RangeError`) | **0** |
| Oversized allocation (`maxBufferSize + 4`, `maxStorageBufferBindingSize + 4`) | `RangeError` before any dispatch; **0** transients |
| `transientBuffers` after an injected mid-inference failure | **0** |
| `transientBuffers` after `AbortSignal` cancellation (in-flight and mid-sweep) | **0** |
| Concurrent `forward()` | rejected; the in-flight run completes untouched |
| Idempotent `destroy()` → `memoryUsage()` | **0 buffers, 0 bytes** |
| External `device` after engine destruction | still usable (`writeBuffer` + `onSubmittedWorkDone` succeed) |
| Non-finite readback (deliberately NaN-poisoned `head.bias`) | throws `Nonfinite GPU output`; **0** transients |
| `forward()` on a destroyed engine | rejects with `Engine destroyed` |
| WebGPU validation error scope + `uncapturederror` | empty for every run |

**Web Worker, offline storage and private mode** —
[`fixtures/browser_metrics.json`](fixtures/browser_metrics.json):

| Check | Result |
| --- | --- |
| Real module Worker importing `shared/` + `webgpu/`, hardware adapter | pass, both stores (cold load 540 / 631 ms, cached reload 332 / 312 ms) |
| Cache API offline reload with `fetch` throwing `TypeError("offline")` | pass, relRMS vs oracle `1.685e-06`, drift vs the online run **0** |
| OPFS offline reload with `fetch` throwing `TypeError("offline")` | pass, same relRMS, drift **0** |
| Transferred `Float32Array` logits (zero-copy `ArrayBuffer` handoff) | pass |
| Worker `transientBuffers` / bytes after `destroy()` | **0 / 0** |
| `caches.open` → `DOMException("…", "SecurityError")` | graceful fallback, 1 warning, **exact** parity (relRMS 0) |
| `navigator.storage.getDirectory` → `DOMException("…", "QuotaExceededError")` | graceful fallback, 1 warning, **exact** parity (relRMS 0) |

**Warm latency on GB10.** Medians and means of 9 complete `forward()` calls
after 3 warm-up runs, including command encoding and readback, excluding weight
load and first pipeline compilation. Cold load is the full fetch + SHA-256
verification + GPU upload of a bundle served from localhost with `cache: "none"`.

| Configuration | Weight bytes resident | Cold load ms (ablang2 / tcrlang) | L=25 `paired_compact` med / mean | L=232 `paired_short` med / mean | L=232 `tcrlang_paired` med / mean | L=232 `rowOnly` med |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 | 179,243,676 | 863 / 841 | 9.0 / 9.1 | 27.0 / 26.7 | 27.1 / 26.9 | 26.5 |
| FP16 core | 89,848,476 | 463 / 390 | 7.9 / 8.0 | 24.2 / 24.1 | 23.6 / 23.6 | 23.7 |
| FP16 `shader-f16` | 89,848,476 | 422 / 403 | 8.9 / 9.1 | 24.0 / 24.3 | 24.0 / 24.0 | 23.9 |
| INT8 | 45,454,236 | 245 / 232 | 6.3 / 6.7 | 22.4 / 22.5 | 21.6 / 22.3 | 22.0 |

`rowOnly` costs the same as a full forward because the 12 encoder blocks
dominate; its win is avoiding `[L, 26]` readback and head work per masked
position, which is what keeps a 227-position masked-marginal PLL at ~5 s
instead of minutes. Per-case, per-tensor and per-mode numbers live in
`fixtures/gpu_*_metrics.json`, `fixtures/cpu_metrics.json`,
`fixtures/browser_metrics.json` and `fixtures/demo_metrics.json`.

## Demo and vendor contract

```bash
node tools/serve.mjs                              # prints an ephemeral localhost URL
node sync-upstream.mjs .cache/vendor-smoke        # dry-run preview
node sync-upstream.mjs .cache/vendor-smoke --write
```

[`demo/`](demo/index.html) is a static page with no build step: variant
(`ablang2-paired` / `tcrlang-paired`), precision (`int8` / `fp16` / `fp32`) and
offline-storage selectors, all eight analysis modes, paired Heavy/Light (or
α/β) inputs with Trastuzumab / masked-antibody / human-TCR presets, CDR motif
fields, a progress bar, a Cancel button wired to an `AbortController`, a
per-position canvas heat map with substitution hover, a restored-sequence diff,
CSV/FASTA/JSON downloads and an explicit **Release GPU** button. The browser
suite drives every mode on real hardware, checks each one paints the canvas and
produces a non-trivial download, switches variants, cancels a masked sweep and
confirms Release GPU frees the engine.

`sync-upstream.mjs` copies **only** `shared/`, `webgpu/`, `cpu/`, `LICENSE` and
`README_WEBGPU.md`. Dry-run is the default; `--write` is explicit; unknown flags
and a missing destination are usage errors; symlinks are refused on both the
source and the destination side. `test/package.test.mjs` asserts the previewed
and written file lists are exactly the allowlist, byte-for-byte, that no
`weights/`, `fixtures/`, `tools/`, `test/`, `demo/`, `.venv/` or `.cache/` entry
appears, that the vendored copy imports in bare Node with no install, and that
`shared/`, `cpu/` and `webgpu/` contain zero `node:*` imports, zero non-relative
specifiers and no Node globals. Only `.cache/vendor-smoke` is ever written; no
host checkout is touched. References to `fixtures/` and `ARCHITECTURE.md` point
at this source checkout — the evidence files are deliberately not vendored.

## Proposed `denovo.run` port mapping

| Artifact | Mapping |
| --- | --- |
| `SequenceSet` input | Paired `{ heavy, light }` (or `{ alpha, beta }`) chains plus a stable sequence ID; either chain may be empty, and `*` marks positions to restore. Formatting to `<heavy>\|<light>` and tokenization are upstream-exact, so hosts submit biological sequences, not tokens |
| `ResidueTrack` output | Per-position tracks aligned to token index: 480-channel `rescoding` embeddings, the 20-channel CDR LLR matrix, `probability` over the 26-token vocabulary, or masked wild-type log p from the PLL sweep |
| `SequenceSet` output | Germline-bias-free restoration — `restore` writes only the 20 canonical residues, only where the input carried `*`, and never touches an `X`; provenance is the per-position mask/source flag |
| `Collection` output | Per-sequence antibody "humanness"-style `confidence` and perplexity, masked-marginal `pseudo_log_likelihood` / pseudo-perplexity, `seqcoding` sequence embeddings, and paired TCR scoring from the `tcrlang-paired` bundle — each tagged with variant, precision and the upstream commit |
| `StructureArtifact` input | **Not applicable.** AbLang2 is sequence-only; a host that holds a structure must extract chains explicitly before scoring. Coordinates never condition the model |

Antibody humanness, CDR LLR, restoration and TCR scoring all run off the same
resident bundle: one `createAbLang2Engine` per variant/precision, then as many
`run()` calls as needed. Model assets stay an independently served, revisioned
bundle; no host application files are modified by this package.
