# PALM WebGPU

Browser-native **PALM** amyloid and aggregation prediction in dependency-free ES modules
and WGSL, plus the reusable MIT **`esm2-webgpu`** backbone it is built on. Every neural
operation — ESM-2 embedding and `token_dropout`, LayerNorm, Q/K/V, split-half RoPE,
masked attention, GELU FFN, LightAttention Conv1D, masked softmax-over-length, the
`Linear → ReLU → BatchNorm1d → Linear` head and all six reductions — runs as a WGSL
compute shader. The CPU does tokenization/OneHot indexing, weight upload, command
encoding and readback, and nothing else.

Ships a JavaScript FP32 CPU correctness reference, deterministic upstream PyTorch oracle
fixtures for every mode, a static demo, and a hardware WebGPU test suite that **fails,
never skips**, when hardware WebGPU, weights or fixtures are missing.

## Provenance and license

| | |
| --- | --- |
| Upstream code | [`novonordisk-research/PALM`](https://github.com/novonordisk-research/PALM) v1.2.0, commit `8cf063e614c920baf0398fbafdc4b5b19c9c0a87` (MIT) |
| Backbone weights | [`facebook/esm2_t6_8M_UR50D`](https://huggingface.co/facebook/esm2_t6_8M_UR50D), revision `c731040fcd8d73dceaa04b0a8e6329b345b0f5df` (MIT, last modified 2023-03-21) |
| Head architecture | LightAttention, [`HannesStark/protein-localization`](https://github.com/HannesStark/protein-localization) (MIT) |
| Export format | `palm-safetensors-v1`, shard cap **25,000,000 bytes** including header |
| This port | MIT — see [LICENSE](LICENSE) for all four upstream notices |

Upstream sources are vendored read-only at `.cache/palm` and are never modified: every
oracle executes the **unmodified** upstream `LightAttentionModule` over a stock
`transformers.EsmModel`.

## Architecture

Three variants share one head hyper-parameter set (`output_dim=1`, `kernel_size=5`,
`post_attention=mlp`, `conv1d_output_dim=-1`, `reduction_mode=weighted_mean_three`); only
`optimal_cutoff` differs per fold. Full audit with upstream line references, pruning
proofs and determinism evidence: [ARCHITECTURE.md](ARCHITECTURE.md).

| Variant | Embedder | H | Head | Trained on |
| --- | --- | --- | --- | --- |
| `PALM` | ESM-2 8M | 320 | 5-fold LightAttention | WaltzDB fibrillation |
| `PALM_NNK` | ESM-2 8M (same weights) | 320 | 5-fold LightAttention | CANYA NNK |
| `PALM_NNK_OH` | OneHot 20-dim | 20 | 5-fold LightAttention | CANYA NNK |

Two upstream behaviours dominate correctness and are reproduced exactly:

* **The `:s_len` slice.** `embedders.py:177` slices `last_hidden_state[b, :L]` using the
  **raw string length**, so row 0 is `<cls>` and the C-terminal residue and `<eos>` are
  dropped. It is *not* the conventional `[1:L+1]` window (max\|Δ\| = 1.538 on `KLVFFAE`).
  `createPalmEngine` uses `[:L]`; `createEsm2Engine` returns both.
* **`token_dropout` in `eval()`.** `EsmEmbeddings.forward` has no `self.training` guard,
  so every embedding is scaled by `0.88 / (1 - n_mask/src_lengths)` — by 0.88 even with
  zero masks. `EsmModel.forward` never forwards `attention_mask`, so `src_lengths` is the
  **padded batch width**, not the per-sequence token count, and padded rows are *not*
  zeroed. Reproducing the padded-width rule gives relRMS 0; the per-sequence rule gives
  8.362e-01. Pass `embeddingsAttentionMask: true` for checkpoints that do forward it.

Pruned with proof (`pooler`, `contact_head`, `lm_head`, `position_embeddings`): zeroing
them moves `last_hidden_state` by max\|Δ\| = 0.0, or the key never loads at all. RoPE
`inv_freq` is a **persistent** buffer and ships with the weights — recomputing the closed
form instead costs relRMS 1.483e-04.

### Reusable MIT `esm2-webgpu` backbone

`webgpu/esm2-shaders.js` + `webgpu/esm2-engine.js` are config-driven with **zero hardcoded
dimensions**. Every kernel is uniform-parameterised, so one pipeline per (kernel, storage
dtype) covers every sequence length, batch size and checkpoint:

| Preset | Layers | Hidden | Heads | `head_dim` | FFN |
| --- | --- | --- | --- | --- | --- |
| `esm2_t6_8M` | 6 | 320 | 20 | 16 | 1280 |
| `esm2_t12_35M` | 12 | 480 | 20 | 24 | 1920 |
| `esm2_t30_150M` | 30 | 640 | 20 | 32 | 2560 |
| `esm2_t33_650M` | 33 | 1280 | 20 | 64 | 5120 |

`validateEsm2Config` rejects odd `head_dim`, non-rotary position embeddings, non-GELU
activations and `emb_layer_norm_before` checkpoints up front. Split-half RoPE reads the
uploaded `inv_freq` buffer, so any even `head_dim` works unchanged.

## Reproduce the bundles and oracles

Everything downloaded or built stays inside this checkout.

```bash
mkdir -p .cache/tmp
export UV_CACHE_DIR="$PWD/.cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export TMPDIR="$PWD/.cache/tmp" HF_HOME="$PWD/.cache/huggingface" XDG_CACHE_HOME="$PWD/.cache/xdg"
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r tools/requirements-export.txt
.venv/bin/python tools/download_weights.py     # SHA-256 verified, pinned revision
.venv/bin/python tools/export_palm.py          # FP32/FP16/INT8 bundles + export_metrics.json
.venv/bin/python tools/dump_oracle.py          # fixtures/oracle_*.json + .bin
```

The exporter reloads every bundle back into the upstream PyTorch model before any oracle
runs: FP32 must be **bit-identical** (`torch.equal`) to the original checkpoint, and
FP16/INT8 are dequantized into the same CPU FP32 model so
[`export_metrics.json`](fixtures/export_metrics.json) measures *storage* quantization
independently of runtime arithmetic.

### Export table

Measured, from `fixtures/export_metrics.json`.

| Bundle | Precision | Params | Tensors | Bytes | Shards | Max shard | Weight relRMS (esm2 / head) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `esm2_t6_8M` | fp32 | 7,409,008 | 105 | 29,648,008 | 2 | 24,711,424 | 0.000e+00 / — |
| `esm2_t6_8M` | fp16 | 7,409,008 | 105 | 14,902,120 | 1 | 14,902,120 | **0.000e+00** / — |
| `esm2_t6_8M` | int8 | 7,409,008 | 105 | 7,602,656 | 1 | 7,602,656 | 8.643e-03 / — |
| `palm` | fp32 | 12,584,383 | 175 | 50,356,224 | 3 | 24,711,424 | 0.000e+00 / 0.000e+00 |
| `palm` | fp16 | 12,584,383 | 175 | 25,267,760 | 2 | 24,220,180 | **0.000e+00** / 1.910e-04 |
| `palm` | int8 | 12,584,383 | 175 | 12,812,040 | 1 | 12,812,040 | 8.643e-03 / 4.362e-03 |
| `palm_nnk` | fp32 | 12,584,383 | 175 | 50,356,224 | 3 | 24,711,424 | 0.000e+00 / 0.000e+00 |
| `palm_nnk` | fp16 | 12,584,383 | 175 | 25,267,760 | 2 | 24,220,180 | **0.000e+00** / 1.900e-04 |
| `palm_nnk` | int8 | 12,584,383 | 175 | 12,812,040 | 1 | 12,812,040 | 8.643e-03 / 4.777e-03 |
| `palm_nnk_oh` | fp32 | 24,375 | 70 | 103,848 | 1 | 103,848 | — / 0.000e+00 |
| `palm_nnk_oh` | fp16 | 24,375 | 70 | 57,328 | 1 | 57,328 | — / 1.735e-04 |
| `palm_nnk_oh` | int8 | 24,375 | 70 | 37,064 | 1 | 37,064 | — / 6.249e-03 |

**The ESM-2 FP16 bundle is lossless.** All 105 published `esm2_t6_8M` float32 tensors have
their low 13 mantissa bits zero — the release was produced from FP16 values — so
`w.half().float() == w` exactly for every one of them.

Quantized PyTorch vs original FP32 PyTorch, worst over all variants and sequences:

Columns are relRMS; the last is the worst absolute deviation over `seq_score` and
`residue_scores` (both probabilities in `[0, 1]`).

| Precision | `palm_input` | `seq_score` | `residue_scores` | worst score max\|Δ\| |
| --- | --- | --- | --- | --- |
| fp32 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| fp16 | **0.000e+00** | 9.338e-05 | 1.739e-04 | 5.113e-05 |
| int8 | 2.016e-02 | 4.168e-02 | 4.601e-02 | 2.540e-02 |

INT8 is a size/quality trade, not a parity target: PyTorch-side it moves a sequence score
by up to 9.138e-03 and a residue probability by up to 2.540e-02, and end to end on GB10 a
per-fold sequence score by up to 1.625e-02. The per-fold `optimal_cutoff` values sit at
0.31–0.42, so no binary call flips on any fixture sequence (`callsUnchanged: true` in
every GPU metrics file).

F32 exceptions, documented in each manifest's `fp32_exceptions`: all 0-D/1-D tensors
(biases, LayerNorm, BatchNorm1d buffers, `temperature`, `inv_freq` — `running_var` holds a
**denormal** channel at 5.605e-45 that would flush to zero in F16), the 33×320 token table,
and the final `[1, 32]` `mlp.4.weight` (128 bytes, lands directly on the sigmoid logit).

## Runtime API

```js
import {createPalmEngine} from './webgpu/index.js';

const controller = new AbortController();
const engine = await createPalmEngine({
  baseUrl: '/weights/palm',   // also palm_nnk, palm_nnk_oh; contains fp32/ fp16/ int8/
  precision: 'fp16',
  cache: 'cache',             // 'opfs' | 'none'
  useF16: true,               // native shader-f16 when the device has it; false = unpack2x16float
  device,                     // optional external GPUDevice (stays alive on destroy())
  read,                       // optional read(url) -> ArrayBuffer, for non-fetch hosts
  signal: controller.signal,
  onProgress: ({phase, loaded, total}) => console.log(phase, loaded, total),
});
try {
  const out = await engine.score(fastaText, {
    inputType: 'fasta',       // 'sequences' (default) | 'fasta' | 'csv'
    folds: ['fold1'],         // default: the 5-fold ensemble
    reductionMode: 'max',     // override weighted_mean_three
    maskPlaceholder: '#',
    esmBatching: 'sequential',// upstream CPU batching; 'padded' = one padded ESM-2 batch
    attentionMode: 'auto',    // 'materialized' | 'streaming'
    returnIntermediates: false,
    timing: 'split',          // 'total' = one submission; 'split' = true esm/head GPU split
    signal: controller.signal,
  });
  for (const r of out.results)
    console.log(r.name, r.seqScore, r.residueScores, r.summary.highRiskPositions, r.perFoldCall);
  console.log(out.timingMs);  // { esmMs, headMs, totalMs, phase }
} finally {
  engine.destroy();           // idempotent
}
```

`createEsm2Engine({baseUrl: '/weights/esm2_t6_8M', ...})` exposes the backbone alone:
`engine.embed(input, {padded, maskPlaceholder, returnIntermediates, attentionMode})`
returns per sequence `tokens`, `lastHiddenState`, `residueEmbeddings` (`[1:L+1]`),
`palmInput` (the PALM `[:L]` slice) and `meanPooled`.

`webgpu/index.js` also re-exports the whole dependency-free shared layer — `loadWeights`,
`parseSafetensors`, `decodeTensor`, `diffStats`, `ESM2_PRESETS`, `PALM_HEAD_PRESETS`,
`ESM2_VOCAB`, `tokenizeSequence`, `tokenizeSequences`, `oneHotEncode`, `parseFasta`,
`parseCsvSequences`, `aggregateFolds`, `formatSequencesCsv`, `formatResiduesJson` — so a
vendored copy needs no second import path.

All outputs are plain `Float32Array`/`Int32Array` over freshly allocated `ArrayBuffer`s,
so they hand off zero-copy as `Transferable` from a Worker (exercised in
`test/worker.js`).

### Memory and lifecycle

Every GPU buffer goes through a tracked allocator. Scratch buffers are pooled and reused
within an inference; traced intermediates are *pinned* so a later allocation can never
overwrite one; everything transient is destroyed in `finally`, including on thrown errors
and `AbortSignal` cancellation.

```js
engine.memoryUsage();
// { liveBuffers, liveBytes, residentBuffers, residentBytes, transientBuffers, transientBytes }
```

`maxBufferSize` and `maxStorageBufferBindingSize` are checked **before anything is
encoded**, with a message that names the tensor and the limit.

### WGSL kernels

`webgpu/esm2-shaders.js` — `tokenStats` (per-sequence `token_dropout` denominator),
`embedding` (gather + `masked_fill` + rescale), `norm` (LayerNorm, `eps` by uniform),
`matmul` (tiled `Y = X Wᵀ + b`, F32 / F16 core / F16 native / packed I8), `rope`
(split-half, uploaded `inv_freq`), `scores` + `softmax` + `context` (materialized
attention with an additive key mask), `streamingAttention` (online softmax, no `[B,H,L,L]`
tensor), `gelu` (exact erf via Abramowitz–Stegun 7.1.26, \|ε\| ≤ 1.5e-7), `residual`,
`scale` (the pre-RoPE `head_dim**-0.5` on Q), `meanPool`.

`webgpu/palm-shaders.js` — `permute` (`[B,T,C] → [B,C,T]`, the `padded_input` trace),
`convolution` (batched Conv1D over the exported `[CI·KW, CO]` layout with symmetric
`KW/2` zero padding, batch index in `workgroup_id.z` so sequences never bleed across batch
boundaries), `maskFill`, `maskedSoftmax` (over length `L` per channel, `-1e9` fill,
stable max-sub-exp-sum), `applyAttention`, `relu`, `batchNorm` (eval-mode running stats),
`logitMean`, `reduce` (all six reductions), `oneHot`.

Storage is F32, F16 (`unpack2x16float`, or native `f16` when the device reports
`shader-f16`) or packed 4×I8 `u32` with a per-output-channel F32 `scale`. **Accumulation
and all activations are F32 in every variant.** The I8 scale axis follows the export
format: axis 0 (per output row) for `[O, I]` Linear weights, axis 1 (per output channel
`co`) for `[CI·KW, CO]` Conv1D weights.

`attentionMode: 'auto'` materializes the attention logits while they fit in 16 MiB and
switches to the streaming kernel beyond that, so L = 1024 stays far under
`maxStorageBufferBindingSize`. The two paths agree to relRMS **1.94e-07** (fp32),
**2.17e-07** (fp16) and **1.76e-07** (int8) on Aβ42.

## Test results

### CPU reference vs FP32 PyTorch (`npm run test:cpu`)

504 tensors over Modes A–F, from `fixtures/cpu_metrics.json`:

| Mode | Fixture | Tensors | Worst relRMS | Worst tensor |
| --- | --- | ---: | --- | --- |
| **A** 5-fold ensemble | `oracle_a_palm_ensemble` | 152 | 2.073e-06 | `asyn140/fold2/attention_conv` |
| **B** single fold | `oracle_b_palm_fold1` | 13 | 1.236e-06 | `abeta42/fold1/attention_applied` |
| **B** `#` masked | `oracle_b_palm_masked` | 50 | 1.765e-06 | `abeta_masked/fold4/mlp_logits` |
| **C** `PALM_NNK` | `oracle_c_palm_nnk` | 82 | 3.100e-06 | `klvffae/fold3/residue_probs` |
| **D** `PALM_NNK_OH` | `oracle_d_palm_nnk_oh` | 119 | 5.121e-07 | `abeta42/fold5/residue_probs` |
| **E** batch / padding / `max` | `oracle_e_palm_batch` | 77 | 1.474e-06 | `cpu_path/fold1/attention_applied` |
| **F** backbone `[1:L+1]` | `oracle_f_esm2_backbone` | 11 | 1.210e-06 | `klvffae/residue_embeddings` |

### GB10 WebGPU vs FP32 PyTorch, every intermediate (`fp32`)

Identical 504 tensors, from `fixtures/gpu_fp32_metrics.json`:

| Mode | Tensors | Worst relRMS | Worst tensor |
| --- | ---: | --- | --- |
| **A** 5-fold ensemble | 152 | 3.023e-06 | `klvffae/fold5/mlp_logits` |
| **B** single fold | 13 | 1.649e-06 | `abeta42/fold1/attention_applied` |
| **B** `#` masked | 50 | 1.702e-06 | `abeta_masked/esm/layer.1` |
| **C** `PALM_NNK` | 82 | 3.193e-06 | `klvffae/fold3/residue_probs` |
| **D** `PALM_NNK_OH` | 119 | 4.418e-07 | `asyn140/fold2/residue_probs` |
| **E** batch / padding / `max` | 77 | 1.788e-06 | `cpu_path/fold1/feature_conv` |
| **F** backbone `[1:L+1]` | 11 | 1.429e-06 | `klvffae/residue_embeddings` |

Every tensor of every mode — tokens, attention mask, post-`token_dropout` embedding, all
six ESM-2 layers, `emb_layer_norm_after`, `last_hidden_state`, the `[:L]` PALM input, and
per fold `feature_conv` / `attention_conv` / `attention_masked` / `attention_weights` /
`attention_applied` / `mlp_logits` / `residue_probs` / `seq_score` / `temperature`, plus
the ensemble track and score — is below the **1e-4** bar, with 3.023e-06 the worst.

### GB10 WebGPU at every precision

Each quantized precision is gated twice: against the **identically-quantized PyTorch**
oracles (`oracle_quant_*`), and tensor-by-tensor across the whole Mode Matrix against the
FP32 CPU reference reading the **same quantized bundle** — which separates GPU arithmetic
error from weight-quantization error on the modes the quantized oracles do not carry
(batched/`max`, the standalone backbone, and the five non-default reductions).

| Precision / mode | vs quantized PyTorch | vs same-bundle CPU reference | Tensors gated |
| --- | --- | --- | ---: |
| `fp32` core | 99 tensors, worst **3.193e-06** | 157 tensors, worst **1.470e-06** | 504 + 99 + 157 |
| `fp16` core `unpack2x16float` | 99 tensors, worst **3.874e-06** | 959 tensors, worst **2.678e-06** | 99 + 959 |
| `fp16` native `shader-f16` | 99 tensors, worst **3.874e-06** | 959 tensors, worst **2.678e-06** | 99 + 959 |
| `int8` packed 4×I8 | 99 tensors, worst **2.874e-06** | 959 tensors, worst **2.789e-06** | 99 + 959 |

The two FP16 paths are numerically identical by construction — `f32(w[i])` on an `f16`
storage value and `unpack2x16float(w[i/2u])[i%2u]` produce the same F32 input to the same
F32 accumulation — and measure identically; they differ only in speed (below).

End-to-end quality against **original FP32 PyTorch** (recorded, never gated; worst
per-fold absolute `seq_score` delta):

| Precision | Aβ42 (L=42) | KLVFFAE (L=7) | α-synuclein (L=140) | Binary calls |
| --- | --- | --- | --- | --- |
| `fp32` | 2.384e-07 | 1.192e-06 | 1.788e-07 | unchanged |
| `fp16` (both paths) | 1.127e-05 | 3.171e-05 | 4.351e-06 | unchanged |
| `int8` | 2.720e-03 | 1.625e-02 | 3.149e-03 | unchanged |

### Device, commands and warm latency

```bash
npm run test:cpu                                        # no GPU needed
flock /tmp/denovo-webgpu-gpu.lock npm run test:gpu      # hardware WebGPU only
flock /tmp/denovo-webgpu-gpu.lock npm test              # everything, serialised
node sync-upstream.mjs .cache/vendor-smoke --write
```

Headless Chromium (Playwright build, `chrome-linux-arm64`) with
`--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --use-vulkan=native
--enable-dawn-features=vulkan_enable_f16_on_nvidia` and
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`.

| | |
| --- | --- |
| Adapter | `vendor: nvidia`, `isFallbackAdapter: false`, subgroup size 32 (NVIDIA GB10) |
| Features | `core-features-and-limits`, `shader-f16` |
| `maxBufferSize` | 4,294,967,292 |
| `maxStorageBufferBindingSize` | 2,147,483,644 |
| `maxComputeWorkgroupsPerDimension` | 65,535 |
| `maxComputeWorkgroupStorageSize` | 16,384 |

Warm median of 5 runs after 2 warmups, full 5-fold PALM ensemble, single submission per
`score()`; cold load is bundle fetch + SHA-256 verification + GPU upload over loopback.

| Sequence | L | `fp32` | `fp16` core | `fp16` native | `int8` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `KLVFFAE` | 7 | 7.8 ms | 10.2 ms | **5.2 ms** | 9.0 ms |
| Aβ42 | 42 | 6.9 ms | 10.1 ms | **5.1 ms** | 9.0 ms |
| α-synuclein | 140 | 9.0 ms | 11.6 ms | **6.7 ms** | 10.3 ms |
| synthetic (streaming attention) | 512 | 34.0 ms | 38.7 ms | **33.1 ms** | 36.9 ms |
| **Cold load, `palm` bundle** | | 228 ms / 50.3 MB | 133 ms / 25.2 MB | 138 ms / 25.2 MB | 72 ms / 12.8 MB |

With `timing: 'split'` the embedder and head are submitted separately: at L=140 `fp16`
native spends 4.9 ms in ESM-2 and 3.0 ms across all five LightAttention folds; at L=512
the embedder dominates at 29.6 ms versus 5.7 ms of head.

Native `shader-f16` is ~2× faster than the `unpack2x16float` core path on GB10 at short
lengths and converges with it once the embedder dominates.

### Buffer hygiene, admission and lifecycle

All four precision runs report, from `engine.memoryUsage()`:

| Checkpoint | `transientBuffers` | `transientBytes` |
| --- | ---: | ---: |
| Baseline (weights resident) | 0 | 0 |
| After a normal inference | 0 | 0 |
| After a thrown error mid-encode (injected pipeline failure) | 0 | 0 |
| After `AbortSignal` cancellation at ESM-2 layer 2 | 0 | 0 |
| After invalid-input rejection (9 cases) | 0 | 0 |
| After an admission rejection | 0 | 0 |

`destroy()` is idempotent and leaves `liveBuffers: 0, liveBytes: 0`; a destroyed engine
throws on `score()`; and an **externally supplied `GPUDevice` stays usable** after every
engine built on it is destroyed. No uncaptured WebGPU errors in any run.

Admission checks fire before dispatch: a `maxStorageBufferBindingSize + 4` allocation is a
`RangeError`; a **mock low-limit device** (4 KiB limits) rejects both `buffer()` and
`admit()` with the limit named; and a synthetic **L = 5246** sequence with
`attentionMode: 'materialized'` fails with
`ESM-2 attention logits for batch 1 x width 5248 (use attentionMode 'streaming' for long
sequences) needs 2203320320 bytes, above maxStorageBufferBindingSize 2147483644` — before
a single compute pass is encoded.

The engine remains fully usable after a cancelled run (verified by re-scoring).

### Web Worker, Cache API, OPFS and private mode

From `fixtures/browser_metrics.json`, all inside headless Chromium with the real GPU:

| Check | Result |
| --- | --- |
| Module `Worker`, `cache: 'cache'` | cold 285 ms, warm-from-storage 239 ms, offline relRMS **0** |
| Module `Worker`, `cache: 'opfs'` | cold 320 ms, warm-from-storage 255 ms, offline relRMS **0** |
| Zero-copy handoff | 42-residue `Float32Array` transferred, not cloned |
| Worker `destroy()` | `liveBuffers: 0, liveBytes: 0` |
| Cache API `SecurityError` (Safari Private Mode) | inference completed, 2 fallback warnings |
| OPFS `QuotaExceededError` | inference completed, 2 fallback warnings |

Offline runs execute with `globalThis.fetch` replaced by a throwing stub, so every byte
genuinely comes from storage, and reproduce the warm result **bit-for-bit** (relRMS 0).

### Demo and vendor contract

From `fixtures/demo_metrics.json` — the demo is driven in headless Chromium against the
real GB10 GPU:

| Run | Result |
| --- | --- |
| `palm` / fp16 / 5-fold | Complete · 82.1 ms, 210 fold dots, ensemble curve |
| `palm_nnk` / int8 / 5-fold | Complete · 70.4 ms, 35 fold dots |
| `palm_nnk_oh` / fp32 / `fold3` | Complete · 32.3 ms, 140 fold dots, no ensemble curve |
| `palm` / `#`-masked Aβ42 | Complete · 49.0 ms, score 0.669956 |
| `palm` / 2-record FASTA | Complete · 17.4 ms, 2 summary rows, both plottable |
| Downloads | 15 files (CSV + JSON + FASTA per run), all non-empty and well-formed |
| Cancel | in-flight run aborted, status `Cancelled.` |
| Release GPU | 172 buffers / 25,315,064 bytes → **0 / 0** |
| Vendored copy | `shared/`+`webgpu/`+`cpu/` imported from `.cache/vendor-smoke` and scored a real sequence, 0 buffers after destroy |

`demo/` is a static, zero-dependency page: variant / precision / fold selectors, a native
`shader-f16` toggle, offline-storage selector, sequence-or-FASTA textarea with Aβ42,
α-synuclein, KLVFFAE and `#`-masked presets, a progress bar, Cancel and Release GPU
buttons, an interactive SVG residue profile (per-fold dots, ensemble curve, the 0.5
threshold line, shaded high-risk spans, hover readout), a per-sequence summary table and
CSV/JSON/FASTA downloads.

`sync-upstream.mjs` copies **only** `shared/`, `webgpu/`, `cpu/`, `LICENSE` and
`README_WEBGPU.md` — 15 files, verified by name — and is a dry run unless `--write` is
given. It rejects symlinks on both ends, requires a destination, rejects unknown flags,
and never touches `weights/`, `fixtures/`, `tools/`, `test/`, `demo/`, `.venv/` or
`package.json`. The written tree is imported and executed by the test suite to prove it is
self-contained.

## Proposed `denovo.run` port mapping

| Upstream concept | `denovo.run` type | Contents |
| --- | --- | --- |
| Input FASTA / sequence list | `SequenceSet` | One record per sequence; `#` is a valid residue character for `PALM` / `PALM_NNK` |
| `o_unflattened[j, :seq_len]` (ensemble mean of post-sigmoid probabilities) | `ResidueTrack` | Per-residue amyloid propensity in `[0, 1]`, length L, aligned to the input sequence. Per-fold tracks ship as five sibling tracks for consensus display |
| `o_reduced` + summary | `Collection` | Per-sequence `ensemble_seq_score`, `high_risk_span_count` (contiguous runs above the 0.5 residue threshold), `fold_consensus` (folds above their own `optimal_cutoff`, out of 5), plus `mean/max/min_residue_score` |

Concretely: `engine.score()` already returns exactly these shapes —
`results[i].residueScores` is the `ResidueTrack`, `results[i].perFold[fold].residueScores`
the five sibling tracks, and `{seqScore, perFoldCall, summary.highRiskPositions}` the
`Collection` row. `formatSequencesCsv` and `formatResiduesJson` emit upstream
`inference.py`'s own `__sequences.csv` / `__residues.json` layouts.

The residue track carries PALM's documented one-position shift: index `i` is driven by
`<cls>` for `i = 0` and by residue `i` for `i ≥ 1`, and the C-terminal residue never
contributes its own embedding row. Any UI that overlays the track on the sequence must
either reproduce that convention or state the offset; `createEsm2Engine` exposes the
conventional `[1:L+1]` window for ports that want it.

## Scope

PALM is sequence-only: there is no coordinate, ligand, metal, nucleic-acid or
multi-chain conditioning upstream, and scoring is deterministic (no RNG, so no seed
replay). `ZScale`, `LSTM`, `TorchMLP` and `LogisticRegression` predictors ship with no
pretrained PALM weights and are not implemented; `residue_prediction_mode=True` raises
upstream. `mlp_deep` and `linear` post-attention heads and all six reduction modes *are*
implemented in WGSL and cross-checked against the CPU reference, even though every
published checkpoint uses `mlp` + `weighted_mean_three`. `layer_idx` hidden-state
selection and `n_copies` chain duplication are dead for all 15 checkpoints (proof in
[ARCHITECTURE.md](ARCHITECTURE.md) §4).
