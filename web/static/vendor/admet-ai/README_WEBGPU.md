# ADMET-AI WebGPU

Browser-native WebGPU port of the **ADMET-AI** Chemprop v2 Directed Message
Passing Neural Network ensemble: **41 ADMET endpoints** (31 classification + 10
regression) from SMILES, with every neural operation running as a WGSL compute
shader. Zero npm runtime dependencies, zero Node built-ins, no ONNX Runtime, no
WASM ML fallback, no remote API.

```js
import { createAdmetAiEngine } from "./webgpu/index.js";

const engine = await createAdmetAiEngine({
  baseUrl: "/weights/admet-ai",
  precision: "fp16",            // "fp32" | "fp16" | "int8"
  cache: "opfs",                // "none" | "cache" | "opfs"
});
const out = await engine.predict([
  "CC(=O)Oc1ccccc1C(=O)O",
  "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
]);
out.predictions;   // Float32Array [B, 41]
out.tasks;         // 41 task descriptors (name, head, type, units, category)
out.byMolecule();  // [{ smiles, endpoints: { AMES: {value, type, units}, ... } }]
engine.destroy();
```

---

## 1. Upstream provenance

| | |
| --- | --- |
| Upstream repo | `https://github.com/swansonk14/admet_ai` |
| Pinned commit | **`c65bf0418e19c65d7228f9e40da5d0152aade756`** (2026-02-21) |
| Upstream license | MIT |
| Export environment | Python 3.12.12, `torch==2.10.0+cpu`, `chemprop==2.2.2`, `admet_ai==2.0.1`, `rdkit==2025.9.5`, `safetensors==0.8.0` (`tools/requirements-export.txt`) |
| Checkpoints | 10 files, each SHA-256 verified by `tools/download_weights.py` against `tools/upstream.py` |

Reproduce the audit with `.venv/bin/python -I tools/audit_checkpoints.py`.

---

## 2. Architecture audit

Verified live against **all ten checkpoints** — not inferred from documentation.
`tools/export_admet.py` re-asserts every line of this table on each export and
fails the export if any checkpoint disagrees.

| Property | Value |
| --- | --- |
| Ensemble | 5 × `admet_classification` (31 tasks) + 5 × `admet_regression` (10 tasks) = **41 endpoints** |
| Message passing | `chemprop.nn.BondMessagePassing` |
| `depth` | 3 (so `h_1`, `h_2`, `h_3`) |
| `undirected` | `False` |
| Activation | ReLU (message passing, readout and FFN) |
| Dropout | 0.0 everywhere (inference is deterministic) |
| `W_i` | `[300, 86]`, **no bias** (86 = 72 atom + 14 bond features) |
| `W_h` | `[300, 300]`, **no bias** |
| `W_o` | `[300, 372]` + bias `[300]` (372 = 72 atom + 300 hidden) |
| `W_d` | `None` (no extra vertex descriptors) |
| Aggregation | `NormAggregation`, `norm = 100.0` |
| `bn` (batch norm) | `nn.Identity` — **no batch norm** |
| `X_d_transform` | `nn.Identity` |
| `graph_transform` | `GraphTransform(Identity, Identity)` — **a complete no-op** |
| `V_d_transform` | `nn.Identity` |
| Predictor | `BinaryClassificationFFN` / `RegressionFFN`, `n_targets = 1` |
| `predictor.ffn.0.0` | `Linear(300, 300)` + bias |
| `predictor.ffn.1.2` | `Linear(300, 31)` / `Linear(300, 10)` + bias (preceded by ReLU, Dropout(0)) |
| `predictor.input_dim` | **300 on every checkpoint ⇒ 0 RDKit 2D descriptors** |
| `output_transform` | classification: `nn.Identity` (sigmoid only); regression: `UnscaleTransform` with **per-member** `mean`/`scale` of shape `[1, 10]` |
| Total parameters | **3,241,805** across 18 exported tensors |

### Forward pass, exactly as chemprop runs it

```
h0[e]     = W_i · [ V[src(e)] ; E[e] ]                        (no bias)
H[e]      = relu(h0[e])
repeat depth-1 = 2 times:
  M[e]    = Σ_{dst(f)=src(e)} H[f]  −  H[rev(e)]              (directed, self-message removed)
  H[e]    = relu(h0[e] + W_h · M[e])                          (no bias)
Mv[v]     = Σ_{dst(e)=v} H[e]
Hatom[v]  = relu(W_o · [ V[v] ; Mv[v] ] + b_o)
hG[mol]   = (Σ_{v ∈ mol} Hatom[v]) / 100                      (NormAggregation)
a[mol]    = W_ffn0 · hG + b_ffn0
logits    = W_ffn1 · relu(a) + b_ffn1
```

then per head: `sigmoid(logits)` (classification) or `logits * scale_k + mean_k`
(regression), averaged over the 5 members. **The ensemble average is taken on the
final transformed outputs, not on the logits** — matching
`ADMETModel._make_ensemble_predictions`, which averages what `MPNN.forward`
returns.

Task order is the 31 classification tasks followed by the 10 regression tasks,
because upstream iterates `sorted(models_dir.iterdir())`.

### Explicitly out of scope

`ADMETModel.predict` also returns RDKit physicochemical descriptors
(`compute_physicochemical_properties`) and DrugBank percentiles
(`percentileofscore` over `drugbank_approved.csv`). Neither touches the D-MPNN:
they are post-processing over a shipped reference set. This port covers the 41
**neural** endpoints; the descriptors are plain RDKit calls and the percentiles
need a 2,845-row CSV, so both belong in the host application rather than the
inference engine.

---

## 3. Weight export

`weights/admet-ai/{fp32,fp16,int8}/`, manifest format **`admet-ai-safetensors-v1`**.

All five members of a head share one architecture, so every 2D weight is packed
across the model dimension as `[K*rows, cols]` with `K = 5`. One WGSL dispatch
then covers all five members, and the symmetric INT8 scale index is simply the
packed output row `k*outDim + o` — exactly per (model, output row).

* 1D biases and the regression `output_transform` `mean`/`scale` stay **F32** in every bundle.
* FP16 bundles store 2D matrices as F16; INT8 bundles store them as symmetric
  per-output-row I8 with a colocated `<name>.__scale` F32 tensor **in the same shard**.
* Hard shard cap **25,000,000 bytes** including the header. The exporter targets
  2,000,000 bytes per shard, deliberately well under the cap, so the multi-shard
  and row-split **multipart** paths are exercised by the real bundle rather than
  only by synthetic tests.

### Export table

Round-trip measured by reloading each exported bundle back into PyTorch and
comparing against the original FP32 checkpoints over **54 diverse molecules ×
41 endpoints** (`fixtures/export_metrics.json`).

| Precision | Shards | Total bytes | Max shard | Multipart tensors | Weight relRMS (max) | Output relRMS | Output maxAbsErr | Worst endpoint |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| fp32 | 10 | 12,968,860 | 1,999,960 | `cls.W_o`, `reg.W_o` | 0.000e+00 | **0.000e+00** | 0.000e+00 | — (bit-exact) |
| fp16 | 6 | 6,497,644 | 1,258,020 | — | 2.100e-04 | **4.317e-05** | 7.469e-03 | `VDss_Lombardo` 2.14e-04 |
| int8 | 2 | 3,311,748 | 1,806,924 | — | 1.226e-02 | **2.167e-03** | 3.487e-01 | `NR-Aromatase` 1.42e-02 |

FP32 round-trips **bit-exactly**. FP16 costs ~4e-5 relative on the final
endpoints — far below any model's own error bar. INT8 costs ~2e-3 relative;
`maxAbsErr` of 0.35 is on `PPBR_AZ`-scale regression outputs (values in the tens),
not on a probability.

---

## 4. Featurizer parity

`shared/chem/` is a self-contained pure-JS re-derivation of what
`Chem.MolFromSmiles` produces, with every branch ported from RDKit 2025.9.5:

| Module | RDKit source it reproduces |
| --- | --- |
| `elements.js` | `PeriodicTable` (default valence, valence lists, outer electrons, atomic weights, **3,111 isotope masses**, most-common isotopes, `isEarlyAtom`) |
| `smiles.js` | the SMILES grammar, RDKit's atom order and **bond order** (chain bonds as written, then ring closures sorted by closure label, each beginning at the atom that *closed* it), dative `->` / `<-` |
| `rings.js` | `symmetrizeSSSR` via Horton's algorithm, with dative and zero-order bonds excluded from ring perception (`findSSSR(..., includeDativeBonds=false)`) |
| `valence.js` | `Atom.cpp` `calculateExplicitValence` / `calculateImplicitValence`, including the aromatic clamp, the `+0.1` rounding trick and the hypervalent-anion exception for P/S/As/Se |
| `kekulize.js` | `Kekulize.cpp` `markDbondCands` + perfect-matching assignment per fused ring system |
| `aromaticity.js` | `Aromaticity.cpp` default model: `countAtomElec`, `getAtomDonorTypeArom`, `isAtomCandForArom`, Hückel over fused subsystems of ≤ 6 rings |
| `hybridization.js` | `ConjugHybrid.cpp` `setConjugation` and `setHybridization` — **including a real `GetHybridization()`**: `numBondsPlusLonePairs` mapped onto S / SP / SP2 / SP3 / SP3D / SP3D2, with the Issue276 step down to SP2 |
| `stereo.js` | `Chirality.cpp` `buildCIPInvariants`, `iterateCIPRanks`, `legacyStereoPerception` — so a tag on a non-stereocentre is **removed** exactly as RDKit removes it, and `/` `\` become STEREOE / STEREOZ |
| `molecule.js` | `MolOps::sanitizeMol` in order: `cleanUp` → `updatePropertyCache` → `symmetrizeSSSR` → `Kekulize` → `assignRadicals` → `setAromaticity` → `setConjugation` → `setHybridization` → `cleanupChirality` → `adjustHs` → `updatePropertyCache`, then `assignStereochemistry(cleanIt=true)` |

`shared/featurizer.js` then emits the Chemprop v2 tensors: atoms `N × 72`, bonds
`2M × 14`. It reproduces the upstream bond-featurizer quirk where an unrecognised
bond type writes a 1 into index 5 that the conjugation flag immediately overwrites.

### Parity results — 0 mismatches

| Suite | Molecules | V (`N×72`) mismatches | E (`2M×14`) mismatches | Edge index / rev-edge mismatches |
| --- | ---: | ---: | ---: | ---: |
| `fixtures/featurizer_oracle.json` (committed) | **42** | **0** | **0** | **0** |
| DrugBank approved (`drugbank_approved.csv`) | 2,845 | 0 | 0 | 0 |
| Kekulé-written + randomly reordered variants | 11,380 | 0 | 0 | 0 |
| **Total** | **14,267** | **0** | **0** | **0** |

The committed 42-molecule suite is bit-exact on every atom and bond feature **and**
on the recorded per-atom RDKit values themselves (atomic number, total degree,
formal charge, chiral tag, total H count, hybridization name, aromaticity) and
per-bond values (type, conjugation, ring membership, stereo). Coverage:

aromatic heterocycles (pyridine, pyrrole, indole, furan, thiophene, imidazole,
1,2,4-triazole, pyrimidine) · charged, zwitterionic and quaternary N
(`C[N+](C)(C)C`, `[O-]C(=O)C[NH3+]`) · nitro `[N+](=O)[O-]` · hypervalent S and P
(sulfonamide, phosphate, sulfoxide, `FS(F)(F)(F)(F)F` → degree-other + SP3D2) ·
halogens F/Cl/Br/I · alkyne, nitrile, allene, cis/trans alkene (`/` and `\`),
amide, ester · fused (naphthalene), bridged (bicyclo[2.2.2]octane) and spiro
rings · tetrahedral `@` and `@@` · salts and disconnected fragments (`C.Cl`,
`[Na+].[O-]C(=O)C`) · single-atom molecules (`C`, `[Cl-]`) · the zero-atom
molecule (`""`, which upstream emits as one zero row) · boron, silicon and
`other`-bucket elements (`[Al+3]` charge-other, `N.N.Cl[Pt]Cl` Pt) · real drugs
(aspirin, caffeine, imatinib).

Invalid SMILES are rejected with descriptive `SmilesError` / `ValenceError` /
`KekulizeError`, never silently mis-featurized.

---

## 5. WebGPU engine

`webgpu/shaders.js` + `webgpu/engine.js`. Every neural operation is WGSL; the CPU
only parses SMILES, uploads weights, encodes commands and reads results back.

**Both batch axes are packed.** `B` molecules share one batched graph (concatenated
atom/bond blocks with offset edge indices), and all `K = 5` members of a head run
in `workgroup_id.z` of the *same* dispatch. One `predict()` over a head therefore
issues ~11 dispatches regardless of ensemble size.

| Kernel | Operation |
| --- | --- |
| `edgeInputSource` | `[ V[src(e)] ; E[e] ]`, shared by all members |
| `matmulSource` | tiled 16×16 `y[k,row,o] = Σ_j x · W[k*outDim+o, j] (+bias)`, used for `W_i`, `W_h`, `W_o`, `ffn0`, `ffn1`; `perModelInput` selects shared vs per-model input |
| `scatterEdgesSource` | edge states summed into their destination atom, over **precomputed CSR** incoming-edge lists |
| `messageSource` | `scatter[src(e)] − H[rev(e)]` — the directed self-message removal |
| `addReluSource` / `reluSource` | `relu(h0 + proj)` and plain ReLU |
| `atomInputSource` | `[ V[v] ; Mv[k,v] ]` for the `W_o` readout |
| `poolSource` | per-molecule atom sum ÷ 100 |
| `finalizeSource` | sigmoid or `·scale + mean`, then the ensemble average, written into the `[B, 41]` block |

**F32 accumulation and F32 activations in every kernel**, whatever the storage
precision. Weight access is generated per dtype: `f32` direct, F16 via core
`unpack2x16float` or native `shader-f16`, INT8 via packed `4×i8` in a `u32` with a
per-output-row F32 scale.

Aggregation uses precomputed CSR gather lists rather than atomics — core WGSL has
no float atomics, and a fixed gather order also makes every run bit-identical.

### Lifecycle and safety

* External `device` (caller keeps ownership) or a self-managed device destroyed by `destroy()`.
* `destroy()` is idempotent; `memoryUsage()` reports `bufferCount`, `transientBuffers`, `residentBytes`, `transientBytes`, `totalBytes`.
* Every per-inference buffer is destroyed in `finally` — on success, on a thrown error, and on `AbortSignal` cancellation.
* `maxBufferSize` / `maxStorageBufferBindingSize` admission checks run **before** any dispatch (`checkAdmission`), with a clear `RangeError`.
* Zero-length edge tensors (a bond-free molecule such as `C`) bind the 4-byte minimum buffer instead of tripping WebGPU's zero-size validation; the message-passing kernels are skipped and `Mv` is correctly all zeros.
* Shard byte length **and** SHA-256 are verified through Web Crypto before any tensor is decoded.
* Every GPU readback is checked for non-finite values.

---

## 6. Mode matrix — hardware test results

GPU: **NVIDIA GB10** (driver 580.159.03). Chromium 1243 headless, Vulkan/Dawn;
`adapter.info` reports `{"vendor":"nvidia","isFallbackAdapter":false}` (Dawn
leaves the device string empty). Software adapters are rejected outright.

Tolerance **relRMS < 1e-4** throughout. FP32 is compared against PyTorch FP32 and
the JS CPU reference; FP16 and INT8 are compared against **identically quantized
PyTorch references**, so GPU arithmetic parity is measured separately from weight
quantization error.

| Mode | Input | CPU FP32 | GPU FP32 | GPU FP16 (core) | GPU FP16 (`shader-f16`) | GPU INT8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| single, small | `CCO` | 1.35e-07 | 1.39e-07 | 3.28e-08 | 3.28e-08 | 4.68e-08 |
| single, medium | aspirin | ✓ | 5.99e-08 | 1.11e-07 | 1.11e-07 | 1.19e-07 |
| single, complex (charged + chiral + ring) | nitro/sulfonamide/morpholine | ✓ | 4.03e-08 | 7.93e-08 | 7.93e-08 | 8.06e-08 |
| **single atom, 0 bonds** | `C` | 7.68e-08 | 6.54e-08 | 4.59e-08 | 4.59e-08 | 7.29e-08 |
| **disconnected salt** | `[Na+].[O-]C(=O)C` | 2.59e-07 | 1.62e-07 | 6.64e-08 | 6.64e-08 | 1.03e-07 |
| **batched, B=8 diverse** | 8 molecules | 1.03e-07 | 9.47e-08 | 6.44e-08 | 6.44e-08 | 8.55e-08 |

Each row verifies, in addition to the 41-endpoint block: the batched graph
(`edge_index`, `rev_edge_index`, `batch`) and **every recorded intermediate of
model 0 of both heads** — `h_0`, `h_1`, `h_2`, `h_3`, `M_v`, `H`, `h_G`,
`ffn_hidden`, `logits` — plus all 5 per-member outputs on the CPU side.

| Check | Result |
| --- | --- |
| Software / fallback adapter rejected | ✓ explicit failure |
| `0` transient buffers after normal inference | ✓ all 4 configs |
| `0` transient buffers after a thrown error (injected pipeline failure) | ✓ all 4 configs |
| `0` transient buffers after `AbortSignal` cancellation | ✓ all 4 configs |
| `0` total bytes after `destroy()`; `destroy()` idempotent | ✓ all 4 configs |
| External device still usable after `destroy()` | ✓ |
| Uncaptured WebGPU errors | 0 |
| Oversize buffer rejected before dispatch | ✓ `RangeError` |
| Invalid SMILES rejected (`C(C`, `[Xx]`, `c1ccccc`) with no leak | ✓ |
| Single-molecule route == batched route | ✓ max abs diff `0` |
| Real module **Web Worker** execution | ✓ Cache API and OPFS |
| Cache API offline hit, network blocked | ✓ relRMS `0` vs the online run |
| OPFS offline hit, network blocked | ✓ relRMS `0` vs the online run |
| Safari Private Mode `SecurityError` (Cache API) | ✓ falls back, 3 warnings, inference completes |
| Safari Private Mode `QuotaExceededError` (OPFS) | ✓ falls back, 3 warnings, inference completes |
| Shard checksum tampering rejected | ✓ |
| Demo runs fp32 / fp16 / int8, downloads CSV + JSON, releases GPU | ✓ |

### Warm GB10 latency

Median of 5 warm runs after one warm-up, batch drawn from ethanol / aspirin /
pyridine / caffeine. These are the exact numbers in the committed
`fixtures/gpu_*_metrics.json`; expect ~15% run-to-run variance on a shared GPU.

| Precision | Cold load (ms) | Resident GPU bytes | B=1 | B=16 | B=64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp32 | 101 | 12,967,224 | 4.3 ms | 6.0 ms | 50.6 ms |
| fp16 (core) | 62 | 6,496,224 | 4.6 ms | 6.6 ms | 60.9 ms |
| fp16 (`shader-f16`) | 44 | 6,496,224 | 5.4 ms | 8.3 ms | 63.0 ms |
| int8 | 30 | 3,309,544 | 4.2 ms | 6.7 ms | 55.2 ms |

B=1 and B=16 are dominated by fixed per-dispatch cost; B=64 is where the
`W_h` message-passing matmuls (the `2M × 300 × 300` work, twice per head) start to
dominate. The native `shader-f16` path produces numerically identical results to
the core `unpack2x16float` path, as expected — both widen the same F16 bits to F32
before accumulating.

---

## 7. Running the tests

Weights and fixtures are prerequisites; the suites **fail rather than skip** when
hardware WebGPU, weights or fixtures are missing.

```bash
# one-time: pinned CPU-only Python environment
uv venv .venv --python 3.12
uv pip install --python .venv -r tools/requirements-export.txt \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple

# verify the pinned upstream checkpoints, export, and dump the oracles
.venv/bin/python -I tools/download_weights.py
.venv/bin/python -I tools/audit_checkpoints.py
.venv/bin/python -I tools/export_admet.py
.venv/bin/python -I tools/dump_oracle.py

# pure-JS suites (featurizer parity, loader, CPU reference)
npm run test:cpu

# hardware WebGPU — ALWAYS under the shared GPU lock
flock /tmp/denovo-webgpu-gpu.lock npm run test:gpu
flock /tmp/denovo-webgpu-gpu.lock npm test

# vendor copy smoke test
node sync-upstream.mjs .cache/vendor-smoke --write
```

---

## 8. Proposed `denovo.run` port mapping

| `denovo.run` concept | ADMET-AI WebGPU |
| --- | --- |
| Input artifact | `SmilesSet` / `Collection<Molecule>` — one SMILES per member; `engine.predict(string[])` batches them in a single pass |
| Vendored runtime | `node sync-upstream.mjs vendor/admet-ai-webgpu --write` copies only `shared/`, `webgpu/`, `cpu/`, `LICENSE`, `README_WEBGPU.md` |
| Weights | `weights/admet-ai/{fp32,fp16,int8}/` served statically; `cache: "opfs"` makes repeat visits offline-capable |
| Output artifact | `MoleculeTrack` with 41 channels — 31 `probability` channels (0–1, directly plottable) and 10 `scalar` channels carrying `units` from the manifest's task table |
| Per-molecule record | `out.byMolecule()` → `{ smiles, endpoints: { <task>: { value, type, units, displayName, category } } }` |
| Tabular export | `predictionsToCsv(out.predictions, out.tasks, out.smiles)` |
| Device sharing | pass the host's `GPUDevice` as `device`; the engine owns only its own buffers and leaves the device alive on `destroy()` |
| Progress / cancellation | `onProgress({phase, loaded, total})` and `signal` wire straight into a job runner |
| Recommended default | `precision: "fp16"` — 6.2 MB, 4e-5 output relRMS vs FP32, ~4.6 ms for a single molecule |

Physicochemical descriptors and DrugBank percentiles (§2) stay in the host
application: they are RDKit calls and a reference-set lookup, not model inference.

---

## 9. Caveats

* `cuik-molmaker` is not installed, so upstream uses
  `SimpleMoleculeMolGraphFeaturizer`; that is the featurizer this port matches.
  The `CuikmolmakerMolGraphFeaturizer` path produces the same 72/14 dims but is
  not exercised here.
* The SMILES parser deliberately refuses the extended stereo classes
  (`@TH`, `@AL`, `@SP`, `@TB`, `@OH`) and reaction SMILES rather than reading them
  wrongly. Plain tetrahedral `@`/`@@`, double-bond `/` `\` and dative `->` / `<-`
  are supported.
* Kekulization picks *a* perfect matching, as RDKit does. Where several exist the
  chosen Kekulé structure can differ from RDKit's, but every ring that RDKit's
  model perceives as aromatic is re-typed `AROMATIC` afterwards, so the featurized
  output is unaffected — confirmed across all 14,267 validation molecules.
