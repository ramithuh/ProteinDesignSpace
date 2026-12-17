<div align="center">

# denovo.run

**Browser-native WebGPU workbench for *de novo* protein, RNA, and small-molecule design.**

Run 40+ generative, inverse-folding, co-folding, docking, and biophysical scoring models directly on your local GPU — zero installs, zero conda environments, zero server compute.

**[Open Workbench ↗](https://denovo.run)** &nbsp;·&nbsp; **[Models & Credits](MODELS_AND_CREDITS.md)** &nbsp;·&nbsp; **[Agent MCP (`skill.md`)](https://denovo.run/skill.md)** &nbsp;·&nbsp; **[Weights on HF](https://huggingface.co/ramithuh)** &nbsp;·&nbsp; **[Standalone Ports](https://github.com/ramithuh/denovo-webgpu-models)**

<br />

<img src="assets/workbench-3d.png" alt="denovo.run visual workflow canvas and live Mol* 3D viewport" width="100%" />

*Visual DAG canvas with typed ports, live Mol\* 3D viewport, and parameter inspector — executing locally on WebGPU.*

</div>

---

## Why `denovo.run`

- **100% local GPU execution:** Sharded weights stream on demand from Hugging Face and cache in browser storage. Your sequences and structures stay on your machine (except optional, user-confirmed ColabFold MMseqs2 lookups).
- **Composable visual DAGs:** Chain structure generators, sequence designers, all-atom co-folders, property predictors, and sandboxed JavaScript (`bio@2` QuickJS-WASM) blocks with live intermediate peeking and diffusion trajectory playback.
- **Reproducible by URL & agent-ready:** Share lightweight `?flow=` / `#g=` recipes, E2E-encrypted 3D result snapshots (`?s=...#k=...`), editable YAML, or connect Claude Code / Antigravity / Cursor / Codex via MCP.

---

## What Runs in the Browser

**37 composable blocks · 40+ local WebGPU checkpoints** — see [**MODELS_AND_CREDITS.md**](MODELS_AND_CREDITS.md) for full weights, licenses, and citations.

| Stage | Models & Blocks |
|---|---|
| **Structure Generation** | `RFdiffusion3`, `RFD4-Proteina`, `La-Proteina`, `Proteina`, `SiD-Proteina`, `BoltzGen-1`, `Artios Backbone`, `ProtPardelle`, `Genie 3`, `Genie 2`, `RFdiffusion`, `FrameFlow`, `FoldFlow 2` |
| **Sequence Design** | `ProteinMPNN` / `SolubleMPNN`, `LigandMPNN`, `LASErMPNN`, `Artios Potts`, `Proton-PottsMPNN` (pH-aware), `AntiFold` & `ESM-IF1`, `EvoDiff` |
| **Prediction & Co-Folding** | **Nucleo** (RNA 3D + ligands + dot-bracket SS & RNA templates), `AlphaFold 3`, `Boltz-2`, `RoseTTAFold 3`, `Protenix-v2`, `OpenBind-0` (OpenFold3), `OpenDDE`, `Mol-1`, `IntelliFold-2`, `ESMFold2 Fast` (300M/600M), `BioEmu-2`, `AlphaFold2` Monomer & Multimer v3 (Models 1–5) |
| **Docking & Properties** | `GNINA 1.3` (3D CNN docking & minimization), `ADMET-AI` (41-endpoint Chemprop v2), `ThermoMPNN` (ΔΔG), `Stab-ddG` (PPI & folding ΔΔG), `ESM-C 300M` (LLR), `Dyna-1` (ms dynamics), `PALM` (amyloidogenicity), `AbLang2` (paired VH\|VL & TCR) |
| **Refinement & Evaluation** | `PULCHRA 3.06`, `cg2all`, `Code Transform` (`bio@2` QuickJS-WASM biophysics sandbox), `Top-K Filter`, `Designability Scorer` (`scRMSD`, `scTM`, `ipSAE`, `ptm_rna`), `3D Structure Compare` |

<details>
<summary>Preview block catalog screenshot</summary>
<br />
<img src="assets/block-catalog.png" alt="denovo.run block catalog" width="100%" />
</details>

---

## Connect Your Agent (MCP — Beta)

> **Beta · Chrome or Edge desktop.** Let Antigravity, Claude Code, Cursor, or Codex build, patch, run, and inspect workflows live on your `denovo.run` canvas via a single-file, zero-dependency stdio MCP server (`Node 20+`).

```bash
curl -qfsS -o denovo-mcp.mjs https://denovo.run/denovo-mcp.mjs
```

Client configs, human-in-the-loop consent guardrails, and tool reference live at **[`denovo.run/skill.md`](https://denovo.run/skill.md)** (source: [`web/static/skill.md`](web/static/skill.md)).

---

## Self-Host & Local Development

<details>
<summary><strong>Self-host on your own workstation / HPC GPU (Zero Python)</strong></summary>

Offload heavy folds (`>512 aa`) to a remote RTX 5090, DGX Spark, or cluster GPU while keeping the UI and Mol\* viewer fast in your laptop browser:

```bash
# On the GPU machine (Node.js 22+)
git clone https://github.com/ramithuh/ProteinDesignSpace.git
cd ProteinDesignSpace
npm --prefix web ci && npm --prefix web run build
npm install --no-save playwright-core && npx playwright-core install chromium

# Start privately on loopback with a Bearer token
export DENOVO_API_TOKEN="dnv_$(openssl rand -hex 18)"
echo "API token: $DENOVO_API_TOKEN"
HOST=127.0.0.1 PORT=8790 DENOVO_API_TOKEN="$DENOVO_API_TOKEN" node server/selfhost-server.mjs
```

Forward port `8790` from your laptop (`ssh -L 8790:127.0.0.1:8790 user@gpu-node`), open `http://127.0.0.1:8790`, switch the top-right toggle to **Self-Hosted (remote machine)**, paste your token, and sign in.

See [**server/README.md**](server/README.md) for Tailscale HTTPS, cache directory (`DENOVO_DATA_DIR`), and Ubuntu AppArmor notes.

</details>

<details>
<summary><strong>Local development & adding a block</strong></summary>

```bash
cd web && npm install && npm run dev   # dev server at http://localhost:5173
cd web && npm test && npm run check    # offline Vitest suite & svelte-check
```

Model weights are never bundled in `web/build/` — sharded weights stream on demand from Hugging Face and cache locally. To contribute a new model block, see [**ADDING_A_METHOD.md**](ADDING_A_METHOD.md).

</details>

---

## Story & Credits

When I first started this, I kind of gave up since models at the time weren't great at writing WebGPU kernels. Seeing **Martin Steinegger** ([`alphafold2-webgpu`](https://github.com/martin-steinegger/alphafold2-webgpu)) and **Sergey Ovchinnikov** ([`localfold`](https://github.com/sokrypton/localfold), [`rfd4-proteina-webgpu`](https://github.com/sokrypton/rfd4-proteina-webgpu)) pioneer browser-native WebGPU protein models recently inspired me to pick it back up — and `denovo.run` grew out of that push.

Huge thanks as well to the **Ben Murrell Lab** ([`webProteinMPNN`](https://github.com/MurrellGroup/webProteinMPNN)) and all the open-source protein, RNA, and small-molecule authors whose models power this workbench (full attribution in [**MODELS_AND_CREDITS.md**](MODELS_AND_CREDITS.md)).

---

## License

The **ProteinDesignSpace (`denovo.run`)** workbench code is licensed under the [MIT License](LICENSE).

Vendored third-party inference engines under `web/static/vendor/` (such as LocalFold under Beer-Ware, FoldFlow 2 under CC BY-NC 4.0, and NVIDIA Research components) and model weights downloaded at runtime remain subject to their respective upstream licenses.
