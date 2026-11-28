#!/usr/bin/env python3
"""Dump Genie 3 PyTorch oracles with the weights of the exported fp16 / int8 bundles.

The frozen oracles of genie3-webgpu (fixtures/conditioning, fixtures/oracle_l16) are PyTorch with the
FP32 checkpoint, so a WebGPU run on the fp16 or int8 bundle (or on FP32 weights with `half: true`,
which rounds them to f16) differs from them by the port error PLUS the effect of the weight rounding
on the network itself. This re-runs the sibling's own dumpers (tools/dump_conditioning_oracles.py and
tools/dump_oracle.py: same inputs, seeds and traces) with the model's state dict replaced by the
bundle's tensors, dequantised exactly as the engine does (export_genie3.load_dequantized_state_dict:
f16 → f32, int8 × per-row scale). Against these the port error is measured on its own.

  <out>/fp32/       self-check: the fp32 bundle must reproduce the frozen fixtures byte for byte.
  <out>/fp16/       fp16 bundle: every tensor f16-rounded (`half` changes nothing further).
  <out>/int8/       int8 per-row-quantised 2-D weights (>= 4096 elements), everything else f32.
  <out>/fp32-half/  fp32 bundle as the engine holds it with `half: true`: the GEMM matrices with an
  <out>/int8-half/  even input dimension are packed to f16 (ops.weight; the odd-K relpos / template
                    matrices, biases, LayerNorm and head weights stay f32); same for the int8 bundle.

Each directory holds conditioning/{index.json,oracle_<mode>.{json,bin}} and oracle_l16.{json,bin}.
Nothing is written inside the sibling repo.

usage (from genie3-webgpu): .venv/bin/python -I <PDS>/tools/parity/oracles/dump_genie3_quantized.py <repo> <out> [fp32,fp16,int8,fp32-half,int8-half]
"""

import filecmp
import sys
from pathlib import Path


def main() -> int:
    repo = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else ["fp32", "fp16", "int8", "fp32-half", "int8-half"]
    sys.path.insert(0, str(repo / "tools"))

    import dump_conditioning_oracles as cond
    import dump_oracle as l16
    import export_genie3

    argv = sys.argv
    status = 0
    for precision in only:
        bundle = repo / "weights" / precision.removesuffix("-half")
        half = precision.endswith("-half")

        def load_bundle(_ckpt, module=None):
            import torch

            sd = export_genie3.load_dequantized_state_dict(bundle)
            if half:
                for name, t in sd.items():
                    if t.ndim == 2 and t.shape[1] % 2 == 0:
                        sd[name] = t.to(torch.float16).to(torch.float32)
            model = module.V1Denoiser(module.v1_model_config)
            model.load_state_dict(sd, strict=True)
            model.eval()
            return model

        root = out / precision
        cond.load_v1_model = lambda ckpt: load_bundle(ckpt, cond)
        l16.load_v1_model = lambda ckpt: load_bundle(ckpt, l16)
        sys.argv = [argv[0], "--outdir", str(root / "conditioning")]
        cond.main()
        sys.argv = [argv[0], "--outdir", str(root)]
        l16.main()
        if precision == "fp32":
            # Self-check: the fp32 bundle through this harness is the frozen fixture set, bit for bit.
            files = sorted(p.relative_to(root) for p in root.rglob("oracle_*.*"))
            bad = [str(f) for f in files if not ((repo / "fixtures" / f).exists() and filecmp.cmp(root / f, repo / "fixtures" / f, shallow=False))]
            for f in bad:
                print(f"MISMATCH vs frozen fixture: {f}", flush=True)
            status |= bool(bad)
            print(f"fp32: {len(files)} files compared with {repo / 'fixtures'}; status={'OK' if not bad else 'MISMATCH'}", flush=True)
    sys.argv = argv
    return status


if __name__ == "__main__":
    raise SystemExit(main())
