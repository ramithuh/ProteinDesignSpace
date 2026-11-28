#!/usr/bin/env python3
"""Dump the missing LASErMPNN INT8 PyTorch oracle, mirroring the FP16 fixture that
tools/dump_oracle.py already writes.

Runs entirely out of lasermpnn-webgpu's own code (upstream loader, export_lasermpnn.reload,
dump_oracle.trace) and replays the FP32 run's recorded categorical choices, which is exactly
what dump_oracle.main() does for the fp16/int8 conditional_forward metrics. Writes OUTSIDE the
sibling repo.

usage (from lasermpnn-webgpu): .venv/bin/python -I <PDS>/tools/parity/oracles/dump_lasermpnn_int8.py <repo> <out-prefix>
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> int:
    repo = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2])
    sys.path.insert(0, str(repo / "tools"))

    from upstream import load, batch_for  # noqa: E402
    from export_lasermpnn import reload  # noqa: E402
    from dump_oracle import trace, save  # noqa: E402

    torch.manual_seed(42)
    model, params = load()
    _, batch = batch_for(model, params)

    # Replay the categorical draws frozen in the FP32 fixture: one 1-element tensor per call.
    meta = json.loads((repo / "fixtures/oracle_lasermpnn.json").read_text())
    raw = (repo / "fixtures/oracle_lasermpnn.bin").read_bytes()
    rec = meta["tensors"]["rng.categorical_indices"]
    idx = np.frombuffer(raw, dtype="<i4", count=rec["byteLength"] // 4, offset=rec["byteOffset"])
    choices = [torch.from_numpy(idx[i : i + 1].copy()).long() for i in range(len(idx))]
    print(f"{len(choices)} recorded choices, {batch.num_residues} residues", flush=True)

    model.load_state_dict(reload(repo / "weights/int8"), strict=True)
    torch.manual_seed(42)
    tensors, _ = trace(model, batch, choices)

    keys = [
        "sequence_output_layer",
        *[f"chi_prediction_layers.{i}" for i in range(4)],
        "output.sampled_chi_degrees",
        "output.coords",
        "output.sampled_sequence_indices",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    save(
        {k: tensors[k] for k in keys},
        {
            "format": "lasermpnn-oracle-v1",
            "precision": "int8",
            "sampling": "FP32 categorical choices replayed; continuous offsets recomputed",
            "generated_by": "tools/parity/adapters/lasermpnn.mjs regeneration recipe",
        },
        out,
    )
    print("wrote", out.with_suffix(".bin"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
