#!/usr/bin/env python3
"""Dump ProtPardelle-1c sampler oracles for the absent-motif-atom handling of the vendored sampler.

web/static/vendor/protpardelle/shared/sampler.js (prepareMotif, since 60ec7e9) drops motif atoms the
motif structure lacks from the crop conditioning, the replacement and the reconstruction-guidance
loss. Upstream keeps them: `motif_all_atom` is zeroed at absent atoms and then translated, and the
loss / replacement masks come from the *current sequence's* atom37 mask, so every atom of the
sampled residue type that the motif residue lacks is pulled to the translation point. The frozen
fixtures of protpardelle-webgpu record upstream, so they cannot check the vendored default.

This runs protpardelle-webgpu's own tools/dump_sampler.py (same presets, seeds, RNG tape, hooks) in
four variants, each written to <out>/<variant>/ in the fixture layout of the sibling repo:

  upstream-full    unmodified upstream, the sibling's 8-residue motif. Must reproduce the frozen
                   fixtures byte for byte (checked here); proves this harness is the sibling dumper.
  upstream-partial unmodified upstream, the same motif with side-chain / backbone atoms removed.
  masked-full      upstream + the three-hunk patch below (the vendored masking), complete motif.
  masked-partial   patched upstream, truncated motif.

The patch is applied to an in-memory copy of protpardelle/core/models.py; every hunk asserts its
match count. Nothing is written inside the sibling repo (dump_sampler.ROOT points at a shadow tree
of symlinks under <out>).

usage (from protpardelle-webgpu): .venv/bin/python -I <PDS>/tools/parity/oracles/dump_protpardelle_motif_atoms.py <repo> <out>
"""

import filecmp
import json
import os
import re
import sys
import types
from pathlib import Path

CASES = [
    "sampling_allatom_recon_rep_s1",
    "sampling_sidechain_conditional_allatom_recon_rep",
    "sampling_sidechain_conditional_allatom_recon_rep_s1",
    "sampling_sidechain_conditional_allatom_recon_rep_s1_tip",
    "sampling_recon_rep",
    "sampling_sidechain_conditional_recon_rep",
    "control_cubic",
    "control_quadratic",
    "control_stage2_translation",
]

# Atoms removed from the 8-residue motif (E V Q L V E S G; residues 1-3 are the placed motif) for the
# `*-partial` variants: a truncated side chain, one branch atom, and a backbone atom.
REMOVED = {0: ["CG", "CD", "OE1", "OE2"], 1: ["CG2"], 2: ["O", "NE2"]}


def patch_models(source: str) -> str:
    """The vendored masking, expressed on upstream's sample()."""

    def sub(pattern, repl, count):
        nonlocal source
        source, n = re.subn(pattern, repl, source, flags=re.M)
        assert n == count, f"{pattern!r}: {n} matches, expected {count}"

    # (1) crop conditioning: absent motif atoms stay zero instead of the translation point.
    sub(
        r"^( +)crop_cond_coords\[bi, motif_idx\[bi\]\] = motif_all_atom\[bi\]$",
        r"\1crop_cond_coords[bi, motif_idx[bi]] = motif_all_atom[bi] * motif_atom_mask[bi].unsqueeze(-1).to(motif_all_atom)",
        1,
    )
    # (2) replacement guidance: only atoms the motif has.
    sub(
        r"^( +)xt_rep\[bi, mi, replacement_idx\] = motif_all_atom\[$",
        r"\1replacement_idx = [int(a) for a in replacement_idx if motif_atom_mask[bi, raw_mi, int(a)] > 0.5]\n"
        r"\1xt_rep[bi, mi, replacement_idx] = motif_all_atom[",
        2,
    )
    # (3) reconstruction-guidance loss: only atoms the motif has. Upstream aliases loss_mask37 to
    # guidance_mask37 (so the tip edit also narrows the guidance mask); without tip conditioning the
    # guidance mask stays the sequence mask, as in the vendored sampler.
    sub(
        r"^( +)loss_mask37 = guidance_mask37$",
        r"\1loss_mask37 = guidance_mask37 if tip_atom_conditioning else guidance_mask37.clone()\n"
        r"\1for bi, _ in enumerate(motif_idx):\n"
        r"\1    loss_mask37[bi, motif_idx[bi]] &= motif_atom_mask[bi].bool()",
        1,
    )
    return source


def main() -> int:
    repo = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    sys.path.insert(0, str(repo / "tools"))

    import environment  # noqa: F401  (sets sys.path / cache env for upstream)

    out.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(out)

    import torch
    import dump_sampler
    import protpardelle.core.models as upstream_models
    from protpardelle.common import residue_constants

    patched = types.ModuleType("protpardelle.core.models_masked_motif_atoms")
    patched.__file__ = upstream_models.__file__
    patched.__package__ = "protpardelle.core"
    sys.modules[patched.__name__] = patched
    exec(compile(patch_models(Path(upstream_models.__file__).read_text()), upstream_models.__file__, "exec"), patched.__dict__)

    original_load = dump_sampler.load_feats_from_pdb

    def load_partial(path, *a, **k):
        feats, hetero = original_load(path, *a, **k)
        for res, atoms in REMOVED.items():
            for atom in atoms:
                i = residue_constants.atom_order[atom]
                assert feats["atom_mask"][res, i] == 1, (res, atom)
                feats["atom_mask"][res, i] = 0
                feats["atom_positions"][res, i] = 0
        return feats, hetero

    variants = {
        "upstream-full": (upstream_models.Protpardelle, original_load),
        "upstream-partial": (upstream_models.Protpardelle, load_partial),
        "masked-full": (patched.Protpardelle, original_load),
        "masked-partial": (patched.Protpardelle, load_partial),
    }
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else list(variants)
    argv = sys.argv
    status = 0
    for name in only:
        model_class, loader = variants[name]
        root = out / name
        (root / "fixtures").mkdir(parents=True, exist_ok=True)
        (root / ".cache").mkdir(exist_ok=True)
        for link, target in [("examples", repo / "examples"), ("src", repo / "src"), ("weights", repo / "weights"), (".cache/model_params", repo / ".cache/model_params")]:
            if not (root / link).exists():
                (root / link).symlink_to(target)
        (root / "fixtures/sampler_inventory.json").write_text("[]\n")
        dump_sampler.ROOT = root
        dump_sampler.Protpardelle = model_class
        dump_sampler.load_feats_from_pdb = loader
        for case in CASES:
            sys.argv = [argv[0], "--case", case]
            torch.manual_seed(7301)
            dump_sampler.main()
        inventory = json.loads((root / "fixtures/sampler_inventory.json").read_text())
        errors = [x for x in inventory if x["upstream_status"] != "executed"]
        for x in errors:
            print(f"ERROR {name} {x['preset']}: {x['error']}", flush=True)
            status = 1
        if name == "upstream-full":
            # Self-check: the harness run of unmodified upstream is the frozen fixture, bit for bit.
            for x in inventory:
                for ext in ("bin", "json"):
                    f = f"sampler_{x['preset']}.{ext}"
                    same = (root / "fixtures" / f).exists() and filecmp.cmp(root / "fixtures" / f, repo / "fixtures" / f, shallow=False)
                    if not same:
                        print(f"MISMATCH vs frozen fixture: {f}", flush=True)
                        status = 1
            same = filecmp.cmp(root / "fixtures/sampler_motif.pdb", repo / "fixtures/sampler_motif.pdb", shallow=False)
            print(f"upstream-full: {len(inventory)} fixtures compared with {repo / 'fixtures'}; motif identical={same}; status={'OK' if status == 0 else 'MISMATCH'}", flush=True)
    sys.argv = argv
    return status


if __name__ == "__main__":
    raise SystemExit(main())
