"""`ms-moe-maker loop-train <recipe>` - train the loop the probe recommended.

The second age of the `loop:` block: the probe measured (loop_probe.json),
this verb TRAINS - distillation from the frozen original, in the loop venv,
out of the build process - and the apply stage later unrolls the adapter
into a plain base. Refuses with the remedy on every missing prerequisite:
no venv (loop-venv --make), no datasets (one pip line), no probe (run the
build first). See loop/train.py for the pinned training recipe and the
injection-none exactness contract.
"""
from __future__ import annotations

import sys


def _cmd_loop_train(args):
    from ._common import _load_recipe

    rec, errs, _ = _load_recipe(args.recipe, quiet=bool(args.json))
    if rec is None:
        return 1

    from ..loop import train as tmod

    try:
        info = tmod.run_loop_train(
            args.recipe,
            steps=int(getattr(args, "steps", 2000)),
            lr=float(getattr(args, "lr", 2e-4)),
            seed=int(getattr(args, "seed", 0)),
            model=getattr(args, "model", "") or "",
            dataset=getattr(args, "dataset", "") or "",
            dataset_config=getattr(args, "dataset_config", "") or "",
            text_file=getattr(args, "text_file", "") or "",
            prelude=getattr(args, "prelude", None),
            coda=getattr(args, "coda", None),
            core_layers=getattr(args, "core_layers", None),
            max_iters=getattr(args, "max_iters", None),
            out=getattr(args, "out", "") or "",
            repo=(getattr(args, "repo", "") or tmod.DEFAULT_REPO),
            branch=getattr(args, "branch", "") or "",
            dir_=getattr(args, "dir", "") or "",
            fp16=bool(getattr(args, "fp16", False)),
            smoke=bool(getattr(args, "smoke", False)))
    except Exception as exc:
        print(f"ERROR: loop-train failed: {exc}", file=sys.stderr)
        return 1
    # AN EMPTY SIDECAR IS A REFUSAL: the driver prints the remedy and
    # returns {} rather than guessing - exit 2 is the "names the fix"
    # contract, the same one loop-venv and the probes keep.
    if not info:
        return 2
    return 0
