"""`ms-moe-maker curves` - the training trajectories as ASCII sparklines.

Reads the training_curve.jsonl files the trainers write (one beside each
specialist, one beside the trained router) and renders loss and lr as
sparklines plus min/max/last - the "did it converge" answer for an ssh
session. Refuses with the remedy when no curves exist yet: the recorder
ships in this version, so the curves appear after the next training run.
"""
from __future__ import annotations

import os
import sys

from ._common import _load_recipe


def _cmd_curves(args):
    rec, errs, _ = _load_recipe(args.recipe, quiet=bool(args.json))
    if rec is None:
        return 1

    from ..config.pipeline import build_config
    from ..train import curves as curves_mod
    from ..train.finetune import specialist_dir
    from ..train.router import router_dir

    config = build_config(rec)

    # COLOR ONLY WHERE IT MEANS IT: a real terminal, not --json, and the
    # NO_COLOR convention honoured. Piped to a log (the gauntlet's tee) the
    # output stays plain bytes, which is what a log file should be.
    color = (sys.stdout.isatty()
             and not args.json
             and os.environ.get("NO_COLOR", "").lower()
             not in ("1", "true", "yes"))

    shown = 0
    for name in config.expert_names:
        path = os.path.join(specialist_dir(config, name),
                            curves_mod.CURVE_NAME)
        entries = curves_mod.read_curves(path)
        if entries:
            print(curves_mod.render_curve(entries, name, color=color))
            print()
            shown += 1
        else:
            print(f"{name}: no curve at {path}")

    router_path = os.path.join(router_dir(config), curves_mod.CURVE_NAME)
    entries = curves_mod.read_curves(router_path)
    if entries:
        print(curves_mod.render_curve(entries, "router", color=color))
        shown += 1
    else:
        print(f"router: no curve at {router_path}")

    # THE LOOP'S CURVE, if a loop-train has run: the adapter dir carries a
    # training_curve.jsonl translated from uptrain's own log, so the loop's
    # convergence draws like any other training in the build.
    from ..loop.train import ADAPTER_DIR
    loop_path = os.path.join(config.output_root, ADAPTER_DIR,
                             curves_mod.CURVE_NAME)
    entries = curves_mod.read_curves(loop_path)
    if entries:
        print(curves_mod.render_curve(entries, "loop", color=color))
        shown += 1
    else:
        print(f"loop: no curve at {loop_path}")

    if not shown:
        print("\nno training curves on disk yet - they are written by the "
              "next training run (this version records every logging step). "
              "Train once, then come back.")
        return 2
    return 0
