"""`ms-moe-maker coil <recipe>` - wind the screw.

The closed search loop: build, eval routing, judge, nudge, repeat. Every
turn is a new stamped recipe in coils/ and every decision lands in
coils/coil.json - including the caveat that a long coil is training on its
own judge. See coil/engine.py for the ladder, the judge and the honest
account.
"""
from __future__ import annotations

import sys

from ._common import _load_recipe


def _cmd_coil(args):
    # One direction per coil. Both flags set is a contradiction; neither is
    # an instruction nobody wrote.
    if args.target_enrichment is not None and args.tighten_width is not None:
        print("coil: pick ONE direction - --target-enrichment (quality) or "
              "--tighten-width (size), not both", file=sys.stderr)
        return 2
    if args.target_enrichment is None and args.tighten_width is None:
        print("coil: pick a direction - --target-enrichment 1.3 to climb "
              "quality, or --tighten-width 0.5 to walk the experts down",
              file=sys.stderr)
        return 2

    mode = "quality" if args.target_enrichment is not None else "size"
    target = (args.target_enrichment if args.target_enrichment is not None
              else args.tighten_width)

    from ..coil import run_coil

    adapters = tuple(a.strip() for a in
                     (getattr(args, "loop_adapters", "") or "").split(",")
                     if a.strip())
    run_coil(args.recipe, mode=mode, target=float(target),
             floor=float(args.enrichment_floor),
             max_coils=int(args.max_coils),
             coil_dir=args.coil_dir or "coils",
             dryrun=bool(args.dryrun),
             loop_adapters=adapters)
    return 0
