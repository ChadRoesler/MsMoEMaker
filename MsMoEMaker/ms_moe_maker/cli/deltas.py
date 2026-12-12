"""`ms-moe-maker deltas <recipe>` - pack the compact archive of a built MoE.

A finished build's real artifact is small: the base model, one LoRA adapter
per expert, and the trained router gate. Everything else - the merged
specialists, the stitched skeleton, the GGUF - is re-derivable from those.
This verb packs that small thing; `materialize` re-derives and ships
separately.
"""
from __future__ import annotations

import os

from ._common import _load_recipe


def _cmd_deltas(args):
    rec, errs, _ = _load_recipe(args.recipe, quiet=bool(args.json),
                                defaults_path=getattr(args, "defaults", None))
    if rec is None:
        return 1

    from ..config.pipeline import build_config
    from ..deltas.pack import MissingAdapters, NoArtifacts, pack
    from ..run.events import Events

    config = build_config(rec)
    events = Events(enabled=bool(args.json))
    say = events.say if args.json else print

    dest = args.out or os.path.join(config.output_root, "msmoe_deltas")

    events.started(command="deltas", recipe_id=rec.recipe_id())
    try:
        dest, manifest = pack(config, dest, recipe_path=args.recipe)
    except NoArtifacts as exc:
        say(f"ERROR: {exc}")
        events.error(stage="deltas", message=str(exc))
        events.done(ok=False)
        return 3
    except MissingAdapters as exc:
        say(f"ERROR: {exc}")
        events.error(stage="deltas", message=str(exc))
        events.done(ok=False)
        return 2
    except Exception as exc:
        say(f"ERROR: packing failed: {exc}")
        events.error(stage="deltas", message=str(exc))
        events.done(ok=False)
        return 1

    total = (sum(os.path.getsize(os.path.join(dest, f))
                 for f in manifest["files"])
             if manifest["files"] else 0)
    say(f"delta archive -> {dest}")
    say(f"  build_id {manifest['build_id']} · "
        f"{len(manifest['experts'])} experts · "
        f"{len(manifest['router_gates'])} gate tensors · "
        f"{total / 1e6:.1f} MB")
    events.done(ok=True, archive=dest, build_id=manifest["build_id"])
    return 0
