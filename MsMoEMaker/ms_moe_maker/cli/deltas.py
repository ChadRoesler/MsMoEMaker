"""`ms-moe-maker deltas` - the compact archive form of a built MoE.

A finished build's real artifact is small: the base model, one LoRA adapter
per expert, and the trained router gate. Everything else - the merged
specialists, the stitched skeleton, the GGUF - is re-derivable from those.

  deltas recipe.yaml               pack the archive from the finished run
  deltas ./msmoe_deltas --materialize
                                   re-derive the trained MoE from an archive

Packing is torch-free; materializing needs the [train] extra (it re-merges
the adapters), but every check that can run without it - manifest schema,
sha256s, the peft/transformers version pins, the fingerprint round-trip -
is refused first, before torch is even imported.
"""
from __future__ import annotations

import os
import sys

from ._common import _load_recipe


def _cmd_deltas(args):
    if getattr(args, "materialize", False):
        return _cmd_deltas_materialize(args)
    return _cmd_deltas_pack(args)


def _cmd_deltas_pack(args):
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


def _cmd_deltas_materialize(args):
    from ..run.events import Events

    events = Events(enabled=bool(args.json))
    say = events.say if args.json else print
    archive = args.recipe

    events.started(command="deltas", action="materialize", archive=archive)
    try:
        from ..deltas.materialize import ArchiveRefused, materialize
        import contextlib
        # Under --json the prose belongs on stderr, same bargain as the
        # build's stages.
        with contextlib.redirect_stdout(sys.stderr if args.json else sys.stdout):
            router_dir = materialize(archive, gguf=bool(getattr(args, "gguf", False)))
    except ArchiveRefused as exc:
        say(f"ERROR: {exc}")
        events.error(stage="deltas", message=str(exc))
        events.done(ok=False)
        return 2
    except Exception as exc:
        say(f"ERROR: materializing failed: {exc}")
        import traceback
        traceback.print_exc()
        events.error(stage="deltas", message=str(exc))
        events.done(ok=False)
        return 1

    say(f"trained MoE re-derived -> {router_dir}")
    events.done(ok=True, router_dir=router_dir)
    return 0
