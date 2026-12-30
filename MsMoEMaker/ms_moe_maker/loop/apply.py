"""loop.apply - a trained loopwise adapter, unrolled into a plain base.

`loop.adapter` names a trained loop adapter (HuggingFace id or local dir).
This module loads it through loopwise, UNROLLS it into a plain checkpoint at
{output_root}/looped_base (the loopwise unroll API: every core iteration
becomes its own real layer, LoRA merged), and the builder repoints the build
at that base. Everything downstream - abliterate, specialists, stitch, GGUF -
then runs on the unrolled model unchanged, because the unrolled checkpoint
is an ordinary model of its family.

THE BASE INSIDE THE ADAPTER WINS. The adapter's own config records the base
model it was trained against; this stage loads THAT, not the recipe's base.
Applying an adapter is a replacement, not a modification, and the unroll
info file (loopwise_unroll.json) records the source and the exact export
notes - including whether any input injection was dropped.

Exactness is refused, not approximated: the export runs with
injection_policy="error", so an adapter trained with a non-identity
injection (gated/linear beyond init, or add) refuses loudly instead of
writing a lookalike base.

Runs OUT OF PROCESS in the loop venv, like the probe - loopwise needs
transformers >= 5.10, which the build process never imports.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict

from ..run import stages as st


def looped_base_dir(config) -> str:
    return os.path.join(config.output_root, st.ARTIFACTS[st.LOOP_APPLY])


def loop_apply_is_done(config) -> bool:
    """The unrolled base is present AND our own sidecar still names the
    adapter the recipe asks for. loopwise's loopwise_unroll.json records
    the SOURCE BASE id, not the adapter - two adapters trained on the same
    base would skip into each other, so the apply entry writes
    loop_apply.json beside the weights and THAT is what gets compared. A
    half-written or stale export must not skip - the same rule the stitch
    provenance keeps."""
    d = looped_base_dir(config)
    if not os.path.isfile(os.path.join(d, "config.json")):
        return False
    from ..run.stages import weights_present
    if not weights_present(d):
        return False
    info_path = os.path.join(d, "loop_apply.json")
    if not os.path.isfile(info_path):
        return False
    try:
        with open(info_path, encoding="utf-8") as fh:
            info = json.load(fh)
    except (OSError, ValueError):
        return False
    return info.get("adapter") == getattr(config, "loop_adapter", "")


def run_loop_apply(config) -> str:
    """Drive the unroll through the loop interpreter. Returns the base dir;
    raises with the failing command when the subprocess fails."""
    from .venv import resolve_python

    py = resolve_python(config)
    if not py:
        raise RuntimeError(
            "no loop python - run `ms-moe-maker loop-venv --make`, or set "
            "loop.python in the recipe. Preflight refuses this earlier; "
            "reaching it here means the environment changed mid-build.")
    import subprocess

    out = looped_base_dir(config)
    # `-c` rather than `-m`: the package __init__ imports this module, so
    # `-m` re-executes it as __main__ and runpy warns about the double
    # import. `-c` calls the entry directly - no warning, same program.
    cmd = [py, "-c",
           "from ms_moe_maker.loop.apply import _main; "
           "import sys; sys.exit(_main())",
           "--adapter", config.loop_adapter, "--out", out]
    print(f"   loop apply: {config.loop_adapter} -> {out} "
          f"(out of process) ...")
    r = subprocess.run(cmd, check=False)
    if r.returncode != 0:
        raise RuntimeError(
            f"loop apply failed (exit {r.returncode}) - run it by hand to "
            f"see why: {' '.join(cmd)}")
    return out


def _installed_version(pkg: str) -> str:
    try:
        from importlib.metadata import version
        return version(pkg)
    except Exception:
        return ""


def _main(argv=None) -> int:
    """The in-venv entry: `loop-python -m ms_moe_maker.loop.apply ...`.

    Everything heavy is imported HERE - this process only ever runs inside
    the loop venv."""
    import argparse

    ap = argparse.ArgumentParser(prog="ms_moe_maker.loop.apply")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoTokenizer
    from loopwise import LoopedModel
    from loopwise.unroll import save_unrolled

    print(f"[loop.apply] loading adapter {args.adapter} ...")
    looped = LoopedModel.from_pretrained(args.adapter)
    base_id = looped.loop_config.base_model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    info: Dict[str, Any] = save_unrolled(looped, args.out, tokenizer=tokenizer,
                                         injection_policy="error")
    print(f"[loop.apply] unrolled -> {args.out}")
    print(f"[loop.apply] source base: {info['source']}")
    print(f"[loop.apply] layers: {len(info['layers'])} "
          f"({info['sizes']['unrolled_layers']} unrolled)")
    for note in info["notes"]:
        print(f"[loop.apply]   {note}")
    print(f"[loop.apply] tool: loopwise {_installed_version('loopwise')}, "
          f"ms-moe-maker {_installed_version('ms-moe-maker')}")
    # OUR SIDECAR: loopwise's own unroll info records the SOURCE BASE id,
    # not the adapter - so the presence check (loop_apply_is_done) reads
    # THIS, where the adapter id is the one fact that must match.
    with open(os.path.join(args.out, "loop_apply.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"adapter": args.adapter,
                   "source_base": info["source"],
                   "loopwise_version": _installed_version("loopwise")},
                  fh, indent=2)
        fh.write("\n")
    del looped
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
