"""`ms-moe-maker llama-cpp` - the managed llama.cpp build.

Checks (converter + llama-cli), reports, and - with --make - clones and
builds llama.cpp wherever you say (--dir, remembered) from whichever repo
and branch you name (--repo, --branch - the NVIDIA fork's Dory2/loop work
lives on nemotron-academia). Never built behind the build's back: the
preflight warning names this command instead.
"""
from __future__ import annotations

import sys


def _cmd_llama_cpp(args):
    from .. import llama_cpp as lmod

    if getattr(args, "make", False):
        try:
            info = lmod.make(dir_=getattr(args, "dir", "") or None,
                             repo=args.repo or lmod.DEFAULT_REPO,
                             branch=args.branch or "",
                             cpu=bool(args.cpu))
        except Exception as exc:
            print(f"ERROR: could not build llama.cpp: {exc}",
                  file=sys.stderr)
            return 1
        if getattr(args, "dir", ""):
            lmod.record_dir(args.dir)
            print(f"llama.cpp -> {info['dir']}   (location remembered)")
        else:
            print(f"llama.cpp -> {info['dir']}")
        print(f"  converter: {'yes' if info['converter'] else 'MISSING'}")
        print(f"  llama-cli: {'yes' if info['llama_cli'] else 'MISSING'}")
        return 0

    dir_ = getattr(args, "dir", "") or lmod.recorded_dir() or ""
    info = lmod.status(dir_ or None)
    where = ("--dir" if getattr(args, "dir", "") else
             "remembered location" if lmod.recorded_dir() else
             "default location")
    print(f"llama.cpp -> {info['dir']}   ({where})")
    print(f"  converter: {'yes' if info['converter'] else 'MISSING'}")
    print(f"  llama-cli: {'yes' if info['llama_cli'] else 'MISSING'}")
    if not (info["converter"] and info["llama_cli"]):
        print("  the export needs BOTH: the converter makes the GGUF, "
              "llama-cli smokes it - a half-built llama.cpp ships "
              "UNPROVEN outside Python")
        print("  fix: ms-moe-maker llama-cpp --make "
              "[--dir DIR] [--repo OWNER/REPO] [--branch B]")
        print("  or: set runtime.llama_cpp in the recipe to a build that "
              "has both")
        return 2
    return 0
