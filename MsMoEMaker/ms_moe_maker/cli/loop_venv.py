"""`ms-moe-maker loop-venv` - the managed loopwise environment.

Checks, reports, and - with --make - creates the loopwise venv (loopwise +
ms-moe-maker + accelerate). Created wherever you say with --venv-dir, and
the location is REMEMBERED (one line in ~/.msmoe/loop-venv-dir) so builds
find it without a recipe edit; the default is ~/.msmoe/venvs/loopwise.
Never created behind the build's back: preflight refuses without it and
names this command.
"""
from __future__ import annotations

import sys


def _cmd_loop_venv(args):
    from ..loop import venv as vmod

    venv_dir = getattr(args, "venv_dir", "") or ""

    if getattr(args, "make", False):
        try:
            info = vmod.make(venv_dir or None)
        except Exception as exc:
            print(f"ERROR: could not create the loop venv: {exc}",
                  file=sys.stderr)
            return 1
        if venv_dir:
            vmod.record_dir(venv_dir)
            print(f"loop venv -> {info['dir']}   (location remembered)")
        else:
            print(f"loop venv -> {info['dir']}")
        for pkg, ver in sorted(info["versions"].items()):
            print(f"  {pkg}: {ver or 'NOT INSTALLED'}")
        return 0

    info = vmod.status(venv_dir or None)
    if venv_dir:
        print(f"loop venv (--venv-dir) -> {info['dir']}")
    else:
        # Which location is actually in effect for builds: the recipe's
        # loop.python, else the remembered custom location, else the default.
        recorded = vmod.recorded_dir()
        info = vmod.status(recorded or None)
        print(f"loop venv -> {info['dir']}"
              + ("   (remembered location)" if recorded else
                 "   (default location)"))
    if not info["exists"]:
        print("  the loop probe needs loopwise in its own environment "
              "(loopwise wants transformers >= 5.10, which the training "
              "path must not be forced to adopt)")
        print("  fix: ms-moe-maker loop-venv --make [--venv-dir DIR]")
        print("  or: set loop.python in the recipe to an interpreter that "
              "has loopwise")
        return 2
    ok = True
    for pkg, ver in sorted(info["versions"].items()):
        print(f"  {pkg}: {ver or 'NOT INSTALLED'}")
        ok = ok and bool(ver)
    return 0 if ok else 2
