"""`ms-moe-maker loop-venv` - the managed loopwise environment.

Checks, reports, and - with --make - creates ~/.msmoe/venvs/loopwise with
loopwise + ms-moe-maker installed. Never created behind the build's back:
the build's preflight refuses without it and names this command.
"""
from __future__ import annotations

import sys


def _cmd_loop_venv(args):
    from ..loop import venv as vmod

    if getattr(args, "make", False):
        try:
            info = vmod.make()
        except Exception as exc:
            print(f"ERROR: could not create the loop venv: {exc}",
                  file=sys.stderr)
            return 1
        print(f"loop venv -> {info['dir']}")
        for pkg, ver in sorted(info["versions"].items()):
            print(f"  {pkg}: {ver or 'NOT INSTALLED'}")
        return 0

    info = vmod.status()
    if not info["exists"]:
        print(f"no loop venv at {info['dir']}")
        print("  the loop probe needs loopwise in its own environment "
              "(loopwise wants transformers >= 5.10, which the training "
              "path must not be forced to adopt)")
        print("  fix: ms-moe-maker loop-venv --make")
        print("  or: set loop.python in the recipe to an interpreter that "
              "has loopwise")
        return 2
    print(f"loop venv -> {info['dir']}")
    ok = True
    for pkg, ver in sorted(info["versions"].items()):
        print(f"  {pkg}: {ver or 'NOT INSTALLED'}")
        ok = ok and bool(ver)
    return 0 if ok else 2
