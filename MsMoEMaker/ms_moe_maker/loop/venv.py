"""The managed loopwise venv - checked, created only when asked.

loopwise needs transformers >= 5.10, which the proven training path must
not be forced to adopt. So the probe runs in its OWN environment, and this
module is that environment's doorman: it says where the venv is, whether it
works, and - on explicit request - creates it. Never silently: a build that
installs packages behind your back is a build nobody can audit, so the
creation command is the user's, and the build's preflight merely refuses
with the one command that fixes it.

Windows from day one: the interpreter is Scripts/python.exe there, bin/
python elsewhere, because the dev box and the Jetson both matter.
"""
from __future__ import annotations

import os
import subprocess
from typing import Any, Callable, Dict, Optional


def default_venv_dir() -> str:
    """One venv per user, shared across recipes - ~/.msmoe already exists
    for the user defaults, so the venv lives under it. This is the FALLBACK
    location; a recorded custom location (see --venv-dir) wins over it."""
    return os.path.join(os.path.expanduser("~"), ".msmoe", "venvs", "loopwise")


def location_file() -> str:
    """Where a custom venv location is remembered - one line, one absolute
    path, written only by `loop-venv --make --venv-dir`. A person who keeps
    their environments in one organised place sets it once and every build
    finds the venv there."""
    return os.path.join(os.path.expanduser("~"), ".msmoe", "loop-venv-dir")


def recorded_dir() -> str:
    try:
        with open(location_file(), encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def record_dir(path: str) -> None:
    os.makedirs(os.path.dirname(location_file()), exist_ok=True)
    with open(location_file(), "w", encoding="utf-8") as fh:
        fh.write(path + "\n")


def python_exe(venv_dir: str, windows: Optional[bool] = None) -> str:
    if windows is None:
        windows = os.name == "nt"
    return os.path.join(venv_dir,
                        "Scripts" if windows else "bin",
                        "python.exe" if windows else "python")


def resolve_python(config) -> str:
    """The interpreter the loop stage runs in, most explicit first:
    `loop.python` (the recipe), then the RECORDED custom location, then the
    managed default - each candidate only counts when its python exists,
    so a stale record degrades to the fallback rather than refusing.
    Preflight turns "" into a refusal; the stage raises rather than guess."""
    asked = getattr(config, "loop_python", "") or ""
    if asked:
        return asked if os.path.isfile(asked) else ""
    for cand in (recorded_dir(), default_venv_dir()):
        if not cand:
            continue
        py = python_exe(cand)
        if os.path.isfile(py):
            return py
    return ""


def status(venv_dir: Optional[str] = None,
           run: Optional[Callable[[list], Any]] = None) -> Dict[str, Any]:
    """What the managed venv is, without changing it. `run` is injectable
    for tests; the default shells out and captures."""
    venv_dir = venv_dir or default_venv_dir()
    if run is None:
        def run(cmd):
            return subprocess.run(cmd, capture_output=True, text=True)
    py = python_exe(venv_dir)
    info: Dict[str, Any] = {"dir": venv_dir, "python": py,
                            "exists": os.path.isfile(py), "versions": {}}
    if not info["exists"]:
        return info
    # accelerate is part of the contract: transformers 5.x refuses
    # device_map="auto" without it, and the probe needs exactly that - a
    # venv that can import loopwise but not accelerate passes a check and
    # dies on the first model load. The check must catch what the probe
    # needs, not what it happens to import at entry.
    for pkg in ("loopwise", "ms-moe-maker", "accelerate"):
        r = run([py, "-c",
                 "import importlib.metadata as m; print(m.version(%r))"
                 % pkg])
        info["versions"][pkg] = (r.stdout.strip()
                                 if getattr(r, "returncode", 0) == 0 else "")
    return info


def make(venv_dir: Optional[str] = None,
         run: Optional[Callable[[list], Any]] = None) -> Dict[str, Any]:
    """Create the venv and install loopwise + ms-moe-maker + accelerate
    + datasets.

    Returns the same shape as status(), so one call site renders both. The
    ms-moe-maker install is what lets the probe run as
    `<loop-python> -m ms_moe_maker.loop.probe` - the package is pyyaml-only,
    so it rides along free. accelerate is not optional-within-this-venv:
    transformers 5.x needs it for device_map, which the probe uses. datasets
    is loop-train's only extra need (uptrain.py streams training data
    through it); the probe and apply never touch it, so an OLD venv stays
    valid for them and only loop-train asks for the one pip line.
    """
    venv_dir = venv_dir or default_venv_dir()
    if run is None:
        def run(cmd):
            r = subprocess.run(cmd)
            if r.returncode != 0:
                raise RuntimeError(
                    f"{' '.join(cmd)} failed (exit {r.returncode})")
            return r
    os.makedirs(os.path.dirname(venv_dir), exist_ok=True)
    import sys

    run([sys.executable, "-m", "venv", venv_dir])
    py = python_exe(venv_dir)
    run([py, "-m", "pip", "install", "loopwise", "ms-moe-maker", "accelerate",
         "datasets"])
    return status(venv_dir)
