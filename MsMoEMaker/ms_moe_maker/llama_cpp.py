"""The managed llama.cpp build - checked, created only when asked.

The export stage needs TWO things from llama.cpp: the converter
(convert_hf_to_gguf.py) and llama-cli (the smoke test). The preflight
warning this module exists to fix is the half-built case: converter found,
no llama-cli - the GGUF converts and ships UNPROVEN outside Python. This
module is the doorman, shaped exactly like loop.venv: it says where the
build is, whether both binaries exist, and - on explicit request - clones
and builds one. Never behind the build's back.

The fork door matters too: `--repo shan18/llama.cpp --branch
nemotron-academia` builds an NVIDIA-maintained fork whose branches carry
Dory2 checkpoint conversion and per-loop KV-cache selection - the engine
shape a looped model needs at inference. The location is remembered the
same way the loop venv's is.
"""
from __future__ import annotations

import os
import subprocess
from typing import Any, Callable, Dict, Optional

DEFAULT_REPO = "ggml-org/llama.cpp"
DEFAULT_DIR_NAME = "llama.cpp"


def default_dir() -> str:
    return os.path.join(os.path.expanduser("~"), ".msmoe", DEFAULT_DIR_NAME)


def location_file() -> str:
    return os.path.join(os.path.expanduser("~"), ".msmoe", "llama-cpp-dir")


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


def converter_in(dir_: str) -> bool:
    return os.path.isfile(os.path.join(dir_, "convert_hf_to_gguf.py"))


def llama_cli_in(dir_: str) -> bool:
    for cand in (os.path.join(dir_, "build", "bin", "llama-cli"),
                 os.path.join(dir_, "build", "bin", "llama-cli.exe"),
                 os.path.join(dir_, "bin", "llama-cli"),
                 os.path.join(dir_, "bin", "llama-cli.exe")):
        if os.path.isfile(cand):
            return True
    return False


def resolve_dir(config=None) -> str:
    """The llama.cpp build the export uses, most explicit first: the
    recipe's runtime.llama_cpp, then the RECORDED custom location, then the
    searched paths - each only when it holds the converter. Returns "" when
    nothing does; the export's own search ladder stays the final fallback."""
    asked = getattr(getattr(config, "runtime", None), "llama_cpp", "") \
        if config is not None else ""
    # Only the plain recipe answer applies here; the full ladder (env,
    # search) lives in pipeline._resolve_llama_cpp.
    for cand in ([asked] if asked else []) + [recorded_dir()]:
        if cand and converter_in(cand):
            return cand
    return ""


def status(dir_: Optional[str] = None) -> Dict[str, Any]:
    dir_ = dir_ or recorded_dir() or default_dir()
    return {"dir": dir_, "converter": converter_in(dir_),
            "llama_cli": llama_cli_in(dir_)}


def make(dir_: Optional[str] = None, repo: str = DEFAULT_REPO,
         branch: str = "", cpu: bool = False,
         run: Optional[Callable[[list], Any]] = None) -> Dict[str, Any]:
    """Clone and build llama.cpp at `dir_`. Returns the same shape as
    status(). The commands are the README's own:
        git clone --depth 1 [--branch B] https://github.com/<repo> <dir>
        cmake -B build [-DGGML_CUDA=ON]   (CUDA on unless --cpu)
        cmake --build build --config Release -j
    """
    dir_ = dir_ or recorded_dir() or default_dir()
    if run is None:
        def run(cmd):
            r = subprocess.run(cmd)
            if r.returncode != 0:
                raise RuntimeError(
                    f"{' '.join(cmd)} failed (exit {r.returncode})")
            return r

    os.makedirs(os.path.dirname(dir_), exist_ok=True)
    # THE CLONE IS ONCE. `git clone` into a non-empty dir fails, so a retry
    # after a half-finished build must not die on the clone it already paid
    # for - the repo is the thing cmake needs, and if it is there, cmake is
    # the next step.
    if os.path.isfile(os.path.join(dir_, "CMakeLists.txt")):
        print(f"   {dir_} already cloned - building")
    else:
        clone = ["git", "clone", "--depth", "1"]
        if branch:
            clone += ["--branch", branch]
        clone += [f"https://github.com/{repo}", dir_]
        run(clone)
    # -S IS NOT OPTIONAL: `cmake -B <build>` takes the CURRENT DIRECTORY as
    # the source when none is named, so a make run from anywhere else builds
    # the wrong tree - the first Spark run failed with "the source directory
    # /mnt/nvme/msmoegauntlet does not appear to contain CMakeLists.txt".
    cmake = ["cmake", "-S", dir_, "-B", os.path.join(dir_, "build")]
    if not cpu:
        cmake.append("-DGGML_CUDA=ON")
    run(cmake)
    run(["cmake", "--build", os.path.join(dir_, "build"),
         "--config", "Release", "-j"])
    return status(dir_)
