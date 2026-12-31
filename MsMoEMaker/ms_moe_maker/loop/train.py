"""loop.train - the uptrain driver: train the loop the probe recommended.

The loop block's three ages, in order:
  1. probe  - measure, frozen weights, minutes. (built, run for real)
  2. train  - THIS. Distill the loop into the base, hours, in the loop venv.
  3. apply  - unroll the trained adapter into a plain base the build uses.

loopwise ships the training entry ONLY in its git repo (scripts/uptrain.py,
accelerate-driven), not in the pip package - so this driver keeps a managed
clone the way llama-cpp does: default ~/.msmoe/loopwise, overridable with
--dir/--repo/--branch, recorded, and the resolved commit lands in the
sidecar. The clone is a prerequisite of the verb the user invoked, printed
loudly, never of the build.

THE RECIPE IS THE CONTRACT, PINNED. The published loopwise training recipe
(logit KD + hidden trajectory KD + 0.1 LM loss, LoRA r=64 per iteration,
seq 512, batch 2, grad-accum 16, bptt 2) is what produced every measured
number in loopwise's README, so the driver passes it verbatim rather than
inventing a new one. The single hard constraint is OUR side of the
contract: --injection none, ALWAYS. The apply stage refuses approximate
unrolls (injection_policy="error"), and loopwise's own README measures that
only injection none unrolls EXACTLY - an adapter trained with gated/linear/
add injection would be refused at apply time. The driver refuses to train
one rather than ship an adapter the pipeline cannot consume.

WHAT TRAINS WHAT. The probe's best candidate (loop_probe.json) is the
starting config - prelude, coda, core layers, iterations - with --prelude/
--coda/--core-layers/--max-iters as explicit overrides for sweeps. The
base defaults to the recipe's base (a portable adapter: the build's apply
stage then unrolls it and the decensor grades the result, as designed).
--model <dir> trains on a local checkpoint instead (e.g. the abliterated
base); the finish message then names the abliterate-off rule, because the
adapter's base wins and a decensored base must not be decensored twice.

THE TRAINED CURVE IS FIRST-CLASS. uptrain.py appends each logged step to
train_log.jsonl; the driver translates it into training_curve.jsonl
(step/loss/lr) beside the adapter, so `ms-moe-maker curves` draws the
loop's convergence like any other training in the build. A FRESH run
truncates the log (one curve per training - the recorder discipline); a
resume (ckpt.pt present) keeps it, because the curve then describes one
training across its interruptions.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Callable, Dict, Optional, Tuple

DEFAULT_REPO = "demartinogiuseppe/loopwise"
DEFAULT_DIR_NAME = "loopwise"
ADAPTER_DIR = "loop_adapter"          # {output_root}/loop_adapter
TRAIN_LOG = "train_log.jsonl"         # uptrain.py's own log
SIDECAR = "loop_train.json"           # our record, like loop_apply.json
SCRIPT_RELPATH = os.path.join("scripts", "uptrain.py")


# ── the clone doorman (llama-cpp shaped) ─────────────────────────────────────

def default_dir() -> str:
    return os.path.join(os.path.expanduser("~"), ".msmoe", DEFAULT_DIR_NAME)


def location_file() -> str:
    return os.path.join(os.path.expanduser("~"), ".msmoe", "loopwise-dir")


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


def uptrain_script_in(dir_: str) -> bool:
    return os.path.isfile(os.path.join(dir_, SCRIPT_RELPATH))


def resolve_clone(dir_: str = "") -> str:
    """The clone the training runs from, most explicit first: --dir, then
    the RECORDED custom location, then the default - each only when the
    uptrain script is actually there."""
    for cand in ([dir_] if dir_ else []) + [recorded_dir(), default_dir()]:
        if cand and uptrain_script_in(cand):
            return cand
    return ""


def ensure_clone(dir_: str, repo: str = DEFAULT_REPO, branch: str = "",
                 run: Optional[Callable[[list], Any]] = None) -> None:
    """Clone the loopwise repo once; skip when the script is already there.
    The training script is NOT in the pip package, so the repo is the
    source of truth for it - and a half-finished clone must retry the clone
    itself, not die on it (the llama-cpp rule)."""
    if run is None:
        def run(cmd):
            r = subprocess.run(cmd)
            if r.returncode != 0:
                raise RuntimeError(
                    f"{' '.join(cmd)} failed (exit {r.returncode})")
            return r
    os.makedirs(os.path.dirname(dir_), exist_ok=True)
    if uptrain_script_in(dir_):
        print(f"   {dir_} already cloned - running its uptrain script")
        return
    clone = ["git", "clone", "--depth", "1"]
    if branch:
        clone += ["--branch", branch]
    clone += [f"https://github.com/{repo}", dir_]
    print(f"   cloning {repo}" + (f" @ {branch}" if branch else "") + " ...")
    run(clone)
    if not uptrain_script_in(dir_):
        raise RuntimeError(
            f"the clone at {dir_} has no {SCRIPT_RELPATH} - is {repo} the "
            f"loopwise repo?")


def clone_commit(dir_: str) -> str:
    """The resolved HEAD of the clone, for the sidecar - a training record
    must say WHICH script trained the adapter, not just which repo."""
    try:
        r = subprocess.run(["git", "-C", dir_, "rev-parse", "HEAD"],
                           capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    except OSError:
        return ""


# ── the probe plan ───────────────────────────────────────────────────────────

def read_probe_plan(output_root: str) -> Optional[Dict[str, int]]:
    """The probe's best candidate, as the training config. Missing or
    malformed is None - the caller refuses with the remedy (run the build
    with loop: enabled first), because training a config the probe did not
    pick is a sweep, and sweeps are explicit overrides, not silent
    defaults."""
    path = os.path.join(output_root, "loop_probe.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        best = data.get("best") or {}
        plan = {"prelude": int(best["prelude"]),
                "coda": int(best["coda"]),
                "core_layers": int(best["core_layers"]),
                "iters": int(best["iters"])}
        return plan
    except (OSError, ValueError, KeyError, TypeError):
        return None


# ── the command, pure and reviewable ─────────────────────────────────────────

def build_command(py: str, script: str, base: str, plan: Dict[str, int],
                  out: str, steps: int, lr: float, seed: int,
                  dataset: str = "", dataset_config: str = "",
                  text_file: str = "", fp16: bool = False,
                  smoke: bool = False) -> list:
    """The accelerate launch command, the published loopwise recipe
    verbatim. A pure function so tests pin the CONTRACT - especially
    --injection none, which the apply stage's exactness depends on."""
    cmd = [py, "-m", "accelerate", "launch", script,
           "--model", base,
           "--prelude", str(plan["prelude"]),
           "--coda", str(plan["coda"]),
           "--core-layers", str(plan["core_layers"]),
           "--core-init", "average",
           "--max-iters", str(plan["iters"]),
           "--min-iters", "1",
           "--iters-dist", "uniform",
           # THE EXACTNESS CONTRACT: only injection none unrolls exactly,
           # and loop.apply refuses everything else. Never negotiable here.
           "--injection", "none",
           "--cache-strategy", "per_iteration",
           "--lora-r", "64",
           "--lora-mode", "per_iteration",
           "--lora-init", "svd",
           "--halting", "none",
           "--ponder-weight", "0.0",
           "--seq-len", "512",
           "--batch-size", "2",
           "--grad-accum", "16",
           "--steps", str(steps),
           "--lr", str(lr),
           "--warmup", "100",
           "--kd-weight", "1",
           "--lm-weight", "0.1",
           "--temperature", "1.0",
           "--bptt-k", "2",
           "--hidden-kd", "trajectory",
           "--hidden-weight", "1.0",
           "--loss-chunk", "256",
           "--grad-ckpt",
           "--save-every", "200",
           "--resume",
           "--seed", str(seed),
           "--log-every", "10",
           "--output", out]
    if fp16:
        cmd.append("--fp16")
    else:
        cmd.append("--bf16")
    if dataset:
        cmd += ["--dataset", dataset]
        if dataset_config:
            cmd += ["--dataset-config", dataset_config]
    if text_file:
        cmd += ["--text-file", text_file]
    if smoke:
        cmd.append("--smoke")
    return cmd


# ── the curve translation ────────────────────────────────────────────────────

def translate_train_log(train_log: str, curve_path: str) -> int:
    """uptrain.py's train_log.jsonl -> our training_curve.jsonl. Each
    logged step carries loss components plus step/lr; the curve keeps the
    three the renderer draws. Returns the translated line count; a torn
    last line is skipped, not fatal - the same rule the curves reader
    keeps."""
    n = 0
    with open(curve_path, "w", encoding="utf-8") as out:
        try:
            with open(train_log, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    if "loss" not in entry or "step" not in entry:
                        continue
                    row: Dict[str, Any] = {"step": int(entry["step"]),
                                           "loss": float(entry["loss"])}
                    if "lr" in entry:
                        row["lr"] = float(entry["lr"])
                    out.write(json.dumps(row) + "\n")
                    n += 1
        except OSError:
            return 0
    return n


def fresh_run(out: str) -> bool:
    """True when this invocation starts a NEW training: no checkpoint, so
    the log must be truncated (one curve per training). With ckpt.pt the
    run resumes and the log keeps its history - one training, one curve,
    across interruptions."""
    return not os.path.isfile(os.path.join(out, "ckpt.pt"))


# ── the driver ───────────────────────────────────────────────────────────────

def _venv_versions(py: str) -> Dict[str, str]:
    try:
        r = subprocess.run(
            [py, "-c",
             "import importlib.metadata as m;"
             "print(m.version('loopwise'), m.version('ms-moe-maker'))"],
            capture_output=True, text=True)
        if r.returncode != 0:
            return {}
        parts = r.stdout.strip().split()
        return {"loopwise": parts[0] if parts else "",
                "ms_moe_maker": parts[1] if len(parts) > 1 else ""}
    except OSError:
        return {}


def run_loop_train(recipe_path: str, *,
                   steps: int = 2000, lr: float = 2e-4, seed: int = 0,
                   model: str = "", dataset: str = "",
                   dataset_config: str = "", text_file: str = "",
                   prelude: Optional[int] = None,
                   coda: Optional[int] = None,
                   core_layers: Optional[int] = None,
                   max_iters: Optional[int] = None,
                   out: str = "", repo: str = DEFAULT_REPO,
                   branch: str = "", dir_: str = "",
                   fp16: bool = False, smoke: bool = False) -> Dict[str, Any]:
    """Drive the uptrain, out of process, in the loop venv. Refuses with
    the remedy - never installs, never downloads a model, never invents a
    config. Returns the sidecar dict (also written beside the adapter)."""
    from ..config import recipe as R
    from ..config.pipeline import build_config
    from . import venv as vmod
    from ..train.curves import CURVE_NAME

    rec, _warns = R.load(recipe_path)
    config = build_config(rec)
    output_root = config.output_root

    # THE VENV COMES FIRST: no interpreter, no training - and the remedy is
    # the one command that fixes it, the loop-venv rule.
    py = vmod.resolve_python(config)
    if not py:
        print("ERROR: no loopwise environment - the uptrain runs there, "
              "out of the build process. Fix: ms-moe-maker loop-venv --make "
              "(or set loop.python in the recipe).", file=sys.stderr)
        return {}
    # datasets is uptrain.py's ONLY extra need the managed venv did not
    # historically carry (probe/apply never touch it); a fresh venv ships
    # it, an old one gets the exact pip line.
    if not smoke:
        r = subprocess.run([py, "-c", "import datasets"], check=False)
        if r.returncode != 0:
            print("ERROR: the loop venv has no `datasets` - uptrain.py "
                  "streams training data through it. Fix: "
                  f"`{py} -m pip install datasets` "
                  "(fresh venvs from loop-venv --make ship it).",
                  file=sys.stderr)
            return {}

    # THE PROBE PICKS THE CONFIG; overrides are the user's, recorded as
    # such. No probe, no silent defaults - sweeps are explicit.
    plan = read_probe_plan(output_root) if not smoke else \
        {"prelude": 2, "coda": 2, "core_layers": 2, "iters": 3}
    if plan is None:
        print("ERROR: no loop_probe.json in the run dir - loop-train "
              "trains the configuration the probe recommended. Fix: run "
              "the build with `loop: enabled: true` first (the probe is "
              "minutes, frozen weights), or pass --prelude/--coda/"
              "--core-layers/--max-iters to sweep on purpose.",
              file=sys.stderr)
        return {}
    overrides: Dict[str, int] = {}
    if prelude is not None:
        plan["prelude"], overrides["prelude"] = prelude, prelude
    if coda is not None:
        plan["coda"], overrides["coda"] = coda, coda
    if core_layers is not None:
        plan["core_layers"], overrides["core_layers"] = core_layers, core_layers
    if max_iters is not None:
        plan["iters"], overrides["iters"] = max_iters, max_iters

    # THE CLONE: a prerequisite of this verb, printed and recorded - the
    # repo is where the training script lives, the pip package does not
    # ship it. A pinned branch is the reproducibility knob; the resolved
    # commit lands in the sidecar either way.
    clone_dir = dir_ or resolve_clone() or default_dir()
    if dir_:
        # --dir is an explicit, kept location - remember it, the same rule
        # loop-venv and llama-cpp keep: a person with an organised box sets
        # it once and every future loop-train finds it.
        record_dir(dir_)
    ensure_clone(clone_dir, repo=repo, branch=branch)
    script = os.path.join(clone_dir, SCRIPT_RELPATH)

    out = out or os.path.join(output_root, ADAPTER_DIR)
    base = model or config.base

    # ONE CURVE PER TRAINING: a fresh run truncates uptrain's own log, a
    # resume keeps it - the same discipline the in-build recorders keep.
    train_log = os.path.join(out, TRAIN_LOG)
    if fresh_run(out):
        os.makedirs(out, exist_ok=True)
        with open(train_log, "w", encoding="utf-8"):
            pass
    cmd = build_command(py, script, base, plan, out, steps, lr, seed,
                        dataset, dataset_config, text_file, fp16, smoke)
    print(f"   loop train: {' '.join(cmd)}")
    print(f"   base: {base}   config: prelude {plan['prelude']} / coda "
          f"{plan['coda']} / core {plan['core_layers']}x{plan['iters']} "
          f"({('probe pick' if not overrides else 'overrides: ' + ', '.join(f'{k}={v}' for k, v in overrides.items()))})")
    r = subprocess.run(cmd, check=False)
    if r.returncode != 0:
        raise RuntimeError(
            f"loop train failed (exit {r.returncode}) - run it by hand to "
            f"see why: {' '.join(cmd)}")

    curve_path = os.path.join(out, CURVE_NAME)
    n_curve = translate_train_log(train_log, curve_path)
    sidecar: Dict[str, Any] = {
        "schema_version": 1,
        "recipe": os.path.abspath(recipe_path),
        "base": base,
        "plan": plan,
        "overrides": overrides,
        "command": cmd,
        "repo": repo,
        "branch": branch or "",
        "clone_dir": clone_dir,
        "clone_commit": clone_commit(clone_dir),
        "seed": seed,
        "dataset": dataset,
        "dataset_config": dataset_config,
        "text_file": text_file,
        "steps": steps,
        "lr": lr,
        "adapter": out,
        "curve": curve_path,
        "curve_rows": n_curve,
        "unroll_contract": ("injection none - the adapter unrolls EXACTLY; "
                            "the apply stage refuses approximations"),
    }
    sidecar.update(_venv_versions(py))
    with open(os.path.join(out, SIDECAR), "w", encoding="utf-8") as fh:
        json.dump(sidecar, fh, indent=2)
        fh.write("\n")
    print(f"\n   adapter -> {out}   ({n_curve} curve rows -> "
          f"{curve_path})")
    print(f"   sidecar -> {os.path.join(out, SIDECAR)}")
    print("\nnext: set `loop.adapter` to the adapter dir and `probe: false` "
          "in the recipe, then build - the apply stage unrolls it and the "
          "build runs on the unrolled base.")
    if model and os.path.isdir(model):
        print("   NOTE: the adapter was trained on a LOCAL base. If that "
              "base is already decensored (e.g. the abliterated_base), set "
              "`abliterate.enabled: false` too - the decensor must not run "
              "twice.")
    return sidecar
