"""loop.probe - the loopwise probe, run OUT OF PROCESS in its own venv.

loopwise needs transformers >= 5.10, which the proven training path must
not be forced to adopt - so the probe never imports loopwise into the build
process. The builder shells out to the loop interpreter (recipe `loop.python`
or the managed ~/.msmoe/venvs/loopwise) and this module's __main__ runs
THERE: load the base, run the frozen-weight probe, write loop_probe.json and
loop_probe.md, print the verdict, exit 0. The same pattern as llama.cpp in
export: a binary we do not control gets a managed invocation, a written
artifact, and an exit code.

WHAT THE NUMBERS ARE, HONESTLY. The probe measures the base's layer
redundancy and maps the best untrained loop to a PREDICTED post-training
perplexity ratio through loopwise's calibration fit - an estimate calibrated
on 11 real training runs, reliable for rejecting bad candidates and not a
guarantee for new families. The extrapolation flag passes through untouched,
and the loopwise + ms-moe-maker versions are recorded beside the numbers so
a probe report always says which tool produced it.

WHAT THIS STAGE DOES NOT DO. It never trains and never changes the base -
probe-only is the only supported shape, and validate refuses a recipe that
asks for the uptrain->unroll path.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict

# A short, plain calibration slice. The probe measures LAYER REDUNDANCY -
# the same structure exists in any text - so a small generic paragraph is
# enough; it is not training data and it never becomes one.
PROBE_CALIBRATION_TEXT = (
    "The quick brown fox jumps over the lazy dog. Language models process "
    "text one token at a time, building a hidden state that moves through "
    "the layers. Some layers change that state more than others, and some "
    "layers push it in directions another layer has already pushed. The "
    "probe measures exactly this: how far each layer moves the state, how "
    "much it hurts to skip a layer, and how much it hurts to run one "
    "twice. A model whose middle layers are redundant is a model that can "
    "loop. This paragraph is ordinary prose on purpose - the measurement "
    "is about the model, not about the text.\n"
)


def loop_probe_is_done(config) -> bool:
    """The probe's artifact, the same presence rule the other optional
    stages keep: a file that only exists when the stage finished."""
    return os.path.isfile(
        os.path.join(config.output_root, "loop_probe.json"))


def run_loop_probe(config) -> str:
    """Drive the probe through the loop interpreter. Returns the verdict
    label; raises with the failing command when the subprocess fails."""
    from .venv import resolve_python

    py = resolve_python(config)
    if not py:
        raise RuntimeError(
            "no loop python - run `ms-moe-maker loop-venv --make`, or set "
            "loop.python in the recipe. Preflight refuses this earlier; "
            "reaching it here means the environment changed mid-build.")
    import subprocess

    # `-c` rather than `-m`: the package __init__ imports this module, so
    # `-m` re-executes it as __main__ and runpy warns about the double
    # import. `-c` calls the entry directly - no warning, same program.
    cmd = [py, "-c",
           "from ms_moe_maker.loop.probe import _main; "
           "import sys; sys.exit(_main())",
           "--base", config.base,
           "--out", config.output_root,
           "--min-saving", str(config.loop_min_saving),
           "--model", config.base]
    print(f"   loop probe: {py} (out of process, frozen weights) ...")
    r = subprocess.run(cmd, check=False)
    if r.returncode != 0:
        raise RuntimeError(
            f"loop probe failed (exit {r.returncode}) - run it by hand to "
            f"see why: {' '.join(cmd)}")
    verdict = ""
    path = os.path.join(config.output_root, "loop_probe.json")
    try:
        with open(path, encoding="utf-8") as fh:
            verdict = json.load(fh).get("verdict", "")
    except (OSError, ValueError):
        pass
    print(f"   loop probe verdict: {verdict} (see loop_probe.json)")
    return verdict


def _installed_version(pkg: str) -> str:
    try:
        from importlib.metadata import version
        return version(pkg)
    except Exception:
        return ""


def _main(argv=None) -> int:
    """The in-venv entry: `loop-python -m ms_moe_maker.loop.probe ...`.

    Everything heavy is imported HERE - this process only ever runs inside
    the loop venv, so the build process stays clean and the version
    constraints stay quarantined."""
    import argparse

    ap = argparse.ArgumentParser(prog="ms_moe_maker.loop.probe")
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-saving", type=float, default=0.10)
    ap.add_argument("--model", default="")
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from loopwise.probe import ProbeConfig, probe, report_markdown

    print(f"[loop.probe] loading {args.base} ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    ids = tokenizer(PROBE_CALIBRATION_TEXT, return_tensors="pt")["input_ids"]

    result: Dict[str, Any] = probe(
        model, ids, cfg=ProbeConfig(min_saving=args.min_saving))
    del model
    torch.cuda.empty_cache()

    result["tool"] = {
        "loopwise_version": _installed_version("loopwise"),
        "ms_moe_maker_version": _installed_version("ms-moe-maker"),
        "model": args.model or args.base,
    }

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "loop_probe.json"), "w",
              encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=str)
        fh.write("\n")
    with open(os.path.join(args.out, "loop_probe.md"), "w",
              encoding="utf-8") as fh:
        fh.write(report_markdown(result, model_name=args.model or args.base))

    verdict = result.get("verdict", "no candidate")
    best = result.get("best") or {}
    ratio = best.get("predicted_trained_ppl_ratio")
    rng = best.get("predicted_range")
    print(f"[loop.probe] verdict: {verdict}"
          + (f"  (est. trained ppl x{ratio:.2f}, "
             f"range x{rng[0]:.2f}-x{rng[1]:.2f})"
             if ratio and rng else ""))
    if best.get("extrapolated"):
        print("[loop.probe] the untrained gap sits outside the calibration "
              "range - the estimate is an extrapolation")
    if verdict == "worth it":
        print("[loop.probe] worth it: the uptrain->unroll stage ships "
              "separately; until then this is a measurement, not a change")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
