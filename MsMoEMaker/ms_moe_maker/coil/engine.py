"""The coiler - MsMoE's closed search loop.

One coil is one turn of the screw: build, measure, judge, nudge. The loop
runs until the mode's condition is met, the ladder is exhausted, or the coil
budget is spent - and every turn is written down, because a search that
cannot say what it saw is a search nobody should trust.

WHY THIS IS CHEAP NOW. Every nudge retrains only what it must, and that is a
property of the resume machinery, not of the coiler: raising router.epochs
retrains the router alone (the knob stamp), narrowing experts re-projects at
the stitch (specialists untouched), and only the corpus rung can push cost
upstream. The ladder below is ordered cheapest-first, so the loop pays for
turns in that order.

THE SELF-LICKING ICE CREAM CONE, SAID ONCE AND LOGGED. Each nudge is chosen
using measurements the NEXT eval can see, and the held-out split is fixed -
so a coil loop that runs long enough is training on its own judge. The
account file carries this caveat beside the numbers, and the coil budget
defaults small. Coiling tightens the model; it does not launder the eval.

TWO MODES, TWO STOP RULES. Quality mode stops when enrichment REACHES the
target; size mode stops when the width TARGET is reached or the floor
BREAKS - "the floor still holds" is size mode's signal to tighten again, not
to stop. Conflating those would make --tighten-width stop after one turn.

The ladder is DATA on purpose: a new lever becomes a new rung with its
measured justification in the comment, the same way the tier tables carry
the box's numbers.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, Optional, Tuple

COIL_SCHEMA = 1

# The width rungs, coarse to fine - the gauntlet recipes exist to find the
# knee, and the coiler walks the same ladder a human would.
WIDTH_RUNGS = (1.0, 0.5, 0.25, 0.125)

# Quality-mode ceilings. Measured on the 0.5B rung: enrichment climbed
# 1.06 -> 1.16 -> 1.23 -> 1.34 as steps went 150 -> 500 -> 1000 -> 2000 and
# the curve was steepening - so epochs is the first rung to exhaust.
EPOCHS_CAP = 6.0
MIX_CAP = 64_000


def _nested(recipe: Dict[str, Any], block: str, key: str, default):
    """Read a possibly-absent recipe key without touching the dict."""
    return recipe.get(block, {}).get(key, default)


def _next_steps(recipe: Dict[str, Any]) -> Tuple[Optional[float], str]:
    current = float(_nested(recipe, "router", "epochs", 2.0))
    if current >= EPOCHS_CAP:
        return None, f"router.epochs at the {EPOCHS_CAP:g} cap"
    nxt = current + 1.0
    return nxt, (f"router.epochs {current:g} -> {nxt:g} "
                 f"(retrains: router only - the knob stamp pays for this)")


def _next_mix(recipe: Dict[str, Any]) -> Tuple[Optional[int], str]:
    current = int(_nested(recipe, "corpus", "router_mix_total", 16_000))
    if current >= MIX_CAP:
        return None, f"router_mix_total at the {MIX_CAP} cap"
    nxt = min(current * 2, MIX_CAP)
    return nxt, (f"router_mix_total {current} -> {nxt} "
                 f"(retrains: router; corpus only if the derived "
                 f"min_samples floor rises)")


def _next_width(recipe: Dict[str, Any]) -> Tuple[Optional[float], str]:
    current = float(_nested(recipe, "moe", "expert_ffn_width", 1.0))
    smaller = [w for w in WIDTH_RUNGS if w < current - 1e-9]
    if not smaller:
        return None, f"expert_ffn_width at the floor ({WIDTH_RUNGS[-1]})"
    nxt = smaller[0]
    return nxt, (f"moe.expert_ffn_width {current:g} -> {nxt:g} "
                 f"(retrains: stitch + router - the specialists are "
                 f"re-projected, not retrained)")


def _next_loop(recipe: Dict[str, Any],
               adapters: Tuple[str, ...]) -> Tuple[Optional[str], str]:
    """The loop rung: walk the candidate adapter list one at a time. The
    recipe itself is the rung's state - `loop.adapter` says where we are.
    Each step replaces the base, so EVERYTHING downstream retrains; that
    is the cost printed, because this rung is the expensive one and the
    ladder exists to pay cheap turns first."""
    if not adapters:
        return None, "no loop adapters given (--loop-adapters a,b)"
    current = _nested(recipe, "loop", "adapter", "")
    idx = adapters.index(current) + 1 if current in adapters else 0
    if idx >= len(adapters):
        return None, f"loop adapters exhausted ({len(adapters)} tried)"
    nxt = adapters[idx]
    return nxt, (f"loop.adapter {nxt} (retrains: EVERYTHING downstream - "
                 f"the base changes, so abliterate, specialists, stitch and "
                 f"router all pay; the adapter's own base wins)")


def _loop_rung(adapters: Tuple[str, ...]) -> Dict[str, Any]:
    return {"key": "loop", "modes": ("quality",), "block": "loop",
            "knob": "adapter", "extra": {"enabled": True, "probe": False},
            "next": _next_loop, "adapters": adapters}


# THE LADDER, CHEAPEST FIRST. `modes` names which coil direction may pull
# this rung: quality climbs enrichment, size walks the width down. A rung's
# `next` returns (new_value, explanation) or (None, reason) when exhausted.
LADDER: Tuple[Dict[str, Any], ...] = (
    {"key": "steps", "modes": ("quality",), "block": "router",
     "knob": "epochs", "next": _next_steps},
    {"key": "width", "modes": ("size",), "block": "moe",
     "knob": "expert_ffn_width", "next": _next_width},
    {"key": "mix", "modes": ("quality",), "block": "corpus",
     "knob": "router_mix_total", "next": _next_mix},
)


def next_nudge(recipe: Dict[str, Any], mode: str,
               target: float = 1.3,
               loop_adapters: Tuple[str, ...] = ()) \
        -> Tuple[Optional[Dict[str, Any]], str]:
    """The cheapest non-exhausted rung this mode may pull.

    Returns (mutated copy, explanation), or (None, why) when every rung in
    the mode is exhausted. The input dict is never touched - a coil recipe
    is a NEW document, never an edit.

    The loop rung is appended at call time because it needs the candidate
    adapter list; it sits LAST, since it is the only rung that retrains
    everything.
    """
    import copy

    rungs = list(LADDER) + [_loop_rung(loop_adapters)]
    last = ""
    for rung in rungs:
        if mode not in rung["modes"]:
            continue
        value, why = (rung["next"](recipe, rung["adapters"])
                      if rung["key"] == "loop"
                      else rung["next"](recipe))
        if value is None:
            last = why
            continue
        out = copy.deepcopy(recipe)
        out.setdefault(rung["block"], {})[rung["knob"]] = value
        for k, v in (rung.get("extra") or {}).items():
            out.setdefault(rung["block"], {})[k] = v
        return out, why
    return None, (last + " - every rung in this mode is exhausted"
                  if last else "every rung in this mode is exhausted")


def judge(report: Dict[str, Any]) -> Dict[str, Any]:
    """The facts a coil turn acts on, from an eval_report.json dict.

    Only what the routing measurement already says - enrichment, ECE, dead
    experts - so a coil's decisions can always be checked by hand. The STOP
    vs TIGHTEN decision is the caller's, because it differs per mode.
    """
    routing = report.get("routing") or {}
    return {
        "mean_enrichment": routing.get("mean_enrichment"),
        "ece": (routing.get("calibration") or {}).get("ece"),
        "dead": list(report.get("dead_experts") or []),
    }


def decide(facts: Dict[str, Any], mode: str, target: float, floor: float,
           width: Optional[float] = None) -> Tuple[str, str]:
    """("stop"|"nudge", why) - the per-mode stop rule, in one place.

    quality: stop when the target is reached; nudge otherwise.
    size: stop when the width target is reached or the floor breaks or an
    expert is dead; the floor HOLDING is the signal to tighten again.
    """
    enrichment = facts["mean_enrichment"]
    if facts["dead"]:
        return "stop", (f"dead expert(s): {', '.join(facts['dead'])} - "
                        f"coiling further would tighten around a corpse")
    if enrichment is None:
        return "stop", ("routing was not measured - the coil cannot move "
                        "without a number")
    if mode == "quality":
        if enrichment >= target:
            return "stop", f"mean enrichment {enrichment:.2f} >= target {target:g}"
        return "nudge", f"mean enrichment {enrichment:.2f} < target {target:g}"
    # Size mode: the floor check comes FIRST. When the width is already at
    # the target AND the floor broke, "the knee is the previous width" is
    # the finding - "target reached" would hide a broken router.
    if enrichment < floor:
        return "stop", (f"mean enrichment {enrichment:.2f} broke the floor "
                        f"{floor:g} - the knee is the previous width")
    if width is not None and width <= target + 1e-9:
        return "stop", (f"target width {target:g} reached at enrichment "
                        f"{enrichment:.2f}")
    return "nudge", (f"floor holds ({enrichment:.2f} >= {floor:g}) - "
                     f"tighten one rung")


def _load_report(output_root: str) -> Optional[Dict[str, Any]]:
    # THE FILENAME IS THE HARNESS'S, imported - a hardcoded copy here is how
    # a coil and an eval drift onto two different files.
    from ..eval.harness import EVAL_REPORT_NAME

    path = os.path.join(output_root, EVAL_REPORT_NAME)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _stamp_nudged(recipe_dict: Dict[str, Any], config, header: str) -> str:
    """Render a nudged recipe the way `bundle` renders one: the nudge is an
    authored line, everything else is stamped default. The source recipe is
    never the destination - the caller writes under coils/."""
    from ..bundle import stamp as stamper

    stamped, marks = stamper.stamp(recipe_dict, config)
    return stamper.render(stamped, marks,
                          header=["# " + header,
                                  "# written by coil - the nudge is the "
                                  "only line above the defaults this file "
                                  "chose"])


def _cli(argv: Tuple[str, ...]) -> int:
    import subprocess
    import sys

    return subprocess.run([sys.executable, "-m", "ms_moe_maker", *argv],
                          check=False).returncode


def run_coil(recipe_path: str, *, mode: str, target: float,
             floor: float = 1.2, max_coils: int = 5, coil_dir: str = "coils",
             dryrun: bool = False,
             loop_adapters: Tuple[str, ...] = (),
             run_build: Optional[Callable[[str], int]] = None,
             run_eval: Optional[Callable[[str], int]] = None) -> Dict[str, Any]:
    """Wind the screw. Returns the account dict, also written to coil.json.

    The build and eval run through the CLI (python -m ms_moe_maker ...) so a
    coil uses exactly the contract a human uses; the callables are
    injectable for tests and for callers that own a runner already.
    """
    import yaml

    from ..config import recipe as R
    from ..config.pipeline import build_config

    build = run_build or (lambda p: _cli(("build", p)))
    evaluate = run_eval or (lambda p: _cli(("eval", p, "--mode", "routing")))

    rec, _warns = R.load(recipe_path)
    config = build_config(rec)
    output_root = config.output_root
    stem = os.path.splitext(os.path.basename(recipe_path))[0]

    account: Dict[str, Any] = {
        "schema_version": COIL_SCHEMA,
        "recipe": os.path.abspath(recipe_path),
        "mode": mode,
        "target": target,
        "floor": floor,
        "loop_adapters": list(loop_adapters),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "coils": [],
        "outcome": "",
        "caveat": ("every nudge was chosen using measurements the next eval "
                   "can see; the held-out split is fixed, and a long enough "
                   "coil is training on its own judge. Read this before "
                   "trusting the winner."),
    }

    os.makedirs(coil_dir, exist_ok=True)

    if dryrun:
        print(f"[dryrun] would coil {recipe_path} "
              f"({mode}, bar {target:g}, floor {floor:g})")
        with open(recipe_path, encoding="utf-8") as fh:
            probe = yaml.safe_load(fh)
        for n in range(1, max_coils + 1):
            nudged, why = next_nudge(probe, mode, target, loop_adapters)
            if nudged is None:
                print(f"[dryrun]   coil {n + 1}: ladder exhausted ({why})")
                break
            print(f"[dryrun]   coil {n + 1} would nudge: {why}")
            probe = nudged
        print("[dryrun] nothing built, nothing written")
        account["outcome"] = "dryrun"
        return account

    current = recipe_path
    with open(recipe_path, encoding="utf-8") as fh:
        source_dict = yaml.safe_load(fh)

    from ..eval.harness import EVAL_REPORT_NAME
    report_path = os.path.join(output_root, EVAL_REPORT_NAME)

    for n in range(1, max_coils + 1):
        entry: Dict[str, Any] = {"n": n, "recipe": os.path.abspath(current),
                                 "nudge": None, "verdict": ""}
        print(f"\n── coil {n}: {os.path.basename(current)} ──")
        rc = build(current)
        if rc != 0:
            entry["verdict"] = f"build failed (exit {rc})"
            account["coils"].append(entry)
            account["outcome"] = "build failed"
            _write_account(coil_dir, account)
            break
        # FRESH NUMBERS OR NONE. The run dir is shared across turns, so an
        # eval that crashes BEFORE saving leaves last turn's report on disk
        # - and exit 2 covers both that crash and a saved dead-expert
        # verdict. Deleting the report first makes the two distinguishable:
        # no report after a crashed eval, a fresh one after a real verdict.
        if os.path.isfile(report_path):
            os.remove(report_path)
        rc = evaluate(current)
        if rc not in (0, 2, 3):
            entry["verdict"] = f"eval crashed (exit {rc})"
            account["coils"].append(entry)
            account["outcome"] = "eval crashed"
            _write_account(coil_dir, account)
            break
        report = _load_report(output_root)
        if report is None:
            entry["verdict"] = "eval produced no report"
            account["coils"].append(entry)
            account["outcome"] = "eval produced no report"
            _write_account(coil_dir, account)
            break

        facts = judge(report)
        width = float(_nested(source_dict, "moe", "expert_ffn_width", 1.0))
        action, why = decide(facts, mode, target, floor,
                             width if mode == "size" else None)
        entry.update(facts)
        entry["verdict"] = why
        print(f"   {why}"
              + (f"  (ECE {facts['ece']:.3f})"
                 if facts.get("ece") is not None else ""))

        if action == "stop":
            account["coils"].append(entry)
            account["outcome"] = why
            _write_account(coil_dir, account)
            break

        nudged, nudge_why = next_nudge(source_dict, mode, target,
                                       loop_adapters)
        if nudged is None:
            account["coils"].append(entry)
            account["outcome"] = f"ladder exhausted ({nudge_why})"
            _write_account(coil_dir, account)
            print(f"   {nudge_why} - the coil stops here")
            break

        entry["next"] = nudge_why
        print(f"   next: {nudge_why}")
        current = os.path.join(coil_dir, f"{stem}.coil-{n + 1}.yaml")
        header = (f"coil {n + 1} of {os.path.basename(recipe_path)}: "
                  f"{nudge_why}")
        with open(current, "w", encoding="utf-8") as fh:
            fh.write(_stamp_nudged(nudged, config, header))
        source_dict = nudged
        account["coils"].append(entry)
        # WRITTEN AFTER EVERY TURN, not only at the end: a Ctrl-C or a
        # power blip on coil 4 of an overnight run must not erase coils 1-3.
        _write_account(coil_dir, account)

    else:
        account["outcome"] = f"coil budget spent ({max_coils} coils)"

    _write_account(coil_dir, account)
    print(f"\ncoil account -> {os.path.join(coil_dir, 'coil.json')} "
          f"({account['outcome']})")
    return account


def _write_account(coil_dir: str, account: Dict[str, Any]) -> None:
    path = os.path.join(coil_dir, "coil.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(account, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
