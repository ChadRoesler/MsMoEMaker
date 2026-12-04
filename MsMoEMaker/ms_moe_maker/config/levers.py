"""Translation / refusal tracking — what the recipe asked for, what was honoured.

WHY THE REFUSAL LIST IS NOT DECORATION. It is the progress metric for the
carve. Every entry is a field a user wrote in a recipe that this build cannot
apply, which means the list going empty is how you know wrap-then-carve is
finished, and nobody had to guess when. That is also why it must never be
emptied by DELETING the mechanism - a refusal list that is empty because
nothing checks is indistinguishable from one that is empty because everything
works, and only one of those is good news.

It is also the honest half of a lenient parser. We accept a minimal recipe and
fill sensible defaults; the price of that kindness is saying out loud which of
the things you did write we are not going to do.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Translation:
    """Result of mapping a recipe onto pipeline config.

    env        — extra env vars to set for the run.
    refusals   — fields the recipe asked for that cannot be applied.
    agreed     — fields the recipe asked for that the build honours.
    force      — redo existing artifacts?
    """
    env: Dict[str, str] = field(default_factory=dict)
    refusals: List[str] = field(default_factory=list)
    agreed: List[str] = field(default_factory=list)
    force: bool = False

    @property
    def ok(self) -> bool:
        return not self.refusals


def translate(recipe: Any, force: bool = False,
              dryrun: bool = False) -> Translation:
    """Map a Recipe onto env levers, and say what we cannot honour.

    The env half is applied by Runner on BOTH paths now: run_subprocess hands
    it to the child, and run_builder sets os.environ around the in-process
    pipeline (before any torch import) and restores it afterwards. It used to
    be subprocess-only, which is how runtime.alloc_conf - the lever measured
    at 106.6 GB reserved versus 8.3 GB - was lost silently on the default
    path while being reported under "agreed".
    """
    tr = Translation(force=force)

    def agree(field_name: str, value: Any) -> None:
        tr.agreed.append(f"{field_name}={value}")

    rt = getattr(recipe, "runtime", None)
    bud = getattr(recipe, "budget", None)
    moe = getattr(recipe, "moe", None)

    if rt is not None:
        if getattr(rt, "alloc_conf", ""):
            # Must be set BEFORE torch initialises or it does nothing at all.
            # In a child process the environment is simply correct at exec
            # time; in-process we would be racing our own import graph.
            tr.env["PYTORCH_CUDA_ALLOC_CONF"] = rt.alloc_conf
            agree("runtime.alloc_conf", rt.alloc_conf)
        if getattr(rt, "load_in_4bit", False):
            # WRITTEN UNCONDITIONALLY, and the reason is the ladder: the
            # recipe wins. The env var is transport to the legacy --pipeline
            # child, not an override channel - an ambient export must not
            # silently beat the document the recipe's author wrote. Whoever
            # wants env-over-recipe says so with --env-wins, which folds the
            # env into the recipe BEFORE translate ever sees it.
            tr.env["MSMOE_LOAD_IN_4BIT"] = "1"
            agree("runtime.load_in_4bit", True)
        if getattr(rt, "direct_load", False):
            tr.env["MSMOE_DIRECT_LOAD"] = "1"
            agree("runtime.direct_load", True)
        # `is not None`, NOT truthiness. `use_vllm: false` in a recipe is a
        # deliberate "plain transformers on this box" and has to beat an
        # MSMOE_VLLM=1 in the environment; a truthiness test would silently
        # drop it and hand the recipe's author the opposite of what they
        # wrote. _env_bool already reads "0" as false.
        if getattr(rt, "use_vllm", None) is not None:
            tr.env["MSMOE_VLLM"] = "1" if rt.use_vllm else "0"
            agree("runtime.use_vllm", bool(rt.use_vllm))
        if getattr(rt, "hardware_tier", ""):
            tr.env["MSMOE_TIER"] = rt.hardware_tier
            agree("runtime.hardware_tier", rt.hardware_tier)
        if getattr(rt, "precision", "") not in ("", "float16"):
            tr.refusals.append(
                f"runtime.precision={rt.precision!r} cannot be honoured - the "
                f"stitch and router stages assume float16 weights")

    if bud is not None and getattr(bud, "target_steps", None):
        # WRITTEN UNCONDITIONALLY, same ladder as load_in_4bit above: the
        # recipe wins, the env var is transport to the legacy child, and
        # --env-wins is the deliberate way to make the environment beat the
        # recipe. (It folds the env into the recipe first, so the value that
        # arrives here is already the winner's.)
        tr.env["MSMOE_TARGET_STEPS"] = str(bud.target_steps)
        agree("budget.target_steps", bud.target_steps)

    if moe is not None:
        dense = getattr(moe, "dense_layers", "auto")
        if dense != "auto":
            tr.env["MSMOE_DENSE_LAYERS"] = ",".join(str(x) for x in dense)
            agree("moe.dense_layers", dense)

    if dryrun:
        tr.env["MSMOE_DRYRUN"] = "1"

    gates = getattr(recipe, "gates", None)
    if gates is not None and getattr(gates, "main_evals", "") == "manual":
        # The honest refusal, and the original one: the pipeline runs end to
        # end with no stage boundary a gate could pause at. Keeping it named
        # is what makes "the list is empty" mean something later.
        tr.refusals.append(
            "gates.main_evals='manual' cannot be honoured - the build runs end "
            "to end with no boundary a gate could pause at. Run "
            "`ms-moe-maker eval` yourself after the build instead.")

    return tr
