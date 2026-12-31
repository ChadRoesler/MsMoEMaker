"""Ms.MoE Maker — build targeted Mixtures of Experts from a recipe.

    ms-moe-maker validate recipe.yaml     structure only; no GPU, no network
    ms-moe-maker build    recipe.yaml     full pipeline → GGUF
    ms-moe-maker smoke    recipe.yaml     does the artifact generate at all?
    ms-moe-maker eval     recipe.yaml     routing + quality; dead-expert flag
    ms-moe-maker describe                 one line of JSON, zero side effects

Add --json to any build to get JSON Lines events on stdout and prose on
stderr. That is the stream seren-theatre's stagehand consumes, and it is
declared in _describe.EVENTS as a wire contract: unknown event kinds must be
ignored, so adding one is not breaking, removing or renaming one is.

Each stage is overridable in the recipe (custom scripts).  We provide the
floor; if you want to do your own thing you can replace the stage call with
your own script and pass the path in the recipe's `smoke:` or `eval:` dict.

"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .box import describe as _d
from .box import hardware


def _box_defaults():
    """The layers this install would apply, and what each one sets.

    Reading two small yamls is a READ, not a side effect, so --describe keeps
    its promise. `keys` is provenance: dotted key -> the file that last set it,
    which is the difference between showing a number and explaining it.
    """
    try:
        from .config import defaults as _defaults
        resolved, prov, warns = _defaults.resolve()
        digests = _defaults.file_digests()
        layers = [{"label": label, "path": path,
                   "present": path in digests,
                   "sha256": digests.get(path, "")}
                  for label, path in _defaults.layer_paths()]
        return {"layers": layers, "keys": prov,
                "blocks": sorted(resolved), "warnings": list(warns)}
    except Exception:
        return {"layers": [], "keys": {}, "blocks": [], "warnings": []}


def _box_registry_errors():
    """Entry-point load failures from the pluggable registries.

    A third-party corpus kind or validator that fails to import is exactly the
    thing a person needs told, and it is invisible in the lists above: a kind
    that did not load simply is not there, which looks identical to one that
    was never installed. Carried in --describe so a consumer forking the
    documented command learns about it too, instead of only the callers that
    reach into the package.

    (The reasoning table reports its own problems under `reasoning.warnings`,
    which predates this key and stays where it is.)
    """
    errs = []
    for mod, label in (("data.corpus", "corpus kind"), ("config.validators", "validator")):
        try:
            m = __import__(f"ms_moe_maker.{mod}", fromlist=[mod])
            errs.extend(f"{label} registry: {e}" for e in m.load_errors())
        except Exception as exc:  # noqa: BLE001
            errs.append(f"{label} registry unavailable: {exc}")
    return errs


def _box_validators():
    """The validator registry this install offers.

    Same defensiveness as _box_tiers and _box_reasoning: --describe promises
    exit 0 and one line of JSON, so a broken third-party validator entry point
    degrades to an empty list rather than taking the contract down.
    """
    try:
        from .config import validators as _v
        return _v.describe()
    except Exception:
        return []


def _box_knobs():
    """What every resolved-config field means, as rows.

    Same shape as `kinds` and `validators` beside it - {name, summary,
    derived_from} - so a front-end reads all three the same way. Backstage is
    the consumer this is for; the PLAYBILL reads the copy stamped into the run
    manifest instead, because a viewer looking at an archived run has no
    installed ms-moe-maker to ask.

    Same defensiveness as every other _box_* helper: --describe promises exit 0
    and one line of JSON, so a glossary that somehow fails to import degrades
    to an empty list rather than taking the contract down.
    """
    try:
        from .config import knobs as _k
        return _k.describe()
    except Exception:
        return []


def _box_reasoning():
    """Tag styles and model families this install knows about.

    The shaping moved into reasoning.describe(), so this is now a caller like
    any other. It used to be hand-rolled here, which made --describe and
    Backstage's craft form two independent renderings of one registry - the
    same two-implementations-of-one-format bargain seren-theatre's manifest
    contract test exists to police, except nothing was policing this one.
    """
    try:
        from .config import reasoning as _rz
        return {**_rz.describe(), "warnings": _rz.load_errors()}
    except Exception:
        return {"styles": [], "families": [], "warnings": []}


def _box_tiers():
    """Tier names this install offers, floor + whatever the box adds.

    Defensive to a fault because it runs at import time and feeds --describe,
    which promises exit 0 and one line of JSON. A broken defaults file must
    degrade to the floor, never take the contract down with it.
    """
    try:
        from .config import defaults as _defaults
        box, _, _ = _defaults.resolve()
        table, _ = hardware.merge_tiers(box.get("tiers"))
        return sorted(table)
    except Exception:
        return sorted(hardware.TIERS)

# ── allocator policy, set BEFORE anything can initialise CUDA ─────────────
#
# On unified memory the caching allocator's RESERVATION is host RAM. Torch's
# default segment policy strands blocks it cannot reuse, and a MoE decode loop
# - many small gathers of varying token counts, per expert, per layer, per
# step - fragments it badly. Measured on a GB10: 106.6 GB reserved to hold
# 6.4 GB of live tensors, a 16x balloon, 100 GB of it doing nothing. On a
# discrete GPU that is invisible; here it is subtracted from the OS, and the
# OOM killer starts reaping 640 kB daemons because they are the only thing it
# can see.
#
# expandable_segments lets a segment grow instead of stranding blocks. It has
# to be in the environment before the first CUDA allocation, which is why it
# lives at import time in the entry point rather than in eval.py.
#
# An existing value always wins: this is a default, not a mandate.
if not os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def _version() -> str:
    """The installed version, not a literal. This used to be a hardcoded "1.0"
    sitting next to a setuptools-scm dynamic version in pyproject.toml, which
    is two answers to one question."""
    try:
        from ._version import version  # written by setuptools-scm
        return str(version)
    except Exception:
        try:
            from importlib.metadata import version as _v
            return _v("ms-moe-maker")
        except Exception:
            return "0.0.0.dev0"


# ── helpers ──────────────────────────────────────────────────────────────────

def _force_utf8_stdio():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


# (The _Tee class used to live here - a two-stream writer nobody called. The
# two-channel contract is owned by events.py: Events.say for prose, Events.emit
# for the JSON stream. A second implementation of that question is a second
# place for it to drift.)


def _box_templates():
    """The template names this install offers, from the registry, not a copy.

    Same defensiveness as every other _box_* helper: --describe promises exit 0
    and one line of JSON, so a registry that somehow fails to import degrades
    to the historical list rather than taking the contract down.
    """
    try:
        from .config import templates as _t
        return sorted(_t.TEMPLATES)
    except Exception:
        return ["code", "dnd", "math", "culinary"]


def _box_gates():
    """The gate modes, from recipe.GATE_MODES rather than a hardcoded copy.

    This dict used to hold the literal ["auto", "manual", "skip"] beside the
    module that defines those words - a second source of truth, the exact
    mistake the verbs/stages/kinds keys were merged to fix.
    """
    try:
        from .config import recipe as _r
        return list(_r.GATE_MODES)
    except Exception:
        return ["auto", "manual", "skip"]


def _box_stages():
    """The stage vocabulary this pipeline runs, in execution order.

    WHY THIS KEY IS HERE AND NOT IN box/describe.py, WHICH OWNS THE VERBS.
    That module is stdlib-only on purpose - it has to answer on a half-installed
    tool - so it cannot import run.stages, and a hand-typed copy of the stage
    list over there would be the second-source-of-truth mistake `COMMANDS` was
    moved out of THIS file to fix. run.stages builds its own payload beside the
    constants it describes; this asks for it, exactly as `kinds` and
    `validators` ask their registries.

    Same defensiveness as _box_corpus_kinds, and it is not theoretical here:
    run/stages.py is stdlib-only, but importing it runs run/__init__.py, which
    imports the builder. A missing heavy dep degrades this to an empty list
    rather than taking `--describe` down - which is the one moment the contract
    most has to hold.
    """
    try:
        from .run import stages as _s
        return _s.describe()
    except Exception:
        return []


def _box_corpus_kinds():
    """The corpus registry as ROWS, for --describe and Backstage's craft form.

    Matches `validators` beside it in the payload and `recipe.DESCRIBE`'s key
    of the same name, which was already the rich shape. This key used to be
    bare names, so one package shipped two payloads that both called something
    `kinds` and meant different things - and a consumer building a form off the
    CLI's copy got words with no summary and no `requires` to render.

    Names stay one comprehension away: [k["name"] for k in kinds].
    """
    try:
        from .data import corpus
        return corpus.describe()
    except Exception:
        return []


# ONE SOURCE OF TRUTH, AND MERGED RATHER THAN RETYPED.
#
# There used to be three lists of verbs that disagreed: this dict said five,
# `_describe.COMMANDS` said three, and the module docstring said "Three verbs".
# _describe is canonical - it is stdlib-only by design so it can answer on a
# half-installed tool, and stagehand reads it to check which contract version
# the thing it forked speaks.
#
# The first fix rebuilt this dict by naming _describe's keys ONE BY ONE, and
# promptly dropped `requires` - a published contract key that release CI
# asserts. Hand-copying a subset of a source of truth is not using the source
# of truth, it is making a second one that starts out correct.
#
# So: start from _describe.DESCRIBE whole, then add the keys that only the
# installed CLI can answer. A key added over there can never be lost here.
DESCRIBE = {
    **_d.DESCRIBE,
    "version": _version(),
    "kinds": _box_corpus_kinds(),
    "gates": _box_gates(),
    "templates": _box_templates(),
    # THE TIERS THIS INSTALL ACTUALLY HAS, not the ones the source ships. A box
    # can add or redefine a tier from its defaults file, and --describe is how
    # Starwright and Theatre find out what a machine offers - reporting the
    # built-in floor there would describe a different install than the one
    # answering. Reading two small yamls is a read, not a side effect.
    "tiers": _box_tiers(),
    # WHAT THIS BOX PRESETS, so a front-end can show a machine's configuration
    # without re-implementing the merge. Same defensiveness as _box_tiers: a
    # broken file degrades to "nothing configured", never to a broken contract.
    "defaults": _box_defaults(),
    "reasoning": _box_reasoning(),
    # THE VALIDATOR REGISTRY, WHICH SAID IT WAS HERE AND WAS NOT.
    # validators.describe()'s own docstring reads "for --describe and
    # Backstage's craft form", and it reached the craft form only because
    # seren-theatre imported the module directly rather than asking this
    # command. A consumer that has to reach into the package to learn what the
    # box offers is a consumer that breaks every time the package moves - and
    # `--describe` exists precisely so nobody has to.
    "validators": _box_validators(),
    # WHAT THE NUMBERS IN A RUN MEAN. Keyed to the fields build_fingerprint
    # emits, which is what the manifest's `resolved` block carries - so the
    # same sentences explain a live install here and an archived run there.
    "knobs": _box_knobs(),
    "registry_errors": _box_registry_errors(),
    "modes": list(_d.EVAL_MODES),
    # WHAT A BUILD ACTUALLY DOES, stage by stage, with the directory each one
    # leaves behind. Published for the same reason `events` is: a front-end
    # drawing a run's shape should not have to hardcode our pipeline, and a
    # reader confronting an archived run should be able to ask this install what
    # its stage ids and artifact directories mean instead of guessing from
    # names. seren-theatre had a hardcoded copy of the artifact names and it
    # went stale the moment they were renamed off `fraunkenstein_`.
    "stages": _box_stages(),
}


# ── the verbs ────────────────────────────────────────────────────────────────────────────
#
# The command implementations live in ms_moe_maker/cli/, one module per verb;
# the entry point keeps argparse and this dispatch table. _print_eval_report
# and _defaults_template_body are re-exported because tests (and any external
# caller) historically imported them from __main__.
from .cli import (_cmd_build, _cmd_bundle, _cmd_coil, _cmd_corpus, _cmd_curves,
                  _cmd_deltas, _cmd_eval, _cmd_export, _cmd_init,
                  _cmd_llama_cpp, _cmd_loop_train, _cmd_loop_venv, _cmd_smoke,
                  _cmd_validate, _print_eval_report, _defaults_template_body)


# The dispatch table, at module scope so it is one definition rather than a
# local that only main() can see. `describe` is handled before argparse (zero
# side effects, per the Starwright contract) so it has no entry here - which is
# the one asymmetry, and it is asserted in the tests rather than assumed.
COMMAND_HANDLERS = {
    "init": _cmd_init,
    "build": _cmd_build,
    "corpus": _cmd_corpus,
    "curves": _cmd_curves,
    "smoke": _cmd_smoke,
    "eval": _cmd_eval,
    "validate": _cmd_validate,
    "export": _cmd_export,
    "bundle": _cmd_bundle,
    "deltas": _cmd_deltas,
    "coil": _cmd_coil,
    "loop-venv": _cmd_loop_venv,
    "loop-train": _cmd_loop_train,
    "llama-cpp": _cmd_llama_cpp,
}


def main(argv=None):
    _force_utf8_stdio()
    
    # --describe scanned before argparse for zero-side-effects.
    if "--describe" in (argv or sys.argv):
        print(json.dumps(DESCRIBE))
        return 0

    # Load `.env` (HF_TOKEN, HF_HOME, MSMOE_*) before anything touches the
    # network or the config. The shell still wins over the file, so an
    # explicit export or `huggingface-cli login` always takes precedence.
    from .box.dotenv import load_dotenv
    load_dotenv()
    
    ap = argparse.ArgumentParser(
        prog="ms-moe-maker",
        description="Ms.MoE Maker — build targeted Mixtures of Experts from a recipe.",
    )
    ap.add_argument("command", nargs="?", default="build",
                    choices=list(_d.COMMANDS),
                    help="command to run (default: build)")
    ap.add_argument("recipe", nargs="?", help="path to recipe .yaml or .json")
    # TWO MEANINGS, TWO FLAGS. --dryrun used to do both jobs badly: _cmd_build
    # printed a plan and returned 0 before ever calling the pipeline, while
    # run_pipeline's own signature documents dryrun as "run on the smallest
    # rung for structural testing" and config reads MSMOE_DRYRUN the same way.
    # So the flag that was supposed to select a cheap REAL build instead
    # guaranteed no build happened, and the smallest-rung path was unreachable
    # from the CLI entirely.
    #
    #   --plan    resolve everything, run nothing. No torch, no GPU, exit 0.
    #   --dryrun  a real build on the smallest rung. Needs torch, like a build.
    ap.add_argument("--plan", action="store_true",
                    help="resolve config and stages, run nothing (no GPU)")
    # THE FILE THAT MAKES A RECIPE PORTABLE AGAIN. Defaults normally come from
    # this box (~/.msmoe/defaults.yaml), which is the point - but it also means
    # the same recipe can build differently in two places. Point at an explicit
    # file to reproduce someone else's run, or to pin a build in CI.
    ap.add_argument("--defaults-template", action="store_true",
                    dest="defaults_template",
                    help="init: write a commented defaults file for this box "
                         "(default: ~/.msmoe/defaults.yaml)")
    ap.add_argument("--defaults", metavar="PATH", default=None,
                    help="defaults file to layer under the recipe "
                         "(default: packaged, then ~/.msmoe/defaults.yaml)")
    ap.add_argument("--offline", action="store_true",
                    help="skip reachability checks (no network calls)")
    ap.add_argument("--dryrun", action="store_true",
                    help="real build on the smallest rung (still needs torch)")
    ap.add_argument("--force", action="store_true",
                    help="redo existing artifacts")
    # THE MISSING MIDDLE. --force redoes all N experts and there was nothing
    # between that and "delete one specialist by hand" - which retrained the
    # expert for hours and then had the stitch skip, because the stitch only
    # compared expert NAMES. The retrain was discarded, the previous model was
    # exported, and the build said 8/8. --only is the README's "retrain one
    # and re-splice" as an actual command, and the stitch now declines on its
    # own when a specialist changes under it.
    #
    # Repeatable AND comma-separated: the first is what a script generates,
    # the second is what a person types.
    ap.add_argument("--only", action="append", metavar="EXPERT", default=None,
                    help="build: retrain exactly these experts (repeatable, "
                         "or comma-separated) and re-splice; every other "
                         "expert self-skips. Not combinable with --force.")
    # THE FLAG THAT WAS MISSING. _describe.EVENTS declares a JSON Lines wire
    # vocabulary and calls renaming an event a breaking change - but there was
    # no --json argument at all, so argparse rejected it with exit 2. Since
    # seren-theatre's stagehand forks the literal documented command
    # `ms-moe-maker build <recipe> --json`, every Theatre-driven build died at
    # argument parsing. Events was even imported here and never used.
    ap.add_argument("--json", action="store_true",
                    help="JSON Lines events on stdout, prose on stderr")
    ap.add_argument("--pipeline", dest="pipeline",
                    help="fork this legacy pipeline script instead of the "
                         "in-package builder")
    ap.add_argument("--pipeline-timeout", dest="pipeline_timeout", type=int,
                    default=0,
                    help="build: kill a --pipeline child that produces no "
                         "output for this many seconds (default: the "
                         "manifest's stale window, 15 minutes)")
    ap.add_argument("--target-steps", dest="target_steps", type=int, default=0,
                    help="build: override budget.target_steps for THIS run "
                         "(0 = the recipe's)")
    ap.add_argument("--load-in-4bit", dest="load_in_4bit",
                    action="store_true", default=None,
                    help="build: force 4-bit training for this run")
    ap.add_argument("--no-load-in-4bit", dest="load_in_4bit",
                    action="store_false",
                    help="build: force plain training for this run")
    ap.add_argument("--env-wins", action="store_true",
                    help="build: let exported MSMOE_* levers beat the recipe "
                         "(default: the recipe wins; CLI flags beat both)")
    ap.add_argument("--python", dest="python", default=None,
                    help="interpreter that runs the pipeline (default: ours). "
                         "The trainer lives in whatever venv has torch; this "
                         "CLI does not have to.")
    
    # Smoke args
    # Default 0, not the real default: it is the only way to tell "the user
    # did not say" from "the user asked for the same number", and the recipe
    # has to win when they did not say.
    ap.add_argument("--tokens", type=int, default=0,
                    help="smoke test token count (default: the recipe's, or 48)")
    ap.add_argument("--timeout", type=int, default=0,
                    help="smoke timeout in seconds (default: the recipe's, or 300)")
    
    # init args
    ap.add_argument("--template", dest="template", default="",
                    help="start from a template (see `describe`)")
    ap.add_argument("-o", "--output", dest="output", default="-",
                    help="write here instead of stdout")

    # Eval args
    # SLICED BY QUESTION, NOT BY MODEL. This used to be expert|moe|all, which
    # asks "which model do I run" - but the two things worth knowing are
    # separate questions: does the router prefer each expert on its own ground
    # (routing, the dead-expert claim), and does the thing answer well
    # (quality, which needs an answer key only the corpus author has).
    # Default is empty so the recipe's eval.mode wins unless overridden here.
    ap.add_argument("--prune", action="store_true",
                    help="corpus: WRITE a pruned copy next to the original "
                         "(never in place). Without it, only propose.")
    ap.add_argument("--per-repo-cap", dest="per_repo_cap", type=int, default=0,
                    help="corpus: max docs per repo when pruning (default 20)")
    # Bundle args
    # NOT `-o`. That short flag already belongs to corpus\'s --output, and
    # argparse refuses the duplicate at import - which would have taken every
    # verb down, not just this one.
    ap.add_argument("--out", dest="out", default=None,
                    help="bundle: where to write the .zip "
                         "(default: <recipe name>.zip). deltas: where to "
                         "write the archive (default: <output_root>/msmoe_deltas)")
    ap.add_argument("--materialize", action="store_true",
                    help="deltas: re-derive the trained MoE from an archive "
                         "instead of packing one (the positional is the "
                         "archive dir). Needs the [train] extra.")
    ap.add_argument("--gguf", action="store_true",
                    help="deltas --materialize: also run the GGUF export "
                         "after re-deriving")
    # Coil args - the search loop's direction, bar and budget.
    ap.add_argument("--target-enrichment", type=float, default=None,
                    help="coil: climb quality - mean enrichment to reach "
                         "(pulls router steps, then the mix)")
    ap.add_argument("--tighten-width", type=float, default=None,
                    help="coil: walk expert_ffn_width down to this value "
                         "while enrichment holds the floor")
    ap.add_argument("--enrichment-floor", type=float, default=1.2,
                    help="coil --tighten-width: routing must stay at least "
                         "this strong (default 1.2)")
    ap.add_argument("--max-coils", type=int, default=5,
                    help="coil: most turns the loop may take (default 5)")
    ap.add_argument("--coil-dir", dest="coil_dir", default="coils",
                    help="coil: where coil recipes and coil.json go "
                         "(default: coils/)")
    ap.add_argument("--loop-adapters", dest="loop_adapters", default="",
                    help="coil: comma-separated trained loopwise adapter ids "
                         "to try, LAST rung of the quality ladder - each one "
                         "replaces the base, so everything downstream "
                         "retrains")
    ap.add_argument("--make", dest="make", action="store_true",
                    help="loop-venv: create the loopwise venv (loopwise + "
                         "ms-moe-maker + accelerate)")
    ap.add_argument("--venv-dir", dest="venv_dir", default="",
                    help="loop-venv: where the venv lives - created there "
                         "with --make and REMEMBERED, or checked there. "
                         "Default: ~/.msmoe/venvs/loopwise")
    ap.add_argument("--dir", dest="dir", default="",
                    help="llama-cpp --make / loop-train: where the clone "
                         "lives - cloned there and REMEMBERED, or used "
                         "there. Default: ~/.msmoe/llama.cpp (llama-cpp), "
                         "~/.msmoe/loopwise (loop-train)")
    ap.add_argument("--repo", dest="repo", default="",
                    help="llama-cpp --make / loop-train: the repo to clone "
                         "(llama-cpp default ggml-org/llama.cpp - the "
                         "NVIDIA fork's Dory2/loop work is shan18/llama.cpp; "
                         "loop-train default demartinogiuseppe/loopwise)")
    ap.add_argument("--branch", dest="branch", default="",
                    help="llama-cpp --make / loop-train: the branch to use "
                         "(e.g. nemotron-academia on shan18/llama.cpp; "
                         "pin loopwise with e.g. v0.1.4 to match the venv)")
    ap.add_argument("--cpu", dest="cpu", action="store_true",
                    help="llama-cpp --make: plain build, no -DGGML_CUDA=ON")
    ap.add_argument("--model", dest="model", default="",
                    help="loop-train: the base to loop (default: the "
                         "recipe's base; a local dir - e.g. the "
                         "abliterated_base - trains on that instead)")
    ap.add_argument("--steps", dest="steps", type=int, default=2000,
                    help="loop-train: training steps (default 2000)")
    ap.add_argument("--lr", dest="lr", type=float, default=2e-4,
                    help="loop-train: learning rate (default 2e-4)")
    ap.add_argument("--seed", dest="seed", type=int, default=0,
                    help="loop-train: the training seed")
    ap.add_argument("--dataset", dest="dataset", default="",
                    help="loop-train: HF dataset id (e.g. "
                         "HuggingFaceFW/fineweb-edu); else uptrain's "
                         "default wikitext")
    ap.add_argument("--dataset-config", dest="dataset_config", default="",
                    help="loop-train: HF dataset config (e.g. sample-10BT)")
    ap.add_argument("--text-file", dest="text_file", default="",
                    help="loop-train: plain-text training file instead of "
                         "an HF dataset")
    ap.add_argument("--prelude", dest="prelude", type=int, default=None,
                    help="loop-train: override the probe's prelude layers")
    ap.add_argument("--coda", dest="coda", type=int, default=None,
                    help="loop-train: override the probe's coda layers")
    ap.add_argument("--core-layers", dest="core_layers", type=int,
                    default=None,
                    help="loop-train: override the probe's core layers")
    ap.add_argument("--max-iters", dest="max_iters", type=int, default=None,
                    help="loop-train: override the probe's iterations")
    ap.add_argument("--fp16", dest="fp16", action="store_true",
                    help="loop-train: fp16 frozen weights instead of bf16 "
                         "(GPUs without fast bf16)")
    ap.add_argument("--smoke", dest="smoke", action="store_true",
                    help="loop-train: a few steps on a tiny random model, "
                         "CPU, no download - checks the venv + clone "
                         "before the real run")
    ap.add_argument("--with-data", dest="with_data", action="store_true",
                    help="bundle: include the synth corpora. Off by default "
                         "because a corpus runs to gigabytes and a surprise "
                         "download is a worse gift than a small bundle.")
    ap.add_argument("--deltas", action="store_true",
                    help="bundle: include the delta archive (base + adapters "
                         "+ trained router gate) under data/deltas/")
    ap.add_argument("--notes", default=None,
                    help="bundle: a markdown file to carry along - what this "
                         "recipe is for, what you already tried, which knob "
                         "you would move first.")
    ap.add_argument("--mode", dest="eval_mode",
                    choices=list(_d.EVAL_MODES), default="",
                    help="eval mode (default: the recipe's eval.mode, or all)")
    
    a = ap.parse_args(argv)
    
    if a.command == "describe":
        print(json.dumps(DESCRIBE))
        return 0
    
    # init invents a recipe rather than reading one, so it is the other verb
    # that does not want a path. loop-venv and llama-cpp manage environments
    # instead of builds, so they want no path either.
    if not a.recipe and a.command not in ("describe", "init", "loop-venv",
                                          "llama-cpp"):
        ap.error(f"'{a.command}' requires a recipe path")
    
    handler = COMMAND_HANDLERS.get(a.command)
    if handler is None:
        ap.error(f"unknown command: {a.command}")
    
    return handler(a)


if __name__ == "__main__":
    raise SystemExit(main())
