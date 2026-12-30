"""Recipe → PipelineConfig bridge with auto-fill from hardware tier.

Takes a Recipe dataclass (possibly minimal — just experts) and fills in
sensible defaults from the target hardware tier.  The result is a single
frozen config that every pipeline module can consume.

Env vars from MSMOE_* and MSMOE_* override recipe values, so a human or
seren-theatre can still tweak behaviour without editing files.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

from ..box import hardware
from . import reasoning as _reasoning


# ── what we can actually stitch ────────────────────────────────────────────────
#
# stitch.py builds a Qwen2MoeConfig and router.py loads a Qwen2MoeForCausalLM.
# The FINE-TUNE half is generic - AutoModelForCausalLM will happily train a
# Llama or a Mistral specialist - which is exactly what makes this dangerous:
# a non-Qwen base gets all the way through corpus collection and EVERY
# specialist, hours of GPU, and then dies at stage 4 when a Qwen MoE skeleton
# cannot be built out of Llama checkpoints.
#
# So the supported set is declared here and checked by `validate`, which runs
# on a laptop with no GPU. Refusing in two seconds beats refusing after four
# hours, and "we cannot do this yet, here is what we can do" is the kind
# version of the same answer.
#
# Adding an architecture means adding its MoE config/model classes to stitch
# and router; this list is the promise, not the wish.
SUPPORTED_MOE_ARCHS: Dict[str, str] = {
    "qwen2": "Qwen2MoeConfig / Qwen2MoeForCausalLM",
}

# Substrings that identify a base model as belonging to a supported family.
# Matched case-insensitively against the model id, because that is all we have
# before anything is downloaded - `validate` deliberately touches no network.
SUPPORTED_BASE_HINTS: Dict[str, str] = {
    "qwen": "qwen2",
}

# ── reasoning tag styles & families ───────────────────────────────────────────
#
# THE TABLE MOVED TO A FILE. It used to be two dicts here with a comment saying
# they mirrored `reasoning.yaml` - which is two sources of truth for one fact,
# declared as intent, and they had already drifted: the yaml knew DeepSeek V4
# and Llama 3.3, the Python knew QwQ, and neither knew what the other did.
#
# `reasoning.py` owns it now, loads it from a layered yaml, and keeps a
# one-entry floor so a missing file cannot take a build down. Nothing here
# holds a copy. See that module for why this is a file at all: a wrong tag
# style is a silent wrong answer, not a crash.
from .reasoning import ReasoningStyle, ReasoningFamily  # noqa: F401  (re-export)


def reasoning_table(recipe=None):
    """(styles, families) for this box. Warnings are surfaced by recipe.load.

    `recipe` is accepted for signature symmetry with the lookups beside it and
    deliberately ignored: reasoning.load reads the box's own files, not the
    recipe's resolved defaults. Callers pass it so a future per-recipe table
    has a place to come from without every call site being edited.
    """
    styles, families, _ = _reasoning.load()
    return styles, families


def reasoning_type_of(recipe, base_id: Optional[str] = None) -> str:
    """The reasoning STYLE key a base model uses, or '' for a plain base.

    base_kind=nonreasoning -> ''; reasoning -> the family's style, else 'xml';
    auto -> sniff the id against the families table. `base_id` is the RESOLVED
    base - sniffing `recipe.base` instead is how a box default pointing a size
    at an R1 distill built with the whole think-block pipeline silently off
    (or on, for a base that _resolve_base then swapped away).
    """
    styles, families = reasoning_table(recipe)
    return _reasoning.style_for_base(
        base_id or getattr(recipe, "base", "") or "",
        getattr(recipe, "base_kind", "auto"),
        styles, families)


def reasoning_style_of(recipe, base_id: Optional[str] = None) -> Optional[ReasoningStyle]:
    """The ReasoningStyle, or None for a non-reasoning base."""
    styles, _ = reasoning_table(recipe)
    return styles.get(reasoning_type_of(recipe, base_id))


def is_reasoning_base(recipe, base_id: Optional[str] = None) -> bool:
    """Does this recipe's base model want reasoning handling?"""
    return reasoning_type_of(recipe, base_id) != ""


def reasoning_style_of_config(config) -> Optional[ReasoningStyle]:
    """The style a RUN writes and reads, rebuilt from the resolved config.

    The delimiters are stamped INTO PipelineConfig at build time rather than
    looked up later, so a run keeps reading traces with the same tags it wrote
    them with even if the box's table is edited mid-build - and so the tags
    land in build_fingerprint, where changing your reasoning table correctly
    counts as changing the build.
    """
    if not getattr(config, "reasoning_open", "") or \
            not getattr(config, "reasoning_close", ""):
        return None
    return ReasoningStyle(
        name=getattr(config, "reasoning_type", "") or "reasoning",
        open=config.reasoning_open, close=config.reasoning_close,
        interwoven=bool(getattr(config, "reasoning_interwoven", False)))


def templates_for(recipe, expert_name: str) -> str:
    """The question-templates path for one synth expert ('' = generic default)."""
    for e in getattr(recipe, "experts", None) or []:
        if getattr(e, "name", "") == expert_name:
            src = getattr(e, "source", None)
            return getattr(src, "templates", "") or ""
    return ""


def teacher_for(recipe, config, expert_name: str) -> str:
    """The teacher model for one GENERATED expert (synth / tools / reasoning).

    Priority: the source's `teacher` field > the reasoning default (when the
    expert is `reasoning: true`) > the generic synth teacher. `source.teacher`
    was declared and validated for the whole life of the synth pipeline and
    then never read — this is the threading that makes it real.
    """
    for e in getattr(recipe, "experts", None) or []:
        if getattr(e, "name", "") == expert_name:
            src = getattr(e, "source", None)
            t = getattr(src, "teacher", None) if src else None
            if t:
                return t
            if getattr(src, "reasoning", False):
                return config.reasoning_teacher or config.teacher_model
            break
    return config.teacher_model


def examples_for(recipe, config, expert_name: str) -> int:
    """The trace count for one GENERATED expert: source.examples wins, else the
    run's resolved synth default. `examples` was declared, validated, and never
    read — same family as `teacher` above, fixed the same way."""
    for e in getattr(recipe, "experts", None) or []:
        if getattr(e, "name", "") == expert_name:
            src = getattr(e, "source", None)
            asked = getattr(src, "examples", -1) if src else -1
            if asked is not None and asked > 0:
                return int(asked)
            break
    return config.num_agent_samples


# ── what a BUILD is, as opposed to what a RECIPE is ───────────────────────────
#
# `recipe_id` hashes the recipe. It excludes `runtime`, so it has never
# identified a build - two boxes could always produce different artifacts from
# the same id. The defaults layer made that gap load-bearing: the values that
# decide what gets trained now legitimately live in a file the recipe never
# mentions, so "same recipe" stopped implying "same build" in the normal case
# rather than the exotic one.
#
# `build_id` closes it. It hashes the RESOLVED config - everything that
# actually determines an artifact, after every layer has had its say.
#
# FAIL CLOSED. The fingerprint is every PipelineConfig field MINUS an explicit
# exclusion list, not a hand-picked list of included ones. A field added next
# year is covered by default; forgetting to add it to a list is the failure
# mode that makes a fingerprint quietly stop fingerprinting, and this codebase
# has met that bug under several other names.
_FINGERPRINT_EXCLUDE: frozenset = frozenset({
    # Identity and location, not content.
    "name",          # _auto_name embeds a timestamp
    "data_root", "output_root", "shard_cache", "hf_home", "llama_cpp_dir",
    # Flags about REDOING work, not about what the work produces.
    "force", "floor_raised",
    # Throughput. Changing how fast the teacher runs does not change what a
    # specialist learns; changing WHAT it generates does, so use_vllm,
    # vllm_quantization, vllm_max_len and teacher_max_new stay IN.
    "teacher_max_memory", "teacher_batch", "vllm_batch", "vllm_gpu_util",
    # The smoke test inspects the artifact; it does not build it.
    "gguf_smoke_prompt", "gguf_smoke_tokens", "gguf_smoke_timeout",
    "gguf_smoke_script", "gguf_degenerate_run",
})


def build_fingerprint(config) -> Dict[str, Any]:
    """Every resolved value that decides what this build produces.

    Sorted and JSON-safe, because it is hashed and also stored in the manifest
    so a resumed run can say WHICH field moved rather than only that something
    did. "The fingerprint changed" is a fact; "target_steps 400 -> 1200" is an
    answer.
    """
    out: Dict[str, Any] = {}
    for f in fields(config):
        if f.name in _FINGERPRINT_EXCLUDE:
            continue
        v = getattr(config, f.name)
        if isinstance(v, (list, tuple)):
            v = list(v)
        elif isinstance(v, dict):
            v = {str(k): v[k] for k in sorted(v)}
        out[f.name] = v
    return dict(sorted(out.items()))


def build_id(config) -> str:
    """A short stable digest of build_fingerprint(config)."""
    blob = json.dumps(build_fingerprint(config), sort_keys=True,
                      separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


# "This side did not record that field", as a value, so a comparison can be
# total. NAMED because two very different things end up in one diff and a
# reader has to be able to tell them apart: a knob somebody MOVED, and a
# field the older manifest simply never wrote down. A resume against a run
# from before a field existed reports seventy-odd of the second kind and one
# of the first, and an interface that renders those identically has buried
# the only line that mattered in a list nobody will read.
ABSENT = "(absent)"


def fingerprint_diff(old: Dict[str, Any],
                     new: Dict[str, Any]) -> List[Tuple[str, Any, Any]]:
    """(field, was, now) for every value that moved. Sorted, so it reads the
    same twice. A side that never recorded the field reports ABSENT."""
    keys = sorted(set(old) | set(new))
    return [(k, old.get(k, ABSENT), new.get(k, ABSENT))
            for k in keys if old.get(k, ABSENT) != new.get(k, ABSENT)]


# ── the router's appetite, expressed in documents ──────────────────────────────
#
# TWO NUMBERS FOR ONE FACT, AND THEY DID NOT TALK.
#
# `corpus.min_samples` is a floor on COLLECTED documents per expert, checked at
# the end of the corpus stage.  `corpus.router_mix_total` is a row count the
# ROUTER asks for hours later, split across experts, and drawn from the `.train`
# split ONLY - held-out has to stay held out or eval's routing probe narrows
# without saying so (see router.train_router for the run where that bit us).
#
# Nothing connected them.  So a recipe could collect exactly its floor, pass
# the corpus stage green, and then have the router come up SHORT of quota on
# every expert - which reads as "the gate did not learn" when the truth is
# "the gate was not fed".  That is the exact class of bug this codebase keeps
# finding: a check that reports less than it knows.
#
# One fact, one place.  Derive what the mix will ask for and let it RAISE the
# floor.  It never lowers it: a recipe that asked for more still gets more.
TRAIN_SPLIT_SHARE = 0.9   # complement of eval.held_out_fraction's default
ROUTER_DOC_MARGIN = 1.05  # rounding, dedupe, and the odd unparseable row


def router_doc_need(recipe, mix_total: int, agent_fraction: float = 0.15) -> int:
    """Documents per expert the ROUTER's mix will ask for.

    Mirrors the quota arithmetic in `router.train_router` deliberately rather
    than importing it, because that module pulls torch and this one has to stay
    laptop-safe - `validate` runs with no GPU and no transformers installed.
    If the quota math there changes, change it here; the two are pinned
    together by a test.

    Returns 0 when there is nothing to derive (no experts, no mix, or a build
    whose experts are all generated), which callers treat as "no opinion".
    """
    try:
        mix_total = int(mix_total)
    except (TypeError, ValueError):
        return 0
    if mix_total <= 0:
        return 0

    names = [getattr(e, "name", "") for e in (getattr(recipe, "experts", None) or [])]
    names = [n for n in names if n]
    if not names:
        return 0

    # The tools expert takes its slice off the top, then the rest is split
    # evenly across the remaining (collected) experts - mirroring
    # router.train_router's quota arithmetic.
    tools_name = tools_expert_name_of(recipe)
    rest = float(mix_total)
    if tools_name and tools_name in names:
        try:
            rest -= int(mix_total * float(agent_fraction))
        except (TypeError, ValueError):
            rest -= int(mix_total * 0.15)

    # The tools expert is GENERATED, not collected, so the corpus floor does
    # not govern it - only the collected experts matter here.
    collected = [n for n in names if n != tools_name]
    if not collected or rest <= 0:
        return 0
    biggest = rest / len(collected)

    # The mix is drawn from `.train`, which is the complement of whatever eval
    # holds out - so ask for the docs that make the TRAIN half big enough.
    share = 1.0 - held_out_fraction(recipe)

    return int(math.ceil(biggest / share * ROUTER_DOC_MARGIN))


def tools_expert_name_of(recipe) -> str:
    """The name of THE tools/MCP expert, or '' when there is none.

    The `tools_expert` flag sets it during parse. This fallback covers a Recipe
    built by hand rather than parsed: a synth expert literally named 'agentcore'
    is still recognised, preserving the pre-flag convention.
    """
    name = getattr(recipe, "tools_expert_name", "")
    if name:
        return name
    for e in getattr(recipe, "experts", None) or []:
        if getattr(e, "name", "") == "agentcore" and \
                getattr(getattr(e, "source", None), "kind", "") == "synth":
            return "agentcore"
    return ""


def reasoning_expert_name_of(recipe) -> str:
    """The name of THE injected reasoning expert, or '' when there is none.

    Mirrors tools_expert_name_of, fallback and all, for the same reason: parse()
    sets `reasoning_expert_name`, but a Recipe BUILT IN CODE never went through
    parse, and every test and embedder that constructs one by hand would then
    silently have no reasoning expert while its recipe dict plainly asked for
    one.

    Two differences from the tools version, both deliberate. There is no legacy
    name convention to honour (the flag and the concept arrived together), so
    the fallback reads the raw flag off the dataclass instead. And it only
    answers when an expert of that name is actually ON the list - naming an
    expert that does not exist is how a downstream `name in expert_names` check
    goes quiet instead of loud.
    """
    name = getattr(recipe, "reasoning_expert_name", "")
    if name:
        return name
    flag = getattr(recipe, "reasoning_expert", False)
    if not (flag or isinstance(flag, dict)):
        return ""
    # Local import: recipe.py imports this module (inside validate), so a
    # module-scope import here closes the loop through data/__init__.
    from .recipe import DEFAULT_REASONING_EXPERT_NAME
    want = flag.get("name") if isinstance(flag, dict) else ""
    want = str(want or DEFAULT_REASONING_EXPERT_NAME).strip()
    for e in getattr(recipe, "experts", None) or []:
        if getattr(e, "name", "") == want:
            return want
    return ""


def held_out_fraction(recipe) -> float:
    """The eval held-out fraction, resolved and clamped in ONE place.

    router_doc_need's floor math and the router's `.train` split both derive
    from this, and they have to agree or the raised floor is a lie - a recipe
    whose held-out fraction differs from the split the router actually trains
    on is the exact "two numbers for one fact" failure this module exists to
    kill. A fraction of 0.95+ leaves no train split worth training a router
    on, so it falls back to the default, mirroring the guard that used to live
    inline in router_doc_need.
    """
    held_out = getattr(getattr(recipe, "eval", None), "held_out_fraction", 0.1)
    try:
        held_out = float(held_out)
    except (TypeError, ValueError):
        return 0.1
    if 0.0 <= held_out < 0.95:
        return held_out
    return 0.1


# ONE NUMBER HERE IS WRONG FOR SOMEBODY, SO THERE ARE TWO.
#
# 256 is the cap eval has always had and it is the right size for what eval
# scores: an answer, or the next chunk of a file. A reasoning run cannot live
# inside it - the think block alone routinely runs past 256 tokens, so
# generation stops mid-thought, the answer after `</think>` is never written,
# and `reasoned` reports "does not reliably reason" about a model that reasons
# fine. 1024 buys the block AND the answer it exists to justify.
#
# Generation time is linear in this number, which is exactly why a
# non-reasoning run does not get billed for a reasoning run's headroom.
EVAL_MAX_NEW_TOKENS = 256
EVAL_MAX_NEW_TOKENS_REASONING = 1024


def eval_max_new_tokens(config, requested: int = -1) -> int:
    """The per-sample generation budget for eval. `-1` = you decide, `0` = unbounded.

    The shape that decides `-1` is whether ANYTHING in this run writes a
    thinking trace: either the base is a reasoning model (build_config stamps
    the delimiters onto the config) or an expert generates traces
    (reasoning_experts). Both spend their first few hundred tokens on the
    block before they say anything scorable.

    `0` IS RETURNED AS 0, NOT RESOLVED HERE. Unbounded means "the model
    window minus this prompt", and this function has neither a model nor a
    prompt - it is called once for the whole run, before anything is loaded.
    The harness resolves it per generation against the model it just loaded
    (see `unbounded_budget`), and every consumer downstream of that sees a
    real integer. That ordering is not decoration: the harness detects
    truncation by comparing the generated length against this budget, and
    `>= 0` is true of every generation that ever ran.

    Stray negatives still fall through to the automatic answer rather than
    generating nothing. validate() refuses them on the laptop; this is the
    belt to that pair of braces, because a spec assembled in code does not go
    through validate().
    """
    try:
        want = int(requested)
    except (TypeError, ValueError):
        want = -1
    if want > 0:
        return want
    if want == 0:
        return 0
    reasons = bool(getattr(config, "reasoning_experts", None)) or bool(
        getattr(config, "reasoning_open", "")
        and getattr(config, "reasoning_close", ""))
    return EVAL_MAX_NEW_TOKENS_REASONING if reasons else EVAL_MAX_NEW_TOKENS


def model_window(model=None, tokenizer=None, fallback: int = 4096) -> int:
    """How many tokens this model can hold at once, sanitised.

    ONE COPY, BECAUSE THE SANITISING IS THE WHOLE POINT. `model_max_length`
    is a sentinel-sized int on some tokenisers - asking it for a window
    returns something on the order of a trillion, and a budget derived from
    that asks for a trillion tokens. The teacher grew this guard first; the
    eval needed the identical one, and two copies of a guard against an
    absurd number is exactly the shape that drifts until only one of them
    still catches it.

    The model's own config is asked first because it is the honest answer;
    the tokeniser is a fallback for a bare tokeniser with no model beside it.
    """
    window = 0
    cfg = getattr(model, "config", None)
    if cfg is not None:
        try:
            window = int(getattr(cfg, "max_position_embeddings", 0) or 0)
        except (TypeError, ValueError):
            window = 0
    if not window and tokenizer is not None:
        try:
            window = int(getattr(tokenizer, "model_max_length", 0) or 0)
        except (TypeError, ValueError):
            window = 0
    if not window or window > 1_000_000:
        window = int(fallback)
    return int(window)


def answer_reserve(budget, asked) -> int:
    """Tokens held back to buy an ending. `asked` of -1 means "you decide".

    Derived rather than fixed because the right reserve scales with the
    budget: 128 tokens is most of a 512-token ceiling and a rounding error at
    8192. A quarter, floored at 64.

    NEVER MORE THAN HALF THE BUDGET. A reserve that eats the budget leaves
    nothing to think with, which converts "the answer was cut off" into "there
    was no reasoning", and the second failure is harder to see because every
    row still validates.
    """
    try:
        want = int(asked)
    except (TypeError, ValueError):
        want = -1
    ceiling = int(budget or 0)
    if want < 0:
        # An unbounded budget has no quarter to take. 256 is enough for an
        # answer whose reasoning was allowed to run as long as it liked.
        want = 256 if ceiling <= 0 else max(64, ceiling // 4)
    if ceiling > 0:
        want = min(want, max(1, ceiling // 2))
    return max(1, want)


def unbounded_budget(prompt_len: int, model=None, tokenizer=None,
                     floor: int = 64, fallback: int = 4096) -> int:
    """What a budget of `0` means, in tokens: the rest of the window.

    Never returns 0 or a negative, because both are read downstream as real
    budgets - `max_new_tokens=0` generates nothing and a negative raises. A
    prompt that already fills the window gets `floor` and will be truncated
    by the model anyway; that is a prompt problem and it reports itself.
    """
    try:
        used = int(prompt_len)
    except (TypeError, ValueError):
        used = 0
    return max(int(floor),
               model_window(model, tokenizer, fallback) - used)


# ── pipeline constants ─────────────────────────────────────────────────────────

MODEL_SIZES: Dict[str, Tuple[str, str]] = {
    # (safe base, instruct/abliterated variant).
    #
    # THESE WERE huihui-ai's ABLITERATED CODER MODELS AND THE FAMILY IS GONE.
    # Deleted upstream, not gated: only the 32B survives, and the smaller ones
    # exist solely as third-party GGUF/AWQ mirrors of weights that no longer
    # have a home. A build that had worked for months died at preflight with a
    # 404 - which reads exactly like a bad credential, because
    # huggingface_hub raises RepositoryNotFoundError for "gone" AND for "not
    # allowed". Verify the client before you believe the table is wrong; then
    # verify the table before you believe the client.
    #
    # The default is now the OFFICIAL Qwen Coder instruct line. It exists at
    # every size, it is maintained, and it is code-specialised - which is the
    # thing this tool is for. Abliteration bought refusal-free generation,
    # which matters to a companion and almost not at all to a specialist that
    # gets LoRA-tuned on code immediately afterwards; trading Coder for
    # general to keep it gives up the point to keep the garnish.
    #
    # Want different weights? `models:` in ~/.msmoe/defaults.yaml overrides any
    # of these per box, including local paths - see tools/mirror_bases.py, which
    # mirrors whatever you depend on and prints the block for you. That is the
    # actual fix for "somebody deleted my base model".
    "0.5B": ("Qwen/Qwen2.5-Coder-0.5B", "Qwen/Qwen2.5-Coder-0.5B-Instruct"),
    "1.5B": ("Qwen/Qwen2.5-Coder-1.5B", "Qwen/Qwen2.5-Coder-1.5B-Instruct"),
    "3B":   ("Qwen/Qwen2.5-Coder-3B",   "Qwen/Qwen2.5-Coder-3B-Instruct"),
    "7B":   ("Qwen/Qwen2.5-Coder-7B",   "Qwen/Qwen2.5-Coder-7B-Instruct"),
    "14B":  ("Qwen/Qwen2.5-Coder-14B",  "Qwen/Qwen2.5-Coder-14B-Instruct"),
    "32B":  ("Qwen/Qwen2.5-Coder-32B",  "Qwen/Qwen2.5-Coder-32B-Instruct"),
}

CODE_LANGUAGES: List[str] = ["Python", "C#", "PowerShell", "Shell"]

LANGUAGE_SOURCES: Dict[str, Dict[str, str]] = {
    "PowerShell": {
        "repo": "SaeedRahmani/codeparrot_github_code_powershell",
        "split": "train",
        "text_field": "code",
    },
}

DISPLAY_LANG: Dict[str, str] = {
    "python": "Python",
    "csharp": "C#",
    "powershell": "PowerShell",
    "shell": "Bash",
    "monster_manual": "Monster Manual",
    "players_handbook": "Player's Handbook",
    "dm_guide": "DMG",
    "arithmetic": "Arithmetic",
    "algebra": "Algebra",
    "geometry": "Geometry",
    "word_problems": "Word Problems",
    "ingredients": "Ingredients",
    "techniques": "Techniques",
    "cuisines": "Cuisines",
}


# ── hardware tiers ────────────────────────────────────────────────────────────
# The tier table lives in hardware.py and is imported, not re-declared. A copy
# here (`_TIER_HINTS` + `_TIER_RANK`) drifted from it: xavier's default size was
# 9B there and 7B here, and 9B is not even a MODEL_SIZES key.
#
# And hardware.TIERS is now the FLOOR, not the last word. A box can redefine a
# tier - or add one - from its defaults file, because "what is a spark" is a
# fact about a machine. Everything below asks the RECIPE for the table rather
# than reading the module global, so a build sees the box it is running on.


def tier_table(recipe=None) -> Dict[str, "hardware.TierSpec"]:
    """The tier table this recipe builds against: floor + the box's overrides.

    A recipe parsed from a dict (not loaded from a path) carries no box, which
    is deliberate - parse() is pure, so it resolves against the floor alone and
    a unit test does not inherit whoever's laptop it runs on.
    """
    return _tier_table_and_warnings(recipe)[0]


def _tier_table_and_warnings(recipe=None):
    box = getattr(recipe, "resolved_defaults", None) or {}
    return hardware.merge_tiers(box.get("tiers"))


def model_sizes(recipe=None) -> Dict[str, Tuple[str, str]]:
    """size -> (safe base id, abliterated/instruct id), floor + the box.

    A box with a local mirror, or a house-preferred checkpoint for one size,
    says so once here instead of in every recipe's `base:`.
    """
    table = dict(MODEL_SIZES)
    box = getattr(recipe, "resolved_defaults", None) or {}
    over = box.get("models")
    if not isinstance(over, dict):
        return table
    for size, spec in over.items():
        if isinstance(spec, dict):
            safe, abl = table.get(size, ("", ""))
            table[size] = (str(spec.get("safe") or safe),
                           str(spec.get("abliterated") or abl))
        elif isinstance(spec, str):
            # A bare string is the kind reading: "this size is this model."
            table[size] = (spec, spec)
    return table


@dataclass(frozen=True)
class PipelineConfig:
    """All values needed by the pipeline stages, resolved once at the top.

    Every field has a clear source: recipe value, env override, or default
    below.  Functions downstream never look at env vars or recipes — they
    read this object.
    """
    # Identity
    name: str
    size: str
    base: str
    base_safe: str
    # Abliteration (vendored Heretic core). abliterate_enabled gates the
    # `abliterate.base` stage; the rest are passed through to the Heretic
    # Settings when the stage runs.
    abliterate_enabled: bool = False
    loop_enabled: bool = False
    loop_min_saving: float = 0.10
    loop_python: str = ""
    loop_probe: bool = True
    loop_adapter: str = ""
    abliterate_n_trials: int = 200
    abliterate_seed: Optional[int] = None
    abliterate_quantization: str = "none"
    abliterate_trial_index: Optional[int] = None
    abliterate_checkpoint_action: str = "continue"
    abliterate_export: str = "merge"
    # Which Heretic modifier runs: abliteration (the classic direction
    # projection) or ara (Arbitrary-Rank Ablation, upstream 2.x's default).
    abliterate_modifier: str = "abliteration"
    # Which vendored decensoring core runs: heretic | oathburn | apostate.
    # heretic is the frozen copy every gauntlet number was measured on;
    # oathburn is its maintained fork (same knobs, same study); apostate is
    # single-shot deterministic - no study, full checkpoints only.
    abliterate_engine: str = "heretic"
    # Apostate's method when engine: apostate - diode (default, gated
    # refusal subtraction) or kcrn (closed-form key-conditional nulling).
    abliterate_apostate_method: str = "diode"
    # Whether the base is a reasoning model (thinking trace before answers).
    # Resolved once from base_kind (see is_reasoning_base); downstream prompt /
    # eval handling keys off this rather than sniffing the id again.
    reasoning: bool = False
    # Which reasoning CONVENTION this run uses ('' when nothing reasons). A key
    # into the reasoning table; the DELIMITERS themselves are stamped below.
    reasoning_type: str = ""
    # THE TAGS, RESOLVED AND CARRIED. The table is a file now, so looking the
    # style up again at eval time could read a table that was edited while the
    # build ran - a scorer splitting on different tags than the generator wrote
    # is measuring a different artifact than the one on disk. Stamping them
    # also puts them in build_fingerprint, where "I changed my reasoning table"
    # correctly counts as changing the build.
    reasoning_open: str = ""
    reasoning_close: str = ""
    reasoning_interwoven: bool = False
    # Expert names whose source carries `reasoning: true` — these get reasoning
    # traces GENERATED for them (force reasoning into a non-reasoning base)
    # instead of a scraped corpus.
    reasoning_experts: List[str] = field(default_factory=list)
    # Every generated (kind: synth) expert, whatever its shape - tools,
    # reasoning, or plain domain text. finetune keys off this to keep the full
    # chat transcript as-is instead of wrapping it in a code prompt.
    synth_experts: List[str] = field(default_factory=list)
    dryrun: bool = False
    force: bool = False

    # Data roots
    data_root: str = ""
    output_root: str = ""

    # Corpus collection
    num_code_samples: int = 100_000
    collect_token_target: float = 0.0
    chars_per_token_est: float = 3.2
    min_samples_per_expert: int = 2_000
    max_shards: int = 80
    shard_cache: str = "shard_cache"

    # Agent data
    num_agent_samples: int = 15_000
    teacher_model: str = ""
    # Default teacher for a `reasoning: true` expert. A small R1-distill base,
    # because that is the proof a small non-reasoning base can be trained into
    # a reasoner, and it runs on the same hardware tiers.
    reasoning_teacher: str = ""
    teacher_max_memory: str = "110GiB"
    teacher_batch: int = 96
    use_vllm: bool = False
    vllm_batch: int = 512
    vllm_gpu_util: float = 0.88
    vllm_max_len: int = 4096
    vllm_quantization: Optional[str] = None
    # The FALLBACK, and no longer a budget anything reads directly. Each
    # synth loop resolves its own from the recipe, falling back to this.
    teacher_max_new: int = 512
    # Small on purpose: the agent prompt carries the whole tool surface and
    # the answer is one JSON object.
    agent_teacher_max_new: int = 512
    # A whole prose answer with no think block. THE ONE THAT BIT: a truncated
    # domain generation is discarded, not trimmed, so a cap set too low here
    # silently selects for short source material instead of shortening it.
    domain_teacher_max_new: int = 512
    # Reasoning traces need headroom for think + answer, not just a tool call.
    reasoning_teacher_max_new: int = 1024
    # What happens when a generation wants more room than the above allows.
    teacher_tell_budget: bool = False
    teacher_overrun: str = "discard"
    # -1 = derived per loop from that loop's budget. Left unresolved on purpose;
    # the three budgets differ, so one number would be right for one of them.
    teacher_answer_reserve: int = -1

    # LoRA / fine-tuning
    max_seq_length: int = 2048
    lora_r: int = 64
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    load_in_4bit: bool = False
    optim: str = "adamw_torch"
    gradient_checkpointing: bool = False
    packing_strategy: str = "wrapped"
    target_modules: List[str] = field(default_factory=lambda: [
        "gate_proj", "up_proj", "down_proj"])
    attn_impl: str = "sdpa"
    per_device_batch: int = 4
    grad_accum: int = 2
    lr_lora: float = 2e-4
    specialist_save_steps: int = 200
    use_unsloth: bool = False

    # Budget
    target_steps: int = 1200
    expert_token_budget: int = 0
    warmup_steps: int = 60
    # The warmup SHAPE, so the trainer can recompute warmup against the steps
    # the corpus actually affords (warmup from target_steps could consume the
    # whole run - see finetune.py, where the real count is known).
    warmup_ratio: float = 0.05
    warmup_floor: int = 10

    # Router
    #
    # THE LEVER. The router's own step count is what decides whether a Ms.MoE
    # actually routes: measured on a 0.5B rung, 150 steps -> 1.06x enrichment,
    # 500 -> 1.16x, 1000 -> 1.23x, 2000 -> 1.34x, still climbing. Corpus
    # quality, domain contrast, expert strength and aux_loss_coef all measured
    # ~no effect. Steps = mix_total / (batch x accum) x epochs, so the defaults
    # below buy 2,000 steps. batch is 8 not 1 because the load-balancing loss
    # must see a MIXED batch to mean anything - at batch 1 every batch is one
    # domain. aux stays at Mixtral's 0.02; lowering it buys nothing and spends
    # margin against the collapse mode.
    router_mix_total: int = 16_000
    per_repo_cap: int = 20
    router_init: str = "random"
    router_init_std: float = 0.02
    seed: int = 42
    agent_mix_fraction: float = 0.15
    router_batch: int = 8
    router_accum: int = 1
    lr_router: float = 1e-4
    router_aux_loss_coef: float = 0.02
    router_epochs: float = 1.0
    gate_calib_fraction: float = 0.1
    router_grad_ckpt: bool = True

    # MoE
    experts_per_tok: int = 2
    norm_topk_prob: bool = True
    # Fraction of the anchor's FFN width the experts are projected to at
    # stitch time (1.0 = full width, the historical behaviour). Carried raw:
    # the resolved intermediate size depends on the anchor's config.json,
    # which only the stitcher reads - stamp the input, let the output fall
    # out, like every other derived field.
    expert_ffn_width: float = 1.0
    shared_expert_width: int = 1
    shared_expert_gate_fill: float = 0.02
    mlp_only_layers: List[int] = field(default_factory=list)

    # GGUF / inference
    llama_cpp_dir: str = "llama.cpp"
    gguf_smoke_prompt: str = ""
    gguf_smoke_tokens: int = 48
    gguf_smoke_timeout: int = 300
    # smoke.script: replace the built-in llama-cli smoke entirely. '' = built-in.
    gguf_smoke_script: str = ""
    gguf_degenerate_run: int = 32

    # HF cache
    hf_home: str = ""

    # Prompts
    code_prompt_templates: List[str] = field(default_factory=lambda: [
        "Write {lang}:",
        "Write a {lang} script for this.",
        "In {lang}, implement the following.",
        "Give me some {lang} code.",
        "{lang}, please:",
        "Can you write this in {lang}?",
    ])
    code_prompt_unnamed: List[str] = field(default_factory=lambda: [
        "Write code:",
        "Implement this.",
        "Here is some code:",
    ])
    code_prompt_unnamed_fraction: float = 0.25

    # Expert order
    expert_names: List[str] = field(default_factory=list)

    # The name of the tools/MCP expert, or '' when there is none. Downstream
    # stages ask "is this the tools expert" via this name instead of the
    # literal 'agentcore'.
    tools_expert_name: str = ""

    # The name of the INJECTED reasoning expert, or '' when there is none.
    # Deliberately not the same thing as `reasoning_experts` below, which is
    # every expert carrying source.reasoning: this is the ONE whose corpus is
    # built to span the roster, and builder has to tell it apart from a
    # hand-written `reasoning: true` domain expert, whose corpus must keep
    # spanning exactly one domain.
    reasoning_expert_name: str = ""

    # Hardware tier
    tier: str = "spark"

    # Eval / reporting
    #
    # The held-out fraction the split machinery actually uses, resolved once
    # so the gate's held-out split, the router's `.train` split and eval's own
    # re-split all derive from the same number (see held_out_fraction).
    eval_held_out_fraction: float = 0.1

    # True when build_config raised the corpus floor above the recipe's
    # explicit floor to feed the router mix. Recorded, never printed here:
    # build_config runs under --json too, where stdout belongs to the event
    # stream and nothing else may write to it. The CLI routes it to the prose
    # channel (see _cmd_build).
    floor_raised: bool = False


def _env_bool(key: str, default: bool) -> bool:
    v = os.environ.get(key, "")
    if not v:
        return default
    return v.lower() in ("1", "true", "yes")


def resolve_roots(size: str, dryrun: bool,
                  roots: Optional[Any] = None) -> Dict[str, str]:
    """Where a run's data and outputs live, relative to cwd.

    The recipe's `roots:` block wins when it says something; `{size}` in either
    template is substituted with the resolved size. Otherwise the historical
    defaults: named after this tool, not after the project it was carved out
    of - a user who pip-installs ms-moe-maker and runs it in their own
    directory should not find a folder called `fraunkenstein_agent_3B` in it.

    THE RECIPE BLOCK WAS DEAD. resolve_roots hardcoded msmoe_data /
    msmoe_run_{size} while recipe.roots only fed the HF cache location, so a
    recipe asking for its corpora and checkpoints somewhere else got them in
    cwd anyway - and --plan's free-space preflight measured the wrong volume.
    """
    asked_data = (getattr(roots, "data", "") or "").strip() if roots else ""
    asked_out = (getattr(roots, "output", "") or "").strip() if roots else ""
    # replace, NOT format: a literal `{` or `}` in a path is a real path, and
    # str.format raises KeyError on it. Only the one placeholder this module
    # owns gets substituted; everything else passes through untouched.
    if asked_data:
        data_root = asked_data.replace("{size}", size)
    else:
        data_root = "msmoe_data"
    if asked_out:
        output_root = asked_out.replace("{size}", size)
    elif dryrun:
        output_root = f"msmoe_dryrun_{size}"
    else:
        output_root = f"msmoe_run_{size}"
    return {"data": data_root, "output": output_root}


def _resolve_base(recipe, size: str) -> Tuple[str, str]:
    """Resolve (safe_base_id, abliterated_id) from recipe + size.

    Priority: explicit recipe.base > env override > the size's own default.
    The tier no longer contributes here: every tier maps to the same model
    family, and MODEL_SIZES is the real answer for a given size.
    """
    # 1. Explicit recipe base
    if recipe.base and recipe.base.strip():
        base = recipe.base.strip()
        safe, ablated = model_sizes(recipe).get(size, ("", ""))
        # A REASONING-FAMILY ID IS A COMPLETE ANSWER, HONOURED AS-IS. The
        # instruct/abliterated sniff below substitutes the size's coder for
        # anything that "does not look complete", which silently swapped an
        # explicit QwQ / R1-distill for a Coder - and then the build sniffed
        # reasoning from the original id anyway, so the think-block pipeline
        # was on while the model that actually trained had never emitted a
        # think block. If the id sniffs as a reasoning family, it IS the
        # checkpoint the user named; no substitution.
        styles, families = reasoning_table(recipe)
        if _reasoning.style_for_base(base, getattr(recipe, "base_kind", "auto"),
                                     styles, families):
            return base, base
        # CASE-INSENSITIVE, matching recipe.validate's substitution warning.
        # The two checks once disagreed on case - "Instruct" here, "instruct"
        # also accepted there - so a lowercase-instruct id was substituted in
        # silence, without the warning that promises to say so.
        if "abliterated" in base.lower() or "instruct" in base.lower():
            base_model = base
        else:
            base_model = ablated if ablated else base
        return base_model, safe

    # 2. The template's base-family hint (e.g. "Qwen/Qwen2.5" from the dnd
    #    template). Without this, `template: dnd` auto-filled a Coder base -
    #    a coding checkpoint for a Dungeons & Dragons lookup MoE.
    hint = getattr(recipe, "_base_hint", "") or ""
    if hint:
        base_model = f"{hint.rstrip('/')}-{size}-Instruct"
        return base_model, base_model

    # 3. Env override. An explicit model id is an explicit answer; honour it
    #    AS-IS rather than name-sniffing it away. MSMOE_BASE_MODEL naming a
    #    non-instruct checkpoint (e.g. an R1-distill) used to be discarded and
    #    silently replaced with the size's coder - with no warning.
    env_base = os.environ.get("MSMOE_BASE_MODEL", "").strip()
    if env_base:
        return env_base, env_base

    # 4. The size's own default (the abliterated instruct coder, when it exists)
    #
    # THE SUBSTRING SNIFF USED TO GATE THIS: `if ablated and ("abliterated" in
    # ablated or "Instruct" in ablated)`. Every entry in the built-in table
    # passes that test, so it never did anything there - but the table is no
    # longer only ours. A box that points a size at `/mnt/models/local-0.5B`
    # is making an explicit statement, and a name-sniff quietly discarding it
    # in favour of a HuggingFace id is the tool deciding it knows better than
    # the person who configured the machine. An explicit answer beats a guess
    # about a filename.
    fallback = f"Qwen/Qwen2.5-{size}"
    safe, ablated = model_sizes(recipe).get(size, (fallback, ""))
    return (ablated or safe), safe


def _resolve_size(recipe, tier_name: str) -> str:
    """Resolve model size.  Priority: recipe.size > the tier's default."""
    recipe_size = recipe.size if recipe.size else "auto"
    if recipe_size != "auto" and recipe_size in model_sizes(recipe):
        return recipe_size
    return tier_table(recipe)[tier_name].default_size


def _auto_name(recipe, expert_names: List[str]) -> str:
    """Auto-generate a name from experts + timestamp."""
    if recipe.name and recipe.name.strip():
        return recipe.name.strip()
    parts = [n.replace("_", "-") for n in expert_names]
    ts = time.strftime("%Y%m%d", time.gmtime())
    return f"moe-{'-'.join(parts)}-{ts}"


def _resolve_llama_cpp(recipe) -> str:
    """Where llama.cpp is, asked in the order a person would ask it.

    RECIPE > ENV > THE OBVIOUS PLACES. It used to be env-only, which made the
    single most box-specific path in the whole build the one thing a recipe
    could not carry: hand your recipe to someone else and their export stage
    silently skips, or - before the argv[0] fix - dies naming your model id.

    The search exists because "I cloned llama.cpp right here" is what almost
    everyone does, and making them export a variable to say so is a papercut
    with no upside. Absence is still only a WARNING at preflight: no converter
    means no GGUF, and the HF checkpoint is a real result on its own.
    """
    rt = getattr(recipe, "runtime", None)
    asked = (getattr(rt, "llama_cpp", "") or "").strip() if rt else ""
    if asked:
        return os.path.expanduser(asked)

    # THE RECORDED BUILD - `ms-moe-maker llama-cpp --make --dir ...` remembers
    # where the managed clone lives, and it ranks above the environment and
    # the search: a deliberate, remembered location beats an ambient export.
    from ..llama_cpp import converter_in, recorded_dir
    if recorded_dir() and converter_in(recorded_dir()):
        return os.path.expanduser(recorded_dir())

    env = os.environ.get("MSMOE_LLAMA_CPP", "").strip()
    if env:
        return os.path.expanduser(env)

    # Cheap, ordered, and it stops at the first one that looks real - a
    # directory holding the converter, not merely a directory called llama.cpp.
    for cand in ("llama.cpp",
                 os.path.join("..", "llama.cpp"),
                 os.path.expanduser("~/llama.cpp"),
                 "/opt/llama.cpp"):
        if os.path.isfile(os.path.join(cand, "convert_hf_to_gguf.py")):
            return cand
    return "llama.cpp"


def resolve_dryrun(dryrun: Optional[bool] = None) -> bool:
    """Is this a smallest-rung run?

    THE FLAG HAS TO REACH HERE. build_config used to read MSMOE_DRYRUN and
    nothing else, so `--dryrun` was inert: __main__ passed it to run_pipeline,
    which set `config.dryrun = True` AFTER build_config had already resolved
    every budget from the environment - and no stage module reads
    config.dryrun at all.

    The result was the worst possible shape for a flag. Asking for a cheap
    structural test gave you 10x the corpus (100,000 samples instead of
    10,000), 3x the router mix, the production minimum-samples floor, and it
    wrote all of it into the PRODUCTION run directory rather than the dryrun
    one - so it also collided with, and could be mistaken for, a real run.

    `None` means "ask the environment", which keeps MSMOE_DRYRUN=1 working
    for the legacy subprocess path and for anyone who scripted it.
    """
    if dryrun is None:
        return _env_bool("MSMOE_DRYRUN", False)
    return bool(dryrun)


def resolve_tier(recipe) -> str:
    """The hardware tier this recipe will actually run at.

    Priority: recipe runtime tier > MSMOE_TIER env > the middle tier (xavier).
    Validated against hardware.TIERS, so a typo can't silently select a bogus
    tier. The old copy here defaulted to 'spark' with a comment calling it the
    "middle tier" - wrong twice - and never actually used that default, because
    the recipe dataclass already defaults to 'xavier'.
    """
    table = tier_table(recipe)
    tier_name = hardware.resolve_tier()  # the middle tier: 'xavier'
    rt = getattr(recipe, "runtime", None)
    t = getattr(rt, "hardware_tier", "") if rt is not None else ""
    if t in table:
        tier_name = t
    env = os.environ.get("MSMOE_TIER", "")
    if env in table:
        tier_name = env
    if tier_name not in table:  # the floor's middle tier was renamed away
        tier_name = sorted(table)[0]
    return tier_name


def resolve_run_roots(recipe, dryrun: Optional[bool] = None) -> Dict[str, str]:
    """Where THIS recipe's run lives. The one answer, for everybody.

    Extracted because Runner and build_config were each working it out and
    getting different answers: Runner called resolve_roots(recipe.size, ...)
    with the RAW size, which is "auto" in any recipe that lets the tier pick,
    while build_config resolved "auto" to a concrete size first. The manifest
    went to msmoe_run_auto and every artifact to msmoe_run_7B.

    Runner does not need a whole PipelineConfig to know where to write - it
    needs the paths - so this is the smallest thing that can be shared. Two
    callers deriving one fact independently is how they drift.
    """
    size = _resolve_size(recipe, resolve_tier(recipe))
    return resolve_roots(size, resolve_dryrun(dryrun),
                         getattr(recipe, "roots", None))


def build_config(recipe, force: bool = False,
                 dryrun: Optional[bool] = None) -> PipelineConfig:
    """Create a PipelineConfig from a Recipe + environment.

    Fills missing fields from hardware tier defaults.
    """
    dryrun = resolve_dryrun(dryrun)

    # THE PRECEDENCE LADDER, NOW ENFORCED. CLI flag > recipe > env:
    # cli/build._apply_cli_overrides folds both deliberate sources into the
    # recipe BEFORE this function runs. So the reads below are recipe-first:
    # the env fills in only where the recipe is SILENT (a missing field or a
    # -1 sentinel), and an export that should beat an explicit recipe arrives
    # as the recipe's own value via --env-wins. The historical env-first
    # readers (AGENT_SAMPLES, DENSE_LAYERS, SMOKE_TIMEOUT) were migrated to
    # the same rule - the migration that used to be "a separate question" is
    # the answer now.

    tier_name = resolve_tier(recipe)

    # Size — auto-resolve from tier or recipe
    size = _resolve_size(recipe, tier_name)

    # Base model — resolve from recipe/size
    base_model, base_safe = _resolve_base(recipe, size)

    # Name — auto from experts
    expert_names = [e.name for e in recipe.experts]
    name = _auto_name(recipe, expert_names)

    # The tools/MCP expert's name, resolved once (flag, or legacy 'agentcore').
    tools_expert_name = tools_expert_name_of(recipe)

    # The reasoning expert's name, resolved once, in the same place and for the
    # same reason: two callers deriving a name separately is two answers to one
    # question waiting to disagree.
    reasoning_expert_name = reasoning_expert_name_of(recipe)

    # THE RUN'S STYLE, resolved once. `reasoning_type` is about the BASE; a
    # `reasoning: true` expert puts think blocks in a build whose base does not
    # reason, so the tags have to exist in that case too. Falls back to plain
    # xml exactly the way the generator does - one answer, one place.
    def _resolve_run_style(rec, experts, base_id):
        styles, families = reasoning_table(rec)
        key = _reasoning.style_for_base(
            base_id or getattr(rec, "base", "") or "",
            getattr(rec, "base_kind", "auto"), styles, families)
        if not key and experts:
            key = "xml"
        return key, styles.get(key)

    # Experts whose source asks to have reasoning baked in (reasoning: true).
    reasoning_experts = [
        e.name for e in recipe.experts
        if getattr(getattr(e, "source", None), "reasoning", False)
    ]
    # Every generated expert (kind: synth), whatever its shape.
    synth_experts = [
        e.name for e in recipe.experts
        if getattr(getattr(e, "source", None), "kind", "") == "synth"
    ]
    _run_style = _resolve_run_style(recipe, reasoning_experts, base_model)
    # Does the RESOLVED base reason? recipe.base is the raw field; base_model
    # is what the run will actually train on (env / box / hint resolved).

    # Compute budgets from steps
    b = recipe.budget
    tokens_per_step = b.max_seq_length * b.per_device_batch * b.grad_accum
    # THE RECIPE WINS, ALWAYS. MSMOE_TARGET_STEPS is transport to the legacy
    # --pipeline child, not an override channel: levers.translate writes the
    # recipe's own number into it, and a person who wants the environment to
    # beat the recipe says so with --env-wins, which folds the env value into
    # the recipe BEFORE it ever reaches this line. Reading the env here would
    # let an ambient export silently rebuild a recipe at different settings
    # than its author wrote - the exact machine-dependence the defaults layer
    # exists to kill. (cli/build._apply_cli_overrides is the same ladder's
    # top rung.)
    target_steps = recipe.budget.target_steps
    expert_token_budget = target_steps * tokens_per_step
    # `b.warmup_floor`, not a literal 10. The field has existed on Budget
    # the whole time with a default of exactly 10, so a recipe setting it
    # parsed clean and did nothing - the same shape as max_shards being
    # hardcoded at 80, and worse than rejecting it, because the run then
    # misbehaves for the reason the setting was there to prevent.
    warmup_steps = max(b.warmup_floor, round(b.warmup_ratio * target_steps))
    collect_token_target = expert_token_budget * recipe.budget.collect_headroom

    # (agent sample count is resolved below, once _corpus_knob exists)

    # RECIPE FIRST, THEN THE RUN'S DEFAULT. -1 means "you decide", so a
    # recipe that says nothing behaves exactly as before and a recipe that
    # wants a small REAL run can say so without pretending to be a dryrun.
    _corpus = getattr(recipe, "corpus", None)

    def _knob(value, default):
        """A recipe value, or the default when the recipe declined to choose.

        The sentinel is `-1` (or anything below zero) rather than None because
        these come out of a dataclass with typed defaults, so a recipe that
        omits the block must be indistinguishable from one that never heard
        of it.
        """
        try:
            if value is None or value < 0:
                return default
            return type(default)(value)
        except (TypeError, ValueError):
            return default

    def _corpus_knob(attr: str, dry: int, prod: int) -> int:
        asked = getattr(_corpus, attr, -1) if _corpus is not None else -1
        if asked is not None and asked >= 0:
            return int(asked)
        return dry if dryrun else prod

    num_code_samples = _corpus_knob("max_samples", 10_000, 100_000)
    per_repo_cap = _corpus_knob("per_repo_cap", 20, 20)

    # THE ONE CORPUS QUANTITY A RECIPE COULD NOT EXPRESS.
    #
    # This was `15_000`, hardcoded, reachable only through MSMOE_AGENT_SAMPLES
    # and sitting ABOVE _corpus_knob so it could not have read the recipe even
    # if it wanted to. So `corpus.max_samples: 12000` capped four experts at
    # 12,000 documents and then generated 15,000 for the fifth - 25% over the
    # stated cap, on the ONE corpus that is not a download but a teacher
    # generation with rejection sampling. The most expensive documents in the
    # build were the only ones nobody could ask for fewer of.
    #
    # Same disease as the inert `--dryrun`: a knob that never reaches the value
    # it names, wrong in the expensive direction.
    #
    # max_samples CAPS, it does not become the target. Everywhere else it is a
    # ceiling ("hit the N-document ceiling", `buckets[lang][:num_code_samples]`)
    # and a ceiling of 32,000 must never be read as an instruction to generate
    # 32,000 traces - that would turn a fix into a much larger bill on
    # gauntlet-1.5B. Hence min(), not assignment.
    #
    #   corpus.synth_samples  -> an explicit target for generated corpora
    #   corpus.max_samples    -> caps the run default, never raises it
    #   run default           -> 2,000 on a dryrun, 15,000 otherwise
    #
    # RECIPE FIRST, ALWAYS. MSMOE_AGENT_SAMPLES used to win over all of it,
    # and a comment beside it called the precedence "a real question and a
    # separate one". The question is answered now: the recipe wins, and
    # --env-wins folds an export into the recipe BEFORE this line, so the
    # env's answer arrives here as the recipe's own.
    _agent_asked = getattr(_corpus, "synth_samples", -1) if _corpus is not None else -1
    _agent_cap = getattr(_corpus, "max_samples", -1) if _corpus is not None else -1
    if _agent_asked is not None and _agent_asked >= 0:
        num_agent_samples = int(_agent_asked)
    else:
        _agent_default = 2_000 if dryrun else 15_000
        num_agent_samples = (min(_agent_default, int(_agent_cap))
                             if _agent_cap is not None and _agent_cap >= 0
                             else _agent_default)

    # THE COLLECTOR NOW KNOWS WHAT THE ROUTER WILL ASK FOR. See router_doc_need
    # at the top of this module for why these two numbers had to stop being
    # independent. The floor is the LARGER of what the recipe asked for and
    # what the mix needs, so nobody's explicit setting gets quietly lowered.
    _mix_total = _corpus_knob("router_mix_total", 4_000, 16_000)
    _agent_frac = _knob(recipe.router.agent_mix_fraction, 0.15)
    _router_docs = router_doc_need(recipe, _mix_total, _agent_frac)
    _asked_floor = _corpus_knob("min_samples", 500, 2_000)
    min_samples = max(_asked_floor, _router_docs)
    # NOT PRINTED HERE. build_config runs under --json too, where stdout
    # belongs to the event stream and nothing else may write to it. Record the
    # fact on the config object and let the CLI route it to the prose channel
    # (see _cmd_build), which is stderr when --json is on.
    floor_raised = bool(_router_docs) and _router_docs > _asked_floor

    # Hardware-appropriate defaults, read from hardware.py rather than a copy.
    tier_spec = tier_table(recipe)[tier_name]

    # LoRA params — recipe first, then env, then the hardware tier.
    #
    # THE OLD LINE ASSIGNED A STEP COUNT TO A RANK:
    #     lora_r = int(lora_r_env) if lora_r_env else recipe.budget.target_steps
    # then overwrote it from the tier whenever the env var was unset, so it
    # was dead in both paths and read as though target_steps drove the rank.
    # A knob that appears to do something and does not is worse than a missing
    # one - the missing one at least makes you ask.
    lora_r_env = os.environ.get("MSMOE_LORA_R", "").strip()
    # RECIPE FIRST. -1 is the sentinel ("you decide"); any other value is an
    # explicit answer and is used verbatim - validate() has already refused
    # the nonsense (0, negatives, > 256), so nothing is silently re-derived.
    if recipe.budget.lora_r not in (None, -1):
        lora_r = int(recipe.budget.lora_r)
    elif lora_r_env:
        lora_r = int(lora_r_env)
    else:
        lora_r = tier_spec.default_lora_r
    lora_r = max(1, min(lora_r, 256))
    lora_alpha = _knob(recipe.budget.lora_alpha, 32)
    lora_dropout = _knob(recipe.budget.lora_dropout, 0.0)

    # 4-bit TRAINING is opt-in, never derived. The old line derived it from
    # the tier's GGUF quant string on nano alone, which made the floor tier
    # unable to complete a build by default: the 4-bit path needs unsloth's
    # save_pretrained_merged, and the plain path raised AFTER trainer.train()
    # had already paid for the expensive part. The export quant must not
    # decide the training precision - the recipe's explicit answer is the
    # only answer.
    #
    # THE ENV HALF OF THE SAME LADDER. The recipe's explicit answer (True or
    # False) beats the environment; only a SILENT recipe (None) falls back to
    # it. A person who wants the env to beat an explicit recipe says so with
    # --env-wins, which folds the env into the recipe first.
    load_4bit = (bool(recipe.runtime.load_in_4bit)
                 if recipe.runtime.load_in_4bit is not None
                 else _env_bool("MSMOE_LOAD_IN_4BIT", False))

    # Unsoth / vLLM. The formerly env-only toggles are recipe-first now: an
    # explicit answer (True OR False) wins, silence falls to the environment.
    use_unsloth = (bool(recipe.runtime.use_unsloth)
                   if recipe.runtime.use_unsloth is not None
                   else _env_bool("MSMOE_UNSLOTH", False))
    # RECIPE FIRST, THEN THE ENVIRONMENT, and this ordering is the whole
    # reason `runtime.use_vllm` is not decoration.
    #
    # levers.translate() puts MSMOE_VLLM into the environment, but Runner
    # applies that environment AFTER build_config has already run - so a
    # lever that only wrote to os.environ set a variable this line had
    # finished reading. The recipe key parsed, the env var was set, the
    # agreed list said so, and `config.use_vllm` was False the whole time:
    # a knob that reported itself honoured and changed nothing.
    #
    # `--plan` is what caught it, printing "teacher: transformers, batch
    # 96" for a recipe that had just asked for vLLM.
    #
    # `is None` rather than truthiness: `use_vllm: false` is a deliberate
    # answer that must beat an exported MSMOE_VLLM=1, the same way
    # _resolve_llama_cpp lets the recipe beat MSMOE_LLAMA_CPP.
    _asked_vllm = getattr(getattr(recipe, "runtime", None), "use_vllm", None)
    use_vllm = (_env_bool("MSMOE_VLLM", False) if _asked_vllm is None
                else bool(_asked_vllm))

    # Optimiser
    optim = "adamw_8bit" if use_unsloth else "adamw_torch"

    # Gradient checkpointing - recipe-first, same ladder as unsloth.
    grad_ckpt = (bool(recipe.runtime.gradient_checkpointing)
                 if recipe.runtime.gradient_checkpointing is not None
                 else _env_bool("MSMOE_GRAD_CKPT", False))

    # Dense layers - recipe only. MSMOE_DENSE_LAYERS used to win; the ladder
    # answers that question now: --env-wins folds it into the recipe first.
    mlp_only_layers = (
        recipe.moe.dense_layers
        if recipe.moe.dense_layers and recipe.moe.dense_layers != "auto"
        else []
    )

    # Llama.cpp dir
    llama_cpp_dir = _resolve_llama_cpp(recipe)

    # Smoke timeout - the recipe's smoke block. MSMOE_SMOKE_TIMEOUT used to
    # win; the ladder answers that question now: --env-wins folds it into the
    # recipe first.
    smoke_timeout = recipe.smoke.timeout or 300

    # THE SMOKE BLOCK WAS HALF DEAD. cli/smoke honoured prompt/tokens; the
    # BUILD's export smoke used literals, so a D&D MoE was asked to write a
    # python function. Resolve once here; smoke.script replaces the built-in
    # smoke entirely (see export.py).
    gguf_smoke_prompt = (recipe.smoke.prompt.strip()
                         or f"Write a {CODE_LANGUAGES[0].lower()} function "
                            f"that works.")
    gguf_smoke_tokens = recipe.smoke.tokens or 48
    gguf_smoke_script = (recipe.smoke.script or "").strip()

    # Compute roots
    roots = resolve_roots(size, dryrun, recipe.roots)

    # HF cache. Lives next to the output template the recipe named - or, when
    # the recipe named nothing, next to the historical default, so a run's
    # cache location did not silently move when roots: stopped being dead.
    hf_home_override = os.environ.get("HF_HOME", "")
    if not hf_home_override:
        out_tpl = recipe.roots.output or f"{{size}}/train"
        out_tpl = out_tpl.replace("{size}", size)
        hf_home_override = os.path.join(
            os.path.dirname(out_tpl) or ".", "hf_cache")

    # Resolve the held-out fraction once, so the gate's held-out split and the
    # router's `.train` split derive from the same number as eval's.
    eval_held_out_fraction = held_out_fraction(recipe)

    # Abliteration (vendored Heretic core). Resolved here so `_knob` is in
    # scope; the core itself is imported lazily by the stage in builder.py.
    _abl = getattr(recipe, "abliterate", None)
    abl_enabled = bool(getattr(_abl, "enabled", False))
    abl_n_trials = _knob(getattr(_abl, "n_trials", -1), 200)
    abl_seed = getattr(_abl, "seed", None)
    abl_quant = getattr(_abl, "quantization", "none") or "none"
    abl_trial = getattr(_abl, "trial_index", None)
    abl_ckpt = getattr(_abl, "checkpoint_action", "continue") or "continue"
    abl_export = getattr(_abl, "export", "merge") or "merge"
    abl_modifier = recipe.abliterate.modifier or "abliteration"
    abl_engine = getattr(_abl, "engine", "heretic") or "heretic"
    abl_apostate_method = (getattr(_abl, "apostate_method", "diode")
                           or "diode")

    # Teacher generation ceilings, pulled from the recipe (-1 = default,
    # 0 = unbounded and _knob passes it through because its sentinel test is
    # `< 0`, which is the whole reason 0 could be given this meaning).
    teacher_max_new = _knob(getattr(recipe.budget, "teacher_max_new", -1), 512)
    # THREE LOOPS, THREE BUDGETS, ONE FALLBACK. The agent and domain loops
    # both used to read teacher_max_new, and sizing it for one starved the
    # other - see the note on Budget.teacher_max_new for what that cost. Each
    # falls back to teacher_max_new so a recipe that only sets the general
    # one keeps its exact previous behaviour.
    agent_teacher_max_new = _knob(
        getattr(recipe.budget, "agent_teacher_max_new", -1), teacher_max_new)
    domain_teacher_max_new = _knob(
        getattr(recipe.budget, "domain_teacher_max_new", -1), teacher_max_new)
    # Reasoning needs headroom for think + answer, unlike a tool call or plain
    # domain text; raise it if the teacher's answers are truncated mid-script.
    reasoning_teacher_max_new = _knob(
        getattr(recipe.budget, "reasoning_teacher_max_new", -1), 1024)

    # The overrun policy. NOT run through _knob: its sentinel is -1 and these
    # are a bool and a string, and the reserve's -1 has to SURVIVE to the loop
    # that derives it rather than being replaced by a default here.
    from ..box.describe import OVERRUN_DISCARD
    teacher_tell_budget = bool(getattr(recipe.budget, "teacher_tell_budget",
                                       False))
    teacher_overrun = str(getattr(recipe.budget, "teacher_overrun", "")
                          or OVERRUN_DISCARD)
    try:
        teacher_answer_reserve = int(
            getattr(recipe.budget, "teacher_answer_reserve", -1))
    except (TypeError, ValueError):
        teacher_answer_reserve = -1

    # THE FORMERLY-UNPINNABLE KNOBS, RESOLVED. -1 / empty means the
    # historical default stands, so every existing recipe keeps meaning
    # exactly what it meant; a set value rides straight into the
    # fingerprint. A bundle can finally carry these.
    lr_lora = float(recipe.budget.lr_lora) if recipe.budget.lr_lora != -1 else 2e-4
    specialist_save_steps = (int(recipe.budget.specialist_save_steps)
                             if recipe.budget.specialist_save_steps != -1 else 200)
    seed = int(recipe.budget.seed) if recipe.budget.seed != -1 else 42
    attn_impl = recipe.runtime.attn_impl or "sdpa"
    packing_strategy = recipe.budget.packing_strategy or "wrapped"
    target_modules = (recipe.budget.target_modules
                      or ["gate_proj", "up_proj", "down_proj"])
    vllm_quantization = recipe.runtime.vllm_quantization
    chars_per_token_est = (float(recipe.corpus.chars_per_token_est)
                           if recipe.corpus.chars_per_token_est != -1 else 3.2)

    return PipelineConfig(
        name=name,
        size=size,
        base=base_model,
        base_safe=base_safe,
        abliterate_enabled=abl_enabled,
        loop_enabled=recipe.loop.enabled,
        loop_min_saving=recipe.loop.min_saving,
        loop_python=recipe.loop.python,
        loop_probe=recipe.loop.probe,
        loop_adapter=recipe.loop.adapter,
        abliterate_n_trials=abl_n_trials,
        abliterate_seed=abl_seed,
        abliterate_quantization=abl_quant,
        abliterate_trial_index=abl_trial,
        abliterate_checkpoint_action=abl_ckpt,
        abliterate_export=abl_export,
        abliterate_modifier=abl_modifier,
        abliterate_engine=abl_engine,
        abliterate_apostate_method=abl_apostate_method,
        reasoning=is_reasoning_base(recipe, base_model),
        reasoning_type=_run_style[0],
        reasoning_open=_run_style[1].open if _run_style[1] else "",
        reasoning_close=_run_style[1].close if _run_style[1] else "",
        reasoning_interwoven=bool(_run_style[1].interwoven if _run_style[1] else False),
        reasoning_experts=reasoning_experts,
        synth_experts=synth_experts,
        dryrun=dryrun,
        force=force,
        data_root=roots["data"],
        output_root=roots["output"],
        # Corpus
        num_code_samples=num_code_samples,
        collect_token_target=collect_token_target,
        chars_per_token_est=chars_per_token_est,
        min_samples_per_expert=min_samples,
        max_shards=_corpus_knob("max_shards", 80, 80),
        shard_cache="shard_cache",
        # Agent data
        num_agent_samples=num_agent_samples,
        teacher_model=(
            "Qwen/Qwen2.5-7B-Instruct" if dryrun
            else "Qwen/Qwen2.5-32B-Instruct"
        ),
        reasoning_teacher=(
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" if dryrun
            else "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
        ),
        teacher_max_memory="110GiB",
        teacher_batch=(96 if not use_vllm else 512),
        use_vllm=use_vllm,
        vllm_batch=512,
        vllm_gpu_util=0.88,
        # 0 (the shipped default) keeps 4096. build_config already reads
        # recipe.runtime directly a few lines up, so this is the plain
        # form rather than a nested getattr - which is also what
        # test_schema_reachability can see, and it was right to complain.
        vllm_max_len=int(getattr(recipe.runtime, "vllm_max_len", 0)
                         or 4096),
        vllm_quantization=vllm_quantization,
        teacher_max_new=teacher_max_new,
        agent_teacher_max_new=agent_teacher_max_new,
        domain_teacher_max_new=domain_teacher_max_new,
        reasoning_teacher_max_new=reasoning_teacher_max_new,
        teacher_tell_budget=teacher_tell_budget,
        teacher_overrun=teacher_overrun,
        teacher_answer_reserve=teacher_answer_reserve,
        # LoRA
        max_seq_length=b.max_seq_length,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        load_in_4bit=load_4bit,
        optim=optim,
        gradient_checkpointing=grad_ckpt,
        packing_strategy=packing_strategy,
        target_modules=target_modules,
        attn_impl=attn_impl,
        per_device_batch=b.per_device_batch,
        grad_accum=b.grad_accum,
        lr_lora=lr_lora,
        specialist_save_steps=specialist_save_steps,
        seed=seed,
        use_unsloth=use_unsloth,
        # Budget
        target_steps=target_steps,
        expert_token_budget=expert_token_budget,
        warmup_steps=warmup_steps,
        warmup_ratio=b.warmup_ratio,
        warmup_floor=b.warmup_floor,
        # Router
        per_repo_cap=per_repo_cap,
        router_mix_total=_mix_total,
        agent_mix_fraction=_knob(recipe.router.agent_mix_fraction, 0.15),
        # RECIPE FIRST, DEFAULT SECOND. `-1` means "you pick", which is how a
        # recipe that says nothing about the router keeps the old behaviour
        # exactly. See recipe.Router for why these stopped being hardcoded.
        router_batch=_knob(recipe.router.batch, 8),
        router_accum=_knob(recipe.router.accum, 1),
        router_epochs=_knob(recipe.router.epochs, 1.0),
        gate_calib_fraction=_knob(recipe.router.gate_calib_fraction, 0.1),
        router_grad_ckpt=recipe.router.grad_ckpt,
        lr_router=_knob(recipe.router.lr, 1e-4),
        router_aux_loss_coef=_knob(recipe.router.aux_loss_coef, 0.02),
        # MoE
        experts_per_tok=recipe.moe.experts_per_tok,
        norm_topk_prob=recipe.moe.norm_topk_prob,
        router_init=recipe.moe.router_init,
        router_init_std=recipe.moe.router_init_std,
        shared_expert_width=recipe.moe.shared_expert_width,
        expert_ffn_width=recipe.moe.expert_ffn_width,
        shared_expert_gate_fill=recipe.moe.shared_expert_gate_fill,
        mlp_only_layers=mlp_only_layers,
        # GGUF
        llama_cpp_dir=llama_cpp_dir,
        gguf_smoke_prompt=gguf_smoke_prompt,
        gguf_smoke_tokens=gguf_smoke_tokens,
        gguf_smoke_timeout=smoke_timeout,
        gguf_smoke_script=gguf_smoke_script,
        gguf_degenerate_run=32,
        # HF
        hf_home=hf_home_override,
        # Prompts
        expert_names=expert_names,
        tools_expert_name=tools_expert_name,
        reasoning_expert_name=reasoning_expert_name,
        # Eval / reporting
        eval_held_out_fraction=eval_held_out_fraction,
        floor_raised=floor_raised,
        # Tier
        tier=tier_name,
    )


def safe_name(language: str) -> str:
    """Pipeline's language → safe directory name convention."""
    return {"c#": "csharp", "c++": "cpp"}.get(
        language.lower(), language.lower().replace(" ", "_"),
    )


def name_to_display(name: str) -> str:
    """Expert name → display name for prompts."""
    return DISPLAY_LANG.get(name, name.replace("_", " ").title())
