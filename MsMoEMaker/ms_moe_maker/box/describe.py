"""ms-moe-maker's identity card. STDLIB ONLY - nothing imported, nothing read.

Same contract and the same reason as every Seren service's `_describe`, even
though ms-moe-maker is NOT a Seren package and never imports one: `--describe` has to
answer on a half-installed tool, so it cannot need torch, pydantic, or yaml.
The moment you most want something to be able to say its own name is when its
install is broken.

ms-moe-maker is deliberately Seren-agnostic. No seren-* dependency, no assumption
that Lodestar exists, no Seren in the name. It is a pipeline for building a
specified mixture of experts, usable by someone who has never heard of any of
this. seren-theatre[stagehand] depends on ms-moe-maker; ms-moe-maker depends on nothing of
Seren's. Mandate is not ethos - the connection is opt-in from the Seren side,
and the run DIRECTORY is the only thing the two ever share.
"""
from __future__ import annotations

NAME = "ms-moe-maker"
DESCRIPTION = ("Build a mixture of experts from deliberately chosen "
               "specialists. Not a coding model - a coding model shaped like "
               "your stack.")

# The verbs. Named here so a front-end can offer them without parsing --help,
# and so `stagehand` can check the tool it forked speaks the version of the
# contract it expects. THIS IS THE CANONICAL LIST - __main__ derives its
# DESCRIBE from it rather than keeping a second copy, which is how `smoke` and
# `eval` came to exist in the CLI while this tuple still said three.
COMMANDS = ("init", "build", "corpus", "curves", "smoke", "eval", "validate",
            "export", "bundle", "deltas", "coil", "loop-venv", "loop-train",
            "llama-cpp", "describe")

# What `eval` can be asked. Three different questions, deliberately separable:
#   routing - does each expert own its own ground? (the dead-expert claim)
#   quality - does it answer better than one expert alone? (needs an answer key)
#   experts - was there ever anything to route on? (divergence + cross-loss)
#
# `experts` answers the question the other two make you ask. A routing table at
# 1.00x enrichment reads as a router problem, and whether it IS one depends on
# whether the specialists differ and whether routing correctly lowers the loss.
# Those are separate measurements and they were three separate hand-run probes
# before they were a mode.
#
# Adding a mode is additive: a consumer that does not know it will not ask for
# it, and stagehand's existing --mode values keep meaning what they meant.
EVAL_MODES = ("routing", "quality", "experts", "all")

# What to do when a teacher generation wants more room than its budget gives.
# Public vocabulary, published below for the same reason eval_modes is: a
# front-end offering these as a choice should not have to hardcode the list.
#
#   discard          - throw the generation away. What this tool has always
#                      done, and what every existing recipe keeps.
#   answer-only      - salvage a generation that already ENDED ITS REASONING
#                      and had its answer cut. Never invents a boundary the
#                      teacher did not choose.
#   close-and-answer - also salvage one still mid-thought: trim to the last
#                      sentence, write the terminator, spend the reserve on the
#                      answer. What makes a 512-token box able to build at all.
#
# Why this is a knob and not a fix applied for everybody: `discard` is honest
# about compute and dishonest about corpus SHAPE - a real gauntlet dropped 490
# of 740 domain generations at 512 tokens, which selected the third of the
# material short enough to fit rather than shortening anything. Salvage
# inverts that trade. Which one is right depends on hardware nobody else can
# see, so it is offered, not mandated.
OVERRUN_DISCARD = "discard"
OVERRUN_ANSWER_ONLY = "answer-only"
OVERRUN_CLOSE_AND_ANSWER = "close-and-answer"
OVERRUN_POLICIES = (OVERRUN_DISCARD, OVERRUN_ANSWER_ONLY,
                    OVERRUN_CLOSE_AND_ANSWER)

# The event vocabulary emitted under --json. A consumer that does not know an
# event kind must ignore it, so adding one is not a breaking change; removing
# or renaming one is.
# `defaults` carries where each non-recipe value came from, so a front-end can
# show "target_steps 400, from ~/.msmoe/defaults.yaml" instead of a number with
# no history. Additive by the rule above; it was deliberately held back until
# there was a consumer, because a wire vocabulary is easier to add to than to
# take back.
EVENTS = ("started", "stage", "progress", "refused", "warning", "error",
          "defaults", "done")

# WHAT THE `started` EVENT CARRIES. Published because it is the only place a
# build states its own ABSOLUTE run directory - the manifest deliberately holds
# none, so that a run directory can be moved, copied to another box or read
# through a mount with a different prefix without invalidating it.
#
# That makes this event the one bridge between "the process I launched" and
# "the directory on disk", and a reader that wants to cross it should not have
# to learn the keys by running a build and looking.
#
# `env_applied` and `agreed` are the translation layer - the environment this
# box actually imposed. On Jetson that is where LD_LIBRARY_PATH and the CUDA
# compat shim live, which is to say it is where the interesting failures are.
#
# Additive under the same rule as EVENTS: a consumer that does not know a key
# must ignore it. Removing or renaming one is a breaking change.
STARTED_FIELDS = ("recipe_id", "name", "size", "experts", "run_dir",
                  "data_root", "command", "cwd", "env_applied", "agreed")

DESCRIBE = {
    "name": NAME,
    "kind": "pipeline",
    "description": DESCRIPTION,
    "commands": list(COMMANDS),
    "eval_modes": list(EVAL_MODES),
    "overrun_policies": list(OVERRUN_POLICIES),
    "events": list(EVENTS),
    "started_fields": list(STARTED_FIELDS),
    # The manifest schema this build writes into a run directory. A reader
    # (seren-theatre) can check compatibility before it trusts a file.
    "manifest_schema_version": 1,
    "recipe_schema_version": 1,
    # Requires nothing, of anyone. The heavy deps (torch, transformers,
    # datasets) belong to the `[train]` extra, not to this base CLI - which is
    # what lets `ms-moe-maker validate` run on a laptop with no GPU and no CUDA.
    "requires": [],
}
