"""Recipe dataclasses — expert definition, budget, MoE config, and parsing.

A recipe is a YAML or JSON document that describes one build:
  - Which base model to start from
  - Which experts to specialise
  - How many steps, what budget
  - MoE routing architecture

The recipe is the contract between the human and the pipeline:
every field is either honoured, or the build refuses to proceed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

from ..data import corpus


SCHEMA_VERSION = 1

# The eval-gate modes, published by --describe and checked by validate. ONE
# source: __main__ used to hardcode the same three words beside the module
# that defines them, which is a second source of truth waiting to drift.
GATE_MODES = ("auto", "manual", "skip")

# The tools (MCP) expert. `tools_expert: true` injects one with these defaults;
# a mapping overrides them. The NAME is the one handle downstream uses to ask
# "is this the tools expert" rather than the literal "agentcore" — which is how
# a differently-named tools expert used to silently become a code expert in the
# router's formatting and quota logic.
# These two now come from `defaults.FLOOR` / `defaults.yaml` so a box can be
# configured once for someone else instead of every recipe carrying the values.
# They are re-exported here because the legacy "an expert literally named
# agentcore IS the tools expert" convention has to keep working.
from . import defaults as _defaults

DEFAULT_TOOLS_EXPERT_NAME = _defaults.FLOOR["tools_expert"]["name"]
DEFAULT_TOOLS_EXPERT_TEACHER = _defaults.FLOOR["tools_expert"]["teacher"]

# The reasoning specialist. `reasoning_expert: true` injects one the same way
# `tools_expert: true` does - same defaults layer, same mapping override, same
# "an expert of that name already exists, so USE it" rule.
#
# WHY IT IS ITS OWN EXPERT AND NOT `reasoning: true` ON A DOMAIN ONE. A
# reasoning specialist should learn the REGISTER OF DELIBERATION, not a
# subject. Bolt `reasoning: true` onto a domain expert (say `shell`) and you
# spend ~90% of that expert's token budget on English reasoning prose:
# _trim_to_token_budget counts the whole `text`, and a reasoning row is
# `<think>...</think>\nanswer`. So the domain expert gets an ORDER OF MAGNITUDE
# less domain content than its peers for the same GPU hours, its weight-space
# identity becomes "prose", and the router starts routing prose from every
# domain to it. Then the trap closes: its held-out set is also reasoning
# traces, so it posts HIGH enrichment on the routing eval and the corruption
# reads as health. A number that is wrong in the reassuring direction is the
# expensive kind. One expert, one job.
DEFAULT_REASONING_EXPERT_NAME = _defaults.FLOOR["reasoning_expert"]["name"]
DEFAULT_REASONING_EXPERT_TEACHER = _defaults.FLOOR["reasoning_expert"]["teacher"]


@dataclass
class Source:
    """Where one expert's training text comes from.

    THE KINDS ARE A REGISTRY, NOT A LIST — see corpus.py.
    Built-ins:

      hf     — any HuggingFace dataset (repo + text_field).
      gh     — files out of a public GitHub repo (repo + glob).
      stack  — scan the code corpus for a language name.
      synth  — generate with a teacher model + rejection sampling.
      local  — text already on this box.

    Fields are the union across kinds. Each kind declares which it needs;
    the rest are silently ignored by kinds that don't care.
    """
    kind: str
    # kind=hf
    repo: Optional[str] = None
    split: str = "train"
    text_field: str = "code"
    # kind=stack
    language: Optional[str] = None
    # Per-source cap on shards the stack scan may pull for THIS expert. The
    # run-wide ceiling is corpus.max_shards; this narrows (or widens, below the
    # ceiling) the window for one source.
    max_shards: int = 80
    # kind=synth
    teacher: Optional[str] = None
    # How many traces to GENERATE for this expert. Overrides corpus.synth_samples
    # (and its resolved default) for this one source. Unset (-1) means "the run
    # default".
    examples: int = -1
    # Question templates for synth: a path to a YAML of prompts, or a bare
    # name (code | dnd | math | culinary | generic) resolving to the packaged
    # *_templates.yaml. Empty = generic_templates.yaml. The prompts are DOMAIN
    # questions; the reasoning instruction is the system prompt, injected by
    # `reasoning: true`.
    templates: str = ""
    # Force reasoning into this expert: generate reasoning traces
    # (<think>…answer) with a reasoning teacher instead of scraping a corpus.
    # The R1-distill recipe, applied to ONE specialist. Works on any base.
    reasoning: bool = False
    # kind=gh
    ref: Optional[str] = None       # branch or tag; default branch if unset
    subdir: Optional[str] = None    # narrow to one directory in the repo
    # kind=local
    path: Optional[str] = None
    # "" = the KIND's default (**/*.md for gh, **/*.txt for local). A truthy
    # default here made the gh fallback unreachable, so a doc-repo source with
    # no explicit glob collected zero files while the docs promised **/*.md.
    glob: str = ""


@dataclass
class Expert:
    """One specialist."""
    name: str
    source: Optional[Source] = None
    tokens: Optional[int] = None  # per-expert budget override


@dataclass
class Budget:
    """Training budget per expert, expressed in steps."""
    target_steps: int = 1200
    max_seq_length: int = 2048
    per_device_batch: int = 4
    grad_accum: int = 2
    warmup_ratio: float = 0.05
    warmup_floor: int = 10
    collect_headroom: float = 1.5
    # Max new tokens the REASONING teacher may emit per trace. -1 = default
    # (1024): reasoning traces need headroom for think + answer, unlike a tool
    # call. Raise it if the teacher's answers are truncated mid-script.
    reasoning_teacher_max_new: int = -1
    # Max new tokens a teacher may emit, and the FALLBACK for the two
    # loop-specific budgets below. -1 = default (512).
    #
    # ONE KNOB WITH TWO CONSUMERS COST A CORPUS. This number was read by the
    # AGENT loop and the DOMAIN loop, whose appetites are opposite: an MCP
    # tool call is a few hundred tokens of JSON answering a prompt that
    # carries the whole tool surface, while a lore passage is a page of
    # prose. Sized for the tool calls at 512, 66% of domain generations hit
    # the cap and were DISCARDED - so that corpus became the 34% of narrative
    # short enough to fit, the specialist learned atypically-short lore, and
    # the router had nothing left to tell it apart by. The eval reported it
    # as `NO ROUTER SIGNAL ... the fix is upstream`, which was true and did
    # not say upstream of WHAT. Set the loop's own knob; this is what they
    # fall back to when you have not.
    teacher_max_new: int = -1
    # Max new tokens the AGENT (MCP tool-call) teacher may emit per trace.
    # -1 = use teacher_max_new. Small by nature: the prompt carries the tool
    # surface and the answer is one JSON object, so this is the budget that
    # can afford to stay tight.
    agent_teacher_max_new: int = -1
    # Max new tokens the DOMAIN teacher may emit per trace. -1 = use
    # teacher_max_new. Plain prose, no think block - but a WHOLE answer, and
    # a truncated one is discarded rather than trimmed, so a cap set too low
    # here does not shorten the corpus, it biases it.
    domain_teacher_max_new: int = -1

    # ── what happens when a generation wants more room than it has ────────
    #
    # These two are INDEPENDENT on purpose. Telling the teacher its budget
    # reduces how often it overruns; the overrun policy decides what happens
    # when it does anyway. Either is useful without the other, and folding
    # them into one enum would mean parsing compound values and being unable
    # to test the halves apart.

    # Put the room available into the teacher's own prompt. Costs nothing and
    # no model obeys it perfectly, which is exactly why it is not the whole
    # answer - it lowers the overrun RATE, it does not bound anything. Nothing
    # to say for an unbounded budget, where it is a no-op.
    teacher_tell_budget: bool = False
    # discard | answer-only | close-and-answer. See box/describe.py, which owns
    # the vocabulary and publishes it in --describe.
    #
    # `discard` is the default because it is what every existing recipe already
    # gets, not because it is the best answer. It is the RIGHT answer only if
    # you own enough VRAM to raise the ceiling instead: a gauntlet at 512
    # tokens discarded 490 of 740 domain generations, which does not shorten
    # that corpus, it keeps the third of the material short enough to fit.
    teacher_overrun: str = "discard"
    # Tokens held back to buy an ending when a salvage policy is on. -1 = a
    # quarter of that loop's own budget, floored at 64, never more than half.
    #
    # NOT RESOLVED INTO ONE NUMBER AT BUILD TIME, deliberately: the reserve
    # scales with the budget it comes out of, and the three loops no longer
    # share a budget. A single resolved value would be right for one of them.
    teacher_answer_reserve: int = -1

    # THE ADAPTER'S SHAPE, which was reachable only from an env var.
    #
    # -1 means "use the hardware tier's default" (nano 32, xavier 64, spark
    # 128), which is what every run so far has silently been getting. The
    # config code that looked like it derived rank from the recipe read
    #     lora_r = ... if env else recipe.budget.target_steps
    # - assigning a STEP COUNT to a LoRA rank, then overwriting it with the
    # tier value two lines later. Harmless in effect and actively misleading
    # to read: setting target_steps looks like it should move the rank, and it
    # never did.
    #
    # Measured context for anyone turning these: at 0.5B the rank was already
    # 128 against the Lab's 64 while each expert saw 1.23M tokens - one
    # SIXTEENTH of the proven rung's 19.7M. A large adapter over a small
    # corpus is what a 0.05-nat expert looks like, so reach for target_steps
    # and max_samples before reaching for rank.
    lora_r: int = -1
    lora_alpha: int = -1
    lora_dropout: float = -1.0

    # ── the knobs that used to be UNPINNABLE literals ──────────────────────
    #
    # Each of these was a constant in build_config (or an env var), which made
    # a bundle unable to carry them: the fingerprinted value changed what the
    # build produces, and no recipe key could write it down. -1 / empty means
    # "the historical default stands", so every existing recipe keeps meaning
    # exactly what it meant.
    lr_lora: float = -1.0             # -1 = 2e-4
    specialist_save_steps: int = -1   # -1 = 200
    seed: int = -1                    # -1 = 42
    packing_strategy: str = ""        # "" = wrapped
    target_modules: List[str] = field(default_factory=list)  # [] = the three MLP projections


@dataclass
class MoE:
    """MoE routing architecture."""
    experts_per_tok: int = 2
    norm_topk_prob: bool = True
    # zero | random. `random` is the default: it seeds small noise, as Switch
    # and Mixtral do, because a perfectly symmetric zero-init gate collapses
    # onto a single expert (three trainings on one zero-init skeleton did, with
    # a different winner each time). `zero` still exists for verify_stitch's
    # bit-equality check - "is the skeleton well-formed" - not for training.
    router_init: str = "random"
    router_init_std: float = 0.02
    shared_expert_width: int = 1
    shared_expert_gate_fill: float = 0.02
    # NARROW EXPERTS. A fraction of the anchor's FFN intermediate size, so
    # the specialists still TRAIN at full width (the proven recipe) and the
    # stitch projects each expert's MLP down to this size via a seeded SVD
    # of its down projection - deterministic, so verify_stitch can still
    # prove bit-equality against the recomputed projection. 1.0 = the
    # historical full-width experts, byte-for-byte. The router, eval harness
    # and llama.cpp all read the resolved size from config.json and never
    # need to know the projection happened.
    #
    # What the knob BUYS: expert params shrink linearly with it, so 0.25
    # quarters the MoE's weight. What it COSTS: expert capacity. The SVD
    # keeps the dominant directions of the specialist's down projection, so
    # a specialist whose signal lives in a few directions loses little; one
    # whose signal is spread evenly loses a lot. The gauntlet measures the
    # knee - run the same recipe at 1.0, 0.5, 0.25 and compare enrichment.
    #
    # Dense layers stay at the ANCHOR width: mlp_only_layers keeps the
    # backbone's own FFN, and the GGUF converter cannot remap a dense FFN
    # into expert slots of a different width - so this knob refuses to
    # combine with moe.dense_layers at validate time.
    expert_ffn_width: float = 1.0
    # ANNOTATED, AND THAT IS THE FIX. This was `dense_layers = "auto"` with no
    # type annotation, which in a dataclass makes it a plain CLASS ATTRIBUTE
    # rather than a field. Three consequences, all silent:
    #
    #   * dataclasses.fields(MoE) did not contain it, so _build refused it with
    #     "moe.dense_layers is not a known key - IGNORED" - on the tool's own
    #     dnd template, which sets it.
    #   * a user's `moe: {dense_layers: [0,1,2]}` was therefore DISCARDED, and
    #     levers.translate read the class default forever, so the env lever it
    #     sets could never differ from "auto".
    #   * asdict() skipped it, so it was absent from recipe_id() - two recipes
    #     differing only in dense_layers hashed identically, which is the kind
    #     of thing that makes a resume pick up someone else's run.
    #
    # "auto" or an explicit list of layer indices to leave dense.
    dense_layers: Any = "auto"


@dataclass
class Gates:
    """Eval gate config."""
    base_evals: str = "auto"
    main_evals: str = "auto"
    # The pre-stitch expert check. `auto` runs weight divergence AND the
    # cross-domain loss matrix; `cheap` runs only the weight comparisons (CPU,
    # seconds); `skip` runs neither.
    #
    # Three settings rather than a bool because the two halves have wildly
    # different costs. The weight side is free at any model size. The loss side
    # loads every specialist and scores it on every domain - trivial at 0.5B,
    # a real bill at 32B - and it is also the ONLY one that can answer whether
    # the router has a gradient at all. Someone on a big run should be able to
    # keep the free half without buying the expensive one.
    experts: str = "auto"


@dataclass
class Runtime:
    """Runtime flags (precision, GPU config, hardware tier)."""
    precision: str = "float16"
    # None/False = train in bf16 (the only path that always works). True opts
    # into 4-bit TRAINING, which needs unsloth (save_pretrained_merged) - the
    # export quant is a GGUF concern and must not decide the training
    # precision. Bool-or-None, because False is a real answer that must not
    # read as "you did not say".
    load_in_4bit: Optional[bool] = None
    direct_load: bool = False
    alloc_conf: str = ""
    # SERVE THE TEACHER THROUGH vLLM. Previously env-only (MSMOE_VLLM),
    # which is the same mistake llama_cpp used to make one field down: the
    # knob that most changes how long a build takes was the one a recipe
    # could not carry, so "make the synth stage faster" meant editing the
    # environment of whatever launched the build - a systemd unit, if the
    # build was started from a viewer.
    #
    # It is not only a speed knob, which is why it belongs in the recipe
    # rather than the shell: it moves teacher_batch from 96 to 512 and
    # therefore changes WHAT gets generated, and it is already one of the
    # fingerprinted fields for exactly that reason.
    #
    # Bool-or-None like load_in_4bit above, and for the same reason: False
    # is a real answer that must not read as "you did not say". None leaves
    # MSMOE_VLLM to the environment, so nothing changes for anyone who
    # never writes it.
    use_vllm: Optional[bool] = None
    # THE ENGINE WINDOW, and it is the other half of `max_new: 0`.
    #
    # Asking a teacher for "as many tokens as it takes" only reaches as far
    # as max_model_len allows - so leaving that a constant made the
    # unbounded setting quietly bounded at 4096 with no way to say
    # otherwise. On a box with the VRAM for a bigger KV cache, that is the
    # knob that spends it.
    #
    # 0 keeps the shipped default. It costs memory quadratically-ish in the
    # KV cache, so it is a deliberate choice, not something to raise idly.
    vllm_max_len: int = 0
    hardware_tier: str = "xavier"  # nano | xavier | spark

    # ── the knobs that used to be UNPINNABLE ────────────────────────────────
    # None means "the environment may decide" (MSMOE_UNSLOTH / MSMOE_GRAD_CKPT,
    # folded in under --env-wins) or "the historical default stands".
    use_unsloth: Optional[bool] = None
    gradient_checkpointing: Optional[bool] = None
    attn_impl: str = ""              # "" = sdpa
    vllm_quantization: Optional[str] = None
    # WHERE llama.cpp LIVES. Previously env-only (MSMOE_LLAMA_CPP), which
    # makes the one path most likely to differ per box the one thing a recipe
    # could not carry - so a recipe you hand someone else silently exports
    # nothing on their machine. Empty means: look in the usual places.
    llama_cpp: str = ""


@dataclass
class Corpus:
    """How much text to gather per expert.

    THE KNOBS THAT WERE NOT THERE. These three were hardcoded in config, with
    the ONLY lever being --dryrun, which also relabels the run as a structural
    test and moves it to a different output directory. So there was no way to
    ask for what a first end-to-end run actually wants: a REAL build, all
    stages, real artifacts, just small enough to watch it finish.

    That is the opposite of the rule the rest of this tool follows - accept a
    minimum, fill sensible defaults, and let anyone who wants to twiddle knobs
    twiddle them. The defaults below are exactly the previous hardcoded values,
    so nothing changes for a recipe that does not mention them.

    `-1` on any field means "use the default for this run", which is how a
    dryrun still gets its smaller floor without the recipe having to know.
    """
    min_samples: int = -1        # floor per expert before the stage fails
    max_samples: int = -1        # cap per expert
    # Traces to GENERATE per generated expert. Distinct from max_samples
    # because that one is a CEILING on documents collected and this is a
    # TARGET for documents written - a teacher runs until it hits this
    # number, so it is time, not disk. Unset means the run default,
    # capped by max_samples when the recipe stated one.
    #
    # NOT `agent_samples`. It governs BOTH generated corpora - the tools
    # expert's traces AND generate_reasoning_traces, which reads the same
    # number (`n = config.num_agent_samples`). Naming a knob after one of
    # the two things it controls is how `data.code` happened; this one is
    # still free to name, so it gets named for the whole job.
    synth_samples: int = -1
    router_mix_total: int = -1   # rows in the router's stratified mix
    # Max files taken from ONE repository, per language. The token quota can
    # otherwise be satisfied entirely from a single large codebase - measured
    # at 78% of a C# corpus from one enterprise application, which trained a
    # house-style expert that passed every downstream check. Lower is more
    # diverse and needs more shards.
    per_repo_cap: int = -1
    # How many shards the scan may pull before giving up. Each is ~0.57 GB.
    # This was hardcoded at 80, so a recipe setting it was accepted by the
    # parser and silently ignored - which is worse than rejecting it, because
    # the run then fails for a reason the setting was meant to prevent.
    max_shards: int = -1
    # Tokens-per-character estimate used when sizing a corpus before it is
    # collected. UNPINNABLE for the bundle's whole life; -1 = the historical
    # 3.2.
    chars_per_token_est: float = -1.0


@dataclass
class Router:
    """How the router gate is trained. THE KNOB THAT MATTERED WAS NOT THERE.

    Same omission as Corpus above, and the docstring three classes up already
    states the rule this broke: accept a minimum, fill sensible defaults, let
    anyone who wants to twiddle knobs twiddle them. Every one of these was
    hardcoded in config.build_config.

    The router's own step count is the lever that decides whether a Ms.MoE
    actually routes. Measured on a 0.5B rung (same stitch, same experts): 150
    steps -> 1.06x enrichment, 500 -> 1.16x, 1000 -> 1.23x, 2000 -> 1.34x, and
    the curve was steepening, not flattening. Corpus quality, domain contrast,
    expert strength and the aux coefficient all measured ~no effect. The
    defaults buy 2,000 steps: router_mix_total 16,000 over batch 8 x accum 1.
    `batch` is 8 not 1 because the load-balancing loss must see a MIXED batch
    to mean anything - at batch 1 every batch is a single domain.

    `-1` means "use the default", so a recipe that does not mention this block
    behaves exactly as before.

    Note `corpus.router_mix_total` is the OTHER half of this - it sets how many
    rows the mix has, and lives with the corpus knobs because that is what it
    is. Steps = mix_total / (batch * accum) * epochs.
    """
    lr: float = -1.0             # learning rate for the gate
    batch: int = -1              # per-device batch
    accum: int = -1              # gradient accumulation
    epochs: float = -1.0         # passes over the router mix
    aux_loss_coef: float = -1.0  # load-balancing loss weight
    # Share of the router's mix drawn from GENERATED (synth) experts. The
    # remaining experts split what is left, evenly. Hardcoded at 0.15 since
    # the days when the only synth expert was one person's MCP traces - which
    # means a 3-expert build with one synth expert showed it to the router 15%
    # of the time while the other two took 42.5% each, and nobody could change
    # that from a recipe.
    agent_mix_fraction: float = -1.0
    # Share of the router mix held OUT of training to fit the gate's
    # temperature (see train/gatecal.py): the gate's softmax confidence runs
    # hot after training, and one scalar T - baked into the gate weights as
    # W/T, a plain rescale the GGUF export carries for free - makes the
    # probabilities honest. 0 disables; the fitted T and the before/after ECE
    # land in router_calibration.json and the eval report.
    gate_calib_fraction: float = 0.1
    # Recompute activations during the backward pass instead of storing
    # them. It is a MEMORY-FOR-SPEED trade, and the router pays it on every
    # step: the forward through the frozen MoE is recomputed in backward.
    # Measured on the Spark: 37 GB resident, 77 GB free, chip at 96% - the
    # trade was made for a box that is not this one. False is faster
    # wherever the activations fit; True stays the small-box default.
    grad_ckpt: bool = True


@dataclass
class EvalSpec:
    """The `eval:` block. We provide the floor; this is the door out of it.

    Documented in the README and read by eval.run_eval since the beginning -
    but there was no field here and `eval` was not in _KNOWN_TOP, so a user who
    wrote exactly what the README told them to got "eval is not a known
    top-level key - IGNORED" and their script never ran. The consumer existed;
    the schema did not.

    `script` replaces our eval entirely and is called as

        <script> --data-root R --output-root O --held-out F --num-samples N

    which is a contract a stranger can implement in any language they like.
    """
    script: str = ""
    mode: str = "all"              # routing | quality | all
    held_out_fraction: float = 0.1
    num_samples: int = 20
    dead_threshold: float = 1.2    # minimum router enrichment before "dead"
    # THE GENERATION BUDGET, WHICH WAS A HARDCODED 256 NO RECIPE COULD REACH.
    # Fine for an answer, fatal for a thinking trace: a `<think>` block alone
    # routinely runs past 256 tokens, so a reasoning run got cut off
    # mid-thought, the answer after the close tag was never generated, and the
    # `reasoned` metric reported "does not reliably reason" about a model that
    # reasons fine. -1 = you decide, and the decision is made from whether
    # this run writes traces at all - see pipeline.eval_max_new_tokens, because
    # one number here is wrong for somebody.
    max_new_tokens: int = -1


@dataclass
class SmokeSpec:
    """The `smoke:` block. Does the exported artifact generate at all?"""
    script: str = ""
    tokens: int = 48
    timeout: int = 300
    prompt: str = "Write a function that works."


@dataclass
class Roots:
    """Output directory templates.

    Empty = the tool's historical defaults (msmoe_data / msmoe_run_{size}).
    Set one and `{size}` is substituted with the resolved size, e.g.
    `data: corpora/{size}`. THE DEFAULTS USED TO BE `{size}/corpus` and
    `{size}/train` here while resolve_roots hardcoded msmoe_data - a recipe
    that never mentioned roots got neither, and a recipe that set roots got
    the hardcoded answer anyway. Empty means "you did not say", which is the
    only way a real default and a silent one can coexist.
    """
    data: str = ""
    output: str = ""


@dataclass
class Abliterate:
    """The `abliterate:` block. Decensor the base before training specialists.

    Three vendored cores sit behind one knob: `engine` picks which runs on
    the resolved base before the build is pointed at the decensored result.
    heretic is the frozen vendored copy every measured gauntlet number was
    made with; oathburn is its maintained fork (same knobs, same study);
    apostate is single-shot and deterministic (no study, full checkpoints
    only). Knobs that only one engine reads are REFUSED by validate rather
    than silently ignored - a recipe that asks for 200 trials and gets
    apostate's one pass would measure something it never asked for.
    `abliterate: true` is the on-ramp; a mapping customises the knobs below.
    """
    enabled: bool = False
    # Which vendored core runs: heretic | oathburn | apostate.
    engine: str = "heretic"
    # Apostate's method, read ONLY when engine: apostate - diode (default,
    # conditional gated refusal subtraction, one repurposed MLP neuron per
    # layer) or kcrn (closed-form key-conditional nulling).
    apostate_method: str = "diode"    # diode | kcrn
    n_trials: int = -1            # -1 = Heretic default (200 Optuna trials)
    seed: Optional[int] = None
    quantization: str = "none"    # none | bnb_4bit
    trial_index: Optional[int] = None     # None = first Pareto-front trial
    checkpoint_action: str = "continue"   # continue | restart
    export: str = "merge"         # merge | adapter
    # Which Heretic modifier the study searches: the classic direction
    # projection (abliteration) or ARA - Arbitrary-Rank Ablation, upstream
    # Heretic 2.x's default. This pipeline keeps ablation as the default
    # because every measured gauntlet number is ablation-shaped.
    modifier: str = "abliteration"  # abliteration | ara


@dataclass
@dataclass
class Loop:
    """The `loop:` block - loopwise, integrated as a MEASUREMENT first.

    The probe runs with frozen weights (minutes, no training), writes
    loop_probe.json and loop_probe.md beside the run, and the build
    continues with the base UNCHANGED - `probe_only: true` is the only
    supported shape today. The uptrain -> unroll path (actually training a
    loop into the base) ships separately, and validate refuses a recipe
    that asks for it rather than silently doing nothing.

    loopwise itself is NOT a dependency: preflight refuses `loop: enabled`
    on a box that cannot import it. It needs transformers >= 5.10, so it
    belongs in the trainer's venv - or one of its own.
    """
    enabled: bool = False
    probe_only: bool = True
    # Run the measurement at all. Probe and adapter coexist: apply a trained
    # loop, then probe the UNROLLED base to ask whether IT would loop again.
    probe: bool = True
    # Smallest fraction of decoder-layer parameters a loop candidate must
    # remove to count. Feeds loopwise's ProbeConfig.min_saving.
    min_saving: float = 0.10
    # The interpreter the probe runs in. Empty = the managed venv
    # (~/.msmoe/venvs/loopwise, made with `ms-moe-maker loop-venv --make`);
    # a path here names another environment that has loopwise installed.
    python: str = ""
    # A TRAINED loop adapter (HuggingFace id like gdm32569/loopwise-qwen2.5-0.5b
    # or a local dir): the stage loads it, unrolls it into a plain checkpoint
    # at {output_root}/looped_base, and repoints the build at that base.
    # Empty = no adapter. The base inside the adapter's own config wins -
    # this is not an operation on the recipe's base, it is a replacement.
    adapter: str = ""


@dataclass
class Recipe:
    """Complete recipe.  name/base are optional — auto-filled from
    template/tier when not provided."""
    name: str = ""
    base: str = ""
    # auto | reasoning | nonreasoning. Whether the base is a reasoning model
    # (thinking-token / step-by-step trace in its output). `auto` sniffs the
    # model id; set it explicitly when the id is not a known reasoning name.
    base_kind: str = "auto"
    experts: List[Expert] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION
    size: str = "auto"
    budget: Budget = field(default_factory=Budget)
    moe: MoE = field(default_factory=MoE)
    gates: Gates = field(default_factory=Gates)
    runtime: Runtime = field(default_factory=Runtime)
    roots: Roots = field(default_factory=Roots)
    corpus: Corpus = field(default_factory=Corpus)
    router: Router = field(default_factory=Router)
    eval: EvalSpec = field(default_factory=EvalSpec)
    smoke: SmokeSpec = field(default_factory=SmokeSpec)
    abliterate: Abliterate = field(default_factory=Abliterate)
    loop: Loop = field(default_factory=Loop)
    template: str = ""  # optional: "code" | "dnd" | "math" | "culinary"
    # bool | mapping. When truthy, a tools (MCP) expert is added to `experts`:
    # `true` uses the defaults, a mapping customises name/teacher/etc.
    tools_expert: Any = False
    # bool | mapping, the same shape and the same rules. When truthy a REASONING
    # expert is added to `experts` with `kind: synth` AND `reasoning: true` -
    # that source shape is what routes it to generate_reasoning_traces.
    reasoning_expert: Any = False

    @property
    def tokens_per_step(self) -> int:
        b = self.budget
        return b.max_seq_length * b.per_device_batch * b.grad_accum

    @property
    def tokens_per_expert(self) -> int:
        return self.budget.target_steps * self.tokens_per_step

    @property
    def warmup_steps(self) -> int:
        return max(self.budget.warmup_floor,
                   round(self.budget.warmup_ratio * self.budget.target_steps))

    @property
    def collect_tokens(self) -> int:
        return int(self.tokens_per_expert * self.budget.collect_headroom)

    def recipe_id(self) -> str:
        """The identity of the RECIPE AS WRITTEN. Not of the build.

        `load()` sets `_recipe_only_id` from a parse of the raw file, before
        any defaults are laid under it - because otherwise this moved with the
        box, and a recipe you email someone would have a different id on their
        machine. Two levels, two names: `recipe_id` is what you wrote,
        `config.build_id` is what will actually be built. Conflating them
        leaves no word for either.
        """
        pinned = getattr(self, "_recipe_only_id", "")
        if pinned:
            return pinned
        payload = {k: v for k, v in asdict(self).items()
                   if k not in ("runtime", "name")}
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


# ── parsing ────────────────────────────────────────────────────────────────────

_KNOWN_TOP = {
    "name", "base", "base_kind", "experts", "schema_version", "size", "budget",
    "moe", "gates", "runtime", "roots", "corpus", "router", "eval", "smoke",
    "template", "tools_expert", "reasoning_expert", "abliterate", "loop",
}


def _build(cls, data: Dict[str, Any], path: str,
           warnings: List[str]):
    """Construct a dataclass, reporting unknown keys."""
    fields = {f for f in cls.__dataclass_fields__}
    unknown = sorted(set(data) - fields)
    for u in unknown:
        warnings.append(f"{path}.{u} is not a known key - IGNORED "
                        f"(known: {', '.join(sorted(fields))})")
    return cls(**{k: v for k, v in data.items() if k in fields})


def _build_abliterate(raw: Any, warnings: List[str]) -> "Abliterate":
    """`abliterate: true` or a mapping -> an Abliterate. Anything else -> off."""
    if raw is True:
        return Abliterate(enabled=True)
    if isinstance(raw, dict):
        return _build(Abliterate, {"enabled": True, **raw}, "abliterate", warnings)
    return Abliterate(enabled=False)


def _build_loop(raw: Any, warnings: List[str]) -> "Loop":
    """`loop: true` or a mapping -> a Loop. Anything else -> off."""
    if raw is True:
        return Loop(enabled=True)
    if isinstance(raw, dict):
        return _build(Loop, {"enabled": True, **raw}, "loop", warnings)
    return Loop(enabled=False)


def _apply_template(data: Dict[str, Any]) -> Dict[str, Any]:
    """Merge a named template into the recipe dict.

    Template fields fill in wherever the recipe dict is empty / missing.
    The recipe's own values always win.
    """
    from .templates import apply_template

    tpl_name = data.get("template")
    if not tpl_name:
        return data

    try:
        return apply_template(data, tpl_name)
    except ValueError as exc:
        # Unknown template — leave recipe as-is but warn
        data.setdefault("_template_warnings", []).append(str(exc))
        return data


def parse(data: Dict[str, Any],
          defaults: Optional[Dict[str, Any]] = None) -> Tuple[Recipe, List[str]]:
    warnings: List[str] = []

    if not isinstance(data, dict):
        raise ValueError("a recipe must be a mapping at the top level")

    # Apply template first (fills name, base, experts, budget, etc.)
    data = _apply_template(data)

    # AN UNKNOWN TEMPLATE NAME, SAID OUT LOUD. _apply_template records it under
    # the underscore key; surface it as a regular warning here. main() used to
    # read it back off resolve()'s output dict, which never carried it - so a
    # typo'd `template:` greeted the user with "experts must list at least one
    # expert" instead of "unknown template, known: ...".
    warnings.extend(data.pop("_template_warnings", []) or [])

    # Keys starting with "_" are internal plumbing that apply_template writes
    # for config to read (_base_hint). Warning about them tells the user their
    # brand-new templated recipe is malformed, which it is not, and which they
    # cannot act on.
    for u in sorted(k for k in set(data) - _KNOWN_TOP
                    if not str(k).startswith("_")):
        warnings.append(f"{u} is not a known top-level key - IGNORED")

    raw_experts = data.get("experts") or []
    if not isinstance(raw_experts, list):
        raise ValueError("experts must be a list")
    experts: List[Expert] = []
    for i, e in enumerate(raw_experts):
        if not isinstance(e, dict):
            raise ValueError(f"experts[{i}] must be a mapping")
        src = e.get("source")
        if not isinstance(src, dict):
            raise ValueError(f"experts[{i}].source must be a mapping with a "
                             f"'kind' of hf | stack | synth | local")
        expert = _build(Expert, {k: v for k, v in e.items() if k != "source"},
                        f"experts[{i}]", warnings)
        expert.source = _build(Source, src, f"experts[{i}].source", warnings)
        experts.append(expert)

    # -- the tools (MCP) expert --------------------------------------------
    #
    # `tools_expert: true` is the on-ramp: it INJECTS a default tools expert so
    # a recipe with two code experts becomes a three-expert MoE with a
    # tool-calling specialist, no knowledge of synth plumbing required. A
    # mapping customises it. If an expert of that name already exists it is
    # USED (and marked as the tools expert) rather than duplicated.
    # THE DEFAULTS LAYER IS WHERE `true` GETS ITS CONTENT. `tools_expert: true`
    # is the whole point of the flag - one word, and the box's own answer for
    # what a tool-calling specialist should be fills in the rest. A mapping in
    # the recipe still overrides key by key.
    tools_defaults = dict((defaults or {}).get("tools_expert") or {})
    tools_expert = data.get("tools_expert", False)
    tools_name = ""
    # `if tools_expert:` treated `tools_expert: {}` as "off" - an empty
    # customisation mapping is still a REQUEST for the tools expert, just one
    # that changes nothing, so it must inject the defaults. A mapping (even an
    # empty one) or any truthy value asks; False/None/0/"" do not.
    if tools_expert or isinstance(tools_expert, dict):
        spec = dict(tools_defaults)
        if isinstance(tools_expert, dict):
            spec.update({k: v for k, v in tools_expert.items()
                         if not (isinstance(v, (int, float))
                                 and not isinstance(v, bool) and v == -1)})
        tools_name = str(spec.get("name") or DEFAULT_TOOLS_EXPERT_NAME).strip()
        if not any(e.name == tools_name for e in experts):
            src = {"kind": "synth",
                   "teacher": spec.get("teacher") or DEFAULT_TOOLS_EXPERT_TEACHER}
            # `kind` is fixed to synth (a tools expert IS generated); `name` is
            # the expert's name, not a source field. Everything else passes
            # through so _build can warn on typos rather than drop them.
            src.update({k: v for k, v in spec.items() if k not in ("name", "kind")})
            experts.append(Expert(
                name=tools_name,
                source=_build(Source, src, "tools_expert", warnings)))
    elif any(e.name == DEFAULT_TOOLS_EXPERT_NAME
             and getattr(getattr(e, "source", None), "kind", "") == "synth"
             for e in experts):
        # Legacy: an expert literally named "agentcore" with a synth source was
        # the tools expert before the flag existed. Honour it so existing
        # recipes keep their meaning without requiring the flag.
        tools_name = DEFAULT_TOOLS_EXPERT_NAME

    # -- the reasoning expert ----------------------------------------------
    #
    # The same on-ramp as `tools_expert`, deliberately identical down to the
    # empty-mapping rule, because two flags that look alike and behave
    # differently is worse than either behaviour on its own.
    #
    # The one thing that is NOT the same: the injected source carries
    # `reasoning: true` as well as `kind: synth`. Both are fixed rather than
    # passed through, for the same reason `kind` is fixed above - a
    # `reasoning_expert:` whose source could be talked out of reasoning is a
    # block that silently means nothing.
    #
    # There is deliberately no legacy-name branch here (the flag and the
    # concept arrived together, so no recipe predates it), which is why an
    # expert that merely has `reasoning: true` on it is NOT the reasoning
    # expert - it is a domain expert that thinks, and it keeps behaving
    # exactly as it did.
    reasoning_defaults = dict((defaults or {}).get("reasoning_expert") or {})
    reasoning_expert = data.get("reasoning_expert", False)
    reasoning_name = ""
    if reasoning_expert or isinstance(reasoning_expert, dict):
        spec = dict(reasoning_defaults)
        if isinstance(reasoning_expert, dict):
            spec.update({k: v for k, v in reasoning_expert.items()
                         if not (isinstance(v, (int, float))
                                 and not isinstance(v, bool) and v == -1)})
        reasoning_name = str(spec.get("name")
                             or DEFAULT_REASONING_EXPERT_NAME).strip()
        if not any(e.name == reasoning_name for e in experts):
            src = {"kind": "synth", "reasoning": True,
                   "teacher": (spec.get("teacher")
                               or DEFAULT_REASONING_EXPERT_TEACHER)}
            src.update({k: v for k, v in spec.items()
                        if k not in ("name", "kind", "reasoning")})
            experts.append(Expert(
                name=reasoning_name,
                source=_build(Source, src, "reasoning_expert", warnings)))

    rec = Recipe(
        name=data.get("name") or "",
        base=data.get("base") or "",
        base_kind=data.get("base_kind", "auto"),
        experts=experts,
        schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
        size=data.get("size", "auto"),
        budget=_build(Budget, data.get("budget") or {}, "budget", warnings),
        moe=_build(MoE, data.get("moe") or {}, "moe", warnings),
        gates=_build(Gates, data.get("gates") or {}, "gates", warnings),
        runtime=_build(Runtime, data.get("runtime") or {}, "runtime", warnings),
        roots=_build(Roots, data.get("roots") or {}, "roots", warnings),
        corpus=_build(Corpus, data.get("corpus") or {}, "corpus", warnings),
        router=_build(Router, data.get("router") or {}, "router", warnings),
        eval=_build(EvalSpec, data.get("eval") or {}, "eval", warnings),
        smoke=_build(SmokeSpec, data.get("smoke") or {}, "smoke", warnings),
        abliterate=_build_abliterate(data.get("abliterate"), warnings),
        loop=_build_loop(data.get("loop"), warnings),
        template=data.get("template", ""),
        tools_expert=tools_expert,
        reasoning_expert=reasoning_expert,
    )
    # The tools expert's NAME, as resolved by the injection above. A plain
    # instance attribute rather than a dataclass field so recipe_id() (asdict)
    # is not polluted with a value derivable from `experts`.
    rec.tools_expert_name = tools_name
    # Same treatment for the same reason: derivable from `experts`, so it stays
    # OFF the dataclass and out of asdict() - and therefore out of recipe_id().
    rec.reasoning_expert_name = reasoning_name
    # The template's base-family hint (apply_template writes it; parse exempts
    # underscore keys from typo warnings so it can travel silently). config's
    # _resolve_base turns it into the concrete checkpoint for the run's size.
    rec._base_hint = str(data.get("_base_hint") or "").strip()
    # Wire template tier → runtime hardware_tier
    t = data.get("default_tier") or data.get("tier")
    if t and t in ("nano", "xavier", "spark"):
        rec.runtime.hardware_tier = t
    return rec, warnings


def load(path: str, defaults_path: Optional[str] = None,
         include_user_defaults: bool = True
         ) -> Tuple[Recipe, List[str]]:
    """Read a recipe FILE, with the box's defaults underneath it.

    `parse` stays pure on purpose: a unit test that calls parse() must not
    inherit whatever is in the running user's ~/.msmoe/defaults.yaml, or it is
    not a unit test. Reading a path is the moment a box gets involved, so this
    is where the layers are applied.
    """
    text = open(path, encoding="utf-8").read()
    if path.endswith((".json",)):
        data = json.loads(text)
    else:
        try:
            import yaml
        except ImportError:
            raise SystemExit(
                "reading a .yaml recipe needs pyyaml (pip install pyyaml), or "
                "write the recipe as .json - the schema is identical either "
                "way.")
        data = yaml.safe_load(text) or {}

    resolved, prov, dwarns = _defaults.resolve(
        defaults_path, include_user=include_user_defaults)
    merged = _defaults.apply_to(data, resolved)
    rec, warns = parse(merged, defaults=resolved)
    # The recipe's own id, from the recipe alone. See Recipe.recipe_id.
    try:
        _bare, _ = parse(data)
        rec._recipe_only_id = _bare.recipe_id()
    except Exception:
        pass
    # Provenance travels WITH the recipe, so --plan and validate can print
    # where every non-recipe value came from without re-resolving.
    #
    # Content-only blocks are reported only when the recipe ASKED for them. A
    # box that defines what a tools expert should be has not put a tools expert
    # in a recipe that never mentions one, and listing it as an applied default
    # would be reporting more than we know - the failure this codebase keeps
    # finding, pointed at its own output.
    # The BOX travels with the recipe from the moment it was read off a path:
    # config asks the recipe for its resolved defaults rather than re-resolving
    # (and possibly re-deciding) them halfway down the stack.
    rec.resolved_defaults = resolved
    rec.defaults_digests = _defaults.file_digests(
        defaults_path, include_user=include_user_defaults)

    # WHERE IT CAME FROM, AND WHAT IT SAID.
    #
    # The manifest already stamps a sha256 of every DEFAULTS file a run
    # inherits, and stamped nothing at all about the recipe - so a finished run
    # could tell you the fingerprint of the config it resolved to and not the
    # text that produced it. `build_id` makes a rebuild VERIFIABLE; the text is
    # what makes it POSSIBLE. A run directory that cannot say what recipe built
    # it is incomplete on its own terms, before any viewer is involved.
    #
    # Set here rather than in parse() for the same reason the defaults are: a
    # path is the moment a box gets involved, and parse() stays pure. Dynamic
    # attributes, matching resolved_defaults and defaults_digests directly
    # above - every reader uses getattr with a default, so a Recipe built by
    # hand in a test is still a valid Recipe.
    rec.source_path = str(path)
    rec.source_text = text

    # THE BOX'S OWN TABLE, CHECKED OUT LOUD. merge_tiers refuses a malformed or
    # incomplete tier rather than raising - adding hardware should not be a
    # cliff - but a refusal nobody sees is the same as no check at all.
    # THE REASONING TABLE, CHECKED OUT LOUD TOO. Same rule as the tier table:
    # it refuses malformed entries rather than raising, so the warning is the
    # only thing between a typo in a tag style and a run that scores think
    # blocks as answers.
    from . import reasoning as _rz
    _, _, _rz_warns = _rz.load()
    dwarns = list(dwarns) + _rz_warns

    from ..box import hardware as _hw
    _table, _tier_warns = _hw.merge_tiers(resolved.get("tiers"))
    dwarns = list(dwarns) + _tier_warns
    _named = getattr(getattr(rec, "runtime", None), "hardware_tier", "")
    if _named and _named not in _table:
        dwarns.append(
            f"runtime.hardware_tier {_named!r} is not a tier on this box "
            f"({', '.join(sorted(_table))}) - the middle tier will be used. "
            f"Define it under `tiers:` in a defaults file if this machine "
            f"has one.")
    rec.defaults_provenance = {
        k: v for k, v in prov.items()
        if k.split(".")[0] not in _defaults.CONTENT_ONLY or data.get(k.split(".")[0])
    }
    return rec, list(dwarns) + list(warns)


# ── validation ────────────────────────────────────────────────────────────────

def validate(rec: Recipe) -> Tuple[List[str], List[str]]:
    """Return (errors, warnings). Errors mean do not build."""
    errs: List[str] = []
    warns: List[str] = []

    if rec.schema_version != SCHEMA_VERSION:
        warns.append(f"schema_version {rec.schema_version} != {SCHEMA_VERSION} "
                     f"- fields may be read differently than you intend")

    if rec.base_kind not in ("auto", "reasoning", "nonreasoning"):
        errs.append(f"base_kind must be auto | reasoning | nonreasoning, got "
                    f"{rec.base_kind!r}")

    # -- abliteration ---------------------------------------------------------
    if rec.abliterate.enabled:
        # THE ENGINE, AND WHICH KNOBS BELONG TO IT. heretic | oathburn share
        # the whole study surface (trials, seed, checkpoint journal, adapter
        # export); apostate is one deterministic pass, so every study-shaped
        # knob is refused with its remedy instead of quietly meaning nothing.
        if rec.abliterate.engine not in ("heretic", "oathburn", "apostate"):
            errs.append(f"abliterate.engine must be heretic | oathburn | "
                        f"apostate, got {rec.abliterate.engine!r}")
        if rec.abliterate.apostate_method not in ("diode", "kcrn"):
            errs.append(f"abliterate.apostate_method must be diode | kcrn, got "
                        f"{rec.abliterate.apostate_method!r}")
        if rec.abliterate.engine == "apostate":
            if rec.abliterate.n_trials != -1:
                errs.append("abliterate.n_trials has no meaning under engine: "
                            "apostate - it is single-shot deterministic and "
                            "runs no Optuna study. Remove the knob, or set "
                            "engine: heretic | oathburn for a searched "
                            "ablation.")
            if rec.abliterate.seed is not None:
                errs.append("abliterate.seed has no meaning under engine: "
                            "apostate - nothing is drawn at random, so there "
                            "is nothing to fix. Remove the knob.")
            if rec.abliterate.trial_index is not None:
                errs.append("abliterate.trial_index has no meaning under "
                            "engine: apostate - there is no study, so there "
                            "is no trial to pick. Remove the knob.")
            if rec.abliterate.checkpoint_action != "continue":
                errs.append("abliterate.checkpoint_action has no meaning under "
                            "engine: apostate - there is no study journal to "
                            "continue or restart. Remove the knob.")
            if rec.abliterate.export != "merge":
                errs.append("abliterate.export: adapter has no meaning under "
                            "engine: apostate - it writes full checkpoints "
                            "and has no adapter export. Set export: merge.")
            if rec.abliterate.quantization != "none":
                errs.append("abliterate.quantization is a Heretic search-load "
                            "knob (bnb_4bit during the study); apostate has "
                            "no search to load. Remove the knob.")
            if rec.abliterate.modifier != "abliteration":
                errs.append("abliterate.modifier is a Heretic modifier choice; "
                            "apostate picks its method with "
                            "abliterate.apostate_method instead. Remove the "
                            "knob.")
        elif rec.abliterate.apostate_method != "diode":
            errs.append("abliterate.apostate_method only applies when engine: "
                        "apostate - remove it, or set engine: apostate.")
        if rec.abliterate.quantization not in ("none", "bnb_4bit"):
            errs.append(f"abliterate.quantization must be none | bnb_4bit, got "
                        f"{rec.abliterate.quantization!r}")
        if rec.abliterate.export not in ("merge", "adapter"):
            errs.append(f"abliterate.export must be merge | adapter, got "
                        f"{rec.abliterate.export!r}")
        if rec.abliterate.checkpoint_action not in ("continue", "restart"):
            errs.append(f"abliterate.checkpoint_action must be continue | restart, "
                        f"got {rec.abliterate.checkpoint_action!r}")
        if rec.abliterate.modifier not in ("abliteration", "ara"):
            errs.append(f"abliterate.modifier must be abliteration | ara, got "
                        f"{rec.abliterate.modifier!r} - a typo here would "
                        f"otherwise silently run the wrong decensoring method")
        if rec.abliterate.n_trials != -1 and rec.abliterate.n_trials < 1:
            errs.append(f"abliterate.n_trials must be -1 (default) or >= 1, got "
                        f"{rec.abliterate.n_trials}")
        if rec.abliterate.seed is not None and rec.abliterate.seed < 0:
            errs.append(f"abliterate.seed must be >= 0 or unset, got "
                        f"{rec.abliterate.seed}")
        if rec.abliterate.trial_index is not None and rec.abliterate.trial_index < 0:
            errs.append(f"abliterate.trial_index must be >= 0 or unset, got "
                        f"{rec.abliterate.trial_index}")

    # -- loop ----------------------------------------------------------------
    if rec.loop.enabled and not rec.loop.probe_only:
        errs.append(
            "loop.probe_only must stay true - the uptrain->unroll path ships "
            "separately, and a recipe asking for training it cannot receive "
            "would read as though it happened")
    if rec.loop.enabled and not rec.loop.probe and not rec.loop.adapter:
        errs.append("loop.enabled with neither the probe nor an adapter "
                    "does nothing - set probe: true or adapter: <id>")
    if rec.loop.enabled and not 0 < rec.loop.min_saving < 1:
        errs.append(f"loop.min_saving must be in (0, 1), got "
                    f"{rec.loop.min_saving} - it is the fraction of decoder "
                    f"parameters a loop candidate must remove to count")

    # -- base model architecture --------------------------------------------
    #
    # The single most expensive failure this tool can have is a base model it
    # can fine-tune but cannot stitch. Catch it here, where it costs two
    # seconds on a laptop, not at stage 4 after every specialist has trained.
    if rec.base:
        from .pipeline import SUPPORTED_BASE_HINTS, SUPPORTED_MOE_ARCHS
        low = rec.base.lower()
        if not any(hint in low for hint in SUPPORTED_BASE_HINTS):
            errs.append(
                f"base {rec.base!r} is not a supported MoE architecture. "
                f"The specialists would train fine and the build would then "
                f"fail at the stitch stage, after every expert had trained. "
                f"Supported today: "
                f"{', '.join(sorted(SUPPORTED_MOE_ARCHS.values()))}. "
                f"Leave `base` empty to get a supported default for your size.")
        # AN EXPLICIT BASE THAT WILL BE SWAPPED, SAID OUT LOUD.
        #
        # _resolve_base treats a base whose id contains neither "abliterated"
        # nor "Instruct" as "you probably meant the instruct variant" and
        # substitutes the table's entry for your size. That may well be what
        # you wanted - but it is a GUESS overriding an EXPLICIT statement, and
        # it happens without a word, so `base: Qwen/Qwen2.5-Coder-0.5B` builds
        # a different model than the one written down. Warn rather than change
        # the behaviour: existing recipes depend on the substitution.
        # CASE-INSENSITIVE ON BOTH SIDES OF THE SUBSTITUTION. The resolver in
        # pipeline._resolve_base and this warning once disagreed on case, so a
        # lowercase-instruct id was swapped in silence - the warning that
        # promises to say so never fired.
        if not any(h in rec.base.lower() for h in ("abliterated", "instruct")):
            warns.append(
                f"base {rec.base!r} names neither an instruct nor an "
                f"abliterated model, so the build will SUBSTITUTE this size's "
                f"instruct variant instead of using it. If you meant this "
                f"exact checkpoint, name the variant explicitly, or set it "
                f"under `models:` in a defaults file where an explicit answer "
                f"is honoured as written.")

    # -- routing measurability ----------------------------------------------
    #
    # top-k == expert count is legal and runs fine - it is just a dense
    # ensemble of every expert - but it makes the ROUTER a no-op, and it makes
    # the dead-expert measurement impossible rather than merely difficult:
    # every expert is selected on every token, so the shares are 1/E by
    # arithmetic and read exactly like a router that ignores its input.
    #
    # A warning, not an error, because someone may genuinely want the dense
    # ensemble. But they should know they have given up the thing this project
    # is for.
    if rec.experts and rec.moe.experts_per_tok >= len(rec.experts):
        warns.append(
            f"moe.experts_per_tok={rec.moe.experts_per_tok} equals the expert "
            f"count ({len(rec.experts)}), so every expert is selected on every "
            f"token and the router cannot discriminate. `eval --mode routing` "
            f"will report UNMEASURABLE. Use experts_per_tok=1 AND "
            f"norm_topk_prob=false for a 2-expert MoE, or add a third expert "
            f"and keep top-2.")

    # -- the two injected specialists must not be the same expert -----------
    #
    # Each injection USES an existing expert of its name rather than
    # duplicating it, which is right in isolation and a silent collapse when
    # both names are the same word: one expert, two jobs. Downstream then asks
    # it BOTH "are you the tools expert" (router quota, MCP formatting) and
    # "are you the reasoning expert" (trace generation), and builder writes a
    # tool-call corpus and a think-block corpus for the same slot - whichever
    # generator runs last wins, by ordering rather than by decision. Refuse it
    # here, where it costs a second.
    _tools_n = getattr(rec, "tools_expert_name", "")
    _reason_n = getattr(rec, "reasoning_expert_name", "")
    if _tools_n and _tools_n == _reason_n:
        errs.append(
            f"tools_expert and reasoning_expert are both named {_tools_n!r}, "
            f"so they are ONE expert with two jobs: it would be handed tool "
            f"traces and reasoning traces for the same corpus slot and only "
            f"one would survive. Give one of them its own `name:` - the "
            f"reasoning expert defaults to {DEFAULT_REASONING_EXPERT_NAME!r}.")

    # -- experts ------------------------------------------------------------
    if not rec.experts:
        errs.append("experts must list at least one expert")
    if len(rec.experts) < 2:
        errs.append("at least 2 experts are needed; a 1-expert MoE is a dense "
                    "model with extra steps")
    names = [e.name for e in rec.experts]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        errs.append(f"duplicate expert names: {sorted(dupes)} - expert index "
                    f"follows this list and is stamped into config.json; two "
                    f"with one name makes every downstream analysis ambiguous")
    for e in rec.experts:
        if not e.name or not e.name.replace("_", "").isalnum():
            errs.append(f"expert name {e.name!r} must be alphanumeric/underscore "
                        f"- it becomes a directory and a filename")
        if e.name != e.name.lower():
            # HARD ERROR, NOT A WARNING. This is not a style note. data/synth.py
            # keys every corpus by safe_name(expert), which lowercases, and
            # run/builder.py looks the corpus up by the RAW name - so `Bestiary`
            # files bestiary_code.jsonl and then dies with "No data path for
            # expert Bestiary" two experts into fine-tuning, with the scrape and
            # the first specialist already paid for. Refuse it at parse time,
            # where it costs nothing.
            errs.append(f"expert name {e.name!r} must be lowercase - the "
                        f"pipeline files this expert's corpus under "
                        f"{e.name.lower()!r} and then looks it up under "
                        f"{e.name!r}, which fails after the scrape")
        s = e.source
        if s:
            kind_errs, kind_warns = corpus.check(s.kind, s)
            errs.extend(f"{e.name}: {m}" for m in kind_errs)
            warns.extend(f"{e.name}: {m}" for m in kind_warns)

            # PER-SOURCE NUMBERS, refused rather than silently ignored or
            # silently clamped.
            if s.max_shards is not None and s.max_shards < 1:
                errs.append(f"{e.name}: source.max_shards must be >= 1, got "
                            f"{s.max_shards}")
            if s.examples != -1 and s.examples < 1:
                errs.append(f"{e.name}: source.examples must be -1 (run "
                            f"default) or >= 1, got {s.examples}")
            if e.tokens is not None and e.tokens < 1:
                errs.append(f"{e.name}: expert.tokens must be unset or >= 1, "
                            f"got {e.tokens}")

            if s.kind == "stack" and s.language:
                warns.append(f"{e.name}: source.kind=stack language {s.language!r} "
                             f"must be spelled EXACTLY as the corpus spells it")
            if getattr(s, "reasoning", False) and s.kind != "synth":
                # reasoning: true GENERATES reasoning traces and ignores the
                # scraped source. Say so rather than silently not scraping.
                warns.append(
                    f"{e.name}: source.reasoning=true generates reasoning "
                    f"traces, so the {s.kind!r} source is NOT collected. This "
                    f"is the R1-distill recipe - a reasoning teacher writes "
                    f"<think>…answer pairs for this specialist.")
            if s.kind == "synth":
                if s.teacher:
                    small = any(t in s.teacher for t in
                                ("0.5B", "1.5B", "3B", "0.6B", "1B", "2B"))
                    if small:
                        warns.append(
                            f"{e.name}: teacher {s.teacher!r} looks small. "
                            f"A 0.5B teacher is too weak to emit schema-valid "
                            f"tool calls; 7B is the smallest that reliably clears it.")

    # -- budget -------------------------------------------------------------
    b = rec.budget
    if b.target_steps <= 0:
        errs.append("budget.target_steps must be > 0")
    if not 0 <= b.warmup_ratio <= 0.5:
        errs.append(f"budget.warmup_ratio {b.warmup_ratio} is outside 0..0.5")
    if b.target_steps and rec.warmup_steps / b.target_steps > 0.2:
        warns.append(
            f"warmup is {100*rec.warmup_steps/b.target_steps:.0f}% of the "
            f"schedule ({rec.warmup_steps}/{b.target_steps}). Above ~20% the "
            f"loss curve flattens for schedule reasons and reads as "
            f"data-starvation. Raise target_steps or lower warmup_ratio.")
    if b.per_device_batch * b.grad_accum != 8:
        warns.append(
            f"effective batch is {b.per_device_batch * b.grad_accum}, not 8. "
            f"Fine - but the PRODUCT is the thing that must stay constant if "
            f"you are comparing against earlier rungs.")

    # -- moe ----------------------------------------------------------------
    m = rec.moe
    if not 1 <= m.experts_per_tok <= max(len(rec.experts), 1):
        errs.append(f"moe.experts_per_tok {m.experts_per_tok} must be between "
                    f"1 and the number of experts ({len(rec.experts)})")
    if isinstance(m.dense_layers, str):
        if m.dense_layers != "auto":
            errs.append(f"moe.dense_layers must be 'auto' or a list of ints, "
                        f"got {m.dense_layers!r}")
    elif isinstance(m.dense_layers, list):
        if any(not isinstance(x, int) or x < 0 for x in m.dense_layers):
            errs.append("moe.dense_layers must be non-negative ints")
        if len(set(m.dense_layers)) != len(m.dense_layers):
            errs.append("moe.dense_layers has duplicates")
        if m.dense_layers:
            warns.append(
                f"{len(m.dense_layers)} dense layers set explicitly. This is "
                f"architecture and is fixed at STITCH time - re-running with a "
                f"different value does NOTHING once a skeleton exists.")
    else:
        errs.append("moe.dense_layers must be 'auto' or a list")
    if m.shared_expert_width == 0:
        errs.append("moe.shared_expert_width=0 produces a zero-element GGUF "
                    "tensor whose element count overflows llama.cpp's loader")
    # TOP-1 WITH norm_topk_prob=TRUE SEVERS THE ROUTER FROM THE LOSS.
    #
    # This is not a tuning preference, it is arithmetic, and it cost a full
    # diagnostic arc on the first real 0.5B build. Qwen2MoeSparseMoeBlock does
    #
    #     routing_weights, selected = topk(routing_weights, top_k, dim=-1)
    #     if norm_topk_prob:
    #         routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
    #
    # and at top_k=1 that sum IS routing_weights. It divides by itself. Every
    # token's weight becomes the constant 1.0, d(w/w)/dw = 0, and the gate
    # receives NO GRADIENT FROM THE LM LOSS AT ALL. The only signal left is the
    # load-balancing aux loss, which pushes toward uniform - so training the
    # router harder makes it MORE uniform, which is exactly what we measured:
    # enrichment went 1.02x -> 1.00x after tripling the steps, on a model whose
    # experts had a measured 0.49-nat cross-domain loss gap sitting unused.
    #
    # At top-1 the correct formulation is Switch Transformer's: scale the
    # expert output by the gate probability p, which is what carries the
    # gradient. That is norm_topk_prob=false.
    #
    # An ERROR, not a warning, because there is no configuration in which this
    # combination does what the user wants. It does not produce a worse router;
    # it produces a router that cannot train.
    if m.experts_per_tok == 1 and m.norm_topk_prob:
        errs.append(
            "moe.experts_per_tok=1 with moe.norm_topk_prob=true severs the "
            "router from the loss: normalising a single top-k weight divides "
            "it by itself, so every routing weight is the constant 1.0 and the "
            "gate gets zero gradient from the LM loss. The router can only "
            "move toward uniform, driven by the aux loss. Set "
            "moe.norm_topk_prob=false (this is Switch Transformer's top-1 "
            "formulation), or use experts_per_tok>=2 with 3+ experts.")

    # The scaling warning applies to top-k >= 2, where normalisation is a real
    # choice. At top-1 it is the ONLY correct setting, so warning about it
    # there pushed users straight into the error above.
    if m.router_init not in ("zero", "random"):
        errs.append(f"moe.router_init must be zero | random, got "
                    f"{m.router_init!r}")
    if m.router_init == "random" and not (0 < m.router_init_std <= 0.5):
        errs.append(f"moe.router_init_std {m.router_init_std} must be in "
                    f"(0, 0.5] - larger and the untrained MoE routes on noise")

    if not m.norm_topk_prob and m.experts_per_tok >= 2:
        warns.append("moe.norm_topk_prob=false scales the stitched model to "
                     "~0.40x at init, so the router trains on the wrong problem")

    # -- gates --------------------------------------------------------------
    for g, v in (("base_evals", rec.gates.base_evals),
                 ("main_evals", rec.gates.main_evals)):
        if v not in GATE_MODES:
            errs.append(f"gates.{g} must be auto | manual | skip, got {v!r}")
    # AN IMPOSSIBLE FLOOR, CAUGHT BEFORE THE SCAN RATHER THAN AFTER IT.
    # min_samples is a floor and max_samples is a ceiling; a floor above the
    # ceiling can never be satisfied, and the scan would walk shards until the
    # cap discovering that. An UNSET ceiling is still a ceiling - the run will
    # use its production default - so the comparison uses the effective cap.
    _eff_max = rec.corpus.max_samples if rec.corpus.max_samples > 0 else 100_000
    if rec.corpus.min_samples > 0 and rec.corpus.min_samples > _eff_max:
        errs.append(
            f"corpus.min_samples ({rec.corpus.min_samples}) is above the "
            f"effective corpus.max_samples ({_eff_max}) - the floor is higher "
            f"than the ceiling, so no scan can satisfy it")

    # A MIX THE CEILING CANNOT FILL. Same family as the check above, one step
    # further out: corpus.max_samples caps what each expert may collect, and
    # the router later asks for its share of router_mix_total out of the
    # `.train` split of exactly that. If the cap is below what the mix needs,
    # the corpus stage passes, every specialist trains, and the router comes up
    # short of quota on every expert - hours later, reported as a gate that
    # would not learn. Refuse in two seconds on a laptop instead. An unset cap
    # uses the production default, so a huge mix with a silent cap is refused
    # too rather than discovered hours in.
    from .pipeline import router_doc_need
    _mix = (rec.corpus.router_mix_total
            if rec.corpus.router_mix_total > 0 else 16_000)
    _frac = (rec.router.agent_mix_fraction
             if rec.router.agent_mix_fraction >= 0 else 0.15)
    _need = router_doc_need(rec, _mix, _frac)
    if _need > _eff_max:
        errs.append(
            f"corpus.max_samples (effectively {_eff_max:,}"
            + (" - unset, so the production default applies)" if rec.corpus.max_samples <= 0 else ")")
            + f" cannot feed a {_mix:,}-row router mix: each expert would "
            f"need about {_need:,} collected docs so its share survives the "
            f"held-out split. Raise corpus.max_samples to {_need:,}+, lower "
            f"corpus.router_mix_total, or buy the same router steps more "
            f"cheaply with router.epochs "
            f"(steps = router_mix_total x epochs / (batch x accum)).")

    if rec.gates.experts not in ("auto", "cheap", "skip"):
        errs.append(f"gates.experts must be auto | cheap | skip, got "
                    f"{rec.gates.experts!r}")
    if rec.gates.main_evals == "auto":
        warns.append("gates.main_evals=auto removes the third switch. The "
                     "expensive suite will run unattended on whatever the "
                     "build produced, including a NaN'd model that generates "
                     "at full speed and emits one token forever.")

    # -- numbers that must mean something -------------------------------------
    #
    # Values that validate clean and then produce nonsense: a router that
    # trains zero steps, a token target that is negative, a size that silently
    # resolves to a different model. Every one of these is refused HERE, on a
    # laptop, because "it parsed" is not "it means what you meant".
    from ..box.describe import EVAL_MODES
    if rec.size not in ("auto", ""):
        from .pipeline import model_sizes as _model_sizes
        if rec.size not in _model_sizes(rec):
            errs.append(
                f"size {rec.size!r} is not a known size on this box "
                f"({', '.join(sorted(_model_sizes(rec)))}) - it would "
                f"silently resolve to the tier default and build a different "
                f"model than the one written down. Set `size: auto` to take "
                f"the tier's default on purpose.")

    bud = rec.budget
    if bud.max_seq_length <= 0:
        errs.append(f"budget.max_seq_length must be > 0, got {bud.max_seq_length}")
    if bud.collect_headroom <= 0:
        errs.append(f"budget.collect_headroom must be > 0 - it scales the "
                    f"token target, so {bud.collect_headroom} collects a "
                    f"negative amount")
    if bud.lora_r != -1 and not (1 <= bud.lora_r <= 256):
        errs.append(f"budget.lora_r must be -1 (tier default) or 1-256, got "
                    f"{bud.lora_r} - 0 is not 'you decide', -1 is")
    if bud.lora_alpha != -1 and bud.lora_alpha < 1:
        errs.append(f"budget.lora_alpha must be -1 or >= 1, got {bud.lora_alpha}")
    if bud.lora_dropout != -1 and not (0.0 <= bud.lora_dropout <= 1.0):
        errs.append(f"budget.lora_dropout must be -1 or in [0, 1], got "
                    f"{bud.lora_dropout}")
    # The formerly-unpinnable knobs: -1/empty is "the historical default",
    # anything else must at least be arithmetically sane.
    # SAME YAML 1.1 TRAP AS router.lr ONE SCREEN DOWN. `2e-4` parses as the
    # STRING '2e-4' - the spec wants a dot in the mantissa (2.0e-4) - so the
    # comparison below would raise TypeError and turn a typo into a crash
    # that validate reports as a traceback instead of a named error.
    if isinstance(bud.lr_lora, str):
        errs.append(f"budget.lr_lora must be a number, got the string "
                    f"{bud.lr_lora!r}. YAML only reads an exponent as a float "
                    f"when the mantissa has a decimal point - write "
                    f"{bud.lr_lora.replace('e', '.0e', 1)} if that is what "
                    f"you meant.")
    elif bud.lr_lora != -1 and bud.lr_lora <= 0:
        errs.append(f"budget.lr_lora must be -1 (2e-4) or > 0, got {bud.lr_lora}")
    if bud.specialist_save_steps != -1 and bud.specialist_save_steps < 1:
        errs.append(f"budget.specialist_save_steps must be -1 (200) or >= 1, "
                    f"got {bud.specialist_save_steps}")
    if bud.target_modules and len(set(bud.target_modules)) != len(bud.target_modules):
        errs.append(f"budget.target_modules has duplicates: {bud.target_modules}")
    if rec.corpus.chars_per_token_est != -1 and rec.corpus.chars_per_token_est <= 0:
        errs.append(f"corpus.chars_per_token_est must be -1 (3.2) or > 0, got "
                    f"{rec.corpus.chars_per_token_est}")
    # 0 IS UNBOUNDED HERE, AND REFUSING IT LOCKED THE FEATURE SHUT. `0` means
    # "as far as the engine window allows": it is what _resolve_max_new turns
    # into None, what the vLLM teacher passes as max_tokens=None, what
    # _HFTeacher._budget resolves against max_position_embeddings, what the
    # vllm_max_len knob help calls "the real ceiling when a teacher budget is
    # set to 0 for unbounded" - and what the runtime NOTE tells you to set
    # when generations hit the cap. That NOTE fired seven times in one real
    # build, and the recipe it recommended would not load, because this check
    # read `< 1`. Every layer implemented unbounded and this line stood in
    # the door. A budget of zero tokens is not a thing anybody wants, so the
    # literal reading is dead space and it belongs to unbounded.
    for knob, val in (("teacher_max_new", bud.teacher_max_new),
                      ("agent_teacher_max_new", bud.agent_teacher_max_new),
                      ("domain_teacher_max_new", bud.domain_teacher_max_new),
                      ("reasoning_teacher_max_new",
                       bud.reasoning_teacher_max_new)):
        if val < -1:
            errs.append(f"budget.{knob} must be -1 (default), 0 (unbounded - "
                        f"as far as the engine window allows) or >= 1, got "
                        f"{val}")

    from ..box.describe import OVERRUN_POLICIES
    if bud.teacher_overrun not in OVERRUN_POLICIES:
        errs.append(f"budget.teacher_overrun must be one of "
                    f"{', '.join(OVERRUN_POLICIES)}, got "
                    f"{bud.teacher_overrun!r} - a typo here would otherwise "
                    f"read as `discard` and quietly throw away every "
                    f"generation the policy was added to save")
    if bud.teacher_answer_reserve != -1 and bud.teacher_answer_reserve < 1:
        errs.append(f"budget.teacher_answer_reserve must be -1 (a quarter of "
                    f"the loop's budget) or >= 1, got "
                    f"{bud.teacher_answer_reserve} - 0 reserves nothing to "
                    f"write the answer with, which is the same as discarding "
                    f"the generation but slower")

    r = rec.router
    if r.batch != -1 and r.batch < 1:
        errs.append(f"router.batch must be -1 or >= 1, got {r.batch}")
    if r.batch == 1:
        warns.append("router.batch=1 means every batch is a single domain - "
                     "the aux loss sees no mixing. The default is 8.")
    if r.accum != -1 and r.accum < 1:
        errs.append(f"router.accum must be -1 or >= 1, got {r.accum}")
    if r.epochs != -1 and r.epochs <= 0:
        errs.append(f"router.epochs must be -1 (default) or > 0, got {r.epochs} "
                    f"- zero epochs is a router that trains zero steps and "
                    f"reads as a design failure")
    # YAML 1.1 IS WHY THIS CHECKS THE TYPE FIRST.
    # `lr: 3e-4` parses as the STRING '3e-4', not a float - the spec wants a
    # dot in the mantissa (3.0e-4) or a signed exponent (3e-04 still fails).
    # _knob then does `value < 0`, catches the TypeError, and silently returns
    # its default: recipe.flow-0.5B.yaml carried `lr: 3e-4  # was 1e-4` for its
    # whole life and trained the router at 1e-4 anyway. A knob that cannot be
    # compared is a knob that was never set, so say so here rather than
    # discovering it as a crash in validate or, worse, not at all.
    if isinstance(r.lr, str):
        errs.append(f"router.lr must be a number, got the string {r.lr!r}. "
                    f"YAML only reads an exponent as a float when the mantissa "
                    f"has a decimal point - write {r.lr.replace('e', '.0e', 1)} "
                    f"if that is what you meant.")
    elif r.lr != -1 and r.lr <= 0:
        errs.append(f"router.lr must be -1 or > 0, got {r.lr}")
    if r.aux_loss_coef != -1 and r.aux_loss_coef < 0:
        errs.append(f"router.aux_loss_coef must be -1 or >= 0, got "
                    f"{r.aux_loss_coef}")
    if r.agent_mix_fraction != -1 and not (0.0 <= r.agent_mix_fraction <= 1.0):
        errs.append(f"router.agent_mix_fraction must be -1 or in [0, 1], got "
                    f"{r.agent_mix_fraction}")
    if not 0.0 <= r.gate_calib_fraction <= 0.5:
        errs.append(f"router.gate_calib_fraction must be in [0, 0.5], got "
                    f"{r.gate_calib_fraction} - more than half the mix held "
                    f"out leaves the gate nothing to train on")

    if m.experts_per_tok < 1:
        errs.append(f"moe.experts_per_tok must be >= 1, got {m.experts_per_tok}")
    if m.shared_expert_width < 0:
        errs.append(f"moe.shared_expert_width must be >= 0, got "
                    f"{m.shared_expert_width}")
    if not 0 < m.expert_ffn_width <= 1:
        errs.append(f"moe.expert_ffn_width must be in (0, 1], got "
                    f"{m.expert_ffn_width}")
    if m.expert_ffn_width < 1 and m.dense_layers not in ("auto", None, []):
        errs.append(
            f"moe.expert_ffn_width < 1 cannot combine with "
            f"moe.dense_layers={m.dense_layers}: dense layers keep the "
            f"anchor's FFN width, and the GGUF converter cannot remap a "
            f"full-width dense FFN into narrow expert slots. Drop "
            f"dense_layers or keep experts at full width.")

    for knob, val in (("min_samples", rec.corpus.min_samples),
                      ("max_samples", rec.corpus.max_samples),
                      ("synth_samples", rec.corpus.synth_samples),
                      ("router_mix_total", rec.corpus.router_mix_total),
                      ("max_shards", rec.corpus.max_shards)):
        if val != -1 and val < 1:
            errs.append(f"corpus.{knob} must be -1 (default) or >= 1, got {val}")
    if rec.corpus.per_repo_cap != -1 and rec.corpus.per_repo_cap < 0:
        errs.append(f"corpus.per_repo_cap must be -1 (default), 0 (no cap), or "
                    f">= 1, got {rec.corpus.per_repo_cap}")

    if rec.smoke.tokens <= 0:
        errs.append(f"smoke.tokens must be >= 1, got {rec.smoke.tokens}")
    if rec.smoke.timeout <= 0:
        errs.append(f"smoke.timeout must be >= 1, got {rec.smoke.timeout}")

    if rec.eval.mode not in EVAL_MODES:
        errs.append(f"eval.mode must be one of {', '.join(EVAL_MODES)}, got "
                    f"{rec.eval.mode!r} - a typo here would otherwise run the "
                    f"whole build and refuse only at the eval at the end")
    if not (0.0 < rec.eval.held_out_fraction < 0.5):
        errs.append(f"eval.held_out_fraction must be in (0, 0.5), got "
                    f"{rec.eval.held_out_fraction} - at 0.5+ the router's train "
                    f"split is smaller than the test split, and two numbers for "
                    f"one fact is exactly what this field exists to kill")
    if rec.eval.num_samples < 1:
        errs.append(f"eval.num_samples must be >= 1, got {rec.eval.num_samples}")
    if rec.eval.dead_threshold <= 0:
        errs.append(f"eval.dead_threshold must be > 0, got "
                    f"{rec.eval.dead_threshold}")
    # -1 IS THE SENTINEL, 0 IS A MISTAKE. Same rule the README sets in bold and
    # the same shape corpus.per_repo_cap uses: the sentinel is spelled -1, and
    # 0 here would generate nothing and score the empty string against every
    # reference - a full eval reporting zeros that look like a model failure.
    # 0 IS UNBOUNDED, THE SAME WAY IT IS FOR EVERY TEACHER BUDGET. It used
    # to be refused here on the grounds that "0 generates nothing" - the
    # literal reading, and the one nobody means. The run that made the case
    # for changing it capped eval at 1024 and reported SIXTEEN OF SIXTEEN
    # generations cut off for five separate experts, which makes every score
    # in those rows a score on an amputated answer and `reasoned` a lower
    # bound rather than a measurement. The advisory said "raise
    # eval.max_new_tokens and ask again"; there was no spelling of "raise it
    # until the answer is done."
    if rec.eval.max_new_tokens < -1:
        errs.append(f"eval.max_new_tokens must be -1 (you decide: 256, or "
                    f"1024 when the run writes thinking traces), 0 (unbounded "
                    f"- as far as the model window allows) or >= 1, got "
                    f"{rec.eval.max_new_tokens}")
    if rec.eval.max_new_tokens == 0:
        warns.append("eval.max_new_tokens=0 lets every sample generate until "
                     "it stops on its own or fills the model window. That is "
                     "the honest setting for a `reasoned` number you intend "
                     "to trust, and it is the expensive one: eval generation "
                     "time is linear in this budget, and it is paid once per "
                     "sample per expert per surface. Measure a run you care "
                     "about; do not leave it on for a shakedown.")

    # -- roots --------------------------------------------------------------
    # Both empty = the tool's defaults (msmoe_data / msmoe_run_{size}), which
    # differ by construction - only compare what the recipe actually SAID.
    if rec.roots.data and rec.roots.output and rec.roots.data == rec.roots.output:
        errs.append("roots.data and roots.output must differ")
    if rec.roots.output and "{size}" not in rec.roots.output:
        warns.append("roots.output has no {size} - every rung of the ladder "
                     "will write to the same directory and _done() will skip "
                     "training on the wrong-sized specialists it finds there")

    return errs, warns


def resolve(rec: Recipe) -> Dict[str, Any]:
    """The EFFECTIVE build — derived values made explicit."""
    # Roots come from the real resolver, not rec.roots verbatim: the raw
    # templates still carry "{size}", and rec.size is "auto" in any recipe that
    # lets the tier pick. resolve_run_roots answers both at once.
    from .pipeline import resolve_run_roots  # lazy: keep the base import light
    roots = resolve_run_roots(rec)
    return {
        "recipe_id": rec.recipe_id(),
        "name": rec.name,
        "base": rec.base,
        "size": rec.size,
        "experts": [e.name for e in rec.experts],
        "sources": {e.name: e.source.kind for e in rec.experts if e.source},
        "tools_expert": getattr(rec, "tools_expert_name", ""),
        "target_steps": rec.budget.target_steps,
        "tokens_per_step": rec.tokens_per_step,
        "tokens_per_expert": rec.tokens_per_expert,
        "collect_tokens": rec.collect_tokens,
        "warmup_steps": rec.warmup_steps,
        "effective_batch": rec.budget.per_device_batch * rec.budget.grad_accum,
        "experts_per_tok": rec.moe.experts_per_tok,
        "dense_layers": rec.moe.dense_layers,
        "gates": asdict(rec.gates),
        "data_root": roots["data"],
        "output_root": roots["output"],
    }


# ── CLI ──────────────────────────────────────────────────────────────────────

DESCRIBE = {
    "name": "ms-moe-maker-recipe",
    "schema_version": SCHEMA_VERSION,
    "kinds": corpus.describe(),
    "gates": ["auto", "manual", "skip"],
    "templates": ["code", "dnd", "math", "culinary"],
    "description": "Recipe schema for Ms.MoE. Validate before you burn a GPU.",
}


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="msmoe_recipe",
        description="Ms.MoE recipe — validate, resolve, and describe.")
    ap.add_argument("recipe", nargs="?", help="path to recipe .yaml or .json")
    # NO --validate FLAG. There used to be one, declared `store_true` with
    # `default=True` and never read anywhere: validation runs unconditionally,
    # so the flag was dead furniture that looked like a choice.
    ap.add_argument("--resolve", action="store_true",
                    help="print the EFFECTIVE build as JSON")
    ap.add_argument("--json", action="store_true",
                    help="JSON Lines events instead of prose")
    ap.add_argument("--describe", action="store_true",
                    help="one line of JSON, exit 0, zero side effects")
    ap.add_argument("--strict", action="store_true",
                    help="treat warnings as errors")
    a = ap.parse_args()

    if a.describe:
        print(json.dumps(DESCRIBE))
        return 0
    if not a.recipe:
        ap.error("a recipe path is required (or use --describe)")

    def emit(kind: str, **kw) -> None:
        if a.json:
            print(json.dumps({"event": kind, **kw}), flush=True)

    try:
        rec, parse_warns = load(a.recipe)
    except Exception as exc:  # noqa: BLE001 - the message IS the product
        emit("error", stage="parse", message=str(exc))
        if not a.json:
            print(f"FAILED to parse {a.recipe}: {exc}", file=sys.stderr)
        return 2

    errs, warns = validate(rec)
    warns = parse_warns + warns
    eff = resolve(rec)

    if a.json:
        emit("parsed", recipe_id=eff["recipe_id"], experts=eff["experts"])
        for w in warns:
            emit("warning", message=w)
        for e in errs:
            emit("error", stage="validate", message=e)
        emit("resolved", **eff)
        emit("done", ok=not errs and not (a.strict and warns))
    else:
        print(f"\nMs.MoE recipe  {rec.name or 'unnamed'}  [{eff['recipe_id']}]")
        print(f"   base       {rec.base or '(auto)' }")
        print(f"   size       {rec.size}")
        print(f"   experts    {eff['experts']}")
        print(f"   targets    {eff['target_steps']} steps, "
              f"{eff['tokens_per_expert']} tokens/expert")
        print(f"   batch      {eff['effective_batch']} "
              f"(per_device x accum = {rec.budget.per_device_batch} x "
              f"{rec.budget.grad_accum})")
        print(f"   MoE        experts_per_tok={eff['experts_per_tok']}")
        print(f"   roots      data={rec.roots.data} output={rec.roots.output}")
        if warns:
            print(f"\n   WARNINGS ({len(warns)}):")
            for w in warns:
                print(f"     · {w}")
        if errs:
            print(f"\n   ERRORS ({len(errs)}):")
            for e in errs:
                print(f"     ✗ {e}")
    return 0 if not errs and not (a.strict and warns) else 1


if __name__ == "__main__":
    raise SystemExit(main())
