"""`ms-moe-maker build` - the full pipeline entry: plan, dryrun, or run."""
from __future__ import annotations

import os
from pathlib import Path

from ..run.events import Events
from ._common import _load_recipe


def _apply_cli_overrides(rec, args, say) -> None:
    """Fold --target-steps / --load-in-4bit / --env-wins into the recipe.

    THE LADDER, STATED ONCE: CLI flag > recipe > env. A recipe is a document
    you hand to someone else, so it wins over whatever happens to be exported
    on this box - the same-recipe-different-machine bug the defaults layer
    exists to kill. A CLI flag is a person at the keyboard making a
    deliberate choice for THIS run, so it wins over both. --env-wins is the
    deliberate opt-in that flips the bottom two back to the legacy
    env-beats-recipe behaviour for the MSMOE_* override family.

    Mutating the recipe (rather than teaching build_config about flags) means
    every resolver downstream - build_config, translate, the Runner's
    fingerprint - sees the same answer, and --plan prints what the build will
    actually do.
    """
    if getattr(args, "env_wins", False):
        # THE FULL LADDER, ENFORCED HERE. Every MSMOE_* export that has a
        # recipe counterpart folds into the recipe so the recipe carries the
        # winning answer by the time build_config runs. Exports with no
        # recipe counterpart (MSMOE_DRYRUN, MSMOE_ROUTER_4BIT, ...) stay
        # read by their own consumers - there is nothing to beat.
        steps = os.environ.get("MSMOE_TARGET_STEPS", "").strip()
        if steps:
            rec.budget.target_steps = int(steps)
            say(f"[env-wins] budget.target_steps -> {rec.budget.target_steps}")
        four = os.environ.get("MSMOE_LOAD_IN_4BIT", "").strip().lower()
        if four in ("1", "true", "yes"):
            rec.runtime.load_in_4bit = True
            say("[env-wins] runtime.load_in_4bit -> True")
        elif four in ("0", "false", "no"):
            rec.runtime.load_in_4bit = False
            say("[env-wins] runtime.load_in_4bit -> False")
        agent = os.environ.get("MSMOE_AGENT_SAMPLES", "").strip()
        if agent:
            rec.corpus.synth_samples = int(agent)
            say(f"[env-wins] corpus.synth_samples -> {rec.corpus.synth_samples}")
        dense = os.environ.get("MSMOE_DENSE_LAYERS", "").strip()
        if dense:
            rec.moe.dense_layers = [int(x) for x in dense.split(",") if x.strip()]
            say(f"[env-wins] moe.dense_layers -> {rec.moe.dense_layers}")
        smoke = os.environ.get("MSMOE_SMOKE_TIMEOUT", "").strip()
        if smoke:
            rec.smoke.timeout = int(smoke)
            say(f"[env-wins] smoke.timeout -> {rec.smoke.timeout}")
        lora = os.environ.get("MSMOE_LORA_R", "").strip()
        if lora:
            rec.budget.lora_r = int(lora)
            say(f"[env-wins] budget.lora_r -> {rec.budget.lora_r}")
        vllm = os.environ.get("MSMOE_VLLM", "").strip().lower()
        if vllm:
            rec.runtime.use_vllm = vllm not in ("0", "false", "no")
            say(f"[env-wins] runtime.use_vllm -> {rec.runtime.use_vllm}")
        tier = os.environ.get("MSMOE_TIER", "").strip()
        if tier:
            rec.runtime.hardware_tier = tier
            say(f"[env-wins] runtime.hardware_tier -> {tier}")
        base = os.environ.get("MSMOE_BASE_MODEL", "").strip()
        if base:
            rec.base = base
            say(f"[env-wins] base -> {base}")
        llama = os.environ.get("MSMOE_LLAMA_CPP", "").strip()
        if llama:
            rec.runtime.llama_cpp = llama
            say(f"[env-wins] runtime.llama_cpp -> {llama}")
    steps = getattr(args, "target_steps", None)
    if steps:
        if steps < 1:
            # SAID, NEVER SILENT: build.py does not gate on validation
            # errors, so a nonsense override must be named here rather than
            # discovered as a crash hours in.
            say(f"[cli] ignoring --target-steps {steps}: must be >= 1 - "
                f"the recipe's value stands")
        else:
            rec.budget.target_steps = int(steps)
            say(f"[cli] budget.target_steps -> {rec.budget.target_steps}")
    four = getattr(args, "load_in_4bit", None)
    if four is not None:
        rec.runtime.load_in_4bit = bool(four)
        say(f"[cli] runtime.load_in_4bit -> {bool(four)}")


# ── the resume refusal, as data ─────────────────────────────────────────────
#
# A refusal that names its own way out is only half a kindness if the thing
# reading it cannot tell one way out from another. These are the three, in
# one place, so the sentences printed on stderr and the `options` list on the
# event stream are rendered from the SAME rows - a dashboard offering a
# button cannot end up offering a flag this command does not have. That has
# happened here before, in the other direction: seren-theatre grew an
# `--allow-refusals` checkbox for a flag that never existed, and argparse
# exited 2 on every build it started.
#
# `do` is what to DO, which is not always a flag - "build somewhere else" is
# a config edit, and saying so as prose in a field called `flag` is how a
# consumer ends up appending it to argv.
RESUME_DRIFT = "resume_drift"
RESUME_OPTIONS = [
    {"id": "force", "do": "--force", "flag": "--force",
     "what": "rebuild everything with the new settings",
     "discards": True},
    {"id": "defaults", "do": "--defaults <the old file>", "flag": None,
     "what": "reproduce the original build", "discards": False},
    {"id": "elsewhere", "do": "build somewhere else", "flag": None,
     "what": "change roots.output, keep both", "discards": False},
]


def _cmd_build(args):
    """Run the full build pipeline.

    THIS GOES THROUGH Runner, and that is the whole fix. It used to call
    builder.run_pipeline() directly, which skipped the layer that emits the
    --json event stream, writes msmoe-run.json, and carries the refusal list.
    Runner was not dead code - it was the entrypoint layer, complete and
    orphaned, with a run_builder() branch already wired for the in-package
    path. Nothing needed building; something needed calling.

    Concretely, bypassing it cost three things at once:
      * --json events, which seren-theatre's stagehand consumes
      * the run manifest, which Theatre treats as authoritative when present
      * levers.Translation, i.e. every refusal the recipe earned
    """
    events = Events(enabled=bool(args.json))

    # Prose goes to stderr whenever the machine stream owns stdout, so a
    # consumer can parse stdout without a heuristic for "is this line prose".
    say = events.say if args.json else print

    rec, errs, warns = _load_recipe(args.recipe, quiet=bool(args.json),
                                    defaults_path=getattr(args, 'defaults', None))
    if rec is None:
        # REFUSE ON THE SAME CHANNELS AS EVERY OTHER REFUSAL. _load_recipe
        # rejects an invalid recipe by returning rec=None, and under --json
        # the old code fell through from there: the error prose printed onto
        # the EVENT stream and no terminal event ever arrived - a consumer
        # parsing stdout met plain text where it expected JSON, and could not
        # tell the run had ended. Emit the errors as events and close the
        # stream, exactly like the resume-drift refusal below.
        if events.enabled:
            for e in (errs or [f"could not parse {args.recipe}"]):
                events.error(stage="validate", message=e)
            events.done(ok=False, errors=len(errs or []), warnings=0)
        return 1

    for w in warns:
        say(f"  · {w}")
        events.warning(w)

    # CLI OVERRIDES FIRST, so every resolver below sees the final answer -
    # including --plan, which must print what the build will actually do.
    _apply_cli_overrides(rec, args, say)

    from ..config.pipeline import build_config
    from ..config.levers import translate
    from ..run.builder import resolve_only
    from ..run.runner import Runner

    config = build_config(rec, force=args.force, dryrun=args.dryrun)
    translation = translate(rec, force=args.force, dryrun=args.dryrun)

    # --only <expert>: THE MIDDLE GROUND THAT DID NOT EXIST. --force redoes
    # all N experts; the alternative was deleting one specialist by hand,
    # which retrained it and then had the stitch skip - so the retrain was
    # discarded and the previous model shipped. Both are checked BEFORE the
    # header prints, because both are answerable without touching a disk.
    only, unknown = resolve_only(getattr(args, "only", None),
                                 config.expert_names)
    if unknown:
        # ACTIONABLE OR NOTHING. `--only shel` is a typo, and a typo that
        # silently forces no expert is a six-hour build that reports success
        # and changed nothing. Name what was not recognised, then name the
        # real list, because the person reading this is one keystroke away.
        msg = (f"--only named {', '.join(repr(u) for u in unknown)}, which "
               f"this recipe has no expert for")
        say(f"\n  {msg}.")
        say(f"  This recipe's experts are: {', '.join(config.expert_names)}")
        events.error(stage="build", message=msg)
        events.done(ok=False, errors=1, warnings=0)
        return 1
    if only and args.force:
        # TWO ANSWERS TO ONE QUESTION. --force says "redo everything",
        # --only says "redo exactly these"; letting --force win would make
        # --only a flag that silently does nothing, and letting --only win
        # would make --force lie. Refuse, and say which one to keep.
        msg = ("--force and --only contradict each other: --force redoes "
               "every expert, --only redoes exactly the ones you name. Pick "
               "one.")
        say(f"\n  {msg}")
        events.error(stage="build", message=msg)
        events.done(ok=False, errors=1, warnings=0)
        return 1

    # TWO IDS, TWO QUESTIONS. recipe_id answers "is this the recipe you sent
    # me"; build_id answers "will my machine build what yours did". They stopped
    # being the same question when defaults moved onto the box.
    try:
        from ..config.pipeline import build_id as _bid
        _build = _bid(config)
    except Exception:
        _build = "?"
    say(f"Ms.MoE — {config.name}  size={config.size}  tier={config.tier}")
    say(f"  ids      recipe {rec.recipe_id()}   build {_build}")
    # WHAT THAT TIER MEANS ON THIS BOX. The name alone stopped being enough the
    # moment a defaults file could redefine one: two machines can both say
    # `tier=spark` and mean different sizes, ranks and quants.
    try:
        from ..config.pipeline import tier_table as _tt
        _spec = _tt(rec)[config.tier]
        say(f"  tier     {config.tier}: {_spec.max_vram_gb} GB, "
            f"default {_spec.default_size}, lora_r {_spec.default_lora_r}, "
            f"{_spec.default_quant}")
    except Exception:
        pass
    say(f"  base     {config.base}")
    say(f"  experts  {config.expert_names}")
    if only:
        # Said out loud for the same reason the corpus volumes are: this is
        # the difference between a resume and a partial rebuild, and it is
        # the one thing about this run nobody can reconstruct afterwards.
        say(f"  only     retraining {', '.join(only)} - every other expert "
            f"self-skips, then restitch + router + export")
    say(f"  steps    {config.target_steps}  "
        f"batch={config.per_device_batch}x{config.grad_accum}"
        f"  seq={config.max_seq_length}")
    # THE VOLUME, SAID OUT LOUD. "a real run but small" and "a full production
    # run" differ only in these numbers, and reading them back is the only way
    # to know which one you are about to start.
    say(f"  corpus   {config.min_samples_per_expert:,}-{config.num_code_samples:,}"
        f" samples/expert, {config.collect_token_target/1e6:.1f}M tokens target,"
        f" router mix {config.router_mix_total:,}")

    # THE GENERATED VOLUME, SAID OUT LOUD TOO — and it is the half that costs.
    #
    # The line above is documents COLLECTED. Every generated corpus is a
    # teacher running under rejection sampling, i.e. the most expensive text in
    # the build, and it was the only volume this header never mentioned. On the
    # first gauntlet-0.5B run the header read "2,976-12,000 samples/expert"
    # while the generator went for 15,000, and nothing on screen disagreed with
    # it. A header whose whole job is "which run am I about to start" must not
    # be silent about the priciest number in the answer.
    _gen = {}
    if config.tools_expert_name and config.tools_expert_name in config.expert_names:
        _gen[config.tools_expert_name] = "tools"
    for _e in getattr(rec, "experts", None) or []:
        if _e.name not in config.expert_names:
            continue
        if _e.name in (config.reasoning_experts or ()):
            _gen[_e.name] = "reasoning"
        elif getattr(getattr(_e, "source", None), "kind", "") == "synth":
            _gen.setdefault(_e.name, "synth")
    if _gen:
        say(f"  synth    {config.num_agent_samples:,} traces each for "
            + ", ".join(f"{n} ({k})" for n, k in _gen.items()))

    # WHICH DELIMITERS THIS RUN WILL SPLIT ON.
    #
    # A wrong tag style is a silent wrong ANSWER, not a crash: the splitter
    # finds no delimiters, reports "did not reason", and the whole think block
    # gets scored as if it were the answer. Every quality number in the run is
    # then wrong and the build looks fine. That is the one thing here nobody
    # can check afterwards, so it is the one most worth printing beforehand.
    if config.reasoning_type or config.reasoning_experts:
        _tags = (f"{config.reasoning_open}…{config.reasoning_close}"
                 if config.reasoning_open else "(no delimiters resolved)")
        _baked = (f", baked into {', '.join(config.reasoning_experts)}"
                  if config.reasoning_experts else "")
        say(f"  reasoning base={'yes' if config.reasoning else 'no'}, "
            f"style={config.reasoning_type or '(none)'}  {_tags}{_baked}")
    prov = getattr(rec, "defaults_provenance", None) or {}
    if prov:
        # LAYERED CONFIG WITHOUT PROVENANCE IS A SEANCE. A value that came from
        # a file the recipe never mentions has to say which file, or "why did
        # mine come out different" has no answer that is not archaeology.
        say("  defaults")
        # TERSE HERE, EXHAUSTIVE IN `validate`. --plan is the pre-flight read;
        # a five-field tier definition should not push the disk checks off the
        # screen. `validate` is the command you run when something is
        # surprising, so that one lists every leaf.
        from ..config import defaults as _dm
        _blocks, _leaves = {}, []
        for _k, _v in sorted(prov.items()):
            _top = _k.split(".")[0]
            if _top in _dm.BOX_ONLY:
                _blocks.setdefault(".".join(_k.split(".")[:2]), [_v, 0])[1] += 1
            else:
                _leaves.append((_k, _v))
        for _k, _v in _leaves:
            say(f"    {_k:28} <- {_v}")
        for _k, (_v, _n) in sorted(_blocks.items()):
            say(f"    {_k + f' ({_n} fields)':28} <- {_v}")
        # The wire gets the FULL provenance even though the prose is terse:
        # a screen has a width, a consumer does not.
        events.emit("defaults", provenance=prov,
                    files=dict(getattr(rec, "defaults_digests", None) or {}))
    if config.floor_raised:
        say(f"  floor    corpus floor raised to "
            f"{config.min_samples_per_expert:,} docs/expert so the "
            f"{config.router_mix_total:,}-row router mix can be filled from "
            f"the .train split")
    say(f"  data     {config.data_root}")
    say(f"  output   {config.output_root}"
        + ("   [dryrun rung]" if config.dryrun else ""))

    if translation.refusals:
        # Named out loud, on both channels. A refusal the user cannot see is
        # the same as not having checked.
        events.refused(translation.refusals)
        say(f"  REFUSED ({len(translation.refusals)}):")
        for r in translation.refusals:
            say(f"    ✗ {r}")

    # --pipeline selects the LEGACY subprocess path (fork the old
    # fraunkenstein_universal.py) instead of the in-package builder. It used to
    # be validated here and then dropped on the floor - two sources disagreeing
    # inside one function - so a user who passed it got the in-package build
    # anyway, silently. Runner.run() dispatches on it: a real file means
    # run_subprocess, None means run_builder.
    pipeline = None
    if args.pipeline:
        pipeline = Path(args.pipeline)
        if not pipeline.is_file():
            raise SystemExit(f"--pipeline {pipeline} does not exist")

    if args.plan:
        # The laptop answer: what would this cost, what will it refuse, and
        # what would stop it. Preflight runs here too - the whole point is
        # that it costs nothing, so there is no reason to make someone start a
        # build to find out their corpus path is wrong.
        from ..run import preflight as _pf
        from ..run import stages as _st

        # NOT offline. --plan exists to answer "what would stop this", and a
        # dead model or dataset id is the most common answer. It used to skip
        # every reachability check, so a plan could come back clean and the
        # build then die at stage 1 on a repo that does not exist - which is
        # exactly what happened on the first real run.
        #
        # `validate` stays network-free: that is the laptop promise, and
        # corpus.py's Kind contract is declarative precisely so validation can
        # be answered by reading. --offline restores the old behaviour here.
        checks = _pf.run(config, rec, offline=args.offline, need_exporter=True)
        say("")
        for line in _pf.render(checks):
            say(line)
        synth = [e.name for e in rec.experts
                 if getattr(getattr(e, "source", None), "kind", "") == "synth"]
        say("")
        for i, (sid, label) in enumerate(
                _st.plan(config.expert_names, synth,
                         abliterate=config.abliterate_enabled,
                         loop=config.loop_enabled and config.loop_probe,
                         loop_apply=bool(config.loop_adapter)), 1):
            say(f"  {i:>2}. {sid:<28} {label}")
        say(f"\n  {len(translation.agreed)} field(s) honoured, "
            f"{len(translation.refusals)} refused. Nothing was run.")
        events.done(ok=True, run_dir=config.output_root, stages_done=0,
                    stages_total=len(_st.plan(
                        config.expert_names, synth,
                        abliterate=config.abliterate_enabled,
                        loop=config.loop_enabled and config.loop_probe,
                        loop_apply=bool(config.loop_adapter))),
                    refusals=len(translation.refusals), planned_only=True)
        return 0

    if args.dryrun:
        say("[dryrun] smallest rung - this is a real build, just a cheap one")

    runner = Runner(
        rec, pipeline, translation, events,
        dryrun=args.dryrun,
        python=args.python,
        only=only,
        timeout=args.pipeline_timeout or None,
    )

    # RESUMING INTO A DIFFERENT BUILD. Stages self-skip on artifacts found on
    # disk, so a changed knob plus a half-finished run produces a model whose
    # specialists were trained differently from each other - silently. Refuse
    # only when something is ALREADY DONE and would therefore be inherited
    # under the old settings; a fresh directory just gets restamped.
    changed, finished = runner.drift()
    fatal, stage_verified = runner.split_drift(changed)
    if stage_verified and finished:
        # THE COIL'S CONTRACT, SAID OUT LOUD BEFORE THE GUARD DECIDES.
        # These knobs belong to the router stage, which re-verifies itself:
        # the knob stamp retrains the router on drift, and a fresh router
        # discards the stale GGUF - so nothing old is silently inherited.
        say("\n  [resume] knobs owned by the router stage moved - the stage "
            "re-verifies itself (the knob stamp retrains the router; a "
            "fresh router discards the old GGUF):")
        for c in stage_verified:
            say(f"    · {c}")
    if fatal and finished and not translation.force:
        headline = ("REFUSING TO RESUME: this run directory was built by a "
                    "different build.")
        kept = (f"{len(finished)} stage(s) already finished and would be kept "
                f"as-is: {', '.join(finished)}")
        say(f"\n  {headline}")
        say(f"  {kept}")
        say("\n  What changed:")
        for c in fatal:
            say(f"    · {c}")
        if stage_verified:
            # A plain line, NOT a bullet: the bullets are the person/machine
            # contract (each one reaches the event stream verbatim), and this
            # is context about knobs the stages will re-verify anyway.
            say("    (router-owned knobs also moved - the stage re-verifies "
                "those itself once the refusal above is resolved)")
        say("\n  Pick one:")
        # Width from the rows, not a number typed here. `--defaults <the old
        # file>` is 25 characters and the hardcoded 24 ran the two columns
        # together into "...the old file>reproduce the original build".
        wide = max(len(o['do']) for o in RESUME_OPTIONS) + 3
        for opt in RESUME_OPTIONS:
            say(f"    {opt['do']:<{wide}}{opt['what']}")
        # THE EVENT SAYS EVERYTHING THE PROSE JUST SAID, and it is built from
        # the same objects rather than from a second description of them.
        #
        # This refusal names three ways out and, until now, said all of it in
        # sentences on stderr. seren-theatre's Backstage - which forks this
        # command with --json and reads the events - had a one-line "belongs
        # to a different build_id" and a wall of prose it could only render as
        # a wall of prose. The operator was handed a diff to read and no way
        # to act on it, from a program that had the diff as a list.
        #
        # `changed` entries are Change: str for the prose, .as_dict() for the
        # table. One object, two shapes, no chance of them disagreeing.
        events.error(
            stage="build",
            message="run directory belongs to a different build_id",
            refusal=RESUME_DRIFT,
            headline=headline,
            kept=kept,
            # ABSOLUTE. output_root is relative to the build's cwd, and the
            # reader of this event is a browser three machines away deciding
            # whether to keep that directory or point roots.output somewhere
            # else. A bare "msmoe_dryrun_7B" does not answer that.
            run_dir=str(Path(config.output_root).resolve()),
            finished=list(finished),
            changed=[str(c) for c in fatal],
            fields=[c.as_dict() for c in fatal if hasattr(c, "as_dict")],
            options=list(RESUME_OPTIONS))
        events.done(ok=False, errors=1, warnings=0)
        return 1
    if changed:
        say("  note: this run directory's settings changed since the last "
            "attempt, but nothing had finished yet - restamping.")
        for c in changed:
            say(f"    · {c}")

    return runner.run()
