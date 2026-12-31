"""Pipeline builder — orchestrates all stages end-to-end.

Reads a Recipe (recipe.py dataclass), resolves config (config.py), and
executes stages in order:

    preflight → collect corpora → generate agent traces
              → finetune each specialist
              → stitch MoE → train router → export GGUF

Uses callbacks to report progress back to the runner/manifest.  Each stage
skips if its artifact already exists (unless force=True).

This module is the PRODUCT.  The old fraunkenstein_universal.py was the
pipeline; this is the factory.  The pipeline modules (data.py, finetune.py,
stitch.py, router.py, export.py) are the machinery.
"""
from __future__ import annotations

import json
import os
import sys
import time
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..config import pipeline as cfg_module
from . import manifest as mf
from . import stages


class BuildResult:
    """Outcome of a build run."""

    def __init__(self):
        self.ok = False
        self.stages_completed: List[str] = []
        self.failed_stage: Optional[str] = None
        self.message: str = ""
        self.artifacts: Dict[str, str] = {}  # stage_id → path


class StageCallback:
    """Interface for reporting stage progress.

    The runner passes a callback that updates the manifest.  Each pipeline
    function receives it and calls stage(name, status, note) after doing work.
    """

    def __init__(self, notify=None):
        """
        notify: optional callable(stage_id, status, note, artifact) for
                propagating stage changes outward (to the Runner / manifest).

        ARTIFACT IS THE FOURTH ARGUMENT AND IT USED TO NOT EXIST, which is the
        whole reason `manifest.Stage.artifact` was never populated on this path.
        The pipeline knew every one of these paths and recorded them in
        `BuildResult.artifacts`; the callback had nowhere to put them, and
        nothing copied that dict into the manifest afterwards. So the field was
        declared, documented, parsed by Theatre, shipped in /api/state and drawn
        on the card - and blank on every in-process build ever run.

        Four POSITIONAL arguments rather than a keyword shim, and rather than
        sniffing the callback's arity. A shim would let a three-argument
        listener keep working while silently dropping artifacts, which is
        exactly the failure being fixed here wearing a compatibility hat. This
        callback is internal - constructed in one place in runner.py - so
        widening it is a change, not a break.
        """
        self._stages: Dict[str, dict] = {}
        self.notify = notify    # callable(stage_id, status, note, artifact)

    def stage(self, name: str, status: str, note: str = "",
              artifact: Optional[str] = None):
        """Report a stage change, optionally naming what it produced.

        `artifact` is A PATH OR NOTHING. `BuildResult.artifacts` is looser than
        its own `stage_id -> path` comment - the gate stores its status word
        there and a skipped GGUF export stores the sentence "skipped (no
        llama.cpp)" - and `manifest.Stage.artifact` promises a path relative to
        the run directory. Copying that dict wholesale would put "pass" in a
        field documented as a path, which is a smaller lie than a blank field
        but a lie in a place a reader trusts. So only the entries that are
        genuinely one path are passed, and the rest stay notes, which is what
        they always were.
        """
        if name not in self._stages:
            self._stages[name] = {"name": name, "status": "pending", "note": ""}
        self._stages[name]["status"] = status
        if note:
            self._stages[name]["note"] = note
        if artifact:
            self._stages[name]["artifact"] = artifact
        if self.notify:
            self.notify(name, status, note, artifact)


def resolve_only(requested: Optional[Sequence[str]],
                 expert_names: Sequence[str]) -> Tuple[Tuple[str, ...],
                                                       Tuple[str, ...]]:
    """Turn raw --only values into (validated names, unknown names).

    Accepts both spellings - repeated flags and comma-separated lists - on
    purpose: `--only python --only shell` is what a script generates,
    `--only python,shell` is what a person types, and refusing either is a
    papercut with no upside.

    A TYPO MUST NOT BECOME A NO-OP. `--only shel` matching nothing and then
    building "successfully" is the same failure this whole change is about:
    hours spent, nothing retrained, success reported. So unknown names come
    back to the caller to be refused out loud, with the real list to hand.

    Case is forgiven and canonicalised (recipes name experts in whatever case
    the author liked); order follows the user's, deduplicated.
    """
    wanted: List[str] = []
    for chunk in requested or ():
        for part in str(chunk).split(","):
            part = part.strip()
            if part and part not in wanted:
                wanted.append(part)
    by_lower = {str(n).lower(): n for n in expert_names}
    names: List[str] = []
    unknown: List[str] = []
    for w in wanted:
        real = w if w in expert_names else by_lower.get(w.lower())
        if real is None:
            unknown.append(w)
        elif real not in names:
            names.append(real)
    return tuple(names), tuple(unknown)


def _corpus_all_present(expected: set, present: set) -> bool:
    """SKIPPED only when every corpus the stage was expected to collect was
    already on disk. An all-generated build has nothing expected and reports
    DONE - the stage ran, it just had nothing to do."""
    return bool(expected) and expected <= present


def _discard_downstream_of_the_base(config) -> int:
    """THE BASE CHANGED, SO EVERYTHING DERIVED FROM IT IS A LIE.

    A newly applied loop adapter means the abliterated checkpoint, every
    specialist, the skeleton, the trained router, the GGUF and both reports
    describe the PREVIOUS base - and each of their presence checks would
    skip them. "Presence is not enough, and that cost a run" is the lesson
    the stitch provenance already taught one stage down; here the answer is
    the same idiom a restitch uses for the router: discard, loudly.

    PRINT-ONLY, NO STAGE EVENTS: this can run when the recipe names no
    adapter at all (the adapter-removed branch), where a loop.apply stage
    event would leave the manifest with a "running" that never closes.
    Callers own their stage events.
    """
    from ..abliterate import stage as abl_mod
    from ..eval.harness import EVAL_REPORT_NAME
    from ..moe import export as export_mod
    from ..moe import stitch as stitch_mod

    gone = []

    def _rm(path: str) -> None:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
            gone.append(os.path.basename(path))
        elif os.path.isfile(path):
            os.remove(path)
            gone.append(os.path.basename(path))

    _rm(abl_mod.abliterate_dir(config))
    for name in config.expert_names:
        _rm(stitch_mod._specialist_dir(config.output_root, name))
    for artifact in (stages.ARTIFACTS[stages.STITCH],
                     stages.ARTIFACTS[stages.ROUTER]):
        _rm(os.path.join(config.output_root, artifact))
    gguf = export_mod.gguf_path_for(config)
    _rm(gguf)
    _rm(gguf + ".smokepass.txt")
    _rm(os.path.join(config.output_root, EVAL_REPORT_NAME))
    _rm(os.path.join(config.output_root, "loop_probe.json"))
    _rm(os.path.join(config.output_root, "loop_probe.md"))
    if gone:
        print(f"[loop.apply] new base - discarding what the old one made: "
              f"{', '.join(gone)}")
    return len(gone)


def run_pipeline(recipe, force: bool = False, dryrun: bool = False,
                 callback: Optional[StageCallback] = None,
                 only: Sequence[str] = ()) -> BuildResult:
    """Execute the full Ms.MoE pipeline.

    Args:
        recipe: A recipe.py Recipe dataclass.
        force: Redo stages whose artifacts exist.
        dryrun: Run on the smallest rung for structural testing.
        callback: StageCallback for progress reporting.
        only: Retrain exactly these experts and let every other stage
              self-skip. This is the README's "retrain one and re-splice"
              made runnable; the stitch declines on its own once the
              specialist changes under it (see stitch.provenance_is_current).

    Returns:
        BuildResult with outcomes.
    """
    from ..config import pipeline as cfg_module
    from ..data import synth as data_mod
    from ..train import finetune as finetune_mod
    from ..train import curves as curves_mod
    from ..moe import stitch as stitch_mod
    from ..train import router as router_mod
    from ..moe import export as export_mod
    # NO torch HERE. It used to be imported at the top of run_pipeline, which
    # made preflight's own "torch is not installed - pip install ms-moe-maker
    # [train]" FAIL+remedy UNREACHABLE on the in-package path: the bare
    # ModuleNotFoundError fired first. torch is imported where it is first
    # needed, in the fine-tune loop below - after preflight has had its say.

    result = BuildResult()
    cb = callback or StageCallback()
    t_start = time.time()

    # ── Resolve config ────────────────────────────────────────────────────
    # Build config from recipe + env overrides. llama.cpp is resolved here too
    # (recipe → env → search); there is no post-hoc override, because
    # PipelineConfig is frozen and an assignment to it raised FrozenInstanceError.
    config = cfg_module.build_config(recipe, force=force, dryrun=dryrun)

    # NAMES CHECKED BEFORE A SINGLE DIRECTORY IS MADE. The CLI validates too,
    # but this is the library entry point and a bad name here would otherwise
    # cost a full build to discover it forced nothing.
    only, _unknown = resolve_only(only, config.expert_names)
    if _unknown:
        result.failed_stage = "build"
        result.message = (
            f"--only named {', '.join(repr(u) for u in _unknown)}, which is "
            f"not in this recipe. Experts are: "
            f"{', '.join(config.expert_names)}")
        return result

    # Create output directories
    os.makedirs(config.data_root, exist_ok=True)
    os.makedirs(config.output_root, exist_ok=True)
    os.makedirs(config.shard_cache, exist_ok=True)

    # Set HF_HOME if not already set
    hf_home = os.environ.get("HF_HOME", "")
    if not hf_home:
        os.environ["HF_HOME"] = config.hf_home

    # ── Preflight ─────────────────────────────────────────────────────────
    print("=" * 60)
    print(f"Ms.MoE pipeline — size={config.size}  base={config.base}")
    print("=" * 60)

    # Print config stamp (the [cfg] block from the old script)
    print(f"[cfg] batch={config.per_device_batch}x{config.grad_accum} "
          f"(eff {config.per_device_batch * config.grad_accum})  "
          f"lora_r={config.lora_r} dropout={config.lora_dropout}  "
          f"4bit={config.load_in_4bit}")
    print(f"[cfg] rung: size={config.size}  target_steps={config.target_steps}  "
          f"token_budget/expert={config.expert_token_budget/1e6:.2f}M")
    print(f"[cfg] roots: data={config.data_root}")
    print(f"[cfg]        model={config.output_root}")

    # Report disk space
    for label, path in [("output  ", config.output_root),
                        ("shards  ", config.shard_cache),
                        ("hf cache", config.hf_home)]:
        try:
            usage = shutil.disk_usage(path)
            print(f"   {label} {path}  ({usage.free / 2**30:.0f} GB free)")
        except OSError as e:
            print(f"   {label} {path}  (unreadable: {e})")

    cb.stage(stages.PREFLIGHT, "running", "checking the box")

    # ASK EVERY CHEAP QUESTION NOW. This stage used to print the config stamp
    # and report done without checking anything, so a missing llama.cpp was
    # discovered at stage 6 - after every specialist had trained, the stitch
    # had landed and the router had run. Nothing before it was wasted, which
    # is exactly what made it infuriating: the answer was knowable before a
    # single token was read.
    from . import preflight as preflight_mod

    pf = preflight_mod.run(config, recipe)
    for line in preflight_mod.render(pf):
        print(line)

    if not pf.ok:
        summary = "; ".join(f"{c.name}: {c.detail}" for c in pf.failures)
        result.failed_stage = stages.PREFLIGHT
        result.message = f"preflight failed - {summary}"
        cb.stage(stages.PREFLIGHT, "failed", summary)
        return result

    note = "checks passed"
    if pf.warnings:
        note = (f"checks passed, {len(pf.warnings)} warning(s): "
                + "; ".join(c.name for c in pf.warnings))
    cb.stage(stages.PREFLIGHT, mf.DONE, note)
    result.stages_completed.append(stages.PREFLIGHT)

    # ── Stage: loop apply (optional) ─────────────────────────────────────
    #
    # A TRAINED loopwise adapter, unrolled into a plain base. Runs before
    # abliterate so the decensor grades the base the build will actually
    # use - the adapter's own base wins, this replaces, never modifies.
    import dataclasses as _dc

    from ..loop import apply as apply_mod

    if config.loop_adapter:
        if apply_mod.loop_apply_is_done(config):
            cb.stage(stages.LOOP_APPLY, mf.SKIPPED,
                     "looped base already on disk")
            base_dir = apply_mod.looped_base_dir(config)
        else:
            cb.stage(stages.LOOP_APPLY, "running",
                     f"applying loop adapter {config.loop_adapter}")
            # DISCARD BEFORE THE UNROLL, ALWAYS. A kill between the sidecar
            # write and a later discard would leave apply marked done with
            # old specialists still on disk - the next build stitches a mix
            # of two bases. Discard first: a kill at ANY point then leaves
            # either no sidecar (the unroll re-runs) or a clean rebuild from
            # the new base. Partial discards fail into retrains by the
            # presence checks, never into skips.
            _discard_downstream_of_the_base(config)
            base_dir = apply_mod.run_loop_apply(config)
            cb.stage(stages.LOOP_APPLY, mf.DONE,
                     f"looped base → {base_dir}", artifact=base_dir)
        config = _dc.replace(config, base=base_dir)
        print(f"[loop.apply] base repointed -> {base_dir}")
        result.stages_completed.append(stages.LOOP_APPLY)
        result.artifacts[stages.LOOP_APPLY] = base_dir
    elif os.path.isfile(os.path.join(
            apply_mod.looped_base_dir(config), "loop_apply.json")):
        # THE ADAPTER LEFT THE RECIPE. The abliterated base and every
        # specialist on disk were derived from the looped base the recipe
        # no longer asks for; their presence checks would reuse them under
        # the plain base - a mix by another door. Discard, loudly.
        print("[loop.apply] the recipe no longer names an adapter - "
              "discarding artifacts derived from the looped base")
        _discard_downstream_of_the_base(config)

    # ── Stage: abliterate the base (optional) ───────────────────────────────
    #
    # Runs the vendored Heretic core on the resolved base and repoints
    # `config.base` at the result, so every specialist trains from the
    # decensored checkpoint. Skipped unless the recipe asks for it.
    if config.abliterate_enabled:
        import dataclasses

        from ..abliterate import stage as abliterate_mod

        cb.stage(stages.ABLITERATE_BASE, "running", "decensoring the base model")
        ablated_dir = abliterate_mod.abliterate_base(config)
        config = dataclasses.replace(config, base=ablated_dir)
        print(f"[abliterate] base repointed -> {ablated_dir}")
        cb.stage(stages.ABLITERATE_BASE, mf.DONE,
                 f"abliterated base → {ablated_dir}", artifact=ablated_dir)
        result.stages_completed.append(stages.ABLITERATE_BASE)
        result.artifacts[stages.ABLITERATE_BASE] = ablated_dir

    # ── Stage: loop probe (optional) ─────────────────────────────────────
    #
    # The loopwise probe, frozen weights, minutes: measures the base's layer
    # redundancy and estimates whether looping the backbone would pay. The
    # base is NEVER changed - probe-only is the only supported shape - and
    # the verdict lands in loop_probe.json beside the run.
    if config.loop_enabled and config.loop_probe:
        from ..loop import probe as loop_mod

        if loop_mod.loop_probe_is_done(config):
            cb.stage(stages.LOOP_PROBE, mf.SKIPPED,
                     "loop probe already on disk")
        else:
            cb.stage(stages.LOOP_PROBE, "running",
                     "probing whether looping the base would pay")
            verdict = loop_mod.run_loop_probe(config)
            cb.stage(stages.LOOP_PROBE, mf.DONE,
                     f"loop probe: {verdict}",
                     artifact=stages.ARTIFACTS[stages.LOOP_PROBE])
        result.stages_completed.append(stages.LOOP_PROBE)
        result.artifacts[stages.LOOP_PROBE] = stages.ARTIFACTS[stages.LOOP_PROBE]

    # ── Determine expert list and sources ─────────────────────────────────
    expert_names = config.expert_names
    if not expert_names:
        expert_names = [e.name for e in recipe.experts]

    from ..config.pipeline import DISPLAY_LANG

    # ── Stage 1: Collect code corpora ─────────────────────────────────────
    cb.stage(stages.DATA_CORPUS, "running", "collecting expert corpora")
    print(f"\n{'=' * 60}")
    print(f"Stage 1: Collecting corpora for {len(expert_names)} experts")
    print(f"{'=' * 60}")

    # Build sources dict from recipe experts for data collection. Expert.tokens
    # (per-expert budget override) and Source.max_shards (per-source scan cap)
    # ride alongside - both were declared, validated, and never read.
    _sources: Dict[str, Any] = {}
    _token_budgets: Dict[str, int] = {}
    _shard_caps: Dict[str, int] = {}
    for e in recipe.experts:
        if e.source:
            _sources[e.name] = e.source
            src = e.source
            if getattr(src, "max_shards", 0) and int(src.max_shards) > 0:
                _shard_caps[e.name] = int(src.max_shards)
        if getattr(e, "tokens", None):
            _token_budgets[e.name] = int(e.tokens)

    # A RESUME MUST READ AS A RESUME. The subprocess path maps the legacy
    # "[skip] code datasets already built" onto data.corpus SKIPPED; this
    # path always painted DONE, even when every corpus was reused from disk.
    # The collector fills `present` from its own skip branches - the same
    # answer its floor logic gives - and the stage status below is derived
    # from that, not from a parallel existence check.
    _present: set = set()
    code_paths = data_mod.collect_corpus(config, languages=expert_names,
                                         sources=_sources, callback=cb.stage,
                                         token_budgets=_token_budgets,
                                         shard_caps=_shard_caps,
                                         present=_present)

    if not code_paths:
        result.failed_stage = stages.DATA_CORPUS
        result.message = "No corpora were collected"
        cb.stage(stages.DATA_CORPUS, "failed", result.message)
        return result

    # A HALF-COLLECTED CORPUS IS A FAILED CORPUS, SAID AT STAGE 1. The old
    # guard only caught the empty dict; a missing text column, an absent
    # dataset library, or falling short of corpus.min_samples each silently
    # dropped ONE expert, and the build died hours later in the fine-tune
    # loop with "No data path for expert X". Generated experts (synth /
    # reasoning) get their corpora in stage 2, so they are not expected here.
    _generated_names = {
        e.name for e in recipe.experts
        if e.name in expert_names
        and getattr(getattr(e, "source", None), "kind", "") == "synth"
    }
    _missing = [n for n in expert_names
                if n not in _generated_names
                and cfg_module.safe_name(n) not in code_paths]
    if _missing:
        result.failed_stage = stages.DATA_CORPUS
        result.message = (
            f"corpus collection missed {len(_missing)} expert(s): "
            f"{', '.join(_missing)}. The collector returned no corpus for "
            f"them - a missing text column, a dataset library that is not "
            f"installed, or fewer rows than corpus.min_samples. Fix the "
            f"source or lower corpus.min_samples, then re-run.")
        cb.stage(stages.DATA_CORPUS, "failed", result.message)
        return result

    _expected = {cfg_module.safe_name(n) for n in expert_names
                 if n not in _generated_names}
    _all_present = _corpus_all_present(_expected, _present)
    cb.stage(stages.DATA_CORPUS,
             mf.SKIPPED if _all_present else mf.DONE,
             ("all corpora already on disk"
              if _all_present else f"collected {len(code_paths)} corpora"))
    result.stages_completed.append(stages.DATA_CORPUS)
    result.artifacts[stages.DATA_CORPUS] = ", ".join(code_paths.values())

    # ── Stage 2: Generate agent traces ────────────────────────────────────
    has_synth = any(
        hasattr(e, "source") and hasattr(e.source, "kind")
        and e.source.kind == "synth"
        for e in recipe.experts
        if e.name in expert_names
    )

    agent_path = None
    synth_paths: Dict[str, str] = {}
    reasoning_paths: Dict[str, str] = {}
    if has_synth or config.tools_expert_name in expert_names or config.reasoning_experts:
        cb.stage(stages.DATA_SYNTH, "running", "generating synthetic corpora")
        print(f"\n{'=' * 60}")
        print(f"Stage 2: Generating synthetic corpora")
        print(f"{'=' * 60}")

        # EVERY GENERATED EXPERT, NOT JUST THE TOOLS ONE.
        #
        # This called generate_agent_traces exactly ONCE, always with
        # expert_name=tools_name, while `has_synth` above was computed across
        # ALL experts. So an expert with `source.kind: synth` under any other
        # name lit the stage up and had nothing generated for it: data.py's
        # collector skips kind=synth on purpose ("handled by
        # generate_agent_traces, not corpus"), so code_paths had no entry
        # either, and the build died hours later in the fine-tune loop at
        # "No data path for expert X" - after preflight, after abliterate.base,
        # after the entire corpus stage. Loud, but late, and `build --plan`
        # had reported `[ok] source/<name> kind=synth` on the way in.
        #
        # THIS IS THE SECOND HALF OF THE data.code -> data.corpus FIX. That one
        # taught stages.plan() that a generated expert can be called anything.
        # The worker behind the stage still assumed it was called "agentcore".
        # When you kill a hardcoded-name assumption, grep for every other place
        # that name is a default - the one you noticed is rarely the only one.
        #
        # A synth expert carrying `reasoning: true` is deliberately EXCLUDED
        # here: generate_reasoning_traces below writes its corpus and
        # reasoning_paths wins in the fine-tune loop, so generating tool traces
        # for it would be teacher hours spent on a file nothing ever reads.
        # The tools expert (agentcore) keeps the MCP tool-call path. Every OTHER
        # synth expert that is not reasoning gets PLAIN DOMAIN TEXT - answers to
        # the templates questions, no think block, no tool calls.
        tools_name = config.tools_expert_name  # '' when there is no tools expert
        domain_names = [
            e.name for e in recipe.experts
            if e.name in expert_names
            and getattr(getattr(e, "source", None), "kind", "") == "synth"
            and e.name not in (config.reasoning_experts or ())
            and e.name != tools_name
        ]

        if tools_name and tools_name in expert_names:
            agent_path = data_mod.generate_agent_traces(
                config, callback=cb.stage,
                expert_name=tools_name,
                teacher_model=cfg_module.teacher_for(recipe, config, tools_name),
                n=cfg_module.examples_for(recipe, config, tools_name))

        for sname in domain_names:
            spath = data_mod.generate_domain_traces(
                config, callback=cb.stage,
                expert_name=sname,
                teacher_model=cfg_module.teacher_for(recipe, config, sname),
                templates_path=cfg_module.templates_for(recipe, sname),
                n=cfg_module.examples_for(recipe, config, sname))
            if spath:
                synth_paths[sname] = spath

        # THE ROSTER, AND ONLY FOR THE ROSTER EXPERT.
        #
        # The injected `reasoning_expert:` exists to learn the REGISTER of
        # deliberation, so its questions are drawn across every OTHER expert's
        # domain rather than one subject. Two exclusions, both load-bearing:
        # itself (its own display name is not a subject, and a "deliberation"
        # domain inside a reasoning prompt is noise), and the tools expert
        # (its domain is tool-calling protocol - nobody reasons about JSON-RPC
        # in prose, and the traces would come back as tool calls).
        #
        # A hand-written `reasoning: true` expert gets domains=None and
        # therefore exactly today's behaviour. It was written to be a domain
        # expert that thinks; changing what it generates underneath a recipe
        # nobody edited would be a silent corpus change, and a corpus change
        # you cannot see is the one you cannot debug.
        roster_name = config.reasoning_expert_name
        roster_domains: List[str] = []
        if roster_name and roster_name in expert_names:
            roster_domains = [
                cfg_module.DISPLAY_LANG.get(n, n.replace("_", " ").title())
                for n in expert_names
                if n != roster_name and n != tools_name
            ]
            if not roster_domains:
                print(f"   WARNING: {roster_name} is the only subject-bearing "
                      f"expert on this roster, so its corpus CANNOT span "
                      f"domains - it falls back to single-domain questions "
                      f"keyed on its own name. A reasoning specialist trained "
                      f"on one domain's questions learns that domain's "
                      f"vocabulary along with the register, which is exactly "
                      f"the dilution this expert exists to avoid. Add the "
                      f"domain experts you actually want, or drop "
                      f"`reasoning_expert:`.")

        for rname in config.reasoning_experts:
            rpath = data_mod.generate_reasoning_traces(
                config, rname, callback=cb.stage,
                teacher_model=cfg_module.teacher_for(recipe, config, rname),
                templates_path=cfg_module.templates_for(recipe, rname),
                n=cfg_module.examples_for(recipe, config, rname),
                domains=(roster_domains
                         if rname == roster_name and roster_domains else None))
            if rpath:
                reasoning_paths[rname] = rpath

        produced = (([agent_path] if agent_path else [])
                    + list(synth_paths.values())
                    + list(reasoning_paths.values()))
        if produced:
            cb.stage(stages.DATA_SYNTH, mf.DONE,
                     f"synthetic corpora → {', '.join(produced)}")
            result.stages_completed.append(stages.DATA_SYNTH)
            result.artifacts[stages.DATA_SYNTH] = ", ".join(produced)
        else:
            cb.stage(stages.DATA_SYNTH, mf.SKIPPED, "synthetic corpora already present")
            result.stages_completed.append(stages.DATA_SYNTH)

    # ── Stage 3: Fine-tune specialists ────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"Stage 3: Fine-tuning specialists")
    print(f"{'=' * 60}")

    specialist_dirs: Dict[str, str] = {}
    # The corpus each expert actually trained on. Tracked rather than
    # reconstructed later, because for a synth expert it is the generated
    # trace file and not code_paths[name] - so re-deriving it downstream would
    # quietly train the router on a different mix than the experts saw.
    expert_corpus_paths: Dict[str, str] = {}
    for i, safe_name in enumerate(expert_names):
        print(f"\n  [{i+1}/{len(expert_names)}] {safe_name}")
        cb.stage(f"finetune.{safe_name}", "running",
                 f"fine-tuning specialist {safe_name}")

        # Find data path for this expert
        data_path = code_paths.get(safe_name)
        if safe_name == config.tools_expert_name and agent_path:
            data_path = agent_path
        # A non-tools synth expert. Ordered before the reasoning check on
        # purpose: an expert can be both, and the reasoning corpus is the one
        # its specialist must actually learn from.
        if safe_name in synth_paths:
            data_path = synth_paths[safe_name]
        if safe_name in reasoning_paths:
            data_path = reasoning_paths[safe_name]
        if not data_path:
            # Check if expert has a custom data source
            for e in recipe.experts:
                if e.name == safe_name:
                    if hasattr(e, "source") and hasattr(e.source, "kind"):
                        if e.source.kind == "local":
                            data_path = e.source.path
                            break
            if not data_path:
                result.failed_stage = f"finetune.{safe_name}"
                result.message = f"No data path for expert {safe_name}"
                cb.stage(f"finetune.{safe_name}", "failed", result.message)
                return result

        # ASK BEFORE, REPORT AFTER. The stage function self-skips when the
        # artifact is already there, and reporting "done" for a stage that did
        # nothing erases the difference between a run and a resume. The legacy
        # subprocess path kept them distinct - the first real Spark run
        # correctly showed data.code as SKIPPED, not done - and the in-package
        # builder quietly lost it, so a resumed six-hour build claimed every
        # stage had executed.
        #
        # manifest.py has had SKIPPED the whole time, with the comment
        # "already present on disk; the pipeline's _done() fired". The
        # vocabulary was never the missing part.
        # --only <expert> IS THE THESIS AS A FLAG. Named here means "this one
        # is stale, the rest are fine" - the middle ground between --force
        # (retrain all N) and deleting a directory by hand, which used to
        # retrain one and then have the stitch throw the result away.
        retrain = safe_name in only
        if retrain:
            print(f"      --only {safe_name}: retraining this expert; the "
                  f"others self-skip and the stitch will pick this one up")
        was_present = finetune_mod.specialist_is_done(config, safe_name,
                                                     retrain=retrain)
        # The ORIGINAL corpus path, deliberately - not the training split.
        # train_router() appends ".train" to whatever it is handed, so storing
        # the split here would send it looking for "X.jsonl.train.train",
        # miss, and re-split the training half into a second, different split.
        expert_corpus_paths[safe_name] = data_path

        # HELD-OUT MUST STAY HELD OUT - THE SPECIALISTS NEVER GOT THIS RULE.
        # train_router() has a fourteen-line comment about preferring `.train`
        # so the router mix cannot eat the evaluation set. The specialists
        # were handed the whole corpus, and the split was not created until
        # eval called _load_or_split - so every specialist trained on the rows
        # it would later be scored against, while the MoE's copy of it was
        # diluted by top-k routing and the shared expert.
        #
        # That biases --mode quality AGAINST the MoE: the expert row beats the
        # "moe here" row because it memorised the reference, and the honest
        # reading of the table becomes "the MoE answers worse than one expert
        # alone" - the one claim this project exists to test.
        #
        # Same construction as train_router: reuse `.train` when it exists
        # (same seed, same fraction, so it is exactly the complement of what
        # eval holds out), otherwise create it here rather than falling back
        # to the full corpus.
        train_path = data_path
        if data_path:
            train_split = data_path + ".train"
            if os.path.exists(train_split) and os.path.getsize(train_split) > 0:
                train_path = train_split
            else:
                from ..eval.harness import _load_or_split
                train_path, _ = _load_or_split(
                    data_path, config.eval_held_out_fraction)
            if train_path != data_path:
                print(f"      training on held-out-excluded split: "
                      f"{os.path.basename(train_path)}")

        out_dir = finetune_mod.fine_tune_specialist(
            config, safe_name, train_path,
            expert_display=DISPLAY_LANG.get(safe_name, safe_name),
            retrain=retrain,
        )
        specialist_dirs[safe_name] = out_dir
        cb.stage(f"finetune.{safe_name}",
                 mf.SKIPPED if was_present else mf.DONE,
                 f"already trained → {out_dir}" if was_present
                 else f"saved → {out_dir}",
                 artifact=out_dir)
        result.stages_completed.append(f"finetune.{safe_name}")
        result.artifacts[f"finetune.{safe_name}"] = out_dir

        # Memory cleanup after each expert.
        #
        # This was `del torch` followed two lines later by `torch.cuda...`,
        # which is an UnboundLocalError - `torch` is a function-local name
        # here, so deleting it unbinds it for the rest of the call. It fired
        # at the END of expert #1, i.e. after the most expensive stage in the
        # build, so a real run died having already burned the hours.
        #
        # It would not have freed anything either: `del` drops a NAME, and the
        # module stays in sys.modules regardless. What actually holds VRAM is
        # the model and the trainer, and those are local to
        # fine_tune_specialist - they are already out of scope by the time we
        # get here. So the honest cleanup is a collect and an empty_cache, and
        # nothing else. Keep it that way; a `del` here is always wrong.
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # THE CONVERGENCE PICTURE, WHILE IT'S HOT. The recorder wrote the
        # curve beside the specialist; print the chart now so the build log
        # itself answers "did this expert converge" - the `curves` verb
        # redraws everything later, on demand. Fresh training only: a resume
        # keeps the log short and the verb is one command away. Plain bytes,
        # never colored - build output goes into logs, and a log stays a log.
        if not was_present:
            curve_path = os.path.join(out_dir, curves_mod.CURVE_NAME)
            entries = curves_mod.read_curves(curve_path)
            if entries:
                print(curves_mod.render_curve(entries, safe_name))

    # ── Gate: do the experts differ, and can a router learn from them? ────
    #
    # BEFORE THE STITCH, ON PURPOSE. Everything downstream of here - stitch,
    # router train, GGUF export, smoke, eval - runs identically on two experts
    # that learned different things and on two that learned the same thing.
    # The first time that happened it was found after all of it, by hand, with
    # three separate probes. This is those probes, run at the one moment the
    # answer can still save the work.
    #
    # WARN, NEVER REFUSE. Someone may genuinely want a dense ensemble, and
    # mandate is not ethos: the job is to make sure they know what they are
    # getting, not to decide for them.
    gate_mode = getattr(getattr(recipe, "gates", None), "experts", "auto")
    if len(specialist_dirs) >= 2 and gate_mode != "skip":
        cb.stage(stages.GATE_EXPERTS, "running", "comparing the specialists")
        try:
            from ..train import experts as experts_mod
            from ..eval import harness as eval_mod

            held: Dict[str, str] = {}
            if gate_mode == "auto":
                data_root = Path(config.data_root)
                for name in specialist_dirs:
                    # The reasoning-trace corpus lives at {name}_reasoning.jsonl
                    # - it was invisible to this scan, so two reasoning experts
                    # left the cross-domain loss UNMEASURABLE: the one block
                    # the README says can tell whether the router has a
                    # gradient at all.
                    for cand in (data_root / f"{name}.jsonl",
                                 data_root / f"{name}_code.jsonl",
                                 data_root / f"{name}_reasoning.jsonl"):
                        if cand.is_file():
                            _, hp = eval_mod._load_or_split(
                                str(cand), config.eval_held_out_fraction)
                            held[name] = hp
                            break

            gate = experts_mod.run_experts(
                config, dict(specialist_dirs), held_paths=held or None,
                spec={"num_samples": 12}, callback=cb.stage)
            print(experts_mod.format_report(gate))

            # THE MATRIX GOES TO DISK, not only to stdout. `format_report`
            # renders weight divergence, pairwise JS, the cross-domain loss
            # matrix and the config audit as TEXT, and until now that text was
            # the only copy that survived: the manifest got `gate.status` - one
            # word - and everything that justified the word stayed in a
            # scrollback. "Was there ever anything here to route on" is a
            # question asked months later, while staring at a disappointing
            # routing table, and the only other way to answer it is to re-run
            # the fine-tunes.
            #
            # A FAILED WRITE MUST NOT LOOK LIKE A FAILED GATE. This gets its
            # own try, so a full disk reports itself as a full disk rather than
            # surfacing through the handler below as "gate error" - which would
            # claim the experts were never compared when in fact they were, and
            # a check that vanished reading as a check that could not run is
            # the one failure mode this whole module exists to prevent.
            gate_path = Path(config.output_root) / experts_mod.GATE_REPORT_NAME
            try:
                gate_path.write_text(
                    json.dumps(gate.to_dict(), indent=2) + "\n",
                    encoding="utf-8")
            except OSError as exc:
                print(f"[warn] the expert gate ran, but its report could not "
                      f"be written to {gate_path}: {exc}", file=sys.stderr)

            result.artifacts[stages.GATE_EXPERTS] = gate.status
            if gate.findings:
                cb.stage(stages.GATE_EXPERTS, mf.DONE,
                         f"{len(gate.findings)} finding(s) - see the report; "
                         f"building anyway")
            elif gate.status == experts_mod.UNMEASURABLE:
                # EVERY block failed to measure: "experts look routable" would
                # be the module's own docstring failure - a check that
                # vanished reading as one that passed.
                cb.stage(stages.GATE_EXPERTS, mf.SKIPPED,
                         f"gate unmeasurable: {', '.join(gate.unmeasured)}")
            else:
                cb.stage(stages.GATE_EXPERTS, mf.DONE, "experts look routable")
        except Exception as exc:                      # never fail the build
            # A GATE THAT CRASHES MUST NOT TAKE THE BUILD WITH IT. It is
            # advisory by design, so its own failure is reported as "not
            # measured" - the one thing it must never do is look like a pass.
            print(f"[warn] expert gate could not run: {exc}", file=sys.stderr)
            cb.stage(stages.GATE_EXPERTS, mf.SKIPPED, f"gate error: {exc}")
    elif len(specialist_dirs) >= 2:
        cb.stage(stages.GATE_EXPERTS, mf.SKIPPED, "gates.experts: skip")

    # ── Stage 4: Stitch MoE ───────────────────────────────────────────────
    cb.stage(stages.STITCH, "running", "stitching MoE skeleton")
    print(f"\n{'=' * 60}")
    print(f"Stage 4: Stitching MoE")
    print(f"{'=' * 60}")

    stitch_was_present = stitch_mod.stitch_is_done(config)
    moe_dir = stitch_mod.stitch_moe(config, list(specialist_dirs.keys()))
    if not moe_dir:
        result.failed_stage = stages.STITCH
        result.message = "MoE stitching failed"
        cb.stage(stages.STITCH, "failed", result.message)
        return result

    # Verify stitch
    # Pass output_root explicitly so verification finds the specialists to
    # compare against, rather than guessing from the MoE dir's parent.
    if stitch_mod.verify_stitch(moe_dir, output_root=config.output_root,
                                gate_fill=config.shared_expert_gate_fill,
                                router_init_std=config.router_init_std,
                                router_init=getattr(config, "router_init",
                                                    "zero"),
                                seed=config.seed):
        cb.stage(stages.STITCH,
                 mf.SKIPPED if stitch_was_present else mf.DONE,
                 f"skeleton → {moe_dir}", artifact=moe_dir)
        result.stages_completed.append(stages.STITCH)
        result.artifacts[stages.STITCH] = moe_dir
    else:
        result.failed_stage = stages.STITCH
        result.message = "MoE verification failed"
        cb.stage(stages.STITCH, "failed", result.message)
        return result

    # ── Stage 5: Train router ─────────────────────────────────────────────
    # A FRESH STITCH INVALIDATES THE TRAINED ROUTER. router_is_done only
    # checked for a config.json, so a restitched skeleton was verified and
    # then DISCARDED - the router trained on the previous skeleton's tensors
    # kept skipping, and export/eval ran the old router on new weights.
    if not stitch_was_present:
        _old = router_mod.router_dir(config)
        if os.path.isdir(_old):
            print(f"   restitched skeleton - discarding the old trained "
                  f"router at {_old} (it was trained on the previous "
                  f"skeleton's tensors)")
            shutil.rmtree(_old, ignore_errors=True)

    cb.stage(stages.ROUTER, "running", "training router")
    print(f"\n{'=' * 60}")
    print(f"Stage 5: Training router")
    print(f"{'=' * 60}")

    router_was_present = router_mod.router_is_done(config, expert_corpus_paths)
    if not router_was_present:
        # NAME THE DRIFT. A silently-refused skip is the mystery generator:
        # "it retrained the router again" with no reason is how a real
        # divergence hides behind a shrug. The stitch prints its drift
        # reasons; the router prints its own the same way.
        reason = router_mod.router_stamp_diff(config, expert_corpus_paths)
        if reason:
            print(f"   router retraining: {reason}")
    # CORPORA, not specialist dirs. Passing specialist_dirs here is what made
    # a ten-minute run die on `open()` at stage 5.
    router_dir = router_mod.train_router(
        config, list(specialist_dirs.keys()), expert_corpus_paths)
    if not router_dir:
        result.failed_stage = stages.ROUTER
        result.message = "Router training failed"
        cb.stage(stages.ROUTER, "failed", result.message)
        return result

    cb.stage(stages.ROUTER,
             mf.SKIPPED if router_was_present else mf.DONE,
             f"router-trained → {router_dir}", artifact=router_dir)
    result.stages_completed.append(stages.ROUTER)
    result.artifacts[stages.ROUTER] = router_dir
    # The router's own convergence picture, same rule as the specialists':
    # fresh training prints its chart into the log, plain bytes only.
    if not router_was_present:
        router_curve = os.path.join(router_dir, curves_mod.CURVE_NAME)
        entries = curves_mod.read_curves(router_curve)
        if entries:
            print(curves_mod.render_curve(entries, "router"))

    # A FRESHLY TRAINED ROUTER INVALIDATES THE GGUF, and this is the last link
    # in the same chain. A restitch discards the old router (above); a new
    # router means the exported GGUF was converted from weights that no longer
    # exist - but export_is_done() only asks "is there a .gguf with a
    # .smokepass.txt beside it", both of which survive. Retrain one expert and
    # the build would restitch, retrain the router, then print "[skip] GGUF
    # export already done" and hand you the PREVIOUS model as the artifact.
    #
    # The proof goes with the file: a smoke pass belongs to the bytes it was
    # run against, and keeping either one would leave something on disk that
    # claims to be this build and is not.
    if not router_was_present:
        _stale = export_mod.gguf_path_for(config)
        _proof = _stale + ".smokepass.txt"
        if os.path.exists(_stale) or os.path.exists(_proof):
            print(f"   newly trained router - discarding the GGUF at {_stale} "
                  f"and its smoke pass (both describe the previous router)")
            for _p in (_stale, _proof):
                try:
                    os.remove(_p)
                except OSError:
                    pass

    # ── Stage 6: Export GGUF ──────────────────────────────────────────────
    cb.stage(stages.EXPORT_GGUF, "running", "exporting GGUF")
    print(f"\n{'=' * 60}")
    print(f"Stage 6: Exporting GGUF")
    print(f"{'=' * 60}")

    export_was_present = export_mod.export_is_done(config)
    gguf_path = export_mod.export_gguf(config, router_dir)
    if gguf_path is None:
        # WARNED, not DONE: nothing was converted and nothing was proven.
        # "warning" was out-of-vocabulary for the manifest; "warned" is now a
        # real terminal status the runner must not stamp over.
        cb.stage(stages.EXPORT_GGUF, mf.WARNED,
                 "GGUF export skipped (no llama.cpp)")
        result.stages_completed.append(stages.EXPORT_GGUF)
        result.artifacts[stages.EXPORT_GGUF] = "skipped (no llama.cpp)"
    elif gguf_path:
        cb.stage(stages.EXPORT_GGUF,
                 mf.SKIPPED if export_was_present else mf.DONE,
                 f"GGUF → {gguf_path}", artifact=gguf_path)
        result.stages_completed.append(stages.EXPORT_GGUF)
        result.artifacts[stages.EXPORT_GGUF] = gguf_path
    else:
        result.failed_stage = stages.EXPORT_GGUF
        result.message = "GGUF export failed"
        cb.stage(stages.EXPORT_GGUF, "failed", result.message)
        return result

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    result.ok = True
    result.message = (f"Build complete in {elapsed:.0f}s. "
                      f"{len(result.stages_completed)} stages done. "
                      f"GGUF: {gguf_path or 'skipped'}")
    print(f"\n{'=' * 60}")
    print(f"✨ Ms.MoE build complete in {elapsed:.0f}s")
    print(f"{'=' * 60}")
    print(f"   Specialist dirs: {len(specialist_dirs)}")
    for name, path in specialist_dirs.items():
        print(f"     {name:12} → {path}")
    print(f"   MoE skeleton:    {moe_dir}")
    print(f"   Router-trained:  {router_dir}")
    print(f"   GGUF:            {gguf_path or 'skipped'}")
    # Next steps point at THIS tool's own verbs, not at the Lab scripts they
    # were carved out of. A stranger who pip-installed ms-moe-maker has no
    # verify_stitch_complete.py and no eval_fraunkenstein.py, and telling them
    # to run one is telling them they are using someone else's tool.
    print(f"\n   Next steps:")
    print(f"     ms-moe-maker smoke <recipe>     # does the GGUF generate?")
    print(f"     ms-moe-maker eval  <recipe>     # expert-only vs MoE, dead-expert flag")

    return result
