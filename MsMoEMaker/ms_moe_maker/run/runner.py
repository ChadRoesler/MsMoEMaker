"""Fork the pipeline, follow it, and report what it is doing.

WRAP-THEN-CARVE, and why this file is a subprocess driver rather than an import.

`fraunkenstein_universal.py` is 2483 lines that work. Inside them are three
rungs' worth of hard-won knowledge about Jetson allocators, GGUF loader limits,
tqdm bars that lie, and an OOM that took a box down for measuring the wrong
thing. Rewriting that as a first move risks all of it to gain a file layout.
So the first move is to put a stable CLI, an event stream and a manifest in
front of it, and carve behind those. The contract is the product; the internals
can move for a year without anyone downstream noticing.

FORK, NEVER IMPORT. Non-negotiable, and not only for tidiness:

  * importing the pipeline executes ~800 lines of configuration, prints a
    banner, and imports torch - so `ms-moe-maker validate` would cost a CUDA context.
  * PYTORCH_CUDA_ALLOC_CONF must be set BEFORE torch initialises or it does
    nothing at all. In-process, our own import graph decides whether we win
    that race. In a child, the environment is simply correct at exec time.
    This is the lever measured at 106.6 GB reserved versus 8.3 GB for the same
    weights; losing it silently is not an option.
  * a build that OOMs should kill a subprocess, not the thing reporting on it.

It is also the same rule stagehand follows one level up - a stagehand is not on
stage - and it means the automated path runs the literal command a human would
type, so the hand-run path can never rot from having no users.

READING THE CHILD. Milestone regexes are lifted from seren_theatre/sources.py,
which already parses these logs and has already been burned by them: the
`_LABELLED` check exists because "579" appears identically under every expert
and is a weight-loading bar, not a step count, and the first parser written
against this log reported 579/579 at 2398it/s. Those patterns are quoted here,
not re-derived. When the carve replaces prints with structured output, this
module gets simpler and sources.py stops needing them at all.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..data import corpus
from . import manifest as mf
from . import stages as st
from .events import Events
from ..config.levers import Translation

# -- what the child says, and what it means ----------------------------------
# Quoted from the pipeline's own prints. Each maps a line to (stage_id, status).

_SKIP = re.compile(r"^\[skip\] (.+?) already present at (.+)$")
# The code-corpus phase, which _SKIP alone does NOT cover. Three separate
# messages, all quoted from the pipeline, all previously invisible:
#
#   "[skip] code datasets already built:"  - the SUMMARY early-out, taken when
#       every language is already on disk. Different wording from _done()'s
#       per-language line, so it matched nothing.
#   "Shard scan will hunt only: ..." / "N shards available; ..."  - the START
#       of a fresh scan. On a first run with no cached corpora this is the
#       single longest phase of the build - 45 GB of shards - and the stage sat
#       at `pending` for all of it, which is the worst possible time for the
#       viewer to have nothing to say.
#   "Scanned N repos across M shard(s)."  - the end of it.
_SKIP_ALL_CODE = re.compile(r"^\[skip\] code datasets already built")
_CODE_START = re.compile(r"^Shard scan will hunt only:|shards available; will pull")
_CODE_DONE = re.compile(r"^Scanned (\d+) repos across (\d+) shard")
_FINETUNE = re.compile(r"^Fine-tuning (\S+?)\.\.\.")
_SAVED = re.compile(r"Dense specialist saved to (.+)$")
_STITCH = re.compile(r"Stitching (\d+) experts")
_SKELETON = re.compile(r"MoE skeleton saved")
_ROUTER = re.compile(r"router-only training: ([\d,]+) trainable")
_ALIVE = re.compile(r"Agent MoE is ALIVE")
_GGUF_START = re.compile(r"^Exporting GGUF")
_GGUF_OK = re.compile(r"converted OK \(([\d.]+) GB\)")
_SMOKE_OK = re.compile(r"smoke test PASSED")
_AGENT_READY = re.compile(r"Agent dataset ready: (\d+) samples")
_CFG = re.compile(r"^\[cfg\] (.+)$")

# Lines that mean the run is in trouble. Surfaced as warnings on the event
# stream AND pinned onto the current stage's note, because a warning that
# scrolls past in a six-hour log is a warning nobody sees.
_WARNINGS = (
    (re.compile(r"\*\*\* DISAGREES WITH THE ENV"),
     "dense_layers env is being ignored - a skeleton already exists"),
    (re.compile(r"is SHORT of the token budget"),
     "an expert is short of its token budget"),
    (re.compile(r"ALLOCATOR BALLOON"), "allocator ballooning"),
    (re.compile(r"did not finish in \d+s"), "smoke test hung"),
    (re.compile(r"CUDA out of memory|NV_ERR_NO_MEMORY"), "CUDA out of memory"),
    (re.compile(r"Traceback \(most recent call last\)"), "traceback in the child"),
)

# The one child failure that is ALWAYS an environment answer rather than a bug.
# Reported with the interpreter that was actually used, because "No module
# named 'torch'" on a box that definitely has torch is a genuinely confusing
# thing to read at 2am.
_MISSING_MODULE = re.compile(
    r"ModuleNotFoundError: No module named '([^']+)'")

# The pipeline's `_done()` messages name the artifact in prose. Map its words
# back onto stage ids so a resumed run reports SKIPPED instead of looking like
# it never happened.
_SKIP_WHAT = {
    "MoE skeleton": st.STITCH,
    "trained MoE (final)": st.ROUTER,
    "GGUF export": st.EXPORT_GGUF,
    "agent dataset": st.DATA_SYNTH,
    "MCP agent traces": st.DATA_SYNTH,
}


def _is_generated(source: Any) -> bool:
    """Does this source have to be GENERATED rather than fetched?

    Asked of the corpus registry, not of the string "synth". A plugin that
    registers a generated kind gets a data.synth stage in the viewer for free;
    hardcoding the name here would have meant only OUR generator was visible,
    and an invisible stage is the longest phase of a build looking like a hang.
    """
    kind = corpus.get(getattr(source, "kind", "") or "")
    return bool(kind and kind.generated)


class Change(str):
    """One drifted field. READS as the prose line, CARRIES the parts.

    WHY A str SUBCLASS AND NOT A dataclass. Two consumers want two shapes of
    the same fact and neither may be the copy that goes stale:

        cli/build.py  prints it   -> `say(f"    * {c}")`
        events.error  emits it    -> a field/was/now row a dashboard renders

    The old code had only the prose, so seren-theatre's Backstage showed the
    operator a wall of text it had to split on " -> " to make a table of -
    parsing prose, from a program that had the tuple and threw it away. The
    obvious fix is to return both, which means two lists, which means a third
    place where they can disagree. Being a str instead means there is ONE
    object: `str(c)` is what gets printed and `c.as_dict()` is what gets
    emitted, and no edit can make them describe different things.

    Every existing caller keeps working untouched - f-strings, sorting, `==`
    against a plain string in the tests, and json.dumps(default=str), which
    serialises a str subclass as the string it is.
    """

    field: str
    was: Any
    now: Any

    def __new__(cls, field: str, was: Any = None, now: Any = None,
                text: Optional[str] = None) -> "Change":
        # `text` is for the entries that are NOT a field diff at all - "the
        # previous manifest is unreadable", "this run predates build ids".
        # Those are sentences about the comparison itself; they carry no
        # field, and a renderer keys off that rather than off a sentinel.
        rendered = text if text is not None else f"{field}: {was!r} -> {now!r}"
        obj = super().__new__(cls, rendered)
        obj.field = field
        obj.was = was
        obj.now = now
        return obj

    @property
    def kind(self) -> str:
        """moved | first-recorded | no-longer-recorded | note.

        THE ONE THING A READER HAS TO BE ABLE TO TELL APART. Resuming into a
        directory built before a field existed reports that field as changed
        - correctly, because unknown is not unchanged - and on a 92-field
        config that is seventy-odd rows of "the old manifest never said",
        with the ONE knob somebody actually moved sitting in the middle of
        them. Rendered identically, the important line is buried in a list
        nobody reads, which is the wall of text this whole change is about.

        Decided HERE, off the sentinel fingerprint_diff actually writes,
        rather than by a consumer matching the string "(absent)" - one fact,
        in the place that owns it.
        """
        if self.field is None:
            return "note"
        from ..config.pipeline import ABSENT
        if self.was == ABSENT:
            return "first-recorded"
        if self.now == ABSENT:
            return "no-longer-recorded"
        return "moved"

    def as_dict(self) -> Dict[str, Any]:
        # `was`/`now` go through repr() rather than out as live objects: a
        # resolved config value can be a Path, a set, or an enum, and the far
        # end of this is a browser. The prose already showed the repr, so the
        # table and the sentence say the same thing about the same value.
        return {"field": self.field, "text": str(self), "kind": self.kind,
                "was": None if self.field is None else repr(self.was),
                "now": None if self.field is None else repr(self.now)}


class Runner:
    """Drives one build and keeps the manifest honest while it runs."""

    def __init__(self, recipe: Any, pipeline: Path, translation: Translation,
                 events: Events, cwd: Optional[Path] = None,
                 dryrun: bool = False, python: Optional[str] = None,
                 builder: bool = False, only: Sequence[str] = (),
                 timeout: Optional[int] = None) -> None:
        self.recipe = recipe
        self.pipeline = Path(pipeline) if pipeline else None
        self.builder = builder
        self.translation = translation
        self.ev = events
        self.cwd = Path(cwd or (self.pipeline.parent if self.pipeline else Path.cwd()))
        self.dryrun = dryrun
        # The experts --only named. Validated by the caller (cli/build.py) so
        # a typo never reaches a run; carried here because the Runner is what
        # decides which of the two build paths gets it.
        self.only = tuple(only or ())
        # WHICH INTERPRETER RUNS THE PIPELINE. Defaults to ours, and that
        # default was a bug for exactly as long as it was the only option.
        #
        # The entire argument for ms-moe-maker being a separate package is that it is
        # small enough to live anywhere - `ms-moe-maker validate` on a laptop, the CLI
        # inside seren-theatre's venv - while the TRAINER lives in whatever fat
        # venv has torch. Forking is what makes that possible. Hardcoding
        # sys.executable silently collapsed the two back into one, so the
        # pipeline was launched with the viewer's interpreter and died on
        # `import torch` - which is not a missing dependency, it is the right
        # dependency in the other venv.
        self.python = python or sys.executable

        # Seconds of silence a --pipeline child may produce before the wrapper
        # kills it. None/0 means the manifest's stale window. See
        # run_subprocess - the manifest has always known how to spot a hung
        # build; this is what lets the runner act on the same fact.
        self.timeout = timeout

        # ONE RESOLVER, NOT TWO. This used to call
        # resolve_roots(recipe.size, dryrun) with the RAW recipe size, which is
        # "auto" in any recipe that lets the tier pick - while the builder gets
        # its paths from build_config, which resolves "auto" to a concrete size
        # first. The two then disagreed: the manifest was written to
        # msmoe_run_auto while every artifact landed in msmoe_run_7B.
        #
        # A manifest in a different directory from the run it describes is
        # worse than no manifest. A watcher finds an empty-looking run and a
        # resume finds no artifacts, and both look like "nothing happened".
        # Ask build_config once; it is the thing that decides.
        from ..config import pipeline as cfg_module
        roots = cfg_module.resolve_run_roots(recipe, dryrun=dryrun)
        self.run_dir = self.cwd / roots["output"]
        self.data_root = self.cwd / roots["data"]

        experts = [e.name for e in recipe.experts]
        # Which experts have to be GENERATED, asked of the recipe rather than
        # inferred from a name. See stages.plan - this used to be a hardcoded
        # check for "agentcore", so any other synth expert got no stage and its
        # longest phase ran invisibly.
        synth = [e.name for e in recipe.experts
                 if _is_generated(getattr(e, "source", None))]
        self.manifest = mf.Manifest(
            recipe_id=_recipe_id(recipe),
            name=recipe.name,
            size=recipe.size,
            base=recipe.base,
            experts=experts,
            refusals=list(translation.refusals),
            stages=[mf.Stage(id=sid, label=label)
                    for sid, label in st.plan(
                        experts, synth,
                        # gates= means "does this path emit gate.experts?".
                        # The in-package builder does; the legacy subprocess
                        # pipeline does not. The plan used to say False for
                        # both, so the manifest's stage list was short by one
                        # and the gate appeared mid-run as an unpredicted
                        # stage, growing the ladder a rung.
                        gates=(self.pipeline is None
                               or not self.pipeline.is_file()),
                        abliterate=bool(getattr(
                            getattr(recipe, "abliterate", None), "enabled", False)))],
        )
        # WHAT THIS RUN IS BUILDING, stamped before a single stage runs.
        # Best-effort: a fingerprint that cannot be computed must not take a
        # build down, it just costs the drift check.
        try:
            from ..config import pipeline as _cfg_mod
            _c = _cfg_mod.build_config(recipe, dryrun=bool(self.dryrun))
            self.manifest.resolved = _cfg_mod.build_fingerprint(_c)
            self.manifest.build_id = _cfg_mod.build_id(_c)
            # The glossary for exactly the fields we just stamped - not the
            # whole table. A row the playbill cannot show is a row it does not
            # need explained, and keying the two together is what stops the
            # manifest describing knobs this run does not have.
            from ..config import knobs as _knobs_mod
            self.manifest.knobs = _knobs_mod.for_fields(self.manifest.resolved)
        except Exception:
            pass
        self.manifest.defaults_files = dict(
            getattr(recipe, "defaults_digests", None) or {})
        self._drift: List[str] = []
        self._current: Optional[str] = None
        self._missing_module: Optional[str] = None
        # Preserved once it SUCCEEDS, on the first flush that can - see
        # _preserve_recipe.
        self._recipe_saved = False

    # -- manifest bookkeeping ----------------------------------------------

    def _flush(self) -> None:
        """Persist. Cheap, atomic, and the only way a watcher learns anything.

        Called after every state change rather than on a timer: the manifest is
        the heartbeat, and `Manifest.stale()` reads `updated` to decide whether
        a run died. A lazy writer would make a healthy slow stage look dead.
        """
        try:
            mf.write(self.run_dir, self.manifest)
        except OSError as exc:
            # Never let reporting kill the build it is reporting on.
            self.ev.warning(f"could not write the run manifest: {exc}")
        self._preserve_recipe()

    def _preserve_recipe(self) -> None:
        """Copy the recipe into the run directory. Once, best effort.

        FROM HERE BECAUSE THIS IS WHERE THE DIRECTORY EXISTS. `mf.write` mkdirs
        its own parent, so the first flush is the first moment there is anywhere
        to put this - and _flush runs on every build path, in-process and
        subprocess alike, so hanging it here means there is no route that
        forgets. Guarded by a flag rather than by checking the disk: the answer
        cannot change during a run, and a stat per stage transition to re-learn
        something we already know is a poll pretending to be a fact.

        BEST EFFORT, LIKE THE MANIFEST ABOVE IT. A build that failed because its
        own bookkeeping could not be written would be a worse trade than a
        build whose record is missing a file - and the warning goes on the event
        stream, where the person watching will see it, rather than into a log
        nobody opens.

        THE FLAG IS SET ON SUCCESS, NOT ON ATTEMPT. It used to be set first, so
        one transient failure on the first flush - the directory not there yet
        on a slow mount, a momentary permission race - meant the run never got
        its recipe, silently, with one warning scrolled off the top of a
        nine-hour log. Now the next flush tries again, and a disk that stays
        broken warns on every flush, which is exactly what the manifest write
        above already does for the same failure.

        A hand-constructed Recipe has no source at all, which is not an error:
        `parse()` stays pure and tests build recipes in memory. Nothing to copy
        means nothing to copy.
        """
        if self._recipe_saved:
            return
        text = getattr(self.recipe, "source_text", None)
        origin = getattr(self.recipe, "source_path", "") or ""
        if not text:
            self._recipe_saved = True     # nothing to copy is a final answer
            return
        try:
            mf.write_recipe(self.run_dir, text, Path(origin).suffix)
        except OSError as exc:
            self.ev.warning(f"could not preserve the recipe: {exc}")
            return
        self._recipe_saved = True

    def _set(self, stage_id: str, status: str, **kw: Any) -> None:
        stage = self.manifest.stage(stage_id)
        if stage is None:                   # an expert the plan didn't predict
            stage = mf.Stage(id=stage_id, label=st.label_for(stage_id))
            self.manifest.stages.append(stage)
        now = time.time()
        if status == mf.RUNNING and stage.started is None:
            stage.started = now
        if status in mf.TERMINAL:
            stage.ended = now
            if stage.started is None:
                stage.started = now
        stage.status = status
        for key, value in kw.items():
            setattr(stage, key, value)
        if status == mf.RUNNING:
            self._current = stage_id
        self.ev.stage(stage_id, status, label=stage.label,
                      elapsed=round(stage.elapsed or 0.0, 1))
        self._flush()

    def _finish_current(self, status: str = mf.DONE, **kw: Any) -> None:
        if self._current:
            # A TERMINAL STATUS THE STAGE ALREADY EARNED WINS. The builder
            # reports "warned" for an export it skipped (no llama.cpp) and
            # "skipped" for a resumed one; this method used to stamp `done`
            # over both on success, so Theatre painted "Export GGUF: done"
            # when no GGUF existed and none was attempted. Only a failure may
            # overwrite a terminal status.
            stage = self.manifest.stage(self._current)
            if stage is not None and stage.status in mf.TERMINAL \
                    and status != mf.FAILED:
                self._current = None
                return
            # APPEND to a note rather than replacing it. Losing what the stage
            # had already learned is a real loss: a GGUF stage that recorded
            # "converted 3.78 GB - smoke test pending" and then died would have
            # that replaced by a bare "child exited 1", throwing away the one
            # fact that says how far it actually got. Caught by the fake
            # pipeline; the two facts are both true and both wanted.
            note = kw.get("note")
            if note:
                stage = self.manifest.stage(self._current)
                existing = stage.note if stage else None
                if existing and note not in existing:
                    kw["note"] = f"{existing}; {note}"
            self._set(self._current, status, **kw)
            self._current = None

    # -- the run ------------------------------------------------------------

    # -- resume safety -------------------------------------------------------

    # THE RUN-LEVEL GUARD DEFERS TO THE STAGE GUARDS FOR KNOBS THE STAGES OWN.
    # The router stage stamps its knobs beside the trained gate
    # (router_knobs.json) and retrains on drift - the stage guard is the
    # finer instrument, and the coil's whole premise ("a nudge retrains the
    # router alone - the knob stamp pays") died on the run-level refusal
    # firing first. Every field here is re-verified by the router's own
    # stamp and shapes NOTHING else: seed, max_seq_length, experts_per_tok
    # and tools_expert_name sit in the router's stamp too but STAY guarded
    # here, because they also shape the specialists, the synth stage or the
    # stitch's gate axis - and a guard that defers wrongly is a guard that
    # silently blesses mixed settings.
    STAGE_VERIFIED_KNOBS = frozenset({
        "router_epochs", "router_batch", "router_accum", "lr_router",
        "router_aux_loss_coef", "agent_mix_fraction", "gate_calib_fraction",
        "router_mix_total", "code_prompt_unnamed_fraction",
    })

    def split_drift(self, changed):
        """(fatal, stage_verified): the run-level refusal fires only on
        drift the stages do NOT re-verify themselves. Fields whose field is
        None (the fail-closed prose-only cases) count as fatal - an
        unverifiable change is exactly what the guard exists for."""
        fatal = [c for c in changed
                 if getattr(c, "field", None) not in self.STAGE_VERIFIED_KNOBS]
        handled = [c for c in changed
                   if getattr(c, "field", None) in self.STAGE_VERIFIED_KNOBS]
        return fatal, handled

    def drift(self):
        """(changed_fields, finished_stage_ids) if this run dir was built by a
        DIFFERENT build, else ([], []).

        THE FAILURE THIS EXISTS FOR. Stages self-skip on artifacts found on
        disk. So: build with target_steps 400, stop halfway, edit the number -
        in the recipe, or now just as easily in a defaults file the recipe
        never mentions - and resume. The finished expert is SKIPPED at 400, the
        rest train at 1200, and the result is a model whose specialists were
        not trained the same way, with nothing anywhere saying so.

        A recipe edit at least leaves a diff you made on purpose. A defaults
        edit is a file three directories away that another person may have
        changed. Same class of bug, much easier to hit, so the check is worth
        more than it costs.
        """
        if not self.manifest.build_id:
            # The CURRENT run could not be fingerprinted - there is no basis
            # for a comparison, which is the same as "we cannot prove resume
            # is safe". Fail CLOSED: report the unknown and let --force decide.
            # UNREADABLE IS NOT ABSENT, ON THIS PATH EITHER.
            # The fail-closed handler below covers the fingerprinted case; this
            # branch swallowed UnreadableManifest into `prev = None` and
            # returned "no drift" - and it is the WORSE case of the two. Here
            # the current run could not be fingerprinted AND the previous
            # manifest cannot be read: two unknowns stacked, reported as clean.
            # A missing file is a genuine first run. A corrupt one is not.
            try:
                prev = mf.read(self.run_dir)
            except mf.UnreadableManifest:
                return ([Change(None, text=
                         "the previous manifest is unreadable AND this run's "
                         "settings could not be fingerprinted - resume cannot "
                         "be verified from either side")],
                        ["unknown"])
            except Exception as exc:
                # FAIL CLOSED, SAME AS EVERY BRANCH AROUND IT. "Could not
                # verify" must never read as "verified clean" - a resume guard
                # that fails open on a surprise is not a guard.
                return ([Change(None, text=(
                    f"the previous manifest could not be read "
                    f"({exc.__class__.__name__}) and this run's settings could "
                    f"not be fingerprinted - resume cannot be verified"))],
                    ["unknown"])
            if prev is None:
                return [], []
            finished = [s.id for s in prev.stages
                        if s.status in (mf.DONE, mf.SKIPPED)]
            return ([Change(None, text=
                     "this run's settings could not be fingerprinted, so "
                     "resume cannot be verified against the previous build")],
                    finished or ["unknown"])
        try:
            prev = mf.read(self.run_dir)
        except mf.UnreadableManifest:
            # FAIL CLOSED. A manifest we cannot read (corrupt JSON, truncated
            # by the disk-full preflight warns about) used to read as "no
            # drift" - the one guard between an edited knob and a
            # mixed-settings model, disabled by its own input.
            return ([Change(None, text=
                     "the previous manifest is unreadable (corrupt or "
                     "truncated) - refusing to guess about resume")],
                    ["unreadable"])
        except Exception as exc:
            # FAIL CLOSED. Only the named corrupt-file case above is an
            # expected failure; a surprise here is still "we could not
            # verify", which is the one thing this guard must never report
            # as clean.
            return ([Change(None, text=(
                f"the previous manifest could not be read "
                f"({exc.__class__.__name__}) - resume cannot be verified"))],
                ["unknown"])
        if prev is None:
            return [], []
        if not prev.build_id:
            # Every run directory written before build ids existed: its
            # settings are unknowable, which is not the same as "unchanged".
            finished = [s.id for s in prev.stages
                        if s.status in (mf.DONE, mf.SKIPPED)]
            return ([Change(None, text=
                     "this run predates build ids - its settings are "
                     "unknown, so resume cannot be verified")],
                    finished or ["unknown"])
        if prev.build_id == self.manifest.build_id:
            return [], []
        finished = [s.id for s in prev.stages if s.status in (mf.DONE, mf.SKIPPED)]
        try:
            from ..config.pipeline import fingerprint_diff
            changed = [Change(k, was, now)
                       for k, was, now in fingerprint_diff(
                           prev.resolved or {}, self.manifest.resolved or {})]
        except Exception:
            changed = [Change(None, text=
                              "(the previous manifest recorded no resolved config)")]
        if not changed:
            changed = [Change("build_id", prev.build_id,
                              self.manifest.build_id)]
        for path, digest in (prev.defaults_files or {}).items():
            now = (self.manifest.defaults_files or {}).get(path)
            if now and now != digest:
                changed.append(Change(f"defaults file {path}", digest, now))
        return changed, finished

    def run(self) -> int:
        """Execute the build.

        If self.pipeline is None or the pipeline file doesn't exist, runs
        the in-package builder (builder.py).  Otherwise forks the pipeline
        as a subprocess (legacy wrap-then-carve mode).
        """
        if self.pipeline is None or not self.pipeline.is_file():
            return self.run_builder()
        return self.run_subprocess()

    def run_builder(self) -> int:
        """Run the in-package builder (builder.py) directly.

        This is the new path: no subprocess, the manifest is updated
        in-process by the builder's own manifest writes + the Runner's
        bookkeeping via the manifest reference.
        """
        from . import builder as bld_mod

        # THE ENV HALF OF translate() USED TO BE SUBPROCESS-ONLY. run_subprocess
        # puts it in the child's environment; this path emitted it as
        # env_applied= and never touched os.environ - so the recipe's
        # runtime.alloc_conf, the lever measured at 106.6 GB reserved versus
        # 8.3 GB for the same weights, was lost silently on the default path
        # while being reported under "agreed". Apply it HERE, BEFORE any import
        # that can initialise torch, and restore afterwards so one Runner in a
        # long-lived process (tests) cannot leak into the next run.
        prev_env = {}
        for key, value in self.translation.env.items():
            prev_env[key] = os.environ.get(key)
            os.environ[key] = value

        # Connect builder stage events to manifest bookkeeping
        def _on_stage(stage_id, status, note="", artifact=None):
            # RELATIVISED HERE, in one place. Stage.artifact promises a path
            # relative to the run directory so the manifest survives being
            # moved, copied to another box, or read through a mount with a
            # different prefix - which is exactly what Theatre does over a
            # share. The builder deals in absolute paths because it is the one
            # creating them; _relative is the seam between those two facts.
            #
            # Only passed when there IS one: _set does setattr, so handing it
            # artifact=None would blank an artifact a previous transition of the
            # same stage had already recorded.
            if artifact:
                self._set(stage_id, status, note=note,
                          artifact=_relative(str(artifact), self.run_dir))
            else:
                self._set(stage_id, status, note=note)

        self.ev.started(recipe_id=self.manifest.recipe_id,
                        name=self.manifest.name, size=self.manifest.size,
                        experts=self.manifest.experts,
                        run_dir=str(self.run_dir), data_root=str(self.data_root),
                        command="ms-moe-builder", cwd=str(self.cwd),
                        env_applied=self.translation.env,
                        agreed=self.translation.agreed)
        self.ev.say("→ builder (in-process)")

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._set(st.PREFLIGHT, mf.RUNNING)

        # THE WIRE CONTRACT ON THE DEFAULT PATH. Under --json, stdout belongs
        # to the event stream and NOTHING else may write to it - but the
        # in-package builder and its data/train stages print prose to stdout
        # (43 bare print()s). run_subprocess funnels the child correctly;
        # this path did neither, so `build r.yaml --json | jq` got
        # `============` and `[cfg] batch=4x2` interleaved with events. Swap
        # stdout to stderr for the duration; Events keeps its own reference to
        # the real stdout, so the stream itself is untouched.
        _real_stdout = sys.stdout
        if self.ev.enabled:
            sys.stdout = sys.stderr

        try:
            result = bld_mod.run_pipeline(
                self.recipe,
                force=self.translation.force,
                dryrun=self.dryrun,
                callback=bld_mod.StageCallback(notify=_on_stage),
                only=self.only,
            )

            ok = result.ok
            if not ok:
                self._finish_current(mf.FAILED, note=result.message or "builder failed")
                self.ev.error(stage=result.failed_stage or "build",
                              message=result.message or "builder failed")
            else:
                self._finish_current(mf.DONE)
                self.ev.say(result.message or "build complete")

        except Exception as exc:
            # BOTH CHANNELS, ALWAYS. `ev.error` is emit(), which is gated on
            # --json - so without that flag a failed build recorded the reason
            # in the manifest, emitted nothing, and returned exit 1 with ZERO
            # output. Success printed; failure did not. Exactly backwards, and
            # it reads to the person running it as "it just stopped".
            #
            # `say` is the human channel and is never gated. An error has to
            # reach a human on the channel a human is reading, and the machine
            # stream is an addition to that, never a replacement for it.
            stage = self._current or "build"
            self._finish_current(mf.FAILED, note=str(exc))
            self.ev.error(stage=stage, message=str(exc))
            self.ev.say(f"\nBUILD FAILED at {stage}: "
                        f"{exc.__class__.__name__}: {exc}")
            # The traceback too. This is a developer tool driving other
            # people's training runs; `str(exc)` on a bare HTTP or KeyError
            # names the symptom and hides the location.
            import traceback
            self.ev.say(traceback.format_exc().rstrip())
            self.ev.say(f"\n  manifest: {self.run_dir / mf.MANIFEST_NAME}")
            ok = False

        finally:
            sys.stdout = _real_stdout
            for key, value in prev_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

        self.manifest.finished = time.time()
        self.manifest.ok = ok
        self._flush()
        self.ev.done(ok=ok, run_dir=str(self.run_dir),
                     stages_done=self.manifest.done_count,
                     stages_total=len(self.manifest.stages),
                     refusals=len(self.manifest.refusals))
        # A terminal line for the human too, so "did it finish?" is never
        # answered by the absence of output.
        self.ev.say(f"{'OK' if ok else 'FAILED'} - "
                    f"{self.manifest.done_count}/{len(self.manifest.stages)} "
                    f"stages, run_dir {self.run_dir}")
        return 0 if ok else 1

    def run_subprocess(self) -> int:
        """Legacy: fork the pipeline as a subprocess (wrap-then-carve)."""
        # --only CANNOT CROSS THIS BOUNDARY. The forked script has no
        # per-expert force and no way to be told about one, so passing the
        # flag here would retrain nothing and report success - which is the
        # exact failure --only exists to delete. Refuse it out loud instead.
        if self.only:
            msg = ("--only is not supported on the legacy --pipeline path: "
                   "the forked script has no per-expert force, so the named "
                   "expert(s) would not retrain and the build would still "
                   "report success. Drop --pipeline to use the in-package "
                   "builder.")
            self.ev.say(f"REFUSED: {msg}")
            self.ev.error(stage="build", message=msg)
            self.ev.done(ok=False, errors=1, warnings=0)
            return 1
        env = dict(os.environ)
        env.update(self.translation.env)
        if self.dryrun:
            env["MSMOE_DRYRUN"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        self.ev.started(recipe_id=self.manifest.recipe_id,
                        name=self.manifest.name, size=self.manifest.size,
                        experts=self.manifest.experts,
                        run_dir=str(self.run_dir), data_root=str(self.data_root),
                        command=str(self.pipeline.name), cwd=str(self.cwd),
                        env_applied=self.translation.env,
                        agreed=self.translation.agreed)

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._set(st.PREFLIGHT, mf.RUNNING)

        cmd = [self.python, str(self.pipeline.name)]
        self.ev.say(f"→ {' '.join(cmd)}   (cwd {self.cwd})")

        proc = subprocess.Popen(
            cmd, cwd=str(self.cwd), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, errors="replace")

        assert proc.stdout is not None

        # THE HUNG CHILD, GIVEN A DEADLINE. Reading the pipe directly blocks
        # forever on a child that stops writing, so the wrapper hung beside it
        # - while the manifest's stale() heartbeat, which exists to spot
        # exactly that, was a fact the runner could not act on. A pump thread
        # decouples reading from waiting, so the loop below can time out on
        # SILENCE, kill the child and report honestly instead of freezing the
        # console that launched it.
        #
        # The timeout is IDLE time, not wall-clock: a long build that keeps
        # reporting stays alive; a dead one cannot. The default is the
        # manifest's own stale window, so the wrapper and every reader agree
        # on what "quiet too long" means. --pipeline-timeout N overrides it.
        import queue
        import threading

        idle_timeout = int(self.timeout or 0) or mf.STALE_AFTER_SECONDS
        lines: "queue.Queue" = queue.Queue()

        def _pump() -> None:
            for raw in proc.stdout:  # type: ignore[union-attr]
                lines.put(raw)
            lines.put(None)  # EOF sentinel

        threading.Thread(target=_pump, daemon=True).start()

        killed_idle = False
        code = None
        try:
            while True:
                try:
                    raw = lines.get(timeout=idle_timeout)
                except queue.Empty:
                    if proc.poll() is not None:
                        raw = lines.get()   # exited: drain what remains
                    else:
                        proc.kill()
                        proc.wait()
                        killed_idle = True
                        self.ev.say(
                            f"   the pipeline went quiet for {idle_timeout}s "
                            f"- killed it. A viewer's stale() check would "
                            f"already have concluded the same thing; the "
                            f"wrapper now acts on that fact instead of "
                            f"hanging beside it.")
                        break
                if raw is None:
                    break
                line = raw.rstrip("\n")
                # Pass the child's own words through untouched. A wrapper that
                # swallows the log it is summarising makes debugging strictly
                # harder than not having the wrapper.
                self.ev.say(line)
                self._consume(line)
        finally:
            code = proc.wait()

        ok = code == 0
        if not ok:
            hint = ""
            if killed_idle:
                hint = (f"; the pipeline went quiet for {idle_timeout}s and "
                        f"was killed - the manifest will say why")
            elif self._missing_module:
                hint = (f"; the pipeline was run with {self.python} and could "
                        f"not import {self._missing_module!r} - that is an "
                        f"environment answer, not a missing dependency. Point "
                        f"--python at the venv that has it.")
                self.ev.error(stage="environment", message=hint.lstrip("; "))
                self.ev.say("")
                self.ev.say(f"   The pipeline ran under: {self.python}")
                self.ev.say(f"   It could not import:    {self._missing_module}")
                self.ev.say("   ms-moe-maker is deliberately small and does NOT ship "
                            "the trainer's dependencies.")
                self.ev.say("   Point it at the training venv:")
                self.ev.say("     ms-moe-maker build recipe.yaml "
                            "--python /path/to/train-venv/bin/python")
            self._finish_current(mf.FAILED, note=f"child exited {code}{hint}")
            self.ev.error(stage=self._current or "run",
                          message=f"pipeline exited {code}")
        else:
            self._finish_current(mf.DONE)
            for stage in self.manifest.stages:
                if stage.status == mf.PENDING:
                    # Honest: the run finished without ever reaching this.
                    # Almost always means the artifact already existed and the
                    # child said nothing, but we did not SEE that, so we do not
                    # claim it.
                    stage.note = stage.note or "never reported by the pipeline"

        self.manifest.finished = time.time()
        self.manifest.ok = ok
        self._flush()
        self.ev.done(ok=ok, exit_code=code, run_dir=str(self.run_dir),
                     stages_done=self.manifest.done_count,
                     stages_total=len(self.manifest.stages),
                     refusals=len(self.manifest.refusals))
        return code

    # -- line -> meaning ----------------------------------------------------

    def _consume(self, line: str) -> None:
        m = _MISSING_MODULE.search(line)
        if m:
            self._missing_module = m.group(1)

        for pattern, message in _WARNINGS:
            if pattern.search(line):
                self.ev.warning(message)
                if self._current:
                    stage = self.manifest.stage(self._current)
                    if stage:
                        stage.note = message
                        self._flush()

        m = _CFG.match(line)
        if m:
            self.ev.progress(st.PREFLIGHT, cfg=m.group(1))
            return

        if _SKIP_ALL_CODE.match(line):
            self._finish_current()
            self._set(st.DATA_CORPUS, mf.SKIPPED,
                      note="every language already on disk")
            return

        if _CODE_START.search(line):
            # Only if it has not already finished - the pipeline prints the
            # shard-count line even on a partial resume.
            stage = self.manifest.stage(st.DATA_CORPUS)
            if stage is None or stage.status not in mf.TERMINAL:
                self._finish_current()
                self._set(st.DATA_CORPUS, mf.RUNNING,
                          note="scanning shards")
            return

        m = _CODE_DONE.match(line)
        if m:
            self._set(st.DATA_CORPUS, mf.DONE,
                      note=f"scanned {m.group(1)} repos across "
                           f"{m.group(2)} shard(s)")
            self._current = None
            return

        m = _SKIP.match(line)
        if m:
            what, path = m.group(1), m.group(2)
            stage_id = _skip_to_stage(what)
            if stage_id:
                self._set(stage_id, mf.SKIPPED,
                          artifact=_relative(path, self.run_dir),
                          note="already present on disk")
            return

        m = _FINETUNE.match(line)
        if m:
            self._finish_current()
            self._set(st.finetune_id(m.group(1)), mf.RUNNING)
            return

        m = _SAVED.search(line)
        if m:
            self._finish_current(artifact=_relative(m.group(1), self.run_dir))
            return

        if _AGENT_READY.search(line):
            self._finish_current()
            self._set(st.DATA_SYNTH, mf.DONE)
            return

        if _STITCH.search(line):
            self._finish_current()
            self._set(st.STITCH, mf.RUNNING)
            return

        if _SKELETON.search(line):
            self._set(st.STITCH, mf.DONE,
                      artifact=st.artifact_for(st.STITCH))
            self._current = None
            return

        if _ROUTER.search(line):
            self._finish_current()
            self._set(st.ROUTER, mf.RUNNING)
            return

        if _ALIVE.search(line):
            self._set(st.ROUTER, mf.DONE, artifact=st.artifact_for(st.ROUTER))
            self._current = None
            return

        if _GGUF_START.search(line):
            self._finish_current()
            self._set(st.EXPORT_GGUF, mf.RUNNING)
            return

        m = _GGUF_OK.search(line)
        if m:
            # CONVERTED IS NOT PROVEN, and this is the one place the pipeline
            # has actually been burned: a GGUF that converts and then hangs its
            # smoke test would be treated as finished forever. So conversion
            # only records the artifact and a note - the stage stays RUNNING
            # until the smoke test says otherwise.
            stage = self.manifest.stage(st.EXPORT_GGUF)
            if stage:
                stage.note = f"converted {m.group(1)} GB - smoke test pending"
                self._flush()
            self.ev.progress(st.EXPORT_GGUF, converted_gb=float(m.group(1)))
            return

        if _SMOKE_OK.search(line):
            self._set(st.EXPORT_GGUF, mf.DONE,
                      note="converted and smoke-tested")
            self._current = None
            return


def _skip_to_stage(what: str) -> Optional[str]:
    """Map a `_done()` prose label onto a stage id.

    The per-language datasets say "<Language> dataset", which is one stage
    (data.corpus) covering several artifacts, so it is matched by suffix rather
    than listed.
    """
    if what in _SKIP_WHAT:
        return _SKIP_WHAT[what]
    if what.endswith(" dataset"):
        return st.DATA_CORPUS
    return None


def _relative(path: str, root: Path) -> str:
    """Store artifact paths relative to the run dir - see manifest.Stage.

    Falling back to the ABSOLUTE path was the original behaviour and it was
    wrong: manifest.Stage.artifact promises a relative path precisely so the
    manifest survives the run directory being moved, copied to another box, or
    read through a mount with a different prefix - which is exactly what
    Theatre does when it watches a stage over a share. One absolute path in
    there and that guarantee is gone, silently, for that entry.

    So an un-relativisable path degrades to its BASENAME, which is the part
    that was ever meaningful relative to the run directory. Caught by
    tests/test_runner.py the first time the fake pipeline ran.
    """
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except (ValueError, OSError):
        return Path(str(path).rstrip("/\\")).name or str(path)


def _recipe_id(recipe: Any) -> str:
    getter = getattr(recipe, "recipe_id", None)
    if callable(getter):
        return str(getter())
    return str(getter or "")
