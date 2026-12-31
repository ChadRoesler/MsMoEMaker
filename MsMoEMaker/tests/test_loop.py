"""The `loop:` block - loopwise, as a measurement first.

The config plumbing, the stage vocabulary, the presence rule and the
preflight refusal are all base-testable; the probe itself needs loopwise +
torch + a base model, so its shape is pinned at source level like the
other no-heavy-dep guarantees.
"""
from __future__ import annotations

import inspect
import os
import types

from ms_moe_maker.__main__ import main
from ms_moe_maker.config import pipeline as cfg
from ms_moe_maker.config import recipe as R
from ms_moe_maker.run import preflight as pfmod
from ms_moe_maker.run import stages as st


def _rec(**extra):
    body = {"schema_version": 1, "name": "t", "size": "0.5B",
            "experts": [{"name": "a", "source": {"kind": "hf", "repo": "o/d"}},
                        {"name": "b", "source": {"kind": "hf", "repo": "o/e"}}]}
    body.update(extra)
    return R.parse(body)[0]


# ── the recipe block ─────────────────────────────────────────────────────────

def test_the_loop_block_parses_both_shapes():
    assert _rec(loop=True).loop.enabled is True
    assert _rec(loop={"min_saving": 0.2}).loop.enabled is True
    assert _rec(loop={"min_saving": 0.2}).loop.min_saving == 0.2
    assert _rec().loop.enabled is False


def test_an_unknown_loop_key_warns_instead_of_crashing():
    rec, warns = R.parse({"schema_version": 1, "name": "t", "size": "0.5B",
                          "loop": {"min_saving": 0.1, "savingz": 0.3},
                          "experts": [{"name": "a",
                                       "source": {"kind": "hf", "repo": "o/d"}},
                                      {"name": "b",
                                       "source": {"kind": "hf", "repo": "o/e"}}]})
    assert any("loop.savingz" in w for w in warns), warns
    assert rec.loop.min_saving == 0.1


def test_training_a_loop_is_refused_until_it_ships():
    errs, _ = R.validate(_rec(loop={"probe_only": False}))
    assert any("probe_only must stay true" in e for e in errs), errs
    errs, _ = R.validate(_rec(loop={"min_saving": 0.0}))
    assert any("min_saving" in e for e in errs), errs
    errs, _ = R.validate(_rec(loop={"min_saving": 1.5}))
    assert any("min_saving" in e for e in errs), errs
    assert not R.validate(_rec(loop=True))[0]


def test_the_knobs_resolve_into_the_config():
    pc = cfg.build_config(_rec(loop={"min_saving": 0.2}), dryrun=False)
    assert pc.loop_enabled is True
    assert pc.loop_min_saving == 0.2
    pc2 = cfg.build_config(_rec(), dryrun=False)
    assert pc2.loop_enabled is False


# ── the stage vocabulary ─────────────────────────────────────────────────────

def test_loop_probe_is_a_stage_with_an_artifact():
    assert st.LOOP_PROBE in st.LABELS
    assert st.ARTIFACTS[st.LOOP_PROBE] == "loop_probe.json"


def test_the_plan_puts_the_probe_after_abliterate_before_corpus():
    rows = st.plan(["a", "b"], abliterate=True, loop=True)
    ids = [sid for sid, _ in rows]
    assert ids.index(st.ABLITERATE_BASE) < ids.index(st.LOOP_PROBE) \
        < ids.index(st.DATA_CORPUS), ids
    rows2 = st.plan(["a", "b"], loop=False)
    assert st.LOOP_PROBE not in [sid for sid, _ in rows2]


# ── the presence rule ────────────────────────────────────────────────────────

def test_loop_probe_is_done_is_the_artifact_presence(tmp_path):
    from ms_moe_maker.loop import probe as loop_mod
    cfg_obj = types.SimpleNamespace(output_root=str(tmp_path))
    assert loop_mod.loop_probe_is_done(cfg_obj) is False
    (tmp_path / "loop_probe.json").write_text("{}", encoding="utf-8")
    assert loop_mod.loop_probe_is_done(cfg_obj) is True


# ── the preflight refusal ────────────────────────────────────────────────────

def test_preflight_refuses_a_missing_loopwise():
    cfg_obj = types.SimpleNamespace(loop_enabled=True, loop_min_saving=0.1,
                                    loop_python="")
    pf = pfmod.Preflight()
    pfmod._check_loop(pf, cfg_obj)
    fails = pf.failures
    assert fails and any("no loopwise environment" in c.detail
                         for c in fails), fails
    assert any("loop-venv --make" in c.remedy for c in fails), fails
    assert any("transformers >= 5.10" in c.remedy for c in fails), fails


def test_preflight_names_a_bad_loop_python():
    cfg_obj = types.SimpleNamespace(loop_enabled=True, loop_min_saving=0.1,
                                    loop_python="/nope/python")
    pf = pfmod.Preflight()
    pfmod._check_loop(pf, cfg_obj)
    fails = pf.failures
    assert fails and any("loop.python names /nope/python" in c.detail
                         for c in fails), fails


def test_preflight_is_silent_when_the_block_is_off():
    cfg_obj = types.SimpleNamespace(loop_enabled=False, loop_min_saving=0.1,
                                    loop_python="")
    pf = pfmod.Preflight()
    pfmod._check_loop(pf, cfg_obj)
    assert not pf.checks


# ── the probe's shape, pinned at source level ────────────────────────────────

def test_the_probe_runs_out_of_process():
    """loopwise lives in its own venv, so the BUILD process never imports
    it: run_loop_probe resolves the interpreter and subprocesses; only the
    module's __main__ - which runs INSIDE that venv - imports loopwise."""
    from ms_moe_maker.loop import probe as loop_mod
    import ast
    import pathlib
    tree = ast.parse(pathlib.Path(loop_mod.__file__).read_text(encoding="utf-8"))
    # MODULE-LEVEL imports only: tree.body, not a full walk - the in-venv
    # entry's function-level imports are exactly what should stay there.
    top_imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            top_imports.update(a.name for a in node.names)
    assert not ({"torch", "transformers", "loopwise"} & top_imports), (
        f"heavy imports leaked to module level: {top_imports}")
    driver = inspect.getsource(loop_mod.run_loop_probe)
    assert "import loopwise" not in driver, (
        "the build process must never import loopwise - it belongs in the "
        "managed venv")
    assert "resolve_python" in driver and "subprocess.run" in driver
    entry = inspect.getsource(loop_mod._main)
    assert "from loopwise.probe import" in entry, (
        "the in-venv entry is where loopwise gets imported")
    assert "loop_probe.json" in entry and "loop_probe.md" in entry
    assert 'result["tool"]' in entry, "the report must record its tool versions"


def test_the_probe_never_changes_the_base():
    """probe-only means probe-only: no to_looped, no training entry, no
    save_pretrained of a new base. The measurement writes reports, nothing
    else - pinned at source level until the uptrain path exists.

    The scan looks for the IDENTIFIERS of those actions, not the word
    "uptrain": the entry honestly PRINTS that the uptrain path ships
    separately, and a word-scan that reads prose as code is how false
    alarms happen."""
    from ms_moe_maker.loop import probe as loop_mod
    src = inspect.getsource(loop_mod._main)
    for forbidden in ("to_looped", "save_pretrained", "uptrain_step",
                      "UptrainConfig"):
        assert forbidden not in src, (
            f"the probe entry contains {forbidden!r} - the probe must not "
            f"touch the base")


def test_the_builder_wires_the_stage():
    from ms_moe_maker.run import builder
    src = inspect.getsource(builder.run_pipeline)
    assert "stages.LOOP_PROBE" in src
    assert "loop_probe_is_done" in src
    assert "config.loop_enabled" in src


# ── the managed venv ─────────────────────────────────────────────────────────

class FakeRun:
    def __init__(self, versions):
        self._versions = versions
        self.calls = []

    def __call__(self, cmd):
        self.calls.append(list(cmd))
        joined = " ".join(cmd)
        for pkg, ver in self._versions.items():
            if f"m.version({pkg!r})" in joined:
                if not ver:
                    return types.SimpleNamespace(returncode=1, stdout="")
                return types.SimpleNamespace(returncode=0, stdout=ver + "\n")
        return types.SimpleNamespace(returncode=0, stdout="")


def test_the_python_layout_knows_windows(tmp_path):
    from ms_moe_maker.loop import venv as vmod
    assert vmod.python_exe(str(tmp_path), windows=True).replace(
        "\\", "/").endswith("Scripts/python.exe")
    assert vmod.python_exe(str(tmp_path), windows=False).endswith(
        os.path.join("bin", "python"))


def test_resolve_python_prefers_the_recipe_over_the_managed_venv(tmp_path):
    from ms_moe_maker.loop import venv as vmod
    good = tmp_path / "python"
    good.write_text("", encoding="utf-8")
    cfg_obj = types.SimpleNamespace(loop_python=str(good))
    assert vmod.resolve_python(cfg_obj) == str(good)
    cfg_bad = types.SimpleNamespace(loop_python="/nope/python")
    assert vmod.resolve_python(cfg_bad) == ""
    cfg_none = types.SimpleNamespace(loop_python="")
    assert vmod.resolve_python(cfg_none) == ""


def test_the_recorded_location_wins_over_the_default(tmp_path, monkeypatch):
    """--venv-dir is remembered: a person who keeps environments in one
    organised place sets it once and builds find the venv there - without a
    recipe edit. The recipe's loop.python still beats both."""
    from ms_moe_maker.loop import venv as vmod
    here = tmp_path / "kept"
    py = vmod.python_exe(str(here))
    os.makedirs(os.path.dirname(py), exist_ok=True)
    with open(py, "w", encoding="utf-8") as fh:
        fh.write("")
    rec_file = tmp_path / "loop-venv-dir"
    monkeypatch.setattr(vmod, "location_file", lambda: str(rec_file))
    vmod.record_dir(str(here))
    assert vmod.recorded_dir() == str(here)
    cfg_obj = types.SimpleNamespace(loop_python="")
    assert vmod.resolve_python(cfg_obj) == py
    # A stale record (python gone) degrades to the fallback, not a refusal.
    os.remove(py)
    assert vmod.resolve_python(cfg_obj) == ""
    # The recipe still beats the record.
    explicit = tmp_path / "explicit-python"
    explicit.write_text("", encoding="utf-8")
    assert vmod.resolve_python(
        types.SimpleNamespace(loop_python=str(explicit))) == str(explicit)


def test_the_verb_make_records_the_custom_location(tmp_path, monkeypatch,
                                                   capsys):
    from ms_moe_maker.loop import venv as vmod
    made = []
    recorded = []

    def fake_make(venv_dir=None):
        made.append(venv_dir)
        return {"dir": venv_dir,
                "versions": {"loopwise": "1.0", "ms-moe-maker": "2.0",
                             "accelerate": "3.0"}}

    monkeypatch.setattr(vmod, "make", fake_make)
    monkeypatch.setattr(vmod, "record_dir",
                        lambda p: recorded.append(p))
    here = str(tmp_path / "kept")
    assert main(["loop-venv", "--make", "--venv-dir", here]) == 0
    assert made == [here]
    assert recorded == [here], (
        "--make --venv-dir must REMEMBER the location, or builds cannot "
        "find it")
    assert "location remembered" in capsys.readouterr().out


def test_status_reads_versions_through_the_venv_python(tmp_path):
    from ms_moe_maker.loop import venv as vmod
    # Build the path the SAME way the module does - on Windows that is
    # Scripts/python.exe, not bin/python, and a test that hardcodes one
    # layout fails on the other box.
    py = vmod.python_exe(str(tmp_path))
    os.makedirs(os.path.dirname(py), exist_ok=True)
    with open(py, "w", encoding="utf-8") as fh:
        fh.write("")
    run = FakeRun({"loopwise": "0.1.2", "ms-moe-maker": "9.9.9",
                   "accelerate": "1.0.0"})
    info = vmod.status(str(tmp_path), run=run)
    assert info["exists"] is True
    assert info["versions"] == {"loopwise": "0.1.2",
                                "ms-moe-maker": "9.9.9",
                                "accelerate": "1.0.0"}
    assert len(run.calls) == 3, (
        "the check must cover what the probe NEEDS - accelerate included, "
        "because transformers 5.x refuses device_map without it")


def test_make_runs_the_three_commands(tmp_path):
    from ms_moe_maker.loop import venv as vmod
    calls = []

    def fake_run(cmd):
        calls.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout="")

    vmod.make(str(tmp_path), run=fake_run)
    import sys
    assert calls[0] == [sys.executable, "-m", "venv", str(tmp_path)]
    py = vmod.python_exe(str(tmp_path))
    assert calls[1] == [py, "-m", "pip", "install", "loopwise",
                        "ms-moe-maker", "accelerate", "datasets"]


# ── the verb ─────────────────────────────────────────────────────────────────

def test_the_verb_checks_and_names_the_fix(tmp_path, capsys, monkeypatch):
    """On a box with no managed venv the check refuses with the one
    command that fixes it - never creates anything behind the build's
    back."""
    from ms_moe_maker.loop import venv as vmod
    monkeypatch.setattr(vmod, "default_venv_dir",
                        lambda: str(tmp_path / "no-such-venv"))
    assert main(["loop-venv"]) == 2
    out = capsys.readouterr().out
    assert "the loop probe needs loopwise" in out and "loop-venv --make" in out


def test_the_verb_make_delegates(tmp_path, monkeypatch, capsys):
    from ms_moe_maker.loop import venv as vmod
    made = []

    def fake_make(dir_=None):
        made.append(True)
        return {"dir": str(tmp_path / "v"),
                "versions": {"loopwise": "1.0", "ms-moe-maker": "2.0"}}

    monkeypatch.setattr(vmod, "make", fake_make)
    assert main(["loop-venv", "--make"]) == 0
    assert made, "the verb must delegate creation, not reimplement it"
    assert "loopwise: 1.0" in capsys.readouterr().out


def test_loop_venv_is_a_published_command():
    from ms_moe_maker.box import describe
    assert "loop-venv" in describe.COMMANDS


def test_the_loop_apply_stage_has_a_vocabulary_and_an_artifact():
    assert st.LOOP_APPLY in st.LABELS
    assert st.ARTIFACTS[st.LOOP_APPLY] == "looped_base"


def test_the_plan_puts_apply_before_abliterate():
    """The adapter REPLACES the base, so the decensor must run on the
    unrolled result - apply first, abliterate grades what it is given."""
    rows = st.plan(["a", "b"], abliterate=True, loop=True,
                   loop_apply=True)
    ids = [sid for sid, _ in rows]
    assert ids.index(st.LOOP_APPLY) < ids.index(st.ABLITERATE_BASE) \
        < ids.index(st.LOOP_PROBE) < ids.index(st.DATA_CORPUS), ids


def test_the_adapter_knob_resolves():
    pc = cfg.build_config(_rec(loop={"adapter": "gdm/x", "probe": False}),
                          dryrun=False)
    assert pc.loop_adapter == "gdm/x"
    assert pc.loop_probe is False
    assert cfg.build_config(_rec(loop=True),
                            dryrun=False).loop_probe is True


def test_an_adapter_without_probe_or_probe_without_adapter():
    errs, _ = R.validate(_rec(loop={"probe": False}))
    assert any("neither the probe nor an adapter" in e for e in errs), errs
    assert not R.validate(_rec(loop={"adapter": "gdm/x", "probe": False}))[0]


def test_the_apply_runs_out_of_process_and_refuses_approximation():
    """Same quarantine as the probe: the build process never imports
    loopwise; only the in-venv entry does. And the export refuses to drop
    a trained injection - exactness is not approximated."""
    from ms_moe_maker.loop import apply as apply_mod
    driver = inspect.getsource(apply_mod.run_loop_apply)
    assert "import loopwise" not in driver
    assert "resolve_python" in driver and "subprocess.run" in driver
    entry = inspect.getsource(apply_mod._main)
    assert "from loopwise import LoopedModel" in entry
    assert "save_unrolled" in entry
    assert 'injection_policy="error"' in entry, (
        "the unroll must refuse a dropped injection, not write a lookalike")
    assert "loop_apply.json" in entry, (
        "the sidecar that names the ADAPTER is the presence check's fact")


def test_the_apply_presence_rule_demands_the_matching_adapter(tmp_path):
    import json as _json

    from ms_moe_maker.loop import apply as apply_mod
    cfg_obj = types.SimpleNamespace(
        output_root=str(tmp_path), loop_adapter="gdm/x")
    assert apply_mod.loop_apply_is_done(cfg_obj) is False
    d = tmp_path / "looped_base"
    d.mkdir()
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"w")
    assert apply_mod.loop_apply_is_done(cfg_obj) is False, (
        "no sidecar - a half-written export must not skip")
    (d / "loop_apply.json").write_text(
        _json.dumps({"adapter": "other/adapter"}), encoding="utf-8")
    assert apply_mod.loop_apply_is_done(cfg_obj) is False, (
        "the on-disk export belongs to a DIFFERENT adapter")
    # The sidecar names the ADAPTER; the source base may be identical for
    # two adapters, which is exactly why loopwise's own unroll info (which
    # records the base id) can never be the check.
    (d / "loop_apply.json").write_text(
        _json.dumps({"adapter": "gdm/x",
                     "source_base": "Qwen/Qwen2.5-0.5B"}), encoding="utf-8")
    assert apply_mod.loop_apply_is_done(cfg_obj) is True


def test_the_builder_discards_before_the_unroll():
    """The kill window, closed: the discard runs BEFORE the unroll, so a
    kill at any point leaves either no sidecar (the unroll re-runs) or a
    clean rebuild - never apply-marked-done with old specialists on disk,
    which is how a build stitches a mix of two bases."""
    from ms_moe_maker.run import builder
    src = inspect.getsource(builder.run_pipeline)
    assert "_discard_downstream_of_the_base" in src
    assert src.index("_discard_downstream_of_the_base(config)") < \
        src.index("apply_mod.run_loop_apply(config)"), (
        "the discard must precede the unroll - after it, a kill between "
        "the sidecar write and the discard stitches a mix")
    assert "no longer names an adapter" in src, (
        "removing loop.adapter from the recipe must discard the artifacts "
        "derived from the looped base, or the plain base reuses them")
    helper = inspect.getsource(builder._discard_downstream_of_the_base)
    for needle in ("abliterate_dir", "gguf_path_for", "loop_probe.json",
                   "EVAL_REPORT_NAME", "_specialist_dir"):
        assert needle in helper, f"the discard misses {needle}"


def test_the_builder_repoints_the_base_after_apply():
    from ms_moe_maker.run import builder
    src = inspect.getsource(builder.run_pipeline)
    assert "stages.LOOP_APPLY" in src
    assert "loop_apply_is_done" in src
    assert "config = _dc.replace(config, base=base_dir)" in src, (
        "the applied base must repoint the build, like abliterate does")


def test_preflight_demands_the_venv_for_apply_too():
    cfg_obj = types.SimpleNamespace(loop_enabled=True, loop_min_saving=0.1,
                                    loop_python="", loop_probe=False,
                                    loop_adapter="gdm/x")
    pf = pfmod.Preflight()
    pfmod._check_loop(pf, cfg_obj)
    assert pf.failures and any("no loopwise environment" in c.detail
                               for c in pf.failures)


def test_the_loop_python_knob_resolves():
    pc = cfg.build_config(_rec(loop={"python": "/x/y/python"}), dryrun=False)
    assert pc.loop_python == "/x/y/python"
    assert cfg.build_config(_rec(loop=True),
                            dryrun=False).loop_python == ""
