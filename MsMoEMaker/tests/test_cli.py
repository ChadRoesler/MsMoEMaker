"""Tests for the ms-moe-maker CLI — build / smoke / eval / validate / describe.

After the builder became the default, the old CLI tests (which expected a
fraunkenstein_universal.py pipeline and the --json / --python flags) are
obsolete.  This file covers the *current* behaviour.
"""
import json
import shutil
from pathlib import Path

import pytest

from ms_moe_maker.__main__ import main, DESCRIBE

EXAMPLE = Path(__file__).resolve().parent.parent / "recipe.example.yaml"


@pytest.fixture
def lonely_recipe(tmp_path, monkeypatch):
    """A recipe in a directory with no pipeline anywhere above it."""
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "recipe.yaml"
    shutil.copy(EXAMPLE, target)
    return target


# -- describe ----------------------------------------------------------------

def test_describe_needs_nothing():
    """Zero-side-effects, no pipeline, no GPU."""
    assert main(["describe"]) == 0


def test_describe_via_flag_short_circuits_before_argparse():
    """It has to answer on a half-installed tool, so nothing may run first."""
    assert main(["--describe"]) == 0


def test_describe_has_known_keys():
    d = DESCRIBE
    for key in ("name", "version", "kinds", "gates", "templates", "tiers", "commands"):
        assert key in d, f"missing key {key}"


# -- validate ----------------------------------------------------------------

def test_validate_works_with_no_pipeline_in_sight(lonely_recipe):
    """The laptop promise — validate on a laptop with no GPU."""
    code = main(["validate", str(lonely_recipe)])
    assert code == 0, "a structurally valid recipe must validate on its own"


def test_validate_invalid_recipe_returns_nonzero(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("experts: [unclosed\n", encoding="utf-8")
    assert main(["validate", str(bad)]) != 0


# -- build -------------------------------------------------------------------

def test_plan_succeeds_without_pipeline(lonely_recipe):
    """--plan resolves and reports; it needs no pipeline and no torch."""
    code = main(["build", str(lonely_recipe), "--plan"])
    assert code == 0


def test_build_requires_torch_in_live_mode(lonely_recipe):
    """A real build without torch fails, and reports the failure.

    --dryrun is a CHEAP build, not a skipped one, so it fails here too. That
    distinction is the entire reason --plan exists: the old --dryrun returned 0
    without running anything, which made "the smallest rung works" and "nothing
    was attempted" indistinguishable.

    Asserts non-zero rather than a specific code, because on the legacy
    --pipeline path the code is the forked child's and is not ours to promise.
    """
    assert main(["build", str(lonely_recipe)]) != 0
    assert main(["build", str(lonely_recipe), "--dryrun"]) != 0


def test_missing_pipeline_flag_is_error(lonely_recipe):
    """An explicit --pipeline that does not exist is an error."""
    with pytest.raises(SystemExit):
        main(["build", str(lonely_recipe), "--pipeline", "/nope/nope.py"])


# -- runner tests that still apply -------------------------------------------
# These test Runner internals directly; the CLI wrapper changed but the
# underlying Runner class is unchanged.

def test_python_defaults_to_our_own_interpreter(lonely_recipe, tmp_path):
    import sys
    from ms_moe_maker.run.runner import Runner
    from ms_moe_maker.config.levers import Translation
    from ms_moe_maker.run.events import Events
    from tests.test_runner import FakeRecipe

    r = Runner(FakeRecipe(["python"]), tmp_path / "p.py", Translation(),
               Events(enabled=False))
    assert r.python == sys.executable


def test_an_explicit_interpreter_is_used_instead(tmp_path):
    from ms_moe_maker.run.runner import Runner
    from ms_moe_maker.config.levers import Translation
    from ms_moe_maker.run.events import Events
    from tests.test_runner import FakeRecipe

    r = Runner(FakeRecipe(["python"]), tmp_path / "p.py", Translation(),
               Events(enabled=False), python="/opt/train/bin/python")
    assert r.python == "/opt/train/bin/python"


def test_a_missing_module_in_the_child_is_reported_as_an_env_answer(
        tmp_path, capsys):
    from ms_moe_maker.run.runner import Runner
    from ms_moe_maker.config.levers import Translation
    from ms_moe_maker.run.events import Events
    from tests.test_runner import FakeRecipe

    script = tmp_path / "pipeline.py"
    # The module name must be one NO environment has: this same test used
    # `import torch`, which reads as a missing-module answer on CI's base
    # env and as a clean exit 0 in any venv that happens to carry torch.
    script.write_text(
        "import this_module_cannot_exist_anywhere_12345\n", encoding="utf-8")
    r = Runner(FakeRecipe(["python"]), script, Translation(),
               Events(enabled=False), cwd=tmp_path)
    assert r.run() == 1


# -- the override ladder ------------------------------------------------------

class TestCliOverrides:
    """CLI flag > recipe > env, with --env-wins as the deliberate flip of the
    bottom two. The recipe is a document you hand to someone else, so it must
    win over what happens to be exported on this box; a flag is a person at
    the keyboard making a choice for THIS run, so it beats both."""

    @staticmethod
    def _rec(**extra):
        from ms_moe_maker.config import recipe as R
        body = {"schema_version": 1, "name": "t", "size": "0.5B",
                "budget": {"target_steps": 150},
                "experts": [{"name": "a", "source": {"kind": "hf", "repo": "o/d"}},
                            {"name": "b", "source": {"kind": "hf", "repo": "o/e"}}]}
        body.update(extra)
        rec, _ = R.parse(body)
        return rec

    @staticmethod
    def _args(**kw):
        import types
        base = dict(target_steps=0, load_in_4bit=None, env_wins=False)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def _apply(self, rec, **kw):
        from ms_moe_maker.cli.build import _apply_cli_overrides
        _apply_cli_overrides(rec, self._args(**kw), print)

    def test_a_cli_target_steps_wins_over_the_recipe(self):
        rec = self._rec()
        self._apply(rec, target_steps=777)
        assert rec.budget.target_steps == 777

    def test_the_recipe_wins_by_default_even_with_an_export(self, monkeypatch):
        monkeypatch.setenv("MSMOE_TARGET_STEPS", "999")
        rec = self._rec()
        self._apply(rec)
        assert rec.budget.target_steps == 150, (
            "an ambient export silently rebuilt the recipe at different "
            "settings - the recipe must win unless --env-wins says otherwise")

    def test_env_wins_folds_the_export_into_the_recipe(self, monkeypatch):
        monkeypatch.setenv("MSMOE_TARGET_STEPS", "999")
        rec = self._rec()
        self._apply(rec, env_wins=True)
        assert rec.budget.target_steps == 999

    def test_a_cli_flag_still_beats_env_wins(self, monkeypatch):
        monkeypatch.setenv("MSMOE_TARGET_STEPS", "999")
        rec = self._rec()
        self._apply(rec, env_wins=True, target_steps=1)
        assert rec.budget.target_steps == 1

    def test_load_in_4bit_cli_flags_set_the_recipe(self):
        rec = self._rec()
        self._apply(rec, load_in_4bit=True)
        assert rec.runtime.load_in_4bit is True
        rec2 = self._rec()
        self._apply(rec2, load_in_4bit=False)
        assert rec2.runtime.load_in_4bit is False

    def test_a_nonsense_target_steps_is_named_not_applied(self, capsys):
        rec = self._rec()
        self._apply(rec, target_steps=-5)
        assert rec.budget.target_steps == 150
        assert "must be >= 1" in capsys.readouterr().out

    def test_env_wins_folds_the_whole_legacy_family(self, monkeypatch):
        """The three historical env-first knobs now obey the same ladder as
        the rest: the recipe wins unless --env-wins folds the export in."""
        monkeypatch.setenv("MSMOE_AGENT_SAMPLES", "4242")
        monkeypatch.setenv("MSMOE_DENSE_LAYERS", "0,1")
        monkeypatch.setenv("MSMOE_SMOKE_TIMEOUT", "77")
        rec = self._rec()
        self._apply(rec, env_wins=True)
        assert rec.corpus.synth_samples == 4242
        assert rec.moe.dense_layers == [0, 1]
        assert rec.smoke.timeout == 77


def test_a_build_of_a_broken_recipe_closes_the_json_stream(
        tmp_path, monkeypatch, capsys):
    """_load_recipe refuses invalid recipes by returning rec=None, but under
    --json the build printed the error prose onto the EVENT stream and never
    emitted a terminal event - a consumer parsing stdout met plain text and
    no `done`. Refusals go through the same channels as every other one."""
    monkeypatch.chdir(tmp_path)
    recipe = tmp_path / "broken.yaml"
    recipe.write_text(
        "schema_version: 1\nname: t\nsize: 0.5B\n"
        "moe: {experts_per_tok: 1}\n"
        "experts:\n"
        "  - name: a\n    source: {kind: hf, repo: o/d}\n"
        "  - name: b\n    source: {kind: hf, repo: o/e}\n",
        encoding="utf-8")
    rc = main(["build", "broken.yaml", "--json"])
    out = capsys.readouterr().out
    assert rc == 1
    lines = [l for l in out.splitlines() if l.strip()]
    assert lines, "no events at all - the failure was invisible to the stream"
    events = [json.loads(l)["event"] for l in lines]
    assert events[-1] == "done"
    assert any(k == "error" for k in events), events


def test_a_custom_smoke_script_leaves_the_same_proof_as_the_builtin(
        tmp_path, monkeypatch):
    """export_is_done() reads .smokepass.txt; the smoke verb's custom-script
    path returned a verdict without writing it, so every resume re-ran the
    proof. Same marker, same content as export's custom path."""
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "my_smoke.py"
    script.write_text("import sys; print('ok')\n", encoding="utf-8")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "schema_version: 1\nname: t\nsize: 0.5B\n"
        "experts:\n"
        "  - name: a\n    source: {kind: hf, repo: o/d}\n"
        "  - name: b\n    source: {kind: hf, repo: o/e}\n"
        "smoke:\n  script: my_smoke.py\n",
        encoding="utf-8")
    out = tmp_path / "msmoe_run_0.5B"
    out.mkdir(parents=True)
    gguf = out / "msmoe-0.5B-f16.gguf"
    gguf.write_bytes(b"x")
    assert main(["smoke", "recipe.yaml"]) == 0
    marker = out / "msmoe-0.5B-f16.gguf.smokepass.txt"
    assert marker.is_file(), (
        "a custom smoke that passed left no proof - export_is_done() cannot "
        "see it and every resume re-runs the script")
    assert "custom script" in marker.read_text(encoding="utf-8")


# -- --json on EVERY verb ------------------------------------------------------

class TestJsonStreamsOnEveryVerb:
    """--json is a two-channel contract on every verb now, not just build and
    validate: stdout parses as JSON lines and always terminates with `done`,
    so a consumer never meets prose where it parses events."""

    @staticmethod
    def _kinds(out):
        lines = [l for l in out.splitlines() if l.strip()]
        assert lines, "no events at all - the failure was invisible"
        return [json.loads(l)["event"] for l in lines]

    def test_eval_plan_streams(self, lonely_recipe, capsys):
        rc = main(["eval", str(lonely_recipe), "--plan", "--json"])
        kinds = self._kinds(capsys.readouterr().out)
        assert rc == 0
        assert kinds[-1] == "done"

    def test_a_crashing_eval_exits_as_a_crash_not_a_finding(
            self, lonely_recipe, monkeypatch, capsys):
        """Exit 2 is DEAD EXPERTS - a finding that comes WITH a report on
        disk. A crash wrote no report, and returning 2 made the gauntlet
        script print 'DEAD EXPERTS' and carry on to the archive for a run
        that measured nothing."""
        import ms_moe_maker.eval as eval_pkg

        def boom(config, spec=None):
            raise RuntimeError("kaboom")

        monkeypatch.setattr(eval_pkg, "run_eval", boom)
        assert main(["eval", str(lonely_recipe)]) == 1
        assert "Eval FAILED" in capsys.readouterr().out

    def test_an_eval_that_cannot_run_exits_as_a_crash(
            self, lonely_recipe, monkeypatch, capsys):
        """'Could not run' means nothing was measured and no report exists -
        the same crash class, so the script stops instead of archiving a run
        whose numbers never happened."""
        import types

        import ms_moe_maker.eval as eval_pkg
        fake = types.SimpleNamespace(ok=False, message="no trained model")
        monkeypatch.setattr(eval_pkg, "run_eval",
                            lambda config, spec=None: fake)
        assert main(["eval", str(lonely_recipe)]) == 1
        assert "Eval could not run" in capsys.readouterr().out

    def test_smoke_dryrun_streams(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        recipe = tmp_path / "recipe.yaml"
        recipe.write_text(
            "schema_version: 1\nname: t\nsize: 0.5B\n"
            "experts:\n"
            "  - name: a\n    source: {kind: hf, repo: o/d}\n"
            "  - name: b\n    source: {kind: hf, repo: o/e}\n",
            encoding="utf-8")
        out = tmp_path / "msmoe_run_0.5B"
        out.mkdir(parents=True)
        (out / "m.gguf").write_bytes(b"x")
        rc = main(["smoke", "recipe.yaml", "--dryrun", "--json"])
        kinds = self._kinds(capsys.readouterr().out)
        assert rc == 0
        assert kinds[-1] == "done"

    def test_corpus_streams(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        recipe = tmp_path / "recipe.yaml"
        recipe.write_text(
            "schema_version: 1\nname: t\nsize: 0.5B\n"
            "experts:\n"
            "  - name: a\n    source: {kind: local, path: ./notes}\n"
            "  - name: b\n    source: {kind: local, path: ./notes}\n",
            encoding="utf-8")
        data = tmp_path / "msmoe_data"
        data.mkdir()
        rows = [json.dumps({"text": f"def f{i}(): return {i}", "repo": f"o/r{i}"})
                for i in range(80)]
        for name in ("a", "b"):
            (data / f"{name}_code.jsonl").write_text(
                "\n".join(rows) + "\n", encoding="utf-8")
        rc = main(["corpus", "recipe.yaml", "--json"])
        kinds = self._kinds(capsys.readouterr().out)
        assert rc == 0
        assert kinds[-1] == "done"
