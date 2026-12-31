"""loop-train - the uptrain driver, as far as a loopwise-free box can pin it.

The driver itself never imports loopwise or torch: the training runs in the
loop venv against the CLONED loopwise repo's script, so everything here is
either a pure function (the command builder, the curve translator, the
fresh-vs-resume rule) or a source guard on the refusal paths - the same
shape test_loop.py keeps for the probe.
"""
from __future__ import annotations

import inspect
import json
import os
import types

from ms_moe_maker.__main__ import COMMAND_HANDLERS, main
from ms_moe_maker.box import describe
from ms_moe_maker.loop import train as tmod


RECIPE = ("schema_version: 1\nname: t\nsize: 0.5B\n"
          "experts:\n"
          "  - name: a\n    source: {kind: hf, repo: o/d}\n"
          "  - name: b\n    source: {kind: hf, repo: o/e}\n")


# ── the verb ─────────────────────────────────────────────────────────────────

def test_loop_train_is_a_published_command():
    assert "loop-train" in describe.COMMANDS
    assert "loop-train" in COMMAND_HANDLERS, (
        "a published verb with no handler is a dead menu entry")


def test_the_verb_returns_two_when_the_driver_refuses(tmp_path, monkeypatch,
                                                      capsys):
    """An empty sidecar is the driver's refusal (it printed the remedy);
    the verb must translate that into exit 2 - the 'names the fix'
    contract, not a silent success."""
    recipe = tmp_path / "r.yaml"
    recipe.write_text(RECIPE, encoding="utf-8")
    monkeypatch.setattr(tmod, "run_loop_train",
                        lambda *a, **kw: {})
    assert main(["loop-train", str(recipe)]) == 2


# ── the command is the contract ──────────────────────────────────────────────

def test_the_command_pins_the_published_recipe():
    cmd = tmod.build_command(
        "py", "/clone/scripts/uptrain.py", "Qwen/Qwen2.5-0.5B",
        {"prelude": 6, "coda": 12, "core_layers": 2, "iters": 3},
        "/out", 2000, 2e-4, 42)
    assert cmd[0:5] == ["py", "-m", "accelerate", "launch",
                        "/clone/scripts/uptrain.py"]
    # The published loopwise recipe, verbatim - the numbers every measured
    # result in loopwise's README came from.
    for needle in (["--lora-r", "64"], ["--lora-init", "svd"],
                   ["--seq-len", "512"], ["--batch-size", "2"],
                   ["--grad-accum", "16"], ["--kd-weight", "1"],
                   ["--lm-weight", "0.1"], ["--hidden-kd", "trajectory"],
                   ["--hidden-weight", "1.0"], ["--bptt-k", "2"],
                   ["--core-init", "average"], ["--save-every", "200"],
                   ["--output", "/out"]):
        assert needle == cmd[cmd.index(needle[0]):cmd.index(needle[0]) + 2], (
            f"{needle} must sit next to its value in {cmd}")
    for flag in ("--grad-ckpt", "--resume"):
        assert flag in cmd, f"{flag} is part of the published recipe"


def test_the_injection_contract_is_none_always():
    """THE constraint the apply stage depends on: only injection none
    unrolls EXACTLY, and loop.apply refuses every other kind
    (injection_policy='error'). The driver must never offer to train an
    adapter the pipeline cannot consume."""
    src = inspect.getsource(tmod.build_command)
    assert '"--injection", "none"' in src, (
        "the driver must pass --injection none, unconditionally")
    cmd = tmod.build_command("py", "s", "b", {"prelude": 1, "coda": 1,
                                              "core_layers": 1, "iters": 1},
                             "o", 10, 1e-4, 0)
    assert cmd[cmd.index("--injection") + 1] == "none"


# ── the probe plan ───────────────────────────────────────────────────────────

def test_the_probe_plan_is_the_training_config(tmp_path):
    (tmp_path / "loop_probe.json").write_text(json.dumps({
        "best": {"prelude": 6, "coda": 12, "core_layers": 2, "iters": 3},
        "verdict": "worth it"}), encoding="utf-8")
    assert tmod.read_probe_plan(str(tmp_path)) == {
        "prelude": 6, "coda": 12, "core_layers": 2, "iters": 3}


def test_no_probe_is_none_not_a_guess(tmp_path):
    assert tmod.read_probe_plan(str(tmp_path)) is None
    (tmp_path / "loop_probe.json").write_text("{broken", encoding="utf-8")
    assert tmod.read_probe_plan(str(tmp_path)) is None, (
        "a torn probe file must not read as a config")


# ── the curve translation ────────────────────────────────────────────────────

def test_the_train_log_translates_into_a_curve(tmp_path):
    from ms_moe_maker.train.curves import CURVE_NAME, read_curves

    train_log = tmp_path / "train_log.jsonl"
    train_log.write_text(
        json.dumps({"loss": 3.0, "kd": 2.0, "lm": 1.0, "step": 0,
                    "lr": 2e-4, "elapsed": 1.0}) + "\n"
        + json.dumps({"loss": 2.5, "step": 10, "lr": 1e-4}) + "\n"
        + "torn line\n", encoding="utf-8")
    curve = tmp_path / CURVE_NAME
    n = tmod.translate_train_log(str(train_log), str(curve))
    assert n == 2
    entries = read_curves(str(curve))
    assert [e["step"] for e in entries] == [0, 10]
    assert [e["loss"] for e in entries] == [3.0, 2.5]
    assert [e["lr"] for e in entries] == [2e-4, 1e-4], (
        "the curve keeps step/loss/lr - the three the renderer draws - and "
        "drops the distillation components")


def test_a_fresh_run_truncates_a_resume_keeps(tmp_path):
    assert tmod.fresh_run(str(tmp_path)) is True, (
        "no checkpoint = fresh training = fresh curve")
    (tmp_path / "ckpt.pt").write_text("x", encoding="utf-8")
    assert tmod.fresh_run(str(tmp_path)) is False, (
        "ckpt.pt = resume = the curve keeps the interrupted history")


# ── the clone doorman ────────────────────────────────────────────────────────

def test_the_clone_skips_when_the_script_is_there(tmp_path):
    (tmp_path / "scripts").mkdir(parents=True)
    (tmp_path / "scripts" / "uptrain.py").write_text("", encoding="utf-8")
    calls = []

    def fake_run(cmd):
        calls.append(list(cmd))
        return types.SimpleNamespace(returncode=0)

    tmod.ensure_clone(str(tmp_path), run=fake_run)
    assert calls == [], "the clone is once - a present script must skip it"


def test_the_clone_runs_git_when_the_script_is_missing(tmp_path):
    calls = []

    def fake_run(cmd):
        calls.append(list(cmd))
        if cmd[0] == "git" and cmd[1] == "clone":
            (tmp_path / "scripts").mkdir(parents=True)
            (tmp_path / "scripts" / "uptrain.py").write_text("",
                                                             encoding="utf-8")
        return types.SimpleNamespace(returncode=0)

    tmod.ensure_clone(str(tmp_path), repo="me/loopwise", branch="v0.1.4",
                      run=fake_run)
    assert calls[0] == ["git", "clone", "--depth", "1", "--branch", "v0.1.4",
                        "https://github.com/me/loopwise", str(tmp_path)], (
        "the clone is the llama-cpp shape: depth 1, pinned branch when "
        "given, https URL from the repo name")


# ── the refusals, at source level and behaviourally ──────────────────────────

def test_the_driver_refuses_without_a_venv(tmp_path, monkeypatch, capsys):
    recipe = tmp_path / "r.yaml"
    recipe.write_text(RECIPE, encoding="utf-8")
    from ms_moe_maker.loop import venv as vmod
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(vmod, "resolve_python", lambda cfg: "")
    assert tmod.run_loop_train(str(recipe)) == {}
    err = capsys.readouterr().err
    assert "loop-venv --make" in err, (
        "no interpreter must refuse with the one command that fixes it")


def test_the_driver_refuses_without_datasets(tmp_path, monkeypatch, capsys):
    recipe = tmp_path / "r.yaml"
    recipe.write_text(RECIPE, encoding="utf-8")
    fake_py = tmp_path / "fake-python"
    fake_py.write_text("", encoding="utf-8")
    from ms_moe_maker.loop import venv as vmod
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(vmod, "resolve_python", lambda cfg: str(fake_py))
    monkeypatch.setattr(tmod.subprocess, "run",
                        lambda cmd, check=False, **kw:
                        types.SimpleNamespace(returncode=1))
    assert tmod.run_loop_train(str(recipe)) == {}
    err = capsys.readouterr().err
    assert "pip install datasets" in err, (
        "uptrain.py streams data through datasets; the refusal must name "
        "the exact pip line for the old venv")


def test_the_driver_refuses_without_a_probe(tmp_path, monkeypatch, capsys):
    recipe = tmp_path / "r.yaml"
    recipe.write_text(RECIPE, encoding="utf-8")
    fake_py = tmp_path / "fake-python"
    fake_py.write_text("", encoding="utf-8")
    from ms_moe_maker.loop import venv as vmod
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(vmod, "resolve_python", lambda cfg: str(fake_py))
    monkeypatch.setattr(tmod.subprocess, "run",
                        lambda cmd, check=False, **kw:
                        types.SimpleNamespace(returncode=0))
    assert tmod.run_loop_train(str(recipe)) == {}
    err = capsys.readouterr().err
    assert "loop_probe.json" in err and "loop: enabled" in err, (
        "no probe must refuse with the build-first remedy - sweeps are "
        "explicit overrides, not silent defaults")


def test_the_sidecar_records_who_trained_what():
    src = inspect.getsource(tmod.run_loop_train)
    for needle in ("clone_commit", "unroll_contract", "clone_dir",
                   "curve_rows", "SIDECAR"):
        assert needle in src, f"the sidecar must record {needle}"


def test_the_curves_verb_draws_the_loop_too():
    from ms_moe_maker.cli.curves import _cmd_curves
    src = inspect.getsource(_cmd_curves)
    assert "ADAPTER_DIR" in src
    assert 'render_curve(entries, "loop"' in src, (
        "a trained loop's curve must draw beside the router's - the verb "
        "answers 'did IT converge' for every training in the build")
