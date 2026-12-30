"""The managed llama.cpp build - `ms-moe-maker llama-cpp`.

The doorman, shaped like loop-venv: check both binaries, remember where the
build lives, clone + build only on --make. The repo/branch flags are the
fork door (the NVIDIA fork's Dory2/loop work lives on nemotron-academia).
"""
from __future__ import annotations

import os
import types

from ms_moe_maker.__main__ import main
from ms_moe_maker import llama_cpp as lmod


def _built(tmp_path, cli_layout="build"):
    lmod_default = tmp_path / "llama.cpp"
    lmod_default.mkdir(parents=True)
    (lmod_default / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    if cli_layout == "build":
        os.makedirs(lmod_default / "build" / "bin", exist_ok=True)
        (lmod_default / "build" / "bin" / "llama-cli").write_text(
            "", encoding="utf-8")
    elif cli_layout == "bin":
        os.makedirs(lmod_default / "bin", exist_ok=True)
        (lmod_default / "bin" / "llama-cli").write_text("", encoding="utf-8")
    return lmod_default


def test_status_sees_both_binaries_in_both_layouts(tmp_path):
    d = _built(tmp_path, "build")
    info = lmod.status(str(d))
    assert info["converter"] is True and info["llama_cli"] is True
    d2 = _built(tmp_path / "b", "bin")
    info2 = lmod.status(str(d2))
    assert info2["converter"] is True and info2["llama_cli"] is True
    info3 = lmod.status(str(tmp_path / "empty"))
    assert info3["converter"] is False and info3["llama_cli"] is False


def test_the_recorded_location_wins_and_is_remembered(tmp_path, monkeypatch):
    here = _built(tmp_path / "kept")
    rec_file = tmp_path / "llama-cpp-dir"
    monkeypatch.setattr(lmod, "location_file", lambda: str(rec_file))
    monkeypatch.setattr(lmod, "default_dir",
                        lambda: str(tmp_path / "never"))
    lmod.record_dir(str(here))
    assert lmod.recorded_dir() == str(here)
    assert lmod.resolve_dir() == str(here)
    # The recipe's own answer still wins over the record.
    cfg = types.SimpleNamespace(
        runtime=types.SimpleNamespace(llama_cpp=str(here)))
    assert lmod.resolve_dir(cfg) == str(here)
    # A stale record (converter gone) degrades instead of lying.
    os.remove(here / "convert_hf_to_gguf.py")
    assert lmod.resolve_dir() == ""


def test_make_runs_the_readme_commands(tmp_path):
    calls = []

    def fake_run(cmd):
        calls.append(list(cmd))
        return types.SimpleNamespace(returncode=0)

    lmod.make(str(tmp_path / "c"), repo="shan18/llama.cpp",
              branch="nemotron-academia", run=fake_run)
    assert calls[0] == ["git", "clone", "--depth", "1", "--branch",
                        "nemotron-academia",
                        "https://github.com/shan18/llama.cpp",
                        str(tmp_path / "c")]
    assert calls[1] == ["cmake", "-S", str(tmp_path / "c"),
                        "-B", str(tmp_path / "c" / "build"),
                        "-DGGML_CUDA=ON"]
    assert calls[2] == ["cmake", "--build", str(tmp_path / "c" / "build"),
                        "--config", "Release", "-j"]
    # --cpu drops the CUDA flag.
    calls.clear()
    lmod.make(str(tmp_path / "d"), cpu=True, run=fake_run)
    assert "-DGGML_CUDA=ON" not in calls[1]


def test_make_skips_the_clone_when_the_repo_is_there(tmp_path):
    """A retry after a half-finished build must not die on `git clone`
    into a non-empty directory - the repo already paid for stays paid."""
    calls = []
    d = tmp_path / "c"
    d.mkdir()
    (d / "CMakeLists.txt").write_text("", encoding="utf-8")

    def fake_run(cmd):
        calls.append(list(cmd))
        return types.SimpleNamespace(returncode=0)

    lmod.make(str(d), run=fake_run)
    assert not any("clone" in c for c in calls), (
        "the clone must be skipped when CMakeLists.txt already exists")
    assert calls[0][:2] == ["cmake", "-S"]


def test_the_verb_checks_and_names_the_fix(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lmod, "default_dir",
                        lambda: str(tmp_path / "never"))
    monkeypatch.setattr(lmod, "location_file",
                        lambda: str(tmp_path / "no-record"))
    assert main(["llama-cpp"]) == 2
    out = capsys.readouterr().out
    assert "llama-cpp --make" in out
    assert "UNPROVEN" in out


def test_the_verb_make_delegates_and_records(tmp_path, monkeypatch, capsys):
    made = []
    recorded = []

    def fake_make(dir_=None, repo="", branch="", cpu=False, run=None):
        made.append((dir_, repo, branch, cpu))
        return {"dir": dir_, "converter": True, "llama_cli": True}

    monkeypatch.setattr(lmod, "make", fake_make)
    monkeypatch.setattr(lmod, "record_dir", lambda p: recorded.append(p))
    here = str(tmp_path / "kept")
    assert main(["llama-cpp", "--make", "--dir", here, "--repo",
                 "shan18/llama.cpp", "--branch", "nemotron-academia"]) == 0
    assert made == [(here, "shan18/llama.cpp", "nemotron-academia", False)]
    assert recorded == [here], (
        "--make --dir must REMEMBER the location, or the export cannot "
        "find it")
    assert "location remembered" in capsys.readouterr().out


def test_the_resolve_ladder_knows_the_recorded_build():
    """The export's ladder is recipe > recorded build > env > search; the
    recorded rung is pinned at source level so it cannot silently vanish."""
    import inspect

    from ms_moe_maker.config import pipeline as cfg_mod
    src = inspect.getsource(cfg_mod._resolve_llama_cpp)
    assert "recorded_dir" in src and "converter_in" in src


def test_the_preflight_remedy_names_the_verb():
    import inspect

    from ms_moe_maker.run import preflight as pfmod
    src = inspect.getsource(pfmod._check_exporter)
    assert "llama-cpp --make" in src, (
        "the half-built warning must name the one command that fixes it")


def test_llama_cpp_is_a_published_command():
    from ms_moe_maker.box import describe
    assert "llama-cpp" in describe.COMMANDS
