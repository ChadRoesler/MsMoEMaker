"""The coiler - `ms-moe-maker coil`.

The ladder, the judge and the stop rules are pure and tested directly; the
loop itself runs through injected build/eval fakes that write a fake
eval_report.json, so no torch and no GPU is needed to prove the whole
screw turns the way the account says it did.
"""
from __future__ import annotations

import hashlib
import json

import yaml

from ms_moe_maker.__main__ import main
from ms_moe_maker.coil import decide, judge, next_nudge, run_coil


def _recipe(tmp_path):
    path = tmp_path / "recipe.yaml"
    path.write_text(json.dumps({
        "schema_version": 1, "name": "t", "size": "0.5B",
        "experts": [{"name": "a", "source": {"kind": "local", "path": "./n"}},
                    {"name": "b", "source": {"kind": "local", "path": "./n"}}],
    }), encoding="utf-8")
    return path


def _report(enrichment, dead=(), ece=0.1):
    return {"routing": {"mean_enrichment": enrichment,
                        "calibration": {"ece": ece}},
            "dead_experts": list(dead)}


def _fakes(tmp_path, enrichments):
    """A build that always succeeds and an eval that hands back the next
    fake report through the real eval_report.json path."""
    run_dir = tmp_path / "msmoe_run_0.5B"
    run_dir.mkdir(parents=True, exist_ok=True)
    seen = []

    def build(recipe_path):
        return 0

    def evaluate(recipe_path):
        e = enrichments[min(len(seen), len(enrichments) - 1)]
        seen.append(e)
        (run_dir / "eval_report.json").write_text(
            json.dumps(_report(e)), encoding="utf-8")
        return 0

    return build, evaluate


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── the ladder ───────────────────────────────────────────────────────────────

def test_the_quality_ladder_walks_epochs_then_mix():
    out, why = next_nudge({"router": {"epochs": 2.0}}, "quality", 1.3)
    assert out["router"]["epochs"] == 3.0
    assert "retrains: router only" in why
    out, why = next_nudge({"router": {"epochs": 6.0}}, "quality", 1.3)
    assert out["corpus"]["router_mix_total"] == 32000
    out, why = next_nudge({"router": {"epochs": 6.0},
                           "corpus": {"router_mix_total": 64000}},
                          "quality", 1.3)
    assert out is None and "exhausted" in why


def test_the_size_ladder_walks_the_width_rungs():
    out, why = next_nudge({}, "size", 0.5)
    assert out["moe"]["expert_ffn_width"] == 0.5
    assert "re-projected, not retrained" in why
    out, _ = next_nudge({"moe": {"expert_ffn_width": 0.5}}, "size", 0.5)
    assert out["moe"]["expert_ffn_width"] == 0.25
    out, _ = next_nudge({"moe": {"expert_ffn_width": 0.25}}, "size", 0.5)
    assert out["moe"]["expert_ffn_width"] == 0.125
    out, why = next_nudge({"moe": {"expert_ffn_width": 0.125}}, "size", 0.5)
    assert out is None and "floor" in why


def test_a_nudge_is_a_new_document_not_an_edit():
    recipe = {"router": {"epochs": 2.0}}
    out, _ = next_nudge(recipe, "quality", 1.3)
    assert recipe == {"router": {"epochs": 2.0}}, (
        "the source dict must never be touched - a coil recipe is a new file")


# ── the stop rules ───────────────────────────────────────────────────────────

def test_quality_stops_only_at_the_target():
    assert decide(judge(_report(1.10)), "quality", 1.3, 1.2)[0] == "nudge"
    action, why = decide(judge(_report(1.35)), "quality", 1.3, 1.2)
    assert action == "stop" and ">= target" in why


def test_size_tightens_while_the_floor_holds():
    action, why = decide(judge(_report(1.5)), "size", 0.5, 1.2, width=1.0)
    assert action == "nudge" and "tighten one rung" in why
    action, why = decide(judge(_report(1.05)), "size", 0.5, 1.2, width=0.5)
    assert action == "stop" and "broke the floor" in why
    action, why = decide(judge(_report(1.3)), "size", 0.5, 1.2, width=0.5)
    assert action == "stop" and "target width" in why


def test_dead_and_unmeasured_stop_every_mode():
    action, why = decide(judge(_report(2.0, dead=["c"])), "quality", 1.3, 1.2)
    assert action == "stop" and "corpse" in why
    action, why = decide(judge(_report(None)), "size", 0.5, 1.2, width=1.0)
    assert action == "stop" and "not measured" in why


# ── the loop ─────────────────────────────────────────────────────────────────

def test_quality_coil_stops_when_the_target_holds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = _recipe(tmp_path)
    before = _sha(recipe)
    build, evaluate = _fakes(tmp_path, [1.10, 1.35])
    account = run_coil(str(recipe), mode="quality", target=1.3,
                       run_build=build, run_eval=evaluate)
    assert len(account["coils"]) == 2
    assert "target" in account["outcome"]
    coil2 = tmp_path / "coils" / "recipe.coil-2.yaml"
    assert coil2.is_file()
    assert yaml.safe_load(coil2.read_text(encoding="utf-8"))["router"][
        "epochs"] == 3.0
    assert json.loads((tmp_path / "coils" / "coil.json")
                      .read_text(encoding="utf-8"))["coils"][0]["next"] \
        == "router.epochs 2 -> 3 (retrains: router only - the knob stamp " \
           "pays for this)"
    assert _sha(recipe) == before, "the source recipe was edited"


def test_size_coil_stops_when_the_floor_breaks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = _recipe(tmp_path)
    build, evaluate = _fakes(tmp_path, [1.5, 1.4, 1.05])
    account = run_coil(str(recipe), mode="size", target=0.25, floor=1.2,
                       run_build=build, run_eval=evaluate)
    assert len(account["coils"]) == 3
    assert "broke the floor" in account["outcome"]
    assert yaml.safe_load((tmp_path / "coils" / "recipe.coil-2.yaml")
                          .read_text(encoding="utf-8"))["moe"][
        "expert_ffn_width"] == 0.5
    assert yaml.safe_load((tmp_path / "coils" / "recipe.coil-3.yaml")
                          .read_text(encoding="utf-8"))["moe"][
        "expert_ffn_width"] == 0.25
    assert not (tmp_path / "coils" / "recipe.coil-4.yaml").exists(), (
        "the floor broke at 0.25 - the loop must not tighten again")


def test_the_budget_ends_the_loop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = _recipe(tmp_path)
    build, evaluate = _fakes(tmp_path, [1.0])
    account = run_coil(str(recipe), mode="quality", target=1.3, max_coils=2,
                       run_build=build, run_eval=evaluate)
    assert account["outcome"] == "coil budget spent (2 coils)"


def test_the_account_carries_the_ice_cream_caveat(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = _recipe(tmp_path)
    build, evaluate = _fakes(tmp_path, [1.35])
    run_coil(str(recipe), mode="quality", target=1.3,
             run_build=build, run_eval=evaluate)
    acc = json.loads((tmp_path / "coils" / "coil.json")
                     .read_text(encoding="utf-8"))
    assert "own judge" in acc["caveat"]


def test_dryrun_prints_the_trajectory_and_writes_nothing(tmp_path, capsys):
    recipe = _recipe(tmp_path)
    run_coil(str(recipe), mode="quality", target=1.3, dryrun=True)
    out = capsys.readouterr().out
    assert "would nudge: router.epochs" in out
    assert not (tmp_path / "coils" / "coil.json").exists()
    assert not list((tmp_path / "coils").glob("*.yaml"))


# ── the verb ─────────────────────────────────────────────────────────────────

def test_the_cli_refuses_zero_or_two_directions(tmp_path, capsys):
    recipe = _recipe(tmp_path)
    assert main(["coil", str(recipe)]) == 2
    assert main(["coil", str(recipe), "--target-enrichment", "1.3",
                 "--tighten-width", "0.5"]) == 2
    capsys.readouterr()


def test_the_cli_dryrun_returns_zero(tmp_path, capsys):
    recipe = _recipe(tmp_path)
    assert main(["coil", str(recipe), "--tighten-width", "0.5",
                 "--dryrun"]) == 0
    assert "[dryrun] would coil" in capsys.readouterr().out


def test_coil_is_a_published_command():
    from ms_moe_maker.box import describe
    assert "coil" in describe.COMMANDS


# ── the loop rung ────────────────────────────────────────────────────────────

def test_the_loop_rung_walks_the_adapter_list():
    # The cheap rungs must be capped for the loop rung to be reachable -
    # it is the LAST rung by design, the expensive one.
    capped = {"router": {"epochs": 6.0},
              "corpus": {"router_mix_total": 64000}}
    out, why = next_nudge(capped, "quality", 1.3,
                          loop_adapters=("gdm/x", "h/y"))
    assert out["loop"]["adapter"] == "gdm/x"
    assert out["loop"]["enabled"] is True and out["loop"]["probe"] is False
    assert "EVERYTHING downstream" in why, (
        "the cost line must say the base changes")
    out, _ = next_nudge({**capped,
                         "loop": {"adapter": "gdm/x", "enabled": True,
                                  "probe": False}}, "quality", 1.3,
                        loop_adapters=("gdm/x", "h/y"))
    assert out["loop"]["adapter"] == "h/y"
    out, why = next_nudge({**capped, "loop": {"adapter": "h/y"}},
                          "quality", 1.3,
                          loop_adapters=("gdm/x", "h/y"))
    assert out is None and "exhausted" in why


def test_the_loop_rung_is_last_and_optional():
    # Cheap rungs fire first.
    out, _ = next_nudge({}, "quality", 1.3, loop_adapters=("gdm/x",))
    assert out["router"]["epochs"] == 3.0, "steps must fire before loop"
    # With the cheap rungs capped, the loop rung is next...
    capped = {"router": {"epochs": 6.0},
              "corpus": {"router_mix_total": 64000}}
    out, why = next_nudge(capped, "quality", 1.3, loop_adapters=("gdm/x",))
    assert out["loop"]["adapter"] == "gdm/x"
    # ...and without adapters the ladder just exhausts.
    out, why = next_nudge(capped, "quality", 1.3)
    assert out is None and "exhausted" in why


def _capped_recipe(tmp_path):
    path = tmp_path / "recipe.yaml"
    path.write_text(json.dumps({
        "schema_version": 1, "name": "t", "size": "0.5B",
        "router": {"epochs": 6.0},
        "corpus": {"router_mix_total": 64000},
        "experts": [{"name": "a", "source": {"kind": "local", "path": "./n"}},
                    {"name": "b", "source": {"kind": "local", "path": "./n"}}],
    }), encoding="utf-8")
    return path


def test_the_coil_walks_adapters_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = _capped_recipe(tmp_path)
    build, evaluate = _fakes(tmp_path, [1.0])
    account = run_coil(str(recipe), mode="quality", target=1.3, max_coils=3,
                       loop_adapters=("gdm/x", "h/y"),
                       run_build=build, run_eval=evaluate)
    assert account["outcome"] == (
        "ladder exhausted (loop adapters exhausted (2 tried) - every rung "
        "in this mode is exhausted)")
    assert yaml.safe_load((tmp_path / "coils" / "recipe.coil-2.yaml")
                          .read_text(encoding="utf-8"))["loop"][
        "adapter"] == "gdm/x"
    assert yaml.safe_load((tmp_path / "coils" / "recipe.coil-3.yaml")
                          .read_text(encoding="utf-8"))["loop"][
        "adapter"] == "h/y"
    assert account["loop_adapters"] == ["gdm/x", "h/y"]


def test_dryrun_prints_the_loop_rung(tmp_path, capsys):
    recipe = _capped_recipe(tmp_path)
    run_coil(str(recipe), mode="quality", target=1.3, dryrun=True,
             loop_adapters=("gdm/x",))
    assert "loop.adapter gdm/x" in capsys.readouterr().out


def test_the_cli_takes_loop_adapters(tmp_path, capsys):
    recipe = _capped_recipe(tmp_path)
    assert main(["coil", str(recipe), "--target-enrichment", "1.3",
                 "--loop-adapters", "gdm/x,h/y", "--dryrun"]) == 0
    assert "loop.adapter gdm/x" in capsys.readouterr().out


# ── the review findings ──────────────────────────────────────────────────────

def test_a_crashed_eval_is_not_judged_on_last_turns_numbers(
        tmp_path, monkeypatch):
    """Exit 2 covers both a saved dead-expert verdict and a crash BEFORE
    the save. The report is deleted before each eval, so a crashed eval
    leaves nothing to judge - the coil stops instead of walking the width
    down blind on stale numbers."""
    monkeypatch.chdir(tmp_path)
    recipe = _recipe(tmp_path)
    run_dir = tmp_path / "msmoe_run_0.5B"
    run_dir.mkdir(parents=True)
    (run_dir / "eval_report.json").write_text(
        json.dumps(_report(2.0)), encoding="utf-8")
    calls = {"n": 0}

    def build(p):
        return 0

    def evaluate(p):
        calls["n"] += 1
        return 2          # crashed BEFORE saving anything

    account = run_coil(str(recipe), mode="size", target=0.25, floor=1.2,
                       run_build=build, run_eval=evaluate)
    assert calls["n"] == 1
    assert account["outcome"] == "eval produced no report", (
        "a crashed eval must not read as the stale floor-holds verdict")
    assert not (run_dir / "eval_report.json").exists(), (
        "the stale report was not cleared before the eval")


def test_the_account_survives_a_failed_coil(tmp_path, monkeypatch):
    """coil.json is written after EVERY turn, not only at the end: a build
    failure on coil 1 must leave the account on disk for the morning."""
    monkeypatch.chdir(tmp_path)
    recipe = _recipe(tmp_path)

    def build(p):
        return 1

    def evaluate(p):
        return 0

    run_coil(str(recipe), mode="quality", target=1.3,
             run_build=build, run_eval=evaluate)
    acc = json.loads((tmp_path / "coils" / "coil.json")
                     .read_text(encoding="utf-8"))
    assert acc["outcome"] == "build failed"
    assert len(acc["coils"]) == 1
    assert acc["coils"][0]["verdict"] == "build failed (exit 1)"
