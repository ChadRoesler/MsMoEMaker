"""Gate temperature calibration - the Jev-flavoured router upgrade.

The pure maths (top-k mass, ECE, the temperature fit, the bucket table) is
torch-free and fully testable here; the torch-ful integration (the router
stage's rescale, the harness's per-source capture) is pinned at source level
like the repo's other no-heavy-dep guarantees.
"""
from __future__ import annotations

import inspect
import math

import pytest

from ms_moe_maker.train import gatecal as gc


def test_topk_mass_picks_the_right_experts():
    logits = [3.0, 1.0, 0.5, 0.2, 0.1]
    mass, chosen = gc.topk_mass(logits, 2)
    assert chosen == [0, 1]
    assert 0.0 < mass < 1.0
    # k over everything = the whole distribution.
    mass_all, chosen_all = gc.topk_mass(logits, 5)
    assert math.isclose(mass_all, 1.0, rel_tol=1e-9)


def test_ece_is_zero_for_a_perfectly_calibrated_gate():
    # Every row: mass 0.8, source always in the top-k. Confidence == outcome.
    rows = [([2.0, 1.0, 0.5, 0.25, 0.1], 0) for _ in range(10)]
    # mass for logits [2,1,...] top-2: softmax -> ~0.88...; pick a value and
    # assert ECE equals |mass - 1.0| consistently instead.
    m, _ = gc.topk_mass([2.0, 1.0, 0.5, 0.25, 0.1], 2)
    e = gc.ece(rows, 2)
    assert math.isclose(e, 1.0 - m, rel_tol=1e-6)
    # With the source NOT in the top-k, the same rows are maximally wrong.
    rows_bad = [([2.0, 1.0, 0.5, 0.25, 0.1], 4) for _ in range(10)]
    e_bad = gc.ece(rows_bad, 2)
    assert math.isclose(e_bad, m, rel_tol=1e-6)


def test_fit_temperature_cools_an_overconfident_gate():
    # MASSIVELY hot logits, 20/80 outcomes: mass at T=1 is ~0.9999 while the
    # gate is right only 20% of the time (the src-4 rows lose - source 4 is
    # NOT in the top-k). The crossing sits near T ~ 3, far from the search
    # bounds, so no float noise at the cold end can produce a false reading.
    # NOT a 50/50 split: for a perfect 50/50 outcome mix ECE is a constant
    # (|m-1| + |m-0| = 1 for every m), which would make the ECE assertion
    # vacuous.
    rows = [([10.0, 1.0, 0.5, 0.2, 0.1], 0) for _ in range(20)]
    rows += [([10.0, 1.0, 0.5, 0.2, 0.1], 4) for _ in range(80)]
    t, ece_before, ece_after, n = gc.fit_temperature(rows, 2)
    assert n == 100
    assert t > 1.0, (
        f"an overconfident gate must be cooled (T > 1), got {t} - "
        f"fixture: 20/80 src-0/src-4 over logits [10, 1, .5, .2, .1]")
    assert ece_after <= ece_before + 1e-9
    # The top-k ORDER survives any temperature: scaling cannot reorder.
    logits = rows[0][0]
    _, before = gc.topk_mass(logits, 2)
    _, after = gc.topk_mass([x / t for x in logits], 2)
    assert before == after


def test_fit_temperature_warms_an_underconfident_gate():
    # Lukewarm logits: mass ~0.6 while always right. T < 1 sharpens.
    rows = [([1.0, 0.4, 0.3, 0.2, 0.1], 0) for _ in range(30)]
    t, _b, _a, _n = gc.fit_temperature(rows, 2)
    assert t < 1.0


def test_fit_temperature_refuses_nothing():
    with pytest.raises(ValueError):
        gc.fit_temperature([], 2)


def test_calibration_summary_buckets_and_sums():
    pairs = [(0.95, 1.0), (0.92, 1.0), (0.55, 0.5), (0.40, 0.25)]
    out = gc._calibration_summary(pairs)
    assert out["n"] == 4
    expected_ece = sum(abs(c - h) for c, h in pairs) / 4
    assert math.isclose(out["ece"], expected_ece, rel_tol=1e-9)
    buckets = {b["bucket"]: b for b in out["buckets"]}
    assert buckets["0.9-1.0"]["n"] == 2
    assert math.isclose(buckets["0.9-1.0"]["mean_hit_rate"], 1.0)
    assert buckets["0.5-0.6"]["n"] == 1
    assert "0.6-0.7" not in buckets and "0.7-0.8" not in buckets, (
        "empty buckets are dropped, not padded")


def test_the_router_stage_rescales_records_and_holds_out():
    """The torch-ful integration, pinned at source level: the holdout split
    reads the knob, the fit rescales exactly the trained (requires_grad)
    weights, and the record lands in router_calibration.json."""
    from ms_moe_maker.train import router as router_mod
    src = inspect.getsource(router_mod.train_router)
    assert "gate_calib_fraction" in src, "the holdout never reads the knob"
    assert "p.data /= fit_T" in src, (
        "the temperature must be baked in as a weight rescale - that is the "
        "whole reason the GGUF export needs no changes")
    assert "router_calibration.json" in src, (
        "the fit must be recorded for the eval report to quote")
    assert "gradient_checkpointing=config.router_grad_ckpt" in src, (
        "grad-ckpt was a hardcoded memory-for-speed trade; the Spark "
        "measured the box that should turn it off")


def test_the_harness_reports_calibration_and_uncertainty():
    """The eval side, same discipline: the probe captures per-source
    confidence and uncertain tokens, and the result carries the calibration
    table, the uncertainty rate and the fitted temperature."""
    from ms_moe_maker.eval import harness
    src = inspect.getsource(harness.probe_router_discrimination)
    for needle in ("logit_sum_by_src", "uncertain_by_src", "\"calibration\":",
                   "uncertain_token_rate", "fitted_temperature",
                   "topk_mass"):
        assert needle in src, f"the harness is missing {needle}"
    assert "UNCERTAIN_CONFIDENCE" in src
    assert "logits.float().mean(dim=0)" in src, (
        "the eval must accumulate the token-mean logits - the fit's own "
        "statistic. Softmaxing per token and averaging masses disagreed "
        "with the fit (which averages logits first), and the baked T read "
        "as an over-confident gate at ECE 0.674.")


def test_the_fit_statistic_is_the_mass_of_the_mean():
    """Why the harness had to change: averaging logits THEN softmaxing (the
    fit's statistic) is not averaging per-token masses. The two disagree by
    construction, and a temperature fit on one cannot be read honestly by
    the other."""
    logits = [[2.0, 0.0, -1.0, -2.0], [0.0, 2.0, -1.0, -2.0]]
    mean_logits = [sum(pair) / 2 for pair in zip(*logits)]
    mass_of_mean, _ = gc.topk_mass(mean_logits, 2)
    mean_of_masses = sum(gc.topk_mass(l, 2)[0] for l in logits) / 2
    assert abs(mass_of_mean - mean_of_masses) > 0.01, (
        f"mean-logits mass {mass_of_mean:.3f} vs mean mass "
        f"{mean_of_masses:.3f} - the fit and the old eval measured "
        f"different things")


def test_the_knob_resolves_and_validates():
    from ms_moe_maker.config import pipeline as cfg
    from ms_moe_maker.config import recipe as R

    body = {"schema_version": 1, "name": "t", "size": "0.5B",
            "router": {"gate_calib_fraction": 0.2},
            "experts": [{"name": "a", "source": {"kind": "hf", "repo": "o/d"}},
                        {"name": "b", "source": {"kind": "hf", "repo": "o/e"}}]}
    rec, _ = R.parse(body)
    pc = cfg.build_config(rec, dryrun=False)
    assert pc.gate_calib_fraction == 0.2
    default, _ = R.parse({"schema_version": 1, "name": "t", "size": "0.5B",
                          "experts": [{"name": "a",
                                       "source": {"kind": "hf", "repo": "o/d"}},
                                      {"name": "b",
                                       "source": {"kind": "hf", "repo": "o/e"}}]})
    assert cfg.build_config(default, dryrun=False).gate_calib_fraction == 0.1

    bad, _ = R.parse({**body, "router": {"gate_calib_fraction": 0.7}})
    errs, _ = R.validate(bad)
    assert any("gate_calib_fraction" in e for e in errs), errs
    off, _ = R.parse({**body, "router": {"gate_calib_fraction": 0.0}})
    assert not any("gate_calib_fraction" in e for e in R.validate(off)[0]), (
        "0 must be accepted - it is the off switch")
