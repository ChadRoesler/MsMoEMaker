"""A perfectly symmetric router has no way out of symmetry except the aux loss.

Zero-init makes the untrained MoE reproduce one expert exactly, and lets
verify_stitch assert bit-equality. It is also a starting point where every
expert's logit is identical on every token, and a top-k router leaving that
state depends entirely on which side the first optimizer step happens to
favour.

Measured across three router trainings on one zero-init 0.5B skeleton: all
three collapsed onto a single expert, the winner differed between runs
(python, csharp, csharp), and JS divergence stayed at 0.0001 every time -
while the experts genuinely differed at 263x the chance floor and correct
routing was worth 0.43 nats.

Switch and Mixtral seed their routers with small noise for this reason. Random
is now the DEFAULT because a Ms.MoE built with the defaults has to route, and
zero-init collapses. `zero` remains for verify_stitch's bit-equality check:
it is the "is the skeleton well-formed" answer, not a training starting point.
"""
import pytest

from ms_moe_maker.config.recipe import parse, validate


def _rec(**moe):
    base = {
        "schema_version": 1, "name": "t", "size": "0.5B",
        "experts": [
            {"name": "a", "source": {"kind": "stack", "language": "Python"}},
            {"name": "b", "source": {"kind": "stack", "language": "C#"}},
            {"name": "c", "source": {"kind": "stack", "language": "Go"}},
        ],
    }
    if moe:
        base["moe"] = moe
    rec, _ = parse(base)
    return rec


def test_random_is_the_default():
    assert _rec().moe.router_init == "random"


def test_random_is_accepted():
    errs, _ = validate(_rec(router_init="random"))
    assert not any("router_init" in e for e in errs), errs


def test_a_typo_is_refused_not_silently_zeroed():
    errs, _ = validate(_rec(router_init="randon"))
    assert any("router_init must be zero | random" in e for e in errs), errs


@pytest.mark.parametrize("std", [0.0, -0.1, 0.9])
def test_an_untrainable_noise_scale_is_refused(std):
    errs, _ = validate(_rec(router_init="random", router_init_std=std))
    assert any("router_init_std" in e for e in errs), errs


def test_a_sane_noise_scale_passes():
    errs, _ = validate(_rec(router_init="random", router_init_std=0.02))
    assert not any("router_init_std" in e for e in errs), errs


def test_the_knob_reaches_the_pipeline_config():
    from ms_moe_maker.config import pipeline as cfg_mod
    c = cfg_mod.build_config(_rec(router_init="random", router_init_std=0.05),
                             dryrun=True)
    assert c.router_init == "random"
    assert c.router_init_std == 0.05
    assert cfg_mod.build_config(_rec(), dryrun=True).router_init == "random"


class TestVerifyKnowsWhatWasAskedFor:
    """verify_stitch must check the router against the init that was REQUESTED.

    A zero check on a randomly-initialised gate fails a correct build; no check
    at all on it would pass a gate that silently never got initialised. Both
    are the same error - a verifier that does not know what it is verifying.
    """

    def test_the_zero_check_is_still_strict_by_default(self):
        import inspect
        from ms_moe_maker.moe import stitch
        src = inspect.getsource(stitch.verify_stitch)
        assert 'router_init == "random"' in src
        assert "router not zero" in src, (
            "the strict zero assertion must survive for the default path")

    def test_random_still_refuses_an_uninitialised_gate(self):
        import inspect
        from ms_moe_maker.moe import stitch
        src = inspect.getsource(stitch.verify_stitch)
        assert "the init did not run" in src, (
            "all-zeros under router_init=random means the init silently did "
            "nothing, and that must fail rather than pass as 'not checked'")

    def test_random_bounds_the_noise(self):
        import inspect
        from ms_moe_maker.moe import stitch
        src = inspect.getsource(stitch.verify_stitch)
        assert "route on this" in src, (
            "unbounded noise means the untrained MoE routes on garbage")


class TestTheSkeletonGuard:
    """The router refuses a missing skeleton, and only a missing one.

    The guard used to be `config.force or not exists(...)` - so --force,
    which makes the stitch stage RE-RUN one line up in the builder, hit the
    refusal for a skeleton that had just been written and verified: the
    Spark's gauntlet died at the router with "No MoE skeleton found" for a
    skeleton whose stitch OK line was six lines above it in the same log.
    force must never trigger the guard; only a real miss may, and the
    message must name the exact path.
    """

    def test_a_missing_skeleton_is_refused_with_its_path(self, tmp_path):
        """The refusal must fire WITHOUT torch - it is a structural check,
        and a box (or test env) without torch deserves the named path, not a
        ModuleNotFoundError on the way to it."""
        import types

        import pytest

        from ms_moe_maker.train import router as router_mod

        cfg = types.SimpleNamespace(output_root=str(tmp_path), force=False,
                                    seed=42)
        with pytest.raises(RuntimeError) as exc:
            router_mod.train_router(cfg, ["a", "b", "c"], {})
        msg = str(exc.value)
        assert "No MoE skeleton found at" in msg
        assert "moe_untrained" in msg, (
            "the refusal must name where it looked, or a real miss is "
            "another archaeology dig")

    def test_force_does_not_disown_a_fresh_stitch(self):
        """The regression pin: the guard is existence-only. force is handled
        upstream (stitch re-ran, router_is_done already answers False), and
        this clause must never come back."""
        import inspect

        from ms_moe_maker.train import router as router_mod
        src = inspect.getsource(router_mod.train_router)
        assert "config.force or not os.path" not in src, (
            "force must not trigger the skeleton refusal - under --force "
            "the stitch re-ran, the skeleton is fresh, and refusing lies "
            "about the reason")
        assert "skeleton_config" in src
        assert src.index("skeleton_config =") < src.index("\n    import torch"), (
            "the skeleton check is a STRUCTURAL check and must sit above the "
            "torch import - below it, a torch-free test env can never reach "
            "the named-path refusal (the CI failure this pin exists for)")


class TestTheRouterStamp:
    """router_knobs.json is what makes a skip verifiable - and when it
    refuses the skip, the reason must be NAMED, not shrugged. 'It retrained
    the router again' with no reason is how a real divergence hides."""

    @staticmethod
    def _cfg(tmp_path, **kw):
        import types
        base = dict(output_root=str(tmp_path), force=False, seed=42,
                    experts_per_tok=2, router_epochs=1.0, router_batch=8,
                    router_accum=1, lr_router=1e-4, router_aux_loss_coef=0.02,
                    agent_mix_fraction=0.0, gate_calib_fraction=0.1,
                    router_mix_total=4000, max_seq_length=1024,
                    code_prompt_unnamed_fraction=0.0,
                    tools_expert_name="tools",
                    expert_names=["a", "b"], reasoning_experts=[])
        base.update(kw)
        return types.SimpleNamespace(**base)

    @staticmethod
    def _trained(tmp_path, stamp):
        import json as _json
        d = tmp_path / "moe_trained"
        d.mkdir()
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"w")
        (d / "router_knobs.json").write_text(_json.dumps(stamp),
                                             encoding="utf-8")
        return d

    def test_a_matching_stamp_skips_and_names_nothing(self, tmp_path):
        from ms_moe_maker.train import router as rmod
        cfg = self._cfg(tmp_path)
        self._trained(tmp_path, rmod._knob_snapshot(cfg))
        assert rmod.router_is_done(cfg) is True
        assert rmod.router_stamp_diff(cfg) == ""

    def test_a_knob_drift_names_the_key(self, tmp_path):
        from ms_moe_maker.train import router as rmod
        cfg = self._cfg(tmp_path)
        self._trained(tmp_path, rmod._knob_snapshot(self._cfg(tmp_path,
                                                              seed=7)))
        assert rmod.router_is_done(cfg) is False
        diff = rmod.router_stamp_diff(cfg)
        assert "seed: 7 -> 42" in diff, diff

    def test_a_stamp_that_predates_the_stamp_is_named(self, tmp_path):
        from ms_moe_maker.train import router as rmod
        cfg = self._cfg(tmp_path)
        d = tmp_path / "moe_trained"
        d.mkdir()
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"w")
        assert rmod.router_is_done(cfg) is False
        assert "missing or unreadable" in rmod.router_stamp_diff(cfg)

    def test_no_router_at_all_is_not_a_surprise(self, tmp_path):
        from ms_moe_maker.train import router as rmod
        cfg = self._cfg(tmp_path)
        assert rmod.router_stamp_diff(cfg) == ""

    def test_the_builder_prints_the_drift(self):
        import inspect
        from ms_moe_maker.run import builder
        src = inspect.getsource(builder.run_pipeline)
        assert "router retraining:" in src, (
            "the builder must print the named reason - a silently refused "
            "skip is the mystery the stamp exists to prevent")
        assert "router_stamp_diff" in src
