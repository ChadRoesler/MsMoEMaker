"""Training curves - the (step, loss, lr) trajectory, recorded and rendered.

The file is the contract: trainers append one JSON line per logging step,
`ms-moe-maker curves` reads it back, and everything here pins the shape so
the writer and the reader cannot drift apart.
"""
import json

import pytest

from ms_moe_maker.box import describe
from ms_moe_maker.train import curves as c


# ── reading ──────────────────────────────────────────────────────────────────

def test_read_parses_every_line_and_skips_the_ruins(tmp_path):
    p = tmp_path / "training_curve.jsonl"
    p.write_text(
        json.dumps({"step": 0, "loss": 1.5, "lr": 3e-4}) + "\n"
        + json.dumps({"step": 10, "loss": 1.1}) + "\n"
        + '{"step": 20, "loss": 0' + "\n"            # a kill's truncated line
        + "not json at all\n"
        + json.dumps(["not", "a", "dict"]) + "\n"
        + "\n",
        encoding="utf-8")
    entries = c.read_curves(str(p))
    assert entries == [
        {"step": 0, "loss": 1.5, "lr": 3e-4},
        {"step": 10, "loss": 1.1},
    ]


def test_read_of_a_missing_file_is_the_empty_answer(tmp_path):
    assert c.read_curves(str(tmp_path / "nope.jsonl")) == []


# ── rendering ────────────────────────────────────────────────────────────────

def test_render_is_deterministic_and_pinned():
    """The overlaid dual-axis line chart, pinned byte-for-byte. Hand-shaped
    series at width 6, height 4 - the glyph algorithm's corners, crossings,
    and both axes all appear."""
    entries = [
        {"step": 0, "loss": 3.0, "lr": 1e-4},
        {"step": 10, "loss": 2.5, "lr": 2e-4},
        {"step": 20, "loss": 2.0, "lr": 3e-4},
        {"step": 30, "loss": 1.5, "lr": 2e-4},
        {"step": 40, "loss": 1.0, "lr": 1e-4},
        {"step": 50, "loss": 0.5, "lr": 3e-4},
    ]
    out = c.render_curve(entries, "python", width=6, height=4)
    assert out == (
        "┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓\n"
        "┃ python — Loss vs. Learning Rate (LR) (Steps 0-50) ┃\n"
        "┣━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┫\n"
        "┃                                                   ┃\n"
        "┃  3.0000 ┤┐╭╮ ╭─                         ├ 0.00030 ┃\n"
        "┃  2.1667 ┤├─╪┐┃                          ├ 0.00023 ┃\n"
        "┃  1.3333 ┤│ └╪┫                          ├ 0.00017 ┃\n"
        "┃  0.5000 ┤│  ╰┴─                         ├ 0.00010 ┃\n"
        "┃   Loss  └──────┘   LR                             ┃\n"
        "┃          0   50                                   ┃\n"
        "┃                                                   ┃\n"
        "┗━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━┛\n"
        "    ┃  ┌┐ Loss   ╭╮ LR   ┏┓ Both   ╫✜ Cross    ┃\n"
        "    ┃  └┘        ╰╯      ┗┛                    ┃\n"
        "    ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛\n"
        "    loss 3.000 -> 0.500 (min 0.500 max 3.000)   "
        "lr 1.00e-04 -> 3.00e-04"
    )


def test_steep_climbs_draw_connected_not_orphaned():
    """A series that jumps several rows in one column (a warmup restart)
    used to leave a corner glyph floating with nothing below it. The
    vertical span between points is now filled - the line is continuous
    end to end."""
    out = c._chart([3.0, 1.0, 3.0, 1.0], None, 4, 4)
    assert out == [
        "┐┌┐ ",
        "│││ ",
        "│││ ",
        "└┘└─",
    ]


def test_shared_runs_straight_crossings_and_corner_kisses():
    """Verify the 4-state overlap language:
      - shared edges render heavy (━ ┓ ┞) in gold
      - perpendicular straight crossings render double on Loss's axis (╫) in magenta
      - same-cell corner kisses without shared edges render ✜ in green
    """
    loss = [3.0, 1.0, 3.0, 2.0, 2.0]
    lr = [3.0, 2.0, 2.0, 1.0, 1.0]
    plain = c._chart(loss, lr, 5, 3, color=False)
    assert plain == [
        "━┓┌┐ ",
        " ┞╫✜─",
        " └┘╰─",
    ]

    colored = "\n".join(c._chart(loss, lr, 5, 3, color=True))
    assert "\033[38;5;220m━\033[0m" in colored, "shared edge must be gold"
    assert "\033[38;5;220m┞\033[0m" in colored, "shared-to-split junction must be gold"
    assert "\033[38;5;201m╫\033[0m" in colored, "straight crossing must be magenta"
    assert "\033[38;5;46m✜\033[0m" in colored, "corner kiss must be green"


def test_no_stubs_ever_appear():
    """Every curve enters at col 0 and exits at col width-1 with >= 2
    connected edges, so 1-port stubs never occur."""
    entries = [
        {"step": 0, "loss": 3.0, "lr": 1e-4},
        {"step": 10, "loss": 1.0, "lr": 3e-4},
        {"step": 20, "loss": 2.5, "lr": 1.5e-4},
        {"step": 30, "loss": 0.5, "lr": 2.5e-4},
    ]
    out = c.render_curve(entries, "nostubs", width=12, height=6)
    for stub in "╵╹╶╺╷╻╴╸":
        assert stub not in out, f"unexpected stub glyph {stub!r} in output"


def test_a_flat_series_draws_a_mid_line_not_a_blowup():
    out = c.render_curve(
        [{"step": 0, "loss": 2.0}, {"step": 10, "loss": 2.0},
         {"step": 20, "loss": 2.0}],
        "flat", width=10, height=4)
    assert "───" in out, "a constant series must draw as a flat line"


def test_downsampling_does_not_alias_a_batch_alternation():
    """A loss that alternates between two packed batches is period-2 noise,
    not signal. Stride sampling beat it into a repeating fake sawtooth;
    bucket means must flatten it to the trend (near-constant)."""
    alternating = [1.0, 3.0] * 50
    out = c._downsample(alternating, 8)
    assert max(out) - min(out) < 0.2, (
        f"aliased: {out} - an alternation must render flat, not sawtooth")


def test_loss_alone_draws_one_axis_and_no_phantom_line():
    out = c.render_curve(
        [{"step": 0, "loss": 1.0}, {"step": 10, "loss": 0.5}],
        "nolr", width=6, height=4)
    assert "┌┐ Loss" in out
    assert "╪" not in out and "╫" not in out and "╋" not in out and "✜" not in out, (
        "a missing series must not draw a phantom second line or crossings")


def test_lr_alone_draws_one_axis_too():
    out = c.render_curve(
        [{"step": 0, "lr": 1e-4}, {"step": 10, "lr": 2e-4}],
        "noloss", width=6, height=4)
    assert "╭╮ LR" in out
    assert "loss" not in out.split("\n")[-1]


def test_nothing_recorded_is_the_honest_note():
    out = c.render_curve([{"step": 0}], "empty")
    assert "(nothing recorded)" in out


# ── color ────────────────────────────────────────────────────────────────────

def test_color_wraps_loss_red_lr_cyan_crossings_styled():
    entries = [
        {"step": 0, "loss": 3.0, "lr": 1e-4},
        {"step": 10, "loss": 2.5, "lr": 2e-4},
        {"step": 20, "loss": 2.0, "lr": 3e-4},
        {"step": 30, "loss": 1.5, "lr": 2e-4},
        {"step": 40, "loss": 1.0, "lr": 1e-4},
        {"step": 50, "loss": 0.5, "lr": 3e-4},
    ]
    out = c.render_curve(entries, "python", width=6, height=4, color=True)
    assert "\033[38;5;197m│\033[0m" in out, "a loss glyph must be mockup-red"
    assert "\033[38;5;45m╭\033[0m" in out, "an lr glyph must be mockup-cyan"
    assert "\033[38;5;201m╪\033[0m" in out, "the perpendicular crossing must be magenta"
    assert "\033[38;5;220m┃\033[0m" in out, "the shared run must be gold"
    assert "\033[38;5;197mLoss\033[0m" in out, "the title names the red series"
    assert "\033[38;5;45mLearning Rate (LR)\033[0m" in out, (
        "the title names the cyan series")


def test_the_default_render_stays_escape_free():
    entries = [{"step": 0, "loss": 1.0, "lr": 1e-4},
               {"step": 10, "loss": 0.5, "lr": 2e-4}]
    out = c.render_curve(entries, "x")
    assert "\033[" not in out, (
        "the pinned contract and piped logs stay plain bytes by default")


def test_the_verb_colors_only_on_a_terminal(tmp_path, monkeypatch, capsys):
    import sys

    monkeypatch.chdir(tmp_path)
    recipe = _recipe(tmp_path)
    out = tmp_path / "msmoe_run_0.5B"
    (out / "specialist_python").mkdir(parents=True)
    (out / "specialist_python" / c.CURVE_NAME).write_text(
        json.dumps({"step": 0, "loss": 2.0, "lr": 3e-4}) + "\n"
        + json.dumps({"step": 10, "loss": 1.0, "lr": 2e-4}) + "\n",
        encoding="utf-8")

    from ms_moe_maker.__main__ import main
    assert main(["curves", str(recipe)]) == 0
    assert "\033[" not in capsys.readouterr().out
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert main(["curves", str(recipe)]) == 0
    assert "\033[38;5;197m" in capsys.readouterr().out
    monkeypatch.setenv("NO_COLOR", "1")
    assert main(["curves", str(recipe)]) == 0
    assert "\033[" not in capsys.readouterr().out


# ── the recorder ─────────────────────────────────────────────────────────────

def test_the_recorder_is_a_lazy_trainer_callback_factory():
    """The module stays stdlib at import time - transformers is imported
    inside the factory, like the heartbeat - and the callback appends one
    JSON line per log event with a flush, so a kill keeps every step."""
    import inspect

    assert "import transformers" not in inspect.getsource(c)
    src = inspect.getsource(c.make_curve_recorder)
    for needle in ("TrainerCallback", 'open(path, "a"', "fh.flush()",
                   'json.dumps(entry)', "on_log", '"learning_rate"'):
        assert needle in src, f"the recorder is missing {needle}"


def test_both_trainers_wire_the_recorder():
    """A trainer without the callback records nothing and the verb lies by
    omission - the wiring is part of the contract."""
    import inspect

    from ms_moe_maker.train import finetune, router
    ft_src = inspect.getsource(finetune.fine_tune_specialist)
    rt_src = inspect.getsource(router.train_router)
    assert "make_curve_recorder" in ft_src, "specialists must record curves"
    assert "make_curve_recorder" in rt_src, "the router must record its curve"
    assert "CURVE_NAME" in ft_src and "CURVE_NAME" in rt_src


def test_curves_is_a_published_command():
    assert "curves" in describe.COMMANDS


# ── the verb ─────────────────────────────────────────────────────────────────

def _recipe(tmp_path):
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "schema_version: 1\nname: t\nsize: 0.5B\n"
        "experts:\n"
        "  - name: python\n    source: {kind: hf, repo: o/d}\n"
        "  - name: csharp\n    source: {kind: hf, repo: o/e}\n",
        encoding="utf-8")
    return recipe


def test_the_verb_draws_what_exists(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    recipe = _recipe(tmp_path)
    out = tmp_path / "msmoe_run_0.5B"
    (out / "specialist_python").mkdir(parents=True)
    curve = out / "specialist_python" / c.CURVE_NAME
    curve.write_text(
        json.dumps({"step": 0, "loss": 2.0, "lr": 3e-4}) + "\n"
        + json.dumps({"step": 10, "loss": 1.0, "lr": 2e-4}) + "\n",
        encoding="utf-8")

    from ms_moe_maker.__main__ import main
    assert main(["curves", str(recipe)]) == 0
    out_text = capsys.readouterr().out
    assert "python — Loss vs. Learning Rate" in out_text
    assert "csharp: no curve at" in out_text
    assert "router: no curve at" in out_text


def test_the_verb_refuses_with_the_remedy_when_nothing_exist(
        tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    recipe = _recipe(tmp_path)

    from ms_moe_maker.__main__ import main
    assert main(["curves", str(recipe)]) == 2
    assert "no training curves on disk yet" in capsys.readouterr().out


def test_the_builder_prints_each_fresh_curve():
    """The build log itself answers 'did it converge': after each FRESH
    specialist and after the router, the chart is printed - plain bytes,
    because build output goes into logs. Resumes stay quiet and the verb
    redraws everything on demand."""
    import inspect

    from ms_moe_maker.run import builder
    src = inspect.getsource(builder.run_pipeline)
    assert "render_curve(entries, safe_name)" in src, (
        "a fresh specialist's chart must land in the build log")
    assert 'render_curve(entries, "router")' in src, (
        "the router's chart must land in the build log too")
    assert "curves_mod.CURVE_NAME" in src


def test_a_new_training_starts_a_fresh_curve(tmp_path):
    """A killed training leaves a torn curve file; the NEXT training of
    the same stage must not glue its curve onto the interrupted one - the
    recorder truncates at construction, which is only reached when the
    stage actually trains (the skip checks return earlier)."""
    p = tmp_path / c.CURVE_NAME
    p.write_text('{"step": 10, "loss": 9.9}\n', encoding="utf-8")
    c.make_curve_recorder(str(p))
    assert p.read_text(encoding="utf-8") == "", (
        "a retrain must start a fresh curve, not append to the killed one")
