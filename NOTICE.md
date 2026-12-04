# Vendored code

Two components are vendored rather than depended upon. Both are AGPL-3.0,
the same licence as this repository, and both are REPLACE-not-EDIT code:
when upstream changes, replace the file, do not edit it in place - that is
the sync policy that keeps their provenance readable.

## `MsMoEMaker/ms_moe_maker/abliterate/heretic/`

Vendored from [p-e-w/heretic](https://github.com/p-e-w/heretic)
(AGPL-3.0-or-later), trimmed for headless use: the interactive TUI, the
lm-eval suite, HF upload, and the archival helpers were dropped; the core
(config, model, evaluator, scorers, plugin loading, utilities) is kept. The
entry point is `python -m ms_moe_maker.abliterate.heretic.abliterate
--settings <json>`, driven by the `abliterate.base` stage as a subprocess so
its global torch state dies with the child.

Adaptations (deliberate, documented in-file):

- payload-only settings mode: external config files and `HERETIC_*`
  environment variables are ignored, so a stray config.toml cannot silently
  redefine the refusal objective;
- `trust_remote_code=True` unconditionally - upstream gated it behind an
  interactive consent prompt that no longer exists in the headless path;
- atomic saves (staging + rename) for the ablated checkpoint.

## `MsMoEMaker/ms_moe_maker/moe/_moe_stitch.py`

Vendored from FraunkensteinsLab's `moe_stitch.py` (AGPL-3.0-or-later), the
streaming MoE stitcher that built the proven 0.5B rung. It is vendored
because it was never a PyPI package, and the stitcher must stream one tensor
at a time out of safetensors to keep peak memory at roughly one shard
instead of the whole model.
