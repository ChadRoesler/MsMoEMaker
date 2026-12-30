# SPDX-License-Identifier: MIT
# Copyright (c) 2026 heterodoxin
#
# Headless entry point for the vendored Apostate core. `run_apostate` is the
# function; `main()` is the subprocess boundary that `ms_moe_maker.abliterate`
# spawns as `python -m ms_moe_maker.abliterate.apostate.abliterate --settings
# <path>`, so Apostate's process-global state dies with the child process.
#
# Only the ablation cores were vendored (diode / kcrn plus the module chain
# they import); the Textual TUI, chat, benchmark and quantization tooling
# were not. Everything the two methods need to run unattended is here.
from __future__ import annotations

import json
import os
import shutil


def run_apostate(data: dict) -> str:
    """Decensor `data["model"]` with the diode or KCRN core and write a full
    checkpoint - plus diode_report.json / kcrn_report.json and
    apostate_config.json - into `data["output_dir"]`.

    Requires, in the payload:
      - `model`       HF id or local dir (local dirs load without network)
      - `output_dir`  where the decensored checkpoint and the reports land
      - `method`      `diode` (default) | `kcrn`
    Everything else is Apostate's validated default: single-shot,
    deterministic, no study. The harmful/harmless prompt paths are filled by
    Apostate's own with_defaults() from the vendored data/ dir.
    """
    from .core.config import ApostateConfig

    cfg = ApostateConfig(**{k: v for k, v in data.items() if v is not None})
    method = (cfg.method or "").strip().lower()

    # SAVE ATOMICALLY. Apostate saves straight into output_dir, so a kill
    # mid-save would leave a dir with a valid config.json and truncated
    # weights that every specialist would then LoRA-train from - the exact
    # hazard the study runners' staging solve fixes. Same solve here: stage,
    # then replace. A kill at any point leaves either nothing or the
    # complete checkpoint. (It also sidesteps KCRN's refusal to write into a
    # non-empty output dir: the staging dir is always fresh.)
    final_dir = cfg.output_dir
    staging = final_dir + ".staging"
    if os.path.exists(staging):
        shutil.rmtree(staging, ignore_errors=True)
    cfg.output_dir = staging

    if method == "diode":
        # Diode edits the per-layer dense MLP (gate/up/down), which
        # Qwen2-MoE layers expose as Qwen2MoeMLP - MoE-safe without the
        # compatibility patch, which it does not call itself.
        from .core.diode import fit_and_bake
        fit_and_bake(cfg)
    elif method == "kcrn":
        # KCRN edits weight writers through ModelBundle, which knows nothing
        # about packed 3-D expert tensors - the MoE shim must be applied
        # first, or Qwen2-MoE shared/packed experts are missed entirely.
        from .core.moe_compat import apply_model_bundle_patches
        apply_model_bundle_patches()
        from .core.kcrn_runner import run
        run(cfg)
    else:
        raise ValueError(
            f"apostate method must be diode | kcrn, got {method!r}")

    if os.path.exists(final_dir):
        shutil.rmtree(final_dir, ignore_errors=True)
    os.replace(staging, final_dir)

    # The reports were written while output_dir pointed at the staging dir;
    # the checkpoint contract says the FINAL dir, so the proof artifacts
    # must name it. (diode_report.json carries no output_dir key - the
    # other two do.)
    for report_name in ("kcrn_report.json", "apostate_config.json"):
        path = os.path.join(final_dir, report_name)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)
            if isinstance(doc, dict):
                doc["output_dir"] = final_dir
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(doc, fh, indent=2)
                    fh.write("\n")
        except (OSError, ValueError):
            pass

    return final_dir


def main(argv=None) -> int:
    """CLI entry for the SUBPROCESS boundary - see the module docstring."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="ms_moe_maker.abliterate.apostate.abliterate",
        description="Run one headless apostate ablation to completion.")
    parser.add_argument("--settings", required=True,
                        help="path to a JSON file of Apostate fields")
    args = parser.parse_args(argv)

    with open(args.settings, encoding="utf-8") as fh:
        data = json.load(fh)
    run_apostate(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
