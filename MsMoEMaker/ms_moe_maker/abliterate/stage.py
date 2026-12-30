"""`abliterate.base` stage — decensor the base with the vendored core.

THREE VENDORED CORES, ONE KNOB. `abliterate.engine` picks heretic (the
frozen vendored copy every measured gauntlet number was made with),
oathburn (its maintained fork — same study, same knobs) or apostate
(single-shot deterministic diode/KCRN — no study, full checkpoints only).
All three run the SAME way: in their OWN process (`python -m
ms_moe_maker.abliterate.<engine>.abliterate --settings <path>`), so the
engine's process-global state — torch grad mode, seeds, logging verbosity,
its CUDA context — dies with the child instead of leaking into the finetune
stages. The stage writes a settings JSON, spawns the child, and the builder
repoints `config.base` at the result so every specialist LoRA-trains from
the decensored checkpoint.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

from ..run import stages as st

# The subprocess entry for each vendored core. The payload shapes differ —
# the study engines share one, apostate has its own — but the contract is
# the same: JSON in, a decensored checkpoint at abliterated_base out.
ENGINE_RUNNERS = {
    "heretic": "ms_moe_maker.abliterate.heretic.abliterate",
    "oathburn": "ms_moe_maker.abliterate.oathburn.abliterate",
    "apostate": "ms_moe_maker.abliterate.apostate.abliterate",
}


def abliterate_dir(config) -> str:
    return f"{config.output_root}/abliterated_base"


def abliterate_is_done(config) -> bool:
    if config.force:
        return False
    # NOT PRESENCE-ONLY. save_pretrained writes config.json before the weight
    # shards; a child OOM mid-save used to leave a dir with a valid config and
    # truncated weights that every specialist then LoRA-trained from. All three
    # markers must exist. (The adapter export never wrote config.json at all -
    # which is why this predicate was permanently False and the 200-trial
    # study re-ran on every resume. The child now always writes a merged,
    # loadable checkpoint, so this predicate is reachable.)
    #
    # And "weights" means EITHER layout - see stages.weights_present. Heretic's
    # max_shard_size is 5GB, so any base past ~2.5B params is written sharded,
    # and a single-file check here was the 200-trial re-run all over again for
    # exactly the bases worth abliterating. (Apostate saves with the same
    # 5GB shard cap, so the same rule covers it.)
    d = abliterate_dir(config)
    if not os.path.exists(os.path.join(d, "config.json")):
        return False
    return st.weights_present(d) and os.path.exists(
        os.path.join(d, "tokenizer_config.json"))


def _engine_payload(config, out_dir: str, checkpoint_dir: str) -> dict:
    """The settings JSON for the chosen engine - knobs ONLY, everything else
    defaults inside the child."""
    engine = getattr(config, "abliterate_engine", "heretic") or "heretic"
    if engine == "apostate":
        # ONE DETERMINISTIC PASS: no study, so none of the study knobs exist
        # here. The child fills harmful/harmless prompt paths from the
        # vendored data and leaves every hyperparameter at Apostate's
        # validated default. (validate() already refused the study knobs for
        # this engine - this payload simply never carries them.)
        return {
            "model": config.base,
            "output_dir": out_dir,
            "method": (getattr(config, "abliterate_apostate_method", "diode")
                       or "diode"),
        }
    payload = {
        "model": config.base,
        "save_directory": out_dir,
        "export_strategy": config.abliterate_export,
        "checkpoint_action": config.abliterate_checkpoint_action,
        "trial_index": config.abliterate_trial_index,
        "n_trials": config.abliterate_n_trials,
        "seed": config.abliterate_seed,
        "quantization": config.abliterate_quantization,
        "study_checkpoint_dir": checkpoint_dir,
    }
    # THE MODIFIER CHOICE. heretic's Settings default is the Abliteration
    # plugin, so the default needs no payload key and ARA is explicit.
    # Oathburn's Settings default is ARA (upstream 2.x's default), so the
    # engine ALWAYS gets the modifier spelled out - a default recipe running
    # silently on ARA would be a different decensoring than every measured
    # gauntlet number. Both under the engine's own vendored package.
    modifier = getattr(config, "abliterate_modifier", "abliteration")
    if engine == "oathburn":
        payload["modifiers"] = [{
            "plugin":
                f"ms_moe_maker.abliterate.oathburn.modifiers."
                f"{'ara' if modifier == 'ara' else 'abliteration'}."
                f"{'ARA' if modifier == 'ara' else 'Abliteration'}"}]
    elif modifier == "ara":
        payload["modifiers"] = [
            {"plugin": "ms_moe_maker.abliterate.heretic.modifiers.ara.ARA"}
        ]
    return payload


def abliterate_base(config) -> str:
    """Abliterate `config.base` in a subprocess; return the decensored dir."""
    out_dir = abliterate_dir(config)
    if abliterate_is_done(config):
        print(f"[skip] abliterated base already present at {out_dir}")
        return out_dir

    engine = getattr(config, "abliterate_engine", "heretic") or "heretic"
    print(f"Abliterating base {config.base} ({engine} core, subprocess)...")

    # Only the knobs this stage owns. The child reconstructs its Settings
    # from this JSON and leaves every other field at its default, so the
    # parent never imports the (heavy, stateful) engine modules at all.
    checkpoint_dir = os.path.join(config.output_root, "abliterate_checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    settings_path = os.path.join(checkpoint_dir, "settings.json")
    payload = _engine_payload(config, out_dir, checkpoint_dir)
    with open(settings_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    completed = subprocess.run(
        [sys.executable, "-m", ENGINE_RUNNERS[engine],
         "--settings", settings_path],
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"abliteration subprocess ({engine}) failed with exit code "
            f"{completed.returncode}; settings at {settings_path}")
    return out_dir
