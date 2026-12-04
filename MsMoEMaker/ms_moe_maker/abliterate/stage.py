"""`abliterate.base` stage — decensor the base with the vendored Heretic core.

The Heretic core runs in its OWN process (`python -m
ms_moe_maker.abliterate.heretic.abliterate`), so its process-global state — torch grad
mode, seeds, logging verbosity, and its CUDA context — dies with the child
instead of leaking into the finetune stages. The stage writes a settings JSON,
spawns the child, and the builder repoints `config.base` at the result so every
specialist LoRA-trains from the decensored checkpoint.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

from ..run import stages as st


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
    # exactly the bases worth abliterating.
    d = abliterate_dir(config)
    if not os.path.exists(os.path.join(d, "config.json")):
        return False
    return st.weights_present(d) and os.path.exists(
        os.path.join(d, "tokenizer_config.json"))


def abliterate_base(config) -> str:
    """Abliterate `config.base` in a subprocess; return the decensored dir."""
    out_dir = abliterate_dir(config)
    if abliterate_is_done(config):
        print(f"[skip] abliterated base already present at {out_dir}")
        return out_dir

    print(f"Abliterating base {config.base} (Heretic core, subprocess)...")

    # Only the knobs this stage owns. The child reconstructs a Heretic Settings
    # from this JSON and leaves every other field at its default, so the parent
    # never imports the (heavy, stateful) Heretic modules at all.
    checkpoint_dir = os.path.join(config.output_root, "abliterate_checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    settings_path = os.path.join(checkpoint_dir, "settings.json")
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
    # THE MODIFIER CHOICE. Default (abliteration) needs no payload key - the
    # Settings default is the Abliteration plugin. ARA is explicit: the
    # recipe opted in, so the payload overrides the modifiers list.
    if getattr(config, "abliterate_modifier", "abliteration") == "ara":
        payload["modifiers"] = [
            {"plugin": "ms_moe_maker.abliterate.heretic.modifiers.ara.ARA"}
        ]
    with open(settings_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    completed = subprocess.run(
        [sys.executable, "-m", "ms_moe_maker.abliterate.heretic.abliterate",
         "--settings", settings_path],
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"abliteration subprocess failed with exit code "
            f"{completed.returncode}; settings at {settings_path}")
    return out_dir
