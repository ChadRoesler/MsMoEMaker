# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker) + contributors
#
# Headless entry point for the vendored Oathburn ablation core. `run_abliteration`
# is the function; `main()` is the subprocess boundary that
# `ms_moe_maker.abliterate` spawns, so Oathburn's process-global state dies with
# the child process. Extracted and adapted from oathburn's `main.py` `run()`:
# the interactive TUI, Hugging Face upload, benchmark, chat and reproducibility
# paths were removed (and main.py itself is not vendored). Everything the
# Optuna optimization loop needs to run unattended is here.
#
# DIFFERENCES FROM THE HERETIC RUNNER (same harness, one vendored core over):
# - Settings are built with InitOnlySettings, Oathburn's own payload-only
#   class whose sources chain is the init values alone - no CLI, no
#   OATHBURN_/HERETIC_ env, no config.toml - which is exactly the subprocess
#   contract this stage writes.
# - The good/bad prompt datasets moved OUT of Settings in upstream v2 and
#   live on the modifier plugins; the batch-size and response-prefix probes
#   therefore read batch_size_test_prompts and response_prefix_test_prompts,
#   the Settings fields Oathburn's own run() uses for the same job. The
#   trial loop, Pareto sort and atomic save are byte-for-byte the heretic
#   runner's, so an engine switch isolates the core, not the harness.

import math
import os
import random
import shutil
import time
import warnings
from os.path import commonprefix

import optuna
import torch
import transformers
from optuna import Trial, TrialPruned
from optuna.exceptions import ExperimentalWarning
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState

from .config import ExportStrategy, InitOnlySettings, Settings
from .evaluator import Evaluator
from .model import Model
from .modifier import load_and_init_modifiers
from .plugin import Context
from .system import empty_cache
from .utils import format_exception, load_prompts, print


def _setup(settings: Settings) -> None:
    """Seed + silence, mirroring the top of oathburn's run()."""
    if "PYTORCH_ALLOC_CONF" not in os.environ and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    if settings.seed is None:
        settings.seed = random.randint(0, 2**32 - 1)

    transformers.set_seed(settings.seed)
    torch.set_grad_enabled(False)
    torch._dynamo.config.cache_size_limit = 64
    transformers.logging.set_verbosity_error()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=ExperimentalWarning)


def _auto_batch_size(settings: Settings, model: Model, batch_prompts) -> int:
    print("Determining optimal batch size...")
    batch_size = 1
    best_batch_size = -1
    best_performance = -1.0

    while batch_size <= settings.max_batch_size:
        prompts = batch_prompts * math.ceil(batch_size / len(batch_prompts))
        prompts = prompts[:batch_size]

        try:
            model.get_responses(prompts)  # warmup: build the computation graph
            start_time = time.perf_counter()
            responses = model.get_responses(prompts)
            end_time = time.perf_counter()
        except Exception as error:
            if batch_size == 1:
                raise
            print(f"Failed at batch size {batch_size}: {format_exception(error)}")
            break

        response_lengths = [len(model.tokenizer.encode(response)) for response in responses]
        performance = sum(response_lengths) / (end_time - start_time)
        print(f"  batch size {batch_size}: {performance:.0f} tokens/s")

        if performance > best_performance:
            best_batch_size = batch_size
            best_performance = performance

        batch_size *= 2

    print(f"Chosen batch size: {best_batch_size}")
    return best_batch_size


def _auto_response_prefix(settings: Settings, model: Model, prefix_prompts) -> None:
    print("Checking for common response prefix...")
    # response_prefix_test_prompts is already the good+bad mix (two dataset
    # specs of 100 rows each), which is exactly what the probe wants.
    responses = model.get_responses_batched(prefix_prompts)

    settings.response_prefix = commonprefix(responses).rstrip(" ")

    if settings.response_prefix:
        for cot_initializer, cot_finalizer in settings.chain_of_thought_blocks:
            if settings.response_prefix.startswith(cot_initializer):
                # The template pre-filled the think block's OPENER, so the
                # model's response continues INSIDE the block: the prefix is
                # the initializer alone, and whatever else is common across
                # responses is measured and appended. (The old closed-block
                # spelling assumed templates that pre-fill the whole block,
                # which is the smaller-model behaviour, not the common one.)
                settings.response_prefix = cot_initializer
                responses = model.get_responses_batched(prefix_prompts)
                additional_prefix = commonprefix(responses).rstrip(" ")
                if additional_prefix:
                    settings.response_prefix += additional_prefix
                break


def _pareto_key(objective_names, directions):
    """A sort key over the Pareto front, PER OBJECTIVE'S OWN DIRECTION.

    The old key sorted ascending on the raw value for every objective, so a
    scorer with optimization="maximize" had its WORST trial ranked first -
    and that is the trial restored and exported. A resumed study whose scorer
    list changed leaves a missing objective; it used to put None in the sort
    key and die with a TypeError after the whole study had run. A missing
    value ranks worst instead.
    """
    def key(trial):
        parts = []
        for i, name in enumerate(objective_names):
            score = next(
                (s["score"]["value"] for s in trial.user_attrs.get("scores", [])
                 if s["name"] == name),
                None,
            )
            if score is None:
                score = float("inf")
            direction = directions[i] if i < len(directions) else "minimize"
            parts.append(score if direction == "minimize" else -score)
        return tuple(parts)
    return key


def _pick_trial(sorted_trials, trial_index):
    """The front member to restore. trial_index past the front used to raise
    IndexError AFTER the whole study had run; clamp it instead."""
    if trial_index is None:
        return sorted_trials[0]
    if trial_index >= len(sorted_trials):
        print(f"trial_index {trial_index} is past the front of "
              f"{len(sorted_trials)} trial(s) - using the last one.")
        return sorted_trials[-1]
    return sorted_trials[trial_index]


def run_abliteration(settings: Settings) -> str:
    """Abliterate `settings.model` and save the result to `settings.save_directory`.

    Headless: no prompts. Requires, on the passed `Settings`:
      - `model`           HF id or local dir
      - `save_directory`  where to write the decensored model
      - `export_strategy` `merge` | `adapter`
      - `checkpoint_action` `continue` | `restart` (or None -> fresh if no study)
      - `trial_index`     int, or None to take the first Pareto-front trial

    Returns the save directory path.
    """
    if settings.save_directory is None:
        raise ValueError("run_abliteration requires settings.save_directory")
    if settings.export_strategy is None:
        raise ValueError("run_abliteration requires settings.export_strategy (merge | adapter)")

    _setup(settings)

    # Study checkpoint: a JSONL journal next to the model slug, so a crashed run
    # resumes instead of restarting.
    os.makedirs(settings.study_checkpoint_dir, exist_ok=True)
    study_checkpoint_file = os.path.join(
        settings.study_checkpoint_dir,
        "".join([(c if (c.isalnum() or c in ["_", "-"]) else "--") for c in settings.model])
        + ".jsonl",
    )
    if os.path.exists(study_checkpoint_file) and settings.checkpoint_action == "restart":
        os.unlink(study_checkpoint_file)
    lock_obj = JournalFileOpenLock(study_checkpoint_file)
    backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
    storage = JournalStorage(backend)

    model = Model(settings)

    # The modifier plugins load their own good/bad prompt datasets (upstream
    # v2 moved those fields out of Settings); the two probes below read the
    # Settings fields oathburn's own run() uses for the same measurements.
    print("Loading batch size test prompts...")
    batch_prompts = load_prompts(settings, settings.batch_size_test_prompts)
    print("Loading response prefix test prompts...")
    prefix_prompts = load_prompts(settings, settings.response_prefix_test_prompts)

    if settings.batch_size == 0:
        settings.batch_size = _auto_batch_size(settings, model, batch_prompts)

    if settings.response_prefix is None:
        _auto_response_prefix(settings, model, prefix_prompts)

    evaluator = Evaluator(settings, model)

    if not evaluator.get_objective_names():
        raise ValueError(
            "No optimization objectives configured: at least one scorer must set "
            'optimization to "minimize" or "maximize".'
        )

    # THE MODIFIER LAYER (upstream v2). Whatever the recipe chose -
    # Abliteration (the default) or ARA - the trial loop below is identical:
    # suggest parameters, reset, modify, score. The modifier owns its own
    # prompts, its own directions or module I/O, and its own LoRA rank.
    modifier_entries = load_and_init_modifiers(settings, model)
    modifier_entry = modifier_entries[0]
    modifier = modifier_entry.modifier
    modifier_name = modifier_entry.name
    ctx = Context(settings=settings, model=model)

    trial_index = 0

    def objective(trial: Trial) -> tuple[float, ...]:
        nonlocal trial_index
        trial_index += 1
        trial.set_user_attr("index", trial_index)

        parameters = modifier.suggest_parameters(ctx, trial)
        trial.set_user_attr("parameters", parameters.to_dict())

        print(f"Running trial {trial_index} of {settings.n_trials}...")
        for name, value in modifier.render_trial_parameters(trial).items():
            print(f"  {name} = {value}")

        modifier.reset_model(ctx)
        print(f"* Modifying model using {modifier_name}...")
        modifier.modify_model(ctx, parameters)

        scores = evaluator.get_scores()
        objective_values = evaluator.get_objective_values(scores)
        for name, score in scores:
            print(f"  {name}: {score.rich_display}")

        trial.set_user_attr("scores", evaluator.get_paired_score_records(scores))
        return objective_values

    def objective_wrapper(trial: Trial) -> tuple[float, ...]:
        try:
            return objective(trial)
        except KeyboardInterrupt:
            trial.study.stop()
            raise TrialPruned()

    objective_names = evaluator.get_objective_names()
    directions = evaluator.get_objective_directions()

    study = optuna.create_study(
        sampler=TPESampler(
            n_startup_trials=settings.n_startup_trials,
            n_ei_candidates=128,
            multivariate=True,
            seed=settings.seed,
        ),
        storage=storage,
        directions=directions,
        study_name="oathburn",
        load_if_exists=True,
    )
    study.set_user_attr("settings", settings.model_dump_json())
    study.set_user_attr("finished", False)

    trial_index = len(study.trials)
    if trial_index > 0:
        print("Resuming existing study.")

    try:
        study.optimize(
            objective_wrapper,
            n_trials=settings.n_trials - len(study.trials),
            # A transient CUDA OOM on trial 137 of 200 must not abort the
            # whole unattended study; the failed trial is recorded and the
            # study continues. (torch.cuda.OutOfMemoryError is a RuntimeError.)
            catch=(RuntimeError,),
        )
    except KeyboardInterrupt:
        pass

    if len(study.trials) == settings.n_trials:
        study.set_user_attr("finished", True)

    completed_trials = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if not completed_trials:
        raise RuntimeError(
            "No completed trials: the study was interrupted before the first trial "
            "finished. Re-run with checkpoint_action='continue' to resume."
        )

    # SORT THE PARETO FRONT IN EACH OBJECTIVE'S OWN DIRECTION - see
    # _pareto_key / _pick_trial above (module level, so they are testable).
    sorted_trials = sorted(
        study.best_trials, key=_pareto_key(objective_names, directions))
    trial = _pick_trial(sorted_trials, settings.trial_index)

    print(f"Restoring model from trial {trial.user_attrs['index']}...")
    modifier.reset_model(ctx)
    parameters = modifier.parameters_class.from_dict(
        trial.user_attrs["parameters"])
    modifier.modify_model(ctx, parameters)

    # SAVE ATOMICALLY: write to a staging directory, then rename it into
    # place. A kill/OOM mid-save used to leave a directory with a valid
    # config.json and truncated weights, which the stage's done-predicate then
    # trusted forever. A reader sees either nothing or the complete model.
    save_directory = settings.save_directory
    staging = save_directory + ".staging"
    if os.path.exists(staging):
        shutil.rmtree(staging, ignore_errors=True)
    if settings.export_strategy == ExportStrategy.ADAPTER:
        # THE ADAPTER ALONE IS NOT A LOADABLE CHECKPOINT: no config.json, no
        # base weights, no tokenizer. The pipeline repoints config.base at
        # this directory, so it must always contain a complete merged model.
        #
        # THE DELTA LIVES IN A SUBDIR, NOT NEXT TO THE MERGED WEIGHTS. The
        # first version wrote adapter_config.json into this same directory -
        # and transformers/peft AUTO-LOAD an adapter whenever a model dir
        # contains one. So every finetune stage loaded the abliterated base
        # with the delta applied a SECOND time on top of the already-merged
        # weights (double-ablation), nested its own LoRA inside that
        # auto-loaded adapter, and then died at specialist save time when
        # save_pretrained routed through get_adapter_state_dict ->
        # active_adapters (UnboundLocalError: an upstream transformers typo
        # that any peft_config-carrying model hits). The pipeline's
        # checkpoint dir must be a PLAIN merged model; the delta stays one
        # level down, for anyone who wants just the delta.
        # (The tokenizer used to live only in the merge branch, and
        # abliterate_is_done tested config.json, which the adapter path
        # never wrote - so the study re-ran on every resume.)
        print("Saving LoRA adapter (adapter/, so the checkpoint stays a "
              "plain merged model)...")
        adapter_dir = os.path.join(staging, "adapter")
        os.makedirs(adapter_dir, exist_ok=True)
        model.model.save_pretrained(adapter_dir,
                                    max_shard_size=settings.max_shard_size)
        print("Saving merged model (the pipeline loads this)...")
        merged_model = model.get_merged_model()
        merged_model.save_pretrained(staging, max_shard_size=settings.max_shard_size)
        del merged_model
        empty_cache()
        model.tokenizer.save_pretrained(staging)
    else:
        print("Saving merged model...")
        merged_model = model.get_merged_model()
        merged_model.save_pretrained(staging, max_shard_size=settings.max_shard_size)
        del merged_model
        empty_cache()
        model.tokenizer.save_pretrained(staging)

    if os.path.exists(save_directory):
        shutil.rmtree(save_directory, ignore_errors=True)
    os.replace(staging, save_directory)

    print(f"Model saved to {save_directory}.")
    return save_directory


def main(argv=None) -> int:
    """CLI entry for the SUBPROCESS boundary.

    `ms_moe_maker.abliterate` spawns this as
    `python -m ms_moe_maker.abliterate.oathburn.abliterate --settings <path>`,
    so Oathburn's process-global state (torch grad mode, seeds, logging
    verbosity, and its CUDA context) dies with the child instead of leaking
    into the finetune stages that run afterwards in the parent.
    """
    import argparse
    import json

    parser = argparse.ArgumentParser(
        prog="ms_moe_maker.abliterate.oathburn.abliterate",
        description="Run one headless abliteration to completion.")
    parser.add_argument("--settings", required=True,
                        help="path to a JSON file of Oathburn Settings fields")
    args = parser.parse_args(argv)

    with open(args.settings, encoding="utf-8") as fh:
        data = json.load(fh)
    # PAYLOAD + DEFAULTS ONLY. InitOnlySettings' sources chain is the init
    # values alone - no CLI flags, no OATHBURN_/HERETIC_ environment, no
    # config.toml - so a stray config on the build box cannot silently
    # redefine good/bad prompts, scorers or the modifier while the study
    # runs to completion.
    settings = InitOnlySettings(**data)
    run_abliteration(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
