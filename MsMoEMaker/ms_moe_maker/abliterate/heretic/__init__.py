"""Vendored ablation core from p-e-w/heretic (AGPL-3.0-or-later).

Slimmed to the pieces a headless in-process abliteration stage needs:
`config` (pydantic Settings), `model` (loading + LoRA-delta ablation),
`evaluator` (Optuna objective scoring), `scorer` + `scorers` (KeywordRate /
KLDivergence), `plugin` (plugin loading), `utils` (prompt loading / trial
params), `system.empty_cache`, and the headless `abliterate.run_abliteration`.

Dropped upstream: the interactive TUI (questionary), the lm-eval benchmark
suite, Hugging Face upload, reproducibility/archival machinery, the residual
geometry/plotting research module (`analyzer`), multimodal dispatch
(AutoModelForImageTextToText), and the reproducibility helpers.

The v2 modifier layer WAS jammed in (modifier.py + modifiers/: Abliteration
and ARA) - upstream's architecture, with this pipeline's default kept on
Abliteration; a recipe opts into ARA with `abliterate.modifier: ara`.

The headless entry point is `ms_moe_maker.abliterate.heretic.abliterate.run_abliteration`.

Ports from upstream v2 (kept in sync with p-e-w/heretic where the trim allows):
- the modifier plugin layer (`modifier.py`, `modifiers/abliteration.py`,
  `modifiers/ara.py`) - the trial loop drives whichever modifier the recipe
  chose: suggest, reset, modify, score
- `check_model_resident` (fail fast on offloaded weights)
- `_zero_lora_weights` (reproducible adapter exports)
- `get_module_io` / `get_module_io_batched` (ARA's objective)
- system-role detection/folding + fixed-date chat templates (Gemma/gpt-oss)
- `chain_of_thought_blocks` (initializer/finalizer pairs, v2 naming)
"""
