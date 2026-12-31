# Architecture

Validated against commit/tag: main (unreleased)

The pipeline that turns a recipe into a stitched Mixture-of-Experts GGUF.

## Stage list

Stages run in order; each is an independent module with a disk-artifact resume
check. The ids are a public contract — the JSON event stream and the manifest
key off them.

1. `preflight` — check the box: torch, disk, base model, llama.cpp.
2. `loop.apply` — *optional*. Unroll a trained loopwise adapter into a plain
   base at `{output_root}/looped_base` and repoint the build at it. The
   adapter's own base wins; the unroll refuses approximate input injections.
3. `abliterate.base` — *optional*. Decensor the base with a vendored core —
   heretic (the measured default), oathburn (its maintained fork, same study)
   or apostate (single-shot deterministic diode/KCRN) — in its own subprocess,
   chosen by `abliterate.engine`.
4. `loop.probe` — *optional*. Measure the base's layer redundancy with
   loopwise, frozen weights, out of process: the verdict and the recommended
   loop config land in `loop_probe.json` / `loop_probe.md`. The base never
   changes — the training itself is the `loop-train` verb, not a stage.
5. `data.corpus` — collect each expert's corpus (stack / hf / gh / local).
6. `data.synth` — generate synthetic corpora (tools + reasoning experts).
7. `finetune.{expert}` — LoRA-tune each specialist on its corpus.
8. `gate.experts` — advisory: did the specialists diverge, and can a router tell
   them apart?
9. `stitch` — splice the specialists into a `Qwen2Moe` skeleton (streaming, one
   shard in memory at a time).
10. `router` — train only the router gate weights on a stratified expert mix,
    then fit the gate's temperature on held-out rows — one scalar, baked as
    a plain weight rescale, with the before/after ECE in
    `router_calibration.json`.
11. `export.gguf` — convert to GGUF via llama.cpp and smoke-test it.

## Modules

| Module | Role |
| --- | --- |
| `config/` | recipe dataclasses + parse + validate; pipeline resolution and knobs |
| `run/` | the builder, the stage vocabulary/plan, preflight |
| `train/` | LoRA specialist training, router training, gate calibration, curves |
| `moe/` | the streaming stitcher + provenance |
| `eval/` | the harness: routing / quality / expert-divergence measurement |
| `deltas/` | the compact archive (pack / materialize) |
| `coil/` | the closed search loop (ladder, judge, account) |
| `loop/` | loopwise integration: probe, apply (unroll), train (uptrain driver), venv doorman |
| `abliterate/` | vendored decensor cores: heretic, oathburn (fork), apostate (diode/KCRN) |
| `box/` | `describe` (the published contract), dotenv, tiers/templates |
| `cli/` | one module per verb; `__main__.py` keeps argparse + the dispatch table |
| `bundle.py` | recipe stamping and the handoff zip |
| `llama_cpp.py` | the managed llama.cpp build |

## Contracts

- **Stage ids** are stable; renaming one is a breaking change.
- **The manifest** (`msmoe-run.json` in the output root) is the interface
  between the pipeline and viewers. Additive fields don't bump schema.
- **Run recipe copy** is preserved beside the manifest as
  `msmoe-recipe.<source-suffix>` (for example `.yaml` or `.json`).
- **`--json`** emits one JSON object per line on stdout; prose goes to stderr.
- **`recipe_id`** identifies the recipe as written; **`build_id`** identifies the
  resolved build (recipe + defaults + box).

## Stage vocabulary publishing (`describe.stages`)

The stage contract is also published by `describe` so integrations can render
pipeline shape without hardcoding internal lists.

`describe.stages` returns ordered rows with:

- `id`
- `label`
- `artifact`
- `optional`
- `parameter` (for templated rows)

For example, `finetune.{expert}` is published once as a template row, and
consumers expand it using `parameter: "expert"`.

## Stage artifact paths in manifests

Builder stages operate with absolute paths internally. Runner manifest writes
store stage artifacts relative to the run directory, which keeps manifests
portable when runs are moved, copied, or mounted under different prefixes.

Treat `manifest.stage(<id>).artifact` as a run-relative path when present.

## Design invariants

- **The source kind decides the collector, not the expert name.** A `hf` expert
  named `powershell` downloads from Hugging Face; it is never stack-scanned.
- **Hand-assigned experts, no dead ones by construction.** A dead expert is one
  the router never routes to — measured as routing enrichment, not text quality.
- **A silent wrong-but-plausible artifact is worse than a loud failure.** The
  stitch is verified bit-for-bit against its sources before the router trains.
- **`abliterate.base` is a subprocess**, so the engine's torch global state
  (grad mode, seeds, VRAM) can never leak into the finetune stages — whichever
  of the three vendored cores `abliterate.engine` names.
