# CLI Reference

Validated against commit/tag: main (unreleased)

The command surface. Prose goes to stderr; `--json` puts JSON Lines events on
stdout for machine consumers. Commands: `init`, `describe`, `validate`, `build`,
`smoke`, `eval`, `corpus`, `export`, `bundle`.

## Commands

### `init`

Generate a starter recipe.

```bash
ms-moe-maker init > recipe.yaml
ms-moe-maker init --template code > recipe.yaml    # code | dnd | math | culinary
ms-moe-maker init -o recipe.yaml                   # write to a file instead of stdout
ms-moe-maker init --defaults-template              # write ~/.msmoe/defaults.yaml
```

### `describe`

Print the box: tiers, templates, corpus kinds, eval modes, overrun policies,
the knob glossary, defaults, and stage vocabulary. Zero side effects, JSON on
stdout.

This is the contract a front-end builds from, which is why vocabularies live
here rather than being hardcoded anywhere: `eval_modes` and
`overrun_policies` are legal values for `eval.mode` and
`budget.teacher_overrun`, `events` is the event vocabulary emitted under
`--json`, and `stages` publishes the pipeline stage rows in execution order.

Each `stages` row includes:

- `id`
- `label`
- `artifact` (or `null`)
- `optional` (whether the stage may be absent on a valid build)
- `parameter` (for templated rows like `finetune.{expert}`)

Adding values/rows is additive — consumers should ignore unknown ones.
Removing or renaming existing ones is breaking for integrations.

```bash
ms-moe-maker describe
```

### `validate`

Check a recipe's structure and the box's ability to honour it. No GPU, no
network.

```bash
ms-moe-maker validate recipe.yaml
```

### `build`

Resolve and run the pipeline.

```bash
ms-moe-maker build recipe.yaml             # full build
ms-moe-maker build recipe.yaml --plan      # resolve everything, run nothing (no GPU)
ms-moe-maker build recipe.yaml --dryrun    # real build on the smallest rung (needs torch)
ms-moe-maker build recipe.yaml --json      # JSON Lines events on stdout
ms-moe-maker build recipe.yaml --force     # redo stages whose artifacts exist
ms-moe-maker build recipe.yaml --defaults /path/defaults.yaml
```

### `smoke`

Prove the exported GGUF generates. Needs no ML stack.

```bash
ms-moe-maker smoke recipe.yaml
ms-moe-maker smoke recipe.yaml --tokens 64 --timeout 600
```

### `eval`

Measure the result. Exit codes: `0` no dead experts and everything measured,
`2` dead expert(s), `3` something could not be measured.

```bash
ms-moe-maker eval recipe.yaml --mode routing   # dead-expert check
ms-moe-maker eval recipe.yaml --mode quality   # generation vs held-out refs
ms-moe-maker eval recipe.yaml --mode experts   # did the specialists diverge
ms-moe-maker eval recipe.yaml                  # the recipe's eval.mode, or all
```

### `corpus`

Inspect the corpora on disk. With `--prune`, write a dominance-cleaned copy
(never in place).

```bash
ms-moe-maker corpus recipe.yaml
ms-moe-maker corpus recipe.yaml --prune --per-repo-cap 10
```

Exit codes: `0` clean, `1` recipe could not be parsed, `2` health findings
(single-repo dominance, duplicate rows, boilerplate reuse), `3` no corpora
on disk yet.

### `export`

GGUF export + smoke for an already-built MoE. Re-runs the export stage against
the router's output directory, so a build that skipped GGUF — no llama.cpp on
the box at the time — can be finished later, or the smoke re-run once
`llama-cli` lands.

```bash
ms-moe-maker export recipe.yaml
```

Fails with a pointer to `build` if there is no trained MoE to export.

### `bundle`

Freeze a recipe and everything needed to hand it to someone else.

A recipe is mostly sentinels meaning "you decide", so handing somebody
`recipe.yaml` hands them your intentions and *their* defaults — same file,
different model, no error anywhere. This resolves the recipe on THIS box and
writes the answers back into it, so there is nothing left for the far side to
decide.

```bash
ms-moe-maker bundle recipe.yaml
ms-moe-maker bundle recipe.yaml --with-data --deltas
```

`--deltas` folds the delta archive (base + adapters + trained router gate)
into the zip under `data/deltas/` and records its manifest in `bundle.json`,
so one file hands over the recipe AND the compact weights — the far box can
materialize straight out of the bundle.

It will not pretend about the part it cannot fix. Four fingerprint fields
have no recipe key at all — the three code-prompt lists and the `--dryrun`
flag — and they are printed by name every time, as well as written into the
manifest so the far side can diff them. See `knobs.UNPINNABLE`.

### `deltas`

Pack a finished build's compact form, or re-derive the trained MoE from it.

```bash
ms-moe-maker deltas recipe.yaml            # -> <output_root>/msmoe_deltas
ms-moe-maker deltas recipe.yaml --out DIR
ms-moe-maker deltas ./msmoe_deltas --materialize        # needs [train]
ms-moe-maker deltas ./msmoe_deltas --materialize --gguf
```

The archive is base + one LoRA adapter per expert + the trained router gate,
plus the provenance stamp and a stamped recipe, every file sha256-stamped in
the manifest. The specialists train at full width and save their adapters
beside the merged weights, so the archive holds the rank-r form of the same
weights the stitch splices. Packing is torch-free (safetensors' numpy API).

Materializing re-merges, re-stitches, verifies, and applies the archived
gates — and refuses before loading anything when the archive is tampered
(sha mismatch), its merge versions are unrecorded or not installed (peft /
transformers), or its stamped recipe no longer resolves to the recorded
`build_id` and base model.

Exit codes: `0` packed/materialized; `2` the run or archive is missing
something it needs (named in the message); `3` packing found no specialists
at all.

### `coil`

The closed search loop: build, eval routing, judge, nudge — each turn a new
stamped recipe under `coils/`, every decision in `coils/coil.json`.

```bash
ms-moe-maker coil recipe.yaml --target-enrichment 1.3
ms-moe-maker coil recipe.yaml --tighten-width 0.5 --enrichment-floor 1.2
ms-moe-maker coil recipe.yaml --target-enrichment 1.3 \
    --loop-adapters gdm32569/loopwise-qwen2.5-0.5b,hf/other --max-coils 5 --dryrun
```

Quality mode climbs `router.epochs` (cap 6.0) then `router_mix_total`
(cap 64k) until the enrichment target holds; size mode walks
`expert_ffn_width` down 1.0 → 0.5 → 0.25 → 0.125 while routing holds the
floor — the floor holding is the signal to tighten again, and the floor
breaking names the knee. The ladder is ordered cheapest-first because the
resume machinery makes the early rungs nearly free. `--loop-adapters`
appends the LAST rung: trained loopwise adapters, tried one per coil — each
replaces the base (unrolled via `loop.adapter`), so everything downstream
retrains. Dead experts or an unmeasured router stop the loop in either
mode; the source recipe is never edited; `coil.json` carries the
self-licking-ice-cream caveat beside the numbers.

### `loop-venv`

The managed loopwise environment: check it, report it, and — with `--make` —
create it. Never created behind the build's back; preflight names this
command when `loop: enabled` has no environment.

```bash
ms-moe-maker loop-venv            # check; exit 2 names the fix
ms-moe-maker loop-venv --make     # create ~/.msmoe/venvs/loopwise
ms-moe-maker loop-venv --make --venv-dir /data/venvs/loopwise
```

loopwise needs transformers ≥ 5.10, which is exactly why it gets its own
venv instead of the trainer's; `loop.python` in the recipe overrides the
managed path. `--venv-dir` creates the venv where you keep things and
REMEMBERS the location (one line in `~/.msmoe/loop-venv-dir`), so builds
resolve: `loop.python` → remembered location → the default.

### `llama-cpp`

The managed llama.cpp build: check both binaries, and — with `--make` —
clone and build wherever you say, from whichever repo and branch you name.

```bash
ms-moe-maker llama-cpp            # check; exit 2 names the fix
ms-moe-maker llama-cpp --make     # ggml-org/llama.cpp at ~/.msmoe/llama.cpp
ms-moe-maker llama-cpp --make --dir /your/kept/place \
    --repo shan18/llama.cpp --branch nemotron-academia --cpu
```

The export needs the converter AND llama-cli — a half-built llama.cpp ships
the GGUF unproven. `--dir` is remembered; the resolve ladder is recipe
`runtime.llama_cpp` → recorded build → `MSMOE_LLAMA_CPP` → search.

### `curves`

The training trajectories as an ASCII line chart: loss and lr **overlaid on
one grid with dual y-axes** (left = loss, right = lr — they live on
different scales, and pretending one axis could hold both is how charts
lie). Loss draws with the heavy box set, lr with the light set, `┼` marks
where they cross. One chart per specialist plus the router gate, rendered
from the `training_curve.jsonl` files the trainers write (one JSON line per
logging step, flushed as it goes — a killed run keeps every step it paid
for).

```bash
ms-moe-maker curves recipe.yaml   # loss + lr line chart, dual axes, per stage
```

On a real terminal the chart is **colored**: loss red, lr cyan, crossings
yellow, axis labels matching their series. Piped output (logs, `tee`) stays
plain bytes, `NO_COLOR` is honored, and `--json` never colors.

Exit 0 when at least one curve exists, exit 2 with the remedy when none do —
the recorder ships in this version, so the curves appear after the next
training run. No dependencies, deterministic output.

## Global flags

| Flag | Meaning |
| --- | --- |
| `--plan` | resolve config + stages, run nothing |
| `--dryrun` | real build on the smallest rung (needs torch) |
| `--json` | JSON Lines events on stdout, prose on stderr — **every verb**: build, validate, eval, smoke, corpus |
| `--force` | redo stages whose artifacts already exist |
| `--defaults PATH` | layer an explicit defaults file under the recipe |
| `--offline` | skip reachability checks (no network calls) |
| `--pipeline PATH` | fork a legacy pipeline script instead of the in-package builder |
| `--python PATH` | interpreter that runs the pipeline (for a separate torch venv) |
| `--pipeline-timeout N` | kill a `--pipeline` child that produces no output for N seconds (default: the manifest's stale window, 15 minutes) |
| `--target-steps N` | override `budget.target_steps` for THIS run (0 = the recipe's) |
| `--load-in-4bit` / `--no-load-in-4bit` | force 4-bit training on / off for this run |
| `--env-wins` | let exported `MSMOE_*` levers beat the recipe (default: the recipe wins; CLI flags beat both) |

## Environment

| Variable | Overrides |
| --- | --- |
| `HF_TOKEN` | Hugging Face token (also read from a `.env` next to the recipe) |
| `MSMOE_TIER` | hardware tier (nano / xavier / spark) |
| `MSMOE_BASE_MODEL` | base model id |
| `MSMOE_LORA_R` | LoRA rank |
| `MSMOE_LLAMA_CPP` | path to a llama.cpp checkout |
| `HF_HOME` | Hugging Face cache location |
| `MSMOE_TARGET_STEPS` | transport to the legacy `--pipeline` child; beats the recipe only with `--env-wins` |
| `MSMOE_LOAD_IN_4BIT` | fills in when the recipe is silent; beats an explicit recipe only with `--env-wins` |
| `MSMOE_AGENT_SAMPLES` | generated trace count; beats the recipe only with `--env-wins` |
| `MSMOE_DENSE_LAYERS` | comma-separated dense layer indices; beats the recipe only with `--env-wins` |
| `MSMOE_SMOKE_TIMEOUT` | GGUF smoke timeout; beats the recipe only with `--env-wins` |
| `MSMOE_DIRECT_LOAD` | router loads the skeleton via mmap streaming (lower peak memory) |
| `MSMOE_ROUTER_4BIT` | frozen router experts in nf4 (~28 GB), gate stays fp32 |
| `MSMOE_SKIP_DENSE_BACKWARD` | skip the dense-layer backward pass during router training |

See [Architecture](Architecture) for the stage list and the contracts.
