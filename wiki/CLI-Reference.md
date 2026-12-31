# CLI Reference

Validated against commit/tag: main (unreleased)

The command surface. Prose goes to stderr; `--json` puts JSON Lines events on
stdout for machine consumers. Commands: `init`, `describe`, `validate`, `build`,
`smoke`, `eval`, `corpus`, `export`, `bundle`, `deltas`, `coil`, `curves`,
`loop-venv`, `loop-train`, `llama-cpp`.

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
    --loop-adapters runs/x/loop_adapter,runs/y/loop_adapter --max-coils 5 --dryrun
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
self-licking-ice-cream caveat beside the numbers. Adapters on the rung must
be injection-none trained (`loop-train`'s contract): the apply stage refuses
approximate unrolls, so a gated-injection adapter like the published
`gdm32569` one is refused there.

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
resolve: `loop.python` → remembered location → the default. The venv also
carries `datasets` (loop-train's data loader) since this version; an older
venv gets the exact pip line from loop-train's refusal.

### `loop-train`

The middle age of the `loop:` block: train the loop the probe recommended.
Reads the best candidate out of `loop_probe.json`, clones the loopwise repo
(the training script ships only there — `--dir`/`--repo`/`--branch` pin it,
default `~/.msmoe/loopwise`, remembered), and runs the published loopwise
training recipe out of process in the loop venv. Refuses with the remedy on
every missing prerequisite: no venv (`loop-venv --make`), no `datasets` (one
pip line), no probe (run the build first).

```bash
ms-moe-maker loop-train recipe.yaml             # probe's pick, recipe's base
ms-moe-maker loop-train recipe.yaml --steps 4000 --seed 42
ms-moe-maker loop-train recipe.yaml --model runs/x/abliterated_base
                                                # loop the decensored base;
                                                #   then set abliterate off
ms-moe-maker loop-train recipe.yaml --smoke     # tiny random model, CPU, no
                                                #   download: checks venv + clone
```

The adapter lands at `{output_root}/loop_adapter` with a `loop_train.json`
record (recipe, config, exact command, clone commit) and a
`training_curve.jsonl` the `curves` verb draws. One constraint is hard:
`--injection none`, always — the only kind that unrolls EXACTLY, which the
apply stage requires. Set `loop.adapter` to the result and `probe: false`,
then rebuild; when the base was a local (already decensored) checkpoint, set
`abliterate.enabled: false` too, so the decensor never runs twice.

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

The training trajectories as an ASCII chart with two y-axes: loss on the
left, lr on the right — one chart per specialist, the router gate, and a
trained loop, rendered from the `training_curve.jsonl` files the trainers
write (one JSON line per logging step, flushed as it goes — a killed run
keeps every step it paid for). The renderer's language is deliberate:

- loss draws square-cornered (red on a terminal), lr round-cornered (cyan)
- an edge both curves traverse draws heavy, in gold — the shared run
- a perpendicular straight crossing draws double-struck on loss's axis
  (`╫` / `╪`), magenta
- a corner kiss (both curves in one cell, no shared edge) draws `✜`, green
- a shared entry runs in as a visible `━`; every curve runs out to the right
  edge, so nothing ends in a stub

```bash
ms-moe-maker curves recipe.yaml   # loss + lr line chart, dual axes, per stage
```

Deterministic: the same entries produce the same bytes, pinned by tests.
Colors appear only on a real terminal, `NO_COLOR` is honored, and piped
output (logs, `tee`) or `--json` stays plain bytes.

Exit 0 when at least one curve exists, exit 2 with the remedy when none do —
the recorder ships in this version, so the curves appear after the next
training run. No ML dependencies.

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
