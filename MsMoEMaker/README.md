# Ms.MoE Maker

**Manually-Specified Mixture of Experts.** Five deliberate experts instead of a
hundred lottery tickets.

The design thesis is the inverse of a frontier MoE. Instead of training many
experts and hoping specialisation emerges — then fighting dead and collapsed
experts with a load-balancing auxiliary loss — you *hand-assign* the domains.
Every expert has a guaranteed constituency, so none of them can go dead,
because none of them was speculative.

The corollary is what makes it maintainable by one person: because each expert
does exactly one thing, you can retrain **one** and re-splice without touching
the others:

```bash
ms-moe-maker build recipe.yaml --only shell
```

That retrains `shell`, leaves every other specialist alone, and then
re-stitches, re-trains the router and re-exports — because all three of those
belong to the expert that changed. Deleting a specialist directory by hand does
*not* do this: the expert retrains, but the skeleton is only restitched when it
can tell its specialists moved under it, which is what `--only` guarantees.

> Not a coding model. A coding model shaped like *your* stack.

The real product is the factory, not the model. Swap the expert list and
someone else gets their own Ms.MoE build.

---

## Install

```bash
pip install ms-moe-maker            # recipe-side: describe, validate, plan
pip install ms-moe-maker[train]     # on the box that actually builds
```

The base install depends only on `pyyaml`, and that is the point:
`ms-moe-maker validate` and `build --plan` run on a laptop with no GPU, so you
can check a recipe and estimate cost before going near a machine that can run
it. Every torch import in the package is inside a function, so the base install
imports cleanly.

`[train]` adds torch, transformers, datasets, safetensors, accelerate, peft and
trl — everything the build stages actually touch. The stitcher is vendored, so
there is nothing else to check out alongside it.

### Who needs which

The machine that *trains* does not have to be the machine you *use*. Rent a GPU
for the expensive part, or have someone hand you the specialists, and the rest
still works:

| You have | Install | What runs |
| --- | --- | --- |
| A recipe | `ms-moe-maker` | `init`, `validate`, `describe`, `build --plan` |
| A finished MoE or GGUF | `ms-moe-maker` | ...and **`export`** and **`smoke`** |
| Specialists someone trained | `ms-moe-maker[train]` | ...and `stitch`, `router`, `eval` |
| A box with a GPU | `ms-moe-maker[train]` | the whole build |

The second row is the one worth knowing about. `smoke` shells out to llama.cpp
and imports nothing but the standard library, so a person handed a finished MoE
or GGUF can still **prove it generates** with no ML stack installed. Release CI
asserts that, so it stays true.

## Quick start

```bash
# Start from nothing
ms-moe-maker init > recipe.yaml
ms-moe-maker init --template dnd > recipe.yaml

# Discover what's available (zero side effects, returns JSON)
ms-moe-maker describe

# Validate recipe structure — no pipeline, no GPU, no network
ms-moe-maker validate recipe.yaml

# Resolve config + stage plan and run NOTHING. Also no GPU.
ms-moe-maker build recipe.yaml --plan

# Run the full pipeline (needs torch, GPU, training venv)
ms-moe-maker build recipe.yaml

# JSON Lines events on stdout, prose on stderr
ms-moe-maker build recipe.yaml --json

# A real build on the smallest rung — cheap, but still a build
ms-moe-maker build recipe.yaml --dryrun

# Retrain ONE expert and re-splice (repeatable, or comma-separated).
# Everything else self-skips; the stitch, router and GGUF are redone because
# they all contain the expert that changed. Not combinable with --force.
ms-moe-maker build recipe.yaml --only shell
ms-moe-maker build recipe.yaml --only shell,python

# Redo everything, all N experts included
ms-moe-maker build recipe.yaml --force

# Smoke-test the GGUF — checks it generates real tokens
ms-moe-maker smoke recipe.yaml

# Does the router prefer each expert on its own ground? (dead-expert check)
ms-moe-maker eval recipe.yaml --mode routing

# Does it answer better than one expert alone?
ms-moe-maker eval recipe.yaml --mode quality

# The training trajectories as an ASCII line chart - loss and lr overlaid,
# dual y-axes, per specialist, the router gate, and a trained loop, from the
# curves the trainers record
ms-moe-maker curves recipe.yaml

# Is any one repo eating a corpus? (exit 2 when findings exist)
ms-moe-maker corpus recipe.yaml

# Convert + smoke an already-built MoE (no ML stack needed)
ms-moe-maker export recipe.yaml

# Freeze the recipe, resolved, into a zip you can hand to someone
ms-moe-maker bundle recipe.yaml
```

`--plan` and `--dryrun` differ on purpose. `--plan` resolves everything and runs
nothing, so it works on a laptop. `--dryrun` is a *real* build on the smallest
rung — cheap, but it needs torch like any other build.

## The recipe

A build as a document. You can hand it to someone who doesn't have your box,
and they can reproduce your run.

### Minimal recipe

```yaml
schema_version: 1
name: my-moe

experts:
  - name: python
    source: { kind: stack, language: Python }
  - name: csharp
    source: { kind: stack, language: C# }

size: auto
```

That's it. The rest auto-fills from your **hardware tier**:

| Tier    | VRAM | Default size | LoRA r | Quant |
|---------|------|--------------|--------|-------|
| nano    | 3 GB | 3B           | 32     | Q4_K_M|
| xavier  | 9 GB | 7B           | 64     | Q5_K_M|
| spark   | 36 GB| 32B          | 128    | Q8_0  |

If you omit `size`, the tier's default is used. If you omit the tier, the
middle tier (`xavier`) is the default.

### A small run that is still a real one

The corpus volume defaults to production size. To watch the whole flow finish
this evening — every stage, real artifacts, a loadable GGUF — turn the volume
down rather than reaching for `--dryrun`:

```yaml
corpus:
  min_samples: 300          # fail the stage below this, not train on scraps
  max_samples: 3000         # cap per expert
  router_mix_total: 800     # rows in the router's stratified mix

budget:
  target_steps: 150
  max_seq_length: 1024
```

One thing to know up front: `min_samples` is a floor, not a target, and it
**rises to meet `router_mix_total`** — the router's mix is drawn from the
training split, so each expert needs enough collected documents to fill its
share of the mix. The run tells you when this happens. See
[`corpus:`](#corpus--how-much-text-and-how-varied) below.

`--dryrun` is a different thing: it also relabels the run and writes to a
separate directory, because its job is structural testing, not a small build.
`ms-moe-maker build recipe.yaml --plan` prints the volume back at you, so you
can tell which of the two you are about to start.

See `recipe.flow-0.5B.yaml` for a complete worked example.

### Defaults, and setting a box up for someone else

Every knob below has a default. Those defaults live in a **file**, not in the
code, so you can configure a machine once — for yourself, or for someone you're
handing it to — and every recipe on that box inherits it without saying a word.

A defaults file is just **a recipe with no experts**. Same keys, same blocks,
same `-1` sentinels, same typo warnings. Anything you can write in a recipe's
`budget:` / `corpus:` / `router:` blocks, you can write here.

Start from a commented starter rather than from memory:

```bash
ms-moe-maker init --defaults-template          # writes ~/.msmoe/defaults.yaml
ms-moe-maker init --defaults-template --output -   # or just look at it
```

```yaml
# ~/.msmoe/defaults.yaml — the box, set up once
budget:  { target_steps: 400 }
corpus:  { max_samples: 9000, router_mix_total: 8000 }
tools_expert: { teacher: Qwen/Qwen2.5-7B-Instruct }
```

```yaml
# and then this is a whole recipe
schema_version: 1
name: sister-moe
size: 0.5B
tools_expert: true
experts:
  - name: python
    source: { kind: stack, language: Python }
  - name: markdown
    source: { kind: stack, language: Markdown }
```

Layers, later wins — and **the recipe always wins**:

| | where | |
| --- | --- | --- |
| 1 | built in | a floor that can never be missing, so the tool always runs |
| 2 | `<package>/assets/defaults.yaml` | what ships |
| 3 | `~/.msmoe/defaults.yaml` | **the file you edit for someone else** (or `$MSMOE_DEFAULTS`) |
| 4 | `--defaults PATH` | explicit, for CI and for reproducing someone else's run |
| 5 | the recipe | always |

`-1` still means "you decide" at every layer, so it falls through instead of
overwriting the layer below.

`experts:`, `name:` and `template:` are **not** accepted in a defaults file.
Those describe one build, not a box.

#### Your hardware, and your checkpoints

Two blocks are the other way round — **box only**. A recipe may *name* a tier;
it may not redefine one, or the same recipe would mean different hardware
depending on who ran it.

```yaml
tiers:
  spark:
    default_size: 14B        # this box would rather not reach for 32B
    default_lora_r: 96
  orin_agx:                  # a tier the tool has never heard of
    like: spark              # inherit the rest, change three things
    max_vram_gb: 64
    default_size: 7B
    default_quant: Q5_K_M

models:
  "0.5B": D:/models/Qwen2.5-Coder-0.5B-Instruct   # a local mirror
  "7B":
    safe: Qwen/Qwen2.5-Coder-7B
    abliterated: huihui-ai/Qwen2.5-Coder-7B-Instruct-abliterated
```

Adding hardware is the normal case, not the exotic one, so an unknown tier name
is *created*, not refused. It needs either every field or a `like:` to inherit
from — and if it's missing something, the run says which. Nothing here raises:
a bad tier, an unknown field, a `like:` pointing at nothing, or a recipe asking
for a tier this box doesn't have all come back as warnings.

`--describe` reports the tiers **this install** actually offers, so a
`ms-moe-maker build --plan` tells you what your tier means here:

```
Ms.MoE — sister-moe  size=7B  tier=orin_agx
  tier     orin_agx: 64 GB, default 7B, lora_r 96, Q5_K_M
  base     /mnt/models/Qwen2.5-Coder-7B-Instruct-abliterated
```

**Where did that number come from?** `validate` and `build --plan` print every
value that came from outside the recipe, and name the file:

```
DEFAULTS (5 from outside the recipe):
  budget.target_steps      <- ~/.msmoe/defaults.yaml
  corpus.max_samples       <- ~/.msmoe/defaults.yaml
  tools_expert.teacher     <- ~/.msmoe/defaults.yaml
```

#### Two IDs, because there are two questions

Because defaults live on the box, a recipe on its own no longer fully determines
a build. So there are two ids and they mean different things:

| | answers |
| --- | --- |
| `recipe_id` | is this the recipe you sent me? |
| `build_id` | will my machine build what yours did? |

Both print in `validate` and `build --plan`. `recipe_id` is the recipe **as
written** — it does not move when you change your box.

The run manifest records the `build_id`, the whole resolved configuration, and a
hash of every defaults file that contributed. That is what lets a resumed build
notice it is not the same build:

```
REFUSING TO RESUME: this run directory was built by a different build.
2 stage(s) already finished and would be kept as-is: data.corpus, finetune.python

What changed:
  · target_steps: 400 -> 1200
  · defaults file box.yaml: 4d38202c5581 -> 22de8b740060

Pick one:
  --force                 rebuild everything with the new settings
  --defaults <the old file>   reproduce the original build
  build somewhere else    change roots.output, keep both
```

Without that, changing a knob halfway through a build gives you a model whose
specialists were trained differently from each other — silently, because
finished stages skip themselves. It only refuses when something is already
finished and would be inherited; a fresh directory just gets restamped.

Pass `--defaults` when you need two machines to agree, and read the
provenance block when they do not.

`ms-moe-maker --describe` reports what a box presets — the layers, whether each
is present, its hash, and which key came from which file — so a front-end can
show a machine's configuration without re-implementing the merge. Under
`--json`, `validate` and `build` emit a `defaults` event carrying the same
provenance.

### Every knob, and what actually moves

Everything below is optional. A recipe with nothing but `experts:` builds.
This section is for when you want to adjust a knob and understand what it does
before spending four hours finding out.

Where a number here is called **measured**, it came off a real run on a DGX
Spark at 0.5B with three code experts, top-2 of 3 — not off a napkin. Where
it isn't, it's a default someone picked, and you should feel free to disagree
with it.

**`-1` means "you decide"** on every numeric knob. That is not the same as
`0`. A recipe that omits a block behaves exactly like one that sets every
field in it to `-1`, which is what lets us change a default without breaking
your file.

#### `budget:` — how hard each specialist trains

| Knob | Default | What it does |
| --- | --- | --- |
| `target_steps` | 1200 | Optimiser steps each specialist trains for. The single biggest lever on wall-clock: total is about `target_steps × experts × seconds-per-step`. |
| `max_seq_length` | 2048 | Tokens per training row. Halving it roughly halves memory and time, and truncates long files. |
| `per_device_batch` | 4 | Rows the GPU processes at once. Raise it until you run out of memory, then back off one. |
| `grad_accum` | 2 | How many of those batches are added up before the model is actually updated. `per_device_batch × grad_accum` is the effective batch. |
| `lora_r` | tier | How far a specialist is allowed to move away from the base model. Bigger means more room to specialise and more weights to train, store and stitch; over a small corpus it mostly buys memorisation. |
| `lora_alpha` | 32 | How strongly the trained difference is applied on top of the base. Leave it unless you know why you are moving it. |
| `lora_dropout` | 0.0 | Randomly ignores part of the adapter on each step so it generalises instead of memorising. Non-zero costs a little speed. |
| `warmup_ratio` | 0.05 | Fraction of the run spent easing the learning rate up from zero instead of hitting the model at full strength on step one. |
| `warmup_floor` | 10 | Never warm up for fewer steps than this, however short the run. |
| `collect_headroom` | 1.5 | How much more text to gather than the step budget strictly needs, so packing doesn't starve. |
| `teacher_max_new` | 512 | Ceiling for any teacher loop that has not been given its own, below. |
| `agent_teacher_max_new` | = `teacher_max_new` | Tokens the MCP tool-call teacher may write for one example. Can stay tight: the prompt carries the whole tool surface and the answer is one JSON object. |
| `domain_teacher_max_new` | = `teacher_max_new` | Tokens the plain-text teacher may write. **Too low does not shorten this corpus, it biases it** — a generation cut at the cap is discarded, not trimmed, so what survives is whichever material happened to fit. |
| `reasoning_teacher_max_new` | 1024 | Tokens the reasoning teacher may write. Higher than the others because the thinking alone can eat the whole budget before the answer starts. |
| `teacher_tell_budget` | false | Put the room available into the teacher's own prompt, in words, so it aims to fit. Lowers the overrun rate; bounds nothing, because no model obeys a length instruction exactly. |
| `teacher_overrun` | discard | What to do when a generation overruns anyway. `discard` throws it away; `answer-only` finishes one whose answer was cut; `close-and-answer` also closes a thought still in progress and buys its answer. |
| `teacher_answer_reserve` | -1 | Tokens held back to buy that ending. `-1` = a quarter of *that loop's* budget, floored at 64, never more than half — a reserve that eats the budget leaves nothing to think with. |
| `lr_lora` | 2e-4 | The LoRA learning rate. `-1` = the historical default; this was a silent literal for the bundle's whole life, so a recipe can finally carry its own. |
| `specialist_save_steps` | 200 | How often a specialist checkpoints during training. `-1` = the historical default. |
| `seed` | 42 | The run's master seed; every expert and teacher seed derives from it. `-1` = the historical default. |
| `packing_strategy` | wrapped | How SFTTrainer packs examples into one sequence. Empty = the default `wrapped`. |
| `target_modules` | (MLP projections) | Which linear projections the LoRA adapters attach to, as a list. Empty = `gate_proj`, `up_proj`, `down_proj`. |

**Three loops, three ceilings, and `0` means unbounded.** The agent loop answers
with one JSON tool call, the domain loop with a page of prose, the reasoning loop
with a think block *and* an answer. They used to share one number, and sizing it
for the tool calls starved the others: at 512 a real gauntlet discarded 490 of
740 domain generations, so that corpus became the third of the narrative short
enough to fit and the eval reported `NO ROUTER SIGNAL ... the fix is upstream`.
It was upstream. Raise the ceiling belonging to the loop that is actually being
cut — the NOTE in the log names it. `0` means as far as the engine window allows,
which on the vLLM path is `runtime.vllm_max_len` minus the prompt, so unbounded
is only ever as generous as that ceiling.

**If the budget IS the constraint, stop discarding instead of raising.** That is
the whole case for `teacher_overrun`: on the hardware this thing is built for you
cannot buy your way out with VRAM. `answer-only` finishes a generation that
already ended its reasoning and had its answer cut, and never invents a boundary
the teacher did not choose. `close-and-answer` also takes one still mid-thought —
trim to the last full stop, write the terminator, spend the reserve on the answer
— which puts yield at ~100% at any budget. The happy path costs nothing: a
generation that finishes on its own is one call, and only the overruns pay for a
second, batched one. Only the reasoning loop has a delimiter to force, so
elsewhere `close-and-answer` behaves as `answer-only`, and preflight says so.

Reach for `target_steps` and `corpus.max_samples` before you reach for
`lora_r`. Measured: at 0.5B the rank was already 128 while each expert saw
1.23M tokens — one sixteenth of the rung that worked. A large adapter over a
small corpus is what a 0.05-nat expert looks like.

Specialists are the cheap part to get right and the expensive part to run.
The gate below is the opposite.

#### `router:` — how hard the *gate* trains

This is the block that decides whether your MoE routes at all. The stitch
seeds the gate with small noise (`router_init: random`), so the router starts
uniform-ish and has to learn everything it knows from this budget — and the
budget's step count is the lever that actually moves enrichment.

| Knob | Default | What it does |
| --- | --- | --- |
| `epochs` | 1.0 | Passes over the router's mix. **The cheapest way to buy router steps** — another pass is free, more mix rows cost a corpus. |
| `batch` | 8 | Rows the gate sees at once. **Must be more than 1**: the load-balancing loss needs several domains in one batch to mean anything, and at 1 every batch is a single domain and it can balance nothing. |
| `accum` | 1 | How many of the gate's batches are added up before it is updated. Raising it buys fewer, steadier updates out of the same mix. |
| `lr` | 1e-4 | How big a correction the gate makes each step. Too high and it slams onto one expert; too low and it never leaves the noise it started from. |
| `aux_loss_coef` | 0.02 | How hard the gate is pushed to spread traffic instead of collapsing onto one expert. Mixtral's value, kept because lowering it bought nothing measurable and spent margin against collapse. |
| `agent_mix_fraction` | 0.15 | Share of the router's mix taken from generated (synth) experts. The rest split what is left, evenly. |
| `gate_calib_fraction` | 0.1 | Share of the router mix held out to fit the gate's temperature - one scalar, baked into the gate weights as a plain rescale, that makes the softmax confidence honest. 0 disables; the fit and the before/after ECE land in router_calibration.json and the eval report. |
| `grad_ckpt` | true | Whether the router training recomputes activations in backward instead of storing them - a memory-for-speed trade paid on every step, because the frozen MoE's forward is recomputed. False is faster wherever the activations fit (measured: 37 GB resident on a 128 GB Spark, chip at 96%). True is the small-box default. |

The number that actually governs the gate is **steps**, and steps are not a
knob — they're arithmetic:

```
router steps = router_mix_total × epochs ÷ (batch × accum)
```

Reps and sets: a mix row is a rep, an epoch is a set. `epochs: 2` and
`router_mix_total: 8000` buy the same steps; the first is free, the second
costs a corpus.

**Measured dose-response** — same stitch, same experts, only the router's step
budget changed:

| Router steps | Enrichment | Reading |
| --- | --- | --- |
| 150 | 1.06× | Barely off its initialisation |
| 500 | 1.16× | Real preference, weak |
| 1000 | 1.23× | Usable |
| 2000 | 1.34× | Usable, and still climbing |

The fit across those four points is `enrichment − 1 ≈ 0.0054 × steps^0.55`,
which is a rule of thumb worth carrying: **doubling the router's steps buys
about 46% more excess-over-1.0.** It does not double anything. Input-dependence
(JS divergence between routing distributions) moves the same way, about ×1.5
per doubling.

The ceiling for top-2 of 3 experts is **2.0×** — if every token routed to its
own expert plus one other, own-source share is 2/3 and the mean other share is
1/3. So 1.34× is roughly a third of the way to a gate that is perfectly
opinionated, and no amount of steps takes you past 2.0 at this topology.

#### `moe:` — the shape of the stitched model

| Knob | Default | What it does |
| --- | --- | --- |
| `experts_per_tok` | 2 | How many experts each token is sent to. **1 is refused**: the single gate weight is then divided by itself, so nothing ever teaches the gate to choose. |
| `norm_topk_prob` | true | Rescales the chosen experts' weights to sum to 1, so the gate decides the blend and not the overall volume. |
| `router_init` | random | How the gate's weights start out. `random` seeds small noise so no two experts begin identical; `zero` exists only for the stitch's bit-equality check, and three trainings from a zero gate each collapsed onto a different single expert. |
| `router_init_std` | 0.02 | How much noise the gate starts with when `router_init` is random. Too little and every expert looks the same to it on step one. |
| `shared_expert_width` | 1 | Width of the always-on expert every token passes through whatever the gate chooses. At the default it is inert by construction and the routed experts do all the work. |
| `expert_ffn_width` | 1.0 | Fraction of the anchor's FFN width each expert is projected to at stitch time. 1.0 keeps experts bit-identical to their specialists; below it, a seeded SVD of each specialist's down projection narrows the expert, so the MoE's weight shrinks linearly with the knob and the specialist still TRAINS at full width. The gauntlet finds the knee. |
| `shared_expert_gate_fill` | 0.02 | What the always-on expert's gate holds before training. It **must not be zero** — `silu(0)/0` is NaN after GGUF export, a break that only shows up outside Python. |
| `dense_layers` | auto | Layers left as one ordinary feed-forward block instead of being split into experts, given as a list of layer indices. That block is the average of every specialist, so it costs no routing and carries no specialisation. |

**`experts_per_tok: 1` is refused at validate, on purpose.** With `k=1` and
`norm_topk_prob: true`, the single gate weight is divided by itself — it is
always exactly 1.0, the language-model loss has no gradient path to the gate,
and the router learns nothing while looking like it trained. With
`norm_topk_prob: false` it's worse in a quieter way: the gate probability
becomes a free scalar gain on a frozen expert, so the gate can lower the loss
by adjusting *volume* rather than by choosing correctly. Neither is a router.

Setting `experts_per_tok` equal to your expert count is legal — it's a dense
ensemble — but it makes the dead-expert measurement impossible rather than
merely hard, because every expert is selected on every token by arithmetic.

`router_init: zero` is available for verifying the stitch (it makes the
untrained MoE reproduce one expert exactly), but it is the wrong starting
point for training: a perfectly symmetric gate can only be broken by the
load-balancing loss, and three router trainings on one zero-init skeleton each
collapsed onto a single expert with a *different* winner each time. That is
why `random` is the default.

#### `corpus:` — how much text, and how varied

| Knob | Default | What it does |
| --- | --- | --- |
| `min_samples` | 2000 (500 dry) | Documents an expert must have collected before it is allowed to train. Below it the stage fails rather than train on scraps, and it rises on its own when the router's mix needs more than you asked for. |
| `max_samples` | 100k (10k dry) | Ceiling on documents kept per expert. It caps collection; it never becomes a target. |
| `router_mix_total` | 16000 (4000 dry) | Rows in the stratified mix the gate trains on. Divided by `batch × accum` and multiplied by `epochs`, this is the router's step count — the number that decides whether the MoE routes at all. |
| `per_repo_cap` | 20 | Most files **one repository may contribute to one language**. Not a tuning knob: measured, a single enterprise codebase filled 78% of a C# corpus and the expert learned one company's house style instead of the language. |
| `max_shards` | 80 | How many corpus shards the scan may pull before giving up, at roughly 0.57 GB each. |
| `chars_per_token_est` | 3.2 | Tokens-per-character estimate used to size a corpus before it is collected. `-1` = the historical default; feeds the size estimate, so it moves how much data gets pulled. |
| `synth_samples` | 15000 (2000 dry) | Traces to **generate** per generated expert. A target, not a ceiling — the teacher runs until it hits it, so this knob is time. `max_samples` caps it. |

One expert can also carry its own numbers: `tokens: 12_000_000` on an expert
overrides that expert's collection budget, `source.max_shards` narrows the scan
window for one source, and `source.examples` overrides `synth_samples` for one
generated expert.

Two things here talk to each other, and you should know it before it surprises
you:

- **`min_samples` rises to meet `router_mix_total`.** The mix is drawn from
  the `.train` split only — held-out has to stay held out — so each expert
  needs roughly `router_mix_total ÷ experts ÷ 0.9` collected documents before
  the gate can be fed. The floor you set is a *minimum*; if the mix needs
  more, the floor goes up and the run tells you so:
  `[cfg] corpus floor raised to 1,556 docs/expert …`. It never goes down.
- **`max_samples` below what the mix needs is refused at validate**, because
  otherwise the corpus stage passes, every specialist trains, and the router
  comes up short of quota hours later — which reads as a gate that wouldn't
  learn when the truth is a gate that wasn't fed.

**`per_repo_cap` is not a tuning knob, it's a correctness one.** Measured: a
C# bucket filled 78% of its token quota out of a single enterprise codebase.
The resulting expert was fluent, passed every downstream check, and had
learned one company's house style rather than the language. Lower is more
diverse and needs more shards; if you raise it, you are trading variety for a
shorter scan and you should mean it.

#### `eval:` — how the result gets measured

| Knob | Default | What it does |
| --- | --- | --- |
| `mode` | all | `routing` \| `quality` \| `experts` \| `all`. |
| `held_out_fraction` | 0.1 | Share of each corpus kept out of training and used to score the result. Raising it buys a more trustworthy score and takes text away from the expert; 0.95 and above is ignored, because it leaves nothing to train on. |
| `num_samples` | 20 | Generations per expert for the quality half. |
| `dead_threshold` | 1.2 | Enrichment below this marks an expert as not meaningfully preferred. |
| `max_new_tokens` | -1 | Tokens generated per sample. `-1` = you decide: 256, or **1024 when the run writes thinking traces** — a `<think>` block alone routinely runs past 256, so a smaller budget stops mid-thought and `reasoned` reports "does not reliably reason" about a model that reasons fine. `0` = unbounded: the honest setting for a `reasoned` number you mean to trust, and the expensive one — it is paid once per sample per expert per surface, so preflight counts the generations before you spend them. |
| `script` | — | Replaces our eval entirely. Called with `--data-root --output-root --held-out --num-samples`. |

`dead_threshold: 1.2` is deliberately above what a 150-step router produces.
That is the point: an under-trained gate should be reported as undiscriminating,
not quietly passed.

#### `gates:` — where the build stops and asks

| Knob | Default | What it does |
| --- | --- | --- |
| `experts` | auto | `auto` \| `cheap` \| `skip`. The pre-stitch expert audit. `cheap` keeps the free weight-divergence half and drops the loss matrix, which is the only half that can tell you whether the router has a gradient at all. |
| `base_evals` | auto | `auto` \| `manual` \| `skip`. The cheap checks before the build proper. |
| `main_evals` | auto | `auto` \| `manual` \| `skip`. Whether the expensive suite runs unattended. |

`main_evals: auto` removes the last human checkpoint. It will happily run the
full suite against a NaN'd model that generates at full speed and emits one
token forever.

#### `runtime:` — the box, not the model

| Knob | Default | What it does |
| --- | --- | --- |
| `hardware_tier` | xavier | The box this build is aimed at. It picks the default model size, adapter rank and export quantisation whenever the recipe does not. |
| `precision` | float16 | Compute dtype. |
| `load_in_4bit` | false | Loads the base model at 4-bit while training. Buys memory, costs fidelity, and a specialist saved this way is refused by the stitcher for holding packed bytes instead of real matrices. |
| `direct_load` | false | Skip the staging copy when loading checkpoints. |
| `alloc_conf` | — | Passed straight to `PYTORCH_CUDA_ALLOC_CONF`. `expandable_segments:True` is the one that matters on unified memory. |
| `llama_cpp` | (search) | Path to your llama.cpp build. **Put it here, not in an env var** — this is the one path most likely to differ per box, so a recipe that can't carry it is a recipe that exports nothing on your friend's machine. |
| `use_vllm` | false | Serve the teacher through vLLM instead of plain transformers. Much faster generation, and a second serving stack to install and keep happy. It also moves the teacher batch from 96 to 512 and is part of the build fingerprint, so preflight **fails** rather than falling back quietly — a corpus generated without it is not the corpus this `build_id` describes. |
| `vllm_max_len` | 4096 | vLLM's context window. It is what reserves the KV cache, and it is **the real ceiling any unbounded teacher budget runs into** — ask for unbounded without raising this and you have asked for less room than you think. |
| `vllm_quantization` | none | vLLM quantization for the teacher engine (`''` = none). |
| `use_unsloth` | false | Train specialists with unsloth kernels. An explicit `true`/`false` wins over the environment; silence falls to `MSMOE_UNSLOTH`. |
| `gradient_checkpointing` | false | Recompute activations instead of storing them — speed for VRAM. Same explicit-beats-env rule as `use_unsloth`. |
| `attn_impl` | sdpa | The attention implementation the trainers use. Empty = `sdpa`. |

#### `abliterate:` — decensor the base first

Three vendored cores sit behind one knob — `engine` picks which decensor runs
on the resolved base, and the build is pointed at the decensored result so
every specialist LoRA-trains from it. Off by default.

- **heretic** (default) — the frozen vendored [Heretic](https://github.com/p-e-w/heretic) core (AGPL-3.0) that every measured gauntlet number was made with: an Optuna study over ablation candidates.
- **oathburn** — Heretic's maintained fork ([Oathbreaker-AI/oathburn](https://github.com/Oathbreaker-AI/oathburn), AGPL-3.0): the same knobs, the same study shape, on a core that still gets fixes.
- **apostate** — [heterodoxin/apostate](https://github.com/heterodoxin/apostate) (MIT): single-shot and deterministic, no study. `diode` (the default) repurposes one MLP neuron per layer to gate refusal subtraction; `kcrn` is closed-form key-conditional nulling. Full checkpoints only — no adapter export.

Knobs that only one engine reads are **refused by `validate`** rather than
silently ignored: `n_trials`, `seed`, `trial_index`, `checkpoint_action`,
`quantization`, `export: adapter` and `modifier` belong to the
heretic/oathburn study and are refused under `engine: apostate`, because a
recipe that asks for 200 trials and gets one deterministic pass would
measure something it never asked for.

```yaml
abliterate:
  engine: heretic            # heretic | oathburn | apostate
  apostate_method: diode     # diode | kcrn — read only when engine: apostate
```

| Knob | Default | What it does |
| --- | --- | --- |
| `engine` | heretic | Which vendored decensoring core the abliterate stage runs: heretic (the frozen vendored copy every measured gauntlet number was made with), oathburn (its maintained fork - same knobs, same study), or apostate (single-shot deterministic diode/KCRN - no study, no adapter export). Knobs that only one engine reads are refused rather than silently ignored. |
| `apostate_method` | diode | Which apostate method runs when engine: apostate - diode (the default, conditional gated refusal subtraction, one repurposed MLP neuron per layer) or kcrn (closed-form key-conditional nulling). Refused under the other engines, which have no such knob. |
| `n_trials` | 200 | How many candidate decensorings the search tries before one is picked. The whole cost of the stage lives here - a 0.5B run is 20-30 minutes on one card. |
| `seed` | random | Fixes the search's random draws so the same recipe picks the same decensoring twice. Unset means a fresh study every run. |
| `quantization` | none | Loads the base at 4-bit (`bnb_4bit`) during the search so it fits in less VRAM, at some cost to what the search can measure. Needs bitsandbytes installed. |
| `trial_index` | first | Which of the search's best candidates to keep. Unset takes the first; an index past the end is clamped rather than raised, because the study has already been paid for by then. |
| `checkpoint_action` | continue | What happens to a study that was interrupted. `continue` picks up the trials already paid for; `restart` throws them away and searches again. |
| `export` | merge | What the stage writes. `merge` saves a whole decensored model the specialists train from; `adapter` saves only the difference, which is smaller but has to be applied by whatever loads it. |
| `modifier` | abliteration | `abliteration` \| `ara`. Which decensoring method the heretic/oathburn study searches. ARA (Arbitrary-Rank Ablation) is upstream 2.x's default and steers module outputs directly with L-BFGS; this pipeline keeps ablation as the default because every measured gauntlet number is ablation-shaped. |

The stage is `abliterate.base`, slotted between preflight and the corpus:
`preflight → abliterate.base → data.corpus → …`. The decensored base lands at
`{output_root}/abliterated_base`; the heretic/oathburn Optuna journal (resume
state) at `{output_root}/abliterate_checkpoints/` — under `engine: apostate`
there is no journal, one pass, nothing to resume. It is a base-level
decensor, not a finished-model garnish — the refusal direction is removed
before any specialist trains, so the stitched MoE inherits it too.

#### `loop:` — probe whether looping the backbone would pay

The `loop:` block has three ages, in order: **probe** (measure, frozen
weights, minutes — a build stage), **train** (distill the loop into the base,
hours — the `loop-train` verb, below), and **apply** (unroll a trained adapter
into a plain base the build uses — the `loop.adapter` stage). The probe runs
the [loopwise](https://github.com/demartinogiuseppe/loopwise) measurement: it
reads the base's layer redundancy and estimates whether a looped backbone is
worth the quality cost. The verdict, the predicted post-training perplexity
ratio with its range, and the recommended layers land in `loop_probe.json`
(and `loop_probe.md`) beside the run; the build continues with the base
**unchanged** — `probe_only: true` is the only supported shape for the
*build*, because training a loop is a separate, deliberate spend.

loopwise needs transformers ≥ 5.10, which the proven training path must not
be forced to adopt — so it runs **out of process, in its own venv**. One
command creates it, and nothing is ever installed behind the build's back:

```bash
ms-moe-maker loop-venv            # check: path, versions; exit 2 names the fix
ms-moe-maker loop-venv --make     # create ~/.msmoe/venvs/loopwise,
                                  #   install loopwise + ms-moe-maker +
                                  #   accelerate + datasets
ms-moe-maker loop-venv --make --venv-dir /data/venvs/loopwise
                                  # create it WHERE YOU KEEP THINGS, and
                                  #   remember the location - builds find it
                                  #   there without a recipe edit
```

Preflight refuses `loop: enabled` without the venv and names that command;
the stage shells out to the venv's python exactly like export shells out to
llama.cpp.

```yaml
loop: true   # probe only: measure, report, never train
```

| Knob | Default | What it does |
| --- | --- | --- |
| `loop.enabled` | false | Turns the probe stage on. See above — a measurement, not a transformation. |
| `loop.min_saving` | 0.10 | The smallest fraction of decoder-layer parameters a loop candidate must remove to count. |
| `loop.python` | (managed venv) | The interpreter the probe runs in. Empty uses `~/.msmoe/venvs/loopwise`; a path names another environment that has loopwise installed. |
| `loop.probe` | true | Whether the measurement runs at all — probe and adapter coexist, so a build can probe the *unrolled* base and ask whether it would loop again. |
| `loop.adapter` | none | A trained loopwise adapter (HuggingFace id or local dir): the stage loads it, unrolls it into a plain checkpoint at `{output_root}/looped_base`, and repoints the build at that base. The base recorded inside the adapter wins — this replaces the base, it does not modify it. The unroll refuses a trained input injection rather than approximate it. |

The probe stage is `loop.probe`; the adapter stage is `loop.apply`, which runs
*before* `abliterate.base` so the decensor grades the unrolled base the build
will actually use. Both sit on the same side of the self-grading line as
preflight and `gate.experts`.

**Training the loop** — `ms-moe-maker loop-train recipe.yaml` is the middle
age. It reads the probe's recommended configuration out of `loop_probe.json`,
clones the loopwise repo (the training script ships only there, not in pip —
`--dir`/`--repo`/`--branch` pin it, default `~/.msmoe/loopwise`, remembered
like the llama-cpp build), and runs the published loopwise training recipe
**out of process in the loop venv**: logit distillation + hidden trajectory
KD + 0.1 LM loss, LoRA r=64 per iteration, `--save-every`/`--resume` for
overnight kills. The adapter lands at `{output_root}/loop_adapter`, beside a
`loop_train.json` record (recipe, config, exact command, clone commit) and a
`training_curve.jsonl` the `curves` verb draws.

```bash
ms-moe-maker loop-train recipe.yaml                # probe's pick, recipe's base
ms-moe-maker loop-train recipe.yaml --steps 4000 --seed 42
ms-moe-maker loop-train recipe.yaml --model gauntlet-code-runs/0.5B/abliterated_base
                                                   # loop the decensored base;
                                                   #   then set abliterate off
ms-moe-maker loop-train recipe.yaml --smoke        # tiny random model, CPU:
                                                   #   checks venv + clone first
```

One constraint is hard: the training always uses `--injection none`, because
loopwise's own measurements show only injection-none unrolls **exactly** —
and the apply stage refuses approximate unrolls rather than ship one. The
base defaults to the recipe's base (a portable adapter; apply unrolls it and
the decensor grades the result). Training on a local checkpoint instead
(`--model …`) prints the abliterate-off rule when that base is already
decensored, so the decensor never runs twice.

#### `smoke:` and `roots:` — the small print

| Knob | Default | What it does |
| --- | --- | --- |
| `smoke.tokens` | 48 | Tokens to generate when checking the GGUF is alive. |
| `smoke.timeout` | 300 | Seconds before the smoke test gives up. |
| `smoke.prompt` | "Write a function that works." | What to ask it. |
| `smoke.script` | — | Replace the smoke test entirely (script gets the GGUF path as argv[1]; exit 0 = pass). |
| `roots.data` | `msmoe_data` | Where corpora land. `{size}` substitutes the resolved size. |
| `roots.output` | `msmoe_run_{size}` | Where checkpoints and the export land. |

Keep the `{size}` in `roots.output`. Without it every rung of the ladder writes
to the same directory and the 3B run quietly eats the 0.5B one.

#### If you only turn three knobs

1. **`budget.target_steps`** — how good each specialist gets, and most of your
   wall-clock.
2. **`router.epochs`** — how opinionated the gate gets, at close to zero cost.
   If your eval says *undiscriminating*, this is the knob, not the corpus.
3. **`corpus.per_repo_cap`** — whether your expert learned a language or one
   codebase.

Everything else is refinement.

### Using a template

Templates fill in name, base model, expert list, budget, and MoE config so you
don't have to:

```yaml
template: dnd

experts:
  - name: monster_manual
    source: { kind: hf, repo: PleiaSys/DnD-MonsterManual, text_field: text }
  - name: players_handbook
    source: { kind: hf, repo: PleiaSys/DnD-PlayerHandbook, text_field: text }
  - name: dm_guide
    source: { kind: hf, repo: PleiaSys/DnD-DMG, text_field: text }
```

Available templates: `code`, `dnd`, `math`, `culinary`.

### Source kinds

| Kind | Source | Use case |
| --- | --- | --- |
| `stack` | BigQuery code stack-v3 by language | Code specialists |
| `hf` | HuggingFace dataset (repo + text_field) | DnD, math, culinary, etc. |
| `gh` | Files from a public GitHub repo (repo + glob) | A project's docs or source |
| `local` | Directory of .txt/.jsonl/.md files | Custom corpora |
| `synth` | Generate traces from a teacher model | Agentcore / reasoning |

Kinds are a **registry**, not a fixed list. Another package can publish its own
via the `ms_moe_maker.corpus_kinds` entry point without sending a PR here.

`gh` fetches one tarball from codeload rather than cloning, so there is no git
binary needed and no history downloaded. Globs are matched against paths
**relative to the repo root**, and `**/` means zero-or-more directories the way
a shell means it:

```yaml
  - name: llama_docs
    source: { kind: gh, repo: ggml-org/llama.cpp, glob: "docs/**/*.md" }
  - name: my_wiki
    source: { kind: gh, repo: me/notes, ref: main, subdir: wiki, glob: "**/*.md" }
```

Public repos only, deliberately: a recipe is a document people *share*, which
makes it the wrong object to put a credential in.

See `recipe.example.yaml` for the fully annotated version.

### The tools (MCP) expert

A tool-calling specialist is the largest domain contrast a Ms.MoE can have —
chat-formatted JSON-RPC against raw source — and it is the one expert whose
corpus must be *generated* rather than scraped. So it gets a dedicated knob
instead of a pile of synth plumbing:

```yaml
tools_expert: true
```

That injects a default tools expert (named `agentcore`, `kind: synth`, a
sensible default teacher) into your expert list — a recipe with two code
experts becomes a three-expert MoE with no other changes. To customise it, give
a mapping instead of `true`:

```yaml
tools_expert:
  name: my_mcp        # what the specialist (and its directory) is called
  teacher: Qwen/Qwen2.5-7B-Instruct   # the model that generates the traces
```

Anything you set wins over the default; `kind` is always `synth`. If an expert
of that name already exists in your `experts:` list, it is used as the tools
expert rather than duplicated.

**`reasoning_expert:`** is the same on-ramp for a specialist whose whole job is
the *register of deliberation* — it trains on reasoning traces drawn across
every other expert's domain, so the gate has somewhere to send "let me think"
traffic that does not belong to any one subject:

```yaml
reasoning_expert: true            # or a mapping: { name: deliberation, teacher: ... }
```

Same rules as `tools_expert:` — `true` uses the box's defaults, a mapping
overrides key by key, and an expert of that name already on the list is used
rather than duplicated. The two injected experts must not share a name:
`validate` refuses that, because one expert with two jobs silently collapses
into whichever generator ran last.

### Reasoning bases, and forcing reasoning in

Two different things, two knobs.

**`base_kind`** — is the *base model already* a reasoner?

```yaml
base_kind: auto            # auto | reasoning | nonreasoning
```

`auto` sniffs the model id against the known reasoning families (see below);
set it explicitly when the id isn't a known reasoning name. It only changes how
the pipeline formats prompts and how eval reads the output — it does not make a
non-reasoning base reason.

**`reasoning: true` on a source** — *bake* reasoning into a specialist that
doesn't have it. This is the R1-distill recipe: a reasoning teacher writes
`<think>…</think>` + answer pairs on the expert's domain, and the specialist is
fine-tuned on them. It works on **any** base, including a small non-reasoning
Qwen:

```yaml
experts:
  - name: python
    source: { kind: stack, language: Python, reasoning: true }
```

The default reasoning teacher is `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`
(`-1.5B` on a dryrun); set `teacher:` on the source to override it.

#### The tag table is a file, on purpose

**The families that ship**: DeepSeek, Qwen, OpenThink → Standard XML
(`<think>`…`</think>`); Kimi → Interleaved Agentic XML; Llama → system-header
tags. Eval scores the *answer*, and reports separately how often the model
actually emitted a think block.

A **wrong tag style is a silent wrong answer, not a crash.** The splitter finds
no delimiters, reports "did not reason", and the whole think block gets scored
as if it were the answer. So when a new model family ships a new delimiter, you
should not have to wait for a release — drop a file:

```yaml
# ~/.msmoe/reasoning.yaml   (or point $MSMOE_REASONING at one)
Families:
  - Key: acme
    FamilyName: Acme Thinkers
    Models: [Acme-R2, acme-thinker]     # write what's on the model card
    PreferredStyle: xml
```

Layers merge **by name** — adding one family never costs you the other four —
and model names match loosely: case, spaces, dots and hyphens are ignored on
both sides, so `Llama 3.1` matches `meta-llama/Llama-3.1-8B-Instruct`. The
*longest* matching name wins, so the answer never depends on the order of the
file.

And because the two cases look identical from the outside, eval says so rather
than guessing:

```
almost nothing emitted a think block, and this run expected '<think>'…'</think>'.
That is either a model that does not reason or the WRONG TAG STYLE - the two
look identical from here, and every quality score above includes the trace if
it is the second.
```

The tags a run writes are stamped into its resolved config and carried, so eval
splits with exactly the delimiters the generator used — and editing your table
correctly changes the `build_id`.

## Where llama.cpp lives

The GGUF export shells out to `convert_hf_to_gguf.py`, which lives in a
llama.cpp checkout rather than on PyPI. That path is the most box-specific
thing in a build, so a recipe can carry it:

```yaml
runtime:
  llama_cpp: /mnt/nvme/llama.cpp
```

Resolution order is **recipe → `MSMOE_LLAMA_CPP` → a short search** of
`./llama.cpp`, `../llama.cpp`, `~/llama.cpp` and `/opt/llama.cpp`. The search
looks for the converter itself, not just a directory with the right name.

**The managed build** — same shape as the loop venv: check, name the fix,
build only on request, remember the location:

```bash
ms-moe-maker llama-cpp            # check: converter + llama-cli; exit 2 names the fix
ms-moe-maker llama-cpp --make     # clone + cmake at ~/.msmoe/llama.cpp (remembered when --dir)
ms-moe-maker llama-cpp --make --dir /your/kept/place \
    --repo shan18/llama.cpp --branch nemotron-academia
                                  # the fork door: NVIDIA-side Dory2 checkpoint
                                  # conversion + per-loop KV-cache selection
```

The export needs BOTH binaries — a half-built llama.cpp converts the GGUF
and skips the smoke, shipping it unproven outside Python. Preflight's
warning names this command.

Not finding it is a **warning**, never a failure: you still get the HF
checkpoint, which is a real result. `export` and `smoke` are also the only two
verbs that need no ML stack at all — see the install table above.

### The training curves

`ms-moe-maker curves recipe.yaml` draws every training trajectory the build
recorded — each specialist, the router gate, and a trained loop — as an ASCII
chart with two y-axes: **loss** on the left, **learning rate** on the right,
overlaid step by step. The renderer's language is deliberate:

- **loss** — square corners (red on a terminal); **lr** — round corners
  (cyan). A curve's last point always runs out to the right edge, so nothing
  ends in a stub.
- **both curves on the same edge** — drawn heavy, in gold: the shared run.
- **a perpendicular straight crossing** — double-struck on loss's axis, in
  magenta (`╫` / `╪`).
- **a corner kiss** (both curves in one cell, no shared edge) — `✜`, in
  green.

The chart is **deterministic** — the same entries, the same bytes, and the
tests pin them — and colors appear only on a real terminal, honoring
`NO_COLOR`; piped to a log or asked with `--json`, the output stays plain
bytes. With no curves on disk the verb refuses and says why: the recorders
write one curve per training, so the charts appear after the next run that
actually trains.

### The delta archive

A finished build's real artifact is small: the base model, one LoRA adapter
per expert, and the trained router gate — everything else is re-derivable
from those. `ms-moe-maker deltas recipe.yaml` packs exactly that small thing
into `<output_root>/msmoe_deltas` (or `--out DIR`): per-expert adapters, the
gate tensors, the stitcher's provenance stamp, and a stamped recipe, all
sha256-stamped in a manifest. Packing is torch-free; the specialists train at
full width and the adapters are saved beside the merged weights, so nothing
else in the pipeline changes.

`ms-moe-maker deltas ./msmoe_deltas --materialize` re-derives the trained MoE
from the archive by running the same code the build ran: re-merge each
specialist (base + adapter), re-stitch, `verify_stitch`, apply the archived
router gates. The trust story has three proofs and one honest boundary: the
`build_id` round-trip proves the inputs match, the recorded peft/transformers
versions prove the merge math matches (mismatched or unrecorded versions are
**refused** before anything is loaded), and `verify_stitch` proves the splice
— the re-merged weights themselves are not bit-compared against the original
build's, because those were never packed.

`ms-moe-maker bundle recipe.yaml --deltas` folds the archive into the bundle
zip under `data/deltas/`, so one file carries the recipe and the compact
weights together.

### Coiling — the closed loop

`ms-moe-maker coil` winds the screw: build, eval routing, judge, nudge,
repeat. Each turn is a new stamped recipe under `coils/`, and every decision
lands in `coils/coil.json` — including the caveat that a long enough coil is
training on its own judge, because every nudge is chosen using measurements
the next eval can see.

Two directions, one machine:

```bash
ms-moe-maker coil recipe.yaml --target-enrichment 1.3   # quality: router
                                                        # steps, then the mix
ms-moe-maker coil recipe.yaml --tighten-width 0.5       # size: walk the
                                                        # experts down at a
                                                        # routing floor
```

The ladder is data, ordered cheapest-first: raising `router.epochs` retrains
only the router (the knob stamp), narrowing `expert_ffn_width` re-projects
at the stitch with the specialists untouched, and only the corpus rung can
push cost upstream. The judge reads the same `eval_report.json` numbers a
human reads — mean enrichment, ECE, dead experts — so a coil's decisions can
always be checked by hand. `--dryrun` prints the whole planned trajectory
without building anything, and the source recipe is never edited.

**The loop rung** — `--loop-adapters gdm/x,h/y` appends the most expensive
rung to the quality ladder, after steps and mix: each candidate loopwise
adapter replaces the base (unrolled, via the `loop.adapter` stage), so
*everything* downstream retrains — which is exactly why the rung is last and
why its cost line says so. The coil walks the list one per turn, measured by
enrichment like every other nudge.

## Preflight

Every build starts by asking the cheap questions, so the expensive part never
starts on a box that cannot finish it:

- is torch / transformers / safetensors installed?
- is the base model reachable (or is it gated, or a typo)?
- are the roots writable, with enough room for the specialists + the stitched
  MoE + a GGUF?
- do the `local` corpus paths exist?
- is llama.cpp present? — a **warning**, not a failure. Without it you still
  get the HF checkpoint; you just do not get a GGUF.

`ms-moe-maker build recipe.yaml --plan` runs the same checks and stops there.

Failures carry their remedy, because the person reading one is usually about to
lose an evening.

## The pipeline

A recipe flows through these stages — `preflight` always first, the rest as the
recipe asks for them:

1. **preflight** — the cheap questions, asked before anything expensive starts
2. **abliterate.base** — decensor the base (only when `abliterate:` is on)
3. **data.corpus** — collect expert corpora (stack scan, HF download, local files)
4. **data.synth** — generate synthetic traces (if `kind: synth` experts)
5. **finetune.{expert}** — LoRA specialist training (one stage per expert)
6. **gate.experts** — are the specialists different and routable? (multi-expert builds)
7. **stitch** — assemble the MoE skeleton from specialist checkpoints
8. **router** — train the router gate weights (stratified expert mix)
9. **export.gguf** — export GGUF and smoke-test it

The pipeline is fully modular. Each stage is an independent Python module. The
orchestrator (`builder.py`) runs them in order, reports progress via a callback,
and resumes from where it left off on re-run.

A resume is only safe if a stage can tell that its *inputs* changed, not just
that its own output exists. So the skeleton records which specialists it was
spliced from, and the three stages downstream of a specialist fall in order:

| what changed | what is redone |
| --- | --- |
| one specialist retrained (`--only shell`) | stitch → router → GGUF |
| expert list edited or reordered | stitch → router → GGUF |
| nothing | nothing; every stage self-skips |

The check is file count, total size and newest mtime per specialist directory —
cheap enough to run on every resume, which hashing multi-gigabyte weights is
not. A skeleton with no readable record of its sources is restitched rather
than trusted.

## Evaluation

After a build, you can check whether your experts actually diverged:

```bash
ms-moe-maker eval recipe.yaml
```

Three questions, separately runnable:

```bash
ms-moe-maker eval recipe.yaml --mode routing   # the dead-expert check
ms-moe-maker eval recipe.yaml --mode quality   # generation vs held-out refs
ms-moe-maker eval recipe.yaml --mode experts   # did the specialists diverge at all?
ms-moe-maker eval recipe.yaml                  # all of the above (default)
```

**Routing** is the one Ms.MoE uniquely claims, and it is why hand-assigned
experts work at all. A dead expert is not one that writes badly — it is one
**the router never routes to**. So the measurement is routing, not text
quality: held-out text from each expert's own domain goes through the MoE, the
gate decisions are captured, and each expert gets an *enrichment* score — how
much more it is used on its own domain than on average. Above ~1.2x means the
router can tell that domain apart. Around 1.0x means it cannot, and that expert
is dead however well it generates.

The report also names which expert is eating a weak one's traffic, because an
expert can clear the enrichment bar and still be **outranked on its own
domain** by a neighbour. That is a different failure, and a column-only read
misses it.

**Quality** is real generation against held-out references. It needs an answer
key, and whoever wrote the corpus is the only one who has it — which is exactly
why this half is meant to be overridden.

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | No dead experts, and every check was actually measured |
| 2 | Dead expert(s) found |
| 3 | Nothing failed — but something could not be measured |

3 exists on purpose. "We could not measure it" must never share an exit code
with "it passed."

### Overriding it

We provide the floor. Both halves are yours to replace, from the recipe:

```yaml
eval:
  script: my_eval.py        # replaces ours entirely
  mode: routing             # routing | quality | experts | all
  held_out_fraction: 0.1
  num_samples: 20
  dead_threshold: 1.2       # minimum enrichment before "dead"
  max_new_tokens: -1        # -1 = 256, or 1024 when the run reasons

smoke:
  tokens: 48
  timeout: 300
  prompt: "Write a function that works."
```

A custom script is called as

```
my_eval.py --data-root R --output-root O --held-out F --num-samples N
```

which you can implement in any language you like.

## Environment variables

| Variable | Overrides |
| --- | --- |
| `MSMOE_TIER` | Hardware tier (nano/xavier/spark) |
| `MSMOE_LORA_R` | LoRA rank (integer) |
| `HF_HOME` | HuggingFace cache location |
| `HF_TOKEN` | Hugging Face token (also read from a `.env` next to the recipe) |
| `MSMOE_DRYRUN=1` | Smallest rung (same as `--dryrun`) |
| `MSMOE_BASE_MODEL` | Hard-code the base model instead of auto |
| `MSMOE_LLAMA_CPP` | Path to llama.cpp |
| `MSMOE_TARGET_STEPS` | Per-specialist step count — **beats the recipe only with `--env-wins`** |
| `MSMOE_LOAD_IN_4BIT` | 4-bit training when the recipe is silent — **beats an explicit recipe only with `--env-wins`** |
| `MSMOE_AGENT_SAMPLES` | Traces to generate per generated expert — **beats the recipe only with `--env-wins`** |
| `MSMOE_DENSE_LAYERS` | Comma-separated dense layer indices — **beats the recipe only with `--env-wins`** |
| `MSMOE_SMOKE_TIMEOUT` | GGUF smoke timeout in seconds — **beats the recipe only with `--env-wins`** |
| `MSMOE_DIRECT_LOAD=1` | Router loads the skeleton via mmap streaming (lower peak memory) |
| `MSMOE_ROUTER_4BIT=1` | Frozen router experts in nf4 (~28 GB), gate stays fp32 |

The `MSMOE_*` names are inherited from the script this tool was carved out of
and are still read for compatibility. New levers get `MSMOE_*`. The ladder is
**CLI flag > recipe > env** — a recipe is a document you hand to someone else,
so an exported variable never silently rebuilds it at different settings
(where the recipe is silent, the environment may fill in). `--env-wins` folds
the whole family into the recipe up front, which is the deliberate way to let
the environment beat an explicit recipe.

## Supported base models

The fine-tune stage is generic — `AutoModelForCausalLM` will train a specialist
from almost anything. The **stitch** stage is not: it builds a `Qwen2MoeConfig`,
so today the base has to be a Qwen model.

`validate` refuses an unsupported base up front, deliberately. Without that
check a Llama base collects its corpora, trains every specialist over several
hours, and then dies at stage 4 — the most expensive possible place to find
out.

## Licence

AGPL-3.0-or-later.
