"""Router training — train ONLY the MoE router weights.

The specialists are frozen.  Only the `*.mlp.gate.weight` parameters (the
TopKRouter gates) are trainable — roughly 1.2 M params at 0.5B.

Uses a stratified data mix: each expert's corpus contributes a proportional
quota.  The tools expert gets AGENT_MIX_FRACTION of the total; the other
experts split the rest equally.
"""
from __future__ import annotations

import json
import os
import random
import time
from typing import Dict, List, Optional

from ..config import pipeline as cfg_module
from ..run import stages as st

# ONE COPY. This used to be duplicated "to avoid an import cycle", but there
# is no cycle: finetune imports neither router nor torch at module level (the
# heartbeat factory exists precisely so transformers stays function-local),
# so importing it here is free. The two copies had already drifted in their
# seeding behaviour - the exact failure a duplicate prompt generator exists
# to create.
from .finetune import _make_code_prompt  # noqa: F401  (re-export for callers)
from .curves import CURVE_NAME, make_curve_recorder


def router_dir(config) -> str:
    return f"{config.output_root}/" + st.ARTIFACTS[st.ROUTER]


# The router-stage inputs a trained gate is a function OF. Recorded beside
# moe_trained as router_knobs.json and compared on every resume, so a
# recipe-level change to the stage (epochs, the mix, the calibration
# fraction) retrains instead of silently skipping on the old weights - the
# same disease the stitch provenance cured for specialists, one stage down.
ROUTER_KNOBS = (
    "seed", "experts_per_tok", "router_epochs", "router_batch",
    "router_accum", "lr_router", "router_aux_loss_coef",
    "agent_mix_fraction", "gate_calib_fraction", "router_mix_total",
    "max_seq_length", "code_prompt_unnamed_fraction", "tools_expert_name",
)


def _knob_snapshot(config, expert_corpus_paths=None) -> dict:
    """Everything that shaped the trained gate, reduced to JSON-stable facts.

    The corpus files get the same stat identity the stitch provenance uses
    for specialists - size + mtime, not a content hash, because the mix
    reads them end to end and hashing gigabytes per skip check is the cost
    that trade exists to avoid. A restore that preserves times (cp -p,
    rsync -a) is invisible here and --force is the answer, exactly as it is
    for the stitch.
    """
    snap = {k: getattr(config, k) for k in ROUTER_KNOBS}
    snap["expert_names"] = list(config.expert_names)
    snap["reasoning_experts"] = list(config.reasoning_experts)
    mix = {}
    for name, path in (expert_corpus_paths or {}).items():
        try:
            info = os.stat(path)
            mix[name] = {"bytes": info.st_size,
                         "mtime": round(info.st_mtime, 6)}
        except OSError:
            mix[name] = None
    snap["mix_inputs"] = mix
    return snap


def _read_router_stamp(config) -> Optional[dict]:
    """The knob stamp beside the trained gate, or None when nothing readable
    is there - the absence cases router_is_done treats as not-done."""
    stamp_path = os.path.join(router_dir(config), "router_knobs.json")
    if not os.path.isfile(stamp_path):
        return None
    try:
        with open(stamp_path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def router_is_done(config, expert_corpus_paths=None) -> bool:
    """Is the router-trained MoE already on disk? See finetune.specialist_is_done.

    Same trap, same fix: presence of config.json alone means nothing - the
    final model's weights must actually be there, or a half-written save
    would skip the router stage and export a shell.

    THE KNOB STAMP IS PART OF "PRESENT" NOW. A trained gate is a function of
    the mix it saw and the hyperparameters it trained under; presence alone
    let a change to router.epochs, the calibration fraction or the corpora
    themselves keep skipping on the old weights - a silent wrong with the
    same shape as the stitch provenance bug. The stamp written beside the
    weights is compared every time; a mismatch (or a router trained before
    the stamp existed, or no corpus paths to compare with) refuses the skip
    and pays one retrain rather than reuse something unverifiable.
    """
    if config.force:
        return False
    d = router_dir(config)
    if not os.path.exists(os.path.join(d, "config.json")):
        return False
    # Either layout - the trained MoE is N specialists wide, so it is sharded
    # long before the specialists themselves are. See stages.weights_present.
    if not st.weights_present(d):
        return False
    stamp = _read_router_stamp(config)
    if stamp is None:
        return False
    return stamp == _knob_snapshot(config, expert_corpus_paths)


def router_stamp_diff(config, expert_corpus_paths=None) -> str:
    """WHY the trained gate on disk is not this run's gate, in words.

    The silent False above is the mystery generator: "it retrained the
    router again" with no reason is how a real divergence hides behind a
    shrug. The stitch provenance already prints its drift reasons; the
    builder prints this one the same way. Empty string = not a drift case
    (no router on disk, force, half-written save) - those are normal
    builds, not surprises worth a line.
    """
    if config.force:
        return ""
    d = router_dir(config)
    if not os.path.exists(os.path.join(d, "config.json")):
        return ""
    if not st.weights_present(d):
        return ""
    stamp = _read_router_stamp(config)
    if stamp is None:
        return ("router_knobs.json is missing or unreadable - a gate trained "
                "before the stamp existed cannot be verified")
    want = _knob_snapshot(config, expert_corpus_paths)
    if stamp == want:
        return ""
    diff = []
    for key in sorted(set(stamp) | set(want)):
        if stamp.get(key) != want.get(key):
            diff.append(f"{key}: {stamp.get(key)!r} -> {want.get(key)!r}")
    return "; ".join(diff) if diff else (
        "the on-disk stamp and this run's knobs disagree")


def _mix_rng(config) -> "random.Random":
    """The seeded RNG the router mix draws from.

    THE ONE UNSEEDED DATA PATH. Everything else that generates training data -
    finetune.expert_seed, synth._expert_rng, both teachers - draws from a seed
    derived from config.seed, which is what lets build_id predict the
    artifacts. The mix used the global random, so two runs of one recipe
    trained the gate on different mixes while the fingerprint matched. A
    string seed is stable across interpreters, the same way expert_seed's
    sha256 derivation is.
    """
    return random.Random(f"router:{config.seed}")


def train_router(config, safe_names: List[str],
                 expert_corpus_paths: Dict[str, str]) -> str:
    """Train the MoE router on a stratified mix of expert corpora.

    The specialists are loaded frozen. Only the router gate weights train.
    Saves to OUTPUT_ROOT/moe_trained.

    `final_dir` used to be a parameter and was never read: the load and the
    save both resolve through config.output_root + the stage artifacts, so the
    argument was dead furniture that looked like a choice.

    `expert_corpus_paths` maps expert name -> the JSONL CORPUS FILE that expert
    was trained on. It was called `expert_paths`, and the builder passed
    `specialist_dirs` - the MODEL directories - into it. Two different things
    with names close enough to slide past a reader, and the mistake surfaced
    ten minutes into a run as

        IsADirectoryError: [Errno 21] Is a directory: '.../specialist_python'

    which names the symptom and not one word of the cause. Renamed so the call
    site has to say which it means, and checked FIRST so a wrong one is
    refused immediately with the reason rather than at the open().
    """
    # ARGUMENTS BEFORE IMPORTS. A caller's mistake should cost nothing to
    # detect. Checked here rather than lower down because below this line is
    # `import torch` and a multi-gigabyte model load - so a guard placed after
    # them is unreachable on a box without a GPU stack, and on a box with one
    # it only speaks after the caller has already waited. Same rule as
    # verify_stitch: structural checks first, machinery second.
    wrong = {n: p for n, p in expert_corpus_paths.items() if os.path.isdir(p)}
    if wrong:
        raise RuntimeError(
            f"train_router needs the JSONL CORPUS each expert trained on, but "
            f"got directories: {wrong}. That is almost always specialist_dirs "
            f"(the model checkpoints) passed where the corpus paths belong.")

    # THE SKELETON CHECK, EXISTENCE ONLY - and `force` must NOT trigger it.
    # Under --force the stitch stage re-ran one line up in the builder, so
    # the skeleton is FRESH on disk and the router's whole job is to retrain
    # on it; the old guard's `config.force or` clause refused exactly that,
    # reporting "No MoE skeleton found" for a skeleton that had just been
    # verified - a lie that sent the reader looking in the wrong place. The
    # message names the exact path, so a real miss is one glance to diagnose.
    #
    # And it sits with the OTHER structural checks, ABOVE `import torch`:
    # a missing skeleton is a caller-state mistake, and it must cost nothing
    # to detect - a box without torch (or a test env without it) deserves
    # the named path, not a ModuleNotFoundError on the way to it.
    skeleton_config = os.path.join(
        config.output_root, st.ARTIFACTS[st.STITCH], "config.json")
    if not os.path.exists(skeleton_config):
        raise RuntimeError(
            f"No MoE skeleton found at {skeleton_config}. "
            "Run the stitch stage first.")

    # SEED THE MIX before anything draws. Placed here - after the free
    # argument checks, before the expensive imports - because it is the first
    # thing the mix arithmetic below touches, and it must never be the global
    # random.
    rng = _mix_rng(config)

    import torch

    out_dir = router_dir(config)
    if router_is_done(config):
        print(f"[skip] trained MoE (final) already present at {out_dir}")
        return out_dir

    print("\n⚡ Training router only...")

    # Load options
    load_kwargs = {"dtype": torch.bfloat16, "device_map": {"": 0},
                   "cache_dir": config.hf_home}

    # Router 4-bit escape hatch: load frozen experts in nf4, keep router fp32
    if os.environ.get("MSMOE_ROUTER_4BIT", "").lower() in ("1", "true", "yes"):
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["lm_head"],
        )
        print("   MSMOE_ROUTER_4BIT: frozen experts in nf4 (~28 GB), router stays fp32")

    # Try direct load (moe_load) — streams from mmap, much lower peak memory
    if os.environ.get("MSMOE_DIRECT_LOAD", "").lower() in ("1", "true", "yes"):
        import moe_load
        moe = moe_load.load_direct(
            f"{config.output_root}/" + st.ARTIFACTS[st.STITCH],
            model_cls=cfg_module.Qwen2MoeForCausalLM,
            device="cuda:0",
            dtype=torch.bfloat16,
        )
    else:
        from transformers import Qwen2MoeForCausalLM
        moe = Qwen2MoeForCausalLM.from_pretrained(
            f"{config.output_root}/" + st.ARTIFACTS[st.STITCH],
            **load_kwargs,
        )

    moe.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})

    # Optionally skip dense-layer backward (saves memory for dense-heavy configs)
    if os.environ.get("MSMOE_SKIP_DENSE_BACKWARD", "").lower() in ("1", "true", "yes"):
        print("   MSMOE_SKIP_DENSE_BACKWARD: not forcing input grads")
    else:
        moe.enable_input_require_grads()

    # Tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        f"{config.output_root}/" + st.ARTIFACTS[st.STITCH],
        cache_dir=config.hf_home)

    # Freeze all parameters EXCEPT router gates
    ROUTER_SUFFIX = ".mlp.gate.weight"
    trainable_count = 0
    for name, param in moe.named_parameters():
        is_router = name.endswith(ROUTER_SUFFIX)
        param.requires_grad = is_router
        if is_router:
            trainable_count += param.numel()

    if trainable_count == 0:
        raise RuntimeError(
            "No router parameters matched " + ROUTER_SUFFIX +
            " — the MoE layout changed. Check: " +
            str([n for n, _ in moe.named_parameters() if "gate" in n][:6]))

    print(f"   router-only training: {trainable_count:,} trainable params")

    # Build stratified data mix
    pools: Dict[str, List[str]] = {}
    for name in safe_names:
        path = expert_corpus_paths.get(name)
        # PREFER THE TRAIN SPLIT, SO HELD-OUT STAYS HELD OUT.
        #
        # The mix used to be drawn from the WHOLE corpus, held-out rows
        # included. eval's routing probe then excludes any held-out row it
        # finds in the mix - held out by construction, which is the right
        # instinct - so a big enough mix eats a source's entire held-out set
        # and that expert silently vanishes from the routing table.
        #
        # It happened: router_mix_total 1200 -> 4000 consumed every usable
        # python held-out row, the probe reported "column maximum for 2/2"
        # over three experts, and p quietly regressed from 0.037 to 0.250
        # because the test had narrowed without saying so.
        #
        # `.train` is written by _load_or_split at the same seed every time,
        # so when it exists it is exactly the complement of what eval will
        # hold out. If it does NOT exist - gates.experts: cheap|skip never
        # wrote one, or a caller trains a router without ever running the gate
        # or eval - split it here rather than falling back to the full corpus:
        # falling back silently reintroduces held-out rows into the mix, which
        # is the contamination this preference exists to stop.
        if path:
            train_split = path + ".train"
            if os.path.exists(train_split) and os.path.getsize(train_split) > 0:
                path = train_split
            else:
                from ..eval.harness import _load_or_split
                path, _ = _load_or_split(path, config.eval_held_out_fraction)
        if not path or not os.path.exists(path):
            print(f"   WARNING: no data for expert {name!r} at {path}")
            continue
        with open(path, encoding="utf-8") as fh:
            pools[name] = [json.loads(line)["text"] for line in fh if line.strip()]

    if not pools:
        raise RuntimeError("no expert datasets found — nothing to train the router on")

    # Compute quotas
    quotas: Dict[str, int] = {}
    tools = config.tools_expert_name
    if tools and tools in pools:
        quotas[tools] = int(config.router_mix_total * config.agent_mix_fraction)

    code_names = [n for n in pools if n != tools]
    rest = config.router_mix_total - sum(quotas.values())
    for i, n in enumerate(code_names):
        quotas[n] = rest // len(code_names) + (1 if i < rest % len(code_names) else 0)

    # Handle starved sources — their shortfall goes to code experts
    take = {n: min(quotas[n], len(pools[n])) for n in pools}
    short = config.router_mix_total - sum(take.values())
    while short > 0:
        headroom = {n: len(pools[n]) - take[n] for n in pools
                    if n != tools and len(pools[n]) > take[n]}
        if not headroom:
            break
        per = max(1, short // len(headroom))
        for n in headroom:
            add = min(per, headroom[n], short)
            take[n] += add
            short -= add
            if short <= 0:
                break

    # Build mixed dataset. The calibration holdout is peeled off the SAME
    # draw, before the shuffle: gate_calib_fraction of each source's quota
    # never reaches the trainer, so the temperature fit below sees rows the
    # gate has not memorised. Same rng flow either way, so a change to the
    # knob changes the mix deterministically - it is fingerprinted for
    # exactly that reason.
    mixed = []
    calib_rows = []
    for n in pools:
        rows = rng.sample(pools[n], take[n])
        n_calib = round(len(rows) * config.gate_calib_fraction)
        if n_calib:
            calib_rows.extend({"text": t, "src": n} for t in rows[:n_calib])
        mixed.extend({"text": t, "src": n} for t in rows[n_calib:])
    rng.shuffle(mixed)
    if calib_rows:
        print(f"   held out {len(calib_rows)} rows for gate temperature "
              f"calibration")

    print(f"   router mix ({len(mixed)} rows, target {config.router_mix_total}):")
    for n in sorted(take, key=lambda k: -take[k]):
        pct = 100.0 * take[n] / max(len(mixed), 1)
        flag = "" if take[n] >= quotas.get(n, 0) else "   <-- SHORT of quota"
        print(f"      {n:12} {take[n]:>7}  ({pct:4.1f}%  pool {len(pools[n])}"
              f"  quota {quotas.get(n, 0)}){flag}")

    # Write mixed dataset
    mixed_path = f"{config.output_root}/mixed_all.jsonl"
    with open(mixed_path, "w", encoding="utf-8") as f:
        for s in mixed:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # Load as dataset
    from datasets import load_dataset
    dataset = load_dataset("json", data_files=mixed_path, split="train")

    # Format
    # ONE EOS, NOT TWO - the same port finetune.py carries, and the same bug:
    # a Qwen template closes the assistant turn itself, so `+ eos_token`
    # doubled the stop token in every router training row. _finish is the one
    # copy of the check, from the generator side.
    from ..data.synth import _finish

    def format_fn(ex):
        if (ex["src"] == config.tools_expert_name
                or ex["src"] in config.reasoning_experts):
            return ex["text"]
        lang = ex["src"]
        from ..config.pipeline import DISPLAY_LANG
        display = DISPLAY_LANG.get(lang, lang)
        prompt = _make_code_prompt(lang, display, config.code_prompt_unnamed_fraction,
                                   rnd=rng)
        msgs = [{"role": "user", "content": prompt},
                {"role": "assistant", "content": ex["text"]}]
        return _finish(tokenizer.apply_chat_template(msgs, tokenize=False),
                       tokenizer)

    dataset = dataset.map(
        lambda x: {"text": format_fn(x)},
        remove_columns=["src"],
    )

    # Tokenize
    tokenized = dataset.map(
        lambda x: tokenizer(x["text"], truncation=True,
                            max_length=config.max_seq_length),
        remove_columns=["text"],
    )

    # Custom trainer that preserves num_items_in_batch
    from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling

    class MoETrainer(Trainer):
        """Custom trainer — forwards num_items_in_batch for correct loss scaling."""

        def compute_loss(self, model, inputs, return_outputs=False,
                         num_items_in_batch=None, **kwargs):
            if num_items_in_batch is not None:
                inputs = {**inputs, "num_items_in_batch": num_items_in_batch}
            outputs = model(**inputs, output_router_logits=True)
            return (outputs.loss, outputs) if return_outputs else outputs.loss

    trainer = MoETrainer(
        model=moe,
        args=TrainingArguments(
            output_dir=f"{config.output_root}/moe_router_ckpts",
            per_device_train_batch_size=config.router_batch,
            gradient_accumulation_steps=config.router_accum,
            gradient_checkpointing=config.router_grad_ckpt,
            num_train_epochs=config.router_epochs,
            learning_rate=config.lr_router,
            warmup_steps=max(10, round(0.05 * config.router_mix_total
                                       / (config.router_batch * config.router_accum))),
            logging_steps=10,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            report_to="none",
            save_strategy="no",
        ),
        # The router's own curve, beside the trained MoE - same contract as
        # the specialists' (see train.curves): one JSONL line per logging
        # step, flushed, so `ms-moe-maker curves` can draw the gate's
        # convergence afterwards.
        callbacks=[make_curve_recorder(os.path.join(out_dir, CURVE_NAME))],
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    # Train
    print("   starting router training...")
    trainer.train()

    # CALIBRATE THE GATE, THEN SAVE. A freshly trained gate's confidence
    # runs hot - logits grow during training, so the softmax mass overstates
    # how sure the router is. ONE scalar T, fitted on the rows held out
    # above, rescales the gate weights (W <- W/T) so the probabilities mean
    # what they report. The rescale is weight-only - no new tensors, no
    # config keys - so the GGUF export carries the calibrated gate with no
    # engine changes. The fit and the ECE before/after land in
    # router_calibration.json for the eval report to quote.
    fit_T = None
    if calib_rows:
        from ..train.gatecal import fit_temperature

        moe.eval()
        expert_index = {n: i for i, n in enumerate(config.expert_names)}
        calib_pairs = []
        with torch.no_grad():
            for row in calib_rows:
                text = format_fn(row)
                enc = tokenizer(text, truncation=True,
                                max_length=config.max_seq_length,
                                return_tensors="pt").to(moe.device)
                out = moe(**enc, output_router_logits=True)
                layer_logits = [l.float()
                                for l in (getattr(out, "router_logits", None)
                                          or ())
                                if l is not None]
                if not layer_logits:
                    continue
                mean = torch.stack([l.mean(dim=0)
                                    for l in layer_logits]).mean(dim=0)
                calib_pairs.append((mean.tolist(), expert_index[row["src"]]))
        if calib_pairs:
            fit_T, ece_before, ece_after, n_rows = fit_temperature(
                calib_pairs, config.experts_per_tok)
            for _n, p in moe.named_parameters():
                if p.requires_grad:
                    p.data /= fit_T
            print(f"   gate temperature {fit_T:.3f}  "
                  f"(ECE {ece_before:.3f} -> {ece_after:.3f} "
                  f"on {n_rows} held-out rows)")

    # Save
    moe.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    # THE KNOB STAMP, LAST. What this gate was trained from, beside the gate
    # itself - router_is_done compares it on every resume, so a knob or
    # corpus change pays a retrain instead of skipping on stale weights.
    with open(os.path.join(out_dir, "router_knobs.json"), "w",
              encoding="utf-8") as fh:
        json.dump(_knob_snapshot(config, expert_corpus_paths), fh, indent=2)
        fh.write("\n")

    if fit_T is not None:
        with open(os.path.join(out_dir, "router_calibration.json"),
                  "w", encoding="utf-8") as fh:
            json.dump({"schema_version": 1, "temperature": fit_T,
                       "n_rows": n_rows, "ece_before": ece_before,
                       "ece_after": ece_after,
                       "top_k": config.experts_per_tok},
                      fh, indent=2)
            fh.write("\n")

    print(f"🎉 Router-trained MoE saved to {out_dir}")
    return out_dir
