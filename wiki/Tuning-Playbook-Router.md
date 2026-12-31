# Tuning Playbook: Router

Validated against commit/tag: main (unreleased)

Canonical references:

- [Architecture](Architecture)
- [CLI Reference](CLI-Reference)
- [Troubleshooting Signatures](Troubleshooting-Signatures)

## Goal

Improve routing discrimination while maintaining stable, repeatable build
behavior.

## Before tuning

Confirm prerequisites first:

- corpus quality has been reviewed
- baseline build completed successfully
- routing eval baseline exists

Router tuning on weak corpora often produces noisy conclusions.

## Tuning strategy

Use controlled sweeps, one lever at a time.

Primary levers:

- `router.epochs`
- `router_mix_total`
- `router.lr`
- `router.aux_loss_coef`

Recommended order:

1. `router.epochs` — cheapest way to buy router steps (no corpus cost)
2. `router_mix_total` — more steps, but costs corpus volume
3. `router.lr`
4. `router.aux_loss_coef`

The first two rungs are exactly what `ms-moe-maker coil
--target-enrichment N` walks automatically — one nudge per turn, measured by
routing eval, every decision in `coils/coil.json`. Use the coil for the
mechanical climb; use this playbook for the sweeps the ladder does not
cover (`lr`, `aux_loss_coef`, corpus changes).

## Iteration runbook

1. Capture baseline:
   - `ms-moe-maker eval recipe.yaml --mode routing`
2. Apply exactly one router change.
3. Rebuild required stages.
4. Re-run routing eval.
5. Record delta and decide keep/revert.

## Gate calibration (honest confidence)

A freshly trained gate's softmax confidence runs hot — logits grow during
training, so the reported mass overstates how sure the router is. The
router stage holds out `gate_calib_fraction` of the mix and fits ONE scalar
temperature T against "did the gate's top-k contain the row's own expert".
Because the gate is linear, `W ← W/T` is a plain weight rescale: the
calibrated gate exports to GGUF with no new tensors, no config keys.

- The fit, the holdout size, and the before/after ECE land in
  `router_calibration.json`; the eval report quotes them.
- The eval-side calibration measures the SAME statistic the fit did: the
  softmax mass of the source-mean logits, one pair per source. (Averaging
  per-token masses instead once made a baked T=0.135 read as 0.99 mass and
  ECE 0.674 — the two numbers must be the same measurement on different
  rows, or the comparison lies.)
- `coil` judges turns on this number: after a calibration change, expect
  coil decisions to shift, because the judge now sees the honest ECE.

Before touching `lr` or `aux_loss_coef`, re-fit T: any gate change resets
the temperature, and a stale T misreports confidence even when routing
itself is fine.

## Evidence template per iteration

Record for each run:

- parameter changed
- old value -> new value
- routing enrichment result
- notable warnings/errors
- keep/revert decision

## Decision rules

- Keep changes with consistent positive deltas across repeated runs.
- Revert changes that improve one run but regress repeated runs.
- If all deltas are flat, revisit corpus strategy before more router changes.

## Failure modes

### Unstable behavior across repeats

- lower step aggressiveness
- reduce simultaneous changes
- verify same defaults context across runs

### No measurable routing gain

- increase data quality/contrast first
- then revisit router budget

## Guardrails

- Change one variable per iteration.
- Keep logs and run metadata together.
- Avoid interpreting single-run variance as a tuning win.
