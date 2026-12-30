#!/usr/bin/env bash
# Kick it and go to bed: the four-lane code gauntlet, end to end.
#
#     bash tools/gauntlet-code.sh
#
# What it runs, in order:
#   0. loop-venv: check the managed loopwise environment, CREATE it when it
#      is missing (the one install this script ever does, and only because
#      you kicked it - the probe needs transformers >= 5.10, so it lives in
#      its own venv).
#   1. validate            cheap checks before anything expensive
#   2. --plan --offline    the stage list + preflight, nothing run
#   3. build --json        the build itself; resume-cheap by design
#   4. eval                the verdict. Exit 2/3 are FINDINGS (dead experts /
#                          unmeasurable), recorded and carried on - not
#                          crashes.
#   5. deltas              the compact archive (adapters + trained gate)
#   6. bundle --deltas     the one-file handoff
#   7. materialize --gguf  re-derive the SAME MoE from the archive and export
#                          the GGUF - verify_stitch must come back clean
#   8. (optional) coil     RUN_COIL=1 to wind the screw for 3 turns after
#
# Knobs (env vars):
#   RECIPE    the recipe to run        (default: recipes/recipe.gauntlet-code-0.5B.yaml)
#   OUT_ROOT  must match the recipe's  (default: gauntlet-code-runs/0.5B)
#             roots.output - this is where the script looks for the archive
#   RUN_COIL  1 to run the coil after the chain (default: 0)
#
# Assumes: run from the MsMoEMaker/ repo root, on the Linux build box, with
# `ms-moe-maker` on PATH (your trainer venv activated - build, materialize
# and the coil need the [train] extra), llama.cpp installed (or accept the
# warned skip), and a net connection.
#
# Everything lands in one timestamped log under logs/; the morning summary
# is the last block of it.
set -uo pipefail

RECIPE="${RECIPE:-recipes/recipe.gauntlet-code-0.5B.yaml}"
OUT_ROOT="${OUT_ROOT:-gauntlet-code-runs/0.5B}"
RUN_COIL="${RUN_COIL:-0}"
LOG="logs/gauntlet-code-$(date +%Y%m%d-%H%M%S).log"

mkdir -p logs
exec > >(tee -a "$LOG") 2>&1

step() { printf '\n===== %s =====  (%s)\n' "$1" "$(date +%H:%M:%S)"; }
die()  { printf '\n*** FAILED at %s: %s ***\nThe log: %s\n' \
             "$(date +%H:%M:%S)" "$1" "$LOG"; exit 1; }

step "0/8 loop venv (check, make if absent)"
if ! ms-moe-maker loop-venv; then
    echo "   no loop venv - creating it now"
    ms-moe-maker loop-venv --make || die "loop-venv --make"
fi

step "1/8 validate"
ms-moe-maker validate "$RECIPE" || die "validate"

step "2/8 plan (preflight, nothing run)"
ms-moe-maker build "$RECIPE" --plan --offline || die "plan"

step "3/8 build (resume-cheap)"
ms-moe-maker build "$RECIPE" --json || die "build"

step "4/8 eval (2/3 are findings, not crashes)"
set +e
ms-moe-maker eval "$RECIPE"
EVAL_RC=$?
set -e
case $EVAL_RC in
    0) echo "   eval: clean - no dead experts, everything measured" ;;
    2) echo "   eval: DEAD EXPERTS or below threshold - read eval_report.json" ;;
    3) echo "   eval: unmeasurable - nothing failed, nothing was proven either" ;;
    *) die "eval crashed (exit $EVAL_RC)" ;;
esac

step "5/8 deltas pack"
ms-moe-maker deltas "$RECIPE" || die "deltas pack"

step "6/8 bundle --deltas"
ms-moe-maker bundle "$RECIPE" --deltas || die "bundle"

step "7/8 materialize --gguf (the trust wall)"
ARCHIVE="$OUT_ROOT/msmoe_deltas"
[ -f "$ARCHIVE/manifest.json" ] \
    || die "no archive at $ARCHIVE - the deltas step did not leave one?"
ms-moe-maker deltas "$ARCHIVE" --materialize --gguf || die "materialize"

if [ "$RUN_COIL" = "1" ]; then
    step "8/8 coil --target-enrichment 1.3 (3 turns)"
    ms-moe-maker coil "$RECIPE" --target-enrichment 1.3 --max-coils 3 || true
fi

step "DONE - the morning summary"
echo "  GGUF:          $OUT_ROOT/msmoe-0.5B-f16.gguf"
echo "  eval report:   $OUT_ROOT/eval_report.json"
echo "  loop probe:    $OUT_ROOT/loop_probe.json  (+ loop_probe.md)"
echo "  delta archive: $OUT_ROOT/msmoe_deltas"
echo "  bundle:        gauntlet-code-0.5B.zip"
echo "  log:           $LOG"
