"""`ms-moe-maker smoke` - does the GGUF generate at all, outside Python?"""
from __future__ import annotations

import sys

from ._common import _build_output_dir, _find_gguf, _load_recipe


def _cmd_smoke(args):
    """Smoke-test the GGUF model — proves it generates outside Python."""
    from ..moe.export import smoke_gguf
    from ..run.events import Events

    rec, errs, warns = _load_recipe(args.recipe, quiet=bool(args.json),
                                    defaults_path=getattr(args, 'defaults', None))
    if rec is None:
        return 1

    events = Events(enabled=bool(args.json))
    say = events.say if args.json else print

    from ..config.pipeline import build_config
    config = build_config(rec)

    output_dir = _build_output_dir(rec)
    if not output_dir:
        say("ERROR: could not resolve output directory from recipe.")
        events.error(stage="smoke",
                     message="could not resolve output directory from recipe.")
        events.done(ok=False)
        return 1

    gguf_path = _find_gguf(output_dir)
    if not gguf_path:
        say(f"ERROR: no GGUF file found in {output_dir}.")
        say(f"  Run 'ms-moe-maker build {args.recipe}' first.")
        events.error(stage="smoke",
                     message=f"no GGUF file found in {output_dir}")
        events.done(ok=False)
        return 1

    say(f"\n{'=' * 60}")
    say(f"Smoking GGUF: {gguf_path}")
    say(f"{'=' * 60}")

    events.started(command="smoke", recipe_id=rec.recipe_id())

    if args.dryrun:
        say(f"[DRY-RUN] Would smoke-test: {gguf_path}")
        events.done(ok=True, dryrun=True)
        return 0
    
    try:
        # THE RECIPE IS THE FLOOR, THE FLAGS OVERRIDE IT. rec.smoke was
        # documented, parsed, and then ignored here - exactly the gap eval had,
        # where a block the README tells people to write reached nothing.
        #
        # llama_cpp_dir is passed because smoke previously searched PATH alone
        # while the build searched the llama.cpp tree, so an ordinary checkout
        # worked during a build and not for the command whose whole job is to
        # run it.
        #
        # smoke.script REPLACES the built-in entirely, same contract as the
        # build's export smoke: the script gets the GGUF path as argv[1], and
        # its exit code IS the verdict.
        script = getattr(rec.smoke, "script", "") or ""
        if script.strip():
            import subprocess
            script = script.strip()
            say(f"   smoke.script: {script} {gguf_path}")
            r = subprocess.run([sys.executable, script, gguf_path],
                               capture_output=True, text=True, timeout=3600)
            say((r.stdout or "").strip())
            if r.stderr:
                say((r.stderr or "").strip())
            if r.returncode != 0:
                events.done(ok=False)
                return 2
            # SAME PROOF MARKER AS THE BUILD'S CUSTOM SMOKE. The proof belongs
            # to the bytes it was run against: a smoke passed via smoke.script
            # must be visible to export_is_done() exactly like the built-in
            # proof, or every resume re-runs it forever. Same content as
            # export._run_custom_smoke writes.
            with open(gguf_path + ".smokepass.txt", "w",
                      encoding="utf-8") as fh:
                fh.write(f"custom script {script}\n")
            events.done(ok=True)
            return 0

        ok = smoke_gguf(
            gguf_path,
            tokens=args.tokens or rec.smoke.tokens,
            timeout=args.timeout or rec.smoke.timeout,
            prompt=rec.smoke.prompt,
            llama_cpp_dir=config.llama_cpp_dir,
        )
    except Exception as exc:
        say(f"\nSmoke test FAILED: {exc}")
        import traceback
        traceback.print_exc()
        events.error(stage="smoke", message=str(exc))
        events.done(ok=False)
        return 2

    if ok:
        say("\nSmoke test PASSED — model generates text outside Python.")
        events.done(ok=True)
        return 0
    else:
        say("\nSmoke test FAILED — model did not produce valid output.")
        events.done(ok=False)
        return 2
