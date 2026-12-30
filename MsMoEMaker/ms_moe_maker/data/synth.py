"""Data pipeline — corpora in, JSONL out: scraping and teacher generation.

Four jobs:
  1. Collect corpora from HuggingFace shards, HF datasets, GitHub tarballs
     and local files (adaptive shard loading for the stack scan).
  2. Generate tools (MCP) traces via teacher-model rejection sampling.
  3. Generate reasoning traces (<think>…answer pairs) for reasoning experts.
  4. Generate plain domain text for other generated (synth) experts.

Each function writes a JSONL file and returns its path.  All functions are
idempotent: they skip if the target already exists (unless force=True).

The adaptive shard loader fetches one HuggingFaceCode/stack-v3-train shard at
a time, deduplicates by content hash, and retires each language as soon as it
has enough TOKENS and DOCUMENTS.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# MODULE LEVEL ON PURPOSE. `cfg` used to be imported inside collect_corpus and
# three other functions, and then referenced from _collect_from_shards, which
# imported nothing - so `cfg.safe_name(...)` there was a NameError that only
# fired once a real build reached the shard scan. Killed the first real Spark run
# at stage 1.
#
# Same shape as the `import moe_stitch` bug in stitch.py: a module bound LOCAL
# to one function and read as a GLOBAL in another. Python does not complain
# until the line executes, so a rarely-taken branch hides it indefinitely.
#
# config imports only the standard library at module scope, so hoisting it
# costs the no-torch-on-a-laptop promise nothing and removes the whole class of
# failure for this name. Heavy imports (torch, transformers, datasets) stay
# inside their functions, where they belong.
from ..config import pipeline as cfg
from ..run import stages as st

# ---------------------------------------------------------------------------
# Corpus collection
# ---------------------------------------------------------------------------

# THE STACK CORPUS, NAMED ONCE. Preflight has to check the same string the
# scan will actually request - a reachability check against a repo id that is
# merely similar to the real one is worse than no check, because it passes.
STACK_REPO = "HuggingFaceCode/stack-v3-train"


def _src_get(src, key, default=None):
    """Read one field off a Source, whichever shape it arrived in.

    The real pipeline passes Source dataclasses; old callers and tests pass
    dicts. The `getattr(src, ...) or src.get(...)` pattern blew up on a
    dataclass the moment a field's default was FALSY: `glob` defaults to "",
    the `or` evaluated the dict-only fallback, and a real gauntlet run died
    at stage 1 with "Source object has no attribute 'get'". One reader, both
    shapes, no mixed fallbacks.
    """
    if isinstance(src, dict):
        return src.get(key, default)
    return getattr(src, key, default)


def collect_corpus(config, languages: Optional[List[str]] = None,
                   sources: Optional[Dict[str, Any]] = None,
                   callback=None,
                   token_budgets: Optional[Dict[str, int]] = None,
                   shard_caps: Optional[Dict[str, int]] = None,
                   present: Optional[set] = None) -> Dict[str, str]:
    """Pull all expert corpora into DATA_ROOT/{safe_name}_code.jsonl.

    Accepts Source info from the recipe so each expert can use its own
    HuggingFace dataset, local dir, or shard-scan target.

    Returns ``{safe_name: path, ...}`` for every language in the recipe.

    ``callback(stage_id, status, note)`` reports progress against a REAL STAGE
    ID from `stages`, with the expert named in the note.

    ``present``, when given, is a set the function fills with the safe names
    of every corpus it SKIPPED because the file was already on disk. The
    builder asks with it so a resume can be reported SKIPPED instead of DONE
    - the answer comes from the skip branches themselves, not from a
    parallel existence check that could drift from the floor logic.

    It used to pass the EXPERT NAME as the stage id - callback("python", ...) -
    and the manifest writer creates a stage for any id it does not recognise,
    so a two-expert run grew phantom "python" and "csharp" stages alongside
    the eight real ones. The count then read 8/9 with nine entries, and any
    viewer painting from the manifest would draw stages that do not exist in
    stages.plan(). Corpus collection is progress WITHIN data.corpus, not a
    stage of its own.
    so the runner can update manifest stage notes.
    """

    sources = sources or {}
    safe_map = {lang: cfg.safe_name(lang) for lang in (languages or [])}
    results = {}

    # ── 1. Handle recipe sources (kind=hf, kind=local) ────────────────────
    for expert_name, src in sources.items():
        safe = safe_map.get(expert_name, cfg.safe_name(expert_name))
        out_path = os.path.join(config.data_root, f"{safe}_code.jsonl")

        # reasoning: true GENERATES reasoning traces instead of scraping. Skip
        # here — generate_reasoning_traces handles it in the synth stage.
        if _src_get(src, 'reasoning', False):
            continue

        # Skip if already present (unless forced)
        if not config.force and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            kind = _src_get(src, 'kind', '')
            print(f"[skip] {expert_name} dataset already present at {out_path}")
            if callback:
                callback(st.DATA_CORPUS, "running", f"{expert_name}: already present")
            if present is not None:
                present.add(safe)
            results[safe] = out_path
            continue

        kind = _src_get(src, 'kind', '')

        if kind == "hf":
            repo = _src_get(src, 'repo', '')
            text_field = _src_get(src, 'text_field', 'code')
            split = _src_get(src, 'split', 'train')
            if not repo:
                print(f"   [skip] {expert_name}: no repo specified")
                continue
            out_path = _collect_hf(repo, text_field, split,
                                   out_path, config, callback, expert_name)
            if out_path:
                results[safe] = out_path

        elif kind == "gh":
            repo = _src_get(src, 'repo', '')
            glob_pat = _src_get(src, 'glob', '') or "**/*.md"
            ref = _src_get(src, 'ref', None)
            subdir = _src_get(src, 'subdir', None)
            if not repo:
                print(f"   [skip] {expert_name}: no repo specified")
                continue
            out_path = _collect_gh(repo, glob_pat, ref, subdir, out_path,
                                   config, callback, expert_name)
            if out_path:
                results[safe] = out_path

        elif kind == "local":
            path = _src_get(src, 'path', '')
            glob_pat = _src_get(src, 'glob', '') or "**/*.txt"
            if not path:
                print(f"   [skip] {expert_name}: no path specified")
                continue
            out_path = _collect_local(path, glob_pat, out_path,
                                      config, callback, expert_name)
            if out_path:
                results[safe] = out_path

        elif kind == "stack":
            # Stack sources go through the shard scan (handled below)
            pass

        elif kind == "synth":
            # Synth sources are handled by generate_agent_traces, not corpus
            pass

        else:
            # Unknown kind — fall through to shard scan
            pass

    # ── 2. Handle kind=stack sources ──────────────────────────────────────
    stack_languages = []
    stack_names: Dict[str, str] = {}   # scanned LANGUAGE -> the EXPERT that wants it
    stack_caps: Dict[str, int] = {}
    stack_targets: Dict[str, int] = {}
    for expert_name, src in sources.items():
        kind = _src_get(src, 'kind', '')
        if kind == "stack":
            lang = _src_get(src, 'language', '') or expert_name
            stack_languages.append(lang)
            stack_names[lang] = expert_name
            # PER-SOURCE KNOBS, finally threaded. Source.max_shards narrows the
            # scan window for this expert; Expert.tokens overrides the token
            # budget it hunts for. Both ride in from the recipe via builder.
            asked_cap = (shard_caps or {}).get(expert_name)
            if asked_cap and int(asked_cap) > 0:
                stack_caps[lang] = int(asked_cap)
            asked_tok = (token_budgets or {}).get(expert_name)
            if asked_tok and int(asked_tok) > 0:
                stack_targets[lang] = int(asked_tok)

    # ── 3. Fall-through languages (not covered by sources) ────────────────
    # ONLY expert names that have NO source. The old line was
    # `list(safe_map.keys())` — every expert name — so a `kind: hf` expert
    # that is also a CODE_LANGUAGE ("powershell", "shell") had its HF corpus
    # silently overwritten by the shard scan, and a `kind: synth` expert was
    # scanned as if it were a code language. Filter to what the recipe
    # actually left unsourced.
    remaining_languages = [n for n in (languages or []) if n not in sources]
    if stack_languages:
        # Stack: scan shards filtered by the specified language(s)
        print(f"\nShard scan for stack sources: {stack_languages}")
        scanned = _collect_from_shards(stack_languages, config, callback,
                                       names=stack_names, caps=stack_caps,
                                       targets=stack_targets, present=present)
        results.update(scanned)

    if remaining_languages:
        # Normalize to CODE_LANGUAGES for shard scan (case fix: "python" → "Python")
        normalized = []
        name_lookup = {}  # CODE_LANG → expert_name for safe_map
        for expert_name in remaining_languages:
            safe = safe_map.get(expert_name, cfg.safe_name(expert_name))
            # Map to CODE_LANGUAGES if possible
            mapped = _expert_to_code_lang(expert_name)
            if mapped and mapped not in [n for n in normalized]:
                normalized.append(mapped)
                name_lookup[mapped] = expert_name
            elif not mapped:
                # THE GUARD USED TO BE `elif not normalized:` - on the LIST
                # BEING EMPTY, not on this expert being unmappable. So the
                # second and every later expert whose name is not a
                # CODE_LANGUAGE was dropped on the floor without a word:
                # ["monster_manual", "lore", "dm_guide"] scanned one language
                # and the stage cheerfully reported "collected 1 corpora".
                normalized.append(cfg.safe_name(expert_name))
                name_lookup[cfg.safe_name(expert_name)] = expert_name

        if normalized:
            # No re-map afterwards: the scan keys by expert name itself now.
            # Re-keying here could never fix the FILENAME anyway, and the
            # filename is what cli/_common.py and the expert gate go looking
            # for on disk.
            scanned = _collect_from_shards(normalized, config, callback,
                                           names=name_lookup, present=present)
            results.update(scanned)

    return results


def _expert_to_code_lang(expert_name: str) -> Optional[str]:
    """Map an expert name to a CODE_LANGUAGE if possible.

    'python' → 'Python', 'csharp' → 'C#', etc.
    Returns None if no mapping exists.
    """
    # Reverse lookup: lowercase expert name → CODE_LANGUAGE
    for lang in cfg.CODE_LANGUAGES:
        if cfg.safe_name(lang) == expert_name.lower():
            return lang
    return None


# ONE LINE BIGGER THAN THIS IS NOT A TRAINING ROW. pyarrow's JSON parser
# refuses a whole file when a single document exceeds its capacity; the
# direct fallback below skips such lines with a counted note instead. A row
# that big would be truncated by training to max_seq_length anyway - it is
# a dataset defect, not data.
MAX_HF_ROW_BYTES = 64 << 20


def _iter_jsonl_rows(path: str):
    """Yield dicts from a jsonl/ndjson file, one line at a time.

    The direct-parsing core of the HF fallback: plain python, streaming, so
    a pathological line is skipped - not loaded, not fatal. Counts are the
    CALLER's to report; this yields and forgets.
    """
    import gzip

    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or len(line) > MAX_HF_ROW_BYTES:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                yield row


def _hf_jsonl_direct(repo: str, config):
    """The fallback when load_dataset's generator refuses the files: pick
    the dataset's jsonl and stream it directly. Returns (rows_iterable,
    filename). One huge document becomes one skipped line, never a dead
    corpus."""
    from huggingface_hub import hf_hub_download, list_repo_files

    files = list_repo_files(repo, repo_type="dataset")
    candidates = [f for f in files
                  if f.endswith(".jsonl") or f.endswith(".ndjson")
                  or f.endswith(".jsonl.gz") or f.endswith(".json")]
    if not candidates:
        raise RuntimeError(
            f"{repo} has no json/jsonl files to parse directly "
            f"(saw: {files[:8]})")
    chosen = candidates[0]
    path = hf_hub_download(repo, chosen, repo_type="dataset")
    return _iter_jsonl_rows(path), chosen


def _hf_rows(rows, text_field: str, repo: str, config):
    """The shared filter-and-cap core: keep only documents that could be
    training rows, dedupe by content hash, stamp provenance, stop at the
    token target or the document ceiling. Returns (kept, stop_reason)."""
    kept, seen, kept_chars = [], set(), 0
    stop_reason = "source exhausted"
    for row in rows:
        content = row.get(text_field) or ""
        if len(content) < 10:
            continue
        nlines = content.count("\n")
        if nlines < 3 or nlines > 10000:
            continue
        h = hashlib.sha1(content.encode("utf-8", "ignore")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        kept.append({"text": content, "repo": repo})
        kept_chars += len(content)
        if kept_chars / config.chars_per_token_est >= config.collect_token_target:
            stop_reason = "token target met"
            break
        if len(kept) >= config.num_code_samples:
            stop_reason = f"hit the {config.num_code_samples}-document ceiling"
            break
    return kept, stop_reason, kept_chars


def _collect_hf(repo: str, text_field: str, split: str,
                out_path: str, config, callback=None, lang: str = "") -> Optional[str]:
    """Load a HuggingFace dataset and write JSONL.

    THE DIRECT FALLBACK. load_dataset's generator parses with pandas and
    pyarrow, and pyarrow refuses a whole FILE when one document exceeds its
    capacity - one pathological row in the powershell dataset took the
    entire corpus down with "CAPACITY: This parser can't support a document
    that big". When the generator refuses, the collector parses the jsonl
    itself, line by line: the same filters, the same provenance stamping,
    one skipped line instead of a dead expert.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print(f"   [skip] {lang}: datasets package not installed")
        return None

    try:
        ds = load_dataset(repo, split=split, cache_dir=config.hf_home)
    except Exception as exc:
        print(f"   {lang}: load_dataset refused {repo} "
              f"({exc.__class__.__name__}: {str(exc)[:200]})")
        print(f"   {lang}: parsing the dataset files directly instead - "
              f"one huge document is one skipped line, not a dead corpus")
        rows, chosen = _hf_jsonl_direct(repo, config)
        print(f"   {lang}: streaming {chosen}")
    else:
        cols = set(ds.column_names)
        if text_field not in cols:
            print(f"   ERROR: {repo} has no {text_field!r} column — "
                  f"available: {sorted(cols)}")
            return None
        print(f"   {len(ds)} rows, columns {sorted(cols)}")
        rows = ds

    kept, stop_reason, kept_chars = _hf_rows(rows, text_field, repo, config)

    if len(kept) < config.min_samples_per_expert:
        print(f"   ERROR: {lang}: only {len(kept)} samples from {repo} "
              f"(min {config.min_samples_per_expert})")
        return None

    _atomic_write_jsonl(out_path, kept)

    print(f"   [{lang}] {len(kept)} samples, ~{kept_chars/config.chars_per_token_est/1e6:.1f}M "
          f"est. tokens → {out_path}  ({stop_reason})")
    if callback:
        callback(st.DATA_CORPUS, "running", f"{lang}: {len(kept)} samples")
    return out_path


def _glob_to_regex(pattern: str) -> "re.Pattern":
    """Translate a path glob to a regex with REAL `**` semantics.

    fnmatch is the obvious tool here and it is the wrong one: it has no
    concept of a path separator, so `*` happily eats `/` and `**` means
    nothing in particular. The visible consequence is that `docs/**/*.md` -
    which every developer reads as "markdown anywhere under docs, including
    directly in it" - does NOT match `docs/README.md` under fnmatch, because
    the pattern demands a literal slash between the two wildcards.

    That failure is silent and it looks like an empty repository. Caught by
    the tests here, which is what tests on a fetcher are for.

    The rules, matching what pathlib and every shell mean by them:
        **/  zero or more directories   -> (?:.*/)?
        **   anything, slashes included -> .*
        *    anything within ONE segment-> [^/]*
        ?    one character, not a slash -> [^/]
    """
    import re as _re
    out = []
    i, n = 0, len(pattern)
    while i < n:
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")      # zero or more directories
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(_re.escape(c))
            i += 1
    return _re.compile("^" + "".join(out) + "$")


def _fetch_gh_tarball(repo: str, ref: Optional[str]) -> Tuple[Optional[bytes], str]:
    """Download a whole ref as one .tar.gz. Returns (bytes, ref-used).

    ONE TARBALL, NOT A CLONE. codeload serves a ref as a single archive, so
    this is one request with no git binary on the box and no history
    downloaded - for a docs repo the history is usually most of the bytes and
    none of the corpus.

    The default ref is HEAD on purpose: codeload resolves the repo's own
    default branch, so nobody has to know whether a project says `main` or
    `master`. Guessing `main` and 404ing on an older repo is the kind of
    papercut that reads as "your tool is broken".

    Public repos only, deliberately. A token would have to be read from the
    environment, stored in a recipe, or prompted for - and a recipe is a
    document people SHARE, which makes it the wrong object to put a credential
    in.

    Split out from the parsing half so the parsing half can be tested without
    a network. That is not hypothetical tidiness: this function could not be
    exercised where it was written, so everything it does NOT do now lives in
    _corpus_from_tarball, which can be.
    """
    import urllib.error
    import urllib.request

    url = f"https://codeload.github.com/{repo}/tar.gz/{ref or 'HEAD'}"
    req = urllib.request.Request(url, headers={
        # GitHub is entitled to refuse an anonymous client with no identity.
        "User-Agent": "ms-moe-maker (+https://github.com/ChadRoesler/MsMoEMaker)",
        "Accept": "application/x-gzip",
    })
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read(), (ref or "HEAD")
    except urllib.error.HTTPError as exc:
        hint = ""
        if exc.code == 404:
            hint = (" - check owner/name and the ref; private repos are not "
                    "supported")
        elif exc.code in (403, 429):
            hint = (" - rate-limited or blocked. codeload allows anonymous "
                    "downloads, so this is usually a network policy between "
                    "you and GitHub rather than the repo")
        print(f"   gh {repo}@{ref or 'HEAD'}: HTTP {exc.code}{hint}")
    except (urllib.error.URLError, OSError) as exc:
        print(f"   gh {repo}@{ref or 'HEAD'}: {exc}")
    return None, ""


def _corpus_from_tarball(tar_bytes: bytes, glob_pattern: str,
                         subdir: Optional[str], config) -> List[Dict[str, str]]:
    """Turn a codeload tarball into corpus rows. No network, so: testable."""
    import io
    import tarfile

    matches = _glob_to_regex(glob_pattern)
    kept: List[Dict[str, str]] = []
    seen = set()
    kept_chars = 0

    try:
        tf = tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz")
    except tarfile.TarError as exc:
        print(f"   ERROR: not a readable tarball: {exc}")
        return []

    with tf:
        for member in tf:
            if not member.isfile():
                continue
            # codeload prefixes every path with "<name>-<sha>/". Strip it, so a
            # recipe's glob is written against the REPO and not against a
            # directory name that changes with every commit.
            parts = member.name.split("/", 1)
            rel = parts[1] if len(parts) == 2 else parts[0]
            if subdir:
                pre = subdir.strip("/") + "/"
                if not rel.startswith(pre):
                    continue
                rel = rel[len(pre):]
            if not matches.match(rel):
                continue
            if member.size > 2_000_000:      # a 2 MB "text" file is a blob
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            try:
                content = fh.read().decode("utf-8", "ignore")
            except OSError:
                continue

            if len(content) < 10:
                continue
            nlines = content.count("\n")
            if nlines < 3 or nlines > 10000:
                continue
            h = hashlib.sha1(content.encode("utf-8", "ignore")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            # The tarball's top-level directory is the repo. `repo` itself
            # is not in scope here on purpose - this function takes bytes so
            # it can be tested without a network.
            kept.append({"text": content,
                         "repo": member.name.split("/", 1)[0],
                         "path": member.name, "lang": "gh"})
            kept_chars += len(content)
            if (config.collect_token_target
                    and kept_chars / config.chars_per_token_est
                    >= config.collect_token_target):
                break
            if len(kept) >= config.num_code_samples:
                break
    return kept


def _collect_gh(repo: str, glob_pattern: str, ref: Optional[str],
                subdir: Optional[str], out_path: str,
                config, callback=None, lang: str = "") -> Optional[str]:
    """Pull text files out of a public GitHub repo into a corpus JSONL."""
    if "/" not in repo:
        print(f"   ERROR: gh repo {repo!r} must be owner/name")
        return None

    tar_bytes, used_ref = _fetch_gh_tarball(repo, ref)
    if tar_bytes is None:
        print(f"   ERROR: could not fetch {repo} (public repos only)")
        return None
    print(f"   [{lang}] fetched {repo}@{used_ref} "
          f"({len(tar_bytes) / 2**20:.1f} MB)")

    kept = _corpus_from_tarball(tar_bytes, glob_pattern, subdir, config)

    if len(kept) < config.min_samples_per_expert:
        print(f"   ERROR: gh: only {len(kept)} samples from {repo} matching "
              f"{glob_pattern!r} (min {config.min_samples_per_expert}). The "
              f"glob is matched against paths RELATIVE to the repo root, so "
              f"'docs/**/*.md', not '**/docs/**/*.md'.")
        return None

    _atomic_write_jsonl(out_path, kept)

    print(f"   [{lang}] {len(kept)} samples from {repo} → {out_path}")
    if callback:
        callback(st.DATA_CORPUS, "running", f"{lang}: {len(kept)} samples from {repo}")
    return out_path


def _collect_local(path: str, glob_pattern: str, out_path: str,
                   config, callback=None, lang: str = "") -> Optional[str]:
    """Read local text files matching glob and write JSONL."""
    import glob as globmod

    if not os.path.exists(path):
        print(f"   ERROR: local path {path} does not exist")
        return None

    kept, seen, kept_chars = [], set(), 0

    # SORTED, because the loop below BREAKS at the token target: unsorted,
    # which documents make it into the corpus is whatever order the filesystem
    # happened to hand back, so the same directory collects a different corpus
    # on a different box (or after a copy) under the same build id.
    for filepath in sorted(globmod.glob(os.path.join(path, glob_pattern), recursive=True)):
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except (OSError, IOError):
            continue

        if len(content) < 10:
            continue
        nlines = content.count("\n")
        if nlines < 3 or nlines > 10000:
            continue
        h = hashlib.sha1(content.encode("utf-8", "ignore")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        kept.append({"text": content, "repo": path,
                     "path": str(filepath), "lang": "local"})
        kept_chars += len(content)
        if kept_chars / config.chars_per_token_est >= config.collect_token_target:
            break
        if len(kept) >= config.num_code_samples:
            break

    if len(kept) < config.min_samples_per_expert:
        print(f"   ERROR: local: only {len(kept)} samples from {path} "
              f"(min {config.min_samples_per_expert})")
        return None

    _atomic_write_jsonl(out_path, kept)

    print(f"   [{lang}] {len(kept)} local samples → {out_path}")
    if callback:
        callback(st.DATA_CORPUS, "running", f"{lang}: {len(kept)} local samples")
    return out_path


def _atomic_write_jsonl(out_path: str, rows: List[Dict[str, Any]]) -> None:
    """Write a corpus file so a reader sees either nothing or the whole thing.

    A crash mid-write used to leave a truncated non-empty file that the next
    run skipped on existence alone, training on a half-written corpus with a
    possibly half-written final JSON line. Partial + fsync + rename.
    """
    tmp_path = out_path + ".partial"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        for item in rows:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, out_path)


def _repo_label(repo: Dict[str, Any], fallback: str = "") -> str:
    """A name for the repo this shard row represents.

    The row IS the repo, so IDENTITY never depends on finding a name - the
    per-repo cap counts within a row and is correct regardless. This is only
    the LABEL, and a label that invents a repo name is worse than one that
    admits it does not have one.

    The first version took the first two components of files[0].file_path,
    which is owner/name in a github-shaped corpus and nonsense here: a
    markdown file at repo root has no directory at all, so every project's
    README collapsed into a single fake repo called "README.md" and the
    report announced that 26% of the corpus came from it. The stack schema is
    (content, content_id, file_path, language) - there IS no repo name in it.

    So: a real name field if one exists; else the longest common directory
    prefix across this repo's files, which is a genuine signature of a repo
    laid out in subdirectories; else the synthetic row id, which is honest
    about being an id rather than a name.
    """
    # repo_path FIRST, because the corpus actually has it and two versions of
    # this function guessed instead. The row-keys line printed by the schema
    # check exists for exactly this: the shard rows carry
    #   ['commit_id', 'files', 'github_metadata', 'num_files', 'repo_id',
    #    'repo_path']
    # and every key this used to look for was absent, so it fell through to a
    # path heuristic and reported the result as a repo name. Guessing at a
    # field is a bug; guessing when the real field is one print statement away
    # is an avoidable one.
    for key in ("repo_path", "repo_name", "repository", "repo", "repo_id",
                "name", "id", "max_stars_repo_name"):
        v = repo.get(key)
        if isinstance(v, str) and v:
            return v

    files = repo.get("files") or []
    dirs = []
    for f in files[:64]:
        path = (f.get("file_path") or "").strip("/")
        parts = [p for p in path.split("/") if p][:-1]      # drop the filename
        if parts:
            dirs.append(parts)
    if dirs:
        common = dirs[0]
        for parts in dirs[1:]:
            keep = 0
            for a, b in zip(common, parts):
                if a != b:
                    break
                keep += 1
            common = common[:keep]
            if not common:
                break
        if common:
            return "/".join(common[:2])
    return fallback or "<row>"


def _diversity(counter, total: int) -> Tuple[int, str, float]:
    """(distinct repos, biggest contributor, its share of the corpus)."""
    if not counter or not total:
        return (0, "", 0.0)
    name, n = counter.most_common(1)[0]
    return (len(counter), name, n / total)


def _line_reuse(docs: List[Dict[str, Any]], sample: int = 300) -> float:
    """Fraction of non-blank lines that are repeats, over a sample.

    The cheap tell for a templated corpus. On a real build this separated a
    C# bucket at 82.4% from a Python bucket at 34.1% - and the 82.4% one was
    a single company's application, where 78% of files opened with the same
    proprietary `using` and every method was wrapped in the same trace-log
    call. It trained beautifully and learned a house style.
    """
    lines: List[str] = []
    for d in docs[:sample]:
        for line in (d.get("text") or "").splitlines():
            line = line.strip()
            if line:
                lines.append(line)
    if not lines:
        return 0.0
    return 1.0 - (len(set(lines)) / len(lines))


def _collect_from_shards(languages: List[str], config,
                         callback=None,
                         names: Optional[Dict[str, str]] = None,
                         caps: Optional[Dict[str, int]] = None,
                         targets: Optional[Dict[str, int]] = None,
                         present: Optional[set] = None) -> Dict[str, str]:
    """Adaptive shard scan — fetch stack-v3-train shards until every language is satisfied.

    THE LANGUAGE IS WHAT GETS SCANNED; THE EXPERT IS WHAT GETS KEYED AND FILED.
    `names` maps each scanned language to the expert that asked for it, and
    both the returned keys and the on-disk `*_code.jsonl` names come from the
    expert. Keying by language instead was a build-killer: an expert named
    `dotnet` with `language: C#` wrote csharp_code.jsonl and returned the key
    `csharp`, while run/builder.py and cli/_common.py look corpora up by expert
    name - so the run died on "No data path for expert dotnet" AFTER the full
    45 GB shard scan. And silently, an `hf` expert literally named `csharp`
    plus a stack expert with `language: C#` both landed on csharp_code.jsonl
    and clobbered each other.
    """
    from huggingface_hub import hf_hub_download, list_repo_files
    from collections import Counter

    cap = min(config.max_shards, 1000)  # safe cap
    # Per-language windows and budgets: source.max_shards / expert.tokens,
    # both of which default to the run-wide values when the recipe is silent.
    cap_for = {l: min(config.max_shards, int(caps[l])) for l in languages
               if l in caps and int(caps[l]) > 0} if caps else {}
    target_for = {l: int(targets[l]) for l in languages
                  if l in targets and int(targets[l]) > 0} if targets else {}
    names = names or {}
    safe_map = {l: cfg.safe_name(names.get(l, l)) for l in languages}

    # Check if everything is already on disk - AND MEETS THE FLOOR. The
    # min_samples floor used to be enforced only on the collect path, so a
    # truncated or tiny existing corpus was skipped and trained on anyway.
    # A file below the floor is treated as absent: that language re-collects.
    ready = {}
    for l in languages:
        p = os.path.join(config.data_root, f"{safe_map[l]}_code.jsonl")
        if config.force or not os.path.exists(p) or os.path.getsize(p) <= 0:
            continue
        with open(p) as fh:
            n = sum(1 for _ in fh)
        if n >= config.min_samples_per_expert:
            ready[l] = p
        else:
            print(f"   [{l}] existing corpus has {n} samples - below the "
                  f"{config.min_samples_per_expert} floor, re-collecting")
    if not config.force and set(ready) == set(languages):
        print("[skip] code datasets already built:")
        for l, p in ready.items():
            with open(p) as fh:
                n = sum(1 for _ in fh)
            print(f"          {l:12} {n:>7} samples  ({p})")
        if present is not None:
            present.update(safe_map[l] for l in languages)
        return {safe_map[l]: p for l, p in ready.items()}
    elif ready:
        print(f"   reusing {len(ready)} existing corpora; collecting the rest")
        if present is not None:
            present.update(safe_map[l] for l in ready)
        languages = [l for l in languages if l not in ready]

    repo_id = STACK_REPO
    all_files = list_repo_files(repo_id, repo_type="dataset")
    shard_files = sorted(f for f in all_files if f.startswith("data/part-") and f.endswith(".parquet"))
    if not shard_files:
        raise RuntimeError(f"no data/part-*.parquet shards found in {repo_id}")

    cap = min(config.max_shards, len(shard_files))
    print(f"{len(shard_files)} shards available; will pull at most {cap} "
          f"(~{cap * 0.57:.0f} GB) until every language holds "
          f"~{config.collect_token_target/1e6:.1f}M est. tokens")

    # ONE REPO MUST NOT BE THE CORPUS.
    #
    # The quota is in TOKENS and a single large repository can satisfy it
    # before the scan ever reaches a second one. Measured: a C# bucket hit its
    # 1.8M-token target from 658 files in shard 1, of which 515 imported the
    # same proprietary namespace - one Japanese enterprise application, 78% of
    # the corpus, held-out perplexity 1.33. Every downstream check passed. The
    # expert trained, diverged from its neighbour at 263x chance, and won its
    # own domain by 0.43 nats. It was an expert in one company's house style
    # and nothing in the pipeline could tell.
    #
    # Verbose languages are where this bites: C#, Java, Go with generated
    # bindings, anything with a codegen culture. Python needed 1754 files for
    # the same token count and got real spread for free.
    #
    # The cap is per repo PER LANGUAGE, so a monorepo that legitimately holds
    # both still contributes to both - it just cannot BE either.
    # 0 means NO cap (a real answer); only "unset" falls back to 20. The old
    # line was `or 20`, so per_repo_cap: 0 - "one repo may be the whole
    # corpus" - was silently rewritten to 20.
    per_repo_cap = getattr(config, "per_repo_cap", None)
    if per_repo_cap is None:
        per_repo_cap = 20

    buckets = {lang: [] for lang in languages}
    chars = {lang: 0 for lang in languages}
    seen = {lang: set() for lang in languages}
    repos_for = {lang: Counter() for lang in languages}
    capped_hits = {lang: 0 for lang in languages}
    done = set()
    repos_scanned = 0
    shards_used = 0
    schema_checked = False

    for shard_no, fname in enumerate(shard_files[:cap], 1):
        hunting = [l for l in languages
                   if l not in done and shard_no <= cap_for.get(l, cap)]
        print(f"\n--- shard {shard_no}/{cap}  (still hunting: {hunting})")
        local = hf_hub_download(repo_id, fname, repo_type="dataset",
                                cache_dir=config.shard_cache)

        try:
            from datasets import load_dataset
            ds = load_dataset("parquet", data_files=[local], split="train")
        except Exception as exc:
            print(f"   failed to load shard {shard_no}: {exc}")
            continue

        shards_used = shard_no

        if not schema_checked:
            probe = ds[0]
            if "files" not in probe:
                raise RuntimeError(f"expected a 'files' column; got {sorted(probe.keys())}")
            fkeys = set(probe["files"][0].keys())
            required = {"content", "file_path", "language", "content_id"}
            missing = required - fkeys
            if missing:
                raise RuntimeError(f"schema drift: files[] missing {sorted(missing)}; "
                                   f"actual fields {sorted(fkeys)}")
            print(f"    [schema] files[] OK: {sorted(required)}")
            # ROW-LEVEL KEYS, PRINTED. The repo label was guessed from
            # file_path for want of knowing what else was on the row, and the
            # guess was wrong in a way that printed as a finding. One line of
            # output ends that permanently.
            print(f"    [schema] row keys: {sorted(probe.keys())}")

            # Language census
            census = Counter()
            for row in ds.select(range(min(200, len(ds)))):
                for f in row["files"]:
                    census[f["language"]] += 1
            print(f"    [langs] top names: {census.most_common(12)}")
            absent = [l for l in languages if l not in census]
            if absent:
                print(f"    [langs] NOTE {absent} unseen in 200 repos — rare or misspelled")
            schema_checked = True

        for repo in ds:
            repos_scanned += 1
            rlabel = _repo_label(repo, fallback=f"shard{shard_no}#{repos_scanned}")
            taken_here = {lang: 0 for lang in languages}
            for f in repo.get("files", []):
                lang = f.get("language")
                if lang not in languages or lang in done:
                    continue
                if f.get("is_vendor"):
                    continue
                if per_repo_cap and taken_here[lang] >= per_repo_cap:
                    capped_hits[lang] += 1
                    continue
                cid = f.get("content_id")
                if not cid or cid in seen[lang]:
                    continue
                content = f.get("content") or ""
                if len(content) < 10:
                    continue
                nlines = content.count("\n")
                if nlines < 3 or nlines > 10000:
                    continue
                seen[lang].add(cid)
                # PROVENANCE IS PART OF THE CORPUS, NOT A DEBUG AID.
                #
                # These rows used to be {"text": ...} and nothing else, so a
                # finished corpus could not answer the one question that
                # mattered about it: how much of this came from one project?
                # The collector knew - it was iterating repos - and threw the
                # answer away at write time. That is why the single-repo C#
                # corpus could only be diagnosed by inference from line reuse,
                # and why it could not be repaired after the fact at all.
                #
                # Purely additive: everything downstream reads `text`.
                buckets[lang].append({"text": content, "repo": rlabel,
                                      "path": f.get("file_path") or "",
                                      "lang": lang})
                chars[lang] += len(content)
                taken_here[lang] += 1
                repos_for[lang][rlabel] += 1

                # TWO UNITS, AND BOTH HAVE TO BE SATISFIED BEFORE WE STOP.
                #
                # The scan retires a language on TOKENS - that is the unit the
                # training schedule is actually denominated in. min_samples is
                # a floor on DOCUMENTS, and it used to be checked only AFTER
                # the loop had already broken out on "All languages
                # satisfied". So a run with min_samples above the doc count
                # the token target happens to need would stop hunting the
                # moment tokens were met, then fail a check it had stopped
                # trying to satisfy - and raising max_shards did nothing,
                # because the loop never reached another shard.
                #
                # Measured: `[Python] FULL at ~7.4M est. tokens (6778 docs)`
                # immediately followed by `buckets below min 9000`. The scan
                # was not stuck; it had declared success by one measure and
                # been failed by another.
                #
                # A floor that cannot steer the loop is not a floor, it is a
                # late assertion. Both now gate `done`.
                est_tok = chars[lang] / config.chars_per_token_est
                have_tokens = est_tok >= target_for.get(lang,
                                                        config.collect_token_target)
                have_docs = len(buckets[lang]) >= config.min_samples_per_expert
                if have_tokens and have_docs:
                    done.add(lang)
                    print(f"    [{lang}] FULL at ~{est_tok/1e6:.1f}M est. tokens "
                          f"({len(buckets[lang])} docs, shard {shard_no})")
                elif len(buckets[lang]) >= config.num_code_samples:
                    # The ceiling wins over both - it exists so a pathological
                    # language cannot eat the disk, and stopping is the point.
                    done.add(lang)
                    print(f"    [{lang}] hit the {config.num_code_samples}-doc "
                          f"CEILING with ~{est_tok/1e6:.1f}M est. tokens"
                          + ("" if have_docs else
                             f" - still under the {config.min_samples_per_expert}-doc "
                             f"floor, which the ceiling cannot be raised past"))
                elif have_tokens and not have_docs and shard_no == 1:
                    # Say it the FIRST time it happens, not after 80 shards.
                    print(f"    [{lang}] token target met at "
                          f"{len(buckets[lang])} docs; still hunting for the "
                          f"{config.min_samples_per_expert}-doc floor")

        del ds
        import gc
        gc.collect()
        print(f"    after shard {shard_no}: { {l: len(buckets[l]) for l in languages} }")
        if len(done) == len(languages):
            print("\nAll languages satisfied — stopping early.")
            break

    print(f"\nScanned {repos_scanned} repos across {shards_used} shard(s).")
    health: Dict[str, Dict[str, Any]] = {}
    for lang in languages:
        n = len(buckets[lang])
        est = chars[lang] / config.chars_per_token_est
        nrepos, top_repo, top_share = _diversity(repos_for[lang], n)
        reuse = _line_reuse(buckets[lang])
        health[lang] = {"docs": n, "est_tokens": est, "repos": nrepos,
                        "top_repo": top_repo, "top_repo_share": top_share,
                        "line_reuse": reuse, "capped": capped_hits[lang]}
        print(f"   {lang}: {n} docs, ~{est/1e6:.1f}M est. tokens, "
              f"{nrepos} repos "
              f"(largest {top_share:.1%}), line reuse {reuse:.0%}"
              + (f", {capped_hits[lang]} files skipped by the "
                 f"{per_repo_cap}/repo cap" if capped_hits[lang] else ""))

        # WARN, DO NOT REFUSE. Someone may want one codebase on purpose -
        # that is a legitimate expert. They should just never get it by
        # accident, which is what happened.
        if nrepos and top_share > 0.25:
            print(f"   [warn] {lang}: {top_share:.0%} of this corpus is one "
                  f"repo ({top_repo}). The expert will learn that project's "
                  f"house style as if it were the language. Raise "
                  f"corpus.per_repo_cap's strictness or widen the source.")
        if reuse > 0.7:
            print(f"   [warn] {lang}: {reuse:.0%} of lines are repeats - this "
                  f"reads as generated or templated code. Expect a very low "
                  f"held-out loss that means memorised form, not fluency.")

    # Minimum viable bucket check
    starved = {l: len(buckets[l]) for l in languages if len(buckets[l]) < config.min_samples_per_expert}
    if starved:
        # SAY WHICH LIMIT ACTUALLY STOPPED IT. "Raise max_shards" was the only
        # advice offered and it was the wrong advice in the common case: the
        # scan usually stops because it ran out of SHARDS, but it can also
        # stop because the corpus genuinely does not hold that much of this
        # language. Those need opposite responses and the message could not
        # tell them apart.
        ran_out_of_shards = shards_used >= cap
        detail = []
        for l, n in starved.items():
            tok = chars[l] / config.chars_per_token_est
            extra = ""
            if cap_for.get(l, cap) < cap:
                extra = f" (retired by source.max_shards={cap_for[l]})"
            detail.append(f"{l}: {n} docs (~{tok/1e6:.1f}M est. tokens){extra}")
        raise RuntimeError(
            f"corpus.min_samples is {config.min_samples_per_expert} docs and "
            f"these did not reach it after {shards_used} shard(s) — "
            + "; ".join(detail) + ". "
            + (f"The {cap}-shard cap (corpus.max_shards) is what stopped the "
               f"scan: raise it and the scan will keep hunting. "
               if ran_out_of_shards else
               f"The scan stopped before the {cap}-shard cap, so more shards "
               f"were available and something else retired these languages — "
               f"check the doc CEILING (corpus.max_samples="
               f"{config.num_code_samples}). ")
            + f"Note min_samples is a DOC floor while the training budget is "
              f"in TOKENS: at target_steps this run needs "
              f"~{config.collect_token_target/1e6:.1f}M tokens per expert, "
              f"which these languages reach at fewer documents than "
              f"{config.min_samples_per_expert}. If the token budget is what "
              f"you care about, lower min_samples; it is a floor against "
              f"training on scraps, not a way to ask for more data.")

    # Write JSONL - ATOMICALLY. The whole scan lived in RAM until this loop,
    # and a crash mid-write used to leave a truncated non-empty file that the
    # next run skipped on existence alone. Write a .partial, fsync, then
    # os.replace so a reader sees either the old file or the complete new one,
    # never a half-written final line.
    paths = {}
    for lang in languages:
        safe = safe_map[lang]
        out_path = os.path.join(config.data_root, f"{safe}_code.jsonl")
        tmp_path = out_path + ".partial"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            for s_ in buckets[lang][:config.num_code_samples]:
                fh.write(json.dumps(s_, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
        print(f"Saved {safe} → {out_path} ({len(buckets[lang][:config.num_code_samples])} samples)")
        # Measure the file we just wrote, not the buckets we just held. Same
        # module `validate` and `ms-moe-maker corpus` use, so a reader never
        # has to wonder whether the build's numbers and the checker's numbers
        # came from the same arithmetic.
        try:
            from . import health as _ch
            print(_ch.format_health(_ch.inspect(out_path)))
        except Exception as exc:            # advisory: never fail the stage
            print(f"   [warn] corpus health check skipped: {exc}")
        if callback:
            callback(st.DATA_CORPUS, "running", f"{lang}: {len(buckets[lang])} docs")
        paths[safe] = out_path
        buckets[lang].clear()  # free memory

    # The corpora we reused from disk join the fresh ones; both are complete.
    paths.update({safe_map[l]: p for l, p in ready.items()})

    return paths


# ---------------------------------------------------------------------------
# MCP Agent trace generation
# ---------------------------------------------------------------------------

def generate_agent_traces(config, callback=None,
                          expert_name: str = "agentcore",
                          teacher_model: Optional[str] = None,
                          n: Optional[int] = None) -> Optional[str]:
    """Generate MCP agent traces for the tools expert.

    Uses rejection sampling: a teacher model generates tool calls, which are
    validated against a freshly-generated tool surface.  Server-agnostic by
    default (fresh synthetic surface each example).

    `n` is the trace count for THIS expert (source.examples, via builder's
    examples_for); None = the run's resolved synth default.

    Returns path to the final JSONL, or None if generation was skipped.
    """
    import sys

    target = n if n is not None else config.num_agent_samples

    out_path = os.path.join(config.data_root, f"{expert_name}_code.jsonl")
    if not config.force and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        print(f"[skip] agent dataset already present at {out_path}")
        return out_path

    # THE TRACE IS TRAINED ON BY THE SPECIALIST, SO IT MUST SPEAK THE BASE'S
    # TOKENIZER, NOT THE TEACHER'S. This name used to be plain `tokenizer`, and
    # `tokenizer = teacher.tokenizer` fifty lines down quietly took it over - so
    # every row of the corpus was stamped with the TEACHER's chat template and
    # eos. A DeepSeek teacher over a Qwen base wrote <｜User｜> markers the Qwen
    # tokenizer shreds; a Qwen-Instruct teacher ended every row with <|im_end|>
    # when the base's eos is <|endoftext|>, so the specialist never learned to
    # stop. generate_reasoning_traces keeps the base under its own name for
    # exactly this reason; so does this now.
    base_model = config.base if config.base else config.base_safe
    try:
        from transformers import AutoTokenizer
        base_tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=config.hf_home)
    except Exception as exc:
        # FATAL, NOT ADVISORY. Without the base tokenizer there is no correct
        # template to write this corpus in, and the old code's answer to that
        # was to carry on and use the teacher's - the bug above.
        raise RuntimeError(
            f"cannot load the base tokenizer for {base_model}: {exc}") from exc
    if not getattr(base_tokenizer, "chat_template", None):
        # RAISED OUTSIDE THE try ON PURPOSE. This check used to sit inside it,
        # where `except Exception` caught the RuntimeError the code had just
        # raised itself, printed it as a warning and continued "because the
        # template check happens later". It never happened later.
        raise RuntimeError(
            f"{base_model} has no chat_template. The agent dataset requires "
            f"an Instruct-family base model. Use an Instruct model or set "
            f"a custom tokenizer.chat_template.")

    mcp_path = f"{config.data_root}/{expert_name}_mcp_code.jsonl"
    print(f"\nGenerating MCP agent traces "
          f"{'via vLLM' if config.use_vllm else 'via transformers+bitsandbytes'}")

    # Resume from partial
    partial_path = mcp_path + ".partial"
    kept = 0
    if config.force and os.path.exists(partial_path):
        # --force MEANS THE INPUTS CHANGED, AND A .partial IS AN INPUT. The
        # finished-file skip above is gated on `not config.force`; this was
        # not, so `--force` after switching the teacher or the tool surface
        # either adopted the stale partial wholesale or appended fresh rows to
        # it, and os.replace'd the mix into place as the "fresh" corpus.
        os.remove(partial_path)
    if os.path.exists(partial_path):
        with open(partial_path) as f:
            kept = sum(1 for line in f if line.strip())
        if kept >= target:
            os.replace(partial_path, out_path)
            print(f"   resumed a complete .partial ({kept}) → {out_path}")
            if callback:
                callback(st.DATA_SYNTH, "running", f"{expert_name}: {kept} traces")
            return out_path
        print(f"   resuming from {partial_path} with {kept} traces already banked")

    # Load tool surface
    real_surface = _load_tool_surface()

    system_prompt = (
        "You are a universal agent that communicates with any MCP server via JSON-RPC 2.0.\n"
        'Discover tools with: {"jsonrpc":"2.0","id":1,"method":"tools/list"}\n'
        'Call one with: {"jsonrpc":"2.0","id":2,"method":"tools/call",'
        '"params":{"name":"<tool>","arguments":{...}}}\n'
        "Use ONLY tools present in the tools/list result, and obey their inputSchema exactly."
    )

    # Build teacher
    #
    # PASSED EXPLICITLY, NOT INHERITED. This loop used to construct the
    # teacher with no budget at all and take the constructor's fallback,
    # which read config.teacher_max_new - so the agent loop and the domain
    # loop shared one number by omission rather than by decision, and there
    # was no knob to separate them with. An unread knob is an inert lever;
    # the test for this asserts the budget the teacher actually holds, not
    # that the registry contains a name.
    if config.use_vllm:
        teacher = _VLLMTeacher(config, model=teacher_model,
                               max_new_tokens=config.agent_teacher_max_new)
    else:
        teacher = _HFTeacher(config, model=teacher_model,
                             max_new_tokens=config.agent_teacher_max_new)

    # Two names, because one name was the bug: the TEACHER's tokenizer prompts
    # the teacher, the BASE's writes the corpus.
    teacher_tokenizer = teacher.tokenizer
    rnd = _expert_rng(config, expert_name)
    attempted, rejects = 0, 0
    cut_short = 0
    t0 = time.time()
    t_kept0 = kept
    salvaged = 0
    # THE SAFEST LOOP TO SALVAGE IN, which is not obvious and is worth saying.
    # A half-written tool call is not JSON, so an assembled continuation has to
    # survive `_extract_calls` AND `_validate_tool_call` against the surface it
    # was asked about - a stricter guard than either other loop has. There is no
    # gate to close here, so both salvage policies mean the same thing: keep
    # writing with the reserve and let the validators judge the result.
    overrun = getattr(config, "teacher_overrun", OVERRUN_DISCARD)
    reserve = _answer_reserve(config.agent_teacher_max_new,
                              getattr(config, "teacher_answer_reserve", -1))

    sink = open(partial_path, "a", buffering=1)

    def _accept(msgs, tools, text) -> bool:
        """Validate one tool call and write it. True if it was kept."""
        by_name = {t["name"]: t for t in tools}
        calls = [c for c in _extract_calls(text)
                 if c.get("method") == "tools/call"]
        if not calls:
            return False
        if any(not ok for ok, _ in
               (_validate_tool_call(c, by_name) for c in calls)):
            return False
        conv = msgs + [{"role": "assistant", "content": text}]
        text_out = _finish(base_tokenizer.apply_chat_template(
            conv, tokenize=False), base_tokenizer)
        sink.write(json.dumps({"text": text_out}, ensure_ascii=False) + "\n")
        return True

    try:
        while kept < target:
            n = min(teacher.batch_size, (target - kept) * 2)
            batch_specs = _agent_batch_specs(n, real_surface, system_prompt, rnd)
            prompts = [teacher_tokenizer.apply_chat_template(
                           m, tokenize=False, add_generation_prompt=True)
                       for m, _, _, _ in batch_specs]
            completions = teacher.complete(prompts)

            # A tool call cut in half is not JSON, so this one WOULD have been
            # caught - by _extract_calls, as a parse failure, filed under
            # generic rejects. Counting it apart is what turns "the teacher is
            # being flaky" into "the cap is too low".
            pending = []
            for (msgs, tools, task, listing), prompt, text in zip(
                    batch_specs, prompts, completions):
                attempted += 1
                if getattr(text, "truncated", False):
                    if overrun == OVERRUN_DISCARD or not str(text).strip():
                        cut_short += 1
                    else:
                        pending.append((msgs, tools, prompt + str(text),
                                        str(text)))
                    continue
                if _accept(msgs, tools, text):
                    kept += 1
                    if kept >= target:
                        break
                else:
                    rejects += 1

            if pending and kept < target:
                tails = teacher.complete([stem_prompt
                                          for _, _, stem_prompt, _ in pending],
                                         max_new_tokens=reserve)
                for (msgs, tools, _, stem), tail in zip(pending, tails):
                    # An assembly that is still not valid JSON fails _accept
                    # and is counted a reject, which is the honest place for
                    # it: the cap explains why it was cut, not why the
                    # finished object was malformed.
                    if getattr(tail, "truncated", False):
                        cut_short += 1
                        continue
                    if _accept(msgs, tools, stem + str(tail)):
                        kept += 1
                        salvaged += 1
                        if kept >= target:
                            break
                    else:
                        rejects += 1

            # Progress and accept rate
            session = kept - t_kept0
            rate = session / max(time.time() - t0, 1e-9)
            acc = 100.0 * session / max(attempted, 1)
            eta = (target - kept) / max(rate, 1e-9) / 60
            print(f"   kept {kept}/{target}  "
                  f"(accept {acc:.0f}% of {attempted}"
                  f"{f', cut short {cut_short}' if cut_short else ''}"
                  f"{f', salvaged {salvaged}' if salvaged else ''}, "
                  f"{rate:.1f}/s, ETA {eta:.0f} min)")
            _cut_short_note(cut_short, attempted,
                "Raise budget.agent_teacher_max_new (0 = as far as the "
                "engine window allows)"
                + (", or set budget.teacher_overrun: answer-only to finish "
                   "them inside the budget you already have - an assembled "
                   "call still has to parse and validate against the tool "
                   "surface, so a bad one cannot slip through as a good row"
                   if overrun == OVERRUN_DISCARD else
                   f", or raise budget.teacher_answer_reserve (now "
                   f"{reserve})")
                + ".")

            # Tripwire: broken teacher
            if attempted > 200 and acc < 5:
                raise RuntimeError(
                    f"accept rate {acc:.1f}% after {attempted} attempts — the teacher is not "
                    f"producing valid calls. Top rejections: {rejects}")
    finally:
        sink.close()
        teacher.close()

    os.replace(partial_path, out_path)
    print(f"Generated {kept} VALIDATED MCP traces → {out_path}")
    acc_rate = 100.0 * (kept - t_kept0) / max(attempted, 1)
    print(f"   accept rate {acc_rate:.1f}%  top rejections: {rejects}")
    if callback:
        callback(st.DATA_SYNTH, "running", f"{expert_name}: {kept} traces")
    return out_path


# CONCRETE CODE TASKS, NOT META-QUESTIONS. "Explain the idiomatic way to handle
# {domain}" makes the teacher ramble about the domain in the abstract; "write a
# script that lists the 10 largest files" makes it WRITE {domain}. The
# specialist has to learn to PRODUCE {domain} code, so the prompts demand it.
_REASONING_TEMPLATES = (
    "Write a {domain} script that takes a directory path as an argument and "
    "lists the 10 largest files in it, sorted by size.",
    "Write a {domain} one-liner that counts how many unique lines are in a file.",
    "Write a {domain} function that retries a command up to 3 times, sleeping "
    "between attempts, and exits with the last error.",
    "Write a {domain} script that reads lines from stdin and prints only the "
    "ones containing a given pattern.",
    "Write a {domain} loop that renames every file in a directory to lowercase.",
    "Write a {domain} script that sums the numbers in a file, one number per line.",
)

def _load_templates(path: Optional[str] = None) -> List[str]:
    """Question templates from a YAML file, defaulting to generic_templates.yaml.

    `path` may be a filesystem path, or a bare name ("code", "dnd", "math",
    "culinary", "generic") that resolves to the packaged `{name}_templates.yaml`.
    Empty/None = generic. Falls back to the built-in code tasks if the file is
    missing or empty.
    """
    import yaml
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
    if not path:
        resolved = os.path.join(here, "generic_templates.yaml")
    elif os.path.sep in path or path.endswith((".yaml", ".yml")):
        resolved = path
    else:
        resolved = os.path.join(here, f"{path}_templates.yaml")
    try:
        with open(resolved, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}
        prompts = [str(p) for p in (doc.get("Prompts") or []) if str(p).strip()]
        if prompts:
            return prompts
    except Exception as exc:
        print(f"   WARNING: could not load question templates from {resolved}: {exc}")
    return list(_REASONING_TEMPLATES)


def generate_reasoning_traces(config, expert_name, callback=None,
                              teacher_model: Optional[str] = None,
                              templates_path: Optional[str] = None,
                              n: Optional[int] = None,
                              domains: Optional[List[str]] = None
                              ) -> Optional[str]:
    """Generate reasoning traces for one specialist — the R1-distill recipe.

    A reasoning teacher writes its NATIVE thinking delimiters then an answer,
    on the expert's domain; the trace is re-emitted in the run's TARGET style
    so a non-reasoning base is fine-tuned into reasoning on that ONE domain.
    Rejection sampling keeps only traces whose think block and answer are BOTH
    non-empty.

    `domains` makes the corpus span a ROSTER instead of one subject: hand it the
    other experts' display names and every question draws a domain AND a
    template, so the specialist learns the register of deliberation rather than
    one domain's vocabulary. Leave it None and this behaves exactly as it always
    has - one domain, template chosen by index - because a hand-written
    `reasoning: true` expert must not have its corpus quietly change shape.

    Returns the JSONL path, or None if generation was skipped.
    """
    from ..config import reasoning as _reasoning
    from ..config.pipeline import DISPLAY_LANG, reasoning_style_of_config

    # TWO STYLES, BOTH FROM DATA, DIFFERENT BY DESIGN.
    #
    # `target` is what the specialist learns and eval reads back - off the run,
    # not the teacher. `teacher_style` is what the TEACHER natively emits, off
    # the teacher's own id. R1-distill writes its own special tokens, not the
    # target's `<think>`; conflating the two is what rejected a good teacher's
    # output 288 times in a row.
    target = reasoning_style_of_config(config) or _reasoning.FLOOR_STYLES["xml"]
    styles, families, _ = _reasoning.load()
    teacher_key = _reasoning.style_for_base(
        teacher_model or config.teacher_model, "reasoning", styles, families)
    teacher_style = styles.get(teacher_key) or target
    if n is None:
        n = config.num_agent_samples
    out_path = f"{config.data_root}/{expert_name}_reasoning.jsonl"
    templates = _load_templates(templates_path)
    # The expert's own seeded stream - the SAME one the tool-surface generator
    # draws from, on purpose. A second seeding scheme here would be a second
    # answer to "did this seed produce this data", which is the failure
    # _expert_rng exists to close. Unused when `domains` is None, so the
    # single-domain corpus stays byte-identical.
    rnd = _expert_rng(config, expert_name)
    if not config.force and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        print(f"[skip] reasoning traces already present at {out_path}")
        return out_path

    # THE TRACE IS TRAINED ON BY THE SPECIALIST, SO IT MUST SPEAK THE BASE'S
    # TOKENIZER, NOT THE TEACHER'S. generate_agent_traces loads the base
    # tokenizer for exactly this; this path was stamping the teacher's special
    # tokens (<｜begin▁of▁sentence｜> etc.) into the corpus, which the Qwen base
    # then tokenized as garbage.
    from transformers import AutoTokenizer
    base_model = config.base if config.base else config.base_safe
    base_tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=config.hf_home)

    display = DISPLAY_LANG.get(expert_name, expert_name.replace("_", " ").title())
    marker = getattr(teacher_style, "answer_marker", "") or "ANSWER:"
    # TWO PROMPTS, ONE WINS AFTER A PROBE.
    #
    # A capable teacher (7B distill) emits its native tags, which separate
    # thinking from answer cleanly. A weak one (1.5B) rambles prose and ignores
    # the tag instruction. So we probe once with the tags; if they come back,
    # use them, else fall back to the plain-language marker. Both are data.
    # Asked of the teacher, not baked into the corpus - see _budget_sentence.
    room = (_budget_sentence(config.reasoning_teacher_max_new)
            if getattr(config, "teacher_tell_budget", False) else "")
    tag_system = (
        f"You are a {display} specialist. Reason step by step inside "
        f"{teacher_style.open} … {teacher_style.close}, then give the final answer."
        + room
    )
    marker_system = (
        f"You are a {display} specialist. Think through the task step by step. "
        f"Then write the line {marker!r} followed by your final answer and "
        f"nothing else."
        + room
    )

    if config.use_vllm:
        teacher = _VLLMTeacher(config, model=teacher_model,
                               max_new_tokens=config.reasoning_teacher_max_new)
    else:
        teacher = _HFTeacher(config, model=teacher_model,
                             max_new_tokens=config.reasoning_teacher_max_new)

    # THE PROBE STAYS SINGLE-DOMAIN, even for a roster expert. It is asking a
    # question about the TEACHER - does it emit its own tags - not about the
    # corpus, so a drawn question would buy nothing and would consume the first
    # draw of the stream, making the corpus depend on whether a probe ran.
    probe_prompt = teacher.tokenizer.apply_chat_template(
        _reasoning_msgs(tag_system, display, 0, templates), tokenize=False,
        add_generation_prompt=True)
    probe_text = (teacher.complete([probe_prompt]) or [""])[0]

    # ASK ABOUT THE CLOSER, NOT THE PAIR, and this one line decided the
    # shape of ten thousand traces.
    #
    # `split` used to be the whole test, and split needed BOTH tags. An
    # R1-distill puts "<think>\n" at the end of its generation prompt, so
    # the completion contains only "</think>" - reasoning-shaped output,
    # reported as "does not reason". That flipped the run to marker_system,
    # which asks for an ANSWER: line, and an R1 model obliges by writing
    # THREE things: its reasoning, its closer, a full answer, and THEN a
    # one-line summary after the marker. The marker split then cut at the
    # last seam - filing the real answer under `think` and training the
    # specialist on the summary. One trace came out with an entire Python
    # function inside the think block and the single word
    # `calculate_average` as the answer.
    #
    # `split` now understands a lone closer, so this is belt and braces:
    # either reading finding a delimiter means the teacher speaks tags and
    # the marker crutch is not needed.
    speaks_tags = _speaks_tags(probe_text, teacher_style)
    system = tag_system if speaks_tags else marker_system
    if not speaks_tags:
        print(f"   teacher {teacher_model or config.teacher_model} emits "
              f"neither {teacher_style.open} nor {teacher_style.close}; "
              f"falling back to the {marker!r} marker")

    partial = out_path + ".partial"
    kept = 0
    if config.force and os.path.exists(partial):
        # --force MEANS THE INPUTS CHANGED, AND A .partial IS AN INPUT. The
        # finished-file skip above is gated on `not config.force`; this was
        # not, so `--force` after switching the teacher or the tool surface
        # either adopted the stale partial wholesale or appended fresh rows to
        # it, and os.replace'd the mix into place as the "fresh" corpus.
        os.remove(partial)
    if os.path.exists(partial):
        with open(partial) as fh:
            kept = sum(1 for line in fh if line.strip())
        if kept >= n:
            os.replace(partial, out_path)
            if callback:
                callback(st.DATA_SYNTH, "running", f"{expert_name}: {kept} reasoning traces")
            return out_path

    # The accept rate is THIS RUN's yield: measure against the fresh attempts,
    # not against `kept`, which already includes any resumed traces.
    resumed = kept
    attempted, rejects = 0, 0
    # The trace teaches the specialist: identity + task -> reasoning + answer.
    # The verbose tag/marker prompt is the TEACHER's crutch; the specialist
    # should learn from a clean identity prompt instead of "think step by step
    # then write ANSWER:" baked into every example.
    clean_system = f"You are a {display} specialist."
    sample = ""
    # THE CURSOR SURVIVES THE BATCH, and it did not.
    #
    # `for i in range(batch_n)` restarts at 0 every batch, and the
    # non-roster path picks `templates[i % len(templates)]`. So a run asked
    # the SAME first templates[:batch_n] questions, batch after batch, for
    # the whole corpus - ten thousand traces drawn from whatever fits in
    # one batch. Every row is well formed, which is why nothing said so;
    # the tell is two byte-identical traces hours apart.
    #
    # _reasoning_msgs' own docstring is about exactly this failure on the
    # roster path ("one counter advances both in lockstep"). The fix there
    # was independent RNG draws; the fix here is a counter that keeps
    # counting, which also keeps template coverage EVEN rather than clumpy.
    cursor = kept
    cut_short = 0
    salvaged = 0
    # THE OVERRUN POLICY, resolved once. The reserve is derived from THIS
    # loop's budget, which is why it is not resolved in build_config: the three
    # loops no longer share a ceiling, so one number would be right for one.
    overrun = getattr(config, "teacher_overrun", OVERRUN_DISCARD)
    reserve = _answer_reserve(config.reasoning_teacher_max_new,
                              getattr(config, "teacher_answer_reserve", -1))
    t0, t_kept0 = time.time(), kept
    sink = open(partial, "a", buffering=1)

    def _accept(msgs, text) -> bool:
        """Validate, canonicalise and write one trace. True if it was kept.

        ONE PATH FOR BOTH, and that is the point of extracting it. A salvaged
        row must face the identical shape checks a clean one does - both halves
        present, no stray delimiter - because the failure mode of a salvage
        pass is precisely a row that LOOKS finished. Two copies of this
        validation would mean the assembled rows were the ones nobody checked.
        """
        think, answer = _parse_teacher_output(text, teacher_style)
        # PRESENCE IS NOT SHAPE, and that gap cost a whole corpus. The test
        # used to be "both halves exist", which a `think` consisting of
        # nothing but "</think>" passes, and which the 92% accept rate then
        # reported as a healthy run for nine thousand malformed rows. A stray
        # delimiter in either half means the split landed on the wrong seam.
        if not think or not answer or _has_delimiter(
                think, teacher_style) or _has_delimiter(
                answer, teacher_style):
            return False
        # Re-emit in the TARGET delimiter so the specialist learns
        # <think>…</think> + answer, and eval splits on it later - even though
        # the teacher spoke its own native delimiter.
        canonical = f"{target.open}{think}{target.close}\n{answer}"
        conv = [
            {"role": "system", "content": clean_system},
            msgs[1],  # the user task (msgs[0] is the teacher's system)
            {"role": "assistant", "content": canonical},
        ]
        text_out = _finish(base_tokenizer.apply_chat_template(
            conv, tokenize=False), base_tokenizer)
        sink.write(json.dumps({"text": text_out}, ensure_ascii=False) + "\n")
        return True

    try:
        while kept < n:
            batch_n = min(teacher.batch_size, (n - kept) * 2)
            batch = [_reasoning_msgs(system, display, cursor + i, templates,
                                     domains, rnd)
                     for i in range(batch_n)]
            cursor += batch_n
            prompts = [teacher.tokenizer.apply_chat_template(
                m, tokenize=False, add_generation_prompt=True) for m in batch]
            # CUT AT THE CAP IS NOT AN ANSWER. A guillotined generation has
            # both halves, no stray delimiter and a plausible shape - it
            # passes every other test - and it ends mid-word. Real rows ended
            # "**Final" because the teacher was starting to write "**Final
            # Answer**" when the budget ran out. Counted apart from `rejects`
            # on purpose: this number is how you learn the cap is too low.
            #
            # Under a salvage policy it is no longer only a number. An overrun
            # is set aside here and finished in ONE batched call below, so the
            # happy path costs exactly what it always did and only the
            # generations that would have been thrown away pay for a second.
            pending = []
            for msgs, prompt, text in zip(batch, prompts,
                                          teacher.complete(prompts)):
                attempted += 1
                if not sample:
                    sample = text
                if getattr(text, "truncated", False):
                    stem = _overrun_stem(text, overrun, teacher_style,
                                         speaks_tags, marker)
                    if stem is None:
                        cut_short += 1
                    else:
                        pending.append((msgs, prompt + stem, stem))
                    continue
                if _accept(msgs, text):
                    kept += 1
                    if kept >= n:
                        break
                else:
                    rejects += 1

            # THE SALVAGE PASS. One call, `reserve` tokens, for the whole
            # batch's overruns - batching matters here, because a per-row
            # second call would undo vLLM's throughput on the exact path that
            # was already the slowest thing in the build.
            if pending and kept < n:
                tails = teacher.complete([stem_prompt
                                          for _, stem_prompt, _ in pending],
                                         max_new_tokens=reserve)
                for (msgs, _, stem), tail in zip(pending, tails):
                    if getattr(tail, "truncated", False):
                        # Ran out AGAIN inside the reserve. One attempt only:
                        # a loop that keeps buying endings for a teacher that
                        # will not stop is a loop with no bound on it.
                        cut_short += 1
                        continue
                    if _accept(msgs, stem + str(tail)):
                        kept += 1
                        salvaged += 1
                        if kept >= n:
                            break
                    else:
                        rejects += 1
            # THE SAME READING THE TOOLS LOOP GIVES. It had t0 and a rate
            # and an ETA; this one had neither, so the longest stage of the
            # build was the one you could not put a number on. The rate is
            # a cumulative session average, not a per-batch figure, so a
            # slow batch does not make it jump.
            session = kept - resumed
            acc = 100.0 * session / max(attempted, 1)
            rate = session / max(time.time() - t0, 1e-9)
            eta = (n - kept) / max(rate, 1e-9) / 60
            print(f"   kept {kept}/{n}  (accept {acc:.0f}% of {attempted}, "
                  f"rejects {rejects}"
                  f"{f', cut short {cut_short}' if cut_short else ''}"
                  f"{f', salvaged {salvaged}' if salvaged else ''}, "
                  f"{rate:.1f}/s, ETA {eta:.0f} min)")
            _cut_short_note(cut_short, attempted,
                "Raise budget.reasoning_teacher_max_new (0 = as far as the "
                "engine window allows)"
                + (", or set budget.teacher_overrun: close-and-answer to "
                   "finish them inside the budget you already have - "
                   "discarding a truncated generation does not shorten this "
                   "corpus, it keeps whichever material happened to fit"
                   if overrun == OVERRUN_DISCARD else
                   f", or raise budget.teacher_answer_reserve (now "
                   f"{reserve}) - these overran, were given a reserve to "
                   f"finish in, and ran out of that too")
                + ".")
            if callback:
                # INSIDE THE LOOP. Every callback in this file fired either
                # before the loop or after os.replace, so between "stage
                # started" and "stage done" - two hours - the manifest and
                # the event stream said nothing at all, and a viewer had to
                # scrape stderr to find a number this loop prints a hundred
                # times.
                callback(st.DATA_SYNTH, "running",
                         f"{expert_name}: {kept}/{n} reasoning traces "
                         f"({rate:.1f}/s, ETA {eta:.0f} min)")
            # Tripwire: a teacher that never separates thinking from an answer
            if attempted > 200 and ((kept - resumed) / max(attempted, 1)) < 0.05:
                raise RuntimeError(
                    f"accept rate {((kept - resumed) / max(attempted, 1)) * 100:.1f}% after "
                    f"{attempted} attempts — the teacher is not producing a "
                    f"valid {marker!r} split. Check the reasoning table entry "
                    f"for {teacher_model or config.teacher_model}.\n"
                    f"A sample of the teacher's raw output:\n"
                    f"{sample[:400]}")
    finally:
        sink.close()
        teacher.close()

    os.replace(partial, out_path)
    print(f"Generated {kept} VALIDATED reasoning traces → {out_path}")
    if callback:
        callback(st.DATA_SYNTH, "running", f"{expert_name}: {kept} reasoning traces")
    return out_path


def generate_domain_traces(config, expert_name, callback=None,
                           teacher_model=None, templates_path=None,
                           n: Optional[int] = None) -> Optional[str]:
    """Generate plain domain text for a synth expert (no reasoning, no tools).

    The third synth shape: `kind: synth` that is neither the tools expert nor
    `reasoning: true`. The teacher answers the templates questions directly -
    no think block, no tool calls. Rejection sampling keeps non-empty answers.
    """
    from ..config.pipeline import DISPLAY_LANG

    if n is None:
        n = config.num_agent_samples
    out_path = os.path.join(config.data_root, f"{expert_name}_code.jsonl")
    if not config.force and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        print(f"[skip] domain traces already present at {out_path}")
        return out_path

    templates = _load_templates(templates_path)
    display = DISPLAY_LANG.get(expert_name, expert_name.replace("_", " ").title())
    # TWO PROMPTS, AND THIS LOOP DID NOT HAVE TWO.
    #
    # `system` is the TEACHER's and may carry a length instruction; the corpus
    # row must carry the plain identity prompt. This loop used to write
    # `msgs[0]` - the teacher's own system message - straight into every row,
    # which was harmless while the two were byte-identical and became a leak
    # the moment one of them grew a crutch: every row would have taught the
    # specialist "keep the whole response under about 358 words" as part of its
    # identity. generate_reasoning_traces has kept a separate `clean_system`
    # for this exact reason since the tool loop; now so does this one.
    clean_system = f"You are a {display} specialist."
    system = (clean_system
              + (_budget_sentence(config.domain_teacher_max_new)
                 if getattr(config, "teacher_tell_budget", False)
                 else ""))

    if config.use_vllm:
        teacher = _VLLMTeacher(config, model=teacher_model,
                               max_new_tokens=config.domain_teacher_max_new)
    else:
        teacher = _HFTeacher(config, model=teacher_model,
                             max_new_tokens=config.domain_teacher_max_new)

    # Same rule as the reasoning path: the trace is trained on by the
    # specialist, so it must speak the BASE's tokenizer, not the teacher's.
    from transformers import AutoTokenizer
    base_model = config.base if config.base else config.base_safe
    base_tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=config.hf_home)

    partial = out_path + ".partial"
    kept = 0
    if config.force and os.path.exists(partial):
        # --force MEANS THE INPUTS CHANGED, AND A .partial IS AN INPUT. The
        # finished-file skip above is gated on `not config.force`; this was
        # not, so `--force` after switching the teacher or the tool surface
        # either adopted the stale partial wholesale or appended fresh rows to
        # it, and os.replace'd the mix into place as the "fresh" corpus.
        os.remove(partial)
    if os.path.exists(partial):
        with open(partial) as fh:
            kept = sum(1 for line in fh if line.strip())
        if kept >= n:
            os.replace(partial, out_path)
            if callback:
                callback(st.DATA_SYNTH, "running", f"{expert_name}: {kept} traces")
            return out_path

    resumed = kept
    attempted, rejects = 0, 0
    # See the note in generate_reasoning_traces: a per-batch index asks the
    # same handful of questions for the whole run.
    cursor = kept
    cut_short = 0
    salvaged = 0
    # THERE IS NO GATE IN THIS LOOP, so both salvage policies collapse to the
    # same mechanism here: keep writing with the reserve and accept it if the
    # continuation ends on its own. `close-and-answer` has nothing extra to
    # close, and preflight says so rather than letting the recipe imply a
    # promise this loop cannot make.
    #
    # And note what is NOT guaranteed: reasoning has a structural terminator to
    # inject, prose has only EOS, so this raises the yield without bounding it.
    # A continuation that also runs out is still discarded.
    overrun = getattr(config, "teacher_overrun", OVERRUN_DISCARD)
    reserve = _answer_reserve(config.domain_teacher_max_new,
                              getattr(config, "teacher_answer_reserve", -1))
    t0 = time.time()
    sink = open(partial, "a", buffering=1)

    def _accept(msgs, text) -> bool:
        """Write one plain-text row. True if it was kept."""
        answer = (text or "").strip()
        if not answer:
            return False
        # clean_system, NOT msgs[0]: see the note where the two are built.
        conv = [{"role": "system", "content": clean_system}, msgs[1],
                {"role": "assistant", "content": answer}]
        text_out = _finish(base_tokenizer.apply_chat_template(
            conv, tokenize=False), base_tokenizer)
        sink.write(json.dumps({"text": text_out}, ensure_ascii=False) + "\n")
        return True

    try:
        while kept < n:
            batch_n = min(teacher.batch_size, (n - kept) * 2)
            batch = [_reasoning_msgs(system, display, cursor + i, templates)
                     for i in range(batch_n)]
            cursor += batch_n
            prompts = [teacher.tokenizer.apply_chat_template(
                m, tokenize=False, add_generation_prompt=True) for m in batch]
            # See the note in generate_reasoning_traces: a generation cut at
            # the cap ends mid-sentence and passes every other test. Under a
            # salvage policy it is set aside and finished in one batched call
            # below, so the happy path costs what it always did.
            pending = []
            for msgs, prompt, text in zip(batch, prompts,
                                          teacher.complete(prompts)):
                attempted += 1
                if getattr(text, "truncated", False):
                    if overrun == OVERRUN_DISCARD or not str(text).strip():
                        cut_short += 1
                    else:
                        pending.append((msgs, prompt + str(text), str(text)))
                    continue
                if _accept(msgs, text):
                    kept += 1
                    if kept >= n:
                        break
                else:
                    rejects += 1

            if pending and kept < n:
                tails = teacher.complete([stem_prompt
                                          for _, stem_prompt, _ in pending],
                                         max_new_tokens=reserve)
                for (msgs, _, stem), tail in zip(pending, tails):
                    if getattr(tail, "truncated", False):
                        # Prose has no terminator to force, so a continuation
                        # that also runs out is genuinely unfinished. One
                        # attempt, then discard.
                        cut_short += 1
                        continue
                    if _accept(msgs, stem + str(tail)):
                        kept += 1
                        salvaged += 1
                        if kept >= n:
                            break
                    else:
                        rejects += 1
            session = kept - resumed
            acc = 100.0 * session / max(attempted, 1)
            rate = session / max(time.time() - t0, 1e-9)
            eta = (n - kept) / max(rate, 1e-9) / 60
            print(f"   kept {kept}/{n}  (accept {acc:.0f}% of {attempted}, "
                  f"rejects {rejects}"
                  f"{f', cut short {cut_short}' if cut_short else ''}"
                  f"{f', salvaged {salvaged}' if salvaged else ''}, "
                  f"{rate:.1f}/s, ETA {eta:.0f} min)")
            _cut_short_note(cut_short, attempted,
                "Raise budget.domain_teacher_max_new (0 = as far as the "
                "engine window allows)"
                + (", or set budget.teacher_overrun: answer-only to finish "
                   "them inside the budget you already have - discarding a "
                   "truncated generation does not shorten this corpus, it "
                   "keeps whichever material happened to fit"
                   if overrun == OVERRUN_DISCARD else
                   f", or raise budget.teacher_answer_reserve (now "
                   f"{reserve}) - these were given a reserve to finish in "
                   f"and ran out of that too")
                + ".")
            if callback:
                callback(st.DATA_SYNTH, "running",
                         f"{expert_name}: {kept}/{n} traces "
                         f"({rate:.1f}/s, ETA {eta:.0f} min)")
    finally:
        sink.close()
        teacher.close()

    os.replace(partial, out_path)
    print(f"Generated {kept} domain traces → {out_path}")
    if callback:
        callback(st.DATA_SYNTH, "running", f"{expert_name}: {kept} traces")
    return out_path


def _reasoning_msgs(system: str, display: str, i: int, templates,
                    domains: Optional[List[str]] = None, rnd=None):
    """One (system, user) pair. `domains` turns a one-subject corpus into a
    roster-spanning one.

    NOT TWO MODULOS, and this is the whole reason this function grew a
    parameter instead of a second index. The obvious spelling of "span the
    roster" is `templates[i % T]` beside `domains[i % D]`, and it LOCKS the two
    together: one counter advances both in lockstep, so the corpus only ever
    contains lcm(T, D) distinct pairs. With four templates and four domains
    that is FOUR questions, repeated for the whole run, not sixteen - and
    nothing in the output looks wrong, because every row is still well formed.
    So both are drawn INDEPENDENTLY from the expert's seeded stream: real
    coverage, and still reproducible run to run.

    `domains=None` is the untouched original path - `i` picks the template and
    the expert's own display name is the only domain.
    """
    if domains:
        # Defaults to the module RNG only so a caller that does not care still
        # works, exactly as _agent_batch_specs does; the build always passes
        # the expert's stream.
        rnd = rnd if rnd is not None else random
        task = rnd.choice(templates).format(domain=rnd.choice(domains))
    else:
        task = templates[i % len(templates)].format(domain=display)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": task},
    ]


class Completion(str):
    """One teacher generation. READS as the text, CARRIES why it stopped.

    A str subclass for the same reason config/knobs' Change is: two
    consumers want two shapes of one fact, and neither may be the copy that
    goes stale. Every loop does `for msgs, text in zip(batch,
    teacher.complete(prompts))` and uses `text` as a string - all of that
    keeps working untouched - while the reject test can now ask WHY it
    ended.

    THE FACT WAS ALREADY THERE AND WAS BEING DROPPED. vLLM returns
    `finish_reason` on every output: "stop" for a generation that ended
    itself, "length" for one guillotined at the token cap. `complete` read
    `.text` and threw the rest away, so a trace cut off mid-sentence looked
    exactly like a complete one - both halves non-empty, no stray
    delimiter, 98% accept - and taught the specialist to stop mid-word. A
    real corpus ended two rows in three with a dangling "**Final".
    """

    finish_reason: str

    def __new__(cls, text: str, finish_reason: str = "") -> "Completion":
        obj = super().__new__(cls, text or "")
        obj.finish_reason = finish_reason or ""
        return obj

    @property
    def truncated(self) -> bool:
        """Cut at the cap rather than finished.

        UNKNOWN IS NOT TRUNCATED. An empty finish_reason means the teacher
        did not say - an older vLLM, a path that does not report - and
        guessing "truncated" there would reject every trace on a box whose
        engine is merely quiet. Fail toward keeping the data; the count in
        the progress line is what tells you if that was wrong.
        """
        return self.finish_reason == "length"


UNBOUNDED = 0


def _resolve_max_new(asked, fallback):
    """How many tokens a teacher may generate. 0 means "as many as it takes".

    THE `or` THIS REPLACES WAS A TRAP, and it was already live: both teachers
    did `max_new_tokens or config.teacher_max_new`, so passing 0 - the
    obvious spelling of "no limit" - fell through to the OTHER cap and
    quietly generated 512. Somebody asking for unlimited would have got
    half of what they started with, and nothing would have said so.

    Returns None for unbounded, which each teacher then means in its own
    terms: vLLM lets the engine window decide, transformers has to be told a
    number because its own default is twenty tokens.

    None (not 0) still means "the caller did not say", which is what every
    existing call site passes.
    """
    if asked is None:
        return fallback if fallback else None
    if int(asked) == UNBOUNDED:
        return None
    return int(asked)


# THE POLICY NAMES LIVE IN box/describe.py, not here.
#
# They are public recipe vocabulary and the installer TUI offers them as a
# choice, which is the same reason eval_modes lives there - a front-end should
# not have to hardcode a list this module happens to own. This file owns the
# MECHANISM; describe.py owns the words.
from ..box.describe import (OVERRUN_ANSWER_ONLY, OVERRUN_CLOSE_AND_ANSWER,
                            OVERRUN_DISCARD, OVERRUN_POLICIES)  # noqa: F401

# Sentence enders, plus any closing quote or bracket that belongs to them, and
# only when whitespace or the end follows - so "3.14" and "Node.js" are not
# sentence boundaries and neither is the dot in "e.g. this".
_SENTENCE_END = re.compile(r"(?<!\b[A-Z])[.!?][\"'\u2019\u201d)\]]*(?=\s|$)")


def _trim_to_sentence(text: str, keep_at_least: float = 0.5) -> str:
    """Cut back to the last sentence boundary, if that keeps enough of it.

    A thought that stops mid-word and is then closed reads as damage. The same
    thought cut at its last full stop reads as brief, which is what it is.

    `keep_at_least` is the guard that makes this safe to apply blindly: if the
    only sentence boundary is near the start - a one-line preamble followed by
    a long unbroken derivation, which is exactly what reasoning output looks
    like - trimming to it would throw the reasoning away to gain tidiness.
    Below that fraction the text is returned as it came, mid-word and all,
    because a scruffy thought beats an empty one.
    """
    body = (text or "").rstrip()
    if not body:
        return body
    end = None
    for match in _SENTENCE_END.finditer(body):
        end = match.end()
    if end is None or end < len(body) * keep_at_least:
        return body
    return body[:end]


# Lives in config.pipeline with the other budget arithmetic (see
# unbounded_budget); preflight needs the same number to report it, and a second
# copy of "a quarter, floored, never more than half" is the shape that drifts.
_answer_reserve = cfg.answer_reserve


def _terminator(style, speaks_tags: bool, marker: str) -> str:
    """The text that ends the reasoning and starts the answer.

    WHICH ONE IS A RUNTIME ANSWER, not a configuration one. The reasoning loop
    probes its teacher once and switches to the plain-language marker if the
    teacher does not speak its own tags, so a salvage pass that assumed tags
    would inject a closer into a corpus built on markers - producing a row
    with a delimiter the splitter is not looking for, which `_has_delimiter`
    then correctly rejects as a stray. Ask the same question the loop asked.
    """
    if speaks_tags:
        return style.close
    return f"\n{marker}"


def _reasoning_already_ended(text: str, style, speaks_tags: bool,
                             marker: str) -> bool:
    """Did this generation finish reasoning, whatever got cut afterwards?

    This is the whole difference between the two salvage policies:
    `answer-only` continues only when this is True, because then the boundary
    is the teacher's own and only the answer is missing.
    """
    body = text or ""
    if speaks_tags:
        return bool(style is not None and style.close and style.close in body)
    return _marker_at(body, marker) >= 0


def _budget_sentence(budget) -> str:
    """A length instruction for the TEACHER, or "" when there is no number.

    The cheapest half of fitting inside a budget: ask. It costs nothing, it
    lowers the overrun rate, and it BOUNDS NOTHING - no model obeys a length
    instruction exactly, which is precisely why the salvage policy exists as a
    separate knob rather than this being the whole answer.

    Empty for an unbounded budget, because there is no room to describe. Words
    rather than tokens because a teacher cannot count its own tokens and will
    do better with a unit it can; ~0.7 words per token for English prose.

    TEACHER-SIDE ONLY. This never reaches the specialist's prompt - the corpus
    teaches "identity + task -> answer", and baking "keep it under 350 words"
    into every training row would teach the specialist to be terse rather than
    teaching it the domain. Same reason `clean_system` exists.
    """
    try:
        room = int(budget or 0)
    except (TypeError, ValueError):
        return ""
    if room <= 0:
        return ""
    return (f" Keep the whole response under about {max(20, int(room * 0.7))} "
            f"words so that it fits in one reply.")


def _overrun_stem(text, policy: str, style, speaks_tags: bool,
                  marker: str) -> Optional[str]:
    """What to continue writing FROM, or None if this policy won't salvage it.

    Called only for a generation that hit its cap. Returns the text a second,
    small call should continue - which is the generation itself when the
    teacher already ended its reasoning, or the thought trimmed and terminated
    when it had not and the policy allows inventing that boundary.

    None means "count this as discarded", which is what every caller did
    unconditionally before there was a choice.
    """
    if policy == OVERRUN_DISCARD:
        return None
    body = str(text or "")
    if not body.strip():
        # Nothing to continue from. A cap so small the teacher produced only
        # whitespace is a budget problem, not a salvage problem.
        return None
    if _reasoning_already_ended(body, style, speaks_tags, marker):
        # The teacher chose its own boundary and the ANSWER is what ran out.
        # Both policies salvage this one; neither invents anything.
        return body
    if policy != OVERRUN_CLOSE_AND_ANSWER:
        return None
    # Still mid-thought. `answer-only` stopped above; this is the permissive
    # policy, so trim to the last full stop and write the boundary ourselves.
    thought = _trim_to_sentence(body)
    if not thought.strip():
        return None
    return thought + _terminator(style, speaks_tags, marker)


def _cut_short_note(cut_short: int, attempted: int, remedy: str) -> None:
    """The cap-hit advisory, ONE copy of its guard and framing.

    Triplicated for the agent/domain/reasoning loops with three remedies and
    three histories - the threshold, the percentage, and the sentence shape
    are one fact, and a copy per loop is how the wording drifts. Fires when
    more than a quarter of attempts were discarded: that is a setting, not a
    fluctuation. The remedy (which lever to pull) stays the caller's, because
    it genuinely differs per loop.
    """
    if not cut_short or cut_short <= attempted * 0.25:
        return
    print(f"   NOTE: {100 * cut_short / max(attempted, 1):.0f}% of "
          f"generations hit the token cap and were discarded. {remedy}")


def _finish(rendered: str, tokenizer) -> str:
    """A rendered conversation, ending in exactly one EOS.

    All three synth loops did `apply_chat_template(...) + eos_token`, and a
    Qwen template already closes the assistant turn with <|im_end|> - so
    every row of every corpus ended "<|im_end|>\\n<|im_end|>" and every
    training target carried a spurious token after the stop. Cheap to fix,
    invisible until you read a row.

    CHECKED, NOT ASSUMED. Not every chat template closes the final turn;
    dropping the append unconditionally would leave those corpora with no
    stop at all, which is a worse failure than a doubled one.
    """
    eos = getattr(tokenizer, "eos_token", "") or ""
    if not eos:
        return rendered
    return rendered if rendered.rstrip().endswith(eos) else rendered + eos


def _speaks_tags(probe_text: str, style) -> bool:
    """Did the teacher emit its style's delimiter at all?

    ITS OWN FUNCTION BECAUSE THIS ONE BOOLEAN DECIDED TEN THOUSAND TRACES,
    and it spent its life as a bare expression in the middle of a four
    hundred line generator where nothing could reach it to check.

    The question is emphatically NOT "does split() succeed on this sample".
    R1 and its distills put the opener in the generation PROMPT, so the
    completion carries only the closer - the most reasoning-shaped output
    there is, formerly reported as prose. That answer flipped the run to a
    marker prompt, which asked an R1 model for an `ANSWER:` line, which it
    supplied AFTER writing a complete answer - so the marker split filed
    the real answer under `think` and trained the specialist on a summary.

    So: a delimiter anywhere means the teacher speaks tags. `split` is
    consulted first because it now understands the lone-closer shape and is
    the stricter reading; the raw containment check is the backstop for a
    probe that emitted a closer with an empty half, which says nothing
    about the teacher and everything about one unlucky draw.
    """
    # Imported here rather than at module scope, like every other use of
    # this package in this file: synth is imported by the corpus stage on
    # boxes that never reach a teacher.
    from ..config import reasoning as _reasoning

    if not probe_text or style is None:
        return False
    if _reasoning.split(probe_text, style)[2]:
        return True
    close = getattr(style, "close", "")
    return bool(close and close in probe_text)


def _marker_at(text: str, marker: str) -> int:
    """Where the ANSWER: marker starts, as a LINE. -1 if it is not one.

    A SUBSTRING SEARCH FOR THIS IS A BUG, and it shipped and ate a corpus.

    The generator's own prompt says "write the LINE 'ANSWER:' followed by
    your final answer" - so the marker is a line, and treating it as a
    substring makes every ordinary use of the word a cut point. Teachers
    write "**Final Answer:**" constantly; `text.upper().find("ANSWER:")`
    finds it mid-sentence and truncates the answer there, leaving rows that
    end "...the C# code is correct.\n\n**Final" and look for all the world
    like a generation cut off at its token cap. Two rows in three, in a run
    whose cap was nowhere near being reached.

    Anchored to a line start, tolerating leading whitespace and markdown
    emphasis, because a teacher that writes "**ANSWER:**" on its own line is
    obeying the instruction and should not be punished for bolding it.
    """
    if not text or not marker:
        return -1
    pattern = re.compile(r"(?m)^[ \t]*[*_#>\s]{0,4}" + re.escape(marker),
                         re.IGNORECASE)
    hit = pattern.search(text)
    return hit.start() if hit else -1


def _has_delimiter(half: str, style) -> bool:
    """Does a parsed half still carry a reasoning tag?

    Its own function because two places ask - the generator rejects on it,
    and a repair pass keys off it - and because a check this cheap has no
    business being written twice.
    """
    if not half or style is None:
        return False
    return any(tag and tag in half
               for tag in (getattr(style, "open", ""),
                           getattr(style, "close", "")))


def _parse_teacher_output(text: str, style) -> tuple:
    """(think, answer) from a teacher's raw output.

    Tries the teacher's native delimiter first (a teacher that actually emits
    its style's tags), then the prompted `AnswerMarker` (prose teachers like
    R1-distill). Both halves must be non-empty for a trace to pass.
    """
    from ..config.reasoning import split

    marker = getattr(style, "answer_marker", "") or "ANSWER:"

    def _clean(half: str) -> str:
        """No stray delimiters in a half. THIS IS NOT TIDYING.

        The re-emit below wraps `think` in the target tags, so a `think`
        that still carries a "</think>" produces "</think></think>" in the
        corpus - and eval, which uses this same splitter to READ, then cuts
        at the first closer and scores an answer that begins with a stray
        tag. A corpus-wide constant subtracted from every score, looking
        exactly like a specialist that came out weak.
        """
        out = half
        for tag in (getattr(style, "open", ""), getattr(style, "close", "")):
            if tag:
                out = out.replace(tag, " ")
        return out.strip()

    # THE DELIMITER FIRST, ALWAYS. `split` now understands a lone closer,
    # so a teacher that reasons in tags is read as reasoning in tags even
    # when its opener lived in the prompt - and the marker below stays what
    # it was meant to be, a fallback for teachers that emit no delimiter at
    # all rather than the path every R1 model took.
    think, answer, reasoned = split(text, style)
    if reasoned and think and answer:
        # A teacher told to write ANSWER: will often ALSO write it, after a
        # perfectly good answer. Keep the answer and drop the summary: the
        # full response is the thing worth learning, and training on the
        # one-liner is what produced a trace whose entire response was the
        # word `calculate_average`.
        cut = _marker_at(answer, marker)
        if cut > 0:
            answer = answer[:cut].strip() or answer
        elif cut == 0:
            answer = answer[len(marker):].strip()
        think, answer = _clean(think), _clean(answer)
        if think and answer:
            return think, answer

    idx = _marker_at(text, marker)
    if idx != -1:
        think = _clean(text[:idx])
        # The marker may have been reached past leading emphasis, so cut
        # after the marker TEXT rather than a fixed offset from its start.
        after = text.upper().find(marker.upper(), idx)
        answer = _clean(text[after + len(marker):])
        if think and answer:
            return think, answer
    return "", ""


def _load_tool_surface() -> Optional[List[Dict[str, Any]]]:
    """Load optional real tool surface for specialisation."""
    import os
    url = os.environ.get("SEREN_TOOL_SURFACE_URL", "")
    filepath = os.environ.get("SEREN_TOOL_SURFACE_FILE", "")

    if not url and not filepath:
        return None

    tools = None
    if url:
        try:
            import urllib.request
            with urllib.request.urlopen(url, timeout=5) as r:
                payload = json.loads(r.read().decode())
            tools = payload.get("tools", payload) if isinstance(payload, dict) else payload
        except Exception as e:
            print(f"   tool surface URL failed ({e})")

    if tools is None and filepath and os.path.exists(filepath):
        with open(filepath) as f:
            tools = json.load(f)

    if not tools:
        raise RuntimeError("a tool surface was requested but could not be loaded")

    for t in tools:
        t["inputSchema"] = t.get("inputSchema") or t.get("input_schema") or {}
    usable = [t for t in tools if t.get("name") and t["inputSchema"]]
    print(f"   SPECIALISING on {len(usable)} real tools (agnostic mode is off)")
    return usable


def _synth_tool_surface(rnd, n_tools: int) -> List[Dict[str, Any]]:
    """Freshly generated MCP tool surface — server-agnostic."""
    _VERBS = ["get", "list", "create", "delete", "update", "search", "fetch", "send",
              "start", "stop", "restart", "check", "validate", "export", "import",
              "resolve", "register", "purge", "archive", "summarise", "count", "diff"]
    _NOUNS = ["record", "job", "device", "session", "index", "artifact", "snapshot",
              "queue", "bucket", "ticket", "node", "channel", "policy", "token",
              "manifest", "schedule", "profile", "endpoint", "volume", "alert"]
    _ADJS = ["stale", "pending", "archived", "active", "orphaned", "recent"]
    _STRARG = ["name", "path", "key", "query", "target", "label", "region", "id",
               "pattern", "prefix", "channel", "format", "source", "destination"]
    _INTARG = ["limit", "offset", "depth", "timeout_seconds", "retries", "port",
               "max_results", "page", "priority", "ttl_hours"]
    _BOOL = ["recursive", "dry_run", "force", "verbose", "include_archived",
             "follow_symlinks", "strict"]
    _ENUMS = {
        "format": ["json", "yaml", "csv", "text"],
        "level":  ["debug", "info", "warn", "error"],
        "order":  ["asc", "desc"],
        "scope":  ["local", "global", "session"],
        "state":  ["open", "closed", "any"],
    }
    _PATTERNS = [
        ("path", r"^/[A-Za-z0-9._/-]*$"),
        ("id",   r"^[a-f0-9]{8}$"),
        ("name", r"^[a-z][a-z0-9_]{2,30}$"),
    ]

    tools, used = [], set()
    for _ in range(n_tools):
        for _try in range(20):
            name = f"{rnd.choice(_VERBS)}_{rnd.choice(_NOUNS)}"
            if rnd.random() < 0.25:
                name = f"{rnd.choice(_VERBS)}_{rnd.choice(_ADJS)}_{rnd.choice(_NOUNS)}"
            if name not in used:
                used.add(name)
                break
        else:
            continue

        props, required = {}, []
        for _ in range(rnd.randint(1, 4)):
            roll = rnd.random()
            if roll < 0.40:
                a = rnd.choice(_STRARG)
                spec = {"type": "string", "description": f"The {a} to operate on."}
                if rnd.random() < 0.30:
                    for key, pat in _PATTERNS:
                        if key in a:
                            spec["pattern"] = pat
                            break
                props[a] = spec
            elif roll < 0.62:
                a = rnd.choice(_INTARG)
                spec = {"type": "integer", "description": f"Value for {a}."}
                if rnd.random() < 0.5:
                    spec["minimum"] = 1
                    spec["maximum"] = rnd.choice([10, 100, 1000])
                props[a] = spec
            elif roll < 0.78:
                a = rnd.choice(_BOOL)
                props[a] = {
                    "type": "boolean",
                    "description": f"Whether to {a.replace('_', ' ')}."
                }
            elif roll < 0.92:
                a = rnd.choice(list(_ENUMS))
                props[a] = {
                    "type": "string",
                    "enum": list(_ENUMS[a]),
                    "description": f"One of {', '.join(_ENUMS[a])}."
                }
            else:
                a = rnd.choice(_STRARG) + "s"
                props[a] = {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": f"A list of {a}."
                }

        if props:
            for a in props:
                if rnd.random() < 0.5:
                    required.append(a)
            if not required:
                required = [rnd.choice(list(props))]

        desc_suffix = rnd.choice([
            "Returns a summary.",
            "Operates on the given target.",
            "Idempotent.",
            "May take a moment.",
        ])
        tools.append({
            "name": name,
            "description": f"{name.replace('_', ' ').capitalize()}. {desc_suffix}",
            "inputSchema": {"type": "object", "properties": props, "required": required},
        })
    return tools


def _expert_rng(config, expert_name: str) -> random.Random:
    """The deterministic draw stream for one expert's generated corpus.

    `config.seed` is NOT in _FINGERPRINT_EXCLUDE, so it is hashed into
    `build_id` - two runs at the same seed advertise the same build. They were
    not the same build: every generator in this file reached for the global,
    unseeded `random`, so three runs produced three different tool surfaces
    under one id. An id that does not predict the data is worse than no id.

    Per-EXPERT, not per-run: seeding one stream and sharing it would make the
    draws depend on which expert ran first, and two experts seeded identically
    would get the identical tool surface. The expert name is mixed in with
    sha256 rather than added, so neighbouring seeds do not give overlapping
    streams.
    """
    seed = getattr(config, "seed", 42)
    digest = hashlib.sha256(f"{seed}:{expert_name}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _agent_batch_specs(n: int, real_surface, system_prompt: str, rnd=None):
    """n independent (msgs, tools, task, listing) specs.

    `rnd` is the expert's seeded stream (see _expert_rng). It defaults to the
    global module RNG only so a caller that does not care still works; the
    build always passes one.
    """
    rnd = rnd if rnd is not None else random
    batch = []
    for _ in range(n):
        k = rnd.randint(3, 8)
        if real_surface:
            tools = rnd.sample(real_surface, min(k, len(real_surface)))
        else:
            tools = _synth_tool_surface(rnd, k)

        target = rnd.choice(tools)
        listing = {
            "jsonrpc": "2.0", "id": 1,
            "result": {"tools": [{"name": t["name"],
                                  "description": t.get("description", ""),
                                  "inputSchema": t["inputSchema"]} for t in tools]}
        }
        task = (f"{target.get('description') or target['name']} "
                f"Discover what you can do first, then do it.")
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task},
            {"role": "assistant", "content": '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'},
            {"role": "tool", "content": json.dumps(listing)},
        ]
        batch.append((msgs, tools, task, listing))
    return batch


def _extract_calls(text: str) -> List[Dict[str, Any]]:
    """Brace-matched JSON-RPC extraction from generation text."""
    out = []
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        depth, in_str, esc = 0, False, False
        for j in range(i, len(text)):
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[i:j + 1])
                        if isinstance(obj, dict) and "method" in obj:
                            out.append(obj)
                    except Exception:
                        pass
                    break
    return out


def _validate_tool_call(call: Dict, tools_by_name: Dict) -> tuple:
    """Check a JSON-RPC tools/call against the real schema. Returns (ok, reason)."""
    if not isinstance(call, dict):
        return False, "not an object"
    if call.get("method") != "tools/call":
        return False, f"method {call.get('method')!r}"

    params = call.get("params") or {}
    name = params.get("name")
    if name not in tools_by_name:
        return False, f"unknown tool {name!r}"

    schema = tools_by_name[name]["inputSchema"]
    args = params.get("arguments")
    if not isinstance(args, dict):
        return False, "arguments not an object"

    props = schema.get("properties") or {}
    for req in schema.get("required") or []:
        if req not in args:
            return False, f"missing required arg {req!r}"
    for k, v in args.items():
        if k not in props:
            return False, f"unknown arg {k!r} for {name}"
        spec = props[k]
        want = spec.get("type")
        if want == "string" and not isinstance(v, str):
            return False, f"{k} should be string"
        # PARENTHESES ARE LOAD-BEARING. `a and not b or isinstance(v, bool)`
        # binds as `(a and not b) or isinstance(v, bool)`, so EVERY bool was
        # rejected regardless of its declared type. Measured over 2,000
        # synthesized surfaces: 22.4% of tools have a required boolean, so
        # ~21% of generated examples were unwinnable by construction and the
        # accepted corpus contained zero passing boolean calls - the tools
        # expert was being trained never to use them. The 5% accept-rate
        # tripwire never fired because 79% still got through.
        if want == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
            return False, f"{k} should be integer"
        if want == "number" and (not isinstance(v, (int, float)) or isinstance(v, bool)):
            return False, f"{k} should be number"
        if want == "boolean" and not isinstance(v, bool):
            return False, f"{k} should be boolean"
        if want == "array" and not isinstance(v, list):
            return False, f"{k} should be array"
        if want in ("integer", "number") and isinstance(v, (int, float)) and not isinstance(v, bool):
            if spec.get("minimum") is not None and v < spec["minimum"]:
                return False, f"{k} below minimum"
            if spec.get("maximum") is not None and v > spec["maximum"]:
                return False, f"{k} above maximum"
        if spec.get("enum") is not None and v not in spec["enum"]:
            return False, f"{k}={v!r} not in enum"
        if spec.get("pattern") and isinstance(v, str):
            import re as _re
            if not _re.search(spec["pattern"], v):
                return False, f"{k} fails pattern"
    return True, "ok"


# ---------------------------------------------------------------------------
# Teacher backends
# ---------------------------------------------------------------------------

class _HFTeacher:
    """transformers + bitsandbytes nf4 teacher."""
    batch_size: int

    def __init__(self, config, model=None, max_new_tokens=None):
        self.model_id = model or config.teacher_model
        # UNBOUNDED HAS TO BECOME A NUMBER HERE. transformers' generate()
        # falls back to max_length when max_new_tokens is None, and that
        # default is TWENTY tokens - so passing None through would turn "let
        # the chain finish" into the shortest generation this file can
        # produce. The model's own context window is the honest ceiling.
        # config.teacher_max_new is the FALLBACK, reached only when a caller
        # passes nothing. Every loop in this file now passes its own.
        self.max_new_tokens = _resolve_max_new(max_new_tokens,
                                               config.teacher_max_new)
        self._unbounded = self.max_new_tokens is None
        self.batch_size = config.teacher_batch
        # SEED THE SAMPLER TOO, or `build_id` still lies. The batch specs are
        # deterministic now, but generate(do_sample=True) draws from torch's
        # global RNG - including the ONE probe generation in
        # generate_reasoning_traces that decides, for the whole corpus, whether
        # the teacher gets the tag prompt or the marker prompt. Unseeded, that
        # coin flip re-decides the shape of every trace on every run.
        from transformers import set_seed
        set_seed(getattr(config, "seed", 42))
        try:
            from transformers import BitsAndBytesConfig
        except ImportError:
            raise ImportError("bitsandbytes is required for the HF teacher")

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=None,  # will be set after torch import
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        import torch
        quant_config.bnb_4bit_compute_dtype = torch.bfloat16

        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=quant_config,
            device_map={"": 0},
            max_memory={0: config.teacher_max_memory},
            cache_dir=config.hf_home,
            trust_remote_code=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, cache_dir=config.hf_home)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _budget(self, prompt_len: int) -> int:
        """Tokens this call may generate. Never None - see __init__."""
        if not self._unbounded:
            return self.max_new_tokens
        # ONE COPY OF THE WINDOW GUARD, shared with the eval - which needs the
        # identical sentinel handling and grew it here first. See
        # cfg.model_window for why a tokeniser will happily claim a window of
        # a trillion tokens.
        return cfg.unbounded_budget(prompt_len, model=self.model,
                                    tokenizer=self.tokenizer)

    def complete(self, prompts, max_new_tokens=None):
        """Generate. `max_new_tokens` overrides this call's ceiling only.

        See the vLLM teacher's note: the salvage pass asks for a small reserve
        and must not disturb the standing budget the next batch will use.
        """
        import torch
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        budget = (self._budget(inputs.input_ids.shape[1])
                  if max_new_tokens is None else max(1, int(max_new_tokens)))
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=budget,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        cut = inputs.input_ids.shape[1]
        eos = self.tokenizer.eos_token_id
        out = []
        for o in outputs:
            grown = o[cut:]
            # WHY IT STOPPED, derived rather than reported: transformers does
            # not hand back a finish_reason, so ask the two questions it
            # leaves answerable - did it run to the budget, and did it end on
            # the stop token. Ran to the budget without an eos is a
            # guillotined generation, which is the one the corpus must not
            # keep.
            ran_out = len(grown) >= budget
            ended = eos is not None and len(grown) and int(grown[-1]) == eos
            reason = "length" if (ran_out and not ended) else "stop"
            out.append(Completion(
                self.tokenizer.decode(grown, skip_special_tokens=True),
                reason))
        return out

    def close(self):
        import torch
        del self.model
        torch.cuda.empty_cache()


class _VLLMTeacher:
    """vLLM teacher — continuous batching + paged KV."""
    batch_size: int

    def __init__(self, config, model=None, max_new_tokens=None):
        # A SENTENCE, NOT A TRACEBACK. Preflight refuses this build before
        # it starts (see _check_generator), so reaching here without vllm
        # means somebody got past it - a resumed run, a stage invoked
        # directly, a preflight that could not see the config. The bare
        # `from vllm import LLM` this replaces produced
        # "ModuleNotFoundError: No module named 'vllm'" from inside a
        # generator forty minutes into a build, with nothing tying it back
        # to the one line in the recipe that asked for it.
        # SPAWN, SET BEFORE THE IMPORT, AND UNCONDITIONALLY.
        #
        # vLLM v1 runs its EngineCore in a separate process. On Linux that
        # forks by default, and a forked child cannot re-initialise a CUDA
        # context its parent already holds:
        #
        #     RuntimeError: Cannot re-initialize CUDA in forked subprocess.
        #
        # vLLM DOES detect this itself - it logs "Overriding
        # VLLM_WORKER_MULTIPROC_METHOD to 'spawn' ... Reasons: CUDA is
        # initialized" - and that is exactly why this line is here anyway.
        # Observed on a real build: the detector did NOT fire, the engine
        # forked, and the stage died; the same box with an explicit
        # torch.zeros(1, device="cuda") first DID trip it. The likely gap is
        # that preflight calls torch.cuda.is_available(), which touches the
        # driver enough to poison a fork without making
        # torch.cuda.is_initialized() true - two different questions, and
        # vLLM asks the narrower one.
        #
        # We do not have to guess: this pipeline has ALWAYS touched CUDA by
        # the time it reaches a teacher. So say so, rather than waiting on a
        # detector that has already missed once here.
        #
        # setdefault, so an operator who exports something else still wins.
        # BEFORE the import, because the multiprocessing context is settled
        # as vllm loads - moving this line below the import is the kind of
        # tidy-up that would put the fork crash back with nothing to show
        # why. tests/test_preflight_generator.py pins the ordering.
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:

            raise RuntimeError(
                "runtime.use_vllm is on (or MSMOE_VLLM=1) and vllm is not "
                "installed on this box. pip install vllm, or set "
                "`runtime: {use_vllm: false}` in the recipe. It is not "
                "silently downgraded to transformers because use_vllm is "
                "part of the build fingerprint and moves the teacher batch "
                "from 96 to 512 - the corpus would not match its build_id."
            ) from exc
        # AutoTokenizer was imported in _HFTeacher.__init__ and used here,
        # where nothing binds it - a NameError waiting for the first recipe
        # with a synth expert on the vLLM path. transformers cannot move to
        # module level (that would put torch behind `ms-moe-maker validate`),
        # so it is imported here, in the function that uses it.
        from transformers import AutoTokenizer
        self.model_id = model or config.teacher_model
        self._SamplingParams = SamplingParams
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, cache_dir=config.hf_home)
        # ONE ENGINE, NOT TWO. This used to construct the LLM, and then - if
        # vllm_quantization was set - construct a SECOND one and overwrite
        # the first. At gpu_memory_utilization 0.88 the discarded engine has
        # already claimed almost the whole card, so the quantized path was a
        # double model load into a GPU that no longer had room for it.
        # Dormant today because vllm_quantization defaults to None, which is
        # exactly how it survived: the only way to reach it is to set the
        # knob, and setting the knob is when you can least afford an OOM.
        kwargs = dict(
            model=self.model_id,
            dtype="bfloat16",
            gpu_memory_utilization=config.vllm_gpu_util,
            max_model_len=config.vllm_max_len,
            enable_prefix_caching=True,
            # download_dir, NOT cache_dir. Every other cache_dir=hf_home in
            # this file goes to a real HF API - AutoTokenizer.from_pretrained,
            # load_dataset - where it is the correct parameter name. This one
            # is a constructor that forwards **kwargs to vLLM EngineArgs,
            # which has no such field, so the idiom copy-pasted in here would
            # have TypeError'd on the first vLLM build. Checked against the
            # installed engine: EngineArgs offers download_dir and no
            # cache_dir.
            #
            # PASSED RATHER THAN OMITTED, and that is the part worth knowing.
            # builder.py already exports HF_HOME, so leaving this out would
            # work - but vLLM would then use the standard $HF_HOME/hub
            # layout, while the tokenizer three lines up caches into hf_home
            # DIRECTLY. Two different directories for one model, and the
            # second one is a fresh multi-gigabyte download of a teacher that
            # is already on the disk.
            download_dir=config.hf_home,
            trust_remote_code=True,

            # Engine-level seed, NOT SamplingParams(seed=...): a per-request
            # seed would hand every batch the same draw and the reasoning
            # generator, which rebuilds the same prompts each batch, would
            # generate one trace over and over. Same reason as the HF
            # teacher - config.seed is in the build id, so the sampler has
            # to honour it.
            seed=getattr(config, "seed", 42),
        )
        if config.vllm_quantization:
            kwargs["quantization"] = config.vllm_quantization
        try:
            self.llm = LLM(**kwargs)
        except TypeError as exc:
            # A REJECTED KWARG NAMES ITSELF. vLLM forwards **kwargs straight
            # to EngineArgs, so any name it does not carry is a TypeError -
            # and it would land in the middle of the synth stage, forty
            # minutes into a build, reading like a bug in this file rather
            # than a version difference in a fast-moving engine.
            #
            # The kwargs above are checked against vLLM 0.28 (that is how the
            # cache_dir/download_dir mistake was found). This exists because
            # 0.29 gets to disagree, and the person who meets that deserves
            # one sentence and the command that answers it.

            raise RuntimeError(
                f"vLLM rejected an engine argument: {exc}. The kwargs passed "
                f"were {sorted(kwargs)} - check them against EngineArgs for "
                f"the vllm version installed here "
                f"(python -c \"import dataclasses, vllm; "
                f"print([f.name for f in "
                f"dataclasses.fields(vllm.EngineArgs)])\")."
            ) from exc

        # None = "as far as the engine window allows", which is
        # max_model_len (vllm_max_len) minus the prompt. That is what 0 in a
        # recipe buys you: on a box with the VRAM for a bigger window, the
        # reasoning chain gets to finish instead of being cut at a number
        # somebody guessed.
        self.max_new_tokens = _resolve_max_new(max_new_tokens,
                                               config.teacher_max_new)
        # KEPT AS KWARGS SO A PER-CALL BUDGET CAN REBUILD THEM. A salvage
        # pass needs the same sampler with a different ceiling, and the
        # obvious route - copy the SamplingParams and set max_tokens - depends
        # on that object's copy semantics, which differ across vLLM versions
        # and cannot be checked from a box without vLLM on it. Rebuilding from
        # the kwargs uses only the constructor already known to work, because
        # it is the one this line has always called.
        self._sampler = dict(temperature=0.7, top_p=0.8, top_k=20,
                             repetition_penalty=1.05)
        self.params = SamplingParams(max_tokens=self.max_new_tokens,
                                     **self._sampler)
        self._SamplingParams = SamplingParams
        self.batch_size = config.vllm_batch

    def complete(self, prompts, max_new_tokens=None):
        """Generate. `max_new_tokens` overrides this call's ceiling only.

        The override exists for the salvage pass, which buys an ending with a
        small reserve rather than regenerating a whole example. It is a
        DIFFERENT question from the teacher's standing budget and must not
        change it: the next ordinary batch has to be unaffected.
        """
        params = self.params
        if max_new_tokens is not None:
            params = self._SamplingParams(
                max_tokens=max(1, int(max_new_tokens)), **self._sampler)
        outs = self.llm.generate(prompts, params)
        # finish_reason was here the whole time and was being dropped on the
        # floor: "stop" for a generation that ended itself, "length" for one
        # cut at the cap. See Completion.
        return [Completion(o.outputs[0].text,
                           getattr(o.outputs[0], "finish_reason", ""))
                for o in outs]

    def close(self):
        del self.llm
        import torch
        torch.cuda.empty_cache()
