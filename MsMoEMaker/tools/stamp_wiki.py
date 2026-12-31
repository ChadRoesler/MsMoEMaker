#!/usr/bin/env python
"""Stamp the wiki's validation markers for a release.

Every wiki page carries one line - `Validated against commit/tag: <value>` -
which says which released behavior the page describes. It used to be edited
by hand, twelve pages per release, and drift is how one page kept saying
`master` while the rest said `main`.

This script is the one command for it:

    python tools/stamp_wiki.py v2.9.0

RULES, LOUD ON PURPOSE:
  - Every page must carry the marker (a page without one is refused by name
    - a docs ratchet violation, not a typo to be papered over).
  - The pages must AGREE before the stamp moves (disagreement is refused,
    page by page - stamping over drift would silently bless whichever value
    wins the merge).
  - Already stamped = exit 0, nothing written (idempotent, so a future
    tag-triggered workflow can call it unchanged).

Exit codes: 0 stamped or already stamped; 2 refused with the remedy named.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

MARKER = re.compile(r"^Validated against commit/tag: (.+)$", re.MULTILINE)
TAG = re.compile(r"^v\d+\.\d+\.\d+$")


def _read_markers(wiki_dir: Path):
    """{page: current value} for every page that must carry the marker.
    Returns (markers, missing) - missing pages are a refusal, not a skip."""
    markers = {}
    missing = []
    for md in sorted(wiki_dir.glob("*.md")):
        if md.name == "_Sidebar.md":
            # The sidebar is navigation, not a behavior page - no marker,
            # and its absence must not read as a violation.
            continue
        text = md.read_text(encoding="utf-8")
        match = MARKER.search(text)
        if not match:
            missing.append(md.name)
            continue
        markers[md.name] = match.group(1).strip()
    return markers, missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stamp_wiki.py")
    ap.add_argument("tag", help="the release tag to stamp, e.g. v2.9.0")
    ap.add_argument("--wiki-dir", default=None,
                    help="the wiki directory (default: <repo>/wiki)")
    args = ap.parse_args(argv)

    if not TAG.match(args.tag):
        print(f"ERROR: {args.tag!r} is not a tag - stamping takes exactly "
              f"one, like v2.9.0. Fix the spelling and run it again.",
              file=sys.stderr)
        return 2

    wiki_dir = (Path(args.wiki_dir) if args.wiki_dir else
                Path(__file__).resolve().parents[2] / "wiki")
    if not wiki_dir.is_dir():
        print(f"ERROR: no wiki directory at {wiki_dir} - point --wiki-dir "
              f"at the checkout's wiki/ folder.", file=sys.stderr)
        return 2

    markers, missing = _read_markers(wiki_dir)
    if missing:
        print("ERROR: these pages carry no 'Validated against commit/tag' "
              "marker:", file=sys.stderr)
        for name in missing:
            print(f"  - {name}", file=sys.stderr)
        print("Every behavior page must carry the marker. Add the line "
              "(line 3, the page convention) and run again.", file=sys.stderr)
        return 2

    values = sorted(set(markers.values()))
    if len(values) > 1:
        print("ERROR: the pages disagree about which version they describe "
              "- stamping over drift would bless whichever value wins:",
              file=sys.stderr)
        for name in sorted(markers):
            print(f"  - {name}: {markers[name]}", file=sys.stderr)
        print("Repair the odd pages by hand, or stamp from the value the "
              "MAJORITY carries and fix the rest after.", file=sys.stderr)
        return 2

    current = values[0]
    if current == args.tag:
        print(f"wiki: already stamped {args.tag} ({len(markers)} pages)")
        return 0

    for name, value in sorted(markers.items()):
        path = wiki_dir / name
        text = path.read_text(encoding="utf-8")
        text = MARKER.sub(f"Validated against commit/tag: {args.tag}", text,
                          count=1)
        path.write_text(text, encoding="utf-8")
    print(f"wiki: {len(markers)} pages  {current} -> {args.tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
