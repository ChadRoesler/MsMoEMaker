"""The wiki stamp script - the release ritual, pinned.

Twelve pages used to be edited by hand per release, and drift slipped
through (one page said `master` while the rest said `main`). The script is
the one command, and these tests pin its three rules: missing markers are
refused by name, disagreement is refused page by page, and an
already-stamped wiki is a no-op (idempotence is what lets a future
tag-triggered workflow call it unchanged).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "stamp_wiki.py"


def _run(tag, wiki_dir, *extra):
    return subprocess.run(
        [sys.executable, str(SCRIPT), tag, "--wiki-dir", str(wiki_dir),
         *extra], capture_output=True, text=True)


def _page(wiki_dir, name, marker="v2.8.0"):
    (wiki_dir / name).write_text(
        f"# {name}\n\nValidated against commit/tag: {marker}\n\nbody\n",
        encoding="utf-8")


def test_stamping_moves_every_page(tmp_path):
    for name in ("Home.md", "Architecture.md", "Glossary.md"):
        _page(tmp_path, name)
    (tmp_path / "_Sidebar.md").write_text("# Wiki\n", encoding="utf-8")
    r = _run("v2.9.0", tmp_path)
    assert r.returncode == 0, r.stderr
    assert "3 pages  v2.8.0 -> v2.9.0" in r.stdout
    for name in ("Home.md", "Architecture.md", "Glossary.md"):
        assert "Validated against commit/tag: v2.9.0" in \
            (tmp_path / name).read_text(encoding="utf-8")
    # The sidebar is navigation, not a behavior page - untouched, unflagged.
    assert (tmp_path / "_Sidebar.md").read_text(encoding="utf-8") == "# Wiki\n"


def test_already_stamped_is_a_no_op(tmp_path):
    _page(tmp_path, "Home.md", marker="v2.9.0")
    before = (tmp_path / "Home.md").read_text(encoding="utf-8")
    r = _run("v2.9.0", tmp_path)
    assert r.returncode == 0, r.stderr
    assert "already stamped" in r.stdout
    assert (tmp_path / "Home.md").read_text(encoding="utf-8") == before


def test_disagreement_is_refused_page_by_page(tmp_path):
    _page(tmp_path, "Home.md", marker="v2.8.0")
    _page(tmp_path, "Architecture.md", marker="v2.7.5")
    r = _run("v2.9.0", tmp_path)
    assert r.returncode == 2
    assert "disagree" in r.stderr
    assert "Architecture.md: v2.7.5" in r.stderr, (
        "the refusal must NAME the odd page, not just say something drifted")
    assert "Validated against commit/tag: v2.8.0" in \
        (tmp_path / "Home.md").read_text(encoding="utf-8"), (
        "a refusal writes nothing")


def test_a_page_without_a_marker_is_refused_by_name(tmp_path):
    _page(tmp_path, "Home.md")
    (tmp_path / "NewPage.md").write_text("# New\n\nno marker here\n",
                                         encoding="utf-8")
    r = _run("v2.9.0", tmp_path)
    assert r.returncode == 2
    assert "NewPage.md" in r.stderr, (
        "a markerless page is a docs-ratchet violation and must be named")


def test_a_non_tag_is_refused(tmp_path):
    r = _run("2.9", tmp_path)
    assert r.returncode == 2
    assert "v2.9.0" in r.stderr, "the remedy names the expected shape"


def test_a_missing_wiki_dir_is_refused(tmp_path):
    r = _run("v2.9.0", tmp_path / "no-such-dir")
    assert r.returncode == 2
    assert "--wiki-dir" in r.stderr
