# Contributing

## Local setup

```bash
cd MsMoEMaker
python -m venv .venv
# activate venv
pip install -e ".[dev]"
```

For build-path development:

```bash
pip install -e ".[train]"
```

### Reproducible training box

The pyproject carries FLOORS (`>=`) so consumers resolve freely; the box that
actually trains pins what it trains with. Generate the pin file and install
against it:

```bash
pip install pip-tools
pip-compile --extra train -o constraints-train.txt pyproject.toml
pip install -c constraints-train.txt -e ".[train]"
```

Regenerate `constraints-train.txt` whenever pyproject deps move and commit it
with the change. The whole Seren suite stays pip-only on purpose - uv had bad
times on Jetson AGX Xavier - and one package manager for the tree beats two.

## Test workflow

- Run full tests: `python -m pytest -q`
- Keep command/mode/event contract changes synchronized with docs and tests.

## Documentation policy

When a PR changes user-visible behavior, update the wiki in the same PR:

- command or flag changes -> `wiki/CLI-Reference.md`
- stage/event/manifest behavior changes -> `wiki/Architecture.md`
- failure mode/remediation changes -> `wiki/Troubleshooting-Signatures.md`
- README only for quick-start and high-level usage path

The wiki reference pages are the source of truth for behavior; the README is
quick-start only.

When cutting a release, stamp the wiki with one command — the `Validated
against commit/tag` markers are never edited by hand:

```bash
python tools/stamp_wiki.py vX.Y.Z    # refuses when pages disagree or lack
                                     # the marker; no-op when already stamped
```

## Commit/PR expectations

- Keep docs and behavior in sync.
- Prefer additive compatibility for event/contract vocabularies.
- Call out any breaking contract changes explicitly in PR notes.
