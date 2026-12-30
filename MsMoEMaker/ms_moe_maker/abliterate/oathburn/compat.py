# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
# Part of Oathburn, a fork of Heretic by Philipp Emanuel Weidmann. See NOTICE.

"""
Compatibility with Heretic, the project Oathburn was forked from.

Oathburn renamed the `heretic` Python package to `oathburn`. These helpers keep
existing Heretic configuration files, reproduce.json manifests and third-party
plugins working:

- Built-in plugin paths written as `heretic.<module>.<Class>` are rewritten to
  `oathburn.<module>.<Class>`.
- When the original `heretic` package is not installed, `import heretic...`
  inside a third-party plugin resolves to the matching `oathburn` module.
"""

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from types import ModuleType

PACKAGE = "oathburn"
LEGACY_PACKAGE = "heretic"

# Distribution names on PyPI.
DISTRIBUTION = "oathburn"
LEGACY_DISTRIBUTION = "heretic-llm"


def normalize_plugin_name(name: str) -> str:
    """
    Rewrites a built-in Heretic plugin path to the equivalent Oathburn path.

    File-based plugin paths (`path/to/plugin.py:Class`) and third-party import
    paths are returned unchanged.
    """
    if name.startswith(f"{LEGACY_PACKAGE}."):
        return f"{PACKAGE}.{name.removeprefix(f'{LEGACY_PACKAGE}.')}"
    return name


class _LegacyPackageAliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolves `heretic` and `heretic.*` imports to the matching `oathburn` modules."""

    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname == LEGACY_PACKAGE or fullname.startswith(f"{LEGACY_PACKAGE}."):
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        # Return the real module object, so classes imported under either name
        # are identical (issubclass checks against Oathburn base classes pass).
        return importlib.import_module(PACKAGE + spec.name.removeprefix(LEGACY_PACKAGE))

    def exec_module(self, module: ModuleType) -> None:
        # The module was already executed when it was imported under its real name.
        pass


_alias_finder: _LegacyPackageAliasFinder | None = None


def install_legacy_import_alias() -> bool:
    """
    Lets third-party plugins written for Heretic import `heretic...` modules.

    Does nothing if the original `heretic` package is importable, so an existing
    Heretic installation is never shadowed. Returns whether the alias is active.
    """
    global _alias_finder

    if _alias_finder is not None:
        return True

    if importlib.util.find_spec(LEGACY_PACKAGE) is not None:
        return False

    _alias_finder = _LegacyPackageAliasFinder()
    sys.meta_path.insert(0, _alias_finder)
    return True
