# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
# Part of Oathburn, a fork of Heretic by Philipp Emanuel Weidmann. See NOTICE.

"""
Standard copies of a tokenizer that a model repository ships next to its own code.

Some repositories implement their tokenizer as Python code, which would have to
run on the machine that loads the model, and add a copy in the standard
tokenizer format in a folder of its own (Qwen 4's "tokenizer-compat"). That copy
loads without any code from the repository, so Oathburn uses it when it is there.
"""

import json
from dataclasses import dataclass
from typing import Any

from transformers.utils import cached_file

# The folder such repositories keep the standard copy in.
STANDARD_TOKENIZER_FOLDER = "tokenizer-compat"


@dataclass(frozen=True)
class TokenizerSource:
    """Where a model's tokenizer is loaded from, and what that means for its processor."""

    # Folder of the repository to load the tokenizer from; None for its top folder.
    subfolder: str | None

    # Whether to save the processor's image and video processors instead of the
    # processor itself (see the processor_parts_only setting).
    processor_parts_only: bool

    # Whether Oathburn found the folder itself, rather than reading it from the settings.
    automatic: bool


def _find_file(
    model: str,
    name: str,
    revision: str | None,
    subfolder: str = "",
) -> str | None:
    """
    Returns the local path of a file of a model repository or local model
    directory, or None when the file can't be had.
    """
    try:
        return cached_file(model, name, revision=revision, subfolder=subfolder)
    except (OSError, ValueError):
        # No such file or repository, or no connection: nothing to go by.
        return None


def _read_json(
    model: str,
    name: str,
    revision: str | None,
    subfolder: str = "",
) -> dict[str, Any] | None:
    path = _find_file(model, name, revision, subfolder)

    if path is None:
        return None

    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, ValueError):
        return None

    return data if isinstance(data, dict) else None


def _names_repository_code(config: dict[str, Any] | None) -> bool:
    # "auto_map" is how a configuration file points at a class defined in the
    # repository's own Python files.
    return config is not None and bool(config.get("auto_map"))


def find_standard_tokenizer_folder(
    model: str,
    revision: str | None = None,
) -> str | None:
    """
    Returns the folder that holds a standard copy of the model's tokenizer when
    the tokenizer at the top of the repository is custom code, and None otherwise.
    """
    if not _names_repository_code(_read_json(model, "tokenizer_config.json", revision)):
        return None

    folder = STANDARD_TOKENIZER_FOLDER

    if _find_file(model, "tokenizer.json", revision, folder) is None:
        return None

    # A copy that points at repository code itself is not a standard copy.
    for name in ["tokenizer_config.json", "config.json"]:
        if _names_repository_code(_read_json(model, name, revision, folder)):
            return None

    return folder


def choose_tokenizer_source(
    model: str,
    revision: str | None,
    tokenizer_subfolder: str | None,
    processor_parts_only: bool,
) -> TokenizerSource:
    """
    Decides where to load the model's tokenizer from.

    With tokenizer_subfolder unset, a repository whose own tokenizer is custom
    code is loaded from its standard copy when it ships one. Its processor would
    load the repository's own tokenizer, so its standard parts are saved instead.
    A folder named in the settings is used as given, and an empty string keeps
    the top folder of the repository.
    """
    if tokenizer_subfolder is None:
        folder = find_standard_tokenizer_folder(model, revision)

        if folder is not None:
            return TokenizerSource(folder, True, True)

    return TokenizerSource(tokenizer_subfolder or None, processor_parts_only, False)
