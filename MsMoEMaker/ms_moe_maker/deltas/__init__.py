"""The delta archive - a built MoE in its compact form.

A MsMoE build's real artifact is small: the base model, one LoRA adapter per
expert, and the trained router gate. The stitcher re-derives the full MoE
from those inputs, deterministically. `pack` collects them from a finished
run; `materialize` re-derives the trained MoE from the archive.

Pack is deliberately torch-free: adapter files are copied, and the router
gate tensors are read and written through safetensors' numpy API. Materialize
is torch-gated by nature (it re-merges), but everything checkable without
torch - manifest schema, sha256s, the peft/transformers version pins, the
fingerprint round-trip - is refused in validate_archive before the first
torch import.
"""

from .materialize import ArchiveRefused, materialize, validate_archive
from .pack import (MANIFEST_SCHEMA, MissingAdapters, NoArtifacts, pack)

__all__ = ["ArchiveRefused", "MANIFEST_SCHEMA", "MissingAdapters",
           "NoArtifacts", "materialize", "pack", "validate_archive"]
