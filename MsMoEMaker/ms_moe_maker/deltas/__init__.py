"""The delta archive - a built MoE in its compact form.

A MsMoE build's real artifact is small: the base model, one LoRA adapter per
expert, and the trained router gate. The stitcher re-derives the full MoE
from those inputs, deterministically. `pack` collects them from a finished
run; `materialize` re-derives (shipping separately).

Deliberately torch-free on the pack side: adapter files are copied, and the
router gate tensors are read and written through safetensors' numpy API, so
packing works in the base install - no ML stack.
"""

from .pack import (MANIFEST_SCHEMA, MissingAdapters, NoArtifacts, pack)

__all__ = ["MANIFEST_SCHEMA", "MissingAdapters", "NoArtifacts", "pack"]
