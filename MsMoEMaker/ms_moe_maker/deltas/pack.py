"""`deltas` packer - collect the compact archive from a finished run.

What is packed, and WHY EACH PIECE:

  experts/<safe>/adapter/   the LoRA A/B matrices per expert. The compressed
                            form of the weights the stitcher splices; the
                            merged dense copies that sit beside them are the
                            UNcompressed form, and the whole point of the
                            archive is to not need those.
  router/                   the TRAINED router gate (model.layers.*.mlp.gate)
                            plus the MoE config.json. The stitcher can
                            regenerate the untrained skeleton, but the gate is
                            the specialisation - it must be carried.
  provenance.json           the stitcher's own stamp (which specialist files
                            this run spliced). An archive that cannot prove
                            where its deltas came from is not an archive, it
                            is a rumour.
  stamped_recipe (in the
  manifest)                 the recipe with every default stamped in - the
                            same document `bundle` writes - so the far box
                            resolves the SAME fingerprint and the re-derivation
                            is provably the same build.

THE ONE NEW HARD REQUIREMENT lives in the manifest too: the exact peft and
transformers versions. The materializer re-merges base + adapters, and merge
math must be bit-identical across boxes or the re-derived weights will not
verify - so it refuses on a mismatch instead of shipping a lookalike model.

Deliberately NO TORCH: safetensors' numpy API reads and writes the gate
tensors, adapters are copied byte-for-byte. Packing works in the base
install; only materializing needs the ML stack.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

from ..moe import stitch as stitch_mod
from ..run import stages as st

MANIFEST_SCHEMA = 1

_ADAPTER_FILES = ("adapter_model.safetensors", "adapter_model.bin")
_GATE_RE = re.compile(r"^model\.layers\.\d+\.mlp\.gate\.weight$")


class NoArtifacts(RuntimeError):
    """The run directory holds nothing to pack - no specialists at all."""


class MissingAdapters(RuntimeError):
    """One or more experts lack the adapter files the archive is built from."""


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_into(src: str, dest_dir: str, rel: str, files: Dict[str, str]) -> None:
    """Copy one file and record its sha256 - the manifest's own proof."""
    out = os.path.join(dest_dir, rel)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.copy2(src, out)
    files[rel.replace(os.sep, "/")] = _sha256(out)


def _collect_adapters(config, dest: str, files: Dict[str, str]) -> None:
    """One adapter dir per expert, byte-for-byte. Refuse per expert rather
    than silently packing an expertless archive."""
    missing: List[str] = []
    for safe in config.expert_names:
        spec = stitch_mod._specialist_dir(config.output_root, safe)
        adapter = os.path.join(spec, "adapter")
        if not os.path.isdir(adapter):
            missing.append(f"{safe} (no adapter/ - trained before the delta "
                           f"archive existed, or the 4-bit path)")
            continue
        found = [f for f in _ADAPTER_FILES if os.path.isfile(os.path.join(adapter, f))]
        cfg = os.path.join(adapter, "adapter_config.json")
        if not found or not os.path.isfile(cfg):
            missing.append(f"{safe} (adapter/ lacks adapter weights or "
                           f"adapter_config.json)")
            continue
        for name in found:
            _copy_into(os.path.join(adapter, name), dest,
                       f"experts/{safe}/adapter/{name}", files)
        _copy_into(cfg, dest, f"experts/{safe}/adapter/adapter_config.json",
                   files)
    if missing:
        raise MissingAdapters(
            "these experts have no trainable adapters on disk:\n    "
            + "\n    ".join(missing)
            + "\n  Retrain them with a current build - the final save now "
              "keeps the adapter beside the merged weights.")


def _safetensors_keys(path: str) -> List[str]:
    """The tensor names in a safetensors file - the header, parsed by hand,
    because the rest of this module never asks a backend to decode bf16."""
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(n).decode("utf-8"))
    return [k for k in header if not k.startswith("__")]


def _read_gates_raw(path: str, gate_keys: List[str]) -> Dict[str, Any]:
    """Read gate tensors WITHOUT any backend decoding bf16.

    safetensors' numpy reader hands bf16 tensors to numpy's dtype machinery,
    and numpy below 2.1 has no 'bfloat16' - 'data type bfloat16 not
    understood' is where the Spark's pack died TWICE (the read side, before
    any cast could run). So the header is parsed by hand and the raw bytes
    are converted here: bf16 -> fp32 is an exact bitshift, fp32 holds every
    bf16 value, and the materializer casts back to the model's dtype
    bit-exactly. Pure numpy, still no torch.
    """
    import numpy as np

    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(n).decode("utf-8"))
        base = 8 + n
        out: Dict[str, Any] = {}
        for key in gate_keys:
            info = header.get(key)
            if not isinstance(info, dict):
                raise MissingAdapters(
                    f"{path} holds no tensor named {key!r}")
            start, end = info["data_offsets"]
            fh.seek(base + start)
            raw = fh.read(end - start)
            dtype = info["dtype"]
            if dtype == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2")
                arr = np.frombuffer((u16.astype("<u4") << 16).tobytes(),
                                    dtype="<f4")
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype("float32")
            elif dtype == "F32":
                arr = np.frombuffer(raw, dtype="<f4")
            else:
                raise MissingAdapters(
                    f"{path}: gate dtype {dtype!r} is not one the archive "
                    f"knows how to carry (BF16/F16/F32)")
            out[key] = arr.reshape(info["shape"])
        return out


def _collect_router(config, dest: str, files: Dict[str, str]) -> List[str]:
    """The trained gate tensors + the MoE config, torch-free.

    The router checkpoint can be a single model.safetensors or sharded with
    an index; the gates are read by parsing the safetensors header and
    converting the bytes (see _read_gates_raw - no backend ever decodes
    bf16), and re-packed into one small file the materializer can load
    without parsing shards.
    """
    from safetensors.numpy import save_file as np_save

    router_dir = os.path.join(config.output_root, st.ARTIFACTS[st.ROUTER])
    if not os.path.isfile(os.path.join(router_dir, "config.json")):
        raise MissingAdapters(
            f"{router_dir} is missing - the router stage has not run, so "
            f"there is no trained gate to archive. Run the build through "
            f"`router` first.")
    idx = os.path.join(router_dir, "model.safetensors.index.json")
    single = os.path.join(router_dir, "model.safetensors")

    gates: Dict[str, Any] = {}
    if os.path.isfile(idx):
        with open(idx, encoding="utf-8") as fh:
            weight_map = json.load(fh)["weight_map"]
        gate_keys = [k for k in weight_map if _GATE_RE.match(k)]
        for shard in sorted(set(weight_map[k] for k in gate_keys)):
            gates.update(_read_gates_raw(
                os.path.join(router_dir, shard),
                [k for k in gate_keys if weight_map[k] == shard]))
    elif os.path.isfile(single):
        gate_keys = [k for k in _safetensors_keys(single)
                     if _GATE_RE.match(k)]
        gates.update(_read_gates_raw(single, gate_keys))
    else:
        raise MissingAdapters(f"{router_dir} has no safetensors weights")
    if not gates:
        raise MissingAdapters(
            f"{router_dir} holds no model.layers.*.mlp.gate.weight tensors")

    out_dir = os.path.join(dest, "router")
    os.makedirs(out_dir, exist_ok=True)
    np_save(gates, os.path.join(out_dir, "gates.safetensors"))
    files["router/gates.safetensors"] = _sha256(
        os.path.join(out_dir, "gates.safetensors"))
    _copy_into(os.path.join(router_dir, "config.json"), dest,
               "router/config.json", files)
    return sorted(gates.keys())


def _collect_provenance(config, dest: str, files: Dict[str, str]) -> None:
    """The stitcher's stamp, renamed but untouched - proof of WHICH
    specialist files these adapters were trained into."""
    stamp = stitch_mod.provenance_path(stitch_mod.stitch_dir(config))
    if not os.path.isfile(stamp):
        raise MissingAdapters(
            f"no provenance stamp at {stamp} - the stitch has not run, so "
            f"there is nothing to archive. Run the build first.")
    _copy_into(stamp, dest, "provenance.json", files)


def _stamped_recipe(recipe_path: str, config) -> str:
    """The same stamped recipe `bundle` writes - every default filled in -
    so the far box resolves the same fingerprint this run did."""
    import yaml

    from ..bundle import stamp as stamper
    from ..config.pipeline import build_fingerprint

    with open(recipe_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise RuntimeError(
            f"{recipe_path} does not contain a recipe mapping")
    stamped, marks = stamper.stamp(raw, config)
    text = stamper.render(stamped, marks,
                          header=["# stamped by deltas - every default in"])
    drift = stamper.verify(text, build_fingerprint(config), defaults_path=None)
    if drift:
        raise RuntimeError(
            "the stamped recipe does not rebuild to this run's fingerprint: "
            + ", ".join(drift) + ". This is a bug in the stamper, not your "
            "recipe.")
    return text


def _version(pkg: str) -> str:
    try:
        from importlib.metadata import version
        return version(pkg)
    except Exception:
        return ""


def pack(config, dest: str,
         recipe_path: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
    """Pack the run into a delta archive at `dest`. Returns (dest, manifest).

    Everything is written into a sibling `.packing` directory and moved into
    place with os.replace only after the manifest is on disk - same rule the
    provenance stamp keeps: a kill mid-write leaves the old archive or none,
    never half of one.
    """
    spec_dirs = [stitch_mod._specialist_dir(config.output_root, n)
                 for n in config.expert_names]
    if not any(os.path.isdir(d) for d in spec_dirs):
        raise NoArtifacts(
            f"no specialist directories under {config.output_root} - run "
            f"`ms-moe-maker build` first; the archive is collected from a "
            f"finished run, not invented.")

    from ..config.pipeline import build_id as _build_id

    staging = dest + ".packing"
    if os.path.exists(staging):
        shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging, exist_ok=True)
    files: Dict[str, str] = {}

    _collect_adapters(config, staging, files)
    gate_keys = _collect_router(config, staging, files)
    _collect_provenance(config, staging, files)

    manifest: Dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA,
        "kind": "msmoe-deltas",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_id": _build_id(config),
        "base_model": config.base,
        "seed": config.seed,
        "expert_ffn_width": config.expert_ffn_width,
        "peft_version": _version("peft"),
        "transformers_version": _version("transformers"),
        "experts": list(config.expert_names),
        "router_gates": gate_keys,
        "files": files,
    }
    if recipe_path:
        manifest["stamped_recipe"] = _stamped_recipe(recipe_path, config)

    with open(os.path.join(staging, "manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")

    if os.path.exists(dest):
        shutil.rmtree(dest, ignore_errors=True)
    os.replace(staging, dest)
    return dest, manifest
