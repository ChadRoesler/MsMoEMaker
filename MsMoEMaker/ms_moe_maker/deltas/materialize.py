"""`deltas materialize` - re-derive the MoE from a compact archive.

The archive is the build's INPUTS: base model, one LoRA adapter per expert,
the trained router gate, the provenance stamp and a stamped recipe. This
module turns them back into the build's OUTPUTS by running the same code the
build ran:

    1. re-merge each specialist (base + adapter, PEFT merge_and_unload)
    2. re-stitch the MoE (the vendored stitcher, unchanged)
    3. verify_stitch - the re-merged specialists must splice bit-correctly
    4. copy the archived router gates into the skeleton
    5. optionally run the GGUF export

WHAT THE PROOFS ARE, HONESTLY. The build_id round-trip proves the INPUTS
are the same; the peft/transformers version pins prove the MERGE MATH is
the same; verify_stitch proves the stitch reproduced the specialists. It
does not bit-compare the re-merged weights against the original build's
merged weights - those were never packed, so there is nothing to compare
against. That is the deliberate trust boundary, and the version pins are
its load-bearing wall.

EVERYTHING CHECKABLE WITHOUT TORCH HAPPENS FIRST. validate_archive() runs
the manifest schema, the sha256s, the version pins and the fingerprint
round-trip before the first torch import - so a tampered or unpinned
archive is refused on any machine, and materialize() only needs the ML
stack for the work it exists to do.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict

from .pack import MANIFEST_SCHEMA, _sha256, _version


class ArchiveRefused(RuntimeError):
    """The archive cannot be materialized, and the reason is the message."""


def _check_gate_coverage(skeleton_keys, gate_keys):
    """(missing, extra): every archived gate must land, and every skeleton
    gate must be covered. Pure-key logic, split out so the coverage rule is
    testable without torch."""
    missing = [k for k in gate_keys if k not in skeleton_keys]
    extra = [k for k in skeleton_keys
             if k.endswith(".mlp.gate.weight") and k not in gate_keys]
    return missing, extra


def validate_archive(archive: str):
    """Every refusal that does not need torch. Returns the resolved
    PipelineConfig, or raises ArchiveRefused with the reason."""
    manifest_path = os.path.join(archive, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise ArchiveRefused(
            f"{archive} is not a delta archive (no manifest.json)")
    with open(manifest_path, encoding="utf-8") as fh:
        m = json.load(fh)
    if (m.get("schema_version") != MANIFEST_SCHEMA
            or m.get("kind") != "msmoe-deltas"):
        raise ArchiveRefused(
            f"manifest schema {m.get('schema_version')!r} / kind "
            f"{m.get('kind')!r} is not one this tool wrote")

    for rel, sha in (m.get("files") or {}).items():
        p = os.path.join(archive, rel)
        if not os.path.isfile(p):
            raise ArchiveRefused(
                f"the archive is missing {rel} (the manifest says it exists)")
        if _sha256(p) != sha:
            raise ArchiveRefused(
                f"{rel} does not match its manifest sha256 - the archive "
                f"was modified after packing")

    # THE MERGE-MATH PINS. PEFT's merge must produce the same bytes on this
    # box that the original build produced, or the re-merged specialists are
    # lookalikes - so an archive that does not RECORD its versions, or one
    # whose versions this box cannot match, is refused before anything is
    # loaded.
    for pkg in ("peft", "transformers"):
        pinned = m.get(f"{pkg}_version", "")
        if not pinned:
            raise ArchiveRefused(
                f"the archive does not record its {pkg} version, so the "
                f"re-merge cannot be guaranteed bit-identical - refusing to "
                f"build a lookalike model")
        have = _version(pkg)
        if have != pinned:
            raise ArchiveRefused(
                f"{pkg} version mismatch: the archive was merged with "
                f"{pinned}, this box has {have or 'none'}. Install the "
                f"pinned version and retry.")

    if not m.get("stamped_recipe"):
        raise ArchiveRefused(
            "the archive carries no stamped recipe - cannot resolve the build")
    import yaml

    from ..config import recipe as R
    from ..config.pipeline import build_config, build_id

    body = yaml.safe_load(m["stamped_recipe"])
    rec, _warns = R.parse(body)
    errs, _warns2 = R.validate(rec)
    if errs:
        raise ArchiveRefused(
            "the archive's stamped recipe fails validation: " + "; ".join(errs))
    config = build_config(rec)
    if build_id(config) != m.get("build_id"):
        raise ArchiveRefused(
            "the stamped recipe resolves to a different build_id than the "
            "archive records - this box's defaults disagree with the "
            "build's, and re-deriving here would not be the same model")
    if config.base_model != m.get("base_model"):
        raise ArchiveRefused(
            f"this box resolves the recipe's size to {config.base_model}, "
            f"the archive built from {m.get('base_model')} - the model table "
            f"has moved. Refusing rather than silently re-deriving from the "
            f"wrong base.")
    return config


def materialize(archive: str, *, gguf: bool = False) -> str:
    """Re-derive the trained MoE from `archive`. Returns the router dir.

    The specialist dirs land under the resolved config's output_root (the
    stamped recipe's own run directory), the stitcher skips or restitches by
    its provenance rules exactly as in a real build, and the archived gates
    are copied into the skeleton - so the result is the same moe_trained a
    full build would leave behind.
    """
    config = validate_archive(archive)

    with open(os.path.join(archive, "manifest.json"),
              encoding="utf-8") as fh:
        manifest: Dict[str, Any] = json.load(fh)

    try:
        import torch
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  Qwen2MoeForCausalLM)
        from peft import PeftModel
        from safetensors import safe_open
    except ImportError as exc:
        raise ArchiveRefused(
            "materializing needs the [train] extra (torch, transformers, "
            "peft, safetensors): " + str(exc)) from exc

    from ..moe import stitch as stitch_mod
    from ..run import stages as st
    from ..train.finetune import _strip_peft_residue

    out_root = config.output_root
    os.makedirs(out_root, exist_ok=True)
    print(f"\nRe-deriving {manifest['build_id']} from {archive}")

    # 1. Re-merge each specialist. Same discipline as the build's final
    # save: dense weights, peft residue stripped, zero steps impossible here
    # because the adapters ARE the trained weights.
    for safe in config.expert_names:
        spec = stitch_mod._specialist_dir(out_root, safe)
        if os.path.isfile(os.path.join(spec, "config.json")):
            print(f"[skip] specialist {safe} already present at {spec}")
            continue
        adapter = os.path.join(archive, "experts", safe, "adapter")
        print(f"   merging {safe}: base {config.base_model} + adapter ...")
        base = AutoModelForCausalLM.from_pretrained(
            config.base_model, torch_dtype=torch.bfloat16,
            device_map="auto")
        model = PeftModel.from_pretrained(base, adapter)
        merged = model.merge_and_unload()
        if _strip_peft_residue(merged, safe):
            print(f"   {safe}: stripped peft residue before the dense save")
        merged.save_pretrained(spec)
        AutoTokenizer.from_pretrained(config.base_model).save_pretrained(spec)
        del model, merged, base
        torch.cuda.empty_cache()

    # 2. Stitch + verify. The stitcher is the build's own, so the skeleton
    # is assembled exactly as the original run assembled it; the verifier
    # proves the re-merged specialists spliced correctly.
    print(f"   stitching {len(config.expert_names)} experts ...")
    moe_dir = stitch_mod.stitch_moe(config, list(config.expert_names))
    ok = stitch_mod.verify_stitch(
        moe_dir, output_root=out_root,
        gate_fill=config.shared_expert_gate_fill,
        router_init=getattr(config, "router_init", "zero"),
        router_init_std=config.router_init_std,
        seed=config.seed)
    if not ok:
        raise RuntimeError(
            "the re-derived skeleton failed verify_stitch - the re-merged "
            "specialists did not splice bit-correctly. The version pins "
            "passed, so this is a bug to report, not a bad archive.")

    # 3. Apply the TRAINED gates. The skeleton's gate is per router_init
    # (untrained); the archive carries the trained one, and every gate must
    # be covered in both directions - a missing or invented gate key is a
    # different router.
    print("   applying the trained router gate ...")
    gates_path = os.path.join(archive, "router", "gates.safetensors")
    with safe_open(gates_path, framework="pt") as fh:
        gates = {k: fh.get_tensor(k) for k in fh.keys()}
    skel = Qwen2MoeForCausalLM.from_pretrained(moe_dir,
                                               torch_dtype=torch.bfloat16)
    sd = skel.state_dict()
    missing, extra = _check_gate_coverage(list(sd), manifest["router_gates"])
    if missing or extra:
        raise RuntimeError(
            f"gate coverage mismatch - archived gates missing from the "
            f"skeleton: {missing}; skeleton gates the archive does not "
            f"cover: {extra}")
    for k, v in gates.items():
        sd[k].copy_(v.to(sd[k].dtype))
    router_dir = os.path.join(out_root, st.ARTIFACTS[st.ROUTER])
    os.makedirs(router_dir, exist_ok=True)
    skel.save_pretrained(router_dir)
    AutoTokenizer.from_pretrained(moe_dir).save_pretrained(router_dir)
    del skel
    torch.cuda.empty_cache()
    print(f"   trained MoE -> {router_dir} "
          f"({len(gates)} gate tensors applied)")

    if gguf:
        from ..moe.export import export_gguf
        export_gguf(config, router_dir)

    return router_dir
