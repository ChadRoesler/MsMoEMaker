"""The delta archive - `ms-moe-maker deltas <recipe>`.

These tests pack a FAKE finished run under tmp_path: specialist dirs with
adapter/ subdirs, a router checkpoint holding gate tensors, and the
stitcher's provenance stamp. All of it is written through safetensors'
numpy API (no torch), which is exactly the torch-free promise the packer
makes.
"""
from __future__ import annotations

import inspect
import json
import os

import numpy as np
import pytest
from safetensors.numpy import save_file as np_save

from ms_moe_maker.__main__ import main


def _recipe(tmp_path, **extra):
    body = {
        "schema_version": 1,
        "name": "t",
        "size": "0.5B",
        "experts": [
            {"name": "a", "source": {"kind": "local", "path": "./notes"}},
            {"name": "b", "source": {"kind": "local", "path": "./notes"}},
        ],
    }
    body.update(extra)
    path = tmp_path / "recipe.yaml"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def _finished_run(tmp_path, *, with_adapter=("a", "b"), with_router=True,
                  with_provenance=True):
    root = tmp_path / "msmoe_run_0.5B"
    (root / "moe_untrained").mkdir(parents=True)
    (root / "moe_trained").mkdir(parents=True)
    for name in ("a", "b"):
        spec = root / f"specialist_{name}"
        spec.mkdir(parents=True)
        (spec / "config.json").write_text('{"model_type": "qwen2"}',
                                          encoding="utf-8")
        if name in with_adapter:
            ad = spec / "adapter"
            ad.mkdir()
            np_save({"base_model.model.model.layers.0.mlp.gate_proj.lora_A.default.weight":
                     np.zeros((4, 2), dtype=np.float32)},
                    str(ad / "adapter_model.safetensors"))
            (ad / "adapter_config.json").write_text(
                '{"r": 4, "lora_alpha": 32}', encoding="utf-8")
    if with_router:
        gates = {
            "model.layers.0.mlp.gate.weight": np.zeros((2, 4), dtype=np.float32),
            # NOT a router gate - the filter must leave this behind.
            "model.layers.0.mlp.gate_proj.weight": np.ones((3, 2), dtype=np.float32),
        }
        np_save(gates, str(root / "moe_trained" / "model.safetensors"))
        (root / "moe_trained" / "config.json").write_text(
            '{"model_type": "qwen2_moe"}', encoding="utf-8")
    if with_provenance:
        (root / "moe_untrained" / ".specialists.json").write_text(
            json.dumps({"version": 1, "experts": {"a": {"files": 3},
                                                  "b": {"files": 3}}}),
            encoding="utf-8")
    return root


@pytest.fixture()
def finished(tmp_path, monkeypatch):
    """A complete fake run, cwd inside it - the CLI resolves everything
    relative to here, like the real one."""
    monkeypatch.chdir(tmp_path)
    _recipe(tmp_path)
    return _finished_run(tmp_path)


def test_pack_collects_the_compact_archive(finished, tmp_path, capsys):
    rc = main(["deltas", "recipe.yaml"])
    assert rc == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    assert "delta archive ->" in out

    archive = tmp_path / "msmoe_run_0.5B" / "msmoe_deltas"
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["kind"] == "msmoe-deltas"
    assert manifest["experts"] == ["a", "b"]
    assert manifest["router_gates"] == ["model.layers.0.mlp.gate.weight"], (
        "the gate filter must leave the dense gate_proj behind")
    assert manifest["base_model"], "the archive must name the base it derives from"
    assert manifest["seed"] == 42
    assert manifest["expert_ffn_width"] == 1.0

    # Every packed file exists and its sha256 matches the manifest's claim.
    import hashlib
    for rel, sha in manifest["files"].items():
        f = archive / rel
        assert f.is_file(), rel
        assert hashlib.sha256(f.read_bytes()).hexdigest() == sha, rel

    for expert in ("a", "b"):
        assert (archive / "experts" / expert / "adapter"
                / "adapter_model.safetensors").is_file()
        assert (archive / "experts" / expert / "adapter"
                / "adapter_config.json").is_file()
    assert (archive / "router" / "gates.safetensors").is_file()
    assert (archive / "router" / "config.json").is_file()
    # The provenance stamp travels under its own name, untouched.
    prov = json.loads((archive / "provenance.json").read_text(encoding="utf-8"))
    assert prov["experts"]["a"]["files"] == 3
    # The stamped recipe rides along so the far box resolves the SAME build.
    assert "msmoe_run" not in manifest["stamped_recipe"]
    assert "size: 0.5B" in manifest["stamped_recipe"]


def test_a_run_with_no_specialists_refuses(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _recipe(tmp_path)
    assert main(["deltas", "recipe.yaml"]) == 3
    assert "no specialist directories" in capsys.readouterr().out


def test_an_expert_without_adapters_refuses_and_names_it(
        tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _recipe(tmp_path)
    _finished_run(tmp_path, with_adapter=("a",))
    assert main(["deltas", "recipe.yaml"]) == 2
    assert "b" in capsys.readouterr().out


def test_a_run_without_provenance_refuses(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _recipe(tmp_path)
    _finished_run(tmp_path, with_provenance=False)
    assert main(["deltas", "recipe.yaml"]) == 2
    assert "provenance" in capsys.readouterr().out


def test_a_run_without_the_router_refuses(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _recipe(tmp_path)
    _finished_run(tmp_path, with_router=False)
    assert main(["deltas", "recipe.yaml"]) == 2
    assert "router" in capsys.readouterr().out


def test_packing_is_torch_free_by_source():
    """The packer's promise, pinned at source level like the other no-heavy
    -dep guarantees: no torch import, and the gates are read by parsing the
    safetensors header and converting bytes - no backend ever decodes bf16.

    NOTE the import form: `from ms_moe_maker.deltas import pack` binds the
    FUNCTION - the package re-exports it by name, shadowing the submodule -
    so the module is reached through importlib, which cannot be shadowed."""
    import importlib
    pack_mod = importlib.import_module("ms_moe_maker.deltas.pack")
    src = inspect.getsource(pack_mod)
    assert "import torch" not in src
    assert '"BF16"' in src and "frombuffer" in src, (
        "the gates must be read by parsing the header and converting the "
        "bytes - safetensors' numpy reader cannot decode bf16 on numpy "
        "below 2.1, which is exactly where the Spark's pack died")


def test_bf16_gates_survive_the_pack_without_ml_dtypes(tmp_path):
    """A REAL bf16 safetensors file, hand-crafted so no ml_dtypes is ever
    asked for: the Spark's pack died twice with 'data type bfloat16 not
    understood' because safetensors' numpy reader hands bf16 to numpy's
    dtype machinery, and numpy below 2.1 has no bfloat16. The packer now
    parses the header by hand and converts bf16 bits -> fp32 bits exactly -
    this test runs wherever numpy runs, and pins the values bit-for-bit."""
    import importlib
    import struct

    import numpy as np

    pack_mod = importlib.import_module("ms_moe_maker.deltas.pack")

    def bf16_bytes(values):
        out = b""
        for v in values:
            u32 = struct.unpack("<I", np.float32(v).tobytes())[0]
            out += struct.pack("<H", u32 >> 16)
        return out

    values = [1.5, 2.0, 4.0, -3.0]
    data = bf16_bytes(values)
    header = {
        "model.layers.0.mlp.gate.weight": {
            "dtype": "BF16", "shape": [2, 2],
            "data_offsets": [0, len(data)]},
        "__metadata__": {},
    }
    hbytes = json.dumps(header).encode("utf-8")
    path = tmp_path / "model.safetensors"
    path.write_bytes(len(hbytes).to_bytes(8, "little") + hbytes + data)

    gates = pack_mod._read_gates_raw(
        str(path), ["model.layers.0.mlp.gate.weight"])
    arr = gates["model.layers.0.mlp.gate.weight"]
    assert arr.dtype == np.float32
    assert arr.shape == (2, 2)
    assert arr.tolist() == [[1.5, 2.0], [4.0, -3.0]], (
        "bf16 -> fp32 must be an exact bitshift, not a rounding")


def test_pack_survives_repacking(tmp_path, monkeypatch, capsys):
    """packing twice overwrites, never half-lands: the staging dir is a
    sibling and os.replace swaps it in, so a re-run produces a fresh
    complete archive, not a merge of two."""
    monkeypatch.chdir(tmp_path)
    _recipe(tmp_path)
    _finished_run(tmp_path)
    assert main(["deltas", "recipe.yaml"]) == 0
    assert main(["deltas", "recipe.yaml"]) == 0, capsys.readouterr().out
    archive = tmp_path / "msmoe_run_0.5B" / "msmoe_deltas"
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["experts"] == ["a", "b"]
    assert not (tmp_path / "msmoe_run_0.5B" / "msmoe_deltas.packing").exists()


# ── materialize: the pre-torch refusals ─────────────────────────────────────

def _pack_archive(tmp_path, monkeypatch, capsys):
    """Pack a fake run with the version pins faked to 9.9.9, return the
    archive dir."""
    import importlib
    pack_mod = importlib.import_module("ms_moe_maker.deltas.pack")
    monkeypatch.setattr(pack_mod, "_version", lambda pkg: "9.9.9")
    monkeypatch.chdir(tmp_path)
    _recipe(tmp_path)
    _finished_run(tmp_path)
    assert main(["deltas", "recipe.yaml"]) == 0, capsys.readouterr().out
    return tmp_path / "msmoe_run_0.5B" / "msmoe_deltas"


def test_validate_archive_accepts_a_clean_archive(tmp_path, monkeypatch, capsys):
    """The whole pre-torch chain: manifest, shas, version pins, and the
    stamped recipe resolving to the SAME build_id and base model."""
    import importlib
    mat_mod = importlib.import_module("ms_moe_maker.deltas.materialize")
    monkeypatch.setattr(mat_mod, "_version", lambda pkg: "9.9.9")
    archive = _pack_archive(tmp_path, monkeypatch, capsys)
    config = mat_mod.validate_archive(str(archive))
    assert config.seed == 42
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    from ms_moe_maker.config.pipeline import build_id
    assert build_id(config) == manifest["build_id"]
    assert config.base == manifest["base_model"]


def test_validate_refuses_a_tampered_file(tmp_path, monkeypatch, capsys):
    import importlib
    mat_mod = importlib.import_module("ms_moe_maker.deltas.materialize")
    monkeypatch.setattr(mat_mod, "_version", lambda pkg: "9.9.9")
    archive = _pack_archive(tmp_path, monkeypatch, capsys)
    f = archive / "experts" / "a" / "adapter" / "adapter_config.json"
    f.write_text('{"r": 8}', encoding="utf-8")
    with pytest.raises(mat_mod.ArchiveRefused, match="sha256"):
        mat_mod.validate_archive(str(archive))


def test_validate_refuses_unrecorded_merge_versions(tmp_path, monkeypatch, capsys):
    """An archive packed on a box that could not see peft records an empty
    pin - and the materializer refuses it rather than re-merge with unknown
    math."""
    import importlib
    pack_mod = importlib.import_module("ms_moe_maker.deltas.pack")
    monkeypatch.setattr(pack_mod, "_version", lambda pkg: "")
    monkeypatch.chdir(tmp_path)
    _recipe(tmp_path)
    _finished_run(tmp_path)
    assert main(["deltas", "recipe.yaml"]) == 0, capsys.readouterr().out
    import importlib
    mat_mod = importlib.import_module("ms_moe_maker.deltas.materialize")
    monkeypatch.setattr(mat_mod, "_version", lambda pkg: "9.9.9")
    archive = tmp_path / "msmoe_run_0.5B" / "msmoe_deltas"
    with pytest.raises(mat_mod.ArchiveRefused,
                       match="does not record its peft version"):
        mat_mod.validate_archive(str(archive))


def test_validate_refuses_a_version_mismatch(tmp_path, monkeypatch, capsys):
    import importlib
    mat_mod = importlib.import_module("ms_moe_maker.deltas.materialize")
    monkeypatch.setattr(mat_mod, "_version", lambda pkg: "1.2.3")
    archive = _pack_archive(tmp_path, monkeypatch, capsys)   # pins 9.9.9
    with pytest.raises(mat_mod.ArchiveRefused, match="peft version mismatch"):
        mat_mod.validate_archive(str(archive))


def test_validate_refuses_a_drifting_stamped_recipe(tmp_path, monkeypatch, capsys):
    import importlib
    mat_mod = importlib.import_module("ms_moe_maker.deltas.materialize")
    monkeypatch.setattr(mat_mod, "_version", lambda pkg: "9.9.9")
    archive = _pack_archive(tmp_path, monkeypatch, capsys)
    m = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    # `name` is identity, not build content - it moves no fingerprinted field,
    # so the round-trip still resolves to the same build_id and no refusal
    # fires for it. `size` IS fingerprinted: changing it moves the build_id
    # (and the resolved base), which is exactly the drift the archive exists
    # to catch.
    assert "size: 0.5B" in m["stamped_recipe"]
    m["stamped_recipe"] = m["stamped_recipe"].replace("size: 0.5B", "size: 7B")
    (archive / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(mat_mod.ArchiveRefused, match="build_id"):
        mat_mod.validate_archive(str(archive))


def test_gate_coverage_is_checked_both_ways():
    from ms_moe_maker.deltas.materialize import _check_gate_coverage
    skel = ["model.layers.0.mlp.gate.weight", "model.layers.1.mlp.gate.weight",
            "model.layers.0.mlp.gate_proj.weight"]
    missing, extra = _check_gate_coverage(skel,
                                          ["model.layers.0.mlp.gate.weight"])
    assert missing == []
    assert extra == ["model.layers.1.mlp.gate.weight"], (
        "a skeleton gate the archive does not cover is a different router")
    missing, extra = _check_gate_coverage(
        skel, ["model.layers.0.mlp.gate.weight",
               "model.layers.2.mlp.gate.weight"])
    assert missing == ["model.layers.2.mlp.gate.weight"]
    assert extra == ["model.layers.1.mlp.gate.weight"]


def test_materialize_checks_before_it_imports_torch():
    """validate_archive must run BEFORE the first torch import, so a bad
    archive is refused on any machine - pinned at source level, since the
    torch-ful path only runs on the train box."""
    import importlib
    mat_mod = importlib.import_module("ms_moe_maker.deltas.materialize")
    src = inspect.getsource(mat_mod.materialize)
    assert src.index("config = validate_archive(archive)") < src.index(
        "import torch"), "materialize must refuse bad archives before "
    "importing torch"


def test_the_cli_refuses_cleanly_without_torch(tmp_path, monkeypatch, capsys):
    """The full pre-torch path through the CLI: a VALID archive still cannot
    materialize on a box without the [train] extra, and it says so with exit
    2 - not a traceback."""
    try:
        import torch  # noqa: F401
        pytest.skip("torch present - the torch-ful path runs on the train box")
    except ImportError:
        pass
    import importlib
    mat_mod = importlib.import_module("ms_moe_maker.deltas.materialize")
    monkeypatch.setattr(mat_mod, "_version", lambda pkg: "9.9.9")
    archive = _pack_archive(tmp_path, monkeypatch, capsys)
    rc = main(["deltas", str(archive), "--materialize"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "[train] extra" in captured.out + captured.err


# ── the bundle flag ─────────────────────────────────────────────────────────

def test_bundle_carries_the_delta_archive(tmp_path, monkeypatch, capsys):
    """bundle --deltas folds the archive into the zip under data/deltas/ and
    records its manifest in bundle.json - the handoff form of the whole
    story, recipe + deltas in one file."""
    import zipfile

    import importlib
    pack_mod = importlib.import_module("ms_moe_maker.deltas.pack")
    monkeypatch.setattr(pack_mod, "_version", lambda pkg: "9.9.9")
    monkeypatch.chdir(tmp_path)
    _recipe(tmp_path)
    _finished_run(tmp_path)
    assert main(["bundle", "recipe.yaml", "--deltas"]) == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    assert "delta archive included" in out

    zpath = tmp_path / "t.zip"
    assert zpath.is_file()
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        assert "data/deltas/manifest.json" in names
        assert "data/deltas/router/gates.safetensors" in names
        assert "data/deltas/experts/a/adapter/adapter_model.safetensors" in names
        meta = json.loads(zf.read("bundle.json"))
        assert meta["deltas"]["experts"] == ["a", "b"]
        assert meta["deltas"]["build_id"] == meta["build_id"], (
            "the delta archive inside the bundle must be THE SAME build the "
            "stamped recipe describes")
