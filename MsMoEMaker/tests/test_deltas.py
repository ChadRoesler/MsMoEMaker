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
    -dep guarantees: no torch import, and safetensors is read through its
    numpy framework so tensors flow as numpy arrays."""
    from ms_moe_maker.deltas import pack as pack_mod
    src = inspect.getsource(pack_mod)
    assert "import torch" not in src
    assert 'framework="np"' in src, (
        "the router gates must be read through safetensors' numpy API - the "
        "torch framework would drag the ML stack into packing")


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
