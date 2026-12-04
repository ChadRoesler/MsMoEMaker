"""The base-model mirror tool, pinned where the pins can hold.

The tool's whole job is to survive HuggingFace's deletions - the huihui-ai
family died upstream and every build that pointed at it died at preflight
with a 404 that read exactly like a bad credential. These tests stub
huggingface_hub (the dev env does not install it) and pin the parts that can
be pinned without a network: what gets pulled, what a dead repo does to the
sweep, and the `models:` block that makes the mirror load-bearing.
"""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

_TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "tools", "mirror_bases.py")
_spec = importlib.util.spec_from_file_location("mirror_bases_tool", _TOOL)
tool = importlib.util.module_from_spec(_spec)
sys.modules["mirror_bases_tool"] = tool
_spec.loader.exec_module(tool)


@pytest.fixture
def fake_hub(monkeypatch):
    """A huggingface_hub stand-in that writes one fake weight file per repo."""
    import types

    hub = types.ModuleType("huggingface_hub")

    def _snapshot(repo_id, local_dir, **kw):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "model.safetensors").write_bytes(b"x")
        return str(local_dir)

    hub.snapshot_download = _snapshot
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return hub


def _run(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mirror_bases.py"] + argv)
    return tool.main()


class TestWhatGetsPulled:

    def test_weights_and_metadata_are_kept(self):
        assert any(p.endswith(".safetensors") for p in tool.ALLOW)
        assert any(p.endswith(".json") for p in tool.ALLOW)

    def test_quantised_and_binary_formats_are_not(self):
        """A GGUF is an OUTPUT of this pipeline, not an input - pulling every
        variant turns a 1 GB mirror into 20."""
        assert "*.gguf" in tool.IGNORE
        assert "*.bin" in tool.IGNORE
        assert "*.onnx" in tool.IGNORE


class TestTheSweep:

    def test_an_unknown_size_is_refused_before_any_download(self, tmp_path,
                                                            monkeypatch,
                                                            fake_hub, capsys):
        rc = _run(["--to", str(tmp_path), "--sizes", "99B"], monkeypatch)
        assert rc == 1
        assert "unknown size" in capsys.readouterr().err
        assert not any(tmp_path.iterdir()), (
            "nothing may be downloaded for a size that is not in the table")

    def test_a_mirror_prints_the_models_block(self, tmp_path, monkeypatch,
                                              fake_hub, capsys):
        rc = _run(["--to", str(tmp_path), "--sizes", "0.5B"], monkeypatch)
        out = capsys.readouterr().out
        assert rc == 0
        assert "models:" in out, "a mirror nothing points at is just a big dir"
        assert '"0.5B":' in out
        assert "safe:" in out and "abliterated:" in out, (
            "both halves of the entry were asked for and both must be "
            "written into the block")

    def test_one_dead_repo_does_not_end_the_sweep(self, tmp_path, monkeypatch,
                                                  capsys):
        """Aborting on the first miss tells you the least useful thing at
        the highest cost; the whole point is to find out what is still
        there."""
        import types

        hub = types.ModuleType("huggingface_hub")

        def _snapshot(repo_id, local_dir, **kw):
            if "Instruct" in repo_id:
                raise RuntimeError("Repository Not Found")
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            (Path(local_dir) / "model.safetensors").write_bytes(b"x")
            return str(local_dir)

        hub.snapshot_download = _snapshot
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        rc = _run(["--to", str(tmp_path), "--sizes", "0.5B"], monkeypatch)
        out = capsys.readouterr().out
        assert rc == 1
        assert "UNREACHABLE" in out
        assert "safe:" in out, (
            "the sweep aborted on the first miss - the surviving half of the "
            "entry was never mirrored or written into the block")
