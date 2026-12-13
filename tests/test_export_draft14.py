"""Offline checks for the pinned 14B exporter, using only mock file contents."""
import hashlib
import json
import stat
import zipfile

import pytest

from nexo.drafts.weights import digest
from nexo.pipeline.large import QWEN14
from scripts import export_draft14 as exporter


@pytest.fixture
def run(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    adapter = folder / "adapter"
    adapter.mkdir(parents=True)
    tokenizer = folder / "tokenizer.json"
    tokenizer.write_bytes(b"private-tokenizer")
    monkeypatch.setattr(exporter.shard14, "WEIGHTS", folder)
    (adapter / "adapters.safetensors").write_bytes(b"test adapter")
    (adapter / "adapter_config.json").write_bytes(b"{}")
    (adapter / "private.log").write_bytes(b"private-log")
    manifest = dict(model=QWEN14["model"], revision=QWEN14["revision"],
                    train=8, valid=2, steps=24,
                    adapter_sha256=digest(adapter / "adapters.safetensors"),
                    config_sha256=digest(adapter / "adapter_config.json"))
    (adapter / "manifest.json").write_text(json.dumps(manifest))
    manifest_sha = digest(adapter / "manifest.json")
    status = dict(status="completed", mode="physical_macs", clients=["private-worker", "private-peer"],
                  cuts=list(exporter.shard14.CUTS), step=24, steps=24,
                  tokenizer_sha256=digest(tokenizer), metrics=dict(manifest_sha256=manifest_sha,
                      adapter_sha256=manifest["adapter_sha256"]))
    (folder / "status.json").write_text(json.dumps(status))
    status_sha = digest(folder / "status.json")
    control = dict(status_sha256=status_sha, checkpoint_verified=True,
                   adapter=manifest["adapter_sha256"], clients=2, steps=24)
    (folder / "control-final.json").write_text(json.dumps(control))
    return folder, dict(manifest_sha256=manifest_sha,status_sha256=status_sha)


def test_reproducible_private_export(run, tmp_path):
    archive = exporter.export(run[0], tmp_path / "first", **run[1])
    second = exporter.export(run[0], tmp_path / "second", **run[1])
    assert archive.read_bytes() == second.read_bytes()
    checksum = archive.with_suffix(".zip.sha256")
    assert checksum.read_text() == f"{digest(archive)}  {archive.name}\n"
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in (archive, checksum))
    with zipfile.ZipFile(archive) as z:
        assert z.namelist() == ["adapter_config.json", "adapters.safetensors", "manifest.json",
                                "README.md", "SHA256SUMS"]
        assert all(stat.S_IMODE(m.external_attr >> 16) == 0o600 for m in z.infolist())
        assert not any(b"private-" in z.read(name) for name in z.namelist())
        assert digest(run[0] / "tokenizer.json") in z.read("README.md").decode()
        assert z.read("SHA256SUMS").decode() == "".join(
            f"{hashlib.sha256(z.read(name)).hexdigest()}  {name}\n" for name in z.namelist()[:-1]
        )


@pytest.mark.parametrize("name", ["control-final.json", "status.json", "tokenizer.json",
                                  "adapter/adapter_config.json", "adapter/adapters.safetensors",
                                  "adapter/manifest.json"])
def test_rejects_changes_before_publication(run, tmp_path, name):
    path = run[0] / name
    if name == "control-final.json":
        path.write_text(json.dumps(dict(json.loads(path.read_text()), status_sha256="0" * 64)))
    else:
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        exporter.export(run[0], tmp_path / "out", **run[1])
    assert not (tmp_path / "out").exists()


def test_preserves_unrelated_files(run, tmp_path):
    archive = tmp_path / exporter.ARCHIVE
    archive.write_bytes(b"unrelated")
    with pytest.raises(FileExistsError):
        exporter.export(run[0], tmp_path, **run[1])
    assert archive.read_bytes() == b"unrelated"
    assert not archive.with_suffix(".zip.sha256").exists()

def test_pinned_export_without_secondary_receipt(run, tmp_path):
    folder, pins = run
    (folder / "control-final.json").unlink()
    assert exporter.export(folder, tmp_path / "copy", **pins).is_file()
    with pytest.raises(ValueError):
        exporter.export(folder, tmp_path / "wrong", **dict(pins, status_sha256="0" * 64))
