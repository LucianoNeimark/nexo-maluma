"""Tiny synthetic shards and macOS counters. No MLX execution or network."""
import hashlib
import os
from types import SimpleNamespace

import pytest

from nexo.product import swarm_budget as sb

MIB = 1 << 20
NAMES = [f"model-{i:05}-of-00008.safetensors" for i in range(1, 9)]
PAYLOADS = [bytes([i]) * 257 for i in range(1, 9)]


@pytest.fixture(autouse=True)
def resources(monkeypatch):
    monkeypatch.setattr(sb, "_limits", lambda: (32 * MIB, 30 * MIB, 25 * MIB))
    monkeypatch.setattr(sb, "_query", lambda *cmd: "1" if cmd[0].endswith("sysctl") else
                        "Pages free: 200.\nFile-backed pages: 500.\nSwapouts: 123456.\n")
    monkeypatch.setattr(sb.os, "sysconf", lambda key: 16384)
    monkeypatch.setattr(sb.shutil, "disk_usage", lambda path: SimpleNamespace(free=22 * MIB - 1))
    monkeypatch.setattr(sb.large, "SHARDS", {
        name: hashlib.sha256(data).hexdigest() for name, data in zip(NAMES, PAYLOADS)
    })
    monkeypatch.setattr(sb, "_verified", {})


def test_missing_directory_stays_missing_and_limits_only_reduce(tmp_path):
    root = tmp_path / "not-created" / "weights"
    assert sb.budget(root) == dict(ram_mib=10, disk_mib=21, cached=[])
    assert sb.budget(root, ram_mib=50, disk_mib=80) == sb.budget(root)
    assert sb.budget(root, ram_mib=5, disk_mib=0) == dict(ram_mib=5, disk_mib=0, cached=[])
    assert not root.parent.exists()


@pytest.mark.parametrize("bad", [-1, 3.2, True, "32768"])
def test_no_invalid_limits(tmp_path, bad):
    with pytest.raises(ValueError):
        sb.budget(tmp_path, ram_mib=bad)
    with pytest.raises(ValueError):
        sb.budget(tmp_path, disk_mib=bad)


@pytest.mark.parametrize("limits", [(7, 8, 9), (8, 7, 9), (8, 9, 7)])
def test_each_hardware_cap_is_binding(tmp_path, limits, monkeypatch):
    monkeypatch.setattr(sb, "_limits", lambda: tuple(n * MIB for n in limits))
    assert sb.budget(tmp_path, ram_mib=128)["ram_mib"] == 7


@pytest.mark.parametrize("pressure", ["1", "2", "4", "unknown"])
def test_memory_pressure_or_missing_counters_fail_closed(tmp_path, pressure, monkeypatch, capsys):
    monkeypatch.setattr(sb, "_query", lambda *cmd: pressure)
    assert sb.budget(tmp_path, ram_mib=10)["ram_mib"] == 0
    diagnostic = capsys.readouterr().err
    assert "0 MiB" in diagnostic and str(tmp_path) not in diagnostic


def test_only_matching_regular_files_are_advertised(tmp_path):
    (tmp_path / NAMES[0]).write_bytes(PAYLOADS[0])
    (tmp_path / NAMES[1]).write_bytes(PAYLOADS[0])
    (tmp_path / NAMES[2]).mkdir()
    (tmp_path / "other").write_bytes(PAYLOADS[3])
    (tmp_path / NAMES[3]).symlink_to(tmp_path / "other")
    os.mkfifo(tmp_path / NAMES[4])
    (tmp_path / NAMES[7]).write_bytes(PAYLOADS[7])
    assert sb.budget(tmp_path) == dict(ram_mib=10, disk_mib=21, cached=[1, 8])
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    assert sb.budget(link)["cached"] == []


def test_cache_hits_and_same_size_replacement(tmp_path, monkeypatch):
    target = tmp_path / NAMES[0]
    target.write_bytes(PAYLOADS[0])
    original = hashlib.file_digest
    hashed = []

    def tracked(stream, algorithm):
        hashed.append(stream.fileno())
        return original(stream, algorithm)

    monkeypatch.setattr(sb.hashlib, "file_digest", tracked)
    assert sb.budget(tmp_path)["cached"] == sb.budget(tmp_path)["cached"] == [1]
    assert len(hashed) == 1
    replacement = tmp_path / "replace"
    replacement.write_bytes(PAYLOADS[1])
    replacement.replace(target)
    assert sb.budget(tmp_path)["cached"] == []
    assert len(hashed) == 2


def test_mid_hash_write_never_populates_cache(tmp_path, monkeypatch):
    target = tmp_path / NAMES[0]
    target.write_bytes(PAYLOADS[0])
    original = hashlib.file_digest

    def mutate(stream, algorithm):
        digest = original(stream, algorithm)
        target.write_bytes(b"replacement")
        return digest

    monkeypatch.setattr(sb.hashlib, "file_digest", mutate)
    assert sb.budget(tmp_path)["cached"] == []
    assert not sb._verified


def test_fits_rechecks_memory_and_missing_pieces():
    stage = dict(stage=0, shards=[1, 2], download=[2], ram_mib=11, disk_mib=3,
                 shard_bytes={"1": MIB, "2": MIB})
    profile = dict(ram_mib=11, disk_mib=3, cached=[1])
    assert sb.fits(profile, stage)
    assert not sb.fits(dict(profile, ram_mib=10), stage)
    assert not sb.fits(dict(profile, disk_mib=2), stage)
    assert not sb.fits(dict(profile, disk_mib=100, cached=[]), stage)
    assert sb.fits(dict(profile, disk_mib=0, cached=[1, 2]), stage)
    for bad in ([True], [1, 1], [1, 9], [0], "1"):
        assert not sb.fits(dict(profile, cached=bad), stage)
    assert not sb.fits(profile, dict(stage, ram_mib=False))
    assert not sb.fits(profile, dict(stage, disk_mib=0))
    assert not sb.fits(profile, {})


def test_capacity_contract_and_partial_download():
    from nexo.product.swarm_capacity import Table, stage_cost

    table = Table({"1": MIB, "2": MIB}, {(0, 0, 18): (7 * MIB, (1, 2))})
    stage = stage_cost(table, [0, 18, 34, 48], 0, [])
    profile = dict(ram_mib=1031, disk_mib=5, cached=[])
    assert sb.fits(profile, stage)
    assert not sb.fits(dict(profile, disk_mib=4), stage)
    assert sb.fits(dict(profile, disk_mib=3, cached=[2]), stage)


def test_no_resources_when_counters_are_unavailable(tmp_path, monkeypatch, capsys):
    def unavailable(*_):
        raise OSError(str(tmp_path))

    monkeypatch.setattr(sb, "_limits", unavailable)
    monkeypatch.setattr(sb.shutil, "disk_usage", unavailable)
    assert sb.budget(tmp_path) == dict(ram_mib=0, disk_mib=0, cached=[])
    assert str(tmp_path) not in capsys.readouterr().err
