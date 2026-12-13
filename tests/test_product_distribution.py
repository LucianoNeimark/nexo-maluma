"""Only local JSON fixtures and in-process GETs, with no probes or training."""
import json
import os

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from nexo.product import api, distribution

ROUTE = "/api/product/distribution"


def report():
    link = dict(samples=5, rtt_ms=1.125, p95_ms=2, up_mbps=50, down_mbps=60)
    layout = dict(stages=["A", "B", "C"], cuts=[0, 8, 16, 24])
    return dict(connected="local_processes", steps=2, synthetic_rtt_c_ms=0,
                links={"C": dict(link, rtt_ms=1.5), "A": link},
                ranking=dict(candidates=553, transport="standard", policy="all", selected=layout),
                profiles={"B": {"name": "private"}},
                training=dict(**layout, mode="local_processes", verified=True, steps=2,
                              transport="standard", checkpoint="private", parity={"exact": True}))


def write(root, data, number=1):
    folder = root / "wan-lab" / f"20261213-123456-{number:08x}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "report.json"
    path.write_text(json.dumps(data))
    os.utime(path, (1700000000 + number,) * 2)
    return path


def test_latest_report_from_both_roots_no_private_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    app = FastAPI()
    runs = tmp_path / "custom"
    api.install(app, runs=runs)
    with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 1357)) as c:
        assert c.get(ROUTE).json() == {"measurement": None}
        write(tmp_path / "runs", report())
        measurement = dict(local=True, measured_at=1700000001, steps=2, transport="standard",
                           links=[{"from": "A", "to": "B", "rtt_ms": 1.125},
                                  {"from": "C", "to": "B", "rtt_ms": 1.5}],
                           stages=[{"node": "A", "from": 0, "to": 7},
                                   {"node": "B", "from": 8, "to": 15},
                                   {"node": "C", "from": 16, "to": 23}],
                           candidates=553, parity=True, trained=True)
        result = c.get(ROUTE)
        assert result.json() == {"measurement": measurement}
        assert result.headers["cache-control"] == "no-store"
        assert c.get(ROUTE, headers={"origin":"https://other.example"}).status_code == 403
        other = report()
        other.update(connected="physical_macs", training=None)
        other["ranking"]["transport"] = "bundled"
        write(runs, other, 2)
        write(runs, dict(report(), synthetic_rtt_c_ms=30), 3)
        measurement.update(local=False, measured_at=1700000002, transport="bundled",
                           parity=None, trained=False)
        assert c.get(ROUTE).json() == {"measurement": measurement}


def test_one_worker_and_local_baseline_are_distinct(tmp_path):
    data = report()
    data.update(connected="physical_macs")
    del data["links"]["C"]
    data["ranking"].update(candidates=24, policy="auto", selected=dict(stages=["B"], cuts=[0,24]))
    data["training"].update(stages=["B"], cuts=[0,24], parity=None, benchmark={"parity":{"exact":True}})
    write(tmp_path, data)
    result = distribution.Reports(tmp_path).latest()
    assert result["stages"] == [{"node":"B", "from":0, "to":23}]
    assert len(result["links"]) == 1
    assert result["parity"] is None and result["trained"] and not result["local"]


@pytest.mark.parametrize(("path", "invalid"), [
    ("connected", "simulated"), ("steps", True), ("steps", 21), ("links", {}),
    ("synthetic_rtt_c_ms", False), ("synthetic_rtt_c_ms", 40),
    ("links.A.rtt_ms", float("nan")), ("links.C.p95_ms", float("inf")),
    ("links.C.rtt_ms", -1), ("links.A.samples", 0), ("links.A.up_mbps", False),
    ("ranking.candidates", True), ("ranking.transport", "private"),
    ("ranking.selected.cuts", [0,8,8,24]), ("ranking.selected.cuts", [0,8,16,25]),
    ("ranking.selected.stages", ["A","B","A"]), ("ranking.selected.stages", ["A","B","private"]),
    ("training.verified", False), ("training.cuts", [0,6,12,24]),
    ("training.steps", 1), ("training.parity.exact", "true"), ("training", {}),
])
def test_reject_invalid_or_simulated_measurements(tmp_path, path, invalid):
    data = report()
    obj = data
    *parents, last = path.split(".")
    for key in parents:
        obj = obj[key]
    obj[last] = invalid
    write(tmp_path, data)
    assert distribution.Reports(tmp_path).latest() is None


def test_only_finished_regular_lab_reports(tmp_path):
    source = write(tmp_path / "outside", report())
    root = tmp_path / "target"
    folder = root / "wan-lab"
    folder.mkdir(parents=True)
    reader = distribution.Reports(root)
    (folder / "20261213-123456-00000001").symlink_to(source.parent, target_is_directory=True)
    session = folder / "20261213-123456-00000002"
    session.mkdir()
    (session / "plan.json").write_bytes(source.read_bytes())
    link = session / "report.json"
    link.symlink_to(source)
    assert reader.latest() is None
    link.unlink()
    os.link(source, link)
    assert reader.latest() is None
    link.unlink()
    os.mkfifo(link)
    assert reader.latest() is None
    link.unlink()
    link.write_bytes(source.read_bytes() + b" " * distribution._MAX_BYTES)
    assert reader.latest() is None
    alias = tmp_path / "alias"
    alias.symlink_to(source.parents[2], target_is_directory=True)
    assert distribution.Reports(alias).latest() is None


def test_unchanged_and_invalid_files_are_not_reparsed(tmp_path, monkeypatch):
    older = write(tmp_path, report())
    newer = write(tmp_path, report(), 2)
    newer.write_text("{")
    reader = distribution.Reports(tmp_path)
    reads = []
    original = distribution._read

    def track(stream, info):
        reads.append(info.st_ino)
        return original(stream, info)

    monkeypatch.setattr(distribution, "_read", track)
    a = reader.latest()
    assert a["measured_at"] == older.stat().st_mtime and reader.latest() == a
    assert len(reads) == 2
    update = report()
    update["training"]["parity"]["exact"] = False
    write(tmp_path, update, 2)
    assert reader.latest()["parity"] is False and len(reads) == 3
    newer.unlink()
    assert reader.latest() == a
    older.unlink()
    assert reader.latest() is None


def test_limit_session_reads_to_recent_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(distribution, "_MAX_SESSIONS", 2)
    write(tmp_path, report())
    for i in (2, 3):
        write(tmp_path, {}, i)
    assert distribution.Reports(tmp_path).latest() is None
