"""Exercise the tracker RPC codec and peer-to-peer loopback exchange together."""
import asyncio
import json
from contextlib import ExitStack

import numpy as np
import pytest

from nexo.pipeline.transport import pack, unpack
from nexo.product import swarm_share as share
from nexo.product.swarm_pieces import PIECE_SIZE, PieceStore, manifest, seeder

HOST = "127.0.0.1"
TOKEN = "e" * 64
DATA = b"".join(bytes([i]) * PIECE_SIZE for i in range(12)) + b"end"
META = dict(run="f" * 32, attempt="0" * 32, step=0, stage=0)


class Tracker:
    def __init__(self, tmp_path, stack, names=("A", "C"), disabled=()):
        self.peers, self.operations = {}, []
        for name in names:
            store = PieceStore()
            port = 0 if name in disabled else stack.enter_context(seeder(store, HOST, TOKEN))
            self.peers[name] = share.PeerShare(store, port, TOKEN, tmp_path / name)

    def available(self):
        return dict.fromkeys(self.peers, {})

    def address(self, name):
        return HOST

    async def call(self, name, meta, arrays, timeout):
        assert timeout == 20
        self.operations.append((name, meta["op"]))
        job = unpack(pack(meta, arrays))
        output = await asyncio.to_thread(self.peers[name].execute, *job)
        return unpack(pack(*output))


def run(hub, tmp_path):
    events = []
    report = asyncio.run(share.distribute(hub, DATA, events.append))
    assert report["sha256"] == manifest(DATA)["sha256"]
    assert report["piece_count"] == 13
    summary = json.dumps([events, report])
    assert HOST not in summary and TOKEN not in summary
    for name in report["complete"]:
        assert (tmp_path / name / "adapter.safetensors").read_bytes() == DATA
    return report


@pytest.mark.parametrize("names", [("A", "C"), ("A", "C", "D")])
def test_round_robin_then_verified_direct_exchange(tmp_path, names):
    with ExitStack() as stack:
        hub = Tracker(tmp_path, stack, names)
        report = run(hub, tmp_path)
        assert report["complete"] == list(names)
        assert report["host_pieces"] == 13
        assert report["peer_pieces"] == (len(names) - 1) * 13
        assert len(hub.operations) == 4 * len(names)


@pytest.mark.parametrize("failure", ["closed", "corrupt"])
def test_peer_failure_repaired_by_host(tmp_path, monkeypatch, failure):
    def broken(*args, **kwargs):
        if failure == "closed":
            raise ConnectionError("Peer unavailable")
        return b"x" * PIECE_SIZE

    monkeypatch.setattr(share, "fetch_piece", broken)
    with ExitStack() as stack:
        hub = Tracker(tmp_path, stack)
        report = run(hub, tmp_path)
        assert report["complete"] == ["A", "C"]
        assert report["peer_pieces"] == 0 and report["host_pieces"] == 26
        assert len(hub.operations) == 10


def test_disabled_seeders_get_host_replicas(tmp_path):
    with ExitStack() as stack:
        hub = Tracker(tmp_path, stack, disabled=("A", "C"))
        report = run(hub, tmp_path)
        assert report["complete"] == ["A", "C"]
        assert report["host_pieces"] == 26 and not report["peer_pieces"]
        assert not any(op == "share_pull" for _, op in hub.operations)


@pytest.mark.parametrize("observed", [None, "192.0.2.1"])
def test_no_peer_attempt_without_a_valid_observed_route(tmp_path, observed, monkeypatch):
    monkeypatch.setattr(share, "fetch_piece", lambda *a, **k: pytest.fail("Unexpected transfer"))
    with ExitStack() as stack:
        hub = Tracker(tmp_path, stack)
        hub.address = lambda name: observed
        report = run(hub, tmp_path)
        assert report["complete"] == ["A", "C"] and report["host_pieces"] == 26


def test_seed_withdrawal_and_partial_completion(tmp_path):
    class Interrupted(Tracker):
        async def call(self, name, meta, arrays, timeout):
            if name == "C" and meta["op"] == "share_push":
                raise TimeoutError("Disconnected")
            return await super().call(name, meta, arrays, timeout)

    with ExitStack() as stack:
        report = run(Interrupted(tmp_path, stack), tmp_path)
        assert report["complete"] == ["A"] and report["host_pieces"] == 13
        assert not (tmp_path / "C" / "adapter.safetensors").exists()


def test_no_workers(tmp_path):
    with ExitStack() as stack:
        report = run(Tracker(tmp_path, stack, ()), tmp_path)
        assert report["complete"] == []
        assert not report["peer_pieces"] and not report["host_pieces"]


def test_only_pinned_requests_and_exact_immutable_pieces(tmp_path):
    store = PieceStore()
    peer = share.PeerShare(store, 0, TOKEN, tmp_path)
    init = dict(META, op="share_init", manifest=manifest(b"abc"))
    push = dict(META, op="share_push")
    finish = dict(META, op="share_finish")
    correct = {"p0": np.frombuffer(b"abc", np.uint8)}
    with pytest.raises(ValueError):
        peer.execute(push, correct)
    peer.execute(init, {})
    for bad in (init, dict(push, attempt="2" * 32), dict(push, path="bad"), dict(push, stage=2),
                dict(push, op="share_other"), dict(push, op="update")):
        with pytest.raises(ValueError):
            peer.execute(bad, correct if bad != init else {})
    for bad in ({"p0": np.zeros(3, np.uint8)}, {"p0": np.zeros((1, 3), np.uint8)},
                {"p0": np.zeros(3, np.float32)}, {"p1": correct["p0"]}, {"p00": correct["p0"]}):
        with pytest.raises(ValueError):
            peer.execute(push, bad)
    assert store.have() == []
    with pytest.raises(ValueError):
        peer.execute(finish, {})
    assert not list(tmp_path.iterdir())
    peer.execute(push, correct)
    peer.execute(finish, {})
    assert (tmp_path / "adapter.safetensors").read_bytes() == b"abc"
    with pytest.raises(ValueError):
        peer.execute(finish, {})


def test_no_replacement_or_unverified_file(tmp_path):
    target = tmp_path / "adapter.safetensors"
    target.write_bytes(b"existing")
    with ExitStack() as stack:
        hub = Tracker(tmp_path, stack, ("A",), disabled=("A",))
        hub.peers["A"].folder = tmp_path
        assert run(hub, tmp_path)["complete"] == []
    assert list(tmp_path.iterdir()) == [target] and target.read_bytes() == b"existing"


def test_invalid_routes_and_duplicate_indices_are_rejected_before_fetch(monkeypatch, tmp_path):
    peer = share.PeerShare(PieceStore(), 0, TOKEN, tmp_path)
    peer.execute(dict(META, op="share_init", manifest=manifest(DATA)), {})
    monkeypatch.setattr(share, "fetch_piece", lambda *a, **k: pytest.fail("Unexpected transfer"))
    src = dict(host=HOST, port=5555, indices=[0])
    for bad in [dict(src, host="localhost"), dict(src, port=0), dict(src, indices=[True]),
                dict(src, indices=[13]), dict(src, indices=[0, 0]), dict(src, url="bad")]:
        with pytest.raises(ValueError):
            peer.execute(dict(META, op="share_pull", sources=[src, bad]), {})
