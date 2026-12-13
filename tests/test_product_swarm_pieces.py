"""Two real loopback seeders. No VPN, model, GPU, credentials or filesystem inputs."""
import hashlib
import http.client
import sys
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nexo.product.swarm_pieces import MAX_SIZE, PIECE_SIZE, PieceStore, fetch_piece, manifest, seeder

HOST = "127.0.0.1"
TOKEN = "a" * 64
DATA = b"a" * PIECE_SIZE + b"b" * PIECE_SIZE + b"end"
META = manifest(DATA)
SHA = META["sha256"]


def test_per_piece_and_whole_digest_and_immutable_manifest():
    store = PieceStore()
    assert store.have() == []
    source = manifest(DATA)
    store.configure(source)
    source["pieces"][0] = "0" * 64
    with pytest.raises(ValueError):
        store.configure(source)
    store.put(0, DATA[:PIECE_SIZE])
    store.configure(META)
    with pytest.raises(ValueError):
        store.put(0, b"t" * PIECE_SIZE)
    assert store.have() == [0]
    assert store.get(0) == DATA[:PIECE_SIZE]
    with pytest.raises(ValueError):
        store.assemble()
    invalid = PieceStore()
    invalid.configure(dict(META, sha256="f" * 64))
    for i in range(3):
        invalid.put(i, DATA[i * PIECE_SIZE:(i + 1) * PIECE_SIZE])
    with pytest.raises(ValueError, match="digest"):
        invalid.assemble()


def test_size_limits_and_full_final_piece():
    for invalid in (b"", bytearray(b"abc"), b"x" * (MAX_SIZE + 1)):
        with pytest.raises(ValueError):
            manifest(invalid)
    data = b"z" * MAX_SIZE
    meta = manifest(data)
    assert len(meta["pieces"]) == 128 and meta["sha256"] == hashlib.sha256(data).hexdigest()
    store = PieceStore()
    store.configure(meta)
    store.put(127, data[-PIECE_SIZE:])
    for invalid in (-1, True, 128, "0"):
        with pytest.raises(ValueError):
            store.put(invalid, data[:PIECE_SIZE])
    for invalid in (b"", data[:PIECE_SIZE - 1], data[:PIECE_SIZE + 1], bytearray(data[:PIECE_SIZE])):
        with pytest.raises(ValueError):
            store.put(0, invalid)


@pytest.mark.parametrize("changes", [
    {"size": True}, {"size": MAX_SIZE + 1}, {"size": 0}, {"pieces": []},
    {"pieces": ["1" * 64] * 4}, {"pieces": ["1" * 63] * 3}, {"pieces": [None] * 3},
    {"sha256": "Z" * 64}, {"path": "unused"},
])
def test_reject_bad_manifest(changes):
    with pytest.raises(ValueError):
        PieceStore().configure(dict(META, **changes))


def test_live_two_peer_exchange_out_of_order(monkeypatch):
    # A partial replica can seed its verified chunks while still receiving others.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    a, b, dest = PieceStore(), PieceStore(), PieceStore()
    with seeder(a, HOST, TOKEN) as port_a, seeder(b, HOST, TOKEN) as port_b:
        for store in (a, b, dest):
            store.configure(META)
        a.put(0, DATA[:PIECE_SIZE])
        a.put(2, DATA[-3:])
        b.put(1, DATA[PIECE_SIZE:-3])
        with pytest.raises(ConnectionError):
            fetch_piece(HOST, port_b, TOKEN, SHA, 0)
        b.put(0, fetch_piece(HOST, port_a, TOKEN, SHA, 0))
        assert b.have() == [0, 1]

        def load(pair):
            i, port = pair
            dest.put(i, fetch_piece(HOST, port, TOKEN, SHA, i))

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(load, [(2, port_a), (1, port_b), (0, port_b), (0, port_a)]))
        assert dest.assemble() == DATA
    with pytest.raises(ConnectionError):
        fetch_piece(HOST, port_a, TOKEN, SHA, 0)


def test_only_authenticated_exact_path():
    store = PieceStore()
    store.configure(META)
    store.put(0, DATA[:PIECE_SIZE])
    with seeder(store, HOST, TOKEN) as port:
        for secret, digest in [("b" * 64, SHA), (TOKEN, "1" * 64)]:
            with pytest.raises(ConnectionError):
                fetch_piece(HOST, port, secret, digest, 0)
        for path in ["/", f"//pieces/{SHA}/0", f"/pieces/{SHA}/00", f"/pieces/{SHA}/0?x"]:
            client = http.client.HTTPConnection(HOST, port, timeout=2)
            try:
                client.request("GET", path, headers={"Authorization": "Bearer " + TOKEN})
                assert client.getresponse().status == 404
            finally:
                client.close()


@pytest.mark.parametrize("bad", ["localhost", "0.0.0.0", "::1", "10.1.2.3", "192.0.2.1",
                                 "http://127.0.0.1", "127.0.0.1:8888", 2130706433])
def test_literal_private_interface_only(bad):
    with pytest.raises(ValueError):
        with seeder(PieceStore(), bad, TOKEN):
            pytest.fail("Unexpected listener")
    with pytest.raises(ValueError):
        fetch_piece(bad, 1, TOKEN, SHA, 0)


def test_cgnat_requires_active_tailnet_before_connecting(monkeypatch):
    fake = SimpleNamespace(tailnet_host=lambda peer: "100.64.0.9")
    monkeypatch.setitem(sys.modules, "examples.product.lab", fake)
    monkeypatch.setattr(http.client, "HTTPConnection", lambda *a, **kw: pytest.fail("No connection"))
    with pytest.raises(ConnectionError):
        fetch_piece("100.64.0.2", 1, TOKEN, SHA, 0)
    with pytest.raises(ConnectionError):
        with seeder(PieceStore(), "100.64.0.2", TOKEN):
            pytest.fail("No listener")


@pytest.mark.parametrize("status,headers", [
    (302, {"Location": "http://127.0.0.1/"}), (200, {"Content-Length": "65537"}),
    (200, {"Transfer-Encoding": "chunked"}), (200, {"Content-Encoding": "gzip"}),
    (200, {"Content-Length": "0"}),
])
def test_invalid_response_rejected_before_read(monkeypatch, status, headers):
    connection = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", lambda *a, **kw: connection)
    response = connection.getresponse.return_value.__enter__.return_value
    response.status = status
    response.headers = Message()
    for key, value in {"Content-Length": "1", "Content-Type": "application/octet-stream", **headers}.items():
        response.headers[key] = value
    with pytest.raises(ConnectionError):
        fetch_piece(HOST, 1234, TOKEN, SHA, 0)
    response.read.assert_not_called()
    connection.close.assert_called_once()
