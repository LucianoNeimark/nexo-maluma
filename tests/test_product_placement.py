"""CLI tests with a fake terminal and worker transport. No network, weights or MLX."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.product import placement, swarm

SESSION = ("100.64.0.9", 8791, "da" * 24)


def test_invitations_are_role_specific():
    code = placement.invitation(*SESSION)
    assert code.startswith("nexo14.") and placement.decode(code) == SESSION
    assert placement._auth(SESSION[2]) != SESSION[2]
    with pytest.raises(ValueError):
        placement.decode(swarm.invitation(*SESSION))
    with pytest.raises(ValueError):
        swarm.decode(code)
    with pytest.raises(ValueError):
        placement.decode("nexo14." + "A" * 40)


def test_roles_and_budget_flags(tmp_path):
    args = placement.arguments(["host", "--root", str(tmp_path), "--ram-mib", "12288",
                                "--disk-mib", "0", "--wait", "150"])
    assert (args.root, args.ram_mib, args.disk_mib, args.wait) == (tmp_path, 12288, 0, 150)
    assert args.port != swarm.arguments(["host"]).port
    assert placement.arguments(["join"]).root == placement.ROOT / ".cache" / "qwen14-bf16"
    with pytest.raises(SystemExit):
        placement.arguments(["join", "--disk-mib", "-1"])
    with pytest.raises(SystemExit):
        placement.arguments(["host", "--port", "80"])
    with pytest.raises(SystemExit):
        placement.arguments(["join", "unexpected"])


def test_interactive_terminal_required_before_any_probe(monkeypatch):
    monkeypatch.setattr(placement.sys.stdin, "isatty", lambda: False)
    check = Mock(side_effect=AssertionError("Unexpected network check"))
    monkeypatch.setattr(placement, "tailnet_host", check)
    with pytest.raises(RuntimeError, match="Terminal"):
        placement.main(["join"])
    check.assert_not_called()


def test_offer_prewarms_once_and_retains_caps(tmp_path, monkeypatch):
    table = object()
    builder = Mock(return_value=table)
    read = Mock(return_value=dict(ram_mib=30, disk_mib=40, cached=[]))
    monkeypatch.setattr(placement, "build_table", builder)
    monkeypatch.setattr(placement, "budget", read)
    args = placement.arguments(["join", "--root", str(tmp_path), "--ram-mib", "35",
                                "--disk-mib", "45"])
    offer = placement.prepare(args)
    builder.assert_called_once_with(tmp_path / "config.json", tmp_path / "model.safetensors.index.json")
    read.assert_called_once_with(tmp_path, ram_mib=35, disk_mib=45)
    assert offer.table is table
    assert offer.read() == read.return_value
    assert read.call_count == 2


@pytest.mark.parametrize("finished,accepted", [(False, False), (True, False), (True, True)])
def test_join_uses_tailscale_and_persists_only_local_assignment(tmp_path, monkeypatch, finished, accepted):
    code = placement.invitation(*SESSION)
    check = Mock(side_effect=lambda peer: peer)
    monkeypatch.setattr(placement, "ROOT", tmp_path)
    monkeypatch.setattr(placement, "tailnet_host", check)
    monkeypatch.setattr(placement.getpass, "getpass", lambda _: code)
    stage = dict(stage=0, start=0, end=12, disk_mib=10240, ram_mib=9000, download=[1, 2])
    offer = SimpleNamespace(finished=finished, accepted=stage if accepted else None)

    class FakeClient:
        def __init__(self, **kw):
            check.assert_called_once_with(SESSION[0])
            assert not kw["trust_env"] and not kw["follow_redirects"]
            assert kw["headers"]["Authorization"] == "Bearer " + placement._auth(SESSION[2])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(placement.httpx, "Client", FakeClient)
    monkeypatch.setattr(placement, "serve", Mock(side_effect=ConnectionError("closed")))
    if not finished:
        with pytest.raises(RuntimeError, match="interrumpió"):
            placement.join(offer)
    else:
        placement.join(offer)
    paths = list(tmp_path.rglob("*.json"))
    if not accepted:
        assert not paths
        return
    path, = paths
    assert path.name == "assignment.json" and path.stat().st_mode & 0o077 == 0
    raw = path.read_text()
    assert not any(value in raw for value in (code, SESSION[0], SESSION[2], placement._auth(SESSION[2])))
    assert json.loads(raw)["preflight_only"] and json.loads(raw)["assignment"] == stage
