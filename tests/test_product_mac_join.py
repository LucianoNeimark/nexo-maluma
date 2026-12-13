"""No sockets, Tailscale commands, real invitations or model loads."""
import json
import os
import re
from types import SimpleNamespace
import warnings

import httpx
import pytest

from examples.product import swarm
from nexo.product import cloud_node, mac_join as join


CLOUD = "nxw_" + "Q" * 43
TOKEN = "ab" * 24
PEER, OWN = "100.100.100.31", "100.100.100.32"
PRIVATE = swarm.invitation(PEER, 8790, TOKEN)


@pytest.fixture
def terminal(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(os, "environ", dict(NEXO_JOIN_CODE="ignored", NEXO_TOKEN="ignored",
                                           NEXO_VERIFY_TEAM="1"))
    monkeypatch.setattr(join, "sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True),
                                                    stdout=SimpleNamespace(isatty=lambda: True)))
    monkeypatch.setattr(swarm, "ROOT", tmp_path)

    def blocked(*args, **kwargs):
        pytest.fail("Unexpected request, model load or VPN operation")

    for module, names in ((cloud_node, ("_prepare",)), (httpx, ("Client",)),
                          (swarm, ("contribute", "ready", "tailnet_host", "calibration"))):
        for name in names:
            monkeypatch.setattr(module, name, blocked)

    def prompt(code, reply="APORTAR"):
        def read(_):
            events.append("hidden")
            return code

        def confirm(_):
            events.append("consent")
            return reply

        monkeypatch.setattr(join.getpass, "getpass", read)
        monkeypatch.setattr("builtins.input", confirm)
        return events

    return prompt


@pytest.mark.parametrize("stream", ["stdin", "stdout"])
def test_no_pipe_or_redirect(terminal, monkeypatch, stream):
    events = terminal(CLOUD)
    monkeypatch.setattr(getattr(join.sys, stream), "isatty", lambda: False)
    with pytest.raises(SystemExit, match="interactiva"):
        join.main()
    assert not events


def test_echo_fallback_never_reads(terminal, monkeypatch):
    def insecure(_):
        warnings.warn("fallback", join.getpass.GetPassWarning)
        pytest.fail("Would read an echoed code")

    monkeypatch.setattr(join.getpass, "getpass", insecure)
    with pytest.raises(SystemExit, match="ocultar"):
        join.main()


@pytest.mark.parametrize("code", [CLOUD[:-1], PRIVATE[:-1], "nexo1." + "a" * 40, "other"])
def test_invalid_before_consent(code, terminal, capsys):
    events = terminal(code)
    with pytest.raises(SystemExit) as exc:
        join.main()
    assert events == ["hidden"]
    assert code not in str(exc.value) + capsys.readouterr().out


@pytest.mark.parametrize("code", [CLOUD, PRIVATE])
@pytest.mark.parametrize("reply", ["", "sí", "no"])
def test_decline_before_model_or_network(terminal, tmp_path, code, reply):
    events = terminal(code, reply)
    with pytest.raises(SystemExit, match="Cancelado"):
        join.main()
    assert events == ["hidden", "consent"] and not list(tmp_path.iterdir())


def test_web_uses_one_hidden_code_and_standard_client(terminal, monkeypatch, capsys):
    events = terminal(" " + CLOUD + " ")

    def prepare():
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert not any(k.startswith("NEXO_") for k in os.environ)
        events.append("load")
        return None, [], []

    def send(request):
        assert str(request.url) == cloud_node.ENDPOINT
        assert request.headers["authorization"] == "Bearer " + CLOUD
        assert "x-nexo-validation" not in request.headers
        events.append(json.loads(request.content)["op"])
        return httpx.Response(200, json={"job": None, "status": "completed"})

    monkeypatch.setattr(cloud_node, "_prepare", prepare)
    monkeypatch.setattr(httpx, "Client", lambda **k: _client(transport=httpx.MockTransport(send), **k))
    assert join.main() == "completed"
    assert events == ["hidden", "consent", "load", "poll", "leave"]
    text = capsys.readouterr().out
    assert "nexo-rondas.vercel.app" in text and CLOUD not in text


_client = httpx.Client


@pytest.mark.parametrize("lost_route", [False, True])
def test_private_revalidates_vpn_and_uses_verified_peer(terminal, monkeypatch, capsys, lost_route):
    events = terminal(PRIVATE)

    def tailnet(peer=None):
        events.append("peer" if peer else "own")
        assert peer in (PEER, None)
        if lost_route and peer and events.count("peer") == 2:
            raise RuntimeError(PEER + TOKEN)
        return peer or OWN

    def contribute(own, peer, port, token, info, folder, seed):
        assert (own, peer, port, token) == (OWN, PEER, 8790, TOKEN)
        assert re.fullmatch("N-[a-f0-9]{8}", info["name"]) and seed
        assert folder.is_dir() and folder.parent == swarm.ROOT / "runs" / "swarm"
        events.append("join")

    monkeypatch.setattr(swarm, "tailnet_host", tailnet)
    monkeypatch.setattr(swarm, "ready", lambda: True)
    monkeypatch.setattr(swarm, "calibration", lambda role, layers: events.append((role, layers)) or {})
    monkeypatch.setattr(swarm, "contribute", contribute)
    if lost_route:
        with pytest.raises(SystemExit, match="Tailscale") as exc:
            join.main()
        assert not (swarm.ROOT / "runs").exists()
    else:
        join.main()
    assert events == ["hidden", "consent", "own", "peer", ("A", 24), "own", "peer"] + (
        [] if lost_route else ["join"])
    text = capsys.readouterr().out + (str(exc.value) if lost_route else "")
    assert "Tailscale" in text and all(secret not in text for secret in (PRIVATE, TOKEN, PEER, OWN))


def test_never_echoes_transport_errors(terminal, monkeypatch, capsys):
    terminal(CLOUD)

    def fail(code):
        raise OSError(code)

    monkeypatch.setattr(cloud_node, "contribute", fail)
    with pytest.raises(SystemExit) as exc:
        join.main()
    assert CLOUD not in str(exc.value) + capsys.readouterr().out


def native(monkeypatch, payload):
    reader, writer = os.pipe()
    with os.fdopen(writer, "wb") as stream:
        stream.write(payload)
    with os.fdopen(reader, "r") as stream:
        monkeypatch.setattr(join.sys, "stdin", stream)
        return join.run_native()


@pytest.mark.parametrize("payload", [b"", b"nexo1.\xff\n", b"x" * 129 + b"\n",
                                     CLOUD.encode(), CLOUD.encode() + b" \n"])
def test_native_rejects_bad_frames(terminal, monkeypatch, capsys, payload):
    assert native(monkeypatch, payload) != 0
    assert CLOUD not in capsys.readouterr().out


def test_native_refuses_regular_file(terminal, monkeypatch):
    with open(__file__) as stream:
        monkeypatch.setattr(join.sys, "stdin", stream)
        assert join.run_native() != 0


@pytest.mark.parametrize("status", ["completed", "timeout", "stopped"])
def test_native_cloud_without_other_prompts(terminal, monkeypatch, capsys, status):
    calls = []
    events = terminal("never")
    monkeypatch.setattr(cloud_node, "contribute", lambda code: calls.append(code) or status)
    assert (native(monkeypatch, (CLOUD + "\n").encode()) == 0) == (status == "completed")
    assert calls == [CLOUD] and not events
    assert CLOUD not in capsys.readouterr().out


@pytest.mark.parametrize("complete", [True, False])
def test_native_writes_only_to_session_cwd(terminal, monkeypatch, tmp_path, complete):
    events = terminal("never")
    session = tmp_path / "session"
    session.mkdir()
    monkeypatch.chdir(session)
    monkeypatch.setenv("NEXO_SWARM_RUNS", str(tmp_path / "elsewhere"))
    monkeypatch.setattr(swarm, "tailnet_host", lambda peer=None: peer or OWN)
    monkeypatch.setattr(swarm, "ready", lambda: True)
    monkeypatch.setattr(swarm, "calibration", lambda *args: {})

    def contribute(own, peer, port, token, info, folder, seed):
        assert folder == session.resolve()
        if complete:
            (folder / "adapter.safetensors").touch()

    monkeypatch.setattr(swarm, "contribute", contribute)
    assert (native(monkeypatch, (PRIVATE + "\n").encode()) == 0) == complete
    assert not events and list(tmp_path.iterdir()) == [session]


def test_command_session_override_keeps_inputs_in_kit(terminal, monkeypatch, tmp_path):
    base = tmp_path / "writable" / "runs"
    monkeypatch.setenv("NEXO_SWARM_RUNS", str(base))
    first, second = swarm.session_folder(), swarm.session_folder()
    assert first != second and first.parent == second.parent == base
    assert first.stat().st_mode & 0o777 == 0o700
    assert swarm.ROOT == tmp_path and not (tmp_path / "runs").exists()
