"""Private invitations, role defaults and private destination validation."""
import base64

import pytest

from examples.product import swarm


def test_invitation_roundtrip():
    values = ("100.64.0.7", 8790, "bd" * 24)
    code = swarm.invitation(*values)
    assert not any(value in code for value in (values[0], values[2], "/", "="))
    assert swarm.decode(code) == values


@pytest.mark.parametrize("bad", ["", "nexo1." + "@" * 40, "nexo1." + "A" * 40,
                                 "nexo1.ABC", "nexo1." + "A" * 39 + "/", "https://example.org"])
def test_invalid_invitation(bad):
    with pytest.raises(ValueError, match="inválido"):
        swarm.decode(bad)


@pytest.mark.parametrize("ip,port", [(bytes([127, 0, 0, 1]), 8790), (bytes([100, 64, 0, 1]), 80)])
def test_untrusted_destination(ip, port):
    raw = ip + port.to_bytes(2, "big") + bytes(24)
    with pytest.raises(ValueError):
        swarm.decode("nexo1." + base64.urlsafe_b64encode(raw).decode("ascii"))


def test_role_flags():
    host = swarm.arguments(["host", "--min-peers", "2", "--max-layers", "15"])
    assert (host.min_peers, host.max_layers, host.steps) == (2, 15, 20)
    join = swarm.arguments(["join", "--no-seed"])
    assert join.no_seed
    demo = swarm.arguments(["demo"])
    assert (demo.steps, demo.min_peers) == (4, 2)
    with pytest.raises(SystemExit):
        swarm.arguments(["join", "private-code"])


def test_default_dynamic_and_stage_limits():
    args = swarm.arguments(["host"])
    assert (args.policy, args.min_stages, args.max_stages) == ("dynamic", 2, 9)
    assert swarm.arguments(["demo", "--workers", "3"]).min_peers == 3
    for flags in [["--max-stages", "10"], ["--min-stages", "4", "--max-stages", "3"],
                  ["--policy", "rotate", "--min-stages", "4"]]:
        with pytest.raises(SystemExit):
            swarm.arguments(["host", *flags])
