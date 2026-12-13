"""Real ASGI polls and result frames, with in-process origins and CPU-only handlers."""
import asyncio

import httpx
import pytest

from nexo.pipeline.transport import MIME, identity, pack, unpack
from nexo.product import swarm_hub as swarm
from nexo.product.wan_probe import ProbeHandler

NAME = "N-1234abcd"
OTHER = "N-1234abce"
PEER = dict(name=NAME, machine="a" * 32, session="b" * 32)
LOCAL, REMOTE = "127.0.0.1", "100.64.0.8"
META = dict(run="d" * 32, attempt="e" * 32, step=1, stage=0, op="forward")
AUTH = {"Authorization": "Bearer test", "Content-Type": MIME, "X-Forwarded-For": REMOTE}


def client(hub, origin):
    transport = httpx.ASGITransport(app=hub.app, client=(origin, 5000))
    return httpx.AsyncClient(transport=transport, base_url="http://localhost", headers=AUTH)


async def post(c, peer, kind="poll", tensors=None, **extra):
    return await c.post("/v1", content=pack(dict(peer, kind=kind, **extra), tensors or {}))


async def until_ready(hub, name=NAME):
    async with asyncio.timeout(3):
        while name not in hub.available():
            await asyncio.sleep(.001)


async def worker(hub, seen, *, peer=PEER, origin=LOCAL, protocol="nexo-wan-v2", fail=None):
    profile = dict(name=peer["name"], coordinator=False, protocol=protocol, first_capacity=12,
                   capacity=12, forward_ms=2., backward_ms=4., ram_mib=1024, peak_mib=300)
    handler = ProbeHandler(None, profile)
    async with client(hub, origin) as c:
        while True:
            reply = await post(c, peer)
            if reply.status_code == 409:
                return
            if reply.status_code == 204:
                await asyncio.sleep(0)
                continue
            assert reply.status_code == 200
            job, arrays = unpack(reply.content)
            meta = job["input"]
            op = meta["op"]
            seen.append(op)
            key = dict(identity(meta), id=job["id"])
            if op == "probe":
                info, out = handler.execute(meta, arrays)
            elif fail:
                if fail != "timeout":
                    assert (await post(c, peer, fail, key=key)).status_code == 204
                return
            else:
                info, out = {"ok": True}, {}
            assert (await post(c, peer, "result", out, key=key, output=info)).status_code == 204
            if op == "finish":
                return
            await asyncio.sleep(0)


@pytest.mark.parametrize("op", ["forward", "bundle_head"])
def test_real_poll_and_one_shot_demo_hook(op):
    async def exercise():
        calls, seen = [], []

        async def stop(name):
            calls.append(name)

        hub = swarm.SwarmHub("test", demo=True, after_forward=stop)
        running = asyncio.create_task(worker(hub, seen))
        await until_ready(hub)
        profile, metrics = hub.available()[NAME]
        assert metrics["samples"] == 3 and profile["name"] == NAME
        assert hub.address(NAME) == LOCAL and hub.address(OTHER) is None
        assert seen == ["probe"] * 10
        hub.freeze()
        async with client(hub, LOCAL) as c:
            assert (await post(c, dict(PEER, name=OTHER))).status_code == 409
        for step, stage in [(0, 0), (1, 2), (1, 0), (1, 0)]:
            info, _ = await hub.call(NAME, dict(META, op=op, step=step, stage=stage), {}, timeout=1)
            assert info == {"ok": True}
        assert calls == [NAME]
        await hub.finish()
        await running
        assert seen[-1] == "finish"
        assert hub.nodes() == hub.available() == {} and hub.address(NAME) is None

    asyncio.run(asyncio.wait_for(exercise(), 6))


def test_physical_origin_identity_and_freeze(monkeypatch):
    monkeypatch.setattr(swarm, "machine_id", lambda: "c" * 32)

    async def exercise():
        async def never(_):
            pytest.fail("Demo hook invoked in a physical session")

        hub = swarm.SwarmHub("test", after_forward=never)
        async with client(hub, LOCAL) as c:
            assert (await post(c, PEER)).status_code == 403  # Spoofed forwarding header ignored.
        async with client(hub, REMOTE) as c:
            for name in ("N-ABCDEF99", "N-1", "A", "C", "test"):
                assert (await post(c, dict(PEER, name=name))).status_code == 403
            for machine in ("0" * 32, "c" * 32):
                assert (await post(c, dict(PEER, machine=machine))).status_code == 409
            running = asyncio.create_task(worker(hub, [], origin=REMOTE))
            await until_ready(hub)
            assert hub.address(NAME) == REMOTE
            assert (await post(c, dict(PEER, name=OTHER))).status_code == 409
            async with client(hub, "100.64.0.9") as changed:
                assert (await post(changed, PEER, "leave")).status_code == 409
            await hub.call(NAME, META, {}, timeout=1)
            await hub.finish()
            await running

    asyncio.run(asyncio.wait_for(exercise(), 6))


@pytest.mark.parametrize("failure", ["leave", "error", "timeout"])
def test_real_stage_failure_is_retryable_and_evicts(failure):
    async def exercise():
        hub = swarm.SwarmHub("test", demo=True)
        running = asyncio.create_task(worker(hub, [], fail=failure))
        await until_ready(hub)
        with pytest.raises(ConnectionError):
            await hub.call(NAME, META, {}, timeout=.2)
        await running
        assert not hub.available() and hub.address(NAME) is None
        async with client(hub, LOCAL) as c:
            assert (await post(c, PEER)).status_code == 409
        new = asyncio.create_task(worker(hub, [], peer=dict(PEER, session="f" * 32)))
        await until_ready(hub)
        await hub.finish()
        await new

    asyncio.run(asyncio.wait_for(exercise(), 6))


def test_old_protocol_never_reaches_planner():
    async def exercise():
        hub = swarm.SwarmHub("test", demo=True)
        await worker(hub, [], protocol="nexo-wan-v1")
        assert not hub.available() and not hub.nodes()
        await hub.finish()

    asyncio.run(asyncio.wait_for(exercise(), 4))


def test_pending_calibration_cancelled_on_finish(monkeypatch):
    async def exercise():
        started, stopped = asyncio.Event(), asyncio.Event()

        async def hold(*args, **kwargs):
            started.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        monkeypatch.setattr(swarm, "measure", hold)
        hub = swarm.SwarmHub("test", demo=True)
        running = asyncio.create_task(worker(hub, []))
        await started.wait()
        assert hub.available() == {}
        await hub.finish()
        await running
        assert stopped.is_set() and hub.nodes() == {}

    asyncio.run(asyncio.wait_for(exercise(), 3))


def test_concurrent_origin_isolation_and_stale_cleanup(monkeypatch):
    monkeypatch.setattr(swarm, "machine_id", lambda: "c" * 32)

    async def exercise():
        hub = swarm.SwarmHub("test")
        second = dict(name=OTHER, machine="d" * 32, session="e" * 32)
        other_ip = "100.64.0.9"
        a = asyncio.create_task(worker(hub, [], origin=REMOTE))
        b = asyncio.create_task(worker(hub, [], peer=second, origin=other_ip))
        await asyncio.gather(until_ready(hub), until_ready(hub, OTHER))
        assert (hub.address(NAME), hub.address(OTHER)) == (REMOTE, other_ip)
        hub._peers[OTHER].seen -= 11
        assert set(hub.available()) == {NAME} and hub.address(OTHER) is None
        await hub.finish()
        await asyncio.gather(a, b)

    asyncio.run(asyncio.wait_for(exercise(), 6))


def test_unverified_coordinator_and_wrong_secret(monkeypatch):
    monkeypatch.setattr(swarm, "machine_id", lambda: "0" * 32)

    async def exercise():
        hub = swarm.SwarmHub("test")
        async with client(hub, REMOTE) as c:
            assert (await post(c, PEER)).status_code == 409
            c.headers["Authorization"] = "Bearer wrong"
            assert (await post(c, PEER)).status_code == 401
        assert not hub.nodes() and not hub.available()

    asyncio.run(exercise())


def test_refresh_preserves_session_and_caps_old_workers():
    async def exercise():
        hub = swarm.SwarmHub("test", demo=True)
        seen = []
        running = asyncio.create_task(worker(hub, seen))
        await until_ready(hub)
        before = hub.session_id(NAME)
        assert hub.available()[NAME][0]["stage_limit"] == 3
        await hub.refresh()
        assert len(seen) == 10
        await hub.refresh(age=0)
        assert len(seen) == 17
        assert hub.session_id(NAME) == before
        assert hub.available()[NAME][1]["samples"] == 2
        await hub.finish()
        await running

    asyncio.run(exercise())
