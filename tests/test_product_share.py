"""Lifecycle checks using only in-memory pipes and fake child processes."""
import asyncio

import pytest

from nexo.product import share

ORIGIN = "https://short-example-27.trycloudflare.com"
BANNER = f"INF |   {ORIGIN}   |\n".encode()


class Process:
    def __init__(self, lines, stubborn=False):
        self.stdout = asyncio.StreamReader()
        self.stdout.feed_data(lines)
        self.returncode = None
        self.exited = asyncio.Event()
        self.stubborn = stubborn
        self.signals = []

    def finish(self, code):
        self.returncode = code
        self.exited.set()
        self.stdout.feed_eof()

    def terminate(self):
        self.signals.append("terminate")
        if not self.stubborn:
            self.finish(0)

    def kill(self):
        self.signals.append("kill")
        self.finish(-9)

    async def wait(self):
        await self.exited.wait()
        return self.returncode


@pytest.fixture(autouse=True)
def children(monkeypatch):
    calls = []

    async def spawn(*args, **kwargs):
        proc = Process(BANNER)
        calls.append((args, kwargs, proc))
        return proc

    monkeypatch.setattr(share.asyncio, "create_subprocess_exec", spawn)
    return calls


@pytest.mark.parametrize("value", [True, 1023, 65536, "8765", None, 1234.5])
def test_invalid_port_does_not_start_anything(children, value):
    with pytest.raises(RuntimeError):
        share.TemporaryTunnel(value)
    assert not children


def test_owner_opt_in_fixed_command_and_one_process(children, monkeypatch):
    monkeypatch.setenv("TUNNEL_TOKEN", "private")
    monkeypatch.setenv("HTTPS_PROXY", "private")

    async def run():
        tunnel = share.TemporaryTunnel(18966)
        await tunnel.close()
        assert not children
        assert await asyncio.gather(tunnel.open(), tunnel.open()) == [ORIGIN, ORIGIN]
        assert await tunnel.open() == ORIGIN
        assert len(children) == 1
        args, options, proc = children[0]
        assert args == ("cloudflared", "tunnel", "--url", "http://127.0.0.1:18966", "--no-autoupdate")
        assert options["stdin"] == asyncio.subprocess.DEVNULL
        assert options["stdout"] == asyncio.subprocess.PIPE
        assert options["stderr"] == asyncio.subprocess.STDOUT
        assert set(options["env"]) == {"HOME", "PATH"}
        assert options["cwd"] == "/" and "private" not in str(options)
        proc.stdout.feed_data(b"diagnostic\n" * 30000)
        await asyncio.sleep(0)
        assert not proc.stdout._buffer
        await asyncio.gather(tunnel.close(), tunnel.close())
        assert proc.signals == ["terminate"]
        assert proc.exited.is_set()
        assert await tunnel.open() == ORIGIN
        assert len(children) == 2
        await tunnel.close()

    asyncio.run(run())


def test_only_a_standalone_https_origin_is_accepted(monkeypatch):
    lines = ["http://slug.trycloudflare.com", ORIGIN + ".example.org", ORIGIN + "/",
             ORIGIN + ":8443", ORIGIN + "?token=private", ORIGIN + "#fragment",
             "https://a.b.trycloudflare.com", "https://user@slug.trycloudflare.com",
             "https://UPPER.trycloudflare.com", "prefix" + ORIGIN,
             "https://other_service.trycloudflare.com", "https://foo.trycloudflare.com@evil.test"]

    async def spawn(*args, **kwargs):
        return Process(("\n".join(lines) + "\n").encode() + BANNER)

    async def run():
        tunnel = share.TemporaryTunnel(1024)
        assert await tunnel.open() == ORIGIN
        await tunnel.close()

    monkeypatch.setattr(share.asyncio, "create_subprocess_exec", spawn)
    asyncio.run(run())


@pytest.mark.parametrize("failure", ["missing", "exit", "eof", "timeout", "long_line"])
def test_start_failure_is_generic_and_reaps_child(monkeypatch, failure):
    async def run():
        proc = Process(b"")

        async def spawn(*args, **kwargs):
            if failure == "missing":
                raise FileNotFoundError("private")
            if failure == "exit":
                proc.stdout.feed_data(BANNER)
                proc.finish(1)
            elif failure == "eof":
                proc.stdout.feed_eof()
            elif failure == "long_line":
                proc.stdout.feed_data(b"x" * 100000)
            return proc

        monkeypatch.setattr(share.asyncio, "create_subprocess_exec", spawn)
        monkeypatch.setattr(share, "_OPEN_TIMEOUT", .03)
        tunnel = share.TemporaryTunnel(65535)
        with pytest.raises(RuntimeError) as error:
            await tunnel.open()
        assert "private" not in str(error.value) and ORIGIN not in str(error.value)
        await tunnel.close()
        assert failure == "missing" or proc.exited.is_set()

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True])
def test_cancel_or_explicit_close_while_opening(monkeypatch, cancel):
    async def run():
        started = asyncio.Event()
        proc = Process(b"")

        async def spawn(*args, **kwargs):
            started.set()
            return proc

        monkeypatch.setattr(share.asyncio, "create_subprocess_exec", spawn)
        tunnel = share.TemporaryTunnel(18966)
        task = asyncio.create_task(tunnel.open())
        await started.wait()
        if cancel:
            task.cancel()
        else:
            await asyncio.wait_for(tunnel.close(), 1)
        with pytest.raises(asyncio.CancelledError):
            await task
        assert proc.exited.is_set()
        await tunnel.close()
        assert proc.signals == ["terminate"]

    asyncio.run(run())


def test_force_stop_even_when_close_is_cancelled(children, monkeypatch):
    monkeypatch.setattr(share, "_STOP_TIMEOUT", .02)

    async def run():
        tunnel = share.TemporaryTunnel(18966)
        await tunnel.open()
        proc = children[0][2]
        proc.stubborn = True
        closing = asyncio.create_task(tunnel.close())
        await asyncio.sleep(0)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert proc.signals == ["terminate", "kill"]
        await tunnel.close()

    asyncio.run(run())


def test_reopen_after_external_exit(children):
    async def run():
        tunnel = share.TemporaryTunnel(18966)
        await tunnel.open()
        children[0][2].finish(1)
        assert await tunnel.open() == ORIGIN
        assert len(children) == 2
        await tunnel.close()

    asyncio.run(run())
