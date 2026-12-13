"""Optional transport for an explicitly paired, separately protected listener.

Only call open() after the owner chooses to share. The caller owns encryption,
authentication and session expiry. The local dashboard must remain private.
"""
import asyncio
import re
from contextlib import suppress

_OPEN_TIMEOUT = 30
_STOP_TIMEOUT = 3
_ORIGIN = re.compile(rb"(?:^|[ \t|])(https://[a-z0-9-]{1,63}\.trycloudflare\.com)(?=[ \t|\r\n]|$)")
_ERROR = "Could not start the temporary connection."


async def _discard(stream):
    # Keep reading after initial setup so even verbose diagnostics cannot
    # backpressure the process. Never relay or persist the log stream.
    with suppress(OSError):
        while await stream.read(16384):
            pass


class TemporaryTunnel:
    def __init__(self, port: int):
        if type(port) is not int or not 1024 <= port <= 65535:
            raise RuntimeError(_ERROR)
        self._url = f"http://127.0.0.1:{port}"
        self._lock = asyncio.Lock()
        self._opening = None
        self._process = None
        self._reader = None

    async def open(self) -> str:
        async with self._lock:
            if self._opening is None or (self._opening.done() and (
                    self._process is None or self._process.returncode is not None)):
                await self._stop()
                self._opening = asyncio.create_task(self._start())
            opening = self._opening
        # Do not hold the lock while waiting for the URL. An explicit close
        # must be able to interrupt a pending connection immediately.
        return await opening

    async def _start(self):
        try:
            async with asyncio.timeout(_OPEN_TIMEOUT):
                self._process = proc = await asyncio.create_subprocess_exec(
                    "cloudflared", "tunnel", "--url", self._url, "--no-autoupdate",
                    stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT, cwd="/",
                    env={"PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
                         "HOME": "/var/empty"},
                )
                while line := await proc.stdout.readline():
                    found = _ORIGIN.search(line)
                    if found and proc.returncode is None:
                        self._reader = asyncio.create_task(_discard(proc.stdout))
                        return found[1].decode("ascii")
        except asyncio.CancelledError:
            await self._stop()
            raise
        except Exception:
            # The local OS and process diagnostics can include private paths.
            pass
        await self._stop()
        raise RuntimeError(_ERROR)

    async def _stop(self):
        proc = self._process
        if proc is None:
            return
        if self._reader is None:
            self._reader = asyncio.create_task(_discard(proc.stdout))
        try:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), _STOP_TIMEOUT)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
        except OSError:
            raise RuntimeError("Could not stop the temporary connection.") from None
        finally:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
            self._reader = None
        self._process = None

    async def _close(self):
        async with self._lock:
            if self._opening is not None:
                if not self._opening.done():
                    self._opening.cancel()
                await asyncio.gather(self._opening, return_exceptions=True)
                self._opening = None
            await self._stop()

    async def close(self):
        # Owner cancellation during shutdown must not orphan the child.
        cleanup = asyncio.create_task(self._close())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise
