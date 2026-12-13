"""Measure, place and train the built-in Qwen 0.5B task on one to three Macs."""
import argparse
import asyncio
import getpass
import ipaddress
import json
import multiprocessing
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time

import httpx
import uvicorn
from fastapi import FastAPI

from nexo.pipeline.transport import MIME
from nexo.product.wan_lab import LabHub, Participant, coordinate, finish
from nexo.weights import ROOT, ready

DEFAULT_PORT = 8778
TAILNET = ipaddress.ip_network("100.64.0.0/10")


def log(text):
    print(text, flush=True)


def tailnet_host(peer=None):
    """Restrict live mode to the current tailnet. Fail closed before asking for a key."""
    exe = shutil.which("tailscale") or "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
    status = json.loads(subprocess.check_output([exe, "status", "--json"], timeout=8,
                                                stderr=subprocess.DEVNULL))
    me = status["Self"]
    if status.get("BackendState") != "Running" or not me.get("Online"):
        raise RuntimeError("Tailscale must be connected")
    own = me.get("TailscaleIPs", [])
    if peer is None:
        for addr in own:
            if ipaddress.ip_address(addr) in TAILNET:
                return addr
        raise RuntimeError("No Tailscale IPv4 on this Mac")
    if (ipaddress.IPv4Address(peer) not in TAILNET or peer in own
            or not any(n.get("Online") and peer in n.get("TailscaleIPs", [])
                       for n in (status.get("Peer") or {}).values())):
        raise RuntimeError("B is not an online peer in your Tailscale network")
    route = subprocess.check_output(["/sbin/route", "-n", "get", peer], timeout=5,
                                    text=True, stderr=subprocess.DEVNULL)
    if not re.search(r"(?m)^\s*interface:\s*utun\d+\s*$", route):
        raise RuntimeError("B is not routed through a VPN interface")
    return peer


def key():
    if not sys.stdin.isatty():
        raise RuntimeError("Enter the temporary key in an interactive terminal")
    token = getpass.getpass("Shared session key (hidden): ")
    if not re.fullmatch(r"[!-~]{24,256}", token):
        raise ValueError("Use a temporary ASCII key of 24 to 256 characters without spaces")
    return token


def calibration(name, layers):
    # A child releases MLX allocations before any training client starts.
    code = ("import json,sys; from nexo.product.wan_calibrate import calibrate; "
            "print(json.dumps(calibrate(sys.argv[1], int(sys.argv[2]))))")
    log(f"Calibrating {name} · {layers} layers · no weight updates")
    info = json.loads(subprocess.check_output(
        [sys.executable, "-B", "-c", code, name, str(layers)], cwd=ROOT, timeout=120))
    log(f"{name} · {info['ram_mib']/1024:.0f} GiB · peak {info['peak_mib']:.0f} MiB · "
        f"forward {info['forward_ms']:.2f} / backward {info['backward_ms']:.2f} ms per layer")
    return info


def worker(host, port, token, info, folder):
    from scripts.split_worker import serve

    handler = Participant(info, folder)
    headers = {"Authorization": f"Bearer {token}", "Content-Type": MIME, "Accept-Encoding": "identity"}
    with httpx.Client(base_url=f"http://{host}:{port}", headers=headers, timeout=25,
                      trust_env=False, follow_redirects=False) as client:
        try:
            serve(client, info["name"], handler)
        except (OSError, httpx.HTTPError):
            if not handler.finished:
                raise RuntimeError("Connection interrupted. Check the key, VPN and coordinator.") from None
    log(f"{info['name']} · session finished. Check the report on B.")


async def wait_for_workers(hub, children, serving, timeout):
    deadline = time.monotonic() + timeout
    while not set(hub.workers) <= hub.nodes().keys():
        if serving.done() or any(not child.is_alive() for child in children):
            raise RuntimeError("The server or a local worker stopped")
        if time.monotonic() >= deadline:
            missing = set(hub.workers) - hub.nodes().keys()
            raise RuntimeError(f"Missing workers: {', '.join(sorted(missing))}")
        await asyncio.sleep(.1)


def describe(report, path):
    train = report["training"]
    if train:
        log(f"{train['mode']} · {train['steps']} steps · checkpoint verified · "
            f"{train['tokens_s']:.1f} tokens/s · {train['remote_bytes']/1e6:.2f} MB HTTP")
        if train["eval"]:
            log(f"Validation {train['eval']['correct']}/{train['eval']['total']}")
        if bench := train.get("benchmark"):
            log(f"Same nodes and cuts · {bench['standard_calls']} → {bench['bundled_calls']} remote calls")
            log(f"Training + checkpoints · standard {bench['standard_s']:.3f} s · "
                f"bundled {bench['bundled_s']:.3f} s · ratio {bench['speedup']:.2f}×")
            log(f"Protocol parity {'EXACT' if bench['parity']['exact'] else 'DIFFERENT'} · "
                f"max absolute errors {bench['parity']['max_abs']}")
        parity = train["parity"]
        if parity is not None:
            log(f"Reference parity {'EXACT' if parity['exact'] else 'DIFFERENT'} · "
                f"max absolute errors {parity['max_abs']}")
        else:
            log("One stage selected. No distributed parity claim." if len(train["stages"]) == 1
                else "Single-Mac reference was not run.")
    log(f"Report: {path}")


async def host_session(args, directory, local, address, token):
    demo = args.command == "demo"
    hub = LabHub(token, args.workers.split(","), args.rtt_ms)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/pipeline", hub.app)
    children = []
    with socket.socket() as sock:
        sock.bind((address, 0 if demo else args.port))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error",
                                proxy_headers=False, timeout_graceful_shutdown=4))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(12):
                while not server.started:
                    if serving.done():
                        raise RuntimeError("Listener failed to start")
                    await asyncio.sleep(.02)
            if demo:
                log("LOOPBACK · one physical Mac, two HTTP workers · one shared calibration")
                for name in hub.workers:
                    child = multiprocessing.get_context("spawn").Process(
                        target=worker, args=(address, port, token, dict(local, name=name, coordinator=False),
                                             directory / f"replica-{name}"))
                    child.start()
                    children.append(child)
            else:
                for name in hub.workers:
                    log(f"On {name}: .venv/bin/python -m examples.product.lab join {name} {address} --port {port}")
            await wait_for_workers(hub, children, serving, args.wait)
            report = await coordinate(hub, local, directory, demo=demo, steps=args.steps,
                                      use_all=not args.auto, compare=args.compare,
                                      transport=args.transport, benchmark=args.benchmark,
                                      samples=args.samples, profile_only=args.profile_only, progress=log)
            report["unconfirmed_finish"] = await finish(hub)
            path = directory / "report.json"
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            describe(report, path)
            if report["unconfirmed_finish"]:
                log("A worker did not acknowledge the end. Inspect the report.")
            return report
        finally:
            server.should_exit = True
            try:
                await serving
            finally:
                for child in children:
                    await asyncio.to_thread(child.join, 3)
                    if child.is_alive():
                        child.terminate()
                        await asyncio.to_thread(child.join, 3)
                    if child.is_alive():
                        child.kill()
                        child.join()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode in ("demo", "host", "join"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("--max-layers", type=int, default=24, choices=range(1, 25), metavar="1..24")
        if mode != "demo":
            cmd.add_argument("--port", type=int, default=DEFAULT_PORT)
        if mode == "join":
            cmd.add_argument("name", choices=["A", "C"])
            cmd.add_argument("address", help="B's Tailscale IPv4")
            continue
        cmd.add_argument("--steps", type=int, default=2, choices=range(1, 21), metavar="1..20")
        cmd.add_argument("--samples", type=int, default=5, choices=range(1, 21), metavar="1..20")
        cmd.add_argument("--transport", choices=["auto", "standard", "bundled"], default="auto",
                         help="Choose per-run RPC scheduling from measured time estimates")
        cmd.add_argument("--benchmark", action="store_true",
                         help="Train twice on identical nodes and cuts to compare RPC schedules")
        cmd.add_argument("--auto", action="store_true", help="Allow unused nodes, including B alone")
        cmd.add_argument("--profile-only", action="store_true", help="Calibrate and plan without fitting")
        cmd.add_argument("--compare", action=argparse.BooleanOptionalAction, default=mode == "demo")
        if mode == "demo":
            cmd.add_argument("--rtt-ms", type=int, default=0, choices=range(501), metavar="0..500",
                             help="Emulate added RTT on the link to C only")
            cmd.set_defaults(workers="A,C", wait=45)
        else:
            cmd.add_argument("--workers", choices=["A", "A,C"], default="A,C")
            cmd.add_argument("--wait", type=int, default=240)
            cmd.set_defaults(rtt_ms=0)
    args = parser.parse_args(argv)
    if not 1 <= getattr(args, "port", DEFAULT_PORT) <= 65535 or not 1 <= getattr(args, "wait", 1) <= 3600:
        parser.error("Invalid port or wait interval")
    if args.command != "join" and args.benchmark and (args.auto or args.profile_only):
        parser.error("A benchmark requires training on every participant")
    if args.command != "join" and args.compare and args.max_layers < 24 and not args.profile_only:
        parser.error("Use --no-compare for a capped coordinator")
    return args


def main():
    args = arguments()
    os.environ.pop("NEXO_TOKEN", None)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONDONTWRITEBYTECODE="1")
    if not ready():
        raise RuntimeError("Run ./nexo.sh setup in this checkout first")
    if args.command == "demo":
        address, token = "127.0.0.1", secrets.token_urlsafe(32)
    else:
        address = tailnet_host(getattr(args, "address", None))
        token = key()
    local = calibration(getattr(args, "name", "B"), args.max_layers)
    folder = ROOT / "runs" / "wan-lab" / (time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4))
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    log(f"Session directory: {folder}")
    if args.command == "join":
        worker(tailnet_host(args.address), args.port, token, local, folder)
    else:
        result = asyncio.run(host_session(args, folder, local, address, token))
        if train := result["training"]:
            paired = (train.get("benchmark") or {}).get("parity")
            if any(check and not check["exact"] for check in (train["parity"], paired)):
                sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Stopped")
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError, ExceptionGroup) as exc:
        while isinstance(exc, ExceptionGroup):
            exc = exc.exceptions[0]
        sys.exit(f"Lab stopped: {exc}")
