"""The inbox is available exclusively on the coordinator's local admin app."""
import asyncio
import os
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .weights import MODEL, REVISION, WEIGHTS
from .parallel import Trainer, physical, placement, remote_stages


class Query(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=500)
    variant: Literal["base", "lora", "split"] = "base"


class Training(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    mode: Literal["local_processes", "physical_macs", "physical_pair"]
    steps: int = Field(default=20, ge=1, le=64)


def install(admin, *, runs: Path, token: str):
    repo = Path(os.environ["NEXO_DRAFT_REPO"]).expanduser()
    ref = os.environ.get("NEXO_DRAFT_REF", "origin/master")
    brand = os.environ.get("NEXO_DRAFT_BRAND", "").strip()[:48]
    shared = admin.state.training_lock
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inbox")
    runtime = None
    share = os.environ.get("NEXO_DRAFT_SHARE_SHA256", "")
    pilot = os.environ.get("NEXO_DRAFT_PILOT_RUN")
    if pilot is not None and (not re.fullmatch(r"[a-f0-9]{32}", pilot) or share):
        raise ValueError("Para el piloto elegí un ajuste local y deshabilitá el intercambio.")
    hub = None
    if share:
        if not re.fullmatch(r"[a-f0-9]{64}", share):
            raise ValueError("Se requiere el SHA-256 del manifiesto habilitado para la VPN.")
        from nexo.pipeline.transport import Hub
        hub = Hub(token)
    trainer = Trainer(pool, hub=hub, share=share)

    @asynccontextmanager
    async def lifespan(_):
        try:
            yield
        finally:
            if trainer.task:
                await asyncio.shield(trainer.task)
            await asyncio.to_thread(pool.shutdown)

    router = APIRouter(prefix="/api/drafts", lifespan=lifespan)

    def desk():
        nonlocal runtime
        if runtime is None:
            from .service import Desk
            runtime = Desk(repo, ref, Path(runs) / "drafts", WEIGHTS, pilot=pilot)
        return runtime

    def process(query):
        runtime = desk()
        if query is None:
            return runtime.status()
        return runtime.reply(query.text, query.variant)

    async def run(query=None):
        if shared.locked():
            raise HTTPException(409, "La Mac está ocupada. Esperá a que termine la tarea en curso.")
        await shared.acquire()
        try:
            future = asyncio.get_running_loop().run_in_executor(pool, process, query)
        except BaseException:
            shared.release()
            raise
        # A tab closing must not allow another engine to start on top of MLX.
        future.add_done_callback(lambda _: shared.release())
        try:
            return await asyncio.shield(future)
        except Exception:
            raise HTTPException(503, "No se pudo preparar el borrador. Revisá la fuente y los pesos locales.") from None

    @router.get("/status")
    async def status():
        return dict(await run(), model=MODEL, revision=REVISION, brand=brand)

    @router.post("/reply")
    async def reply(query: Query):
        return await run(query)

    @router.get("/training")
    async def training():
        return dict(trainer.state, vpn_enabled=hub is not None, physical_ready=bool(hub and physical(hub)),
                    remote_stages=remote_stages(hub))

    @router.post("/train", status_code=202)
    async def train(settings: Training):
        if pilot is not None:
            raise HTTPException(403, "El piloto de borradores es de solo lectura.")
        remote = settings.mode != "local_processes"
        pair = settings.mode == "physical_pair"
        if remote and hub is None:
            raise HTTPException(403, "La fuente está habilitada solo para esta Mac.")
        expected = placement(hub) if remote else None
        if pair and len(expected) != 1:
            raise HTTPException(409, "Se requiere una sola etapa en otra Mac.")
        if remote and not pair and not physical(hub):
            raise HTTPException(409, "Se necesitan dos etapas remotas en otras Mac.")
        if shared.locked():
            raise HTTPException(409, "Ya hay una tarea en curso.")
        await shared.acquire()
        try:
            trainer.state = dict(status="preparing", mode=settings.mode, steps=settings.steps,
                                 step=0, prefix_0=0, prefix_1=0, total=0)
            trainer.task = asyncio.create_task(
                trainer.train(desk, shared, remote=remote, steps=settings.steps, pair=pair, expected=expected),
                name="nexo-draft-training")
        except BaseException:
            shared.release()
            raise
        return trainer.state

    admin.include_router(router)
    admin.mount("/bandeja", StaticFiles(directory=Path(__file__).parent / "panel", html=True))
    return hub.app if hub else None
