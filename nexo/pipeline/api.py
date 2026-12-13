"""Local control plane for the pipeline and a separately mounted worker ASGI app."""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import tasks


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Start(Payload):
    rounds: int = Field(default=8, ge=1, le=12)
    task_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class Resume(Payload):
    checkpoint_id: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")


class Classify(Payload):
    text: str = Field(min_length=1, max_length=300, pattern=r"\S")
    threshold: float = Field(default=0.9, ge=0.25, le=1)


async def _payload(request, schema):
    headers = request.headers
    if headers.get("x-nexo") != "1":
        raise HTTPException(403, "Falta la cabecera X-Nexo.")
    origin = f"{request.url.scheme}://{request.url.netloc}"
    if headers.get("origin", origin) != origin:
        raise HTTPException(403, "Origen inválido.")
    if headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "Se requiere JSON.")
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > 8192:
            raise HTTPException(413, "Solicitud demasiado grande.")
        raw.extend(chunk)
    try:
        return schema.model_validate_json(raw)
    except ValidationError:
        raise HTTPException(422, "Parámetros inválidos.") from None


def install(admin, *, runs, token):
    from .engine import Engine
    from .transport import Hub

    lock = admin.state.training_lock
    runs = Path(runs)
    hub = Hub(token)
    engine = Engine(runs, hub)
    engine.training_lock = lock
    training = None

    async def train():
        try:
            await engine.train()  # Includes stage shutdown on success, failure or cancellation.
        finally:
            lock.release()

    async def launch(settings):
        nonlocal training
        if lock.locked():
            raise HTTPException(409, "Ya hay un entrenamiento en curso.")
        await lock.acquire()
        started = False
        try:
            if isinstance(settings, Start):
                engine.prepare(tasks.load(runs, settings.task_id), settings.rounds)
            else:
                engine.resume(settings.checkpoint_id)
            training = asyncio.create_task(train(), name="nexo-pipeline")
            started = True
        except ValueError:
            raise HTTPException(422, "Tarea o checkpoint inválido.") from None
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from None
        finally:
            if not started:
                lock.release()
        return engine.state()

    async def shutdown():
        current = training
        if current and not current.done():
            engine.stop()
            # Losing the browser connection must not interrupt process cleanup.
            await asyncio.shield(current)
        if close := getattr(engine, "close_inference", None):
            await close()

    @asynccontextmanager
    async def lifespan(_):
        try:
            yield
        finally:
            await shutdown()

    router = APIRouter(prefix="/api/pipeline", lifespan=lifespan)

    @router.get("/state")
    async def state():
        return engine.state()

    @router.post("/start")
    async def start(request: Request):
        return await launch(await _payload(request, Start))

    @router.post("/resume")
    async def resume(request: Request):
        return await launch(await _payload(request, Resume))

    @router.post("/stop")
    async def stop(request: Request):
        await _payload(request, Payload)
        await shutdown()
        return engine.state()

    @router.post("/classify")
    async def classify(request: Request):
        query = await _payload(request, Classify)
        if lock.locked():
            return dict(route="fallback", confidence=None, label=None, run=None)
        async with lock:
            return await engine.classify(query.text.strip(), query.threshold)

    admin.include_router(router)
    return hub.app
