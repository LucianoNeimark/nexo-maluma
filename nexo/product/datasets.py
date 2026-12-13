"""Prepare a complete, versioned support task before making it visible to workers."""

import hashlib
import json
import re
import secrets
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from nexo.weights import ROOT

LABELS = ["envios", "pagos", "devoluciones", "cuenta"]
SPLITS = ("train", "eval", "test")
MAX_ROWS = 10_000
try:
    from nexo.tasks import LIMITS as COORDINATOR_LIMITS
except ModuleNotFoundError as exc:
    if exc.name != "nexo.tasks":
        raise
    COORDINATOR_LIMITS = {}  # Standalone v1 has no checkpoint manifest.

_ID = re.compile(r"[a-f0-9]{32}")
_SCHEMA = dict(schema="nexo.task.v1", kind="support_classification", labels=LABELS)

# These examples never enter train or eval. Each row is a separate support request.
_TEST = {
    "envios": [
        "El mapa del repartidor se quedó quieto hace horas, ¿llega hoy?",
        "Necesito retirar la caja en una sucursal porque viajo mañana.",
        "¿Puedo autorizar a mi hermana a recibir la encomienda?",
        "El seguimiento avisa que falta el código postal del destino.",
        "¿Qué días llega el correo a las zonas rurales?",
        "El paquete quedó en aduana, ¿quién lo libera?",
        "Mi compra llegó a otra ciudad, ¿pueden redirigirla?",
        "No abre el casillero donde me dejaron el pedido.",
        "¿Me mandan los dos libros juntos o cada uno por separado?",
        "El mensajero no esperó a que bajara del departamento.",
    ],
    "pagos": [
        "Me rechazaron el débito aunque el banco ya liberó el saldo.",
        "¿Se puede dividir el importe entre dos medios de pago?",
        "Necesito la factura a nombre de mi cooperativa.",
        "Me siguen descontando cuotas de un producto ya saldado.",
        "Aparece un recargo al pasar de contado a cuotas, ¿de cuánto es?",
        "¿Cuánto dura la reserva del saldo de mi tarjeta?",
        "Quise abonar por transferencia y no encuentro el comprobante.",
        "El débito automático quedó pendiente desde ayer.",
        "Puse un cupón pero me cobraron el precio completo.",
        "¿Qué cotización aplican si pago en moneda extranjera?",
    ],
    "devoluciones": [
        "El talle que pedí me queda grande, quiero el siguiente más chico.",
        "Abrí el paquete y falta una pieza, ¿me cambian el juego entero?",
        "¿Aceptan devoluciones con la caja original dañada?",
        "Cerré el reclamo por error y sigo esperando el reembolso.",
        "Quiero cancelar antes de que el vendedor prepare el paquete.",
        "La batería dejó de funcionar al segundo día, necesito la garantía.",
        "Mandé de vuelta el bolso y me reintegraron solo una parte.",
        "La etiqueta de devolución venció, ¿cómo saco otra?",
        "El color no coincide con la foto, prefiero que me devuelvan la plata.",
        "¿Puedo entregar el cambio en otra sucursal?",
    ],
    "cuenta": [
        "Cambié de celular y el segundo factor sigue en el anterior.",
        "Me figura una sesión en un dispositivo que no reconozco.",
        "¿Dónde modifico la dirección principal de mi perfil?",
        "Necesito quitar el acceso de un empleado que ya no trabaja acá.",
        "El formulario de registro me devuelve a la pantalla inicial.",
        "¿Cómo desactivo las notificaciones de mi usuario?",
        "La app no me deja reemplazar la foto de perfil.",
        "Quiero cerrar mi cuenta pero no recuerdo cómo entrar.",
        "Desde que cambié mi correo no me llega el código para iniciar sesión.",
        "Mi perfil comercial quedó bloqueado luego de verificar mi identidad.",
    ],
}

# Conservative preflight, not a guarantee of anonymisation. Never echo a rejected value.
_SENSITIVE = re.compile(
    r"@|https?://|www\.|-----BEGIN|\b(?:sk[-_]|gh[pousr]_|github_pat_|xox[baprs]-|"
    r"AKIA|ASIA|AIza|hf_|eyJ)[\w.\-]{5,}|\bbearer\s+\S+|"
    r"\b(?:api[-_ ]?key|secret|[\w-]*token|password|passphrase|contraseña|clave|pin|cvv)"
    r"\s*(?:[:=]|\bes\b(?!\s+incorrecta\b))\s*\S+|\b(?=[\w-]{32,}\b)[a-z_-]*\d[\w-]*|"
    r"(?:\d[ .()\-/]*){7}|\b(?:dni|cuil|cuit|cbu|teléfono|tel|celular)\D{0,8}\d|"
    r"\b(?:mi nombre es|me llamo|nombre completo|mi domicilio es|vivo en|nombre:)\s+\w+|"
    r"\b(?:calle|avenida|av\.|domicilio|dirección)\s*[:=]?\s*(?:[\w.]+\s+){0,5}\d",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    text = " ".join(unicodedata.normalize("NFKC", text).split())
    if not _key(text) or any(unicodedata.category(c).startswith("C") for c in text):
        raise ValueError("Texto vacío o con caracteres de control.")
    if _SENSITIVE.search(text) or re.search(r"\b[Ss]oy\s+[A-ZÁÉÍÓÚÑ]\w+\s+[A-ZÁÉÍÓÚÑ]\w+", text):
        raise ValueError("Posible dato personal o secreto. Revisá y anonimizá el lote.")
    return text


def _key(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if c.isalnum())


class Payload(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Origin(Payload):
    authorized: bool
    source: str = Field(min_length=1, max_length=100)

    @field_validator("source")
    @classmethod
    def validate_source(cls, value: str) -> str:
        return _clean(value)


class Row(Payload):
    text: str = Field(min_length=1, max_length=300)
    label: Literal["envios", "pagos", "devoluciones", "cuenta"]

    @field_validator("text", mode="before")
    @classmethod
    def normalize(cls, value):
        return _clean(value) if isinstance(value, str) else value


class Batch(Payload):
    split: Literal["train", "eval", "test"]
    rows: list[Row] = Field(min_length=1, max_length=160)


@dataclass
class Upload:
    source: str
    parts: dict = field(default_factory=lambda: {s: [] for s in SPLITS})
    seen: set = field(default_factory=set)
    updated: float = field(default_factory=time.monotonic)

    def add(self, split: str, rows: list[dict]) -> None:
        if len(self.seen) + len(rows) > MAX_ROWS:
            raise ValueError("Each task can include up to 10,000 messages.")
        limit = COORDINATOR_LIMITS.get(split + ".jsonl", MAX_ROWS)
        if len(self.parts[split]) + len(rows) > limit:
            raise ValueError(f"The coordinator allows up to {limit:,} messages in {split}.")
        keys = {_key(r["text"]) for r in rows}
        if len(keys) != len(rows) or self.seen.intersection(keys):
            raise ValueError("Remove duplicate messages from this batch and across data splits.")
        self.parts[split].extend(rows)
        self.seen.update(keys)
        self.updated = time.monotonic()

    def validate(self) -> None:
        if not all(self.parts.values()):
            raise ValueError("Provide separate examples for train, eval, and test.")
        if {r["label"] for r in self.parts["train"]} != set(LABELS):
            raise ValueError("Training data must cover all four categories.")

    def counts(self):
        return {key: len(rows) for key, rows in self.parts.items()}


def _parse(raw: bytes) -> list[dict]:
    return [Row.model_validate_json(line).model_dump() for line in raw.splitlines()]


def _publish(runs: Path, upload: Upload, source: str) -> dict:
    upload.validate()
    tasks = runs / "tasks"
    if tasks.is_symlink():
        raise ValueError("Invalid task directory.")
    tasks.mkdir(mode=0o700, parents=True, exist_ok=True)
    task_id = secrets.token_hex(16)
    digests = {}
    with TemporaryDirectory(dir=tasks, prefix=".pending-") as tmp:
        stage = Path(tmp)
        for split, rows in upload.parts.items():
            name = split + ".jsonl"
            raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
            (stage / name).write_bytes(raw)
            digests[name] = hashlib.sha256(raw).hexdigest()
        manifest = dict(_SCHEMA, task_id=task_id, sha256=digests)
        (stage / "task.json").write_text(json.dumps(manifest), encoding="utf8")
        provenance = dict(kind=source, source=upload.source, authorized=True)
        (stage / "provenance.json").write_text(json.dumps(provenance), encoding="utf8")
        stage.rename(tasks / task_id)
    return {**manifest, "counts": upload.counts(), "source": source}


def load_split(runs: Path, task_id: str, split: str) -> list[dict]:
    """Only return records after validating the complete v1 task on disk."""
    if not isinstance(task_id, str) or not _ID.fullmatch(task_id) or split not in SPLITS:
        raise ValueError("Identificador de tarea o partición no válido.")
    task = runs / "tasks" / task_id

    def read(name: str, limit: int) -> bytes:
        path = task / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
            raise ValueError("Archivo de tarea inválido.")
        return path.read_bytes()

    if task.parent.is_symlink() or task.is_symlink():
        raise ValueError("Directorio de tarea inválido.")
    try:
        manifest = json.loads(read("task.json", 8192))
        digests = {}
        data = Upload("verified")
        for name in SPLITS:
            filename = name + ".jsonl"
            raw = read(filename, MAX_ROWS * 1500)
            digests[filename] = hashlib.sha256(raw).hexdigest()
            data.add(name, _parse(raw))
        if manifest != dict(_SCHEMA, task_id=task_id, sha256=digests):
            raise ValueError
        data.validate()
        return data.parts[split]
    except (ValueError, OSError, RecursionError):
        raise ValueError("La tarea está incompleta, alterada o es incompatible.") from None


def router(runs: Path) -> APIRouter:
    routes = APIRouter()
    pending: dict[str, Upload] = {}
    lock = threading.Lock()

    def expire():
        for key, item in list(pending.items()):
            if time.monotonic() - item.updated > 1800:
                del pending[key]

    def get_upload(upload_id: str):
        expire()
        if upload_id not in pending:
            raise HTTPException(404, "This upload is missing or has expired.")
        return pending[upload_id]

    @routes.post("/tasks/demo")
    def demo(body: Payload):
        upload = Upload("nexo-synthetic-v1")
        for name in ("train", "eval"):
            upload.add(name, _parse((ROOT / "data" / (name + ".jsonl")).read_bytes()))
        upload.add("test", [Row(text=text, label=label).model_dump()
                            for label in LABELS for text in _TEST[label]])
        return _publish(runs, upload, "demo")

    @routes.post("/uploads")
    def begin(body: Origin):
        if not body.authorized:
            raise HTTPException(403, "Confirm you have permission to use this data.")
        with lock:
            expire()
            if len(pending) >= 16:
                raise HTTPException(429, "Too many uploads are pending.")
            uid = secrets.token_hex(16)
            pending[uid] = Upload(body.source)
        return {"upload_id": uid}

    @routes.post("/uploads/{upload_id}/batch")
    def append(upload_id: str, body: Batch):
        with lock:
            upload = get_upload(upload_id)
            try:
                upload.add(body.split, [r.model_dump() for r in body.rows])
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
            return {"counts": upload.counts()}

    @routes.post("/uploads/{upload_id}/finish")
    def finish(upload_id: str, body: Payload):
        with lock:
            try:
                task = _publish(runs, get_upload(upload_id), "upload")
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
            del pending[upload_id]
            return task

    return routes
