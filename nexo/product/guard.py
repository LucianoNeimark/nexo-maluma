"""Boundary shared by source analysis, dataset upload and local evaluation."""
import re

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

BODY_LIMIT = 8192
LOCAL = re.compile(r"(localhost|127\.0\.0\.1|\[::1\])(:[0-9]{1,5})?")


def _reject(status, detail):
    return JSONResponse({"detail": detail}, status_code=status, headers={"Cache-Control": "no-store"})


def local_app() -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    guard_panel(app)
    return app


def guard_panel(app: FastAPI, *, admin_only=False):
    @app.middleware("http")
    async def protect(request: Request, call_next):
        if admin_only and not request.url.path.startswith("/api/"):
            return await call_next(request)
        host = request.headers.get("host", "").lower()
        if (not request.client or request.client.host not in {"127.0.0.1", "::1"}
                or not LOCAL.fullmatch(host)):
            return _reject(403, "El panel requiere una conexión local.")
        origin = request.headers.get("origin")
        if origin is not None and origin.lower() != f"{request.url.scheme}://{host}":
            return _reject(403, "Usá el mismo origen del panel.")
        if request.method == "POST":
            if request.headers.get("x-nexo") != "1":
                return _reject(403, "Falta X-Nexo.")
            if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                return _reject(415, "Usá application/json.")
            length = request.headers.get("content-length", "")
            if not re.fullmatch(r"[0-9]{1,5}", length) or int(length) > BODY_LIMIT:
                return _reject(413, "Dividí el pedido en bloques de hasta 8192 bytes.")
            if len(await request.body()) != int(length):
                return _reject(400, "El tamaño del pedido no coincide.")
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        # Validation errors can include the original text or a token.
        return _reject(422, "Revisá los campos y el formato del pedido.")
