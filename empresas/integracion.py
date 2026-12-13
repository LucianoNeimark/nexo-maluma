"""One local network session for the Nexo dashboard and existing clients."""
from pathlib import Path

from fastapi.responses import RedirectResponse


def mount_routes(admin, pilot):
    # Old bookmarks land in the same dashboard. Keep the API for downloaded
    # patches that still call /empresas/api/predict directly.
    def dashboard():
        return RedirectResponse("/#comunidad", status_code=307)

    for prefix in ("/red", "/empresas"):
        for path in (prefix, prefix + "/", prefix + "/index.html"):
            admin.add_api_route(path, dashboard, methods=["GET"], include_in_schema=False)
        admin.mount(prefix, pilot)


def install(admin, engine, runs, port):
    from .plataforma import Platform, apps
    folder = Path(__file__).resolve().parents[1] / "examples/product/sample"
    session = Platform(folder, Path(runs) / "empresas", port, "", shared=engine,
                       lock=admin.state.training_lock)
    session.prefix = "/red"
    pilot, _ = apps(session)
    mount_routes(admin, pilot)
    return session
