"""Mount the local pilot beside the regular panel, on the same MLX queue."""
from pathlib import Path
from .plataforma import Platform, apps


def install(admin, engine, runs, port):
    folder = Path(__file__).resolve().parents[1] / "examples/product/sample"
    session = Platform(folder, Path(runs) / "empresas", port, "", shared=engine,
                       lock=admin.state.training_lock)
    pilot, _ = apps(session)
    admin.mount("/empresas", pilot)
    return session
