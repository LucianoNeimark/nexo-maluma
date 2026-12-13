"""Fetch once, then train and run entirely offline."""
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
REVISION = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"
WEIGHTS = ROOT / ".cache" / REVISION
SHA256 = "ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153"


def ready():
    if not all((WEIGHTS / name).is_file() for name in [
        "model.safetensors", "config.json", "tokenizer_config.json", "tokenizer.json",
    ]):
        return False
    with (WEIGHTS / "model.safetensors").open("rb") as weights:
        return hashlib.file_digest(weights, "sha256").hexdigest() == SHA256


def fetch():
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, revision=REVISION, local_dir=WEIGHTS,
                      allow_patterns=["*.safetensors", "*.json", "*.txt"], token=False)
    if not ready():
        raise ValueError("Los pesos descargados no coinciden con la revisión fijada.")
    print(f"Modelo verificado en {WEIGHTS}")


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    fetch()
