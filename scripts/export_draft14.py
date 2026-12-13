"""Exportá una corrida sintética 14B verificada, sin cargar MLX ni los pesos base.

Usá --status-sha256 y --manifest-sha256 con las huellas de la corrida.
"""
import argparse
import hashlib
import json
import stat
import tempfile
import zipfile
from pathlib import Path

from nexo.drafts import shard14, train14
from nexo.drafts.weights import digest


ARCHIVE = "Adaptador 14B.zip"
FILES = (train14.CONFIG, train14.ADAPTER, train14.MANIFEST)


def _read(path, limit=64_000):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Archivo inválido para exportar ({path.name}).")
    return path.read_bytes()


def _card(manifest, tokenizer_sha256, manifest_sha256):
    return f"""# Adaptador LoRA para borradores en español

Prueba de soporte para una aplicación ficticia. Se ajustó en tres Mac con
{manifest['train']} ejemplos sintéticos durante {manifest['steps']} pasos. Se reservaron {manifest['valid']} ejemplos para validación.
La muestra es demasiado pequeña para estimar la calidad en casos reales.
El modelo puede inventar instrucciones. Revisá cada borrador antes de usarlo.

## Compatibilidad

- Modelo base BF16 `{manifest['model']}`
- Revisión `{manifest['revision']}`
- SHA-256 de `tokenizer.json` `{tokenizer_sha256}`
- Distribución de las 48 capas durante el ajuste, con índices desde cero, 0–26, 27–30 y 31–47.
- LoRA en las capas 44–47 para `self_attn.q_proj` y `self_attn.v_proj`. Rango 8,
  escala 8, 16 tensores FP32. El resto del modelo quedó congelado.

Para usarlo con MLX-LM, cargá la revisión base por separado y pasá la carpeta
extraída como `adapter_path`. Conservá juntos `adapters.safetensors` y
`adapter_config.json`. El ZIP excluye el modelo base, el tokenizador y el corpus.

## Verificación local en macOS

Desde la carpeta que contiene el ZIP y su archivo de control, ejecutá en Terminal
con una carpeta de extracción nueva. Continuá solo si todas las comprobaciones dan OK.

```sh
umask 077
shasum -a 256 -c '{ARCHIVE}.sha256' &&
  mkdir adaptador14 &&
  unzip -q '{ARCHIVE}' -d adaptador14 &&
  (cd adaptador14 && shasum -a 256 -c SHA256SUMS)
```

Compará también el resultado de `shasum -a 256 tokenizer.json` en la carpeta
del modelo base con la huella indicada arriba. Las sumas detectan cambios.
Para confirmar el origen, cotejá el SHA-256 del ZIP con una referencia independiente.

Con Nexo instalado, desde el directorio que contiene `adaptador14`, podés
comprobar el manifiesto y los dos archivos de MLX sin cargar el modelo.

```python
from nexo.drafts.train14 import verify_checkpoint
verify_checkpoint("adaptador14", "{manifest_sha256}")
```
""".encode("utf-8")


def export(run, destination, *, status_sha256, manifest_sha256):
    if run.is_symlink() or destination.is_symlink():
        raise ValueError("No se admiten enlaces simbólicos.")
    control_path = run / "control-final.json"
    control = json.loads(_read(control_path)) if control_path.exists() or control_path.is_symlink() else None
    raw = _read(run / "status.json")
    if (hashlib.sha256(raw).hexdigest() != status_sha256
            or (control is not None and (control.get("status_sha256") != status_sha256
                                         or control.get("checkpoint_verified") is not True))):
        raise ValueError("El control final no confirma la corrida fijada.")
    status = json.loads(raw)
    folder = run / "adapter"
    manifest = train14.verify_checkpoint(folder, manifest_sha256)
    if (status["status"] != "completed" or status["mode"] != "physical_macs"
            or status["metrics"]["manifest_sha256"] != manifest_sha256
            or status["metrics"]["adapter_sha256"] != manifest["adapter_sha256"]
            or status["step"] != status["steps"] or status["steps"] != manifest["steps"]
            or status["cuts"] != list(shard14.CUTS) or len(status["clients"]) != 2
            or (control is not None and (control["adapter"] != manifest["adapter_sha256"]
                                         or control["steps"] != manifest["steps"] or control["clients"] != 2))):
        raise ValueError("La corrida no corresponde al adaptador fijado.")
    tokenizer = shard14.WEIGHTS / "tokenizer.json"
    if tokenizer.parent.is_symlink() or digest(tokenizer) != status["tokenizer_sha256"]:
        raise ValueError("Tokenizador de Qwen 14B incorrecto.")

    files = {name: _read(folder / name, 8 << 20) for name in FILES}
    files["README.md"] = _card(manifest, status["tokenizer_sha256"], manifest_sha256)
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
    ).encode("ascii")
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        archive = Path(tmp) / ARCHIVE
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED) as out:
            for name, data in files.items():
                entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = (stat.S_IFREG | 0o600) << 16
                out.writestr(entry, data)

        extracted = Path(tmp) / "check"
        with zipfile.ZipFile(archive) as check:
            if check.namelist() != list(files):
                raise ValueError("Contenido inesperado en el ZIP.")
            check.extractall(extracted)
        train14.verify_checkpoint(extracted, manifest_sha256)
        if any((extracted / name).read_bytes() != data for name, data in files.items()):
            raise ValueError("La extracción del ZIP modificó los archivos.")
        checksum = archive.with_suffix(".zip.sha256")
        checksum.write_bytes(f"{digest(archive)}  {ARCHIVE}\n".encode("ascii"))
        for path in (archive, checksum):
            path.chmod(0o600)
            target = destination / path.name
            if target.is_symlink() or (target.exists() and digest(target) != digest(path)):
                raise FileExistsError(f"Ya existe una versión diferente de {path.name}.")
        for path in (archive, checksum):
            path.replace(destination / path.name)
    return destination / ARCHIVE


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corrida", type=Path)
    parser.add_argument("destino", type=Path)
    parser.add_argument("--status-sha256", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    opts = parser.parse_args()
    result = export(opts.corrida, opts.destino, status_sha256=opts.status_sha256,
                    manifest_sha256=opts.manifest_sha256)
    print(f"{digest(result)}  {result}")
