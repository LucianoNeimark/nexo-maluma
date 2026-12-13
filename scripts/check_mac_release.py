"""Audit the staged Mac kit without executing it. Only TERCEROS.txt is created."""
import hashlib
import os
import plistlib
import re
import stat
import sys
from email.parser import BytesHeaderParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTENTS = "Nexo.app/Contents/"
LIB = CONTENTS + "Resources/lib/"
RUNTIME = LIB + "runtime"
SITE = "lib/python3.12/site-packages"
NOTICE = "TERCEROS.txt"

# The release pins both the contents and names of *all* files and directories in
# the portable interpreter, including stdlib, native extensions and licenses.
# Review a new scripts/build_runtime.sh build before updating this fingerprint.
RUNTIME_SHA = "6eb05eaa253518814bb251becced78a922d125990d5e9429c58cf07482b3ca66"
SHIM = re.compile(rb"(?m)^(\.\./(?:\.\./){1,2}bin/[\w.+-]+),sha256=[\w-]{43},[0-9]+(?=\r?$)")
REV = ".cache/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3/"
ASSETS = {
    REV + "model.safetensors": "ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153",
    REV + "config.json": "b045e57ea90b8f1b35f89f954b176a5c1faa02bd0af2c89bcec191239d66cef4",
    REV + "tokenizer.json": "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf",
    REV + "tokenizer_config.json": "f7c61e32b7a17d19bf8e7037dcb74079a833e53ea9801f24008cac68458f03b7",
    "data/train.jsonl": "e1f97e3be28de960a521d2c227bb9eb8cbf3fd30c129f8daa987d6129533cd83",
    "data/eval.jsonl": "2e1cbdea08b517fac9e8e0293207efb4b9432fd579a2a4e083ee03bf8ee2a5d1",
}
SOURCES = {
    "nexo": "__init__ model weights worker",
    "nexo/pipeline": "__init__ checkpoint encoding engine manifest model profile runtime session tasks transport",
    "nexo/product": (
        "__init__ cloud_node mac_join wan wan_bundle wan_calibrate wan_fit wan_lab wan_pipeline wan_probe "
        "swarm_dynamic swarm_hub swarm_monitor swarm_pieces swarm_plan swarm_share swarm_state swarm_train"
    ),
    "examples/product": "lab swarm",
    "scripts": "split_worker",
}
CHECKOUT = {f"{folder}/{name}.py" for folder, names in SOURCES.items() for name in names.split()}
CHECKOUT.update({"licenses/Qwen-LICENSE.txt", "licenses/Qwen-NOTICE.txt"})
EMPTY = {"scripts/__init__.py", "examples/__init__.py", "examples/product/__init__.py"}
LAUNCHERS = {"Aportar.command", "Coordinar.command"}
APP = {"Info.plist", "MacOS/Nexo", "Resources/Nexo.icns", "_CodeSignature/CodeResources"}
PRIVATE = re.compile(
    rb"(?i:/Users/|/home/|/var/folders/|/private/(?:tmp|var)/|/Volumes/|/opt/homebrew/|[a-z]:\\Users\\)|"
    rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?<![\w-])(?:nxw_|nexo1\.|nexo14\.|gh[pousr]_|github_pat_|hf_|sk-|tskey-)"
    rb"[\w-]{20,}|AKIA[A-Z0-9]{16}|(?i:bearer\s+[a-z0-9._-]{12,})|"
    rb"(?im:(?:^\s*(?:export\s+)?|[\"'])[a-z_]*(?:key|token|secret|password)[\"']?\s*[:=]\s*"
    rb"[\"'][a-z0-9_+./=-]{8,})|"
    rb"(?m:^(?:export\s+)?[A-Z_]*(?:KEY|TOKEN|SECRET|PASSWORD)=[\w+./-]{8,})"
)


class Rejected(ValueError):
    """Only emit fixed messages. Even untrusted filenames can contain secrets."""


def _require(valid, message):
    if not valid:
        raise Rejected(message)


def _tree(folder):
    """Return relative names mapped to is_directory, without following links."""
    result = {}

    def visit(parent):
        with os.scandir(parent) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                path = Path(entry.path)
                is_dir = stat.S_ISDIR(info.st_mode)
                _require(is_dir or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1),
                         "Se detectó un enlace o archivo especial.")
                result[path.relative_to(folder).as_posix()] = is_dir
                if is_dir:
                    visit(path)

    _require(stat.S_ISDIR(folder.lstat().st_mode), "Se requiere un directorio sin enlaces.")
    visit(folder)
    return result


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.digest()


def _runtime_digest(folder):
    digest = hashlib.sha256()
    for name, is_dir in sorted(_tree(folder).items()):
        digest.update((name + ("/" if is_dir else "") + "\0").encode())
        if is_dir:
            continue
        path = folder / name
        if name.endswith(".dist-info/RECORD"):
            # pip's removed CLI shims embed the build path in their shebang.
            # Normalize just their hash and size, retaining each shim name.
            data = path.read_bytes()
            _require(not PRIVATE.search(data), "Metadatos privados en el intérprete.")
            digest.update(hashlib.sha256(SHIM.sub(rb"\1", data)).digest())
        else:
            digest.update(_digest(path))
    return digest.hexdigest()


def _credits(runtime):
    lines = [
        "Nexo para Mac · Componentes de terceros", "",
        "Rutas relativas a " + LIB, "",
        "Qwen2.5-0.5B-Instruct · Alibaba Cloud · conversión de MLX Community a 4 bits",
        "Aviso y licencia en licenses/Qwen-NOTICE.txt y licenses/Qwen-LICENSE.txt.",
        "CPython 3.12.16 y sus bibliotecas · runtime/licenses/ (incluye LICENSE.cpython.txt).",
        "", "Paquetes de Python", "Rutas relativas a runtime/" + SITE + "/", "",
    ]
    for package in sorted((runtime / SITE).glob("*.dist-info")):
        with (package / "METADATA").open("rb") as stream:
            info = BytesHeaderParser().parse(stream)
        name = info["Name"]
        lines.append(f"{name} {info['Version']}")
        files = sorted(p.relative_to(package).as_posix() for p in package.rglob("*")
                       if p.is_file() and re.search("licen[sc]e|notice|copying", p.name, re.I))
        if files:
            lines.extend(f"  {package.name}/{file}" for file in files)
        else:
            _require(name in {"kernels", "sentencepiece", "tokenizers"},
                     "Falta el aviso de un paquete del intérprete.")
            lines.extend([
                f"  Apache · {package.name}/METADATA. El paquete no incluye un archivo de licencia propio.",
                "  El texto de Apache License 2.0 está en licenses/Qwen-LICENSE.txt dentro de lib.",
            ])
    return "\n".join(lines) + "\n"


def check(folder: Path):
    files = LAUNCHERS | {"LEEME.txt"} | {CONTENTS + f for f in APP}
    files.update(LIB + f for f in CHECKOUT | EMPTY | ASSETS.keys())
    dirs = {p.as_posix() for f in files for p in Path(f).parents if p != Path(".")} | {RUNTIME}
    entries = _tree(folder)
    outer = {name: is_dir for name, is_dir in entries.items()
             if not name.startswith(RUNTIME + "/") and name != NOTICE}
    _require(outer == {**dict.fromkeys(files, False), **dict.fromkeys(dirs, True)},
             "Faltan archivos o hay contenido no autorizado fuera del intérprete.")
    for name in files:
        path = folder / name
        key = name.removeprefix(LIB)
        if key in ASSETS:
            _require(_digest(path).hex() == ASSETS[key], "El modelo o los datos no coinciden.")
            continue
        data = path.read_bytes()
        _require(not PRIVATE.search(data), "Posibles credenciales o rutas locales en el kit.")
        if key in CHECKOUT:
            _require(data == (ROOT / key).read_bytes(), "El código o la licencia difiere del proyecto.")
        if key in EMPTY:
            _require(not data, "Se modificó un inicializador vacío.")
        if name in LAUNCHERS or name == CONTENTS + "MacOS/Nexo":
            _require(path.stat().st_mode & stat.S_IXUSR, "Faltan permisos de ejecución.")
        if name in LAUNCHERS:
            _require(data.startswith(b"#!/bin/bash\n") and b"\0" not in data, "Lanzador inválido.")
        if name == CONTENTS + "MacOS/Nexo":
            _require(data.startswith(b"\xcf\xfa\xed\xfe\x0c\0\0\x01"), "Se esperaba un binario arm64.")
        if name == CONTENTS + "Info.plist":
            _require(plistlib.loads(data).get("CFBundleExecutable") == "Nexo", "Bundle incorrecto.")
    runtime = folder / RUNTIME
    _require(_runtime_digest(runtime) == RUNTIME_SHA, "El intérprete no coincide con la versión revisada.")
    expected = _credits(runtime).encode()
    notice = folder / NOTICE
    if NOTICE in entries:
        _require(not entries[NOTICE] and notice.read_bytes() == expected, "Aviso de terceros incorrecto.")
    else:
        with notice.open("xb") as stream:
            stream.write(expected)


def main(argv):
    if len(argv) != 1:
        print("Uso: python3 -B scripts/check_mac_release.py Nexo-Mac", file=sys.stderr)
        return 2
    try:
        check(Path(argv[0]))
    except Rejected as error:
        print(str(error), file=sys.stderr)
        return 1
    except Exception:
        # Malformed plist, encoding and OS errors can expose file contents or paths.
        print("Error de lectura o formato en el paquete de distribución.", file=sys.stderr)
        return 1
    print("Nexo para Mac · contenido y TERCEROS.txt verificados.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
