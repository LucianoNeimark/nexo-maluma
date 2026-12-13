"""Adaptador del piloto para proyectos con el contrato de tienda/support.py."""
import ast
from difflib import unified_diff
from hashlib import sha256
import os
from pathlib import Path
import re
import stat
import sys
import warnings

_SAMPLE = Path(__file__).absolute().parent / "tienda"
_SHA = "b1ca426e97e711211b12c733a96fed0321d454def759ccdfd1d3cab2adcc46f5"
_LIMIT = 48 * 1024
_SIGNATURE = "async def classify(text: str, client: AsyncOpenAI) -> dict[str, str]:\n"
_RETURN = "    return await _provider(text, client)\n"
_ERROR = "Elegí una carpeta con un support.py compatible con el ejemplo de Tienda Sur."
_MODEL = re.compile(r"(?:gpt-(?:4o?|5)(?:\.\d)?|o[134])(?:-mini|-nano)?(?:-\d{4}-\d{2}-\d{2})?")
_RUN = re.compile(r"[0-9a-f]{1,64}")


def _read(folder: Path) -> str:
    """Read only the chosen regular file, with no recursive repository scan."""
    parts = folder.absolute().parts
    # macOS puts temporary folders under these system aliases.
    if sys.platform == "darwin" and parts[1:2] in (("var",), ("tmp",)):
        parts = ("/", "private", *parts[1:])
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open("/", flags)
    try:
        for name in parts[1:]:
            child = os.open(name, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open("support.py", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > _LIMIT:
                raise ValueError(_ERROR)
            data = source.read(_LIMIT + 1)
            if len(data) > _LIMIT or b"\r" in data:
                raise ValueError(_ERROR)
            return data.decode("utf-8")
    finally:
        os.close(directory)


def _hook(run_id: str, port: int, prefix: str = "") -> str:
    if (not isinstance(run_id, str) or not _RUN.fullmatch(run_id)
            or prefix not in ("", "/empresas", "/red") or type(port) is not int or not 1 <= port <= 65535):
        raise ValueError("Versión o puerto inválido.")
    return f'''    # Nexo local {run_id} {port}{prefix}
    import os
    if os.getenv("NEXO_LOCAL") == "1" and isinstance(text, str) and 0 < len(text) <= 300:
        import asyncio
        import http.client
        import json

        def predict():
            connection = http.client.HTTPConnection("127.0.0.1", {port}, timeout=1.5)
            try:
                body = json.dumps({{"id": "{run_id}", "text": text}})
                connection.request("POST", "{prefix}/api/predict", body, {{
                    "Content-Type": "application/json", "X-Nexo": "1",
                }})
                response = connection.getresponse()
                if response.status != 200:
                    return None
                raw = response.read(4097)
                if len(raw) > 4096:
                    return None
                result = json.loads(raw)
                if isinstance(result, dict) and result.get("id") == "{run_id}":
                    label = result.get("label")
                    score = result.get("confidence")
                    if (label in ("envios", "cuenta", "pagos", "devoluciones")
                            and type(score) in (int, float) and 0.9 <= score <= 1):
                        return label
            finally:
                connection.close()

        try:
            local = await asyncio.wait_for(asyncio.to_thread(predict), timeout=1.5)
            if local is not None:
                return {{"label": local}}
        except (OSError, ValueError, RecursionError, http.client.HTTPException):
            pass
'''


def _original(source: str) -> tuple[str, str]:
    """Recognize only an exact prior patch. Other edits are never stripped."""
    marker = re.search(r"^    # Nexo local ([a-f0-9]{1,64}) ([0-9]{1,5})(/(?:empresas|red))?$", source, re.M)
    hook = _hook(marker[1], int(marker[2]), marker[3] or "") if marker else ""
    anchor = _SIGNATURE + hook + _RETURN
    if source.count(anchor) != 1:
        raise ValueError(_ERROR)
    return source.replace(anchor, _SIGNATURE + _RETURN), hook


def _inspect(folder: Path) -> tuple[dict, str, int]:
    try:
        original, old = _original(_read(folder))
        sample, _ = _original(_read(_SAMPLE))
        if sha256(sample.encode()).hexdigest() != _SHA:
            raise ValueError(_ERROR)
        # Exact AST contract, allowing a different supported literal model,
        # whitespace and comments. Never import or evaluate repository code.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(original)
            template = ast.parse(sample)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and ast.unparse(n.func) == "client.chat.completions.create"]
        if len(calls) != 1:
            raise ValueError(_ERROR)
        call = calls[0]
        values = [k.value for k in call.keywords if k.arg == "model"]
        if len(values) != 1 or not isinstance(values[0], ast.Constant):
            raise ValueError(_ERROR)
        model = values[0].value
        if not isinstance(model, str) or not _MODEL.fullmatch(model):
            raise ValueError(_ERROR)
        values[0].value = "gpt-4o-mini"
        if ast.dump(tree) != ast.dump(template):
            raise ValueError(_ERROR)
    except (OSError, ValueError, SyntaxError, RecursionError, OverflowError):
        raise ValueError(_ERROR) from None
    name = folder.absolute().name
    if folder.absolute() in (_SAMPLE, _SAMPLE.parents[1] / "examples/product/sample"):
        name = "Tienda Sur"
    elif (not re.fullmatch(r"[\w .-]{1,48}", name)
          or re.search(r"sk-|github_pat_|gh[pousr]_|AKIA|[a-z0-9]{32}", name, re.I)):
        name = "Proyecto local"
    digest = sha256(original.encode()).hexdigest()
    return dict(name=name, file="support.py", line=call.lineno + old.count("\n"),
                provider="openai", model=model, revision=digest[:12], sha256=digest), old, original.partition(_SIGNATURE + _RETURN)[0].count("\n")


def inspect_repo(folder: Path) -> dict:
    """Return only metadata about the compatible provider call."""
    return _inspect(folder)[0]


def make_patch(folder: Path, repo: dict, run_id: str, port: int, prefix: str = "") -> str:
    """A reversible local opt-in. No repository content is copied into the diff."""
    current, old, offset = _inspect(folder)
    if current["sha256"] != repo.get("sha256"):
        raise ValueError("El archivo cambió desde el análisis. Revisá el proyecto.")
    new = _hook(run_id, port, prefix)
    before = _SIGNATURE + old + _RETURN
    after = _SIGNATURE + new + _RETURN
    # Give git apply the real hunk offset while only using known, public context.
    prefix = ["\n"] * offset
    return "".join(unified_diff(prefix + before.splitlines(True), prefix + after.splitlines(True),
                                "a/support.py", "b/support.py", n=1))
