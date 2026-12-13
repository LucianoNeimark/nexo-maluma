"""Map one verified Mac release to a stable, public download route."""

import json
import re

ORIGIN = "https://ixccvxumgquincpt.public.blob.vercel-storage.com"
ROUTE = "/descargar/mac"


def download(raw):
    """Only a size and a digest are allowed. Credentials and arbitrary URLs are invalid."""
    info = json.loads(raw)
    if not isinstance(info, dict) or set(info) != {"bytes", "sha256"}:
        raise ValueError("Invalid Mac release fields")
    size, digest = info["bytes"], info["sha256"]
    if type(size) is not int or not 0 < size <= 1_000_000_000:
        raise ValueError("Invalid Mac release size")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid Mac release digest")
    url = f"{ORIGIN}/mac/{digest}/Nexo-Mac.zip?download=1"
    rule = dict(source=ROUTE, destination=url, permanent=False)
    details = (f"<p>Nexo-Mac.zip · {size / 1_000_000:.0f} MB</p>"
               "<p>En Terminal, ejecutá <code>shasum -a 256 ~/Downloads/Nexo-Mac.zip</code> "
               "y compará el resultado con este SHA-256.</p>"
               f"<p><code>{digest}</code></p>")
    return rule, details
