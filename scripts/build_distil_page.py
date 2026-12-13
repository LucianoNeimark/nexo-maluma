"""Build the self-contained, offline Nexo distillation lesson for WKWebView."""

import argparse
from base64 import b64encode
from hashlib import sha256
from html import escape
from pathlib import Path
import re


WEB = Path(__file__).resolve().parents[1] / "web"
SCRIPTS = ("distil-map.js", "distil-scenario.js", "distil-student.js", "distil.js")


def _text(name: str) -> str:
    return (WEB / name).read_text(encoding="utf-8")


def _asset(name: str, mime: str) -> str:
    encoded = b64encode((WEB / name).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _inline(source: str, marker: str, replacement: str) -> str:
    if source.count(marker) != 1:
        raise ValueError(f"Se esperaba exactamente una referencia a {marker}")
    return source.replace(marker, replacement)


def render() -> str:
    """Return the complete document without writing files or fetching assets."""
    page = _text("distil.html")
    css = _inline(_text("distil.css"), "geist.woff2", _asset("geist.woff2", "font/woff2"))
    mono = _asset("geist-mono.woff2", "font/woff2")
    css += (
        f"@font-face{{font-family:GeistMono;src:url('{mono}') format('woff2');"
        "font-weight:100 900;font-display:swap}\n"
        ".font-license pre{white-space:pre-wrap;overflow-wrap:anywhere;"
        "font:12px/1.5 GeistMono,monospace;color:var(--muted)}\n"
    )
    if re.search(r"</style|@import|url\(\s*['\"]?(?!['\"]|data:)", css, re.I):
        raise ValueError("El CSS requiere recursos que no están empaquetados.")
    page = _inline(page, '<link rel="stylesheet" href="distil.css">', f"<style>{css}</style>")
    license_text = escape(_text("Geist-LICENSE.txt"), quote=False)
    page = _inline(
        page,
        "<footer>",
        '<details class="font-license"><summary>Licencia de Geist y Geist Mono</summary>'
        f'<pre lang="en">{license_text}</pre></details>\n    <footer>',
    )

    # Hash the exact UTF-8 text that the HTML parser will deliver to WebKit.
    # Only these inline scripts may run. No eval, remote code or event attributes.
    allowed = []
    for name in SCRIPTS:
        js = _text(name)
        if name == "distil-map.js":
            js = _inline(js, "distil-world.svg", _asset("distil-world.svg", "image/svg+xml"))
        if "</script" in js.lower():
            raise ValueError(f"{name} contiene un cierre de script.")
        digest = b64encode(sha256(js.encode("utf-8")).digest()).decode("ascii")
        allowed.append(f"'sha256-{digest}'")
        page = _inline(page, f'<script src="{name}"></script>', f"<script>{js}</script>")

    policy = (
        "default-src 'none'; base-uri 'none'; form-action 'none'; connect-src 'none'; "
        "object-src 'none'; frame-src 'none'; worker-src 'none'; "
        "img-src data:; font-src data:; style-src 'unsafe-inline'; "
        "script-src " + " ".join(allowed)
    )
    page = _inline(
        page,
        '<meta charset="utf-8">',
        '<meta charset="utf-8">\n  '
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">',
    )
    if re.search(r"<(?:form|iframe|link|base)\b|\b(?:src|href)\s*=\s*['\"](?!data:)", page, re.I):
        raise ValueError("La página contiene una referencia externa o un formulario.")
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", metavar="PATH", type=Path, help="Ruta del HTML sin conexión")
    target = parser.parse_args().path
    page = render()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
