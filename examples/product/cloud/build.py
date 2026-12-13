"""Package the Nexo, its private team API and Swarm guides into a new directory.

The build includes a private browser connector and no access codes.
Run with python3 examples/product/cloud/build.py /path/to/new-site.
"""

import argparse
from pathlib import Path
import re

if __package__:
    from .production import prepare
else:
    from production import prepare

ROOT = Path(__file__).resolve().parents[3]
WEB = ROOT / "web"
SHARED = ("logo.svg", "geist.woff2", "geist-mono.woff2", "Geist-LICENSE.txt")
ASSETS = SHARED + (
    "index.html", "icons.svg", "Lucide-LICENSE.txt", "earth-dots.json", "earth-LICENSE.txt",
    "app.js", "board.js", "community.js", "contribute.js", "forecast.js", "globe.js", "places.js",
    "product.js", "report.js", "review.js", "strategy.js",
    "board.css", "community.css", "forecast.css", "places.css", "product.css",
    "strategy.css", "style.css", "topology.css",
)


def between(source, start, end, replacement=""):
    """Replace a bounded block, keeping the end marker. Fail on upstream drift."""
    if source.count(start) != 1:
        raise ValueError(f"Expected one occurrence of {start!r}")
    left, right = source.split(start)
    if end not in right:
        raise ValueError(f"Missing end marker {end!r}")
    return left + replacement + end + right.split(end, 1)[1]


def once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one occurrence of {before!r}")
    return source.replace(before, after)


def transform(name, source):
    if name in ("app.js", "product.js", "community.js"):
        source = once(source, "await fetch(", "await window.nexoFetch(")
    if name == "index.html":
        source = once(source, '<script type="module" src="/app.js"></script>',
                      '<link rel="stylesheet" href="/connect.css">\n'
                      '  <script type="module" src="/connect.js"></script>')
        source = once(source, "Un modelo.<br>Varias Macs.", "Entrená IA<br>en equipo.")
        source = once(source, '<div id="home-roles"></div>',
                      '<p>Nexo reparte el entrenamiento de un modelo de IA entre las computadoras del equipo.</p>'
                      '<div id="home-roles"></div>')
        source = between(source, '                <option value="github">',
                         '              <p class="muted" id="source-info">', '              </select>\n')
        source = once(source, "Nexo reads Python and TypeScript files without running them. "
                      "Your code stays on the coordinator.",
                      "Use the local panel to scan private repositories.")
    elif name == "contribute.js":
        source = once(source, '<!-- private-kit -->',
                      '<p class="split-route"><a class="pair-guide" href="/unirse/">'
                      '¿Tenés Nexo-Swarm.zip o Nexo-A.zip? Abrí la guía →</a></p>')
    elif name == "product.js":
        source = between(source, "function sourceFields() {", "const product =")
        source = once(source, '  $("#source-kind").onchange = sourceFields\n', '')
        # Never serialize a user-supplied revision, path or repository in a cloud scan.
        source = between(source, 'const result = await product("scan",', '      if(result.planner',
                         'const result = await product("scan",{kind:"sample"})\n')
    elif name == "community.js":
        source = once(source, "Scan a repository", "Explore sample code")
    source = prepare(name, source)
    if name.endswith(".js") and name != "globe.js" and re.search(r"\bfetch\s*\(", source):
        raise ValueError(f"Unrouted network call in {name}")
    return source


def asset(folder, name):
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != folder:
        raise ValueError(f"Missing or unsafe asset {name}")
    return path.read_bytes()


def build(destination):
    """Return the new directory. Never merge local files into a publishable site."""
    destination = Path(destination)
    public = {}
    for name in ASSETS:
        data = asset(WEB, name)
        if name.endswith((".js", ".html")):
            data = transform(name, data.decode("utf8")).encode("utf8")
        public[name] = data
    for name in ("connect.js", "connect.css", "swarm.js", "vercel.json"):
        public[name] = asset(Path(__file__).resolve().parent, name)
    # Vercel only bundles the coordinator inside the function. No worker
    # runtime, model, datasets, operator credentials or checkout files.
    cloud = Path(__file__).resolve().parent
    for name in ("package.json", "package-lock.json", "equipo.js", "equipo.css", "session.js", "session.css"):
        public[name] = asset(cloud, name)
    public["sesion/index.html"] = asset(cloud, "session.html")
    public["equipo/index.html"] = asset(cloud, "equipo.html")
    for name in ("coordinator.mjs", "allocation.mjs"):
        public["api/_core/" + name] = asset(cloud, name)
    endpoint = asset(cloud / "api", "nexo.mjs").decode()
    public["api/nexo.mjs"] = once(endpoint, '"../coordinator.mjs"', '"./_core/coordinator.mjs"').encode()

    # The public guide only links to the Tailscale console and its official download.
    # A private kit, invitation URLs and session keys never belong in this build.
    for name in ("guide.css", "guide.js"):
        public[name] = asset(cloud, name)
    template = asset(cloud, "guide.html").decode()
    for route, role, title, heading, idea in (
        ("unirse", "guest", "Aportar mi Mac", "Sumá tu Mac.",
         "Nexo mide tu conexión y la velocidad de tu Mac. Te asigna capas o te deja en reserva."),
        ("coordinar", "host", "Coordinar una sesión", "Coordiná el entrenamiento.",
         "Tu Mac reparte las capas entre 2 y 9 equipos según la conexión y la capacidad de cada uno."),
    ):
        data = template
        slots = {
            "TITLE": title, "ROLE": role, "HEADING": heading, "IDEA": idea,
            "STEPS": asset(cloud, role + ".html").decode(),
            "GUEST": 'aria-current="page"' if role == "guest" else "",
            "HOST": 'aria-current="page"' if role == "host" else "",
            "A": "Tu Mac" if role == "guest" else "Mac invitada",
            "B": "Coordinadora" if role == "guest" else "Tu Mac",
        }
        for field, value in slots.items():
            data = data.replace("@@" + field + "@@", value)
        if "@@" in data:
            raise ValueError("Unresolved guide template")
        public[route + "/index.html"] = data.encode()
    destination.mkdir(parents=True, exist_ok=False)
    for directory in ("unirse", "coordinar", "sesion", "equipo", "api", "api/_core"):
        (destination / directory).mkdir()
    for name, data in public.items():
        (destination / name).write_bytes(data)
    return destination


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    try:
        print(build(cli.parse_args().destination))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
