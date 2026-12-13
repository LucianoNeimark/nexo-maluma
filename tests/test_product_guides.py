"""Check the hosted, unauthenticated paths in isolation from the local training UI."""
from pathlib import Path
import re

import pytest

from examples.product.cloud import build as cloud


def test_guides_are_built_without_private_assets(monkeypatch, tmp_path):
    # The unit test only needs the guide compiler. Other UI assets have their
    # own browser tests and are not inputs to the guide template.
    monkeypatch.setattr(cloud, "ASSETS", ())
    monkeypatch.setattr(cloud, "SHARED", ())
    root = cloud.build(tmp_path / "site")
    assert not (root / "rondas").exists()
    for route in ("unirse", "coordinar"):
        page = root / route / "index.html"
        html = page.read_text()
        assert {f.name for f in page.parent.iterdir()} == {"index.html"}
        assert html.count('href="#mac"') == 3
        assert "12 capas" not in html and "por igual" not in html
        assert f'href="/{route}/" aria-current="page"' in html
        assert all(label in html for label in (
            'href="/unirse/"', 'href="/coordinar/"', 'href="/"', "Tailscale",
            'href="/descargar/mac">Descargar para Mac', "Nexo-Mac.zip", "Nexo.app", "Aportar.command",
            "<code>APORTAR</code>", "Enter",
            "Firma local", "sin notarización", "no saltees el bloqueo", "adaptador", "confianza",
            "<code>nxw_</code>", "<code>nexo1.</code>", "Por rondas", "Por capas",
        ))
        assert all(s not in html for s in (
            "@@", "Demo.command", "/connect.js", "127.0.0.1", "<input", "<textarea", "<form",
            "tailscale.com/admin/invite/", "Nexo-Swarm.zip", "Nexo-A.zip", "Preparar-Swarm.command",
        ))
    host = (root / "coordinar/index.html").read_text()
    assert 'href="/sesion/"' in host
    assert "Coordinar.command" in host and 'href="/equipo/"' in host
    assert "clave de operador" in host and "Generar código de aporte" in host
    assert 'href="https://login.tailscale.com/admin/machines"' in host
    guest = (root / "unirse/index.html").read_text()
    assert guest.count("<li>") == 3
    assert "No necesitás VPN ni acceso al repositorio" in guest
    assert guest.index("Nexo.app") < guest.index("Aportar.command")
    assert "hacé clic en <strong>Aportar</strong>" in guest
    assert "código privado" in guest and 'href="https://tailscale.com/download/mac"' in guest
    assert "Coordinar.command" not in guest
    js = (root / "guide.js").read_text()
    assert all(s not in js for s in ("location.hash", "location.search", "fetch(", "sessionStorage",
                                     "localStorage", "clipboard.read", "nexo1.", "Nexo-A.zip"))
    assert 'new URL("/unirse/", location.origin)' in js
    assert "Nexo-Swarm.zip" not in js and "Descargá la app" in js
    assert not list(root.rglob("*.zip")) and not list(root.rglob("*.command"))
    with pytest.raises(FileExistsError):
        cloud.build(root)


def test_launcher_names_match_private_package():
    product = Path(cloud.__file__).parents[1]
    builder = (product / "Preparar-Swarm.command").read_text()
    for role, label in (("host", "Coordinar"), ("join", "Aportar")):
        assert f"write_launcher {label} {role}" in builder
    assert "Nexo-Swarm.zip" in builder


def test_invitation_leaves_the_cut_to_the_coordinator():
    kit = Path(cloud.__file__).parents[1] / "Preparar-Nexo.command"
    source = kit.read_text()
    assert "--max-layers" not in source
    assert 'calibration("B", args.max_layers)' in source
    assert "12 capas" not in source
    assert "12 capas" not in Path(cloud.__file__).with_name("guide.js").read_text()


def test_public_site_has_no_demo_or_private_payload(tmp_path):
    root = cloud.build(tmp_path / "site")
    for asset in ("connect.js", "swarm.js", "guide.js", "guide.css", "connect.css",
                  "unirse/index.html", "coordinar/index.html"):
        content = (root / asset).read_text().lower()
        assert not any(word in content for word in (
            "demo", "replay", "checkpoint", "12 capas", "/rondas/"))
        # The two public prefixes identify modes. They never include credentials.
        assert not re.search(r"(?:nexo1\.|nxw_)[a-z0-9_-]", content)
    assert {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} == {
        "sesion/index.html", "session.js", "session.css",
        "equipo/index.html", "equipo.js", "equipo.css", "package.json", "package-lock.json",
        "api/nexo.mjs", "api/_core/coordinator.mjs", "api/_core/allocation.mjs",
        *cloud.ASSETS, "connect.js", "swarm.js", "guide.js", "guide.css", "connect.css",
        "unirse/index.html", "coordinar/index.html", "vercel.json",
    }
    js = (root / "connect.js").read_text()
    hero = js.split('id="pair-menu"', 1)[1].split('id="swarm-network"', 1)[0]
    assert 'href="/descargar/mac">Descargar para Mac' in hero
    assert hero.index("/descargar/mac") < hero.index("/unirse/") < hero.index("/coordinar/")
    assert all(name in js for name in ('href="/unirse/"', 'href="/coordinar/"', 'href="/equipo/"', 'id="pair-local"',
                                       'id="pair-contribute"', 'id="pair-code"', 'id="retry-local"'))


def test_mac_zip_published_as_an_immutable_external_asset(tmp_path):
    import json

    root = cloud.build(tmp_path / "site")
    release = json.loads(Path(cloud.__file__).with_name("mac-release.json").read_text())
    home = (root / "connect.js").read_text()
    assert f'Nexo-Mac.zip · {round(release["bytes"] / 1_000_000)} MB' in home
    assert "@@MAC_SIZE@@" not in home
    config = json.loads((root / 'vercel.json').read_text())
    rules = [r for r in config["redirects"] if r["source"] == "/descargar/mac"]
    assert len(rules) == 1 and not rules[0]["permanent"]
    assert rules[0]["destination"].endswith(f'/{release["sha256"]}/Nexo-Mac.zip?download=1')
    for page in ("unirse/index.html", "coordinar/index.html", "equipo/index.html", "connect.js", "contribute.js"):
        html = (root / page).read_text()
        assert 'href="/descargar/mac"' in html
        assert "Aportar-en-Nexo.command" not in html
        if page in ("connect.js", "coordinar/index.html", "unirse/index.html"):
            assert "Un solo ZIP para coordinar o sumarte." in html
        if page.startswith(("unirse", "coordinar")):
            assert release["sha256"] in html and "shasum -a 256" in html
    assert not any(root.rglob("*.zip"))
