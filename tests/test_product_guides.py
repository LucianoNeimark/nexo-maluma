"""Check the hosted, unauthenticated paths in isolation from the local training UI."""
from pathlib import Path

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
        assert html.count("<li>") == 3
        assert html.count('href="#mac"') == 3
        assert "12 capas" not in html and "por igual" not in html
        assert f'href="/{route}/" aria-current="page"' in html
        assert all(label in html for label in (
            'href="/unirse/"', 'href="/coordinar/"', 'href="/"', "Tailscale",
            "Nexo-Swarm.zip", "Aportar.command", "¿Para qué sirve Tailscale?", "adaptador", "confianza",
        ))
        assert all(s not in html for s in (
            "@@", "Demo.command", "/connect.js", "127.0.0.1", "<input", "<textarea", "<form", "nexo1.",
            "tailscale.com/admin/invite/", 'href="/Nexo-Swarm.zip"',
        ))
        before, _, after = html.partition("Nexo-A.zip")
        assert before.rfind("<details>") > before.rfind("</details>") and "</details>" in after
        assert "Conectar.command" in after
    host = (root / "coordinar/index.html").read_text()
    assert 'href="/sesion/"' in host
    assert "Coordinar.command" in host and "Preparar-Swarm.command" in host
    assert 'href="https://login.tailscale.com/admin/machines"' in host
    guest = (root / "unirse/index.html").read_text()
    assert "código privado" in guest and 'href="https://tailscale.com/download/mac"' in guest
    assert "Coordinar.command" not in guest
    js = (root / "guide.js").read_text()
    assert all(s not in js for s in ("location.hash", "location.search", "fetch(", "sessionStorage",
                                     "localStorage", "clipboard.read", "nexo1.", "Nexo-A.zip"))
    assert 'new URL("/unirse/", location.origin)' in js
    assert "./examples/product/Preparar-Swarm.command" in js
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
            "demo", "replay", "checkpoint", "nexo1.", "12 capas", "/rondas/"))
    assert {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} == {
        "sesion/index.html", "session.js", "session.css",
        "equipo/index.html", "equipo.js", "equipo.css", "package.json", "package-lock.json",
        "api/nexo.mjs", "api/_core/coordinator.mjs", "api/_core/allocation.mjs",
        *cloud.ASSETS, "connect.js", "swarm.js", "guide.js", "guide.css", "connect.css",
        "unirse/index.html", "coordinar/index.html", "vercel.json",
    }
    js = (root / "connect.js").read_text()
    assert all(name in js for name in ('href="/unirse/"', 'href="/coordinar/"', 'href="/equipo/"', 'id="pair-local"',
                                       'id="pair-contribute"', 'id="pair-code"', 'id="retry-local"'))
