"""Check the hosted, unauthenticated paths in isolation from the local training UI."""
from pathlib import Path

import pytest

from examples.product.cloud import build as cloud


def test_guides_are_built_without_private_assets(monkeypatch, tmp_path):
    # The unit test only needs the guide compiler. Other UI assets have their
    # own browser tests and are not inputs to the guide template.
    monkeypatch.setattr(cloud, "ASSETS", ())
    monkeypatch.setattr(cloud, "SHARED", ())
    monkeypatch.setattr(cloud, "REPLAY_ASSETS", ())
    root = cloud.build(tmp_path / "site")
    assert (root / "rondas").is_dir()
    assert {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} == {
        "unirse/index.html", "coordinar/index.html", "guide.js", "guide.css",
        "connect.css", "connect.js", "vercel.json",
        "equipo/index.html", "equipo.js", "equipo.css", "package.json", "package-lock.json",
        "api/nexo.mjs", "api/_core/coordinator.mjs",
    }
    for route in ("unirse", "coordinar"):
        html = (root / route / "index.html").read_text()
        assert html.count("<li>") == 3
        assert html.count('<div class="screen">') == 2
        assert "12 capas" not in html and "por igual" not in html
        assert "coordinador" in html.lower() and "mide" in html
        assert f'href="/{route}/" aria-current="page"' in html
        assert "Nexo-A.zip" in html and "Tailscale" in html
        assert all(s not in html for s in ("@@", "/connect.js", "127.0.0.1", "<input", "type=password"))
    js = (root / "guide.js").read_text()
    assert all(s not in js for s in ("location.hash", "location.search", "fetch(", "sessionStorage", "localStorage"))
    assert 'new URL("/unirse/", location.origin)' in js
    with pytest.raises(FileExistsError):
        cloud.build(root)


def test_production_entry_points():
    js = Path(cloud.__file__).with_name("connect.js").read_text()
    assert 'href="/coordinar/"' in js and 'roleChoices(true)' in js
    assert 'id="pair-code"' in js and 'id="retry-local"' in js
    hosted = cloud.transform("contribute.js", (cloud.WEB / "contribute.js").read_text())
    assert 'href="/unirse/"' in hosted and 'Nexo-A.zip' in hosted
    assert "Nexo Nodo" in hosted and "Aportar a Nexo.command" in hosted
    home = cloud.transform("index.html", (cloud.WEB / "index.html").read_text())
    assert 'src="/connect.js"' in home and 'value="github"' not in home


def test_invitation_leaves_the_cut_to_the_coordinator():
    kit = Path(cloud.__file__).parents[1] / "Preparar-Nexo.command"
    source = kit.read_text()
    assert "--max-layers" not in source
    assert 'calibration("B", args.max_layers)' in source
    assert "12 capas" not in source
    assert "12 capas" not in Path(cloud.__file__).with_name("guide.js").read_text()
