"""Tiny, offline staging fixtures. Never execute the kit or load its model."""
import hashlib
import plistlib

import pytest

from scripts import check_mac_release as release


def put(path, data=b"x", executable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if executable:
        path.chmod(0o700)
    return path


@pytest.fixture
def kit(tmp_path, monkeypatch):
    root = tmp_path / "Nexo-Mac"
    for name in release.LAUNCHERS:
        put(root / name, b"#!/bin/bash\nexit 0\n", executable=True)
    put(root / "LEEME.txt")
    app = root / release.CONTENTS
    put(app / "Info.plist", plistlib.dumps({"CFBundleExecutable": "Nexo"}))
    put(app / "_CodeSignature/CodeResources")
    put(app / "Resources/Nexo.icns")
    put(app / "MacOS/Nexo", b"\xcf\xfa\xed\xfe\x0c\0\0\x01", executable=True)
    lib = root / release.LIB
    for path in release.CHECKOUT:
        put(lib / path, (release.ROOT / path).read_bytes())
    for path in release.EMPTY:
        put(lib / path, b"")
    pins = {}
    for path in release.ASSETS:
        data = path.encode()
        put(lib / path, data)
        pins[path] = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(release, "ASSETS", pins)
    runtime = root / release.RUNTIME
    put(runtime / "bin/python3.12", executable=True)
    put(runtime / "licenses/LICENSE.cpython.txt")
    for name in ("kernels", "sentencepiece", "tokenizers", "mlx"):
        dist = runtime / release.SITE / f"{name}-1.dist-info"
        put(dist / "METADATA", f"Name: {name}\nVersion: 1\n".encode())
        if name == "mlx":
            put(dist / "licenses/LICENSE")
    monkeypatch.setattr(release, "RUNTIME_SHA", release._runtime_digest(runtime))
    return root


def test_mac_release_creates_credits_only_outside_app(kit):
    def snapshot():
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in (kit / "Nexo.app").rglob("*")
                if p.is_file()}

    before = snapshot()
    assert release.main([str(kit)]) == 0
    credits = kit / "TERCEROS.txt"
    text, mtime = credits.read_text(), credits.stat().st_mtime_ns
    for name in ("CPython", "Qwen-NOTICE.txt", "mlx-1.dist-info/licenses/LICENSE",
                 "kernels-1.dist-info", "sentencepiece-1.dist-info", "tokenizers-1.dist-info"):
        assert name in text
    assert str(kit) not in text and "Apache License 2.0" in text
    assert release.main([str(kit)]) == 0
    assert credits.stat().st_mtime_ns == mtime
    assert snapshot() == before


@pytest.mark.parametrize("name", [
    ".env", "LEEME-secret.txt", release.LIB + "runs/metrics.json", release.LIB + "data/extra.jsonl",
    release.LIB + "data/train.jsonl", release.LIB + release.REV + "model.safetensors",
    release.LIB + "nexo/product/cloud_node.py", release.LIB + "examples/__init__.py",
    release.RUNTIME + "/bin/python3.12", release.RUNTIME + "/lib/addon.so",
    release.RUNTIME + "/lib/__pycache__/surprise.pyc", release.RUNTIME + "/.env",
    release.CONTENTS + "MacOS/guest", release.CONTENTS + "MacOS/Nexo",
])
def test_reject_file_outside_allowlist_or_modified_payload(kit, name):
    put(kit / name, b"changed")
    with pytest.raises(release.Rejected):
        release.check(kit)
    assert not (kit / "TERCEROS.txt").exists()


@pytest.mark.parametrize("sensitive", [
    b"nxw_" + b"A" * 43, b"nexo1." + b"z" * 90, b"ghp_" + b"a" * 36,
    b"-----BEGIN RSA PRIVATE KEY-----", b"export NEXO_TOKEN=testonly123456789",
    b'{"api_key":"testonly123456789"}', b"/Users/test-only/build",
    b"/private/var/folders/mock-build", b"Authorization: Bearer example0123456789",
])
def test_cli_redacts_private_values(kit, sensitive, capsys):
    put(kit / "LEEME.txt", sensitive)
    assert release.main([str(kit)]) == 1
    out = capsys.readouterr()
    assert "credenciales" in out.err
    assert sensitive.decode() not in out.err + out.out and str(kit) not in out.err
    assert not (kit / "TERCEROS.txt").exists()


def test_reject_links_and_existing_edited_credit(kit):
    other = put(kit.parent / "unrelated", b"preserve")
    notice = kit / "TERCEROS.txt"
    notice.symlink_to(other)
    with pytest.raises(release.Rejected):
        release.check(kit)
    assert other.read_bytes() == b"preserve"
    notice.unlink()
    put(notice, b"modified")
    with pytest.raises(release.Rejected):
        release.check(kit)
    assert notice.read_bytes() == b"modified"


def test_require_all_three_code_mode_sources_and_signature(kit):
    for name in ("nexo/product/mac_join.py", "nexo/product/cloud_node.py", "nexo/model.py"):
        path = kit / release.LIB / name
        path.unlink()
        with pytest.raises(release.Rejected):
            release.check(kit)
        put(path, (release.ROOT / name).read_bytes())
    (kit / release.CONTENTS / "_CodeSignature/CodeResources").unlink()
    with pytest.raises(release.Rejected):
        release.check(kit)


def test_normalize_removed_pip_shims_only(tmp_path):
    record = tmp_path / "example.dist-info/RECORD"

    def fingerprint(name, value, size):
        put(record, f"{name},sha256={value * 43},{size}\r\n".encode())
        return release._runtime_digest(tmp_path)

    original = fingerprint("../../bin/test", "x", 101)
    assert fingerprint("../../bin/test", "y", 201) == original
    assert fingerprint("../../bin/extra", "x", 101) != original
    assert fingerprint("pkg/cli.py", "y", 201) != fingerprint("pkg/cli.py", "x", 101)
