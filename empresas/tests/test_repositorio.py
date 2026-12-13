"""Offline checks for the source adapter and the patch offered by the panel."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from repositorio import inspect_repo, make_patch


SAMPLE = Path(__file__).absolute().parents[1] / "tienda"
ORIGINAL = (SAMPLE / "support.py").read_text()
RUN = "2a" * 16
PORT = 8777


class RepoTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.file = self.dir / "support.py"
        self.file.write_text(ORIGINAL)

    def apply(self, diff, *, reverse=False):
        subprocess.run(["git", "apply", *(["--reverse"] if reverse else []), "-"],
                       input=diff, text=True, check=True, cwd=self.dir, capture_output=True)

    def test_repo(self):
        meta = inspect_repo(SAMPLE)
        self.assertEqual((meta["file"], meta["line"], meta["name"]), ("support.py", 16, "Tienda Sur"))
        self.assertEqual((meta["provider"], meta["model"]), ("openai", "gpt-4o-mini"))
        self.assertEqual(meta["revision"], "b1ca426e97e7")
        self.file.write_text("# example-secret\n" + ORIGINAL.replace("gpt-4o-mini", "gpt-4.1-mini"))
        meta = inspect_repo(self.dir)
        self.assertEqual(meta["line"], 17)
        diff = make_patch(self.dir, meta, RUN, PORT)
        self.assertNotIn("example-secret", str(meta) + diff)
        self.apply(diff)
        self.assertEqual(inspect_repo(self.dir)["revision"], meta["revision"])

    def test_reject_unrelated_code_or_input(self):
        meta = inspect_repo(self.dir)
        for source in (ORIGINAL.replace("envios", "unknown"), "raise Exception('test')",
                       ORIGINAL.replace('"gpt-4o-mini"', 'SECRET'), "# " + "a" * 50_000,
                       "sk-personal-data ?", ORIGINAL.replace("client.chat", "client.foreign")):
            self.file.write_text(source)
            with self.assertRaises(ValueError) as error:
                inspect_repo(self.dir)
            self.assertNotIn("sk-personal-data", str(error.exception))
        self.file.write_text("# revision 2\n" + ORIGINAL)
        with self.assertRaises(ValueError):
            make_patch(self.dir, meta, RUN, PORT)
        self.file.unlink()
        self.file.symlink_to(SAMPLE / "support.py")
        with self.assertRaises(ValueError):
            inspect_repo(self.dir)
        (self.dir / "link").symlink_to(SAMPLE, target_is_directory=True)
        with self.assertRaises(ValueError):
            inspect_repo(self.dir / "link")

    def test_params(self):
        meta = inspect_repo(self.dir)
        for run, port in [("a\n__test__", PORT), (RUN, 0), (RUN, 65536), (RUN, True)]:
            with self.assertRaises(ValueError):
                make_patch(self.dir, meta, run, port)

    def test_generated_integration_offline(self):
        meta = inspect_repo(self.dir)
        diff = make_patch(self.dir, meta, RUN, PORT)
        self.apply(diff)
        applied = self.file.read_text()
        # Compile the fixed bundled fixture only. No imported project is run.
        self.assertEqual(inspect_repo(self.dir)["revision"], "b1ca426e97e7")
        scope = {}
        exec(compile(applied, "<fixture>", "exec"), scope)
        provider = AsyncMock(return_value={"label": "envios"})
        scope["_provider"] = provider
        async def call(text="¿Me cobraron de más?"):
            return (await scope["classify"](text, SimpleNamespace()))["label"]
        good = {"id": RUN, "label": "pagos", "confidence": 0.9}
        with (patch.dict(os.environ, {"NEXO_LOCAL": "0"}),
              patch("http.client.HTTPConnection") as local):
            self.assertEqual(asyncio.run(call()), "envios")
            local.assert_not_called()
            os.environ["NEXO_LOCAL"] = "1"
            response = MagicMock(status=200)
            local.return_value.getresponse.return_value = response
            response.read.return_value = json.dumps(good).encode()
            self.assertEqual(asyncio.run(call()), "pagos")
            self.assertEqual(provider.await_count, 1)
            local.assert_called_once_with("127.0.0.1", PORT, timeout=1.5)
            method, path, body, headers = local.return_value.request.call_args.args
            self.assertEqual((method, path, headers["X-Nexo"]), ("POST", "/api/predict", "1"))
            self.assertEqual(json.loads(body), {"id": RUN, "text": "¿Me cobraron de más?"})
            for payload in (dict(good, confidence=0.89), dict(good, confidence=True),
                            dict(good, confidence=float("nan")), dict(good, id="stale"),
                            dict(good, label="unknown"), {}, None):
                response.read.return_value = json.dumps(payload).encode()
                self.assertEqual(asyncio.run(call()), "envios")
            for raw in (b"bad", b"x" * 4097):
                response.read.return_value = raw
                self.assertEqual(asyncio.run(call()), "envios")
            response.read.return_value = json.dumps(good).encode()
            response.status = 302
            self.assertEqual(asyncio.run(call()), "envios")
            local.side_effect = TimeoutError()
            self.assertEqual(asyncio.run(call()), "envios")
            self.assertEqual(asyncio.run(call("a" * 301)), "envios")
        update = make_patch(self.dir, meta, "f" * 32, PORT + 1)
        self.apply(update)
        self.assertIn("f" * 32, self.file.read_text())
        self.apply(update, reverse=True)
        self.apply(diff, reverse=True)
        self.assertEqual(self.file.read_text(), ORIGINAL)


if __name__ == "__main__":
    unittest.main()


def test_mounted_patch_recognizes_existing_integration(tmp_path):
    target = tmp_path / "support.py"
    target.write_text(ORIGINAL)
    repo = inspect_repo(tmp_path)
    first = make_patch(tmp_path, repo, RUN, PORT, "/empresas")
    assert '"/empresas/api/predict"' in first
    subprocess.run(["git", "apply", "-"], input=first, cwd=tmp_path, text=True, check=True)
    assert inspect_repo(tmp_path)["sha256"] == repo["sha256"]
    second = make_patch(tmp_path, repo, "ff" * 16, PORT, "/red")
    subprocess.run(["git", "apply", "-"], input=second, cwd=tmp_path, text=True, check=True)
    assert '"/red/api/predict"' in target.read_text() and RUN not in target.read_text()
    assert inspect_repo(tmp_path)["sha256"] == repo["sha256"]
