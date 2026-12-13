"""Compile the two real session controllers and exercise them without a server or MLX."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("xcrun"), "macOS Swift toolchain")
class MacPowerTests(unittest.TestCase):
    def test_managed_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            compiler = ["xcrun", "swiftc", "-swift-version", "6", "-parse-as-library"]
            subprocess.run([*compiler, "-enable-testing", "-emit-library", "-emit-module",
                            "-module-name", "NexoEnergy", "macos/PowerSession.swift",
                            "macos/Session.swift", "macos/Contribute.swift", "-o",
                            str(work / "libNexoEnergy.dylib")], check=True, cwd=ROOT, timeout=120)
            subprocess.run([*compiler, "tests/PowerSessionSmoke.swift", "-I", tmp, "-L", tmp,
                            "-lNexoEnergy", "-Xlinker", "-rpath", "-Xlinker", tmp,
                            "-o", str(work / "PowerSessionSmoke")], check=True, cwd=ROOT, timeout=120)
            # Replacement worker waits for stdin to close, without using the network.
            (work / "project").mkdir()
            stub = work / "runtime/bin/python3.12"
            stub.parent.mkdir(parents=True)
            stub.write_text("""#!/bin/sh
IFS= read -r settings || exit 1
echo '{"event":"ready","message":"ok"}'
exec /bin/cat
""")
            stub.chmod(0o700)
            subprocess.run([str(work / "PowerSessionSmoke"), tmp], cwd=work,
                           check=True, timeout=15)


if __name__ == "__main__":
    unittest.main()
