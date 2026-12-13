"""Expose only selected committed blobs to a local reader, without a checkout."""
import os
import re
import select
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

_SKIP = {"vendor", "node_modules", "dist", "build", "venv", "__pycache__", "coverage"}
_ENV = dict(PATH=os.defpath, LC_ALL="C", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
            GIT_TERMINAL_PROMPT="0", GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1",
            GIT_ALLOW_PROTOCOL="", GIT_LITERAL_PATHSPECS="1", GIT_OPTIONAL_LOCKS="0",
            GIT_AUTHOR_NAME="Nexo", GIT_COMMITTER_NAME="Nexo",
            GIT_AUTHOR_EMAIL="scan@example.invalid", GIT_COMMITTER_EMAIL="scan@example.invalid",
            GIT_AUTHOR_DATE="2000-01-01T00:00:00Z", GIT_COMMITTER_DATE="2000-01-01T00:00:00Z")


def _require(ok):
    if not ok:
        raise ValueError("Repositorio, revisión o selección de archivos inválidos.")


def _path(name):
    return (isinstance(name, str) and 0 < len(name) <= 320 and name.isprintable()
            and not any(c in name for c in "\\<>") and not name.endswith(".d.ts")
            and name.endswith((".ts", ".tsx", ".py", ".mts", ".cts"))
            and all(p and not p.startswith(".") and p not in _SKIP for p in name.split("/")))


def _prepare(repo, ref, paths, view):
    deadline = monotonic() + 45
    _require(isinstance(paths, list) and 1 <= len(paths) <= 160
             and all(map(_path, paths)) and len(set(paths)) == len(paths))
    _require(isinstance(ref, str) and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_./-]{0,159}", ref)
             and ".." not in ref and "//" not in ref)
    _require(len(str(repo)) <= 2048 and str(repo).isprintable() and not repo.is_symlink())
    root = repo.resolve(strict=True)
    db = root / ".git"
    _require(db.is_dir() and all(not (db / part).is_symlink() for part in
             (".", "HEAD", "config", "refs", "objects", "objects/info", "objects/pack")))
    _require(not any(os.path.lexists(db / name) for name in
                     ("commondir", "objects/info/alternates", "objects/info/http-alternates")))

    def git(folder, *args, data=b"", limit=128):
        # Pin both directories. Never discover an enclosing repo or inherit Git
        # overrides, external helpers, credentials, user templates or filters.
        command = ["git", "--no-pager", f"--git-dir={folder / '.git'}", f"--work-tree={folder}",
                   "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
                   "-c", "core.ignorecase=false", *args]
        options = dict(env=_ENV, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if folder == view:  # Only our own Git database receives writes.
            return subprocess.run(command, **options, input=data, check=True,
                                  timeout=deadline - monotonic()).stdout
        with subprocess.Popen(command, **options, stdin=subprocess.DEVNULL) as proc:
            result = bytearray()
            try:
                while True:
                    left = deadline - monotonic()
                    _require(left > 0 and select.select([proc.stdout], [], [], left)[0])
                    chunk = os.read(proc.stdout.fileno(), min(65536, limit + 1 - len(result)))
                    if not chunk:
                        break
                    result.extend(chunk)
                    _require(len(result) <= limit)
                _require(proc.wait(timeout=deadline - monotonic()) == 0)
                return bytes(result)
            finally:
                if proc.poll() is None:
                    proc.kill()

    sha = git(root, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").strip()
    _require(re.fullmatch(b"[0-9a-f]{40}", sha))
    # Non-recursive, literal pathspecs only. A directory named '*.ts' must
    # be rejected as a tree, never expanded to its unrequested descendants.
    listing = git(root, "ls-tree", "-lz", "--full-tree", sha.decode(), "--", *paths, limit=8 << 20)
    remaining = {p.encode() for p in paths}
    entries, total = [], 0
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        header, name = entry.split(b"\t", 1)
        mode, kind, oid, size = header.split()
        _require(name in remaining and mode in (b"100644", b"100755") and kind == b"blob"
                 and re.fullmatch(b"[0-9a-f]{40}", oid) and 0 < int(size) <= 128 << 10)
        remaining.remove(name)
        total += int(size)
        _require(total <= 4 << 20)
        entries.append((mode, oid, name, int(size)))
    _require(not remaining)
    git(view, "init", "--quiet", "--template=", "--object-format=sha1")
    index = bytearray()
    for mode, oid, name, size in entries:
        blob = git(root, "cat-file", "blob", oid.decode(), limit=size)
        _require(len(blob) == size and b"\0" not in blob)
        blob.decode("utf-8-sig")
        _require(git(view, "hash-object", "-w", "--no-filters", "--stdin", data=blob).strip() == oid)
        index.extend(mode + b" " + oid + b"\t" + name + b"\0")
    git(view, "update-index", "-z", "--index-info", data=index)
    tree = git(view, "write-tree").strip().decode()
    commit = git(view, "commit-tree", tree, "-m", "Selected files")
    (view / ".git/HEAD").write_bytes(commit)
    return sha.decode()


@contextmanager
def select_files(repo: Path, ref: str, paths: list[str]):
    """Yield (read-only snapshot root, source commit SHA) for the scan only."""
    with TemporaryDirectory(prefix="nexo-scan-") as temp:
        view = Path(temp)
        try:
            sha = _prepare(repo, ref, paths, view)
            for path in view.rglob("*"):
                path.chmod(0o500 if path.is_dir() else 0o400)
            view.chmod(0o500)
        except (ValueError, OSError, subprocess.SubprocessError, RuntimeError):
            raise ValueError("No se pudo preparar la selección de archivos.") from None
        try:
            yield view, sha
        finally:
            for root, _, _ in os.walk(view):
                Path(root).chmod(0o700)
