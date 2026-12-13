"""Read-only import. Inspect committed text blobs, never check out or import code."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import select
import subprocess
from time import monotonic
from urllib.parse import quote

from .scan import scan_files

MAX_FILE = 128 * 1024
MAX_TEXT = 4 * 1024 * 1024
MAX_TREE = 8 * 1024 * 1024
SKIP = {"vendor", "node_modules", "dist", "build", "venv", "__pycache__", "coverage"}
OWNER_REPO = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9-]{0,38}/[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,99}")
REF = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_./-]{0,159}")
SHA = re.compile("[0-9a-f]{40}")
PARSE_LIMIT = 160
_SDK_PATH = re.compile(
    r"(?:^|[/._-])(?:openai|anthropic|ai|llms?|agents?|assistants?|chatbots?|prompts?|"
    r"completions?|inference|models?|clients?|config|settings|env)(?=$|[/._-])", re.I)
_TEST_PATH = re.compile(r"(?:^|[/._-])(?:tests?|spec|fixtures?|mocks?)(?=$|[/._-])", re.I)


def _command(args, limit, deadline, *, payload=None):
    # No shell, interactive fallbacks, unbounded communicate(), or child diagnostics.
    env = {k: os.environ[k] for k in (
        "HOME", "PATH", "TMPDIR", "LANG", "XDG_CONFIG_HOME",
    ) if k in os.environ}
    if args[0] == "gh":
        env.update({k: os.environ[k] for k in ("GH_CONFIG_DIR", "GH_TOKEN", "GITHUB_TOKEN")
                    if k in os.environ})
        env.update(GH_HOST="github.com", GH_PROMPT_DISABLED="1", GH_NO_UPDATE_NOTIFIER="1")
    else:
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_TERMINAL_PROMPT="0", GIT_NO_LAZY_FETCH="1",
                   GIT_NO_REPLACE_OBJECTS="1", GIT_ALLOW_PROTOCOL="")
    with subprocess.Popen(
        args, cwd="/", env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        stdin=subprocess.PIPE if payload else subprocess.DEVNULL,
    ) as process:
        try:
            if payload:
                # GraphQL input contains only the fixed query and up to 16 hashes.
                process.stdin.write(payload)
                process.stdin.close()
            out = bytearray()
            while True:
                left = deadline - monotonic()
                if left <= 0 or not select.select([process.stdout], [], [], left)[0]:
                    raise TimeoutError
                chunk = os.read(process.stdout.fileno(), min(65536, limit + 1 - len(out)))
                if not chunk:
                    break
                out.extend(chunk)
                if len(out) > limit:
                    raise ValueError("This repository exceeds the read limit.")
            if process.wait(timeout=max(.01, deadline - monotonic())):
                raise OSError
            return bytes(out)
        finally:
            if process.poll() is None:
                process.kill()


def _oid(value):
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ValueError("Invalid repository revision.")
    return value


def _local(repo, ref, deadline):
    root = Path(repo).expanduser().resolve(strict=True)
    if not root.is_dir() or not (root / ".git").exists() or (root / ".git").is_symlink():
        raise ValueError("Select the root folder of a Git clone.")

    def git(limit, *args):
        return _command(["git", "--no-pager", "-C", str(root), *args], limit, deadline)

    sha = _oid(git(128, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
               .decode("ascii").strip())
    tree = []
    for entry in git(MAX_TREE, "ls-tree", "-rlz", "--full-tree", sha).split(b"\0"):
        if not entry:
            continue
        header, path = entry.split(b"\t", 1)
        mode, kind, oid, size = header.split()
        if kind == b"blob":
            tree.append((mode.decode(), path.decode("utf-8", "replace"), int(size),
                         _oid(oid.decode())))
    def read(entries):
        for path, oid in entries:
            yield path, git(MAX_FILE, "cat-file", "blob", oid)

    return sha, tree, read


def _api(route, deadline, *, query=None):
    # Every endpoint is bound to github.com. Ignore URLs inside API responses.
    args = ["gh", "api", "--hostname", "github.com", route]
    if query:
        args += ["--input", "-"]
    else:
        args += ["--method", "GET"]
    data = _command(args, MAX_TREE, deadline, payload=query)
    return json.loads(data)


def _github(repo, ref, deadline):
    if not OWNER_REPO.fullmatch(repo) or ".." in repo or repo.endswith("."):
        raise ValueError("Enter the GitHub repository as owner/repo.")
    base = f"repos/{repo}"
    info = _api(f"{base}/commits/{quote(ref, safe='')}", deadline)
    sha = _oid(info["sha"])
    tree_id = _oid(info["commit"]["tree"]["sha"])
    response = _api(f"{base}/git/trees/{tree_id}?recursive=1", deadline)
    if response["truncated"]:
        raise ValueError("GitHub returned only part of the file tree. Scan a local clone.")
    tree = [(f["mode"], f["path"], f["size"], _oid(f["sha"]))
            for f in response["tree"] if f["type"] == "blob"]

    def read(entries):
        # Batch by object ID; no filenames, file contents or secrets enter the query.
        owner, name = repo.split("/")
        for start in range(0, len(entries), 16):
            batch = entries[start:start + 16]
            fields = " ".join(
                f'b{i}:object(oid:"{oid}"){{... on Blob{{oid isBinary text}}}}'
                for i, (_, oid) in enumerate(batch)
            )
            query = "query($o:String!,$n:String!){repository(owner:$o,name:$n){" + fields + "}}"
            request = json.dumps({"query": query, "variables": {"o": owner, "n": name}}).encode()
            response = _api("graphql", deadline, query=request)
            if response.get("errors"):
                raise OSError
            for i, (path, oid) in enumerate(batch):
                blob = response["data"]["repository"][f"b{i}"]
                if blob["oid"] != oid:
                    raise OSError
                yield path, b"" if blob["isBinary"] else blob["text"].encode("utf-8")

    return sha, tree, read


def _eligible(mode, path):
    if mode not in {"100644", "100755"} or len(path) > 320:
        return False
    if not path.endswith((".py", ".ts", ".tsx", ".mts", ".cts")) or path.endswith(".d.ts"):
        return False
    if not path.isprintable() or any(c in path for c in "\\<>"):
        return False
    return all(part and not part.startswith(".") and part not in SKIP for part in path.split("/"))


def inspect_source(kind: str, repo: str, ref: str = "HEAD") -> dict:
    """Resolve an immutable commit and return sanitized call metadata only."""
    if kind not in ("local", "github") or not isinstance(repo, str) or not repo.strip():
        raise ValueError("Enter a Git folder or GitHub repository.")
    if not isinstance(ref, str) or not REF.fullmatch(ref) or any(s in ref for s in ("..", "//")):
        raise ValueError("Enter a valid branch, tag, or commit SHA.")
    if len(repo) > 2048 or not repo.isprintable():
        raise ValueError("Invalid path.")
    deadline = monotonic() + 45
    try:
        sha, tree, read = (_local if kind == "local" else _github)(repo, ref, deadline)
        eligible = [item for item in tree if _eligible(item[0], item[1])]
        # Rank local paths using tree metadata only. Never read extra blobs to
        # find the SDK, and keep the original order when the project fits.
        if kind == "local" and (len(eligible) > PARSE_LIMIT or sum(e[2] for e in eligible) > MAX_TEXT):
            eligible.sort(key=lambda e: (bool(_TEST_PATH.search(e[1])), not _SDK_PATH.search(e[1])))
        entries, total, omitted = [], 0, 0
        for mode, path, size, oid in eligible:
            if not (0 < size <= MAX_FILE) or total + size > MAX_TEXT or len(entries) >= (
                PARSE_LIMIT if kind == "local" else 80
            ):
                omitted += 1
                continue
            entries.append((path, oid))
            total += size
        files, warnings = {}, []
        for path, content in read(entries):
            if not content or b"\0" in content or len(content) > MAX_FILE:
                omitted += 1
                continue
            try:
                files[path] = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                omitted += 1
    except (TimeoutError, subprocess.TimeoutExpired):
        raise ValueError("The repository scan timed out.") from None
    except (OSError, RuntimeError, AttributeError, KeyError, TypeError, json.JSONDecodeError,
            UnicodeError, subprocess.SubprocessError):
        error = ("Check the local clone and selected revision." if kind == "local" else
                 "Could not read the GitHub repository. Check gh auth status, permissions, and the selected revision.")
        raise ValueError(error) from None
    if omitted:
        warnings.append(f"Skipped {omitted:,} {'file' if omitted == 1 else 'files'} due to read limits or unsupported formats.")
    if not files:
        warnings.append("No readable Python or TypeScript files found.")
    candidates = scan_files(files, warnings=warnings)
    return {"sha": sha, "files": len(files), "candidates": candidates, "warnings": warnings}
