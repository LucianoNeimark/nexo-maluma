"""Use a real temporary Git repository and a transport double for GitHub."""
import json
import os
import subprocess
import time

import pytest

from nexo.product import source


def test_large_local_tree_prioritizes_sdk_and_config_before_reading_blobs(monkeypatch):
    contents = {
        "demo/agent.test.ts": b"throw Error()",
        "ui/widget.ts": b"const x = 1",
        "ui/empty.ts": b"",
        "vendor/llm.ts": b"throw Error()",
        "web/.env.ts": b"throw Error()",
        "web/config.ts": b'const schema = { OPENAI_MODEL: z.string().default("gpt-4o") }',
        "web/llm/invoke.ts": b'import Bot from "openai"; new Bot().responses.create({model: find()})',
    }
    tree = [("100644", name, len(data), "b" * 40) for name, data in contents.items()]
    reads = []

    def read(entries):
        for name, _ in entries:
            reads.append(name)
            yield name, contents[name]

    monkeypatch.setattr(source, "_local", lambda *_: ("a" * 40, tree, read))
    monkeypatch.setattr(source, "PARSE_LIMIT", 2)
    result = source.inspect_source("local", "demo")
    assert reads == ["web/config.ts", "web/llm/invoke.ts"]
    assert result["files"] == 2 and result["warnings"][0].startswith("Skipped 3 files")
    row, = result["candidates"]
    assert row["configured_default"] == "gpt-4o" and row["dynamic"]
    reads.clear()
    monkeypatch.setattr(source, "MAX_TEXT", len(contents["web/config.ts"]))
    result = source.inspect_source("local", "demo")
    assert sum(len(contents[path]) for path in reads) <= source.MAX_TEXT
    assert result["files"] == 1 and result["candidates"] == []


def test_real_git_snapshot_no_checkout_or_execution(tmp_path):
    root = tmp_path / "demo"
    root.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Fixtures", "-c", "user.email=fixture@example.invalid",
             "-c", "core.hooksPath=/dev/null", *args], cwd=root, text=True,
            env={"PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1",
                 "GIT_CONFIG_GLOBAL": os.devnull},
        ).strip()

    git("init", "-q")
    sentinel = tmp_path / "sentinel"
    detector = root / "job.py"
    detector.write_text(f'''
from openai import OpenAI
__import__("pathlib").Path({str(sentinel)!r}).touch()
OpenAI(api_key="sk-PRIVATE").responses.create(model="gpt-4.1-mini", input="raw-private-text")
''')
    outside = tmp_path / "outside.py"
    outside.write_text(detector.read_text())
    (root / "external.py").symlink_to(outside)
    (root / "vendor").mkdir()
    (root / "vendor" / "lib.py").write_text(detector.read_text())
    (root / "invalid.py").write_bytes(b"text\0binary")
    (root / "too-big.py").write_bytes(b" " * (source.MAX_FILE+1))
    git("add", ".")
    git("commit", "-qm", "snapshot")
    original = git("rev-parse", "HEAD")
    detector.write_text("x = 1\n")
    result = source.inspect_source("local", str(root))
    assert result["sha"] == original and result["files"] == 1
    assert result["candidates"][0]["path"] == "job.py"
    assert result["warnings"] and "PRIVATE" not in str(result) and "raw-private" not in str(result)
    assert not sentinel.exists() and detector.read_text() == "x = 1\n"
    git("commit", "-qam", "updated")
    assert not source.inspect_source("local", str(root))["candidates"]
    assert source.inspect_source("local", str(root), original) == result


@pytest.mark.parametrize("repo,ref", [
    ("user/repo", "--config"), ("user/repo", "branch;pwd"), ("user/repo", "a/../b"),
    ("user/repo", "HEAD\n"), ("user/repo?token=123", "main"), ("//example.org", "main"),
    ("https://example.org/abc/xyz", "main"), ("a/b/../c", "main"), ("a/b", "heads/%0a"),
])
def test_invalid_source_never_reaches_cli(monkeypatch, repo, ref):
    monkeypatch.setattr(source, "_command", lambda *a, **kw: pytest.fail("unexpected command"))
    with pytest.raises(ValueError):
        source.inspect_source("github", repo, ref)


def test_github_pinned_tree_and_batched_blobs(monkeypatch):
    commit, tree, blob = "a"*40, "b"*40, "c"*40
    code = 'import OpenAI from "openai"; new OpenAI().responses.create({model:"gpt-4o"})'
    calls = []

    def gh(args, limit, deadline, *, payload=None):
        assert args[:4] == ["gh", "api", "--hostname", "github.com"]
        route = args[4]
        calls.append(route)
        if route == "repos/team/project/commits/release%2Fv1":
            response = {"sha": commit, "commit": {"tree": {"sha": tree}}}
        elif route == f"repos/team/project/git/trees/{tree}?recursive=1":
            entries = [dict(mode="100644", type="blob", path=f"file{i}.ts", size=len(code),
                            sha=blob, url="https://example.invalid/blob") for i in range(17)]
            entries += [dict(entries[0], path=path, mode=mode) for path, mode in
                        [("../secret.py", "100644"), ("outside.py", "120000"),
                         ("vendor/file.ts", "100644"), (".hidden.py", "100644")]]
            response = {"truncated": False, "tree": entries}
        else:
            assert route == "graphql"
            request = json.loads(payload)
            assert request["variables"] == {"o": "team", "n": "project"}
            assert request["query"].startswith("query(") and "mutation" not in request["query"]
            assert "file" not in request["query"] and "github.com" not in request["query"]
            n = request["query"].count(blob)
            assert 1 <= n <= 16
            response = {"data": {"repository": {
                f"b{i}": {"oid": blob, "text": code, "isBinary": False} for i in range(n)}}}
        return json.dumps(response).encode()

    monkeypatch.setattr(source, "_command", gh)
    result = source.inspect_source("github", "team/project", "release/v1")
    assert result["sha"] == commit and result["files"] == 17
    assert len(result["candidates"]) == 17 and len(calls) == 4


def test_bound_process_output_and_time():
    with pytest.raises(ValueError, match="read limit"):
        source._command(["git", "--version"], 2, time.monotonic()+5)
    with pytest.raises(TimeoutError):
        source._command(["git", "--version"], 1024, time.monotonic()-1)


def test_github_errors_hide_credentials(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("sk-secret")

    monkeypatch.setattr(source, "_command", fail)
    with pytest.raises(ValueError, match="GitHub") as error:
        source.inspect_source("github", "team/project")
    assert "secret" not in str(error.value)
