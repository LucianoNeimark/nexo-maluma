"""Use Git plumbing against isolated fixtures. No Product or application imports."""
import os
import subprocess

import pytest

from nexo.pipeline.scan_scope import select_files


def git(root, *args, check=True):
    return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=test",
                           "-c", "user.email=test@example.invalid", *args],
                          cwd=root, capture_output=True, check=check,
                          env=dict(PATH=os.defpath, GIT_CONFIG_NOSYSTEM="1",
                                   GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL="")).stdout


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "--template=")
    inbox = root / "z inbox"
    inbox.mkdir()
    (inbox / "más [1].tsx").write_bytes(b"export const demo = 1;\n")
    (inbox / "a.ts").write_text("const a = 1;")
    (root / "unused.py").write_text("raise Exception('not selected')")
    (root / "linked.ts").symlink_to("unused.py")
    (root / "binary.ts").write_bytes(b"ab\0c")
    (root / "invalid.py").write_bytes(b"\xff")
    (root / "large.ts").write_bytes(b"x" * (128 * 1024 + 1))
    git(root, "add", ".")
    git(root, "commit", "-qm", "sample")
    return root


def test_local_snapshot_only_selected_committed_text(repo, tmp_path, monkeypatch):
    for i in range(161):
        (repo / f"early-{i}.ts").write_text("const i = 1")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "monorepo")
    source = git(repo, "rev-parse", "HEAD").decode().strip()
    other = git(repo, "rev-parse", "HEAD:unused.py").decode().strip()
    wanted = "z inbox/más [1].tsx"
    (repo / wanted).write_text("uncommitted")
    before = [(repo / ".git" / p).read_bytes() for p in ("config", "HEAD", "index")]
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "outside"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path / "outside"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "outside"))
    with select_files(repo, "HEAD", [wanted]) as (view, sha):
        assert sha == source and [p.name for p in view.iterdir()] == [".git"]
        assert not view.stat().st_mode & 0o222
        assert git(view, "ls-tree", "-rz", "--name-only", "HEAD") == wanted.encode() + b"\0"
        assert git(view, "show", "HEAD:" + wanted) == b"export const demo = 1;\n"
        assert not git(view, "cat-file", "-t", other, check=False)
        synthetic = git(view, "rev-parse", "HEAD")
    assert not view.exists()
    assert (repo / wanted).read_text() == "uncommitted"
    assert before == [(repo / ".git" / p).read_bytes() for p in ("config", "HEAD", "index")]
    with pytest.raises(RuntimeError):
        with select_files(repo, source, [wanted]) as (view, _):
            assert git(view, "rev-parse", "HEAD") == synthetic
            raise RuntimeError
    assert not view.exists()


def test_reject_nonliteral_paths_bad_tree_and_external_git(repo, tmp_path):
    git(repo, "update-index", "--add", "--cacheinfo", "160000",
        git(repo, "rev-parse", "HEAD").decode().strip(), "module.ts")
    git(repo, "commit", "-qm", "gitlink")
    for path in ("linked.ts", "module.ts", "invalid.py", "binary.ts", "large.ts",
                 "z inbox/*.ts", "/unused.py", "../unused.py", ".env.py", "x.d.ts",
                 "z inbox//a.ts", "build/x.ts", "README.md", "absent.ts", "foo\\bar.ts"):
        with pytest.raises(ValueError), select_files(repo, "HEAD", [path]):
            pytest.fail("selection must fail closed")
    for ref in ("--help", "HEAD:unused.py", "HEAD..main", "bad//tag", "unknown"):
        with pytest.raises(ValueError), select_files(repo, ref, ["unused.py"]):
            pytest.fail("invalid ref")
    outside = tmp_path / "other"
    outside.mkdir()
    (outside / ".git").write_text(f"gitdir: {repo / '.git'}\n")
    for root in (outside, repo / "z inbox"):
        with pytest.raises(ValueError), select_files(root, "HEAD", ["unused.py"]):
            pytest.fail("not an independent clone")
    (repo / ".git/objects/info/alternates").write_text(str(tmp_path))
    with pytest.raises(ValueError), select_files(repo, "HEAD", ["unused.py"]):
        pytest.fail("external object store")


def test_limits_and_no_hooks(repo, tmp_path):
    for i in range(33):
        (repo / f"p{i}.mts").write_bytes(b"x" * (128 * 1024))
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "sized")
    marker = tmp_path / "executed"
    hooks = repo / ".git/hooks"
    hooks.mkdir(exist_ok=True)
    for name in ("pre-commit", "post-checkout", "reference-transaction", "watch"):
        script = hooks / name
        script.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
        script.chmod(0o700)
    git(repo, "config", "core.fsmonitor", str(hooks / "watch"))
    for paths in ([], ["unused.py"] * 2, [f"p{i}.mts" for i in range(161)],
                  [f"p{i}.mts" for i in range(33)]):
        with pytest.raises(ValueError), select_files(repo, "HEAD", paths):
            pytest.fail("invalid scope")
    with select_files(repo, "HEAD", ["p0.mts", "z inbox/a.ts"]) as (view, _):
        assert len(git(view, "ls-tree", "-r", "HEAD").splitlines()) == 2
    assert not marker.exists()
