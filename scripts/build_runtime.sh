#!/bin/bash
# Build the self-contained Apple Silicon interpreter used by the macOS app.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
    echo "Compilá el paquete en una Mac con Apple Silicon." >&2
    exit 1
fi

release=20261211
python_sha=3bd0bed8be496ce15ab7cd4e6d0426a43d72c238c3e101a618f078b8204ce937
licenses_sha=edefda057867264524659d0d57e0e2870a865836d03eebfb5e8dbadb960bf242
wheels_sha=a0d82d9b8fa6f6ffb296411948b7001c0a5dd5a94054c5c02f4768e28fb0f56d

mkdir -p .build
stage=$(mktemp -d "$PWD/.build/runtime.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT

fetch_archive() {
    local url="$1" archive="$2" digest="$3"
    if [[ ! -f "$archive" ]]; then
        curl --fail --location --silent --show-error --retry 3 --proto '=https' \
            --output "$stage/archive.tmp" "$url"
        printf '%s  %s\n' "$digest" "$stage/archive.tmp" | shasum -a 256 --check
        mv "$stage/archive.tmp" "$archive"
    fi
    printf '%s  %s\n' "$digest" "$archive" | shasum -a 256 --check
}

fetch_archive "https://github.com/astral-sh/python-build-standalone/releases/download/$release/cpython-3.12.16%2B$release-aarch64-apple-darwin-install_only_stripped.tar.gz" \
    ".build/cpython-$release.tar.gz" "$python_sha"
fetch_archive "https://codeload.github.com/astral-sh/python-build-standalone/tar.gz/refs/tags/$release" \
    ".build/licenses-$release.tar.gz" "$licenses_sha"

target="$stage/runtime"
mkdir -p "$target/licenses"
tar -xzf ".build/cpython-$release.tar.gz" --strip-components=1 -C "$target"
tar -xzf ".build/licenses-$release.tar.gz" --strip-components=1 -C "$target/licenses" \
    "python-build-standalone-$release/LICENSE*"

# Select one pinned set of wheels even when the builder runs newer macOS.
python="$target/bin/python3.12"
packages="$target/lib/python3.12/site-packages"
wheels="$PWD/.build/wheels-$wheels_sha"
pip_cmd=("$python" -I -B -m pip --isolated --disable-pip-version-check)
options=(--no-deps --only-binary=:all: --platform macosx_14_0_arm64 -r requirements.txt)
if [[ ! -d "$wheels" ]]; then
    "${pip_cmd[@]}" download -q --dest "$stage/wheels" "${options[@]}"
    mv "$stage/wheels" "$wheels"
fi
actual=$(cd "$wheels" && shasum -a 256 *.whl | LC_ALL=C sort | shasum -a 256 | cut -d ' ' -f 1)
if [[ "$actual" != "$wheels_sha" ]]; then
    echo "Cambió el conjunto de paquetes para macOS 14 arm64. Verificá los archivos en $wheels." >&2
    exit 1
fi
"${pip_cmd[@]}" install -q --no-index --find-links="$wheels" --no-compile --target="$packages" "${options[@]}"
"${pip_cmd[@]}" check

# pip generates CLI shims whose shebangs contain the builder's absolute path.
# Keep the interpreter and libraries, including package license and metadata files.
find "$target/bin" -mindepth 1 -maxdepth 1 ! -name python3.12 -delete
rm -rf "$packages/bin" "$target/lib/pkgconfig" "$target/share/man" "$target/include"
find "$packages" -name direct_url.json -delete
find "$target" -type d -name __pycache__ -prune -exec rm -rf {} +

HF_HUB_OFFLINE=1 "$python" -I -B - <<'PY'
import platform
import sys
from pathlib import Path

import httpx
import mlx.core as mx
import mlx_lm
import numpy
import pydantic

root = Path(sys.executable).resolve().parents[1]
assert platform.machine() == "arm64"
assert all(Path(module.__file__).resolve().is_relative_to(root)
           for module in (httpx, mx, mlx_lm, numpy, pydantic))
assert mx.metal.is_available() and mx.sum(mx.arange(4)).item() == 6
PY
if [[ -d .build/runtime ]]; then
    mv .build/runtime "$stage/previous"
fi
mv "$target" .build/runtime
echo "Intérprete listo en .build/runtime/bin/python3.12"
