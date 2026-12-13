#!/bin/bash
# No extra packages, network connections or installation required on the target Mac.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-dist}"
mkdir -p .build "$output"
runtime="$PWD/.build/runtime"
[[ -x "$runtime/bin/python3.12" ]] || ./scripts/build_runtime.sh
py="$runtime/bin/python3.12"
# Never bundle a developer's environment, caches, training examples or credentials.
if ! "$py" -B -c 'from nexo.weights import ready; raise SystemExit(not ready())'; then
    HF_HUB_DISABLE_TELEMETRY=1 "$py" -B -m nexo.weights
fi
weights=$("$py" -B -c 'from nexo.weights import WEIGHTS; print(WEIGHTS)')
stage=$(mktemp -d "$PWD/.build/app.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/Nexo Nodo.app"
resources="$app/Contents/Resources"
module="$resources/project/nexo"
model="$resources/project/.cache/$(basename "$weights")"
mkdir -p "$module" "$model" "$app/Contents/MacOS" "$stage/Nexo.iconset"

export COPYFILE_DISABLE=1
cp macos/Info.plist "$app/Contents/"
cp nexo/{__init__,desktop,worker,model,weights,node_location,region}.py "$module/"
cp "$weights/"{*.json,*.txt,model.safetensors} "$model/"
cp -R licenses "$resources/"
"$py" -B scripts/build_distil_page.py "$resources/Laboratorio.html"
cp -R "$runtime" "$resources/runtime"
chmod 755 "$resources/runtime"

xcrun swift macos/Icon.swift "$stage/Nexo.iconset"
iconutil --convert icns "$stage/Nexo.iconset" --output "$resources/Nexo.icns"
xcrun swiftc -O -target arm64-apple-macosx14.0 -parse-as-library macos/{PowerSession,Session,Contributions,Nexo}.swift \
    -o "$app/Contents/MacOS/NexoNodo"
# A local ad-hoc signature is not a Developer ID or notarization.
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict "$app"

ditto --norsrc --noextattr -c -k --keepParent "$app" "$stage/Nexo-Nodo.zip"
if [[ -e "$output/Nexo Nodo.app" ]]; then
    mv "$output/Nexo Nodo.app" "$stage/previous.app"
fi
mv "$app" "$output/"
mv "$stage/Nexo-Nodo.zip" "$output/"
(cd "$output" && shasum -a 256 Nexo-Nodo.zip > Nexo-Nodo.zip.sha256)
ls -lh "$output/Nexo-Nodo.zip"
