#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Build the SatScene Studio DMG on macOS." >&2
  exit 1
fi

for command_name in ditto git hdiutil iconutil lipo python3 sed SetFile sips swiftc uname xcrun; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "Required build tool not found: $command_name" >&2
    exit 1
  fi
done

VERSION="$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$ROOT_DIR/pyproject.toml" | head -n 1)"
if [[ -z "$VERSION" ]]; then
  echo "Could not read the package version from pyproject.toml." >&2
  exit 1
fi

HOST_ARCH="$(uname -m)"
case "$HOST_ARCH" in
  arm64|x86_64) ;;
  *)
    echo "Unsupported macOS build architecture: $HOST_ARCH" >&2
    exit 1
    ;;
esac

OUTPUT_PATH="${1:-$ROOT_DIR/dist/SatSceneStudio-${VERSION}-macos-${HOST_ARCH}.dmg}"
mkdir -p "$(dirname "$OUTPUT_PATH")"
OUTPUT_DIR="$(cd "$(dirname "$OUTPUT_PATH")" && pwd)"
OUTPUT_PATH="$OUTPUT_DIR/$(basename "$OUTPUT_PATH")"
if [[ -e "$OUTPUT_PATH" ]]; then
  echo "Refusing to overwrite existing output: $OUTPUT_PATH" >&2
  exit 1
fi

STAGING_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/satscene-dmg.XXXXXX")"
MOUNT_POINT="$STAGING_ROOT/mount"
MOUNTED=0
cleanup() {
  if [[ "$MOUNTED" -eq 1 ]]; then
    hdiutil detach "$MOUNT_POINT" >/dev/null 2>&1 || true
  fi
  rm -rf "$STAGING_ROOT"
}
trap cleanup EXIT

python3 -m venv "$STAGING_ROOT/uv-venv"
"$STAGING_ROOT/uv-venv/bin/python" -m pip install \
  --disable-pip-version-check \
  --require-hashes \
  --no-deps \
  --requirement "$ROOT_DIR/requirements-uv.lock"
UV_EXECUTABLE="$STAGING_ROOT/uv-venv/bin/uv"
UV_VERSION="$("$UV_EXECUTABLE" --version | awk '{print $2}')"
if [[ "$UV_VERSION" != "0.14.0" ]]; then
  echo "Expected verified uv 0.14.0, found $UV_VERSION." >&2
  exit 1
fi
UV_ARCHS="$(lipo -archs "$UV_EXECUTABLE")"
if [[ " $UV_ARCHS " != *" $HOST_ARCH "* ]]; then
  echo "The verified uv executable does not support this Mac's architecture ($HOST_ARCH)." >&2
  exit 1
fi

IMAGE_ROOT="$STAGING_ROOT/image"
INSTALLER_APP="$IMAGE_ROOT/Install SatScene Studio.app"
CONTENTS="$INSTALLER_APP/Contents"
RESOURCES="$CONTENTS/Resources"
mkdir -p "$CONTENTS/MacOS" "$RESOURCES"
SOURCE_ROOT="$RESOURCES/SatSceneStudio"
mkdir -p "$SOURCE_ROOT"

ICONSET="$STAGING_ROOT/SatSceneStudio.iconset"
ICON_PNG="$STAGING_ROOT/SatSceneStudio.png"
ICON_FILE="$STAGING_ROOT/SatSceneStudio.icns"
mkdir -p "$ICONSET"
sips -s format png "$ROOT_DIR/src/webapp/static/favicon.svg" --out "$ICON_PNG" >/dev/null
for size in 16 32 128 256 512; do
  sips -z "$size" "$size" "$ICON_PNG" \
    --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
  doubled_size="$((size * 2))"
  sips -z "$doubled_size" "$doubled_size" "$ICON_PNG" \
    --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil --convert icns --output "$ICON_FILE" "$ICONSET"
cp "$ICON_FILE" "$RESOURCES/SatSceneStudio.icns"
cp -L "$UV_EXECUTABLE" "$RESOURCES/uv"
chmod +x "$RESOURCES/uv"

python3 - "$ROOT_DIR" "$SOURCE_ROOT" <<'PY'
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
destination = Path(sys.argv[2]).resolve()
tracked = subprocess.run(
    ["git", "-C", str(root), "ls-files", "-z"],
    check=True,
    stdout=subprocess.PIPE,
).stdout.split(b"\0")
tracked = {item for item in tracked if item}
# Keep local DMG builds usable before the installer helper is added to Git.
installer_module = b"src/satscene/installer_models.py"
for item in (installer_module, b"requirements-installer.lock"):
    if (root / item.decode("utf-8")).is_file():
        tracked.add(item)
included_directories = {"configs", "runs", "src"}
included_files = {
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "requirements-installer.lock",
}

for item in sorted(tracked):
    relative = Path(item.decode("utf-8"))
    if relative.parts[0] not in included_directories and str(relative) not in included_files:
        continue
    source = root / relative
    if not source.is_file() and not source.is_symlink():
        continue
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink():
        target.symlink_to(source.readlink())
    else:
        shutil.copy2(source, target)
PY
ditto "$ROOT_DIR/packaging/macos/SatSceneDesktop.app" "$RESOURCES/SatSceneDesktop.app"
chmod +x "$RESOURCES/SatSceneDesktop.app/Contents/MacOS/SatSceneStudio"
mkdir -p "$RESOURCES/SatSceneDesktop.app/Contents/Resources"
cp "$ICON_FILE" "$RESOURCES/SatSceneDesktop.app/Contents/Resources/SatSceneStudio.icns"
sed "s/__VERSION__/$VERSION/g" \
  "$ROOT_DIR/packaging/macos/SatSceneDesktop.app/Contents/Info.plist" \
  > "$RESOURCES/SatSceneDesktop.app/Contents/Info.plist"

SDK_PATH="$(xcrun --sdk macosx --show-sdk-path)"
swiftc \
  -O \
  -parse-as-library \
  -sdk "$SDK_PATH" \
  -target "${HOST_ARCH}-apple-macos12.0" \
  -framework AppKit \
  -o "$CONTENTS/MacOS/SatSceneInstaller" \
  "$ROOT_DIR/packaging/macos/SatSceneInstaller.swift"
chmod +x "$CONTENTS/MacOS/SatSceneInstaller"

sed "s/__VERSION__/$VERSION/g" \
  "$ROOT_DIR/packaging/macos/Installer-Info.plist" \
  > "$CONTENTS/Info.plist"

RW_IMAGE="$STAGING_ROOT/SatSceneStudio-rw.dmg"
hdiutil create \
  -volname "SatScene Studio" \
  -srcfolder "$IMAGE_ROOT" \
  -format UDRW \
  "$RW_IMAGE"
mkdir -p "$MOUNT_POINT"
hdiutil attach -nobrowse -mountpoint "$MOUNT_POINT" "$RW_IMAGE" >/dev/null
MOUNTED=1
cp "$ICON_FILE" "$MOUNT_POINT/.VolumeIcon.icns"
SetFile -a C "$MOUNT_POINT"
SetFile -a V "$MOUNT_POINT/.VolumeIcon.icns"
hdiutil detach "$MOUNT_POINT" >/dev/null
MOUNTED=0
hdiutil convert "$RW_IMAGE" -format UDZO -o "$OUTPUT_PATH"

printf 'Created SatScene Studio installer: %s\n' "$OUTPUT_PATH"
