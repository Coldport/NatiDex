#!/bin/sh
# Installs or updates NatiDex from the archives next to this script. No sudo.
# Extra arguments are saved as settings, e.g.: sh install.sh --camera usb --autostart
set -eu
SRC=$(cd "$(dirname "$0")" && pwd)
ROOT=${NATIDEX_HOME:-$HOME/.local/share/natidex}
export NATIDEX_HOME="$ROOT"

if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != aarch64 ] || [ "$(getconf LONG_BIT)" != 64 ]; then
  echo "NatiDex needs 64-bit Raspberry Pi OS on a Raspberry Pi." >&2
  exit 1
fi

mkdir -p "$ROOT"
STAGE=$(mktemp -d "$ROOT/.stage.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT INT TERM

stage() { # component archive
  archive="$SRC/$2"
  [ -f "$archive" ] || return 0
  sum=$(sha256sum "$archive" | cut -d' ' -f1)
  if [ "$(cat "$ROOT/$1/.sha256" 2>/dev/null || true)" = "$sum" ]; then
    echo "$1: already up to date"
    return 0
  fi
  echo "$1: unpacking"
  tar -xzf "$archive" -C "$STAGE" --no-same-owner
  echo "$sum" > "$STAGE/$1/.sha256"
}
stage app natidex-pi-linux-arm64.tar.gz
stage model model.tar.gz

app="$ROOT/app"; [ ! -d "$STAGE/app" ] || app="$STAGE/app"
model="$ROOT/model"; [ ! -d "$STAGE/model" ] || model="$STAGE/model"
[ -x "$app/natidex-pi" ] || { echo "Missing natidex-pi-linux-arm64.tar.gz" >&2; exit 1; }
[ -f "$model/model.onnx" ] || { echo "Missing model.tar.gz" >&2; exit 1; }

# Prove the new version works on this machine before replacing the old one.
if [ -d "$STAGE/app" ] || [ -d "$STAGE/model" ]; then
  "$app/natidex-pi" check --model "$model" || { echo "Check failed; nothing was changed." >&2; exit 1; }
fi

for part in app model; do
  if [ -d "$STAGE/$part" ]; then
    [ ! -d "$ROOT/$part" ] || mv "$ROOT/$part" "$STAGE/$part.old"
    mv "$STAGE/$part" "$ROOT/$part"
  fi
done
"$ROOT/app/natidex-pi" setup "$@"
