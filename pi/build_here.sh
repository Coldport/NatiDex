#!/bin/sh
# Builds the NatiDex app on the device it will run on, for systems that the ready-made
# app does not fit. Any 64-bit ARM or Intel/AMD Linux. Prints the finished archive's path last.
# Everything it downloads or makes is in ~/.cache/natidex-build, which can be deleted.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$HOME/.cache/natidex-build
RUST=1.95
fail() { echo "$1" >&2; exit 1; }

[ "$(uname -s)" = Linux ] || fail "The app runs on Linux only."
ARCH=$(uname -m)
case "$ARCH" in aarch64|x86_64) ;; *) fail "This device is $ARCH. NatiDex needs 64-bit ARM or Intel/AMD.";; esac
[ "$(getconf LONG_BIT)" = 64 ] || fail "NatiDex needs a 64-bit system."
mkdir -p "$WORK"

cd "$HERE"
SOURCE=$(find app build.py -type f ! -name '._*' ! -path 'app/target/*' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
if [ "$(cat "$WORK/dist/source" 2>/dev/null)" = "$SOURCE" ]; then
  echo "app: already built on this device"
  ls "$WORK"/dist/natidex-pi-linux-*.tar.gz
  exit 0
fi

FREE=$(df -Pm "$WORK" | awk 'NR==2 {print $4}')
[ -d "$WORK/target" ] || [ "$FREE" -ge 3000 ] || fail "Building needs about 3 GB of free space. This device has $FREE MB."

missing() {
  for tool in cc ld readelf curl python3; do command -v $tool >/dev/null || return 0; done
  [ -z "$(find /usr/lib /usr/lib64 -name 'libclang*.so*' 2>/dev/null | head -1)" ]
}
if missing; then
  if command -v apt-get >/dev/null; then
    PACKAGES="gcc libc6-dev libclang-dev binutils curl ca-certificates python3"
    ADD="env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends $PACKAGES"; UPDATE="apt-get update -qq"
  elif command -v dnf >/dev/null; then
    ADD="dnf install -y -q gcc clang-libs clang-devel binutils curl ca-certificates python3"; UPDATE=true
  elif command -v pacman >/dev/null; then
    ADD="pacman -Sy --needed --noconfirm gcc clang binutils curl ca-certificates python"; UPDATE=true
  else
    fail "Install a C compiler, libclang, binutils, curl and Python 3 on the device, then try again."
  fi
  echo "Installing build tools"
  if [ "$(id -u)" = 0 ]; then SUDO=; elif sudo -n true 2>/dev/null; then SUDO="sudo -n"
  else fail "Build tools are missing. On the device, run: sudo $ADD"; fi
  { $SUDO $UPDATE && $SUDO $ADD; } >"$WORK/packages.log" 2>&1 || { tail -5 "$WORK/packages.log" >&2; fail "Build tools could not be installed."; }
fi

new_enough() {
  have=$(cargo --version 2>/dev/null | cut -d' ' -f2)
  [ -n "$have" ] && [ "$(printf '%s\n%s\n' "$RUST" "$have" | sort -V | head -1)" = "$RUST" ]
}
if ! new_enough; then
  # A private copy, so any Rust already on the device is left alone
  export RUSTUP_HOME="$WORK/rust/rustup" CARGO_HOME="$WORK/rust/cargo"
  PATH="$CARGO_HOME/bin:$PATH"
  if ! new_enough; then
    echo "Downloading Rust"
    url=https://static.rust-lang.org/rustup/dist/$ARCH-unknown-linux-gnu/rustup-init
    curl -fsSL --proto '=https' "$url" -o "$WORK/rustup-init"
    want=$(curl -fsSL --proto '=https' "$url.sha256" | cut -d' ' -f1)
    [ "$(sha256sum "$WORK/rustup-init" | cut -d' ' -f1)" = "$want" ] || fail "The Rust download is damaged. Try again."
    chmod +x "$WORK/rustup-init"
    "$WORK/rustup-init" -y -q --profile minimal --no-modify-path --default-toolchain stable 2>"$WORK/rust.log" >/dev/null \
      || { tail -5 "$WORK/rust.log" >&2; fail "Rust could not be installed."; }
    rm "$WORK/rustup-init"
  fi
fi

# Each compiler process can need over a gigabyte, so use fewer on small devices
JOBS=$(awk '/^MemTotal/ {print int($2 / 1500000)}' /proc/meminfo)
CORES=$(nproc)
[ "$JOBS" -le "$CORES" ] || JOBS=$CORES
[ "$JOBS" -ge 1 ] || JOBS=1
export CARGO_BUILD_JOBS="$JOBS" CARGO_TARGET_DIR="$WORK/target"
echo "Building the app on this device with $JOBS of $CORES cores. The first time is slow."
rm -rf "$WORK/dist"
python3 build.py --package-here "$WORK/dist"
echo "$SOURCE" > "$WORK/dist/source"
echo "Build files use $(du -sh "$WORK" | cut -f1) in $WORK. They make the next build faster and can be deleted."
ls "$WORK"/dist/natidex-pi-linux-*.tar.gz
