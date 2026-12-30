"""Prepare a Raspberry Pi for NatiDex over SSH. Run once per Pi; safe to repeat.

    python pi/setup_pi.py pi@hackberry.local

Asks for the Pi's password once to install an SSH key, then checks the system and
installs what the Pi camera needs. Afterwards: python pi/deploy.py pi@hackberry.local
"""
import argparse
import json
import os
import re
import subprocess
import sys

from remote import explain, install_key, run_patiently, ssh_command

CHECK = r"""
echo "arch=$(uname -m)"
echo "bits=$(getconf LONG_BIT)"
echo "libc=$(getconf GNU_LIBC_VERSION 2>/dev/null)"
echo "os=$(. /etc/os-release 2>/dev/null; echo "$PRETTY_NAME")"
echo "model=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null)"
echo "free_mb=$(df -Pm "$HOME" | awk 'NR==2 {print $4}')"
root="$HOME/.local/share/natidex"
if [ -x "$root/app/natidex-pi" ]; then
  echo "version=$("$root/app/natidex-pi" --version 2>/dev/null)"
  echo "config=$(tr -d '\n' < "$root/config.json" 2>/dev/null)"
  [ -f "$root/app/built-here" ] && echo "built_here=yes"
  pgrep -x natidex-pi >/dev/null && echo "running=yes"
  "$root/app/natidex-pi" cameras 2>/dev/null | grep -E '^(pi:|/dev/)' | sed 's/^/camera=/'
fi
"""

PREPARE = r"""
can_sudo() { sudo -n true 2>/dev/null; }
install() { # what-it-is-for command package
  if command -v "$2" >/dev/null; then echo "$1: present"; return; fi
  echo "$1: installing"
  if command -v apt-get >/dev/null; then
    [ -n "${updated:-}" ] || { can_sudo && sudo -n apt-get update -qq >/dev/null 2>&1; updated=1; }
    add="env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq"
  elif command -v dnf >/dev/null; then add="dnf install -y -q"
  else add="pacman -S --needed --noconfirm"; fi
  if can_sudo && sudo -n $add "$3" >/dev/null 2>&1; then
    echo "$1: installed"
  else
    echo "$1: could not be installed. Add the package $3 on the device yourself."
  fi
}
if command -v rpicam-vid >/dev/null || grep -qa "Raspberry Pi" /proc/device-tree/model 2>/dev/null; then
  install "Pi camera support" rpicam-vid rpicam-apps
else
  echo "Pi camera support: skipped, as this is not a Raspberry Pi. USB cameras work without it."
fi
install "Photo chooser" zenity zenity
if ! id -nG | grep -qw video; then
  if can_sudo && sudo -n usermod -aG video "$(id -un)"; then
    echo "Gave $(id -un) access to cameras. Restart the Pi once for this to take effect."
  else
    echo "To allow camera access, run on the Pi: sudo usermod -aG video $(id -un)"
  fi
fi
"""


def check(target, port=22, identity=None):
    """What the Pi is and what it has. `state`: ready, password, changed, unreachable or unsupported."""
    try:
        res = run_patiently(ssh_command(target, port, identity, batch=True) + ["sh -s"], input=CHECK, timeout=60)
    except FileNotFoundError:
        return {"state": "unreachable", "message": "This computer has no ssh program. Install the OpenSSH client."}
    except subprocess.TimeoutExpired:
        return {"state": "unreachable", "message": "The Pi stopped answering."}
    if res.returncode == 255:
        state, message = explain(res.stderr)
        return {"state": state, "message": message}
    pairs = [line.split("=", 1) for line in res.stdout.splitlines() if "=" in line]
    info = {k: v for k, v in pairs if k != "camera"}
    out = {"state": "ready", "message": "", "os": info.get("os", ""), "model": info.get("model", ""),
           "version": info.get("version"), "running": info.get("running") == "yes",
           "cameras": [v.split(None, 1) for k, v in pairs if k == "camera"], "config": {}}
    try:
        out["config"] = json.loads(info.get("config") or "{}")
    except ValueError:
        pass
    libc = re.fullmatch(r"glibc (\d+)\.(\d+)", info.get("libc", ""))
    # The ready-made app is for 64-bit ARM, on systems at least as new as the one that builds it
    out["prebuilt"] = info.get("arch") == "aarch64" and bool(libc) and (int(libc[1]), int(libc[2])) >= (2, 36)
    out["built_here"] = info.get("built_here") == "yes"
    if info.get("arch") not in ("aarch64", "x86_64") or info.get("bits") != "64" or not libc:
        out.update(state="unsupported", message="NatiDex needs a 64-bit ARM or Intel/AMD Linux system, such as "
                                                "64-bit Raspberry Pi OS, Debian, Ubuntu, Fedora or Arch.")
    elif info.get("free_mb", "").isdigit() and int(info["free_mb"]) < 700:
        out["message"] = f"Only {info['free_mb']} MB is free on the Pi. NatiDex needs about 700 MB."
    return out


def main():
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("host", help="user@address of the Pi")
    p.add_argument("--port", type=int, default=22, help="SSH port")
    p.add_argument("--check", action="store_true", help="only look, and print the result as JSON")
    args = p.parse_args()

    found = check(args.host, args.port)
    if args.check:
        print(json.dumps(found))
        return
    if found["state"] == "password":
        print("Signing in with the password to install an SSH key")
        error = install_key(args.host, args.port, os.environ.pop("NATIDEX_SSH_PASSWORD", None))
        if error:
            sys.exit(error)
        found = check(args.host, args.port)
        if found["state"] == "password":
            sys.exit("The key was installed, but the Pi still refuses it. Check PubkeyAuthentication in its SSH settings.")
        print("SSH key installed. The password is no longer needed.")
    if found["state"] != "ready":
        sys.exit(found["message"])
    print(f"Connected to {found['model'] or args.host}, {found['os']}")
    if found["message"]:
        print(found["message"])
    code = subprocess.run(ssh_command(args.host, args.port, batch=True) + ["sh -s"], input=PREPARE, text=True).returncode
    if code:
        sys.exit("Setup did not finish.")
    print("The Pi is ready")


if __name__ == "__main__":
    main()
