"""SSH helpers shared by setup_pi.py and deploy.py. Uses the system's own ssh."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# A key used only for the Pi, made by setup_pi.py. It has no passphrase, so updates can run
# unattended; it gives access to the Pi and nothing else.
KEY = Path(os.environ.get("NATIDEX_SSH_KEY") or Path.home() / ".ssh" / "natidex_pi")


def ssh_command(target, port=22, identity=None, batch=False, extra=()):
    """The ssh argument list up to and including the target. batch=True never prompts."""
    cmd = ["ssh", "-p", str(port), "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", *extra]
    if batch:
        # accept-new: remember a Pi the first time, refuse if its identity later changes
        cmd += ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"]
    if identity:
        cmd += ["-i", str(identity)]
    elif KEY.is_file():
        # Naming one key turns off ssh's defaults, so name those as well
        for key in (KEY, *(Path.home() / ".ssh" / n for n in ("id_ed25519", "id_ecdsa", "id_rsa"))):
            if key.is_file():
                cmd += ["-i", str(key)]
    return cmd + ["--", target]


def explain(stderr):
    """(state, message) for a failed ssh connection."""
    text = stderr.lower()
    if "identification has changed" in text or "host key verification failed" in text:
        return "changed", ("This address now belongs to a different device than before. If you reinstalled the Pi, "
                           "run: ssh-keygen -R <address>, then connect again.")
    if "permission denied" in text or "too many authentication failures" in text:
        return "password", "This Pi needs its password once."
    if "connection closed by" in text or "connection reset by" in text or "not allowed at this time" in text:
        return "paused", "The Pi is not accepting connections right now. Wait a minute, then try again."
    if "could not resolve" in text or "name or service not known" in text or "nodename nor servname" in text:
        return "unreachable", "No device with that name was found. Check the name, or use the Pi's IP address."
    if "connection refused" in text:
        return "unreachable", "The device is there but SSH is off. Turn it on with raspi-config, under Interface Options."
    if "timed out" in text or "no route to host" in text or "host is down" in text:
        return "unreachable", "The Pi did not answer. Check that it is on and on the same network."
    lines = [line for line in stderr.strip().splitlines() if line.strip()]
    return "unreachable", lines[-1] if lines else "The connection failed."


def run_patiently(cmd, **kwargs):
    """subprocess.run for ssh. Newer Pis turn a computer away for up to a minute after a
    wrong password, so wait that out rather than reporting the Pi as unreachable."""
    for attempt in range(8):
        res = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
        if res.returncode != 255 or explain(res.stderr)[0] != "paused" or attempt == 7:
            return res
        if attempt == 0:
            print("The Pi is pausing sign-ins for a moment. Waiting", file=sys.stderr, flush=True)
        time.sleep(8)


def make_key():
    if not KEY.is_file():
        KEY.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "natidex", "-f", str(KEY)], check=True)
    return Path(f"{KEY}.pub").read_text().strip()


def install_key(target, port, password=None):
    """Log in with the password once and add our key. Without `password`, ssh asks in the terminal.

    Returns None on success, or an error message.
    """
    public = make_key()
    remote = ('umask 077; mkdir -p ~/.ssh; f=~/.ssh/authorized_keys; read -r k; touch "$f"; '
              'grep -qxF "$k" "$f" || { [ -z "$(tail -c1 "$f")" ] || echo >> "$f"; printf "%s\\n" "$k" >> "$f"; }')
    cmd = ssh_command(target, port, extra=[
        "-o", "PubkeyAuthentication=no", "-o", "PreferredAuthentications=password,keyboard-interactive",
        "-o", "NumberOfPasswordPrompts=1", "-o", "StrictHostKeyChecking=accept-new"]) + [remote]
    env = {k: v for k, v in os.environ.items() if k != "NATIDEX_SSH_PASSWORD"}
    if password is None:
        return None if subprocess.run(cmd, input=public + "\n", text=True, env=env).returncode == 0 else "Could not sign in."

    # ssh only takes a password from a terminal or a helper program. The helper reads it from
    # this one process's environment, so it is never on a command line or on disk.
    with tempfile.TemporaryDirectory() as tmp:
        if os.name == "nt":
            helper = Path(tmp, "askpass.cmd")
            helper.write_text(f'@"{sys.executable}" -c "import os; print(os.environ[\'NATIDEX_SSH_PASSWORD\'])"\r\n')
        else:
            helper = Path(tmp, "askpass")
            helper.write_text('#!/bin/sh\nprintf \'%s\\n\' "$NATIDEX_SSH_PASSWORD"\n')
            helper.chmod(0o700)
        env.update(NATIDEX_SSH_PASSWORD=password, SSH_ASKPASS=str(helper), SSH_ASKPASS_REQUIRE="force")
        env.setdefault("DISPLAY", ":0")
        res = run_patiently(cmd, input=public + "\n", env=env)
    if res.returncode == 0:
        return None
    state, message = explain(res.stderr)
    return "The password was not accepted, or the Pi does not allow password sign-in." if state == "password" else message
