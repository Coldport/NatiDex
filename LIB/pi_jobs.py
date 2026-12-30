"""Runs the scripts in pi/ for the web UI, one at a time, and keeps their output."""
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PI = os.path.join(ROOT, "pi")
APP = os.path.join(PI, "dist", "natidex-pi-linux-arm64.tar.gz")
MODEL = os.path.join(PI, "dist", "model.tar.gz")

_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}|[0-9A-Fa-f:]*:[0-9A-Fa-f:.]+")
_USER = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,31}")
_hashes = {}


def target(user, host):
    if not _USER.fullmatch(user):
        raise ValueError("Enter the username you use on the Pi")
    if not _HOST.fullmatch(host):
        raise ValueError("Enter the Pi's name or IP address, such as raspberrypi.local")
    return f"{user}@{host}"


def script(name, *args):
    return [sys.executable, "-u", os.path.join(PI, name), *map(str, args)]


def check(where, port):
    res = subprocess.run(script("setup_pi.py", where, "--port", port, "--check"), capture_output=True, text=True,
                         stdin=subprocess.DEVNULL, cwd=ROOT, timeout=150)
    try:
        return json.loads(res.stdout)
    except ValueError:
        return {"state": "unreachable", "message": res.stderr.strip()[-300:] or "The check failed."}


def _sha256(path):
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    if key not in _hashes:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _hashes.clear()
        _hashes[key] = h.hexdigest()
    return _hashes[key]


def bundle():
    """What would be deployed: whether the app is built, and which model."""
    checkpoint = next((p for p in (os.path.join(ROOT, n) for n in ("best_model.pth", "species_model.pth"))
                       if os.path.isfile(p)), None)
    try:
        with open(os.path.join(PI, "dist", "model.json")) as f:
            made = json.load(f)
    except (OSError, ValueError):
        made = {}
    if not os.path.isfile(MODEL):
        made = {}
    return {"app": os.path.isfile(APP), "species": made.get("num_classes"), "exported": made.get("exported"),
            "has_model": bool(checkpoint or made),
            "new_model": bool(checkpoint) and made.get("checkpoint_sha256") != _sha256(checkpoint)}


class Runner:
    def __init__(self):
        self._lock = threading.Lock()
        self._proc = None
        self._stopping = False
        self.name, self.status, self.progress = None, "idle", None
        self.log = deque(maxlen=400)

    def state(self):
        return {"name": self.name, "status": self.status, "progress": self.progress, "log": list(self.log)}

    def start(self, name, commands, secret_env=None):
        """Run commands in order, stopping at the first failure. False if something is running."""
        with self._lock:
            if self.status == "running":
                return False
            self.name, self.status, self.progress, self._stopping = name, "running", None, False
            self.log.clear()
        threading.Thread(target=self._run, args=(commands, secret_env or {}), daemon=True).start()
        return True

    def _run(self, commands, secret_env):
        status = "failed"
        try:
            for command in commands:
                with self._lock:
                    if self._stopping:
                        break
                    self._proc = subprocess.Popen(
                        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding="utf-8", errors="replace", cwd=ROOT,
                        env={**os.environ, **secret_env}, start_new_session=os.name != "nt")
                for line in self._proc.stdout:
                    sent = re.fullmatch(r"Sending (\d+)%", line.strip())
                    self.progress = int(sent[1]) if sent else None
                    if not sent and line.strip():
                        self.log.append(line.rstrip())
                if self._proc.wait():
                    break
            else:
                status = "done"
        except OSError as e:
            self.log.append(str(e))
        finally:
            with self._lock:
                self._proc, self.progress = None, None
                self.status = "stopped" if self._stopping else status

    def stop(self):
        with self._lock:
            if self.status != "running":
                return
            self._stopping = True
            if self._proc:
                try:  # the script and the ssh or docker it started
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/T", "/F", "/PID", str(self._proc.pid)], capture_output=True)
                    else:
                        os.killpg(self._proc.pid, signal.SIGTERM)
                except OSError:
                    pass
