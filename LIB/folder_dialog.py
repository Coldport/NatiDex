"""Opens the operating system's own folder chooser on this computer."""
import os
import shutil
import subprocess
import sys
import threading

_open = threading.Lock()  # one dialog at a time

_MAC = '''on run argv
    tell me to activate
    set startFolder to POSIX file (item 2 of argv) as alias
    return POSIX path of (choose folder with prompt (item 1 of argv) default location startFolder)
end run'''

# The invisible top-most owner keeps the dialog in front of the browser
_WINDOWS = '''Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$owner = New-Object System.Windows.Forms.Form -Property @{TopMost = $true}
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = $env:NATIDEX_TITLE
$dialog.SelectedPath = $env:NATIDEX_START
if ($dialog.ShowDialog($owner) -eq 'OK') { [Console]::Out.Write($dialog.SelectedPath) } else { exit 1 }'''


class Unavailable(Exception):
    """There is no folder chooser to open here, or it failed to open."""


def _command(title, start):
    if sys.platform == "darwin":
        return ["osascript", "-e", _MAC, title, start]
    if os.name == "nt":
        return ["powershell", "-NoProfile", "-STA", "-Command", _WINDOWS]
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        if shutil.which("zenity"):
            return ["zenity", "--file-selection", "--directory", f"--title={title}",
                    f"--filename={os.path.join(start, '')}"]
        if shutil.which("kdialog"):
            return ["kdialog", "--title", title, "--getexistingdirectory", start]
    raise Unavailable("No folder window is available on this system")


def choose_folder(title, start):
    """Return the chosen folder, or None if the person cancelled. `start` must exist."""
    command = _command(title, start)
    if not _open.acquire(blocking=False):
        raise Unavailable("A folder window is already open")
    try:
        res = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=600,
                             env={**os.environ, "NATIDEX_TITLE": title, "NATIDEX_START": start})
    except subprocess.TimeoutExpired:
        return None
    except OSError as e:
        raise Unavailable(str(e))
    finally:
        _open.release()
    path = res.stdout.strip("\r\n")
    if res.returncode == 0 and path:
        return path if os.path.dirname(path) == path else path.rstrip("/\\")
    # Cancelling is exit code 1 everywhere; on a Mac, real failures share it but lack -128
    if res.returncode == 1 and (sys.platform != "darwin" or "-128" in res.stderr):
        return None
    raise Unavailable(res.stderr.strip() or "The folder window could not be opened")
