"""Install or update NatiDex on a Raspberry Pi, over SSH or locally.

    python pi/deploy.py pi@hackberry.local     # from the PC, over SSH
    python pi/deploy.py --local                # on the Pi itself

Re-exports the model if the checkpoint changed, then sends only the parts that
differ from what the Pi already has. Run setup_pi.py first to avoid typing passwords. Settings after `--` are saved on the Pi and
kept across updates:

    python pi/deploy.py pi@hackberry.local -- --camera usb --lan --autostart
"""
import argparse
import io
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build import ARCHIVE, DIST  # noqa: E402
from remote import ssh_command  # noqa: E402
from export_model import bundled_checkpoint, export, find_checkpoint, pack_articles, sha256  # noqa: E402

PARTS = {"app": ARCHIVE, "model": "model.tar.gz", "wiki": "wiki.tar.gz"}
REMOTE = ".cache/natidex-deploy"
BUILD = ".cache/natidex-build"


def write_installer():
    # LF endings even if git checked the script out with CRLF on Windows
    text = (HERE / "install.sh").read_bytes().replace(b"\r\n", b"\n")
    DIST.mkdir(exist_ok=True)
    (DIST / "install.sh").write_bytes(text)
    return text


class Progress:
    """Passes writes through to ssh, reporting every few percent."""

    def __init__(self, out, total):
        self.out, self.total, self.sent, self.shown = out, total, 0, -5

    def write(self, data):
        self.out.write(data)
        self.sent += len(data)
        percent = min(100, self.sent * 100 // self.total)
        if self.total > 1e6 and percent >= self.shown + 5:
            self.shown = percent
            print(f"Sending {percent}%")
        return len(data)


def build_on_device(ssh):
    """Send the source and compile it there."""
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        for path in [HERE / "build.py", HERE / "build_here.sh", *sorted((HERE / "app").rglob("*"))]:
            name = path.relative_to(HERE)
            if path.is_file() and not path.name.startswith("._") and name.parts[:2] != ("app", "target"):
                info = tarfile.TarInfo(name.as_posix())
                body = path.read_bytes()
                if path.suffix == ".sh":
                    body = body.replace(b"\r\n", b"\n")
                info.size, info.mtime = len(body), int(path.stat().st_mtime)
                tar.addfile(info, io.BytesIO(body))
    print("app: sending the source code")
    unpack = f"rm -rf {BUILD}/src && mkdir -p {BUILD}/src && tar -xzf - -C {BUILD}/src"
    if subprocess.run(ssh + [unpack], input=data.getvalue()).returncode:
        sys.exit("Could not send the source code.")
    # Our end of stdin closes if this script is stopped; the device then stops building too
    command = ("exec 3<&0; (cat <&3 >/dev/null; kill -TERM 0) >/dev/null 2>&1 & watch=$!; "
               f"sh {BUILD}/src/build_here.sh 2>&1 </dev/null; code=$?; kill $watch; exit $code")
    proc = subprocess.Popen(ssh + [command], stdin=subprocess.PIPE)
    if proc.wait():
        sys.exit("The app could not be built on the device.")


def deploy_ssh(args, settings, installer):
    ssh = ssh_command(args.host, args.port, args.identity, args.batch)

    if args.build_on_device:
        build_on_device(ssh)
    query = "uname -m; " + "; ".join(f"echo {p}=$(cat .local/share/natidex/{p}/.sha256 2>/dev/null)" for p in PARTS)
    res = subprocess.run(ssh + [query], stdout=subprocess.PIPE, text=True)
    if res.returncode:
        sys.exit(f"Could not connect to {args.host}.")
    have = dict(line.split("=", 1) for line in res.stdout.splitlines() if "=" in line)

    if not args.build_on_device and res.stdout.split("\n")[0] != "aarch64":
        sys.exit("The ready-made app is only for 64-bit ARM. Choose to build it on the device (--build-on-device).")

    send = []
    for part, name in PARTS.items():
        path = DIST / name
        if not path.is_file() or part == "app" and args.build_on_device:
            continue
        if have.get(part) == sha256(path):
            print(f"{part}: already up to date")
        else:
            print(f"{part}: sending {path.stat().st_size / 1e6:.1f} MB")
            send.append(path)

    # One connection carries the files and runs the installer (fewer password prompts).
    built = f"cp {BUILD}/dist/natidex-pi-linux-*.tar.gz {REMOTE}/ && " if args.build_on_device else ""
    command = (f"rm -rf {REMOTE} && mkdir -p {REMOTE} && {built}tar -xf - -C {REMOTE} && "
               f"sh {REMOTE}/install.sh {shlex.join(settings)}; code=$?; rm -rf {REMOTE}; exit $code")
    proc = subprocess.Popen(ssh + [command], stdin=subprocess.PIPE)
    try:
        size = len(installer) + sum(path.stat().st_size for path in send)
        with tarfile.open(fileobj=Progress(proc.stdin, size), mode="w|") as tar:
            info = tarfile.TarInfo("install.sh")
            info.size = len(installer)
            tar.addfile(info, io.BytesIO(installer))
            for path in send:
                tar.add(path, arcname=path.name)
        proc.stdin.close()
    except OSError:
        pass  # the exit code below says what went wrong
    return proc.wait()


def main():
    sys.stdout.reconfigure(line_buffering=True)  # keep order with the installer's output
    argv, settings = sys.argv[1:], []
    if "--" in argv:
        cut = argv.index("--")
        argv, settings = argv[:cut], argv[cut + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("host", nargs="?", help="user@address of the Pi")
    p.add_argument("--local", action="store_true", help="install on this machine")
    p.add_argument("--port", type=int, default=22, help="SSH port")
    p.add_argument("--identity", help="SSH private key file")
    p.add_argument("--batch", action="store_true", help="never ask for anything; fail instead")
    p.add_argument("--build-on-device", action="store_true",
                   help="compile the app on the device, for other systems or processors than 64-bit Raspberry Pi OS")
    p.add_argument("--checkpoint", type=Path, help="model to deploy (default: best_model.pth)")
    p.add_argument("--no-export", action="store_true", help="use the existing model bundle as it is")
    p.add_argument("--no-wiki", action="store_true", help="do not send offline articles")
    args = p.parse_args(argv)
    if bool(args.host) == args.local:
        p.error("give either user@address or --local")

    if args.checkpoint and not args.checkpoint.is_file():
        p.error(f"{args.checkpoint} does not exist")
    checkpoint = args.checkpoint or find_checkpoint()
    if checkpoint and not args.no_export:
        # On the Pi there is no PyTorch, so a bundle copied there is used unchanged.
        stale = bundled_checkpoint() != sha256(checkpoint)
        if stale and not (args.local and (DIST / PARTS["model"]).is_file()):
            export(checkpoint)
    if args.no_wiki:
        PARTS.pop("wiki")
    elif not (args.local and (DIST / PARTS["wiki"]).is_file()):
        print(f"Offline articles: {pack_articles()}")
    for part, name in PARTS.items():
        if part == "app" and args.build_on_device:
            continue
        if not (DIST / name).is_file():
            hint = "python pi/build.py" if name == ARCHIVE else "python pi/export_model.py"
            sys.exit(f"pi/dist/{name} is missing. Create it with: {hint}")

    installer = write_installer()
    if args.local:
        if args.build_on_device:
            subprocess.run(["sh", str(HERE / "build_here.sh")], check=True)
            for path in (Path.home() / BUILD / "dist").glob("natidex-pi-linux-*.tar.gz"):
                shutil.copy(path, DIST)
        code = subprocess.call(["sh", str(DIST / "install.sh"), *settings])
    else:
        code = deploy_ssh(args, settings, installer)
    sys.exit(code)


if __name__ == "__main__":
    main()
