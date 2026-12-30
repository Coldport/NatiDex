"""Build the NatiDex Pi app: pi/dist/natidex-pi-linux-arm64.tar.gz

    python pi/build.py            # any PC or Mac with Docker running
    sh pi/build_here.sh           # on the device itself, any 64-bit ARM or Intel/AMD Linux

Docker Desktop includes ARM emulation; on a Linux PC you may need
`docker run --privileged --rm tonistiigi/binfmt --install arm64` once.
"""
import argparse
import hashlib
import io
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "dist"
ARCHIVE = "natidex-pi-linux-arm64.tar.gz"
ORT = "1.32.0"  # ONNX Runtime, which does the model maths
ORT_BUILDS = {  # machine: (name used by ONNX Runtime, our archive, checksum)
    "aarch64": ("aarch64", ARCHIVE, "81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939"),
    "x86_64": ("x64", "natidex-pi-linux-x64.tar.gz", "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503"),
}
PAGE = 0x4000  # Raspberry Pi 5 / CM5 kernels use 16 KB memory pages


def check_alignment(folder):
    """Libraries aligned for 4 KB pages build fine but refuse to load on a Pi 5."""
    bad = []
    for f in Path(folder).rglob("*"):
        if f.is_symlink() or not f.is_file():
            continue
        with open(f, "rb") as fh:
            if fh.read(4) != b"\x7fELF":
                continue
        out = subprocess.run(["readelf", "-lW", str(f)], capture_output=True, text=True, check=True).stdout
        aligns = [int(m, 16) for m in re.findall(r"^\s*LOAD\b.*\s(0x[0-9a-f]+)\s*$", out, re.M)]
        if aligns and min(aligns) < PAGE:
            bad.append(f.name)
    if bad:
        sys.exit("These libraries will not load on a Pi 5: " + ", ".join(bad))


def package(out_dir):
    if platform.system() != "Linux" or platform.machine() not in ORT_BUILDS:
        sys.exit("This step must run on 64-bit ARM or Intel/AMD Linux.")
    ort_name, archive, checksum = ORT_BUILDS[platform.machine()]
    here = "CARGO_TARGET_DIR" in os.environ  # started by build_here.sh
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = HERE / "app"
    target = Path(os.environ.get("CARGO_TARGET_DIR") or source / "target")
    if not here:
        subprocess.run(["cargo", "test", "--release", "--locked", "--quiet"], cwd=source, check=True)
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=source, check=True)

    name = f"onnxruntime-linux-{ort_name}-{ORT}"
    url = f"https://github.com/microsoft/onnxruntime/releases/download/v{ORT}/{name}.tgz"
    with urllib.request.urlopen(url) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != checksum:
        sys.exit("The ONNX Runtime download does not match its expected checksum.")

    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp, "app")
        app.mkdir()
        shutil.copy2(target / "release" / "natidex-pi", app)
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            for member, saved in ((f"lib/libonnxruntime.so.{ORT}", "libonnxruntime.so"),
                                  ("LICENSE", "onnxruntime-LICENSE"),
                                  ("ThirdPartyNotices.txt", "onnxruntime-notices.txt")):
                (app / saved).write_bytes(tar.extractfile(f"{name}/{member}").read())
        shutil.copy2(source / "assets" / "Inter-LICENSE.txt", app)
        if here:
            (app / "built-here").touch()
        elif platform.machine() == "aarch64":
            check_alignment(app)
        subprocess.run([app / "natidex-pi", "--version"], check=True)
        with tarfile.open(out_dir / archive, "w:gz") as tar:
            tar.add(app, arcname="app")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--package-here", metavar="DIR", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.package_here:
        return package(args.package_here)
    DIST.mkdir(exist_ok=True)
    try:
        subprocess.run(["docker", "build", "--platform", "linux/arm64",
                        "--output", f"type=local,dest={DIST}", str(HERE)], check=True)
    except FileNotFoundError:
        sys.exit("Docker is not installed. Install it, or build on the device with: deploy.py --build-on-device")
    except subprocess.CalledProcessError:
        sys.exit("The Docker build failed (see above). Is Docker running?")
    out = DIST / ARCHIVE
    print(f"Built {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
