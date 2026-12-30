"""Export a trained checkpoint to the bundle the Pi runs: pi/dist/model.tar.gz

    python pi/export_model.py [--checkpoint best_model.pth]

Run this on the training PC. deploy.py also calls it when the checkpoint changes.
"""
import argparse
import contextlib
import datetime
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = HERE / "dist"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def find_checkpoint():
    return next((ROOT / n for n in ("best_model.pth", "species_model.pth") if (ROOT / n).is_file()), None)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bundled_checkpoint():
    """Hash of the checkpoint the existing bundle was made from, or None."""
    try:
        return json.loads((DIST / "model.json").read_text())["checkpoint_sha256"]
    except (OSError, ValueError, KeyError):
        return None


@contextlib.contextmanager
def packed(path):
    """A .tar.gz without timestamps, so unchanged contents give an unchanged file."""
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0, compresslevel=3) as gz, \
            tarfile.open(fileobj=gz, mode="w") as tar:
        yield tar


def add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size, info.mode = len(data), 0o644
    tar.addfile(info, io.BytesIO(data))


def pack_articles():
    """Bundle the offline Wikipedia articles. Separate from the model, as new ones arrive often."""
    DIST.mkdir(exist_ok=True)
    wiki, count = ROOT / "wiki", 0
    with packed(DIST / "wiki.tar.gz") as tar:
        for page in sorted(wiki.glob("*.json")):
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*", page.stem):
                continue
            add(tar, f"wiki/{page.name}", page.read_bytes())
            count += 1
            img = wiki / "img" / f"{page.stem}.jpg"
            if img.is_file():
                add(tar, f"wiki/img/{img.name}", img.read_bytes())
        if not count:
            add(tar, "wiki/none", b"")
    return count


def export(checkpoint):
    sys.path.insert(0, str(ROOT))
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # ONNX Runtime reports usage otherwise
    try:
        import numpy as np
        import onnxruntime as ort
        import torch
        from LIB.infer import _IMG_SIZE, _build_model
    except ImportError as e:
        sys.exit(f"Exporting needs the training environment ({e}).\n"
                 "Run: pip install -r requirements.txt -r pi/requirements-export.txt")

    print(f"Exporting {checkpoint}")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    n = ckpt["num_classes"]
    if "classes" in ckpt:
        labels = {str(i): c for i, c in enumerate(ckpt["classes"])}
    else:  # checkpoints saved before class names were stored inside them
        labels = json.loads((ROOT / "class_labels.json").read_text(encoding="utf-8"))
    if len(labels) != n:
        sys.exit(f"{checkpoint} has {n} classes but class_labels.json has {len(labels)}. "
                 "They come from different training runs.")
    model = _build_model(n)
    try:
        model.load_state_dict(ckpt["state_dict"])
    except RuntimeError:
        sys.exit(f"{checkpoint} was trained with an older model architecture. Use a newer checkpoint.")
    model.eval()

    DIST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp, "model.onnx")
        x = torch.randn(1, 3, _IMG_SIZE, _IMG_SIZE)
        torch.onnx.export(model, (x,), str(onnx_path), input_names=["input"], output_names=["output"],
                          opset_version=17, dynamo=False)
        with torch.no_grad():
            want = model(x).numpy()
        got = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
        diff = float(np.abs(want - got).max())
        if diff > 1e-2:
            sys.exit(f"The exported model disagrees with PyTorch (max difference {diff:.4f}).")
        print(f"  matches PyTorch (max difference {diff:.1e})")

        manifest = {"num_classes": n, "img_size": _IMG_SIZE, "mean": MEAN, "std": STD,
                    "exported": datetime.datetime.now().isoformat(timespec="minutes"),
                    "checkpoint_sha256": sha256(checkpoint)}
        species = set(labels.values())
        archive = Path(tmp, "model.tar.gz")
        with packed(archive) as tar:
            add(tar, "model/manifest.json", json.dumps(manifest, indent=2).encode())
            add(tar, "model/class_labels.json", json.dumps(labels).encode())
            names = ROOT / "common_names.json"
            if names.is_file():
                common = json.loads(names.read_text(encoding="utf-8"))
                add(tar, "model/common_names.json", json.dumps({k: v for k, v in common.items() if k in species}).encode())
            add(tar, "model/model.onnx", onnx_path.read_bytes())
        out = DIST / "model.tar.gz"
        out.write_bytes(archive.read_bytes())
        (DIST / "model.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {n} species)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path)
    a = p.parse_args()
    ck = a.checkpoint or find_checkpoint()
    if not ck or not ck.is_file():
        sys.exit("No checkpoint found. Train a model first.")
    export(ck)
