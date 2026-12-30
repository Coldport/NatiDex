"""Batch loader backed by native/imageops.cpp.

Compiles the C++ once per computer and source version. available() is False when there is
no compiler, and training then uses the slower pure-Python loader.
"""
import ctypes
import hashlib
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native")
_SOURCE = os.path.join(_DIR, "imageops.cpp")
_lib = None
_tried = False


class _Augment(ctypes.Structure):
    _fields_ = ([(n, ctypes.c_int32) for n in ("enabled", "flip_x", "flip_y", "grey")]
                + [(n, ctypes.c_float) for n in ("radians", "brightness", "contrast", "saturation", "hue")]
                + [(n, ctypes.c_int32) for n in ("erase_x", "erase_y", "erase_w", "erase_h")])


def _compilers():
    for name in (os.environ.get("CXX"), "clang++", "g++", "c++"):
        if name and shutil.which(name):
            yield [shutil.which(name)]
    try:
        import ziglang  # noqa: F401  (pip install ziglang: a compiler for any system)
        yield [sys.executable, "-m", "ziglang", "c++"]
    except ImportError:
        pass


def _build():
    with open(_SOURCE, "rb") as f:
        key = hashlib.sha256(f.read() + platform.node().encode()).hexdigest()[:12]
    ext = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
    folder = os.path.join(_DIR, "build")
    target = os.path.join(folder, f"imageops-{platform.machine().lower()}-{key}.{ext}")
    if os.path.isfile(target):
        return target
    os.makedirs(folder, exist_ok=True)
    flags = ["-O3", "-std=c++17", "-shared", "-fno-math-errno", "-ffast-math"]
    if sys.platform != "win32":
        flags.append("-fPIC")
    problem = "no C++ compiler found (try: pip install ziglang)"
    for compiler in _compilers():
        # Tune for this processor if the compiler can, otherwise build a generic version
        for tune in (["-mcpu=native"] if platform.machine().lower() in ("arm64", "aarch64") else ["-march=native"], []):
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                out = os.path.join(tmp, f"out.{ext}")
                try:
                    res = subprocess.run([*compiler, *flags, *tune, _SOURCE, "-o", out],
                                         capture_output=True, text=True, timeout=300)
                except (OSError, subprocess.TimeoutExpired) as e:
                    problem = str(e)
                    continue
                if res.returncode == 0 and os.path.isfile(out):
                    os.replace(out, target)
                    return target
                problem = res.stderr.strip()[-400:]
    raise RuntimeError(problem)


def available():
    global _lib, _tried
    if not _tried:
        _tried = True
        try:
            lib = ctypes.CDLL(_build())
            lib.prepare.restype = ctypes.c_int
            lib.prepare.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            _lib = lib
        except Exception as e:
            print(f"[NatiDex] C++ photo loader unavailable, using the Python one: {e}")
    return _lib is not None


def _decode(path):
    """Interleaved RGB bytes, shape (h, w, 3). Raises if the file is not a readable image."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] == b"\xff\xd8":
        try:
            from torchvision.io import ImageReadMode, decode_jpeg
            pixels = decode_jpeg(torch.frombuffer(bytearray(data), dtype=torch.uint8), mode=ImageReadMode.RGB)
            return pixels.permute(1, 2, 0).contiguous().numpy()
        except (ImportError, RuntimeError):
            pass  # unusual colour formats and damaged files: let Pillow decide
    with Image.open(path) as im:
        return np.ascontiguousarray(im.convert("RGB"))


def _random_augment(size):
    """Same ranges as the torchvision transforms in train.py."""
    a = _Augment(enabled=1, flip_x=random.random() < 0.5, flip_y=random.random() < 0.1,
                 grey=random.random() < 0.05, radians=math.radians(random.uniform(-20, 20)),
                 brightness=random.uniform(0.7, 1.3), contrast=random.uniform(0.7, 1.3),
                 saturation=random.uniform(0.8, 1.2), hue=random.uniform(-0.05, 0.05) * 2 * math.pi)
    if random.random() < 0.2:
        for _ in range(10):
            area = random.uniform(0.02, 0.15) * size * size
            ratio = math.exp(random.uniform(math.log(0.3), math.log(3.3)))
            h, w = round(math.sqrt(area * ratio)), round(math.sqrt(area / ratio))
            if h < size and w < size:
                a.erase_x, a.erase_y = random.randint(0, size - w), random.randint(0, size - h)
                a.erase_w, a.erase_h = w, h
                break
    return a


class FastLoader:
    """Yields (images, labels) like a DataLoader. Unreadable photos are left out."""

    def __init__(self, samples, batch_size, size, mean, std, train, pin_memory=False, threads=None, prefetch=3):
        if not available():
            raise RuntimeError("the C++ photo loader is not available")
        self.samples, self.batch_size, self.size, self.train = samples, batch_size, size, train
        self.pin_memory, self.prefetch = pin_memory, prefetch
        self.threads = threads or max(2, (os.cpu_count() or 4) - 2)  # leave room for the server
        self._mean, self._std = np.array(mean, np.float32), np.array(std, np.float32)

    def __len__(self):
        n = len(self.samples) / self.batch_size
        return int(n) if self.train else math.ceil(n)  # training drops the last partial batch

    def _prepare(self, sample, out):
        try:
            pixels = _decode(sample[0])
            aug = ctypes.byref(_random_augment(self.size)) if self.train else None
            return _lib.prepare(pixels.ctypes.data, pixels.shape[0], pixels.shape[1], self.size,
                                self._mean.ctypes.data, self._std.ctypes.data, aug, out) == 0
        except Exception:
            return False

    def __iter__(self):
        order = list(range(len(self.samples)))
        if self.train:
            random.shuffle(order)
        batches = (order[i * self.batch_size:(i + 1) * self.batch_size] for i in range(len(self)))
        stride = 3 * self.size * self.size * 4
        pool = ThreadPoolExecutor(self.threads, thread_name_prefix="photos")
        waiting = deque()

        def submit():
            ids = next(batches, None)
            if ids is not None:
                images = torch.empty(len(ids), 3, self.size, self.size, pin_memory=self.pin_memory)
                waiting.append((images, [self.samples[i][1] for i in ids],
                                [pool.submit(self._prepare, self.samples[i], images.data_ptr() + k * stride)
                                 for k, i in enumerate(ids)]))
        try:
            for _ in range(self.prefetch):
                submit()
            while waiting:
                images, labels, jobs = waiting[0]
                good = [k for k, job in enumerate(jobs) if job.result()]
                waiting.popleft()
                submit()
                if len(good) < len(jobs):
                    images, labels = images[good], [labels[k] for k in good]
                yield (images, torch.tensor(labels)) if labels else None
        finally:
            # Threads write straight into the batch memory, so wait for them before it is freed
            pool.shutdown(wait=True, cancel_futures=True)
