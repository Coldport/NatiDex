import asyncio
import ipaddress
import json
import re
import string
import sys
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import urlsplit


sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr
import uvicorn

from LIB.train import TrainingController, device as _train_device, device_name as _train_device_name
from LIB.downloader import DownloadController, _extract_facts, _TextExtractor, _fetch_wiki
from LIB.folder_dialog import Unavailable, choose_folder
from LIB.infer import LabelMismatch, predict
from LIB import pi_jobs
import LIB.infer as _infer

_connected: set[WebSocket] = set()
_loop: asyncio.AbstractEventLoop | None = None

trainer = TrainingController()
downloader = DownloadController()

# ── Wiki refresh-all controller ──────────────────────────────────────
_wiki_refresh_running = False
_wiki_refresh_stop   = threading.Event()


def _run_wiki_refresh_all(data_dir: str, wiki_dir: str):
    global _wiki_refresh_running
    _wiki_refresh_stop.clear()
    _wiki_refresh_running = True
    try:
        if not os.path.isdir(data_dir):
            sync_broadcast({"type": "wiki_refresh_all", "status": "done", "done": 0, "total": 0})
            return
        species_dirs = [d for d in os.listdir(data_dir)
                        if os.path.isdir(os.path.join(data_dir, d))]
        total = len(species_dirs)
        sync_broadcast({"type": "wiki_refresh_all", "status": "running", "done": 0, "total": total})
        for idx, name in enumerate(species_dirs):
            if _wiki_refresh_stop.is_set():
                break
            _fetch_wiki(name, wiki_dir, force=True)
            sync_broadcast({"type": "wiki_refresh_all", "status": "running",
                            "done": idx + 1, "total": total, "current": name})
            time.sleep(1.5)  # polite delay between Wikipedia requests
        status = "stopped" if _wiki_refresh_stop.is_set() else "done"
        sync_broadcast({"type": "wiki_refresh_all", "status": status,
                        "done": idx + 1 if species_dirs else 0, "total": total})
    finally:
        _wiki_refresh_running = False

# ── Server-side state (survives page refresh) ────────────────────────
_state = {
    "train": {
        "status": "idle",
        "phase": 1,
        "epoch": 0,
        "total_epochs": 50,
        "loss": None, "accuracy": None,
        "val_loss": None, "val_accuracy": None,
        "history": [],          # list of train_metrics dicts
        "device": _train_device.type.upper(), "device_name": _train_device_name(),
        "message": None,        # why training stopped, when status is "error"
        "cpu": None, "gpu": None,
    },
    "download": {
        "status": "idle",
        "overall_pct": 0,
        "overall_downloaded": 0,
        "overall_total": 0,
        "active_idx": None,
        "message": None,
        "species": [],          # [{name, pct, downloaded, total, done, skipped}]
    },
    "wiki_refresh": {
        "status": "idle",   # idle | running | done | stopped
        "done": 0,
        "total": 0,
        "current": "",
    },
}

def _update_state(data: dict):
    t = data.get("type", "")

    if t == "hw_stats":
        _state["train"]["cpu"] = data.get("cpu")
        _state["train"]["gpu"] = data.get("gpu")

    elif t == "train_info":
        _state["train"]["device"]      = data.get("device")
        _state["train"]["device_name"] = data.get("device_name")

    elif t == "train_metrics":
        s = _state["train"]
        s.update({k: data[k] for k in ("phase","epoch","total_epochs","loss","accuracy","val_loss","val_accuracy")})
        s["history"].append({k: data[k] for k in ("epoch","loss","accuracy","val_loss","val_accuracy")})
        s["history"] = s["history"][-100:]  # keep last 100 epochs

    elif t == "train_status":
        _state["train"]["status"] = data["status"]
        _state["train"]["message"] = data.get("message")
        if data["status"] == "done":
            _infer._model = None  # force reload on next inference
        if "phase" in data:
            _state["train"]["phase"] = data["phase"]

    elif t == "download_init":
        photos = data.get("photos_per_species", 50)
        _state["download"]["status"] = "running"
        _state["download"]["species"] = [
            {"name": n, "pct": 0, "downloaded": 0, "total": photos, "done": False, "skipped": False}
            for n in data["species"]
        ]

    elif t == "download_species_start":
        _state["download"]["active_idx"] = data["species_idx"]

    elif t == "download_progress":
        dl = _state["download"]
        if dl["status"] == "daily_limit":  # photos are arriving again
            dl["status"] = "running"
        dl["overall_pct"]         = data["overall_pct"]
        dl["overall_downloaded"]  = data["overall_downloaded"]
        dl["overall_total"]       = data["overall_total"]
        idx = data["species_idx"]
        if idx < len(dl["species"]):
            dl["species"][idx]["pct"]        = data["species_pct"]
            dl["species"][idx]["downloaded"] = data["downloaded"]

    elif t == "download_species_done":
        dl = _state["download"]
        dl["overall_pct"]        = data["overall_pct"]
        dl["overall_downloaded"] = data.get("overall_downloaded", dl["overall_downloaded"])
        dl["overall_total"]      = data.get("overall_total", dl["overall_total"])
        dl["active_idx"] = None
        idx = data["species_idx"]
        if idx < len(dl["species"]):
            dl["species"][idx].update({"pct": 100, "downloaded": data["downloaded"],
                                       "done": True, "skipped": data["skipped"]})

    elif t == "download_status":
        _state["download"]["status"] = data["status"]
        _state["download"]["message"] = data.get("message")
        if data["status"] in ("stopped", "done", "error"):
            _state["download"]["active_idx"] = None

    elif t == "wiki_refresh_all":
        _state["wiki_refresh"].update({
            "status":  data["status"],
            "done":    data.get("done", 0),
            "total":   data.get("total", 0),
            "current": data.get("current", ""),
        })


# ── WebSocket broadcast ──────────────────────────────────────────────

async def _broadcast(data: dict):
    msg = json.dumps(data)
    dead: set[WebSocket] = set()
    for ws in _connected:
        try:
            await ws.send_text(msg)
        except Exception:
            dead.add(ws)
    _connected.difference_update(dead)


def sync_broadcast(data: dict):
    """Called from training/download threads — updates state then broadcasts."""
    _update_state(data)
    if _loop:
        asyncio.run_coroutine_threadsafe(_broadcast(data), _loop)


@asynccontextmanager
async def lifespan(_app):
    global _loop
    _loop = asyncio.get_running_loop()
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    _connected.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        _connected.discard(ws)


# ── Status route (called on page load to restore state) ─────────────

@app.get("/status")
async def get_status():
    return _state


# ── Dataset directories ──────────────────────────────────────────────

_IMG_EXT = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


def _resolve_dir(path: str) -> str:
    """Relative paths are relative to the project folder; ~ is expanded."""
    path = path.strip()
    if not path:
        raise HTTPException(status_code=400, detail="Enter a directory")
    return os.path.abspath(os.path.expanduser(path))


def _inspect_dir(path: str) -> dict:
    """Count species folders, and those holding no images (which training rejects)."""
    info = {"path": path, "exists": os.path.isdir(path), "species": 0, "empty": 0}
    if info["exists"]:
        try:
            with os.scandir(path) as entries:
                for entry in entries:
                    if not entry.is_dir():
                        continue
                    with os.scandir(entry.path) as files:
                        if any(f.name.lower().endswith(_IMG_EXT) for f in files):
                            info["species"] += 1
                        else:
                            info["empty"] += 1
        except OSError as e:
            raise HTTPException(status_code=400, detail=f"Cannot read {path}: {e.strerror}")
    return info


@app.get("/dataset/inspect")
def dataset_inspect(path: str):
    return _inspect_dir(_resolve_dir(path))


def _require_local(request: Request):
    """Allow only the app's own page, opened on this computer.

    The server listens on the whole network and allows any origin, so without
    this other devices and websites could list the folders on this machine, or
    use its SSH keys to install things on the Pi.
    """
    try:
        local = ipaddress.ip_address(request.client.host).is_loopback
    except (AttributeError, ValueError):
        local = False
    host = urlsplit(f"//{request.headers.get('host', '')}")
    origin = request.headers.get("origin")
    if (not local or host.hostname not in ("localhost", "127.0.0.1", "::1")
            or (origin and urlsplit(origin).netloc != host.netloc)):
        raise HTTPException(status_code=403, detail="For safety, this only works at http://localhost on the "
                                                    "computer running NatiDex.")


def _places() -> list[dict]:
    """Shortcuts: project, home, and mounted drives."""
    places = [{"name": "Project", "path": os.path.abspath(".")},
              {"name": "Home", "path": os.path.expanduser("~")}]
    if os.name == "nt":
        places += [{"name": f"{d}:", "path": f"{d}:\\"} for d in string.ascii_uppercase
                   if os.path.isdir(f"{d}:\\")]
    else:
        roots = ["/Volumes"] if sys.platform == "darwin" else [
            "/mnt", f"/media/{os.path.basename(os.path.expanduser('~'))}"]
        for root in roots:
            try:
                names = sorted(os.listdir(root))
            except OSError:
                continue
            places += [{"name": n, "path": os.path.join(root, n)} for n in names
                       if not n.startswith(".") and os.path.isdir(os.path.join(root, n))]
    return places


def _nearest_dir(path: str) -> str:
    """The folder itself, or the closest parent that exists if it isn't created yet."""
    path = _resolve_dir(path)
    while not os.path.isdir(path) and os.path.dirname(path) != path:
        path = os.path.dirname(path)
    return path


class ChooseConfig(BaseModel):
    title: str = "Choose a folder"
    path: str = "."


@app.post("/dataset/choose")
def dataset_choose(request: Request, cfg: ChooseConfig):
    """Open this computer's own folder window (Finder, Explorer) and wait for a choice."""
    _require_local(request)
    try:
        return {"path": choose_folder(cfg.title[:100], _nearest_dir(cfg.path))}
    except Unavailable as e:
        raise HTTPException(status_code=501, detail=str(e))


@app.get("/dataset/browse")
def dataset_browse(request: Request, path: str = "."):
    """List the folders in a directory, for the folder picker."""
    _require_local(request)
    path = _nearest_dir(path)
    try:
        with os.scandir(path) as entries:
            folders = [e.name for e in entries if not e.name.startswith((".", "$")) and e.is_dir()]
    except OSError as e:
        raise HTTPException(status_code=400, detail=f"Cannot open {path}: {e.strerror}")
    parent = os.path.dirname(path)
    return {"path": path, "parent": parent if parent != path else None, "sep": os.sep,
            "folders": sorted(folders, key=str.lower), "places": _places()}


# ── Training routes ──────────────────────────────────────────────────

class TrainConfig(BaseModel):
    data_dir: str = "data"


@app.post("/train/start")
def train_start(cfg: TrainConfig = TrainConfig()):
    if trainer.is_running():
        return {"status": "already_running"}
    data_dir = _resolve_dir(cfg.data_dir)
    info = _inspect_dir(data_dir)
    if not info["exists"]:
        raise HTTPException(status_code=400, detail=f"Directory not found: {data_dir}")
    if info["species"] < 2:
        raise HTTPException(status_code=400, detail=f"Training needs at least 2 species folders with "
                                                    f"images; found {info['species']} in {data_dir}")
    if info["empty"]:
        raise HTTPException(status_code=400, detail=f"{info['empty']} folder(s) in {data_dir} contain no "
                                                    f"images. Finish the download or remove them.")
    _state["train"]["data_dir"] = data_dir
    threading.Thread(target=trainer.start, args=(sync_broadcast,),
                     kwargs={"data_dir": data_dir}, daemon=True).start()
    return {"status": "started"}


@app.post("/train/pause")
async def train_pause():
    trainer.pause()
    sync_broadcast({"type": "train_status", "status": "paused"})
    return {"status": "paused"}


@app.post("/train/resume")
async def train_resume():
    trainer.resume()
    sync_broadcast({"type": "train_status", "status": "training"})
    return {"status": "resumed"}


@app.post("/train/stop")
async def train_stop():
    trainer.stop()
    return {"status": "stopped"}


# ── Download routes ──────────────────────────────────────────────────

class DownloadConfig(BaseModel):
    animal_limit: int = 1250
    plant_limit: int = 1250
    photos_per_species: int = 50
    data_dir: str = "data"
    photo_delay: float = Field(0.0, ge=0, le=60)  # seconds to wait between photos

@app.post("/download/start")
def download_start(cfg: DownloadConfig):
    if downloader.is_running():
        return {"status": "already_running"}
    data_dir = _resolve_dir(cfg.data_dir)
    try:
        os.makedirs(data_dir, exist_ok=True)
    except OSError as e:
        raise HTTPException(status_code=400, detail=f"Cannot create {data_dir}: {e.strerror}")
    if not os.access(data_dir, os.W_OK):
        raise HTTPException(status_code=400, detail=f"Cannot write to {data_dir}")
    _state["download"]["data_dir"] = data_dir
    threading.Thread(
        target=downloader.start,
        args=(sync_broadcast,),
        kwargs={"animal_limit": cfg.animal_limit, "plant_limit": cfg.plant_limit,
                "photos_per_species": cfg.photos_per_species,
                "data_dir": data_dir, "photo_delay": cfg.photo_delay},
        daemon=True,
    ).start()
    return {"status": "started"}


@app.post("/download/stop")
async def download_stop():
    downloader.stop()
    return {"status": "stopped"}


# ── Raspberry Pi routes ──────────────────────────────────────────────
# Kept out of /status and the WebSocket, which any device on the network can read.

_pi = pi_jobs.Runner()


class PiTarget(BaseModel):
    user: str
    host: str
    port: int = Field(22, ge=1, le=65535)


class PiSetup(PiTarget):
    password: SecretStr | None = None


class PiDeploy(PiTarget):
    camera: Literal["auto", "pi", "usb"] = "auto"
    autostart: bool = False
    flip: bool = False
    build_on_device: bool = False


def _pi_target(cfg: PiTarget) -> str:
    try:
        return pi_jobs.target(cfg.user.strip(), cfg.host.strip())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def _pi_start(name: str, commands: list, secret_env: dict | None = None):
    if not _pi.start(name, commands, secret_env):
        raise HTTPException(status_code=409, detail="Something is already running on the Pi")
    return _pi.state()


@app.get("/pi/status")
def pi_status(request: Request):
    _require_local(request)
    return {"job": _pi.state(), "bundle": pi_jobs.bundle()}


@app.post("/pi/check")
def pi_check(request: Request, cfg: PiTarget):
    _require_local(request)
    return pi_jobs.check(_pi_target(cfg), cfg.port)


@app.post("/pi/setup")
def pi_setup(request: Request, cfg: PiSetup):
    _require_local(request)
    # Handed over in the environment: command lines are visible to other users of this computer
    secret = {"NATIDEX_SSH_PASSWORD": cfg.password.get_secret_value() if cfg.password else ""}
    return _pi_start("setup", [pi_jobs.script("setup_pi.py", _pi_target(cfg), "--port", cfg.port)], secret)


@app.post("/pi/deploy")
def pi_deploy(request: Request, cfg: PiDeploy):
    _require_local(request)
    where = _pi_target(cfg)
    commands = [] if cfg.build_on_device or os.path.isfile(pi_jobs.APP) else [pi_jobs.script("build.py")]
    commands.append(pi_jobs.script(
        "deploy.py", where, "--port", cfg.port, "--batch",
        *(["--build-on-device"] if cfg.build_on_device else []), "--", "--camera", cfg.camera,
        *(f"--{'' if getattr(cfg, name) else 'no-'}{name}" for name in ("autostart", "flip"))))
    return _pi_start("deploy", commands)


@app.post("/pi/stop")
def pi_stop(request: Request):
    _require_local(request)
    _pi.stop()
    return _pi.state()


# ── Inference route ──────────────────────────────────────────────────

@app.post("/infer")
def infer(file: UploadFile = File(...), top_k: int = 5):  # not async: must not block live updates
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    data = file.file.read()
    try:
        results = predict(data, top_k=top_k)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No trained model found. Train first.")
    except LabelMismatch as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"predictions": results}


# ── Wikipedia offline routes ─────────────────────────────────────────

_SAFE_SPECIES = re.compile(r'^[A-Za-z0-9_]+$')

@app.post("/wiki_refresh_all/start")
def wiki_refresh_all_start(cfg: TrainConfig = TrainConfig()):
    global _wiki_refresh_running
    if _wiki_refresh_running:
        return {"status": "already_running"}
    threading.Thread(target=_run_wiki_refresh_all, args=(_resolve_dir(cfg.data_dir), "wiki"), daemon=True).start()
    return {"status": "started"}


@app.post("/wiki_refresh_all/stop")
async def wiki_refresh_all_stop():
    _wiki_refresh_stop.set()
    return {"status": "stopping"}

@app.get("/wiki_data/{species}")
async def wiki_data(species: str):
    if not _SAFE_SPECIES.match(species):
        raise HTTPException(status_code=400, detail="Invalid species name")
    path = os.path.join("wiki", f"{species}.json")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Wiki data not available offline")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # Always re-extract facts in-memory so new fields (speed, lifespan, habitat, etc.)
    # are available even for wiki files downloaded before those fields were added.
    if data.get("extract_html"):
        parser = _TextExtractor()
        parser.feed(data["extract_html"])
        data["facts"] = _extract_facts(parser.get_text(),
                                       title=f"{data.get('title', '')} {species}")
    return data


@app.post("/wiki_refresh/{species}")
async def wiki_refresh(species: str):
    if not _SAFE_SPECIES.match(species):
        raise HTTPException(status_code=400, detail="Invalid species name")
    json_path = os.path.join("wiki", f"{species}.json")
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, lambda: _fetch_wiki(species, "wiki", force=True))
    if not os.path.isfile(json_path):
        raise HTTPException(status_code=404, detail="Failed to fetch wiki data — species may not have a Wikipedia article")
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("extract_html"):
        parser = _TextExtractor()
        parser.feed(data["extract_html"])
        data["facts"] = _extract_facts(parser.get_text(), title=f"{data.get('title', '')} {species}")
    return data


@app.get("/wiki_img/{species}")
async def wiki_img(species: str):
    if not _SAFE_SPECIES.match(species):
        raise HTTPException(status_code=400, detail="Invalid species name")
    path = os.path.join("wiki", "img", f"{species}.jpg")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Image not available offline")
    return FileResponse(path, media_type="image/jpeg")


# ── Serve React UI ───────────────────────────────────────────────────

app.mount("/", StaticFiles(directory="ui", html=True), name="static")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
