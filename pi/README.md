# NatiDex on a Raspberry Pi

Train on a PC, then identify species offline on a Pi with a Pi camera or USB webcam.
The Pi app is a single Rust program with its own window: no browser, Python or background
service. It is made for the HackberryPi CM5 (720×720 screen, keyboard) and targets any
64-bit Pi running the desktop version of Raspberry Pi OS Bookworm or Trixie.

| | |
|---|---|
| ![Viewfinder](screenshots/1-viewfinder.png) | ![Result](screenshots/2-result.png) |

## Install and update

The easiest way is the **Raspberry Pi** page in NatiDex on the PC (`python main.py`).
Enter the Pi's address, connect, type its password once, then press *Install NatiDex*.
After training a new model, press *Update NatiDex*.

The same from a terminal, in the project root:

```bash
pip install -r requirements.txt -r pi/requirements-export.txt   # once
python pi/setup_pi.py pi@hackberry.local                        # once per Pi, asks for its password
python pi/deploy.py pi@hackberry.local                          # install or update
```

- `setup_pi.py` makes an SSH key only for this (`~/.ssh/natidex_pi`), installs it on the Pi,
  and adds Pi camera support. The password is not saved.
- `deploy.py` converts the model if you trained a new one, and sends only the parts the Pi does
  not already have. The new version is tested on the Pi before it replaces the old one, and
  an open app restarts itself.
- The app is built into `pi/dist/`. Run `python pi/build.py` (needs Docker running) after
  changing the code in `pi/app`.

### Other systems and hardware

The ready-made app is for 64-bit ARM with Raspberry Pi OS Bookworm or newer. For anything else,
such as Ubuntu, Fedora, or an Intel/AMD Linux computer, build the app on the device itself:
on the Raspberry Pi page, set *Build the app* to *On the device*, or run

```bash
python pi/deploy.py user@device --build-on-device
```

This also avoids needing Docker on the PC. The device needs a 64-bit ARM or Intel/AMD Linux with glibc,
internet access and 3 GB of free space. Missing build tools are installed with `apt`, `dnf` or
`pacman`; Rust goes in `~/.cache/natidex-build` with the build files, which you can delete afterwards.
The first build is slow. Later ones only compile what changed, and are skipped if nothing did.

With the project copied to the device, `python3 pi/deploy.py --local --build-on-device` does the same there.
Pi cameras only work on a Raspberry Pi; USB webcams work everywhere.

### Without SSH

Copy these files from `pi/dist/` to the Pi, for example on a USB stick, and run `sh install.sh`:

```
install.sh   natidex-pi-linux-arm64.tar.gz   model.tar.gz   wiki.tar.gz
```

To update, repeat with new files; leave out any that have not changed. `install.sh` and
`wiki.tar.gz` appear after the first `deploy.py` run. With the whole project on the Pi,
`python3 pi/deploy.py --local` does the same.

## Settings

Settings go after `--` for `deploy.py`, or directly after `install.sh`. They are kept across updates.

```bash
python pi/deploy.py pi@hackberry.local -- --camera usb --autostart
```

| Setting | Meaning |
|---|---|
| `--camera` | `auto` (default: Pi camera, then USB), `pi`, `pi:1`, `usb`, `/dev/video0` |
| `--flip` | the camera is mounted upside down |
| `--autostart` | open the app when the desktop starts |

Undo a switch with `--no-flip` or `--no-autostart`.

## Use

Open **NatiDex** from the menu. The square on screen is what gets identified.

| Key | Action |
|---|---|
| Space | identify, then back to the camera |
| L | live mode |
| P / C | choose a photo / choose a camera |
| ↑ ↓ Enter | pick a match and read about it |
| Esc | back |

## Troubleshooting

On the Pi:

```bash
~/.local/share/natidex/app/natidex-pi cameras     # what is detected
~/.local/share/natidex/app/natidex-pi identify    # take a picture and identify it
~/.local/share/natidex/app/natidex-pi check       # load the model and time it
~/.local/share/natidex/app/natidex-pi             # open the app and show any errors
```

- **Pi camera not listed:** `rpicam-hello --list-cameras` must show it first. If the command
  is missing, `sudo apt install rpicam-apps`.
- **HackberryPi CM5:** check that your board revision exposes a CSI connector before buying
  a Pi camera. A USB webcam works through either USB port.

To uninstall:

```bash
rm -r ~/.local/share/natidex ~/.local/share/applications/natidex.desktop
rm -f ~/.config/autostart/natidex.desktop
```

## How it works

`pi/app` is the Rust source. Pi cameras are read through the system's `rpicam-vid`, and webcams
directly through V4L2. The model runs in ONNX Runtime, a C++ library shipped with the app: on
four ARM cores it took 68 ms per photo, against 144 ms for the pure-Rust engine `tract`.
