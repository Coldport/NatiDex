# NatiDex on a Raspberry Pi

Train on a PC, then identify species offline on a Pi with a USB or Pi camera.
Built for the HackberryPi CM5 (720×720 screen, keyboard); it targets any 64-bit
Pi running Raspberry Pi OS Bookworm or Trixie.

## Deploy

On the PC, from the project root:

```bash
pip install -r requirements.txt -r pi/requirements-export.txt   # once
python pi/build.py                                              # once, needs Docker running
python pi/deploy.py pi@hackberry.local                          # install or update over SSH
```

Use your own username and address for the Pi. `ssh-copy-id` first saves typing the password twice.

After training a new model, run the `deploy.py` line again. It re-exports the model
if the checkpoint changed and sends only the parts the Pi does not already have.
The new version is tested on the Pi before it replaces the old one.
Rerun `build.py` only when the code in `pi/natidex_pi` changes.

### Locally, without SSH

Copy these three files from `pi/dist/` to the Pi, for example on a USB stick, and run the script:

```
install.sh   natidex-pi-linux-arm64.tar.gz   model.tar.gz
```

```bash
sh install.sh
```

To update, repeat with new files; you can leave out an archive that has not changed.
`install.sh` appears in `pi/dist/` after the first `deploy.py` run; it is also at `pi/install.sh`.
With the whole project on the Pi, `python3 pi/deploy.py --local` does the same, and
`python3 pi/build.py --native` builds the binary there without Docker.

## Settings

Settings go after `--` for `deploy.py`, or directly after `install.sh`. They are kept across updates.

```bash
python pi/deploy.py pi@hackberry.local -- --camera usb --autostart
```

| Setting | Meaning |
|---|---|
| `--camera` | `auto` (default: Pi camera, then USB), `pi`, `pi:1`, `usb`, `/dev/video0`, `none` |
| `--autostart` | open the app when the desktop starts |
| `--lan` | let other devices on the network open the app. There is no password: anyone on the network can see the camera |
| `--flip` | the camera is mounted upside down |
| `--port`, `--width`, `--height`, `--fps` | default 8080, 1280, 720, 15 |

Undo a switch with its `--no-` form, such as `--no-lan`.

## Use

Open **NatiDex** from the menu. The square on screen is what gets identified.

| Key | Action |
|---|---|
| Space | identify, then back to the camera |
| L | live mode |
| P / C | choose a photo / choose a camera |
| ↑ ↓ Enter | pick a match and read about it |
| Esc | back |

Articles are included for species in the PC's `wiki/` folder when the model is exported.
After refreshing the wiki, run `python pi/export_model.py` and deploy again.

## Troubleshooting

On the Pi:

```bash
~/.local/share/natidex/app/natidex-pi cameras    # what is detected
~/.local/share/natidex/app/natidex-pi check      # load the model and time it
journalctl --user -u natidex -f                  # logs
systemctl --user restart natidex
```

- **Pi camera not listed:** `rpicam-hello --list-cameras` must show it first. If the command
  is missing, `sudo apt install rpicam-apps`.
- **HackberryPi CM5:** check that your board revision exposes a CSI connector before buying
  a Pi camera. A USB webcam works through either USB port.

To uninstall:

```bash
systemctl --user disable --now natidex
rm -r ~/.local/share/natidex ~/.config/systemd/user/natidex.service ~/.local/share/applications/natidex.desktop
rm -f ~/.config/autostart/natidex.desktop
```
