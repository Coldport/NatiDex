//! Saved settings and the desktop menu entry.
use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use crate::camera::valid_source;
use crate::engine::Res;

fn user_dir() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default()
}

pub fn home() -> PathBuf {
    std::env::var_os("NATIDEX_HOME").map_or_else(|| user_dir().join(".local/share/natidex"), PathBuf::from)
}

/// Touched after every install, so an open app knows to restart itself.
pub fn stamp() -> PathBuf {
    home().join("installed")
}

#[derive(Clone)]
pub struct Config {
    pub camera: String,
    pub flip: bool,
    pub autostart: bool,
}

impl Config {
    pub fn load() -> Config {
        let text = fs::read_to_string(home().join("config.json")).unwrap_or_default();
        let v: Value = serde_json::from_str(&text).unwrap_or_default();
        Config {
            camera: v["camera"].as_str().filter(|s| valid_source(s)).unwrap_or("auto").into(),
            flip: v["flip"].as_bool().unwrap_or(false),
            autostart: v["autostart"].as_bool().unwrap_or(false),
        }
    }

    pub fn save(&self) -> Res<()> {
        let text = json!({"camera": self.camera, "flip": self.flip, "autostart": self.autostart});
        let path = home().join("config.json");
        fs::create_dir_all(home()).and_then(|_| fs::write(&path, format!("{text:#}\n")))
            .map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Settings that are not given keep their saved value, so an update never resets them.
pub fn install(args: &[String]) -> Res<()> {
    let mut cfg = Config::load();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--camera" => cfg.camera = args.next().filter(|s| valid_source(s))
                .ok_or("--camera needs auto, pi, pi:N, usb or /dev/videoN")?.clone(),
            "--flip" => cfg.flip = true,
            "--no-flip" => cfg.flip = false,
            "--autostart" => cfg.autostart = true,
            "--no-autostart" => cfg.autostart = false,
            other => return Err(format!("Unknown setting: {other}")),
        }
    }
    cfg.save()?;

    let exe = home().join("app/natidex-pi");
    // StartupWMClass ties the open window to this entry's icon
    let entry = format!("[Desktop Entry]\nType=Application\nName=NatiDex\nComment=Identify species with the camera\n\
                         Exec=\"{}\"\nIcon=camera-photo\nCategories=Education;Science;\nStartupWMClass=natidex\n", exe.display());
    let write = |path: PathBuf| {
        fs::create_dir_all(path.parent().unwrap()).and_then(|_| fs::write(&path, &entry))
            .map_err(|e| format!("{}: {e}", path.display()))
    };
    write(user_dir().join(".local/share/applications/natidex.desktop"))?;
    let autostart = user_dir().join(".config/autostart/natidex.desktop");
    if cfg.autostart {
        write(autostart)?;
    } else if autostart.exists() {
        fs::remove_file(&autostart).map_err(|e| e.to_string())?;
    }
    fs::write(stamp(), env!("CARGO_PKG_VERSION")).map_err(|e| e.to_string())?;
    println!("NatiDex {} is installed. Open it from the Pi's menu.", env!("CARGO_PKG_VERSION"));
    Ok(())
}
