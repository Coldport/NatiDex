//! NatiDex for Raspberry Pi. Without arguments it opens the app window.
mod camera;
mod engine;
mod setup;
mod ui;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::mpsc::channel;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use engine::{Engine, Photo, Prediction, Res};

const HELP: &str = "\
natidex-pi                      open the app
natidex-pi cameras              list the cameras found
natidex-pi identify [PHOTO...]  identify photos, or what the camera sees
natidex-pi check                load the model and time it
natidex-pi setup [settings]     save settings and add the menu entry

Settings: --camera auto|pi|pi:N|usb|/dev/videoN   --[no-]flip   --[no-]autostart
--model FOLDER uses another model (identify and check)";

fn print(found: &[Prediction]) {
    for p in found {
        println!("{:7.2}%  {}  {}", p.confidence * 100.0, p.species, p.common);
    }
}

fn from_camera() -> Res<Arc<Photo>> {
    let cfg = setup::Config::load();
    let (send, frames) = channel();
    let camera = camera::Camera::start(&cfg.camera, cfg.flip, move || { let _ = send.send(()); });
    // The first frames are often dark while the camera adjusts
    for _ in 0..10 {
        frames.recv_timeout(Duration::from_secs(12)).map_err(|_| "The camera did not send a picture")?;
        if let Some(e) = camera.error() {
            return Err(e);
        }
    }
    let photo = camera.latest().ok_or("The camera did not send a picture")?.1;
    println!("Camera, {} x {}", photo.width, photo.height);
    camera.set_wanted(false);
    thread::sleep(Duration::from_millis(300)); // let the camera program close
    Ok(photo)
}

fn run() -> Res<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut model = setup::home().join("model");
    if let Some(i) = args.iter().position(|a| a == "--model") {
        model = PathBuf::from(args.get(i + 1).ok_or("--model needs a folder")?);
        args.drain(i..i + 2);
    }
    let rest = args.get(1..).unwrap_or_default();
    match args.first().map(String::as_str) {
        None => ui::open(&model),
        Some("--version") => { println!("{}", env!("CARGO_PKG_VERSION")); Ok(()) }
        Some("--help" | "-h" | "help") => { println!("{HELP}"); Ok(()) }
        Some("setup") => setup::install(rest),
        Some("cameras") => {
            let found = camera::list();
            for c in &found {
                println!("{:<14} {}", c.id, c.name);
            }
            if found.is_empty() { Err("No cameras found".into()) } else { Ok(()) }
        }
        Some("identify") => {
            let mut engine = Engine::load(&model)?;
            if rest.is_empty() {
                let photo = from_camera()?;
                print(&engine.predict(&photo, 5)?);
            }
            for path in rest {
                let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
                println!("{path}");
                print(&engine.predict(&Photo::decode(&bytes)?, 5)?);
            }
            Ok(())
        }
        Some("check") => {
            let start = Instant::now();
            let mut engine = Engine::load(&model)?;
            let loaded = start.elapsed().as_secs_f32();
            let photo = Photo { width: 640, height: 480, rgb: [90, 120, 60].repeat(640 * 480) };
            engine.predict(&photo, 1)?;
            let start = Instant::now();
            for _ in 0..5 {
                engine.predict(&photo, 1)?;
            }
            println!("OK: {} species, loaded in {loaded:.1}s, {:.0} ms per photo", engine.species(),
                     start.elapsed().as_secs_f32() * 200.0);
            Ok(())
        }
        _ => Err(HELP.into()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("{e}"); ExitCode::FAILURE }
    }
}
