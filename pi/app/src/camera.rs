//! Live frames from Raspberry Pi (CSI) cameras and USB webcams.
//!
//! Pi cameras are read through the system's `rpicam-vid`. Its library, libcamera, is tied
//! to the OS release, so linking to it would need a separate build for each release.
use std::io::Read;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use std::{fs, thread};

use v4l::buffer::Type;
use v4l::io::traits::CaptureStream;
use v4l::prelude::*;
use v4l::video::capture::Parameters;
use v4l::video::Capture;
use v4l::{Format, FourCC};

use crate::engine::{Photo, Res};

const FPS: u32 = 20;
const STALL: Duration = Duration::from_secs(8);

#[derive(Clone, Debug)]
pub struct Info {
    pub id: String,
    pub name: String,
}

fn tool(suffix: &str) -> Option<String> {
    let paths = std::env::var_os("PATH")?;
    ["rpicam-", "libcamera-"].iter().map(|p| format!("{p}{suffix}"))
        .find(|name| std::env::split_paths(&paths).any(|d| d.join(name).is_file()))
}

fn pi_cameras() -> Vec<Info> {
    let Some(tool) = tool("hello") else { return vec![] };
    let Ok(out) = Command::new(tool).arg("--list-cameras").stdin(Stdio::null()).output() else { return vec![] };
    parse_pi_cameras(&(String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr)))
}

/// Lines look like `0 : imx708 [4608x2592 10-bit RGGB] (/base/axi/...)`
fn parse_pi_cameras(text: &str) -> Vec<Info> {
    text.lines().filter_map(|line| {
        let (index, rest) = line.split_once(':')?;
        let index: u32 = index.trim().parse().ok()?;
        let path = rest.rsplit_once("(/")?.1;
        // Webcams are listed too, but are read directly instead
        (!path.contains("/usb")).then(|| Info {
            id: format!("pi:{index}"),
            name: format!("Pi camera ({})", rest.split_whitespace().next().unwrap_or("unknown")),
        })
    }).collect()
}

/// A Pi has many /dev/video* nodes that are not cameras, and webcams add extra ones.
/// Keep the first node of each real USB device.
fn usb_cameras() -> Vec<Info> {
    let Ok(nodes) = fs::read_dir("/sys/class/video4linux") else { return vec![] };
    let mut found: Vec<(u32, Info)> = nodes.flatten().filter_map(|node| {
        let file = node.file_name().into_string().ok()?;
        let number = file.strip_prefix("video")?.parse().ok()?;
        let device = fs::canonicalize(node.path().join("device")).ok()?;
        let first = fs::read_to_string(node.path().join("index")).ok()?.trim() == "0";
        if !first || !device.to_string_lossy().contains("/usb") {
            return None;
        }
        let name = fs::read_to_string(node.path().join("name")).unwrap_or_default();
        let name = if name.trim().is_empty() { "USB camera" } else { name.trim() };
        Some((number, Info { id: format!("/dev/{file}"), name: name.into() }))
    }).collect();
    found.sort_by_key(|(n, _)| *n);
    found.into_iter().map(|(_, info)| info).collect()
}

pub fn list() -> Vec<Info> {
    let mut all = pi_cameras();
    all.extend(usb_cameras());
    all
}

pub fn valid_source(s: &str) -> bool {
    let number = |n: &str| !n.is_empty() && n.len() < 4 && n.bytes().all(|b| b.is_ascii_digit());
    matches!(s, "auto" | "pi" | "usb")
        || s.strip_prefix("pi:").is_some_and(number)
        || s.strip_prefix("/dev/video").is_some_and(number)
}

fn resolve(source: &str) -> Res<String> {
    let (found, what) = match source {
        "auto" => (list(), "camera"),
        "pi" => (pi_cameras(), "Pi camera"),
        "usb" => (usb_cameras(), "USB camera"),
        exact => return Ok(exact.into()),
    };
    found.into_iter().next().map(|c| c.id).ok_or(format!("No {what} found"))
}

/// Finds complete JPEGs in a stream. Keeps only the newest, so a slow moment never adds delay.
#[derive(Default)]
struct Splitter {
    buf: Vec<u8>,
    checked: usize,
}

impl Splitter {
    fn push(&mut self, data: &[u8]) -> Option<Vec<u8>> {
        self.buf.extend_from_slice(data);
        let mut newest = None;
        while let Some(at) = self.buf[self.checked..].windows(2).position(|w| w == [0xff, 0xd9]) {
            let end = self.checked + at + 2;
            let rest = self.buf.split_off(end);
            let done = std::mem::replace(&mut self.buf, rest);
            self.checked = 0;
            if let Some(start) = done.windows(2).position(|w| w == [0xff, 0xd8]) {
                newest = Some(done[start..].to_vec());
            }
        }
        self.checked = self.buf.len().saturating_sub(1);
        if self.buf.len() > 32 << 20 {
            *self = Self::default(); // not a JPEG stream
        }
        newest
    }
}

/// Stops the camera program however the reader ends.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        unsafe { libc::kill(self.0.id() as i32, libc::SIGTERM) };
        for _ in 0..30 {
            if !matches!(self.0.try_wait(), Ok(None)) {
                return;
            }
            thread::sleep(Duration::from_millis(100));
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Reads frames until `give` returns false.
fn read_pi(index: &str, flip: bool, give: &mut dyn FnMut(Photo) -> bool) -> Res<()> {
    let tool = tool("vid").ok_or("Pi camera support is missing. Run: sudo apt install rpicam-apps")?;
    // Asking for a square makes the camera hardware do the cropping
    let mut cmd = Command::new(tool);
    cmd.args(["--camera", index, "-t", "0", "-n", "--codec", "mjpeg", "--flush", "--width", "768", "--height", "768",
              "--framerate", &FPS.to_string(), "-o", "-"]);
    if flip {
        cmd.args(["--rotation", "180"]);
    }
    let child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn();
    let mut child = Running(child.map_err(|e| e.to_string())?);
    let mut out = child.0.stdout.take().ok_or("No output from the Pi camera")?;
    let mut jpegs = Splitter::default();
    let mut chunk = vec![0; 1 << 16];
    let mut bad = 0;
    loop {
        let mut wait = libc::pollfd { fd: out.as_raw_fd(), events: libc::POLLIN, revents: 0 };
        if unsafe { libc::poll(&mut wait, 1, STALL.as_millis() as i32) } == 0 {
            return Err("The Pi camera stopped sending pictures".into());
        }
        let n = out.read(&mut chunk).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("The Pi camera could not start. Is another app using it?".into());
        }
        let Some(jpeg) = jpegs.push(&chunk[..n]) else { continue };
        match Photo::decode(&jpeg) {
            Ok(photo) => {
                bad = 0;
                if !give(photo) {
                    return Ok(());
                }
            }
            Err(_) if bad < 30 => bad += 1,
            Err(_) => return Err("The Pi camera is sending damaged pictures".into()),
        }
    }
}

/// Packed YUYV (BT.601, video range) to RGB, the format every webcam has.
fn from_yuyv(data: &[u8], width: usize, height: usize, stride: usize) -> Photo {
    let mut rgb = Vec::with_capacity(width * height * 3);
    for row in data.chunks(stride).take(height) {
        for p in row[..(width * 2).min(row.len())].chunks_exact(4) {
            let (u, v) = (p[1] as i32 - 128, p[3] as i32 - 128);
            for y in [p[0], p[2]] {
                let y = 298 * (y as i32 - 16) + 128;
                for c in [y + 409 * v, y - 100 * u - 208 * v, y + 516 * u] {
                    rgb.push((c >> 8).clamp(0, 255) as u8);
                }
            }
        }
    }
    rgb.resize(width * height * 3, 0);
    Photo { width, height, rgb }
}

fn read_usb(path: &str, flip: bool, give: &mut dyn FnMut(Photo) -> bool) -> Res<()> {
    let dev = Device::with_path(Path::new(path)).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => "The USB camera is not plugged in".to_string(),
        std::io::ErrorKind::PermissionDenied => "No permission to use the camera. Run: sudo usermod -aG video $USER, then restart".into(),
        _ => format!("Could not open {path}: {e}"),
    })?;
    // MJPG gives large pictures at full speed; uncompressed only fits through USB when small
    let (mjpg, yuyv) = (FourCC::new(b"MJPG"), FourCC::new(b"YUYV"));
    let mut format = None;
    for (code, w, h) in [(mjpg, 1280, 720), (yuyv, 640, 480)] {
        match dev.set_format(&Format::new(w, h, code)) {
            Ok(f) if f.fourcc == code => { format = Some(f); break }
            Err(e) if e.raw_os_error() == Some(libc::EBUSY) => return Err("Another app is using the USB camera".into()),
            _ => {}
        }
    }
    let format = format.ok_or("This USB camera has no picture format that NatiDex can read")?;
    let _ = dev.set_params(&Parameters::with_fps(FPS)); // not every camera allows this

    let mut stream = MmapStream::with_buffers(&dev, Type::VideoCapture, 3).map_err(|e| e.to_string())?;
    stream.set_timeout(STALL);
    let (w, h) = (format.width as usize, format.height as usize);
    let stride = (format.stride as usize).max(w * 2);
    let mut bad = 0;
    loop {
        let (data, meta) = stream.next().map_err(|e| match e.kind() {
            std::io::ErrorKind::TimedOut => "The USB camera stopped sending pictures".to_string(),
            _ if e.raw_os_error() == Some(libc::EBUSY) => "Another app is using the USB camera".into(),
            _ => "The USB camera was disconnected".into(),
        })?;
        let data = &data[..(meta.bytesused as usize).min(data.len())];
        let photo = if format.fourcc == mjpg { Photo::decode(data).ok() }
                    else { (data.len() >= stride * h).then(|| from_yuyv(data, w, h, stride)) };
        match photo {
            Some(mut photo) => {
                bad = 0;
                if flip {
                    photo.turn_around();
                }
                if !give(photo) {
                    return Ok(());
                }
            }
            None if bad < 30 => bad += 1, // webcams often start with a few damaged pictures
            None => return Err("The USB camera is sending damaged pictures".into()),
        }
    }
}

#[derive(Default)]
struct State {
    source: String,
    wanted: bool,
    /// Goes up whenever the reader has to start again
    generation: u64,
    frame: Option<(u64, Arc<Photo>)>,
    count: u64,
    error: Option<String>,
}

pub struct Camera {
    shared: Arc<(Mutex<State>, Condvar)>,
}

impl Camera {
    /// `changed` is called for every new frame and error.
    pub fn start(source: &str, flip: bool, changed: impl Fn() + Send + 'static) -> Camera {
        let state = State { source: source.into(), wanted: true, ..Default::default() };
        let shared = Arc::new((Mutex::new(state), Condvar::new()));
        let mine = shared.clone();
        thread::spawn(move || run(&mine, flip, &changed));
        Camera { shared }
    }

    fn restart(&self, change: impl FnOnce(&mut State)) {
        let mut s = self.shared.0.lock().unwrap();
        change(&mut s);
        s.generation += 1;
        s.frame = None;
        s.error = None;
        self.shared.1.notify_all();
    }

    pub fn select(&self, source: &str) {
        self.restart(|s| s.source = source.into());
    }

    /// Turns the camera off while nobody is looking, to save the battery.
    pub fn set_wanted(&self, wanted: bool) {
        if self.shared.0.lock().unwrap().wanted != wanted {
            self.restart(|s| s.wanted = wanted);
        }
    }

    pub fn latest(&self) -> Option<(u64, Arc<Photo>)> {
        self.shared.0.lock().unwrap().frame.clone()
    }

    pub fn error(&self) -> Option<String> {
        self.shared.0.lock().unwrap().error.clone()
    }
}

fn run((state, wake): &(Mutex<State>, Condvar), flip: bool, changed: &dyn Fn()) {
    loop {
        let (generation, source) = {
            let s = wake.wait_while(state.lock().unwrap(), |s| !s.wanted).unwrap();
            (s.generation, s.source.clone())
        };
        let mut give = |photo: Photo| {
            let photo = Arc::new(photo.into_square());
            let mut s = state.lock().unwrap();
            if s.generation != generation {
                return false;
            }
            s.count += 1;
            s.frame = Some((s.count, photo));
            s.error = None;
            drop(s);
            changed();
            true
        };
        let result = resolve(&source).and_then(|id| match id.strip_prefix("pi:") {
            Some(index) => read_pi(index, flip, &mut give),
            None => read_usb(&id, flip, &mut give),
        });
        if let Err(problem) = result {
            let mut s = state.lock().unwrap();
            if s.generation == generation {
                s.frame = None;
                s.error = Some(problem);
                changed();
                // Try again shortly, or at once if another camera is chosen
                drop(wake.wait_timeout_while(s, Duration::from_secs(2), |s| s.generation == generation));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_a_stream_cut_anywhere() {
        let one = [&[0xff, 0xd8][..], &[1, 2, 0xff, 0, 3], &[0xff, 0xd9]].concat();
        let two = [&[0xff, 0xd8][..], &[9; 40], &[0xff, 0xd9]].concat();
        let all = [&b"junk"[..], &one, &two].concat();
        for size in 1..all.len() {
            let mut s = Splitter::default();
            let got: Vec<_> = all.chunks(size).filter_map(|c| s.push(c)).collect();
            assert_eq!(got.last(), Some(&two), "chunks of {size}");
            assert!(got.len() == 1 || got[0] == one);
        }
    }

    #[test]
    fn lists_pi_cameras_without_webcams() {
        let text = "Available cameras\n---\n0 : imx708 [4608x2592 10-bit RGGB] (/base/axi/i2c@88000/imx708@1a)\n    \
                    Modes: 'SRGGB10_CSI2P' : 1536x864 [120.13 fps - (768, 432)/3072x1728 crop]\n1 : HD Webcam [1280x720] (/base/axi/usb@200000-1:1.0)";
        let found = parse_pi_cameras(text);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].id.as_str(), found[0].name.as_str()), ("pi:0", "Pi camera (imx708)"));
    }

    #[test]
    fn checks_sources() {
        for s in ["auto", "pi", "pi:1", "usb", "/dev/video12"] { assert!(valid_source(s), "{s}"); }
        for s in ["", "none", "pi:", "pi:x", "/dev/video", "/dev/video1/../x", "/dev/sda"] { assert!(!valid_source(s), "{s}"); }
    }

    #[test]
    fn converts_yuyv_and_crops() {
        // white, black / with one padding pair per row
        let row = [235, 128, 16, 128, 0, 0];
        let photo = from_yuyv(&[row, row].concat(), 2, 2, 6);
        assert_eq!(photo.rgb, [255, 255, 255, 0, 0, 0, 255, 255, 255, 0, 0, 0]);
        let wide = Photo { width: 4, height: 2, rgb: (0..24).collect() }.into_square();
        assert_eq!((wide.width, wide.rgb), (2, vec![3, 4, 5, 6, 7, 8, 15, 16, 17, 18, 19, 20]));
    }
}
