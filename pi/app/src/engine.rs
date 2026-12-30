//! Model loading and inference.
use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use fast_image_resize as fir;
use image::{DynamicImage, ImageDecoder, ImageReader};
use ort::session::Session;
use ort::value::TensorRef;
use serde_json::Value;

pub type Res<T> = Result<T, String>;

/// Tightly packed RGB pixels.
pub struct Photo {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl Photo {
    /// Decodes a JPEG, PNG or WebP, upright.
    pub fn decode(bytes: &[u8]) -> Res<Photo> {
        let bad = |_| "That file is not a readable image".to_string();
        let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format().map_err(|e| e.to_string())?;
        let mut decoder = reader.into_decoder().map_err(bad)?;
        let turn = decoder.orientation().map_err(bad)?;
        let mut img = DynamicImage::from_decoder(decoder).map_err(bad)?;
        img.apply_orientation(turn);
        let img = img.into_rgb8();
        Ok(Photo { width: img.width() as usize, height: img.height() as usize, rgb: img.into_raw() })
    }

    /// The centre square, which is what the viewfinder shows and what gets identified.
    pub fn into_square(self) -> Photo {
        if self.width == self.height {
            return self;
        }
        let side = self.width.min(self.height);
        let (left, top) = ((self.width - side) / 2, (self.height - side) / 2);
        let mut rgb = Vec::with_capacity(side * side * 3);
        for row in self.rgb.chunks_exact(self.width * 3).skip(top).take(side) {
            rgb.extend_from_slice(&row[left * 3..(left + side) * 3]);
        }
        Photo { width: side, height: side, rgb }
    }

    pub fn turn_around(&mut self) {
        self.rgb.reverse();
        for p in self.rgb.chunks_exact_mut(3) {
            p.swap(0, 2);
        }
    }

    /// Antialiased bilinear, the same as the Pillow resize used on the PC.
    pub fn resized(&self, width: usize, height: usize) -> Res<Photo> {
        let kind = fir::PixelType::U8x3;
        let from = fir::images::ImageRef::new(self.width as u32, self.height as u32, &self.rgb, kind)
            .map_err(|e| e.to_string())?;
        let mut to = fir::images::Image::new(width as u32, height as u32, kind);
        let how = fir::ResizeOptions::new().resize_alg(fir::ResizeAlg::Convolution(fir::FilterType::Bilinear));
        fir::Resizer::new().resize(&from, &mut to, &how).map_err(|e| e.to_string())?;
        Ok(Photo { width, height, rgb: to.into_vec() })
    }
}

#[derive(Clone, Debug)]
pub struct Prediction {
    pub key: String,
    pub species: String,
    pub common: String,
    pub confidence: f32,
}

impl Prediction {
    pub fn title(&self) -> &str {
        if self.common.is_empty() { &self.species } else { &self.common }
    }
}

pub struct Engine {
    session: Session,
    labels: Vec<String>,
    common: HashMap<String, String>,
    size: usize,
    /// Normalised value of every possible byte, per colour
    levels: [[f32; 256]; 3],
    input: Vec<f32>,
}

fn json(path: &Path) -> Res<Value> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn runtime() -> PathBuf {
    if let Some(path) = std::env::var_os("ORT_DYLIB_PATH") {
        return path.into();
    }
    let exe = std::env::current_exe().unwrap_or_default();
    exe.with_file_name("libonnxruntime.so")
}

impl Engine {
    pub fn load(dir: &Path) -> Res<Engine> {
        let manifest = json(&dir.join("manifest.json"))?;
        let names = json(&dir.join("class_labels.json"))?;
        let labels: Vec<String> = (0..names.as_object().map_or(0, |m| m.len()))
            .map(|i| names[i.to_string()].as_str().map(String::from))
            .collect::<Option<_>>()
            .ok_or("class_labels.json is not a numbered list of species")?;
        let common = json(&dir.join("common_names.json")).ok().and_then(|v| serde_json::from_value(v).ok());

        let size = manifest["img_size"].as_u64().filter(|s| (1..=4096).contains(s)).ok_or("Bad img_size")? as usize;
        let number = |key: &str, c: usize| manifest[key][c].as_f64().ok_or(format!("Bad {key} in manifest.json"));
        let mut levels = [[0.0; 256]; 3];
        for (c, table) in levels.iter_mut().enumerate() {
            let (mean, std) = (number("mean", c)?, number("std", c)?);
            for (v, out) in table.iter_mut().enumerate() {
                *out = ((v as f64 / 255.0 - mean) / std) as f32;
            }
        }

        let lib = runtime();
        // ONNX Runtime can report usage to Microsoft; keep that off
        std::env::set_var("ORT_DISABLE_TELEMETRY", "1");
        let env = ort::init_from(&lib)
            .map_err(|e| format!("{}: {e}", lib.display()))?
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())?;
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let session = Session::builder(&env)
            .and_then(|b| Ok(b.with_intra_threads(threads)?))
            .and_then(|mut b| b.commit_from_file(dir.join("model.onnx")))
            .map_err(|e| e.to_string())?;
        Ok(Engine { session, labels, common: common.unwrap_or_default(), size, levels, input: vec![0.0; 3 * size * size] })
    }

    pub fn species(&self) -> usize {
        self.labels.len()
    }

    pub fn predict(&mut self, photo: &Photo, top: usize) -> Res<Vec<Prediction>> {
        // Must match val_tf in LIB/train.py: squash to a square, scale, normalise
        let small = photo.resized(self.size, self.size)?;
        for (c, plane) in self.input.chunks_exact_mut(self.size * self.size).enumerate() {
            let table = &self.levels[c];
            for (out, pixel) in plane.iter_mut().zip(small.rgb.chunks_exact(3)) {
                *out = table[pixel[c] as usize];
            }
        }
        let shape = [1usize, 3, self.size, self.size];
        let input = TensorRef::from_array_view((shape, self.input.as_slice())).map_err(|e| e.to_string())?;
        let output = self.session.run(ort::inputs![input]).map_err(|e| e.to_string())?;
        let (_, scores) = output[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        if scores.len() != self.labels.len() {
            return Err(format!("The model has {} classes but {} names", scores.len(), self.labels.len()));
        }

        let high = scores.iter().copied().fold(f32::MIN, f32::max);
        let total: f32 = scores.iter().map(|s| (s - high).exp()).sum();
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        Ok(order.iter().take(top).map(|&i| {
            let key = self.labels[i].clone();
            Prediction {
                species: key.replace('_', " "),
                common: self.common.get(&key).cloned().unwrap_or_default(),
                confidence: (scores[i] - high).exp() / total,
                key,
            }
        }).collect())
    }
}
