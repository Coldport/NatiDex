//! The app window: a full-screen viewfinder with results on top.
//! Laid out for the HackberryPi's 720x720 screen, and usable entirely from its keyboard.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use eframe::egui::{self, pos2, vec2, Align2, Color32, FontFamily, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Ui};
use serde_json::Value;

use crate::camera::{self, Camera, Info};
use crate::engine::{Engine, Photo, Prediction, Res};
use crate::setup::{home, stamp, Config};

const UNSURE: f32 = 0.35;
const GREEN: Color32 = Color32::from_rgb(48, 209, 88);
const TEAL: Color32 = Color32::from_rgb(64, 200, 224);
const AMBER: Color32 = Color32::from_rgb(255, 179, 64);
const RED: Color32 = Color32::from_rgb(255, 105, 97);
const WHITE: Color32 = Color32::WHITE;
const SOFT: Color32 = Color32::from_rgb(174, 174, 178);
const PANEL: Color32 = Color32::from_rgb(28, 28, 30);
const RAISED: Color32 = Color32::from_rgb(44, 44, 46);

enum Msg {
    Ready,
    Broken(String),
    Result { live: bool, turn: u64, result: Res<Vec<Prediction>> },
    Photo(Res<Photo>),
    Cameras(Vec<Info>),
}

struct Job {
    photo: Arc<Photo>,
    live: bool,
    turn: u64,
}

struct Article {
    prediction: Prediction,
    image: Option<egui::TextureHandle>,
    risks: String,
    facts: Vec<(String, String)>,
    text: String,
}

enum Sheet {
    Article(Article),
    Cameras(Option<Vec<Info>>),
}

struct App {
    config: Config,
    camera: Camera,
    jobs: Sender<Job>,
    inbox: Receiver<Msg>,
    outbox: Sender<Msg>,
    view: Option<egui::TextureHandle>,
    shown: u64,
    /// The photo being identified, and since when
    still: Option<(egui::TextureHandle, Instant)>,
    ready: bool,
    live: bool,
    busy: bool,
    choosing: bool,
    /// Results from before the last change of mode are ignored
    turn: u64,
    next_live: Instant,
    results: Vec<Prediction>,
    selected: usize,
    error: Option<String>,
    sheet: Option<Sheet>,
    installed: Option<SystemTime>,
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok()?.modified().ok()
}

pub fn open(model: &Path) -> Res<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_title("NatiDex").with_app_id("natidex")
            .with_inner_size([720.0, 720.0]).with_min_inner_size([320.0, 320.0]).with_maximized(true),
        ..Default::default()
    };
    let model = model.to_path_buf();
    eframe::run_native("natidex", options, Box::new(|cc| Ok(Box::new(App::new(&cc.egui_ctx, model)))))
        .map_err(|e| format!("Could not open the window: {e}"))
}

fn regular(size: f32) -> FontId {
    FontId::proportional(size)
}

fn bold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("bold".into()))
}

fn texture(ctx: &egui::Context, name: &str, photo: &Photo) -> egui::TextureHandle {
    ctx.load_texture(name, pixels(photo), egui::TextureOptions::LINEAR)
}

fn pixels(photo: &Photo) -> egui::ColorImage {
    egui::ColorImage::from_rgb([photo.width, photo.height], &photo.rgb)
}

/// Text cut short with an ellipsis to fit `width`. Returns its size.
fn line(ui: &Ui, at: Pos2, text: &str, font: FontId, color: Color32, italic: bool, width: f32) -> egui::Vec2 {
    let mut job = egui::text::LayoutJob::single_section(
        text.into(), egui::TextFormat { font_id: font, color, italics: italic, ..Default::default() });
    job.wrap = egui::text::TextWrapping::truncate_at_width(width);
    let galley = ui.painter().layout_job(job);
    let size = galley.size();
    ui.painter().galley(at, galley, color);
    size
}

fn gradient(ui: &Ui, r: Rect, corners: [Color32; 4]) {
    let mut mesh = egui::Mesh::default();
    for (p, c) in [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom()].into_iter().zip(corners) {
        mesh.colored_vertex(p, c);
    }
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    ui.painter().add(mesh);
}

fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let m = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t) as u8;
    Color32::from_rgb(m(a.r(), b.r()), m(a.g(), b.g()), m(a.b(), b.b()))
}

/// A disc shaded from green at the top left to teal at the bottom right.
fn shutter(ui: &Ui, centre: Pos2, radius: f32, dim: f32) {
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(centre, mix(GREEN, TEAL, 0.5).gamma_multiply(dim));
    for i in 0..64u32 {
        let a = i as f32 / 64.0 * std::f32::consts::TAU;
        let t = 0.5 + 0.35 * (a.cos() + a.sin());
        mesh.colored_vertex(centre + radius * vec2(a.cos(), a.sin()), mix(GREEN, TEAL, t.clamp(0.0, 1.0)).gamma_multiply(dim));
        mesh.add_triangle(0, i + 1, (i + 1) % 64 + 1);
    }
    ui.painter().add(mesh);
    ui.painter().circle_stroke(centre, radius + 5.0, Stroke::new(3.0, WHITE.gamma_multiply(dim)));
}

/// Article text without its markup.
fn plain(html: &str) -> String {
    let (mut out, mut tag) = (String::new(), None::<String>);
    for c in html.chars() {
        match (&mut tag, c) {
            (None, '<') => tag = Some(String::new()),
            (None, _) => out.push(if c.is_whitespace() { ' ' } else { c }),
            (Some(t), '>') => {
                if t.starts_with("/p") || t.starts_with("/li") || t.starts_with("/h") || t.starts_with("br") {
                    out.push('\n');
                }
                tag = None;
            }
            (Some(t), _) => t.push(c),
        }
    }
    for (from, to) in [("&nbsp;", " "), ("&#160;", " "), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&#39;", "'"), ("&amp;", "&"), (" ()", "")] {
        out = out.replace(from, to);
    }
    let lines: Vec<_> = out.lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|l| !l.is_empty()).collect();
    lines.join("\n\n")
}

/// Asks for a photo with the desktop's own file window.
fn choose_photo() -> Option<Res<Photo>> {
    let out = Command::new("zenity")
        .args(["--file-selection", "--title=Choose a photo", "--file-filter=Photos | *.jpg *.jpeg *.png *.webp *.JPG *.JPEG *.PNG"])
        .output();
    let Ok(out) = out else {
        return Some(Err("Choosing a photo needs zenity. Run: sudo apt install zenity".into()));
    };
    let path = String::from_utf8_lossy(&out.stdout).trim_end_matches('\n').to_string();
    if path.is_empty() {
        return None; // cancelled
    }
    Some(std::fs::read(&path).map_err(|e| e.to_string()).and_then(|bytes| Photo::decode(&bytes)))
}

impl App {
    fn new(ctx: &egui::Context, model: PathBuf) -> App {
        let mut fonts = egui::FontDefinitions::empty();
        for (name, family, data) in [
            ("inter", FontFamily::Proportional, &include_bytes!("../assets/Inter-Regular.ttf")[..]),
            ("inter-bold", FontFamily::Name("bold".into()), &include_bytes!("../assets/Inter-SemiBold.ttf")[..]),
        ] {
            fonts.font_data.insert(name.into(), Arc::new(egui::FontData::from_static(data)));
            fonts.families.insert(family, vec![name.into()]);
        }
        fonts.families.insert(FontFamily::Monospace, vec!["inter".into()]);
        ctx.set_fonts(fonts);
        ctx.set_theme(egui::Theme::Dark);

        let config = Config::load();
        let repaint = ctx.clone();
        let camera = Camera::start(&config.camera, config.flip, move || repaint.request_repaint());

        let (jobs, todo) = channel::<Job>();
        let (outbox, inbox) = channel();
        let (send, repaint) = (outbox.clone(), ctx.clone());
        thread::spawn(move || {
            let say = |m| { let _ = send.send(m); repaint.request_repaint(); };
            let mut engine = match Engine::load(&model) {
                Ok(e) => { say(Msg::Ready); e }
                Err(e) => return say(Msg::Broken(format!("Could not load the model: {e}"))),
            };
            for job in todo {
                say(Msg::Result { live: job.live, turn: job.turn, result: engine.predict(&job.photo, 4) });
            }
        });

        App {
            config, camera, jobs, inbox, outbox, view: None, shown: 0, still: None, ready: false, live: false,
            busy: false, choosing: false, turn: 0, next_live: Instant::now(), results: vec![], selected: 0, error: None,
            sheet: None, installed: modified(&stamp()),
        }
    }

    /// Runs `work` off the screen thread and delivers what it returns.
    fn background(&self, ctx: &egui::Context, work: impl FnOnce() -> Msg + Send + 'static) {
        let (send, ctx) = (self.outbox.clone(), ctx.clone());
        thread::spawn(move || { let _ = send.send(work()); ctx.request_repaint(); });
    }

    fn reset(&mut self) {
        self.turn += 1;
        self.still = None;
        self.busy = false;
        self.live = false;
        self.results.clear();
        self.selected = 0;
        self.error = None;
    }

    fn submit(&mut self, photo: Arc<Photo>, live: bool) {
        self.busy = true;
        let _ = self.jobs.send(Job { photo, live, turn: self.turn });
    }

    fn identify(&mut self, ctx: &egui::Context) {
        if self.still.is_some() {
            return self.reset();
        }
        if !self.ready {
            return;
        }
        if let Some((_, frame)) = self.camera.latest() {
            self.reset();
            self.still = Some((texture(ctx, "still", &frame), Instant::now()));
            self.submit(frame, false);
        }
    }

    fn toggle_live(&mut self) {
        let on = !self.live && self.ready && self.view.is_some();
        self.reset();
        self.live = on;
    }

    fn pick_photo(&mut self, ctx: &egui::Context) {
        if self.ready && !self.choosing {
            self.choosing = true;
            self.background(ctx, || Msg::Photo(choose_photo().unwrap_or(Err(String::new()))));
        }
    }

    fn show_cameras(&mut self, ctx: &egui::Context) {
        self.sheet = Some(Sheet::Cameras(None));
        self.background(ctx, || Msg::Cameras(camera::list()));
    }

    fn use_camera(&mut self, id: &str) {
        self.reset();
        self.sheet = None;
        self.view = None;
        self.camera.select(id);
        self.config.camera = id.into();
        self.error = self.config.save().err();
    }

    fn show_article(&mut self, ctx: &egui::Context) {
        let Some(prediction) = self.results.get(self.selected).cloned() else { return };
        let wiki = home().join("wiki");
        let v: Value = std::fs::read(wiki.join(format!("{}.json", prediction.key))).ok()
            .and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let image = std::fs::read(wiki.join("img").join(format!("{}.jpg", prediction.key))).ok()
            .and_then(|b| Photo::decode(&b).ok()).map(|p| texture(ctx, "article", &p));
        let facts = &v["facts"];
        let risks: Vec<_> = ["venomous", "poisonous", "dangerous"].into_iter()
            .filter(|k| facts[*k].as_bool().unwrap_or(!facts[*k].is_null())).collect();
        let mut text = plain(v["extract_html"].as_str().unwrap_or_default());
        if text.is_empty() {
            text = v["description"].as_str().unwrap_or("There is no offline article for this species.").into();
        }
        self.live = false;
        self.sheet = Some(Sheet::Article(Article {
            image, text, risks: risks.join(", "),
            facts: ["size", "mass", "speed", "lifespan", "habitat"].into_iter()
                .filter_map(|k| Some((k[..1].to_uppercase() + &k[1..], facts[k].as_str()?.to_string()))).collect(),
            prediction,
        }));
    }

    fn receive(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.inbox.try_recv() {
            match msg {
                Msg::Ready => self.ready = true,
                Msg::Broken(e) => self.error = Some(e),
                Msg::Result { turn, .. } if turn != self.turn => {}
                Msg::Result { live, result, .. } => {
                    self.busy = false;
                    self.next_live = Instant::now() + Duration::from_millis(150);
                    match result {
                        Ok(r) => { self.results = r; self.selected = 0 }
                        Err(e) => { self.error = Some(e); self.live &= !live }
                    }
                }
                Msg::Photo(result) => {
                    self.choosing = false;
                    match result {
                        Ok(photo) => {
                            self.reset();
                            let scale = (1024.0 / photo.width.max(photo.height) as f32).min(1.0);
                            let fit = |n: usize| ((n as f32 * scale) as usize).max(1);
                            if let Ok(small) = photo.resized(fit(photo.width), fit(photo.height)) {
                                self.still = Some((texture(ctx, "still", &small), Instant::now()));
                            }
                            self.submit(Arc::new(photo), false);
                        }
                        Err(e) if e.is_empty() => {}
                        Err(e) => self.error = Some(e),
                    }
                }
                Msg::Cameras(found) => {
                    if let Some(Sheet::Cameras(list)) = &mut self.sheet {
                        *list = Some(found);
                    }
                }
            }
        }
    }

    fn keys(&mut self, ctx: &egui::Context) {
        let pressed = |k| ctx.input(|i| i.key_pressed(k) && i.modifiers.is_none());
        if self.sheet.is_some() {
            if pressed(Key::Escape) || pressed(Key::Backspace) {
                self.sheet = None;
            }
            return;
        }
        if pressed(Key::Space) {
            self.identify(ctx);
        } else if pressed(Key::L) {
            self.toggle_live();
        } else if pressed(Key::P) {
            self.pick_photo(ctx);
        } else if pressed(Key::C) {
            self.show_cameras(ctx);
        } else if pressed(Key::Escape) {
            self.reset();
        } else if pressed(Key::ArrowDown) {
            self.selected = (self.selected + 1).min(self.results.len().saturating_sub(1));
        } else if pressed(Key::ArrowUp) {
            self.selected = self.selected.saturating_sub(1);
        } else if pressed(Key::Enter) {
            self.show_article(ctx);
        }
    }

    fn picture(&mut self, ui: &mut Ui, stage: Rect) {
        if let Some((seq, frame)) = self.camera.latest() {
            if seq != self.shown && self.still.is_none() {
                self.shown = seq;
                match &mut self.view {
                    Some(t) => t.set(pixels(&frame), egui::TextureOptions::LINEAR),
                    None => self.view = Some(texture(ui.ctx(), "view", &frame)),
                }
            }
        } else if self.still.is_none() {
            self.view = None;
        }
        if let Some(t) = self.still.as_ref().map(|s| &s.0).or(self.view.as_ref()) {
            let size = t.resolution_vec2();
            let fit = size * (stage.width() / size.x).min(stage.height() / size.y);
            let all = Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0));
            ui.painter().image(t.id(), Rect::from_center_size(stage.center(), fit), all, WHITE);
        } else {
            let (title, why) = match self.camera.error() {
                Some(e) => ("No picture", e),
                None => ("Starting the camera", String::new()),
            };
            let c = stage.center() - vec2(0.0, 40.0);
            ui.painter().text(c, Align2::CENTER_BOTTOM, title, bold(26.0), WHITE);
            let text = ui.painter().layout(why, regular(18.0), SOFT, stage.width() - 80.0);
            ui.painter().galley(c + vec2(-text.size().x / 2.0, 10.0), text, SOFT);
        }
    }

    /// Returns the top of the bar.
    fn bar(&mut self, ui: &mut Ui, stage: Rect) -> f32 {
        let height = 104.0;
        let top = stage.bottom() - height;
        let fade = Rect::from_min_max(pos2(stage.left(), top - 70.0), stage.max);
        let (clear, dark) = (Color32::TRANSPARENT, Color32::from_black_alpha(215));
        gradient(ui, fade, [clear, clear, dark, dark]);

        let y = top + height / 2.0 + 2.0;
        let frozen = self.still.is_some();
        let usable = self.ready && (frozen || self.view.is_some());
        let centre = pos2(stage.center().x, y);
        let hit = ui.interact(Rect::from_center_size(centre, vec2(84.0, 84.0)), ui.scope_id().with("go"), Sense::click());
        let dim = if !usable { 0.35 } else if hit.is_pointer_button_down_on() { 0.75 } else { 1.0 };
        shutter(ui, centre, 30.0, dim);
        if frozen {
            for (a, b) in [(-1.0, 1.0), (1.0, -1.0)] {
                ui.painter().line_segment([centre + 9.0 * vec2(-1.0, a), centre + 9.0 * vec2(1.0, b)], Stroke::new(3.5, WHITE));
            }
        }
        if hit.clicked() {
            self.identify(&ui.ctx().clone());
        }

        let wide = ((stage.width() / 2.0 - 60.0 - 16.0 - 10.0) / 2.0).min(118.0);
        let inner = 60.0 + 10.0 + wide / 2.0;
        let buttons = [
            ("Live", "L", -inner, self.live, self.ready && self.view.is_some()),
            ("Photo", "P", inner, false, self.ready),
            ("Camera", "C", inner + wide + 10.0, false, true),
        ];
        let mut clicked = None;
        for (name, key, x, on, enabled) in buttons {
            let r = Rect::from_center_size(pos2(centre.x + x, y), vec2(wide, 52.0));
            let hit = ui.interact(r, ui.scope_id().with(name), Sense::click());
            let fill = if on { GREEN } else if hit.hovered() { Color32::from_rgba_unmultiplied(72, 72, 74, 235) } else { Color32::from_rgba_unmultiplied(44, 44, 46, 215) };
            let ink = if on { Color32::BLACK } else { WHITE }.gamma_multiply(if enabled { 1.0 } else { 0.4 });
            ui.painter().rect_filled(r, 26.0, fill);
            let label = ui.painter().layout_no_wrap(name.into(), bold(17.0), ink);
            let hint = ui.painter().layout_no_wrap(key.into(), regular(15.0), ink.gamma_multiply(0.65));
            let left = r.center().x - (label.size().x + 8.0 + hint.size().x) / 2.0;
            let (lw, lh, hh) = (label.size().x, label.size().y, hint.size().y);
            ui.painter().galley(pos2(left, y - lh / 2.0), label, ink);
            ui.painter().galley(pos2(left + lw + 8.0, y - hh / 2.0 + 0.5), hint, ink);
            if hit.clicked() && enabled {
                clicked = Some(name);
            }
        }
        let ctx = ui.ctx().clone();
        match clicked {
            Some("Live") => self.toggle_live(),
            Some("Photo") => self.pick_photo(&ctx),
            Some("Camera") => self.show_cameras(&ctx),
            _ => {}
        }
        top
    }

    fn note(&self, ui: &Ui, stage: Rect, text: &str, color: Color32) {
        let text = ui.painter().layout(text.into(), regular(17.0), color, stage.width() - 72.0);
        let r = Rect::from_min_size(stage.left_top() + vec2(16.0, 16.0), text.size() + vec2(32.0, 22.0));
        ui.painter().rect_filled(r, 18.0, Color32::from_black_alpha(205));
        ui.painter().galley(r.min + vec2(16.0, 11.0), text, color);
    }

    fn card(&mut self, ui: &mut Ui, stage: Rect, bottom: f32) {
        let Some(best) = self.results.first() else { return };
        let sure = best.confidence >= UNSURE;
        // Live keeps the picture clear and shows only the best match
        let others = if self.live { 0 } else { self.results.len() - 1 };
        let (first, row) = (92.0, 44.0);
        let height = first + others as f32 * row + if others > 0 { 8.0 } else { 0.0 };
        let r = Rect::from_min_max(pos2(stage.left() + 14.0, bottom - height), pos2(stage.right() - 14.0, bottom));
        ui.painter().rect_filled(r, 24.0, Color32::from_rgba_unmultiplied(28, 28, 30, 232));

        let mut open = None;
        let mut y = r.top();
        for (i, p) in self.results.iter().take(1 + others).enumerate() {
            let h = if i == 0 { first } else { row };
            let line_rect = Rect::from_min_size(pos2(r.left(), y), vec2(r.width(), h));
            let hit = ui.interact(line_rect, ui.scope_id().with(("result", i)), Sense::click());
            if others > 0 && i == self.selected || hit.hovered() {
                ui.painter().rect_filled(line_rect.shrink2(vec2(6.0, if i == 0 { 6.0 } else { 1.0 })), 18.0, Color32::from_white_alpha(22));
            }
            if hit.clicked() {
                open = Some(i);
            }
            let percent = format!("{:.0}%", p.confidence * 100.0);
            let color = if i > 0 { SOFT } else if sure { GREEN } else { AMBER };
            let font = if i == 0 { bold(28.0) } else { regular(17.0) };
            let middle = if i == 0 { y + 30.0 } else { y + h / 2.0 };
            let used = ui.painter().text(pos2(r.right() - 22.0, middle), Align2::RIGHT_CENTER, percent, font, color).width();
            let (left, room) = (r.left() + 22.0, r.width() - 44.0 - used - 14.0);
            if i == 0 {
                line(ui, pos2(left, y + 13.0), p.title(), bold(27.0), WHITE, false, room);
                if !p.common.is_empty() {
                    line(ui, pos2(left, y + 47.0), &p.species, regular(16.0), SOFT, true, room);
                }
                let track = Rect::from_min_size(pos2(left, y + 75.0), vec2(r.width() - 44.0, 5.0));
                ui.painter().rect_filled(track, 3.0, Color32::from_white_alpha(34));
                let fill = Rect::from_min_size(track.min, vec2((track.width() * p.confidence).max(5.0), 5.0));
                let end = if sure { TEAL } else { RED };
                gradient(ui, fill, [color, end, end, color]);
            } else {
                let used = line(ui, pos2(left, middle - 10.0), p.title(), regular(17.0), WHITE, false, room).x;
                if !p.common.is_empty() && room - used > 60.0 {
                    line(ui, pos2(left + used + 10.0, middle - 9.0), &p.species, regular(15.0), SOFT, true, room - used - 10.0);
                }
            }
            y += h;
        }
        if let Some(i) = open {
            self.selected = i;
            self.show_article(&ui.ctx().clone());
        }
        if !sure && !self.live {
            self.note(ui, stage, "Not a confident match. Move closer, or fill the screen with the subject.", AMBER);
        }
    }

    fn sheet(&mut self, ui: &mut Ui, stage: Rect) {
        let mut close = false;
        let mut chosen = None;
        let current = self.config.camera.clone();
        let Some(sheet) = &self.sheet else { return };
        ui.painter().rect_filled(ui.max_rect(), 0.0, Color32::BLACK);
        ui.painter().rect_filled(stage, 0.0, PANEL);

        let done = Rect::from_min_size(pos2(stage.right() - 104.0, stage.top() + 16.0), vec2(84.0, 42.0));
        let title = match sheet { Sheet::Article(a) => a.prediction.title(), Sheet::Cameras(_) => "Camera" };
        line(ui, stage.min + vec2(24.0, 18.0), title, bold(27.0), WHITE, false, stage.width() - 150.0);
        let hit = ui.interact(done, ui.scope_id().with("done"), Sense::click());
        ui.painter().rect_filled(done, 21.0, if hit.hovered() { Color32::from_rgb(58, 58, 60) } else { RAISED });
        ui.painter().text(done.center(), Align2::CENTER_CENTER, "Done", bold(17.0), GREEN);
        close |= hit.clicked();

        let body = Rect::from_min_max(stage.min + vec2(24.0, 72.0), stage.max - vec2(24.0, 0.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(body), |ui| {
            ui.spacing_mut().item_spacing = vec2(0.0, 12.0);
            // Arrow keys scroll, for keyboards without a pointer
            let keys = ui.input(|i| i.key_down(Key::ArrowUp) as i32 - i.key_down(Key::ArrowDown) as i32);
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                if keys != 0 {
                    ui.scroll_with_delta(vec2(0.0, keys as f32 * 14.0));
                    ui.ctx().request_repaint();
                }
                let width = ui.available_width();
                let write = |ui: &mut Ui, text: &str, font, color| {
                    ui.add(egui::Label::new(egui::RichText::new(text).font(font).color(color)).wrap().selectable(false));
                };
                match sheet {
                    Sheet::Article(a) => {
                        if !a.prediction.common.is_empty() {
                            ui.add(egui::Label::new(egui::RichText::new(&a.prediction.species).font(regular(18.0)).color(SOFT).italics()).selectable(false));
                        }
                        if let Some(t) = &a.image {
                            let size = t.resolution_vec2();
                            let (r, _) = ui.allocate_exact_size(vec2(width, (width * size.y / size.x).min(320.0)), Sense::hover());
                            // Fill the width and trim the top and bottom
                            let trim = (1.0 - (r.height() / r.width()) * size.x / size.y).max(0.0) / 2.0;
                            egui::Image::new((t.id(), r.size())).uv(Rect::from_min_max(pos2(0.0, trim), pos2(1.0, 1.0 - trim)))
                                .corner_radius(18.0).paint_at(ui, r);
                        }
                        if !a.risks.is_empty() {
                            write(ui, &format!("The article mentions: {}", a.risks), bold(18.0), RED);
                        }
                        for (name, value) in &a.facts {
                            ui.horizontal_top(|ui| {
                                let (r, _) = ui.allocate_exact_size(vec2(100.0, 22.0), Sense::hover());
                                line(ui, r.min, name, regular(17.0), SOFT, false, r.width());
                                write(ui, value, regular(17.0), WHITE);
                            });
                        }
                        write(ui, &a.text, regular(18.0), Color32::from_rgb(229, 229, 234));
                    }
                    Sheet::Cameras(None) => write(ui, "Looking for cameras", regular(18.0), SOFT),
                    Sheet::Cameras(Some(found)) => {
                        let automatic = Info { id: "auto".into(), name: "Automatic".into() };
                        for (i, c) in std::iter::once(&automatic).chain(found).enumerate() {
                            let (r, _) = ui.allocate_exact_size(vec2(width, 60.0), Sense::hover());
                            let hit = ui.interact(r, ui.scope_id().with(("camera", i)), Sense::click());
                            let on = c.id == current;
                            ui.painter().rect_filled(r, 18.0, if hit.hovered() { Color32::from_rgb(58, 58, 60) } else { RAISED });
                            if on {
                                ui.painter().rect_stroke(r, 18.0, Stroke::new(2.0, GREEN), StrokeKind::Inside);
                            }
                            // Number keys choose without a pointer
                            ui.painter().text(r.left_center() + vec2(20.0, 0.0), Align2::LEFT_CENTER, i + 1, regular(17.0), SOFT);
                            line(ui, r.left_center() + vec2(48.0, -11.0), &c.name, bold(18.0), WHITE, false, width - 200.0);
                            ui.painter().text(r.right_center() - vec2(20.0, 0.0), Align2::RIGHT_CENTER,
                                              if i == 0 { "" } else { &c.id }, regular(16.0), SOFT);
                            let digit = Key::from_name(&(i + 1).to_string());
                            if hit.clicked() || digit.is_some_and(|k| ui.input(|s| s.key_pressed(k))) {
                                chosen = Some(c.id.clone());
                            }
                        }
                        if found.is_empty() {
                            write(ui, "No cameras found. Plug in a USB camera, or check the Pi camera cable.", regular(18.0), SOFT);
                        }
                    }
                }
                ui.add_space(24.0);
            });
        });
        if let Some(id) = chosen {
            self.use_camera(&id);
        } else if close {
            self.sheet = None;
        }
    }

    /// After an update, replace this process with the new version.
    fn restart_if_updated(&mut self) {
        let now = modified(&stamp());
        if now.is_some() && now != self.installed {
            self.installed = now;
            self.camera.set_wanted(false);
            thread::sleep(Duration::from_millis(400)); // let go of the camera
            let error = std::os::unix::process::CommandExt::exec(&mut Command::new(home().join("app/natidex-pi")));
            self.camera.set_wanted(true);
            self.error = Some(format!("Close and reopen NatiDex to use the new version ({error})"));
        }
    }
}

impl eframe::App for App {
    fn clear_color(&self, _: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 1.0]
    }

    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.receive(&ctx);
        self.keys(&ctx);
        self.restart_if_updated();

        // Off while minimised, or after a result has been on screen for a while
        let away = ctx.input(|i| i.viewport().minimized == Some(true));
        let resting = self.still.as_ref().is_some_and(|s| s.1.elapsed() > Duration::from_secs(20));
        self.camera.set_wanted(!away && !resting);

        if self.live && !self.busy && self.sheet.is_none() {
            let wait = self.next_live.saturating_duration_since(Instant::now());
            if !wait.is_zero() {
                ctx.request_repaint_after(wait);
            } else if let Some((_, frame)) = self.camera.latest() {
                self.submit(frame, true);
            }
        }

        let all = ui.max_rect();
        ui.painter().rect_filled(all, 0.0, Color32::BLACK);
        let stage = Rect::from_center_size(all.center(), egui::Vec2::splat(all.width().min(all.height())));
        if self.sheet.is_some() {
            self.sheet(ui, stage);
        } else {
            self.picture(ui, stage);
            let top = self.bar(ui, stage);
            self.card(ui, stage, top);
            if let Some(e) = &self.error {
                self.note(ui, stage, e, RED);
            } else if !self.ready {
                self.note(ui, stage, "Loading the model", WHITE);
            } else if self.busy && !self.live {
                self.note(ui, stage, "Identifying", WHITE);
            }
        }
        ctx.request_repaint_after(Duration::from_secs(2)); // notices updates
    }
}

#[cfg(test)]
mod tests {
    use super::plain;

    #[test]
    fn strips_markup() {
        assert_eq!(plain("<p class=\"x\">\n\n</p>\n<p>The <b>mallard</b> (<span></span>) &amp; <i>Anas</i>\nduck</p><p>Two</p>"), "The mallard & Anas duck\n\nTwo");
    }
}
