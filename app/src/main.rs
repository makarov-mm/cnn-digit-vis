//! Draw a digit and watch the network recognize it, with every feature map shown live.

use cnn_core::cnn::{Activations, Cnn};
use cnn_core::mnist::{self, Dataset, Split};
use cnn_core::tensor::{Vol, argmax};
use cnn_core::train::{Progress, TrainConfig, train};
use cnn_core::{DATA_DIR, WEIGHTS_FILE};
use macroquad::prelude::*;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;

const DRAW_RES: usize = 280; // the drawing's resolution
const BRUSH_RADIUS: f32 = 11.0; // in drawing pixels

const BACKGROUND: Color = Color::new(0.05, 0.06, 0.08, 1.0);
const LABEL: Color = Color::new(0.85, 0.85, 0.9, 1.0);
const HINT: Color = Color::new(0.7, 0.7, 0.75, 1.0);

fn window_conf() -> Conf {
    Conf {
        window_title: "CNN Feature Maps".to_owned(),
        window_width: 1320,
        window_height: 880,
        high_dpi: true,
        ..Default::default()
    }
}

#[macroquad::main(window_conf)]
async fn main() {
    let mut stage = match Cnn::load(WEIGHTS_FILE) {
        Ok(net) => Stage::Ready(Box::new(Viewer::new(net))),
        Err(_) if Dataset::exists(DATA_DIR, Split::Train) => {
            Stage::Training { updates: start_training(), status: "starting...".to_owned(), done: 0.0 }
        }
        Err(_) => Stage::NoData,
    };
    let mut canvas = Canvas::new();
    let panel = Rect::new(40.0, 80.0, 280.0, 280.0);
    let button = Rect::new(40.0, 372.0, 130.0, 36.0);

    loop {
        clear_background(BACKGROUND);
        stage.poll();

        if let Stage::Ready(viewer) = &mut stage {
            let mouse = Vec2::from(mouse_position());
            let mut changed = canvas.draw_with_mouse(panel);
            if is_mouse_button_pressed(MouseButton::Left) && button.contains(mouse) {
                canvas.clear();
                changed = true;
            }
            if changed {
                viewer.recognize(&canvas.ink);
            }
        }

        draw_text("Draw a digit", panel.x, panel.y - 12.0, 24.0, WHITE);
        canvas.draw(panel);
        draw_rectangle_lines(panel.x, panel.y, panel.w, panel.h, 2.0, Color::new(0.4, 0.45, 0.55, 1.0));
        draw_rectangle(button.x, button.y, button.w, button.h, Color::new(0.2, 0.2, 0.25, 1.0));
        draw_rectangle_lines(button.x, button.y, button.w, button.h, 1.5, Color::new(0.5, 0.5, 0.6, 1.0));
        draw_text("Clear", button.x + 36.0, button.y + 24.0, 22.0, WHITE);

        match &stage {
            Stage::NoData => {
                draw_text("MNIST data not found.", 40.0, 470.0, 24.0, Color::new(1.0, 0.6, 0.4, 1.0));
                draw_text(format!("See README: put the 4 .gz files in ./{DATA_DIR},"), 40.0, 500.0, 20.0, WHITE);
                draw_text(format!("or a trained {WEIGHTS_FILE} in this folder."), 40.0, 524.0, 20.0, WHITE);
            }
            Stage::Training { status, done, .. } => {
                draw_text("Training the network...", 40.0, 470.0, 24.0, Color::new(0.5, 0.9, 1.0, 1.0));
                draw_text(status, 40.0, 500.0, 22.0, WHITE);
                draw_rectangle(40.0, 514.0, 280.0, 8.0, Color::new(0.2, 0.2, 0.25, 1.0));
                draw_rectangle(40.0, 514.0, 280.0 * done, 8.0, Color::new(0.5, 0.9, 1.0, 1.0));
                draw_text("(first run only, then weights are cached)", 40.0, 546.0, 18.0, HINT);
            }
            Stage::Failed(error) => {
                draw_text("Training failed:", 40.0, 470.0, 24.0, Color::new(1.0, 0.6, 0.4, 1.0));
                draw_text(error, 40.0, 500.0, 20.0, WHITE);
            }
            Stage::Ready(viewer) => viewer.draw(),
        }

        let help = "Hold left mouse button to draw.  Each feature map is one channel; brighter = stronger activation.";
        draw_text(help, 40.0, screen_height() - 16.0, 18.0, HINT);

        next_frame().await;
    }
}

enum Stage {
    NoData,
    Training { updates: Receiver<Update>, status: String, done: f32 },
    Failed(String),
    Ready(Box<Viewer>),
}

/// From the training thread.
enum Update {
    Progress { status: String, done: f32 },
    Trained(Box<Cnn>),
    Failed(String),
}

impl Stage {
    /// Takes in what the training thread sent.
    fn poll(&mut self) {
        let Stage::Training { updates, status, done } = self else { return };
        let next = loop {
            match updates.try_recv() {
                Ok(Update::Progress { status: s, done: d }) => (*status, *done) = (s, d),
                Ok(Update::Trained(net)) => break Stage::Ready(Box::new(Viewer::new(*net))),
                Ok(Update::Failed(error)) => break Stage::Failed(error),
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => break Stage::Failed("the training stopped unexpectedly".to_owned()),
            }
        };
        *self = next;
    }
}

/// Trains in the background, saves the weights, and reports back.
fn start_training() -> Receiver<Update> {
    let (updates, receiver) = mpsc::channel();
    thread::spawn(move || {
        let data = match Dataset::load(DATA_DIR, Split::Train) {
            Ok(data) => data,
            Err(e) => {
                let _ = updates.send(Update::Failed(e.to_string()));
                return;
            }
        };
        let test = Dataset::load(DATA_DIR, Split::Test).ok(); // without it, no accuracy to show
        let config = TrainConfig::default();
        let epochs = config.epochs;
        let mut accuracy = String::new();
        let net = train(&data, test.as_ref(), &config, |progress| {
            let (epoch, fraction) = match progress {
                Progress::Batch { epoch, done, total } => (epoch, done as f32 / total as f32),
                Progress::Epoch { epoch, accuracy: Some(a), .. } => {
                    accuracy = format!("  test acc {a:.1}%");
                    (epoch, 1.0)
                }
                Progress::Epoch { epoch, .. } => (epoch, 1.0),
            };
            let status = format!("epoch {}/{epochs}{accuracy}", epoch + 1);
            let _ = updates.send(Update::Progress { status, done: (epoch as f32 + fraction) / epochs as f32 });
        });
        if let Err(e) = net.save(WEIGHTS_FILE) {
            eprintln!("could not save {WEIGHTS_FILE}: {e}");
        }
        let _ = updates.send(Update::Trained(Box::new(net)));
    });
    receiver
}

/// The drawing: ink from 0 to 1 per pixel, shown through a texture.
struct Canvas {
    ink: Vec<f32>,
    texture: Texture2D,
    pixels: Vec<u8>,
    stroke: Option<Vec2>, // where the pen was in the last frame, in drawing pixels
}

impl Canvas {
    fn new() -> Self {
        let texture = Texture2D::from_rgba8(DRAW_RES as u16, DRAW_RES as u16, &vec![0; DRAW_RES * DRAW_RES * 4]);
        let mut canvas = Self {
            ink: vec![0.0; DRAW_RES * DRAW_RES],
            texture,
            pixels: vec![0; DRAW_RES * DRAW_RES * 4],
            stroke: None,
        };
        canvas.refresh();
        canvas
    }

    /// Paints where the left mouse button is held inside `area`; returns whether the ink changed.
    fn draw_with_mouse(&mut self, area: Rect) -> bool {
        let mouse = Vec2::from(mouse_position());
        if !is_mouse_button_down(MouseButton::Left) || !area.contains(mouse) {
            self.stroke = None;
            return false;
        }
        let at = (mouse - area.point()) / area.size() * DRAW_RES as f32;
        // Dabs along the way from the last frame's position, close enough to leave no gaps.
        let from = self.stroke.unwrap_or(at);
        let dabs = (from.distance(at) / (BRUSH_RADIUS / 4.0)).ceil().max(1.0) as usize;
        for i in 0..=dabs {
            self.dab(from.lerp(at, i as f32 / dabs as f32));
        }
        self.stroke = Some(at);
        self.refresh();
        true
    }

    fn clear(&mut self) {
        self.ink.fill(0.0);
        self.refresh();
    }

    /// A round dab of the soft brush.
    fn dab(&mut self, center: Vec2) {
        let reach = BRUSH_RADIUS.ceil() as i32;
        let (cx, cy) = (center.x as i32, center.y as i32);
        for y in (cy - reach).max(0)..=(cy + reach).min(DRAW_RES as i32 - 1) {
            for x in (cx - reach).max(0)..=(cx + reach).min(DRAW_RES as i32 - 1) {
                let d = (((x - cx).pow(2) + (y - cy).pow(2)) as f32).sqrt();
                if d <= BRUSH_RADIUS {
                    let ink = &mut self.ink[y as usize * DRAW_RES + x as usize];
                    *ink = ink.max(1.0 - d / BRUSH_RADIUS);
                }
            }
        }
    }

    /// Brings the texture up to date with the ink.
    fn refresh(&mut self) {
        let (paper, pen) = (Color::new(0.1, 0.1, 0.13, 1.0), Color::new(0.95, 0.95, 1.0, 1.0));
        for (pixel, &ink) in self.pixels.chunks_exact_mut(4).zip(&self.ink) {
            let mix = |a: f32, b: f32| ((a + (b - a) * ink) * 255.0) as u8;
            pixel.copy_from_slice(&[mix(paper.r, pen.r), mix(paper.g, pen.g), mix(paper.b, pen.b), 255]);
        }
        self.texture.update_from_bytes(DRAW_RES as u32, DRAW_RES as u32, &self.pixels);
    }

    fn draw(&self, area: Rect) {
        let params = DrawTextureParams { dest_size: Some(area.size()), ..Default::default() };
        draw_texture_ex(&self.texture, area.x, area.y, WHITE, params);
    }
}

/// The network and what it makes of the drawing, with every layer shown as heatmaps.
struct Viewer {
    net: Cnn,
    act: Activations,
    input: Vol,
    input_map: Maps,
    conv1: Maps,
    pool1: Maps,
    conv2: Maps,
    pool2: Maps,
    filters: Maps,
}

impl Viewer {
    fn new(net: Cnn) -> Self {
        let filters = Maps::new(net.conv1.out_c, net.conv1.k, net.conv1.k);
        let mut viewer = Self {
            act: Activations::default(),
            input: Vol::zeros(1, 28, 28),
            input_map: Maps::new(1, 28, 28),
            conv1: Maps::new(8, 28, 28),
            pool1: Maps::new(8, 14, 14),
            conv2: Maps::new(16, 14, 14),
            pool2: Maps::new(16, 7, 7),
            filters,
            net,
        };
        let kernel = viewer.net.conv1.k * viewer.net.conv1.k;
        viewer.filters.update(viewer.net.conv1.w.chunks_exact(kernel), Scale::Signed);
        viewer.recognize(&vec![0.0; DRAW_RES * DRAW_RES]);
        viewer
    }

    /// Runs the network on a drawing, the same way the training images were prepared.
    fn recognize(&mut self, ink: &[f32]) {
        self.input = mnist::preprocess(ink, DRAW_RES, DRAW_RES);
        self.net.forward(&self.input, &mut self.act);
        self.input_map.update(self.input.channels(), Scale::Positive);
        self.conv1.update(self.act.conv1.channels(), Scale::Positive);
        self.pool1.update(self.act.pool1.channels(), Scale::Positive);
        self.conv2.update(self.act.conv2.channels(), Scale::Positive);
        self.pool2.update(self.act.pool2.channels(), Scale::Positive);
    }

    fn draw(&self) {
        let probs = &self.act.probs;
        let prediction = argmax(probs);
        draw_text("Prediction:", 40.0, 470.0, 24.0, WHITE);
        draw_text(prediction.to_string(), 200.0, 510.0, 90.0, GOLD);
        for (digit, &p) in probs.iter().enumerate() {
            let y = 540.0 + digit as f32 * 26.0;
            draw_text(digit.to_string(), 40.0, y + 16.0, 22.0, WHITE);
            let color = if digit == prediction { GOLD } else { Color::new(0.4, 0.6, 0.9, 1.0) };
            draw_rectangle(64.0, y, 220.0 * p, 18.0, color);
        }

        let x = 380.0;
        self.input_map.draw("input 28x28", x, 90.0, 4.0, 0.0);
        self.conv1.draw("conv1 (8 maps)", x, 250.0, 2.0, 4.0);
        self.pool1.draw("pool1 (8)", x, 360.0, 3.0, 6.0);
        self.conv2.draw("conv2 (16 maps)", x, 470.0, 3.0, 4.0);
        self.pool2.draw("pool2 (16)", x, 580.0, 5.0, 4.0);
        self.filters.draw("conv1 filters (3x3)", x, 684.0, 10.0, 6.0);
    }
}

/// How values map to the colormap.
#[derive(Clone, Copy)]
enum Scale {
    Positive, // 0 to the map's maximum: activations
    Signed,   // around 0, as far as the map's largest magnitude: weights
}

/// A row of heatmaps of the same size, kept side by side in one texture.
struct Maps {
    count: usize,
    w: usize,
    h: usize,
    texture: Texture2D,
    pixels: Vec<u8>,
}

impl Maps {
    fn new(count: usize, w: usize, h: usize) -> Self {
        let pixels = vec![0; count * w * h * 4];
        let texture = Texture2D::from_rgba8((count * w) as u16, h as u16, &pixels);
        texture.set_filter(FilterMode::Nearest);
        Self { count, w, h, texture, pixels }
    }

    /// Colors each map on its own scale.
    fn update<'a>(&mut self, maps: impl Iterator<Item = &'a [f32]>, scale: Scale) {
        let row = self.count * self.w;
        for (m, map) in maps.enumerate() {
            let largest = map.iter().fold(1e-6f32, |largest, v| largest.max(v.abs()));
            for (i, &v) in map.iter().enumerate() {
                let t = match scale {
                    Scale::Positive => v / largest,
                    Scale::Signed => 0.5 + 0.5 * v / largest,
                };
                let at = ((i / self.w) * row + m * self.w + i % self.w) * 4;
                let rgba: [u8; 4] = inferno(t).into();
                self.pixels[at..at + 4].copy_from_slice(&rgba);
            }
        }
        self.texture.update_from_bytes(row as u32, self.h as u32, &self.pixels);
    }

    /// The maps in a row at (x, y), `px` screen pixels per map pixel, `gap` apart, under a label.
    fn draw(&self, label: &str, x: f32, y: f32, px: f32, gap: f32) {
        draw_text(label, x, y - 8.0, 22.0, LABEL);
        let size = vec2(self.w as f32, self.h as f32);
        for m in 0..self.count {
            let params = DrawTextureParams {
                dest_size: Some(size * px),
                source: Some(Rect::new((m * self.w) as f32, 0.0, size.x, size.y)),
                ..Default::default()
            };
            draw_texture_ex(&self.texture, x + m as f32 * (size.x * px + gap), y, WHITE, params);
        }
    }
}

/// An inferno-like colormap, t from 0 to 1.
fn inferno(t: f32) -> Color {
    const STOPS: [(f32, [f32; 3]); 5] = [
        (0.0, [0.0, 0.0, 0.015]),
        (0.25, [0.34, 0.06, 0.43]),
        (0.5, [0.74, 0.22, 0.33]),
        (0.75, [0.98, 0.56, 0.035]),
        (1.0, [0.99, 1.0, 0.64]),
    ];
    let t = t.clamp(0.0, 1.0);
    let i = STOPS.iter().position(|&(stop, _)| t <= stop).unwrap_or(STOPS.len() - 1).max(1);
    let ((t0, c0), (t1, c1)) = (STOPS[i - 1], STOPS[i]);
    let f = (t - t0) / (t1 - t0);
    let [r, g, b] = [0, 1, 2].map(|k| c0[k] + (c1[k] - c0[k]) * f);
    Color::new(r, g, b, 1.0)
}
