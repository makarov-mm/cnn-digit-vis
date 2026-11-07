use crate::tensor::Vol;
use flate2::read::GzDecoder;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

/// Which of the two MNIST sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train, // 60 000 images
    Test,  // 10 000 images
}

impl Split {
    /// The images and the labels file in `dir`.
    fn files(self, dir: &Path) -> (PathBuf, PathBuf) {
        let (images, labels) = match self {
            Split::Train => ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
            Split::Test => ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
        };
        (dir.join(images), dir.join(labels))
    }
}

/// MNIST images with their labels, one byte per pixel as in the files.
pub struct Dataset {
    pub rows: usize,
    pub cols: usize,
    pixels: Vec<u8>,
    labels: Vec<u8>,
}

impl Dataset {
    /// Reads a set from the gzipped IDX files in `dir`.
    pub fn load(dir: impl AsRef<Path>, split: Split) -> io::Result<Self> {
        let (images_file, labels_file) = split.files(dir.as_ref());
        let images = read_gz(&images_file)?;
        let labels = read_gz(&labels_file)?;

        let invalid = |file: &Path| {
            io::Error::new(io::ErrorKind::InvalidData, format!("{} is not an MNIST file", file.display()))
        };
        let Some([count, rows, cols]) = header::<3>(&images, 0x803) else {
            return Err(invalid(&images_file));
        };
        let size = count.checked_mul(rows).and_then(|n| n.checked_mul(cols)).and_then(|n| n.checked_add(16));
        if size != Some(images.len()) {
            return Err(invalid(&images_file));
        }
        if header::<1>(&labels, 0x801) != Some([count]) || labels.len() != 8 + count {
            return Err(invalid(&labels_file));
        }
        Ok(Self { rows, cols, pixels: images[16..].to_vec(), labels: labels[8..].to_vec() })
    }

    /// Whether `dir` holds a set (doesn't check the contents).
    pub fn exists(dir: impl AsRef<Path>, split: Split) -> bool {
        let (images, labels) = split.files(dir.as_ref());
        images.is_file() && labels.is_file()
    }

    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    /// Keeps the first `count` images.
    pub fn truncate(&mut self, count: usize) {
        self.labels.truncate(count);
        self.pixels.truncate(self.labels.len() * self.rows * self.cols);
    }

    pub fn label(&self, i: usize) -> usize {
        usize::from(self.labels[i])
    }

    /// Image `i` as a 1×rows×cols input, pixels from 0 to 1.
    pub fn input(&self, i: usize, input: &mut Vol) {
        let size = self.rows * self.cols;
        input.reset(1, self.rows, self.cols);
        for (v, &p) in input.data.iter_mut().zip(&self.pixels[i * size..(i + 1) * size]) {
            *v = f32::from(p) / 255.0;
        }
    }
}

/// Unpacks a whole file; an error names it.
fn read_gz(path: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| GzDecoder::new(file).read_to_end(&mut bytes))
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    Ok(bytes)
}

/// The N sizes in an IDX header, after the magic number; all big-endian 32-bit.
fn header<const N: usize>(bytes: &[u8], magic: u32) -> Option<[usize; N]> {
    let be32 = |i: usize| bytes.get(i * 4..i * 4 + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]));
    if be32(0)? != magic {
        return None;
    }
    let mut sizes = [0; N];
    for (i, size) in sizes.iter_mut().enumerate() {
        *size = be32(i + 1)? as usize;
    }
    Some(sizes)
}

/// Turns a drawing (`width`×`height`, ink from 0 to 1) into a 28×28 input the way the
/// MNIST digits were made: cropped to the ink, scaled to fit a 20×20 box, and moved so
/// that the center of mass is in the middle.
pub fn preprocess(drawing: &[f32], width: usize, height: usize) -> Vol {
    const INK: f32 = 0.1;
    let mut out = Vol::zeros(1, 28, 28);

    // The bounding box of the ink.
    let (mut left, mut top, mut right, mut bottom) = (width, height, 0, 0);
    for (i, _) in drawing.iter().enumerate().filter(|&(_, &v)| v > INK) {
        let (x, y) = (i % width, i / width);
        (left, top, right, bottom) = (left.min(x), top.min(y), right.max(x), bottom.max(y));
    }
    if left > right {
        return out; // nothing drawn
    }

    // Scale to fit 20×20, keeping the aspect ratio: each small pixel is the average of
    // the drawing over its area.
    let (box_w, box_h) = (right - left + 1, bottom - top + 1);
    let scale = 20.0 / box_w.max(box_h) as f32;
    let small_w = ((box_w as f32 * scale).round() as usize).max(1);
    let small_h = ((box_h as f32 * scale).round() as usize).max(1);
    let x_spans = spans(left, box_w, small_w);
    let y_spans = spans(top, box_h, small_h);
    let mut small = vec![0.0f32; small_w * small_h];
    for (row, &(y0, y1)) in small.chunks_exact_mut(small_w).zip(&y_spans) {
        for (value, &(x0, x1)) in row.iter_mut().zip(&x_spans) {
            let mut sum = 0.0;
            for y in y0.floor() as usize..(y1.ceil() as usize).min(height) {
                let wy = y1.min(y as f32 + 1.0) - y0.max(y as f32);
                for x in x0.floor() as usize..(x1.ceil() as usize).min(width) {
                    let wx = x1.min(x as f32 + 1.0) - x0.max(x as f32);
                    sum += wx * wy * drawing[y * width + x];
                }
            }
            *value = sum / ((x1 - x0) * (y1 - y0));
        }
    }

    // Move the center of mass to (14, 14).
    let (mut mass, mut mx, mut my) = (0.0f32, 0.0f32, 0.0f32);
    for (i, &v) in small.iter().enumerate() {
        mass += v;
        mx += v * (i % small_w) as f32;
        my += v * (i / small_w) as f32;
    }
    if mass < 1e-6 {
        return out;
    }
    let dx = (14.0 - mx / mass).round() as isize;
    let dy = (14.0 - my / mass).round() as isize;
    for (i, &v) in small.iter().enumerate() {
        let x = (i % small_w).checked_add_signed(dx).filter(|&x| x < 28);
        let y = (i / small_w).checked_add_signed(dy).filter(|&y| y < 28);
        if let (Some(x), Some(y)) = (x, y) {
            out.data[y * 28 + x] = v;
        }
    }
    out
}

/// Splits `len` drawing pixels from `start` into `parts` equal spans (fractional ends).
fn spans(start: usize, len: usize, parts: usize) -> Vec<(f32, f32)> {
    let step = len as f32 / parts as f32;
    (0..parts).map(|i| (start as f32 + i as f32 * step, start as f32 + (i + 1) as f32 * step)).collect()
}
