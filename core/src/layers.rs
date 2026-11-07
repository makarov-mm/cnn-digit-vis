//! The layers, forward and backward. They hold only their parameters: what a forward
//! pass produces is kept by the caller and handed back to the backward pass.

use crate::tensor::{Rng, Vol, argmax, axpy, dot};
use std::ops::Range;

/// A k×k convolution with stride 1 and zero padding that keeps the size ("same").
#[derive(Clone, Debug)]
pub struct Conv {
    pub in_c: usize,
    pub out_c: usize,
    pub k: usize,
    pub w: Vec<f32>, // out_c × in_c × k × k
    pub b: Vec<f32>, // out_c
}

impl Conv {
    /// He initialization, for the ReLU that follows.
    pub fn new(in_c: usize, out_c: usize, k: usize, rng: &mut Rng) -> Self {
        let scale = (2.0 / (in_c * k * k) as f32).sqrt();
        let w = (0..out_c * in_c * k * k).map(|_| rng.gaussian() * scale).collect();
        Self { in_c, out_c, k, w, b: vec![0.0; out_c] }
    }

    /// The same shape, all zeros (for gradients).
    pub fn zeros_like(&self) -> Self {
        Self { w: vec![0.0; self.w.len()], b: vec![0.0; self.b.len()], ..*self }
    }

    /// The k×k weights from input channel `ic` to output channel `oc`.
    fn kernel(&self, oc: usize, ic: usize) -> Range<usize> {
        let start = (oc * self.in_c + ic) * self.k * self.k;
        start..start + self.k * self.k
    }

    pub fn forward(&self, x: &Vol, out: &mut Vol) {
        let (h, w) = (x.h, x.w);
        out.reset(self.out_c, h, w);
        for oc in 0..self.out_c {
            let out = out.channel_mut(oc);
            out.fill(self.b[oc]);
            for ic in 0..self.in_c {
                let input = x.channel(ic);
                for (tap, &weight) in taps(self.k, h, w).zip(&self.w[self.kernel(oc, ic)]) {
                    for y in tap.rows.clone() {
                        let (o, i) = tap.spans(y, w);
                        axpy(&mut out[o], weight, &input[i]);
                    }
                }
            }
        }
    }

    /// Adds the gradients of the weights for `grad_out` to `grads` (`x` was the input),
    /// and with `grad_in`, gives the gradient with respect to x too.
    pub fn backward(&self, x: &Vol, grad_out: &Vol, grads: &mut Conv, mut grad_in: Option<&mut Vol>) {
        let (h, w) = (x.h, x.w);
        if let Some(grad_in) = grad_in.as_deref_mut() {
            grad_in.reset(self.in_c, h, w);
        }
        for oc in 0..self.out_c {
            let g = grad_out.channel(oc);
            grads.b[oc] += g.iter().sum::<f32>();
            for ic in 0..self.in_c {
                let input = x.channel(ic);
                for (tap, t) in taps(self.k, h, w).zip(self.kernel(oc, ic)) {
                    let mut sum = 0.0;
                    for y in tap.rows.clone() {
                        let (o, i) = tap.spans(y, w);
                        sum += dot(&g[o], &input[i]);
                    }
                    grads.w[t] += sum;
                    if let Some(grad_in) = grad_in.as_deref_mut() {
                        let grad_in = grad_in.channel_mut(ic);
                        for y in tap.rows.clone() {
                            let (o, i) = tap.spans(y, w);
                            axpy(&mut grad_in[i], self.w[t], &g[o]);
                        }
                    }
                }
            }
        }
    }
}

/// One weight of a k×k kernel over an h×w plane: output (y, x) reads input (y + dy, x + dx).
/// `rows` and `cols` are the outputs for which that lies inside the plane.
struct Tap {
    dy: isize,
    dx: isize,
    rows: Range<usize>,
    cols: Range<usize>,
}

impl Tap {
    /// The part of output row y the tap reaches, and the input it reads there, as
    /// ranges in the planes.
    fn spans(&self, y: usize, w: usize) -> (Range<usize>, Range<usize>) {
        let out = y * w + self.cols.start;
        let input = out.wrapping_add_signed(self.dy * w as isize + self.dx);
        let len = self.cols.len();
        (out..out + len, input..input + len)
    }
}

/// The taps of a k×k kernel in row-major order (the weights' order).
fn taps(k: usize, h: usize, w: usize) -> impl Iterator<Item = Tap> {
    let pad = (k / 2) as isize;
    // The outputs o in 0..n whose input o + d is in 0..n too.
    let inside = |d: isize, n: usize| d.min(0).unsigned_abs()..n - d.max(0).unsigned_abs();
    (0..k as isize).flat_map(move |ky| {
        (0..k as isize).map(move |kx| {
            let (dy, dx) = (ky - pad, kx - pad);
            Tap { dy, dx, rows: inside(dy, h), cols: inside(dx, w) }
        })
    })
}

/// 2×2 max-pooling with stride 2: `out` gets the largest value of each block, `winners`
/// which of its four cells that was (0..4, row-major).
pub fn max_pool(x: &Vol, out: &mut Vol, winners: &mut Vec<u8>) {
    out.reset(x.c, x.h / 2, x.w / 2);
    winners.clear();
    winners.resize(out.data.len(), 0);
    let mut i = 0;
    for c in 0..x.c {
        for y in 0..out.h {
            for x_out in 0..out.w {
                let (y0, x0) = (2 * y, 2 * x_out);
                let block = [x.get(c, y0, x0), x.get(c, y0, x0 + 1), x.get(c, y0 + 1, x0), x.get(c, y0 + 1, x0 + 1)];
                let winner = argmax(&block);
                out.data[i] = block[winner];
                winners[i] = winner as u8;
                i += 1;
            }
        }
    }
}

/// Max-pooling backward: each gradient goes to the cell that won its block, the other
/// cells get none. `grad_in` takes the shape of the pooling's input, `input`.
pub fn max_pool_backward(input: &Vol, grad_out: &[f32], winners: &[u8], grad_in: &mut Vol) {
    grad_in.reset(input.c, input.h, input.w);
    let mut i = 0;
    for c in 0..input.c {
        for y in 0..input.h / 2 {
            for x in 0..input.w / 2 {
                let winner = usize::from(winners[i]);
                let (y_in, x_in) = (2 * y + winner / 2, 2 * x + winner % 2);
                grad_in.data[(c * input.h + y_in) * input.w + x_in] = grad_out[i];
                i += 1;
            }
        }
    }
}

/// A fully connected layer: out = W·x + b.
#[derive(Clone, Debug)]
pub struct Dense {
    pub n_in: usize,
    pub n_out: usize,
    pub w: Vec<f32>, // n_out × n_in
    pub b: Vec<f32>, // n_out
}

impl Dense {
    /// He initialization.
    pub fn new(n_in: usize, n_out: usize, rng: &mut Rng) -> Self {
        let scale = (2.0 / n_in as f32).sqrt();
        let w = (0..n_in * n_out).map(|_| rng.gaussian() * scale).collect();
        Self { n_in, n_out, w, b: vec![0.0; n_out] }
    }

    /// The same shape, all zeros (for gradients).
    pub fn zeros_like(&self) -> Self {
        Self { w: vec![0.0; self.w.len()], b: vec![0.0; self.b.len()], ..*self }
    }

    pub fn forward(&self, x: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.extend(self.w.chunks_exact(self.n_in).zip(&self.b).map(|(row, b)| b + dot(row, x)));
    }

    /// Adds the gradients of the weights for `grad_out` to `grads` (`x` was the input),
    /// and with `grad_in`, gives the gradient with respect to x too.
    pub fn backward(&self, x: &[f32], grad_out: &[f32], grads: &mut Dense, mut grad_in: Option<&mut Vec<f32>>) {
        if let Some(grad_in) = grad_in.as_deref_mut() {
            grad_in.clear();
            grad_in.resize(self.n_in, 0.0);
        }
        let rows = self.w.chunks_exact(self.n_in).zip(grads.w.chunks_exact_mut(self.n_in));
        for (((row, grad_row), grad_b), &g) in rows.zip(&mut grads.b).zip(grad_out) {
            if g == 0.0 {
                continue; // a unit behind a ReLU that was off
            }
            *grad_b += g;
            axpy(grad_row, g, x);
            if let Some(grad_in) = grad_in.as_deref_mut() {
                axpy(grad_in, g, row);
            }
        }
    }
}

pub fn relu(values: &mut [f32]) {
    for v in values {
        *v = v.max(0.0);
    }
}

/// ReLU backward: no gradient where the ReLU's output was 0.
pub fn relu_backward(grad: &mut [f32], output: &[f32]) {
    for (g, &o) in grad.iter_mut().zip(output) {
        if o <= 0.0 {
            *g = 0.0;
        }
    }
}

/// Turns logits into probabilities, in place.
pub fn softmax(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::MIN, f32::max);
    for v in values.iter_mut() {
        *v = (*v - max).exp();
    }
    let sum: f32 = values.iter().sum();
    for v in values {
        *v /= sum;
    }
}
