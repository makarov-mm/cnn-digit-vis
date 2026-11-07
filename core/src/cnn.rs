use crate::layers::{Conv, Dense, max_pool, max_pool_backward, relu, relu_backward, softmax};
use crate::tensor::{Rng, Vol, argmax};
use std::fs;
use std::io;
use std::path::Path;

/// The network:
///
/// ```text
/// input 1×28×28
///   -> conv 3×3, 8 filters  -> ReLU -> max-pool 2×2   (8 × 14×14)
///   -> conv 3×3, 16 filters -> ReLU -> max-pool 2×2   (16 × 7×7)
///   -> dense 64 -> ReLU
///   -> dense 10 -> softmax
/// ```
///
/// It holds the parameters only; a forward pass fills an [`Activations`].
#[derive(Clone, Debug)]
pub struct Cnn {
    pub conv1: Conv,
    pub conv2: Conv,
    pub fc1: Dense,
    pub fc2: Dense,
}

/// Everything a forward pass produces: kept for the backward pass, and to be shown.
#[derive(Clone, Debug, Default)]
pub struct Activations {
    pub conv1: Vol,      // 8 × 28×28, after ReLU
    pub pool1: Vol,      // 8 × 14×14
    pub conv2: Vol,      // 16 × 14×14, after ReLU
    pub pool2: Vol,      // 16 × 7×7
    pub fc1: Vec<f32>,   // 64, after ReLU
    pub probs: Vec<f32>, // 10
    pool1_winners: Vec<u8>,
    pool2_winners: Vec<u8>,
}

/// The gradients flowing back through the layers: scratch space for the backward pass.
#[derive(Default)]
pub(crate) struct Backprop {
    logits: Vec<f32>,
    fc1: Vec<f32>,
    pool2: Vec<f32>,
    conv2: Vol,
    pool1: Vol,
    conv1: Vol,
}

const MAGIC: &[u8; 4] = b"CNN1";

impl Cnn {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        Self {
            conv1: Conv::new(1, 8, 3, &mut rng),
            conv2: Conv::new(8, 16, 3, &mut rng),
            fc1: Dense::new(16 * 7 * 7, 64, &mut rng),
            fc2: Dense::new(64, 10, &mut rng),
        }
    }

    /// The same shape, all zeros (for gradients).
    pub(crate) fn zeros_like(&self) -> Self {
        Self {
            conv1: self.conv1.zeros_like(),
            conv2: self.conv2.zeros_like(),
            fc1: self.fc1.zeros_like(),
            fc2: self.fc2.zeros_like(),
        }
    }

    /// Runs the network on a 1×28×28 input; `act.probs` are the class probabilities.
    pub fn forward(&self, input: &Vol, act: &mut Activations) {
        self.conv1.forward(input, &mut act.conv1);
        relu(&mut act.conv1.data);
        max_pool(&act.conv1, &mut act.pool1, &mut act.pool1_winners);

        self.conv2.forward(&act.pool1, &mut act.conv2);
        relu(&mut act.conv2.data);
        max_pool(&act.conv2, &mut act.pool2, &mut act.pool2_winners);

        self.fc1.forward(&act.pool2.data, &mut act.fc1);
        relu(&mut act.fc1);

        self.fc2.forward(&act.fc1, &mut act.probs);
        softmax(&mut act.probs);
    }

    /// The most likely digit.
    pub fn predict(&self, input: &Vol, act: &mut Activations) -> usize {
        self.forward(input, act);
        argmax(&act.probs)
    }

    /// Adds the gradients of the cross-entropy loss for `label` to `grads`, after a
    /// forward pass on `input` that left `act`.
    pub(crate) fn backward(&self, input: &Vol, act: &Activations, label: usize, grads: &mut Cnn, g: &mut Backprop) {
        // Softmax and cross-entropy together: the gradient of the logits is p - onehot.
        g.logits.clear();
        g.logits.extend_from_slice(&act.probs);
        g.logits[label] -= 1.0;

        self.fc2.backward(&act.fc1, &g.logits, &mut grads.fc2, Some(&mut g.fc1));
        relu_backward(&mut g.fc1, &act.fc1);

        self.fc1.backward(&act.pool2.data, &g.fc1, &mut grads.fc1, Some(&mut g.pool2));

        max_pool_backward(&act.conv2, &g.pool2, &act.pool2_winners, &mut g.conv2);
        relu_backward(&mut g.conv2.data, &act.conv2.data);
        self.conv2.backward(&act.pool1, &g.conv2, &mut grads.conv2, Some(&mut g.pool1));

        max_pool_backward(&act.conv1, &g.pool1.data, &act.pool1_winners, &mut g.conv1);
        relu_backward(&mut g.conv1.data, &act.conv1.data);
        self.conv1.backward(input, &g.conv1, &mut grads.conv1, None); // the input needs no gradient
    }

    /// The parameter tensors, in the order of the weights file.
    fn tensors(&self) -> [&Vec<f32>; 8] {
        [&self.conv1.w, &self.conv1.b, &self.conv2.w, &self.conv2.b, &self.fc1.w, &self.fc1.b, &self.fc2.w, &self.fc2.b]
    }

    fn tensors_mut(&mut self) -> [&mut Vec<f32>; 8] {
        [
            &mut self.conv1.w,
            &mut self.conv1.b,
            &mut self.conv2.w,
            &mut self.conv2.b,
            &mut self.fc1.w,
            &mut self.fc1.b,
            &mut self.fc2.w,
            &mut self.fc2.b,
        ]
    }

    /// Sets every parameter to zero.
    pub(crate) fn clear(&mut self) {
        for tensor in self.tensors_mut() {
            tensor.fill(0.0);
        }
    }

    /// self += other
    pub(crate) fn add(&mut self, other: &Cnn) {
        for (tensor, other) in self.tensors_mut().into_iter().zip(other.tensors()) {
            for (v, o) in tensor.iter_mut().zip(other) {
                *v += o;
            }
        }
    }

    /// A gradient descent step: self -= rate · gradients.
    pub(crate) fn descend(&mut self, gradients: &Cnn, rate: f32) {
        for (tensor, gradient) in self.tensors_mut().into_iter().zip(gradients.tensors()) {
            for (v, g) in tensor.iter_mut().zip(gradient) {
                *v -= rate * g;
            }
        }
    }

    /// Saves the weights: "CNN1", then every parameter as a little-endian f32.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend(self.tensors().into_iter().flatten().flat_map(|v| v.to_le_bytes()));
        fs::write(path, bytes)
    }

    /// A network with the weights saved by [`Cnn::save`].
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let mut net = Self::new(0);
        let size = net.tensors().iter().map(|t| t.len() * 4).sum::<usize>();
        let values = match bytes.split_first_chunk::<4>() {
            Some((magic, values)) if magic == MAGIC && values.len() == size => values,
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "not a weights file for this network")),
        };
        let (floats, _) = values.as_chunks::<4>();
        for (v, &bytes) in net.tensors_mut().into_iter().flatten().zip(floats) {
            *v = f32::from_le_bytes(bytes);
        }
        Ok(net)
    }
}
