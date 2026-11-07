//! A convolutional neural network for handwritten digits, from scratch: convolution,
//! max-pooling, dense layers, ReLU, softmax, backpropagation, and training on MNIST.

pub mod cnn;
pub mod layers;
pub mod mnist;
pub mod tensor;
pub mod train;

/// Where the app and the training example look for the MNIST files.
pub const DATA_DIR: &str = "data";

/// Where the trained weights are kept.
pub const WEIGHTS_FILE: &str = "weights.bin";
