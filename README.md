# CNN Feature Maps (Rust)

[![license MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Rust edition 2024](https://img.shields.io/badge/Rust%20edition-2024-383838?logo=rust&logoColor=white)
![Macroquad](https://img.shields.io/badge/Macroquad-363636)

[![GitHub Sponsors](https://img.shields.io/github/sponsors/makarov-mm?style=flat&logo=github)](https://github.com/sponsors/makarov-mm)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/makarov-mm/)
[![Threads](https://img.shields.io/badge/Threads-000000?logo=threads&logoColor=white)](https://www.threads.net/@m.m.makarov)
[![Instagram](https://img.shields.io/badge/Instagram-E4405F?logo=instagram&logoColor=white)](https://www.instagram.com/m.m.makarov/)

Draw a digit with the mouse and watch a convolutional neural network recognize it,
with **every feature map shown live**. As you draw, you see the input, the activations
of both convolutional layers and both pooling layers, the learned 3×3 filters, and the
output probabilities update in real time.

The network — convolutions, max-pooling, fully-connected layers, ReLU, softmax,
**backpropagation and training** — is written from scratch, with no ML libraries (the
core crate only uses `flate2` to unpack the dataset). It trains on MNIST on all CPU
cores in well under a minute and reaches about **98% test accuracy**. Rendering is done
with [macroquad](https://macroquad.rs).

## Screenshot
![Screenshot](screenshot.png)

## Architecture

```
input 1x28x28
  -> conv 3x3, 8 filters  -> ReLU -> maxpool 2x2   (8 x 14x14)
  -> conv 3x3, 16 filters -> ReLU -> maxpool 2x2   (16 x 7x7)
  -> flatten -> dense 64 -> ReLU
  -> dense 10 -> softmax
```

Trained with mini-batch SGD and cross-entropy.

## Requirements

- Rust 1.88 or newer (edition 2024): `rustup update stable`.
- A GPU with OpenGL (macroquad). On **Linux** you may also need:
  `sudo apt install libx11-dev libxi-dev libgl1-mesa-dev libasound2-dev`.

## Getting MNIST

The training code reads the four gzipped IDX files from a `data/` folder. Download them
once (they come from a public mirror):

```
mkdir -p data && cd data
curl -LO https://raw.githubusercontent.com/fgnt/mnist/master/train-images-idx3-ubyte.gz
curl -LO https://raw.githubusercontent.com/fgnt/mnist/master/train-labels-idx1-ubyte.gz
curl -LO https://raw.githubusercontent.com/fgnt/mnist/master/t10k-images-idx3-ubyte.gz
curl -LO https://raw.githubusercontent.com/fgnt/mnist/master/t10k-labels-idx1-ubyte.gz
cd ..
```

`curl` ships with Windows 10+, macOS and Linux.

## Run

```
cargo run --release
```

On the first launch, if `weights.bin` is not present, the app trains the network in the
background while showing progress and test accuracy, then caches the weights in
`weights.bin`. On later launches it loads the cache instantly. After it is ready, draw a
digit in the left panel and watch the feature maps light up.

If you prefer to train ahead of time (and see per-epoch test accuracy in the terminal):

```
cargo run -p cnn_core --release --example train
# optional: cargo run -p cnn_core --release --example train -- data 30000 6
# args: <data-dir> <train-images> <epochs>   (defaults: data 20000 4, as in the app)
```

This writes `weights.bin`, which the app then loads.

## How the visualization works

Each feature map is one channel of a layer's activation, drawn as a small heatmap
(brighter = stronger activation) with an inferno-style colormap. The drawn digit goes
through the same preprocessing as the training data (crop to bounding box, scale into a
20×20 box, center by center of mass into 28×28), so what the network sees matches what
it learned.

## Layout

```
cnn-digit-viz/
├─ core/                  # the network, no rendering
│  ├─ src/tensor.rs       # Vol (C×H×W tensor), PRNG, vector math
│  ├─ src/layers.rs       # Conv, max-pool, Dense, ReLU, softmax (fwd + bwd)
│  ├─ src/cnn.rs          # the model: forward, backprop, save/load
│  ├─ src/train.rs        # multi-threaded mini-batch SGD, test accuracy
│  ├─ src/mnist.rs        # gz IDX loader + drawn-digit preprocessing
│  └─ examples/train.rs   # headless training, prints accuracy, saves weights
└─ app/                   # macroquad UI (the binary)
   └─ src/main.rs
```

## Support

If you found this project interesting or useful, you can [support my work on GitHub Sponsors](https://github.com/sponsors/makarov-mm).