//! Trains the network ahead of time, with the test accuracy after every epoch, and saves
//! the weights for the app:
//!
//! ```text
//! cargo run -p cnn_core --release --example train -- [data-dir] [train-images] [epochs]
//! ```

use cnn_core::mnist::{Dataset, Split};
use cnn_core::train::{Progress, TrainConfig, train};
use cnn_core::{DATA_DIR, WEIGHTS_FILE};
use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: train [data-dir] [train-images] [epochs]";
    let number = |i: usize, default: usize| match args.get(i) {
        Some(arg) => arg.parse().map_err(|_| format!("not a number: {arg}\n{usage}")),
        None => Ok(default),
    };
    let dir = args.first().map_or(DATA_DIR, String::as_str);
    let defaults = TrainConfig::default();
    let config = TrainConfig { images: number(1, defaults.images)?, epochs: number(2, defaults.epochs)?, ..defaults };

    let load = |split| Dataset::load(dir, split).map_err(|e| format!("{e} (see the README for MNIST)"));
    let data = load(Split::Train)?;
    let test = load(Split::Test)?;
    println!("train {}  test {}", config.images.min(data.len()), test.len());

    let net = train(&data, Some(&test), &config, |progress| {
        if let Progress::Epoch { epoch, loss, accuracy, time } = progress {
            let accuracy = accuracy.unwrap_or_default();
            println!("epoch {}: loss {loss:.3}  test acc {accuracy:.2}%  ({:.1}s)", epoch + 1, time.as_secs_f32());
        }
    });

    net.save(WEIGHTS_FILE).map_err(|e| format!("{WEIGHTS_FILE}: {e}"))?;
    println!("saved {WEIGHTS_FILE}");
    Ok(())
}
