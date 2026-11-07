//! Training: mini-batch gradient descent with a cross-entropy loss; every batch is
//! shared out among threads.

use crate::cnn::{Activations, Backprop, Cnn};
use crate::mnist::Dataset;
use crate::tensor::{Rng, Vol};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Barrier, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

/// How to train.
#[derive(Clone, Debug)]
pub struct TrainConfig {
    /// How many of the training images to use.
    pub images: usize,
    pub epochs: usize,
    pub batch: usize,
    /// The learning rate of the first epoch; each epoch multiplies it by `decay`.
    pub learning_rate: f32,
    pub decay: f32,
    /// For the initial weights and the order of the images.
    pub seed: u64,
    pub threads: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            images: 20_000,
            epochs: 4,
            batch: 32,
            learning_rate: 0.08,
            decay: 0.7,
            seed: 1,
            threads: thread::available_parallelism().map_or(1, usize::from),
        }
    }
}

/// What the training reports as it goes. Epochs count from 0.
#[derive(Clone, Copy, Debug)]
pub enum Progress {
    /// `done` of the `total` images of the epoch are through.
    Batch { epoch: usize, done: usize, total: usize },
    /// The epoch is over: the mean loss, and the accuracy on the test set when there is one.
    Epoch { epoch: usize, loss: f32, accuracy: Option<f32>, time: Duration },
}

/// More threads than this share a batch of 32 too thinly: adding up their gradients
/// would cost more than they save.
const MAX_THREADS: usize = 8;

/// Trains a new network on `data`, measuring it on `test`, if given, after every epoch.
pub fn train(data: &Dataset, test: Option<&Dataset>, config: &TrainConfig, mut progress: impl FnMut(Progress)) -> Cnn {
    assert!(config.batch > 0, "the batch size must be at least 1");
    let threads = config.threads.clamp(1, MAX_THREADS);
    let test = test.filter(|test| !test.is_empty());
    let net = RwLock::new(Cnn::new(config.seed));
    let workers: Vec<Mutex<Worker>> = (0..threads).map(|_| Mutex::new(Worker::new(&net.read().unwrap()))).collect();

    // The current batch, which the workers share. Between the start and the finish
    // barrier they read it and the network; in between batches the caller updates both.
    let batch = RwLock::new(Vec::with_capacity(config.batch));
    let (start, finish) = (Barrier::new(threads), Barrier::new(threads));
    let stop = AtomicBool::new(false);
    let work = |id: usize| {
        let batch = batch.read().unwrap();
        let share = batch.len().div_ceil(threads);
        let images = batch.chunks(share).nth(id).unwrap_or_default();
        workers[id].lock().unwrap().learn(&net.read().unwrap(), data, images);
    };

    thread::scope(|scope| {
        for id in 1..threads {
            let (work, start, finish, stop) = (&work, &start, &finish, &stop);
            scope.spawn(move || {
                loop {
                    start.wait();
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    work(id);
                    finish.wait();
                }
            });
        }

        let mut rng = Rng::new(config.seed ^ 0xD1B5_4A32_D192_ED03); // a stream of its own
        let mut order: Vec<usize> = (0..config.images.min(data.len())).collect();
        let report_every = order.len().div_ceil(config.batch).div_ceil(100).max(1);
        let mut rate = config.learning_rate;
        for epoch in 0..config.epochs {
            let started = Instant::now();
            rng.shuffle(&mut order);
            let mut loss = 0.0;
            for (b, images) in order.chunks(config.batch).enumerate() {
                {
                    let mut batch = batch.write().unwrap();
                    batch.clear();
                    batch.extend_from_slice(images);
                }
                start.wait();
                work(0);
                finish.wait();

                let mut total = workers[0].lock().unwrap();
                for worker in &workers[1..] {
                    total.add(&worker.lock().unwrap());
                }
                loss += total.loss;
                net.write().unwrap().descend(&total.gradients, rate / images.len() as f32);

                if (b + 1) % report_every == 0 {
                    progress(Progress::Batch { epoch, done: b * config.batch + images.len(), total: order.len() });
                }
            }
            let accuracy = test.map(|test| accuracy(&net.read().unwrap(), test, threads));
            let loss = loss / order.len() as f32;
            progress(Progress::Epoch { epoch, loss, accuracy, time: started.elapsed() });
            rate *= config.decay;
        }

        stop.store(true, Ordering::Relaxed);
        if threads > 1 {
            start.wait(); // the workers see `stop` and finish
        }
    });
    net.into_inner().unwrap()
}

/// The share of the test set that the network classifies right, in percent.
pub fn accuracy(net: &Cnn, test: &Dataset, threads: usize) -> f32 {
    let correct = AtomicUsize::new(0);
    let share = test.len().div_ceil(threads.max(1));
    thread::scope(|scope| {
        for first in (0..test.len()).step_by(share.max(1)) {
            let correct = &correct;
            scope.spawn(move || {
                let (mut input, mut act) = (Vol::default(), Activations::default());
                let hits = (first..(first + share).min(test.len()))
                    .filter(|&i| {
                        test.input(i, &mut input);
                        net.predict(&input, &mut act) == test.label(i)
                    })
                    .count();
                correct.fetch_add(hits, Ordering::Relaxed);
            });
        }
    });
    100.0 * correct.into_inner() as f32 / test.len() as f32
}

/// One thread's working memory: its gradients and loss for its share of a batch.
struct Worker {
    gradients: Cnn,
    loss: f32,
    input: Vol,
    act: Activations,
    backprop: Backprop,
}

impl Worker {
    fn new(net: &Cnn) -> Self {
        Self {
            gradients: net.zeros_like(),
            loss: 0.0,
            input: Vol::default(),
            act: Activations::default(),
            backprop: Backprop::default(),
        }
    }

    /// Sums the gradients and the loss over `images`.
    fn learn(&mut self, net: &Cnn, data: &Dataset, images: &[usize]) {
        self.gradients.clear();
        self.loss = 0.0;
        for &i in images {
            data.input(i, &mut self.input);
            net.forward(&self.input, &mut self.act);
            let label = data.label(i);
            self.loss -= self.act.probs[label].max(1e-12).ln();
            net.backward(&self.input, &self.act, label, &mut self.gradients, &mut self.backprop);
        }
    }

    fn add(&mut self, other: &Worker) {
        self.gradients.add(&other.gradients);
        self.loss += other.loss;
    }
}
