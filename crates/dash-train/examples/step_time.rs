//! Time one training step of MobileNetV3-Small with five heads at batch 128, either model: the
//! Burn module, as this crate's loop stepped it before it moved onto dash-mag, or the gateway's
//! model, as it steps it now.
//!
//! ```text
//! cargo run --release -p dash-train --example step_time -- burn [BATCH] [STEPS]
//! cargo run --release -p dash-train --example step_time -- gateway [BATCH] [STEPS]
//! ```
//!
//! Each process times one of the two, so that they can run in turn on the same machine, as
//! dash-models' `frame_bench` does. Both run on the build's device: Flex, or with `--features
//! cuda` (or `rocm`) that card; `RAYON_NUM_THREADS` sets Flex's threads. Each step is timed from
//! the forward pass to a head's weight read back after the optimiser, `STEPS` of them (3 by
//! default) after one of warm-up, step 0; then one forward pass in inference.
//!
//! - `burn`: the Burn module on Burn's autodiff device, its dropout drawn on the device, the mean
//!   cross-entropy of each head summed, Burn's backward pass, and Burn's AdamW (weight decay
//!   0.05): the forward pass, the backward pass and the optimiser timed apart.
//! - `gateway`: `dash_models::mag::MobileNetV3Small` from a seed, its dropout mask drawn on the
//!   host and uploaded, `forward_train` and `dash_mag::loss` (weights of 1, so the mean over each
//!   head, then over the heads) under `dash_mag::vjp`, which runs the forward and the backward pass
//!   together, then dash-mag's AdamW on each parameter and the new running statistics.
//!
//! The targets are class 0 for every frame of every head, and the input is noise; the weights are
//! each initialiser's, from its own generator.

use std::time::Instant;

use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Distribution, Int, Tensor as Burn};
use dash_mag::norm::Running;
use dash_mag::optim::AdamW;
use dash_mag::random::Rng;
use dash_mag::{DType, Tensor, vjp};
use dash_models::mobilenet_v3::NECK;
use dash_models::{MobileNetV3Small, mag};

const HEADS: [usize; 5] = [3, 3, 3, 2, 2];
const DROPOUT: f64 = 0.2;

fn main() {
    let mut args = std::env::args().skip(1);
    let side = args.next().unwrap_or_default();
    let batch: usize = args.next().map_or(128, |s| s.parse().unwrap());
    let steps: usize = args.next().map_or(3, |s| s.parse().unwrap());
    match side.as_str() {
        "burn" => burn(batch, steps),
        "gateway" => gateway(batch, steps),
        _ => {
            eprintln!("usage: step_time burn|gateway [BATCH] [STEPS]");
            std::process::exit(2);
        }
    }
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines().filter(|l| l.starts_with("VmHWM")) {
            println!("{line}");
        }
    }
}

fn burn(batch: usize, steps: usize) {
    let device = Device::default().autodiff();
    println!("burn: {device:?}, batch {batch}");
    let mut model = MobileNetV3Small::new(&HEADS, DROPOUT, &device);
    let mut optim = AdamWConfig::new().with_weight_decay(0.05).init();
    let x = Burn::<4>::random(
        [batch, 3, 224, 224],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    let y = Burn::<1, Int>::zeros([batch], &device);
    for step in 0..steps + 1 {
        let t0 = Instant::now();
        let logits = model.forward(x.clone());
        let t1 = Instant::now();
        let loss = logits
            .into_iter()
            .map(|l| {
                -log_softmax(l, 1)
                    .gather(1, y.clone().unsqueeze_dim(1))
                    .mean()
            })
            .reduce(|a, b| a + b)
            .unwrap();
        let grads = loss.backward();
        let t2 = Instant::now();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(1e-3, model, grads);
        let _ = model.heads[0].weight.val().into_data();
        let t3 = Instant::now();
        println!(
            "step {step}: forward {:.3} s, backward {:.3} s, optimiser {:.3} s, total {:.3} s",
            (t1 - t0).as_secs_f64(),
            (t2 - t1).as_secs_f64(),
            (t3 - t2).as_secs_f64(),
            (t3 - t0).as_secs_f64()
        );
    }
    let valid = model.valid();
    let xi = Burn::<4>::random(
        [batch, 3, 224, 224],
        Distribution::Normal(0.0, 1.0),
        &device.clone().without_autodiff(),
    );
    let t0 = Instant::now();
    let out = valid.forward(xi);
    let _ = out[0].clone().into_data();
    println!("inference forward {:.3} s", t0.elapsed().as_secs_f64());
}

fn gateway(batch: usize, steps: usize) {
    println!("gateway: {}, batch {batch}", dash_mag::describe());
    let mut rng = Rng::new(0);
    let mut model = mag::MobileNetV3Small::init(&HEADS, &mut rng).unwrap();
    let mut optim = AdamW::new((0.9, 0.999), 1e-8, 0.05);
    let x = rng
        .uniform_tensor(&[batch, 3, 224, 224], -1.0, 1.0)
        .unwrap();
    let targets = vec![vec![0i64; batch]; HEADS.len()];
    let weights: Vec<Vec<f32>> = HEADS.iter().map(|&n| vec![1.0; n]).collect();
    let mut cotangents = vec![Some(Tensor::scalar(1.0, DType::F32).unwrap())];
    cotangents.resize(1 + 2 * model.running().len(), None);
    for step in 0..steps + 1 {
        let t0 = Instant::now();
        let keep = rng.bernoulli_keep(&[batch, NECK], DROPOUT).unwrap();
        let (names, values): (Vec<String>, Vec<Tensor>) = model.parameters().into_iter().unzip();
        let (outs, grads) = vjp(
            |p| {
                let out = model
                    .with_parameters(p)?
                    .forward_train(&x, Some((&keep, DROPOUT)))?;
                let mut outs = vec![dash_mag::loss::loss(&out.logits, &targets, &weights)?];
                for s in out.running {
                    outs.extend([s.mean, s.var]);
                }
                Ok(outs)
            },
            &values,
            &cotangents,
        )
        .unwrap();
        let _ = outs[0].item().unwrap();
        let t1 = Instant::now();
        optim.begin_step();
        let updated: Vec<Tensor> = names
            .iter()
            .zip(&values)
            .zip(&grads)
            .map(|((n, p), g)| optim.update(n, p, g, 1e-3).unwrap())
            .collect();
        model = model.with_parameters(&updated).unwrap();
        let running: Vec<Running> = outs[1..]
            .chunks_exact(2)
            .map(|s| Running {
                mean: s[0].clone(),
                var: s[1].clone(),
            })
            .collect();
        model.set_running(&running).unwrap();
        let _ = model.heads[0].weight_t.to_f32().unwrap();
        let t2 = Instant::now();
        println!(
            "step {step}: forward and backward {:.3} s, optimiser {:.3} s, total {:.3} s",
            (t1 - t0).as_secs_f64(),
            (t2 - t1).as_secs_f64(),
            (t2 - t0).as_secs_f64()
        );
    }
    let xi = rng
        .uniform_tensor(&[batch, 3, 224, 224], -1.0, 1.0)
        .unwrap();
    let t0 = Instant::now();
    let out = model.forward(&xi).unwrap();
    let _ = out[0].to_f32().unwrap();
    println!("inference forward {:.3} s", t0.elapsed().as_secs_f64());
}
