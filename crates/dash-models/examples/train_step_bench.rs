//! One training step of MobileNetV3-Small over dash-mag's tensor, timed, on the device the build
//! has: the forward in training mode (batch norm on the batch's statistics), cross-entropy over
//! one head of 1000 classes (`dash_mag::loss`), its gradient through `vjp`, and AdamW's update of
//! every parameter. The model, the batch and its targets are drawn from seeds, the same on every
//! run; the step time does not depend on their values.
//!
//!   cargo run --release -p dash-models --example train_step_bench -- [BATCH=128] [STEPS=12]
//!
//! It prints each step's time, from the step's start until its work is done on the device (below),
//! then the median of the steps after the first two (of an even count, the upper middle one), and
//! a fingerprint of every parameter's bits after the last step: two runs that print the same
//! fingerprint gave the same parameters, bit for bit.
//!
//! For CUDA, `--features dash-mag/cuda` with `CUBECL_CUDA_TF32=0`, and `dash-mag/autotune` to let
//! CubeCL choose each kernel by timing its candidates. Autotune keeps what it chose in CubeCL's
//! cache on disk, and a later run of the same shapes reads it there instead of tuning again.

use std::time::Instant;

use dash_mag::loss::loss;
use dash_mag::optim::AdamW;
use dash_mag::random::Rng;
use dash_mag::{Tensor, eval, vjp};
use dash_models::MobileNetV3Small;

const CLASSES: usize = 1000;

/// FNV-1a over the bits of every value, in the order given.
fn fingerprint(tensors: &[Tensor]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for t in tensors {
        for v in t.to_f32().expect("read a parameter back") {
            for b in v.to_bits().to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    h
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("BATCH and STEPS are numbers"))
        .collect();
    let batch = args.first().copied().unwrap_or(128);
    let steps = args.get(1).copied().unwrap_or(12).max(3);
    println!(
        "{}: batch {batch} at 224 x 224, {steps} steps",
        dash_mag::describe()
    );

    let mut model = MobileNetV3Small::init(&[CLASSES], &mut Rng::new(1)).unwrap();
    let x = Rng::new(2)
        .uniform_tensor(&[batch, 3, 224, 224], -1.0, 1.0)
        .unwrap();
    let mut draw = Rng::new(3);
    let targets: Vec<i64> = (0..batch)
        .map(|_| ((draw.uniform() * CLASSES as f64) as i64).min(CLASSES as i64 - 1))
        .collect();
    let weights = vec![1.0f32; CLASSES];
    let one = Tensor::from_f32(&[1.0], &[]).unwrap();
    let mut adamw = AdamW::new((0.9, 0.999), 1e-8, 0.01);

    let mut times = Vec::new();
    for step in 0..steps {
        let began = Instant::now();
        let (names, values): (Vec<String>, Vec<Tensor>) = model.parameters().into_iter().unzip();
        let (outs, grads) = vjp(
            |ps| {
                let out = model.with_parameters(ps)?.forward_train(&x, None)?;
                Ok(vec![loss(
                    &out.logits,
                    std::slice::from_ref(&targets),
                    std::slice::from_ref(&weights),
                )?])
            },
            &values,
            &[Some(one.clone())],
        )
        .unwrap();
        adamw.begin_step();
        let updated: Vec<Tensor> = names
            .iter()
            .zip(values.iter().zip(&grads))
            .map(|(name, (p, g))| adamw.update(name, p, g, 1e-3).unwrap())
            .collect();
        model = model.with_parameters(&updated).unwrap();
        // The step's work done on the device: on a lazy side (MLX) every new parameter and
        // AdamW's moments evaluated, since reading one tensor back would run only what it depends
        // on; on Burn, where `eval` has nothing to do, the last parameter read back, which waits
        // for everything queued before it.
        let done: Vec<&Tensor> = updated.iter().chain(adamw.state()).collect();
        eval(&done).unwrap();
        std::hint::black_box(updated.last().unwrap().to_f32().unwrap());
        let seconds = began.elapsed().as_secs_f64();
        let l = outs[0].to_f32().unwrap()[0];
        println!("step {step}: {seconds:.3} s, loss {l:.6}");
        times.push(seconds);
    }
    let mut timed = times[2..].to_vec();
    timed.sort_by(f64::total_cmp);
    println!(
        "median of steps 2 to {}: {:.3} s; the first step {:.3} s",
        steps - 1,
        timed[timed.len() / 2],
        times[0]
    );
    let params: Vec<Tensor> = model.parameters().into_iter().map(|(_, t)| t).collect();
    println!(
        "parameters after the last step: fingerprint {:016x}",
        fingerprint(&params)
    );
}
