//! One frame's time of MobileNetV3-Small at 224 x 224, batch 1, one head of 1000: the gateway's
//! model (`dash_models::mag`) or the Burn module, on the device the build has. The weights are
//! the Burn initialiser's, which the gateway's model reads from the Burn module; they are not
//! seeded, so they differ from one process to the next. Each process times one of the two, so that
//! they can run in turn; each prints the median, the fastest and the slowest frame after warm-up,
//! from the input's upload to the logits read back.
//!
//! Each frame uploads the input afresh on both sides, so neither starts from a tensor already on
//! the device. The Burn module's side clones the 150,528 floats once into the `TensorData` it
//! uploads. The gateway's side uploads from the slice: `Tensor::from_f32` writes the floats out
//! as little-endian bytes and `from_bytes` copies those bytes once more into its `TensorData`, so
//! it makes one copy of the input more than the Burn side; that copy's time has not been taken
//! apart from the frame's.
//!
//! On Flex, `RAYON_NUM_THREADS` sets the number of threads, as in
//! `RAYON_NUM_THREADS=4 cargo run ...`; unset, it is the machine's.
//!
//!   cargo run --release -p dash-models --features mag --example frame_bench -- gateway
//!   cargo run --release -p dash-models --features mag --example frame_bench -- burn

use std::time::Instant;

use burn::tensor::{Device, Tensor as Burn, TensorData};
use dash_models::{MobileNetV3Small, mag, weights};

fn main() {
    let way = std::env::args().nth(1).unwrap_or_default();
    let (warmup, frames) = (10, 100);
    let shape = [1, 3, 224, 224];
    // Values in [-2, 2), as a normalised image's are.
    let input: Vec<f32> = (0..shape.iter().product::<usize>() as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0)
        .collect();
    let device = Device::default();
    let burn = MobileNetV3Small::new(&[1000], 0.2, &device);

    let mut frame: Box<dyn FnMut() -> f32> = match way.as_str() {
        "burn" => Box::new(|| {
            let x = Burn::<4>::from_data(TensorData::new(input.clone(), shape), &device);
            let logits = burn.forward(x).remove(0).into_data();
            logits.try_to_vec::<f32>().unwrap()[0]
        }),
        "gateway" => {
            let bytes = weights::to_safetensors(&burn).unwrap();
            let model = mag::MobileNetV3Small::from_safetensors(&[1000], &bytes).unwrap();
            Box::new(move || {
                let x = dash_mag::Tensor::from_f32(&input, &shape).unwrap();
                model.forward(&x).unwrap()[0].to_f32().unwrap()[0]
            })
        }
        other => panic!("{other:?}: gateway or burn"),
    };

    let mut times = Vec::with_capacity(frames);
    let mut sink = 0f32;
    for i in 0..warmup + frames {
        let start = Instant::now();
        sink += frame();
        if i >= warmup {
            times.push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{way}: {:.3} ms a frame (median of {frames}; {:.3}-{:.3}) on {}, logit sum {sink:.3}",
        times[frames / 2],
        times[0],
        times[frames - 1],
        dash_mag::describe()
    );
}
