//! One frame's time of MobileNetV3-Small at 224 x 224, batch 1, one head of 1000, on the device the
//! build has. The weights are drawn from a seed. It prints the median, the fastest and the slowest
//! frame after warm-up, from the input's upload to the logits read back.
//!
//! Each frame uploads the input afresh, so no frame starts from a tensor already on the device:
//! `Tensor::from_f32` writes the floats out as little-endian bytes and `from_bytes` copies those
//! bytes once more into the device's tensor.
//!
//! On Flex, `RAYON_NUM_THREADS` sets the number of threads, as in
//! `RAYON_NUM_THREADS=4 cargo run ...`; unset, it is the machine's.
//!
//!   cargo run --release -p dash-models --example frame_bench

use std::time::Instant;

use dash_mag::random::Rng;
use dash_models::MobileNetV3Small;

fn main() {
    let (warmup, frames) = (10, 100);
    let shape = [1, 3, 224, 224];
    // Values in [-2, 2), as a normalised image's are.
    let input: Vec<f32> = (0..shape.iter().product::<usize>() as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0)
        .collect();
    let model = MobileNetV3Small::init(&[1000], &mut Rng::new(0)).unwrap();
    let frame = || {
        let x = dash_mag::Tensor::from_f32(&input, &shape).unwrap();
        model.forward(&x).unwrap()[0].to_f32().unwrap()[0]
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
        "{:.3} ms a frame (median of {frames}; {:.3}-{:.3}) on {}, logit sum {sink:.3}",
        times[frames / 2],
        times[0],
        times[frames - 1],
        dash_mag::describe()
    );
}
