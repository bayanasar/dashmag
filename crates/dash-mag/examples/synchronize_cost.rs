//! What [`dash_mag::synchronize`] costs, and that it waits for the device's queued work.
//!
//!   cargo run --release -p dash-mag --features cuda --example synchronize_cost -- [waits] [size]
//!
//! Two figures, the work queued and waited for on one thread. First the time of one wait with
//! nothing queued: the median of `waits` (default 1000), with the lowest and highest. Then, in
//! rounds, `size x size` (default 4096) f32 products, eight in a row, queued and evaluated with
//! [`dash_mag::eval_async`], then the wait, then one number of the result read back: if the wait
//! takes as long as the products and the read after it almost nothing, the wait is what paid for
//! the work. Round 0 also compiles the kernels.

use std::time::Instant;

use dash_mag::random::Rng;

fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("waits and size are counts"))
        .collect();
    let waits = args.first().copied().unwrap_or(1000).max(1);
    let size = args.get(1).copied().unwrap_or(4096);
    println!("{}", dash_mag::describe());

    // With nothing queued.
    let a = Rng::new(1)
        .uniform_tensor(&[size, size], -1.0, 1.0)
        .unwrap();
    dash_mag::eval(&[&a]).unwrap();
    std::hint::black_box(a.sum().unwrap().to_f32().unwrap());
    let mut times = Vec::with_capacity(waits);
    for _ in 0..waits {
        let start = Instant::now();
        dash_mag::synchronize().unwrap();
        times.push(start.elapsed().as_secs_f64() * 1e6);
    }
    let (low, high) = (
        times.iter().copied().fold(f64::INFINITY, f64::min),
        times.iter().copied().fold(0.0, f64::max),
    );
    println!(
        "a wait with nothing queued: {:.1} us (median of {waits}; {low:.1} to {high:.1})",
        median(&mut times)
    );

    // Right after work is queued.
    for round in 0..4 {
        let start = Instant::now();
        let mut y = a.clone();
        for _ in 0..8 {
            y = y.matmul(&a).unwrap();
        }
        let s = y.sum().unwrap();
        dash_mag::eval_async(&[&s]).unwrap();
        let queued = start.elapsed().as_secs_f64() * 1e3;
        let wait_start = Instant::now();
        dash_mag::synchronize().unwrap();
        let wait = wait_start.elapsed().as_secs_f64() * 1e3;
        let read_start = Instant::now();
        std::hint::black_box(s.to_f32().unwrap());
        let read = read_start.elapsed().as_secs_f64() * 1e3;
        println!(
            "round {round}: queued in {queued:.2} ms; the wait after it {wait:.2} ms; a number \
             read back after that {read:.2} ms"
        );
    }
}
