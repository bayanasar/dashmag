//! What reading [`dash_mag::memory`] costs, and whether it waits for the device's queued work.
//!
//!   cargo run --release -p dash-mag --features cuda --example memory_read_cost -- [reads] [size]
//!
//! Two figures. First the time of one read with nothing queued: the median of `reads` (default
//! 1000), with the lowest and highest. Then a read right after `size x size` (default 4096) f32
//! products, eight in a row, are queued and not read: if the read returns well before reading one
//! number of the result does, the read does not wait for the device's work; if it takes as long
//! as the products, it does. Round 0 also compiles the kernels; the rounds after it do not. A side
//! that answers nothing (Flex) says so and stops.

use std::time::Instant;

use dash_mag::random::Rng;

fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("reads and size are counts"))
        .collect();
    let reads = args.first().copied().unwrap_or(1000);
    let size = args.get(1).copied().unwrap_or(4096);
    println!("{}", dash_mag::describe());
    let Some(before) = dash_mag::memory() else {
        println!("this side reports no memory: nothing to time");
        return;
    };
    println!("before: {before:?}");

    // With nothing queued.
    let mut times = Vec::with_capacity(reads);
    for _ in 0..reads {
        let start = Instant::now();
        std::hint::black_box(dash_mag::memory());
        times.push(start.elapsed().as_secs_f64() * 1e6);
    }
    let (low, high) = (
        times.iter().copied().fold(f64::INFINITY, f64::min),
        times.iter().copied().fold(0.0, f64::max),
    );
    println!(
        "a read with nothing queued: {:.1} us (median of {reads}; {low:.1} to {high:.1})",
        median(&mut times)
    );

    // Right after work is queued.
    let a = Rng::new(1)
        .uniform_tensor(&[size, size], -1.0, 1.0)
        .unwrap();
    dash_mag::eval(&[&a]).unwrap();
    for round in 0..4 {
        let start = Instant::now();
        let mut y = a.clone();
        for _ in 0..8 {
            y = y.matmul(&a).unwrap();
        }
        let queued = start.elapsed().as_secs_f64() * 1e3;
        let read_start = Instant::now();
        let during = dash_mag::memory();
        let read = read_start.elapsed().as_secs_f64() * 1e3;
        // Reading a number back waits for the products, on every side.
        let sync_start = Instant::now();
        std::hint::black_box(y.sum().unwrap().to_f32().unwrap());
        let sync = sync_start.elapsed().as_secs_f64() * 1e3;
        println!(
            "round {round}: queued in {queued:.2} ms; the memory read after it {read:.2} ms; a \
             number read back after that {sync:.2} ms; {during:?}"
        );
    }
}
