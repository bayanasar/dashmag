//! What one parallel region costs a rayon pool of each size, with no model in it: the hand-off a
//! Flex operation pays each time it splits its work over the pool, whatever the work.
//!
//!   cargo run --release -p dash-burn --example pool_region
//!
//! For pools of 1, 2, 4, 8 and 12 threads and of one a CPU, it times a `for_each` over four items a
//! thread that do nothing: back to back, 20,000 regions in a row, the median of five rounds; and
//! spaced, each region after 50 us of work on the calling thread alone, as a frame's operations
//! come between serial parts, the mean of 2,000. A region's time is then the threads' waking and
//! joining, which a frame pays once for each operation that splits.

use std::time::Instant;

use rayon::prelude::*;

fn region(pool: &rayon::ThreadPool, n: usize) {
    pool.install(|| {
        (0..4 * n).into_par_iter().for_each(|i| {
            std::hint::black_box(i);
        })
    });
}

fn main() {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut sizes = vec![1, 2, 4, 8, 12];
    sizes.retain(|&n| n < cpus);
    sizes.push(cpus);
    for n in sizes {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("a pool");
        let mut rounds: Vec<f64> = (0..5)
            .map(|_| {
                let regions = 20_000;
                let start = Instant::now();
                for _ in 0..regions {
                    region(&pool, n);
                }
                start.elapsed().as_secs_f64() / f64::from(regions) * 1e6
            })
            .collect();
        rounds.sort_by(f64::total_cmp);
        let regions = 2_000;
        let mut spaced = 0.0;
        for _ in 0..regions {
            let serial = Instant::now();
            while serial.elapsed().as_micros() < 50 {
                std::hint::spin_loop();
            }
            let start = Instant::now();
            region(&pool, n);
            spaced += start.elapsed().as_secs_f64();
        }
        println!(
            "{n:>3} threads: {:8.2} us a region back to back, {:8.2} us after 50 us of serial work",
            rounds[2],
            spaced / f64::from(regions) * 1e6
        );
    }
}
