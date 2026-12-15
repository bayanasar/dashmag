//! `unit_time`: how long a member takes to make a part's unit, its weights already in its store,
//! as a copy's runner does each time it is started again: the units of the list-of-machines
//! recipe's MLP, and one `linear` of 4096 by 4096, 64 MiB of weights, over `dash-mag`.
//!
//!     unit_time [ROUNDS]
//!
//! Each unit is made ROUNDS times (20 by default) after one making not counted, and the least,
//! the median and the most are printed, in milliseconds. The time is the registry's `make`: the
//! weights read from their files and, for a unit over tensors, put on the device. What a runner
//! does before (waiting for the weights) and after (the first step) is not in it. Run it with
//! `--release` and the backend feature of the device to time, `flex` for the CPU; on CUDA with
//! `CUBECL_CUDA_TF32=0` (`dash-mag`'s README, "On CUDA"), or `linear` is refused.

use std::path::{Path, PathBuf};
use std::time::Instant;

use mag_by::{Blob, Trust, Unit};
use mag_mar::unit::{Registry, Weight};

fn main() {
    let rounds: usize = std::env::args()
        .nth(1)
        .map(|r| r.parse().expect("ROUNDS is a count"))
        .unwrap_or(20);
    assert!(rounds > 0, "ROUNDS is at least 1");
    // Made here and not found, readable and writable by this user alone (on Unix): one that
    // exists already is refused, so that no file another user put there is written through.
    let dir = std::env::temp_dir().join(format!("unit-time-{}", std::process::id()));
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder
        .create(&dir)
        .expect("a directory of its own in the temporary directory");
    let registry = Registry::builtin();
    let carried = registry.carried();
    println!("unit, weights, least ms, median ms, most ms ({rounds} rounds)");
    let time = |label: &str, name: &str, files: &[PathBuf]| {
        let unit = Unit {
            name: name.into(),
            version: 1,
        };
        if !carried.contains(&unit) {
            println!("{label}: not carried by this build (no backend feature)");
            return;
        }
        let blobs: Vec<Blob> = files
            .iter()
            .map(|f| Blob {
                hash: String::new(),
                bytes: std::fs::metadata(f).unwrap().len(),
                keep: Trust::Site,
            })
            .collect();
        let weights: Vec<Weight<'_>> = (blobs.iter().zip(files))
            .map(|(blob, path)| Weight { blob, path })
            .collect();
        let bytes: u64 = blobs.iter().map(|b| b.bytes).sum();
        drop(registry.make(&unit, &weights).unwrap());
        let mut ms: Vec<f64> = (0..rounds)
            .map(|_| {
                let start = Instant::now();
                let made = registry.make(&unit, &weights).unwrap();
                let took = start.elapsed().as_secs_f64() * 1e3;
                drop(made);
                took
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        let n = ms.len();
        let median = if n % 2 == 1 {
            ms[n / 2]
        } else {
            (ms[n / 2 - 1] + ms[n / 2]) / 2.0
        };
        println!(
            "{label}, {bytes} B, {:.4}, {median:.4}, {:.4}",
            ms[0],
            ms[n - 1]
        );
    };
    time("split", "split", &[]);
    time("sum", "sum", &[]);
    time("relu", "relu", &[]);
    for (inputs, outputs) in [(64, 64), (64, 8), (4096, 4096)] {
        let w = f32_file(&dir, "w", &[outputs, inputs]);
        let b = f32_file(&dir, "b", &[outputs]);
        time(&format!("linear {outputs}x{inputs}"), "linear", &[w, b]);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A safetensors file of the one f32 tensor `name` of `shape`, its values small and varied.
fn f32_file(dir: &Path, name: &str, shape: &[usize]) -> PathBuf {
    let n: usize = shape.iter().product();
    let bytes: Vec<u8> = (0..n)
        .flat_map(|i| (((i % 251) as f32 - 125.0) / 1000.0).to_le_bytes())
        .collect();
    let view =
        safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.to_vec(), &bytes)
            .unwrap();
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    let path = dir.join(format!("{name}-{}.safetensors", dims.join("x")));
    std::fs::write(&path, safetensors::serialize([(name, view)], None).unwrap()).unwrap();
    path
}
