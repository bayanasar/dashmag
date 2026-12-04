//! One frame's latency through a bound session on dash-burn ([`dash_core::BoundSession`]), on the
//! device the build has (Flex by default), for the table of p50, p99 and the slowest frame at batch
//! 1: a dash-models architecture with one class head of 1000, its weights drawn from a seed (a
//! frame's time does not depend on their values) and handed over as safetensors, bound at
//! `[1, 3, SIZE, SIZE]` on the threads given, then timed frame by frame.
//!
//!   cargo run --release -p dash-burn --example bound_bench -- mobilenet_v3_small 224 --threads 2
//!
//! The architecture is one of `dash_models::ARCHITECTURES`. The face models (BlazeFace, Face Mesh)
//! are not among them: dash-models has them as types of their own, not as architectures of
//! `dash_models::Model`. They join when `Model` builds them from a `ModelSpec` naming them and
//! their raw outputs, and this program writes that spec for them rather than a class head of 1000;
//! until then tract times their ONNX exports.
//!
//! Flags: `--threads N`, the session's threads (1 by default); `--frames F`, the frames timed
//! (1000); `--warmup W`, frames run first and not timed (50).
//!
//! A frame is what an application's loop does once it holds a frame's floats: copy them into the
//! input's buffer, run, and read every output, every value of each added to the frame's checksum,
//! as an application reads them all; the last frame's checksum is printed. The source frame
//! is filled once, before the first, with the same values in [0, 1] on every run of the program.
//! Nothing of a camera, decoding or pre-processing is in it.
//!
//! It prints two lines: the architecture, the shape, the threads, p50, p99 and the slowest frame in
//! ms, the mean, whether the bind's run on zeros warmed the session, and the checksum; then how
//! many frames took more than twice p50. A percentile `p` is the frame at `ceil(p / 100 * F)` of
//! the `F` sorted, counted from 1: p99 of 1000 frames is the 990th, p50 the 500th.

use std::process::ExitCode;
use std::time::Instant;

use dash_burn::BurnRuntime;
use dash_core::{
    Artifact, ArtifactMeta, BackendKind, DType, ModelSpec, OutputSpec, Runtime, TensorSpec, Threads,
};
use dash_mag::random::Rng;
use dash_models::Model;

const USAGE: &str = "usage: bound_bench ARCH SIZE (as mobilenet_v3_small 224) [--threads N] \
                     [--frames F] [--warmup W]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match bench(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bound_bench: {e}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn bench(args: &[String]) -> Result<(), String> {
    let [arch, size, flags @ ..] = args else {
        return Err("an architecture and a size".into());
    };
    let size: usize = size.parse().map_err(|_| format!("{size}: not a size"))?;
    let shape = [1, 3, size, size];
    let (threads, frames, warmup) = flags_of(flags)?;

    let classes: Vec<String> = (0..1000).map(|c| format!("c{c}")).collect();
    let classes: Vec<&str> = classes.iter().map(String::as_str).collect();
    let spec = ModelSpec {
        arch: arch.clone(),
        outputs: vec![OutputSpec::class("classes", &classes)],
        undefined_when: Vec::new(),
    };
    let bytes = Model::init(&spec, &mut Rng::new(1))
        .and_then(|m| m.to_safetensors())
        .map_err(|e| e.to_string())?;
    let art = Artifact {
        backend: BackendKind::Burn,
        bytes,
        meta: ArtifactMeta {
            inputs: vec![TensorSpec::new(DType::F32, &shape)],
            model: Some(spec),
            ..Default::default()
        },
    };
    let threads = Threads::new(threads).map_err(|e| e.to_string())?;
    let mut session = BurnRuntime::new()
        .bind(&art, &threads)
        .map_err(|e| e.to_string())?;
    let source = source_frame(session.inputs()[0].numel());

    let mut checksum = 0.0f64;
    let mut times = Vec::with_capacity(frames);
    for i in 0..warmup + frames {
        let start = Instant::now();
        session
            .input(0)
            .map_err(|e| e.to_string())?
            .copy_from_slice(&source);
        session.run().map_err(|e| e.to_string())?;
        checksum = 0.0;
        for o in 0..session.outputs().len() {
            let values = session.output(o).map_err(|e| e.to_string())?;
            checksum += values.iter().map(|&v| f64::from(v)).sum::<f64>();
        }
        std::hint::black_box(checksum);
        let took = start.elapsed();
        if i >= warmup {
            times.push(took.as_secs_f64() * 1e3);
        }
    }
    report(
        arch,
        &shape,
        threads.count(),
        times,
        session.warmed(),
        checksum,
    );
    Ok(())
}

/// `--threads`, `--frames` and `--warmup`, or their defaults.
fn flags_of(flags: &[String]) -> Result<(usize, usize, usize), String> {
    let (mut threads, mut frames, mut warmup) = (1, 1000, 50);
    let mut flags = flags.iter();
    while let Some(flag) = flags.next() {
        let value = flags
            .next()
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or_else(|| format!("{flag} takes a count"))?;
        match flag.as_str() {
            "--threads" => threads = value,
            "--frames" => frames = value,
            "--warmup" => warmup = value,
            _ => return Err(format!("{flag}: no such flag")),
        }
    }
    if frames == 0 {
        return Err("--frames 0: nothing to time".into());
    }
    if warmup.checked_add(frames).is_none() {
        return Err(format!(
            "--warmup {warmup} and --frames {frames}: more frames than a count holds"
        ));
    }
    Ok((threads, frames, warmup))
}

/// `n` values in [0, 1], the same on every run: the top 24 bits of a multiplicative hash of the
/// index.
fn source_frame(n: usize) -> Vec<f32> {
    (0..n as u64)
        .map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / ((1u64 << 24) - 1) as f32)
        .collect()
}

/// The two lines: the percentiles, the mean and the checksum, then the frames past twice p50.
fn report(name: &str, shape: &[usize], threads: usize, mut ms: Vec<f64>, warmed: bool, sum: f64) {
    ms.sort_by(f64::total_cmp);
    let n = ms.len();
    // The frame at ceil(p / 100 * n), counted from 1.
    let at = |p: usize| ms[(p * n).div_ceil(100) - 1];
    let (p50, p99, max) = (at(50), at(99), ms[n - 1]);
    let mean = ms.iter().sum::<f64>() / n as f64;
    let shape = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("x");
    println!(
        "{name} {shape} threads {threads}: p50 {p50:.3} ms, p99 {p99:.3} ms, max {max:.3} ms, \
         mean {mean:.3} ms over {n} frames; warmed {warmed}; checksum {sum:.6e}"
    );
    let slow = ms.iter().filter(|&&t| t > 2.0 * p50).count();
    println!("frames over 2 x p50: {slow} of {n}");
}
