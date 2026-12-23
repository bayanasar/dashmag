//! What a decoder on disk needs of memory, summed before it is loaded, beside what loading and
//! running it takes:
//!
//!   cargo run --release -p dash-models --example decoder_memory --features dash-mag/cuda -- \
//!     <checkpoint directory> [key=value ..]
//!
//! `dtype=bf16` (or f16, f32), `zeros=7` (the convention of a 4-bit file's stored zeros: 7 or 8),
//! `sequences=1`, `prompt=512`, `answer=16`, `together=<sequences>`, `piece=<tokens>` (to read the
//! prompts by `extend`, that many tokens of each a call, rather than whole by `prefill`),
//! `stepping=fixed` (or growing, or rows), `replay=1` (the steps in place recorded and replayed),
//! `limit=<bytes>` (stop before anything is allocated if the need passes it), and `whole=1` to load
//! the way that holds the file in memory. A prompt is made of arbitrary tokens; `answer` steps are
//! run, or 4 where the steps are in place, as those hold their full length from the first.
//!
//! The host's peak is the process's largest resident memory (Linux). The device's bytes in use are
//! read by a thread throughout each stage, so a peak shorter than its reading is missed; what the
//! pools reserve is the most they grew to, as they give nothing back unasked.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

use dash_mag::ops::QuantFormat;
use dash_mag::step::{State, StepOptions, Stepper};
use dash_mag::{DType, Error, Result, Tensor};
use dash_models::checkpoint::gptq_options;
use dash_models::memory::{Reading, Run, Stepping, Weights, need};
use dash_models::{Checkpoint, Decoder, DecoderConfig};

fn mib(bytes: impl TryInto<u64>) -> f64 {
    bytes.try_into().unwrap_or(u64::MAX) as f64 / (1 << 20) as f64
}

/// A line of `/proc/self/status`, in bytes; 0 where there is none.
fn resident(line: &str) -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let found = status.lines().find_map(|l| l.strip_prefix(line));
    let kib = found.and_then(|l| {
        l.trim_matches([':', ' ', '\t'])
            .split(' ')
            .next()?
            .parse()
            .ok()
    });
    kib.unwrap_or(0u64) * 1024
}

/// `f`'s value; prints the most in use and reserved while it ran, beside `summed`.
fn stage<T>(what: &str, summed: u64, f: impl FnOnce() -> Result<T>) -> Result<T> {
    dash_mag::synchronize()?;
    dash_mag::clear_cache();
    let (done, most) = (AtomicBool::new(false), AtomicUsize::new(0));
    let out = std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(SeqCst) {
                most.fetch_max(dash_mag::memory().map_or(0, |m| m.active), SeqCst);
            }
        });
        let out = f();
        let waited = dash_mag::synchronize();
        done.store(true, SeqCst);
        waited.and(out)
    })?;
    match dash_mag::memory() {
        Some(m) => {
            let (most, pools) = (most.load(SeqCst), m.active + m.cache);
            println!(
                "{what}: {:.1} MiB summed; {:.1} in use at most ({:.3}), {:.1} reserved ({:.3}), \
                 {:.1} in use after",
                mib(summed),
                mib(most as u64),
                most as f64 / summed as f64,
                mib(pools as u64),
                pools as f64 / summed as f64,
                mib(m.active as u64),
            );
        }
        None => println!(
            "{what}: {:.1} MiB summed; this device gives no figure",
            mib(summed)
        ),
    }
    Ok(out)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = std::path::PathBuf::from(args.next().ok_or(Error("a checkpoint directory".into()))?);
    let rest: Vec<String> = args.collect();
    let option = |key: &str| {
        let found = rest.iter().filter_map(|a| a.split_once('='));
        found.rev().find(|(k, _)| *k == key).map(|(_, v)| v)
    };
    let count = |key: &str, default: usize| match option(key) {
        None => Ok(default),
        Some(v) => v.parse().map_err(|_| Error(format!("{key}={v}"))),
    };
    let dtype = match option("dtype").unwrap_or("bf16") {
        "bf16" => DType::BF16,
        "f16" => DType::F16,
        "f32" => DType::F32,
        other => return Err(Error(format!("dtype={other}"))),
    };
    let zeros = match option("zeros").unwrap_or("7") {
        "7" => QuantFormat::SymmetricV1,
        "8" => QuantFormat::Symmetric,
        other => return Err(Error(format!("zeros={other}"))),
    };
    let sequences = count("sequences", 1)?;
    let mut run = Run::new(sequences, count("prompt", 512)?, count("answer", 16)?)
        .with_together(count("together", sequences)?);
    if option("piece").is_some() {
        let tokens = count("piece", 0)?;
        let held = run.prompt.saturating_sub(tokens);
        run = run.with_reading(Reading::Extend { tokens, held });
    }
    run = run.with_stepping(match option("stepping").unwrap_or("fixed") {
        "fixed" => Stepping::Fixed,
        "rows" => Stepping::Rows,
        "growing" => Stepping::Growing,
        other => return Err(Error(format!("stepping={other}"))),
    });
    run = run.with_replay(count("replay", 0)? == 1);

    let text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| Error(format!("{}: {e}", dir.display())))?;
    let mut config = DecoderConfig::from_transformers(&text)?;
    config.max_positions = run.positions();
    let mut files = Checkpoint::open(&dir)?;
    if let Some(options) = gptq_options(&text, zeros)? {
        files = files.with_gptq(options);
    }
    let sum = need(&config, dtype, &Weights::Of(&files), &run)?;
    println!("{run:?}\n{sum:?}\npeak {:.1} MiB", mib(sum.peak()));
    sum.within(count("limit", usize::MAX)? as u64)?;

    // The device's own setting up, before the host's peak is started again.
    Tensor::zeros(&[1], dtype)?.to_bytes()?;
    let _ = std::fs::write("/proc/self/clear_refs", "5");
    let before = resident("VmRSS");
    let model = stage("the weights", sum.weights + sum.loading, || {
        if count("whole", 0)? == 0 {
            return Decoder::from_checkpoint(&config, &files, dtype);
        }
        let bytes = std::fs::read(dir.join("model.safetensors"))
            .map_err(|e| Error(format!("{}: {e}", dir.display())))?;
        Decoder::from_safetensors(&config, &bytes, dtype)
    })?;
    println!(
        "the host while loading: {:.1} MiB at most past {:.1} before, {:.1} past it after",
        mib(resident("VmHWM").saturating_sub(before)),
        mib(before),
        mib(resident("VmRSS").saturating_sub(before))
    );

    let token = |i: usize| (i * 97 % config.vocab) as i32;
    // One call's prompts, whole or in pieces: the last position's logits, and the states.
    let read = || -> Result<_> {
        match run.reading {
            Reading::Prefill => {
                let ids: Vec<i32> = (0..run.together * run.prompt).map(token).collect();
                let ids = Tensor::from_i32(&ids, &[run.together, run.prompt])?;
                let (hidden, cache) = model.prefill(&ids)?;
                let at = hidden.slice(1, run.prompt - 1..run.prompt)?.squeeze(1)?;
                Ok((model.logits(&at)?, cache))
            }
            Reading::Extend { tokens, .. } => {
                let mut cache = model.empty(run.together)?;
                loop {
                    let from = cache.len();
                    let counts = vec![tokens.min(run.prompt - from); run.together];
                    let row =
                        |r: usize| (from..from + counts[0]).map(move |t| token(r * run.prompt + t));
                    let ids: Vec<i32> = (0..run.together).flat_map(row).collect();
                    let ids = Tensor::from_i32(&ids, &[ids.len()])?;
                    let hidden = model.extend(&ids, &counts, &mut cache)?;
                    if cache.len() == run.prompt {
                        let ends = (1..=run.together).map(|r| (r * counts[0] - 1) as i32);
                        let ends = Tensor::from_i32(&ends.collect::<Vec<_>>(), &[run.together])?;
                        return Ok((model.logits(&hidden.take(&ends, 0)?)?, cache));
                    }
                }
            }
        }
    };
    let next = |rows: usize| Tensor::from_i32(&vec![1; rows], &[rows]);
    let (mut caches, mut states) = (Vec::new(), Vec::new());
    // One for each state: a recording's buffers are of one batch at a time.
    let options = StepOptions::default().with_replay(run.replay);
    let steppers = (0..run.sequences / run.together).map(|_| Stepper::new(options));
    let mut steppers: Vec<_> = steppers.collect();
    let last = stage("reading the prompts", sum.weights + sum.prefill, || {
        let mut last = None;
        if run.stepping == Stepping::Rows {
            let none = model.empty(run.sequences)?;
            let batch = model.step_state(&none, &next(run.sequences)?, run.positions())?;
            states.push(State::new(batch));
        }
        for call in 0..run.sequences / run.together {
            let (logits, cache) = read()?;
            last = Some(logits);
            // Put to its full length before the next prompt is read.
            let full = || model.step_state(&cache, &next(run.together)?, run.positions());
            match run.stepping {
                Stepping::Fixed => states.push(State::new(full()?)),
                Stepping::Rows => {
                    let batch = states.pop().ok_or(Error("no batch".into()))?;
                    states.push(steppers[0].put(batch, call * run.together, &full()?)?);
                }
                Stepping::Growing => caches.push(cache),
            }
        }
        last.ok_or(Error("no prompts".into()))
    })?;
    println!("the last logits' first four: {:?}", &last.to_f32()?[..4]);
    drop(last);
    if run.stepping == Stepping::Growing {
        stage("growing steps", sum.weights + sum.step, || {
            for _ in 0..run.answer {
                for cache in &mut caches {
                    model.logits(&model.step(&next(run.together)?, cache)?)?;
                }
            }
            Ok(())
        })?;
    } else {
        stage("4 steps in place", sum.weights + sum.step, || {
            for _ in 0..4.min(run.answer) {
                for (state, stepper) in states.iter_mut().zip(&mut steppers) {
                    let before = std::mem::replace(state, State::new(Vec::new()));
                    *state = stepper.step(before, |t| model.step_tensors(t))?;
                }
            }
            Ok(())
        })?;
    }
    if caches.len() + states.len() > 1 {
        let before = dash_mag::memory();
        drop((caches.pop(), states.pop()));
        dash_mag::synchronize()?;
        if let (Some(a), Some(b)) = (before, dash_mag::memory()) {
            let back = a.active - b.active;
            println!(
                "one call's sequences dropped: {:.1} MiB in use given back",
                mib(back as u64)
            );
            dash_mag::clear_cache();
            let after = dash_mag::memory().map_or(0, |m| m.active + m.cache);
            let held = a.active + a.cache;
            println!(
                "reserved {:.1} MiB before, {:.1} after clear_cache",
                mib(held as u64),
                mib(after as u64)
            );
        }
    }
    Ok(())
}
