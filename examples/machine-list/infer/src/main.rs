//! `machine-list-infer`: `mag-mar`'s member program carrying `resnet18` besides `mag-mar`'s own
//! units, and the door's command; and the recipe's tools around the inference job.
//!
//!     machine-list-infer                         the member program, with MAG_START
//!     machine-list-infer door ...                the door's command, as `mag-mar door`
//!     machine-list-infer items OUT [IMAGE...]    JPEG images made items, one file each in OUT;
//!                                                with none given, their paths on standard input
//!     machine-list-infer graph WEIGHT ITEM [JOB] the job's graph, on standard output
//!     machine-list-infer chain WEIGHT OUT [JOB]  the checkpoint split into one file per piece,
//!                                                `OUT/PART.safetensors`, and the chain's graph
//!                                                of them, on standard output (M-6)
//!     machine-list-infer memory WEIGHT [N H W]   each piece's memory, predicted and measured
//!                                                alone on the device, at an item [N, 3, H, W]
//!                                                (by default [1, 3, 224, 224]) (M-6)
//!     machine-list-infer standalone (WEIGHT | --pieces DIR) ITEM... [--device N] [--seconds S]
//!                                                the unit alone on one device: items a second
//!     machine-list-infer reference WEIGHT OUT ITEM... [--device N]
//!                                                the unit alone on one device: its output for
//!                                                each item, `OUT/resnet18-I.safetensors` in the
//!                                                order given, as `door result` names a result
//!     machine-list-infer throughput LEDGER JOB [MEMBER=RATE]...
//!                                                the job's items a second, from the ledger, and
//!                                                against the sum of its members' standalone rates

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use machine_list_infer::{BACKEND, graph, item, standalone, throughput, units};

const USAGE: &str = "usage: machine-list-infer, with MAG_START naming the member's start file
       machine-list-infer door ...
       machine-list-infer items OUT [IMAGE.jpg...]
       machine-list-infer graph WEIGHT ITEM [JOB]
       machine-list-infer chain WEIGHT OUT [JOB]
       machine-list-infer memory WEIGHT [N H W]
       machine-list-infer memory-copies WEIGHT K
       machine-list-infer standalone (WEIGHT | --pieces DIR) ITEM... [--device N] [--seconds S]
       machine-list-infer reference WEIGHT OUT ITEM... [--device N]
       machine-list-infer throughput LEDGER JOB [MEMBER=RATE]...";

const NO_BACKEND: &str = "machine-list-infer: built without a backend, so it runs no unit over \
                          tensors: build it with `--features flex`, `cuda`, `rocm` or `mlx`";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let tool = match args.split_first() {
        Some((first, rest)) if first == "items" => items(rest),
        Some((first, rest)) if first == "graph" => write_graph(rest),
        Some((first, rest)) if first == "chain" => write_chain(rest),
        Some((first, rest)) if first == "memory" => read_memory(rest),
        Some((first, rest)) if first == "memory-piece" => read_piece_memory(rest),
        Some((first, rest)) if first == "memory-copies" => read_copies_memory(rest),
        Some((first, rest)) if first == "standalone" => run_standalone(rest),
        Some((first, rest)) if first == "reference" => write_reference(rest),
        Some((first, rest)) if first == "throughput" => read_throughput(rest),
        Some((first, _)) if first == "door" => return mag_mar::program(units()),
        _ if !BACKEND => {
            eprintln!("{NO_BACKEND}");
            return ExitCode::from(2);
        }
        _ => return mag_mar::program(units()),
    };
    match tool {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("machine-list-infer: {why}");
            ExitCode::from(2)
        }
    }
}

fn usage<T>() -> Result<T, String> {
    Err(format!("arguments not taken\n{USAGE}"))
}

/// `items OUT [IMAGE...]`: each image made an item, `OUT/NNNNN.safetensors` in the order given.
fn items(args: &[String]) -> Result<(), String> {
    let [out, images @ ..] = args else {
        return usage();
    };
    // None given: their paths on standard input, a line each, as `find` lists them.
    let read: Vec<String>;
    let images = if images.is_empty() {
        read = std::io::stdin()
            .lines()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("standard input: {e}"))?
            .into_iter()
            .filter(|l| !l.is_empty())
            .collect();
        read.as_slice()
    } else {
        images
    };
    if images.is_empty() {
        return Err("no images given".into());
    }
    let out = Path::new(out);
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let side = machine_list_infer::CROP;
    for (i, image) in images.iter().enumerate() {
        let bytes = std::fs::read(image).map_err(|e| format!("{image}: {e}"))?;
        let values = item::from_jpeg(&bytes).map_err(|e| format!("{image}: {e}"))?;
        let file = out.join(format!("{i:05}.safetensors"));
        std::fs::write(&file, item::file(&[1, 3, side, side], &values))
            .map_err(|e| format!("{}: {e}", file.display()))?;
    }
    eprintln!(
        "machine-list-infer: {} items of [1, 3, {side}, {side}] in {}",
        images.len(),
        out.display()
    );
    Ok(())
}

/// `graph WEIGHT ITEM [JOB]`: the job's graph, the weight named by its hash, the input's items
/// as large as ITEM's tensor.
fn write_graph(args: &[String]) -> Result<(), String> {
    let (weight, one, job) = match args {
        [w, i] => (w, i, "infer"),
        [w, i, j] => (w, i, j.as_str()),
        _ => return usage(),
    };
    let bytes = std::fs::read(weight).map_err(|e| format!("{weight}: {e}"))?;
    let item = item::read(Path::new(one))?;
    let graph = graph(
        job,
        &machine_list_infer::blob(&bytes),
        item.bytes.len() as u64,
    );
    println!("{}", serde_json::to_string_pretty(&graph).expect("JSON"));
    Ok(())
}

/// `chain WEIGHT OUT [JOB]`: each piece's file, `OUT/PART.safetensors`, and the chain's graph,
/// each item `[1, 3, CROP, CROP]`. Each piece is a weight to hand in with `--weight` at the door.
fn write_chain(args: &[String]) -> Result<(), String> {
    use machine_list_infer::{CROP, chain};
    let (weight, out, job) = match args {
        [w, o] => (w, o, "deep"),
        [w, o, j] => (w, o, j.as_str()),
        _ => return usage(),
    };
    std::fs::create_dir_all(out).map_err(|e| format!("{out}: {e}"))?;
    let mut weights = Vec::new();
    for (piece, bytes) in chain::split(Path::new(weight))? {
        let path = Path::new(out).join(format!("{}.safetensors", chain::part(piece)));
        std::fs::write(&path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        weights.push((piece, machine_list_infer::blob(&bytes)));
    }
    let graph = chain::graph(job, &weights, [1, CROP as u64, CROP as u64]);
    println!("{}", serde_json::to_string_pretty(&graph).expect("JSON"));
    Ok(())
}

/// `memory WEIGHT [N H W]`: each piece's memory, predicted and measured, a line each. Each piece
/// is measured in a process of its own (`memory-piece`), which holds nothing on the device before
/// it ([`chain::measure`]).
fn read_memory(args: &[String]) -> Result<(), String> {
    use machine_list_infer::{CROP, chain};
    if !BACKEND {
        return Err(NO_BACKEND.trim_start_matches("machine-list-infer: ").into());
    }
    let (weight, item) = match args {
        [w] => (w, [1, CROP as u64, CROP as u64]),
        [w, n, h, x] => (w, item_of(n, h, x)?),
        _ => return usage(),
    };
    let dir =
        std::env::temp_dir().join(format!("machine-list-infer-memory-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let pieces = chain::split(Path::new(weight));
    let measured = pieces.and_then(|pieces| {
        let me = std::env::current_exe().map_err(|e| format!("this program's path: {e}"))?;
        pieces
            .into_iter()
            .map(|(piece, bytes)| {
                let file = dir.join(format!("{}.safetensors", chain::part(piece)));
                std::fs::write(&file, &bytes).map_err(|e| format!("{}: {e}", file.display()))?;
                let out = std::process::Command::new(&me)
                    .arg("memory-piece")
                    .arg(&file)
                    .args(item.map(|d| d.to_string()))
                    .output()
                    .map_err(|e| format!("{}: {e}", me.display()))?;
                let said = String::from_utf8_lossy(&out.stdout);
                if !out.status.success() {
                    return Err(format!(
                        "{}: {}",
                        chain::part(piece),
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
                Ok(said.trim().to_string())
            })
            .collect::<Result<Vec<_>, String>>()
    });
    let _ = std::fs::remove_dir_all(&dir);
    let lines = measured?;
    println!(
        "memory of each piece on {}, at [{}, 3, {}, {}], each in a process of its own:",
        dash_mag::describe(),
        item[0],
        item[1],
        item[2]
    );
    for line in lines {
        println!("{line}");
    }
    Ok(())
}

/// `memory-piece FILE N H W`: one piece's memory, measured in this process, as one line.
fn read_piece_memory(args: &[String]) -> Result<(), String> {
    use machine_list_infer::chain;
    let [file, n, h, w] = args else {
        return usage();
    };
    let bytes = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
    let Some(m) = chain::measure(&bytes, item_of(n, h, w)?)? else {
        return Err(format!(
            "the device, {}, reports no memory",
            dash_mag::describe()
        ));
    };
    let mib = |b: u64| b as f64 / f64::from(1 << 20);
    println!(
        "{:<9} predicted {:7.2} MiB, {} {:7.2} MiB, {:.2} of the prediction",
        chain::part(m.piece),
        mib(m.predicted),
        if m.peak {
            "peak"
        } else {
            "held after the step (a floor)"
        },
        mib(m.measured),
        m.measured as f64 / m.predicted as f64
    );
    Ok(())
}

/// `memory-copies WEIGHT K`: the memory of 1 to K copies of the whole model on one device in this
/// process, as a member's runners hold them: each copy on a thread of its own, made from the
/// weight and run one step on a `[1, 3, 224, 224]` item, and held while the next is made. After
/// each, what the device holds above what it held before the first, and the peak, as the side
/// reports them, one line a count.
fn read_copies_memory(args: &[String]) -> Result<(), String> {
    use std::sync::mpsc;
    if !BACKEND {
        return Err(NO_BACKEND.trim_start_matches("machine-list-infer: ").into());
    }
    let [weight, k] = args else {
        return usage();
    };
    let k: usize = k
        .parse()
        .ok()
        .filter(|&k| k > 0)
        .ok_or("K is a count above 0")?;
    let weight = PathBuf::from(weight);
    dash_mag::synchronize().map_err(|e| e.0)?;
    let before = dash_mag::memory()
        .ok_or_else(|| format!("the device, {}, reports no memory", dash_mag::describe()))?;
    dash_mag::reset_peak_memory();
    let mib = |b: usize| b as f64 / f64::from(1 << 20);
    println!(
        "copies of the whole model on {}, each on a thread of its own, one step of [1, 3, 224, 224] \
         each; MiB above {:.1} held before the first:",
        dash_mag::describe(),
        mib(before.active)
    );
    // Each copy's thread holds its model until told to end, as a runner holds its unit; told, and
    // waited for, whether every copy was read or one failed.
    let mut ends = Vec::new();
    let mut threads = Vec::new();
    let read = (1..=k).try_for_each(|copy| -> Result<(), String> {
        let (made, told) = mpsc::channel::<Result<(), String>>();
        let (end, ended) = mpsc::channel::<()>();
        let weight = weight.clone();
        threads.push(std::thread::spawn(move || {
            let run = || -> Result<dash_models::resnet::ResNet, String> {
                let model = machine_list_infer::model(&weight)?;
                let x = (dash_mag::random::Rng::new(copy as u64))
                    .uniform_tensor(&[1, 3, 224, 224], -2.0, 2.0)
                    .map_err(|e| e.0)?;
                let y = model.forward(&x).map_err(|e| e.0)?;
                dash_mag::eval(&y.iter().collect::<Vec<_>>()).map_err(|e| e.0)?;
                dash_mag::synchronize().map_err(|e| e.0)?;
                Ok(model)
            };
            let model = run();
            let _ = made.send(model.as_ref().map(|_| ()).map_err(Clone::clone));
            let _ = ended.recv();
            drop(model);
        }));
        ends.push(end);
        told.recv().map_err(|_| "a copy's thread ended")??;
        let now = dash_mag::memory().ok_or("the backend stopped reporting memory")?;
        println!(
            "{copy} copies: held {:8.1}, peak {}",
            mib(now.active.saturating_sub(before.active)),
            now.peak.map_or("not reported".into(), |p| format!(
                "{:8.1}",
                mib(p.saturating_sub(before.active))
            ))
        );
        Ok(())
    });
    drop(ends);
    for t in threads {
        let _ = t.join();
    }
    read
}

/// An item's `[N, H, W]`, each a count above 0.
fn item_of(n: &str, h: &str, w: &str) -> Result<[u64; 3], String> {
    let d = |s: &str| s.parse::<u64>().ok().filter(|&d| d > 0);
    match (d(n), d(h), d(w)) {
        (Some(n), Some(h), Some(w)) => Ok([n, h, w]),
        _ => Err("N, H and W are counts above 0".into()),
    }
}

/// `standalone (WEIGHT | --pieces DIR) ITEM... [--device N] [--seconds S]`.
fn run_standalone(args: &[String]) -> Result<(), String> {
    if !BACKEND {
        return Err(NO_BACKEND.trim_start_matches("machine-list-infer: ").into());
    }
    let (mut device, mut seconds) = (0usize, 30.0f64);
    let mut pieces: Option<PathBuf> = None;
    let mut files: Vec<PathBuf> = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--pieces" => {
                pieces = Some(args.next().ok_or("`--pieces` takes a directory")?.into());
            }
            "--device" => {
                device = args
                    .next()
                    .and_then(|n| n.parse().ok())
                    .ok_or("`--device` takes an index")?;
            }
            "--seconds" => {
                seconds = args
                    .next()
                    .and_then(|n| n.parse().ok())
                    .filter(|s: &f64| s.is_finite() && *s >= 0.0)
                    .ok_or("`--seconds` takes a number of seconds")?;
            }
            _ => files.push(arg.into()),
        }
    }
    // With `--pieces` every file is an item; without, the first is the weight.
    let (weight, items) = match (&pieces, files.as_slice()) {
        (Some(_), items) => (None, items),
        (None, [weight, items @ ..]) => (Some(weight), items),
        (None, []) => return usage(),
    };
    let items = items
        .iter()
        .map(|p| item::read(p))
        .collect::<Result<Vec<_>, _>>()?;
    let (report, unit) = match (&pieces, weight) {
        (Some(dir), _) => (
            standalone::run_pieces(dir, &items, device, 3, seconds)?,
            "its ten pieces in turn",
        ),
        (None, Some(weight)) => (
            standalone::run(weight, &items, device, 3, seconds)?,
            machine_list_infer::UNIT,
        ),
        (None, None) => return usage(),
    };
    println!(
        "standalone: {} on {}{}: {} steps in {:.3} s, {:.3} items/s; the median step {:.2} ms",
        unit,
        report.device,
        if report.tf32 {
            " (f32 products in TF32)"
        } else {
            ""
        },
        report.steps,
        report.seconds,
        report.rate(),
        report.median * 1e3
    );
    Ok(())
}

/// `throughput LEDGER JOB [MEMBER=RATE]...`.
fn read_throughput(args: &[String]) -> Result<(), String> {
    let [ledger, job, rates @ ..] = args else {
        return usage();
    };
    let text = std::fs::read_to_string(ledger).map_err(|e| format!("{ledger}: {e}"))?;
    let run = throughput::read(&text, job).ok_or(format!("no result of `{job}` in {ledger}"))?;
    let window = run.ended - run.began;
    println!(
        "{job}: {} results in {window:.3} s from its first step to its last result: {:.3} items/s",
        run.results,
        run.rate()
    );
    if let (Some(submitted), Some(done)) = (run.submitted, run.done) {
        println!(
            "{job}: {:.3} s from its submission to its end, {:.3} items/s",
            done - submitted,
            run.results as f64 / (done - submitted)
        );
    }
    for (member, m) in &run.members {
        println!(
            "{job}: {member}: {} results; {} steps in {:.3} s of steps, {:.3} items/s of its steps",
            m.results,
            m.steps,
            m.seconds,
            m.steps as f64 / m.seconds
        );
    }
    if rates.is_empty() {
        return Ok(());
    }
    let mut sum = 0.0;
    for given in rates {
        let (member, rate) = given
            .split_once('=')
            .and_then(|(m, r)| Some((m, r.parse::<f64>().ok()?)))
            .ok_or(format!("`{given}` is not MEMBER=RATE"))?;
        if !run.members.contains_key(member) {
            println!("{job}: {member} ran none of its items");
        }
        sum += rate;
    }
    println!(
        "{job}: {:.3} items/s against the sum of the standalone rates, {sum:.3}: {:.1}%",
        run.rate(),
        100.0 * run.rate() / sum
    );
    Ok(())
}

/// `reference WEIGHT OUT ITEM... [--device N]`: the unit's output for each item, run alone.
fn write_reference(args: &[String]) -> Result<(), String> {
    if !BACKEND {
        return Err(NO_BACKEND.trim_start_matches("machine-list-infer: ").into());
    }
    let mut device = 0usize;
    let mut files: Vec<PathBuf> = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device" => {
                device = args
                    .next()
                    .and_then(|n| n.parse().ok())
                    .ok_or("`--device` takes an index")?;
            }
            _ => files.push(arg.into()),
        }
    }
    let [weight, out, items @ ..] = files.as_slice() else {
        return usage();
    };
    if items.is_empty() {
        return usage();
    }
    let items = items
        .iter()
        .map(|p| item::read(p))
        .collect::<Result<Vec<_>, _>>()?;
    let outputs = standalone::outputs(weight, &items, device)?;
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    for (i, t) in outputs.iter().enumerate() {
        let path = out.join(format!("{}-{i}.safetensors", machine_list_infer::UNIT));
        let shape: Vec<usize> = t.shape.iter().map(|&n| n as usize).collect();
        let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape, &t.bytes)
            .map_err(|e| format!("output {i}: {e}"))?;
        let bytes = safetensors::serialize([(machine_list_infer::UNIT, view)], None)
            .map_err(|e| format!("output {i}: {e}"))?;
        std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    println!(
        "reference: {} outputs of {} on {} in {}",
        outputs.len(),
        machine_list_infer::UNIT,
        dash_mag::describe(),
        out.display()
    );
    Ok(())
}
