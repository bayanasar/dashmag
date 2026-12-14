//! Where MobileNetV3-Small's training step goes on the device the build has: each operation of
//! the step timed on its own, at the shape it has in the step, forward alone and forward with its
//! gradient (`vjp`), then summed by kind beside the whole step's time. The parts' sum against the
//! whole says how much the breakdown covers.
//!
//!   cargo run --release -p dash-models --example train_step_parts -- [BATCH=128] [REPEATS=5]
//!
//! Each operation's input has the shape it has in the step: the model is walked once in eval mode
//! on the batch, and each layer's input kept. Its values are not the step's, whose batch norm
//! takes the batch's statistics, not the running ones; the timings take each operation to run as
//! long on any values, which is not checked. A convolution's activation is found by comparing the
//! layer's output with each candidate's. Its backward is its `vjp` less its forward, both
//! the median of `REPEATS` runs after one not counted; a `vjp` here gives the gradient of every
//! input, as the step needs, but for the stem's image. Of an even `REPEATS` the median is the
//! upper middle run, as `train_step_bench`'s. Timed on their own, the operations lose
//! what the step shares between them (the autodiff graph's bookkeeping, memory reused), and the
//! step's sum of them may differ from the step for that.

use std::collections::BTreeMap;
use std::time::Instant;

use dash_mag::activation::{hard_sigmoid, hard_swish, relu};
use dash_mag::loss::loss;
use dash_mag::norm::{BatchNormOptions, batch_norm};
use dash_mag::ops::{Conv2dOptions, conv2d};
use dash_mag::optim::AdamW;
use dash_mag::random::Rng;
use dash_mag::{DType, Result, Tensor, eval, vjp};
use dash_models::MobileNetV3Small;
use dash_models::mobilenet_v3::{ConvBnAct, Feature, Layer, SqueezeExcitation};

const CLASSES: usize = 1000;

fn options() -> BatchNormOptions {
    BatchNormOptions::default()
        .with_eps(1e-3)
        .with_momentum(0.01)
}

fn pool(x: &Tensor) -> Result<Tensor> {
    let s = x.shape();
    x.reshape(&[s[0] as isize, s[1] as isize, -1, 1])?
        .mean_axis(2, false)?
        .squeeze(-1)
}

/// The work of `outs` done on the device: evaluated, and one value of the last read back, which
/// waits for the work queued before it on a side that queues. One value, not the tensor: reading
/// a whole activation back would add its copy to the time, and more to one side of a difference.
fn done(outs: &[Tensor]) {
    let all: Vec<&Tensor> = outs.iter().collect();
    eval(&all).unwrap();
    let last = outs.last().unwrap();
    let one = if last.rank() == 0 {
        last.clone()
    } else {
        last.flatten(0, -1).unwrap().slice(0, 0..1).unwrap()
    };
    std::hint::black_box(one.item().unwrap());
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The median seconds of `f` run `repeats` times after one not counted.
fn timed(repeats: usize, mut f: impl FnMut()) -> f64 {
    f();
    median(
        (0..repeats)
            .map(|_| {
                let began = Instant::now();
                f();
                began.elapsed().as_secs_f64()
            })
            .collect(),
    )
}

type Op = Box<dyn Fn(&[Tensor]) -> Result<Vec<Tensor>>>;

/// One operation of the step: its kind, what it is, its inputs, which of them take a gradient,
/// and the operation.
struct Timed {
    kind: String,
    what: String,
    inputs: Vec<Tensor>,
    op: Op,
}

fn ones_like(t: &Tensor) -> Tensor {
    Tensor::full(&t.shape(), 1.0, DType::F32).unwrap()
}

/// Forward alone, and forward with the gradient of every input, in seconds.
fn time_op(t: &Timed, repeats: usize) -> (f64, f64) {
    let forward = timed(repeats, || done(&(t.op)(&t.inputs).unwrap()));
    let outs = (t.op)(&t.inputs).unwrap();
    let cotangents: Vec<Option<Tensor>> = outs.iter().map(|o| Some(ones_like(o))).collect();
    let with_grad = timed(repeats, || {
        let (outs, grads) = vjp(|ps| (t.op)(ps), &t.inputs, &cotangents).unwrap();
        let mut all = outs;
        all.extend(grads);
        done(&all);
    });
    (forward, with_grad)
}

#[derive(Clone, Copy, PartialEq)]
enum Act {
    Relu,
    HardSwish,
    None,
}

fn apply(act: Act, x: &Tensor) -> Result<Tensor> {
    match act {
        Act::Relu => relu(x),
        Act::HardSwish => hard_swish(x),
        Act::None => Ok(x.clone()),
    }
}

fn same(a: &Tensor, b: &Tensor) -> bool {
    a.to_f32().unwrap() == b.to_f32().unwrap()
}

/// The ops of a convolution, batch norm and activation on `x`, and its output in eval mode.
fn conv_ops(m: &ConvBnAct, x: &Tensor, first: bool, ops: &mut Vec<Timed>) -> Tensor {
    let w = &m.weight.shape();
    let (cout, k) = (w[0], w[2]);
    let groups = m.options.groups;
    let stride = m.options.stride[0];
    let kind = if first {
        "conv: stem".to_string()
    } else if groups > 1 {
        format!("conv: depthwise {k}x{k}")
    } else {
        "conv: pointwise 1x1".to_string()
    };
    let what = format!("{kind} {:?} -> {cout}, stride {stride}", x.shape());
    let o = m.options;
    let y = conv2d(x, &m.weight, None, o).unwrap();
    // The stem's image takes no gradient in the step.
    let (inputs, op): (Vec<Tensor>, Op) = if first {
        let image = x.clone();
        (
            vec![m.weight.clone()],
            Box::new(move |p: &[Tensor]| Ok(vec![conv2d(&image, &p[0], None, o)?])),
        )
    } else {
        (
            vec![x.clone(), m.weight.clone()],
            Box::new(move |p: &[Tensor]| Ok(vec![conv2d(&p[0], &p[1], None, o)?])),
        )
    };
    ops.push(Timed {
        kind,
        what,
        inputs,
        op,
    });
    let running = m.norm.running.clone();
    ops.push(Timed {
        kind: "batch norm (training)".into(),
        what: format!("batch norm {:?}", y.shape()),
        inputs: vec![y.clone(), m.norm.weight.clone(), m.norm.bias.clone()],
        op: Box::new(move |p: &[Tensor]| {
            Ok(vec![
                batch_norm(
                    &p[0],
                    Some(&p[1]),
                    Some(&p[2]),
                    Some(&running),
                    true,
                    options(),
                )?
                .out,
            ])
        }),
    });
    let z = batch_norm(
        &y,
        Some(&m.norm.weight),
        Some(&m.norm.bias),
        Some(&m.norm.running),
        false,
        options(),
    )
    .unwrap()
    .out;
    let out = m.forward(x).unwrap();
    let act = [Act::Relu, Act::HardSwish, Act::None]
        .into_iter()
        .find(|&a| same(&apply(a, &z).unwrap(), &out))
        .expect("the layer's activation is relu, hard swish or none");
    if act != Act::None {
        let name = if act == Act::Relu {
            "relu"
        } else {
            "hard swish"
        };
        ops.push(Timed {
            kind: name.into(),
            what: format!("{name} {:?}", z.shape()),
            inputs: vec![z.clone()],
            op: Box::new(move |p: &[Tensor]| Ok(vec![apply(act, &p[0])?])),
        });
    }
    out
}

fn se_ops(m: &SqueezeExcitation, x: &Tensor, ops: &mut Vec<Timed>) -> Tensor {
    ops.push(Timed {
        kind: "squeeze-and-excitation".into(),
        what: format!("squeeze-and-excitation {:?}", x.shape()),
        inputs: vec![
            x.clone(),
            m.fc1.0.clone(),
            m.fc1.1.clone(),
            m.fc2.0.clone(),
            m.fc2.1.clone(),
        ],
        op: Box::new(|p: &[Tensor]| {
            let o = Conv2dOptions::default();
            let s = pool(&p[0])?.expand_dims(-1)?.expand_dims(-1)?;
            let s = relu(&conv2d(&s, &p[1], Some(&p[2]), o)?)?;
            let s = conv2d(&s, &p[3], Some(&p[4]), o)?;
            Ok(vec![p[0].mul(&hard_sigmoid(&s)?)?])
        }),
    });
    m.forward(x).unwrap()
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("BATCH and REPEATS are numbers"))
        .collect();
    let batch = args.first().copied().unwrap_or(128);
    let repeats = args.get(1).copied().unwrap_or(5).max(1);
    println!(
        "{}: batch {batch} at 224 x 224, each part the median of {repeats} runs",
        dash_mag::describe()
    );

    let model = MobileNetV3Small::init(&[CLASSES], &mut Rng::new(1)).unwrap();
    let x = Rng::new(2)
        .uniform_tensor(&[batch, 3, 224, 224], -1.0, 1.0)
        .unwrap();
    let mut draw = Rng::new(3);
    let targets: Vec<i64> = (0..batch)
        .map(|_| ((draw.uniform() * CLASSES as f64) as i64).min(CLASSES as i64 - 1))
        .collect();
    let weights = vec![1.0f32; CLASSES];

    // The whole step, as train_step_bench runs it.
    let one = Tensor::from_f32(&[1.0], &[]).unwrap();
    let mut adamw = AdamW::new((0.9, 0.999), 1e-8, 0.01);
    let (names, values): (Vec<String>, Vec<Tensor>) = model.parameters().into_iter().unzip();
    let mut grads = Vec::new();
    let whole_vjp = timed(repeats, || {
        let (outs, g) = vjp(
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
        let mut all = outs;
        all.extend(g.iter().cloned());
        done(&all);
        grads = g;
    });
    let whole_forward = timed(repeats, || {
        let out = model.forward_train(&x, None).unwrap();
        let l = loss(
            &out.logits,
            std::slice::from_ref(&targets),
            std::slice::from_ref(&weights),
        )
        .unwrap();
        done(&[l]);
    });
    let update = timed(repeats, || {
        adamw.begin_step();
        let updated: Vec<Tensor> = names
            .iter()
            .zip(values.iter().zip(&grads))
            .map(|(name, (p, g))| adamw.update(name, p, g, 1e-3).unwrap())
            .collect();
        let mut all = updated;
        all.extend(adamw.state().cloned());
        done(&all);
    });

    // Each operation at its shape in the step.
    let mut ops: Vec<Timed> = Vec::new();
    let mut h = x.clone();
    for (i, feature) in model.features.iter().enumerate() {
        h = match feature {
            Feature::Conv(m) => conv_ops(m, &h, i == 0, &mut ops),
            Feature::Block(b) => {
                let input = h.clone();
                let mut y = h.clone();
                for layer in &b.block {
                    y = match layer {
                        Layer::Conv(m) => conv_ops(m, &y, false, &mut ops),
                        Layer::Se(m) => se_ops(m, &y, &mut ops),
                    };
                }
                if b.residual {
                    ops.push(Timed {
                        kind: "residual add".into(),
                        what: format!("residual add {:?}", y.shape()),
                        inputs: vec![y.clone(), input.clone()],
                        op: Box::new(|p: &[Tensor]| Ok(vec![p[0].add(&p[1])?])),
                    });
                    y.add(&input).unwrap()
                } else {
                    y
                }
            }
        };
    }
    let (neck, head) = (model.neck.clone(), model.heads[0].clone());
    let (t2, w2) = (targets.clone(), weights.clone());
    ops.push(Timed {
        kind: "pool, neck, head and loss".into(),
        what: format!("pool, neck, head and loss {:?}", h.shape()),
        inputs: vec![
            h.clone(),
            neck.weight_t.clone(),
            neck.bias.clone(),
            head.weight_t.clone(),
            head.bias.clone(),
        ],
        op: Box::new(move |p: &[Tensor]| {
            let z = hard_swish(&pool(&p[0])?.matmul(&p[1])?.add(&p[2])?)?;
            let logits = z.matmul(&p[3])?.add(&p[4])?;
            Ok(vec![loss(
                std::slice::from_ref(&logits),
                std::slice::from_ref(&t2),
                std::slice::from_ref(&w2),
            )?])
        }),
    });

    let mut by_kind: BTreeMap<String, (usize, f64, f64)> = BTreeMap::new();
    for t in &ops {
        let (f, g) = time_op(t, repeats);
        println!(
            "{:<60} forward {:>8.2} ms, backward {:>8.2} ms",
            t.what,
            f * 1e3,
            (g - f) * 1e3
        );
        let e = by_kind.entry(t.kind.clone()).or_insert((0, 0.0, 0.0));
        e.0 += 1;
        e.1 += f;
        e.2 += g - f;
    }
    let (fsum, bsum) = by_kind
        .values()
        .fold((0.0, 0.0), |(a, b), (_, f, g)| (a + f, b + g));
    println!();
    println!(
        "{:<28} {:>5} {:>12} {:>12} {:>12} {:>7}",
        "kind", "ops", "forward ms", "backward ms", "total ms", "share"
    );
    let mut rows: Vec<_> = by_kind.into_iter().collect();
    rows.sort_by(|a, b| (b.1.1 + b.1.2).total_cmp(&(a.1.1 + a.1.2)));
    for (kind, (n, f, b)) in rows {
        println!(
            "{kind:<28} {n:>5} {:>12.1} {:>12.1} {:>12.1} {:>6.1}%",
            f * 1e3,
            b * 1e3,
            (f + b) * 1e3,
            100.0 * (f + b) / (fsum + bsum)
        );
    }
    println!(
        "{:<28} {:>5} {:>12.1} {:>12.1} {:>12.1}",
        "sum of the parts",
        ops.len(),
        fsum * 1e3,
        bsum * 1e3,
        (fsum + bsum) * 1e3
    );
    println!();
    println!(
        "the whole step: forward and loss {:.1} ms (no gradient), vjp {:.1} ms, so backward {:.1} \
         ms; AdamW's update {:.1} ms; vjp and update {:.1} ms",
        whole_forward * 1e3,
        whole_vjp * 1e3,
        (whole_vjp - whole_forward) * 1e3,
        update * 1e3,
        (whole_vjp + update) * 1e3
    );
    println!(
        "the parts cover {:.1}% of the vjp's time",
        100.0 * (fsum + bsum) / whole_vjp
    );
}
