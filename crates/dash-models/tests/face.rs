//! MediaPipe's face detector, BlazeFace, and its face landmark model, Face Mesh, over dash-mag's
//! tensor: the port's tensors by name and shape, strict loading, the raw outputs laid out as TFLite
//! lays them; and the port's published weights, read with no model built, give the port's answers
//! on public portraits and the faces it cuts from them, and the answers tract gives on torch's ONNX
//! export of the port.
//!
//! The weight tests are ignored by default; they need the PyTorch port of MediaPipe's models at the
//! commit recorded (its `.pth` files, which no Python is needed to fetch —
//!   C=65f2549ba35cd61dfd29f402f6c21882a32fabb1
//!   curl -LO https://raw.githubusercontent.com/zmurez/MediaPipePyTorch/$C/blazeface.pth
//!   (and blazefaceback.pth, blazeface_landmark.pth)
//! — at `DASH_MEDIAPIPE`, default `mediapipe/` in `DASH_FIXTURES`, itself by default the
//! repository's `fixtures/`), the port's answers and exports from `tools/record_face.py` at
//! `DASH_FACE_FIXTURES` (default `face/` in `DASH_FIXTURES`), and the `pytorch` feature:
//!   cargo test --release -p dash-models --features pytorch --test face -- --include-ignored
//!
//! # The bound
//!
//! Each output is held to the port's within twice the rounding torch's own f32 path makes on it:
//! the largest difference, over every value of every case recorded, between torch's answer in f32
//! and its answer with the model and its input in f64 (`Subject::bound`). The model here and tract
//! are f32 paths of the same arithmetic summing in other orders, each allowed about what torch's
//! is, so that two of them may differ by twice that. About: on Flex on an AMD Ryzen 9 9900X the
//! model's own distance from the f64 answer reached 1.32 times torch's (the back detector's scores
//! on the batch in [-1, 1]), and every difference from torch and from tract was within 0.71 of the
//! bound (against tract, on the mesh's points). Nothing matches bit for bit across two sides, each
//! convolution summing in its own order; within the model the outputs' layout is exact, and is
//! held bit for bit. The bound is the arithmetic's, not a device's, so it is the same wherever the
//! model runs (Flex, or with `--features dash-mag/cuda` and `CUBECL_CUDA_TF32=0` that card, or MLX
//! on macOS); only Flex has run it.

use std::collections::BTreeMap;

use dash_mag::random::Rng;
use dash_mag::{DType, Tensor};
use dash_models::blaze::{Layer, run};
use dash_models::blazeface::{ANCHORS, BlazeFace, COORDS, Variant};
use dash_models::face_mesh::{FaceMesh, POINTS, SIZE};

/// Every tensor of a safetensors file by name: its shape and values.
fn tensors(bytes: &[u8]) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
    safetensors::SafeTensors::deserialize(bytes)
        .unwrap()
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            let values = view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            (name, (view.shape().to_vec(), values))
        })
        .collect()
}

fn serialize(tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) -> Vec<u8> {
    let bytes: BTreeMap<&String, Vec<u8>> = tensors
        .iter()
        .map(|(name, (_, v))| (name, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect();
    let views = tensors.iter().map(|(name, (shape, _))| {
        let view = safetensors::tensor::TensorView::new(
            safetensors::tensor::Dtype::F32,
            shape.clone(),
            &bytes[name],
        )
        .unwrap();
        (name.clone(), view)
    });
    safetensors::serialize(views, None).unwrap()
}

/// FNV-1a over each name and its values' bits, in the order given.
fn fingerprint<'a>(named: impl IntoIterator<Item = (&'a str, &'a [f32])>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (name, values) in named {
        eat(name.as_bytes());
        for v in values {
            eat(&v.to_bits().to_le_bytes());
        }
    }
    h
}

/// The fingerprint of every drawn tensor of each model from seed 42, recorded on Flex, and the
/// same on every side: each value is drawn and rounded on the host, in the order the model is
/// built.
#[test]
fn a_seed_gives_the_same_drawn_weights_on_every_side() {
    let of = |bytes: Vec<u8>| {
        let file = tensors(&bytes);
        fingerprint(file.iter().map(|(n, (_, v))| (n.as_str(), v.as_slice())))
    };
    let got = [
        of(BlazeFace::init(Variant::Front, &mut Rng::new(42))
            .unwrap()
            .to_safetensors()
            .unwrap()),
        of(BlazeFace::init(Variant::Back, &mut Rng::new(42))
            .unwrap()
            .to_safetensors()
            .unwrap()),
        of(FaceMesh::init(&mut Rng::new(42))
            .unwrap()
            .to_safetensors()
            .unwrap()),
    ];
    println!("drawn {got:x?} on {}", dash_mag::describe());
    assert_eq!(got, DRAWN_SEED_42);
}

/// Recorded on Flex (x86-64), 2026-12-04: the front and back detectors, and the mesh.
const DRAWN_SEED_42: [u64; 3] = [
    0x14a9_98f9_d52f_f103,
    0xa18d_549c_0f28_6b6e,
    0x00e1_ef8d_676c_1d70,
];

/// The port's state dict of each detector: how many tensors and how many values, counted from its
/// `blazeface.pth` and `blazefaceback.pth`.
fn port_counts(variant: Variant) -> [usize; 2] {
    match variant {
        Variant::Front => [74, 101_390],
        Variant::Back => [138, 136_240],
    }
}

/// A drawn detector writes the port's tensors, by their names, shapes and counts, and reads them
/// back as the same model.
#[test]
fn a_drawn_detector_writes_the_ports_tensors_and_reads_them_back() {
    for variant in Variant::ALL {
        let model = BlazeFace::init(variant, &mut Rng::new(1)).unwrap();
        let bytes = model.to_safetensors().unwrap();
        let file = tensors(&bytes);
        let [count, values] = port_counts(variant);
        assert_eq!(file.len(), count, "{variant:?}");
        assert_eq!(
            file.values().map(|(_, v)| v.len()).sum::<usize>(),
            values,
            "{variant:?}"
        );
        let (first, second, width) = match variant {
            Variant::Front => ("backbone1", "backbone2.4", 88),
            Variant::Back => ("backbone", "final", 96),
        };
        assert_eq!(file[&format!("{first}.0.weight")].0, [24, 3, 5, 5]);
        assert_eq!(file[&format!("{first}.2.convs.0.weight")].0, [24, 1, 3, 3]);
        assert_eq!(file[&format!("{second}.convs.1.weight")].0, [96, 96, 1, 1]);
        assert_eq!(file["classifier_8.weight"].0, [2, width, 1, 1]);
        assert_eq!(file["classifier_16.weight"].0, [6, 96, 1, 1]);
        assert_eq!(file["regressor_8.weight"].0, [32, width, 1, 1]);
        assert_eq!(file["regressor_16.bias"].0, [96]);
        if variant == Variant::Front {
            // Widening blocks: 24 to 28 at index 3, and the stride at index 4.
            assert_eq!(file["backbone1.3.convs.1.weight"].0, [28, 24, 1, 1]);
            assert_eq!(file["backbone1.4.convs.0.weight"].0, [28, 1, 3, 3]);
        } else {
            assert_eq!(file["backbone.32.convs.1.weight"].0, [96, 96, 1, 1]);
            assert!(!file.contains_key("backbone.33.convs.0.weight"));
        }
        // Only the back model's last block, the port's `FinalBlazeBlock`, adds no residual.
        let residual: Vec<bool> = model
            .backbone
            .iter()
            .chain(&model.deep)
            .filter_map(|l| match l {
                Layer::Block(b) => Some(b.residual),
                _ => None,
            })
            .collect();
        let plain = residual.iter().filter(|&&r| !r).count();
        assert_eq!(plain, usize::from(variant == Variant::Back), "{variant:?}");
        assert!(variant == Variant::Front || !residual[residual.len() - 1]);

        let again = BlazeFace::from_safetensors(variant, &bytes).unwrap();
        assert!(tensors(&again.to_safetensors().unwrap()) == file);
    }
}

/// Every value of the drawn tensors redrawn, the biases and slopes too, so that each channel and
/// tap counts.
fn redrawn(file: &BTreeMap<String, (Vec<usize>, Vec<f32>)>, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let file = file
        .iter()
        .map(|(name, (shape, _))| {
            let n: usize = shape.iter().product();
            let fan_in = if shape.len() == 4 {
                shape[1..].iter().product::<usize>()
            } else {
                1
            };
            let bound = 1.0 / (fan_in as f64).sqrt();
            let t = rng.uniform_tensor(&[n], -bound, bound).unwrap();
            (name.clone(), (shape.clone(), t.to_f32().unwrap()))
        })
        .collect();
    serialize(&file)
}

/// `[N, anchors x values, h, w]` laid out on the host as `[N, h x w x anchors, values]`.
fn channels_last(t: &Tensor, values: usize) -> Vec<f32> {
    let [n, c, h, w] = t.shape()[..] else {
        panic!("{:?}", t.shape())
    };
    let v = t.to_f32().unwrap();
    let anchors = c / values;
    let mut out = Vec::with_capacity(v.len());
    for b in 0..n {
        for i in 0..h {
            for j in 0..w {
                for a in 0..anchors {
                    for k in 0..values {
                        out.push(v[((b * c + a * values + k) * h + i) * w + j]);
                    }
                }
            }
        }
    }
    out
}

/// The regressions and scores are each map's head laid out channels last, the first map's
/// anchors before the second's, bit for bit; at a size that is not square, with as many anchors
/// as its cells hold.
#[test]
fn the_outputs_are_the_heads_laid_out_channels_last() {
    for variant in Variant::ALL {
        let drawn = BlazeFace::init(variant, &mut Rng::new(2)).unwrap();
        let file = tensors(&drawn.to_safetensors().unwrap());
        let model = BlazeFace::from_safetensors(variant, &redrawn(&file, 3)).unwrap();
        let s = variant.size();
        for shape in [[2, 3, s, s], [1, 3, 96, 160]] {
            let x = Rng::new(4).uniform_tensor(&shape, 0.0, 1.0).unwrap();
            let [regression, scores] = model.forward(&x).unwrap();
            // The second map at half the first's size, the first at an eighth or a sixteenth.
            let scale = if variant == Variant::Front { 8 } else { 16 };
            let cells = |k: usize| (shape[2] / (scale << k)) * (shape[3] / (scale << k));
            let anchors = cells(0) * ANCHORS[0] + cells(1) * ANCHORS[1];
            if shape[2] == s {
                assert_eq!(anchors, 896, "{variant:?}");
            }
            assert_eq!(regression.shape(), [shape[0], anchors, COORDS]);
            assert_eq!(scores.shape(), [shape[0], anchors, 1]);

            let first = run(&model.backbone, &x).unwrap();
            let second = run(&model.deep, &first).unwrap();
            for (got, heads, values) in [
                (&regression, &model.regressors, COORDS),
                (&scores, &model.classifiers, 1),
            ] {
                let parts: Vec<Vec<f32>> = heads
                    .iter()
                    .zip([&first, &second])
                    .map(|(head, map)| channels_last(&head.forward(map).unwrap(), values))
                    .collect();
                let got = got.to_f32().unwrap();
                let rows = |p: &Vec<f32>| p.len() / shape[0];
                let mut want = Vec::new();
                for b in 0..shape[0] {
                    for p in &parts {
                        want.extend_from_slice(&p[b * rows(p)..(b + 1) * rows(p)]);
                    }
                }
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert!(bits(&got) == bits(&want), "{variant:?} {shape:?}");
            }
        }
    }
}

/// Inputs the network has no answer for are refused: not three channels, or a side that is not a
/// multiple of 16 (front) or 32 (back). There a layer of stride 2 meets an odd side, where a
/// block's halving leaves its residual a row short, or where TFLite's SAME padding and the port's
/// fixed padding part ways: at 48 x 48 the back model's last block meets a 3 x 3 map, which SAME
/// pads one each side and the port two after, the same 2 x 2 map out with other values.
#[test]
fn the_detector_refuses_what_it_cannot_run() {
    let refused = [
        (
            Variant::Front,
            16,
            vec![
                vec![1, 3, 120, 128],
                vec![1, 3, 128, 136],
                vec![1, 1, 128, 128],
                vec![3, 128, 128],
            ],
        ),
        (
            Variant::Back,
            32,
            vec![vec![1, 3, 48, 48], vec![1, 3, 64, 48], vec![1, 3, 256, 240]],
        ),
    ];
    for (variant, multiple, shapes) in refused {
        let model = BlazeFace::init(variant, &mut Rng::new(5)).unwrap();
        for shape in shapes {
            let x = Tensor::zeros(&shape, DType::F32).unwrap();
            let e = model.forward(&x).unwrap_err().0;
            let want = format!("multiples of {multiple}");
            assert!(e.contains(&want), "{variant:?} {shape:?}: {e}");
        }
        let x = Tensor::zeros(&[1, 3, multiple, 3 * multiple], DType::F32).unwrap();
        assert!(model.forward(&x).is_ok(), "{variant:?}");
    }
    let model = BlazeFace::init(Variant::Front, &mut Rng::new(5)).unwrap();
    // The layers are the gateway's: a stack runs without the model.
    assert!(matches!(model.backbone[0], Layer::Conv(_)));
}

/// Loading is strict: a missing tensor, one the model has no place for and one of another shape
/// are refused, each named; one variant's file is not the other's.
#[test]
fn loading_is_strict() {
    let all = tensors(
        &BlazeFace::init(Variant::Front, &mut Rng::new(6))
            .unwrap()
            .to_safetensors()
            .unwrap(),
    );
    let load = |t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>| {
        BlazeFace::from_safetensors(Variant::Front, &serialize(t))
    };
    assert!(load(&all).is_ok());

    let mut missing = all.clone();
    missing.remove("backbone2.0.convs.0.bias");
    let e = load(&missing).unwrap_err().0;
    assert!(e.contains("backbone2.0.convs.0.bias"), "{e}");

    let mut extra = all.clone();
    extra.insert("backbone1.2.act.weight".into(), (vec![24], vec![0.25; 24]));
    let e = load(&extra).unwrap_err().0;
    assert!(e.contains("backbone1.2.act.weight"), "{e}");

    let mut reshaped = all.clone();
    reshaped.insert(
        "backbone1.4.convs.0.weight".into(),
        (vec![28, 1, 5, 5], vec![0.0; 28 * 25]),
    );
    let e = load(&reshaped).unwrap_err().0;
    assert!(e.contains("backbone1.4.convs.0.weight"), "{e}");

    assert!(BlazeFace::from_safetensors(Variant::Back, &serialize(&all)).is_err());
}

/// A drawn mesh writes the port's tensors, by their names, shapes and counts (113 tensors and
/// 604,685 values in its `blazeface_landmark.pth`), and reads them back as the same model.
#[test]
fn a_drawn_mesh_writes_the_ports_tensors_and_reads_them_back() {
    let model = FaceMesh::init(&mut Rng::new(11)).unwrap();
    let bytes = model.to_safetensors().unwrap();
    let file = tensors(&bytes);
    assert_eq!(file.len(), 113);
    assert_eq!(file.values().map(|(_, v)| v.len()).sum::<usize>(), 604_685);
    for (name, shape) in [
        ("backbone1.0.weight", &[16, 3, 3, 3][..]),
        ("backbone1.1.weight", &[16]),
        ("backbone1.4.convs.1.weight", &[32, 16, 1, 1]),
        ("backbone1.4.act.weight", &[32]),
        ("backbone1.15.convs.0.weight", &[128, 1, 3, 3]),
        ("backbone2a.0.convs.0.weight", &[128, 1, 3, 3]),
        ("backbone2a.3.weight", &[32, 128, 1, 1]),
        ("backbone2a.4.weight", &[32]),
        ("backbone2a.6.weight", &[3 * POINTS, 32, 3, 3]),
        ("backbone2b.1.weight", &[32, 128, 1, 1]),
        ("backbone2b.4.weight", &[1, 32, 3, 3]),
        ("backbone2b.4.bias", &[1]),
    ] {
        assert_eq!(file[name].0, shape, "{name}");
    }
    assert!(!file.contains_key("backbone1.16.convs.0.weight"));
    assert!(!file.contains_key("backbone2b.5.weight"));
    // PReLU's slopes start at torch's 0.25.
    assert!(file["backbone2b.2.weight"].1.iter().all(|&v| v == 0.25));

    let again = FaceMesh::from_safetensors(&bytes).unwrap();
    assert!(tensors(&again.to_safetensors().unwrap()) == file);
}

/// The points are the first branch's 1404 values in order, three to a point, and the score the
/// second's one, bit for bit, at a batch of two; any size but 192 x 192, or other than three
/// channels, is refused.
#[test]
fn the_mesh_gives_its_branches_values_at_192_alone() {
    let drawn = FaceMesh::init(&mut Rng::new(12)).unwrap();
    let model =
        FaceMesh::from_safetensors(&redrawn(&tensors(&drawn.to_safetensors().unwrap()), 13))
            .unwrap();
    let x = Rng::new(14)
        .uniform_tensor(&[2, 3, SIZE, SIZE], 0.0, 1.0)
        .unwrap();
    let [points, score] = model.forward(&x).unwrap();
    assert_eq!(points.shape(), [2, POINTS, 3]);
    assert_eq!(score.shape(), [2, 1]);
    let map = run(&model.backbone, &x).unwrap();
    assert_eq!(map.shape(), [2, 128, 6, 6]);
    let branch = |layers: &[Layer], width: usize| {
        let t = run(layers, &map).unwrap();
        assert_eq!(t.shape(), [2, width, 1, 1]);
        t.to_f32().unwrap()
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert!(bits(&points.to_f32().unwrap()) == bits(&branch(&model.points, 3 * POINTS)));
    assert!(bits(&score.to_f32().unwrap()) == bits(&branch(&model.score, 1)));

    for shape in [
        vec![1, 3, 256, 256],
        vec![1, 3, 192, 191],
        vec![1, 1, 192, 192],
        vec![3, 192, 192],
    ] {
        let x = Tensor::zeros(&shape, DType::F32).unwrap();
        let e = model.forward(&x).unwrap_err().0;
        assert!(e.contains("[N, 3, 192, 192]"), "{shape:?}: {e}");
    }
}

/// The mesh loads as strictly as the detector: a missing slope, a slope where the port has none,
/// and a last convolution of another width are refused, each named.
#[test]
fn the_mesh_loads_strictly() {
    let all = tensors(
        &FaceMesh::init(&mut Rng::new(15))
            .unwrap()
            .to_safetensors()
            .unwrap(),
    );
    let load =
        |t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>| FaceMesh::from_safetensors(&serialize(t));
    assert!(load(&all).is_ok());

    let mut missing = all.clone();
    missing.remove("backbone2a.5.act.weight");
    let e = load(&missing).unwrap_err().0;
    assert!(e.contains("backbone2a.5.act.weight"), "{e}");

    let mut extra = all.clone();
    extra.insert("backbone2b.5.weight".into(), (vec![1], vec![0.25]));
    let e = load(&extra).unwrap_err().0;
    assert!(e.contains("backbone2b.5.weight"), "{e}");

    let mut reshaped = all.clone();
    reshaped.insert(
        "backbone2a.6.weight".into(),
        (vec![1434, 32, 3, 3], vec![0.0; 1434 * 32 * 9]),
    );
    let e = load(&reshaped).unwrap_err().0;
    assert!(e.contains("backbone2a.6.weight"), "{e}");
}

#[cfg(feature = "pytorch")]
mod mediapipe {
    use super::*;
    use dash_core::{
        Artifact, ArtifactMeta, BackendKind, DType as CoreDType, HostTensor, Runtime,
        Tensor as DashTensor, TensorSpec,
    };
    use dash_tract::TractRuntime;
    use std::{env, fs, path::PathBuf};

    /// The images, in the order of the batch `tools/record_face.py` records.
    const IMAGES: [&str; 3] = ["apollo_11_crew", "sally_ride_1984", "mae_jemison"];
    /// The faces the port finds in them, in order.
    const FACES: usize = 5;

    fn fixtures_dir() -> PathBuf {
        env::var("DASH_FIXTURES")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures"))
    }

    fn record_dir() -> PathBuf {
        env::var("DASH_FACE_FIXTURES")
            .map(PathBuf::from)
            .unwrap_or_else(|_| fixtures_dir().join("face"))
    }

    fn weights_dir() -> PathBuf {
        env::var("DASH_MEDIAPIPE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| fixtures_dir().join("mediapipe"))
    }

    fn read(name: &str) -> Vec<u8> {
        let path = record_dir().join(name);
        fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    fn read_f32(name: &str) -> Vec<f32> {
        read(name)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn read_f64(name: &str) -> Vec<f64> {
        read(name)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect()
    }

    /// The port's weights at `<stem>.pth`, read with no model built, under the port's own names.
    fn weights(stem: &str) -> Vec<u8> {
        let path = weights_dir().join(format!("{stem}.pth"));
        dash_models::pytorch::to_safetensors(&path, None, &[]).unwrap_or_else(|e| panic!("{e}"))
    }

    /// `x`, NCHW, images `images` and rows `rows` and columns `cols` of each plane.
    fn crop(
        x: &[f32],
        [_, c, h, w]: [usize; 4],
        images: std::ops::Range<usize>,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
    ) -> Vec<f32> {
        let mut out = Vec::new();
        for plane in x
            .chunks_exact(h * w)
            .skip(images.start * c)
            .take(images.len() * c)
        {
            for r in rows.clone() {
                out.extend_from_slice(&plane[r * w + cols.start..r * w + cols.end]);
            }
        }
        out
    }

    type Case = (String, Vec<f32>, [usize; 4]);
    /// A model's forward pass, its two outputs.
    type Answer = Box<dyn Fn(&Tensor) -> [Tensor; 2]>;

    /// A model as the record names it: the port's weight file's stem, its two outputs, the cases
    /// recorded, which of them tract runs (a batch of one at the model's size, its export's input),
    /// and the shapes of its export's outputs.
    struct Subject {
        stem: &'static str,
        outputs: [&'static str; 2],
        cases: Vec<Case>,
        tract: Vec<String>,
        exported: [Vec<usize>; 2],
        answer: Answer,
    }

    fn detector(variant: Variant) -> Subject {
        let stem = match variant {
            Variant::Front => "blazeface",
            Variant::Back => "blazefaceback",
        };
        let s = variant.size();
        let shape = [3, 3, s, s];
        let x = read_f32(&format!("{stem}.images.input.f32"));
        let pm1 = read_f32(&format!("{stem}.images_pm1.input.f32"));
        let mut cases = vec![
            ("images".to_string(), x.clone(), shape),
            ("images_pm1".to_string(), pm1, shape),
        ];
        for (k, name) in IMAGES.iter().enumerate() {
            let one = crop(&x, shape, k..k + 1, 0..s, 0..s);
            cases.push((name.to_string(), one, [1, 3, s, s]));
        }
        let (image, rows, cols) = match variant {
            Variant::Front => (0, 16..112, 0..128),
            Variant::Back => (2, 0..256, 48..208),
        };
        let one = crop(&x, shape, image..image + 1, rows.clone(), cols.clone());
        cases.push(("crop".to_string(), one, [1, 3, rows.len(), cols.len()]));
        let model = BlazeFace::from_safetensors(variant, &weights(stem))
            .expect("weights did not load whole");
        Subject {
            stem,
            outputs: ["regression", "scores"],
            cases,
            tract: IMAGES.map(String::from).to_vec(),
            exported: [vec![1, 896, COORDS], vec![1, 896, 1]],
            answer: Box::new(move |x| model.forward(x).unwrap()),
        }
    }

    fn mesh() -> Subject {
        let stem = "blazeface_landmark";
        let shape = [FACES, 3, SIZE, SIZE];
        let x = read_f32(&format!("{stem}.faces.input.f32"));
        let pm1 = read_f32(&format!("{stem}.faces_pm1.input.f32"));
        let mut cases = vec![
            ("faces".to_string(), x.clone(), shape),
            ("faces_pm1".to_string(), pm1, shape),
        ];
        let singles: Vec<String> = (0..FACES).map(|k| format!("face{k}")).collect();
        for (k, name) in singles.iter().enumerate() {
            let one = crop(&x, shape, k..k + 1, 0..SIZE, 0..SIZE);
            cases.push((name.clone(), one, [1, 3, SIZE, SIZE]));
        }
        let model = FaceMesh::from_safetensors(&weights(stem)).expect("weights did not load whole");
        Subject {
            stem,
            outputs: ["landmarks", "flag"],
            cases,
            tract: singles,
            exported: [vec![1, POINTS, 3], vec![1, 1]],
            answer: Box::new(move |x| model.forward(x).unwrap()),
        }
    }

    fn subjects() -> Vec<Subject> {
        vec![detector(Variant::Front), detector(Variant::Back), mesh()]
    }

    /// The largest difference between two sets of values; a difference that is not finite, a NaN
    /// on either side, fails rather than being passed over by `max`.
    fn max_diff(a: &[f32], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).enumerate().fold(0.0, |m, (i, (&x, &y))| {
            let d = (f64::from(x) - y).abs();
            assert!(d.is_finite(), "value {i}: {x} against {y}");
            m.max(d)
        })
    }

    fn wide(v: &[f32]) -> Vec<f64> {
        v.iter().map(|&x| f64::from(x)).collect()
    }

    impl Subject {
        fn answer(&self, input: &[f32], shape: [usize; 4]) -> [Vec<f32>; 2] {
            (self.answer)(&Tensor::from_f32(input, &shape).unwrap()).map(|t| t.to_f32().unwrap())
        }

        /// Twice the rounding torch's f32 path makes on output `k`: the largest difference between
        /// its f32 and f64 answers, over every value of every case.
        fn bound(&self, k: usize) -> f64 {
            let worst = self
                .cases
                .iter()
                .map(|(case, ..)| {
                    let name = format!("{}.{case}.{}", self.stem, self.outputs[k]);
                    max_diff(
                        &read_f32(&format!("{name}.f32")),
                        &read_f64(&format!("{name}.f64")),
                    )
                })
                .fold(0.0, f64::max);
            2.0 * worst
        }
    }

    #[test]
    #[ignore = "needs the port's weights and tools/record_face.py's record"]
    fn the_ports_weights_give_its_answer() {
        for subject in subjects() {
            let bounds = [0, 1].map(|k| subject.bound(k));
            let mut worst = [0f64; 2];
            for (case, input, shape) in &subject.cases {
                let got = subject.answer(input, *shape);
                for (k, output) in subject.outputs.iter().enumerate() {
                    let name = format!("{}.{case}.{output}", subject.stem);
                    let torch = read_f32(&format!("{name}.f32"));
                    let exact = read_f64(&format!("{name}.f64"));
                    let diff = max_diff(&got[k], &wide(&torch));
                    eprintln!(
                        "{name}: max |model - torch| {diff:.3e}, |model - f64| {:.3e}, |torch - f64| \
                         {:.3e}, bound {:.3e} on {}",
                        max_diff(&got[k], &exact),
                        max_diff(&torch, &exact),
                        bounds[k],
                        dash_mag::describe()
                    );
                    worst[k] = worst[k].max(diff);
                }
            }
            for k in 0..2 {
                let output = subject.outputs[k];
                assert!(
                    worst[k] <= bounds[k],
                    "{} {output}: {:.3e} against {:.3e}",
                    subject.stem,
                    worst[k],
                    bounds[k]
                );
            }
        }
    }

    fn tract_outputs(subject: &Subject, input: &[f32], shape: [usize; 4]) -> [Vec<f32>; 2] {
        let onnx = record_dir().join(format!("{}.onnx", subject.stem));
        let art = Artifact {
            backend: BackendKind::Tract,
            bytes: fs::read(&onnx).unwrap_or_else(|e| panic!("{}: {e}", onnx.display())),
            meta: ArtifactMeta {
                inputs: vec![TensorSpec::new(CoreDType::F32, &shape)],
                outputs: subject
                    .exported
                    .iter()
                    .map(|s| TensorSpec::new(CoreDType::F32, s))
                    .collect(),
                ..Default::default()
            },
        };
        let session = TractRuntime::new().load(&art).unwrap();
        let out = session
            .run(&[DashTensor::Host(HostTensor::from_f32(
                shape.to_vec(),
                input,
            ))])
            .unwrap();
        [0, 1].map(|k| out[k].to_host().unwrap().as_f32().unwrap())
    }

    #[test]
    #[ignore = "needs the port's weights and tools/record_face.py's record"]
    fn tract_on_the_ports_export_gives_the_models_answer() {
        for subject in subjects() {
            let bounds = [0, 1].map(|k| subject.bound(k));
            for (case, input, shape) in &subject.cases {
                if !subject.tract.contains(case) {
                    continue;
                }
                let got = subject.answer(input, *shape);
                let tract = tract_outputs(&subject, input, *shape);
                for (k, output) in subject.outputs.iter().enumerate() {
                    let name = format!("{}.{case}.{output}", subject.stem);
                    let torch = read_f32(&format!("{name}.f32"));
                    let diff = max_diff(&got[k], &wide(&tract[k]));
                    eprintln!(
                        "{name}: max |model - tract| {diff:.3e}, |tract - torch| {:.3e}, bound \
                         {:.3e} on {}",
                        max_diff(&tract[k], &wide(&torch)),
                        bounds[k],
                        dash_mag::describe()
                    );
                    assert!(diff <= bounds[k], "{name}: {diff:.3e}");
                }
            }
        }
    }
}
