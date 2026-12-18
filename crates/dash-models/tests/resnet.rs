//! ResNet-18, ResNet-34 and ResNet-50 over dash-mag's tensor: torchvision's tensors by name and
//! shape, any number of heads, strict loading, training's walks over the parameters and running
//! statistics; and torchvision's published ImageNet checkpoints, read with no model built, give
//! torch's logits, and the logits tract gives on torch's ONNX export.
//!
//! The torchvision tests are ignored by default; they need the four checkpoints, which no Python
//! is needed to fetch —
//!   curl -LO https://download.pytorch.org/models/resnet18-f37072fd.pth
//!   (and resnet34-b627a593.pth, resnet50-0676ba61.pth, resnet50-11ad3fa6.pth)
//! — at `DASH_TORCHVISION` (default: torch hub's cache, `~/.cache/torch/hub/checkpoints/`),
//! torch's answers and exports from `tools/record_resnet.py` at `DASH_RESNET_FIXTURES` (default
//! `resnet/` in `DASH_FIXTURES`, itself by default the repository's `fixtures/`), and the
//! `pytorch` feature:
//!   cargo test --release -p dash-models --features pytorch --test resnet -- --include-ignored
//!
//! The model runs on the device the build has: Flex, or with `--features dash-mag/cuda` (and
//! `CUBECL_CUDA_TF32=0`) that card, or MLX on macOS. Every logit is held to torch's and to
//! tract's within 3e-5 on Flex, from the figures of two CPUs, and within 1e-4 on any other
//! device, MobileNetV3-Small's bound there (`bound` below says how they were set).

use std::collections::BTreeMap;

use dash_core::{ModelSpec, OutputSpec};
use dash_mag::random::Rng;
use dash_mag::{DType, Tensor};
use dash_models::resnet::{Depth, Piece, ResNet, ResNetPiece};
use dash_models::{ARCHITECTURES, Model};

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

/// torchvision's state dict of each variant, less `fc` and the `num_batches_tracked` counters:
/// how many tensors, how many values, how many of them parameters (tensors and values), and how
/// many batch norms. Counted from torchvision 0.28's `resnet18()`, `resnet34()` and `resnet50()`.
fn torchvision_counts(depth: Depth) -> [usize; 5] {
    match depth {
        Depth::R18 => [100, 11_186_112, 60, 11_176_512, 20],
        Depth::R34 => [180, 21_301_696, 108, 21_284_672, 36],
        Depth::R50 => [265, 23_561_152, 159, 23_508_032, 53],
    }
}

/// A drawn model writes torchvision's tensors, by their names and counts, with `heads.N` for `fc`,
/// and reads them back as the same model.
#[test]
fn a_drawn_model_writes_torchvisions_tensors_and_reads_them_back() {
    let heads = [3, 2];
    for depth in Depth::ALL {
        let model = ResNet::init(depth, &heads, &mut Rng::new(1)).unwrap();
        let bytes = model.to_safetensors().unwrap();
        let file = tensors(&bytes);
        let backbone: BTreeMap<_, _> = file
            .iter()
            .filter(|(name, _)| !name.starts_with("heads."))
            .collect();
        let params = model.parameters();
        let backbone_params: Vec<_> = params
            .iter()
            .filter(|(name, _)| !name.starts_with("heads."))
            .collect();
        let [count, values, param_count, param_values, norms] = torchvision_counts(depth);
        assert_eq!(backbone.len(), count, "{depth:?}");
        assert_eq!(
            backbone.values().map(|(_, v)| v.len()).sum::<usize>(),
            values,
            "{depth:?}"
        );
        assert_eq!(backbone_params.len(), param_count, "{depth:?}");
        assert_eq!(
            backbone_params.iter().map(|(_, t)| t.size()).sum::<usize>(),
            param_values,
            "{depth:?}"
        );
        assert_eq!(model.running().len(), norms, "{depth:?}");
        let width = depth.features();
        assert_eq!(file["heads.0.weight"].0, [3, width]);
        assert_eq!(file["heads.1.weight"].0, [2, width]);
        assert_eq!(file["heads.1.bias"].0, [2]);
        assert_eq!(file["conv1.weight"].0, [64, 3, 7, 7]);
        assert!(file.contains_key("layer4.0.downsample.1.running_var"));
        assert_eq!(
            file.contains_key("layer1.0.downsample.0.weight"),
            depth == Depth::R50,
            "only a bottleneck widens in the first stage"
        );
        if depth == Depth::R50 {
            // The stride on the 3x3 convolution: torchvision's v1.5.
            assert_eq!(file["layer2.0.conv1.weight"].0, [128, 256, 1, 1]);
            assert_eq!(file["layer2.0.conv2.weight"].0, [128, 128, 3, 3]);
            assert_eq!(file["layer2.0.conv3.weight"].0, [512, 128, 1, 1]);
            let stride = |b: &dash_models::resnet::Block, j: usize| b.layers[j].options.stride;
            assert_eq!(stride(&model.stages[1][0], 0), [1, 1]);
            assert_eq!(stride(&model.stages[1][0], 1), [2, 2]);
        }

        let again = ResNet::from_safetensors(depth, &heads, &bytes).unwrap();
        assert!(tensors(&again.to_safetensors().unwrap()) == file);
    }
}

/// Heads of any number and width on the pooled feature, a batch of two at a size that is neither
/// square nor a multiple of 32, through the `Model` a spec chooses.
#[test]
fn every_head_reads_the_pooled_feature() {
    for depth in Depth::ALL {
        let spec = ModelSpec {
            arch: depth.arch().to_string(),
            outputs: vec![
                OutputSpec::class("a", &["x", "y", "z"]),
                OutputSpec::class("b", &["p", "q"]),
                OutputSpec::class("c", &["only"]),
            ],
            undefined_when: Vec::new(),
        };
        assert!(ARCHITECTURES.contains(&depth.arch()));
        assert_eq!(Depth::from_arch(depth.arch()), Some(depth));
        let model = Model::init(&spec, &mut Rng::new(2)).unwrap();
        let Model::ResNet(resnet) = &model else {
            panic!("{depth:?} is not a ResNet")
        };
        let x = Rng::new(3)
            .uniform_tensor(&[2, 3, 70, 45], -2.0, 2.0)
            .unwrap();
        let features = resnet.features(&x).unwrap();
        assert_eq!(features.shape(), [2, depth.features()]);
        let out = model.forward(&x).unwrap();
        let shapes: Vec<Vec<usize>> = out.iter().map(Tensor::shape).collect();
        assert_eq!(shapes, [vec![2, 3], vec![2, 2], vec![2, 1]], "{depth:?}");
        // Each head is `features W + b`, written out on the host.
        let f = features.to_f32().unwrap();
        for (head, got) in resnet.heads.iter().zip(&out) {
            let w = head.weight_t.to_f32().unwrap();
            let b = head.bias.to_f32().unwrap();
            let n = b.len();
            let got = got.to_f32().unwrap();
            for row in 0..2 {
                for o in 0..n {
                    let want: f64 = f64::from(b[o])
                        + (0..depth.features())
                            .map(|i| {
                                f64::from(f[row * depth.features() + i]) * f64::from(w[i * n + o])
                            })
                            .sum::<f64>();
                    let g = f64::from(got[row * n + o]);
                    assert!((g - want).abs() < 1e-4 * (1.0 + want.abs()), "{g} {want}");
                }
            }
        }
        assert!(
            model
                .forward(&Tensor::zeros(&[1, 1, 64, 64], DType::F32).unwrap())
                .is_err()
        );
    }
    let mut spec = ModelSpec {
        arch: "resnet101".to_string(),
        outputs: vec![OutputSpec::class("a", &["x", "y"])],
        undefined_when: Vec::new(),
    };
    let e = Model::init(&spec, &mut Rng::new(2)).unwrap_err().0;
    assert!(e.contains("resnet101"), "{e}");
    spec.arch = "resnet18".to_string();
    assert!(Model::init(&spec, &mut Rng::new(2)).is_ok());
}

/// The stem, each block in order and the heads, run one after another as the parts of a chain
/// would run them, give the whole model's logits bit for bit, for every depth: they are the same
/// operations in the same order.
#[test]
fn the_pieces_in_order_are_the_model() {
    for depth in Depth::ALL {
        let model = ResNet::init(depth, &[3, 2], &mut Rng::new(5)).unwrap();
        let x = Rng::new(6)
            .uniform_tensor(&[2, 3, 70, 45], -2.0, 2.0)
            .unwrap();
        let mut y = model.forward_stem(&x).unwrap();
        assert_eq!(y.shape(), [2, 64, 18, 12], "{depth:?}");
        for block in model.stages.iter().flatten() {
            y = block.forward(&y).unwrap();
        }
        let pieces = model.forward_heads(&y).unwrap();
        let whole = model.forward(&x).unwrap();
        assert_eq!(pieces.len(), whole.len());
        for (p, w) in pieces.iter().zip(&whole) {
            assert_eq!(p.shape(), w.shape(), "{depth:?}");
            let (p, w) = (p.to_f32().unwrap(), w.to_f32().unwrap());
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&p), bits(&w), "{depth:?}");
        }
        assert!(
            model
                .forward_stem(&Tensor::zeros(&[1, 1, 64, 64], DType::F32).unwrap())
                .is_err()
        );
        // The heads refuse what no last block gives: another rank, or another width. The refusal
        // is the heads' own, not a head's further down: a model with no heads, which would
        // otherwise give an empty list for any input, refuses the same.
        let c = depth.features();
        let headless = ResNet::init(depth, &[], &mut Rng::new(5)).unwrap();
        for shape in [
            vec![c],
            vec![2, c],
            vec![2, c, 3],
            vec![2, c, 2, 2, 1],
            vec![2, 64, 3, 3],
        ] {
            let y = Tensor::zeros(&shape, DType::F32).unwrap();
            for m in [&model, &headless] {
                let e = m.forward_heads(&y).unwrap_err().0;
                assert!(
                    e.contains("the heads take the last block's"),
                    "{depth:?} {shape:?}: {e}"
                );
            }
        }
        // And a model with no heads gives no logits for what a last block gives.
        let y = Tensor::zeros(&[2, c, 3, 3], DType::F32).unwrap();
        assert!(headless.forward_heads(&y).unwrap().is_empty());
    }
}

/// Each piece, written as a file of its own and read back from it alone, run in the order of
/// `Depth::pieces`, gives the whole model's logits bit for bit, for every depth; the pieces' files
/// hold every tensor of the model's file once between them, each piece only its own.
#[test]
fn each_piece_from_its_own_file_and_in_order_the_pieces_are_the_model() {
    let heads = [3, 2];
    for depth in Depth::ALL {
        let model = ResNet::init(depth, &heads, &mut Rng::new(5)).unwrap();
        let pieces = depth.pieces();
        let blocks: usize = depth.blocks().iter().sum();
        assert_eq!(pieces.len(), blocks + 2, "{depth:?}");
        assert_eq!(pieces[0], Piece::Stem);
        assert_eq!(pieces[pieces.len() - 1], Piece::Heads);
        let x = Rng::new(6)
            .uniform_tensor(&[2, 3, 70, 45], -2.0, 2.0)
            .unwrap();
        let mut y = vec![x.clone()];
        let mut held = BTreeMap::new();
        for &piece in &pieces {
            let bytes = model.piece(piece).unwrap().to_safetensors().unwrap();
            for (name, t) in tensors(&bytes) {
                assert_eq!(Piece::of_tensor(&name), Some(piece), "{depth:?} {name}");
                assert!(held.insert(name.clone(), t).is_none(), "{name} twice");
            }
            let read = ResNetPiece::from_safetensors(depth, &heads, &bytes).unwrap();
            assert_eq!(read.piece(), piece);
            let [input] = y.as_slice() else {
                panic!(
                    "{depth:?}: a piece before the heads gave {} tensors",
                    y.len()
                );
            };
            y = read.forward(input).unwrap();
        }
        assert_eq!(held, tensors(&model.to_safetensors().unwrap()), "{depth:?}");
        let whole = model.forward(&x).unwrap();
        assert_eq!(y.len(), whole.len());
        let bits = |t: &Tensor| {
            let v = t.to_f32().unwrap();
            (t.shape(), v.iter().map(|f| f.to_bits()).collect::<Vec<_>>())
        };
        for (p, w) in y.iter().zip(&whole) {
            assert_eq!(bits(p), bits(w), "{depth:?}");
        }
    }
}

/// A piece's file is read as strictly as the model's: tensors of two pieces, or of none, a missing
/// tensor, a block the depth does not have and a block of another depth's shapes are refused; a
/// name is a piece's only as torch's file spells it.
#[test]
fn a_piece_is_read_strictly() {
    let heads = [4];
    let model = ResNet::init(Depth::R18, &heads, &mut Rng::new(4)).unwrap();
    let file = |piece| tensors(&model.piece(piece).unwrap().to_safetensors().unwrap());
    let read = |t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>, depth, heads: &[usize]| {
        ResNetPiece::from_safetensors(depth, heads, &serialize(t)).map(|p| p.piece())
    };
    let block = Piece::Block { stage: 1, index: 0 };
    assert_eq!(read(&file(block), Depth::R18, &heads).unwrap(), block);

    let mut two = file(Piece::Stem);
    two.extend(file(block));
    let e = read(&two, Depth::R18, &heads).unwrap_err().0;
    assert!(e.contains("not of one piece"), "{e}");
    let e = read(&BTreeMap::new(), Depth::R18, &heads).unwrap_err().0;
    assert!(e.contains("holds no tensor"), "{e}");
    let mut stray = file(Piece::Heads);
    stray.insert("fc.weight".into(), (vec![4, 512], vec![0.0; 4 * 512]));
    assert!(read(&stray, Depth::R18, &heads).is_err());

    let mut missing = file(block);
    missing.remove("layer2.0.downsample.1.running_var");
    let e = read(&missing, Depth::R18, &heads).unwrap_err().0;
    assert!(e.contains("layer2.0.downsample.1.running_var"), "{e}");
    let mut counters = file(Piece::Stem);
    counters.insert("bn1.num_batches_tracked".into(), (vec![], vec![0.0]));
    assert_eq!(read(&counters, Depth::R18, &heads).unwrap(), Piece::Stem);
    // Another piece's counter makes the file two pieces': the counter tells its piece as every
    // name does.
    let mut other = file(Piece::Heads);
    other.insert("bn1.num_batches_tracked".into(), (vec![], vec![0.0]));
    let e = read(&other, Depth::R18, &heads).unwrap_err().0;
    assert!(e.contains("not of one piece"), "{e}");

    // ResNet-34's third block of the first stage, which ResNet-18 has not; ResNet-18's block read
    // as ResNet-50's, a bottleneck; more heads than the file has.
    let r34 = ResNet::init(Depth::R34, &heads, &mut Rng::new(4)).unwrap();
    let third = Piece::Block { stage: 0, index: 2 };
    let bytes = r34.piece(third).unwrap().to_safetensors().unwrap();
    let e = ResNetPiece::from_safetensors(Depth::R18, &heads, &bytes)
        .unwrap_err()
        .0;
    assert!(e.contains("no block 2 in stage 0"), "{e}");
    assert!(model.piece(third).is_err());
    assert!(model.piece(Piece::Block { stage: 4, index: 0 }).is_err());
    assert!(read(&file(block), Depth::R50, &heads).is_err());
    let e = read(&file(Piece::Heads), Depth::R18, &[4, 4])
        .unwrap_err()
        .0;
    assert!(e.contains("heads.1.weight"), "{e}");

    for (name, piece) in [
        ("conv1.weight", Some(Piece::Stem)),
        ("bn1.running_mean", Some(Piece::Stem)),
        (
            "layer4.1.bn2.bias",
            Some(Piece::Block { stage: 3, index: 1 }),
        ),
        ("heads.0.bias", Some(Piece::Heads)),
        ("layer0.0.conv1.weight", None),
        ("layer1.conv1.weight", None),
        ("fc.weight", None),
    ] {
        assert_eq!(Piece::of_tensor(name), piece, "{name}");
    }
    assert_eq!(Piece::Block { stage: 3, index: 1 }.name(), "layer4.1");
}

/// Loading is strict: a missing tensor, one the model has no place for (a downsample where the
/// block has none) and one of another shape are refused, each named; torch's
/// `num_batches_tracked` counters are not taken and not refused.
#[test]
fn loading_is_strict() {
    let heads = [4];
    let all = tensors(
        &ResNet::init(Depth::R18, &heads, &mut Rng::new(4))
            .unwrap()
            .to_safetensors()
            .unwrap(),
    );
    let load = |t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>| {
        ResNet::from_safetensors(Depth::R18, &heads, &serialize(t))
    };
    assert!(load(&all).is_ok());

    let mut missing = all.clone();
    missing.remove("layer3.0.downsample.1.running_var");
    let e = load(&missing).unwrap_err().0;
    assert!(e.contains("layer3.0.downsample.1.running_var"), "{e}");

    let mut extra = all.clone();
    extra.insert(
        "layer1.0.downsample.0.weight".into(),
        (vec![64, 64, 1, 1], vec![0.0; 64 * 64]),
    );
    let e = load(&extra).unwrap_err().0;
    assert!(e.contains("layer1.0.downsample.0.weight"), "{e}");

    let mut reshaped = all.clone();
    reshaped.insert(
        "layer2.1.conv2.weight".into(),
        (vec![128, 128, 1, 1], vec![0.0; 128 * 128]),
    );
    let e = load(&reshaped).unwrap_err().0;
    assert!(e.contains("layer2.1.conv2.weight"), "{e}");

    let mut counters = all.clone();
    counters.insert("bn1.num_batches_tracked".into(), (vec![], vec![0.0]));
    assert!(load(&counters).is_ok());

    // Another depth's file, and more heads than the file has.
    assert!(ResNet::from_safetensors(Depth::R34, &heads, &serialize(&all)).is_err());
    let e = ResNet::from_safetensors(Depth::R18, &[4, 4], &serialize(&all))
        .unwrap_err()
        .0;
    assert!(e.contains("heads.1.weight"), "{e}");
}

/// The fingerprint of every initial tensor of ResNet-18 from seed 42, recorded on Flex, and the
/// same on every side: each value is drawn and rounded on the host.
#[test]
fn a_seed_gives_the_same_initial_weights_on_every_side() {
    let model = ResNet::init(Depth::R18, &[3, 2], &mut Rng::new(42)).unwrap();
    let mut named: Vec<(String, Vec<f32>)> = model
        .parameters()
        .into_iter()
        .map(|(n, t)| (n, t.to_f32().unwrap()))
        .collect();
    for (k, r) in model.running().iter().enumerate() {
        named.push((format!("running.{k}.mean"), r.mean.to_f32().unwrap()));
        named.push((format!("running.{k}.var"), r.var.to_f32().unwrap()));
    }
    let weights = fingerprint(named.iter().map(|(n, v)| (n.as_str(), v.as_slice())));
    println!("weights {weights:#018x} on {}", dash_mag::describe());
    assert_eq!(weights, RESNET18_SEED_42);
}

/// Recorded on Flex (x86-64), 2026-12-03.
const RESNET18_SEED_42: u64 = 0xc637_47fe_5339_741d;

/// In training batch norm runs on the batch's statistics: the stem's new running statistics move
/// from the drawn ones by torch's rule with a momentum of 0.1, the others come back in the model's
/// order, the model keeps its own until they are put back, and the gradient reaches every
/// parameter through the max pooling and the residual sums.
#[test]
fn training_runs_on_the_batch_and_differentiates() {
    let heads = [3, 2];
    let mut model = ResNet::init(Depth::R18, &heads, &mut Rng::new(8)).unwrap();
    let x = Rng::new(9)
        .uniform_tensor(&[2, 3, 64, 48], -1.0, 1.0)
        .unwrap();
    let before = model.forward(&x).unwrap();
    let out = model.forward_train(&x).unwrap();
    let running = model.running();
    assert_eq!(out.running.len(), running.len());
    for (a, b) in out.running.iter().zip(&running) {
        assert_eq!(a.mean.shape(), b.mean.shape());
    }
    // The stem's batch statistics, recomputed on the host from its convolution.
    let y = dash_mag::ops::conv2d(&x, &model.stem.weight, None, model.stem.options).unwrap();
    let [n, c, h, w] = y.shape()[..] else {
        panic!()
    };
    let y = y.to_f32().unwrap();
    let m = (n * h * w) as f64;
    for ch in 0..c {
        let v: Vec<f64> = (0..n)
            .flat_map(|i| {
                let start = (i * c + ch) * h * w;
                y[start..start + h * w].iter().map(|&v| f64::from(v))
            })
            .collect();
        let mean = v.iter().sum::<f64>() / m;
        let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (m - 1.0);
        let got_mean = f64::from(out.running[0].mean.to_f32().unwrap()[ch]);
        let got_var = f64::from(out.running[0].var.to_f32().unwrap()[ch]);
        assert!((got_mean - 0.1 * mean).abs() < 1e-5, "{got_mean} {mean}");
        assert!(
            (got_var - (0.9 + 0.1 * var)).abs() < 1e-5,
            "{got_var} {var}"
        );
    }
    let after = model.forward(&x).unwrap();
    for (a, b) in before.iter().zip(&after) {
        assert!(a.to_f32().unwrap() == b.to_f32().unwrap());
    }
    model.set_running(&out.running).unwrap();
    assert!(model.forward(&x).unwrap()[0].to_f32().unwrap() != before[0].to_f32().unwrap());

    let params = model.parameters();
    let primals: Vec<Tensor> = params.iter().map(|(_, t)| t.clone()).collect();
    let cotangents: Vec<Option<Tensor>> = out
        .logits
        .iter()
        .map(|t| Some(Tensor::ones(&t.shape(), DType::F32).unwrap()))
        .collect();
    let f = |p: &[Tensor]| -> dash_mag::Result<Vec<Tensor>> {
        Ok(model.with_parameters(p)?.forward_train(&x)?.logits)
    };
    let (_, grads) = dash_mag::vjp(f, &primals, &cotangents).unwrap();
    assert_eq!(grads.len(), params.len());
    let mut zero = Vec::new();
    for ((name, p), g) in params.iter().zip(&grads) {
        assert_eq!(g.shape(), p.shape(), "{name}");
        let g = g.to_f32().unwrap();
        assert!(g.iter().all(|v| v.is_finite()), "{name}");
        if g.iter().all(|&v| v == 0.0) {
            zero.push(name.clone());
        }
    }
    assert!(zero.is_empty(), "no gradient reaches {zero:?}");
}

/// Training's running statistics come back in the order of `running`, a block's `downsample`
/// after its main path, and are put back by name: in a block that strides, `bn1`, `bn2` and
/// `downsample.1` have one shape, so only their values tell them apart. With
/// `layer2.0.downsample.0`'s weight zeroed, that batch norm sees zeros and nothing else does: its
/// new running mean is 0 and its variance 0.9 (from the drawn 0 and 1, at a momentum of 0.1).
#[test]
fn a_blocks_downsample_statistics_come_after_its_main_path() {
    let model = ResNet::init(Depth::R18, &[3], &mut Rng::new(10)).unwrap();
    let params = model.parameters();
    let zeroed = "layer2.0.downsample.0.weight";
    let values: Vec<Tensor> = params
        .iter()
        .map(|(name, t)| {
            if name == zeroed {
                Tensor::zeros(&t.shape(), DType::F32).unwrap()
            } else {
                t.clone()
            }
        })
        .collect();
    assert!(params.iter().any(|(name, _)| name == zeroed));
    let mut model = model.with_parameters(&values).unwrap();

    // The batch norms in the order of `parameters`: each has a weight of rank 1.
    let norms: Vec<&str> = params
        .iter()
        .filter(|(name, t)| name.ends_with(".weight") && t.rank() == 1)
        .map(|(name, _)| name.trim_end_matches(".weight"))
        .collect();
    assert_eq!(norms.len(), model.running().len());
    let at = |path: &str| norms.iter().position(|&n| n == path).unwrap();
    let (downsample, bn1) = (at("layer2.0.downsample.1"), at("layer2.0.bn1"));

    let x = Rng::new(11)
        .uniform_tensor(&[2, 3, 64, 48], -1.0, 1.0)
        .unwrap();
    let out = model.forward_train(&x).unwrap();
    let saw_zeros = |mean: &[f32], var: &[f32]| {
        mean.iter().all(|&m| m == 0.0) && var.iter().all(|&v| (v - 0.9).abs() < 1e-6)
    };
    let stats = |k: usize| {
        let r = &out.running[k];
        (r.mean.to_f32().unwrap(), r.var.to_f32().unwrap())
    };
    let (mean, var) = stats(downsample);
    assert!(saw_zeros(&mean, &var), "{mean:?} {var:?}");
    let (mean, var) = stats(bn1);
    assert!(
        !saw_zeros(&mean, &var),
        "layer2.0.bn1 took the downsample's statistics"
    );

    // Put back, they are where their names say.
    model.set_running(&out.running).unwrap();
    let file = tensors(&model.to_safetensors().unwrap());
    let named = |path: &str| {
        let get = |what: &str| file[&format!("{path}.{what}")].1.clone();
        (get("running_mean"), get("running_var"))
    };
    let (mean, var) = named("layer2.0.downsample.1");
    assert!(saw_zeros(&mean, &var), "{mean:?} {var:?}");
    for path in ["layer2.0.bn1", "layer2.0.bn2"] {
        let (mean, var) = named(path);
        assert!(
            !saw_zeros(&mean, &var),
            "{path} holds the downsample's statistics"
        );
    }
}

#[cfg(feature = "pytorch")]
mod torchvision {
    use super::*;
    use dash_core::{
        Artifact, ArtifactMeta, BackendKind, DType as CoreDType, HostTensor, Runtime,
        Tensor as DashTensor, TensorSpec,
    };
    use dash_tract::TractRuntime;
    use std::{env, fs, path::PathBuf};

    /// Samoyed, in every case and from every checkpoint.
    const REF_CLASS: usize = 258;

    /// A published checkpoint: its file's stem, which ResNet, and at which sizes torch's export is
    /// recorded.
    struct Checkpoint {
        stem: &'static str,
        depth: Depth,
        onnx: &'static [usize],
    }

    const CHECKPOINTS: [Checkpoint; 4] = [
        Checkpoint {
            stem: "resnet18-f37072fd",
            depth: Depth::R18,
            onnx: &[224, 448],
        },
        Checkpoint {
            stem: "resnet34-b627a593",
            depth: Depth::R34,
            onnx: &[224],
        },
        Checkpoint {
            stem: "resnet50-0676ba61",
            depth: Depth::R50,
            onnx: &[224, 448],
        },
        Checkpoint {
            stem: "resnet50-11ad3fa6",
            depth: Depth::R50,
            onnx: &[224],
        },
    ];

    /// Every logit against torch's and against tract's, at most, on Flex: the worst figure of two
    /// CPUs, 2.38e-5 (ResNet-50's first weights on the 197x251 case, on an AMD Ryzen 9 9900X;
    /// 2.10e-5 on an Intel i3-10105F), with a quarter more for a third CPU, whose own order of
    /// sums moves the low bits again: the logits are not the same bits on those two.
    const FLEX: f32 = 3e-5;
    /// On any other device, MobileNetV3-Small's bound there.
    const ELSEWHERE: f32 = 1e-4;

    fn bound() -> f32 {
        if !cfg!(target_os = "macos") && dash_mag::describe().contains("Flex") {
            FLEX
        } else {
            ELSEWHERE
        }
    }

    fn fixtures_dir() -> PathBuf {
        env::var("DASH_FIXTURES")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures"))
    }

    fn record_dir() -> PathBuf {
        env::var("DASH_RESNET_FIXTURES")
            .map(PathBuf::from)
            .unwrap_or_else(|_| fixtures_dir().join("resnet"))
    }

    fn checkpoints_dir() -> PathBuf {
        env::var("DASH_TORCHVISION")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let home = env::var("HOME").expect("HOME unset; set DASH_TORCHVISION");
                PathBuf::from(home).join(".cache/torch/hub/checkpoints")
            })
    }

    fn read_f32(name: &str) -> Vec<f32> {
        let path = record_dir().join(name);
        let raw = fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    /// The checkpoint, read with no model built: torchvision's `fc` is `heads.0`.
    fn model(c: &Checkpoint) -> ResNet {
        let path = checkpoints_dir().join(format!("{}.pth", c.stem));
        let bytes = dash_models::pytorch::to_safetensors(&path, None, &[(r"^fc\.", "heads.0.")])
            .unwrap_or_else(|e| panic!("{e}"));
        ResNet::from_safetensors(c.depth, &[1000], &bytes).expect("checkpoint did not load whole")
    }

    /// `x`, NCHW, rows `rows` and columns `cols` of each plane.
    fn crop(
        x: &[f32],
        [n, c, h, w]: [usize; 4],
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
    ) -> Vec<f32> {
        let mut out = Vec::new();
        for plane in x.chunks_exact(h * w).take(n * c) {
            for r in rows.clone() {
                out.extend_from_slice(&plane[r * w + cols.start..r * w + cols.end]);
            }
        }
        out
    }

    /// The cases `tools/record_resnet.py` records, by name: the input and its shape.
    fn cases() -> Vec<(&'static str, Vec<f32>, [usize; 4])> {
        let x224 = read_f32("input_1x3x224x224.f32");
        let x448 = read_f32("input_1x3x448x448.f32");
        let odd = crop(&x448, [1, 3, 448, 448], 13..210, 29..280);
        let mirrored: Vec<f32> = x224
            .as_chunks::<224>()
            .0
            .iter()
            .flat_map(|row| row.iter().rev().copied())
            .collect();
        let batch2 = [x224.clone(), mirrored].concat();
        vec![
            ("224", x224, [1, 3, 224, 224]),
            ("448", x448, [1, 3, 448, 448]),
            ("197x251", odd, [1, 3, 197, 251]),
            ("batch2", batch2, [2, 3, 224, 224]),
        ]
    }

    /// The largest difference between two sets of logits; a difference that is not finite, a NaN
    /// on either side, fails rather than being passed over by `max`.
    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).enumerate().fold(0.0, |m, (i, (x, y))| {
            let d = (x - y).abs();
            assert!(d.is_finite(), "logit {i}: {x} against {y}");
            m.max(d)
        })
    }

    fn logits(model: &ResNet, input: &[f32], shape: [usize; 4]) -> Vec<f32> {
        let x = Tensor::from_f32(input, &shape).unwrap();
        model.forward(&x).unwrap().remove(0).to_f32().unwrap()
    }

    fn top1(logits: &[f32]) -> Vec<usize> {
        logits
            .as_chunks::<1000>()
            .0
            .iter()
            .map(|row| dash_core::argmax(&row[..]).unwrap().0)
            .collect()
    }

    #[test]
    #[ignore = "needs torchvision's ResNet checkpoints and tools/record_resnet.py's record"]
    fn imagenet_weights_give_torchs_answer() {
        let cases = cases();
        for c in &CHECKPOINTS {
            let model = model(c);
            let mut worst = 0f32;
            for (case, input, shape) in &cases {
                let got = logits(&model, input, *shape);
                let torch = read_f32(&format!("{}.{case}.f32", c.stem));
                let classes = top1(&got);
                assert_eq!(classes, top1(&torch), "{} {case}", c.stem);
                assert!(classes.iter().all(|&k| k == REF_CLASS), "{classes:?}");
                let diff = max_diff(&got, &torch);
                eprintln!(
                    "{} {case}: 258 @ {:.6}; max |model - torch| over {} logits {diff:.4e} on {}",
                    c.stem,
                    got[REF_CLASS],
                    got.len(),
                    dash_mag::describe()
                );
                worst = worst.max(diff);
            }
            assert!(worst <= bound(), "{}: {worst:.4e}", c.stem);
        }
    }

    fn tract_logits(onnx: PathBuf, input: &[f32], size: usize) -> Vec<f32> {
        let shape = [1, 3, size, size];
        let art = Artifact {
            backend: BackendKind::Tract,
            bytes: fs::read(&onnx).unwrap_or_else(|e| panic!("{}: {e}", onnx.display())),
            meta: ArtifactMeta {
                inputs: vec![TensorSpec::new(CoreDType::F32, &shape)],
                outputs: vec![TensorSpec::new(CoreDType::F32, &[1, 1000])],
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
        out[0].to_host().unwrap().as_f32().unwrap()
    }

    #[test]
    #[ignore = "needs torchvision's ResNet checkpoints and tools/record_resnet.py's record"]
    fn tract_on_torchs_export_gives_the_models_answer() {
        let cases = cases();
        for c in &CHECKPOINTS {
            let model = model(c);
            for &size in c.onnx {
                let case = size.to_string();
                let (_, input, shape) = cases.iter().find(|(name, ..)| *name == case).unwrap();
                let got = logits(&model, input, *shape);
                let onnx = record_dir().join(format!("{}.{size}.onnx", c.stem));
                let tract = tract_logits(onnx, input, size);
                let torch = read_f32(&format!("{}.{case}.f32", c.stem));
                assert_eq!(top1(&tract), [REF_CLASS]);
                let diff = max_diff(&got, &tract);
                eprintln!(
                    "{} {case}: max |model - tract| {diff:.4e}, |tract - torch| {:.4e} on {}",
                    c.stem,
                    max_diff(&tract, &torch),
                    dash_mag::describe()
                );
                assert!(diff <= bound(), "{} {case}: {diff:.4e}", c.stem);
            }
        }
    }
}

/// Trained as a chain of parts, one piece each: each piece's training forward in the order of
/// `Depth::pieces`, then from the heads back each piece's vjp from its saved input and the
/// cotangent of the piece after it, give the whole model's running statistics and its gradients,
/// every parameter's, by name. What a part of a divided training chain computes on its device.
#[test]
fn the_pieces_trained_in_order_give_the_models_gradients() {
    let heads = [3];
    let model = ResNet::init(Depth::R18, &heads, &mut Rng::new(8)).unwrap();
    let x = Rng::new(9)
        .uniform_tensor(&[2, 3, 64, 48], -1.0, 1.0)
        .unwrap();

    // The whole model.
    let whole = model.forward_train(&x).unwrap();
    let params = model.parameters();
    let primals: Vec<Tensor> = params.iter().map(|(_, t)| t.clone()).collect();
    let ones = |t: &Tensor| Some(Tensor::ones(&t.shape(), DType::F32).unwrap());
    let cotangents: Vec<Option<Tensor>> = whole.logits.iter().map(ones).collect();
    let f = |p: &[Tensor]| -> dash_mag::Result<Vec<Tensor>> {
        Ok(model.with_parameters(p)?.forward_train(&x)?.logits)
    };
    let (_, grads) = dash_mag::vjp(f, &primals, &cotangents).unwrap();
    let expected: BTreeMap<String, Vec<f32>> = params
        .iter()
        .zip(&grads)
        .map(|((name, _), g)| (name.clone(), g.to_f32().unwrap()))
        .collect();

    // The pieces, forward in order, each keeping its input.
    let pieces: Vec<ResNetPiece> = Depth::R18
        .pieces()
        .into_iter()
        .map(|p| model.piece(p).unwrap())
        .collect();
    let drawn: Vec<_> = pieces.iter().flat_map(|p| p.running()).collect();
    assert_eq!(drawn.len(), model.running().len());
    let mut inputs = Vec::new();
    let mut running = Vec::new();
    let mut y = vec![x.clone()];
    for piece in &pieces {
        inputs.push(y[0].clone());
        let out = piece.forward_train(&y[0]).unwrap();
        running.push(out.running);
        y = out.logits;
    }
    // Each piece keeps its own running statistics until they are put back.
    let kept: Vec<_> = pieces.iter().flat_map(|p| p.running()).collect();
    for (a, b) in kept.iter().zip(&drawn) {
        assert!(a.mean.to_f32().unwrap() == b.mean.to_f32().unwrap());
    }
    let mut put = pieces.clone();
    for (piece, stats) in put.iter_mut().zip(&running) {
        piece.set_running(stats).unwrap();
        let back = piece.running();
        assert_eq!(back.len(), stats.len());
        for (a, b) in back.iter().zip(stats) {
            assert!(a.var.to_f32().unwrap() == b.var.to_f32().unwrap());
        }
    }
    // The heads hold no batch norm: one statistic more is refused.
    assert!(put.last_mut().unwrap().set_running(&running[0]).is_err());
    let running: Vec<_> = running.into_iter().flatten().collect();
    for (a, b) in y.iter().zip(&whole.logits) {
        assert!(
            a.to_f32().unwrap() == b.to_f32().unwrap(),
            "the logits differ"
        );
    }
    assert_eq!(running.len(), whole.running.len());
    for (a, b) in running.iter().zip(&whole.running) {
        assert!(a.mean.to_f32().unwrap() == b.mean.to_f32().unwrap());
        assert!(a.var.to_f32().unwrap() == b.var.to_f32().unwrap());
    }

    // Back from the heads, each piece from its saved input, its input's cotangent passed on.
    let mut cotangents: Vec<Option<Tensor>> = whole.logits.iter().map(ones).collect();
    let mut got: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for (piece, input) in pieces.iter().zip(&inputs).rev() {
        let names = piece.parameters();
        let mut primals: Vec<Tensor> = names.iter().map(|(_, t)| t.clone()).collect();
        primals.push(input.clone());
        let n = names.len();
        let f = |p: &[Tensor]| -> dash_mag::Result<Vec<Tensor>> {
            Ok(piece.with_parameters(&p[..n])?.forward_train(&p[n])?.logits)
        };
        let (_, grads) = dash_mag::vjp(f, &primals, &cotangents).unwrap();
        for ((name, _), g) in names.iter().zip(&grads) {
            got.insert(name.clone(), g.to_f32().unwrap());
        }
        cotangents = vec![Some(grads[n].clone())];
    }

    assert_eq!(
        got.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>()
    );
    for (name, want) in &expected {
        let have = &got[name];
        assert_eq!(have.len(), want.len(), "{name}");
        assert!(
            have.iter().chain(want).all(|v| v.is_finite()),
            "{name}: not finite"
        );
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let worst = want
            .iter()
            .zip(have)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst <= 1e-4 * scale, "{name}: {worst} of {scale}");
    }
}
