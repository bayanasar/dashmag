//! The list-of-machines recipe's inference job: ResNet-18's whole forward, from `dash-models`, as
//! one unit of a member program over `mag-mar` ([`units`]), and what the recipe needs around it:
//! images made the job's items as torchvision makes them ([`item`]), the job's graph ([`graph`]),
//! the unit run alone on one device for its standalone throughput ([`standalone`]), and the job's
//! throughput read from the pool's ledger ([`throughput`]).
//!
//! It is a crate of its own, kept with the recipe and not published, so that `mag-mar` carries
//! units of one `dash-mag` operation or module and depends on no model: a model's forward comes
//! into a pool as here, a program of one's own whose registry adds it.
//!
//! The unit, `resnet18` at version 1, holds one weight: torchvision's ResNet-18 ImageNet
//! checkpoint, the `.pth` file as torchvision publishes it (`resnet18-f37072fd.pth`, whose name
//! carries the first digits of its SHA-256), read with no model built; or the same tensors as a
//! safetensors file as `dash_models::ResNet::to_safetensors` writes it, torchvision's `fc` as
//! `heads.0`. Either is a blob by hash, fetched once by each member that runs a copy. Its input is
//! one `f32` tensor of shape `[N, 3, H, W]`, images normalised as the weights were trained, and its
//! output the logits, `[N, 1000]`, in eval mode: `dash_models::ResNet::forward`, on the device the
//! program was built for. It holds nothing from one item to the next, so a part of it is
//! replicable, and its copies share a job's items.

use std::path::Path;
use std::time::Instant;

use dash_mag::{DType, Tensor};
use dash_models::resnet::{Depth, Piece, ResNet, ResNetPiece};
use mag_by::{Blob, Dtype, Trust};
use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};

/// The unit's name, and its version.
pub const UNIT: &str = "resnet18";
pub const VERSION: u32 = 1;

/// The classes of torchvision's ImageNet checkpoint: the width of its one head.
pub const CLASSES: usize = 1000;

/// The side of the square an image is cropped to, and the side of it resized to first, as
/// torchvision's ImageNet transform for ResNet-18 has them.
pub const CROP: usize = 224;
pub const RESIZE: usize = 256;

/// Whether this build runs units over tensors: built with `flex`, `cuda`, `rocm` or `mlx`.
pub const BACKEND: bool = cfg!(any(
    feature = "flex",
    feature = "cuda",
    feature = "rocm",
    feature = "mlx"
));

/// The unit that runs one piece of ResNet-18, and its version: the parts of a chain that divides
/// the model between devices ([`chain`]).
pub const PIECE_UNIT: &str = "resnet18-piece";
pub const PIECE_VERSION: u32 = 1;

/// The units the program carries: `mag-mar`'s own, `resnet18` and `resnet18-piece`.
pub fn units() -> Registry {
    let mut units = Registry::builtin();
    units.register(UNIT, VERSION, Forward::make);
    units.register(PIECE_UNIT, PIECE_VERSION, PieceForward::make);
    units
}

/// The weight's bytes as safetensors in `dash-models`' names: a `.pth` file (a zip archive, as
/// torch saves one) read with no model built, its `fc` renamed `heads.0`; anything else read as it
/// is, for `ResNet::from_safetensors` to take or refuse.
pub fn weight_bytes(path: &Path) -> Result<Vec<u8>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.starts_with(b"PK\x03\x04") {
        dash_models::pytorch::to_safetensors(path, None, &[(r"^fc\.", "heads.0.")])
    } else {
        Ok(bytes)
    }
}

/// ResNet-18 from the weight at `path`, as the unit holds it.
pub fn model(path: &Path) -> Result<ResNet, String> {
    let bytes = weight_bytes(path)?;
    ResNet::from_safetensors(Depth::R18, &[CLASSES], &bytes).map_err(|e| e.0)
}

/// `resnet18`, version 1: the model, on the device.
struct Forward {
    model: ResNet,
}

impl Forward {
    fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        let [weight] = weights else {
            return Err(UnitError::Weights {
                unit: UNIT,
                holds: 1,
                given: weights.len(),
            });
        };
        let model = model(weight.path).map_err(|why| UnitError::Weight {
            unit: UNIT,
            index: 0,
            why: format!("the blob {}: {why}", weight.blob.hash),
        })?;
        Ok(Box::new(Forward { model }))
    }
}

impl Unit for Forward {
    fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
        let (x, _) = unit::one_f32(UNIT, inputs)?;
        let shape: Vec<usize> = x.shape.iter().map(|&d| d as usize).collect();
        if !matches!(shape.as_slice(), &[n, 3, h, w] if n > 0 && h > 0 && w > 0) {
            return Err(UnitError::Input {
                unit: UNIT,
                index: 0,
                why: format!(
                    "its shape {:?} is not [N, 3, H, W], none of them 0",
                    x.shape
                ),
            });
        }
        let device = |e: dash_mag::Error| UnitError::Device {
            unit: UNIT,
            why: e.0,
        };
        let x = Tensor::from_bytes(&x.bytes, &shape, DType::F32).map_err(device)?;
        let mut logits = self.model.forward(&x).map_err(device)?;
        let y = logits.remove(0);
        Ok(vec![Value::Host(HostTensor {
            dtype: Dtype::F32,
            shape: y.shape().iter().map(|&d| d as u64).collect(),
            bytes: y.to_bytes().map_err(device)?,
        })])
    }
}

/// `resnet18-piece`, version 1: one piece of ResNet-18, on the device, built from that piece's
/// tensors alone, its one weight: which piece is told by their names
/// ([`ResNetPiece::from_safetensors`]). Its input is one `f32` tensor, `[N, 3, H, W]` for the stem,
/// the piece before's output for the others; its output the piece's, `[N, C, H, W]`, or the
/// logits, `[N, 1000]`, for the heads. It holds nothing from one item to the next.
struct PieceForward {
    piece: ResNetPiece,
}

impl PieceForward {
    fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        let [weight] = weights else {
            return Err(UnitError::Weights {
                unit: PIECE_UNIT,
                holds: 1,
                given: weights.len(),
            });
        };
        let unreadable = |why: String| UnitError::Weight {
            unit: PIECE_UNIT,
            index: 0,
            why: format!("the blob {}: {why}", weight.blob.hash),
        };
        let bytes = std::fs::read(weight.path)
            .map_err(|e| unreadable(format!("{}: {e}", weight.path.display())))?;
        let piece = ResNetPiece::from_safetensors(Depth::R18, &[CLASSES], &bytes)
            .map_err(|e| unreadable(e.0))?;
        Ok(Box::new(PieceForward { piece }))
    }
}

impl Unit for PieceForward {
    /// It takes the piece before's output where it stays on the device, and gives its own there:
    /// on one member the chain's tensors stay on the device from its first part to its last.
    fn takes_device(&self) -> bool {
        // As the arms below that take one are built: `mag-mar` may have a backend this crate's
        // features do not name, so that its device values exist and this unit cannot take them.
        cfg!(any(
            feature = "flex",
            feature = "cuda",
            feature = "rocm",
            feature = "mlx"
        ))
    }

    fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
        let device = |e: dash_mag::Error| UnitError::Device {
            unit: PIECE_UNIT,
            why: e.0,
        };
        let [input] = inputs else {
            return Err(UnitError::Inputs {
                unit: PIECE_UNIT,
                takes: 1,
                given: inputs.len(),
            });
        };
        let x = match input {
            #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
            Value::Device(t) if t.0.dtype() == DType::F32 => t.0.clone(),
            #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
            Value::Device(t) => {
                return Err(UnitError::Input {
                    unit: PIECE_UNIT,
                    index: 0,
                    why: format!("its dtype is {:?}, not F32", t.0.dtype()),
                });
            }
            _ => {
                let (x, _) = unit::f32_input(PIECE_UNIT, 0, input)?;
                let shape: Vec<usize> = x.shape.iter().map(|&d| d as usize).collect();
                if !matches!(shape.as_slice(), &[n, c, h, w] if n > 0 && c > 0 && h > 0 && w > 0) {
                    return Err(not_nchw(&x.shape));
                }
                Tensor::from_bytes(&x.bytes, &shape, DType::F32).map_err(device)?
            }
        };
        if !matches!(x.shape().as_slice(), &[n, c, h, w] if n > 0 && c > 0 && h > 0 && w > 0) {
            let shape: Vec<u64> = x.shape().iter().map(|&d| d as u64).collect();
            return Err(not_nchw(&shape));
        }
        // The stem and a block give one tensor; the heads one per head, and this model has one.
        let y = self.piece.forward(&x).map_err(device)?.remove(0);
        Ok(vec![given(y)?])
    }
}

/// The refusal of an input not `[N, C, H, W]`.
fn not_nchw(shape: &[u64]) -> UnitError {
    UnitError::Input {
        unit: PIECE_UNIT,
        index: 0,
        why: format!("its shape {shape:?} is not [N, C, H, W], none of them 0"),
    }
}

/// A piece's output: on the device, in a build with a backend; else, read back, in host memory.
fn given(y: Tensor) -> Result<Value, UnitError> {
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    {
        Ok(Value::Device(unit::DeviceTensor(y)))
    }
    #[cfg(not(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx")))]
    {
        let bytes = y.to_bytes().map_err(|e| UnitError::Device {
            unit: PIECE_UNIT,
            why: e.0,
        })?;
        Ok(Value::Host(HostTensor {
            dtype: Dtype::F32,
            shape: y.shape().iter().map(|&d| d as u64).collect(),
            bytes,
        }))
    }
}

/// The chain that divides ResNet-18 between devices: one part per piece, each holding only its
/// piece's tensors, what is placed and measured in M-6.
pub mod chain {
    use super::*;

    /// The checkpoint at `path`, read as [`model`] reads it, split into one file per piece, in the
    /// order the forward runs them ([`Depth::pieces`]): each a weight of its own.
    pub fn split(path: &Path) -> Result<Vec<(Piece, Vec<u8>)>, String> {
        let model = model(path)?;
        Depth::R18
            .pieces()
            .into_iter()
            .map(|piece| {
                let bytes = model.piece(piece).and_then(|p| p.to_safetensors());
                bytes.map(|b| (piece, b)).map_err(|e| e.0)
            })
            .collect()
    }

    /// A part's name for `piece`: `stem`, `layer1.0` to `layer4.1`, `heads`.
    pub fn part(piece: Piece) -> String {
        match piece {
            Piece::Stem => "stem".into(),
            other => other.name(),
        }
    }

    /// The shape `piece` takes and the shape it gives, for an item of `[n, 3, h, w]`: the stem
    /// and each first block of a stage after the first halve each side, rounded up, the max
    /// pooling once more; the heads give the logits.
    pub fn shapes(piece: Piece, [n, h, w]: [u64; 3]) -> ([u64; 4], Vec<u64>) {
        let half = |x: u64| x.div_ceil(2);
        let (h4, w4) = (half(half(h)), half(half(w)));
        // The sides at stage `s`, each stage after the first halving them, and its channels.
        let side = |s: usize| {
            let (mut a, mut b) = (h4, w4);
            for _ in 0..s {
                (a, b) = (half(a), half(b));
            }
            (a, b)
        };
        let channels = |s: usize| 64u64 << s;
        match piece {
            Piece::Stem => ([n, 3, h, w], vec![n, 64, h4, w4]),
            Piece::Block { stage, index } => {
                let (oh, ow) = side(stage);
                let input = if stage > 0 && index == 0 {
                    let (ih, iw) = side(stage - 1);
                    [n, channels(stage - 1), ih, iw]
                } else {
                    [n, channels(stage), oh, ow]
                };
                (input, vec![n, channels(stage), oh, ow])
            }
            Piece::Heads => {
                let (ih, iw) = side(3);
                ([n, 512, ih, iw], vec![n, CLASSES as u64])
            }
        }
    }

    /// The largest set of tensors `piece` holds alive at once in a forward of an item of
    /// `[n, 3, h, w]`, in bytes, predicted from shapes: its weights, `weight_bytes`; its input,
    /// kept to the end where a block adds it; and three tensors as large as the largest it makes,
    /// an operation's input and output alive at once and the identity path's. For the stem the
    /// largest is the convolution's output, before the pooling quarters it. A prediction, which
    /// M-6 compares with what MLX measures of each piece; the parts declare it.
    pub fn live_bytes(piece: Piece, item: [u64; 3], weight_bytes: u64) -> u64 {
        let (input, output) = shapes(piece, item);
        let elements = |s: &[u64]| s.iter().product::<u64>();
        let largest = match piece {
            Piece::Stem => {
                let [n, _, h, w] = input;
                n * 64 * h.div_ceil(2) * w.div_ceil(2)
            }
            _ => elements(&output),
        };
        weight_bytes + 4 * (elements(&input) + 3 * largest)
    }

    /// One piece's memory, predicted ([`live_bytes`]) and measured: what the device held at most
    /// in live tensors while the piece ran one step alone, its weights and input among them, above
    /// what it held before the piece was made. Where the backend keeps a peak (MLX) that is the
    /// peak; where it does not (CubeCL's CUDA and ROCm) it is what was held once the step's output
    /// was computed, the step's freed intermediates not in it: a floor, not the peak.
    ///
    /// Measured in a process that has held nothing on the device before: in one that has, MLX
    /// was seen to count a run's tensors as held after they were dropped, until some later step,
    /// so that a second run's reading of what was held before was too high by the first's.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Measured {
        pub piece: Piece,
        pub predicted: u64,
        pub measured: u64,
        pub peak: bool,
    }

    /// The piece whose file `bytes` is, made from it and run one step on an item `[n, 3, h, w]`
    /// of random values, its memory predicted and measured ([`Measured`]); `None` where the
    /// backend reports no memory. To be called once in a process, before anything else there
    /// touches the device.
    pub fn measure(bytes: &[u8], item: [u64; 3]) -> Result<Option<Measured>, String> {
        let e = |e: dash_mag::Error| e.0;
        let Some(before) = dash_mag::memory() else {
            return Ok(None);
        };
        let model = ResNetPiece::from_safetensors(Depth::R18, &[CLASSES], bytes).map_err(e)?;
        let piece = model.piece();
        let [n, h, w] = item;
        let input: Vec<usize> = if piece == Piece::Stem {
            [n, 3, h, w].iter().map(|&d| d as usize).collect()
        } else {
            shapes(piece, item).0.iter().map(|&d| d as usize).collect()
        };
        let x = (dash_mag::random::Rng::new(1))
            .uniform_tensor(&input, -2.0, 2.0)
            .map_err(e)?;
        dash_mag::eval(&[&x]).map_err(e)?;
        dash_mag::reset_peak_memory();
        let y = model.forward(&x).map_err(e)?;
        dash_mag::eval(&y.iter().collect::<Vec<_>>()).map_err(e)?;
        let after = dash_mag::memory().ok_or("the backend stopped reporting memory")?;
        Ok(Some(Measured {
            piece,
            predicted: live_bytes(piece, item, bytes.len() as u64),
            measured: (after.peak.unwrap_or(after.active)).saturating_sub(before.active) as u64,
            peak: after.peak.is_some(),
        }))
    }

    /// The job's graph, `job`: the input `images`, each item `[n, 3, h, w]` of `f32` for `item`
    /// `[n, h, w]` (`[1, CROP, CROP]` in the recipe), through one `resnet18-piece` part per piece,
    /// in a chain, each holding its own `weights` (one per piece, in [`Depth::pieces`]' order, as
    /// [`split`] gives them) and declaring the memory [`live_bytes`] predicts; the heads' logits
    /// are the job's result. Each edge carries the tensor one piece gives the next.
    pub fn graph(job: &str, weights: &[(Piece, Blob)], item: [u64; 3]) -> serde_json::Value {
        let [n, h, w] = item;
        let bytes = |shape: &[u64]| 4 * shape.iter().product::<u64>();
        let parts: Vec<serde_json::Value> = weights
            .iter()
            .map(|(piece, blob)| {
                serde_json::json!({
                    "name": part(*piece),
                    "unit": { "name": PIECE_UNIT, "version": PIECE_VERSION },
                    "mark": "atomic",
                    "step": "item",
                    "memory_bytes": live_bytes(*piece, item, blob.bytes),
                    "weights": [blob],
                    "tolerance": "f32"
                })
            })
            .collect();
        let names: Vec<String> = weights.iter().map(|(p, _)| part(*p)).collect();
        let (first, _) = weights.first().map(|(p, _)| shapes(*p, item)).unzip();
        let mut edges = vec![serde_json::json!({
            "from": "images",
            "to": names.first(),
            "dtype": "f32",
            "bytes": first.map_or(0, |s| bytes(&s)),
        })];
        for (k, (piece, _)) in weights.iter().enumerate() {
            let (_, out) = shapes(*piece, item);
            let mut edge = serde_json::json!({
                "from": names[k],
                "dtype": "f32",
                "bytes": bytes(&out),
            });
            // The last piece's output is the job's result: an edge to no part.
            if let Some(next) = names.get(k + 1) {
                edge["to"] = next.as_str().into();
            }
            edges.push(edge);
        }
        serde_json::json!({
            "format": "mag-graph",
            "version": 2,
            "job": { "name": job, "priority": 1 },
            "inputs": [{ "name": "images", "bytes": bytes(&[n, 3, h, w]), "keep": "site" }],
            "parts": parts,
            "chains": [{ "name": "resnet18", "parts": names }],
            "edges": edges
        })
    }
}

/// `sha256:` and the 64 lowercase hexadecimal digits of the SHA-256 of `bytes`: a blob's hash,
/// as the graph names it.
pub fn hash(bytes: &[u8]) -> String {
    let digest = ring::digest::digest(&ring::digest::SHA256, bytes);
    let hex: String = digest.as_ref().iter().map(|b| format!("{b:02x}")).collect();
    format!("sha256:{hex}")
}

/// The blob of a file's bytes, kept at `site`.
pub fn blob(bytes: &[u8]) -> Blob {
    Blob {
        hash: hash(bytes),
        bytes: bytes.len() as u64,
        keep: Trust::Site,
    }
}

/// The job's graph, `job`: the input `images`, each item `item_bytes` of `f32`, into `resnet18`,
/// replicable, holding `weight`, whose output, `[1, 1000]` logits, is the job's result.
pub fn graph(job: &str, weight: &Blob, item_bytes: u64) -> serde_json::Value {
    serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": job, "priority": 1 },
        "inputs": [{ "name": "images", "bytes": item_bytes, "keep": "site" }],
        "parts": [{
            "name": UNIT,
            "unit": { "name": UNIT, "version": VERSION },
            "mark": "replicable",
            "step": "item",
            // The weights, 47 MB, and what a forward at 224 by 224 holds besides, with room.
            "memory_bytes": 512u64 << 20,
            "weights": [weight],
            "tolerance": "f32"
        }],
        "chains": [],
        "edges": [
            { "from": "images", "to": UNIT, "dtype": "f32", "bytes": item_bytes },
            { "from": UNIT, "dtype": "f32", "bytes": CLASSES * 4 }
        ]
    })
}

/// Images made items, as torchvision's ImageNet transform for ResNet-18 makes them.
pub mod item {
    use super::*;

    /// The name of an item's one tensor in its file.
    pub const TENSOR: &str = "image";

    /// A JPEG image made an item: decoded to RGB, resized so that its shorter side is [`RESIZE`]
    /// (the longer `RESIZE · long / short`, rounded down), cropped to [`CROP`] square at its
    /// centre, scaled to [0, 1] and normalised by ImageNet's mean and standard deviation: the
    /// values of `[1, 3, CROP, CROP]` in row-major order. torchvision's `Resize(256)`,
    /// `CenterCrop(224)`, `ToTensor()` and `Normalize` on a PIL image, but for decoding, which
    /// `dash-image` does in pure Rust and Pillow with libjpeg-turbo: a level or two apart on some
    /// pixels. The resize is Pillow's bilinear byte for byte.
    pub fn from_jpeg(bytes: &[u8]) -> Result<Vec<f32>, String> {
        let img = dash_image::decode_jpeg(bytes)?;
        let (w, h) = (img.width, img.height);
        if w < 1 || h < 1 {
            return Err(format!("an image of {w}x{h}"));
        }
        let (rw, rh) = if w <= h {
            (RESIZE, RESIZE * h / w)
        } else {
            (RESIZE * w / h, RESIZE)
        };
        let resized = dash_image::resize_bilinear(&img, rw, rh);
        // torchvision's offsets: Python's `round`, halves to even.
        let top = ((rh - CROP) as f64 / 2.0).round_ties_even() as usize;
        let left = ((rw - CROP) as f64 / 2.0).round_ties_even() as usize;
        let mut data = Vec::with_capacity(CROP * CROP * 3);
        for row in resized.data.chunks_exact(rw * 3).skip(top).take(CROP) {
            data.extend_from_slice(&row[left * 3..(left + CROP) * 3]);
        }
        let cropped = dash_image::Rgb8 {
            width: CROP,
            height: CROP,
            data,
        };
        Ok(dash_image::to_nchw(
            &cropped,
            dash_image::IMAGENET_MEAN,
            dash_image::IMAGENET_STD,
        ))
    }

    /// A safetensors file of the one `f32` tensor [`TENSOR`], of `shape` and `values`: an item as
    /// the door takes it.
    pub fn file(shape: &[usize], values: &[f32]) -> Vec<u8> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.to_vec(), &bytes)
                .expect("the values fill the shape");
        safetensors::serialize([(TENSOR, view)], None).expect("one tensor serialises")
    }

    /// The one `f32` tensor of an item's file, as a unit is given it.
    pub fn read(path: &Path) -> Result<HostTensor, String> {
        let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let bytes = std::fs::read(path).map_err(|e| at(&e))?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| at(&e))?;
        let [(_, view)] = tensors
            .tensors()
            .try_into()
            .map_err(|t: Vec<_>| at(&format!("{} tensors, where an item has one", t.len())))?;
        if view.dtype() != safetensors::Dtype::F32 {
            return Err(at(&format!("its dtype is {:?}, not F32", view.dtype())));
        }
        Ok(HostTensor {
            dtype: Dtype::F32,
            shape: view.shape().iter().map(|&d| d as u64).collect(),
            bytes: view.data().to_vec(),
        })
    }
}

/// The unit run alone, on one device, as a member runs it: its standalone throughput.
pub mod standalone {
    use super::*;

    /// What a run measured.
    #[derive(Clone, Debug)]
    pub struct Report {
        /// The device, as `dash-mag` describes it.
        pub device: String,
        /// Whether it runs f32 products in TF32.
        pub tf32: bool,
        /// The steps timed, after the warm-up, and the seconds they took together.
        pub steps: usize,
        pub seconds: f64,
        /// The median step, in seconds.
        pub median: f64,
    }

    impl Report {
        pub fn rate(&self) -> f64 {
            self.steps as f64 / self.seconds
        }
    }

    /// `resnet18` made with the weight at `weight` on the device `device` of the build's backend,
    /// chosen as a member chooses it, through the registry a member makes its units from.
    fn make(weight: &Path, device: usize) -> Result<Box<dyn Unit>, String> {
        dash_mag::use_device(device).map_err(|e| e.0)?;
        Tensor::from_bytes(&[0; 4], &[1], DType::F32).map_err(|e| e.0)?;
        let bytes = std::fs::read(weight).map_err(|e| format!("{}: {e}", weight.display()))?;
        let blob = blob(&bytes);
        drop(bytes);
        let name = mag_by::Unit {
            name: UNIT.into(),
            version: VERSION,
        };
        let weights = [Weight {
            blob: &blob,
            path: weight,
        }];
        units().make(&name, &weights).map_err(|e| e.to_string())
    }

    /// What `resnet18` gives each of `items` run alone, one step each in turn, on the device
    /// `device`, made as [`run`] makes it: the reference a pool's results on that device are
    /// held to, bit for bit.
    pub fn outputs(
        weight: &Path,
        items: &[HostTensor],
        device: usize,
    ) -> Result<Vec<HostTensor>, String> {
        let mut unit = make(weight, device)?;
        items
            .iter()
            .map(|item| {
                let out = unit
                    .step(&[Value::Host(item.clone())])
                    .map_err(|e| e.to_string())?;
                match <[Value; 1]>::try_from(out) {
                    Ok([Value::Host(t)]) => Ok(t),
                    Ok(_) => Err("an output not in host memory".into()),
                    Err(out) => Err(format!("{} outputs, not one", out.len())),
                }
            })
            .collect()
    }

    /// Runs `resnet18` with the weight at `weight` on the device `device` of the build's backend,
    /// chosen as a member chooses it, over `items` in turn, again and again: `warm` steps untimed,
    /// then steps until `seconds` have passed and every item has run once timed. Each step is the
    /// unit's own, its input made a tensor on the device and its output brought back, as in a job.
    pub fn run(
        weight: &Path,
        items: &[HostTensor],
        device: usize,
        warm: usize,
        seconds: f64,
    ) -> Result<Report, String> {
        if items.is_empty() {
            return Err("no items to run".into());
        }
        let mut unit = make(weight, device)?;
        let inputs: Vec<Value> = items.iter().cloned().map(Value::Host).collect();
        let step = |i: usize| -> Result<f64, String> {
            let began = Instant::now();
            let out = unit
                .step(std::slice::from_ref(&inputs[i % inputs.len()]))
                .map_err(|e| e.to_string())?;
            std::hint::black_box(out);
            Ok(began.elapsed().as_secs_f64())
        };
        timed(step, items.len(), warm, seconds)
    }

    /// As [`run`], over ResNet-18's pieces in one process: each `resnet18-piece` made from its
    /// tensors in `pieces` (`DIR/<part>.safetensors`, as `chain` writes them), stepped in the
    /// chain's order, each piece's output kept on the device for the next, as on one member, and
    /// the heads' brought back. No runner, no channel and no ledger between them: what the chain
    /// costs against the whole model in the steps alone.
    pub fn run_pieces(
        pieces: &Path,
        items: &[HostTensor],
        device: usize,
        warm: usize,
        seconds: f64,
    ) -> Result<Report, String> {
        if items.is_empty() {
            return Err("no items to run".into());
        }
        dash_mag::use_device(device).map_err(|e| e.0)?;
        Tensor::from_bytes(&[0; 4], &[1], DType::F32).map_err(|e| e.0)?;
        let name = mag_by::Unit {
            name: PIECE_UNIT.into(),
            version: PIECE_VERSION,
        };
        let mut units_made = Vec::new();
        for piece in Depth::R18.pieces() {
            let path = pieces.join(format!("{}.safetensors", chain::part(piece)));
            let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let blob = blob(&bytes);
            let weights = [Weight {
                blob: &blob,
                path: &path,
            }];
            units_made.push(units().make(&name, &weights).map_err(|e| e.to_string())?);
        }
        let inputs: Vec<Value> = items.iter().cloned().map(Value::Host).collect();
        let step = |i: usize| -> Result<f64, String> {
            let began = Instant::now();
            let mut value: Option<Value> = None;
            for unit in units_made.iter_mut() {
                let input = value.as_ref().unwrap_or(&inputs[i % inputs.len()]);
                let out = unit
                    .step(std::slice::from_ref(input))
                    .map_err(|e| e.to_string())?;
                value = Some(
                    <[Value; 1]>::try_from(out)
                        .map_err(|out| format!("{} outputs, not one", out.len()))?
                        .into_iter()
                        .next()
                        .expect("one"),
                );
            }
            // The heads' logits brought back, as the runner brings a result back.
            #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
            if let Some(Value::Device(t)) = &value {
                std::hint::black_box(t.0.to_bytes().map_err(|e| e.0)?);
            }
            std::hint::black_box(value);
            Ok(began.elapsed().as_secs_f64())
        };
        timed(step, items.len(), warm, seconds)
    }

    /// Runs `step` on items `0..` in turn: `warm` untimed, then until `seconds` have passed and
    /// each of `items` items has run once timed.
    fn timed(
        mut step: impl FnMut(usize) -> Result<f64, String>,
        items: usize,
        warm: usize,
        seconds: f64,
    ) -> Result<Report, String> {
        for i in 0..warm {
            step(i)?;
        }
        let began = Instant::now();
        let mut times = Vec::new();
        while times.len() < items || began.elapsed().as_secs_f64() < seconds {
            times.push(step(warm + times.len())?);
        }
        let total = began.elapsed().as_secs_f64();
        times.sort_by(f64::total_cmp);
        Ok(Report {
            device: dash_mag::describe(),
            tf32: dash_mag::f32_products_in_tf32(),
            steps: times.len(),
            seconds: total,
            median: times[times.len() / 2],
        })
    }
}

/// A job's throughput, read from the pool's ledger.
pub mod throughput {
    use std::collections::BTreeMap;

    /// What the ledger says of a job's run.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Run {
        /// Its results counted, one for each item.
        pub results: usize,
        /// When its first step began: the earliest of each step's entry less the seconds its
        /// member said it took.
        pub began: f64,
        /// When its last result was counted.
        pub ended: f64,
        /// When it was submitted, and when it was done, if it is.
        pub submitted: Option<f64>,
        pub done: Option<f64>,
        /// For each member, the steps it ran, the seconds they took together, and the results
        /// counted from it.
        pub members: BTreeMap<String, Member>,
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Member {
        pub steps: usize,
        pub seconds: f64,
        pub results: usize,
    }

    impl Run {
        /// Results a second, from the first step's beginning to the last result.
        pub fn rate(&self) -> f64 {
            self.results as f64 / (self.ended - self.began)
        }
    }

    /// The run of `job` in the ledger whose lines are `ledger`, its header first; `None` if no
    /// result of it is there. A line that is not JSON, as a last line cut short is, is skipped.
    pub fn read(ledger: &str, job: &str) -> Option<Run> {
        let mut run = Run {
            began: f64::INFINITY,
            ended: f64::NEG_INFINITY,
            ..Run::default()
        };
        for line in ledger.lines().skip(1) {
            let Ok(entry) = serde_json::from_str::<serde_json::Value>(line) else {
                continue;
            };
            let Some(at) = entry["at"].as_f64() else {
                continue;
            };
            let change = &entry["change"];
            if change
                .pointer("/submit/graph/job/name")
                .and_then(|n| n.as_str())
                == Some(job)
            {
                run.submitted = Some(at);
            }
            if change.pointer("/done/job").and_then(|n| n.as_str()) == Some(job) {
                run.done = Some(at);
            }
            if let Some(step) = change.get("step").filter(|s| s["job"] == job) {
                let seconds = step["seconds"].as_f64().unwrap_or(0.0);
                let member = step["device"]["member"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                let m = run.members.entry(member).or_default();
                m.steps += 1;
                m.seconds += seconds;
                run.began = run.began.min(at - seconds);
            }
            if let Some(result) = change.get("result").filter(|r| r["job"] == job) {
                let member = result["member"].as_str().unwrap_or_default().to_string();
                run.members.entry(member).or_default().results += 1;
                run.results += 1;
                run.ended = run.ended.max(at);
            }
        }
        (run.results > 0).then_some(run)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces of a ResNet-18 drawn from a seed, as `resnet18-piece` holds them, and the
    /// model.
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    fn drawn() -> (ResNet, Vec<(Piece, Vec<u8>)>) {
        let model =
            ResNet::init(Depth::R18, &[CLASSES], &mut dash_mag::random::Rng::new(18)).unwrap();
        let pieces = (Depth::R18.pieces().into_iter())
            .map(|p| (p, model.piece(p).unwrap().to_safetensors().unwrap()))
            .collect();
        (model, pieces)
    }

    #[test]
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    fn the_chain_of_units_gives_the_models_logits_bit_for_bit_and_the_shapes_it_says() {
        let (model, pieces) = drawn();
        let dir = std::env::temp_dir().join(format!("infer-chain-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let item = [2u64, 70, 45];
        let x = dash_mag::random::Rng::new(6)
            .uniform_tensor(&[2, 3, 70, 45], -2.0, 2.0)
            .unwrap();
        let want = model.forward(&x).unwrap().remove(0).to_bytes().unwrap();
        let name = mag_by::Unit {
            name: PIECE_UNIT.into(),
            version: PIECE_VERSION,
        };
        let mut made = Vec::new();
        for (piece, bytes) in &pieces {
            let path = dir.join(format!("{}.safetensors", chain::part(*piece)));
            std::fs::write(&path, bytes).unwrap();
            let blob = blob(bytes);
            let weights = [Weight {
                blob: &blob,
                path: &path,
            }];
            made.push((*piece, units().make(&name, &weights).unwrap()));
        }
        let _ = std::fs::remove_dir_all(&dir);
        let shape = |value: &Value| match value {
            Value::Host(t) => t.shape.clone(),
            Value::Device(t) => t.shape(),
            _ => unreachable!(),
        };
        // Each output kept on the device for the next unit, as on one member; and each brought
        // to host memory first, as between two.
        for kept in [true, false] {
            let mut value = Value::Host(HostTensor {
                dtype: Dtype::F32,
                shape: x.shape().iter().map(|&d| d as u64).collect(),
                bytes: x.to_bytes().unwrap(),
            });
            for (piece, unit) in &mut made {
                let (input, output) = chain::shapes(*piece, item);
                assert_eq!(shape(&value), input, "{piece:?}");
                if !kept {
                    value = Value::Host(value.into_host().unwrap());
                }
                value = unit.step(std::slice::from_ref(&value)).unwrap().remove(0);
                assert!(matches!(value, Value::Device(_)), "{piece:?}");
                assert_eq!(shape(&value), output, "{piece:?}");
            }
            let got = value.into_host().unwrap();
            assert!(
                got.bytes == want,
                "the chain's logits differ from the model's, kept on the device: {kept}"
            );
        }
    }

    #[test]
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    fn a_piece_measured_says_which_it_is_and_its_prediction_where_the_device_reports_memory() {
        let (_, pieces) = drawn();
        let item = [1, 32, 32];
        for (piece, bytes) in [&pieces[0], &pieces[9]] {
            let measured = chain::measure(bytes, item).unwrap();
            assert_eq!(measured.is_some(), dash_mag::memory().is_some());
            if let Some(m) = measured {
                assert_eq!(m.piece, *piece);
                let predicted = chain::live_bytes(*piece, item, bytes.len() as u64);
                assert_eq!(m.predicted, predicted);
                assert_eq!(m.peak, dash_mag::memory().unwrap().peak.is_some());
            }
        }
        assert!(chain::measure(b"not a file", item).is_err() || dash_mag::memory().is_none());
    }

    #[test]
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    fn a_checkpoint_split_is_its_pieces_in_order_each_as_the_model_gives_it() {
        let (model, pieces) = drawn();
        let dir = std::env::temp_dir().join(format!("infer-split-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("resnet18.safetensors");
        std::fs::write(&path, model.to_safetensors().unwrap()).unwrap();
        let split = chain::split(&path);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(split.unwrap() == pieces);
    }

    #[test]
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    fn a_piece_unit_refuses_two_weights_and_a_file_of_two_pieces() {
        let (_, pieces) = drawn();
        let dir = std::env::temp_dir().join(format!("infer-refuse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let name = mag_by::Unit {
            name: PIECE_UNIT.into(),
            version: PIECE_VERSION,
        };
        let path = dir.join("stem.safetensors");
        std::fs::write(&path, &pieces[0].1).unwrap();
        let blob = blob(&pieces[0].1);
        let one = Weight {
            blob: &blob,
            path: &path,
        };
        let two = [
            Weight {
                blob: &blob,
                path: &path,
            },
            one,
        ];
        assert!(units().make(&name, &two).is_err());
        // The whole model's file is the tensors of every piece: not one piece's.
        let model = dir.join("model.safetensors");
        let whole = ResNet::init(Depth::R18, &[CLASSES], &mut dash_mag::random::Rng::new(18))
            .unwrap()
            .to_safetensors()
            .unwrap();
        std::fs::write(&model, &whole).unwrap();
        let whole_blob = super::blob(&whole);
        let e = units()
            .make(
                &name,
                &[Weight {
                    blob: &whole_blob,
                    path: &model,
                }],
            )
            .err()
            .unwrap()
            .to_string();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(e.contains("not of one piece"), "{e}");
    }

    #[test]
    fn the_chains_graph_is_one_a_pool_takes_each_part_holding_its_own_piece() {
        let weights: Vec<(Piece, Blob)> = (Depth::R18.pieces().into_iter())
            .enumerate()
            .map(|(k, p)| (p, blob(format!("piece {k}").as_bytes())))
            .collect();
        let json = chain::graph("deep", &weights, [1, CROP as u64, CROP as u64]);
        let graph = mag_by::Graph::from_json(&json.to_string()).unwrap();
        graph.check().unwrap();
        assert_eq!(graph.parts.len(), 10);
        assert_eq!(graph.chains.len(), 1);
        assert_eq!(graph.chains[0].parts.len(), 10);
        let names: Vec<&str> = graph.parts.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names[0], "stem");
        assert_eq!(names[1], "layer1.0");
        assert_eq!(names[9], "heads");
        for (part, (_, blob)) in graph.parts.iter().zip(&weights) {
            assert_eq!(part.weights, std::slice::from_ref(blob), "{}", part.name);
            assert!(part.memory_bytes > 0);
        }
        // Each edge between parts carries what the shapes say: the stem's output into the first
        // block, 64 by 56 by 56, and the logits out.
        let edge = |from: &str| graph.edges.iter().find(|e| e.from == from).unwrap();
        assert_eq!(edge("stem").bytes, 4 * 64 * 56 * 56);
        assert_eq!(edge("layer2.0").bytes, 4 * 128 * 28 * 28);
        assert_eq!(edge("heads").bytes, 4 * CLASSES as u64);
        assert!(edge("heads").to.is_none());
        assert_eq!(edge("images").bytes, 4 * 3 * 224 * 224);
    }

    #[test]
    fn a_blocks_predicted_live_set_is_its_weights_its_input_and_three_of_its_largest() {
        let item = [1, 224, 224];
        // The first block of the second stage: 64 by 56 by 56 in, 128 by 28 by 28 out.
        let block = Piece::Block { stage: 1, index: 0 };
        assert_eq!(
            chain::live_bytes(block, item, 1000),
            1000 + 4 * (64 * 56 * 56 + 3 * 128 * 28 * 28)
        );
        // The stem: its input and three of its convolution's output, 64 by 112 by 112.
        assert_eq!(
            chain::live_bytes(Piece::Stem, item, 0),
            4 * (3 * 224 * 224 + 3 * 64 * 112 * 112)
        );
        // The heads: 512 by 7 by 7 in, the logits out.
        assert_eq!(
            chain::live_bytes(Piece::Heads, item, 0),
            4 * (512 * 7 * 7 + 3 * CLASSES as u64)
        );
    }

    /// A ledger's lines: a header, then each entry at its time.
    fn ledger(entries: &[(f64, serde_json::Value)]) -> String {
        let mut lines = vec![r#"{"format":"mag-ledger","version":3}"#.to_string()];
        lines.extend(
            entries
                .iter()
                .map(|(at, change)| serde_json::json!({ "at": at, "change": change }).to_string()),
        );
        lines.join("\n")
    }

    fn step(job: &str, item: u64, member: &str, seconds: f64) -> serde_json::Value {
        serde_json::json!({ "step": {
            "job": job, "part": UNIT, "item": item,
            "device": { "member": member, "index": 0 }, "arrangement": 0, "seconds": seconds
        }})
    }

    fn result(job: &str, item: u64, member: &str) -> serde_json::Value {
        serde_json::json!({ "result": {
            "job": job, "part": UNIT, "item": item, "member": member
        }})
    }

    #[test]
    fn a_jobs_throughput_runs_from_its_first_steps_beginning_to_its_last_result() {
        let text = ledger(&[
            (
                10.0,
                serde_json::json!({ "submit": { "graph": { "job": { "name": "infer" } } } }),
            ),
            (12.0, step("infer", 0, "a", 0.5)),
            (12.1, result("infer", 0, "a")),
            (12.2, step("other", 0, "a", 9.0)),
            (12.3, step("infer", 1, "b", 1.0)),
            (12.4, result("infer", 1, "b")),
            // Item 2 run on both: both steps count, and its one result.
            (13.0, step("infer", 2, "a", 0.5)),
            (13.4, step("infer", 2, "b", 0.6)),
            (13.5, result("infer", 2, "a")),
            (13.6, serde_json::json!({ "done": { "job": "infer" } })),
        ]) + "\n{\"at\": 14.0, \"chan";
        let run = throughput::read(&text, "infer").unwrap();
        assert_eq!(run.results, 3);
        assert_eq!(run.began, 11.3);
        assert_eq!(run.ended, 13.5);
        assert_eq!((run.submitted, run.done), (Some(10.0), Some(13.6)));
        assert!((run.rate() - 3.0 / 2.2).abs() < 1e-12);
        let a = &run.members["a"];
        assert_eq!((a.steps, a.results), (2, 2));
        assert_eq!(a.seconds, 1.0);
        let b = &run.members["b"];
        assert_eq!((b.steps, b.results), (2, 1));
        assert!(throughput::read(&text, "other").is_none());
    }
}
