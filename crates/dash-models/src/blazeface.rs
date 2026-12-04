//! BlazeFace (Bazarevsky et al., 2019), MediaPipe's single-stage face detector, in its two
//! published models: `Front`, for faces near the camera at 128 x 128, and `Back`, for smaller faces
//! at 256 x 256. Inference only, over [`dash_mag::Tensor`]: an image in, the network's two raw
//! tensors out.
//!
//! The paths are those of Zak Murez's PyTorch port of the TFLite models (`MediaPipePyTorch`,
//! Apache-2.0 as MediaPipe is), whose `blazeface.pth` and `blazefaceback.pth` load unchanged: the
//! front model's `backbone1` and `backbone2`, the back model's `backbone` and `final`, each model's
//! `classifier_8`, `classifier_16`, `regressor_8` and `regressor_16`.
//!
//! A 5x5 convolution of stride 2 and ReLU, then BlazeBlocks ([`crate::blaze`]: 3x3 depthwise and
//! 1x1, ReLU) to a first map at an eighth of the input's size (front) or a sixteenth (back), and
//! more to a second map at half the first's. On each map a 1x1 convolution gives each cell's scores
//! and another its regressions, for 2 anchors a cell on the first map and 6 on the second: at 128
//! (front) or 256 (back), 16 x 16 x 2 + 8 x 8 x 6 = 896 anchors.
//!
//! [`BlazeFace::forward`] gives the port's forward pass: the regressions `[N, A, 16]` and the
//! scores `[N, A, 1]`, the anchors of the first map before the second's, each map's in row-major
//! order of its cells and then by anchor. The 16 values of an anchor are the box's centre offset,
//! width and height and six keypoints' offsets (eyes, nose tip, mouth, ears), in the input's
//! pixels relative to the anchor; a score is a logit. Decoding them against the anchors,
//! thresholding and suppressing overlaps are the application's.
//!
//! The weights take RGB, NCHW: the port's pipeline scales pixels to [0, 1], MediaPipe's graphs of
//! the time scaled them to [-1, 1] (`tools/record_face.py` records both). Any size whose sides are
//! multiples of 16 (front) or 32 (back) runs, with that many more or fewer anchors: there every
//! layer of stride 2 meets an even side. On an odd one TFLite's `SAME` padding and the port's fixed
//! padding part ways, and the port is the reference, so the model refuses it.

use dash_mag::random::Rng;
use dash_mag::{Error, Result, Tensor};

use crate::blaze::{BlazeBlock, BlockSpec, Conv, Layer, Padding, Stack, run};
use crate::layers::{self, Visit, Walk};
use crate::tensors::{Draw, Reader, Source};

/// Which BlazeFace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Variant {
    /// MediaPipe's `face_detection_front`, for faces near the camera, at 128 x 128.
    Front,
    /// MediaPipe's `face_detection_back`, for smaller faces, at 256 x 256.
    Back,
}

/// Anchors a cell on the first map and on the second.
pub const ANCHORS: [usize; 2] = [2, 6];
/// Values an anchor regresses: the box's centre, width and height, and six keypoints.
pub const COORDS: usize = 16;
/// The stem's width.
const STEM: usize = 24;

impl Variant {
    pub const ALL: [Variant; 2] = [Variant::Front, Variant::Back];

    /// The side of the square image the weights were trained at.
    pub fn size(self) -> usize {
        match self {
            Variant::Front => 128,
            Variant::Back => 256,
        }
    }

    /// The port's paths of the layers to the first map, and of those to the second.
    fn paths(self) -> [&'static str; 2] {
        match self {
            Variant::Front => ["backbone1", "backbone2"],
            Variant::Back => ["backbone", "final"],
        }
    }

    /// Each block to the first map, and each to the second: input and output channels and stride.
    fn blocks(self) -> [Vec<(usize, usize, usize)>; 2] {
        match self {
            Variant::Front => [
                vec![
                    (24, 24, 1),
                    (24, 28, 1),
                    (28, 32, 2),
                    (32, 36, 1),
                    (36, 42, 1),
                    (42, 48, 2),
                    (48, 56, 1),
                    (56, 64, 1),
                    (64, 72, 1),
                    (72, 80, 1),
                    (80, 88, 1),
                ],
                vec![
                    (88, 96, 2),
                    (96, 96, 1),
                    (96, 96, 1),
                    (96, 96, 1),
                    (96, 96, 1),
                ],
            ],
            Variant::Back => {
                // Seven blocks at each width, and between two widths one that halves the size.
                let seven = |width| std::iter::repeat_n((width, width, 1), 7);
                let first = seven(24)
                    .chain([(24, 24, 2)])
                    .chain(seven(24))
                    .chain([(24, 48, 2)])
                    .chain(seven(48))
                    .chain([(48, 96, 2)])
                    .chain(seven(96))
                    .collect();
                [first, vec![(96, 96, 2)]]
            }
        }
    }

    /// What each side of an input is a multiple of: then the stem and every block of stride 2 meet
    /// an even side, where TFLite's `SAME` padding and the port's fixed padding agree.
    fn multiple(self) -> usize {
        let [first, second] = self.blocks();
        2 * first.iter().chain(&second).map(|b| b.2).product::<usize>()
    }
}

/// BlazeFace, the front or the back model.
#[derive(Clone, Debug)]
pub struct BlazeFace {
    /// Read through [`BlazeFace::variant`], not set: the sides [`BlazeFace::forward`] takes are
    /// the variant's, and its layers are built for it.
    variant: Variant,
    /// The 5x5 convolution of stride 2, ReLU and the blocks to the first map: the port's
    /// `backbone1` (front) or `backbone` (back).
    pub backbone: Vec<Layer>,
    /// The blocks to the second map: `backbone2` (front), or the one block without a residual,
    /// `final` (back).
    pub deep: Vec<Layer>,
    /// `classifier_8` and `classifier_16`: each cell's scores on the first map and on the second.
    pub classifiers: [Conv; 2],
    /// `regressor_8` and `regressor_16`: each cell's regressions.
    pub regressors: [Conv; 2],
}

impl BlazeFace {
    /// The model from safetensors bytes in the port's names and torch's layouts. Refuses a file
    /// that misses a tensor, holds one the model has no place for, or holds one of another shape.
    pub fn from_safetensors(variant: Variant, bytes: &[u8]) -> Result<Self> {
        let mut file = Reader::new(bytes)?;
        let model = Self::build(&mut file, variant)?;
        file.finish()?;
        Ok(model)
    }

    /// The model with every tensor drawn from `rng` in the order it is built, as torch's layers
    /// draw them by default (uniform in `[-1/sqrt(fan_in), 1/sqrt(fan_in))`): for an
    /// application's plumbing and tests with no weights at hand. Nothing here is trained.
    pub fn init(variant: Variant, rng: &mut Rng) -> Result<Self> {
        Self::build(&mut Draw(rng), variant)
    }

    fn build(file: &mut impl Source, variant: Variant) -> Result<Self> {
        let [first, second] = variant.paths();
        let [first_blocks, second_blocks] = variant.blocks();
        let spec = |(input, out, stride), residual| BlockSpec {
            input,
            out,
            kernel: 3,
            stride,
            residual,
            prelu: false,
        };
        let mut stack = Stack::new(file, first);
        stack.conv([3, STEM], 5, 2, Padding::Same)?.act(None)?;
        for &b in &first_blocks {
            stack.block(spec(b, true))?;
        }
        let backbone = stack.finish();
        let deep = match variant {
            Variant::Front => {
                let mut stack = Stack::new(file, second);
                for &b in &second_blocks {
                    stack.block(spec(b, true))?;
                }
                stack.finish()
            }
            Variant::Back => vec![Layer::Block(BlazeBlock::read(
                file,
                second,
                spec(second_blocks[0], false),
            )?)],
        };
        // Channels of each map: its last block's.
        let widths = [&first_blocks, &second_blocks].map(|b| b[b.len() - 1].1);
        let mut heads = |name: &str, per_anchor: usize| -> Result<[Conv; 2]> {
            let mut conv = |k: usize, step: usize| {
                Conv::read(
                    file,
                    &format!("{name}_{step}"),
                    [widths[k], ANCHORS[k] * per_anchor],
                    1,
                    1,
                    1,
                    Padding::Valid,
                )
            };
            Ok([conv(0, 8)?, conv(1, 16)?])
        };
        let classifiers = heads("classifier", 1)?;
        let regressors = heads("regressor", COORDS)?;
        Ok(Self {
            variant,
            backbone,
            deep,
            classifiers,
            regressors,
        })
    }

    /// Which of the two models it is.
    pub fn variant(&self) -> Variant {
        self.variant
    }

    /// The regressions `[N, A, 16]` and the scores `[N, A, 1]` of an NCHW f32 image whose sides
    /// are multiples of 16 (front) or 32 (back), A anchors: 896 at the variant's size.
    pub fn forward(&self, x: &Tensor) -> Result<[Tensor; 2]> {
        let shape = x.shape();
        let m = self.variant.multiple();
        if x.rank() != 4 || shape[1] != 3 || shape[2..].iter().any(|&s| s == 0 || s % m != 0) {
            return Err(Error(format!(
                "BlazeFace: the input is [N, 3, H, W], H and W multiples of {m}, got {shape:?}; on \
                 any other side a layer of stride 2 meets an odd side, where TFLite's SAME padding \
                 and the port's fixed padding part ways, and the port is the reference"
            )));
        }
        let n = shape[0] as isize;
        let first = run(&self.backbone, x)?;
        let second = run(&self.deep, &first)?;
        let maps = [&first, &second];
        // `[N, anchors x values, h, w]` to `[N, h x w x anchors, values]`: channels last, as TFLite
        // lays them out.
        let anchors = |heads: &[Conv; 2], values: usize| -> Result<Tensor> {
            let parts = heads
                .iter()
                .zip(maps)
                .map(|(head, map)| {
                    head.forward(map)?
                        .transpose(&[0, 2, 3, 1])?
                        .reshape(&[n, -1, values as isize])
                })
                .collect::<Result<Vec<_>>>()?;
            Tensor::concat(&[&parts[0], &parts[1]], 1)
        };
        Ok([
            anchors(&self.regressors, COORDS)?,
            anchors(&self.classifiers, 1)?,
        ])
    }

    /// Every tensor as safetensors bytes in the port's names and torch's layouts: what
    /// [`Self::from_safetensors`] reads, and torch's `load_state_dict` on the port's model.
    pub fn to_safetensors(&self) -> Result<Vec<u8>> {
        layers::to_safetensors(self)
    }
}

impl Walk for BlazeFace {
    fn walk(&mut self, f: &mut Visit) {
        for layer in self.backbone.iter_mut().chain(&mut self.deep) {
            layer.visit(f);
        }
        for head in self.classifiers.iter_mut().chain(&mut self.regressors) {
            head.visit(f);
        }
    }
}
