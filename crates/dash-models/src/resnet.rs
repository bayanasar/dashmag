//! ResNet-18, ResNet-34 and ResNet-50 (He et al., 2016) as torchvision defines them, with any
//! number of linear heads on the pooled feature, over [`dash_mag::Tensor`].
//!
//! torchvision's `fc` is one head here: an ImageNet classifier is one head of 1000; a model of
//! several outputs has several. Paths below the heads are torchvision's exactly (`conv1`, `bn1`,
//! `layer1.0.conv1`, `layer2.0.downsample.0`, ...); torchvision's `fc` is this model's `heads.0`,
//! so its checkpoints load with that one name changed.
//!
//! The variants differ only in their blocks: ResNet-18 and ResNet-34 stack basic blocks (two 3x3
//! convolutions), two, two, two, two and three, four, six, three to a stage; ResNet-50 stacks
//! bottlenecks (1x1 down, 3x3, 1x1 up to four times the width), three, four, six, three. Three
//! things pass every shape check and fail on numbers, so they are fixed here:
//! - batch norm uses torch's defaults, eps 1e-5 and momentum 0.1 (MobileNetV3-Small's are 1e-3
//!   and 0.01);
//! - a bottleneck that halves the size does so in its 3x3 convolution, not its first 1x1: the
//!   "v1.5" torchvision has published since its first weights, not the paper's;
//! - a block whose stride is not 1, or whose input is not as wide as its output, adds its input
//!   through a strided 1x1 convolution and batch norm (`downsample`), every other block adds it as
//!   it is; then ReLU, after the sum.
//!
//! Each piece is the gateway's:
//!
//! - convolution: [`dash_mag::ops::conv2d`], padding `(k - 1) / 2` on each side, no bias;
//! - batch norm: [`dash_mag::norm::batch_norm`], in eval mode or in training;
//! - ReLU: [`dash_mag::activation::relu`];
//! - the stem's max pooling, 3x3, stride 2, padding 1: the gateway's pad, slice, reshape,
//!   comparisons and select, each window keeping its first greatest value in row-major order, so
//!   its values are torch's exactly and its gradient goes where torch's goes (the two part only
//!   on a window at the edge whose every input is -inf, and the pooling's input is a ReLU's);
//! - global average pooling before the heads: [`Tensor::mean_axis`] over the spatial axes
//!   flattened into one;
//! - the heads: `x Wᵀ + b`, with torch's `W` `[out, in]` transposed when read.
//!
//! # Training
//!
//! As MobileNetV3-Small: [`ResNet::forward_train`] runs batch norm on the batch's statistics and
//! returns the new running statistics beside the logits, in the order of [`ResNet::running`];
//! [`ResNet::parameters`] and [`ResNet::with_parameters`] give the primals of
//! [`dash_mag::vjp`]. There is no dropout: torchvision's ResNet has none.
//!
//! [`ResNet::init`] draws every convolution and linear weight and bias as torch's layers do by
//! default, uniform in `[-1/sqrt(fan_in), 1/sqrt(fan_in))`, and batch norm's scales 1 and shifts
//! 0. torchvision's constructor goes on to redraw the convolutions from Kaiming's normal
//! distribution; that is not done here, where every draw is the same bits on every side and a
//! normal draw would need a logarithm and a cosine that are not.

use dash_mag::activation::relu;
use dash_mag::norm::{BatchNormOptions, Running};
use dash_mag::ops::{Conv2dOptions, conv2d};
use dash_mag::random::Rng;
use dash_mag::{Error, Result, Tensor};

use crate::layers::{self, Mode, Slot, Visit, Walk, global_average_pool, max_pool2d};
pub use crate::layers::{BatchNorm, Linear, Training};
use crate::tensors::{Draw, Init, Reader, Source};

/// The stem's width, and the first stage's.
const STEM: usize = 64;

/// Which ResNet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Depth {
    R18,
    R34,
    R50,
}

impl Depth {
    pub const ALL: [Depth; 3] = [Depth::R18, Depth::R34, Depth::R50];

    /// torchvision's name for it, which a [`dash_core::ModelSpec`]'s `arch` gives.
    pub fn arch(self) -> &'static str {
        match self {
            Depth::R18 => "resnet18",
            Depth::R34 => "resnet34",
            Depth::R50 => "resnet50",
        }
    }

    /// The variant torchvision names `arch`.
    pub fn from_arch(arch: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.arch() == arch)
    }

    /// Blocks in each of the four stages.
    pub fn blocks(self) -> [usize; 4] {
        match self {
            Depth::R18 => [2, 2, 2, 2],
            Depth::R34 | Depth::R50 => [3, 4, 6, 3],
        }
    }

    /// Whether its blocks are bottlenecks.
    pub fn bottleneck(self) -> bool {
        self == Depth::R50
    }

    /// How many times wider a block's output is than its stage's width: 4 for a bottleneck.
    pub fn expansion(self) -> usize {
        if self.bottleneck() { 4 } else { 1 }
    }

    /// Channels of the pooled feature the heads read: 512, or 2048 for ResNet-50.
    pub fn features(self) -> usize {
        512 * self.expansion()
    }
}

/// Batch norm as torch has it by default.
fn bn_options() -> BatchNormOptions {
    BatchNormOptions::default()
        .with_eps(1e-5)
        .with_momentum(0.1)
}

/// A convolution with no bias, its weight `[out, in, k, k]` at `{path}.weight`, padded by
/// `(k - 1) / 2` on each side, followed by batch norm at `{norm}`.
#[derive(Clone, Debug)]
pub struct ConvBn {
    /// `[out, in, k, k]`.
    pub weight: Tensor,
    pub options: Conv2dOptions,
    pub norm: BatchNorm,
    conv_path: String,
    norm_path: String,
}

impl ConvBn {
    fn read(
        file: &mut impl Source,
        [conv_path, norm_path]: [&str; 2],
        [cin, cout]: [usize; 2],
        kernel: usize,
        stride: usize,
    ) -> Result<Self> {
        let pad = (kernel - 1) / 2;
        Ok(Self {
            weight: file.take(
                &format!("{conv_path}.weight"),
                &[cout, cin, kernel, kernel],
                Init::Uniform {
                    fan_in: cin * kernel * kernel,
                },
            )?,
            options: Conv2dOptions::default()
                .with_stride([stride, stride])
                .with_padding([pad, pad]),
            norm: BatchNorm::read(file, norm_path, cout)?,
            conv_path: conv_path.to_string(),
            norm_path: norm_path.to_string(),
        })
    }

    fn run(&self, x: &Tensor, mode: &mut Mode) -> Result<Tensor> {
        let y = conv2d(x, &self.weight, None, self.options)?;
        self.norm.run(&y, mode, bn_options())
    }

    /// The convolution and batch norm in eval mode, with no activation.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, &mut Mode::Eval)
    }

    fn visit(&mut self, f: &mut Visit) {
        f(
            format!("{}.weight", self.conv_path),
            Slot::Parameter(&mut self.weight),
        );
        self.norm.visit(&self.norm_path, f);
    }
}

/// A basic block (two 3x3 convolutions) or a bottleneck (1x1, 3x3, 1x1), each convolution
/// followed by batch norm and all but the last by ReLU; the input added, through `downsample`
/// where it has one; ReLU after the sum.
#[derive(Clone, Debug)]
pub struct Block {
    /// `conv1` and `bn1`, `conv2` and `bn2`, and in a bottleneck `conv3` and `bn3`.
    pub layers: Vec<ConvBn>,
    /// `downsample.0` and `downsample.1`.
    pub downsample: Option<ConvBn>,
}

impl Block {
    /// The block at `path`, from `input` channels, at its stage's `width`, its first convolution
    /// that strides (a bottleneck's second) moving by `stride`.
    fn read(
        file: &mut impl Source,
        path: &str,
        depth: Depth,
        input: usize,
        width: usize,
        stride: usize,
    ) -> Result<Self> {
        let out = width * depth.expansion();
        // (in, out, kernel, stride) of each convolution.
        let convs = if depth.bottleneck() {
            vec![
                (input, width, 1, 1),
                (width, width, 3, stride),
                (width, out, 1, 1),
            ]
        } else {
            vec![(input, width, 3, stride), (width, width, 3, 1)]
        };
        let layers = convs
            .into_iter()
            .enumerate()
            .map(|(j, (cin, cout, kernel, s))| {
                let (conv, norm) = (
                    format!("{path}.conv{}", j + 1),
                    format!("{path}.bn{}", j + 1),
                );
                ConvBn::read(file, [&conv, &norm], [cin, cout], kernel, s)
            })
            .collect::<Result<Vec<_>>>()?;
        let downsample = if stride != 1 || input != out {
            let (conv, norm) = (
                format!("{path}.downsample.0"),
                format!("{path}.downsample.1"),
            );
            Some(ConvBn::read(file, [&conv, &norm], [input, out], 1, stride)?)
        } else {
            None
        };
        Ok(Self { layers, downsample })
    }

    /// The main path's batch norms run before `downsample`'s, the order of [`ResNet::running`].
    fn run(&self, x: &Tensor, mode: &mut Mode) -> Result<Tensor> {
        let last = self.layers.len() - 1;
        let mut y = x.clone();
        for (j, layer) in self.layers.iter().enumerate() {
            y = layer.run(&y, mode)?;
            if j < last {
                y = relu(&y)?;
            }
        }
        let identity = match &self.downsample {
            Some(d) => d.run(x, mode)?,
            None => x.clone(),
        };
        relu(&y.add(&identity)?)
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, &mut Mode::Eval)
    }

    fn visit(&mut self, f: &mut Visit) {
        for layer in &mut self.layers {
            layer.visit(f);
        }
        if let Some(d) = &mut self.downsample {
            d.visit(f);
        }
    }
}

/// ResNet-18, 34 or 50 with any number of linear heads on the pooled feature.
#[derive(Clone, Debug)]
pub struct ResNet {
    pub depth: Depth,
    /// `conv1`, 7x7, stride 2, and `bn1`; then ReLU and max pooling.
    pub stem: ConvBn,
    /// `layer1` to `layer4`.
    pub stages: [Vec<Block>; 4],
    /// `depth.features()` to each head's width.
    pub heads: Vec<Linear>,
}

impl ResNet {
    /// The model with one head per entry of `heads`, as wide as it says, in that order, from
    /// safetensors bytes in torch's names and layouts. Refuses a file that misses a tensor, holds
    /// one the model has no place for, or holds one of another shape.
    pub fn from_safetensors(depth: Depth, heads: &[usize], bytes: &[u8]) -> Result<Self> {
        let mut file = Reader::new(bytes)?;
        let model = Self::build(&mut file, depth, heads)?;
        file.finish()?;
        Ok(model)
    }

    /// The model with one head per entry of `heads`, every tensor drawn from `rng` in the order
    /// the model is built, as the module's description says.
    pub fn init(depth: Depth, heads: &[usize], rng: &mut Rng) -> Result<Self> {
        Self::build(&mut Draw(rng), depth, heads)
    }

    fn build(file: &mut impl Source, depth: Depth, heads: &[usize]) -> Result<Self> {
        let stem = ConvBn::read(file, ["conv1", "bn1"], [3, STEM], 7, 2)?;
        let mut input = STEM;
        let mut stages: [Vec<Block>; 4] = Default::default();
        for (i, stage) in stages.iter_mut().enumerate() {
            let width = STEM << i;
            for b in 0..depth.blocks()[i] {
                let stride = if i > 0 && b == 0 { 2 } else { 1 };
                let path = format!("layer{}.{b}", i + 1);
                stage.push(Block::read(file, &path, depth, input, width, stride)?);
                input = width * depth.expansion();
            }
        }
        let heads = heads
            .iter()
            .enumerate()
            .map(|(k, &n)| Linear::read(file, &format!("heads.{k}"), depth.features(), n))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            depth,
            stem,
            stages,
            heads,
        })
    }

    /// Every parameter, the tensors training changes, with the name torch's file gives it, in a
    /// fixed order: the stem's, each block's (its convolutions and batch norms in order, then
    /// `downsample`'s), the heads'. A linear weight is held `[in, out]`, the transpose of the
    /// tensor of that name in the file.
    pub fn parameters(&self) -> Vec<(String, Tensor)> {
        layers::parameters(self)
    }

    /// The model with each parameter replaced by the tensor at its place in `values`, in the
    /// order of [`Self::parameters`]: inside [`dash_mag::vjp`], the primals. Refuses another number
    /// of tensors or another shape.
    pub fn with_parameters(&self, values: &[Tensor]) -> Result<Self> {
        layers::with_parameters(self, values)
    }

    /// Each batch norm's running statistics, in the model's order.
    pub fn running(&self) -> Vec<Running> {
        layers::running(self)
    }

    /// Puts back each batch norm's running statistics, as [`Training::running`] gives them.
    /// Refuses another number of them or another shape.
    pub fn set_running(&mut self, stats: &[Running]) -> Result<()> {
        layers::set_running(self, stats)
    }

    fn pooled(&self, x: &Tensor, mode: &mut Mode) -> Result<Tensor> {
        let mut y = self.run_stem(x, mode)?;
        for block in self.stages.iter().flatten() {
            y = block.run(&y, mode)?;
        }
        global_average_pool(&y)
    }

    fn run_stem(&self, x: &Tensor, mode: &mut Mode) -> Result<Tensor> {
        if x.rank() != 4 || x.shape()[1] != 3 {
            return Err(Error(format!(
                "ResNet: the input is [N, 3, H, W], got {:?}",
                x.shape()
            )));
        }
        let y = relu(&self.stem.run(x, mode)?)?;
        max_pool2d(&y, 3, 2, 1)
    }

    /// The stem in eval mode: the 7x7 convolution, its batch norm, ReLU and the 3x3 max pooling,
    /// what the first block takes, `[N, 64, H / 4, W / 4]` (rounded up) of an NCHW f32 input.
    ///
    /// With [`Block::forward`] over [`Self::stages`] in order and [`Self::forward_heads`] it is
    /// [`Self::forward`] in pieces, the same operations in the same order, so the pieces give its
    /// logits bit for bit: a model run as a chain of parts, one piece each, gives what it gives
    /// run whole.
    pub fn forward_stem(&self, x: &Tensor) -> Result<Tensor> {
        self.run_stem(x, &mut Mode::Eval)
    }

    /// The heads in eval mode on the last block's output, `[N, C, H, W]`: its global average
    /// pooling, then one `[N, width]` tensor of logits per head, in the order the heads were
    /// given. See [`Self::forward_stem`].
    pub fn forward_heads(&self, y: &Tensor) -> Result<Vec<Tensor>> {
        let features = self.depth.features();
        if y.rank() != 4 || y.shape()[1] != features {
            return Err(Error(format!(
                "ResNet: the heads take the last block's [N, {features}, H, W], got {:?}",
                y.shape()
            )));
        }
        let z = global_average_pool(y)?;
        self.heads.iter().map(|h| h.forward(&z)).collect()
    }

    /// The pooled feature, `[N, depth.features()]`, of an NCHW f32 input normalised as the
    /// weights were trained, in eval mode.
    pub fn features(&self, x: &Tensor) -> Result<Tensor> {
        self.pooled(x, &mut Mode::Eval)
    }

    /// One `[N, width]` tensor of logits per head, in the order the heads were given, in eval mode.
    pub fn forward(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        let z = self.features(x)?;
        self.heads.iter().map(|h| h.forward(&z)).collect()
    }

    /// The logits in training, batch norm on the batch's statistics. Returns the new running
    /// statistics beside the logits; the model keeps its own.
    pub fn forward_train(&self, x: &Tensor) -> Result<Training> {
        let mut mode = Mode::Train(Vec::new());
        let z = self.pooled(x, &mut mode)?;
        let logits = self
            .heads
            .iter()
            .map(|h| h.forward(&z))
            .collect::<Result<Vec<_>>>()?;
        Ok(Training {
            logits,
            running: mode.into_running(),
        })
    }

    /// Every tensor as safetensors bytes in torch's names and layouts, the linear weights
    /// `[out, in]`: what [`Self::from_safetensors`] reads, and torch's `load_state_dict` (less the
    /// `num_batches_tracked` counters, and with `fc` for `heads.0`).
    pub fn to_safetensors(&self) -> Result<Vec<u8>> {
        layers::to_safetensors(self)
    }
}

impl Walk for ResNet {
    fn walk(&mut self, f: &mut Visit) {
        self.stem.visit(f);
        for block in self.stages.iter_mut().flatten() {
            block.visit(f);
        }
        for (k, head) in self.heads.iter_mut().enumerate() {
            head.visit(&format!("heads.{k}"), f);
        }
    }
}
