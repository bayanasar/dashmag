//! MobileNetV3-Small (Howard et al., 2019) as torchvision defines it, with any number of linear
//! heads on the pooled feature, over [`dash_mag::Tensor`].
//!
//! torchvision's classifier is `Linear(576, 1024)`, Hardswish, Dropout, `Linear(1024, n)`. Here
//! the first linear layer is the shared `neck` and each output is one of `heads`: an ImageNet
//! classifier is one head of 1000; a multi-attribute model is several. Paths below the classifier
//! are torchvision's exactly; torchvision's `classifier.0` and `classifier.3` are this model's
//! `neck.0` and `heads.0`.
//!
//! Three constants pass every shape check and fail on numbers, so they are fixed here:
//! - batch norm uses eps 1e-3 and momentum 0.01 (torchvision's `partial(nn.BatchNorm2d,
//!   eps=0.001, momentum=0.01)`), not 1e-5 and 0.1;
//! - hard sigmoid is `relu6(x + 3) / 6`: slope 1/6, not the 0.2 of ONNX's HardSigmoid;
//! - squeeze-and-excitation widths are `make_divisible(c / 4, 8)`, not `c / 4`.
//!
//! Each piece is the gateway's:
//!
//! - convolution: [`dash_mag::ops::conv2d`], padding `(k - 1) / 2` on each side, the depthwise
//!   ones with as many groups as channels, no bias but in squeeze-and-excitation;
//! - batch norm: [`dash_mag::norm::batch_norm`], in eval mode or in training;
//! - the activations: [`dash_mag::activation`], `hard_sigmoid` in Burn's arithmetic
//!   (`x · (1/6) + 1/2`, held to `[0, 1]`);
//! - global average pooling, in each squeeze-and-excitation and before the neck:
//!   [`Tensor::mean_axis`] over the spatial axes flattened into one;
//! - the linear layers: `x Wᵀ + b`, with torch's `W` `[out, in]` transposed when read;
//! - dropout after the neck, in training: [`dash_mag::dropout`], from a mask the caller draws.
//!
//! On Flex its logits are those of the Burn module it replaced, bit for bit, as they were held to
//! be until that module was removed; `tests/mobilenet_v3.rs` holds them to a fingerprint recorded
//! then.
//!
//! # Training
//!
//! [`MobileNetV3Small::forward_train`] runs batch norm on the batch's statistics and returns the
//! new running statistics beside the logits, in the order of [`MobileNetV3Small::running`]; the
//! caller puts them back with [`MobileNetV3Small::set_running`] after the step. The running
//! variance is the unbiased one, as torch keeps it. Inside [`dash_mag::vjp`] the parameters are
//! the primals: [`MobileNetV3Small::parameters`] lists them, and
//! [`MobileNetV3Small::with_parameters`] gives the model with each replaced.

use dash_mag::activation::{hard_sigmoid, hard_swish, relu};
use dash_mag::dropout::dropout;
use dash_mag::norm::{BatchNormOptions, Running, batch_norm};
use dash_mag::ops::{Conv2dOptions, conv2d};
use dash_mag::random::Rng;
use dash_mag::{Error, Result, Tensor};
use safetensors::tensor::{Dtype, TensorView};

use crate::tensors::{Draw, Init, Reader, Source};

pub(crate) const BN_EPS: f64 = 1e-3;
pub(crate) const BN_MOMENTUM: f64 = 0.01;
/// Width of the shared layer between the pooled feature and the heads.
pub const NECK: usize = 1024;
/// Channels of the pooled feature the neck reads.
pub const FEATURES: usize = 576;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Act {
    Relu,
    HardSwish,
    None,
}

/// One row of torchvision's `_mobilenet_v3_conf("mobilenet_v3_small")`, at width 1.0.
pub(crate) struct Bneck {
    pub(crate) input: usize,
    pub(crate) kernel: usize,
    pub(crate) expanded: usize,
    pub(crate) out: usize,
    pub(crate) se: bool,
    pub(crate) act: Act,
    pub(crate) stride: usize,
}

const fn bneck(
    input: usize,
    kernel: usize,
    expanded: usize,
    out: usize,
    se: bool,
    act: Act,
    stride: usize,
) -> Bneck {
    Bneck {
        input,
        kernel,
        expanded,
        out,
        se,
        act,
        stride,
    }
}

pub(crate) const SMALL: [Bneck; 11] = [
    bneck(16, 3, 16, 16, true, Act::Relu, 2),
    bneck(16, 3, 72, 24, false, Act::Relu, 2),
    bneck(24, 3, 88, 24, false, Act::Relu, 1),
    bneck(24, 5, 96, 40, true, Act::HardSwish, 2),
    bneck(40, 5, 240, 40, true, Act::HardSwish, 1),
    bneck(40, 5, 240, 40, true, Act::HardSwish, 1),
    bneck(40, 5, 120, 48, true, Act::HardSwish, 1),
    bneck(48, 5, 144, 48, true, Act::HardSwish, 1),
    bneck(48, 5, 288, 96, true, Act::HardSwish, 2),
    bneck(96, 5, 576, 96, true, Act::HardSwish, 1),
    bneck(96, 5, 576, 96, true, Act::HardSwish, 1),
];

/// torchvision's `_make_divisible`: round to the nearest multiple of `divisor`, at least
/// `divisor`, and never more than 10% below `v`.
pub fn make_divisible(v: usize, divisor: usize) -> usize {
    let rounded = ((v + divisor / 2) / divisor * divisor).max(divisor);
    if (rounded as f64) < 0.9 * v as f64 {
        rounded + divisor
    } else {
        rounded
    }
}

impl Act {
    fn apply(self, x: Tensor) -> Result<Tensor> {
        match self {
            Act::Relu => relu(&x),
            Act::HardSwish => hard_swish(&x),
            Act::None => Ok(x),
        }
    }
}

/// How batch norm runs in a forward pass.
enum Mode {
    /// On the running statistics.
    Eval,
    /// On the batch's statistics, the new running statistics collected in the model's order.
    Train(Vec<Running>),
}

/// What a walk over the model's tensors meets, with the name it has in torch's file.
enum Slot<'a> {
    /// A parameter.
    Parameter(&'a mut Tensor),
    /// A batch norm's running statistics, named by the batch norm's path.
    Running(&'a mut Running),
}

type Visit<'f> = dyn FnMut(String, Slot<'_>) + 'f;

/// Batch norm's parameters and running statistics.
#[derive(Clone, Debug)]
pub struct BatchNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub running: Running,
}

impl BatchNorm {
    fn read(file: &mut impl Source, path: &str, channels: usize) -> Result<Self> {
        let mut take = |name: &str, init| file.take(&format!("{path}.{name}"), &[channels], init);
        Ok(Self {
            weight: take("weight", Init::Ones)?,
            bias: take("bias", Init::Zeros)?,
            running: Running {
                mean: take("running_mean", Init::Zeros)?,
                var: take("running_var", Init::Ones)?,
            },
        })
    }

    fn forward(&self, x: &Tensor, mode: &mut Mode) -> Result<Tensor> {
        let options = BatchNormOptions::default()
            .with_eps(BN_EPS)
            .with_momentum(BN_MOMENTUM);
        let training = matches!(mode, Mode::Train(_));
        let y = batch_norm(
            x,
            Some(&self.weight),
            Some(&self.bias),
            Some(&self.running),
            training,
            options,
        )?;
        if let Mode::Train(stats) = mode {
            stats.push(
                y.running
                    .ok_or_else(|| Error("batch_norm gave no running statistics".into()))?,
            );
        }
        Ok(y.out)
    }

    fn visit(&mut self, path: &str, f: &mut Visit) {
        f(format!("{path}.weight"), Slot::Parameter(&mut self.weight));
        f(format!("{path}.bias"), Slot::Parameter(&mut self.bias));
        f(path.to_string(), Slot::Running(&mut self.running));
    }
}

/// Convolution, batch norm, activation: torchvision's `Conv2dNormActivation`, its parameters at
/// `.0.weight` and `.1.*`.
#[derive(Clone, Debug)]
pub struct ConvBnAct {
    /// `[out, in / groups, k, k]`.
    pub weight: Tensor,
    pub options: Conv2dOptions,
    pub norm: BatchNorm,
    act: Act,
}

impl ConvBnAct {
    #[allow(clippy::too_many_arguments)]
    fn read(
        file: &mut impl Source,
        path: &str,
        channels: [usize; 2],
        kernel: usize,
        stride: usize,
        groups: usize,
        act: Act,
    ) -> Result<Self> {
        let [cin, cout] = channels;
        let pad = (kernel - 1) / 2;
        let fan_in = cin / groups * kernel * kernel;
        Ok(Self {
            weight: file.take(
                &format!("{path}.0.weight"),
                &[cout, cin / groups, kernel, kernel],
                Init::Uniform { fan_in },
            )?,
            options: Conv2dOptions::default()
                .with_stride([stride, stride])
                .with_padding([pad, pad])
                .with_groups(groups),
            norm: BatchNorm::read(file, &format!("{path}.1"), cout)?,
            act,
        })
    }

    fn run(&self, x: &Tensor, mode: &mut Mode) -> Result<Tensor> {
        let y = conv2d(x, &self.weight, None, self.options)?;
        self.act.apply(self.norm.forward(&y, mode)?)
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, &mut Mode::Eval)
    }

    fn visit(&mut self, path: &str, f: &mut Visit) {
        f(
            format!("{path}.0.weight"),
            Slot::Parameter(&mut self.weight),
        );
        self.norm.visit(&format!("{path}.1"), f);
    }
}

/// The mean over each channel's `H x W` values, `[N, C, H, W]` to `[N, C]`.
///
/// The values are an axis of their own before an axis of 1, `[N, C, H x W, 1]`, not the last
/// axis: Flex then adds each channel's values one after another and divides by their count, as
/// its `adaptive_avg_pool2d` does (the pool of the Burn module this model replaced), where over
/// the last axis it would add them in SIMD lanes, in another order. Other devices reduce as they
/// do either way.
fn global_average_pool(x: &Tensor) -> Result<Tensor> {
    let s = x.shape();
    x.reshape(&[s[0] as isize, s[1] as isize, -1, 1])?
        .mean_axis(2, false)?
        .squeeze(-1)
}

/// Squeeze-and-excitation: pool, 1x1 convolution down, ReLU, 1x1 convolution up, hard sigmoid,
/// and the input scaled by it per channel.
#[derive(Clone, Debug)]
pub struct SqueezeExcitation {
    /// `[squeeze, channels, 1, 1]` and `[squeeze]`.
    pub fc1: (Tensor, Tensor),
    /// `[channels, squeeze, 1, 1]` and `[channels]`.
    pub fc2: (Tensor, Tensor),
}

impl SqueezeExcitation {
    fn read(file: &mut impl Source, path: &str, channels: usize, squeeze: usize) -> Result<Self> {
        let mut conv = |name: &str, cin: usize, cout: usize| -> Result<(Tensor, Tensor)> {
            let init = Init::Uniform { fan_in: cin };
            Ok((
                file.take(&format!("{path}.{name}.weight"), &[cout, cin, 1, 1], init)?,
                file.take(&format!("{path}.{name}.bias"), &[cout], init)?,
            ))
        };
        Ok(Self {
            fc1: conv("fc1", channels, squeeze)?,
            fc2: conv("fc2", squeeze, channels)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let options = Conv2dOptions::default();
        let scale = global_average_pool(x)?.expand_dims(-1)?.expand_dims(-1)?;
        let scale = relu(&conv2d(&scale, &self.fc1.0, Some(&self.fc1.1), options)?)?;
        let scale = conv2d(&scale, &self.fc2.0, Some(&self.fc2.1), options)?;
        x.mul(&hard_sigmoid(&scale)?)
    }

    fn visit(&mut self, path: &str, f: &mut Visit) {
        for (name, (weight, bias)) in [("fc1", &mut self.fc1), ("fc2", &mut self.fc2)] {
            f(format!("{path}.{name}.weight"), Slot::Parameter(weight));
            f(format!("{path}.{name}.bias"), Slot::Parameter(bias));
        }
    }
}

/// One layer of an inverted residual block's `block`.
// The network holds a few dozen of these, built once.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum Layer {
    Conv(ConvBnAct),
    Se(SqueezeExcitation),
}

/// An inverted residual block: expand (where wider), depthwise, squeeze-and-excitation (where it
/// has one), project; the input added where the stride is 1 and the widths agree.
#[derive(Clone, Debug)]
pub struct InvertedResidual {
    pub block: Vec<Layer>,
    pub residual: bool,
}

impl InvertedResidual {
    fn read(file: &mut impl Source, path: &str, c: &Bneck) -> Result<Self> {
        let mut block = Vec::new();
        let at = |i: usize| format!("{path}.block.{i}");
        if c.expanded != c.input {
            let layer = ConvBnAct::read(file, &at(0), [c.input, c.expanded], 1, 1, 1, c.act)?;
            block.push(Layer::Conv(layer));
        }
        let depthwise = ConvBnAct::read(
            file,
            &at(block.len()),
            [c.expanded, c.expanded],
            c.kernel,
            c.stride,
            c.expanded,
            c.act,
        )?;
        block.push(Layer::Conv(depthwise));
        if c.se {
            let squeeze = make_divisible(c.expanded / 4, 8);
            let se = SqueezeExcitation::read(file, &at(block.len()), c.expanded, squeeze)?;
            block.push(Layer::Se(se));
        }
        let project = ConvBnAct::read(
            file,
            &at(block.len()),
            [c.expanded, c.out],
            1,
            1,
            1,
            Act::None,
        )?;
        block.push(Layer::Conv(project));
        Ok(Self {
            block,
            residual: c.stride == 1 && c.input == c.out,
        })
    }

    fn run(&self, x: &Tensor, mode: &mut Mode) -> Result<Tensor> {
        let mut y = x.clone();
        for layer in &self.block {
            y = match layer {
                Layer::Conv(m) => m.run(&y, mode)?,
                Layer::Se(m) => m.forward(&y)?,
            };
        }
        if self.residual { y.add(x) } else { Ok(y) }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, &mut Mode::Eval)
    }

    fn visit(&mut self, path: &str, f: &mut Visit) {
        for (j, layer) in self.block.iter_mut().enumerate() {
            let at = format!("{path}.block.{j}");
            match layer {
                Layer::Conv(m) => m.visit(&at, f),
                Layer::Se(m) => m.visit(&at, f),
            }
        }
    }
}

/// One entry of `features`: the stem and the last layer are a single [`ConvBnAct`], the eleven
/// between are inverted residual blocks.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum Feature {
    Conv(ConvBnAct),
    Block(InvertedResidual),
}

/// A linear layer, `x W + b`: torch's `weight` `[out, in]` held transposed, as Burn's `Linear`
/// holds it.
///
/// Transposed once when read, on the host, rather than on each call: on Flex a product against
/// a transposed view sums in another order than against the same values laid out `[in, out]`,
/// and only the latter gave the bits of the Burn module this model replaced.
#[derive(Clone, Debug)]
pub struct Linear {
    /// `[in, out]`.
    pub weight_t: Tensor,
    /// `[out]`.
    pub bias: Tensor,
}

/// `values`, `[rows, cols]` row-major, laid out `[cols, rows]`.
fn transposed(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; values.len()];
    for (r, row) in values.chunks_exact(cols).enumerate() {
        for (c, &v) in row.iter().enumerate() {
            out[c * rows + r] = v;
        }
    }
    out
}

impl Linear {
    fn read(file: &mut impl Source, path: &str, inp: usize, out: usize) -> Result<Self> {
        let init = Init::Uniform { fan_in: inp };
        let weight = file
            .take(&format!("{path}.weight"), &[out, inp], init)?
            .to_f32()?;
        Ok(Self {
            weight_t: Tensor::from_f32(&transposed(&weight, out, inp), &[inp, out])?,
            bias: file.take(&format!("{path}.bias"), &[out], init)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.matmul(&self.weight_t)?.add(&self.bias)
    }

    /// The weight is named as torch names it, and held `[in, out]`.
    fn visit(&mut self, path: &str, f: &mut Visit) {
        f(
            format!("{path}.weight"),
            Slot::Parameter(&mut self.weight_t),
        );
        f(format!("{path}.bias"), Slot::Parameter(&mut self.bias));
    }
}

/// What a forward pass in training gives.
#[derive(Clone, Debug)]
pub struct Training {
    /// One `[N, width]` tensor of logits per head, in the order the heads were given.
    pub logits: Vec<Tensor>,
    /// Each batch norm's new running statistics, in the order of [`MobileNetV3Small::running`].
    pub running: Vec<Running>,
}

/// MobileNetV3-Small with any number of linear heads on a shared neck.
#[derive(Clone, Debug)]
pub struct MobileNetV3Small {
    pub features: Vec<Feature>,
    /// `FEATURES` to `NECK`, followed by hard swish (and, in training, dropout).
    pub neck: Linear,
    pub heads: Vec<Linear>,
}

impl MobileNetV3Small {
    /// The model with one head per entry of `heads`, as wide as it says, in that order, from
    /// safetensors bytes in torch's names and layouts (the module's description). Refuses a file
    /// that misses a tensor, holds one the model has no place for, or holds one of another shape.
    pub fn from_safetensors(heads: &[usize], bytes: &[u8]) -> Result<Self> {
        let mut file = Reader::new(bytes)?;
        let model = Self::build(&mut file, heads)?;
        file.finish()?;
        Ok(model)
    }

    /// The model with one head per entry of `heads`, every tensor drawn from `rng` in the order
    /// the model is built, as Burn's initialisers for these layers draw them (torch's defaults
    /// too): convolution and linear weights and biases uniform in
    /// `[-1/sqrt(fan_in), 1/sqrt(fan_in))`, each value drawn in f64 and rounded once to f32; batch
    /// norm's scales and running variances 1, its shifts and running means 0. The same seed gives
    /// the same bits on every side.
    pub fn init(heads: &[usize], rng: &mut Rng) -> Result<Self> {
        Self::build(&mut Draw(rng), heads)
    }

    fn build(file: &mut impl Source, heads: &[usize]) -> Result<Self> {
        let mut features = vec![Feature::Conv(ConvBnAct::read(
            file,
            "features.0",
            [3, 16],
            3,
            2,
            1,
            Act::HardSwish,
        )?)];
        for (i, c) in SMALL.iter().enumerate() {
            let block = InvertedResidual::read(file, &format!("features.{}", i + 1), c)?;
            features.push(Feature::Block(block));
        }
        features.push(Feature::Conv(ConvBnAct::read(
            file,
            &format!("features.{}", SMALL.len() + 1),
            [96, FEATURES],
            1,
            1,
            1,
            Act::HardSwish,
        )?));
        let neck = Linear::read(file, "neck.0", FEATURES, NECK)?;
        let heads = heads
            .iter()
            .enumerate()
            .map(|(k, &n)| Linear::read(file, &format!("heads.{k}"), NECK, n))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            features,
            neck,
            heads,
        })
    }

    fn visit(&mut self, f: &mut Visit) {
        for (i, feature) in self.features.iter_mut().enumerate() {
            let at = format!("features.{i}");
            match feature {
                Feature::Conv(m) => m.visit(&at, f),
                Feature::Block(m) => m.visit(&at, f),
            }
        }
        self.neck.visit("neck.0", f);
        for (k, head) in self.heads.iter_mut().enumerate() {
            head.visit(&format!("heads.{k}"), f);
        }
    }

    /// Every parameter, the tensors training changes, with the name torch's file gives it, in a
    /// fixed order: the convolutions' weights, batch norm's scales and shifts, the squeeze layers'
    /// weights and biases, the neck's and the heads'. A linear weight is held `[in, out]`, the
    /// transpose of the tensor of that name in the file.
    pub fn parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        self.clone().visit(&mut |name, slot| {
            if let Slot::Parameter(t) = slot {
                out.push((name, t.clone()));
            }
        });
        out
    }

    /// The model with each parameter replaced by the tensor at its place in `values`, in the
    /// order of [`Self::parameters`]: inside [`dash_mag::vjp`], the primals. Refuses another number
    /// of tensors or another shape.
    pub fn with_parameters(&self, values: &[Tensor]) -> Result<Self> {
        let mut model = self.clone();
        let mut next = values.iter();
        let mut wrong = None;
        model.visit(&mut |name, slot| {
            if let Slot::Parameter(t) = slot {
                match next.next() {
                    Some(v) if v.shape() == t.shape() => *t = v.clone(),
                    Some(v) => {
                        wrong.get_or_insert(format!(
                            "{name} is {:?}, given {:?}",
                            t.shape(),
                            v.shape()
                        ));
                    }
                    None => {
                        wrong.get_or_insert(format!("no tensor for {name}"));
                    }
                }
            }
        });
        if next.next().is_some() {
            wrong.get_or_insert("more tensors than parameters".to_string());
        }
        match wrong {
            Some(why) => Err(Error(format!("with_parameters: {why}"))),
            None => Ok(model),
        }
    }

    /// Each batch norm's running statistics, in the model's order.
    pub fn running(&self) -> Vec<Running> {
        let mut out = Vec::new();
        self.clone().visit(&mut |_, slot| {
            if let Slot::Running(r) = slot {
                out.push(r.clone());
            }
        });
        out
    }

    /// Puts back each batch norm's running statistics, as [`Training::running`] gives them.
    /// Refuses another number of them or another shape.
    pub fn set_running(&mut self, stats: &[Running]) -> Result<()> {
        let mut next = stats.iter();
        let mut wrong = None;
        let mut model = self.clone();
        model.visit(&mut |name, slot| {
            if let Slot::Running(r) = slot {
                match next.next() {
                    Some(s)
                        if s.mean.shape() == r.mean.shape() && s.var.shape() == r.var.shape() =>
                    {
                        *r = s.clone();
                    }
                    _ => {
                        wrong.get_or_insert(format!(
                            "no running statistics of its shape for {name}"
                        ));
                    }
                }
            }
        });
        if next.next().is_some() {
            wrong.get_or_insert("more running statistics than batch norms".to_string());
        }
        match wrong {
            Some(why) => Err(Error(format!("set_running: {why}"))),
            None => {
                *self = model;
                Ok(())
            }
        }
    }

    fn pooled(&self, x: &Tensor, mode: &mut Mode) -> Result<Tensor> {
        if x.rank() != 4 || x.shape()[1] != 3 {
            return Err(Error(format!(
                "MobileNetV3Small: the input is [N, 3, H, W], got {:?}",
                x.shape()
            )));
        }
        let mut x = x.clone();
        for feature in &self.features {
            x = match feature {
                Feature::Conv(m) => m.run(&x, mode)?,
                Feature::Block(m) => m.run(&x, mode)?,
            };
        }
        global_average_pool(&x)
    }

    /// The pooled feature, `[N, FEATURES]`, of an NCHW f32 input normalised as the weights were
    /// trained, in eval mode.
    pub fn features(&self, x: &Tensor) -> Result<Tensor> {
        self.pooled(x, &mut Mode::Eval)
    }

    /// One `[N, width]` tensor of logits per head, in the order the heads were given, in eval mode.
    pub fn forward(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        let z = hard_swish(&self.neck.forward(&self.features(x)?)?)?;
        self.heads.iter().map(|h| h.forward(&z)).collect()
    }

    /// The logits in training: batch norm on the batch's statistics, and, where `dropout` gives a
    /// mask `[N, NECK]` of 0 and 1 and the probability `p` it was drawn with, dropout after the
    /// neck. Returns the new running statistics beside the logits; the model keeps its own.
    pub fn forward_train(
        &self,
        x: &Tensor,
        dropout_mask: Option<(&Tensor, f64)>,
    ) -> Result<Training> {
        let mut mode = Mode::Train(Vec::new());
        let z = hard_swish(&self.neck.forward(&self.pooled(x, &mut mode)?)?)?;
        let z = match dropout_mask {
            Some((keep, p)) => dropout(&z, keep, p)?,
            None => z,
        };
        let logits = self
            .heads
            .iter()
            .map(|h| h.forward(&z))
            .collect::<Result<Vec<_>>>()?;
        let Mode::Train(running) = mode else {
            unreachable!("the mode is set to training above")
        };
        Ok(Training { logits, running })
    }

    /// Every tensor as safetensors bytes in torch's names and layouts, the linear weights
    /// `[out, in]`: what [`Self::from_safetensors`] reads, and torch's `load_state_dict` (less the
    /// `num_batches_tracked` counters).
    pub fn to_safetensors(&self) -> Result<Vec<u8>> {
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut failed = None;
        let mut read = |name: String, t: &Tensor| match t.to_f32() {
            Ok(v) => tensors.push((name, t.shape(), v)),
            Err(e) => {
                failed.get_or_insert(e);
            }
        };
        self.clone().visit(&mut |name, slot| match slot {
            Slot::Parameter(t) => read(name, t),
            Slot::Running(r) => {
                read(format!("{name}.running_mean"), &r.mean);
                read(format!("{name}.running_var"), &r.var);
            }
        });
        if let Some(e) = failed {
            return Err(e);
        }
        // The linear weights back to torch's `[out, in]`.
        for (_, shape, values) in &mut tensors {
            if shape.len() == 2 {
                let [inp, out] = [shape[0], shape[1]];
                *values = transposed(values, inp, out);
                *shape = vec![out, inp];
            }
        }
        let bytes: Vec<Vec<u8>> = tensors
            .iter()
            .map(|(_, _, v)| v.iter().flat_map(|x| x.to_le_bytes()).collect())
            .collect();
        let views = tensors
            .iter()
            .zip(&bytes)
            .map(|((name, shape, _), b)| {
                TensorView::new(Dtype::F32, shape.clone(), b)
                    .map(|view| (name.clone(), view))
                    .map_err(|e| Error(format!("{name}: {e}")))
            })
            .collect::<Result<Vec<_>>>()?;
        safetensors::serialize(views, None).map_err(|e| Error(e.to_string()))
    }
}
