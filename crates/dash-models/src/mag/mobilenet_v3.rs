//! MobileNetV3-Small (Howard et al., 2019) as torchvision defines it, with any number of linear
//! heads on the pooled feature, over [`dash_mag::Tensor`].
//!
//! The architecture is the Burn module's ([`crate::mobilenet_v3`]): the same table of blocks, the
//! same constants (batch norm's eps of 1e-3, the squeeze widths `make_divisible(c / 4, 8)`), the
//! same names, `neck.0` and `heads.N` where torchvision has `classifier.0` and `classifier.3`. Each
//! piece is the gateway's:
//!
//! - convolution: [`dash_mag::ops::conv2d`], padding `(k - 1) / 2` on each side, the depthwise
//!   ones with as many groups as channels, no bias but in squeeze-and-excitation;
//! - batch norm: [`dash_mag::norm::batch_norm`] in eval mode;
//! - the activations: [`dash_mag::activation`], `hard_sigmoid` in Burn's arithmetic;
//! - global average pooling, in each squeeze-and-excitation and before the neck:
//!   [`Tensor::mean_axis`] over the spatial axes flattened into one;
//! - the linear layers: `x Wᵀ + b`, with torch's `W` `[out, in]` transposed when read.
//!
//! On Flex its logits are the Burn module's bit for bit from the same weights
//! (`tests/mag.rs`).

use dash_mag::activation::{hard_sigmoid, hard_swish, relu};
use dash_mag::norm::{BatchNormOptions, Running, batch_norm};
use dash_mag::ops::{Conv2dOptions, conv2d};
use dash_mag::{Error, Result, Tensor};

use super::Reader;
use crate::mobilenet_v3::{Act, BN_EPS, Bneck, FEATURES, NECK, SMALL, make_divisible};

impl Act {
    fn apply(self, x: Tensor) -> Result<Tensor> {
        match self {
            Act::Relu => relu(&x),
            Act::HardSwish => hard_swish(&x),
            Act::None => Ok(x),
        }
    }
}

/// Batch norm's parameters and running statistics, for eval mode.
#[derive(Clone, Debug)]
pub struct BatchNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub running: Running,
}

impl BatchNorm {
    fn read(file: &mut Reader, path: &str, channels: usize) -> Result<Self> {
        let mut take = |name: &str| file.take(&format!("{path}.{name}"), &[channels]);
        Ok(Self {
            weight: take("weight")?,
            bias: take("bias")?,
            running: Running {
                mean: take("running_mean")?,
                var: take("running_var")?,
            },
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let options = BatchNormOptions::default().with_eps(BN_EPS);
        let y = batch_norm(
            x,
            Some(&self.weight),
            Some(&self.bias),
            Some(&self.running),
            false,
            options,
        )?;
        Ok(y.out)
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
        file: &mut Reader,
        path: &str,
        channels: [usize; 2],
        kernel: usize,
        stride: usize,
        groups: usize,
        act: Act,
    ) -> Result<Self> {
        let [cin, cout] = channels;
        let pad = (kernel - 1) / 2;
        Ok(Self {
            weight: file.take(
                &format!("{path}.0.weight"),
                &[cout, cin / groups, kernel, kernel],
            )?,
            options: Conv2dOptions::default()
                .with_stride([stride, stride])
                .with_padding([pad, pad])
                .with_groups(groups),
            norm: BatchNorm::read(file, &format!("{path}.1"), cout)?,
            act,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = conv2d(x, &self.weight, None, self.options)?;
        self.act.apply(self.norm.forward(&y)?)
    }
}

/// The mean over each channel's `H x W` values, `[N, C, H, W]` to `[N, C]`.
///
/// The values are an axis of their own before an axis of 1, `[N, C, H x W, 1]`, not the last
/// axis: Flex then adds each channel's values one after another and divides by their count, as
/// its `adaptive_avg_pool2d` (the Burn module's pool) does, where over the last axis it would
/// add them in SIMD lanes, in another order. Other devices reduce as they do either way.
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
    fn read(file: &mut Reader, path: &str, channels: usize, squeeze: usize) -> Result<Self> {
        let mut conv = |name: &str, cin: usize, cout: usize| -> Result<(Tensor, Tensor)> {
            Ok((
                file.take(&format!("{path}.{name}.weight"), &[cout, cin, 1, 1])?,
                file.take(&format!("{path}.{name}.bias"), &[cout])?,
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
}

/// One layer of an inverted residual block's `block`.
// The network holds a few dozen of these, built once, as the Burn module's enums do.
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
    fn read(file: &mut Reader, path: &str, c: &Bneck) -> Result<Self> {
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

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut y = x.clone();
        for layer in &self.block {
            y = match layer {
                Layer::Conv(m) => m.forward(&y)?,
                Layer::Se(m) => m.forward(&y)?,
            };
        }
        if self.residual { y.add(x) } else { Ok(y) }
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
/// and only the latter gives the Burn module's bits.
#[derive(Clone, Debug)]
pub struct Linear {
    /// `[in, out]`.
    pub weight_t: Tensor,
    /// `[out]`.
    pub bias: Tensor,
}

impl Linear {
    fn read(file: &mut Reader, path: &str, inp: usize, out: usize) -> Result<Self> {
        let weight = file
            .take(&format!("{path}.weight"), &[out, inp])?
            .to_f32()?;
        let mut transposed = vec![0f32; weight.len()];
        for (o, row) in weight.chunks_exact(inp).enumerate() {
            for (i, &w) in row.iter().enumerate() {
                transposed[i * out + o] = w;
            }
        }
        Ok(Self {
            weight_t: Tensor::from_f32(&transposed, &[inp, out])?,
            bias: file.take(&format!("{path}.bias"), &[out])?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.matmul(&self.weight_t)?.add(&self.bias)
    }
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
        let mut features = vec![Feature::Conv(ConvBnAct::read(
            &mut file,
            "features.0",
            [3, 16],
            3,
            2,
            1,
            Act::HardSwish,
        )?)];
        for (i, c) in SMALL.iter().enumerate() {
            let block = InvertedResidual::read(&mut file, &format!("features.{}", i + 1), c)?;
            features.push(Feature::Block(block));
        }
        features.push(Feature::Conv(ConvBnAct::read(
            &mut file,
            &format!("features.{}", SMALL.len() + 1),
            [96, FEATURES],
            1,
            1,
            1,
            Act::HardSwish,
        )?));
        let neck = Linear::read(&mut file, "neck.0", FEATURES, NECK)?;
        let heads = heads
            .iter()
            .enumerate()
            .map(|(k, &n)| Linear::read(&mut file, &format!("heads.{k}"), NECK, n))
            .collect::<Result<Vec<_>>>()?;
        file.finish()?;
        Ok(Self {
            features,
            neck,
            heads,
        })
    }

    /// The pooled feature, `[N, FEATURES]`, of an NCHW f32 input normalised as the weights were
    /// trained.
    pub fn features(&self, x: &Tensor) -> Result<Tensor> {
        if x.rank() != 4 || x.shape()[1] != 3 {
            return Err(Error(format!(
                "MobileNetV3Small: the input is [N, 3, H, W], got {:?}",
                x.shape()
            )));
        }
        let mut x = x.clone();
        for feature in &self.features {
            x = match feature {
                Feature::Conv(m) => m.forward(&x)?,
                Feature::Block(m) => m.forward(&x)?,
            };
        }
        global_average_pool(&x)
    }

    /// One `[N, width]` tensor of logits per head, in the order the heads were given, in eval mode.
    pub fn forward(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        let z = hard_swish(&self.neck.forward(&self.features(x)?)?)?;
        self.heads.iter().map(|h| h.forward(&z)).collect()
    }
}
