//! The pieces of MediaPipe's Blaze networks (Bazarevsky et al., 2019), the face detector
//! BlazeFace and the landmark models built of the same blocks, over [`dash_mag::Tensor`], each
//! named as a PyTorch port of the TFLite models names it: a `torch.nn.Sequential` of convolutions,
//! activations and BlazeBlocks, every layer at its index.
//!
//! MediaPipe publishes these networks as TFLite files, batch norm folded into the convolutions,
//! so every convolution has a bias and nothing here has running statistics or is trained. Two
//! things pass every shape check and fail on numbers, so they are fixed here:
//! - TFLite's `SAME` padding puts the odd zero after: a 3x3 convolution of stride 2 on an even size
//!   pads none above and one below, a 5x5 one pads one and two, where torch's symmetric padding
//!   would shift every window by a pixel;
//! - a block that halves the size halves its input on the residual path by 2x2 max pooling, and a
//!   block that widens appends zero channels to it, not a 1x1 convolution.
//!
//! Each piece is the gateway's:
//!
//! - convolution: [`dash_mag::ops::conv2d`] with its bias; asymmetric padding as
//!   [`Tensor::pad`] before it;
//! - ReLU: [`dash_mag::activation::relu`]; PReLU: `x` where it is above 0, else `x` times the
//!   channel's slope, the comparison, select and product torch's kernel makes;
//! - the residual's max pooling: the max pooling of [`crate::layers`], exact on every side.

use dash_mag::activation::relu;
use dash_mag::ops::{Conv2dOptions, conv2d};
use dash_mag::{Error, Result, Tensor};

use crate::layers::{Slot, Visit, max_pool2d};
use crate::tensors::{Init, Source};

/// How a convolution pads, as TFLite does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Padding {
    /// `ceil(n / stride)` outputs along each axis, from as many zeros as that takes, half of
    /// them before the input and the odd one after.
    Same,
    /// No zeros: `(n - kernel) / stride + 1` outputs.
    Valid,
}

/// A square convolution with a bias, its weight `[out, in / groups, k, k]` at `{path}.weight` and
/// its bias `[out]` at `{path}.bias`.
#[derive(Clone, Debug)]
pub struct Conv {
    /// `[out, in / groups, k, k]`.
    pub weight: Tensor,
    /// `[out]`.
    pub bias: Tensor,
    pub stride: usize,
    pub groups: usize,
    pub padding: Padding,
    path: String,
}

impl Conv {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read(
        file: &mut impl Source,
        path: &str,
        [cin, cout]: [usize; 2],
        kernel: usize,
        stride: usize,
        groups: usize,
        padding: Padding,
    ) -> Result<Self> {
        let init = Init::Uniform {
            fan_in: cin / groups * kernel * kernel,
        };
        Ok(Self {
            weight: file.take(
                &format!("{path}.weight"),
                &[cout, cin / groups, kernel, kernel],
                init,
            )?,
            bias: file.take(&format!("{path}.bias"), &[cout], init)?,
            stride,
            groups,
            padding,
            path: path.to_string(),
        })
    }

    /// The zeros `Same` adds along an axis of `n`, before and after.
    fn same(&self, n: usize) -> (usize, usize) {
        let (k, s) = (self.weight.shape()[2], self.stride);
        let total = (n.div_ceil(s).saturating_sub(1) * s + k).saturating_sub(n);
        (total / 2, total - total / 2)
    }

    /// Over `[N, C, H, W]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.rank() != 4 {
            return Err(Error(format!(
                "{}: the input is [N, C, H, W], got {:?}",
                self.path,
                x.shape()
            )));
        }
        let mut x = x.clone();
        let mut symmetric = [0, 0];
        if self.padding == Padding::Same {
            for (k, axis) in [2usize, 3].into_iter().enumerate() {
                let (before, after) = self.same(x.shape()[axis]);
                if before == after {
                    symmetric[k] = before;
                } else {
                    x = x.pad(axis as isize, before, after, 0.0)?;
                }
            }
        }
        let options = Conv2dOptions::default()
            .with_stride([self.stride, self.stride])
            .with_padding(symmetric)
            .with_groups(self.groups);
        conv2d(&x, &self.weight, Some(&self.bias), options)
    }

    pub(crate) fn visit(&mut self, f: &mut Visit) {
        f(
            format!("{}.weight", self.path),
            Slot::Parameter(&mut self.weight),
        );
        f(
            format!("{}.bias", self.path),
            Slot::Parameter(&mut self.bias),
        );
    }
}

/// PReLU, a slope for each channel at `{path}.weight`: `x` where it is above 0, else `x` times
/// its channel's slope.
#[derive(Clone, Debug)]
pub struct PRelu {
    /// `[channels]`.
    pub weight: Tensor,
    path: String,
}

impl PRelu {
    pub(crate) fn read(file: &mut impl Source, path: &str, channels: usize) -> Result<Self> {
        Ok(Self {
            // torch's `nn.PReLU` starts at 0.25.
            weight: file.take(&format!("{path}.weight"), &[channels], Init::Full(0.25))?,
            path: path.to_string(),
        })
    }

    /// Over `[N, C, H, W]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let slope = self.weight.reshape(&[1, -1, 1, 1])?;
        let zero = Tensor::scalar(0.0, x.dtype())?;
        x.gt(&zero)?.select(x, &x.mul(&slope)?)
    }

    fn visit(&mut self, f: &mut Visit) {
        f(
            format!("{}.weight", self.path),
            Slot::Parameter(&mut self.weight),
        );
    }
}

/// An activation: ReLU, or PReLU with its slopes.
// A network holds a few dozen of these, built once.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum Act {
    Relu,
    PRelu(PRelu),
}

impl Act {
    /// ReLU, or with `channels` PReLU at `path`.
    fn read(file: &mut impl Source, path: &str, prelu: Option<usize>) -> Result<Self> {
        Ok(match prelu {
            Some(channels) => Act::PRelu(PRelu::read(file, path, channels)?),
            None => Act::Relu,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Act::Relu => relu(x),
            Act::PRelu(p) => p.forward(x),
        }
    }

    fn visit(&mut self, f: &mut Visit) {
        if let Act::PRelu(p) = self {
            p.visit(f);
        }
    }
}

/// A BlazeBlock: a depthwise `k x k` convolution (`convs.0`), stride 1 or 2, and a 1x1
/// convolution to the block's width (`convs.1`); the input added, max-pooled 2x2 where the block
/// halves the size and with zero channels appended where it widens; then ReLU or PReLU (`act`).
/// Without the residual it is the detector's last block (the port's `FinalBlazeBlock`).
#[derive(Clone, Debug)]
pub struct BlazeBlock {
    /// `convs.0`, `[in, 1, k, k]`, `Same`.
    pub depthwise: Conv,
    /// `convs.1`, `[out, in, 1, 1]`.
    pub pointwise: Conv,
    /// Whether the input is added.
    pub residual: bool,
    pub act: Act,
}

/// What a block is: its input and output channels, kernel and stride, whether it adds its input
/// and whether its activation is PReLU.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockSpec {
    pub(crate) input: usize,
    pub(crate) out: usize,
    pub(crate) kernel: usize,
    pub(crate) stride: usize,
    pub(crate) residual: bool,
    pub(crate) prelu: bool,
}

impl BlazeBlock {
    pub(crate) fn read(file: &mut impl Source, path: &str, spec: BlockSpec) -> Result<Self> {
        let BlockSpec {
            input,
            out,
            kernel,
            stride,
            residual,
            prelu,
        } = spec;
        if residual && out < input {
            return Err(Error(format!(
                "{path}: a residual block widens or keeps its width, {input} to {out}"
            )));
        }
        let depthwise = Conv::read(
            file,
            &format!("{path}.convs.0"),
            [input, input],
            kernel,
            stride,
            input,
            Padding::Same,
        )?;
        let pointwise = Conv::read(
            file,
            &format!("{path}.convs.1"),
            [input, out],
            1,
            1,
            1,
            Padding::Same,
        )?;
        let act = Act::read(file, &format!("{path}.act"), prelu.then_some(out))?;
        Ok(Self {
            depthwise,
            pointwise,
            residual,
            act,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.pointwise.forward(&self.depthwise.forward(x)?)?;
        if !self.residual {
            return self.act.forward(&h);
        }
        let stride = self.depthwise.stride;
        let mut skip = if stride > 1 {
            max_pool2d(x, stride, stride, 0)?
        } else {
            x.clone()
        };
        let widen = h.shape()[1] - x.shape()[1];
        if widen > 0 {
            skip = skip.pad(1, 0, widen, 0.0)?;
        }
        self.act.forward(&h.add(&skip)?)
    }

    fn visit(&mut self, f: &mut Visit) {
        self.depthwise.visit(f);
        self.pointwise.visit(f);
        self.act.visit(f);
    }
}

/// One layer of a stack.
// A network holds a few dozen of these, built once.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum Layer {
    Conv(Conv),
    Act(Act),
    Block(BlazeBlock),
}

impl Layer {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Layer::Conv(c) => c.forward(x),
            Layer::Act(a) => a.forward(x),
            Layer::Block(b) => b.forward(x),
        }
    }

    pub(crate) fn visit(&mut self, f: &mut Visit) {
        match self {
            Layer::Conv(c) => c.visit(f),
            Layer::Act(a) => a.visit(f),
            Layer::Block(b) => b.visit(f),
        }
    }
}

/// The layers in turn.
pub fn run(layers: &[Layer], x: &Tensor) -> Result<Tensor> {
    layers
        .iter()
        .try_fold(x.clone(), |y, layer| layer.forward(&y))
}

/// A stack as the port's `nn.Sequential` at `path` holds it, each layer at its index, read in
/// order.
pub(crate) struct Stack<'a, S: Source> {
    file: &'a mut S,
    path: String,
    layers: Vec<Layer>,
}

impl<'a, S: Source> Stack<'a, S> {
    pub(crate) fn new(file: &'a mut S, path: &str) -> Self {
        Self {
            file,
            path: path.to_string(),
            layers: Vec::new(),
        }
    }

    fn next(&self) -> String {
        format!("{}.{}", self.path, self.layers.len())
    }

    pub(crate) fn conv(
        &mut self,
        channels: [usize; 2],
        kernel: usize,
        stride: usize,
        padding: Padding,
    ) -> Result<&mut Self> {
        let path = self.next();
        let conv = Conv::read(self.file, &path, channels, kernel, stride, 1, padding)?;
        self.layers.push(Layer::Conv(conv));
        Ok(self)
    }

    /// ReLU, or with `channels` PReLU.
    pub(crate) fn act(&mut self, prelu: Option<usize>) -> Result<&mut Self> {
        let path = self.next();
        let act = Act::read(self.file, &path, prelu)?;
        self.layers.push(Layer::Act(act));
        Ok(self)
    }

    pub(crate) fn block(&mut self, spec: BlockSpec) -> Result<&mut Self> {
        let path = self.next();
        let block = BlazeBlock::read(self.file, &path, spec)?;
        self.layers.push(Layer::Block(block));
        Ok(self)
    }

    pub(crate) fn finish(self) -> Vec<Layer> {
        self.layers
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensors::Draw;
    use dash_mag::random::Rng;

    /// `x` `[n, c, h, w]` convolved on the host in f64: `weight` `[o, c / groups, k, k]`, zeros
    /// `pad` (top, bottom) and (left, right) around the input.
    #[allow(clippy::too_many_arguments)]
    fn host_conv(
        x: &[f64],
        [n, c, h, w]: [usize; 4],
        weight: &[f32],
        bias: &[f32],
        k: usize,
        stride: usize,
        groups: usize,
        pad: [(usize, usize); 2],
    ) -> (Vec<f64>, [usize; 4]) {
        let o = bias.len();
        let per = c / groups;
        let ho = (h + pad[0].0 + pad[0].1 - k) / stride + 1;
        let wo = (w + pad[1].0 + pad[1].1 - k) / stride + 1;
        let mut out = Vec::new();
        for b in 0..n {
            for (oc, &b0) in bias.iter().enumerate() {
                let g = oc / (o / groups);
                for i in 0..ho {
                    for j in 0..wo {
                        let mut sum = f64::from(b0);
                        for ci in 0..per {
                            for p in 0..k {
                                for q in 0..k {
                                    let r = (i * stride + p) as isize - pad[0].0 as isize;
                                    let s = (j * stride + q) as isize - pad[1].0 as isize;
                                    if r < 0 || s < 0 || r >= h as isize || s >= w as isize {
                                        continue;
                                    }
                                    let xi =
                                        ((b * c + g * per + ci) * h + r as usize) * w + s as usize;
                                    let wi = ((oc * per + ci) * k + p) * k + q;
                                    sum += f64::from(weight[wi]) * x[xi];
                                }
                            }
                        }
                        out.push(sum);
                    }
                }
            }
        }
        (out, [n, o, ho, wo])
    }

    fn values(t: &Tensor) -> Vec<f32> {
        t.to_f32().unwrap()
    }

    /// A block written out on the host from its definition, in f64: TFLite's padding of the
    /// depthwise convolution (stride 1: `(k - 1) / 2` each side; stride 2 on an even size:
    /// `(k - 2) / 2` before and the rest after), the 1x1, the input max-pooled 2x2 and widened with
    /// zero channels, the activation after the sum.
    fn host_block(block: &BlazeBlock, x: &[f32], shape: [usize; 4]) -> (Vec<f64>, [usize; 4]) {
        let [n, c, h, w] = shape;
        let k = block.depthwise.weight.shape()[2];
        let stride = block.depthwise.stride;
        let pad = if stride == 1 {
            ((k - 1) / 2, (k - 1) / 2)
        } else {
            ((k - 2) / 2, k - 2 - (k - 2) / 2)
        };
        let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let (d, dshape) = host_conv(
            &x64,
            shape,
            &values(&block.depthwise.weight),
            &values(&block.depthwise.bias),
            k,
            stride,
            c,
            [pad, pad],
        );
        let (mut y, yshape) = host_conv(
            &d,
            dshape,
            &values(&block.pointwise.weight),
            &values(&block.pointwise.bias),
            1,
            1,
            1,
            [(0, 0), (0, 0)],
        );
        let [_, o, ho, wo] = yshape;
        if block.residual {
            for b in 0..n {
                for ch in 0..c {
                    for i in 0..ho {
                        for j in 0..wo {
                            let at = |r: usize, s: usize| x64[((b * c + ch) * h + r) * w + s];
                            let skip = if stride == 1 {
                                at(i, j)
                            } else {
                                [(0, 0), (0, 1), (1, 0), (1, 1)]
                                    .iter()
                                    .map(|&(p, q)| at(2 * i + p, 2 * j + q))
                                    .fold(f64::NEG_INFINITY, f64::max)
                            };
                            y[((b * o + ch) * ho + i) * wo + j] += skip;
                        }
                    }
                }
            }
        }
        let slopes = match &block.act {
            Act::PRelu(p) => values(&p.weight),
            Act::Relu => vec![0.0; o],
        };
        for (idx, v) in y.iter_mut().enumerate() {
            if *v <= 0.0 {
                *v *= f64::from(slopes[idx / (ho * wo) % o]);
            }
        }
        (y, yshape)
    }

    fn spec(input: usize, out: usize, kernel: usize, stride: usize) -> BlockSpec {
        BlockSpec {
            input,
            out,
            kernel,
            stride,
            residual: true,
            prelu: false,
        }
    }

    /// Each kind of block the networks hold, and a 5x5 one of stride 2, is its definition, on
    /// even and odd sizes where it keeps them and at a batch of two.
    #[test]
    fn a_block_is_its_definition_on_the_host() {
        let kinds = [
            (spec(4, 4, 3, 1), [2, 4, 7, 9]),
            (spec(4, 6, 3, 1), [1, 4, 6, 5]),
            (spec(4, 6, 3, 2), [2, 4, 8, 6]),
            (spec(4, 4, 5, 2), [1, 4, 10, 8]),
            (spec(4, 4, 5, 1), [1, 4, 6, 7]),
            (
                BlockSpec {
                    prelu: true,
                    ..spec(4, 6, 3, 2)
                },
                [2, 4, 6, 6],
            ),
            (
                BlockSpec {
                    prelu: true,
                    ..spec(5, 5, 3, 1)
                },
                [1, 5, 5, 6],
            ),
            (
                BlockSpec {
                    residual: false,
                    ..spec(4, 4, 3, 2)
                },
                [1, 4, 8, 8],
            ),
        ];
        let mut rng = Rng::new(7);
        for (k, (spec, shape)) in kinds.into_iter().enumerate() {
            let mut block = BlazeBlock::read(&mut Draw(&mut rng), "b", spec).unwrap();
            if let Act::PRelu(p) = &mut block.act {
                // Slopes of both signs, one for each channel.
                p.weight = rng.uniform_tensor(&[spec.out], -1.0, 1.0).unwrap();
            }
            let x = rng.uniform_tensor(&shape, -2.0, 2.0).unwrap();
            let got = block.forward(&x).unwrap();
            let (want, want_shape) = host_block(&block, &values(&x), shape);
            assert_eq!(got.shape(), want_shape, "{k}: {spec:?}");
            for (g, w) in values(&got).iter().zip(&want) {
                assert!(
                    (f64::from(*g) - w).abs() <= 1e-5 * (1.0 + w.abs()),
                    "{k}: {spec:?}: {g} against {w}"
                );
            }
        }
    }

    /// TFLite's `SAME`: as many outputs as `ceil(n / stride)`, the odd zero after.
    #[test]
    fn same_padding_is_tflites() {
        let mut rng = Rng::new(8);
        for (n, k, s, want) in [
            (128, 5, 2, (1, 2)),
            (64, 3, 2, (0, 1)),
            (7, 3, 2, (1, 1)),
            (8, 3, 1, (1, 1)),
            (8, 5, 1, (2, 2)),
            (6, 1, 1, (0, 0)),
            (1, 3, 2, (1, 1)),
        ] {
            let conv =
                Conv::read(&mut Draw(&mut rng), "c", [1, 1], k, s, 1, Padding::Same).unwrap();
            assert_eq!(conv.same(n), want, "n {n} k {k} stride {s}");
            let x = Tensor::zeros(&[1, 1, n, n], dash_mag::DType::F32).unwrap();
            let size = n.div_ceil(s);
            assert_eq!(conv.forward(&x).unwrap().shape(), [1, 1, size, size]);
        }
        let valid = Conv::read(&mut Draw(&mut rng), "c", [1, 1], 3, 1, 1, Padding::Valid).unwrap();
        let x = Tensor::zeros(&[1, 1, 3, 5], dash_mag::DType::F32).unwrap();
        assert_eq!(valid.forward(&x).unwrap().shape(), [1, 1, 1, 3]);
    }

    /// A convolution refuses what is not `[N, C, H, W]`, a CHW image among them, before it looks
    /// at the spatial axes.
    #[test]
    fn a_convolution_refuses_what_is_not_nchw() {
        let mut rng = Rng::new(9);
        for padding in [Padding::Same, Padding::Valid] {
            let conv = Conv::read(&mut Draw(&mut rng), "c", [3, 4], 3, 2, 1, padding).unwrap();
            for shape in [&[3, 128, 128][..], &[128, 128], &[1, 1, 3, 8, 8]] {
                let x = Tensor::zeros(shape, dash_mag::DType::F32).unwrap();
                let e = conv.forward(&x).unwrap_err().0;
                assert!(e.contains("[N, C, H, W]"), "{padding:?} {shape:?}: {e}");
            }
            let x = Tensor::zeros(&[1, 3, 8, 8], dash_mag::DType::F32).unwrap();
            assert!(conv.forward(&x).is_ok(), "{padding:?}");
        }
    }

    /// PReLU is torch's `x > 0 ? x : w x`, bit for bit, signed zeros and NaN included.
    #[test]
    fn prelu_is_torchs() {
        let slopes = [0.25f32, -0.5, 1.5];
        let prelu = PRelu {
            weight: Tensor::from_f32(&slopes, &[3]).unwrap(),
            path: "p".into(),
        };
        let x = [
            1.5f32,
            -2.0,
            0.0,
            -0.0,
            f32::NAN,
            -1e-30,
            3.0,
            -7.25,
            0.1,
            -0.1,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let got = values(
            &prelu
                .forward(&Tensor::from_f32(&x, &[1, 3, 2, 2]).unwrap())
                .unwrap(),
        );
        for (i, (&g, &v)) in got.iter().zip(&x).enumerate() {
            let want = if v > 0.0 { v } else { v * slopes[i / 4] };
            assert!(
                g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan()),
                "{v}: {g} against {want}"
            );
        }
    }
}
