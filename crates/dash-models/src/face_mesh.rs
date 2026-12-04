//! MediaPipe's face landmark model (Face Mesh; Kartynnik et al., 2019): 468 points of a face, in
//! three dimensions, regressed directly from a 192 x 192 crop of it, and a score that the crop
//! holds a face. Inference only, over [`dash_mag::Tensor`]: a crop in, the network's two raw
//! tensors out.
//!
//! The paths are those of Zak Murez's PyTorch port of the TFLite model (`MediaPipePyTorch`,
//! Apache-2.0 as MediaPipe is), whose `blazeface_landmark.pth` loads unchanged: `backbone1`, then
//! two branches, `backbone2a` to the points and `backbone2b` to the score.
//!
//! A 3x3 convolution of stride 2 and PReLU, then BlazeBlocks ([`crate::blaze`]: 3x3 depthwise and
//! 1x1, PReLU), halving four times, to a 6 x 6 map of 128 channels. Each branch halves it once
//! more, narrows it to 32 channels by a 1x1 convolution and PReLU, runs one more block and ends in
//! a 3x3 convolution without padding, to 1 x 1: 1404 values for the points, one for the score.
//!
//! [`FaceMesh::forward`] gives the points `[N, 468, 3]`, `x` and `y` in the crop's pixels and `z`
//! a depth on the same scale, and the face score `[N, 1]`, a logit. The port's forward pass divides
//! the points by 192 and takes the score's sigmoid, as MediaPipe's graph does after the TFLite
//! model; those, and mapping the points back to the image the crop was cut from, are the
//! application's. The points a head pose needs are MediaPipe's mesh indices: the eyes' outer
//! corners 33 and 263 and inner corners 133 and 362, the nose tip 1, the mouth's corners 61 and
//! 291, the chin 152.
//!
//! The weights take an RGB crop, NCHW: the port's pipeline scales pixels to [0, 1], MediaPipe's
//! graphs of the time scaled them to [-1, 1] (`tools/record_face.py` records both). The network
//! answers at 192 x 192 alone: at another size its last convolution's output would not be one
//! value a channel.

use dash_mag::random::Rng;
use dash_mag::{Error, Result, Tensor};

use crate::blaze::{BlockSpec, Layer, Padding, Stack, run};
use crate::layers::{self, Visit, Walk};
use crate::tensors::{Draw, Reader, Source};

/// The side of the square crop the network answers at.
pub const SIZE: usize = 192;
/// Points of the mesh.
pub const POINTS: usize = 468;
/// Width of the map both branches read.
const WIDTH: usize = 128;
/// Width of each branch after its 1x1 convolution.
const NARROW: usize = 32;

/// MediaPipe's face landmark model.
#[derive(Clone, Debug)]
pub struct FaceMesh {
    /// `backbone1`: the 3x3 convolution of stride 2, PReLU and 14 blocks, to 6 x 6 x 128.
    pub backbone: Vec<Layer>,
    /// `backbone2a`: to the points' 1404 values.
    pub points: Vec<Layer>,
    /// `backbone2b`: to the face score.
    pub score: Vec<Layer>,
}

fn block(input: usize, out: usize, stride: usize) -> BlockSpec {
    BlockSpec {
        input,
        out,
        kernel: 3,
        stride,
        residual: true,
        prelu: true,
    }
}

impl FaceMesh {
    /// The model from safetensors bytes in the port's names and torch's layouts. Refuses a file
    /// that misses a tensor, holds one the model has no place for, or holds one of another shape.
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self> {
        let mut file = Reader::new(bytes)?;
        let model = Self::build(&mut file)?;
        file.finish()?;
        Ok(model)
    }

    /// The model with every tensor drawn from `rng` in the order it is built, as torch's layers
    /// draw them by default (uniform in `[-1/sqrt(fan_in), 1/sqrt(fan_in))`, PReLU's slopes 0.25):
    /// for an application's plumbing and tests with no weights at hand. Nothing here is trained.
    pub fn init(rng: &mut Rng) -> Result<Self> {
        Self::build(&mut Draw(rng))
    }

    fn build(file: &mut impl Source) -> Result<Self> {
        let mut stack = Stack::new(file, "backbone1");
        stack.conv([3, 16], 3, 2, Padding::Same)?.act(Some(16))?;
        // Two blocks at each width, then one that halves the size; twice more at 128.
        for (input, out) in [(16, 32), (32, 64), (64, WIDTH), (WIDTH, WIDTH)] {
            stack
                .block(block(input, input, 1))?
                .block(block(input, input, 1))?
                .block(block(input, out, 2))?;
        }
        stack
            .block(block(WIDTH, WIDTH, 1))?
            .block(block(WIDTH, WIDTH, 1))?;
        let backbone = stack.finish();

        let mut branch = |path: &str, blocks: usize, out: usize| -> Result<Vec<Layer>> {
            let mut stack = Stack::new(file, path);
            stack.block(block(WIDTH, WIDTH, 2))?;
            for _ in 1..blocks {
                stack.block(block(WIDTH, WIDTH, 1))?;
            }
            stack
                .conv([WIDTH, NARROW], 1, 1, Padding::Valid)?
                .act(Some(NARROW))?
                .block(block(NARROW, NARROW, 1))?
                .conv([NARROW, out], 3, 1, Padding::Valid)?;
            Ok(stack.finish())
        };
        let points = branch("backbone2a", 3, 3 * POINTS)?;
        let score = branch("backbone2b", 1, 1)?;
        Ok(Self {
            backbone,
            points,
            score,
        })
    }

    /// The points `[N, 468, 3]` and the face score `[N, 1]`, a logit, of an NCHW f32 crop of
    /// 192 x 192.
    pub fn forward(&self, x: &Tensor) -> Result<[Tensor; 2]> {
        let shape = x.shape();
        if shape.len() != 4 || shape[1..] != [3, SIZE, SIZE] {
            return Err(Error(format!(
                "FaceMesh: the input is [N, 3, {SIZE}, {SIZE}], got {shape:?}"
            )));
        }
        let n = shape[0] as isize;
        let map = run(&self.backbone, x)?;
        Ok([
            run(&self.points, &map)?.reshape(&[n, POINTS as isize, 3])?,
            run(&self.score, &map)?.reshape(&[n, 1])?,
        ])
    }

    /// Every tensor as safetensors bytes in the port's names and torch's layouts: what
    /// [`Self::from_safetensors`] reads, and torch's `load_state_dict` on the port's model.
    pub fn to_safetensors(&self) -> Result<Vec<u8>> {
        layers::to_safetensors(self)
    }
}

impl Walk for FaceMesh {
    fn walk(&mut self, f: &mut Visit) {
        for layer in self
            .backbone
            .iter_mut()
            .chain(&mut self.points)
            .chain(&mut self.score)
        {
            layer.visit(f);
        }
    }
}
