//! Model architectures over dash-mag's tensor: one source on every side dash-mag builds for
//! (Burn's devices through dash-ops, MLX on macOS), for inference and for training.
//!
//! A model is a Rust type here, not a file: the graph is the code, and only weights move between
//! machines, as safetensors in torch's names and layouts (NCHW activations, OIHW convolution
//! weights, linear weights `[out, in]`), the file a torch `state_dict` saved to safetensors is.
//! The same type is trained and run, so there is no exported format to prove equal to the model it
//! came from. A published PyTorch checkpoint is read directly, with no model built (the
//! `pytorch` module, with the `pytorch` feature).
//!
//! Loading is strict: every tensor the architecture names must be in the file with its shape, and
//! every tensor in the file must be one it names, but for torch's `num_batches_tracked` counters.
//! A partial load runs and answers, with whatever filled the gaps: the failure that looks like a
//! bad model rather than a bad file.
//!
//! A model is read from its weights, or drawn from a seed: [`dash_mag::random::Rng`] draws every
//! initial value on the host, in the distributions of the layers' initialisers, so a seed gives the
//! same initial weights on every side. In eval mode batch norm runs on the running statistics and
//! dropout is not run; in training batch norm runs on the batch's statistics and gives the new
//! running ones back, and dropout takes a mask the caller draws from its generator. Training is an
//! argument of the forward pass, not a state the model keeps. The model's parameters are named and
//! replaced as a list, for [`dash_mag::vjp`] and an optimiser keyed by name.
//!
//! Which device the model runs on is dash-mag's choice, made at compile time by the crate that
//! builds the binary: this crate names no device.
//!
//! MediaPipe's face detector ([`BlazeFace`]) and face landmark model ([`FaceMesh`]) are here for
//! inference alone, on their published weights: an image in, the network's raw tensors out. Their
//! weights come from TFLite with batch norm folded in, and nothing in them is trained here; what an
//! application does with their outputs, decoding boxes against anchors, suppressing overlaps,
//! cutting faces out and mapping points back, is the application's.

pub mod blaze;
pub mod blazeface;
pub mod checkpoint;
pub mod decoder;
pub mod face_mesh;
pub mod layers;
pub mod memory;
pub mod mobilenet_v3;
#[cfg(feature = "pytorch")]
pub mod pytorch;
pub mod resnet;
mod tensors;

use dash_core::ModelSpec;
use dash_mag::random::Rng;
use dash_mag::{Result, Tensor};

pub use blazeface::BlazeFace;
pub use checkpoint::Checkpoint;
pub use decoder::{Decoder, DecoderConfig};
pub use face_mesh::FaceMesh;
pub use mobilenet_v3::MobileNetV3Small;
pub use resnet::{Depth, Piece, ResNet, ResNetPiece};

/// The architectures this crate builds, by the name a [`ModelSpec`] gives them.
pub const ARCHITECTURES: &[&str] = &["mobilenet_v3_small", "resnet18", "resnet34", "resnet50"];

/// Any architecture this crate builds, chosen at run time from a [`ModelSpec`]: one output per
/// entry of `spec.outputs`, as wide as [`dash_core::OutputSpec::width`] says.
// One is built a process, and moved little.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum Model {
    MobileNetV3Small(MobileNetV3Small),
    ResNet(ResNet),
}

fn unknown<T>(spec: &ModelSpec) -> Result<T> {
    Err(dash_mag::Error(format!(
        "architecture {:?} is not built by this crate (it builds {ARCHITECTURES:?})",
        spec.arch
    )))
}

impl Model {
    /// The architecture `spec` names, from safetensors bytes, as strictly as the architecture
    /// reads them.
    pub fn from_safetensors(spec: &ModelSpec, bytes: &[u8]) -> Result<Self> {
        match spec.arch.as_str() {
            "mobilenet_v3_small" => Ok(Model::MobileNetV3Small(
                MobileNetV3Small::from_safetensors(&spec.widths(), bytes)?,
            )),
            arch => match Depth::from_arch(arch) {
                Some(depth) => Ok(Model::ResNet(ResNet::from_safetensors(
                    depth,
                    &spec.widths(),
                    bytes,
                )?)),
                None => unknown(spec),
            },
        }
    }

    /// The architecture `spec` names, every tensor drawn from `rng`.
    pub fn init(spec: &ModelSpec, rng: &mut Rng) -> Result<Self> {
        match spec.arch.as_str() {
            "mobilenet_v3_small" => Ok(Model::MobileNetV3Small(MobileNetV3Small::init(
                &spec.widths(),
                rng,
            )?)),
            arch => match Depth::from_arch(arch) {
                Some(depth) => Ok(Model::ResNet(ResNet::init(depth, &spec.widths(), rng)?)),
                None => unknown(spec),
            },
        }
    }

    pub fn to_safetensors(&self) -> Result<Vec<u8>> {
        match self {
            Model::MobileNetV3Small(m) => m.to_safetensors(),
            Model::ResNet(m) => m.to_safetensors(),
        }
    }

    /// One `[N, width]` tensor of logits per output, in output order, in inference.
    pub fn forward(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        match self {
            Model::MobileNetV3Small(m) => m.forward(x),
            Model::ResNet(m) => m.forward(x),
        }
    }
}
