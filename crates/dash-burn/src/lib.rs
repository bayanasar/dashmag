//! `dash-burn` — the [`Runtime`] for models that are code.
//!
//! Every other backend is handed a graph (an ONNX file, a compiled module, a vendor engine) and
//! runs it. This one is handed weights: the artifact's [`ArtifactMeta::model`] names an
//! architecture compiled into this binary (`dash-models`), the runtime builds it from the
//! safetensors, and runs it — the same type a trainer steps, over dash-mag's tensor. A model it
//! does not have is refused through [`Capability::admits`], so [`dash_core::Registry::explain`] can
//! say why.
//!
//! The device is dash-mag's, chosen at compile time, one a build: Flex (Burn's pure-Rust CPU
//! backend, and the only device a static musl binary can carry) by default; with `cuda` or `rocm`
//! that card, through Burn, loading its vendor's libraries at run time; on macOS, MLX. A runtime
//! advertises the accelerator class of the device its features name, so the registry chooses
//! between it and the other backends as it chooses among backends. A machine's second card is a
//! second process, which chooses it by its index ([`BurnRuntime::on_device`]).
//!
//! On CUDA devices of compute capability 8.0 and later, Burn 0.22 runs f32 matmuls and
//! convolutions in TF32 and has no setting to stop it. This workspace builds a patched cubecl-cuda
//! (`patches/cubecl-cuda`) in which `CUBECL_CUDA_TF32=0` keeps them in IEEE f32; a CUDA result
//! compared to another backend's is taken with it set. The patch is a `[patch]` of this workspace
//! and reaches only builds of this repository: a crate that depends on `dash-burn` gets the
//! published cubecl-cuda, where the variable does nothing, unless it patches it the same way.
//!
//! Outputs come back as host tensors.

use std::sync::Mutex;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use dash_core::{
    AccelClass, Artifact, BackendKind, Capability, DType, DTypeSet, Error, HostTensor,
    Result as DashResult, Runtime, Session, Tensor as DashTensor,
};
use dash_models::Model;

/// The accelerator class of the device this build's features give dash-mag.
fn accel() -> AccelClass {
    if cfg!(target_os = "macos") {
        AccelClass::Metal
    } else if cfg!(feature = "cuda") {
        AccelClass::Cuda
    } else if cfg!(feature = "rocm") {
        AccelClass::Rocm
    } else {
        AccelClass::Cpu
    }
}

/// The device dash-mag is built for, behind the `dash-core` trait.
pub struct BurnRuntime {
    cap: Capability,
}

impl Default for BurnRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl BurnRuntime {
    /// The build's device: its first, or the one [`Self::on_device`] chose.
    pub fn new() -> Self {
        BurnRuntime {
            cap: Capability {
                accel: accel(),
                dtypes: DTypeSet::of(&[DType::F32]),
                // The model is built for no particular input size; any batch and any spatial
                // size the architecture accepts will run.
                dynamic_shapes: true,
                quantized: false,
                no_std: false,
                architectures: dash_models::ARCHITECTURES,
            },
        }
    }

    /// The build's device `index`, among the cards the process sees, chosen for the whole process
    /// before its first tensor (`dash_mag::use_device`). Flex and MLX have one device, 0.
    pub fn on_device(index: usize) -> DashResult<Self> {
        dash_mag::use_device(index).map_err(|e| Error::Unsupported(e.to_string()))?;
        Ok(Self::new())
    }
}

impl Runtime for BurnRuntime {
    fn kind(&self) -> BackendKind {
        BackendKind::Burn
    }

    fn capability(&self) -> &Capability {
        &self.cap
    }

    fn load(&self, art: &Artifact) -> DashResult<Box<dyn Session>> {
        if art.backend != BackendKind::Burn {
            return Err(Error::Unsupported(format!(
                "dash-burn cannot run a {:?} artifact",
                art.backend
            )));
        }
        if let Err(why) = self.cap.admits(&art.meta) {
            return Err(Error::Unsupported(format!("dash-burn: {why}")));
        }
        // `admits` has already refused an artifact without a model description.
        let spec = art.meta.model.clone().expect("admitted without meta.model");
        let bytes = art.bytes.clone();
        // dash-mag's tensors are not `Send` on every side (MLX's arrays are not), and a session is
        // shared between threads: the model lives on a thread of its own, which builds it and runs
        // every call, and the session holds the channel to it.
        let (requests, inbox) = mpsc::channel::<Request>();
        let (replies, outbox) = mpsc::channel::<Reply>();
        thread::Builder::new()
            .name("dash-burn".into())
            .spawn(move || {
                let model = match Model::from_safetensors(&spec, &bytes) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = replies.send(Err(Error::Load(e.to_string())));
                        return;
                    }
                };
                drop(bytes);
                if replies.send(Ok(Vec::new())).is_err() {
                    return;
                }
                for (input, shape) in inbox {
                    if replies.send(forward(&model, &input, &shape)).is_err() {
                        return;
                    }
                }
            })
            .map_err(|e| Error::Load(e.to_string()))?;
        outbox
            .recv()
            .map_err(|_| Error::Load("dash-burn: the model's thread stopped".into()))??;
        Ok(Box::new(BurnSession {
            channel: Mutex::new((requests, outbox)),
        }))
    }
}

/// An input's values and its NCHW shape.
type Request = (Vec<f32>, Vec<usize>);
/// One `(shape, values)` per output.
type Reply = DashResult<Vec<(Vec<usize>, Vec<f32>)>>;

fn forward(model: &Model, input: &[f32], shape: &[usize]) -> Reply {
    let run = |e: dash_mag::Error| Error::Run(e.to_string());
    let x = dash_mag::Tensor::from_f32(input, shape).map_err(run)?;
    model
        .forward(&x)
        .map_err(run)?
        .into_iter()
        .map(|y| Ok((y.shape(), y.to_f32().map_err(run)?)))
        .collect()
}

struct BurnSession {
    channel: Mutex<(Sender<Request>, Receiver<Reply>)>,
}

impl Session for BurnSession {
    fn run(&self, inputs: &[DashTensor]) -> DashResult<Vec<DashTensor>> {
        let [input] = inputs else {
            return Err(Error::Shape(format!(
                "dash-burn models take one input, got {}",
                inputs.len()
            )));
        };
        let h = input.host()?;
        if h.shape.len() != 4 {
            return Err(Error::Shape(format!(
                "dash-burn expects an NCHW input, got shape {:?}",
                h.shape
            )));
        }
        let stopped = || Error::Run("dash-burn: the model's thread stopped".into());
        let channel = self.channel.lock().map_err(|_| stopped())?;
        channel
            .0
            .send((h.as_f32()?, h.shape.clone()))
            .map_err(|_| stopped())?;
        let outputs = channel.1.recv().map_err(|_| stopped())??;
        Ok(outputs
            .into_iter()
            .map(|(shape, v)| DashTensor::Host(HostTensor::from_f32(shape, &v)))
            .collect())
    }
}
