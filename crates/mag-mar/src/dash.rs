//! The units over tensors, `linear`, `relu` and `add`, each at version 1 and each a few lines over
//! `dash-mag`, so that they run the same on every backend a member is built for; and the one
//! device the member runs them on, which its offer is of. In a build with a backend feature only:
//! `flex`, `cuda`, `rocm` or `mlx`.
//!
//! Each unit takes tensors in host memory or on the device ([`Value`], [`Unit::takes_device`]):
//! an input in host memory is made a tensor on the device at the step. Each gives its output on
//! the device, where the next part on the member takes it, or the runner brings it to host memory
//! for one that does not, for another member, or for a result. An output with no elements is given
//! in host memory, as the device is not asked for it. `linear`'s weights are made tensors on the
//! device once, as the unit is made. What each computes is in the [crate's units](crate::unit).

use dash_mag::{DType, Tensor};
use mag_by::{Backend, Dtype, Offer, Tolerance};

use crate::member::DeviceError;

use crate::unit::{
    DeviceTensor, HostTensor, Registry, Unit, UnitError, Value, Weight, f32_input, no_weights,
};

/// The backend the units run on, as the build chose it: `cuda` over `rocm` over Flex, as
/// `dash-mag` takes them, and MLX on macOS.
#[cfg(not(target_os = "macos"))]
pub(crate) const BACKEND: Backend = if cfg!(feature = "cuda") {
    Backend::Cuda
} else if cfg!(feature = "rocm") {
    Backend::Rocm
} else {
    Backend::Flex
};
#[cfg(target_os = "macos")]
pub(crate) const BACKEND: Backend = Backend::Mlx;

/// Carries the units over tensors in `registry`.
pub(crate) fn register(registry: &mut Registry) {
    registry.register("linear", 1, Linear::make);
    registry.register("relu", 1, Relu::make);
    registry.register("add", 1, Add::make);
}

/// The member's offers, of the devices its start file lists for it (`listed`): at most one, of the
/// build's backend, the device this process then runs on. `dash-mag` runs one process on one
/// device, so each other device of a machine is a member of its own (its CPU one built with
/// `flex`, a second card one that sees that card); and a device of another backend would
/// run its parts on this one, while the pool placed them by that device's tolerances and memory.
///
/// It chooses the device by its index (`dash_mag::use_device`) before anything touches it, and
/// makes one tensor on it, so that a device the backend refuses (an index the backend has not,
/// on CUDA a card that would run f32 products in TF32 with `CUBECL_CUDA_TF32` unset) stops the
/// member as it starts, with the backend's reason, and not the first part placed there. A device
/// that runs f32 products in TF32 all the same (on CUDA with `CUBECL_CUDA_TF32=1`, on MLX unless
/// `MLX_ENABLE_TF32=0`; `dash_mag::f32_products_in_tf32`) is refused if it is listed with `exact`
/// or `f32`, which TF32 does not meet, and taken with any other tolerance, the host's to list. The
/// offer then offers no more memory than the backend reports of the device ([`capped`]). With no
/// device listed, none is touched.
pub(crate) fn take(listed: Vec<Offer>) -> Result<Vec<Offer>, DeviceError> {
    let offer = match listed.as_slice() {
        [] => return Ok(listed),
        [offer] => offer,
        _ => {
            return Err(DeviceError::Several {
                devices: listed.iter().map(|o| o.device.clone()).collect(),
                build: BACKEND,
            });
        }
    };
    if offer.backend != BACKEND {
        return Err(DeviceError::Backend {
            device: offer.device.clone(),
            backend: offer.backend,
            build: BACKEND,
        });
    }
    let refused = |e: dash_mag::Error| DeviceError::Refused {
        device: offer.device.clone(),
        why: e.0,
    };
    let index = usize::try_from(offer.device.index).expect("a u32 fits in a usize");
    dash_mag::use_device(index).map_err(refused)?;
    Tensor::from_bytes(&[0; 4], &[1], DType::F32).map_err(refused)?;
    if dash_mag::f32_products_in_tf32() {
        let unmet: Vec<Tolerance> = (offer.tolerances.iter().copied())
            .filter(|t| matches!(t, Tolerance::Exact | Tolerance::F32))
            .collect();
        if !unmet.is_empty() {
            return Err(DeviceError::Tf32 {
                device: offer.device.clone(),
                tolerances: unmet,
                build: BACKEND,
            });
        }
    }
    Ok(capped(listed, dash_mag::device_memory()))
}

/// `offers`, each offering no more memory than `reported`, what the backend reports of the device
/// this process runs on, where it reports any. A host that keeps part of a card for itself lists
/// less than the card holds, and that stands.
pub(crate) fn capped(mut offers: Vec<Offer>, reported: Option<u64>) -> Vec<Offer> {
    if let Some(reported) = reported {
        for offer in &mut offers {
            offer.memory_bytes = offer.memory_bytes.min(reported);
        }
    }
    offers
}

/// The shape of a host tensor, as `dash-mag` takes it. Its elements were counted in `usize`, so
/// each dimension fits.
fn dims(t: &HostTensor) -> Vec<usize> {
    t.shape.iter().map(|&d| d as usize).collect()
}

/// An `f32` input, in host memory or on the device.
enum Input<'a> {
    Host(&'a HostTensor),
    Device(&'a Tensor),
}

impl Input<'_> {
    /// The input as a tensor on the device: made from its bytes if in host memory, refused, as
    /// input `index`, where `dash-mag` refuses it, as for a rank above its 6.
    fn on_device(&self, unit: &'static str, index: usize) -> Result<Tensor, UnitError> {
        match self {
            Input::Host(t) => {
                Tensor::from_bytes(&t.bytes, &dims(t), DType::F32).map_err(|e| UnitError::Input {
                    unit,
                    index,
                    why: e.0,
                })
            }
            Input::Device(t) => Ok((*t).clone()),
        }
    }
}

/// Input `index` of a unit, an `f32` tensor in host memory or on the device: the input, its shape
/// and its elements' count. One in host memory is checked as [`f32_input`] checks it.
fn f32_any<'a>(
    unit: &'static str,
    index: usize,
    input: &'a Value,
) -> Result<(Input<'a>, Vec<u64>, usize), UnitError> {
    match input {
        Value::Host(_) => {
            let (t, n) = f32_input(unit, index, input)?;
            Ok((Input::Host(t), t.shape.clone(), n))
        }
        Value::Device(t) => {
            if t.0.dtype() != DType::F32 {
                return Err(UnitError::Input {
                    unit,
                    index,
                    why: format!("its dtype is {:?}, not F32", t.0.dtype()),
                });
            }
            let n = t.0.shape().iter().product();
            Ok((Input::Device(&t.0), t.shape(), n))
        }
    }
}

/// A unit's one input, an `f32` tensor in host memory or on the device.
fn one_f32_any<'a>(
    unit: &'static str,
    inputs: &'a [Value],
) -> Result<(Input<'a>, Vec<u64>, usize), UnitError> {
    let [input] = inputs else {
        return Err(UnitError::Inputs {
            unit,
            takes: 1,
            given: inputs.len(),
        });
    };
    f32_any(unit, 0, input)
}

/// A tensor the unit made, given on the device.
fn given(t: Tensor) -> Value {
    Value::Device(DeviceTensor(t))
}

/// An `f32` tensor of `shape` with no elements: what a unit gives without asking the device.
fn empty(shape: Vec<u64>) -> Value {
    Value::Host(HostTensor {
        dtype: Dtype::F32,
        shape,
        bytes: Vec::new(),
    })
}

fn device(unit: &'static str) -> impl Fn(dash_mag::Error) -> UnitError {
    move |e| UnitError::Device { unit, why: e.0 }
}

/// Weight `index`, the safetensors file of one `f32` tensor: its shape and its bytes.
fn weight(
    unit: &'static str,
    index: usize,
    weight: &Weight<'_>,
) -> Result<(Vec<u64>, Vec<u8>), UnitError> {
    let why = |why: String| UnitError::Weight { unit, index, why };
    let file = std::fs::read(weight.path)
        .map_err(|e| why(format!("the blob {} cannot be read: {e}", weight.blob.hash)))?;
    let (dtype, shape, bytes) = crate::tensors::one(&file).map_err(why)?;
    if dtype != Dtype::F32 {
        return Err(why(format!("its dtype is {dtype:?}, not F32")));
    }
    Ok((shape, bytes.to_vec()))
}

/// `linear`, version 1: `W` transposed, `[in, out]`, and `b`, `[out]`, on the device.
struct Linear {
    wt: Tensor,
    b: Tensor,
    inputs: u64,
    outputs: u64,
}

impl Linear {
    fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        let [w, b] = weights else {
            return Err(UnitError::Weights {
                unit: "linear",
                holds: 2,
                given: weights.len(),
            });
        };
        let (w_shape, w) = weight("linear", 0, w)?;
        let (b_shape, b) = weight("linear", 1, b)?;
        let &[outputs, inputs] = w_shape.as_slice() else {
            return Err(UnitError::Weight {
                unit: "linear",
                index: 0,
                why: format!("`W`'s shape {w_shape:?} is not [out, in]"),
            });
        };
        if outputs == 0 || inputs == 0 {
            return Err(UnitError::Weight {
                unit: "linear",
                index: 0,
                why: format!("`W`'s shape {w_shape:?} holds no elements"),
            });
        }
        if b_shape != [outputs] {
            return Err(UnitError::Weight {
                unit: "linear",
                index: 1,
                why: format!("`b`'s shape {b_shape:?} is not [{outputs}], `W`'s rows"),
            });
        }
        let shape = [outputs as usize, inputs as usize];
        let wt = Tensor::from_bytes(&w, &shape, DType::F32)
            .and_then(|w| w.t())
            .map_err(device("linear"))?;
        let b = Tensor::from_bytes(&b, &shape[..1], DType::F32).map_err(device("linear"))?;
        Ok(Box::new(Linear {
            wt,
            b,
            inputs,
            outputs,
        }))
    }
}

impl Unit for Linear {
    fn takes_device(&self) -> bool {
        true
    }

    fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
        let (x, x_shape, n) = one_f32_any("linear", inputs)?;
        let batch = match x_shape.split_last() {
            Some((&last, batch)) if last == self.inputs => batch,
            _ => {
                return Err(UnitError::Input {
                    unit: "linear",
                    index: 0,
                    why: format!(
                        "its shape {:?} does not end in {}, `W`'s columns",
                        x_shape, self.inputs
                    ),
                });
            }
        };
        let shape = [batch, &[self.outputs]].concat();
        if n == 0 {
            return Ok(vec![empty(shape)]);
        }
        let y = (x.on_device("linear", 0)?)
            .matmul(&self.wt)
            .and_then(|xw| xw.add(&self.b))
            .map_err(device("linear"))?;
        Ok(vec![given(y)])
    }
}

/// `relu`, version 1.
struct Relu;

impl Relu {
    fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        no_weights("relu", weights)?;
        Ok(Box::new(Relu))
    }
}

impl Unit for Relu {
    fn takes_device(&self) -> bool {
        true
    }

    fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
        let (x, shape, n) = one_f32_any("relu", inputs)?;
        if n == 0 {
            return Ok(vec![empty(shape)]);
        }
        let y = dash_mag::activation::relu(&x.on_device("relu", 0)?).map_err(device("relu"))?;
        Ok(vec![given(y)])
    }
}

/// `add`, version 1.
struct Add;

impl Add {
    fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        no_weights("add", weights)?;
        Ok(Box::new(Add))
    }
}

impl Unit for Add {
    fn takes_device(&self) -> bool {
        true
    }

    fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
        let [a, b] = inputs else {
            return Err(UnitError::Inputs {
                unit: "add",
                takes: 2,
                given: inputs.len(),
            });
        };
        let (a, a_shape, n) = f32_any("add", 0, a)?;
        let (b, b_shape, _) = f32_any("add", 1, b)?;
        if a_shape != b_shape {
            return Err(UnitError::Input {
                unit: "add",
                index: 1,
                why: format!("its shape {b_shape:?} is not input 0's, {a_shape:?}"),
            });
        }
        if n == 0 {
            return Ok(vec![empty(a_shape)]);
        }
        let y = (a.on_device("add", 0)?)
            .add(&b.on_device("add", 1)?)
            .map_err(device("add"))?;
        Ok(vec![given(y)])
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use mag_by::{Blob, DeviceId, Tolerance, Trust};

    use super::*;

    fn f32s(shape: &[u64], values: &[f32]) -> Value {
        Value::Host(HostTensor {
            dtype: Dtype::F32,
            shape: shape.to_vec(),
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        })
    }

    /// A value's shape and its elements' bits, so that +0 and -0 differ.
    fn bits(value: &Value) -> (Vec<u64>, Vec<u32>) {
        let t = value.clone().into_host().unwrap();
        assert_eq!(t.dtype, Dtype::F32);
        let bits = t
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&e| u32::from_le_bytes(e))
            .collect();
        (t.shape.clone(), bits)
    }

    fn of(shape: &[u64], values: &[f32]) -> (Vec<u64>, Vec<u32>) {
        bits(&f32s(shape, values))
    }

    fn unit(name: &str) -> mag_by::Unit {
        mag_by::Unit {
            name: name.into(),
            version: 1,
        }
    }

    fn make(name: &str, weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        Registry::builtin().make(&unit(name), weights)
    }

    /// A directory of this test's own, for its weights' files.
    fn dir(test: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mag-mar-dash-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A weight's file in `dir`: one tensor of `dtype` and `shape`, of `data`.
    fn file(dir: &Path, name: &str, dtype: Dtype, shape: &[u64], data: &[u8]) -> PathBuf {
        let path = dir.join(name);
        let file = crate::tensors::file(name, dtype, shape, data).unwrap();
        std::fs::write(&path, file).unwrap();
        path
    }

    fn f32_file(dir: &Path, name: &str, shape: &[u64], values: &[f32]) -> PathBuf {
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        file(dir, name, Dtype::F32, shape, &data)
    }

    /// A blob the weights name: a unit reads its file, not its hash.
    fn blob() -> Blob {
        Blob {
            hash: "sha256:00".into(),
            bytes: 0,
            keep: Trust::Site,
        }
    }

    fn weights<'a>(blob: &'a Blob, paths: &'a [PathBuf]) -> Vec<Weight<'a>> {
        paths.iter().map(|path| Weight { blob, path }).collect()
    }

    /// `W`, 2 by 3, and `b`.
    fn linear(dir: &Path) -> [PathBuf; 2] {
        [
            f32_file(dir, "w", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            f32_file(dir, "b", &[2], &[0.5, -1.0]),
        ]
    }

    #[test]
    fn linear_computes_x_times_w_transposed_plus_b() {
        let dir = dir("linear");
        let (blob, paths) = (blob(), linear(&dir));
        let mut linear = make("linear", &weights(&blob, &paths)).unwrap();
        // [1, -1, 2]·[1, 2, 3] + 0.5 and [1, -1, 2]·[4, 5, 6] - 1.
        let row = [1.0, -1.0, 2.0];
        assert_eq!(
            bits(&linear.step(&[f32s(&[3], &row)]).unwrap()[0]),
            of(&[2], &[5.5, 10.0])
        );
        // Rows, each on its own, of any rank.
        let rows = [1.0, -1.0, 2.0, 0.0, 1.0, 0.25];
        let want = [5.5, 10.0, 3.25, 5.5];
        assert_eq!(
            bits(&linear.step(&[f32s(&[2, 3], &rows)]).unwrap()[0]),
            of(&[2, 2], &want)
        );
        assert_eq!(
            bits(&linear.step(&[f32s(&[2, 1, 3], &rows)]).unwrap()[0]),
            of(&[2, 1, 2], &want)
        );
        // No rows: none out, of the shape they would have.
        assert_eq!(
            bits(&linear.step(&[f32s(&[0, 3], &[])]).unwrap()[0]),
            of(&[0, 2], &[])
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn linear_refuses_an_input_that_does_not_end_in_ws_columns() {
        let dir = dir("linear-input");
        let (blob, paths) = (blob(), linear(&dir));
        let mut linear = make("linear", &weights(&blob, &paths)).unwrap();
        for shape in [&[][..], &[2], &[3, 2], &[1, 2]] {
            let n = shape.iter().product::<u64>() as usize;
            assert!(
                matches!(
                    linear.step(&[f32s(shape, &vec![1.0; n])]),
                    Err(UnitError::Input {
                        unit: "linear",
                        index: 0,
                        ..
                    })
                ),
                "{shape:?}"
            );
        }
        let i32s = Value::Host(HostTensor {
            dtype: Dtype::I32,
            shape: vec![3],
            bytes: vec![0; 12],
        });
        assert!(matches!(
            linear.step(&[i32s]),
            Err(UnitError::Input { index: 0, .. })
        ));
        let two = [f32s(&[3], &[0.0; 3]), f32s(&[3], &[0.0; 3])];
        assert_eq!(
            linear.step(&two).err(),
            Some(UnitError::Inputs {
                unit: "linear",
                takes: 1,
                given: 2
            })
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn linear_holds_w_and_b_of_shapes_that_agree() {
        let dir = dir("linear-weights");
        let blob = blob();
        let refused = |paths: &[PathBuf]| make("linear", &weights(&blob, paths)).err();
        let [w, b] = linear(&dir);
        for given in [
            vec![],
            vec![w.clone()],
            vec![w.clone(), b.clone(), b.clone()],
        ] {
            assert_eq!(
                refused(&given),
                Some(UnitError::Weights {
                    unit: "linear",
                    holds: 2,
                    given: given.len()
                })
            );
        }
        let weight = |error: Option<UnitError>| match error {
            Some(UnitError::Weight { unit, index, why }) => (unit, index, why),
            other => panic!("{other:?}"),
        };
        // `W` of rank 1 or 3, or empty.
        for (name, shape) in [("w1", &[6][..]), ("w3", &[1, 2, 3]), ("w0", &[0, 3])] {
            let n = shape.iter().product::<u64>() as usize;
            let bad = f32_file(&dir, name, shape, &vec![1.0; n]);
            let (_, index, why) = weight(refused(&[bad, b.clone()]));
            assert_eq!(index, 0, "{why}");
        }
        // `b` not of `W`'s rows.
        for (name, shape) in [("b3", &[3][..]), ("b12", &[1, 2]), ("b0", &[])] {
            let n = shape.iter().product::<u64>() as usize;
            let bad = f32_file(&dir, name, shape, &vec![1.0; n]);
            let (_, index, why) = weight(refused(&[w.clone(), bad]));
            assert_eq!(index, 1, "{why}");
            assert!(why.contains("`W`'s rows"), "{why}");
        }
        // Not f32, not one tensor, not a safetensors file, not there.
        let i32s = file(&dir, "i32", Dtype::I32, &[2], &[0; 8]);
        let (_, _, why) = weight(refused(&[w.clone(), i32s]));
        assert!(why.contains("not F32"), "{why}");
        let view = |data| {
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2], data).unwrap()
        };
        let data = [0u8; 8];
        let both = safetensors::serialize([("w", view(&data)), ("b", view(&data))], None).unwrap();
        std::fs::write(dir.join("two"), both).unwrap();
        let (_, _, why) = weight(refused(&[w.clone(), dir.join("two")]));
        assert!(why.contains("2 tensors"), "{why}");
        std::fs::write(dir.join("text"), "W").unwrap();
        let (_, _, why) = weight(refused(&[dir.join("text"), b.clone()]));
        assert!(why.contains("no safetensors file"), "{why}");
        let (_, index, why) = weight(refused(&[w.clone(), dir.join("gone")]));
        assert_eq!(index, 1);
        assert!(why.contains("sha256:00"), "{why}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn relu_keeps_what_is_above_0_and_makes_the_rest_plus_0() {
        let mut relu = make("relu", &[]).unwrap();
        let x = [
            -2.0,
            -0.0,
            0.0,
            0.5,
            3.0,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -1e-45,
        ];
        let want = [0.0, 0.0, 0.0, 0.5, 3.0, 0.0, f32::INFINITY, 0.0];
        assert_eq!(
            bits(&relu.step(&[f32s(&[2, 4], &x)]).unwrap()[0]),
            of(&[2, 4], &want)
        );
        let (_, nan) = bits(&relu.step(&[f32s(&[1], &[f32::NAN])]).unwrap()[0]);
        assert!(f32::from_bits(nan[0]).is_nan());
        assert_eq!(
            bits(&relu.step(&[f32s(&[0], &[])]).unwrap()[0]),
            of(&[0], &[])
        );
        assert!(matches!(
            relu.step(&[]),
            Err(UnitError::Inputs { takes: 1, .. })
        ));
    }

    #[test]
    fn add_adds_two_tensors_of_one_shape_element_by_element() {
        let mut add = make("add", &[]).unwrap();
        let a = f32s(&[2, 2], &[1.0, 2.5, -3.0, 0.0]);
        let b = f32s(&[2, 2], &[0.5, -2.5, 4.0, -0.0]);
        assert_eq!(
            bits(&add.step(&[a.clone(), b.clone()]).unwrap()[0]),
            of(&[2, 2], &[1.5, 0.0, 1.0, 0.0])
        );
        // No broadcasting: one shape.
        for other in [
            f32s(&[4], &[0.0; 4]),
            f32s(&[2], &[0.0; 2]),
            f32s(&[], &[0.0]),
            f32s(&[2, 1], &[0.0; 2]),
            f32s(&[1, 2], &[0.0; 2]),
        ] {
            assert!(matches!(
                add.step(&[a.clone(), other]),
                Err(UnitError::Input {
                    unit: "add",
                    index: 1,
                    ..
                })
            ));
        }
        let i32s = Value::Host(HostTensor {
            dtype: Dtype::I32,
            shape: vec![2, 2],
            bytes: vec![0; 16],
        });
        assert!(matches!(
            add.step(&[i32s.clone(), b.clone()]),
            Err(UnitError::Input { index: 0, .. })
        ));
        assert!(matches!(
            add.step(&[a.clone(), i32s]),
            Err(UnitError::Input { index: 1, .. })
        ));
        for given in [vec![], vec![a.clone()], vec![a.clone(), b.clone(), b]] {
            assert_eq!(
                add.step(&given).err(),
                Some(UnitError::Inputs {
                    unit: "add",
                    takes: 2,
                    given: given.len()
                })
            );
        }
        let none = f32s(&[0, 3], &[]);
        assert_eq!(
            bits(&add.step(&[none.clone(), none]).unwrap()[0]),
            of(&[0, 3], &[])
        );
    }

    /// A value on the device, of `shape` and `values`.
    fn on_device(shape: &[usize], values: &[f32]) -> Value {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Value::Device(DeviceTensor(
            Tensor::from_bytes(&bytes, shape, DType::F32).unwrap(),
        ))
    }

    #[test]
    fn each_unit_takes_a_value_on_the_device_as_in_host_memory_and_gives_its_output_there() {
        let dir = dir("device");
        let (blob, paths) = (blob(), linear(&dir));
        let mut linear = make("linear", &weights(&blob, &paths)).unwrap();
        let mut relu = make("relu", &[]).unwrap();
        let mut add = make("add", &[]).unwrap();
        for unit in [&linear, &relu, &add] {
            assert!(unit.takes_device());
        }
        let rows = [1.0, -1.0, 2.0, 0.0, 1.0, 0.25];
        let from_host = linear.step(&[f32s(&[2, 3], &rows)]).unwrap().remove(0);
        let from_device = linear.step(&[on_device(&[2, 3], &rows)]).unwrap().remove(0);
        assert!(matches!(from_host, Value::Device(_)));
        assert!(matches!(from_device, Value::Device(_)));
        assert_eq!(bits(&from_device), of(&[2, 2], &[5.5, 10.0, 3.25, 5.5]));
        // One unit's output, taken by the next as it came.
        let y = relu.step(&[from_device]).unwrap().remove(0);
        assert!(matches!(y, Value::Device(_)));
        let sum = add
            .step(&[y.clone(), f32s(&[2, 2], &[1.0, 1.0, 1.0, 1.0])])
            .unwrap()
            .remove(0);
        assert_eq!(bits(&sum), of(&[2, 2], &[6.5, 11.0, 4.25, 6.5]));
        // The shape is read from the device: one that does not end in `W`'s columns is refused.
        assert!(matches!(
            linear.step(&[on_device(&[3, 2], &rows)]),
            Err(UnitError::Input {
                unit: "linear",
                index: 0,
                ..
            })
        ));
        // A device value not f32 is refused as one in host memory is.
        let i32s = Value::Device(DeviceTensor(Tensor::from_i32(&[1, 2], &[2]).unwrap()));
        assert!(matches!(
            relu.step(&[i32s]),
            Err(UnitError::Input {
                unit: "relu",
                index: 0,
                ..
            })
        ));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn relu_and_add_hold_no_weights() {
        let blob = blob();
        let paths = [PathBuf::from("w")];
        for name in ["relu", "add"] {
            assert!(matches!(
                make(name, &weights(&blob, &paths)).err(),
                Some(UnitError::Weights {
                    holds: 0,
                    given: 1,
                    ..
                })
            ));
        }
    }

    #[test]
    fn an_offer_offers_no_more_than_its_backend_reports() {
        let offer = |memory_bytes| {
            vec![Offer {
                device: DeviceId {
                    member: "m".into(),
                    index: 0,
                },
                backend: BACKEND,
                memory_bytes,
                tolerances: vec![Tolerance::F32],
                dtypes: vec![Dtype::F32],
                costs: vec![],
            }]
        };
        let memory = |offers: Vec<Offer>| offers[0].memory_bytes;
        // Listed above what the backend reports: the backend's figure.
        assert_eq!(memory(capped(offer(16 << 30), Some(8 << 30))), 8 << 30);
        // Below it, or equal, or with no figure reported: as listed.
        assert_eq!(memory(capped(offer(4 << 30), Some(8 << 30))), 4 << 30);
        assert_eq!(capped(offer(8 << 30), Some(8 << 30)), offer(8 << 30));
        assert_eq!(capped(offer(16 << 30), None), offer(16 << 30));
    }
}
