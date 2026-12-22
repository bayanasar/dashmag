//! The units a member's program carries: the functions a part runs, built into the binary and
//! found by the name and version the graph gives (`mag_by::Unit`).
//!
//! A [`Registry`] maps each unit's name and version to a constructor, [`Make`], which takes the
//! part's weights and returns the unit ready to run. A unit runs one step at a time
//! ([`Unit::step`]): one item in, its outputs out, each a [`Value`]. A value is a tensor in host
//! memory, or in a build with a backend feature a tensor on the member's device, kept there from
//! one part to the next on the member (`Value::Device`). A unit is given a device value only if
//! it says it takes one ([`Unit::takes_device`]); a unit that does not, as the built-in `split` and
//! `sum`, is given host values only, a device value brought back for it, so that a unit written for
//! host values is run as it was. Whatever goes to another member, or is a result, is brought to
//! host memory first.
//!
//! The registry of this program holds the built-in units ([`Registry::builtin`]):
//!
//! - `split`, version 1: one `f32` tensor of `n` elements, `n` even, to one of shape `[2, n/2]`:
//!   the same bytes, as two rows.
//! - `sum`, version 1: one `f32` tensor of any shape to its sum, of shape `[]`. The elements are
//!   added in order in `f64`, and the sum rounded to `f32` once, so that it is the same on every
//!   member.
//!
//! Neither holds weights, nor any state from one step to the next. A program built with a backend
//! feature (`flex`, `cuda`, `rocm` or `mlx`) carries the units over tensors besides, each written
//! once over `dash-mag` and run on the device the build chose:
//!
//! - `linear`, version 1: `x·Wᵀ + b`, holding two weights, `W` of shape `[out, in]` and `b` of
//!   shape `[out]`, each a safetensors file of one `f32` tensor. Its one input, `x`, is an `f32`
//!   tensor of shape `[..., in]`, of rank 1 or more, and its output of shape `[..., out]`: the
//!   product as the device's matmul rounds it, then `b` added, rounded once more.
//! - `relu`, version 1: one `f32` tensor of any shape to its elements where above 0, else +0; NaN
//!   stays NaN.
//! - `add`, version 1: two `f32` tensors of one shape to their sum, element by element.
//!
//! None of them holds any state from one step to the next.
//!
//! A program of your own carries units of yours besides these: a [`Registry`] made from
//! [`Registry::builtin`], your units [registered](Registry::register) in it, handed to
//! [`crate::program`], which is then the whole member program, as `mag-mar`'s own binary is with
//! the built-in units alone. Every member that is to run a part of yours runs that program; the
//! pool places a part only on a member whose program carries its unit. [`no_weights`],
//! [`one_f32`] and [`f32_input`] check what a unit is given as the built-in units check it.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use mag_by::{Blob, Dtype};

/// A value a unit takes or gives at a step.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Value {
    /// A tensor in host memory.
    Host(HostTensor),
    /// A tensor on the member's device, as `dash-mag` holds it: given by a unit over tensors and
    /// kept there for a part on the same member that takes it ([`Unit::takes_device`]).
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    Device(DeviceTensor),
}

impl Value {
    /// The value in host memory: itself if there already, else its elements read from the device,
    /// or why they could not be.
    pub fn into_host(self) -> Result<HostTensor, String> {
        match self {
            Value::Host(t) => Ok(t),
            #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
            Value::Device(t) => t.to_host(),
        }
    }
}

/// A tensor on the member's device, kept on the thread that made it, as `dash-mag` keeps its
/// tensors: a unit's step runs on its job's runner, so a device value given by one part is taken
/// by the next on the same thread.
#[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
#[derive(Clone, Debug)]
pub struct DeviceTensor(pub dash_mag::Tensor);

#[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
impl DeviceTensor {
    /// Its dtype, as an edge names it, where its elements can be read back into host memory as
    /// that dtype's bytes: the floating dtypes, `i32` and `bool`; `None` for any other (`i64`,
    /// which `dash-mag` reads back only narrowed to `i32`).
    pub fn dtype(&self) -> Option<Dtype> {
        match self.0.dtype() {
            dash_mag::DType::F64 => Some(Dtype::F64),
            dash_mag::DType::F32 => Some(Dtype::F32),
            dash_mag::DType::BF16 => Some(Dtype::Bf16),
            dash_mag::DType::F16 => Some(Dtype::F16),
            dash_mag::DType::I32 => Some(Dtype::I32),
            dash_mag::DType::Bool => Some(Dtype::Bool),
            _ => None,
        }
    }

    /// Its shape.
    pub fn shape(&self) -> Vec<u64> {
        self.0.shape().iter().map(|&d| d as u64).collect()
    }

    /// Its elements read from the device into host memory, little-endian, a byte for each
    /// `bool`; or why they could not be.
    pub fn to_host(&self) -> Result<HostTensor, String> {
        let dtype = self.dtype().ok_or_else(|| {
            format!(
                "its dtype {:?} is not one read back as an edge carries it",
                self.0.dtype()
            )
        })?;
        let bytes = match dtype {
            Dtype::I32 => (self.0.to_i32().map_err(|e| e.0)?)
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect(),
            Dtype::Bool => (self.0.to_bool().map_err(|e| e.0)?)
                .into_iter()
                .map(u8::from)
                .collect(),
            _ => self.0.to_bytes().map_err(|e| e.0)?,
        };
        Ok(HostTensor {
            dtype,
            shape: self.shape(),
            bytes,
        })
    }
}

/// Two device values are equal if their dtypes, shapes and elements are, read from the device.
#[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
impl PartialEq for DeviceTensor {
    fn eq(&self, other: &DeviceTensor) -> bool {
        matches!((self.to_host(), other.to_host()), (Ok(a), Ok(b)) if a == b)
    }
}

/// A tensor in host memory: its elements in row-major order over `shape`, each little-endian,
/// as a `mag_by::Tensor`'s body carries them.
#[derive(Clone, Debug, PartialEq)]
pub struct HostTensor {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub bytes: Vec<u8>,
}

/// A weight a part holds, as its unit is made with it: the blob the graph names, and the file
/// that holds its bytes on this member.
#[derive(Clone, Copy, Debug)]
pub struct Weight<'a> {
    pub blob: &'a Blob,
    pub path: &'a Path,
}

/// A function a part runs, made with the part's weights.
///
/// A unit stays on the thread that made it, which runs each of its steps: a unit over tensors
/// holds its weights on its device, as `dash-mag` tensors, which stay on the thread that made them.
pub trait Unit {
    /// Runs one step: one item's inputs, in the order of the part's edges into it, to its
    /// outputs, in the order of its edges out.
    fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError>;

    /// Whether it takes device values (`Value::Device`) as inputs. One that does not, as by
    /// default, is given host values only. A unit may give device values either way.
    fn takes_device(&self) -> bool {
        false
    }

    /// Runs the step back of the item its last [`Unit::step`] ran, for its part's back part
    /// (`mag_by::Part::with`), and updates its state from it: the cotangents in, in the order of
    /// the back part's edges into it, to the cotangents out, in the order of its edges out but
    /// its state edge. The runner calls it after the step of the same item, once each item, so a
    /// unit keeps one item's inputs for it. The optimiser is the unit's own. A unit that does not
    /// train, as by default, refuses it.
    fn back(&mut self, cotangents: &[Value]) -> Result<Vec<Value>, UnitError> {
        let _ = cotangents;
        Err(UnitError::NoBack)
    }

    /// Its state once the job's items are run, each tensor by name: its weights as they now are
    /// and its optimiser's state, written as one safetensors file on its back part's state edge,
    /// or on a learner's own (`mag_by::Graph::holds_state`). A unit that does not train, as by
    /// default, refuses it.
    fn state(&self) -> Result<Vec<(String, HostTensor)>, UnitError> {
        Err(UnitError::NoBack)
    }

    /// The seed of the item its next step runs on, `mag_by::item_seed` of the job's seed and the
    /// item's number: said by the runner before each step of a job that states a seed
    /// (`mag_by::Job::seed`), so that a unit that samples draws from it, and an item run again,
    /// after a member left or its result came too late, draws the same. A unit that draws
    /// nothing, as by default, takes no notice of it.
    fn seed(&mut self, seed: u64) {
        let _ = seed;
    }

    /// The version of the weight each result of its next step's batch was made under, in the
    /// batch's order: said by the runner before each step of a learner, a part that takes another's
    /// results K at a time (`mag_by::Edge::take`), and all 0 where it gives no versions
    /// (`mag_by::Edge::version_of`). They are the coordinator's word, those the ledger names for
    /// the steps that made the results: a learner that computes again what a rollout did, its
    /// log-probabilities say, does so under these, and not under one a result names itself. A
    /// unit that has no use for them, as by default, takes no notice.
    fn versions(&mut self, versions: &[u64]) {
        let _ = versions;
    }

    /// Takes `weight` as its weight of index `blob` from its next step on: the next version of
    /// that weight, which a learner gave (`mag_by::Edge::version_of`), handed to it at an item's
    /// boundary once the member holds every byte of it. True if it took it so; a unit that does
    /// not, as by default, is made again with its weights, that one replaced, which costs what
    /// making it costs.
    fn weight(&mut self, blob: usize, weight: Weight<'_>) -> Result<bool, UnitError> {
        let _ = (blob, weight);
        Ok(false)
    }
}

/// Makes a unit with the part's weights.
pub type Make = fn(&[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError>;

/// The units a program carries, by name and version.
#[derive(Clone, Default)]
pub struct Registry {
    units: BTreeMap<(String, u32), Make>,
    /// The units carried that train: each also carried as its back ([`mag_by::Unit::back`]).
    trained: std::collections::BTreeSet<(String, u32)>,
}

impl Registry {
    /// A registry with no units.
    pub fn new() -> Registry {
        Registry::default()
    }

    /// The built-in units, `split` and `sum`, each at version 1; and in a build with a backend
    /// feature, the units over tensors, `linear`, `relu` and `add`, each at version 1.
    pub fn builtin() -> Registry {
        let mut registry = Registry::new();
        registry.register("split", 1, Split::make);
        registry.register("sum", 1, Sum::make);
        #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
        crate::dash::register(&mut registry);
        registry
    }

    /// Carries `make` as the unit `name` at `version`, in place of one already carried there.
    pub fn register(&mut self, name: &str, version: u32, make: Make) {
        self.trained.remove(&(name.to_string(), version));
        self.units.insert((name.to_string(), version), make);
    }

    /// Carries `make` as [`Registry::register`] does, as a unit that trains: its back,
    /// `name.back` at `version`, is carried too, so that the pool places a back part that names
    /// it here. The back part runs on the unit its forward part's is made as ([`Unit::back`]),
    /// never on a unit of its own.
    pub fn register_trained(&mut self, name: &str, version: u32, make: Make) {
        self.units.insert((name.to_string(), version), make);
        self.trained.insert((name.to_string(), version));
    }

    /// Makes the unit the graph names, with the part's weights.
    pub fn make(
        &self,
        unit: &mag_by::Unit,
        weights: &[Weight<'_>],
    ) -> Result<Box<dyn Unit>, UnitError> {
        let make = self
            .units
            .get(&(unit.name.clone(), unit.version))
            .ok_or_else(|| UnitError::NotCarried(unit.clone()))?;
        make(weights)
    }

    /// The units it carries, in order of name, then version: a unit that trains followed by its
    /// back.
    pub fn carried(&self) -> Vec<mag_by::Unit> {
        let mut carried: Vec<mag_by::Unit> = (self.units.keys())
            .flat_map(|key| {
                let unit = mag_by::Unit {
                    name: key.0.clone(),
                    version: key.1,
                };
                let back = self.trained.contains(key).then(|| unit.back());
                std::iter::once(unit).chain(back)
            })
            .collect();
        carried.sort_by(|a, b| a.name.cmp(&b.name).then(a.version.cmp(&b.version)));
        carried.dedup();
        carried
    }
}

impl fmt::Debug for Registry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.carried()).finish()
    }
}

/// Why a unit was not made, or a step not run.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum UnitError {
    /// The program carries no unit of this name and version.
    NotCarried(mag_by::Unit),
    /// The unit holds this many weights, and was given another number.
    Weights {
        unit: &'static str,
        holds: usize,
        given: usize,
    },
    /// The step takes this many inputs, and was given another number.
    Inputs {
        unit: &'static str,
        takes: usize,
        given: usize,
    },
    /// An input is not a value the unit takes.
    Input {
        unit: &'static str,
        index: usize,
        why: String,
    },
    /// A weight, by its place among the part's, is not one the unit holds.
    Weight {
        unit: &'static str,
        index: usize,
        why: String,
    },
    /// The device refused or failed what the unit asked of it.
    Device { unit: &'static str, why: String },
    /// It does not train: it has no step back and no state ([`Unit::back`]).
    NoBack,
}

impl fmt::Display for UnitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UnitError::NotCarried(unit) => write!(
                f,
                "this program carries no unit `{}` at version {}",
                unit.name, unit.version
            ),
            UnitError::Weights { unit, holds, given } => {
                write!(f, "`{unit}` holds {holds} weights, and was given {given}")
            }
            UnitError::Inputs { unit, takes, given } => {
                write!(f, "`{unit}` takes {takes} inputs, and was given {given}")
            }
            UnitError::Input { unit, index, why } => {
                write!(f, "`{unit}`'s input {index}: {why}")
            }
            UnitError::Weight { unit, index, why } => {
                write!(f, "`{unit}`'s weight {index}: {why}")
            }
            UnitError::Device { unit, why } => write!(f, "`{unit}` on its device: {why}"),
            UnitError::NoBack => write!(f, "the unit does not train: it has no step back"),
        }
    }
}

impl std::error::Error for UnitError {}

/// Checks that a unit holding no weights was given none.
pub fn no_weights(unit: &'static str, weights: &[Weight<'_>]) -> Result<(), UnitError> {
    match weights.len() {
        0 => Ok(()),
        given => Err(UnitError::Weights {
            unit,
            holds: 0,
            given,
        }),
    }
}

/// The one input of a unit that takes one `f32` tensor, and its elements' count.
pub fn one_f32<'a>(
    unit: &'static str,
    inputs: &'a [Value],
) -> Result<(&'a HostTensor, usize), UnitError> {
    let [input] = inputs else {
        return Err(UnitError::Inputs {
            unit,
            takes: 1,
            given: inputs.len(),
        });
    };
    f32_input(unit, 0, input)
}

/// Input `index` of a unit, an `f32` tensor, and its elements' count.
pub fn f32_input<'a>(
    unit: &'static str,
    index: usize,
    input: &'a Value,
) -> Result<(&'a HostTensor, usize), UnitError> {
    let why = |why: String| UnitError::Input { unit, index, why };
    // Of one variant in a build without a backend, of two with one.
    #[allow(clippy::infallible_destructuring_match)]
    let t = match input {
        Value::Host(t) => t,
        #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
        Value::Device(_) => return Err(why("it is on the device, and not in host memory".into())),
    };
    if t.dtype != Dtype::F32 {
        return Err(why(format!("its dtype is {:?}, not F32", t.dtype)));
    }
    let n = t
        .shape
        .iter()
        .try_fold(1u64, |n, d| n.checked_mul(*d))
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| why(format!("its shape {:?} has too many elements", t.shape)))?;
    if n.checked_mul(4) != Some(t.bytes.len()) {
        return Err(why(format!(
            "its shape {:?} holds {n} elements, and it has {} bytes",
            t.shape,
            t.bytes.len()
        )));
    }
    Ok((t, n))
}

/// `split`, version 1.
struct Split;

impl Split {
    fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        no_weights("split", weights)?;
        Ok(Box::new(Split))
    }
}

impl Unit for Split {
    fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
        let (t, n) = one_f32("split", inputs)?;
        if n % 2 != 0 {
            return Err(UnitError::Input {
                unit: "split",
                index: 0,
                why: format!("it has {n} elements, an odd number"),
            });
        }
        Ok(vec![Value::Host(HostTensor {
            dtype: Dtype::F32,
            shape: vec![2, n as u64 / 2],
            bytes: t.bytes.clone(),
        })])
    }
}

/// `sum`, version 1.
struct Sum;

impl Sum {
    fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        no_weights("sum", weights)?;
        Ok(Box::new(Sum))
    }
}

impl Unit for Sum {
    fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
        let (t, _) = one_f32("sum", inputs)?;
        // From +0.0: `Iterator::sum` starts at -0.0, which an empty tensor would give.
        let sum = t
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&e| f64::from(f32::from_le_bytes(e)))
            .fold(0.0, |sum, e| sum + e);
        Ok(vec![Value::Host(HostTensor {
            dtype: Dtype::F32,
            shape: vec![],
            bytes: (sum as f32).to_le_bytes().to_vec(),
        })])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32s(shape: &[u64], values: &[f32]) -> Value {
        Value::Host(HostTensor {
            dtype: Dtype::F32,
            shape: shape.to_vec(),
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        })
    }

    #[test]
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    fn a_device_value_reads_back_as_the_bytes_its_edge_carries() {
        use dash_mag::{DType, Tensor};
        let back = |t: Tensor| DeviceTensor(t).to_host().unwrap();
        let f32s = back(Tensor::from_bytes(&[0, 0, 128, 63], &[1], DType::F32).unwrap());
        assert_eq!(
            (f32s.dtype, f32s.shape, f32s.bytes),
            (Dtype::F32, vec![1], vec![0, 0, 128, 63])
        );
        let i32s = back(Tensor::from_i32(&[1, -2], &[2]).unwrap());
        assert_eq!(
            (i32s.dtype, i32s.bytes),
            (
                Dtype::I32,
                [1i32.to_le_bytes(), (-2i32).to_le_bytes()].concat()
            )
        );
        let bools = back(Tensor::from_bool(&[true, false, true], &[3]).unwrap());
        assert_eq!((bools.dtype, bools.bytes), (Dtype::Bool, vec![1, 0, 1]));
        // Equal by what they hold.
        let a = DeviceTensor(Tensor::from_i32(&[3], &[1]).unwrap());
        assert_eq!(a, DeviceTensor(Tensor::from_i32(&[3], &[1]).unwrap()));
        assert_ne!(a, DeviceTensor(Tensor::from_i32(&[4], &[1]).unwrap()));
    }

    fn unit(name: &str, version: u32) -> mag_by::Unit {
        mag_by::Unit {
            name: name.into(),
            version,
        }
    }

    #[test]
    fn the_builtin_registry_carries_split_and_sum_at_version_1() {
        let registry = Registry::builtin();
        let mut carried = vec![unit("split", 1), unit("sum", 1)];
        // With a backend, the units over tensors too, in order of name.
        if cfg!(any(
            feature = "flex",
            feature = "cuda",
            feature = "rocm",
            feature = "mlx"
        )) {
            carried = ["add", "linear", "relu", "split", "sum"]
                .map(|name| unit(name, 1))
                .to_vec();
        }
        assert_eq!(registry.carried(), carried);
        for missing in [unit("split", 2), unit("mean", 1)] {
            assert_eq!(
                registry.make(&missing, &[]).err(),
                Some(UnitError::NotCarried(missing.clone()))
            );
        }
    }

    #[test]
    fn split_gives_the_same_bytes_as_two_rows() {
        let mut split = Registry::builtin().make(&unit("split", 1), &[]).unwrap();
        let values = [1.0, -2.5, 3.0, 0.25, 7.0, 8.0];
        assert_eq!(
            split.step(&[f32s(&[6], &values)]).unwrap(),
            [f32s(&[2, 3], &values)]
        );
        // Of any shape, its elements counted.
        assert_eq!(
            split.step(&[f32s(&[2, 2], &values[..4])]).unwrap(),
            [f32s(&[2, 2], &values[..4])]
        );
        for odd in [1, 3, 5] {
            assert!(matches!(
                split.step(&[f32s(&[odd as u64], &values[..odd])]),
                Err(UnitError::Input {
                    unit: "split",
                    index: 0,
                    ..
                })
            ));
        }
    }

    #[test]
    fn sum_adds_in_order_in_f64_and_rounds_once() {
        let mut sum = Registry::builtin().make(&unit("sum", 1), &[]).unwrap();
        assert_eq!(
            sum.step(&[f32s(&[2, 2], &[1.0, 2.0, 3.0, 4.5])]).unwrap(),
            [f32s(&[], &[10.5])]
        );
        // 2^24 + 1 + 1: added in f32 each 1 is lost to rounding, and the sum is 2^24; in f64 it
        // is 2^24 + 2, which f32 holds.
        let big = 16_777_216.0;
        assert_eq!(
            sum.step(&[f32s(&[3], &[big, 1.0, 1.0])]).unwrap(),
            [f32s(&[], &[big + 2.0])]
        );
        // No elements: +0.0, by its bits.
        assert_eq!(sum.step(&[f32s(&[0], &[])]).unwrap(), [f32s(&[], &[0.0])]);
    }

    #[test]
    fn an_input_a_unit_does_not_take_is_refused_with_why() {
        let registry = Registry::builtin();
        for name in ["split", "sum"] {
            let mut u = registry.make(&unit(name, 1), &[]).unwrap();
            assert_eq!(
                u.step(&[]).err(),
                Some(UnitError::Inputs {
                    unit: if name == "split" { "split" } else { "sum" },
                    takes: 1,
                    given: 0
                })
            );
            let two = [f32s(&[2], &[1.0, 2.0]), f32s(&[2], &[1.0, 2.0])];
            assert!(matches!(
                u.step(&two),
                Err(UnitError::Inputs { given: 2, .. })
            ));
            let bytes = Value::Host(HostTensor {
                dtype: Dtype::I32,
                shape: vec![2],
                bytes: vec![0; 8],
            });
            assert!(matches!(
                u.step(&[bytes]),
                Err(UnitError::Input { index: 0, .. })
            ));
            let short = Value::Host(HostTensor {
                dtype: Dtype::F32,
                shape: vec![2],
                bytes: vec![0; 4],
            });
            assert!(matches!(
                u.step(&[short]),
                Err(UnitError::Input { index: 0, .. })
            ));
            let long = Value::Host(HostTensor {
                dtype: Dtype::F32,
                shape: vec![2],
                bytes: vec![0; 12],
            });
            assert!(matches!(
                u.step(&[long]),
                Err(UnitError::Input { index: 0, .. })
            ));
        }
    }

    #[test]
    fn a_unit_holding_no_weights_is_not_made_with_any() {
        let blob = Blob {
            hash: "00".into(),
            bytes: 1,
            keep: mag_by::Trust::Site,
        };
        let weight = Weight {
            blob: &blob,
            path: Path::new("w"),
        };
        for name in ["split", "sum"] {
            assert!(matches!(
                Registry::builtin().make(&unit(name, 1), &[weight]).err(),
                Some(UnitError::Weights {
                    holds: 0,
                    given: 1,
                    ..
                })
            ));
        }
    }

    #[test]
    fn a_unit_registered_again_replaces_the_one_carried_there() {
        fn refuses(_: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            Err(UnitError::NotCarried(mag_by::Unit {
                name: "refuses".into(),
                version: 0,
            }))
        }
        let mut registry = Registry::builtin();
        registry.register("sum", 1, refuses);
        assert_eq!(registry.carried(), Registry::builtin().carried());
        assert!(registry.make(&unit("sum", 1), &[]).is_err());
        assert!(registry.make(&unit("split", 1), &[]).is_ok());
    }

    #[test]
    fn a_unit_that_trains_is_carried_with_its_back_and_one_that_does_not_refuses_a_step_back() {
        let mut registry = Registry::new();
        registry.register_trained("sum", 1, Sum::make);
        registry.register("split", 1, Split::make);
        let names = |r: &Registry| -> Vec<String> {
            r.carried()
                .iter()
                .map(|u| format!("{}@{}", u.name, u.version))
                .collect()
        };
        assert_eq!(names(&registry), ["split@1", "sum@1", "sum.back@1"]);
        // A back is never made as a unit of its own: its part runs on its forward's.
        assert!(matches!(
            registry.make(&unit("sum.back", 1), &[]),
            Err(UnitError::NotCarried(_))
        ));
        // Registered again as a unit that does not train, it is carried without its back.
        registry.register("sum", 1, Sum::make);
        assert_eq!(names(&registry), ["split", "sum"].map(|n| format!("{n}@1")));
        // A unit that does not train has no step back and no state.
        let mut sum = registry.make(&unit("sum", 1), &[]).unwrap();
        assert_eq!(sum.back(&[]).err(), Some(UnitError::NoBack));
        assert_eq!(sum.state().err(), Some(UnitError::NoBack));
    }
}
