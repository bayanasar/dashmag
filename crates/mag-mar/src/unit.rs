//! The units a member's program carries: the functions a part runs, built into the binary and
//! found by the name and version the graph gives (`mag_by::Unit`).
//!
//! A [`Registry`] maps each unit's name and version to a constructor, [`Make`], which takes the
//! part's weights and returns the unit ready to run. A unit runs one step at a time
//! ([`Unit::step`]): one item in, its outputs out, each a [`Value`]. A value is a tensor in host
//! memory today, the units over tensors' too, which move their inputs to the device and their
//! outputs back at each step; [`Value`] is non-exhaustive so that a tensor kept on a device, from
//! one part to the next on one member, can be one too, without a unit already written changing.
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
}

/// Makes a unit with the part's weights.
pub type Make = fn(&[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError>;

/// The units a program carries, by name and version.
#[derive(Clone, Default)]
pub struct Registry {
    units: BTreeMap<(String, u32), Make>,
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
        self.units.insert((name.to_string(), version), make);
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

    /// The units it carries, in order of name, then version.
    pub fn carried(&self) -> Vec<mag_by::Unit> {
        self.units
            .keys()
            .map(|(name, version)| mag_by::Unit {
                name: name.clone(),
                version: *version,
            })
            .collect()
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
    let Value::Host(t) = input;
    let why = |why: String| UnitError::Input { unit, index, why };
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
}
