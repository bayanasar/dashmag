//! A member program of your own: `mag-mar`'s program, carrying a unit of yours besides the
//! built-in ones. Build it, and start it on each member that is to run a part of yours, as
//! `mag-mar` itself is started, with `MAG_START` naming the member's start file:
//!
//!     cargo build --release -p mag-mar --example own_units
//!     MAG_START=start.json target/release/examples/own_units
//!
//! Your own crate does the same with `mag-mar` as a dependency, and the features of the backend
//! it is to run on. A member running `mag-mar` itself does not carry `square`, and the pool places
//! no part of it there. Members running this program and members running `mag-mar` are one pool;
//! the door's commands are the same with either (`own_units door status`).
//!
//! The unit, `square`, version 1: one `f32` tensor of any shape to its elements squared, each
//! rounded once, in host memory. A unit over `dash-mag` tensors is written as `mag-mar`'s
//! `linear` is, in a program built with a backend feature.

use std::process::ExitCode;

use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};

/// `square`, version 1. It holds no weights, and nothing from one item to the next.
struct Square;

impl Square {
    /// Made with the part's weights, of which it takes none.
    fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        unit::no_weights("square", weights)?;
        Ok(Box::new(Square))
    }
}

impl Unit for Square {
    fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
        let (x, _) = unit::one_f32("square", inputs)?;
        let bytes = x
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|e| {
                let v = f32::from_le_bytes(*e);
                (v * v).to_le_bytes()
            })
            .collect();
        Ok(vec![Value::Host(HostTensor {
            dtype: x.dtype,
            shape: x.shape.clone(),
            bytes,
        })])
    }
}

/// The units this program carries: `mag-mar`'s own, and `square`.
pub fn units() -> Registry {
    let mut units = Registry::builtin();
    units.register("square", 1, Square::make);
    units
}

#[allow(dead_code)] // Not called where a test includes this file for its units.
fn main() -> ExitCode {
    mag_mar::program(units())
}
