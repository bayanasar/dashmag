//! `mag-mar`: the program a host starts on each member of a pool, with `MAG_START` naming its
//! start file, carrying the built-in units ([`mag_mar::unit::Registry::builtin`]); and
//! `mag-mar door ...`, the door's command, run on the coordinator's machine. What it does and its
//! exit status are [`mag_mar::program`]'s.

use std::process::ExitCode;

fn main() -> ExitCode {
    mag_mar::program(mag_mar::unit::Registry::builtin())
}
