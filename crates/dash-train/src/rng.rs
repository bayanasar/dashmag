//! The seeded generator shuffles and augmentation draw from: `dash_mag::random::Rng`, xoshiro256++
//! seeded through SplitMix64, the one the gateway's models draw their initial weights and dropout's
//! masks from. Small, fast and the same on every platform.

pub use dash_mag::random::Rng;
