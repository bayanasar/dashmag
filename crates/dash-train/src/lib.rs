//! A training loop for multi-head classifiers over dash-mag, written to the recipe a PyTorch run
//! used.
//!
//! The model is `dash_models::mag::MobileNetV3Small`, over dash-mag's tensor, and every module
//! training uses is `dash-mag`'s, each written once and held there to values recorded from
//! PyTorch: the multi-head loss (`dash_mag::loss`), AdamW (`dash_mag::optim`), `OneCycleLR`
//! (`dash_mag::schedule`), the generator initial weights and dropout's masks are drawn from
//! (`dash_mag::random`), macro-F1 (`dash_mag::metrics`) and the choice of a calibration shift
//! (`dash_mag::calibrate`). The loop runs on the side and device the build has, as dash-mag
//! chooses at compile time.
//!
//! The loop is [`train`], with [`train::predict`]; [`data`] and [`cache`], which read and write the
//! decoded frames it trains on; [`calibrate::calibrate`], which calibrates a trained run on a
//! cache; and the `dash-train` command line. A training loop is the application's, not the
//! library's: these parts are moving to the application that uses them.
//!
//! Until the Burn module is removed, the step it took is kept as the reference the loop's step is
//! held to (`tests/step.rs`), with the Burn-tensor modules it used, each reproduced as PyTorch
//! computes it and checked against PyTorch's values:
//! - [`loss`]: cross-entropy per head, class-weighted, masked targets dropped, reduced as
//!   PyTorch's weighted mean; the heads with a target in the batch averaged.
//! - [`optim`]: AdamW as `torch.optim.AdamW` computes it, with beta1 set per step; with
//!   the schedules attached, held to PyTorch over a whole schedule.
//! - [`schedule`]: `OneCycleLR` as a Burn scheduler, over `dash_mag::schedule::OneCycle`.
//!
//! Not reproduced, and stated:
//! - Random streams. Shuffles, crops, flips, dropout masks and the heads' initial weights
//!   come from `dash_mag::random`'s generator, not PyTorch's, so a seed here is not the same
//!   run as that seed there. Comparisons are between sets of seeds.
//! - The crop's resize. torchvision resizes a `uint8` crop with its own antialiased
//!   bilinear filter; here it is `dash-image`'s, which is Pillow's.
//!
//! Batch norm's running variance is PyTorch's, the unbiased one. The Burn module kept the biased
//! one, smaller by a factor (n - 1) / n, n the values per channel in a batch.

pub mod cache;
pub mod calibrate;
pub mod data;
pub mod loss;
pub mod optim;
pub mod rng;
pub mod schedule;
pub mod train;
