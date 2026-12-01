//! A PyTorch checkpoint (`.pth`) as safetensors, read in Rust with no model built: the tensors of
//! the checkpoint, renamed, in the file every model here reads.
//!
//! burn-store's PyTorch reader (the `pytorch-reader` crate) parses the checkpoint; nothing of
//! Burn's module system is involved, so the same bytes come out whichever device dash-mag is built
//! for. The tensors are written as they are stored, each in its own dtype, but for torch's
//! `num_batches_tracked` counters, which no model here reads and which are left out. Whether the
//! file is the model's is the model's to say: `from_safetensors` refuses a file missing a tensor it
//! names, or holding one it does not.

use std::collections::BTreeMap;
use std::path::Path;

use pytorch_reader::{DType, PytorchReader};
use regex::Regex;
use safetensors::tensor::{Dtype, TensorView};

fn dtype(d: DType) -> Dtype {
    match d {
        DType::F64 => Dtype::F64,
        DType::F32 => Dtype::F32,
        DType::F16 => Dtype::F16,
        DType::BF16 => Dtype::BF16,
        DType::I64 => Dtype::I64,
        DType::I32 => Dtype::I32,
        DType::I16 => Dtype::I16,
        DType::I8 => Dtype::I8,
        DType::U64 => Dtype::U64,
        DType::U32 => Dtype::U32,
        DType::U16 => Dtype::U16,
        DType::U8 => Dtype::U8,
        DType::Bool => Dtype::BOOL,
    }
}

/// The checkpoint at `path` as safetensors bytes. `key` selects the entry holding the weights when
/// the checkpoint is a dictionary of more than weights (a training checkpoint's `state_dict`).
/// `remap` renames tensors first, as `(regex, replacement)` pairs applied in turn, for checkpoints
/// whose names differ from the model's (torchvision's `classifier.0` and `classifier.3`, for one).
/// Two tensors renamed to one name are refused.
pub fn to_safetensors(
    path: impl AsRef<Path>,
    key: Option<&str>,
    remap: &[(&str, &str)],
) -> Result<Vec<u8>, String> {
    let path = path.as_ref();
    let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let reader = match key {
        Some(key) => PytorchReader::with_top_level_key(path, key),
        None => PytorchReader::new(path),
    }
    .map_err(|e| at(&e))?;
    let remap = remap
        .iter()
        .map(|(from, to)| {
            Regex::new(from)
                .map(|r| (r, *to))
                .map_err(|e| format!("--remap {from:?}: {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    // In name order, so that the same checkpoint gives the same bytes.
    let mut tensors = BTreeMap::new();
    for (name, tensor) in reader.into_tensors() {
        if name.ends_with("num_batches_tracked") {
            continue;
        }
        let renamed = remap
            .iter()
            .fold(name.clone(), |n, (r, to)| r.replace(&n, *to).into_owned());
        if !cfg!(target_endian = "little") && tensor.dtype().size() > 1 {
            return Err(at(&"safetensors is little-endian, and this machine is not"));
        }
        let bytes = tensor.read().map_err(|e| at(&e))?;
        let value = (dtype(tensor.dtype()), tensor.shape().to_vec(), bytes);
        if tensors.insert(renamed.clone(), (name, value)).is_some() {
            return Err(at(&format!("two tensors renamed to {renamed:?}")));
        }
    }
    let views = tensors
        .iter()
        .map(|(name, (_, (dtype, shape, bytes)))| {
            TensorView::new(*dtype, shape.clone(), bytes)
                .map(|v| (name.clone(), v))
                .map_err(|e| at(&e))
        })
        .collect::<Result<Vec<_>, _>>()?;
    safetensors::serialize(views, None).map_err(|e| at(&e))
}
