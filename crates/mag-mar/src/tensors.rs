//! The files a job's items are handed in as, and its results written out as, at the door, and a
//! part's weights are kept as: each a safetensors file of one tensor. In the store and on a link a
//! tensor is its bytes alone, little-endian and row-major, kept by their hash; its dtype and shape
//! go beside it, in the ledger (`mag_by::InputItems`, `mag_by::Change::Result`) and in the job's
//! work.

use mag_by::Dtype;
use safetensors::{Dtype as Stored, SafeTensors, tensor::TensorView};

/// The dtype a safetensors file stores as `dtype`, if this crate carries it.
fn of(dtype: Stored) -> Option<Dtype> {
    Some(match dtype {
        Stored::F64 => Dtype::F64,
        Stored::F32 => Dtype::F32,
        Stored::BF16 => Dtype::Bf16,
        Stored::F16 => Dtype::F16,
        Stored::I64 => Dtype::I64,
        Stored::I32 => Dtype::I32,
        Stored::I8 => Dtype::I8,
        Stored::U8 => Dtype::U8,
        Stored::BOOL => Dtype::Bool,
        _ => return None,
    })
}

/// How a safetensors file stores `dtype`: `Bytes` as `U8`.
fn stored(dtype: Dtype) -> Stored {
    match dtype {
        Dtype::F64 => Stored::F64,
        Dtype::F32 => Stored::F32,
        Dtype::Bf16 => Stored::BF16,
        Dtype::F16 => Stored::F16,
        Dtype::I64 => Stored::I64,
        Dtype::I32 => Stored::I32,
        Dtype::I8 => Stored::I8,
        Dtype::U8 | Dtype::Bytes => Stored::U8,
        Dtype::Bool => Stored::BOOL,
    }
}

/// Whether a tensor stored as `dtype` is one of `wanted`: `Bytes` is stored as `U8`.
pub(crate) fn meets(dtype: Dtype, wanted: Dtype) -> bool {
    dtype == wanted || (dtype == Dtype::U8 && wanted == Dtype::Bytes)
}

/// Whether a tensor of `dtype` and `shape` is `bytes` long: what a result is written out as at
/// the door, and so what a part's output and a tensor on a link are held to.
pub(crate) fn fills(dtype: Dtype, shape: &[u64], bytes: u64) -> bool {
    shape
        .iter()
        .try_fold(crate::work::element_bytes(dtype), |n, &d| n.checked_mul(d))
        == Some(bytes)
}

/// The one tensor of the safetensors file `file` holds: its dtype, its shape, and its bytes.
/// Refused, with why, if it is no safetensors file, holds other than one tensor, or stores a
/// dtype this crate does not carry.
pub(crate) fn one(file: &[u8]) -> Result<(Dtype, Vec<u64>, &[u8]), String> {
    let tensors =
        SafeTensors::deserialize(file).map_err(|e| format!("it is no safetensors file ({e})"))?;
    let names = tensors.names();
    let [name] = names.as_slice() else {
        return Err(format!("it holds {} tensors, not one", names.len()));
    };
    let view = tensors
        .tensor(name)
        .map_err(|e| format!("its tensor `{name}` cannot be read ({e})"))?;
    let dtype = of(view.dtype()).ok_or_else(|| {
        format!(
            "its tensor `{name}` is {:?}, which mag does not carry",
            view.dtype()
        )
    })?;
    let shape = view.shape().iter().map(|&n| n as u64).collect();
    Ok((dtype, shape, view.data()))
}

/// A safetensors file of the one tensor `name`, of `dtype` and `shape`, its bytes `data`.
pub(crate) fn file(
    name: &str,
    dtype: Dtype,
    shape: &[u64],
    data: &[u8],
) -> Result<Vec<u8>, String> {
    let shape: Vec<usize> = shape
        .iter()
        .map(|&n| usize::try_from(n).map_err(|_| format!("a dimension of {n} is too long here")))
        .collect::<Result<_, _>>()?;
    let view = TensorView::new(stored(dtype), shape, data).map_err(|e| e.to_string())?;
    safetensors::serialize([(name, view)], None).map_err(|e| e.to_string())
}

/// A safetensors file of the tensors `named`, each by its name: a unit's state
/// ([`crate::unit::Unit::state`]). Or why not: two of one name, or a tensor its bytes do not fill.
pub(crate) fn files(named: &[(String, crate::unit::HostTensor)]) -> Result<Vec<u8>, String> {
    let mut views = Vec::with_capacity(named.len());
    for (name, t) in named {
        let shape: Vec<usize> = (t.shape.iter())
            .map(|&n| {
                usize::try_from(n).map_err(|_| format!("a dimension of {n} is too long here"))
            })
            .collect::<Result<_, _>>()?;
        let view = TensorView::new(stored(t.dtype), shape, &t.bytes)
            .map_err(|e| format!("`{name}`: {e}"))?;
        views.push((name.as_str(), view));
    }
    let names: std::collections::BTreeSet<&str> = views.iter().map(|(n, _)| *n).collect();
    if names.len() != views.len() {
        return Err("two of its tensors have one name".into());
    }
    safetensors::serialize(views, None).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tensor_written_as_a_file_is_read_back_as_it_was() {
        let data: Vec<u8> = (0..24).collect();
        let written = file("sum", Dtype::F32, &[2, 3], &data).unwrap();
        assert_eq!(one(&written).unwrap(), (Dtype::F32, vec![2, 3], &data[..]));
        // `Bytes` is stored as `U8`, and read back as that, which meets it.
        let bytes = file("raw", Dtype::Bytes, &[24], &data).unwrap();
        let (dtype, _, _) = one(&bytes).unwrap();
        assert_eq!(dtype, Dtype::U8);
        assert!(meets(dtype, Dtype::Bytes) && !meets(Dtype::F32, Dtype::Bytes));
        // A shape the bytes do not fill is refused.
        assert!(file("sum", Dtype::F32, &[2, 4], &data).is_err());
    }

    #[test]
    fn a_file_that_is_not_one_tensor_mag_carries_is_refused_with_why() {
        assert!(
            one(b"not a file")
                .unwrap_err()
                .contains("no safetensors file")
        );
        let data = [0u8; 8];
        let two = safetensors::serialize(
            [
                (
                    "a",
                    TensorView::new(Stored::F32, vec![2], &data[..]).unwrap(),
                ),
                (
                    "b",
                    TensorView::new(Stored::F32, vec![2], &data[..]).unwrap(),
                ),
            ],
            None,
        )
        .unwrap();
        assert!(one(&two).unwrap_err().contains("holds 2 tensors"));
        let u16 = safetensors::serialize(
            [(
                "a",
                TensorView::new(Stored::U16, vec![4], &data[..]).unwrap(),
            )],
            None,
        )
        .unwrap();
        assert!(one(&u16).unwrap_err().contains("which mag does not carry"));
    }

    #[test]
    fn a_tensor_fills_its_bytes_only_in_its_shape() {
        assert!(fills(Dtype::F32, &[], 4));
        assert!(fills(Dtype::F32, &[2, 3], 24));
        assert!(fills(Dtype::Bytes, &[16], 16));
        assert!(!fills(Dtype::F32, &[2], 4));
        assert!(!fills(Dtype::Bytes, &[], 16));
        assert!(!fills(Dtype::F32, &[u64::MAX, 2], 8), "no overflow");
    }
}
