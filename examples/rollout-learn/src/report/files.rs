//! The results of a run as the door writes them out (`door result JOB DIR`): one file
//! `PART-ITEM.safetensors` a result, of one tensor, whose bytes' sha256 is the hash the ledger
//! counts it by. A file that is not the ledger's result is evidence of nothing, and is not read.

use std::collections::BTreeMap;
use std::path::Path;

/// Why there is no row of an item: its file is not there, is not the result the ledger counts, or
/// does not read as a row.
pub type Row<T> = Result<T, String>;

/// What the report reads of a rollout's row, its head ([`crate::pool::Rolled::row`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Rolled {
    pub problem: u64,
    pub version: u64,
    pub seed: u64,
    pub tokens: u64,
}

impl Rolled {
    pub fn from_row(row: &[f32]) -> Result<Rolled, String> {
        let head = (row.first_chunk::<8>())
            .ok_or_else(|| format!("a rollout's row of {} f32s", row.len()))?;
        Ok(Rolled {
            problem: head[0] as u64,
            version: head[1] as u64,
            seed: (head[2..6].iter().enumerate())
                .fold(0, |s, (i, &p)| s | ((p as u64) << (16 * i))),
            tokens: head[7] as u64,
        })
    }
}

/// The row of `part`'s result of `item` in `dir`, whose hash in the ledger is `hash`.
fn row(dir: &Path, part: &str, item: u64, hash: &str) -> Row<Vec<f32>> {
    let file = format!("{part}-{item}.safetensors");
    let bytes = std::fs::read(dir.join(&file)).map_err(|e| format!("{file}: {e}"))?;
    let read = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| format!("{file}: {e}"))?;
    let (_, view) = (read.tensors().into_iter().next()).ok_or(format!("{file} holds no tensor"))?;
    let found = mag_mar::store::hash_of(view.data());
    if found != hash {
        return Err(format!(
            "{file} is not the result the ledger counts: its bytes' hash is {found}, the ledger's \
             {hash}"
        ));
    }
    Ok((view.data().as_chunks::<4>().0.iter())
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// Each item's row, of the results of `part` counted by `hashes`, read by `read`.
pub fn rows<T>(
    dir: &Path,
    part: &str,
    hashes: &BTreeMap<u64, String>,
    read: impl Fn(&[f32]) -> Result<T, String>,
) -> BTreeMap<u64, Row<T>> {
    (hashes.iter())
        .map(|(&item, hash)| (item, row(dir, part, item, hash).and_then(|r| read(&r))))
        .collect()
}
