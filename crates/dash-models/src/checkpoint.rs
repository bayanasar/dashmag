//! A checkpoint on disk: safetensors in one file, or in several with the index that says which
//! holds what (`model.safetensors.index.json`), as published checkpoints are. Opening one reads
//! the headers alone; each tensor's bytes are read when a model takes it and dropped once they are
//! on the device, so that the host holds one tensor at a time, three times over at most (as read,
//! as handed to the device, and as the device's driver stages it), and never a whole file. On CUDA
//! a model of 2.9 GiB whose largest tensor is 445 MiB took 1.3 GiB of the host as it loaded, where
//! [`crate::Decoder::from_safetensors`] took 3.7.
//!
//! # Weights in 4 bits
//!
//! A decoder's projections may be packed as GPTQ stores them, and run packed
//! ([`dash_mag::ops::quantized_linear`]). Which ones are is read from the files' headers,
//! projection by projection, as published files differ in it (one keeps every projection of
//! attention in floating point, another packs them all): a projection is packed where the file has
//! its `qweight`, and dense where it has its `weight`.
//!
//! A file quantized for this reader has these settings, in the names GPTQModel's `QuantizeConfig`
//! and a checkpoint's `quantization_config` give them, which [`gptq_options`] reads and checks:
//!
//! | setting | value | |
//! |---|---|---|
//! | `quant_method` | `gptq` | |
//! | `bits` | 4 | |
//! | `sym` | true | one zero, 8, for every weight |
//! | `desc_act` | false | groups in order; GPTQModel's `act_group_aware` may be either |
//! | `group_size` | 128 | 32 and 64 run on Burn's devices too, and MLX refuses them |
//! | `lm_head` | false | the output layer and the embeddings stay in floating point |
//! | `checkpoint_format` | `gptq` | preferred; or `gptq_v2`: the two conventions below |
//! | `pack_dtype` | `int32` | or not given |
//!
//! Each packed projection then has `qweight`, `qzeros` and, if the file gives it, `g_idx` in
//! `I32`, and `scales` in `F16`; its bias, where the family has one, and every other tensor are
//! floating. Settings that change only which values are chosen (the calibration set, the damping,
//! the search of a scale) are free.
//!
//! The zero 8 is stored in one of two conventions, and the caller names the one a file is in
//! ([`QuantFormat`]). Prefer GPTQ v1's, which stores 7 ([`QuantFormat::SymmetricV1`]): it is what
//! GPTQModel writes by default, under `checkpoint_format: "gptq"`, and what other readers of GPTQ
//! files take without being told. The other stores 8 ([`QuantFormat::Symmetric`]). The convention
//! is named and not guessed, since some published files hold either and say neither; every stored
//! zero is checked against it, and a file in the other is refused with an error that says which it
//! holds.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use dash_mag::ops::{QuantFormat, QuantOptions};
use dash_mag::{Error, Result};
use safetensors::tensor::{Dtype, Metadata};

/// The longest header read, as the `safetensors` crate has it.
const MAX_HEADER: u64 = 100_000_000;

/// The index's name in a checkpoint of several files, and the one file's in a checkpoint of one,
/// as transformers names them.
const INDEX: &str = "model.safetensors.index.json";
const SINGLE: &str = "model.safetensors";

/// Where one tensor's bytes are.
#[derive(Clone, Debug)]
struct Entry {
    file: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    start: u64,
    len: usize,
}

/// A safetensors checkpoint on disk, its headers read and its tensors not: what
/// [`crate::Decoder::from_checkpoint`] loads from, and what [`crate::memory`] sums before anything
/// is loaded. The files must stay as they are while it is open.
#[derive(Debug)]
pub struct Checkpoint {
    files: Vec<(PathBuf, Mutex<File>)>,
    tensors: BTreeMap<String, Entry>,
    gptq: Option<QuantOptions>,
}

fn at(path: &Path, what: impl std::fmt::Display) -> Error {
    Error(format!("{}: {what}", path.display()))
}

fn read_text(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).map_err(|e| at(path, e))
}

/// The files an index names, each once, and the tensors it puts in each.
fn indexed(path: &Path) -> Result<BTreeMap<String, Vec<String>>> {
    let json: serde_json::Value =
        serde_json::from_str(&read_text(path)?).map_err(|e| at(path, e))?;
    let map = json
        .get("weight_map")
        .and_then(|m| m.as_object())
        .ok_or_else(|| at(path, "no weight_map"))?;
    let mut files: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, file) in map {
        let file = file
            .as_str()
            .ok_or_else(|| at(path, format!("the file of {name} is not a name")))?;
        // A shard lies beside its index: a name that leads elsewhere is not one.
        if Path::new(file).file_name() != Some(file.as_ref()) {
            return Err(at(
                path,
                format!("{name} in {file:?}, not a file beside it"),
            ));
        }
        files
            .entry(file.to_string())
            .or_default()
            .push(name.clone());
    }
    if files.is_empty() {
        return Err(at(path, "an empty weight_map"));
    }
    Ok(files)
}

/// A file's header: its tensors, and where their bytes start.
fn header(path: &Path, file: &mut File) -> Result<(Metadata, u64)> {
    let total = file.metadata().map_err(|e| at(path, e))?.len();
    let mut size = [0u8; 8];
    file.read_exact(&mut size)
        .map_err(|e| at(path, format!("not a safetensors file: {e}")))?;
    let size = u64::from_le_bytes(size);
    if size > MAX_HEADER || size + 8 > total {
        return Err(at(
            path,
            format!("not a safetensors file: a header of {size} bytes in {total}"),
        ));
    }
    let mut text = vec![0u8; size as usize];
    file.read_exact(&mut text).map_err(|e| at(path, e))?;
    // Reading it checks each tensor's bytes against its shape and dtype, and that they follow one
    // another with no gap.
    let metadata: Metadata = serde_json::from_slice(&text)
        .map_err(|e| at(path, format!("not a safetensors file: {e}")))?;
    let start = size + 8;
    if start + metadata.data_len() as u64 != total {
        return Err(at(
            path,
            format!(
                "{total} bytes, where its header gives {}: an incomplete download?",
                start + metadata.data_len() as u64
            ),
        ));
    }
    Ok((metadata, start))
}

impl Checkpoint {
    /// Opens the checkpoint at `path`: a directory that holds `model.safetensors.index.json` or,
    /// without it, `model.safetensors`; or such an index, or one safetensors file, by its own
    /// name. Reads the headers and no tensor. Refuses a file cut short, an index that names a file
    /// not beside it, and one whose tensors are not those its files hold.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let path = match path.is_dir() {
            true if path.join(INDEX).exists() => path.join(INDEX),
            true => path.join(SINGLE),
            false => path.to_path_buf(),
        };
        let mut open = Self {
            files: Vec::new(),
            tensors: BTreeMap::new(),
            gptq: None,
        };
        if path.extension().is_none_or(|e| e != "json") {
            open.add(path, None)?;
            return Ok(open);
        }
        let beside = path.parent().unwrap_or(Path::new(""));
        for (file, names) in indexed(&path)? {
            open.add(beside.join(file), Some(names))?;
        }
        Ok(open)
    }

    /// Adds one file, whose tensors are `names` where an index gives them.
    fn add(&mut self, path: PathBuf, names: Option<Vec<String>>) -> Result<()> {
        let mut file = File::open(&path).map_err(|e| at(&path, e))?;
        let (metadata, start) = header(&path, &mut file)?;
        let held: HashMap<String, _> = metadata.tensors();
        if let Some(names) = names {
            if let Some(name) = names.iter().find(|n| !held.contains_key(*n)) {
                return Err(at(&path, format!("no {name}, which the index puts here")));
            }
            if held.len() != names.len() {
                let extra = held.keys().find(|k| !names.contains(k));
                return Err(at(
                    &path,
                    format!("holds {extra:?}, which the index does not put here"),
                ));
            }
        }
        for (name, info) in held {
            let (from, to) = info.data_offsets;
            let entry = Entry {
                file: self.files.len(),
                dtype: info.dtype,
                shape: info.shape.clone(),
                start: start + from as u64,
                len: to - from,
            };
            self.tensors.insert(name, entry);
        }
        self.files.push((path, Mutex::new(file)));
        Ok(())
    }

    /// The same checkpoint, its packed projections read as `options` says: the group, and which
    /// convention its zeros are stored in. Without this a file with packed projections is refused
    /// when a model takes one.
    pub fn with_gptq(self, options: QuantOptions) -> Self {
        Self {
            gptq: Some(options),
            ..self
        }
    }

    /// How packed projections are read, where [`Checkpoint::with_gptq`] said.
    pub fn gptq(&self) -> Option<QuantOptions> {
        self.gptq
    }

    /// The tensors' names, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Whether the files hold the projection `path` packed: its `qweight`.
    pub fn is_packed(&self, path: &str) -> bool {
        self.tensors.contains_key(&format!("{path}.qweight"))
    }

    pub(crate) fn info(&self, name: &str) -> Option<(Dtype, &[usize])> {
        self.tensors.get(name).map(|e| (e.dtype, &e.shape[..]))
    }

    /// The bytes of `name`, read now.
    pub(crate) fn read(&self, name: &str) -> Result<Vec<u8>> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| Error(format!("no tensor {name}")))?;
        let (path, file) = &self.files[entry.file];
        let mut bytes = vec![0u8; entry.len];
        let mut file = file.lock().unwrap_or_else(|e| e.into_inner());
        file.seek(SeekFrom::Start(entry.start))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|e| at(path, format!("{name}: {e}")))?;
        Ok(bytes)
    }
}

/// How a checkpoint's packed projections are read, from its `config.json`: `None` where it has no
/// `quantization_config`, and its weights are dense. `format` is the convention its zeros are
/// stored in, which the caller names. Refuses a quantization whose settings are not those of
/// [this module's table](self), and a `checkpoint_format` that contradicts `format` (`gptq` is
/// [`QuantFormat::SymmetricV1`], `gptq_v2` [`QuantFormat::Symmetric`]); a file that gives none is
/// taken at the caller's word, and its stored zeros checked when it is loaded.
pub fn gptq_options(config_json: &str, format: QuantFormat) -> Result<Option<QuantOptions>> {
    let json: serde_json::Value =
        serde_json::from_str(config_json).map_err(|e| Error(format!("config.json: {e}")))?;
    let text = json.get("text_config");
    let Some(q) = json
        .get("quantization_config")
        .or_else(|| text.and_then(|t| t.get("quantization_config")))
        .filter(|q| !q.is_null())
    else {
        return Ok(None);
    };
    let refuse = |name: &str, want: &str| {
        let got = q.get(name).unwrap_or(&serde_json::Value::Null);
        Err(Error(format!(
            "config.json: quantization_config's {name} is {got}; {want} is read here"
        )))
    };
    let is = |name: &str, want: serde_json::Value| q.get(name) == Some(&want);
    if !is("quant_method", "gptq".into()) {
        return refuse("quant_method", "\"gptq\"");
    }
    if !is("bits", 4.into()) {
        return refuse("bits", "4");
    }
    if !is("sym", true.into()) {
        return refuse("sym", "true");
    }
    if !is("desc_act", false.into()) {
        return refuse("desc_act", "false");
    }
    if is("lm_head", true.into()) {
        return refuse("lm_head", "false");
    }
    if q.get("pack_dtype").is_some_and(|p| p != "int32") {
        return refuse("pack_dtype", "\"int32\"");
    }
    let Some(group) = q
        .get("group_size")
        .and_then(|g| g.as_u64())
        .filter(|&g| g > 0)
    else {
        return refuse("group_size", "a count above 0");
    };
    let stated = match q.get("checkpoint_format").and_then(|f| f.as_str()) {
        None => format,
        Some("gptq") => QuantFormat::SymmetricV1,
        Some("gptq_v2") => QuantFormat::Symmetric,
        Some(_) => return refuse("checkpoint_format", "\"gptq\" or \"gptq_v2\""),
    };
    if stated != format {
        return Err(Error(format!(
            "config.json: checkpoint_format says QuantFormat::{stated:?}, and the caller named \
             QuantFormat::{format:?}"
        )));
    }
    Ok(Some(
        QuantOptions::default()
            .with_group(group as usize)
            .with_format(format),
    ))
}
