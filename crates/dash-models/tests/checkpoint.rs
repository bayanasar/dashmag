//! A checkpoint read from disk, in one file or in shards, against the same bytes read from memory,
//! bit for bit; what it refuses; and a decoder whose projections are packed in 4 bits against
//! transformers over the weights torch unpacks from the same file.
//!
//! `tests/fixtures/decoder/qwen2-gptq` is a small Qwen2-shaped model packed as GPTQ stores it, in
//! two shards, `k_proj` left dense, by `tools/record_decoder.py tiny-gptq`; `qwen3_5-gptq` is one
//! with a layer of linear attention and one of gated attention, as a model that also sees images is
//! published, tensors of the parts the loader passes over among its own. The published
//! checkpoints' tests are ignored by default. They need a directory of
//! Qwen2.5-0.5B-Instruct-GPTQ-Int4 (revision c34a4a91629f09f73a285f32dbd26106b033c654) at
//! `DASH_DECODER_GPTQ`, of the float model at `DASH_DECODER_SNAPSHOT`, and the records of
//! `tools/record_decoder.py checkpoint` and `gptq` at `DASH_DECODER_FIXTURES`:
//!   cargo test --release -p dash-models --test checkpoint -- --include-ignored

use std::path::{Path, PathBuf};

use dash_mag::ops::{QuantFormat, QuantOptions};
use dash_mag::{DType, Tensor};
use dash_models::checkpoint::gptq_options;
use dash_models::{Checkpoint, Decoder, DecoderConfig};
use safetensors::SafeTensors;

/// The device, one test at a time.
fn device() -> std::sync::MutexGuard<'static, ()> {
    static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    DEVICE.lock().unwrap_or_else(|e| e.into_inner())
}

fn fixtures(kind: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/decoder")
        .join(kind)
}

fn text(path: PathBuf) -> String {
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn config(dir: &Path) -> DecoderConfig {
    DecoderConfig::from_transformers(&text(dir.join("config.json"))).unwrap()
}

fn f32s(path: PathBuf) -> Vec<f32> {
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let words = bytes.as_chunks::<4>().0;
    words.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn json(path: PathBuf) -> serde_json::Value {
    serde_json::from_str(&text(path)).unwrap()
}

fn row(v: &serde_json::Value) -> Vec<i32> {
    let v = v.as_array().unwrap().iter();
    v.map(|x| x.as_i64().unwrap() as i32).collect()
}

fn rows(v: &serde_json::Value) -> Vec<Vec<i32>> {
    v.as_array().unwrap().iter().map(row).collect()
}

fn ids(rows: &[Vec<i32>]) -> Tensor {
    Tensor::from_i32(&rows.concat(), &[rows.len(), rows[0].len()]).unwrap()
}

/// The largest difference and the reference's largest magnitude, every difference finite.
fn gap(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len());
    let diffs: Vec<f32> = got.iter().zip(want).map(|(a, b)| (a - b).abs()).collect();
    assert!(diffs.iter().all(|d| d.is_finite()));
    let largest = |v: &[f32]| v.iter().fold(0f32, |m, x| m.max(x.abs()));
    (largest(&diffs), largest(want))
}

fn rms(a: &[f32], b: &[f32]) -> f64 {
    let sum: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    (sum / a.len() as f64).sqrt()
}

/// The tokens greedy from `prompt` through the cache, and the last position's logits.
fn greedy(model: &Decoder, prompt: &[Vec<i32>], n: usize) -> (Vec<Vec<i32>>, Vec<f32>) {
    let (hidden, mut cache) = model.prefill(&ids(prompt)).unwrap();
    let t = prompt[0].len();
    let last = hidden.slice(1, t - 1..t).unwrap().squeeze(1).unwrap();
    let mut logits = model.logits(&last).unwrap();
    let first = logits.to_f32().unwrap();
    let mut out = vec![Vec::new(); prompt.len()];
    for _ in 0..n {
        let next = logits.argmax(-1, false).unwrap();
        let next = next.as_dtype(DType::I32).unwrap();
        for (row, id) in out.iter_mut().zip(next.to_i32().unwrap()) {
            row.push(id);
        }
        logits = model
            .logits(&model.step(&next, &mut cache).unwrap())
            .unwrap();
    }
    (out, first)
}

/// A directory of its own under the system's temporary one, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("dash-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, name: &str, bytes: impl AsRef<[u8]>) {
        std::fs::write(self.0.join(name), bytes).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `bytes`' tensors dealt over `n` files in turn, with their index.
fn shard(bytes: &[u8], n: usize, dir: &Scratch) -> serde_json::Value {
    let file = SafeTensors::deserialize(bytes).unwrap();
    let mut names = file.names();
    names.sort_unstable();
    let mut map = serde_json::Map::new();
    for i in 0..n {
        let name = format!("model-{i}.safetensors");
        let part: Vec<_> = names.iter().skip(i).step_by(n).collect();
        for t in &part {
            map.insert(t.to_string(), name.clone().into());
        }
        let views = part.iter().map(|t| (**t, file.tensor(t).unwrap()));
        dir.write(&name, safetensors::serialize(views, None).unwrap());
    }
    let index = serde_json::json!({ "weight_map": map });
    dir.write("model.safetensors.index.json", index.to_string());
    index
}

#[test]
fn a_file_on_disk_and_its_shards_are_the_bytes_in_memory() {
    let _device = device();
    for kind in ["qwen2", "llama"] {
        let dir = fixtures(kind);
        let (config, bytes) = (
            config(&dir),
            std::fs::read(dir.join("model.safetensors")).unwrap(),
        );
        let prompt = rows(&json(dir.join("greedy.json"))["ids"]);
        let shards = Scratch::new(&format!("shards-{kind}"));
        shard(&bytes, 3, &shards);
        for dtype in [DType::F32, DType::BF16] {
            let want = Decoder::from_safetensors(&config, &bytes, dtype).unwrap();
            let want = greedy(&want, &prompt, 5);
            for path in [&dir, &dir.join("model.safetensors"), &shards.0] {
                let files = Checkpoint::open(path).unwrap();
                let model = Decoder::from_checkpoint(&config, &files, dtype).unwrap();
                assert!(
                    greedy(&model, &prompt, 5) == want,
                    "{kind} {dtype:?} from {}: not the same bits",
                    path.display()
                );
            }
        }
    }
}

fn refusal(path: impl AsRef<Path>) -> String {
    Checkpoint::open(path).unwrap_err().0
}

#[test]
fn a_checkpoint_that_is_not_whole_is_refused() {
    let _device = device();
    let dir = fixtures("qwen2");
    let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
    let scratch = Scratch::new("not-whole");
    assert!(refusal(&scratch.0).contains("model.safetensors"));

    // A file cut short, one longer than its header says, one with no header.
    let one = scratch.0.join("one.safetensors");
    scratch.write("one.safetensors", &bytes[..bytes.len() - 1]);
    assert!(refusal(&one).contains("incomplete"), "{}", refusal(&one));
    scratch.write("one.safetensors", [&bytes[..], &[0]].concat());
    assert!(refusal(&one).contains("its header gives"));
    scratch.write("one.safetensors", [255u8; 64]);
    assert!(refusal(&one).contains("not a safetensors file"));

    // The index against its files: a tensor it misplaces, one it leaves out, a file elsewhere,
    // and a file that is not there.
    let index = shard(&bytes, 2, &scratch);
    Checkpoint::open(&scratch.0).unwrap();
    let with = |edit: &dyn Fn(&mut serde_json::Map<String, serde_json::Value>)| {
        let mut changed = index.clone();
        edit(changed["weight_map"].as_object_mut().unwrap());
        scratch.write("model.safetensors.index.json", changed.to_string());
        refusal(&scratch.0)
    };
    let name = "model.norm.weight";
    let other = match index["weight_map"][name].as_str().unwrap() {
        "model-0.safetensors" => "model-1.safetensors",
        _ => "model-0.safetensors",
    };
    let why = with(&|m| drop(m.insert(name.into(), other.into())));
    assert!(why.contains(name), "{why}");
    let why = with(&|m| drop(m.remove(name)));
    assert!(why.contains(name), "{why}");
    for elsewhere in ["../model-0.safetensors", "/model-0.safetensors", ".."] {
        let why = with(&|m| drop(m.insert(name.into(), elsewhere.into())));
        assert!(why.contains("not a file beside it"), "{why}");
    }
    std::fs::remove_file(scratch.0.join("model-1.safetensors")).unwrap();
    let why = with(&|_| ());
    assert!(why.contains("model-1.safetensors"), "{why}");
}

#[test]
fn a_packed_decoder_is_transformers_over_the_unpacked_weights() {
    // What each file holds dense stays so; every other projection is packed.
    let qwen2 = [0, 1].map(|i| format!("model.layers.{i}.self_attn.k_proj"));
    packed_as_unpacked("qwen2-gptq", &qwen2);
    let hybrid = [
        "model.layers.0.linear_attn.in_proj_b",
        "model.layers.0.linear_attn.in_proj_a",
        "model.layers.1.self_attn.k_proj",
    ];
    packed_as_unpacked("qwen3_5-gptq", &hybrid.map(String::from));
}

fn packed_as_unpacked(kind: &str, left: &[String]) {
    let _device = device();
    let dir = fixtures(kind);
    let record = json(dir.join("greedy.json"));
    let (prompt, tokens) = (rows(&record["ids"]), rows(&record["greedy"]));
    let options = gptq_options(&text(dir.join("config.json")), QuantFormat::SymmetricV1)
        .unwrap()
        .unwrap();
    let files = Checkpoint::open(&dir).unwrap().with_gptq(options);
    let config = config(&dir);
    for (dtype, file, bound) in [
        (DType::F32, "logits.f32", 1e-5),
        (DType::BF16, "logits.bf16.f32", 3e-2),
    ] {
        let model = Decoder::from_checkpoint(&config, &files, dtype).unwrap();
        let dense: Vec<String> = model.linears().into_iter().map(|(n, _)| n).collect();
        assert_eq!(dense, left, "{kind}");
        let hidden = model.forward(&ids(&prompt)).unwrap();
        let got = model.logits(&hidden).unwrap().to_f32().unwrap();
        let (diff, scale) = gap(&got, &f32s(dir.join(file)));
        eprintln!("{kind} {dtype:?}: {diff:.3e} of {scale:.3}");
        assert!(
            diff <= bound * scale.max(1.0),
            "{kind} {dtype:?}: {diff:e} of {scale}"
        );
        if dtype == DType::F32 {
            assert_eq!(greedy(&model, &prompt, tokens[0].len()).0, tokens, "{kind}");
        }
    }
}

#[test]
fn packed_weights_are_read_as_the_caller_says_or_refused() {
    let _device = device();
    let dir = fixtures("qwen2-gptq");
    let config = config(&dir);
    let load = |options: Option<QuantOptions>| {
        let files = Checkpoint::open(&dir).unwrap();
        let files = match options {
            Some(options) => files.with_gptq(options),
            None => files,
        };
        Decoder::from_checkpoint(&config, &files, DType::F32).map_err(|e| e.0)
    };
    let v1 = QuantOptions::default().with_format(QuantFormat::SymmetricV1);
    assert!(load(Some(v1)).is_ok());
    let why = load(None).unwrap_err();
    assert!(why.contains("with_gptq"), "{why}");
    // The convention the file is not in: refused, naming the one it is in and the projection.
    let why = load(Some(QuantOptions::default())).unwrap_err();
    assert!(why.contains("in QuantFormat::SymmetricV1's"), "{why}");
    assert!(why.contains("self_attn.q_proj"), "{why}");
    // Another group is another shape of scales.
    let why = load(Some(v1.with_group(64))).unwrap_err();
    assert!(why.contains("qzeros"), "{why}");
    // The whole file in memory has no way to say how, and is refused too.
    let shards = std::fs::read(dir.join("model-00001-of-00002.safetensors")).unwrap();
    let why = Decoder::from_safetensors(&config, &shards, DType::F32).unwrap_err();
    assert!(why.0.contains("with_gptq"), "{why:?}");
}

#[test]
fn a_packed_projection_with_a_part_missing_is_refused() {
    let _device = device();
    let dir = fixtures("qwen2-gptq");
    let scratch = Scratch::new("part-missing");
    let mut all: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for i in 1..=2 {
        let bytes = std::fs::read(dir.join(format!("model-0000{i}-of-00002.safetensors"))).unwrap();
        for (name, t) in SafeTensors::deserialize(&bytes).unwrap().tensors() {
            all.push((name, t.dtype(), t.shape().to_vec(), t.data().to_vec()));
        }
    }
    let v1 = QuantOptions::default().with_format(QuantFormat::SymmetricV1);
    for (part, needed) in [("scales", true), ("qzeros", true), ("g_idx", false)] {
        let gone = format!("model.layers.1.mlp.up_proj.{part}");
        let views = all.iter().filter(|t| t.0 != gone).map(|(n, d, s, b)| {
            let view = safetensors::tensor::TensorView::new(*d, s.clone(), b).unwrap();
            (n.as_str(), view)
        });
        scratch.write(
            "model.safetensors",
            safetensors::serialize(views, None).unwrap(),
        );
        let files = Checkpoint::open(&scratch.0).unwrap().with_gptq(v1);
        let loaded = Decoder::from_checkpoint(&config(&dir), &files, DType::F32);
        match (needed, loaded) {
            (true, Err(why)) => assert!(why.0.contains(&gone), "{why:?}"),
            (false, Ok(_)) => {}
            (_, loaded) => panic!("without {gone}: {:?}", loaded.map(|_| "loaded")),
        }
    }
}

#[test]
fn a_quantization_this_reader_does_not_run_is_refused_by_its_settings() {
    let published = text(fixtures("qwen2-gptq").join("config.json"));
    let v1 = QuantFormat::SymmetricV1;
    let options = gptq_options(&published, v1).unwrap().unwrap();
    assert_eq!((options.group, options.format), (128, v1));
    // Named otherwise than the file's own word for it.
    let why = gptq_options(&published, QuantFormat::Symmetric).unwrap_err();
    assert!(why.0.contains("SymmetricV1"), "{why:?}");
    let with = |name: &str, value: serde_json::Value| {
        let mut json: serde_json::Value = serde_json::from_str(&published).unwrap();
        json["quantization_config"][name] = value;
        json.to_string()
    };
    for (name, value) in [
        ("quant_method", "awq".into()),
        ("bits", 8.into()),
        ("sym", false.into()),
        ("desc_act", true.into()),
        ("lm_head", true.into()),
        ("group_size", (-1).into()),
        ("checkpoint_format", "marlin".into()),
        ("pack_dtype", "int16".into()),
    ] {
        let why = gptq_options(&with(name, value), v1).unwrap_err();
        assert!(why.0.contains(name), "{why:?}");
    }
    // `gptq_v2` stores the zero itself, and a file that says neither is the caller's to name.
    let v2 = with("checkpoint_format", "gptq_v2".into());
    assert!(gptq_options(&v2, v1).is_err());
    assert!(gptq_options(&v2, QuantFormat::Symmetric).is_ok());
    let unsaid = with("checkpoint_format", serde_json::Value::Null);
    for format in [v1, QuantFormat::Symmetric] {
        assert_eq!(
            gptq_options(&unsaid, format).unwrap().unwrap().format,
            format
        );
    }
    let dense = text(fixtures("qwen2").join("config.json"));
    assert_eq!(gptq_options(&dense, v1).unwrap(), None);
}

fn from_env(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name}")))
}

#[test]
#[ignore = "needs Qwen2.5-0.5B-Instruct"]
fn a_published_file_on_disk_is_the_bytes_in_memory() {
    let _device = device();
    let dir = from_env("DASH_DECODER_SNAPSHOT");
    let mut config = config(&dir);
    config.max_positions = 512;
    let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
    let shards = Scratch::new("published");
    shard(&bytes, 5, &shards);
    let prompt = vec![(0..40).map(|i| i * 311 + 7).collect::<Vec<i32>>(); 2];
    for dtype in [DType::F32, DType::BF16] {
        let want = Decoder::from_safetensors(&config, &bytes, dtype).unwrap();
        let want = greedy(&want, &prompt, 8);
        for path in [&dir, &shards.0] {
            let files = Checkpoint::open(path).unwrap();
            let model = Decoder::from_checkpoint(&config, &files, dtype).unwrap();
            assert!(greedy(&model, &prompt, 8) == want, "{dtype:?}");
        }
    }
}

#[test]
#[ignore = "needs Qwen2.5-0.5B-Instruct-GPTQ-Int4, the float model's record and its own"]
fn a_published_packed_checkpoint_is_transformers_over_the_unpacked_weights() {
    let _device = device();
    let dir = from_env("DASH_DECODER_GPTQ");
    let record = from_env("DASH_DECODER_FIXTURES");
    let mut config = config(&dir);
    config.max_positions = 512;
    // The file says no checkpoint_format; its stored zeros are 7.
    let config_json = text(dir.join("config.json"));
    let options = gptq_options(&config_json, QuantFormat::SymmetricV1).unwrap();
    let files = Checkpoint::open(&dir).unwrap().with_gptq(options.unwrap());
    let prompt = vec![row(&json(record.join("prompt.json"))["ids"])];
    let stem = "qwen2.5-0.5b-instruct-gptq-int4";
    let tokens = json(record.join(format!("{stem}.greedy.json")));
    let exact = f32s(record.join(format!("{stem}.last.f32")));
    let float = f32s(record.join("qwen2.5-0.5b-instruct.last.f32"));
    for (dtype, suffix) in [(DType::F32, ""), (DType::BF16, ".bf16")] {
        let model = Decoder::from_checkpoint(&config, &files, dtype).unwrap();
        assert!(model.linears().is_empty(), "every projection is packed");
        let want = row(&tokens[format!("greedy{suffix}")]);
        let (got, last) = greedy(&model, &prompt, want.len());
        let torch = f32s(record.join(format!("{stem}.last{suffix}.f32")));
        let (diff, scale) = gap(&last, &torch);
        let (here, there) = (rms(&last, &exact), rms(&torch, &exact));
        eprintln!(
            "{dtype:?}: the last logits {diff:.3e} from transformers' over the unpacked weights \
             (of {scale:.3}); from its f32, rms {here:.3e} here, {there:.3e} in transformers at \
             this dtype; the quantization itself moves them by rms {:.3e} from the float model's",
            rms(&exact, &float)
        );
        match dtype {
            DType::F32 => assert!(diff <= 2e-4, "f32: {diff:e}"),
            _ => assert!(here <= 2.0 * there, "{dtype:?}: {here:e} against {there:e}"),
        }
        assert_eq!(got[0], want, "{dtype:?} greedy");
    }
}
