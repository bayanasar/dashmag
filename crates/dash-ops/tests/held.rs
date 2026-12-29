//! What the kernels hold of the device's memory beside their outputs, against what the crate says
//! they do for a caller that sums it. The rules themselves are held on every build. The bytes are
//! held on a CubeCL device alone, as Flex runs the definitions, which hold none of this: to the
//! byte on CUDA, and on an RDNA4 card under ROCm.
//!
//! - `quant::decoding_runs`, and `quant::runs_held` where the device is asked: a packed product's
//!   partial sums.
//! - `gated_delta::chunk::chunks`: the states and the working rows of a prompt's chunks.
//! - `attention::blocked_keys`: the copy of the values that the forward on RDNA4's products reads.
//!   Elsewhere the test holds that there is none.
//! - `attention::most_splits`: a decoding step's partial sums, whole splits of them and no more
//!   than this. That no size of device makes more, a test of the module holds on every build.

use burn::tensor::DType;
use dash_ops::attention::blocked_keys;
use dash_ops::gated_delta::chunk::{CHUNK_SIZE, chunks};
use dash_ops::quant::{decoding_runs, runs_held};

/// Sequences end to end, each chunked on its own, never take more chunks than is said, and take
/// that many where each is of one token past a chunk's end.
#[test]
fn sequences_take_no_more_chunks_than_is_said() {
    let mut state = 7u64;
    let mut draw = |below: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % below
    };
    for sequences in 1..40 {
        for longest in [1, 63, 64, 65, 200, 1000] {
            let lens: Vec<usize> = (0..sequences).map(|_| 1 + draw(longest)).collect();
            let taken: usize = lens.iter().map(|n| n.div_ceil(CHUNK_SIZE)).sum();
            let tokens = lens.iter().sum();
            assert!(taken <= chunks(tokens, sequences), "{lens:?}");
        }
        // Each takes two chunks: one for its first 64 tokens, one for the last.
        let tokens = sequences * (CHUNK_SIZE + 1);
        assert_eq!(chunks(tokens, sequences), 2 * sequences);
    }
}

/// A product's runs: none past the rows the kernels take, one at least, never more than the
/// groups there are to split. In f32 every device holds these, RDNA4's matrix kernel taking none;
/// and sizes past any device, or none, are asked about like others.
#[test]
fn runs_are_of_whole_groups() {
    for rows in 1..=16 {
        for groups in [1, 2, 7, 32, 136] {
            for out in [1, 48, 1024, 4096, 17408, 1 << 17] {
                let runs = decoding_runs(rows, groups, out).expect("a few rows");
                assert!(
                    (1..=groups).contains(&runs),
                    "{rows} {groups} {out}: {runs}"
                );
            }
        }
    }
    assert_eq!(decoding_runs(17, 32, 4096), None);
    #[cfg(feature = "cubecl")]
    let device = common::cube_device();
    #[cfg(not(feature = "cubecl"))]
    let device = Default::default();
    for (rows, runs) in [(1, 16), (9, 16), (16, 16), (17, 0)] {
        let held = runs_held(&device, DType::F32, [rows, 4096, 4096], 128);
        assert_eq!(held, (runs > 0).then_some(runs), "{rows} rows");
    }
    for dtype in [DType::F32, DType::BF16] {
        let most = usize::MAX;
        assert_eq!(runs_held(&device, dtype, [most, 512, 512], 128), None);
        assert_eq!(runs_held(&device, dtype, [16, 0, 128], 128), Some(1));
    }
    for dtype in [DType::F64, DType::I32] {
        assert_eq!(runs_held(&device, dtype, [1, 4096, 4096], 128), None);
    }
}

/// The values' copy has room for every key, in whole pairs of blocks, and no pair more.
#[test]
fn a_copy_in_blocks_has_room_for_every_key() {
    for keys in 0..200 {
        let room = blocked_keys(keys);
        assert!(
            room >= keys && room < keys + 32 && room.is_multiple_of(32),
            "{keys}: {room}"
        );
    }
}

#[cfg(feature = "cubecl")]
mod common;

#[cfg(feature = "cubecl")]
mod on_the_device {
    use super::common::{cube_device, has, on_cuda};
    use burn::tensor::{DType, Device, Int, Tensor, TensorData};
    use dash_ops::attention::{
        AttentionMask, AttentionOptions, attention, attention_decode, blocked_keys,
        decode_kernels_take, kernels_take, most_splits, wmma_forward_takes,
    };
    use dash_ops::gated_delta::chunk::{
        self, CHUNK_SIZE, ChunkGatedDeltaOptions, chunk_gated_delta_rule, chunks,
    };
    use dash_ops::memory_usage;
    use dash_ops::quant::{self, QuantOptions, QuantizedWeight, quantized_linear, runs_held};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};

    /// One test at a time: the bytes in use are the device's.
    fn alone() -> std::sync::MutexGuard<'static, ()> {
        static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        ALONE.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// What is not held where other kernels run, or the definition. On CUDA these kernels do.
    fn elsewhere(device: &Device, what: &str) {
        assert!(!on_cuda(device), "{what}: CUDA turned the kernels away");
        println!("{what}: other kernels run here, or the definition");
    }

    fn in_use(device: &Device) -> u64 {
        memory_usage(device).expect("a CubeCL device").0
    }

    /// The most bytes in use while `f` runs, past those before: read by another thread
    /// throughout. The kernels' own buffers are held for a moment of the call, which one reading in
    /// many falls in, so it is run 40 times and on, to 4000, until they are as `expected`.
    fn most<T>(device: &Device, expected: impl Fn(u64) -> bool, f: impl Fn() -> T) -> u64 {
        drop(f());
        let mut most = 0;
        for run in 0..4000 {
            if run >= 40 && expected(most) {
                break;
            }
            device.sync().unwrap();
            let before = in_use(device);
            let (started, done) = (AtomicBool::new(false), AtomicBool::new(false));
            let seen = AtomicU64::new(0);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    while !done.load(SeqCst) {
                        seen.fetch_max(in_use(device), SeqCst);
                        started.store(true, SeqCst);
                    }
                });
                while !started.load(SeqCst) {
                    std::thread::yield_now();
                }
                let out = f();
                device.sync().unwrap();
                done.store(true, SeqCst);
                drop(out);
            });
            most = most.max(seen.load(SeqCst).saturating_sub(before));
        }
        most
    }

    /// Holds the most `f` has in use to `said` bytes: all of them, and no more but for a page of
    /// the kernels' shapes and strides.
    fn holds<T>(device: &Device, what: &str, said: usize, f: impl Fn() -> T) {
        let got = most(device, |got| got >= said as u64, f);
        println!("{what}: {got} of {said}");
        assert!(
            (said as u64..=said as u64 + 4096).contains(&got),
            "{what}: {got} held, {said} said"
        );
    }

    fn zeros<const D: usize>(shape: [usize; D], dtype: DType, device: &Device) -> Tensor<D> {
        let t = Tensor::<D>::zeros(shape, (device, dtype));
        device.sync().unwrap();
        t
    }

    #[test]
    fn a_packed_product_holds_its_runs_sums() {
        let _alone = alone();
        let device = cube_device();
        if !has(&device, DType::F16) || !has(&device, DType::BF16) {
            return;
        }
        let (inp, group) = (4096, 128);
        for out in [1024, 4096] {
            let words = TensorData::new(vec![0x7654_3210i32; inp / 8 * out], [inp / 8, out]);
            let zeros_at = vec![0x8888_8888u32 as i32; inp / group * out / 8];
            let weight = QuantizedWeight::from_gptq(
                Tensor::<2, Int>::from_data(words, (&device, DType::I32)),
                Tensor::<2, Int>::from_data(
                    TensorData::new(zeros_at, [inp / group, out / 8]),
                    (&device, DType::I32),
                ),
                Tensor::<2>::ones([inp / group, out], (&device, DType::F16)),
                None,
                QuantOptions::default(),
            )
            .unwrap();
            // With 1024 rows RDNA4's matrix kernel splits no inputs for the wider weight.
            let cases = [1, 5, 16, 17, 1024].map(|rows| (DType::BF16, 2, rows));
            for (dtype, size, rows) in cases.into_iter().chain([(DType::F32, 4, 16)]) {
                let x = zeros([rows, inp], dtype, &device);
                let y = rows * out * size;
                let what = format!("{dtype:?}, {rows} rows by {inp} x {out}");
                let run = || quantized_linear(x.clone(), &weight, None);
                let dims = [rows, inp, out];
                let takes = quant::kernels_take(&device, dtype, dims, group)
                    || quant::matrix_takes(&device, dtype, dims, group);
                match runs_held(&device, dtype, dims, group) {
                    Some(runs) if takes => {
                        holds(&device, &what, y + runs * rows * out * 4, run);
                    }
                    None if quant::prefill_takes(&device, dtype, dims, group) => {
                        holds(&device, &what, y + inp * out * size, run);
                    }
                    _ => elsewhere(&device, &what),
                }
            }
        }
    }

    #[test]
    fn the_gated_delta_rule_holds_its_chunks() {
        let _alone = alone();
        let device = cube_device();
        let (h, dk, dv) = (8, 128, 128);
        for (b, t, lens) in [
            (2, 1000, None),
            (1, 2048, None),
            (1, 1030, Some([65, 900, 1, 64])),
        ] {
            let int = DType::I32;
            let packed = lens.map(|l| (l.len(), int));
            if !chunk::kernels_take(&device, DType::F32, [b, t, h, dk, dv], packed)[0] {
                elsewhere(&device, &format!("[{b}, {t}, {h}, {dk}, {dv}]"));
                continue;
            }
            let of = |d| zeros([b, t, h, d], DType::F32, &device);
            let (q, k, v) = (of(dk), of(dk), of(dv));
            let single = zeros([b, t, h], DType::F32, &device);
            let ends = lens.map(|lens| {
                let mut ends = vec![0i32];
                lens.iter()
                    .for_each(|n| ends.push(ends[ends.len() - 1] + n));
                let shape = [ends.len()];
                Tensor::<1, Int>::from_data(TensorData::new(ends, shape), (&device, int))
            });
            let n = match lens {
                None => b * chunks(t, 1),
                Some(lens) => chunks(t, lens.len()),
            };
            // While the states pass, before there is an output: for each token of a chunk the
            // rows of W, U, the decayed keys and the values added, and its decay; the state each
            // chunk starts from; and the states before the first chunk and after the last.
            let prepared = n * CHUNK_SIZE * h * (2 * dk + 2 * dv + 1);
            let states = n * h * dk * dv;
            let last = lens.map_or(b, |l| l.len()) * h * dk * dv;
            let said = 4 * (prepared + states + 2 * last);
            let what = format!("[{b}, {t}, {h}, {dk}, {dv}]");
            holds(&device, &what, said, || {
                chunk_gated_delta_rule(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    single.clone(),
                    single.clone(),
                    None,
                    ends.clone(),
                    ChunkGatedDeltaOptions::default(),
                )
            });
        }
    }

    /// The copy of the values RDNA4's products read, whole pairs of blocks of keys; no such copy
    /// where other kernels run.
    #[test]
    fn a_pass_holds_the_values_in_blocks_where_its_products_ask_it() {
        let _alone = alone();
        let device = cube_device();
        let [b, tq, hq, hkv, d] = [2, 64, 8, 8, 128];
        for tk in [2048, 2049] {
            let dims = [b, tq, tk, hq, hkv, d];
            if !kernels_take(&device, DType::BF16, dims)[0] {
                elsewhere(&device, &format!("{dims:?}"));
                continue;
            }
            let q = zeros([b, tq, hq, d], DType::BF16, &device);
            let k = zeros([b, tk, hkv, d], DType::BF16, &device);
            let v = zeros([b, tk, hkv, d], DType::BF16, &device);
            let copy = match wmma_forward_takes(&device, DType::BF16, dims) {
                true => b * blocked_keys(tk) * hkv * d * 2,
                false => 0,
            };
            let said = b * tq * hq * d * 2 + b * tq * hq * 4 + copy;
            holds(&device, &format!("{dims:?}"), said, || {
                let options = AttentionOptions::default();
                attention(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    AttentionMask::None,
                    options,
                )
            });
        }
    }

    #[test]
    fn a_decoding_step_holds_no_more_than_the_most_splits() {
        let _alone = alone();
        let device = cube_device();
        for [b, s, hq, hkv, d] in [
            [1, 8192, 8, 2, 256],
            [4, 8192, 32, 8, 128],
            [32, 2048, 16, 4, 64],
            [64, 512, 16, 16, 64],
        ] {
            if !decode_kernels_take(&device, DType::BF16, [b, s, hq, hkv, d]) {
                elsewhere(&device, &format!("[{b}, {s}, {hq}, {hkv}, {d}]"));
                continue;
            }
            let q = zeros([b, hq, d], DType::BF16, &device);
            let k = zeros([b, s, hkv, d], DType::BF16, &device);
            let v = zeros([b, s, hkv, d], DType::BF16, &device);
            let output = b * hq * d * 2;
            // Whole splits' sums and nothing else, however many the device's processors make.
            let split = b * hq * (d + 1) * 4;
            let most_of_them = most_splits(b, s, hkv);
            // Not so before the output is allocated, where a reading can fall.
            let whole = |got| got >= output + split && (got - output) % split <= 4096;
            let got = most(
                &device,
                |got| whole(got as usize),
                || {
                    let options = AttentionOptions::default();
                    attention_decode(q.clone(), k.clone(), v.clone(), None, options)
                },
            ) as usize;
            let what = format!("[{b}, {s}, {hq}, {hkv}, {d}]");
            println!("{what}: {got}, {output} and {split} a split, {most_of_them} at most");
            assert!(whole(got), "{what}: {got} is not of whole splits");
            assert!(
                got <= output + most_of_them * split + 4096,
                "{what}: {got} held"
            );
        }
    }
}
