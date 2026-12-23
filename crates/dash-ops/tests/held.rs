//! What the kernels hold of the device's memory beside their outputs, against what the crate says
//! they do for a caller that sums it. The rules themselves are held on every build. The bytes are
//! held on a CubeCL device alone, as Flex runs the definitions, which hold none of this: to the
//! byte on CUDA. Not run on ROCm.
//!
//! - `quant::decoding_runs`: a packed product's partial sums.

use dash_ops::quant::decoding_runs;

/// A product's runs: none past the rows the kernels take, one at least, never more than the
/// groups there are to split.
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
}

#[cfg(feature = "cubecl")]
mod common;

#[cfg(feature = "cubecl")]
mod on_the_device {
    use super::common::{cube_device, on_cuda};
    use burn::tensor::{DType, Device, Int, Tensor, TensorData};
    use dash_ops::memory_usage;
    use dash_ops::quant::{self, QuantOptions, QuantizedWeight, decoding_runs, quantized_linear};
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
            for rows in [1, 5, 16, 17] {
                let x = zeros([rows, inp], DType::BF16, &device);
                let y = rows * out * 2;
                let what = format!("{rows} rows by {inp} x {out}");
                let run = || quantized_linear(x.clone(), &weight, None);
                let dims = [rows, inp, out];
                match decoding_runs(rows, inp / group, out) {
                    Some(runs) if quant::kernels_take(&device, DType::BF16, dims, group) => {
                        holds(&device, &what, y + runs * rows * out * 4, run);
                    }
                    None if quant::prefill_takes(&device, DType::BF16, dims, group) => {
                        holds(&device, &what, y + inp * out * 2, run);
                    }
                    _ => elsewhere(&device, &what),
                }
            }
        }
    }
}
