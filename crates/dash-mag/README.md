# dash-mag

The one crate an application names: the gateway to dash, which runs on this machine. The `mag-`
crates pool devices across machines; the gateway does not reach them yet, and `mag-mar`, the program
each machine of a pool runs, runs its units over this crate's tensor. A model and an algorithm are
written once and run on every platform: on Burn and dash-ops (CUDA, ROCm, Flex) on Linux, and on MLX
and dash-mlx on macOS, chosen at compile time.

Part of [Dashmag](https://github.com/bayanasar/dashmag). See the repository for the full picture.

> **Status:** pre-alpha. Both sides are written, and one training step of a small model with LoRA runs
> from one source on each (`tests/step.rs`). An application trains its models over it on CUDA
> (`PROGRESS.md`).

## On CUDA

`--features cuda`. f32 results assume IEEE f32 products. cubecl-cuda as published runs f32 matmuls and
convolutions in TF32 on compute capability 8.0 and later, each input rounded to 10 mantissa bits, and
Burn has no setting for that yet. This repository patches it, but Cargo applies a `[patch]` only in the
workspace that writes it, so an application repeats it, at the revision of dash-mag it pins:

```toml
[patch.crates-io]
cubecl-cuda = { git = "https://github.com/bayanasar/dashmag", rev = "<that revision>" }
```

and runs with `CUBECL_CUDA_TF32=0`. A device that would still run them in TF32, because the patch is
missing or the variable unset, refuses the first tensor, with an error that says this.
`CUBECL_CUDA_TF32=1` accepts TF32. The check asks the device what the matmul kernels ask it, so a card
before 8.0 needs neither.

The numbers in `PROGRESS.md` are from this workspace's `Cargo.lock`, CubeCL 0.11.1 throughout. A new
application resolves the rest of CubeCL to its latest patch release beside the patched cubecl-cuda
0.11.1 (0.11.4 on 2026-11-21), and builds and runs so. To hold it to the versions the numbers were taken
with, downgrade the crates one at a time, from the top of their dependencies down:

```sh
for c in cubecl-cpu cubecl-hip cubecl-llvm cubecl-metal cubecl-std cubecl-wgpu cubecl-cpp \
    cubecl-server cubecl-spirv cubecl-opt cubecl-core cubecl-macros cubecl-runtime \
    cubecl-zspace cubecl-monitoring cubecl-ir cubecl-macros-internal cubecl-common \
    cubecl-environment; do
  cargo update -p "$c" --precise 0.11.1
done
cargo update -p cubecl-hip-sys --precise 7.14.6085001
```

`cargo update -p cubecl-core --precise 0.11.1` alone is refused, because the other crates at 0.11.4 ask
for 0.11.4. Checked on 2026-11-21 with an application that depends on dash-mag at c7743a7 with
`cuda`: from the lock file Cargo first wrote, this gives every CubeCL crate the version this workspace
locks, and the application builds and runs a matmul on an RTX 5070 Ti both ways.

## Autotune on CUDA

`--features cuda,autotune`. Burn's autotune picks each kernel by timing its candidates on the device
the first time a shape runs. A training step of MobileNetV3-Small at batch 128 takes about a third
of the time it takes without it (`PROGRESS.md`). Which kernel wins depends on timing, so two
processes that tune can run different kernels and end on different low bits.

`autotune` also turns on CubeCL's persistence, so what one process tuned the next reads back from a
file instead of tuning again. The file is the environment's, `<name>.db`, beside its `-wal` and
`-tshm` files, named by `CUBECL_ENVIRONMENT` (`default` without it). It lives in
`target/environment/` of the outermost Cargo workspace above the working directory, or, outside any
workspace, in the user's cache directory (`~/.cache/cubecl/` on Linux).

To train so that every run repeats bit for bit:

```sh
export CUBECL_CUDA_TF32=0 CUBECL_ENVIRONMENT=mytraining
# Outside any workspace; run inside one, it is <the workspace>/target/environment instead.
dir=~/.cache/cubecl
# Once: tune every shape the training runs, and keep what it chose.
<the training, a few steps>
cp "$dir"/mytraining.db* kept/
# Every run: start from the kept copy, and from nothing else of the environment's.
rm -f "$dir"/mytraining.db* && cp kept/mytraining.db* "$dir"/ && <the training>
```

Runs that start from one kept copy run the same kernels. On an RTX 5070 Ti three such runs of
`examples/train_step_bench.rs` in dash-models ended on the same parameters as the run that tuned,
and left the file as it was (2026-12-07).

A shape the file does not hold is tuned when it first runs and added to the file: that run is not
fixed by the copy, and neither are runs from the file it leaves. The entries are kept per device, and
each is checked against a checksum of its candidates when first used, so another device, or another
version of CubeCL whose candidates differ, tunes again rather than read an entry made for others.

## On ROCm

`--features rocm`, built against ROCm 6.2 to 7.2 (found through `ROCM_PATH` or `HIP_PATH`). Under WSL2 the
runtime finds the card only with `HSA_ENABLE_DXG_DETECTION=1`. The same TF32 check runs; no patch is
needed. dash-ops' tests pass on a Radeon AI PRO R9700 (gfx1201) with ROCm 7.2.1; `PROGRESS.md` has its
operations' times there, and a decoding step's through this crate.

## Replaying a decoding step

`dash_mag::step::Stepper` runs a step from a state to the next one. With
`StepOptions::default().with_replay(true)`, on CUDA and ROCm, it records the step once per set
of shapes as a device graph and replays it after, one dispatch for the step's thousand or so
kernels; off, the default, it calls the step. It is for a host that cannot keep up with the
device, and the application turns it on from its own configuration. What a replayed step must
keep to is in the module's documentation; the figures are in `PROGRESS.md` and
`examples/decode_bench.rs`.

A recording holds one number of rows, so a batch whose sequences come and go keeps its rows:
`Stepper::put` writes the state of the sequence that comes over the row of the one that went, in the
recording's own buffers. Every step computes every row, one with no sequence in it like the others.

## Which device

A build runs on one side and, in one process, on one device: `dash_mag::use_device(index)` chooses
it before the first tensor and the first `dash_mag::device_memory()`, among the cards the process sees
on CUDA and ROCm (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`), an index past them refused; without
it, device 0. Flex and MLX
have one device. A machine's other cards are other processes. A GPU build has no CPU fallback.
`dash_mag::device_memory()` gives the bytes the device can hold, as its backend reports them: on CUDA
and ROCm the card's total memory, as CubeCL reads it, not what other processes leave free of it; on
MLX the working set Metal recommends for the GPU; on Flex none, its memory being the host's. On CUDA
and ROCm it reads the figure through a client on the card, so asking fixes the device as the first
tensor does: device 0 if none was chosen, and another refused after.
`dash_mag::f32_products_in_tf32()` says whether the device runs f32 products in TF32, for a caller
that holds results to f32's bounds: on CUDA and ROCm what the matmul kernels ask the card, which
with `CUBECL_CUDA_TF32` unset means every tensor is refused, and with `1` that TF32 is taken; on
MLX what `MLX_ENABLE_TF32` says, read as MLX reads it, since MLX runs them in TF32 on a GPU that
has the units for it (an Apple M6 does) unless the variable is 0, and mlx-c does not say which
GPUs have them; on Flex no. On CUDA and ROCm asking fixes the device too.

`dash_mag::synchronize()` waits for the device to finish the work the calling thread gave it, so
that the thread can time a stretch of work as its own rather than leave it to whoever next reads a
tensor back. Work another thread gave the device it may not wait for: on Burn's sides each thread
queues on a stream of its own, and on MLX the wait is the stream of the thread's device setting.
`eval` on Burn's sides does not wait: CUDA and ROCm queue the work and the host goes on. On MLX a
tensor not yet evaluated is not computed by the wait: evaluate it first. Measured 2026-12-17 with
`examples/synchronize_cost.rs` (eight products of 4096 by 4096 in f32, then the wait, then one
number read back), the wait with nothing queued, and after the products, in a round past the first:

| | the wait, nothing queued | the wait after the products | the read after the wait |
|---|---|---|---|
| CUDA, RTX 5070 Ti | 44 to 68 us | 59 ms | 0.2 to 0.4 ms |
| ROCm, Radeon 890M | 6 us | 1.15 s | 0.1 to 0.3 ms |
| MLX, Apple M6 | 13 us | 226 ms | under 0.01 ms |

The wait takes the products' time and leaves the read nothing to wait for; all on one thread.
Flex has nothing to wait for. Why CUDA's wait with nothing queued is an order above ROCm's and
MLX's is not known.

End a program with `synchronize()` too, if it gave the device work and read none of the last of it.
CubeCL 0.11.1 hands work over by 32 operations at a time, on a thread nothing waits for as the
process ends. A program of nothing but small buffers ended well with 31 of them; with 32, on a Radeon
890M it died of a segmentation fault every time (exit code 139), and on CUDA it printed 16 to 31
panics and ended with 0. With the wait, or a value read back, neither did (2026-12-23). Results
already read are not touched.

## On MLX

`src/arm/mlx.rs` is the side on macOS, over dash-mlx. Building it is dash-mlx's: a prebuilt MLX through
`MLX_SYS_PREBUILT`, or MLX built from source. f32 results assume `MLX_ENABLE_TF32=0`.

With a prebuilt MLX, an application's binaries find `libmlx.dylib` through an rpath only the application
can add. This crate publishes the directory to its build script, unset where there is nothing to add:

```rust,ignore
fn main() {
    println!("cargo:rerun-if-env-changed=DEP_DASH_MAG_LIB_DIR");
    if let Ok(dir) = std::env::var("DEP_DASH_MAG_LIB_DIR") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
```

MLX's GPU has no f64. An array operation that reads or makes f64 runs on the CPU. The operations in
`ops` take dash-contract's dtypes, f32, bf16 and f16, and the gateway refuses f64 for them on every
side. MLX's `exp` in f64 has only f32's accuracy, so `exp`, `sigmoid`, `silu`
and `softplus` take it from the host there; `log` and `sqrt` are exact.

`Tensor::rms_norm` and `Rope`'s default rotation are MLX's own `fast` functions there, so that a model's
numbers are the ones mlx-lm's stack gives; `Rope`'s other layout and its scaled frequencies
(`RopeOptions`: linear, dynamic, YaRN, Llama 3) rotate from the gateway's tables on every side. `rms_norm` comes out in the dtype `x` and its weight promote to, on every side. They differ from the f32 form and the tables Burn's side runs in low bits, which is
what the gate's bounds cover. A read waits for its array alone: `eval_async` then pipelines, as a decoder
wants, and `contiguous` is called only on data that needs it.

## Speed on MLX

One training step of the gate's model (80 tokens, three blocks) with clipping and AdamW, against the
same model and step written directly on dash-mlx, `examples/step_bench.rs`. On an Apple M6 (32 GB), MLX
0.32.4 prebuilt, `MLX_ENABLE_TF32=0`, built in release: each process the median of 50 steps after 5 of
warm-up, twelve processes of each in turn over two batches, the median of those and their range, in ms:

| | through dash-mag | dash-mlx directly |
|---|---|---|
| f32, the step | 2.370 (2.248-3.627) | 2.254 (2.183-2.375) |
| building the graph | 0.261 (0.258-0.269) | 0.253 (0.250-0.256) |
| evaluating it | 1.328 (1.181-2.470) | 1.252 (1.151-1.368) |
| clipping, AdamW and evaluating them | 0.810 (0.797-0.880) | 0.768 (0.754-0.783) |
| bf16, the step | 2.452 (2.347-2.556) | 2.367 (2.334-2.487) |
| building the graph | 0.269 (0.266-0.275) | 0.261 (0.256-0.265) |
| evaluating it | 1.355 (1.269-1.440) | 1.357 (1.285-1.455) |
| clipping, AdamW and evaluating them | 0.810 (0.800-0.823) | 0.761 (0.748-0.775) |

Taken on 2026-11-20 UTC, the direct side on a local projection that computes what dash-mlx's removed
LoRA layer computed. A second run of eight processes each gave 2.318 against 2.256 in f32, and 2.436
against 2.376 in bf16. The M6 was not strictly idle: some applications were open, the load average was
1.30 to 1.48, and when sampled no other process used more than 5.8% of a core. f32's slowest gateway
process, 3.627 ms, was the first of all 48, its evaluation 2.470 ms against 1.181 to 1.372 for the other
eleven. The record of 2026-11-01, through that layer under a load of 2.1 to 2.8, gave 2.345 against
2.308 in f32 and 2.554 against 2.402 in bf16.

Both ways compute the same: in all 80 processes the first step's loss and norm are the same, gateway
and direct alike. The update's gap is host time per operation. The gateway's checks and handles take an
add of one shape from 0.105 µs to 0.21 µs to build, and 0.275 µs beside a scalar (2026-11-01); the
update's 293 binary operations, 168 of them beside a scalar, come to 42 µs by that, where the table's gap
is 42 µs in f32 and 49 µs in bf16 (41 and 34 in the second run). Taking away the 168 `Broadcast` nodes
the gateway adds for those scalars, or its `format!`, moved nothing measurable. Evaluating shows no gap
beyond its own spread in bf16 (1.355 against 1.357 ms).
