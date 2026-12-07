# dash-burn

The runtime for Dashmag's models that are code. The model is built from code (`dash-models`, over `dash-mag`'s tensor), its weights are loaded from safetensors, and it runs on the device `dash-mag` is built for, one a build: Flex (pure-Rust CPU) by default, CUDA or ROCm with that feature, MLX on macOS — behind the same `dash-core` trait as every other backend.

## A bound session

`Runtime::bind` builds the model once from the artifact's weights, at the input shape the artifact
declares, into a `BurnBound` with one buffer for the input and one per output: a frame writes the
input, runs and reads the outputs, and the frame is handed to the model's thread and back by
swapping those buffers, so that nothing is set up again between frames.

An input of more than `isize::MAX` bytes is refused at bind rather than left to overflow.

The bind runs the model once on zeros, as dash-tract's does, and learns its outputs' shapes from
that run, so a run that fails there fails the bind, and `warmed()` is always `true`. A model
dash-models builds computes the same operations on every input of its shape (convolutions, batch
norm in eval, activations, pooling, linear heads: no index read from an input, no branch on a
value), so zeros are a valid input wherever any frame is. A model family that reads indices from
its input would need its outputs' shapes from dash-models without a run, which it does not give.

Threads are the caller's (`dash_core::Threads`). A model's tensors stay on the thread that made them
(dash-mag's rule, for MLX's sake), so the model lives on a thread of the session's: the session
starts a pool of `n` rayon threads when it is bound, each running the caller's hook first
(`Threads::on_start`, where the caller sets the thread's priority or affinity; a hook that panics
fails the bind with its message, and the pool is let go), and builds and runs the model on one of
them. Flex's operations then split over that pool and no other, `n` threads computing at most; the
calling thread hands each frame over and waits for it. With one thread the frame computes on that
one pool thread, not on the caller's: Flex's operations called from outside a rayon pool would go to
rayon's global pool. rayon's `use_current_thread` would make the calling thread the pool's and save
that hand-over, but a pool built so is never freed, one for each session bound; so the hand-over is
kept. The latency table below does not time it apart: it is in every frame the table times, one
thread's included. The device's own threads are not the pool's: CubeCL's with `cuda` or `rocm`,
MLX's on macOS.

`Session::run`, the plain session, is not the real-time path and keeps to rayon's global pool: it
runs the model on a thread of its own, with Flex's operations on rayon's global pool, a thread per
CPU.

Allocations on Flex: every operation's output is made afresh, so a frame is not free of them. The
hand-over adds none to what the model's own forward pass allocates, and the count is the same in
every frame from the first after the bind (`bind` runs one of its own, on zeros), and on two threads
as on one. On x86-64 (2026-12-04):

| model | allocations a frame | bytes a frame |
| --- | ---: | ---: |
| MobileNetV3-Small, 224 x 224, one head of 1000 (a release build) | 14,720 | 53,230,720 |
| MobileNetV3-Small, 64 x 64, heads of 3 and 2 (debug and release) | 14,768 | 4,851,130 |

Under Windows 11 on the same machine (`x86_64-pc-windows-msvc`), a frame at 64 x 64 makes the same
14,768 allocations and 485 bytes more, 4,851,615: gemm sizes a vector of flags for each matrix
product by the cache sizes it reads from the system, which Windows reports differently. So
`tests/allocations.rs` holds the count to this table, and the bytes only to the model's own pass.

At 224 x 224, 396 allocations of 1 KiB or more hold 52,789,024 bytes, the values the operations
make. The other 14,324, 441,696 bytes, are small, and come from the gateway's tensor rather than from
Flex's arithmetic: of 399 stacks sampled, one allocation in 37 at 64 x 64, three in five are shapes
and strides copied as dash-mag's tensor passes through Burn's (a handle cloned with its layout, a
shape returned as a `Vec`, an operand expanded to broadcast), and one in 44 is an operation's name
that dash-mag formats on every call for a refusal it does not make. `tests/allocations.rs` does not
build for `cuda`, `rocm` or macOS, where nothing has been counted.

Latency: `examples/bound_bench.rs` times one frame through a bound session on the build's device,
for the table of p50, p99 and the slowest frame at batch 1 on 1, 2 and 4 threads: a dash-models
architecture with one class head of 1000, its weights drawn from a seed, as a frame's time does not
depend on them: `cargo run --release -p dash-burn --example bound_bench -- mobilenet_v3_small 224
--threads 2`, with `--frames` (1000) and `--warmup` (50) beside it. A frame copies a source frame's
floats into the input's buffer, runs, and reads every output, as dash-tract's example does; it
measures nothing of a camera, decoding or pre-processing.

The table is in `PROGRESS.md` (Sealed), on an AMD Ryzen 9 9900X under WSL2 and natively on Windows
(2026-12-04). p50 of MobileNetV3-Small at 224 on Flex:

| | 1 thread | 2 threads | 4 threads |
| --- | ---: | ---: | ---: |
| under WSL2 | 7.96 ms | 7.06 ms | 7.64 ms |
| natively on Windows | 9.60 ms | 9.14 ms | 8.08 ms |

Unlike tract under WSL2, where every model it times is fastest on one thread, Flex gains from a
second thread under both: two take 0.89 of one's time under WSL2 and 0.95 natively, four 0.96 and
0.84. So a session on Flex is given two threads where the budget allows, and four natively. At one
thread Flex takes 1.21 times its WSL2 time natively, which has not been looked into (its frame's
14,700 or so allocations go to Windows' heap there).

More threads than that lose on a small frame, under WSL2 above all. Each Flex operation that splits
its work over the pool wakes the pool's threads and waits for them, and `examples/pool_region.rs`
times that with nothing to compute: on the AMD Ryzen 9 9900X one region of a 20-thread pool takes
1.5 ms under WSL2, and of a 24-thread pool 14 to 102 us natively on Windows on the same machine
(`PROGRESS.md`, 2026-12-07). The face models' frames, a few milliseconds on one thread, take 2.8
to 6.3 times as long on 20 under WSL2. The plain session (`Session::run`) and dash-models' `frame_bench`
compute on rayon's global pool, a thread per CPU: give it `RAYON_NUM_THREADS` (1 or 2 under WSL2,
2 to 4 natively) before the first operation.

MobileNetV3-Small is the one architecture the table times on Flex. The face models (BlazeFace, Face
Mesh) cannot be bound here yet: dash-models has them as types of their own
(`dash_models::BlazeFace`, `dash_models::FaceMesh`), for inference on their published weights, and
not as architectures of `dash_models::Model` (`ARCHITECTURES`), which is what a bound session builds
from the artifact's `ModelSpec`. What is still to do, a next step of the dash line: `Model` gains
them as architectures, built from a `ModelSpec` that names them and their raw outputs, and this
example writes that spec for them rather than a class head of 1000. Until then dash-tract's example
times their ONNX exports.

Part of [Dashmag](https://github.com/bayanasar/dashmag) — a machine-learning library in Rust
on Burn. See the repository for the full picture.

> **Status:** pre-alpha. APIs will change.

Licensed under the Apache License, Version 2.0.
