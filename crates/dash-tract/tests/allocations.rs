//! What a bound session allocates in a frame, and which threads it computes on, counted by a
//! global allocator of this test binary's own. One test, so that nothing else in the process
//! allocates or starts threads while it counts.
//!
//! A frame is the caller's whole turn: write the inputs, run, read the outputs. tract allocates
//! each operation's output afresh in every run, so a frame is not free of allocations; what is
//! held here is that the count is the same in every frame from the first, that the session adds
//! nothing to what tract's own `SimpleState::run` allocates running the same plan, and, on x86-64,
//! that the count is the one `crates/dash-tract/README.md` gives. A graph of five inputs is held
//! the same way, as tract's own list of inputs allocates beyond four. With `DASH_FIXTURES` set to
//! the directory of `mnv3_legacy.onnx`, MobileNetV3-Small at 224 x 224 is held too.
//!
//! Threads: with two, each thread the session starts runs the caller's hook, at bind and never
//! in a frame; each runs the graph alone at bind; the process (on Linux) has exactly those threads
//! more; from the first frame after the bind, no frame allocates on a thread neither the caller's
//! nor the session's, nor on the pool's threads; and work reaches the pool.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use common::{block_onnx, frame, sum_onnx};
use dash_core::{
    Artifact, ArtifactMeta, BackendKind, BoundSession, DType, Runtime, TensorSpec, Threads,
};
use dash_tract::TractRuntime;
use tract_onnx::prelude::*;

/// Who a thread is, for the counts: no one known, the test's own thread, or one the session
/// started (its hook says so).
const UNKNOWN: u8 = 0;
const CALLER: u8 = 1;
const SESSION: u8 = 2;

thread_local! {
    static ROLE: Cell<u8> = const { Cell::new(UNKNOWN) };
    /// A thread of the session's pool: its index there, from its hook.
    static INDEX: Cell<usize> = const { Cell::new(usize::MAX) };
}

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
/// Allocations on a thread neither the caller's nor the session's: work run somewhere the caller
/// did not see started.
static ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Allocations on each of the two threads of the session's pool.
static ON_POOL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

struct Counting;

impl Counting {
    fn count(size: usize) {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(size as u64, Ordering::Relaxed);
            match ROLE.try_with(Cell::get).unwrap_or(UNKNOWN) {
                UNKNOWN => {
                    ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                }
                SESSION => {
                    let i = INDEX.try_with(Cell::get).unwrap_or(usize::MAX);
                    if let Some(count) = ON_POOL.get(i) {
                        count.fetch_add(1, Ordering::Relaxed);
                    }
                }
                _ => {}
            }
        }
    }
}

// SAFETY: every call is passed to the system allocator unchanged; counting touches only atomics
// and constant-initialised thread-locals, none of which allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::count(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::count(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::count(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// What `f` allocates: allocations and bytes, those on unknown threads, and those on each thread of
/// the session's pool.
struct Counted {
    allocations: u64,
    bytes: u64,
    elsewhere: u64,
    on_pool: [u64; 2],
}

fn counted(f: impl FnOnce()) -> Counted {
    for count in [&ALLOCATIONS, &BYTES, &ELSEWHERE, &ON_POOL[0], &ON_POOL[1]] {
        count.store(0, Ordering::SeqCst);
    }
    COUNTING.store(true, Ordering::SeqCst);
    f();
    COUNTING.store(false, Ordering::SeqCst);
    Counted {
        allocations: ALLOCATIONS.load(Ordering::SeqCst),
        bytes: BYTES.load(Ordering::SeqCst),
        elsewhere: ELSEWHERE.load(Ordering::SeqCst),
        on_pool: ON_POOL.each_ref().map(|c| c.load(Ordering::SeqCst)),
    }
}

/// One frame: every input written, a run, every output read.
fn frame_through(s: &mut dyn BoundSession, xs: &[Vec<f32>]) -> f32 {
    for (i, x) in xs.iter().enumerate() {
        s.input(i).unwrap().copy_from_slice(x);
    }
    s.run().unwrap();
    (0..s.outputs().len())
        .map(|i| s.output(i).unwrap()[0])
        .sum()
}

/// The threads of this process, where the system says (Linux).
fn os_threads() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("Threads:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

fn artifact(bytes: Vec<u8>, shapes: &[&[usize]]) -> Artifact {
    Artifact {
        backend: BackendKind::Tract,
        bytes,
        meta: ArtifactMeta {
            inputs: shapes
                .iter()
                .map(|s| TensorSpec::new(DType::F32, s))
                .collect(),
            ..Default::default()
        },
    }
}

/// What tract's own `SimpleState::run` allocates running a frame of the same plan, one thread,
/// with the inputs handed over as the session hands them: the floor the session is held to. The
/// list the inputs go in is made before each count, as what tract takes them in is no part of
/// running them (and the session hands them over in none).
fn tract_alone(bytes: &[u8], shapes: &[&[usize]], xs: &[Vec<f32>], frames: usize) -> (u64, u64) {
    let mut model = tract_onnx::onnx()
        .model_for_read(&mut std::io::Cursor::new(bytes))
        .unwrap();
    for (i, shape) in shapes.iter().enumerate() {
        model
            .set_input_fact(i, InferenceFact::dt_shape(f32::datum_type(), *shape))
            .unwrap();
    }
    let options = RunOptions {
        executor: Some(multithread::Executor::SingleThread),
        ..RunOptions::default()
    };
    let plan = model
        .into_optimized()
        .unwrap()
        .into_runnable_with_options(&options)
        .unwrap();
    let mut state = tract_onnx::tract_core::model::TypedSimpleState::new(&plan).unwrap();
    let mut inputs: Vec<Arc<Tensor>> = shapes
        .iter()
        .map(|s| Arc::new(Tensor::zero::<f32>(s).unwrap()))
        .collect();
    let mut sink = 0f32;
    let counts: Vec<_> = (0..3 + frames)
        .map(|_| {
            for (t, x) in inputs.iter_mut().zip(xs) {
                Arc::get_mut(t)
                    .unwrap()
                    .to_plain_array_view_mut::<f32>()
                    .unwrap()
                    .into_slice()
                    .unwrap()
                    .copy_from_slice(x);
            }
            let list: TVec<TValue> = inputs
                .iter()
                .map(|t| TValue::from_const(Arc::clone(t)))
                .collect();
            let c = counted(|| {
                let out = state.run(list).unwrap();
                sink += out[0]
                    .try_as_plain_ram()
                    .unwrap()
                    .as_slice::<f32>()
                    .unwrap()[0];
            });
            (c.allocations, c.bytes)
        })
        .skip(3)
        .collect();
    std::hint::black_box(sink);
    assert!(
        counts.iter().all(|&c| c == counts[0]),
        "tract's own run allocates the same every frame: {counts:?}"
    );
    counts[0]
}

/// The allocations and bytes of each of the first `frames` frames after the bind.
fn per_frame(s: &mut dyn BoundSession, xs: &[Vec<f32>], frames: usize) -> Vec<(u64, u64)> {
    let mut sink = 0f32;
    let counts = (0..frames)
        .map(|_| {
            let c = counted(|| sink += frame_through(s, xs));
            assert_eq!(c.elsewhere, 0, "an allocation on a thread nobody started");
            // tract's scratch space on each thread of the pool was sized at bind.
            assert_eq!(c.on_pool, [0, 0], "an allocation on the pool's threads");
            (c.allocations, c.bytes)
        })
        .collect();
    std::hint::black_box(sink);
    counts
}

/// Allocations per frame of the test's graph at 64 x 64 on one thread, x86-64, as the README gives
/// them; with debug assertions tract allocates once more, in code only a debug build compiles.
/// The count, not the bytes: how much tract packs for a matrix product follows the kernels it
/// picks for the CPU, and the README gives the bytes one CPU measured.
const BLOCK_64: u64 = if cfg!(debug_assertions) { 58 } else { 57 };

/// The same for MobileNetV3-Small at 224 x 224 (`mnv3_legacy.onnx`).
const MNV3_224: u64 = if cfg!(debug_assertions) { 871 } else { 843 };

/// Holds a graph's frames on one thread to the same allocations and bytes each, to tract's own and,
/// if the README gives one, to its count; returns them.
fn holds(name: &str, bytes: Vec<u8>, shapes: &[&[usize]], documented: Option<u64>) -> (u64, u64) {
    let xs: Vec<Vec<f32>> = (0..shapes.len() as u32)
        .map(|i| frame(shapes[i as usize].iter().product(), 5 + i))
        .collect();
    let mut s = TractRuntime::new()
        .bind(&artifact(bytes.clone(), shapes), &Threads::default())
        .unwrap();
    let counts = per_frame(s.as_mut(), &xs, 20);
    let first = counts[0];
    println!(
        "{name}: {} allocations, {} bytes a frame, one thread",
        first.0, first.1
    );
    assert!(
        counts.iter().all(|&c| c == first),
        "{name}: every frame allocates the same: {counts:?}"
    );
    let alone = tract_alone(&bytes, shapes, &xs, 20);
    assert_eq!(
        first, alone,
        "{name}: the session adds nothing to tract's own run"
    );
    if let Some(documented) = documented.filter(|_| cfg!(target_arch = "x86_64")) {
        assert_eq!(first.0, documented, "{name}: the README's count");
    }
    first
}

#[test]
fn a_frame_allocates_what_tract_does_on_the_threads_the_caller_started() {
    ROLE.set(CALLER);
    let shape = [1, 3, 64, 64];
    let bytes = block_onnx(64, 11);
    let one = holds("block at 64", bytes.clone(), &[&shape], Some(BLOCK_64));
    holds("five inputs", sum_onnx(5, 16), &[&[1, 16][..]; 5], None);
    if let Ok(dir) = std::env::var("DASH_FIXTURES") {
        let mnv3 = std::fs::read(std::path::Path::new(&dir).join("mnv3_legacy.onnx"))
            .expect("DASH_FIXTURES has no mnv3_legacy.onnx");
        holds(
            "MobileNetV3-Small at 224",
            mnv3,
            &[&[1, 3, 224, 224]],
            Some(MNV3_224),
        );
    }

    // Two threads: both started at bind, both through the caller's hook, none afterwards, and
    // nothing allocated anywhere else.
    let started = Arc::new(AtomicUsize::new(0));
    let hook = Arc::clone(&started);
    let threads = Threads::new(2).unwrap().on_start(move |i| {
        ROLE.set(SESSION);
        INDEX.set(i);
        hook.fetch_add(1, Ordering::SeqCst);
    });
    let before = os_threads();
    let mut s = None;
    let binding = counted(|| {
        s = Some(
            TractRuntime::new()
                .bind(&artifact(bytes, &[&shape]), &threads)
                .unwrap(),
        )
    });
    let mut s = s.unwrap();
    assert_eq!(s.spawned(), 2);
    // Each thread of the pool ran the graph alone at bind, every operation's output allocated on
    // it, and so met every product it can be handed a tile of later.
    for (i, &n) in binding.on_pool.iter().enumerate() {
        assert!(n >= one.0, "thread {i} of the pool allocated {n} at bind");
    }
    assert_eq!(
        started.load(Ordering::SeqCst),
        2,
        "each thread ran the hook"
    );
    let bound = os_threads();
    if let (Some(before), Some(bound)) = (before, bound) {
        assert_eq!(
            bound,
            before + 2,
            "binding started the pool and nothing else"
        );
    }
    let x = frame(shape.iter().product(), 9);
    let counts = per_frame(s.as_mut(), &[x], 200);
    assert_eq!(
        started.load(Ordering::SeqCst),
        2,
        "no thread started in a run"
    );
    if let (Some(bound), Some(after)) = (bound, os_threads()) {
        assert_eq!(after, bound, "no thread started in a run");
    }
    // What one thread allocates, and, in a frame now and then, one block of rayon's queue for
    // work handed to the pool from outside it (a block holds 63 hand-offs).
    let blocks = counts.iter().filter(|c| **c != one).count();
    println!(
        "block at 64, two threads: {blocks} of {} frames with one more",
        counts.len()
    );
    for (f, c) in counts.iter().enumerate() {
        assert!(
            *c == one || (c.0 == one.0 + 1 && c.1 > one.1),
            "two threads, frame {f}: {c:?} against {one:?} on one"
        );
    }
    assert!(
        blocks < counts.len() / 4,
        "{blocks} frames of {} with a block",
        counts.len()
    );
    if cfg!(target_arch = "x86_64") {
        // Each block holds 63 hand-offs: at least that much work went to the pool.
        assert!(
            blocks > 0,
            "no work handed to the pool in {} frames",
            counts.len()
        );
    }
}
