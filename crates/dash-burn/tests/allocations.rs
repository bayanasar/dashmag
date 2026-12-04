//! What a bound session allocates in a frame on Flex, and which threads it computes on, counted
//! by a global allocator of this test binary's own. One test, so that nothing else in the process
//! allocates or starts threads while it counts.
//!
//! A frame is the caller's whole turn: write the input, run, read the outputs. Flex makes each
//! operation's output afresh, so a frame is not free of allocations; what is held here is that
//! the count is the same in every frame from the first, that the session adds nothing to what
//! the model's own forward pass allocates, and, on x86-64, that the count is the one
//! `crates/dash-burn/README.md` gives. MobileNetV3-Small at 224 x 224 is held the same way in a
//! release build, where it runs in well under a second. And the model goes with the session: by
//! the time dropping the session returns, the model's thread has freed at least the bytes of the
//! model's weights.
//!
//! Threads: with two, each thread the session starts runs the caller's hook, at bind and never
//! in a frame; the process (on Linux) has exactly those threads more; from the first frame after
//! the bind, a frame allocates nothing on the caller's thread nor on any thread the session did
//! not start, and it allocates on two threads what it does on one.

#![cfg(not(any(target_os = "macos", feature = "cuda", feature = "rocm")))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use dash_burn::BurnRuntime;
use dash_core::{
    Artifact, ArtifactMeta, BackendKind, BoundSession, DType, ModelSpec, OutputSpec, Runtime,
    TensorSpec, Threads,
};
use dash_mag::random::Rng;
use dash_models::Model;

/// Who a thread is, for the counts: no one known, the test's own thread, or one the session
/// started (its hook says so).
const UNKNOWN: u8 = 0;
const CALLER: u8 = 1;
const SESSION: u8 = 2;

thread_local! {
    static ROLE: Cell<u8> = const { Cell::new(UNKNOWN) };
}

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
/// Allocations on a thread neither the caller's nor the session's: work run somewhere the caller
/// did not see started.
static ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Allocations on the caller's thread.
static ON_CALLER: AtomicU64 = AtomicU64::new(0);
/// Bytes freed on the session's threads, counted while `FREEING` is set.
static FREEING: AtomicBool = AtomicBool::new(false);
static FREED: AtomicU64 = AtomicU64::new(0);

struct Counting;

impl Counting {
    fn count(size: usize) {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(size as u64, Ordering::Relaxed);
            match ROLE.try_with(Cell::get).unwrap_or(UNKNOWN) {
                UNKNOWN => ELSEWHERE.fetch_add(1, Ordering::Relaxed),
                CALLER => ON_CALLER.fetch_add(1, Ordering::Relaxed),
                _ => 0,
            };
        }
    }
}

// SAFETY: every call is passed to the system allocator unchanged; counting touches only atomics
// and a constant-initialised thread-local, neither of which allocates.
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
        if FREEING.load(Ordering::Relaxed) && ROLE.try_with(Cell::get) == Ok(SESSION) {
            FREED.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations and bytes while `f` runs, and how many of the allocations were on unknown threads
/// and on the caller's.
fn counted(f: impl FnOnce()) -> (u64, u64, u64, u64) {
    for count in [&ALLOCATIONS, &BYTES, &ELSEWHERE, &ON_CALLER] {
        count.store(0, Ordering::SeqCst);
    }
    COUNTING.store(true, Ordering::SeqCst);
    f();
    COUNTING.store(false, Ordering::SeqCst);
    let [a, b, elsewhere, caller] =
        [&ALLOCATIONS, &BYTES, &ELSEWHERE, &ON_CALLER].map(|c| c.load(Ordering::SeqCst));
    (a, b, elsewhere, caller)
}

/// Bytes freed on the session's threads while `f` runs.
fn freed_on_session(f: impl FnOnce()) -> u64 {
    FREED.store(0, Ordering::SeqCst);
    FREEING.store(true, Ordering::SeqCst);
    f();
    FREEING.store(false, Ordering::SeqCst);
    FREED.load(Ordering::SeqCst)
}

/// The bytes of values a safetensors file holds: all of it but its length and header.
fn values_of(safetensors: &[u8]) -> u64 {
    let header = u64::from_le_bytes(safetensors[..8].try_into().unwrap());
    safetensors.len() as u64 - 8 - header
}

/// The threads of this process, where the system says (Linux).
fn os_threads() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("Threads:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

fn spec(heads: &[usize]) -> ModelSpec {
    ModelSpec {
        arch: "mobilenet_v3_small".to_string(),
        outputs: heads
            .iter()
            .enumerate()
            .map(|(h, &n)| OutputSpec {
                classes: (0..n).map(|i| format!("{h}.{i}")).collect(),
                ..OutputSpec::class(format!("h{h}"), &[])
            })
            .collect(),
        undefined_when: Vec::new(),
    }
}

fn artifact(spec: &ModelSpec, bytes: Vec<u8>, shape: &[usize]) -> Artifact {
    Artifact {
        backend: BackendKind::Burn,
        bytes,
        meta: ArtifactMeta {
            inputs: vec![TensorSpec::new(DType::F32, shape)],
            model: Some(spec.clone()),
            ..Default::default()
        },
    }
}

/// One frame: the input written, a run, every output read.
fn frame_through(s: &mut dyn BoundSession, x: &[f32]) -> f32 {
    s.input(0).unwrap().copy_from_slice(x);
    s.run().unwrap();
    (0..s.outputs().len())
        .map(|i| s.output(i).unwrap()[0])
        .sum()
}

/// The allocations and bytes of each of the first `frames` frames after the bind.
fn per_frame(s: &mut dyn BoundSession, x: &[f32], frames: usize) -> Vec<(u64, u64)> {
    let mut sink = 0f32;
    let counts = (0..frames)
        .map(|_| {
            let (a, b, elsewhere, caller) = counted(|| sink += frame_through(s, x));
            assert_eq!(elsewhere, 0, "an allocation on a thread nobody started");
            assert_eq!(
                caller, 0,
                "the frame runs on the model's thread, not the caller's"
            );
            (a, b)
        })
        .collect();
    std::hint::black_box(sink);
    counts
}

/// What the model's own forward pass allocates on a frame, on a thread of a one-thread pool of its
/// own, the frame's values uploaded and read back as the session does: the floor the session is
/// held to.
fn model_alone(
    spec: &ModelSpec,
    bytes: &[u8],
    shape: &[usize],
    x: &[f32],
    frames: usize,
) -> (u64, u64) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .start_handler(|_| ROLE.set(SESSION))
        .build()
        .unwrap();
    pool.install(|| {
        let model = Model::from_safetensors(spec, bytes).unwrap();
        let mut outputs: Vec<Vec<f32>> = Vec::new();
        let one = |outputs: &mut Vec<Vec<f32>>| {
            let t = dash_mag::Tensor::from_f32(x, shape).unwrap();
            let ys = model.forward(&t).unwrap();
            outputs.resize(ys.len(), Vec::new());
            for (y, out) in ys.iter().zip(outputs.iter_mut()) {
                let v = y.to_f32().unwrap();
                out.resize(v.len(), 0.0);
                out.copy_from_slice(&v);
            }
        };
        for _ in 0..4 {
            one(&mut outputs);
        }
        let (a, b, _, _) = counted(|| {
            for _ in 0..frames {
                one(&mut outputs);
            }
        });
        (a / frames as u64, b / frames as u64)
    })
}

/// Allocations per frame on one thread, x86-64, as the README gives them: MobileNetV3-Small at
/// 64 x 64 with heads of 3 and 2, and at 224 x 224 with one head of 1000. The count, not the
/// bytes: gemm sizes a few flags of each product by the cache sizes it reads from the system,
/// which the same CPU reports differently under Linux and Windows, and the README gives the bytes
/// of both.
const MNV3_64: u64 = 14_768;
const MNV3_224: u64 = 14_720;

/// Holds a model's frames on one thread to the same allocations and bytes each, to the model's own
/// and to the documented count; returns them.
fn holds(name: &str, heads: &[usize], shape: &[usize], documented: u64) -> (u64, u64) {
    let spec = spec(heads);
    let bytes = Model::init(&spec, &mut Rng::new(6))
        .unwrap()
        .to_safetensors()
        .unwrap();
    let x = Rng::new(7)
        .uniform_tensor(shape, -2.0, 2.0)
        .unwrap()
        .to_f32()
        .unwrap();
    let threads = Threads::default().on_start(|_| ROLE.set(SESSION));
    let mut s = BurnRuntime::new()
        .bind(&artifact(&spec, bytes.clone(), shape), &threads)
        .unwrap();
    let counts = per_frame(s.as_mut(), &x, 20);
    let first = counts[0];
    println!(
        "{name}: {} allocations, {} bytes a frame, one thread",
        first.0, first.1
    );
    assert!(
        counts.iter().all(|&c| c == first),
        "{name}: every frame allocates the same: {counts:?}"
    );
    // The model goes with the session: dropping it stops the model's thread and waits for it, so
    // the model's thread has freed the weights before `drop` returns.
    let freed = freed_on_session(|| drop(s));
    let weights = values_of(&bytes);
    println!(
        "{name}: {freed} bytes freed on the model's thread in the drop, the weights {weights}"
    );
    assert!(
        freed >= weights,
        "{name}: {freed} bytes freed on the model's thread before the session's drop returned, \
         short of the weights' {weights}"
    );
    let alone = model_alone(&spec, &bytes, shape, &x, 20);
    assert_eq!(
        first, alone,
        "{name}: the session adds nothing to the model's own forward pass"
    );
    if cfg!(target_arch = "x86_64") {
        assert_eq!(first.0, documented, "{name}: the README's count");
    }
    first
}

#[test]
fn a_frame_allocates_what_the_model_does_on_the_threads_the_caller_started() {
    ROLE.set(CALLER);
    let shape = [1, 3, 64, 64];
    let one = holds("MobileNetV3-Small at 64", &[3, 2], &shape, MNV3_64);
    if !cfg!(debug_assertions) {
        holds(
            "MobileNetV3-Small at 224",
            &[1000],
            &[1, 3, 224, 224],
            MNV3_224,
        );
    }

    // Two threads: both started at bind, both through the caller's hook, none afterwards, and
    // nothing allocated anywhere else.
    let spec = spec(&[3, 2]);
    let bytes = Model::init(&spec, &mut Rng::new(6))
        .unwrap()
        .to_safetensors()
        .unwrap();
    let started = Arc::new(AtomicUsize::new(0));
    let hook = Arc::clone(&started);
    let threads = Threads::new(2).unwrap().on_start(move |_| {
        ROLE.set(SESSION);
        hook.fetch_add(1, Ordering::SeqCst);
    });
    let before = os_threads();
    let mut s = BurnRuntime::new()
        .bind(&artifact(&spec, bytes, &shape), &threads)
        .unwrap();
    assert_eq!(s.spawned(), 2);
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
    let x = Rng::new(8)
        .uniform_tensor(&shape, -2.0, 2.0)
        .unwrap()
        .to_f32()
        .unwrap();
    let counts = per_frame(s.as_mut(), &x, 50);
    assert_eq!(
        started.load(Ordering::SeqCst),
        2,
        "no thread started in a run"
    );
    if let (Some(bound), Some(after)) = (bound, os_threads()) {
        assert_eq!(after, bound, "no thread started in a run");
    }
    // The model's thread is one of the pool's, so no frame's work enters the pool from outside it.
    assert!(
        counts.iter().all(|&c| c == one),
        "two threads allocate as one does ({one:?}): {counts:?}"
    );
}
