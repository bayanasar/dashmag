//! What a coordinator asks of the pool at every turn, whether a tick is due, costs no more the
//! longer a job has run: held by the allocations it takes, counted by a global allocator that
//! counts those of the thread that asks it to, while it asks. A copy of what a job's items or a
//! service's asks have left allocates once for each of them at least.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use common::*;
use mag_by::{Backend, Change, Dtype, Graph, InputItems, Mark, Pin, Place};
use mag_mortar::{Pool, SHARE_STEPS, TRIAL_STEPS};

struct Counting;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

fn note() {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        let _ = COUNT.try_with(|c| c.set(c.get() + 1));
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn allocations(f: impl FnOnce()) -> usize {
    COUNT.with(|c| c.set(0));
    COUNTING.with(|c| c.set(true));
    f();
    COUNTING.with(|c| c.set(false));
    COUNT.with(Cell::get)
}

fn copies(on: &[&str]) -> Place {
    Place::Copies(on.iter().map(|m| device(m, 0)).collect())
}

/// `serve`, a service of one part on `s`.
fn serve() -> Graph {
    job(
        "serve",
        1,
        vec![input("x", Owner)],
        vec![pinned(
            part("f", "serve", Mark::Atomic, 1),
            Pin::Member("s".into()),
        )],
        vec![edge("x", Some("f")), edge("f", None)],
    )
}

/// A pool of the loop `rl`, its learner on `l`, its copies on `a` and `b`, one on `w` ruled out,
/// late by its settled figure there; and of the service `serve`.
struct Turns {
    pool: Pool,
    at: f64,
    items: u64,
    asks: u64,
}

impl Turns {
    fn new() -> Turns {
        let mut members = vec![member("l", Owner), member("s", Owner)];
        let mut offers = vec![
            offer(device("l", 0), Backend::Cuda, 6, &[("learn", 0.1)]),
            offer(device("s", 0), Backend::Cuda, 1, &[("serve", 0.1)]),
        ];
        for m in ["a", "b", "w"] {
            members.push(member(m, Owner));
            offers.push(offer(device(m, 0), Backend::Cuda, 2, &[("roll", 1.0)]));
        }
        let mut turns = Turns {
            pool: Pool::new(members, offers),
            at: 0.0,
            items: 0,
            asks: 0,
        };
        turns.apply(submit_items(
            rollout_and_learn("rl", (4, 2), (2, 6)),
            1_000_000,
        ));
        turns.apply(Change::Submit {
            graph: serve(),
            stamp: Stamp::default(),
            items: vec![],
            service: true,
        });
        let places = |t: &Turns, job: &str| t.pool.arrangement(job).unwrap().places.clone();
        assert_eq!(places(&turns, "rl")[0], copies(&["a", "b", "w"]));
        assert_eq!(places(&turns, "serve"), [Place::On(device("s", 0))]);
        for _ in 0..TRIAL_STEPS + SHARE_STEPS {
            turns.step("learn", "l", 0.1);
            for (m, seconds) in [("a", 1.0), ("b", 1.0), ("w", 9.0)] {
                turns.item(m, seconds);
            }
        }
        turns.apply(Change::Tick);
        assert_eq!(places(&turns, "rl")[0], copies(&["a", "b"]));
        // Each copy's runner past the window it settles again under the arrangement now: from here
        // on nothing the pool keeps of the loop grows but what its items leave.
        for _ in 0..TRIAL_STEPS + SHARE_STEPS {
            turns.step("learn", "l", 0.1);
            turns.item("a", 1.0);
            turns.item("b", 1.0);
        }
        turns
    }

    fn apply(&mut self, change: Change) {
        self.at += 1.0;
        self.pool.apply(change, self.at).unwrap();
    }

    fn step(&mut self, part: &str, member: &str, seconds: f64) {
        self.apply(Change::Step {
            job: "rl".into(),
            part: part.into(),
            item: self.items,
            device: device(member, 0),
            arrangement: self.pool.arranged("rl").unwrap(),
            seconds,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        });
    }

    /// An item of `rl` run on `member`'s device in `seconds`, its result taken and learnt from.
    fn item(&mut self, member: &str, seconds: f64) {
        self.step("rollout", member, seconds);
        for part in ["rollout", "learn"] {
            self.apply(Change::Result {
                job: "rl".into(),
                part: part.into(),
                item: self.items,
                member: "l".into(),
                hash: format!("sha256:{:064x}", self.items),
                dtype: Dtype::Bf16,
                shape: vec![1],
            });
        }
        self.items += 1;
    }

    /// An item asked of `serve`, under a key of its own.
    fn ask(&mut self) {
        self.asks += 1;
        self.apply(Change::Ask {
            job: "serve".into(),
            key: format!("ask {}", self.asks),
            items: vec![InputItems {
                input: "x".into(),
                dtype: Dtype::Bf16,
                shape: vec![1],
                items: vec![format!("sha256:{:064x}", self.asks)],
            }],
            interactive: false,
        });
    }

    /// The allocations of a turn's question: is a tick due?
    fn due(&self) -> usize {
        let mut due = true;
        let count = allocations(|| {
            due = self.pool.waits_with_members() || self.pool.raise_due() || self.pool.late_due();
        });
        assert!(!due, "nothing waits, none may be raised, and none is late");
        count
    }
}

#[test]
fn whether_a_tick_is_due_costs_no_more_the_more_items_a_job_has_done() {
    let mut turns = Turns::new();
    let before = turns.due();
    assert!(before > 0, "the allocations are counted");
    for _ in 0..500 {
        turns.item("a", 1.0);
    }
    assert_eq!(turns.due(), before);
}

#[test]
fn whether_a_tick_is_due_costs_no_more_the_more_was_asked_of_a_service() {
    let mut turns = Turns::new();
    let before = turns.due();
    for _ in 0..500 {
        turns.ask();
    }
    assert_eq!(turns.due(), before);
}
