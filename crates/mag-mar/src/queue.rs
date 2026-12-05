//! The coordinator's queue of a job's items, for a part whose copies share them (mag.md 8.8,
//! rule 3; [`crate::placed::shares`]).
//!
//! The runner of each copy pulls a batch of items from the coordinator (`mag_by::Control::Pull`),
//! and is given them (`mag_by::Control::Given`). A queue is made, under one arrangement of the
//! job's work, from the items the part has no result of: when the job is first placed, when its
//! arrangement changes, and when a coordinator takes up its ledger. So a batch given under an
//! arrangement before, or by a coordinator before, is void here, and a copy that still runs it
//! wastes those steps at most: a result is counted once, by part and item. Nothing of a queue is
//! written to the ledger: a pull is not a decision the pool's loop replays, and each step says
//! which member ran which item.
//!
//! - Its items are `free`, given to no copy, or `out`, given to copies that have not sent their
//!   result yet; an item leaves the queue with its first result.
//! - A pull is given the first [`batch`] items of `free`, in increasing order. With none free, a
//!   copy that is idle, every item given to it having a result, is given items out that it does
//!   not hold, those given out first first, one at a time ([`batch`] of none free): at the end of
//!   the job's items an idle copy takes over what a slower one holds, and the first result wins.
//! - A pull with nothing to give it is held, not answered empty: answered once its copy is idle
//!   and items are out that it does not hold, or once items come free; dropped with the queue.
//! - Items given to a copy on a control channel, and pulled for by that copy on another, may never
//!   have reached it: they come free again. So do items whose `Given` could not be said.

use std::collections::{BTreeMap, BTreeSet};

use mag_by::DeviceId;

/// The seconds of work a batch is sized to, at its copy's step time: a pull is one round trip
/// on a channel already open, so it costs well under 1% of a batch, and the work left unbalanced
/// at the end is about one batch of the slowest copy, which the end-game takes over.
pub(crate) const BATCH_SECONDS: f64 = 2.0;

/// How many of its member's last steps of the part a copy's step time is the mean of.
pub(crate) const STEPS_MEANT: usize = 8;

/// The control channel a pull came on, by the coordinator's number for it; `None` for a copy on
/// the coordinator's own devices, whose runner it tells directly.
pub(crate) type On = Option<u64>;

/// How many items a pull is given: `max(1, min(⌊BATCH_SECONDS / step⌋, ⌈free / (2 × copies)⌉))`,
/// with `step` the copy's step time in seconds, and 1 while it has none. The second term shrinks
/// the batches as the queue empties (guided self-scheduling), so that the copies end together.
pub(crate) fn batch(free: usize, copies: usize, step: Option<f64>) -> usize {
    let Some(step) = step else {
        return 1;
    };
    // A step of no measurable time, or a mean not a number, bounds nothing.
    let by_time = if step > 0.0 {
        (BATCH_SECONDS / step).floor() as usize
    } else {
        usize::MAX
    };
    let by_free = free.div_ceil(2 * copies.max(1));
    by_time.min(by_free).max(1)
}

/// An item given out: to which copies, each with the channel it was given on, and when, as the
/// queue counts its gifts.
#[derive(Clone, Debug)]
struct Out {
    first: u64,
    holders: BTreeMap<DeviceId, On>,
}

/// The queue of one part's items under one arrangement of its job.
#[derive(Clone, Debug)]
pub(crate) struct Queue {
    /// The part's copies, as the arrangement places them.
    copies: Vec<DeviceId>,
    free: BTreeSet<u64>,
    out: BTreeMap<u64, Out>,
    /// The pulls held, by copy, each with the channel it came on.
    held: BTreeMap<DeviceId, On>,
    /// How many gifts it has made: the order items were given out in.
    gifts: u64,
}

impl Queue {
    /// The queue of `items`, each without the part's result, for the copies `copies`.
    pub(crate) fn new(copies: Vec<DeviceId>, items: impl IntoIterator<Item = u64>) -> Queue {
        Queue {
            copies,
            free: items.into_iter().collect(),
            out: BTreeMap::new(),
            held: BTreeMap::new(),
            gifts: 0,
        }
    }

    /// Whether `device` holds one of its copies.
    pub(crate) fn has(&self, device: &DeviceId) -> bool {
        self.copies.contains(device)
    }

    /// How many items are free, and how many out.
    pub(crate) fn counts(&self) -> (usize, usize) {
        (self.free.len(), self.out.len())
    }

    /// A pull by the copy on `device`, said on `on`, its step time `step`: the items it is given,
    /// in increasing order, or `None` if it is held. Items given to it on another channel come
    /// free first.
    pub(crate) fn pull(
        &mut self,
        device: &DeviceId,
        on: On,
        step: Option<f64>,
    ) -> Option<Vec<u64>> {
        let elsewhere: Vec<u64> = self
            .out
            .iter()
            .filter(|(_, out)| out.holders.get(device).is_some_and(|o| *o != on))
            .map(|(&item, _)| item)
            .collect();
        self.unsent(device, &elsewhere);
        self.held.remove(device);
        let given = self.give(device, on, step);
        if given.is_none() {
            self.held.insert(device.clone(), on);
        }
        given
    }

    /// Gives the copy on `device` a batch, if it has anything for it.
    fn give(&mut self, device: &DeviceId, on: On, step: Option<f64>) -> Option<Vec<u64>> {
        let items: Vec<u64> = if self.free.is_empty() {
            // The end-game, for a copy that is idle: items out that it does not hold, given out
            // first first.
            if self
                .out
                .values()
                .any(|out| out.holders.contains_key(device))
            {
                return None;
            }
            let mut others: Vec<(u64, u64)> = self
                .out
                .iter()
                .filter(|(_, out)| !out.holders.contains_key(device))
                .map(|(&item, out)| (out.first, item))
                .collect();
            others.sort_unstable();
            let b = batch(0, self.copies.len(), step);
            let mut items: Vec<u64> = others.into_iter().take(b).map(|(_, i)| i).collect();
            items.sort_unstable();
            items
        } else {
            let b = batch(self.free.len(), self.copies.len(), step);
            let items: Vec<u64> = self.free.iter().take(b).copied().collect();
            for item in &items {
                self.free.remove(item);
            }
            items
        };
        if items.is_empty() {
            return None;
        }
        for &item in &items {
            let first = self.gifts;
            self.out
                .entry(item)
                .or_insert(Out {
                    first,
                    holders: BTreeMap::new(),
                })
                .holders
                .insert(device.clone(), on);
        }
        self.gifts += 1;
        Some(items)
    }

    /// The part's first result of `item` came: it leaves the queue.
    pub(crate) fn result(&mut self, item: u64) {
        self.free.remove(&item);
        self.out.remove(&item);
    }

    /// The copy on `device` may not hold `items`: they were given it on a channel it no longer
    /// pulls on, or their `Given` could not be said. Each held by no other copy comes free.
    pub(crate) fn unsent(&mut self, device: &DeviceId, items: &[u64]) {
        for item in items {
            if let Some(out) = self.out.get_mut(item) {
                out.holders.remove(device);
                if out.holders.is_empty() {
                    self.out.remove(item);
                    self.free.insert(*item);
                }
            }
        }
    }

    /// Answers each pull held that it now has something for, each copy's step time as `step`
    /// gives it: the copy, the channel its pull came on, and its items.
    pub(crate) fn answer_held(
        &mut self,
        step: impl Fn(&DeviceId) -> Option<f64>,
    ) -> Vec<(DeviceId, On, Vec<u64>)> {
        let held: Vec<(DeviceId, On)> = self.held.iter().map(|(d, o)| (d.clone(), *o)).collect();
        let mut answers = Vec::new();
        for (device, on) in held {
            if let Some(items) = self.give(&device, on, step(&device)) {
                self.held.remove(&device);
                answers.push((device, on, items));
            }
        }
        answers
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(member: &str) -> DeviceId {
        DeviceId {
            member: member.into(),
            index: 0,
        }
    }

    #[test]
    fn a_batch_is_two_seconds_of_steps_shrinking_as_the_queue_empties_and_one_at_least() {
        // No step yet: one item.
        assert_eq!(batch(100, 2, None), 1);
        // 2 s of 0.1 s steps is 20, and 100 free among 2 copies allows 25.
        assert_eq!(batch(100, 2, Some(0.1)), 20);
        // 30 free among 2 copies allows 8: the batches shrink as the queue empties.
        assert_eq!(batch(30, 2, Some(0.1)), 8);
        assert_eq!(batch(3, 2, Some(0.1)), 1);
        // A step longer than 2 s, or none free: one item.
        assert_eq!(batch(100, 2, Some(3.0)), 1);
        assert_eq!(batch(0, 2, Some(0.1)), 1);
        // A step of no measurable time is bounded by the queue alone.
        assert_eq!(batch(100, 1, Some(0.0)), 50);
    }

    #[test]
    fn a_pull_takes_the_first_free_items_in_order_and_no_free_item_twice() {
        let (fast, slow) = (device("fast"), device("slow"));
        let mut queue = Queue::new(vec![fast.clone(), slow.clone()], [0, 1, 2, 3, 5, 8]);
        assert_eq!(queue.pull(&fast, Some(1), None), Some(vec![0]));
        assert_eq!(queue.pull(&slow, Some(2), None), Some(vec![1]));
        // 4 free among 2 copies: 1 at most.
        assert_eq!(queue.pull(&fast, Some(1), Some(0.01)), Some(vec![2]));
        assert_eq!(queue.pull(&fast, Some(1), Some(0.01)), Some(vec![3]));
        assert_eq!(queue.counts(), (2, 4));
        queue.result(0);
        queue.result(2);
        assert_eq!(queue.counts(), (2, 2));
        // 2 free left: no item given before is given again while one is free.
        assert_eq!(queue.pull(&slow, Some(2), None), Some(vec![5]));
        assert_eq!(queue.pull(&fast, Some(1), None), Some(vec![8]));
        assert_eq!(queue.counts(), (0, 4));
    }

    #[test]
    fn with_none_free_an_idle_copy_takes_over_items_out_given_out_first_first() {
        let (fast, slow) = (device("fast"), device("slow"));
        let mut queue = Queue::new(vec![fast.clone(), slow.clone()], 0..4);
        assert_eq!(queue.pull(&slow, Some(2), None), Some(vec![0]));
        assert_eq!(queue.pull(&slow, Some(2), None), Some(vec![1]));
        assert_eq!(queue.pull(&fast, Some(1), None), Some(vec![2]));
        assert_eq!(queue.pull(&fast, Some(1), None), Some(vec![3]));
        // None free, and the fast copy holds item 3 still: not idle, its pull is held.
        assert_eq!(queue.pull(&fast, Some(1), None), None);
        queue.result(2);
        assert!(queue.answer_held(|_| None).is_empty());
        // Item 3's result in, it is idle: given what the slow one holds, item 0 first, as it was
        // given out first.
        queue.result(3);
        assert_eq!(
            queue.answer_held(|_| None),
            [(fast.clone(), Some(1), vec![0])]
        );
        queue.result(0);
        assert_eq!(queue.pull(&fast, Some(1), None), Some(vec![1]));
        // It holds all that is out: its pull is held. The first result of an item counts, and
        // the item leaves the queue.
        assert_eq!(queue.pull(&fast, Some(1), None), None);
        queue.result(1);
        assert_eq!(queue.counts(), (0, 0));
        assert!(queue.answer_held(|_| None).is_empty());
    }

    #[test]
    fn a_held_pull_is_answered_when_items_come_free_for_it() {
        let (a, b) = (device("a"), device("b"));
        let mut queue = Queue::new(vec![a.clone(), b.clone()], 0..1);
        assert_eq!(queue.pull(&a, Some(1), None), Some(vec![0]));
        assert_eq!(queue.pull(&b, Some(2), None), Some(vec![0]));
        assert_eq!(queue.pull(&a, Some(1), None), None);
        assert_eq!(queue.pull(&b, Some(2), None), None);
        assert!(queue.answer_held(|_| None).is_empty());
        // The word giving `a` item 0 could not be said: `a` does not hold it, and is idle; `b`
        // does. `a`'s held pull is given it again, at the end of the items.
        queue.unsent(&a, &[0]);
        assert_eq!(queue.answer_held(|_| None), [(a.clone(), Some(1), vec![0])]);
        // Said to neither: it comes free, and the pull still held is given it.
        queue.unsent(&a, &[0]);
        queue.unsent(&b, &[0]);
        assert_eq!(queue.counts(), (1, 0));
        assert_eq!(queue.answer_held(|_| None), [(b, Some(2), vec![0])]);
        assert_eq!(queue.counts(), (0, 1));
    }

    #[test]
    fn items_given_on_a_channel_that_ended_come_free_when_the_copy_pulls_on_another() {
        let (a, b) = (device("a"), device("b"));
        let mut queue = Queue::new(vec![a.clone()], 0..4);
        assert_eq!(queue.pull(&a, Some(1), Some(0.01)), Some(vec![0, 1]));
        // Pulled again on the channel its member joined again on: items 0 and 1 may never have
        // reached it. They come free, and it is given them again, first.
        assert_eq!(queue.pull(&a, Some(3), Some(0.01)), Some(vec![0, 1]));
        assert_eq!(queue.counts(), (2, 2));
        // On the same channel, what it holds stays its own.
        assert_eq!(queue.pull(&a, Some(3), None), Some(vec![2]));
        assert_eq!(queue.counts(), (1, 3));
        // The coordinator's own copy has no channel, and keeps what it holds.
        let mut own = Queue::new(vec![b.clone()], 0..2);
        assert_eq!(own.pull(&b, None, None), Some(vec![0]));
        assert_eq!(own.pull(&b, None, None), Some(vec![1]));
    }
}
