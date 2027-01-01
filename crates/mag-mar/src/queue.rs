//! The coordinator's queue of a job's items, for a part whose copies share them (mag.md 8.8,
//! rule 3; [`mag_by::Graph::shares`]).
//!
//! The runner of each copy pulls a batch of items from the coordinator (`mag_by::Control::Pull`),
//! and is given them (`mag_by::Control::Given`). A queue is made, under one arrangement of the
//! job's work, from the items the part has no result of: when the job is first placed, when its
//! arrangement changes, and when a coordinator takes up its ledger. A copy the arrangement before
//! placed too runs on through the change ([`crate::work`]), so the queue made then carries over
//! what each such copy holds ([`Queue::carrying`]), and gives it to no other. What a copy taken
//! off held is free, and a coordinator that takes up its ledger knows nothing of what is out: a
//! copy that still runs an item given to another then wastes that step at most, as a result is
//! counted once, by part and item. Nothing of a queue is written to the ledger: a pull is not a
//! decision the pool's loop replays, and each step says which member ran which item.
//!
//! - Its items are `free`, given to no copy, or `out`, given to copies that have not sent their
//!   result yet; an item leaves the queue with its first result.
//! - A pull is given the first [`batch`] items of `free`, in increasing order. With none free, a
//!   copy that is idle, every item given to it having a result, is given items out that it does
//!   not hold, those given out first first, one at a time ([`batch`] of none free): at the end of
//!   the job's items an idle copy takes over what a slower one holds, and the first result wins.
//!   A loop's source takes over no item another copy of its own member holds: a result says its
//!   member and not its copy, and must be told whose step made it ([`crate::rollouts`]).
//! - A pull with nothing to give it is held, not answered empty: answered once its copy is idle
//!   and items are out that it does not hold, or once items come free; dropped with the queue,
//!   its copy pulling again if it runs on.
//! - A pull says what its copy holds: the items given it that it has not run, and those it ran
//!   whose results it has not been told are here, however many pulls ago. An item out to the copy
//!   that the pull does not name comes free again: its `Given` was lost with a channel, its result
//!   was dropped on its way, or the copy's program started again. An item it names that is free is
//!   out to it: a coordinator started again learns so what is still out, and gives it to no other
//!   copy before the end-game. One it names whose result came has left the queue, and is nobody's.
//!   The queue holds what the copies say, not what it said to them.
//! - So an item is out while its result is on its way, and is not given again for that, but in the
//!   end-game, to an idle copy. A loop's copies are given an item only while few are out, and none
//!   more than its share of them ([`Queue::at_most_each`]), so that one whose results are long on
//!   their way does not have them all; several such copies may (the coordinator's `share`).

use std::collections::{BTreeMap, BTreeSet};

use mag_by::DeviceId;

/// A copy of the part, by its device and its number there, counted from 0: a device may hold
/// more than one ([`mag_by::Arrangement::counts`]), each pulling as its own.
pub(crate) type CopyAt = (DeviceId, u32);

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

/// An item given out: to which copies, and when, as the queue counts its gifts.
#[derive(Clone, Debug)]
struct Out {
    first: u64,
    holders: BTreeSet<CopyAt>,
}

/// The queue of one part's items under one arrangement of its job.
#[derive(Clone, Debug)]
pub(crate) struct Queue {
    /// The part's copies, as the arrangement places them.
    copies: Vec<CopyAt>,
    free: BTreeSet<u64>,
    /// The items a service was asked interactively whose results are not in, free or out: of
    /// them, those free are given ahead of the rest. Kept while out, so that one given and
    /// dropped is free and first again.
    urgent: BTreeSet<u64>,
    out: BTreeMap<u64, Out>,
    /// The pulls held, one a copy at most, each with the channel it came on: the one held longest
    /// first, in which order they are answered. By another, as the copies' names, a copy late in it
    /// would wait for as long as those before it can run all that `cap` lets out.
    held: Vec<(CopyAt, On)>,
    /// How many gifts it has made: the order items were given out in.
    gifts: u64,
    /// The most items it has out at once, if set: for a part whose results another takes K at
    /// a time ([`mag_by::Edge::take`]), as many as the coordinator's `cap` says, by the results
    /// held for that part; a copy that ran more would make results older by the time they are
    /// taken.
    cap: Option<usize>,
    /// The most items one copy has out at once, if set: so that one whose results are long on
    /// their way does not have all that `cap` lets out, and the others stand idle for it.
    each: Option<usize>,
    /// It gives one item at a time: a part whose results are taken, each held by the copy that
    /// runs it until it is made, so that the copy is not given one more while the results
    /// already made wait to be taken.
    one: bool,
}

impl Queue {
    /// The queue of `items`, each without the part's result, for the copies `copies`.
    pub(crate) fn new(copies: Vec<CopyAt>, items: impl IntoIterator<Item = u64>) -> Queue {
        Queue {
            copies,
            free: items.into_iter().collect(),
            urgent: BTreeSet::new(),
            out: BTreeMap::new(),
            held: Vec::new(),
            gifts: 0,
            cap: None,
            each: None,
            one: false,
        }
    }

    /// The queue, with what the copies it has hold still of `before`, the queue of the arrangement
    /// before: an item free here, and out there to a copy that both have, is out to that copy, as
    /// long since as it was. A copy that began again meanwhile holds nothing, and its first pull
    /// says so ([`Queue::pull`]).
    pub(crate) fn carrying(mut self, before: &Queue) -> Queue {
        self.gifts = before.gifts;
        for (&item, out) in &before.out {
            let holders: BTreeSet<CopyAt> = (out.holders.iter())
                .filter(|copy| self.has(copy))
                .cloned()
                .collect();
            if !holders.is_empty() && self.free.remove(&item) {
                let first = out.first;
                self.out.insert(item, Out { first, holders });
            }
        }
        self
    }

    /// The queue, giving one item to a pull ([`Queue::one`]).
    pub(crate) fn one_at_a_time(mut self) -> Queue {
        self.one = true;
        self
    }

    /// The queue, no copy having more than `each` items out at once, if set: a pull of one that has
    /// is held.
    pub(crate) fn at_most_each(mut self, each: Option<usize>) -> Queue {
        self.each = each;
        self
    }

    /// Has at most `cap` items out at once, if set, holding the pulls it would give more; none
    /// once it is not.
    pub(crate) fn cap(&mut self, cap: Option<usize>) {
        self.cap = cap;
    }

    /// Whether `copy` is one of its copies.
    pub(crate) fn has(&self, device: &CopyAt) -> bool {
        self.copies.contains(device)
    }

    /// How many copies it has.
    pub(crate) fn copies(&self) -> usize {
        self.copies.len()
    }

    /// How many items are free, and how many out.
    pub(crate) fn counts(&self) -> (usize, usize) {
        (self.free.len(), self.out.len())
    }

    /// A pull by the copy `device`, said on `on`, holding `holds`, its step time `step`: the
    /// items it is given, in increasing order, or `None` if it is held. First what it holds is
    /// taken as so: an item out to it and not in `holds` comes free, unless another copy holds
    /// it, and a free item in `holds` is out to it.
    pub(crate) fn pull(
        &mut self,
        device: &CopyAt,
        on: On,
        holds: &BTreeSet<u64>,
        step: Option<f64>,
    ) -> Option<Vec<u64>> {
        let dropped: Vec<u64> = self
            .out
            .iter()
            .filter(|(item, out)| out.holders.contains(device) && !holds.contains(item))
            .map(|(&item, _)| item)
            .collect();
        for item in dropped {
            if let Some(out) = self.out.get_mut(&item) {
                out.holders.remove(device);
                if out.holders.is_empty() {
                    self.out.remove(&item);
                    self.free.insert(item);
                }
            }
        }
        let mut taken = false;
        for &item in holds {
            if self.free.remove(&item) {
                let first = self.gifts;
                self.out.insert(
                    item,
                    Out {
                        first,
                        holders: BTreeSet::from([device.clone()]),
                    },
                );
                taken = true;
            } else if let Some(out) = self.out.get_mut(&item) {
                // Of a loop, not one out to another copy of its member, to which it was given
                // since: what this copy names is a run before that one's, its result let go.
                let beside = |other: &CopyAt| other != device && other.0.member == device.0.member;
                if !(self.one && out.holders.iter().any(beside)) {
                    out.holders.insert(device.clone());
                }
            }
        }
        if taken {
            self.gifts += 1;
        }
        let given = self.give(device, step);
        let held = self.held.iter().position(|(copy, _)| copy == device);
        match (held, given.is_some()) {
            (Some(at), true) => {
                self.held.remove(at);
            }
            // Said again, it keeps its place.
            (Some(at), false) => self.held[at].1 = on,
            (None, true) => {}
            (None, false) => self.held.push((device.clone(), on)),
        }
        given
    }

    /// Gives the copy `device` a batch, if it has anything for it.
    fn give(&mut self, device: &CopyAt, step: Option<f64>) -> Option<Vec<u64>> {
        let has = |out: &&Out| out.holders.contains(device);
        if self.cap.is_some_and(|cap| self.out.len() >= cap)
            || (self.each).is_some_and(|each| self.out.values().filter(has).count() >= each)
        {
            return None;
        }
        let step = if self.one { None } else { step };
        let items: Vec<u64> = if self.free.is_empty() {
            // The end-game, for a copy that is idle: items out that it does not hold, given out
            // first first.
            if self.out.values().any(|out| out.holders.contains(device)) {
                return None;
            }
            let beside = |out: &Out| out.holders.iter().any(|(d, _)| d.member == device.0.member);
            let mut others: Vec<(u64, u64)> = self
                .out
                .iter()
                .filter(|(_, out)| !out.holders.contains(device) && !(self.one && beside(out)))
                .map(|(&item, out)| (out.first, item))
                .collect();
            others.sort_unstable();
            let b = batch(0, self.copies.len(), step);
            let mut items: Vec<u64> = others.into_iter().take(b).map(|(_, i)| i).collect();
            items.sort_unstable();
            items
        } else {
            // Interactive items first, each in order, then the rest: so a batch may say its items
            // out of order, and its copy runs them as said.
            let b = batch(self.free.len(), self.copies.len(), step);
            let items: Vec<u64> = self
                .urgent
                .iter()
                .filter(|i| self.free.contains(i))
                .chain(self.free.iter().filter(|i| !self.urgent.contains(i)))
                .take(b)
                .copied()
                .collect();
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
                    holders: BTreeSet::new(),
                })
                .holders
                .insert(device.clone());
        }
        self.gifts += 1;
        Some(items)
    }

    /// Items asked of a service, each new: free from now, for the next pull or one held, and
    /// given ahead of the rest if `interactive`.
    pub(crate) fn add(&mut self, items: impl IntoIterator<Item = u64>, interactive: bool) {
        for item in items {
            self.free.insert(item);
            if interactive {
                self.urgent.insert(item);
            }
        }
    }

    /// The part's first result of `item` came: it leaves the queue.
    pub(crate) fn result(&mut self, item: u64) {
        self.free.remove(&item);
        self.urgent.remove(&item);
        self.out.remove(&item);
    }

    /// The result of `item` was not taken, too old by the time it would have been
    /// (`mag_by::Change::Stale`): it is free again, for its next pull or one held.
    pub(crate) fn again(&mut self, item: u64) {
        self.out.remove(&item);
        self.free.insert(item);
    }

    /// Answers each pull held that it now has something for, the one held longest first, each
    /// copy's step time as `step` gives it: the copy, the channel its pull came on, and its items.
    pub(crate) fn answer_held(
        &mut self,
        step: impl Fn(&CopyAt) -> Option<f64>,
    ) -> Vec<(CopyAt, On, Vec<u64>)> {
        let mut answers = Vec::new();
        for (device, on) in std::mem::take(&mut self.held) {
            match self.give(&device, step(&device)) {
                Some(items) => answers.push((device, on, items)),
                None => self.held.push((device, on)),
            }
        }
        answers
    }
}

/// The queue held to the answers of its Lean model, in `verif/`.
#[cfg(test)]
#[path = "queue_model.rs"]
mod model;

#[cfg(test)]
mod tests {
    use super::*;

    fn device(member: &str) -> CopyAt {
        let d = DeviceId {
            member: member.into(),
            index: 0,
        };
        (d, 0)
    }

    #[test]
    fn items_added_to_a_queue_answer_a_pull_held_for_want_of_them() {
        let (a, b) = (device("a"), device("b"));
        let mut queue = Queue::new(vec![a.clone(), b.clone()], []);
        // Nothing to give: held, both.
        assert_eq!(pull(&mut queue, &a, &[], None), None);
        assert_eq!(pull(&mut queue, &b, &[], None), None);
        queue.add([0, 1], false);
        let answers = queue.answer_held(|_| None);
        let given: Vec<(String, Vec<u64>)> = answers
            .into_iter()
            .map(|(d, _, items)| (d.0.member, items))
            .collect();
        assert_eq!(given, [("a".into(), vec![0]), ("b".into(), vec![1])]);
        assert_eq!(queue.counts(), (0, 2));
    }

    /// Three copies, of whose items one may be out at a time: each has its turn, whatever its name;
    /// and a pull said again, as after its member joined again, keeps its place.
    #[test]
    fn the_pull_held_longest_is_answered_first() {
        let copies = ["c", "a", "b"].map(device);
        let turn = |item: u64| &copies[item as usize % 3];
        let mut queue = Queue::new(copies.to_vec(), 0..9).one_at_a_time();
        queue.cap(Some(1));
        assert_eq!(pull(&mut queue, turn(0), &[], None), Some(vec![0]));
        assert_eq!(pull(&mut queue, turn(1), &[], None), None);
        assert_eq!(pull(&mut queue, turn(2), &[], None), None);
        for item in 1..9 {
            // The copy that ran the last item pulls, its result not here yet; and the one whose
            // turn it is says its pull again, on another channel.
            assert_eq!(pull(&mut queue, turn(item - 1), &[item - 1], None), None);
            let again = queue.pull(turn(item), Some(7), &BTreeSet::new(), None);
            assert_eq!(again, None);
            queue.result(item - 1);
            let given = queue.answer_held(|_| None);
            assert_eq!(given, [(turn(item).clone(), Some(7), vec![item])]);
        }
    }

    #[test]
    fn items_asked_interactively_are_given_ahead_of_the_rest() {
        let a = device("a");
        let mut queue = Queue::new(vec![a.clone()], 0..10);
        queue.add(10..12, true);
        // 0.5 s a step: batches of 4.
        assert_eq!(
            pull(&mut queue, &a, &[], Some(0.5)),
            Some(vec![10, 11, 0, 1])
        );
        // Asked while the copy holds that batch: first in its next.
        queue.add(12..13, true);
        assert_eq!(
            pull(&mut queue, &a, &[10, 11, 0, 1], Some(0.5)),
            Some(vec![12, 2, 3, 4])
        );
        // An interactive item a copy holds, as after the queue is made again, is not given again,
        // to it or another.
        let b = device("b");
        let mut queue = Queue::new(vec![a.clone(), b.clone()], 0..10);
        queue.add(10..11, true);
        assert_eq!(pull(&mut queue, &a, &[10], None), Some(vec![0]));
        assert_eq!(pull(&mut queue, &b, &[], None), Some(vec![1]));
        // Given and dropped: free again, and first again.
        let mut queue = Queue::new(vec![a.clone()], 0..10);
        queue.add(10..11, true);
        assert_eq!(pull(&mut queue, &a, &[], None), Some(vec![10]));
        assert_eq!(pull(&mut queue, &a, &[], None), Some(vec![10]));
        // Its result in: no longer first.
        queue.result(10);
        assert_eq!(pull(&mut queue, &a, &[], None), Some(vec![0]));
    }

    #[test]
    fn a_queue_made_again_carries_over_what_the_copies_that_stay_hold() {
        let (stays, leaves, joins) = (device("stays"), device("leaves"), device("joins"));
        let mut before = Queue::new(vec![stays.clone(), leaves.clone()], 0..7);
        for (item, copy) in [(0, &stays), (1, &leaves), (2, &stays), (3, &stays)] {
            before.free.remove(&item);
            let holders = BTreeSet::from([copy.clone()]);
            before.out.insert(
                item,
                Out {
                    first: 10 - item,
                    holders,
                },
            );
        }
        // Taken over at the end by the copy that leaves: the one that stays holds it still.
        before
            .out
            .get_mut(&3)
            .unwrap()
            .holders
            .insert(leaves.clone());
        before.gifts = 11;
        // The items with no result now: item 2's came as the arrangement changed.
        let mut now = Queue::new(vec![stays.clone(), joins.clone()], [0, 1, 3, 4, 5, 6]);
        now.add([4, 0], true);
        let mut now = now.carrying(&before);
        assert_eq!(now.counts(), (4, 2));
        // What the copy that left held is free, and what the one that stays holds is not: the
        // copy that joins is given the first, and never the second.
        assert_eq!(pull(&mut now, &joins, &[], None), Some(vec![4]));
        assert_eq!(pull(&mut now, &joins, &[4], None), Some(vec![1]));
        assert_eq!(pull(&mut now, &joins, &[4, 1], None), Some(vec![5]));
        assert_eq!(pull(&mut now, &joins, &[4, 1, 5], None), Some(vec![6]));
        assert_eq!(pull(&mut now, &joins, &[4, 1, 5, 6], None), None);
        // The one that stays says it ended item 0, whose result is on the way: nothing comes free.
        assert_eq!(pull(&mut now, &stays, &[0, 3], None), None);
        assert_eq!(now.counts(), (0, 6));
        // Idle, a copy takes over what is out in the order it was given out, over the change.
        for item in [4, 1, 5, 6] {
            now.result(item);
        }
        let taken = now.answer_held(|_| None);
        assert_eq!(taken, [(joins.clone(), Some(5), vec![3])]);
        // A copy whose program began again meanwhile holds nothing: its pull frees what it held.
        let mut now = Queue::new(vec![stays.clone(), joins.clone()], [0, 1]).carrying(&before);
        assert_eq!(pull(&mut now, &joins, &[], None), Some(vec![1]));
        assert_eq!(pull(&mut now, &stays, &[], None), Some(vec![0]));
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

    /// A pull by `device`, holding `holds`, on the channel numbered as its member.
    fn pull(
        queue: &mut Queue,
        device: &CopyAt,
        holds: &[u64],
        step: Option<f64>,
    ) -> Option<Vec<u64>> {
        let holds: BTreeSet<u64> = holds.iter().copied().collect();
        queue.pull(device, Some(device.0.member.len() as u64), &holds, step)
    }

    #[test]
    fn a_pull_takes_the_first_free_items_in_order_and_no_free_item_twice() {
        let (fast, slow) = (device("fast"), device("slow"));
        let mut queue = Queue::new(vec![fast.clone(), slow.clone()], [0, 1, 2, 3, 5, 8]);
        assert_eq!(pull(&mut queue, &fast, &[], None), Some(vec![0]));
        assert_eq!(pull(&mut queue, &slow, &[], None), Some(vec![1]));
        // 4 free among 2 copies: 1 at most.
        assert_eq!(pull(&mut queue, &fast, &[0], Some(0.01)), Some(vec![2]));
        assert_eq!(pull(&mut queue, &fast, &[0, 2], Some(0.01)), Some(vec![3]));
        assert_eq!(queue.counts(), (2, 4));
        queue.result(0);
        queue.result(2);
        assert_eq!(queue.counts(), (2, 2));
        // 2 free left: no item given before is given again while one is free.
        assert_eq!(pull(&mut queue, &slow, &[1], None), Some(vec![5]));
        assert_eq!(pull(&mut queue, &fast, &[3], None), Some(vec![8]));
        assert_eq!(queue.counts(), (0, 4));
    }

    #[test]
    fn with_none_free_an_idle_copy_takes_over_items_out_given_out_first_first() {
        let (fast, slow) = (device("fast"), device("slow"));
        let mut queue = Queue::new(vec![fast.clone(), slow.clone()], 0..4);
        assert_eq!(pull(&mut queue, &slow, &[], None), Some(vec![0]));
        assert_eq!(pull(&mut queue, &slow, &[0], None), Some(vec![1]));
        assert_eq!(pull(&mut queue, &fast, &[], None), Some(vec![2]));
        assert_eq!(pull(&mut queue, &fast, &[2], None), Some(vec![3]));
        // None free, and the fast copy holds items 2 and 3 still: not idle, its pull is held.
        assert_eq!(pull(&mut queue, &fast, &[2, 3], None), None);
        queue.result(2);
        assert!(queue.answer_held(|_| None).is_empty());
        // Item 3's result in, it is idle: given what the slow one holds, item 0 first, as it was
        // given out first.
        queue.result(3);
        assert_eq!(
            queue.answer_held(|_| None),
            [(fast.clone(), Some(4), vec![0])]
        );
        queue.result(0);
        assert_eq!(pull(&mut queue, &fast, &[], None), Some(vec![1]));
        // It holds all that is out: its pull is held. The first result of an item counts, and
        // the item leaves the queue.
        assert_eq!(pull(&mut queue, &fast, &[1], None), None);
        queue.result(1);
        assert_eq!(queue.counts(), (0, 0));
        assert!(queue.answer_held(|_| None).is_empty());
    }

    /// A copy that has as many items out as each may is given none until a result of its own is
    /// here; the copy beside it is given what is free meanwhile.
    #[test]
    fn a_copy_with_as_many_items_out_as_each_may_have_is_given_no_more() {
        let (slow, fast) = (device("laptop"), device("phone"));
        let mut queue = Queue::new(vec![slow.clone(), fast.clone()], 0..6)
            .one_at_a_time()
            .at_most_each(Some(2));
        assert_eq!(pull(&mut queue, &slow, &[], None), Some(vec![0]));
        assert_eq!(pull(&mut queue, &slow, &[0], None), Some(vec![1]));
        assert_eq!(pull(&mut queue, &slow, &[0, 1], None), None);
        for item in 2..5 {
            assert_eq!(pull(&mut queue, &fast, &[], None), Some(vec![item]));
            queue.result(item);
            assert!(queue.answer_held(|_| None).is_empty());
        }
        queue.result(0);
        let given = queue.answer_held(|_| None);
        assert_eq!(given, [(slow, Some(6), vec![5])]);
        assert_eq!(queue.counts(), (0, 2));
    }

    #[test]
    fn a_loops_item_goes_to_no_second_copy_of_the_member_that_holds_it() {
        let (first, phone) = (device("laptop"), device("phone"));
        let second = (first.0.clone(), 1);
        let mut other = device("laptop");
        other.0.index = 1;
        let copies = vec![first.clone(), second.clone(), other.clone(), phone.clone()];
        let mut queue = Queue::new(copies.clone(), [0, 1]).one_at_a_time();
        assert_eq!(pull(&mut queue, &first, &[], None), Some(vec![0]));
        assert_eq!(pull(&mut queue, &phone, &[], None), Some(vec![1]));
        // None free: the laptop's second copy takes over the phone's item, though its own
        // member's was given out first; and its copy on another device then takes over none.
        assert_eq!(pull(&mut queue, &second, &[], None), Some(vec![1]));
        assert_eq!(pull(&mut queue, &other, &[], None), None);
        queue.result(1);
        assert!(queue.answer_held(|_| None).is_empty());
        // The phone's takes over the laptop's.
        assert_eq!(pull(&mut queue, &phone, &[], None), Some(vec![0]));
        // Of a part whose results nothing takes, any idle copy does.
        let mut queue = Queue::new(copies, [0]);
        assert_eq!(pull(&mut queue, &first, &[], None), Some(vec![0]));
        assert_eq!(pull(&mut queue, &second, &[], None), Some(vec![0]));
    }

    #[test]
    fn a_pull_holding_nothing_frees_what_its_copy_was_given_and_it_is_given_it_again() {
        // A copy alone: its batch lost with its channel, it pulls holding nothing.
        let a = device("a");
        let mut queue = Queue::new(vec![a.clone()], 0..4);
        assert_eq!(pull(&mut queue, &a, &[], Some(0.01)), Some(vec![0, 1]));
        assert_eq!(queue.counts(), (2, 2));
        // Were it not to say what it holds, items 0 and 1 would stay out to it, and with 2 and 3
        // given its pull would be held for ever.
        assert_eq!(pull(&mut queue, &a, &[], Some(0.01)), Some(vec![0, 1]));
        assert_eq!(queue.counts(), (2, 2));
        // Holding one of them, the other comes free, and is given first.
        assert_eq!(pull(&mut queue, &a, &[1], None), Some(vec![0]));
        assert_eq!(queue.counts(), (2, 2));
        // An item another copy holds stays out to that one: none comes free, and the copy that
        // dropped it, idle, is given it as at the end of the items.
        let b = device("b");
        let mut two = Queue::new(vec![a.clone(), b.clone()], 0..1);
        assert_eq!(pull(&mut two, &a, &[], None), Some(vec![0]));
        assert_eq!(pull(&mut two, &b, &[], None), Some(vec![0]));
        assert_eq!(pull(&mut two, &a, &[], None), Some(vec![0]));
        assert_eq!(two.counts(), (0, 1));
    }

    #[test]
    fn a_queue_made_again_takes_what_each_copy_holds_from_its_first_pull() {
        // A coordinator started again: every item without a result is free.
        let (a, b) = (device("a"), device("b"));
        let mut queue = Queue::new(vec![a.clone(), b.clone()], 0..6);
        // `a` still runs items 2 and 3: they are out to it, and it is given the first free one.
        assert_eq!(pull(&mut queue, &a, &[2, 3], None), Some(vec![0]));
        assert_eq!(queue.counts(), (3, 3));
        // `b` is given only free items while any is free, never 2 or 3.
        assert_eq!(pull(&mut queue, &b, &[], None), Some(vec![1]));
        assert_eq!(pull(&mut queue, &b, &[1], None), Some(vec![4]));
        assert_eq!(pull(&mut queue, &b, &[1, 4], None), Some(vec![5]));
        assert_eq!(pull(&mut queue, &b, &[1, 4, 5], None), None);
        // Idle, at the end, it takes over what `a` held first.
        for item in [1, 4, 5] {
            queue.result(item);
        }
        assert_eq!(queue.answer_held(|_| None), [(b, Some(1), vec![2])]);
    }
}
