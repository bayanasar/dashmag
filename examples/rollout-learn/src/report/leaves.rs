//! What each member that went, or came back, cost the run: whose rollouts, and which.
//!
//! The ledger has a line of a rollout's step, written at its end, and none of its item being given.
//! So a rollout in flight on a member that died has no line, and is told from the rest: the lowest
//! item free is given first, a copy holds one item at a time, and a member that stays says its step
//! whatever becomes of it. Told after its member's line, as a device taken back tells the one its
//! copy was in, it was in flight then. An item free since some time (the submission, a result of it
//! thrown away, a going that lost it) was out once a later one was begun. Its holder is the copy
//! that ran it next, unless that one ran another item meanwhile, or was placed only after, as the
//! pool had the copies ([`places`](super::places)): then it is one that never told, the member that
//! went, if its own last step had ended by then. The item may have run again before the member's
//! line: the pool can place the job again, or an idle copy take over what another holds, while the
//! member's grace runs. And the later one may have been begun only after that line: it was given
//! before if it is the first its copy told since.
//!
//! Two things that cannot show. An item after which nothing was given before the going looks like
//! one never given. And an item that a copy ran next which had stood idle since may have been that
//! copy's from the start. Or it was another's: of a member that went, or a copy the pool took off,
//! that told no step after. What such a one held was free from then on and went before a later
//! item, so it is none that went before the last sure sign that the item was out.

use std::collections::{BTreeMap, BTreeSet};

use mag_by::{DeviceId, Removal};
use serde_json::{Value, json};

use super::places::Placed;
use super::run::{Fate, How, Roll, Run, Went, line, name};

/// Seconds within which two of the ledger's times are one: a step's beginning is its line's time
/// less its seconds, which another clock counted.
pub const NEAR: f64 = 1e-3;

/// What one going, or coming back, cost.
pub struct Cost<'a> {
    pub index: usize,
    pub member: &'a str,
    /// The device that went ([`Went::device`]).
    pub device: Option<&'a DeviceId>,
    pub how: How,
    /// What its copies held, if it is known where the copies were.
    pub held: Option<Held>,
    /// Its own steps whose results went with it: the last of a copy, its result on its way then.
    pub on_the_way: Vec<usize>,
    /// Its own steps before those, whose results the coordinator had had time to count.
    pub made: Vec<usize>,
    /// The steps of members that stayed whose items ran again for it.
    pub others: Vec<usize>,
}

/// What the copies of a member that went held.
pub struct Held {
    /// The rollouts the member ran at a time: its copies.
    pub copies: usize,
    /// The items it had begun, or been given, with no step of its own in the ledger before it went.
    pub in_flight: Vec<u64>,
    /// Those of them that another may have held: the copy that ran them next, one taken off, or a
    /// member that went meanwhile.
    pub or_another_s: Vec<u64>,
}

impl Held {
    /// `item` was in flight, and no other's: it told its step after it went.
    fn told_after(&mut self, item: u64) {
        self.or_another_s.retain(|&i| i != item);
        if !self.in_flight.contains(&item) {
            self.in_flight.push(item);
            self.in_flight.sort();
        }
    }

    /// The items in flight that were no other's.
    pub fn surely(&self) -> usize {
        self.in_flight.len() - self.or_another_s.len()
    }
}

impl Cost<'_> {
    pub fn words(&self) -> String {
        let how = match self.how {
            How::Left => "leaving",
            How::TakenBack => "being taken back",
            How::CameBack => "coming back",
            How::JoinedAgain => "joining again",
        };
        format!("{}'s {how}", self.member)
    }
}

/// Each going and coming back while the job ran, with its cost: `fates` of `run`'s rollouts.
pub fn costs<'a>(run: &'a Run<'_>, fates: &[Fate]) -> Vec<Cost<'a>> {
    // Since when each item was free again, by what freed it: the entry and its time.
    let mut freed: Vec<(usize, f64, u64)> = (run.thrown.iter())
        .map(|t| (t.index, run.entries[t.index].at, t.item))
        .collect();
    for (r, fate) in run.rolls.iter().zip(fates) {
        if let Fate::Dropped(by) = fate {
            freed.push((*by, run.entries[*by].at, r.item));
        }
    }
    let mut costs = Vec::new();
    for w in &run.went {
        let mut held = (run.places.unknown.is_none()).then(|| held(run, w, &mut freed));
        let own = |i: usize| w.is_of(&run.rolls[i].device);
        let taken_off = |i: usize| {
            let r = &run.rolls[i];
            run.places.taken_off(&r.device, r.copy, r.arrangement)
        };
        // The pool takes a copy off as late with whatever line it finds it late at: what one of
        // another member lost so is not lost by this one's going.
        let late = |by: usize, device: &DeviceId| {
            let stays = run.entries[by].record.candidates.first();
            (stays.iter().flat_map(|c| &c.left_out)).any(|(_, why)| match why {
                Removal::Late {
                    part, device: d, ..
                } => part == run.source && d == device,
                _ => false,
            })
        };
        // A joining again may change the copies with a line before the one that says it, which is
        // its own unless a device went with that.
        let by_it =
            |by: usize| by == w.index || w.is_by(by) && !run.went.iter().any(|x| x.index == by);
        let lost: Vec<usize> = (0..run.rolls.len())
            .filter(|&i| match fates[i] {
                Fate::Dropped(by) => {
                    let its_rule_s = !own(i) && late(by, &run.rolls[i].device);
                    by_it(by) && !(its_rule_s && taken_off(i) == Some(by))
                }
                // Never run again: lost all the same, as its copy was taken off, or by its
                // member's next going.
                Fate::Unheard => own(i) && run.gone(&run.rolls[i], usize::MAX) == Some(w.index),
                _ => false,
            })
            .collect();
        // Each of its copies' last step before it went.
        let mut last: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for (i, r) in run.rolls.iter().enumerate() {
            if own(i) && r.index < w.index {
                last.insert((r.device.index, r.copy), i);
            }
        }
        let (its, others): (Vec<usize>, Vec<usize>) = lost.into_iter().partition(|&i| own(i));
        // A copy taken off in the middle of an item may tell its step all the same, as one of a
        // device taken back does.
        let (after, its): (Vec<usize>, Vec<usize>) =
            (its.into_iter()).partition(|&i| run.rolls[i].index > w.index);
        if let Some(held) = &mut held {
            (after.iter()).for_each(|&i| held.told_after(run.rolls[i].item));
        }
        let (on_the_way, made) = its.into_iter().partition(|i| last.values().any(|l| l == i));
        costs.push(Cost {
            index: w.index,
            member: &w.member,
            device: w.device.as_ref(),
            how: w.how,
            held,
            on_the_way,
            made,
            others,
        });
    }
    costs
}

/// Since when a copy, its device and number, had told all it was given, before the entry of index
/// `before` and as it was placed under that of index `under`: its placing, or the end of the last
/// step it told since. What it had not told then it was given after that.
pub fn free_since(
    run: &Run<'_>,
    copy: (&DeviceId, u32),
    before: usize,
    under: usize,
) -> Option<f64> {
    let there = run.places.there_since(copy.0, copy.1, under)?;
    // Not a step it told only since of a time it was there before.
    let its = |r: &&Roll| {
        (&r.device, r.copy) == copy && r.index < before && run.entries[r.arrangement].at >= there
    };
    let told = run.rolls.iter().rfind(its).map(|r| r.at);
    Some(told.unwrap_or(there))
}

/// Whether some item was surely free as `by` was given its own. A copy is given an item that is out
/// only where none is free, and holds one at a time: where more items than there were copies had
/// been given to none that said so, as far as any line shows, not all of them were out.
pub fn some_was_free(run: &Run<'_>, by: &Roll) -> bool {
    // The earliest it can have been given its item.
    let given = |r: &Roll| {
        let free = free_since(run, (&r.device, r.copy), r.index, r.arrangement);
        free.map_or(r.began(), |free| free.min(r.began()))
    };
    let before: BTreeSet<u64> = (run.rolls.iter())
        .filter(|r| r.item == by.item || given(r) <= by.began() + NEAR)
        .map(|r| r.item)
        .collect();
    let copies = |p: &Placed| p.copies.values().map(|&n| u64::from(n)).sum();
    let placed = run.places.changes.iter().filter(|p| p.index < by.index);
    let most: Option<u64> = placed.map(copies).max();
    most.is_some_and(|most| run.items.saturating_sub(before.len() as u64) > most)
}

/// What the copies of `w`'s member held as it went, each item freed again by it added to `freed`:
/// since when each item was free again, by the entry that freed it and its time.
fn held(run: &Run<'_>, w: &Went, freed: &mut Vec<(usize, f64, u64)>) -> Held {
    // Its copies, and since when the first of them to be free was.
    let copies = run.places.copies_of(|d| w.is_of(d), w.since);
    let free = |&copy: &(&DeviceId, u32)| free_since(run, copy, w.since, w.since - 1);
    let ended = (copies.iter().filter_map(free)).min_by(f64::total_cmp);
    // With no copy, as one that joins again until then, it held nothing.
    let ended = ended.unwrap_or(f64::INFINITY);
    // The rollouts given out before it, as far as can be told: begun before it, or the first
    // told since by a copy that was there. An item it freed would have gone before a later
    // one to any copy that asked after it.
    let given: Vec<&Roll> = (run.rolls.iter())
        .filter(|r| {
            let there = run.places.there_since(&r.device, r.copy, r.arrangement);
            let its = |q: &&Roll| q.device == r.device && q.copy == r.copy;
            let told_since = |q: &Roll| q.index < r.index && q.at >= w.at;
            r.began() < w.at
                || there.is_some_and(|t| t < w.at) && !run.rolls.iter().filter(its).any(told_since)
        })
        .collect();
    let (mut in_flight, mut or_another_s) = (Vec::new(), Vec::new());
    for item in 0..run.items {
        let since = (freed.iter())
            .filter(|&&(index, at, i)| i == item && index < w.index && at <= w.at)
            .map(|f| f.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let begun = |r: &Roll| (r.began() >= since).then(|| r.began());
        // Out since a later item was begun, if it was not begun itself before.
        let later = given.iter().filter(|r| r.item > item);
        let Some(out) = later.filter_map(|r| begun(r)).min_by(f64::total_cmp) else {
            continue;
        };
        let next = (run.rolls.iter())
            .filter(|r| r.item == item && begun(r).is_some())
            .min_by(|a, b| a.began().total_cmp(&b.began()));
        let began = next.map_or(f64::INFINITY, Roll::began);
        if began <= out || ended > out + NEAR {
            continue;
        }
        // Whether the copy of `by` can have held the item all the while: it was there before,
        // and ran no other then.
        let held = |by: &Roll| {
            let since = run.places.there_since(&by.device, by.copy, by.arrangement);
            since.is_none_or(|t| t <= out + NEAR)
                && !(run.rolls.iter())
                    .filter(|r| r.device == by.device && r.copy == by.copy)
                    .any(|r| r.began() < began && r.at > out + NEAR)
        };
        // It was out, and still is not `next`'s, as each later item was given that began before the
        // copy of `next` was free. That was as the later one's own copy was free, or after.
        let before = |r: &Roll| free_since(run, (&r.device, r.copy), r.index, r.arrangement);
        let free = next.map_or(Some(f64::INFINITY), before);
        let out_at = (run.rolls.iter())
            .filter(|r| r.item > item && begun(r).is_some())
            .filter(|r| free.is_some_and(|free| r.began() < free))
            .filter_map(before)
            .fold(ended, f64::max);
        // It may have been another's that went since, or that of a copy taken off.
        let mut anothers = run.lost_by_another(w, out_at, began);
        if let Some(by) = next {
            let its_own = w.is_of(&by.device);
            let held = !its_own && held(by);
            // Begun late by the copy that held it, or nothing says it was out before.
            if began < w.at && (its_own || held) || out >= w.at && held {
                continue;
            }
            anothers |= held;
        }
        if anothers {
            or_another_s.push(item);
        }
        in_flight.push(item);
        // One that may have been another's was free by the time it ran again, for all that is
        // known: until then it may be what the next to go held.
        let free = if anothers { began } else { w.at.min(began) };
        freed.push((w.index, free, item));
    }
    Held {
        copies: copies.len(),
        in_flight,
        or_another_s,
    }
}

/// The cost as the report's line: each rollout by its item, its step's line if it has one, and the
/// line of the step that ran the item again and was counted, if one was. `ran_at_a_time` and
/// `in_flight` are null where it is not known where the copies were.
pub fn finding(cost: &Cost<'_>, run: &Run<'_>, fates: &[Fate]) -> Value {
    let again = |item: u64| {
        (run.rolls.iter().zip(fates))
            .find(|(r, f)| r.item == item && matches!(f, Fate::Counted(_)))
            .map(|(r, _)| line(r.index))
    };
    let steps = |of: &[usize]| -> Vec<Value> {
        (of.iter().map(|&i| &run.rolls[i]))
            .map(|r| {
                json!({
                    "item": r.item,
                    "member": r.device.member,
                    "line": line(r.index),
                    "counted_of_line": again(r.item),
                })
            })
            .collect()
    };
    let in_flight = |held: &Held| -> Vec<Value> {
        (held.in_flight.iter())
            .map(|&item| {
                json!({
                    "item": item,
                    "counted_of_line": again(item),
                    "or_another_s": held.or_another_s.contains(&item),
                })
            })
            .collect()
    };
    json!({ "went": {
        "line": line(cost.index),
        "member": cost.member,
        "device": cost.device.map(name),
        "how": match cost.how {
            How::Left => "left",
            How::TakenBack => "taken back",
            How::CameBack => "came back",
            How::JoinedAgain => "joined again",
        },
        "ran_at_a_time": cost.held.as_ref().map(|h| h.copies),
        "in_flight": cost.held.as_ref().map(in_flight),
        "result_on_its_way": steps(&cost.on_the_way),
        "made_before": steps(&cost.made),
        "of_the_others": steps(&cost.others),
    }})
}
