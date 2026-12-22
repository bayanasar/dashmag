//! What each member that went, or came back, cost the run: whose rollouts, and which.
//!
//! The ledger has a line of a rollout's step, written at its end, and none of its item being given.
//! So a rollout in flight on a member that died has no line, and is told from the rest: the lowest
//! item free is given first, a copy holds one item at a time, and a member that stays says its step
//! whatever becomes of it. An item free since some time (the submission, a result of it thrown
//! away, a going that lost it) was out once a later one was begun. Its holder is the copy that ran
//! it next, unless that one ran another item meanwhile, or was placed only after, by the ledger's
//! arrangements: then it is one that never told, the member that went, if its own last step had
//! ended by then. The item may have run again before the member's line: the pool can place the job
//! again, or an idle copy take over what another holds, while the member's grace runs. And the
//! later one may have been begun only after that line: it was given before if it is the first its
//! copy told since.
//!
//! Two things that cannot show. An item after which nothing was given before the going looks like
//! one never given. And an item that a copy ran next which had stood idle since may have been that
//! copy's from the start, or, where another member went or the pool took a copy off meanwhile,
//! theirs.

use std::collections::BTreeMap;

use mag_by::DeviceId;
use serde_json::{Value, json};

use super::run::{Fate, How, Roll, Run, Went, line};

/// Seconds within which two of the ledger's times are one: a step's beginning is its line's time
/// less its seconds, which another clock counted.
const NEAR: f64 = 1e-3;

/// What one going, or coming back, cost.
pub struct Cost<'a> {
    pub index: usize,
    pub member: &'a str,
    pub how: How,
    /// The rollouts the member ran at a time: its copies.
    pub copies: usize,
    /// The items it had begun, or been given, with no step of its own in the ledger.
    pub in_flight: Vec<u64>,
    /// Those of them that another may have held: the copy that ran them next, one taken off, or a
    /// member that went meanwhile.
    pub or_another_s: Vec<u64>,
    /// Its own steps whose results went with it: the last of a copy, its result on its way then.
    pub on_the_way: Vec<usize>,
    /// Its own steps before those, whose results the coordinator had had time to count.
    pub made: Vec<usize>,
    /// The steps of members that stayed whose items ran again for it.
    pub others: Vec<usize>,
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
        // Its copies, and since when the first of them to be free was: its placing, or the end of
        // the last step it told since. What it held it was given after that.
        let copies = run.copies_of(w.member.as_str(), w.index);
        let free = |&(device, copy): &(&DeviceId, u32)| {
            let its = |r: &&Roll| r.index < w.index && (&r.device, r.copy) == (device, copy);
            let told = run.rolls.iter().rfind(its).map(|r| r.at);
            let there = run.there_since(device, copy, w.index - 1)?;
            Some(there.max(told.unwrap_or(there)))
        };
        let ended = (copies.iter().filter_map(free)).min_by(f64::total_cmp);
        // With no copy, as one that joins again until then, it held nothing.
        let ended = ended.unwrap_or(f64::INFINITY);
        // The rollouts given out before it, as far as can be told: begun before it, or the first
        // told since by a copy that was there. An item it freed would have gone before a later
        // one to any copy that asked after it.
        let given: Vec<&Roll> = (run.rolls.iter())
            .filter(|r| {
                let there = run.there_since(&r.device, r.copy, r.arrangement);
                let its = |q: &&Roll| q.device == r.device && q.copy == r.copy;
                let told_since = |q: &Roll| q.index < r.index && q.at >= w.at;
                r.began() < w.at
                    || there.is_some_and(|t| t < w.at)
                        && !run.rolls.iter().filter(its).any(told_since)
            })
            .collect();
        let (mut in_flight, mut or_another_s) = (Vec::new(), Vec::new());
        for item in 0..run.items {
            let since = (freed.iter())
                .filter(|&&(index, _, i)| i == item && index < w.index)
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
                let since = run.there_since(&by.device, by.copy, by.arrangement);
                since.is_none_or(|t| t <= out + NEAR)
                    && !(run.rolls.iter())
                        .filter(|r| r.device == by.device && r.copy == by.copy)
                        .any(|r| r.began() < began && r.at > out + NEAR)
            };
            // It may have been another's that went meanwhile, or that of a copy taken off.
            let mut anothers = run.lost_by_another(&w.member, ended, began);
            if let Some(by) = next {
                let its_own = by.device.member == w.member;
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
            freed.push((w.index, w.at.min(began), item));
        }
        let own = |i: usize| run.rolls[i].device.member == w.member;
        let lost: Vec<usize> = (0..run.rolls.len())
            .filter(|&i| match fates[i] {
                Fate::Dropped(by) => by == w.index,
                // Never run again: lost by its member's next going all the same.
                Fate::Unheard => {
                    let next = |x: &&Went| x.member == w.member && x.index > run.rolls[i].index;
                    own(i) && (run.went.iter().find(next)).is_some_and(|x| x.index == w.index)
                }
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
        let (on_the_way, made) = its.into_iter().partition(|i| last.values().any(|l| l == i));
        costs.push(Cost {
            index: w.index,
            member: &w.member,
            how: w.how,
            copies: copies.len(),
            in_flight,
            or_another_s,
            on_the_way,
            made,
            others,
        });
    }
    costs
}

/// The cost as the report's line: each rollout by its item, its step's line if it has one, and the
/// line of the step that ran the item again and was counted, if one was.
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
    let in_flight: Vec<Value> = (cost.in_flight.iter())
        .map(|&item| {
            json!({
                "item": item,
                "counted_of_line": again(item),
                "or_another_s": cost.or_another_s.contains(&item),
            })
        })
        .collect();
    json!({ "went": {
        "line": line(cost.index),
        "member": cost.member,
        "how": match cost.how {
            How::Left => "left",
            How::TakenBack => "taken back",
            How::CameBack => "came back",
            How::JoinedAgain => "joined again",
        },
        "ran_at_a_time": cost.copies,
        "in_flight": in_flight,
        "result_on_its_way": steps(&cost.on_the_way),
        "made_before": steps(&cost.made),
        "of_the_others": steps(&cost.others),
    }})
}
