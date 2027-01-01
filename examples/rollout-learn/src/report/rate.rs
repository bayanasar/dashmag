//! The rollouts' throughput over a run, against what the pool's devices make alone, and where
//! the rest went.
//!
//! The run's time is from the first rollout step's beginning to the last taken one's line. A
//! device's share of it is the time it was in the pool, as the ledger's joins and leaves have it,
//! and that share is parted, each second in one part and once however many copies ran in it:
//!
//! - `useful`: a rollout that was taken was being worked.
//! - `again`: only a rollout that was not taken was running: one too old, or run a second time.
//! - `behind`: every rollout running stood waiting for the device, behind another unit's work: the
//!   learner's, on the learner's device.
//! - `nothing_ran`: no device of the pool ran anything, the learner's step included.
//! - `idle`: the rest: the device had no rollout to run while others worked. Of it, `idle_learning`
//!   is the time the learner stepped: the results waiting and the rollouts out are held to K.
//!
//! The last part of the difference is no time: `slower`, the tokens the device would have made in
//! its useful seconds alone, less those it made, below 0 where it was faster.

use std::collections::BTreeMap;

use mag_by::DeviceId;
use serde_json::{Value, json};

use super::run::name;

/// The least share of the devices' standalone throughput M-2 asks of the pool's: 90% until its
/// runs, which made 81.4% and 81.0%, and 81% by the decision on them of 2027-01-01 (PROGRESS,
/// Decisions).
pub const LEAST: f64 = 0.81;

/// Seconds nothing ran anywhere that have a line of their own.
const STALL: f64 = 1.0;

/// A step, for the throughput: a rollout's, or the learner's.
pub struct Work<'a> {
    pub index: usize,
    pub device: &'a DeviceId,
    pub began: f64,
    pub at: f64,
    /// The seconds at its beginning in which it waited for its device, as far as is known.
    pub waited: f64,
    pub kind: Kind,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Taken { tokens: u64 },
    Stale,
    Again,
    Learner,
}

/// Seconds, in order, none overlapping another.
type Spans = Vec<(f64, f64)>;

fn union(spans: impl IntoIterator<Item = (f64, f64)>) -> Spans {
    let mut spans: Spans = spans.into_iter().filter(|s| s.0 < s.1).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Spans = Vec::new();
    for s in spans {
        match out.last_mut() {
            Some(last) if s.0 <= last.1 => last.1 = last.1.max(s.1),
            _ => out.push(s),
        }
    }
    out
}

fn size(spans: &Spans) -> f64 {
    spans.iter().map(|s| s.1 - s.0).sum()
}

fn meet(a: &Spans, b: &Spans) -> Spans {
    let both = |x: &(f64, f64)| {
        let x = *x;
        (b.iter()).map(move |y| (x.0.max(y.0), x.1.min(y.1)))
    };
    union(a.iter().flat_map(both))
}

fn less(a: &Spans, b: &Spans) -> Spans {
    let mut out = Vec::new();
    for &(mut from, to) in a {
        for &(s, e) in b {
            if e <= from || s >= to {
                continue;
            }
            if s > from {
                out.push((from, s));
            }
            from = from.max(e);
        }
        if from < to {
            out.push((from, to));
        }
    }
    out
}

/// Seconds, or tokens, by where they went.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Parts {
    pub again: f64,
    pub behind: f64,
    pub nothing_ran: f64,
    pub idle: f64,
    pub idle_learning: f64,
    pub slower: f64,
}

impl Parts {
    /// Each part of the difference, with its words, the largest first.
    fn words(&self) -> Vec<(f64, &'static str)> {
        let mut parts = vec![
            (self.behind, "waiting behind another unit on the device"),
            (self.again, "running rollouts not taken"),
            (self.idle, "idle with no rollout to run"),
            (self.nothing_ran, "while nothing ran anywhere"),
            (self.slower, "slower than alone while working"),
        ];
        parts.sort_by(|a, b| b.0.total_cmp(&a.0));
        parts
    }
}

/// What [`rate`] made of a run.
pub struct Rate {
    pub lines: Vec<Value>,
    /// The devices in the pool that no standalone figure was given for.
    pub without: Vec<String>,
    /// The pool's tokens over what its devices make alone in the time each was in it, and the
    /// rest's parts of the same, where every device has its figure.
    pub share: Option<(f64, Parts)>,
}

impl Rate {
    /// Why the share is less than 1, in words.
    pub fn why(&self) -> String {
        let Some((share, parts)) = &self.share else {
            return String::new();
        };
        let rest: Vec<String> = (parts.words().iter())
            .map(|(part, what)| format!("{:.1}% {what}", 100.0 * part))
            .collect();
        format!(
            "the pool made {:.2}% of the tokens its devices make alone in the time each was in it, \
             and M-2 asks {:.0}%; the rest: {}",
            100.0 * share,
            100.0 * LEAST,
            rest.join(", ")
        )
    }
}

/// The throughput of the steps `work`, of devices in the pool in the seconds `present`, against the
/// tokens a second each makes alone, `alone`, by its name. `None` with no rollout taken.
pub fn rate(
    work: &[Work<'_>],
    present: &BTreeMap<DeviceId, Vec<(f64, f64)>>,
    alone: &BTreeMap<String, f64>,
) -> Option<Rate> {
    let rolls = || work.iter().filter(|w| w.kind != Kind::Learner);
    let taken = || (rolls()).filter(|w| matches!(w.kind, Kind::Taken { .. }));
    let first = rolls().map(|w| w.began).min_by(f64::total_cmp)?;
    let last = taken().map(|w| w.at).max_by(f64::total_cmp)?;
    let window = vec![(first, last)];
    let span = last - first;
    let ran = union(work.iter().map(|w| (w.began, w.at)));
    let nothing = less(&window, &ran);
    let learning = union(
        (work.iter().filter(|w| w.kind == Kind::Learner)).map(|w| (w.began + w.waited, w.at)),
    );
    let mut lines = Vec::new();
    let mut without = Vec::new();
    let (mut tokens, mut rollouts, mut need, mut useful) = (0u64, 0usize, 0f64, 0f64);
    let mut rest = Parts::default();
    for (device, spans) in present {
        let here = meet(&union(spans.iter().copied()), &window);
        if here.is_empty() {
            continue;
        }
        let of = |kind: &dyn Fn(Kind) -> bool| -> Vec<&Work<'_>> {
            (rolls())
                .filter(|w| w.device == device && kind(w.kind))
                .collect()
        };
        let its = of(&|_| true);
        let kept = of(&|k| matches!(k, Kind::Taken { .. }));
        let stale = of(&|k| k == Kind::Stale).len();
        let made: u64 = (kept.iter())
            .map(|w| match w.kind {
                Kind::Taken { tokens } => tokens,
                _ => 0,
            })
            .sum();
        let working = meet(
            &union(kept.iter().map(|w| (w.began + w.waited, w.at))),
            &here,
        );
        let left = less(&here, &working);
        let not_taken = its.iter().filter(|w| !matches!(w.kind, Kind::Taken { .. }));
        let again = meet(&union(not_taken.map(|w| (w.began, w.at))), &left);
        let left = less(&left, &again);
        let behind = meet(&union(kept.iter().map(|w| (w.began, w.at))), &left);
        let left = less(&left, &behind);
        let nothing_ran = meet(&nothing, &left);
        let idle = less(&left, &nothing_ran);
        let seconds = Parts {
            again: size(&again),
            behind: size(&behind),
            nothing_ran: size(&nothing_ran),
            idle: size(&idle),
            idle_learning: size(&meet(&idle, &learning)),
            slower: 0.0,
        };
        let (here, busy) = (size(&here), size(&working));
        let device = name(device);
        let figure = alone.get(&device).copied();
        lines.push(json!({ "throughput": {
            "device": device,
            "rollouts": kept.len(),
            "tokens": made,
            "seconds": busy,
            "tokens_per_second": per(made as f64, busy),
            "span": here,
            "tokens_per_second_over_the_span": per(made as f64, here),
            "standalone": figure,
            "share": figure.and_then(|f| per(made as f64, f * here)),
            "steps": its.len(),
            "stale": stale,
            "seconds_not_useful": {
                "again": seconds.again,
                "behind": seconds.behind,
                "nothing_ran": seconds.nothing_ran,
                "idle": seconds.idle,
                "idle_while_the_learner_stepped": seconds.idle_learning,
            },
        }}));
        tokens += made;
        rollouts += kept.len();
        useful += busy;
        let Some(figure) = figure else {
            without.push(device);
            continue;
        };
        need += figure * here;
        rest.again += figure * seconds.again;
        rest.behind += figure * seconds.behind;
        rest.nothing_ran += figure * seconds.nothing_ran;
        rest.idle += figure * seconds.idle;
        rest.idle_learning += figure * seconds.idle_learning;
        rest.slower += figure * busy - made as f64;
    }
    let share = (without.is_empty() && need > 0.0).then(|| {
        let of = |part: f64| part / need;
        let parts = Parts {
            again: of(rest.again),
            behind: of(rest.behind),
            nothing_ran: of(rest.nothing_ran),
            idle: of(rest.idle),
            idle_learning: of(rest.idle_learning),
            slower: of(rest.slower),
        };
        (tokens as f64 / need, parts)
    });
    lines.push(json!({ "throughput": {
        "device": "total",
        "rollouts": rollouts,
        "tokens": tokens,
        "seconds": useful,
        "tokens_per_second": per(tokens as f64, useful),
        "span": span,
        "tokens_per_second_over_the_span": per(tokens as f64, span),
        "standalone": share.map(|_| need / span),
        "share": share.map(|s| s.0),
        "share_not_made": share.map(|(_, p)| json!({
            "again": p.again,
            "behind": p.behind,
            "nothing_ran": p.nothing_ran,
            "idle": p.idle,
            "idle_while_the_learner_stepped": p.idle_learning,
            "slower": p.slower,
        })),
        "nothing_ran_seconds": size(&nothing),
    }}));
    for &(from, to) in nothing.iter().filter(|s| s.1 - s.0 >= STALL) {
        let next = (work.iter().filter(|w| w.began >= to))
            .min_by(|a, b| a.began.total_cmp(&b.began))
            .map(|w| w.index);
        lines.push(json!({ "nothing_ran": {
            "from": from - first,
            "seconds": to - from,
            "until_the_step_of_line": next.map(super::run::line),
        }}));
    }
    Some(Rate {
        lines,
        without,
        share,
    })
}

/// `a` over `b`, if `b` is any.
fn per(a: f64, b: f64) -> Option<f64> {
    (b > 0.0).then(|| a / b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_join_meet_and_part() {
        let a = union([(3.0, 4.0), (0.0, 1.0), (0.5, 2.0), (2.0, 2.0)]);
        assert_eq!(a, [(0.0, 2.0), (3.0, 4.0)]);
        assert_eq!(size(&a), 3.0);
        let b = vec![(1.5, 3.5)];
        assert_eq!(meet(&a, &b), [(1.5, 2.0), (3.0, 3.5)]);
        assert_eq!(less(&a, &b), [(0.0, 1.5), (3.5, 4.0)]);
        assert_eq!(less(&b, &a), [(2.0, 3.0)]);
        assert_eq!(less(&a, &Vec::new()), a);
    }

    fn device(member: &str) -> DeviceId {
        DeviceId {
            member: member.into(),
            index: 0,
        }
    }

    /// Ten seconds of a card that learns and rolls out and of one that rolls out alone: each
    /// second goes to one part, one that two copies ran in is counted once, and the parts and
    /// the share together are all the devices make alone.
    #[test]
    fn each_second_goes_to_one_part() {
        let (card, other) = (device("card"), device("other"));
        let step = |index, device, began, at, waited, kind| Work {
            index,
            device,
            began,
            at,
            waited,
            kind,
        };
        let taken = |tokens| Kind::Taken { tokens };
        let work = [
            step(0, &card, 0.0, 4.0, 0.0, taken(400)),
            // Behind the learner for 2 of its 5 seconds.
            step(1, &card, 4.0, 6.0, 0.0, Kind::Learner),
            step(2, &card, 4.0, 9.0, 2.0, taken(270)),
            // Two copies at once, of 3 seconds each in 4; then one thrown away; then nothing to
            // run while the card works; and from 9 to 9.5 nothing runs anywhere.
            step(3, &other, 0.0, 3.0, 0.0, taken(100)),
            step(4, &other, 1.0, 4.0, 0.0, taken(100)),
            step(5, &other, 4.0, 6.0, 0.0, Kind::Stale),
            step(6, &other, 9.5, 10.0, 0.0, taken(25)),
        ];
        let present = BTreeMap::from([
            (card.clone(), vec![(-5.0, f64::INFINITY)]),
            (other.clone(), vec![(-5.0, f64::INFINITY)]),
        ]);
        let alone = BTreeMap::from([("card/0".into(), 100.0), ("other/0".into(), 50.0)]);
        let made = rate(&work, &present, &alone).unwrap();
        let (share, parts) = made.share.unwrap();
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} for {b}");
        // The card alone makes 1000 in the ten seconds, the other 500.
        near(share, 895.0 / 1500.0);
        near(parts.behind, 200.0 / 1500.0);
        near(parts.again, 100.0 / 1500.0);
        near(parts.nothing_ran, (50.0 + 25.0) / 1500.0);
        near(parts.idle, (50.0 + 150.0) / 1500.0);
        near(parts.idle_learning, 0.0);
        near(parts.slower, (700.0 - 670.0) / 1500.0);
        near(
            share + parts.behind + parts.again + parts.nothing_ran + parts.idle + parts.slower,
            1.0,
        );
        // A device that left at 5 owes nothing after; one with no figure leaves no share.
        let gone = BTreeMap::from([
            (card.clone(), vec![(-5.0, f64::INFINITY)]),
            (other.clone(), vec![(-5.0, 5.0)]),
        ]);
        let made = rate(&work[..5], &gone, &alone).unwrap();
        near(made.share.unwrap().0, 870.0 / (900.0 + 250.0));
        let one = BTreeMap::from([("card/0".into(), 100.0)]);
        let made = rate(&work, &present, &one).unwrap();
        assert!(made.share.is_none());
        assert_eq!(made.without, ["other/0"]);
    }

    /// Where nothing ran for two seconds, the step that ended it is the one that began first, and
    /// not the one that ended first.
    #[test]
    fn what_ended_a_time_nothing_ran_in_is_the_step_that_began_first() {
        let (card, other) = (device("card"), device("other"));
        let step = |index, device, began, at| Work {
            index,
            device,
            began,
            at,
            waited: 0.0,
            kind: Kind::Taken { tokens: 10 },
        };
        let work = [
            step(0, &card, 0.0, 1.0),
            step(1, &other, 3.5, 4.0),
            step(2, &card, 3.0, 5.0),
        ];
        let present = [&card, &other].map(|d| (d.clone(), vec![(0.0, f64::INFINITY)]));
        let made = rate(&work, &present.into(), &BTreeMap::new()).unwrap();
        let nothing = made
            .lines
            .iter()
            .find_map(|l| l.get("nothing_ran"))
            .unwrap();
        assert_eq!(
            nothing["until_the_step_of_line"],
            super::super::run::line(2)
        );
    }
}
