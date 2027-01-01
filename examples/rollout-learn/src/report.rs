//! What M-2's acceptance reads of a finished run of the loop: its ledger, read through mag-by's
//! reader, and its results as the door writes them out (`door result JOB DIR`, one file
//! `PART-ITEM.safetensors` a result: the rollouts', each a row of `pool::Rolled`, and the
//! learner's, each a row of `pool::Learned`).
//!
//! Only the last submission of the job is read. A file is read only if its bytes' hash is the one
//! the ledger counts the result by. The report judges the run whole, and each of M-2's five
//! conditions, as it holds, does not hold, or is not judged, with its reason:
//!
//! 0. **The run whole**: the job is done; every learner's step the items make is there, in turn,
//!    once, began under its version, took K items (the last the rest) and wrote the next version;
//!    every item has one result of each part and was taken once; the loss of a step that learned
//!    is a number.
//! 1. **Versions, seeds and staleness**: every rollout's step, also one not taken, says the seed
//!    that is its item's and a version written before it; none was taken older than the edge's
//!    `stale`, nor by a step before its version; none within `stale` was thrown away; each
//!    learner's batch was made after the version its step began under was written, so that it was
//!    judged by that one; and the rows of an item say the seed and version its step does.
//! 2. **Each version once**: no member was given a version twice in one membership, and none ran
//!    under one it did not have: one it was given before, or, on the coordinator's own member, any,
//!    each being kept there as it is written. A member that left and joined again may be given one
//!    again, which its line says. Version 0 is the submitted blob: it goes with the job's weights,
//!    and the ledger has no line of its giving.
//! 3. **The gaps**: the learner's row of every rollout taken is the result the ledger counts, has a
//!    gap for each token the rollout sampled, each a number, worked under the rollout's version;
//!    and the gaps of each pair of a rollout's device and the learner's are at most [`GAP_MEAN`] in
//!    the mean and [`GAP_P99`] at the 99th percentile. Not judged where the ledger ends without the
//!    learner's result of one.
//! 4. **Throughput**: the rollouts taken made at least 81% of the tokens the pool's devices make
//!    alone in the time each was in the pool ([`rate::LEAST`]). Not judged without a standalone
//!    figure of every device. Below it, M-2 takes a gap whose mechanism is named: the report says
//!    where the rest went, and whether that names it is the reader's to judge.
//! 5. **A member's leaving**: it lost at most the rollout each of its copies was running and the
//!    result on its way, no other member's rollout ran again for it or for its coming back, and
//!    each item was counted once ([`leaves`], which also says what the ledger cannot show). A
//!    rollout whose item another copy ran again, but where an idle copy may as well have taken it
//!    over with none free, is not said to be lost ([`Run::fates`](run::Run::fates)). Not judged
//!    where none left with a rollout that was surely in flight; nor, unless its lines alone show
//!    the condition broken, where the ledger does not replay, so that it is not known where the
//!    copies were ([`places`]).
//!
//! One JSON line a finding, on standard output, each an object of one key, its kind; a `line` in
//! it is a line of the ledger's file:
//!
//! - `rollout`, each item taken: its step's line, version, seed, device, copy and arrangement, the
//!   learner's step that took it and its staleness there, below 0 where the version is a later one;
//!   `over`, whether it is over the bound; `agrees`, whether both rows say the same of it.
//! - `again`, each item whose rollout ran more than once: each of its steps, in the ledger's order,
//!   with its device, copy, arrangement and version, and what became of it.
//! - `weights_given`, each member, membership and version: how many times the coordinator gave the
//!   member every byte of it, `over`, whether more than once, and `before`, whether it was given it
//!   in an earlier membership.
//! - `gaps`, each pair of a rollout's device and the learner's: the count of tokens, the mean, p50,
//!   p90, p99 and the largest of `|rollout's log-probability - learner's|`, the learner's under the
//!   rollout's version, the count that are not numbers, the share of tokens the learner clipped,
//!   and the mean by staleness. `baseline` is the pair of one device with itself: what the two
//!   ways of computing differ by there, before any other device's arithmetic.
//! - `throughput`, each device in the pool and `total`, and `nothing_ran`, each second or more in
//!   which no device ran anything: see [`rate`].
//! - `stale`, each device that rolled out: its steps, and those whose results were too old; and,
//!   as `device_rule`, what the pool's device rule last weighed of it, by settled figures: an
//!   item's seconds T, its version's lag F, the learner's step L and the version period P, and the
//!   share of its bound they take, (T + F + L) / (s × P), or beside the learner (T + F) / (s × (P −
//!   L)), with the largest share it had. It is `null` where no figure of the device settled, or
//!   from the line on where the ledger does not replay ([`places`]). Results do come too old near a
//!   share of 1, as the rule compares means: `mag-mortar`'s doc says how many to expect.
//! - `went`, each member that left, was taken back or came back while the job ran: see [`leaves`].
//! - `learner`, each step of the learner: its device, the items it took, its seconds, those it
//!   waited for its device and worked, its loss, or none where no group had an advantage, its
//!   share of tokens clipped and its reward, and its seconds and groups scored under older
//!   versions.
//! - `broken`, each thing that breaks a condition: the condition, the ledger's line, and why. A
//!   thing that is missing is broken at the line that ended the job.
//! - `summary`: the counts, and `run` and each of the `conditions` with `holds`, `true`, `false`
//!   or `"not judged"`, and the first line that breaks it or why it is not judged; `holds`, whether
//!   none is broken.
//!
//! A short table of the same follows on standard error.

mod files;
mod leaves;
mod places;
mod rate;
mod run;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::path::Path;

use mag_by::DeviceId;
use serde_json::{Value, json};

use crate::pool::{Learned, Under};
use files::Rolled;
use rate::{Kind, Work};
use run::{Fate, Roll, Run, Step, line, name};

/// What a report is asked of: a job, or the last of a loop, and the standalone throughput of
/// devices, in tokens a second by the device's name.
#[derive(Clone, Debug, Default)]
pub struct Asked {
    pub job: Option<String>,
    pub standalone: BTreeMap<String, f64>,
}

impl Asked {
    /// As the command's flags say: `--job JOB`, and `--standalone DEVICE=TOKENS_PER_SECOND`, one a
    /// device.
    pub fn from_flags(flags: &[String]) -> Result<Asked, String> {
        let mut asked = Asked::default();
        let mut flags = flags.iter();
        while let Some(flag) = flags.next() {
            let value = flags
                .next()
                .ok_or_else(|| format!("{flag} wants a value"))?;
            match flag.as_str() {
                "--job" => asked.job = Some(value.clone()),
                "--standalone" => {
                    let wants = || format!("{flag} {value}: not DEVICE=TOKENS_PER_SECOND");
                    let (device, figure) = value.split_once('=').ok_or_else(wants)?;
                    let figure: f64 = figure.parse().map_err(|_| wants())?;
                    if !figure.is_finite() || figure <= 0.0 {
                        return Err(format!("{flag} {value}: a throughput is above 0"));
                    }
                    if asked.standalone.insert(device.into(), figure).is_some() {
                        return Err(format!("{flag} {value}: {device} has its figure already"));
                    }
                }
                _ => return Err(format!("{flag}: not a flag of `report`")),
            }
        }
        Ok(asked)
    }
}

/// What is judged: the run whole, and M-2's five conditions by their numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Check {
    Whole,
    Versions,
    Given,
    Gaps,
    Throughput,
    Leaving,
}

const CHECKS: [Check; 6] = [
    Check::Whole,
    Check::Versions,
    Check::Given,
    Check::Gaps,
    Check::Throughput,
    Check::Leaving,
];

impl Check {
    fn words(self) -> &'static str {
        match self {
            Check::Whole => "the run whole",
            Check::Versions => "versions, seeds and staleness",
            Check::Given => "each version given once a membership",
            Check::Gaps => "the gaps a device pair",
            Check::Throughput => "throughput against standalone",
            Check::Leaving => "a leaving loses its own in flight alone",
        }
    }
}

/// What breaks each check, by the entry that does, and why a check is not judged.
#[derive(Default)]
struct Judged {
    broken: BTreeMap<Check, Vec<(usize, String)>>,
    not_judged: BTreeMap<Check, String>,
}

impl Judged {
    fn breaks(&mut self, check: Check, index: usize, why: impl Into<String>) {
        (self.broken.entry(check).or_default()).push((index, why.into()));
    }

    fn not_judged(&mut self, check: Check, why: impl Into<String>) {
        self.not_judged.insert(check, why.into());
    }

    /// The check's verdict, with the first line that breaks it or why there is none.
    fn verdict(&self, check: Check) -> Value {
        if let Some(broken) = self.broken.get(&check) {
            let (index, why) = (broken.iter().min_by_key(|b| b.0)).expect("a break");
            return json!({
                "holds": false,
                "what": check.words(),
                "broken": broken.len(),
                "line": line(*index),
                "why": why,
            });
        }
        match self.not_judged.get(&check) {
            Some(why) => json!({
                "holds": "not judged",
                "what": check.words(),
                "why": why,
            }),
            None => json!({ "holds": true, "what": check.words() }),
        }
    }
}

/// A rollout taken: its step, the learner's that took it, the entry that counted it, and how many
/// versions older than the learner's its own was.
struct Taken<'a> {
    item: u64,
    roll: &'a Roll,
    by: &'a Step,
    counted: usize,
    age: i64,
    rolled: Option<&'a Rolled>,
    learned: Option<&'a Learned>,
}

/// The `p` quantile of `sorted`, by nearest rank; 0 of none.
fn quantile(sorted: &[f32], p: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (p * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// A figure as JSON: a number, or its word (`"NaN"`, `"inf"`), which JSON has no number for.
fn number(v: f64) -> Value {
    match v.is_finite() {
        true => json!(v),
        false => json!(format!("{v}")),
    }
}

/// The most the mean of a device pair's gaps may be in a run, and [`GAP_P99`] their 99th
/// percentile: the decision of 2027-01-01 (PROGRESS, Decisions) on M-2's first runs, whose
/// largest, of eight pairs in three runs, were 0.0096 and 0.130.
pub const GAP_MEAN: f64 = 0.015;
/// See [`GAP_MEAN`].
pub const GAP_P99: f32 = 0.20;

fn mean(gaps: &[f32]) -> f64 {
    gaps.iter().map(|&g| g as f64).sum::<f64>() / gaps.len().max(1) as f64
}

/// The report of the run in the ledger `ledger`, its results in `results`: its lines, and
/// whether nothing that was judged is broken.
pub fn report(ledger: &Path, results: &Path, asked: &Asked) -> Result<(Vec<Value>, bool), String> {
    let text = std::fs::read_to_string(ledger).map_err(|e| format!("{ledger:?}: {e}"))?;
    let read = mag_by::Ledger::from_lines(&text).map_err(|e| format!("{ledger:?}: {e}"))?;
    judge(
        &Run::of(&read.ledger, asked.job.as_deref())?,
        results,
        asked,
    )
}

/// The report of the run `run`: [`report`].
fn judge(run: &Run<'_>, results: &Path, asked: &Asked) -> Result<(Vec<Value>, bool), String> {
    for device in asked.standalone.keys() {
        if !run.present.keys().any(|d| name(d) == *device) {
            let devices: Vec<String> = run.present.keys().map(name).collect();
            return Err(format!(
                "--standalone {device}: the pool's devices are {}",
                devices.join(", ")
            ));
        }
    }
    let hashes = |of: &BTreeMap<u64, Vec<run::Counted>>| -> BTreeMap<u64, String> {
        (of.iter().map(|(&i, r)| (i, r[0].hash.clone()))).collect()
    };
    let rolled = files::rows(results, run.source, &hashes(&run.rolled), Rolled::from_row);
    let learned = files::rows(
        results,
        run.learner,
        &hashes(&run.learned),
        Learned::from_row,
    );
    let fates = run.fates(|item| {
        let row = rolled.get(&item)?.as_ref().ok()?;
        Some(row.version)
    });
    let mut judged = Judged::default();
    let mut out = Vec::new();
    let taken = taken(run, &fates, &rolled, &learned, &mut judged);
    whole(run, &learned, &mut judged);
    versions(run, &fates, &taken, &mut judged, &mut out);
    given(run, &mut judged, &mut out);
    gaps(run, &taken, &rolled, &learned, &mut judged, &mut out);
    throughput(run, &fates, &taken, asked, &mut judged, &mut out);
    leaving(run, &fates, &mut judged, &mut out);
    learner(run, &learned, &mut out);
    if run.rolls.is_empty() {
        for check in &CHECKS[1..] {
            judged.not_judged(*check, "no rollout has a step in the ledger");
        }
    }
    for (check, broken) in &judged.broken {
        for (index, why) in broken {
            out.push(json!({ "broken": {
                "condition": *check as usize, "line": line(*index), "why": why,
            }}));
        }
    }
    let holds = judged.broken.is_empty();
    let conditions: serde_json::Map<String, Value> = (CHECKS[1..].iter())
        .map(|&c| ((c as usize).to_string(), judged.verdict(c)))
        .collect();
    let ran_again = (out.iter().filter(|l| l.get("again").is_some())).count();
    out.push(json!({ "summary": {
        "job": run.job(),
        "submitted_line": line(run.submitted),
        "done": run.is_done(),
        "items": run.items,
        "taken": taken.len(),
        "learner_steps": run.steps.len(),
        "learner_steps_asked": run.asked(),
        "stale": run.stale,
        "rollouts_of_version_0": run.rolls.iter().filter(|r| r.version == 0).count(),
        "run_again": ran_again,
        "written_stale": run.thrown.len(),
        "went": run.went.iter().filter(|w| w.how.is_going()).count(),
        "came_back": run.went.iter().filter(|w| !w.how.is_going()).count(),
        "run": judged.verdict(Check::Whole),
        "conditions": conditions,
        "holds": holds,
    }}));
    Ok((out, holds))
}

/// The rollouts taken, each with its step, its taker and its rows: every item counted and taken
/// whose result has a step.
fn taken<'a>(
    run: &'a Run<'_>,
    fates: &[Fate],
    rolled: &'a BTreeMap<u64, files::Row<Rolled>>,
    learned: &'a BTreeMap<u64, files::Row<Learned>>,
    judged: &mut Judged,
) -> Vec<Taken<'a>> {
    let takers = run.takers();
    let counted: BTreeMap<u64, &Roll> = (run.rolls.iter().zip(fates))
        .filter(|(_, f)| matches!(f, Fate::Counted(_)))
        .map(|(r, _)| (r.item, r))
        .collect();
    let mut taken = Vec::new();
    for (&item, results) in &run.rolled {
        let result = &results[0];
        let Some(&roll) = counted.get(&item) else {
            judged.breaks(
                Check::Versions,
                result.index,
                format!(
                    "item {item}'s result is {}'s, and no step of it there comes before: its \
                     version and seed are not in the ledger",
                    result.member
                ),
            );
            continue;
        };
        let Some(&by) = takers.get(&item) else {
            continue;
        };
        taken.push(Taken {
            item,
            roll,
            by,
            counted: result.index,
            age: by.number as i64 - roll.version as i64,
            rolled: rolled.get(&item).and_then(|r| r.as_ref().ok()),
            learned: learned.get(&item).and_then(|r| r.as_ref().ok()),
        });
    }
    taken
}

/// The run whole: see the module's 0.
fn whole(run: &Run<'_>, learned: &BTreeMap<u64, files::Row<Learned>>, judged: &mut Judged) {
    let end = run.end();
    match &run.ended {
        Some((_, None)) => {}
        Some((index, Some(why))) => judged.breaks(Check::Whole, *index, format!("not done: {why}")),
        None => judged.breaks(Check::Whole, end, "not done: the ledger ends here"),
    }
    let asked = run.asked();
    let mut steps: BTreeMap<u64, Vec<&Step>> = BTreeMap::new();
    for s in &run.steps {
        steps.entry(s.number).or_default().push(s);
    }
    let missing: Vec<u64> = (0..asked).filter(|n| !steps.contains_key(n)).collect();
    if let Some(first) = missing.first() {
        judged.breaks(
            Check::Whole,
            end,
            format!(
                "{} of the {asked} learner's steps its {} items make have no line, the first \
                 step {first}",
                missing.len(),
                run.items
            ),
        );
    }
    let mut last = None;
    for s in &run.steps {
        let n = s.number;
        if last.is_some_and(|l| n <= l) || n >= asked {
            let after = last.map_or("none".into(), |l: u64| format!("step {l}"));
            judged.breaks(
                Check::Whole,
                s.index,
                format!("the learner's step {n} comes after {after}, of {asked} in turn"),
            );
        }
        last = last.max(Some(n));
        let takes = run.take.min(run.items.saturating_sub(n * run.take));
        if s.took.len() as u64 != takes {
            judged.breaks(
                Check::Whole,
                s.index,
                format!(
                    "the learner's step {n} names {} items it took, of {takes}",
                    s.took.len()
                ),
            );
        }
        // Where a step learned, its loss and its groups' are numbers: any other diverged.
        let mut losses = (s.took.iter())
            .filter_map(|i| learned.get(i)?.as_ref().ok())
            .filter(|r| r.learned)
            .flat_map(|r| [Some(r.step_loss), r.group_learned.then_some(r.loss)])
            .flatten();
        if let Some(odd) = losses.find(|l| !l.is_finite()) {
            judged.breaks(
                Check::Whole,
                s.index,
                format!("the learner's step {n} has a loss of {odd}"),
            );
        }
        match run.versions.get(&(n + 1)).map(|w| w.as_slice()) {
            Some([_]) => {}
            Some([_, second, ..]) => judged.breaks(
                Check::Whole,
                *second,
                format!("version {} is written a second time", n + 1),
            ),
            _ => judged.breaks(
                Check::Whole,
                s.index,
                format!("the learner's step {n} wrote no version {}", n + 1),
            ),
        }
    }
    let mut takes: BTreeMap<u64, usize> = BTreeMap::new();
    for item in run.steps.iter().flat_map(|s| &s.took) {
        *takes.entry(*item).or_default() += 1;
    }
    let went = !run.went.is_empty();
    let highest = run.rolled.keys().chain(run.learned.keys()).max();
    for item in 0..run.items.max(highest.map_or(0, |h| h + 1)) {
        let of = [&run.rolled, &run.learned].map(|r| r.get(&item).map_or(&[][..], |r| r));
        let n = of.map(<[_]>::len);
        let t = takes.get(&item).copied().unwrap_or(0);
        if n == [1, 1] && t == 1 && item < run.items {
            continue;
        }
        let second = of.iter().filter_map(|r| r.get(1)).map(|r| r.index).min();
        let why = format!(
            "item {item} of the {} has {} results of `{}` and {} of `{}`, and was taken {t} times: \
             each is once",
            run.items, n[0], run.source, n[1], run.learner
        );
        judged.breaks(Check::Whole, second.unwrap_or(end), why.clone());
        // Counted twice, or lost for good in a run with a going that says it is done.
        if second.is_some() || (went && run.is_done()) {
            judged.breaks(Check::Leaving, second.unwrap_or(end), why);
        }
    }
}

/// Condition 1, and the lines `rollout` and `again`.
fn versions(
    run: &Run<'_>,
    fates: &[Fate],
    taken: &[Taken<'_>],
    judged: &mut Judged,
    out: &mut Vec<Value>,
) {
    let check = Check::Versions;
    for r in &run.rolls {
        let seed = run.seed(r.item);
        if seed.is_none() || r.seed != seed {
            let why = format!(
                "item {}'s step says {}, and the job gives the item {}",
                r.item,
                said(r.seed),
                said(seed)
            );
            judged.breaks(check, r.index, why);
        }
        if !run.written(r.version, r.index) {
            let why = format!(
                "item {} ran under version {}, which no line before it writes",
                r.item, r.version
            );
            judged.breaks(check, r.index, why);
        }
    }
    let bound = run.stale.unwrap_or(u64::MAX);
    for t in &run.thrown {
        if t.current.saturating_sub(t.version) <= bound {
            let why = format!(
                "item {}'s result of version {} was thrown away as too old at version {}, within \
                 {bound}",
                t.item, t.version, t.current
            );
            judged.breaks(check, t.index, why);
        }
        if !fates.contains(&Fate::Stale(t.index)) {
            let why = format!(
                "item {}'s result of version {} was thrown away, and no step of it ran under that",
                t.item, t.version
            );
            judged.breaks(check, t.index, why);
        }
    }
    for s in &run.steps {
        let n = s.number;
        if s.version != n {
            let why = format!("the learner's step {n} began under version {}", s.version);
            judged.breaks(check, s.index, why);
        }
        let Some(&written) = run.versions.get(&n).and_then(|w| w.first()) else {
            continue;
        };
        let counted = (s.took.iter())
            .filter_map(|i| run.rolled.get(i)?.first())
            .map(|r| r.index)
            .min();
        if let Some(counted) = counted.filter(|&c| c < written) {
            let why = format!(
                "the batch of the learner's step {n} was made here, before line {} wrote the \
                 version {n} it began under: its rollouts were judged by an older one",
                line(written)
            );
            judged.breaks(check, counted, why);
        }
    }
    for t in taken {
        let (item, r, by) = (t.item, t.roll, t.by);
        let over = t.age > 0 && t.age as u64 > bound;
        if over {
            let why = format!(
                "item {item} ran under version {}, {} older than the {} of the step that took it, \
                 over {bound}",
                r.version, t.age, by.number
            );
            judged.breaks(check, r.index, why);
        }
        if t.age < 0 {
            let why = format!(
                "item {item} ran under version {}, and the learner's step {} took it, before that \
                 version was made",
                r.version, by.number
            );
            judged.breaks(check, r.index, why);
        }
        // Each row says its version, its seed and, the learner's, its step.
        let rows = [
            t.rolled
                .map(|r| ("rollout's", r.version, r.seed, by.number)),
            t.learned.map(|r| ("learner's", r.version, r.seed, r.step)),
        ];
        let mut agrees = true;
        for (whose, version, seed, step) in rows.into_iter().flatten() {
            if (version, Some(seed), step) != (r.version, r.seed, by.number) {
                agrees = false;
                let why = format!(
                    "item {item}: the {whose} row says version {version}, seed {seed} and the \
                     learner's step {step}, the ledger version {}, {} and step {}",
                    r.version,
                    said(r.seed),
                    by.number
                );
                judged.breaks(check, r.index, why);
            }
        }
        if let (Some(a), Some(b)) = (t.rolled, t.learned)
            && a.problem != b.problem
        {
            agrees = false;
            let why = format!(
                "item {item}: the rollout's row is of problem {}, the learner's of {}",
                a.problem, b.problem
            );
            judged.breaks(check, r.index, why);
        }
        out.push(json!({ "rollout": {
            "item": item,
            "line": line(r.index),
            "version": r.version,
            "seed": r.seed,
            "seed_is_the_item_s": r.seed.is_some() && r.seed == run.seed(item),
            "device": name(&r.device),
            "copy": r.copy,
            "arrangement_line": line(r.arrangement),
            "learner_step": by.number,
            "staleness": t.age,
            "over": over,
            "agrees": agrees && t.rolled.is_some() && t.learned.is_some(),
        }}));
    }
    let mut of: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (i, r) in run.rolls.iter().enumerate() {
        of.entry(r.item).or_default().push(i);
    }
    for (item, its) in of.iter().filter(|(_, its)| its.len() > 1) {
        let steps: Vec<Value> = (its.iter())
            .map(|&i| {
                let r = &run.rolls[i];
                let became = match fates[i] {
                    Fate::Counted(by) => format!("counted at line {}", line(by)),
                    Fate::Stale(by) => format!("too old at line {}", line(by)),
                    Fate::Dropped(by) => {
                        format!("dropped at line {}: {}", line(by), run.what(by))
                    }
                    Fate::Beside => "another run of the item was counted".into(),
                    Fate::Unheard => "its result is not in the ledger".into(),
                };
                json!({
                    "line": line(r.index),
                    "device": name(&r.device),
                    "copy": r.copy,
                    "arrangement_line": line(r.arrangement),
                    "version": r.version,
                    "became": became,
                })
            })
            .collect();
        out.push(json!({ "again": { "item": item, "steps": steps } }));
    }
}

/// A seed in words.
fn said(seed: Option<u64>) -> String {
    match seed {
        Some(seed) => format!("the seed {seed}"),
        None => "no seed".into(),
    }
}

/// Condition 2, and the lines `weights_given`.
fn given(run: &Run<'_>, judged: &mut Judged, out: &mut Vec<Value>) {
    let mut gives: BTreeMap<(&str, usize, u64), Vec<usize>> = BTreeMap::new();
    for g in &run.given {
        (gives
            .entry((&g.member, g.membership, g.version))
            .or_default())
        .push(g.index);
        if !run.written(g.version, g.index) {
            let why = format!(
                "{} was given version {}, which no line before it writes",
                g.member, g.version
            );
            judged.breaks(Check::Given, g.index, why);
        }
    }
    for (&(member, membership, version), at) in &gives {
        for pair in at.windows(2) {
            let back = (run.went.iter())
                .find(|w| w.member == member && pair[0] < w.index && w.index < pair[1])
                .map(|w| format!(", having come back at line {}", line(w.index)));
            let why = format!(
                "{member} was given version {version} again in one membership, first at line {}{}",
                line(pair[0]),
                back.unwrap_or_default()
            );
            judged.breaks(Check::Given, pair[1], why);
        }
        let before = (gives.range((member, 0, 0)..(member, membership, 0)))
            .any(|((_, _, v), _)| *v == version);
        out.push(json!({ "weights_given": {
            "member": member,
            "membership": membership,
            "version": version,
            "count": at.len(),
            "over": at.len() > 1,
            "before": before,
        }}));
    }
    for r in run.rolls.iter().filter(|r| r.version > 0) {
        // The coordinator's own member is given none: each version is kept there as it is written,
        // and its copies read it where it is. A line says it had one only where it has a copy at
        // that time, and none is written as a copy is put there after.
        let its = run.coordinator == Some(r.device.member.as_str());
        let kept = its && run.written(r.version, r.index);
        let had = (run.given.iter())
            .any(|g| g.member == r.device.member && g.version == r.version && g.index < r.index);
        if !kept && !had {
            let why = format!(
                "{} ran item {} under version {}, which it had not been given",
                r.device.member, r.item, r.version
            );
            judged.breaks(Check::Given, r.index, why);
        }
    }
}

/// Condition 3, and the lines `gaps`.
fn gaps(
    run: &Run<'_>,
    taken: &[Taken<'_>],
    rolled: &BTreeMap<u64, files::Row<Rolled>>,
    learned: &BTreeMap<u64, files::Row<Learned>>,
    judged: &mut Judged,
    out: &mut Vec<Value>,
) {
    let check = Check::Gaps;
    let failed = (run
        .rolled
        .iter()
        .map(|(i, r)| (&r[0], rolled[i].as_ref().err())))
    .chain((run.learned.iter()).map(|(i, r)| (&r[0], learned[i].as_ref().err())));
    for (counted, why) in failed {
        if let Some(why) = why {
            judged.breaks(check, counted.index, why.clone());
        }
    }
    /// The gaps of one pair of devices, by staleness, and the tokens learned from and clipped.
    #[derive(Default)]
    struct Pair {
        by_age: BTreeMap<i64, Vec<f32>>,
        odd: usize,
        learned: f64,
        clipped: f64,
    }
    let mut pairs: BTreeMap<(String, String), Pair> = BTreeMap::new();
    for t in taken {
        let Some(row) = t.learned else { continue };
        let item = t.item;
        if let Some(sampled) = t.rolled.map(|r| r.tokens)
            && (row.gaps.len() as u64 != sampled || sampled == 0)
        {
            let why = format!(
                "item {item}: {} gaps, of the {sampled} tokens its rollout sampled",
                row.gaps.len()
            );
            judged.breaks(check, t.counted, why);
        }
        let odd = row.gaps.iter().filter(|g| !g.is_finite()).count();
        if odd > 0 {
            let why = format!(
                "item {item}: {odd} of its {} gaps are no number",
                row.gaps.len()
            );
            judged.breaks(check, t.counted, why);
        }
        // From the gradient's forward or a score under the version held, it is that version's.
        let under = match row.under {
            Under::Gradient | Under::Held => t.by.number,
            Under::Older => row.version,
        };
        if under != t.roll.version {
            let why = format!(
                "item {item}: its gaps were worked under version {under}, and it ran under {}",
                t.roll.version
            );
            judged.breaks(check, t.counted, why);
        }
        let pair = (pairs.entry((name(&t.roll.device), name(&t.by.device)))).or_default();
        pair.odd += odd;
        let gaps = row.gaps.iter().copied().filter(|g| g.is_finite());
        pair.by_age.entry(t.age).or_default().extend(gaps);
        if row.group_learned {
            pair.learned += row.tokens as f64;
            pair.clipped += row.tokens as f64 * row.clipped as f64;
        }
    }
    for ((rollout, on), pair) in &pairs {
        let mut all: Vec<f32> = pair.by_age.values().flatten().copied().collect();
        all.sort_by(f32::total_cmp);
        let by_staleness: BTreeMap<String, Value> = (pair.by_age.iter())
            .map(|(age, g)| {
                (
                    age.to_string(),
                    json!({ "count": g.len(), "mean": mean(g) }),
                )
            })
            .collect();
        let clipped = (pair.learned > 0.0).then(|| number(pair.clipped / pair.learned));
        let (mean_of, p99) = (mean(&all), quantile(&all, 0.99));
        if mean_of > GAP_MEAN || p99 > GAP_P99 {
            let why = format!(
                "the gaps {rollout} -> {on} are {mean_of:.4} in the mean and {p99:.3} at the 99th \
                 percentile, and M-2 takes at most {GAP_MEAN} and {GAP_P99}"
            );
            judged.breaks(check, run.end(), why);
        }
        out.push(json!({ "gaps": {
            "rollout": rollout,
            "learner": on,
            "baseline": rollout == on,
            "count": all.len(),
            "mean": mean_of,
            "p50": quantile(&all, 0.5),
            "p90": quantile(&all, 0.9),
            "p99": p99,
            "max": all.last().copied().unwrap_or(0.0),
            "nan": pair.odd,
            "clipped": clipped,
            "by_staleness": by_staleness,
        }}));
    }
    let unsaid = |t: &&Taken<'_>| !run.learned.contains_key(&t.item);
    match taken.iter().filter(unsaid).count() {
        _ if taken.is_empty() => judged.not_judged(check, "no rollout was taken"),
        0 => {}
        n => {
            let why =
                format!("the learner's results of {n} rollouts it took are not in the ledger");
            judged.not_judged(check, why);
        }
    }
}

/// Condition 4, and the lines `throughput`, `nothing_ran` and `stale`.
fn throughput(
    run: &Run<'_>,
    fates: &[Fate],
    taken: &[Taken<'_>],
    asked: &Asked,
    judged: &mut Judged,
    out: &mut Vec<Value>,
) {
    let check = Check::Throughput;
    let of: BTreeMap<usize, &Taken<'_>> = taken.iter().map(|t| (t.roll.index, t)).collect();
    let rolls = (run.rolls.iter().zip(fates)).map(|(r, fate)| {
        let t = of.get(&r.index);
        let waited = t.and_then(|t| t.learned).map_or(0.0, |l| l.rollout_waited);
        Work {
            index: r.index,
            device: &r.device,
            began: r.began(),
            at: r.at,
            waited: f64::from(waited),
            kind: match (t, fate) {
                (Some(t), _) => Kind::Taken {
                    tokens: t.rolled.map_or(0, |r| r.tokens),
                },
                (None, Fate::Stale(_)) => Kind::Stale,
                _ => Kind::Again,
            },
        }
    });
    let waited: BTreeMap<u64, f64> = (taken.iter())
        .filter_map(|t| Some((t.by.number, f64::from(t.learned?.waited))))
        .collect();
    let learner = run.steps.iter().map(|s| Work {
        index: s.index,
        device: &s.device,
        began: s.at - s.seconds,
        at: s.at,
        waited: waited.get(&s.number).copied().unwrap_or(0.0),
        kind: Kind::Learner,
    });
    let work: Vec<Work<'_>> = rolls.chain(learner).collect();
    let mut stale: BTreeMap<&DeviceId, (usize, usize)> = BTreeMap::new();
    for (r, fate) in run.rolls.iter().zip(fates) {
        let of = stale.entry(&r.device).or_default();
        of.0 += 1;
        of.1 += usize::from(matches!(fate, Fate::Stale(_)));
    }
    for (device, (steps, stale)) in stale {
        let weighed = run.places.weighed.get(device).map(|w| {
            let (index, a) = &w.last;
            json!({
                "line": line(*index),
                "item": number(a.item),
                "lag": number(a.lag),
                "learner": number(a.learner),
                "period": number(a.period),
                "beside_the_learner": a.beside,
                "share_of_its_bound": number(a.share()),
                "most": number(w.most.1),
                "most_line": line(w.most.0),
            })
        });
        out.push(json!({ "stale": {
            "device": name(device), "steps": steps, "stale": stale, "device_rule": weighed,
        }}));
    }
    let Some(rate) = rate::rate(&work, &run.present, &asked.standalone) else {
        judged.not_judged(check, "no rollout was taken");
        return;
    };
    let unread = taken.iter().filter(|t| t.rolled.is_none()).count();
    if unread > 0 {
        let why = format!("the tokens of {unread} rollouts taken are not known: see condition 3");
        judged.not_judged(check, why);
    } else if !rate.without.is_empty() {
        let why = format!(
            "no `--standalone DEVICE=TOKENS_PER_SECOND` of {}",
            rate.without.join(", ")
        );
        judged.not_judged(check, why);
    } else {
        match rate.share {
            None => judged.not_judged(
                check,
                "by the ledger's times no device was in the pool while the rollouts ran",
            ),
            Some((share, _)) if share < rate::LEAST => {
                judged.breaks(check, run.end(), rate.why());
            }
            Some(_) => {}
        }
    }
    out.extend(rate.lines);
}

/// Condition 5, and the lines `went`.
fn leaving(run: &Run<'_>, fates: &[Fate], judged: &mut Judged, out: &mut Vec<Value>) {
    let check = Check::Leaving;
    let costs = leaves::costs(run, fates);
    for c in &costs {
        out.push(leaves::finding(c, run, fates));
        // Where the copies were not known, nor is what took one off, another member's or its own.
        let known = |of| if c.held.is_some() { of } else { &[][..] };
        for (of, why) in [
            (known(c.others.as_slice()), "of a member that stayed"),
            (
                known(c.made.as_slice()),
                "made before the last of its copy, and so not in flight",
            ),
        ] {
            for r in of.iter().map(|&i| &run.rolls[i]) {
                let why = format!(
                    "{} lost item {}'s rollout of line {}, {}'s, {why}",
                    c.words(),
                    r.item,
                    line(r.index),
                    r.device.member
                );
                judged.breaks(check, c.index, why);
            }
        }
        // It held one item a copy; one that another may have held is not held against it.
        if let Some(h) = c.held.as_ref().filter(|h| h.surely() > h.copies) {
            let why = format!(
                "{} lost the items {:?}, which had been given out, and it ran {} at a time",
                c.words(),
                h.in_flight,
                h.copies
            );
            judged.breaks(check, c.index, why);
        }
    }
    let tried = |c: &leaves::Cost<'_>| {
        let held = c.held.as_ref().is_some_and(|h| h.surely() > 0);
        c.how.is_going() && (held || !c.on_the_way.is_empty())
    };
    let went = costs.iter().any(|c| c.how.is_going());
    if let Some(why) = (run.places.unknown.as_ref()).filter(|_| went) {
        judged.not_judged(
            check,
            format!("not known what a member that left held: {why}"),
        );
    } else if !costs.iter().any(tried) {
        let left: Vec<String> = (costs.iter())
            .map(|c| format!("{} at line {}", c.words(), line(c.index)))
            .collect();
        judged.not_judged(
            check,
            match (left.is_empty(), went) {
                (true, _) => "not tried: no member left while the job ran".into(),
                (_, true) => format!(
                    "not tried, as far as the ledger shows: nothing was surely in flight at {}",
                    left.join(", ")
                ),
                _ => format!("not tried: no member left for good, {}", left.join(", ")),
            },
        );
    }
}

/// The lines `learner`.
fn learner(run: &Run<'_>, learned: &BTreeMap<u64, files::Row<Learned>>, out: &mut Vec<Value>) {
    for s in &run.steps {
        let rows: Vec<&Learned> = (s.took.iter())
            .filter_map(|i| learned.get(i)?.as_ref().ok())
            .collect();
        let row = rows.first();
        let from: Vec<&&Learned> = rows.iter().filter(|r| r.group_learned).collect();
        let tokens = from.iter().map(|r| r.tokens as f64).sum::<f64>();
        let clipped = from
            .iter()
            .map(|r| r.tokens as f64 * r.clipped as f64)
            .sum::<f64>();
        out.push(json!({ "learner": {
            "step": s.number,
            "line": line(s.index),
            "device": name(&s.device),
            "took": s.took,
            "seconds": s.seconds,
            "waited": row.map(|r| r.waited),
            "worked": row.map(|r| r.worked),
            "learned": row.map(|r| r.learned),
            "loss": row.filter(|r| r.learned).map(|r| number(r.step_loss as f64)),
            "clipped": (tokens > 0.0).then(|| number(clipped / tokens)),
            "reward": row.map(|r| number(r.step_reward as f64)),
            "older_groups": row.map(|r| r.older_groups),
            "older_seconds": row.map(|r| r.older_seconds),
            "held_seconds": row.map(|r| r.held_seconds),
        }}));
    }
}

/// The report's short table, of its lines.
pub fn table(lines: &[Value]) -> String {
    let mut t = String::new();
    let f = |v: &Value| match v.as_f64() {
        Some(x) => format!("{x:.3e}"),
        None => v.to_string(),
    };
    let rate = |v: &Value| v.as_f64().map_or("no".into(), |x| format!("{x:.1}"));
    let share = |v: &Value| match (v.as_f64(), v.as_str()) {
        (Some(x), _) => format!("{:.1}%", 100.0 * x),
        // No finite number: a share of a bound that leaves no time.
        (None, Some(word)) => word.to_string(),
        _ => "not known".into(),
    };
    let count = |v: &Value| v.as_array().map_or(0, Vec::len);
    let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
    for l in lines {
        if let Some(g) = l.get("gaps") {
            t += &format!(
                "gaps {} -> {}{}: {} tokens, mean {}, p50 {}, p90 {}, p99 {}, max {}, no number \
                 {}, clipped {}\n",
                text(&g["rollout"]),
                text(&g["learner"]),
                match g["baseline"] == true {
                    true => " (one device: the baseline)",
                    false => "",
                },
                g["count"],
                f(&g["mean"]),
                f(&g["p50"]),
                f(&g["p90"]),
                f(&g["p99"]),
                f(&g["max"]),
                g["nan"],
                share(&g["clipped"]),
            );
        }
        if let Some(r) = l.get("throughput") {
            t += &format!(
                "throughput {}: {} rollouts, {} tokens, {} tokens/s while it worked, {} over the \
                 {} s it was in the pool, {} of standalone\n",
                text(&r["device"]),
                r["rollouts"],
                r["tokens"],
                rate(&r["tokens_per_second"]),
                rate(&r["tokens_per_second_over_the_span"]),
                rate(&r["span"]),
                share(&r["share"]),
            );
        }
        if let Some(s) = l.get("stale") {
            t += &format!(
                "stale {}: {} of {} rollouts, at {} of the device rule's bound, {} at the most\n",
                text(&s["device"]),
                s["stale"],
                s["steps"],
                share(&s["device_rule"]["share_of_its_bound"]),
                share(&s["device_rule"]["most"]),
            );
        }
        if let Some(w) = l.get("went") {
            t += &format!(
                "line {}: {} {}; in flight {}, results on their way {}, made before {}, of the \
                 others {}\n",
                w["line"],
                text(&w["member"]),
                text(&w["how"]),
                match w["in_flight"].is_null() {
                    true => "not known".into(),
                    false => count(&w["in_flight"]).to_string(),
                },
                count(&w["result_on_its_way"]),
                count(&w["made_before"]),
                count(&w["of_the_others"]),
            );
        }
        if let Some(s) = l.get("summary") {
            t += &format!(
                "{} of line {}: {} items, {} taken, {} learner steps of {}, stale {}; {} items run \
                 again, {} results too old\n",
                text(&s["job"]),
                s["submitted_line"],
                s["items"],
                s["taken"],
                s["learner_steps"],
                s["learner_steps_asked"],
                s["stale"],
                s["run_again"],
                s["written_stale"],
            );
            let none = serde_json::Map::new();
            let conditions = s["conditions"].as_object().unwrap_or(&none);
            let run = ("run".to_string(), s["run"].clone());
            let conditions = conditions
                .iter()
                .map(|(k, v)| (format!("  {k}"), v.clone()));
            for (which, c) in std::iter::once(run).chain(conditions) {
                let verdict = match &c["holds"] {
                    Value::Bool(true) => "holds".into(),
                    Value::Bool(false) => format!(
                        "DOES NOT HOLD, {} times, first at line {}: {}",
                        c["broken"],
                        c["line"],
                        text(&c["why"])
                    ),
                    _ => format!("not judged: {}", text(&c["why"])),
                };
                t += &format!("{which} {}: {verdict}\n", text(&c["what"]));
            }
        }
    }
    t
}
