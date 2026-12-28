//! A run of the loop as its ledger has it: the last submission of the job alone, each step,
//! result and version since, and what became of each rollout.
//!
//! An entry is named by its index; [`line()`] is its line in the ledger's file.

use std::collections::{BTreeMap, BTreeSet};

use mag_by::{Change, DeviceId, Entry, Graph, Ledger, Runs};

use super::leaves::{NEAR, some_was_free};
use super::places::Places;

/// The line in the ledger's file of the entry of index `index`: from 1, the header's.
pub fn line(index: usize) -> usize {
    index + 2
}

/// A device as the report names it: `member/index`.
pub fn name(d: &DeviceId) -> String {
    format!("{}/{}", d.member, d.index)
}

/// A rollout's step.
pub struct Roll {
    pub index: usize,
    pub at: f64,
    pub item: u64,
    pub device: DeviceId,
    pub copy: u32,
    /// The index of the entry that made the arrangement it ran under.
    pub arrangement: usize,
    pub version: u64,
    pub seed: Option<u64>,
    pub seconds: f64,
}

impl Roll {
    pub fn began(&self) -> f64 {
        self.at - self.seconds
    }
}

/// A learner's step.
pub struct Step {
    pub index: usize,
    pub at: f64,
    pub number: u64,
    pub device: DeviceId,
    pub arrangement: usize,
    pub version: u64,
    pub took: Vec<u64>,
    pub seconds: f64,
}

/// A result counted.
pub struct Counted {
    pub index: usize,
    pub member: String,
    pub hash: String,
}

/// A rollout's result thrown away as too old: its version, and the one current then.
pub struct Thrown {
    pub index: usize,
    pub item: u64,
    pub version: u64,
    pub current: u64,
}

/// A version given a member, in which of its memberships, from 1.
pub struct Given {
    pub index: usize,
    pub member: String,
    pub membership: usize,
    pub version: u64,
}

/// How a member went from the pool while the job ran, or came back to it: a member back within its
/// grace has no line of its going, and one that joined again has.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum How {
    Left,
    TakenBack,
    CameBack,
    JoinedAgain,
}

impl How {
    pub fn is_going(self) -> bool {
        matches!(self, How::Left | How::TakenBack)
    }
}

pub struct Went {
    pub index: usize,
    /// The first of its lines: a member that comes back may join otherwise than it was, and what
    /// that changes of its devices is written before the line that says it came back.
    pub since: usize,
    /// The devices it came back without. Each went with its own line, among these.
    pub left: Vec<DeviceId>,
    pub at: f64,
    pub member: String,
    /// The device that went, of a member that may have others; none where the member came back.
    pub device: Option<DeviceId>,
    pub how: How,
}

impl Went {
    /// Whether what ran on `device` went, or came back, with it.
    pub fn is_of(&self, device: &DeviceId) -> bool {
        self.member == device.member
            && self.device.as_ref().is_none_or(|d| d == device)
            && !self.left.contains(device)
    }

    /// Whether the entry `by` is one of its lines.
    pub fn is_by(&self, by: usize) -> bool {
        (self.since..=self.index).contains(&by)
    }
}

/// The first of the lines that `member`'s joining again wrote before the entry `index`, which says
/// it came back; that entry, if none. The coordinator writes them at once: the devices that left,
/// those that joined, or a report. An earlier line of the member may stand right before them: none
/// up to `before`, the job's arrangement as the member joined, is of this joining.
fn joined_since(entries: &[Entry], member: &str, before: usize, index: usize) -> usize {
    let its = |e: &&Entry| match &e.change {
        Change::Join { offer, .. } => offer.device.member == member,
        Change::Leave { device } => device.member == member,
        Change::Report { member: m } => m.name == member,
        _ => false,
    };
    let lines = entries.get(before + 1..index).unwrap_or(&[]);
    index - lines.iter().rev().take_while(its).count()
}

/// What became of a rollout's step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fate {
    /// Its result is the item's, counted at that entry.
    Counted(usize),
    /// Its result was thrown away as too old, at that entry.
    Stale(usize),
    /// Its item ran again under a later arrangement: that entry dropped it.
    Dropped(usize),
    /// Another run of the item was counted, and nothing shows that this one was dropped: near the
    /// job's end an idle copy runs an item another holds.
    Beside,
    /// Nothing of it is in the ledger after its line.
    Unheard,
}

pub struct Run<'a> {
    pub graph: &'a Graph,
    pub entries: &'a [Entry],
    /// The coordinator's own member, the first its ledger names.
    pub coordinator: Option<&'a str>,
    /// The submission's entry.
    pub submitted: usize,
    /// The part that rolls out and the one that learns.
    pub source: &'a str,
    pub learner: &'a str,
    /// The items submitted, those a learner's step takes, and the bound on their staleness.
    pub items: u64,
    pub take: u64,
    pub stale: Option<u64>,
    /// The entry that ended the job, and why if it is not done.
    pub ended: Option<(usize, Option<String>)>,
    pub rolls: Vec<Roll>,
    pub steps: Vec<Step>,
    /// The results counted of each part, by item.
    pub rolled: BTreeMap<u64, Vec<Counted>>,
    pub learned: BTreeMap<u64, Vec<Counted>>,
    pub thrown: Vec<Thrown>,
    /// The entries that wrote each version.
    pub versions: BTreeMap<u64, Vec<usize>>,
    pub given: Vec<Given>,
    pub went: Vec<Went>,
    pub places: Places,
    /// The seconds each device was in the pool, as the pool's clock has them.
    pub present: BTreeMap<DeviceId, Vec<(f64, f64)>>,
}

impl<'a> Run<'a> {
    /// The last submission of the job `job` in `ledger`, or of the last job of a loop.
    pub fn of(ledger: &'a Ledger, job: Option<&str>) -> Result<Run<'a>, String> {
        let entries = ledger.entries.as_slice();
        let is_loop = |g: &Graph| g.edges.iter().any(|e| e.take.is_some());
        let (submitted, graph, items) = (entries.iter().enumerate().rev())
            .find_map(|(i, e)| match &e.change {
                Change::Submit { graph, items, .. }
                    if is_loop(graph) && job.is_none_or(|j| graph.job.name == j) =>
                {
                    Some((i, graph, items.first().map_or(0, |i| i.items.len() as u64)))
                }
                _ => None,
            })
            .ok_or("no job of a loop submitted in the ledger")?;
        let edge = (graph.edges.iter().find(|e| e.take.is_some())).expect("found by its take");
        let mut run = Run {
            graph,
            entries,
            coordinator: ledger.members.first().map(|m| m.name.as_str()),
            submitted,
            source: &edge.from,
            learner: edge.to.as_deref().unwrap_or_default(),
            items,
            take: u64::from(edge.take.unwrap_or(1)).max(1),
            stale: edge.stale.map(u64::from),
            ended: None,
            rolls: Vec::new(),
            steps: Vec::new(),
            rolled: BTreeMap::new(),
            learned: BTreeMap::new(),
            thrown: Vec::new(),
            versions: BTreeMap::new(),
            given: Vec::new(),
            went: Vec::new(),
            places: Places::of(ledger, submitted, graph, &edge.from),
            present: BTreeMap::new(),
        };
        let mut memberships: BTreeMap<String, usize> = BTreeMap::new();
        for offer in &ledger.offers {
            run.joins(&mut memberships, &offer.device, ledger.at);
        }
        for (index, e) in entries.iter().enumerate() {
            let went = match &e.change {
                Change::Join { offer, .. } => {
                    let again = run.joins(&mut memberships, &offer.device, e.at);
                    again.then_some((&offer.device.member, How::JoinedAgain, None))
                }
                Change::Leave { device } => Some((&device.member, How::Left, Some(device))),
                Change::GiveUp { device, .. } => {
                    Some((&device.member, How::TakenBack, Some(device)))
                }
                // What it ran of this job is gone where it had some placed on it as it joined, and
                // says it runs none. One that runs on, though it missed a word, lost nothing of it;
                // nor did one that differs in another job.
                Change::Differs {
                    member,
                    placed,
                    said,
                } => {
                    let names = |runs: &[Runs]| runs.iter().any(|r| r.job == graph.job.name);
                    (names(placed) && !names(said)).then_some((member, How::CameBack, None))
                }
                _ => None,
            };
            if let Some((member, how, device)) = went {
                let spans = device.and_then(|d| run.present.get_mut(d));
                if let Some(open) = spans.and_then(|s| s.last_mut()) {
                    open.1 = open.1.min(e.at);
                }
                if index > submitted && run.ended.is_none() {
                    let since = match (&how, &e.change) {
                        (How::CameBack, Change::Differs { placed, .. }) => {
                            let of = placed.iter().find(|r| r.job == graph.job.name);
                            let before = of.map_or(submitted, |r| r.arrangement as usize);
                            joined_since(entries, member, before.max(submitted), index)
                        }
                        _ => index,
                    };
                    let left = (entries[since..index].iter())
                        .filter_map(|e| match &e.change {
                            Change::Leave { device } => Some(device.clone()),
                            _ => None,
                        })
                        .collect();
                    run.went.push(Went {
                        index,
                        since,
                        left,
                        at: e.at,
                        member: member.clone(),
                        device: device.cloned(),
                        how,
                    });
                }
            }
            if index > submitted {
                run.take_in(index, e, &memberships);
            }
        }
        Ok(run)
    }

    /// `device` joins at `at`: a membership of its member's begins if no device of it was here.
    /// Says whether that is one after another.
    fn joins(
        &mut self,
        memberships: &mut BTreeMap<String, usize>,
        device: &DeviceId,
        at: f64,
    ) -> bool {
        let here = (self.present.iter())
            .filter(|(d, _)| d.member == device.member)
            .any(|(_, s)| s.last().is_some_and(|s| s.1 == f64::INFINITY));
        let count = memberships.entry(device.member.clone()).or_default();
        *count += usize::from(!here);
        let again = !here && *count > 1;
        let spans = self.present.entry(device.clone()).or_default();
        if spans.last().is_none_or(|s| s.1 < f64::INFINITY) {
            spans.push((at, f64::INFINITY));
        }
        again
    }

    /// Whether something that `went` did not lose, no step says what, may have been lost between
    /// the times `from` and `to`, each taken [`NEAR`] wider: a copy was taken off with another
    /// line, or a member came back within its grace.
    pub fn lost_by_another(&self, went: &Went, from: f64, to: f64) -> bool {
        let (from, to) = (from - NEAR, to + NEAR);
        // One that comes back with no copy it had before held nothing.
        let back = |w: &Went| {
            w.how == How::CameBack
                && w.index != went.index
                && from < w.at
                && w.at < to
                && !self.places.copies_of(|d| w.is_of(d), w.since).is_empty()
        };
        // A copy that told a step after was in that one, and in no other.
        let told = |by: usize, device: &DeviceId, copy: u32| {
            let its = |r: &Roll| (&r.device, r.copy) == (device, copy);
            (self.rolls.iter()).any(|r| r.arrangement < by && r.index > by && its(r))
        };
        let its = |by: usize, device: &DeviceId| went.is_of(device) && went.is_by(by);
        (self.places.off(from, to).into_iter())
            .any(|(by, device, copy)| !its(by, device) && !told(by, device, copy))
            || self.went.iter().any(back)
    }

    /// The entry `e` of index `index`, written since the submission, if it is of this job.
    fn take_in(&mut self, index: usize, e: &Entry, memberships: &BTreeMap<String, usize>) {
        let name = self.graph.job.name.as_str();
        if let Some(lost) = e.record.lost.iter().find(|l| l.job == name) {
            (self.ended).get_or_insert((index, Some(format!("it failed: {}", lost.failure))));
        }
        match &e.change {
            Change::Step {
                job,
                part,
                item,
                device,
                arrangement,
                seconds,
                copy,
                version,
                seed,
                took,
                ..
            } if job == name => {
                let (device, arrangement) = (device.clone(), *arrangement as usize);
                if part == self.source {
                    self.rolls.push(Roll {
                        index,
                        at: e.at,
                        item: *item,
                        device,
                        copy: *copy,
                        arrangement,
                        version: *version,
                        seed: *seed,
                        seconds: *seconds,
                    });
                } else if part == self.learner {
                    self.steps.push(Step {
                        index,
                        at: e.at,
                        number: *item,
                        device,
                        arrangement,
                        version: *version,
                        took: took.clone(),
                        seconds: *seconds,
                    });
                }
            }
            Change::Result {
                job,
                part,
                item,
                member,
                hash,
                ..
            } if job == name => {
                let of = match part == self.source {
                    true => &mut self.rolled,
                    false => &mut self.learned,
                };
                of.entry(*item).or_default().push(Counted {
                    index,
                    member: member.clone(),
                    hash: hash.clone(),
                });
            }
            Change::Stale {
                job,
                item,
                version,
                current,
                ..
            } if job == name => self.thrown.push(Thrown {
                index,
                item: *item,
                version: *version,
                current: *current,
            }),
            Change::Weights { job, version, .. } if job == name => {
                self.versions.entry(*version).or_default().push(index);
            }
            Change::WeightsGiven {
                job,
                version,
                member,
                ..
            } if job == name => self.given.push(Given {
                index,
                member: member.clone(),
                membership: memberships.get(member).copied().unwrap_or(0),
                version: *version,
            }),
            Change::Done { job } if job == name => {
                self.ended.get_or_insert((index, None));
            }
            Change::End { job } if job == name => {
                (self.ended).get_or_insert((index, Some("it was ended before it was done".into())));
            }
            Change::Failed { job, failure } if job == name => {
                (self.ended).get_or_insert((index, Some(format!("it failed: {failure}"))));
            }
            _ => {}
        }
    }

    pub fn job(&self) -> &str {
        &self.graph.job.name
    }

    /// The learner's steps the items submitted make.
    pub fn asked(&self) -> u64 {
        self.items.div_ceil(self.take)
    }

    /// The entry a thing that is missing is missing at: the job's end, or the ledger's.
    pub fn end(&self) -> usize {
        match &self.ended {
            Some((index, _)) => *index,
            None => self.entries.len().saturating_sub(1),
        }
    }

    pub fn is_done(&self) -> bool {
        matches!(self.ended, Some((_, None)))
    }

    /// The seed of the item `item`, if the job states one.
    pub fn seed(&self, item: u64) -> Option<u64> {
        self.graph.job.seed.map(|s| mag_by::item_seed(s, item))
    }

    /// Whether the version `version` was written before the entry `index`: 0 is the submitted
    /// blob.
    pub fn written(&self, version: u64, index: usize) -> bool {
        version == 0 || (self.versions.get(&version)).is_some_and(|w| w[0] < index)
    }

    /// The learner's step that took each item, the first that names it.
    pub fn takers(&self) -> BTreeMap<u64, &Step> {
        let mut by = BTreeMap::new();
        for s in &self.steps {
            for &item in &s.took {
                by.entry(item).or_insert(s);
            }
        }
        by
    }

    /// What the copy of the rollout `r` went with after its step's arrangement and by the entry
    /// `until`, if it did: its device's going or coming back, or the line that took it off. Of
    /// several, that of the first line, a coming back's first being that of the member's own join.
    pub fn gone(&self, r: &Roll, until: usize) -> Option<usize> {
        let own = self.went.iter().filter(|w| w.is_of(&r.device));
        let off = self.places.taken_off(&r.device, r.copy, r.arrangement);
        (own.map(|w| (w.since, w.index))
            .chain(off.map(|by| (by, by))))
        .filter(|(since, _)| (r.arrangement + 1..=until).contains(since))
        .min_by_key(|(since, _)| *since)
        .map(|(_, by)| by)
    }

    /// What became of each of [`Run::rolls`]. `says` is the version an item's counted result
    /// says it was made under, where its bytes are at hand.
    ///
    /// A result's line names its item and its member, not its step. A result thrown away is the
    /// first step's of its version not told yet, but for one that was lost, its item run again
    /// under that version once its copy had gone, or its member had come back. The one counted is a
    /// step's of its member before it: under one arrangement the first's, as the coordinator puts a
    /// member's first result with its first step; of two arrangements, the one whose version the
    /// result says, or the later.
    ///
    /// Any other whose item ran again under a later arrangement, and not for another run's result
    /// thrown away since, was dropped as its copy was taken off or its own member went or came
    /// back, if that lies between the two. Of a copy that stayed, it was dropped by the first
    /// change between them if the item was given again for that: after the change, and to its own
    /// member or while some other item was free. An idle copy of another member takes over an item
    /// that is out once none is free, over a change as without one, and the two cannot be told
    /// apart then: it is said to have run beside.
    pub fn fates(&self, says: impl Fn(u64) -> Option<u64>) -> Vec<Fate> {
        let mut fates: Vec<Option<Fate>> = self.rolls.iter().map(|_| None).collect();
        let mut of: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (i, r) in self.rolls.iter().enumerate() {
            of.entry(r.item).or_default().push(i);
        }
        let since = |o: &Roll, by: usize| o.began() >= self.entries[by].at - NEAR;
        for t in &self.thrown {
            let its: Vec<usize> = (of.get(&t.item).into_iter().flatten().copied())
                .filter(|&i| {
                    let r = &self.rolls[i];
                    fates[i].is_none() && r.version == t.version && r.index < t.index
                })
                .collect();
            let lost = |&&i: &&usize| {
                // Also where its copy went first, and told the step it was in after.
                let gone = self.gone(&self.rolls[i], t.index);
                gone.is_some_and(|by| its.iter().any(|&o| o != i && since(&self.rolls[o], by)))
            };
            if let Some(&i) = its.iter().find(|i| !lost(i)).or(its.first()) {
                fates[i] = Some(Fate::Stale(t.index));
            }
        }
        let arrangements: BTreeSet<usize> = (self.rolls.iter().map(|r| r.arrangement))
            .chain(self.steps.iter().map(|s| s.arrangement))
            .collect();
        for (item, its) in &of {
            if let Some(result) = self.rolled.get(item).and_then(|r| r.first()) {
                // The first of its member's under each arrangement.
                let mut first: BTreeMap<usize, usize> = BTreeMap::new();
                for &i in its {
                    let r = &self.rolls[i];
                    if fates[i].is_none()
                        && r.device.member == result.member
                        && r.index < result.index
                    {
                        first.entry(r.arrangement).or_insert(i);
                    }
                }
                let of_version = (first.values().rev())
                    .find(|&&i| says(*item).is_some_and(|v| v == self.rolls[i].version));
                if let Some(&i) = of_version.or(first.values().next_back()) {
                    fates[i] = Some(Fate::Counted(result.index));
                }
            }
            for &i in its {
                if fates[i].is_some() {
                    continue;
                }
                let r = &self.rolls[i];
                let others = || its.iter().filter(|&&o| o != i);
                // Not those the item was given to as another run's result was too old: that one had
                // come first, and this one was dropped for it, or beside it.
                let too_old = |o: &Roll| {
                    self.thrown.iter().any(|t| {
                        let at = self.entries[t.index].at;
                        t.item == *item
                            && t.index < o.index
                            && r.began() < at
                            && at <= o.began() + NEAR
                    })
                };
                let later = || {
                    (others().map(|&o| &self.rolls[o]))
                        .filter(|o| o.arrangement > r.arrangement && !too_old(o))
                };
                let by = later().map(|o| o.arrangement).min().and_then(|again| {
                    let between = r.arrangement + 1..=again;
                    self.gone(r, again).or_else(|| {
                        let by = *(arrangements.range(between).next()).expect("`again` is one");
                        let for_it = |o: &Roll| {
                            since(o, by)
                                && (o.device.member == r.device.member || some_was_free(self, o))
                        };
                        later().any(for_it).then_some(by)
                    })
                });
                fates[i] = Some(match by {
                    Some(by) => Fate::Dropped(by),
                    None if others().any(|&o| matches!(fates[o], Some(Fate::Counted(_)))) => {
                        Fate::Beside
                    }
                    None => Fate::Unheard,
                });
            }
        }
        (fates
            .into_iter()
            .map(|f| f.expect("each step's item was gone through")))
        .collect()
    }

    /// What the entry `index` was, for a rollout it dropped.
    pub fn what(&self, index: usize) -> String {
        match self.entries.get(index).map(|e| &e.change) {
            Some(Change::Leave { device }) => format!("{} left", device.member),
            Some(Change::GiveUp { device, .. }) => format!("{} was taken back", device.member),
            Some(Change::Differs { member, .. }) => format!("{member} came back"),
            Some(Change::Join { offer, .. }) => format!("{} joined", offer.device.member),
            Some(Change::Tick) => "the pool changed the copies on its timer".into(),
            _ => "the pool placed the job again".into(),
        }
    }
}
