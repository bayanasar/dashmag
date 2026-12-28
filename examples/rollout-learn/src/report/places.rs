//! Where the copies of the rollouts' part were while the job ran, as the pool that wrote the
//! ledger had them.
//!
//! No line says it whole. A line that chose names the places it gave, but the pool changes them
//! without a choice too: it takes off a copy its device rule calls late, or sets a count back, to
//! a number the line leaves out; it ends a trial by going back; it takes a job off a device that
//! may no longer hold it. So the ledger's changes are told to a pool again, as to a coordinator
//! that begins again from its ledger, and the pool is asked after each where the job is.
//!
//! That is where the copies were as long as the pool answers each change with the record the
//! ledger has of it. A pool of another version may decide otherwise, and a ledger may not be as
//! its pool wrote it: from the first line it answers otherwise on, nothing is known of them.

use std::collections::BTreeMap;

use mag_by::{Description, DeviceId, Graph, Ledger, Place};
use mag_mortar::{Aged, Pool, VERSION};

use super::run::line;

/// The copies of the rollouts' part a device, from the entry that changed them on.
pub struct Placed {
    pub index: usize,
    pub at: f64,
    pub copies: BTreeMap<DeviceId, u32>,
}

/// What the pool's device rule weighed of a device's copies while the job ran.
pub struct Weighed {
    /// The last of it, and the index of the entry it is of.
    pub last: (usize, Aged),
    /// The largest share of its bound it had ([`Aged::share`]), and that entry's index.
    pub most: (usize, f64),
}

/// Where the copies were, from the job's submission to its end.
#[derive(Default)]
pub struct Places {
    /// Each change of them, in the ledger's order.
    pub changes: Vec<Placed>,
    /// What the pool's device rule weighed of each device that had a settled figure there.
    pub weighed: BTreeMap<DeviceId, Weighed>,
    /// Why it is not known of the whole of that time, if it is not.
    pub unknown: Option<String>,
}

impl Places {
    /// Those of the part `source` of the job `graph` that the entry `submitted` of `ledger`
    /// submits.
    pub fn of(ledger: &Ledger, submitted: usize, graph: &Graph, source: &str) -> Places {
        let mut places = Places::default();
        let part = (graph.parts.iter()).position(|p| p.name == source);
        let part = part.unwrap_or(usize::MAX);
        let mut pool = Pool::from_description(&Description {
            at: ledger.at,
            members: ledger.members.clone(),
            offers: ledger.offers.clone(),
            jobs: Vec::new(),
            formats: Vec::new(),
        })
        .expect("it holds no job");
        for (index, e) in ledger.entries.iter().enumerate() {
            let why = match pool.apply(e.change.clone(), e.at) {
                Ok(record) if *record == e.record => None,
                Ok(_) => Some("answers that line's change with another record".to_string()),
                Err(e) => Some(format!("refuses that line's change: {e}")),
            };
            if let Some(why) = why {
                places.unknown = Some(format!(
                    "where the copies were is not known from line {} on: told the ledger's changes \
                     again, the pool {why} (the ledger is written by {}, this pool is {VERSION})",
                    line(index),
                    ledger
                        .written_by
                        .as_deref()
                        .unwrap_or("a version it does not say"),
                ));
                break;
            }
            if index < submitted {
                continue;
            }
            // Its end takes the job from the pool, and is no change of its copies.
            let Some(a) = pool.arrangement(&graph.job.name) else {
                break;
            };
            let on = match a.places.get(part) {
                Some(Place::Copies(on)) => on.as_slice(),
                Some(Place::On(on)) => std::slice::from_ref(on),
                _ => &[],
            };
            places.change(Placed {
                index,
                at: e.at,
                copies: (on.iter().map(|d| (d.clone(), a.copies(part, d)))).collect(),
            });
            for aged in pool.aged(&graph.job.name) {
                places.weigh(index, aged);
            }
        }
        places
    }

    /// The device rule weighs `aged` with the entry of index `index`.
    fn weigh(&mut self, index: usize, aged: Aged) {
        let share = aged.share();
        let before = self.weighed.get(&aged.device).map(|w| w.most);
        let most = before.filter(|b| b.1 >= share).unwrap_or((index, share));
        let device = aged.device.clone();
        let last = (index, aged);
        self.weighed.insert(device, Weighed { last, most });
    }

    /// The copies are as `placed` has them from its entry on.
    pub fn change(&mut self, placed: Placed) {
        if (self.changes.last()).is_none_or(|p| p.copies != placed.copies) {
            self.changes.push(placed);
        }
    }

    /// The copies on the devices `its` says when the entry of index `before` was written.
    pub fn copies_of(
        &self,
        its: impl Fn(&DeviceId) -> bool,
        before: usize,
    ) -> Vec<(&DeviceId, u32)> {
        let placed = self.changes.iter().rfind(|p| p.index < before);
        (placed.iter().flat_map(|p| &p.copies))
            .filter(|(d, _)| its(d))
            .flat_map(|(d, &n)| (0..n).map(move |copy| (d, copy)))
            .collect()
    }

    /// Since when the copy `copy` on `device` had been there under the entry of index `index`; none
    /// if it was not placed there.
    pub fn there_since(&self, device: &DeviceId, copy: u32, index: usize) -> Option<f64> {
        (self.changes.iter().rev())
            .skip_while(|p| p.index > index)
            .take_while(|p| p.copies.get(device).is_some_and(|&n| n > copy))
            .last()
            .map(|p| p.at)
    }

    /// The first entry after that of index `after` with which the copy `copy` on `device` was not
    /// there.
    pub fn taken_off(&self, device: &DeviceId, copy: u32, after: usize) -> Option<usize> {
        (self.changes.iter())
            .filter(|p| p.index > after)
            .find(|p| p.copies.get(device).is_none_or(|&n| n <= copy))
            .map(|p| p.index)
    }

    /// The copies on other devices than `its` says taken off between the times `from` and `to`,
    /// each after the index of the entry that did.
    pub fn others_off(
        &self,
        its: impl Fn(&DeviceId) -> bool,
        from: f64,
        to: f64,
    ) -> Vec<(usize, &DeviceId, u32)> {
        let its = &its;
        (self.changes.windows(2))
            .filter(|p| from < p[1].at && p[1].at < to)
            .flat_map(|p| {
                let left = move |d: &DeviceId| p[1].copies.get(d).copied().unwrap_or(0);
                (p[0].copies.iter())
                    .filter(|(d, _)| !its(d))
                    .flat_map(move |(d, &n)| (left(d)..n).map(move |copy| (p[1].index, d, copy)))
            })
            .collect()
    }
}
