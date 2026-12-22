//! The ledger's lines: a [`Ledger`] in JSON Lines, as the host of a pool appends it and reads it
//! back.
//!
//! The first line is the header: `format` `"mag-ledger"`, `version` 5, the time the pool began
//! at, the version of `mag-mortar` that wrote it and the ledger it follows, if those are known,
//! and the members and offers the pool began with. Each line after it is one [`Entry`], written
//! when the pool takes its change. A line is one JSON object and ends with its newline; JSON
//! escapes a newline inside a string, so none can break a line. The words are written as the
//! graph file's are.
//!
//! This makes lines and reads them. Opening, appending and syncing a file, or keeping the lines
//! wherever the host keeps its state, is the host's. A change is acknowledged only once its line
//! is written, newline and all, so a last line without its newline was cut short and never
//! acknowledged: the reader drops it and says so. A line cut short anywhere else is refused, and
//! so is what the graph file's reader refuses: another format, a newer version, an unknown field,
//! a key repeated in one object, a `null`. So is a learner's step whose `took` names an item
//! it could not have taken ([`LedgerError::Took`]).
//!
//! A ledger of version 1 is read to the same meaning, every line of it in version 1's words. A
//! ledger of version 2, 3 or 4 is read as it is: each version after it only adds to the one
//! before, so its lines are version 5's, and what a later version adds is refused under the
//! header of an earlier one. So a host that goes on from a ledger of an earlier version writes it
//! again whole, as version 5, before it appends to it: a line of version 5 under an older header
//! would not be read.
//!
//! Every `f64` is written in the shortest form that reads back to the same bits, and is read back
//! to them, so that a replayed record can be compared with the one logged.
//!
//! [`ledger_schema`] is the JSON Schema of one line, header or entry, generated from the types,
//! kept in the repository at `schemas/mag-ledger.schema.json`, and checked by a test.

use core::fmt;
use std::string::{String, ToString};
use std::vec::Vec;

use serde_json::Value;

use crate::graph::present;
use crate::json::{NoRepeats, strip_null};
use crate::{Entry, LEDGER_FORMAT, LEDGER_VERSION, Ledger, Member, Offer, v1};

/// Why a ledger's lines were not read. Lines are counted from 1, the header's.
#[derive(Debug)]
pub enum LedgerError {
    /// The first line's `format` is not `"mag-ledger"`, it is not an object, or there is no first
    /// line. The JSON found, if any.
    Format { found: Option<String> },
    /// The header's `version` is not 1 to 5. The JSON found, if any.
    Version { found: Option<String> },
    /// A line is not JSON, or not a header or an entry: a field missing, unknown, `null` or of
    /// the wrong type.
    Json {
        line: usize,
        error: serde_json::Error,
    },
    /// A key appears twice in one object of a line. Where, as a path such as
    /// `record.candidates[0].score`.
    RepeatedKey { line: usize, at: String },
    /// A line other than the last was cut short: its JSON ends early.
    Torn { line: usize },
    /// A line holds what a later version added, under the header of an earlier one: `what`, and
    /// the version that added it.
    Later {
        line: usize,
        what: &'static str,
        version: u64,
    },
    /// A learner's step names in its `took` ([`crate::Change::Step`]) the item `item`, which it
    /// could not have taken: `why`. A result of the part its `take` edge leaves is written as
    /// taken ([`crate::Change::Result`]) before the step that took it, once; one too old to be
    /// taken ([`crate::Change::Stale`]) has none, and is taken only once its item's next result
    /// is. Judged for a job whose graph the ledger holds.
    Took {
        line: usize,
        item: u64,
        why: &'static str,
    },
}

impl fmt::Display for LedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LedgerError::Format { found: Some(found) } => {
                write!(f, "the format is {found}, not \"{LEDGER_FORMAT}\"")
            }
            LedgerError::Format { found: None } => {
                write!(f, "not a ledger: no \"format\": \"{LEDGER_FORMAT}\"")
            }
            LedgerError::Version { found: Some(found) } => write!(
                f,
                "the version is {found}; this reader reads versions 1 to {LEDGER_VERSION}"
            ),
            LedgerError::Version { found: None } => write!(f, "the ledger has no version"),
            LedgerError::Json { line, error } => write!(f, "line {line}: {error}"),
            LedgerError::RepeatedKey { line, at } => write!(
                f,
                "line {line}: `{at}` is given twice; a key may appear once in an object"
            ),
            LedgerError::Later {
                line,
                what,
                version,
            } => write!(
                f,
                "line {line}: {what} is version {version}'s, and the header says an earlier \
                 version"
            ),
            LedgerError::Torn { line } => write!(
                f,
                "line {line} was cut short, and is not the last: the ledger is damaged"
            ),
            LedgerError::Took { line, item, why } => {
                write!(
                    f,
                    "line {line}: the step's `took` names the item {item}, {why}"
                )
            }
        }
    }
}

impl core::error::Error for LedgerError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            LedgerError::Json { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// A ledger read from its lines.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadLedger {
    pub ledger: Ledger,
    /// The number of a last line that was cut short and dropped, if there was one.
    pub dropped: Option<usize>,
    /// The ledger's version: 1 for a ledger to be written again whole before it is appended to.
    pub version: u64,
}

#[derive(serde::Serialize)]
struct HeaderOut<'a> {
    format: &'static str,
    version: u64,
    at: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    written_by: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    follows: Option<&'a str>,
    members: &'a [Member],
    offers: &'a [Offer],
}

/// The header's fields after `format` and `version`.
#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Header {
    /// The pool's time when it began, in seconds.
    at: f64,
    /// The version of `mag-mortar` that began the ledger.
    #[serde(default, deserialize_with = "present")]
    written_by: Option<String>,
    /// The name of the ledger this one follows; left out for a first ledger.
    #[serde(default, deserialize_with = "present")]
    follows: Option<String>,
    /// The members the pool began with, as they were given to it.
    members: Vec<Member>,
    /// The offers the pool began with, in the order of the devices' ids.
    offers: Vec<Offer>,
}

/// One line of a ledger, for its schema.
#[derive(schemars::JsonSchema)]
#[serde(untagged)]
#[allow(dead_code, clippy::large_enum_variant)]
enum Line {
    Header(Header),
    Entry(Entry),
}

impl Ledger {
    /// The first line: the format and version, the time the pool began at, the version of
    /// `mag-mortar` that wrote it and the ledger it follows where those are known, and the members
    /// and offers the pool began with, with its newline.
    pub fn header_line(&self) -> String {
        let header = HeaderOut {
            format: LEDGER_FORMAT,
            version: LEDGER_VERSION,
            at: self.at,
            written_by: self.written_by.as_deref(),
            follows: self.follows.as_deref(),
            members: &self.members,
            offers: &self.offers,
        };
        let mut text = serde_json::to_string(&header).expect("a header always serialises");
        text.push('\n');
        text
    }

    /// One entry as a line, with its newline.
    pub fn line(entry: &Entry) -> String {
        let mut text = serde_json::to_string(entry).expect("an entry always serialises");
        text.push('\n');
        text
    }

    /// The whole ledger as lines: the header, then each entry.
    pub fn to_lines(&self) -> String {
        let mut text = self.header_line();
        for e in &self.entries {
            text.push_str(&Ledger::line(e));
        }
        text
    }

    /// Reads a ledger from its lines, of version 5, 4, 3, 2 or 1, dropping a last line cut short.
    pub fn from_lines(text: &str) -> Result<ReadLedger, LedgerError> {
        let mut lines: Vec<&str> = text.split('\n').collect();
        // What follows the last newline: nothing, when the last line is whole.
        let tail = lines.pop().unwrap_or_default();
        let dropped = (!tail.is_empty()).then_some(lines.len() + 1);
        let Some((head, entries)) = lines.split_first() else {
            return Err(match dropped {
                Some(line) => LedgerError::Torn { line },
                None => LedgerError::Format { found: None },
            });
        };
        let (
            Header {
                at,
                written_by,
                follows,
                members,
                offers,
            },
            version,
        ) = header(head)?;
        let entries = entries
            .iter()
            .enumerate()
            .map(|(i, l)| entry(l, i + 2, version))
            .collect::<Result<Vec<_>, _>>()?;
        took(&entries)?;
        Ok(ReadLedger {
            ledger: Ledger {
                at,
                written_by,
                follows,
                members,
                offers,
                entries,
            },
            dropped,
            version,
        })
    }
}

/// A line's JSON; a line that ends early was cut short.
fn parse(text: &str, line: usize) -> Result<Value, LedgerError> {
    serde_json::from_str(text).map_err(|error| {
        if error.is_eof() {
            LedgerError::Torn { line }
        } else {
            LedgerError::Json { line, error }
        }
    })
}

fn no_repeats(text: &str, line: usize) -> Result<(), LedgerError> {
    let repeats: NoRepeats =
        serde_json::from_str(text).map_err(|error| LedgerError::Json { line, error })?;
    match repeats.0 {
        Some(at) => Err(LedgerError::RepeatedKey { line, at }),
        None => Ok(()),
    }
}

/// The header, with the ledger's version, its format and version checked first.
fn header(text: &str) -> Result<(Header, u64), LedgerError> {
    let mut value = parse(text, 1)?;
    let Value::Object(fields) = &mut value else {
        return Err(LedgerError::Format { found: None });
    };
    match fields.remove("format") {
        Some(Value::String(f)) if f == LEDGER_FORMAT => {}
        other => {
            return Err(LedgerError::Format {
                found: other.map(|v| v.to_string()),
            });
        }
    }
    let version = match fields.remove("version") {
        Some(Value::Number(v)) if matches!(v.as_u64(), Some(1..=LEDGER_VERSION)) => {
            v.as_u64().expect("just checked")
        }
        other => {
            return Err(LedgerError::Version {
                found: other.map(|v| v.to_string()),
            });
        }
    };
    no_repeats(text, 1)?;
    let json = |error| LedgerError::Json { line: 1, error };
    if version == 1 {
        v1::header(&mut value).map_err(json)?;
    }
    let header: Header = serde_json::from_value(value).map_err(json)?;
    if version < 3 && header.members.iter().any(|m| m.units.is_some()) {
        return Err(LedgerError::Later {
            line: 1,
            what: "the units a member carries (`units`)",
            version: 3,
        });
    }
    Ok((header, version))
}

fn entry(text: &str, line: usize, version: u64) -> Result<Entry, LedgerError> {
    let mut value = parse(text, line)?;
    no_repeats(text, line)?;
    let json = |error| LedgerError::Json { line, error };
    if version == 1 {
        v1::entry(&mut value).map_err(json)?;
    }
    let entry: Entry = serde_json::from_value(value).map_err(json)?;
    if version < 3
        && let Some(what) = version_3(&entry)
    {
        return Err(LedgerError::Later {
            line,
            what,
            version: 3,
        });
    }
    if version < 4
        && let Some(what) = version_4(&entry)
    {
        return Err(LedgerError::Later {
            line,
            what,
            version: 4,
        });
    }
    if version < 5
        && let Some(what) = version_5(&entry)
    {
        return Err(LedgerError::Later {
            line,
            what,
            version: 5,
        });
    }
    Ok(entry)
}

/// Refuses a learner's step whose `took` ([`crate::Change::Step`]) names an item with no
/// [`crate::Change::Result`] of the part its `take` edge leaves before it, one taken already, or
/// one too old to be taken ([`crate::Change::Stale`]) with no result since: see
/// [`LedgerError::Took`]. The coordinator writes a source's result as the learner takes it, with
/// the batch it gives, and the learner's step when it is heard, so the results come first. A
/// `took` on a part with no `take` edge into it is refused too. A job whose graph the ledger does
/// not hold, one a ledger it follows submitted, is not judged.
fn took(entries: &[Entry]) -> Result<(), LedgerError> {
    use std::collections::BTreeMap;
    #[derive(Clone, Copy)]
    enum Held {
        Result,
        Stale,
        Taken,
    }
    // Per job: each learner's source, and what each item of each source is.
    type Job = (BTreeMap<String, String>, BTreeMap<(String, u64), Held>);
    let mut jobs: BTreeMap<&str, Job> = BTreeMap::new();
    for (i, e) in entries.iter().enumerate() {
        let line = i + 2;
        match &e.change {
            crate::Change::Submit { graph, .. } => {
                let sources = (graph.edges.iter())
                    .filter(|e| e.take.is_some())
                    .filter_map(|e| Some((e.to.clone()?, e.from.clone())))
                    .collect();
                jobs.insert(&graph.job.name, (sources, BTreeMap::new()));
            }
            crate::Change::Result {
                job, part, item, ..
            } => {
                if let Some((_, held)) = jobs.get_mut(job.as_str()) {
                    let slot = held.entry((part.clone(), *item)).or_insert(Held::Result);
                    if !matches!(slot, Held::Taken) {
                        *slot = Held::Result;
                    }
                }
            }
            crate::Change::Stale {
                job, part, item, ..
            } => {
                if let Some((_, held)) = jobs.get_mut(job.as_str()) {
                    let slot = held.entry((part.clone(), *item)).or_insert(Held::Stale);
                    if !matches!(slot, Held::Taken) {
                        *slot = Held::Stale;
                    }
                }
            }
            crate::Change::Step {
                job, part, took, ..
            } if !took.is_empty() => {
                let Some((sources, held)) = jobs.get_mut(job.as_str()) else {
                    continue;
                };
                for &item in took {
                    let refused = |why| LedgerError::Took { line, item, why };
                    let Some(source) = sources.get(part) else {
                        return Err(refused("and its part has no `take` edge into it"));
                    };
                    match held.get(&(source.clone(), item)) {
                        Some(Held::Result) => {}
                        Some(Held::Taken) => return Err(refused("which was taken already")),
                        Some(Held::Stale) => {
                            return Err(refused(
                                "whose result was too old to be taken, with no result since",
                            ));
                        }
                        None => {
                            return Err(refused(
                                "which has no result of the part its `take` edge leaves",
                            ));
                        }
                    }
                    held.insert((source.clone(), item), Held::Taken);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// What in `entry` version 5 added, if anything: refused under an earlier header.
fn version_5(entry: &Entry) -> Option<&'static str> {
    if let crate::Change::Submit { graph, .. } = &entry.change {
        if graph.edges.iter().any(|e| e.take.is_some()) {
            return Some("a job's graph of version 4, an edge's `take` (`take`)");
        }
        if graph.edges.iter().any(|e| e.stale.is_some()) {
            return Some("a job's graph of version 4, an edge's staleness (`stale`)");
        }
        if graph.edges.iter().any(|e| e.version_of.is_some()) {
            return Some(
                "a job's graph of version 4, an edge of a weight's versions (`version_of`)",
            );
        }
        if graph.job.seed.is_some() {
            return Some("a job's graph of version 4, the job's seed (`seed`)");
        }
    }
    if let crate::Change::Step {
        version,
        seed,
        took,
        ..
    } = &entry.change
    {
        if *version != 0 {
            return Some("the version of the weights a step began under (`version`)");
        }
        if seed.is_some() {
            return Some("a step's item's seed (`seed`)");
        }
        if !took.is_empty() {
            return Some("the items whose results a step took (`took`)");
        }
    }
    let late = |r: &crate::Removal| matches!(r, crate::Removal::Late { .. });
    if (entry.record.candidates.iter())
        .any(|c| c.removed.as_ref().is_some_and(late) || c.left_out.iter().any(|(_, r)| late(r)))
        || entry.record.kept_off.values().flatten().any(late)
    {
        return Some("a copy left out as late (`late`)");
    }
    match (&entry.change, &entry.record.event) {
        (crate::Change::Weights { .. }, _) => Some("a weight's next version (`weights`)"),
        (crate::Change::WeightsGiven { .. }, _) => {
            Some("a weight's version given to a member (`weights_given`)")
        }
        (crate::Change::Stale { .. }, _) => Some("a result too old to be taken (`stale`)"),
        (_, crate::Event::Weights { .. }) => {
            Some("a record of a weight's next version (`weights`)")
        }
        (_, crate::Event::WeightsGiven { .. }) => {
            Some("a record of a weight's version given to a member (`weights_given`)")
        }
        (_, crate::Event::Stale { .. }) => {
            Some("a record of a result too old to be taken (`stale`)")
        }
        _ => None,
    }
}

/// What in `entry` version 4 added, if anything: refused under an earlier header.
fn version_4(entry: &Entry) -> Option<&'static str> {
    if matches!(entry.change, crate::Change::Step { settled: false, .. }) {
        return Some("a step not settled (`settled`)");
    }
    if matches!(entry.change, crate::Change::Submit { service: true, .. }) {
        return Some("a service (`service`)");
    }
    if matches!(entry.change, crate::Change::Ask { .. }) {
        return Some("items asked of a service (`ask`)");
    }
    if matches!(entry.record.event, crate::Event::Asked { .. }) {
        return Some("a record of items asked of a service (`asked`)");
    }
    if matches!(entry.change, crate::Change::Tick) {
        return Some("a run of the loop on the coordinator's timer (`tick`)");
    }
    if matches!(entry.record.event, crate::Event::Tick) {
        return Some("a record of a run on the coordinator's timer (`tick`)");
    }
    if !entry.record.kept_off.is_empty() {
        return Some("parts kept off devices before listing (`kept_off`)");
    }
    let alone = |r: &crate::Removal| matches!(r, crate::Removal::Alone { .. });
    if entry
        .record
        .candidates
        .iter()
        .any(|c| c.removed.as_ref().is_some_and(alone) || c.left_out.iter().any(|(_, r)| alone(r)))
    {
        return Some("a group too large for a device alone (`alone`)");
    }
    let squeeze = |m: &crate::Move| matches!(m, crate::Move::Squeeze { .. });
    if entry
        .record
        .candidates
        .iter()
        .any(|c| c.moves.iter().any(squeeze))
    {
        return Some("a candidate that takes copies off a running job (`squeeze`)");
    }
    if entry
        .record
        .candidates
        .iter()
        .any(|c| c.moves.contains(&crate::Move::Stop))
    {
        return Some("a candidate that stops a running job (`stop`)");
    }
    if entry.record.candidates.iter().any(|c| !c.shares.is_empty()) {
        return Some("a candidate's figures where jobs share a device (`shares`)");
    }
    if entry.record.trials.iter().any(|t| !t.slowed.is_empty()) {
        return Some("the end of a share's trial (`slowed`)");
    }
    if !entry.record.fetch_ahead.is_empty() {
        return Some("a fetch ahead of a move (`fetch_ahead`)");
    }
    if matches!(entry.change, crate::Change::Fetched { .. }) {
        return Some("blobs fetched ahead of a move (`fetched`)");
    }
    if matches!(entry.record.event, crate::Event::Fetched { .. }) {
        return Some("a record of blobs fetched ahead of a move (`fetched`)");
    }
    if (entry.record.candidates.iter()).any(|c| c.arrangements.iter().any(|a| !a.counts.is_empty()))
    {
        return Some("more than one copy of a part on a device (`counts`)");
    }
    if matches!(entry.change, crate::Change::Step { copy: 1.., .. }) {
        return Some("a step of a copy after the first on its device (`copy`)");
    }
    if matches!(entry.change, crate::Change::Step { sent: 1.., .. }) {
        return Some("the bytes a step sent to other members (`sent`)");
    }
    if let crate::Change::Submit { graph, .. } = &entry.change
        && graph.parts.iter().any(|p| p.with.is_some())
    {
        return Some("a job with state, a part with a `with` (`with`)");
    }
    if matches!(entry.change, crate::Change::State { .. }) {
        return Some("a part's state written (`state`)");
    }
    if matches!(entry.record.event, crate::Event::State { .. }) {
        return Some("a record of a part's state written (`state`)");
    }
    if entry.record.candidates.iter().any(|c| !c.rates.is_empty()) {
        return Some("the rates a chosen candidate promised (`rates`)");
    }
    if !entry.record.lost.is_empty() {
        return Some("a job with state ended for a place it lost (`lost`)");
    }
    let stateful = |r: &crate::Removal| matches!(r, crate::Removal::Stateful { .. });
    if (entry.record.candidates.iter()).any(|c| {
        c.removed.as_ref().is_some_and(stateful) || c.left_out.iter().any(|(_, r)| stateful(r))
    }) {
        return Some("a candidate removed for a job's state (`stateful`)");
    }
    None
}

/// What in `entry` version 3 added, if anything: refused under an earlier header.
fn version_3(entry: &Entry) -> Option<&'static str> {
    let reported = match &entry.change {
        crate::Change::Join { member, .. } => member.as_ref(),
        crate::Change::Report { member } => Some(member),
        _ => None,
    };
    if reported.is_some_and(|m| m.units.is_some()) {
        return Some("the units a member carries (`units`)");
    }
    let unit = |r: &crate::Removal| matches!(r, crate::Removal::Unit { .. });
    if entry
        .record
        .candidates
        .iter()
        .any(|c| c.removed.as_ref().is_some_and(unit) || c.left_out.iter().any(|(_, r)| unit(r)))
    {
        return Some("a candidate removed for a unit its member does not carry (`unit`)");
    }
    if entry
        .record
        .candidates
        .iter()
        .any(|c| !c.moved.is_empty() || c.moves.contains(&crate::Move::Migrate))
    {
        return Some("a candidate that moves a running job (`moved`, `migrate`)");
    }
    if entry.record.candidates.iter().any(|c| {
        matches!(c.removed, Some(crate::Removal::Trial { .. }))
            || c.left_out
                .iter()
                .any(|(_, r)| matches!(r, crate::Removal::Trial { .. }))
    }) {
        return Some("a candidate removed for a trial too dear (`trial`)");
    }
    if !entry.record.trials.is_empty() {
        return Some("the end of a move's trial (`trials`)");
    }
    match &entry.change {
        crate::Change::Submit { items, .. } if !items.is_empty() => Some("a submission's `items`"),
        crate::Change::Ended { .. } => Some("the end of a lease (`ended`)"),
        crate::Change::GiveUp { .. } => Some("a device given up for a need (`give_up`)"),
        crate::Change::Report { .. } => Some("a member's report (`report`)"),
        crate::Change::Step { .. } => Some("a step a part ran (`step`)"),
        crate::Change::Result { .. } => Some("a result counted (`result`)"),
        crate::Change::Done { .. } => Some("a job done (`done`)"),
        crate::Change::Failed { .. } => Some("a job a part of which failed (`failed`)"),
        crate::Change::Dropped { .. } => Some("blobs a member held above its trust (`dropped`)"),
        crate::Change::Differs { .. } => Some("what a member runs, against the ledger (`differs`)"),
        _ => match &entry.record.event {
            crate::Event::GivenUp { .. } => Some("a record of a device given up (`given_up`)"),
            crate::Event::Reported { .. } => Some("a record of a member's report (`reported`)"),
            crate::Event::LeaseEnded { .. } => {
                Some("a record of the end of a lease (`lease_ended`)")
            }
            crate::Event::Step { .. } => Some("a record of a step (`step`)"),
            crate::Event::Result { .. } => Some("a record of a result (`result`)"),
            crate::Event::Done { .. } => Some("a record of a job done (`done`)"),
            crate::Event::Failed { .. } => Some("a record of a job failed (`failed`)"),
            crate::Event::Dropped { .. } => Some("a record of blobs dropped (`dropped`)"),
            crate::Event::Differs { .. } => {
                Some("a record of what a member runs, against the ledger (`differs`)")
            }
            _ => None,
        },
    }
}

/// The JSON Schema (draft 2020-12) of one line of a ledger, header or entry, as text with a
/// final newline: generated from the types a line is read into, with the header's `format` and
/// `version` as constants, unknown fields refused, and no `null` anywhere.
pub fn ledger_schema() -> String {
    let generator = schemars::generate::SchemaSettings::draft2020_12().into_generator();
    let mut schema = generator.into_root_schema_for::<Line>().to_value();
    strip_null(&mut schema);
    let root = schema
        .as_object_mut()
        .expect("a schema for an enum is an object");
    root.insert(
        "title".into(),
        format!("{LEDGER_FORMAT}, version {LEDGER_VERSION}: one line").into(),
    );
    let header = root
        .get_mut("$defs")
        .and_then(|d| d.get_mut("Header"))
        .and_then(Value::as_object_mut)
        .expect("the header has a definition");
    let properties = header
        .get_mut("properties")
        .and_then(Value::as_object_mut)
        .expect("a struct's schema has properties");
    properties.insert(
        "format".into(),
        serde_json::json!({ "const": LEDGER_FORMAT }),
    );
    properties.insert(
        "version".into(),
        serde_json::json!({ "const": LEDGER_VERSION }),
    );
    let required = header
        .get_mut("required")
        .and_then(Value::as_array_mut)
        .expect("a header has required fields");
    required.insert(0, "version".into());
    required.insert(0, "format".into());
    let mut text = serde_json::to_string_pretty(&schema).expect("a schema serialises");
    text.push('\n');
    text
}
