//! What M-2's acceptance reads of a finished run of the loop: its ledger, read through mag-by's
//! reader, and the learner's results as the door writes them out (`door result JOB DIR`, one
//! file `learn-ITEM.safetensors` an item, each one row of `pool::Learned`).
//!
//! One JSON line a finding, on standard output, each an object of one key, its kind:
//!
//! - `rollout`, each item taken: the version and seed its rollout ran under and the device, as
//!   the ledger's step of `rollout` names them, the learner's step that took it and its
//!   staleness there, the versions between, and `over`, whether it was taken older than the
//!   edge's `stale`; `agrees`, whether the learner's row names the same version, seed and step.
//! - `weights_given`, each member and version: how many times the coordinator gave the member
//!   every byte of it, and `over`, whether more than once.
//! - `gaps`, each pair of a rollout's device and the learner's: the count of tokens, the mean,
//!   p50, p90, p99 and the largest of `|rollout's log-probability - learner's|`, the learner's
//!   under the rollout's version, and the NaNs, which no figure counts.
//! - `throughput`, each device that ran rollouts and `total`: the tokens sampled in the rollouts
//!   taken, the seconds its steps of them took, the span from its first step's beginning to its
//!   last step's line, and the tokens a second over each.
//! - `again`, each item whose rollout ran more than once: its steps, those written stale, those
//!   lost (neither taken nor stale: its member left, or the step's result never came), and its
//!   results and takes, each 1 when it is counted once.
//! - `learner`, each step of the learner: its device, the items it took, its seconds, its loss
//!   and reward, and its seconds and groups scored under older versions.
//! - `summary`: the counts and whether each of M-2's checks holds.
//!
//! A short table of the same follows on standard error.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use mag_by::{Change, DeviceId, Graph};
use serde_json::json;

use crate::pool::Learned;

/// A device as the report names it: `member/index`.
fn name(d: &DeviceId) -> String {
    format!("{}/{}", d.member, d.index)
}

/// A rollout's step, as its line says it.
struct Roll {
    item: u64,
    device: DeviceId,
    version: u64,
    seed: Option<u64>,
    seconds: f64,
    at: f64,
    line: usize,
}

/// A learner's step, as its line says it.
struct Step {
    step: u64,
    device: DeviceId,
    took: Vec<u64>,
    seconds: f64,
}

/// The `p` quantile of `sorted`, by nearest rank; 0 of none.
fn quantile(sorted: &[f32], p: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (p * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// A figure as JSON: a number, or `"nan"`, which JSON has no number for.
fn number(v: f64) -> serde_json::Value {
    match v.is_finite() {
        true => json!(v),
        false => json!(format!("{v}")),
    }
}

/// The gaps' figures.
fn figures(gaps: &mut Vec<f32>) -> serde_json::Value {
    let nan = gaps.iter().filter(|g| g.is_nan()).count();
    gaps.retain(|g| !g.is_nan());
    gaps.sort_by(f32::total_cmp);
    let mean = gaps.iter().map(|&g| g as f64).sum::<f64>() / gaps.len().max(1) as f64;
    json!({
        "count": gaps.len(),
        "mean": number(mean),
        "p50": quantile(gaps, 0.5),
        "p90": quantile(gaps, 0.9),
        "p99": quantile(gaps, 0.99),
        "max": gaps.last().copied().unwrap_or(0.0),
        "nan": nan,
    })
}

/// The learner's rows in `dir`, by item: each file `PART-ITEM.safetensors` of the part `part`.
fn rows(dir: &Path, part: &str) -> Result<BTreeMap<u64, Learned>, String> {
    let mut rows = BTreeMap::new();
    let prefix = format!("{part}-");
    for entry in std::fs::read_dir(dir).map_err(|e| format!("{dir:?}: {e}"))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        let file = path.file_name().unwrap_or_default().to_string_lossy();
        let Some(item) = (file.strip_prefix(&prefix))
            .and_then(|f| f.strip_suffix(".safetensors"))
            .and_then(|i| i.parse::<u64>().ok())
        else {
            continue;
        };
        let bytes = std::fs::read(&path).map_err(|e| format!("{path:?}: {e}"))?;
        let read = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| e.to_string())?;
        let (_, view) = (read.tensors().into_iter().next()).ok_or(format!("{path:?}: empty"))?;
        let values: Vec<f32> = (view.data().as_chunks::<4>().0.iter())
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        rows.insert(
            item,
            Learned::from_row(&values).map_err(|e| format!("{path:?}: {e}"))?,
        );
    }
    Ok(rows)
}

/// The report of the job `job` in the ledger `ledger`, its learner's results in `results`, or
/// of the last job with a learner where `job` is `None`: its lines, and whether every check
/// holds.
pub fn report(
    ledger: &Path,
    results: &Path,
    job: Option<&str>,
) -> Result<(Vec<serde_json::Value>, bool), String> {
    let text = std::fs::read_to_string(ledger).map_err(|e| format!("{ledger:?}: {e}"))?;
    let read = mag_by::Ledger::from_lines(&text).map_err(|e| format!("{ledger:?}: {e}"))?;
    let entries = &read.ledger.entries;
    let graph: &Graph = (entries.iter().rev())
        .find_map(|e| match &e.change {
            Change::Submit { graph, .. }
                if job.is_none_or(|j| graph.job.name == j)
                    && graph.edges.iter().any(|e| e.take.is_some()) =>
            {
                Some(graph)
            }
            _ => None,
        })
        .ok_or("no job of a loop submitted in the ledger")?;
    let job = graph.job.name.as_str();
    let take = (graph.edges.iter().find(|e| e.take.is_some())).expect("found by its take");
    let (source, learner) = (take.from.as_str(), take.to.as_deref().unwrap_or_default());
    let stale = u64::from(take.stale.unwrap_or(u32::MAX));
    let mut rolls: Vec<Roll> = Vec::new();
    let mut steps: Vec<Step> = Vec::new();
    // Each result of the source, as taken: the item, its member and its line.
    let mut taken: Vec<(u64, String, usize)> = Vec::new();
    let mut stales: BTreeMap<u64, usize> = BTreeMap::new();
    let mut given: BTreeMap<(String, u64), usize> = BTreeMap::new();
    let mut done = false;
    for (line, e) in entries.iter().enumerate() {
        match &e.change {
            Change::Step {
                job: j,
                part,
                item,
                device,
                seconds,
                version,
                seed,
                took,
                ..
            } if j == job => {
                if part == source {
                    rolls.push(Roll {
                        item: *item,
                        device: device.clone(),
                        version: *version,
                        seed: *seed,
                        seconds: *seconds,
                        at: e.at,
                        line,
                    });
                } else if part == learner {
                    steps.push(Step {
                        step: *item,
                        device: device.clone(),
                        took: took.clone(),
                        seconds: *seconds,
                    });
                }
            }
            Change::Result {
                job: j,
                part,
                item,
                member,
                ..
            } if j == job && part == source => taken.push((*item, member.clone(), line)),
            Change::Stale {
                job: j, part, item, ..
            } if j == job && part == source => *stales.entry(*item).or_default() += 1,
            Change::WeightsGiven {
                job: j,
                version,
                member,
                ..
            } if j == job => *given.entry((member.clone(), *version)).or_default() += 1,
            Change::Done { job: j } if j == job => done = true,
            _ => {}
        }
    }
    let rows = rows(results, learner)?;
    let mut out = Vec::new();
    let mut ok = done;
    // (1) Each rollout taken: its step, the learner's step that took it, its staleness.
    let took_by: BTreeMap<u64, Vec<&Step>> = steps.iter().fold(BTreeMap::new(), |mut m, s| {
        for &i in &s.took {
            m.entry(i).or_insert_with(Vec::new).push(s);
        }
        m
    });
    let mut pairs: BTreeMap<(String, String), Vec<f32>> = BTreeMap::new();
    let mut devices: BTreeMap<String, (usize, u64, f64, f64, f64)> = BTreeMap::new();
    let (mut over, mut disagree) = (0usize, 0usize);
    for (item, member, line) in &taken {
        let row = rows.get(item);
        let roll = (rolls.iter().rev())
            .filter(|r| r.item == *item && r.device.member == *member && r.line < *line)
            .find(|r| row.is_none_or(|row| row.version == r.version));
        let by = took_by.get(item).and_then(|s| s.first());
        let (Some(roll), Some(by)) = (roll, by) else {
            out.push(json!({ "rollout": { "item": item, "member": member, "found": false } }));
            ok = false;
            continue;
        };
        let staleness = by.step.saturating_sub(roll.version);
        let is_over = staleness > stale;
        over += usize::from(is_over);
        let seed_ok = roll.seed == graph.job.seed.map(|s| mag_by::item_seed(s, *item));
        let agrees = row.is_some_and(|row| {
            row.version == roll.version && Some(row.seed) == roll.seed && row.step == by.step
        });
        disagree += usize::from(!agrees || !seed_ok);
        out.push(json!({ "rollout": {
            "item": item,
            "version": roll.version,
            "seed": roll.seed,
            "seed_is_the_item_s": seed_ok,
            "device": name(&roll.device),
            "learner_step": by.step,
            "staleness": staleness,
            "over": is_over,
            "agrees": agrees,
        }}));
        if let Some(row) = row {
            (pairs
                .entry((name(&roll.device), name(&by.device)))
                .or_default())
            .extend_from_slice(&row.gaps);
            let d = devices
                .entry(name(&roll.device))
                .or_insert((0, 0, 0.0, f64::MAX, 0.0));
            d.0 += 1;
            d.1 += row.tokens as u64;
            d.2 += roll.seconds;
            d.3 = d.3.min(roll.at - roll.seconds);
            d.4 = d.4.max(roll.at);
        }
    }
    // (2) Each version given each member, once at most.
    let mut given_over = 0usize;
    for ((member, version), count) in &given {
        given_over += usize::from(*count > 1);
        out.push(json!({ "weights_given": {
            "member": member, "version": version, "count": count, "over": *count > 1,
        }}));
    }
    // (3) The gaps by pair of devices.
    for ((rollout, on), gaps) in &mut pairs {
        let mut line = figures(gaps);
        line["rollout"] = json!(rollout);
        line["learner"] = json!(on);
        out.push(json!({ "gaps": line }));
    }
    // (4) The rollouts' throughput, each device's and the run's.
    let mut total = (0usize, 0u64, 0f64, f64::MAX, 0f64);
    for (device, &(n, tokens, busy, first, last)) in &devices {
        total = (
            total.0 + n,
            total.1 + tokens,
            total.2 + busy,
            total.3.min(first),
            total.4.max(last),
        );
        out.push(throughput(device, n, tokens, busy, last - first));
    }
    out.push(throughput(
        "total",
        total.0,
        total.1,
        total.2,
        total.4 - total.3,
    ));
    // (5) The items run again, each counted once.
    let mut results: BTreeMap<u64, usize> = BTreeMap::new();
    for (item, ..) in &taken {
        *results.entry(*item).or_default() += 1;
    }
    let ran: BTreeMap<u64, usize> = rolls.iter().fold(BTreeMap::new(), |mut m, r| {
        *m.entry(r.item).or_default() += 1;
        m
    });
    let (mut again, mut lost, mut twice) = (0usize, 0usize, 0usize);
    let items: BTreeSet<u64> = ran.keys().chain(results.keys()).copied().collect();
    for item in &items {
        let r = results.get(item).copied().unwrap_or(0);
        let t = took_by.get(item).map_or(0, |s| s.len());
        twice += usize::from(r != 1 || t != 1);
        let n = ran.get(item).copied().unwrap_or(0);
        if n > 1 {
            again += 1;
            let s = stales.get(item).copied().unwrap_or(0);
            let l = n.saturating_sub(1 + s);
            lost += l;
            out.push(json!({ "again": {
                "item": item, "steps": n, "stale": s, "lost": l, "results": r, "taken": t,
            }}));
        }
    }
    // The learner's steps.
    for s in &steps {
        let row = s.took.iter().find_map(|i| rows.get(i));
        out.push(json!({ "learner": {
            "step": s.step,
            "device": name(&s.device),
            "took": s.took,
            "seconds": s.seconds,
            "loss": row.map(|r| number(r.step_loss as f64)),
            "reward": row.map(|r| r.step_reward),
            "older_groups": row.map(|r| r.older_groups),
            "older_seconds": row.map(|r| r.older_seconds),
            "held_seconds": row.map(|r| r.held_seconds),
        }}));
    }
    ok &= over == 0 && given_over == 0 && twice == 0 && disagree == 0;
    ok &= rows.len() == taken.len();
    out.push(json!({ "summary": {
        "job": job,
        "done": done,
        "items": items.len(),
        "taken": taken.len(),
        "rows": rows.len(),
        "learner_steps": steps.len(),
        "stale": stale,
        "taken_over_the_bound": over,
        "versions_given_twice": given_over,
        "items_not_counted_once": twice,
        "disagreeing": disagree,
        "run_again": again,
        "written_stale": stales.values().sum::<usize>(),
        "lost": lost,
        "holds": ok,
    }}));
    Ok((out, ok))
}

fn throughput(device: &str, n: usize, tokens: u64, busy: f64, span: f64) -> serde_json::Value {
    json!({ "throughput": {
        "device": device,
        "rollouts": n,
        "tokens": tokens,
        "seconds": busy,
        "tokens_per_second": number(tokens as f64 / busy),
        "span": span,
        "tokens_per_second_over_the_span": number(tokens as f64 / span),
    }})
}

/// The report's short table, of its lines.
pub fn table(lines: &[serde_json::Value]) -> String {
    let mut t = String::new();
    let f = |v: &serde_json::Value| match v.as_f64() {
        Some(x) => format!("{x:.3e}"),
        None => v.to_string(),
    };
    for l in lines {
        if let Some(g) = l.get("gaps") {
            t += &format!(
                "gaps {} -> {}: {} tokens, mean {}, p50 {}, p90 {}, p99 {}, max {}, NaN {}\n",
                g["rollout"].as_str().unwrap_or_default(),
                g["learner"].as_str().unwrap_or_default(),
                g["count"],
                f(&g["mean"]),
                f(&g["p50"]),
                f(&g["p90"]),
                f(&g["p99"]),
                f(&g["max"]),
                g["nan"]
            );
        }
        if let Some(r) = l.get("throughput") {
            t += &format!(
                "throughput {}: {} rollouts, {} tokens, {:.1} tokens/s over its steps' seconds, \
                 {:.1} over the span\n",
                r["device"].as_str().unwrap_or_default(),
                r["rollouts"],
                r["tokens"],
                r["tokens_per_second"].as_f64().unwrap_or(f64::NAN),
                r["tokens_per_second_over_the_span"]
                    .as_f64()
                    .unwrap_or(f64::NAN),
            );
        }
        if let Some(s) = l.get("summary") {
            t += &format!(
                "{}: {} items, {} taken, {} learner steps; over the bound of {}: {}; versions \
                 given twice: {}; not counted once: {}; run again {} ({} stale, {} lost); holds: \
                 {}\n",
                s["job"].as_str().unwrap_or_default(),
                s["items"],
                s["taken"],
                s["learner_steps"],
                s["stale"],
                s["taken_over_the_bound"],
                s["versions_given_twice"],
                s["items_not_counted_once"],
                s["run_again"],
                s["written_stale"],
                s["lost"],
                s["holds"]
            );
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::quantile;

    #[test]
    fn quantiles_are_by_nearest_rank() {
        let v: Vec<f32> = (1..=100).map(|i| i as f32).collect();
        assert_eq!(quantile(&v, 0.5), 50.0);
        assert_eq!(quantile(&v, 0.9), 90.0);
        assert_eq!(quantile(&v, 0.99), 99.0);
        assert_eq!(quantile(&v[..1], 0.99), 1.0);
        assert_eq!(quantile(&[], 0.5), 0.0);
    }
}
