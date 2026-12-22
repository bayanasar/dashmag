//! A change the pool refuses leaves it as it was, whatever the change's time would have ended: no
//! entry says it, so a pool replayed from the ledger never hears of it. Told past the deadline of a
//! job's trial, a refused submission ended the trial, and the ledger replayed no more.

mod common;

use common::*;
use mag_by::{Backend, Change, Graph, InputItems, Mark, Refusal};
use mag_mortar::{ChangeError, Pool, TRIAL_DEADLINE};

/// A job of one replicable part `p` of `unit_name`, of 2 GiB, its items on the input `x`.
fn plain(name: &str, unit_name: &str) -> Graph {
    job(
        name,
        1,
        vec![input("x", Owner)],
        vec![part("p", unit_name, Mark::Replicable, 2)],
        vec![edge("x", Some("p")), edge("p", None)],
    )
}

/// Two items on the input `name` asked of `job` under `key`.
fn ask(job: &str, key: &str, name: &str) -> Change {
    Change::Ask {
        job: job.into(),
        key: key.into(),
        items: vec![InputItems {
            input: name.into(),
            dtype: mag_by::Dtype::Bf16,
            shape: vec![1],
            items: vec!["sha256:0".into(), "sha256:1".into()],
        }],
        interactive: false,
    }
}

/// A pool where `j`, on `a`, was spread as `b` joined onto it, a device of a twentieth of `a`'s
/// speed, and so is on trial; and a time past that trial's deadline. The service `serve`, on a
/// device of its own, holds an ask of the key `held`. `l` fits only a learner, and `o`, trusted
/// at outside, only its rollouts.
fn on_trial() -> (Pool, f64) {
    let only = |name: &str, trust, unit_name: &str| mag_by::Member {
        units: Some(vec![unit(unit_name)]),
        ..member(name, trust)
    };
    let device_of = |name: &str, gib, unit_name: &str, seconds| {
        offer(device(name, 0), Backend::Cuda, gib, &[(unit_name, seconds)])
    };
    let mut pool = Pool::new(
        vec![
            only("a", Owner, "u"),
            only("l", Owner, "learn"),
            only("o", Outside, "roll"),
            only("s", Owner, "v"),
        ],
        vec![
            device_of("a", 2, "u", 1.0),
            device_of("l", 6, "learn", 0.5),
            device_of("o", 2, "roll", 1.0),
            device_of("s", 2, "v", 1.0),
        ],
    );
    pool.apply(submit_items(plain("j", "u"), 100_000), 0.0)
        .unwrap();
    let mut serve = submit_items(plain("serve", "v"), 0);
    if let Change::Submit { service, items, .. } = &mut serve {
        *service = true;
        items.clear();
    }
    pool.apply(serve, 1.0).unwrap();
    pool.apply(ask("serve", "held", "x"), 2.0).unwrap();
    let record = pool
        .join(
            Some(only("b", Owner, "u")),
            device_of("b", 2, "u", 20.0),
            10.0,
        )
        .unwrap();
    let chosen = &record.candidates[record.chosen.expect("`b` is taken")];
    let seconds = chosen.moved[0].trial_seconds.expect("on trial");
    (pool, 10.0 + TRIAL_DEADLINE * seconds + 1.0)
}

/// Each refusal the pool has, told past the trial's deadline: the pool after it is the pool before
/// it, all it keeps the same. The trial ends on the next change that is taken, whose entry says
/// so, and the ledger replays to the same.
#[test]
fn a_change_refused_past_a_trial_s_deadline_leaves_the_pool_as_it_was() {
    let (pool, late) = on_trial();
    let stamped = |stamp: Stamp| {
        let mut change = submit_items(plain("new", "u"), 1);
        if let Change::Submit { stamp: s, .. } = &mut change {
            *s = stamp;
        }
        change
    };
    let mut nothing = plain("new", "u");
    nothing.job.priority = 0;
    let looped = || rollout_and_learn("rl", (4, 2), (2, 6));
    let mut endless = submit_items(looped(), 1);
    if let Change::Submit { items, .. } = &mut endless {
        items.clear();
    }
    // What only `learn` reads is kept at owner, and so are the versions it gives `rollout`, whose
    // one device is trusted at outside.
    let mut untrusted = looped();
    untrusted.inputs[0].keep = Outside;
    untrusted.inputs.push(input("reward", Owner));
    untrusted.edges.push(edge("reward", Some("learn")));
    let no_job = || ChangeError::NoJob { job: "none".into() };
    let refusals = [
        (
            submit_items(nothing, 1),
            ChangeError::Graph(Refusal::ZeroPriority),
        ),
        (
            stamped(Stamp {
                priority_ceiling: Some(0),
                ..Stamp::default()
            }),
            ChangeError::ZeroCeiling,
        ),
        (
            stamped(Stamp {
                devices: Some(vec![]),
                ..Stamp::default()
            }),
            ChangeError::NoDevices,
        ),
        (
            submit_items(plain("j", "u"), 1),
            ChangeError::Duplicate { job: "j".into() },
        ),
        (
            endless,
            ChangeError::StatefulWithoutEnd { job: "rl".into() },
        ),
        (
            submit_items(untrusted, 1),
            ChangeError::VersionsUntrusted {
                job: "rl".into(),
                part: "rollout".into(),
                keep: Owner,
            },
        ),
        (ask("none", "new", "x"), no_job()),
        (
            ask("j", "new", "x"),
            ChangeError::NotService { job: "j".into() },
        ),
        (
            ask("serve", "held", "x"),
            ChangeError::KeyHeld {
                job: "serve".into(),
                key: "held".into(),
            },
        ),
        (
            ask("serve", "new", "y"),
            ChangeError::Asked {
                reason: "no items of the input `x`".into(),
            },
        ),
        (Change::End { job: "none".into() }, no_job()),
        (Change::Done { job: "none".into() }, no_job()),
    ];
    let was = format!("{pool:?}");
    for (change, why) in refusals {
        let mut told = pool.clone();
        let refused = told.apply(change, late);
        assert_eq!(refused.unwrap_err(), why);
        assert!(
            format!("{told:?}") == was,
            "refused, yet the pool changed: {why}"
        );
        let record = told.apply(Change::Tick, late + 1.0).unwrap();
        assert_eq!(record.trials.len(), 1, "after: {why}");
        let replayed = Pool::replay(told.ledger()).unwrap_or_else(|e| panic!("{why}: {e}"));
        assert_eq!(replayed.ledger(), told.ledger(), "after: {why}");
    }
    let mut told = pool.clone();
    assert_eq!(
        told.apply(Change::Tick, f64::NAN).unwrap_err(),
        ChangeError::Time
    );
    assert!(format!("{told:?}") == was);
}

/// A submission or an ask the pool takes past the trial's deadline ends the trial, as any change
/// does: its own entry says so, and the ledger replays to the same.
#[test]
fn a_submission_or_an_ask_taken_past_a_trial_s_deadline_ends_it_in_its_own_entry() {
    let (pool, late) = on_trial();
    for change in [submit_items(plain("new", "u"), 1), ask("serve", "new", "x")] {
        let mut told = pool.clone();
        let record = told.apply(change, late).unwrap();
        let ended: Vec<&str> = record.trials.iter().map(|t| t.job.as_str()).collect();
        assert_eq!(ended, ["j"], "{:?}", record.event);
        assert_eq!(Pool::replay(told.ledger()).unwrap().ledger(), told.ledger());
    }
}
