//! A service: a job with no end of its own, whose items are asked of it while it runs, each ask
//! held by the key its asker chose.

mod common;

use common::*;
use mag_by::{Backend, Change, Dtype, Event, Graph, InputItems, Mark, Place};
use mag_mortar::{ChangeError, Pool};

/// `serve`: one atomic part `f` of the unit `u`, from the input `x` to the job's results.
fn serve() -> Graph {
    job(
        "serve",
        1,
        vec![input("x", Outside)],
        vec![part("f", "u", Mark::Atomic, 1)],
        vec![edge("x", Some("f")), edge("f", None)],
    )
}

/// `n` items of the input `x`, their hashes after `tag`.
fn items(tag: &str, n: usize) -> Vec<InputItems> {
    vec![InputItems {
        input: "x".into(),
        dtype: Dtype::Bf16,
        shape: vec![1],
        items: (0..n).map(|k| format!("sha256:{tag}{k:03}")).collect(),
    }]
}

fn ask(key: &str, items: Vec<InputItems>, interactive: bool) -> Change {
    Change::Ask {
        job: "serve".into(),
        key: key.into(),
        items,
        interactive,
    }
}

/// A pool of `a/0` alone, with the service `serve` placed on it, handed `handed` items.
fn pool(handed: usize) -> Pool {
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.1)])],
    );
    pool.apply(
        Change::Submit {
            graph: serve(),
            stamp: Stamp::default(),
            items: if handed > 0 {
                items("h", handed)
            } else {
                vec![]
            },
            service: true,
        },
        1.0,
    )
    .unwrap();
    assert_eq!(
        pool.arrangement("serve").unwrap().places,
        [Place::On(device("a", 0))]
    );
    pool
}

#[test]
fn items_asked_of_a_service_are_numbered_on_from_its_items_and_held_by_key() {
    let mut pool = pool(3);
    assert!(pool.is_service("serve"));
    let first_entry = pool.ledger().entries.len();
    let record = pool.apply(ask("first", items("a", 2), false), 2.0).unwrap();
    assert_eq!(
        record.event,
        Event::Asked {
            job: "serve".into(),
            key: "first".into(),
            first: 3,
            count: 2,
        }
    );
    assert!(record.candidates.is_empty() && record.chosen.is_none());
    let record = pool.apply(ask("second", items("b", 1), true), 3.0).unwrap();
    assert!(matches!(
        record.event,
        Event::Asked {
            first: 5,
            count: 1,
            ..
        }
    ));
    // Each key gives its ask back: what the door answers the same ask asked again with, once
    // the ask's entry, at the place given, is synced.
    let (first, held, interactive, entry) = pool.asked("serve", "first").unwrap();
    assert_eq!(
        (first, held, interactive, entry),
        (3, &items("a", 2)[..], false, first_entry)
    );
    assert!(matches!(
        pool.ledger().entries[entry].change,
        Change::Ask { ref key, .. } if key == "first"
    ));
    let (.., interactive, entry) = pool.asked("serve", "second").unwrap();
    assert!(interactive);
    assert_eq!(entry, first_entry + 1);
    assert_eq!(pool.asked("serve", "third"), None);
    // A key held is refused, whatever it asks, and the pool is unchanged.
    let entries = pool.ledger().entries.len();
    assert_eq!(
        pool.apply(ask("first", items("a", 2), false), 4.0)
            .unwrap_err(),
        ChangeError::KeyHeld {
            job: "serve".into(),
            key: "first".into()
        }
    );
    assert_eq!(pool.ledger().entries.len(), entries);
    // A service has no end the pool knows: its description says no items left.
    let replayed = Pool::replay(pool.ledger()).unwrap();
    assert_eq!(replayed.ledger(), pool.ledger());
    assert_eq!(replayed.asked("serve", "second").unwrap().0, 5);
}

#[test]
fn a_service_handed_no_items_takes_asks_from_item_0() {
    let mut pool = pool(0);
    let record = pool.apply(ask("k", items("a", 4), false), 2.0).unwrap();
    assert!(matches!(
        record.event,
        Event::Asked {
            first: 0,
            count: 4,
            ..
        }
    ));
}

#[test]
fn a_job_that_is_not_a_service_takes_no_ask_handed_items_or_not() {
    for handed in [0, 3] {
        let mut pool = Pool::new(
            vec![member("a", Owner)],
            vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.1)])],
        );
        let mut submit = submit_items(serve(), handed);
        if let Change::Submit { service, .. } = &mut submit {
            assert!(!*service);
        }
        pool.apply(submit, 1.0).unwrap();
        assert!(!pool.is_service("serve"));
        assert_eq!(
            pool.apply(ask("k", items("a", 1), false), 2.0).unwrap_err(),
            ChangeError::NotService {
                job: "serve".into()
            }
        );
    }
    let mut pool = pool(0);
    let mut asked = ask("k", items("a", 1), false);
    if let Change::Ask { job, .. } = &mut asked {
        *job = "other".into();
    }
    assert_eq!(
        pool.apply(asked, 2.0).unwrap_err(),
        ChangeError::NoJob {
            job: "other".into()
        }
    );
}

#[test]
fn items_asked_must_be_some_of_each_input_as_many_of_each() {
    let mut pool = pool(0);
    let mut two = items("a", 2);
    two.push(InputItems {
        input: "x".into(),
        ..items("b", 2).remove(0)
    });
    let mut other = items("a", 1);
    other[0].input = "y".into();
    for (asked, why) in [
        (vec![], "no items of the input `x`"),
        (items("a", 0), "no item"),
        (two, "the input `x` is named twice"),
        ([items("a", 1), other].concat(), "the job has no input `y`"),
    ] {
        assert_eq!(
            pool.apply(ask("k", asked, false), 2.0).unwrap_err(),
            ChangeError::Asked { reason: why.into() }
        );
    }
    assert_eq!(pool.ledger().entries.len(), 1);
}

#[test]
fn a_pool_following_an_older_ledger_takes_a_services_asks_again_in_order() {
    let mut pool = pool(2);
    pool.apply(ask("one", items("a", 3), false), 2.0).unwrap();
    pool.apply(ask("two", items("b", 1), true), 3.0).unwrap();
    let (follower, refused) = Pool::follow(pool.ledger(), "sha256:old", 10.0);
    assert!(refused.is_empty());
    assert!(follower.is_service("serve"));
    assert_eq!(follower.asked("serve", "one").unwrap().0, 2);
    let (first, held, interactive, entry) = follower.asked("serve", "two").unwrap();
    assert_eq!((first, held, interactive), (5, &items("b", 1)[..], true));
    // Its place is in the follower's own ledger, which wrote it again.
    assert!(matches!(
        follower.ledger().entries[entry].change,
        Change::Ask { ref key, .. } if key == "two"
    ));
    // An ended service's asks are not carried.
    pool.apply(
        Change::End {
            job: "serve".into(),
        },
        4.0,
    )
    .unwrap();
    let (follower, _) = Pool::follow(pool.ledger(), "sha256:old", 10.0);
    assert!(follower.ledger().entries.is_empty());
}
