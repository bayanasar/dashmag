# What is proved about a job's queue

A pool runs the items of a part on several copies at once. The coordinator's
queue (`crates/mag-mar/src/queue.rs`) decides which copy is given which item.
Should it forget one, the job never ends; and that takes an unlucky order of
words from several machines, which a test seldom meets.

This directory holds a model of the queue in [Lean](https://lean-lang.org) and
proofs of what it can never do, in whatever order the words come.

## What is proved

The exact claims are in [`Spec/Statements.lean`](Spec/Statements.lean), under
the names given here.

1. **Nothing is lost** (`NothingLost`). Every item that wants a result is free
   or out, never both, and is there once. No other item is there.
2. **What is out is out to somebody** (`OutToACopy`): to one copy at the least,
   and only to copies of the arrangement there is now.
3. **And they know it** (`OutKnowingly`). An item is out to a copy only once
   the copy was told so, or said so itself. A copy is never told nothing.
4. **No pull is forgotten** (`PullsKept`). Until the next arrangement, a copy
   that pulls is given items, or its pull is held.
5. **None waits for nothing** (`HeldForAReason`). Once the pulls held are
   answered, each that is held still has a reason of its own: as many items are
   out as may be; or out to that copy; or none is free, and it has one to run
   or there is none it may take over. So where items are free, one of the two
   limits holds it back (`NoneWaitsBesideFreeItems`).

## What is assumed

Claims 1 and 2 need the coordinator to keep to four things. `Event.allowed`
says all but the second, which is in what `Event.wants` calls wanted:

- **Items added are not out.** They are new ones: the coordinator numbers them
  on from those there were.
- **Items added have no result yet.** An item added is one that wants a result,
  by the meaning of the word here: were it one that has its result, it would run
  again, and no claim would be broken.
- **A pull is by a copy of the arrangement.** The coordinator asks the queue
  first, and takes no other pull to it.
- **The interactive items of an arrangement are among its items.**

What a pull names may be anything at all: items the copy never had, items that
have their result, items there are not.

## What is not covered

- That an item is ever run. A copy that holds one and dies leaves it out until
  the coordinator arranges the job anew.
- That the coordinator answers the pulls held each time something comes free.
  Claim 5 begins where it does.
- Time. The model is given how many steps fit in a batch, where the Rust works
  that out from a step's seconds.

## What ties this to the Rust

The proofs are about the model. `crates/mag-mar/src/queue_model.rs` gives the
Rust the same events and compares the whole state after each, and what the
copies are told. It does so

- in every run of the crate's tests, with the answers of the model that
  `queue_model.txt` keeps;
- in CI, with the model itself, on events drawn anew for each run.

That is testing. It makes a difference between the two unlikely to go unseen,
and does not rule one out.

## Running it

With Lean's version from `lean-toolchain`:

```sh
lake build --wfail          # check the proofs
lake exe axioms             # every claim is proved, with no gap and no axiom of ours
lake build --wfail model
MAG_QUEUE_MODEL=$PWD/.lake/build/bin/model MAG_QUEUE_SEED=1 \
  cargo test -p mag-mar --lib the_queue_answers_as_its_model_does -- --ignored --nocapture
```

## When it fails

- **A proof fails**: the model changed. Either the change is wrong, or the claim
  has to change, and then that is a change of what the queue promises.
- **The two differ**: the message shows the events and both states. If the Rust
  is right, change `Spec/Queue.lean`, see whether the proofs still hold, and
  have the model answer the kept events again:

  ```sh
  sed 's/ => .*//' ../crates/mag-mar/src/queue_model.txt | .lake/build/bin/model > new.txt
  mv new.txt ../crates/mag-mar/src/queue_model.txt
  ```

  If the model is right, a fault was found: add its events to that file.
