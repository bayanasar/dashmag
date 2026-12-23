//! `step::Stepper`: a small hybrid decoding step (a convolution and the gated delta rule, attention
//! against a cache written at each row's position, a greedy token) run directly and through a
//! stepper, which on CUDA and ROCm records it and replays it. The two give the same bits at every
//! step, with the state handed back, replaced in part by the caller, and at a second batch size.
//! Its own test binary, and one test at a time: while a step records, a read or a wait on the
//! device from another thread breaks both the recording and the read (CUDA's global capture mode,
//! which CubeCL opens).

#[path = "common/mod.rs"]
mod common;

use common::tensor;
use dash_mag::ops::GatedDeltaStepOptions;
use dash_mag::ops::{self, Activation, AttentionOptions, CausalConv1dStepOptions};
use dash_mag::step::{State, StepOptions, Stepper};
use dash_mag::{DType, Result, Tensor};
use std::cell::Cell;
use std::sync::{Mutex, MutexGuard};

/// Held by each test for its length: see the module's comment.
fn alone() -> MutexGuard<'static, ()> {
    static DEVICE: Mutex<()> = Mutex::new(());
    DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

const EMBED: usize = 32;
const VOCAB: usize = 40;
const HEADS: usize = 2;
const DELTA: usize = 16;
const KERNEL: usize = 4;
const QUERY_HEADS: usize = 4;
const KEY_HEADS: usize = 2;
const HEAD: usize = 16;
const CACHE: usize = 8;

struct Weights {
    embed: Tensor,
    norm: Tensor,
    qkv: Tensor,
    conv: Tensor,
    gate: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    out: Tensor,
    head: Tensor,
}

impl Weights {
    fn new() -> Self {
        let bf16 = DType::BF16;
        let channels = 3 * HEADS * DELTA;
        Self {
            embed: tensor(1, &[VOCAB, EMBED], bf16),
            norm: tensor(2, &[EMBED], bf16),
            qkv: tensor(3, &[EMBED, channels], bf16),
            conv: tensor(4, &[channels, KERNEL], bf16),
            gate: tensor(5, &[EMBED, 2 * HEADS], bf16),
            query: tensor(6, &[EMBED, QUERY_HEADS * HEAD], bf16),
            key: tensor(7, &[EMBED, KEY_HEADS * HEAD], bf16),
            value: tensor(8, &[EMBED, KEY_HEADS * HEAD], bf16),
            out: tensor(9, &[HEADS * DELTA + QUERY_HEADS * HEAD, EMBED], bf16),
            head: tensor(10, &[EMBED, VOCAB], bf16),
        }
    }

    /// One step: `[tokens, positions, conv, delta, keys, values, logits]` to the next.
    fn step(&self, state: Vec<Tensor>) -> Result<Vec<Tensor>> {
        let [tokens, positions, conv, delta, keys, values, _]: [Tensor; 7] =
            state.try_into().expect("seven tensors");
        let rows = tokens.shape()[0];
        let (r, h, d) = (rows as isize, HEADS as isize, DELTA as isize);
        let x = self
            .embed
            .take(&tokens, 0)?
            .rms_norm(Some(&self.norm), 1e-6)?;

        // The gated delta rule, after a causal convolution of its inputs.
        let silu = CausalConv1dStepOptions::default().with_activation(Activation::Silu);
        let (mixed, conv) =
            ops::causal_conv1d_update(&x.matmul(&self.qkv)?, &self.conv, None, &conv, silu)?;
        let parts = mixed.split_at(&[HEADS * DELTA, 2 * HEADS * DELTA], -1)?;
        let heads = |t: &Tensor| t.reshape(&[r, h, d]);
        let gates = x.matmul(&self.gate)?.as_dtype(DType::F32)?;
        let gates = gates.split_at(&[HEADS], -1)?;
        let g = gates[0].softplus()?.neg()?;
        let beta = gates[1].sigmoid()?;
        let options = GatedDeltaStepOptions::default().with_qk_l2norm(true);
        let (recurrent, delta) = ops::gated_delta_step(
            &heads(&parts[0])?,
            &heads(&parts[1])?,
            &heads(&parts[2])?,
            &g,
            &beta,
            &delta,
            None,
            options,
        )?;

        // Attention, its key and value written into the caches at each row's position.
        let (q, kv) = (QUERY_HEADS as isize, KEY_HEADS as isize);
        let head = HEAD as isize;
        let query = x.matmul(&self.query)?.reshape(&[r, q, head])?;
        let at = positions
            .reshape(&[r, 1, 1, 1])?
            .broadcast_to(&[rows, 1, KEY_HEADS, HEAD])?;
        let new_key = x.matmul(&self.key)?.reshape(&[r, 1, kv, head])?;
        let new_value = x.matmul(&self.value)?.reshape(&[r, 1, kv, head])?;
        let keys = keys.put_along_axis_owned(&at, &new_key, 1)?;
        let values = values.put_along_axis_owned(&at, &new_value, 1)?;
        let lengths = positions.as_dtype(DType::F32)?.add_scalar(1.0)?;
        let lengths = lengths.as_dtype(DType::I32)?;
        let attended = ops::attention_decode(
            &query,
            &keys,
            &values,
            Some(&lengths),
            AttentionOptions::default(),
        )?;

        let both = Tensor::concat(
            &[
                &recurrent.as_dtype(DType::BF16)?.reshape(&[r, h * d])?,
                &attended.reshape(&[r, q * head])?,
            ],
            -1,
        )?;
        let hidden = x.add(&both.matmul(&self.out)?)?;
        let logits = hidden.matmul(&self.head)?.as_dtype(DType::F32)?;
        let tokens = logits.argmax(-1, false)?.as_dtype(DType::I32)?;
        Ok(vec![tokens, lengths, conv, delta, keys, values, logits])
    }
}

fn start(rows: usize) -> Vec<Tensor> {
    let tokens: Vec<i32> = (0..rows as i32)
        .map(|i| (7 * i + 3) % VOCAB as i32)
        .collect();
    let positions: Vec<i32> = (0..rows as i32).map(|i| i % 3).collect();
    let channels = 3 * HEADS * DELTA;
    vec![
        Tensor::from_i32(&tokens, &[rows]).unwrap(),
        Tensor::from_i32(&positions, &[rows]).unwrap(),
        tensor(11, &[rows, KERNEL - 1, channels], DType::F32),
        tensor(12, &[rows, HEADS, DELTA, DELTA], DType::F32),
        tensor(13, &[rows, CACHE, KEY_HEADS, HEAD], DType::BF16),
        tensor(14, &[rows, CACHE, KEY_HEADS, HEAD], DType::BF16),
        Tensor::zeros(&[rows, VOCAB], DType::F32).unwrap(),
    ]
}

/// The bytes of every tensor of a state, integers as their `i32`s.
fn bytes(state: &[Tensor]) -> Vec<Vec<u8>> {
    state
        .iter()
        .map(|t| match t.dtype() {
            DType::I32 | DType::I64 => t
                .to_i32()
                .unwrap()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            _ => t.to_bytes().unwrap(),
        })
        .collect()
}

/// New tokens for every row, as a caller sampling outside the step would give them.
fn tokens(rows: usize, seed: i32) -> Tensor {
    let tokens: Vec<i32> = (0..rows as i32)
        .map(|i| (seed + 5 * i) % VOCAB as i32)
        .collect();
    Tensor::from_i32(&tokens, &[rows]).unwrap()
}

/// `steps` steps of `rows` rows: each with the state the last returned, but for the tokens, which
/// steps 2 and 3 take from the caller. Returns the bytes of each step's state.
fn run(
    weights: &Weights,
    stepper: Option<&mut Stepper>,
    rows: usize,
    steps: usize,
) -> Vec<Vec<Vec<u8>>> {
    let mut state = State::new(start(rows));
    let mut seen = Vec::new();
    let mut stepper = stepper;
    for i in 0..steps {
        if i == 2 || i == 3 {
            state.set(0, tokens(rows, i as i32));
        }
        state = match stepper.as_deref_mut() {
            Some(stepper) => {
                let state = stepper.step(state, |s| weights.step(s)).unwrap();
                // A new state is copied in whole, the tokens set by the caller alone, and a
                // state handed back as it was returned not at all.
                let copied = match i {
                    _ if !stepper.replays() => 0,
                    0 => 7,
                    2 | 3 => 1,
                    _ => 0,
                };
                assert_eq!(stepper.copied(), copied, "step {i}");
                state
            }
            None => State::new(weights.step(state.into_tensors()).unwrap()),
        };
        seen.push(bytes(state.tensors()));
    }
    seen
}

#[test]
fn a_replayed_step_gives_the_bits_of_the_step() {
    let _alone = alone();
    let weights = Weights::new();
    let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
    assert_eq!(
        stepper.replays(),
        cfg!(any(feature = "cuda", feature = "rocm")),
        "replays on CUDA and ROCm, and nowhere else"
    );
    for (rows, steps) in [(3, 5), (5, 4)] {
        let direct = run(&weights, None, rows, steps);
        let replayed = run(&weights, Some(&mut stepper), rows, steps);
        for (i, (want, got)) in direct.iter().zip(&replayed).enumerate() {
            for (j, (want, got)) in want.iter().zip(got).enumerate() {
                assert!(want == got, "{rows} rows, step {i}: state {j} differs");
            }
        }
    }
    // One recording for each number of rows.
    let recordings = if stepper.replays() { 2 } else { 0 };
    assert_eq!(stepper.recorded(), recordings);
    stepper.reset();
    assert_eq!(stepper.recorded(), 0);
}

#[test]
fn without_replay_every_step_calls_the_function() {
    let _alone = alone();
    let weights = Weights::new();
    let calls = Cell::new(0);
    let mut stepper = Stepper::new(StepOptions::default());
    assert!(!stepper.replays());
    let mut state = State::new(start(3));
    for _ in 0..4 {
        state = stepper
            .step(state, |s| {
                calls.set(calls.get() + 1);
                weights.step(s)
            })
            .unwrap();
    }
    assert_eq!(calls.get(), 4);
    assert_eq!(stepper.recorded(), 0);
}

#[test]
fn a_replay_calls_the_function_only_to_record() {
    let _alone = alone();
    let weights = Weights::new();
    let calls = Cell::new(0);
    let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
    let mut state = State::new(start(3));
    for _ in 0..6 {
        state = stepper
            .step(state, |s| {
                calls.set(calls.get() + 1);
                weights.step(s)
            })
            .unwrap();
    }
    // Three warm-up runs and the recorded one, then none; or one a step.
    let want = if stepper.replays() { 4 } else { 6 };
    assert_eq!(calls.get(), want);
}

#[test]
fn a_state_tensor_still_held_is_not_written_over() {
    let _alone = alone();
    let weights = Weights::new();
    let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
    if !stepper.replays() {
        return;
    }
    let state = stepper
        .step(State::new(start(3)), |s| weights.step(s))
        .unwrap();
    let kept = state[0].clone();
    let before = kept.to_i32().unwrap();
    let why = stepper
        .step(state, |s| weights.step(s))
        .expect_err("the tokens are still held")
        .0;
    assert!(
        why.starts_with("step: state 0, which the last replay"),
        "{why}"
    );
    assert_eq!(kept.to_i32().unwrap(), before, "the held tensor changed");
    // The recording went with the refusal.
    assert_eq!(stepper.recorded(), 0);
}

#[test]
fn a_state_of_another_shape_is_refused() {
    let _alone = alone();
    let weights = Weights::new();
    let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
    if !stepper.replays() {
        return;
    }
    let why = stepper
        .step(State::new(start(3)), |s| {
            let mut next = weights.step(s)?;
            next[6] = next[6].slice(-1, 0..VOCAB - 1)?;
            Ok(next)
        })
        .expect_err("the logits lost a column")
        .0;
    // A state of a step that was refused was not copied anywhere.
    assert_eq!(stepper.copied(), 0);
    assert!(
        why.starts_with("step: f returned F32 [3, 39] for state 6"),
        "{why}"
    );
}

#[test]
fn a_state_returned_unchanged_stays_as_it_was() {
    let _alone = alone();
    let weights = Weights::new();
    let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
    // The keys and values pass through unchanged: their buffers are their own successors.
    let frozen = |s: Vec<Tensor>| -> Result<Vec<Tensor>> {
        let (keys, values) = (s[4].clone(), s[5].clone());
        let mut next = weights.step(s)?;
        next[4] = keys;
        next[5] = values;
        Ok(next)
    };
    let first = start(3);
    let want = bytes(&first[4..6]);
    let mut state = State::new(first);
    for _ in 0..3 {
        state = stepper.step(state, frozen).unwrap();
        assert_eq!(bytes(&state.tensors()[4..6]), want);
    }
}

#[test]
fn a_first_state_the_caller_keeps_is_left_as_it_was() {
    let _alone = alone();
    let weights = Weights::new();
    let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
    let first = start(3);
    let kept = first.clone();
    let want = bytes(&kept);
    let direct = weights.step(start(3)).unwrap();
    let replayed = stepper
        .step(State::new(first), |s| weights.step(s))
        .unwrap();
    assert_eq!(bytes(replayed.tensors()), bytes(&direct));
    assert_eq!(bytes(&kept), want, "the state the caller kept changed");
}

/// A square matrix and its step: transposed, or transposed and one added.
fn square() -> Tensor {
    let values: Vec<f32> = (0..16).map(|v| v as f32).collect();
    Tensor::from_f32(&values, &[4, 4]).unwrap()
}

fn turned(s: Vec<Tensor>, plus: bool) -> Result<Vec<Tensor>> {
    let t = s[0].t()?;
    Ok(vec![match plus {
        true => t.add(&Tensor::from_f32(&[1.0], &[1])?)?,
        false => t,
    }])
}

#[test]
fn a_view_of_the_state_returned_is_written_back_as_a_view() {
    let _alone = alone();
    for plus in [false, true] {
        if cfg!(feature = "fusion") && !plus {
            // The view returned as it is: fusion does not see it share the state's buffer, a
            // rule of `step` with fusion.
            continue;
        }
        let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
        let mut direct = vec![square()];
        let mut replayed = State::new(vec![square()]);
        for step in 0..6 {
            direct = turned(direct, plus).unwrap();
            replayed = stepper.step(replayed, |s| turned(s, plus)).unwrap();
            let got = bytes(replayed.tensors());
            assert_eq!(got, bytes(&direct), "plus {plus}, step {step}");
        }
    }
}

#[test]
fn a_view_of_a_replayed_state_handed_back_is_read_as_the_view() {
    let _alone = alone();
    let plus = |s: Vec<Tensor>| Ok(vec![s[0].add(&Tensor::from_f32(&[1.0], &[1])?)?]);
    let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
    let mut direct = vec![square()];
    let mut replayed = State::new(vec![square()]);
    for step in 0..6 {
        direct = plus(vec![direct[0].t().unwrap()]).unwrap();
        // The view put in place of the tensor it is a view of.
        let turned = replayed[0].t().unwrap();
        replayed.set(0, turned);
        replayed = stepper.step(replayed, plus).unwrap();
        assert_eq!(bytes(replayed.tensors()), bytes(&direct), "step {step}");
    }
}

#[test]
fn states_returned_swapped_are_swapped() {
    let _alone = alone();
    let swap = |s: Vec<Tensor>| -> Result<Vec<Tensor>> {
        let one = Tensor::from_f32(&[1.0], &[1])?;
        Ok(vec![s[1].add(&one)?, s[0].clone()])
    };
    let pair = || vec![square(), square().t().unwrap()];
    let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
    let mut direct = pair();
    let mut replayed = State::new(pair());
    for step in 0..5 {
        direct = swap(direct).unwrap();
        replayed = stepper.step(replayed, swap).unwrap();
        assert_eq!(bytes(replayed.tensors()), bytes(&direct), "step {step}");
    }
    // And handed back swapped by the caller, to the same recording.
    drop(replayed);
    let mut caller = State::new(pair());
    let mut direct = pair();
    for step in 0..5 {
        direct = swap(vec![direct[1].clone(), direct[0].clone()]).unwrap();
        let (a, b) = (caller[0].clone(), caller[1].clone());
        caller.set(0, b);
        caller.set(1, a);
        caller = stepper.step(caller, swap).unwrap();
        assert_eq!(
            bytes(caller.tensors()),
            bytes(&direct),
            "swapped, step {step}"
        );
    }
}

#[test]
fn a_step_that_panics_while_recorded_leaves_the_device_working() {
    let _alone = alone();
    let weights = Weights::new();
    let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
    let calls = Cell::new(0);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        stepper.step(State::new(start(3)), |s| {
            calls.set(calls.get() + 1);
            // The fourth call is the recorded one, after three warm-ups.
            assert!(calls.get() < 4, "f fails while recorded");
            weights.step(s)
        })
    }));
    assert_eq!(panicked.is_err(), stepper.replays());
    let direct = weights.step(start(3)).unwrap();
    let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
    let replayed = stepper
        .step(State::new(start(3)), |s| weights.step(s))
        .unwrap();
    assert_eq!(bytes(replayed.tensors()), bytes(&direct));
}

#[test]
fn a_first_state_that_is_a_view_leaves_its_source_as_it_was() {
    let _alone = alone();
    let plus = |s: Vec<Tensor>| Ok(vec![s[0].add(&Tensor::from_f32(&[1.0], &[1])?)?]);
    let base = square();
    let want = bytes(std::slice::from_ref(&base));
    let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
    let mut state = State::new(vec![base.t().unwrap()]);
    for _ in 0..3 {
        state = stepper.step(state, plus).unwrap();
    }
    let direct = plus(vec![square().t().unwrap()]).unwrap();
    let direct = plus(plus(direct).unwrap()).unwrap();
    assert_eq!(bytes(state.tensors()), bytes(&direct));
    assert_eq!(
        bytes(std::slice::from_ref(&base)),
        want,
        "the source changed"
    );
}

#[test]
fn a_state_another_stepper_returned_is_copied_in() {
    let _alone = alone();
    let plus = |s: Vec<Tensor>| Ok(vec![s[0].add(&Tensor::from_f32(&[1.0], &[1])?)?]);
    let mut first = Stepper::new(StepOptions::default().with_replay(true));
    let mut second = Stepper::new(StepOptions::default().with_replay(true));
    // One recording each, of the same shape and the same serial, from different values.
    let from_first = first.step(State::new(vec![square()]), plus).unwrap();
    let ten = Tensor::from_f32(&[10.0; 16], &[4, 4]).unwrap();
    drop(second.step(State::new(vec![ten]), plus).unwrap());
    let want = plus(vec![from_first[0].clone()]).unwrap();
    let want = bytes(&want);
    let got = second.step(from_first, plus).unwrap();
    assert_eq!(bytes(got.tensors()), want);
    assert_eq!(second.copied(), if second.replays() { 1 } else { 0 });
}

#[test]
fn rows_another_stepper_put_in_a_state_are_stepped_from() {
    let _alone = alone();
    let plus = |s: Vec<Tensor>| Ok(vec![s[0].add(&Tensor::from_f32(&[1.0], &[1])?)?]);
    let mut first = Stepper::new(StepOptions::default().with_replay(true));
    let mut second = Stepper::new(StepOptions::default());
    let state = first.step(State::new(vec![square()]), plus).unwrap();
    let nines = [Tensor::from_f32(&[9.0; 4], &[1, 4]).unwrap()];
    let want = plus(replaced(state.tensors(), 1, &nines)).unwrap();
    let state = second.put(state, 1, &nines).unwrap();
    let got = first.step(state, plus).unwrap();
    assert_eq!(bytes(got.tensors()), bytes(&want));
}

/// `state` with `part` in place of its rows from `at` on, tensor by tensor, in new buffers.
fn replaced(state: &[Tensor], at: usize, part: &[Tensor]) -> Vec<Tensor> {
    let pairs = state.iter().zip(part);
    pairs
        .map(|(t, p)| {
            let (rows, end) = (t.shape()[0], at + p.shape()[0]);
            let before = t.slice(0, 0..at).unwrap();
            let after = t.slice(0, end..rows).unwrap();
            Tensor::concat(&[&before, p, &after], 0).unwrap()
        })
        .collect()
}

#[test]
fn rows_put_in_a_state_replace_those_and_no_other() {
    let _alone = alone();
    let weights = Weights::new();
    for replay in [false, true] {
        let mut stepper = Stepper::new(StepOptions::default().with_replay(replay));
        let mut direct = start(4);
        // Before any step, on a state no replay returned: rows 5 and 6 of a larger one.
        let larger = start(7);
        let rows = |from: usize, n: usize| -> Vec<Tensor> {
            let part = larger.iter().map(|t| t.slice(0, from..from + n));
            part.collect::<Result<_>>().unwrap()
        };
        let kept = direct.clone();
        let mut state = stepper
            .put(State::new(direct.clone()), 1, &rows(5, 2))
            .unwrap();
        assert_eq!(bytes(&kept), bytes(&direct), "the state the caller holds");
        direct = replaced(&direct, 1, &rows(5, 2));
        assert_eq!(bytes(state.tensors()), bytes(&direct));
        for i in 0..6 {
            if i == 2 {
                // Into the replay's own buffers, the first row and the last.
                state = stepper.put(state, 0, &rows(4, 1)).unwrap();
                state = stepper.put(state, 3, &rows(6, 1)).unwrap();
                direct = replaced(&replaced(&direct, 0, &rows(4, 1)), 3, &rows(6, 1));
                assert_eq!(bytes(state.tensors()), bytes(&direct));
            }
            if i == 4 {
                // Beside a tensor the caller has set, which takes its rows too.
                state.set(0, tokens(4, 3));
                direct[0] = tokens(4, 3);
                state = stepper.put(state, 2, &rows(5, 1)).unwrap();
                direct = replaced(&direct, 2, &rows(5, 1));
            }
            state = stepper.step(state, |s| weights.step(s)).unwrap();
            direct = weights.step(direct).unwrap();
            assert_eq!(bytes(state.tensors()), bytes(&direct), "step {i}");
            let copied = match i {
                _ if !stepper.replays() => 0,
                0 => 7,
                4 => 1,
                _ => 0,
            };
            assert_eq!(stepper.copied(), copied, "step {i}");
        }
        assert_eq!(stepper.recorded(), usize::from(stepper.replays()));
        assert_eq!(bytes(&larger), bytes(&start(7)), "the rows given");
    }
}

#[test]
fn rows_that_do_not_fit_a_state_are_refused() {
    let _alone = alone();
    let weights = Weights::new();
    let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
    let part = start(2);
    let mut other_dtype = part.clone();
    other_dtype[4] = other_dtype[4].as_dtype(DType::F32).unwrap();
    let mut narrower = part.clone();
    narrower[2] = narrower[2].slice(1, 0..KERNEL - 2).unwrap();
    for (at, rows, why) in [
        (
            2,
            &part,
            "rows I32 [2] from row 2 of state 0, which is I32 [3]",
        ),
        (0, &other_dtype, "from row 0 of state 4"),
        (0, &narrower, "from row 0 of state 2"),
        (usize::MAX, &part, "rows I32 [2] from row"),
        (0, &part[..6].to_vec(), "rows of 6 tensors for a state of 7"),
    ] {
        let refused = stepper.put(State::new(start(3)), at, rows);
        let got = refused.expect_err(why).0;
        assert!(got.contains(why), "{got}");
    }
    if !stepper.replays() {
        return;
    }
    // A tensor of a replayed state that is held elsewhere is not written over; what was recorded
    // goes on.
    let state = stepper
        .step(State::new(start(3)), |s| weights.step(s))
        .unwrap();
    let kept = state[4].clone();
    let before = kept.to_bytes().unwrap();
    let why = stepper.put(state, 0, &part).expect_err("held").0;
    assert!(why.starts_with("step: state 4, which the last"), "{why}");
    assert_eq!(kept.to_bytes().unwrap(), before);
    drop(kept);
    let again = stepper
        .step(State::new(start(3)), |s| weights.step(s))
        .unwrap();
    assert_eq!(
        bytes(again.tensors()),
        bytes(&weights.step(start(3)).unwrap())
    );
    assert_eq!(stepper.recorded(), 1);
}
