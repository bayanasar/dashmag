//! A bound session through the `dash-core` trait, with no fixtures: a model drawn from a seed,
//! handed over as safetensors, must answer through its bound buffers as the model itself does,
//! frame after frame, on a pool of the caller's size, and what it cannot bind is refused: an input
//! no allocation can hold, an input the model cannot take, which fails its run on zeros at bind,
//! and a caller's hook that panics, among the rest.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use dash_burn::BurnRuntime;
use dash_core::{
    Artifact, ArtifactMeta, BackendKind, BoundSession, DType, Error, ModelSpec, OutputSpec,
    Runtime, TensorSpec, Threads,
};
use dash_mag::random::Rng;
use dash_models::Model;

const SHAPE: [usize; 4] = [1, 3, 64, 64];

fn spec() -> ModelSpec {
    ModelSpec {
        arch: "mobilenet_v3_small".to_string(),
        outputs: vec![
            OutputSpec::class("a", &["a0", "a1", "a2"]),
            OutputSpec::class("b", &["b0", "b1"]),
        ],
        undefined_when: Vec::new(),
    }
}

fn artifact(bytes: Vec<u8>, inputs: Vec<TensorSpec>) -> Artifact {
    Artifact {
        backend: BackendKind::Burn,
        bytes,
        meta: ArtifactMeta {
            inputs,
            model: Some(spec()),
            ..Default::default()
        },
    }
}

fn image() -> TensorSpec {
    TensorSpec::new(DType::F32, &SHAPE)
}

fn model() -> Model {
    Model::init(&spec(), &mut Rng::new(4)).unwrap()
}

fn frame(seed: u64) -> Vec<f32> {
    Rng::new(seed)
        .uniform_tensor(&SHAPE, -2.0, 2.0)
        .unwrap()
        .to_f32()
        .unwrap()
}

/// The model's own outputs on `x`.
fn reference(model: &Model, x: &[f32]) -> Vec<Vec<f32>> {
    let x = dash_mag::Tensor::from_f32(x, &SHAPE).unwrap();
    model
        .forward(&x)
        .unwrap()
        .iter()
        .map(|y| y.to_f32().unwrap())
        .collect()
}

fn through(s: &mut dyn BoundSession, x: &[f32]) -> Vec<Vec<f32>> {
    s.input(0).unwrap().copy_from_slice(x);
    s.run().unwrap();
    (0..s.outputs().len())
        .map(|i| s.output(i).unwrap().to_vec())
        .collect()
}

#[test]
fn a_bound_session_answers_as_the_model_does_frame_after_frame() {
    let model = model();
    let bytes = model.to_safetensors().unwrap();
    let mut s = BurnRuntime::new()
        .bind(&artifact(bytes, vec![image()]), &Threads::default())
        .unwrap();
    assert_eq!(s.spawned(), 1, "the model's thread");
    assert!(s.warmed(), "the run on zeros at bind");
    assert_eq!(s.inputs(), &[image()]);
    let shapes: Vec<_> = s.outputs().iter().map(|o| o.shape.clone()).collect();
    assert_eq!(shapes, [vec![1, 3], vec![1, 2]]);

    let (a, b) = (frame(1), frame(2));
    let (want_a, want_b) = (reference(&model, &a), reference(&model, &b));
    assert_ne!(want_a, want_b, "two frames, two answers");
    for _ in 0..3 {
        // Same model, same weights, same device: the same bits.
        assert_eq!(through(s.as_mut(), &a), want_a);
        assert_eq!(through(s.as_mut(), &b), want_b);
    }
    assert_eq!(
        s.input(0).unwrap(),
        &b[..],
        "an input keeps what was written"
    );
    s.run().unwrap();
    assert_eq!(s.output(1).unwrap(), &want_b[1][..]);
}

#[test]
fn a_pool_of_the_callers_size_runs_the_model() {
    let model = model();
    let bytes = model.to_safetensors().unwrap();
    let started = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&started);
    let threads = Threads::new(3).unwrap().on_start(move |_| {
        seen.fetch_add(1, Ordering::SeqCst);
    });
    let mut s = BurnRuntime::new()
        .bind(&artifact(bytes, vec![image()]), &threads)
        .unwrap();
    assert_eq!(s.spawned(), 3);
    assert!(s.warmed());
    assert_eq!(
        started.load(Ordering::SeqCst),
        3,
        "every thread ran the hook first"
    );
    let x = frame(3);
    let want = reference(&model, &x);
    for _ in 0..2 {
        // The reference ran on rayon's global pool, a thread per CPU: on Flex this model gives
        // the same bits on three.
        assert_eq!(through(s.as_mut(), &x), want);
    }
    assert_eq!(
        started.load(Ordering::SeqCst),
        3,
        "no thread started in a run"
    );
}

#[test]
fn what_cannot_be_bound_is_refused_with_a_reason() {
    let bytes = model().to_safetensors().unwrap();
    let rt = BurnRuntime::new();
    let refused = |art: Artifact| rt.bind(&art, &Threads::default()).err().unwrap();

    let err = refused(artifact(bytes.clone(), Vec::new()));
    assert!(
        matches!(&err, Error::Shape(m) if m.contains("declares 0")),
        "{err}"
    );
    let err = refused(artifact(bytes.clone(), vec![image(), image()]));
    assert!(
        matches!(&err, Error::Shape(m) if m.contains("declares 2")),
        "{err}"
    );
    let err = refused(artifact(
        bytes.clone(),
        vec![TensorSpec::new(DType::F32, &[3, 64, 64])],
    ));
    assert!(
        matches!(&err, Error::Unsupported(m) if m.contains("NCHW")),
        "{err}"
    );

    let mut tract = artifact(bytes.clone(), vec![image()]);
    tract.backend = BackendKind::Tract;
    assert!(matches!(refused(tract), Error::Unsupported(_)));

    // Weights for another model: the model's thread fails to build it, and says why.
    let mut three = spec();
    three.outputs.push(OutputSpec::class("c", &["c0", "c1"]));
    let other = Model::init(&three, &mut Rng::new(5))
        .unwrap()
        .to_safetensors()
        .unwrap();
    let err = refused(artifact(other, vec![image()]));
    assert!(
        matches!(&err, Error::Load(m) if m.contains("heads.2")),
        "{err}"
    );

    let mut s = rt
        .bind(&artifact(bytes, vec![image()]), &Threads::default())
        .unwrap();
    assert!(matches!(s.input(1), Err(Error::Shape(_))));
    assert!(matches!(s.output(2), Err(Error::Shape(_))));
}

#[test]
fn an_input_no_allocation_can_hold_is_refused() {
    let bytes = model().to_safetensors().unwrap();
    let rt = BurnRuntime::new();
    // More values than a count holds, and a count whose bytes are more than isize::MAX.
    let most = isize::MAX as usize;
    for shape in [[1, 3, usize::MAX / 4, 64], [1, 1, 2, most / 8 + 1]] {
        let art = artifact(bytes.clone(), vec![TensorSpec::new(DType::F32, &shape)]);
        let err = rt.bind(&art, &Threads::default()).err().expect("refused");
        assert!(
            matches!(&err, Error::Shape(m) if m.contains("isize::MAX")),
            "{err}"
        );
    }
}

#[test]
fn a_hook_that_panics_fails_the_bind_and_the_process_goes_on() {
    let bytes = model().to_safetensors().unwrap();
    let threads = Threads::new(2).unwrap().on_start(|i| {
        if i == 1 {
            panic!("thread {i} gets no priority");
        }
    });
    let err = BurnRuntime::new()
        .bind(&artifact(bytes.clone(), vec![image()]), &threads)
        .err()
        .expect("the bind fails");
    assert!(
        matches!(&err, Error::Load(m) if m.contains("thread 1 gets no priority")),
        "{err}"
    );
    // The process lives, and binds and runs on a pool again.
    let mut s = BurnRuntime::new()
        .bind(&artifact(bytes, vec![image()]), &Threads::new(2).unwrap())
        .unwrap();
    let x = frame(9);
    assert_eq!(through(s.as_mut(), &x), reference(&model(), &x));
}

#[test]
fn an_input_the_model_cannot_take_fails_the_bind_in_its_run_on_zeros() {
    let bytes = model().to_safetensors().unwrap();
    // One channel, where the model takes three: the model builds, and its run on zeros, which
    // gives the outputs' shapes, fails, with dash-models' reason (an error, not a panic).
    let grey = TensorSpec::new(DType::F32, &[1, 1, 64, 64]);
    for threads in [Threads::default(), Threads::new(2).unwrap()] {
        let err = BurnRuntime::new()
            .bind(&artifact(bytes.clone(), vec![grey.clone()]), &threads)
            .err()
            .expect("the bind fails");
        assert!(
            matches!(&err, Error::Run(m) if m.contains("[N, 3, H, W]")),
            "{err}"
        );
    }
    // The process lives, and binds and runs the model at its shape.
    let mut s = BurnRuntime::new()
        .bind(&artifact(bytes, vec![image()]), &Threads::new(2).unwrap())
        .unwrap();
    assert!(s.warmed());
    let x = frame(11);
    assert_eq!(through(s.as_mut(), &x), reference(&model(), &x));
}
