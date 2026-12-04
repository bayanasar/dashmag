//! A bound session through the `dash-core` trait, with no fixtures: a graph written in the test
//! must answer through its bound buffers as it does through `Session::run`, frame after frame, on
//! one thread or a pool of the caller's size, and an artifact it cannot bind is refused: one whose
//! declared inputs the graph contradicts (a dimension it names included, wherever the name comes),
//! one whose buffers no allocation can hold, and one whose caller's hook panics. A graph that zeros
//! are no valid input to binds all the same, not warmed, and a frame that fails while tract holds
//! an input leaves the next frame free to write it.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{
    DataType, Dim, HEADS, block_onnx, frame, gather_onnx, graph_onnx, input, int, ints, op,
    sum_onnx,
};
use dash_core::{
    Artifact, ArtifactMeta, BackendKind, BoundSession, DType, Error, HostTensor, Runtime, Tensor,
    TensorSpec, Threads,
};
use dash_tract::TractRuntime;

const SIDE: usize = 64;

fn artifact(inputs: Vec<TensorSpec>) -> Artifact {
    Artifact {
        backend: BackendKind::Tract,
        bytes: block_onnx(SIDE, 7),
        meta: ArtifactMeta {
            inputs,
            ..Default::default()
        },
    }
}

fn image() -> TensorSpec {
    TensorSpec::new(DType::F32, &[1, 3, SIDE, SIDE])
}

fn bind(threads: &Threads) -> Box<dyn BoundSession> {
    TractRuntime::new()
        .bind(&artifact(vec![image()]), threads)
        .unwrap()
}

/// The outputs of one frame through `Session::run`.
fn reference(x: &[f32]) -> Vec<Vec<f32>> {
    let session = TractRuntime::new().load(&artifact(vec![image()])).unwrap();
    let input = Tensor::Host(HostTensor::from_f32(vec![1, 3, SIDE, SIDE], x));
    session
        .run(&[input])
        .unwrap()
        .iter()
        .map(|t| t.to_host().unwrap().as_f32().unwrap())
        .collect()
}

/// The outputs of one frame through a bound session.
fn through(s: &mut dyn BoundSession, x: &[f32]) -> Vec<Vec<f32>> {
    s.input(0).unwrap().copy_from_slice(x);
    s.run().unwrap();
    (0..s.outputs().len())
        .map(|i| s.output(i).unwrap().to_vec())
        .collect()
}

#[test]
fn a_bound_session_answers_as_the_session_does_frame_after_frame() {
    let mut s = bind(&Threads::default());
    assert_eq!(s.spawned(), 0, "one thread is the calling thread");
    assert_eq!(s.inputs(), &[image()]);
    let shapes: Vec<_> = s.outputs().iter().map(|o| o.shape.clone()).collect();
    assert_eq!(shapes, [vec![1, HEADS[0]], vec![1, HEADS[1]]]);

    let n = image().numel();
    let (a, b) = (frame(n, 1), frame(n, 2));
    let want_a = reference(&a);
    let want_b = reference(&b);
    assert_ne!(want_a, want_b, "two frames, two answers");
    for _ in 0..3 {
        // The same graph at the same shapes: the same bits, not merely close ones.
        assert_eq!(through(s.as_mut(), &a), want_a);
        assert_eq!(through(s.as_mut(), &b), want_b);
    }
    // An input keeps what was written to it, and a run reads it again.
    assert_eq!(s.input(0).unwrap(), &b[..]);
    s.run().unwrap();
    assert_eq!(s.output(0).unwrap(), &want_b[0][..]);
}

#[test]
fn a_pool_of_the_callers_size_gives_the_same_bits() {
    let started = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&started);
    let threads = Threads::new(2).unwrap().on_start(move |_| {
        seen.fetch_add(1, Ordering::SeqCst);
    });
    let mut s = bind(&threads);
    assert_eq!(s.spawned(), 2);
    // Every thread ran the hook before the session was handed over.
    assert_eq!(started.load(Ordering::SeqCst), 2);

    let x = frame(image().numel(), 3);
    let mut one = bind(&Threads::default());
    assert_eq!(through(s.as_mut(), &x), through(one.as_mut(), &x));
    assert_eq!(
        started.load(Ordering::SeqCst),
        2,
        "no thread started in a run"
    );
}

#[test]
fn what_cannot_be_bound_is_refused_with_a_reason() {
    let rt = TractRuntime::new();
    let refused = |art: Artifact| rt.bind(&art, &Threads::default()).err().unwrap();

    let err = refused(artifact(Vec::new()));
    assert!(
        matches!(&err, Error::Shape(m) if m.contains("declares none")),
        "{err}"
    );

    let err = refused(artifact(vec![TensorSpec::new(
        DType::I64,
        &[1, 3, SIDE, SIDE],
    )]));
    assert!(
        matches!(&err, Error::Unsupported(m) if m.contains("I64")),
        "{err}"
    );

    let err = refused(artifact(vec![image(), image()]));
    assert!(
        matches!(&err, Error::Shape(m) if m.contains("declares 2 inputs")),
        "{err}"
    );

    let mut burn = artifact(vec![image()]);
    burn.backend = BackendKind::Burn;
    assert!(matches!(refused(burn), Error::Unsupported(_)));

    let mut s = bind(&Threads::default());
    assert!(matches!(s.input(1), Err(Error::Shape(_))));
    assert!(matches!(s.output(2), Err(Error::Shape(_))));
}

fn small(bytes: Vec<u8>, inputs: &[&[usize]]) -> Artifact {
    Artifact {
        backend: BackendKind::Tract,
        bytes,
        meta: ArtifactMeta {
            inputs: inputs
                .iter()
                .map(|s| TensorSpec::new(DType::F32, s))
                .collect(),
            ..Default::default()
        },
    }
}

/// `x -> Relu -> y`, `x` declared as given.
fn relu(elem: DataType, dims: Option<&[Dim]>) -> Vec<u8> {
    graph_onnx(
        vec![input("x", elem, dims)],
        vec![op("Relu", &["x"], "y", vec![])],
        &["y"],
    )
}

#[test]
fn what_the_graph_declares_of_an_input_holds_against_the_artifact() {
    let rt = TractRuntime::new();
    let bind =
        |bytes: Vec<u8>, shape: &[usize]| rt.bind(&small(bytes, &[shape]), &Threads::default());
    let refused = |bytes: Vec<u8>, shape: &[usize]| {
        let err = bind(bytes, shape).err().expect("refused");
        assert!(matches!(err, Error::Shape(_)), "{err}");
        err.to_string()
    };
    use Dim::{Fixed, Named};

    // A type of the graph's own is not overridden by the artifact's.
    let cast = graph_onnx(
        vec![input("x", DataType::Int64, Some(&[Fixed(1), Fixed(3)]))],
        vec![op(
            "Cast",
            &["x"],
            "y",
            vec![int("to", DataType::Float as i64)],
        )],
        &["y"],
    );
    let err = refused(cast, &[1, 3]);
    assert!(err.contains("F32 [1, 3]") && err.contains("I64"), "{err}");

    // Nor is a dimension it fixes, smaller or larger, or its rank. A larger one would bind
    // otherwise: a ReLU takes any shape, and only this refusal holds the graph's.
    let fixed = || relu(DataType::Float, Some(&[Fixed(1), Fixed(4)]));
    let err = refused(fixed(), &[1, 3]);
    assert!(
        err.contains("F32 [1, 3]") && err.contains("1,4,F32"),
        "{err}"
    );
    let err = refused(fixed(), &[1, 5]);
    assert!(
        err.contains("F32 [1, 5]") && err.contains("1,4,F32"),
        "{err}"
    );
    refused(fixed(), &[4]);
    refused(fixed(), &[1, 4, 1]);
    let mut s = bind(fixed(), &[1, 4]).unwrap();
    s.input(0).unwrap().copy_from_slice(&[-1.0, 2.0, -3.0, 4.0]);
    s.run().unwrap();
    assert_eq!(s.output(0).unwrap(), &[0.0, 2.0, 0.0, 4.0]);

    // A dimension it names is the artifact's to give.
    let named = relu(DataType::Float, Some(&[Named("N"), Fixed(2)]));
    let mut s = bind(named, &[3, 2]).unwrap();
    assert_eq!(s.outputs()[0].shape, [3, 2]);
    s.input(0)
        .unwrap()
        .copy_from_slice(&[1.0, -1.0, 2.0, -2.0, 3.0, -3.0]);
    s.run().unwrap();
    assert_eq!(s.output(0).unwrap(), &[1.0, 0.0, 2.0, 0.0, 3.0, 0.0]);

    // So is a shape it does not declare at all, but for an empty one, which binds only an input
    // the graph declares a scalar.
    let mut s = bind(relu(DataType::Float, None), &[2]).unwrap();
    assert_eq!(s.outputs()[0].shape, [2]);
    s.input(0).unwrap().copy_from_slice(&[-5.0, 5.0]);
    s.run().unwrap();
    assert_eq!(s.output(0).unwrap(), &[0.0, 5.0]);
    refused(relu(DataType::Float, None), &[]);
    refused(block_onnx(SIDE, 7), &[]);
}

#[test]
fn a_scalar_input_is_a_buffer_of_one() {
    let square = graph_onnx(
        vec![input("x", DataType::Float, Some(&[]))],
        vec![op("Mul", &["x", "x"], "y", vec![])],
        &["y"],
    );
    let mut s = TractRuntime::new()
        .bind(&small(square, &[&[]]), &Threads::default())
        .unwrap();
    assert_eq!(s.inputs(), &[TensorSpec::new(DType::F32, &[])]);
    assert_eq!(s.outputs(), &[TensorSpec::new(DType::F32, &[])]);
    for x in [3.0, -0.5] {
        s.input(0).unwrap().copy_from_slice(&[x]);
        s.run().unwrap();
        assert_eq!(s.output(0).unwrap(), &[x * x]);
    }
}

#[test]
fn five_inputs_are_each_set_where_the_graph_takes_them() {
    let width = 6;
    let mut s = TractRuntime::new()
        .bind(
            &small(sum_onnx(5, width), &[&[1, width][..]; 5]),
            &Threads::default(),
        )
        .unwrap();
    let xs: Vec<Vec<f32>> = (0..5).map(|i| frame(width, i)).collect();
    for (i, x) in xs.iter().enumerate() {
        s.input(i).unwrap().copy_from_slice(x);
    }
    s.run().unwrap();
    let want: Vec<f32> = (0..width)
        .map(|j| xs.iter().map(|x| x[j]).sum::<f32>().max(0.0))
        .collect();
    let got = s.output(0).unwrap();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-5, "{got:?} against {want:?}");
    }
    assert!(want.iter().any(|&w| w > 0.0) && want.contains(&0.0));
}

#[test]
fn a_buffer_no_allocation_can_hold_is_refused() {
    let rt = TractRuntime::new();
    let refused = |bytes: &[u8], shape: &[usize], which: &str| {
        let err = match rt.bind(&small(bytes.to_vec(), &[shape]), &Threads::default()) {
            Ok(s) => panic!("{shape:?} bound, its outputs {:?}", s.outputs()),
            Err(e) => e,
        };
        assert!(
            matches!(&err, Error::Shape(m) if m.starts_with(which) && m.contains("isize::MAX")),
            "{err}"
        );
    };
    // An input of more values than a count holds, or of more than isize::MAX bytes, to a graph
    // that reduces it to one value.
    let mean = graph_onnx(
        vec![input(
            "x",
            DataType::Float,
            Some(&[Dim::Named("N"), Dim::Named("M")]),
        )],
        vec![op(
            "ReduceMean",
            &["x"],
            "y",
            vec![ints("axes", &[0, 1]), int("keepdims", 0)],
        )],
        &["y"],
    );
    refused(&mean, &[usize::MAX / 2, 3], "input 0");
    refused(&mean, &[2, isize::MAX as usize / 8 + 1], "input 0");
    // An output of more than isize::MAX bytes, from an input of less on a 32-bit target as on a
    // 64-bit one: four of it end to end. (An `Expand` cannot say so, as tract reads its target
    // shape's values as 32-bit ones.)
    let four = graph_onnx(
        vec![input("x", DataType::Float, Some(&[Dim::Named("N")]))],
        vec![op(
            "Concat",
            &["x", "x", "x", "x"],
            "y",
            vec![int("axis", 0)],
        )],
        &["y"],
    );
    refused(&four, &[isize::MAX as usize / 8 + 1], "output 0");
}

#[test]
fn a_hook_that_panics_fails_the_bind_and_the_process_goes_on() {
    let threads = Threads::new(2).unwrap().on_start(|i| {
        if i == 1 {
            panic!("thread {i} gets no priority");
        }
    });
    let err = TractRuntime::new()
        .bind(&artifact(vec![image()]), &threads)
        .err()
        .expect("the bind fails");
    assert!(
        matches!(&err, Error::Load(m) if m.contains("thread 1 gets no priority")),
        "{err}"
    );
    // The process lives, and binds and runs on a pool again.
    let mut s = bind(&Threads::new(2).unwrap());
    let x = frame(image().numel(), 4);
    assert_eq!(through(s.as_mut(), &x), reference(&x));
}

#[test]
fn a_name_the_graph_gives_a_dimension_holds_wherever_it_comes() {
    use Dim::{Fixed, Named};
    let rt = TractRuntime::new();
    let bind =
        |bytes: Vec<u8>, shapes: &[&[usize]]| rt.bind(&small(bytes, shapes), &Threads::default());
    let refused = |bytes: Vec<u8>, shapes: &[&[usize]]| {
        let err = bind(bytes, shapes).err().expect("refused");
        assert!(matches!(err, Error::Shape(_)), "{err}");
        err.to_string()
    };

    // Twice in one input.
    let square = || relu(DataType::Float, Some(&[Named("N"), Named("N")]));
    let err = refused(square(), &[&[2, 3]]);
    assert!(
        err.contains("dimension N") && err.contains("2 and as 3"),
        "{err}"
    );
    assert_eq!(
        bind(square(), &[&[2, 2]]).unwrap().outputs()[0].shape,
        [2, 2]
    );

    // In two inputs.
    let two = || {
        graph_onnx(
            vec![
                input("a", DataType::Float, Some(&[Named("N"), Fixed(3)])),
                input("b", DataType::Float, Some(&[Named("N"), Fixed(3)])),
            ],
            vec![op("Add", &["a", "b"], "y", vec![])],
            &["y"],
        )
    };
    let err = refused(two(), &[&[2, 3], &[4, 3]]);
    assert!(
        err.starts_with("shape/dtype error: input 1") && err.contains("dimension N"),
        "{err}"
    );
    let mut s = bind(two(), &[&[2, 3], &[2, 3]]).unwrap();
    s.input(0).unwrap().fill(1.0);
    s.input(1).unwrap().fill(2.0);
    s.run().unwrap();
    assert_eq!(s.output(0).unwrap(), &[3.0; 6]);

    // In an expression of a name given elsewhere, whichever comes first.
    let double = || relu(DataType::Float, Some(&[Named("N"), Named("2*N")]));
    let err = refused(double(), &[&[2, 5]]);
    assert!(err.contains("where the artifact gives 5"), "{err}");
    assert_eq!(
        bind(double(), &[&[2, 4]]).unwrap().outputs()[0].shape,
        [2, 4]
    );
    let err = refused(double(), &[&[3, 4]]);
    assert!(err.contains("6 where the artifact gives 4"), "{err}");
    let first = || relu(DataType::Float, Some(&[Named("2*N"), Named("N")]));
    let err = refused(first(), &[&[4, 3]]);
    assert!(err.contains("6 where the artifact gives 4"), "{err}");
    assert_eq!(
        bind(first(), &[&[6, 3]]).unwrap().outputs()[0].shape,
        [6, 3]
    );

    // In an expression of a name that never stands alone: the same wherever it comes.
    let twice = || relu(DataType::Float, Some(&[Named("2*N"), Named("2*N")]));
    let err = refused(twice(), &[&[4, 6]]);
    assert!(err.contains("2*N") && err.contains("4 and as 6"), "{err}");
    assert_eq!(
        bind(twice(), &[&[4, 4]]).unwrap().outputs()[0].shape,
        [4, 4]
    );
}

#[test]
fn a_graph_zeros_are_no_input_to_binds_unwarmed_and_runs() {
    for threads in [Threads::default(), Threads::new(2).unwrap()] {
        let mut s = TractRuntime::new()
            .bind(&small(gather_onnx(), &[&[]]), &threads)
            .unwrap();
        assert!(!s.warmed(), "zeros pick past the end of the table");
        // The run at bind failed with tract holding the input, which the session let go of.
        s.input(0).unwrap()[0] = -1.0;
        s.run().unwrap();
        assert_eq!(s.output(0).unwrap(), &[19.0]);
        // A frame tract panics on is an error, and the session takes the next: tract held the
        // input when it panicked, and the next frame writes it all the same.
        s.input(0).unwrap()[0] = 0.0;
        let err = s.run().unwrap_err();
        assert!(
            matches!(&err, Error::Run(m) if m.contains("panicked")),
            "{err}"
        );
        s.input(0).unwrap()[0] = -2.0;
        s.run().unwrap();
        assert_eq!(s.output(0).unwrap(), &[8.0]);
    }
    // A graph zeros are an input to is warmed, on one thread and on a pool.
    assert!(bind(&Threads::default()).warmed());
    assert!(bind(&Threads::new(2).unwrap()).warmed());
}
