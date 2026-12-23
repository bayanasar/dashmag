//! The operations take dash-contract's dtypes on every side: f64 and integers are refused by the
//! gateway, where one side's kernels would refuse them and the other's reference might not.

use dash_mag::ops::{
    AttentionMask, AttentionOptions, CausalConv1dOptions, CausalConv1dStepOptions,
    ChunkGatedDeltaOptions, GatedDeltaStepOptions, LogprobOptions, LowRankOptions, SampleOptions,
    attention, attention_decode, causal_conv1d, causal_conv1d_update, chosen_logprob,
    chunk_gated_delta_rule, gated_delta_step, low_rank, sample, sample_each,
};
use dash_mag::{DType, Tensor};

fn every_operation_refuses(dtype: DType) {
    let wrong = |shape: &[usize]| {
        let zeros = Tensor::zeros(shape, DType::F32).unwrap();
        zeros.as_dtype(dtype).unwrap()
    };
    let none = AttentionMask::None;
    let options = AttentionOptions::default();
    let (q4, q3, q2, q1) = (
        wrong(&[1, 2, 2, 4]),
        wrong(&[1, 2, 4]),
        wrong(&[2, 4]),
        wrong(&[2]),
    );
    assert!(attention(&q4, &q4, &q4, &none, options).is_err());
    assert!(attention_decode(&q3, &q4, &q4, None, options).is_err());
    assert!(causal_conv1d(&q3, &q2, None, None, None, CausalConv1dOptions::default()).is_err());
    assert!(causal_conv1d_update(&q2, &q2, None, &q3, CausalConv1dStepOptions::default()).is_err());
    let chunk = ChunkGatedDeltaOptions::default();
    assert!(chunk_gated_delta_rule(&q4, &q4, &q4, &q3, &q3, None, None, chunk).is_err());
    let step = GatedDeltaStepOptions::default();
    assert!(gated_delta_step(&q3, &q3, &q3, &q2, &q2, &q4, None, step).is_err());
    let targets = Tensor::from_i32(&[0, 1], &[2]).unwrap();
    assert!(chosen_logprob(&q2, &q2, &targets, &[], LogprobOptions::default()).is_err());
    assert!(sample(&q2, &SampleOptions::greedy()).is_err());
    assert!(low_rank(&q2, &q2, &q2, None, LowRankOptions::default()).is_err());
    let _ = q1;
    // Wait for the work this thread queued: on ROCm under WSL2, a process that exits while
    // CubeCL's device thread is still creating this thread's stream crashes in the HIP runtime's
    // teardown.
    Tensor::zeros(&[1], DType::F32).unwrap().to_f32().unwrap();
}

#[test]
fn f64_is_refused_on_every_side() {
    every_operation_refuses(DType::F64);
}

#[test]
fn integers_are_refused_on_every_side() {
    every_operation_refuses(DType::I32);
}

/// One row's options that nothing can be drawn by are an error that names the row, on every side,
/// and not the end of the others' draws.
#[test]
fn options_no_row_is_drawn_by_are_refused() {
    let logits = Tensor::zeros(&[2, 4], DType::F32).unwrap();
    let good = SampleOptions::default();
    let bad = |spoil: fn(&mut SampleOptions)| {
        let mut options = good.clone();
        spoil(&mut options);
        options
    };
    for (options, why) in [
        (bad(|o| o.temperature = f32::NAN), "temperature"),
        (bad(|o| o.temperature = -1.0), "temperature"),
        (bad(|o| o.temperature = f32::INFINITY), "temperature"),
        (bad(|o| o.top_p = 1.5), "top_p"),
        (bad(|o| o.top_p = f32::NAN), "top_p"),
        (bad(|o| o.masked = vec![4]), "masked token id 4"),
        (bad(|o| o.masked = vec![3, 0, 1, 2, 0]), "every token"),
    ] {
        let refused = sample_each(&logits, &[good.clone(), options.clone()]).unwrap_err();
        assert!(
            refused.0.contains("row 1") && refused.0.contains(why),
            "{refused:?}"
        );
        assert!(sample(&logits, &options).unwrap_err().0.contains(why));
        assert!(options.check(4).unwrap_err().contains(why));
    }
    for rows in [0, 1, 3] {
        let refused = sample_each(&logits, &vec![good.clone(); rows]).unwrap_err();
        assert!(refused.0.contains(&format!("{rows} rows")), "{refused:?}");
    }
    let nothing = Tensor::zeros(&[2, 0], DType::F32).unwrap();
    assert!(sample(&nothing, &good).is_err());
    assert!(sample_each(&nothing, &[good.clone(), good.clone()]).is_err());
    let but_one = bad(|o| o.masked = vec![0, 1, 3, 3]);
    let drawn = sample_each(&logits, &[good, but_one]).unwrap();
    assert_eq!(drawn.tokens.to_i32().unwrap()[1], 2);
}
