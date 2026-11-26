//! Validation during training is the inference the saved model will give.
//!
//! Training is an argument of the model's forward pass: `forward_train` runs batch norm on the
//! batch's statistics and gives the new running statistics back, which the loop puts into the
//! model; `forward` is inference, on the running statistics. A trainer that validated in the
//! wrong mode, or kept the running statistics apart from what it saves, would pass every shape
//! check and only score lower, and then keep the wrong epoch; this holds the trainer's
//! validation path to the saved weights, loaded fresh, bit for bit.

use dash_mag::random::Rng;
use dash_mag::{DType, Tensor};
use dash_models::mag::MobileNetV3Small;
use dash_models::mobilenet_v3::NECK;

fn values(t: Vec<Tensor>) -> Vec<f32> {
    t.iter().flat_map(|t| t.to_f32().unwrap()).collect()
}

#[test]
fn validation_logits_are_the_saved_models_logits() {
    let mut rng = Rng::new(1);
    let mut model = MobileNetV3Small::init(&[3, 2], &mut rng).unwrap();
    let x = rng.uniform_tensor(&[4, 3, 64, 64], -2.0, 2.0).unwrap();
    let untrained = values(model.forward(&x).unwrap());
    // A training forward uses batch statistics and dropout, and moves the running statistics,
    // as a step does.
    let keep = rng.bernoulli_keep(&[4, NECK], 0.2).unwrap();
    let out = model.forward_train(&x, Some((&keep, 0.2))).unwrap();
    let trained = values(out.logits);
    model.set_running(&out.running).unwrap();

    let validation = values(model.forward(&x).unwrap());

    let loaded =
        MobileNetV3Small::from_safetensors(&[3, 2], &model.to_safetensors().unwrap()).unwrap();
    let saved = values(loaded.forward(&x).unwrap());

    assert_eq!(
        validation, saved,
        "validation must be the saved model's inference"
    );
    assert_ne!(trained, validation, "a training forward is not inference");
    assert_ne!(
        untrained, validation,
        "validation sees the running statistics training moved"
    );
    let ones = Tensor::ones(&[4, NECK], DType::F32).unwrap();
    let undropped = values(model.forward_train(&x, Some((&ones, 0.0))).unwrap().logits);
    assert_ne!(
        undropped, validation,
        "batch statistics are not the running ones"
    );
}
