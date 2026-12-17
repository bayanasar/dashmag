//! [`dash_mag::synchronize`]: it waits for the device, and changes no tensor.

use dash_mag::random::Rng;

#[test]
fn synchronizing_waits_and_leaves_every_tensor_as_it_was() {
    // With nothing queued.
    dash_mag::synchronize().unwrap();
    let a = Rng::new(1).uniform_tensor(&[64, 64], -1.0, 1.0).unwrap();
    let y = a.matmul(&a).unwrap();
    dash_mag::eval(&[&y]).unwrap();
    dash_mag::synchronize().unwrap();
    // The same product, read back with no wait asked for: the same bytes.
    let again = a.matmul(&a).unwrap();
    assert_eq!(y.to_bytes().unwrap(), again.to_bytes().unwrap());
    // Queued and not evaluated, as a runner leaves a step's output for the next.
    let z = y.matmul(&a).unwrap();
    dash_mag::eval_async(&[&z]).unwrap();
    dash_mag::synchronize().unwrap();
    assert_eq!(
        z.to_bytes().unwrap(),
        again.matmul(&a).unwrap().to_bytes().unwrap()
    );
}
