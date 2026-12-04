//! Choosing the device by its index: before the first tensor, the device in use again, and what is
//! refused. Its own test binary, so that no other test has made a tensor first.

use dash_mag::{DType, Tensor, use_device};

#[test]
fn the_device_is_chosen_before_the_first_tensor() {
    // On Flex and MLX there is one device; on CUDA and ROCm a second card may not be there, so
    // this refuses a 64th, which no machine here has, and chooses device 0, or device 1 where the
    // process sees two cards or more: there the refusal is seen to have fixed no device.
    let mut chosen = 0;
    if cfg!(any(feature = "cuda", feature = "rocm")) {
        let why = use_device(63).expect_err("no 64th card").0;
        assert!(why.starts_with("use_device: of "), "{why}");
        assert!(why.contains("'s cards this process sees "), "{why}");
        assert!(why.ends_with(", indexed from 0; asked for 63"), "{why}");
        let seen: usize = (why.split(" sees ").nth(1))
            .and_then(|rest| rest.split(',').next())
            .and_then(|seen| seen.parse().ok())
            .unwrap_or_else(|| panic!("{why}"));
        if seen >= 2 {
            chosen = 1;
        }
    } else {
        let why = use_device(1).expect_err("one device").0;
        assert!(why.starts_with("use_device: "), "{why}");
        assert!(why.contains("has one device, 0; asked for 1"), "{why}");
    }
    use_device(chosen).unwrap();
    let t = Tensor::ones(&[2], DType::F32).unwrap();
    assert_eq!(t.to_f32().unwrap(), [1.0, 1.0]);
    // The device in use, again: nothing. Another: refused.
    use_device(chosen).unwrap();
    let why = use_device(1 - chosen).expect_err("in use").0;
    assert!(why.starts_with("use_device: "), "{why}");
}
