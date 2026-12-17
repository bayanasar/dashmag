//! [`dash_mag::synchronize`] before any tensor: it does not fix the device. Its own test binary, so
//! that nothing has fixed the device before it: tests in one binary run in any order.

#[test]
fn a_wait_before_any_tensor_leaves_the_device_to_be_chosen() {
    dash_mag::synchronize().unwrap();
    if cfg!(any(feature = "cuda", feature = "rocm")) {
        // Device 1 may not be on this machine, and is then refused as past its cards; it is not
        // refused as a device chosen already.
        if let Err(why) = dash_mag::use_device(1) {
            assert!(!why.0.contains("in use already"), "{}", why.0);
        }
    }
}
