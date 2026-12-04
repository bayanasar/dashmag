//! The memory the device reports, and that asking for it fixes the device. Its own test binary,
//! so that nothing has fixed the device before it asks: `tests/device.rs` fixes device 0, and
//! tests in one binary run in any order.

use dash_mag::use_device;

#[test]
fn the_device_reports_its_memory_and_asking_fixes_the_device() {
    let bytes = dash_mag::device_memory();
    if cfg!(any(feature = "cuda", feature = "rocm", target_os = "macos")) {
        // Every card and Apple machine this runs on holds a gibibyte or more.
        let bytes = bytes.expect("CUDA, ROCm and MLX report the device's memory");
        assert!(bytes >= 1 << 30, "{bytes} bytes");
        // The same figure on asking again.
        assert_eq!(dash_mag::device_memory(), Some(bytes));
    } else {
        assert_eq!(bytes, None, "Flex reports none");
    }
    if cfg!(any(feature = "cuda", feature = "rocm")) {
        // The figure was read through a client on device 0, none having been chosen: choosing
        // another is refused now, as after the first tensor. (Flex and MLX have device 0 alone.)
        let why = use_device(1).expect_err("asking fixed device 0").0;
        assert!(why.contains("device 0 is in use already"), "{why}");
        use_device(0).unwrap();
    }
}
