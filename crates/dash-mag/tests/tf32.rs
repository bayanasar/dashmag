//! On CUDA, a device that would run f32 matmuls in TF32 refuses the first tensor, unless
//! `CUBECL_CUDA_TF32=1` says that is wanted; and `f32_products_in_tf32` says whether the device
//! runs them so. The variable is read once per process, so each case runs in a process of its
//! own: this test again, told which by `DASH_MAG_TF32_CASE`. On MLX `f32_products_in_tf32` says
//! what `MLX_ENABLE_TF32` says, and on Flex no f32 product runs in TF32.

#[cfg(feature = "cuda")]
use std::process::Command;

#[cfg(feature = "cuda")]
use dash_mag::{DType, Tensor};

#[cfg(feature = "cuda")]
const TEST: &str = "a_device_in_tf32_refuses_the_first_tensor_unless_asked_for";

#[cfg(feature = "cuda")]
#[test]
fn a_device_in_tf32_refuses_the_first_tensor_unless_asked_for() {
    if let Ok(case) = std::env::var("DASH_MAG_TF32_CASE") {
        // Asked before anything else, it fixes device 0, as the first tensor would.
        let tf32 = dash_mag::f32_products_in_tf32();
        let why = dash_mag::use_device(1)
            .expect_err("asking fixed device 0")
            .0;
        assert!(why.contains("device 0 is in use already"), "{why}");
        println!("tf32: {tf32}");
        let first = Tensor::zeros(&[2], DType::F32);
        if case == "unset" && tf32 {
            let error = first.expect_err("refused");
            assert!(error.0.contains("CUBECL_CUDA_TF32"), "{error}");
            assert!(Tensor::from_i32(&[1], &[1]).is_err(), "from_i32");
            assert!(Tensor::from_bool(&[true], &[1]).is_err(), "from_bool");
            assert!(Tensor::from_f32(&[1.0], &[1]).is_err(), "from_bytes");
        } else {
            assert_eq!(first.unwrap().shape(), [2]);
        }
        return;
    }
    let mut said = Vec::new();
    for (case, tf32) in [("unset", None), ("0", Some("0")), ("1", Some("1"))] {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", TEST, "--nocapture"])
            .env("DASH_MAG_TF32_CASE", case);
        match tf32 {
            Some(value) => child.env("CUBECL_CUDA_TF32", value),
            None => child.env_remove("CUBECL_CUDA_TF32"),
        };
        let output = child.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        assert!(output.status.success(), "{case}: {stdout}");
        // Not at the start of a line: run one test at a time, the harness writes the test's name
        // before what the test prints.
        let line = stdout
            .split("tf32: ")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next());
        said.push(
            line.unwrap_or_else(|| panic!("{case}: {stdout}"))
                .to_string(),
        );
    }
    // `0` keeps f32 products in f32; unset and `1` both say what the card would do, and a card
    // before compute capability 8.0 has no TF32 to run in.
    assert_eq!(said[1], "false", "{said:?}");
    assert_eq!(said[0], said[2], "{said:?}");
}

#[cfg(not(any(feature = "cuda", feature = "rocm", target_os = "macos")))]
#[test]
fn flex_runs_no_f32_product_in_tf32() {
    assert!(!dash_mag::f32_products_in_tf32());
}

/// MLX reads `MLX_ENABLE_TF32` once a process, so each value is a process of its own.
#[cfg(target_os = "macos")]
#[test]
fn mlx_says_what_its_switch_says() {
    const TEST: &str = "mlx_says_what_its_switch_says";
    if std::env::var_os("DASH_MAG_TF32_CASE").is_some() {
        println!("tf32: {}", dash_mag::f32_products_in_tf32());
        return;
    }
    for (value, tf32) in [(None, true), (Some("0"), false), (Some("1"), true)] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", TEST, "--nocapture"])
            .env("DASH_MAG_TF32_CASE", "1");
        match value {
            Some(value) => child.env("MLX_ENABLE_TF32", value),
            None => child.env_remove("MLX_ENABLE_TF32"),
        };
        let output = child.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{value:?}: {stdout}");
        assert!(
            stdout.contains(&format!("tf32: {tf32}")),
            "{value:?}: {stdout}"
        );
    }
}
