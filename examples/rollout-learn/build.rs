//! On macOS, with a prebuilt MLX (`MLX_SYS_PREBUILT`), the program finds `libmlx.dylib` through an
//! rpath, which only its own build script can add to it: this one does, to the program and its
//! tests, as dash-mag's README says of an application ("On MLX"). Elsewhere, and with an MLX built
//! from source, dash-mag names no directory and there is nothing to add.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DEP_DASH_MAG_LIB_DIR");
    if let Ok(dir) = std::env::var("DEP_DASH_MAG_LIB_DIR") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
