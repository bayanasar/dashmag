//! One frame's time of a model at batch 1, a classifier with one head of 1000 or a face model, on
//! the device the build has, or of tract on an ONNX file. The weights are drawn from a seed (the
//! time does not depend on their values). It prints the median, the fastest and the slowest frame
//! after warm-up, from the input's upload to the outputs read back.
//!
//!   cargo run --release -p dash-models --example frame_bench [ARCH [SIZE]]
//!   cargo run --release -p dash-models --example frame_bench -- --tract MODEL.onnx SIZE
//!
//! `ARCH` is any of `dash_models::ARCHITECTURES` (default `mobilenet_v3_small`), or a face model by
//! the name of its port's weights, `blazeface` (the front detector), `blazefaceback` (the back one)
//! or `blazeface_landmark` (Face Mesh, at 192 alone), whose two outputs are both read back; `SIZE`
//! the input's height and width (default 224, or a face model's own: 128, 256 and 192). With
//! `--tract`, tract runs the ONNX file through dash-tract, its input fixed at `[1, 3, SIZE, SIZE]`
//! as the file declares it; tract runs on one thread.
//!
//! Each frame uploads the input afresh, so no frame starts from a tensor already on the device:
//! `Tensor::from_f32` writes the floats out as little-endian bytes and `from_bytes` copies those
//! bytes once more into the device's tensor. tract takes the floats as a host tensor.
//!
//! On Flex, `RAYON_NUM_THREADS` sets the number of threads, as in
//! `RAYON_NUM_THREADS=4 cargo run ...`; unset, it is the machine's.

use std::time::Instant;

use dash_core::{
    Artifact, ArtifactMeta, BackendKind, DType, HostTensor, ModelSpec, OutputSpec, Runtime,
    Tensor as DashTensor, TensorSpec,
};
use dash_mag::random::Rng;
use dash_models::blazeface::Variant;
use dash_models::{BlazeFace, FaceMesh, Model};

/// One frame: the input in, a value read back from the outputs out.
type Frame = Box<dyn FnMut(&[f32]) -> f32>;

/// The side a face model was trained at, by the name of its port's weights.
fn native(arch: &str) -> Option<usize> {
    match arch {
        "blazeface" => Some(Variant::Front.size()),
        "blazefaceback" => Some(Variant::Back.size()),
        "blazeface_landmark" => Some(dash_models::face_mesh::SIZE),
        _ => None,
    }
}

/// A face model by the name of its port's weights: the input in, both outputs read back.
fn face(arch: &str, size: usize) -> Option<Frame> {
    let shape = [1, 3, size, size];
    let read = |outputs: [dash_mag::Tensor; 2]| {
        let [a, b] = outputs.map(|t| t.to_f32().unwrap());
        a[0] + b[0]
    };
    let variant = match arch {
        "blazeface" => Variant::Front,
        "blazefaceback" => Variant::Back,
        "blazeface_landmark" => {
            let model = FaceMesh::init(&mut Rng::new(0)).unwrap();
            return Some(Box::new(move |input: &[f32]| {
                read(
                    model
                        .forward(&dash_mag::Tensor::from_f32(input, &shape).unwrap())
                        .unwrap(),
                )
            }));
        }
        _ => return None,
    };
    let model = BlazeFace::init(variant, &mut Rng::new(0)).unwrap();
    Some(Box::new(move |input: &[f32]| {
        read(
            model
                .forward(&dash_mag::Tensor::from_f32(input, &shape).unwrap())
                .unwrap(),
        )
    }))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (warmup, frames) = (10, 100);
    let (what, size, mut frame): (String, usize, Frame) =
        if args.first().map(String::as_str) == Some("--tract") {
            let onnx = args.get(1).expect("--tract MODEL.onnx SIZE");
            let size: usize = args
                .get(2)
                .expect("--tract MODEL.onnx SIZE")
                .parse()
                .unwrap();
            let shape = vec![1, 3, size, size];
            let art = Artifact {
                backend: BackendKind::Tract,
                bytes: std::fs::read(onnx).unwrap_or_else(|e| panic!("{onnx}: {e}")),
                meta: ArtifactMeta {
                    inputs: vec![TensorSpec::new(DType::F32, &shape)],
                    outputs: vec![TensorSpec::new(DType::F32, &[1, 1000])],
                    ..Default::default()
                },
            };
            let session = dash_tract::TractRuntime::new().load(&art).unwrap();
            let run = move |input: &[f32]| {
                let x = DashTensor::Host(HostTensor::from_f32(shape.clone(), input));
                let out = session.run(&[x]).unwrap();
                out[0].to_host().unwrap().as_f32().unwrap()[0]
            };
            (format!("tract, {onnx}"), size, Box::new(run))
        } else {
            let arch = args.first().map_or("mobilenet_v3_small", String::as_str);
            let size: usize = args
                .get(1)
                .map_or(native(arch).unwrap_or(224), |s| s.parse().unwrap());
            let what = format!("{arch} on {}", dash_mag::describe());
            if let Some(frame) = face(arch, size) {
                (what, size, frame)
            } else {
                let classes: Vec<String> = (0..1000).map(|k| k.to_string()).collect();
                let spec = ModelSpec {
                    arch: arch.to_string(),
                    outputs: vec![OutputSpec {
                        classes,
                        ..OutputSpec::class("imagenet", &[])
                    }],
                    undefined_when: Vec::new(),
                };
                let model = Model::init(&spec, &mut Rng::new(0)).unwrap();
                let shape = [1, 3, size, size];
                let run = move |input: &[f32]| {
                    let x = dash_mag::Tensor::from_f32(input, &shape).unwrap();
                    model.forward(&x).unwrap()[0].to_f32().unwrap()[0]
                };
                (what, size, Box::new(run))
            }
        };
    // Values in [-2, 2), as a normalised image's are.
    let input: Vec<f32> = (0..(3 * size * size) as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0)
        .collect();

    let mut times = Vec::with_capacity(frames);
    let mut sink = 0f32;
    for i in 0..warmup + frames {
        let start = Instant::now();
        sink += frame(&input);
        if i >= warmup {
            times.push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{:.3} ms a frame at {size}x{size} (median of {frames}; {:.3}-{:.3}), {what}, logit sum \
         {sink:.3}",
        times[frames / 2],
        times[0],
        times[frames - 1],
    );
}
