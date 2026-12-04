//! Small ONNX graphs written in the test, so that the tests need no fixture: one block of the
//! MobileNetV3 kind (a strided convolution and hard-swish, a depthwise convolution and ReLU, a
//! pointwise convolution, global average pooling) and two linear heads, from seeded weights; and
//! graphs of a node or two, for what an input may declare.

#![allow(dead_code)]

use prost::Message;
pub use tract_onnx::pb::tensor_proto::DataType;
use tract_onnx::pb::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
    TensorShapeProto, TypeProto, ValueInfoProto, attribute_proto::AttributeType,
    tensor_shape_proto, type_proto,
};

/// The heads' widths, in output order.
pub const HEADS: [usize; 2] = [10, 3];

/// The graph's bytes, for an input of `[1, 3, side, side]` (the graph declares `side` by `side`
/// too, as an exported file does).
pub fn block_onnx(side: usize, seed: u64) -> Vec<u8> {
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut weights = |name: &str, dims: &[usize]| {
        let n: usize = dims.iter().product();
        let scale = 1.0 / (n as f32 / dims[0] as f32).sqrt();
        let values = (0..n)
            .map(|_| {
                // xorshift64*: uniform in [-scale, scale).
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                let u =
                    (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u32 << 24) as f32;
                (u * 2.0 - 1.0) * scale
            })
            .collect();
        TensorProto {
            name: name.to_string(),
            dims: dims.iter().map(|&d| d as i64).collect(),
            data_type: DataType::Float as i32,
            float_data: values,
            ..Default::default()
        }
    };
    let initializer = vec![
        weights("w1", &[8, 3, 3, 3]),
        weights("b1", &[8]),
        weights("w2", &[8, 1, 3, 3]),
        weights("b2", &[8]),
        weights("w3", &[16, 8, 1, 1]),
        weights("b3", &[16]),
        weights("w4", &[HEADS[0], 16]),
        weights("b4", &[HEADS[0]]),
        weights("w5", &[HEADS[1], 16]),
        weights("b5", &[HEADS[1]]),
    ];
    let node = vec![
        op(
            "Conv",
            &["x", "w1", "b1"],
            "c1",
            vec![ints("strides", &[2, 2]), ints("pads", &[1, 1, 1, 1])],
        ),
        op(
            "HardSigmoid",
            &["c1"],
            "g1",
            vec![float("alpha", 1.0 / 6.0), float("beta", 0.5)],
        ),
        op("Mul", &["c1", "g1"], "a1", vec![]),
        op(
            "Conv",
            &["a1", "w2", "b2"],
            "c2",
            vec![int("group", 8), ints("pads", &[1, 1, 1, 1])],
        ),
        op("Relu", &["c2"], "a2", vec![]),
        op("Conv", &["a2", "w3", "b3"], "c3", vec![]),
        op("GlobalAveragePool", &["c3"], "p", vec![]),
        op("Flatten", &["p"], "f", vec![]),
        op("Gemm", &["f", "w4", "b4"], "y0", vec![int("transB", 1)]),
        op("Gemm", &["f", "w5", "b5"], "y1", vec![int("transB", 1)]),
    ];
    let model = ModelProto {
        ir_version: 7,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(GraphProto {
            name: "block".into(),
            node,
            initializer,
            input: vec![value("x", &[1, 3, side, side])],
            output: vec![value("y0", &[1, HEADS[0]]), value("y1", &[1, HEADS[1]])],
            ..Default::default()
        }),
        ..Default::default()
    };
    model.encode_to_vec()
}

/// A dimension of an input as a graph declares it: a number, or a name it leaves open.
#[derive(Clone, Copy)]
pub enum Dim {
    Fixed(usize),
    Named(&'static str),
}

/// An input `name` of `elem` type and, if any, `dims`, as a graph declares it.
pub fn input(name: &str, elem: DataType, dims: Option<&[Dim]>) -> ValueInfoProto {
    let shape = dims.map(|dims| TensorShapeProto {
        dim: dims
            .iter()
            .map(|d| tensor_shape_proto::Dimension {
                value: Some(match *d {
                    Dim::Fixed(n) => tensor_shape_proto::dimension::Value::DimValue(n as i64),
                    Dim::Named(s) => tensor_shape_proto::dimension::Value::DimParam(s.into()),
                }),
                ..Default::default()
            })
            .collect(),
    });
    ValueInfoProto {
        name: name.into(),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: elem as i32,
                shape,
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// A graph's bytes: `node` from `inputs` to the f32 `outputs` named, their shapes left to tract.
pub fn graph_onnx(inputs: Vec<ValueInfoProto>, node: Vec<NodeProto>, outputs: &[&str]) -> Vec<u8> {
    let model = ModelProto {
        ir_version: 7,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(GraphProto {
            name: "small".into(),
            node,
            input: inputs,
            output: outputs
                .iter()
                .map(|&o| input(o, DataType::Float, None))
                .collect(),
            ..Default::default()
        }),
        ..Default::default()
    };
    model.encode_to_vec()
}

/// A node making `output`, a constant tensor of `dims`, f32 `values` or else i64 `indices`.
pub fn constant(output: &str, dims: &[usize], values: &[f32], indices: &[i64]) -> NodeProto {
    let value = AttributeProto {
        name: "value".into(),
        r#type: AttributeType::Tensor as i32,
        t: Some(TensorProto {
            dims: dims.iter().map(|&d| d as i64).collect(),
            data_type: if indices.is_empty() {
                DataType::Float
            } else {
                DataType::Int64
            } as i32,
            float_data: values.to_vec(),
            int64_data: indices.to_vec(),
            ..Default::default()
        }),
        ..Default::default()
    };
    op("Constant", &[], output, vec![value])
}

/// A graph whose zeros are not a valid input: a scalar `x`, cast to an index, plus 2, picks one of
/// a table of two values, `[10, 20]`, and `x` is added to what it picks; `x` of -1 gives 19, and 0
/// picks past the table's end. As `x` is read again after the pick, tract still holds it when the
/// pick fails.
pub fn gather_onnx() -> Vec<u8> {
    graph_onnx(
        vec![input("x", DataType::Float, Some(&[]))],
        vec![
            constant("table", &[2], &[10.0, 20.0], &[]),
            constant("two", &[], &[], &[2]),
            op("Cast", &["x"], "i", vec![int("to", DataType::Int64 as i64)]),
            op("Add", &["i", "two"], "j", vec![]),
            op("Gather", &["table", "j"], "picked", vec![int("axis", 0)]),
            op("Add", &["picked", "x"], "y", vec![]),
        ],
        &["y"],
    )
}

/// A graph of `n` f32 inputs of `[1, width]` and one output, their sum through a ReLU.
pub fn sum_onnx(n: usize, width: usize) -> Vec<u8> {
    let names: Vec<String> = (0..n).map(|i| format!("x{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    graph_onnx(
        names
            .iter()
            .map(|x| {
                input(
                    x,
                    DataType::Float,
                    Some(&[Dim::Fixed(1), Dim::Fixed(width)]),
                )
            })
            .collect(),
        vec![
            op("Sum", &names, "s", vec![]),
            op("Relu", &["s"], "y", vec![]),
        ],
        &["y"],
    )
}

pub fn op(kind: &str, inputs: &[&str], output: &str, attribute: Vec<AttributeProto>) -> NodeProto {
    NodeProto {
        op_type: kind.into(),
        name: output.into(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: vec![output.into()],
        attribute,
        ..Default::default()
    }
}

pub fn int(name: &str, i: i64) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        r#type: AttributeType::Int as i32,
        i,
        ..Default::default()
    }
}

pub fn ints(name: &str, values: &[i64]) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        r#type: AttributeType::Ints as i32,
        ints: values.to_vec(),
        ..Default::default()
    }
}

fn float(name: &str, f: f32) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        r#type: AttributeType::Float as i32,
        f,
        ..Default::default()
    }
}

fn value(name: &str, shape: &[usize]) -> ValueInfoProto {
    let dim = shape
        .iter()
        .map(|&d| tensor_shape_proto::Dimension {
            value: Some(tensor_shape_proto::dimension::Value::DimValue(d as i64)),
            ..Default::default()
        })
        .collect();
    ValueInfoProto {
        name: name.into(),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: DataType::Float as i32,
                shape: Some(TensorShapeProto { dim }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Values in [-2, 2), as a normalised image's are, different for each `frame`.
pub fn frame(n: usize, frame: u32) -> Vec<f32> {
    (0..n as u32)
        .map(|i| {
            let h = (i ^ frame.wrapping_mul(0x85EB_CA6B)).wrapping_mul(2_654_435_761) >> 8;
            h as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
        })
        .collect()
}
