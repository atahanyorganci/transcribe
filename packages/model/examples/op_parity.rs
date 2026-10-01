//! Runs the encoder's building blocks at Whisper tiny shapes on every compiled backend and
//! compares them with `flex`. Used to bisect numerical bugs in a backend.
//!
//! `cargo run --profile profiling -p model --no-default-features --features flex,wgpu --example op_parity`

use burn::{
    nn::LayerNormConfig,
    prelude::*,
    tensor::{
        DType, TensorData,
        activation::{gelu, softmax},
        module::{attention, conv1d, linear},
        ops::{AttentionModuleOptions, ConvOptions},
    },
};
use model::{
    backend::{self, BackendInfo, BackendKind, Task},
    stats::ErrorStats,
};

/// Deterministic pseudo-random values in [-1, 1).
fn data(shape: &[usize], seed: u32) -> TensorData {
    let n = shape.iter().product::<usize>();
    let values = (0..n)
        .map(|i| {
            let x = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40_503));
            (x >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect::<Vec<_>>();
    TensorData::new(values, shape.to_vec())
}

struct Ops;

impl Task for Ops {
    type Output = Vec<(&'static str, Vec<f32>)>;

    fn run<B: Backend>(self, device: B::Device, _: BackendInfo) -> anyhow::Result<Self::Output> {
        let t = |shape: &[usize], seed| -> Tensor<B, 3> {
            Tensor::from_data(data(shape, seed), (&device, DType::F32))
        };
        let t1 = |n, seed| -> Tensor<B, 1> {
            Tensor::from_data(data(&[n], seed), (&device, DType::F32))
        };
        let t2 = |r, c, seed| -> Tensor<B, 2> {
            Tensor::from_data(data(&[r, c], seed), (&device, DType::F32))
        };
        let t4 = |shape: [usize; 4], seed| -> Tensor<B, 4> {
            Tensor::from_data(data(&shape, seed), (&device, DType::F32))
        };
        let out = |x: Tensor<B, 3>| x.into_data().convert::<f32>().into_vec::<f32>().unwrap();

        let mel = t(&[1, 80, 3000], 1);
        let x384 = t(&[1, 384, 3000], 2);
        let seq = t(&[1, 1500, 384], 3);
        let mut results = vec![];

        let conv1 = conv1d(
            mel,
            t(&[384, 80, 3], 4),
            Some(t1(384, 5)),
            ConvOptions::new([1], [1], [1], 1),
        );
        results.push(("conv1d k3 s1 p1 80->384", out(conv1)));
        let conv2 = conv1d(
            x384.clone(),
            t(&[384, 384, 3], 6),
            Some(t1(384, 7)),
            ConvOptions::new([2], [1], [1], 1),
        );
        results.push(("conv1d k3 s2 p1 384->384", out(conv2)));
        results.push(("gelu [1,384,3000]", out(gelu(x384.clone()))));
        results.push((
            "permute [0,2,1] + add",
            out(x384.slice([0..1, 0..384, 0..1500]).permute([0, 2, 1]) + seq.clone()),
        ));
        let ln = LayerNormConfig::new(384).init::<B>(&device);
        results.push(("layer_norm [1,1500,384]", out(ln.forward(seq.clone()))));
        results.push((
            "linear 384->384 (+bias)",
            out(linear(seq.clone(), t2(384, 384, 8), Some(t1(384, 9)))),
        ));
        results.push((
            "linear 384->1536",
            out(linear(seq.clone(), t2(384, 1536, 10), Some(t1(1536, 11)))),
        ));
        results.push((
            "matmul [1500,384]x[384,384]",
            out(seq.clone().matmul(t2(384, 384, 12).unsqueeze::<3>())),
        ));
        results.push(("softmax [1,1500,384]", out(softmax(seq.clone(), 2))));
        let heads = |x: Tensor<B, 3>| x.reshape([1, 1500, 6, 64]).permute([0, 2, 1, 3]);
        let merge = |x: Tensor<B, 4>| x.permute([0, 2, 1, 3]).reshape([1, 1500, 384]);
        results.push((
            "reshape+permute heads roundtrip",
            out(merge(heads(seq.clone()) * 2.0)),
        ));
        let q = heads(seq.clone());
        let k = heads(t(&[1, 1500, 384], 13));
        let v = heads(t(&[1, 1500, 384], 14));
        let flat = |x: Tensor<B, 4>| -> Tensor<B, 3> { x.reshape([6, 1500, 1500]) };
        let scores = q.clone().matmul(k.clone().swap_dims(2, 3)) * 0.125;
        results.push(("matmul q k^T [1,6,1500,64]", out(flat(scores.clone()))));
        let probs = softmax(scores, 3);
        results.push(("softmax [1,6,1500,1500]", out(flat(probs.clone()))));
        results.push((
            "matmul p v [1,6,1500,1500]",
            out(merge(probs.clone().matmul(v.clone()))),
        ));
        // Same product with a contiguous (materialized) V instead of a permuted view.
        let v_contiguous = v.clone() * 1.0;
        results.push((
            "matmul p v (contiguous v)",
            out(merge(probs.clone().matmul(v_contiguous))),
        ));
        let p_small: Tensor<B, 4> = probs.slice([0..1, 0..6, 0..1500, 0..1024]);
        let v_small: Tensor<B, 4> = v.clone().slice([0..1, 0..6, 0..1024, 0..64]) * 1.0;
        results.push((
            "matmul p v K=1024 (contiguous)",
            out(merge(p_small.matmul(v_small))),
        ));
        let a = attention(q, k, v, None, None, AttentionModuleOptions::default());
        results.push(("attention [1,6,1500,64]", out(merge(a))));
        let small = attention(
            t4([1, 6, 1, 64], 15),
            t4([1, 6, 448, 64], 16),
            t4([1, 6, 448, 64], 17),
            None,
            Some(t4([1, 1, 1, 448], 18)),
            AttentionModuleOptions::default(),
        );
        results.push((
            "attention q=1 kv=448 +bias",
            out(small.reshape([1, 1, 384])),
        ));
        Ok(results)
    }
}

fn main() -> anyhow::Result<()> {
    let reference = backend::run(BackendKind::Flex, Ops)?;
    for kind in backend::available()
        .into_iter()
        .filter(|&k| k != BackendKind::Flex)
    {
        println!("== {kind} vs flex");
        for ((name, expected), (_, actual)) in reference.iter().zip(backend::run(kind, Ops)?) {
            let err = ErrorStats::compare(&actual, expected);
            let flag = if err.max_rel.is_nan() || err.max_rel > 1e-3 {
                "  <-- MISMATCH"
            } else {
                ""
            };
            println!(
                "{name:<34} max|Δ| {:.2e}  rel {:.1e}{flag}",
                err.max_abs, err.max_rel
            );
        }
    }
    Ok(())
}
