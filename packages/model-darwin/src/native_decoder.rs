//! Transducer decoder steps on the CPU with int8 weights (decision `REC-0030`): the
//! prediction network (embedding, LSTM layers) on the last label and the joint
//! (`joint.pred`, ReLU, `joint.joint_net.2`) on one encoder frame, from the package's
//! `weights.decoder` (`transducer-int8`, a safetensors file; `docs/spec/native-decoder.md`).
//!
//! Core ML runs this step on the CPU from float16 weights (24 MB for Parakeet TDT v3), more
//! than the performance cores' 16 MB L2 cache, so every call reads them from DRAM (lesson
//! `COREML-L-0001`); int8 weights (12 MB) stay in the cache, and the step takes less than
//! half the time. Every matrix is int8 with one float32 scale per row; its input is
//! quantized to int8 with one scale at each product, and the integer products are summed
//! exactly (NEON dot products). The joint's last `exact` rows (TDT's duration logits) are
//! float32 on the unquantized joint input. The rest is float32 arithmetic in a fixed order,
//! `exp` written out, as `transcribe_models.native_decoder` (Python) computes it: both
//! produce the same bits, so the Python twin's references hold this decoder token for token.

use std::arch::aarch64::{int8x16_t, int32x4_t, vaddq_s32, vaddvq_s32, vdupq_n_s32, vld1q_s8};

use serde::Deserialize;

/// The manifest's `kind` of the weights file.
pub(crate) const KIND: &str = "transducer-int8";

#[derive(Debug, thiserror::Error)]
#[error("decoder weights: {0}")]
pub struct NativeDecoderError(String);

/// `log2 e`, by its bits (as `transcribe_models.native_decoder` writes it).
const LOG2E: f32 = f32::from_bits(0x3FB8_AA3B);
/// `ln 2` split so that `k * LN2_HI` is exact for |k| < 2^15 (Cody and Waite).
const LN2_HI: f32 = f32::from_bits(0x3F31_8000);
const LN2_LO: f32 = f32::from_bits(0xB95E_8083);
/// `e^r` on |r| <= ln 2 / 2: Taylor to r^6, highest first (1/720, 1/120, 1/24, 1/6, 1/2,
/// 1, 1).
const EXP_POLY: [f32; 7] = [
    f32::from_bits(0x3AB6_0B61),
    f32::from_bits(0x3C08_8889),
    f32::from_bits(0x3D2A_AAAB),
    f32::from_bits(0x3E2A_AAAB),
    0.5,
    1.0,
    1.0,
];

/// `e^x` in float32: `x` clamped to [-87, 88], `k = rint(x log2 e)`, `r = (x - k ln2_hi) -
/// k ln2_lo`, `e^r` by Horner's rule, times `2^k`.
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let k = (x * LOG2E).round_ties_even();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut p = EXP_POLY[0];
    for c in &EXP_POLY[1..] {
        p = p * r + c;
    }
    p * f32::from_bits(((k as i32 + 127) as u32) << 23)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

fn tanh(x: f32) -> f32 {
    2.0 * sigmoid(2.0 * x) - 1.0
}

/// `x` as int8 with one scale into `q`: `s = max |x| / 127` (1 for zeros), `q = rint(x /
/// s)` clamped to ±127; returns `s`.
fn quantize(x: &[f32], q: &mut Vec<i8>) -> f32 {
    let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
    q.clear();
    q.extend(
        x.iter()
            .map(|v| (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8),
    );
    scale
}

/// `acc + dot products of a and b in groups of four` (SDOT; the intrinsic `vdotq_s32` is
/// newer than the workspace's minimum Rust).
#[inline(always)]
fn vdotq_s32(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut acc = acc;
    // SAFETY: an arithmetic instruction on registers; every Apple silicon CPU has it.
    unsafe {
        std::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// Row-major int8 weights with one scale per row; `cols` is a multiple of 16.
struct Matrix {
    rows: usize,
    cols: usize,
    q: Vec<i8>,
    scale: Vec<f32>,
}

impl Matrix {
    /// `out[r] += (f32(Σ_c q[r, c] x[c]) * scale[r]) * xs`.
    fn apply(&self, x: &[i8], xs: f32, out: &mut [f32]) {
        assert!(x.len() == self.cols && out.len() == self.rows);
        // SAFETY: every Apple silicon CPU has the dot-product instructions.
        unsafe { self.apply_dot(x, xs, out) }
    }

    /// [`Matrix::apply`] four rows at a time with two accumulators each.
    #[target_feature(enable = "dotprod")]
    unsafe fn apply_dot(&self, x: &[i8], xs: f32, out: &mut [f32]) {
        let (rows, cols) = (self.rows, self.cols);
        let xp = x.as_ptr();
        let mut store = |r: usize, sum: i32| out[r] += (sum as f32 * self.scale[r]) * xs;
        // SAFETY: every load is within `self.q` (row r < rows, k + 16 <= cols, `cols` a
        // multiple of 16) or `x` (`cols` long).
        unsafe {
            let mut r = 0;
            while r + 4 <= rows {
                let p = self.q.as_ptr().add(r * cols);
                let z = vdupq_n_s32(0);
                let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
                let mut k = 0;
                while k + 32 <= cols {
                    let (x0, x1) = (vld1q_s8(xp.add(k)), vld1q_s8(xp.add(k + 16)));
                    a0 = vdotq_s32(a0, vld1q_s8(p.add(k)), x0);
                    b0 = vdotq_s32(b0, vld1q_s8(p.add(k + 16)), x1);
                    a1 = vdotq_s32(a1, vld1q_s8(p.add(cols + k)), x0);
                    b1 = vdotq_s32(b1, vld1q_s8(p.add(cols + k + 16)), x1);
                    a2 = vdotq_s32(a2, vld1q_s8(p.add(2 * cols + k)), x0);
                    b2 = vdotq_s32(b2, vld1q_s8(p.add(2 * cols + k + 16)), x1);
                    a3 = vdotq_s32(a3, vld1q_s8(p.add(3 * cols + k)), x0);
                    b3 = vdotq_s32(b3, vld1q_s8(p.add(3 * cols + k + 16)), x1);
                    k += 32;
                }
                if k < cols {
                    let x0 = vld1q_s8(xp.add(k));
                    a0 = vdotq_s32(a0, vld1q_s8(p.add(k)), x0);
                    a1 = vdotq_s32(a1, vld1q_s8(p.add(cols + k)), x0);
                    a2 = vdotq_s32(a2, vld1q_s8(p.add(2 * cols + k)), x0);
                    a3 = vdotq_s32(a3, vld1q_s8(p.add(3 * cols + k)), x0);
                }
                store(r, vaddvq_s32(vaddq_s32(a0, b0)));
                store(r + 1, vaddvq_s32(vaddq_s32(a1, b1)));
                store(r + 2, vaddvq_s32(vaddq_s32(a2, b2)));
                store(r + 3, vaddvq_s32(vaddq_s32(a3, b3)));
                r += 4;
            }
            while r < rows {
                let p = self.q.as_ptr().add(r * cols);
                let mut a = vdupq_n_s32(0);
                for k in (0..cols).step_by(16) {
                    a = vdotq_s32(a, vld1q_s8(p.add(k)), vld1q_s8(xp.add(k)));
                }
                store(r, vaddvq_s32(a));
                r += 1;
            }
        }
    }
}

struct Layer {
    ih: Matrix,
    hh: Matrix,
    /// `b_ih + b_hh`.
    bias: Vec<f32>,
}

/// The weights file's step (module documentation).
pub(crate) struct NativeDecoder {
    hidden: usize,
    embed: Matrix,
    layers: Vec<Layer>,
    pred: Matrix,
    pred_bias: Vec<f32>,
    joint: Matrix,
    joint_bias: Vec<f32>,
    /// `[exact rows, joint hidden]`, float32.
    exact: Vec<f32>,
}

/// The LSTM state, `[layers, hidden]` each.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct State {
    h: Vec<f32>,
    c: Vec<f32>,
}

impl State {
    /// The state before the first label: zeros, `layers` × `hidden`.
    pub(crate) fn zeros(layers: usize, hidden: usize) -> Self {
        Self {
            h: vec![0.0; layers * hidden],
            c: vec![0.0; layers * hidden],
        }
    }
}

/// Buffers a step reuses.
#[derive(Default)]
pub(crate) struct Scratch {
    x: Vec<i8>,
    hq: Vec<i8>,
    gates: Vec<f32>,
    z: Vec<f32>,
}

/// A safetensors file's tensors: `[header length u64 LE][JSON header][data]`.
struct Tensors<'a> {
    header: std::collections::HashMap<String, TensorEntry>,
    data: &'a [u8],
}

#[derive(Deserialize)]
struct TensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn invalid(message: impl Into<String>) -> NativeDecoderError {
    NativeDecoderError(message.into())
}

impl<'a> Tensors<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, NativeDecoderError> {
        let n = bytes
            .get(..8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")) as usize)
            .ok_or_else(|| invalid("no header"))?;
        let text = bytes
            .get(8..8 + n)
            .ok_or_else(|| invalid("truncated header"))?;
        let value: serde_json::Value =
            serde_json::from_slice(text).map_err(|e| invalid(format!("header: {e}")))?;
        let mut header = std::collections::HashMap::new();
        for (name, entry) in value.as_object().ok_or_else(|| invalid("header"))? {
            if name != "__metadata__" {
                let entry: TensorEntry = serde_json::from_value(entry.clone())
                    .map_err(|e| invalid(format!("{name}: {e}")))?;
                header.insert(name.clone(), entry);
            }
        }
        Ok(Self {
            header,
            data: &bytes[8 + n..],
        })
    }

    fn has(&self, name: &str) -> bool {
        self.header.contains_key(name)
    }

    fn raw(
        &self,
        name: &str,
        dtype: &str,
        size: usize,
    ) -> Result<(&[u8], &[usize]), NativeDecoderError> {
        let entry = self
            .header
            .get(name)
            .ok_or_else(|| invalid(format!("no tensor `{name}`")))?;
        if entry.dtype != dtype {
            return Err(invalid(format!(
                "`{name}` is {}, expected {dtype}",
                entry.dtype
            )));
        }
        let [start, end] = entry.data_offsets;
        let count: usize = entry.shape.iter().product();
        let bytes = self
            .data
            .get(start..end)
            .filter(|b| b.len() == count * size)
            .ok_or_else(|| invalid(format!("`{name}`: bad data offsets")))?;
        Ok((bytes, &entry.shape))
    }

    fn i8(&self, name: &str) -> Result<(Vec<i8>, Vec<usize>), NativeDecoderError> {
        let (bytes, shape) = self.raw(name, "I8", 1)?;
        Ok((bytes.iter().map(|&b| b as i8).collect(), shape.to_vec()))
    }

    fn f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), NativeDecoderError> {
        let (bytes, shape) = self.raw(name, "F32", 4)?;
        let values = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b));
        Ok((values.collect(), shape.to_vec()))
    }

    fn matrix(&self, prefix: &str) -> Result<Matrix, NativeDecoderError> {
        let (q, shape) = self.i8(&format!("{prefix}.q"))?;
        let (scale, scale_shape) = self.f32(&format!("{prefix}.scale"))?;
        match shape[..] {
            [rows, cols] if scale_shape == [rows] && cols % 16 == 0 => Ok(Matrix {
                rows,
                cols,
                q,
                scale,
            }),
            _ => Err(invalid(format!(
                "`{prefix}`: shape {shape:?}, scales {scale_shape:?}"
            ))),
        }
    }

    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>, NativeDecoderError> {
        let (values, shape) = self.f32(name)?;
        if shape != [len] {
            return Err(invalid(format!(
                "`{name}`: shape {shape:?}, expected [{len}]"
            )));
        }
        Ok(values)
    }
}

impl NativeDecoder {
    /// Reads the weights file (`bytes`).
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, NativeDecoderError> {
        let t = Tensors::parse(bytes)?;
        let embed = t.matrix("embed")?;
        let hidden = embed.cols;
        let mut layers = Vec::new();
        while t.has(&format!("lstm.{}.bias", layers.len())) {
            let p = format!("lstm.{}", layers.len());
            let (ih, hh) = (t.matrix(&format!("{p}.ih"))?, t.matrix(&format!("{p}.hh"))?);
            // Every layer's input is `hidden` wide: the embedding or the layer below.
            if ih.rows != 4 * hidden
                || ih.cols != hidden
                || hh.rows != 4 * hidden
                || hh.cols != hidden
            {
                return Err(invalid(format!(
                    "`{p}`: shapes don't match hidden {hidden}"
                )));
            }
            let bias = t.vector(&format!("{p}.bias"), 4 * hidden)?;
            layers.push(Layer { ih, hh, bias });
        }
        if layers.is_empty() {
            return Err(invalid("no LSTM layers"));
        }
        let pred = t.matrix("pred")?;
        let joint = t.matrix("joint")?;
        if pred.cols != hidden || joint.cols != pred.rows {
            return Err(invalid("`pred` and `joint` shapes don't match"));
        }
        let (exact, shape) = t.f32("joint.exact")?;
        if shape.len() != 2 || shape[1] != joint.cols || shape[0] > joint.rows {
            return Err(invalid(format!("`joint.exact`: shape {shape:?}")));
        }
        Ok(Self {
            hidden,
            pred_bias: t.vector("pred.bias", pred.rows)?,
            joint_bias: t.vector("joint.bias", joint.rows)?,
            embed,
            layers,
            pred,
            joint,
            exact,
        })
    }

    /// Logits per step: tokens (blank included), then durations (TDT).
    pub(crate) fn outputs(&self) -> usize {
        self.joint.rows
    }

    /// Width of `g` ([`NativeDecoder::predict`]) and of an encoder frame.
    pub(crate) fn joint_hidden(&self) -> usize {
        self.pred.rows
    }

    /// Embedding rows: the vocabulary and blank.
    pub(crate) fn labels(&self) -> usize {
        self.embed.rows
    }

    /// The state before the first label: zeros.
    pub(crate) fn state(&self) -> State {
        State::zeros(self.layers.len(), self.hidden)
    }

    /// The prediction network on `label` from `from`: the state after `label` into `to` and
    /// `joint.pred` of its output into `g` (`[joint_hidden]`).
    pub(crate) fn predict(
        &self,
        label: usize,
        from: &State,
        to: &mut State,
        g: &mut [f32],
        s: &mut Scratch,
    ) {
        let h = self.hidden;
        let e = &self.embed;
        s.x.clear();
        s.x.extend_from_slice(&e.q[label * e.cols..(label + 1) * e.cols]);
        let mut xs = e.scale[label];
        for (l, layer) in self.layers.iter().enumerate() {
            let hs = quantize(&from.h[l * h..(l + 1) * h], &mut s.hq);
            s.gates.clear();
            s.gates.extend_from_slice(&layer.bias);
            layer.ih.apply(&s.x, xs, &mut s.gates);
            layer.hh.apply(&s.hq, hs, &mut s.gates);
            let (c_from, gates) = (&from.c[l * h..(l + 1) * h], &s.gates);
            let (c_to, h_to) = (&mut to.c[l * h..(l + 1) * h], &mut to.h[l * h..(l + 1) * h]);
            for j in 0..h {
                let (i, f) = (sigmoid(gates[j]), sigmoid(gates[h + j]));
                let (g, o) = (tanh(gates[2 * h + j]), sigmoid(gates[3 * h + j]));
                c_to[j] = f * c_from[j] + i * g;
                h_to[j] = o * tanh(c_to[j]);
            }
            xs = quantize(&to.h[l * h..(l + 1) * h], &mut s.x);
        }
        g.copy_from_slice(&self.pred_bias);
        self.pred.apply(&s.x, xs, g);
    }

    /// The joint on one encoder frame (`[joint_hidden]`) and `g`: the logits into `logits`
    /// (`[outputs]`).
    pub(crate) fn joint(&self, frame: &[f32], g: &[f32], logits: &mut [f32], s: &mut Scratch) {
        s.z.clear();
        s.z.extend(frame.iter().zip(g).map(|(e, g)| (e + g).max(0.0)));
        let zs = quantize(&s.z, &mut s.x);
        logits.copy_from_slice(&self.joint_bias);
        self.joint.apply(&s.x, zs, logits);
        let cols = self.joint.cols;
        let first = self.joint.rows - self.exact.len() / cols;
        for (r, w) in self.exact.chunks_exact(cols).enumerate() {
            let mut sum = 0f32;
            for (w, z) in w.iter().zip(&s.z) {
                sum += w * z;
            }
            logits[first + r] = self.joint_bias[first + r] + sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_within_a_few_ulps() {
        let mut worst = 0f64;
        let mut x = -87.0f32;
        while x < 88.0 {
            let want = (x as f64).exp();
            worst = worst.max(((exp(x) as f64) - want).abs() / want);
            x += 0.001;
        }
        assert!(worst < 5.0 * f64::from(f32::EPSILON) / 2.0, "{worst}");
        assert_eq!(exp(0.0), 1.0);
        assert!((tanh(0.5) - 0.5f32.tanh()).abs() < 2e-7);
        assert!((sigmoid(-3.0) - 1.0 / (1.0 + 3f32.exp())).abs() < 1e-7);
    }

    #[test]
    fn quantizes_to_the_nearest_even_step() {
        let mut q = Vec::new();
        assert_eq!(
            quantize(&[127.0, -63.5, 0.5, 1.5, 2.5, -200.0], &mut q),
            200.0 / 127.0
        );
        assert_eq!(quantize(&[127.0, -63.5, 0.5, 1.5, 2.5], &mut q), 1.0);
        assert_eq!(q, vec![127, -64, 0, 2, 2]);
        assert_eq!(quantize(&[0.0; 3], &mut q), 1.0);
        assert_eq!(q, vec![0, 0, 0]);
    }

    #[test]
    fn dot_products_are_exact() {
        let (rows, cols) = (7, 48);
        let q: Vec<i8> = (0..rows * cols)
            .map(|i| ((i * 37) % 255) as u8 as i8)
            .collect();
        let x: Vec<i8> = (0..cols).map(|i| ((i * 11) % 255) as u8 as i8).collect();
        let m = Matrix {
            rows,
            cols,
            q: q.clone(),
            scale: (0..rows).map(|r| 0.5 + r as f32).collect(),
        };
        let mut out = vec![1.0f32; rows];
        m.apply(&x, 0.25, &mut out);
        for r in 0..rows {
            let sum: i32 = (0..cols)
                .map(|c| i32::from(q[r * cols + c]) * i32::from(x[c]))
                .sum();
            assert_eq!(out[r], 1.0 + (sum as f32 * m.scale[r]) * 0.25);
        }
    }
}
