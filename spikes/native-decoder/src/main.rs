//! Spike: Parakeet TDT greedy decoding with a native decoder step (int8 weights, NEON dot
//! products; or float32 weights through Accelerate's `cblas_sgemv`) against the package's
//! Core ML decoder, on the package's own encoder output (README.md).
//!
//! ```sh
//! cargo run --release -- <parakeet package> <wav or directory of wavs>... [--runs N]
//! ```

use std::{
    arch::aarch64::*,
    collections::HashMap,
    error::Error,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use transcribe_coreml::{ComputeUnits, DataType, F16, Model, ModelOptions, MultiArray};

type Res<T> = Result<T, Box<dyn Error>>;

// Weights, read from the compiled Core ML decoder ------------------------------------------

/// `model.mil` and `weights/weight.bin` of a compiled ML program.
struct Blobs {
    mil: String,
    bin: Vec<u8>,
}

impl Blobs {
    fn open(dir: &Path) -> Res<Self> {
        Ok(Self {
            mil: fs::read_to_string(dir.join("model.mil"))?,
            bin: fs::read(dir.join("weights/weight.bin"))?,
        })
    }

    fn has(&self, name: &str) -> bool {
        self.mil.contains(&format!("> {name} = const()"))
    }

    /// A float16 constant's shape and values: `tensor<fp16, [..]> NAME = const()[..,
    /// BLOBFILE(.., offset = uint64(N))]`; at N, a 64-byte header (0xDEADBEEF, data type,
    /// byte count, data offset).
    fn tensor(&self, name: &str) -> Res<(Vec<usize>, Vec<f32>)> {
        let key = format!("> {name} = const()");
        let at = self.mil.find(&key).ok_or(format!("no constant {name}"))?;
        let ty = "tensor<fp16, [";
        let start = self.mil[..at].rfind(ty).ok_or("no type")? + ty.len();
        let shape = self.mil[start..at]
            .split(']')
            .next()
            .unwrap_or_default()
            .split(',')
            .map(|d| d.trim().parse())
            .collect::<Result<Vec<usize>, _>>()?;
        let rest = &self.mil[at..];
        let key = "offset = uint64(";
        let from = rest.find(key).ok_or("no offset")? + key.len();
        let offset: usize = rest[from..].split(')').next().unwrap_or_default().parse()?;
        let header = &self.bin[offset..offset + 64];
        let word = |i: usize| u64::from_le_bytes(header[i..i + 8].try_into().unwrap()) as usize;
        assert_eq!(
            &header[..4],
            &0xDEAD_BEEFu32.to_le_bytes(),
            "{name}: blob sentinel"
        );
        let (size, data) = (word(8), word(16));
        assert_eq!(
            size,
            shape.iter().product::<usize>() * 2,
            "{name}: blob size"
        );
        let values = self.bin[data..data + size]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| F16(u16::from_le_bytes(b)).to_f32())
            .collect();
        Ok((shape, values))
    }
}

// Matrices ---------------------------------------------------------------------------------

/// Row-major int8 weights with one scale per row (symmetric, max |w| -> 127).
struct Q8 {
    rows: usize,
    cols: usize,
    q: Vec<i8>,
    scale: Vec<f32>,
}

impl Q8 {
    fn new(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 16, 0);
        let mut q = vec![0i8; rows * cols];
        let mut scale = vec![1f32; rows];
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let max = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            if max > 0.0 {
                scale[r] = max / 127.0;
            }
            for (d, v) in q[r * cols..(r + 1) * cols].iter_mut().zip(row) {
                *d = (v / scale[r]).round() as i8;
            }
        }
        Self {
            rows,
            cols,
            q,
            scale,
        }
    }
}

/// `x` as int8 with one scale (symmetric); returns the scale.
fn quantize(x: &[f32], out: &mut [i8]) -> f32 {
    let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
    let inv = 1.0 / scale;
    for (o, v) in out.iter_mut().zip(x) {
        *o = (v * inv).round() as i8;
    }
    scale
}

/// `out[r] (+)= scale[r] * xs * Σ_k q[r, k] x[k]`, four rows at a time with two
/// accumulators each (SDOT: 16 int8 products per instruction).
#[target_feature(enable = "dotprod")]
unsafe fn gemv_q8(m: &Q8, x: &[i8], xs: f32, out: &mut [f32], add: bool) {
    let (rows, cols) = (m.rows, m.cols);
    assert!(x.len() >= cols && out.len() >= rows);
    let xp = x.as_ptr();
    let mut store = |r: usize, sum: i32| {
        let v = sum as f32 * m.scale[r] * xs;
        out[r] = if add { out[r] + v } else { v };
    };
    // SAFETY: every load is within `m.q` (row r < rows, k + 16 <= cols) or `x`.
    unsafe {
        let mut r = 0;
        while r + 4 <= rows {
            let p = m.q.as_ptr().add(r * cols);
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
            while k < cols {
                let x0 = vld1q_s8(xp.add(k));
                a0 = vdotq_s32(a0, vld1q_s8(p.add(k)), x0);
                a1 = vdotq_s32(a1, vld1q_s8(p.add(cols + k)), x0);
                a2 = vdotq_s32(a2, vld1q_s8(p.add(2 * cols + k)), x0);
                a3 = vdotq_s32(a3, vld1q_s8(p.add(3 * cols + k)), x0);
                k += 16;
            }
            store(r, vaddvq_s32(vaddq_s32(a0, b0)));
            store(r + 1, vaddvq_s32(vaddq_s32(a1, b1)));
            store(r + 2, vaddvq_s32(vaddq_s32(a2, b2)));
            store(r + 3, vaddvq_s32(vaddq_s32(a3, b3)));
            r += 4;
        }
        while r < rows {
            let p = m.q.as_ptr().add(r * cols);
            let mut a = vdupq_n_s32(0);
            for k in (0..cols).step_by(16) {
                a = vdotq_s32(a, vld1q_s8(p.add(k)), vld1q_s8(xp.add(k)));
            }
            store(r, vaddvq_s32(a));
            r += 1;
        }
    }
}

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemv(
        order: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        incx: i32,
        beta: f32,
        y: *mut f32,
        incy: i32,
    );
    fn vvtanhf(y: *mut f32, x: *const f32, n: *const i32);
}

/// `x = tanh(x)` (vForce).
fn tanh_in_place(x: &mut [f32]) {
    let n = x.len() as i32;
    // SAFETY: vForce allows `y == x`; `n` is the length.
    unsafe { vvtanhf(x.as_mut_ptr(), x.as_ptr(), &n) }
}

/// A decoder matrix: int8 (native kernel) or float32 (Accelerate).
enum Matrix {
    Q8(Q8),
    F32 {
        w: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl Matrix {
    fn new(w: Vec<f32>, rows: usize, cols: usize, int8: bool) -> Self {
        if int8 {
            Self::Q8(Q8::new(&w, rows, cols))
        } else {
            Self::F32 { w, rows, cols }
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Q8(m) => m.q.len() + 4 * m.scale.len(),
            Self::F32 { w, .. } => 4 * w.len(),
        }
    }

    /// `out (+)= self · x`.
    fn apply(&self, x: &[f32], out: &mut [f32], add: bool, scratch: &mut Vec<i8>) {
        match self {
            Self::Q8(m) => {
                scratch.resize(m.cols, 0);
                let xs = quantize(&x[..m.cols], scratch);
                // SAFETY: the CPU has dot products (every Apple silicon Mac).
                unsafe { gemv_q8(m, scratch, xs, out, add) }
            }
            Self::F32 { w, rows, cols } => {
                // SAFETY: `w` is rows × cols, `x` has cols values, `out` rows.
                assert!(x.len() >= *cols && out.len() >= *rows);
                unsafe {
                    cblas_sgemv(
                        101,
                        111,
                        *rows as i32,
                        *cols as i32,
                        1.0,
                        w.as_ptr(),
                        *cols as i32,
                        x.as_ptr(),
                        1,
                        if add { 1.0 } else { 0.0 },
                        out.as_mut_ptr(),
                        1,
                    )
                }
            }
        }
    }
}

// The native decoder ------------------------------------------------------------------------

struct Layer {
    ih: Matrix,
    hh: Matrix,
    bias: Vec<f32>, // b_ih + b_hh
}

/// Parakeet's prediction network (embedding, LSTM layers) and joint (`joint.pred`, ReLU,
/// `joint.joint_net.2`); the joint's encoder projection is in the encoder.
struct Native {
    hidden: usize,
    embed: Vec<f32>,
    layers: Vec<Layer>,
    pred: Matrix,
    pred_b: Vec<f32>,
    out: Matrix,
    out_b: Vec<f32>,
    outputs: usize,
    /// Float32 rows of `joint.joint_net.2` computed from the unquantized joint input (the
    /// duration logits, with `exact_durations`), and how many.
    exact: Vec<f32>,
    exact_rows: usize,
}

/// LSTM state, `[layers, hidden]`.
#[derive(Clone)]
struct State {
    h: Vec<f32>,
    c: Vec<f32>,
}

#[derive(Default)]
struct Scratch {
    q: Vec<i8>,
    gates: Vec<f32>,
    z: Vec<f32>,
}

impl Native {
    fn load(blobs: &Blobs, int8: bool, exact_rows: usize) -> Res<Self> {
        let p = "b_decoder__prediction__";
        let (embed_shape, embed) = blobs.tensor(&format!("{p}embed__weight_to_fp16"))?;
        let hidden = embed_shape[1];
        let mut layers = Vec::new();
        while blobs.has(&format!(
            "{p}dec_rnn__lstm__weight_ih_l{}_to_fp16",
            layers.len()
        )) {
            let l = layers.len();
            let t = |n: &str| blobs.tensor(&format!("{p}dec_rnn__lstm__{n}_l{l}_to_fp16"));
            let ((s, ih), (_, hh)) = (t("weight_ih")?, t("weight_hh")?);
            let ((_, bi), (_, bh)) = (t("bias_ih")?, t("bias_hh")?);
            layers.push(Layer {
                ih: Matrix::new(ih, s[0], s[1], int8),
                hh: Matrix::new(hh, s[0], hidden, int8),
                bias: bi.iter().zip(&bh).map(|(a, b)| a + b).collect(),
            });
        }
        let (ps, pred) = blobs.tensor("b_joint__pred__weight_to_fp16")?;
        let (_, pred_b) = blobs.tensor("b_joint__pred__bias_to_fp16")?;
        let (os, out) = blobs.tensor("b_joint__joint_net__2__weight_to_fp16")?;
        let (_, out_b) = blobs.tensor("b_joint__joint_net__2__bias_to_fp16")?;
        let exact = out[(os[0] - exact_rows) * os[1]..].to_vec();
        Ok(Self {
            exact,
            exact_rows,
            hidden,
            embed,
            layers,
            pred: Matrix::new(pred, ps[0], ps[1], int8),
            pred_b,
            out: Matrix::new(out, os[0], os[1], int8),
            out_b,
            outputs: os[0],
        })
    }

    /// Bytes a step reads: the LSTM layers and the joint (one embedding row aside).
    fn step_bytes(&self) -> usize {
        let lstm: usize = self
            .layers
            .iter()
            .map(|l| l.ih.bytes() + l.hh.bytes())
            .sum();
        lstm + self.pred.bytes() + self.out.bytes()
    }

    fn state(&self) -> State {
        let n = self.layers.len() * self.hidden;
        State {
            h: vec![0.0; n],
            c: vec![0.0; n],
        }
    }

    /// The prediction network on `label` from `from`: the new state into `to` and the
    /// joint's projection of its output into `g`.
    fn predict(&self, label: usize, from: &State, to: &mut State, g: &mut [f32], s: &mut Scratch) {
        let h = self.hidden;
        s.gates.resize(4 * h, 0.0);
        for (l, layer) in self.layers.iter().enumerate() {
            let x = if l == 0 {
                &self.embed[label * h..(label + 1) * h]
            } else {
                &to.h[(l - 1) * h..l * h]
            };
            s.gates.copy_from_slice(&layer.bias);
            layer.ih.apply(x, &mut s.gates, true, &mut s.q);
            layer
                .hh
                .apply(&from.h[l * h..(l + 1) * h], &mut s.gates, true, &mut s.q);
            // σ(x) = (1 + tanh(x / 2)) / 2: gates i, f, o halved, then one tanh for all four.
            for (j, v) in s.gates.iter_mut().enumerate() {
                if !(2 * h..3 * h).contains(&j) {
                    *v *= 0.5;
                }
            }
            tanh_in_place(&mut s.gates);
            let (cs, hs) = (&mut to.c[l * h..(l + 1) * h], &mut to.h[l * h..(l + 1) * h]);
            for j in 0..h {
                let (i, f) = (0.5 + 0.5 * s.gates[j], 0.5 + 0.5 * s.gates[h + j]);
                cs[j] = f * from.c[l * h + j] + i * s.gates[2 * h + j];
                hs[j] = cs[j];
            }
            tanh_in_place(hs);
            for j in 0..h {
                hs[j] *= 0.5 + 0.5 * s.gates[3 * h + j];
            }
        }
        let last = (self.layers.len() - 1) * h;
        g.copy_from_slice(&self.pred_b);
        self.pred.apply(&to.h[last..last + h], g, true, &mut s.q);
    }

    /// The joint on one encoder frame and `g`: logits into `logits`.
    fn joint(&self, enc: &[f32], g: &[f32], logits: &mut [f32], s: &mut Scratch) {
        s.z.clear();
        s.z.extend(enc.iter().zip(g).map(|(e, g)| (e + g).max(0.0)));
        logits.copy_from_slice(&self.out_b);
        self.out.apply(&s.z, logits, true, &mut s.q);
        let (h, first) = (self.hidden, self.outputs - self.exact_rows);
        for r in 0..self.exact_rows {
            let w = &self.exact[r * h..(r + 1) * h];
            logits[first + r] =
                self.out_b[first + r] + w.iter().zip(&s.z).map(|(a, b)| a * b).sum::<f32>();
        }
    }
}

// Greedy TDT (packages/model-darwin/src/parakeet/model.rs, `decode`) ------------------------

struct Tdt {
    blank: usize,
    durations: Vec<usize>,
    max_symbols: u32,
}

type Tokens = Vec<(u32, u32, u32)>;

fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    best
}

impl Tdt {
    /// The TDT loop around `joint(t) -> logits`; `emit(token)` runs after each token.
    /// Returns the tokens and the number of steps.
    fn run(
        &self,
        frames: usize,
        mut joint: impl FnMut(usize, &mut Vec<f32>) -> Res<()>,
        mut emit: impl FnMut(usize) -> Res<()>,
    ) -> Res<(Tokens, usize)> {
        let (mut t, mut count, mut last_t, mut steps) = (0usize, 0u32, None::<usize>, 0);
        let mut tokens = Vec::new();
        let mut logits = Vec::new();
        while t < frames {
            joint(t, &mut logits)?;
            steps += 1;
            let token = argmax(&logits[..=self.blank]);
            let d = argmax(&logits[self.blank + 1..]);
            let mut duration = self.durations.get(d).copied().unwrap_or(0);
            if token == self.blank && duration == 0 {
                duration = 1;
            }
            let t_label = t;
            t += duration;
            if token != self.blank {
                count = if last_t == Some(t_label) {
                    count + 1
                } else {
                    1
                };
                last_t = Some(t_label);
                if count >= self.max_symbols && t == t_label && t < frames {
                    t += 1;
                }
                emit(token)?;
                tokens.push((token as u32, t_label as u32, duration as u32));
            }
        }
        Ok((tokens, steps))
    }
}

/// Core ML: one decoder call per step (prediction network and joint), as the crate runs it.
fn decode_coreml(
    decoder: &Model,
    tdt: &Tdt,
    enc: &[f32],
    frames: usize,
    hidden: usize,
    layers: usize,
    outputs: usize,
) -> Res<(Tokens, usize)> {
    let state = [layers, 1, hidden];
    let [h, c, hn, cn] = [(); 4].map(|_| MultiArray::zeros(&state, DataType::Float32));
    let (h, c, hn, cn) = (h?, c?, hn?, cn?);
    let pair = [(h, c), (hn, cn)];
    let frame = MultiArray::zeros(&[1, hidden], DataType::Float32)?;
    let label = MultiArray::from_slice(&[tdt.blank as i32], &[1])?;
    let logits = MultiArray::zeros(&[1, outputs], DataType::Float16)?;
    let cur = std::cell::Cell::new(0usize);
    tdt.run(
        frames,
        |t, out| {
            frame.write(&enc[t * hidden..(t + 1) * hidden])?;
            let p = &pair;
            let (i, n) = (cur.get(), 1 - cur.get());
            decoder.predict_into(
                &[
                    ("enc", &frame),
                    ("label", &label),
                    ("h", &p[i].0),
                    ("c", &p[i].1),
                ],
                &[("logits", &logits), ("h_out", &p[n].0), ("c_out", &p[n].1)],
            )?;
            logits.read_f32_into(out)?;
            Ok(())
        },
        |token| {
            label.write(&[token as i32])?;
            cur.set(1 - cur.get());
            Ok(())
        },
    )
}

/// Native: the prediction network runs once per emitted token (a blank leaves its input,
/// so its output, unchanged); the joint once per step. Returns the tokens, steps, and the
/// time in the prediction network and the joint.
fn decode_native(
    native: &Native,
    tdt: &Tdt,
    enc: &[f32],
    frames: usize,
) -> Res<(Tokens, usize, Duration, Duration)> {
    let h = native.hidden;
    let mut s = Scratch::default();
    let (mut state, mut next) = (native.state(), native.state());
    let mut g = vec![0f32; h];
    let (mut predict_time, mut joint_time) = (Duration::ZERO, Duration::ZERO);
    let start = Instant::now();
    native.predict(tdt.blank, &state, &mut next, &mut g, &mut s);
    predict_time += start.elapsed();
    let cell = std::cell::RefCell::new((
        &mut s,
        &mut state,
        &mut next,
        &mut g,
        &mut predict_time,
        &mut joint_time,
    ));
    let (tokens, steps) = tdt.run(
        frames,
        |t, out| {
            let mut c = cell.borrow_mut();
            let (s, _, _, g, _, jt) = &mut *c;
            out.resize(native.outputs, 0.0);
            let start = Instant::now();
            native.joint(&enc[t * h..(t + 1) * h], g, out, s);
            **jt += start.elapsed();
            Ok(())
        },
        |token| {
            let mut c = cell.borrow_mut();
            let (s, state, next, g, pt, _) = &mut *c;
            std::mem::swap(*state, *next);
            let start = Instant::now();
            native.predict(token, state, next, g, s);
            **pt += start.elapsed();
            Ok(())
        },
    )?;
    Ok((tokens, steps, predict_time, joint_time))
}

// The package's front end and encoder -------------------------------------------------------

struct Encoders {
    dir: PathBuf,
    buckets: Vec<usize>,
    units: (ComputeUnits, ComputeUnits),
    loaded: HashMap<usize, (Model, Model)>,
}

impl Encoders {
    /// `enc` rows (`[frames, hidden]`) and the valid frame count of `audio`.
    fn encode(&mut self, audio: &[f32]) -> Res<(Vec<f32>, usize)> {
        let n = *self
            .buckets
            .iter()
            .find(|&&b| b >= audio.len())
            .ok_or("audio longer than the largest bucket")?;
        if !self.loaded.contains_key(&n) {
            let load = |name: &str, units| {
                Model::load(
                    self.dir.join(format!("coreml/{name}.mlmodelc")),
                    &ModelOptions {
                        compute_units: units,
                        function: Some(format!("audio_{n}")),
                    },
                )
            };
            let models = (
                load("frontend", self.units.0)?,
                load("encoder", self.units.1)?,
            );
            self.loaded.insert(n, models);
        }
        let (frontend, encoder) = &self.loaded[&n];
        let mut padded = vec![0f32; n];
        padded[..audio.len()].copy_from_slice(audio);
        let input = MultiArray::from_slice(&padded, &[n])?;
        let length = MultiArray::from_slice(&[audio.len() as i32], &[1])?;
        let mel = frontend.predict(&[("audio", &input), ("length", &length)])?;
        let (mel, mel_length) = (mel.get("mel")?, mel.get("mel_length")?);
        let out = encoder.predict(&[("mel", &mel), ("mel_length", &mel_length)])?;
        let frames = out.get("enc_length")?.to_vec::<i32>()?[0] as usize;
        Ok((out.get("enc")?.to_f32()?, frames))
    }
}

fn read_wav(path: &Path) -> Res<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    assert_eq!(
        (spec.sample_rate, spec.channels),
        (16_000, 1),
        "{}: 16 kHz mono",
        path.display()
    );
    Ok(match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|s| s as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    })
}

/// Token edits (Levenshtein) between two sequences of token ids.
fn edits(a: &Tokens, b: &Tokens) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for x in a {
        let mut prev = row[0];
        row[0] += 1;
        for (j, y) in b.iter().enumerate() {
            let cur = row[j + 1];
            row[j + 1] = (prev + usize::from(x.0 != y.0))
                .min(row[j] + 1)
                .min(cur + 1);
            prev = cur;
        }
    }
    row[b.len()]
}

fn best<T>(runs: usize, mut f: impl FnMut() -> Res<T>) -> Res<(T, Duration)> {
    let mut fastest = Duration::MAX;
    let mut last = None;
    for _ in 0..runs {
        let start = Instant::now();
        let out = f()?;
        fastest = fastest.min(start.elapsed());
        last = Some(out);
    }
    Ok((last.expect("runs > 0"), fastest))
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn same(a: &Tokens, b: &Tokens) -> String {
    if a == b {
        "same".into()
    } else {
        let e = edits(a, b);
        if e == 0 {
            "timing".into()
        } else {
            format!("{e} edits")
        }
    }
}

fn main() -> Res<()> {
    let mut args = std::env::args().skip(1);
    let (mut runs, mut exact_durations, mut dump) = (5, false, None);
    let mut paths = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--runs" => runs = args.next().ok_or("--runs N")?.parse()?,
            "--exact-durations" => exact_durations = true,
            "--dump" => dump = Some(PathBuf::from(args.next().ok_or("--dump FILE")?)),
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    let usage = "usage: native-decoder-spike <parakeet package> <wav or directory>... [--runs N] [--exact-durations] [--dump FILE]";
    let dir = paths.first().cloned().ok_or(usage)?;
    let mut clips = Vec::new();
    for p in &paths[1..] {
        if p.is_dir() {
            let mut wavs: Vec<PathBuf> = fs::read_dir(p)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "wav"))
                .collect();
            wavs.sort();
            clips.extend(wavs);
        } else {
            clips.push(p.clone());
        }
    }
    if clips.is_empty() {
        return Err(usage.into());
    }

    let config: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    assert_eq!(
        config["coreml_version"], 2,
        "decoder returning logits (coreml_version 2)"
    );
    let units = |m: &str| {
        ComputeUnits::parse(
            manifest["models"][m]["compute_units"]
                .as_str()
                .unwrap_or("all"),
        )
        .unwrap_or_default()
    };
    let list = |key: &str| -> Res<Vec<usize>> {
        Ok(config[key]
            .as_array()
            .ok_or(key.to_string())?
            .iter()
            .map(|d| d.as_u64().unwrap_or(0) as usize)
            .collect())
    };
    let tdt = Tdt {
        blank: config["blank"].as_u64().ok_or("blank")? as usize,
        durations: list("durations")?,
        max_symbols: config["max_symbols"].as_u64().unwrap_or(10) as u32,
    };
    let mut encoders = Encoders {
        dir: dir.clone(),
        buckets: list("audio_buckets")?,
        units: (units("frontend"), units("encoder")),
        loaded: HashMap::new(),
    };

    let decoder_dir = dir.join("coreml/decoder.mlmodelc");
    let decoder = Model::load(
        &decoder_dir,
        &ModelOptions {
            compute_units: units("decoder"),
            function: None,
        },
    )?;
    let blobs = Blobs::open(&decoder_dir)?;
    let exact_rows = if exact_durations {
        tdt.durations.len()
    } else {
        0
    };
    let q8 = Native::load(&blobs, true, exact_rows)?;
    let f32 = Native::load(&blobs, false, 0)?;
    drop(blobs);
    let (hidden, layers, outputs) = (q8.hidden, q8.layers.len(), q8.outputs);
    println!(
        "{}: {layers} LSTM layers, hidden {hidden}, {outputs} joint outputs; a step reads {:.1} MB (int8) / {:.1} MB (float32); int8 duration logits {}; fastest of {runs} runs per clip, interleaved\n",
        dir.display(),
        q8.step_bytes() as f64 / 1e6,
        f32.step_bytes() as f64 / 1e6,
        if exact_durations { "float32" } else { "int8" },
    );
    println!(
        "| clip | frames | steps | tokens | Core ML ms | int8 ms (predict / joint) | float32 ms | Core ML vs float32 | int8 vs float32 | int8 vs Core ML |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let mut total = [Duration::ZERO; 3];
    let mut split = (Duration::ZERO, Duration::ZERO);
    let (mut all_steps, mut all_tokens) = (0, 0);
    let mut same_count = [0usize; 3];
    let mut edit_count = [0usize; 3];
    let mut dumped = serde_json::Map::new();
    for clip in &clips {
        let audio = read_wav(clip)?;
        let (enc, frames) = encoders.encode(&audio)?;
        let coreml = || decode_coreml(&decoder, &tdt, &enc, frames, hidden, layers, outputs);
        let int8 = || decode_native(&q8, &tdt, &enc, frames);
        let float = || decode_native(&f32, &tdt, &enc, frames);
        // Warm-up.
        coreml()?;
        int8()?;
        float()?;
        let mut t = [Duration::MAX; 3];
        let (mut rc, mut rq, mut rf) = (None, None, None);
        let mut pj = (Duration::MAX, Duration::MAX);
        for _ in 0..runs {
            let (r, d) = best(1, coreml)?;
            t[0] = t[0].min(d);
            rc = Some(r);
            let (r, d) = best(1, int8)?;
            if d < t[1] {
                pj = (r.2, r.3);
            }
            t[1] = t[1].min(d);
            rq = Some(r);
            let (r, d) = best(1, float)?;
            t[2] = t[2].min(d);
            rf = Some(r);
        }
        let ((tok_c, steps), (tok_q, ..), (tok_f, ..)) = (rc.unwrap(), rq.unwrap(), rf.unwrap());
        let name = clip
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        println!(
            "| {name} | {frames} | {steps} | {} | {:.2} | {:.2} ({:.2} / {:.2}) | {:.2} | {} | {} | {} |",
            tok_c.len(),
            ms(t[0]),
            ms(t[1]),
            ms(pj.0),
            ms(pj.1),
            ms(t[2]),
            same(&tok_c, &tok_f),
            same(&tok_q, &tok_f),
            same(&tok_q, &tok_c),
        );
        for (k, (a, b)) in [(&tok_c, &tok_f), (&tok_q, &tok_f), (&tok_q, &tok_c)]
            .into_iter()
            .enumerate()
        {
            same_count[k] += usize::from(a == b);
            edit_count[k] += edits(a, b);
        }
        for k in 0..3 {
            total[k] += t[k];
        }
        split.0 += pj.0;
        split.1 += pj.1;
        all_steps += steps;
        all_tokens += tok_f.len();
        let ids = |t: &Tokens| t.iter().map(|x| x.0).collect::<Vec<_>>();
        dumped.insert(
            name,
            serde_json::json!({"coreml": ids(&tok_c), "int8": ids(&tok_q), "float32": ids(&tok_f)}),
        );
    }
    let per = |d: Duration| d.as_secs_f64() * 1e6 / all_steps as f64;
    let n = clips.len();
    let cmp = |k: usize| {
        format!(
            "{}/{n} same, {} edits ({:.2} %)",
            same_count[k],
            edit_count[k],
            100.0 * edit_count[k] as f64 / all_tokens as f64
        )
    };
    println!(
        "| **all {n}** | | {all_steps} | {all_tokens} | {:.1} ({:.0} µs/step) | {:.1} ({:.0} µs/step; predict {:.1} / joint {:.1}) | {:.1} ({:.0} µs/step) | {} | {} | {} |",
        ms(total[0]),
        per(total[0]),
        ms(total[1]),
        per(total[1]),
        ms(split.0),
        ms(split.1),
        ms(total[2]),
        per(total[2]),
        cmp(0),
        cmp(1),
        cmp(2),
    );
    if let Some(path) = dump {
        fs::write(path, serde_json::to_vec_pretty(&dumped)?)?;
    }
    Ok(())
}
