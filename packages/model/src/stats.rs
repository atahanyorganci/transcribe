//! Small numeric helpers for comparing outputs against references.

use serde::Serialize;

/// Absolute error statistics of `actual` against `expected`.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ErrorStats {
    pub max_abs: f32,
    pub mean_abs: f32,
    /// `max_abs` divided by the largest magnitude in `expected`.
    pub max_rel: f32,
}

impl ErrorStats {
    pub fn compare(actual: &[f32], expected: &[f32]) -> Self {
        assert_eq!(actual.len(), expected.len(), "length mismatch");
        let (mut max_abs, mut sum, mut scale) = (0f32, 0f64, 0f32);
        for (&a, &e) in actual.iter().zip(expected) {
            let d = (a - e).abs();
            // NaN must fail loudly rather than compare as "small".
            max_abs = if d.is_nan() { f32::NAN } else { max_abs.max(d) };
            sum += f64::from(d);
            scale = scale.max(e.abs());
        }
        Self {
            max_abs,
            mean_abs: (sum / expected.len().max(1) as f64) as f32,
            max_rel: max_abs / scale.max(f32::MIN_POSITIVE),
        }
    }

    pub fn merge(self, other: Self) -> Self {
        Self {
            max_abs: self.max_abs.max(other.max_abs),
            mean_abs: self.mean_abs.max(other.mean_abs),
            max_rel: self.max_rel.max(other.max_rel),
        }
    }
}

/// Summary statistics of repeated timings, in milliseconds.
#[derive(Clone, Debug, Serialize)]
pub struct Timing {
    pub n: usize,
    pub min: f64,
    pub p10: f64,
    pub median: f64,
    pub p90: f64,
    pub max: f64,
    pub mean: f64,
}

impl Timing {
    pub fn from_ms(mut samples: Vec<f64>) -> Self {
        assert!(!samples.is_empty(), "no samples");
        samples.sort_by(f64::total_cmp);
        let q = |p: f64| samples[((samples.len() - 1) as f64 * p).round() as usize];
        Self {
            n: samples.len(),
            min: samples[0],
            p10: q(0.1),
            median: q(0.5),
            p90: q(0.9),
            max: samples[samples.len() - 1],
            mean: samples.iter().sum::<f64>() / samples.len() as f64,
        }
    }
}
