//! Deterministic Monte Carlo uncertainty propagation with Xoshiro256++ PRNG,
//! sign validation, percentiles (p5/p50/p95), mean/std, and histogram bins.

use crate::ir::ModelIR;
use crate::resolver::{compile_cone, ResolveError};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Distribution {
    Uniform { low: f64, high: f64 },
    Normal { mean: f64, std: f64 },
    Lognormal { mu: f64, sigma: f64 },
}

impl Distribution {
    pub fn validate(&self) -> Result<(), String> {
        match *self {
            Distribution::Uniform { low, high } => {
                if low > high {
                    return Err(format!("uniform: low ({low}) must be <= high ({high})"));
                }
            }
            Distribution::Normal { std, .. } => {
                if std <= 0.0 {
                    return Err(format!("normal: std ({std}) must be > 0"));
                }
            }
            Distribution::Lognormal { sigma, .. } => {
                if sigma <= 0.0 {
                    return Err(format!("lognormal: sigma ({sigma}) must be > 0"));
                }
            }
        }
        Ok(())
    }

    pub fn has_mass_at_nonpositive(&self) -> bool {
        match *self {
            Distribution::Uniform { low, .. } => low <= 0.0,
            Distribution::Normal { .. } => true,
            Distribution::Lognormal { .. } => false,
        }
    }

    pub fn has_mass_at_negative(&self) -> bool {
        match *self {
            Distribution::Uniform { low, .. } => low < 0.0,
            Distribution::Normal { .. } => true,
            Distribution::Lognormal { .. } => false,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct UncertainSpec {
    pub name: String,
    pub distribution: Distribution,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct HistogramBin {
    pub lo: f64,
    pub hi: f64,
    pub count: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct MonteCarloResult {
    pub target: String,
    pub unit: String,
    pub sample_count: usize,
    pub failure_count: usize,
    pub mean: Option<f64>,
    pub std: Option<f64>,
    pub p05: Option<f64>,
    pub p50: Option<f64>,
    pub p95: Option<f64>,
    pub histogram: Vec<HistogramBin>,
}

/// Deterministic Xoshiro256++ PRNG seeded via SplitMix64 (zero external RNG crate deps).
#[derive(Clone, Debug)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    pub fn seed_from_u64(mut state: u64) -> Self {
        let mut next_sm64 = || {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm64(), next_sm64(), next_sm64(), next_sm64()],
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform float in `[0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal draw via Box-Muller transform.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-300);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    #[inline]
    pub fn draw(&mut self, dist: &Distribution) -> f64 {
        match *dist {
            Distribution::Uniform { low, high } => low + (high - low) * self.next_f64(),
            Distribution::Normal { mean, std } => mean + std * self.next_normal(),
            Distribution::Lognormal { mu, sigma } => (mu + sigma * self.next_normal()).exp(),
        }
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let idx = (p / 100.0) * ((n - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = idx - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn build_histogram(sorted: &[f64], n_bins: usize) -> Vec<HistogramBin> {
    if sorted.is_empty() || n_bins == 0 {
        return Vec::new();
    }
    let min_v = sorted[0];
    let max_v = sorted[sorted.len() - 1];
    if (max_v - min_v).abs() <= 1e-300 {
        return vec![HistogramBin {
            lo: min_v,
            hi: max_v,
            count: sorted.len(),
        }];
    }
    let width = (max_v - min_v) / (n_bins as f64);
    let mut counts = vec![0usize; n_bins];
    for &v in sorted {
        let idx = (((v - min_v) / width).floor() as usize).min(n_bins - 1);
        counts[idx] += 1;
    }
    (0..n_bins)
        .map(|i| HistogramBin {
            lo: min_v + (i as f64) * width,
            hi: if i + 1 == n_bins {
                max_v
            } else {
                min_v + ((i + 1) as f64) * width
            },
            count: counts[i],
        })
        .collect()
}

/// Run Monte Carlo propagation for `target_name` over explicit `uncertain` specs.
pub fn run_monte_carlo(
    model: &ModelIR,
    target_name: &str,
    base_assignments: &HashMap<String, f64>,
    variants: &HashMap<String, String>,
    uncertain: &[UncertainSpec],
    n_samples: usize,
    seed: u64,
) -> Result<MonteCarloResult, String> {
    if n_samples == 0 {
        return Err("n_samples must be >= 1".to_string());
    }
    let target_id = model
        .var_id(target_name)
        .ok_or_else(|| format!("unknown target variable {target_name:?}"))?;

    // Validate uncertain specs & sign assumptions
    let mut uncertain_ids = Vec::with_capacity(uncertain.len());
    for spec in uncertain {
        spec.distribution.validate()?;
        let vid = model
            .var_id(&spec.name)
            .ok_or_else(|| format!("unknown uncertain variable {:?}", spec.name))?;
        let v = model.var(vid);
        if v.positive && spec.distribution.has_mass_at_nonpositive() {
            return Err(format!(
                "variable {:?} has positive=True but distribution has mass at non-positive values",
                spec.name
            ));
        }
        if v.nonnegative && spec.distribution.has_mass_at_negative() {
            return Err(format!(
                "variable {:?} has nonnegative=True but distribution has mass at negative values",
                spec.name
            ));
        }
        uncertain_ids.push(vid);
    }

    // Ensure uncertain inputs are present in base_assignments so cone pruning treats them as boundaries
    let mut cone_base = base_assignments.clone();
    for spec in uncertain {
        cone_base.entry(spec.name.clone()).or_insert(1.0);
    }
    let cone = compile_cone(model, target_name, &cone_base, variants)
        .map_err(|e: ResolveError| e.to_string())?;

    // Pre-draw all samples deterministically (same sequence regardless of single/multi-threaded eval)
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let n_u = uncertain.len();
    let mut draws: Vec<Vec<f64>> = Vec::with_capacity(n_u);
    for spec in uncertain {
        let mut col = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            col.push(rng.draw(&spec.distribution));
        }
        draws.push(col);
    }

    let eval_sample = |idx: usize, buf: &mut Vec<f64>, ov: &mut Vec<(u32, f64)>| -> f64 {
        ov.clear();
        for j in 0..n_u {
            ov.push((uncertain_ids[j], draws[j][idx]));
        }
        cone.eval_into(model, ov, buf)
    };

    #[cfg(feature = "rayon")]
    let raw_outputs: Vec<f64> = {
        use rayon::prelude::*;
        if n_samples >= 2048 {
            (0..n_samples)
                .into_par_iter()
                .map_init(
                    || (vec![0.0; model.variables.len()], Vec::with_capacity(n_u)),
                    |(buf, ov), idx| eval_sample(idx, buf, ov),
                )
                .collect()
        } else {
            let mut buf = vec![0.0; model.variables.len()];
            let mut ov = Vec::with_capacity(n_u);
            (0..n_samples)
                .map(|idx| eval_sample(idx, &mut buf, &mut ov))
                .collect()
        }
    };

    #[cfg(not(feature = "rayon"))]
    let raw_outputs: Vec<f64> = {
        let mut buf = vec![0.0; model.variables.len()];
        let mut ov = Vec::with_capacity(n_u);
        (0..n_samples)
            .map(|idx| eval_sample(idx, &mut buf, &mut ov))
            .collect()
    };

    let mut finite: Vec<f64> = raw_outputs.into_iter().filter(|v| v.is_finite()).collect();
    let failure_count = n_samples - finite.len();

    if finite.is_empty() {
        return Ok(MonteCarloResult {
            target: target_name.to_string(),
            unit: model.var(target_id).units.clone(),
            sample_count: n_samples,
            failure_count,
            mean: None,
            std: None,
            p05: None,
            p50: None,
            p95: None,
            histogram: Vec::new(),
        });
    }

    finite.sort_by(|a, b| a.total_cmp(b));
    let n_f = finite.len() as f64;
    let mean = finite.iter().sum::<f64>() / n_f;
    let var = if finite.len() > 1 {
        finite.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n_f - 1.0)
    } else {
        0.0
    };
    let std = var.sqrt();
    let p05 = percentile_sorted(&finite, 5.0);
    let p50 = percentile_sorted(&finite, 50.0);
    let p95 = percentile_sorted(&finite, 95.0);
    let histogram = build_histogram(&finite, 20);

    Ok(MonteCarloResult {
        target: target_name.to_string(),
        unit: model.var(target_id).units.clone(),
        sample_count: n_samples,
        failure_count,
        mean: Some(mean),
        std: Some(std),
        p05: Some(p05),
        p50: Some(p50),
        p95: Some(p95),
        histogram,
    })
}
