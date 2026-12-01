//! Sobol quasi-Monte Carlo sequence generator and Saltelli/Jansen sensitivity
//! indices (first-order S_i and total-order S_Ti).

use crate::ir::ModelIR;
use crate::monte_carlo::Xoshiro256PlusPlus;
use crate::resolver::{compile_cone, ResolveError};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SobolParam {
    pub name: String,
    pub label: String,
    pub lo: f64,
    pub hi: f64,
    pub log_uniform: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SobolRow {
    pub var: String,
    pub label: String,
    pub first_order: f64,
    pub total_order: f64,
    pub share: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SobolResult {
    pub target: String,
    pub unit: String,
    pub n_samples: usize,
    pub rows: Vec<SobolRow>,
}

/// Primitive polynomials (degree s, coefficient bits a, initial direction numbers m_1..m_s)
/// from Joe & Kuo (2008/2010) for dimensions 2..=32 (dim 1 is standard van der Corput).
const SOBOL_POLY: &[(u32, u32, &[u32])] = &[
    (1, 0, &[1]),
    (2, 1, &[1, 3]),
    (3, 1, &[1, 3, 1]),
    (3, 2, &[1, 1, 1]),
    (4, 1, &[1, 1, 3, 3]),
    (4, 4, &[1, 3, 5, 13]),
    (5, 2, &[1, 1, 5, 5, 17]),
    (5, 4, &[1, 1, 5, 5, 5]),
    (5, 7, &[1, 1, 7, 11, 19]),
    (5, 11, &[1, 1, 5, 1, 1]),
    (5, 13, &[1, 1, 1, 3, 11]),
    (5, 14, &[1, 3, 5, 5, 31]),
    (6, 1, &[1, 3, 3, 9, 7, 49]),
    (6, 13, &[1, 1, 1, 15, 21, 21]),
    (6, 16, &[1, 3, 1, 13, 27, 49]),
    (6, 19, &[1, 1, 1, 15, 7, 5]),
    (6, 22, &[1, 3, 1, 15, 13, 25]),
    (6, 25, &[1, 1, 5, 5, 19, 61]),
    (7, 1, &[1, 3, 7, 11, 23, 15, 103]),
    (7, 4, &[1, 3, 7, 13, 13, 15, 69]),
    (7, 7, &[1, 1, 3, 13, 7, 35, 63]),
    (7, 8, &[1, 3, 5, 9, 1, 25, 53]),
    (7, 14, &[1, 3, 1, 13, 9, 35, 107]),
    (7, 19, &[1, 3, 5, 15, 17, 61, 47]),
    (7, 21, &[1, 1, 5, 11, 27, 53, 69]),
    (7, 28, &[1, 3, 7, 7, 21, 61, 55]),
    (7, 31, &[1, 1, 1, 9, 23, 37, 97]),
    (7, 32, &[1, 3, 3, 5, 19, 33, 3]),
    (7, 37, &[1, 1, 3, 13, 11, 7, 37]),
    (7, 41, &[1, 1, 7, 13, 25, 5, 83]),
    (7, 42, &[1, 3, 5, 11, 7, 11, 103]),
];

fn build_direction_numbers(dim: usize) -> Vec<[u32; 32]> {
    let mut dirs = Vec::with_capacity(dim);
    // Dimension 0: standard van der Corput base 2
    let mut v0 = [0u32; 32];
    for (i, slot) in v0.iter_mut().enumerate() {
        *slot = 1u32 << (31 - i);
    }
    dirs.push(v0);

    for d in 1..dim {
        let mut v = [0u32; 32];
        if d - 1 < SOBOL_POLY.len() {
            let (s, a, m) = SOBOL_POLY[d - 1];
            let s_us = s as usize;
            for i in 0..s_us {
                v[i] = m[i] << (31 - i);
            }
            for i in s_us..32 {
                let mut val = v[i - s_us] ^ (v[i - s_us] >> s);
                for k in 1..s_us {
                    if ((a >> (s_us - 1 - k)) & 1) != 0 {
                        val ^= v[i - k];
                    }
                }
                v[i] = val;
            }
        } else {
            // Fallback digital shift for >32 dims
            let mut rng = Xoshiro256PlusPlus::seed_from_u64((d as u64).wrapping_mul(0x9e3779b97f4a7c15));
            for i in 0..32 {
                let mask = u32::MAX >> (31 - i);
                let odd = ((rng.next_u64() as u32) & mask) | 1;
                v[i] = odd << (31 - i);
            }
        }
        dirs.push(v);
    }
    dirs
}

/// Generate `n` scrambled Sobol points in `[0, 1)^dim` using Owen-like Cranley-Patterson digital shift.
pub fn sobol_points(n: usize, dim: usize, seed: u64) -> Vec<Vec<f64>> {
    let dirs = build_direction_numbers(dim);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let shifts: Vec<u32> = (0..dim).map(|_| rng.next_u64() as u32).collect();

    let mut state = vec![0u32; dim];
    let mut pts = Vec::with_capacity(n);
    let inv_2_32 = 1.0 / 4294967296.0;

    for i in 0..n {
        if i > 0 {
            let c = i.trailing_zeros() as usize;
            if c < 32 {
                for d in 0..dim {
                    state[d] ^= dirs[d][c];
                }
            }
        }
        let mut row = Vec::with_capacity(dim);
        for d in 0..dim {
            let scrambled = state[d] ^ shifts[d];
            row.push((scrambled as f64 + 0.5) * inv_2_32);
        }
        pts.push(row);
    }
    pts
}

#[inline]
fn map_unit(u: f64, param: &SobolParam) -> f64 {
    if param.log_uniform && param.lo > 0.0 && param.hi > 0.0 {
        (param.lo.ln() + u * (param.hi.ln() - param.lo.ln())).exp()
    } else {
        param.lo + u * (param.hi - param.lo)
    }
}

/// Run Jansen Sobol first-order and total-order sensitivity analysis on `target_name`.
/// Uses `log(y)` when `use_log_output` is true (matching `gpu_stack/drivers.py` relative spread).
pub fn run_sobol(
    model: &ModelIR,
    target_name: &str,
    base_assignments: &HashMap<String, f64>,
    variants: &HashMap<String, String>,
    params: &[SobolParam],
    n_samples: usize,
    seed: u64,
    use_log_output: bool,
) -> Result<SobolResult, String> {
    let target_id = model
        .var_id(target_name)
        .ok_or_else(|| format!("unknown target variable {target_name:?}"))?;
    let k = params.len();
    if k == 0 {
        return Ok(SobolResult {
            target: target_name.to_string(),
            unit: model.var(target_id).units.clone(),
            n_samples: 0,
            rows: Vec::new(),
        });
    }
    let n = n_samples.max(64);

    let mut param_ids = Vec::with_capacity(k);
    let mut cone_base = base_assignments.clone();
    for p in params {
        if !p.lo.is_finite() || !p.hi.is_finite() {
            return Err(format!("sobol param {:?}: lo and hi must be finite", p.name));
        }
        if p.lo >= p.hi {
            return Err(format!(
                "sobol param {:?}: lo ({}) must be < hi ({})",
                p.name, p.lo, p.hi
            ));
        }
        if p.log_uniform && p.lo <= 0.0 {
            return Err(format!(
                "sobol param {:?}: log_uniform requires lo > 0, got {}",
                p.name, p.lo
            ));
        }
        let vid = model
            .var_id(&p.name)
            .ok_or_else(|| format!("unknown Sobol input variable {:?}", p.name))?;
        param_ids.push(vid);
        cone_base.entry(p.name.clone()).or_insert((p.lo + p.hi) * 0.5);
    }

    let cone = compile_cone(model, target_name, &cone_base, variants)
        .map_err(|e: ResolveError| e.to_string())?;

    // Generate 2*k dimensional Sobol matrix split into A (0..k) and B (k..2k)
    let pts = sobol_points(n, 2 * k, seed);
    let mut buf = vec![0.0; model.variables.len()];
    let mut ov = Vec::with_capacity(k);

    let eval_row = |vals: &[f64], buf: &mut [f64], ov: &mut Vec<(u32, f64)>| -> f64 {
        ov.clear();
        for j in 0..k {
            ov.push((param_ids[j], vals[j]));
        }
        let y = cone.eval_into(model, ov, buf);
        if use_log_output {
            if y > 0.0 && y.is_finite() {
                y.ln()
            } else {
                f64::NAN
            }
        } else {
            y
        }
    };

    let mut a_mat: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut b_mat: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut ya = Vec::with_capacity(n);
    let mut yb = Vec::with_capacity(n);

    for row in &pts {
        let a_row: Vec<f64> = (0..k).map(|j| map_unit(row[j], &params[j])).collect();
        let b_row: Vec<f64> = (0..k).map(|j| map_unit(row[k + j], &params[j])).collect();
        ya.push(eval_row(&a_row, &mut buf, &mut ov));
        yb.push(eval_row(&b_row, &mut buf, &mut ov));
        a_mat.push(a_row);
        b_mat.push(b_row);
    }

    // Combined variance from A and B
    let all_y: Vec<f64> = ya
        .iter()
        .chain(yb.iter())
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if all_y.len() < 4 {
        return Ok(SobolResult {
            target: target_name.to_string(),
            unit: model.var(target_id).units.clone(),
            n_samples: n,
            rows: Vec::new(),
        });
    }
    let mean_all = all_y.iter().sum::<f64>() / (all_y.len() as f64);
    let var_total = all_y
        .iter()
        .map(|v| (v - mean_all) * (v - mean_all))
        .sum::<f64>()
        / (all_y.len() as f64);

    if var_total <= 1e-30 {
        let rows = params
            .iter()
            .map(|p| SobolRow {
                var: p.name.clone(),
                label: p.label.clone(),
                first_order: 0.0,
                total_order: 0.0,
                share: 0.0,
            })
            .collect();
        return Ok(SobolResult {
            target: target_name.to_string(),
            unit: model.var(target_id).units.clone(),
            n_samples: n,
            rows,
        });
    }

    let mut raw_rows = Vec::with_capacity(k);
    for j in 0..k {
        let mut sum_st = 0.0;
        let mut sum_s1 = 0.0;
        let mut count = 0usize;
        let mut ab_row = vec![0.0; k];
        for i in 0..n {
            if !ya[i].is_finite() || !yb[i].is_finite() {
                continue;
            }
            ab_row.copy_from_slice(&a_mat[i]);
            ab_row[j] = b_mat[i][j];
            let yab = eval_row(&ab_row, &mut buf, &mut ov);
            if !yab.is_finite() {
                continue;
            }
            // Jansen (1999) total-order estimator: 1/(2N) * sum((f(A) - f(AB_j))^2) / Var(Y)
            let diff_t = ya[i] - yab;
            sum_st += diff_t * diff_t;
            // Saltelli (2010) centered first-order estimator: 1/N * sum((f(B) - mean) * (f(AB_j) - f(A))) / Var(Y)
            sum_s1 += (yb[i] - mean_all) * (yab - ya[i]);
            count += 1;
        }
        let st = if count > 0 {
            ((0.5 * sum_st / (count as f64)) / var_total).max(0.0)
        } else {
            0.0
        };
        let s1 = if count > 0 {
            ((sum_s1 / (count as f64)) / var_total).clamp(0.0, 1.0)
        } else {
            0.0
        };
        raw_rows.push((params[j].name.clone(), params[j].label.clone(), s1, st));
    }

    let total_st: f64 = raw_rows.iter().map(|r| r.3).sum();
    let mut rows: Vec<SobolRow> = raw_rows
        .into_iter()
        .map(|(var, label, s1, st)| SobolRow {
            var,
            label,
            first_order: s1,
            total_order: st,
            share: if total_st > 0.0 { st / total_st } else { 0.0 },
        })
        .collect();
    rows.sort_by(|a, b| b.total_order.total_cmp(&a.total_order));

    Ok(SobolResult {
        target: target_name.to_string(),
        unit: model.var(target_id).units.clone(),
        n_samples: n,
        rows,
    })
}
