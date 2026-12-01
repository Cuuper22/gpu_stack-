//! Exact float64 scalar evaluator for `ExprIR` and `CondIR`, plus `CompiledCone`
//! for fast repeated topological evaluation (Monte Carlo, Sobol, 1D sweeps).

use crate::ir::{CmpOp, CondIR, ExprIR, ModelIR, UnaryFn};

/// Evaluate a scalar `ExprIR` against a dense `values[var_id]` array.
#[inline]
pub fn eval_expr(expr: &ExprIR, values: &[f64]) -> f64 {
    match expr {
        ExprIR::Int { v } => *v as f64,
        ExprIR::Rat { p, q } => (*p as f64) / (*q as f64),
        ExprIR::Float { v } => *v,
        ExprIR::Pi => std::f64::consts::PI,
        ExprIR::Inf => f64::INFINITY,
        ExprIR::Var { id } => values[*id as usize],
        ExprIR::Add { args } => {
            let mut acc = 0.0;
            for a in args {
                acc += eval_expr(a, values);
            }
            acc
        }
        ExprIR::Mul { args } => {
            let mut acc = 1.0;
            for a in args {
                acc *= eval_expr(a, values);
            }
            acc
        }
        ExprIR::Pow { base, exp } => {
            let b = eval_expr(base, values);
            match exp.as_ref() {
                ExprIR::Rat { p: 1, q: 2 } => b.sqrt(),
                ExprIR::Int { v: -1 } => 1.0 / b,
                ExprIR::Int { v: 2 } => b * b,
                ExprIR::Int { v } if *v >= i32::MIN as i64 && *v <= i32::MAX as i64 => {
                    b.powi(*v as i32)
                }
                _ => b.powf(eval_expr(exp, values)),
            }
        }
        ExprIR::Unary { fn_name, arg } => {
            let x = eval_expr(arg, values);
            match fn_name {
                UnaryFn::Exp => x.exp(),
                UnaryFn::Ln => x.ln(),
                UnaryFn::Sqrt => x.sqrt(),
                UnaryFn::Floor => x.floor(),
                UnaryFn::Ceil => x.ceil(),
                UnaryFn::Abs => x.abs(),
                UnaryFn::Erf => libm::erf(x),
                // Exact SymPy sign semantics: sign(0.0) == 0.0 (unlike Rust f64::signum(0.0) == 1.0!)
                UnaryFn::Sign => {
                    if x > 0.0 {
                        1.0
                    } else if x < 0.0 {
                        -1.0
                    } else if x == 0.0 {
                        0.0
                    } else {
                        f64::NAN
                    }
                }
                UnaryFn::Cos => x.cos(),
                UnaryFn::Sin => x.sin(),
                UnaryFn::Neg => -x,
            }
        }
        ExprIR::Min { args } => {
            let mut best = f64::INFINITY;
            for a in args {
                let v = eval_expr(a, values);
                if v.is_nan() {
                    return f64::NAN;
                }
                if v < best {
                    best = v;
                }
            }
            best
        }
        ExprIR::Max { args } => {
            let mut best = f64::NEG_INFINITY;
            for a in args {
                let v = eval_expr(a, values);
                if v.is_nan() {
                    return f64::NAN;
                }
                if v > best {
                    best = v;
                }
            }
            best
        }
        ExprIR::Piecewise { branches } => {
            for (branch_expr, branch_cond) in branches {
                if eval_cond(branch_cond, values) {
                    return eval_expr(branch_expr, values);
                }
            }
            f64::NAN
        }
        ExprIR::Opaque { .. } => f64::NAN,
    }
}

/// Evaluate a scalar `CondIR` against a dense `values[var_id]` array.
#[inline]
pub fn eval_cond(cond: &CondIR, values: &[f64]) -> bool {
    match cond {
        CondIR::True => true,
        CondIR::False => false,
        CondIR::Cmp { cmp, lhs, rhs } => {
            let l = eval_expr(lhs, values);
            let r = eval_expr(rhs, values);
            match cmp {
                CmpOp::Lt => l < r,
                CmpOp::Le => l <= r,
                CmpOp::Gt => l > r,
                CmpOp::Ge => l >= r,
                CmpOp::Eq => l == r,
                CmpOp::Ne => l != r,
            }
        }
        CondIR::And { args } => args.iter().all(|a| eval_cond(a, values)),
        CondIR::Or { args } => args.iter().any(|a| eval_cond(a, values)),
        CondIR::Not { arg } => !eval_cond(arg, values),
    }
}

/// Pre-planned flat topological evaluator for repeated evaluations (Monte Carlo, Sobol, sweeps).
#[derive(Clone, Debug)]
pub struct CompiledCone {
    pub target_id: u32,
    pub base_values: Vec<f64>,
    /// Ordered sequence of `(var_id, eq_id)` steps in topological order.
    pub steps: Vec<(u32, u32)>,
}

impl CompiledCone {
    /// Evaluate the compiled cone with per-call variable overrides `(var_id, value)`.
    #[inline]
    pub fn eval_with(&self, model: &ModelIR, overrides: &[(u32, f64)]) -> f64 {
        let mut buf = self.base_values.clone();
        self.eval_into(model, overrides, &mut buf)
    }

    /// Evaluate into a caller-provided scratch buffer to avoid per-sample allocation.
    #[inline]
    pub fn eval_into(&self, model: &ModelIR, overrides: &[(u32, f64)], buf: &mut [f64]) -> f64 {
        buf.copy_from_slice(&self.base_values);
        for &(vid, val) in overrides {
            buf[vid as usize] = val;
        }
        for &(vid, eid) in &self.steps {
            buf[vid as usize] = eval_expr(&model.equations[eid as usize].rhs_expr, buf);
        }
        buf[self.target_id as usize]
    }
}
