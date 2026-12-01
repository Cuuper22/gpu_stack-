//! WebAssembly bindings (`wasm-bindgen`) for `gpu_stack_core`.
//!
//! Exports the exact 7 interface functions defined in `PROJECT.md`:
//!   - `catalog_json()`
//!   - `resolve_json(target, overrides_json, variants_json, preset_id)`
//!   - `evaluate_calculator_json(inputs_json)`
//!   - `sobol_sensitivity_json(target, overrides_json, n_samples, seed)`
//!   - `monte_carlo_json(target, overrides_json, n_samples, seed)`
//!   - `causal_cone_json(target, overrides_json, variants_json)`
//!   - `sweep_1d_json(target, sweep_var, min, max, steps, overrides_json, variants_json)`

use gpu_stack_core::audit::export_catalog;
use gpu_stack_core::calculator::{evaluate_calculator, CalculatorInputs};
use gpu_stack_core::ir::ModelIR;
use gpu_stack_core::monte_carlo::{run_monte_carlo, Distribution, UncertainSpec};
use gpu_stack_core::resolver::{causal_cone, resolve, sweep_1d};
use gpu_stack_core::sobol::{run_sobol, SobolParam};
use serde::Deserialize;
use std::collections::HashMap;
use wasm_bindgen::prelude::*;

fn err_json(msg: &str) -> String {
    serde_json::json!({ "error": msg }).to_string()
}

#[wasm_bindgen]
pub fn catalog_json() -> String {
    let model = ModelIR::embedded();
    let cat = export_catalog(model);
    serde_json::to_string(&cat).unwrap_or_else(|e| err_json(&e.to_string()))
}

#[wasm_bindgen]
pub fn resolve_json(
    target: &str,
    overrides_json: &str,
    variants_json: &str,
    preset_id: Option<String>,
) -> String {
    let model = ModelIR::embedded();
    let overrides: HashMap<String, f64> = match serde_json::from_str(overrides_json) {
        Ok(v) => v,
        Err(e) => return err_json(&format!("invalid overrides_json: {e}")),
    };
    let variants: HashMap<String, String> = match serde_json::from_str(variants_json) {
        Ok(v) => v,
        Err(e) => return err_json(&format!("invalid variants_json: {e}")),
    };
    match resolve(model, target, &overrides, &variants, preset_id.as_deref()) {
        Ok(res) => serde_json::to_string(&res).unwrap_or_else(|e| err_json(&e.to_string())),
        Err(e) => serde_json::json!({ "error": e.to_string(), "detail": e }).to_string(),
    }
}

#[wasm_bindgen]
pub fn evaluate_calculator_json(inputs_json: &str) -> String {
    let model = ModelIR::embedded();
    let inputs: CalculatorInputs = match serde_json::from_str(inputs_json) {
        Ok(v) => v,
        Err(e) => return err_json(&format!("invalid inputs_json: {e}")),
    };
    match evaluate_calculator(model, &inputs) {
        Ok(out) => serde_json::to_string(&out).unwrap_or_else(|e| err_json(&e.to_string())),
        Err(e) => err_json(&e),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SobolPayload {
    #[serde(default)]
    assignments: HashMap<String, f64>,
    #[serde(default)]
    variants: HashMap<String, String>,
    #[serde(default)]
    params: Vec<SobolParam>,
    #[serde(default = "default_true")]
    use_log_output: bool,
}

fn default_true() -> bool {
    true
}

#[wasm_bindgen]
pub fn sobol_sensitivity_json(
    target: &str,
    overrides_json: &str,
    n_samples: u32,
    seed: u64,
) -> String {
    let model = ModelIR::embedded();

    // Accept either structured { assignments, variants, params, use_log_output }
    // or a flat { var_name: value } map (auto-building ±2x log-uniform bounds on positive inputs).
    let (assignments, variants, mut params, use_log) =
        if let Ok(p) = serde_json::from_str::<SobolPayload>(overrides_json) {
            (p.assignments, p.variants, p.params, p.use_log_output)
        } else if let Ok(flat) = serde_json::from_str::<HashMap<String, f64>>(overrides_json) {
            (flat, HashMap::new(), Vec::new(), true)
        } else {
            return err_json("invalid overrides_json for sobol_sensitivity_json");
        };

    if params.is_empty() {
        let mut keys: Vec<(&String, &f64)> = assignments
            .iter()
            .filter(|(_, &v)| v.is_finite() && v > 0.0)
            .collect();
        keys.sort_by(|a, b| a.0.cmp(b.0));
        for (k, &v) in keys {
            if let Some(vid) = model.var_id(k) {
                let var = model.var(vid);
                let mut lo = v * 0.5;
                let mut hi = v * 2.0;
                if let Some([rlo, rhi]) = var.value_range {
                    lo = lo.max(rlo);
                    hi = hi.min(rhi);
                }
                if hi > lo && lo > 0.0 {
                    params.push(SobolParam {
                        name: k.clone(),
                        label: k.clone(),
                        lo,
                        hi,
                        log_uniform: true,
                    });
                }
            }
        }
    }

    match run_sobol(
        model,
        target,
        &assignments,
        &variants,
        &params,
        n_samples as usize,
        seed,
        use_log,
    ) {
        Ok(res) => serde_json::to_string(&res).unwrap_or_else(|e| err_json(&e.to_string())),
        Err(e) => err_json(&e),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McPayload {
    #[serde(default)]
    assignments: HashMap<String, f64>,
    #[serde(default)]
    variants: HashMap<String, String>,
    #[serde(default)]
    uncertain: Vec<UncertainSpec>,
}

#[wasm_bindgen]
pub fn monte_carlo_json(
    target: &str,
    overrides_json: &str,
    n_samples: u32,
    seed: u64,
) -> String {
    let model = ModelIR::embedded();

    let (assignments, variants, mut uncertain) =
        if let Ok(p) = serde_json::from_str::<McPayload>(overrides_json) {
            (p.assignments, p.variants, p.uncertain)
        } else if let Ok(flat) = serde_json::from_str::<HashMap<String, f64>>(overrides_json) {
            (flat, HashMap::new(), Vec::new())
        } else {
            return err_json("invalid overrides_json for monte_carlo_json");
        };

    if uncertain.is_empty() {
        let mut keys: Vec<(&String, &f64)> = assignments
            .iter()
            .filter(|(_, &v)| v.is_finite() && v > 0.0)
            .collect();
        keys.sort_by(|a, b| a.0.cmp(b.0));
        for (k, &v) in keys {
            if let Some(vid) = model.var_id(k) {
                let var = model.var(vid);
                let mut lo = v * 0.8;
                let mut hi = v * 1.2;
                if let Some([rlo, rhi]) = var.value_range {
                    lo = lo.max(rlo);
                    hi = hi.min(rhi);
                }
                if hi > lo {
                    uncertain.push(UncertainSpec {
                        name: k.clone(),
                        distribution: Distribution::Uniform { low: lo, high: hi },
                    });
                }
            }
        }
    }

    match run_monte_carlo(
        model,
        target,
        &assignments,
        &variants,
        &uncertain,
        n_samples as usize,
        seed,
    ) {
        Ok(res) => serde_json::to_string(&res).unwrap_or_else(|e| err_json(&e.to_string())),
        Err(e) => err_json(&e),
    }
}

#[wasm_bindgen]
pub fn causal_cone_json(target: &str, overrides_json: &str, variants_json: &str) -> String {
    let model = ModelIR::embedded();
    let overrides: HashMap<String, f64> = match serde_json::from_str(overrides_json) {
        Ok(v) => v,
        Err(e) => return err_json(&format!("invalid overrides_json: {e}")),
    };
    let variants: HashMap<String, String> = match serde_json::from_str(variants_json) {
        Ok(v) => v,
        Err(e) => return err_json(&format!("invalid variants_json: {e}")),
    };
    match causal_cone(model, target, &overrides, &variants) {
        Ok(out) => serde_json::to_string(&out).unwrap_or_else(|e| err_json(&e.to_string())),
        Err(e) => err_json(&e.to_string()),
    }
}

#[wasm_bindgen]
pub fn sweep_1d_json(
    target: &str,
    sweep_var: &str,
    min: f64,
    max: f64,
    steps: u32,
    overrides_json: &str,
    variants_json: &str,
) -> String {
    let model = ModelIR::embedded();
    let overrides: HashMap<String, f64> = match serde_json::from_str(overrides_json) {
        Ok(v) => v,
        Err(e) => return err_json(&format!("invalid overrides_json: {e}")),
    };
    let variants: HashMap<String, String> = match serde_json::from_str(variants_json) {
        Ok(v) => v,
        Err(e) => return err_json(&format!("invalid variants_json: {e}")),
    };
    match sweep_1d(
        model, target, sweep_var, min, max, steps, &overrides, &variants,
    ) {
        Ok(out) => serde_json::to_string(&out).unwrap_or_else(|e| err_json(&e.to_string())),
        Err(e) => err_json(&e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_exports_smoke() {
        let cat: serde_json::Value = serde_json::from_str(&catalog_json()).unwrap();
        assert!(cat["variables"].as_array().unwrap().len() >= 1319);
        assert!(cat["equations"].as_array().unwrap().len() >= 735);

        let calc_in = serde_json::json!({
            "params": 7e9,
            "tokens": 2e12,
            "gpu": "H100-SXM",
            "n_gpus": 1024
        })
        .to_string();
        let calc_out: serde_json::Value =
            serde_json::from_str(&evaluate_calculator_json(&calc_in)).unwrap();
        assert!((calc_out["training_days"].as_f64().unwrap() - 2.3990190112413807).abs() < 1e-11);

        let r: serde_json::Value =
            serde_json::from_str(&resolve_json("par.bpp", "{}", "{}", None)).unwrap();
        assert_eq!(r["value"].as_f64().unwrap(), 2.0);

        let bad_preset: serde_json::Value = serde_json::from_str(&resolve_json(
            "par.bpp",
            "{}",
            "{}",
            Some("no_such_preset".to_string()),
        ))
        .unwrap();
        assert!(bad_preset.get("error").is_some());

        let bad_sobol: serde_json::Value = serde_json::from_str(&sobol_sensitivity_json(
            "econ.gpu.hourly_amortized",
            r#"{"foo": "not_a_number"}"#,
            64,
            1,
        ))
        .unwrap();
        assert!(bad_sobol.get("error").is_some());

        let bad_mc: serde_json::Value = serde_json::from_str(&monte_carlo_json(
            "econ.gpu.hourly_amortized",
            r#"{"foo": "not_a_number"}"#,
            64,
            1,
        ))
        .unwrap();
        assert!(bad_mc.get("error").is_some());

        let bad_calc: serde_json::Value = serde_json::from_str(&evaluate_calculator_json(
            r#"{"params": 7e9, "tokens": 2e12, "gpu": "H100-SXM", "n_gpus": 8, "useful_life_years": 0}"#,
        ))
        .unwrap();
        assert!(bad_calc.get("error").is_some());
    }
}
