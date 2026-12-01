//! PyO3 native Python extension `_gpu_stack_native` exposing `NativeEngine`.

use gpu_stack_core::audit::{audit, export_catalog, root_debt};
use gpu_stack_core::calculator::{check_against_published, evaluate_calculator, CalculatorInputs};
use gpu_stack_core::ir::{ModelIR, EMBEDDED_GRAPH_IR_JSON};
use gpu_stack_core::monte_carlo::{run_monte_carlo, UncertainSpec};
use gpu_stack_core::resolver::{causal_cone, compile_cone, resolve, sweep_1d};
use gpu_stack_core::sobol::{run_sobol, SobolParam};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

#[pyclass]
struct NativeEngine {
    model: ModelIR,
    is_custom: bool,
}

#[pymethods]
impl NativeEngine {
    #[new]
    #[pyo3(signature = (graph_ir_json=None))]
    fn new(graph_ir_json: Option<&str>) -> PyResult<Self> {
        let (model, is_custom) = match graph_ir_json {
            Some(s) => (
                ModelIR::from_json_str(s)
                    .map_err(|e| PyValueError::new_err(format!("invalid graph_ir_json: {e}")))?,
                true,
            ),
            None => (ModelIR::embedded().clone(), false),
        };
        Ok(Self { model, is_custom })
    }

    #[pyo3(signature = (target, overrides_json="{}", variants_json="{}", preset_id=None))]
    fn resolve(
        &self,
        target: &str,
        overrides_json: &str,
        variants_json: &str,
        preset_id: Option<&str>,
    ) -> PyResult<String> {
        let overrides: HashMap<String, f64> = serde_json::from_str(overrides_json)
            .map_err(|e| PyValueError::new_err(format!("invalid overrides_json: {e}")))?;
        let variants: HashMap<String, String> = serde_json::from_str(variants_json)
            .map_err(|e| PyValueError::new_err(format!("invalid variants_json: {e}")))?;
        let res = resolve(&self.model, target, &overrides, &variants, preset_id)
            .map_err(|e| PyValueError::new_err(serde_json::to_string(&e).unwrap_or_else(|_| e.to_string())))?;
        serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (target, base_overrides_json, variants_json, var_names, sample_columns))]
    fn resolve_batch(
        &self,
        target: &str,
        base_overrides_json: &str,
        variants_json: &str,
        var_names: Vec<String>,
        sample_columns: Vec<Vec<f64>>,
    ) -> PyResult<Vec<f64>> {
        if var_names.len() != sample_columns.len() {
            return Err(PyValueError::new_err(
                "var_names and sample_columns must have the same length",
            ));
        }
        let n_samples = sample_columns.first().map(|c| c.len()).unwrap_or(0);
        for col in &sample_columns {
            if col.len() != n_samples {
                return Err(PyValueError::new_err(
                    "all sample_columns must have identical length",
                ));
            }
        }
        let mut base: HashMap<String, f64> = serde_json::from_str(base_overrides_json)
            .map_err(|e| PyValueError::new_err(format!("invalid base_overrides_json: {e}")))?;
        let variants: HashMap<String, String> = serde_json::from_str(variants_json)
            .map_err(|e| PyValueError::new_err(format!("invalid variants_json: {e}")))?;

        let mut var_ids = Vec::with_capacity(var_names.len());
        for name in &var_names {
            let vid = self
                .model
                .var_id(name)
                .ok_or_else(|| PyValueError::new_err(format!("unknown variable {name:?}")))?;
            var_ids.push(vid);
            base.entry(name.clone()).or_insert(1.0);
        }

        let cone = compile_cone(&self.model, target, &base, &variants)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let mut buf = vec![0.0; self.model.variables.len()];
        let mut ov = Vec::with_capacity(var_ids.len());
        let mut out = Vec::with_capacity(n_samples);
        for i in 0..n_samples {
            ov.clear();
            for (j, &vid) in var_ids.iter().enumerate() {
                ov.push((vid, sample_columns[j][i]));
            }
            out.push(cone.eval_into(&self.model, &ov, &mut buf));
        }
        Ok(out)
    }

    #[pyo3(signature = (target, overrides_json, variants_json, uncertain_json, n_samples=1000, seed=0))]
    fn monte_carlo(
        &self,
        target: &str,
        overrides_json: &str,
        variants_json: &str,
        uncertain_json: &str,
        n_samples: usize,
        seed: u64,
    ) -> PyResult<String> {
        let overrides: HashMap<String, f64> = serde_json::from_str(overrides_json)
            .map_err(|e| PyValueError::new_err(format!("invalid overrides_json: {e}")))?;
        let variants: HashMap<String, String> = serde_json::from_str(variants_json)
            .map_err(|e| PyValueError::new_err(format!("invalid variants_json: {e}")))?;
        let uncertain: Vec<UncertainSpec> = serde_json::from_str(uncertain_json)
            .map_err(|e| PyValueError::new_err(format!("invalid uncertain_json: {e}")))?;
        let res = run_monte_carlo(
            &self.model,
            target,
            &overrides,
            &variants,
            &uncertain,
            n_samples,
            seed,
        )
        .map_err(PyValueError::new_err)?;
        serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (target, overrides_json, variants_json, params_json, n_samples=1024, seed=0, use_log_output=true))]
    #[allow(clippy::too_many_arguments)]
    fn sobol(
        &self,
        target: &str,
        overrides_json: &str,
        variants_json: &str,
        params_json: &str,
        n_samples: usize,
        seed: u64,
        use_log_output: bool,
    ) -> PyResult<String> {
        let overrides: HashMap<String, f64> = serde_json::from_str(overrides_json)
            .map_err(|e| PyValueError::new_err(format!("invalid overrides_json: {e}")))?;
        let variants: HashMap<String, String> = serde_json::from_str(variants_json)
            .map_err(|e| PyValueError::new_err(format!("invalid variants_json: {e}")))?;
        let params: Vec<SobolParam> = serde_json::from_str(params_json)
            .map_err(|e| PyValueError::new_err(format!("invalid params_json: {e}")))?;
        let res = run_sobol(
            &self.model,
            target,
            &overrides,
            &variants,
            &params,
            n_samples,
            seed,
            use_log_output,
        )
        .map_err(PyValueError::new_err)?;
        serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn audit(&self) -> PyResult<String> {
        let rep = audit(&self.model);
        serde_json::to_string(&rep).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (limit=None, scope=None))]
    fn root_debt(&self, limit: Option<usize>, scope: Option<&str>) -> PyResult<String> {
        let rows = root_debt(&self.model, limit, scope);
        serde_json::to_string(&rows).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn export_graph_json(&self) -> PyResult<String> {
        if self.is_custom {
            serde_json::to_string(&self.model.to_raw())
                .map_err(|e| PyValueError::new_err(e.to_string()))
        } else {
            Ok(EMBEDDED_GRAPH_IR_JSON.to_string())
        }
    }

    fn catalog_json(&self) -> PyResult<String> {
        let cat = export_catalog(&self.model);
        serde_json::to_string(&cat).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn evaluate_calculator(&self, inputs_json: &str) -> PyResult<String> {
        let inputs: CalculatorInputs = serde_json::from_str(inputs_json)
            .map_err(|e| PyValueError::new_err(format!("invalid inputs_json: {e}")))?;
        let out = evaluate_calculator(&self.model, &inputs).map_err(PyValueError::new_err)?;
        serde_json::to_string(&out).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn check_published_runs(&self) -> PyResult<String> {
        let out = check_against_published(&self.model).map_err(PyValueError::new_err)?;
        serde_json::to_string(&out).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (target, overrides_json="{}", variants_json="{}"))]
    fn causal_cone(
        &self,
        target: &str,
        overrides_json: &str,
        variants_json: &str,
    ) -> PyResult<String> {
        let overrides: HashMap<String, f64> = serde_json::from_str(overrides_json)
            .map_err(|e| PyValueError::new_err(format!("invalid overrides_json: {e}")))?;
        let variants: HashMap<String, String> = serde_json::from_str(variants_json)
            .map_err(|e| PyValueError::new_err(format!("invalid variants_json: {e}")))?;
        let out = causal_cone(&self.model, target, &overrides, &variants)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        serde_json::to_string(&out).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (target, sweep_var, min_val, max_val, steps=50, overrides_json="{}", variants_json="{}"))]
    #[allow(clippy::too_many_arguments)]
    fn sweep_1d(
        &self,
        target: &str,
        sweep_var: &str,
        min_val: f64,
        max_val: f64,
        steps: u32,
        overrides_json: &str,
        variants_json: &str,
    ) -> PyResult<String> {
        let overrides: HashMap<String, f64> = serde_json::from_str(overrides_json)
            .map_err(|e| PyValueError::new_err(format!("invalid overrides_json: {e}")))?;
        let variants: HashMap<String, String> = serde_json::from_str(variants_json)
            .map_err(|e| PyValueError::new_err(format!("invalid variants_json: {e}")))?;
        let out = sweep_1d(
            &self.model,
            target,
            sweep_var,
            min_val,
            max_val,
            steps,
            &overrides,
            &variants,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        serde_json::to_string(&out).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pymodule]
fn _gpu_stack_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeEngine>()?;
    Ok(())
}
