//! Graph-backed training-cost calculator (14 inputs, 7 outputs, step chains)
//! and 27 published-runs accuracy benchmark.
//!
//! Every output is computed by resolving the live `ModelIR` equation graph —
//! never hardcoded formulas — matching `gpu_stack/calculator.py` to `rtol <= 1e-12`.

use crate::ir::ModelIR;
use crate::resolver::{resolve, ResolveError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

pub const EMBEDDED_PUBLISHED_RUNS_JSON: &str =
    include_str!("../../../gpu_stack/data/published_runs.json");

pub const SECONDS_PER_YEAR: f64 = 365.25 * 86_400.0;
pub const TOKENS_PER_STEP: f64 = 4_194_304.0;

// Cited cost basis constants matching gpu_stack/calculator_cost_basis.py
pub const H100_PEAK_FLOPS: f64 = 989.4e12;
pub const H100_TDP_W: f64 = 700.0;
pub const H100_PRICE_USD: f64 = 37_500.0;

pub const A100_PEAK_FLOPS: f64 = 312.0e12;
pub const A100_TDP_W: f64 = 400.0;
pub const A100_PRICE_USD: f64 = 12_500.0;

pub const DEFAULT_MFU: f64 = 0.40;
pub const DEFAULT_PUE: f64 = 1.2;
pub const DEFAULT_ELECTRICITY_PRICE: f64 = 0.0851;
pub const DEFAULT_USEFUL_LIFE_YEARS: f64 = 5.5;
pub const DEFAULT_RESIDUAL_FRACTION: f64 = 0.05;
pub const DEFAULT_OTHER_HARDWARE_FRACTION: f64 = 0.49;
pub const DEFAULT_GPU_POWER_FRACTION: f64 = 0.80;
pub const DEFAULT_SERVER_POWER_FRACTION: f64 = 0.71;
pub const FACILITY_USD_PER_W: f64 = 11.3;
pub const FACILITY_USEFUL_LIFE_YEARS: f64 = 13.0;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CalculatorInputs {
    pub params: f64,
    pub tokens: f64,
    #[serde(default = "default_gpu")]
    pub gpu: String,
    #[serde(default = "default_n_gpus")]
    pub n_gpus: f64,
    pub peak_flops: Option<f64>,
    pub tdp_w: Option<f64>,
    pub mfu: Option<f64>,
    pub pue: Option<f64>,
    pub electricity_price: Option<f64>,
    pub gpu_price: Option<f64>,
    pub useful_life_years: Option<f64>,
    pub residual_fraction: Option<f64>,
    pub other_hardware_fraction: Option<f64>,
    pub gpu_power_fraction: Option<f64>,
    pub server_power_fraction: Option<f64>,
    #[serde(default)]
    pub facility_usd_per_w: Option<f64>,
    #[serde(default)]
    pub facility_useful_life_years: Option<f64>,
}

fn default_gpu() -> String {
    "H100-SXM".to_string()
}

fn default_n_gpus() -> f64 {
    1024.0
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ResolvedCalculatorInputs {
    pub params: f64,
    pub tokens: f64,
    pub n_gpus: f64,
    pub peak_flops: f64,
    pub tdp_w: f64,
    pub mfu: f64,
    pub pue: f64,
    pub electricity_price: f64,
    pub gpu_price: f64,
    pub useful_life_years: f64,
    pub residual_fraction: f64,
    pub other_hardware_fraction: f64,
    pub gpu_power_fraction: f64,
    pub server_power_fraction: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CalculatorStep {
    pub var: String,
    pub equation: Option<String>,
    pub value: f64,
    pub unit: String,
    pub kind: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CalculatorOutput {
    pub gpu: String,
    pub inputs: ResolvedCalculatorInputs,
    pub training_days: f64,
    pub gpu_hours: f64,
    pub energy_mwh: f64,
    pub electricity_cost: f64,
    pub hardware_cost: f64,
    pub total_cost: f64,
    pub cost_per_million_tokens: f64,
    pub chains: BTreeMap<String, Vec<CalculatorStep>>,
}

fn gpu_defaults(gpu_name: &str) -> Result<(&'static str, f64, f64, f64), String> {
    let norm = gpu_name.trim().to_lowercase().replace([' ', '_'], "-");
    match norm.as_str() {
        "h100" | "h100-sxm" | "h100-sxm-80gb" => {
            Ok(("H100-SXM", H100_PEAK_FLOPS, H100_TDP_W, H100_PRICE_USD))
        }
        "a100" | "a100-sxm" | "a100-80gb" | "a100-80gb-sxm" | "a100-sxm-80gb" => Ok((
            "A100-80GB-SXM",
            A100_PEAK_FLOPS,
            A100_TDP_W,
            A100_PRICE_USD,
        )),
        _ => Err(format!(
            "unknown GPU {gpu_name:?}; choose one of [\"A100-80GB-SXM\", \"H100-SXM\"]"
        )),
    }
}

/// Evaluate the training-cost calculator genuinely through `ModelIR` equation resolution.
pub fn evaluate_calculator(
    model: &ModelIR,
    input: &CalculatorInputs,
) -> Result<CalculatorOutput, String> {
    let (gpu_key, default_peak, default_tdp, default_price) = gpu_defaults(&input.gpu)?;

    let resolved = ResolvedCalculatorInputs {
        params: input.params,
        tokens: input.tokens,
        n_gpus: input.n_gpus,
        peak_flops: input.peak_flops.unwrap_or(default_peak),
        tdp_w: input.tdp_w.unwrap_or(default_tdp),
        mfu: input.mfu.unwrap_or(DEFAULT_MFU),
        pue: input.pue.unwrap_or(DEFAULT_PUE),
        electricity_price: input
            .electricity_price
            .unwrap_or(DEFAULT_ELECTRICITY_PRICE),
        gpu_price: input.gpu_price.unwrap_or(default_price),
        useful_life_years: input
            .useful_life_years
            .unwrap_or(DEFAULT_USEFUL_LIFE_YEARS),
        residual_fraction: input
            .residual_fraction
            .unwrap_or(DEFAULT_RESIDUAL_FRACTION),
        other_hardware_fraction: input
            .other_hardware_fraction
            .unwrap_or(DEFAULT_OTHER_HARDWARE_FRACTION),
        gpu_power_fraction: input
            .gpu_power_fraction
            .unwrap_or(DEFAULT_GPU_POWER_FRACTION),
        server_power_fraction: input
            .server_power_fraction
            .unwrap_or(DEFAULT_SERVER_POWER_FRACTION),
    };

    let all_fields = [
        ("params", resolved.params),
        ("tokens", resolved.tokens),
        ("n_gpus", resolved.n_gpus),
        ("peak_flops", resolved.peak_flops),
        ("tdp_w", resolved.tdp_w),
        ("mfu", resolved.mfu),
        ("pue", resolved.pue),
        ("electricity_price", resolved.electricity_price),
        ("gpu_price", resolved.gpu_price),
        ("useful_life_years", resolved.useful_life_years),
        ("residual_fraction", resolved.residual_fraction),
        ("other_hardware_fraction", resolved.other_hardware_fraction),
        ("gpu_power_fraction", resolved.gpu_power_fraction),
        ("server_power_fraction", resolved.server_power_fraction),
    ];
    for (name, v) in all_fields {
        if !v.is_finite() {
            return Err(format!("{name} must be a finite number"));
        }
    }
    if resolved.params <= 0.0 || resolved.tokens <= 0.0 || resolved.n_gpus <= 0.0 {
        return Err("params, tokens, and n_gpus must be positive".to_string());
    }
    if resolved.peak_flops <= 0.0 {
        return Err("peak_flops must be positive".to_string());
    }
    if resolved.tdp_w < 0.0 {
        return Err("tdp_w cannot be negative".to_string());
    }
    if !(resolved.mfu > 0.0 && resolved.mfu <= 1.0) {
        return Err("mfu must be between 0 and 1 (for example 0.40)".to_string());
    }
    if resolved.pue < 1.0 {
        return Err("pue cannot be below 1".to_string());
    }
    if resolved.useful_life_years <= 0.0 {
        return Err("useful_life_years must be positive".to_string());
    }
    if !(resolved.residual_fraction >= 0.0 && resolved.residual_fraction < 1.0) {
        return Err("residual_fraction must be in [0, 1)".to_string());
    }
    for (name, v) in [
        ("electricity_price", resolved.electricity_price),
        ("gpu_price", resolved.gpu_price),
        ("other_hardware_fraction", resolved.other_hardware_fraction),
        ("gpu_power_fraction", resolved.gpu_power_fraction),
        ("server_power_fraction", resolved.server_power_fraction),
    ] {
        if v < 0.0 {
            return Err(format!("{name} cannot be negative"));
        }
    }

    let empty_variants: HashMap<String, String> = HashMap::new();
    let mut graph_variants: HashMap<String, String> = HashMap::new();
    graph_variants.insert("training.flops_per_step".to_string(), "dense".to_string());
    graph_variants.insert("training.scaling_params".to_string(), "dense".to_string());

    // 1. Per-GPU amortized server rate from the graph's econ.eq.amortized
    let gpu_capex = resolved.gpu_price * (1.0 + resolved.other_hardware_fraction);
    let server_life_s = resolved.useful_life_years * SECONDS_PER_YEAR;
    let mut amort_assign = HashMap::new();
    amort_assign.insert("econ.gpu.capex".to_string(), gpu_capex);
    amort_assign.insert(
        "econ.asset.residual_fraction".to_string(),
        resolved.residual_fraction,
    );
    amort_assign.insert("econ.asset.useful_life".to_string(), server_life_s);
    let amort = resolve(
        model,
        "econ.gpu.hourly_amortized",
        &amort_assign,
        &empty_variants,
        None,
    )
    .map_err(|e: ResolveError| e.to_string())?;
    let amort_val = amort
        .value
        .ok_or_else(|| "econ.gpu.hourly_amortized did not resolve".to_string())?;

    let fac_usd_per_w = input.facility_usd_per_w.unwrap_or(FACILITY_USD_PER_W);
    let fac_life_years = input
        .facility_useful_life_years
        .unwrap_or(FACILITY_USEFUL_LIFE_YEARS);
    if !fac_usd_per_w.is_finite() || fac_usd_per_w < 0.0 {
        return Err("facility_usd_per_w must be finite and non-negative".to_string());
    }
    if !fac_life_years.is_finite() || fac_life_years <= 0.0 {
        return Err("facility_useful_life_years must be positive".to_string());
    }

    // 2. Per-GPU facility rate from the graph's econ.eq.cluster_facility_capex_rate
    let facility_capex_per_gpu =
        fac_usd_per_w * resolved.tdp_w * (1.0 + resolved.server_power_fraction);
    let facility_life_s = fac_life_years * SECONDS_PER_YEAR;
    let mut fac_assign = HashMap::new();
    fac_assign.insert(
        "econ.cluster.facility_capex".to_string(),
        facility_capex_per_gpu,
    );
    fac_assign.insert("econ.facility.useful_life".to_string(), facility_life_s);
    let facility = resolve(
        model,
        "econ.cluster.facility_capex_rate",
        &fac_assign,
        &empty_variants,
        None,
    )
    .map_err(|e: ResolveError| e.to_string())?;
    let fac_val = facility
        .value
        .ok_or_else(|| "econ.cluster.facility_capex_rate did not resolve".to_string())?;

    // 3. Main graph scenario assignments matching calculator.py::build_model()
    let gpu_flops_eff = resolved.peak_flops * resolved.mfu;
    let dc_power_w = resolved.pue
        * resolved.n_gpus
        * resolved.tdp_w
        * resolved.gpu_power_fraction
        * (1.0 + resolved.server_power_fraction);
    let job_capex_rate = resolved.n_gpus * (amort_val + fac_val);

    let mut assign = HashMap::new();
    assign.insert("arch.params_total_dense".to_string(), resolved.params);
    assign.insert("training.total_tokens".to_string(), resolved.tokens);
    assign.insert("par.n_gpus".to_string(), resolved.n_gpus);
    assign.insert("arch.tokens_per_step".to_string(), TOKENS_PER_STEP);
    assign.insert("training.recompute_overhead".to_string(), 1.0);
    assign.insert("training.optimizer_flop_multiplier".to_string(), 1.0);
    assign.insert("training.t_exposed_comm".to_string(), 0.0);
    assign.insert("training.t_mem_bound".to_string(), 0.0);
    assign.insert("training.overhead_fraction".to_string(), 0.0);
    assign.insert("training.cluster_availability".to_string(), 1.0);
    assign.insert("econ.job.share_of_cluster".to_string(), 1.0);
    assign.insert("econ.run.opex_misc_cost".to_string(), 0.0);
    assign.insert(
        "econ.power.price_kwh_peak".to_string(),
        resolved.electricity_price,
    );
    assign.insert(
        "econ.power.price_kwh_offpeak".to_string(),
        resolved.electricity_price,
    );
    assign.insert("econ.power.peak_energy_fraction".to_string(), 0.0);
    assign.insert("gpu.peak_flops_power_limited".to_string(), gpu_flops_eff);
    assign.insert("thermal.dc.total_power".to_string(), dc_power_w);
    assign.insert("econ.job.capex_rate".to_string(), job_capex_rate);

    let wall = resolve(model, "training.wallclock", &assign, &graph_variants, None)
        .map_err(|e| e.to_string())?;
    let power = resolve(model, "econ.run.power_cost", &assign, &graph_variants, None)
        .map_err(|e| e.to_string())?;
    let hw = resolve(model, "econ.run.hw_cost", &assign, &graph_variants, None)
        .map_err(|e| e.to_string())?;
    let total = resolve(model, "econ.run.total_cost", &assign, &graph_variants, None)
        .map_err(|e| e.to_string())?;
    let per_tok = resolve(model, "econ.cost.per_token", &assign, &graph_variants, None)
        .map_err(|e| e.to_string())?;

    let wall_s = wall.value.ok_or("training.wallclock unresolved")?;
    let power_cost = power.value.ok_or("econ.run.power_cost unresolved")?;
    let hw_cost = hw.value.ok_or("econ.run.hw_cost unresolved")?;
    let total_cost = total.value.ok_or("econ.run.total_cost unresolved")?;
    let per_tok_cost = per_tok.value.ok_or("econ.cost.per_token unresolved")?;

    let training_days = wall_s / 86_400.0;
    let gpu_hours = resolved.n_gpus * wall_s / 3_600.0;
    let energy_mwh = if resolved.electricity_price > 0.0 {
        power_cost / resolved.electricity_price / 1_000.0
    } else {
        (dc_power_w * wall_s) / 3.6e9
    };
    let cost_per_million_tokens = per_tok_cost * 1.0e6;

    let trace_to_steps = |res: &crate::resolver::ResolveResult| -> Vec<CalculatorStep> {
        res.trace
            .iter()
            .map(|t| {
                let unit = model
                    .var_id(&t.variable)
                    .map(|id| model.var(id).units.clone())
                    .unwrap_or_default();
                CalculatorStep {
                    var: t.variable.clone(),
                    equation: Some(t.equation.clone()),
                    value: t.value,
                    unit,
                    kind: "graph equation".to_string(),
                }
            })
            .collect()
    };

    let mut chains = BTreeMap::new();
    let mut wall_steps = trace_to_steps(&wall);
    let mut days_steps = wall_steps.clone();
    days_steps.push(CalculatorStep {
        var: "training_days".to_string(),
        equation: None,
        value: training_days,
        unit: "days".to_string(),
        kind: "unit conversion".to_string(),
    });
    chains.insert("training_days".to_string(), days_steps);

    wall_steps.push(CalculatorStep {
        var: "gpu_hours".to_string(),
        equation: None,
        value: gpu_hours,
        unit: "GPU-hours".to_string(),
        kind: "unit conversion".to_string(),
    });
    chains.insert("gpu_hours".to_string(), wall_steps);

    let pw_steps = trace_to_steps(&power);
    let mut energy_steps: Vec<CalculatorStep> = pw_steps
        .iter()
        .filter(|s| {
            !matches!(
                s.var.as_str(),
                "econ.power.price_kwh" | "econ.power.price_ws" | "econ.run.power_cost"
            )
        })
        .cloned()
        .collect();
    energy_steps.push(CalculatorStep {
        var: "energy_mwh".to_string(),
        equation: None,
        value: energy_mwh,
        unit: "MWh".to_string(),
        kind: "unit conversion".to_string(),
    });
    chains.insert("energy_mwh".to_string(), energy_steps);
    chains.insert("electricity_cost".to_string(), pw_steps);
    chains.insert("hardware_cost".to_string(), trace_to_steps(&hw));
    chains.insert("total_cost".to_string(), trace_to_steps(&total));

    let mut tok_steps = trace_to_steps(&per_tok);
    tok_steps.push(CalculatorStep {
        var: "cost_per_million_tokens".to_string(),
        equation: None,
        value: cost_per_million_tokens,
        unit: "USD".to_string(),
        kind: "unit conversion".to_string(),
    });
    chains.insert("cost_per_million_tokens".to_string(), tok_steps);

    Ok(CalculatorOutput {
        gpu: gpu_key.to_string(),
        inputs: resolved,
        training_days,
        gpu_hours,
        energy_mwh,
        electricity_cost: power_cost,
        hardware_cost: hw_cost,
        total_cost,
        cost_per_million_tokens,
        chains,
    })
}

#[derive(Deserialize, Clone, Debug)]
struct HardwareEntry {
    peak_flops_dense_16bit: f64,
    #[serde(default)]
    tdp_w: Option<f64>,
}

#[derive(Deserialize, Clone, Debug)]
struct PublishedRunsFile {
    hardware: HashMap<String, HardwareEntry>,
    runs: Vec<PublishedRunEntry>,
}

#[derive(Deserialize, Clone, Debug)]
struct PublishedRunEntry {
    id: String,
    name: String,
    params: f64,
    tokens: f64,
    accelerator: String,
    #[serde(default)]
    n_gpus: Option<f64>,
    gpu_hours: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PublishedRunCheck {
    pub id: String,
    pub name: String,
    pub accelerator: String,
    pub reported_gpu_hours: f64,
    pub predicted_gpu_hours: f64,
    pub abs_error: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PublishedRunsSummary {
    pub n: usize,
    pub median_abs_error: f64,
    pub p90_abs_error: f64,
    pub within_30_percent: usize,
    pub runs: Vec<PublishedRunCheck>,
}

/// Evaluate all 27 published training runs (matching `calculator.check_against_published()`).
pub fn check_against_published(model: &ModelIR) -> Result<PublishedRunsSummary, String> {
    let data: PublishedRunsFile = serde_json::from_str(EMBEDDED_PUBLISHED_RUNS_JSON)
        .map_err(|e| format!("failed to parse published_runs.json: {e}"))?;

    let mut rows = Vec::with_capacity(data.runs.len());
    for r in data.runs {
        let hw = data
            .hardware
            .get(&r.accelerator)
            .ok_or_else(|| format!("unknown accelerator {:?} in published_runs.json", r.accelerator))?;
        let est = evaluate_calculator(
            model,
            &CalculatorInputs {
                params: r.params,
                tokens: r.tokens,
                gpu: "H100-SXM".to_string(),
                n_gpus: r.n_gpus.unwrap_or(1024.0),
                peak_flops: Some(hw.peak_flops_dense_16bit),
                tdp_w: Some(hw.tdp_w.unwrap_or(0.0)),
                mfu: None,
                pue: None,
                electricity_price: None,
                gpu_price: Some(0.0),
                useful_life_years: None,
                residual_fraction: None,
                other_hardware_fraction: None,
                gpu_power_fraction: None,
                server_power_fraction: None,
                facility_usd_per_w: None,
                facility_useful_life_years: None,
            },
        )?;
        let abs_err = (est.gpu_hours / r.gpu_hours - 1.0).abs();
        rows.push(PublishedRunCheck {
            id: r.id,
            name: r.name,
            accelerator: r.accelerator,
            reported_gpu_hours: r.gpu_hours,
            predicted_gpu_hours: est.gpu_hours,
            abs_error: abs_err,
        });
    }

    let mut abs_errs: Vec<f64> = rows.iter().map(|r| r.abs_error).collect();
    abs_errs.sort_by(|a, b| a.total_cmp(b));
    let n = abs_errs.len();
    let median_abs_error = if n == 0 {
        0.0
    } else if n % 2 == 1 {
        abs_errs[n / 2]
    } else {
        0.5 * (abs_errs[n / 2 - 1] + abs_errs[n / 2])
    };
    let p90_idx = if n == 0 {
        0
    } else {
        ((0.9 * (n as f64)).ceil() as usize)
            .saturating_sub(1)
            .min(n - 1)
    };
    let p90_abs_error = if n == 0 { 0.0 } else { abs_errs[p90_idx] };
    let within_30_percent = abs_errs.iter().filter(|&&e| e <= 0.30).count();

    Ok(PublishedRunsSummary {
        n,
        median_abs_error,
        p90_abs_error,
        within_30_percent,
        runs: rows,
    })
}
