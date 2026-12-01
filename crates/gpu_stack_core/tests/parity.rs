//! Exhaustive Rust core unit + golden parity tests against `tests/fixtures/baseline_parity_golden.json`
//! and W1 cross-scope wiring tests.

use gpu_stack_core::audit::audit;
use gpu_stack_core::calculator::{check_against_published, evaluate_calculator, CalculatorInputs};
use gpu_stack_core::eval::eval_expr;
use gpu_stack_core::ir::{ExprIR, ModelIR, UnaryFn};
use gpu_stack_core::monte_carlo::{run_monte_carlo, Distribution, UncertainSpec};
use gpu_stack_core::resolver::{causal_cone, resolve, sweep_1d, ResolveError};
use gpu_stack_core::sobol::{run_sobol, SobolParam};
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

fn golden_json() -> Value {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../..")
        .join("tests/fixtures/baseline_parity_golden.json");
    let txt = fs::read_to_string(&path).expect("read baseline_parity_golden.json");
    serde_json::from_str(&txt).expect("parse baseline_parity_golden.json")
}

fn assert_close(actual: f64, expected: f64, rtol: f64, ctx: &str) {
    let scale = actual.abs().max(expected.abs()).max(1e-300);
    let diff = (actual - expected).abs();
    assert!(
        diff <= rtol * scale,
        "{ctx}: actual={actual} expected={expected} diff={diff} > tol={}",
        rtol * scale
    );
}

#[test]
fn test_sign_zero_and_erf_semantics() {
    let sign_zero = eval_expr(
        &ExprIR::Unary {
            fn_name: UnaryFn::Sign,
            arg: Box::new(ExprIR::Float { v: 0.0 }),
        },
        &[],
    );
    assert_eq!(sign_zero, 0.0);

    let sign_neg = eval_expr(
        &ExprIR::Unary {
            fn_name: UnaryFn::Sign,
            arg: Box::new(ExprIR::Float { v: -3.5 }),
        },
        &[],
    );
    assert_eq!(sign_neg, -1.0);

    let erf_1 = eval_expr(
        &ExprIR::Unary {
            fn_name: UnaryFn::Erf,
            arg: Box::new(ExprIR::Float { v: 1.0 }),
        },
        &[],
    );
    assert_close(erf_1, 0.8427007929497149, 1e-14, "erf(1.0)");
}

#[test]
fn test_audit_zero_cycles_and_w1_scope_wiring() {
    let model = ModelIR::embedded();
    let rep = audit(model);
    assert_eq!(rep.hard_failures, 0, "audit report: {rep:?}");
    assert_eq!(rep.cycles.len(), 0);
    assert_eq!(rep.orphan_value_equations.len(), 0);
    assert_eq!(rep.topological_order_length, model.variables.len());

    let scope_map: HashMap<&str, _> = rep.scopes.iter().map(|s| (s.scope.as_str(), s)).collect();
    assert_eq!(scope_map["memory_cell"].tier, "circuit_reference");
    for (name, sc) in &scope_map {
        if *name != "memory_cell" {
            assert_eq!(sc.tier, "core", "scope {name} should be core");
        }
    }
    assert!(scope_map["collective"]
        .outgoing_scopes
        .contains(&"training".to_string()));
    assert!(scope_map["precision"]
        .outgoing_scopes
        .contains(&"parallelism".to_string()));
    assert!(scope_map["precision"]
        .outgoing_scopes
        .contains(&"arithmetic".to_string()));
    assert!(scope_map["precision"]
        .outgoing_scopes
        .contains(&"kernel".to_string()));
    assert!(scope_map["precision"]
        .outgoing_scopes
        .contains(&"optimizer".to_string()));
    assert!(scope_map["kernel"]
        .outgoing_scopes
        .contains(&"training".to_string()));
    assert!(scope_map["optimizer"]
        .outgoing_scopes
        .contains(&"parallelism".to_string()));
}

#[test]
fn test_calculator_web_test_cases_parity() {
    let model = ModelIR::embedded();
    let golden = golden_json();
    let cases = golden["calculator_web_test_cases"]
        .as_array()
        .expect("cases");
    assert_eq!(cases.len(), 3);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let args = &case["args"];
        let inp = CalculatorInputs {
            params: args["params"].as_f64().unwrap(),
            tokens: args["tokens"].as_f64().unwrap(),
            gpu: args
                .get("gpu")
                .and_then(Value::as_str)
                .unwrap_or("H100-SXM")
                .to_string(),
            n_gpus: args.get("n_gpus").and_then(Value::as_f64).unwrap_or(1024.0),
            peak_flops: args.get("peak_flops").and_then(Value::as_f64),
            tdp_w: args.get("tdp_w").and_then(Value::as_f64),
            mfu: args.get("mfu").and_then(Value::as_f64),
            pue: args.get("pue").and_then(Value::as_f64),
            electricity_price: args.get("electricity_price").and_then(Value::as_f64),
            gpu_price: args.get("gpu_price").and_then(Value::as_f64),
            useful_life_years: args.get("useful_life_years").and_then(Value::as_f64),
            residual_fraction: args.get("residual_fraction").and_then(Value::as_f64),
            other_hardware_fraction: args.get("other_hardware_fraction").and_then(Value::as_f64),
            gpu_power_fraction: args.get("gpu_power_fraction").and_then(Value::as_f64),
            server_power_fraction: args.get("server_power_fraction").and_then(Value::as_f64),
            facility_usd_per_w: args.get("facility_usd_per_w").and_then(Value::as_f64),
            facility_useful_life_years: args
                .get("facility_useful_life_years")
                .and_then(Value::as_f64),
        };
        let out = evaluate_calculator(model, &inp).expect("calculator eval");
        let exp = &case["outputs"];
        assert_close(
            out.training_days,
            exp["training_days"].as_f64().unwrap(),
            1e-12,
            &format!("{name}:training_days"),
        );
        assert_close(
            out.gpu_hours,
            exp["gpu_hours"].as_f64().unwrap(),
            1e-12,
            &format!("{name}:gpu_hours"),
        );
        assert_close(
            out.energy_mwh,
            exp["energy_mwh"].as_f64().unwrap(),
            1e-12,
            &format!("{name}:energy_mwh"),
        );
        assert_close(
            out.electricity_cost,
            exp["electricity_cost"].as_f64().unwrap(),
            1e-12,
            &format!("{name}:electricity_cost"),
        );
        assert_close(
            out.hardware_cost,
            exp["hardware_cost"].as_f64().unwrap(),
            1e-12,
            &format!("{name}:hardware_cost"),
        );
        assert_close(
            out.total_cost,
            exp["total_cost"].as_f64().unwrap(),
            1e-12,
            &format!("{name}:total_cost"),
        );
        assert_close(
            out.cost_per_million_tokens,
            exp["cost_per_million_tokens"].as_f64().unwrap(),
            1e-12,
            &format!("{name}:cost_per_million_tokens"),
        );
    }
}

#[test]
fn test_published_27_runs_parity() {
    let model = ModelIR::embedded();
    let golden = golden_json();
    let summary = check_against_published(model).expect("published runs");
    let exp = &golden["published_runs"];
    assert_eq!(summary.n, exp["n"].as_u64().unwrap() as usize);
    assert_eq!(
        summary.within_30_percent,
        exp["within_30_percent"].as_u64().unwrap() as usize
    );
    assert_close(
        summary.median_abs_error,
        exp["median_abs_error"].as_f64().unwrap(),
        1e-12,
        "median_abs_error",
    );
    assert_close(
        summary.p90_abs_error,
        exp["p90_abs_error"].as_f64().unwrap(),
        1e-12,
        "p90_abs_error",
    );
}

#[test]
fn test_scenario_target_sets_and_standalone_presets_parity() {
    let model = ModelIR::embedded();
    let golden = golden_json();

    let empty_a = HashMap::new();
    let empty_v = HashMap::new();

    for (preset_name, targets) in golden["scenario_target_sets"].as_object().unwrap() {
        for entry in targets.as_array().unwrap() {
            let target = entry["target"].as_str().unwrap();
            let exp_val = entry["value_float"].as_f64();
            let res = resolve(model, target, &empty_a, &empty_v, Some(preset_name))
                .unwrap_or_else(|e| panic!("preset={preset_name} target={target} failed: {e}"));
            if let Some(ev) = exp_val {
                let av = res.value.unwrap_or_else(|| {
                    panic!(
                        "preset={preset_name} target={target} missing={:?}",
                        res.missing
                    )
                });
                assert_close(av, ev, 1e-12, &format!("{preset_name}:{target}"));
            }
        }
    }

    for (preset_name, targets) in golden["standalone_presets"].as_object().unwrap() {
        for (target, entry) in targets.as_object().unwrap() {
            let ev = entry["value"].as_f64().unwrap();
            let res = resolve(model, target, &empty_a, &empty_v, Some(preset_name))
                .unwrap_or_else(|e| panic!("standalone {preset_name}:{target} failed: {e}"));
            let av = res
                .value
                .unwrap_or_else(|| panic!("standalone {preset_name}:{target} unresolved"));
            assert_close(av, ev, 1e-12, &format!("standalone:{preset_name}:{target}"));
        }
    }
}

#[test]
fn test_all_728_scalar_equation_spot_checks_parity() {
    let model = ModelIR::embedded();
    let golden = golden_json();
    let checks = golden["scalar_equation_spot_checks"].as_object().unwrap();
    assert_eq!(checks.len(), 728);

    // Note: 3 equations were refactored under W1 to take intermediate bridge vars
    // (`col.eq.allreduce_ring`, `training.eq.t_comm_dp`, `arith.eq.peak_flops_sm`).
    // For those, resolve them via `resolve()` using the exact golden inputs to prove
    // exact algebraic equivalence with the baseline!
    let refactored = [
        "col.eq.allreduce_ring",
        "training.eq.t_comm_dp",
        "arith.eq.peak_flops_sm",
    ];

    let mut base_values = vec![0.0; model.variables.len()];
    for v in &model.variables {
        if v.is_constant {
            if let Some(cv) = v.constant_value {
                base_values[v.id as usize] = cv;
            }
        }
    }

    for (eq_name, item) in checks {
        let eid = *model
            .eq_by_name
            .get(eq_name)
            .unwrap_or_else(|| panic!("missing equation {eq_name}"));
        let eq = model.eq(eid);
        let inputs = item["inputs"].as_object().unwrap();

        let exp_val = match &item["expected"] {
            Value::Number(n) => n.as_f64().unwrap(),
            Value::String(s) if s == "inf" => f64::INFINITY,
            Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
            other => panic!("unexpected expected value for {eq_name}: {other:?}"),
        };

        let actual = if refactored.contains(&eq_name.as_str()) {
            let mut assign = HashMap::new();
            for (k, v) in inputs {
                assign.insert(k.clone(), v.as_f64().unwrap());
            }
            let lhs_name = &model.var(eq.lhs_var_id.unwrap()).name;
            let res = resolve(model, lhs_name, &assign, &HashMap::new(), None)
                .unwrap_or_else(|e| panic!("refactored {eq_name} resolve failed: {e}"));
            res.value.unwrap()
        } else {
            let mut vals = base_values.clone();
            for (k, v) in inputs {
                let vid = model.var_id(k).unwrap();
                vals[vid as usize] = v.as_f64().unwrap();
            }
            eval_expr(&eq.rhs_expr, &vals)
        };

        if exp_val.is_infinite() {
            assert!(
                actual.is_infinite() && actual.is_sign_positive() == exp_val.is_sign_positive(),
                "{eq_name}: expected {exp_val}, got {actual}"
            );
        } else {
            assert_close(actual, exp_val, 1e-12, eq_name);
        }
    }
}

#[test]
fn test_w1_cross_scope_chains_and_default_variants() {
    let model = ModelIR::embedded();

    // 1. precision -> parallelism (default BF16 = 2 bytes, FP8 = 1 byte, FP4 = 0.5 byte, MXFP8 = 1.03125 byte)
    let r_bf16 = resolve(model, "par.bpp", &HashMap::new(), &HashMap::new(), None).unwrap();
    assert_close(r_bf16.value.unwrap(), 2.0, 1e-12, "par.bpp default bf16");

    let mut v_fp8 = HashMap::new();
    v_fp8.insert(
        "precision.active.bytes_per_value".to_string(),
        "fp8".to_string(),
    );
    let r_fp8 = resolve(model, "par.bpp", &HashMap::new(), &v_fp8, None).unwrap();
    assert_close(r_fp8.value.unwrap(), 1.0, 1e-12, "par.bpp fp8");

    // 2. optimizer -> parallelism -> par.mem.opt (default AdamW 2 * FP32 4B = 8 B/param; Muon + int8 = 1 B/param)
    let mut a_opt = HashMap::new();
    a_opt.insert("par.n_params".to_string(), 1e9);
    let r_opt_def = resolve(model, "par.mem.opt", &a_opt, &HashMap::new(), None).unwrap();
    assert_close(r_opt_def.value.unwrap(), 8e9, 1e-12, "par.mem.opt default");

    let mut v_muon8 = HashMap::new();
    v_muon8.insert("opt.state_mult".to_string(), "muon".to_string());
    v_muon8.insert("opt.bytes_per_param".to_string(), "int8".to_string());
    let r_opt_m8 = resolve(model, "par.mem.opt", &a_opt, &v_muon8, None).unwrap();
    assert_close(r_opt_m8.value.unwrap(), 1e9, 1e-12, "par.mem.opt muon int8");

    // 3. kernel -> training.mfu (variant = "from_kernel"), while unselected still raises AmbiguousVariant
    let mut a_mfu = HashMap::new();
    a_mfu.insert("kernel.achieved_flops".to_string(), 500e12);
    a_mfu.insert("gpu.peak_flops".to_string(), 1000e12);
    a_mfu.insert("training.recompute_overhead".to_string(), 1.25);

    let err = resolve(model, "training.mfu", &a_mfu, &HashMap::new(), None).unwrap_err();
    assert!(matches!(err, ResolveError::AmbiguousVariant { .. }));

    let mut v_kern = HashMap::new();
    v_kern.insert("training.mfu".to_string(), "from_kernel".to_string());
    let r_mfu = resolve(model, "training.mfu", &a_mfu, &v_kern, None).unwrap();
    assert_close(r_mfu.value.unwrap(), 0.4, 1e-12, "training.mfu from_kernel");

    // 4. collective -> training.t_comm_dp (default ring matches algebraic 2*(d_DP-1)*alpha*N_b + 2*(d_DP-1)/d_DP*beta*B_grad)
    let mut a_dp = HashMap::new();
    a_dp.insert("par.dp".to_string(), 8.0);
    a_dp.insert("training.dp.alpha".to_string(), 1e-5);
    a_dp.insert("training.dp.beta".to_string(), 1e-10);
    a_dp.insert("training.dp.bucket_count".to_string(), 4.0);
    a_dp.insert("training.dp.grad_bytes".to_string(), 1e9);
    let r_dp = resolve(model, "training.t_comm_dp", &a_dp, &HashMap::new(), None).unwrap();
    let expected_dp = 14.0 * 1e-5 * 4.0 + (14.0 / 8.0) * 1e-10 * 1e9;
    assert_close(r_dp.value.unwrap(), expected_dp, 1e-12, "training.t_comm_dp ring");
}

#[test]
fn test_monte_carlo_sobol_causal_cone_and_sweep() {
    let model = ModelIR::embedded();
    let mut assign = HashMap::new();
    assign.insert("econ.gpu.capex".to_string(), 50_000.0);
    assign.insert("econ.asset.residual_fraction".to_string(), 0.05);
    assign.insert("econ.asset.useful_life".to_string(), 5.0 * 365.25 * 86400.0);

    let mc = run_monte_carlo(
        model,
        "econ.gpu.hourly_amortized",
        &assign,
        &HashMap::new(),
        &[UncertainSpec {
            name: "econ.gpu.capex".to_string(),
            distribution: Distribution::Uniform {
                low: 40_000.0,
                high: 60_000.0,
            },
        }],
        1000,
        42,
    )
    .unwrap();
    assert_eq!(mc.sample_count, 1000);
    assert_eq!(mc.failure_count, 0);
    assert!(mc.p05.unwrap() < mc.p50.unwrap() && mc.p50.unwrap() < mc.p95.unwrap());

    let sb = run_sobol(
        model,
        "econ.gpu.hourly_amortized",
        &assign,
        &HashMap::new(),
        &[
            SobolParam {
                name: "econ.gpu.capex".to_string(),
                label: "GPU capex".to_string(),
                lo: 25_000.0,
                hi: 100_000.0,
                log_uniform: true,
            },
            SobolParam {
                name: "econ.asset.useful_life".to_string(),
                label: "Useful life".to_string(),
                lo: 2.5 * 365.25 * 86400.0,
                hi: 10.0 * 365.25 * 86400.0,
                log_uniform: true,
            },
        ],
        512,
        7,
        true,
    )
    .unwrap();
    assert_eq!(sb.rows.len(), 2);
    assert!(sb.rows[0].total_order > 0.3);

    let cone = causal_cone(model, "econ.gpu.hourly_amortized", &assign, &HashMap::new()).unwrap();
    assert!(cone.nodes.len() >= 4);
    assert!(!cone.edges.is_empty());

    let sw = sweep_1d(
        model,
        "econ.gpu.hourly_amortized",
        "econ.gpu.capex",
        30_000.0,
        60_000.0,
        5,
        &assign,
        &HashMap::new(),
    )
    .unwrap();
    assert_eq!(sw.points.len(), 5);
    assert!(sw.points[4].y.unwrap() > sw.points[0].y.unwrap());
}

#[test]
fn test_sobol_high_dim_no_overflow_and_bounds_validation() {
    let model = ModelIR::embedded();
    // Pick 17+ positive inputs from a full scenario preset so 2*k = 34 > 32 (exercises fallback digital shift)
    let preset = model
        .preset("pythia_70m_dgx_h100_us_2024_industrial_full_tco_assumption")
        .expect("preset exists");
    let mut params = Vec::new();
    let mut keys: Vec<&String> = preset.assignments.keys().collect();
    keys.sort();
    for k in keys {
        let v = preset.assignments[k];
        if v > 0.0 && v.is_finite() {
            params.push(SobolParam {
                name: k.clone(),
                label: k.clone(),
                lo: v * 0.9,
                hi: v * 1.1,
                log_uniform: true,
            });
            if params.len() == 18 {
                break;
            }
        }
    }
    assert!(params.len() >= 17, "need >=17 params to trigger dim > 32");
    let assign_map: HashMap<String, f64> = preset
        .assignments
        .iter()
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    let var_map: HashMap<String, String> = preset
        .variants
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let res = run_sobol(
        model,
        "econ.cost.per_token",
        &assign_map,
        &var_map,
        &params,
        128,
        42,
        true,
    )
    .expect("run_sobol must succeed in debug mode for dim > 32");
    assert_eq!(res.rows.len(), params.len());

    // Reject lo >= hi
    let bad = run_sobol(
        model,
        "econ.cost.per_token",
        &assign_map,
        &var_map,
        &[SobolParam {
            name: "econ.gpu.capex".to_string(),
            label: "capex".to_string(),
            lo: 50_000.0,
            hi: 40_000.0,
            log_uniform: true,
        }],
        64,
        1,
        true,
    );
    assert!(bad.is_err(), "expected error when lo >= hi");
}

#[test]
fn test_sobol_centered_s1_additive_wallclock_probe() {
    let model = ModelIR::embedded();
    let mut assign = HashMap::new();
    assign.insert("arch.params_total_dense".to_string(), 7e9);
    assign.insert("training.total_tokens".to_string(), 2e12);
    assign.insert("par.n_gpus".to_string(), 1024.0);
    assign.insert("arch.tokens_per_step".to_string(), 4_194_304.0);
    assign.insert("training.recompute_overhead".to_string(), 1.0);
    assign.insert("training.optimizer_flop_multiplier".to_string(), 1.0);
    assign.insert("training.t_exposed_comm".to_string(), 0.0);
    assign.insert("training.t_mem_bound".to_string(), 0.0);
    assign.insert("training.overhead_fraction".to_string(), 0.0);
    assign.insert("training.cluster_availability".to_string(), 1.0);
    assign.insert("gpu.peak_flops_power_limited".to_string(), 989.4e12 * 0.40);

    let mut variants = HashMap::new();
    variants.insert("training.flops_per_step".to_string(), "dense".to_string());
    variants.insert("training.scaling_params".to_string(), "dense".to_string());

    let params = vec![
        SobolParam {
            name: "arch.params_total_dense".to_string(),
            label: "params".to_string(),
            lo: 6.3e9,
            hi: 7.7e9,
            log_uniform: true,
        },
        SobolParam {
            name: "training.total_tokens".to_string(),
            label: "tokens".to_string(),
            lo: 1.8e12,
            hi: 2.2e12,
            log_uniform: true,
        },
    ];
    let sb = run_sobol(
        model,
        "training.wallclock",
        &assign,
        &variants,
        &params,
        1024,
        42,
        true,
    )
    .expect("additive wallclock sobol");
    assert_eq!(sb.rows.len(), 2);
    for row in &sb.rows {
        assert!(
            (row.first_order - 0.5).abs() < 0.03,
            "expected S_1 ~ 0.5 for {}, got {}",
            row.var,
            row.first_order
        );
        assert!(
            (row.total_order - 0.5).abs() < 0.03,
            "expected S_T ~ 0.5 for {}, got {}",
            row.var,
            row.total_order
        );
    }
}

#[test]
fn test_unknown_preset_and_calculator_domain_guards() {
    let model = ModelIR::embedded();
    let err = resolve(
        model,
        "par.bpp",
        &HashMap::new(),
        &HashMap::new(),
        Some("no_such_preset"),
    )
    .unwrap_err();
    assert!(matches!(err, ResolveError::UnknownPreset { .. }));

    let base_calc = || CalculatorInputs {
        params: 7e9,
        tokens: 2e12,
        gpu: "H100-SXM".to_string(),
        n_gpus: 1024.0,
        peak_flops: None,
        tdp_w: None,
        mfu: None,
        pue: None,
        electricity_price: None,
        gpu_price: None,
        useful_life_years: None,
        residual_fraction: None,
        other_hardware_fraction: None,
        gpu_power_fraction: None,
        server_power_fraction: None,
        facility_usd_per_w: None,
        facility_useful_life_years: None,
    };

    let mut bad_life = base_calc();
    bad_life.useful_life_years = Some(0.0);
    assert!(evaluate_calculator(model, &bad_life).is_err());

    let mut bad_mfu = base_calc();
    bad_mfu.mfu = Some(1.5);
    assert!(evaluate_calculator(model, &bad_mfu).is_err());

    let mut bad_resid = base_calc();
    bad_resid.residual_fraction = Some(1.0);
    assert!(evaluate_calculator(model, &bad_resid).is_err());

    let mut bad_elec = base_calc();
    bad_elec.electricity_price = Some(-0.1);
    assert!(evaluate_calculator(model, &bad_elec).is_err());
}
