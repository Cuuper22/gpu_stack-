//! Native Rust CLI (`gpu-stack-rs`) for stats, audit, resolve, estimate, and catalog export.

use gpu_stack_core::audit::{audit, export_catalog};
use gpu_stack_core::calculator::{evaluate_calculator, CalculatorInputs};
use gpu_stack_core::ir::ModelIR;
use gpu_stack_core::resolver::resolve;
use std::collections::HashMap;
use std::process;

fn fail_arg(msg: &str) -> ! {
    eprintln!("Error: {msg}");
    process::exit(1);
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> &'a str {
    *i += 1;
    match args.get(*i) {
        Some(v) => v.as_str(),
        None => fail_arg(&format!("missing value for {flag}")),
    }
}

fn parse_f64_arg(val: &str, flag: &str) -> f64 {
    val.parse::<f64>()
        .unwrap_or_else(|_| fail_arg(&format!("invalid float for {flag}: {val:?}")))
}

fn parse_kv_arg<'a>(val: &'a str, flag: &str) -> (&'a str, &'a str) {
    val.split_once('=')
        .unwrap_or_else(|| fail_arg(&format!("{flag} expects K=V, got {val:?}")))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: gpu-stack-rs <stats|audit|resolve|estimate|catalog> [options]");
        process::exit(2);
    }
    let model = ModelIR::embedded();

    match args[1].as_str() {
        "stats" => {
            let report = audit(model);
            println!("Registry stats (Rust core):");
            println!("  systems        {}", report.systems);
            println!("  variables      {}", report.variables);
            println!("  constants      {}", report.constants);
            println!("  equations      {}", report.equations);
            println!("  root_inputs    {}", report.root_inputs);
            println!("  leaves         {}", report.leaves);
        }
        "audit" => {
            let fail_on_issues = args.iter().any(|a| a == "--fail-on-issues");
            let report = audit(model);
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
            if fail_on_issues && report.hard_failures > 0 {
                process::exit(1);
            }
        }
        "resolve" => {
            if args.len() < 3 {
                eprintln!("Usage: gpu-stack-rs resolve <TARGET> [--preset NAME] [--assign K=V] [--variant K=V]");
                process::exit(2);
            }
            let target = &args[2];
            let mut preset: Option<String> = None;
            let mut assignments = HashMap::new();
            let mut variants = HashMap::new();
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--preset" => {
                        preset = Some(next_arg(&args, &mut i, "--preset").to_string());
                    }
                    "--assign" => {
                        let raw = next_arg(&args, &mut i, "--assign");
                        let (k, v) = parse_kv_arg(raw, "--assign");
                        assignments.insert(k.to_string(), parse_f64_arg(v, "--assign"));
                    }
                    "--variant" => {
                        let raw = next_arg(&args, &mut i, "--variant");
                        let (k, v) = parse_kv_arg(raw, "--variant");
                        variants.insert(k.to_string(), v.to_string());
                    }
                    other => {
                        fail_arg(&format!("unknown option: {other}"));
                    }
                }
                i += 1;
            }
            match resolve(model, target, &assignments, &variants, preset.as_deref()) {
                Ok(res) => println!("{}", serde_json::to_string_pretty(&res).unwrap()),
                Err(err) => {
                    eprintln!("Error: {err}");
                    process::exit(1);
                }
            }
        }
        "estimate" => {
            let mut params = 7e9;
            let mut tokens = 2e12;
            let mut gpu = "H100-SXM".to_string();
            let mut n_gpus = 1024.0;
            let mut mfu = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--params" => {
                        let raw = next_arg(&args, &mut i, "--params");
                        params = parse_f64_arg(raw, "--params");
                    }
                    "--tokens" => {
                        let raw = next_arg(&args, &mut i, "--tokens");
                        tokens = parse_f64_arg(raw, "--tokens");
                    }
                    "--gpu" => {
                        gpu = next_arg(&args, &mut i, "--gpu").to_string();
                    }
                    "--gpus" => {
                        let raw = next_arg(&args, &mut i, "--gpus");
                        n_gpus = parse_f64_arg(raw, "--gpus");
                    }
                    "--mfu" => {
                        let raw = next_arg(&args, &mut i, "--mfu");
                        mfu = Some(parse_f64_arg(raw, "--mfu"));
                    }
                    other => {
                        fail_arg(&format!("unknown option: {other}"));
                    }
                }
                i += 1;
            }
            let inp = CalculatorInputs {
                params,
                tokens,
                gpu,
                n_gpus,
                peak_flops: None,
                tdp_w: None,
                mfu,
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
            match evaluate_calculator(model, &inp) {
                Ok(out) => println!("{}", serde_json::to_string_pretty(&out).unwrap()),
                Err(err) => {
                    eprintln!("Error: {err}");
                    process::exit(1);
                }
            }
        }
        "catalog" => {
            let cat = export_catalog(model);
            println!("{}", serde_json::to_string(&cat).unwrap());
        }
        other => {
            fail_arg(&format!("unknown subcommand: {other}"));
        }
    }
}
