//! Deterministic TOML (`specs/`) -> `gpu_stack/data/graph_ir.json` compiler & verifier.
//!
//! Usage:
//!   cargo run --bin compile_specs -- [--specs specs] [--out gpu_stack/data/graph_ir.json] [--emit-catalog site/public/data/graph-catalog.json]

use gpu_stack_core::audit::{audit, export_catalog};
use gpu_stack_core::ir::{
    CountsIR, EqIR, ExprIR, ModelIR, PresetIR, RawModelIR, ReferenceIR, SystemIR, VarIR,
};
use gpu_stack_core::parser::{expr_to_latex, parse_cond_ir, parse_expr_ir};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::PathBuf;

const SCOPE_ORDER: &[&str] = &[
    "physical",
    "memory_cell",
    "memory_subsystem",
    "precision",
    "parallelism",
    "architecture",
    "arithmetic",
    "optimizer",
    "gpu",
    "interconnect",
    "kernel",
    "collective",
    "training",
    "cluster",
    "thermal",
    "economics",
    "power_forecast",
];

#[derive(Deserialize)]
struct ConstantsFile {
    constants: Vec<ConstantToml>,
}

#[derive(Deserialize)]
struct ConstantToml {
    name: String,
    symbol: String,
    value: f64,
    units: String,
    #[serde(default)]
    sp_units: Option<String>,
    #[serde(default)]
    source: String,
    description: String,
}

#[derive(Deserialize)]
struct DomainFile {
    system: SystemToml,
    #[serde(default)]
    variables: Vec<VarToml>,
    #[serde(default)]
    equations: Vec<EqToml>,
}

#[derive(Deserialize)]
struct SystemToml {
    name: String,
    scope: String,
    #[serde(default = "default_tier")]
    tier: String,
    description: String,
}

fn default_tier() -> String {
    "core".to_string()
}

#[derive(Deserialize)]
struct VarToml {
    name: String,
    symbol: String,
    units: String,
    #[serde(default)]
    sp_units: Option<String>,
    description: String,
    #[serde(default = "default_kind")]
    kind: String,
    #[serde(default)]
    positive: bool,
    #[serde(default)]
    nonnegative: bool,
    #[serde(default)]
    negative: bool,
    #[serde(default)]
    nonpositive: bool,
    #[serde(default)]
    integer: bool,
    #[serde(default)]
    noninteger: bool,
    #[serde(default)]
    binary: bool,
    #[serde(default)]
    value_range: Option<[f64; 2]>,
    #[serde(default)]
    default_variant: Option<String>,
    #[serde(default)]
    references: Vec<ReferenceIR>,
}

fn default_kind() -> String {
    "DERIVED".to_string()
}

#[derive(Deserialize)]
struct PieceToml {
    expr: String,
    cond: String,
}

#[derive(Deserialize)]
struct EqToml {
    name: String,
    kind: String,
    role: String,
    #[serde(default)]
    variant: Option<String>,
    lhs: String,
    rhs: String,
    #[serde(default = "default_eval_mode")]
    eval_mode: String,
    #[serde(default)]
    check_units: bool,
    description: String,
    #[serde(default)]
    references: Vec<ReferenceIR>,
    // Kind-specific optional fields
    #[serde(default)]
    op: Option<String>,
    #[serde(default)]
    validity: Option<String>,
    #[serde(default)]
    pieces: Option<Vec<PieceToml>>,
    #[serde(default)]
    indep_var: Option<String>,
    #[serde(default)]
    order: Option<i64>,
    #[serde(default)]
    boundary: Option<BTreeMap<String, String>>,
    #[serde(default)]
    iter_var: Option<String>,
    #[serde(default)]
    map_expr: Option<String>,
    #[serde(default)]
    initial: Option<String>,
    #[serde(default)]
    n_iter: Option<String>,
    #[serde(default)]
    convergence: Option<String>,
    #[serde(default)]
    distribution: Option<String>,
    #[serde(default)]
    parameters: Option<BTreeMap<String, String>>,
    #[serde(default)]
    mean: Option<String>,
    #[serde(default)]
    variance: Option<String>,
}

fn default_eval_mode() -> String {
    "scalar".to_string()
}

#[derive(Deserialize)]
struct PresetsFile {
    presets: Vec<PresetToml>,
    #[serde(default)]
    scenario_targets: Vec<ScenarioTargetToml>,
}

#[derive(Deserialize)]
struct PresetToml {
    name: String,
    module: String,
    description: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    notes: Vec<String>,
    #[serde(default)]
    assignments: BTreeMap<String, f64>,
    #[serde(default)]
    variants: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct ScenarioTargetToml {
    preset: String,
    targets: Vec<[String; 2]>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut specs_dir = PathBuf::from("specs");
    let mut out_path = PathBuf::from("gpu_stack/data/graph_ir.json");
    let mut catalog_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--specs" => {
                i += 1;
                specs_dir = PathBuf::from(&args[i]);
            }
            "--out" => {
                i += 1;
                out_path = PathBuf::from(&args[i]);
            }
            "--emit-catalog" => {
                i += 1;
                catalog_path = Some(PathBuf::from(&args[i]));
            }
            other => {
                return Err(format!("unknown argument: {other}").into());
            }
        }
        i += 1;
    }

    // 1. Load constants.toml
    let constants_text = fs::read_to_string(specs_dir.join("constants.toml"))?;
    let constants_doc: ConstantsFile = toml::from_str(&constants_text)?;

    // 2. Load all 17 domain TOMLs in deterministic SCOPE_ORDER
    let mut domain_docs: Vec<DomainFile> = Vec::with_capacity(SCOPE_ORDER.len());
    for scope in SCOPE_ORDER {
        let p = specs_dir.join("domains").join(format!("{scope}.toml"));
        let txt = fs::read_to_string(&p)
            .map_err(|e| format!("failed to read {}: {e}", p.display()))?;
        let doc: DomainFile =
            toml::from_str(&txt).map_err(|e| format!("failed to parse {}: {e}", p.display()))?;
        domain_docs.push(doc);
    }

    // 3. Assign dense u32 variable IDs (constants first, then domains in SCOPE_ORDER)
    let mut ir_vars: Vec<VarIR> = Vec::new();
    let mut var_by_name: HashMap<String, u32> = HashMap::new();
    let mut sym_to_id: HashMap<String, u32> = HashMap::new();
    let mut id_to_sym: Vec<String> = Vec::new();

    for c in &constants_doc.constants {
        let id = ir_vars.len() as u32;
        if var_by_name.insert(c.name.clone(), id).is_some() {
            return Err(format!("duplicate constant variable name: {}", c.name).into());
        }
        if sym_to_id.insert(c.symbol.clone(), id).is_some() {
            return Err(format!("duplicate symbol: {}", c.symbol).into());
        }
        id_to_sym.push(c.symbol.clone());
        ir_vars.push(VarIR {
            id,
            name: c.name.clone(),
            symbol: c.symbol.clone(),
            units: c.units.clone(),
            sp_units: c.sp_units.clone(),
            description: c.description.clone(),
            scope: "physics".to_string(),
            kind: "DEFINITIONAL".to_string(),
            is_constant: true,
            constant_value: Some(c.value),
            constant_source: Some(c.source.clone()),
            positive: true,
            nonnegative: false,
            negative: false,
            nonpositive: false,
            integer: false,
            noninteger: false,
            binary: false,
            value_range: None,
            default_variant: None,
            references: Vec::new(),
        });
    }

    let mut sys_var_ids_all: Vec<Vec<u32>> = Vec::with_capacity(domain_docs.len());
    for doc in &domain_docs {
        let mut s_vids = Vec::with_capacity(doc.variables.len());
        for v in &doc.variables {
            let id = ir_vars.len() as u32;
            if var_by_name.insert(v.name.clone(), id).is_some() {
                return Err(format!("duplicate variable name: {}", v.name).into());
            }
            if sym_to_id.insert(v.symbol.clone(), id).is_some() {
                return Err(format!("duplicate symbol: {} ({})", v.symbol, v.name).into());
            }
            id_to_sym.push(v.symbol.clone());
            s_vids.push(id);
            ir_vars.push(VarIR {
                id,
                name: v.name.clone(),
                symbol: v.symbol.clone(),
                units: v.units.clone(),
                sp_units: v.sp_units.clone(),
                description: v.description.clone(),
                scope: doc.system.scope.clone(),
                kind: v.kind.clone(),
                is_constant: false,
                constant_value: None,
                constant_source: None,
                positive: v.positive,
                nonnegative: v.nonnegative,
                negative: v.negative,
                nonpositive: v.nonpositive,
                integer: v.integer,
                noninteger: v.noninteger,
                binary: v.binary,
                value_range: v.value_range,
                default_variant: v.default_variant.clone(),
                references: v.references.clone(),
            });
        }
        sys_var_ids_all.push(s_vids);
    }

    // 4. Parse all equations into ExprIR / CondIR with sorted var_ids
    let mut ir_eqs: Vec<EqIR> = Vec::new();
    let mut ir_systems: Vec<SystemIR> = Vec::with_capacity(domain_docs.len());
    let mut eq_names = HashMap::new();
    let mut has_value_def = vec![false; ir_vars.len()];

    for (idx, doc) in domain_docs.iter().enumerate() {
        let mut sys_eq_ids = Vec::with_capacity(doc.equations.len());
        for eq in &doc.equations {
            let eq_id = ir_eqs.len() as u32;
            if eq_names.insert(eq.name.clone(), eq_id).is_some() {
                return Err(format!("duplicate equation name: {}", eq.name).into());
            }
            sys_eq_ids.push(eq_id);

            let allow_unknown = eq.eval_mode != "scalar"
                || matches!(eq.kind.as_str(), "differential" | "iterative" | "stochastic");

            let lhs_expr = parse_expr_ir(&eq.lhs, &sym_to_id, allow_unknown)
                .map_err(|e| format!("failed parsing lhs of {}: {e}", eq.name))?;
            let rhs_expr = if eq.kind == "piecewise" {
                if let Some(ref pieces) = eq.pieces {
                    let mut branches = Vec::with_capacity(pieces.len());
                    for p in pieces {
                        let pe = parse_expr_ir(&p.expr, &sym_to_id, allow_unknown)
                            .map_err(|e| format!("failed parsing piece expr of {}: {e}", eq.name))?;
                        let pc = parse_cond_ir(&p.cond, &sym_to_id, allow_unknown)
                            .map_err(|e| format!("failed parsing piece cond of {}: {e}", eq.name))?;
                        branches.push((pe, pc));
                    }
                    ExprIR::Piecewise { branches }
                } else {
                    parse_expr_ir(&eq.rhs, &sym_to_id, allow_unknown)
                        .map_err(|e| format!("failed parsing rhs of {}: {e}", eq.name))?
                }
            } else {
                parse_expr_ir(&eq.rhs, &sym_to_id, allow_unknown)
                    .map_err(|e| format!("failed parsing rhs of {}: {e}", eq.name))?
            };

            let validity_cond = match eq.validity {
                Some(ref vs) => Some(
                    parse_cond_ir(vs, &sym_to_id, allow_unknown)
                        .map_err(|e| format!("failed parsing validity of {}: {e}", eq.name))?,
                ),
                None => None,
            };

            let mean_expr = match eq.mean {
                Some(ref ms) => Some(
                    parse_expr_ir(ms, &sym_to_id, allow_unknown)
                        .map_err(|e| format!("failed parsing mean of {}: {e}", eq.name))?,
                ),
                None => None,
            };

            let variance_expr = match eq.variance {
                Some(ref vs) => Some(
                    parse_expr_ir(vs, &sym_to_id, allow_unknown)
                        .map_err(|e| format!("failed parsing variance of {}: {e}", eq.name))?,
                ),
                None => None,
            };

            let lhs_var_id = match &lhs_expr {
                ExprIR::Var { id } => Some(*id),
                _ => None,
            };
            if eq.role != "CONSTRAINT" {
                if let Some(lid) = lhs_var_id {
                    has_value_def[lid as usize] = true;
                }
            }

            let mut lhs_var_ids = Vec::new();
            lhs_expr.collect_var_ids(&mut lhs_var_ids);
            lhs_var_ids.sort_unstable();
            lhs_var_ids.dedup();

            let mut rhs_var_ids = Vec::new();
            rhs_expr.collect_var_ids(&mut rhs_var_ids);
            if let Some(ref vc) = validity_cond {
                vc.collect_var_ids(&mut rhs_var_ids);
            }
            if let Some(ref me) = mean_expr {
                me.collect_var_ids(&mut rhs_var_ids);
            }
            if let Some(ref ve) = variance_expr {
                ve.collect_var_ids(&mut rhs_var_ids);
            }
            if let Some(ref indep) = eq.indep_var {
                if let Some(&id) = sym_to_id.get(indep) {
                    rhs_var_ids.push(id);
                }
            }
            if let Some(ref bnd) = eq.boundary {
                for (k, v) in bnd {
                    if let Ok(e) = parse_expr_ir(k, &sym_to_id, true) {
                        e.collect_var_ids(&mut rhs_var_ids);
                    }
                    if let Ok(e) = parse_expr_ir(v, &sym_to_id, true) {
                        e.collect_var_ids(&mut rhs_var_ids);
                    }
                }
            }
            if let Some(ref init) = eq.initial {
                if let Ok(e) = parse_expr_ir(init, &sym_to_id, true) {
                    e.collect_var_ids(&mut rhs_var_ids);
                }
            }
            if let Some(ref ni) = eq.n_iter {
                if let Ok(e) = parse_expr_ir(ni, &sym_to_id, true) {
                    e.collect_var_ids(&mut rhs_var_ids);
                }
            }
            if let Some(ref conv) = eq.convergence {
                if let Ok(c) = parse_cond_ir(conv, &sym_to_id, true) {
                    c.collect_var_ids(&mut rhs_var_ids);
                }
            }
            if let Some(ref params) = eq.parameters {
                for v in params.values() {
                    if let Ok(e) = parse_expr_ir(v, &sym_to_id, true) {
                        e.collect_var_ids(&mut rhs_var_ids);
                    }
                }
            }
            rhs_var_ids.sort_unstable();
            rhs_var_ids.dedup();

            let mut all_var_ids = lhs_var_ids.clone();
            all_var_ids.extend_from_slice(&rhs_var_ids);
            all_var_ids.sort_unstable();
            all_var_ids.dedup();

            // Build kind-specific metadata matching extract_specs_from_sympy.py
            let meta = match eq.kind.as_str() {
                "differential" => Some(serde_json::json!({
                    "indep_var": eq.indep_var,
                    "indep_var_id": eq.indep_var.as_ref().and_then(|s| sym_to_id.get(s).copied()),
                    "order": eq.order.unwrap_or(1),
                    "boundary": eq.boundary.clone().unwrap_or_default(),
                })),
                "iterative" => Some(serde_json::json!({
                    "iter_var": eq.iter_var,
                    "map_expr": eq.map_expr,
                    "initial": eq.initial,
                    "n_iter": eq.n_iter,
                    "convergence": eq.convergence,
                })),
                "stochastic" => Some(serde_json::json!({
                    "distribution": eq.distribution,
                    "parameters": eq.parameters.clone().unwrap_or_default(),
                })),
                _ => None,
            };

            let rel_op_latex = match eq.op.as_deref() {
                Some("<=") => "\\leq",
                Some("<") => "<",
                Some(">=") => "\\geq",
                Some(">") => ">",
                Some("!=") => "\\neq",
                _ => "=",
            };
            let latex = format!(
                "{} {rel_op_latex} {}",
                expr_to_latex(&lhs_expr, &id_to_sym),
                expr_to_latex(&rhs_expr, &id_to_sym),
            );

            ir_eqs.push(EqIR {
                id: eq_id,
                name: eq.name.clone(),
                scope: doc.system.scope.clone(),
                kind: eq.kind.clone(),
                role: eq.role.clone(),
                variant: eq.variant.clone(),
                eval_mode: eq.eval_mode.clone(),
                check_units: eq.check_units,
                description: eq.description.clone(),
                lhs_str: eq.lhs.clone(),
                rhs_str: eq.rhs.clone(),
                latex,
                lhs_var_id,
                lhs_var_ids,
                rhs_var_ids,
                all_var_ids,
                lhs_expr,
                rhs_expr,
                op: eq.op.clone(),
                validity_cond,
                mean_expr,
                variance_expr,
                references: eq.references.clone(),
                meta,
            });
        }

        ir_systems.push(SystemIR {
            name: doc.system.name.clone(),
            scope: doc.system.scope.clone(),
            tier: doc.system.tier.clone(),
            description: doc.system.description.clone(),
            var_ids: sys_var_ids_all[idx].clone(),
            eq_ids: sys_eq_ids,
        });
    }

    // 5. Auto-classify variable kinds consistently (ROOT_INPUT vs DERIVED)
    for (idx, v) in ir_vars.iter_mut().enumerate() {
        if v.is_constant {
            continue;
        }
        if !has_value_def[idx] {
            v.kind = "ROOT_INPUT".to_string();
        } else if v.kind == "ROOT_INPUT" {
            v.kind = "DERIVED".to_string();
        }
    }

    // 6. Load presets.toml
    let presets_text = fs::read_to_string(specs_dir.join("presets.toml"))?;
    let presets_doc: PresetsFile = toml::from_str(&presets_text)?;

    let mut ir_presets = Vec::with_capacity(presets_doc.presets.len());
    for p in presets_doc.presets {
        let mut assignment_ids = BTreeMap::new();
        for (k, &v) in &p.assignments {
            let Some(&vid) = var_by_name.get(k) else {
                return Err(format!("preset {} assigns unknown variable {k:?}", p.name).into());
            };
            assignment_ids.insert(vid.to_string(), v);
        }
        ir_presets.push(PresetIR {
            name: p.name,
            module: p.module,
            description: p.description,
            source: p.source,
            notes: p.notes,
            assignments: p.assignments,
            variants: p.variants,
            assignment_ids,
        });
    }

    let mut ir_scenario_targets = BTreeMap::new();
    for st in presets_doc.scenario_targets {
        ir_scenario_targets.insert(st.preset, st.targets);
    }

    let scalar_count = ir_eqs.iter().filter(|e| e.eval_mode == "scalar").count();
    let counts = CountsIR {
        variables: ir_vars.len(),
        constants: constants_doc.constants.len(),
        equations: ir_eqs.len(),
        scalar_equations: scalar_count,
        non_scalar_equations: ir_eqs.len() - scalar_count,
        inequalities: ir_eqs.iter().filter(|e| e.kind == "inequality").count(),
        approximations: ir_eqs.iter().filter(|e| e.kind == "approximation").count(),
        piecewise: ir_eqs.iter().filter(|e| e.kind == "piecewise").count(),
        systems: ir_systems.len(),
        presets: ir_presets.len(),
    };

    let raw = RawModelIR {
        schema: "gpu-stack.graph-ir.v1".to_string(),
        source_commit: "specs-compiled".to_string(),
        counts: counts.clone(),
        systems: ir_systems,
        variables: ir_vars,
        equations: ir_eqs,
        presets: ir_presets,
        scenario_targets: ir_scenario_targets,
    };

    // 7. Verify structural integrity before writing!
    let model = ModelIR::from_raw(raw.clone());
    let report = audit(&model);
    if report.hard_failures > 0 {
        return Err(format!(
            "compiled graph failed structural audit: cycles={:?}, orphans={:?}, topo={}/{}",
            report.cycles,
            report.orphan_value_equations,
            report.topological_order_length,
            report.variables
        )
        .into());
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string(&raw)?;
    fs::write(&out_path, &json)?;

    println!(
        "compile_specs OK: {} vars ({} constants), {} eqs ({} scalar, {} non-scalar), {} systems, {} presets, 0 cycles -> {} ({} bytes)",
        counts.variables,
        counts.constants,
        counts.equations,
        counts.scalar_equations,
        counts.non_scalar_equations,
        counts.systems,
        counts.presets,
        out_path.display(),
        json.len()
    );

    if let Some(cpath) = catalog_path {
        if let Some(parent) = cpath.parent() {
            fs::create_dir_all(parent)?;
        }
        let catalog = export_catalog(&model);
        let cjson = serde_json::to_string(&catalog)?;
        fs::write(&cpath, &cjson)?;
        println!(
            "emitted graph catalog -> {} ({} bytes)",
            cpath.display(),
            cjson.len()
        );
    }

    Ok(())
}
