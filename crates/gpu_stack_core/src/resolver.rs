//! Scenario resolver: boundary-override cone pruning, variant + `default_variant`
//! dispatch, topological evaluation, O(1) domain constraints, inequality and
//! approximation-validity checking with bounded helper expansion (`max_helper_nodes = 64`),
//! causal cone export, and 1D parameter sweeps.

use crate::eval::{eval_cond, eval_expr, CompiledCone};
use crate::ir::{CmpOp, CondIR, EqIR, ModelIR};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

const MAX_HELPER_NODES: usize = 64;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ResolveError {
    UnknownVariable { name: String },
    UnknownPreset { name: String },
    InvalidVariantSelector { message: String },
    AmbiguousVariant { variable: String, message: String },
    Underdetermined { target: String, missing: Vec<String>, message: String },
    CycleDetected { variables: Vec<String> },
    NonScalarEquation { equation: String, variable: String },
}

impl fmt::Display for ResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResolveError::UnknownVariable { name } => write!(f, "unknown variable name: {name:?}"),
            ResolveError::UnknownPreset { name } => write!(f, "unknown preset name: {name:?}"),
            ResolveError::InvalidVariantSelector { message } => write!(f, "{message}"),
            ResolveError::AmbiguousVariant { message, .. } => write!(f, "{message}"),
            ResolveError::Underdetermined { message, .. } => write!(f, "{message}"),
            ResolveError::CycleDetected { variables } => {
                write!(f, "selected resolver dependency graph is cyclic: {variables:?}")
            }
            ResolveError::NonScalarEquation { equation, variable } => write!(
                f,
                "equation {equation:?} for {variable:?} is non-scalar (symbolic_only)"
            ),
        }
    }
}

impl std::error::Error for ResolveError {}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TraceStep {
    pub variable: String,
    pub equation: String,
    pub role: String,
    pub variant: Option<String>,
    pub value: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ConstraintResult {
    pub equation: String,
    pub variable: String,
    pub satisfied: Option<bool>,
    pub missing: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ApproxValidityResult {
    pub equation: String,
    pub variable: String,
    pub satisfied: Option<bool>,
    pub missing: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ResolveResult {
    pub target: String,
    pub unit: String,
    pub value: Option<f64>,
    pub trace: Vec<TraceStep>,
    pub values: BTreeMap<String, f64>,
    pub missing: Vec<String>,
    pub constraints: Vec<ConstraintResult>,
    pub approximation_validity: Vec<ApproxValidityResult>,
    pub violated_constraints: Vec<String>,
    pub violated_approximation_validity: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CausalConeNode {
    pub id: u32,
    pub name: String,
    pub symbol: String,
    pub scope: String,
    pub units: String,
    pub kind: String,
    pub assigned: bool,
    pub value: Option<f64>,
    pub equation: Option<String>,
    pub depth: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CausalConeEdge {
    pub from: String,
    pub to: String,
    pub equation: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CausalConeExport {
    pub target: String,
    pub nodes: Vec<CausalConeNode>,
    pub edges: Vec<CausalConeEdge>,
    pub missing: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SweepPoint {
    pub x: f64,
    pub y: Option<f64>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SweepResult {
    pub target: String,
    pub target_unit: String,
    pub sweep_var: String,
    pub sweep_unit: String,
    pub points: Vec<SweepPoint>,
}

/// Validate all caller-supplied variant selectors against the model.
pub fn validate_variant_selectors(
    model: &ModelIR,
    variants: &HashMap<String, String>,
) -> Result<(), ResolveError> {
    for (name, key) in variants {
        let Some(vid) = model.var_id(name) else {
            return Err(ResolveError::InvalidVariantSelector {
                message: format!("unknown variant selector variable: {name:?}"),
            });
        };
        let keys = model.variant_keys(vid);
        if keys.is_empty() {
            return Err(ResolveError::InvalidVariantSelector {
                message: format!("{name:?} has no VARIANT relations; cannot select {key:?}"),
            });
        }
        if !keys.contains(key) {
            return Err(ResolveError::InvalidVariantSelector {
                message: format!(
                    "{name:?}: variant key {key:?} does not match any of {keys:?}"
                ),
            });
        }
    }
    Ok(())
}

/// Select the unique defining equation for `var_id`, respecting `variants` and `var.default_variant`.
pub fn select_equation<'a>(
    model: &'a ModelIR,
    var_id: u32,
    variants: &HashMap<String, String>,
) -> Result<Option<&'a EqIR>, ResolveError> {
    let var = model.var(var_id);
    let defs = &model.defining_eqs[var_id as usize];

    let identities: Vec<&EqIR> = defs
        .iter()
        .map(|&eid| model.eq(eid))
        .filter(|e| e.role == "IDENTITY")
        .collect();
    if identities.len() == 1 {
        return Ok(Some(identities[0]));
    }
    if identities.len() > 1 {
        return Err(ResolveError::AmbiguousVariant {
            variable: var.name.clone(),
            message: format!(
                "{} has {} identity relations. Re-tag with VARIANT roles or narrow the resolver call.",
                var.name,
                identities.len()
            ),
        });
    }

    let variant_eqs: Vec<&EqIR> = defs
        .iter()
        .map(|&eid| model.eq(eid))
        .filter(|e| e.role == "VARIANT")
        .collect();
    if !variant_eqs.is_empty() {
        let chosen = variants
            .get(&var.name)
            .map(String::as_str)
            .or(var.default_variant.as_deref());
        let Some(key) = chosen else {
            let keys = model.variant_keys(var_id);
            return Err(ResolveError::AmbiguousVariant {
                variable: var.name.clone(),
                message: format!(
                    "{} has variant relations {:?}. Pass variants={{'{}': <one-of>}} to select one.",
                    var.name, keys, var.name
                ),
            });
        };
        let matching: Vec<&EqIR> = variant_eqs
            .into_iter()
            .filter(|e| e.variant.as_deref() == Some(key))
            .collect();
        if matching.is_empty() {
            let keys = model.variant_keys(var_id);
            return Err(ResolveError::AmbiguousVariant {
                variable: var.name.clone(),
                message: format!(
                    "{}: variant key {:?} does not match any of {:?}.",
                    var.name, key, keys
                ),
            });
        }
        if matching.len() > 1 {
            return Err(ResolveError::AmbiguousVariant {
                variable: var.name.clone(),
                message: format!(
                    "{}: variant key {:?} matches {} relations.",
                    var.name,
                    key,
                    matching.len()
                ),
            });
        }
        return Ok(Some(matching[0]));
    }

    let approx: Vec<&EqIR> = defs
        .iter()
        .map(|&eid| model.eq(eid))
        .filter(|e| e.role == "APPROXIMATION")
        .collect();
    if approx.len() == 1 {
        return Ok(Some(approx[0]));
    }
    if approx.len() > 1 {
        return Err(ResolveError::AmbiguousVariant {
            variable: var.name.clone(),
            message: format!(
                "{} has {} approximation relations. Narrow the resolver call.",
                var.name,
                approx.len()
            ),
        });
    }

    Ok(None)
}

fn is_unselected_variant_family(
    model: &ModelIR,
    var_id: u32,
    variants: &HashMap<String, String>,
) -> bool {
    let var = model.var(var_id);
    if variants.contains_key(&var.name) || var.default_variant.is_some() {
        return false;
    }
    let defs = &model.defining_eqs[var_id as usize];
    let has_variant = defs.iter().any(|&eid| model.eq(eid).role == "VARIANT");
    let has_identity = defs.iter().any(|&eid| model.eq(eid).role == "IDENTITY");
    has_variant && !has_identity
}

/// Exact parity with `gpu_stack/core/resolver_graph.py::_resolution_cone`.
pub fn resolution_cone(
    model: &ModelIR,
    target_id: u32,
    assigned: &HashSet<u32>,
    variants: &HashMap<String, String>,
) -> Result<Vec<u32>, ResolveError> {
    let mut out = BTreeSet::new();
    let mut visiting = HashSet::new();
    let mut potential_cache: HashMap<u32, (bool, bool)> = HashMap::new();

    fn potential(
        model: &ModelIR,
        vid: u32,
        assigned: &HashSet<u32>,
        variants: &HashMap<String, String>,
        visiting: &mut HashSet<u32>,
        cache: &mut HashMap<u32, (bool, bool)>,
    ) -> Result<(bool, bool), ResolveError> {
        if assigned.contains(&vid) {
            return Ok((true, true));
        }
        if let Some(&cached) = cache.get(&vid) {
            return Ok(cached);
        }
        if model.var(vid).is_constant {
            cache.insert(vid, (false, true));
            return Ok((false, true));
        }
        if visiting.contains(&vid) {
            return Ok((false, false));
        }
        if is_unselected_variant_family(model, vid, variants) {
            cache.insert(vid, (false, false));
            return Ok((false, false));
        }
        visiting.insert(vid);
        let res = match select_equation(model, vid, variants)? {
            None => (false, false),
            Some(eq) => {
                if eq.eval_mode != "scalar" {
                    (false, false)
                } else {
                    let deps = eq.value_dep_ids();
                    if deps.is_empty() {
                        (false, true)
                    } else {
                        let mut any_assigned = false;
                        let mut all_resolvable = true;
                        for dep in deps {
                            let (ha, fr) =
                                potential(model, dep, assigned, variants, visiting, cache)?;
                            any_assigned |= ha;
                            all_resolvable &= fr;
                        }
                        (any_assigned, all_resolvable)
                    }
                }
            }
        };
        visiting.remove(&vid);
        cache.insert(vid, res);
        Ok(res)
    }

    fn visit(
        model: &ModelIR,
        vid: u32,
        assigned: &HashSet<u32>,
        variants: &HashMap<String, String>,
        out: &mut BTreeSet<u32>,
        visiting: &mut HashSet<u32>,
        cache: &mut HashMap<u32, (bool, bool)>,
    ) -> Result<(), ResolveError> {
        if visiting.contains(&vid) {
            return Ok(());
        }
        out.insert(vid);
        if assigned.contains(&vid) || model.var(vid).is_constant {
            return Ok(());
        }
        visiting.insert(vid);
        if is_unselected_variant_family(model, vid, variants) {
            visiting.remove(&vid);
            return Ok(());
        }
        if let Some(eq) = select_equation(model, vid, variants)? {
            if eq.eval_mode == "scalar" {
                for dep in eq.value_dep_ids() {
                    let (ha, fr) = potential(model, dep, assigned, variants, visiting, cache)?;
                    if ha || fr {
                        visit(model, dep, assigned, variants, out, visiting, cache)?;
                    }
                }
            }
        }
        visiting.remove(&vid);
        Ok(())
    }

    visit(
        model,
        target_id,
        assigned,
        variants,
        &mut out,
        &mut visiting,
        &mut potential_cache,
    )?;

    let mut cone: Vec<u32> = out.into_iter().collect();
    cone.sort_by(|&a, &b| model.var(a).name.cmp(&model.var(b).name));
    Ok(cone)
}

/// Topological sort restricted to `cone` following selected equations.
pub fn topo_order_restricted(
    model: &ModelIR,
    cone: &[u32],
    variants: &HashMap<String, String>,
    boundaries: &HashSet<u32>,
) -> Result<Vec<u32>, ResolveError> {
    let cone_set: HashSet<u32> = cone.iter().copied().collect();
    let mut in_deg: HashMap<u32, usize> = HashMap::with_capacity(cone.len());
    let mut dependents: HashMap<u32, Vec<u32>> = HashMap::with_capacity(cone.len());
    for &vid in cone {
        dependents.insert(vid, Vec::new());
    }

    for &vid in cone {
        let deps = if boundaries.contains(&vid) || model.var(vid).is_constant {
            Vec::new()
        } else {
            match select_equation(model, vid, variants) {
                Ok(Some(eq)) if eq.eval_mode == "scalar" => eq
                    .value_dep_ids()
                    .into_iter()
                    .filter(|d| cone_set.contains(d))
                    .collect(),
                Ok(_) | Err(ResolveError::AmbiguousVariant { .. }) => Vec::new(),
                Err(e) => return Err(e),
            }
        };
        in_deg.insert(vid, deps.len());
        for d in deps {
            dependents.get_mut(&d).unwrap().push(vid);
        }
    }

    let mut ready: Vec<u32> = cone
        .iter()
        .copied()
        .filter(|vid| in_deg[vid] == 0)
        .collect();
    let mut out = Vec::with_capacity(cone.len());
    while let Some(v) = ready.pop() {
        out.push(v);
        for &dep in &dependents[&v] {
            let deg = in_deg.get_mut(&dep).unwrap();
            *deg -= 1;
            if *deg == 0 {
                ready.push(dep);
            }
        }
    }

    if out.len() != cone.len() {
        let mut remaining: Vec<String> = cone
            .iter()
            .copied()
            .filter(|vid| in_deg[vid] > 0)
            .map(|vid| model.var(vid).name.clone())
            .collect();
        remaining.sort();
        return Err(ResolveError::CycleDetected {
            variables: remaining,
        });
    }

    Ok(out)
}

/// Compile a flat topological `CompiledCone` for fast repeated numeric evaluations.
pub fn compile_cone(
    model: &ModelIR,
    target_name: &str,
    assignments: &HashMap<String, f64>,
    variants: &HashMap<String, String>,
) -> Result<CompiledCone, ResolveError> {
    let target_id = model
        .var_id(target_name)
        .ok_or_else(|| ResolveError::UnknownVariable {
            name: target_name.to_string(),
        })?;
    validate_variant_selectors(model, variants)?;

    let mut assigned_ids = HashSet::with_capacity(assignments.len());
    let mut base_values = vec![f64::NAN; model.variables.len()];
    for v in &model.variables {
        if v.is_constant {
            if let Some(cv) = v.constant_value {
                base_values[v.id as usize] = cv;
            }
        }
    }
    for (k, &val) in assignments {
        let vid = model
            .var_id(k)
            .ok_or_else(|| ResolveError::UnknownVariable { name: k.clone() })?;
        assigned_ids.insert(vid);
        base_values[vid as usize] = val;
    }

    let cone = resolution_cone(model, target_id, &assigned_ids, variants)?;
    let order = topo_order_restricted(model, &cone, variants, &assigned_ids)?;

    let mut known: HashSet<u32> = assigned_ids.clone();
    for v in &model.variables {
        if v.is_constant {
            known.insert(v.id);
        }
    }

    let mut steps = Vec::new();
    let mut missing = BTreeSet::new();
    for vid in order {
        if known.contains(&vid) {
            continue;
        }
        let Some(eq) = select_equation(model, vid, variants)? else {
            missing.insert(model.var(vid).name.clone());
            continue;
        };
        if eq.eval_mode != "scalar" {
            return Err(ResolveError::NonScalarEquation {
                equation: eq.name.clone(),
                variable: model.var(vid).name.clone(),
            });
        }
        let deps = eq.value_dep_ids();
        let mut step_missing = false;
        for d in deps {
            if !known.contains(&d) {
                missing.insert(model.var(d).name.clone());
                step_missing = true;
            }
        }
        if step_missing {
            continue;
        }
        known.insert(vid);
        steps.push((vid, eq.id));
    }

    if !known.contains(&target_id) || !missing.is_empty() {
        let missing_vec: Vec<String> = missing.into_iter().collect();
        return Err(ResolveError::Underdetermined {
            target: target_name.to_string(),
            message: format!(
                "Cannot resolve {target_name:?}: missing {} input(s): {:?}",
                missing_vec.len(),
                missing_vec
            ),
            missing: missing_vec,
        });
    }

    Ok(CompiledCone {
        target_id,
        base_values,
        steps,
    })
}

/// Bounded helper expansion for constraint / approximation validity checks (`max_helper_nodes = 64`).
fn extend_values_for_vars(
    model: &ModelIR,
    needed_ids: &[u32],
    values: &mut [f64],
    known: &mut HashSet<u32>,
    variants: &HashMap<String, String>,
) {
    let mut remaining = MAX_HELPER_NODES;
    let mut attempted = HashSet::new();

    for &vid in needed_ids {
        if remaining == 0 {
            break;
        }
        if known.contains(&vid) || attempted.contains(&vid) {
            continue;
        }
        attempted.insert(vid);

        let Ok(cone) = resolution_cone(model, vid, known, variants) else {
            continue;
        };
        let new_nodes: Vec<u32> = cone.iter().copied().filter(|id| !known.contains(id)).collect();
        if new_nodes.len() > remaining {
            continue;
        }
        let Ok(order) = topo_order_restricted(model, &cone, variants, known) else {
            continue;
        };

        let mut local_vals: HashMap<u32, f64> = HashMap::new();
        let mut local_known = known.clone();
        let mut ok = true;
        let mut computed = 0usize;

        for node_id in order {
            if local_known.contains(&node_id) {
                continue;
            }
            if model.var(node_id).is_constant {
                if let Some(cv) = model.var(node_id).constant_value {
                    local_vals.insert(node_id, cv);
                    local_known.insert(node_id);
                    computed += 1;
                }
                continue;
            }
            let Ok(Some(eq)) = select_equation(model, node_id, variants) else {
                ok = false;
                break;
            };
            if eq.eval_mode != "scalar" {
                ok = false;
                break;
            }
            let deps = eq.value_dep_ids();
            if deps.iter().any(|d| !local_known.contains(d)) {
                ok = false;
                break;
            }
            // Temporarily apply local_vals to evaluate
            let mut scratch = values.to_vec();
            for (&k, &v) in &local_vals {
                scratch[k as usize] = v;
            }
            let val = eval_expr(&eq.rhs_expr, &scratch);
            if val.is_nan() {
                ok = false;
                break;
            }
            local_vals.insert(node_id, val);
            local_known.insert(node_id);
            computed += 1;
        }

        if ok && local_known.contains(&vid) {
            for (k, v) in local_vals {
                values[k as usize] = v;
                known.insert(k);
            }
            remaining = remaining.saturating_sub(computed);
        }
    }
}

fn eval_inequality_op(lhs: f64, rhs: f64, op: &str) -> bool {
    match op {
        "<=" => lhs <= rhs,
        "<" => lhs < rhs,
        ">=" => lhs >= rhs,
        ">" => lhs > rhs,
        "==" => lhs == rhs,
        "!=" => lhs != rhs,
        _ => false,
    }
}

/// Evaluate O(1) declared Variable domain constraints for variables in `scope_ids`.
fn evaluate_domain_constraints(
    model: &ModelIR,
    scope_ids: &[u32],
    values: &[f64],
    known: &HashSet<u32>,
) -> Vec<ConstraintResult> {
    let mut checks = Vec::new();
    for &vid in scope_ids {
        if !known.contains(&vid) {
            continue;
        }
        let var = model.var(vid);
        let x = values[vid as usize];
        if !x.is_finite() {
            continue;
        }
        if var.positive {
            checks.push(ConstraintResult {
                equation: format!("domain.{}.positive", var.name),
                variable: var.name.clone(),
                satisfied: Some(x > 0.0),
                missing: Vec::new(),
            });
        } else if var.negative {
            checks.push(ConstraintResult {
                equation: format!("domain.{}.negative", var.name),
                variable: var.name.clone(),
                satisfied: Some(x < 0.0),
                missing: Vec::new(),
            });
        } else if var.nonnegative {
            checks.push(ConstraintResult {
                equation: format!("domain.{}.nonnegative", var.name),
                variable: var.name.clone(),
                satisfied: Some(x >= 0.0),
                missing: Vec::new(),
            });
        } else if var.nonpositive {
            checks.push(ConstraintResult {
                equation: format!("domain.{}.nonpositive", var.name),
                variable: var.name.clone(),
                satisfied: Some(x <= 0.0),
                missing: Vec::new(),
            });
        }
        if let Some([lo, hi]) = var.value_range {
            if lo.is_finite() {
                checks.push(ConstraintResult {
                    equation: format!("domain.{}.min", var.name),
                    variable: var.name.clone(),
                    satisfied: Some(x >= lo),
                    missing: Vec::new(),
                });
            }
            if hi.is_finite() {
                checks.push(ConstraintResult {
                    equation: format!("domain.{}.max", var.name),
                    variable: var.name.clone(),
                    satisfied: Some(x <= hi),
                    missing: Vec::new(),
                });
            }
        }
        if var.integer {
            let is_int = (x - x.round()).abs() <= 1e-12 * x.abs().max(1.0);
            checks.push(ConstraintResult {
                equation: format!("domain.{}.integer", var.name),
                variable: var.name.clone(),
                satisfied: Some(is_int),
                missing: Vec::new(),
            });
        } else if var.noninteger {
            let is_int = (x - x.round()).abs() <= 1e-12 * x.abs().max(1.0);
            checks.push(ConstraintResult {
                equation: format!("domain.{}.noninteger", var.name),
                variable: var.name.clone(),
                satisfied: Some(!is_int),
                missing: Vec::new(),
            });
        }
    }
    checks
}

/// Full numeric resolution of `target_name` with optional preset, overrides, and variants.
pub fn resolve(
    model: &ModelIR,
    target_name: &str,
    assignments: &HashMap<String, f64>,
    variants: &HashMap<String, String>,
    preset_id: Option<&str>,
) -> Result<ResolveResult, ResolveError> {
    let target_id = model
        .var_id(target_name)
        .ok_or_else(|| ResolveError::UnknownVariable {
            name: target_name.to_string(),
        })?;

    let mut merged_assignments: HashMap<String, f64> = HashMap::new();
    let mut merged_variants: HashMap<String, String> = HashMap::new();
    if let Some(pid) = preset_id {
        let p = model
            .preset(pid)
            .ok_or_else(|| ResolveError::UnknownPreset {
                name: pid.to_string(),
            })?;
        for (k, &v) in &p.assignments {
            merged_assignments.insert(k.clone(), v);
        }
        for (k, v) in &p.variants {
            merged_variants.insert(k.clone(), v.clone());
        }
    }
    for (k, &v) in assignments {
        merged_assignments.insert(k.clone(), v);
    }
    for (k, v) in variants {
        merged_variants.insert(k.clone(), v.clone());
    }

    validate_variant_selectors(model, &merged_variants)?;

    let mut assigned_ids = HashSet::with_capacity(merged_assignments.len());
    let mut values = vec![f64::NAN; model.variables.len()];
    let mut known = HashSet::with_capacity(merged_assignments.len() + 32);

    for v in &model.variables {
        if v.is_constant {
            if let Some(cv) = v.constant_value {
                values[v.id as usize] = cv;
                known.insert(v.id);
            }
        }
    }
    for (k, &val) in &merged_assignments {
        let vid = model
            .var_id(k)
            .ok_or_else(|| ResolveError::UnknownVariable { name: k.clone() })?;
        assigned_ids.insert(vid);
        values[vid as usize] = val;
        known.insert(vid);
    }

    let cone = resolution_cone(model, target_id, &assigned_ids, &merged_variants)?;
    let order = topo_order_restricted(model, &cone, &merged_variants, &assigned_ids)?;

    let mut trace = Vec::new();
    let mut trace_eq_ids = Vec::new();
    let mut missing_ids = BTreeSet::new();

    for vid in order {
        if known.contains(&vid) {
            continue;
        }
        let Some(eq) = select_equation(model, vid, &merged_variants)? else {
            missing_ids.insert(vid);
            continue;
        };
        if eq.eval_mode != "scalar" {
            missing_ids.insert(vid);
            continue;
        }
        let deps = eq.value_dep_ids();
        let mut has_missing = false;
        for d in deps {
            if !known.contains(&d) {
                missing_ids.insert(d);
                has_missing = true;
            }
        }
        if has_missing {
            continue;
        }
        let val = eval_expr(&eq.rhs_expr, &values);
        values[vid as usize] = val;
        known.insert(vid);
        trace_eq_ids.push(eq.id);
        trace.push(TraceStep {
            variable: model.var(vid).name.clone(),
            equation: eq.name.clone(),
            role: eq.role.clone(),
            variant: eq.variant.clone(),
            value: val,
        });
    }

    let mut missing: Vec<String> = missing_ids
        .iter()
        .map(|&id| model.var(id).name.clone())
        .collect();
    missing.sort();

    // Constraint evaluation scope: cone variables excluding missing
    let scope_ids: Vec<u32> = cone
        .iter()
        .copied()
        .filter(|id| !missing_ids.contains(id))
        .collect();

    // Evaluate inequality/CONSTRAINT equations touching scope_ids
    let mut seen_constraints = HashSet::new();
    let mut constraints = Vec::new();
    for &vid in &scope_ids {
        for &eid in &model.constraint_eqs[vid as usize] {
            if !seen_constraints.insert(eid) {
                continue;
            }
            let eq = model.eq(eid);
            let mut ext_vals = values.clone();
            let mut ext_known = known.clone();
            extend_values_for_vars(
                model,
                &eq.all_var_ids,
                &mut ext_vals,
                &mut ext_known,
                &merged_variants,
            );
            let missing_rel: Vec<String> = eq
                .all_var_ids
                .iter()
                .copied()
                .filter(|id| !ext_known.contains(id))
                .map(|id| model.var(id).name.clone())
                .collect();
            let satisfied = if !missing_rel.is_empty() || eq.eval_mode != "scalar" {
                None
            } else {
                let lv = eval_expr(&eq.lhs_expr, &ext_vals);
                let rv = eval_expr(&eq.rhs_expr, &ext_vals);
                if lv.is_nan() || rv.is_nan() {
                    Some(false)
                } else if let Some(op) = eq.op.as_deref() {
                    Some(eval_inequality_op(lv, rv, op))
                } else {
                    Some((lv - rv).abs() <= 1e-9 * lv.abs().max(rv.abs()).max(1.0))
                }
            };
            let var_name = eq
                .lhs_var_id
                .map(|id| model.var(id).name.clone())
                .unwrap_or_else(|| model.var(vid).name.clone());
            constraints.push(ConstraintResult {
                equation: eq.name.clone(),
                variable: var_name,
                satisfied,
                missing: missing_rel,
            });
        }
    }

    // Domain constraints (O(1))
    constraints.extend(evaluate_domain_constraints(
        model,
        &scope_ids,
        &values,
        &known,
    ));

    // Approximation validity predicates for trace steps
    let mut seen_approx = HashSet::new();
    let mut approximation_validity = Vec::new();
    for &eid in &trace_eq_ids {
        if !seen_approx.insert(eid) {
            continue;
        }
        let eq = model.eq(eid);
        let Some(ref vcond) = eq.validity_cond else {
            continue;
        };
        let mut needed = Vec::new();
        vcond.collect_var_ids(&mut needed);
        needed.sort_unstable();
        needed.dedup();

        let mut ext_vals = values.clone();
        let mut ext_known = known.clone();
        extend_values_for_vars(model, &needed, &mut ext_vals, &mut ext_known, &merged_variants);

        let missing_rel: Vec<String> = needed
            .iter()
            .copied()
            .filter(|id| !ext_known.contains(id))
            .map(|id| model.var(id).name.clone())
            .collect();
        let satisfied = if !missing_rel.is_empty() || vcond.is_opaque_or_non_scalar() {
            None
        } else {
            Some(eval_cond(vcond, &ext_vals))
        };
        let var_name = eq
            .lhs_var_id
            .map(|id| model.var(id).name.clone())
            .unwrap_or_default();
        approximation_validity.push(ApproxValidityResult {
            equation: eq.name.clone(),
            variable: var_name,
            satisfied,
            missing: missing_rel,
        });
    }

    let mut violated_constraints: Vec<String> = constraints
        .iter()
        .filter(|c| c.satisfied == Some(false))
        .map(|c| c.equation.clone())
        .collect();
    violated_constraints.sort();

    let mut violated_approximation_validity: Vec<String> = approximation_validity
        .iter()
        .filter(|a| a.satisfied == Some(false))
        .map(|a| a.equation.clone())
        .collect();
    violated_approximation_validity.sort();

    let mut out_values = BTreeMap::new();
    for &vid in &cone {
        if known.contains(&vid) {
            out_values.insert(model.var(vid).name.clone(), values[vid as usize]);
        }
    }
    for (k, &v) in &merged_assignments {
        out_values.insert(k.clone(), v);
    }

    let target_val = if known.contains(&target_id) {
        Some(values[target_id as usize])
    } else {
        None
    };

    Ok(ResolveResult {
        target: target_name.to_string(),
        unit: model.var(target_id).units.clone(),
        value: target_val,
        trace,
        values: out_values,
        missing,
        constraints,
        approximation_validity,
        violated_constraints,
        violated_approximation_validity,
    })
}

/// Export the causal DAG cone feeding `target_name` with depths, edges, and live values.
pub fn causal_cone(
    model: &ModelIR,
    target_name: &str,
    assignments: &HashMap<String, f64>,
    variants: &HashMap<String, String>,
) -> Result<CausalConeExport, ResolveError> {
    let target_id = model
        .var_id(target_name)
        .ok_or_else(|| ResolveError::UnknownVariable {
            name: target_name.to_string(),
        })?;
    validate_variant_selectors(model, variants)?;

    let mut assigned_ids = HashSet::new();
    for k in assignments.keys() {
        if let Some(vid) = model.var_id(k) {
            assigned_ids.insert(vid);
        }
    }

    // Also run resolve to attach live numeric values where available
    let resolved = resolve(model, target_name, assignments, variants, None).ok();
    let res_values = resolved.as_ref().map(|r| &r.values);
    let missing = resolved.as_ref().map(|r| r.missing.clone()).unwrap_or_default();

    // BFS from target_id upstream through selected equations (stopping at assigned boundaries)
    let mut depth_map: HashMap<u32, usize> = HashMap::new();
    let mut queue = std::collections::VecDeque::new();
    depth_map.insert(target_id, 0);
    queue.push_back(target_id);

    let mut eq_for_node: HashMap<u32, String> = HashMap::new();
    let mut edges = Vec::new();
    let mut edge_seen = HashSet::new();

    while let Some(vid) = queue.pop_front() {
        let d = depth_map[&vid];
        if assigned_ids.contains(&vid) || model.var(vid).is_constant {
            continue;
        }
        if let Ok(Some(eq)) = select_equation(model, vid, variants) {
            eq_for_node.insert(vid, eq.name.clone());
            for dep_id in eq.value_dep_ids() {
                let from_name = model.var(dep_id).name.clone();
                let to_name = model.var(vid).name.clone();
                if edge_seen.insert((dep_id, vid)) {
                    edges.push(CausalConeEdge {
                        from: from_name,
                        to: to_name,
                        equation: eq.name.clone(),
                    });
                }
                if !depth_map.contains_key(&dep_id) {
                    depth_map.insert(dep_id, d + 1);
                    queue.push_back(dep_id);
                }
            }
        }
    }

    let mut nodes: Vec<CausalConeNode> = depth_map
        .into_iter()
        .map(|(vid, depth)| {
            let v = model.var(vid);
            let value = res_values
                .and_then(|m| m.get(&v.name).copied())
                .or_else(|| if v.is_constant { v.constant_value } else { None });
            CausalConeNode {
                id: vid,
                name: v.name.clone(),
                symbol: v.symbol.clone(),
                scope: v.scope.clone(),
                units: v.units.clone(),
                kind: v.kind.clone(),
                assigned: assigned_ids.contains(&vid),
                value,
                equation: eq_for_node.get(&vid).cloned(),
                depth,
            }
        })
        .collect();
    nodes.sort_by(|a, b| a.depth.cmp(&b.depth).then_with(|| a.name.cmp(&b.name)));

    Ok(CausalConeExport {
        target: target_name.to_string(),
        nodes,
        edges,
        missing,
    })
}

/// Fast 1D parameter sweep over `sweep_var` in `[min, max]` with `steps` points.
pub fn sweep_1d(
    model: &ModelIR,
    target_name: &str,
    sweep_var: &str,
    min_val: f64,
    max_val: f64,
    steps: u32,
    assignments: &HashMap<String, f64>,
    variants: &HashMap<String, String>,
) -> Result<SweepResult, ResolveError> {
    let target_id = model
        .var_id(target_name)
        .ok_or_else(|| ResolveError::UnknownVariable {
            name: target_name.to_string(),
        })?;
    let sweep_id = model
        .var_id(sweep_var)
        .ok_or_else(|| ResolveError::UnknownVariable {
            name: sweep_var.to_string(),
        })?;

    let n_steps = steps.max(2);
    let mut base = assignments.clone();
    base.entry(sweep_var.to_string()).or_insert(min_val);

    let cone = compile_cone(model, target_name, &base, variants)?;
    let mut buf = vec![0.0; model.variables.len()];
    let mut points = Vec::with_capacity(n_steps as usize);

    for i in 0..n_steps {
        let t = (i as f64) / ((n_steps - 1) as f64);
        let x = min_val + t * (max_val - min_val);
        let y = cone.eval_into(model, &[(sweep_id, x)], &mut buf);
        points.push(SweepPoint {
            x,
            y: if y.is_finite() { Some(y) } else { None },
        });
    }

    Ok(SweepResult {
        target: target_name.to_string(),
        target_unit: model.var(target_id).units.clone(),
        sweep_var: sweep_var.to_string(),
        sweep_unit: model.var(sweep_id).units.clone(),
        points,
    })
}

#[allow(dead_code)]
fn _cmp_op_unused_guard(_c: CmpOp, _cond: &CondIR) {}
