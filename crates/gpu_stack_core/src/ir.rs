//! Canonical graph IR data model shared by Rust native, PyO3, WASM, and pure-Python fallback.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

pub const EMBEDDED_GRAPH_IR_JSON: &str = include_str!("../../../gpu_stack/data/graph_ir.json");

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ReferenceIR {
    pub citation: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub year: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doi: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct SystemIR {
    pub name: String,
    pub scope: String,
    #[serde(default = "default_tier")]
    pub tier: String,
    pub description: String,
    pub var_ids: Vec<u32>,
    pub eq_ids: Vec<u32>,
}

fn default_tier() -> String {
    "core".to_string()
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct VarIR {
    pub id: u32,
    pub name: String,
    pub symbol: String,
    pub units: String,
    #[serde(default)]
    pub sp_units: Option<String>,
    pub description: String,
    pub scope: String,
    pub kind: String,
    #[serde(default)]
    pub is_constant: bool,
    #[serde(default)]
    pub constant_value: Option<f64>,
    #[serde(default)]
    pub constant_source: Option<String>,
    #[serde(default)]
    pub positive: bool,
    #[serde(default)]
    pub nonnegative: bool,
    #[serde(default)]
    pub negative: bool,
    #[serde(default)]
    pub nonpositive: bool,
    #[serde(default)]
    pub integer: bool,
    #[serde(default)]
    pub noninteger: bool,
    #[serde(default)]
    pub binary: bool,
    #[serde(default)]
    pub value_range: Option<[f64; 2]>,
    #[serde(default)]
    pub default_variant: Option<String>,
    #[serde(default)]
    pub references: Vec<ReferenceIR>,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum UnaryFn {
    Exp,
    Ln,
    Sqrt,
    Floor,
    Ceil,
    Abs,
    Erf,
    Sign,
    Cos,
    Sin,
    Neg,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ExprIR {
    Int { v: i64 },
    Rat { p: i64, q: i64 },
    Float { v: f64 },
    Pi,
    Inf,
    Var { id: u32 },
    Add { args: Vec<ExprIR> },
    Mul { args: Vec<ExprIR> },
    Pow { base: Box<ExprIR>, exp: Box<ExprIR> },
    Unary { fn_name: UnaryFn, arg: Box<ExprIR> },
    Min { args: Vec<ExprIR> },
    Max { args: Vec<ExprIR> },
    Piecewise { branches: Vec<(ExprIR, CondIR)> },
    Opaque { fn_name: String, args: Vec<ExprIR> },
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum CondIR {
    True,
    False,
    Cmp {
        cmp: CmpOp,
        lhs: Box<ExprIR>,
        rhs: Box<ExprIR>,
    },
    And { args: Vec<CondIR> },
    Or { args: Vec<CondIR> },
    Not { arg: Box<CondIR> },
}

impl ExprIR {
    /// Collect all referenced variable IDs in this expression (unsorted, may have duplicates).
    pub fn collect_var_ids(&self, out: &mut Vec<u32>) {
        match self {
            ExprIR::Var { id } => out.push(*id),
            ExprIR::Add { args }
            | ExprIR::Mul { args }
            | ExprIR::Min { args }
            | ExprIR::Max { args }
            | ExprIR::Opaque { args, .. } => {
                for a in args {
                    a.collect_var_ids(out);
                }
            }
            ExprIR::Pow { base, exp } => {
                base.collect_var_ids(out);
                exp.collect_var_ids(out);
            }
            ExprIR::Unary { arg, .. } => arg.collect_var_ids(out),
            ExprIR::Piecewise { branches } => {
                for (expr, cond) in branches {
                    expr.collect_var_ids(out);
                    cond.collect_var_ids(out);
                }
            }
            ExprIR::Int { .. }
            | ExprIR::Rat { .. }
            | ExprIR::Float { .. }
            | ExprIR::Pi
            | ExprIR::Inf => {}
        }
    }

    pub fn is_opaque_or_non_scalar(&self) -> bool {
        match self {
            ExprIR::Opaque { .. } => true,
            ExprIR::Add { args }
            | ExprIR::Mul { args }
            | ExprIR::Min { args }
            | ExprIR::Max { args } => args.iter().any(|a| a.is_opaque_or_non_scalar()),
            ExprIR::Pow { base, exp } => {
                base.is_opaque_or_non_scalar() || exp.is_opaque_or_non_scalar()
            }
            ExprIR::Unary { arg, .. } => arg.is_opaque_or_non_scalar(),
            ExprIR::Piecewise { branches } => branches
                .iter()
                .any(|(e, c)| e.is_opaque_or_non_scalar() || c.is_opaque_or_non_scalar()),
            _ => false,
        }
    }
}

impl CondIR {
    pub fn collect_var_ids(&self, out: &mut Vec<u32>) {
        match self {
            CondIR::True | CondIR::False => {}
            CondIR::Cmp { lhs, rhs, .. } => {
                lhs.collect_var_ids(out);
                rhs.collect_var_ids(out);
            }
            CondIR::And { args } | CondIR::Or { args } => {
                for a in args {
                    a.collect_var_ids(out);
                }
            }
            CondIR::Not { arg } => arg.collect_var_ids(out),
        }
    }

    pub fn is_opaque_or_non_scalar(&self) -> bool {
        match self {
            CondIR::True | CondIR::False => false,
            CondIR::Cmp { lhs, rhs, .. } => {
                lhs.is_opaque_or_non_scalar() || rhs.is_opaque_or_non_scalar()
            }
            CondIR::And { args } | CondIR::Or { args } => {
                args.iter().any(|a| a.is_opaque_or_non_scalar())
            }
            CondIR::Not { arg } => arg.is_opaque_or_non_scalar(),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct EqIR {
    pub id: u32,
    pub name: String,
    pub scope: String,
    pub kind: String,
    pub role: String,
    #[serde(default)]
    pub variant: Option<String>,
    pub eval_mode: String,
    #[serde(default)]
    pub check_units: bool,
    pub description: String,
    pub lhs_str: String,
    pub rhs_str: String,
    pub latex: String,
    #[serde(default)]
    pub lhs_var_id: Option<u32>,
    #[serde(default)]
    pub lhs_var_ids: Vec<u32>,
    #[serde(default)]
    pub rhs_var_ids: Vec<u32>,
    #[serde(default)]
    pub all_var_ids: Vec<u32>,
    pub lhs_expr: ExprIR,
    pub rhs_expr: ExprIR,
    #[serde(default)]
    pub op: Option<String>,
    #[serde(default)]
    pub validity_cond: Option<CondIR>,
    #[serde(default)]
    pub mean_expr: Option<ExprIR>,
    #[serde(default)]
    pub variance_expr: Option<ExprIR>,
    #[serde(default)]
    pub references: Vec<ReferenceIR>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

impl EqIR {
    /// Variables needed to evaluate the value side of the equation (excludes approximation validity).
    pub fn value_dep_ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        self.rhs_expr.collect_var_ids(&mut ids);
        if let Some(lhs_id) = self.lhs_var_id {
            ids.retain(|&id| id != lhs_id);
        }
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct PresetIR {
    pub name: String,
    pub module: String,
    pub description: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub notes: Vec<String>,
    #[serde(default)]
    pub assignments: BTreeMap<String, f64>,
    #[serde(default)]
    pub variants: BTreeMap<String, String>,
    #[serde(default)]
    pub assignment_ids: BTreeMap<String, f64>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct CountsIR {
    pub variables: usize,
    pub constants: usize,
    pub equations: usize,
    pub scalar_equations: usize,
    pub non_scalar_equations: usize,
    pub inequalities: usize,
    pub approximations: usize,
    pub piecewise: usize,
    pub systems: usize,
    pub presets: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RawModelIR {
    pub schema: String,
    pub source_commit: String,
    pub counts: CountsIR,
    pub systems: Vec<SystemIR>,
    pub variables: Vec<VarIR>,
    pub equations: Vec<EqIR>,
    pub presets: Vec<PresetIR>,
    #[serde(default)]
    pub scenario_targets: BTreeMap<String, Vec<[String; 2]>>,
}

/// Indexed, ready-to-evaluate equation graph model.
#[derive(Clone, Debug)]
pub struct ModelIR {
    pub schema: String,
    pub source_commit: String,
    pub counts: CountsIR,
    pub systems: Vec<SystemIR>,
    pub variables: Vec<VarIR>,
    pub equations: Vec<EqIR>,
    pub presets: Vec<PresetIR>,
    pub scenario_targets: BTreeMap<String, Vec<[String; 2]>>,

    // Fast O(1) lookup indices
    pub var_by_name: HashMap<String, u32>,
    pub var_by_symbol: HashMap<String, u32>,
    pub eq_by_name: HashMap<String, u32>,
    pub preset_by_name: HashMap<String, usize>,
    pub sys_by_scope: HashMap<String, usize>,

    /// Per-variable list of defining equation IDs (role != CONSTRAINT, lhs_var_id == Some(v)).
    pub defining_eqs: Vec<Vec<u32>>,
    /// Per-variable list of constraint equation IDs touching the variable (LHS or RHS).
    pub constraint_eqs: Vec<Vec<u32>>,
    /// Per-variable list of equations where the variable appears on the RHS.
    pub used_in_eqs: Vec<Vec<u32>>,
}

impl ModelIR {
    pub fn from_raw(raw: RawModelIR) -> Self {
        let n_vars = raw.variables.len();
        let mut var_by_name = HashMap::with_capacity(n_vars);
        let mut var_by_symbol = HashMap::with_capacity(n_vars);
        for v in &raw.variables {
            var_by_name.insert(v.name.clone(), v.id);
            var_by_symbol.insert(v.symbol.clone(), v.id);
        }

        let mut eq_by_name = HashMap::with_capacity(raw.equations.len());
        let mut defining_eqs = vec![Vec::new(); n_vars];
        let mut constraint_eqs = vec![Vec::new(); n_vars];
        let mut used_in_eqs = vec![Vec::new(); n_vars];

        for eq in &raw.equations {
            eq_by_name.insert(eq.name.clone(), eq.id);
            if eq.role == "CONSTRAINT" {
                for &vid in &eq.all_var_ids {
                    if let Some(slot) = constraint_eqs.get_mut(vid as usize) {
                        if !slot.contains(&eq.id) {
                            slot.push(eq.id);
                        }
                    }
                }
            } else if let Some(lhs_id) = eq.lhs_var_id {
                if let Some(slot) = defining_eqs.get_mut(lhs_id as usize) {
                    slot.push(eq.id);
                }
            }
            for &vid in &eq.rhs_var_ids {
                if eq.lhs_var_id == Some(vid) && eq.role != "CONSTRAINT" {
                    continue;
                }
                if let Some(slot) = used_in_eqs.get_mut(vid as usize) {
                    if !slot.contains(&eq.id) {
                        slot.push(eq.id);
                    }
                }
            }
        }

        let mut preset_by_name = HashMap::with_capacity(raw.presets.len());
        for (i, p) in raw.presets.iter().enumerate() {
            preset_by_name.insert(p.name.clone(), i);
        }

        let mut sys_by_scope = HashMap::with_capacity(raw.systems.len());
        for (i, s) in raw.systems.iter().enumerate() {
            sys_by_scope.insert(s.scope.clone(), i);
        }

        ModelIR {
            schema: raw.schema,
            source_commit: raw.source_commit,
            counts: raw.counts,
            systems: raw.systems,
            variables: raw.variables,
            equations: raw.equations,
            presets: raw.presets,
            scenario_targets: raw.scenario_targets,
            var_by_name,
            var_by_symbol,
            eq_by_name,
            preset_by_name,
            sys_by_scope,
            defining_eqs,
            constraint_eqs,
            used_in_eqs,
        }
    }

    pub fn to_raw(&self) -> RawModelIR {
        RawModelIR {
            schema: self.schema.clone(),
            source_commit: self.source_commit.clone(),
            counts: self.counts.clone(),
            systems: self.systems.clone(),
            variables: self.variables.clone(),
            equations: self.equations.clone(),
            presets: self.presets.clone(),
            scenario_targets: self.scenario_targets.clone(),
        }
    }

    pub fn from_json_str(s: &str) -> Result<Self, serde_json::Error> {
        let raw: RawModelIR = serde_json::from_str(s)?;
        Ok(Self::from_raw(raw))
    }

    /// Global singleton parsed once from the embedded `gpu_stack/data/graph_ir.json`.
    pub fn embedded() -> &'static ModelIR {
        static MODEL: OnceLock<ModelIR> = OnceLock::new();
        MODEL.get_or_init(|| {
            ModelIR::from_json_str(EMBEDDED_GRAPH_IR_JSON)
                .expect("embedded gpu_stack/data/graph_ir.json must be valid ModelIR JSON")
        })
    }

    pub fn var_id(&self, name: &str) -> Option<u32> {
        self.var_by_name.get(name).copied()
    }

    pub fn var(&self, id: u32) -> &VarIR {
        &self.variables[id as usize]
    }

    pub fn eq(&self, id: u32) -> &EqIR {
        &self.equations[id as usize]
    }

    pub fn preset(&self, name: &str) -> Option<&PresetIR> {
        self.preset_by_name.get(name).map(|&i| &self.presets[i])
    }

    pub fn variant_keys(&self, var_id: u32) -> Vec<String> {
        let mut keys: Vec<String> = self.defining_eqs[var_id as usize]
            .iter()
            .filter_map(|&eid| {
                let eq = self.eq(eid);
                if eq.role == "VARIANT" {
                    eq.variant.clone()
                } else {
                    None
                }
            })
            .collect();
        keys.sort();
        keys.dedup();
        keys
    }
}
