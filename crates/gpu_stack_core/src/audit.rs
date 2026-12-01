//! Graph integrity audit: cycle detection, Kahn topological sort, orphan check,
//! root-debt ranking, scope-tier reporting, and `graph-catalog.json` export.

use crate::ir::{CountsIR, ModelIR, PresetIR, ReferenceIR};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ScopeSummary {
    pub scope: String,
    pub tier: String,
    pub description: String,
    pub var_count: usize,
    pub eq_count: usize,
    pub incoming_scopes: Vec<String>,
    pub outgoing_scopes: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct AuditReport {
    pub systems: usize,
    pub variables: usize,
    pub constants: usize,
    pub equations: usize,
    pub root_inputs: usize,
    pub leaves: usize,
    pub cycles: Vec<Vec<String>>,
    pub topological_order_length: usize,
    pub orphan_value_equations: Vec<String>,
    pub hard_failures: usize,
    pub scopes: Vec<ScopeSummary>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RootDebtEntry {
    pub name: String,
    pub symbol: String,
    pub units: String,
    pub scope: String,
    pub dependents: usize,
}

/// Find value-dependency cycles via iterative Tarjan / Kahn + DFS cycle extraction.
pub fn find_cycles(model: &ModelIR) -> Vec<Vec<String>> {
    let n = model.variables.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for eq in &model.equations {
        if eq.role == "CONSTRAINT" {
            continue;
        }
        let Some(lhs) = eq.lhs_var_id else {
            continue;
        };
        for &rhs in &eq.rhs_var_ids {
            if rhs != lhs {
                adj[lhs as usize].push(rhs);
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }

    // Tarjan SCC
    let mut index = 0u32;
    let mut indices: Vec<Option<u32>> = vec![None; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut cycles = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn strongconnect(
        v: usize,
        adj: &[Vec<u32>],
        model: &ModelIR,
        index: &mut u32,
        indices: &mut [Option<u32>],
        lowlink: &mut [u32],
        on_stack: &mut [bool],
        stack: &mut Vec<usize>,
        cycles: &mut Vec<Vec<String>>,
    ) {
        indices[v] = Some(*index);
        lowlink[v] = *index;
        *index += 1;
        stack.push(v);
        on_stack[v] = true;

        for &w_u32 in &adj[v] {
            let w = w_u32 as usize;
            if indices[w].is_none() {
                strongconnect(w, adj, model, index, indices, lowlink, on_stack, stack, cycles);
                lowlink[v] = lowlink[v].min(lowlink[w]);
            } else if on_stack[w] {
                lowlink[v] = lowlink[v].min(indices[w].unwrap());
            }
        }

        if lowlink[v] == indices[v].unwrap() {
            let mut scc = Vec::new();
            loop {
                let w = stack.pop().unwrap();
                on_stack[w] = false;
                scc.push(w);
                if w == v {
                    break;
                }
            }
            if scc.len() > 1 {
                let mut names: Vec<String> =
                    scc.into_iter().map(|id| model.variables[id].name.clone()).collect();
                names.sort();
                cycles.push(names);
            }
        }
    }

    for v in 0..n {
        if indices[v].is_none() {
            strongconnect(
                v,
                &adj,
                model,
                &mut index,
                &mut indices,
                &mut lowlink,
                &mut on_stack,
                &mut stack,
                &mut cycles,
            );
        }
    }
    cycles
}

/// Topological sort of all variables (dependencies before dependents).
pub fn topological_sort(model: &ModelIR) -> Result<Vec<u32>, String> {
    let n = model.variables.len();
    let mut deps: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut rev: Vec<Vec<u32>> = vec![Vec::new(); n];

    for eq in &model.equations {
        if eq.role == "CONSTRAINT" {
            continue;
        }
        let Some(lhs) = eq.lhs_var_id else {
            continue;
        };
        for &rhs in &eq.rhs_var_ids {
            if rhs != lhs && deps[lhs as usize].insert(rhs) {
                rev[rhs as usize].push(lhs);
            }
        }
    }

    let mut in_deg: Vec<usize> = deps.iter().map(|s| s.len()).collect();
    let mut ready: VecDeque<u32> = (0..n as u32).filter(|&i| in_deg[i as usize] == 0).collect();
    let mut order = Vec::with_capacity(n);

    while let Some(v) = ready.pop_front() {
        order.push(v);
        for &dep in &rev[v as usize] {
            in_deg[dep as usize] -= 1;
            if in_deg[dep as usize] == 0 {
                ready.push_back(dep);
            }
        }
    }

    if order.len() != n {
        return Err(format!(
            "cycle detected in equation graph: sorted {} of {} variables",
            order.len(),
            n
        ));
    }
    Ok(order)
}

/// Count transitive dependents for each root input variable (root-debt ranking).
pub fn root_debt(model: &ModelIR, limit: Option<usize>, scope_filter: Option<&str>) -> Vec<RootDebtEntry> {
    let n = model.variables.len();
    let mut direct_dependents: Vec<Vec<u32>> = vec![Vec::new(); n];
    for eq in &model.equations {
        if eq.role == "CONSTRAINT" {
            continue;
        }
        let Some(lhs) = eq.lhs_var_id else {
            continue;
        };
        for &rhs in &eq.rhs_var_ids {
            if rhs != lhs {
                direct_dependents[rhs as usize].push(lhs);
            }
        }
    }
    for list in &mut direct_dependents {
        list.sort_unstable();
        list.dedup();
    }

    let mut entries = Vec::new();
    for v in &model.variables {
        if v.is_constant || !model.defining_eqs[v.id as usize].is_empty() {
            continue;
        }
        if let Some(sc) = scope_filter {
            if v.scope != sc {
                continue;
            }
        }
        // BFS downstream
        let mut seen = HashSet::new();
        let mut q = VecDeque::new();
        q.push_back(v.id);
        seen.insert(v.id);
        while let Some(cur) = q.pop_front() {
            for &nxt in &direct_dependents[cur as usize] {
                if seen.insert(nxt) {
                    q.push_back(nxt);
                }
            }
        }
        entries.push(RootDebtEntry {
            name: v.name.clone(),
            symbol: v.symbol.clone(),
            units: v.units.clone(),
            scope: v.scope.clone(),
            dependents: seen.len().saturating_sub(1),
        });
    }

    entries.sort_by(|a, b| b.dependents.cmp(&a.dependents).then_with(|| a.name.cmp(&b.name)));
    if let Some(lim) = limit {
        entries.truncate(lim);
    }
    entries
}

/// Run full structural audit on the model.
pub fn audit(model: &ModelIR) -> AuditReport {
    let cycles = find_cycles(model);
    let topo_len = topological_sort(model).map(|v| v.len()).unwrap_or(0);
    let orphan_value_equations: Vec<String> = model
        .equations
        .iter()
        .filter(|e| e.role != "CONSTRAINT" && e.lhs_var_id.is_none())
        .map(|e| e.name.clone())
        .collect();

    let root_inputs = model
        .variables
        .iter()
        .filter(|v| !v.is_constant && model.defining_eqs[v.id as usize].is_empty())
        .count();
    let leaves = model
        .variables
        .iter()
        .filter(|v| model.used_in_eqs[v.id as usize].is_empty())
        .count();
    let constants = model.variables.iter().filter(|v| v.is_constant).count();

    // Cross-scope edges
    let mut incoming: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut outgoing: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for s in &model.systems {
        incoming.insert(s.scope.clone(), BTreeSet::new());
        outgoing.insert(s.scope.clone(), BTreeSet::new());
    }
    for eq in &model.equations {
        if eq.role == "CONSTRAINT" {
            continue;
        }
        let Some(lhs) = eq.lhs_var_id else {
            continue;
        };
        let to_scope = &model.var(lhs).scope;
        for &rhs in &eq.rhs_var_ids {
            if rhs == lhs {
                continue;
            }
            let from_scope = &model.var(rhs).scope;
            if from_scope != to_scope && from_scope != "physics" {
                if let Some(set) = incoming.get_mut(to_scope) {
                    set.insert(from_scope.clone());
                }
                if let Some(set) = outgoing.get_mut(from_scope) {
                    set.insert(to_scope.clone());
                }
            }
        }
    }

    let scopes = model
        .systems
        .iter()
        .map(|s| ScopeSummary {
            scope: s.scope.clone(),
            tier: s.tier.clone(),
            description: s.description.clone(),
            var_count: s.var_ids.len(),
            eq_count: s.eq_ids.len(),
            incoming_scopes: incoming
                .get(&s.scope)
                .map(|set| set.iter().cloned().collect())
                .unwrap_or_default(),
            outgoing_scopes: outgoing
                .get(&s.scope)
                .map(|set| set.iter().cloned().collect())
                .unwrap_or_default(),
        })
        .collect();

    let hard_failures = cycles.len()
        + orphan_value_equations.len()
        + usize::from(topo_len != model.variables.len());

    AuditReport {
        systems: model.systems.len(),
        variables: model.variables.len(),
        constants,
        equations: model.equations.len(),
        root_inputs,
        leaves,
        cycles,
        topological_order_length: topo_len,
        orphan_value_equations,
        hard_failures,
        scopes,
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CatalogVar {
    pub id: u32,
    pub name: String,
    pub symbol: String,
    pub units: String,
    pub scope: String,
    pub kind: String,
    pub description: String,
    pub is_constant: bool,
    pub constant_value: Option<f64>,
    pub default_variant: Option<String>,
    pub value_range: Option<[f64; 2]>,
    pub defined_by: Vec<String>,
    pub used_in: Vec<String>,
    pub references: Vec<ReferenceIR>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CatalogEq {
    pub id: u32,
    pub name: String,
    pub scope: String,
    pub kind: String,
    pub role: String,
    pub variant: Option<String>,
    pub eval_mode: String,
    pub lhs: String,
    pub rhs: String,
    pub latex: String,
    pub description: String,
    pub lhs_var: Option<String>,
    pub rhs_vars: Vec<String>,
    pub references: Vec<ReferenceIR>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CatalogEdge {
    pub from: String,
    pub to: String,
    pub equation: String,
    pub role: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CatalogExport {
    pub schema: String,
    pub counts: CountsIR,
    pub scopes: Vec<ScopeSummary>,
    pub variables: Vec<CatalogVar>,
    pub equations: Vec<CatalogEq>,
    pub presets: Vec<PresetIR>,
    pub edges: Vec<CatalogEdge>,
}

/// Build the `site/public/data/graph-catalog.json` / WASM `catalog_json()` payload.
pub fn export_catalog(model: &ModelIR) -> CatalogExport {
    let report = audit(model);

    let variables: Vec<CatalogVar> = model
        .variables
        .iter()
        .map(|v| CatalogVar {
            id: v.id,
            name: v.name.clone(),
            symbol: v.symbol.clone(),
            units: v.units.clone(),
            scope: v.scope.clone(),
            kind: v.kind.clone(),
            description: v.description.clone(),
            is_constant: v.is_constant,
            constant_value: v.constant_value,
            default_variant: v.default_variant.clone(),
            value_range: v.value_range,
            defined_by: model.defining_eqs[v.id as usize]
                .iter()
                .map(|&eid| model.eq(eid).name.clone())
                .collect(),
            used_in: model.used_in_eqs[v.id as usize]
                .iter()
                .map(|&eid| model.eq(eid).name.clone())
                .collect(),
            references: v.references.clone(),
        })
        .collect();

    let equations: Vec<CatalogEq> = model
        .equations
        .iter()
        .map(|e| CatalogEq {
            id: e.id,
            name: e.name.clone(),
            scope: e.scope.clone(),
            kind: e.kind.clone(),
            role: e.role.clone(),
            variant: e.variant.clone(),
            eval_mode: e.eval_mode.clone(),
            lhs: e.lhs_str.clone(),
            rhs: e.rhs_str.clone(),
            latex: e.latex.clone(),
            description: e.description.clone(),
            lhs_var: e.lhs_var_id.map(|id| model.var(id).name.clone()),
            rhs_vars: e
                .rhs_var_ids
                .iter()
                .map(|&id| model.var(id).name.clone())
                .collect(),
            references: e.references.clone(),
        })
        .collect();

    let mut edges = Vec::new();
    for eq in &model.equations {
        if eq.role == "CONSTRAINT" {
            continue;
        }
        let Some(lhs_id) = eq.lhs_var_id else {
            continue;
        };
        let to = model.var(lhs_id).name.clone();
        for &rhs_id in &eq.rhs_var_ids {
            if rhs_id != lhs_id {
                edges.push(CatalogEdge {
                    from: model.var(rhs_id).name.clone(),
                    to: to.clone(),
                    equation: eq.name.clone(),
                    role: eq.role.clone(),
                });
            }
        }
    }

    CatalogExport {
        schema: "gpu-stack.graph-catalog.v1".to_string(),
        counts: model.counts.clone(),
        scopes: report.scopes,
        variables,
        equations,
        presets: model.presets.clone(),
        edges,
    }
}
