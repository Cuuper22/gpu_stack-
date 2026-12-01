//! `gpu_stack_core` — Pure-Rust equation-graph engine for `gpu_stack`.
//!
//! Consumes the canonical compiled `gpu_stack/data/graph_ir.json` identically across
//! native CLI, PyO3 Python bindings (`gpu_stack_py`), and browser WebAssembly (`gpu_stack_wasm`).

pub mod audit;
pub mod calculator;
pub mod eval;
pub mod ir;
pub mod monte_carlo;
pub mod parser;
pub mod resolver;
pub mod sobol;

pub use audit::{AuditReport, CatalogExport, RootDebtEntry};
pub use calculator::{CalculatorInputs, CalculatorOutput, PublishedRunCheck, PublishedRunsSummary};
pub use eval::{eval_cond, eval_expr, CompiledCone};
pub use ir::{
    CmpOp, CondIR, EqIR, ExprIR, ModelIR, PresetIR, ReferenceIR, SystemIR, UnaryFn, VarIR,
};
pub use monte_carlo::{Distribution, HistogramBin, MonteCarloResult, UncertainSpec};
pub use resolver::{
    ApproxValidityResult, CausalConeExport, ConstraintResult, ResolveError, ResolveResult,
    SweepPoint, SweepResult, TraceStep,
};
pub use sobol::{SobolResult, SobolRow};
