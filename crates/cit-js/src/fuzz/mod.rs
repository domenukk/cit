//! AST & Grammar Structural Mutator, Multi-Target Executor, and Oracle Module.

pub mod ast_mutator;
pub mod executor;
pub mod fuzzil;
pub mod fuzzil_mutator;
pub mod oracle;

pub use ast_mutator::{
    ArrayCallbackKind, ArrayElement, AstMutator, BoundaryNumber, FuzzRng, JsArrowBody, JsAst,
    JsExpr, JsStmt, JsSwitchCase, LiteralValue, ObjectProperty, StringOp, TypedArrayKind,
};
pub use executor::{
    execute_all_targets, execute_interpreter, execute_native_tier, MultiTargetResult, TargetResult,
};
pub use fuzzil::{
    BloomFilterDeduplicator, Environment, FuzzILLifter, FuzzILOp, FuzzILProgram, FuzzType, Var,
};
pub use fuzzil_mutator::FuzzILMutator;
pub use oracle::{classify_outcome, DifferentialDivergenceKind, FuzzBug, FuzzOracle, FuzzOutcome};
