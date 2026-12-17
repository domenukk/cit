//! JIT Subsystem Module Export
//!
//! Manages execution tier transitions from Tier 0 (Interpreter) to Tier 1/2 (native).

pub mod backend;
pub mod compile_stack;
pub mod constant_blinding;
pub use cit::cost_duel;
pub mod deopt;
pub mod exec_budget;
pub mod hotness;
pub mod ic_guards;
pub mod ir;
pub mod ir_lower;
#[cfg(feature = "lua-mutator")]
pub mod mutator_jit;
pub mod opt;
pub mod proof_cache;
pub mod range_analysis;
#[cfg(not(target_family = "wasm"))]
pub mod simd_opt;
pub mod slh;
pub mod tiering;
pub mod value;
pub mod verifier;

pub use compile_stack::{with_compile_stack, COMPILE_STACK_BYTES, COMPILE_STACK_RED_ZONE_BYTES};
pub use cost_duel::{CostDuel, CostDuels, DuelArm, DuelDecision};
