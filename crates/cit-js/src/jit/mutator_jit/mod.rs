//! JavaScript & Lua Mutator JIT (`cit_js::jit::mutator_jit`).

mod js_intrinsics;
pub mod lower;

pub use cit_lua::mutator_jit::*;
pub use lower::{compile_js_mutator, compile_js_mutator_uncached};
