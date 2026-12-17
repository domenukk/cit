//! FuzzIL-inspired Intermediate Representation, Scope & Type Tracker, Lifter, and Bloom Filter Deduplicator.
//!
//! Inspired by Google Fuzzili, this module implements a typed, variable-based IR
//! designed for structural mutation of JavaScript programs without producing early
//! ReferenceError or SyntaxError failures.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

/// Represents the inferrable JavaScript type of a FuzzIL variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FuzzType {
    Number,
    String,
    Boolean,
    Object,
    Array,
    TypedArray,
    Function,
    Constructor,
    BigInt,
    RegExp,
    Proxy,
    MapSet,
    Symbol,
    ArrayBuffer,
    DataView,
    Class,
    Unknown,
}

impl FuzzType {
    /// Returns true if `self` can be used as an object for property access.
    #[must_use]
    pub fn is_object_like(&self) -> bool {
        matches!(
            self,
            Self::Object
                | Self::Array
                | Self::TypedArray
                | Self::Function
                | Self::Constructor
                | Self::Proxy
                | Self::MapSet
                | Self::ArrayBuffer
                | Self::DataView
                | Self::Class
        )
    }

    /// Returns true if `self` can be called as a function.
    #[must_use]
    pub fn is_callable(&self) -> bool {
        matches!(self, Self::Function | Self::Constructor | Self::Class)
    }
}

/// Variable handle in FuzzIL representing a scope-valid value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Var(pub u32);

/// Property descriptor for `Object.defineProperty`.
#[derive(Debug, Clone, PartialEq)]
pub struct FuzzPropertyDescriptor {
    pub value: Option<Var>,
    pub writable: Option<bool>,
    pub enumerable: Option<bool>,
    pub configurable: Option<bool>,
    pub get: Option<Var>,
    pub set: Option<Var>,
}

/// FuzzIL Instructions.
#[derive(Debug, Clone, PartialEq)]
pub enum FuzzILOp {
    // --- Literals & Variable Definitions ---
    LoadInt { output: Var, val: i64 },
    LoadFloat { output: Var, val: f64 },
    LoadString { output: Var, val: String },
    LoadBoolean { output: Var, val: bool },
    LoadNull { output: Var },
    LoadUndefined { output: Var },
    LoadRegExp { output: Var, pattern: String, flags: String },
    LoadBigInt { output: Var, val: i128 },
    LoadSymbol { output: Var, description: String },

    // --- Aggregates & Collections ---
    CreateObject { output: Var, properties: Vec<(String, Var)> },
    CreateArray { output: Var, elements: Vec<Var> },
    CreateTypedArray { output: Var, kind: String, size_or_buf: Var },
    CreateArrayBuffer { output: Var, size: usize },
    CreateDataView { output: Var, buffer: Var, byte_offset: usize, byte_length: usize },
    CreateMap { output: Var, entries: Vec<(Var, Var)> },
    CreateSet { output: Var, elements: Vec<Var> },

    // --- Property & Element Access ---
    GetProperty { output: Var, object: Var, property: String },
    SetProperty { object: Var, property: String, value: Var },
    GetElement { output: Var, object: Var, index: Var },
    SetElement { object: Var, index: Var, value: Var },
    DefineProperty { object: Var, property: String, descriptor: FuzzPropertyDescriptor },

    // --- Functions & Calls ---
    BeginFunction { output: Var, params: Vec<Var> },
    EndFunction,
    Return { val: Option<Var> },
    CallFunction { output: Var, callee: Var, args: Vec<Var> },
    CallMethod { output: Var, object: Var, method: String, args: Vec<Var> },
    Construct { output: Var, constructor: Var, args: Vec<Var> },

    // --- Operators & Operations ---
    BinaryOperation { output: Var, op: String, lhs: Var, rhs: Var },
    UnaryOperation { output: Var, op: String, operand: Var },
    TernaryOperation { output: Var, cond: Var, true_val: Var, false_val: Var },

    // --- Control Flow & Anti-Hang Guard Blocks ---
    BeginIf { cond: Var },
    BeginElse,
    EndIf,

    BeginFor { loop_var: Var, start: i64, end: i64, step: i64 },
    EndFor,

    BeginForIn { item_var: Var, object: Var },
    EndForIn,

    BeginForOf { item_var: Var, iterable: Var },
    EndForOf,

    BeginWhile { cond: Var },
    EndWhile,

    BeginTry,
    BeginCatch { catch_var: Var },
    BeginFinally,
    EndTryCatch,

    // --- Advanced Spec Features ---
    CreateProxy { output: Var, target: Var, handler: Var },
    CreateClass { output: Var, name: String, extends: Option<Var>, private_fields: Vec<String> },
    ClassCallPrivate { output: Var, instance: Var, field_name: String },
    EvalScript { output: Var, code: String },
    Throw { val: Var },
}

/// Tracks scope-valid active variables and their inferred types.
#[derive(Debug, Clone, Default)]
pub struct Environment {
    vars_by_type: HashMap<FuzzType, Vec<Var>>,
    var_types: HashMap<Var, FuzzType>,
    all_vars: Vec<Var>,
    next_var_id: u32,
}

impl Environment {
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates a new variable of the given `FuzzType` in the environment.
    pub fn new_var(&mut self, ty: FuzzType) -> Var {
        let v = Var(self.next_var_id);
        self.next_var_id += 1;
        self.var_types.insert(v, ty);
        self.vars_by_type.entry(ty).or_default().push(v);
        self.all_vars.push(v);
        v
    }

    /// Returns all active variables in scope.
    #[must_use]
    pub fn all_vars(&self) -> &[Var] {
        &self.all_vars
    }

    /// Finds a random variable matching `ty` or an object-like variable if requested.
    #[must_use]
    pub fn find_var_of_type(&self, ty: FuzzType) -> Option<Var> {
        if let Some(list) = self.vars_by_type.get(&ty) {
            if !list.is_empty() {
                return Some(list[0]);
            }
        }
        if ty.is_object_like() {
            for (&v, &v_ty) in &self.var_types {
                if v_ty.is_object_like() {
                    return Some(v);
                }
            }
        }
        self.all_vars.first().copied()
    }

    /// Gets the inferred type of `v`.
    #[must_use]
    pub fn get_type(&self, v: Var) -> FuzzType {
        self.var_types.get(&v).copied().unwrap_or(FuzzType::Unknown)
    }
}

/// Represents a complete, structured FuzzIL Program.
#[derive(Debug, Clone, Default)]
pub struct FuzzILProgram {
    pub ops: Vec<FuzzILOp>,
    pub env: Environment,
}

impl FuzzILProgram {
    pub fn new() -> Self {
        Self::default()
    }

    /// Computes a 64-bit structural hash of the program for deduplication.
    #[must_use]
    pub fn structural_hash(&self) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.ops.len().hash(&mut hasher);
        for op in &self.ops {
            std::mem::discriminant(op).hash(&mut hasher);
        }
        hasher.finish()
    }
}

/// Lifter: Converts FuzzIL Programs into syntactically valid JavaScript code.
pub struct FuzzILLifter;

impl FuzzILLifter {
    /// Lifts a `FuzzILProgram` into JavaScript source code with anti-infinite loop guards.
    #[must_use]
    pub fn lift(program: &FuzzILProgram) -> String {
        let mut js = String::with_capacity(1024);
        let mut indent = 0;
        let mut loop_count_idx = 0;

        for op in &program.ops {
            Self::lift_op(op, &mut js, &mut indent, &mut loop_count_idx);
        }

        js
    }

    fn lift_op(op: &FuzzILOp, js: &mut String, indent: &mut usize, loop_count_idx: &mut usize) {
        let pad = "  ".repeat(*indent);
        if Self::lift_literal_op(op, &pad, js)
            || Self::lift_container_op(op, &pad, js)
            || Self::lift_property_op(op, &pad, js)
            || Self::lift_call_or_arith_op(op, &pad, js, indent)
            || Self::lift_control_flow_op(op, &pad, js, indent, loop_count_idx)
        {
            return;
        }
        Self::lift_meta_or_class_op(op, &pad, js, indent);
    }

    fn lift_literal_op(op: &FuzzILOp, pad: &str, js: &mut String) -> bool {
        match op {
            FuzzILOp::LoadInt { output, val } => {
                js.push_str(&format!("{pad}let v_{} = {};\n", output.0, val));
            }
            FuzzILOp::LoadFloat { output, val } => {
                let val_str = if val.is_nan() {
                    "NaN".to_string()
                } else if val.is_infinite() {
                    if val.is_sign_negative() {
                        "-Infinity".to_string()
                    } else {
                        "Infinity".to_string()
                    }
                } else if *val == 0.0 && val.is_sign_negative() {
                    "-0.0".to_string()
                } else {
                    format!("{:?}", val)
                };
                js.push_str(&format!("{pad}let v_{} = {};\n", output.0, val_str));
            }
            FuzzILOp::LoadString { output, val } => {
                js.push_str(&format!("{pad}let v_{} = {:?};\n", output.0, val));
            }
            FuzzILOp::LoadBoolean { output, val } => {
                js.push_str(&format!("{pad}let v_{} = {};\n", output.0, val));
            }
            FuzzILOp::LoadNull { output } => {
                js.push_str(&format!("{pad}let v_{} = null;\n", output.0));
            }
            FuzzILOp::LoadUndefined { output } => {
                js.push_str(&format!("{pad}let v_{} = undefined;\n", output.0));
            }
            FuzzILOp::LoadRegExp { output, pattern, flags } => {
                js.push_str(&format!(
                    "{pad}let v_{} = new RegExp({:?}, {:?});\n",
                    output.0, pattern, flags
                ));
            }
            FuzzILOp::LoadBigInt { output, val } => {
                js.push_str(&format!("{pad}let v_{} = {}n;\n", output.0, val));
            }
            FuzzILOp::LoadSymbol { output, description } => {
                js.push_str(&format!("{pad}let v_{} = Symbol({:?});\n", output.0, description));
            }
            _ => return false,
        }
        true
    }

    fn lift_container_op(op: &FuzzILOp, pad: &str, js: &mut String) -> bool {
        match op {
            FuzzILOp::CreateObject { output, properties } => {
                let props_str = properties
                    .iter()
                    .map(|(k, v)| format!("{}: v_{}", k, v.0))
                    .collect::<Vec<_>>()
                    .join(", ");
                js.push_str(&format!("{pad}let v_{} = {{ {} }};\n", output.0, props_str));
            }
            FuzzILOp::CreateArray { output, elements } => {
                let elems_str =
                    elements.iter().map(|v| format!("v_{}", v.0)).collect::<Vec<_>>().join(", ");
                js.push_str(&format!("{pad}let v_{} = [{}];\n", output.0, elems_str));
            }
            FuzzILOp::CreateTypedArray { output, kind, size_or_buf } => {
                js.push_str(&format!(
                    "{pad}let v_{} = new {}(v_{});\n",
                    output.0, kind, size_or_buf.0
                ));
            }
            FuzzILOp::CreateArrayBuffer { output, size } => {
                js.push_str(&format!("{pad}let v_{} = new ArrayBuffer({});\n", output.0, size));
            }
            FuzzILOp::CreateDataView { output, buffer, byte_offset, byte_length } => {
                js.push_str(&format!(
                    "{pad}let v_{} = new DataView(v_{}, {}, {});\n",
                    output.0, buffer.0, byte_offset, byte_length
                ));
            }
            FuzzILOp::CreateMap { output, entries } => {
                js.push_str(&format!("{pad}let v_{} = new Map();\n", output.0));
                for (k, v) in entries {
                    js.push_str(&format!("{pad}v_{}.set(v_{}, v_{});\n", output.0, k.0, v.0));
                }
            }
            FuzzILOp::CreateSet { output, elements } => {
                js.push_str(&format!("{pad}let v_{} = new Set();\n", output.0));
                for e in elements {
                    js.push_str(&format!("{pad}v_{}.add(v_{});\n", output.0, e.0));
                }
            }
            _ => return false,
        }
        true
    }

    fn lift_property_op(op: &FuzzILOp, pad: &str, js: &mut String) -> bool {
        match op {
            FuzzILOp::GetProperty { output, object, property } => {
                js.push_str(&format!("{pad}let v_{} = v_{}.{};\n", output.0, object.0, property));
            }
            FuzzILOp::SetProperty { object, property, value } => {
                js.push_str(&format!("{pad}v_{}.{} = v_{};\n", object.0, property, value.0));
            }
            FuzzILOp::GetElement { output, object, index } => {
                js.push_str(&format!("{pad}let v_{} = v_{}[v_{}];\n", output.0, object.0, index.0));
            }
            FuzzILOp::SetElement { object, index, value } => {
                js.push_str(&format!("{pad}v_{}[v_{}] = v_{};\n", object.0, index.0, value.0));
            }
            FuzzILOp::DefineProperty { object, property, descriptor } => {
                let mut desc_parts = Vec::new();
                if let Some(val) = descriptor.value {
                    desc_parts.push(format!("value: v_{}", val.0));
                }
                if let Some(w) = descriptor.writable {
                    desc_parts.push(format!("writable: {}", w));
                }
                if let Some(e) = descriptor.enumerable {
                    desc_parts.push(format!("enumerable: {}", e));
                }
                if let Some(c) = descriptor.configurable {
                    desc_parts.push(format!("configurable: {}", c));
                }
                if let Some(g) = descriptor.get {
                    desc_parts.push(format!("get: v_{}", g.0));
                }
                if let Some(s) = descriptor.set {
                    desc_parts.push(format!("set: v_{}", s.0));
                }
                js.push_str(&format!(
                    "{pad}Object.defineProperty(v_{}, {:?}, {{ {} }});\n",
                    object.0,
                    property,
                    desc_parts.join(", ")
                ));
            }
            _ => return false,
        }
        true
    }

    fn lift_call_or_arith_op(
        op: &FuzzILOp,
        pad: &str,
        js: &mut String,
        indent: &mut usize,
    ) -> bool {
        match op {
            FuzzILOp::BeginFunction { output, params } => {
                let params_str =
                    params.iter().map(|p| format!("p_{}", p.0)).collect::<Vec<_>>().join(", ");
                js.push_str(&format!("{pad}function fn_v_{}({}) {{\n", output.0, params_str));
                *indent += 1;
            }
            FuzzILOp::EndFunction => {
                *indent = indent.saturating_sub(1);
                let end_pad = "  ".repeat(*indent);
                js.push_str(&format!("{end_pad}}}\n"));
            }
            FuzzILOp::Return { val } => {
                if let Some(v) = val {
                    js.push_str(&format!("{pad}return v_{};\n", v.0));
                } else {
                    js.push_str(&format!("{pad}return;\n"));
                }
            }
            FuzzILOp::CallFunction { output, callee, args } => {
                let args_str =
                    args.iter().map(|a| format!("v_{}", a.0)).collect::<Vec<_>>().join(", ");
                js.push_str(&format!(
                    "{pad}let v_{} = fn_v_{}({});\n",
                    output.0, callee.0, args_str
                ));
            }
            FuzzILOp::CallMethod { output, object, method, args } => {
                let args_str =
                    args.iter().map(|a| format!("v_{}", a.0)).collect::<Vec<_>>().join(", ");
                js.push_str(&format!(
                    "{pad}let v_{} = v_{}.{}({});\n",
                    output.0, object.0, method, args_str
                ));
            }
            FuzzILOp::Construct { output, constructor, args } => {
                let args_str =
                    args.iter().map(|a| format!("v_{}", a.0)).collect::<Vec<_>>().join(", ");
                js.push_str(&format!(
                    "{pad}let v_{} = new v_{}({});\n",
                    output.0, constructor.0, args_str
                ));
            }
            FuzzILOp::BinaryOperation { output, op, lhs, rhs } => {
                js.push_str(&format!(
                    "{pad}let v_{} = (v_{} {} v_{});\n",
                    output.0, lhs.0, op, rhs.0
                ));
            }
            FuzzILOp::UnaryOperation { output, op, operand } => {
                js.push_str(&format!("{pad}let v_{} = ({}v_{});\n", output.0, op, operand.0));
            }
            FuzzILOp::TernaryOperation { output, cond, true_val, false_val } => {
                js.push_str(&format!(
                    "{pad}let v_{} = (v_{} ? v_{} : v_{});\n",
                    output.0, cond.0, true_val.0, false_val.0
                ));
            }
            _ => return false,
        }
        true
    }

    fn lift_control_flow_op(
        op: &FuzzILOp,
        pad: &str,
        js: &mut String,
        indent: &mut usize,
        loop_count_idx: &mut usize,
    ) -> bool {
        match op {
            FuzzILOp::BeginIf { cond } => {
                js.push_str(&format!("{pad}if (v_{}) {{\n", cond.0));
                *indent += 1;
            }
            FuzzILOp::BeginElse => {
                let else_pad = "  ".repeat(indent.saturating_sub(1));
                js.push_str(&format!("{else_pad}}} else {{\n"));
            }
            FuzzILOp::EndIf
            | FuzzILOp::EndFor
            | FuzzILOp::EndForIn
            | FuzzILOp::EndForOf
            | FuzzILOp::EndWhile
            | FuzzILOp::EndTryCatch => {
                *indent = indent.saturating_sub(1);
                let end_pad = "  ".repeat(*indent);
                js.push_str(&format!("{end_pad}}}\n"));
            }
            FuzzILOp::BeginFor { loop_var, start, end, step } => {
                *loop_count_idx += 1;
                let g_var = format!("__loop_guard_{}", *loop_count_idx);
                js.push_str(&format!("{pad}let {} = 0;\n", g_var));
                js.push_str(&format!(
                    "{pad}for (let v_{} = {}; v_{} < {}; v_{} += {}) {{\n",
                    loop_var.0, start, loop_var.0, end, loop_var.0, step
                ));
                *indent += 1;
                let inner_pad = "  ".repeat(*indent);
                js.push_str(&format!("{inner_pad}if (++{} > 50) break;\n", g_var));
            }
            FuzzILOp::BeginForIn { item_var, object } => {
                *loop_count_idx += 1;
                let g_var = format!("__loop_guard_{}", *loop_count_idx);
                js.push_str(&format!("{pad}let {} = 0;\n", g_var));
                js.push_str(&format!("{pad}for (let v_{} in v_{}) {{\n", item_var.0, object.0));
                *indent += 1;
                let inner_pad = "  ".repeat(*indent);
                js.push_str(&format!("{inner_pad}if (++{} > 50) break;\n", g_var));
            }
            FuzzILOp::BeginForOf { item_var, iterable } => {
                *loop_count_idx += 1;
                let g_var = format!("__loop_guard_{}", *loop_count_idx);
                js.push_str(&format!("{pad}let {} = 0;\n", g_var));
                js.push_str(&format!("{pad}for (let v_{} of v_{}) {{\n", item_var.0, iterable.0));
                *indent += 1;
                let inner_pad = "  ".repeat(*indent);
                js.push_str(&format!("{inner_pad}if (++{} > 50) break;\n", g_var));
            }
            FuzzILOp::BeginWhile { cond } => {
                *loop_count_idx += 1;
                let g_var = format!("__loop_guard_{}", *loop_count_idx);
                js.push_str(&format!("{pad}let {} = 0;\n", g_var));
                js.push_str(&format!("{pad}while (v_{}) {{\n", cond.0));
                *indent += 1;
                let inner_pad = "  ".repeat(*indent);
                js.push_str(&format!("{inner_pad}if (++{} > 50) break;\n", g_var));
            }
            FuzzILOp::BeginTry => {
                js.push_str(&format!("{pad}try {{\n"));
                *indent += 1;
            }
            FuzzILOp::BeginCatch { catch_var } => {
                *indent = indent.saturating_sub(1);
                let catch_pad = "  ".repeat(*indent);
                js.push_str(&format!("{catch_pad}}} catch (err_v_{}) {{\n", catch_var.0));
                *indent += 1;
            }
            FuzzILOp::BeginFinally => {
                *indent = indent.saturating_sub(1);
                let fin_pad = "  ".repeat(*indent);
                js.push_str(&format!("{fin_pad}}} finally {{\n"));
                *indent += 1;
            }
            _ => return false,
        }
        true
    }

    fn lift_meta_or_class_op(op: &FuzzILOp, pad: &str, js: &mut String, indent: &mut usize) {
        match op {
            FuzzILOp::CreateProxy { output, target, handler } => {
                js.push_str(&format!(
                    "{pad}let v_{} = new Proxy(v_{}, v_{});\n",
                    output.0, target.0, handler.0
                ));
            }
            FuzzILOp::CreateClass { output, name, extends, private_fields } => {
                let extends_str = extends.map_or(String::new(), |p| format!(" extends v_{}", p.0));
                js.push_str(&format!("{pad}class {}{} {{\n", name, extends_str));
                *indent += 1;
                for pf in private_fields {
                    js.push_str(&format!("  {pad}#{pf} = 42;\n"));
                }
                if extends.is_some() {
                    js.push_str(&format!("  {pad}constructor() {{ super(); }}\n"));
                }
                *indent = indent.saturating_sub(1);
                js.push_str(&format!("{pad}}}\n"));
                js.push_str(&format!("{pad}let v_{} = {};\n", output.0, name));
            }
            FuzzILOp::ClassCallPrivate { output, instance, field_name } => {
                js.push_str(&format!(
                    "{pad}let v_{} = (typeof v_{} === 'object' && v_{} !== null ? v_{}.#{} : undefined);\n",
                    output.0, instance.0, instance.0, instance.0, field_name
                ));
            }
            FuzzILOp::EvalScript { output, code } => {
                js.push_str(&format!("{pad}let v_{} = eval({:?});\n", output.0, code));
            }
            FuzzILOp::Throw { val } => {
                js.push_str(&format!("{pad}throw v_{};\n", val.0));
            }
            _ => {}
        }
    }
}

const BLOOM_BITS_PER_WORD: usize = 64;
const BLOOM_MIN_CAPACITY_BITS: usize = 64;
const BLOOM_MAX_WORDS: usize = 1 << 20;

/// Fast Bloom Filter Deduplicator to prevent re-executing duplicate programs.
pub struct BloomFilterDeduplicator {
    filter: Vec<u64>,
    num_bits: usize,
    count: usize,
}

impl BloomFilterDeduplicator {
    /// Creates a new `BloomFilterDeduplicator` with at least 64 bits and a bounded non-zero cap.
    #[must_use]
    pub fn new(capacity_bits: usize) -> Self {
        let words = capacity_bits
            .max(BLOOM_MIN_CAPACITY_BITS)
            .div_ceil(BLOOM_BITS_PER_WORD)
            .clamp(1, BLOOM_MAX_WORDS);
        let num_bits = words.checked_mul(BLOOM_BITS_PER_WORD).unwrap_or(BLOOM_MIN_CAPACITY_BITS);
        Self { filter: vec![0; words], num_bits, count: 0 }
    }

    /// Primary hash function for `hash`.
    fn hash1(h: u64) -> usize {
        (h.wrapping_mul(0x9E37_79B9_7F4A_7C15)) as usize
    }

    /// Secondary hash function for `hash`.
    fn hash2(h: u64) -> usize {
        (h.rotate_left(31).wrapping_mul(0xC2B2_AE35_4529_2256)) as usize
    }

    /// Inserts `hash` into the Bloom Filter. Returns `true` if `hash` was ALREADY present (duplicate).
    pub fn insert_and_check(&mut self, hash: u64) -> bool {
        let bit1 = Self::hash1(hash) % self.num_bits;
        let bit2 = Self::hash2(hash) % self.num_bits;

        let word1 = bit1 / 64;
        let mask1 = 1u64 << (bit1 % 64);

        let word2 = bit2 / 64;
        let mask2 = 1u64 << (bit2 % 64);

        let present = (self.filter[word1] & mask1 != 0) && (self.filter[word2] & mask2 != 0);

        if !present {
            self.filter[word1] |= mask1;
            self.filter[word2] |= mask2;
            self.count += 1;
        }

        present
    }

    /// Returns total unique items inserted into Bloom Filter.
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fuzzil_program_lifting() {
        let mut prog = FuzzILProgram::new();
        let v0 = prog.env.new_var(FuzzType::Number);
        let v1 = prog.env.new_var(FuzzType::Number);
        let v2 = prog.env.new_var(FuzzType::Number);

        prog.ops.push(FuzzILOp::LoadInt { output: v0, val: 10 });
        prog.ops.push(FuzzILOp::LoadInt { output: v1, val: 20 });
        prog.ops.push(FuzzILOp::BinaryOperation {
            output: v2,
            op: "+".to_string(),
            lhs: v0,
            rhs: v1,
        });

        let js = FuzzILLifter::lift(&prog);
        assert!(js.contains("let v_0 = 10;"));
        assert!(js.contains("let v_1 = 20;"));
        assert!(js.contains("let v_2 = (v_0 + v_1);"));
    }

    #[test]
    fn test_bloom_filter_deduplication() {
        let mut bloom = BloomFilterDeduplicator::new(100_000);
        let hash1 = 0x1234_5678_9ABC_DEF0;
        let hash2 = 0xFEDC_BA98_7654_3210;

        assert!(!bloom.insert_and_check(hash1));
        assert!(bloom.insert_and_check(hash1)); // duplicate

        assert!(!bloom.insert_and_check(hash2));
        assert!(bloom.insert_and_check(hash2)); // duplicate

        assert_eq!(bloom.count(), 2);
    }
}
