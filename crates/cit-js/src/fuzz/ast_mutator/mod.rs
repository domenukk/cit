//! AST & Grammar Structural Mutator Implementation
//!
//! Implements a LibAFL-style JavaScript AST generator, traverser, and structural
//! mutator supporting boundary numbers, prototype chains, getters/setters,
//! typed arrays, higher-order array callbacks, control flow, and string operations.

use std::fmt::Write;

/// Deterministic SplitMix64 pseudo-random number generator for AST mutation.
#[derive(Debug, Clone)]
pub struct FuzzRng {
    state: u64,
}

impl FuzzRng {
    /// Create a new PRNG with a seed.
    pub fn new(seed: u64) -> Self {
        Self { state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed } }
    }

    /// Generate next random u64.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generate random u64 below `n`.
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next_u64() % n
        }
    }

    /// Generate range `[low, high)`.
    pub fn gen_range(&mut self, low: usize, high: usize) -> usize {
        if low >= high {
            low
        } else {
            low + (self.below((high - low) as u64) as usize)
        }
    }

    /// Generate boolean with probability `p` in range `[0.0, 1.0]`.
    pub fn gen_bool(&mut self, p: f64) -> bool {
        (self.below(10000) as f64 / 10000.0) < p
    }

    /// Choose a random element from a slice.
    pub fn choose<'a, T>(&mut self, slice: &'a [T]) -> Option<&'a T> {
        if slice.is_empty() {
            None
        } else {
            let idx = self.below(slice.len() as u64) as usize;
            Some(&slice[idx])
        }
    }

    /// Choose a random mutable element from a slice.
    pub fn choose_mut<'a, T>(&mut self, slice: &'a mut [T]) -> Option<&'a mut T> {
        if slice.is_empty() {
            None
        } else {
            let idx = self.below(slice.len() as u64) as usize;
            Some(&mut slice[idx])
        }
    }
}

/// Boundary numbers for stress testing JIT, deopt, and interpreter numeric edge-cases.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryNumber {
    NegativeZero,
    NaN,
    PositiveInfinity,
    NegativeInfinity,
    MaxInt32,
    MinInt32,
    MaxSafeInteger,
    MinSafeInteger,
    MinValue,
    MaxSubnormal,
    Float64Epsilon,
    Zero,
    One,
    Custom(f64),
}

impl BoundaryNumber {
    /// Render boundary number to JavaScript code string.
    pub fn to_js_script(&self) -> String {
        match self {
            Self::NegativeZero => "(-0.0)".to_string(),
            Self::NaN => "NaN".to_string(),
            Self::PositiveInfinity => "Infinity".to_string(),
            Self::NegativeInfinity => "-Infinity".to_string(),
            Self::MaxInt32 => "0x7fffffff".to_string(),
            Self::MinInt32 => "0x80000000".to_string(),
            Self::MaxSafeInteger => "Number.MAX_SAFE_INTEGER".to_string(),
            Self::MinSafeInteger => "(-9007199254740991)".to_string(),
            Self::MinValue => "Number.MIN_VALUE".to_string(),
            Self::MaxSubnormal => "2.2250738585072008e-308".to_string(),
            Self::Float64Epsilon => "Number.EPSILON".to_string(),
            Self::Zero => "0".to_string(),
            Self::One => "1".to_string(),
            Self::Custom(v) => {
                if v.is_nan() {
                    "NaN".to_string()
                } else if v.is_infinite() {
                    if *v < 0.0 {
                        "-Infinity".to_string()
                    } else {
                        "Infinity".to_string()
                    }
                } else if *v == 0.0 && v.is_sign_negative() {
                    "-0.0".to_string()
                } else {
                    format!("{v}")
                }
            }
        }
    }
}

/// JavaScript Literal Value variants.
#[derive(Debug, Clone, PartialEq)]
pub enum LiteralValue {
    Number(BoundaryNumber),
    BigInt(i128),
    String(String),
    Boolean(bool),
    Null,
    Undefined,
    RegExp { pattern: String, flags: String },
}

impl LiteralValue {
    /// Render literal to JavaScript string.
    pub fn to_js_script(&self) -> String {
        match self {
            Self::Number(b) => b.to_js_script(),
            Self::BigInt(n) => format!("{n}n"),
            Self::String(s) => format!("\"{}\"", s.escape_default()),
            Self::Boolean(b) => b.to_string(),
            Self::Null => "null".to_string(),
            Self::Undefined => "undefined".to_string(),
            Self::RegExp { pattern, flags } => format!("/{pattern}/{flags}"),
        }
    }
}

/// BigInt operation kinds.
#[derive(Debug, Clone, PartialEq)]
pub enum BigIntOpKind {
    AsIntN { bits: usize, expr: Box<JsExpr> },
    AsUintN { bits: usize, expr: Box<JsExpr> },
    Coercion(Box<JsExpr>),
    MixedArithmetic { op: BinaryOp, left: Box<JsExpr>, right: Box<JsExpr> },
}

/// RegExp operation kinds.
#[derive(Debug, Clone, PartialEq)]
pub enum RegExpOp {
    Match {
        target: Box<JsExpr>,
        regex: Box<JsExpr>,
    },
    Split {
        target: Box<JsExpr>,
        regex_or_sep: Box<JsExpr>,
    },
    Replace {
        target: Box<JsExpr>,
        regex_or_sub: Box<JsExpr>,
        replacement: Box<JsExpr>,
    },
    ReplaceWithCallback {
        target: Box<JsExpr>,
        regex: Box<JsExpr>,
        params: Vec<String>,
        body: Vec<JsStmt>,
    },
    Constructor {
        pattern: Box<JsExpr>,
        flags: Option<Box<JsExpr>>,
    },
}

/// Reflect operation kinds.
#[derive(Debug, Clone, PartialEq)]
pub enum ReflectOpKind {
    Get { target: Box<JsExpr>, key: Box<JsExpr> },
    Set { target: Box<JsExpr>, key: Box<JsExpr>, value: Box<JsExpr> },
    Has { target: Box<JsExpr>, key: Box<JsExpr> },
    DeleteProperty { target: Box<JsExpr>, key: Box<JsExpr> },
    Apply { target: Box<JsExpr>, this_arg: Box<JsExpr>, args: Box<JsExpr> },
    Construct { target: Box<JsExpr>, args: Box<JsExpr> },
    OwnKeys { target: Box<JsExpr> },
}

/// Collection Kinds for Map, Set, WeakMap, WeakSet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollectionKind {
    Map,
    Set,
    WeakMap,
    WeakSet,
}

impl CollectionKind {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Map => "Map",
            Self::Set => "Set",
            Self::WeakMap => "WeakMap",
            Self::WeakSet => "WeakSet",
        }
    }
}

/// Well-Known Symbol kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WellKnownSymbol {
    ToPrimitive,
    Iterator,
    ToStringTag,
    IsConcatSpreadable,
}

impl WellKnownSymbol {
    pub fn js_name(&self) -> &'static str {
        match self {
            Self::ToPrimitive => "Symbol.toPrimitive",
            Self::Iterator => "Symbol.iterator",
            Self::ToStringTag => "Symbol.toStringTag",
            Self::IsConcatSpreadable => "Symbol.isConcatSpreadable",
        }
    }
}

/// Property Descriptor definition for Object.defineProperty.
#[derive(Debug, Clone, PartialEq)]
pub struct PropertyDescriptor {
    pub value: Option<Box<JsExpr>>,
    pub writable: Option<bool>,
    pub enumerable: Option<bool>,
    pub configurable: Option<bool>,
    pub get: Option<Vec<JsStmt>>,
    pub set: Option<(String, Vec<JsStmt>)>,
}

impl PropertyDescriptor {
    pub fn to_js_script(&self) -> String {
        let mut parts = Vec::new();
        if let Some(ref val) = self.value {
            parts.push(format!("value: {}", val.to_js_script()));
        }
        if let Some(w) = self.writable {
            parts.push(format!("writable: {w}"));
        }
        if let Some(e) = self.enumerable {
            parts.push(format!("enumerable: {e}"));
        }
        if let Some(c) = self.configurable {
            parts.push(format!("configurable: {c}"));
        }
        if let Some(ref get_body) = self.get {
            let mut s = String::from("get() {\n");
            for stmt in get_body {
                s.push_str(&stmt.to_js_script(2));
                s.push('\n');
            }
            s.push('}');
            parts.push(s);
        }
        if let Some((ref param, ref set_body)) = self.set {
            let mut s = format!("set({param}) {{\n");
            for stmt in set_body {
                s.push_str(&stmt.to_js_script(2));
                s.push('\n');
            }
            s.push('}');
            parts.push(s);
        }
        format!("{{ {} }}", parts.join(", "))
    }
}

/// Object meta-operations (freeze, seal, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectMetaOp {
    Freeze,
    Seal,
    PreventExtensions,
    GetOwnPropertyDescriptor,
}

/// DataView Method types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataViewMethod {
    GetFloat64,
    SetFloat64,
    GetInt32,
    SetInt32,
    GetUint8,
    SetUint8,
}

impl DataViewMethod {
    pub fn name(&self) -> &'static str {
        match self {
            Self::GetFloat64 => "getFloat64",
            Self::SetFloat64 => "setFloat64",
            Self::GetInt32 => "getInt32",
            Self::SetInt32 => "setInt32",
            Self::GetUint8 => "getUint8",
            Self::SetUint8 => "setUint8",
        }
    }
}

/// TypedArray Kinds supported by JavaScript engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedArrayKind {
    Float64Array,
    Int32Array,
    Uint8Array,
    Uint8ClampedArray,
    Int16Array,
    Float32Array,
    ArrayBuffer,
}

impl TypedArrayKind {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Float64Array => "Float64Array",
            Self::Int32Array => "Int32Array",
            Self::Uint8Array => "Uint8Array",
            Self::Uint8ClampedArray => "Uint8ClampedArray",
            Self::Int16Array => "Int16Array",
            Self::Float32Array => "Float32Array",
            Self::ArrayBuffer => "ArrayBuffer",
        }
    }
}

/// Higher-Order Array Callbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArrayCallbackKind {
    ForEach,
    Map,
    Filter,
    Reduce,
    Every,
    Some,
    Find,
    FindIndex,
}

impl ArrayCallbackKind {
    pub fn name(&self) -> &'static str {
        match self {
            Self::ForEach => "forEach",
            Self::Map => "map",
            Self::Filter => "filter",
            Self::Reduce => "reduce",
            Self::Every => "every",
            Self::Some => "some",
            Self::Find => "find",
            Self::FindIndex => "findIndex",
        }
    }
}

/// Object Property definitions including proto, getters, setters, methods, and symbols.
#[derive(Debug, Clone, PartialEq)]
pub enum ObjectProperty {
    KeyValue { key: String, value: JsExpr },
    Getter { key: String, body: Vec<JsStmt> },
    Setter { key: String, param: String, body: Vec<JsStmt> },
    Method { key: String, params: Vec<String>, body: Vec<JsStmt> },
    ProtoProperty { value: JsExpr },
    ComputedSymbolKey { symbol_expr: JsExpr, value: JsExpr },
    ComputedSymbolMethod { symbol_expr: JsExpr, params: Vec<String>, body: Vec<JsStmt> },
}

impl ObjectProperty {
    pub fn to_js_script(&self, indent: usize) -> String {
        let pad = " ".repeat(indent);
        match self {
            Self::KeyValue { key, value } => format!("{pad}{key}: {}", value.to_js_script()),
            Self::ProtoProperty { value } => format!("{pad}__proto__: {}", value.to_js_script()),
            Self::Getter { key, body } => {
                let mut s = format!("{pad}get {key}() {{\n");
                for stmt in body {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
            Self::Setter { key, param, body } => {
                let mut s = format!("{pad}set {key}({param}) {{\n");
                for stmt in body {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
            Self::Method { key, params, body } => {
                let plist = params.join(", ");
                let mut s = format!("{pad}{key}({plist}) {{\n");
                for stmt in body {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
            Self::ComputedSymbolKey { symbol_expr, value } => {
                format!("{pad}[{}]: {}", symbol_expr.to_js_script(), value.to_js_script())
            }
            Self::ComputedSymbolMethod { symbol_expr, params, body } => {
                let plist = params.join(", ");
                let mut s = format!("{pad}[{}]({plist}) {{\n", symbol_expr.to_js_script());
                for stmt in body {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
        }
    }
}

/// Array elements, supporting dense items, sparse holes, and spreads.
#[derive(Debug, Clone, PartialEq)]
pub enum ArrayElement {
    Dense(JsExpr),
    Hole,
    Spread(JsExpr),
}

impl ArrayElement {
    pub fn to_js_script(&self) -> String {
        match self {
            Self::Dense(e) => e.to_js_script(),
            Self::Hole => "".to_string(),
            Self::Spread(e) => format!("...{}", e.to_js_script()),
        }
    }
}

/// String Operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringOp {
    CharAt,
    Slice,
    IndexOf,
    CharCodeAt,
    Substring,
    Concat,
}

/// Binary Operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Exp,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Ushr,
    Eq,
    NotEq,
    StrictEq,
    StrictNotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    LogicalAnd,
    LogicalOr,
    NullishCoalescing,
    In,
    InstanceOf,
}

impl BinaryOp {
    pub fn symbol(&self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Mod => "%",
            Self::Exp => "**",
            Self::BitAnd => "&",
            Self::BitOr => "|",
            Self::BitXor => "^",
            Self::Shl => "<<",
            Self::Shr => ">>",
            Self::Ushr => ">>>",
            Self::Eq => "==",
            Self::NotEq => "!=",
            Self::StrictEq => "===",
            Self::StrictNotEq => "!==",
            Self::Lt => "<",
            Self::LtEq => "<=",
            Self::Gt => ">",
            Self::GtEq => ">=",
            Self::LogicalAnd => "&&",
            Self::LogicalOr => "||",
            Self::NullishCoalescing => "??",
            Self::In => "in",
            Self::InstanceOf => "instanceof",
        }
    }
}

/// Unary Operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Plus,
    Minus,
    Not,
    BitNot,
    Typeof,
    Void,
    Delete,
}

impl UnaryOp {
    pub fn symbol(&self) -> &'static str {
        match self {
            Self::Plus => "+",
            Self::Minus => "-",
            Self::Not => "!",
            Self::BitNot => "~",
            Self::Typeof => "typeof ",
            Self::Void => "void ",
            Self::Delete => "delete ",
        }
    }
}

/// Update Operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateOp {
    IncrementPre,
    IncrementPost,
    DecrementPre,
    DecrementPost,
}

/// JavaScript Expression AST Nodes.
#[derive(Debug, Clone, PartialEq)]
pub enum JsExpr {
    Literal(LiteralValue),
    Identifier(String),
    Binary {
        op: BinaryOp,
        left: Box<JsExpr>,
        right: Box<JsExpr>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<JsExpr>,
    },
    Update {
        op: UpdateOp,
        target: String,
    },
    Assignment {
        target: String,
        value: Box<JsExpr>,
    },
    PropertyAccess {
        object: Box<JsExpr>,
        property: String,
    },
    ComputedAccess {
        object: Box<JsExpr>,
        key: Box<JsExpr>,
    },
    ArrayLiteral {
        elements: Vec<ArrayElement>,
    },
    ObjectLiteral {
        properties: Vec<ObjectProperty>,
    },
    ObjectCreate {
        proto: Box<JsExpr>,
        properties: Vec<ObjectProperty>,
    },
    TypedArrayCreation {
        kind: TypedArrayKind,
        size_or_buf: Box<JsExpr>,
    },
    TypedArrayAccess {
        kind: TypedArrayKind,
        array_var: String,
        index: Box<JsExpr>,
        value: Option<Box<JsExpr>>,
    },
    ArrayCallbackCall {
        array_expr: Box<JsExpr>,
        callback_kind: ArrayCallbackKind,
        callback_params: Vec<String>,
        callback_body: Vec<JsStmt>,
    },
    StringOperation {
        op: StringOp,
        target: Box<JsExpr>,
        args: Vec<JsExpr>,
    },
    RopeStringConcat {
        parts: Vec<JsExpr>,
    },
    FunctionCall {
        callee: Box<JsExpr>,
        args: Vec<JsExpr>,
    },
    NewCall {
        callee: Box<JsExpr>,
        args: Vec<JsExpr>,
    },
    ArrowFunction {
        params: Vec<String>,
        body: JsArrowBody,
    },
    Ternary {
        condition: Box<JsExpr>,
        then_expr: Box<JsExpr>,
        else_expr: Box<JsExpr>,
    },
    BigIntOp(BigIntOpKind),
    RegExpOp(RegExpOp),
    ProxyCreation {
        target: Box<JsExpr>,
        handler_properties: Vec<ObjectProperty>,
    },
    ReflectCall(ReflectOpKind),
    CollectionCreation {
        kind: CollectionKind,
        initial_entries: Vec<JsExpr>,
    },
    CollectionCall {
        collection_var: String,
        method: String,
        args: Vec<JsExpr>,
    },
    SymbolCreation {
        description: Option<String>,
    },
    SymbolFor {
        key: String,
    },
    SymbolKeyFor {
        symbol_expr: Box<JsExpr>,
    },
    WellKnownSymbol(WellKnownSymbol),
    ObjectDefineProperty {
        object: Box<JsExpr>,
        property: Box<JsExpr>,
        descriptor: PropertyDescriptor,
    },
    ObjectDefineProperties {
        object: Box<JsExpr>,
        descriptors_obj: Box<JsExpr>,
    },
    ObjectMetaCall {
        op: ObjectMetaOp,
        target: Box<JsExpr>,
        property: Option<Box<JsExpr>>,
    },
    Yield {
        expr: Option<Box<JsExpr>>,
        delegate: bool,
    },
    Await(Box<JsExpr>),
    GeneratorMethodCall {
        generator_var: String,
        method: String,
        arg: Option<Box<JsExpr>>,
    },
    ArrayBufferSlice {
        buffer: Box<JsExpr>,
        start: Box<JsExpr>,
        end: Option<Box<JsExpr>>,
    },
    DataViewCreation {
        buffer: Box<JsExpr>,
        byte_offset: Option<Box<JsExpr>>,
        byte_length: Option<Box<JsExpr>>,
    },
    DataViewCall {
        view_var: String,
        method: DataViewMethod,
        offset: Box<JsExpr>,
        value: Option<Box<JsExpr>>,
        little_endian: Option<bool>,
    },
    TypedArrayWithOffsetCreation {
        kind: TypedArrayKind,
        buffer: Box<JsExpr>,
        byte_offset: Box<JsExpr>,
        length: Option<Box<JsExpr>>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum JsArrowBody {
    Expr(Box<JsExpr>),
    Block(Vec<JsStmt>),
}

mod ast_render;
mod mutate_adv;
mod mutate_ops;
pub use ast_render::*;

#[cfg(test)]
mod tests;
