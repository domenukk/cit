//! AST → backend-neutral IR lowerer for integer scripts with control flow (M1d-3).
//!
//! Turns a Boa `Script` AST into an [`IrFunction`] the CNP backend can emit as a
//! whole-script `() -> i32/bool` native function. This is the "missing middle"
//! between the parser and the multi-block `X86_64CnpBackend::emit()`:
//!
//!  * JS `+ - *` (and `++`/`--`) lower to the **overflow-guarded** ops
//!    [`AddI32Ovf`](OpCode::AddI32Ovf)/[`SubI32Ovf`](OpCode::SubI32Ovf)/
//!    [`MulI32Ovf`](OpCode::MulI32Ovf), never the plain wrapping ops (JS numbers
//!    are not modular; on overflow the backend's `jo` bails to the interpreter).
//!  * the **f64 numeric lane**: float literals, `/` (always float in JS), and
//!    `+ - *` with an f64 operand lower to [`AddF64`](OpCode::AddF64)/
//!    [`SubF64`](OpCode::SubF64)/[`MulF64`](OpCode::MulF64)/[`DivF64`](OpCode::DivF64);
//!    an i32 operand feeding an f64 op is widened by [`I32ToF64`](OpCode::I32ToF64).
//!  * comparisons lower to `Cmp*I32` (both operands i32) or `Cmp*F64` (an f64
//!    operand), result type [`IrType::Bool`].
//!  * `var`/`for`/`while`/`if`/blocks lower to a **CFG**: loop- and branch-
//!    carried variables become block parameters (phis) and flow along edges as
//!    block arguments, in a deterministic [`Sym`]-order so every edge matches.
//!    Phis are i32-only, so a non-i32 (bool/f64) value carried across a CFG edge
//!    fails closed at `edge_args` (a clean deopt).
//!  * `/` is always float division and `%` is JS fmod (sign-of-dividend); both
//!    promote to the f64 lane, emitting [`DivF64`](OpCode::DivF64) /
//!    [`ModF64`](OpCode::ModF64) (the latter a reloc-free `boajit_rt_fmod` call).
//!  * the ternary conditional `cond ? a : b` and the short-circuit logical
//!    operators `a && b` / `a || b` lower to a value-yielding `cond → {then,
//!    else} → join` diamond via the shared `Lowerer::lower_select` primitive:
//!    the join carries a RESULT PHI holding the selected arm value. `&&`/`||`
//!    return the OPERAND value (not a coerced boolean) and only evaluate the rhs
//!    on the taken path (short-circuit). Nullish `??` stays fail-closed (it needs
//!    null/undefined truthiness the i32/f64/Bool lattice does not model).
//!  * everything else (nullish `??`, `break`/`continue`,
//!    destructuring, unbound identifiers, non-expression completions) **fails
//!    closed** with [`LowerError`], which the caller turns into a clean deopt.
//!
//! The lowerer emits no entry guards (there are no typed params to guard), so the
//! backend's guard-fail-closed path is never reached. Variables introduced inside
//! a loop/branch body are scoped out at its exit, so a later reference to one
//! fails closed rather than reading a slot that is undefined on the zero-trip path.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use boa_ast::declaration::{Binding, Declaration, VarDeclaration};
use boa_ast::expression::access::{PropertyAccess, PropertyAccessField};
use boa_ast::expression::literal::PropertyDefinition;
use boa_ast::expression::literal::{ArrayLiteral, ObjectLiteral};
use boa_ast::expression::operator::assign::{AssignOp, AssignTarget};
use boa_ast::expression::operator::binary::{
    ArithmeticOp, BinaryOp, BitwiseOp, LogicalOp, RelationalOp,
};
use boa_ast::expression::operator::unary::UnaryOp;
use boa_ast::expression::operator::update::{UpdateOp, UpdateTarget};
use boa_ast::expression::operator::{Unary, Update};
use boa_ast::expression::Call;
use boa_ast::pattern::{ArrayPatternElement, ObjectPatternElement, Pattern};
use boa_ast::property::PropertyName;
use boa_ast::statement::iteration::{
    DoWhileLoop, ForInLoop, ForLoop, ForLoopInitializer, ForOfLoop, IterableLoopInitializer,
    WhileLoop,
};
use boa_ast::statement::{If, Switch};
use boa_ast::{Expression, Statement, StatementListItem};
use boa_interner::{Interner, Sym};
use boa_parser::Parser;

use crate::jit::ic_guards::{PicDescriptor, PicStub};
use crate::jit::ir::{
    array_hoc, js_ident, js_prop, BlockId, CalleeId, CalleeRef, CalleeSig, ConstValue, FieldMeta,
    IrFunction, IrType, OpCode, PushableOp, ShapeId, SlotIndex, Terminator, ValueId,
};
use crate::value::{RopeString, TypedArrayKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoroutineKind {
    Async,
    Generator,
}

#[derive(Clone, Debug)]
pub enum FnDecl {
    Ordinary(boa_ast::function::FunctionDeclaration),
    Expression(boa_ast::function::FunctionExpression),
    Generator(boa_ast::function::GeneratorDeclaration),
    Async(boa_ast::function::AsyncFunctionDeclaration),
    AsyncGenerator(boa_ast::function::AsyncGeneratorDeclaration),
}

impl FnDecl {
    pub fn name(&self) -> Option<boa_ast::expression::Identifier> {
        match self {
            Self::Ordinary(f) => Some(f.name()),
            Self::Expression(f) => f.name(),
            Self::Generator(g) => Some(g.name()),
            Self::Async(af) => Some(af.name()),
            Self::AsyncGenerator(ag) => Some(ag.name()),
        }
    }

    pub fn parameters(&self) -> &boa_ast::function::FormalParameterList {
        match self {
            Self::Ordinary(f) => f.parameters(),
            Self::Expression(f) => f.parameters(),
            Self::Generator(g) => g.parameters(),
            Self::Async(af) => af.parameters(),
            Self::AsyncGenerator(ag) => ag.parameters(),
        }
    }

    pub fn body(&self) -> &boa_ast::function::FunctionBody {
        match self {
            Self::Ordinary(f) => f.body(),
            Self::Expression(f) => f.body(),
            Self::Generator(g) => g.body(),
            Self::Async(af) => af.body(),
            Self::AsyncGenerator(ag) => ag.body(),
        }
    }

    pub fn coroutine_kind(&self) -> Option<CoroutineKind> {
        match self {
            Self::Ordinary(_) | Self::Expression(_) => None,
            Self::Generator(_) => Some(CoroutineKind::Generator),
            Self::Async(_) => Some(CoroutineKind::Async),
            Self::AsyncGenerator(_) => None,
        }
    }
}

/// A lowered whole-script function plus the SSA value of its completion result.
///
/// The caller marshals the native return by [`IrFunction::value_type`] of `ret`
/// ([`IrType::I32`] and [`IrType::F64`] → JS `Number`, [`IrType::Bool`] → JS
/// boolean).
#[derive(Debug, Clone)]
pub struct LoweredScript {
    /// The lowered SSA function (single entry block, one `Return`).
    pub func: IrFunction,
    /// SSA value of the script's completion value (the `Return` operand).
    pub ret: ValueId,
    /// P1 callee body-units (M-CALLS): each callee declared in the script and
    /// called at least once is compiled into its own `IrFunction`, keyed by the
    /// specialization-aware [`CalleeId`]. The driver compiles + publishes these
    /// BEFORE the caller so their entry addresses are available at emit time.
    pub callees: HashMap<CalleeId, IrFunction>,
    /// Whether the script completion value is an async Promise.
    pub is_async_promise: bool,
    /// The scalar type wrapped inside the async Promise, if applicable.
    pub async_promise_inner_ty: Option<IrType>,
}

/// Why a script could not be lowered to the straight-line i32 IR (fail-closed).
///
/// Every variant signals a clean deopt to the interpreter — never a panic. The
/// carried context is surfaced through [`std::fmt::Display`] for diagnostics.
#[derive(Debug, Clone, thiserror::Error)]
pub enum LowerError {
    /// The source could not be parsed as a JS script.
    #[error("JS parse error: {0}")]
    Parse(String),
    /// A node/shape outside the M1d-2 straight-line i32 subset was encountered.
    #[error("unsupported for native i32 lowering: {0}")]
    Unsupported(&'static str),
}

/// Static metadata for a natively-allocated array literal, keyed by the `Alloc`'s
/// SSA `Val` in [`Lowerer::array_meta`]. `len` is the literal's element count (the
/// bounds-check length a later `arr[i]` read mints against) and `elem_ty` is the
/// single scalar tag every slot was stored with (the type a read speculates).
///
/// `PartialEq`/`Eq` express the back-edge consistency check for a loop-carried
/// array phi: a body that rebinds the carried array to a different length/element
/// type is an inconsistent phi and must deopt (see [`Lowerer::edge_args`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrayHocKind {
    ForEach,
    Map,
    Filter,
    Reduce,
}

/// Upper bound on the number of elements an array literal may inline natively.
/// Larger literals fail closed (deopt) rather than emit an unbounded store run.
const MAX_ARRAY_LITERAL_ELEMS: i32 = 256;

/// Upper bound on native `new Array(len)` element count before failing closed to Boa.
const MAX_NEW_ARRAY_LEN: i32 = 16_384;

/// Upper bound on the number of properties an object literal may inline natively.
/// Larger object literals fail closed (deopt) rather than emit an unbounded store run.
const MAX_OBJECT_LITERAL_PROPS: i32 = 64;

/// A lowered callee/accessor body-unit: the compiled [`IrFunction`], its return
/// [`IrType`], the optional [`HeapMeta`] describing the returned value's heap
/// shape, and the per-[`ValueId`] heap-metadata map produced while lowering the
/// body. Shared return shape of [`Lowerer::compile_callee_body`] and
/// [`Lowerer::compile_accessor_body`].
type CompiledBody = (IrFunction, IrType, Option<HeapMeta>, HashMap<ValueId, HeapMeta>);
type CachedCalleeEntry =
    (Vec<Option<HeapMeta>>, CompiledBody, HashMap<CalleeId, IrFunction>, HashMap<CalleeId, IrType>);
type SharedCalleeBodyCache = Rc<RefCell<HashMap<(CalleeId, IrType), Vec<CachedCalleeEntry>>>>;

/// Lowers a JS `src` to a straight-line i32 [`IrFunction`], or fails closed.
///
/// # Errors
/// Returns [`LowerError::Parse`] if `src` does not parse, or
/// [`LowerError::Unsupported`] if it uses any construct outside the M1d-2 subset
/// (the caller then deopts to the interpreter).
fn lower_script_once(src: &str) -> Result<LoweredScript, LowerError> {
    let mut lowerer = Lowerer::new();
    let source = boa_engine::Source::from_bytes(src);
    let script = Parser::new(source)
        .parse_script(&boa_ast::scope::Scope::default(), &mut lowerer.interner.borrow_mut())
        .map_err(|e| LowerError::Parse(e.to_string()))?;
    lowerer.has_f64_source =
        script.statements().statements().iter().any(Lowerer::item_has_f64_source);
    lowerer.has_num_literal =
        script.statements().statements().iter().any(Lowerer::item_has_num_literal);

    let root_items = script.statements().statements();
    lowerer.const_safety =
        const_safety::ScriptConstSafety::analyze(root_items, &lowerer.interner.borrow());
    for item in root_items {
        Lowerer::pre_register_shapes_in_item(item, &lowerer.interner, root_items);
        if let StatementListItem::Declaration(decl) = item {
            match &**decl {
                Declaration::FunctionDeclaration(f) => {
                    lowerer.fn_decls.insert(f.name().sym(), FnDecl::Ordinary(f.clone()));
                }
                Declaration::GeneratorDeclaration(g) => {
                    lowerer.fn_decls.insert(g.name().sym(), FnDecl::Generator(g.clone()));
                }
                Declaration::AsyncFunctionDeclaration(af) => {
                    lowerer.fn_decls.insert(af.name().sym(), FnDecl::Async(af.clone()));
                }
                Declaration::AsyncGeneratorDeclaration(_) => {
                    return Err(LowerError::Unsupported(
                        "async generator declarations require interpreter",
                    ));
                }
                _ => {}
            }
        }
    }

    for item in script.statements().statements() {
        if lowerer.is_current_terminated() {
            break;
        }
        lowerer.lower_item(item)?;
    }
    let mut lowered = lowerer.finish()?;
    // In whole-script mode `main` takes zero external object parameters, so every `Val`/`Ptr`
    // passed into an internal helper callee was allocated inside this script attempt and is
    // discarded on any whole-script deopt bail (INV-SEFP transactional shadow semantics).
    for callee_func in lowered.callees.values_mut() {
        let ce = callee_func.entry();
        let entry_params = callee_func.block(ce).params.clone();
        for p in entry_params {
            if matches!(callee_func.value_type(p), IrType::Val | IrType::Ptr(_)) {
                callee_func.mark_transactional_shadow_param(p);
            }
        }
    }
    Ok(lowered)
}

thread_local! {
    static LAST_LOWERED_SCRIPT: RefCell<Option<(u64, String, LoweredScript)>> =
        const { RefCell::new(None) };
}

pub fn lower_script_i32(src: &str) -> Result<LoweredScript, LowerError> {
    let cur_epoch = crate::value::shape::registry_epoch();
    if let Some(hit) = LAST_LOWERED_SCRIPT.with(|cell| {
        let borrow = cell.borrow();
        borrow
            .as_ref()
            .filter(|(ep, cached_src, _)| *ep == cur_epoch && cached_src == src)
            .map(|(_, _, lowered)| lowered.clone())
    }) {
        return Ok(hit);
    }
    crate::value::shape::reset();
    for _attempt in 0..3 {
        match lower_script_once(src) {
            Ok(mut res) => {
                let empty = std::collections::HashMap::new();
                crate::jit::opt::sanitize_array_type_provenance(&mut res.func, &empty);
                for cf in res.callees.values_mut() {
                    crate::jit::opt::sanitize_array_type_provenance(cf, &empty);
                }
                let new_epoch = crate::value::shape::registry_epoch();
                LAST_LOWERED_SCRIPT.with(|cell| {
                    *cell.borrow_mut() = Some((new_epoch, src.to_string(), res.clone()));
                });
                return Ok(res);
            }
            Err(_) if crate::value::shape::take_slot_promoted() => continue,
            Err(e) => return Err(e),
        }
    }
    Err(LowerError::Unsupported("object field slot type promotion did not converge"))
}

#[derive(Debug, Clone)]
struct BreakTarget {
    label: Option<Sym>,
    block: BlockId,
    carried: Vec<Sym>,
    types: Vec<IrType>,
    metas: Vec<Option<HeapMeta>>,
    /// `Lowerer::scopes.len()` at the target boundary so `break`/`continue` from inside
    /// nested lexical `{ let ... }` blocks passes the outer binding rather than the shadow.
    scope_depth: usize,
}

/// Builds an [`IrFunction`] from a sequence of straight-line statements, tracking
/// the JS completion value and an SSA environment for `let`/`const`/assignments.
struct Lowerer {
    func: IrFunction,
    /// The block currently being appended to. Starts at the entry block and moves
    /// to loop/branch continuation blocks as control-flow constructs are lowered.
    current: BlockId,
    /// Maps a bound identifier symbol to the SSA value currently holding it.
    /// Reassignment (`x = ...`) rebinds in place (SSA-style), matching Boa's
    /// last-write-wins semantics for these effect-free programs. At a CFG merge
    /// the binding is rebound to the merge block's parameter (phi).
    env: HashMap<Sym, ValueId>,
    /// Symbols bound by `const`. Reassigning one is a runtime `TypeError` in JS,
    /// so the native lane fails closed on it and lets the interpreter throw.
    immutable: HashSet<Sym>,
    /// The script's running completion value: `Some` after a value-producing
    /// (expression) statement, `None` after a declaration (which completes empty).
    completion: Option<ValueId>,
    /// A stack of lexical scope frames (one per active block / for-loop head). Each
    /// frame records, for every `let`/`const` name it (re)binds, the prior env
    /// value (`None` if the name was previously unbound) and prior `immutable`
    /// membership, so the binding is restored when the scope ends. `var` is
    /// function-scoped and never recorded here.
    scopes: Vec<Vec<ScopeShadowEntry>>,
    /// Static metadata (length + element tag) for each natively-allocated array
    /// literal, keyed by its `Alloc` SSA `Val`, so a later `arr[i]` bracket read
    /// can mint the right bounds-check length and speculate the element type.
    array_meta: HashMap<ValueId, ArrayMeta>,
    /// Static metadata (shape_id + key→slot) for each natively-allocated object
    /// literal, keyed by its `Alloc` SSA `Val`, so a later `obj.field` dot read
    /// can emit a shape-guarded field load with the right slot index.
    object_meta: HashMap<ValueId, ObjectMeta>,
    /// Scoped per-symbol heap metadata table, saved/restored atomically with `env`.
    symbol_meta: SymbolMetaTable,
    /// Tree-structured `RopeString` metadata for strings and concatenations (`str_a + str_b`).
    string_meta: HashMap<ValueId, RopeString>,
    /// Values known to hold canonical interned static-string pointers whose exact content varies
    /// dynamically across control-flow merges (so compile-time constant folding must not fire).
    dynamic_string_meta: HashSet<ValueId>,
    string_constants: HashMap<String, ValueId>,
    /// Class constructor `ValueId`s proven trivial (no `extends`, no non-empty constructor, no
    /// instance fields/methods) that may be instantiated natively without invoking a constructor.
    trivial_class_ctors: HashSet<ValueId>,
    typed_array_meta: HashMap<ValueId, TypedArrayMeta>,
    dynamic_array_meta: HashMap<ValueId, DynamicArrayMeta>,
    dynamic_typed_array_meta: HashMap<ValueId, TypedArrayKind>,
    function_meta: HashMap<ValueId, Sym>,
    /// The interner for looking up symbol names.
    interner: Rc<RefCell<Interner>>,
    /// Pre-scanned top-level function declarations (M-CALLS P1). Keyed by the
    /// function's identifier `Sym`, stores the full AST so call-site lowering
    /// (`lower_call`) can compile the callee body on demand with specialized
    /// argument types. Only simple `function f(a, b) { ... }` declarations are
    /// registered; generators, async, and classes are rejected by `lower_item`.
    fn_decls: HashMap<Sym, FnDecl>,
    /// Accessor function declarations (`get`/`set` methods), keyed by specialized
    /// getter/setter function names for devirtualization and call-site inlining.
    accessor_fn_decls: HashMap<String, FnDecl>,
    /// P1 compiled callee body-units (M-CALLS), keyed by the specialization-aware
    /// [`CalleeId`]. Populated by `lower_call` → `compile_callee_body`; drained
    /// into `LoweredScript::callees` at the end of `lower_script_i32`.
    compiled_callees: HashMap<CalleeId, IrFunction>,
    callee_ret_types: HashMap<CalleeId, IrType>,
    callee_ret_metas: HashMap<CalleeId, Option<HeapMeta>>,
    /// Function symbols that have been inlined. Subsequent calls with
    /// different argument types use CallDirect to avoid control flow conflicts.
    inlined_fns: HashMap<boa_interner::Sym, usize>,
    coroutine_ctx: Option<ValueId>,
    coroutine_kind: Option<CoroutineKind>,
    next_state_id: u32,
    resume_dispatch: Vec<(u32, BlockId)>,
    slot_map: HashMap<Sym, (u32, IrType)>,
    /// Threaded `this` reference for accessor property inlining.
    this_val: Option<ValueId>,
    /// Whether the script or function being lowered contains any floating-point
    /// numeric literal or operation, used to promote all-zero array literals
    /// (`[0.0, 0.0]`) to `IrType::F64`.
    has_f64_source: bool,
    /// Whether actual floating-point `LiteralKind::Num` literals are present.
    has_num_literal: bool,
    /// `true` if this lowerer instance is running a discardable type-probe.
    is_probe: bool,
    global_constants: HashMap<Sym, (IrType, i64)>,
    class_static_methods: HashMap<(Sym, Sym), FnDecl>,
    class_static_fields: HashMap<(Sym, Sym), (IrType, i64)>,
    const_safety: const_safety::ScriptConstSafety,
    break_targets: Vec<BreakTarget>,
    continue_targets: Vec<BreakTarget>,
    callee_body_cache: SharedCalleeBodyCache,
    optional_scalar_meta: HashMap<ValueId, builtins_and_optional::OptionalScalarMeta>,
    /// `OpCode::Load` results produced from `maybe_holey` `new Array(len)` allocations whose
    /// runtime slot may hold `ValueTag::Undefined`; prevents `=== undefined`/`== null` folding.
    holey_loads: HashSet<ValueId>,
}

impl Lowerer {
    fn new() -> Self {
        let func = IrFunction::new();
        let current = func.entry();
        Self {
            func,
            current,
            env: HashMap::new(),
            immutable: HashSet::new(),
            completion: None,
            scopes: Vec::new(),
            array_meta: HashMap::new(),
            object_meta: HashMap::new(),
            symbol_meta: SymbolMetaTable::default(),
            string_meta: HashMap::new(),
            dynamic_string_meta: HashSet::new(),
            string_constants: HashMap::new(),
            trivial_class_ctors: HashSet::new(),
            typed_array_meta: HashMap::new(),
            dynamic_array_meta: HashMap::new(),
            dynamic_typed_array_meta: HashMap::new(),
            function_meta: HashMap::new(),
            interner: Rc::new(RefCell::new(Interner::default())),
            fn_decls: HashMap::new(),
            accessor_fn_decls: HashMap::new(),
            compiled_callees: HashMap::new(),
            callee_ret_types: HashMap::new(),
            callee_ret_metas: HashMap::new(),
            inlined_fns: HashMap::new(),
            coroutine_ctx: None,
            coroutine_kind: None,
            next_state_id: 1,
            resume_dispatch: Vec::new(),
            slot_map: HashMap::new(),
            this_val: None,
            has_f64_source: false,
            has_num_literal: false,
            is_probe: false,
            global_constants: HashMap::new(),
            class_static_methods: HashMap::new(),
            class_static_fields: HashMap::new(),
            const_safety: const_safety::ScriptConstSafety::default(),
            break_targets: Vec::new(),
            continue_targets: Vec::new(),
            callee_body_cache: Rc::new(RefCell::new(HashMap::new())),
            optional_scalar_meta: HashMap::new(),
            holey_loads: HashSet::new(),
        }
    }

    /// Clones this lowerer for a DISCARDABLE type-probe (see
    /// [`f64_widen_candidates`](Self::f64_widen_candidates)). Every field is
    /// deep-cloned so probe lowering — which mutates `func`/`env`/`scopes`/meta as
    /// it lowers the loop body straight-line — can never touch `self`; the probe's
    /// emitted IR and env side-effects are thrown away with the returned clone.
    fn clone_for_probe(&self) -> Lowerer {
        Lowerer {
            func: self.func.clone(),
            current: self.current,
            env: self.env.clone(),
            immutable: self.immutable.clone(),
            completion: self.completion,
            scopes: self.scopes.clone(),
            array_meta: self.array_meta.clone(),
            object_meta: self.object_meta.clone(),
            symbol_meta: self.symbol_meta.clone(),
            string_meta: self.string_meta.clone(),
            dynamic_string_meta: self.dynamic_string_meta.clone(),
            string_constants: self.string_constants.clone(),
            trivial_class_ctors: self.trivial_class_ctors.clone(),
            typed_array_meta: self.typed_array_meta.clone(),
            dynamic_array_meta: self.dynamic_array_meta.clone(),
            dynamic_typed_array_meta: self.dynamic_typed_array_meta.clone(),
            function_meta: self.function_meta.clone(),
            interner: self.interner.clone(),
            fn_decls: self.fn_decls.clone(),
            accessor_fn_decls: self.accessor_fn_decls.clone(),
            compiled_callees: self.compiled_callees.clone(),
            callee_ret_types: self.callee_ret_types.clone(),
            callee_ret_metas: self.callee_ret_metas.clone(),
            inlined_fns: self.inlined_fns.clone(),
            coroutine_ctx: self.coroutine_ctx,
            coroutine_kind: self.coroutine_kind,
            next_state_id: self.next_state_id,
            resume_dispatch: self.resume_dispatch.clone(),
            slot_map: self.slot_map.clone(),
            this_val: self.this_val,
            has_f64_source: self.has_f64_source,
            has_num_literal: self.has_num_literal,
            is_probe: true,
            global_constants: self.global_constants.clone(),
            class_static_methods: self.class_static_methods.clone(),
            class_static_fields: self.class_static_fields.clone(),
            const_safety: self.const_safety.clone(),
            break_targets: self.break_targets.clone(),
            continue_targets: self.continue_targets.clone(),
            callee_body_cache: Rc::clone(&self.callee_body_cache),
            optional_scalar_meta: self.optional_scalar_meta.clone(),
            holey_loads: self.holey_loads.clone(),
        }
    }

    /// Consumes the builder, wiring the completion value into the entry block's
    /// `Return` terminator. Fails closed if the script has no value completion
    /// (e.g. it ends in a declaration), so such programs deopt to the interpreter.
    fn finish(mut self) -> Result<LoweredScript, LowerError> {
        let ret = match self.completion {
            Some(val) => {
                if self.function_meta.contains_key(&val) {
                    return Err(LowerError::Unsupported("function declaration read as value"));
                }
                if self.optional_scalar_meta.contains_key(&val) {
                    return Err(LowerError::Unsupported(
                        "dynamic optional-chained scalar union completion requires interpreter",
                    ));
                }
                val
            }
            None => self.func.get_or_create_const_undefined(),
        };
        let exit = self.current;
        self.func.set_terminator(exit, Terminator::Return { value: Some(ret) });
        // M-types #5 structural post-condition: every node we built must carry
        // operands whose types match the op's SSOT signature. This holds by
        // construction (type-carrying builders + f64 coercion + token-gated memory
        // builders), so it never fires on valid IR; it turns a hypothetical lowering
        // bug that fabricates a mistyped node into a loud panic instead of a silent
        // miscompile. Compiled out entirely in release (zero cost).
        #[cfg(debug_assertions)]
        if let Err(e) = self.func.verify_operand_types() {
            panic!("lowered IR failed operand-type verification: {e:?}");
        }
        let (is_async_promise, async_promise_inner_ty) =
            self.detect_async_promise_completion(ret)?;

        Ok(LoweredScript {
            func: self.func,
            ret,
            callees: self.compiled_callees,
            is_async_promise,
            async_promise_inner_ty,
        })
    }

    fn detect_async_promise_completion(
        &self,
        ret: ValueId,
    ) -> Result<(bool, Option<IrType>), LowerError> {
        let mut inner_ty = None;
        if let Some(n) = self.func.node(ret) {
            if n.op == OpCode::AsyncResolve {
                inner_ty = Some(self.func.value_type(n.operands()[0]));
            }
        }
        if inner_ty.is_none() {
            if let Some(CalleeRef::Direct { callee_id, .. }) = self.func.callee_ref(ret) {
                if let Some(callee_func) = self.compiled_callees.get(callee_id) {
                    let mut saw_async = false;
                    for b in callee_func.blocks() {
                        if let Terminator::Return { value: Some(v) } = b.term {
                            if let Some(n) = callee_func.node(v) {
                                if n.op == OpCode::AsyncResolve {
                                    let ty = callee_func.value_type(n.operands()[0]);
                                    if let Some(prev) = inner_ty {
                                        if prev != ty {
                                            return Err(LowerError::Unsupported(
                                                "inconsistent async resolve inner types",
                                            ));
                                        }
                                    } else {
                                        inner_ty = Some(ty);
                                    }
                                    saw_async = true;
                                }
                            }
                        }
                    }
                    if !saw_async {
                        inner_ty = None;
                    }
                }
            }
        }
        if let Some(ty) = inner_ty {
            if !matches!(ty, IrType::I32 | IrType::F64) {
                return Err(LowerError::Unsupported(
                    "async promise resolution of non-numeric value requires interpreter",
                ));
            }
            return Ok((true, Some(ty)));
        }
        Ok((false, None))
    }

    pub(super) fn is_current_terminated(&self) -> bool {
        !matches!(self.func.block(self.current).term, Terminator::Return { value: None })
    }

    pub(super) fn sync_symbol_meta_from_val(&mut self, sym: Sym, val: ValueId) {
        let is_non_nullish_heap = matches!(self.func.value_type(val), IrType::Val | IrType::Ptr(_))
            && !matches!(
                self.func.node(val).map(|n| n.op),
                Some(OpCode::ConstNull | OpCode::ConstUndefined)
            );
        let meta = if is_non_nullish_heap { self.heap_meta_of(val) } else { None };
        self.symbol_meta.set(sym, meta);
    }

    fn lower_item(&mut self, item: &StatementListItem) -> Result<(), LowerError> {
        match item {
            StatementListItem::Statement(stmt) => self.lower_statement(stmt),
            StatementListItem::Declaration(decl) => match &**decl {
                Declaration::Lexical(lex) => {
                    self.lower_lexical(lex)?;
                    self.completion = None;
                    Ok(())
                }
                Declaration::FunctionDeclaration(_)
                | Declaration::GeneratorDeclaration(_)
                | Declaration::AsyncFunctionDeclaration(_) => {
                    self.completion = None;
                    Ok(())
                }
                Declaration::AsyncGeneratorDeclaration(_) => {
                    Err(LowerError::Unsupported("async generator declarations require interpreter"))
                }
                Declaration::ClassDeclaration(c) => {
                    let ctor_val = self.lower_class(c)?;
                    let sym = c.name().sym();
                    self.env.insert(sym, ctor_val);
                    self.sync_symbol_meta_from_val(sym, ctor_val);
                    self.completion = None;
                    Ok(())
                }
            },
        }
    }

    /// Lowers a single statement, updating the completion value and, for control
    /// flow, the current block. Anything outside the integer subset fails closed.
    fn lower_statement(&mut self, stmt: &Statement) -> Result<(), LowerError> {
        self.lower_statement_with_label(stmt, None)
    }

    fn lower_block_statement(
        &mut self,
        block: &boa_ast::statement::Block,
        label: Option<Sym>,
    ) -> Result<(), LowerError> {
        if let Some(lbl) = label {
            let exit_block = self.func.add_block();
            let carried = self.carried_vars();
            let carried_types = self.carried_types(&carried);
            let carried_metas = self.carried_metas(&carried);
            let exit_params = self.add_carried_params(exit_block, &carried_types, &carried_metas);
            self.break_targets.push(BreakTarget {
                label: Some(lbl),
                block: exit_block,
                carried: carried.clone(),
                types: carried_types.clone(),
                metas: carried_metas.clone(),
                scope_depth: self.scopes.len(),
            });
            self.scopes.push(Vec::new());
            for item in block.statement_list().statements() {
                if self.is_current_terminated() {
                    break;
                }
                self.lower_item(item)?;
            }
            self.pop_scope();
            self.break_targets.pop();
            if !self.is_current_terminated() {
                let out_args = self.edge_args(&carried, &carried_types, &carried_metas)?;
                self.func.set_terminator(
                    self.current,
                    Terminator::Jump { target: exit_block, args: out_args },
                );
            }
            self.current = exit_block;
            self.rebind(&carried, &exit_params);
            Ok(())
        } else {
            self.scopes.push(Vec::new());
            for item in block.statement_list().statements() {
                if self.is_current_terminated() {
                    break;
                }
                self.lower_item(item)?;
            }
            self.pop_scope();
            Ok(())
        }
    }

    fn lower_break_or_continue(
        &mut self,
        label: Option<Sym>,
        is_break: bool,
    ) -> Result<(), LowerError> {
        if self.is_probe {
            return Ok(());
        }
        let targets = if is_break { &self.break_targets } else { &self.continue_targets };
        let target_opt = if let Some(lbl) = label {
            targets.iter().rev().find(|t| t.label == Some(lbl)).cloned()
        } else {
            targets.last().cloned()
        };
        if let Some(target_info) = target_opt {
            let args = self.edge_args_at_scope_depth(
                &target_info.carried,
                &target_info.types,
                &target_info.metas,
                target_info.scope_depth,
            )?;
            self.func
                .set_terminator(self.current, Terminator::Jump { target: target_info.block, args });
            self.completion = None;
            Ok(())
        } else if is_break {
            Err(LowerError::Unsupported("break statement outside target scope"))
        } else {
            Err(LowerError::Unsupported("continue statement outside loop scope"))
        }
    }

    fn lower_statement_with_label(
        &mut self,
        stmt: &Statement,
        label: Option<Sym>,
    ) -> Result<(), LowerError> {
        match stmt {
            Statement::Empty => Ok(()),
            Statement::Expression(expr) => {
                self.completion = Some(self.lower_expr(expr)?);
                Ok(())
            }
            Statement::Var(var_decl) => {
                self.lower_var(var_decl)?;
                // A declaration completes with an empty value.
                self.completion = None;
                Ok(())
            }
            Statement::Block(block) => self.lower_block_statement(block, label),
            Statement::ForLoop(for_loop) => {
                self.lower_for(for_loop, label)?;
                self.completion = None;
                Ok(())
            }
            Statement::WhileLoop(while_loop) => {
                self.lower_while(while_loop, label)?;
                self.completion = None;
                Ok(())
            }
            Statement::DoWhileLoop(do_while_loop) => {
                self.lower_do_while(do_while_loop, label)?;
                self.completion = None;
                Ok(())
            }
            Statement::ForInLoop(for_in) => {
                self.lower_for_in(for_in, label)?;
                self.completion = None;
                Ok(())
            }
            Statement::ForOfLoop(for_of) => {
                self.lower_for_of(for_of, label)?;
                self.completion = None;
                Ok(())
            }
            Statement::If(if_stmt) => {
                self.lower_if(if_stmt)?;
                self.completion = None;
                Ok(())
            }
            Statement::Switch(switch_stmt) => {
                self.lower_switch(switch_stmt, label)?;
                self.completion = None;
                Ok(())
            }
            Statement::Try(_) => Err(LowerError::Unsupported("try-catch exception handling")),
            Statement::Throw(_) => Err(LowerError::Unsupported("throw statement")),
            Statement::Labelled(labelled) => {
                let lbl = labelled.label();
                match labelled.item() {
                    boa_ast::statement::LabelledItem::Statement(inner_stmt) => {
                        self.lower_statement_with_label(inner_stmt, Some(lbl))
                    }
                    boa_ast::statement::LabelledItem::FunctionDeclaration(_) => {
                        Err(LowerError::Unsupported("labelled function declaration"))
                    }
                }
            }
            // P1 M-CALLS: `return <expr>;` in a callee body.
            Statement::Return(ret_stmt) => {
                let val = match ret_stmt.target() {
                    Some(expr) => self.lower_expr(expr)?,
                    None => self.func.get_or_create_const_undefined(),
                };
                if self.optional_scalar_meta.contains_key(&val) {
                    return Err(LowerError::Unsupported(
                        "return of optional-chained scalar union requires interpreter",
                    ));
                }
                self.completion = Some(val);
                self.func.set_terminator(self.current, Terminator::Return { value: Some(val) });
                Ok(())
            }
            Statement::Break(break_stmt) => self.lower_break_or_continue(break_stmt.label(), true),
            Statement::Continue(continue_stmt) => {
                self.lower_break_or_continue(continue_stmt.label(), false)
            }

            _ => Err(LowerError::Unsupported("unsupported statement")),
        }
    }

    /// Lowers `let`/`const` bindings: each initializer must be a supported i32
    /// expression, and the bound name enters the SSA environment.
    fn lower_lexical(
        &mut self,
        lex: &boa_ast::declaration::LexicalDeclaration,
    ) -> Result<(), LowerError> {
        let (bindings, is_const) = match lex {
            boa_ast::declaration::LexicalDeclaration::Const(list) => (list, true),
            boa_ast::declaration::LexicalDeclaration::Let(list) => (list, false),
            boa_ast::declaration::LexicalDeclaration::Using(_)
            | boa_ast::declaration::LexicalDeclaration::AwaitUsing(_) => {
                return Err(LowerError::Unsupported(
                    "using/await using resource declarations are not lowered to native IR",
                ));
            }
        };
        for var in bindings.as_ref() {
            let init = var.init().ok_or(LowerError::Unsupported("uninitialized binding"))?;
            let value = self.lower_expr(init)?;
            match var.binding() {
                Binding::Identifier(ident) => {
                    if !self.is_native_binding_value(value) {
                        return Err(LowerError::Unsupported(
                            "lexical initializer is not a native scalar or array",
                        ));
                    }
                    let sym = ident.sym();
                    self.record_shadow(sym);
                    self.env.insert(sym, value);
                    self.sync_symbol_meta_from_val(sym, value);
                    if is_const {
                        self.record_global_const_if_top_level(sym, value);
                        self.immutable.insert(sym);
                    } else {
                        // A `let` that shadows an outer `const` must not stay immutable.
                        self.immutable.remove(&sym);
                    }
                }
                Binding::Pattern(pat) => {
                    self.lower_pattern_binding(pat, value, is_const)?;
                }
            }
        }
        Ok(())
    }

    fn record_global_const_if_top_level(&mut self, sym: Sym, val: ValueId) {
        if self.scopes.is_empty() && self.const_safety.can_fold_global_const(sym) {
            if let Some(node) = self.func.node(val) {
                match &node.operands {
                    crate::jit::ir::Operands::ConstI32(c) => {
                        self.global_constants.insert(sym, (IrType::I32, *c as i64));
                    }
                    crate::jit::ir::Operands::ConstF64(f) => {
                        self.global_constants.insert(sym, (IrType::F64, f.to_bits() as i64));
                    }
                    _ => {}
                }
            }
        }
    }

    /// Records, in the innermost lexical scope, the prior binding of a `let`/`const`
    /// name about to be (re)bound, so [`pop_scope`](Self::pop_scope) can restore it
    /// atomically (env + immutable + symbol_meta) when the scope ends.
    fn record_shadow(&mut self, sym: Sym) {
        let prev_val = self.env.get(&sym).copied();
        let prev_immutable = self.immutable.contains(&sym);
        let prev_meta = self.symbol_meta.get(&sym).cloned();
        if let Some(frame) = self.scopes.last_mut() {
            if !frame.iter().any(|e| e.sym == sym) {
                frame.push(ScopeShadowEntry { sym, prev_val, prev_immutable, prev_meta });
            }
        }
    }

    /// Ends the innermost lexical scope, restoring every `let`/`const` name it
    /// (re)bound to its prior env value, `immutable` membership, and `symbol_meta`.
    fn pop_scope(&mut self) {
        let Some(frame) = self.scopes.pop() else {
            return;
        };
        for entry in frame.into_iter().rev() {
            match entry.prev_val {
                Some(v) => {
                    self.env.insert(entry.sym, v);
                }
                None => {
                    self.env.remove(&entry.sym);
                }
            }
            if entry.prev_immutable {
                self.immutable.insert(entry.sym);
            } else {
                self.immutable.remove(&entry.sym);
            }
            self.symbol_meta.set(entry.sym, entry.prev_meta);
        }
    }

    /// Lowers a `var` declaration (function-scoped, mutable). Each initializer must
    /// be a supported i32 expression; the bound name enters the SSA environment.
    fn lower_var(&mut self, var_decl: &VarDeclaration) -> Result<(), LowerError> {
        for var in var_decl.0.as_ref() {
            let init = var.init().ok_or(LowerError::Unsupported("uninitialized var binding"))?;
            let value = self.lower_expr(init)?;
            match var.binding() {
                Binding::Identifier(ident) => {
                    if !self.is_native_binding_value(value) {
                        return Err(LowerError::Unsupported(
                            "var initializer is not a native scalar or array",
                        ));
                    }
                    let sym = ident.sym();
                    self.env.insert(sym, value);
                    self.sync_symbol_meta_from_val(sym, value);
                }
                Binding::Pattern(pat) => {
                    self.lower_pattern_binding(pat, value, false)?;
                }
            }
        }
        Ok(())
    }
}

/// The single scalar element type an array literal's element types collapse to,
/// or `None` if they are not a native-ownable homogeneous scalar shape. All-bool
/// stays bool; any numeric mix (i32 and/or f64) widens to the widest numeric (f64
/// if any f64 is present, else i32); a bool mixed with a number, or any non-scalar
/// (`Val`/`Ptr`) element, is not representable and returns `None`. An empty
/// literal returns [`IrType::I32`] (a benign default: every read OOB-bails).
fn common_elem_type(types: &[IrType]) -> Option<IrType> {
    let mut has_i32 = false;
    let mut has_f64 = false;
    let mut has_bool = false;
    let mut has_val = false;
    for ty in types {
        match ty {
            IrType::I32 => has_i32 = true,
            IrType::F64 => has_f64 = true,
            IrType::Bool => has_bool = true,
            IrType::Val | IrType::Ptr(_) => has_val = true,
        }
    }
    if has_val {
        return Some(IrType::Val);
    }
    match (has_bool, has_i32 || has_f64) {
        (true, true) => None, // bool mixed with a number: not homogeneous.
        (true, false) => Some(IrType::Bool),
        (false, _) if has_f64 => Some(IrType::F64),
        (false, _) => Some(IrType::I32), // all-i32, or empty (benign default).
    }
}

mod arithmetic_and_bitwise;
mod assignments_and_collections;
mod ast_type_analysis;
mod builtins_and_optional;
mod calls_and_inlining;
mod comparisons_and_select;
mod const_safety;
mod control_flow_and_async;
mod fn_entry;
pub use fn_entry::{lower_function_entry, FnEntryParamSpec};
mod heap_meta;
use heap_meta::*;
mod loops;
mod property_and_classes;
#[cfg(test)]
mod tests_collections;
#[cfg(test)]
mod tests_core;
