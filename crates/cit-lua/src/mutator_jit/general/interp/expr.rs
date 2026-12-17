//! Expression, operator, table-constructor, and call evaluation for [`super`].

use super::super::metatables::{jit_gen_closure_new, jit_gen_get_global_env};
use super::super::runtime::{
    ctx_and_arena, jit_gen_arith, jit_gen_bitop, jit_gen_box_int, jit_gen_buf_get, jit_gen_call,
    jit_gen_call_reg, jit_gen_cmp, jit_gen_concat, jit_gen_get_buf, jit_gen_get_multi_ret,
    jit_gen_push_arg, jit_gen_table_get, jit_gen_table_new, jit_gen_table_set, jit_gen_unary,
    jit_gen_upval_get, jit_gen_vararg_first,
};
use super::super::runtime_builtins::{
    jit_gen_builtin_call, jit_gen_builtin_call_reg, GeneralBuiltin,
};
use super::super::utf8_lib::{
    jit_gen_push_multirets, jit_gen_push_varargs, jit_gen_table_append_multirets,
    jit_gen_table_append_varargs,
};
use super::super::{
    decode_tag, encode_f64, encode_inline_int, fits_inline_int, is_truthy, make_tagged,
    GeneralExpr, DYN_FALSE, DYN_NIL, DYN_TRUE, KIND_BOXED_INT, KIND_CLOSURE, KIND_STR, KIND_TABLE,
    KIND_THREAD, KIND_USERDATA,
};
use super::{clear_multi_rets_flag, ctx_aborted, is_multi_val_expr, InterpFrame};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::JitMutatorContext;

#[inline]
fn is_heap_gc_val(val: u64) -> bool {
    matches!(
        decode_tag(val),
        Some((
            KIND_STR | KIND_TABLE | KIND_CLOSURE | KIND_THREAD | KIND_USERDATA | KIND_BOXED_INT,
            _
        ))
    )
}

/// RAII scope rooting intermediate expression values in `arena.gc_state.c_temp_args` so a
/// mid-expression `collectgarbage()` in a later sub-expression cannot sweep live temporaries.
pub(super) struct TempRootScope {
    ctx_ptr: *mut JitMutatorContext,
    saved_len: usize,
    pushed: bool,
}

impl TempRootScope {
    #[inline]
    pub(super) fn new(ctx_ptr: *mut JitMutatorContext) -> Self {
        Self { ctx_ptr, saved_len: 0, pushed: false }
    }

    #[inline]
    pub(super) fn root(&mut self, val: u64) {
        if !is_heap_gc_val(val) {
            return;
        }
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(self.ctx_ptr) } {
            if !self.pushed {
                self.saved_len = arena.gc_state.c_temp_args.len();
                self.pushed = true;
            }
            arena.gc_state.c_temp_args.push(val);
        }
    }
}

impl Drop for TempRootScope {
    #[inline]
    fn drop(&mut self) {
        if !self.pushed {
            return;
        }
        // SAFETY: `ctx_ptr` remains valid while unwinding this expression evaluation frame.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(self.ctx_ptr) } {
            if arena.gc_state.c_temp_args.len() > self.saved_len {
                arena.gc_state.c_temp_args.truncate(self.saved_len);
            }
        }
    }
}

pub(super) fn eval_expr(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    expr: &GeneralExpr,
) -> u64 {
    match expr {
        GeneralExpr::Nil => DYN_NIL,
        GeneralExpr::Bool(b) => {
            if *b {
                DYN_TRUE
            } else {
                DYN_FALSE
            }
        }
        GeneralExpr::Int(i) => {
            if fits_inline_int(*i) {
                encode_inline_int(*i)
            } else {
                jit_gen_box_int(ctx_ptr, *i)
            }
        }
        GeneralExpr::FloatBits(bits) => encode_f64(f64::from_bits(*bits)),
        GeneralExpr::ConstStr(sid) => make_tagged(KIND_STR, *sid),
        GeneralExpr::Var(v) => frame.get_var(*v as usize),
        GeneralExpr::Upval(u) => jit_gen_upval_get(ctx_ptr, u64::from(*u)),
        GeneralExpr::GetBuf => jit_gen_get_buf(ctx_ptr),
        GeneralExpr::GetMaxSize => {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            let ms = unsafe { ctx_ptr.as_ref().map_or(0, |c| c.max_size as i64) };
            jit_gen_box_int(ctx_ptr, ms)
        }
        GeneralExpr::GetGlobalEnv => jit_gen_get_global_env(ctx_ptr),
        GeneralExpr::VarargFirst => jit_gen_vararg_first(ctx_ptr, u64::from(frame.num_params)),
        GeneralExpr::SingleVal(inner) => {
            let v = eval_expr(ctx_ptr, frame, inner);
            clear_multi_rets_flag(ctx_ptr);
            v
        }
        GeneralExpr::ClosureNew { proto_id } => jit_gen_closure_new(ctx_ptr, u64::from(*proto_id)),
        GeneralExpr::TableNew { array_items, map_items } => {
            eval_table_new_expr(ctx_ptr, frame, array_items, map_items)
        }
        GeneralExpr::TableGet { table, key } => {
            if matches!(table.as_ref(), GeneralExpr::GetBuf) {
                let k = eval_expr(ctx_ptr, frame, key);
                if ctx_aborted(ctx_ptr) {
                    return DYN_NIL;
                }
                jit_gen_buf_get(ctx_ptr, k)
            } else {
                let mut roots = TempRootScope::new(ctx_ptr);
                let t = eval_expr(ctx_ptr, frame, table);
                if ctx_aborted(ctx_ptr) {
                    return DYN_NIL;
                }
                roots.root(t);
                let k = eval_expr(ctx_ptr, frame, key);
                if ctx_aborted(ctx_ptr) {
                    return DYN_NIL;
                }
                jit_gen_table_get(ctx_ptr, t, k)
            }
        }
        GeneralExpr::Unary { op, expr: inner } => {
            let v = eval_expr(ctx_ptr, frame, inner);
            if ctx_aborted(ctx_ptr) {
                return DYN_NIL;
            }
            match op {
                LuaTok::KwNot => {
                    if is_truthy(v) {
                        DYN_FALSE
                    } else {
                        DYN_TRUE
                    }
                }
                LuaTok::Minus => jit_gen_unary(ctx_ptr, 0, v),
                LuaTok::Tilde => jit_gen_unary(ctx_ptr, 1, v),
                LuaTok::Hash => jit_gen_unary(ctx_ptr, 2, v),
                _ => DYN_NIL,
            }
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            let res = eval_binary_expr(ctx_ptr, frame, op, lhs, rhs);
            if ctx_aborted(ctx_ptr) {
                annotate_binary_error_expr(ctx_ptr, lhs, rhs);
            }
            res
        }
        GeneralExpr::Call { callee, args } => eval_call_expr(ctx_ptr, frame, callee, args),
        GeneralExpr::BuiltinCall { name, args } => {
            eval_builtin_call_expr(ctx_ptr, frame, name, args)
        }
        GeneralExpr::GetMultiRet(idx) => jit_gen_get_multi_ret(ctx_ptr, u64::from(*idx)),
    }
}

#[inline(never)]
#[cold]
fn annotate_binary_error_expr(
    ctx_ptr: *mut JitMutatorContext,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    const F2I_SUFFIX: &str = "number has no integer representation";
    if !arena.dynamic_error.ends_with(F2I_SUFFIX) {
        return;
    }
    let field_label = [lhs, rhs].iter().find_map(|e| match e {
        GeneralExpr::TableGet { table, key } => {
            let GeneralExpr::ConstStr(sid) = key.as_ref() else {
                return None;
            };
            let key_bytes = arena.try_str_bytes(*sid)?;
            let key_str = core::str::from_utf8(key_bytes).ok()?;
            let kind =
                if matches!(table.as_ref(), GeneralExpr::GetGlobalEnv | GeneralExpr::Upval(_)) {
                    "global"
                } else {
                    "field"
                };
            Some(format!("{kind} '{key_str}'"))
        }
        _ => None,
    });
    if let Some(lbl) = field_label {
        let prefix_len = arena.dynamic_error.len() - F2I_SUFFIX.len();
        let mut updated = String::from(&arena.dynamic_error[..prefix_len]);
        updated.push_str(&format!("number ({lbl}) has no integer representation"));
        let boxed = arena.alloc_bytes(updated.as_bytes());
        arena.dynamic_error = updated;
        arena.dynamic_error_val = Some(boxed);
    }
}

#[inline(never)]
fn eval_table_new_expr(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    array_items: &[GeneralExpr],
    map_items: &[(GeneralExpr, GeneralExpr)],
) -> u64 {
    let mut roots = TempRootScope::new(ctx_ptr);
    let t = jit_gen_table_new(ctx_ptr);
    if ctx_aborted(ctx_ptr) {
        return DYN_NIL;
    }
    roots.root(t);
    let last_idx = array_items.len().saturating_sub(1);
    for (idx, item) in array_items.iter().enumerate() {
        let v = eval_expr(ctx_ptr, frame, item);
        if ctx_aborted(ctx_ptr) {
            return DYN_NIL;
        }
        if idx == last_idx && matches!(item, GeneralExpr::VarargFirst) {
            jit_gen_table_append_varargs(ctx_ptr, t, (idx + 1) as u64, u64::from(frame.num_params));
        } else if idx == last_idx && is_multi_val_expr(item) {
            jit_gen_table_append_multirets(ctx_ptr, t, (idx + 1) as u64, v);
        } else {
            jit_gen_table_set(ctx_ptr, t, encode_inline_int((idx + 1) as i64), v);
        }
        if ctx_aborted(ctx_ptr) {
            return DYN_NIL;
        }
    }
    for (k_e, v_e) in map_items {
        let mut kv_roots = TempRootScope::new(ctx_ptr);
        let k = eval_expr(ctx_ptr, frame, k_e);
        if ctx_aborted(ctx_ptr) {
            return DYN_NIL;
        }
        kv_roots.root(k);
        let v = eval_expr(ctx_ptr, frame, v_e);
        if ctx_aborted(ctx_ptr) {
            return DYN_NIL;
        }
        jit_gen_table_set(ctx_ptr, t, k, v);
        if ctx_aborted(ctx_ptr) {
            return DYN_NIL;
        }
    }
    t
}

fn eval_binary_expr(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> u64 {
    if matches!(op, LuaTok::KwAnd) {
        let l = eval_expr(ctx_ptr, frame, lhs);
        if ctx_aborted(ctx_ptr) || !is_truthy(l) {
            return l;
        }
        return eval_expr(ctx_ptr, frame, rhs);
    }
    if matches!(op, LuaTok::KwOr) {
        let l = eval_expr(ctx_ptr, frame, lhs);
        if ctx_aborted(ctx_ptr) || is_truthy(l) {
            return l;
        }
        return eval_expr(ctx_ptr, frame, rhs);
    }
    let mut roots = TempRootScope::new(ctx_ptr);
    let l = eval_expr(ctx_ptr, frame, lhs);
    if ctx_aborted(ctx_ptr) {
        return DYN_NIL;
    }
    roots.root(l);
    let r = eval_expr(ctx_ptr, frame, rhs);
    if ctx_aborted(ctx_ptr) {
        return DYN_NIL;
    }
    roots.root(r);
    match op {
        LuaTok::Plus => jit_gen_arith(ctx_ptr, 0, l, r),
        LuaTok::Minus => jit_gen_arith(ctx_ptr, 1, l, r),
        LuaTok::Star => jit_gen_arith(ctx_ptr, 2, l, r),
        LuaTok::Slash => jit_gen_arith(ctx_ptr, 3, l, r),
        LuaTok::FloorDiv => jit_gen_arith(ctx_ptr, 4, l, r),
        LuaTok::Percent => jit_gen_arith(ctx_ptr, 5, l, r),
        LuaTok::Caret => jit_gen_arith(ctx_ptr, 6, l, r),
        LuaTok::Amp => jit_gen_bitop(ctx_ptr, 0, l, r),
        LuaTok::Pipe => jit_gen_bitop(ctx_ptr, 1, l, r),
        LuaTok::Tilde => jit_gen_bitop(ctx_ptr, 2, l, r),
        LuaTok::Shl => jit_gen_bitop(ctx_ptr, 3, l, r),
        LuaTok::Shr => jit_gen_bitop(ctx_ptr, 4, l, r),
        LuaTok::EqEq => jit_gen_cmp(ctx_ptr, 0, l, r),
        LuaTok::TildeEq => jit_gen_cmp(ctx_ptr, 1, l, r),
        LuaTok::Lt => jit_gen_cmp(ctx_ptr, 2, l, r),
        LuaTok::LtEq => jit_gen_cmp(ctx_ptr, 3, l, r),
        LuaTok::Gt => jit_gen_cmp(ctx_ptr, 4, l, r),
        LuaTok::GtEq => jit_gen_cmp(ctx_ptr, 5, l, r),
        LuaTok::Concat => jit_gen_concat(ctx_ptr, l, r),
        _ => DYN_NIL,
    }
}

fn truncate_call_args(ctx_ptr: *mut JitMutatorContext, args_base: usize) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.call_args.truncate(args_base);
    }
}

#[inline(never)]
pub(super) fn push_call_args(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    args: &[GeneralExpr],
) -> Option<u64> {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let args_base = unsafe { ctx_and_arena(ctx_ptr) }.map_or(0, |(_, _, a)| a.call_args.len());
    let last_idx = args.len().saturating_sub(1);
    let mut total = 0u64;
    for (idx, a) in args.iter().enumerate() {
        if idx == last_idx && matches!(a, GeneralExpr::VarargFirst) {
            total += jit_gen_push_varargs(ctx_ptr, u64::from(frame.num_params));
            if ctx_aborted(ctx_ptr) {
                truncate_call_args(ctx_ptr, args_base);
                return None;
            }
        } else {
            let v = eval_expr(ctx_ptr, frame, a);
            if ctx_aborted(ctx_ptr) {
                truncate_call_args(ctx_ptr, args_base);
                return None;
            }
            if idx == last_idx && is_multi_val_expr(a) {
                total += jit_gen_push_multirets(ctx_ptr, v);
            } else {
                jit_gen_push_arg(ctx_ptr, v);
                total += 1;
            }
            if ctx_aborted(ctx_ptr) {
                truncate_call_args(ctx_ptr, args_base);
                return None;
            }
        }
    }
    Some(total)
}

fn eval_call_expr(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    callee: &GeneralExpr,
    args: &[GeneralExpr],
) -> u64 {
    let mut roots = TempRootScope::new(ctx_ptr);
    let c = eval_expr(ctx_ptr, frame, callee);
    if ctx_aborted(ctx_ptr) {
        return DYN_NIL;
    }
    roots.root(c);
    let has_multi_tail = args.last().is_some_and(is_multi_val_expr);
    if args.len() <= 3 && !has_multi_tail {
        let mut r = [DYN_NIL; 3];
        for (i, a) in args.iter().enumerate() {
            r[i] = eval_expr(ctx_ptr, frame, a);
            if ctx_aborted(ctx_ptr) {
                return DYN_NIL;
            }
            roots.root(r[i]);
        }
        return jit_gen_call_reg(ctx_ptr, c, args.len() as u64, r[0], r[1], r[2]);
    }
    let Some(nargs) = push_call_args(ctx_ptr, frame, args) else {
        return DYN_NIL;
    };
    jit_gen_call(ctx_ptr, c, nargs)
}

#[inline(never)]
fn eval_builtin_call_expr(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    name: &str,
    args: &[GeneralExpr],
) -> u64 {
    let Some(bid) = GeneralBuiltin::from_name(name) else {
        return DYN_NIL;
    };
    let bid_u64 = bid as u64;
    let needs_stack = matches!(bid, GeneralBuiltin::Pcall | GeneralBuiltin::Xpcall)
        || args.len() > 4
        || args.last().is_some_and(is_multi_val_expr);
    if !needs_stack {
        let mut roots = TempRootScope::new(ctx_ptr);
        let mut r = [DYN_NIL; 4];
        for (i, a) in args.iter().enumerate() {
            r[i] = eval_expr(ctx_ptr, frame, a);
            if ctx_aborted(ctx_ptr) {
                return DYN_NIL;
            }
            roots.root(r[i]);
        }
        let packed = ((args.len() as u64) << 32) | (bid_u64 & 0xFFFF_FFFF);
        return jit_gen_builtin_call_reg(ctx_ptr, packed, r[0], r[1], r[2], r[3]);
    }
    let Some(nargs) = push_call_args(ctx_ptr, frame, args) else {
        return DYN_NIL;
    };
    jit_gen_builtin_call(ctx_ptr, bid_u64, nargs)
}
