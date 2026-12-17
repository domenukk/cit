//! Amortized $O(N)$ loop-carried string concatenation (`s = s .. chunk`) for Tier-B Lua 5.4.
//!
//! Identifies non-captured local variables updated inside a loop via `s = s .. rhs` (or
//! `s = s .. a .. b`) whose intermediate values never escape into another variable, table,
//! upvalue, buffer, or function call, and lowers those updates to [`jit_gen_concat_inplace`] /
//! [`jit_gen_concat2_inplace`]. Preserves 100% ISO Lua 5.4 string immutability across pre-loop
//! aliases, post-loop reads, self-concat (`s = s .. s`), and `__concat` metamethod fallbacks.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Value,
};
use cranelift_frontend::{FunctionBuilder, Variable};

use super::super::fast_types::{JitStrDesc, INVALID_CACHE_TAG, STR_TAG_HI_S};
use super::super::metatables::{jit_gen_concat2_inplace, jit_gen_concat_inplace};
use super::super::{GeneralAssignTarget, GeneralExpr, GeneralStmt};
use super::{check_abort_status, emit_call_ret, lower_expr, GenClifState};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

const MAX_INLINE_APPEND_BYTES: usize = 32;

#[derive(Clone, Copy, Default)]
struct VarConcatScan {
    has_self_append: bool,
    disqualified: bool,
}

fn stmts_contain_label(stmts: &[GeneralStmt]) -> bool {
    stmts.iter().any(|s| match s {
        GeneralStmt::Label(_) => true,
        GeneralStmt::If { then_body, else_body, .. } => {
            stmts_contain_label(then_body) || stmts_contain_label(else_body)
        }
        GeneralStmt::While { body, .. }
        | GeneralStmt::RepeatUntil { body, .. }
        | GeneralStmt::ForRange { body, .. }
        | GeneralStmt::ForIn { body, .. }
        | GeneralStmt::IfPreambleNotHydrated(body) => stmts_contain_label(body),
        _ => false,
    })
}

fn mark_all_vars_disqualified(expr: &GeneralExpr, scan: &mut [VarConcatScan]) {
    match expr {
        GeneralExpr::Var(v) => {
            if let Some(slot) = scan.get_mut(*v as usize) {
                slot.disqualified = true;
            }
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            mark_all_vars_disqualified(inner, scan);
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            mark_all_vars_disqualified(lhs, scan);
            mark_all_vars_disqualified(rhs, scan);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for a in array_items {
                mark_all_vars_disqualified(a, scan);
            }
            for (k, v) in map_items {
                mark_all_vars_disqualified(k, scan);
                mark_all_vars_disqualified(v, scan);
            }
        }
        GeneralExpr::TableGet { table, key } => {
            mark_all_vars_disqualified(table, scan);
            mark_all_vars_disqualified(key, scan);
        }
        GeneralExpr::Call { callee, args } => {
            mark_all_vars_disqualified(callee, scan);
            for a in args {
                mark_all_vars_disqualified(a, scan);
            }
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            for a in args {
                mark_all_vars_disqualified(a, scan);
            }
        }
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::Upval(_)
        | GeneralExpr::GetBuf
        | GeneralExpr::GetMaxSize
        | GeneralExpr::GetGlobalEnv
        | GeneralExpr::VarargFirst
        | GeneralExpr::ClosureNew { .. }
        | GeneralExpr::GetMultiRet(_) => {}
    }
}

/// Scan an expression allowing only non-aliasing read-only queries (`#s`, `string.len(s)`,
/// `string.byte(s, ...)`, `s == x`, `s ~= x`); any other `Var(v)` marks `v` disqualified.
fn scan_non_escaping_read(expr: &GeneralExpr, scan: &mut [VarConcatScan]) {
    match expr {
        GeneralExpr::Unary { op: LuaTok::Hash, expr: inner }
            if matches!(inner.as_ref(), GeneralExpr::Var(_)) => {}
        GeneralExpr::SingleVal(inner) => scan_non_escaping_read(inner, scan),
        GeneralExpr::Unary { op: LuaTok::KwNot, expr: inner } => {
            scan_non_escaping_read(inner, scan)
        }
        GeneralExpr::Binary { op: LuaTok::EqEq | LuaTok::TildeEq, lhs, rhs } => {
            if !matches!(lhs.as_ref(), GeneralExpr::Var(_)) {
                scan_non_escaping_read(lhs, scan);
            }
            if !matches!(rhs.as_ref(), GeneralExpr::Var(_)) {
                scan_non_escaping_read(rhs, scan);
            }
        }
        GeneralExpr::Binary {
            op:
                LuaTok::KwAnd
                | LuaTok::KwOr
                | LuaTok::Plus
                | LuaTok::Minus
                | LuaTok::Star
                | LuaTok::Slash
                | LuaTok::FloorDiv
                | LuaTok::Percent
                | LuaTok::Lt
                | LuaTok::LtEq
                | LuaTok::Gt
                | LuaTok::GtEq,
            lhs,
            rhs,
        } => {
            scan_non_escaping_read(lhs, scan);
            scan_non_escaping_read(rhs, scan);
        }
        other => mark_all_vars_disqualified(other, scan),
    }
}

fn scan_concat_rhs_for_target(target_var: u32, rhs: &GeneralExpr, scan: &mut [VarConcatScan]) {
    if let GeneralExpr::Var(v) = rhs {
        if *v != target_var {
            if let Some(slot) = scan.get_mut(*v as usize) {
                slot.disqualified = true;
            }
        }
        return;
    }
    if let GeneralExpr::Binary { op: LuaTok::Concat, lhs: a, rhs: b } = rhs {
        for part in [a.as_ref(), b.as_ref()] {
            if let GeneralExpr::Var(v) = part {
                if *v != target_var {
                    if let Some(slot) = scan.get_mut(*v as usize) {
                        slot.disqualified = true;
                    }
                }
            } else {
                scan_non_escaping_read(part, scan);
            }
        }
        return;
    }
    scan_non_escaping_read(rhs, scan);
}

fn scan_multi_assign_targets(targets: &[GeneralAssignTarget], scan: &mut [VarConcatScan]) {
    for t in targets {
        match t {
            GeneralAssignTarget::Var(v) => {
                if let Some(slot) = scan.get_mut(*v as usize) {
                    slot.disqualified = true;
                }
            }
            GeneralAssignTarget::TableField { table_var, key_var } => {
                for tv in [*table_var, *key_var] {
                    if let Some(slot) = scan.get_mut(tv as usize) {
                        slot.disqualified = true;
                    }
                }
            }
            GeneralAssignTarget::Upval(_)
            | GeneralAssignTarget::Buf
            | GeneralAssignTarget::Discard => {}
        }
    }
}

fn scan_loop_stmts(stmts: &[GeneralStmt], scan: &mut [VarConcatScan]) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, expr } => {
                if let GeneralExpr::Binary { op: LuaTok::Concat, lhs, rhs } = expr {
                    if matches!(lhs.as_ref(), GeneralExpr::Var(lv) if *lv == *var) {
                        if let Some(slot) = scan.get_mut(*var as usize) {
                            slot.has_self_append = true;
                        }
                        scan_concat_rhs_for_target(*var, rhs, scan);
                        continue;
                    }
                }
                if matches!(
                    expr,
                    GeneralExpr::ConstStr(_) | GeneralExpr::Int(_) | GeneralExpr::FloatBits(_)
                ) {
                    continue;
                }
                if let Some(slot) = scan.get_mut(*var as usize) {
                    slot.disqualified = true;
                }
                mark_all_vars_disqualified(expr, scan);
            }
            GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => scan_non_escaping_read(expr, scan),
            GeneralStmt::TableSet { table, key, val } => {
                mark_all_vars_disqualified(table, scan);
                mark_all_vars_disqualified(key, scan);
                mark_all_vars_disqualified(val, scan);
            }
            GeneralStmt::MultiAssignCall { call, targets } => {
                mark_all_vars_disqualified(call, scan);
                scan_multi_assign_targets(targets, scan);
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                scan_non_escaping_read(cond, scan);
                scan_loop_stmts(then_body, scan);
                scan_loop_stmts(else_body, scan);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                scan_non_escaping_read(cond, scan);
                scan_loop_stmts(body, scan);
            }
            GeneralStmt::ForRange { loop_var, start, end, step, body } => {
                if let Some(slot) = scan.get_mut(*loop_var as usize) {
                    slot.disqualified = true;
                }
                scan_non_escaping_read(start, scan);
                scan_non_escaping_read(end, scan);
                scan_non_escaping_read(step, scan);
                scan_loop_stmts(body, scan);
            }
            GeneralStmt::ForIn { key_var, val_vars, iter_arg, body, .. } => {
                if let Some(slot) = scan.get_mut(*key_var as usize) {
                    slot.disqualified = true;
                }
                for &vv in val_vars {
                    if let Some(slot) = scan.get_mut(vv as usize) {
                        slot.disqualified = true;
                    }
                }
                mark_all_vars_disqualified(iter_arg, scan);
                scan_loop_stmts(body, scan);
            }
            GeneralStmt::CloseVar(v) => {
                if let Some(slot) = scan.get_mut(*v as usize) {
                    slot.disqualified = true;
                }
            }
            GeneralStmt::Return(rets) => {
                // Returning a string exposes its value to callers/coroutines; disqualify all
                // returned variables so the in-place builder can never mutate an escaped string.
                for r in rets {
                    mark_all_vars_disqualified(r, scan);
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                mark_all_vars_disqualified(callee, scan);
                for a in args {
                    mark_all_vars_disqualified(a, scan);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => scan_loop_stmts(body, scan),
            GeneralStmt::AllocUpvalCell(_)
            | GeneralStmt::Break
            | GeneralStmt::Goto(_)
            | GeneralStmt::Label(_)
            | GeneralStmt::ClearVar(_)
            | GeneralStmt::SetLine(_)
            | GeneralStmt::SetDiag(_) => {}
        }
    }
}

/// Bind loop-scoped `owned_tag` SSA variables for unaliased string accumulators across `emit_loop`.
pub(super) fn with_loop_str_builders<F>(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_cond: Option<&GeneralExpr>,
    disqualify_vars: &[u32],
    body: &[GeneralStmt],
    emit_loop: F,
) -> Result<(), JitMutatorError>
where
    F: FnOnce(&mut FunctionBuilder<'_>, &mut GenClifState<'_>) -> Result<(), JitMutatorError>,
{
    if stmts_contain_label(body) {
        // An outer builder must not stay active across an inner loop with jump targets.
        let saved = core::mem::replace(&mut st.loop_str_builders, vec![None; st.script_vars.len()]);
        let res = emit_loop(b, st);
        st.loop_str_builders = saved;
        return res;
    }
    let n_vars = st.script_vars.len();
    let mut scan = vec![VarConcatScan::default(); n_vars];
    for &dv in disqualify_vars {
        if let Some(slot) = scan.get_mut(dv as usize) {
            slot.disqualified = true;
        }
    }
    if let Some(cond) = loop_cond {
        scan_non_escaping_read(cond, &mut scan);
    }
    scan_loop_stmts(body, &mut scan);

    let mut newly_bound: Vec<usize> = Vec::new();
    let mut inv_const: Option<Value> = None;
    for (idx, info) in scan.iter().enumerate() {
        if info.has_self_append
            && !info.disqualified
            && st.loop_str_builders[idx].is_none()
            && !st.is_f64_var[idx]
            && !st.is_i64_var[idx]
        {
            let inv = *inv_const
                .get_or_insert_with(|| b.ins().iconst(types::I64, INVALID_CACHE_TAG as i64));
            let ov = b.declare_var(types::I64);
            b.def_var(ov, inv);
            st.loop_str_builders[idx] = Some(ov);
            newly_bound.push(idx);
        }
    }
    let res = emit_loop(b, st);
    for idx in newly_bound {
        st.loop_str_builders[idx] = None;
    }
    res
}

fn emit_const_bytes_store(b: &mut FunctionBuilder<'_>, dst: Value, bytes: &[u8]) {
    let mf = MemFlagsData::new().with_notrap();
    let mut off = 0usize;
    while off + 8 <= bytes.len() {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&bytes[off..off + 8]);
        let w = b.ins().iconst(types::I64, i64::from_ne_bytes(arr));
        b.ins().store(mf, w, dst, off as i32);
        off += 8;
    }
    if off + 4 <= bytes.len() {
        let mut arr = [0u8; 4];
        arr.copy_from_slice(&bytes[off..off + 4]);
        let w = b.ins().iconst(types::I64, i64::from(u32::from_ne_bytes(arr)));
        b.ins().istore32(mf, w, dst, off as i32);
        off += 4;
    }
    if off + 2 <= bytes.len() {
        let w =
            b.ins().iconst(types::I64, i64::from(u16::from_ne_bytes([bytes[off], bytes[off + 1]])));
        b.ins().istore16(mf, w, dst, off as i32);
        off += 2;
    }
    if off < bytes.len() {
        let w = b.ins().iconst(types::I64, i64::from(bytes[off]));
        b.ins().istore8(mf, w, dst, off as i32);
    }
}

fn emit_commit_builder_len(
    b: &mut FunctionBuilder<'_>,
    ctx_ptr: Value,
    sbase: Value,
    lhs_v: Value,
    new_len: Value,
) {
    b.ins().store(MemFlagsData::trusted(), new_len, ctx_ptr, JitMutatorContext::BUILDER_LEN_OFFSET);
    let lsid = b.ins().band_imm_u(lhs_v, 0xFFFF_FFFF);
    let l_off = b.ins().ishl_imm_u(lsid, JitStrDesc::SIZE_SHIFT);
    let ldesc = b.ins().iadd(sbase, l_off);
    b.ins().store(MemFlagsData::trusted(), new_len, ldesc, JitStrDesc::LEN_OFFSET);
}

fn emit_fast_const_append(
    b: &mut FunctionBuilder<'_>,
    ctx_ptr: Value,
    lhs_v: Value,
    cur_owned: Value,
    cbytes: &[u8],
    slow_b: ClifBlock,
    merge_b: ClifBlock,
) {
    let match_owned = b.ins().icmp(IntCC::Equal, lhs_v, cur_owned);
    let b_dyn = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::BUILDER_DYNVAL_OFFSET,
    );
    let match_ctx = b.ins().icmp(IntCC::Equal, lhs_v, b_dyn);
    let both = b.ins().band(match_owned, match_ctx);
    let (cap_b, copy_b) = (b.create_block(), b.create_block());
    b.ins().brif(both, cap_b, &[], slow_b, &[]);

    b.switch_to_block(cap_b);
    let old_len = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::BUILDER_LEN_OFFSET,
    );
    let b_cap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::BUILDER_CAP_OFFSET,
    );
    let c_len = cbytes.len() as i64;
    let le_cap = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, old_len, b_cap);
    let rem_cap = b.ins().isub(b_cap, old_len);
    let room_ok = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, rem_cap, c_len);
    let fits = b.ins().band(le_cap, room_ok);
    let new_len = b.ins().iadd_imm_s(old_len, c_len);
    b.ins().brif(fits, copy_b, &[], slow_b, &[]);

    b.switch_to_block(copy_b);
    if !cbytes.is_empty() {
        let b_ptr = b.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            ctx_ptr,
            JitMutatorContext::BUILDER_PTR_OFFSET,
        );
        let dst = b.ins().iadd(b_ptr, old_len);
        emit_const_bytes_store(b, dst, cbytes);
        let sbase = b.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            ctx_ptr,
            JitMutatorContext::STRINGS_PTR_OFFSET,
        );
        emit_commit_builder_len(b, ctx_ptr, sbase, lhs_v, new_len);
    }
    b.ins().jump(merge_b, &[BlockArg::Value(lhs_v), BlockArg::Value(cur_owned)]);
}

fn emit_dyn_copy_ge8(
    b: &mut FunctionBuilder<'_>,
    rptr: Value,
    dst: Value,
    rlen: Value,
    commit_b: ClifBlock,
) {
    let mf = MemFlagsData::new().with_notrap();
    let (b_8_16, b_17_32) = (b.create_block(), b.create_block());
    let le16 = b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, rlen, 16);
    b.ins().brif(le16, b_8_16, &[], b_17_32, &[]);

    b.switch_to_block(b_8_16);
    let tail8 = b.ins().iadd_imm_s(rlen, -8);
    let st8 = b.ins().iadd(rptr, tail8);
    let dt8 = b.ins().iadd(dst, tail8);
    let v0 = b.ins().load(types::I64, mf, rptr, 0);
    let v1 = b.ins().load(types::I64, mf, st8, 0);
    b.ins().store(mf, v0, dst, 0);
    b.ins().store(mf, v1, dt8, 0);
    b.ins().jump(commit_b, &[]);

    b.switch_to_block(b_17_32);
    let tail16 = b.ins().iadd_imm_s(rlen, -16);
    let st16 = b.ins().iadd(rptr, tail16);
    let dt16 = b.ins().iadd(dst, tail16);
    let q0 = b.ins().load(types::I64, mf, rptr, 0);
    let q1 = b.ins().load(types::I64, mf, rptr, 8);
    let q2 = b.ins().load(types::I64, mf, st16, 0);
    let q3 = b.ins().load(types::I64, mf, st16, 8);
    b.ins().store(mf, q0, dst, 0);
    b.ins().store(mf, q1, dst, 8);
    b.ins().store(mf, q2, dt16, 0);
    b.ins().store(mf, q3, dt16, 8);
    b.ins().jump(commit_b, &[]);
}

fn emit_dyn_copy_lt8(
    b: &mut FunctionBuilder<'_>,
    rptr: Value,
    dst: Value,
    rlen: Value,
    commit_b: ClifBlock,
    (merge_b, lhs_v, cur_owned): (ClifBlock, Value, Value),
) {
    let mf = MemFlagsData::new().with_notrap();
    let (b_4_7, b_lt4, b_1_3) = (b.create_block(), b.create_block(), b.create_block());
    let ge4 = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, rlen, 4);
    b.ins().brif(ge4, b_4_7, &[], b_lt4, &[]);

    b.switch_to_block(b_4_7);
    let tail4 = b.ins().iadd_imm_s(rlen, -4);
    let st4 = b.ins().iadd(rptr, tail4);
    let dt4 = b.ins().iadd(dst, tail4);
    let d0 = b.ins().uload32(mf, rptr, 0);
    let d1 = b.ins().uload32(mf, st4, 0);
    b.ins().istore32(mf, d0, dst, 0);
    b.ins().istore32(mf, d1, dt4, 0);
    b.ins().jump(commit_b, &[]);

    b.switch_to_block(b_lt4);
    let is_zero = b.ins().icmp_imm_s(IntCC::Equal, rlen, 0);
    b.ins().brif(
        is_zero,
        merge_b,
        &[BlockArg::Value(lhs_v), BlockArg::Value(cur_owned)],
        b_1_3,
        &[],
    );

    b.switch_to_block(b_1_3);
    let mid = b.ins().ushr_imm_u(rlen, 1);
    let last = b.ins().iadd_imm_s(rlen, -1);
    let sm = b.ins().iadd(rptr, mid);
    let sl = b.ins().iadd(rptr, last);
    let dm = b.ins().iadd(dst, mid);
    let dl = b.ins().iadd(dst, last);
    let c0 = b.ins().uload8(types::I64, mf, rptr, 0);
    let c1 = b.ins().uload8(types::I64, mf, sm, 0);
    let c2 = b.ins().uload8(types::I64, mf, sl, 0);
    b.ins().istore8(mf, c0, dst, 0);
    b.ins().istore8(mf, c1, dm, 0);
    b.ins().istore8(mf, c2, dl, 0);
    b.ins().jump(commit_b, &[]);
}

fn emit_fast_dyn_str_append(
    b: &mut FunctionBuilder<'_>,
    ctx_ptr: Value,
    (lhs_v, rhs_v, cur_owned): (Value, Value, Value),
    slow_b: ClifBlock,
    merge_b: ClifBlock,
) {
    let match_owned = b.ins().icmp(IntCC::Equal, lhs_v, cur_owned);
    let b_dyn = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::BUILDER_DYNVAL_OFFSET,
    );
    let match_ctx = b.ins().icmp(IntCC::Equal, lhs_v, b_dyn);
    let r_tag = b.ins().sshr_imm_u(rhs_v, 32);
    let r_is_str = b.ins().icmp_imm_s(IntCC::Equal, r_tag, STR_TAG_HI_S);
    let m1 = b.ins().band(match_owned, match_ctx);
    let pre = b.ins().band(m1, r_is_str);
    let (sid_b, len_b, copy_b, ge8_b, lt8_b, commit_b) = (
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
    );
    b.ins().brif(pre, sid_b, &[], slow_b, &[]);

    b.switch_to_block(sid_b);
    let rsid = b.ins().band_imm_u(rhs_v, 0xFFFF_FFFF);
    let scap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::STRINGS_LEN_OFFSET,
    );
    let rsid_ok = b.ins().icmp(IntCC::UnsignedLessThan, rsid, scap);
    b.ins().brif(rsid_ok, len_b, &[], slow_b, &[]);

    b.switch_to_block(len_b);
    let sbase = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::STRINGS_PTR_OFFSET,
    );
    let r_off = b.ins().ishl_imm_u(rsid, JitStrDesc::SIZE_SHIFT);
    let rdesc = b.ins().iadd(sbase, r_off);
    let rlen = b.ins().load(types::I64, MemFlagsData::trusted(), rdesc, JitStrDesc::LEN_OFFSET);
    let old_len = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::BUILDER_LEN_OFFSET,
    );
    let b_cap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::BUILDER_CAP_OFFSET,
    );
    let small =
        b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, rlen, MAX_INLINE_APPEND_BYTES as i64);
    let le_cap = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, old_len, b_cap);
    let rem_cap = b.ins().isub(b_cap, old_len);
    let room_ok = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, rlen, rem_cap);
    let fits = b.ins().band(le_cap, room_ok);
    let ok = b.ins().band(small, fits);
    let new_len = b.ins().iadd(old_len, rlen);
    b.ins().brif(ok, copy_b, &[], slow_b, &[]);

    b.switch_to_block(copy_b);
    let rptr = b.ins().load(types::I64, MemFlagsData::trusted(), rdesc, JitStrDesc::PTR_OFFSET);
    let b_ptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::BUILDER_PTR_OFFSET,
    );
    let dst = b.ins().iadd(b_ptr, old_len);
    let ge8 = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, rlen, 8);
    b.ins().brif(ge8, ge8_b, &[], lt8_b, &[]);

    b.switch_to_block(ge8_b);
    emit_dyn_copy_ge8(b, rptr, dst, rlen, commit_b);
    b.switch_to_block(lt8_b);
    emit_dyn_copy_lt8(b, rptr, dst, rlen, commit_b, (merge_b, lhs_v, cur_owned));

    b.switch_to_block(commit_b);
    emit_commit_builder_len(b, ctx_ptr, sbase, lhs_v, new_len);
    b.ins().jump(merge_b, &[BlockArg::Value(lhs_v), BlockArg::Value(cur_owned)]);
}

/// Emit an in-place builder append when `stmt` is `s = s .. rhs` or `s = s .. a .. b`.
pub(super) fn try_emit_inplace_concat_assign(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    var: u32,
    owned_var: Variable,
    expr: &GeneralExpr,
) -> Result<bool, JitMutatorError> {
    let GeneralExpr::Binary { op: LuaTok::Concat, lhs, rhs } = expr else {
        return Ok(false);
    };
    if !matches!(lhs.as_ref(), GeneralExpr::Var(lv) if *lv == var) {
        return Ok(false);
    }
    let cc = st.call_conv;
    if let GeneralExpr::Binary { op: LuaTok::Concat, lhs: a, rhs: c } = rhs.as_ref() {
        let lhs_v = st.read_var_boxed(b, var);
        let (a_v, c_v) = super::vm_link::lower_expr_pair_rooted(b, st, a, c)?;
        let cur_owned = b.use_var(owned_var);
        let res = emit_call_ret(
            b,
            cc,
            jit_gen_concat2_inplace as *const () as usize,
            &[st.ctx_ptr, lhs_v, a_v, c_v, cur_owned],
        );
        let next_owned = b.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            st.ctx_ptr,
            JitMutatorContext::LAST_INPLACE_OWNED_TAG_OFFSET,
        );
        b.def_var(owned_var, next_owned);
        check_abort_status(b, st);
        st.write_var_boxed(b, var, res);
        return Ok(true);
    }

    let lhs_v = st.read_var_boxed(b, var);
    let rhs_v = lower_expr(b, st, rhs)?;
    let cur_owned = b.use_var(owned_var);
    let (slow_b, merge_b) = (b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    b.append_block_param(merge_b, types::I64);

    let const_bytes_opt: Option<Vec<u8>> = match rhs.as_ref() {
        GeneralExpr::ConstStr(cid) => st
            .inline_consts
            .and_then(|cs| cs.get(*cid as usize))
            .filter(|bs| bs.len() <= MAX_INLINE_APPEND_BYTES)
            .cloned(),
        _ => None,
    };
    if let Some(cbytes) = const_bytes_opt {
        emit_fast_const_append(b, st.ctx_ptr, lhs_v, cur_owned, &cbytes, slow_b, merge_b);
    } else {
        emit_fast_dyn_str_append(b, st.ctx_ptr, (lhs_v, rhs_v, cur_owned), slow_b, merge_b);
    }

    b.switch_to_block(slow_b);
    let slow_res = emit_call_ret(
        b,
        cc,
        jit_gen_concat_inplace as *const () as usize,
        &[st.ctx_ptr, lhs_v, rhs_v, cur_owned],
    );
    let next_owned = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::LAST_INPLACE_OWNED_TAG_OFFSET,
    );
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(slow_res), BlockArg::Value(next_owned)]);

    b.switch_to_block(merge_b);
    let res = b.block_params(merge_b)[0];
    let out_owned = b.block_params(merge_b)[1];
    b.def_var(owned_var, out_owned);
    st.write_var_boxed(b, var, res);
    Ok(true)
}
