//! Structural bounds verifier for [`MutatorIrProgram`] executed before Cranelift lowering.
//!
//! Rejects any out-of-bounds variable, constant, snippet-pool, error-message, dynamic-byte slot,
//! or integer-list index (as well as pathological recursion depth) with a clean
//! [`JitMutatorError::CodegenError`] so arbitrary caller-constructed IR can never index OOB.

use super::super::lua_intrinsics::{
    FIND_MODE_BALANCED, FIND_MODE_BIT_READ, FIND_MODE_RANDOM, FIND_MODE_RANDOM_SLICE,
    FIND_MODE_TOP_LEVEL, FIND_MODE_U64_LEB128_LAST_NEXT, FIND_MODE_U64_LEB128_NEXT,
    FIND_MODE_U64_LEB128_VAL, MAX_PATTERN_CAPS,
};
use super::super::{
    JitMutatorError, MutatorExpr, MutatorIrProgram, MutatorStmt, MAX_DYN_BYTES_SLOTS,
};

const MAX_IR_NESTING_DEPTH: usize = 512;
const MAX_TIER_A_VARS: u32 = 65_536;
const MAX_TIER_A_INT_LISTS: u32 = 65_536;
const DYN_EQ_CONST_FLAG: u32 = 0x8000_0000;
const FIND_NEEDLE_IDX_MASK: u32 = 0x00FF_FFFF;

#[inline]
fn check_var(ir: &MutatorIrProgram, var: u32) -> Result<(), JitMutatorError> {
    if var < ir.num_vars {
        Ok(())
    } else {
        Err(JitMutatorError::CodegenError(format!(
            "IR variable index {var} out of bounds (num_vars = {})",
            ir.num_vars
        )))
    }
}

#[inline]
fn check_const(ir: &MutatorIrProgram, const_idx: u32) -> Result<(), JitMutatorError> {
    if (const_idx as usize) < ir.constants.len() {
        Ok(())
    } else {
        Err(JitMutatorError::CodegenError(format!(
            "IR constant index {const_idx} out of bounds (constants.len = {})",
            ir.constants.len()
        )))
    }
}

#[inline]
fn check_pool(ir: &MutatorIrProgram, pool_idx: u32) -> Result<(), JitMutatorError> {
    if (pool_idx as usize) < ir.snippet_pools.len() {
        Ok(())
    } else {
        Err(JitMutatorError::CodegenError(format!(
            "IR snippet pool index {pool_idx} out of bounds (snippet_pools.len = {})",
            ir.snippet_pools.len()
        )))
    }
}

#[inline]
fn check_error(ir: &MutatorIrProgram, error_idx: u32) -> Result<(), JitMutatorError> {
    if (error_idx as usize) < ir.error_messages.len() {
        Ok(())
    } else {
        Err(JitMutatorError::CodegenError(format!(
            "IR error index {error_idx} out of bounds (error_messages.len = {})",
            ir.error_messages.len()
        )))
    }
}

#[inline]
fn check_dyn_slot(ir: &MutatorIrProgram, slot: u32) -> Result<(), JitMutatorError> {
    if slot < ir.num_dyn_bytes && slot < MAX_DYN_BYTES_SLOTS {
        Ok(())
    } else {
        Err(JitMutatorError::CodegenError(format!(
            "IR dyn_bytes slot {slot} out of bounds (num_dyn_bytes = {}, max = {MAX_DYN_BYTES_SLOTS})",
            ir.num_dyn_bytes
        )))
    }
}

#[inline]
fn check_opt_dyn_slot(ir: &MutatorIrProgram, slot: Option<u32>) -> Result<(), JitMutatorError> {
    match slot {
        Some(s) => check_dyn_slot(ir, s),
        None => Ok(()),
    }
}

#[inline]
fn check_list(ir: &MutatorIrProgram, list_id: u32) -> Result<(), JitMutatorError> {
    if list_id < ir.num_int_lists {
        Ok(())
    } else {
        Err(JitMutatorError::CodegenError(format!(
            "IR int_list index {list_id} out of bounds (num_int_lists = {})",
            ir.num_int_lists
        )))
    }
}

/// Verify all index references and memory access widths across `ir.stmts` prior to Cranelift compilation.
pub fn verify_ir_program(ir: &MutatorIrProgram) -> Result<(), JitMutatorError> {
    if ir.num_vars > MAX_TIER_A_VARS {
        return Err(JitMutatorError::CodegenError(format!(
            "IR num_vars ({}) exceeds cap ({MAX_TIER_A_VARS})",
            ir.num_vars
        )));
    }
    if ir.num_dyn_bytes > MAX_DYN_BYTES_SLOTS {
        return Err(JitMutatorError::CodegenError(format!(
            "IR num_dyn_bytes ({}) exceeds cap ({MAX_DYN_BYTES_SLOTS})",
            ir.num_dyn_bytes
        )));
    }
    if ir.num_int_lists > MAX_TIER_A_INT_LISTS {
        return Err(JitMutatorError::CodegenError(format!(
            "IR num_int_lists ({}) exceeds cap ({MAX_TIER_A_INT_LISTS})",
            ir.num_int_lists
        )));
    }
    verify_stmts(ir, &ir.stmts, 0, 0)
}

fn verify_stmts(
    ir: &MutatorIrProgram,
    stmts: &[MutatorStmt],
    depth: usize,
    loop_depth: usize,
) -> Result<(), JitMutatorError> {
    if depth > MAX_IR_NESTING_DEPTH {
        return Err(JitMutatorError::CodegenError(String::from("IR nesting depth limit exceeded")));
    }
    for stmt in stmts {
        verify_stmt(ir, stmt, depth + 1, loop_depth)?;
    }
    Ok(())
}

fn verify_stmt(
    ir: &MutatorIrProgram,
    stmt: &MutatorStmt,
    depth: usize,
    loop_depth: usize,
) -> Result<(), JitMutatorError> {
    match stmt {
        MutatorStmt::AssignVar { var, expr } => {
            check_var(ir, *var)?;
            verify_expr(ir, expr, depth)
        }
        MutatorStmt::If { cond, then_body, else_body } => {
            verify_expr(ir, cond, depth)?;
            verify_stmts(ir, then_body, depth, loop_depth)?;
            verify_stmts(ir, else_body, depth, loop_depth)
        }
        MutatorStmt::While { cond, body } | MutatorStmt::RepeatUntil { body, cond } => {
            verify_expr(ir, cond, depth)?;
            verify_stmts(ir, body, depth, loop_depth + 1)
        }
        MutatorStmt::ForRange { var, start, end, step, body } => {
            check_var(ir, *var)?;
            verify_expr(ir, start, depth)?;
            verify_expr(ir, end, depth)?;
            verify_expr(ir, step, depth)?;
            verify_stmts(ir, body, depth, loop_depth + 1)
        }
        MutatorStmt::Continue => {
            if loop_depth == 0 {
                return Err(JitMutatorError::CodegenError(String::from(
                    "IR continue statement outside loop",
                )));
            }
            Ok(())
        }
        MutatorStmt::Break
        | MutatorStmt::ClampMaxSize
        | MutatorStmt::ReturnCurrent
        | MutatorStmt::ReturnMutated
        | MutatorStmt::ReturnSkipped => Ok(()),
        MutatorStmt::RaiseError { error_idx } => check_error(ir, *error_idx),
        MutatorStmt::SetByte0 { index: a, value: b }
        | MutatorStmt::SetByte1 { index: a, value: b }
        | MutatorStmt::XorByte0 { index: a, mask: b }
        | MutatorStmt::XorByte1 { index: a, mask: b }
        | MutatorStmt::WriteU16Be1 { offset: a, value: b }
        | MutatorStmt::WriteU16Le1 { offset: a, value: b }
        | MutatorStmt::WriteU32Be1 { offset: a, value: b }
        | MutatorStmt::WriteU32Le1 { offset: a, value: b }
        | MutatorStmt::SliceBuf1 { start: a, end: b }
        | MutatorStmt::PatchRandBytes { offset: a, len: b } => {
            verify_expr(ir, a, depth)?;
            verify_expr(ir, b, depth)
        }
        MutatorStmt::AppendByte { value: e }
        | MutatorStmt::AppendU16Be { value: e }
        | MutatorStmt::AppendU16Le { value: e }
        | MutatorStmt::AppendU32Be { value: e }
        | MutatorStmt::AppendU32Le { value: e }
        | MutatorStmt::AppendRandBytes { len: e }
        | MutatorStmt::AppendDonorSlice { max_len: e } => verify_expr(ir, e, depth),
        MutatorStmt::SetConstBytes { const_idx } | MutatorStmt::AppendConstBytes { const_idx } => {
            check_const(ir, *const_idx)
        }
        MutatorStmt::PatchConst { offset, const_idx } => {
            check_const(ir, *const_idx)?;
            verify_expr(ir, offset, depth)
        }
        MutatorStmt::SpliceConst { offset, delete_len, const_idx } => {
            check_const(ir, *const_idx)?;
            verify_expr(ir, offset, depth)?;
            verify_expr(ir, delete_len, depth)
        }
        MutatorStmt::SpliceDonor { offset, delete_len, max_len }
        | MutatorStmt::BitPatchBuf { bit_offset: offset, bit_width: delete_len, value: max_len } => {
            verify_expr(ir, offset, depth)?;
            verify_expr(ir, delete_len, depth)?;
            verify_expr(ir, max_len, depth)
        }
        MutatorStmt::AppendSnippetFromPool { pool_idx, choice_expr, .. } => {
            check_pool(ir, *pool_idx)?;
            verify_expr(ir, choice_expr, depth)
        }
        other => verify_dyn_or_list_stmt(ir, other, depth),
    }
}

fn verify_dyn_or_list_stmt(
    ir: &MutatorIrProgram,
    stmt: &MutatorStmt,
    depth: usize,
) -> Result<(), JitMutatorError> {
    match stmt {
        MutatorStmt::DynBytesClear { slot }
        | MutatorStmt::SetDynBytes { slot }
        | MutatorStmt::AppendDynBytes { slot } => check_dyn_slot(ir, *slot),
        MutatorStmt::DynBytesAppendConst { slot, const_idx } => {
            check_dyn_slot(ir, *slot)?;
            check_const(ir, *const_idx)
        }
        MutatorStmt::DynBytesAppendDyn { dst_slot, src_slot }
        | MutatorStmt::DynBytesAppendQuoted { dst_slot, src_slot } => {
            check_dyn_slot(ir, *dst_slot)?;
            check_dyn_slot(ir, *src_slot)
        }
        MutatorStmt::DynBytesAppendByte { slot, value: e }
        | MutatorStmt::DynBytesAppendIntDec { slot, value: e }
        | MutatorStmt::DynBytesAppendDonorSlice { slot, max_len: e }
        | MutatorStmt::DynBytesAppendRandBytes { slot, len: e }
        | MutatorStmt::PatchDynBytes { offset: e, slot }
        | MutatorStmt::DynBytesAppendLeb128 { slot, value: e } => {
            check_dyn_slot(ir, *slot)?;
            verify_expr(ir, e, depth)
        }
        MutatorStmt::DynBytesAppendPoolItem { slot, pool_idx, index_1based } => {
            check_dyn_slot(ir, *slot)?;
            check_pool(ir, *pool_idx)?;
            verify_expr(ir, index_1based, depth)
        }
        MutatorStmt::DynBytesAppendTupleItem { dst_slot, base_slot, len, index_1based } => {
            check_dyn_slot(ir, *dst_slot)?;
            let end_slot = u64::from(*base_slot) + u64::from(*len);
            if end_slot > u64::from(ir.num_dyn_bytes) {
                return Err(JitMutatorError::CodegenError(format!(
                    "IR tuple dyn_bytes range {base_slot}..{end_slot} out of bounds (num_dyn_bytes = {})",
                    ir.num_dyn_bytes
                )));
            }
            verify_expr(ir, index_1based, depth)
        }
        MutatorStmt::DynBytesAppendBufSub1 { slot, start, end }
        | MutatorStmt::SpliceDynBytes { offset: start, delete_len: end, slot } => {
            check_dyn_slot(ir, *slot)?;
            verify_expr(ir, start, depth)?;
            verify_expr(ir, end, depth)
        }
        MutatorStmt::DynBytesAppendDynSub1 { dst_slot, src_slot, start, end }
        | MutatorStmt::DynBytesSpliceFromBuf {
            dst_slot,
            offset: start,
            delete_len: end,
            rep_slot: src_slot,
        } => {
            check_dyn_slot(ir, *dst_slot)?;
            check_dyn_slot(ir, *src_slot)?;
            verify_expr(ir, start, depth)?;
            verify_expr(ir, end, depth)
        }
        MutatorStmt::DynBytesGsubPlain { dst_slot, src_slot, needle_slot, repl_slot } => {
            check_dyn_slot(ir, *dst_slot)?;
            check_dyn_slot(ir, *src_slot)?;
            check_dyn_slot(ir, *needle_slot)?;
            check_dyn_slot(ir, *repl_slot)
        }
        MutatorStmt::DynBytesPatchFromBuf { dst_slot, offset, rep_slot } => {
            check_dyn_slot(ir, *dst_slot)?;
            check_dyn_slot(ir, *rep_slot)?;
            verify_expr(ir, offset, depth)
        }
        MutatorStmt::IntListClear { list_id } => check_list(ir, *list_id),
        MutatorStmt::IntListPush { list_id, value } => {
            check_list(ir, *list_id)?;
            verify_expr(ir, value, depth)
        }
        MutatorStmt::IntListSet1 { list_id, idx_1based, val } => {
            check_list(ir, *list_id)?;
            verify_expr(ir, idx_1based, depth)?;
            verify_expr(ir, val, depth)
        }
        MutatorStmt::DynBytesHavocRange1 { dst_slot, src_slot, rounds, start, end } => {
            check_dyn_slot(ir, *dst_slot)?;
            check_opt_dyn_slot(ir, *src_slot)?;
            verify_expr(ir, rounds, depth)?;
            verify_expr(ir, start, depth)?;
            verify_expr(ir, end, depth)
        }
        MutatorStmt::DynBytesKraftLengths { dst_slot, src_slot, max_bits } => {
            check_dyn_slot(ir, *dst_slot)?;
            check_opt_dyn_slot(ir, *src_slot)?;
            verify_expr(ir, max_bits, depth)
        }
        MutatorStmt::StateSetBytes { key_const_idx, src_slot, .. } => {
            check_const(ir, *key_const_idx)?;
            check_opt_dyn_slot(ir, *src_slot)
        }
        MutatorStmt::StateGetBytes { key_const_idx, default_slot, dst_slot, .. } => {
            check_const(ir, *key_const_idx)?;
            check_opt_dyn_slot(ir, *default_slot)?;
            check_dyn_slot(ir, *dst_slot)
        }
        _ => Ok(()),
    }
}

fn verify_buf_find_indices(
    ir: &MutatorIrProgram,
    haystack_dyn_slot: Option<u32>,
    needle_is_dyn: bool,
    needle_idx: u32,
    cap_slot: Option<u32>,
) -> Result<(), JitMutatorError> {
    check_opt_dyn_slot(ir, haystack_dyn_slot)?;
    let (mode, raw_idx) = (needle_idx >> 24, needle_idx & FIND_NEEDLE_IDX_MASK);
    match mode {
        FIND_MODE_BALANCED
        | FIND_MODE_TOP_LEVEL
        | FIND_MODE_BIT_READ
        | FIND_MODE_U64_LEB128_VAL
        | FIND_MODE_U64_LEB128_NEXT
        | FIND_MODE_U64_LEB128_LAST_NEXT => {}
        0 | FIND_MODE_RANDOM | FIND_MODE_RANDOM_SLICE => {
            if needle_is_dyn {
                check_dyn_slot(ir, raw_idx)?;
            } else {
                check_const(ir, raw_idx)?;
            }
        }
        other => {
            return Err(JitMutatorError::CodegenError(format!("IR BufFind unknown mode {other}")));
        }
    }
    if let Some(packed_cap) = cap_slot {
        let cap_base = (packed_cap & 0xFFFF) as usize;
        let raw_cap_count = (packed_cap >> 16) as usize;
        if raw_cap_count > MAX_PATTERN_CAPS {
            return Err(JitMutatorError::CodegenError(format!(
                "IR BufFind capture count {raw_cap_count} exceeds max ({MAX_PATTERN_CAPS})"
            )));
        }
        let cap_count = raw_cap_count.max(1);
        if cap_base.saturating_add(cap_count) > ir.num_dyn_bytes as usize {
            return Err(JitMutatorError::CodegenError(format!(
                "IR BufFind capture range {cap_base}..{} out of bounds (num_dyn_bytes = {})",
                cap_base.saturating_add(cap_count),
                ir.num_dyn_bytes
            )));
        }
    }
    Ok(())
}

fn verify_width_or_dyn_byte_expr(
    ir: &MutatorIrProgram,
    expr: &MutatorExpr,
    next_d: usize,
) -> Result<(), JitMutatorError> {
    match expr {
        MutatorExpr::DynBytesGetByte1 { slot, index } => {
            check_dyn_slot(ir, *slot & !DYN_EQ_CONST_FLAG)?;
            if (*slot & DYN_EQ_CONST_FLAG) != 0 {
                match **index {
                    MutatorExpr::Const(c) => {
                        let cid = u32::try_from(c).map_err(|_| {
                            JitMutatorError::CodegenError(format!(
                                "IR dyn_bytes equality constant index {c} out of u32 range"
                            ))
                        })?;
                        check_const(ir, cid)?;
                    }
                    _ => {
                        return Err(JitMutatorError::CodegenError(String::from(
                            "IR dyn_bytes equality mode requires valid non-negative constant index",
                        )));
                    }
                }
            }
            verify_expr(ir, index, next_d)
        }
        MutatorExpr::IsInBounds1 { offset: e, width } => {
            if !(1..=8).contains(width) {
                return Err(JitMutatorError::CodegenError(format!(
                    "IR IsInBounds1 width {width} must be in 1..=8"
                )));
            }
            verify_expr(ir, e, next_d)
        }
        MutatorExpr::ReadOrDefault1 { offset: a, width, default_val: b, .. } => {
            if !matches!(*width, 1 | 2 | 3 | 4 | 8) {
                return Err(JitMutatorError::CodegenError(format!(
                    "IR ReadOrDefault1 width {width} must be one of 1, 2, 3, 4, 8"
                )));
            }
            verify_expr(ir, a, next_d)?;
            verify_expr(ir, b, next_d)
        }
        MutatorExpr::SliceBoundIndex1 { start: a, end: b, rel_offset: c, width } => {
            if !(1..=8).contains(width) {
                return Err(JitMutatorError::CodegenError(format!(
                    "IR SliceBoundIndex1 width {width} must be in 1..=8"
                )));
            }
            verify_expr(ir, a, next_d)?;
            verify_expr(ir, b, next_d)?;
            verify_expr(ir, c, next_d)
        }
        _ => Ok(()),
    }
}

fn verify_expr(
    ir: &MutatorIrProgram,
    expr: &MutatorExpr,
    depth: usize,
) -> Result<(), JitMutatorError> {
    if depth > MAX_IR_NESTING_DEPTH {
        return Err(JitMutatorError::CodegenError(String::from(
            "IR expression depth limit exceeded",
        )));
    }
    let next_d = depth + 1;
    match expr {
        MutatorExpr::Const(_) | MutatorExpr::BufLen | MutatorExpr::MaxSize => Ok(()),
        MutatorExpr::Var(var) => check_var(ir, *var),
        MutatorExpr::DynBytesLen { slot } => check_dyn_slot(ir, *slot),
        MutatorExpr::DynBytesGetByte1 { .. }
        | MutatorExpr::IsInBounds1 { .. }
        | MutatorExpr::ReadOrDefault1 { .. }
        | MutatorExpr::SliceBoundIndex1 { .. } => verify_width_or_dyn_byte_expr(ir, expr, next_d),
        MutatorExpr::IntListLen { list_id } => check_list(ir, *list_id),
        MutatorExpr::IntListGet1 { list_id, index } => {
            check_list(ir, *list_id)?;
            verify_expr(ir, index, next_d)
        }
        MutatorExpr::Crc32Range1 { dyn_slot, start, end }
        | MutatorExpr::Adler32Range1 { dyn_slot, start, end } => {
            check_opt_dyn_slot(ir, *dyn_slot)?;
            verify_expr(ir, start, next_d)?;
            verify_expr(ir, end, next_d)
        }
        MutatorExpr::Assert { cond, val, error_idx } => {
            check_error(ir, *error_idx)?;
            verify_expr(ir, cond, next_d)?;
            verify_expr(ir, val, next_d)
        }
        MutatorExpr::StateOp { key_const_idx, arg, .. } => {
            check_const(ir, *key_const_idx)?;
            verify_expr(ir, arg, next_d)
        }
        MutatorExpr::BufFind {
            haystack_dyn_slot,
            needle_is_dyn,
            needle_idx,
            init,
            cap_slot,
            ..
        } => {
            verify_buf_find_indices(
                ir,
                *haystack_dyn_slot,
                *needle_is_dyn,
                *needle_idx,
                *cap_slot,
            )?;
            verify_expr(ir, init, next_d)
        }
        MutatorExpr::GetByte0(e)
        | MutatorExpr::GetByte1(e)
        | MutatorExpr::ReadU16Be1(e)
        | MutatorExpr::ReadU16Le1(e)
        | MutatorExpr::ReadU32Be1(e)
        | MutatorExpr::ReadU32Le1(e)
        | MutatorExpr::RandBelow(e)
        | MutatorExpr::BitNot(e) => verify_expr(ir, e, next_d),
        MutatorExpr::ConstIntLookup { idx: a, default_val: b, .. }
        | MutatorExpr::Add(a, b)
        | MutatorExpr::Sub(a, b)
        | MutatorExpr::Mul(a, b)
        | MutatorExpr::Div(a, b)
        | MutatorExpr::Mod(a, b)
        | MutatorExpr::BitAnd(a, b)
        | MutatorExpr::BitOr(a, b)
        | MutatorExpr::BitXor(a, b)
        | MutatorExpr::Shl(a, b)
        | MutatorExpr::Shr(a, b)
        | MutatorExpr::Ushr(a, b)
        | MutatorExpr::CmpEq(a, b)
        | MutatorExpr::CmpNe(a, b)
        | MutatorExpr::CmpLt(a, b)
        | MutatorExpr::CmpLe(a, b)
        | MutatorExpr::CmpGt(a, b)
        | MutatorExpr::CmpGe(a, b)
        | MutatorExpr::CmpUlt(a, b) => {
            verify_expr(ir, a, next_d)?;
            verify_expr(ir, b, next_d)
        }
        MutatorExpr::Select { cond: a, then_val: b, else_val: c } => {
            verify_expr(ir, a, next_d)?;
            verify_expr(ir, b, next_d)?;
            verify_expr(ir, c, next_d)
        }
    }
}
