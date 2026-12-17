//! Tier-A unboxed scalar & in-place byte-slice WebAssembly 2.0 JIT compiler
//! (`cit_lua::mutator_jit::wasm_tier_a`).
//!
//! Lowers straight-line and loop-oriented [`MutatorIrProgram`] kernels directly to compact,
//! unboxed `i64` WebAssembly 2.0 bytecode with direct linear-memory `i32.load8_u`/`i32.store8`
//! buffer access, inline SplitMix64 PRNG, inline loop fuel checks, and exact Lua 5.4 floor-div /
//! floor-mod. Any Tier-A IR op outside the core unboxed Wasm subset fails closed so the two-tier
//! pipeline transparently lowers through Tier-B Wasm JIT.

use cit::sandbox::FunctionKind;
use cit::wasm::wasm_encoder::{BlockType, Function, Instruction, MemArg, ValType};
use cit::wasm::{is_wasm_jit_available, BuiltWasmJitModule, WasmJitModuleBuilder, WasmJitSlot};

use super::host_helpers::{
    jit_host_adler32_range, jit_host_crc32_range, jit_host_int_list_clear, jit_host_int_list_get1,
    jit_host_int_list_len, jit_host_int_list_push, jit_host_int_list_set1,
};
use super::{
    CompiledJitMutator, JitMutatorContext, JitMutatorError, MutatorExpr, MutatorIrProgram,
    MutatorStmt, JIT_STATUS_MUTATED, JIT_STATUS_RUNTIME_ERROR, JIT_STATUS_SKIPPED,
    JIT_STATUS_TIMEOUT, SPLITMIX_GAMMA, SPLITMIX_MUL1, SPLITMIX_MUL2,
};

#[inline]
fn mem_arg(offset: i32, align: u32) -> MemArg {
    cit::wasm::mem_arg(offset as u64, align)
}

#[derive(Default, Clone, Copy)]
struct TierAWasmImports {
    crc32_fn: Option<u32>,
    adler32_fn: Option<u32>,
    list_clear_fn: Option<u32>,
    list_push_fn: Option<u32>,
    list_set1_fn: Option<u32>,
    list_len_fn: Option<u32>,
    list_get1_fn: Option<u32>,
}

struct TierAWasmEmit {
    ctx_local: u32,
    buf_ptr_local: u32,
    buf_len_local: u32,
    max_size_local: u32,
    seed_local: u32,
    fuel_local: u32,
    mutated_local: u32,
    vars_base: u32,
    temp_i64_base: u32,
    extra_i64: u32,
    block_depth: u32,
    break_depths: Vec<u32>,
    continue_depths: Vec<u32>,
    imports: TierAWasmImports,
    missing_import: core::cell::Cell<Option<&'static str>>,
}

impl TierAWasmEmit {
    #[inline]
    fn require_import(&self, slot: Option<u32>, name: &'static str) -> u32 {
        if let Some(id) = slot {
            id
        } else {
            if self.missing_import.get().is_none() {
                self.missing_import.set(Some(name));
            }
            0
        }
    }

    fn alloc_i64(&mut self) -> u32 {
        let idx = self.temp_i64_base + self.extra_i64;
        self.extra_i64 += 1;
        idx
    }

    fn sync_back_to_ctx(&self, f: &mut Function) {
        f.instruction(&Instruction::LocalGet(self.ctx_local));
        f.instruction(&Instruction::LocalGet(self.seed_local));
        f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::SEED_OFFSET, 3)));
        f.instruction(&Instruction::LocalGet(self.ctx_local));
        f.instruction(&Instruction::LocalGet(self.fuel_local));
        f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
        f.instruction(&Instruction::LocalGet(self.ctx_local));
        f.instruction(&Instruction::LocalGet(self.mutated_local));
        f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::MUTATED_OFFSET, 3)));
    }
}

/// Checks whether every op in `ir` is supported by the unboxed zero-copy Tier-A Wasm JIT.
fn tier_a_wasm_supported(ir: &MutatorIrProgram) -> bool {
    ir.num_dyn_bytes == 0 && !ir.may_resize && ir.stmts.iter().all(stmt_supported)
}

fn stmt_supported(s: &MutatorStmt) -> bool {
    match s {
        MutatorStmt::AssignVar { expr, .. } => expr_supported(expr),
        MutatorStmt::If { cond, then_body, else_body } => {
            expr_supported(cond)
                && then_body.iter().all(stmt_supported)
                && else_body.iter().all(stmt_supported)
        }
        MutatorStmt::While { cond, body } | MutatorStmt::RepeatUntil { body, cond } => {
            expr_supported(cond) && body.iter().all(stmt_supported)
        }
        MutatorStmt::ForRange { start, end, step, body, .. } => {
            expr_supported(start)
                && expr_supported(end)
                && expr_supported(step)
                && body.iter().all(stmt_supported)
        }
        MutatorStmt::Break | MutatorStmt::Continue => true,
        MutatorStmt::IntListClear { .. } => true,
        MutatorStmt::IntListPush { value, .. } => expr_supported(value),
        MutatorStmt::IntListSet1 { idx_1based, val, .. } => {
            expr_supported(idx_1based) && expr_supported(val)
        }
        MutatorStmt::SetByte0 { index, value }
        | MutatorStmt::SetByte1 { index, value }
        | MutatorStmt::XorByte0 { index, mask: value }
        | MutatorStmt::XorByte1 { index, mask: value } => {
            expr_supported(index) && expr_supported(value)
        }
        MutatorStmt::ReturnMutated
        | MutatorStmt::ReturnSkipped
        | MutatorStmt::ReturnCurrent
        | MutatorStmt::RaiseError { .. } => true,
        _ => false,
    }
}

fn expr_supported(e: &MutatorExpr) -> bool {
    match e {
        MutatorExpr::Const(_)
        | MutatorExpr::Var(_)
        | MutatorExpr::BufLen
        | MutatorExpr::MaxSize
        | MutatorExpr::IntListLen { .. } => true,
        MutatorExpr::IntListGet1 { index, .. } => expr_supported(index),
        MutatorExpr::GetByte0(i)
        | MutatorExpr::GetByte1(i)
        | MutatorExpr::RandBelow(i)
        | MutatorExpr::BitNot(i) => expr_supported(i),
        MutatorExpr::Crc32Range1 { dyn_slot: None, start, end }
        | MutatorExpr::Adler32Range1 { dyn_slot: None, start, end } => {
            expr_supported(start) && expr_supported(end)
        }
        MutatorExpr::Add(a, b)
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
        | MutatorExpr::CmpUlt(a, b) => expr_supported(a) && expr_supported(b),
        MutatorExpr::Select { cond, then_val, else_val } => {
            expr_supported(cond) && expr_supported(then_val) && expr_supported(else_val)
        }
        MutatorExpr::Assert { cond, val, .. } => expr_supported(cond) && expr_supported(val),
        _ => false,
    }
}

fn scan_tier_a_hashes_stmts(stmts: &[MutatorStmt], need_crc: &mut bool, need_adler: &mut bool) {
    for s in stmts {
        match s {
            MutatorStmt::AssignVar { expr, .. } => {
                scan_tier_a_hashes_expr(expr, need_crc, need_adler);
            }
            MutatorStmt::If { cond, then_body, else_body } => {
                scan_tier_a_hashes_expr(cond, need_crc, need_adler);
                scan_tier_a_hashes_stmts(then_body, need_crc, need_adler);
                scan_tier_a_hashes_stmts(else_body, need_crc, need_adler);
            }
            MutatorStmt::While { cond, body } | MutatorStmt::RepeatUntil { body, cond } => {
                scan_tier_a_hashes_expr(cond, need_crc, need_adler);
                scan_tier_a_hashes_stmts(body, need_crc, need_adler);
            }
            MutatorStmt::ForRange { start, end, step, body, .. } => {
                scan_tier_a_hashes_expr(start, need_crc, need_adler);
                scan_tier_a_hashes_expr(end, need_crc, need_adler);
                scan_tier_a_hashes_expr(step, need_crc, need_adler);
                scan_tier_a_hashes_stmts(body, need_crc, need_adler);
            }
            MutatorStmt::SetByte0 { index, value }
            | MutatorStmt::SetByte1 { index, value }
            | MutatorStmt::XorByte0 { index, mask: value }
            | MutatorStmt::XorByte1 { index, mask: value }
            | MutatorStmt::IntListSet1 { idx_1based: index, val: value, .. } => {
                scan_tier_a_hashes_expr(index, need_crc, need_adler);
                scan_tier_a_hashes_expr(value, need_crc, need_adler);
            }
            MutatorStmt::IntListPush { value, .. } => {
                scan_tier_a_hashes_expr(value, need_crc, need_adler);
            }
            _ => {}
        }
    }
}

fn scan_tier_a_hashes_expr(e: &MutatorExpr, need_crc: &mut bool, need_adler: &mut bool) {
    match e {
        MutatorExpr::Crc32Range1 { start, end, .. } => {
            *need_crc = true;
            scan_tier_a_hashes_expr(start, need_crc, need_adler);
            scan_tier_a_hashes_expr(end, need_crc, need_adler);
        }
        MutatorExpr::Adler32Range1 { start, end, .. } => {
            *need_adler = true;
            scan_tier_a_hashes_expr(start, need_crc, need_adler);
            scan_tier_a_hashes_expr(end, need_crc, need_adler);
        }
        MutatorExpr::GetByte0(i)
        | MutatorExpr::GetByte1(i)
        | MutatorExpr::RandBelow(i)
        | MutatorExpr::BitNot(i)
        | MutatorExpr::IntListGet1 { index: i, .. } => {
            scan_tier_a_hashes_expr(i, need_crc, need_adler)
        }
        MutatorExpr::Add(a, b)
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
            scan_tier_a_hashes_expr(a, need_crc, need_adler);
            scan_tier_a_hashes_expr(b, need_crc, need_adler);
        }
        MutatorExpr::Select { cond, then_val, else_val } => {
            scan_tier_a_hashes_expr(cond, need_crc, need_adler);
            scan_tier_a_hashes_expr(then_val, need_crc, need_adler);
            scan_tier_a_hashes_expr(else_val, need_crc, need_adler);
        }
        MutatorExpr::Assert { cond, val, .. } => {
            scan_tier_a_hashes_expr(cond, need_crc, need_adler);
            scan_tier_a_hashes_expr(val, need_crc, need_adler);
        }
        _ => {}
    }
}

fn import_tier_a_helpers(
    builder: &mut WasmJitModuleBuilder,
    need_crc: bool,
    need_adler: bool,
    need_int_lists: bool,
) -> TierAWasmImports {
    #[cfg(target_family = "wasm")]
    let (crc_tbl, adler_tbl, lc_tbl, lp_tbl, ls_tbl, ll_tbl, lg_tbl) = (
        jit_host_crc32_range as *const () as usize as u32,
        jit_host_adler32_range as *const () as usize as u32,
        jit_host_int_list_clear as *const () as usize as u32,
        jit_host_int_list_push as *const () as usize as u32,
        jit_host_int_list_set1 as *const () as usize as u32,
        jit_host_int_list_len as *const () as usize as u32,
        jit_host_int_list_get1 as *const () as usize as u32,
    );
    #[cfg(not(target_family = "wasm"))]
    let (crc_tbl, adler_tbl, lc_tbl, lp_tbl, ls_tbl, ll_tbl, lg_tbl) = {
        let _ = (
            jit_host_crc32_range as *const (),
            jit_host_adler32_range as *const (),
            jit_host_int_list_clear as *const (),
            jit_host_int_list_push as *const (),
            jit_host_int_list_set1 as *const (),
            jit_host_int_list_len as *const (),
            jit_host_int_list_get1 as *const (),
        );
        (1u32, 2u32, 3u32, 4u32, 5u32, 6u32, 7u32)
    };
    TierAWasmImports {
        crc32_fn: need_crc.then(|| {
            builder.import_helper(
                "h_crc32",
                &[ValType::I32, ValType::I32, ValType::I64, ValType::I64],
                &[ValType::I64],
                crc_tbl,
            )
        }),
        adler32_fn: need_adler.then(|| {
            builder.import_helper(
                "h_adler32",
                &[ValType::I32, ValType::I32, ValType::I64, ValType::I64],
                &[ValType::I64],
                adler_tbl,
            )
        }),
        list_clear_fn: need_int_lists.then(|| {
            builder.import_helper("h_list_clear", &[ValType::I32, ValType::I64], &[], lc_tbl)
        }),
        list_push_fn: need_int_lists.then(|| {
            builder.import_helper(
                "h_list_push",
                &[ValType::I32, ValType::I64, ValType::I64],
                &[],
                lp_tbl,
            )
        }),
        list_set1_fn: need_int_lists.then(|| {
            builder.import_helper(
                "h_list_set1",
                &[ValType::I32, ValType::I64, ValType::I64, ValType::I64],
                &[],
                ls_tbl,
            )
        }),
        list_len_fn: need_int_lists.then(|| {
            builder.import_helper(
                "h_list_len",
                &[ValType::I32, ValType::I64],
                &[ValType::I64],
                ll_tbl,
            )
        }),
        list_get1_fn: need_int_lists.then(|| {
            builder.import_helper(
                "h_list_get1",
                &[ValType::I32, ValType::I64, ValType::I64],
                &[ValType::I64],
                lg_tbl,
            )
        }),
    }
}

/// Builds a compact unboxed Tier-A `.wasm` JIT module for `ir` when eligible.
pub fn build_tier_a_wasm_module(
    ir: &MutatorIrProgram,
) -> Result<BuiltWasmJitModule, JitMutatorError> {
    if !tier_a_wasm_supported(ir) {
        return Err(JitMutatorError::UnsupportedConstruct(String::from(
            "Tier-A Wasm JIT defers resizing/complex IR to Tier-B Wasm JIT",
        )));
    }
    let mut need_crc = false;
    let mut need_adler = false;
    scan_tier_a_hashes_stmts(&ir.stmts, &mut need_crc, &mut need_adler);

    let mut builder = WasmJitModuleBuilder::new(1);
    let imports = import_tier_a_helpers(&mut builder, need_crc, need_adler, ir.num_int_lists > 0);

    // Locals: 0=ctx(i32), 1=buf_ptr(i32), 2=buf_len(i64), 3=max_size(i64),
    // 4=seed(i64), 5=fuel(i64), 6=mutated(i64), 7..7+num_vars = vars(i64), rest = temps(i64).
    let temp_base = 7 + ir.num_vars;
    let extra_i64 = {
        let mut dry = Function::new([]);
        let mut st = TierAWasmEmit {
            ctx_local: 0,
            buf_ptr_local: 1,
            buf_len_local: 2,
            max_size_local: 3,
            seed_local: 4,
            fuel_local: 5,
            mutated_local: 6,
            vars_base: 7,
            temp_i64_base: temp_base,
            extra_i64: 0,
            block_depth: 0,
            break_depths: Vec::new(),
            continue_depths: Vec::new(),
            imports,
            missing_import: core::cell::Cell::new(None),
        };
        emit_tier_a_body(&mut dry, &mut st, ir);
        if let Some(name) = st.missing_import.get() {
            return Err(JitMutatorError::CodegenError(format!(
                "missing Tier-A Wasm import: {name}"
            )));
        }
        st.extra_i64
    };

    let mut func = Function::new([(1, ValType::I32), (5 + ir.num_vars + extra_i64, ValType::I64)]);
    let mut st = TierAWasmEmit {
        ctx_local: 0,
        buf_ptr_local: 1,
        buf_len_local: 2,
        max_size_local: 3,
        seed_local: 4,
        fuel_local: 5,
        mutated_local: 6,
        vars_base: 7,
        temp_i64_base: temp_base,
        extra_i64: 0,
        block_depth: 0,
        break_depths: Vec::new(),
        continue_depths: Vec::new(),
        imports,
        missing_import: core::cell::Cell::new(None),
    };
    emit_tier_a_body(&mut func, &mut st, ir);
    if let Some(name) = st.missing_import.get() {
        return Err(JitMutatorError::CodegenError(format!("missing Tier-A Wasm import: {name}")));
    }
    func.instruction(&Instruction::End);
    builder.add_function(
        Some("main"),
        FunctionKind::JitEntry,
        &[ValType::I32],
        &[ValType::I64],
        &func,
    );
    Ok(builder.finish())
}

/// Compiles `ir` to an unboxed Tier-A Wasm JIT [`CompiledJitMutator`] when a Wasm host compiler
/// is installed, or returns `UnsupportedConstruct` to defer cleanly to Tier-B Wasm/interpreter.
pub fn compile_ir_for_wasm(ir: MutatorIrProgram) -> Result<CompiledJitMutator, JitMutatorError> {
    if !is_wasm_jit_available() {
        return Err(JitMutatorError::UnsupportedConstruct(String::from(
            "no Wasm host compiler installed; falling back to Tier-B interpreter",
        )));
    }
    let module = build_tier_a_wasm_module(&ir)?;
    let slots = WasmJitSlot::publish_module(&module)
        .map_err(|e| JitMutatorError::CodegenError(e.to_string()))?;
    let entry_addr = slots[0].as_fn_addr();
    Ok(CompiledJitMutator::from_tier_a_wasm_slot(entry_addr, module.len(), ir, slots))
}

fn emit_tier_a_body(f: &mut Function, st: &mut TierAWasmEmit, ir: &MutatorIrProgram) {
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::BUF_PTR_OFFSET, 2)));
    f.instruction(&Instruction::LocalSet(st.buf_ptr_local));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::BUF_LEN_OFFSET, 2)));
    f.instruction(&Instruction::I64ExtendI32U);
    f.instruction(&Instruction::LocalSet(st.buf_len_local));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::MAX_SIZE_OFFSET, 2)));
    f.instruction(&Instruction::I64ExtendI32U);
    f.instruction(&Instruction::LocalSet(st.max_size_local));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::SEED_OFFSET, 3)));
    f.instruction(&Instruction::LocalSet(st.seed_local));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
    f.instruction(&Instruction::LocalSet(st.fuel_local));

    for stmt in &ir.stmts {
        emit_tier_a_stmt(f, st, stmt);
    }
    st.sync_back_to_ctx(f);
    f.instruction(&Instruction::LocalGet(st.mutated_local));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64Ne);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::I64Const(JIT_STATUS_MUTATED as i64));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::I64Const(JIT_STATUS_SKIPPED as i64));
    f.instruction(&Instruction::End);
}

fn emit_tier_a_fuel(f: &mut Function, st: &TierAWasmEmit) {
    f.instruction(&Instruction::LocalGet(st.fuel_local));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalTee(st.fuel_local));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64LeS);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::LocalSet(st.fuel_local));
    st.sync_back_to_ctx(f);
    f.instruction(&Instruction::I64Const(JIT_STATUS_TIMEOUT as i64));
    f.instruction(&Instruction::Return);
    f.instruction(&Instruction::End);
}

fn emit_tier_a_stmt(f: &mut Function, st: &mut TierAWasmEmit, stmt: &MutatorStmt) {
    match stmt {
        MutatorStmt::AssignVar { var, expr } => {
            emit_tier_a_expr(f, st, expr);
            f.instruction(&Instruction::LocalSet(st.vars_base + *var));
        }
        MutatorStmt::If { cond, then_body, else_body } => {
            emit_tier_a_expr(f, st, cond);
            f.instruction(&Instruction::I64Const(0));
            f.instruction(&Instruction::I64Ne);
            f.instruction(&Instruction::If(BlockType::Empty));
            st.block_depth += 1;
            for s in then_body {
                emit_tier_a_stmt(f, st, s);
            }
            if !else_body.is_empty() {
                f.instruction(&Instruction::Else);
                for s in else_body {
                    emit_tier_a_stmt(f, st, s);
                }
            }
            st.block_depth -= 1;
            f.instruction(&Instruction::End);
        }
        MutatorStmt::While { cond, body } => emit_tier_a_while(f, st, cond, body),
        MutatorStmt::RepeatUntil { body, cond } => emit_tier_a_repeat(f, st, body, cond),
        MutatorStmt::ForRange { var, start, end, step, body } => {
            emit_tier_a_for_range(f, st, *var, (start, end, step), body);
        }
        MutatorStmt::Break => {
            if let Some(&target) = st.break_depths.last() {
                f.instruction(&Instruction::Br(st.block_depth.saturating_sub(target + 1)));
            }
        }
        MutatorStmt::Continue => {
            if let Some(&target) = st.continue_depths.last() {
                f.instruction(&Instruction::Br(st.block_depth.saturating_sub(target + 1)));
            }
        }
        MutatorStmt::IntListClear { list_id } => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const(i64::from(*list_id)));
            let fid = st.require_import(st.imports.list_clear_fn, "h_list_clear");
            f.instruction(&Instruction::Call(fid));
        }
        MutatorStmt::IntListPush { list_id, value } => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const(i64::from(*list_id)));
            emit_tier_a_expr(f, st, value);
            let fid = st.require_import(st.imports.list_push_fn, "h_list_push");
            f.instruction(&Instruction::Call(fid));
        }
        MutatorStmt::IntListSet1 { list_id, idx_1based, val } => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const(i64::from(*list_id)));
            emit_tier_a_expr(f, st, idx_1based);
            emit_tier_a_expr(f, st, val);
            let fid = st.require_import(st.imports.list_set1_fn, "h_list_set1");
            f.instruction(&Instruction::Call(fid));
        }
        MutatorStmt::SetByte0 { index, value } | MutatorStmt::SetByte1 { index, value } => {
            let one_based = matches!(stmt, MutatorStmt::SetByte1 { .. });
            emit_byte_write(f, st, index, value, one_based, false);
        }
        MutatorStmt::XorByte0 { index, mask } | MutatorStmt::XorByte1 { index, mask } => {
            let one_based = matches!(stmt, MutatorStmt::XorByte1 { .. });
            emit_byte_write(f, st, index, mask, one_based, true);
        }
        MutatorStmt::ReturnMutated => {
            f.instruction(&Instruction::I64Const(1));
            f.instruction(&Instruction::LocalSet(st.mutated_local));
            st.sync_back_to_ctx(f);
            f.instruction(&Instruction::I64Const(JIT_STATUS_MUTATED as i64));
            f.instruction(&Instruction::Return);
        }
        MutatorStmt::ReturnSkipped => {
            st.sync_back_to_ctx(f);
            f.instruction(&Instruction::I64Const(JIT_STATUS_SKIPPED as i64));
            f.instruction(&Instruction::Return);
        }
        MutatorStmt::ReturnCurrent => {
            st.sync_back_to_ctx(f);
            f.instruction(&Instruction::LocalGet(st.mutated_local));
            f.instruction(&Instruction::I64Const(0));
            f.instruction(&Instruction::I64Ne);
            f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            f.instruction(&Instruction::I64Const(JIT_STATUS_MUTATED as i64));
            f.instruction(&Instruction::Else);
            f.instruction(&Instruction::I64Const(JIT_STATUS_SKIPPED as i64));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::Return);
        }
        MutatorStmt::RaiseError { error_idx } => {
            emit_tier_a_runtime_error(f, st, *error_idx);
        }
        _ => {}
    }
}

fn emit_tier_a_runtime_error(f: &mut Function, st: &TierAWasmEmit, error_idx: u32) {
    st.sync_back_to_ctx(f);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(i64::from(error_idx)));
    f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::ERROR_CODE_OFFSET, 3)));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(JIT_STATUS_RUNTIME_ERROR as i64));
    f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::STATUS_OFFSET, 3)));
    f.instruction(&Instruction::I64Const(JIT_STATUS_RUNTIME_ERROR as i64));
    f.instruction(&Instruction::Return);
}

fn emit_tier_a_while(
    f: &mut Function,
    st: &mut TierAWasmEmit,
    cond: &MutatorExpr,
    body: &[MutatorStmt],
) {
    f.instruction(&Instruction::Block(BlockType::Empty));
    let brk = st.block_depth;
    st.block_depth += 1;
    st.break_depths.push(brk);
    f.instruction(&Instruction::Loop(BlockType::Empty));
    let cont = st.block_depth;
    st.block_depth += 1;
    st.continue_depths.push(cont);
    emit_tier_a_fuel(f, st);
    emit_tier_a_expr(f, st, cond);
    f.instruction(&Instruction::I64Eqz);
    f.instruction(&Instruction::BrIf(1));
    for s in body {
        emit_tier_a_stmt(f, st, s);
    }
    f.instruction(&Instruction::Br(0));
    st.continue_depths.pop();
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    st.break_depths.pop();
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
}

fn emit_tier_a_repeat(
    f: &mut Function,
    st: &mut TierAWasmEmit,
    body: &[MutatorStmt],
    cond: &MutatorExpr,
) {
    f.instruction(&Instruction::Block(BlockType::Empty));
    let brk = st.block_depth;
    st.block_depth += 1;
    st.break_depths.push(brk);
    f.instruction(&Instruction::Loop(BlockType::Empty));
    st.block_depth += 1;
    emit_tier_a_fuel(f, st);
    f.instruction(&Instruction::Block(BlockType::Empty));
    let cont = st.block_depth;
    st.block_depth += 1;
    st.continue_depths.push(cont);
    for s in body {
        emit_tier_a_stmt(f, st, s);
    }
    st.continue_depths.pop();
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    emit_tier_a_expr(f, st, cond);
    f.instruction(&Instruction::I64Eqz);
    f.instruction(&Instruction::BrIf(0));
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    st.break_depths.pop();
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
}

fn emit_tier_a_for_range(
    f: &mut Function,
    st: &mut TierAWasmEmit,
    var: u32,
    bounds: (&MutatorExpr, &MutatorExpr, &MutatorExpr),
    body: &[MutatorStmt],
) {
    let cur_l = st.vars_base + var;
    let end_l = st.alloc_i64();
    let step_l = st.alloc_i64();
    let rem_l = st.alloc_i64();
    emit_tier_a_expr(f, st, bounds.0);
    f.instruction(&Instruction::LocalSet(cur_l));
    emit_tier_a_expr(f, st, bounds.1);
    f.instruction(&Instruction::LocalSet(end_l));
    emit_tier_a_expr(f, st, bounds.2);
    f.instruction(&Instruction::LocalSet(step_l));

    // Exact Lua 5.4 unsigned-remaining-iteration countdown: avoids `i64::MAX`/`i64::MIN`
    // wraparound, guards `step == 0`, and eliminates per-iteration sign checks inside the loop.
    f.instruction(&Instruction::Block(BlockType::Empty));
    let brk = st.block_depth;
    st.block_depth += 1;
    st.break_depths.push(brk);

    f.instruction(&Instruction::LocalGet(step_l));
    f.instruction(&Instruction::I64Eqz);
    f.instruction(&Instruction::BrIf(0));

    f.instruction(&Instruction::LocalGet(step_l));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64GtS);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(cur_l));
    f.instruction(&Instruction::LocalGet(end_l));
    f.instruction(&Instruction::I64GtS);
    f.instruction(&Instruction::BrIf(1));
    f.instruction(&Instruction::LocalGet(end_l));
    f.instruction(&Instruction::LocalGet(cur_l));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalGet(step_l));
    f.instruction(&Instruction::I64DivU);
    f.instruction(&Instruction::LocalSet(rem_l));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(cur_l));
    f.instruction(&Instruction::LocalGet(end_l));
    f.instruction(&Instruction::I64LtS);
    f.instruction(&Instruction::BrIf(1));
    f.instruction(&Instruction::LocalGet(cur_l));
    f.instruction(&Instruction::LocalGet(end_l));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::LocalGet(step_l));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::I64DivU);
    f.instruction(&Instruction::LocalSet(rem_l));
    f.instruction(&Instruction::End);

    f.instruction(&Instruction::Loop(BlockType::Empty));
    st.block_depth += 1;
    emit_tier_a_fuel(f, st);
    f.instruction(&Instruction::Block(BlockType::Empty));
    let cont = st.block_depth;
    st.block_depth += 1;
    st.continue_depths.push(cont);
    for s in body {
        emit_tier_a_stmt(f, st, s);
    }
    st.continue_depths.pop();
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(rem_l));
    f.instruction(&Instruction::I64Eqz);
    f.instruction(&Instruction::BrIf(1));
    f.instruction(&Instruction::LocalGet(rem_l));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalSet(rem_l));
    f.instruction(&Instruction::LocalGet(cur_l));
    f.instruction(&Instruction::LocalGet(step_l));
    f.instruction(&Instruction::I64Add);
    f.instruction(&Instruction::LocalSet(cur_l));
    f.instruction(&Instruction::Br(0));
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    st.break_depths.pop();
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
}

fn emit_byte_write(
    f: &mut Function,
    st: &mut TierAWasmEmit,
    index: &MutatorExpr,
    value: &MutatorExpr,
    one_based: bool,
    is_xor: bool,
) {
    let idx_l = st.alloc_i64();
    let val_l = st.alloc_i64();
    emit_tier_a_expr(f, st, index);
    if one_based {
        f.instruction(&Instruction::I64Const(1));
        f.instruction(&Instruction::I64Sub);
    }
    f.instruction(&Instruction::LocalSet(idx_l));
    emit_tier_a_expr(f, st, value);
    f.instruction(&Instruction::LocalSet(val_l));

    f.instruction(&Instruction::LocalGet(idx_l));
    f.instruction(&Instruction::LocalGet(st.buf_len_local));
    f.instruction(&Instruction::I64LtU);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(st.buf_ptr_local));
    f.instruction(&Instruction::LocalGet(idx_l));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::I32Add);
    if is_xor {
        f.instruction(&Instruction::LocalGet(st.buf_ptr_local));
        f.instruction(&Instruction::LocalGet(idx_l));
        f.instruction(&Instruction::I32WrapI64);
        f.instruction(&Instruction::I32Add);
        f.instruction(&Instruction::I32Load8U(mem_arg(0, 0)));
        f.instruction(&Instruction::LocalGet(val_l));
        f.instruction(&Instruction::I32WrapI64);
        f.instruction(&Instruction::I32Xor);
    } else {
        f.instruction(&Instruction::LocalGet(val_l));
        f.instruction(&Instruction::I32WrapI64);
    }
    f.instruction(&Instruction::I32Store8(mem_arg(0, 0)));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::LocalSet(st.mutated_local));
    f.instruction(&Instruction::End);
}

fn emit_tier_a_expr(f: &mut Function, st: &mut TierAWasmEmit, expr: &MutatorExpr) {
    match expr {
        MutatorExpr::Const(v) => {
            f.instruction(&Instruction::I64Const(*v));
        }
        MutatorExpr::Var(v) => {
            f.instruction(&Instruction::LocalGet(st.vars_base + *v));
        }
        MutatorExpr::BufLen => {
            f.instruction(&Instruction::LocalGet(st.buf_len_local));
        }
        MutatorExpr::MaxSize => {
            f.instruction(&Instruction::LocalGet(st.max_size_local));
        }
        MutatorExpr::GetByte0(idx) | MutatorExpr::GetByte1(idx) => {
            emit_tier_a_get_byte(f, st, idx, matches!(expr, MutatorExpr::GetByte1(_)));
        }
        MutatorExpr::RandBelow(bound) => emit_tier_a_rand_below(f, st, bound),
        MutatorExpr::Crc32Range1 { start, end, .. } => {
            let fid = st.require_import(st.imports.crc32_fn, "h_crc32");
            emit_tier_a_hash_range(f, st, start, end, fid);
        }
        MutatorExpr::Adler32Range1 { start, end, .. } => {
            let fid = st.require_import(st.imports.adler32_fn, "h_adler32");
            emit_tier_a_hash_range(f, st, start, end, fid);
        }
        MutatorExpr::IntListLen { list_id } => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const(i64::from(*list_id)));
            let fid = st.require_import(st.imports.list_len_fn, "h_list_len");
            f.instruction(&Instruction::Call(fid));
        }
        MutatorExpr::IntListGet1 { list_id, index } => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const(i64::from(*list_id)));
            emit_tier_a_expr(f, st, index);
            let fid = st.require_import(st.imports.list_get1_fn, "h_list_get1");
            f.instruction(&Instruction::Call(fid));
        }
        MutatorExpr::BitNot(a) => {
            emit_tier_a_expr(f, st, a);
            f.instruction(&Instruction::I64Const(-1));
            f.instruction(&Instruction::I64Xor);
        }
        MutatorExpr::Div(a, b) => emit_tier_a_floor_div_mod(f, st, a, b, false),
        MutatorExpr::Mod(a, b) => emit_tier_a_floor_div_mod(f, st, a, b, true),
        MutatorExpr::Assert { cond, val, error_idx } => {
            emit_tier_a_expr(f, st, cond);
            f.instruction(&Instruction::I64Eqz);
            f.instruction(&Instruction::If(BlockType::Empty));
            emit_tier_a_runtime_error(f, st, *error_idx);
            f.instruction(&Instruction::End);
            emit_tier_a_expr(f, st, val);
        }
        MutatorExpr::Select { cond, then_val, else_val } => {
            emit_tier_a_expr(f, st, cond);
            f.instruction(&Instruction::I64Const(0));
            f.instruction(&Instruction::I64Ne);
            f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            emit_tier_a_expr(f, st, then_val);
            f.instruction(&Instruction::Else);
            emit_tier_a_expr(f, st, else_val);
            f.instruction(&Instruction::End);
        }
        other => emit_tier_a_binop_or_cmp(f, st, other),
    }
}

fn emit_tier_a_binop_or_cmp(f: &mut Function, st: &mut TierAWasmEmit, expr: &MutatorExpr) {
    match expr {
        MutatorExpr::Add(a, b)
        | MutatorExpr::Sub(a, b)
        | MutatorExpr::Mul(a, b)
        | MutatorExpr::BitAnd(a, b)
        | MutatorExpr::BitOr(a, b)
        | MutatorExpr::BitXor(a, b)
        | MutatorExpr::Shl(a, b)
        | MutatorExpr::Shr(a, b)
        | MutatorExpr::Ushr(a, b) => {
            emit_tier_a_expr(f, st, a);
            emit_tier_a_expr(f, st, b);
            let instr = match expr {
                MutatorExpr::Add(_, _) => Instruction::I64Add,
                MutatorExpr::Sub(_, _) => Instruction::I64Sub,
                MutatorExpr::Mul(_, _) => Instruction::I64Mul,
                MutatorExpr::BitAnd(_, _) => Instruction::I64And,
                MutatorExpr::BitOr(_, _) => Instruction::I64Or,
                MutatorExpr::BitXor(_, _) => Instruction::I64Xor,
                MutatorExpr::Shl(_, _) => Instruction::I64Shl,
                MutatorExpr::Shr(_, _) => Instruction::I64ShrS,
                _ => Instruction::I64ShrU,
            };
            f.instruction(&instr);
        }
        MutatorExpr::CmpEq(a, b)
        | MutatorExpr::CmpNe(a, b)
        | MutatorExpr::CmpLt(a, b)
        | MutatorExpr::CmpLe(a, b)
        | MutatorExpr::CmpGt(a, b)
        | MutatorExpr::CmpGe(a, b)
        | MutatorExpr::CmpUlt(a, b) => {
            emit_tier_a_expr(f, st, a);
            emit_tier_a_expr(f, st, b);
            let instr = match expr {
                MutatorExpr::CmpEq(_, _) => Instruction::I64Eq,
                MutatorExpr::CmpNe(_, _) => Instruction::I64Ne,
                MutatorExpr::CmpLt(_, _) => Instruction::I64LtS,
                MutatorExpr::CmpLe(_, _) => Instruction::I64LeS,
                MutatorExpr::CmpGt(_, _) => Instruction::I64GtS,
                MutatorExpr::CmpGe(_, _) => Instruction::I64GeS,
                _ => Instruction::I64LtU,
            };
            f.instruction(&instr);
            f.instruction(&Instruction::I64ExtendI32U);
        }
        _ => {
            f.instruction(&Instruction::I64Const(0));
        }
    }
}

fn emit_tier_a_floor_div_mod(
    f: &mut Function,
    st: &mut TierAWasmEmit,
    lhs: &MutatorExpr,
    rhs: &MutatorExpr,
    is_mod: bool,
) {
    let a_l = st.alloc_i64();
    let b_l = st.alloc_i64();
    let r_l = st.alloc_i64();
    emit_tier_a_expr(f, st, lhs);
    f.instruction(&Instruction::LocalSet(a_l));
    emit_tier_a_expr(f, st, rhs);
    f.instruction(&Instruction::LocalSet(b_l));

    f.instruction(&Instruction::LocalGet(b_l));
    f.instruction(&Instruction::I64Eqz);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(b_l));
    f.instruction(&Instruction::I64Const(-1));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    if is_mod {
        f.instruction(&Instruction::I64Const(0));
    } else {
        f.instruction(&Instruction::I64Const(0));
        f.instruction(&Instruction::LocalGet(a_l));
        f.instruction(&Instruction::I64Sub);
    }
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(a_l));
    f.instruction(&Instruction::LocalGet(b_l));
    f.instruction(&Instruction::I64RemS);
    f.instruction(&Instruction::LocalTee(r_l));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64Ne);
    f.instruction(&Instruction::LocalGet(r_l));
    f.instruction(&Instruction::LocalGet(b_l));
    f.instruction(&Instruction::I64Xor);
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64LtS);
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    if is_mod {
        f.instruction(&Instruction::LocalGet(r_l));
        f.instruction(&Instruction::LocalGet(b_l));
        f.instruction(&Instruction::I64Add);
    } else {
        f.instruction(&Instruction::LocalGet(a_l));
        f.instruction(&Instruction::LocalGet(b_l));
        f.instruction(&Instruction::I64DivS);
        f.instruction(&Instruction::I64Const(1));
        f.instruction(&Instruction::I64Sub);
    }
    f.instruction(&Instruction::Else);
    if is_mod {
        f.instruction(&Instruction::LocalGet(r_l));
    } else {
        f.instruction(&Instruction::LocalGet(a_l));
        f.instruction(&Instruction::LocalGet(b_l));
        f.instruction(&Instruction::I64DivS);
    }
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
}

fn emit_tier_a_get_byte(
    f: &mut Function,
    st: &mut TierAWasmEmit,
    idx: &MutatorExpr,
    one_based: bool,
) {
    let idx_l = st.alloc_i64();
    emit_tier_a_expr(f, st, idx);
    if one_based {
        f.instruction(&Instruction::I64Const(1));
        f.instruction(&Instruction::I64Sub);
    }
    f.instruction(&Instruction::LocalTee(idx_l));
    f.instruction(&Instruction::LocalGet(st.buf_len_local));
    f.instruction(&Instruction::I64LtU);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::LocalGet(st.buf_ptr_local));
    f.instruction(&Instruction::LocalGet(idx_l));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::I64Load8U(mem_arg(0, 0)));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::End);
}

fn emit_tier_a_rand_below(f: &mut Function, st: &mut TierAWasmEmit, bound: &MutatorExpr) {
    let b_l = st.alloc_i64();
    let z_l = st.alloc_i64();
    emit_tier_a_expr(f, st, bound);
    f.instruction(&Instruction::LocalTee(b_l));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64GtS);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::LocalGet(st.seed_local));
    f.instruction(&Instruction::I64Const(SPLITMIX_GAMMA as i64));
    f.instruction(&Instruction::I64Add);
    f.instruction(&Instruction::LocalTee(st.seed_local));
    f.instruction(&Instruction::LocalSet(z_l));
    f.instruction(&Instruction::LocalGet(z_l));
    f.instruction(&Instruction::LocalGet(z_l));
    f.instruction(&Instruction::I64Const(30));
    f.instruction(&Instruction::I64ShrU);
    f.instruction(&Instruction::I64Xor);
    f.instruction(&Instruction::I64Const(SPLITMIX_MUL1 as i64));
    f.instruction(&Instruction::I64Mul);
    f.instruction(&Instruction::LocalSet(z_l));
    f.instruction(&Instruction::LocalGet(z_l));
    f.instruction(&Instruction::LocalGet(z_l));
    f.instruction(&Instruction::I64Const(27));
    f.instruction(&Instruction::I64ShrU);
    f.instruction(&Instruction::I64Xor);
    f.instruction(&Instruction::I64Const(SPLITMIX_MUL2 as i64));
    f.instruction(&Instruction::I64Mul);
    f.instruction(&Instruction::LocalSet(z_l));
    f.instruction(&Instruction::LocalGet(z_l));
    f.instruction(&Instruction::LocalGet(z_l));
    f.instruction(&Instruction::I64Const(31));
    f.instruction(&Instruction::I64ShrU);
    f.instruction(&Instruction::I64Xor);
    f.instruction(&Instruction::LocalGet(b_l));
    f.instruction(&Instruction::I64RemU);
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::End);
}

fn emit_tier_a_hash_range(
    f: &mut Function,
    st: &mut TierAWasmEmit,
    start: &MutatorExpr,
    end: &MutatorExpr,
    fn_idx: u32,
) {
    let s_l = st.alloc_i64();
    let e_l = st.alloc_i64();
    emit_tier_a_expr(f, st, start);
    f.instruction(&Instruction::LocalSet(s_l));
    emit_tier_a_expr(f, st, end);
    f.instruction(&Instruction::LocalSet(e_l));
    f.instruction(&Instruction::LocalGet(st.buf_ptr_local));
    f.instruction(&Instruction::LocalGet(st.buf_len_local));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalGet(s_l));
    f.instruction(&Instruction::LocalGet(e_l));
    f.instruction(&Instruction::Call(fn_idx));
}
