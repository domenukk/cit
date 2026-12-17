//! Lazy WebAssembly runtime helper import table for Tier-B Lua 5.4 Wasm JIT compilation.
//!
//! Declares only the `jit_gen_*` helpers actually referenced by a compiled module so emitted
//! `.wasm` binaries remain compact and fast for V8/SpiderMonkey/JSC/Wasmtime to compile.

use cit::wasm::wasm_encoder::ValType;
use cit::wasm::WasmJitModuleBuilder;

use super::super::metatables::{
    jit_gen_alloc_local_upval, jit_gen_close_var, jit_gen_closure_new, jit_gen_get_global_env,
    jit_gen_iter_init, jit_gen_iter_next, jit_gen_iter_release, jit_gen_table_reserve_nil_array,
    jit_gen_unwind_upval_trail,
};
use super::super::runtime::{
    ctx_and_arena, jit_gen_arith, jit_gen_bitop, jit_gen_box_int, jit_gen_buf_get,
    jit_gen_buf_set_byte, jit_gen_call, jit_gen_call_reg, jit_gen_cmp, jit_gen_concat,
    jit_gen_forprep_ctx, jit_gen_get_arg, jit_gen_get_buf, jit_gen_get_multi_ret,
    jit_gen_prepare_tail_call, jit_gen_prepare_tail_call_reg, jit_gen_prepend_multi_ret,
    jit_gen_push_arg, jit_gen_push_multi_ret, jit_gen_set_buf, jit_gen_table_get,
    jit_gen_table_new, jit_gen_table_set, jit_gen_temp_root_pop, jit_gen_temp_root_push,
    jit_gen_unary, jit_gen_upval_get, jit_gen_upval_set, jit_gen_vararg_first,
};
use super::super::runtime_builtins::debug_hooks::jit_gen_line_hook;
use super::super::runtime_builtins::{jit_gen_builtin_call, jit_gen_builtin_call_reg};
use super::super::utf8_lib::{
    jit_gen_push_multirets, jit_gen_push_varargs, jit_gen_table_append_multirets,
    jit_gen_table_append_varargs,
};
use super::super::DYN_NIL;
use crate::jit::mutator_jit::state_store::jit_gen_finish_preamble_init;
use crate::jit::mutator_jit::JitMutatorContext;

/// Reserve `num_vars` initialized root slots on `arena.wasm_frame_roots` for a Wasm frame.
pub(crate) extern "C" fn jit_gen_wasm_roots_push(
    ctx_ptr: *mut JitMutatorContext,
    num_vars: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the active `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return 0;
    };
    let base = arena.wasm_frame_roots.len();
    arena.wasm_frame_roots.resize(base.saturating_add(num_vars as usize), DYN_NIL);
    ctx.wasm_roots_ptr = arena.wasm_frame_roots.as_mut_ptr();
    ctx.wasm_roots_len = arena.wasm_frame_roots.len();
    base as u64
}

/// Truncate `arena.wasm_frame_roots` back to `base_idx` on Wasm frame exit or abort.
pub(crate) extern "C" fn jit_gen_wasm_roots_truncate(
    ctx_ptr: *mut JitMutatorContext,
    base_idx: u64,
) {
    // SAFETY: `ctx_ptr` points to the active `JitMutatorContext`.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        let b = base_idx as usize;
        if arena.wasm_frame_roots.len() > b {
            arena.wasm_frame_roots.truncate(b);
        }
        ctx.wasm_roots_ptr = arena.wasm_frame_roots.as_mut_ptr();
        ctx.wasm_roots_len = arena.wasm_frame_roots.len();
    }
}

/// Enumerates every `extern "C"` Tier-B runtime helper callable from emitted WebAssembly JIT code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub(super) enum WasmGenHelper {
    Arith = 0,
    Bitop,
    Unary,
    Cmp,
    Concat,
    TableNew,
    TableGet,
    TableSet,
    TableAppendVarargs,
    TableAppendMultirets,
    BufGet,
    BufSetByte,
    GetBuf,
    SetBuf,
    GetGlobalEnv,
    VarargFirst,
    ClosureNew,
    AllocLocalUpval,
    UnwindUpvalTrail,
    UpvalGet,
    UpvalSet,
    PushArg,
    PushVarargs,
    PushMultirets,
    GetArg,
    Call,
    CallReg,
    BuiltinCall,
    BuiltinCallReg,
    PushMultiRet,
    GetMultiRet,
    PrependMultiRet,
    ForprepCtx,
    IterInit,
    IterNext,
    IterRelease,
    PrepareTailCall,
    PrepareTailCallReg,
    CloseVar,
    BoxInt,
    FinishPreambleInit,
    LineHook,
    TempRootPush,
    TempRootPop,
    WasmRootsPush,
    WasmRootsTruncate,
    TableReserveNilArray,
}

pub(super) const WASM_GEN_HELPER_COUNT: usize = 47;

impl WasmGenHelper {
    pub(super) const ALL: [Self; WASM_GEN_HELPER_COUNT] = [
        Self::Arith,
        Self::Bitop,
        Self::Unary,
        Self::Cmp,
        Self::Concat,
        Self::TableNew,
        Self::TableGet,
        Self::TableSet,
        Self::TableAppendVarargs,
        Self::TableAppendMultirets,
        Self::BufGet,
        Self::BufSetByte,
        Self::GetBuf,
        Self::SetBuf,
        Self::GetGlobalEnv,
        Self::VarargFirst,
        Self::ClosureNew,
        Self::AllocLocalUpval,
        Self::UnwindUpvalTrail,
        Self::UpvalGet,
        Self::UpvalSet,
        Self::PushArg,
        Self::PushVarargs,
        Self::PushMultirets,
        Self::GetArg,
        Self::Call,
        Self::CallReg,
        Self::BuiltinCall,
        Self::BuiltinCallReg,
        Self::PushMultiRet,
        Self::GetMultiRet,
        Self::PrependMultiRet,
        Self::ForprepCtx,
        Self::IterInit,
        Self::IterNext,
        Self::IterRelease,
        Self::PrepareTailCall,
        Self::PrepareTailCallReg,
        Self::CloseVar,
        Self::BoxInt,
        Self::FinishPreambleInit,
        Self::LineHook,
        Self::TempRootPush,
        Self::TempRootPop,
        Self::WasmRootsPush,
        Self::WasmRootsTruncate,
        Self::TableReserveNilArray,
    ];

    pub(super) const fn import_name(self) -> &'static str {
        match self {
            Self::Arith => "g_arith",
            Self::Bitop => "g_bitop",
            Self::Unary => "g_unary",
            Self::Cmp => "g_cmp",
            Self::Concat => "g_concat",
            Self::TableNew => "g_tnew",
            Self::TableGet => "g_tget",
            Self::TableSet => "g_tset",
            Self::TableAppendVarargs => "g_tappv",
            Self::TableAppendMultirets => "g_tappm",
            Self::BufGet => "g_bget",
            Self::BufSetByte => "g_bset",
            Self::GetBuf => "g_gbuf",
            Self::SetBuf => "g_sbuf",
            Self::GetGlobalEnv => "g_genv",
            Self::VarargFirst => "g_va1",
            Self::ClosureNew => "g_cnew",
            Self::AllocLocalUpval => "g_auv",
            Self::UnwindUpvalTrail => "g_uuv",
            Self::UpvalGet => "g_uvg",
            Self::UpvalSet => "g_uvs",
            Self::PushArg => "g_parg",
            Self::PushVarargs => "g_pva",
            Self::PushMultirets => "g_pmr",
            Self::GetArg => "g_garg",
            Self::Call => "g_call",
            Self::CallReg => "g_callr",
            Self::BuiltinCall => "g_bcall",
            Self::BuiltinCallReg => "g_bcallr",
            Self::PushMultiRet => "g_pushmr",
            Self::GetMultiRet => "g_getmr",
            Self::PrependMultiRet => "g_premr",
            Self::ForprepCtx => "g_forp",
            Self::IterInit => "g_iinit",
            Self::IterNext => "g_inext",
            Self::IterRelease => "g_irel",
            Self::PrepareTailCall => "g_tcall",
            Self::PrepareTailCallReg => "g_tcallr",
            Self::CloseVar => "g_close",
            Self::BoxInt => "g_bint",
            Self::FinishPreambleInit => "g_fpre",
            Self::LineHook => "g_lhook",
            Self::TempRootPush => "g_trpush",
            Self::TempRootPop => "g_trpop",
            Self::WasmRootsPush => "g_wrpush",
            Self::WasmRootsTruncate => "g_wrtrunc",
            Self::TableReserveNilArray => "g_tresnil",
        }
    }

    pub(super) const fn signature(self) -> (&'static [ValType], &'static [ValType]) {
        use ValType::{I32, I64};
        match self {
            Self::TableNew | Self::GetBuf | Self::GetGlobalEnv => (&[I32], &[I64]),
            Self::FinishPreambleInit => (&[I32], &[]),
            Self::SetBuf
            | Self::AllocLocalUpval
            | Self::UnwindUpvalTrail
            | Self::PushArg
            | Self::PrependMultiRet
            | Self::IterRelease
            | Self::LineHook
            | Self::TempRootPush
            | Self::TempRootPop
            | Self::WasmRootsTruncate => (&[I32, I64], &[]),
            Self::BufGet
            | Self::VarargFirst
            | Self::ClosureNew
            | Self::UpvalGet
            | Self::PushVarargs
            | Self::PushMultirets
            | Self::GetMultiRet
            | Self::IterNext
            | Self::BoxInt
            | Self::WasmRootsPush => (&[I32, I64], &[I64]),
            Self::BufSetByte
            | Self::UpvalSet
            | Self::PushMultiRet
            | Self::CloseVar
            | Self::PrepareTailCall => (&[I32, I64, I64], &[]),
            Self::Unary
            | Self::Concat
            | Self::TableGet
            | Self::Call
            | Self::BuiltinCall
            | Self::IterInit => (&[I32, I64, I64], &[I64]),
            Self::TableSet
            | Self::TableAppendVarargs
            | Self::TableAppendMultirets
            | Self::TableReserveNilArray => (&[I32, I64, I64, I64], &[]),
            Self::Arith | Self::Bitop | Self::Cmp | Self::GetArg | Self::ForprepCtx => {
                (&[I32, I64, I64, I64], &[I64])
            }
            Self::PrepareTailCallReg => (&[I32, I64, I64, I64, I64, I64], &[]),
            Self::CallReg | Self::BuiltinCallReg => (&[I32, I64, I64, I64, I64, I64], &[I64]),
        }
    }

    /// Returns the runtime function-table index of this helper on `wasm32` (or a deterministic
    /// non-zero ID on native targets for offline `.wasm` module validation).
    #[cfg(target_family = "wasm")]
    pub(super) fn table_index(self) -> u32 {
        match self {
            Self::Arith => jit_gen_arith as *const () as usize as u32,
            Self::Bitop => jit_gen_bitop as *const () as usize as u32,
            Self::Unary => jit_gen_unary as *const () as usize as u32,
            Self::Cmp => jit_gen_cmp as *const () as usize as u32,
            Self::Concat => jit_gen_concat as *const () as usize as u32,
            Self::TableNew => jit_gen_table_new as *const () as usize as u32,
            Self::TableGet => jit_gen_table_get as *const () as usize as u32,
            Self::TableSet => jit_gen_table_set as *const () as usize as u32,
            Self::TableAppendVarargs => jit_gen_table_append_varargs as *const () as usize as u32,
            Self::TableAppendMultirets => {
                jit_gen_table_append_multirets as *const () as usize as u32
            }
            Self::BufGet => jit_gen_buf_get as *const () as usize as u32,
            Self::BufSetByte => jit_gen_buf_set_byte as *const () as usize as u32,
            Self::GetBuf => jit_gen_get_buf as *const () as usize as u32,
            Self::SetBuf => jit_gen_set_buf as *const () as usize as u32,
            Self::GetGlobalEnv => jit_gen_get_global_env as *const () as usize as u32,
            Self::VarargFirst => jit_gen_vararg_first as *const () as usize as u32,
            Self::ClosureNew => jit_gen_closure_new as *const () as usize as u32,
            Self::AllocLocalUpval => jit_gen_alloc_local_upval as *const () as usize as u32,
            Self::UnwindUpvalTrail => jit_gen_unwind_upval_trail as *const () as usize as u32,
            Self::UpvalGet => jit_gen_upval_get as *const () as usize as u32,
            Self::UpvalSet => jit_gen_upval_set as *const () as usize as u32,
            Self::PushArg => jit_gen_push_arg as *const () as usize as u32,
            Self::PushVarargs => jit_gen_push_varargs as *const () as usize as u32,
            Self::PushMultirets => jit_gen_push_multirets as *const () as usize as u32,
            Self::GetArg => jit_gen_get_arg as *const () as usize as u32,
            Self::Call => jit_gen_call as *const () as usize as u32,
            Self::CallReg => jit_gen_call_reg as *const () as usize as u32,
            Self::BuiltinCall => jit_gen_builtin_call as *const () as usize as u32,
            Self::BuiltinCallReg => jit_gen_builtin_call_reg as *const () as usize as u32,
            Self::PushMultiRet => jit_gen_push_multi_ret as *const () as usize as u32,
            Self::GetMultiRet => jit_gen_get_multi_ret as *const () as usize as u32,
            Self::PrependMultiRet => jit_gen_prepend_multi_ret as *const () as usize as u32,
            Self::ForprepCtx => jit_gen_forprep_ctx as *const () as usize as u32,
            Self::IterInit => jit_gen_iter_init as *const () as usize as u32,
            Self::IterNext => jit_gen_iter_next as *const () as usize as u32,
            Self::IterRelease => jit_gen_iter_release as *const () as usize as u32,
            Self::PrepareTailCall => jit_gen_prepare_tail_call as *const () as usize as u32,
            Self::PrepareTailCallReg => jit_gen_prepare_tail_call_reg as *const () as usize as u32,
            Self::CloseVar => jit_gen_close_var as *const () as usize as u32,
            Self::BoxInt => jit_gen_box_int as *const () as usize as u32,
            Self::FinishPreambleInit => jit_gen_finish_preamble_init as *const () as usize as u32,
            Self::LineHook => jit_gen_line_hook as *const () as usize as u32,
            Self::TempRootPush => jit_gen_temp_root_push as *const () as usize as u32,
            Self::TempRootPop => jit_gen_temp_root_pop as *const () as usize as u32,
            Self::WasmRootsPush => jit_gen_wasm_roots_push as *const () as usize as u32,
            Self::WasmRootsTruncate => jit_gen_wasm_roots_truncate as *const () as usize as u32,
            Self::TableReserveNilArray => {
                jit_gen_table_reserve_nil_array as *const () as usize as u32
            }
        }
    }

    /// Returns a deterministic non-zero ID on native targets for offline `.wasm` module validation.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn table_index(self) -> u32 {
        let _ = (
            jit_gen_arith as *const (),
            jit_gen_bitop as *const (),
            jit_gen_unary as *const (),
            jit_gen_cmp as *const (),
            jit_gen_concat as *const (),
            jit_gen_table_new as *const (),
            jit_gen_table_get as *const (),
            jit_gen_table_set as *const (),
            jit_gen_table_append_varargs as *const (),
            jit_gen_table_append_multirets as *const (),
            jit_gen_buf_get as *const (),
            jit_gen_buf_set_byte as *const (),
            jit_gen_get_buf as *const (),
            jit_gen_set_buf as *const (),
            jit_gen_get_global_env as *const (),
            jit_gen_vararg_first as *const (),
            jit_gen_closure_new as *const (),
            jit_gen_alloc_local_upval as *const (),
            jit_gen_unwind_upval_trail as *const (),
            jit_gen_upval_get as *const (),
            jit_gen_upval_set as *const (),
            jit_gen_push_arg as *const (),
            jit_gen_push_varargs as *const (),
            jit_gen_push_multirets as *const (),
            jit_gen_get_arg as *const (),
            jit_gen_call as *const (),
            jit_gen_call_reg as *const (),
            jit_gen_builtin_call as *const (),
            jit_gen_builtin_call_reg as *const (),
            jit_gen_push_multi_ret as *const (),
            jit_gen_get_multi_ret as *const (),
            jit_gen_prepend_multi_ret as *const (),
            jit_gen_forprep_ctx as *const (),
            jit_gen_iter_init as *const (),
            jit_gen_iter_next as *const (),
            jit_gen_iter_release as *const (),
            jit_gen_prepare_tail_call as *const (),
            jit_gen_prepare_tail_call_reg as *const (),
            jit_gen_close_var as *const (),
            jit_gen_box_int as *const (),
            jit_gen_finish_preamble_init as *const (),
            jit_gen_line_hook as *const (),
            jit_gen_temp_root_push as *const (),
            jit_gen_temp_root_pop as *const (),
            jit_gen_wasm_roots_push as *const (),
            jit_gen_wasm_roots_truncate as *const (),
            jit_gen_table_reserve_nil_array as *const (),
        );
        (self as u32) + 1
    }
}

/// Bitmask-indexed map of imported Wasm helper function indices (`u32`).
pub(super) struct WasmHelperIds {
    ids: [Option<u32>; WASM_GEN_HELPER_COUNT],
}

impl WasmHelperIds {
    /// Imports all helpers present in `used_mask` into `module` and returns their exact Wasm
    /// function indices.
    pub(super) fn import_used(module: &mut WasmJitModuleBuilder, used_mask: u64) -> Self {
        let mut ids = [None; WASM_GEN_HELPER_COUNT];
        for h in WasmGenHelper::ALL {
            if (used_mask & (1u64 << (h as usize))) != 0 {
                let (params, results) = h.signature();
                let fid = module.import_helper(h.import_name(), params, results, h.table_index());
                ids[h as usize] = Some(fid);
            }
        }
        Self { ids }
    }

    #[inline]
    pub(super) fn try_get(&self, helper: WasmGenHelper) -> Option<u32> {
        self.ids[helper as usize]
    }
}
