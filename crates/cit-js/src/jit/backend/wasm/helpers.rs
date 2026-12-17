//! Lazy WebAssembly runtime helper import table for `cit-js` Wasm 2.0 + SIMD128 JIT codegen.
//!
//! Only helpers actually referenced by a compiled unit (or its direct callees) are imported under
//! `"env"`, keeping emitted `.wasm` binaries compact and fast for host Wasm compilers.

use cit::wasm::wasm_encoder::ValType;
use cit::wasm::WasmJitModuleBuilder;

use crate::value::{
    boajit_rt_f64_to_int32, boajit_rt_fmod, boajit_rt_math_binary, boajit_rt_math_unary, JitValue,
};

/// Heap/TypedArray/Object allocation bridge for Wasm JIT `OpCode::Alloc`.
///
/// Returns the allocated `ObjHeader*` zero-extended as `u64`, or `0` on OOM / invalid shape
/// (which the caller treats as a fail-closed whole-unit deopt bail).
pub(crate) extern "C" fn boajit_wasm_alloc(count: i32, shape_id: i32) -> u64 {
    if count < 0 || (count as usize) > crate::value::MAX_NATIVE_ALLOC_ELEMS {
        return 0;
    }
    let mut out = JitValue::undefined();
    // SAFETY: `&raw mut out` is a valid, aligned, writable stack `JitValue` slot.
    unsafe {
        crate::value::boajit_rt_alloc(&raw mut out, count, shape_id as u32);
    }
    out.payload
}

/// Enumerates every `extern "C"` runtime helper callable from `cit-js` WebAssembly JIT modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub(super) enum WasmJsHelper {
    Fmod = 0,
    ToInt32,
    Alloc,
    MathUnary,
    MathBinary,
}

const WASM_JS_HELPER_COUNT: usize = 5;

impl WasmJsHelper {
    const ALL: [Self; WASM_JS_HELPER_COUNT] =
        [Self::Fmod, Self::ToInt32, Self::Alloc, Self::MathUnary, Self::MathBinary];

    const fn import_name(self) -> &'static str {
        match self {
            Self::Fmod => "j_fmod",
            Self::ToInt32 => "j_to_i32",
            Self::Alloc => "j_alloc",
            Self::MathUnary => "j_math1",
            Self::MathBinary => "j_math2",
        }
    }

    const fn signature(self) -> (&'static [ValType], &'static [ValType]) {
        use ValType::{F64, I32, I64};
        match self {
            Self::Fmod => (&[F64, F64], &[F64]),
            Self::ToInt32 => (&[F64], &[I32]),
            Self::Alloc => (&[I32, I32], &[I64]),
            Self::MathUnary => (&[I32, F64], &[F64]),
            Self::MathBinary => (&[I32, F64, F64], &[F64]),
        }
    }

    fn table_index(self) -> u32 {
        #[cfg(target_family = "wasm")]
        {
            match self {
                Self::Fmod => boajit_rt_fmod as *const () as usize as u32,
                Self::ToInt32 => boajit_rt_f64_to_int32 as *const () as usize as u32,
                Self::Alloc => boajit_wasm_alloc as *const () as usize as u32,
                Self::MathUnary => boajit_rt_math_unary as *const () as usize as u32,
                Self::MathBinary => boajit_rt_math_binary as *const () as usize as u32,
            }
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let _ = (
                boajit_rt_fmod as *const (),
                boajit_rt_f64_to_int32 as *const (),
                boajit_wasm_alloc as *const (),
                boajit_rt_math_unary as *const (),
                boajit_rt_math_binary as *const (),
            );
            (self as u32) + 1
        }
    }
}

/// Resolved imported function index table for one `.wasm` module build.
pub(super) struct WasmJsHelperIds {
    ids: [Option<u32>; WASM_JS_HELPER_COUNT],
}

impl WasmJsHelperIds {
    pub(super) fn import_used(builder: &mut WasmJitModuleBuilder, used_mask: u32) -> Self {
        let mut ids = [None; WASM_JS_HELPER_COUNT];
        for h in WasmJsHelper::ALL {
            if (used_mask & (1u32 << (h as usize))) != 0 {
                let (params, results) = h.signature();
                let idx = builder.import_helper(h.import_name(), params, results, h.table_index());
                ids[h as usize] = Some(idx);
            }
        }
        Self { ids }
    }

    #[inline]
    pub(super) fn get(&self, h: WasmJsHelper) -> Result<u32, crate::jit::backend::BackendError> {
        self.ids[h as usize].ok_or(crate::jit::backend::BackendError::UnsupportedShape(
            "wasm: WasmJsHelper used without being scanned",
        ))
    }
}
