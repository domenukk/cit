//! Real Z3 SMT integration via native libz3 FFI (Contract C4).
//!
//! Fail-closed by design: only a definitive `Unsat` result authorizes an optimization;
//! any parse/creation error, interior NUL, or `SAT`/`UNKNOWN` result maps conservatively.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::sync::OnceLock;

// Opaque Z3 handle types (all are pointers in the C API).
type Z3Config = *mut c_void;
type Z3Context = *mut c_void;
type Z3Solver = *mut c_void;
type Z3Ast = *mut c_void;
type Z3AstVector = *mut c_void;
type Z3Params = *mut c_void;
type Z3Symbol = *mut c_void; // only ever passed as null here
type Z3Sort = *mut c_void; // only ever passed as null here
type Z3FuncDecl = *mut c_void; // only ever passed as null here
type Z3String = *const c_char;
// Z3 error handler; we install a null handler so Z3 records codes instead of aborting.
type Z3ErrorHandler = Option<extern "C" fn(Z3Context, c_int)>;

#[cfg(unix)]
const RTLD_LAZY: c_int = 1;
#[cfg(target_vendor = "apple")]
const RTLD_LOCAL: c_int = 0x4;
#[cfg(all(unix, not(target_vendor = "apple")))]
const RTLD_LOCAL: c_int = 0;

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(target_os = "windows")]
const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
#[cfg(target_os = "windows")]
const LOAD_LIBRARY_SEARCH_APPLICATION_DIR: u32 = 0x0000_0200;
#[cfg(target_os = "windows")]
const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
#[cfg(target_os = "windows")]
const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(
        lp_lib_file_name: *const u16,
        h_file: *mut c_void,
        dw_flags: u32,
    ) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
const Z3_CANDIDATES: &[&str] = &[
    "libz3.so.4",
    "libz3.so",
    "/usr/lib/x86_64-linux-gnu/libz3.so.4",
    "/usr/lib/x86_64-linux-gnu/libz3.so",
    "/lib/x86_64-linux-gnu/libz3.so.4",
    "/usr/lib/aarch64-linux-gnu/libz3.so.4",
    "/usr/lib/aarch64-linux-gnu/libz3.so",
    "/lib/aarch64-linux-gnu/libz3.so.4",
    "/usr/aarch64-linux-gnu/lib/libz3.so.4",
    "libz3.dylib",
];

#[cfg(target_os = "windows")]
const Z3_CANDIDATES: &[&str] = &["libz3.dll", "z3.dll"];

#[cfg(not(any(unix, target_os = "windows")))]
const Z3_CANDIDATES: &[&str] = &[];

unsafe fn open_z3_lib(path: &str, is_explicit_path: bool) -> *mut c_void {
    #[cfg(unix)]
    {
        let _ = is_explicit_path;
        let Ok(cstr) = CString::new(path) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `cstr` is a valid NUL-terminated library path or soname.
        unsafe { dlopen(cstr.as_ptr(), RTLD_LAZY | RTLD_LOCAL) }
    }
    #[cfg(target_os = "windows")]
    {
        if path.contains('\0') {
            return std::ptr::null_mut();
        }
        let wide: Vec<u16> = path.encode_utf16().chain(core::iter::once(0)).collect();
        let flags = if is_explicit_path {
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
        } else {
            LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_APPLICATION_DIR
        };
        // SAFETY: `wide` is a NUL-terminated UTF-16 DLL path/name; `h_file` must be null per Win32 API.
        unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), flags) }
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        let _ = (path, is_explicit_path);
        std::ptr::null_mut()
    }
}

unsafe fn lookup_z3_sym(handle: *mut c_void, name: *const c_char) -> *mut c_void {
    #[cfg(unix)]
    {
        // SAFETY: Caller supplies a valid `dlopen` handle and NUL-terminated ASCII symbol name.
        unsafe { dlsym(handle, name) }
    }
    #[cfg(target_os = "windows")]
    {
        // SAFETY: Caller supplies a valid `HMODULE` from `LoadLibraryExW` and NUL-terminated symbol name.
        unsafe { GetProcAddress(handle, name) }
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        let _ = (handle, name);
        std::ptr::null_mut()
    }
}

struct Z3Lib {
    mk_config: unsafe extern "C" fn() -> Z3Config,
    del_config: unsafe extern "C" fn(Z3Config),
    mk_context: unsafe extern "C" fn(Z3Config) -> Z3Context,
    del_context: unsafe extern "C" fn(Z3Context),
    set_error_handler: unsafe extern "C" fn(Z3Context, Z3ErrorHandler),
    get_error_code: unsafe extern "C" fn(Z3Context) -> c_uint,
    mk_solver: unsafe extern "C" fn(Z3Context) -> Z3Solver,
    solver_inc_ref: unsafe extern "C" fn(Z3Context, Z3Solver),
    solver_dec_ref: unsafe extern "C" fn(Z3Context, Z3Solver),
    solver_assert: unsafe extern "C" fn(Z3Context, Z3Solver, Z3Ast),
    solver_check: unsafe extern "C" fn(Z3Context, Z3Solver) -> c_int,
    parse_smtlib2_string: unsafe extern "C" fn(
        Z3Context,
        Z3String,
        c_uint,
        *const Z3Symbol,
        *const Z3Sort,
        c_uint,
        *const Z3Symbol,
        *const Z3FuncDecl,
    ) -> Z3AstVector,
    ast_vector_inc_ref: unsafe extern "C" fn(Z3Context, Z3AstVector),
    ast_vector_dec_ref: unsafe extern "C" fn(Z3Context, Z3AstVector),
    ast_vector_size: unsafe extern "C" fn(Z3Context, Z3AstVector) -> c_uint,
    ast_vector_get: unsafe extern "C" fn(Z3Context, Z3AstVector, c_uint) -> Z3Ast,
    mk_params: unsafe extern "C" fn(Z3Context) -> Z3Params,
    params_inc_ref: unsafe extern "C" fn(Z3Context, Z3Params),
    params_dec_ref: unsafe extern "C" fn(Z3Context, Z3Params),
    mk_string_symbol: unsafe extern "C" fn(Z3Context, Z3String) -> Z3Symbol,
    params_set_uint: unsafe extern "C" fn(Z3Context, Z3Params, Z3Symbol, c_uint),
    solver_set_params: unsafe extern "C" fn(Z3Context, Z3Solver, Z3Params),
}

unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    const {
        assert!(core::mem::size_of::<T>() == core::mem::size_of::<*mut c_void>());
    }
    // SAFETY: Caller supplies a valid dynamic library handle and a NUL-terminated ASCII symbol name.
    let ptr = unsafe { lookup_z3_sym(handle, name.as_ptr().cast::<c_char>()) };
    if ptr.is_null() {
        None
    } else {
        // SAFETY: `ptr` is non-null, `T` is a pointer-sized `extern "C" fn` matching the Z3 C ABI.
        Some(unsafe { core::mem::transmute_copy(&ptr) })
    }
}

const ENV_Z3_LIBRARY_PATH: &str = "Z3_LIBRARY_PATH";

fn z3_lib() -> Option<&'static Z3Lib> {
    static Z3_LIB: OnceLock<Option<Z3Lib>> = OnceLock::new();
    Z3_LIB
        .get_or_init(|| {
            // SAFETY: All candidate paths and symbol names are NUL-terminated; the loaded library
            // handle is intentionally kept open for the process lifetime so `'static` fn ptrs stay valid.
            unsafe {
                let mut handle = std::ptr::null_mut();
                if let Ok(custom) = std::env::var(ENV_Z3_LIBRARY_PATH) {
                    handle = open_z3_lib(&custom, true);
                }
                if handle.is_null() {
                    for cand in Z3_CANDIDATES {
                        handle = open_z3_lib(cand, false);
                        if !handle.is_null() {
                            break;
                        }
                    }
                }
                if handle.is_null() {
                    if crate::is_debug_deopt_enabled() {
                        eprintln!(
                            "cit-js::smt: libz3 shared library not found; failing closed to Unknown"
                        );
                    }
                    return None;
                }
                Some(Z3Lib {
                    mk_config: load_sym(handle, b"Z3_mk_config\0")?,
                    del_config: load_sym(handle, b"Z3_del_config\0")?,
                    mk_context: load_sym(handle, b"Z3_mk_context\0")?,
                    del_context: load_sym(handle, b"Z3_del_context\0")?,
                    set_error_handler: load_sym(handle, b"Z3_set_error_handler\0")?,
                    get_error_code: load_sym(handle, b"Z3_get_error_code\0")?,
                    mk_solver: load_sym(handle, b"Z3_mk_solver\0")?,
                    solver_inc_ref: load_sym(handle, b"Z3_solver_inc_ref\0")?,
                    solver_dec_ref: load_sym(handle, b"Z3_solver_dec_ref\0")?,
                    solver_assert: load_sym(handle, b"Z3_solver_assert\0")?,
                    solver_check: load_sym(handle, b"Z3_solver_check\0")?,
                    parse_smtlib2_string: load_sym(handle, b"Z3_parse_smtlib2_string\0")?,
                    ast_vector_inc_ref: load_sym(handle, b"Z3_ast_vector_inc_ref\0")?,
                    ast_vector_dec_ref: load_sym(handle, b"Z3_ast_vector_dec_ref\0")?,
                    ast_vector_size: load_sym(handle, b"Z3_ast_vector_size\0")?,
                    ast_vector_get: load_sym(handle, b"Z3_ast_vector_get\0")?,
                    mk_params: load_sym(handle, b"Z3_mk_params\0")?,
                    params_inc_ref: load_sym(handle, b"Z3_params_inc_ref\0")?,
                    params_dec_ref: load_sym(handle, b"Z3_params_dec_ref\0")?,
                    mk_string_symbol: load_sym(handle, b"Z3_mk_string_symbol\0")?,
                    params_set_uint: load_sym(handle, b"Z3_params_set_uint\0")?,
                    solver_set_params: load_sym(handle, b"Z3_solver_set_params\0")?,
                })
            }
        })
        .as_ref()
}

// Z3_lbool: Z3_L_FALSE = -1 (UNSAT), Z3_L_UNDEF = 0 (UNKNOWN), Z3_L_TRUE = 1 (SAT).
const Z3_L_FALSE: c_int = -1;
const Z3_L_TRUE: c_int = 1;
// Z3_OK is the first (=0) variant of the Z3_error_code enum; any nonzero code is an error.
const Z3_OK: c_uint = 0;

/// Result of a real Z3 satisfiability check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmtResult {
    /// The formula set is satisfiable (a model exists).
    Sat,
    /// The formula set is unsatisfiable (no model exists).
    Unsat,
    /// The solver could not decide, or a parse/creation error occurred (fail-closed).
    Unknown,
}

/// Returns `true` if a compatible `libz3` shared library was dynamically loaded for
/// the active target architecture. When `false`, [`check_smtlib2`] and
/// [`check_smtlib2_with_timeout`] fail closed to [`SmtResult::Unknown`].
#[must_use]
pub fn is_z3_available() -> bool {
    z3_lib().is_some()
}

/// Parses a self-contained SMT-LIB2 string, asserts its formulas, and checks with real Z3.
///
/// Fail-closed: any parse/creation error or interior NUL maps to [`SmtResult::Unknown`].
///
/// This is the *unbounded* check (no per-proof timeout), preserving the original
/// behavior for callers that want it (e.g. the interp-vs-SMT cross-check). The M3
/// translation-validation path uses [`check_smtlib2_with_timeout`] to bound each
/// obligation so a hard proof cannot hang a compile.
#[must_use]
pub fn check_smtlib2(smt: &str) -> SmtResult {
    check_smtlib2_with_timeout(smt, 0)
}

/// Like [`check_smtlib2`] but bounds the solver to `timeout_ms` milliseconds per
/// check — a per-proof timeout (C4 / M3.4 solver-DoS bound) so a single hard
/// obligation cannot hang the compile. A timeout expiry makes `Z3_solver_check`
/// return `undef`, which maps to [`SmtResult::Unknown`] (fail-closed: the
/// optimization is withheld and the runtime guard is retained). `timeout_ms == 0`
/// means unbounded (identical to the historic [`check_smtlib2`] behavior).
///
/// Fail-closed: any parse/creation error, interior NUL, or failure to install the
/// timeout maps to [`SmtResult::Unknown`]; such failures are logged, never ignored.
#[must_use]
pub fn check_smtlib2_with_timeout(smt: &str, timeout_ms: u32) -> SmtResult {
    let Ok(c_smt) = CString::new(smt) else {
        if crate::is_debug_deopt_enabled() {
            eprintln!(
                "cit-js::smt: obligation contains an interior NUL byte; \
                 failing closed to Unknown"
            );
        }
        return SmtResult::Unknown; // interior NUL => fail-closed
    };
    let Some(z3) = z3_lib() else {
        return SmtResult::Unknown;
    };
    // SAFETY: `z3` holds verified `libz3` C API entry points, `c_smt` is NUL-terminated,
    // every returned handle is null-checked and reference-counted, and `ctx` outlives all child handles.
    unsafe {
        let cfg = (z3.mk_config)();
        if cfg.is_null() {
            if crate::is_debug_deopt_enabled() {
                eprintln!("cit-js::smt: Z3_mk_config returned null; failing closed to Unknown");
            }
            return SmtResult::Unknown;
        }
        let ctx = (z3.mk_context)(cfg);
        (z3.del_config)(cfg);
        if ctx.is_null() {
            if crate::is_debug_deopt_enabled() {
                eprintln!("cit-js::smt: Z3_mk_context returned null; failing closed to Unknown");
            }
            return SmtResult::Unknown;
        }
        // Install a null error handler so Z3 records an error code instead of aborting
        // across the FFI boundary; we poll the code after parsing.
        (z3.set_error_handler)(ctx, None);

        let solver = (z3.mk_solver)(ctx);
        if solver.is_null() {
            if crate::is_debug_deopt_enabled() {
                eprintln!("cit-js::smt: Z3_mk_solver returned null; failing closed to Unknown");
            }
            (z3.del_context)(ctx);
            return SmtResult::Unknown;
        }
        (z3.solver_inc_ref)(ctx, solver);

        // Per-proof timeout. A failure to install it is logged and fails closed
        // (Unknown) rather than silently running the solver unbounded.
        if timeout_ms > 0 && !set_solver_timeout(z3, ctx, solver, timeout_ms) {
            if crate::is_debug_deopt_enabled() {
                eprintln!(
                    "cit-js::smt: failed to install a {timeout_ms}ms solver timeout; \
                     failing closed to Unknown"
                );
            }
            (z3.solver_dec_ref)(ctx, solver);
            (z3.del_context)(ctx);
            return SmtResult::Unknown;
        }

        let vec = (z3.parse_smtlib2_string)(
            ctx,
            c_smt.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
        let parse_err = (z3.get_error_code)(ctx);
        if parse_err != Z3_OK || vec.is_null() {
            if crate::is_debug_deopt_enabled() {
                eprintln!(
                    "cit-js::smt: SMT-LIB2 parse/analysis failed (Z3 error code {parse_err}, \
                     vec_null={}); failing closed to Unknown",
                    vec.is_null()
                );
            }
            (z3.solver_dec_ref)(ctx, solver);
            (z3.del_context)(ctx);
            return SmtResult::Unknown; // fail-closed
        }
        (z3.ast_vector_inc_ref)(ctx, vec);

        let n = (z3.ast_vector_size)(ctx, vec);
        for i in 0..n {
            (z3.solver_assert)(ctx, solver, (z3.ast_vector_get)(ctx, vec, i));
        }
        let res = (z3.solver_check)(ctx, solver);

        (z3.ast_vector_dec_ref)(ctx, vec);
        (z3.solver_dec_ref)(ctx, solver);
        (z3.del_context)(ctx);

        match res {
            Z3_L_FALSE => SmtResult::Unsat,
            Z3_L_TRUE => SmtResult::Sat,
            _ => SmtResult::Unknown,
        }
    }
}

/// Installs a per-check `timeout` (milliseconds) on `solver` via a Z3 params object.
/// Returns `false` (the caller logs it and fails closed) if Z3 reports an error
/// while building or applying the params.
///
/// # Safety
/// `ctx`/`solver` must be live Z3 handles created in this module.
unsafe fn set_solver_timeout(
    z3: &Z3Lib,
    ctx: Z3Context,
    solver: Z3Solver,
    timeout_ms: u32,
) -> bool {
    let Ok(key) = CString::new("timeout") else {
        return false;
    };
    // SAFETY: Caller guarantees `ctx` and `solver` are live handles from `z3`, and `key` is NUL-terminated.
    unsafe {
        let params = (z3.mk_params)(ctx);
        if params.is_null() || (z3.get_error_code)(ctx) != Z3_OK {
            return false;
        }
        (z3.params_inc_ref)(ctx, params);
        let sym = (z3.mk_string_symbol)(ctx, key.as_ptr());
        (z3.params_set_uint)(ctx, params, sym, timeout_ms as c_uint);
        (z3.solver_set_params)(ctx, solver, params);
        let ok = (z3.get_error_code)(ctx) == Z3_OK;
        (z3.params_dec_ref)(ctx, params);
        ok
    }
}

/// Maximum number of concurrent background Z3 proof worker threads allowed in flight.
pub const MAX_IN_FLIGHT_SMT_PROOFS: usize = 4;

static IN_FLIGHT_SMT_PROOFS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

struct InFlightProofSlot;

impl InFlightProofSlot {
    fn try_acquire() -> Option<Self> {
        let mut cur = IN_FLIGHT_SMT_PROOFS.load(std::sync::atomic::Ordering::Acquire);
        loop {
            if cur >= MAX_IN_FLIGHT_SMT_PROOFS {
                return None;
            }
            match IN_FLIGHT_SMT_PROOFS.compare_exchange_weak(
                cur,
                cur + 1,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            ) {
                Ok(_) => return Some(Self),
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Drop for InFlightProofSlot {
    fn drop(&mut self) {
        IN_FLIGHT_SMT_PROOFS.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// A handle to an asynchronously-dispatched proof (C4 non-blocking contract /
/// perf gate P4).
///
/// [`submit_async`] returns immediately; the proof runs on its own thread so a slow
/// or timed-out obligation NEVER stalls the caller, which proceeds on the CHECKED
/// path. Dropping the handle detaches the worker (it still runs its `on_verdict`
/// sink); tests may [`join`](AsyncProof::join) to observe the delivered verdict.
pub struct AsyncProof {
    handle: Option<std::thread::JoinHandle<SmtResult>>,
}

impl AsyncProof {
    /// Blocks until the async proof finishes and returns its verdict. A panicked
    /// worker or saturated semaphore maps to [`SmtResult::Unknown`] (fail-closed), logged.
    /// Test/diagnostic use only — the production path does NOT join (that would defeat non-blocking).
    #[must_use]
    pub fn join(self) -> SmtResult {
        let Some(handle) = self.handle else {
            return SmtResult::Unknown;
        };
        handle.join().unwrap_or_else(|_| {
            if crate::is_debug_deopt_enabled() {
                eprintln!("cit-js::smt: async proof worker panicked; failing closed to Unknown");
            }
            SmtResult::Unknown
        })
    }
}

/// Dispatches `query` to a real background worker with a per-proof `timeout_ms`
/// bound, delivering the verdict to `on_verdict` when it completes (C4 non-blocking
/// contract, C5 `submit_async` hook). Returns IMMEDIATELY: the caller does not wait
/// for the proof and stays on the checked path. `on_verdict` typically records the
/// verdict in the shared proof cache so a later compiled tier/entry can act on it.
pub fn submit_async<S>(query: String, timeout_ms: u32, on_verdict: S) -> AsyncProof
where
    S: FnOnce(SmtResult) + Send + 'static,
{
    submit_async_with(on_verdict, move || check_smtlib2_with_timeout(&query, timeout_ms))
}

/// Core of [`submit_async`] with the solver injected, so tests can drive the
/// non-blocking guarantee with a deterministic (slow) solver instead of libz3.
fn submit_async_with<S, F>(on_verdict: S, solve: F) -> AsyncProof
where
    S: FnOnce(SmtResult) + Send + 'static,
    F: FnOnce() -> SmtResult + Send + 'static,
{
    let Some(slot) = InFlightProofSlot::try_acquire() else {
        on_verdict(SmtResult::Unknown);
        return AsyncProof { handle: None };
    };
    let sink = std::sync::Arc::new(std::sync::Mutex::new(Some(on_verdict)));
    let worker_sink = std::sync::Arc::clone(&sink);
    match std::thread::Builder::new().name(String::from("cit-js-smt")).spawn(move || {
        let _slot = slot;
        let verdict = solve();
        if let Some(cb) =
            worker_sink.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
        {
            cb(verdict);
        }
        verdict
    }) {
        Ok(handle) => AsyncProof { handle: Some(handle) },
        Err(err) => {
            if crate::is_debug_deopt_enabled() {
                eprintln!(
                    "cit-js::smt: failed to spawn async proof worker ({err}); failing closed to Unknown"
                );
            }
            if let Some(cb) = sink.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
            {
                cb(SmtResult::Unknown);
            }
            AsyncProof { handle: None }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // x > 0 AND x < 0 is impossible => UNSAT (formula proven).
    const UNSAT_SMT: &str = "(declare-const x Int)(assert (> x 0))(assert (< x 0))";
    // x > 0 AND x < 10 has a model (e.g. x = 5) => SAT.
    const SAT_SMT: &str = "(declare-const x Int)(assert (> x 0))(assert (< x 10))";

    #[test]
    fn z3_decides_known_unsat_and_sat_with_real_solver() {
        if !is_z3_available() {
            assert_eq!(check_smtlib2(UNSAT_SMT), SmtResult::Unknown);
            assert_eq!(check_smtlib2(SAT_SMT), SmtResult::Unknown);
            return;
        }
        assert_eq!(check_smtlib2(UNSAT_SMT), SmtResult::Unsat);
        assert_eq!(check_smtlib2(SAT_SMT), SmtResult::Sat);
    }

    #[test]
    fn malformed_input_fails_closed_to_unknown() {
        assert_eq!(check_smtlib2("(this is not valid smt"), SmtResult::Unknown);
        assert_eq!(check_smtlib2("has interior\0nul"), SmtResult::Unknown);
    }

    // GAP 1: a generous per-proof timeout must not change a decidable verdict — it
    // only bounds pathological hangs. This exercises the params/timeout FFI path.
    #[test]
    fn per_proof_timeout_preserves_decidable_verdicts() {
        if !is_z3_available() {
            assert_eq!(check_smtlib2_with_timeout(UNSAT_SMT, 5000), SmtResult::Unknown);
            assert_eq!(check_smtlib2_with_timeout(SAT_SMT, 5000), SmtResult::Unknown);
            return;
        }
        assert_eq!(check_smtlib2_with_timeout(UNSAT_SMT, 5000), SmtResult::Unsat);
        assert_eq!(check_smtlib2_with_timeout(SAT_SMT, 5000), SmtResult::Sat);
    }

    // GAP 2: submit_async must NOT block the caller, and must deliver its verdict
    // asynchronously. A deliberately blocked solver models a proof still in flight;
    // the caller keeps running (on the checked path) while it has not completed.
    //
    // The guarantee is proven deterministically (no wall-clock threshold, which is
    // sensitive to scheduler latency under a loaded parallel test runner): the
    // injected solver signals that it has STARTED, then blocks on a `release`
    // channel the test controls. Because `submit_async_with` has already returned
    // control to us while the solver is provably still blocked, no verdict can have
    // been delivered yet — the strongest, race-free form of "non-blocking".
    static ASYNC_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn submit_async_is_non_blocking_and_delivers_fail_closed_verdict() {
        use std::sync::mpsc;
        use std::time::Duration;

        let _guard = ASYNC_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (started_tx, started_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (verdict_tx, verdict_rx) = mpsc::channel();

        let proof = submit_async_with(
            move |v| {
                let _ = verdict_tx.send(v);
            },
            move || {
                // Announce the worker is running, then block until the test releases
                // it — modelling an obligation that is still in flight.
                let _ = started_tx.send(());
                let _ = release_rx.recv();
                SmtResult::Unknown
            },
        );

        // `submit_async_with` has returned control to us. Wait until the worker has
        // provably begun, then assert NO verdict has been delivered while it is
        // still blocked: dispatch did not wait for the proof to finish.
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("async proof worker must start on its own thread");
        assert!(
            verdict_rx.try_recv().is_err(),
            "no verdict may be delivered while the proof is still in flight \
             (submit_async must not block on the solver)"
        );

        // Release the worker; the verdict is then delivered asynchronously and is
        // fail-closed (Unknown).
        release_tx.send(()).expect("release the async proof worker");
        assert_eq!(proof.join(), SmtResult::Unknown);
        assert_eq!(rx_verdict(&verdict_rx), SmtResult::Unknown);
    }

    /// Blocks for the async verdict with a bounded wait so a lost delivery fails the
    /// test loudly instead of hanging it.
    fn rx_verdict(rx: &std::sync::mpsc::Receiver<SmtResult>) -> SmtResult {
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("async verdict must be delivered to the sink")
    }

    #[test]
    fn submit_async_bounds_concurrent_workers_and_fails_closed_when_saturated() {
        use std::sync::mpsc;
        use std::time::Duration;

        let _guard = ASYNC_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut started_rxs = Vec::with_capacity(MAX_IN_FLIGHT_SMT_PROOFS);
        let mut release_txs = Vec::with_capacity(MAX_IN_FLIGHT_SMT_PROOFS);
        let mut proofs = Vec::with_capacity(MAX_IN_FLIGHT_SMT_PROOFS);

        for _ in 0..MAX_IN_FLIGHT_SMT_PROOFS {
            let (st_tx, st_rx) = mpsc::channel::<()>();
            let (rel_tx, rel_rx) = mpsc::channel::<()>();
            let proof = submit_async_with(
                |_| {},
                move || {
                    let _ = st_tx.send(());
                    let _ = rel_rx.recv();
                    SmtResult::Unsat
                },
            );
            if proof.handle.is_none() {
                break;
            }
            started_rxs.push(st_rx);
            release_txs.push(rel_tx);
            proofs.push(proof);
        }

        for rx in started_rxs {
            rx.recv_timeout(Duration::from_secs(5)).expect("saturating worker must start");
        }

        let (sat_tx, sat_rx) = mpsc::channel();
        let overflow = submit_async_with(
            move |v| {
                let _ = sat_tx.send(v);
            },
            || SmtResult::Unsat,
        );
        assert!(overflow.handle.is_none(), "overflow submission must not spawn a new thread");
        assert_eq!(overflow.join(), SmtResult::Unknown);
        assert_eq!(rx_verdict(&sat_rx), SmtResult::Unknown);

        for tx in release_txs {
            let _ = tx.send(());
        }
        for p in proofs {
            assert_eq!(p.join(), SmtResult::Unsat);
        }
    }
}
