use rust_alloc::string::String;
use rust_alloc::vec;

use crate::wasm::{Instruction, ValType, WasmJitModuleBuilder};

use super::*;

/// Minimal expression-language frontend (`const + x`) exercising both native W^X and Wasm JIT.
struct ToyAddFrontend;

impl JitFrontend for ToyAddFrontend {
    type Key = i32;
    type Source = i32;
    type Meta = i32;
    type Error = AllocError;

    fn cache_key(&self, source: &i32) -> (i32, u64) {
        (*source, (*source as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    #[cfg(not(target_family = "wasm"))]
    fn compile_native(
        &self,
        addend: &i32,
        arena: &JitPageArena,
    ) -> Result<(CompiledCode, i32), AllocError> {
        #[cfg(target_arch = "x86_64")]
        let bytes = {
            // `lea eax, [rdi + imm32]; ret` on SysV, `lea eax, [rcx + imm32]; ret` on Win64
            #[cfg(unix)]
            let modrm = 0x87_u8;
            #[cfg(windows)]
            let modrm = 0x81_u8;
            let mut v = vec![0x8D, modrm];
            v.extend_from_slice(&addend.to_le_bytes());
            v.push(0xC3);
            v
        };
        #[cfg(target_arch = "aarch64")]
        let bytes = {
            let imm12 = (*addend as u32) & 0xFFF;
            let add_w0 = 0x1100_0000_u32 | (imm12 << 10);
            let ret = 0xD65F_03C0_u32;
            let mut v = Vec::with_capacity(8);
            v.extend_from_slice(&add_w0.to_le_bytes());
            v.extend_from_slice(&ret.to_le_bytes());
            v
        };
        #[cfg(target_arch = "riscv64")]
        let bytes = {
            let imm12 = (*addend as u32) & 0xFFF;
            let addiw = 0x0005_051B_u32 | (imm12 << 20);
            let ret = 0x0000_8067_u32;
            let mut v = Vec::with_capacity(8);
            v.extend_from_slice(&addiw.to_le_bytes());
            v.extend_from_slice(&ret.to_le_bytes());
            v
        };
        #[cfg(target_arch = "s390x")]
        let bytes = {
            let imm16 = (*addend as i16).to_be_bytes();
            vec![0xA7, 0x2A, imm16[0], imm16[1], 0x07, 0xFE]
        };
        let code = CompiledCode::publish_native(arena, &bytes, FunctionKind::User0)?;
        Ok((code, *addend))
    }

    fn compile_wasm(&self, addend: &i32) -> Result<(BuiltWasmJitModule, i32), AllocError> {
        let mut m = WasmJitModuleBuilder::new_standalone();
        m.define_function(
            Some("eval"),
            FunctionKind::User0,
            &[ValType::I32],
            &[ValType::I32],
            [],
            |f| {
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::I32Const(*addend));
                f.instruction(&Instruction::I32Add);
            },
        );
        Ok((m.finish(), *addend))
    }

    fn prepare_interpreted(&self, addend: &i32) -> Result<i32, AllocError> {
        Ok(*addend)
    }
}

#[test]
fn toy_frontend_emits_valid_wasm_module_under_miri_and_native() {
    let engine = JitEngine::new(ToyAddFrontend, 16, 1 << 20, Some(1 << 20));
    let (wasm_mod, meta) = engine.frontend().compile_wasm(&35).expect("emit wasm");
    assert_eq!(meta, 35);
    assert!(wasm_mod.wasm_bytes.starts_with(b"\0asm\x01\0\0\0"));
    assert_eq!(engine.frontend().prepare_interpreted(&35).expect("interp"), 35);
}

#[cfg(all(not(miri), not(target_family = "wasm")))]
#[test]
fn pluggable_jit_engine_compiles_caches_verifies_cfi_and_executes_native_and_wasm() {
    let engine = JitEngine::new(ToyAddFrontend, 16, 1 << 20, Some(1 << 20));
    let u1 = engine.get_or_compile(&35).expect("compile +35");
    let u2 = engine.get_or_compile(&35).expect("cache hit +35");
    assert!(Arc::ptr_eq(&u1, &u2));
    assert_eq!(engine.cache_stats().misses, 1);
    assert_eq!(engine.cache_stats().hits, 1);
    assert_eq!(u1.mode(), ExecutionMode::NativeJit);
    assert_eq!(u1.verified_entry_addr(0, FunctionKind::JitEntry), None);

    let addr = u1.verified_entry_addr(0, FunctionKind::User0).expect("User0 CFI match");
    // SAFETY: `ToyAddFrontend::compile_native` emitted a valid `extern "C" fn(i32) -> i32`.
    let f: extern "C" fn(i32) -> i32 = unsafe { core::mem::transmute(addr) };
    assert_eq!(f(7), 42);

    let (wasm_mod, meta) = engine.frontend().compile_wasm(&35).expect("emit wasm");
    assert_eq!(meta, 35);
    assert!(wasm_mod.wasm_bytes.starts_with(b"\0asm\x01\0\0\0"));

    // Verify CompiledCode accessors, clear_cache, and multi-thread singleflight stress.
    let code = u1.code().expect("native code");
    assert!(!code.is_empty());
    assert_eq!(code.len(), 1);
    assert!(code.code_bytes() > 0);
    assert!(code.handle(0).is_some());
    assert!(code.entry_addr(0).is_some());
    assert!(code.entry_addr(1).is_none());
    engine.clear_cache();

    let shared = Arc::new(engine);
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let eng = Arc::clone(&shared);
            std::thread::spawn(move || {
                for _ in 0..8 {
                    let u = eng.get_or_compile(&19).expect("singleflight compile");
                    let p = u.verified_entry_addr(0, FunctionKind::User0).expect("User0");
                    // SAFETY: emitted `extern "C" fn(i32) -> i32` adding 19.
                    let f: extern "C" fn(i32) -> i32 = unsafe { core::mem::transmute(p) };
                    assert_eq!(f(23), 42);
                }
            })
        })
        .collect();
    for t in threads {
        t.join().expect("worker join");
    }
    assert_eq!(shared.cache_stats().misses, 2);
}

#[test]
fn jit_engine_compile_and_publish_wasm_with_dedicated_arena() {
    use crate::wasm::{WasmHelperBinding, WasmHostCompiler};
    use std::sync::atomic::{AtomicU32, Ordering};

    struct StubCompiler(AtomicU32);
    impl WasmHostCompiler for StubCompiler {
        fn compile_and_link(
            &self,
            wasm_bytes: &[u8],
            _helpers: &[WasmHelperBinding],
            export_names: &[&str],
        ) -> Result<Vec<u32>, String> {
            assert!(wasm_bytes.starts_with(b"\0asm\x01\0\0\0"));
            Ok(export_names.iter().map(|_| self.0.fetch_add(1, Ordering::Relaxed)).collect())
        }
        fn revoke_slots(&self, _table_indices: &[u32]) {}
    }

    let arena = WasmJitArena::with_compiler(Arc::new(StubCompiler(AtomicU32::new(7))), Some(4096));
    let cfg = JitEngineConfig::new()
        .with_max_entries_per_shard(8)
        .with_max_cache_bytes_per_shard(65_536)
        .with_max_exec_bytes(Some(65_536));
    let engine = JitEngine::with_config(ToyAddFrontend, cfg).with_wasm_arena(arena);
    let unit = engine.compile_and_publish_wasm(&12).expect("publish wasm unit");
    assert_eq!(unit.mode(), ExecutionMode::WasmJit);
    assert_eq!(*unit.meta(), 12);
    assert_eq!(unit.entry_count(), 1);
    assert!(unit.code_bytes() > 0);
    assert!(unit.handle(0).is_some());
    assert_eq!(unit.verified_entry_addr(0, FunctionKind::User0), Some(7));
    assert_eq!(unit.verified_entry_addr(0, FunctionKind::JitEntry), None);

    let (raw_mod, _) = engine.frontend().compile_wasm(&13).expect("emit wasm");
    let direct = CompiledCode::publish_wasm(engine.wasm_arena(), &raw_mod).expect("publish");
    assert_eq!(direct.verified_entry_addr(0, FunctionKind::User0), Some(8));

    let defaults = JitEngine::with_defaults(ToyAddFrontend);
    assert_eq!(defaults.execution_mode(), active_execution_mode());
    assert!(!defaults.invalidate(&99));
    #[cfg(all(not(miri), not(target_family = "wasm")))]
    {
        let _ = defaults.get_or_compile(&99).expect("compile 99");
        assert!(defaults.native_arena().stats().live_slabs >= 1);
        assert!(defaults.invalidate(&99));
        assert!(!defaults.invalidate(&99));
    }

    assert_eq!(JitTarget::Wasm32.pointer_bytes(), 4);
    assert_eq!(JitTarget::Wasm32.as_str(), "wasm32");
    assert!(JitTarget::Wasm32.is_wasm());
    assert!(!JitTarget::Wasm32.is_native_64());
}

#[test]
fn parse_statm_and_rss_ceiling_reject_miss_only() {
    assert_eq!(rss::parse_statm_resident_bytes("1000 250 100 10 0 50 0\n", 4096), Some(1_024_000));
    assert_eq!(rss::parse_statm_resident_bytes("1000", 4096), None);
    assert_eq!(rss::parse_statm_resident_bytes("1000 bad", 4096), None);
    assert_eq!(rss::parse_statm_resident_bytes("1000 10", 0), None);

    // Keep strict struct-literal compatibility on `JitEngineConfig`.
    let cfg = JitEngineConfig {
        max_entries_per_shard: 8,
        max_cache_bytes_per_shard: 64 * 1024,
        max_exec_bytes: Some(256 * 1024),
    };
    let _ = cfg.max_entries_per_shard;

    #[cfg(all(feature = "std", any(target_os = "linux", target_os = "android"), not(miri)))]
    {
        let engine = JitEngine::with_config(ToyAddFrontend, cfg).with_max_process_rss_bytes(None);
        let _warm = engine.get_or_compile(&11).expect("warm compile");
        let rss_now = current_process_rss_bytes().expect("linux /proc/self/statm readable");
        assert!(rss_now > 0);
        // Tight 1-byte ceiling rejects a cache miss with BudgetExceeded while allowing cache hits.
        let mut tight = engine.with_max_process_rss_bytes(Some(1));
        assert!(tight.get_or_compile(&11).is_ok(), "cache hit must bypass RSS probe");
        assert!(matches!(
            tight.get_or_compile(&99),
            Err(AllocError::BudgetExceeded { requested: 0, limit: 1, .. })
        ));
        tight = tight.with_max_process_rss_bytes(Some(usize::MAX));
        assert!(tight.get_or_compile(&99).is_ok());
    }
    #[cfg(not(feature = "std"))]
    {
        assert_eq!(current_process_rss_bytes(), None);
    }
}

#[cfg(all(not(miri), not(target_family = "wasm")))]
#[test]
fn get_or_compile_observed_reports_expected_phases_on_miss_and_hit() {
    let engine = JitEngine::with_defaults(ToyAddFrontend);
    let mut miss_phases = Vec::new();
    let first = engine
        .get_or_compile_observed(&7, |phase, _ns| miss_phases.push(phase))
        .expect("observed miss");
    #[cfg(not(target_family = "wasm"))]
    assert_eq!(
        miss_phases,
        vec![CompilePhase::CacheKey, CompilePhase::Compile, CompilePhase::Total]
    );

    let mut hit_phases = Vec::new();
    let second = engine
        .get_or_compile_observed(&7, |phase, _ns| hit_phases.push(phase))
        .expect("observed hit");
    assert_eq!(hit_phases, vec![CompilePhase::CacheKey, CompilePhase::Total]);
    assert!(Arc::ptr_eq(&first, &second));
}
