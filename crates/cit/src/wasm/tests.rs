use rust_alloc::borrow::ToOwned;
use rust_alloc::string::ToString;
use rust_alloc::vec;
use std::sync::atomic::{AtomicU32, Ordering};

use wasm_encoder::{Function, Instruction, ValType};

use super::*;

struct MockWasmCompiler {
    next_slot: AtomicU32,
    revoked: Mutex<Vec<u32>>,
}

impl MockWasmCompiler {
    fn new() -> Self {
        Self { next_slot: AtomicU32::new(10), revoked: Mutex::new(Vec::new()) }
    }
}

impl WasmHostCompiler for MockWasmCompiler {
    fn compile_and_link(
        &self,
        wasm_bytes: &[u8],
        _helpers: &[WasmHelperBinding],
        export_names: &[&str],
    ) -> Result<Vec<u32>, String> {
        if !wasm_bytes.starts_with(b"\0asm\x01\0\0\0") {
            return Err(String::from("invalid Wasm magic header"));
        }
        let mut out = Vec::with_capacity(export_names.len());
        for _ in export_names {
            if let Some(recycled) = self.revoked.lock().pop() {
                out.push(recycled);
            } else {
                out.push(self.next_slot.fetch_add(1, Ordering::Relaxed));
            }
        }
        Ok(out)
    }

    fn revoke_slots(&self, table_indices: &[u32]) {
        self.revoked.lock().extend_from_slice(table_indices);
    }
}

fn build_add_and_simd_module() -> BuiltWasmJitModule {
    let mut builder = WasmJitModuleBuilder::new(1);
    builder.import_indirect_table(4);
    let helper_idx = builder.import_helper("scale", &[ValType::I64], &[ValType::I64], 3);

    let mut add_fn = Function::new([]);
    add_fn.instruction(&Instruction::LocalGet(0));
    add_fn.instruction(&Instruction::LocalGet(1));
    add_fn.instruction(&Instruction::I64Add);
    add_fn.instruction(&Instruction::Call(helper_idx));
    add_fn.instruction(&Instruction::End);
    builder.add_function(
        Some("add_scaled"),
        FunctionKind::JitEntry,
        &[ValType::I64, ValType::I64],
        &[ValType::I64],
        &add_fn,
    );

    let mut simd_fn = Function::new([(1, ValType::V128)]);
    simd_fn.instruction(&Instruction::LocalGet(0));
    simd_fn.instruction(&Instruction::F64x2Splat);
    simd_fn.instruction(&Instruction::LocalTee(1));
    simd_fn.instruction(&Instruction::LocalGet(1));
    simd_fn.instruction(&Instruction::F64x2Add);
    simd_fn.instruction(&Instruction::F64x2ExtractLane(0));
    simd_fn.instruction(&Instruction::End);
    builder.add_function(
        Some("simd_double"),
        FunctionKind::ClosureEntry,
        &[ValType::F64],
        &[ValType::F64],
        &simd_fn,
    );
    builder.finish()
}

#[test]
fn wasm_builder_emits_valid_wasm2_simd_and_enforces_cpt_and_budget() {
    let module = build_add_and_simd_module();
    assert!(module.wasm_bytes.starts_with(b"\0asm\x01\0\0\0"));
    assert_eq!(module.helpers.len(), 1);
    assert_eq!(module.helpers[0].name, "scale");
    assert_eq!(module.exports.len(), 2);

    let mock: Arc<dyn WasmHostCompiler> = Arc::new(MockWasmCompiler::new());
    let arena = WasmJitArena::with_compiler(Arc::clone(&mock), Some(module.len() + 16));
    let slots = arena.publish(&module).expect("publish first module");
    assert_eq!(slots.len(), 2);
    assert_eq!(slots[0].resolve_verified_typed(FunctionKind::JitEntry), Some(10));
    assert_eq!(slots[0].resolve_verified_typed(FunctionKind::ClosureEntry), None);
    assert_eq!(slots[1].resolve_verified_typed(FunctionKind::ClosureEntry), Some(11));
    assert_eq!(arena.stats().live_slots, 2);
    assert_eq!(arena.stats().live_wasm_bytes, module.len());

    // Second publish exceeds per-isolate byte budget.
    assert!(matches!(arena.publish(&module), Err(AllocError::BudgetExceeded { .. })));

    // Batched drop revokes CPT handles, clears budget, and recycles slots on next publish.
    let stale_handle = slots[0].handle();
    WasmJitSlot::drop_batch(slots);
    assert_eq!(arena.resolve_typed(stale_handle, FunctionKind::JitEntry), None);
    assert_eq!(arena.stats().live_slots, 0);
    assert_eq!(arena.stats().live_wasm_bytes, 0);

    let republished = arena.publish(&module).expect("republish after reclaim");
    assert_eq!(republished[0].table_index(), 11);
    assert_eq!(republished[1].table_index(), 10);
    assert_ne!(republished[0].handle(), stale_handle);
}

struct FaultyWasmCompiler {
    returned: Vec<u32>,
    revoked: Mutex<Vec<u32>>,
}

impl WasmHostCompiler for FaultyWasmCompiler {
    fn compile_and_link(
        &self,
        _wasm_bytes: &[u8],
        _helpers: &[WasmHelperBinding],
        _export_names: &[&str],
    ) -> Result<Vec<u32>, String> {
        Ok(self.returned.clone())
    }

    fn revoke_slots(&self, table_indices: &[u32]) {
        self.revoked.lock().extend_from_slice(table_indices);
    }
}

#[test]
fn wasm_arena_rejects_empty_invalid_and_faulty_compiler_and_rolls_back_budget() {
    let mock: Arc<dyn WasmHostCompiler> = Arc::new(MockWasmCompiler::new());
    let arena = WasmJitArena::with_compiler(Arc::clone(&mock), Some(4096));

    let empty =
        BuiltWasmJitModule { wasm_bytes: Vec::new(), helpers: Vec::new(), exports: Vec::new() };
    assert!(matches!(arena.publish(&empty), Err(AllocError::ZeroLen)));

    // Uninstalled compiler fails closed when no override is configured.
    let unbacked = WasmJitArena::new();
    let valid_mod = build_add_and_simd_module();
    if !is_wasm_jit_available() {
        assert!(matches!(unbacked.publish(&valid_mod), Err(AllocError::Unsupported(_))));
    }

    // Faulty compiler returning slot 0 revokes partial non-zero slots and rolls back bytes.
    let faulty =
        Arc::new(FaultyWasmCompiler { returned: vec![42, 0], revoked: Mutex::new(Vec::new()) });
    let faulty_arena = WasmJitArena::with_compiler(faulty.clone(), Some(4096));
    assert!(matches!(faulty_arena.publish(&valid_mod), Err(AllocError::WasmCompile(_))));
    assert_eq!(*faulty.revoked.lock(), vec![42]);
    assert_eq!(faulty_arena.stats().live_slots, 0);
    assert_eq!(faulty_arena.stats().live_wasm_bytes, 0);

    // Duplicate non-zero slot indices must be rejected, deduplicated on revoke, and release bytes.
    let dup =
        Arc::new(FaultyWasmCompiler { returned: vec![42, 42], revoked: Mutex::new(Vec::new()) });
    let dup_arena = WasmJitArena::with_compiler(dup.clone(), Some(4096));
    assert!(matches!(dup_arena.publish(&valid_mod), Err(AllocError::WasmCompile(_))));
    assert_eq!(*dup.revoked.lock(), vec![42]);
    assert_eq!(dup_arena.stats().live_slots, 0);
    assert_eq!(dup_arena.stats().live_wasm_bytes, 0);

    // A panic inside compile_and_link must release the reserved live_wasm_bytes budget.
    struct PanickingCompiler;
    impl WasmHostCompiler for PanickingCompiler {
        fn compile_and_link(
            &self,
            _wasm_bytes: &[u8],
            _helpers: &[WasmHelperBinding],
            _export_names: &[&str],
        ) -> Result<Vec<u32>, String> {
            panic!("simulated compiler panic");
        }
        fn revoke_slots(&self, _table_indices: &[u32]) {}
    }
    let panic_arena = WasmJitArena::with_compiler(Arc::new(PanickingCompiler), Some(4096));
    let pan = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = panic_arena.publish(&valid_mod);
    }));
    assert!(pan.is_err());
    assert_eq!(panic_arena.stats().live_slots, 0);
    assert_eq!(panic_arena.stats().live_wasm_bytes, 0);

    // Mixed-arena drop_batch cleanly revokes each slot in its own arena without losing budget.
    let arena_a = WasmJitArena::with_compiler(Arc::new(MockWasmCompiler::new()), Some(4096));
    let arena_b = WasmJitArena::with_compiler(Arc::new(MockWasmCompiler::new()), Some(4096));
    let mut s_a = arena_a.publish(&valid_mod).expect("publish a");
    let mut s_b = arena_b.publish(&valid_mod).expect("publish b");
    let mixed = vec![s_a.pop().expect("slot a"), s_b.pop().expect("slot b")];
    WasmJitSlot::drop_batch(mixed);
    assert_eq!(arena_a.stats().live_slots, 1);
    assert_eq!(arena_b.stats().live_slots, 1);
    drop(s_a);
    drop(s_b);
    assert_eq!(arena_a.stats().live_slots, 0);
    assert_eq!(arena_a.stats().live_wasm_bytes, 0);
    assert_eq!(arena_b.stats().live_slots, 0);
    assert_eq!(arena_b.stats().live_wasm_bytes, 0);
}

#[cfg(all(not(miri), not(target_family = "wasm")))]
#[test]
fn emitted_wasm_passes_wasm_tools_validate_when_installed() {
    let Ok(status) = std::process::Command::new("wasm-tools").arg("--version").output() else {
        return;
    };
    if !status.status.success() {
        return;
    }
    let module = build_add_and_simd_module();
    let mut child = std::process::Command::new("wasm-tools")
        .args(["validate", "-"])
        .stdin(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn wasm-tools validate");
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        stdin.write_all(&module.wasm_bytes).expect("pipe wasm bytes");
    }
    let out = child.wait_with_output().expect("wait wasm-tools");
    assert!(
        out.status.success(),
        "wasm-tools validate rejected module: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Extracts the memory import's `(limits_flags, min_pages, max_pages)` from a module's
/// binary import section (expecting `("env", "memory")` as the first import).
fn parse_first_env_memory_limits(wasm: &[u8]) -> (u8, u32, Option<u32>) {
    fn read_leb_u32(bytes: &[u8], pos: &mut usize) -> u32 {
        let mut result = 0u32;
        let mut shift = 0u32;
        loop {
            let b = bytes[*pos];
            *pos += 1;
            result |= u32::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return result;
            }
            shift += 7;
        }
    }

    assert!(wasm.starts_with(b"\0asm\x01\0\0\0"));
    let mut pos = 8usize;
    while pos < wasm.len() {
        let section_id = wasm[pos];
        pos += 1;
        let section_len = read_leb_u32(wasm, &mut pos) as usize;
        let section_end = pos + section_len;
        if section_id == 2 {
            // Import section.
            let count = read_leb_u32(wasm, &mut pos);
            assert!(count >= 1, "import section must contain memory import");
            let mod_len = read_leb_u32(wasm, &mut pos) as usize;
            let mod_name = &wasm[pos..pos + mod_len];
            pos += mod_len;
            assert_eq!(mod_name, b"env");
            let field_len = read_leb_u32(wasm, &mut pos) as usize;
            let field_name = &wasm[pos..pos + field_len];
            pos += field_len;
            assert_eq!(field_name, b"memory");
            let kind = wasm[pos];
            pos += 1;
            assert_eq!(kind, 0x02, "import descriptor must be memory (0x02)");
            let flags = wasm[pos];
            pos += 1;
            let min_pages = read_leb_u32(wasm, &mut pos);
            let max_pages =
                if (flags & 0x01) != 0 { Some(read_leb_u32(wasm, &mut pos)) } else { None };
            return (flags, min_pages, max_pages);
        }
        pos = section_end;
    }
    panic!("no import section found in emitted Wasm module");
}

#[test]
fn shared_memory_builder_emits_spec_compliant_explicit_max_limits_0x03() {
    let mut builder = WasmJitModuleBuilder::new(2);
    builder.set_shared_memory(true);
    let mut f = Function::new([]);
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::End);
    builder.add_function(Some("one"), FunctionKind::JitEntry, &[], &[ValType::I32], &f);
    let built = builder.finish();

    let (flags, min_pages, max_pages) = parse_first_env_memory_limits(&built.wasm_bytes);
    assert_eq!(flags, 0x03, "shared Wasm memory MUST encode limits flags 0x03 (shared + max)");
    assert_eq!(min_pages, 2);
    assert_eq!(max_pages, Some(WASM_MAX_32BIT_PAGES));

    // Explicit `set_memory_limits` for Shared and Unshared (with and without max).
    let mut explicit_shared = WasmJitModuleBuilder::new(1);
    explicit_shared
        .set_memory_limits(WasmMemoryLimits::Shared { min_pages: 4, max_pages: 64 })
        .expect("valid shared limits");
    assert_eq!(
        parse_first_env_memory_limits(&explicit_shared.finish().wasm_bytes),
        (0x03, 4, Some(64))
    );

    let mut bounded_unshared = WasmJitModuleBuilder::new(1);
    bounded_unshared
        .set_memory_limits(WasmMemoryLimits::Unshared { min_pages: 1, max_pages: Some(16) })
        .expect("valid unshared limits");
    assert_eq!(
        parse_first_env_memory_limits(&bounded_unshared.finish().wasm_bytes),
        (0x01, 1, Some(16))
    );

    let mut toggled_back = WasmJitModuleBuilder::new(3);
    toggled_back.set_shared_memory(true).set_shared_memory(false);
    assert_eq!(parse_first_env_memory_limits(&toggled_back.finish().wasm_bytes), (0x00, 3, None));

    // Invalid `max_pages < min_pages` must return an explicit error.
    let mut b_shared = WasmJitModuleBuilder::new(1);
    assert!(b_shared
        .set_memory_limits(WasmMemoryLimits::Shared { min_pages: 8, max_pages: 4 })
        .is_err());
    let mut b_unshared = WasmJitModuleBuilder::new(1);
    assert!(b_unshared
        .set_memory_limits(WasmMemoryLimits::Unshared { min_pages: 8, max_pages: Some(4) })
        .is_err());
}

#[test]
fn import_helper_rejects_reserved_names_mismatches_and_post_define_duplicates() {
    // Identical re-declaration before add_function succeeds and deduplicates.
    let mut ok_builder = WasmJitModuleBuilder::new(1);
    let first_idx = ok_builder.import_helper("h", &[ValType::I32], &[ValType::I32], 7);
    let dup_idx = ok_builder.import_helper("h", &[ValType::I32], &[ValType::I32], 7);
    assert_eq!(first_idx, dup_idx);
    assert_eq!(ok_builder.imported_function_count(), 1);

    for reserved in ["memory", "__indirect_function_table", "__proto__", "constructor", "prototype"]
    {
        let res = std::panic::catch_unwind(|| {
            let mut b = WasmJitModuleBuilder::new(1);
            let _ = b.import_helper(reserved, &[], &[], 1);
        });
        assert!(res.is_err(), "reserved env name '{reserved}' must be rejected");
    }

    let sig_mismatch = std::panic::catch_unwind(|| {
        let mut b = WasmJitModuleBuilder::new(1);
        let _ = b.import_helper("h", &[ValType::I32], &[], 1);
        let _ = b.import_helper("h", &[ValType::I64], &[], 1);
    });
    assert!(sig_mismatch.is_err(), "mismatched helper signature re-declaration must panic");

    let slot_mismatch = std::panic::catch_unwind(|| {
        let mut b = WasmJitModuleBuilder::new(1);
        let _ = b.import_helper("h", &[ValType::I32], &[], 1);
        let _ = b.import_helper("h", &[ValType::I32], &[], 2);
    });
    assert!(slot_mismatch.is_err(), "mismatched helper table_index re-declaration must panic");

    let post_define_dup = std::panic::catch_unwind(|| {
        let mut b = WasmJitModuleBuilder::new(1);
        let _ = b.import_helper("h", &[], &[], 1);
        let mut f = Function::new([]);
        f.instruction(&Instruction::End);
        b.add_function(Some("entry"), FunctionKind::JitEntry, &[], &[], &f);
        let _ = b.import_helper("h", &[], &[], 1);
    });
    assert!(post_define_dup.is_err(), "import_helper after add_function must always panic");
}

#[test]
fn js_host_bridge_esm_guards_proto_sab_and_zero_table_sentinel() {
    assert!(
        JS_HOST_BRIDGE_ESM.contains("Object.create(null)"),
        "env import object must use null prototype"
    );
    assert!(
        JS_HOST_BRIDGE_ESM.contains("SharedArrayBuffer"),
        "JS bridge must copy SharedArrayBuffer views before TextDecoder/WebAssembly.Module"
    );
    assert!(
        JS_HOST_BRIDGE_ESM.contains("table.length === 0"),
        "allocSlot must reserve sentinel slot 0 when table starts empty"
    );
    assert!(
        JS_HOST_BRIDGE_ESM.contains("out.set(bytes.subarray(0, n))"),
        "writeError must copy encoded UTF-8 via TypedArray.set for SharedArrayBuffer safety"
    );
}

#[cfg(all(not(miri), not(target_family = "wasm")))]
#[test]
fn js_host_bridge_esm_executes_shared_memory_and_zero_table_in_node_when_installed() {
    let Ok(ver) = std::process::Command::new("node").arg("--version").output() else {
        return;
    };
    if !ver.status.success() {
        return;
    }
    let mut builder = WasmJitModuleBuilder::new(1);
    builder
        .set_memory_limits(WasmMemoryLimits::Shared { min_pages: 1, max_pages: 4 })
        .expect("valid shared limits");
    let mut f = Function::new([]);
    f.instruction(&Instruction::I32Const(42));
    f.instruction(&Instruction::End);
    builder.add_function(Some("answer"), FunctionKind::JitEntry, &[], &[ValType::I32], &f);
    let built = builder.finish();
    let bytes_json: String =
        built.wasm_bytes.iter().map(u8::to_string).collect::<Vec<_>>().join(",");

    let script = format!(
        "{}\n\
         const bridge = createCitWasmBridge();\n\
         const memory = new WebAssembly.Memory({{ initial: 1, maximum: 4, shared: true }});\n\
         const table = new WebAssembly.Table({{ initial: 0, element: 'anyfunc' }});\n\
         bridge.bindInstance({{ memory, __indirect_function_table: table }});\n\
         const mem = new Uint8Array(memory.buffer);\n\
         const dv = new DataView(memory.buffer);\n\
         const wasm = Uint8Array.from([{bytes_json}]);\n\
         mem.set(wasm, 0);\n\
         const expName = new TextEncoder().encode('answer');\n\
         mem.set(expName, 256);\n\
         dv.setUint32(512, 256, true);\n\
         dv.setUint32(516, expName.length, true);\n\
         const rc = bridge.imports.cit_wasm_compile(0, wasm.length, 0, 0, 512, 1, 768, 1024, 256);\n\
         if (rc !== 0) throw new Error('compile failed rc=' + rc);\n\
         const slot = dv.getUint32(768, true);\n\
         if (slot !== 1) throw new Error('expected sentinel slot 0 skipped -> slot 1, got ' + slot);\n\
         if (table.get(0) !== null) throw new Error('slot 0 must remain null sentinel');\n\
         if (table.get(slot)() !== 42) throw new Error('compiled shared-memory fn returned wrong value');\n\
         const badRc = bridge.imports.cit_wasm_compile(0, 4, 0, 0, 512, 1, 768, 1024, 256);\n\
         if (badRc >= 0) throw new Error('invalid wasm must write error into SAB');\n\
         let hookCalls = 0;\n\
         bridge.setPrecompileHook(async (bytes) => {{ hookCalls += 1; return WebAssembly.compile(bytes); }});\n\
         const preMod = await bridge.precompileAsync(wasm);\n\
         if (hookCalls !== 1) throw new Error('precompile hook was not called');\n\
         const asyncRes = await bridge.instantiateAsync(wasm, [], ['answer']);\n\
         if (table.get(asyncRes.slots[0])() !== 42) throw new Error('async instantiate returned wrong value');\n\
         const rc2 = bridge.imports.cit_wasm_compile(0, wasm.length, 0, 0, 512, 1, 768, 1024, 256);\n\
         if (rc2 !== 0) throw new Error('precompiled sync compile failed rc=' + rc2);\n\
         if (bridge.stats().precompiledHits < 2) throw new Error('expected precompiled hits >= 2');\n\
         if (bridge.stats().precompiledModules !== 1) throw new Error('expected 1 cached module');\n\
         bridge.clearPrecompiled();\n\
         const directAsync = await bridge.instantiateAsync(preMod, [], ['answer']);\n\
         if (table.get(directAsync.slots[0])() !== 42) throw new Error('direct module async instantiate failed');\n",
        JS_HOST_BRIDGE_ESM.replace("export function createCitWasmBridge", "function createCitWasmBridge")
    );
    let out = std::process::Command::new("node")
        .args(["--input-type=module", "-e", &script])
        .output()
        .expect("run node bridge verification");
    assert!(
        out.status.success(),
        "node JS_HOST_BRIDGE_ESM test failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn wasm_builder_fallible_validation_and_publish_guards() {
    let mut b = WasmJitModuleBuilder::new(1);
    assert!(matches!(
        b.try_set_memory_limits(WasmMemoryLimits::Unshared {
            min_pages: WASM_MAX_32BIT_PAGES + 1,
            max_pages: None,
        }),
        Err(WasmBuildError::InvalidMemoryLimits { .. })
    ));
    assert!(matches!(
        b.try_set_memory_limits(WasmMemoryLimits::Shared { min_pages: 4, max_pages: 2 }),
        Err(WasmBuildError::InvalidMemoryLimits { .. })
    ));
    assert!(matches!(
        b.try_import_helper("", &[], &[], 1),
        Err(WasmBuildError::InvalidIdentifier { .. })
    ));
    assert!(matches!(
        b.try_import_helper("__proto__", &[], &[], 1),
        Err(WasmBuildError::ReservedName { .. })
    ));
    assert_eq!(b.try_import_helper("h", &[ValType::I32], &[], 7), Ok(0));
    assert!(matches!(
        b.try_import_helper("h", &[ValType::I64], &[], 7),
        Err(WasmBuildError::HelperMismatch { .. })
    ));

    let _f = b
        .try_define_function(Some("entry"), FunctionKind::JitEntry, &[], &[ValType::I32], [], |f| {
            f.instruction(&Instruction::I32Const(42));
        })
        .expect("valid define");
    assert!(matches!(
        b.try_import_helper("late", &[], &[], 9),
        Err(WasmBuildError::LateHelperImport { .. })
    ));
    assert!(matches!(
        b.try_define_function(Some("entry"), FunctionKind::JitEntry, &[], &[], [], |_| {}),
        Err(WasmBuildError::DuplicateExport { .. })
    ));
    assert!(matches!(
        b.try_define_function(Some("constructor"), FunctionKind::JitEntry, &[], &[], [], |_| {}),
        Err(WasmBuildError::ReservedName { .. })
    ));
    assert!(matches!(
        b.try_define_function(Some("bad_kind"), FunctionKind::Invalid, &[], &[], [], |_| {}),
        Err(WasmBuildError::InvalidFunctionKind { .. })
    ));
    let built = b.try_finish().expect("try_finish");
    assert!(built.wasm_bytes.starts_with(&WASM_BINARY_MAGIC_VERSION));

    // Corrupt preamble & duplicate exports rejected by publish() before invoking compiler.
    let arena = WasmJitArena::with_compiler(Arc::new(MockWasmCompiler::new()), None);
    let corrupt = BuiltWasmJitModule {
        wasm_bytes: vec![1, 2, 3, 4, 5, 6, 7, 8],
        helpers: Vec::new(),
        exports: vec![WasmExportSpec { name: "f".to_owned(), kind: FunctionKind::JitEntry }],
    };
    assert!(matches!(arena.publish(&corrupt), Err(AllocError::WasmCompile(_))));
    let dup_exp = BuiltWasmJitModule {
        wasm_bytes: built.wasm_bytes.clone(),
        helpers: Vec::new(),
        exports: vec![
            WasmExportSpec { name: "dup".to_owned(), kind: FunctionKind::JitEntry },
            WasmExportSpec { name: "dup".to_owned(), kind: FunctionKind::JitEntry },
        ],
    };
    assert!(matches!(arena.publish(&dup_exp), Err(AllocError::WasmCompile(_))));
    assert_eq!(arena.stats().live_wasm_bytes, 0);
}

#[test]
fn try_add_function_owned_and_try_add_passive_data_match_borrowed_output() {
    let mut borrowed = WasmJitModuleBuilder::new(1);
    let mut f = Function::new([]);
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::I32Const(7));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::End);
    let idx_b = borrowed
        .try_add_function(
            Some("add7"),
            FunctionKind::JitEntry,
            &[ValType::I32],
            &[ValType::I32],
            &f,
        )
        .expect("borrowed add");
    let data_b = borrowed.add_passive_data(vec![1, 2, 3, 4]);
    let mod_b = borrowed.try_finish().expect("borrowed finish");

    let mut owned = WasmJitModuleBuilder::new(1);
    let idx_o = owned
        .try_add_function_owned(
            Some("add7"),
            FunctionKind::JitEntry,
            &[ValType::I32],
            &[ValType::I32],
            f,
        )
        .expect("owned add");
    let data_o = owned.try_add_passive_data(vec![1, 2, 3, 4]).expect("passive data");
    let mod_o = owned.try_finish().expect("owned finish");

    assert_eq!(idx_b, idx_o);
    assert_eq!(data_b, data_o);
    assert_eq!(mod_b.wasm_bytes, mod_o.wasm_bytes);
    assert_eq!(mod_b.exports, mod_o.exports);
}

#[test]
fn export_dedup_promotes_to_btreeset_above_eight_exports() {
    let make_noop = || {
        let mut f = Function::new([]);
        f.instruction(&Instruction::End);
        f
    };

    let mut builder = WasmJitModuleBuilder::new_standalone();
    for i in 0..8 {
        let name = format!("fn_{i}");
        builder
            .try_add_function_owned(Some(&name), FunctionKind::JitEntry, &[], &[], make_noop())
            .expect("add <= 8");
        assert!(!builder.uses_export_set(), "should stay linear at {} exports", i + 1);
    }
    // Duplicate rejected in linear mode.
    assert_eq!(
        builder.try_add_function_owned(Some("fn_3"), FunctionKind::JitEntry, &[], &[], make_noop()),
        Err(WasmBuildError::DuplicateExport { name: "fn_3".to_owned() })
    );
    // 9th export promotes to BTreeSet.
    builder
        .try_add_function_owned(Some("fn_8"), FunctionKind::JitEntry, &[], &[], make_noop())
        .expect("add 9th");
    assert!(builder.uses_export_set());
    // Duplicate rejected via BTreeSet for both early and newly added exports.
    for dup in ["fn_0", "fn_8"] {
        assert_eq!(
            builder.try_add_function_owned(
                Some(dup),
                FunctionKind::JitEntry,
                &[],
                &[],
                make_noop()
            ),
            Err(WasmBuildError::DuplicateExport { name: dup.to_owned() })
        );
    }
    // Infallible `add_function` duplicate after promotion is caught by `try_finish` BTreeSet path.
    let noop = make_noop();
    builder.add_function(Some("fn_2"), FunctionKind::JitEntry, &[], &[], &noop);
    assert_eq!(
        builder.try_finish().expect_err("duplicate must fail"),
        WasmBuildError::DuplicateExport { name: "fn_2".to_owned() }
    );
}

#[test]
fn v128_memarg_and_endian_swizzle_helpers_encode_expected_lanes() {
    let aligned = mem_arg_v128(32);
    assert_eq!(aligned.offset, 32);
    assert_eq!(aligned.align, 4);
    let unaligned = mem_arg_unaligned(5);
    assert_eq!(unaligned.offset, 5);
    assert_eq!(unaligned.align, 0);

    let input: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let apply = |mask: [u8; 16]| -> [u8; 16] { mask.map(|idx| input[idx as usize]) };
    assert_eq!(apply(V128_BSWAP16_LANES)[..4], [1, 0, 3, 2]);
    assert_eq!(apply(V128_BSWAP32_LANES)[..4], [3, 2, 1, 0]);
    assert_eq!(apply(V128_BSWAP64_LANES)[..8], [7, 6, 5, 4, 3, 2, 1, 0]);
    assert_eq!(apply(V128_BSWAP128_LANES)[0], 15);
    assert_eq!(apply(V128_BSWAP128_LANES)[15], 0);
    assert_eq!(v128_const_bytes(V128_BSWAP32_LANES).to_le_bytes(), V128_BSWAP32_LANES);

    let mut builder = WasmJitModuleBuilder::new(1);
    let mut f = Function::new([]);
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::V128Load(mem_arg_unaligned(0)));
    emit_v128_swizzle_mask(&mut f, V128_BSWAP32_LANES);
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::V128Load(mem_arg_v128(0)));
    f.instruction(&Instruction::V128Xor);
    f.instruction(&Instruction::End);
    builder
        .try_add_function_owned(
            Some("bswap32_xor"),
            FunctionKind::JitEntry,
            &[ValType::I32, ValType::I32],
            &[ValType::V128],
            f,
        )
        .expect("simd fn");
    let built = builder.try_finish().expect("finish");
    assert_eq!(&built.wasm_bytes[..8], &WASM_BINARY_MAGIC_VERSION);
    assert!(built.wasm_bytes.windows(16).any(|w| w == V128_BSWAP32_LANES));
}
