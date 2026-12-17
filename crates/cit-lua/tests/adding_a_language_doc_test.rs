//! Mechanical compile-and-execute test for the minimal language frontend example in
//! `docs/ADDING_A_LANGUAGE.md`, plus a verbatim sync check when run inside the workspace.

#![cfg(all(feature = "jit", not(target_family = "wasm")))]

use std::path::Path;
use std::sync::{Arc, LazyLock};

use cit::{
    find_rwx_mappings, with_compile_stack, BatchSlotSpec, CompileCache, DirectMappedCache,
    ExecutableSlabSlot, FunctionKind, JitPageArena, RelocError,
};
use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::ir::{
    types, AbiParam, ExtFuncData, ExternalName, InstBuilder, MemFlagsData, TrapCode,
    UserExternalName,
};
use cranelift_codegen::isa::TargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

#[repr(C)]
pub struct VmCtx {
    pub fuel: i64,
    pub status: u64,
}

impl VmCtx {
    pub const FUEL_OFFSET: i32 = core::mem::offset_of!(Self, fuel) as i32;
    pub const STATUS_OFFSET: i32 = core::mem::offset_of!(Self, status) as i32;
    pub const STATUS_OUT_OF_FUEL: u64 = 1;
}

static HOST_ISA: LazyLock<Result<Arc<dyn TargetIsa>, String>> = LazyLock::new(|| {
    let mut flag_builder = settings::builder();
    flag_builder.set("opt_level", "speed").map_err(|e| e.to_string())?;
    let isa_builder = cranelift_native::builder().map_err(|e| e.to_string())?;
    isa_builder.finish(settings::Flags::new(flag_builder)).map_err(|e| e.to_string())
});

pub struct CompiledAffine {
    slot: ExecutableSlabSlot,
}

impl CompiledAffine {
    pub fn compile(a: i64, b: i64) -> Result<Self, String> {
        with_compile_stack(|| {
            let isa = HOST_ISA.as_ref().map_err(Clone::clone)?;
            let ptr_ty = isa.pointer_type();
            let mut ctx = cranelift_codegen::Context::new();
            ctx.func.signature.call_conv = isa.default_call_conv();
            ctx.func.signature.params.push(AbiParam::new(ptr_ty)); // VmCtx*
            ctx.func.signature.params.push(AbiParam::new(types::I64)); // x
            ctx.func.signature.returns.push(AbiParam::new(types::I64));

            let mut fb_ctx = FunctionBuilderContext::new();
            {
                let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
                let entry = fb.create_block();
                let body = fb.create_block();
                let oom_fuel = fb.create_block();
                fb.append_block_params_for_function_params(entry);
                fb.switch_to_block(entry);

                let vm_ptr = fb.block_params(entry)[0];
                let x = fb.block_params(entry)[1];
                let fuel =
                    fb.ins().load(types::I64, MemFlagsData::trusted(), vm_ptr, VmCtx::FUEL_OFFSET);
                let has_fuel = fb.ins().icmp_imm_s(
                    cranelift_codegen::ir::condcodes::IntCC::SignedGreaterThan,
                    fuel,
                    0,
                );
                fb.ins().brif(has_fuel, body, &[], oom_fuel, &[]);

                fb.switch_to_block(oom_fuel);
                fb.set_cold_block(oom_fuel);
                let err = fb.ins().iconst(types::I64, VmCtx::STATUS_OUT_OF_FUEL as i64);
                fb.ins().store(MemFlagsData::trusted(), err, vm_ptr, VmCtx::STATUS_OFFSET);
                let zero = fb.ins().iconst(types::I64, 0);
                fb.ins().return_(&[zero]);

                fb.switch_to_block(body);
                let next_fuel = fb.ins().iadd_imm_s(fuel, -1);
                fb.ins().store(MemFlagsData::trusted(), next_fuel, vm_ptr, VmCtx::FUEL_OFFSET);
                let ax = fb.ins().imul_imm_s(x, a);
                let res = fb.ins().iadd_imm_s(ax, b);
                fb.ins().return_(&[res]);
                fb.seal_all_blocks();
                fb.finalize(isa.frontend_config());
            }

            let compiled = ctx
                .compile(&**isa, &mut cranelift_codegen::control::ControlPlane::default())
                .map_err(|e| format!("{e:?}"))?;
            assert!(
                compiled.buffer.relocs().is_empty(),
                "relocation-free emission required for slab slots"
            );
            let _ = TrapCode::STACK_OVERFLOW;
            let slot =
                ExecutableSlabSlot::new(compiled.buffer.data()).map_err(|e| e.to_string())?;
            Ok(Self { slot })
        })
    }

    pub fn call(&self, vm: &mut VmCtx, x: i64) -> Result<i64, String> {
        let entry = self.slot.resolve_verified().ok_or("CFI handle verification failed")?;
        // SAFETY: `entry` was compiled with signature `extern "C" fn(*mut VmCtx, i64) -> i64`
        // and stays mapped `PROT_READ | PROT_EXEC` for `&self`'s lifetime.
        let func: unsafe extern "C" fn(*mut VmCtx, i64) -> i64 =
            unsafe { std::mem::transmute(entry) };
        let out = unsafe { func(std::ptr::from_mut(vm), x) };
        if vm.status != 0 {
            Err(format!("aborted with status {}", vm.status))
        } else {
            Ok(out)
        }
    }
}

#[test]
fn adding_a_language_guide_example_compiles_executes_and_stays_in_sync() {
    let f = CompiledAffine::compile(3, 7).expect("compile affine kernel");
    let mut vm = VmCtx { fuel: 1, status: 0 };
    assert_eq!(f.call(&mut vm, 11).expect("call with fuel"), 40);
    assert_eq!(vm.fuel, 0);
    assert!(f.call(&mut vm, 11).is_err(), "second call with 0 fuel must abort");
    assert_eq!(vm.status, VmCtx::STATUS_OUT_OF_FUEL);
    assert!(find_rwx_mappings().expect("scan mappings").is_empty());

    // When running inside the workspace (skipped in standalone `cargo package` tarballs),
    // verify `docs/ADDING_A_LANGUAGE.md` still embeds the current Cranelift 0.138 API symbols.
    let doc_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/ADDING_A_LANGUAGE.md");
    if doc_path.exists() {
        let md = std::fs::read_to_string(&doc_path).expect("read ADDING_A_LANGUAGE.md");
        for required_symbol in [
            "MemFlagsData::trusted()",
            "fb.ins().icmp_imm_s(",
            "fb.ins().iadd_imm_s(",
            "fb.ins().imul_imm_s(",
            "fb.finalize(isa.frontend_config())",
            "ExecutableSlabSlot::new(compiled.buffer.data())",
            "self.slot.resolve_verified()",
            "VmCtx::STATUS_OUT_OF_FUEL",
            "try_alloc_exec_batch_with",
            "JitPageArena::with_max_bytes",
            "FunctionKind::user",
        ] {
            assert!(
                md.contains(required_symbol),
                "docs/ADDING_A_LANGUAGE.md drifted: missing `{required_symbol}`"
            );
        }
    }
}

fn compile_parity_fn(
    isa: &dyn TargetIsa,
    base_return: i64,
    callee_idx: u32,
) -> (Vec<u8>, Vec<(usize, Reloc, i64)>) {
    let mut ctx = cranelift_codegen::Context::new();
    ctx.func.signature.call_conv = isa.default_call_conv();
    ctx.func.signature.params.push(AbiParam::new(types::I64));
    ctx.func.signature.returns.push(AbiParam::new(types::I64));
    let callee_sig = ctx.func.signature.clone();
    let sig_ref = ctx.func.import_signature(callee_sig);
    let name_ref = ctx.func.declare_imported_user_function(UserExternalName::new(0, callee_idx));
    let callee = ctx.func.import_function(ExtFuncData {
        name: ExternalName::User(name_ref),
        signature: sig_ref,
        colocated: true,
        patchable: false,
    });

    let mut fb_ctx = FunctionBuilderContext::new();
    {
        let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let entry = fb.create_block();
        let base_b = fb.create_block();
        let rec_b = fb.create_block();
        fb.append_block_params_for_function_params(entry);
        fb.switch_to_block(entry);
        let n = fb.block_params(entry)[0];
        let is_zero = fb.ins().icmp_imm_s(cranelift_codegen::ir::condcodes::IntCC::Equal, n, 0);
        fb.ins().brif(is_zero, base_b, &[], rec_b, &[]);

        fb.switch_to_block(base_b);
        let ans = fb.ins().iconst(types::I64, base_return);
        fb.ins().return_(&[ans]);

        fb.switch_to_block(rec_b);
        let pred = fb.ins().iadd_imm_s(n, -1);
        let call = fb.ins().call(callee, &[pred]);
        let res = fb.inst_results(call)[0];
        fb.ins().return_(&[res]);
        fb.seal_all_blocks();
        fb.finalize(isa.frontend_config());
    }
    let compiled = ctx
        .compile(isa, &mut cranelift_codegen::control::ControlPlane::default())
        .expect("compile mutually recursive Cranelift function");
    let relocs =
        compiled.buffer.relocs().iter().map(|r| (r.offset as usize, r.kind, r.addend)).collect();
    (compiled.buffer.data().to_vec(), relocs)
}

#[test]
fn mutually_recursive_cranelift_module_links_in_place_with_bounded_arena_and_epoch_cache() {
    let isa = HOST_ISA.as_ref().expect("host Cranelift ISA");
    // `is_even(0) = 1, is_even(n) = is_odd(n - 1)` and `is_odd(0) = 0, is_odd(n) = is_even(n - 1)`
    let (even_bytes, even_relocs) = compile_parity_fn(&**isa, 1, 1);
    let (odd_bytes, odd_relocs) = compile_parity_fn(&**isa, 0, 0);
    assert!(!even_relocs.is_empty() && !odd_relocs.is_empty());

    let isolate = JitPageArena::with_max_bytes(256 * 1024);
    let even_kind = FunctionKind::user(0).expect("user(0)");
    let odd_kind = FunctionKind::user(1).expect("user(1)");
    let specs = [
        BatchSlotSpec::typed(even_bytes.len(), even_kind),
        BatchSlotSpec::typed(odd_bytes.len(), odd_kind),
    ];
    let funcs = [(&even_bytes, &even_relocs, 1_usize), (&odd_bytes, &odd_relocs, 0_usize)];

    let slots = isolate
        .try_alloc_exec_batch_with::<RelocError, _>(&specs, |idx, rw_buf, layout| {
            let (bytes, relocs, target_idx) = funcs[idx];
            rw_buf.copy_from_slice(bytes);
            let self_addr = layout[idx].addr();
            let callee_addr = layout[target_idx].addr();
            for &(off, kind, addend) in relocs {
                match kind {
                    Reloc::X86CallPCRel4 | Reloc::X86PCRel4 => {
                        cit::patch_x86_64_pcrel32(rw_buf, off, self_addr, callee_addr, addend)?;
                    }
                    Reloc::Arm64Call => {
                        cit::patch_aarch64_branch26(rw_buf, off, self_addr, callee_addr)?;
                    }
                    other => panic!("unexpected Cranelift call reloc: {other:?}"),
                }
            }
            Ok(())
        })
        .expect("batch W^X relocation publish");

    assert_eq!(isolate.stats().live_slabs, 1);
    assert_eq!(slots[0].resolve_verified_typed(odd_kind), None, "CFI separates even vs odd kinds");
    let is_even_ptr = slots[0].resolve_verified_typed(even_kind).expect("even verified");
    let is_odd_ptr = slots[1].resolve_verified_typed(odd_kind).expect("odd verified");
    // SAFETY: both functions use host default C ABI `fn(i64) -> i64` and linked in-slab targets.
    let is_even: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(is_even_ptr) };
    // SAFETY: same host default C ABI `fn(i64) -> i64`.
    let is_odd: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(is_odd_ptr) };
    assert_eq!(is_even(42), 1);
    assert_eq!(is_even(43), 0);
    assert_eq!(is_odd(43), 1);
    assert_eq!(is_odd(42), 0);

    let l2: CompileCache<u64, ExecutableSlabSlot> = CompileCache::with_byte_budget(16, 65_536);
    let mut l1: DirectMappedCache<&str, ExecutableSlabSlot> = DirectMappedCache::new();
    let ep = l2.epoch();
    l2.insert_weighted(7, 7, slots[0].clone(), slots[0].footprint_bytes());
    l1.insert_in_epoch(ep, 7, "is_even", slots[0].clone());
    assert!(l1.get_in_epoch(l2.epoch(), 7, |k| *k == "is_even").is_some());
    l2.clear();
    assert!(l1.get_in_epoch(l2.epoch(), 7, |k| *k == "is_even").is_none());

    drop(l1);
    ExecutableSlabSlot::drop_batch(slots);
    isolate.release_unused_slabs();
    assert_eq!(isolate.stats().live_slab_bytes, 0);
}

#[test]
fn sql_grammar_lua_example_compiles_and_mutates_deterministically() {
    let lua_src = include_str!("../examples/sql_grammar.lua");
    let mutator = cit_lua::lua::compile_lua(lua_src).expect("compile sql_grammar.lua");
    let mut buf = b"SELECT id, price FROM orders WHERE price >= 42 -- keep 99\n".to_vec();
    let mut seed = 0x5EED_1234_u64;
    mutator
        .mutate_vec_in_place(&mut buf, 4096, &mut seed, 100_000, &[])
        .expect("execute sql_grammar.lua");
    assert!(buf.starts_with(b"SELECT id, price FROM orders WHERE price >= "));
    assert!(buf.ends_with(b" -- keep 99\n"));
}
