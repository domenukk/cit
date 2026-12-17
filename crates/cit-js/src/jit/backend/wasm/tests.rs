//! Offline WebAssembly 2.0 + SIMD128 (`v128`) validation tests for [`super::WasmBackend`] and
//! [`super::build_wasm_unit_module`].

use std::io::Write;
use std::process::{Command, Stdio};

use super::{build_wasm_unit_module, WasmBackend};
use crate::jit::backend::{BackendId, CodegenBackend, TargetArch};
use crate::jit::ir_lower::{lower_function_entry, lower_script_i32, FnEntryParamSpec};
use crate::jit::verifier::{discharge_all_obligations, proof_cache};
use crate::value::TypedArrayKind;

fn assert_valid_wasm_bytes(label: &str, bytes: &[u8]) {
    assert!(bytes.starts_with(b"\0asm\x01\0\0\0"), "{label}: invalid wasm header");
    let Ok(mut child) = Command::new("wasm-tools")
        .args(["validate", "--features", "simd,multi-value", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return;
    };
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(bytes).expect("write wasm bytes to wasm-tools");
    }
    let out = child.wait_with_output().expect("wait for wasm-tools");
    assert!(
        out.status.success(),
        "{label}: wasm-tools validate failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn compile_and_validate_script(label: &str, src: &str) -> Vec<u8> {
    let mut lowered =
        lower_script_i32(src).unwrap_or_else(|e| panic!("{label}: lower failed: {e}"));
    crate::jit::opt::tco::fuse_tail_calls(&mut lowered.callees);
    crate::jit::opt::sra_provenance::propagate_whole_script_field_types(&mut lowered);
    let mut summaries = std::collections::HashMap::new();
    let mut cids: Vec<_> = lowered.callees.keys().copied().collect();
    cids.sort_by_key(|c| c.0);
    for cid in &cids {
        if let Some(cf) = lowered.callees.get_mut(cid) {
            crate::jit::opt::optimize_function_with_callees(cf, &summaries);
            discharge_all_obligations(cf, proof_cache());
            crate::jit::opt::sra_phi::propagate_heap_shape_and_non_null_provenance_with_callees(
                cf, &summaries,
            );
            let s = crate::jit::opt::sra::analyze_callee_escape_with_callees(cf, &summaries);
            summaries.insert(*cid, s);
        }
    }
    crate::jit::opt::optimize_function_with_callees(&mut lowered.func, &summaries);
    discharge_all_obligations(&mut lowered.func, proof_cache());
    crate::jit::opt::sra_phi::propagate_heap_shape_and_non_null_provenance_with_callees(
        &mut lowered.func,
        &summaries,
    );
    let callees_ref: Vec<_> =
        cids.iter().filter_map(|cid| lowered.callees.get(cid).map(|f| (*cid, f))).collect();
    let built = build_wasm_unit_module(&lowered.func, &callees_ref)
        .unwrap_or_else(|e| panic!("{label}: build_wasm_unit_module failed: {e}"));
    assert_eq!(built.exports.len(), 1);
    assert_eq!(built.exports[0].name, "main");
    assert_valid_wasm_bytes(label, &built.wasm_bytes);
    built.wasm_bytes
}

fn wat_disassembly_if_available(bytes: &[u8]) -> Option<String> {
    let mut child = Command::new("wasm-tools")
        .args(["print", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(bytes).expect("write wasm bytes to wasm-tools print");
    }
    let out = child.wait_with_output().expect("wait for wasm-tools print");
    assert!(
        out.status.success(),
        "wasm-tools print failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn wasm_backend_metadata_and_scalar_f64_calls_arrays_objects_validate() {
    let backend = WasmBackend::new();
    assert_eq!(backend.arch(), TargetArch::Wasm32);
    assert_eq!(backend.id(), BackendId::Wasm);
    assert_eq!(backend.id().as_str(), "wasm");

    let scripts = [
        ("counted_i32_loop", "let s = 0; for (let i = 0; i < 100; i++) { s = s + i; } s"),
        (
            "f64_math_fmod_to_int32",
            r#"
            let a = 12.75;
            let b = 3.5;
            let r = (a % b) + Math.sqrt(a) + Math.abs(-b) + Math.fround(a / b);
            let k = ((r | 0) ^ (Math.clz32(16))) + ((42 >>> 1) | 0);
            r + k
            "#,
        ),
        (
            "direct_callee_and_recursion",
            r#"
            function helper(x, y) { return (x * 3 + y) | 0; }
            function fib(n) {
                if (n <= 1) return n;
                return fib(n - 1) + fib(n - 2);
            }
            helper(fib(8), 5)
            "#,
        ),
        (
            "dense_array_and_object_fields",
            r#"
            let arr = [10, 20, 30, 40];
            let pt = { x: 3, y: 4 };
            let sum = 0;
            for (let i = 0; i < arr.length; i++) {
                arr[i] = arr[i] + pt.x;
                sum = sum + arr[i];
            }
            sum + pt.y
            "#,
        ),
        (
            "nested_loops_and_swap_phi",
            r#"
            let a = 0;
            let b = 1;
            let total = 0;
            for (let i = 0; i < 12; i++) {
                let next = (a + b) | 0;
                a = b;
                b = next;
                for (let j = 0; j < 4; j++) {
                    if (j === 2) continue;
                    total = (total + a + j) | 0;
                    if (total > 500) break;
                }
            }
            total + a
            "#,
        ),
        (
            "polymorphic_object_pic",
            r#"
            function read_x(o) { return o.x; }
            let p1 = { x: 10, y: 20 };
            let p2 = { y: 30, x: 40, z: 50 };
            read_x(p1) + read_x(p2)
            "#,
        ),
    ];

    for (label, src) in scripts {
        let bytes = compile_and_validate_script(label, src);
        assert!(bytes.len() > 24, "{label}: expected non-trivial wasm bytes");
        if let Some(wat) = wat_disassembly_if_available(&bytes) {
            assert!(
                !wat.contains("br_table"),
                "{label}: reducible JS CFG must emit structured loop/if/br_if without br_table:\n{wat}"
            );
        }
    }
}

#[test]
fn wasm_backend_emits_and_validates_simd128_v128_typed_array_loops() {
    let f64_src = r#"
        function saxpy(dst, a, b, scale, n) {
            for (let i = 0; i < n; i++) {
                dst[i] = a[i] * scale + b[i];
            }
            return dst[0];
        }
    "#;
    let mut f64_lowered = lower_function_entry(
        f64_src,
        "saxpy",
        &[
            FnEntryParamSpec::TypedArray(TypedArrayKind::Float64),
            FnEntryParamSpec::TypedArray(TypedArrayKind::Float64),
            FnEntryParamSpec::TypedArray(TypedArrayKind::Float64),
            FnEntryParamSpec::F64,
            FnEntryParamSpec::I32,
        ],
    )
    .expect("lower Float64Array saxpy");
    crate::jit::opt::optimize_function(&mut f64_lowered.func);
    discharge_all_obligations(&mut f64_lowered.func, proof_cache());
    let f64_wasm = build_wasm_unit_module(&f64_lowered.func, &[]).expect("emit f64x2 wasm module");
    assert_valid_wasm_bytes("simd128_f64x2_saxpy", &f64_wasm.wasm_bytes);
    if let Some(wat) = wat_disassembly_if_available(&f64_wasm.wasm_bytes) {
        assert!(wat.contains("f64x2.mul"), "expected f64x2.mul in SAXPY WAT:\n{wat}");
        assert!(wat.contains("f64x2.add"), "expected f64x2.add in SAXPY WAT:\n{wat}");
        assert!(!wat.contains("br_table"), "SAXPY must not use br_table:\n{wat}");
    }

    let i32_src = r#"
        function add_i32(dst, a, b, n) {
            for (let i = 0; i < n; i++) {
                dst[i] = (a[i] + b[i]) | 0;
            }
            return dst[0];
        }
    "#;
    let mut i32_lowered = lower_function_entry(
        i32_src,
        "add_i32",
        &[
            FnEntryParamSpec::TypedArray(TypedArrayKind::Int32),
            FnEntryParamSpec::TypedArray(TypedArrayKind::Int32),
            FnEntryParamSpec::TypedArray(TypedArrayKind::Int32),
            FnEntryParamSpec::I32,
        ],
    )
    .expect("lower Int32Array add_i32");
    crate::jit::opt::optimize_function(&mut i32_lowered.func);
    discharge_all_obligations(&mut i32_lowered.func, proof_cache());
    let i32_wasm = build_wasm_unit_module(&i32_lowered.func, &[]).expect("emit i32x4 wasm module");
    assert_valid_wasm_bytes("simd128_i32x4_add", &i32_wasm.wasm_bytes);
    if let Some(wat) = wat_disassembly_if_available(&i32_wasm.wasm_bytes) {
        assert!(wat.contains("i32x4.add"), "expected i32x4.add in add_i32 WAT:\n{wat}");
        assert!(!wat.contains("br_table"), "add_i32 must not use br_table:\n{wat}");
    }

    let dot_src = r#"
        function dot_i32(a, b, n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                sum = (sum + Math.imul(a[i], b[i])) | 0;
            }
            return sum;
        }
    "#;
    let mut dot_lowered = lower_function_entry(
        dot_src,
        "dot_i32",
        &[
            FnEntryParamSpec::TypedArray(TypedArrayKind::Int32),
            FnEntryParamSpec::TypedArray(TypedArrayKind::Int32),
            FnEntryParamSpec::I32,
        ],
    )
    .expect("lower Int32Array dot_i32");
    crate::jit::opt::optimize_function(&mut dot_lowered.func);
    discharge_all_obligations(&mut dot_lowered.func, proof_cache());
    let dot_wasm = build_wasm_unit_module(&dot_lowered.func, &[]).expect("emit i32x4 dot module");
    assert_valid_wasm_bytes("simd128_i32x4_dot", &dot_wasm.wasm_bytes);
    if let Some(wat) = wat_disassembly_if_available(&dot_wasm.wasm_bytes) {
        assert!(wat.contains("i32x4.mul"), "expected i32x4.mul in dot_i32 WAT:\n{wat}");
        assert!(wat.contains("i32x4.add"), "expected i32x4.add in dot_i32 WAT:\n{wat}");
        assert!(
            wat.contains("i32x4.extract_lane"),
            "expected horizontal sum in dot_i32 WAT:\n{wat}"
        );
        assert!(!wat.contains("br_table"), "dot_i32 must not use br_table:\n{wat}");
    }
}
