pub use cit::compile_stack::{
    with_compile_stack, COMPILE_STACK_BYTES, COMPILE_STACK_RED_ZONE_BYTES,
};

#[cfg(test)]
mod tests {
    use super::with_compile_stack;
    use crate::jit::backend::{cranelift::CraneliftBackend, CodegenBackend};

    #[test]
    fn compile_lua_and_js_succeed_on_64kib_small_stack_thread() {
        // Warm lazy TargetIsa outside the 64 KiB thread or inside with_compile_stack.
        let handle = std::thread::Builder::new()
            .name(String::from("small-64k-compile-worker"))
            .stack_size(64 * 1024)
            .spawn(|| {
                with_compile_stack(|| {
                    #[cfg(feature = "lua-mutator")]
                    {
                        let lua_src = r#"
                            return function(buf, max_size)
                                local acc = 0
                                for i = 1, #buf do
                                    local b = string.byte(buf, i)
                                    if b % 2 == 0 then
                                        acc = (acc + b * 3) % 255
                                    else
                                        acc = (acc ~ b) % 255
                                    end
                                end
                                return luafl.patch(buf, 1, string.char(acc))
                            end
                        "#;
                        let jit = crate::lua::compile_lua_uncached(lua_src)
                            .expect("Lua Cranelift compile on 64 KiB thread must succeed");
                        let mut buf = b"ABCD".to_vec();
                        let mut seed = 1u64;
                        jit.mutate_vec_in_place(&mut buf, 64, &mut seed, 10_000, &[])
                            .expect("execution must succeed");
                        assert_eq!(buf.len(), 4);

                        let js_mut = crate::jit::mutator_jit::lower::compile_js_mutator_uncached(
                            "function mutate(buf, max_size) { for (let i = 0; i < buf.length; i++) { buf[i] = (buf[i] + i) % 255; } return buf; }",
                        )
                        .expect("JS mutator Cranelift compile on 64 KiB thread must succeed");
                        js_mut
                            .mutate_vec_in_place(&mut buf, 64, &mut seed, 10_000, &[])
                            .expect("JS mutator execution must succeed");
                    }

                    let lowered = crate::jit::ir_lower::lower_script_i32(
                        "function f(n) { let s = 0; for (let i = 0; i < n; i = i + 1) { s = s + i; } return s; } f(10)",
                    )
                    .expect("JS IR lowering on 64 KiB thread must succeed");
                    let emitted = CraneliftBackend::new()
                        .emit(&lowered.func)
                        .expect("JS Tier-2 Cranelift emit on 64 KiB thread must succeed");
                    assert!(!emitted.code.is_empty());
                });
            })
            .expect("spawn 64 KiB thread");
        handle.join().expect("64 KiB compile worker must not overflow stack");
    }
}
