//! Standard C-ABI WebAssembly JIT host bridge and ready-to-use JavaScript/TypeScript ESM loader.
//!
//! Works across browsers, Web Workers, Node.js, Deno, Bun, Electron, and custom Wasmtime/Wasmer
//! embedders without requiring `wasm-bindgen` or `js-sys`.

#[cfg(target_family = "wasm")]
use rust_alloc::format;
#[cfg(target_family = "wasm")]
use rust_alloc::string::String;
#[cfg(target_family = "wasm")]
use rust_alloc::sync::Arc;
#[cfg(target_family = "wasm")]
use rust_alloc::vec;
#[cfg(target_family = "wasm")]
use rust_alloc::vec::Vec;

#[cfg(target_family = "wasm")]
use super::builder::WasmHelperBinding;
#[cfg(target_family = "wasm")]
use super::{install_wasm_host_compiler, WasmHostCompiler};

/// Import module name (`"cit_host"`) used by the C-ABI WebAssembly host compiler and
/// [`JS_HOST_BRIDGE_ESM`].
pub const CIT_HOST_IMPORT_MODULE: &str = "cit_host";

/// Maximum UTF-8 error message byte length copied across the C-ABI host compile boundary.
#[cfg(target_family = "wasm")]
const MAX_BRIDGE_ERR_BYTES: usize = 512;

/// FFI-safe `(ptr, len, table_index)` descriptor passed to `cit_host.cit_wasm_compile`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RawWasmHelperDesc {
    /// Pointer to UTF-8 import name bytes in shared linear memory.
    pub name_ptr: *const u8,
    /// Byte length of the UTF-8 import name.
    pub name_len: usize,
    /// Non-zero function-table index in `__indirect_function_table`.
    pub table_index: u32,
}

/// FFI-safe `(ptr, len)` UTF-8 string slice passed to `cit_host.cit_wasm_compile`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RawWasmStrDesc {
    /// Pointer to UTF-8 bytes in shared linear memory.
    pub ptr: *const u8,
    /// Byte length of the UTF-8 string.
    pub len: usize,
}

#[cfg(target_family = "wasm")]
#[link(wasm_import_module = "cit_host")]
extern "C" {
    fn cit_wasm_compile(
        wasm_ptr: *const u8,
        wasm_len: usize,
        helpers_ptr: *const RawWasmHelperDesc,
        helpers_len: usize,
        exports_ptr: *const RawWasmStrDesc,
        exports_len: usize,
        out_slots_ptr: *mut u32,
        err_ptr: *mut u8,
        err_cap: usize,
    ) -> i32;

    fn cit_wasm_revoke(slots_ptr: *const u32, slots_len: usize);
}

/// Zero-dependency [`WasmHostCompiler`] invoking the `cit_host.{cit_wasm_compile, cit_wasm_revoke}`
/// WebAssembly imports (paired with [`JS_HOST_BRIDGE_ESM`] in JavaScript runtimes or a two-function
/// host linker binding in Wasmtime/Wasmer).
///
/// Only links the `cit_host` imports when explicitly installed via
/// [`install_extern_c_wasm_compiler`], so standalone `wasm32-wasip1` binaries that do not install
/// a host compiler carry zero unresolved `cit_host` imports.
#[cfg(target_family = "wasm")]
#[derive(Debug, Default, Clone, Copy)]
pub struct ExternCWasmHostCompiler;

#[cfg(target_family = "wasm")]
impl WasmHostCompiler for ExternCWasmHostCompiler {
    fn compile_and_link(
        &self,
        wasm_bytes: &[u8],
        helpers: &[WasmHelperBinding],
        export_names: &[&str],
    ) -> Result<Vec<u32>, String> {
        let raw_helpers: Vec<RawWasmHelperDesc> = helpers
            .iter()
            .map(|h| RawWasmHelperDesc {
                name_ptr: h.name.as_ptr(),
                name_len: h.name.len(),
                table_index: h.table_index,
            })
            .collect();
        let raw_exports: Vec<RawWasmStrDesc> =
            export_names.iter().map(|e| RawWasmStrDesc { ptr: e.as_ptr(), len: e.len() }).collect();
        let mut out_slots = vec![0u32; export_names.len()];
        let mut err_buf = vec![0u8; MAX_BRIDGE_ERR_BYTES];
        // SAFETY: All slices reside in this Wasm instance's linear memory and outlive the
        // synchronous `cit_wasm_compile` call; `out_slots` holds `export_names.len()` `u32` slots
        // and `err_buf` holds `MAX_BRIDGE_ERR_BYTES` bytes.
        let rc = unsafe {
            cit_wasm_compile(
                wasm_bytes.as_ptr(),
                wasm_bytes.len(),
                raw_helpers.as_ptr(),
                raw_helpers.len(),
                raw_exports.as_ptr(),
                raw_exports.len(),
                out_slots.as_mut_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc == 0 {
            if out_slots.contains(&0) {
                let mut non_zero: Vec<u32> = out_slots.into_iter().filter(|&s| s != 0).collect();
                non_zero.sort_unstable();
                non_zero.dedup();
                if !non_zero.is_empty() {
                    self.revoke_slots(&non_zero);
                }
                return Err(String::from("cit_wasm_compile returned null table slot 0"));
            }
            return Ok(out_slots);
        }
        let err_len = (rc.unsigned_abs() as usize).min(err_buf.len());
        let msg = if rc < 0 && err_len > 0 {
            String::from_utf8_lossy(&err_buf[..err_len]).into_owned()
        } else {
            format!("cit_wasm_compile failed (code {rc})")
        };
        Err(msg)
    }

    fn revoke_slots(&self, table_indices: &[u32]) {
        if table_indices.is_empty() {
            return;
        }
        // SAFETY: `table_indices` references `table_indices.len()` valid `u32` slot IDs in linear
        // memory for the duration of the synchronous `cit_wasm_revoke` call.
        unsafe {
            cit_wasm_revoke(table_indices.as_ptr(), table_indices.len());
        }
    }
}

/// Installs [`ExternCWasmHostCompiler`] as the active global WebAssembly JIT compiler on `wasm32`
/// targets. Pair with [`JS_HOST_BRIDGE_ESM`] when instantiating the parent `.wasm` module and link
/// with `-C link-arg=--export-table -C link-arg=--growable-table` so `__indirect_function_table`
/// is exported and growable.
#[cfg(target_family = "wasm")]
pub fn install_extern_c_wasm_compiler() {
    install_wasm_host_compiler(Arc::new(ExternCWasmHostCompiler));
}

/// Canonical, self-contained ES module implementing the `cit_host` WebAssembly import object for
/// browsers, Web Workers, Node.js, Deno, and Bun.
///
/// Compiles JIT-emitted `.wasm` bytes via `WebAssembly.Module` + `WebAssembly.Instance` (or async
/// `WebAssembly.compile` + `WebAssembly.instantiate` via `compileModuleAsync` / `precompileAsync` /
/// `instantiateAsync`, avoiding browser main-thread sync compile size limits), links shared
/// `env.memory`, `env.__indirect_function_table`, and direct Wasm-to-Wasm runtime helpers,
/// installs exported JIT functions into `__indirect_function_table` with free-list slot reuse, and
/// clears revoked slots to `null` on drop for fail-closed indirect-call trapping.
pub const JS_HOST_BRIDGE_ESM: &str = r#"// Self-contained `cit` WebAssembly JIT host bridge (Browser / Worker / Node / Deno / Bun).
export function createCitWasmBridge(options = {}) {
  const MAX_PRECOMPILED_MODULES = 64;
  const isBrowserMainThread =
    typeof globalThis !== "undefined" &&
    typeof globalThis.document !== "undefined" &&
    typeof globalThis.WorkerGlobalScope === "undefined";
  const allowSyncCompile =
    options && typeof options.allowSyncCompile === "boolean"
      ? options.allowSyncCompile
      : !isBrowserMainThread;
  const useJspi = Boolean(
    options && options.useJspi && typeof WebAssembly.Suspending === "function",
  );
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  const freeSlots = [];
  const precompiledModules = new Map();
  const pendingCompiles = new Map();
  let precompileHook = null;
  let memory = null;
  let table = null;
  let compiledModules = 0;
  let precompiledHits = 0;
  let asyncQueuedMisses = 0;
  let liveSlots = 0;

  function fingerprintBytes(bytes) {
    let h1 = 0x811c9dc5;
    let h2 = 0x9e3779b9;
    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i];
      h1 = Math.imul(h1 ^ b, 0x01000193) >>> 0;
      h2 = Math.imul(h2 ^ (b + i), 0x85ebca6b) >>> 0;
    }
    return `${bytes.length}:${h1.toString(16)}:${h2.toString(16)}`;
  }

  function bytesEqual(a, b) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== b[i]) return false;
    }
    return true;
  }

  function cloneBytes(wasmBytes) {
    if (wasmBytes instanceof Uint8Array) {
      return wasmBytes.slice();
    }
    if (ArrayBuffer.isView(wasmBytes)) {
      return new Uint8Array(wasmBytes.buffer, wasmBytes.byteOffset, wasmBytes.byteLength).slice();
    }
    return new Uint8Array(wasmBytes).slice();
  }

  function cachePrecompiled(bytesCopy, mod) {
    const key = fingerprintBytes(bytesCopy);
    if (precompiledModules.has(key)) {
      precompiledModules.delete(key);
    } else if (precompiledModules.size >= MAX_PRECOMPILED_MODULES) {
      const oldest = precompiledModules.keys().next();
      if (!oldest.done) precompiledModules.delete(oldest.value);
    }
    precompiledModules.set(key, { bytes: bytesCopy, mod });
    return key;
  }

  function lookupPrecompiled(codeView) {
    if (precompiledModules.size === 0) return null;
    const hit = precompiledModules.get(fingerprintBytes(codeView));
    if (hit && bytesEqual(hit.bytes, codeView)) {
      precompiledHits += 1;
      return hit.mod;
    }
    return null;
  }

  function rollbackSlots(allocated) {
    for (const slot of allocated) {
      if (slot !== 0 && slot < table.length && table.get(slot) !== null) {
        table.set(slot, null);
        freeSlots.push(slot);
        liveSlots = Math.max(0, liveSlots - 1);
      }
    }
  }

  function buildEnvFromHelperEntries(helpers) {
    const env = Object.create(null);
    env.memory = memory;
    env.__indirect_function_table = table;
    for (const { name, slot } of helpers) {
      if (RESERVED_ENV_NAMES.has(name)) {
        throw new Error(`reserved env import name '${name}'`);
      }
      const fn = table.get(slot);
      if (typeof fn !== "function") {
        throw new Error(`invalid helper table slot ${slot} for '${name}'`);
      }
      env[name] = fn;
    }
    return env;
  }

  function installExports(inst, exportNames) {
    const allocated = [];
    try {
      for (let i = 0; i < exportNames.length; i++) {
        const fn = inst.exports[exportNames[i]];
        if (typeof fn !== "function") {
          throw new Error(`missing function export '${exportNames[i]}'`);
        }
        allocated.push(allocSlot(fn));
      }
      return allocated;
    } catch (err) {
      rollbackSlots(allocated);
      throw err;
    }
  }

  function copyIfShared(buf, ptr, len) {
    const view = new Uint8Array(buf, ptr >>> 0, len >>> 0);
    if (typeof SharedArrayBuffer !== "undefined" && buf instanceof SharedArrayBuffer) {
      return view.slice();
    }
    return view;
  }

  function decodeUtf8(buf, ptr, len) {
    return decoder.decode(copyIfShared(buf, ptr, len));
  }

  function allocSlot(fn) {
    let idx;
    if (freeSlots.length > 0) {
      idx = freeSlots.pop();
      table.set(idx, fn);
    } else {
      try {
        if (table.length === 0) {
          table.grow(1);
        }
        idx = table.grow(1);
      } catch (err) {
        throw new Error(
          `failed to grow __indirect_function_table (link with -C link-arg=--export-table -C link-arg=--growable-table): ${err}`,
        );
      }
      table.set(idx, fn);
    }
    liveSlots += 1;
    return idx >>> 0;
  }

  function writeError(errPtr, errCap, err) {
    const msg = String(err && err.message ? err.message : err);
    if (!memory || errCap === 0) return -1;
    const bytes = encoder.encode(msg);
    const out = new Uint8Array(memory.buffer, errPtr >>> 0, errCap >>> 0);
    const n = Math.min(bytes.length, out.length);
    out.set(bytes.subarray(0, n));
    return -Math.max(1, n);
  }

  const RESERVED_ENV_NAMES = new Set([
    "memory",
    "__indirect_function_table",
    "__proto__",
    "constructor",
    "prototype",
  ]);

  function enqueueAsyncCompile(codeView) {
    const bytesCopy = cloneBytes(codeView);
    const key = fingerprintBytes(bytesCopy);
    const existing = pendingCompiles.get(key);
    if (existing) return existing;
    const task = Promise.resolve()
      .then(() => (precompileHook ? precompileHook(bytesCopy) : WebAssembly.compile(bytesCopy)))
      .then((mod) => {
        if (!(mod instanceof WebAssembly.Module)) {
          throw new Error("precompile hook did not resolve to a WebAssembly.Module");
        }
        cachePrecompiled(bytesCopy, mod);
        return mod;
      })
      .finally(() => {
        pendingCompiles.delete(key);
      });
    // Attach a handler so background queue rejections never trigger unhandledrejection before
    // the caller awaits `flushPendingCompiles()`.
    task.catch(() => {});
    pendingCompiles.set(key, task);
    return task;
  }

  function decodeCompileAbi(buf, helpersPtr, helpersLen, exportsPtr, exportsLen) {
    const view = new DataView(buf);
    const env = Object.create(null);
    env.memory = memory;
    env.__indirect_function_table = table;
    for (let i = 0; i < (helpersLen >>> 0); i++) {
      const base = (helpersPtr >>> 0) + i * 12;
      const nPtr = view.getUint32(base, true);
      const nLen = view.getUint32(base + 4, true);
      const tIdx = view.getUint32(base + 8, true);
      const name = decodeUtf8(buf, nPtr, nLen);
      if (RESERVED_ENV_NAMES.has(name)) {
        throw new Error(`reserved env import name '${name}'`);
      }
      const fn = table.get(tIdx);
      if (typeof fn !== "function") {
        throw new Error(`invalid helper table slot ${tIdx} for '${name}'`);
      }
      env[name] = fn;
    }
    const exportNames = [];
    for (let i = 0; i < (exportsLen >>> 0); i++) {
      const base = (exportsPtr >>> 0) + i * 8;
      const ePtr = view.getUint32(base, true);
      const eLen = view.getUint32(base + 4, true);
      exportNames.push(decodeUtf8(buf, ePtr, eLen));
    }
    return { env, exportNames };
  }

  function writeInstalledSlots(inst, exportNames, outSlotsPtr, allocated) {
    const outView = new DataView(memory.buffer);
    for (let i = 0; i < exportNames.length; i++) {
      const fn = inst.exports[exportNames[i]];
      if (typeof fn !== "function") {
        throw new Error(`missing function export '${exportNames[i]}'`);
      }
      const slot = allocSlot(fn);
      allocated.push(slot);
      outView.setUint32((outSlotsPtr >>> 0) + i * 4, slot, true);
    }
  }

  async function compileFromAbiAsync(
    wasmPtr, wasmLen,
    helpersPtr, helpersLen,
    exportsPtr, exportsLen,
    outSlotsPtr,
    errPtr, errCap,
  ) {
    if (!memory || !table) {
      return writeError(errPtr, errCap, "cit bridge not bound to instance exports");
    }
    const allocated = [];
    try {
      const buf = memory.buffer;
      const { env, exportNames } = decodeCompileAbi(
        buf, helpersPtr, helpersLen, exportsPtr, exportsLen,
      );
      const bytesCopy = cloneBytes(copyIfShared(buf, wasmPtr, wasmLen));
      let mod = lookupPrecompiled(bytesCopy);
      if (!mod) {
        mod = precompileHook
          ? await precompileHook(bytesCopy)
          : await WebAssembly.compile(bytesCopy);
        if (!(mod instanceof WebAssembly.Module)) {
          throw new Error("precompile hook did not resolve to a WebAssembly.Module");
        }
        cachePrecompiled(bytesCopy, mod);
      }
      const inst = await WebAssembly.instantiate(mod, { env });
      writeInstalledSlots(inst, exportNames, outSlotsPtr, allocated);
      compiledModules += 1;
      return 0;
    } catch (err) {
      rollbackSlots(allocated);
      return writeError(errPtr, errCap, err);
    }
  }

  function citWasmCompileSync(
    wasmPtr, wasmLen,
    helpersPtr, helpersLen,
    exportsPtr, exportsLen,
    outSlotsPtr,
    errPtr, errCap,
  ) {
    if (!memory || !table) {
      return writeError(errPtr, errCap, "cit bridge not bound to instance exports");
    }
    const allocated = [];
    try {
      const buf = memory.buffer;
      const { env, exportNames } = decodeCompileAbi(
        buf, helpersPtr, helpersLen, exportsPtr, exportsLen,
      );
      const codeView = copyIfShared(buf, wasmPtr, wasmLen);
      let mod = lookupPrecompiled(codeView);
      if (!mod) {
        if (!allowSyncCompile) {
          enqueueAsyncCompile(codeView);
          asyncQueuedMisses += 1;
          return writeError(
            errPtr,
            errCap,
            "cit_wasm_compile: async WebAssembly.compile queued (sync compile disabled on main thread; await flushPendingCompiles() or call compileFromAbiAsync)",
          );
        }
        mod = new WebAssembly.Module(codeView);
      }
      const inst = new WebAssembly.Instance(mod, { env });
      writeInstalledSlots(inst, exportNames, outSlotsPtr, allocated);
      compiledModules += 1;
      return 0;
    } catch (err) {
      rollbackSlots(allocated);
      return writeError(errPtr, errCap, err);
    }
  }

  const imports = {
    cit_wasm_compile: useJspi
      ? new WebAssembly.Suspending(compileFromAbiAsync)
      : citWasmCompileSync,
    cit_wasm_revoke(slotsPtr, slotsLen) {
      if (!memory || !table) return;
      const view = new DataView(memory.buffer);
      for (let i = 0; i < (slotsLen >>> 0); i++) {
        const slot = view.getUint32((slotsPtr >>> 0) + i * 4, true);
        if (slot !== 0 && slot < table.length && table.get(slot) !== null) {
          table.set(slot, null);
          freeSlots.push(slot);
          liveSlots = Math.max(0, liveSlots - 1);
        }
      }
    },
  };

  return {
    imports,
    bindInstance(instanceOrExports) {
      const exports =
        instanceOrExports && instanceOrExports.exports
          ? instanceOrExports.exports
          : instanceOrExports;
      memory = exports && exports.memory;
      table = exports && exports.__indirect_function_table;
      if (!memory) throw new Error("Wasm instance must export 'memory'");
      if (!table) {
        throw new Error(
          "Wasm instance must export '__indirect_function_table' (link with -C link-arg=--export-table -C link-arg=--growable-table, and pass --keep-lld-exports to wasm-bindgen)",
        );
      }
    },
    setPrecompileHook(hook) {
      if (hook !== null && typeof hook !== "function") {
        throw new Error("precompile hook must be a function or null");
      }
      precompileHook = hook;
    },
    registerPrecompiled(wasmBytes, mod) {
      if (!(mod instanceof WebAssembly.Module)) {
        throw new Error("registerPrecompiled requires a WebAssembly.Module");
      }
      return cachePrecompiled(cloneBytes(wasmBytes), mod);
    },
    clearPrecompiled() {
      precompiledModules.clear();
    },
    async compileModuleAsync(wasmBytes) {
      const bytesCopy = cloneBytes(wasmBytes);
      const cached = lookupPrecompiled(bytesCopy);
      if (cached) return cached;
      const mod = precompileHook
        ? await precompileHook(bytesCopy)
        : await WebAssembly.compile(bytesCopy);
      if (!(mod instanceof WebAssembly.Module)) {
        throw new Error("precompile hook did not resolve to a WebAssembly.Module");
      }
      return mod;
    },
    async precompileAsync(wasmBytes) {
      const bytesCopy = cloneBytes(wasmBytes);
      const mod = precompileHook
        ? await precompileHook(bytesCopy)
        : await WebAssembly.compile(bytesCopy);
      if (!(mod instanceof WebAssembly.Module)) {
        throw new Error("precompile hook did not resolve to a WebAssembly.Module");
      }
      cachePrecompiled(bytesCopy, mod);
      return mod;
    },
    async instantiateAsync(moduleOrBytes, helpers = [], exportNames = []) {
      if (!memory || !table) {
        throw new Error("cit bridge not bound to instance exports");
      }
      const env = buildEnvFromHelperEntries(helpers);
      let inst;
      if (moduleOrBytes instanceof WebAssembly.Module) {
        inst = await WebAssembly.instantiate(moduleOrBytes, { env });
      } else {
        const bytesCopy = cloneBytes(moduleOrBytes);
        const cached = lookupPrecompiled(bytesCopy);
        if (cached) {
          inst = await WebAssembly.instantiate(cached, { env });
        } else {
          const result = await WebAssembly.instantiate(bytesCopy, { env });
          inst = result.instance;
        }
      }
      const slots = installExports(inst, exportNames);
      compiledModules += 1;
      return { instance: inst, slots };
    },
    compileFromAbiAsync,
    async flushPendingCompiles() {
      const batch = Array.from(pendingCompiles.values());
      if (batch.length === 0) return [];
      return Promise.allSettled(batch);
    },
    stats() {
      return {
        compiledModules,
        liveSlots,
        recycledSlots: freeSlots.length,
        precompiledModules: precompiledModules.size,
        precompiledHits,
        pendingCompiles: pendingCompiles.size,
        asyncQueuedMisses,
        allowSyncCompile,
        useJspi,
      };
    },
  };
}
"#;
