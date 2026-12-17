//! Fail-closed `JsValue` argument marshalling, alias/getter/sparse-array guards, transactional
//! copy-back for mutated arrays/TypedArrays, and `NativeFunction` wrapper installation.

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
mod borrow;
mod typed_array;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use boa_engine::object::builtins::{JsArrayBuffer, JsTypedArray};
use boa_engine::object::{FunctionObjectBuilder, IndexProperties};
use boa_engine::property::{PropertyDescriptor, PropertyKey};
use boa_engine::{js_string, Context, JsObject, JsResult, JsString, JsValue, NativeFunction};
use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use self::typed_array::inspect_typed_array;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
use self::typed_array::{alloc_and_copy_typed_array, TypedArrayCopySpec};
use super::analysis::PureFunctionPlan;
use super::taint::{pure_globals_intact, PureGlobalsSnapshot};
use super::FunctionJitStatus;
use crate::jit::hotness::JitTier;
use crate::jit::ir::IrType;
use crate::jit::ir_lower::FnEntryParamSpec;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
use crate::jit::tiering::CachedCode;
use crate::jit::tiering::DEOPT_BLOCKLIST_THRESHOLD;
use crate::value::{alloc_heap_object, JitValue, ObjKind, TypedArrayKind, NEGATIVE_ZERO_BITS};

const MAX_FAST_ARRAY_ELEMS: usize = 65_536;
const MAX_JIT_CALL_ARGS: usize = 6;

/// Shared atomic telemetry counters across all JIT-wrapped functions in a [`super::BoaJitEngine`].
#[derive(Debug, Default)]
pub(super) struct EngineSharedCounters {
    pub whole_script_native_runs: AtomicU64,
    pub per_fn_native_calls: AtomicU64,
    pub per_fn_tier1_calls: AtomicU64,
    pub per_fn_tier2_calls: AtomicU64,
    pub interpreter_fallbacks: AtomicU64,
    pub compiled_functions: AtomicUsize,
}

#[derive(Default)]
struct SpecEntry {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    tier1: Option<Arc<CachedCode>>,
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    tier2: Option<Arc<CachedCode>>,
    unsupported_mask: u8,
    counted_compiled: bool,
}

impl SpecEntry {
    #[inline]
    const fn bit(tier: JitTier) -> u8 {
        match tier {
            JitTier::Tier0Interpreter => 0,
            JitTier::Tier1Baseline => 1 << 0,
            JitTier::Tier2Optimized => 1 << 1,
        }
    }
}

/// Per-function hotness, compilation cache, and fallback counters.
pub(super) struct JitFnSlot {
    pub plan: PureFunctionPlan,
    pub tier1_threshold: usize,
    pub tier2_threshold: usize,
    pub shared: Arc<EngineSharedCounters>,
    pub calls: AtomicU64,
    pub tier1_calls: AtomicU64,
    pub tier2_calls: AtomicU64,
    pub fallbacks: AtomicU64,
    pub consecutive_deopts: AtomicUsize,
    pub blocklisted: AtomicBool,
    specs: Mutex<FxHashMap<Vec<FnEntryParamSpec>, SpecEntry>>,
}

impl JitFnSlot {
    pub fn new(
        plan: PureFunctionPlan,
        tier1_threshold: usize,
        tier2_threshold: usize,
        shared: Arc<EngineSharedCounters>,
    ) -> Self {
        Self {
            plan,
            tier1_threshold: tier1_threshold.max(1),
            tier2_threshold: tier2_threshold.max(tier1_threshold.max(1)),
            shared,
            calls: AtomicU64::new(0),
            tier1_calls: AtomicU64::new(0),
            tier2_calls: AtomicU64::new(0),
            fallbacks: AtomicU64::new(0),
            consecutive_deopts: AtomicUsize::new(0),
            blocklisted: AtomicBool::new(false),
            specs: Mutex::new(FxHashMap::default()),
        }
    }

    pub fn snapshot_status(&self) -> FunctionJitStatus {
        let calls = self.calls.load(Ordering::Relaxed);
        let t1 = self.tier1_calls.load(Ordering::Relaxed);
        let t2 = self.tier2_calls.load(Ordering::Relaxed);
        let fb = self.fallbacks.load(Ordering::Relaxed);
        let bl = self.blocklisted.load(Ordering::Relaxed);
        let tier = if bl {
            JitTier::Tier0Interpreter
        } else if t2 > 0 {
            JitTier::Tier2Optimized
        } else if t1 > 0 {
            JitTier::Tier1Baseline
        } else {
            JitTier::Tier0Interpreter
        };
        FunctionJitStatus {
            tier,
            calls,
            tier1_calls: t1,
            tier2_calls: t2,
            interpreter_fallbacks: fb,
            blocklisted: bl,
        }
    }

    #[inline]
    fn record_fallback(&self) {
        self.fallbacks.fetch_add(1, Ordering::Relaxed);
        self.shared.interpreter_fallbacks.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    fn get_or_compile_spec(
        &self,
        param_specs: &[FnEntryParamSpec],
        tier: JitTier,
    ) -> Option<Arc<CachedCode>> {
        let bit = SpecEntry::bit(tier);
        {
            let guard = self.specs.lock();
            if let Some(entry) = guard.get(param_specs) {
                if (entry.unsupported_mask & bit) != 0 {
                    return None;
                }
                let hit = match tier {
                    JitTier::Tier1Baseline => entry.tier1.as_ref().map(Arc::clone),
                    JitTier::Tier2Optimized => entry.tier2.as_ref().map(Arc::clone),
                    JitTier::Tier0Interpreter => None,
                };
                if hit.is_some() {
                    return hit;
                }
            }
        }
        let compiled = crate::jit::tiering::cache::compile_function_entry_cached(
            &self.plan.bundle_src,
            &self.plan.name,
            param_specs,
            tier,
            true,
        );
        let mut guard = self.specs.lock();
        let entry = guard.entry(param_specs.to_vec()).or_default();
        match compiled {
            Some(arc) => {
                if !entry.counted_compiled {
                    entry.counted_compiled = true;
                    self.shared.compiled_functions.fetch_add(1, Ordering::Relaxed);
                }
                match tier {
                    JitTier::Tier1Baseline => entry.tier1 = Some(Arc::clone(&arc)),
                    JitTier::Tier2Optimized => entry.tier2 = Some(Arc::clone(&arc)),
                    JitTier::Tier0Interpreter => {}
                }
                Some(arc)
            }
            None => {
                entry.unsupported_mask |= bit;
                None
            }
        }
    }
}

#[derive(Clone)]
struct PlainSlotHandle(Arc<JitFnSlot>);

impl boa_engine::gc::Finalize for PlainSlotHandle {}

// SAFETY: `PlainSlotHandle` holds only pure Rust state (`Arc<JitFnSlot>`) with zero Boa `Gc` pointers.
unsafe impl boa_engine::gc::Trace for PlainSlotHandle {
    boa_engine::gc::empty_trace!();
}

enum CopyBackKind {
    JsArray { js_obj: JsObject, jit_hdr_addr: usize },
    TypedArray { js_obj: JsObject, jit_hdr_addr: usize, kind: TypedArrayKind },
}

enum PreparedArg {
    DenseArray {
        js_obj: JsObject,
        elem_ty: IrType,
        may_mutate: bool,
    },
    TypedArray {
        js_obj: JsObject,
        backing_buf: JsObject,
        array_buffer: Option<JsArrayBuffer>,
        kind: TypedArrayKind,
        len: usize,
        byte_off: usize,
        byte_len: usize,
        may_mutate: bool,
    },
}

struct InspectedCallArgs {
    specs: [FnEntryParamSpec; MAX_JIT_CALL_ARGS],
    spec_len: usize,
    raw_regs: [u64; MAX_JIT_CALL_ARGS],
    prepared: [Option<(usize, PreparedArg)>; MAX_JIT_CALL_ARGS],
    prepared_len: usize,
}

impl InspectedCallArgs {
    #[inline]
    fn specs_slice(&self) -> &[FnEntryParamSpec] {
        &self.specs[..self.spec_len]
    }

    #[inline]
    fn prepared_iter(&self) -> impl Iterator<Item = &(usize, PreparedArg)> {
        self.prepared[..self.prepared_len].iter().flatten()
    }
}

fn proto_has_no_index_props(proto: &JsObject) -> bool {
    let borrowed = proto.borrow();
    match borrowed.properties().index_properties() {
        IndexProperties::DenseI32(it) => it.len() == 0,
        IndexProperties::DenseF64(it) => it.len() == 0,
        IndexProperties::DenseElement(it) => it.len() == 0,
        IndexProperties::SparseElement(it) => it.len() == 0,
        IndexProperties::SparseProperty(it) => it.len() == 0,
    }
}

fn array_proto_is_clean(context: &Context) -> bool {
    let arr_proto = context.intrinsics().constructors().array().prototype();
    let obj_proto = context.intrinsics().constructors().object().prototype();
    arr_proto.prototype().as_ref() == Some(&obj_proto)
        && proto_has_no_index_props(&arr_proto)
        && proto_has_no_index_props(&obj_proto)
}

fn js_array_is_dense_writable_with_min_len(obj: &JsObject, min_len: usize) -> bool {
    let borrowed = obj.borrow();
    let props = borrowed.properties();
    let Some(len_desc) = props.get(&PropertyKey::from(js_string!("length"))) else {
        return false;
    };
    if !len_desc.writable().unwrap_or(false) {
        return false;
    }
    let Some(raw_len) = len_desc.value().and_then(JsValue::as_number) else {
        return false;
    };
    if !raw_len.is_finite()
        || raw_len < 0.0
        || raw_len.fract() != 0.0
        || raw_len > MAX_FAST_ARRAY_ELEMS as f64
    {
        return false;
    }
    let cur_len = raw_len as usize;
    if cur_len < min_len {
        return false;
    }
    match props.index_properties() {
        IndexProperties::DenseI32(it) => it.len() == cur_len,
        IndexProperties::DenseF64(it) => it.len() == cur_len,
        IndexProperties::DenseElement(it) => it.len() == cur_len,
        _ => false,
    }
}

fn inspect_dense_js_array(
    obj: &JsObject,
    may_mutate: bool,
    context: &mut Context,
) -> Option<IrType> {
    if !obj.is_array() || !array_proto_is_clean(context) {
        return None;
    }
    let expected_proto = context.intrinsics().constructors().array().prototype();
    if obj.prototype().as_ref() != Some(&expected_proto) {
        return None;
    }
    if may_mutate && !obj.is_extensible(context).unwrap_or(false) {
        return None;
    }
    let borrowed = obj.borrow();
    let props = borrowed.properties();
    let len_desc = props.get(&PropertyKey::from(js_string!("length")))?;
    if may_mutate && !len_desc.writable().unwrap_or(false) {
        return None;
    }
    let raw_len = len_desc.value()?.as_number()?;
    if !raw_len.is_finite()
        || raw_len < 0.0
        || raw_len.fract() != 0.0
        || raw_len > MAX_FAST_ARRAY_ELEMS as f64
    {
        return None;
    }
    let declared_len = raw_len as usize;
    match props.index_properties() {
        IndexProperties::DenseI32(it) if it.len() == declared_len => Some(IrType::I32),
        IndexProperties::DenseF64(it) if it.len() == declared_len => Some(IrType::F64),
        IndexProperties::DenseElement(it) if it.len() == declared_len => {
            let mut all_i32 = true;
            for (_, elem) in it {
                let n = elem.as_number()?;
                if n.to_bits() == NEGATIVE_ZERO_BITS
                    || n.fract() != 0.0
                    || n < f64::from(i32::MIN)
                    || n > f64::from(i32::MAX)
                {
                    all_i32 = false;
                }
            }
            Some(if all_i32 { IrType::I32 } else { IrType::F64 })
        }
        _ => None,
    }
}

fn alloc_dense_js_array(
    obj: &JsObject,
    elem_ty: IrType,
    may_mutate: bool,
) -> Option<(u64, Option<CopyBackKind>)> {
    let elems = {
        let borrowed = obj.borrow();
        let props = borrowed.properties();
        match (elem_ty, props.index_properties()) {
            (IrType::I32, IndexProperties::DenseI32(it)) => {
                it.map(|(_, &v)| JitValue::i32(v)).collect::<Vec<_>>()
            }
            (IrType::F64, IndexProperties::DenseF64(it)) => {
                it.map(|(_, &v)| JitValue::f64(v)).collect::<Vec<_>>()
            }
            (IrType::I32, IndexProperties::DenseElement(it)) => it
                .map(|(_, elem)| elem.as_number().map(|n| JitValue::i32(n as i32)))
                .collect::<Option<Vec<_>>>()?,
            (IrType::F64, IndexProperties::DenseElement(it)) => it
                .map(|(_, elem)| elem.as_number().map(JitValue::f64))
                .collect::<Option<Vec<_>>>()?,
            _ => return None,
        }
    };
    let jv = alloc_heap_object(0, ObjKind::Array, Vec::new(), elems);
    if jv.payload == 0 {
        return None;
    }
    let cb = may_mutate
        .then(|| CopyBackKind::JsArray { js_obj: obj.clone(), jit_hdr_addr: jv.payload as usize });
    Some((jv.payload, cb))
}

fn inspect_call_arguments(
    args: &[JsValue],
    plan: &PureFunctionPlan,
    context: &mut Context,
) -> Option<InspectedCallArgs> {
    if args.len() < plan.min_args {
        return None;
    }
    if let Some(max_args) = plan.max_args {
        if args.len() > max_args {
            return None;
        }
    }
    if args.len() > MAX_JIT_CALL_ARGS {
        return None;
    }

    let mut specs = [FnEntryParamSpec::Undefined; MAX_JIT_CALL_ARGS];
    let mut raw_regs = [0u64; MAX_JIT_CALL_ARGS];
    let mut prepared: [Option<(usize, PreparedArg)>; MAX_JIT_CALL_ARGS] =
        [None, None, None, None, None, None];
    let mut prepared_len = 0usize;
    let mut seen_identities: [Option<(JsObject, bool)>; MAX_JIT_CALL_ARGS] =
        [None, None, None, None, None, None];
    let mut seen_len = 0usize;

    for (idx, val) in args.iter().enumerate() {
        let may_mutate = plan.mutated_params.get(idx).copied().unwrap_or(true);
        if val.is_undefined() {
            specs[idx] = FnEntryParamSpec::Undefined;
            raw_regs[idx] = 0;
        } else if val.is_null() {
            specs[idx] = FnEntryParamSpec::Null;
            raw_regs[idx] = 1;
        } else if let Some(b) = val.as_boolean() {
            specs[idx] = FnEntryParamSpec::Bool;
            raw_regs[idx] = u64::from(b);
        } else if let Some(n) = val.as_number() {
            if n.to_bits() != NEGATIVE_ZERO_BITS
                && n.fract() == 0.0
                && n >= f64::from(i32::MIN)
                && n <= f64::from(i32::MAX)
            {
                specs[idx] = FnEntryParamSpec::I32;
                raw_regs[idx] = (n as i32) as u32 as u64;
            } else {
                specs[idx] = FnEntryParamSpec::F64;
                raw_regs[idx] = n.to_bits();
            }
        } else {
            let obj = val.as_object()?;
            let (spec, alias_token, prep) =
                if let Some(elem_ty) = inspect_dense_js_array(&obj, may_mutate, context) {
                    (
                        FnEntryParamSpec::DenseArray(elem_ty),
                        obj.clone(),
                        PreparedArg::DenseArray { js_obj: obj.clone(), elem_ty, may_mutate },
                    )
                } else {
                    inspect_typed_array(&obj, may_mutate, context)?
                };
            if seen_identities[..seen_len].iter().flatten().any(|(prev_obj, prev_mut)| {
                JsObject::equals(prev_obj, &alias_token) && (*prev_mut || may_mutate)
            }) {
                return None;
            }
            seen_identities[seen_len] = Some((alias_token, may_mutate));
            seen_len += 1;
            specs[idx] = spec;
            prepared[prepared_len] = Some((idx, prep));
            prepared_len += 1;
        }
    }

    Some(InspectedCallArgs { specs, spec_len: args.len(), raw_regs, prepared, prepared_len })
}

fn snapshot_copy_back_values(cb: &CopyBackKind, context: &mut Context) -> Option<Vec<JsValue>> {
    use crate::value::ValueTag;
    match cb {
        CopyBackKind::JsArray { jit_hdr_addr, .. } => {
            let hdr = crate::value::resolve_live_heap_ptr(*jit_hdr_addr as u64)?;
            // SAFETY: `resolve_live_heap_ptr` and active `GcPinGuard` ensure `hdr` is live.
            let slots = unsafe { crate::value::heap_object_slots(hdr) }.to_vec();
            let mut out = Vec::with_capacity(slots.len());
            for slot in slots {
                let js_elem = if slot.tag == ValueTag::I32 as u32 {
                    JsValue::from(slot.as_i32())
                } else if slot.tag == ValueTag::Int as u32 {
                    let n = slot.payload as i64;
                    i32::try_from(n).map_or_else(|_| JsValue::from(n as f64), JsValue::from)
                } else if slot.tag == ValueTag::F64 as u32 {
                    crate::jit::tiering::cache::f64_to_exact_js_value(slot.as_f64())
                } else {
                    slot.to_js_with_ctx(context)
                };
                out.push(js_elem);
            }
            Some(out)
        }
        CopyBackKind::TypedArray { jit_hdr_addr, kind, .. } => {
            let hdr = crate::value::resolve_live_heap_ptr(*jit_hdr_addr as u64)?;
            // SAFETY: `hdr` is a live prefixed `TypedArray` pinned by `GcPinGuard`.
            let bytes = unsafe { crate::value::try_heap_object_raw_bytes(hdr) }?.to_vec();
            // SAFETY: `hdr` is verified live above.
            let len = unsafe { (*hdr).len as usize };
            let needed = len.checked_mul(kind.elem_size())?;
            if bytes.len() < needed {
                return None;
            }
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                out.push(kind.read_le_to_js_value(&bytes, i));
            }
            Some(out)
        }
    }
}

fn try_fast_copy_back_typed_array(
    js_obj: &JsObject,
    jit_hdr_addr: usize,
    kind: TypedArrayKind,
    context: &mut Context,
) -> bool {
    if !cfg!(target_endian = "little") {
        return false;
    }
    let Some(hdr) = crate::value::resolve_live_heap_ptr(jit_hdr_addr as u64) else {
        return false;
    };
    // SAFETY: `is_valid_live_heap_ptr` and active `GcPinGuard` ensure `hdr` is a live TypedArray.
    let Some(src_bytes) = (unsafe { crate::value::try_heap_object_raw_bytes(hdr) }) else {
        return false;
    };
    // SAFETY: `hdr` is verified live above.
    let len = unsafe { (*hdr).len as usize };
    let Some(needed) = len.checked_mul(kind.elem_size()) else {
        return false;
    };
    if src_bytes.len() < needed {
        return false;
    }
    let Ok(ta) = JsTypedArray::from_object(js_obj.clone()) else {
        return false;
    };
    let (Ok(cur_len), Ok(byte_off), Ok(byte_len), Ok(buf_val)) =
        (ta.length(context), ta.byte_offset(context), ta.byte_length(context), ta.buffer(context))
    else {
        return false;
    };
    if cur_len != len || byte_len != needed {
        return false;
    }
    let Some(buf_obj) = buf_val.as_object() else {
        return false;
    };
    let Ok(ab) = JsArrayBuffer::from_object(buf_obj.clone()) else {
        return false;
    };
    let Some(mut dst_data) = ab.data_mut() else {
        return false;
    };
    let Some(dst_slice) =
        byte_off.checked_add(needed).and_then(|end| dst_data.get_mut(byte_off..end))
    else {
        return false;
    };
    dst_slice.copy_from_slice(&src_bytes[..needed]);
    true
}

fn apply_copy_backs(copy_backs: &[CopyBackKind], context: &mut Context) {
    let _gc_pin = crate::value::GcPinGuard::enter();
    let mut deferred = Vec::new();
    for cb in copy_backs {
        if let CopyBackKind::TypedArray { js_obj, jit_hdr_addr, kind } = cb {
            if try_fast_copy_back_typed_array(js_obj, *jit_hdr_addr, *kind, context) {
                continue;
            }
        }
        if let Some(vals) = snapshot_copy_back_values(cb, context) {
            deferred.push((cb, vals));
        }
    }
    for (cb, values) in deferred {
        match cb {
            CopyBackKind::JsArray { js_obj, .. } => {
                if !array_proto_is_clean(context)
                    || !js_obj.is_extensible(context).unwrap_or(false)
                    || !js_array_is_dense_writable_with_min_len(js_obj, values.len())
                {
                    if crate::is_debug_deopt_enabled() {
                        eprintln!(
                            "cit-js: apply_copy_backs skipped mutated/non-dense JsArray target"
                        );
                    }
                    continue;
                }
                for (i, js_elem) in values.into_iter().enumerate() {
                    if !js_array_is_dense_writable_with_min_len(js_obj, i + 1) {
                        if crate::is_debug_deopt_enabled() {
                            eprintln!(
                                "cit-js: apply_copy_backs aborted mid-write on shrunk/mutated JsArray at index {i}"
                            );
                        }
                        break;
                    }
                    if let Err(err) = js_obj.set(i as u32, js_elem, false, context) {
                        if crate::is_debug_deopt_enabled() {
                            eprintln!("cit-js: apply_copy_backs JsArray.set({i}) failed: {err}");
                        }
                        break;
                    }
                }
            }
            CopyBackKind::TypedArray { js_obj, .. } => {
                let current_len = JsTypedArray::from_object(js_obj.clone())
                    .ok()
                    .and_then(|ta| ta.length(context).ok());
                if current_len != Some(values.len()) {
                    if crate::is_debug_deopt_enabled() {
                        eprintln!("cit-js: apply_copy_backs skipped detached/resized TypedArray");
                    }
                    continue;
                }
                for (i, v) in values.into_iter().enumerate() {
                    if let Err(err) = js_obj.set(i as u32, v, false, context) {
                        if crate::is_debug_deopt_enabled() {
                            eprintln!("cit-js: apply_copy_backs TypedArray.set({i}) failed: {err}");
                        }
                        break;
                    }
                }
            }
        }
    }
}

/// Verifies without executing JS getters that every sibling dependency on `globalThis`
/// remains an own data property referencing its captured object identity.
fn siblings_intact(sibling_guards: &[(JsString, JsObject)], context: &Context) -> bool {
    if sibling_guards.is_empty() {
        return true;
    }
    let global = context.global_object();
    let borrowed = global.borrow();
    let props = borrowed.properties();
    for (dep_name, expected_obj) in sibling_guards {
        let key = PropertyKey::from(dep_name.clone());
        let Some(desc) = props.get(&key) else {
            return false;
        };
        if !desc.is_data_descriptor() {
            return false;
        }
        let Some(cur_obj) = desc.value().and_then(JsValue::as_object) else {
            return false;
        };
        if !JsObject::equals(&cur_obj, expected_obj) {
            return false;
        }
    }
    true
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
fn try_invoke_native_fn(
    slot: &JitFnSlot,
    requested_tier: JitTier,
    args: &[JsValue],
    context: &mut Context,
) -> Option<(JsValue, JitTier)> {
    let inspected = inspect_call_arguments(args, &slot.plan, context)?;
    let chain = crate::jit::tiering::tier_chain(requested_tier);
    if chain.is_empty() {
        return None;
    }

    for &tier in chain {
        if let Some(code) = slot.get_or_compile_spec(inspected.specs_slice(), tier) {
            if let Some(js_val) = borrow::invoke_compiled_with_zero_copy(&code, &inspected, context)
            {
                slot.consecutive_deopts.store(0, Ordering::Relaxed);
                return Some((js_val, tier));
            }
            let streak = slot.consecutive_deopts.fetch_add(1, Ordering::Relaxed) + 1;
            if streak >= DEOPT_BLOCKLIST_THRESHOLD {
                slot.blocklisted.store(true, Ordering::Relaxed);
            }
            return None;
        }
    }

    None
}

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
)))]
fn try_invoke_native_fn(
    _slot: &JitFnSlot,
    _requested_tier: JitTier,
    _args: &[JsValue],
    _context: &mut Context,
) -> Option<(JsValue, JitTier)> {
    None
}

fn attach_wrapper_prototype_and_global(
    context: &mut Context,
    orig_fn: &JsObject,
    wrapper_obj: &JsObject,
    fn_name: &str,
) {
    if let Ok(proto_val) = orig_fn.get(js_string!("prototype"), context) {
        if let Some(proto_obj) = proto_val.as_object() {
            if let Err(err) = proto_obj.define_property_or_throw(
                js_string!("constructor"),
                PropertyDescriptor::builder()
                    .value(wrapper_obj.clone())
                    .writable(true)
                    .enumerable(false)
                    .configurable(true)
                    .build(),
                context,
            ) {
                if crate::is_debug_deopt_enabled() {
                    eprintln!(
                        "cit-js: define wrapper prototype.constructor failed for {fn_name}: {err}"
                    );
                }
            }
            if let Err(err) = wrapper_obj.define_property_or_throw(
                js_string!("prototype"),
                PropertyDescriptor::builder()
                    .value(proto_obj)
                    .writable(true)
                    .enumerable(false)
                    .configurable(false)
                    .build(),
                context,
            ) {
                if crate::is_debug_deopt_enabled() {
                    eprintln!("cit-js: define wrapper.prototype failed for {fn_name}: {err}");
                }
            }
        }
    }

    let global = context.global_object();
    if let Err(err) =
        global.set(JsString::from(fn_name), JsValue::from(wrapper_obj.clone()), false, context)
    {
        if crate::is_debug_deopt_enabled() {
            eprintln!("cit-js: install global wrapper failed for {fn_name}: {err}");
        }
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
struct MonomorphicSpecCache {
    specs: [FnEntryParamSpec; MAX_JIT_CALL_ARGS],
    spec_len: usize,
    requested_tier: JitTier,
    actual_tier: JitTier,
    code: Arc<CachedCode>,
}

/// Cached per-function dispatch handle allowing [`super::BoaJitEngine::call_global`] to bypass
/// Boa's VM `CallFrame`, `JsString` key allocation, and `run_jobs()` when `globalThis[name]` still
/// points to our installed JIT wrapper and executes natively.
pub(super) struct DirectGlobalEntry {
    key: JsString,
    wrapper_obj: JsObject,
    orig_obj: JsObject,
    sibling_guards: Vec<(JsString, JsObject)>,
    global_guards: PureGlobalsSnapshot,
    slot: Arc<JitFnSlot>,
    verified_epoch: u64,
    verified_ta_len_epoch: u64,
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    mono_cache: Option<MonomorphicSpecCache>,
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
fn try_invoke_native_fn_cached(
    slot: &JitFnSlot,
    requested_tier: JitTier,
    args: &[JsValue],
    context: &mut Context,
    mono_cache: &mut Option<MonomorphicSpecCache>,
) -> Option<(JsValue, JitTier)> {
    let inspected = inspect_call_arguments(args, &slot.plan, context)?;
    let specs = inspected.specs_slice();
    if let Some(hit) = mono_cache.as_ref() {
        if hit.requested_tier == requested_tier
            && hit.spec_len == specs.len()
            && hit.specs[..hit.spec_len] == *specs
        {
            if let Some(js_val) =
                borrow::invoke_compiled_with_zero_copy(&hit.code, &inspected, context)
            {
                slot.consecutive_deopts.store(0, Ordering::Relaxed);
                return Some((js_val, hit.actual_tier));
            }
            let streak = slot.consecutive_deopts.fetch_add(1, Ordering::Relaxed) + 1;
            if streak >= DEOPT_BLOCKLIST_THRESHOLD {
                slot.blocklisted.store(true, Ordering::Relaxed);
            }
            return None;
        }
    }
    let chain = crate::jit::tiering::tier_chain(requested_tier);
    for &tier in chain {
        if let Some(code) = slot.get_or_compile_spec(specs, tier) {
            *mono_cache = Some(MonomorphicSpecCache {
                specs: inspected.specs,
                spec_len: inspected.spec_len,
                requested_tier,
                actual_tier: tier,
                code: Arc::clone(&code),
            });
            if let Some(js_val) = borrow::invoke_compiled_with_zero_copy(&code, &inspected, context)
            {
                slot.consecutive_deopts.store(0, Ordering::Relaxed);
                return Some((js_val, tier));
            }
            let streak = slot.consecutive_deopts.fetch_add(1, Ordering::Relaxed) + 1;
            if streak >= DEOPT_BLOCKLIST_THRESHOLD {
                slot.blocklisted.store(true, Ordering::Relaxed);
            }
            return None;
        }
    }
    None
}

fn invoke_jit_or_orig(
    orig: &JsObject,
    sib_guards: &[(JsString, JsObject)],
    global_guards: &PureGlobalsSnapshot,
    slot_ref: &JitFnSlot,
    args: &[JsValue],
    ctx: &mut Context,
) -> (JsResult<JsValue>, bool) {
    let call_num = slot_ref.calls.fetch_add(1, Ordering::Relaxed) + 1;
    let has_object_arg = args.iter().any(JsValue::is_object);
    if slot_ref.blocklisted.load(Ordering::Relaxed)
        || !siblings_intact(sib_guards, ctx)
        || !pure_globals_intact(global_guards, has_object_arg, ctx)
    {
        slot_ref.record_fallback();
        return (orig.call(&JsValue::undefined(), args, ctx), false);
    }

    let target_tier = target_tier_for_call(slot_ref, call_num);
    if target_tier == JitTier::Tier0Interpreter {
        slot_ref.record_fallback();
        return (orig.call(&JsValue::undefined(), args, ctx), false);
    }

    if let Some((js_res, actual_tier)) = try_invoke_native_fn(slot_ref, target_tier, args, ctx) {
        record_native_tier_hit(slot_ref, actual_tier);
        return (Ok(js_res), true);
    }

    slot_ref.record_fallback();
    (orig.call(&JsValue::undefined(), args, ctx), false)
}

#[inline]
fn target_tier_for_call(slot_ref: &JitFnSlot, call_num: u64) -> JitTier {
    if call_num >= slot_ref.tier2_threshold as u64 {
        JitTier::Tier2Optimized
    } else if call_num >= slot_ref.tier1_threshold as u64 {
        JitTier::Tier1Baseline
    } else {
        JitTier::Tier0Interpreter
    }
}

#[inline]
fn record_native_tier_hit(slot_ref: &JitFnSlot, actual_tier: JitTier) {
    slot_ref.shared.per_fn_native_calls.fetch_add(1, Ordering::Relaxed);
    if actual_tier == JitTier::Tier2Optimized {
        slot_ref.tier2_calls.fetch_add(1, Ordering::Relaxed);
        slot_ref.shared.per_fn_tier2_calls.fetch_add(1, Ordering::Relaxed);
    } else {
        slot_ref.tier1_calls.fetch_add(1, Ordering::Relaxed);
        slot_ref.shared.per_fn_tier1_calls.fetch_add(1, Ordering::Relaxed);
    }
}

impl DirectGlobalEntry {
    /// Attempts a getter-free identity check on `globalThis[self.key]` (cached across back-to-back
    /// native calls within the same `context_epoch`) and, if intact, invokes the JIT slot directly
    /// without allocating a Boa VM `CallFrame` or re-scanning `UniqueShape` prototype tables.
    pub(super) fn try_call_fast(
        &mut self,
        context_epoch: u64,
        args: &[JsValue],
        ctx: &mut Context,
    ) -> Option<(JsResult<JsValue>, bool)> {
        let has_object_arg = args.iter().any(JsValue::is_object);
        let epoch_valid = context_epoch != 0
            && self.verified_epoch == context_epoch
            && (!has_object_arg || self.verified_ta_len_epoch == context_epoch);
        if !epoch_valid {
            let intact = {
                let global = ctx.global_object();
                let borrowed = global.borrow();
                let desc = borrowed.properties().get(&PropertyKey::from(self.key.clone()))?;
                if !desc.is_data_descriptor() {
                    return None;
                }
                let cur_obj = desc.value()?.as_object()?;
                JsObject::equals(&cur_obj, &self.wrapper_obj)
            };
            if !intact {
                return None;
            }
            if !siblings_intact(&self.sibling_guards, ctx)
                || !pure_globals_intact(&self.global_guards, has_object_arg, ctx)
            {
                self.slot.calls.fetch_add(1, Ordering::Relaxed);
                self.slot.record_fallback();
                return Some((self.orig_obj.call(&JsValue::undefined(), args, ctx), false));
            }
            self.verified_epoch = context_epoch;
            if has_object_arg {
                self.verified_ta_len_epoch = context_epoch;
            }
        }
        let call_num = self.slot.calls.fetch_add(1, Ordering::Relaxed) + 1;
        if self.slot.blocklisted.load(Ordering::Relaxed) {
            self.slot.record_fallback();
            return Some((self.orig_obj.call(&JsValue::undefined(), args, ctx), false));
        }
        let target_tier = target_tier_for_call(&self.slot, call_num);
        if target_tier == JitTier::Tier0Interpreter {
            self.slot.record_fallback();
            return Some((self.orig_obj.call(&JsValue::undefined(), args, ctx), false));
        }
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_family = "wasm"
        ))]
        let native_res =
            try_invoke_native_fn_cached(&self.slot, target_tier, args, ctx, &mut self.mono_cache);
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_family = "wasm"
        )))]
        let native_res = try_invoke_native_fn(&self.slot, target_tier, args, ctx);
        if let Some((js_res, actual_tier)) = native_res {
            record_native_tier_hit(&self.slot, actual_tier);
            return Some((Ok(js_res), true));
        }
        self.slot.record_fallback();
        Some((self.orig_obj.call(&JsValue::undefined(), args, ctx), false))
    }
}

/// Installs a GC-traced JIT-accelerating `NativeFunction` wrapper onto `globalThis[plan.name]`,
/// preserving `.name`, `.length`, `.prototype`, and `new fn(...)` constructor delegation.
pub(super) fn install_jit_wrapper(
    context: &mut Context,
    orig_fn: JsObject,
    sibling_guards: Vec<(String, JsObject)>,
    pure_global_guards: PureGlobalsSnapshot,
    slot: Arc<JitFnSlot>,
) -> JsResult<(JsObject, DirectGlobalEntry)> {
    let fn_name = slot.plan.name.clone();
    let js_len = slot.plan.js_length;
    let prekeyed_siblings: Vec<(JsString, JsObject)> = sibling_guards
        .into_iter()
        .map(|(name, obj)| (JsString::from(name.as_str()), obj))
        .collect();
    let captures = (
        orig_fn.clone(),
        prekeyed_siblings.clone(),
        pure_global_guards.clone(),
        PlainSlotHandle(Arc::clone(&slot)),
    );

    let native_fn = NativeFunction::from_copy_closure_with_captures(
        |this_or_new_target, args, (orig, sib_guards, global_guards, slot_handle), ctx| {
            let slot_ref = &slot_handle.0;
            if !this_or_new_target.is_undefined() {
                slot_ref.record_fallback();
                return orig
                    .construct(args, this_or_new_target.as_object().as_ref(), ctx)
                    .map(JsValue::from);
            }
            invoke_jit_or_orig(orig, sib_guards, global_guards, slot_ref, args, ctx).0
        },
        captures,
    );

    let realm = context.realm().clone();
    let wrapper_fn = FunctionObjectBuilder::new(&realm, native_fn)
        .name(JsString::from(fn_name.as_str()))
        .length(js_len)
        .constructor(true)
        .build();
    let wrapper_obj: JsObject = wrapper_fn.into();
    attach_wrapper_prototype_and_global(context, &orig_fn, &wrapper_obj, &fn_name);
    let direct = DirectGlobalEntry {
        key: JsString::from(fn_name.as_str()),
        wrapper_obj: wrapper_obj.clone(),
        orig_obj: orig_fn,
        sibling_guards: prekeyed_siblings,
        global_guards: pure_global_guards,
        slot,
        verified_epoch: 0,
        verified_ta_len_epoch: 0,
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_family = "wasm"
        ))]
        mono_cache: None,
    };
    Ok((wrapper_obj, direct))
}
