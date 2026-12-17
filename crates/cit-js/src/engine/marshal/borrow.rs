//! Zero-copy `TypedArray` borrowing and reusable TLS transactional scratch execution for
//! [`super`] (`cit_js::engine::marshal::borrow`).
//!
//! Safety invariants upheld for both native JIT and Miri Stacked/Tree Borrows:
//! 1. All writes to stack-resident `stack_headers` and `TLS_TYPED_ARRAY_SCRATCH` buffers complete
//!    BEFORE deriving raw `ObjHeader*` / `slots` pointers passed into native JIT registers.
//! 2. All Boa `ArrayBuffer` borrow guards (`ro_guards`, `rw_guards`) stay alive across
//!    `invoke_raw_for_js` and are dropped BEFORE `finish_js_ctx_result` writes back or allocates JS.
//! 3. Direct in-place mutable `ab.data_mut()` borrows are ONLY used when `!code.may_allocate()`
//!    and `code.raw_stores_bailout_free()` (zero possibility of partial writes on bailout).

use std::cell::RefCell;

use boa_engine::object::builtins::JsArrayBuffer;
use boa_engine::{Context, JsObject, JsValue};

use super::{
    alloc_and_copy_typed_array, alloc_dense_js_array, apply_copy_backs, CopyBackKind,
    InspectedCallArgs, PreparedArg, TypedArrayCopySpec, MAX_FAST_ARRAY_ELEMS, MAX_JIT_CALL_ARGS,
};
use crate::jit::tiering::CachedCode;
use crate::value::ObjHeader;

/// Upper bound on retained thread-local scratch capacity per argument slot (`512 KiB`).
const MAX_RETAINED_TLS_SCRATCH_BYTES: usize = MAX_FAST_ARRAY_ELEMS * 8;

std::thread_local! {
    /// Reusable per-argument scratch byte buffers for transactional copy-on-success execution of
    /// mutated `TypedArray` parameters when a compiled unit is not statically proven bailout-free.
    static TLS_TYPED_ARRAY_SCRATCH: RefCell<[Vec<u8>; MAX_JIT_CALL_ARGS]> = const {
        RefCell::new([Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()])
    };
}

struct ScratchCopyBack {
    arg_idx: usize,
    byte_off: usize,
    byte_len: usize,
}

#[derive(Clone, Copy)]
enum HeaderBindKind {
    None,
    DirectBorrow { slots_addr: u64, shape_id: u32, len: u32, byte_len: u32 },
    TlsScratch { shape_id: u32, len: u32, byte_len: u32 },
}

struct BorrowPlan {
    ab_holders: [Option<JsArrayBuffer>; MAX_JIT_CALL_ARGS],
    alias_of: [Option<usize>; MAX_JIT_CALL_ARGS],
    needs_tls_scratch: bool,
}

fn plan_zero_copy_borrows(
    inspected: &InspectedCallArgs,
    allow_zero_copy: bool,
    allow_inplace_mut: bool,
) -> BorrowPlan {
    let mut ab_holders: [Option<JsArrayBuffer>; MAX_JIT_CALL_ARGS] =
        [None, None, None, None, None, None];
    let mut alias_of: [Option<usize>; MAX_JIT_CALL_ARGS] = [None; MAX_JIT_CALL_ARGS];
    let mut seen_ro_objs: [Option<(&JsObject, usize)>; MAX_JIT_CALL_ARGS] =
        [None; MAX_JIT_CALL_ARGS];
    let mut seen_ro_len = 0usize;
    let mut needs_tls_scratch = false;

    for (idx, prep) in inspected.prepared_iter() {
        let (js_obj, may_mutate) = match prep {
            PreparedArg::DenseArray { js_obj, may_mutate, .. }
            | PreparedArg::TypedArray { js_obj, may_mutate, .. } => (js_obj, *may_mutate),
        };
        if !may_mutate {
            if let Some((_, prev_idx)) = seen_ro_objs[..seen_ro_len]
                .iter()
                .flatten()
                .find(|(prev, _)| JsObject::equals(prev, js_obj))
            {
                alias_of[*idx] = Some(*prev_idx);
                continue;
            }
            seen_ro_objs[seen_ro_len] = Some((js_obj, *idx));
            seen_ro_len += 1;
        }
        if let PreparedArg::TypedArray {
            array_buffer: Some(ab),
            kind,
            len,
            byte_len,
            may_mutate,
            ..
        } = prep
        {
            if allow_zero_copy && len.checked_mul(kind.elem_size()) == Some(*byte_len) {
                ab_holders[*idx] = Some(ab.clone());
                if *may_mutate && !allow_inplace_mut {
                    needs_tls_scratch = true;
                }
            }
        }
    }
    BorrowPlan { ab_holders, alias_of, needs_tls_scratch }
}

struct BorrowGuards<'b> {
    ro: [Option<boa_engine::gc::GcRef<'b, [u8]>>; MAX_JIT_CALL_ARGS],
    ro_len: usize,
    rw: [Option<boa_engine::gc::GcRefMut<'b, [u8]>>; MAX_JIT_CALL_ARGS],
    rw_len: usize,
    scratch_copybacks: [Option<ScratchCopyBack>; MAX_JIT_CALL_ARGS],
    scratch_len: usize,
}

impl<'b> BorrowGuards<'b> {
    fn new() -> Self {
        Self {
            ro: [const { None }; MAX_JIT_CALL_ARGS],
            ro_len: 0,
            rw: [const { None }; MAX_JIT_CALL_ARGS],
            rw_len: 0,
            scratch_copybacks: [const { None }; MAX_JIT_CALL_ARGS],
            scratch_len: 0,
        }
    }

    #[inline]
    fn push_ro(&mut self, guard: boa_engine::gc::GcRef<'b, [u8]>) {
        self.ro[self.ro_len] = Some(guard);
        self.ro_len += 1;
    }

    #[inline]
    fn push_rw(&mut self, guard: boa_engine::gc::GcRefMut<'b, [u8]>) {
        self.rw[self.rw_len] = Some(guard);
        self.rw_len += 1;
    }

    #[inline]
    fn push_scratch(&mut self, scb: ScratchCopyBack) {
        self.scratch_copybacks[self.scratch_len] = Some(scb);
        self.scratch_len += 1;
    }
}

fn try_bind_typed_array_borrow<'a, 'b>(
    idx: usize,
    spec: &TypedArrayCopySpec<'a>,
    ab: &'b JsArrayBuffer,
    allow_inplace_mut: bool,
    tls_guard: &mut Option<std::cell::RefMut<'_, [Vec<u8>; MAX_JIT_CALL_ARGS]>>,
    guards: &mut BorrowGuards<'b>,
) -> Option<HeaderBindKind> {
    let elem_align = spec.kind.elem_size();
    if !spec.may_mutate {
        let data = ab.data()?;
        let slice =
            spec.byte_off.checked_add(spec.byte_len).and_then(|e| data.get(spec.byte_off..e))?;
        if spec.len == 0 || (slice.as_ptr() as usize).is_multiple_of(elem_align) {
            let bind = HeaderBindKind::DirectBorrow {
                slots_addr: slice.as_ptr().expose_provenance() as u64,
                shape_id: spec.kind.shape_id(),
                len: spec.len as u32,
                byte_len: spec.byte_len as u32,
            };
            guards.push_ro(data);
            return Some(bind);
        }
        return None;
    }
    if allow_inplace_mut {
        let mut data = ab.data_mut()?;
        let slice = spec
            .byte_off
            .checked_add(spec.byte_len)
            .and_then(|e| data.get_mut(spec.byte_off..e))?;
        if spec.len == 0 || (slice.as_mut_ptr() as usize).is_multiple_of(elem_align) {
            let bind = HeaderBindKind::DirectBorrow {
                slots_addr: slice.as_mut_ptr().expose_provenance() as u64,
                shape_id: spec.kind.shape_id(),
                len: spec.len as u32,
                byte_len: spec.byte_len as u32,
            };
            guards.push_rw(data);
            return Some(bind);
        }
        return None;
    }
    let scratch_arr = tls_guard.as_mut()?;
    let data = ab.data()?;
    let slice =
        spec.byte_off.checked_add(spec.byte_len).and_then(|e| data.get(spec.byte_off..e))?;
    let buf = &mut scratch_arr[idx];
    buf.clear();
    buf.extend_from_slice(slice);
    if spec.len == 0 || (buf.as_mut_ptr() as usize).is_multiple_of(elem_align) {
        guards.push_scratch(ScratchCopyBack {
            arg_idx: idx,
            byte_off: spec.byte_off,
            byte_len: spec.byte_len,
        });
        return Some(HeaderBindKind::TlsScratch {
            shape_id: spec.kind.shape_id(),
            len: spec.len as u32,
            byte_len: spec.byte_len as u32,
        });
    }
    None
}

struct PreparedCallState<'a> {
    raw_regs: [u64; MAX_JIT_CALL_ARGS],
    header_binds: [HeaderBindKind; MAX_JIT_CALL_ARGS],
    borrowed_objs: [Option<&'a JsObject>; MAX_JIT_CALL_ARGS],
    borrowed_identities: [Option<(u64, &'a JsObject)>; MAX_JIT_CALL_ARGS],
    borrowed_identities_len: usize,
    copy_backs: Vec<CopyBackKind>,
    has_heap_allocs: bool,
}

impl<'a> PreparedCallState<'a> {
    #[inline]
    fn push_identity(&mut self, addr: u64, obj: &'a JsObject) {
        self.borrowed_identities[self.borrowed_identities_len] = Some((addr, obj));
        self.borrowed_identities_len += 1;
    }
}

fn bind_prepared_args<'a, 'b>(
    inspected: &'a InspectedCallArgs,
    plan: &'b BorrowPlan,
    allow_inplace_mut: bool,
    tls_guard: &mut Option<std::cell::RefMut<'_, [Vec<u8>; MAX_JIT_CALL_ARGS]>>,
    guards: &mut BorrowGuards<'b>,
    context: &mut Context,
) -> Option<PreparedCallState<'a>> {
    let mut state = PreparedCallState {
        raw_regs: inspected.raw_regs,
        header_binds: [HeaderBindKind::None; MAX_JIT_CALL_ARGS],
        borrowed_objs: [None; MAX_JIT_CALL_ARGS],
        borrowed_identities: [None; MAX_JIT_CALL_ARGS],
        borrowed_identities_len: 0,
        copy_backs: Vec::new(),
        has_heap_allocs: false,
    };
    for (idx, prep) in inspected.prepared_iter() {
        if plan.alias_of[*idx].is_some() {
            continue;
        }
        match prep {
            PreparedArg::DenseArray { js_obj, elem_ty, may_mutate } => {
                let Some((ptr, cb)) = alloc_dense_js_array(js_obj, *elem_ty, *may_mutate) else {
                    if state.has_heap_allocs {
                        // SAFETY: Reclaims earlier temporary JIT objects on failed marshal.
                        unsafe { crate::value::collect(&[]) };
                    }
                    return None;
                };
                state.has_heap_allocs = true;
                state.raw_regs[*idx] = ptr;
                state.push_identity(ptr, js_obj);
                if let Some(copy_back) = cb {
                    state.copy_backs.push(copy_back);
                }
            }
            PreparedArg::TypedArray {
                js_obj,
                backing_buf,
                kind,
                len,
                byte_off,
                byte_len,
                may_mutate,
                ..
            } => {
                let spec = TypedArrayCopySpec {
                    js_obj,
                    backing_buf,
                    kind: *kind,
                    len: *len,
                    byte_off: *byte_off,
                    byte_len: *byte_len,
                    may_mutate: *may_mutate,
                };
                let bound = plan.ab_holders[*idx].as_ref().and_then(|ab| {
                    try_bind_typed_array_borrow(
                        *idx,
                        &spec,
                        ab,
                        allow_inplace_mut,
                        tls_guard,
                        guards,
                    )
                });
                if let Some(bind) = bound {
                    state.header_binds[*idx] = bind;
                    state.borrowed_objs[*idx] = Some(js_obj);
                } else {
                    let Some((ptr, cb)) = alloc_and_copy_typed_array(&spec, context) else {
                        if state.has_heap_allocs {
                            // SAFETY: Reclaims temporary JIT objects on failed marshal.
                            unsafe { crate::value::collect(&[]) };
                        }
                        return None;
                    };
                    state.has_heap_allocs = true;
                    state.raw_regs[*idx] = ptr;
                    state.push_identity(ptr, js_obj);
                    if let Some(copy_back) = cb {
                        state.copy_backs.push(copy_back);
                    }
                }
            }
        }
    }
    Some(state)
}

fn populate_stack_headers(
    state: &mut PreparedCallState<'_>,
    alias_of: &[Option<usize>; MAX_JIT_CALL_ARGS],
    tls_guard: &mut Option<std::cell::RefMut<'_, [Vec<u8>; MAX_JIT_CALL_ARGS]>>,
    stack_headers: &mut [ObjHeader; MAX_JIT_CALL_ARGS],
) {
    if let Some(ref mut scratch_arr) = tls_guard {
        for (idx, buf) in scratch_arr.iter_mut().enumerate() {
            if let HeaderBindKind::TlsScratch { shape_id, len, byte_len } = state.header_binds[idx]
            {
                stack_headers[idx] = ObjHeader {
                    shape_id,
                    gc_mark: 0,
                    len,
                    cap: byte_len,
                    slots: buf.as_mut_ptr().expose_provenance() as u64,
                };
            }
        }
    }
    for idx in 0..MAX_JIT_CALL_ARGS {
        if let HeaderBindKind::DirectBorrow { slots_addr, shape_id, len, byte_len } =
            state.header_binds[idx]
        {
            stack_headers[idx] =
                ObjHeader { shape_id, gc_mark: 0, len, cap: byte_len, slots: slots_addr };
        }
    }
    let headers_base = stack_headers.as_ptr();
    for idx in 0..MAX_JIT_CALL_ARGS {
        if !matches!(state.header_binds[idx], HeaderBindKind::None) {
            // SAFETY: `idx < MAX_JIT_CALL_ARGS == stack_headers.len()`, and `stack_headers`
            // is never mutated again after Phase 2.
            let hdr_addr = unsafe { headers_base.add(idx) }.expose_provenance() as u64;
            state.raw_regs[idx] = hdr_addr;
            if let Some(obj) = state.borrowed_objs[idx] {
                state.push_identity(hdr_addr, obj);
            }
        }
    }
    for (idx, prev_opt) in alias_of.iter().enumerate() {
        if let Some(prev_idx) = *prev_opt {
            state.raw_regs[idx] = state.raw_regs[prev_idx];
        }
    }
}

pub(super) fn invoke_compiled_with_zero_copy(
    code: &CachedCode,
    inspected: &InspectedCallArgs,
    context: &mut Context,
) -> Option<JsValue> {
    if inspected.prepared_len == 0 {
        let ret = code.invoke_raw_for_js(&inspected.raw_regs);
        return code.finish_js_ctx_result(ret, false, &[], context, |_| {});
    }
    let allow_zero_copy = cfg!(target_endian = "little") && !code.may_allocate();
    let allow_inplace_mut = allow_zero_copy && code.raw_stores_bailout_free();
    let plan = plan_zero_copy_borrows(inspected, allow_zero_copy, allow_inplace_mut);

    let mut stack_headers: [ObjHeader; MAX_JIT_CALL_ARGS] =
        core::array::from_fn(|_| ObjHeader { shape_id: 0, gc_mark: 0, len: 0, cap: 0, slots: 0 });

    TLS_TYPED_ARRAY_SCRATCH.with(|tls_cell| {
        let mut tls_guard =
            if plan.needs_tls_scratch { tls_cell.try_borrow_mut().ok() } else { None };
        let _gc_pin = crate::value::GcPinGuard::enter();
        let (raw_ret, state, scratch_copybacks, scratch_len) = {
            let mut guards = BorrowGuards::new();
            let mut state = bind_prepared_args(
                inspected,
                &plan,
                allow_inplace_mut,
                &mut tls_guard,
                &mut guards,
                context,
            )?;
            populate_stack_headers(&mut state, &plan.alias_of, &mut tls_guard, &mut stack_headers);
            let ret = code.invoke_raw_for_js_pinned(&state.raw_regs);
            let scratch_copybacks = guards.scratch_copybacks;
            let scratch_len = guards.scratch_len;
            drop(guards.ro);
            drop(guards.rw);
            (ret, state, scratch_copybacks, scratch_len)
        };

        code.finish_js_ctx_result(
            raw_ret,
            state.has_heap_allocs,
            &state.borrowed_identities[..state.borrowed_identities_len],
            context,
            |ctx| {
                if let Some(ref mut scratch_arr) = tls_guard {
                    commit_tls_scratch_copybacks(
                        scratch_arr,
                        &plan.ab_holders,
                        &scratch_copybacks[..scratch_len],
                    );
                }
                if !state.copy_backs.is_empty() {
                    apply_copy_backs(&state.copy_backs, ctx);
                }
            },
        )
    })
}

fn commit_tls_scratch_copybacks(
    scratch_arr: &mut [Vec<u8>; MAX_JIT_CALL_ARGS],
    ab_holders: &[Option<JsArrayBuffer>; MAX_JIT_CALL_ARGS],
    scratch_copybacks: &[Option<ScratchCopyBack>],
) {
    for scb in scratch_copybacks.iter().flatten() {
        if let Some(ref ab) = ab_holders[scb.arg_idx] {
            if let Some(mut dst_data) = ab.data_mut() {
                if let Some(dst_slice) = scb
                    .byte_off
                    .checked_add(scb.byte_len)
                    .and_then(|end| dst_data.get_mut(scb.byte_off..end))
                {
                    let src = &scratch_arr[scb.arg_idx];
                    if src.len() >= scb.byte_len {
                        dst_slice.copy_from_slice(&src[..scb.byte_len]);
                    }
                }
            }
        }
    }
    for buf in scratch_arr.iter_mut() {
        if buf.capacity() > MAX_RETAINED_TLS_SCRATCH_BYTES {
            buf.clear();
            buf.shrink_to_fit();
        }
    }
}
