//! `cit.*` / `luafl.*` / `boajit.*` byte, checksum, bitstream, state, and pattern-sampling dispatchers.

use super::super::runtime::{append_dyn_val_bytes, coerce_to_int, format_dyn_val_bytes};
use super::super::runtime_builtins::{next_splitmix_u64, GeneralBuiltin};
use super::super::{
    decode_tag, is_truthy, make_tagged, GeneralHostArena, DYN_NIL, KIND_STR, MAX_ARENA_ITEMS,
};
use crate::jit::mutator_jit::lua_module_loader::{
    lua_bit_patch_slice, lua_bit_read, lua_pack_leb128_into, lua_u64_leb128,
};
use crate::jit::mutator_jit::lua_pattern::{
    lua_find_balanced, lua_find_top_level, MAX_PATTERN_CAPS,
};
use crate::jit::mutator_jit::JitMutatorContext;

fn eval_luafl_checksum(arena: &mut GeneralHostArena, a0: u64, args: &[u64], is_adler: bool) -> u64 {
    let start = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(1);
    let end_opt = args.get(2).and_then(|&v| coerce_to_int(arena, v));
    let hash_fn = if is_adler {
        crate::jit::mutator_jit::host_helpers::jit_host_adler32_range
    } else {
        crate::jit::mutator_jit::host_helpers::jit_host_crc32_range
    };
    let val = if let Some(s) = arena.get_bytes(a0) {
        hash_fn(s.as_ptr(), s.len(), start, end_opt.unwrap_or(s.len() as i64))
    } else {
        let s = format_dyn_val_bytes(arena, a0);
        hash_fn(s.as_ptr(), s.len(), start, end_opt.unwrap_or(s.len() as i64))
    };
    arena.alloc_int(val)
}

pub(super) fn dispatch_luafl_builtin(
    ctx: &mut JitMutatorContext,
    host: &mut crate::jit::mutator_jit::HostBufferContext<'_>,
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    if builtin_id >= GeneralBuiltin::LuaflPackLeb128 as u64 {
        return dispatch_luafl_advanced_builtin(ctx, host, arena, builtin_id, args);
    }
    let a0 = args.first().copied().unwrap_or(DYN_NIL);
    match builtin_id {
        x if x == GeneralBuiltin::LuaflRandBelow as u64 => {
            let bound = coerce_to_int(arena, a0).unwrap_or(0);
            if bound <= 1 {
                return super::super::encode_inline_int(0);
            }
            let r = (next_splitmix_u64(&mut ctx.seed) % (bound as u64)) as i64;
            arena.alloc_int(r)
        }
        x if x == GeneralBuiltin::LuaflRandBytes as u64 => {
            let len =
                coerce_to_int(arena, a0).unwrap_or(0).clamp(0, MAX_ARENA_ITEMS as i64) as usize;
            if len == 0 {
                return make_tagged(KIND_STR, 0);
            }
            arena.alloc_str_with(|out| {
                out.resize(len, 0);
                for chunk in out.chunks_mut(8) {
                    let bytes = next_splitmix_u64(&mut ctx.seed).to_le_bytes();
                    let n = chunk.len().min(8);
                    chunk[..n].copy_from_slice(&bytes[..n]);
                }
            })
        }
        x if x == GeneralBuiltin::LuaflDonorSlice as u64 => {
            eval_luafl_donor_slice(ctx, host, arena, a0)
        }
        x if x == GeneralBuiltin::LuaflDonor as u64 => {
            let max_opt = if args.is_empty() || a0 == DYN_NIL {
                None
            } else {
                Some(coerce_to_int(arena, a0).unwrap_or(0))
            };
            let donor = crate::jit::mutator_jit::lua_intrinsics::sample_donor_full(
                &mut ctx.seed,
                host.donors,
                max_opt,
            );
            if donor.is_empty() {
                make_tagged(KIND_STR, 0)
            } else {
                arena.alloc_bytes(donor)
            }
        }
        x if x == GeneralBuiltin::LuaflDonorCount as u64 => {
            arena.alloc_int(host.donors.len() as i64)
        }
        x if x == GeneralBuiltin::LuaflCrc32 as u64 => eval_luafl_checksum(arena, a0, args, false),
        x if x == GeneralBuiltin::LuaflAdler32 as u64 => eval_luafl_checksum(arena, a0, args, true),
        x if x == GeneralBuiltin::LuaflPatch as u64 => eval_luafl_patch(arena, a0, args),
        x if x == GeneralBuiltin::LuaflSplice as u64 => eval_luafl_splice(arena, a0, args),
        x if x == GeneralBuiltin::LuaflXorU8 as u64 => eval_luafl_xor_u8(arena, a0, args),
        x if (98..=101).contains(&x) => eval_luafl_unpack_int(arena, x, a0, args),
        x if (102..=105).contains(&x) => {
            let val = coerce_to_int(arena, a0).unwrap_or(0);
            match x {
                v if v == GeneralBuiltin::LuaflPackU16Be as u64 => {
                    arena.alloc_bytes(&(val as u16).to_be_bytes())
                }
                v if v == GeneralBuiltin::LuaflPackU16Le as u64 => {
                    arena.alloc_bytes(&(val as u16).to_le_bytes())
                }
                v if v == GeneralBuiltin::LuaflPackU32Be as u64 => {
                    arena.alloc_bytes(&(val as u32).to_be_bytes())
                }
                _ => arena.alloc_bytes(&(val as u32).to_le_bytes()),
            }
        }
        _ => DYN_NIL,
    }
}

fn eval_luafl_xor_u8(arena: &mut GeneralHostArena, a0: u64, args: &[u64]) -> u64 {
    let offset = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(1);
    let mask = (args.get(2).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0) & 0xFF) as u8;
    if let Some((KIND_STR, src_id)) = decode_tag(a0) {
        let new_idx = arena.strings_len;
        if !arena.oom_raised
            && (src_id as usize) < new_idx
            && new_idx < arena.strings.len()
            && new_idx < MAX_ARENA_ITEMS
        {
            arena.strings_len = new_idx + 1;
            {
                let (left, right) = arena.strings.split_at_mut(new_idx);
                let src = &left[src_id as usize];
                let out = &mut right[0];
                out.clear();
                out.extend_from_slice(src);
                if !out.is_empty() && offset >= 1 {
                    let idx = ((offset - 1) as usize) % out.len();
                    out[idx] ^= mask;
                }
            }
            return arena.finish_str_slot(new_idx as u32);
        }
    }
    let mut scratch = core::mem::take(&mut arena.fmt_scratch);
    scratch.clear();
    append_dyn_val_bytes(arena, a0, &mut scratch);
    if !scratch.is_empty() && offset >= 1 {
        let idx = ((offset - 1) as usize) % scratch.len();
        scratch[idx] ^= mask;
    }
    let res = arena.alloc_bytes(&scratch);
    arena.fmt_scratch = scratch;
    res
}

fn eval_luafl_donor_slice(
    ctx: &mut JitMutatorContext,
    host: &crate::jit::mutator_jit::HostBufferContext<'_>,
    arena: &mut GeneralHostArena,
    a0: u64,
) -> u64 {
    let cap = coerce_to_int(arena, a0).unwrap_or(0).max(0);
    let slice =
        crate::jit::mutator_jit::host_helpers::sample_donor_slice(&mut ctx.seed, host.donors, cap);
    if slice.is_empty() {
        make_tagged(KIND_STR, 0)
    } else {
        arena.alloc_bytes(slice)
    }
}

fn eval_luafl_patch(arena: &mut GeneralHostArena, a0: u64, args: &[u64]) -> u64 {
    let offset = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(1);
    let mut rep = core::mem::take(&mut arena.fmt_scratch);
    rep.clear();
    if let Some(&rv) = args.get(2) {
        append_dyn_val_bytes(arena, rv, &mut rep);
    }
    let dst_idx = if let Some((KIND_STR, src_id)) = decode_tag(a0) {
        let idx = arena.strings_len;
        if !arena.oom_raised
            && idx < arena.strings.len()
            && idx < MAX_ARENA_ITEMS
            && (src_id as usize) < idx
            && !(arena.direct_host_buf_view && arena.current_buf_str_id == Some(src_id))
        {
            arena.strings_len = idx + 1;
            let (left, right) = arena.strings.split_at_mut(idx);
            right[0].clear();
            right[0].extend_from_slice(&left[src_id as usize]);
            apply_patch_slice(&mut right[0], offset, &rep);
            idx as u32
        } else {
            let base = format_dyn_val_bytes(arena, a0);
            let (i, slot) = arena.alloc_empty_str_slot();
            slot.extend_from_slice(&base);
            apply_patch_slice(slot, offset, &rep);
            i
        }
    } else {
        let base = format_dyn_val_bytes(arena, a0);
        let (i, slot) = arena.alloc_empty_str_slot();
        slot.extend_from_slice(&base);
        apply_patch_slice(slot, offset, &rep);
        i
    };
    arena.fmt_scratch = rep;
    arena.finish_str_slot(dst_idx)
}

#[inline]
fn clamp_luafl_offset_0based(offset: i64, len: usize) -> usize {
    if offset <= 1 {
        0
    } else {
        usize::try_from(offset - 1).unwrap_or(usize::MAX).min(len)
    }
}

#[inline]
fn apply_patch_slice(dst: &mut Vec<u8>, offset: i64, rep: &[u8]) {
    let start = clamp_luafl_offset_0based(offset, dst.len());
    let end = start.saturating_add(rep.len()).min(MAX_ARENA_ITEMS);
    if end > dst.len() {
        dst.resize(end, 0);
    }
    let copy_len = end.saturating_sub(start).min(rep.len());
    if copy_len > 0 {
        dst[start..start + copy_len].copy_from_slice(&rep[..copy_len]);
    }
}

fn eval_luafl_splice(arena: &mut GeneralHostArena, a0: u64, args: &[u64]) -> u64 {
    let offset = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(1);
    let del_len = args.get(2).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0);
    let del_req = usize::try_from(del_len.max(0)).unwrap_or(usize::MAX);
    let mut rep = core::mem::take(&mut arena.fmt_scratch);
    rep.clear();
    if let Some(&rv) = args.get(3) {
        append_dyn_val_bytes(arena, rv, &mut rep);
    }
    if let Some((KIND_STR, src_id)) = decode_tag(a0) {
        let idx = arena.strings_len;
        if !arena.oom_raised
            && idx < arena.strings.len()
            && idx < MAX_ARENA_ITEMS
            && (src_id as usize) < idx
            && !(arena.direct_host_buf_view && arena.current_buf_str_id == Some(src_id))
        {
            arena.strings_len = idx + 1;
            {
                let (left, right) = arena.strings.split_at_mut(idx);
                let src = &left[src_id as usize];
                let start = clamp_luafl_offset_0based(offset, src.len());
                let del = del_req.min(src.len().saturating_sub(start));
                let out = &mut right[0];
                out.clear();
                out.extend_from_slice(&src[..start]);
                out.extend_from_slice(&rep);
                out.extend_from_slice(&src[start + del..]);
                out.truncate(MAX_ARENA_ITEMS);
            }
            arena.fmt_scratch = rep;
            return arena.finish_str_slot(idx as u32);
        }
    }
    let mut base = format_dyn_val_bytes(arena, a0);
    let start = clamp_luafl_offset_0based(offset, base.len());
    let del = del_req.min(base.len().saturating_sub(start));
    base.splice(start..start + del, rep.iter().copied());
    base.truncate(MAX_ARENA_ITEMS);
    arena.fmt_scratch = rep;
    arena.alloc_owned_bytes(base)
}

fn eval_luafl_unpack_int(arena: &mut GeneralHostArena, x: u64, a0: u64, args: &[u64]) -> u64 {
    let off = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(1);
    let Some(idx) = off.checked_sub(1).and_then(|v| usize::try_from(v).ok()) else {
        return DYN_NIL;
    };
    let width = match x {
        v if v == GeneralBuiltin::LuaflU16Be as u64 || v == GeneralBuiltin::LuaflU16Le as u64 => {
            2usize
        }
        v if v == GeneralBuiltin::LuaflU24Be as u64 || v == GeneralBuiltin::LuaflU24Le as u64 => {
            3usize
        }
        v if v == GeneralBuiltin::LuaflU64Be as u64 || v == GeneralBuiltin::LuaflU64Le as u64 => {
            8usize
        }
        _ => 4usize,
    };
    let Some(end) = idx.checked_add(width) else {
        return DYN_NIL;
    };
    let mut stack_bytes = [0u8; 8];
    if let Some(s) = arena.get_bytes(a0) {
        if end > s.len() {
            return DYN_NIL;
        }
        stack_bytes[..width].copy_from_slice(&s[idx..end]);
    } else {
        let s = format_dyn_val_bytes(arena, a0);
        if end > s.len() {
            return DYN_NIL;
        }
        stack_bytes[..width].copy_from_slice(&s[idx..end]);
    }
    let val: i64 = match x {
        v if v == GeneralBuiltin::LuaflU16Be as u64 => {
            i64::from(u16::from_be_bytes([stack_bytes[0], stack_bytes[1]]))
        }
        v if v == GeneralBuiltin::LuaflU16Le as u64 => {
            i64::from(u16::from_le_bytes([stack_bytes[0], stack_bytes[1]]))
        }
        v if v == GeneralBuiltin::LuaflU24Be as u64 => {
            (i64::from(stack_bytes[0]) << 16)
                | (i64::from(stack_bytes[1]) << 8)
                | i64::from(stack_bytes[2])
        }
        v if v == GeneralBuiltin::LuaflU24Le as u64 => {
            i64::from(stack_bytes[0])
                | (i64::from(stack_bytes[1]) << 8)
                | (i64::from(stack_bytes[2]) << 16)
        }
        v if v == GeneralBuiltin::LuaflU32Be as u64 => i64::from(u32::from_be_bytes([
            stack_bytes[0],
            stack_bytes[1],
            stack_bytes[2],
            stack_bytes[3],
        ])),
        v if v == GeneralBuiltin::LuaflU64Be as u64 => u64::from_be_bytes(stack_bytes) as i64,
        v if v == GeneralBuiltin::LuaflU64Le as u64 => u64::from_le_bytes(stack_bytes) as i64,
        _ => i64::from(u32::from_le_bytes([
            stack_bytes[0],
            stack_bytes[1],
            stack_bytes[2],
            stack_bytes[3],
        ])),
    };
    arena.alloc_int(val)
}

fn dispatch_luafl_advanced_builtin(
    ctx: &mut JitMutatorContext,
    host: &mut crate::jit::mutator_jit::HostBufferContext<'_>,
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    let a0 = args.first().copied().unwrap_or(DYN_NIL);
    match builtin_id {
        x if x == GeneralBuiltin::LuaflRandBetween as u64 => {
            let lo = coerce_to_int(arena, a0).unwrap_or(0);
            let hi = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(lo);
            if hi <= lo {
                return arena.alloc_int(lo);
            }
            let diff = (hi as u64).wrapping_sub(lo as u64);
            let draw = next_splitmix_u64(&mut ctx.seed);
            let off = if diff == u64::MAX { draw } else { draw % (diff + 1) };
            arena.alloc_int((lo as u64).wrapping_add(off) as i64)
        }
        x if (121..=124).contains(&x) => eval_luafl_unpack_int(arena, x, a0, args),
        x if (125..=128).contains(&x) => {
            let val = coerce_to_int(arena, a0).unwrap_or(0) as u64;
            match x {
                v if v == GeneralBuiltin::LuaflPackU24Be as u64 => arena.alloc_bytes(&[
                    ((val >> 16) & 0xff) as u8,
                    ((val >> 8) & 0xff) as u8,
                    (val & 0xff) as u8,
                ]),
                v if v == GeneralBuiltin::LuaflPackU24Le as u64 => arena.alloc_bytes(&[
                    (val & 0xff) as u8,
                    ((val >> 8) & 0xff) as u8,
                    ((val >> 16) & 0xff) as u8,
                ]),
                v if v == GeneralBuiltin::LuaflPackU64Be as u64 => {
                    arena.alloc_bytes(&val.to_be_bytes())
                }
                _ => arena.alloc_bytes(&val.to_le_bytes()),
            }
        }
        x if x == GeneralBuiltin::LuaflPackLeb128 as u64
            || x == GeneralBuiltin::LuaflU64Leb128 as u64
            || x == GeneralBuiltin::LuaflBitRead as u64
            || x == GeneralBuiltin::LuaflBitPatch as u64 =>
        {
            eval_luafl_bit_or_leb_builtin(arena, x, a0, args)
        }
        x if (110..=112).contains(&x) => eval_luafl_find_builtin(ctx, arena, x, a0, args),
        x if x == GeneralBuiltin::LuaflMetaGet as u64 => {
            crate::jit::mutator_jit::state_store::exec_general_state_get(arena, host, false, args)
        }
        x if x == GeneralBuiltin::LuaflMetaSet as u64 => {
            crate::jit::mutator_jit::state_store::exec_general_state_set(arena, false, args)
        }
        x if x == GeneralBuiltin::LuaflMetaInc as u64 => {
            crate::jit::mutator_jit::state_store::exec_general_state_inc(arena, host, false, args)
        }
        x if x == GeneralBuiltin::LuaflTcGet as u64 => {
            crate::jit::mutator_jit::state_store::exec_general_state_get(arena, host, true, args)
        }
        x if x == GeneralBuiltin::LuaflTcSet as u64 => {
            crate::jit::mutator_jit::state_store::exec_general_state_set(arena, true, args)
        }
        x if x == GeneralBuiltin::LuaflTcInc as u64 => {
            crate::jit::mutator_jit::state_store::exec_general_state_inc(arena, host, true, args)
        }
        x if x == GeneralBuiltin::LuaflHavoc as u64 => {
            let mut base = format_dyn_val_bytes(arena, a0);
            let rounds = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(2);
            let start = args.get(2).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(1);
            let end = args.get(3).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(-1);
            crate::jit::mutator_jit::dispatch_host_havoc_range(
                &mut base,
                &mut ctx.seed,
                rounds,
                start,
                end,
                ctx.max_size,
                host.donors,
            );
            arena.alloc_owned_bytes(base)
        }
        x if x == GeneralBuiltin::LuaflKraftLengths as u64 => {
            let max_bits = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(15);
            let mut scratch = core::mem::take(&mut arena.fmt_scratch);
            scratch.clear();
            append_dyn_val_bytes(arena, a0, &mut scratch);
            let res = arena.alloc_str_with(|slot| {
                crate::jit::mutator_jit::dispatch_host_kraft_lengths(&scratch, max_bits, slot);
            });
            arena.fmt_scratch = scratch;
            res
        }
        _ => DYN_NIL,
    }
}

fn eval_luafl_bit_or_leb_builtin(
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    a0: u64,
    args: &[u64],
) -> u64 {
    match builtin_id {
        x if x == GeneralBuiltin::LuaflPackLeb128 as u64 => {
            let val = coerce_to_int(arena, a0).unwrap_or(0);
            arena.alloc_str_with(|slot| lua_pack_leb128_into(val, slot))
        }
        x if x == GeneralBuiltin::LuaflU64Leb128 as u64 => {
            let off = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(1);
            let (val, next_off) = if let Some(s) = arena.get_bytes(a0) {
                lua_u64_leb128(s, off)
            } else {
                let s = format_dyn_val_bytes(arena, a0);
                lua_u64_leb128(&s, off)
            };
            let next_v = arena.alloc_int(next_off);
            arena.multi_rets.push(next_v);
            arena.alloc_int(val)
        }
        x if x == GeneralBuiltin::LuaflBitRead as u64 => {
            let bit_off = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0);
            let bit_width = args.get(2).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0);
            let next_v = arena.alloc_int(bit_off.wrapping_add(bit_width));
            arena.multi_rets.push(next_v);
            let res = if let Some(s) = arena.get_bytes(a0) {
                lua_bit_read(s, bit_off, bit_width)
            } else {
                let s = format_dyn_val_bytes(arena, a0);
                lua_bit_read(&s, bit_off, bit_width)
            };
            arena.alloc_int(res)
        }
        _ => {
            let bit_off = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0);
            let bit_width = args.get(2).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0);
            let val = args.get(3).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0);
            let next_v = arena.alloc_int(bit_off.wrapping_add(bit_width));
            arena.multi_rets.push(next_v);
            if let Some((KIND_STR, idx)) = decode_tag(a0) {
                let s_idx = idx as usize;
                let new_idx = arena.strings_len;
                if !arena.oom_raised
                    && s_idx < new_idx
                    && new_idx < arena.strings.len()
                    && new_idx < MAX_ARENA_ITEMS
                {
                    arena.strings_len = new_idx + 1;
                    {
                        let (left, right) = arena.strings.split_at_mut(new_idx);
                        right[0].clear();
                        right[0].extend_from_slice(&left[s_idx]);
                        let _ = lua_bit_patch_slice(&mut right[0], bit_off, bit_width, val);
                    }
                    return arena.finish_str_slot(new_idx as u32);
                }
            }
            let mut s = format_dyn_val_bytes(arena, a0);
            let _ = lua_bit_patch_slice(&mut s, bit_off, bit_width, val);
            arena.alloc_owned_bytes(s)
        }
    }
}

fn eval_luafl_find_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    a0: u64,
    args: &[u64],
) -> u64 {
    if builtin_id == GeneralBuiltin::LuaflFindTopLevel as u64 {
        let sep_b = extract_delim_byte(arena, args.get(1).copied());
        let start_opt = args.get(2).and_then(|&v| coerce_to_int(arena, v));
        let pos_opt = if let Some(hay) = arena.get_bytes(a0) {
            lua_find_top_level(hay, sep_b, start_opt, &mut ctx.seed)
        } else {
            let hay = format_dyn_val_bytes(arena, a0);
            lua_find_top_level(&hay, sep_b, start_opt, &mut ctx.seed)
        };
        let Some(pos) = pos_opt else {
            return DYN_NIL;
        };
        let p_val = arena.alloc_int(pos as i64);
        arena.multi_rets.push(p_val);
        return p_val;
    }
    if let Some((KIND_STR, hay_id)) = decode_tag(a0) {
        return eval_luafl_find_on_str_id(ctx, arena, builtin_id, hay_id, args);
    }
    let hay = format_dyn_val_bytes(arena, a0);
    let found = if builtin_id == GeneralBuiltin::LuaflFindRandom as u64 {
        let pat = args.get(1).map(|&v| format_dyn_val_bytes(arena, v)).unwrap_or_default();
        let init = args.get(2).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(1);
        let (end_opt, plain) = match args.get(3).copied() {
            Some(v) if matches!(decode_tag(v), Some((super::super::KIND_BOOL, _))) => {
                (None, is_truthy(v))
            }
            Some(v) => (coerce_to_int(arena, v), args.get(4).is_some_and(|&pv| is_truthy(pv))),
            None => (None, false),
        };
        crate::jit::mutator_jit::lua_pattern::lua_find_random_multi_in_range(
            &hay,
            &pat,
            init,
            end_opt,
            plain,
            &mut ctx.seed,
        )
    } else {
        let open_b = extract_delim_byte(arena, args.get(1).copied());
        let close_b = extract_delim_byte(arena, args.get(2).copied());
        let start_opt = args.get(3).and_then(|&v| coerce_to_int(arena, v));
        lua_find_balanced(&hay, open_b, close_b, start_opt, &mut ctx.seed).map(|(s, e, cap)| {
            let mut caps = [None; MAX_PATTERN_CAPS];
            caps[0] = cap;
            (s, e, caps)
        })
    };
    let Some((s1, e1, caps)) = found else {
        return DYN_NIL;
    };
    let end_v = arena.alloc_int(e1 as i64);
    arena.multi_rets.push(end_v);
    for (cs, ce) in caps.into_iter().flatten() {
        let cap_v = super::super::utf8_lib::alloc_capture_val(arena, &hay, cs, ce);
        arena.multi_rets.push(cap_v);
    }
    arena.alloc_int(s1 as i64)
}

fn eval_luafl_find_on_str_id(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    hay_id: u32,
    args: &[u64],
) -> u64 {
    if (hay_id as usize) >= arena.strings_len {
        return DYN_NIL;
    }
    let found = if builtin_id == GeneralBuiltin::LuaflFindRandom as u64 {
        let init = args.get(2).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(1);
        let (end_opt, plain) = match args.get(3).copied() {
            Some(v) if matches!(decode_tag(v), Some((super::super::KIND_BOOL, _))) => {
                (None, is_truthy(v))
            }
            Some(v) => (coerce_to_int(arena, v), args.get(4).is_some_and(|&pv| is_truthy(pv))),
            None => (None, false),
        };
        if let Some((KIND_STR, pat_id)) = args.get(1).and_then(|&v| decode_tag(v)) {
            if (pat_id as usize) < arena.strings_len {
                crate::jit::mutator_jit::lua_pattern::lua_find_random_multi_in_range(
                    &arena.strings[hay_id as usize],
                    &arena.strings[pat_id as usize],
                    init,
                    end_opt,
                    plain,
                    &mut ctx.seed,
                )
            } else {
                None
            }
        } else {
            let pat = args.get(1).map(|&v| format_dyn_val_bytes(arena, v)).unwrap_or_default();
            crate::jit::mutator_jit::lua_pattern::lua_find_random_multi_in_range(
                &arena.strings[hay_id as usize],
                &pat,
                init,
                end_opt,
                plain,
                &mut ctx.seed,
            )
        }
    } else {
        let open_b = extract_delim_byte(arena, args.get(1).copied());
        let close_b = extract_delim_byte(arena, args.get(2).copied());
        let start_opt = args.get(3).and_then(|&v| coerce_to_int(arena, v));
        lua_find_balanced(
            &arena.strings[hay_id as usize],
            open_b,
            close_b,
            start_opt,
            &mut ctx.seed,
        )
        .map(|(s, e, cap)| {
            let mut caps = [None; MAX_PATTERN_CAPS];
            caps[0] = cap;
            (s, e, caps)
        })
    };
    let Some((s1, e1, caps)) = found else {
        return DYN_NIL;
    };
    let end_v = arena.alloc_int(e1 as i64);
    arena.multi_rets.push(end_v);
    for (cs, ce) in caps.into_iter().flatten() {
        let cap_v = super::super::utf8_lib::alloc_capture_from_str_id(arena, hay_id, cs, ce);
        arena.multi_rets.push(cap_v);
    }
    arena.alloc_int(s1 as i64)
}

fn extract_delim_byte(arena: &GeneralHostArena, val_opt: Option<u64>) -> u8 {
    let Some(v) = val_opt else {
        return 0;
    };
    if let Some(b) = arena.get_bytes(v).and_then(|s| s.first().copied()) {
        return b;
    }
    (coerce_to_int(arena, v).unwrap_or(0) & 0xFF) as u8
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[inline]
fn fast_coerce_int_or(arena: &GeneralHostArena, v: u64, default_val: i64) -> i64 {
    if let Some(i) = super::super::decode_inline_int(v) {
        i
    } else {
        coerce_to_int(arena, v).unwrap_or(default_val)
    }
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[inline]
fn encode_packed_int_bytes(val: i64, mode: u64) -> ([u8; 4], usize) {
    match mode {
        0 => {
            let b = (val as u16).to_be_bytes();
            ([b[0], b[1], 0, 0], 2)
        }
        1 => {
            let b = (val as u16).to_le_bytes();
            ([b[0], b[1], 0, 0], 2)
        }
        2 => ((val as u32).to_be_bytes(), 4),
        _ => ((val as u32).to_le_bytes(), 4),
    }
}

/// Fused zero-temp-string leaf helper for `cit.patch(s, pos, cit.pack_u{16,32}_{be,le}(val))`.
///
/// `mode`: `0 = u16_be`, `1 = u16_le`, `2 = u32_be`, `3 = u32_le`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_patch_packed_int_fast(
    ctx_ptr: *mut JitMutatorContext,
    s: u64,
    pos: u64,
    val: u64,
    mode: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { super::super::runtime::ctx_and_arena_fast(ctx_ptr) }) else {
        return DYN_NIL;
    };
    ctx.multi_rets_dirty = 0;
    let offset = fast_coerce_int_or(arena, pos, 1);
    let v_int = fast_coerce_int_or(arena, val, 0);
    let (rep_arr, width) = encode_packed_int_bytes(v_int, mode);
    let rep = &rep_arr[..width];
    let dst_idx = if let Some((KIND_STR, src_id)) = decode_tag(s) {
        let idx = arena.strings_len;
        if !arena.oom_raised
            && idx < arena.strings.len()
            && idx < MAX_ARENA_ITEMS
            && (src_id as usize) < idx
            && !(arena.direct_host_buf_view && arena.current_buf_str_id == Some(src_id))
        {
            arena.strings_len = idx + 1;
            let (left, right) = arena.strings.split_at_mut(idx);
            right[0].clear();
            right[0].extend_from_slice(&left[src_id as usize]);
            apply_patch_slice(&mut right[0], offset, rep);
            idx as u32
        } else {
            let base = format_dyn_val_bytes(arena, s);
            let (i, slot) = arena.alloc_empty_str_slot();
            slot.extend_from_slice(&base);
            apply_patch_slice(slot, offset, rep);
            i
        }
    } else {
        let base = format_dyn_val_bytes(arena, s);
        let (i, slot) = arena.alloc_empty_str_slot();
        slot.extend_from_slice(&base);
        apply_patch_slice(slot, offset, rep);
        i
    };
    let out = arena.finish_str_slot(dst_idx);
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    out
}

/// Direct leaf helper for `cit.crc32(s [, start [, end]])`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_crc32_fast(
    ctx_ptr: *mut JitMutatorContext,
    a0: u64,
    a1: u64,
    a2: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { super::super::runtime::ctx_and_arena_fast(ctx_ptr) }) else {
        return DYN_NIL;
    };
    ctx.multi_rets_dirty = 0;
    let start = if a1 == DYN_NIL { 1 } else { fast_coerce_int_or(arena, a1, 1) };
    let val = if let Some(s) = arena.get_bytes(a0) {
        let end = if a2 == DYN_NIL {
            s.len() as i64
        } else {
            fast_coerce_int_or(arena, a2, s.len() as i64)
        };
        crate::jit::mutator_jit::host_helpers::jit_host_crc32_range(s.as_ptr(), s.len(), start, end)
    } else {
        let s = format_dyn_val_bytes(arena, a0);
        let end = if a2 == DYN_NIL {
            s.len() as i64
        } else {
            fast_coerce_int_or(arena, a2, s.len() as i64)
        };
        crate::jit::mutator_jit::host_helpers::jit_host_crc32_range(s.as_ptr(), s.len(), start, end)
    };
    arena.alloc_int(val)
}

/// Direct leaf helper for `cit.xor_u8(s, pos, mask)`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_xor_u8_fast(
    ctx_ptr: *mut JitMutatorContext,
    a0: u64,
    a1: u64,
    a2: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { super::super::runtime::ctx_and_arena_fast(ctx_ptr) }) else {
        return DYN_NIL;
    };
    ctx.multi_rets_dirty = 0;
    let out = eval_luafl_xor_u8(arena, a0, &[a0, a1, a2]);
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    out
}

/// Direct leaf helper for `cit.splice(s, offset, del_len, rep)`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_splice_fast(
    ctx_ptr: *mut JitMutatorContext,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { super::super::runtime::ctx_and_arena_fast(ctx_ptr) }) else {
        return DYN_NIL;
    };
    ctx.multi_rets_dirty = 0;
    let out = eval_luafl_splice(arena, a0, &[a0, a1, a2, a3]);
    ctx.strings_ptr = arena.str_descs.as_ptr();
    ctx.strings_len = arena.strings_len;
    ctx.check_arena_oom(arena);
    out
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[inline]
fn ensure_mutable_buf_str_slot(ctx_ptr: *mut JitMutatorContext) -> Option<u32> {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let (ctx, _, arena) = unsafe { super::super::runtime::ctx_and_arena(ctx_ptr) }?;
    ctx.multi_rets_dirty = 0;
    if arena.buf_table_id.is_some()
        || arena.custom_input_val.is_some()
        || arena.direct_host_buf_view
    {
        return None;
    }
    if arena.current_buf_str_id.is_none() {
        let _ = super::super::runtime::jit_gen_get_buf(ctx_ptr);
    }
    // SAFETY: `ctx_ptr` remains valid after materializing `buf` on the active frame.
    let (_, _, arena) = unsafe { super::super::runtime::ctx_and_arena(ctx_ptr) }?;
    let sid = arena.current_buf_str_id?;
    let s_idx = sid as usize;
    (s_idx >= arena.const_str_count && s_idx < arena.strings_len && !arena.oom_raised)
        .then_some(sid)
}

/// In-place `buf = cit.patch(buf, pos, cit.pack_u{16,32}_{be,le}(val))` when `GetBuf` is unaliased.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_buf_patch_packed_inplace(
    ctx_ptr: *mut JitMutatorContext,
    pos: u64,
    val: u64,
    mode: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((ctx, host, arena)) = unsafe { super::super::runtime::ctx_and_arena(ctx_ptr) } {
        if arena.direct_host_buf_view {
            if let Some(sid) = arena.current_buf_str_id {
                ctx.multi_rets_dirty = 0;
                let offset = fast_coerce_int_or(arena, pos, 1);
                let v_int = fast_coerce_int_or(arena, val, 0);
                let (rep_arr, width) = encode_packed_int_bytes(v_int, mode);
                let rep = &rep_arr[..width];
                let old_len = host.buf.len();
                let start =
                    if offset <= 1 { 0 } else { (offset as usize).saturating_sub(1).min(old_len) };
                let raw_end = start.saturating_add(width);
                if raw_end <= ctx.max_size {
                    let end = raw_end.min(MAX_ARENA_ITEMS);
                    if end > old_len {
                        host.buf.resize(end, 0);
                        ctx.mutated = 1;
                    }
                    let copy_len = end.saturating_sub(start).min(width);
                    if copy_len > 0 && host.buf[start..start + copy_len] != rep[..copy_len] {
                        host.buf[start..start + copy_len].copy_from_slice(&rep[..copy_len]);
                        ctx.mutated = 1;
                    }
                    ctx.buf_ptr = host.buf.as_mut_ptr();
                    ctx.buf_len = host.buf.len();
                    arena.str_descs[sid as usize] = super::super::fast_types::JitStrDesc {
                        ptr: host.buf.as_ptr(),
                        len: host.buf.len(),
                    };
                    ctx.strings_ptr = arena.str_descs.as_ptr();
                    arena.last_return_val = make_tagged(KIND_STR, sid);
                    arena.last_return_is_host_buf = true;
                    ctx.direct_host_buf_view = 1;
                    return;
                }
            }
        }
    }
    let mut did_inplace = false;
    if let Some(sid) = ensure_mutable_buf_str_slot(ctx_ptr) {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        if let Some((ctx, host, arena)) = unsafe { super::super::runtime::ctx_and_arena(ctx_ptr) } {
            let s_idx = sid as usize;
            let offset = fast_coerce_int_or(arena, pos, 1);
            let v_int = fast_coerce_int_or(arena, val, 0);
            let (rep_arr, width) = encode_packed_int_bytes(v_int, mode);
            let rep = &rep_arr[..width];
            let old_len = arena.strings[s_idx].len();
            let start =
                if offset <= 1 { 0 } else { (offset as usize).saturating_sub(1).min(old_len) };
            let end = start.saturating_add(width).min(MAX_ARENA_ITEMS);
            if end <= ctx.max_size {
                let dst = &mut arena.strings[s_idx];
                if end > old_len {
                    dst.resize(end, 0);
                    ctx.mutated = 1;
                }
                let copy_len = end.saturating_sub(start).min(width);
                if copy_len > 0 && dst[start..start + copy_len] != rep[..copy_len] {
                    dst[start..start + copy_len].copy_from_slice(&rep[..copy_len]);
                    if ctx.mutated == 0 && host.buf.as_slice() != dst.as_slice() {
                        ctx.mutated = 1;
                    }
                }
                arena.sync_str_desc(s_idx);
                ctx.strings_ptr = arena.str_descs.as_ptr();
                let bval = make_tagged(KIND_STR, sid);
                arena.last_return_val = bval;
                arena.last_return_is_host_buf = false;
                arena.buf_str_pending_sync = true;
                arena.direct_host_buf_view = false;
                ctx.direct_host_buf_view = 0;
                ctx.current_buf_dyn = bval;
                did_inplace = true;
            }
        }
    }
    if !did_inplace {
        let cur = super::super::runtime::jit_gen_get_buf(ctx_ptr);
        let patched = jit_gen_patch_packed_int_fast(ctx_ptr, cur, pos, val, mode);
        super::super::runtime::jit_gen_set_buf(ctx_ptr, patched);
    }
}

/// In-place `buf = cit.xor_u8(buf, pos, mask)` when `GetBuf` is unaliased.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_buf_xor_u8_inplace(
    ctx_ptr: *mut JitMutatorContext,
    pos: u64,
    mask_val: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((ctx, host, arena)) = unsafe { super::super::runtime::ctx_and_arena(ctx_ptr) } {
        if arena.direct_host_buf_view {
            if let Some(sid) = arena.current_buf_str_id {
                ctx.multi_rets_dirty = 0;
                let offset = fast_coerce_int_or(arena, pos, 1);
                let mask = (fast_coerce_int_or(arena, mask_val, 0) & 0xFF) as u8;
                if !host.buf.is_empty() && offset >= 1 && mask != 0 {
                    let idx = ((offset - 1) as usize) % host.buf.len();
                    host.buf[idx] ^= mask;
                    ctx.mutated = 1;
                }
                ctx.buf_ptr = host.buf.as_mut_ptr();
                ctx.buf_len = host.buf.len();
                arena.str_descs[sid as usize] = super::super::fast_types::JitStrDesc {
                    ptr: host.buf.as_ptr(),
                    len: host.buf.len(),
                };
                ctx.strings_ptr = arena.str_descs.as_ptr();
                arena.last_return_val = make_tagged(KIND_STR, sid);
                arena.last_return_is_host_buf = true;
                ctx.direct_host_buf_view = 1;
                return;
            }
        }
    }
    let mut did_inplace = false;
    if let Some(sid) = ensure_mutable_buf_str_slot(ctx_ptr) {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        if let Some((ctx, host, arena)) = unsafe { super::super::runtime::ctx_and_arena(ctx_ptr) } {
            let s_idx = sid as usize;
            if arena.strings[s_idx].len() <= ctx.max_size {
                let offset = fast_coerce_int_or(arena, pos, 1);
                let mask = (fast_coerce_int_or(arena, mask_val, 0) & 0xFF) as u8;
                let dst = &mut arena.strings[s_idx];
                if !dst.is_empty() && offset >= 1 && mask != 0 {
                    let idx = ((offset - 1) as usize) % dst.len();
                    dst[idx] ^= mask;
                    if ctx.mutated == 0 && host.buf.as_slice() != dst.as_slice() {
                        ctx.mutated = 1;
                    }
                }
                let bval = make_tagged(KIND_STR, sid);
                arena.last_return_val = bval;
                arena.last_return_is_host_buf = false;
                arena.buf_str_pending_sync = true;
                arena.direct_host_buf_view = false;
                ctx.direct_host_buf_view = 0;
                ctx.current_buf_dyn = bval;
                did_inplace = true;
            }
        }
    }
    if !did_inplace {
        let cur = super::super::runtime::jit_gen_get_buf(ctx_ptr);
        let xored = jit_gen_xor_u8_fast(ctx_ptr, cur, pos, mask_val);
        super::super::runtime::jit_gen_set_buf(ctx_ptr, xored);
    }
}
