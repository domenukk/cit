//! Runtime builtin dispatchers for `BitWriter`, `BitReader`, `ByteWriter`, DEFLATE/zlib, and `ir`.

use super::super::runtime::{coerce_to_int, ctx_and_arena, format_dyn_val_bytes};
use super::super::runtime_builtins::{next_splitmix_u64, GeneralBuiltin};
use super::super::{
    decode_tag, is_truthy, make_tagged, GeneralHostArena, DYN_FALSE, DYN_NIL, DYN_TRUE, KIND_STR,
    KIND_TABLE,
};
use super::{
    deflate_raw_bounded, fnv1a_64_bytes, inflate_raw_bounded, with_active_donor_irs,
    zlib_compress_bounded, zlib_decompress_bounded, ChunkLenKind, ChunkTrailerChecksum,
    RESERVED_TC_IR_HASH_KEY, RESERVED_TC_IR_KEY,
};
use crate::jit::mutator_jit::state_store::{
    exec_general_state_get, exec_general_state_set, hydrate_val_into_arena, JitPersistentVal,
};
use crate::jit::mutator_jit::{HostBufferContext, JitMutatorContext};

pub(super) fn parse_msb_flag(arena: &GeneralHostArena, val_opt: Option<u64>) -> bool {
    let Some(v) = val_opt else {
        return false;
    };
    if v == DYN_NIL {
        return false;
    }
    if let Some(b) = arena.get_bytes(v) {
        return b.eq_ignore_ascii_case(b"msb") || b.eq_ignore_ascii_case(b"be");
    }
    is_truthy(v) && coerce_to_int(arena, v) != Some(0)
}

/// Dispatch `builtin_id >= 150` (`BitWriter`, `BitReader`, `ByteWriter`, codecs, and `ir` / `donor_ir`).
pub(crate) fn dispatch_stream_or_codec_builtin(
    ctx_ptr: *mut JitMutatorContext,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    if builtin_id <= GeneralBuiltin::LuaflBrRemBits as u64 {
        return dispatch_bit_stream_builtin(arena, builtin_id, args);
    }
    if builtin_id <= GeneralBuiltin::LuaflWFinish as u64 {
        return dispatch_byte_writer_builtin(arena, builtin_id, args);
    }
    if builtin_id <= GeneralBuiltin::LuaflZlibDecompress as u64 {
        return dispatch_codec_builtin(arena, builtin_id, args);
    }
    if builtin_id >= GeneralBuiltin::LuaflPick as u64 {
        return super::super::grammar_codecs::dispatch_grammar_builtin(
            ctx, arena, builtin_id, args,
        );
    }
    dispatch_ir_builtin(ctx, host, arena, builtin_id, args)
}

fn dispatch_bit_stream_builtin(arena: &mut GeneralHostArena, builtin_id: u64, args: &[u64]) -> u64 {
    if builtin_id >= GeneralBuiltin::LuaflBrNew as u64 {
        return dispatch_bit_reader_builtin(arena, builtin_id, args);
    }
    let a0 = args.first().copied().unwrap_or(DYN_NIL);
    match builtin_id {
        x if x == GeneralBuiltin::LuaflBwNew as u64 => {
            let msb = parse_msb_flag(arena, args.first().copied());
            let id = arena.streams.alloc_bw(msb);
            arena.alloc_int(id)
        }
        x if x == GeneralBuiltin::LuaflBwWrite as u64 => {
            let id = coerce_to_int(arena, a0).unwrap_or(-1);
            let val = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0) as u64;
            let width =
                args.get(2).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0).max(0) as usize;
            if id < 0 || (id as usize) >= arena.streams.bw_len {
                return arena.alloc_int(0);
            }
            let nbits = arena.streams.bit_writers[id as usize].write_bits_fast(val, width) as i64;
            arena.alloc_int(nbits)
        }
        x if x == GeneralBuiltin::LuaflBwWriteBytes as u64 => {
            let id = coerce_to_int(arena, a0).unwrap_or(-1);
            if id < 0 || (id as usize) >= arena.streams.bw_len {
                return arena.alloc_int(0);
            }
            let b_idx = id as usize;
            let nbits = match args.get(1).copied() {
                None => arena.streams.bit_writers[b_idx].write_bytes(&[]),
                Some(v) => {
                    if let Some((KIND_STR, sid)) =
                        decode_tag(v).filter(|&(_, s)| (s as usize) < arena.strings_len)
                    {
                        let slice = GeneralHostArena::resolve_str_slice(
                            &arena.strings,
                            &arena.str_descs,
                            arena.strings_len,
                            arena.direct_host_buf_view,
                            arena.current_buf_str_id,
                            sid,
                        )
                        .unwrap_or(&[]);
                        arena.streams.bit_writers[b_idx].write_bytes(slice)
                    } else {
                        let data = format_dyn_val_bytes(arena, v);
                        arena.streams.bit_writers[b_idx].write_bytes(&data)
                    }
                }
            };
            arena.alloc_int(nbits as i64)
        }
        x if x == GeneralBuiltin::LuaflBwAlign as u64 => {
            let id = coerce_to_int(arena, a0).unwrap_or(-1);
            if id < 0 || (id as usize) >= arena.streams.bw_len {
                return arena.alloc_int(0);
            }
            let fill_one =
                args.get(1).is_some_and(|&v| is_truthy(v) && coerce_to_int(arena, v) != Some(0));
            let nbits = arena.streams.bit_writers[id as usize].align(fill_one) as i64;
            arena.alloc_int(nbits)
        }
        x if x == GeneralBuiltin::LuaflBwBitLen as u64 => {
            let id = coerce_to_int(arena, a0).unwrap_or(-1);
            if id < 0 || (id as usize) >= arena.streams.bw_len {
                return arena.alloc_int(0);
            }
            arena.alloc_int(arena.streams.bit_writers[id as usize].bit_len as i64)
        }
        _ => {
            let id = coerce_to_int(arena, a0).unwrap_or(-1);
            if id < 0 || (id as usize) >= arena.streams.bw_len {
                return make_tagged(KIND_STR, 0);
            }
            let b_idx = id as usize;
            arena.streams.bit_writers[b_idx].flush_pending_tail();
            let n = arena.streams.bit_writers[b_idx]
                .bit_len
                .div_ceil(8)
                .min(arena.streams.bit_writers[b_idx].bytes.len());
            if n == 0 {
                return make_tagged(KIND_STR, 0);
            }
            let bw_bytes = core::mem::take(&mut arena.streams.bit_writers[b_idx].bytes);
            let res = arena.alloc_bytes(&bw_bytes[..n]);
            arena.streams.bit_writers[b_idx].bytes = bw_bytes;
            res
        }
    }
}

fn dispatch_bit_reader_builtin(arena: &mut GeneralHostArena, builtin_id: u64, args: &[u64]) -> u64 {
    let a0 = args.first().copied().unwrap_or(DYN_NIL);
    match builtin_id {
        x if x == GeneralBuiltin::LuaflBrNew as u64 => {
            let msb = parse_msb_flag(arena, args.get(1).copied());
            let start = args.get(2).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(1);
            let id = if let Some((KIND_STR, sid)) =
                decode_tag(a0).filter(|&(_, s)| (s as usize) < arena.strings_len)
            {
                let full = GeneralHostArena::resolve_str_slice(
                    &arena.strings,
                    &arena.str_descs,
                    arena.strings_len,
                    arena.direct_host_buf_view,
                    arena.current_buf_str_id,
                    sid,
                )
                .unwrap_or(&[]);
                let s0 = if start <= 1 {
                    0
                } else {
                    crate::lua::seq_index::LuaSeqIndex::from_1based(start)
                        .map_or(full.len(), |i| i.zero_based().min(full.len()))
                };
                arena.streams.alloc_br(&full[s0..], msb, 1)
            } else {
                let data = format_dyn_val_bytes(arena, a0);
                arena.streams.alloc_br(&data, msb, start)
            };
            arena.alloc_int(id)
        }
        x if x == GeneralBuiltin::LuaflBrRead as u64 || x == GeneralBuiltin::LuaflBrPeek as u64 => {
            let id = coerce_to_int(arena, a0).unwrap_or(-1);
            let width =
                args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0).max(0) as usize;
            if id < 0 || (id as usize) >= arena.streams.br_len {
                return DYN_NIL;
            }
            let res = if x == GeneralBuiltin::LuaflBrRead as u64 {
                arena.streams.bit_readers[id as usize].read_bits(width)
            } else {
                arena.streams.bit_readers[id as usize].peek_bits(width)
            };
            res.map_or(DYN_NIL, |v| arena.alloc_int(v))
        }
        x if x == GeneralBuiltin::LuaflBrAlign as u64 => {
            let id = coerce_to_int(arena, a0).unwrap_or(-1);
            if id < 0 || (id as usize) >= arena.streams.br_len {
                return arena.alloc_int(0);
            }
            let pos = arena.streams.bit_readers[id as usize].align() as i64;
            arena.alloc_int(pos)
        }
        _ => {
            let id = coerce_to_int(arena, a0).unwrap_or(-1);
            if id < 0 || (id as usize) >= arena.streams.br_len {
                return arena.alloc_int(0);
            }
            arena.alloc_int(arena.streams.bit_readers[id as usize].rem_bits() as i64)
        }
    }
}

fn dispatch_byte_writer_builtin(
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    let a0 = args.first().copied().unwrap_or(DYN_NIL);
    if builtin_id == GeneralBuiltin::LuaflWNew as u64 {
        let id = arena.streams.alloc_w();
        return arena.alloc_int(id);
    }
    let id = coerce_to_int(arena, a0).unwrap_or(-1);
    if id < 0 || (id as usize) >= arena.streams.w_len {
        return if builtin_id == GeneralBuiltin::LuaflWFinish as u64 {
            make_tagged(KIND_STR, 0)
        } else {
            arena.alloc_int(0)
        };
    }
    let w_idx = id as usize;
    match builtin_id {
        x if x == GeneralBuiltin::LuaflWBytes as u64 => {
            let n = match args.get(1).copied() {
                None => arena.streams.byte_writers[w_idx].bytes.len(),
                Some(v) => {
                    if let Some((KIND_STR, sid)) =
                        decode_tag(v).filter(|&(_, s)| (s as usize) < arena.strings_len)
                    {
                        let slice = GeneralHostArena::resolve_str_slice(
                            &arena.strings,
                            &arena.str_descs,
                            arena.strings_len,
                            arena.direct_host_buf_view,
                            arena.current_buf_str_id,
                            sid,
                        )
                        .unwrap_or(&[]);
                        arena.streams.byte_writers[w_idx].write_bytes(slice)
                    } else {
                        let data = format_dyn_val_bytes(arena, v);
                        arena.streams.byte_writers[w_idx].write_bytes(&data)
                    }
                }
            };
            arena.alloc_int(n as i64)
        }
        x if (GeneralBuiltin::LuaflWU8 as u64..=GeneralBuiltin::LuaflWLeb128 as u64)
            .contains(&x) =>
        {
            let val = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0);
            let n = if x == GeneralBuiltin::LuaflWU64Le as u64 {
                arena.streams.byte_writers[w_idx].write_u64(val, false)
            } else if x == GeneralBuiltin::LuaflWU64Be as u64 {
                arena.streams.byte_writers[w_idx].write_u64(val, true)
            } else {
                let kind = match x {
                    v if v == GeneralBuiltin::LuaflWU8 as u64 => ChunkLenKind::U8,
                    v if v == GeneralBuiltin::LuaflWU16Le as u64 => ChunkLenKind::U16Le,
                    v if v == GeneralBuiltin::LuaflWU16Be as u64 => ChunkLenKind::U16Be,
                    v if v == GeneralBuiltin::LuaflWU24Le as u64 => ChunkLenKind::U24Le,
                    v if v == GeneralBuiltin::LuaflWU24Be as u64 => ChunkLenKind::U24Be,
                    v if v == GeneralBuiltin::LuaflWU32Le as u64 => ChunkLenKind::U32Le,
                    v if v == GeneralBuiltin::LuaflWU32Be as u64 => ChunkLenKind::U32Be,
                    _ => ChunkLenKind::Leb128,
                };
                arena.streams.byte_writers[w_idx].write_int(val, kind)
            };
            arena.alloc_int(n as i64)
        }
        x if x == GeneralBuiltin::LuaflWBeginChunk as u64
            || x == GeneralBuiltin::LuaflWEndChunk as u64 =>
        {
            eval_byte_writer_chunk_op(arena, w_idx, x, args)
        }
        x if x == GeneralBuiltin::LuaflWLen as u64 => {
            arena.alloc_int(arena.streams.byte_writers[w_idx].bytes.len() as i64)
        }
        _ => {
            let w_bytes = core::mem::take(&mut arena.streams.byte_writers[w_idx].bytes);
            let res = arena.alloc_bytes(&w_bytes);
            arena.streams.byte_writers[w_idx].bytes = w_bytes;
            res
        }
    }
}

pub(super) fn eval_byte_writer_chunk_op(
    arena: &mut GeneralHostArena,
    w_idx: usize,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    if builtin_id == GeneralBuiltin::LuaflWBeginChunk as u64 {
        let kind = match args.get(2).copied() {
            Some(v) if v != DYN_NIL => arena
                .get_bytes(v)
                .map_or_else(
                    || ChunkLenKind::from_tag_bytes(&format_dyn_val_bytes(arena, v)),
                    ChunkLenKind::from_tag_bytes,
                )
                .unwrap_or(ChunkLenKind::U32Le),
            _ => ChunkLenKind::U32Le,
        };
        let tok = match args.get(1).copied() {
            None | Some(DYN_NIL) => arena.streams.byte_writers[w_idx].begin_chunk(&[], kind),
            Some(v) => {
                if let Some((KIND_STR, sid)) =
                    decode_tag(v).filter(|&(_, s)| (s as usize) < arena.strings_len)
                {
                    let slice = GeneralHostArena::resolve_str_slice(
                        &arena.strings,
                        &arena.str_descs,
                        arena.strings_len,
                        arena.direct_host_buf_view,
                        arena.current_buf_str_id,
                        sid,
                    )
                    .unwrap_or(&[]);
                    arena.streams.byte_writers[w_idx].begin_chunk(slice, kind)
                } else {
                    let tag = format_dyn_val_bytes(arena, v);
                    arena.streams.byte_writers[w_idx].begin_chunk(&tag, kind)
                }
            }
        };
        return arena.alloc_int(tok);
    }
    let scope_opt =
        args.get(1).and_then(|&v| (v != DYN_NIL).then(|| coerce_to_int(arena, v)).flatten());
    let align_pad = args.get(2).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0).max(0) as usize;
    let csum = match args.get(3).copied() {
        None | Some(DYN_NIL) => ChunkTrailerChecksum::None,
        Some(v) => {
            if let Some(b) = arena.get_bytes(v) {
                ChunkTrailerChecksum::from_tag_bytes(b)
            } else {
                ChunkTrailerChecksum::from_tag_bytes(&format_dyn_val_bytes(arena, v))
            }
        }
    };
    let plen = arena.streams.byte_writers[w_idx].end_chunk(scope_opt, align_pad, csum);
    arena.alloc_int(plen)
}

fn dispatch_codec_builtin(arena: &mut GeneralHostArena, builtin_id: u64, args: &[u64]) -> u64 {
    let a0 = args.first().copied().unwrap_or(DYN_NIL);
    let opt_param =
        args.get(1).and_then(|&v| (v != DYN_NIL).then(|| coerce_to_int(arena, v)).flatten());
    let run_codec = |data: &[u8]| -> Result<Vec<u8>, &'static [u8]> {
        match builtin_id {
            x if x == GeneralBuiltin::LuaflDeflateRaw as u64 => {
                Ok(deflate_raw_bounded(data, opt_param))
            }
            x if x == GeneralBuiltin::LuaflInflateRaw as u64 => {
                inflate_raw_bounded(data, opt_param)
            }
            x if x == GeneralBuiltin::LuaflZlibCompress as u64 => {
                Ok(zlib_compress_bounded(data, opt_param))
            }
            _ => zlib_decompress_bounded(data, opt_param),
        }
    };
    let outcome = if let Some(s) = arena.get_bytes(a0) {
        run_codec(s)
    } else {
        let data = format_dyn_val_bytes(arena, a0);
        run_codec(&data)
    };
    match outcome {
        Ok(b) => arena.alloc_owned_bytes(b),
        Err(tag) => {
            let err_val = arena.alloc_bytes(tag);
            arena.multi_rets.push(err_val);
            DYN_NIL
        }
    }
}

fn dispatch_ir_builtin(
    ctx: &mut JitMutatorContext,
    host: &mut HostBufferContext<'_>,
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    match builtin_id {
        x if x == GeneralBuiltin::LuaflIrGet as u64 => {
            arena.flush_pending_buf_to_host(ctx, host);
            let key_val = arena.alloc_bytes(RESERVED_TC_IR_KEY);
            let ir_val = exec_general_state_get(arena, host, true, &[key_val]);
            if ir_val == DYN_NIL {
                arena.multi_rets.push(DYN_FALSE);
                return DYN_NIL;
            }
            let hash_key = arena.alloc_bytes(RESERVED_TC_IR_HASH_KEY);
            let stored_hash_val = exec_general_state_get(arena, host, true, &[hash_key]);
            let cur_hash = fnv1a_64_bytes(host.buf.as_slice());
            let exact = coerce_to_int(arena, stored_hash_val) == Some(cur_hash);
            arena.multi_rets.push(if exact { DYN_TRUE } else { DYN_FALSE });
            if matches!(decode_tag(ir_val), Some((KIND_TABLE, _))) {
                arena.tc_has_live_table = true;
            }
            ir_val
        }
        x if x == GeneralBuiltin::LuaflIrSet as u64 => {
            let val = args.first().copied().unwrap_or(DYN_NIL);
            let key_val = arena.alloc_bytes(RESERVED_TC_IR_KEY);
            let res = exec_general_state_set(arena, true, &[key_val, val]);
            arena.streams.ir_updated_this_call = val != DYN_NIL;
            if val == DYN_NIL {
                let hash_key = arena.alloc_bytes(RESERVED_TC_IR_HASH_KEY);
                exec_general_state_set(arena, true, &[hash_key, DYN_NIL]);
            }
            res
        }
        x if x == GeneralBuiltin::LuaflDonorIr as u64 => with_active_donor_irs(|donor_irs| {
            if donor_irs.is_empty() {
                return DYN_NIL;
            }
            let idx = (next_splitmix_u64(&mut ctx.seed) % (donor_irs.len() as u64)) as usize;
            hydrate_val_into_arena(arena, &donor_irs[idx])
        }),
        _ => {
            let count = with_active_donor_irs(<[JitPersistentVal]>::len);
            arena.alloc_int(count as i64)
        }
    }
}
