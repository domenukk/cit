//! Runtime helper symbol table and disassembly annotator for `boajit::jit::mutator_jit`.

use std::collections::{BTreeMap, HashMap};
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

use super::super::general::{
    grammar_codecs::{
        jit_gen_extract_idents_fast, jit_gen_grammar_expand_fast, jit_gen_lex_fast,
        jit_gen_pick_fast, jit_gen_remap_idents_fast,
    },
    metatables::{
        jit_gen_alloc_local_upval, jit_gen_bit_patch_fast, jit_gen_close_var, jit_gen_closure_new,
        jit_gen_concat2_inplace, jit_gen_concat3, jit_gen_concat4, jit_gen_concat_inplace,
        jit_gen_get_global_env, jit_gen_iter_init, jit_gen_iter_next, jit_gen_setmetatable,
        jit_gen_static_table_new, jit_gen_table_append_one, jit_gen_table_new_arr_map1,
        jit_gen_table_new_arr_small, jit_gen_table_new_map1, jit_gen_table_new_map2,
        jit_gen_table_new_map2_mt, jit_gen_table_new_map3, jit_gen_table_new_map4,
        jit_gen_table_new_with_cap, jit_gen_table_prealloc_array, jit_gen_table_push4,
        jit_gen_table_reserve_nil_array, jit_gen_unwind_upval_trail,
    },
    runtime::{
        jit_gen_arith, jit_gen_bitop, jit_gen_box_int, jit_gen_buf_get, jit_gen_buf_set_byte,
        jit_gen_call, jit_gen_call_reg, jit_gen_cmp, jit_gen_concat, jit_gen_forprep,
        jit_gen_get_arg, jit_gen_get_buf, jit_gen_get_multi_ret, jit_gen_pcall,
        jit_gen_prepend_multi_ret, jit_gen_push_arg, jit_gen_push_multi_ret, jit_gen_set_buf,
        jit_gen_str_eq_const, jit_gen_table_get, jit_gen_table_new, jit_gen_table_set,
        jit_gen_unary, jit_gen_upval_get, jit_gen_upval_set, jit_gen_vararg_first,
    },
    runtime_builtins::{
        jit_gen_builtin_call, jit_gen_builtin_call_reg, jit_gen_f64_cos, jit_gen_f64_exp,
        jit_gen_f64_sin, jit_gen_f64_tan,
    },
    runtime_strings::{
        jit_gen_buf_patch_packed_inplace, jit_gen_buf_xor_u8_inplace, jit_gen_crc32_fast,
        jit_gen_patch_packed_int_fast, jit_gen_splice_fast, jit_gen_xor_u8_fast,
    },
    stream_codecs::{
        jit_gen_bw_align_fast, jit_gen_bw_finish_fast, jit_gen_bw_new_fast, jit_gen_bw_write_fast,
        jit_gen_set_ir_return, jit_gen_w_begin_chunk_fast, jit_gen_w_bytes_fast,
        jit_gen_w_end_chunk_fast, jit_gen_w_finish_fast, jit_gen_w_finish_to_buf_fast,
        jit_gen_w_new_fast,
    },
    table_index::{jit_gen_table_get_const_str, jit_gen_table_set_const_str},
    utf8_lib::{jit_gen_table_append_multirets, jit_gen_table_append_varargs},
};
use super::super::host_helpers::{
    jit_host_adler32_range, jit_host_append_const, jit_host_append_donor_slice,
    jit_host_append_dyn, jit_host_append_packed_int, jit_host_append_rand_bytes,
    jit_host_append_snippet, jit_host_buf_find, jit_host_clamp_max_size, jit_host_crc32_range,
    jit_host_dyn_adler32_range, jit_host_dyn_append_buf_sub1, jit_host_dyn_append_byte,
    jit_host_dyn_append_const, jit_host_dyn_append_donor_slice, jit_host_dyn_append_dyn,
    jit_host_dyn_append_dyn_sub1, jit_host_dyn_append_int_dec, jit_host_dyn_append_pool_item,
    jit_host_dyn_append_quoted, jit_host_dyn_append_rand_bytes, jit_host_dyn_append_tuple_item,
    jit_host_dyn_clear, jit_host_dyn_crc32_range, jit_host_dyn_get_byte1, jit_host_dyn_gsub_plain,
    jit_host_dyn_len, jit_host_dyn_patch_from_buf, jit_host_dyn_splice_from_buf,
    jit_host_int_list_clear, jit_host_int_list_get1, jit_host_int_list_len, jit_host_int_list_push,
    jit_host_patch_const, jit_host_patch_dyn, jit_host_patch_packed_int, jit_host_patch_rand_bytes,
    jit_host_set_const, jit_host_set_dyn, jit_host_slice_buf, jit_host_splice_const,
    jit_host_splice_donor, jit_host_splice_dyn,
};
use super::super::lua_module_loader::{
    jit_host_bit_patch_buf, jit_host_dyn_append_leb128, jit_host_dyn_havoc_range,
    jit_host_dyn_kraft_lengths, jit_host_state_get_bytes, jit_host_state_set_bytes,
};
use super::super::state_store::{jit_gen_finish_preamble_init, jit_host_state_op};

/// Count of static call-sites targeting a specific `boajit` runtime helper function.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JitHelperCallStat {
    /// Symbolic Rust helper name (e.g., `jit_gen_table_set`, `jit_gen_concat`).
    pub symbol_name: String,
    /// Number of emitted call-sites referencing this helper.
    pub call_sites: usize,
}

macro_rules! helper_entry {
    ($fn_ident:ident) => {
        ($fn_ident as *const () as usize, stringify!($fn_ident))
    };
}

static KNOWN_HELPER_MAP: LazyLock<HashMap<usize, &'static str>> = LazyLock::new(|| {
    let raw: &[(usize, &'static str)] = &[
        helper_entry!(jit_gen_alloc_local_upval),
        helper_entry!(jit_gen_arith),
        helper_entry!(jit_gen_bit_patch_fast),
        helper_entry!(jit_gen_bitop),
        helper_entry!(jit_gen_box_int),
        helper_entry!(jit_gen_buf_get),
        helper_entry!(jit_gen_buf_patch_packed_inplace),
        helper_entry!(jit_gen_buf_set_byte),
        helper_entry!(jit_gen_buf_xor_u8_inplace),
        helper_entry!(jit_gen_bw_align_fast),
        helper_entry!(jit_gen_bw_finish_fast),
        helper_entry!(jit_gen_bw_new_fast),
        helper_entry!(jit_gen_bw_write_fast),
        helper_entry!(jit_gen_builtin_call),
        helper_entry!(jit_gen_builtin_call_reg),
        helper_entry!(jit_gen_call),
        helper_entry!(jit_gen_call_reg),
        helper_entry!(jit_gen_close_var),
        helper_entry!(jit_gen_closure_new),
        helper_entry!(jit_gen_cmp),
        helper_entry!(jit_gen_concat),
        helper_entry!(jit_gen_concat_inplace),
        helper_entry!(jit_gen_concat2_inplace),
        helper_entry!(jit_gen_concat3),
        helper_entry!(jit_gen_concat4),
        helper_entry!(jit_gen_crc32_fast),
        helper_entry!(jit_gen_extract_idents_fast),
        helper_entry!(jit_gen_f64_cos),
        helper_entry!(jit_gen_f64_exp),
        helper_entry!(jit_gen_f64_sin),
        helper_entry!(jit_gen_f64_tan),
        helper_entry!(jit_gen_finish_preamble_init),
        helper_entry!(jit_gen_forprep),
        helper_entry!(jit_gen_get_arg),
        helper_entry!(jit_gen_get_buf),
        helper_entry!(jit_gen_get_global_env),
        helper_entry!(jit_gen_get_multi_ret),
        helper_entry!(jit_gen_grammar_expand_fast),
        helper_entry!(jit_gen_iter_init),
        helper_entry!(jit_gen_iter_next),
        helper_entry!(jit_gen_lex_fast),
        helper_entry!(jit_gen_patch_packed_int_fast),
        helper_entry!(jit_gen_pcall),
        helper_entry!(jit_gen_pick_fast),
        helper_entry!(jit_gen_remap_idents_fast),
        helper_entry!(jit_gen_prepend_multi_ret),
        helper_entry!(jit_gen_push_arg),
        helper_entry!(jit_gen_push_multi_ret),
        helper_entry!(jit_gen_set_buf),
        helper_entry!(jit_gen_set_ir_return),
        helper_entry!(jit_gen_setmetatable),
        helper_entry!(jit_gen_splice_fast),
        helper_entry!(jit_gen_static_table_new),
        helper_entry!(jit_gen_str_eq_const),
        helper_entry!(jit_gen_table_append_multirets),
        helper_entry!(jit_gen_table_append_one),
        helper_entry!(jit_gen_table_append_varargs),
        helper_entry!(jit_gen_table_get),
        helper_entry!(jit_gen_table_get_const_str),
        helper_entry!(jit_gen_table_new),
        helper_entry!(jit_gen_table_new_arr_map1),
        helper_entry!(jit_gen_table_new_arr_small),
        helper_entry!(jit_gen_table_new_map1),
        helper_entry!(jit_gen_table_new_map2),
        helper_entry!(jit_gen_table_new_map2_mt),
        helper_entry!(jit_gen_table_new_map3),
        helper_entry!(jit_gen_table_new_map4),
        helper_entry!(jit_gen_table_new_with_cap),
        helper_entry!(jit_gen_table_prealloc_array),
        helper_entry!(jit_gen_table_push4),
        helper_entry!(jit_gen_table_reserve_nil_array),
        helper_entry!(jit_gen_table_set),
        helper_entry!(jit_gen_table_set_const_str),
        helper_entry!(jit_gen_unary),
        helper_entry!(jit_gen_unwind_upval_trail),
        helper_entry!(jit_gen_upval_get),
        helper_entry!(jit_gen_upval_set),
        helper_entry!(jit_gen_vararg_first),
        helper_entry!(jit_gen_w_begin_chunk_fast),
        helper_entry!(jit_gen_w_bytes_fast),
        helper_entry!(jit_gen_w_end_chunk_fast),
        helper_entry!(jit_gen_w_finish_fast),
        helper_entry!(jit_gen_w_finish_to_buf_fast),
        helper_entry!(jit_gen_w_new_fast),
        helper_entry!(jit_gen_xor_u8_fast),
        helper_entry!(jit_host_adler32_range),
        helper_entry!(jit_host_append_const),
        helper_entry!(jit_host_append_donor_slice),
        helper_entry!(jit_host_append_dyn),
        helper_entry!(jit_host_append_packed_int),
        helper_entry!(jit_host_append_rand_bytes),
        helper_entry!(jit_host_append_snippet),
        helper_entry!(jit_host_bit_patch_buf),
        helper_entry!(jit_host_buf_find),
        helper_entry!(jit_host_clamp_max_size),
        helper_entry!(jit_host_crc32_range),
        helper_entry!(jit_host_dyn_adler32_range),
        helper_entry!(jit_host_dyn_append_buf_sub1),
        helper_entry!(jit_host_dyn_append_byte),
        helper_entry!(jit_host_dyn_append_const),
        helper_entry!(jit_host_dyn_append_donor_slice),
        helper_entry!(jit_host_dyn_append_dyn),
        helper_entry!(jit_host_dyn_append_dyn_sub1),
        helper_entry!(jit_host_dyn_append_int_dec),
        helper_entry!(jit_host_dyn_append_leb128),
        helper_entry!(jit_host_dyn_append_pool_item),
        helper_entry!(jit_host_dyn_append_quoted),
        helper_entry!(jit_host_dyn_append_rand_bytes),
        helper_entry!(jit_host_dyn_append_tuple_item),
        helper_entry!(jit_host_dyn_clear),
        helper_entry!(jit_host_dyn_crc32_range),
        helper_entry!(jit_host_dyn_get_byte1),
        helper_entry!(jit_host_dyn_gsub_plain),
        helper_entry!(jit_host_dyn_havoc_range),
        helper_entry!(jit_host_dyn_kraft_lengths),
        helper_entry!(jit_host_dyn_len),
        helper_entry!(jit_host_dyn_patch_from_buf),
        helper_entry!(jit_host_dyn_splice_from_buf),
        helper_entry!(jit_host_int_list_clear),
        helper_entry!(jit_host_int_list_get1),
        helper_entry!(jit_host_int_list_len),
        helper_entry!(jit_host_int_list_push),
        helper_entry!(jit_host_patch_const),
        helper_entry!(jit_host_patch_dyn),
        helper_entry!(jit_host_patch_packed_int),
        helper_entry!(jit_host_patch_rand_bytes),
        helper_entry!(jit_host_set_const),
        helper_entry!(jit_host_set_dyn),
        helper_entry!(jit_host_slice_buf),
        helper_entry!(jit_host_splice_const),
        helper_entry!(jit_host_splice_donor),
        helper_entry!(jit_host_splice_dyn),
        helper_entry!(jit_host_state_get_bytes),
        helper_entry!(jit_host_state_op),
        helper_entry!(jit_host_state_set_bytes),
    ];
    raw.iter().copied().collect()
});

fn parse_clean_u64_token(tok: &str, radix: u32) -> Option<u64> {
    let mut val = 0u64;
    let mut saw_digit = false;
    for b in tok.bytes() {
        if b == b'_' {
            continue;
        }
        let d = (b as char).to_digit(radix)?;
        saw_digit = true;
        val = val.checked_mul(u64::from(radix))?.checked_add(u64::from(d))?;
    }
    saw_digit.then_some(val)
}

fn find_inline_helper_on_line(
    line: &str,
    map: &HashMap<usize, &'static str>,
) -> Option<&'static str> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let prev_ident = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if !prev_ident {
            if i + 2 < bytes.len()
                && bytes[i] == b'0'
                && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
            {
                let start = i + 2;
                let mut end = start;
                while end < bytes.len() && (bytes[end].is_ascii_hexdigit() || bytes[end] == b'_') {
                    end += 1;
                }
                if let Some(v) = parse_clean_u64_token(&line[start..end], 16) {
                    if let Some(&sym) = map.get(&(v as usize)) {
                        return Some(sym);
                    }
                }
                i = end;
                continue;
            }
            let neg = bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
            if neg || bytes[i].is_ascii_digit() {
                let start = if neg { i + 1 } else { i };
                let mut end = start;
                while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == b'_') {
                    end += 1;
                }
                if let Some(mag) = parse_clean_u64_token(&line[start..end], 10) {
                    let v = if neg { (0u64).wrapping_sub(mag) } else { mag };
                    if let Some(&sym) = map.get(&(v as usize)) {
                        return Some(sym);
                    }
                }
                i = end;
                continue;
            }
        }
        i += 1;
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArmWideMovOp {
    MovZ,
    MovN,
    MovK,
}

fn parse_arm64_reg_idx(s: &str) -> Option<usize> {
    match s {
        "fp" => Some(29),
        "lr" => Some(30),
        _ => s.strip_prefix('x')?.parse::<usize>().ok().filter(|&r| r < 32),
    }
}

fn parse_arm64_wide_mov(line: &str) -> Option<(ArmWideMovOp, usize, usize, u64, u32)> {
    let trimmed = line.trim();
    let (op, rest) = if let Some(r) = trimmed.strip_prefix("movz ") {
        (ArmWideMovOp::MovZ, r)
    } else if let Some(r) = trimmed.strip_prefix("movn ") {
        (ArmWideMovOp::MovN, r)
    } else {
        (ArmWideMovOp::MovK, trimmed.strip_prefix("movk ")?)
    };
    let mut parts = rest.split(',').map(str::trim);
    let rd = parse_arm64_reg_idx(parts.next()?)?;
    let second = parts.next()?;
    let (rn, imm_tok) = if second.starts_with('#') {
        (rd, second)
    } else {
        (parse_arm64_reg_idx(second)?, parts.next()?)
    };
    let imm_str = imm_tok.strip_prefix('#')?;
    let imm = if let Some(hex) = imm_str.strip_prefix("0x").or_else(|| imm_str.strip_prefix("0X")) {
        parse_clean_u64_token(hex, 16)?
    } else {
        parse_clean_u64_token(imm_str, 10)?
    };
    let shift = if let Some(lsl_part) = parts.next() {
        let lower_lsl = lsl_part.to_ascii_lowercase();
        let s = lower_lsl.strip_prefix("lsl")?.trim().strip_prefix('#')?;
        s.parse::<u32>().ok().filter(|&sh| sh == 0 || sh == 16 || sh == 32 || sh == 48)?
    } else {
        0
    };
    Some((op, rd, rn, imm & 0xFFFF, shift))
}

/// Annotate raw 64-bit runtime-helper addresses in Cranelift VCode (`x86_64` immediate or
/// `aarch64` `movz`/`movk` wide-move sequences) or CLIF text with symbolic helper names
/// (`; helper: <name>`) and return sorted call-site counts.
#[must_use]
pub fn symbolize_disasm_and_count_helpers(raw_text: &str) -> (String, Vec<JitHelperCallStat>) {
    let map = &*KNOWN_HELPER_MAP;
    let lines: Vec<&str> = raw_text.lines().collect();
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut annotated = String::with_capacity(raw_text.len() + 256);
    let mut arm_reg_imms = [0u64; 32];

    for (line_idx, &line) in lines.iter().enumerate() {
        if line_idx > 0 {
            annotated.push('\n');
        }
        annotated.push_str(line);
        let trimmed = line.trim();
        if trimmed.ends_with(':') || trimmed.starts_with("block") {
            arm_reg_imms = [0u64; 32];
        }
        let mut matched_on_line = find_inline_helper_on_line(line, map);
        if matched_on_line.is_none() {
            if let Some((op, rd, rn, imm16, shift)) = parse_arm64_wide_mov(line) {
                arm_reg_imms[rd] = match op {
                    ArmWideMovOp::MovZ => imm16 << shift,
                    ArmWideMovOp::MovN => !(imm16 << shift),
                    ArmWideMovOp::MovK => {
                        (arm_reg_imms[rn] & !(0xFFFFu64 << shift)) | (imm16 << shift)
                    }
                };
                let next_continues = lines
                    .get(line_idx + 1)
                    .and_then(|nl| parse_arm64_wide_mov(nl))
                    .is_some_and(|(nop, _, nrn, _, _)| nop == ArmWideMovOp::MovK && nrn == rd);
                if !next_continues {
                    if let Some(&sym) = map.get(&(arm_reg_imms[rd] as usize)) {
                        matched_on_line = Some(sym);
                        arm_reg_imms[rd] = 0;
                    }
                }
            }
        }
        if let Some(sym) = matched_on_line {
            *counts.entry(sym).or_insert(0) += 1;
            annotated.push_str(" ; helper: ");
            annotated.push_str(sym);
        }
    }

    let mut stats: Vec<JitHelperCallStat> = counts
        .into_iter()
        .map(|(name, call_sites)| JitHelperCallStat { symbol_name: name.to_string(), call_sites })
        .collect();
    stats.sort_by(|a, b| {
        b.call_sites.cmp(&a.call_sites).then_with(|| a.symbol_name.cmp(&b.symbol_name))
    });
    (annotated, stats)
}
