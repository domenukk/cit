//! Target-agnostic structural intrinsics (`luafl.find_random`, `luafl.find_balanced`,
//! `luafl.find_top_level`, `luafl.bit_read`, `luafl.bit_patch`, `luafl.pack_leb128`,
//! `luafl.u64_leb128`) and compile-time `require("<lib>")` module inlining for
//! `LuaMutatorLowerer`.

use super::lua_lower::{LocalFuncDef, LuaMutatorLowerer, SymbolState};
use super::lua_parser::{LuaAstExpr, LuaAstStmt};
pub use super::lua_pattern::{
    expand_lua_requires, is_safe_lua_module_name, lua_bit_patch_slice, lua_bit_read,
    lua_find_balanced, lua_find_random, lua_find_random_in_range, lua_find_random_multi,
    lua_find_random_multi_in_range, lua_find_top_level, lua_pack_leb128_into, lua_str_find_multi,
    lua_u64_leb128, LuaMultiFindSpan, MAX_PATTERN_CAPS,
};
use super::{JitMutatorError, MutatorExpr, MutatorStmt};

/// Mode tag in `packed_needle` (`bits 24..31` of `needle_idx`) for `luafl.find_random`.
pub const FIND_MODE_RANDOM: u32 = 1;
/// Mode tag in `packed_needle` (`bits 24..31` of `needle_idx`) for `luafl.find_balanced`.
pub const FIND_MODE_BALANCED: u32 = 2;
/// Mode tag in `packed_needle` (`bits 24..31` of `needle_idx`) for `luafl.find_top_level`.
pub const FIND_MODE_TOP_LEVEL: u32 = 3;
/// Mode tag in `packed_needle` (`bits 24..31` of `needle_idx`) for `luafl.bit_read`.
pub const FIND_MODE_BIT_READ: u32 = 4;
/// Mode tag in `packed_needle` (`bits 24..31` of `needle_idx`) for `luafl.u64_leb128` value.
pub const FIND_MODE_U64_LEB128_VAL: u32 = 5;
/// Mode tag in `packed_needle` (`bits 24..31` of `needle_idx`) for `luafl.u64_leb128` next offset.
pub const FIND_MODE_U64_LEB128_NEXT: u32 = 6;
/// Mode tag in `packed_needle` (`bits 24..31` of `needle_idx`) for slice-bounded `luafl.find_random(buf, pat, init, end_pos)`.
pub const FIND_MODE_RANDOM_SLICE: u32 = 7;
/// Mode tag in `packed_needle` (`bits 24..31` of `needle_idx`) retrieving the `next_offset` produced by the preceding `FIND_MODE_U64_LEB128_VAL` call without re-decoding or re-evaluating arguments.
pub(crate) const FIND_MODE_U64_LEB128_LAST_NEXT: u32 = 8;

pub(super) use super::lua_guard_fold::{branch_ends_with_return, fold_early_guard_returns};

/// Sample a complete un-chopped donor testcase from `donors` starting at byte 0, optionally
/// capped at `max_len` bytes (`65,536` when omitted).
#[inline]
#[must_use]
pub fn sample_donor_full<'a>(
    seed: &mut u64,
    donors: &'a [Vec<u8>],
    max_len: Option<i64>,
) -> &'a [u8] {
    let cap = max_len.map_or(65_536usize, |m| m.clamp(0, 65_536) as usize);
    if cap == 0 || donors.is_empty() {
        return &[];
    }
    let d_idx = super::host_helpers::rand_below_usize(seed, donors.len());
    let donor = &donors[d_idx];
    &donor[..donor.len().min(cap)]
}

impl LuaMutatorLowerer {
    pub(super) fn extract_single_byte_arg(
        &mut self,
        arg: &LuaAstExpr,
    ) -> Result<u8, JitMutatorError> {
        if let Some(bytes) = self.extract_const_bytes(arg)? {
            if let Some(&b) = bytes.first() {
                return Ok(b);
            }
        }
        if let LuaAstExpr::Int(v) = arg {
            return Ok((*v & 0xff) as u8);
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "expected constant byte or 1-char string delimiter argument, got {arg:?}"
        )))
    }

    fn resolve_find_random_needle(
        &mut self,
        pat_arg: &LuaAstExpr,
        out_opt: &mut Option<&mut Vec<MutatorStmt>>,
    ) -> Result<(bool, u32), JitMutatorError> {
        if let Some(bytes) = self.extract_const_bytes(pat_arg)? {
            Ok((false, self.intern_const(bytes)))
        } else if let LuaAstExpr::Ident(pname) = pat_arg {
            if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(pname)?.cloned() {
                Ok((true, slot))
            } else {
                Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported luafl.find_random pattern variable '{pname}'"
                )))
            }
        } else if let Some(out_vec) = out_opt.as_deref_mut() {
            if self.is_dyn_bytes_expr(pat_arg) {
                let slot = self.alloc_dyn_bytes_slot();
                self.lower_dyn_bytes_into(slot, pat_arg, out_vec)?;
                Ok((true, slot))
            } else {
                Err(JitMutatorError::UnsupportedConstruct(
                    "unsupported luafl.find_random pattern".to_string(),
                ))
            }
        } else {
            Err(JitMutatorError::UnsupportedConstruct(
                "unsupported inline luafl.find_random pattern".to_string(),
            ))
        }
    }

    pub(super) fn emit_intrinsic_find_expr(
        &mut self,
        cname: &str,
        args: &[LuaAstExpr],
        cap_slot: Option<u32>,
        out: Option<&mut Vec<MutatorStmt>>,
    ) -> Result<MutatorExpr, JitMutatorError> {
        let mut out_opt = out;
        match cname {
            "luafl.find_random" if args.len() >= 2 => {
                let haystack_dyn_slot =
                    self.resolve_str_find_haystack_slot(&args[0], out_opt.as_deref_mut())?;
                let (needle_is_dyn, raw_idx) =
                    self.resolve_find_random_needle(&args[1], &mut out_opt)?;
                let init_1based = match args.get(2) {
                    Some(ia) => self.lower_expr(ia)?,
                    None => MutatorExpr::Const(1),
                };
                let (mode_tag, packed_init, plain) = match args.get(3) {
                    Some(LuaAstExpr::Bool(b)) => (FIND_MODE_RANDOM, init_1based, *b),
                    Some(end_arg) => {
                        let end_e = self.lower_expr(end_arg)?;
                        let plain_flag = matches!(args.get(4), Some(LuaAstExpr::Bool(true)));
                        let hi =
                            MutatorExpr::Shl(Box::new(end_e), Box::new(MutatorExpr::Const(32)));
                        let lo = MutatorExpr::BitAnd(
                            Box::new(init_1based),
                            Box::new(MutatorExpr::Const(0xffff_ffff)),
                        );
                        (
                            FIND_MODE_RANDOM_SLICE,
                            MutatorExpr::BitOr(Box::new(hi), Box::new(lo)),
                            plain_flag,
                        )
                    }
                    None => (FIND_MODE_RANDOM, init_1based, false),
                };
                Ok(MutatorExpr::BufFind {
                    haystack_dyn_slot,
                    needle_is_dyn,
                    needle_idx: (mode_tag << 24) | (raw_idx & 0x00ff_ffff),
                    init: Box::new(packed_init),
                    plain,
                    cap_slot,
                })
            }
            "luafl.find_balanced" if args.len() >= 3 => {
                let haystack_dyn_slot =
                    self.resolve_str_find_haystack_slot(&args[0], out_opt.as_deref_mut())?;
                let open_b = self.extract_single_byte_arg(&args[1])?;
                let close_b = self.extract_single_byte_arg(&args[2])?;
                let (init_expr, has_explicit_start) = match args.get(3) {
                    Some(sa) => (self.lower_expr(sa)?, true),
                    None => (MutatorExpr::Const(1), false),
                };
                let raw_idx = ((u32::from(open_b)) << 8) | u32::from(close_b);
                Ok(MutatorExpr::BufFind {
                    haystack_dyn_slot,
                    needle_is_dyn: false,
                    needle_idx: (FIND_MODE_BALANCED << 24) | raw_idx,
                    init: Box::new(init_expr),
                    plain: has_explicit_start,
                    cap_slot,
                })
            }
            "luafl.find_top_level" if args.len() >= 2 => {
                let haystack_dyn_slot = self.resolve_str_find_haystack_slot(&args[0], out_opt)?;
                let sep_b = self.extract_single_byte_arg(&args[1])?;
                let (init_expr, has_explicit_start) = match args.get(2) {
                    Some(sa) => (self.lower_expr(sa)?, true),
                    None => (MutatorExpr::Const(1), false),
                };
                Ok(MutatorExpr::BufFind {
                    haystack_dyn_slot,
                    needle_is_dyn: false,
                    needle_idx: (FIND_MODE_TOP_LEVEL << 24) | u32::from(sep_b),
                    init: Box::new(init_expr),
                    plain: has_explicit_start,
                    cap_slot: None,
                })
            }
            _ => Err(JitMutatorError::UnsupportedConstruct(format!(
                "unknown find intrinsic '{cname}'"
            ))),
        }
    }

    pub(super) fn lower_bit_read_call(
        &mut self,
        args: &[LuaAstExpr],
    ) -> Result<MutatorExpr, JitMutatorError> {
        let bit_off = self.lower_expr(&args[1])?;
        let bit_width = self.lower_expr(&args[2])?;
        self.lower_bit_read_with_exprs(&args[0], bit_off, bit_width)
    }

    pub(super) fn lower_bit_read_with_exprs(
        &mut self,
        haystack_arg: &LuaAstExpr,
        bit_off: MutatorExpr,
        bit_width: MutatorExpr,
    ) -> Result<MutatorExpr, JitMutatorError> {
        let haystack_dyn_slot = self.resolve_str_find_haystack_slot(haystack_arg, None)?;
        let clamped_w = MutatorExpr::Select {
            cond: Box::new(MutatorExpr::CmpLe(
                Box::new(bit_width.clone()),
                Box::new(MutatorExpr::Const(0)),
            )),
            then_val: Box::new(MutatorExpr::Const(0)),
            else_val: Box::new(MutatorExpr::Select {
                cond: Box::new(MutatorExpr::CmpGt(
                    Box::new(bit_width.clone()),
                    Box::new(MutatorExpr::Const(64)),
                )),
                then_val: Box::new(MutatorExpr::Const(64)),
                else_val: Box::new(bit_width),
            }),
        };
        let off_in_range = MutatorExpr::BitAnd(
            Box::new(MutatorExpr::CmpGe(
                Box::new(bit_off.clone()),
                Box::new(MutatorExpr::Const(0)),
            )),
            Box::new(MutatorExpr::CmpLt(
                Box::new(bit_off.clone()),
                Box::new(MutatorExpr::Const(1i64 << 47)),
            )),
        );
        let safe_off = MutatorExpr::Select {
            cond: Box::new(off_in_range),
            then_val: Box::new(bit_off),
            else_val: Box::new(MutatorExpr::Const(-1)),
        };
        let packed_init = MutatorExpr::BitOr(
            Box::new(MutatorExpr::Shl(Box::new(safe_off), Box::new(MutatorExpr::Const(16)))),
            Box::new(clamped_w),
        );
        Ok(MutatorExpr::BufFind {
            haystack_dyn_slot,
            needle_is_dyn: false,
            needle_idx: FIND_MODE_BIT_READ << 24,
            init: Box::new(packed_init),
            plain: true,
            cap_slot: None,
        })
    }

    pub(super) fn emit_bit_patch_with_next_off(
        &mut self,
        args: &[LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<MutatorExpr, JitMutatorError> {
        let (off_var, w_var) = (self.alloc_anon_var(), self.alloc_anon_var());
        let (off_e, w_e, val_e) =
            (self.lower_expr(&args[1])?, self.lower_expr(&args[2])?, self.lower_expr(&args[3])?);
        self.flush_pending_stmts(out);
        out.push(MutatorStmt::AssignVar { var: off_var, expr: off_e });
        out.push(MutatorStmt::AssignVar { var: w_var, expr: w_e });
        out.push(MutatorStmt::BitPatchBuf {
            bit_offset: MutatorExpr::Var(off_var),
            bit_width: MutatorExpr::Var(w_var),
            value: val_e,
        });
        self.record_buf_mutation();
        Ok(MutatorExpr::Add(Box::new(MutatorExpr::Var(off_var)), Box::new(MutatorExpr::Var(w_var))))
    }

    pub(super) fn try_lower_bit_stream_local(
        &mut self,
        cname: &str,
        cargs: &[LuaAstExpr],
        names: &[String],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        if (cname == "luafl.bit_read" || cname == "boajit.bit_read")
            && cargs.len() == 3
            && self.can_str_find_haystack(&cargs[0])?
        {
            let (off_var, w_var) = (self.alloc_anon_var(), self.alloc_anon_var());
            let (off_e, w_e) = (self.lower_expr(&cargs[1])?, self.lower_expr(&cargs[2])?);
            self.flush_pending_stmts(out);
            out.push(MutatorStmt::AssignVar { var: off_var, expr: off_e });
            out.push(MutatorStmt::AssignVar { var: w_var, expr: w_e });
            let val_expr = self.lower_bit_read_with_exprs(
                &cargs[0],
                MutatorExpr::Var(off_var),
                MutatorExpr::Var(w_var),
            )?;
            self.flush_pending_stmts(out);
            let v_vid = self.bind_fresh_local_var(&names[0]);
            out.push(MutatorStmt::AssignVar { var: v_vid, expr: val_expr });
            if let Some(next_name) = names.get(1) {
                let next_expr = MutatorExpr::Add(
                    Box::new(MutatorExpr::Var(off_var)),
                    Box::new(MutatorExpr::Var(w_var)),
                );
                let n_vid = self.bind_fresh_local_var(next_name);
                out.push(MutatorStmt::AssignVar { var: n_vid, expr: next_expr });
            }
            return Ok(true);
        }
        if (cname == "luafl.bit_patch" || cname == "boajit.bit_patch")
            && cargs.len() == 4
            && self.is_buf_expr(&cargs[0])
            && names.len() == 2
        {
            let next_off = self.emit_bit_patch_with_next_off(cargs, out)?;
            self.buf_aliases.insert(names[0].clone());
            let n_vid = self.bind_fresh_local_var(&names[1]);
            out.push(MutatorStmt::AssignVar { var: n_vid, expr: next_off });
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn try_lower_bit_stream_assign(
        &mut self,
        cname: &str,
        cargs: &[LuaAstExpr],
        targets: &[LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        if (cname == "luafl.bit_read" || cname == "boajit.bit_read")
            && cargs.len() == 3
            && self.can_str_find_haystack(&cargs[0])?
        {
            let (off_var, w_var) = (self.alloc_anon_var(), self.alloc_anon_var());
            let (off_e, w_e) = (self.lower_expr(&cargs[1])?, self.lower_expr(&cargs[2])?);
            self.flush_pending_stmts(out);
            out.push(MutatorStmt::AssignVar { var: off_var, expr: off_e });
            out.push(MutatorStmt::AssignVar { var: w_var, expr: w_e });
            let val_expr = self.lower_bit_read_with_exprs(
                &cargs[0],
                MutatorExpr::Var(off_var),
                MutatorExpr::Var(w_var),
            )?;
            self.flush_pending_stmts(out);
            let LuaAstExpr::Ident(v_name) = &targets[0] else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "non-identifier target in luafl.bit_read assignment",
                )));
            };
            let v_sym = self.lookup_assign_symbol(v_name)?;
            self.assign_symbol_scalar(v_sym, val_expr, out)?;
            if let Some(LuaAstExpr::Ident(n_name)) = targets.get(1) {
                let next_expr = MutatorExpr::Add(
                    Box::new(MutatorExpr::Var(off_var)),
                    Box::new(MutatorExpr::Var(w_var)),
                );
                let n_sym = self.lookup_assign_symbol(n_name)?;
                self.assign_symbol_scalar(n_sym, next_expr, out)?;
            }
            return Ok(true);
        }
        if (cname == "luafl.bit_patch" || cname == "boajit.bit_patch")
            && cargs.len() == 4
            && self.is_buf_expr(&cargs[0])
            && targets.len() == 2
            && self.is_buf_expr(&targets[0])
        {
            let LuaAstExpr::Ident(n_name) = &targets[1] else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "non-identifier target in luafl.bit_patch assignment",
                )));
            };
            let next_off = self.emit_bit_patch_with_next_off(cargs, out)?;
            let n_sym = self.lookup_assign_symbol(n_name)?;
            self.assign_symbol_scalar(n_sym, next_off, out)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn lower_u64_leb128_call(
        &mut self,
        args: &[LuaAstExpr],
        mode: u32,
    ) -> Result<MutatorExpr, JitMutatorError> {
        let haystack_dyn_slot = self.resolve_str_find_haystack_slot(&args[0], None)?;
        let off = match args.get(1) {
            Some(a) => self.lower_expr(a)?,
            None => MutatorExpr::Const(1),
        };
        Ok(MutatorExpr::BufFind {
            haystack_dyn_slot,
            needle_is_dyn: false,
            needle_idx: mode << 24,
            init: Box::new(off),
            plain: true,
            cap_slot: None,
        })
    }

    pub(super) fn emit_in_place_bit_patch(
        &mut self,
        bit_off_ast: &LuaAstExpr,
        bit_width_ast: &LuaAstExpr,
        val_ast: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let bit_offset = self.lower_expr(bit_off_ast)?;
        let bit_width = self.lower_expr(bit_width_ast)?;
        let value = self.lower_expr(val_ast)?;
        self.flush_pending_stmts(out);
        out.push(MutatorStmt::BitPatchBuf { bit_offset, bit_width, value });
        Ok(())
    }

    pub(super) fn lower_pack_leb128_append(
        &mut self,
        dst_slot: u32,
        val_ast: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let value = self.lower_expr(val_ast)?;
        self.flush_pending_stmts(out);
        out.push(MutatorStmt::DynBytesAppendLeb128 { slot: dst_slot, value });
        Ok(())
    }

    pub(super) fn is_dyn_bytes_func_call(&self, expr: &LuaAstExpr) -> bool {
        let LuaAstExpr::Call { callee, method: None, .. } = expr else {
            return false;
        };
        let LuaAstExpr::Ident(fname) = &**callee else {
            return false;
        };
        if self.inlining_funcs.contains(fname) {
            return false;
        }
        let Some(def) = self.get_local_func(fname) else {
            return false;
        };
        let folded = fold_early_guard_returns(&def.body);
        self.stmt_tail_returns_dyn_bytes(&folded, &folded)
    }

    fn ident_is_scalar_find_pos(&self, all_stmts: &[LuaAstStmt], name: &str) -> bool {
        for s in all_stmts {
            if let LuaAstStmt::Local { names, inits } = s {
                if inits.len() == 1
                    && (names.first().is_some_and(|n| n == name)
                        || names.get(1).is_some_and(|n| n == name))
                {
                    match &inits[0] {
                        LuaAstExpr::Int(_) | LuaAstExpr::Bool(_) | LuaAstExpr::Unary { .. } => {
                            return true;
                        }
                        LuaAstExpr::Binary { op, .. }
                            if !matches!(
                                op,
                                super::lua_parser::LuaTok::Concat
                                    | super::lua_parser::LuaTok::KwAnd
                                    | super::lua_parser::LuaTok::KwOr
                            ) =>
                        {
                            return true;
                        }
                        _ => {}
                    }
                    if let Ok((cname, _)) = self.resolve_call(&inits[0]) {
                        if matches!(
                            cname.as_str(),
                            "luafl.find_top_level"
                                | "luafl.find_random"
                                | "luafl.find_balanced"
                                | "string.find"
                                | "buf:find"
                                | "luafl.u64_leb128"
                                | "luafl.bit_read"
                                | "string.byte"
                                | "buf:byte"
                                | "string.len"
                                | "buf:len"
                                | "string.unpack"
                                | "luafl.u16_be"
                                | "luafl.u16_le"
                                | "luafl.u32_be"
                                | "luafl.u32_le"
                                | "luafl.rand_below"
                                | "boajit.rand_below"
                                | "luafl.crc32"
                                | "luafl.adler32"
                                | "tonumber"
                        ) || cname.starts_with("math.")
                            || cname.starts_with("bit32.")
                        {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn stmt_tail_returns_dyn_bytes(&self, stmts: &[LuaAstStmt], all_stmts: &[LuaAstStmt]) -> bool {
        match stmts.last() {
            Some(LuaAstStmt::Return(Some(e))) => {
                if self.is_buf_expr(e) {
                    return false;
                }
                if let LuaAstExpr::Call { .. } = e {
                    if let Ok((cname, _)) = self.resolve_call(e) {
                        if matches!(
                            cname.as_str(),
                            "luafl.splice"
                                | "boajit.splice"
                                | "luafl.patch"
                                | "boajit.patch"
                                | "luafl.xor_u8"
                                | "boajit.xor_u8"
                                | "luafl.bit_patch"
                                | "boajit.bit_patch"
                                | "luafl.bit_read"
                                | "boajit.bit_read"
                                | "luafl.u64_leb128"
                                | "boajit.u64_leb128"
                                | "luafl.find_top_level"
                                | "luafl.find_random"
                                | "luafl.find_balanced"
                                | "string.find"
                                | "buf:find"
                                | "string.byte"
                                | "buf:byte"
                                | "string.len"
                                | "buf:len"
                                | "string.unpack"
                                | "luafl.u16_be"
                                | "luafl.u16_le"
                                | "luafl.u32_be"
                                | "luafl.u32_le"
                                | "luafl.rand_below"
                                | "boajit.rand_below"
                                | "luafl.crc32"
                                | "luafl.adler32"
                                | "tonumber"
                        ) || cname.starts_with("math.")
                            || cname.starts_with("bit32.")
                        {
                            return false;
                        }
                    }
                }
                match e {
                    LuaAstExpr::Int(_)
                    | LuaAstExpr::Bool(_)
                    | LuaAstExpr::Nil
                    | LuaAstExpr::Unary { .. } => false,
                    LuaAstExpr::Ident(v) => !self.ident_is_scalar_find_pos(all_stmts, v),
                    LuaAstExpr::Binary { op, lhs, rhs } => match op {
                        super::lua_parser::LuaTok::Concat => true,
                        super::lua_parser::LuaTok::KwAnd => self.stmt_tail_returns_dyn_bytes(
                            &[LuaAstStmt::Return(Some((**rhs).clone()))],
                            all_stmts,
                        ),
                        super::lua_parser::LuaTok::KwOr => {
                            self.stmt_tail_returns_dyn_bytes(
                                &[LuaAstStmt::Return(Some((**lhs).clone()))],
                                all_stmts,
                            ) || self.stmt_tail_returns_dyn_bytes(
                                &[LuaAstStmt::Return(Some((**rhs).clone()))],
                                all_stmts,
                            )
                        }
                        _ => false,
                    },
                    _ => true,
                }
            }
            Some(LuaAstStmt::If { then_body, else_body, .. }) => {
                self.stmt_tail_returns_dyn_bytes(then_body, all_stmts)
                    || self.stmt_tail_returns_dyn_bytes(else_body, all_stmts)
            }
            _ => false,
        }
    }

    pub(super) fn lower_scalar_arg_with_stmts(
        &mut self,
        arg: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<MutatorExpr, JitMutatorError> {
        if let Some(mut rets) = self.eval_inlined_local_func_rets(arg, Some(1), false, out)? {
            return Ok(rets.remove(0));
        }
        self.lower_expr(arg)
    }

    pub(super) fn try_lower_inlined_dyn_bytes_func_call(
        &mut self,
        call_expr: &LuaAstExpr,
        dst_slot: u32,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        let LuaAstExpr::Call { callee, method: None, args } = call_expr else {
            return Ok(false);
        };
        let LuaAstExpr::Ident(fname) = &**callee else {
            return Ok(false);
        };
        let Some(LocalFuncDef { params, body, decl_scope }) = self.get_local_func(fname).cloned()
        else {
            return Ok(false);
        };
        if self.inlining_funcs.contains(fname)
            || body.is_empty()
            || self.inlined_calls >= super::lua_lower::MAX_INLINED_CALLS
        {
            return Ok(false);
        }
        self.inlined_calls += 1;
        let folded = fold_early_guard_returns(&body);
        if !branch_ends_with_return(&folded) {
            return Ok(false);
        }

        enum DynFuncArg {
            BufAlias,
            Slice(MutatorExpr, MutatorExpr),
            DynSlot(u32),
            Scalar(MutatorExpr),
        }

        let mut arg_bindings = Vec::with_capacity(params.len());
        for i in 0..params.len() {
            let binding = match args.get(i) {
                Some(arg) => {
                    if self.is_buf_expr(arg) {
                        DynFuncArg::BufAlias
                    } else if let Some((s, e)) = self.try_extract_buf_range(arg)? {
                        DynFuncArg::Slice(s, e)
                    } else if self.is_dyn_bytes_expr(arg) {
                        let slot = self.alloc_dyn_bytes_slot();
                        self.lower_dyn_bytes_into(slot, arg, out)?;
                        DynFuncArg::DynSlot(slot)
                    } else {
                        let sv = self.lower_expr(arg)?;
                        self.flush_pending_stmts(out);
                        DynFuncArg::Scalar(sv)
                    }
                }
                None => {
                    let slot = self.alloc_dyn_bytes_slot();
                    let const_idx = self.intern_const(b"1".to_vec());
                    out.push(MutatorStmt::DynBytesClear { slot });
                    out.push(MutatorStmt::DynBytesAppendConst { slot, const_idx });
                    DynFuncArg::DynSlot(slot)
                }
            };
            arg_bindings.push(binding);
        }

        self.inlining_funcs.insert(fname.clone());
        let caller_scope = self.snapshot_scope();
        let caller_buf_aliases = self.buf_aliases.clone();
        self.restore_scope(decl_scope);

        for (p, binding) in params.iter().zip(arg_bindings) {
            match binding {
                DynFuncArg::BufAlias => {
                    self.buf_aliases.insert(p.clone());
                }
                DynFuncArg::Slice(s, e) => {
                    self.buf_aliases.remove(p);
                    self.declare_local_slice_var(p, s, e, out)?;
                }
                DynFuncArg::DynSlot(slot) => {
                    self.buf_aliases.remove(p);
                    self.declare_symbol(p, SymbolState::DynBytes { slot });
                }
                DynFuncArg::Scalar(val) => {
                    self.buf_aliases.remove(p);
                    let vid = self.bind_fresh_local_var(p);
                    out.push(MutatorStmt::AssignVar { var: vid, expr: val });
                }
            }
        }

        let res = self.lower_dyn_bytes_func_tail(&folded, dst_slot, out);
        self.buf_aliases = caller_buf_aliases;
        self.restore_scope(caller_scope);
        self.inlining_funcs.remove(fname);
        res.map(|()| true)
    }

    fn lower_dyn_bytes_func_tail(
        &mut self,
        stmts: &[LuaAstStmt],
        dst_slot: u32,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let Some((last, prefix)) = stmts.split_last() else {
            return Err(JitMutatorError::UnsupportedConstruct(
                "empty helper branch in DynBytes function".to_string(),
            ));
        };
        for s in prefix {
            self.lower_stmt(s, out)?;
        }
        match last {
            LuaAstStmt::Return(Some(ret_e)) => self.lower_dyn_bytes_into(dst_slot, ret_e, out),
            LuaAstStmt::If { cond, then_body, else_body } => {
                let c = self.lower_cond_expr(cond)?;
                if !self.pending_cond_stmts.is_empty() {
                    out.append(&mut self.pending_cond_stmts);
                }
                let mut t_out = Vec::new();
                let snap_t = self.snapshot_scope();
                self.lower_dyn_bytes_func_tail(then_body, dst_slot, &mut t_out)?;
                self.restore_scope(snap_t);
                let mut e_out = Vec::new();
                let snap_e = self.snapshot_scope();
                self.lower_dyn_bytes_func_tail(else_body, dst_slot, &mut e_out)?;
                self.restore_scope(snap_e);
                out.push(MutatorStmt::If { cond: c, then_body: t_out, else_body: e_out });
                Ok(())
            }
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "expected return at end of DynBytes helper function, got {other:?}"
            ))),
        }
    }

    pub(super) fn lower_buf_return_func_tail(
        &mut self,
        stmts: &[LuaAstStmt],
        fname: &str,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let Some((last, prefix)) = stmts.split_last() else {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "empty branch in buffer helper '{fname}'"
            )));
        };
        for s in prefix {
            self.lower_stmt(s, out)?;
        }
        match last {
            LuaAstStmt::Return(Some(ret_e)) => {
                if !(self.is_buf_expr(ret_e) || self.try_lower_buf_mutation_rhs(ret_e, out)?) {
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "unsupported buffer return expression in '{fname}': {ret_e:?}"
                    )));
                }
                Ok(())
            }
            LuaAstStmt::ReturnMulti(es) if !es.is_empty() => {
                let ret_e = &es[0];
                if !(self.is_buf_expr(ret_e) || self.try_lower_buf_mutation_rhs(ret_e, out)?) {
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "unsupported buffer return expression in '{fname}': {ret_e:?}"
                    )));
                }
                Ok(())
            }
            LuaAstStmt::If { cond, then_body, else_body } => {
                let c = self.lower_cond_expr(cond)?;
                if !self.pending_cond_stmts.is_empty() {
                    out.append(&mut self.pending_cond_stmts);
                }
                let (mut t_out, mut e_out) = (Vec::new(), Vec::new());
                let snap_t = self.snapshot_scope();
                self.lower_buf_return_func_tail(then_body, fname, &mut t_out)?;
                self.restore_scope(snap_t);
                let snap_e = self.snapshot_scope();
                self.lower_buf_return_func_tail(else_body, fname, &mut e_out)?;
                self.restore_scope(snap_e);
                out.push(MutatorStmt::If { cond: c, then_body: t_out, else_body: e_out });
                Ok(())
            }
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "expected return at end of buffer helper '{fname}', got {other:?}"
            ))),
        }
    }

    pub(super) fn lower_scalar_return_func_tail(
        &mut self,
        stmts: &[LuaAstStmt],
        fname: &str,
        ret_vars: &[u32],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let Some((last, prefix)) = stmts.split_last() else {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "empty branch in scalar helper '{fname}'"
            )));
        };
        for s in prefix {
            self.lower_stmt(s, out)?;
        }
        match last {
            LuaAstStmt::Return(Some(ret_e)) if ret_vars.len() == 1 => {
                let expr = self.lower_expr(ret_e)?;
                if !self.pending_cond_stmts.is_empty() {
                    out.append(&mut self.pending_cond_stmts);
                }
                out.push(MutatorStmt::AssignVar { var: ret_vars[0], expr });
                Ok(())
            }
            LuaAstStmt::Return(Some(ret_e)) if ret_vars.len() >= 2 => {
                if ret_vars.len() == 2 {
                    if let Ok((cname, cargs)) = self.resolve_call(ret_e) {
                        if (cname == "luafl.bit_patch" || cname == "boajit.bit_patch")
                            && cargs.len() == 4
                            && self.is_buf_expr(&cargs[0])
                        {
                            let next_off = self.emit_bit_patch_with_next_off(&cargs, out)?;
                            out.push(MutatorStmt::AssignVar {
                                var: ret_vars[0],
                                expr: MutatorExpr::Const(0),
                            });
                            out.push(MutatorStmt::AssignVar { var: ret_vars[1], expr: next_off });
                            return Ok(());
                        }
                    }
                }
                if let Some(rets) =
                    self.eval_inlined_local_func_rets(ret_e, Some(ret_vars.len()), false, out)?
                {
                    for (&var, expr) in ret_vars.iter().zip(rets) {
                        out.push(MutatorStmt::AssignVar { var, expr });
                    }
                    return Ok(());
                }
                Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported multi-return tail call in helper '{fname}': {ret_e:?}"
                )))
            }
            LuaAstStmt::Return(None) if ret_vars.is_empty() => Ok(()),
            LuaAstStmt::ReturnMulti(es) if es.len() >= ret_vars.len() && !ret_vars.is_empty() => {
                for (&var, ast_e) in ret_vars.iter().zip(es.iter()) {
                    let expr = if self.is_buf_expr(ast_e) {
                        MutatorExpr::Const(0)
                    } else {
                        self.lower_expr(ast_e)?
                    };
                    if !self.pending_cond_stmts.is_empty() {
                        out.append(&mut self.pending_cond_stmts);
                    }
                    out.push(MutatorStmt::AssignVar { var, expr });
                }
                Ok(())
            }
            LuaAstStmt::If { cond, then_body, else_body } => {
                let c = self.lower_cond_expr(cond)?;
                if !self.pending_cond_stmts.is_empty() {
                    out.append(&mut self.pending_cond_stmts);
                }
                let mut t_out = Vec::new();
                let snap_t = self.snapshot_scope();
                self.lower_scalar_return_func_tail(then_body, fname, ret_vars, &mut t_out)?;
                self.restore_scope(snap_t);
                let mut e_out = Vec::new();
                let snap_e = self.snapshot_scope();
                self.lower_scalar_return_func_tail(else_body, fname, ret_vars, &mut e_out)?;
                self.restore_scope(snap_e);
                out.push(MutatorStmt::If { cond: c, then_body: t_out, else_body: e_out });
                Ok(())
            }
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported return tail in helper '{fname}': {other:?}"
            ))),
        }
    }

    pub(super) fn lower_string_pack_append(
        &mut self,
        dst_slot: u32,
        cargs: &[LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        use super::lua_pattern_ext::{
            parse_checked_pack_int_width, parse_decimal_opt, LUA_PACK_DEFAULT_INT_BYTES,
            LUA_PACK_INT_BYTES, LUA_PACK_INT_LIMIT_ERR, LUA_PACK_LONG_BYTES, LUA_PACK_NATIVE_BE,
        };
        let Some(fmt) = self.extract_const_bytes(&cargs[0])? else {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "non-constant format string in string.pack",
            )));
        };
        let mut is_be = LUA_PACK_NATIVE_BE;
        let mut i = 0usize;
        let mut arg_idx = 1usize;
        while i < fmt.len() {
            let ch = fmt[i];
            i += 1;
            match ch {
                b' ' => continue,
                b'>' => {
                    is_be = true;
                    continue;
                }
                b'<' => {
                    is_be = false;
                    continue;
                }
                b'=' => {
                    is_be = LUA_PACK_NATIVE_BE;
                    continue;
                }
                b'!' => {
                    if let Some(align) = parse_decimal_opt(&fmt, &mut i) {
                        if align == 0 || align > 16 {
                            let error_idx = self.intern_error(String::from(LUA_PACK_INT_LIMIT_ERR));
                            out.push(MutatorStmt::RaiseError { error_idx });
                            return Ok(());
                        }
                    }
                    continue;
                }
                b'x' => {
                    out.push(MutatorStmt::DynBytesAppendByte {
                        slot: dst_slot,
                        value: MutatorExpr::Const(0),
                    });
                    continue;
                }
                _ => {}
            }
            let width = match ch {
                b'B' | b'b' => 1usize,
                b'H' | b'h' => 2usize,
                b'L' | b'l' => LUA_PACK_LONG_BYTES,
                b'J' | b'j' => LUA_PACK_INT_BYTES,
                b'T' => core::mem::size_of::<usize>(),
                b'I' | b'i' => {
                    match parse_checked_pack_int_width(&fmt, &mut i, LUA_PACK_DEFAULT_INT_BYTES) {
                        Ok(w) if w <= 8 => w,
                        Ok(_) => {
                            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                                "string.pack width > 8 uses general tier",
                            )));
                        }
                        Err(msg) => {
                            let error_idx = self.intern_error(msg);
                            out.push(MutatorStmt::RaiseError { error_idx });
                            return Ok(());
                        }
                    }
                }
                other => {
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "unsupported format specifier '{}' in string.pack",
                        char::from(other)
                    )));
                }
            };
            let arg = cargs.get(arg_idx).ok_or_else(|| {
                JitMutatorError::UnsupportedConstruct(String::from(
                    "missing value argument in string.pack",
                ))
            })?;
            arg_idx += 1;
            let val = self.lower_expr(arg)?;
            self.flush_pending_stmts(out);
            let v_var = self.alloc_anon_var();
            out.push(MutatorStmt::AssignVar { var: v_var, expr: val });
            for b_idx in 0..width {
                let shift = if is_be { (width - 1 - b_idx) * 8 } else { b_idx * 8 };
                let byte_e = if shift == 0 {
                    MutatorExpr::Var(v_var)
                } else {
                    MutatorExpr::Ushr(
                        Box::new(MutatorExpr::Var(v_var)),
                        Box::new(MutatorExpr::Const(shift as i64)),
                    )
                };
                out.push(MutatorStmt::DynBytesAppendByte { slot: dst_slot, value: byte_e });
            }
        }
        Ok(())
    }

    pub(super) fn lower_string_rep_append(
        &mut self,
        dst_slot: u32,
        cargs: &[LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let src_slot = self.eval_arg_to_distinct_dyn_slot(&cargs[0], dst_slot, out)?;
        let raw_n = self.lower_expr(&cargs[1])?;
        self.flush_pending_stmts(out);
        let clamped_n = MutatorExpr::Select {
            cond: Box::new(MutatorExpr::CmpGt(
                Box::new(raw_n.clone()),
                Box::new(MutatorExpr::Const(4096)),
            )),
            then_val: Box::new(MutatorExpr::Const(4096)),
            else_val: Box::new(raw_n),
        };
        let sep_slot = if let Some(sep_arg) = cargs.get(2) {
            Some(self.eval_arg_to_distinct_dyn_slot(sep_arg, dst_slot, out)?)
        } else {
            None
        };
        let loop_var = self.alloc_anon_var();
        let mut body = Vec::new();
        if let Some(s_slot) = sep_slot {
            body.push(MutatorStmt::If {
                cond: MutatorExpr::CmpGt(
                    Box::new(MutatorExpr::Var(loop_var)),
                    Box::new(MutatorExpr::Const(1)),
                ),
                then_body: vec![MutatorStmt::DynBytesAppendDyn { dst_slot, src_slot: s_slot }],
                else_body: Vec::new(),
            });
        }
        body.push(MutatorStmt::DynBytesAppendDyn { dst_slot, src_slot });
        out.push(MutatorStmt::ForRange {
            var: loop_var,
            start: MutatorExpr::Const(1),
            end: clamped_n,
            step: MutatorExpr::Const(1),
            body,
        });
        Ok(())
    }

    pub(super) fn lower_string_reverse_append(
        &mut self,
        dst_slot: u32,
        arg: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let src_slot = self.eval_arg_to_distinct_dyn_slot(arg, dst_slot, out)?;
        let len_var = self.alloc_anon_var();
        out.push(MutatorStmt::AssignVar {
            var: len_var,
            expr: MutatorExpr::DynBytesLen { slot: src_slot },
        });
        let loop_var = self.alloc_anon_var();
        let rev_idx = MutatorExpr::Sub(
            Box::new(MutatorExpr::Add(
                Box::new(MutatorExpr::Var(len_var)),
                Box::new(MutatorExpr::Const(1)),
            )),
            Box::new(MutatorExpr::Var(loop_var)),
        );
        out.push(MutatorStmt::ForRange {
            var: loop_var,
            start: MutatorExpr::Const(1),
            end: MutatorExpr::Var(len_var),
            step: MutatorExpr::Const(1),
            body: vec![MutatorStmt::DynBytesAppendByte {
                slot: dst_slot,
                value: MutatorExpr::DynBytesGetByte1 { slot: src_slot, index: Box::new(rev_idx) },
            }],
        });
        Ok(())
    }

    pub(super) fn lower_string_case_append(
        &mut self,
        dst_slot: u32,
        arg: &LuaAstExpr,
        to_upper: bool,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let src_slot = self.eval_arg_to_distinct_dyn_slot(arg, dst_slot, out)?;
        let loop_var = self.alloc_anon_var();
        let b_var = self.alloc_anon_var();
        let (lo, hi, delta) =
            if to_upper { (97i64, 122i64, -32i64) } else { (65i64, 90i64, 32i64) };
        let in_range = MutatorExpr::BitAnd(
            Box::new(MutatorExpr::CmpGe(
                Box::new(MutatorExpr::Var(b_var)),
                Box::new(MutatorExpr::Const(lo)),
            )),
            Box::new(MutatorExpr::CmpLe(
                Box::new(MutatorExpr::Var(b_var)),
                Box::new(MutatorExpr::Const(hi)),
            )),
        );
        let mapped = MutatorExpr::Select {
            cond: Box::new(in_range),
            then_val: Box::new(MutatorExpr::Add(
                Box::new(MutatorExpr::Var(b_var)),
                Box::new(MutatorExpr::Const(delta)),
            )),
            else_val: Box::new(MutatorExpr::Var(b_var)),
        };
        out.push(MutatorStmt::ForRange {
            var: loop_var,
            start: MutatorExpr::Const(1),
            end: MutatorExpr::DynBytesLen { slot: src_slot },
            step: MutatorExpr::Const(1),
            body: vec![
                MutatorStmt::AssignVar {
                    var: b_var,
                    expr: MutatorExpr::DynBytesGetByte1 {
                        slot: src_slot,
                        index: Box::new(MutatorExpr::Var(loop_var)),
                    },
                },
                MutatorStmt::DynBytesAppendByte { slot: dst_slot, value: mapped },
            ],
        });
        Ok(())
    }
}
