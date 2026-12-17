//! Checksum, `string.byte`, endian unpack/read, and buffer-slice range helpers for [`LuaMutatorLowerer`].

use super::parse_fast_uint_pack_spec;
use crate::jit::mutator_jit::lua_builtins::{
    build_const_int_lookup_expr, is_const_int_map_hit_proven,
};
use crate::jit::mutator_jit::lua_lower::{LuaMutatorLowerer, SymbolState};
use crate::jit::mutator_jit::lua_parser::LuaAstExpr;
use crate::jit::mutator_jit::{JitMutatorError, MutatorExpr};

impl LuaMutatorLowerer {
    pub(super) fn lower_checksum_call(
        &mut self,
        name: &str,
        args: &[LuaAstExpr],
    ) -> Result<MutatorExpr, JitMutatorError> {
        let arg0 = &args[0];
        if args.len() == 1 {
            if let Some(bytes) = self.extract_const_bytes(arg0)? {
                let val = if name == "luafl.crc32" {
                    i64::from(crc32fast::hash(&bytes))
                } else {
                    crate::jit::mutator_jit::lua_pattern_ext::adler32_slice_simd(&bytes)
                };
                return Ok(MutatorExpr::Const(val));
            }
        }
        let (dyn_slot, base_s, base_e) = self.extract_buf_range(arg0)?;
        let s = match args.get(1) {
            Some(sa) => self.lower_expr(sa)?,
            None => base_s,
        };
        let e = match args.get(2) {
            Some(ea) => self.lower_expr(ea)?,
            None => base_e,
        };
        let (start, end) = (Box::new(s), Box::new(e));
        if name == "luafl.crc32" {
            Ok(MutatorExpr::Crc32Range1 { dyn_slot, start, end })
        } else {
            Ok(MutatorExpr::Adler32Range1 { dyn_slot, start, end })
        }
    }

    pub(super) fn lower_str_byte_call(
        &mut self,
        args: &[LuaAstExpr],
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        let rel_idx = match args.get(1) {
            Some(idx_arg) => self.lower_expr(idx_arg)?,
            None => MutatorExpr::Const(1),
        };
        if let Some(abs_idx) = self.resolve_slice_or_buf_index(&args[0], rel_idx.clone(), 1)? {
            return Ok(Some(MutatorExpr::GetByte1(Box::new(abs_idx))));
        }
        if let Some(bytes) = self.extract_const_bytes(&args[0])? {
            if let MutatorExpr::Const(c) = rel_idx {
                let len = bytes.len() as i64;
                let eff = if c < 0 { len.saturating_add(c).saturating_add(1) } else { c };
                if eff >= 1 && eff <= len {
                    return Ok(Some(MutatorExpr::Const(i64::from(bytes[(eff - 1) as usize]))));
                }
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "out-of-bounds string.byte on constant string returns nil; requires general tier",
                )));
            }
            let pairs: Vec<(i64, i64)> =
                bytes.iter().enumerate().map(|(i, &b)| ((i + 1) as i64, i64::from(b))).collect();
            if is_const_int_map_hit_proven(&pairs, &rel_idx, &self.var_static_bounds) {
                return Ok(Some(build_const_int_lookup_expr(&pairs, 0, rel_idx)));
            }
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "unproven dynamic-index string.byte without fallback may yield nil; requires general tier",
            )));
        }
        if let LuaAstExpr::Ident(sname) = &args[0] {
            if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(sname)?.cloned() {
                return Ok(Some(MutatorExpr::DynBytesGetByte1 { slot, index: Box::new(rel_idx) }));
            }
            if let Some(vid) = self.single_byte_var(sname)? {
                let is_one = MutatorExpr::BitOr(
                    Box::new(MutatorExpr::CmpEq(
                        Box::new(rel_idx.clone()),
                        Box::new(MutatorExpr::Const(1)),
                    )),
                    Box::new(MutatorExpr::CmpEq(
                        Box::new(rel_idx),
                        Box::new(MutatorExpr::Const(-1)),
                    )),
                );
                return Ok(Some(MutatorExpr::Select {
                    cond: Box::new(is_one),
                    then_val: Box::new(MutatorExpr::Var(vid)),
                    else_val: Box::new(MutatorExpr::Const(0)),
                }));
            }
        }
        Ok(None)
    }

    pub(super) fn lower_int_unpack_or_read_call(
        &mut self,
        name: &str,
        args: &[LuaAstExpr],
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        let (target_arg, rel_off, width, is_be) = if name == "string.unpack" {
            if args.len() < 2 {
                return Ok(None);
            }
            let Some(fmt_bytes) = self.extract_const_bytes(&args[0])? else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "non-constant format string in string.unpack",
                )));
            };
            let Some((w, be)) = parse_fast_uint_pack_spec(&fmt_bytes) else {
                return Err(JitMutatorError::UnsupportedConstruct(
                    "unsupported string.unpack format in Cranelift mutator IR".to_string(),
                ));
            };
            let ro = match args.get(2) {
                Some(o) => self.lower_expr(o)?,
                None => MutatorExpr::Const(1),
            };
            (&args[1], ro, w, be)
        } else {
            if args.is_empty() {
                return Ok(None);
            }
            let ro = match args.get(1) {
                Some(o) => self.lower_expr(o)?,
                None => MutatorExpr::Const(1),
            };
            let w = if name.starts_with("luafl.u16") {
                2
            } else if name.starts_with("luafl.u24") {
                3
            } else if name.starts_with("luafl.u64") {
                8
            } else {
                4
            };
            (&args[0], ro, w, name.ends_with("_be"))
        };
        if let Some(abs_off) =
            self.resolve_slice_or_buf_index(target_arg, rel_off.clone(), width)?
        {
            return Ok(Some(Self::build_in_place_int_read_expr(abs_off, width, is_be)));
        }
        self.try_lower_dyn_bytes_int_read(target_arg, rel_off, width as usize, is_be)
    }

    pub(in crate::mutator_jit) fn build_in_place_int_read_expr(
        abs_off: MutatorExpr,
        width: i64,
        is_be: bool,
    ) -> MutatorExpr {
        let offset = Box::new(abs_off);
        match (width, is_be) {
            (1, _) => MutatorExpr::GetByte1(offset),
            (2, true) => MutatorExpr::ReadU16Be1(offset),
            (2, false) => MutatorExpr::ReadU16Le1(offset),
            (4, true) => MutatorExpr::ReadU32Be1(offset),
            (4, false) => MutatorExpr::ReadU32Le1(offset),
            _ => MutatorExpr::ReadOrDefault1 {
                offset,
                width,
                big_endian: is_be,
                default_val: Box::new(MutatorExpr::Const(0)),
            },
        }
    }

    pub(in crate::mutator_jit) fn try_extract_buf_range(
        &mut self,
        arg: &LuaAstExpr,
    ) -> Result<Option<(MutatorExpr, MutatorExpr)>, JitMutatorError> {
        if self.is_buf_expr(arg) {
            return Ok(Some((MutatorExpr::Const(1), MutatorExpr::BufLen)));
        }
        if let LuaAstExpr::Ident(name) = arg {
            return self.use_slice_var(name);
        }
        if let LuaAstExpr::Call { .. } = arg {
            if let Ok((cname, cargs)) = self.resolve_call(arg) {
                if (cname == "string.sub" || cname == "buf:sub")
                    && cargs.len() >= 2
                    && self.is_buf_expr(&cargs[0])
                {
                    let s = self.lower_expr(&cargs[1])?;
                    let e = if let Some(e_arg) = cargs.get(2) {
                        self.lower_expr(e_arg)?
                    } else {
                        MutatorExpr::BufLen
                    };
                    return self.resolve_lua_slice_bounds(s, e).map(Some);
                }
            }
        }
        Ok(None)
    }

    fn extract_buf_range(
        &mut self,
        arg: &LuaAstExpr,
    ) -> Result<(Option<u32>, MutatorExpr, MutatorExpr), JitMutatorError> {
        if let Some((s, e)) = self.try_extract_buf_range(arg)? {
            return Ok((None, s, e));
        }
        if let LuaAstExpr::Ident(name) = arg {
            if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(name)?.cloned() {
                return Ok((Some(slot), MutatorExpr::Const(1), MutatorExpr::DynBytesLen { slot }));
            }
        }
        if let Ok((cname, cargs)) = self.resolve_call(arg) {
            if cname == "string.sub" && cargs.len() >= 2 {
                if let LuaAstExpr::Ident(name) = &cargs[0] {
                    if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(name)?.cloned()
                    {
                        let s = self.lower_expr(&cargs[1])?;
                        let e = match cargs.get(2) {
                            Some(e_arg) => self.lower_expr(e_arg)?,
                            None => MutatorExpr::DynBytesLen { slot },
                        };
                        return Ok((Some(slot), s, e));
                    }
                }
            }
        }
        Err(JitMutatorError::UnsupportedConstruct(String::from(
            "checksum argument must be buf or string.sub(buf, s, e)",
        )))
    }
}
