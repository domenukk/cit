//! JavaScript mutator intrinsic, `Math.*`, state (`tc_*`/`meta_*`), and helper call lowering
//! for [`super::lower::JsMutatorLowerer`].

use boa_ast::declaration::{Binding, Declaration};
use boa_ast::expression::literal::LiteralKind;
use boa_ast::expression::Call;
use boa_ast::{Expression, Statement, StatementListItem};

use super::lower::{JsHelperFunc, JsMutatorLowerer};
use super::lua_intrinsics::{
    FIND_MODE_BALANCED, FIND_MODE_BIT_READ, FIND_MODE_RANDOM, FIND_MODE_RANDOM_SLICE,
    FIND_MODE_TOP_LEVEL, FIND_MODE_U64_LEB128_VAL,
};
use super::state_store::{
    STATE_OP_META_GET, STATE_OP_META_INC, STATE_OP_META_SET, STATE_OP_TC_GET, STATE_OP_TC_INC,
    STATE_OP_TC_SET,
};
use super::{JitMutatorError, MutatorExpr, MutatorStmt};

impl<'a> JsMutatorLowerer<'a> {
    pub(super) fn lower_call_stmt(
        &mut self,
        call: &Call,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let Some(name) = self.resolve_callee_name(call.function()) else {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "unrecognized call target in statement",
            )));
        };
        let args = call.args();
        match name.as_str() {
            "boajit.xor_u8" | "luafl.xor_u8" | "buf.xorU8" if args.len() >= 2 => {
                let (idx_e, mask_e) =
                    if args.len() >= 3 { (&args[1], &args[2]) } else { (&args[0], &args[1]) };
                let index = self.lower_expr(idx_e)?;
                let mask = self.lower_expr(mask_e)?;
                out.push(MutatorStmt::XorByte0 { index, mask });
                Ok(())
            }
            "boajit.write_u16_be"
            | "luafl.write_u16_be"
            | "boajit.write_u16_le"
            | "luafl.write_u16_le"
            | "boajit.write_u32_be"
            | "luafl.write_u32_be"
            | "boajit.write_u32_le"
            | "luafl.write_u32_le"
                if args.len() >= 2 =>
            {
                let (off_e, val_e) =
                    if args.len() >= 3 { (&args[1], &args[2]) } else { (&args[0], &args[1]) };
                let offset = self.lower_expr(off_e)?;
                let value = self.lower_expr(val_e)?;
                let stmt = match name.as_str() {
                    "boajit.write_u16_be" | "luafl.write_u16_be" => {
                        MutatorStmt::WriteU16Be1 { offset, value }
                    }
                    "boajit.write_u16_le" | "luafl.write_u16_le" => {
                        MutatorStmt::WriteU16Le1 { offset, value }
                    }
                    "boajit.write_u32_be" | "luafl.write_u32_be" => {
                        MutatorStmt::WriteU32Be1 { offset, value }
                    }
                    _ => MutatorStmt::WriteU32Le1 { offset, value },
                };
                out.push(stmt);
                Ok(())
            }
            "boajit.patch" | "luafl.patch" if args.len() >= 2 => {
                let (off_e, str_e) =
                    if args.len() >= 3 { (&args[1], &args[2]) } else { (&args[0], &args[1]) };
                let offset = self.lower_expr(off_e)?;
                let bytes = self.extract_string_arg(str_e)?;
                let const_idx = self.intern_const(bytes);
                self.may_resize = true;
                out.push(MutatorStmt::PatchConst { offset, const_idx });
                Ok(())
            }
            "boajit.splice" | "luafl.splice" if args.len() >= 3 => {
                let (off_e, del_e, str_e) = if args.len() >= 4 {
                    (&args[1], &args[2], &args[3])
                } else {
                    (&args[0], &args[1], &args[2])
                };
                let offset = self.lower_expr(off_e)?;
                let delete_len = self.lower_expr(del_e)?;
                let bytes = self.extract_string_arg(str_e)?;
                let const_idx = self.intern_const(bytes);
                self.may_resize = true;
                out.push(MutatorStmt::SpliceConst { offset, delete_len, const_idx });
                Ok(())
            }
            "boajit.bit_patch" | "luafl.bit_patch" if args.len() >= 3 => {
                let (bo_e, bw_e, val_e) = if args.len() >= 4 {
                    (&args[1], &args[2], &args[3])
                } else {
                    (&args[0], &args[1], &args[2])
                };
                let bit_offset = self.lower_expr(bo_e)?;
                let bit_width = self.lower_expr(bw_e)?;
                let value = self.lower_expr(val_e)?;
                out.push(MutatorStmt::BitPatchBuf { bit_offset, bit_width, value });
                Ok(())
            }
            other => self.lower_resize_or_state_call_stmt(other, args, out),
        }
    }

    fn lower_resize_or_state_call_stmt(
        &mut self,
        name: &str,
        args: &[Expression],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        match name {
            "boajit.append_u8" | "luafl.append_u8" | "boajit.append_byte" if !args.is_empty() => {
                let val_e = if args.len() >= 2 { &args[1] } else { &args[0] };
                let value = self.lower_expr(val_e)?;
                self.may_resize = true;
                out.push(MutatorStmt::AppendByte { value });
                Ok(())
            }
            "boajit.append_u16_be"
            | "luafl.append_u16_be"
            | "boajit.append_u16_le"
            | "luafl.append_u16_le"
            | "boajit.append_u32_be"
            | "luafl.append_u32_be"
            | "boajit.append_u32_le"
            | "luafl.append_u32_le"
                if !args.is_empty() =>
            {
                let val_e = if args.len() >= 2 { &args[1] } else { &args[0] };
                let value = self.lower_expr(val_e)?;
                self.may_resize = true;
                let stmt = match name {
                    "boajit.append_u16_be" | "luafl.append_u16_be" => {
                        MutatorStmt::AppendU16Be { value }
                    }
                    "boajit.append_u16_le" | "luafl.append_u16_le" => {
                        MutatorStmt::AppendU16Le { value }
                    }
                    "boajit.append_u32_be" | "luafl.append_u32_be" => {
                        MutatorStmt::AppendU32Be { value }
                    }
                    _ => MutatorStmt::AppendU32Le { value },
                };
                out.push(stmt);
                Ok(())
            }
            "boajit.append_const" | "luafl.append_const" if !args.is_empty() => {
                let str_e = if args.len() >= 2 { &args[1] } else { &args[0] };
                let bytes = self.extract_string_arg(str_e)?;
                let const_idx = self.intern_const(bytes);
                self.may_resize = true;
                out.push(MutatorStmt::AppendConstBytes { const_idx });
                Ok(())
            }
            "boajit.append_rand_bytes" | "luafl.append_rand_bytes" if !args.is_empty() => {
                let len_e = if args.len() >= 2 { &args[1] } else { &args[0] };
                let len = self.lower_expr(len_e)?;
                self.may_resize = true;
                out.push(MutatorStmt::AppendRandBytes { len });
                Ok(())
            }
            other => self.lower_donor_or_state_call_stmt(other, args, out),
        }
    }

    fn lower_donor_or_state_call_stmt(
        &mut self,
        name: &str,
        args: &[Expression],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        match name {
            "boajit.append_donor_slice" | "luafl.append_donor_slice" if !args.is_empty() => {
                let max_e = if args.len() >= 2 { &args[1] } else { &args[0] };
                let max_len = self.lower_expr(max_e)?;
                self.may_resize = true;
                out.push(MutatorStmt::AppendDonorSlice { max_len });
                Ok(())
            }
            "boajit.patch_rand_bytes" | "luafl.patch_rand_bytes" if args.len() >= 2 => {
                let (off_e, len_e) =
                    if args.len() >= 3 { (&args[1], &args[2]) } else { (&args[0], &args[1]) };
                let offset = self.lower_expr(off_e)?;
                let len = self.lower_expr(len_e)?;
                self.may_resize = true;
                out.push(MutatorStmt::PatchRandBytes { offset, len });
                Ok(())
            }
            "boajit.splice_donor" | "luafl.splice_donor" if args.len() >= 3 => {
                let (off_e, del_e, max_e) = if args.len() >= 4 {
                    (&args[1], &args[2], &args[3])
                } else {
                    (&args[0], &args[1], &args[2])
                };
                let offset = self.lower_expr(off_e)?;
                let delete_len = self.lower_expr(del_e)?;
                let max_len = self.lower_expr(max_e)?;
                self.may_resize = true;
                out.push(MutatorStmt::SpliceDonor { offset, delete_len, max_len });
                Ok(())
            }
            "boajit.slice" | "luafl.slice" if args.len() >= 2 => {
                let (s_e, e_e) =
                    if args.len() >= 3 { (&args[1], &args[2]) } else { (&args[0], &args[1]) };
                let start = self.lower_expr(s_e)?;
                let end = self.lower_expr(e_e)?;
                self.may_resize = true;
                out.push(MutatorStmt::SliceBuf1 { start, end });
                Ok(())
            }
            "boajit.tc_set" | "luafl.tc_set" | "boajit.tc_inc" | "luafl.tc_inc"
            | "boajit.meta_set" | "luafl.meta_set" | "boajit.meta_inc" | "luafl.meta_inc" => {
                let expr = self.lower_state_op_call(name, args)?;
                let var = self.alloc_fresh_var();
                out.push(MutatorStmt::AssignVar { var, expr });
                Ok(())
            }
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported call statement '{other}'"
            ))),
        }
    }

    pub(super) fn lower_call_expr(&mut self, call: &Call) -> Result<MutatorExpr, JitMutatorError> {
        let Some(name) = self.resolve_callee_name(call.function()) else {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "unrecognized call expression",
            )));
        };
        if let Some(helper) = self.helpers.get(&name).cloned() {
            return self.lower_helper_call_expr(&helper, call.args());
        }
        let args = call.args();
        match name.as_str() {
            "boajit.rand_below" | "luafl.rand_below" | "rand_below" if !args.is_empty() => {
                let bound = self.lower_expr(&args[0])?;
                Ok(MutatorExpr::RandBelow(Box::new(bound)))
            }
            "boajit.u16_be" | "luafl.u16_be" if !args.is_empty() => {
                let off_arg = if args.len() >= 2 { &args[1] } else { &args[0] };
                Ok(MutatorExpr::ReadU16Be1(Box::new(self.lower_expr(off_arg)?)))
            }
            "boajit.u16_le" | "luafl.u16_le" if !args.is_empty() => {
                let off_arg = if args.len() >= 2 { &args[1] } else { &args[0] };
                Ok(MutatorExpr::ReadU16Le1(Box::new(self.lower_expr(off_arg)?)))
            }
            "boajit.u32_be" | "luafl.u32_be" if !args.is_empty() => {
                let off_arg = if args.len() >= 2 { &args[1] } else { &args[0] };
                Ok(MutatorExpr::ReadU32Be1(Box::new(self.lower_expr(off_arg)?)))
            }
            "boajit.u32_le" | "luafl.u32_le" if !args.is_empty() => {
                let off_arg = if args.len() >= 2 { &args[1] } else { &args[0] };
                Ok(MutatorExpr::ReadU32Le1(Box::new(self.lower_expr(off_arg)?)))
            }
            "boajit.crc32" | "luafl.crc32" | "boajit.adler32" | "luafl.adler32" => {
                let (start, end) = if args.len() >= 3 {
                    (self.lower_expr(&args[1])?, self.lower_expr(&args[2])?)
                } else if args.len() == 2 && !self.is_buf_ident(&args[0]) {
                    (self.lower_expr(&args[0])?, self.lower_expr(&args[1])?)
                } else {
                    (MutatorExpr::Const(1), MutatorExpr::BufLen)
                };
                if name.ends_with("crc32") {
                    Ok(MutatorExpr::Crc32Range1 {
                        dyn_slot: None,
                        start: Box::new(start),
                        end: Box::new(end),
                    })
                } else {
                    Ok(MutatorExpr::Adler32Range1 {
                        dyn_slot: None,
                        start: Box::new(start),
                        end: Box::new(end),
                    })
                }
            }
            other => self.lower_math_or_intrinsic_call_expr(other, args),
        }
    }

    fn lower_math_or_intrinsic_call_expr(
        &mut self,
        name: &str,
        args: &[Expression],
    ) -> Result<MutatorExpr, JitMutatorError> {
        match name {
            "Math.floor" | "Math.trunc" | "Math.ceil" if !args.is_empty() => {
                self.lower_expr(&args[0])
            }
            "Math.imul" if args.len() >= 2 => Ok(MutatorExpr::Mul(
                Box::new(self.lower_expr(&args[0])?),
                Box::new(self.lower_expr(&args[1])?),
            )),
            "Math.abs" if !args.is_empty() => {
                let raw_x = self.lower_expr(&args[0])?;
                let x = self.materialize_single_eval(raw_x);
                let neg = MutatorExpr::Sub(Box::new(MutatorExpr::Const(0)), Box::new(x.clone()));
                let cond = MutatorExpr::CmpLt(Box::new(x.clone()), Box::new(MutatorExpr::Const(0)));
                Ok(MutatorExpr::Select {
                    cond: Box::new(cond),
                    then_val: Box::new(neg),
                    else_val: Box::new(x),
                })
            }
            "Math.min" | "Math.max" if args.len() >= 2 => {
                let raw_a = self.lower_expr(&args[0])?;
                let a = self.materialize_single_eval(raw_a);
                let raw_b = self.lower_expr(&args[1])?;
                let b = self.materialize_single_eval(raw_b);
                let cond = if name == "Math.min" {
                    MutatorExpr::CmpLt(Box::new(a.clone()), Box::new(b.clone()))
                } else {
                    MutatorExpr::CmpGt(Box::new(a.clone()), Box::new(b.clone()))
                };
                Ok(MutatorExpr::Select {
                    cond: Box::new(cond),
                    then_val: Box::new(a),
                    else_val: Box::new(b),
                })
            }
            "boajit.tc_get" | "luafl.tc_get" | "boajit.tc_set" | "luafl.tc_set"
            | "boajit.tc_inc" | "luafl.tc_inc" | "boajit.meta_get" | "luafl.meta_get"
            | "boajit.meta_set" | "luafl.meta_set" | "boajit.meta_inc" | "luafl.meta_inc" => {
                self.lower_state_op_call(name, args)
            }
            "boajit.find_random"
            | "luafl.find_random"
            | "boajit.find_balanced"
            | "luafl.find_balanced"
            | "boajit.find_balanced_end"
            | "luafl.find_balanced_end"
            | "boajit.find_top_level"
            | "luafl.find_top_level"
            | "boajit.bit_read"
            | "luafl.bit_read"
            | "boajit.u64_leb128"
            | "luafl.u64_leb128" => self.lower_structural_intrinsic_expr(name, args),
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported call expression '{other}'"
            ))),
        }
    }

    fn lower_state_op_call(
        &mut self,
        name: &str,
        args: &[Expression],
    ) -> Result<MutatorExpr, JitMutatorError> {
        if args.is_empty() {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "{name} requires a key argument"
            )));
        }
        let key_bytes = self.extract_string_arg(&args[0])?;
        let key_const_idx = self.intern_const(key_bytes);
        let (op, default_arg) = match name {
            "boajit.meta_get" | "luafl.meta_get" => (STATE_OP_META_GET, 0),
            "boajit.meta_set" | "luafl.meta_set" => (STATE_OP_META_SET, 0),
            "boajit.meta_inc" | "luafl.meta_inc" => (STATE_OP_META_INC, 1),
            "boajit.tc_get" | "luafl.tc_get" => (STATE_OP_TC_GET, 0),
            "boajit.tc_set" | "luafl.tc_set" => (STATE_OP_TC_SET, 0),
            _ => (STATE_OP_TC_INC, 1),
        };
        let arg = match args.get(1) {
            Some(a) => self.lower_expr(a)?,
            None => MutatorExpr::Const(default_arg),
        };
        Ok(MutatorExpr::StateOp { op, key_const_idx, arg: Box::new(arg) })
    }

    fn lower_structural_intrinsic_expr(
        &mut self,
        name: &str,
        args: &[Expression],
    ) -> Result<MutatorExpr, JitMutatorError> {
        match name {
            "boajit.find_random" | "luafl.find_random" if !args.is_empty() => {
                self.lower_find_random_expr(args)
            }
            "boajit.find_balanced"
            | "luafl.find_balanced"
            | "boajit.find_balanced_end"
            | "luafl.find_balanced_end"
                if args.len() >= 2 =>
            {
                let base = usize::from(args.len() >= 3 && self.is_buf_ident(&args[0]));
                let open_b = self.extract_single_byte_arg(&args[base])?;
                let close_b = self.extract_single_byte_arg(&args[base + 1])?;
                let (init_expr, has_explicit_start) = match args.get(base + 2) {
                    Some(sa) => (self.lower_expr(sa)?, true),
                    None => (MutatorExpr::Const(1), false),
                };
                let raw_idx = ((u32::from(open_b)) << 8) | u32::from(close_b);
                let packed = MutatorExpr::BufFind {
                    haystack_dyn_slot: None,
                    needle_is_dyn: false,
                    needle_idx: (FIND_MODE_BALANCED << 24) | raw_idx,
                    init: Box::new(init_expr),
                    plain: has_explicit_start,
                    cap_slot: None,
                };
                if name.ends_with("_end") {
                    Ok(MutatorExpr::BitAnd(
                        Box::new(packed),
                        Box::new(MutatorExpr::Const(0xffff_ffff)),
                    ))
                } else {
                    Ok(MutatorExpr::Ushr(Box::new(packed), Box::new(MutatorExpr::Const(32))))
                }
            }
            "boajit.find_top_level" | "luafl.find_top_level" if !args.is_empty() => {
                let base = usize::from(args.len() >= 2 && self.is_buf_ident(&args[0]));
                let sep_b = self.extract_single_byte_arg(&args[base])?;
                let (init_expr, has_explicit_start) = match args.get(base + 1) {
                    Some(sa) => (self.lower_expr(sa)?, true),
                    None => (MutatorExpr::Const(1), false),
                };
                let packed = MutatorExpr::BufFind {
                    haystack_dyn_slot: None,
                    needle_is_dyn: false,
                    needle_idx: (FIND_MODE_TOP_LEVEL << 24) | u32::from(sep_b),
                    init: Box::new(init_expr),
                    plain: has_explicit_start,
                    cap_slot: None,
                };
                Ok(MutatorExpr::Ushr(Box::new(packed), Box::new(MutatorExpr::Const(32))))
            }
            "boajit.bit_read" | "luafl.bit_read" if args.len() >= 2 => {
                let base = usize::from(args.len() >= 3 && self.is_buf_ident(&args[0]));
                let bit_off = self.lower_expr(&args[base])?;
                let bit_width = self.lower_expr(&args[base + 1])?;
                let packed_init = MutatorExpr::BitOr(
                    Box::new(MutatorExpr::Shl(Box::new(bit_off), Box::new(MutatorExpr::Const(16)))),
                    Box::new(MutatorExpr::BitAnd(
                        Box::new(bit_width),
                        Box::new(MutatorExpr::Const(0xffff)),
                    )),
                );
                Ok(MutatorExpr::BufFind {
                    haystack_dyn_slot: None,
                    needle_is_dyn: false,
                    needle_idx: FIND_MODE_BIT_READ << 24,
                    init: Box::new(packed_init),
                    plain: true,
                    cap_slot: None,
                })
            }
            "boajit.u64_leb128" | "luafl.u64_leb128" => {
                let base = usize::from(!args.is_empty() && self.is_buf_ident(&args[0]));
                let off = match args.get(base) {
                    Some(a) => self.lower_expr(a)?,
                    None => MutatorExpr::Const(1),
                };
                Ok(MutatorExpr::BufFind {
                    haystack_dyn_slot: None,
                    needle_is_dyn: false,
                    needle_idx: FIND_MODE_U64_LEB128_VAL << 24,
                    init: Box::new(off),
                    plain: true,
                    cap_slot: None,
                })
            }
            _ => Err(JitMutatorError::UnsupportedConstruct(format!(
                "invalid arguments to intrinsic '{name}'"
            ))),
        }
    }

    fn lower_find_random_expr(
        &mut self,
        args: &[Expression],
    ) -> Result<MutatorExpr, JitMutatorError> {
        let pat_idx = usize::from(args.len() >= 2 && self.is_buf_ident(&args[0]));
        let pat_bytes = self.extract_string_arg(&args[pat_idx])?;
        let raw_idx = self.intern_const(pat_bytes);
        let init_1based = match args.get(pat_idx + 1) {
            Some(ia) => self.lower_expr(ia)?,
            None => MutatorExpr::Const(1),
        };
        let (mode_tag, packed_init, plain) = match args.get(pat_idx + 2) {
            Some(Expression::Literal(lit)) if matches!(lit.kind(), LiteralKind::Bool(_)) => {
                let LiteralKind::Bool(b) = lit.kind() else { unreachable!() };
                (FIND_MODE_RANDOM, init_1based, *b)
            }
            Some(end_arg) => {
                let end_e = self.lower_expr(end_arg)?;
                let hi =
                    Box::new(MutatorExpr::Shl(Box::new(end_e), Box::new(MutatorExpr::Const(32))));
                let lo = Box::new(MutatorExpr::BitAnd(
                    Box::new(init_1based),
                    Box::new(MutatorExpr::Const(0xffff_ffff)),
                ));
                (FIND_MODE_RANDOM_SLICE, MutatorExpr::BitOr(hi, lo), false)
            }
            None => (FIND_MODE_RANDOM, init_1based, false),
        };
        let packed = MutatorExpr::BufFind {
            haystack_dyn_slot: None,
            needle_is_dyn: false,
            needle_idx: (mode_tag << 24) | (raw_idx & 0x00ff_ffff),
            init: Box::new(packed_init),
            plain,
            cap_slot: None,
        };
        Ok(MutatorExpr::Ushr(Box::new(packed), Box::new(MutatorExpr::Const(32))))
    }

    pub(super) fn lower_helper_call_expr(
        &mut self,
        helper: &JsHelperFunc,
        args: &[Expression],
    ) -> Result<MutatorExpr, JitMutatorError> {
        if self.helper_call_depth >= 16 {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "recursive JS mutator helper function exceeds max inline depth",
            )));
        }
        let saved_subst = self.param_subst.clone();
        let saved_aliases = self.buf_aliases.clone();
        let mut new_subst = Vec::with_capacity(helper.params.len());
        for (i, &param_sym) in helper.params.iter().enumerate() {
            match args.get(i) {
                Some(a) if self.is_buf_ident(a) => {
                    self.buf_aliases.insert(param_sym);
                }
                Some(a) => {
                    let before = self.expr_nodes;
                    let lowered_arg = self.lower_expr(a)?;
                    let (bound, weight) = if self.helper_cond_depth == 0 {
                        (self.materialize_single_eval(lowered_arg), 1)
                    } else {
                        (lowered_arg, self.expr_nodes.saturating_sub(before).max(1))
                    };
                    new_subst.push((param_sym, bound, weight));
                }
                None => {
                    new_subst.push((param_sym, MutatorExpr::Const(0), 1));
                }
            }
        }
        for (param_sym, arg_expr, weight) in new_subst {
            self.param_subst.insert(param_sym, (arg_expr, weight));
        }
        self.helper_call_depth += 1;
        let res = self.eval_helper_items(&helper.items);
        self.helper_call_depth -= 1;
        self.param_subst = saved_subst;
        self.buf_aliases = saved_aliases;
        res
    }

    fn eval_helper_items(
        &mut self,
        items: &[StatementListItem],
    ) -> Result<MutatorExpr, JitMutatorError> {
        for (idx, item) in items.iter().enumerate() {
            match item {
                StatementListItem::Declaration(decl) => match &**decl {
                    Declaration::Lexical(lex) => {
                        for var in lex.variable_list().as_ref() {
                            let Binding::Identifier(ident) = var.binding() else {
                                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                                    "destructured binding in helper not supported",
                                )));
                            };
                            let before = self.expr_nodes;
                            let val = match var.init() {
                                Some(init_e) => self.lower_expr(init_e)?,
                                None => MutatorExpr::Const(0),
                            };
                            let (bound, weight) = if self.helper_cond_depth == 0 {
                                (self.materialize_single_eval(val), 1)
                            } else {
                                (val, self.expr_nodes.saturating_sub(before).max(1))
                            };
                            self.param_subst.insert(ident.sym(), (bound, weight));
                        }
                    }
                    other => {
                        return Err(JitMutatorError::UnsupportedConstruct(format!(
                            "unsupported helper declaration: {other:?}"
                        )));
                    }
                },
                StatementListItem::Statement(stmt) => match &**stmt {
                    Statement::Return(ret) => {
                        return match ret.target() {
                            Some(target) => self.lower_expr(target),
                            None => Ok(MutatorExpr::Const(0)),
                        };
                    }
                    Statement::If(if_stmt) => {
                        self.bump_expr_nodes(1)?;
                        let cond = self.lower_expr(if_stmt.cond())?;
                        self.helper_cond_depth += 1;
                        let then_res = self.eval_helper_stmt(if_stmt.body());
                        let else_res = then_res.and_then(|then_val| {
                            let else_val = if let Some(else_node) = if_stmt.else_node() {
                                self.eval_helper_stmt(else_node)?
                            } else {
                                self.eval_helper_items(&items[idx + 1..])?
                            };
                            Ok((then_val, else_val))
                        });
                        self.helper_cond_depth -= 1;
                        let (then_val, else_val) = else_res?;
                        return Ok(MutatorExpr::Select {
                            cond: Box::new(cond),
                            then_val: Box::new(then_val),
                            else_val: Box::new(else_val),
                        });
                    }
                    Statement::Block(b) => {
                        return self.eval_helper_items(b.statement_list().statements());
                    }
                    other => {
                        if self.helper_cond_depth > 0 {
                            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                                "side-effecting statement inside conditional helper branch",
                            )));
                        }
                        let mut tmp = Vec::new();
                        self.lower_stmt(other, &mut tmp)?;
                        self.pending_helper_stmts.extend(tmp);
                    }
                },
            }
        }
        Ok(MutatorExpr::Const(0))
    }

    fn eval_helper_stmt(&mut self, stmt: &Statement) -> Result<MutatorExpr, JitMutatorError> {
        match stmt {
            Statement::Return(ret) => match ret.target() {
                Some(target) => self.lower_expr(target),
                None => Ok(MutatorExpr::Const(0)),
            },
            Statement::Block(b) => self.eval_helper_items(b.statement_list().statements()),
            Statement::If(if_stmt) => {
                self.bump_expr_nodes(1)?;
                let cond = self.lower_expr(if_stmt.cond())?;
                self.helper_cond_depth += 1;
                let then_res = self.eval_helper_stmt(if_stmt.body());
                let else_res = then_res.and_then(|then_val| {
                    let else_val = match if_stmt.else_node() {
                        Some(else_node) => self.eval_helper_stmt(else_node)?,
                        None => MutatorExpr::Const(0),
                    };
                    Ok((then_val, else_val))
                });
                self.helper_cond_depth -= 1;
                let (then_val, else_val) = else_res?;
                Ok(MutatorExpr::Select {
                    cond: Box::new(cond),
                    then_val: Box::new(then_val),
                    else_val: Box::new(else_val),
                })
            }
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported helper branch statement: {other:?}"
            ))),
        }
    }
}
