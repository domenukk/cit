//! Identifier, field, method, and builtin call lowering for [`super::FuncLowerer`].

use super::super::runtime::{pack_diag_half, DIAG_METHOD, DIAG_NONE};
use super::super::runtime_builtins::GeneralBuiltin;
use super::super::{GeneralExpr, GeneralStmt};
use super::diag::is_pure_operand_expr;
use super::{FuncLowerer, VarBinding, STRING_METHODS};
use crate::jit::mutator_jit::lua_parser::LuaAstExpr;
use crate::jit::mutator_jit::lua_parser_diag::strip_lined_expr;
use crate::jit::mutator_jit::JitMutatorError;
use crate::lua::host::{
    stdlib_namespace_id, INTERNAL_HOST_CALL_NAME, INTERNAL_HOST_FN_NAME, INTERNAL_HOST_MOD_NAME,
    INTERNAL_STDLIB_TBL_NAME,
};

fn is_vm_only_builtin(bname: &str) -> bool {
    matches!(
        bname,
        "require"
            | "load"
            | "collectgarbage"
            | "package.searchpath"
            | "os.clock"
            | "os.time"
            | "os.difftime"
            | "os.date"
            | "os.setlocale"
            | "debug.getmetatable"
            | "debug.setmetatable"
            | "debug.getuservalue"
            | "debug.setuservalue"
            | "debug.traceback"
            | "debug.getinfo"
            | "debug.upvalueid"
            | "debug.upvaluejoin"
            | "debug.getupvalue"
            | "debug.setupvalue"
            | "debug.sethook"
            | "debug.gethook"
            | "string.dump"
    )
}

impl FuncLowerer<'_, '_> {
    fn record_builtin_capability_flags(&mut self, bname: &str) {
        if matches!(
            bname,
            "luafl.donor_slice"
                | "boajit.donor_slice"
                | "luafl.donor"
                | "boajit.donor"
                | "luafl.donor_count"
                | "boajit.donor_count"
                | "luafl.donor_ir"
                | "boajit.donor_ir"
                | "luafl.donor_ir_count"
                | "boajit.donor_ir_count"
                | "luafl.havoc"
                | "boajit.havoc"
        ) {
            self.shared.uses_donors = true;
        } else if bname.starts_with("luafl.meta_") || bname.starts_with("boajit.meta_") {
            self.shared.uses_cross_call_state = true;
        } else if bname.starts_with("luafl.tc_")
            || bname.starts_with("boajit.tc_")
            || matches!(bname, "luafl.ir_get" | "boajit.ir_get" | "luafl.ir_set" | "boajit.ir_set")
        {
            self.shared.uses_testcase_state = true;
        }
    }

    pub(super) fn lower_ident_expr(&mut self, name: &str) -> Result<GeneralExpr, JitMutatorError> {
        if let Some(b) = self.lookup_var(name) {
            return Ok(match b {
                VarBinding::Local(v) => GeneralExpr::Var(v),
                VarBinding::Upval(u) => GeneralExpr::Upval(u),
                VarBinding::Buf => GeneralExpr::GetBuf,
                VarBinding::MaxSize => GeneralExpr::GetMaxSize,
            });
        }
        if name == "_ENV" {
            return Ok(self.env_expr());
        }
        if self.has_custom_env() {
            let c_idx = self.shared.intern_const(name.as_bytes().to_vec());
            return Ok(GeneralExpr::TableGet {
                table: Box::new(self.env_expr()),
                key: Box::new(GeneralExpr::ConstStr(c_idx)),
            });
        }
        let is_sandboxed = self.shared.bind_mutator_params
            && matches!(
                name,
                "io" | "dofile"
                    | "loadfile"
                    | "os"
                    | "debug"
                    | "package"
                    | "load"
                    | "loadstring"
                    | "collectgarbage"
            );
        if is_sandboxed {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "sandboxed global '{name}'"
            )));
        }
        if let Some(fn_id) = self.shared.host_schema.and_then(|s| s.lookup_global_fn(name)) {
            return Ok(GeneralExpr::BuiltinCall {
                name: String::from(INTERNAL_HOST_FN_NAME),
                args: vec![GeneralExpr::Int(i64::from(fn_id))],
            });
        }
        if let Some(mod_id) = self.shared.host_schema.and_then(|s| s.lookup_module_id(name)) {
            return Ok(GeneralExpr::BuiltinCall {
                name: String::from(INTERNAL_HOST_MOD_NAME),
                args: vec![GeneralExpr::Int(i64::from(mod_id))],
            });
        }
        // In `Lua` VM mode, resolve all globals through `_G` so `print == _G.print`,
        // `tostring == _G.tostring`, `math == _G.math`, and runtime reassignments work identically.
        if !self.shared.bind_mutator_params {
            let c_idx = self.shared.intern_const(name.as_bytes().to_vec());
            return Ok(GeneralExpr::TableGet {
                table: Box::new(self.env_expr()),
                key: Box::new(GeneralExpr::ConstStr(c_idx)),
            });
        }
        if name == "_G" {
            return Ok(GeneralExpr::GetGlobalEnv);
        }
        if name == "_VERSION" {
            return Ok(GeneralExpr::ConstStr(self.shared.intern_const(b"Lua 5.4".to_vec())));
        }
        if GeneralBuiltin::from_user_name(name).is_some() {
            let proto_id = self.shared.get_or_create_builtin_wrapper(name);
            return Ok(GeneralExpr::ClosureNew { proto_id });
        }
        if let Some(lib_id) = stdlib_namespace_id(name) {
            return Ok(GeneralExpr::BuiltinCall {
                name: String::from(INTERNAL_STDLIB_TBL_NAME),
                args: vec![GeneralExpr::Int(i64::from(lib_id))],
            });
        }
        let c_idx = self.shared.intern_const(name.as_bytes().to_vec());
        Ok(GeneralExpr::TableGet {
            table: Box::new(self.env_expr()),
            key: Box::new(GeneralExpr::ConstStr(c_idx)),
        })
    }

    pub(super) fn lower_field_expr(
        &mut self,
        base: &LuaAstExpr,
        field: &str,
        op_line: Option<u32>,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<GeneralExpr, JitMutatorError> {
        if self.shared.bind_mutator_params && !self.has_custom_env() {
            if let LuaAstExpr::Ident(obj_name) = strip_lined_expr(base) {
                if self.lookup_var(obj_name).is_none() {
                    if obj_name == "math" {
                        match field {
                            "pi" => {
                                return Ok(GeneralExpr::FloatBits(core::f64::consts::PI.to_bits()));
                            }
                            "huge" => return Ok(GeneralExpr::FloatBits(f64::INFINITY.to_bits())),
                            "maxinteger" => return Ok(GeneralExpr::Int(i64::MAX)),
                            "mininteger" => return Ok(GeneralExpr::Int(i64::MIN)),
                            _ => {}
                        }
                    } else if obj_name == "utf8" && field == "charpattern" {
                        let idx = self
                            .shared
                            .intern_const(super::super::utf8_lib::UTF8_CHARPATTERN.to_vec());
                        return Ok(GeneralExpr::ConstStr(idx));
                    }
                    let prefix = if obj_name == "cit" { "boajit" } else { obj_name.as_str() };
                    let qualified = format!("{prefix}.{field}");
                    if GeneralBuiltin::from_user_name(&qualified).is_some() {
                        self.record_builtin_capability_flags(&qualified);
                        let proto_id = self.shared.get_or_create_builtin_wrapper(&qualified);
                        return Ok(GeneralExpr::ClosureNew { proto_id });
                    }
                    if let Some(fn_id) =
                        self.shared.host_schema.and_then(|s| s.lookup_module_fn(obj_name, field))
                    {
                        return Ok(GeneralExpr::BuiltinCall {
                            name: String::from(INTERNAL_HOST_FN_NAME),
                            args: vec![GeneralExpr::Int(i64::from(fn_id))],
                        });
                    }
                }
            }
        }
        let eff_line = op_line.unwrap_or(self.current_line);
        let h0 = self.expr_diag_hint(base);
        let before = out.len();
        let raw_t = self.lower_expr(base, out)?;
        let emitted = out.len() > before;
        let will_meta = self.will_emit_meta(eff_line, true, h0, DIAG_NONE);
        let t = self.spill_if_emitted(raw_t, emitted, will_meta, out);
        let c_idx = self.shared.intern_const(field.as_bytes().to_vec());
        self.emit_line_if_changed(eff_line, out);
        self.emit_diag(h0, DIAG_NONE, out);
        Ok(GeneralExpr::TableGet {
            table: Box::new(t),
            key: Box::new(GeneralExpr::ConstStr(c_idx)),
        })
    }

    fn lower_method_call(
        &mut self,
        callee: &LuaAstExpr,
        method: &str,
        args: &[LuaAstExpr],
        eff_line: u32,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<GeneralExpr, JitMutatorError> {
        let is_tbl_lit =
            matches!(strip_lined_expr(callee), LuaAstExpr::TableMap(_) | LuaAstExpr::TableLit(_));
        let m_sid = self.shared.intern_const(method.as_bytes().to_vec());
        let m_hint = pack_diag_half(DIAG_METHOD, m_sid);
        if STRING_METHODS.contains(&method) && !is_tbl_lit {
            let before = out.len();
            let raw_recv = self.lower_expr(callee, out)?;
            let recv_e = self.spill_if_emitted(raw_recv, out.len() > before, true, out);
            let (b_args, _) = self.lower_call_arg_list(args, Some(recv_e), out)?;
            self.emit_line_if_changed(eff_line, out);
            self.emit_diag(m_hint, DIAG_NONE, out);
            self.reset_diag_cache();
            return Ok(GeneralExpr::BuiltinCall { name: format!("buf:{method}"), args: b_args });
        }
        let recv_hint = self.expr_diag_hint(callee);
        let recv_e = self.lower_expr(callee, out)?;
        let recv_var = if matches!(recv_e, GeneralExpr::Var(_)) {
            self.alloc_var()
        } else {
            self.alloc_temp_var()
        };
        out.push(GeneralStmt::AssignVar { var: recv_var, expr: recv_e });
        let fn_e = GeneralExpr::TableGet {
            table: Box::new(GeneralExpr::Var(recv_var)),
            key: Box::new(GeneralExpr::ConstStr(m_sid)),
        };
        let (full_args, _) =
            self.lower_call_arg_list(args, Some(GeneralExpr::Var(recv_var)), out)?;
        self.emit_line_if_changed(eff_line, out);
        self.emit_diag(m_hint, recv_hint, out);
        self.reset_diag_cache();
        Ok(GeneralExpr::Call { callee: Box::new(fn_e), args: full_args })
    }

    fn lower_call_callee(
        &mut self,
        callee: &LuaAstExpr,
        clean_callee: &LuaAstExpr,
        callee_hint: u32,
        eff_line: u32,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(GeneralExpr, bool, u32), JitMutatorError> {
        if !self.shared.bind_mutator_params {
            if let LuaAstExpr::Field(base, field) = clean_callee {
                let bh = self.expr_diag_hint(base);
                let before_b = out.len();
                let be = self.lower_expr(base, out)?;
                let b_emitted = out.len() > before_b;
                let will_b = self.will_emit_meta(eff_line, true, callee_hint, bh);
                let be = self.spill_if_emitted(be, b_emitted, will_b, out);
                let f_sid = self.shared.intern_const(field.as_bytes().to_vec());
                let tg = GeneralExpr::TableGet {
                    table: Box::new(be),
                    key: Box::new(GeneralExpr::ConstStr(f_sid)),
                };
                return Ok((tg, false, bh));
            }
        }
        let before_callee = out.len();
        let ce = self.lower_expr(callee, out)?;
        Ok((ce, out.len() > before_callee, DIAG_NONE))
    }

    pub(super) fn lower_call(
        &mut self,
        callee: &LuaAstExpr,
        method: Option<&str>,
        args: &[LuaAstExpr],
        call_line: Option<u32>,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<GeneralExpr, JitMutatorError> {
        let eff_line = call_line.unwrap_or(self.current_line);
        if let Some(m) = method {
            return self.lower_method_call(callee, m, args, eff_line, out);
        }
        let clean_callee = strip_lined_expr(callee);
        if !self.has_custom_env() {
            if let Some(host_expr) = self.try_lower_host_call(clean_callee, args, out)? {
                self.emit_line_if_changed(eff_line, out);
                self.emit_diag(DIAG_NONE, DIAG_NONE, out);
                self.reset_diag_cache();
                return Ok(host_expr);
            }
            if let Some(bname) = self.resolve_static_builtin_name(clean_callee) {
                self.record_builtin_capability_flags(&bname);
                if !(self.shared.bind_mutator_params && is_vm_only_builtin(&bname))
                    && GeneralBuiltin::from_user_name(&bname).is_some()
                {
                    let (lowered_args, keep_last_diag) =
                        self.lower_call_arg_list(args, None, out)?;
                    if !keep_last_diag {
                        self.emit_line_if_changed(eff_line, out);
                        self.emit_diag(DIAG_NONE, DIAG_NONE, out);
                    }
                    self.reset_diag_cache();
                    return Ok(GeneralExpr::BuiltinCall { name: bname, args: lowered_args });
                }
                if self.is_forbidden_builtin_call(&bname) {
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "unsupported global or stdlib call '{bname}'"
                    )));
                }
            }
        }
        let callee_hint = self.expr_diag_hint(callee);
        let (mut callee_e, callee_emitted, callee_h1) =
            self.lower_call_callee(callee, clean_callee, callee_hint, eff_line, out)?;
        let mut args_out = Vec::new();
        let (lowered_args, keep_last_diag) = self.lower_call_arg_list(args, None, &mut args_out)?;
        if !args_out.is_empty() {
            if !is_pure_operand_expr(&callee_e) {
                let cv = self.alloc_temp_var();
                out.push(GeneralStmt::AssignVar { var: cv, expr: callee_e });
                callee_e = GeneralExpr::Var(cv);
            }
            out.extend(args_out);
        }
        let will_meta = self.will_emit_meta(eff_line, true, callee_hint, callee_h1);
        callee_e = self.spill_if_emitted(callee_e, callee_emitted, will_meta, out);
        if !keep_last_diag {
            self.emit_line_if_changed(eff_line, out);
            self.emit_diag(callee_hint, callee_h1, out);
        }
        self.reset_diag_cache();
        Ok(GeneralExpr::Call { callee: Box::new(callee_e), args: lowered_args })
    }

    fn resolve_static_builtin_name(&self, clean_callee: &LuaAstExpr) -> Option<String> {
        match clean_callee {
            LuaAstExpr::Ident(id) if self.lookup_var(id).is_none() => Some(id.clone()),
            LuaAstExpr::Field(obj, f) => match strip_lined_expr(obj) {
                LuaAstExpr::Ident(id)
                    if self.lookup_var(id).is_none()
                        && id != "_G"
                        && id != "_ENV"
                        && self
                            .shared
                            .host_schema
                            .is_none_or(|s| s.lookup_module_id(id).is_none()) =>
                {
                    Some(format!("{}.{f}", if id == "cit" { "boajit" } else { id.as_str() }))
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn is_forbidden_builtin_call(&self, bname: &str) -> bool {
        if !self.shared.bind_mutator_params {
            return false;
        }
        let is_forbidden_ns = bname.split_once('.').is_some_and(|(ns, _)| {
            matches!(
                ns,
                "os" | "io"
                    | "package"
                    | "debug"
                    | "string"
                    | "table"
                    | "math"
                    | "utf8"
                    | "bit32"
                    | "coroutine"
                    | "cit"
                    | "boajit"
                    | "luafl"
            )
        });
        let is_forbidden_global = matches!(
            bname,
            "require" | "dofile" | "loadfile" | "load" | "loadstring" | "collectgarbage"
        );
        is_forbidden_ns || is_forbidden_global
    }

    fn try_lower_host_call(
        &mut self,
        callee: &LuaAstExpr,
        args: &[LuaAstExpr],
        out: &mut Vec<GeneralStmt>,
    ) -> Result<Option<GeneralExpr>, JitMutatorError> {
        let fn_id_opt = match callee {
            LuaAstExpr::Ident(id) if self.lookup_var(id).is_none() => {
                self.shared.host_schema.and_then(|s| s.lookup_global_fn(id))
            }
            LuaAstExpr::Field(obj, f) => match &**obj {
                LuaAstExpr::Ident(m) if self.lookup_var(m).is_none() => {
                    self.shared.host_schema.and_then(|s| s.lookup_module_fn(m, f))
                }
                _ => None,
            },
            _ => None,
        };
        let Some(fn_id) = fn_id_opt else {
            return Ok(None);
        };
        let mut full_args = Vec::with_capacity(1 + args.len());
        full_args.push(GeneralExpr::Int(i64::from(fn_id)));
        for a in args {
            full_args.push(self.lower_expr(a, out)?);
        }
        Ok(Some(GeneralExpr::BuiltinCall {
            name: String::from(INTERNAL_HOST_CALL_NAME),
            args: full_args,
        }))
    }
}
