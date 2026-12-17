//! AST-to-General-IR lowerer (`boajit::jit::mutator_jit::general::lower`).
//!
//! Resolves lexical scopes, upvalue captures across nested/recursive functions, labels (`::lbl::`)
//! and `goto` jumps, multi-return unpacking, and table/method calls into [`GeneralIrProgram`].

mod assign_and_expr;
mod calls;
mod diag;
mod labels;
mod scope_analysis;

use std::collections::{HashMap, HashSet};

use rustc_hash::FxHashMap;

use self::labels::LabelInfo;
use self::scope_analysis::collect_captured_vars_in_stmts;
pub(crate) use self::scope_analysis::{collect_idents_in_stmts, stmts_assign_ident};
use super::{GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralIrProgram, GeneralStmt};
use crate::jit::mutator_jit::lua_parser::{LuaAstExpr, LuaAstStmt};
use crate::jit::mutator_jit::JitMutatorError;

pub(super) const STRING_METHODS: &[&str] = &[
    "sub", "find", "match", "gmatch", "gsub", "rep", "reverse", "upper", "lower", "byte", "len",
    "format", "char", "dump", "pack", "packsize", "unpack",
];

#[inline]
pub(super) fn split_local_attr(raw: &str) -> (&str, Option<&str>) {
    match raw.split_once('\0') {
        Some((base, attr)) => (base, Some(attr)),
        None => (raw, None),
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum VarBinding {
    Local(u32),
    Upval(u32),
    Buf,
    MaxSize,
}

pub(super) struct SharedLowerCtx<'h> {
    sub_funcs: Vec<GeneralFuncIr>,
    constants: Vec<Vec<u8>>,
    const_index: FxHashMap<Vec<u8>, u32>,
    next_upval: u32,
    upval_names: Vec<String>,
    pub(super) uses_donors: bool,
    pub(super) uses_cross_call_state: bool,
    pub(super) uses_testcase_state: bool,
    pub(super) bind_mutator_params: bool,
    pub(super) host_schema: Option<&'h crate::lua::host::HostSchema>,
    builtin_wrappers: HashMap<String, u32>,
}

impl<'h> SharedLowerCtx<'h> {
    fn new(
        host_schema: Option<&'h crate::lua::host::HostSchema>,
        bind_mutator_params: bool,
    ) -> Self {
        let mut const_index = FxHashMap::default();
        const_index.insert(Vec::new(), 0);
        Self {
            sub_funcs: Vec::new(),
            constants: vec![Vec::new()], // index 0 is always b""
            const_index,
            next_upval: 0,
            upval_names: Vec::new(),
            uses_donors: false,
            uses_cross_call_state: false,
            uses_testcase_state: false,
            bind_mutator_params,
            host_schema,
            builtin_wrappers: HashMap::new(),
        }
    }

    pub(super) fn intern_const(&mut self, bytes: Vec<u8>) -> u32 {
        if let Some(&idx) = self.const_index.get(&bytes) {
            return idx;
        }
        let idx = self.constants.len() as u32;
        self.const_index.insert(bytes.clone(), idx);
        self.constants.push(bytes);
        idx
    }

    fn alloc_upval(&mut self, name: &str) -> u32 {
        let id = self.next_upval;
        self.next_upval = self.next_upval.saturating_add(1);
        self.upval_names.push(name.to_string());
        id
    }

    pub(super) fn get_or_create_builtin_wrapper(&mut self, name: &str) -> u32 {
        if let Some(&pid) = self.builtin_wrappers.get(name) {
            return pid;
        }
        let pid = self.sub_funcs.len() as u32;
        let func_ir = GeneralFuncIr {
            num_vars: 0,
            num_params: 0,
            param_vars: Vec::new(),
            param_upvals: Vec::new(),
            local_upvals: Vec::new(),
            is_vararg: true,
            num_labels: 0,
            debug_name: Some(name.to_string()),
            linedefined: 0,
            lastlinedefined: 0,
            param_names: Vec::new(),
            local_debug: Vec::new(),
            stmts: vec![GeneralStmt::Return(vec![GeneralExpr::BuiltinCall {
                name: name.to_string(),
                args: vec![GeneralExpr::VarargFirst],
            }])],
        };
        self.sub_funcs.push(func_ir);
        self.builtin_wrappers.insert(name.to_string(), pid);
        pid
    }
}

pub(super) struct FuncLowerer<'a, 'h> {
    pub(super) shared: &'a mut SharedLowerCtx<'h>,
    scopes: Vec<HashMap<String, VarBinding>>,
    const_scopes: Vec<HashSet<String>>,
    close_scopes: Vec<Vec<u32>>,
    scope_vars: Vec<Vec<u32>>,
    scope_debug_idxs: Vec<Vec<usize>>,
    local_debug: Vec<super::ir::LocalVarDebug>,
    local_counts: Vec<usize>,
    declared_preamble_locals: HashSet<String>,
    loop_close_depths: Vec<usize>,
    local_upvals: Vec<u32>,
    captured_names: HashSet<String>,
    label_scopes: Vec<HashMap<String, LabelInfo>>,
    next_var: u32,
    next_label: u32,
    current_line: u32,
    last_diag_hint: u64,
    temp_clear_vars: Vec<u32>,
    loop_depth: usize,
    is_top_level: bool,
    in_preamble: bool,
}

/// Lower a parsed Lua 5.4 mutator chunk `(params, body)` into a [`GeneralIrProgram`].
pub fn lower_general_lua_program(
    params: &[String],
    body: &[LuaAstStmt],
) -> Result<GeneralIrProgram, JitMutatorError> {
    lower_general_lua_program_with_preamble(params, &[], body)
}

/// Lower a parsed Lua 5.4 mutator chunk with optional module-level `pre_stmts` into a [`GeneralIrProgram`].
pub fn lower_general_lua_program_with_preamble(
    params: &[String],
    pre_stmts: &[LuaAstStmt],
    body: &[LuaAstStmt],
) -> Result<GeneralIrProgram, JitMutatorError> {
    lower_general_lua_program_with_preamble_and_host(params, pre_stmts, body, None)
}

/// Lower a parsed Lua 5.4 mutator chunk with optional `pre_stmts` and custom
/// [`crate::lua::host::HostSchema`], binding the mutator ABI parameters (`buf`, `max_size`).
pub(crate) fn lower_general_lua_program_with_preamble_and_host(
    params: &[String],
    pre_stmts: &[LuaAstStmt],
    body: &[LuaAstStmt],
    host_schema: Option<&crate::lua::host::HostSchema>,
) -> Result<GeneralIrProgram, JitMutatorError> {
    lower_general_lua_program_with_options(params, pre_stmts, body, host_schema, true)
}

/// Lower a parsed Lua 5.4 chunk with explicit control over whether mutator ABI parameters
/// (`buf`, `max_size`) are pre-bound in the root scope (`true` for LuAFL mutators, `false` for
/// general [`crate::lua::Lua`] VM chunks and standalone [`crate::lua::LuaFunction`] chunks).
pub(crate) fn lower_general_lua_program_with_options(
    params: &[String],
    pre_stmts: &[LuaAstStmt],
    body: &[LuaAstStmt],
    host_schema: Option<&crate::lua::host::HostSchema>,
    bind_mutator_params: bool,
) -> Result<GeneralIrProgram, JitMutatorError> {
    lower_general_lua_program_full(params, pre_stmts, body, host_schema, bind_mutator_params, false)
}

fn setup_root_env_binding(
    bind_custom_env_upval: bool,
    bind_mutator_params: bool,
    pre_stmts: &[LuaAstStmt],
    body: &[LuaAstStmt],
    shared: &mut SharedLowerCtx<'_>,
    captured: &mut HashSet<String>,
    root_scope: &mut HashMap<String, VarBinding>,
) -> Option<u32> {
    if bind_custom_env_upval {
        let env_uv = shared.alloc_upval("_ENV");
        captured.insert(String::from("_ENV"));
        root_scope.insert(String::from("_ENV"), VarBinding::Upval(env_uv));
        None
    } else if !bind_mutator_params
        && (stmts_assign_ident(pre_stmts, "_ENV") || stmts_assign_ident(body, "_ENV"))
    {
        let env_uv = shared.alloc_upval("_ENV");
        captured.insert(String::from("_ENV"));
        root_scope.insert(String::from("_ENV"), VarBinding::Upval(env_uv));
        Some(env_uv)
    } else {
        None
    }
}

/// Lower a parsed Lua 5.4 chunk with optional custom chunk-level `_ENV` upvalue binding (for `load`).
pub(crate) fn lower_general_lua_program_full(
    params: &[String],
    pre_stmts: &[LuaAstStmt],
    body: &[LuaAstStmt],
    host_schema: Option<&crate::lua::host::HostSchema>,
    bind_mutator_params: bool,
    bind_custom_env_upval: bool,
) -> Result<GeneralIrProgram, JitMutatorError> {
    let mutated_preamble_locals =
        crate::jit::mutator_jit::state_store::collect_mutated_preamble_locals(pre_stmts, body);
    let persist_preamble = !mutated_preamble_locals.is_empty();
    let buf_name = params.first().map_or("buf", String::as_str);
    let max_size_name = params.get(1).map_or("max_size", String::as_str);
    let cache_readonly = !persist_preamble
        && crate::jit::mutator_jit::state_store::is_cacheable_readonly_preamble(
            pre_stmts,
            buf_name,
            max_size_name,
        );
    if !persist_preamble && !cache_readonly && !pre_stmts.is_empty() {
        let mut combined = Vec::with_capacity(pre_stmts.len() + body.len());
        combined.extend(pre_stmts.iter().cloned());
        combined.extend(body.iter().cloned());
        return lower_general_lua_program_full(
            params,
            &[],
            &combined,
            host_schema,
            bind_mutator_params,
            bind_custom_env_upval,
        );
    }
    let has_preamble = persist_preamble || cache_readonly;
    let mut shared = SharedLowerCtx::new(host_schema, bind_mutator_params);
    let mut captured = HashSet::new();
    collect_captured_vars_in_stmts(pre_stmts, &mut captured);
    collect_captured_vars_in_stmts(body, &mut captured);
    let mut root_scope = if bind_mutator_params {
        HashMap::from([
            (buf_name.to_string(), VarBinding::Buf),
            (max_size_name.to_string(), VarBinding::MaxSize),
        ])
    } else {
        HashMap::new()
    };
    let top_env_assign_uv = setup_root_env_binding(
        bind_custom_env_upval,
        bind_mutator_params,
        pre_stmts,
        body,
        &mut shared,
        &mut captured,
        &mut root_scope,
    );
    let mut num_persistent_upvalues = u32::from(bind_custom_env_upval);
    if has_preamble {
        num_persistent_upvalues += bind_preamble_upvals(
            pre_stmts,
            &mutated_preamble_locals,
            &mut shared,
            &mut captured,
            &mut root_scope,
        );
    }
    let mut lowerer =
        FuncLowerer::new(&mut shared, root_scope, HashSet::new(), captured, true, has_preamble);
    let (close_after_pre, locals_after_pre, names_after_pre) =
        lowerer.predeclare_block_labels_with_offset(pre_stmts, 0, 0, Vec::new())?;
    let _ = lowerer.predeclare_block_labels_with_offset(
        body,
        close_after_pre,
        locals_after_pre,
        names_after_pre,
    )?;
    let stmts = emit_preamble_and_body_stmts(
        &mut lowerer,
        pre_stmts,
        body,
        bind_mutator_params.then_some(max_size_name),
        has_preamble,
        persist_preamble,
    )?;
    let stmts = prepend_root_env_init(top_env_assign_uv, stmts);
    let num_vars = lowerer.next_var;
    let num_labels = lowerer.next_label;
    let main_local_debug = lowerer.local_debug;
    Ok(finish_general_ir_program(
        shared,
        num_vars,
        num_labels,
        main_local_debug,
        stmts,
        num_persistent_upvalues,
    ))
}

fn prepend_root_env_init(
    top_env_assign_uv: Option<u32>,
    mut stmts: Vec<GeneralStmt>,
) -> Vec<GeneralStmt> {
    let Some(env_uv) = top_env_assign_uv else {
        return stmts;
    };
    let mut init_env = vec![
        GeneralStmt::AllocUpvalCell(env_uv),
        GeneralStmt::AssignUpval { upval: env_uv, expr: GeneralExpr::GetGlobalEnv },
    ];
    init_env.append(&mut stmts);
    init_env
}

fn finish_general_ir_program(
    shared: SharedLowerCtx<'_>,
    num_vars: u32,
    num_labels: u32,
    local_debug: Vec<super::ir::LocalVarDebug>,
    stmts: Vec<GeneralStmt>,
    num_persistent_upvalues: u32,
) -> GeneralIrProgram {
    let main_func = GeneralFuncIr {
        num_vars,
        num_params: 0,
        param_vars: Vec::new(),
        param_upvals: Vec::new(),
        local_upvals: Vec::new(),
        is_vararg: false,
        num_labels,
        debug_name: None,
        linedefined: 0,
        lastlinedefined: 0,
        param_names: Vec::new(),
        local_debug,
        stmts,
    };
    GeneralIrProgram {
        main_func,
        sub_funcs: shared.sub_funcs,
        num_upvalues: shared.next_upval,
        num_persistent_upvalues,
        uses_cross_call_state: shared.uses_cross_call_state || num_persistent_upvalues > 0,
        uses_testcase_state: shared.uses_testcase_state,
        constants: shared.constants,
        uses_donors: shared.uses_donors,
        upval_names: shared.upval_names,
    }
}

fn emit_preamble_and_body_stmts(
    lowerer: &mut FuncLowerer<'_, '_>,
    pre_stmts: &[LuaAstStmt],
    body: &[LuaAstStmt],
    max_size_name: Option<&str>,
    has_preamble: bool,
    persist_preamble: bool,
) -> Result<Vec<GeneralStmt>, JitMutatorError> {
    let mut stmts = Vec::new();
    if let Some(ms_name) = max_size_name {
        if stmts_assign_ident(pre_stmts, ms_name) || stmts_assign_ident(body, ms_name) {
            let (ms_bind, _) = lowerer.bind_local(ms_name, false);
            lowerer.emit_assign_binding(ms_bind, GeneralExpr::GetMaxSize, &mut stmts);
        }
    }
    if has_preamble {
        let mut init_stmts = Vec::new();
        for s in pre_stmts {
            if persist_preamble && matches!(s, LuaAstStmt::FuncDecl { .. }) {
                lowerer.lower_stmt(s, &mut stmts)?;
            } else {
                lowerer.lower_stmt(s, &mut init_stmts)?;
            }
        }
        if !init_stmts.is_empty() {
            stmts.push(GeneralStmt::IfPreambleNotHydrated(init_stmts));
        }
        lowerer.in_preamble = false;
    }
    for s in body {
        lowerer.lower_stmt(s, &mut stmts)?;
    }
    lowerer.pop_scope_with_close(&mut stmts);
    Ok(stmts)
}

fn bind_preamble_upvals(
    pre_stmts: &[LuaAstStmt],
    mutated_preamble_locals: &HashSet<String>,
    shared: &mut SharedLowerCtx<'_>,
    captured: &mut HashSet<String>,
    root_scope: &mut HashMap<String, VarBinding>,
) -> u32 {
    for pass_mutated in [true, false] {
        for s in pre_stmts {
            if let LuaAstStmt::Local { names, .. } = s {
                for raw_n in names {
                    let (n, _) = split_local_attr(raw_n);
                    if mutated_preamble_locals.contains(n) == pass_mutated {
                        captured.insert(n.to_string());
                        root_scope
                            .entry(n.to_string())
                            .or_insert_with(|| VarBinding::Upval(shared.alloc_upval(n)));
                    }
                }
            }
        }
    }
    let num_persistent =
        mutated_preamble_locals.iter().filter(|n| root_scope.contains_key(n.as_str())).count()
            as u32;
    for s in pre_stmts {
        if let LuaAstStmt::FuncDecl { name, .. } = s {
            captured.insert(name.clone());
            root_scope
                .entry(name.clone())
                .or_insert_with(|| VarBinding::Upval(shared.alloc_upval(name)));
        }
    }
    num_persistent
}

impl<'a, 'h> FuncLowerer<'a, 'h> {
    fn new(
        shared: &'a mut SharedLowerCtx<'h>,
        root_scope: HashMap<String, VarBinding>,
        root_consts: HashSet<String>,
        captured_names: HashSet<String>,
        is_top_level: bool,
        in_preamble: bool,
    ) -> Self {
        Self {
            shared,
            scopes: vec![root_scope],
            const_scopes: vec![root_consts],
            close_scopes: vec![Vec::new()],
            scope_vars: vec![Vec::new()],
            scope_debug_idxs: vec![Vec::new()],
            local_debug: Vec::new(),
            local_counts: vec![0],
            declared_preamble_locals: HashSet::new(),
            loop_close_depths: Vec::new(),
            local_upvals: Vec::new(),
            captured_names,
            label_scopes: vec![HashMap::new()],
            next_var: 0,
            next_label: 0,
            current_line: 0,
            last_diag_hint: u64::MAX,
            temp_clear_vars: Vec::new(),
            loop_depth: 0,
            is_top_level,
            in_preamble,
        }
    }

    pub(super) fn alloc_var(&mut self) -> u32 {
        let v = self.next_var;
        self.next_var = self.next_var.saturating_add(1);
        v
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
        self.const_scopes.push(HashSet::new());
        self.close_scopes.push(Vec::new());
        self.scope_vars.push(Vec::new());
        self.scope_debug_idxs.push(Vec::new());
        self.local_counts.push(0);
        self.label_scopes.push(HashMap::new());
    }

    fn pop_scope_with_close(&mut self, out: &mut Vec<GeneralStmt>) {
        let is_inner = self.scopes.len() > 1;
        self.scopes.pop();
        self.const_scopes.pop();
        self.local_counts.pop();
        self.label_scopes.pop();
        if let Some(didxs) = self.scope_debug_idxs.pop() {
            if is_inner && self.current_line > 0 {
                for idx in didxs {
                    if let Some(ld) = self.local_debug.get_mut(idx) {
                        ld.end_line = self.current_line;
                    }
                }
            }
        }
        if let Some(close_vars) = self.close_scopes.pop() {
            out.extend(close_vars.into_iter().rev().map(GeneralStmt::CloseVar));
        }
        if let Some(vars) = self.scope_vars.pop() {
            if is_inner && !self.shared.bind_mutator_params {
                out.extend(vars.into_iter().map(GeneralStmt::ClearVar));
            }
        }
    }

    pub(super) fn emit_all_active_closes(&self, out: &mut Vec<GeneralStmt>) {
        let iter = self.close_scopes.iter().rev().flat_map(|s| s.iter().rev().copied());
        out.extend(iter.map(GeneralStmt::CloseVar));
    }

    pub(super) fn has_active_close_vars(&self) -> bool {
        self.close_scopes.iter().any(|s| !s.is_empty())
    }

    pub(super) fn lookup_var(&self, name: &str) -> Option<VarBinding> {
        self.scopes.iter().rev().find_map(|s| s.get(name).copied())
    }

    /// Look up `name` along with whether it comes from an enclosing function's upvalue frame
    /// (`true`) versus a local/parameter declared in the current function (`false`).
    pub(super) fn lookup_var_with_origin(&self, name: &str) -> Option<(VarBinding, bool)> {
        for (idx, scope) in self.scopes.iter().enumerate().rev() {
            if let Some(&b) = scope.get(name) {
                let is_inherited_upval =
                    !self.is_top_level && idx == 0 && matches!(b, VarBinding::Upval(_));
                return Some((b, is_inherited_upval));
            }
        }
        None
    }

    pub(super) fn const_assign_error(&self, name: &str) -> JitMutatorError {
        if self.current_line > 0 {
            JitMutatorError::SyntaxError(format!(
                ":{}: attempt to assign to const variable '{name}'",
                self.current_line
            ))
        } else {
            JitMutatorError::SyntaxError(format!("attempt to assign to const variable '{name}'"))
        }
    }

    pub(super) fn has_custom_env(&self) -> bool {
        self.lookup_var("_ENV").is_some()
    }

    pub(super) fn env_expr(&self) -> GeneralExpr {
        match self.lookup_var("_ENV") {
            Some(VarBinding::Local(v)) => GeneralExpr::Var(v),
            Some(VarBinding::Upval(u)) => GeneralExpr::Upval(u),
            Some(VarBinding::Buf) => GeneralExpr::GetBuf,
            Some(VarBinding::MaxSize) => GeneralExpr::GetMaxSize,
            None => GeneralExpr::GetGlobalEnv,
        }
    }

    pub(super) fn is_const_var(&self, name: &str) -> bool {
        self.scopes
            .iter()
            .rev()
            .zip(self.const_scopes.iter().rev())
            .find(|(s, _)| s.contains_key(name))
            .is_some_and(|(_, cs)| cs.contains(name))
    }

    fn bind_local(&mut self, name: &str, force_upval: bool) -> (VarBinding, Option<u32>) {
        if let Some(cnt) = self.local_counts.last_mut() {
            *cnt = cnt.saturating_add(1);
        }
        if self.in_preamble
            && self.scopes.len() == 1
            && self.declared_preamble_locals.insert(name.to_string())
        {
            if let Some(&b @ VarBinding::Upval(_)) = self.scopes[0].get(name) {
                if let Some(ctop) = self.const_scopes.last_mut() {
                    ctop.remove(name);
                }
                return (b, None);
            }
        }
        let mut loop_alloc_uv = None;
        let has_visible_labels = self.label_scopes.iter().any(|ls| !ls.is_empty());
        let binding = if force_upval || self.captured_names.contains(name) {
            let uv = self.shared.alloc_upval(name);
            if self.loop_depth > 0 || has_visible_labels || !self.shared.bind_mutator_params {
                loop_alloc_uv = Some(uv);
            } else if !self.is_top_level {
                self.local_upvals.push(uv);
            }
            VarBinding::Upval(uv)
        } else {
            let v = self.alloc_var();
            if let Some(sv) = self.scope_vars.last_mut() {
                sv.push(v);
            }
            VarBinding::Local(v)
        };
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name.to_string(), binding);
        }
        if let Some(ctop) = self.const_scopes.last_mut() {
            ctop.remove(name);
        }
        (binding, loop_alloc_uv)
    }

    fn register_local_attr(
        &mut self,
        name: &str,
        attr: Option<&str>,
        binding: VarBinding,
        out: &mut Vec<GeneralStmt>,
    ) {
        let Some(a) = attr else {
            return;
        };
        if a == "const" || a == "close" {
            if let Some(ctop) = self.const_scopes.last_mut() {
                ctop.insert(name.to_string());
            }
        }
        if a == "close" {
            let close_var = match binding {
                VarBinding::Local(v) => v,
                VarBinding::Upval(uv) => {
                    let cv = self.alloc_var();
                    out.push(GeneralStmt::AssignVar { var: cv, expr: GeneralExpr::Upval(uv) });
                    cv
                }
                VarBinding::Buf | VarBinding::MaxSize => return,
            };
            let name_sid = self.shared.intern_const(name.as_bytes().to_vec());
            out.push(GeneralStmt::ExprStmt(GeneralExpr::BuiltinCall {
                name: String::from("__cit.tbc_mark"),
                args: vec![GeneralExpr::Var(close_var), GeneralExpr::ConstStr(name_sid)],
            }));
            if let Some(cl_top) = self.close_scopes.last_mut() {
                cl_top.push(close_var);
            }
        }
    }

    pub(super) fn emit_assign_binding(
        &self,
        binding: VarBinding,
        expr: GeneralExpr,
        out: &mut Vec<GeneralStmt>,
    ) {
        match binding {
            VarBinding::Local(var) => out.push(GeneralStmt::AssignVar { var, expr }),
            VarBinding::Upval(upval) => out.push(GeneralStmt::AssignUpval { upval, expr }),
            VarBinding::Buf => out.push(GeneralStmt::AssignBuf { expr }),
            VarBinding::MaxSize => {}
        }
    }

    pub(super) fn lower_sub_function(
        &mut self,
        params: &[String],
        is_vararg: bool,
        body: &[LuaAstStmt],
    ) -> Result<u32, JitMutatorError> {
        self.lower_sub_function_named(params, is_vararg, body, None)
    }

    fn bind_subfunc_params(&mut self, params: &[String]) -> (Vec<u32>, Vec<(u32, u32)>) {
        self.push_scope();
        let mut param_vars = Vec::with_capacity(params.len());
        let mut param_upvals = Vec::new();
        for p in params {
            let pv = self.alloc_var();
            param_vars.push(pv);
            if self.captured_names.contains(p) {
                let uv = self.shared.alloc_upval(p);
                self.local_upvals.push(uv);
                param_upvals.push((pv, uv));
                self.record_debug_local(p, super::ir::DebugLocalSlot::Upval(uv), 0);
                if let Some(top) = self.scopes.last_mut() {
                    top.insert(p.clone(), VarBinding::Upval(uv));
                }
            } else {
                self.record_debug_local(p, super::ir::DebugLocalSlot::Var(pv), 0);
                if let Some(top) = self.scopes.last_mut() {
                    top.insert(p.clone(), VarBinding::Local(pv));
                }
            }
        }
        (param_vars, param_upvals)
    }

    pub(super) fn lower_sub_function_named(
        &mut self,
        params: &[String],
        is_vararg: bool,
        body: &[LuaAstStmt],
        debug_name: Option<String>,
    ) -> Result<u32, JitMutatorError> {
        let (linedefined, body_after_head) = match body.first() {
            Some(LuaAstStmt::Line(ln)) => (*ln, &body[1..]),
            _ => (0, body),
        };
        let (lastlinedefined, trim_body) = match body_after_head.last() {
            Some(LuaAstStmt::Line(ln)) => (*ln, &body_after_head[..body_after_head.len() - 1]),
            _ => (linedefined, body_after_head),
        };
        let mut inner_captured = HashSet::new();
        collect_captured_vars_in_stmts(trim_body, &mut inner_captured);

        let mut inherited_scope = HashMap::new();
        let mut inherited_consts = HashSet::new();
        for (scope, cscope) in self.scopes.iter().zip(self.const_scopes.iter()) {
            for (k, &v) in scope {
                if matches!(v, VarBinding::Upval(_) | VarBinding::Buf | VarBinding::MaxSize) {
                    inherited_scope.insert(k.clone(), v);
                    if cscope.contains(k) {
                        inherited_consts.insert(k.clone());
                    } else {
                        inherited_consts.remove(k);
                    }
                }
            }
        }

        let mut sub_lowerer = FuncLowerer::new(
            self.shared,
            inherited_scope,
            inherited_consts,
            inner_captured,
            false,
            false,
        );
        let (param_vars, param_upvals) = sub_lowerer.bind_subfunc_params(params);
        let mut stmts = Vec::new();
        if linedefined > 0
            && !trim_body.is_empty()
            && !matches!(trim_body.first(), Some(LuaAstStmt::Line(_)))
        {
            sub_lowerer.emit_line_if_changed(linedefined, &mut stmts);
        }
        stmts.extend(sub_lowerer.lower_scoped_block(trim_body)?);
        if lastlinedefined > 0
            && !matches!(stmts.last(), Some(GeneralStmt::Return(_) | GeneralStmt::TailCall { .. }))
        {
            sub_lowerer.emit_line_if_changed(lastlinedefined, &mut stmts);
        }
        sub_lowerer.check_subfunc_upval_limit(
            &stmts,
            &sub_lowerer.local_upvals,
            &param_upvals,
            linedefined,
        )?;
        let (num_vars, num_labels, local_upvals, local_debug) = (
            sub_lowerer.next_var,
            sub_lowerer.next_label,
            sub_lowerer.local_upvals,
            sub_lowerer.local_debug,
        );
        let proto_id = self.shared.sub_funcs.len() as u32;
        self.shared.sub_funcs.push(GeneralFuncIr {
            num_vars,
            num_params: params.len() as u32,
            param_vars,
            param_upvals,
            local_upvals,
            is_vararg,
            num_labels,
            debug_name,
            linedefined,
            lastlinedefined,
            param_names: params.to_vec(),
            local_debug,
            stmts,
        });
        Ok(proto_id)
    }

    fn lower_scoped_block(
        &mut self,
        body: &[LuaAstStmt],
    ) -> Result<Vec<GeneralStmt>, JitMutatorError> {
        self.reset_diag_cache();
        self.push_scope();
        self.predeclare_block_labels(body)?;
        let mut b = Vec::with_capacity(body.len());
        for s in body {
            self.lower_stmt(s, &mut b)?;
        }
        self.pop_scope_with_close(&mut b);
        self.reset_diag_cache();
        Ok(b)
    }

    fn lower_while_stmt(
        &mut self,
        cond: &LuaAstExpr,
        body: &[LuaAstStmt],
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(), JitMutatorError> {
        self.loop_close_depths.push(self.close_scopes.len());
        self.loop_depth += 1;
        let b = self.lower_scoped_block(body)?;
        self.loop_depth -= 1;
        self.loop_close_depths.pop();
        let mut cond_pre = Vec::new();
        let c = self.lower_expr(cond, &mut cond_pre)?;
        let cond_clears = core::mem::take(&mut self.temp_clear_vars);
        if cond_pre.is_empty() {
            out.push(GeneralStmt::While { cond: c, body: b });
        } else {
            let mut full_body = cond_pre;
            full_body.push(GeneralStmt::If {
                cond: c,
                then_body: Vec::new(),
                else_body: vec![GeneralStmt::Break],
            });
            full_body.extend(cond_clears.iter().copied().map(GeneralStmt::ClearVar));
            full_body.extend(b);
            out.push(GeneralStmt::While { cond: GeneralExpr::Bool(true), body: full_body });
        }
        out.extend(cond_clears.into_iter().map(GeneralStmt::ClearVar));
        Ok(())
    }

    fn lower_repeat_until_stmt(
        &mut self,
        body: &[LuaAstStmt],
        cond: &LuaAstExpr,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(), JitMutatorError> {
        self.loop_close_depths.push(self.close_scopes.len());
        self.loop_depth += 1;
        self.push_scope();
        self.predeclare_block_labels(body)?;
        if let Some(top) = self.label_scopes.last_mut() {
            for info in top.values_mut() {
                info.is_terminal = false;
            }
        }
        let mut b = Vec::new();
        for s in body {
            self.lower_stmt(s, &mut b)?;
        }
        let mut c = self.lower_expr(cond, &mut b)?;
        let cond_clears = core::mem::take(&mut self.temp_clear_vars);
        if self.close_scopes.last().is_some_and(|cs| !cs.is_empty())
            || (!self.shared.bind_mutator_params
                && self.scope_vars.last().is_some_and(|vs| !vs.is_empty()))
        {
            let cond_var = self.alloc_var();
            b.push(GeneralStmt::AssignVar { var: cond_var, expr: c });
            c = GeneralExpr::Var(cond_var);
        }
        self.pop_scope_with_close(&mut b);
        self.loop_depth -= 1;
        self.loop_close_depths.pop();
        out.push(GeneralStmt::RepeatUntil { body: b, cond: c });
        out.extend(cond_clears.into_iter().map(GeneralStmt::ClearVar));
        Ok(())
    }

    fn lower_stmt(
        &mut self,
        stmt: &LuaAstStmt,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(), JitMutatorError> {
        match stmt {
            LuaAstStmt::FuncDecl { name, params, body } => {
                let (binding, loop_uv) = self.bind_local(name, true);
                if let Some(uv) = loop_uv {
                    out.push(GeneralStmt::AllocUpvalCell(uv));
                }
                self.record_binding_debug(name, binding, false);
                let is_vararg = params.last().map(String::as_str) == Some("...");
                let fixed_params =
                    if is_vararg { &params[..params.len() - 1] } else { params.as_slice() };
                let proto_id = self.lower_sub_function_named(
                    fixed_params,
                    is_vararg,
                    body,
                    Some(name.clone()),
                )?;
                self.emit_assign_binding(binding, GeneralExpr::ClosureNew { proto_id }, out);
                Ok(())
            }
            LuaAstStmt::Line(ln) => {
                self.current_line = *ln;
                out.push(GeneralStmt::SetLine(*ln));
                Ok(())
            }
            LuaAstStmt::Local { names, inits } => {
                self.lower_local_stmt(names, inits, out)?;
                self.flush_temp_clears(out);
                Ok(())
            }
            LuaAstStmt::Assign { targets, values } => {
                self.lower_assign_stmt(targets, values, out)?;
                self.flush_temp_clears(out);
                Ok(())
            }
            LuaAstStmt::If { cond, then_body, else_body } => {
                let (branch_line, inner_cond) = match cond {
                    LuaAstExpr::Lined(ln, inner) => (Some(*ln), inner.as_ref()),
                    other => (None, other),
                };
                let mut c = self.lower_expr(inner_cond, out)?;
                if let Some(bln) = branch_line {
                    if bln > 0 && bln != self.current_line {
                        if !diag::is_pure_operand_expr(&c) {
                            let cv = self.alloc_temp_var();
                            out.push(GeneralStmt::AssignVar { var: cv, expr: c });
                            c = GeneralExpr::Var(cv);
                        }
                        self.emit_line_if_changed(bln, out);
                    }
                }
                let cond_clears = core::mem::take(&mut self.temp_clear_vars);
                let tb = self.lower_scoped_block(then_body)?;
                let eb = self.lower_scoped_block(else_body)?;
                out.push(GeneralStmt::If { cond: c, then_body: tb, else_body: eb });
                out.extend(cond_clears.into_iter().map(GeneralStmt::ClearVar));
                Ok(())
            }
            LuaAstStmt::While { cond, body } => self.lower_while_stmt(cond, body, out),
            LuaAstStmt::RepeatUntil { body, cond } => self.lower_repeat_until_stmt(body, cond, out),
            other => self.lower_loop_or_jump_stmt(other, out),
        }
    }

    fn lower_local_stmt(
        &mut self,
        names: &[String],
        inits: &[LuaAstExpr],
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(), JitMutatorError> {
        if names.len() > inits.len() && inits.last().is_some_and(Self::is_multi_ret_expr) {
            let head_len = inits.len() - 1;
            let mut head_tmps = Vec::with_capacity(head_len);
            for init_ast in &inits[..head_len] {
                let e = self.lower_expr(init_ast, out)?;
                let tv = self.alloc_var();
                out.push(GeneralStmt::AssignVar { var: tv, expr: e });
                head_tmps.push(tv);
            }
            let call_expr = self.lower_expr(&inits[head_len], out)?;
            let mut bindings = Vec::with_capacity(names.len());
            let mut tail_targets = Vec::with_capacity(names.len() - head_len);
            for (idx, raw_n) in names.iter().enumerate() {
                let (n, attr) = split_local_attr(raw_n);
                let (b, loop_uv) = self.bind_local(n, false);
                if let Some(uv) = loop_uv {
                    out.push(GeneralStmt::AllocUpvalCell(uv));
                }
                bindings.push((n, attr, b));
                if idx < head_len {
                    self.emit_assign_binding(b, GeneralExpr::Var(head_tmps[idx]), out);
                } else {
                    tail_targets.push(Self::binding_to_target(b));
                }
            }
            out.push(GeneralStmt::MultiAssignCall { call: call_expr, targets: tail_targets });
            for (n, attr, b) in bindings {
                self.record_binding_debug(n, b, true);
                self.register_local_attr(n, attr, b, out);
            }
            return Ok(());
        }
        let stmt_ln = self.current_line;
        let has_call_init = inits.iter().any(|e| {
            scope_analysis::ast_expr_has_call(e)
                || matches!(
                    crate::jit::mutator_jit::lua_parser_diag::strip_lined_expr(e),
                    LuaAstExpr::FuncLit { .. }
                )
        });
        let mut eval_inits = Vec::with_capacity(names.len());
        for i in 0..names.len() {
            let e = match inits.get(i) {
                Some(init_ast) => self.lower_expr(init_ast, out)?,
                None => GeneralExpr::Nil,
            };
            eval_inits.push(e);
        }
        for extra in inits.iter().skip(names.len()) {
            let e = self.lower_expr(extra, out)?;
            out.push(GeneralStmt::ExprStmt(e));
        }
        let multiline_init = stmt_ln > 0 && self.current_line > stmt_ln;
        for (raw_name, expr) in names.iter().zip(eval_inits) {
            let (name, attr) = split_local_attr(raw_name);
            let (b, loop_uv) = self.bind_local(name, false);
            if let Some(uv) = loop_uv {
                out.push(GeneralStmt::AllocUpvalCell(uv));
            }
            self.emit_assign_binding(b, expr, out);
            self.record_binding_debug(name, b, has_call_init || multiline_init);
            self.register_local_attr(name, attr, b, out);
        }
        Ok(())
    }

    fn lower_assign_stmt(
        &mut self,
        targets: &[LuaAstExpr],
        values: &[LuaAstExpr],
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(), JitMutatorError> {
        if targets.len() > values.len() && values.last().is_some_and(Self::is_multi_ret_expr) {
            let head_len = values.len() - 1;
            let mut prep_targets = Vec::with_capacity(targets.len());
            for t in targets {
                prep_targets.push(self.prepare_assign_target(t, out)?);
            }
            let mut head_tmps = Vec::with_capacity(head_len);
            for v_ast in &values[..head_len] {
                let val_e = self.lower_expr(v_ast, out)?;
                let tv = self.alloc_var();
                out.push(GeneralStmt::AssignVar { var: tv, expr: val_e });
                head_tmps.push(tv);
            }
            let call_expr = self.lower_expr(&values[head_len], out)?;
            let tail_targets = prep_targets.split_off(head_len);
            out.push(GeneralStmt::MultiAssignCall {
                call: call_expr,
                targets: tail_targets.clone(),
            });
            for (pt, tv) in prep_targets.into_iter().zip(head_tmps) {
                let extra = match pt {
                    GeneralAssignTarget::TableField { table_var, key_var } => {
                        Some((table_var, key_var))
                    }
                    _ => None,
                };
                Self::commit_prepared_target(pt, GeneralExpr::Var(tv), out);
                out.push(GeneralStmt::ClearVar(tv));
                if let Some((tbl_v, key_v)) = extra {
                    out.push(GeneralStmt::ClearVar(tbl_v));
                    out.push(GeneralStmt::ClearVar(key_v));
                }
            }
            for pt in tail_targets {
                if let GeneralAssignTarget::TableField { table_var, key_var } = pt {
                    out.push(GeneralStmt::ClearVar(table_var));
                    out.push(GeneralStmt::ClearVar(key_var));
                }
            }
            return Ok(());
        }
        if targets.len() == 1 && values.len() == 1 {
            return self.lower_single_assign(&targets[0], &values[0], out);
        }
        let mut prep_targets = Vec::with_capacity(targets.len());
        for t in targets {
            prep_targets.push(self.prepare_assign_target(t, out)?);
        }
        let mut tmp_vars = Vec::with_capacity(targets.len());
        for i in 0..targets.len() {
            let val_e = match values.get(i) {
                Some(v_ast) => self.lower_expr(v_ast, out)?,
                None => GeneralExpr::Nil,
            };
            let tv = self.alloc_var();
            out.push(GeneralStmt::AssignVar { var: tv, expr: val_e });
            tmp_vars.push(tv);
        }
        for (pt, tv) in prep_targets.into_iter().zip(tmp_vars) {
            let extra = match pt {
                GeneralAssignTarget::TableField { table_var, key_var } => {
                    Some((table_var, key_var))
                }
                _ => None,
            };
            Self::commit_prepared_target(pt, GeneralExpr::Var(tv), out);
            out.push(GeneralStmt::ClearVar(tv));
            if let Some((tbl_v, key_v)) = extra {
                out.push(GeneralStmt::ClearVar(tbl_v));
                out.push(GeneralStmt::ClearVar(key_v));
            }
        }
        Ok(())
    }

    fn lower_loop_or_jump_stmt(
        &mut self,
        stmt: &LuaAstStmt,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(), JitMutatorError> {
        match stmt {
            LuaAstStmt::ForRange { var, start, end, step, body } => {
                let s_e = self.lower_expr(start, out)?;
                let e_e = self.lower_expr(end, out)?;
                let st_e = match step {
                    Some(st) => self.lower_expr(st, out)?,
                    None => GeneralExpr::Int(1),
                };
                let bound_clears = core::mem::take(&mut self.temp_clear_vars);
                self.loop_close_depths.push(self.close_scopes.len());
                self.loop_depth += 1;
                self.push_scope();
                self.predeclare_block_labels(body)?;
                let loop_var = self.alloc_var();
                let mut b = Vec::new();
                if !self.captured_names.contains(var) && !stmts_assign_ident(body, var) {
                    self.record_debug_local(
                        var,
                        super::ir::DebugLocalSlot::Var(loop_var),
                        self.current_line,
                    );
                    if let Some(top) = self.scopes.last_mut() {
                        top.insert(var.clone(), VarBinding::Local(loop_var));
                    }
                } else {
                    let (binding, loop_uv) = self.bind_local(var, false);
                    self.record_binding_debug(var, binding, false);
                    if let Some(uv) = loop_uv {
                        b.push(GeneralStmt::AllocUpvalCell(uv));
                    }
                    self.emit_assign_binding(binding, GeneralExpr::Var(loop_var), &mut b);
                }
                for s in body {
                    self.lower_stmt(s, &mut b)?;
                }
                self.pop_scope_with_close(&mut b);
                self.loop_depth -= 1;
                self.loop_close_depths.pop();
                out.push(GeneralStmt::ForRange {
                    loop_var,
                    start: s_e,
                    end: e_e,
                    step: st_e,
                    body: b,
                });
                out.extend(bound_clears.into_iter().map(GeneralStmt::ClearVar));
            }
            LuaAstStmt::ForIn { vars, iter, body } => {
                self.lower_for_in_stmt(vars, iter, body, out)?;
            }
            LuaAstStmt::DoBlock(body) => {
                out.extend(self.lower_scoped_block(body)?);
            }
            LuaAstStmt::Break => {
                let start_depth = self
                    .loop_close_depths
                    .last()
                    .copied()
                    .unwrap_or_else(|| self.close_scopes.len().saturating_sub(1));
                for &cv in
                    self.close_scopes[start_depth..].iter().rev().flat_map(|s| s.iter().rev())
                {
                    out.push(GeneralStmt::CloseVar(cv));
                }
                out.push(GeneralStmt::Break);
            }
            LuaAstStmt::Goto(lbl) => self.lower_goto_stmt(lbl, out)?,
            LuaAstStmt::Label(lbl) => {
                self.reset_diag_cache();
                self.lower_label_stmt(lbl, out)?;
            }
            LuaAstStmt::Return(ret_opt) => {
                let exprs = match ret_opt {
                    Some(e) => vec![self.lower_expr(e, out)?],
                    None => Vec::new(),
                };
                self.temp_clear_vars.clear();
                self.emit_return_with_closes(exprs, out);
            }
            LuaAstStmt::ReturnMulti(es) => {
                if self.is_top_level && es.len() >= 2 {
                    self.shared.uses_testcase_state = true;
                }
                let lowered =
                    es.iter().map(|e| self.lower_expr(e, out)).collect::<Result<Vec<_>, _>>()?;
                self.temp_clear_vars.clear();
                self.emit_return_with_closes(lowered, out);
            }
            LuaAstStmt::CallStmt(call_ast) => {
                let e = self.lower_expr(call_ast, out)?;
                out.push(GeneralStmt::ExprStmt(e));
                self.flush_temp_clears(out);
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}
