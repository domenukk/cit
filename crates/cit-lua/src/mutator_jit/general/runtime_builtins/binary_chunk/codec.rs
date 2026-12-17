//! Compact deterministic binary IR encoder/decoder for [`super`].

use super::super::super::ir::{DebugLocalSlot, LocalVarDebug};
use super::super::super::{
    GeneralAssignTarget, GeneralExpr, GeneralForInKind, GeneralFuncIr, GeneralStmt,
};
use super::{ERR_CORRUPTED, ERR_TRUNCATED};
use crate::jit::mutator_jit::lua_parser::LuaTok;

const MAX_BIN_STMTS: usize = 65_536;
const MAX_BIN_DEPTH: usize = 256;

#[inline]
fn write_tag_u32(out: &mut Vec<u8>, tag: u8, v: u32) {
    out.push(tag);
    write_u32(out, v);
}

#[inline]
pub(super) fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(super) fn write_bytes(out: &mut Vec<u8>, b: &[u8]) {
    write_u32(out, b.len() as u32);
    out.extend_from_slice(b);
}

fn encode_tok(tok: &LuaTok) -> u8 {
    match tok {
        LuaTok::Plus => 1,
        LuaTok::Minus => 2,
        LuaTok::Star => 3,
        LuaTok::Slash => 4,
        LuaTok::FloorDiv => 5,
        LuaTok::Percent => 6,
        LuaTok::Caret => 7,
        LuaTok::Amp => 8,
        LuaTok::Pipe => 9,
        LuaTok::Tilde => 10,
        LuaTok::Shl => 11,
        LuaTok::Shr => 12,
        LuaTok::Concat => 13,
        LuaTok::EqEq => 14,
        LuaTok::TildeEq => 15,
        LuaTok::Lt => 16,
        LuaTok::LtEq => 17,
        LuaTok::Gt => 18,
        LuaTok::GtEq => 19,
        LuaTok::KwAnd => 20,
        LuaTok::KwOr => 21,
        LuaTok::KwNot => 22,
        LuaTok::Hash => 23,
        LuaTok::LParen => 24,
        _ => 0,
    }
}

fn decode_tok(tag: u8) -> Result<LuaTok, String> {
    Ok(match tag {
        1 => LuaTok::Plus,
        2 => LuaTok::Minus,
        3 => LuaTok::Star,
        4 => LuaTok::Slash,
        5 => LuaTok::FloorDiv,
        6 => LuaTok::Percent,
        7 => LuaTok::Caret,
        8 => LuaTok::Amp,
        9 => LuaTok::Pipe,
        10 => LuaTok::Tilde,
        11 => LuaTok::Shl,
        12 => LuaTok::Shr,
        13 => LuaTok::Concat,
        14 => LuaTok::EqEq,
        15 => LuaTok::TildeEq,
        16 => LuaTok::Lt,
        17 => LuaTok::LtEq,
        18 => LuaTok::Gt,
        19 => LuaTok::GtEq,
        20 => LuaTok::KwAnd,
        21 => LuaTok::KwOr,
        22 => LuaTok::KwNot,
        23 => LuaTok::Hash,
        24 => LuaTok::LParen,
        _ => return Err(String::from(ERR_CORRUPTED)),
    })
}

pub(super) fn write_func_ir(out: &mut Vec<u8>, sf: &GeneralFuncIr) {
    write_u32(out, sf.num_vars);
    write_u32(out, sf.num_params);
    write_u32(out, sf.param_vars.len() as u32);
    for &v in &sf.param_vars {
        write_u32(out, v);
    }
    write_u32(out, sf.param_upvals.len() as u32);
    for &(v, u) in &sf.param_upvals {
        write_u32(out, v);
        write_u32(out, u);
    }
    write_u32(out, sf.local_upvals.len() as u32);
    for &u in &sf.local_upvals {
        write_u32(out, u);
    }
    out.push(u8::from(sf.is_vararg));
    write_u32(out, sf.num_labels);
    match &sf.debug_name {
        Some(n) => {
            out.push(1);
            write_bytes(out, n.as_bytes());
        }
        None => out.push(0),
    }
    write_u32(out, sf.linedefined);
    write_u32(out, sf.lastlinedefined);
    write_u32(out, sf.param_names.len() as u32);
    for pn in &sf.param_names {
        write_bytes(out, pn.as_bytes());
    }
    write_u32(out, sf.local_debug.len() as u32);
    for ld in &sf.local_debug {
        write_bytes(out, ld.name.as_bytes());
        match ld.slot {
            DebugLocalSlot::Var(v) => write_tag_u32(out, 1, v),
            DebugLocalSlot::Upval(u) => write_tag_u32(out, 2, u),
            DebugLocalSlot::NilState => out.push(3),
        }
        write_u32(out, ld.start_line);
        write_u32(out, ld.end_line);
    }
    write_stmts(out, &sf.stmts);
}

fn write_stmts(out: &mut Vec<u8>, stmts: &[GeneralStmt]) {
    write_u32(out, stmts.len() as u32);
    for s in stmts {
        write_stmt(out, s);
    }
}

fn write_stmt(out: &mut Vec<u8>, s: &GeneralStmt) {
    match s {
        GeneralStmt::AssignVar { var, expr } => {
            out.push(1);
            write_u32(out, *var);
            write_expr(out, expr);
        }
        GeneralStmt::AssignUpval { upval, expr } => {
            out.push(2);
            write_u32(out, *upval);
            write_expr(out, expr);
        }
        GeneralStmt::AssignBuf { expr } => {
            out.push(3);
            write_expr(out, expr);
        }
        GeneralStmt::TableSet { table, key, val } => {
            out.push(4);
            write_expr(out, table);
            write_expr(out, key);
            write_expr(out, val);
        }
        GeneralStmt::MultiAssignCall { call, targets } => {
            out.push(5);
            write_expr(out, call);
            write_u32(out, targets.len() as u32);
            for t in targets {
                write_target(out, t);
            }
        }
        GeneralStmt::ExprStmt(e) => {
            out.push(6);
            write_expr(out, e);
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            out.push(7);
            write_expr(out, cond);
            write_stmts(out, then_body);
            write_stmts(out, else_body);
        }
        GeneralStmt::While { cond, body } => {
            out.push(8);
            write_expr(out, cond);
            write_stmts(out, body);
        }
        GeneralStmt::RepeatUntil { body, cond } => {
            out.push(9);
            write_stmts(out, body);
            write_expr(out, cond);
        }
        GeneralStmt::ForRange { loop_var, start, end, step, body } => {
            out.push(10);
            write_u32(out, *loop_var);
            write_expr(out, start);
            write_expr(out, end);
            write_expr(out, step);
            write_stmts(out, body);
        }
        GeneralStmt::ForIn { key_var, val_vars, closer_var, iter_kind, iter_arg, body } => {
            write_for_in_stmt(out, *key_var, val_vars, *closer_var, *iter_kind, iter_arg, body);
        }
        GeneralStmt::AllocUpvalCell(u) => write_tag_u32(out, 12, *u),
        GeneralStmt::CloseVar(v) => write_tag_u32(out, 13, *v),
        GeneralStmt::ClearVar(v) => write_tag_u32(out, 14, *v),
        GeneralStmt::SetLine(l) => write_tag_u32(out, 15, *l),
        GeneralStmt::SetDiag(h) => {
            out.push(22);
            write_u64(out, *h);
        }
        GeneralStmt::Break => out.push(16),
        GeneralStmt::Goto(l) => write_tag_u32(out, 17, *l),
        GeneralStmt::Label(l) => write_tag_u32(out, 18, *l),
        GeneralStmt::Return(es) => {
            out.push(19);
            write_exprs(out, es);
        }
        GeneralStmt::TailCall { callee, args } => {
            out.push(20);
            write_expr(out, callee);
            write_exprs(out, args);
        }
        GeneralStmt::IfPreambleNotHydrated(b) => {
            out.push(21);
            write_stmts(out, b);
        }
    }
}

fn write_for_in_stmt(
    out: &mut Vec<u8>,
    key_var: u32,
    val_vars: &[u32],
    closer_var: Option<u32>,
    iter_kind: GeneralForInKind,
    iter_arg: &GeneralExpr,
    body: &[GeneralStmt],
) {
    out.push(11);
    write_u32(out, key_var);
    write_u32(out, val_vars.len() as u32);
    for &v in val_vars {
        write_u32(out, v);
    }
    match closer_var {
        Some(c) => {
            out.push(1);
            write_u32(out, c);
        }
        None => out.push(0),
    }
    out.push(match iter_kind {
        GeneralForInKind::Ipairs => 0,
        GeneralForInKind::Pairs => 1,
        GeneralForInKind::CustomCallable => 2,
    });
    write_expr(out, iter_arg);
    write_stmts(out, body);
}

fn write_target(out: &mut Vec<u8>, t: &GeneralAssignTarget) {
    match t {
        GeneralAssignTarget::Var(v) => {
            out.push(0);
            write_u32(out, *v);
        }
        GeneralAssignTarget::Upval(u) => {
            out.push(1);
            write_u32(out, *u);
        }
        GeneralAssignTarget::Buf => out.push(2),
        GeneralAssignTarget::TableField { table_var, key_var } => {
            out.push(3);
            write_u32(out, *table_var);
            write_u32(out, *key_var);
        }
        GeneralAssignTarget::Discard => out.push(4),
    }
}

fn write_exprs(out: &mut Vec<u8>, es: &[GeneralExpr]) {
    write_u32(out, es.len() as u32);
    for e in es {
        write_expr(out, e);
    }
}

fn write_expr(out: &mut Vec<u8>, e: &GeneralExpr) {
    match e {
        GeneralExpr::Nil => out.push(0),
        GeneralExpr::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        GeneralExpr::Int(i) => {
            out.push(2);
            write_u64(out, *i as u64);
        }
        GeneralExpr::FloatBits(bits) => {
            out.push(3);
            write_u64(out, *bits);
        }
        GeneralExpr::ConstStr(s) => {
            out.push(4);
            write_u32(out, *s);
        }
        GeneralExpr::Var(v) => {
            out.push(5);
            write_u32(out, *v);
        }
        GeneralExpr::Upval(u) => {
            out.push(6);
            write_u32(out, *u);
        }
        GeneralExpr::GetBuf => out.push(7),
        GeneralExpr::GetMaxSize => out.push(8),
        GeneralExpr::GetGlobalEnv => out.push(9),
        GeneralExpr::VarargFirst => out.push(10),
        GeneralExpr::SingleVal(inner) => {
            out.push(11);
            write_expr(out, inner);
        }
        GeneralExpr::ClosureNew { proto_id } => {
            out.push(12);
            write_u32(out, *proto_id);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            out.push(13);
            write_exprs(out, array_items);
            write_u32(out, map_items.len() as u32);
            for (k, v) in map_items {
                write_expr(out, k);
                write_expr(out, v);
            }
        }
        GeneralExpr::TableGet { table, key } => {
            out.push(14);
            write_expr(out, table);
            write_expr(out, key);
        }
        GeneralExpr::Unary { op, expr } => {
            out.push(15);
            out.push(encode_tok(op));
            write_expr(out, expr);
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            out.push(16);
            out.push(encode_tok(op));
            write_expr(out, lhs);
            write_expr(out, rhs);
        }
        GeneralExpr::Call { callee, args } => {
            out.push(17);
            write_expr(out, callee);
            write_exprs(out, args);
        }
        GeneralExpr::BuiltinCall { name, args } => {
            out.push(18);
            write_bytes(out, name.as_bytes());
            write_exprs(out, args);
        }
        GeneralExpr::GetMultiRet(idx) => {
            out.push(19);
            write_u32(out, *idx);
        }
    }
}

pub(super) struct BinReader<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) pos: usize,
}

impl<'a> BinReader<'a> {
    pub(super) fn read_u8(&mut self) -> Result<u8, String> {
        let b = *self.bytes.get(self.pos).ok_or_else(|| String::from(ERR_TRUNCATED))?;
        self.pos += 1;
        Ok(b)
    }

    pub(super) fn read_slice(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(len).ok_or_else(|| String::from(ERR_TRUNCATED))?;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| String::from(ERR_TRUNCATED))?;
        self.pos = end;
        Ok(slice)
    }

    pub(super) fn read_u32(&mut self) -> Result<u32, String> {
        let s = self.read_slice(4)?;
        Ok(u32::from_le_bytes(s.try_into().map_err(|_| ERR_TRUNCATED)?))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let s = self.read_slice(8)?;
        Ok(u64::from_le_bytes(s.try_into().map_err(|_| ERR_TRUNCATED)?))
    }

    pub(super) fn read_bytes(&mut self) -> Result<Vec<u8>, String> {
        let len = self.read_u32()? as usize;
        Ok(self.read_slice(len)?.to_vec())
    }

    pub(super) fn read_string(&mut self) -> Result<String, String> {
        let b = self.read_bytes()?;
        String::from_utf8(b).map_err(|_| String::from(ERR_CORRUPTED))
    }
}

pub(super) fn read_func_ir(rd: &mut BinReader<'_>) -> Result<GeneralFuncIr, String> {
    let num_vars = rd.read_u32()?;
    let num_params = rd.read_u32()?;
    let n_pv = rd.read_u32()? as usize;
    if n_pv > MAX_BIN_STMTS {
        return Err(String::from(ERR_CORRUPTED));
    }
    let mut param_vars = Vec::with_capacity(n_pv.min(256));
    for _ in 0..n_pv {
        param_vars.push(rd.read_u32()?);
    }
    let n_pu = rd.read_u32()? as usize;
    if n_pu > MAX_BIN_STMTS {
        return Err(String::from(ERR_CORRUPTED));
    }
    let mut param_upvals = Vec::with_capacity(n_pu.min(256));
    for _ in 0..n_pu {
        param_upvals.push((rd.read_u32()?, rd.read_u32()?));
    }
    let n_lu = rd.read_u32()? as usize;
    if n_lu > MAX_BIN_STMTS {
        return Err(String::from(ERR_CORRUPTED));
    }
    let mut local_upvals = Vec::with_capacity(n_lu.min(256));
    for _ in 0..n_lu {
        local_upvals.push(rd.read_u32()?);
    }
    let is_vararg = rd.read_u8()? != 0;
    let num_labels = rd.read_u32()?;
    let debug_name = if rd.read_u8()? != 0 { Some(rd.read_string()?) } else { None };
    let linedefined = rd.read_u32()?;
    let lastlinedefined = rd.read_u32()?;
    let n_pn = rd.read_u32()? as usize;
    if n_pn > MAX_BIN_STMTS {
        return Err(String::from(ERR_CORRUPTED));
    }
    let mut param_names = Vec::with_capacity(n_pn.min(256));
    for _ in 0..n_pn {
        param_names.push(rd.read_string()?);
    }
    let n_ld = rd.read_u32()? as usize;
    if n_ld > MAX_BIN_STMTS {
        return Err(String::from(ERR_CORRUPTED));
    }
    let mut local_debug = Vec::with_capacity(n_ld.min(256));
    for _ in 0..n_ld {
        let name = rd.read_string()?;
        let slot = match rd.read_u8()? {
            1 => DebugLocalSlot::Var(rd.read_u32()?),
            2 => DebugLocalSlot::Upval(rd.read_u32()?),
            3 => DebugLocalSlot::NilState,
            _ => return Err(String::from(ERR_CORRUPTED)),
        };
        let start_line = rd.read_u32()?;
        let end_line = rd.read_u32()?;
        local_debug.push(LocalVarDebug { name, slot, start_line, end_line });
    }
    let stmts = read_stmts(rd, 0)?;
    Ok(GeneralFuncIr {
        num_vars,
        num_params,
        param_vars,
        param_upvals,
        local_upvals,
        is_vararg,
        num_labels,
        debug_name,
        linedefined,
        lastlinedefined,
        param_names,
        local_debug,
        stmts,
    })
}

fn read_stmts(rd: &mut BinReader<'_>, depth: usize) -> Result<Vec<GeneralStmt>, String> {
    if depth > MAX_BIN_DEPTH {
        return Err(String::from(ERR_CORRUPTED));
    }
    let count = rd.read_u32()? as usize;
    if count > MAX_BIN_STMTS {
        return Err(String::from(ERR_CORRUPTED));
    }
    let mut out = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        out.push(read_stmt(rd, depth + 1)?);
    }
    Ok(out)
}

fn read_stmt(rd: &mut BinReader<'_>, depth: usize) -> Result<GeneralStmt, String> {
    Ok(match rd.read_u8()? {
        1 => GeneralStmt::AssignVar { var: rd.read_u32()?, expr: read_expr(rd, depth)? },
        2 => GeneralStmt::AssignUpval { upval: rd.read_u32()?, expr: read_expr(rd, depth)? },
        3 => GeneralStmt::AssignBuf { expr: read_expr(rd, depth)? },
        4 => GeneralStmt::TableSet {
            table: read_expr(rd, depth)?,
            key: read_expr(rd, depth)?,
            val: read_expr(rd, depth)?,
        },
        5 => {
            let call = read_expr(rd, depth)?;
            let n = rd.read_u32()? as usize;
            if n > MAX_BIN_STMTS {
                return Err(String::from(ERR_CORRUPTED));
            }
            let mut targets = Vec::with_capacity(n.min(64));
            for _ in 0..n {
                targets.push(read_target(rd)?);
            }
            GeneralStmt::MultiAssignCall { call, targets }
        }
        6 => GeneralStmt::ExprStmt(read_expr(rd, depth)?),
        7 => GeneralStmt::If {
            cond: read_expr(rd, depth)?,
            then_body: read_stmts(rd, depth)?,
            else_body: read_stmts(rd, depth)?,
        },
        8 => GeneralStmt::While { cond: read_expr(rd, depth)?, body: read_stmts(rd, depth)? },
        9 => GeneralStmt::RepeatUntil { body: read_stmts(rd, depth)?, cond: read_expr(rd, depth)? },
        10 => GeneralStmt::ForRange {
            loop_var: rd.read_u32()?,
            start: read_expr(rd, depth)?,
            end: read_expr(rd, depth)?,
            step: read_expr(rd, depth)?,
            body: read_stmts(rd, depth)?,
        },
        11 => read_for_in_stmt(rd, depth)?,
        12 => GeneralStmt::AllocUpvalCell(rd.read_u32()?),
        13 => GeneralStmt::CloseVar(rd.read_u32()?),
        14 => GeneralStmt::ClearVar(rd.read_u32()?),
        15 => GeneralStmt::SetLine(rd.read_u32()?),
        16 => GeneralStmt::Break,
        17 => GeneralStmt::Goto(rd.read_u32()?),
        18 => GeneralStmt::Label(rd.read_u32()?),
        19 => GeneralStmt::Return(read_exprs(rd, depth)?),
        20 => GeneralStmt::TailCall { callee: read_expr(rd, depth)?, args: read_exprs(rd, depth)? },
        21 => GeneralStmt::IfPreambleNotHydrated(read_stmts(rd, depth)?),
        22 => GeneralStmt::SetDiag(rd.read_u64()?),
        _ => return Err(String::from(ERR_CORRUPTED)),
    })
}

fn read_for_in_stmt(rd: &mut BinReader<'_>, depth: usize) -> Result<GeneralStmt, String> {
    let key_var = rd.read_u32()?;
    let n_vv = rd.read_u32()? as usize;
    if n_vv > MAX_BIN_STMTS {
        return Err(String::from(ERR_CORRUPTED));
    }
    let mut val_vars = Vec::with_capacity(n_vv.min(64));
    for _ in 0..n_vv {
        val_vars.push(rd.read_u32()?);
    }
    let closer_var = if rd.read_u8()? != 0 { Some(rd.read_u32()?) } else { None };
    let iter_kind = match rd.read_u8()? {
        0 => GeneralForInKind::Ipairs,
        1 => GeneralForInKind::Pairs,
        2 => GeneralForInKind::CustomCallable,
        _ => return Err(String::from(ERR_CORRUPTED)),
    };
    let iter_arg = read_expr(rd, depth)?;
    let body = read_stmts(rd, depth)?;
    Ok(GeneralStmt::ForIn { key_var, val_vars, closer_var, iter_kind, iter_arg, body })
}

fn read_target(rd: &mut BinReader<'_>) -> Result<GeneralAssignTarget, String> {
    Ok(match rd.read_u8()? {
        0 => GeneralAssignTarget::Var(rd.read_u32()?),
        1 => GeneralAssignTarget::Upval(rd.read_u32()?),
        2 => GeneralAssignTarget::Buf,
        3 => GeneralAssignTarget::TableField { table_var: rd.read_u32()?, key_var: rd.read_u32()? },
        4 => GeneralAssignTarget::Discard,
        _ => return Err(String::from(ERR_CORRUPTED)),
    })
}

fn read_exprs(rd: &mut BinReader<'_>, depth: usize) -> Result<Vec<GeneralExpr>, String> {
    if depth > MAX_BIN_DEPTH {
        return Err(String::from(ERR_CORRUPTED));
    }
    let n = rd.read_u32()? as usize;
    if n > MAX_BIN_STMTS {
        return Err(String::from(ERR_CORRUPTED));
    }
    let mut out = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        out.push(read_expr(rd, depth + 1)?);
    }
    Ok(out)
}

fn read_expr(rd: &mut BinReader<'_>, depth: usize) -> Result<GeneralExpr, String> {
    if depth > MAX_BIN_DEPTH {
        return Err(String::from(ERR_CORRUPTED));
    }
    Ok(match rd.read_u8()? {
        0 => GeneralExpr::Nil,
        1 => GeneralExpr::Bool(rd.read_u8()? != 0),
        2 => GeneralExpr::Int(rd.read_u64()? as i64),
        3 => GeneralExpr::FloatBits(rd.read_u64()?),
        4 => GeneralExpr::ConstStr(rd.read_u32()?),
        5 => GeneralExpr::Var(rd.read_u32()?),
        6 => GeneralExpr::Upval(rd.read_u32()?),
        7 => GeneralExpr::GetBuf,
        8 => GeneralExpr::GetMaxSize,
        9 => GeneralExpr::GetGlobalEnv,
        10 => GeneralExpr::VarargFirst,
        11 => GeneralExpr::SingleVal(Box::new(read_expr(rd, depth + 1)?)),
        12 => GeneralExpr::ClosureNew { proto_id: rd.read_u32()? },
        13 => {
            let array_items = read_exprs(rd, depth + 1)?;
            let n_map = rd.read_u32()? as usize;
            if n_map > MAX_BIN_STMTS {
                return Err(String::from(ERR_CORRUPTED));
            }
            let mut map_items = Vec::with_capacity(n_map.min(64));
            for _ in 0..n_map {
                map_items.push((read_expr(rd, depth + 1)?, read_expr(rd, depth + 1)?));
            }
            GeneralExpr::TableNew { array_items, map_items }
        }
        14 => GeneralExpr::TableGet {
            table: Box::new(read_expr(rd, depth + 1)?),
            key: Box::new(read_expr(rd, depth + 1)?),
        },
        15 => GeneralExpr::Unary {
            op: decode_tok(rd.read_u8()?)?,
            expr: Box::new(read_expr(rd, depth + 1)?),
        },
        16 => GeneralExpr::Binary {
            op: decode_tok(rd.read_u8()?)?,
            lhs: Box::new(read_expr(rd, depth + 1)?),
            rhs: Box::new(read_expr(rd, depth + 1)?),
        },
        17 => GeneralExpr::Call {
            callee: Box::new(read_expr(rd, depth + 1)?),
            args: read_exprs(rd, depth + 1)?,
        },
        18 => {
            GeneralExpr::BuiltinCall { name: rd.read_string()?, args: read_exprs(rd, depth + 1)? }
        }
        19 => GeneralExpr::GetMultiRet(rd.read_u32()?),
        _ => return Err(String::from(ERR_CORRUPTED)),
    })
}
