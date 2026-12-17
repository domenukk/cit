//! Bounded static constant-shape lattice and linear-time local projection alias tracking
//! for [`super`].

use std::collections::{HashMap, HashSet};

use super::super::super::lua_parser::{LuaAstExpr, LuaTok};
use super::{record_expr_mutations, PreambleMutationCtx};

/// Maximum static table literal nesting depth tracked precisely before widening to [`ConstShape::DynamicTable`].
const MAX_CONST_SHAPE_DEPTH: usize = 8;

/// Join-semilattice describing the static table/scalar structure of a Lua preamble value.
#[derive(Clone, Debug)]
pub(super) enum ConstShape {
    /// Guaranteed immutable Lua scalar (`nil`, `boolean`, `integer`, `float`, `string`) or `function`.
    Scalar,
    /// Bounded static table with known string-keyed field shapes and conservative element union.
    Table { fields: HashMap<String, ConstShape>, elem: Box<ConstShape>, has_dynamic_key: bool },
    /// Unbounded or dynamically constructed table whose projections may yield tables at any depth.
    DynamicTable,
}

impl ConstShape {
    #[inline]
    pub(super) fn is_scalar(&self) -> bool {
        matches!(self, Self::Scalar)
    }

    #[inline]
    pub(super) fn is_flat_scalar_table(&self) -> bool {
        match self {
            Self::Scalar => true,
            Self::Table { fields, elem, .. } => {
                elem.is_scalar() && fields.values().all(Self::is_scalar)
            }
            Self::DynamicTable => false,
        }
    }

    pub(super) fn project_field(&self, field: &str) -> Self {
        match self {
            Self::Scalar => Self::Scalar,
            Self::DynamicTable => Self::DynamicTable,
            Self::Table { fields, elem, has_dynamic_key } => fields
                .get(field)
                .cloned()
                .unwrap_or_else(|| if *has_dynamic_key { (**elem).clone() } else { Self::Scalar }),
        }
    }

    pub(super) fn project_index(&self) -> Self {
        match self {
            Self::Scalar => Self::Scalar,
            Self::DynamicTable => Self::DynamicTable,
            Self::Table { elem, .. } => (**elem).clone(),
        }
    }
}

pub(super) fn union_shapes(a: &ConstShape, b: &ConstShape) -> ConstShape {
    match (a, b) {
        (ConstShape::Scalar, other) | (other, ConstShape::Scalar) => other.clone(),
        (ConstShape::DynamicTable, _) | (_, ConstShape::DynamicTable) => ConstShape::DynamicTable,
        (
            ConstShape::Table { fields: fa, elem: ea, has_dynamic_key: da },
            ConstShape::Table { fields: fb, elem: eb, has_dynamic_key: db },
        ) => {
            let mut merged = fa.clone();
            for (k, vb) in fb {
                let next = match merged.get(k) {
                    Some(va) => union_shapes(va, vb),
                    None => vb.clone(),
                };
                merged.insert(k.clone(), next);
            }
            ConstShape::Table {
                fields: merged,
                elem: Box::new(union_shapes(ea, eb)),
                has_dynamic_key: *da || *db,
            }
        }
    }
}

pub(super) fn infer_expr_const_shape(
    expr: &LuaAstExpr,
    local_shapes: &HashMap<&str, ConstShape>,
    depth: usize,
) -> ConstShape {
    if depth > MAX_CONST_SHAPE_DEPTH {
        return ConstShape::DynamicTable;
    }
    if is_guaranteed_scalar_or_fn_expr(expr, local_shapes) {
        return ConstShape::Scalar;
    }
    match expr {
        LuaAstExpr::Ident(id) => {
            local_shapes.get(id.as_str()).cloned().unwrap_or(ConstShape::DynamicTable)
        }
        LuaAstExpr::Field(base, f) => {
            infer_expr_const_shape(base, local_shapes, depth + 1).project_field(f)
        }
        LuaAstExpr::Index(base, _) => {
            infer_expr_const_shape(base, local_shapes, depth + 1).project_index()
        }
        LuaAstExpr::Unary { op: LuaTok::LParen, expr: inner } => {
            infer_expr_const_shape(inner, local_shapes, depth)
        }
        LuaAstExpr::Binary { op: LuaTok::KwAnd | LuaTok::KwOr, lhs, rhs } => union_shapes(
            &infer_expr_const_shape(lhs, local_shapes, depth + 1),
            &infer_expr_const_shape(rhs, local_shapes, depth + 1),
        ),
        LuaAstExpr::TableLit(items) => {
            let mut elem = ConstShape::Scalar;
            for item in items {
                elem = union_shapes(&elem, &infer_expr_const_shape(item, local_shapes, depth + 1));
            }
            ConstShape::Table {
                fields: HashMap::new(),
                elem: Box::new(elem),
                has_dynamic_key: false,
            }
        }
        LuaAstExpr::TableMap(pairs) => {
            let mut fields = HashMap::new();
            let mut elem = ConstShape::Scalar;
            let mut has_dynamic_key = false;
            for (k_opt, val_e) in pairs {
                let v_shape = infer_expr_const_shape(val_e, local_shapes, depth + 1);
                elem = union_shapes(&elem, &v_shape);
                match k_opt {
                    None
                    | Some(LuaAstExpr::Int(_) | LuaAstExpr::Float(_) | LuaAstExpr::Bool(_)) => {}
                    Some(LuaAstExpr::Str(bytes)) => {
                        if let Ok(s) = core::str::from_utf8(bytes) {
                            let merged = match fields.get(s) {
                                Some(prev) => union_shapes(prev, &v_shape),
                                None => v_shape,
                            };
                            fields.insert(s.to_string(), merged);
                        } else {
                            has_dynamic_key = true;
                        }
                    }
                    Some(_) => {
                        has_dynamic_key = true;
                    }
                }
            }
            ConstShape::Table { fields, elem: Box::new(elem), has_dynamic_key }
        }
        _ => ConstShape::DynamicTable,
    }
}

pub(super) fn is_guaranteed_scalar_or_fn_expr(
    expr: &LuaAstExpr,
    local_shapes: &HashMap<&str, ConstShape>,
) -> bool {
    match expr {
        LuaAstExpr::Nil
        | LuaAstExpr::Bool(_)
        | LuaAstExpr::Int(_)
        | LuaAstExpr::Float(_)
        | LuaAstExpr::Str(_)
        | LuaAstExpr::FuncLit { .. } => true,
        LuaAstExpr::Ident(id) => local_shapes
            .get(id.as_str())
            .map_or_else(|| is_builtin_scalar_or_fn_global(id), ConstShape::is_scalar),
        LuaAstExpr::Field(base, f) => match &**base {
            LuaAstExpr::Ident(r) => local_shapes
                .get(r.as_str())
                .map_or_else(|| is_builtin_namespace_member(r), |s| s.project_field(f).is_scalar()),
            _ => false,
        },
        LuaAstExpr::Index(base, _) => {
            matches!(&**base, LuaAstExpr::Ident(r) if local_shapes.get(r.as_str()).is_some_and(|s| s.project_index().is_scalar()))
        }
        LuaAstExpr::Unary { op, expr: inner } => {
            matches!(op, LuaTok::KwNot)
                || (matches!(op, LuaTok::Hash)
                    && matches!(&**inner, LuaAstExpr::TableLit(_) | LuaAstExpr::TableMap(_)))
                || is_guaranteed_scalar_or_fn_expr(inner, local_shapes)
        }
        LuaAstExpr::Binary { op, lhs, rhs } => {
            matches!(
                op,
                LuaTok::EqEq
                    | LuaTok::TildeEq
                    | LuaTok::Lt
                    | LuaTok::LtEq
                    | LuaTok::Gt
                    | LuaTok::GtEq
            ) || (is_guaranteed_scalar_or_fn_expr(lhs, local_shapes)
                && is_guaranteed_scalar_or_fn_expr(rhs, local_shapes))
        }
        LuaAstExpr::Call { callee, method: None, .. } => is_scalar_returning_builtin_callee(callee),
        _ => false,
    }
}

fn is_builtin_scalar_or_fn_global(name: &str) -> bool {
    matches!(
        name,
        "_VERSION"
            | "assert"
            | "error"
            | "getmetatable"
            | "ipairs"
            | "next"
            | "pairs"
            | "pcall"
            | "print"
            | "rawequal"
            | "rawget"
            | "rawlen"
            | "rawset"
            | "select"
            | "setmetatable"
            | "tonumber"
            | "tostring"
            | "type"
            | "unpack"
            | "warn"
            | "xpcall"
    )
}

fn is_builtin_namespace_member(ns: &str) -> bool {
    matches!(
        ns,
        "string" | "math" | "table" | "utf8" | "bit32" | "coroutine" | "cit" | "boajit" | "luafl"
    )
}

fn is_scalar_returning_builtin_callee(callee: &LuaAstExpr) -> bool {
    match callee {
        LuaAstExpr::Ident(id) => {
            matches!(id.as_str(), "type" | "tostring" | "tonumber" | "rawequal" | "rawlen")
        }
        LuaAstExpr::Field(obj, f) => match &**obj {
            LuaAstExpr::Ident(o) => match o.as_str() {
                "string" => matches!(
                    f.as_str(),
                    "byte"
                        | "char"
                        | "find"
                        | "format"
                        | "len"
                        | "lower"
                        | "pack"
                        | "packsize"
                        | "rep"
                        | "reverse"
                        | "sub"
                        | "upper"
                ),
                "math" => matches!(
                    f.as_str(),
                    "abs"
                        | "acos"
                        | "asin"
                        | "atan"
                        | "ceil"
                        | "cos"
                        | "deg"
                        | "exp"
                        | "floor"
                        | "fmod"
                        | "log"
                        | "max"
                        | "min"
                        | "rad"
                        | "sin"
                        | "sqrt"
                        | "tan"
                        | "tointeger"
                        | "type"
                        | "ult"
                ),
                "bit32" => true,
                "utf8" => matches!(f.as_str(), "char" | "codepoint" | "len" | "offset"),
                "luafl" | "boajit" | "cit" => matches!(
                    f.as_str(),
                    "grammar_expand"
                        | "remap_idents"
                        | "crc32"
                        | "adler32"
                        | "u16_be"
                        | "u16_le"
                        | "u32_be"
                        | "u32_le"
                        | "u64_be"
                        | "u64_le"
                        | "pack_u16_be"
                        | "pack_u16_le"
                        | "pack_u32_be"
                        | "pack_u32_le"
                        | "pack_u64_be"
                        | "pack_u64_le"
                ),
                _ => false,
            },
            _ => false,
        },
        _ => false,
    }
}

/// Scoped local projection alias entry mapping a local variable to its origin preamble table(s)
/// and static [`ConstShape`].
#[derive(Clone, Debug)]
pub(super) struct AliasEntry {
    pub roots: HashSet<String>,
    pub shape: ConstShape,
}

pub(super) type AliasMap<'a> = HashMap<&'a str, AliasEntry>;

pub(super) fn is_pick_call(expr: &LuaAstExpr) -> Option<&LuaAstExpr> {
    let LuaAstExpr::Call { callee, method: None, args } = expr else {
        return None;
    };
    let LuaAstExpr::Field(obj, f) = &**callee else {
        return None;
    };
    if f == "pick"
        && matches!(&**obj, LuaAstExpr::Ident(o) if matches!(o.as_str(), "luafl" | "boajit" | "cit"))
    {
        args.first()
    } else {
        None
    }
}

pub(super) fn eval_projection(
    expr: &LuaAstExpr,
    ctx: &PreambleMutationCtx<'_>,
    shadowed: &HashSet<&str>,
    aliases: &AliasMap<'_>,
) -> Option<(HashSet<String>, ConstShape)> {
    match expr {
        LuaAstExpr::Nil
        | LuaAstExpr::Bool(_)
        | LuaAstExpr::Int(_)
        | LuaAstExpr::Float(_)
        | LuaAstExpr::Str(_)
        | LuaAstExpr::FuncLit { .. } => Some((HashSet::new(), ConstShape::Scalar)),
        LuaAstExpr::Ident(id) => {
            if !shadowed.contains(id.as_str()) {
                if ctx.table_locals.contains(id.as_str()) {
                    let shape = ctx
                        .local_shapes
                        .get(id.as_str())
                        .cloned()
                        .unwrap_or(ConstShape::DynamicTable);
                    if shape.is_scalar() {
                        Some((HashSet::new(), ConstShape::Scalar))
                    } else {
                        let mut roots = HashSet::with_capacity(1);
                        roots.insert(id.clone());
                        Some((roots, shape))
                    }
                } else {
                    Some((HashSet::new(), ConstShape::Scalar))
                }
            } else if let Some(entry) = aliases.get(id.as_str()) {
                if entry.shape.is_scalar() || entry.roots.is_empty() {
                    Some((HashSet::new(), ConstShape::Scalar))
                } else {
                    Some((entry.roots.clone(), entry.shape.clone()))
                }
            } else {
                Some((HashSet::new(), ConstShape::Scalar))
            }
        }
        LuaAstExpr::Field(base, f) => {
            let (roots, base_shape) = eval_projection(base, ctx, shadowed, aliases)?;
            let next_shape = base_shape.project_field(f);
            if next_shape.is_scalar() {
                Some((HashSet::new(), ConstShape::Scalar))
            } else {
                Some((roots, next_shape))
            }
        }
        LuaAstExpr::Index(base, _) => {
            let (roots, base_shape) = eval_projection(base, ctx, shadowed, aliases)?;
            let next_shape = base_shape.project_index();
            if next_shape.is_scalar() {
                Some((HashSet::new(), ConstShape::Scalar))
            } else {
                Some((roots, next_shape))
            }
        }
        LuaAstExpr::Unary { op: LuaTok::LParen, expr: inner } => {
            eval_projection(inner, ctx, shadowed, aliases)
        }
        LuaAstExpr::Binary { op: LuaTok::KwAnd | LuaTok::KwOr, lhs, rhs } => {
            let (mut r1, s1) = eval_projection(lhs, ctx, shadowed, aliases)?;
            let (r2, s2) = eval_projection(rhs, ctx, shadowed, aliases)?;
            let u_shape = union_shapes(&s1, &s2);
            if u_shape.is_scalar() {
                Some((HashSet::new(), ConstShape::Scalar))
            } else {
                r1.extend(r2);
                Some((r1, u_shape))
            }
        }
        _ => {
            if let Some(arg0) = is_pick_call(expr) {
                let (roots, base_shape) = eval_projection(arg0, ctx, shadowed, aliases)?;
                let next_shape = base_shape.project_index();
                if next_shape.is_scalar() {
                    Some((HashSet::new(), ConstShape::Scalar))
                } else {
                    Some((roots, next_shape))
                }
            } else {
                None
            }
        }
    }
}

pub(super) fn record_projection_subexpr_mutations(
    expr: &LuaAstExpr,
    ctx: &PreambleMutationCtx<'_>,
    shadowed: &HashSet<&str>,
    aliases: &AliasMap<'_>,
    out: &mut HashSet<String>,
) {
    match expr {
        LuaAstExpr::Index(base, idx) => {
            record_projection_subexpr_mutations(base, ctx, shadowed, aliases, out);
            record_expr_mutations(idx, ctx, shadowed, aliases, out);
        }
        LuaAstExpr::Field(base, _) | LuaAstExpr::Unary { op: LuaTok::LParen, expr: base } => {
            record_projection_subexpr_mutations(base, ctx, shadowed, aliases, out);
        }
        LuaAstExpr::Binary { op: LuaTok::KwAnd | LuaTok::KwOr, lhs, rhs } => {
            record_projection_subexpr_mutations(lhs, ctx, shadowed, aliases, out);
            record_projection_subexpr_mutations(rhs, ctx, shadowed, aliases, out);
        }
        LuaAstExpr::Call { args, .. } if is_pick_call(expr).is_some() => {
            if let Some(arg0) = args.first() {
                record_projection_subexpr_mutations(arg0, ctx, shadowed, aliases, out);
            }
            for extra in args.iter().skip(1) {
                record_expr_mutations(extra, ctx, shadowed, aliases, out);
            }
        }
        _ => {}
    }
}
