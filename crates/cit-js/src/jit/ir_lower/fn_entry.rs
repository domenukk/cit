//! Parameterized per-function IR lowering entry point (`lower_function_entry`) for
//! [`crate::engine::BoaJitEngine`] selective per-function JIT compilation.

use super::*;

/// Runtime argument specialization descriptor for a per-function JIT entry parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FnEntryParamSpec {
    /// Unboxed 32-bit signed integer (`JsVariant::Integer32` or integral `f64` in `i32` range).
    I32,
    /// Unboxed 64-bit IEEE-754 float (including `-0.0`, `NaN`, `±Infinity`, fractionals).
    F64,
    /// Unboxed boolean (`0` or `1`).
    Bool,
    /// ECMAScript `null` (`ConstNull`).
    Null,
    /// ECMAScript `undefined` (`ConstUndefined`, including omitted trailing arguments).
    Undefined,
    /// Dense homogeneous numeric `JsArray` (`IrType::I32` or `IrType::F64`) with runtime `.length`.
    DenseArray(IrType),
    /// Genuine `JsTypedArray` (`Uint8Array`, `Uint16Array`, `Int32Array`, `Float64Array`).
    TypedArray(TypedArrayKind),
}

impl FnEntryParamSpec {
    /// Returns the SSA [`IrType`] of the entry block parameter for this specialization.
    #[must_use]
    pub const fn ir_type(self) -> IrType {
        match self {
            Self::I32 => IrType::I32,
            Self::F64 => IrType::F64,
            Self::Bool => IrType::Bool,
            Self::Null | Self::Undefined | Self::DenseArray(_) | Self::TypedArray(_) => IrType::Val,
        }
    }
}

fn lower_function_entry_once(
    bundle_src: &str,
    fn_name: &str,
    param_specs: &[FnEntryParamSpec],
) -> Result<LoweredScript, LowerError> {
    if param_specs.len() > 6 {
        return Err(LowerError::Unsupported("per-function JIT supports at most 6 parameters"));
    }
    let mut lowerer = Lowerer::new();
    let source = boa_engine::Source::from_bytes(bundle_src);
    let script = Parser::new(source)
        .parse_script(&boa_ast::scope::Scope::default(), &mut lowerer.interner.borrow_mut())
        .map_err(|e| LowerError::Parse(e.to_string()))?;

    let root_items = script.statements().statements();
    let has_f64_param = param_specs.iter().any(|s| match s {
        FnEntryParamSpec::F64 | FnEntryParamSpec::DenseArray(IrType::F64) => true,
        FnEntryParamSpec::TypedArray(kind) => kind.ir_elem_ty() == IrType::F64,
        _ => false,
    });
    lowerer.has_f64_source = has_f64_param || root_items.iter().any(Lowerer::item_has_f64_source);
    lowerer.has_num_literal = has_f64_param || root_items.iter().any(Lowerer::item_has_num_literal);

    for item in root_items {
        Lowerer::pre_register_shapes_in_item(item, &lowerer.interner, root_items);
        if let StatementListItem::Declaration(decl) = item {
            if let Declaration::FunctionDeclaration(f) = &**decl {
                lowerer.fn_decls.insert(f.name().sym(), FnDecl::Ordinary(f.clone()));
            }
        }
    }

    let target_sym = lowerer.interner.borrow_mut().get_or_intern(fn_name);
    let target_decl = lowerer
        .fn_decls
        .get(&target_sym)
        .cloned()
        .ok_or(LowerError::Unsupported("target function declaration not found in bundle"))?;

    let params = target_decl.parameters();
    let has_rest = params.has_rest_parameter();
    let param_list: Vec<_> = params.as_ref().to_vec();
    let fixed_count = if has_rest { param_list.len().saturating_sub(1) } else { param_list.len() };
    let min_required = param_list[..fixed_count].iter().take_while(|p| p.init().is_none()).count();
    if param_specs.len() < min_required || (!has_rest && param_specs.len() > fixed_count) {
        return Err(LowerError::Unsupported("entry param count disagrees with function arity"));
    }

    let entry = lowerer.func.entry();
    let mut raw_params = Vec::with_capacity(param_specs.len());
    let mut nullish_tags = Vec::with_capacity(fixed_count.max(param_specs.len()));
    for &spec in param_specs {
        let p_val = lowerer.func.add_block_param(entry, spec.ir_type());
        match spec {
            FnEntryParamSpec::DenseArray(elem_ty) => {
                lowerer
                    .dynamic_array_meta
                    .insert(p_val, DynamicArrayMeta { elem_ty, maybe_holey: false });
                lowerer.func.mark_transactional_shadow_param(p_val);
                lowerer.func.set_entry_param_shape(p_val, ShapeId::ARRAY);
            }
            FnEntryParamSpec::TypedArray(kind) => {
                lowerer.dynamic_typed_array_meta.insert(p_val, kind);
                lowerer.func.mark_transactional_shadow_param(p_val);
                lowerer.func.set_entry_param_shape(p_val, ShapeId(kind.shape_id()));
            }
            _ => {}
        }
        let ntag = match spec {
            FnEntryParamSpec::Undefined => 1u8,
            FnEntryParamSpec::Null => 2u8,
            _ => 0u8,
        };
        raw_params.push(p_val);
        nullish_tags.push(ntag);
    }

    let mut final_args = raw_params;
    if !has_rest {
        while final_args.len() < fixed_count {
            final_args.push(lowerer.func.get_or_create_const_undefined());
            nullish_tags.push(1u8);
        }
    }
    let arg_types: Vec<IrType> = final_args.iter().map(|&v| lowerer.func.value_type(v)).collect();
    let ret = lowerer.lower_direct_fn_decl_with_prepared_args(
        target_sym,
        &target_decl,
        &param_list,
        final_args,
        arg_types,
        &nullish_tags,
    )?;
    lowerer.completion = Some(ret);
    let mut lowered = lowerer.finish()?;
    for callee_func in lowered.callees.values_mut() {
        let ce = callee_func.entry();
        let entry_params = callee_func.block(ce).params.clone();
        for p in entry_params {
            if callee_func.value_type(p) == IrType::Val {
                callee_func.mark_transactional_shadow_param(p);
            }
        }
    }
    Ok(lowered)
}

/// Lowers a self-contained top-level function `fn_name` inside `bundle_src` for a concrete
/// [`FnEntryParamSpec`] tuple into a native-ready [`LoweredScript`].
pub fn lower_function_entry(
    bundle_src: &str,
    fn_name: &str,
    param_specs: &[FnEntryParamSpec],
) -> Result<LoweredScript, LowerError> {
    crate::value::shape::reset();
    for _attempt in 0..3 {
        match lower_function_entry_once(bundle_src, fn_name, param_specs) {
            Ok(mut res) => {
                let empty = std::collections::HashMap::new();
                crate::jit::opt::sanitize_array_type_provenance(&mut res.func, &empty);
                for cf in res.callees.values_mut() {
                    crate::jit::opt::sanitize_array_type_provenance(cf, &empty);
                }
                return Ok(res);
            }
            Err(_) if crate::value::shape::take_slot_promoted() => continue,
            Err(e) => return Err(e),
        }
    }
    Err(LowerError::Unsupported("object field slot type promotion did not converge"))
}
