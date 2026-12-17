//! Polymorphic Inline Cache (IC) Shape Map Guards Module
//!
//! Provides hidden class (Shape/Map) shape table descriptors and compiles
//! verified inline cache shape checks (`CheckMap` guards) into `Cranelift` IR.

use boa_interner::Sym;
#[cfg(not(target_family = "wasm"))]
use cranelift_codegen::ir::condcodes::IntCC;
#[cfg(not(target_family = "wasm"))]
use cranelift_codegen::ir::{types, Block, InstBuilder, MemFlagsData, Value};
#[cfg(not(target_family = "wasm"))]
use cranelift_frontend::FunctionBuilder;
#[cfg(all(test, not(target_family = "wasm")))]
use cranelift_frontend::FunctionBuilderContext;
use std::collections::HashMap;

/// 32-bit Identifier representing an object's Hidden Class / Shape Map layout.
///
/// Re-exported from [`crate::jit::ir`] so the Cranelift IC-guard compiler and the
/// stencil IR share ONE canonical shape-identity newtype (M-types #4) rather than
/// two structurally-identical `ShapeId`s that could be silently interchanged.
pub use crate::jit::ir::ShapeId;

/// Hidden Class (Shape Map) Property Descriptor Layout Table
#[derive(Debug, Clone)]
pub struct ShapeDescriptor {
    pub shape_id: ShapeId,
    pub property_offsets: HashMap<Sym, usize>,
}

impl ShapeDescriptor {
    #[must_use]
    pub fn new(shape_id: ShapeId) -> Self {
        Self { shape_id, property_offsets: HashMap::new() }
    }

    pub fn add_property(&mut self, sym: Sym, slot_offset: usize) {
        self.property_offsets.insert(sym, slot_offset);
    }

    #[must_use]
    pub fn get_property_offset(&self, sym: Sym) -> Option<usize> {
        self.property_offsets.get(&sym).copied()
    }
}

/// Maximum number of shape stubs allowed in a Polymorphic Inline Cache (PIC).
pub const MAX_PIC_STUBS: usize = 8;

/// A single Inline Cache shape stub entry for property access or call sites.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PicStub {
    pub shape_id: ShapeId,
    pub slot_offset: usize,
    pub elem_ty: crate::jit::ir::IrType,
}

impl PicStub {
    #[must_use]
    pub fn new(shape_id: ShapeId, slot_offset: usize, elem_ty: crate::jit::ir::IrType) -> Self {
        Self { shape_id, slot_offset, elem_ty }
    }
}

/// Descriptor containing up to 4 shape stubs for a polymorphic call or property access site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PicDescriptor {
    pub stubs: Vec<PicStub>,
}

impl PicDescriptor {
    /// Fallible constructor: returns `None` if `stubs` is empty or exceeds [`MAX_PIC_STUBS`].
    #[must_use]
    pub fn try_new(stubs: Vec<PicStub>) -> Option<Self> {
        if stubs.is_empty() || stubs.len() > MAX_PIC_STUBS {
            return None;
        }
        Some(Self { stubs })
    }

    #[must_use]
    pub fn new(stubs: Vec<PicStub>) -> Self {
        Self::try_new(stubs).expect("PicDescriptor supports 1 to MAX_PIC_STUBS stubs per site")
    }

    #[must_use]
    pub fn is_monomorphic(&self) -> bool {
        self.stubs.len() == 1
    }

    #[must_use]
    pub fn is_polymorphic(&self) -> bool {
        self.stubs.len() > 1 && self.stubs.len() <= MAX_PIC_STUBS
    }
}

/// Dynamic Inline Cache (IC) Guard Compiler Helper
#[cfg(not(target_family = "wasm"))]
pub struct IcGuardCompiler;

#[cfg(not(target_family = "wasm"))]
impl IcGuardCompiler {
    /// Emits IR instructions to load the 32-bit `ShapeId` header from object heap memory at a given byte offset.
    pub fn emit_load_shape_header(
        builder: &mut FunctionBuilder,
        obj_ptr: Value,
        header_offset: i32,
    ) -> Value {
        builder.ins().load(types::I32, MemFlagsData::trusted(), obj_ptr, header_offset)
    }

    /// Emits IR instructions to load a 64-bit property value from an object memory slot.
    pub fn emit_load_property_slot(
        builder: &mut FunctionBuilder,
        obj_ptr: Value,
        slot_offset: i32,
    ) -> Value {
        let slots_ptr = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            obj_ptr,
            crate::value::ObjHeader::SLOTS_OFFSET as i32,
        );
        builder.ins().load(types::I64, MemFlagsData::trusted(), slots_ptr, slot_offset)
    }

    /// Injects a Monomorphic Inline Cache Shape Guard (`CheckMap`) into `Cranelift` IR.
    ///
    /// Evaluates: `if (actual_shape_id != expected_shape_id) bailout();`
    pub fn emit_shape_guard(
        builder: &mut FunctionBuilder,
        actual_shape: Value,
        expected_shape_id: ShapeId,
        bailout_block: Block,
    ) {
        let expected_val = builder.ins().iconst(types::I32, i64::from(expected_shape_id.0));
        let is_match = builder.ins().icmp(IntCC::Equal, actual_shape, expected_val);

        let continue_block = builder.create_block();
        builder.ins().brif(is_match, continue_block, &[], bailout_block, &[]);

        builder.switch_to_block(continue_block);
        builder.seal_block(continue_block);
    }

    /// Injects a Polymorphic Inline Cache Shape Guard into `Cranelift` IR given a list of stubs (up to 4).
    ///
    /// Evaluates a list of valid target shape stubs; if any match, execution continues. Otherwise branches to bailout.
    pub fn emit_polymorphic_shape_guard(
        builder: &mut FunctionBuilder,
        actual_shape: Value,
        stubs: &[PicStub],
        bailout_block: Block,
    ) {
        let continue_block = builder.create_block();

        for stub in stubs.iter().take(MAX_PIC_STUBS) {
            let next_check_block = builder.create_block();
            let expected_val = builder.ins().iconst(types::I32, i64::from(stub.shape_id.0));
            let is_match = builder.ins().icmp(IntCC::Equal, actual_shape, expected_val);

            builder.ins().brif(is_match, continue_block, &[], next_check_block, &[]);
            builder.switch_to_block(next_check_block);
            builder.seal_block(next_check_block);
        }

        // None matched: branch to bailout block
        builder.ins().jump(bailout_block, &[]);

        builder.switch_to_block(continue_block);
        builder.seal_block(continue_block);
    }

    /// Injects a Polymorphic Inline Cache Shape Guard into `Cranelift` IR given expected `ShapeId`s.
    pub fn emit_polymorphic_shape_guard_shapes(
        builder: &mut FunctionBuilder,
        actual_shape: Value,
        expected_shapes: &[ShapeId],
        bailout_block: Block,
    ) {
        let stubs: Vec<PicStub> = expected_shapes
            .iter()
            .map(|&sid| PicStub::new(sid, 0, crate::jit::ir::IrType::I32))
            .collect();
        Self::emit_polymorphic_shape_guard(builder, actual_shape, &stubs, bailout_block);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shape_descriptor_property_lookup() {
        let mut interner = boa_interner::Interner::default();
        let sym = interner.get_or_intern("x");
        let mut shape = ShapeDescriptor::new(ShapeId(1));
        shape.add_property(sym, 8);

        assert_eq!(shape.get_property_offset(sym), Some(8));
        assert_eq!(shape.shape_id, ShapeId(1));
    }

    #[test]
    fn test_ic_guard_compiler_emission() {
        let mut func = cranelift_codegen::ir::Function::new();
        let mut func_ctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut func, &mut func_ctx);

        let entry_block = builder.create_block();
        let bailout_block = builder.create_block();

        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        let actual_shape = builder.ins().iconst(types::I32, 1);
        IcGuardCompiler::emit_shape_guard(&mut builder, actual_shape, ShapeId(1), bailout_block);

        builder.switch_to_block(bailout_block);
        builder.seal_block(bailout_block);
        builder.ins().return_(&[]);
        let isa = crate::jit::backend::cranelift::get_target_isa().expect("host isa");
        builder.finalize(isa.frontend_config());

        assert!(!func.to_string().is_empty());
    }

    #[test]
    fn test_polymorphic_ic_guard_compiler_emission() {
        let mut func = cranelift_codegen::ir::Function::new();
        let mut func_ctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut func, &mut func_ctx);

        let entry_block = builder.create_block();
        let bailout_block = builder.create_block();

        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        let obj_ptr = builder.ins().iconst(types::I64, 0x1000);
        let actual_shape = IcGuardCompiler::emit_load_shape_header(&mut builder, obj_ptr, 0);

        IcGuardCompiler::emit_polymorphic_shape_guard_shapes(
            &mut builder,
            actual_shape,
            &[ShapeId(1), ShapeId(2), ShapeId(3)],
            bailout_block,
        );

        builder.switch_to_block(bailout_block);
        builder.seal_block(bailout_block);
        builder.ins().return_(&[]);
        let isa = crate::jit::backend::cranelift::get_target_isa().expect("host isa");
        builder.finalize(isa.frontend_config());

        assert!(func.to_string().contains("load.i32"));
    }
}
