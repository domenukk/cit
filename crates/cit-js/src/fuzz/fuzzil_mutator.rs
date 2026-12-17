//! FuzzIL Mutators: InputMutator, OperationMutator, CombineMutator, CodeInsertionMutator, and BlockWrapMutator.
//!
//! Implements typed, scope-aware mutations and program splicing inspired by Google Fuzzili.

use crate::fuzz::ast_mutator::FuzzRng;
use crate::fuzz::fuzzil::{FuzzILOp, FuzzILProgram, FuzzPropertyDescriptor, FuzzType};

pub struct FuzzILMutator {
    rng: FuzzRng,
}

impl FuzzILMutator {
    pub fn new(seed: u64) -> Self {
        Self { rng: FuzzRng::new(seed) }
    }

    /// Generates an initial random FuzzIL program with typed variables.
    pub fn generate_program(&mut self, target_ops: usize) -> FuzzILProgram {
        let mut prog = FuzzILProgram::new();

        // Seed with initial scalar variables
        let v_num1 = prog.env.new_var(FuzzType::Number);
        prog.ops.push(FuzzILOp::LoadInt { output: v_num1, val: 42 });

        let v_num2 = prog.env.new_var(FuzzType::Number);
        prog.ops.push(FuzzILOp::LoadFloat { output: v_num2, val: std::f64::consts::PI });

        let v_str = prog.env.new_var(FuzzType::String);
        prog.ops.push(FuzzILOp::LoadString { output: v_str, val: "fuzz_seed_str".to_string() });

        let v_bool = prog.env.new_var(FuzzType::Boolean);
        prog.ops.push(FuzzILOp::LoadBoolean { output: v_bool, val: true });

        let v_obj = prog.env.new_var(FuzzType::Object);
        prog.ops.push(FuzzILOp::CreateObject {
            output: v_obj,
            properties: vec![("prop1".to_string(), v_num1), ("prop2".to_string(), v_str)],
        });

        let v_arr = prog.env.new_var(FuzzType::Array);
        prog.ops.push(FuzzILOp::CreateArray { output: v_arr, elements: vec![v_num1, v_num2] });

        for _ in 0..target_ops {
            self.append_typed_op(&mut prog);
        }

        prog
    }

    /// Appends a new valid typed operation using existing in-scope variables.
    pub fn append_typed_op(&mut self, prog: &mut FuzzILProgram) {
        let op_choice = self.rng.below(17);
        if op_choice < 8 {
            self.append_basic_or_control_op(prog, op_choice);
        } else {
            self.append_class_or_builtin_op(prog, op_choice);
        }
    }

    fn append_basic_or_control_op(&mut self, prog: &mut FuzzILProgram, op_choice: u64) {
        match op_choice {
            0 => {
                if let (Some(l), Some(r)) = (
                    prog.env.find_var_of_type(FuzzType::Number),
                    prog.env.find_var_of_type(FuzzType::Number),
                ) {
                    let out = prog.env.new_var(FuzzType::Number);
                    let ops = ["+", "-", "*", "/", "%", "&"];
                    let op = ops[(self.rng.below(6) as usize).min(5)].to_string();
                    prog.ops.push(FuzzILOp::BinaryOperation { output: out, op, lhs: l, rhs: r });
                }
            }
            1 => {
                if let Some(obj) = prog.env.find_var_of_type(FuzzType::Object) {
                    let out = prog.env.new_var(FuzzType::Unknown);
                    let props = ["length", "prop1", "constructor", "prototype"];
                    let prop = props[(self.rng.below(4) as usize).min(3)].to_string();
                    prog.ops.push(FuzzILOp::GetProperty {
                        output: out,
                        object: obj,
                        property: prop,
                    });
                }
            }
            2 => {
                if let (Some(obj), Some(val)) = (
                    prog.env.find_var_of_type(FuzzType::Object),
                    prog.env.find_var_of_type(FuzzType::Number),
                ) {
                    prog.ops.push(FuzzILOp::SetProperty {
                        object: obj,
                        property: "dyn_prop".to_string(),
                        value: val,
                    });
                }
            }
            3 => {
                if let (Some(obj), Some(val)) = (
                    prog.env.find_var_of_type(FuzzType::Object),
                    prog.env.find_var_of_type(FuzzType::Number),
                ) {
                    prog.ops.push(FuzzILOp::DefineProperty {
                        object: obj,
                        property: "def_prop".to_string(),
                        descriptor: FuzzPropertyDescriptor {
                            value: Some(val),
                            writable: Some(true),
                            enumerable: Some(true),
                            configurable: Some(true),
                            get: None,
                            set: None,
                        },
                    });
                }
            }
            4 => self.append_typed_array_dataview_ops(prog),
            5 => self.append_proxy_ops(prog, false),
            6 => self.append_for_loop_op(prog),
            _ => self.append_try_catch_get_prop_op(prog),
        }
    }

    fn append_for_loop_op(&mut self, prog: &mut FuzzILProgram) {
        let loop_var = prog.env.new_var(FuzzType::Number);
        prog.ops.push(FuzzILOp::BeginFor { loop_var, start: 0, end: 5, step: 1 });
        if let Some(arr) = prog.env.find_var_of_type(FuzzType::Array) {
            let elem_out = prog.env.new_var(FuzzType::Unknown);
            prog.ops.push(FuzzILOp::GetElement { output: elem_out, object: arr, index: loop_var });
        }
        prog.ops.push(FuzzILOp::EndFor);
    }

    fn append_try_catch_get_prop_op(&mut self, prog: &mut FuzzILProgram) {
        prog.ops.push(FuzzILOp::BeginTry);
        if let Some(obj) = prog.env.find_var_of_type(FuzzType::Object) {
            let out = prog.env.new_var(FuzzType::Unknown);
            prog.ops.push(FuzzILOp::GetProperty {
                output: out,
                object: obj,
                property: "non_existent".to_string(),
            });
        }
        let catch_var = prog.env.new_var(FuzzType::Object);
        prog.ops.push(FuzzILOp::BeginCatch { catch_var });
        prog.ops.push(FuzzILOp::EndTryCatch);
    }

    fn append_typed_array_dataview_ops(&mut self, prog: &mut FuzzILProgram) {
        let buf_var = prog.env.new_var(FuzzType::ArrayBuffer);
        prog.ops.push(FuzzILOp::CreateArrayBuffer { output: buf_var, size: 1024 });
        let view_var = prog.env.new_var(FuzzType::DataView);
        prog.ops.push(FuzzILOp::CreateDataView {
            output: view_var,
            buffer: buf_var,
            byte_offset: 0,
            byte_length: 256,
        });
        let ta_var = prog.env.new_var(FuzzType::TypedArray);
        prog.ops.push(FuzzILOp::CreateTypedArray {
            output: ta_var,
            kind: "Float64Array".to_string(),
            size_or_buf: buf_var,
        });
    }

    fn append_proxy_ops(&mut self, prog: &mut FuzzILProgram, with_trap: bool) {
        let target = prog.env.new_var(FuzzType::Object);
        prog.ops.push(FuzzILOp::CreateObject { output: target, properties: vec![] });
        let handler = prog.env.new_var(FuzzType::Object);
        let properties = if with_trap {
            let trap_val = prog.env.new_var(FuzzType::Number);
            prog.ops.push(FuzzILOp::LoadInt { output: trap_val, val: 1 });
            vec![("getOwnPropertyDescriptor".to_string(), trap_val)]
        } else {
            vec![]
        };
        prog.ops.push(FuzzILOp::CreateObject { output: handler, properties });
        let proxy_var = prog.env.new_var(FuzzType::Proxy);
        prog.ops.push(FuzzILOp::CreateProxy { output: proxy_var, target, handler });
    }

    fn append_class_decl_ops(&mut self, prog: &mut FuzzILProgram) {
        let class_var = prog.env.new_var(FuzzType::Class);
        let class_name = format!("FuzzClass_{}", self.rng.below(1000));
        prog.ops.push(FuzzILOp::CreateClass {
            output: class_var,
            name: class_name,
            extends: None,
            private_fields: vec!["privField".to_string()],
        });
        let inst_var = prog.env.new_var(FuzzType::Object);
        prog.ops.push(FuzzILOp::Construct {
            output: inst_var,
            constructor: class_var,
            args: vec![],
        });
        let priv_out = prog.env.new_var(FuzzType::Unknown);
        prog.ops.push(FuzzILOp::ClassCallPrivate {
            output: priv_out,
            instance: inst_var,
            field_name: "privField".to_string(),
        });
    }

    fn append_class_or_builtin_op(&mut self, prog: &mut FuzzILProgram, op_choice: u64) {
        match op_choice {
            8 => self.append_class_decl_ops(prog),
            9 => {
                let b_var = prog.env.new_var(FuzzType::BigInt);
                let val = (self.rng.next_u64() % 1_000_000) as i128;
                prog.ops.push(FuzzILOp::LoadBigInt { output: b_var, val });
            }
            10 => {
                let re_var = prog.env.new_var(FuzzType::RegExp);
                prog.ops.push(FuzzILOp::LoadRegExp {
                    output: re_var,
                    pattern: "[a-z]+".to_string(),
                    flags: "gim".to_string(),
                });
            }
            11 => {
                let eval_out = prog.env.new_var(FuzzType::Unknown);
                let code_snippets = [
                    "Object.defineProperty({}, 'a', {get(){return 1}, value: 2})",
                    "Set.prototype.keys.call(new Set([1,2]))",
                    "try { throw 42; } catch(e) { e }",
                    "Reflect.defineProperty({}, 'p', {get(){}, value:1})",
                ];
                let snippet = code_snippets[self.rng.below(code_snippets.len() as u64) as usize];
                prog.ops.push(FuzzILOp::EvalScript { output: eval_out, code: snippet.to_string() });
            }
            12 => {
                let set_var = prog.env.new_var(FuzzType::MapSet);
                prog.ops.push(FuzzILOp::CreateSet { output: set_var, elements: vec![] });
                let out = prog.env.new_var(FuzzType::Unknown);
                let methods = ["keys", "values", "entries", "forEach"];
                let method = methods[(self.rng.below(4) as usize).min(3)].to_string();
                prog.ops.push(FuzzILOp::CallMethod {
                    output: out,
                    object: set_var,
                    method,
                    args: vec![],
                });
            }
            13 => self.append_proxy_ops(prog, true),
            14 => {
                if let (Some(l), Some(r)) = (
                    prog.env.find_var_of_type(FuzzType::Number),
                    prog.env.find_var_of_type(FuzzType::Number),
                ) {
                    let out = prog.env.new_var(FuzzType::Number);
                    prog.ops.push(FuzzILOp::BinaryOperation {
                        output: out,
                        op: "**".to_string(),
                        lhs: l,
                        rhs: r,
                    });
                }
            }
            15 => {
                prog.ops.push(FuzzILOp::BeginTry);
                if let Some(val) = prog.env.find_var_of_type(FuzzType::Number) {
                    prog.ops.push(FuzzILOp::Throw { val });
                }
                let catch_var = prog.env.new_var(FuzzType::Number);
                prog.ops.push(FuzzILOp::BeginCatch { catch_var });
                prog.ops.push(FuzzILOp::EndTryCatch);
            }
            _ => {
                if let Some(obj) = prog.env.find_var_of_type(FuzzType::Object) {
                    let out = prog.env.new_var(FuzzType::Unknown);
                    prog.ops.push(FuzzILOp::CallMethod {
                        output: out,
                        object: obj,
                        method: "toString".to_string(),
                        args: vec![],
                    });
                }
            }
        }
    }

    /// Master mutation method: applies InputMutator, OperationMutator, CombineMutator, or CodeInsertionMutator.
    pub fn mutate(&mut self, prog: &mut FuzzILProgram, corpus: Option<&[FuzzILProgram]>) {
        let choice = self.rng.below(4);
        match choice {
            0 => self.mutate_inputs(prog),
            1 => self.mutate_operations(prog),
            2 => {
                if let Some(corpus_progs) = corpus {
                    if !corpus_progs.is_empty() {
                        let sec_idx = self.rng.below(corpus_progs.len() as u64) as usize;
                        self.combine_programs(prog, &corpus_progs[sec_idx]);
                        return;
                    }
                }
                self.append_typed_op(prog);
            }
            _ => self.append_typed_op(prog),
        }
    }

    /// InputMutator: Swaps variable inputs in instructions with compatible variables from scope.
    fn mutate_inputs(&mut self, prog: &mut FuzzILProgram) {
        if prog.ops.is_empty() {
            return;
        }
        let idx = self.rng.below(prog.ops.len() as u64) as usize;
        match &mut prog.ops[idx] {
            FuzzILOp::BinaryOperation { lhs, rhs, .. } => {
                if let Some(alt) = prog.env.find_var_of_type(FuzzType::Number) {
                    if self.rng.gen_bool(0.5) {
                        *lhs = alt;
                    } else {
                        *rhs = alt;
                    }
                }
            }
            FuzzILOp::SetProperty { value, .. } => {
                if let Some(alt) = prog.env.find_var_of_type(FuzzType::Number) {
                    *value = alt;
                }
            }
            FuzzILOp::SetElement { value, .. } => {
                if let Some(alt) = prog.env.find_var_of_type(FuzzType::Number) {
                    *value = alt;
                }
            }
            _ => {}
        }
    }

    /// OperationMutator: Swaps binary operators, methods, or property descriptors.
    fn mutate_operations(&mut self, prog: &mut FuzzILProgram) {
        if prog.ops.is_empty() {
            return;
        }
        let idx = self.rng.below(prog.ops.len() as u64) as usize;
        match &mut prog.ops[idx] {
            FuzzILOp::BinaryOperation { op, .. } => {
                *op = match self.rng.below(7) {
                    0 => "+",
                    1 => "-",
                    2 => "*",
                    3 => "/",
                    4 => "%",
                    5 => "==",
                    _ => "===",
                }
                .to_string();
            }
            FuzzILOp::LoadFloat { val, .. } => {
                *val = match self.rng.below(4) {
                    0 => f64::NAN,
                    1 => f64::INFINITY,
                    2 => -0.0,
                    _ => 2.225_073_858_507_201_4e-308,
                };
            }
            _ => {}
        }
    }

    /// CombineMutator (SpliceMutator): Takes ops from `secondary` and appends/splices into `primary`.
    fn combine_programs(&mut self, primary: &mut FuzzILProgram, secondary: &FuzzILProgram) {
        if secondary.ops.is_empty() {
            return;
        }
        let take_count = (secondary.ops.len() / 2).clamp(1, 10);
        let max_start = secondary.ops.len().saturating_sub(take_count);
        let start_pos = self.rng.below((max_start + 1) as u64) as usize;

        for op in &secondary.ops[start_pos..start_pos + take_count] {
            primary.ops.push(op.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::fuzzil::FuzzILLifter;

    #[test]
    fn test_fuzzil_mutator_generation_and_lifting() {
        let mut mutator = FuzzILMutator::new(0xCAFE_BABE_1234_5678);
        let prog = mutator.generate_program(15);
        assert!(!prog.ops.is_empty());

        let js = FuzzILLifter::lift(&prog);
        assert!(js.contains("let v_0 = 42;"));
        assert!(js.contains("let v_1 = 3.141592653589793;"));
    }

    #[test]
    fn test_fuzzil_combine_mutator() {
        let mut mutator = FuzzILMutator::new(0x1234_5678);
        let mut prog1 = mutator.generate_program(5);
        let prog2 = mutator.generate_program(5);

        let initial_len = prog1.ops.len();
        mutator.combine_programs(&mut prog1, &prog2);
        assert!(prog1.ops.len() > initial_len);
    }
}
