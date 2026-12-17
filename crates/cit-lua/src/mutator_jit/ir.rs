//! Tier-A unboxed scalar/slice IR (`MutatorExpr`, `MutatorStmt`, `MutatorIrProgram`).

/// Register-allocated scalar expression in the Mutator IR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MutatorExpr {
    Const(i64),
    Var(u32),
    BufLen,
    MaxSize,
    GetByte0(Box<MutatorExpr>),
    GetByte1(Box<MutatorExpr>),
    ReadU16Be1(Box<MutatorExpr>),
    ReadU16Le1(Box<MutatorExpr>),
    ReadU32Be1(Box<MutatorExpr>),
    ReadU32Le1(Box<MutatorExpr>),
    SliceBoundIndex1 {
        start: Box<MutatorExpr>,
        end: Box<MutatorExpr>,
        rel_offset: Box<MutatorExpr>,
        width: i64,
    },
    IsInBounds1 {
        offset: Box<MutatorExpr>,
        width: i64,
    },
    ReadOrDefault1 {
        offset: Box<MutatorExpr>,
        width: i64,
        big_endian: bool,
        default_val: Box<MutatorExpr>,
    },
    Crc32Range1 {
        dyn_slot: Option<u32>,
        start: Box<MutatorExpr>,
        end: Box<MutatorExpr>,
    },
    Adler32Range1 {
        dyn_slot: Option<u32>,
        start: Box<MutatorExpr>,
        end: Box<MutatorExpr>,
    },
    RandBelow(Box<MutatorExpr>),
    Add(Box<MutatorExpr>, Box<MutatorExpr>),
    Sub(Box<MutatorExpr>, Box<MutatorExpr>),
    Mul(Box<MutatorExpr>, Box<MutatorExpr>),
    Div(Box<MutatorExpr>, Box<MutatorExpr>),
    Mod(Box<MutatorExpr>, Box<MutatorExpr>),
    BitAnd(Box<MutatorExpr>, Box<MutatorExpr>),
    BitOr(Box<MutatorExpr>, Box<MutatorExpr>),
    BitXor(Box<MutatorExpr>, Box<MutatorExpr>),
    BitNot(Box<MutatorExpr>),
    Shl(Box<MutatorExpr>, Box<MutatorExpr>),
    Shr(Box<MutatorExpr>, Box<MutatorExpr>),
    Ushr(Box<MutatorExpr>, Box<MutatorExpr>),
    CmpEq(Box<MutatorExpr>, Box<MutatorExpr>),
    CmpNe(Box<MutatorExpr>, Box<MutatorExpr>),
    CmpLt(Box<MutatorExpr>, Box<MutatorExpr>),
    CmpLe(Box<MutatorExpr>, Box<MutatorExpr>),
    CmpGt(Box<MutatorExpr>, Box<MutatorExpr>),
    CmpGe(Box<MutatorExpr>, Box<MutatorExpr>),
    CmpUlt(Box<MutatorExpr>, Box<MutatorExpr>),
    Select {
        cond: Box<MutatorExpr>,
        then_val: Box<MutatorExpr>,
        else_val: Box<MutatorExpr>,
    },
    Assert {
        cond: Box<MutatorExpr>,
        val: Box<MutatorExpr>,
        error_idx: u32,
    },
    DynBytesLen {
        slot: u32,
    },
    DynBytesGetByte1 {
        slot: u32,
        index: Box<MutatorExpr>,
    },
    IntListLen {
        list_id: u32,
    },
    IntListGet1 {
        list_id: u32,
        index: Box<MutatorExpr>,
    },
    BufFind {
        haystack_dyn_slot: Option<u32>,
        needle_is_dyn: bool,
        needle_idx: u32,
        init: Box<MutatorExpr>,
        plain: bool,
        cap_slot: Option<u32>,
    },
    ConstIntLookup {
        idx: Box<MutatorExpr>,
        pairs: Vec<(i64, i64)>,
        default_val: Box<MutatorExpr>,
    },
    StateOp {
        op: u8,
        key_const_idx: u32,
        arg: Box<MutatorExpr>,
    },
}

/// Statement in the Mutator IR lowered to Cranelift CFG blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MutatorStmt {
    AssignVar {
        var: u32,
        expr: MutatorExpr,
    },
    If {
        cond: MutatorExpr,
        then_body: Vec<MutatorStmt>,
        else_body: Vec<MutatorStmt>,
    },
    While {
        cond: MutatorExpr,
        body: Vec<MutatorStmt>,
    },
    RepeatUntil {
        body: Vec<MutatorStmt>,
        cond: MutatorExpr,
    },
    ForRange {
        var: u32,
        start: MutatorExpr,
        end: MutatorExpr,
        step: MutatorExpr,
        body: Vec<MutatorStmt>,
    },
    Break,
    Continue,
    SetByte0 {
        index: MutatorExpr,
        value: MutatorExpr,
    },
    SetByte1 {
        index: MutatorExpr,
        value: MutatorExpr,
    },
    XorByte0 {
        index: MutatorExpr,
        mask: MutatorExpr,
    },
    XorByte1 {
        index: MutatorExpr,
        mask: MutatorExpr,
    },
    WriteU16Be1 {
        offset: MutatorExpr,
        value: MutatorExpr,
    },
    WriteU16Le1 {
        offset: MutatorExpr,
        value: MutatorExpr,
    },
    WriteU32Be1 {
        offset: MutatorExpr,
        value: MutatorExpr,
    },
    WriteU32Le1 {
        offset: MutatorExpr,
        value: MutatorExpr,
    },
    AppendByte {
        value: MutatorExpr,
    },
    AppendU16Be {
        value: MutatorExpr,
    },
    AppendU16Le {
        value: MutatorExpr,
    },
    AppendU32Be {
        value: MutatorExpr,
    },
    AppendU32Le {
        value: MutatorExpr,
    },
    AppendRandBytes {
        len: MutatorExpr,
    },
    AppendDonorSlice {
        max_len: MutatorExpr,
    },
    SliceBuf1 {
        start: MutatorExpr,
        end: MutatorExpr,
    },
    SetConstBytes {
        const_idx: u32,
    },
    AppendConstBytes {
        const_idx: u32,
    },
    PatchConst {
        offset: MutatorExpr,
        const_idx: u32,
    },
    PatchRandBytes {
        offset: MutatorExpr,
        len: MutatorExpr,
    },
    SpliceConst {
        offset: MutatorExpr,
        delete_len: MutatorExpr,
        const_idx: u32,
    },
    SpliceDonor {
        offset: MutatorExpr,
        delete_len: MutatorExpr,
        max_len: MutatorExpr,
    },
    AppendSnippetFromPool {
        pool_idx: u32,
        choice_expr: MutatorExpr,
        max_append_threshold: usize,
        fallback_prefix_len: usize,
    },
    DynBytesClear {
        slot: u32,
    },
    DynBytesAppendConst {
        slot: u32,
        const_idx: u32,
    },
    DynBytesAppendDyn {
        dst_slot: u32,
        src_slot: u32,
    },
    DynBytesAppendByte {
        slot: u32,
        value: MutatorExpr,
    },
    DynBytesAppendIntDec {
        slot: u32,
        value: MutatorExpr,
    },
    DynBytesAppendPoolItem {
        slot: u32,
        pool_idx: u32,
        index_1based: MutatorExpr,
    },
    DynBytesAppendTupleItem {
        dst_slot: u32,
        base_slot: u32,
        len: u32,
        index_1based: MutatorExpr,
    },
    DynBytesAppendDonorSlice {
        slot: u32,
        max_len: MutatorExpr,
    },
    DynBytesAppendRandBytes {
        slot: u32,
        len: MutatorExpr,
    },
    DynBytesAppendBufSub1 {
        slot: u32,
        start: MutatorExpr,
        end: MutatorExpr,
    },
    DynBytesAppendDynSub1 {
        dst_slot: u32,
        src_slot: u32,
        start: MutatorExpr,
        end: MutatorExpr,
    },
    DynBytesAppendQuoted {
        dst_slot: u32,
        src_slot: u32,
    },
    DynBytesGsubPlain {
        dst_slot: u32,
        src_slot: u32,
        needle_slot: u32,
        repl_slot: u32,
    },
    DynBytesPatchFromBuf {
        dst_slot: u32,
        offset: MutatorExpr,
        rep_slot: u32,
    },
    DynBytesSpliceFromBuf {
        dst_slot: u32,
        offset: MutatorExpr,
        delete_len: MutatorExpr,
        rep_slot: u32,
    },
    SetDynBytes {
        slot: u32,
    },
    AppendDynBytes {
        slot: u32,
    },
    PatchDynBytes {
        offset: MutatorExpr,
        slot: u32,
    },
    SpliceDynBytes {
        offset: MutatorExpr,
        delete_len: MutatorExpr,
        slot: u32,
    },
    IntListClear {
        list_id: u32,
    },
    IntListPush {
        list_id: u32,
        value: MutatorExpr,
    },
    IntListSet1 {
        list_id: u32,
        idx_1based: MutatorExpr,
        val: MutatorExpr,
    },
    DynBytesHavocRange1 {
        dst_slot: u32,
        src_slot: Option<u32>,
        rounds: MutatorExpr,
        start: MutatorExpr,
        end: MutatorExpr,
    },
    DynBytesKraftLengths {
        dst_slot: u32,
        src_slot: Option<u32>,
        max_bits: MutatorExpr,
    },
    StateSetBytes {
        op: u8,
        key_const_idx: u32,
        src_slot: Option<u32>,
    },
    StateGetBytes {
        op: u8,
        key_const_idx: u32,
        default_slot: Option<u32>,
        dst_slot: u32,
    },
    BitPatchBuf {
        bit_offset: MutatorExpr,
        bit_width: MutatorExpr,
        value: MutatorExpr,
    },
    DynBytesAppendLeb128 {
        slot: u32,
        value: MutatorExpr,
    },
    ClampMaxSize,
    ReturnCurrent,
    ReturnMutated,
    ReturnSkipped,
    RaiseError {
        error_idx: u32,
    },
}

/// Complete lowered IR program ready for Cranelift native compilation.
#[derive(Debug, Clone)]
pub struct MutatorIrProgram {
    pub num_vars: u32,
    pub num_dyn_bytes: u32,
    pub num_int_lists: u32,
    pub stmts: Vec<MutatorStmt>,
    pub constants: Vec<Vec<u8>>,
    pub snippet_pools: Vec<Vec<Vec<u8>>>,
    pub error_messages: Vec<String>,
    pub may_resize: bool,
}

impl MutatorIrProgram {
    #[must_use]
    pub fn intern_const(&mut self, bytes: Vec<u8>) -> u32 {
        if let Some(pos) = self.constants.iter().position(|c| *c == bytes) {
            return pos as u32;
        }
        let idx = self.constants.len() as u32;
        self.constants.push(bytes);
        idx
    }

    #[must_use]
    pub fn intern_error(&mut self, msg: String) -> u32 {
        if let Some(pos) = self.error_messages.iter().position(|m| *m == msg) {
            return pos as u32;
        }
        let idx = self.error_messages.len() as u32;
        self.error_messages.push(msg);
        idx
    }

    #[must_use]
    pub fn uses_donors(&self) -> bool {
        fn stmts_use_donors(stmts: &[MutatorStmt]) -> bool {
            stmts.iter().any(|s| match s {
                MutatorStmt::AppendDonorSlice { .. }
                | MutatorStmt::SpliceDonor { .. }
                | MutatorStmt::DynBytesAppendDonorSlice { .. }
                | MutatorStmt::DynBytesHavocRange1 { .. } => true,
                MutatorStmt::If { then_body, else_body, .. } => {
                    stmts_use_donors(then_body) || stmts_use_donors(else_body)
                }
                MutatorStmt::While { body, .. }
                | MutatorStmt::RepeatUntil { body, .. }
                | MutatorStmt::ForRange { body, .. } => stmts_use_donors(body),
                _ => false,
            })
        }
        stmts_use_donors(&self.stmts)
    }
}
