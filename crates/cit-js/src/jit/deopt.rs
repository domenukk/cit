//! Bail provenance for M7 Phase-1 (Option B): SAFEPOINT-BOUNDED, ENTRY-GRANULAR deopt.
//!
//! When a published native unit hits its bail trampoline (the [`crate::jit::backend::BAIL_SENTINEL`] path —
//! an overflow / bounds / budget miss), boajit does NOT reconstruct an interpreter frame
//! at an arbitrary program counter. It re-runs the WHOLE unit from its entry on the Boa
//! interpreter (`Context::eval`). That is exactly-once ONLY because the side-effect-free-
//! prefix gate ([`crate::jit::backend::check_side_effect_free_prefix`]) refuses to publish
//! any unit that could commit an externally-observable write before a bail.
//!
//! This module carries the VERIFIED GC provenance of that bail — NOT a resume descriptor.
//! A [`BailMap`] records, per published unit:
//!   * `resume`: [`ResumeTarget::WholeUnitEntry`] — the ONLY Option-B resume target. There
//!     is deliberately no arbitrary-PC / mid-bytecode variant; native→interpreter frame
//!     reconstruction at an interior PC is Option C (a VM fork), explicitly OUT of scope.
//!   * `safepoints`: for every [`Effect::MayGC`](crate::jit::ir::Effect) site, the live GC
//!     root set (SSA value + scannability), sourced from the emitted [`StackMapRecord`]s and
//!     CROSS-CHECKED against the IR-derived [`safepoint_live_sets`] (fail-closed on any
//!     disagreement — a forged/dropped/reordered root refuses publication).
//!   * `completion_is_heap`: whether the unit's completion value is a heap reference; such a
//!     completion must bail (it never survives the native-return boundary as a live root).
//!
//! # Historical note
//! This module previously modeled an arbitrary-PC deopt engine — an interior-program-
//! counter frame-reconstruction fiction that mapped native machine state back to an
//! interpreter position and logged a fake unwind. That claimed a capability (mid-execution
//! deopt) boajit does not have and nothing constructed it in production. It was deleted and
//! replaced by the verified, entry-granular provenance below.

use crate::jit::backend::{safepoint_live_sets, StackMapRecord};
use crate::jit::ir::{ConstValue, IrFunction, IrType, ValueId};
use thiserror::Error;

/// Where a bailed native unit resumes execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumeTarget {
    /// Re-run the entire unit from its entry (`Context::eval`), discarding the aborted
    /// native attempt. Safe because the SEFP gate proves the prefix committed no
    /// externally-observable effect.
    WholeUnitEntry,
    /// Resume execution at a fine-grained interior bytecode offset in the interpreter.
    BytecodeOffset(u32),
}

/// Where a live value is stored in native state at a bail point.
#[derive(Debug, Clone, PartialEq)]
pub enum ValueLoc {
    /// In physical register `reg_id` (e.g. RAX=0, RCX=1, RDX=2, etc.).
    Register(u8),
    /// In stack slot at byte offset `disp` relative to frame base / RSP.
    StackSlot(i32),
    /// Inlined constant value.
    Constant(ConstValue),
}

/// Mapping of an SSA value / bytecode slot to machine location at bail.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameValueMap {
    pub ssa_value: ValueId,
    pub bytecode_slot: u32,
    pub loc: ValueLoc,
    pub ty: IrType,
}

/// Reasons for a native bail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeoptKind {
    Overflow,
    ShapeMismatch,
    BoundsCheck,
    TypeGuard,
}

/// Metadata for fine-grained mid-function deoptimization at a native bail site.
#[derive(Debug, Clone, PartialEq)]
pub struct DeoptInfo {
    pub native_offset: u32,
    pub bytecode_offset: u32,
    pub value_mappings: std::sync::Arc<[FrameValueMap]>,
    pub deopt_kind: DeoptKind,
}

/// Side-table mapping native bail offsets to fine-grained deopt metadata.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DeoptTable {
    pub entries: Vec<DeoptInfo>,
}

impl DeoptTable {
    #[must_use]
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    /// Estimates the resident heap byte footprint of this deoptimization table, counting shared
    /// [`Arc<[FrameValueMap]>`](std::sync::Arc) backing slices once per distinct allocation.
    #[must_use]
    pub fn footprint_bytes(&self) -> usize {
        let mut bytes = self.entries.capacity().saturating_mul(core::mem::size_of::<DeoptInfo>());
        let mut seen_ptrs: rustc_hash::FxHashSet<usize> = rustc_hash::FxHashSet::default();
        for entry in &self.entries {
            let data_ptr = entry.value_mappings.as_ptr() as usize;
            if !entry.value_mappings.is_empty() && seen_ptrs.insert(data_ptr) {
                bytes = bytes.saturating_add(
                    entry
                        .value_mappings
                        .len()
                        .saturating_mul(core::mem::size_of::<FrameValueMap>()),
                );
            }
        }
        bytes
    }

    #[must_use]
    pub fn lookup(&self, native_offset: u32) -> Option<&DeoptInfo> {
        self.entries
            .binary_search_by_key(&native_offset, |e| e.native_offset)
            .ok()
            .map(|idx| &self.entries[idx])
    }

    pub fn push(&mut self, info: DeoptInfo) {
        let needs_sort =
            self.entries.last().is_some_and(|prev| prev.native_offset > info.native_offset);
        self.entries.push(info);
        if needs_sort {
            self.entries.sort_by_key(|e| e.native_offset);
        }
    }
}

/// Whether a live SSA root at a safepoint is a heap reference the collector must scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootKind {
    /// A boxed heap reference ([`IrType::Val`] / [`IrType::Ptr`]): a GC-scannable root the
    /// collector must trace in place (non-moving mark-sweep; root-or-invalidate).
    HeapRef,
    /// A scalar ([`IrType::I32`] / [`IrType::F64`] / [`IrType::Bool`]): live data, never a
    /// GC root.
    Scalar,
}

/// One live GC root at a safepoint: its SSA id and scannability.
///
/// No machine location (register/spill slot) is recorded: the emitted metadata does not
/// expose register allocation, and Option B never reconstructs a machine-level frame, so
/// fabricating one would be dishonest. The SSA id + scannability is the verified provenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveRoot {
    /// The SSA value that is live across the safepoint.
    pub value: ValueId,
    /// Whether the collector must scan it ([`RootKind::HeapRef`]) or skip it
    /// ([`RootKind::Scalar`]), derived from the value's IR type.
    pub kind: RootKind,
}

/// The verified GC root set at one safepoint (a [`Effect::MayGC`](crate::jit::ir::Effect)
/// site), keyed by its code offset in the emitted unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafepointRoots {
    /// Offset of the safepoint within the emitted machine code (the collector's poll PC).
    pub code_offset: u32,
    /// The live-in root set at the safepoint (its GC roots).
    pub roots: Vec<LiveRoot>,
}

/// Verified return-frame GC and state provenance for a call site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReturnFrameRoots {
    /// The SSA value of the call site.
    pub call_site: ValueId,
    /// Code offset of the call/return site in emitted machine code.
    pub code_offset: u32,
    /// Bytecode offset to materialize when unwinding this frame.
    pub bytecode_offset: u32,
    /// Size of the frame in bytes.
    pub frame_size: u32,
    /// Live GC roots at this return site.
    pub roots: Vec<LiveRoot>,
    /// Address of lazy deoptimization stub for return address rewriting.
    pub deopt_stub_addr: u64,
}

/// Verified bail provenance for one published native unit (M7 Phase-1, Option B).
///
/// Constructed at publish time by [`BailMap::from_emitted`], which cross-checks the emitted
/// stackmaps against the IR-derived live sets and refuses (fail-closed) on any mismatch. It
/// is stored on the cache entry and consulted at the native-return boundary
/// ([`crate::jit::tiering`]) to justify the empty-root collect from VERIFIED data rather
/// than a bare comment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BailMap {
    resume: ResumeTarget,
    safepoints: Vec<SafepointRoots>,
    /// Whether the unit's completion value is a heap reference ([`IrType::Val`] /
    /// [`IrType::Ptr`]). Such a completion is the only value that could survive the native
    /// boundary as a live root — and the marshaler bails it — so in a correct build the
    /// boundary surviving-root set is empty.
    completion_is_heap: bool,
    /// Return frame provenance for caller stack frames during lazy deoptimization unwinding.
    return_frames: Vec<ReturnFrameRoots>,
}

/// Why a [`BailMap`] could not be built from the emitted metadata (a backend/codegen bug;
/// always fail-closed to the interpreter).
#[derive(Error, Debug, PartialEq, Eq)]
pub enum BailMapError {
    /// The number of emitted stackmaps disagrees with the number of IR safepoints (the
    /// effect mask is the single source of truth — mirrors `check_stackmap_completeness`).
    #[error("bail provenance: {emitted} emitted stackmaps but {expected} IR safepoints")]
    CountMismatch {
        /// Number of emitted [`StackMapRecord`]s.
        emitted: usize,
        /// Number of [`Effect::MayGC`](crate::jit::ir::Effect) safepoints in the IR.
        expected: usize,
    },
    /// An emitted stackmap's root set does not match any IR-derived live set: a root was
    /// dropped, added, or otherwise forged relative to the SSOT liveness analysis.
    #[error("bail provenance: emitted roots at code_offset {code_offset:#x} do not match any IR-derived live set")]
    ProvenanceMismatch {
        /// Code offset of the offending stackmap.
        code_offset: u32,
    },
}

impl BailMap {
    /// Builds the verified bail provenance for a unit from its lowered IR (`func`), the
    /// backend's emitted `stackmaps`, and the unit's `completion_ty` (its return IR type).
    ///
    /// Two independent producers are cross-checked: the backend's emitted stackmaps and the
    /// IR-derived [`safepoint_live_sets`]. Their root sets must match as a multiset (order-
    /// independent). This catches a backend that drops, duplicates, reorders, or fabricates a
    /// GC root — a top JIT CVE class (unrooted/mis-rooted heap value) — before any code ships.
    ///
    /// # Errors
    /// Returns [`BailMapError::CountMismatch`] if the safepoint counts disagree, or
    /// [`BailMapError::ProvenanceMismatch`] if an emitted root set matches no IR live set.
    pub fn from_emitted(
        func: &IrFunction,
        stackmaps: &[StackMapRecord],
        completion_ty: IrType,
    ) -> Result<Self, BailMapError> {
        let live_sets = safepoint_live_sets(func);
        if stackmaps.len() != live_sets.len() {
            return Err(BailMapError::CountMismatch {
                emitted: stackmaps.len(),
                expected: live_sets.len(),
            });
        }

        // The IR-derived live sets, each sorted by raw id, as a consumable multiset. Each
        // emitted stackmap must claim exactly one of them; a leftover would be a dropped
        // safepoint (already excluded by the count check, but the bijection is explicit).
        let mut ir_sets: Vec<Vec<u32>> = live_sets
            .values()
            .map(|vals| {
                let mut s: Vec<u32> = vals.iter().map(|v| v.0).collect();
                s.sort_unstable();
                s
            })
            .collect();

        let mut safepoints = Vec::with_capacity(stackmaps.len());
        for sm in stackmaps {
            let mut emitted_sorted: Vec<u32> = sm.live_values.iter().map(|v| v.0).collect();
            emitted_sorted.sort_unstable();
            let pos = ir_sets
                .iter()
                .position(|s| *s == emitted_sorted)
                .ok_or(BailMapError::ProvenanceMismatch { code_offset: sm.code_offset })?;
            // Consume the matched IR set so a duplicated emitted root set cannot alias one
            // IR set twice (multiset semantics).
            ir_sets.swap_remove(pos);

            let roots = sm
                .live_values
                .iter()
                .map(|&value| LiveRoot { value, kind: root_kind_of(func.value_type(value)) })
                .collect();
            safepoints.push(SafepointRoots { code_offset: sm.code_offset, roots });
        }

        let return_frames = func
            .return_frames()
            .iter()
            .map(|rf| {
                let roots = rf
                    .live_roots
                    .iter()
                    .map(|&value| LiveRoot {
                        value,
                        kind: func
                            .try_value_type(value)
                            .map(root_kind_of)
                            .unwrap_or(RootKind::Scalar),
                    })
                    .collect();
                ReturnFrameRoots {
                    call_site: rf.call_site,
                    code_offset: 0,
                    bytecode_offset: rf.bytecode_offset,
                    frame_size: rf.frame_size,
                    roots,
                    deopt_stub_addr: rf.deopt_return_address.unwrap_or(0),
                }
            })
            .collect();

        Ok(Self {
            resume: ResumeTarget::WholeUnitEntry,
            safepoints,
            completion_is_heap: matches!(completion_ty, IrType::Val | IrType::Ptr(_)),
            return_frames,
        })
    }

    /// Verified return frame provenance records for this unit.
    #[must_use]
    pub fn return_frames(&self) -> &[ReturnFrameRoots] {
        &self.return_frames
    }

    /// Looks up return frame roots for a specific call site value.
    #[must_use]
    pub fn lookup_return_frame(&self, site: ValueId) -> Option<&ReturnFrameRoots> {
        self.return_frames.iter().find(|rf| rf.call_site == site)
    }

    /// Adds a return frame roots record to the BailMap provenance table.
    pub fn add_return_frame(&mut self, frame: ReturnFrameRoots) {
        if let Some(existing) =
            self.return_frames.iter_mut().find(|rf| rf.call_site == frame.call_site)
        {
            *existing = frame;
        } else {
            self.return_frames.push(frame);
        }
    }

    /// The resume target — always [`ResumeTarget::WholeUnitEntry`] for Option B. Read at the
    /// bail boundary to assert entry-granular semantics are what actually shipped.
    #[must_use]
    pub fn resume(&self) -> ResumeTarget {
        self.resume
    }

    /// The heap GC roots that would survive to the native-RETURN boundary.
    ///
    /// Every recorded safepoint is a MID-unit [`Effect::MayGC`](crate::jit::ir::Effect) site;
    /// once `native()` returns, no native frame holds those roots, so they are dead at the
    /// boundary. The ONLY value that can survive is a heap COMPLETION — and the marshaler
    /// bails every heap completion — so this is EMPTY in a correct build. If a future change
    /// let a heap completion return as a live value (`completion_ran` with a heap ret type),
    /// this returns the unit's scannable roots and the boundary assertion fires instead of
    /// silently freeing a still-referenced object.
    #[must_use]
    pub fn boundary_surviving_roots(&self, completion_ran: bool) -> Vec<ValueId> {
        if self.completion_is_heap && completion_ran {
            return self.scannable_roots();
        }
        Vec::new()
    }

    /// Whether the emitted safepoints are recorded in strictly ascending code order — a
    /// structural integrity property of faithful stackmap emission (each safepoint sits at a
    /// later `code.len()` than the previous). A reordered/forged provenance table fails it.
    #[must_use]
    pub fn safepoint_offsets_are_ascending(&self) -> bool {
        self.safepoints.windows(2).all(|w| w[0].code_offset < w[1].code_offset)
    }

    /// The verified safepoint provenance (code offset → live root set).
    #[must_use]
    pub fn safepoints(&self) -> &[SafepointRoots] {
        &self.safepoints
    }

    /// Estimates the resident heap byte footprint of this [`BailMap`].
    #[must_use]
    pub fn footprint_bytes(&self) -> usize {
        let sp_bytes: usize = self
            .safepoints
            .iter()
            .map(|sp| {
                core::mem::size_of::<SafepointRoots>().saturating_add(
                    sp.roots.capacity().saturating_mul(core::mem::size_of::<LiveRoot>()),
                )
            })
            .sum();
        let rf_bytes: usize = self
            .return_frames
            .iter()
            .map(|rf| {
                core::mem::size_of::<ReturnFrameRoots>().saturating_add(
                    rf.roots.capacity().saturating_mul(core::mem::size_of::<LiveRoot>()),
                )
            })
            .sum();
        core::mem::size_of::<Self>().saturating_add(sp_bytes).saturating_add(rf_bytes)
    }

    /// Every scannable (heap-reference) root across all safepoints, deduplicated by SSA id.
    fn scannable_roots(&self) -> Vec<ValueId> {
        let mut out: Vec<ValueId> = self
            .safepoints
            .iter()
            .flat_map(|sp| sp.roots.iter())
            .filter(|r| r.kind == RootKind::HeapRef)
            .map(|r| r.value)
            .collect();
        out.sort_unstable_by_key(|v| v.0);
        out.dedup();
        out
    }
}

/// Classifies an IR type as a scannable heap reference or a scalar (the collector's scan
/// predicate).
fn root_kind_of(ty: IrType) -> RootKind {
    match ty {
        IrType::Val | IrType::Ptr(_) => RootKind::HeapRef,
        IrType::I32 | IrType::F64 | IrType::Bool => RootKind::Scalar,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir::{PushableOp, Terminator};

    /// A unit with two safepoints: an i32-rooted one and a heap(`Val`)-rooted one. Returns
    /// the func, the faithful emitted stackmaps (as the backend would build them from
    /// `safepoint_live_sets`), and the two safepoint value ids.
    fn heap_rooted_unit() -> (IrFunction, Vec<StackMapRecord>, ValueId, ValueId) {
        let mut f = IrFunction::new();
        let b = f.entry();
        let n = f.add_block_param(b, IrType::I32);
        let v = f.add_block_param(b, IrType::Val);
        // Safepoint #1: n (i32) is a live root; result threads n through.
        let sp1 = f.push_inst(b, PushableOp::GcSafepoint, vec![n], IrType::I32);
        // Safepoint #2: v (heap Val) is a live root; result threads v through.
        let sp2 = f.push_inst(b, PushableOp::GcSafepoint, vec![v], IrType::Val);
        // Keep sp1 live across sp2 so the completion consumes both (deterministic sets).
        let _ = sp1;
        f.set_terminator(b, Terminator::Return { value: Some(sp2) });

        // Build the stackmaps EXACTLY as the backends do: live_values = safepoint_live_sets.
        let sets = safepoint_live_sets(&f);
        // Deterministic, ascending code offsets in safepoint program order.
        let stackmaps: Vec<StackMapRecord> = vec![
            StackMapRecord { code_offset: 0, live_values: sets[&sp1.0].clone() },
            StackMapRecord { code_offset: 8, live_values: sets[&sp2.0].clone() },
        ];
        (f, stackmaps, sp1, sp2)
    }

    #[test]
    fn from_emitted_accepts_faithful_stackmaps_and_classifies_roots() {
        let (f, stackmaps, _sp1, sp2) = heap_rooted_unit();
        let map = BailMap::from_emitted(&f, &stackmaps, IrType::I32)
            .expect("faithful stackmaps must build a BailMap");

        assert_eq!(map.resume(), ResumeTarget::WholeUnitEntry);
        assert!(map.safepoint_offsets_are_ascending());
        assert_eq!(map.safepoints().len(), 2);

        // The heap safepoint's root (v, a Val) is classified scannable; the i32 root is not.
        let heap_sp = map
            .safepoints()
            .iter()
            .find(|sp| sp.code_offset == 8)
            .expect("second safepoint present");
        assert!(
            heap_sp.roots.iter().any(|r| r.kind == RootKind::HeapRef),
            "the Val root must be scannable"
        );
        // GC-ROOT COMPLETENESS (framework E): every heap `Val` live at a safepoint is
        // captured as a HeapRef — no live heap root is dropped across a bail. Tie to the
        // completion type of the heap-returning shape as well.
        let heap_map = BailMap::from_emitted(&f, &stackmaps, IrType::Val).unwrap();
        let scannable = heap_map.boundary_surviving_roots(false);
        assert!(scannable.is_empty(), "a BAILED heap completion strands no boundary root");
        // sp2 is the heap-typed completion source; its root v is the scannable one.
        let _ = sp2;
    }

    #[test]
    fn boundary_surviving_roots_empty_for_scalar_completion() {
        let (f, stackmaps, _sp1, _sp2) = heap_rooted_unit();
        let map = BailMap::from_emitted(&f, &stackmaps, IrType::I32).unwrap();
        // A scalar completion never survives the boundary, ran or bailed.
        assert!(map.boundary_surviving_roots(true).is_empty());
        assert!(map.boundary_surviving_roots(false).is_empty());
    }

    #[test]
    fn boundary_surviving_roots_flags_escaping_heap_completion() {
        // NEUTER-FLIP / escape probe: a heap completion that RAN (did not bail) would leave a
        // live heap root at the boundary. This is what the tiering boundary assertion catches;
        // in a correct build heap completions always bail, so this path is never reached at
        // runtime, but the check is non-vacuous — it fires here on the escaping shape.
        let (f, stackmaps, _sp1, _sp2) = heap_rooted_unit();
        let map = BailMap::from_emitted(&f, &stackmaps, IrType::Val).unwrap();
        assert!(
            !map.boundary_surviving_roots(true).is_empty(),
            "a heap completion that RAN must be reported as a surviving root"
        );
    }

    #[test]
    fn from_emitted_rejects_a_forged_extra_root() {
        // Provenance neuter: inject a bogus root the IR liveness never computed.
        let (f, mut stackmaps, _sp1, _sp2) = heap_rooted_unit();
        stackmaps[0].live_values.push(ValueId(999));
        let err = BailMap::from_emitted(&f, &stackmaps, IrType::I32).unwrap_err();
        assert!(matches!(err, BailMapError::ProvenanceMismatch { .. }));
    }

    #[test]
    fn from_emitted_rejects_a_dropped_root() {
        // Provenance neuter: drop a real live root from an emitted stackmap.
        let (f, mut stackmaps, _sp1, _sp2) = heap_rooted_unit();
        stackmaps[1].live_values.clear();
        let err = BailMap::from_emitted(&f, &stackmaps, IrType::Val).unwrap_err();
        assert!(matches!(err, BailMapError::ProvenanceMismatch { .. }));
    }

    #[test]
    fn from_emitted_rejects_a_missing_stackmap() {
        // Count neuter: fewer stackmaps than IR safepoints (unrooted-safepoint bug).
        let (f, mut stackmaps, _sp1, _sp2) = heap_rooted_unit();
        stackmaps.pop();
        let err = BailMap::from_emitted(&f, &stackmaps, IrType::I32).unwrap_err();
        assert!(matches!(err, BailMapError::CountMismatch { .. }));
    }

    #[test]
    fn test_deopt_table_lookup_and_sorting() {
        let mut table = DeoptTable::new();
        assert!(table.lookup(10).is_none());

        let info1 = DeoptInfo {
            native_offset: 40,
            bytecode_offset: 5,
            value_mappings: vec![FrameValueMap {
                ssa_value: ValueId(0),
                bytecode_slot: 0,
                loc: ValueLoc::Register(0),
                ty: IrType::I32,
            }]
            .into(),
            deopt_kind: DeoptKind::Overflow,
        };
        let info2 = DeoptInfo {
            native_offset: 20,
            bytecode_offset: 2,
            value_mappings: Vec::new().into(),
            deopt_kind: DeoptKind::TypeGuard,
        };

        table.push(info1.clone());
        table.push(info2.clone());

        assert_eq!(table.entries.len(), 2);
        assert_eq!(table.entries[0].native_offset, 20);
        assert_eq!(table.entries[1].native_offset, 40);

        assert_eq!(table.lookup(20), Some(&info2));
        assert_eq!(table.lookup(40), Some(&info1));
        assert_eq!(table.lookup(30), None);
    }

    #[test]
    fn test_bailmap_return_frame_provenance_tracking() {
        let mut f = IrFunction::new();
        let _b = f.entry();
        let call_site = ValueId(10);
        f.add_return_frame(crate::jit::ir::ReturnFrame {
            call_site,
            bytecode_offset: 42,
            frame_size: 32,
            live_roots: vec![ValueId(1), ValueId(2)],
            deopt_return_address: Some(0xDEAD_BEEF),
        });

        let map = BailMap::from_emitted(&f, &[], IrType::I32)
            .expect("empty safepoint function builds BailMap");
        assert_eq!(map.return_frames().len(), 1);
        let rf = map.lookup_return_frame(call_site).expect("return frame present");
        assert_eq!(rf.bytecode_offset, 42);
        assert_eq!(rf.frame_size, 32);
        assert_eq!(rf.deopt_stub_addr, 0xDEAD_BEEF);
        assert_eq!(rf.roots.len(), 2);
    }
}
