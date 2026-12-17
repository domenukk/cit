//! Failure-safe reverse edge tracking ([`ReverseChainList`]) for direct and indirect branch
//! chaining, backed by [`U64MixBuildHasher`] maps and inline small-key lists.

use core::hash::Hash;
use core::mem;

use rust_alloc::boxed::Box;
use rust_alloc::sync::Arc;
use rust_alloc::vec;
use rust_alloc::vec::Vec;

use crate::sync::{HashMap, Mutex, MutexGuard};

use super::{patch_slab_group_with, BranchPatchKind, ChainError, ChainTargetTable, RawPatchTuple};
use crate::cache::U64MixBuildHasher;
use crate::ffi::{self, SyncCoreOutcome};
use crate::qsbr::QsbrDomain;
use crate::slab::ExecutableSlabSlot;

type FastMap<K, V> = HashMap<K, V, U64MixBuildHasher>;

/// Incoming direct-branch edge recorded inside [`ReverseChainList`].
#[derive(Debug, Clone)]
pub struct DirectChainEdge {
    /// Compiled predecessor slot holding the branch instruction.
    pub source_slot: ExecutableSlabSlot,
    /// Byte offset inside `source_slot` of the 4-byte patch word.
    pub patch_offset: usize,
    /// Patch encoding (`X86Rel32`, `X86JccRel32`, or `Aarch64Branch26`).
    pub kind: BranchPatchKind,
    /// Predecessor's unchained exit-stub RX address restored on unchain.
    pub fallback_rx_addr: usize,
}

/// Incoming indirect edge in a [`ChainTargetTable`] recorded inside [`ReverseChainList`].
#[derive(Debug, Clone)]
pub struct IndirectChainEdge {
    /// Shared target table read by the predecessor's indirect exit jump.
    pub table: Arc<ChainTargetTable>,
    /// Slot index inside `table`.
    pub index: usize,
    /// Unchained exit-stub address restored on unchain.
    pub fallback_rx_addr: u64,
}

/// Summary of edges unchained by [`ReverseChainList::unchain_target`] or
/// [`ReverseChainList::unchain_all`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnchainReport {
    /// Number of direct machine-code jump sites reset to their fallback exit stubs.
    pub direct_unchained: usize,
    /// Number of indirect [`ChainTargetTable`] slots reset to their fallback exit stubs.
    pub indirect_unchained: usize,
    /// Cross-thread core serialization mechanism used after unchaining.
    pub sync_outcome: SyncCoreOutcome,
}

/// Source identifiers collected when unchaining targets via
/// [`ReverseChainList::unchain_targets_returning_sources_with_qsbr`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnchainedSources {
    /// RX base addresses of direct-branch predecessor slots whose jumps were reset.
    pub direct_source_addrs: Vec<usize>,
    /// Indirect [`ChainTargetTable`] slot indices reset to their fallback stubs.
    pub indirect_table_slots: Vec<usize>,
}

/// Inline small-vec storing 1 or 2 target block keys without heap allocation (covers single-exit
/// and conditional taken/not-taken blocks as well as 1:1 indirect table slots).
#[derive(Debug)]
pub(super) enum TargetKeyList<K> {
    Empty,
    One(K),
    Two(K, K),
    Many(Vec<K>),
}

impl<K: Eq> TargetKeyList<K> {
    pub(super) fn push_unique(&mut self, key: K) {
        match mem::replace(self, Self::Empty) {
            Self::Empty => *self = Self::One(key),
            Self::One(a) => {
                *self = if a == key { Self::One(a) } else { Self::Two(a, key) };
            }
            Self::Two(a, b) => {
                *self = if a == key || b == key {
                    Self::Two(a, b)
                } else {
                    Self::Many(vec![a, b, key])
                };
            }
            Self::Many(mut v) => {
                if !v.contains(&key) {
                    v.push(key);
                }
                *self = Self::Many(v);
            }
        }
    }

    /// Removes `key` and returns `true` if the list became empty.
    pub(super) fn remove_key(&mut self, key: &K) -> bool {
        match mem::replace(self, Self::Empty) {
            Self::Empty => true,
            Self::One(a) => {
                if &a == key {
                    true
                } else {
                    *self = Self::One(a);
                    false
                }
            }
            Self::Two(a, b) => {
                if &a == key {
                    *self = Self::One(b);
                } else if &b == key {
                    *self = Self::One(a);
                } else {
                    *self = Self::Two(a, b);
                }
                false
            }
            Self::Many(mut v) => {
                v.retain(|k| k != key);
                let empty = v.is_empty();
                if !empty {
                    *self = Self::Many(v);
                }
                empty
            }
        }
    }

    pub(super) fn for_each(self, mut f: impl FnMut(K)) {
        match self {
            Self::Empty => {}
            Self::One(a) => f(a),
            Self::Two(a, b) => {
                f(a);
                f(b);
            }
            Self::Many(v) => {
                for item in v {
                    f(item);
                }
            }
        }
    }
}

#[derive(Debug, Default)]
struct TargetEdges {
    direct: Vec<DirectChainEdge>,
    indirect: Vec<IndirectChainEdge>,
}

#[derive(Debug)]
struct ChainGraph<K> {
    incoming: FastMap<K, TargetEdges>,
    by_source_addr: FastMap<usize, TargetKeyList<K>>,
    by_table_slot: FastMap<(usize, usize), TargetKeyList<K>>,
}

impl<K> ChainGraph<K> {
    fn new() -> Self {
        Self {
            incoming: FastMap::default(),
            by_source_addr: FastMap::default(),
            by_table_slot: FastMap::default(),
        }
    }
}

impl<K: Eq + Hash + Clone> ChainGraph<K> {
    fn index_add<I: Eq + Hash>(map: &mut FastMap<I, TargetKeyList<K>>, idx: I, key: K) {
        map.entry(idx).or_insert(TargetKeyList::Empty).push_unique(key);
    }

    fn index_remove<I: Eq + Hash>(map: &mut FastMap<I, TargetKeyList<K>>, idx: &I, key: &K) {
        let now_empty = map.get_mut(idx).is_some_and(|list| list.remove_key(key));
        if now_empty {
            map.remove(idx);
        }
    }

    fn insert_direct(&mut self, target: K, edge: DirectChainEdge) {
        let src_addr = edge.source_slot.as_ptr().addr();
        Self::index_add(&mut self.by_source_addr, src_addr, target.clone());
        self.incoming.entry(target).or_default().direct.push(edge);
    }

    fn insert_indirect(&mut self, target: K, edge: IndirectChainEdge) {
        let tbl_key = (Arc::as_ptr(&edge.table).addr(), edge.index);
        Self::index_add(&mut self.by_table_slot, tbl_key, target.clone());
        self.incoming.entry(target).or_default().indirect.push(edge);
    }

    fn take_target(&mut self, target: &K) -> Option<TargetEdges> {
        let edges = self.incoming.remove(target)?;
        for d in &edges.direct {
            let src_addr = d.source_slot.as_ptr().addr();
            Self::index_remove(&mut self.by_source_addr, &src_addr, target);
        }
        for ind in &edges.indirect {
            let tbl_key = (Arc::as_ptr(&ind.table).addr(), ind.index);
            Self::index_remove(&mut self.by_table_slot, &tbl_key, target);
        }
        Some(edges)
    }

    fn take_all(&mut self) -> FastMap<K, TargetEdges> {
        self.by_source_addr.clear();
        self.by_table_slot.clear();
        mem::take(&mut self.incoming)
    }
}

#[inline]
fn edge_to_raw_patch(edge: &DirectChainEdge, target_rx: usize) -> RawPatchTuple {
    (
        edge.source_slot.slot_offset(),
        edge.source_slot.len(),
        edge.patch_offset,
        edge.kind,
        target_rx,
    )
}

#[inline]
fn can_skip_sync_for_direct<'a>(
    mut slots: impl ExactSizeIterator<Item = &'a ExecutableSlabSlot>,
    qsbr: Option<&QsbrDomain>,
) -> bool {
    if slots.len() > 0 {
        slots.all(|s| s.can_skip_cross_core_sync(qsbr))
    } else {
        qsbr.is_some_and(QsbrDomain::can_skip_cross_core_sync) && ffi::is_process_single_threaded()
    }
}

/// Tracks every incoming direct and indirect branch edge targeting each compiled block key `K`
/// so all predecessors are unchained *before* retiring or reclaiming a target slot (`RT-03`).
///
/// Unchaining is failure-safe: if patching any direct branch fails, unpatched edges remain tracked
/// in `incoming`, and [`Self::unchain_and_retire`] quarantines `slot` (revoking only its CPT
/// handle without passing it to QSBR for trap-scrubbing or slab reuse) so live incoming direct
/// branches can never UAF into reclaimed memory.
#[derive(Debug)]
pub struct ReverseChainList<K = u64> {
    patch_mu: Mutex<()>,
    graph: Mutex<ChainGraph<K>>,
    quarantined: Mutex<Vec<ExecutableSlabSlot>>,
}

impl<K> Default for ReverseChainList<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K> ReverseChainList<K> {
    /// Creates an empty [`ReverseChainList`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            patch_mu: Mutex::new(()),
            graph: Mutex::new(ChainGraph::new()),
            quarantined: Mutex::new(Vec::new()),
        }
    }

    /// Number of slots quarantined after a failed [`Self::unchain_and_retire`] call (kept mapped
    /// and unscrubbed with revoked CPT handles so unpatched direct branches cannot UAF).
    #[must_use]
    pub fn quarantined_count(&self) -> usize {
        self.quarantined.lock().len()
    }

    /// Revokes forward-edge CPT handles for `slots` and quarantines them inside `self`
    /// (unscrubbed, unrecycled) after a failed unchain so unpatched branches cannot UAF.
    pub(crate) fn quarantine_slots(&self, slots: Vec<ExecutableSlabSlot>) {
        if slots.is_empty() {
            return;
        }
        for slot in &slots {
            slot.revoke_handle_only();
        }
        self.quarantined.lock().extend(slots);
    }
}

impl<K: Eq + Hash + Clone> ReverseChainList<K> {
    /// Records an incoming direct-branch patch site targeting `target`.
    pub fn register_direct_edge(&self, target: K, edge: DirectChainEdge) {
        self.graph.lock().insert_direct(target, edge);
    }

    /// Records an incoming indirect [`ChainTargetTable`] slot targeting `target`.
    pub fn register_indirect_edge(&self, target: K, edge: IndirectChainEdge) {
        self.graph.lock().insert_indirect(target, edge);
    }

    /// Returns `(direct_count, indirect_count)` of currently tracked incoming edges for `target`.
    #[must_use]
    pub fn incoming_counts(&self, target: &K) -> (usize, usize) {
        let g = self.graph.lock();
        g.incoming.get(target).map_or((0, 0), |e| (e.direct.len(), e.indirect.len()))
    }

    /// Removes a retiring predecessor block's **outgoing** direct stub addresses and indirect
    /// [`ChainTargetTable`] slot indices from every affected target `K` in
    /// $O(\text{in\_degree}(\text{target}))$ per registered edge, returning
    /// `(removed_direct, removed_indirect)`.
    ///
    /// Callers must ensure incoming edges pointing *at* the retiring predecessor itself have
    /// already been unchained/isolated. Remaining edges are compacted in place without allocating a
    /// temporary `keep` vector, and removed [`DirectChainEdge`] / [`IndirectChainEdge`] handles are
    /// dropped **after** releasing internal locks so `SlotLease::drop` never executes under lock.
    pub fn remove_outgoing_edges(
        &self,
        source_slot_addrs: &[usize],
        table: &Arc<ChainTargetTable>,
        table_slots: &[usize],
    ) -> (usize, usize) {
        let mut dropped_direct: Vec<DirectChainEdge> = Vec::new();
        let mut dropped_indirect: Vec<IndirectChainEdge> = Vec::new();
        let (removed_direct, removed_indirect) = {
            let _patch_guard = self.patch_mu.lock();
            let mut g = self.graph.lock();
            for &src_addr in source_slot_addrs {
                let Some(targets) = g.by_source_addr.remove(&src_addr) else {
                    continue;
                };
                targets.for_each(|target| {
                    let now_empty = g.incoming.get_mut(&target).is_some_and(|edges| {
                        // In-place compaction via `extract_if` avoids allocating a `keep` buffer
                        // while deferring `SlotLease::drop` until after releasing internal locks.
                        dropped_direct.extend(
                            edges
                                .direct
                                .extract_if(.., |d| d.source_slot.as_ptr().addr() == src_addr),
                        );
                        edges.direct.is_empty() && edges.indirect.is_empty()
                    });
                    if now_empty {
                        g.incoming.remove(&target);
                    }
                });
            }
            let tbl_addr = Arc::as_ptr(table).addr();
            for &slot_idx in table_slots {
                let Some(targets) = g.by_table_slot.remove(&(tbl_addr, slot_idx)) else {
                    continue;
                };
                targets.for_each(|target| {
                    let now_empty = g.incoming.get_mut(&target).is_some_and(|edges| {
                        dropped_indirect.extend(edges.indirect.extract_if(.., |ind| {
                            Arc::as_ptr(&ind.table).addr() == tbl_addr && ind.index == slot_idx
                        }));
                        edges.direct.is_empty() && edges.indirect.is_empty()
                    });
                    if now_empty {
                        g.incoming.remove(&target);
                    }
                });
            }
            (dropped_direct.len(), dropped_indirect.len())
        };
        drop(dropped_direct);
        drop(dropped_indirect);
        (removed_direct, removed_indirect)
    }

    /// Atomically re-patches every incoming direct and indirect edge targeting `old_key` to
    /// `new_rx_addr` and migrates their ownership to `new_key` (e.g. `B@T1 -> B@T2` tier promotion).
    ///
    /// # Errors
    /// Propagates any [`ChainError`] encountered while patching direct edges while preserving
    /// accurate tracking of both patched (`new_key`) and unpatched (`old_key`) edges.
    pub fn retarget_edges(
        &self,
        old_key: &K,
        new_key: K,
        new_rx_addr: usize,
    ) -> Result<UnchainReport, ChainError> {
        self.retarget_edges_with_qsbr(old_key, new_key, new_rx_addr, None)
    }

    /// Variant of [`Self::retarget_edges`] consulting an explicit [`QsbrDomain`] for single-worker
    /// `membarrier` elision.
    ///
    /// # Errors
    /// Same validation and failure-safe tracking guarantees as [`Self::retarget_edges`].
    pub fn retarget_edges_with_qsbr(
        &self,
        old_key: &K,
        new_key: K,
        new_rx_addr: usize,
        qsbr: Option<&QsbrDomain>,
    ) -> Result<UnchainReport, ChainError> {
        let _patch_guard = self.patch_mu.lock();
        let Some(mut edges) = self.graph.lock().take_target(old_key) else {
            return Ok(empty_unchain_report());
        };
        if let Some(oob) = edges.indirect.iter().find(|ind| ind.index >= ind.table.len()) {
            let err = ChainError::OutOfBounds { offset: oob.index, slot_len: oob.table.len() };
            self.restore_retarget_edges(old_key, new_key, Vec::new(), edges.direct, edges.indirect);
            return Err(err);
        }
        edges.direct.sort_unstable_by_key(|e| (e.source_slot.slab_identity(), e.patch_offset));
        let total_direct = edges.direct.len();
        if let Err((err, start)) = patch_sorted_direct_edges(&edges.direct, qsbr, |_| new_rx_addr) {
            let unpatched_direct = edges.direct.split_off(start);
            self.restore_retarget_edges(
                old_key,
                new_key,
                edges.direct,
                unpatched_direct,
                edges.indirect,
            );
            return Err(err);
        }
        let indirect_count = edges.indirect.len();
        for ind in &edges.indirect {
            let updated = ind.table.set(ind.index, new_rx_addr as u64);
            debug_assert!(updated, "indirect table slot bounds were pre-validated");
        }
        let can_skip = can_skip_sync_for_direct(edges.direct.iter().map(|e| &e.source_slot), qsbr);
        let sync_res = finish_sync(total_direct > 0 || indirect_count > 0, can_skip);
        {
            let mut g = self.graph.lock();
            for d in edges.direct {
                g.insert_direct(new_key.clone(), d);
            }
            for ind in edges.indirect {
                g.insert_indirect(new_key.clone(), ind);
            }
        }
        let sync_outcome = sync_res?;
        Ok(UnchainReport {
            direct_unchained: total_direct,
            indirect_unchained: indirect_count,
            sync_outcome,
        })
    }

    fn restore_retarget_edges(
        &self,
        old_key: &K,
        new_key: K,
        patched_direct: Vec<DirectChainEdge>,
        unpatched_direct: Vec<DirectChainEdge>,
        old_indirect: Vec<IndirectChainEdge>,
    ) {
        let mut g = self.graph.lock();
        for d in patched_direct {
            g.insert_direct(new_key.clone(), d);
        }
        for d in unpatched_direct {
            g.insert_direct(old_key.clone(), d);
        }
        for ind in old_indirect {
            g.insert_indirect(old_key.clone(), ind);
        }
    }

    /// Removes and unchains every incoming direct and indirect edge targeting `target`, batching
    /// direct patches per slab and executing Linux `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)`.
    ///
    /// On error, any unpatched direct or indirect edges are restored back into `self.incoming` so
    /// callers can retry or inspect remaining live predecessors.
    ///
    /// # Errors
    /// Propagates any [`ChainError`] from per-slab branch patching without discarding unpatched
    /// edges.
    pub fn unchain_target(&self, target: &K) -> Result<UnchainReport, ChainError> {
        self.unchain_target_with_qsbr(target, None)
    }

    /// Variant of [`Self::unchain_target`] consulting an explicit [`QsbrDomain`] to determine
    /// whether cross-CPU `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` can be elided.
    ///
    /// # Errors
    /// Same validation and rollback guarantees as [`Self::unchain_target`].
    pub fn unchain_target_with_qsbr(
        &self,
        target: &K,
        qsbr: Option<&QsbrDomain>,
    ) -> Result<UnchainReport, ChainError> {
        let patch_guard = self.patch_mu.lock();
        let Some(edges) = self.graph.lock().take_target(target) else {
            return Ok(empty_unchain_report());
        };
        match apply_unchain_edges(edges.direct, edges.indirect, qsbr) {
            Ok((report, dropped_direct, dropped_indirect)) => {
                drop(patch_guard);
                drop(dropped_direct);
                drop(dropped_indirect);
                Ok(report)
            }
            Err(boxed) => {
                let (err, rem_direct, rem_indirect, dropped_direct) = *boxed;
                if !rem_direct.is_empty() || !rem_indirect.is_empty() {
                    let mut g = self.graph.lock();
                    for d in rem_direct {
                        g.insert_direct(target.clone(), d);
                    }
                    for ind in rem_indirect {
                        g.insert_indirect(target.clone(), ind);
                    }
                }
                drop(patch_guard);
                drop(dropped_direct);
                Err(err)
            }
        }
    }

    /// Enforces the full `RT-03` retirement ordering in one call:
    /// 1. Unchains all incoming direct and indirect edges pointing at `target` (plus core sync).
    /// 2. **Only if unchaining succeeds**: passes `slot` to `qsbr.retire_slot(slot)` so CPT
    ///    revocation, trap-scrubbing (`0xCC`/`udf #0`), and free-range reuse wait strictly until
    ///    every online worker completes a quiescent state.
    /// 3. **On unchain error**: **NEVER** calls `qsbr.retire_slot(slot)`; instead revokes only the
    ///    forward-edge CPT handle (`slot.revoke_handle_only()`) and quarantines `slot` inside
    ///    `self` (unscrubbed, unrecycled) while keeping unpatched edges tracked in `self.incoming`.
    ///
    /// # Errors
    /// Propagates any [`ChainError`] encountered while unchaining direct edges.
    pub fn unchain_and_retire(
        &self,
        target: &K,
        slot: ExecutableSlabSlot,
        qsbr: &QsbrDomain,
    ) -> Result<UnchainReport, ChainError> {
        match self.try_unchain_and_retire(target, slot, qsbr) {
            Ok(report) => Ok(report),
            Err((err, quarantined_slot)) => {
                self.quarantined.lock().push(quarantined_slot);
                Err(err)
            }
        }
    }

    /// Ownership-returning variant of [`Self::unchain_and_retire`]: on unchain failure, revokes
    /// `slot`'s CPT handle only (never scheduling QSBR trap-scrubbing/reuse) and hands `slot`
    /// back to the caller inside `Err((err, slot))`.
    ///
    /// # Errors
    /// Returns `(ChainError, ExecutableSlabSlot)` when any direct predecessor fails to unchain.
    pub fn try_unchain_and_retire(
        &self,
        target: &K,
        slot: ExecutableSlabSlot,
        qsbr: &QsbrDomain,
    ) -> Result<UnchainReport, (ChainError, ExecutableSlabSlot)> {
        match self.unchain_target_with_qsbr(target, Some(qsbr)) {
            Ok(report) => {
                qsbr.retire_slot(slot);
                Ok(report)
            }
            Err(err) => {
                slot.revoke_handle_only();
                Err((err, slot))
            }
        }
    }

    /// Unchains and clears every tracked target across the entire map (for `code_cache_flush()`),
    /// coalescing all direct branch resets by slab and issuing **at most one** core-sync barrier.
    ///
    /// On error, any targets/edges whose direct patch group did not succeed are retained in
    /// `self.incoming` instead of being discarded.
    ///
    /// # Errors
    /// Propagates the first [`ChainError`] encountered during per-slab patching.
    pub fn unchain_all(&self) -> Result<UnchainReport, ChainError> {
        self.unchain_all_with_qsbr(None)
    }

    /// Unchains and clears every tracked target listed in `targets`, coalescing all direct branch
    /// resets by slab and issuing **at most one** core-sync barrier.
    ///
    /// # Errors
    /// Propagates the first [`ChainError`] encountered during per-slab patching while retaining
    /// unpatched edges in `self.incoming`.
    pub fn unchain_targets(&self, targets: &[K]) -> Result<UnchainReport, ChainError> {
        self.unchain_targets_with_qsbr(targets, None)
    }

    /// Unchains and clears every tracked target listed in `targets` (consulting `qsbr` for
    /// single-worker core-sync elision), coalescing all direct branch resets by slab and issuing
    /// **at most one** core-sync barrier.
    ///
    /// On error, any targets/edges whose direct patch group did not succeed (plus all indirect
    /// edges) are restored back into `self.incoming` instead of being discarded.
    ///
    /// # Errors
    /// Propagates the first [`ChainError`] encountered during per-slab patching while retaining
    /// unpatched edges in `self.incoming`.
    pub fn unchain_targets_with_qsbr(
        &self,
        targets: &[K],
        qsbr: Option<&QsbrDomain>,
    ) -> Result<UnchainReport, ChainError> {
        let (report, _sources) =
            self.unchain_targets_returning_sources_inner(targets, qsbr, false)?;
        Ok(report)
    }

    /// Variant of [`Self::unchain_targets`] that also returns deduplicated direct predecessor RX
    /// base addresses and indirect [`ChainTargetTable`] slot indices.
    ///
    /// # Errors
    /// Same validation and rollback guarantees as [`Self::unchain_targets_with_qsbr`].
    pub fn unchain_targets_returning_sources(
        &self,
        targets: &[K],
    ) -> Result<(UnchainReport, UnchainedSources), ChainError> {
        self.unchain_targets_returning_sources_inner(targets, None, true)
    }

    /// Variant of [`Self::unchain_targets_with_qsbr`] that also returns deduplicated direct
    /// predecessor RX base addresses and indirect [`ChainTargetTable`] slot indices so callers
    /// can perform targeted $O(\text{preds})$ outbound-seed invalidation without bumping a global
    /// cache-wide generation counter.
    ///
    /// # Errors
    /// Propagates the first [`ChainError`] encountered during per-slab patching while retaining
    /// unpatched edges in `self.incoming`.
    pub fn unchain_targets_returning_sources_with_qsbr(
        &self,
        targets: &[K],
        qsbr: Option<&QsbrDomain>,
    ) -> Result<(UnchainReport, UnchainedSources), ChainError> {
        self.unchain_targets_returning_sources_inner(targets, qsbr, true)
    }

    fn unchain_targets_returning_sources_inner(
        &self,
        targets: &[K],
        qsbr: Option<&QsbrDomain>,
        collect_sources: bool,
    ) -> Result<(UnchainReport, UnchainedSources), ChainError> {
        if targets.is_empty() {
            return Ok((empty_unchain_report(), UnchainedSources::default()));
        }
        let patch_guard = self.patch_mu.lock();
        let mut all_direct: Vec<(K, DirectChainEdge)> = Vec::new();
        let mut all_indirect: Vec<(K, IndirectChainEdge)> = Vec::new();
        let mut sources = UnchainedSources::default();
        {
            let mut g = self.graph.lock();
            for target in targets {
                if let Some(edges) = g.take_target(target) {
                    for d in edges.direct {
                        if collect_sources {
                            sources.direct_source_addrs.push(d.source_slot.as_ptr().addr());
                        }
                        all_direct.push((target.clone(), d));
                    }
                    for ind in edges.indirect {
                        if collect_sources {
                            sources.indirect_table_slots.push(ind.index);
                        }
                        all_indirect.push((target.clone(), ind));
                    }
                }
            }
        }
        if all_direct.is_empty() && all_indirect.is_empty() {
            return Ok((empty_unchain_report(), sources));
        }
        let report = self.apply_keyed_unchain_edges(patch_guard, all_direct, all_indirect, qsbr)?;
        if collect_sources {
            sources.direct_source_addrs.sort_unstable();
            sources.direct_source_addrs.dedup();
            sources.indirect_table_slots.sort_unstable();
            sources.indirect_table_slots.dedup();
        }
        Ok((report, sources))
    }

    /// Variant of [`Self::unchain_all`] consulting an explicit [`QsbrDomain`] to determine
    /// whether the single batch-wide `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` syscall can be
    /// elided.
    ///
    /// # Errors
    /// Propagates the first [`ChainError`] encountered during per-slab patching while retaining
    /// unpatched edges in `self.incoming`.
    pub fn unchain_all_with_qsbr(
        &self,
        qsbr: Option<&QsbrDomain>,
    ) -> Result<UnchainReport, ChainError> {
        let patch_guard = self.patch_mu.lock();
        let taken = self.graph.lock().take_all();
        if taken.is_empty() {
            return Ok(empty_unchain_report());
        }
        let mut all_direct: Vec<(K, DirectChainEdge)> = Vec::new();
        let mut all_indirect: Vec<(K, IndirectChainEdge)> = Vec::new();
        for (k, edges) in taken {
            for d in edges.direct {
                all_direct.push((k.clone(), d));
            }
            for ind in edges.indirect {
                all_indirect.push((k.clone(), ind));
            }
        }
        self.apply_keyed_unchain_edges(patch_guard, all_direct, all_indirect, qsbr)
    }

    fn apply_keyed_unchain_edges(
        &self,
        patch_guard: MutexGuard<'_, ()>,
        mut all_direct: Vec<(K, DirectChainEdge)>,
        all_indirect: Vec<(K, IndirectChainEdge)>,
        qsbr: Option<&QsbrDomain>,
    ) -> Result<UnchainReport, ChainError> {
        all_direct.sort_unstable_by_key(|(_, e)| (e.source_slot.slab_identity(), e.patch_offset));
        let total_direct = all_direct.len();
        let mut idx = 0_usize;
        let mut wrote_any = false;
        while idx < all_direct.len() {
            let slab_key = all_direct[idx].1.source_slot.slab_identity();
            let start = idx;
            while idx < all_direct.len()
                && all_direct[idx].1.source_slot.slab_identity() == slab_key
            {
                idx += 1;
            }
            let group = &all_direct[start..idx];
            let res = patch_slab_group_with(&group[0].1.source_slot, group.len(), |i| {
                let edge = &group[i].1;
                edge_to_raw_patch(edge, edge.fallback_rx_addr)
            });
            if let Err(err) = res {
                if wrote_any {
                    let can_skip = can_skip_sync_for_direct(
                        all_direct[..start].iter().map(|(_, e)| &e.source_slot),
                        qsbr,
                    );
                    // SAFETY: serialize any preceding slab(s) whose unchain jumps were written.
                    if let Err(sync_err) = unsafe { ffi::sync_core_if_multi_worker(None, can_skip) }
                    {
                        crate::sync::cit_warn!(
                            "cit: cross-core sync failed after partial unchain_all: {sync_err}"
                        );
                    }
                }
                {
                    let mut g = self.graph.lock();
                    for (rk, rd) in all_direct.drain(start..) {
                        g.insert_direct(rk, rd);
                    }
                    for (rk, ri) in all_indirect {
                        g.insert_indirect(rk, ri);
                    }
                }
                drop(patch_guard);
                drop(all_direct);
                return Err(err);
            }
            wrote_any = true;
        }
        let indirect_unchained = all_indirect.len();
        for (_, edge) in &all_indirect {
            edge.table.reset(edge.index, edge.fallback_rx_addr);
        }
        let can_skip =
            can_skip_sync_for_direct(all_direct.iter().map(|(_, e)| &e.source_slot), qsbr);
        let sync_res = finish_sync(total_direct > 0 || indirect_unchained > 0, can_skip);
        drop(patch_guard);
        drop(all_direct);
        drop(all_indirect);
        let sync_outcome = sync_res?;
        Ok(UnchainReport { direct_unchained: total_direct, indirect_unchained, sync_outcome })
    }
}

#[inline]
const fn empty_unchain_report() -> UnchainReport {
    UnchainReport {
        direct_unchained: 0,
        indirect_unchained: 0,
        sync_outcome: SyncCoreOutcome::FallbackFence,
    }
}

#[inline]
fn finish_sync(modified: bool, can_skip: bool) -> Result<SyncCoreOutcome, ChainError> {
    if modified {
        // SAFETY: per-slab I-cache flushes already ran inside `patch_slab_group_no_membarrier`.
        unsafe { ffi::sync_core_if_multi_worker(None, can_skip) }.map_err(ChainError::CoreSync)
    } else {
        Ok(SyncCoreOutcome::FallbackFence)
    }
}

fn patch_sorted_direct_edges(
    direct: &[DirectChainEdge],
    qsbr: Option<&QsbrDomain>,
    mut target_of: impl FnMut(&DirectChainEdge) -> usize,
) -> Result<(), (ChainError, usize)> {
    let mut idx = 0_usize;
    let mut wrote_any = false;
    while idx < direct.len() {
        let slab_key = direct[idx].source_slot.slab_identity();
        let start = idx;
        while idx < direct.len() && direct[idx].source_slot.slab_identity() == slab_key {
            idx += 1;
        }
        let group = &direct[start..idx];
        let res = patch_slab_group_with(&group[0].source_slot, group.len(), |i| {
            let edge = &group[i];
            edge_to_raw_patch(edge, target_of(edge))
        });
        if let Err(err) = res {
            if wrote_any {
                let can_skip =
                    can_skip_sync_for_direct(direct[..start].iter().map(|e| &e.source_slot), qsbr);
                // SAFETY: serialize any preceding slab(s) whose branch words were already written.
                if let Err(sync_err) = unsafe { ffi::sync_core_if_multi_worker(None, can_skip) } {
                    crate::sync::cit_warn!(
                        "cit: cross-core sync failed after partial unchain: {sync_err}"
                    );
                }
            }
            return Err((err, start));
        }
        wrote_any = true;
    }
    Ok(())
}

type UnchainOk = (UnchainReport, Vec<DirectChainEdge>, Vec<IndirectChainEdge>);
type UnchainErr = (ChainError, Vec<DirectChainEdge>, Vec<IndirectChainEdge>, Vec<DirectChainEdge>);

fn apply_unchain_edges(
    mut direct: Vec<DirectChainEdge>,
    indirect: Vec<IndirectChainEdge>,
    qsbr: Option<&QsbrDomain>,
) -> Result<UnchainOk, Box<UnchainErr>> {
    direct.sort_unstable_by_key(|e| (e.source_slot.slab_identity(), e.patch_offset));
    let total_direct = direct.len();
    if let Err((err, start)) = patch_sorted_direct_edges(&direct, qsbr, |e| e.fallback_rx_addr) {
        let remaining_direct = direct.split_off(start);
        return Err(Box::new((err, remaining_direct, indirect, direct)));
    }
    let indirect_unchained = indirect.len();
    for edge in &indirect {
        edge.table.reset(edge.index, edge.fallback_rx_addr);
    }
    let can_skip = can_skip_sync_for_direct(direct.iter().map(|e| &e.source_slot), qsbr);
    let sync_outcome = match finish_sync(total_direct > 0 || indirect_unchained > 0, can_skip) {
        Ok(outcome) => outcome,
        Err(err) => return Err(Box::new((err, Vec::new(), Vec::new(), direct))),
    };
    let report = UnchainReport { direct_unchained: total_direct, indirect_unchained, sync_outcome };
    Ok((report, direct, indirect))
}
