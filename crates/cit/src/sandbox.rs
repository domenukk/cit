//! Out-of-Heap Code Pointer Table (CPT) & W^X Verification (`cit::sandbox`).
//!
//! Enforces software forward-edge control-flow integrity (CFI) and temporal ABA safety
//! through an out-of-heap [`CodePointerTable`]. Each entry stores a native entry pointer,
//! a 4-bit [`FunctionKind`] tag, and an 8-bit monotonic generation counter.
//! [`CodePointerTable::get_code_ptr_typed`] verifies both tag and generation in $O(1)$
//! before returning a code pointer, failing closed (`None`) on any mismatch or revocation.

use core::ptr;

use rust_alloc::collections::VecDeque;
use rust_alloc::vec::Vec;
use thiserror::Error;

/// Fallible registration error returned by [`CodePointerTable::try_register_code_typed`] and
/// [`CodePointerTable64::try_register_code_typed`](crate::CodePointerTable64::try_register_code_typed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CptError {
    /// Attempted to register a pointer tagged with [`FunctionKind::Invalid`].
    #[error("cannot register code pointer handle with FunctionKind::Invalid")]
    InvalidKind,
    /// Table already holds `capacity` simultaneously live handles.
    #[error("CodePointerTable capacity exhausted ({capacity} live handles)")]
    CapacityExhausted {
        /// Configured maximum simultaneously live handles.
        capacity: usize,
    },
    /// Backing index space exceeded the handle's bit-field width (e.g. 20 bits on 32-bit handles).
    #[error("CodePointerTable index bit-width overflow")]
    IndexOverflow,
}

/// Scans the current process's virtual memory mappings and returns every mapping line
/// that is simultaneously writable and executable (a `W^X` violation, including both
/// `rwx` and `-wx` entries).
///
/// On Linux and Android this reads `/proc/self/maps`. On FreeBSD and macOS (where
/// `/proc/self/maps` is absent and `MAP_JIT` enforces per-thread W^X in hardware),
/// this returns `Ok(Vec::new())`.
///
/// # Errors
/// On Linux and Android, returns the [`std::io::Error`] if `/proc/self/maps` cannot be
/// read so callers fail closed rather than mistaking an unreadable file for compliance.
#[cfg(feature = "std")]
pub fn find_rwx_mappings() -> std::io::Result<Vec<rust_alloc::string::String>> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let maps = std::fs::read_to_string("/proc/self/maps")?;
        Ok(maps
            .lines()
            .filter(|line| {
                // Format: "addr-addr perms offset dev inode pathname"; catch both rwx* and -wx*.
                line.split_whitespace()
                    .nth(1)
                    .is_some_and(|perms| perms.contains('w') && perms.contains('x'))
            })
            .map(rust_alloc::string::ToString::to_string)
            .collect())
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        Ok(Vec::new())
    }
}

/// Calling-convention / role tag stored with every [`CodePointerTable`] entry.
///
/// At resolution time, [`CodePointerTable::get_code_ptr_typed`] verifies the entry's 4-bit tag
/// matches the caller's expected [`FunctionKind`], returning `None` on mismatch. Standard JIT
/// roles occupy `0..=6`, language frontends can define up to `8` custom disjoint CFI equivalence
/// classes via [`FunctionKind::user`] (`User0..=User7`), and `15` is reserved for
/// [`FunctionKind::Invalid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FunctionKind {
    /// A top-level JIT-compiled script or function entry point.
    JitEntry = 0,
    /// A runtime helper or bail/deopt trampoline.
    RuntimeHelper = 1,
    /// An inline-cache (IC) handler or shape-specialized accessor.
    IcHandler = 2,
    /// A tier-specialized compiled function variant (e.g. baseline or optimizing tier target).
    TierVariant = 3,
    /// An on-stack-replacement (OSR) loop-header entry point.
    OsrEntry = 4,
    /// A lexical closure, coroutine, or generator body entry point.
    ClosureEntry = 5,
    /// A host FFI callback or marshaling trampoline.
    HostTrampoline = 6,
    /// Frontend-defined custom CFI equivalence class `0` (see [`FunctionKind::user`]).
    User0 = 7,
    /// Frontend-defined custom CFI equivalence class `1` (see [`FunctionKind::user`]).
    User1 = 8,
    /// Frontend-defined custom CFI equivalence class `2` (see [`FunctionKind::user`]).
    User2 = 9,
    /// Frontend-defined custom CFI equivalence class `3` (see [`FunctionKind::user`]).
    User3 = 10,
    /// Frontend-defined custom CFI equivalence class `4` (see [`FunctionKind::user`]).
    User4 = 11,
    /// Frontend-defined custom CFI equivalence class `5` (see [`FunctionKind::user`]).
    User5 = 12,
    /// Frontend-defined custom CFI equivalence class `6` (see [`FunctionKind::user`]).
    User6 = 13,
    /// Frontend-defined custom CFI equivalence class `7` (see [`FunctionKind::user`]).
    User7 = 14,
    /// Invalid or revoked tag sentinel (fits in `KIND_BITS` `0..=15` so handle encoding
    /// never bleeds into generation or index bits, and fails closed on lookup).
    Invalid = 15,
}

/// Number of bits used for the kind tag in a [`CodePointerHandle`].
const KIND_BITS: u32 = 4;
/// Number of bits used for the ABA-prevention generation counter in a [`CodePointerHandle`].
const GEN_BITS: u32 = 8;
/// Bit shift of the table index inside [`CodePointerHandle`].
const INDEX_SHIFT: u32 = KIND_BITS + GEN_BITS;
/// Mask for extracting the kind tag from a handle's raw u32.
const KIND_MASK: u32 = (1 << KIND_BITS) - 1;
/// Mask for extracting the generation tag after shifting by `KIND_BITS`.
const GEN_MASK: u32 = (1 << GEN_BITS) - 1;
/// Maximum table index representable after reserving `KIND_BITS + GEN_BITS`.
const MAX_INDEX: u32 = u32::MAX >> INDEX_SHIFT;

/// Opaque 32-bit handle pointing to a registered code pointer in the CPT.
///
/// ## Layout (M5 type-tagged + ABA generation-counted handles)
///
/// ```text
/// [31 .. 12]  [11 .. 4]    [3 .. 0]
/// table index generation  function kind
/// ```
///
/// The lower `KIND_BITS` encode [`FunctionKind`], the middle `GEN_BITS` encode a
/// monotonic per-slot generation counter (retiring the slot before wrap so revoked
/// handles never alias recycled slots of the same kind), and the upper bits encode
/// the table index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CodePointerHandle(pub u32);

impl CodePointerHandle {
    /// Construct a handle from a table index, generation `0`, and a function kind.
    #[cfg(test)]
    #[must_use]
    fn new(index: u32, kind: FunctionKind) -> Self {
        Self::with_gen(index, 0, kind)
    }

    /// Construct a handle from a table index, generation counter, and function kind.
    #[inline]
    #[must_use]
    const fn with_gen(index: u32, generation: u8, kind: FunctionKind) -> Self {
        assert!(index <= MAX_INDEX, "CPT index overflow");
        Self(
            (index << INDEX_SHIFT)
                | ((generation as u32 & GEN_MASK) << KIND_BITS)
                | ((kind as u32) & KIND_MASK),
        )
    }

    /// Return the raw 32-bit encoded handle value.
    #[inline]
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self.0
    }

    /// Extract the table index.
    #[inline]
    #[must_use]
    pub(crate) const fn index(self) -> u32 {
        self.0 >> INDEX_SHIFT
    }

    /// Extract the 8-bit ABA-prevention generation counter.
    #[inline]
    #[must_use]
    pub const fn generation(self) -> u8 {
        ((self.0 >> KIND_BITS) & GEN_MASK) as u8
    }

    /// Extract the function kind tag.
    #[inline]
    #[must_use]
    pub const fn kind(self) -> FunctionKind {
        FunctionKind::from_raw(self.0 & KIND_MASK)
    }
}

/// Mask covering the packed `[11..4]` generation + `[3..0]` kind fields.
const TAG_AND_GEN_MASK: u32 = (1 << INDEX_SHIFT) - 1;
/// Sentinel stored in `CptEntry::packed_tag_gen` for unallocated, reserved (`0`), or revoked
/// entries; lies strictly outside `0..=TAG_AND_GEN_MASK` so handle lookups reject in one compare.
const INVALID_PACKED_TAG_GEN: u32 = u32::MAX;

#[inline]
const fn pack_tag_and_gen(generation: u8, kind: FunctionKind) -> u32 {
    ((generation as u32) << KIND_BITS) | ((kind as u32) & KIND_MASK)
}

impl FunctionKind {
    /// Maximum custom slot index accepted by [`FunctionKind::user`] (`7`, yielding `8` slots).
    pub const MAX_USER_SLOT: u8 = 7;

    /// Returns the frontend-defined custom CFI tag for `slot` in `0..=7`, or `None` if `slot > 7`.
    ///
    /// Useful for partitioning indirect call tables by calling convention, arity, or language
    /// construct (for example Wasm `funcref` type classes or VM builtin stubs).
    #[inline]
    #[must_use]
    pub const fn user(slot: u8) -> Option<Self> {
        match slot {
            0 => Some(Self::User0),
            1 => Some(Self::User1),
            2 => Some(Self::User2),
            3 => Some(Self::User3),
            4 => Some(Self::User4),
            5 => Some(Self::User5),
            6 => Some(Self::User6),
            7 => Some(Self::User7),
            _ => None,
        }
    }

    /// Returns `true` if this tag can be registered in a [`CodePointerTable`] (i.e. not
    /// [`FunctionKind::Invalid`]).
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        !matches!(self, Self::Invalid)
    }

    /// Decode a raw 4-bit tag into a [`FunctionKind`]; unknown values map to
    /// [`FunctionKind::Invalid`] (fail-closed).
    #[inline]
    #[must_use]
    pub(crate) const fn from_raw_u32(raw: u32) -> Self {
        Self::from_raw(raw)
    }

    /// Decode a raw 4-bit tag into a [`FunctionKind`]; unknown values map to
    /// [`FunctionKind::Invalid`] (fail-closed).
    #[inline]
    #[must_use]
    const fn from_raw(raw: u32) -> Self {
        match raw {
            0 => Self::JitEntry,
            1 => Self::RuntimeHelper,
            2 => Self::IcHandler,
            3 => Self::TierVariant,
            4 => Self::OsrEntry,
            5 => Self::ClosureEntry,
            6 => Self::HostTrampoline,
            7 => Self::User0,
            8 => Self::User1,
            9 => Self::User2,
            10 => Self::User3,
            11 => Self::User4,
            12 => Self::User5,
            13 => Self::User6,
            14 => Self::User7,
            _ => Self::Invalid,
        }
    }
}

/// A CPT entry: a code pointer paired with its pre-packed `[11..4] gen | [3..0] kind` tag
/// (`INVALID_PACKED_TAG_GEN` when inactive) and monotonic 8-bit ABA generation counter.
#[derive(Debug)]
struct CptEntry {
    ptr: *const u8,
    packed_tag_gen: u32,
    generation: u8,
}

/// Out-of-heap Code Pointer Table (CPT) with 4-bit [`FunctionKind`] forward-edge CFI tags
/// and 8-bit ABA-immune generation counters.
#[derive(Debug)]
pub struct CodePointerTable {
    table: Vec<CptEntry>,
    free_indices: VecDeque<u32>,
    retired_count: usize,
    max_capacity: usize,
}

// SAFETY: `CodePointerTable` stores immutable code entry addresses and performs no unsynchronized
// interior mutation (`&mut self` is required for registration and revocation).
unsafe impl Send for CodePointerTable {}
// SAFETY: Shared `&CodePointerTable` lookups only read immutable entry fields and return `*const u8`.
unsafe impl Sync for CodePointerTable {}

impl CodePointerTable {
    /// Create a new [`CodePointerTable`] allowing up to `capacity` simultaneously live handles.
    ///
    /// Index `0` is permanently reserved as a null/invalid sentinel handle.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        const INITIAL_CPT_PREALLOC_CAP: usize = 16;
        let mut table =
            Vec::with_capacity(capacity.saturating_add(1).min(INITIAL_CPT_PREALLOC_CAP));
        table.push(CptEntry {
            ptr: ptr::null(),
            packed_tag_gen: INVALID_PACKED_TAG_GEN,
            generation: 0,
        });
        Self { table, free_indices: VecDeque::new(), retired_count: 0, max_capacity: capacity }
    }

    /// Fallibly registers `code_ptr` with [`FunctionKind::JitEntry`] without panicking.
    ///
    /// # Errors
    /// Returns [`CptError::CapacityExhausted`] or [`CptError::IndexOverflow`].
    pub fn try_register_code(
        &mut self,
        code_ptr: *const u8,
    ) -> Result<CodePointerHandle, CptError> {
        self.try_register_code_typed(code_ptr, FunctionKind::JitEntry)
    }

    /// Fallibly registers a finalized native code pointer with an explicit [`FunctionKind`] tag
    /// using FIFO slot recycling (`VecDeque::pop_front`) to distribute 8-bit generation wear
    /// evenly across free slots (`RT-05`).
    ///
    /// # Errors
    /// Returns [`CptError::InvalidKind`], [`CptError::CapacityExhausted`], or
    /// [`CptError::IndexOverflow`].
    pub fn try_register_code_typed(
        &mut self,
        code_ptr: *const u8,
        kind: FunctionKind,
    ) -> Result<CodePointerHandle, CptError> {
        if !kind.is_valid() {
            return Err(CptError::InvalidKind);
        }
        if self.len() >= self.max_capacity {
            return Err(CptError::CapacityExhausted { capacity: self.max_capacity });
        }
        if let Some(reused_idx) = self.free_indices.pop_front() {
            let entry = &mut self.table[reused_idx as usize];
            entry.ptr = code_ptr;
            entry.packed_tag_gen = pack_tag_and_gen(entry.generation, kind);
            return Ok(CodePointerHandle::with_gen(reused_idx, entry.generation, kind));
        }
        let raw_index = u32::try_from(self.table.len()).map_err(|_| CptError::IndexOverflow)?;
        if raw_index > MAX_INDEX {
            return Err(CptError::IndexOverflow);
        }
        self.table.push(CptEntry {
            ptr: code_ptr,
            packed_tag_gen: pack_tag_and_gen(0, kind),
            generation: 0,
        });
        Ok(CodePointerHandle::with_gen(raw_index, 0, kind))
    }

    /// Revokes an active CPT handle so future lookups fail closed (`None`) and its
    /// table slot is bumped to the next generation before FIFO recycling (retiring the
    /// index permanently if its 8-bit generation reaches `u8::MAX` so stale handles
    /// can never alias a future registration of the same [`FunctionKind`]).
    pub fn revoke_handle(&mut self, handle: CodePointerHandle) -> bool {
        if handle.kind() == FunctionKind::Invalid {
            return false;
        }
        let idx = handle.index() as usize;
        let tag_gen = handle.0 & TAG_AND_GEN_MASK;
        if let Some(entry) = self.table.get_mut(idx) {
            if entry.packed_tag_gen == tag_gen {
                entry.ptr = ptr::null();
                entry.packed_tag_gen = INVALID_PACKED_TAG_GEN;
                if let Some(next_gen) = entry.generation.checked_add(1) {
                    entry.generation = next_gen;
                    self.free_indices.push_back(idx as u32);
                } else {
                    self.retired_count += 1;
                }
                return true;
            }
        }
        false
    }

    /// Returns the number of slots permanently retired after exhausting generation `u8::MAX`.
    #[inline]
    #[must_use]
    pub const fn retired_count(&self) -> usize {
        self.retired_count
    }

    /// Returns the total backing table length (including reserved sentinel slot `0`).
    #[inline]
    #[must_use]
    pub fn table_len(&self) -> usize {
        self.table.len()
    }

    /// Resolves a CPT handle to its native executable function pointer via $O(1)$ direct
    /// indexing, enforcing the slot's ABA generation tag and rejecting [`FunctionKind::Invalid`].
    /// Prefer [`get_code_ptr_typed`](Self::get_code_ptr_typed) for type-checked CFI resolution.
    #[inline]
    #[must_use]
    pub fn get_code_ptr(&self, handle: CodePointerHandle) -> Option<*const u8> {
        let tag_gen = handle.0 & TAG_AND_GEN_MASK;
        let entry = self.table.get(handle.index() as usize)?;
        if entry.packed_tag_gen == tag_gen {
            Some(entry.ptr)
        } else {
            None
        }
    }

    /// Type-checked forward-edge CFI resolution: verifies in a single masked comparison that
    /// `handle`'s kind, the stored [`FunctionKind`], and the 8-bit ABA generation all match
    /// `expected_kind` (rejecting [`FunctionKind::Invalid`] and index `0`).
    #[inline]
    #[must_use]
    pub fn get_code_ptr_typed(
        &self,
        handle: CodePointerHandle,
        expected_kind: FunctionKind,
    ) -> Option<*const u8> {
        if expected_kind == FunctionKind::Invalid {
            return None;
        }
        let tag_gen = handle.0 & TAG_AND_GEN_MASK;
        if (tag_gen & KIND_MASK) != (expected_kind as u32) {
            return None;
        }
        let entry = self.table.get(handle.index() as usize)?;
        if entry.packed_tag_gen == tag_gen {
            Some(entry.ptr)
        } else {
            None
        }
    }

    /// Returns the number of currently live registered handles (excluding reserved slot `0`,
    /// revoked/recyclable slots, and generation-exhausted retired slots).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.table
            .len()
            .saturating_sub(1)
            .saturating_sub(self.free_indices.len())
            .saturating_sub(self.retired_count)
    }

    /// Returns `true` if no active handles are currently registered.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the configured maximum number of simultaneously live handles.
    #[inline]
    #[must_use]
    pub const fn max_capacity(&self) -> usize {
        self.max_capacity
    }

    /// Returns `true` if another code pointer can be registered without exceeding
    /// [`Self::max_capacity`] or exhausting the 20-bit tagged-handle index space.
    #[inline]
    #[must_use]
    pub fn can_register(&self) -> bool {
        self.can_register_within(usize::MAX)
    }

    /// Returns `true` if `count` code pointers can be registered without exceeding
    /// `max_capacity`, `max_table_entries`, or the 20-bit tagged-handle index space.
    #[must_use]
    pub fn can_register_n_within(&self, count: usize, max_table_entries: usize) -> bool {
        if count == 0 {
            return true;
        }
        let Some(after_live) = self.len().checked_add(count) else {
            return false;
        };
        if after_live > self.max_capacity {
            return false;
        }
        let needed_new_entries = count.saturating_sub(self.free_indices.len());
        if needed_new_entries == 0 {
            return true;
        }
        let Some(next_table_len) = self.table.len().checked_add(needed_new_entries) else {
            return false;
        };
        next_table_len <= max_table_entries
            && u32::try_from(next_table_len - 1).is_ok_and(|max_idx| max_idx <= MAX_INDEX)
    }

    /// Returns `true` if another code pointer can be registered without exceeding
    /// `max_capacity`, `max_table_entries`, or the 20-bit tagged-handle index space.
    #[must_use]
    pub fn can_register_within(&self, max_table_entries: usize) -> bool {
        self.can_register_n_within(1, max_table_entries)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr::without_provenance;

    #[test]
    fn test_cpt_registration_and_lookup() {
        let mut cpt = CodePointerTable::new(16);
        assert!(cpt.is_empty());
        assert_eq!(cpt.len(), 0);

        let dummy_ptr = without_provenance::<u8>(0x1234_5678);

        let handle = cpt.try_register_code(dummy_ptr).expect("register dummy");
        let resolved = cpt.get_code_ptr(handle);

        assert_eq!(resolved, Some(dummy_ptr));
        assert!(!cpt.is_empty());
        assert_eq!(cpt.len(), 1);
    }

    #[test]
    fn typed_handle_roundtrips_kind() {
        let mut cpt = CodePointerTable::new(16);
        let ptr = without_provenance::<u8>(0xCAFE_0000);

        let h_entry = cpt.try_register_code_typed(ptr, FunctionKind::JitEntry).expect("entry");
        let h_helper =
            cpt.try_register_code_typed(ptr, FunctionKind::RuntimeHelper).expect("helper");
        let h_ic = cpt.try_register_code_typed(ptr, FunctionKind::IcHandler).expect("ic");
        let h_tier = cpt.try_register_code_typed(ptr, FunctionKind::TierVariant).expect("tier");

        assert_eq!(h_entry.kind(), FunctionKind::JitEntry);
        assert_eq!(h_helper.kind(), FunctionKind::RuntimeHelper);
        assert_eq!(h_ic.kind(), FunctionKind::IcHandler);
        assert_eq!(h_tier.kind(), FunctionKind::TierVariant);
    }

    #[test]
    fn typed_resolution_matches_correct_kind() {
        let mut cpt = CodePointerTable::new(16);
        let ptr = without_provenance::<u8>(0xDEAD_BEEF);

        let handle = cpt.try_register_code_typed(ptr, FunctionKind::JitEntry).expect("register");
        assert_eq!(
            cpt.get_code_ptr_typed(handle, FunctionKind::JitEntry),
            Some(ptr),
            "correct kind must resolve"
        );
    }

    #[test]
    fn typed_resolution_rejects_wrong_kind() {
        let mut cpt = CodePointerTable::new(16);
        let ptr = without_provenance::<u8>(0xDEAD_BEEF);

        let handle = cpt.try_register_code_typed(ptr, FunctionKind::JitEntry).expect("register");
        assert_eq!(
            cpt.get_code_ptr_typed(handle, FunctionKind::RuntimeHelper),
            None,
            "wrong kind must fail closed (return None)"
        );
        assert_eq!(
            cpt.get_code_ptr_typed(handle, FunctionKind::IcHandler),
            None,
            "wrong kind must fail closed (return None)"
        );
    }

    #[test]
    fn untagged_api_defaults_to_jit_entry() {
        let mut cpt = CodePointerTable::new(16);
        let ptr = without_provenance::<u8>(0xBEEF_CAFE);
        let handle = cpt.try_register_code(ptr).expect("register");
        assert_eq!(handle.kind(), FunctionKind::JitEntry);
        assert_eq!(cpt.get_code_ptr_typed(handle, FunctionKind::JitEntry), Some(ptr));
    }

    #[test]
    fn forged_handle_with_wrong_index_returns_none() {
        let mut cpt = CodePointerTable::new(16);
        let ptr = without_provenance::<u8>(0x1111_2222);
        let _handle = cpt.try_register_code(ptr).expect("register");
        // Forge a handle with a valid kind but an out-of-bounds index.
        let forged = CodePointerHandle::new(999, FunctionKind::JitEntry);
        assert_eq!(cpt.get_code_ptr(forged), None);
        assert_eq!(cpt.get_code_ptr_typed(forged, FunctionKind::JitEntry), None);
    }

    #[test]
    fn forged_handle_with_tampered_kind_bits_returns_none() {
        let mut cpt = CodePointerTable::new(16);
        let ptr = without_provenance::<u8>(0x3333_4444);
        let handle = cpt.try_register_code_typed(ptr, FunctionKind::JitEntry).expect("register");
        // Tamper with the kind bits in the raw u32 (forge the tag).
        let tampered = CodePointerHandle(handle.0 | 0x2); // IcHandler bits
        assert_eq!(
            cpt.get_code_ptr_typed(tampered, FunctionKind::JitEntry),
            None,
            "tampered kind bits must fail closed"
        );
    }

    #[test]
    fn invalid_kind_does_not_corrupt_index_and_fails_closed() {
        let mut cpt = CodePointerTable::new(16);
        let ptr = without_provenance::<u8>(0x5555_6666);
        let _valid = cpt.try_register_code_typed(ptr, FunctionKind::JitEntry).expect("register");

        let invalid_handle = CodePointerHandle::new(1, FunctionKind::Invalid);
        assert_eq!(
            invalid_handle.index(),
            1,
            "FunctionKind::Invalid must not bleed into handle index bits"
        );
        assert_eq!(invalid_handle.kind(), FunctionKind::Invalid);
        assert_eq!(
            cpt.get_code_ptr(invalid_handle),
            None,
            "get_code_ptr must reject Invalid handle"
        );
        assert_eq!(
            cpt.get_code_ptr_typed(invalid_handle, FunctionKind::Invalid),
            None,
            "get_code_ptr_typed must reject Invalid expected_kind"
        );
    }

    #[test]
    fn revoked_handle_fails_closed_and_reuses_index_within_capacity() {
        let mut cpt = CodePointerTable::new(2);
        let p1 = without_provenance::<u8>(0x1000_0000);
        let p2 = without_provenance::<u8>(0x2000_0000);
        let p3 = without_provenance::<u8>(0x3000_0000);

        let h1 = cpt.try_register_code_typed(p1, FunctionKind::JitEntry).expect("h1");
        let h2 = cpt.try_register_code_typed(p2, FunctionKind::JitEntry).expect("h2");
        assert_eq!(cpt.len(), 2);

        assert!(cpt.revoke_handle(h1));
        assert!(!cpt.revoke_handle(h1), "double revoke must return false");
        assert_eq!(cpt.len(), 1);
        assert_eq!(cpt.get_code_ptr(h1), None);
        assert_eq!(cpt.get_code_ptr_typed(h1, FunctionKind::JitEntry), None);
        assert_eq!(cpt.get_code_ptr_typed(h2, FunctionKind::JitEntry), Some(p2));

        let h3 = cpt.try_register_code_typed(p3, FunctionKind::JitEntry).expect("h3");
        assert_eq!(h3.index(), h1.index(), "slot index must be recycled");
        assert_ne!(h3, h1, "recycled slot of identical FunctionKind must carry new generation");
        assert_eq!(cpt.len(), 2);
        assert_eq!(cpt.get_code_ptr_typed(h3, FunctionKind::JitEntry), Some(p3));
        assert_eq!(
            cpt.get_code_ptr(h1),
            None,
            "stale handle must fail closed on untyped lookup even when same FunctionKind is reused"
        );
        assert_eq!(
            cpt.get_code_ptr_typed(h1, FunctionKind::JitEntry),
            None,
            "stale handle with identical FunctionKind must fail closed (ABA generation check)"
        );
        assert!(!cpt.revoke_handle(h1), "stale handle must not be able to revoke live h3");

        // Exhaust all 255 remaining generations on slot 1 and verify retirement without wraparound.
        let mut cur_h = h3;
        for step in 1u16..=260 {
            assert!(cpt.revoke_handle(cur_h));
            let next_p = without_provenance::<u8>(0x4000_0000usize + usize::from(step));
            cur_h = cpt.try_register_code_typed(next_p, FunctionKind::JitEntry).expect("cur_h");
            assert_eq!(
                cpt.get_code_ptr_typed(h1, FunctionKind::JitEntry),
                None,
                "generation wraparound must never revive gen-0 h1 (step {step})"
            );
        }
    }

    #[test]
    fn can_register_n_within_accounts_for_partial_free_list_and_table_bounds() {
        let mut cpt = CodePointerTable::new(4);
        let p = without_provenance::<u8>(0x7000_0000);
        let h1 = cpt.try_register_code(p).expect("h1");
        let _h2 = cpt.try_register_code(p).expect("h2");
        assert!(cpt.revoke_handle(h1), "must place 1 slot onto free_indices");
        // Live = 1, free_indices = 1, table.len() = 3 (slot 0 + 2 allocated).
        assert!(cpt.can_register_n_within(3, 5));
        assert!(
            !cpt.can_register_n_within(4, 10),
            "1 live + 4 new = 5 > max_capacity(4) must fail even with non-empty free_indices"
        );
        assert!(
            !cpt.can_register_n_within(3, 4),
            "3 new minus 1 recycled = 2 new table rows -> table.len() 3+2=5 > max_table_entries(4)"
        );
    }

    #[test]
    fn can_register_tracks_capacity_revocation_and_generation_retirement() {
        let zero = CodePointerTable::new(0);
        assert_eq!(zero.max_capacity(), 0);
        assert!(!zero.can_register());

        let mut cpt = CodePointerTable::new(1);
        assert_eq!(cpt.max_capacity(), 1);
        assert!(cpt.can_register());
        let p = without_provenance::<u8>(0x8000_0000);
        let mut h = cpt.try_register_code_typed(p, FunctionKind::JitEntry).expect("h");
        assert!(!cpt.can_register(), "full table must report can_register() == false");

        // Cycle through > 255 generations so index 1 retires and a fresh table row is required.
        for step in 0u16..260 {
            assert!(cpt.revoke_handle(h));
            assert!(cpt.can_register(), "revoked slot must restore capacity (step {step})");
            let next_p = without_provenance::<u8>(0x8000_1000usize + usize::from(step));
            h = cpt.try_register_code_typed(next_p, FunctionKind::JitEntry).expect("h next");
            assert!(!cpt.can_register());
        }
    }
}
