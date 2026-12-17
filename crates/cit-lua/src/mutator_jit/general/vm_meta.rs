//! VM-level metadata, host userdata storage, GC shadow-stack frames, to-be-closed stacks,
//! and `file:line` call-frame trace structures for [`super::GeneralHostArena`].

use core::any::Any;
use std::sync::{Arc, Weak};

use parking_lot::Mutex;

use super::runtime_builtins::GeneralBuiltin;
use super::{make_tagged, GeneralHostArena, DYN_NIL, KIND_USERDATA};

/// Type-erased heap payload stored inside a live Lua userdata slot.
pub type UserDataCell = Arc<Mutex<Box<dyn Any + Send + 'static>>>;
/// Non-owning handle stored inside [`crate::lua::LuaUserData`] so holding a handle never blocks GC.
pub type WeakUserDataCell = Weak<Mutex<Box<dyn Any + Send + 'static>>>;

/// Frame tag identifying the currently executing top-level interpreted chunk.
///
/// Uses a sentinel bit strictly disjoint from both `frame_trace` flags (`0xF000_0000`) and
/// all `KIND_CLOSURE` subtype bits (`0xFC00_0000`), and well above `DEFAULT_VM_MAX_ARENA_ITEMS`.
pub const FRAME_TAG_MAIN_CHUNK: u32 = 0x0200_0000;
/// High bit in a `frame_trace` low 32-bit word indicating a C/builtin frame (`GeneralBuiltin`).
pub const FRAME_TAG_BUILTIN_BIT: u32 = 0x8000_0000;
/// High two bits in a `frame_trace` low 32-bit word indicating a host Rust callback frame.
pub const FRAME_TAG_HOST_BIT: u32 = 0xC000_0000;
/// Tag bit marking a Lua frame invoked directly as a `__close` metamethod.
pub const FRAME_TAG_MM_CLOSE_BIT: u32 = 0x2000_0000;
/// Tag bit marking a Lua frame entered via a proper tail call (`GeneralStmt::TailCall`).
pub const FRAME_TAG_TAIL_BIT: u32 = 0x1000_0000;
/// Mask of non-builtin/non-host flag bits stored in a Lua `frame_trace` tag.
pub const FRAME_TAG_LUA_FLAGS_MASK: u32 = FRAME_TAG_MM_CLOSE_BIT | FRAME_TAG_TAIL_BIT;
/// Pre-allocated depth of `GeneralHostArena::frame_trace` (`MAX_LUA_CALL_DEPTH + 32`).
pub const FRAME_TRACE_CAPACITY: usize = super::MAX_LUA_CALL_DEPTH + 32;

/// Number of primitive per-type metatable slots (`nil`, `boolean`, `number`, `function`, `thread`, `lightuserdata`).
pub const TYPE_METATABLE_SLOTS: usize = 6;

/// Garbage collector operating mode reported by `collectgarbage("incremental" | "generational")`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GcMode {
    #[default]
    Incremental,
    Generational,
}

impl GcMode {
    /// Canonical Lua 5.4 mode name string.
    #[inline]
    #[must_use]
    pub const fn as_bytes(self) -> &'static [u8] {
        match self {
            Self::Incremental => b"incremental",
            Self::Generational => b"generational",
        }
    }
}

/// Consolidated GC control, warning flag, and pacing parameters owned by [`GeneralHostArena`].
#[derive(Debug, Clone)]
pub struct VmGcState {
    pub running: bool,
    pub mode: GcMode,
    pub in_finalizer: bool,
    pub needs_compact: bool,
    pub warnings_enabled: bool,
    pub compat_lt_le: bool,
    pub string_metatable_explicit: bool,
    pub pause: i64,
    pub stepmul: i64,
    pub stepsize: i64,
    pub step_accum_kb: usize,
    pub next_auto_gc_items: usize,
    pub next_auto_gc_kb: usize,
    pub next_call_is_close_mm: bool,
    pub pending_mm_name: Option<&'static str>,
    pub rng_state: [u64; 4],
    pub rng_seeded: bool,
    pub hook_fn: u64,
    pub hook_mask: u8,
    pub hook_count: i64,
    pub in_hook: bool,
    pub next_call_is_hook: bool,
    pub next_call_is_for_iter: bool,
    pub hook_ftransfer: u32,
    pub hook_ntransfer: u32,
    pub hook_transfer_vals: Vec<u64>,
    pub c_temp_args: Vec<u64>,
    /// Previous GC values overwritten in parent/suspended `GcShadowFrame` slots by `debug.setlocal`,
    /// tagged by the target frame pointer address so in-flight caller registers stay rooted until
    /// that frame returns.
    pub setlocal_pinned_old: Vec<(usize, u64)>,
    /// Prototype IDs whose live call-frame closure was materialized to Lua via `debug.getinfo(..., "f")`
    /// (preventing eager one-shot slot reclamation while an escaped closure reference may survive).
    pub escaped_frame_protos: rustc_hash::FxHashSet<u32>,
}

impl Default for VmGcState {
    fn default() -> Self {
        Self {
            running: true,
            mode: GcMode::Incremental,
            in_finalizer: false,
            needs_compact: false,
            warnings_enabled: false,
            compat_lt_le: true,
            string_metatable_explicit: false,
            pause: 200,
            stepmul: 100,
            stepsize: 13,
            step_accum_kb: 0,
            next_auto_gc_items: 8_192,
            next_auto_gc_kb: 512,
            next_call_is_close_mm: false,
            pending_mm_name: None,
            rng_state: [0; 4],
            rng_seeded: false,
            hook_fn: DYN_NIL,
            hook_mask: 0,
            hook_count: 0,
            in_hook: false,
            next_call_is_hook: false,
            next_call_is_for_iter: false,
            hook_ftransfer: 0,
            hook_ntransfer: 0,
            hook_transfer_vals: Vec::new(),
            c_temp_args: Vec::new(),
            setlocal_pinned_old: Vec::new(),
            escaped_frame_protos: rustc_hash::FxHashSet::default(),
        }
    }
}

/// Active stack-allocated GC root frame linked through `JitMutatorContext::gc_frame_head`.
///
/// Both Cranelift JIT frames (via stack slots) and `interp.rs` frames push a `GcShadowFrame`
/// on entry and pop it on return/abort so mid-execution `collectgarbage()` sees every live local.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GcShadowFrame {
    pub prev: *const Self,
    pub count: usize,
    pub slots_ptr: *mut u64,
    /// Owning global `proto_id` (`FRAME_TAG_MAIN_CHUNK` for main chunk, `u32::MAX` if untagged).
    pub proto_id: u32,
    /// Flags: bit 0 = mutated by `debug.setlocal`, bit 1 = dense `0..num_vars` (`InterpFrame`).
    pub flags: u32,
}

/// `GcShadowFrame::flags` bit set when `debug.setlocal` overwrote a local slot in `slots_ptr`.
pub const GC_SHADOW_FLAG_MUTATED: u32 = 1 << 0;
/// `GcShadowFrame::flags` bit set when `slots_ptr` indexes `0..num_vars` directly (`interp.rs`).
pub const GC_SHADOW_FLAG_DENSE: u32 = 1 << 1;

impl GcShadowFrame {
    pub const PREV_OFFSET: i32 = core::mem::offset_of!(Self, prev) as i32;
    pub const COUNT_OFFSET: i32 = core::mem::offset_of!(Self, count) as i32;
    pub const SLOTS_PTR_OFFSET: i32 = core::mem::offset_of!(Self, slots_ptr) as i32;
    pub const PROTO_ID_OFFSET: i32 = core::mem::offset_of!(Self, proto_id) as i32;
    pub const FLAGS_OFFSET: i32 = core::mem::offset_of!(Self, flags) as i32;
    pub const HEADER_BYTES: u32 = core::mem::size_of::<Self>() as u32;
}

/// Per-frame call-site metadata parallel to `GeneralHostArena::frame_trace` (for `debug.getinfo`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameCallMeta {
    pub func_val: u64,
    pub call_diag: u32,
    pub mm_name: Option<&'static str>,
    pub is_tail: bool,
    pub is_hook: bool,
    pub is_for_iter: bool,
    pub vararg_idx: u32,
    pub stmt_line_hint: u32,
}

/// Live or recycled full userdata slot stored in `GeneralHostArena::userdata`.
pub struct JitUserData {
    pub data: Option<UserDataCell>,
    pub metatable: Option<u32>,
    pub user_value: u64,
    pub generation: u32,
    pub finalizable: bool,
    pub alive: bool,
}

impl core::fmt::Debug for JitUserData {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JitUserData")
            .field("alive", &self.alive)
            .field("generation", &self.generation)
            .field("metatable", &self.metatable)
            .field("finalizable", &self.finalizable)
            .finish()
    }
}

/// Open to-be-closed variable entry tracked on `GeneralHostArena::tbc_stack`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TbcEntry {
    pub val: u64,
}

/// Saved multi-return values preserved across `<close>` metamethod execution on `return`.
#[derive(Debug, Clone, Default)]
pub struct SavedRetFrame {
    pub dirty: u8,
    pub first: u64,
    pub extra: Vec<u64>,
}

/// Debug source metadata for a compiled Lua prototype or chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtoDebugInfo {
    pub source: String,
    pub short_src: String,
    pub name: Option<String>,
    pub linedefined: u32,
    pub lastlinedefined: u32,
    pub is_main: bool,
    pub is_stripped: bool,
    pub upval_names: Vec<String>,
    pub func_ir: Option<std::sync::Arc<super::GeneralFuncIr>>,
}

impl Default for ProtoDebugInfo {
    fn default() -> Self {
        Self {
            source: String::from("=[chunk]"),
            short_src: String::from("[chunk]"),
            name: None,
            linedefined: 0,
            lastlinedefined: 0,
            is_main: false,
            is_stripped: false,
            upval_names: Vec::new(),
            func_ir: None,
        }
    }
}

impl ProtoDebugInfo {
    /// Construct chunk-level debug metadata from a Lua chunk name (e.g. `"=custom"`, `"@a.lua"`,
    /// or raw Lua source string).
    #[must_use]
    pub fn for_chunk(source: &str) -> Self {
        Self {
            source: source.to_string(),
            short_src: lua_short_src(source),
            name: None,
            linedefined: 0,
            lastlinedefined: 0,
            is_main: true,
            is_stripped: false,
            upval_names: Vec::new(),
            func_ir: None,
        }
    }

    /// Construct function-level debug metadata inheriting its enclosing chunk's `source`.
    #[must_use]
    pub fn for_func(source: &str, name: Option<String>, linedefined: u32) -> Self {
        Self {
            source: source.to_string(),
            short_src: lua_short_src(source),
            name,
            linedefined,
            lastlinedefined: linedefined,
            is_main: false,
            is_stripped: false,
            upval_names: Vec::new(),
            func_ir: None,
        }
    }

    /// Construct function-level debug metadata with explicit `(linedefined, lastlinedefined)`.
    #[must_use]
    pub fn for_func_span(
        source: &str,
        name: Option<String>,
        linedefined: u32,
        lastlinedefined: u32,
    ) -> Self {
        let mut info = Self::for_func(source, name, linedefined);
        info.lastlinedefined =
            if lastlinedefined >= linedefined { lastlinedefined } else { linedefined };
        info
    }
}

/// Resolved stack frame entry used by `debug.traceback`, `debug.getinfo`, and `error(msg, level)`.
#[derive(Debug, Clone)]
pub struct ResolvedFrame {
    pub source: String,
    pub short_src: String,
    pub name: Option<String>,
    pub namewhat: &'static str,
    pub traceback_c_name: Option<&'static str>,
    pub linedefined: i64,
    pub lastlinedefined: i64,
    pub currentline: i64,
    pub what: &'static str,
    pub is_close_mm: bool,
    pub is_tail_call: bool,
    pub is_hook: bool,
    pub is_stripped: bool,
    pub func_val: Option<u64>,
    pub proto_id: Option<u32>,
    pub vararg_idx: u32,
}

/// Format Lua 5.4 `short_src` (`luaO_chunkid`, max 60 bytes) from raw `source`.
#[must_use]
pub fn lua_short_src(source: &str) -> String {
    const MAX_SHORT: usize = 60;
    if let Some(rest) = source.strip_prefix('=') {
        return rest.chars().take(MAX_SHORT - 1).collect();
    }
    if let Some(rest) = source.strip_prefix('@') {
        if rest.len() < MAX_SHORT {
            return rest.to_string();
        }
        let tail: String =
            rest.chars().rev().take(MAX_SHORT - 4).collect::<Vec<_>>().into_iter().rev().collect();
        return format!("...{tail}");
    }
    let first_line = source.lines().next().unwrap_or("");
    let truncated = first_line.len() < source.len() || first_line.len() > 45;
    let body: String = first_line.chars().take(45).collect();
    if truncated {
        format!("[string \"{body}...\"]")
    } else {
        format!("[string \"{body}\"]")
    }
}

/// Pack `(frame_tag, line)` into one `u64` slot of `GeneralHostArena::frame_trace`.
#[inline]
#[must_use]
pub const fn pack_frame_entry(frame_tag: u32, line: u32) -> u64 {
    ((line as u64) << 32) | (frame_tag as u64)
}

/// Unpack `(frame_tag, line)` from a `GeneralHostArena::frame_trace` entry.
#[inline]
#[must_use]
pub const fn unpack_frame_entry(word: u64) -> (u32, u32) {
    ((word & 0xFFFF_FFFF) as u32, (word >> 32) as u32)
}

/// Return the canonical Lua display name for a `GeneralBuiltin` ID.
#[must_use]
pub fn builtin_debug_name(bid: u32) -> &'static str {
    match bid {
        x if x == GeneralBuiltin::Pcall as u32 => "pcall",
        x if x == GeneralBuiltin::Xpcall as u32 => "xpcall",
        x if x == GeneralBuiltin::Error as u32 => "error",
        x if x == GeneralBuiltin::Assert as u32 => "assert",
        x if x == GeneralBuiltin::Type as u32 => "type",
        x if x == GeneralBuiltin::Tostring as u32 => "tostring",
        x if x == GeneralBuiltin::Tonumber as u32 => "tonumber",
        x if x == GeneralBuiltin::Print as u32 => "print",
        x if x == GeneralBuiltin::Warn as u32 => "warn",
        x if x == GeneralBuiltin::Require as u32 => "require",
        x if x == GeneralBuiltin::Load as u32 => "load",
        x if x == GeneralBuiltin::Collectgarbage as u32 => "collectgarbage",
        x if x == GeneralBuiltin::DebugTraceback as u32 => "traceback",
        x if x == GeneralBuiltin::DebugGetinfo as u32 => "getinfo",
        x if x == GeneralBuiltin::DebugUpvalueid as u32 => "upvalueid",
        x if x == GeneralBuiltin::DebugUpvaluejoin as u32 => "upvaluejoin",
        x if x == GeneralBuiltin::DebugGetupvalue as u32 => "getupvalue",
        x if x == GeneralBuiltin::DebugSetupvalue as u32 => "setupvalue",
        x if x == GeneralBuiltin::IpairsAux as u32 => "ipairsaux",
        x if x == GeneralBuiltin::TbcMark as u32 => "__close",
        x if x == GeneralBuiltin::StringDump as u32 => "dump",
        x if x == GeneralBuiltin::DebugSethook as u32 => "sethook",
        x if x == GeneralBuiltin::DebugGethook as u32 => "gethook",
        x if x == GeneralBuiltin::DebugGetmetatable as u32 => "getmetatable",
        x if x == GeneralBuiltin::DebugSetmetatable as u32 => "setmetatable",
        x if x == GeneralBuiltin::DebugGetuservalue as u32 => "getuservalue",
        x if x == GeneralBuiltin::DebugSetuservalue as u32 => "setuservalue",
        x if x == GeneralBuiltin::DebugGetlocal as u32 => "getlocal",
        x if x == GeneralBuiltin::DebugSetlocal as u32 => "setlocal",
        x if x == GeneralBuiltin::DebugGetregistry as u32 => "getregistry",
        x if x == GeneralBuiltin::CoroutineYield as u32 => "yield",
        x if x == GeneralBuiltin::CoroutineResume as u32 => "resume",
        x if x == GeneralBuiltin::CoroutineWrap as u32 => "wrap",
        x if x == GeneralBuiltin::Select as u32 => "select",
        x if x == GeneralBuiltin::Dofile as u32 => "dofile",
        x if x == GeneralBuiltin::Loadfile as u32 => "loadfile",
        _ => "?",
    }
}

/// Qualified standard-library display name used by Lua 5.4 `debug.traceback` for C builtins.
#[must_use]
pub fn builtin_traceback_name(bid: u32) -> Option<&'static str> {
    Some(match bid {
        x if x == GeneralBuiltin::DebugTraceback as u32 => "debug.traceback",
        x if x == GeneralBuiltin::DebugGetinfo as u32 => "debug.getinfo",
        x if x == GeneralBuiltin::DebugGetlocal as u32 => "debug.getlocal",
        x if x == GeneralBuiltin::DebugSetlocal as u32 => "debug.setlocal",
        x if x == GeneralBuiltin::DebugSethook as u32 => "debug.sethook",
        x if x == GeneralBuiltin::DebugGethook as u32 => "debug.gethook",
        x if x == GeneralBuiltin::CoroutineYield as u32 => "coroutine.yield",
        x if x == GeneralBuiltin::CoroutineResume as u32 => "coroutine.resume",
        _ => {
            let short = builtin_debug_name(bid);
            return (short != "?").then_some(short);
        }
    })
}

impl GeneralHostArena {
    /// Allocate a full userdata slot holding `val`, returning `(uid, generation, tagged_dynval, weak_cell)`.
    pub fn alloc_userdata<T: Any + Send + 'static>(
        &mut self,
        val: T,
        metatable: Option<u32>,
    ) -> Option<(u32, u32, u64, WeakUserDataCell)> {
        let cell: UserDataCell = Arc::new(Mutex::new(Box::new(val)));
        let weak = Arc::downgrade(&cell);
        let (uid, generation) = if let Some(reused) = self.free_userdata_slots.pop() {
            let slot = &mut self.userdata[reused as usize];
            slot.generation = slot.generation.wrapping_add(1).max(1);
            slot.data = Some(cell);
            slot.metatable = metatable;
            slot.user_value = DYN_NIL;
            slot.finalizable = false;
            slot.alive = true;
            (reused, slot.generation)
        } else {
            if self.userdata.len() >= self.max_arena_items() {
                self.raise_arena_oom();
                return None;
            }
            let id = self.userdata.len() as u32;
            self.userdata.push(JitUserData {
                data: Some(cell),
                metatable,
                user_value: DYN_NIL,
                generation: 1,
                finalizable: false,
                alive: true,
            });
            (id, 1)
        };
        let tagged = make_tagged(KIND_USERDATA, uid);
        if let Some(mt_id) = metatable {
            self.mark_table_as_metatable(mt_id);
            if super::metatables::raw_table_get_by_bytes(self, mt_id, b"__gc") != DYN_NIL {
                self.userdata[uid as usize].finalizable = true;
                self.finalizable_objs.push(tagged);
            }
        }
        Some((uid, generation, tagged, weak))
    }

    /// Ensure `self.frame_trace`, `self.frame_call_diag`, and `self.frame_meta` have at least
    /// `FRAME_TRACE_CAPACITY` slots.
    #[inline]
    pub fn ensure_frame_trace(&mut self) {
        if self.frame_trace.len() < FRAME_TRACE_CAPACITY {
            self.frame_trace.resize(FRAME_TRACE_CAPACITY, 0);
        }
        if self.frame_call_diag.len() < FRAME_TRACE_CAPACITY {
            self.frame_call_diag.resize(FRAME_TRACE_CAPACITY, 0);
        }
        if self.frame_meta.len() < FRAME_TRACE_CAPACITY {
            self.frame_meta.resize(FRAME_TRACE_CAPACITY, FrameCallMeta::default());
        }
    }

    /// Resolve a `FrameCallMeta` call-site provenance hint into Lua 5.4 `(name, namewhat)`.
    #[must_use]
    pub fn resolve_call_site_name(
        &self,
        meta: FrameCallMeta,
        is_close_mm: bool,
    ) -> (Option<String>, &'static str) {
        use super::runtime::{
            unpack_diag_half, DIAG_FIELD, DIAG_GLOBAL, DIAG_LOCAL, DIAG_METHOD, DIAG_UPVALUE,
        };
        if meta.is_hook {
            return (Some(String::from("?")), "hook");
        }
        if meta.is_for_iter {
            return (Some(String::from("for iterator")), "for iterator");
        }
        if is_close_mm {
            return (Some(String::from("close")), "metamethod");
        }
        if let Some(mm) = meta.mm_name {
            return (Some(mm.to_string()), "metamethod");
        }
        if meta.call_diag != 0 {
            let (kind, sid) = unpack_diag_half(meta.call_diag);
            if (sid as usize) < self.strings_len {
                let raw = String::from_utf8_lossy(self.str_bytes(sid)).into_owned();
                let nw = match kind {
                    DIAG_LOCAL => "local",
                    DIAG_GLOBAL => "global",
                    DIAG_FIELD => "field",
                    DIAG_UPVALUE => "upvalue",
                    DIAG_METHOD => "method",
                    _ => "",
                };
                if !nw.is_empty() {
                    return (Some(raw), nw);
                }
            }
        }
        (None, "")
    }

    /// Resolve the active call stack from `frame_trace[..depth]` (most recent frame LAST)
    /// into human-readable [`ResolvedFrame`]s.
    #[must_use]
    pub fn snapshot_call_frames(&self, depth: u32, current_line: u32) -> Vec<ResolvedFrame> {
        let d = (depth as usize).min(self.frame_trace.len());
        let mut out = Vec::with_capacity(d);
        for idx in 0..d {
            let (tag, saved_line) = unpack_frame_entry(self.frame_trace[idx]);
            let eff_line =
                if idx + 1 == d && current_line != 0 { current_line } else { saved_line };
            let mut meta = self.frame_meta.get(idx).copied().unwrap_or_default();
            if meta.call_diag == 0 && !meta.is_tail {
                meta.call_diag = self.frame_call_diag.get(idx).copied().unwrap_or(0);
            }
            out.push(self.resolve_frame_with_meta(tag, eff_line, meta));
        }
        out
    }

    /// Resolve a single `frame_trace` tag and line (without call-site metadata).
    #[must_use]
    pub fn resolve_frame_tag(&self, tag: u32, line: u32) -> ResolvedFrame {
        self.resolve_frame_with_meta(tag, line, FrameCallMeta::default())
    }

    fn resolve_c_frame(
        &self,
        tag: u32,
        meta: FrameCallMeta,
        func_opt: Option<u64>,
    ) -> ResolvedFrame {
        let (cs_name, cs_what) = self.resolve_call_site_name(meta, false);
        if (tag & FRAME_TAG_HOST_BIT) == FRAME_TAG_HOST_BIT {
            return ResolvedFrame {
                source: String::from("=[C]"),
                short_src: String::from("[C]"),
                name: cs_name.or_else(|| Some(String::from("host"))),
                namewhat: if cs_what.is_empty() { "global" } else { cs_what },
                traceback_c_name: Some("host"),
                linedefined: -1,
                lastlinedefined: -1,
                currentline: -1,
                what: "C",
                is_close_mm: false,
                is_tail_call: meta.is_tail,
                is_hook: meta.is_hook,
                is_stripped: false,
                func_val: func_opt,
                proto_id: None,
                vararg_idx: u32::MAX,
            };
        }
        let bid = tag & !FRAME_TAG_BUILTIN_BIT;
        let bname = builtin_debug_name(bid);
        let eff_name = cs_name.or_else(|| (bname != "?").then(|| bname.to_string()));
        let eff_what = if !cs_what.is_empty() {
            cs_what
        } else if eff_name.is_some() {
            "global"
        } else {
            ""
        };
        ResolvedFrame {
            source: String::from("=[C]"),
            short_src: String::from("[C]"),
            name: eff_name,
            namewhat: eff_what,
            traceback_c_name: builtin_traceback_name(bid),
            linedefined: -1,
            lastlinedefined: -1,
            currentline: -1,
            what: "C",
            is_close_mm: false,
            is_tail_call: meta.is_tail,
            is_hook: meta.is_hook,
            is_stripped: false,
            func_val: func_opt.or_else(|| {
                Some(make_tagged(super::KIND_CLOSURE, super::fast_types::BUILTIN_CLOSURE_BIT | bid))
            }),
            proto_id: None,
            vararg_idx: u32::MAX,
        }
    }

    /// Resolve a single `frame_trace` entry with full [`FrameCallMeta`].
    #[must_use]
    pub fn resolve_frame_with_meta(
        &self,
        tag: u32,
        line: u32,
        meta: FrameCallMeta,
    ) -> ResolvedFrame {
        let func_opt = (meta.func_val != DYN_NIL && meta.func_val != 0).then_some(meta.func_val);
        if (tag & FRAME_TAG_BUILTIN_BIT) != 0 {
            return self.resolve_c_frame(tag, meta, func_opt);
        }
        let is_main_tag = tag == FRAME_TAG_MAIN_CHUNK;
        let is_close_mm = !is_main_tag && (tag & FRAME_TAG_MM_CLOSE_BIT) != 0;
        let is_tail = (!is_main_tag && (tag & FRAME_TAG_TAIL_BIT) != 0) || meta.is_tail;
        let clean_tag = if is_main_tag { tag } else { tag & !FRAME_TAG_LUA_FLAGS_MASK };
        let info = if is_main_tag {
            self.active_chunk_debug.as_ref()
        } else {
            self.proto_debug_info.get(clean_tag as usize)
        };
        let (cs_name, cs_what) = self.resolve_call_site_name(meta, is_close_mm);
        let eff_func = func_opt
            .or_else(|| (!is_main_tag).then(|| make_tagged(super::KIND_CLOSURE, clean_tag)));
        match info {
            Some(di) => {
                let (name, namewhat) = if !cs_what.is_empty() {
                    (cs_name, cs_what)
                } else if let Some(dn) =
                    di.name.as_ref().filter(|_| !di.is_stripped && !di.is_main && !is_tail)
                {
                    (Some(dn.clone()), "local")
                } else {
                    (None, "")
                };
                let cur_ln = if di.is_stripped || line == 0 { -1 } else { i64::from(line) };
                let last_ln = if di.is_stripped {
                    i64::from(di.linedefined)
                } else {
                    i64::from(di.lastlinedefined.max(di.linedefined))
                };
                ResolvedFrame {
                    source: di.source.clone(),
                    short_src: di.short_src.clone(),
                    name,
                    namewhat,
                    traceback_c_name: None,
                    linedefined: i64::from(di.linedefined),
                    lastlinedefined: last_ln,
                    currentline: cur_ln,
                    what: if di.is_main { "main" } else { "Lua" },
                    is_close_mm,
                    is_tail_call: is_tail,
                    is_hook: meta.is_hook,
                    is_stripped: di.is_stripped,
                    func_val: eff_func,
                    proto_id: Some(clean_tag),
                    vararg_idx: meta.vararg_idx,
                }
            }
            None => ResolvedFrame {
                source: String::from("=[chunk]"),
                short_src: String::from("[chunk]"),
                name: cs_name,
                namewhat: cs_what,
                traceback_c_name: None,
                linedefined: 0,
                lastlinedefined: 0,
                currentline: if line == 0 { -1 } else { i64::from(line) },
                what: "Lua",
                is_close_mm,
                is_tail_call: is_tail,
                is_hook: meta.is_hook,
                is_stripped: false,
                func_val: eff_func,
                proto_id: Some(clean_tag),
                vararg_idx: meta.vararg_idx,
            },
        }
    }

    /// Compute the Lua 5.4 `<short_src>:<line>: ` error prefix at stack `level` (`1` = innermost Lua frame),
    /// returning `None` when `level == 0` or no Lua frame exists at that level.
    #[must_use]
    pub fn error_location_prefix(
        &self,
        depth: u32,
        current_line: u32,
        level: i64,
    ) -> Option<String> {
        if level <= 0 {
            return None;
        }
        let mut frames = self.snapshot_call_frames(depth, current_line);
        if frames.last().is_some_and(|f| {
            f.what == "C" && !matches!(f.name.as_deref(), Some("pcall" | "xpcall"))
        }) {
            frames.pop();
        }
        let skip = (level - 1) as usize;
        let target = frames.iter().rev().nth(skip)?;
        if target.what == "C" || (target.currentline <= 0 && target.short_src != "?") {
            return None;
        }
        Some(format!("{}:{}: ", target.short_src, target.currentline))
    }

    /// Allocate a pinned host handle slot (used by `LuaTableRef` and `LuaFunctionRef`).
    pub fn alloc_host_handle(&mut self, val: u64) -> u32 {
        if let Some(pos) = self.host_handles.iter().position(|&v| v == DYN_NIL) {
            self.host_handles[pos] = val;
            pos as u32
        } else {
            let id = self.host_handles.len() as u32;
            self.host_handles.push(val);
            id
        }
    }

    /// Release a previously allocated host handle slot.
    pub fn release_host_handle(&mut self, handle_id: u32) {
        if let Some(slot) = self.host_handles.get_mut(handle_id as usize) {
            *slot = DYN_NIL;
        }
    }
}
