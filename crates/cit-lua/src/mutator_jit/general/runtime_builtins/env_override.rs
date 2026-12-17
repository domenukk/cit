//! Runtime `_G` / stdlib override dirty-bit tracking and dynamic builtin override dispatch
//! for [`super::env_and_loader`].

use super::super::fast_types::{
    BUILTIN_CLOSURE_BIT, ENV_DIRTY_BASE, ENV_DIRTY_BIT32, ENV_DIRTY_COROUTINE, ENV_DIRTY_DEBUG,
    ENV_DIRTY_IO, ENV_DIRTY_MATH, ENV_DIRTY_OS, ENV_DIRTY_PACKAGE, ENV_DIRTY_STRING,
    ENV_DIRTY_TABLE, ENV_DIRTY_UTF8, TBL_FLAG_ENV_WATCH,
};
use super::super::metatables::raw_table_get_by_bytes;
use super::super::runtime::{ctx_and_arena, jit_gen_call, jit_gen_call_reg};
use super::super::{
    decode_tag, make_tagged, GeneralHostArena, JitTableKey, DYN_NIL, KIND_CLOSURE, KIND_TABLE,
};
use super::GeneralBuiltin;
use crate::jit::mutator_jit::JitMutatorContext;

/// Mark `arena.env_dirty_mask` when `_G` or a per-VM stdlib table is mutated (without needing `ctx`).
#[inline]
pub(crate) fn mark_env_table_dirty_arena(
    arena: &mut GeneralHostArena,
    tid: u32,
    key: JitTableKey,
) -> bool {
    if (arena.tables[tid as usize].flags & TBL_FLAG_ENV_WATCH) == 0 {
        return false;
    }
    if arena.global_env_table_id == Some(tid) {
        let bit = match key {
            JitTableKey::Str(sid) => match arena.try_str_bytes(sid) {
                Some(b"string") => ENV_DIRTY_STRING,
                Some(b"table") => ENV_DIRTY_TABLE,
                Some(b"math") => ENV_DIRTY_MATH,
                Some(b"utf8") => ENV_DIRTY_UTF8,
                Some(b"bit32") => ENV_DIRTY_BIT32,
                Some(b"coroutine") => ENV_DIRTY_COROUTINE,
                Some(b"package") => ENV_DIRTY_PACKAGE,
                Some(b"os") => ENV_DIRTY_OS,
                Some(b"debug") => ENV_DIRTY_DEBUG,
                Some(b"io") => ENV_DIRTY_IO,
                Some(b"loadfile" | b"dofile") => ENV_DIRTY_BASE,
                Some(b) => match core::str::from_utf8(b) {
                    Ok(name) if GeneralBuiltin::from_user_name(name).is_some() => ENV_DIRTY_BASE,
                    _ => 0,
                },
                None => 0,
            },
            _ => 0,
        };
        if bit != 0 {
            arena.env_dirty_mask |= bit;
            return true;
        }
        return false;
    }
    const STDLIB_BITS: [u32; 9] = [
        ENV_DIRTY_STRING,
        ENV_DIRTY_TABLE,
        ENV_DIRTY_MATH,
        ENV_DIRTY_UTF8,
        ENV_DIRTY_BIT32,
        ENV_DIRTY_COROUTINE,
        ENV_DIRTY_PACKAGE,
        ENV_DIRTY_OS,
        ENV_DIRTY_DEBUG,
    ];
    for (slot, &bit) in arena.stdlib_tables.iter().zip(STDLIB_BITS.iter()) {
        if *slot == Some(tid) {
            arena.env_dirty_mask |= bit;
            return true;
        }
    }
    if arena.io_state.as_ref().and_then(|s| s.io_table_id) == Some(tid) {
        arena.env_dirty_mask |= ENV_DIRTY_IO;
        return true;
    }
    false
}

/// Mark `arena.env_dirty_mask` and mirror it into `ctx.env_dirty_mask`.
#[inline]
pub(crate) fn mark_env_table_dirty(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    tid: u32,
    key: JitTableKey,
) {
    if mark_env_table_dirty_arena(arena, tid, key) {
        ctx.env_dirty_mask = arena.env_dirty_mask;
    }
}

type BuiltinEnvPath = (u32, Option<&'static [u8]>, &'static [u8]);

#[inline]
fn builtin_env_path(builtin_id: u64) -> Option<BuiltinEnvPath> {
    let base = |name: &'static [u8]| Some((ENV_DIRTY_BASE, None, name));
    let sub = |bit: u32, ns: &'static [u8], f: &'static [u8]| Some((bit, Some(ns), f));
    match builtin_id as u32 {
        x if x == GeneralBuiltin::Assert as u32 => base(b"assert"),
        x if x == GeneralBuiltin::Error as u32 => base(b"error"),
        x if x == GeneralBuiltin::Pcall as u32 => base(b"pcall"),
        x if x == GeneralBuiltin::Type as u32 => base(b"type"),
        x if x == GeneralBuiltin::Tostring as u32 => base(b"tostring"),
        x if x == GeneralBuiltin::Tonumber as u32 => base(b"tonumber"),
        x if x == GeneralBuiltin::Select as u32 => base(b"select"),
        x if x == GeneralBuiltin::Next as u32 => base(b"next"),
        x if x == GeneralBuiltin::Rawget as u32 => base(b"rawget"),
        x if x == GeneralBuiltin::Rawset as u32 => base(b"rawset"),
        x if x == GeneralBuiltin::Rawequal as u32 => base(b"rawequal"),
        x if x == GeneralBuiltin::Rawlen as u32 => base(b"rawlen"),
        x if x == GeneralBuiltin::Setmetatable as u32 => base(b"setmetatable"),
        x if x == GeneralBuiltin::Getmetatable as u32 => base(b"getmetatable"),
        x if x == GeneralBuiltin::Xpcall as u32 => base(b"xpcall"),
        x if x == GeneralBuiltin::Pairs as u32 => base(b"pairs"),
        x if x == GeneralBuiltin::Ipairs as u32 => base(b"ipairs"),
        x if x == GeneralBuiltin::Warn as u32 => base(b"warn"),
        x if x == GeneralBuiltin::Print as u32 => base(b"print"),
        x if x == GeneralBuiltin::Require as u32 => base(b"require"),
        x if x == GeneralBuiltin::Load as u32 => base(b"load"),
        x if x == GeneralBuiltin::Loadfile as u32 => base(b"loadfile"),
        x if x == GeneralBuiltin::Dofile as u32 => base(b"dofile"),
        x if x == GeneralBuiltin::Collectgarbage as u32 => base(b"collectgarbage"),
        x if x == GeneralBuiltin::TableInsert as u32 => sub(ENV_DIRTY_TABLE, b"table", b"insert"),
        x if x == GeneralBuiltin::TableRemove as u32 => sub(ENV_DIRTY_TABLE, b"table", b"remove"),
        x if x == GeneralBuiltin::TableConcat as u32 => sub(ENV_DIRTY_TABLE, b"table", b"concat"),
        x if x == GeneralBuiltin::TableUnpack as u32 => sub(ENV_DIRTY_TABLE, b"table", b"unpack"),
        x if x == GeneralBuiltin::TableSort as u32 => sub(ENV_DIRTY_TABLE, b"table", b"sort"),
        x if x == GeneralBuiltin::TablePack as u32 => sub(ENV_DIRTY_TABLE, b"table", b"pack"),
        x if x == GeneralBuiltin::TableMove as u32 => sub(ENV_DIRTY_TABLE, b"table", b"move"),
        x if x == GeneralBuiltin::PackageSearchpath as u32 => {
            sub(ENV_DIRTY_PACKAGE, b"package", b"searchpath")
        }
        _ => builtin_env_path_ext(builtin_id as u32),
    }
}

fn builtin_env_path_ext(bid: u32) -> Option<BuiltinEnvPath> {
    const ENTRIES: &[(GeneralBuiltin, u32, &[u8], &[u8])] = &[
        (GeneralBuiltin::StringLen, ENV_DIRTY_STRING, b"string", b"len"),
        (GeneralBuiltin::StringByte, ENV_DIRTY_STRING, b"string", b"byte"),
        (GeneralBuiltin::StringChar, ENV_DIRTY_STRING, b"string", b"char"),
        (GeneralBuiltin::StringSub, ENV_DIRTY_STRING, b"string", b"sub"),
        (GeneralBuiltin::StringRep, ENV_DIRTY_STRING, b"string", b"rep"),
        (GeneralBuiltin::StringReverse, ENV_DIRTY_STRING, b"string", b"reverse"),
        (GeneralBuiltin::StringUpper, ENV_DIRTY_STRING, b"string", b"upper"),
        (GeneralBuiltin::StringLower, ENV_DIRTY_STRING, b"string", b"lower"),
        (GeneralBuiltin::StringFormat, ENV_DIRTY_STRING, b"string", b"format"),
        (GeneralBuiltin::StringFind, ENV_DIRTY_STRING, b"string", b"find"),
        (GeneralBuiltin::StringGsub, ENV_DIRTY_STRING, b"string", b"gsub"),
        (GeneralBuiltin::StringMatch, ENV_DIRTY_STRING, b"string", b"match"),
        (GeneralBuiltin::StringGmatch, ENV_DIRTY_STRING, b"string", b"gmatch"),
        (GeneralBuiltin::StringPack, ENV_DIRTY_STRING, b"string", b"pack"),
        (GeneralBuiltin::StringUnpack, ENV_DIRTY_STRING, b"string", b"unpack"),
        (GeneralBuiltin::StringPacksize, ENV_DIRTY_STRING, b"string", b"packsize"),
        (GeneralBuiltin::StringDump, ENV_DIRTY_STRING, b"string", b"dump"),
        (GeneralBuiltin::MathAbs, ENV_DIRTY_MATH, b"math", b"abs"),
        (GeneralBuiltin::MathFloor, ENV_DIRTY_MATH, b"math", b"floor"),
        (GeneralBuiltin::MathCeil, ENV_DIRTY_MATH, b"math", b"ceil"),
        (GeneralBuiltin::MathTointeger, ENV_DIRTY_MATH, b"math", b"tointeger"),
        (GeneralBuiltin::MathType, ENV_DIRTY_MATH, b"math", b"type"),
        (GeneralBuiltin::MathUlt, ENV_DIRTY_MATH, b"math", b"ult"),
        (GeneralBuiltin::MathSqrt, ENV_DIRTY_MATH, b"math", b"sqrt"),
        (GeneralBuiltin::MathMin, ENV_DIRTY_MATH, b"math", b"min"),
        (GeneralBuiltin::MathMax, ENV_DIRTY_MATH, b"math", b"max"),
        (GeneralBuiltin::MathSin, ENV_DIRTY_MATH, b"math", b"sin"),
        (GeneralBuiltin::MathCos, ENV_DIRTY_MATH, b"math", b"cos"),
        (GeneralBuiltin::MathTan, ENV_DIRTY_MATH, b"math", b"tan"),
        (GeneralBuiltin::MathAsin, ENV_DIRTY_MATH, b"math", b"asin"),
        (GeneralBuiltin::MathAcos, ENV_DIRTY_MATH, b"math", b"acos"),
        (GeneralBuiltin::MathAtan, ENV_DIRTY_MATH, b"math", b"atan"),
        (GeneralBuiltin::MathExp, ENV_DIRTY_MATH, b"math", b"exp"),
        (GeneralBuiltin::MathLog, ENV_DIRTY_MATH, b"math", b"log"),
        (GeneralBuiltin::MathFmod, ENV_DIRTY_MATH, b"math", b"fmod"),
        (GeneralBuiltin::MathModf, ENV_DIRTY_MATH, b"math", b"modf"),
        (GeneralBuiltin::MathDeg, ENV_DIRTY_MATH, b"math", b"deg"),
        (GeneralBuiltin::MathRad, ENV_DIRTY_MATH, b"math", b"rad"),
        (GeneralBuiltin::MathRandom, ENV_DIRTY_MATH, b"math", b"random"),
        (GeneralBuiltin::MathRandomseed, ENV_DIRTY_MATH, b"math", b"randomseed"),
        (GeneralBuiltin::Bit32Band, ENV_DIRTY_BIT32, b"bit32", b"band"),
        (GeneralBuiltin::Bit32Bor, ENV_DIRTY_BIT32, b"bit32", b"bor"),
        (GeneralBuiltin::Bit32Bxor, ENV_DIRTY_BIT32, b"bit32", b"bxor"),
        (GeneralBuiltin::Bit32Bnot, ENV_DIRTY_BIT32, b"bit32", b"bnot"),
        (GeneralBuiltin::Bit32Lshift, ENV_DIRTY_BIT32, b"bit32", b"lshift"),
        (GeneralBuiltin::Bit32Rshift, ENV_DIRTY_BIT32, b"bit32", b"rshift"),
        (GeneralBuiltin::Bit32Arshift, ENV_DIRTY_BIT32, b"bit32", b"arshift"),
        (GeneralBuiltin::Utf8Char, ENV_DIRTY_UTF8, b"utf8", b"char"),
        (GeneralBuiltin::Utf8Len, ENV_DIRTY_UTF8, b"utf8", b"len"),
        (GeneralBuiltin::Utf8Codepoint, ENV_DIRTY_UTF8, b"utf8", b"codepoint"),
        (GeneralBuiltin::Utf8Offset, ENV_DIRTY_UTF8, b"utf8", b"offset"),
        (GeneralBuiltin::Utf8Codes, ENV_DIRTY_UTF8, b"utf8", b"codes"),
        (GeneralBuiltin::CoroutineCreate, ENV_DIRTY_COROUTINE, b"coroutine", b"create"),
        (GeneralBuiltin::CoroutineResume, ENV_DIRTY_COROUTINE, b"coroutine", b"resume"),
        (GeneralBuiltin::CoroutineYield, ENV_DIRTY_COROUTINE, b"coroutine", b"yield"),
        (GeneralBuiltin::CoroutineWrap, ENV_DIRTY_COROUTINE, b"coroutine", b"wrap"),
        (GeneralBuiltin::CoroutineStatus, ENV_DIRTY_COROUTINE, b"coroutine", b"status"),
        (GeneralBuiltin::CoroutineIsyieldable, ENV_DIRTY_COROUTINE, b"coroutine", b"isyieldable"),
        (GeneralBuiltin::CoroutineRunning, ENV_DIRTY_COROUTINE, b"coroutine", b"running"),
        (GeneralBuiltin::CoroutineClose, ENV_DIRTY_COROUTINE, b"coroutine", b"close"),
        (GeneralBuiltin::OsClock, ENV_DIRTY_OS, b"os", b"clock"),
        (GeneralBuiltin::OsTime, ENV_DIRTY_OS, b"os", b"time"),
        (GeneralBuiltin::OsDate, ENV_DIRTY_OS, b"os", b"date"),
        (GeneralBuiltin::OsDifftime, ENV_DIRTY_OS, b"os", b"difftime"),
        (GeneralBuiltin::OsSetlocale, ENV_DIRTY_OS, b"os", b"setlocale"),
        (GeneralBuiltin::OsGetenv, ENV_DIRTY_OS, b"os", b"getenv"),
        (GeneralBuiltin::OsRemove, ENV_DIRTY_OS, b"os", b"remove"),
        (GeneralBuiltin::OsRename, ENV_DIRTY_OS, b"os", b"rename"),
        (GeneralBuiltin::OsTmpname, ENV_DIRTY_OS, b"os", b"tmpname"),
        (GeneralBuiltin::IoOpen, ENV_DIRTY_IO, b"io", b"open"),
        (GeneralBuiltin::IoClose, ENV_DIRTY_IO, b"io", b"close"),
        (GeneralBuiltin::IoInput, ENV_DIRTY_IO, b"io", b"input"),
        (GeneralBuiltin::IoOutput, ENV_DIRTY_IO, b"io", b"output"),
        (GeneralBuiltin::IoRead, ENV_DIRTY_IO, b"io", b"read"),
        (GeneralBuiltin::IoWrite, ENV_DIRTY_IO, b"io", b"write"),
        (GeneralBuiltin::IoFlush, ENV_DIRTY_IO, b"io", b"flush"),
        (GeneralBuiltin::IoLines, ENV_DIRTY_IO, b"io", b"lines"),
        (GeneralBuiltin::IoTmpfile, ENV_DIRTY_IO, b"io", b"tmpfile"),
        (GeneralBuiltin::IoType, ENV_DIRTY_IO, b"io", b"type"),
        (GeneralBuiltin::DebugGetmetatable, ENV_DIRTY_DEBUG, b"debug", b"getmetatable"),
        (GeneralBuiltin::DebugSetmetatable, ENV_DIRTY_DEBUG, b"debug", b"setmetatable"),
        (GeneralBuiltin::DebugTraceback, ENV_DIRTY_DEBUG, b"debug", b"traceback"),
        (GeneralBuiltin::DebugGetinfo, ENV_DIRTY_DEBUG, b"debug", b"getinfo"),
        (GeneralBuiltin::DebugUpvalueid, ENV_DIRTY_DEBUG, b"debug", b"upvalueid"),
        (GeneralBuiltin::DebugUpvaluejoin, ENV_DIRTY_DEBUG, b"debug", b"upvaluejoin"),
        (GeneralBuiltin::DebugGetupvalue, ENV_DIRTY_DEBUG, b"debug", b"getupvalue"),
        (GeneralBuiltin::DebugSetupvalue, ENV_DIRTY_DEBUG, b"debug", b"setupvalue"),
        (GeneralBuiltin::DebugSethook, ENV_DIRTY_DEBUG, b"debug", b"sethook"),
        (GeneralBuiltin::DebugGethook, ENV_DIRTY_DEBUG, b"debug", b"gethook"),
        (GeneralBuiltin::DebugGetuservalue, ENV_DIRTY_DEBUG, b"debug", b"getuservalue"),
        (GeneralBuiltin::DebugSetuservalue, ENV_DIRTY_DEBUG, b"debug", b"setuservalue"),
        (GeneralBuiltin::DebugGetlocal, ENV_DIRTY_DEBUG, b"debug", b"getlocal"),
        (GeneralBuiltin::DebugSetlocal, ENV_DIRTY_DEBUG, b"debug", b"setlocal"),
        (GeneralBuiltin::DebugGetregistry, ENV_DIRTY_DEBUG, b"debug", b"getregistry"),
    ];
    ENTRIES.iter().find(|(b, ..)| *b as u32 == bid).map(|&(_, bit, ns, f)| (bit, Some(ns), f))
}

/// If Lua code overwrote the `_G` or stdlib slot for `builtin_id`, return the replacement value.
#[inline]
pub(crate) fn lookup_overridden_builtin(arena: &GeneralHostArena, builtin_id: u64) -> Option<u64> {
    if arena.env_dirty_mask == 0 {
        return None;
    }
    let (bit, ns_opt, field) = builtin_env_path(builtin_id)?;
    if (arena.env_dirty_mask & bit) == 0 {
        return None;
    }
    let gid = arena.global_env_table_id?;
    let expected = make_tagged(KIND_CLOSURE, BUILTIN_CLOSURE_BIT | (builtin_id as u32));
    let cur = match ns_opt {
        None => raw_table_get_by_bytes(arena, gid, field),
        Some(ns) => {
            let ns_val = raw_table_get_by_bytes(arena, gid, ns);
            let (KIND_TABLE, ntid) = decode_tag(ns_val)? else {
                return Some(DYN_NIL);
            };
            raw_table_get_by_bytes(arena, ntid, field)
        }
    };
    (cur != expected).then_some(cur)
}

/// Dispatch a syntactic builtin call that was overridden in `_G` / stdlib tables.
pub(crate) fn invoke_overridden_builtin(
    ctx_ptr: *mut JitMutatorContext,
    override_fn: u64,
    args: &[u64],
) -> u64 {
    if args.len() <= 3 {
        let a0 = args.first().copied().unwrap_or(DYN_NIL);
        let a1 = args.get(1).copied().unwrap_or(DYN_NIL);
        let a2 = args.get(2).copied().unwrap_or(DYN_NIL);
        return jit_gen_call_reg(ctx_ptr, override_fn, args.len() as u64, a0, a1, a2);
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.call_args.extend_from_slice(args);
    }
    jit_gen_call(ctx_ptr, override_fn, args.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    const STDLIB_NAMES: &[&str] = &[
        "assert",
        "error",
        "pcall",
        "xpcall",
        "type",
        "tostring",
        "tonumber",
        "select",
        "next",
        "rawget",
        "rawset",
        "rawequal",
        "rawlen",
        "setmetatable",
        "getmetatable",
        "pairs",
        "ipairs",
        "warn",
        "print",
        "require",
        "load",
        "collectgarbage",
        "package.searchpath",
        "os.clock",
        "os.time",
        "os.date",
        "os.difftime",
        "os.setlocale",
        "debug.getmetatable",
        "debug.setmetatable",
        "debug.traceback",
        "debug.getinfo",
        "debug.upvalueid",
        "debug.upvaluejoin",
        "debug.getupvalue",
        "debug.setupvalue",
        "debug.sethook",
        "debug.gethook",
        "debug.getuservalue",
        "debug.setuservalue",
        "debug.getlocal",
        "debug.setlocal",
        "debug.getregistry",
        "table.insert",
        "table.remove",
        "table.concat",
        "table.unpack",
        "table.sort",
        "table.pack",
        "table.move",
        "math.abs",
        "math.floor",
        "math.ceil",
        "math.tointeger",
        "math.type",
        "math.ult",
        "math.min",
        "math.max",
        "math.random",
        "math.randomseed",
        "math.sqrt",
        "math.sin",
        "math.cos",
        "math.tan",
        "math.asin",
        "math.acos",
        "math.atan",
        "math.exp",
        "math.log",
        "math.fmod",
        "math.modf",
        "math.deg",
        "math.rad",
        "bit32.band",
        "bit32.bor",
        "bit32.bxor",
        "bit32.bnot",
        "bit32.lshift",
        "bit32.rshift",
        "bit32.arshift",
        "string.len",
        "string.byte",
        "string.char",
        "string.sub",
        "string.rep",
        "string.reverse",
        "string.upper",
        "string.lower",
        "string.format",
        "string.find",
        "string.gsub",
        "string.match",
        "string.gmatch",
        "string.pack",
        "string.unpack",
        "string.packsize",
        "string.dump",
        "utf8.char",
        "utf8.len",
        "utf8.codepoint",
        "utf8.offset",
        "utf8.codes",
        "coroutine.create",
        "coroutine.resume",
        "coroutine.yield",
        "coroutine.wrap",
        "coroutine.status",
        "coroutine.isyieldable",
        "coroutine.running",
        "coroutine.close",
    ];

    #[test]
    fn every_stdlib_user_builtin_has_env_override_path() {
        for &name in STDLIB_NAMES {
            let b = GeneralBuiltin::from_user_name(name)
                .unwrap_or_else(|| panic!("missing GeneralBuiltin for {name}"));
            let (bit, ns_opt, field) = builtin_env_path(b as u64)
                .unwrap_or_else(|| panic!("missing builtin_env_path entry for {name}"));
            assert_ne!(bit, 0, "dirty bit must be non-zero for {name}");
            match name.split_once('.') {
                Some((ns, f)) => {
                    assert_eq!(ns_opt, Some(ns.as_bytes()), "ns mismatch for {name}");
                    assert_eq!(field, f.as_bytes(), "field mismatch for {name}");
                }
                None => {
                    assert_eq!(ns_opt, None, "base builtin {name} must not have ns");
                    assert_eq!(field, name.as_bytes(), "field mismatch for {name}");
                }
            }
        }
    }

    struct EnvPathExpect {
        builtin: GeneralBuiltin,
        bit: u32,
        ns: Option<&'static [u8]>,
        field: &'static [u8],
    }

    const fn expect_path(
        builtin: GeneralBuiltin,
        bit: u32,
        ns: Option<&'static [u8]>,
        field: &'static [u8],
    ) -> EnvPathExpect {
        EnvPathExpect { builtin, bit, ns, field }
    }

    #[test]
    fn io_loadfile_dofile_and_scoped_os_builtins_have_env_override_paths() {
        const EXTRA: &[EnvPathExpect] = &[
            expect_path(GeneralBuiltin::Loadfile, ENV_DIRTY_BASE, None, b"loadfile"),
            expect_path(GeneralBuiltin::Dofile, ENV_DIRTY_BASE, None, b"dofile"),
            expect_path(GeneralBuiltin::OsGetenv, ENV_DIRTY_OS, Some(b"os"), b"getenv"),
            expect_path(GeneralBuiltin::OsRemove, ENV_DIRTY_OS, Some(b"os"), b"remove"),
            expect_path(GeneralBuiltin::OsRename, ENV_DIRTY_OS, Some(b"os"), b"rename"),
            expect_path(GeneralBuiltin::OsTmpname, ENV_DIRTY_OS, Some(b"os"), b"tmpname"),
            expect_path(GeneralBuiltin::IoOpen, ENV_DIRTY_IO, Some(b"io"), b"open"),
            expect_path(GeneralBuiltin::IoClose, ENV_DIRTY_IO, Some(b"io"), b"close"),
            expect_path(GeneralBuiltin::IoInput, ENV_DIRTY_IO, Some(b"io"), b"input"),
            expect_path(GeneralBuiltin::IoOutput, ENV_DIRTY_IO, Some(b"io"), b"output"),
            expect_path(GeneralBuiltin::IoRead, ENV_DIRTY_IO, Some(b"io"), b"read"),
            expect_path(GeneralBuiltin::IoWrite, ENV_DIRTY_IO, Some(b"io"), b"write"),
            expect_path(GeneralBuiltin::IoFlush, ENV_DIRTY_IO, Some(b"io"), b"flush"),
            expect_path(GeneralBuiltin::IoLines, ENV_DIRTY_IO, Some(b"io"), b"lines"),
            expect_path(GeneralBuiltin::IoTmpfile, ENV_DIRTY_IO, Some(b"io"), b"tmpfile"),
            expect_path(GeneralBuiltin::IoType, ENV_DIRTY_IO, Some(b"io"), b"type"),
        ];
        for entry in EXTRA {
            assert_eq!(
                builtin_env_path(entry.builtin as u64),
                Some((entry.bit, entry.ns, entry.field)),
                "mapping mismatch for {:?}",
                entry.builtin
            );
        }
    }
}
