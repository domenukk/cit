//! Safe pure-Rust Lua 5.4 `os` subset (`clock`, `time`, `date`, `difftime`, `setlocale`).
//!
//! Shell execution and process termination (`os.execute`, `os.exit`) are always excluded.
//! Filesystem and environment functions (`os.getenv`, `os.remove`, `os.rename`, `os.tmpname`)
//! are omitted under the default `LuaIoPolicy::Sandboxed` policy and enabled opt-in via
//! `LuaIoPolicy::{Memory, ScopedDir}` in `io_lib`.

use core::fmt::Write as _;

use super::super::runtime::{
    coerce_to_int, ctx_and_arena, dyn_val_type_name, format_dyn_val_bytes, is_string_or_number,
    jit_gen_table_get, jit_gen_table_set, raise_dynamic_error,
};
use super::super::{decode_tag, GeneralHostArena, DYN_FALSE, DYN_NIL, KIND_TABLE};
use super::table_meta::{check_integer_arg, check_string_arg};
use crate::jit::mutator_jit::JitMutatorContext;

#[cfg(not(target_family = "wasm"))]
fn monotonic_clock_secs() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static PROCESS_START: OnceLock<Instant> = OnceLock::new();
    let start = PROCESS_START.get_or_init(Instant::now);
    start.elapsed().as_secs_f64()
}

#[cfg(target_family = "wasm")]
fn monotonic_clock_secs() -> f64 {
    0.0
}

#[cfg(not(target_family = "wasm"))]
fn current_unix_secs() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

#[cfg(target_family = "wasm")]
fn current_unix_secs() -> i64 {
    0
}

/// Evaluate `os.clock()` returning elapsed process seconds as a Lua float.
pub(crate) fn eval_os_clock(ctx_ptr: *mut JitMutatorContext, _args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this invocation.
    let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    arena.alloc_float(monotonic_clock_secs())
}

/// Evaluate `os.difftime(t2 [, t1])` returning `t2 - t1` as a Lua float (`t1` defaults to `0`).
pub(crate) fn eval_os_difftime(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(t2) = super::table_meta::check_integer_arg(ctx, arena, args, 0, "difftime") else {
        return DYN_NIL;
    };
    let Some(t1) = super::table_meta::opt_integer_arg(ctx, arena, args, 1, 0, "difftime") else {
        return DYN_NIL;
    };
    arena.alloc_float((t2 as f64) - (t1 as f64))
}

/// Evaluate `os.setlocale([locale [, category]])` with deterministic sandboxed `"C"` locale.
pub(crate) fn eval_os_setlocale(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    if let Some(&cat_v) = args.get(1).filter(|&&v| v != DYN_NIL) {
        if !is_string_or_number(arena, cat_v) {
            let got = dyn_val_type_name(arena, cat_v);
            return raise_dynamic_error(
                ctx,
                arena,
                format!("bad argument #2 to 'setlocale' (string expected, got {got})"),
            );
        }
        let cat = format_dyn_val_bytes(arena, cat_v);
        if !matches!(
            cat.as_slice(),
            b"all" | b"collate" | b"ctype" | b"monetary" | b"numeric" | b"time"
        ) {
            let name = String::from_utf8_lossy(&cat);
            return raise_dynamic_error(
                ctx,
                arena,
                format!("bad argument #2 to 'setlocale' (invalid option '{name}')"),
            );
        }
    }
    match args.first().copied() {
        None => arena.alloc_bytes(b"C"),
        Some(v) if v == DYN_NIL => arena.alloc_bytes(b"C"),
        Some(_) => {
            let Some(loc_v) = check_string_arg(ctx, arena, args, 0, "setlocale") else {
                return DYN_NIL;
            };
            let loc = format_dyn_val_bytes(arena, loc_v);
            if matches!(loc.as_slice(), b"" | b"C" | b"POSIX") {
                arena.alloc_bytes(b"C")
            } else {
                DYN_NIL
            }
        }
    }
}

/// Howard Hinnant civil-date algorithm: days since 1970-01-01 from proleptic Gregorian `(y, m, d)`.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let m_adj = month - 1;
    let y_carry = m_adj.div_euclid(12);
    let norm_m = m_adj.rem_euclid(12) + 1;
    let y = year.wrapping_add(y_carry) - i64::from(norm_m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = if norm_m > 2 { norm_m - 3 } else { norm_m + 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[derive(Debug, Clone, Copy)]
struct CivilDateTime {
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    min: i64,
    sec: i64,
    wday: i64,
    yday: i64,
}

/// Howard Hinnant inverse civil-date algorithm: convert Unix timestamp (UTC) into calendar fields.
fn civil_from_unix(ts: i64) -> CivilDateTime {
    let days = ts.div_euclid(86_400);
    let sod = ts.rem_euclid(86_400);
    let hour = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;
    // 1970-01-01 was Thursday (Lua wday = 5; 1 = Sunday .. 7 = Saturday).
    let wday = (days + 4).rem_euclid(7) + 1;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    let jan1 = days_from_civil(year, 1, 1);
    let yday = days - jan1 + 1;
    CivilDateTime { year, month, day, hour, min, sec, wday, yday }
}

fn read_time_field(
    ctx_ptr: *mut JitMutatorContext,
    tbl: u64,
    field: &[u8],
    default: Option<i64>,
) -> Option<i64> {
    let key = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let (_, _, arena) = (unsafe { ctx_and_arena(ctx_ptr) })?;
        arena.alloc_bytes(field)
    };
    let val = jit_gen_table_get(ctx_ptr, tbl, key);
    // SAFETY: `ctx_ptr` remains valid after table lookup.
    let (ctx, _, arena) = (unsafe { ctx_and_arena(ctx_ptr) })?;
    if ctx.status != 0 {
        return None;
    }
    if val == DYN_NIL {
        if let Some(d) = default {
            return Some(d);
        }
        let fname = String::from_utf8_lossy(field);
        let _ = raise_dynamic_error(ctx, arena, format!("field '{fname}' missing in date table"));
        return None;
    }
    if let Some(i) = coerce_to_int(arena, val) {
        let delta = match field {
            b"year" => 1900i64,
            b"month" => 1i64,
            _ => 0i64,
        };
        let Some(shifted) = i.checked_sub(delta) else {
            let fname = String::from_utf8_lossy(field);
            let _ = raise_dynamic_error(ctx, arena, format!("field '{fname}' is out-of-bound"));
            return None;
        };
        if i32::try_from(shifted).is_err() {
            let fname = String::from_utf8_lossy(field);
            let _ = raise_dynamic_error(ctx, arena, format!("field '{fname}' is out-of-bound"));
            return None;
        }
        return Some(i);
    }
    let fname = String::from_utf8_lossy(field);
    let _ = raise_dynamic_error(ctx, arena, format!("field '{fname}' is not an integer"));
    None
}

fn write_date_table_fields(ctx_ptr: *mut JitMutatorContext, tbl: u64, dt: CivilDateTime) {
    let fields: [(&[u8], i64); 8] = [
        (b"year", dt.year),
        (b"month", dt.month),
        (b"day", dt.day),
        (b"hour", dt.hour),
        (b"min", dt.min),
        (b"sec", dt.sec),
        (b"wday", dt.wday),
        (b"yday", dt.yday),
    ];
    for (name, num) in fields {
        let (k, v) = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return;
            };
            (arena.alloc_bytes(name), arena.alloc_int(num))
        };
        jit_gen_table_set(ctx_ptr, tbl, k, v);
        // SAFETY: `ctx_ptr` remains valid after table write.
        if unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(ctx, _, _)| ctx.status != 0) {
            return;
        }
    }
    let isdst_k = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return;
        };
        arena.alloc_bytes(b"isdst")
    };
    jit_gen_table_set(ctx_ptr, tbl, isdst_k, DYN_FALSE);
}

/// Evaluate `os.time([table])` using pure-Rust UTC civil-date math (normalizing the input table).
pub(crate) fn eval_os_time(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let Some(&tbl) = args.first().filter(|&&v| v != DYN_NIL) else {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        return arena.alloc_int(current_unix_secs());
    };
    {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if !matches!(decode_tag(tbl), Some((KIND_TABLE, _))) {
            let got = dyn_val_type_name(arena, tbl);
            return raise_dynamic_error(
                ctx,
                arena,
                format!("bad argument #1 to 'time' (table expected, got {got})"),
            );
        }
    }
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
    let out = eval_os_time_table(ctx_ptr, tbl);
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
    out
}

fn eval_os_time_table(ctx_ptr: *mut JitMutatorContext, tbl: u64) -> u64 {
    let Some(year) = read_time_field(ctx_ptr, tbl, b"year", None) else {
        return DYN_NIL;
    };
    let Some(month) = read_time_field(ctx_ptr, tbl, b"month", None) else {
        return DYN_NIL;
    };
    let Some(day) = read_time_field(ctx_ptr, tbl, b"day", None) else {
        return DYN_NIL;
    };
    let Some(hour) = read_time_field(ctx_ptr, tbl, b"hour", Some(12)) else {
        return DYN_NIL;
    };
    let Some(min) = read_time_field(ctx_ptr, tbl, b"min", Some(0)) else {
        return DYN_NIL;
    };
    let Some(sec) = read_time_field(ctx_ptr, tbl, b"sec", Some(0)) else {
        return DYN_NIL;
    };
    {
        let isdst_k = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            arena.alloc_bytes(b"isdst")
        };
        let _ = jit_gen_table_get(ctx_ptr, tbl, isdst_k);
        // SAFETY: `ctx_ptr` remains valid after `isdst` lookup.
        if unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(ctx, _, _)| ctx.status != 0) {
            return DYN_NIL;
        }
    }
    let days = days_from_civil(year, month, day);
    let Some(ts) = days
        .checked_mul(86_400)
        .and_then(|s| s.checked_add(hour.checked_mul(3600)?))
        .and_then(|s| s.checked_add(min.checked_mul(60)?))
        .and_then(|s| s.checked_add(sec))
    else {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        return raise_dynamic_error(
            ctx,
            arena,
            "time result cannot be represented in this installation",
        );
    };
    let norm = civil_from_unix(ts);
    if norm.year.checked_sub(1900).is_none_or(|y| i32::try_from(y).is_err()) {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        return raise_dynamic_error(
            ctx,
            arena,
            "time result cannot be represented in this installation",
        );
    }
    write_date_table_fields(ctx_ptr, tbl, norm);
    // SAFETY: `ctx_ptr` remains valid after normalizing the date table.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    if ctx.status != 0 {
        return DYN_NIL;
    }
    arena.alloc_int(ts)
}

const WEEKDAY_ABBR: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const WEEKDAY_FULL: [&str; 7] =
    ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const MONTH_ABBR: [&str; 12] =
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const MONTH_FULL: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

fn compute_iso_week_number(dt: CivilDateTime, iso_wday: i64) -> i64 {
    let raw_week = (dt.yday - iso_wday + 10) / 7;
    let is_leap = |y: i64| (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let jan1_iso_wday = |y: i64| (days_from_civil(y, 1, 1) + 3).rem_euclid(7) + 1;
    let weeks_in_year = |y: i64| -> i64 {
        let j1 = jan1_iso_wday(y);
        if j1 == 4 || (j1 == 3 && is_leap(y)) {
            53
        } else {
            52
        }
    };
    if raw_week < 1 {
        weeks_in_year(dt.year - 1)
    } else if raw_week > weeks_in_year(dt.year) {
        1
    } else {
        raw_week
    }
}

fn format_strftime_spec(spec: u8, dt: CivilDateTime, out: &mut String) -> Result<(), String> {
    let wd = (dt.wday - 1).clamp(0, 6) as usize;
    let mo = (dt.month - 1).clamp(0, 11) as usize;
    let hour12 = match dt.hour % 12 {
        0 => 12,
        h => h,
    };
    let ampm = if dt.hour < 12 { "AM" } else { "PM" };
    let iso_wday = if dt.wday == 1 { 7 } else { dt.wday - 1 };
    match spec {
        b'%' => out.push('%'),
        b'Y' => {
            let _ = write!(out, "{:04}", dt.year);
        }
        b'y' => {
            let _ = write!(out, "{:02}", dt.year.rem_euclid(100));
        }
        b'C' => {
            let _ = write!(out, "{:02}", dt.year.div_euclid(100));
        }
        b'm' => {
            let _ = write!(out, "{:02}", dt.month);
        }
        b'd' => {
            let _ = write!(out, "{:02}", dt.day);
        }
        b'e' => {
            let _ = write!(out, "{:2}", dt.day);
        }
        b'H' => {
            let _ = write!(out, "{:02}", dt.hour);
        }
        b'I' => {
            let _ = write!(out, "{hour12:02}");
        }
        b'M' => {
            let _ = write!(out, "{:02}", dt.min);
        }
        b'S' => {
            let _ = write!(out, "{:02}", dt.sec);
        }
        b'p' => out.push_str(ampm),
        b'a' => out.push_str(WEEKDAY_ABBR[wd]),
        b'A' => out.push_str(WEEKDAY_FULL[wd]),
        b'b' | b'h' => out.push_str(MONTH_ABBR[mo]),
        b'B' => out.push_str(MONTH_FULL[mo]),
        b'w' => {
            let _ = write!(out, "{}", dt.wday - 1);
        }
        b'u' => {
            let _ = write!(out, "{iso_wday}");
        }
        b'j' => {
            let _ = write!(out, "{:03}", dt.yday);
        }
        b'U' => {
            let week = (dt.yday + 7 - dt.wday) / 7;
            let _ = write!(out, "{week:02}");
        }
        b'W' => {
            let week = (dt.yday + 7 - iso_wday) / 7;
            let _ = write!(out, "{week:02}");
        }
        b'V' => {
            let _ = write!(out, "{:02}", compute_iso_week_number(dt, iso_wday));
        }
        b'F' => {
            let _ = write!(out, "{:04}-{:02}-{:02}", dt.year, dt.month, dt.day);
        }
        b'T' | b'X' => {
            let _ = write!(out, "{:02}:{:02}:{:02}", dt.hour, dt.min, dt.sec);
        }
        b'R' => {
            let _ = write!(out, "{:02}:{:02}", dt.hour, dt.min);
        }
        b'D' | b'x' => {
            let _ = write!(out, "{:02}/{:02}/{:02}", dt.month, dt.day, dt.year.rem_euclid(100));
        }
        b'c' => {
            let _ = write!(
                out,
                "{} {} {:2} {:02}:{:02}:{:02} {:04}",
                WEEKDAY_ABBR[wd], MONTH_ABBR[mo], dt.day, dt.hour, dt.min, dt.sec, dt.year
            );
        }
        b'Z' => out.push_str("UTC"),
        b'z' => out.push_str("+0000"),
        b'n' => out.push('\n'),
        b't' => out.push('\t'),
        other => {
            return Err(format!("invalid conversion specifier '%{}'", char::from(other)));
        }
    }
    Ok(())
}

fn format_strftime(fmt: &[u8], dt: CivilDateTime, max_bytes: usize) -> Result<Vec<u8>, String> {
    let init_cap = fmt.len().saturating_add(16).min(max_bytes.min(4096));
    let mut out = Vec::with_capacity(init_cap);
    let mut piece = String::new();
    let mut i = 0usize;
    while i < fmt.len() {
        if fmt[i] == b'%' {
            if i + 1 >= fmt.len() {
                return Err(String::from("invalid conversion specifier '%'"));
            }
            let (spec, step) = match fmt[i + 1] {
                b'E' => {
                    let Some(&s2) = fmt.get(i + 2) else {
                        return Err(String::from("invalid conversion specifier '%E'"));
                    };
                    if !matches!(s2, b'c' | b'C' | b'x' | b'X' | b'y' | b'Y') {
                        return Err(format!("invalid conversion specifier '%E{}'", char::from(s2)));
                    }
                    (s2, 3usize)
                }
                b'O' => {
                    let Some(&s2) = fmt.get(i + 2) else {
                        return Err(String::from("invalid conversion specifier '%O'"));
                    };
                    if !matches!(
                        s2,
                        b'd' | b'e'
                            | b'H'
                            | b'I'
                            | b'm'
                            | b'M'
                            | b'S'
                            | b'u'
                            | b'U'
                            | b'V'
                            | b'w'
                            | b'W'
                            | b'y'
                    ) {
                        return Err(format!("invalid conversion specifier '%O{}'", char::from(s2)));
                    }
                    (s2, 3usize)
                }
                s1 => (s1, 2usize),
            };
            piece.clear();
            format_strftime_spec(spec, dt, &mut piece)?;
            if out.len().saturating_add(piece.len()) > max_bytes {
                return Err(String::from("not enough memory"));
            }
            out.extend_from_slice(piece.as_bytes());
            i += step;
        } else {
            if out.len() >= max_bytes {
                return Err(String::from("not enough memory"));
            }
            out.push(fmt[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn build_date_table(arena: &mut GeneralHostArena, dt: CivilDateTime) -> u64 {
    let (tid, t_val) = arena.alloc_table();
    if t_val == DYN_NIL {
        return DYN_NIL;
    }
    let fields: [(&[u8], u64); 9] = [
        (b"year", arena.alloc_int(dt.year)),
        (b"month", arena.alloc_int(dt.month)),
        (b"day", arena.alloc_int(dt.day)),
        (b"hour", arena.alloc_int(dt.hour)),
        (b"min", arena.alloc_int(dt.min)),
        (b"sec", arena.alloc_int(dt.sec)),
        (b"wday", arena.alloc_int(dt.wday)),
        (b"yday", arena.alloc_int(dt.yday)),
        (b"isdst", DYN_FALSE),
    ];
    for (name, val) in fields {
        let kv = arena.alloc_bytes(name);
        if let Some((super::super::KIND_STR, sid)) = decode_tag(kv) {
            arena.table_map_set(tid, super::super::JitTableKey::Str(sid), val);
        }
    }
    arena.sync_table_header(tid);
    t_val
}

/// Evaluate `os.date([format [, time]])` using deterministic pure-Rust UTC formatting.
pub(crate) fn eval_os_date(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let fmt_bytes = match args.first().copied() {
        None => b"%c".to_vec(),
        Some(v) if v == DYN_NIL => b"%c".to_vec(),
        Some(_) => {
            let Some(fv) = check_string_arg(ctx, arena, args, 0, "date") else {
                return DYN_NIL;
            };
            format_dyn_val_bytes(arena, fv)
        }
    };
    let ts = match args.get(1).copied() {
        None => current_unix_secs(),
        Some(v) if v == DYN_NIL => current_unix_secs(),
        Some(_) => {
            let Some(t) = check_integer_arg(ctx, arena, args, 1, "date") else {
                return DYN_NIL;
            };
            t
        }
    };
    let body = fmt_bytes.strip_prefix(b"!").unwrap_or(&fmt_bytes);
    // Bound `days = ts / 86_400` so civil calendar year stays inside C `tm_year` (`i32 + 1900`).
    let days_est = ts.div_euclid(86_400);
    if !(-784_355_000_000..=784_355_000_000).contains(&days_est) {
        return raise_dynamic_error(
            ctx,
            arena,
            "date result cannot be represented in this installation",
        );
    }
    let dt = civil_from_unix(ts);
    if dt.year.checked_sub(1900).is_none_or(|y| i32::try_from(y).is_err()) {
        return raise_dynamic_error(
            ctx,
            arena,
            "date result cannot be represented in this installation",
        );
    }
    if body == b"*t" {
        return build_date_table(arena, dt);
    }
    let max_bytes = arena.max_str_bytes().min(arena.remaining_total_bytes());
    match format_strftime(body, dt, max_bytes) {
        Ok(formatted) => arena.alloc_owned_bytes(formatted),
        Err(msg) => raise_dynamic_error(ctx, arena, msg),
    }
}
