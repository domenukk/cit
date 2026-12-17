//! Compile-time `local <alias> = require("<mod_name>")` module expansion with cycle-safe
//! header deduplication, mutual-recursion forward declarations, and first-class module-table
//! synthesis when `<alias>` is passed as a value.

use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::path::Path;

use crate::mutator_jit::JitMutatorError;

const MAX_MODULE_NAME_BYTES: usize = 64;
const MAX_REQUIRE_EXPANSION_PASSES: usize = 16;
/// Maximum preamble/module function count eligible for O(F^2) topological dependency sorting.
const MAX_TOPOSORT_PREAMBLE_FNS: usize = 512;
/// Maximum byte size allowed for a single `require()` module source (`256 KiB`).
pub const MAX_REQUIRE_MODULE_BYTES: u64 = 256 * 1024;
/// Maximum byte size allowed for the combined expanded Lua source (`1 MiB`).
pub const MAX_EXPANDED_SOURCE_BYTES: usize = 1024 * 1024;
const DEFAULT_MOD_TABLE_IDENT: &str = "M";
const RETURN_ENTRY_MARKER: &str = "\nreturn function";

/// Validate that a library module name is a safe `[a-zA-Z0-9_]+` slug with zero path separators.
#[must_use]
pub fn is_safe_lua_module_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_MODULE_NAME_BYTES
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Enforce the 1 MiB `MAX_EXPANDED_SOURCE_BYTES` cap on raw Lua source before lexing/parsing.
pub fn check_lua_source_size(script_source: &str) -> Result<(), JitMutatorError> {
    check_lua_source_bytes_size(script_source.as_bytes())
}

/// Enforce the 1 MiB `MAX_EXPANDED_SOURCE_BYTES` cap on raw Lua source bytes before lexing/parsing.
pub fn check_lua_source_bytes_size(script_bytes: &[u8]) -> Result<(), JitMutatorError> {
    if script_bytes.len() > MAX_EXPANDED_SOURCE_BYTES {
        return Err(JitMutatorError::UnsupportedConstruct(format!(
            "Lua source size ({} bytes) exceeds 1 MiB limit",
            script_bytes.len()
        )));
    }
    Ok(())
}

/// Pre-link `local <alias> = require("<mod_name>")` statements in `script_source` by inlining
/// the referenced library module from `in_memory_libs` or `lib_dir/<mod_name>.lua`.
pub fn expand_lua_requires(
    script_source: &str,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
) -> Result<String, JitMutatorError> {
    check_lua_source_size(script_source)?;
    if !script_source.contains("require") {
        return Ok(script_source.to_string());
    }
    let mut current = script_source.to_string();
    let mut inlined_headers: HashSet<(String, String)> = HashSet::new();
    let mut bound_aliases: Vec<String> = Vec::new();
    for _pass in 0..MAX_REQUIRE_EXPANSION_PASSES {
        if !current.contains("require") {
            break;
        }
        let next = expand_lua_requires_single_pass(
            &current,
            lib_dir,
            in_memory_libs,
            &mut inlined_headers,
            &mut bound_aliases,
        )?;
        if next.len() > MAX_EXPANDED_SOURCE_BYTES {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "expanded Lua source size ({} bytes) exceeds 1 MiB limit",
                next.len()
            )));
        }
        if next == current {
            break;
        }
        current = next;
    }
    if bound_aliases.is_empty() {
        return Ok(current);
    }
    let expanded = toposort_and_synthesize_preamble(&current, &bound_aliases);
    if expanded.len() > MAX_EXPANDED_SOURCE_BYTES {
        return Err(JitMutatorError::UnsupportedConstruct(format!(
            "expanded Lua source size ({} bytes) exceeds 1 MiB limit",
            expanded.len()
        )));
    }
    Ok(expanded)
}

fn match_long_bracket(bytes: &[u8], pos: usize, open: u8) -> Option<(usize, usize)> {
    if bytes.get(pos) != Some(&open) {
        return None;
    }
    let mut eqs = 0usize;
    let mut k = pos + 1;
    while bytes.get(k) == Some(&b'=') {
        eqs += 1;
        k += 1;
    }
    if bytes.get(k) == Some(&open) {
        Some((eqs, k + 1))
    } else {
        None
    }
}

/// Scan `line` updating cross-line Lua long-bracket state (`in_long_eq`) and returning the net
/// `end`-terminated block depth delta (`+1` for `function`/`if`/`do`, `-1` for `end`).
fn scan_lua_line_blocks(line: &str, in_long_eq: &mut Option<usize>) -> i32 {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_quote: Option<u8> = None;
    let mut delta: i32 = 0;
    while i < bytes.len() {
        if let Some(eqs) = *in_long_eq {
            if let Some((close_eqs, next_i)) = match_long_bracket(bytes, i, b']') {
                if close_eqs == eqs {
                    *in_long_eq = None;
                    i = next_i;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        let b = bytes[i];
        if let Some(q) = in_quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_quote = Some(b);
            i += 1;
            continue;
        }
        if b == b'-' && bytes.get(i + 1) == Some(&b'-') {
            if let Some((eqs, next_i)) = match_long_bracket(bytes, i + 2, b'[') {
                *in_long_eq = Some(eqs);
                i = next_i;
                continue;
            }
            break;
        }
        if b == b'[' {
            if let Some((eqs, next_i)) = match_long_bracket(bytes, i, b'[') {
                *in_long_eq = Some(eqs);
                i = next_i;
                continue;
            }
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let prev_dot = start > 0 && bytes[start - 1] == b'.';
            if !prev_dot {
                match &bytes[start..i] {
                    b"function" | b"if" | b"do" => delta += 1,
                    b"end" => delta -= 1,
                    _ => {}
                }
            }
            continue;
        }
        i += 1;
    }
    delta
}

fn strip_lua_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quote: Option<u8> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                in_quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            in_quote = Some(b);
        } else if b == b'-' && bytes.get(i + 1) == Some(&b'-') {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn toposort_and_synthesize_preamble(expanded: &str, bound_aliases: &[String]) -> String {
    let Some(ret_idx) = expanded.rfind(RETURN_ENTRY_MARKER) else {
        return expanded.to_string();
    };
    let preamble = &expanded[..ret_idx];
    let tail = &expanded[ret_idx + 1..];
    let (header_lines, mut items) = split_preamble_headers_and_functions(preamble);
    for alias in bound_aliases {
        let used_free = super::free_alias::source_references_free_module_alias(expanded, alias)
            .unwrap_or_else(|| contains_ident_token(expanded, alias, true));
        if !used_free
            || preamble_defines_local_ident(preamble, alias)
            || items.iter().any(|(n, _)| n == alias)
        {
            continue;
        }
        let members = collect_prefixed_module_members(preamble, alias);
        let entries: Vec<String> =
            members.into_iter().map(|m| format!("{m} = {alias}__{m}")).collect();
        items.push((alias.clone(), format!("local {alias} = {{ {} }}", entries.join(", "))));
    }
    if items.is_empty() {
        return expanded.to_string();
    }
    let ordered_items = order_functions_with_cycle_forwards(items);
    let mut out_parts: Vec<String> =
        Vec::with_capacity(header_lines.len() + ordered_items.len() + 2);
    if !header_lines.is_empty() {
        out_parts.push(header_lines.join("\n"));
    }
    out_parts.extend(ordered_items);
    out_parts.push(tail.to_string());
    out_parts.join("\n")
}

fn split_preamble_headers_and_functions(preamble: &str) -> (Vec<&str>, Vec<(String, String)>) {
    let mut header_lines: Vec<&str> = Vec::new();
    let mut fns: Vec<(String, String)> = Vec::new();
    let mut cur_fn: Option<(String, Vec<&str>, i32)> = None;
    let mut in_long_eq: Option<usize> = None;
    for line in preamble.lines() {
        let was_in_long = in_long_eq.is_some();
        let delta = scan_lua_line_blocks(line, &mut in_long_eq);
        if cur_fn.is_none() {
            if !was_in_long {
                if let Some(rest) = line.strip_prefix("local function ") {
                    if let Some((raw_name, _)) = rest.split_once('(') {
                        let fname = raw_name.trim();
                        if !fname.is_empty() {
                            if delta <= 0 {
                                if !fns.iter().any(|(n, _)| n == fname) {
                                    fns.push((fname.to_string(), line.to_string()));
                                }
                            } else {
                                cur_fn = Some((fname.to_string(), vec![line], delta));
                            }
                            continue;
                        }
                    }
                }
            }
            header_lines.push(line);
        } else if let Some((fname, mut lines, depth)) = cur_fn.take() {
            lines.push(line);
            let next_depth = depth + delta;
            if next_depth <= 0 {
                if !fns.iter().any(|(n, _)| n == &fname) {
                    fns.push((fname, lines.join("\n")));
                }
            } else {
                cur_fn = Some((fname, lines, next_depth));
            }
        }
    }
    if let Some((fname, lines, _)) = cur_fn {
        if !fns.iter().any(|(n, _)| n == &fname) {
            fns.push((fname, lines.join("\n")));
        }
    }
    (header_lines, fns)
}

fn order_functions_with_cycle_forwards(fns: Vec<(String, String)>) -> Vec<String> {
    if fns.len() > MAX_TOPOSORT_PREAMBLE_FNS {
        return fns.into_iter().map(|(_, text)| text).collect();
    }
    let mut emitted = vec![false; fns.len()];
    let mut ordered: Vec<(String, String)> = Vec::with_capacity(fns.len());
    for _ in 0..fns.len() {
        let next_idx = (0..fns.len())
            .find(|&i| {
                !emitted[i]
                    && (0..fns.len()).all(|j| {
                        i == j || emitted[j] || !contains_ident_token(&fns[i].1, &fns[j].0, true)
                    })
            })
            .or_else(|| (0..fns.len()).find(|&i| !emitted[i]));
        let Some(idx) = next_idx else { break };
        emitted[idx] = true;
        ordered.push(fns[idx].clone());
    }
    let mut forward_needed: Vec<String> = Vec::new();
    let mut forward_set: HashSet<String> = HashSet::new();
    for i in 0..ordered.len() {
        for j in (i + 1)..ordered.len() {
            if contains_ident_token(&ordered[i].1, &ordered[j].0, true)
                && forward_set.insert(ordered[j].0.clone())
            {
                forward_needed.push(ordered[j].0.clone());
            }
        }
    }
    let mut out = Vec::with_capacity(ordered.len() + 1);
    if !forward_needed.is_empty() {
        out.push(format!("local {}", forward_needed.join(", ")));
    }
    for (fname, ftext) in ordered {
        if forward_set.contains(&fname) {
            let fn_needle = format!("local function {fname}(");
            let local_needle = format!("local {fname} = ");
            if ftext.starts_with(&fn_needle) {
                out.push(ftext.replacen(&fn_needle, &format!("{fname} = function("), 1));
            } else if ftext.starts_with(&local_needle) {
                out.push(ftext.replacen(&local_needle, &format!("{fname} = "), 1));
            } else {
                out.push(ftext);
            }
        } else {
            out.push(ftext);
        }
    }
    out
}

fn expand_lua_requires_single_pass(
    script_source: &str,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
    inlined_headers: &mut HashSet<(String, String)>,
    bound_aliases: &mut Vec<String>,
) -> Result<String, JitMutatorError> {
    let loaded_mods = collect_loaded_modules_for_pass(script_source, lib_dir, in_memory_libs)?;
    if loaded_mods.is_empty() {
        return Ok(script_source.to_string());
    }
    let mut bindings: Vec<(String, String)> = Vec::new();
    let mut seen_aliases: HashSet<String> = HashSet::new();
    let mut hoisted_lines: Vec<String> = Vec::with_capacity(loaded_mods.len());
    let mut body_lines: Vec<String> = Vec::with_capacity(64);
    let mut in_long_eq: Option<usize> = None;
    for line in script_source.lines() {
        let was_in_long = in_long_eq.is_some();
        let _ = scan_lua_line_blocks(line, &mut in_long_eq);
        if was_in_long || parse_local_require_line(line).is_none() {
            body_lines.push(line.to_string());
        }
    }
    let stripped_caller_source = body_lines.join("\n");

    for (alias, mod_name, lib_src) in &loaded_mods {
        if !bound_aliases.iter().any(|a| a == alias) {
            bound_aliases.push(alias.clone());
        }
        if seen_aliases.insert(alias.clone()) {
            let mut peer_chunks: Vec<String> = Vec::with_capacity(loaded_mods.len());
            peer_chunks.push(stripped_caller_source.clone());
            for (_, other_mod, other_src) in &loaded_mods {
                if other_mod != mod_name {
                    let filtered: Vec<&str> = other_src
                        .lines()
                        .filter(|oline| parse_local_require_line(oline).is_none())
                        .collect();
                    peer_chunks.push(filtered.join("\n"));
                }
            }
            let emit_header = inlined_headers.insert((alias.clone(), mod_name.clone()));
            let expanded = inline_module_source_for_alias(
                lib_src,
                alias,
                (&peer_chunks, &stripped_caller_source),
                emit_header,
            )?;
            if !expanded.trim().is_empty() {
                hoisted_lines.push(expanded);
            }
            bindings.push((alias.clone(), mod_name.clone()));
        }
    }

    hoisted_lines.extend(body_lines);
    let mut joined = hoisted_lines.join("\n");
    for (alias, _) in &bindings {
        joined = replace_module_field_access(&joined, alias, &format!("{alias}__"));
    }
    Ok(joined)
}

fn load_module_file_bounded(dir: &Path, mod_name: &str) -> Result<String, JitMutatorError> {
    let path = dir.join(format!("{mod_name}.lua"));
    let sym_meta = std::fs::symlink_metadata(&path).map_err(|err| {
        JitMutatorError::UnsupportedConstruct(format!(
            "failed to stat Lua library 'lib/{mod_name}.lua': {err}"
        ))
    })?;
    if sym_meta.file_type().is_symlink() || !sym_meta.file_type().is_file() {
        return Err(JitMutatorError::UnsupportedConstruct(format!(
            "Lua library 'lib/{mod_name}.lua' must be a regular non-symlink file"
        )));
    }
    let canon_dir = std::fs::canonicalize(dir).map_err(|err| {
        JitMutatorError::UnsupportedConstruct(format!(
            "failed to canonicalize Lua library dir: {err}"
        ))
    })?;
    let canon_path = std::fs::canonicalize(&path).map_err(|err| {
        JitMutatorError::UnsupportedConstruct(format!(
            "failed to canonicalize Lua library 'lib/{mod_name}.lua': {err}"
        ))
    })?;
    if !canon_path.starts_with(&canon_dir) {
        return Err(JitMutatorError::UnsupportedConstruct(format!(
            "Lua library 'lib/{mod_name}.lua' escapes module directory"
        )));
    }
    let file = std::fs::File::open(&canon_path).map_err(|err| {
        JitMutatorError::UnsupportedConstruct(format!(
            "failed to open Lua library 'lib/{mod_name}.lua': {err}"
        ))
    })?;
    let mut buf = Vec::new();
    file.take(MAX_REQUIRE_MODULE_BYTES + 1).read_to_end(&mut buf).map_err(|err| {
        JitMutatorError::UnsupportedConstruct(format!(
            "failed to read Lua library 'lib/{mod_name}.lua': {err}"
        ))
    })?;
    if buf.len() as u64 > MAX_REQUIRE_MODULE_BYTES {
        return Err(JitMutatorError::UnsupportedConstruct(format!(
            "Lua library 'lib/{mod_name}.lua' ({} bytes) exceeds 256 KiB limit",
            buf.len()
        )));
    }
    String::from_utf8(buf).map_err(|err| {
        JitMutatorError::UnsupportedConstruct(format!(
            "Lua library 'lib/{mod_name}.lua' is not valid UTF-8: {err}"
        ))
    })
}

fn collect_loaded_modules_for_pass(
    script_source: &str,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
) -> Result<Vec<(String, String, String)>, JitMutatorError> {
    let mut loaded_mods: Vec<(String, String, String)> = Vec::new();
    let mut in_long_eq: Option<usize> = None;
    for line in script_source.lines() {
        let was_in_long = in_long_eq.is_some();
        let _ = scan_lua_line_blocks(line, &mut in_long_eq);
        if was_in_long {
            continue;
        }
        let Some((alias, mod_name)) = parse_local_require_line(line) else {
            continue;
        };
        if !is_safe_lua_module_name(&mod_name) {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "invalid Lua library module name '{mod_name}'"
            )));
        }
        if loaded_mods.iter().any(|(a, m, _)| a == &alias && m == &mod_name) {
            continue;
        }
        let lib_src = if let Some(src) = in_memory_libs.get(&mod_name) {
            if src.len() as u64 > MAX_REQUIRE_MODULE_BYTES {
                return Err(JitMutatorError::UnsupportedConstruct(format!(
                    "Lua library '{mod_name}' ({} bytes) exceeds 256 KiB limit",
                    src.len()
                )));
            }
            src.clone()
        } else if let Some(dir) = lib_dir {
            load_module_file_bounded(dir, &mod_name)?
        } else {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "Lua library '{mod_name}' not found in configured Lua module search path"
            )));
        };
        loaded_mods.push((alias, mod_name, lib_src));
    }
    Ok(loaded_mods)
}

fn parse_local_require_line(line: &str) -> Option<(String, String)> {
    let trimmed = strip_lua_line_comment(line).trim().trim_end_matches(';').trim();
    let rest = trimmed.strip_prefix("local ")?.trim_start();
    let eq_pos = rest.find('=')?;
    let alias = rest[..eq_pos].trim();
    if !is_safe_lua_module_name(alias) {
        return None;
    }
    let rhs = rest[eq_pos + 1..].trim();
    let req_arg = rhs.strip_prefix("require")?.trim();
    let inner =
        if let Some(p) = req_arg.strip_prefix('(') { p.strip_suffix(')')?.trim() } else { req_arg };
    let unquoted = inner
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| inner.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))?;
    let clean_mod =
        unquoted.strip_prefix("lib.").or_else(|| unquoted.strip_prefix("lib/")).unwrap_or(unquoted);
    Some((alias.to_string(), clean_mod.to_string()))
}

fn inline_module_source_for_alias(
    lib_src: &str,
    alias: &str,
    ctx_pair: (&[String], &str),
    emit_preamble_header: bool,
) -> Result<String, JitMutatorError> {
    let (caller_chunks, existing_source) = ctx_pair;
    let (mod_var, body_lines) = strip_module_return_tail(lib_src);
    let empty_table_decl_1 = format!("local {mod_var} = {{}}");
    let empty_table_decl_2 = format!("local {mod_var}={{}}");
    let fn_prefix = format!("function {mod_var}.");
    let mod_dot = format!("{mod_var}.");
    let mut declared_consts: HashSet<String> = HashSet::new();
    let mut preamble_lines: Vec<String> = Vec::with_capacity(body_lines.len());
    let mut fns: Vec<(String, String, bool)> = Vec::new();
    let mut cur_fn: Option<(String, Vec<String>, bool, i32)> = None;
    let mut in_long_eq: Option<usize> = None;
    for line in body_lines {
        let was_in_long = in_long_eq.is_some();
        let delta = scan_lua_line_blocks(line, &mut in_long_eq);
        let trimmed = strip_lua_line_comment(line).trim().trim_end_matches(';').trim();
        if !was_in_long
            && cur_fn.is_none()
            && (trimmed == empty_table_decl_1 || trimmed == empty_table_decl_2)
        {
            continue;
        }
        let replaced_fn = line.replace(&fn_prefix, &format!("local function {alias}__"));
        if cur_fn.is_none() {
            let exported_fn = (!was_in_long).then(|| line.strip_prefix(&fn_prefix)).flatten();
            let is_exported = exported_fn.is_some();
            if let Some((fn_name, _)) = exported_fn
                .or_else(|| (!was_in_long).then(|| line.strip_prefix("local function ")).flatten())
                .and_then(|r| r.split_once('('))
                .filter(|(n, _)| !n.trim().is_empty())
            {
                if delta <= 0 {
                    fns.push((fn_name.trim().to_string(), replaced_fn, is_exported));
                } else {
                    cur_fn =
                        Some((fn_name.trim().to_string(), vec![replaced_fn], is_exported, delta));
                }
            } else if !was_in_long {
                if let Some(rest) = replaced_fn.strip_prefix(&mod_dot) {
                    if let Some((raw_field, rhs)) = rest.split_once('=') {
                        let field = raw_field.trim();
                        if is_safe_lua_module_name(field)
                            && !rhs.starts_with('=')
                            && declared_consts.insert(field.to_string())
                        {
                            preamble_lines.push(format!("local {alias}__{rest}"));
                            continue;
                        }
                    }
                }
                preamble_lines.push(replaced_fn);
            } else {
                preamble_lines.push(replaced_fn);
            }
        } else if let Some((name, mut lines, is_exported, depth)) = cur_fn.take() {
            lines.push(replaced_fn);
            let next_depth = depth + delta;
            if next_depth <= 0 {
                fns.push((name, lines.join("\n"), is_exported));
            } else {
                cur_fn = Some((name, lines, is_exported, next_depth));
            }
        }
    }
    if let Some((name, lines, is_exported, _)) = cur_fn {
        fns.push((name, lines.join("\n"), is_exported));
    }
    let reachable =
        compute_reachable_module_fns(&fns, &preamble_lines, &mod_var, alias, caller_chunks);
    let mut out_lines = if emit_preamble_header { preamble_lines } else { Vec::new() };
    append_ordered_reachable_fns(
        &fns,
        &reachable,
        (&mod_var, alias, existing_source),
        &mut out_lines,
    );
    let joined = out_lines.join("\n");
    Ok(replace_module_field_access(&joined, &mod_var, &format!("{alias}__")))
}

fn strip_module_return_tail(lib_src: &str) -> (String, Vec<&str>) {
    let mut mod_var = String::from(DEFAULT_MOD_TABLE_IDENT);
    let mut body_lines: Vec<&str> = lib_src.lines().collect();
    while body_lines.last().is_some_and(|l| strip_lua_line_comment(l).trim().is_empty()) {
        body_lines.pop();
    }
    if let Some(last_line) = body_lines.last() {
        let trimmed = strip_lua_line_comment(last_line).trim().trim_end_matches(';').trim();
        if let Some(ret_target) = trimmed.strip_prefix("return ") {
            let candidate = ret_target.trim();
            if is_safe_lua_module_name(candidate) {
                mod_var = candidate.to_string();
                body_lines.pop();
            }
        }
    }
    (mod_var, body_lines)
}

fn append_ordered_reachable_fns(
    fns: &[(String, String, bool)],
    reachable: &[bool],
    names_ctx: (&str, &str, &str),
    out_lines: &mut Vec<String>,
) {
    let (mod_var, alias, existing_source) = names_ctx;
    let mut emitted: Vec<bool> = reachable.iter().map(|&r| !r).collect();
    for _ in 0..fns.len() {
        let next_idx = (0..fns.len())
            .find(|&i| {
                !emitted[i]
                    && (0..fns.len()).all(|j| {
                        i == j
                            || emitted[j]
                            || !fns[i].1.contains(&format!("{mod_var}.{}(", fns[j].0))
                    })
            })
            .or_else(|| (0..fns.len()).find(|&i| !emitted[i]));
        let Some(idx) = next_idx else { break };
        emitted[idx] = true;
        let fn_decl = format!("local function {alias}__{}(", fns[idx].0);
        let fn_assign = format!("{alias}__{} = function(", fns[idx].0);
        if !existing_source.contains(&fn_decl) && !existing_source.contains(&fn_assign) {
            out_lines.push(fns[idx].1.clone());
        }
    }
}

fn preamble_defines_local_ident(preamble: &str, alias: &str) -> bool {
    let decl_eq = format!("local {alias} =");
    let decl_fn = format!("local function {alias}(");
    preamble.lines().any(|l| {
        let t = strip_lua_line_comment(l).trim();
        t.starts_with(&decl_eq) || t.starts_with(&decl_fn)
    })
}

fn collect_prefixed_module_members(preamble: &str, alias: &str) -> Vec<String> {
    let prefix = format!("{alias}__");
    let fn_prefix = format!("local function {prefix}");
    let local_prefix = format!("local {prefix}");
    let mut members: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for line in preamble.lines() {
        let t = strip_lua_line_comment(line).trim();
        let candidate = if let Some(rest) = t.strip_prefix(&fn_prefix) {
            rest.split_once('(').map(|(m, _)| m.trim())
        } else if let Some(rest) = t.strip_prefix(&local_prefix) {
            rest.split_once('=').map(|(m, _)| m.trim())
        } else if let Some(rest) = t.strip_prefix(&prefix) {
            rest.split_once('=').map(|(m, _)| m.trim())
        } else {
            None
        };
        if let Some(member) = candidate {
            if is_safe_lua_module_name(member) && seen.insert(member.to_string()) {
                members.push(member.to_string());
            }
        }
    }
    members
}

fn contains_ident_token(haystack: &str, token: &str, disallow_dot_prefix: bool) -> bool {
    let bytes = haystack.as_bytes();
    let tb = token.as_bytes();
    if bytes.len() < tb.len() || tb.is_empty() {
        return false;
    }
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(end) = scan_verbatim_lua_span(bytes, i) {
            i = end;
            continue;
        }
        if i + tb.len() <= bytes.len() && &bytes[i..i + tb.len()] == tb {
            let prev_ok = i == 0 || {
                let p = bytes[i - 1];
                !p.is_ascii_alphanumeric() && p != b'_' && (!disallow_dot_prefix || p != b'.')
            };
            let end = i + tb.len();
            let next_ok = end == bytes.len() || {
                let n = bytes[end];
                !n.is_ascii_alphanumeric() && n != b'_'
            };
            if prev_ok && next_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn compute_reachable_module_fns(
    fns: &[(String, String, bool)],
    preamble: &[String],
    mod_var: &str,
    alias: &str,
    caller_chunks: &[String],
) -> Vec<bool> {
    if fns.len() > MAX_TOPOSORT_PREAMBLE_FNS {
        return vec![true; fns.len()];
    }
    let mut reachable = vec![false; fns.len()];
    let mut any_root = false;
    let alias_used_as_value = super::free_alias::chunks_reference_free_module_alias(
        caller_chunks.iter().map(String::as_str),
        alias,
        true,
    )
    .unwrap_or_else(|| {
        caller_chunks.iter().any(|chunk| {
            let without_dots = replace_module_field_access(chunk, alias, &format!("{alias}__"));
            contains_ident_token(&without_dots, alias, true)
        })
    });
    for (i, (fname, _, is_exported)) in fns.iter().enumerate() {
        if alias_used_as_value && *is_exported {
            reachable[i] = true;
            any_root = true;
            continue;
        }
        let dot_call = format!("{alias}.{fname}");
        let under_call = format!("{alias}__{fname}");
        let mod_call = format!("{mod_var}.{fname}");
        if caller_chunks.iter().any(|c| {
            contains_ident_token(c, &dot_call, true) || contains_ident_token(c, &under_call, true)
        }) || preamble.iter().any(|l| {
            contains_ident_token(l, &mod_call, true) || contains_ident_token(l, &under_call, true)
        }) {
            reachable[i] = true;
            any_root = true;
        }
    }
    if !any_root {
        return vec![true; fns.len()];
    }
    loop {
        let mut changed = false;
        for i in 0..fns.len() {
            if !reachable[i] {
                continue;
            }
            for j in 0..fns.len() {
                if !reachable[j] {
                    let fname_j = &fns[j].0;
                    let mod_call = format!("{mod_var}.{fname_j}");
                    let under_call = format!("{alias}__{fname_j}");
                    if contains_ident_token(&fns[i].1, &mod_call, true)
                        || contains_ident_token(&fns[i].1, &under_call, true)
                        || contains_ident_token(&fns[i].1, fname_j, true)
                    {
                        reachable[j] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    reachable
}

fn scan_verbatim_lua_span(bytes: &[u8], i: usize) -> Option<usize> {
    if bytes.get(i) == Some(&b'-') && bytes.get(i + 1) == Some(&b'-') {
        if let Some(end) = scan_long_bracket_end(bytes, i + 2) {
            return Some(end);
        }
        let mut k = i + 2;
        while k < bytes.len() && bytes[k] != b'\n' {
            k += 1;
        }
        return Some(k);
    }
    if matches!(bytes.get(i), Some(b'"' | b'\'')) {
        let q = bytes[i];
        let mut k = i + 1;
        while k < bytes.len() {
            if bytes[k] == b'\\' {
                k = (k + 2).min(bytes.len());
            } else if bytes[k] == q {
                return Some(k + 1);
            } else {
                k += 1;
            }
        }
        return Some(bytes.len());
    }
    scan_long_bracket_end(bytes, i)
}

fn scan_long_bracket_end(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'[') {
        return None;
    }
    let mut k = start + 1;
    while bytes.get(k) == Some(&b'=') {
        k += 1;
    }
    if bytes.get(k) != Some(&b'[') {
        return None;
    }
    let eq_len = k - (start + 1);
    let mut p = k + 1;
    while p < bytes.len() {
        if bytes[p] == b']'
            && p + 1 + eq_len < bytes.len()
            && bytes[p + 1..p + 1 + eq_len].iter().all(|&c| c == b'=')
            && bytes[p + 1 + eq_len] == b']'
        {
            return Some(p + 2 + eq_len);
        }
        p += 1;
    }
    Some(bytes.len())
}

pub(super) fn replace_module_field_access(
    src: &str,
    table_ident: &str,
    replacement_prefix: &str,
) -> String {
    let needle = format!("{table_ident}.");
    let bytes = src.as_bytes();
    let n_bytes = needle.as_bytes();
    if bytes.len() < n_bytes.len() {
        return src.to_string();
    }
    let mut out = String::with_capacity(src.len() + 32);
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(end) = scan_verbatim_lua_span(bytes, i) {
            out.push_str(&src[i..end]);
            i = end;
            continue;
        }
        if i + n_bytes.len() < bytes.len() && &bytes[i..i + n_bytes.len()] == n_bytes {
            let prev_ok = i == 0
                || !(bytes[i - 1].is_ascii_alphanumeric()
                    || bytes[i - 1] == b'_'
                    || bytes[i - 1] == b'.');
            let next_b = bytes[i + n_bytes.len()];
            let next_ok = next_b.is_ascii_alphabetic() || next_b == b'_';
            if prev_ok && next_ok {
                out.push_str(replacement_prefix);
                i += n_bytes.len();
                continue;
            }
        }
        if let Some(ch) = src[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}
