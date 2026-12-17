//! Build script compiling the `ops/*.ops` SSOT (IC-A) and committed copy-and-patch
//! stencil manifests into `$OUT_DIR/ops_generated.rs` and `$OUT_DIR/stencils_generated.rs`
//! (`OpCode`, `OP_TABLE`, `ALL_OPS`, `eval_ref`, `smt_term`, `effect_of`, `LOWER_HOLE_TABLE`).
//! Uses only `std`; fails loud (panics) on any parse or validation error, so a malformed op
//! table can never silently compile. (Optional `libz3` is loaded lazily at runtime via
//! `dlopen` / `LoadLibraryExW` in `src/smt.rs`.)

mod build_stencils;
use build_stencils::{emit_stencils_file, hole_offset_map, load_stencils};

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

/// Value types permitted in `.ops` (`inputs`/`output`).
const TYPES: [&str; 4] = ["i32", "f64", "bool", "val"];
/// Effect classes permitted in `.ops` (`effect`), ordered as the effect lattice.
const EFFECTS: [&str; 4] = ["Pure", "ReadsMem", "WritesMem", "MayGC"];
/// Machine-code hole roles permitted in `.ops` (`holes`).
const ROLES: [&str; 1] = ["Immediate"];
/// SSA operand variable names bound by generated `eval_ref` arms, in order.
const VAR_NAMES: [&str; 5] = ["a", "b", "c", "d", "e"];

/// Resolved stencil hole offsets: `lower_key -> (hole_id -> (byte_offset, width))`.
/// Built from the committed stencil manifests and threaded into the op generator
/// so `LOWER_HOLE_TABLE` carries the concrete `HoleDesc::offset` (M1b-2).
type HoleOffsets = BTreeMap<String, BTreeMap<String, (u32, u32)>>;

/// The target architecture the stencil library + generated tables are built for,
/// selected from `CARGO_CFG_TARGET_ARCH`. Stencil bytes, the RET invariant, and
/// the hole-verification shape are all arch-specific; architectures without a
/// committed Tier-1 stencil library (e.g. `riscv64`, `s390x`) use [`Arch::None`]
/// and execute natively via Tier-2 Cranelift.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arch {
    X86_64,
    Aarch64,
    None,
}

impl Arch {
    /// Reads the target arch Cargo exposes to build scripts.
    fn from_env() -> Self {
        let arch = env::var("CARGO_CFG_TARGET_ARCH").expect("CARGO_CFG_TARGET_ARCH not set");
        match arch.as_str() {
            "x86_64" => Arch::X86_64,
            "aarch64" => Arch::Aarch64,
            _ => Arch::None,
        }
    }

    /// Subdirectory of `stencils/` holding this arch's committed manifests.
    fn stencil_subdir(self) -> &'static str {
        match self {
            Arch::X86_64 => "x86_64",
            Arch::Aarch64 => "aarch64",
            Arch::None => "none",
        }
    }

    /// The little-endian bytes of this arch's function-return instruction. The
    /// stencil body is `bytes[..ret_off]`; `bytes[ret_off..]` MUST equal this.
    /// x86-64 `ret` is a single `0xC3`; aarch64 `ret` is the 4-byte `0xD65F03C0`
    /// (little-endian `C0 03 5F D6`).
    fn ret_bytes(self) -> &'static [u8] {
        match self {
            Arch::X86_64 => &[0xC3],
            Arch::Aarch64 => &[0xC0, 0x03, 0x5F, 0xD6],
            Arch::None => &[],
        }
    }
}

fn main() {
    // Always re-run this build script when it changes, independent of features.
    println!("cargo:rerun-if-changed=build.rs");
    // The stencil library + generated op tables are architecture-specific; re-run
    // when the target arch changes so a host build and an aarch64 cross build never
    // reuse each other's generated stencils.
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_ARCH");
    // Parse + verify the committed stencil manifests FIRST: the immediate-hole
    // offsets they carry are what resolves `HoleDesc::offset` in the op tables.
    let arch = Arch::from_env();
    let stencils = load_stencils(arch);
    let hole_offsets = hole_offset_map(&stencils);
    generate_ops(&hole_offsets, arch);
    emit_stencils_file(&stencils, arch);
}

/// Parses every `ops/*.ops` file and emits `$OUT_DIR/ops_generated.rs`.
///
/// `hole_offsets` carries the concrete stencil hole byte offsets (resolved from
/// the committed manifests) used to populate `HoleDesc::offset` (M1b-2).
fn generate_ops(hole_offsets: &HoleOffsets, arch: Arch) {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
    let ops_dir = Path::new(&manifest_dir).join("ops");
    println!("cargo:rerun-if-changed={}", ops_dir.display());

    let mut files: Vec<PathBuf> = fs::read_dir(&ops_dir)
        .unwrap_or_else(|e| panic!("cannot read ops dir {}: {e}", ops_dir.display()))
        .map(|entry| entry.expect("cannot read ops dir entry").path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "ops"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no .ops files found in {}", ops_dir.display());

    let mut ops: Vec<OpDef> = Vec::new();
    let mut seen_names: BTreeSet<String> = BTreeSet::new();
    for path in &files {
        println!("cargo:rerun-if-changed={}", path.display());
        let file = path.display().to_string();
        let src = fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {file}: {e}"));
        let toks = tokenize(&src, &file);
        parse_ops(toks, &file, &mut ops, &mut seen_names);
    }
    assert!(!ops.is_empty(), "no ops declared across {} files", files.len());

    for op in &ops {
        validate(op);
    }

    let generated = emit(&ops, hole_offsets, arch);
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let out_path = Path::new(&out_dir).join("ops_generated.rs");
    fs::write(&out_path, generated)
        .unwrap_or_else(|e| panic!("cannot write {}: {e}", out_path.display()));
}

// ---------------------------------------------------------------------------
// Parsed representation
// ---------------------------------------------------------------------------

/// A machine-code hole declared in an op's `holes` list.
struct Hole {
    id: String,
    width: u32,
    role: String,
}

/// A fully parsed op declaration.
struct OpDef {
    name: String,
    doc: String,
    inputs: Vec<String>,
    output: String,
    effect: String,
    semantics: String,
    smt: String,
    lower: String,
    holes: Vec<Hole>,
    file: String,
    src_line: usize,
}

impl OpDef {
    /// If `semantics` is `@runtime(<helper>)`, returns the helper name.
    fn runtime_helper(&self) -> Option<&str> {
        self.semantics.strip_prefix("@runtime(").and_then(|rest| rest.strip_suffix(')'))
    }

    /// Whether the SMT model is declared `@opaque` (no faithful term).
    fn is_opaque_smt(&self) -> bool {
        self.smt == "@opaque"
    }

    /// Source location for diagnostics.
    fn loc(&self) -> String {
        format!("{}:{}", self.file, self.src_line)
    }
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Debug)]
enum Tok {
    Ident(String),
    Str(String),
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Colon,
    Comma,
}

/// A token annotated with its source line (1-based).
struct Lexed {
    tok: Tok,
    line: usize,
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Tokenizes an `.ops` source. `#` begins a comment to end-of-line; string literals
/// are double-quoted with `\n`, `\t`, `\\`, `\"` escapes. Panics on malformed input.
fn tokenize(src: &str, file: &str) -> Vec<Lexed> {
    let chars: Vec<char> = src.chars().collect();
    let mut toks = Vec::new();
    let mut line = 1usize;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '\n' => {
                line += 1;
                i += 1;
            }
            c if c.is_whitespace() => i += 1,
            '#' => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '{' => {
                toks.push(Lexed { tok: Tok::LBrace, line });
                i += 1;
            }
            '}' => {
                toks.push(Lexed { tok: Tok::RBrace, line });
                i += 1;
            }
            '[' => {
                toks.push(Lexed { tok: Tok::LBracket, line });
                i += 1;
            }
            ']' => {
                toks.push(Lexed { tok: Tok::RBracket, line });
                i += 1;
            }
            ':' => {
                toks.push(Lexed { tok: Tok::Colon, line });
                i += 1;
            }
            ',' => {
                toks.push(Lexed { tok: Tok::Comma, line });
                i += 1;
            }
            '"' => {
                let start_line = line;
                i += 1;
                let mut s = String::new();
                loop {
                    assert!(i < chars.len(), "{file}:{start_line}: unterminated string literal");
                    match chars[i] {
                        '"' => {
                            i += 1;
                            break;
                        }
                        '\n' => panic!("{file}:{start_line}: newline inside string literal"),
                        '\\' => {
                            i += 1;
                            assert!(i < chars.len(), "{file}:{start_line}: unterminated escape");
                            match chars[i] {
                                'n' => s.push('\n'),
                                't' => s.push('\t'),
                                '\\' => s.push('\\'),
                                '"' => s.push('"'),
                                other => {
                                    panic!("{file}:{line}: unsupported escape '\\{other}'")
                                }
                            }
                            i += 1;
                        }
                        ch => {
                            s.push(ch);
                            i += 1;
                        }
                    }
                }
                toks.push(Lexed { tok: Tok::Str(s), line: start_line });
            }
            c if is_ident_char(c) => {
                let start = i;
                while i < chars.len() && is_ident_char(chars[i]) {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                toks.push(Lexed { tok: Tok::Ident(word), line });
            }
            other => panic!("{file}:{line}: unexpected character '{other}'"),
        }
    }
    toks
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

struct Parser<'a> {
    toks: Vec<Lexed>,
    pos: usize,
    file: &'a str,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos).map(|l| &l.tok)
    }

    fn line(&self) -> usize {
        self.toks.get(self.pos).map_or(0, |l| l.line)
    }

    fn expect_ident(&mut self) -> (String, usize) {
        let r = match self.toks.get(self.pos) {
            Some(Lexed { tok: Tok::Ident(s), line }) => (s.clone(), *line),
            Some(l) => panic!("{}:{}: expected identifier, found {:?}", self.file, l.line, l.tok),
            None => panic!("{}: unexpected end of input, expected identifier", self.file),
        };
        self.pos += 1;
        r
    }

    fn expect_str(&mut self) -> String {
        let r = match self.toks.get(self.pos) {
            Some(Lexed { tok: Tok::Str(s), .. }) => s.clone(),
            Some(l) => panic!("{}:{}: expected string, found {:?}", self.file, l.line, l.tok),
            None => panic!("{}: unexpected end of input, expected string", self.file),
        };
        self.pos += 1;
        r
    }

    fn expect(&mut self, want: &Tok) {
        match self.toks.get(self.pos) {
            Some(l) if &l.tok == want => self.pos += 1,
            Some(l) => panic!("{}:{}: expected {:?}, found {:?}", self.file, l.line, want, l.tok),
            None => panic!("{}: unexpected end of input, expected {:?}", self.file, want),
        }
    }
}

/// One parsed field value.
enum FieldVal {
    Text(String),
    TypeList(Vec<String>),
    Word(String),
    Holes(Vec<Hole>),
}

fn parse_ops(toks: Vec<Lexed>, file: &str, out: &mut Vec<OpDef>, seen: &mut BTreeSet<String>) {
    let mut p = Parser { toks, pos: 0, file };
    while p.peek().is_some() {
        let (kw, line) = p.expect_ident();
        assert!(kw == "op", "{file}:{line}: expected 'op', found '{kw}'");
        let (name, name_line) = p.expect_ident();
        assert!(seen.insert(name.clone()), "{file}:{name_line}: duplicate op name '{name}'");
        p.expect(&Tok::LBrace);

        let mut fields: BTreeMap<String, FieldVal> = BTreeMap::new();
        while p.peek() != Some(&Tok::RBrace) {
            let (key, key_line) = p.expect_ident();
            p.expect(&Tok::Colon);
            let val = parse_field_value(&mut p, &key, file);
            assert!(
                fields.insert(key.clone(), val).is_none(),
                "{file}:{key_line}: duplicate field '{key}' in op '{name}'"
            );
        }
        p.expect(&Tok::RBrace);

        out.push(build_opdef(name, name_line, file, &fields));
    }
}

fn parse_field_value(p: &mut Parser, key: &str, file: &str) -> FieldVal {
    match key {
        "doc" | "semantics" | "smt" | "lower" => FieldVal::Text(p.expect_str()),
        "inputs" => FieldVal::TypeList(parse_ident_list(p)),
        "output" | "effect" => FieldVal::Word(p.expect_ident().0),
        "holes" => FieldVal::Holes(parse_holes(p)),
        other => panic!("{file}:{}: unknown field '{other}'", p.line()),
    }
}

fn parse_ident_list(p: &mut Parser) -> Vec<String> {
    p.expect(&Tok::LBracket);
    let mut v = Vec::new();
    if p.peek() != Some(&Tok::RBracket) {
        loop {
            v.push(p.expect_ident().0);
            match p.peek() {
                Some(Tok::Comma) => {
                    p.expect(&Tok::Comma);
                }
                Some(Tok::RBracket) => break,
                _ => panic!("{}:{}: expected ',' or ']' in list", p.file, p.line()),
            }
        }
    }
    p.expect(&Tok::RBracket);
    v
}

fn parse_holes(p: &mut Parser) -> Vec<Hole> {
    p.expect(&Tok::LBracket);
    let mut v = Vec::new();
    if p.peek() != Some(&Tok::RBracket) {
        loop {
            let (id, line) = p.expect_ident();
            p.expect(&Tok::Colon);
            let (width_str, _) = p.expect_ident();
            p.expect(&Tok::Colon);
            let (role, _) = p.expect_ident();
            let width: u32 = width_str.parse().unwrap_or_else(|_| {
                panic!("{}:{line}: hole '{id}' width '{width_str}' is not a u32", p.file)
            });
            v.push(Hole { id, width, role });
            match p.peek() {
                Some(Tok::Comma) => {
                    p.expect(&Tok::Comma);
                }
                Some(Tok::RBracket) => break,
                _ => panic!("{}:{}: expected ',' or ']' in holes", p.file, p.line()),
            }
        }
    }
    p.expect(&Tok::RBracket);
    v
}

fn build_opdef(
    name: String,
    line: usize,
    file: &str,
    fields: &BTreeMap<String, FieldVal>,
) -> OpDef {
    let text = |key: &str| -> String {
        match fields.get(key) {
            Some(FieldVal::Text(s)) => s.clone(),
            _ => panic!("{file}:{line}: op '{name}': missing required string field '{key}'"),
        }
    };
    let word = |key: &str| -> String {
        match fields.get(key) {
            Some(FieldVal::Word(s)) => s.clone(),
            _ => panic!("{file}:{line}: op '{name}': missing required field '{key}'"),
        }
    };
    let inputs = match fields.get("inputs") {
        Some(FieldVal::TypeList(v)) => v.clone(),
        _ => panic!("{file}:{line}: op '{name}': missing required field 'inputs'"),
    };
    let holes = match fields.get("holes") {
        Some(FieldVal::Holes(v)) => v
            .iter()
            .map(|h| Hole { id: h.id.clone(), width: h.width, role: h.role.clone() })
            .collect(),
        None => Vec::new(),
        Some(_) => panic!("{file}:{line}: op '{name}': 'holes' has wrong shape"),
    };

    OpDef {
        doc: text("doc"),
        semantics: text("semantics"),
        smt: text("smt"),
        lower: text("lower"),
        output: word("output"),
        effect: word("effect"),
        inputs,
        holes,
        name,
        file: file.to_string(),
        src_line: line,
    }
}

// ---------------------------------------------------------------------------
// Validation (fail loud)
// ---------------------------------------------------------------------------

fn validate(op: &OpDef) {
    let loc = op.loc();
    let name = &op.name;

    for t in &op.inputs {
        assert!(TYPES.contains(&t.as_str()), "{loc}: op '{name}': unknown input type '{t}'");
    }
    assert!(
        TYPES.contains(&op.output.as_str()),
        "{loc}: op '{name}': unknown output type '{}'",
        op.output
    );
    assert!(
        EFFECTS.contains(&op.effect.as_str()),
        "{loc}: op '{name}': unknown effect '{}'",
        op.effect
    );
    assert!(
        op.inputs.len() <= VAR_NAMES.len(),
        "{loc}: op '{name}': at most {} operands supported",
        VAR_NAMES.len()
    );

    match op.runtime_helper() {
        Some(helper) => {
            assert!(!helper.is_empty(), "{loc}: op '{name}': empty @runtime helper name");
            assert!(
                op.effect != "Pure",
                "{loc}: op '{name}': @runtime op must not be declared Pure"
            );
        }
        None => {
            for t in &op.inputs {
                assert!(
                    matches!(t.as_str(), "i32" | "f64" | "bool" | "val"),
                    "{loc}: op '{name}': pure op input type '{t}' is not evaluable (only i32/f64/bool/val)"
                );
            }
            assert!(
                matches!(op.output.as_str(), "i32" | "f64" | "bool" | "val"),
                "{loc}: op '{name}': pure op output type '{}' is not constructible",
                op.output
            );
        }
    }

    if !op.is_opaque_smt() {
        validate_placeholders(op, &loc);
        if let Some(max_idx) = max_placeholder_index(&op.smt) {
            assert!(
                max_idx < op.inputs.len(),
                "{loc}: op '{name}': smt references operand #{max_idx} but op has {} inputs",
                op.inputs.len()
            );
        }
    }

    for h in &op.holes {
        assert!(
            ROLES.contains(&h.role.as_str()),
            "{loc}: op '{name}': unknown hole role '{}'",
            h.role
        );
        assert!(h.width > 0, "{loc}: op '{name}': hole '{}' width must be > 0", h.id);
    }
}

/// Highest 0-based operand placeholder index (`{a}`=0 .. `{e}`=4) present in `smt`.
fn max_placeholder_index(smt: &str) -> Option<usize> {
    let mut max: Option<usize> = None;
    for (idx, ph) in ["{a}", "{b}", "{c}", "{d}", "{e}"].iter().enumerate() {
        if smt.contains(ph) {
            max = Some(max.map_or(idx, |m| m.max(idx)));
        }
    }
    max
}

/// Rejects any `{...}` placeholder in `smt` that is not `{out}`/`{a}`..`{e}`.
fn validate_placeholders(op: &OpDef, loc: &str) {
    let smt = &op.smt;
    let bytes = smt.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let rel = smt[i..]
                .find('}')
                .unwrap_or_else(|| panic!("{loc}: op '{}': unterminated '{{' in smt", op.name));
            let end = i + rel;
            let inner = &smt[i + 1..end];
            assert!(
                matches!(inner, "out" | "a" | "b" | "c" | "d" | "e"),
                "{loc}: op '{}': unknown smt placeholder '{{{inner}}}'",
                op.name
            );
            i = end + 1;
        } else {
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Code emission
// ---------------------------------------------------------------------------

fn ir_type(t: &str) -> &'static str {
    match t {
        "i32" => "IrType::I32",
        "f64" => "IrType::F64",
        "bool" => "IrType::Bool",
        "val" => "IrType::Val",
        other => panic!("internal: unknown type token '{other}'"),
    }
}

/// Renders the `eval_ref` binding expression that reads operand `#i` (`args[i]`)
/// as a plain, already-typed Rust value of the op's declared input type. `i32`
/// and `f64` reinterpret the scalar slot directly; `bool` goes through the checked
/// `as_bool()` and unwraps — a well-typed operand always carries a bool tag (the
/// vs-Boa/vs-SMT cross-checks and the parallel-tables test only ever feed
/// `JitValue::bool(_)` to a bool-input op), so the `expect` fires only on an
/// internal type-confusion bug, failing LOUD rather than silently misreading.
fn eval_bind(t: &str, i: usize) -> String {
    match t {
        "i32" => format!("args[{i}].as_i32()"),
        "f64" => format!("args[{i}].as_f64()"),
        "bool" => format!("args[{i}].as_bool().expect(\"bool-typed operand\")"),
        "val" => format!("args[{i}]"),
        other => panic!("internal: type '{other}' has no eval binding"),
    }
}

fn ctor(t: &str) -> &'static str {
    match t {
        "i32" => "i32",
        "f64" => "f64",
        "bool" => "bool",
        other => panic!("internal: type '{other}' has no JitValue constructor"),
    }
}

/// Renders `s` as an escaped Rust string literal (via `Debug`).
fn rust_str(s: &str) -> String {
    format!("{s:?}")
}

fn emit(ops: &[OpDef], hole_offsets: &HoleOffsets, arch: Arch) -> String {
    let mut out = String::new();
    out.push_str("// @generated by build.rs from ops/*.ops — DO NOT EDIT.\n");
    out.push_str("// Regenerate by editing ops/*.ops and rebuilding the crate.\n\n");

    emit_ops_semantics_version(ops, &mut out);
    emit_opcode_enum(ops, &mut out);
    emit_all_ops(ops, &mut out);
    emit_op_table(ops, &mut out);
    emit_eval_ref(ops, &mut out);
    emit_smt_term(ops, &mut out);
    emit_effect_of(&mut out);
    emit_lower_hole_table(ops, hole_offsets, arch, &mut out);

    out
}

/// FNV-1a 64-bit hash of `bytes`. Self-contained (no external crate) and fully
/// deterministic across toolchains, so the emitted `OPS_SEMANTICS_VERSION` is a
/// stable function of the `.ops` SSOT content alone.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Emits `OPS_SEMANTICS_VERSION`: a 64-bit digest of the ENTIRE op-semantics
/// surface (name, input/output types, effect, evaluation semantics, SMT term,
/// and lowering key of every op, in declaration order). It changes iff any op's
/// semantics change. The proof cache folds this into every key so a `.ops` edit
/// can never let a stale discharged proof authorize a new (differently-modeled)
/// compilation — the load-bearing "encoding can't silently drift" guard (C4
/// item E). Emitted from build.rs (not computed at runtime) so it is fixed at
/// the exact SSOT the generated `smt_term`/`eval_ref` were built from.
fn emit_ops_semantics_version(ops: &[OpDef], out: &mut String) {
    let mut canonical = String::new();
    for op in ops {
        // A field-delimited, unambiguous serialization; `\u{1f}` (unit separator)
        // and `\u{1e}` (record separator) cannot appear in the identifier/type
        // fields and are escaped by Rust's own string parsing were they in docs,
        // which are intentionally excluded (docs are not semantics).
        let _ = write!(
            canonical,
            "{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1e}",
            op.name,
            op.inputs.join(","),
            op.output,
            op.effect,
            op.semantics,
            op.smt,
            op.lower,
        );
    }
    let version = fnv1a_64(canonical.as_bytes());
    out.push_str(
        "/// 64-bit digest of the entire `ops/*.ops` semantics surface (SSOT).\n\
         /// Folded into every proof-cache key so a changed op model cannot let a\n\
         /// stale discharged proof authorize a new compilation (C4 item E).\n",
    );
    writeln!(out, "pub const OPS_SEMANTICS_VERSION: u64 = {version};\n").unwrap();
}

fn emit_opcode_enum(ops: &[OpDef], out: &mut String) {
    out.push_str("/// Fieldless opcode: exactly one variant per IR op (SSOT: ops/*.ops).\n");
    out.push_str("#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]\n");
    out.push_str("#[repr(u32)]\n");
    out.push_str("pub enum OpCode {\n");
    for op in ops {
        writeln!(out, "    /// {}", op.doc).unwrap();
        writeln!(out, "    {},", op.name).unwrap();
    }
    out.push_str("}\n\n");
}

fn emit_all_ops(ops: &[OpDef], out: &mut String) {
    out.push_str("/// Every opcode in declaration order (index == `OpCode as usize`).\n");
    out.push_str("pub const ALL_OPS: &[OpCode] = &[\n");
    for op in ops {
        writeln!(out, "    OpCode::{},", op.name).unwrap();
    }
    out.push_str("];\n\n");
}

fn emit_op_table(ops: &[OpDef], out: &mut String) {
    out.push_str("/// Static metadata for every op, parallel to `ALL_OPS`.\n");
    out.push_str("pub static OP_TABLE: &[OpMeta] = &[\n");
    for op in ops {
        let name_lit = rust_str(&op.name);
        let doc_lit = rust_str(&op.doc);
        let inputs = op.inputs.iter().map(|t| ir_type(t)).collect::<Vec<_>>().join(", ");
        let output = ir_type(&op.output);
        let lower_lit = rust_str(&op.lower);
        let has_smt = !op.is_opaque_smt();
        let pure_semantics = op.runtime_helper().is_none();
        let effect = &op.effect;
        writeln!(
            out,
            "    OpMeta {{ name: {name_lit}, doc: {doc_lit}, inputs: &[{inputs}], output: {output}, effect: Effect::{effect}, lower: {lower_lit}, has_smt_model: {has_smt}, pure_semantics: {pure_semantics} }},"
        )
        .unwrap();
    }
    out.push_str("];\n\n");
}

fn emit_eval_ref_arm(op: &OpDef, out: &mut String) {
    let name = &op.name;
    if let Some(helper) = op.runtime_helper() {
        writeln!(out, "        OpCode::{name} => {helper}(args),").unwrap();
        return;
    }
    writeln!(out, "        OpCode::{name} => {{").unwrap();
    for (i, ty) in op.inputs.iter().enumerate() {
        let var = VAR_NAMES[i];
        let bind = eval_bind(ty, i);
        writeln!(out, "            let {var} = {bind};").unwrap();
    }
    let sem = &op.semantics;
    if op.output == "val" {
        writeln!(out, "            {sem}").unwrap();
    } else {
        let ctor = ctor(&op.output);
        writeln!(out, "            crate::value::JitValue::{ctor}({sem})").unwrap();
    }
    out.push_str("        }\n");
}

fn emit_eval_ref(ops: &[OpDef], out: &mut String) {
    let chunk_size = 18usize;
    let chunks: Vec<&[OpDef]> = ops.chunks(chunk_size).collect();
    for (idx, chunk) in chunks.iter().enumerate() {
        if idx == 0 {
            out.push_str("/// Reference (oracle) evaluation of an op on already-typed operands.\n");
            out.push_str("pub fn eval_ref(op: OpCode, args: &[JitValue]) -> JitValue {\n");
        } else {
            writeln!(out, "fn eval_ref_part_{idx}(op: OpCode, args: &[JitValue]) -> JitValue {{")
                .unwrap();
        }
        out.push_str("    match op {\n");
        for op in *chunk {
            emit_eval_ref_arm(op, out);
        }
        if idx + 1 < chunks.len() {
            writeln!(out, "        other => eval_ref_part_{}(other, args),", idx + 1).unwrap();
        } else if chunks.len() > 1 {
            out.push_str("        _ => unreachable!(),\n");
        }
        out.push_str("    }\n}\n\n");
    }
}

fn emit_smt_term(ops: &[OpDef], out: &mut String) {
    out.push_str("/// SMT-LIB2 term encoder; `None` for `@opaque` ops (no faithful model).\n");
    out.push_str("pub fn smt_term(op: OpCode, out: &str, args: &[&str]) -> Option<String> {\n");
    out.push_str("    match op {\n");
    for op in ops {
        let name = &op.name;
        if op.is_opaque_smt() {
            writeln!(out, "        OpCode::{name} => None,").unwrap();
        } else {
            let tmpl = rust_str(&op.smt);
            writeln!(out, "        OpCode::{name} => Some(subst({tmpl}, out, args)),").unwrap();
        }
    }
    out.push_str("    }\n}\n\n");
}

fn emit_effect_of(out: &mut String) {
    out.push_str("/// Effect classification of an op (see the `Effect` lattice).\n");
    out.push_str("#[must_use]\n");
    out.push_str("pub fn effect_of(op: OpCode) -> Effect {\n");
    out.push_str("    OP_TABLE[op as usize].effect\n");
    out.push_str("}\n\n");
}

fn emit_lower_hole_table(ops: &[OpDef], hole_offsets: &HoleOffsets, arch: Arch, out: &mut String) {
    out.push_str("/// Per-op machine-code hole descriptors, parallel to `ALL_OPS`.\n");
    out.push_str("/// `offset` is resolved from the committed stencil manifests (M1b-2).\n");
    out.push_str("pub static LOWER_HOLE_TABLE: &[LowerHoleEntry] = &[\n");
    for op in ops {
        let name = &op.name;
        let lower_lit = rust_str(&op.lower);
        let holes = op
            .holes
            .iter()
            .map(|h| {
                let id = rust_str(&h.id);
                let width = h.width;
                let role = &h.role;
                if arch == Arch::None {
                    return format!(
                        "HoleDesc {{ id: {id}, offset: None, width: {width}, role: HoleRole::{role} }}"
                    );
                }
                // Resolve the concrete stencil offset. A declared hole with no
                // matching stencil hole is a fail-loud build error: the op could
                // never be patched, so the tables must not paper over it.
                let per_stencil = hole_offsets.get(&op.lower).unwrap_or_else(|| {
                    panic!(
                        "op {name} declares hole {:?} but stencil {:?} has no holes \
                         (regenerate the stencil manifest)",
                        h.id, op.lower
                    )
                });
                let (offset, stencil_width) = *per_stencil.get(&h.id).unwrap_or_else(|| {
                    panic!(
                        "op {name} declares hole {:?} but stencil {:?} has no such hole \
                         (regenerate the stencil manifest)",
                        h.id, op.lower
                    )
                });
                match arch {
                    // x86-64: the logical immediate is one contiguous slot, so the
                    // stencil hole width must equal the op's declared width.
                    Arch::X86_64 => assert!(
                        stencil_width == width,
                        "op {name} hole {:?} declares width {width} but stencil {:?} carries width {stencil_width}",
                        h.id, op.lower
                    ),
                    // aarch64: the logical immediate is materialized by N 16-bit
                    // MOVZ/MOVK groups (2 bytes each), one stencil hole per group.
                    // Cross-check the group count matches the declared byte width.
                    Arch::Aarch64 => {
                        let groups = per_stencil.len();
                        assert!(
                            width as usize == 2 * groups,
                            "op {name} hole {:?}: declared width {width} != 2*{groups} MOVW groups in stencil {:?}",
                            h.id, op.lower
                        );
                    }
                    Arch::None => unreachable!(),
                }
                format!(
                    "HoleDesc {{ id: {id}, offset: Some({offset}), width: {width}, role: HoleRole::{role} }}"
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            out,
            "    LowerHoleEntry {{ op: OpCode::{name}, lower: {lower_lit}, holes: &[{holes}] }},"
        )
        .unwrap();
    }
    out.push_str("];\n");
}
