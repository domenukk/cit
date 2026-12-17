use super::*;

// ---------------------------------------------------------------------------
// Stencil manifests (IC-E): verify + emit `$OUT_DIR/stencils_generated.rs`.
//
// The COMPILED stencil bytes live in `stencils/x86_64/*.stencils`, generated
// offline by the matching `gen_*.sh` scripts from the `*.c` sources:
//   * patchfree.stencils / patchfree.c — patch-free ops (no immediate holes),
//   * patch.stencils / patch.c         — immediate-hole ops (M1b-2 constants).
// This step is HERMETIC and std-only: it never invokes a compiler. It verifies
// each committed manifest and lowers them into a single `STENCILS` table the
// x86-64 backend `include!`s. Any drift fails the build loud.
// ---------------------------------------------------------------------------

/// Parses + verifies every committed x86-64 stencil manifest (patch-free and
/// immediate-hole), returning the combined, deduplicated stencil set.
pub(super) fn load_stencils(arch: Arch) -> Vec<StencilDef> {
    if arch == Arch::None {
        return Vec::new();
    }
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
    let stencil_dir = Path::new(&manifest_dir).join("stencils").join(arch.stencil_subdir());

    let mut stencils: Vec<StencilDef> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for stem in ["patchfree", "patch"] {
        for s in load_one_manifest(&stencil_dir, stem, arch) {
            assert!(
                seen.insert(s.name.clone()),
                "duplicate stencil name {:?} across manifests",
                s.name
            );
            stencils.push(s);
        }
    }
    assert!(!stencils.is_empty(), "no stencils in {}", stencil_dir.display());
    stencils
}

/// Parses + verifies one manifest (`<stem>.stencils` against `<stem>.c`).
fn load_one_manifest(stencil_dir: &Path, stem: &str, arch: Arch) -> Vec<StencilDef> {
    let manifest_path = stencil_dir.join(format!("{stem}.stencils"));
    let source_path = stencil_dir.join(format!("{stem}.c"));
    println!("cargo:rerun-if-changed={}", manifest_path.display());
    println!("cargo:rerun-if-changed={}", source_path.display());

    let manifest = fs::read_to_string(&manifest_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", manifest_path.display()));
    let source = fs::read(&source_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", source_path.display()));

    let mut declared_source_crc: Option<u32> = None;
    let mut stencils: Vec<StencilDef> = Vec::new();

    for (lineno, raw) in manifest.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let kind = it.next().expect("non-empty line has a first token");
        match kind {
            "version" | "clang" | "flags" => {} // provenance metadata; not parsed here
            "source_crc32" => {
                let hex = it.next().unwrap_or_else(|| {
                    panic!("{}:{}: source_crc32 missing value", manifest_path.display(), lineno + 1)
                });
                declared_source_crc = Some(parse_hex_u32(hex, &manifest_path, lineno + 1));
            }
            "stencil" => {
                stencils.push(parse_manifest_stencil_line(
                    &mut it,
                    stem,
                    arch,
                    &manifest_path,
                    lineno + 1,
                ));
            }
            other => panic!(
                "{}:{}: unknown manifest directive {other:?}",
                manifest_path.display(),
                lineno + 1
            ),
        }
    }

    // Source integrity: the manifest must have been generated from THIS source.
    let declared = declared_source_crc
        .unwrap_or_else(|| panic!("{}: missing source_crc32 line", manifest_path.display()));
    let actual_source = crc32(&source);
    assert!(
        declared == actual_source,
        "{}: source_crc32 {declared:08x} != crc32({stem}.c) {actual_source:08x} — \
         {stem}.c changed; regenerate {stem}.stencils via gen_{stem}_stencils.sh",
        manifest_path.display()
    );
    assert!(!stencils.is_empty(), "no stencils in {}", manifest_path.display());
    stencils
}

fn parse_manifest_stencil_line(
    it: &mut std::str::SplitWhitespace<'_>,
    stem: &str,
    arch: Arch,
    manifest_path: &Path,
    lineno: usize,
) -> StencilDef {
    let name = it
        .next()
        .unwrap_or_else(|| panic!("{}:{lineno}: stencil missing name", manifest_path.display()))
        .to_string();
    let ret_off: usize = it.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| {
        panic!("{}:{lineno}: stencil {name} missing/invalid ret_off", manifest_path.display())
    });
    let crc = parse_hex_u32(
        it.next().unwrap_or_else(|| {
            panic!("{}:{lineno}: stencil {name} missing crc32", manifest_path.display())
        }),
        manifest_path,
        lineno,
    );
    let bytes = hex_decode(
        it.next().unwrap_or_else(|| {
            panic!("{}:{lineno}: stencil {name} missing bytes", manifest_path.display())
        }),
        manifest_path,
        lineno,
    );

    let holes = match it.next() {
        None => Vec::new(),
        Some(tok) => {
            let spec = tok.strip_prefix("holes=").unwrap_or_else(|| {
                panic!(
                    "{}:{lineno}: stencil {name} unexpected token {tok:?}",
                    manifest_path.display()
                )
            });
            parse_stencil_holes(spec, &name, manifest_path, lineno)
        }
    };
    assert!(
        it.next().is_none(),
        "{}:{lineno}: stencil {name} has trailing tokens",
        manifest_path.display()
    );

    let actual = crc32(&bytes);
    assert!(
        actual == crc,
        "stencil {name}: CRC32 mismatch (manifest {crc:08x} != actual {actual:08x}) — \
         regenerate {stem}.stencils via gen_{stem}_stencils.sh"
    );
    assert!(!bytes.is_empty(), "stencil {name}: empty bytes");
    let ret = arch.ret_bytes();
    assert!(
        bytes.len() >= ret.len() && ret_off == bytes.len() - ret.len(),
        "stencil {name}: ret_off {ret_off} must be body length {}",
        bytes.len().saturating_sub(ret.len())
    );
    assert!(
        &bytes[ret_off..] == ret,
        "stencil {name}: bytes at ret_off must be the {} RET {:02x?}, got {:02x?}",
        arch.stencil_subdir(),
        ret,
        &bytes[ret_off..]
    );
    verify_stencil_holes(&name, stem, arch, &bytes, ret_off, &holes);
    StencilDef { name, bytes, ret_off, holes }
}

fn verify_stencil_holes(
    name: &str,
    stem: &str,
    arch: Arch,
    bytes: &[u8],
    ret_off: usize,
    holes: &[StencilHole],
) {
    for h in holes {
        let start = h.offset as usize;
        let end = start + h.width as usize;
        assert!(h.width > 0, "stencil {name}: hole {:?} has zero width", h.id);
        assert!(
            end <= ret_off,
            "stencil {name}: hole {:?} [{start}..{end}) escapes body [..{ret_off})",
            h.id
        );
        match arch {
            Arch::X86_64 => assert!(
                bytes[start..end].iter().all(|&b| b == 0),
                "stencil {name}: hole {:?} slot [{start}..{end}) is not an all-zero \
                 (unpatched) immediate — regenerate {stem}.stencils",
                h.id
            ),
            Arch::Aarch64 => {
                assert!(
                    h.width == 4,
                    "stencil {name}: aarch64 MOVW hole {:?} must be a 4-byte word, got width {}",
                    h.id,
                    h.width
                );
                let word = u32::from_le_bytes([
                    bytes[start],
                    bytes[start + 1],
                    bytes[start + 2],
                    bytes[start + 3],
                ]);
                assert!(
                    (word >> 5) & 0xFFFF == 0,
                    "stencil {name}: MOVW hole {:?} imm16 field is not zero \
                     (word {word:#010x}) — regenerate {stem}.stencils",
                    h.id
                );
                let hw = (word >> 21) & 0b11;
                assert!(
                    hw == h.group,
                    "stencil {name}: MOVW hole {:?} declares group {} but word encodes hw {hw}",
                    h.id,
                    h.group
                );
            }
            Arch::None => unreachable!(),
        }
    }
}

/// Parses a `holes=` spec body: `id:off:width[,id:off:width...]`.
fn parse_stencil_holes(spec: &str, name: &str, path: &Path, lineno: usize) -> Vec<StencilHole> {
    spec.split(',')
        .map(|field| {
            let mut parts = field.split(':');
            let id = parts
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    panic!("{}:{lineno}: stencil {name} hole missing id", path.display())
                })
                .to_string();
            let offset: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                panic!(
                    "{}:{lineno}: stencil {name} hole {id:?} missing/invalid offset",
                    path.display()
                )
            });
            let width: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                panic!(
                    "{}:{lineno}: stencil {name} hole {id:?} missing/invalid width",
                    path.display()
                )
            });
            // Optional 4th field: the MOVZ/MOVK shift-group (aarch64). x86-64
            // holes omit it (single contiguous slot) and default to group 0.
            let group: u32 = match parts.next() {
                None => 0,
                Some(g) => g.parse().unwrap_or_else(|_| {
                    panic!(
                        "{}:{lineno}: stencil {name} hole {id:?} has invalid group {g:?}",
                        path.display()
                    )
                }),
            };
            assert!(
                parts.next().is_none(),
                "{}:{lineno}: stencil {name} hole {id:?} has trailing fields",
                path.display()
            );
            StencilHole { id, offset, width, group }
        })
        .collect()
}

/// Builds the `lower_key -> (hole_id -> (offset, width))` map from verified
/// stencils, used to resolve `HoleDesc::offset` in the op tables.
pub(super) fn hole_offset_map(stencils: &[StencilDef]) -> HoleOffsets {
    let mut map: HoleOffsets = BTreeMap::new();
    for s in stencils {
        for h in &s.holes {
            let prev =
                map.entry(s.name.clone()).or_default().insert(h.id.clone(), (h.offset, h.width));
            assert!(prev.is_none(), "stencil {:?} declares duplicate hole id {:?}", s.name, h.id);
        }
    }
    map
}

/// Lowers the verified stencils into the `STENCILS` table the backend includes.
pub(super) fn emit_stencils_file(stencils: &[StencilDef], arch: Arch) {
    let mut out = String::new();
    writeln!(
        out,
        "// @generated by build.rs from stencils/{}/*.stencils — DO NOT EDIT.",
        arch.stencil_subdir()
    )
    .unwrap();
    out.push_str(
        "/// A patched immediate hole within a stencil body: `width` bytes at\n\
         /// `offset`, verified unpatched at build time (x86-64: an all-zero slot;\n\
         /// aarch64: the MOVZ/MOVK `imm16` field, with `group` naming the lane).\n\
         #[derive(Debug, Clone, Copy)]\n\
         pub struct StencilHole {\n\
         \x20   /// Hole id (matches the op's `HoleDesc::id`), e.g. \"imm\".\n\
         \x20   pub id: &'static str,\n\
         \x20   /// Byte offset of the immediate slot within the stencil body.\n\
         \x20   pub offset: u32,\n\
         \x20   /// Width of the immediate slot in bytes.\n\
         \x20   pub width: u32,\n\
         \x20   /// AArch64 MOVZ/MOVK shift-group (0..=3) selecting the 16-bit lane;\n\
         \x20   /// 0 for x86-64 single-slot immediates.\n\
         \x20   pub group: u32,\n\
         }\n\n\
         /// A verified machine-code stencil: the compiled BODY of one op including\n\
         /// its trailing RET at `ret_off` (`bytes[..ret_off]` is the copyable body).\n\
         #[derive(Debug, Clone, Copy)]\n\
         pub struct Stencil {\n\
         \x20   /// Lowering key (matches `OpMeta::lower`), e.g. \"add_i32\".\n\
         \x20   pub name: &'static str,\n\
         \x20   /// Compiled bytes, including the trailing RET.\n\
         \x20   pub bytes: &'static [u8],\n\
         \x20   /// Index of the trailing RET; `bytes[..ret_off]` is the copyable body.\n\
         \x20   pub ret_off: usize,\n\
         \x20   /// Immediate holes to patch (empty for patch-free stencils).\n\
         \x20   pub holes: &'static [StencilHole],\n\
         }\n\n\
         /// All committed stencils, verified at build time.\n\
         pub static STENCILS: &[Stencil] = &[\n",
    );
    for s in stencils {
        let bytes = s.bytes.iter().map(|b| format!("0x{b:02x}")).collect::<Vec<_>>().join(", ");
        let holes = s
            .holes
            .iter()
            .map(|h| {
                format!(
                    "StencilHole {{ id: {:?}, offset: {}, width: {}, group: {} }}",
                    h.id, h.offset, h.width, h.group
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            out,
            "    Stencil {{ name: {:?}, bytes: &[{bytes}], ret_off: {}, holes: &[{holes}] }},",
            s.name, s.ret_off
        )
        .unwrap();
    }
    out.push_str("];\n");

    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let out_path = Path::new(&out_dir).join("stencils_generated.rs");
    fs::write(&out_path, out)
        .unwrap_or_else(|e| panic!("cannot write {}: {e}", out_path.display()));
}

/// A parsed, verified stencil entry.
pub(super) struct StencilDef {
    name: String,
    bytes: Vec<u8>,
    ret_off: usize,
    holes: Vec<StencilHole>,
}

/// A parsed, verified immediate hole within a [`StencilDef`].
struct StencilHole {
    id: String,
    offset: u32,
    width: u32,
    /// AArch64 `MOVZ/MOVK` shift-group (0..=3); 0 for x86-64 contiguous slots.
    group: u32,
}

/// Parses a big-endian hex `u32` (e.g. `"ab142a18"`), panicking with location.
fn parse_hex_u32(s: &str, path: &Path, lineno: usize) -> u32 {
    u32::from_str_radix(s, 16)
        .unwrap_or_else(|e| panic!("{}:{lineno}: invalid hex u32 {s:?}: {e}", path.display()))
}

/// Decodes a contiguous hex byte string, panicking with location on error.
fn hex_decode(s: &str, path: &Path, lineno: usize) -> Vec<u8> {
    assert!(
        s.len().is_multiple_of(2),
        "{}:{lineno}: odd-length hex byte string {s:?}",
        path.display()
    );
    (0..s.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&s[i..i + 2], 16).unwrap_or_else(|e| {
                panic!("{}:{lineno}: bad hex byte in {s:?}: {e}", path.display())
            })
        })
        .collect()
}

/// CRC-32 (IEEE 802.3, reflected, poly `0xEDB88320`) — matches Python `zlib.crc32`,
/// which `gen_stencils.sh` uses to produce the committed checksums.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}
