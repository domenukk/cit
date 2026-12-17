#!/usr/bin/env python3
"""Repository hygiene and release-readiness gate for the `cit` workspace.

Enforces:
1. Every tracked or packageable source, test, doc, build, and config file is < 1,200 lines.
2. Zero `allow(...)`/`expect(...)` (direct or `cfg_attr`), `#[rustfmt::skip]`, or `NOLINT` suppressions.
3. Zero `todo!()` or `unimplemented!()` macros in workspace crates.
4. Zero orphaned `///` doc-comment blocks followed by a blank line or closing brace.
5. Zero broken relative Markdown links in tracked/public `.md` documentation.
6. Zero personal or internal host paths in tracked/packageable files.
7. Single-entry-point `F64 -> DynVal` NaN-box canonicalization in `crates/cit-lua/src/`.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAX_FILE_LINES = 1199

SKIP_DIRS = frozenset(
    {
        ".git",
        "target",
    }
)

IGNORED_ROOT_DOCS = frozenset(
    {
        "boajit_benchmark_report.md",
        "cit_benchmark_report.md",
    }
)

CHECKED_EXTS = (".rs", ".toml", ".md", ".py", ".sh", ".lua", ".ops", ".c", ".js", ".stencils")
CHECKED_NAMES = frozenset({"justfile"})
ALLOW_ATTR_RE = re.compile(r"#\s*!?\s*\[\s*(?:allow|expect)\s*\(")
CFG_ATTR_ALLOW_RE = re.compile(r"\bcfg_attr\s*\([^\]]*\b(?:allow|expect)\s*\(")
RUSTFMT_SKIP_STR = "#[" + "rustfmt::skip]"
NOLINT_STR = "NO" + "LINT"
TODO_MACRO_RE = re.compile(r"\b(?:todo|unimplemented)!\s*\(")
INTERNAL_PATH_RE = re.compile(
    r"(?:/usr/local/" + r"google|googlers\.com|@" + r"google\.com)",
    re.IGNORECASE,
)
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(\s*([^)#\s\"']+)(?:#[^)]*)?\s*\)")
LUA_CLIF_F64_BITCAST_ALLOW = frozenset(
    {"crates/cit-lua/src/mutator_jit/general/codegen/float_ssa.rs"}
)
LUA_WASM_F64_BITCAST_ALLOW = frozenset(
    {"crates/cit-lua/src/mutator_jit/general/wasm_codegen/table_loops.rs"}
)


def iter_workspace_files() -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        rel_dir = pathlib.Path(dirpath).relative_to(ROOT)
        for fn in sorted(filenames):
            if rel_dir == pathlib.Path(".") and fn in IGNORED_ROOT_DOCS:
                continue
            p = pathlib.Path(dirpath) / fn
            if p.suffix in CHECKED_EXTS or fn in CHECKED_NAMES:
                out.append(p)
    return out


def check_orphaned_doc_comments(rel: str, lines: list[str], errors: list[str]) -> None:
    in_raw_or_block = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_raw_or_block = not in_raw_or_block
            continue
        if in_raw_or_block:
            continue
        if stripped.startswith("///") and not stripped.startswith("////"):
            if idx + 1 >= len(lines):
                errors.append(f"{rel}:{idx + 1}: orphaned `///` doc comment at EOF")
                continue
            nxt = lines[idx + 1].strip()
            if nxt == "" or nxt.startswith("}"):
                errors.append(f"{rel}:{idx + 1}: orphaned `///` doc comment before `{nxt}`")


def check_markdown_links(path: pathlib.Path, rel: str, text: str, errors: list[str]) -> None:
    in_fence = False
    for idx, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for m in MD_LINK_RE.finditer(line):
            target = m.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"{rel}:{idx}: broken relative markdown link `{target}`")
            elif resolved.parent == ROOT and resolved.name in IGNORED_ROOT_DOCS:
                errors.append(f"{rel}:{idx}: public doc links to gitignored file `{target}`")


def main() -> int:
    errors: list[str] = []
    files = iter_workspace_files()
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()

        if len(lines) > MAX_FILE_LINES:
            errors.append(f"{rel}: {len(lines)} lines exceeds cap ({MAX_FILE_LINES})")

        for idx, line in enumerate(lines, 1):
            if INTERNAL_PATH_RE.search(line):
                errors.append(f"{rel}:{idx}: forbidden internal host/email literal")
            if path.suffix == ".rs":
                code_part = line.split("//", 1)[0]
                if RUSTFMT_SKIP_STR in code_part:
                    errors.append(f"{rel}:{idx}: forbidden rustfmt skip attribute")
                if NOLINT_STR in line:
                    errors.append(f"{rel}:{idx}: forbidden NOLINT marker")
                if TODO_MACRO_RE.search(code_part):
                    errors.append(f"{rel}:{idx}: forbidden todo!/unimplemented! macro")
                if rel.startswith("crates/cit-lua/src/"):
                    if "bitcast(types::I64" in code_part and rel not in LUA_CLIF_F64_BITCAST_ALLOW:
                        errors.append(
                            f"{rel}:{idx}: raw `bitcast(types::I64, ...)` outside `emit_box_f64`"
                        )
                    if "I64ReinterpretF64" in code_part and rel not in LUA_WASM_F64_BITCAST_ALLOW:
                        errors.append(
                            f"{rel}:{idx}: raw `I64ReinterpretF64` outside `emit_wasm_box_f64_on_stack`"
                        )

        if path.suffix == ".rs":
            joined_code = "\n".join(line.split("//", 1)[0] for line in lines)
            for m in ALLOW_ATTR_RE.finditer(joined_code):
                ln = joined_code[: m.start()].count("\n") + 1
                errors.append(f"{rel}:{ln}: forbidden `allow`/`expect` attribute")
            for m in CFG_ATTR_ALLOW_RE.finditer(joined_code):
                ln = joined_code[: m.start()].count("\n") + 1
                errors.append(f"{rel}:{ln}: forbidden `cfg_attr` `allow`/`expect` attribute")
            check_orphaned_doc_comments(rel, lines, errors)
        elif path.suffix == ".md":
            check_markdown_links(path, rel, text, errors)
        elif path.suffix == ".py" and "sys.dont_write_bytecode = True" not in text:
            errors.append(f"{rel}: Python script missing `sys.dont_write_bytecode = True`")
        elif path.suffix == ".sh":
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    if re.search(
                        r"(?:^|[;&|()`]\s*)\b(if|for|while|case|until|function)\b", stripped
                    ):
                        errors.append(f"{rel}:{idx}: forbidden shell control-flow statement")
            if shutil.which("shellcheck"):
                res = subprocess.run(
                    ["shellcheck", str(path)], capture_output=True, text=True, check=False
                )
                if res.returncode != 0:
                    errors.append(f"{rel}: shellcheck failed: {(res.stdout or res.stderr).strip()}")

    if errors:
        for err in errors:
            sys.stderr.write(f"HYGIENE ERROR: {err}\n")
        sys.stderr.write(f"FAILED: {len(errors)} hygiene violation(s) across {len(files)} files.\n")
        return 1

    print(f"OK: {len(files)} workspace files passed all hygiene checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
