# `cit` workspace task runner (`cit`, `cit-lua`, `cit-js`).
#
# Single source of truth for formatting, linting, testing, docs, benchmarks, and release checks.

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

version := `grep '^version = ' Cargo.toml | head -1 | sed 's/version = "\(.*\)"/\1/'`
md_files := "README.md ARCHITECTURE.md SECURITY.md CHANGELOG.md docs/*.md crates/cit/README.md crates/cit-lua/README.md crates/cit-js/README.md crates/cit-js/ops/COVERAGE.md"
js_files := "crates/cit-js/benches/js_suite/*.js"
yaml_files := ".github/workflows/*.yml"
py_files := "scripts/lint_hygiene.py scripts/test_wasm_e2e.py scripts/bench_honest.py scripts/bench_honest_workloads.py crates/cit-js/ops/qemu-aarch64-runner.py crates/cit-js/stencils/generate_stencils.py"
c_files := "crates/cit-js/stencils/x86_64/*.c crates/cit-js/stencils/aarch64/*.c"
sh_files := "crates/cit-js/ops/*.sh crates/cit-js/stencils/x86_64/*.sh crates/cit-js/stencils/aarch64/*.sh"

# Default recipe: format everything, lint, and run tests
default: fmt lint test

# ── Format ────────────────────────────────────────────────────────────

# Format all languages (Rust, TOML, Lua, JS, Markdown, YAML, Python, C, Shell, Justfile) and sync licenses
fmt: fmt-rust fmt-toml fmt-lua fmt-js fmt-md fmt-yaml fmt-py fmt-c fmt-sh fmt-just sync-licenses

# Mirror root LICENSE files into every publishable crate (no symlinks for Windows compatibility)
[unix]
sync-licenses:
    for crate in crates/cit crates/cit-lua crates/cit-js; do \
        cp LICENSE-APACHE "$crate/LICENSE-APACHE"; \
        cp LICENSE-MIT "$crate/LICENSE-MIT"; \
    done

# Mirror root LICENSE files into every publishable crate
[windows]
sync-licenses:
    foreach ($c in @("crates/cit", "crates/cit-lua", "crates/cit-js")) { Copy-Item -Force LICENSE-APACHE "$c/LICENSE-APACHE"; Copy-Item -Force LICENSE-MIT "$c/LICENSE-MIT" }

# Format Rust code across the entire workspace
[unix]
fmt-rust:
    if cargo +nightly fmt --version >/dev/null 2>&1; then cargo +nightly fmt --all; else cargo fmt --all; fi

# Format Rust code across the entire workspace
[windows]
fmt-rust:
    $null = cargo +nightly fmt --version 2>$null; if ($LASTEXITCODE -eq 0) { cargo +nightly fmt --all } else { cargo fmt --all }; exit $LASTEXITCODE

# Format all TOML manifests and tool configs with taplo
fmt-toml:
    taplo fmt

# Format all Lua 5.4 files (`.lua`) with stylua (`cargo install stylua --features lua54`)
[unix]
fmt-lua:
    #!/usr/bin/env bash
    set -euo pipefail
    mapfile -t lua_files < <(find crates docs scripts -name '*.lua' 2>/dev/null | sort)
    if [ "${#lua_files[@]}" -eq 0 ]; then
        exit 0
    fi
    if command -v stylua >/dev/null 2>&1; then
        stylua --config-path stylua.toml "${lua_files[@]}"
    else
        echo "stylua not installed (install via: cargo install stylua --features lua54); skipping fmt-lua" >&2
    fi

# Format all Lua 5.4 files (`.lua`) with stylua
[windows]
fmt-lua:
    $files = Get-ChildItem -Path crates,docs,scripts -Recurse -Filter *.lua -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }; if ($files -and (Get-Command stylua -ErrorAction SilentlyContinue)) { stylua --config-path stylua.toml $files }

# Format JavaScript benchmark/fixture files with prettier
[unix]
fmt-js:
    if command -v prettier >/dev/null 2>&1; then \
        prettier --tab-width 4 --print-width 100 --write {{ js_files }}; \
    elif command -v npx >/dev/null 2>&1; then \
        npx -y prettier --tab-width 4 --print-width 100 --write {{ js_files }}; \
    fi

# Format JavaScript benchmark/fixture files with prettier
[windows]
fmt-js:
    if (Get-Command prettier -ErrorAction SilentlyContinue) { prettier --tab-width 4 --print-width 100 --write {{ js_files }} } elseif (Get-Command npx -ErrorAction SilentlyContinue) { npx -y prettier --tab-width 4 --print-width 100 --write {{ js_files }} }

# Format Markdown documentation with prettier
[unix]
fmt-md:
    if command -v prettier >/dev/null 2>&1; then \
        prettier --write {{ md_files }}; \
    elif command -v npx >/dev/null 2>&1; then \
        npx -y prettier --write {{ md_files }}; \
    fi

# Format Markdown documentation with prettier
[windows]
fmt-md:
    if (Get-Command prettier -ErrorAction SilentlyContinue) { prettier --write {{ md_files }} } elseif (Get-Command npx -ErrorAction SilentlyContinue) { npx -y prettier --write {{ md_files }} }

# Format GitHub Actions YAML workflows with prettier
[unix]
fmt-yaml:
    if command -v prettier >/dev/null 2>&1; then \
        prettier --write {{ yaml_files }}; \
    elif command -v npx >/dev/null 2>&1; then \
        npx -y prettier --write {{ yaml_files }}; \
    fi

# Format GitHub Actions YAML workflows with prettier
[windows]
fmt-yaml:
    if (Get-Command prettier -ErrorAction SilentlyContinue) { prettier --write {{ yaml_files }} } elseif (Get-Command npx -ErrorAction SilentlyContinue) { npx -y prettier --write {{ yaml_files }} }

# Format Python helper scripts with black
[unix]
fmt-py:
    if command -v black >/dev/null 2>&1; then black --line-length 100 {{ py_files }}; fi

# Format Python helper scripts with black
[windows]
fmt-py:
    if (Get-Command black -ErrorAction SilentlyContinue) { black --line-length 100 {{ py_files }} }

# Format copy-and-patch stencil C sources with clang-format (run `just regen-stencils` if changed)
[unix]
fmt-c:
    if command -v clang-format >/dev/null 2>&1; then clang-format -i {{ c_files }}; fi

# Format copy-and-patch stencil C sources with clang-format
[windows]
fmt-c:
    if (Get-Command clang-format -ErrorAction SilentlyContinue) { clang-format -i {{ c_files }} }

# Regenerate x86_64 and aarch64 `.stencils` manifests and `source_crc32` locks from `.c` sources
[unix]
regen-stencils:
    crates/cit-js/stencils/x86_64/gen_stencils.sh
    crates/cit-js/stencils/x86_64/gen_patch_stencils.sh
    crates/cit-js/stencils/aarch64/gen_stencils.sh
    crates/cit-js/stencils/aarch64/gen_patch_stencils.sh

# Format shell wrapper scripts with shfmt (when installed)
[unix]
fmt-sh:
    if command -v shfmt >/dev/null 2>&1; then shfmt -w -i 4 {{ sh_files }}; fi

# Format shell wrapper scripts (no-op on Windows)
[windows]
fmt-sh:
    @Write-Output "Skipping shfmt on Windows"

# Format the justfile itself
fmt-just:
    just --fmt --unstable

# ── Lint & Format Check ───────────────────────────────────────────────

# Check formatting across every language (Rust, TOML, Lua, JS, MD, YAML, Python, C, Shell, Justfile)
fmt-check: lint-rust-fmt lint-toml lint-lua lint-js lint-md lint-yaml lint-py lint-c lint-sh lint-just

# Run all linters, format checks, Clippy profiles, and repository hygiene checks
lint: lint-hygiene lint-rust-fmt lint-rust lint-toml lint-lua lint-py lint-c lint-sh lint-just

# Run workspace hygiene gate (<1,200-line cap, zero suppressions, Markdown links, shellcheck)
lint-hygiene:
    python3 -B scripts/lint_hygiene.py

# Check Rust formatting
[unix]
lint-rust-fmt:
    if cargo +nightly fmt --version >/dev/null 2>&1; then cargo +nightly fmt --all -- --check; else cargo fmt --all -- --check; fi

# Check Rust formatting
[windows]
lint-rust-fmt:
    $null = cargo +nightly fmt --version 2>$null; if ($LASTEXITCODE -eq 0) { cargo +nightly fmt --all -- --check } else { cargo fmt --all -- --check }; exit $LASTEXITCODE

# Run Clippy across default (lean pure-JS), full optional features (smt + lua-mutator + dev-bins), no-default-features (cit no_std, cit-js & cit-lua), and SLH
lint-rust:
    cargo clippy --workspace --all-targets --features dev-bins -- -D warnings -D clippy::too-many-lines
    cargo clippy -p cit --no-default-features --lib --tests -- -D warnings -D clippy::too-many-lines
    cargo clippy -p cit-js --all-targets --features smt,lua-mutator,dev-bins -- -D warnings -D clippy::too-many-lines
    cargo clippy -p cit-js --no-default-features --lib --tests -- -D warnings -D clippy::too-many-lines
    cargo clippy -p cit-lua --no-default-features --lib --tests -- -D warnings -D clippy::too-many-lines
    cargo clippy -p cit-js --features slh --lib --tests -- -D warnings -D clippy::too-many-lines

# Check TOML validity and formatting with taplo
lint-toml:
    taplo check
    taplo fmt --check

# Check Lua 5.4 formatting with stylua
[unix]
lint-lua:
    #!/usr/bin/env bash
    set -euo pipefail
    mapfile -t lua_files < <(find crates docs scripts -name '*.lua' 2>/dev/null | sort)
    if [ "${#lua_files[@]}" -eq 0 ]; then
        exit 0
    fi
    if command -v stylua >/dev/null 2>&1; then
        stylua --check --config-path stylua.toml "${lua_files[@]}"
    fi

# Check Lua 5.4 formatting on Windows
[windows]
lint-lua:
    $files = Get-ChildItem -Path crates,docs,scripts -Recurse -Filter *.lua -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }; if ($files -and (Get-Command stylua -ErrorAction SilentlyContinue)) { stylua --check --config-path stylua.toml $files }

# Check JavaScript formatting with prettier
[unix]
lint-js:
    if command -v prettier >/dev/null 2>&1; then \
        prettier --tab-width 4 --print-width 100 --check {{ js_files }}; \
    elif command -v npx >/dev/null 2>&1; then \
        npx -y prettier --tab-width 4 --print-width 100 --check {{ js_files }}; \
    fi

# Check JavaScript formatting on Windows
[windows]
lint-js:
    if (Get-Command prettier -ErrorAction SilentlyContinue) { prettier --tab-width 4 --print-width 100 --check {{ js_files }} } elseif (Get-Command npx -ErrorAction SilentlyContinue) { npx -y prettier --tab-width 4 --print-width 100 --check {{ js_files }} }

# Check Markdown formatting with prettier
[unix]
lint-md:
    if command -v prettier >/dev/null 2>&1; then \
        prettier --check {{ md_files }}; \
    elif command -v npx >/dev/null 2>&1; then \
        npx -y prettier --check {{ md_files }}; \
    fi

# Check Markdown formatting on Windows
[windows]
lint-md:
    if (Get-Command prettier -ErrorAction SilentlyContinue) { prettier --check {{ md_files }} } elseif (Get-Command npx -ErrorAction SilentlyContinue) { npx -y prettier --check {{ md_files }} }

# Check YAML workflow formatting with prettier
[unix]
lint-yaml:
    if command -v prettier >/dev/null 2>&1; then \
        prettier --check {{ yaml_files }}; \
    elif command -v npx >/dev/null 2>&1; then \
        npx -y prettier --check {{ yaml_files }}; \
    fi

# Check YAML workflow formatting on Windows
[windows]
lint-yaml:
    if (Get-Command prettier -ErrorAction SilentlyContinue) { prettier --check {{ yaml_files }} } elseif (Get-Command npx -ErrorAction SilentlyContinue) { npx -y prettier --check {{ yaml_files }} }

# Check Python formatting with black
[unix]
lint-py:
    if command -v black >/dev/null 2>&1; then black --check --line-length 100 {{ py_files }}; fi

# Check Python formatting on Windows
[windows]
lint-py:
    if (Get-Command black -ErrorAction SilentlyContinue) { black --check --line-length 100 {{ py_files }} }

# Check C stencil source formatting with clang-format
[unix]
lint-c:
    if command -v clang-format >/dev/null 2>&1; then clang-format --dry-run --Werror {{ c_files }}; fi

# Check C stencil source formatting on Windows
[windows]
lint-c:
    if (Get-Command clang-format -ErrorAction SilentlyContinue) { clang-format --dry-run --Werror {{ c_files }} }

# Lint shell scripts with shellcheck (and shfmt if installed)
[unix]
lint-sh:
    if command -v shellcheck >/dev/null 2>&1; then shellcheck {{ sh_files }}; fi
    if command -v shfmt >/dev/null 2>&1; then shfmt -d -i 4 {{ sh_files }}; fi

# Lint shell scripts (no-op on Windows)
[windows]
lint-sh:
    @Write-Output "Skipping shellcheck on Windows"

# Check justfile formatting
lint-just:
    just --fmt --unstable --check

# ── Test ──────────────────────────────────────────────────────────────

# Run full workspace tests (cit, cit-lua, cit-js default + pure-JS + SLH, and doctests)
test: test-cit test-lua test-js test-no-default-features test-slh

# Fast unit + doc test pass across all three crates
test-fast:
    cargo test --workspace --lib
    cargo test --workspace --doc

# Test `cit` core runtime (W^X slab, memfd, relocation patchers, CFI, cache, stack guard, CostDuel)
test-cit:
    cargo test -p cit
    cargo test -p cit --release

# Test `cit-lua` (Tier A, Tier B, stdlib, host callbacks, grammar/stream codecs, and Lua examples)
test-lua:
    cargo test -p cit-lua

# Test `cit-js` (Tier 1 CNP, Tier 2 Cranelift, SIMD, BoaJitEngine, Test262, differential parity, and optional smt + lua-mutator unit/doc tests)
test-js:
    cargo test -p cit-js
    cargo test -p cit-js --features smt,lua-mutator --lib
    cargo test -p cit-js --features smt,lua-mutator --doc

# Test `cit-js` Z3 SMT-backed integration suites (requires `libz3` installed on the host)
test-js-smt:
    cargo test -p cit-js --features smt,lua-mutator --test acceptance --test tier5_coverage_audit

# Test minimal `--no-default-features` builds (`cit` #![no_std], `cit-lua` IR-only, and pure-JS `cit-js`)
test-no-default-features:
    cargo test -p cit --no-default-features --lib --tests
    cargo test -p cit-lua --no-default-features --lib --tests
    cargo test -p cit-js --no-default-features

# Test `cit-js` with architectural speculative load hardening (`slh`)
test-slh:
    cargo test -p cit-js --features slh --test security_and_soundness_audit --test boa_engine_integration --test adversarial_wave3_security_and_parity

# Run optimized `--release` test suites, differential fuzzing, and performance floor gates
test-release:
    cargo test --workspace --lib --release
    cargo test -p cit-lua --release
    cargo test -p cit-js --test e2e --test m1_challenger_parity --test perf --release

# Run all API and README doc tests across the workspace
test-doc:
    cargo test --workspace --doc

# Run strict-provenance and Tree Borrows Miri undefined-behavior checks across all three crates
test-miri:
    MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p cit --lib -- --skip alloc:: --skip slab:: --skip compile_stack::
    MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-disable-isolation" cargo +nightly miri test -p cit-js --lib --no-default-features value::tests
    MIRIFLAGS="-Zmiri-tree-borrows" cargo +nightly miri test -p cit-lua --lib test_indexed_table_map_preserves_insertion_order_and_dyn_str_equivalence

# Cross-test `cit` and `cit-lua` on `aarch64-unknown-linux-gnu` under `qemu-aarch64`
test-aarch64:
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER=crates/cit-js/ops/qemu-aarch64-runner.sh cargo test -p cit --target aarch64-unknown-linux-gnu
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER=crates/cit-js/ops/qemu-aarch64-runner.sh cargo test -p cit-lua --lib --test lua_vm_embedding_test --target aarch64-unknown-linux-gnu

# Run strict Clippy across all three crates for `wasm32-unknown-unknown` and `wasm32-wasip1`
lint-wasm:
    cargo clippy -p cit -p cit-lua -p cit-js --lib --target wasm32-unknown-unknown -- -D warnings -D clippy::too-many-lines
    cargo clippy -p cit --no-default-features --lib --target wasm32-unknown-unknown -- -D warnings -D clippy::too-many-lines
    cargo clippy -p cit-js --lib --features smt,lua-mutator --target wasm32-unknown-unknown -- -D warnings -D clippy::too-many-lines
    cargo clippy -p cit-js --lib --no-default-features --target wasm32-unknown-unknown -- -D warnings -D clippy::too-many-lines
    cargo clippy -p cit -p cit-lua -p cit-js --lib --target wasm32-wasip1 -- -D warnings -D clippy::too-many-lines

# Run live Node.js (V8) Wasm-in-Wasm JIT E2E tests across `cit`, `cit-lua`, and `cit-js`
test-wasm: lint-wasm
    python3 -B scripts/test_wasm_e2e.py

# ── Docs & Benchmarks ─────────────────────────────────────────────────

# Build all workspace Rustdoc documentation (including `cit` #![no_std]) with warnings denied
doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
    RUSTDOCFLAGS="-D warnings" cargo doc -p cit --no-default-features --no-deps

# Run all Criterion benchmark suites (`cit`, `cit-lua`, `cit-js`) and the 20-script JS suite
bench: bench-cit bench-lua bench-js bench-suite

# Run `cit` W^X slab, CFI, cache, and CostDuel Criterion benchmarks
bench-cit *args:
    cargo bench -p cit --bench cit_bench -- {{ args }}

# Run `cit-lua` compile, Tier-A/B, VM, codec, and grammar Criterion benchmarks
bench-lua *args:
    cargo bench -p cit-lua --bench lua_bench -- {{ args }}

# Run `cit-js` Criterion micro-benchmarks
bench-js *args:
    cargo bench -p cit-js --bench jit_bench -- {{ args }}

# Run the 20-workload JS CPU-time suite comparing `cit-js` against Boa and Node.js V8
bench-suite:
    cargo run --release -p cit-js --features dev-bins --bin run_benchmark_suite

# Run the honest cross-engine & Wasm-vs-native suite (cit-js vs V8/Boa, cit-lua vs LuaJIT/Lua 5.4, Wasm vs Native)
bench-honest *args:
    python3 -B scripts/bench_honest.py {{ args }}

# Run a faster sampled pass of the honest cross-engine & Wasm-vs-native benchmark suite
bench-honest-quick:
    python3 -B scripts/bench_honest.py --quick

# Run only the honest JavaScript benchmarks (Native & Wasm: cit-js vs upstream Boa vs Node.js V8)
bench-honest-js *args:
    python3 -B scripts/bench_honest.py --suite js {{ args }}

# Run only the honest Lua benchmarks (Native & Wasm: cit-lua vs LuaJIT 2.1 vs PUC-Rio Lua 5.4 C)
bench-honest-lua *args:
    python3 -B scripts/bench_honest.py --suite lua {{ args }}

# ── CI & Release ──────────────────────────────────────────────────────

# Full pre-release gate (lint + doc + tests + Miri + Wasm E2E + crates.io dry-run)
check: lint doc test test-release test-miri test-wasm publish-dry-run

# Match the GitHub Actions CI gate locally (lint + doc + tests + Miri + Wasm E2E + crates.io dry-run)
ci: lint doc test test-miri test-wasm publish-dry-run

# Bump workspace and inter-crate version across root `Cargo.toml` and `Cargo.lock`
bump new_version:
    python3 -B -c 'import pathlib, re, sys; old, new = sys.argv[1], sys.argv[2]; p = pathlib.Path("Cargo.toml"); txt = p.read_text(encoding="utf-8"); txt = re.sub(r"(?m)^version = \"" + re.escape(old) + "\"", "version = \"" + new + "\"", txt); txt = re.sub(r"(cit(?:-lua)? = [^\n]*version = \")" + re.escape(old) + "\"", r"\g<1>" + new + "\"", txt); p.write_text(txt, encoding="utf-8")' "{{ version }}" "{{ new_version }}"
    cargo update --workspace

# Verify that the `stable` toolchain meets the workspace MSRV (`>= 1.97.0` for `cranelift-codegen 0.138`)
check-msrv:
    python3 -B -c 'import re, subprocess, sys; v = subprocess.check_output(["rustc", "+stable", "--version"], text=True).strip(); m = re.search(r"(\d+)\.(\d+)\.(\d+)", v); maj, min_, pat = (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (0, 0, 0); sys.exit(0 if (maj, min_) >= (1, 97) else f"error: {v} is below workspace MSRV 1.97.0 (required by cranelift-codegen 0.138); run `rustup update stable`")'

# Verify license mirrors, `cit` crates.io packaging, and file lists for `cit-lua` and `cit-js`
publish-dry-run: check-msrv
    python3 -B -c 'import pathlib, sys; errs = [f"crates/{c}/{f}" for c in ("cit", "cit-lua", "cit-js") for f in ("LICENSE-APACHE", "LICENSE-MIT") if pathlib.Path(f).read_bytes() != pathlib.Path(f"crates/{c}/{f}").read_bytes()]; sys.exit(0 if not errs else f"error: license mirror drift: {errs}; run `just sync-licenses`")'
    cargo +stable publish -p cit --dry-run --allow-dirty
    cargo +stable package -p cit-lua --list --allow-dirty >/dev/null
    cargo +stable package -p cit-js --list --allow-dirty >/dev/null
    rm -rf target/package

# Publish all three crates to crates.io in dependency order (`cit` -> `cit-lua` -> `cit-js`)
publish: check-msrv lint doc test
    cargo +stable publish -p cit
    @echo "Waiting 30s for crates.io sparse index to publish cit..."
    sleep 30
    cargo +stable publish -p cit-lua
    @echo "Waiting 30s for crates.io sparse index to publish cit-lua..."
    sleep 30
    cargo +stable publish -p cit-js
