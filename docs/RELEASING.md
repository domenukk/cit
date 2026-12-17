# Releasing `cit`, `cit-lua`, and `cit-js`

Because `cit-lua` depends on `cit`, and `cit-js` optionally depends on `cit-lua` (plus `cit`), the three crates must be published to `crates.io` in topological dependency order.

## 1. Pre-Release Checklist

First confirm your active `stable` toolchain is at least Rust `1.97.0` (`cranelift-codegen 0.138` requires `rustc >= 1.97.0`; `cit` alone supports `1.95+`):

```bash
rustc +stable --version
# If < 1.97.0 (for example 1.96.x), update before publishing:
rustup update stable
```

Run `just check` (or all direct commands below) from a clean, committed `main` checkout:

```bash
# Hygiene, formatting, Clippy (nightly & stable), and Rustdoc
python3 -B scripts/lint_hygiene.py
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --features dev-bins -- -D warnings -D clippy::too-many-lines
cargo clippy -p cit --no-default-features --lib --tests -- -D warnings -D clippy::too-many-lines
cargo clippy -p cit-lua --no-default-features --lib --tests -- -D warnings -D clippy::too-many-lines
cargo clippy -p cit-js --all-targets --features smt,lua-mutator,dev-bins -- -D warnings -D clippy::too-many-lines
cargo clippy -p cit-js --no-default-features --lib --tests -- -D warnings -D clippy::too-many-lines
cargo clippy -p cit-js --features slh --lib --tests -- -D warnings -D clippy::too-many-lines
cargo check -p cit --no-default-features --lib --target x86_64-unknown-none
just lint-wasm
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
RUSTDOCFLAGS="-D warnings" cargo doc -p cit --no-default-features --no-deps

# Tests (debug, release, #![no_std], optional smt+lua-mutator, minimal no-default-features, SLH, doctests, Miri, and Wasm E2E)
cargo test --workspace --doc
cargo test -p cit --release
cargo test -p cit --no-default-features --lib --tests
cargo test -p cit-lua --release
cargo test -p cit-lua --no-default-features --lib --tests
cargo test -p cit-js --lib --release
cargo test -p cit-js --features smt,lua-mutator --lib --test acceptance --test tier5_coverage_audit --release
cargo test -p cit-js --features smt,lua-mutator --doc --release
cargo test -p cit-js --no-default-features --lib --release
cargo test -p cit-js --features slh --test security_and_soundness_audit --test boa_engine_integration --test adversarial_wave3_security_and_parity --release
just test-wasm
just test-miri
```

Confirm versions match across `[workspace.package]` and `[workspace.dependencies]` in [Cargo.toml](../Cargo.toml), and update [CHANGELOG.md](../CHANGELOG.md).

## 2. Publish Order on `crates.io`

Publish each crate in order and wait for the `crates.io` sparse index to expose it before publishing dependents:

```bash
# 1. Core W^X / CFI / cache / CostDuel runtime
cargo publish -p cit --dry-run
cargo publish -p cit

# Wait ~30s until `cargo info cit --registry crates-io` resolves the new version.

# 2. Pure-Rust two-tier Lua 5.4 JIT
cargo publish -p cit-lua --dry-run
cargo publish -p cit-lua

# Wait ~30s until `cargo info cit-lua --registry crates-io` resolves the new version.

# 3. Multi-tier JavaScript JIT for Boa
cargo publish -p cit-js --dry-run
cargo publish -p cit-js
```

## 3. Git Tagging and GitHub Sync

Verify your git remote points to the canonical repository (`https://github.com/domenukk/cit`), commit any pending release changes, push `main`, and push the release tag:

```bash
git tag -a v0.1.0 -m "cit 0.1.0 (cit, cit-lua, cit-js)"
git push origin main
git push origin v0.1.0
```

## 4. Post-Publish Verification & Downstream Consumers

1. Verify `docs.rs` builds cleanly for `https://docs.rs/cit`, `https://docs.rs/cit-lua`, and `https://docs.rs/cit-js`.
2. Downstream workspaces that previously pinned a local path dependency (for example `cit-lua = { version = "0.1.0", path = "../cit/crates/cit-lua" }`) can drop the `path = ...` override once `0.1.0` is live on `crates.io` and run `cargo update -p cit -p cit-lua`.
