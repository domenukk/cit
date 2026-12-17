#!/usr/bin/env python3
"""Deterministic `qemu-aarch64` test runner for the `cit` workspace.

Runs guest test binaries single-threaded (`RUST_TEST_THREADS=1`) under `qemu-aarch64`
to avoid QEMU user-mode's cross-thread translation-block invalidation race across
dual-mapped W^X virtual aliases, and auto-detects `QEMU_LD_PREFIX` if unset.
"""

from __future__ import annotations

import os
import platform
import sys

sys.dont_write_bytecode = True

CANDIDATE_SYSROOTS = (
    "/usr/aarch64-linux-gnu",
    "/usr/aarch64-linux-gnu/sysroot",
)


def main() -> int:
    if platform.machine().lower() in ("aarch64", "arm64"):
        os.execvp(sys.argv[1], sys.argv[1:])

    os.environ["RUST_TEST_THREADS"] = "1"
    sys.stderr.write(
        "cit: aarch64 qemu-user runner active (RUST_TEST_THREADS=1, deterministic anti-flake)\n"
    )
    if not os.environ.get("QEMU_LD_PREFIX"):
        for cand in CANDIDATE_SYSROOTS:
            if os.path.exists(os.path.join(cand, "lib", "ld-linux-aarch64.so.1")):
                os.environ["QEMU_LD_PREFIX"] = cand
                sys.stderr.write(f"cit: QEMU_LD_PREFIX={cand} (aarch64 guest loader sysroot)\n")
                break

    os.execvp("qemu-aarch64", ["qemu-aarch64", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
