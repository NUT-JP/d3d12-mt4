# Contributing to d3d12-mt4

Thank you for your interest in contributing to `d3d12-mt4`. Read these rules before opening a pull request.

## Clean-room policy

All code in this repository is clean-room.

- Do not copy code, lookup tables, or shader lowering templates from DXMT, vkd3d-proton, DXVK, Mesa, or proprietary drivers.
- Write implementations from public Direct3D 12, DXBC/DXIL, and Apple Metal 4 specifications and observed test behavior.
- Do not commit or redistribute Apple proprietary binaries (`libmetalirconverter.dylib`, `libdxilconv.dylib`, or `D3DMetal.framework`).
- Do not add LLVM as a build or link dependency to the Rust workspace. Check `cargo tree --workspace | grep -i llvm` returns empty.

## Development environment

### Pure-Rust crates (any macOS host with Rust 1.87+)

You can develop and test `mt4-wire`, `mt4-ir`, `mt4-dxbc`, and `mt4-dxil` without a Metal 4 GPU:

```bash
cargo clippy -p mt4-wire -p mt4-ir -p mt4-dxbc -p mt4-dxil --all-targets -- -D warnings
cargo test -p mt4-wire -p mt4-ir -p mt4-dxbc -p mt4-dxil
python3 verification/mt4_ir_z3.py
```

### Full Metal 4 workspace (Apple Silicon, macOS 26+, Xcode Command Line Tools)

Run the full workspace test suite and Metal validation layer checks:

```bash
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace
MTL_DEBUG_LAYER=1 cargo test --workspace
cargo test -p mt4-ir --test formal_oracle
```

### Wine PE shims and `vkd3d-proton` conformance

Regenerate `pe/include/wire.h` whenever you edit `crates/mt4-wire`:

```bash
cargo run -p mt4-wire --bin gen-wire-h > pe/include/wire.h
```

Build the ARM64EC PE DLLs and native `d3d12mt4.so`:

```bash
make -C pe LLVM_MINGW=/path/to/llvm-mingw WINE_DIR=/path/to/wine all
```

Run external `vkd3d-proton` conformance tests against an APFS-cloned Wine tree (the script never modifies your source Wine installation):

```bash
python3 scripts/run_vkd3d_tests.py \
  --suite core \
  --wine-src /path/to/wine \
  --vkd3d-exe /path/to/vkd3d-proton/build-tests/d3d12.exe
```

## Coding standards

- Keep `mt4-ir`, `mt4-dxbc`, and `mt4-dxil` at `#![forbid(unsafe_code)]`.
- Keep Objective-C Metal 4 selector calls inside `crates/mt4-sys/objc/mt4_bridge.m` so `clang -fobjc-arc` checks every protocol signature against the macOS SDK headers.
- Add or update Z3 SMT proofs in `verification/mt4_ir_z3.py` and bounded tests in `crates/mt4-ir/tests/formal_oracle.rs` whenever you change `mt4-ir` barrier or pass optimization logic.
- Write commit messages in imperative `<type>: <description>` format (`feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `ci`).

## Licensing

By contributing, you agree that your contributions are dual-licensed under the Apache License, Version 2.0 and the MIT License, matching the repository root.
