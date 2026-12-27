# d3d12-mt4 Agent Instructions

## Hard Boundaries

1. **Clean-room isolation**: Keep this repository self-contained and clean-room; do not copy code from DXMT, vkd3d-proton, or other third-party D3D12 implementations.
2. **Never modify or re-sign `wine.app`**: Always run Wine integration tests against an APFS copy-on-write clone in a temporary directory so the user's signed `wine.app` bundle (`com.apple.developer.cross-architecture-support`) stays untouched.
3. **Architecture contract**: Follow `docs/ARCHITECTURE.md` (Shape A: thin ARM64EC C PE shim + flat POD wire stream + 100% native `aarch64-apple-darwin` Rust core). Keep state single-owned in `mt4-core`; never duplicate D3D12 state on the PE side.
4. **Metal 4 bindings**: Keep Objective-C Metal 4 calls inside `crates/mt4-sys/objc/mt4_bridge.m` compiled with Apple `clang -fobjc-arc` against the Xcode macOS SDK headers so every selector and protocol type is compiler-checked.
5. **No LLVM link in Rust workspace**: Shader translation stays behind `mt4-shader::ShaderTranslator` (`DirectMsl` for native tests, dynamic C-ABI FFI for DXIL→AIR).

## Verification Gates

- Every change to `crates/` must pass `cargo test --workspace` natively on macOS (real Metal 4 GPU tests).
- PE shim / Wine integration changes must build cleanly with `make -C pe LLVM_MINGW=... WINE_DIR=... all` and pass `wine.app` `codesign --verify --deep --strict`.
- Any reported performance number must satisfy `benchmark-checklist` (warm/cold separated, thermal state recorded, matched A/B arms).
