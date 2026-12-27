# d3d12-mt4 Agent Instructions

## Hard Boundaries

1. **Never edit `~/project/MacGaming/dxmt`** (`dxmt/AGENTS.md` forbids AI-generated contributions). Read-only reference only; all code and artifacts belong inside `~/project/MacGaming/d3d12-mt4`.
2. **Never modify or re-sign `wine.app`** (`~/Library/Application Support/Yaagl ZZZ OS/wine/lib/wine/aarch64-unix/wine.app`). Re-signing strips `com.apple.developer.cross-architecture-support`.
3. **Architecture contract**: Follow `docs/ARCHITECTURE.md` (Shape A: thin ARM64EC C PE shim + flat POD wire stream + 100% native `aarch64-apple-darwin` Rust core). Keep state single-owned in `mt4-core`; never duplicate D3D12 state on the PE side.
4. **Metal 4 bindings**: Keep Objective-C Metal 4 calls inside `crates/mt4-sys/objc/mt4_bridge.m` compiled with Apple `clang -fobjc-arc` against the Xcode macOS SDK headers so every selector and protocol type is compiler-checked.
5. **No LLVM link in Rust workspace**: Shader translation stays behind `mt4-shader::ShaderTranslator` (`DirectMsl` for native tests, dynamic C-ABI FFI for DXIL→AIR).

## Verification Gates

- Every change to `crates/` must pass `cargo test --workspace` natively on macOS (real Metal 4 GPU tests).
- PE shim / Wine integration changes must build cleanly with `~/project/MacGaming/toolchains/llvm-mingw-20260908-ucrt-macos-universal/bin/arm64ec-w64-mingw32-gcc` + `~/project/MacGaming/toolchains/wine/bin/winebuild` and pass `wine.app` `codesign --verify --deep --strict`.
- Any reported performance number must satisfy `benchmark-checklist` (warm/cold separated, thermal state recorded, matched A/B arms).
