# d3d12-mt4 agent instructions

## Hard boundaries

1. **Clean-room isolation**: Keep this repository self-contained and clean-room. Do not copy code from DXMT, vkd3d-proton, DXVK, Mesa, or other third-party D3D12 implementations.
2. **Never modify or re-sign `wine.app`**: Always run Wine integration tests against an APFS copy-on-write clone in a temporary directory so the host's signed `wine.app` bundle (`com.apple.developer.cross-architecture-support`) stays untouched.
3. **Architecture contract**: Follow `docs/ARCHITECTURE.md` (Shape A: thin ARM64EC C PE shim, flat POD wire stream, and native `aarch64-apple-darwin` Rust core). Keep state single-owned in `mt4-core`. Never duplicate D3D12 state on the PE side.
4. **Metal 4 bindings**: Keep Objective-C Metal 4 calls inside `crates/mt4-sys/objc/mt4_bridge.m` compiled with Apple `clang -fobjc-arc` against the Xcode macOS SDK headers so the compiler checks every selector and protocol type.
5. **No LLVM link in the Rust workspace**: Translate DXBC (SM4/5) and DXIL (SM6.0 through SM6.6) to MSL 4 in pure Rust (`mt4-dxbc` and `mt4-dxil`) under `#![forbid(unsafe_code)]`. Keep the optional Apple converter fallback behind dynamic `dlopen` (`MT4_IRCONVERTER_PATH`) in `mt4-shader`.

## Verification gates

- Changes to `crates/` must pass `cargo clippy --workspace --all-targets -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace`, and `MTL_DEBUG_LAYER=1 cargo test --workspace` on Apple Silicon (macOS 26+).
- Changes to `pe/` or Wine integration must build cleanly with `make -C pe LLVM_MINGW=... WINE_DIR=... all`, verify `wine.app` with `codesign --verify --deep --strict`, and offload long Wine conformance runs via `scripts/run_vkd3d_tests.py --via auto --reuse-clone ...` when launched from an IDE.
- Changes to `crates/mt4-ir` must pass `python3 verification/mt4_ir_z3.py` and `cargo test -p mt4-ir --test formal_oracle`.
- Any reported performance number must satisfy `benchmark-checklist` (warm and cold runs separated, thermal state recorded, matched A/B arms).
