# d3d12-mt4

Clean-room Rust Direct3D 12 to Apple Metal 4 translation pipeline for Apple Silicon (macOS 26+ and Wine 12 ARM64EC).

## Architecture

`d3d12-mt4` uses a two-boundary design ("Shape A"):

1. **Thin ARM64EC PE shims (`pe/`)**: Minimal C COM wrappers (`d3d12.dll`, `dxgi.dll`, `d3d12mt4.dll`) that serialize command list recording into a flat, alignment-checked POD wire stream (`pe/include/wire.h`, auto-generated from `mt4-wire`) with zero shadow state on the PE side.
2. **Native `aarch64-apple-darwin` Rust core (`crates/`)**: Single owner of all D3D12 state, command-stream IR compilation, Metal 4 encoding, residency management, and pipeline caching, bridged to Wine via `__wine_unix_call` (`d3d12mt4.so`).

All Objective-C Metal 4 selectors are compiled with Apple `clang -fobjc-arc` against the Xcode macOS SDK inside `crates/mt4-sys/objc/mt4_bridge.m` so every protocol signature is compiler-checked. The Rust workspace links **zero LLVM libraries**.

### Workspace Layout

| Crate / Dir | Role |
|---|---|
| `crates/mt4-wire` | `#[repr(C)]` POD command stream, Wine unixlib ABI structs, and C header generator (`gen-wire-h`) with `_Static_assert` layout parity |
| `crates/mt4-sys` | Objective-C Metal 4 C-ABI bridge (`mt4_bridge.m`) and Rust FFI declarations |
| `crates/mt4-hal` | Safe RAII Metal 4 Rust wrappers (`Mt4Device`, `Mt4CommandQueue`, `Mt4CommandBuffer`, `Mt4RenderEncoder`, `Mt4ComputeEncoder`, `Mt4ArgumentTable`, `Mt4ResidencySet`, `Mt4Compiler`, `Mt4Archive`, `Mt4CounterHeap`) |
| `crates/mt4-ir` | POD stream decoder, pass segmenter, TBDR `Clear -> LoadAction::Clear` / `StoreAction::DontCare` optimizer, legacy + Enhanced Barrier -> Metal 4 stage barrier resolver |
| `crates/mt4-dxbc` | Clean-room, zero-LLVM, `#![forbid(unsafe_code)]`, zero-dependency DXBC SM4.0/SM5.0/SM5.1 to MSL 4 translator targeting `mt4-core`'s Metal 4 bindless ABI (`[[buffer(2)]]` root args, 24-byte descriptor entries, `[[attribute(11 + i)]]` stage-in) |
| `crates/mt4-shader` | `ShaderTranslator` trait, direct MSL test backend (`DirectMslTranslator`), pure-Rust SM4/SM5 backend (`DxbcMslTranslator`), and optional dynamic C-ABI loader (`MetalIrConverterTranslator`) for user-supplied Apple `libmetalirconverter.dylib` (DXIL/SM6+ fallback) |
| `crates/mt4-core` | D3D12 device, queues, allocators, parallel `Close()` command list compiler, bindless 24-byte `IRDescriptorTableEntry` heaps, epoch-batched residency & deferred retirement, single-flight sharded PSO cache, heaps/placed resources, query heaps, and GPU-side `ExecuteIndirect` clamping and root-argument patching |
| `crates/mt4-wine` | Native `cdylib` (`d3d12mt4.so`) exposing the Wine unixlib entry point and `winemac.so` `CAMetalLayer` presentation bridge |
| `crates/mt4-bench` | Standalone interleaved Metal 4 vs Metal 3 serial-`MTLFence` A/B benchmark harness with byte-for-byte parity verification and hardware timestamp breakdown |
| `verification/mt4_ir_z3.py` | Unbounded Z3 SMT proof suite (`BitVec(32)`/`BitVec(64)`/`BitVec(128)`) with automated 68-constant parity checks against `crates/mt4-ir/src/barrier.rs` |
| `.agents/skills/verify-mt4-ir` | Project-local formal verification skill pairing `verification/mt4_ir_z3.py` with the bounded operational GPU oracle (`crates/mt4-ir/tests/formal_oracle.rs`) |
| `pe/` | ARM64EC PE COM shims (`d3d12.dll`, `dxgi.dll`, `d3d12mt4.dll`) and `d3d12_smoke.exe` |
| `scripts/run_vkd3d_tests.py` | Isolated APFS-cloned Wine harness for running external `vkd3d-proton` `d3d12.exe` conformance suites |

## Current Verification Status

Measured on Apple M5 Max (18-core CPU, macOS 27.3.1, `rustc 1.95.0`):

- **Native Rust Metal 4 workspace tests (`cargo test --workspace`)**: **77/77 passed, 0 failed** (verified both without `MT4_IRCONVERTER_PATH` and with user-supplied `MT4_D3DMETAL_ZIP`; `mt4-sys`, `mt4-hal`, and `mt4-bench` also pass under `MTL_DEBUG_LAYER=1`).
- **Static analysis (`cargo clippy --workspace --all-targets -- -D warnings`)**: **0 warnings** across all 9 crates, tests, and examples.
- **Formal verification (`python3 verification/mt4_ir_z3.py && cargo test -p mt4-ir --test formal_oracle`)**: **13/13 unbounded Z3 SMT theorems proven** (with 68 D3D12 constants synced against `barrier.rs`) and **3/3 bounded operational oracle suites passed**.
- **External `vkd3d-proton` `d3d12.exe` core conformance suite (53 tests)**:
  - **Pure-Rust `mt4-dxbc` (`irconv=no`, zero Apple binaries, zero LLVM, zero Rosetta 2)**: **48 PASS, 2 FAIL, 3 SKIP, 0 CRASH, 0 TIMEOUT** (14.2s elapsed; **48/50 = 96.0%** of runnable tests pass, matching Apple `libmetalirconverter.dylib` pass-for-pass while running 1.62x faster).
  - **Optional `libmetalirconverter.dylib` fallback (`MT4_SHADER_BACKEND=irconv`)**: **48 PASS, 2 FAIL, 3 SKIP, 0 CRASH, 0 TIMEOUT** (23.0s elapsed).
  - Covers device/feature/format support, heaps & placed resources, descriptor heaps & samplers, root signatures, compute & graphics PSOs, CPU/GPU fences & values, RTV/DSV/UAV clears (2D, 2D array, 2D MSAA array, 3D slices), draws & MRT, scissors, copy/barriers, all non-skipped Enhanced Barrier tests (including 262k split-barrier checks and 8k buffer transfers), compute CBV/typed `RWBuffer`, root constants, and `ExecuteIndirect` (direct, indirect count clamping, multi-dispatch, indirect root constants, indirect root descriptors, and indirect VBO offsets).
  - Extended pure-Rust SM4/SM5/SM5.1 probe (`irconv=no`, no Apple binaries) also passes `test_compute_shader_instructions` (235/235), `test_compute_shader_registers` (162/162), `test_uav_load` (301/301), `test_atomic_instructions_dxbc` (159/159), `test_constant_buffer_relative_addressing` (35/35), `test_constant_buffer_sm51` (34/34), `test_cbv_hoisting_sm51` (24/24), `test_depth_read_only_view` (34/34), and `test_draw_depth_no_ps` (22/22).
  - Remaining 2 core failures are unimplemented D3D12 features: `test_execute_indirect_state` (StreamOutput / `SOSetTargets`) and `test_execute_indirect_state_predication` (`SetPredication`).
  - 3 core skips require higher D3D12 tiers not yet advertised: `ExecuteIndirect` Tier 1.1 (1) and `ID3D12Device12` castable formats (2).

### Metal 4 vs Metal 3 A/B Benchmark (`mt4-bench`)

Interleaved warm steady-state runs (`--runs 7 --warmup 2`, Apple M5 Max, 18 CPUs, `thermal=Nominal`, host `loadavg ~20–24`, byte-for-byte parity `error_count=0, mismatch_bytes=0`, seed sensitivity verified):

| Workload | Metal 3 Serial `MTLFence` p50 [range] | Metal 4 Parallel 4T + Unified Encoder p50 [range] | Verdict |
|---|---|---|---|
| `--passes 64 --threads 4 --size 128` | Total `3.937 [2.954..4.823] ms` (CPU encode `1.099 ms`, HW GPU `1.995 ms`) | Total `2.659 [1.668..3.733] ms` (CPU encode `0.483 ms`, HW GPU `1.168 ms`) | **1.48x faster** end-to-end (2.28x faster CPU encode; rank-sum separated, GPU submit/wait bound) |
| `--passes 8 --threads 4 --size 256` | Total `0.902 [0.698..1.894] ms` (CPU encode `0.190 ms`, HW GPU `0.267 ms`) | Total `1.147 [0.748..2.105] ms` (CPU encode `0.229 ms`, HW GPU `0.384 ms`) | **No measurable difference** (overlapping ranges; GPU submit/wait dominated) |

## Prerequisites & Building

### 1. Native Rust Core & Metal 4 GPU Tests

Requires Apple Silicon with macOS 26+ and Xcode command-line tools (`clang` + Metal 4 SDK headers) and Rust 1.80+:

```bash
cargo test --workspace
```

To also run the live DXBC/DXIL shader translation GPU tests, point `MT4_IRCONVERTER_PATH` at your locally installed Apple Metal Shader Converter (`libmetalirconverter.dylib`, with sibling `libdxilconv.dylib` for DXBC):

```bash
MT4_IRCONVERTER_PATH=/path/to/libmetalirconverter.dylib cargo test --workspace
```

To run the standalone Metal 4 GPU examples or the Metal 4 vs Metal 3 A/B benchmark:

```bash
cargo run -p mt4-hal --example hello_compute
cargo run -p mt4-hal --example parallel_encode
cargo run --release -p mt4-bench -- --runs 7 --warmup 2 --passes 64 --threads 4 --size 128
```

To run the formal Z3 SMT proofs and bounded `mt4-ir` operational oracle (requires `pip install z3-solver`):

```bash
python3 verification/mt4_ir_z3.py && cargo test -p mt4-ir --test formal_oracle
```

### 2. ARM64EC Wine PE Shims & Unixlib

Requires an ARM64EC `llvm-mingw` toolchain (`arm64ec-w64-mingw32-gcc`) and Wine 12 (`winebuild`):

```bash
make -C pe LLVM_MINGW=/path/to/llvm-mingw WINE_DIR=/path/to/wine all
```

### 3. External `vkd3d-proton` Conformance Runner

Runs against an isolated APFS copy-on-write clone of your Wine 12 tree so the installed `wine.app` signature is never modified:

```bash
python3 scripts/run_vkd3d_tests.py \
  --suite core \
  --wine-src /path/to/wine \
  --vkd3d-exe /path/to/vkd3d-proton/build-tests/d3d12.exe
```

Environment variables `MT4_WINE_DIR`, `VKD3D_D3D12_EXE`, `MT4_IRCONVERTER_PATH`, and `MT4_D3DMETAL_ZIP` are also supported.

## Shader Translation & Clean-Room Boundary

- Direct3D SM4.0, SM5.0, and SM5.1 DXBC shaders translate directly to MSL 4 in pure Rust via `mt4-dxbc` (`#![forbid(unsafe_code)]`, zero external dependencies, zero LLVM). Set `MT4_SHADER_BACKEND=dxbc` to forbid any fallback, or `MT4_SHADER_BACKEND=irconv` to prefer Apple's converter when configured.
- This repository does **not** bundle or redistribute Apple binaries (`libmetalirconverter.dylib`, `libdxilconv.dylib`, or `D3DMetal.framework`). They are loaded dynamically at runtime only when explicitly provided by the user via `MT4_IRCONVERTER_PATH` (or `MT4_D3DMETAL_ZIP` in test helpers) for DXIL (SM6+) or unsupported SM5 stages.
- All Rust and C code in this repository is clean-room. No source code is copied from DXMT, vkd3d-proton, or other third-party D3D12 implementations.

## Roadmap

- **Completed — Wave 1**: Core D3D12 conformance hardening (`48/50` runnable `vkd3d-proton` core tests passing), dual MIT/Apache-2.0 licensing, and standalone repository hygiene.
- **Completed — Wave 2**: Standalone Metal 4 Rust crates (`mt4-sys`, `mt4-hal`, `mt4-bench`) validated under `MTL_DEBUG_LAYER=1`, plus unbounded Z3 SMT proofs (`verification/mt4_ir_z3.py`) and bounded operational oracle (`crates/mt4-ir/tests/formal_oracle.rs`) uncovering and fixing 12 soundness defects in `mt4-ir`.
- **Completed — Wave 3**: Pure-Rust, zero-LLVM, `#![forbid(unsafe_code)]` DXBC SM4.0/SM5.0/SM5.1 to MSL 4 translator (`crates/mt4-dxbc`) achieving 100% pass-for-pass parity (`48/50`) on the `vkd3d-proton` core suite without Apple's closed-source converter or Rosetta 2.
- **Next**: Pure-Rust DXIL (SM6+) bitcode frontend into `mt4-dxbc`'s MSL 4 backend, StreamOutput (`SOSetTargets`), and `SetPredication`.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
