# d3d12-mt4

[![CI](https://github.com/NUT-JP/d3d12-mt4/actions/workflows/ci.yml/badge.svg)](https://github.com/NUT-JP/d3d12-mt4/actions/workflows/ci.yml)
[![Playground](https://img.shields.io/badge/playground-WebAssembly-58a6ff.svg)](https://nut-jp.github.io/d3d12-mt4/)
[![mt4-dxbc on crates.io](https://img.shields.io/crates/v/mt4-dxbc.svg?label=mt4-dxbc)](https://crates.io/crates/mt4-dxbc)
[![mt4-dxil on crates.io](https://img.shields.io/crates/v/mt4-dxil.svg?label=mt4-dxil)](https://crates.io/crates/mt4-dxil)
[![docs.rs](https://img.shields.io/docsrs/mt4-dxil?label=docs.rs)](https://docs.rs/mt4-dxil)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Two complementary open-source projects in one clean-room Rust workspace:

1. **Standalone pure-Rust, zero-LLVM DXBC (SM4.0–5.1) & DXIL (SM6.0–6.6) → WebGPU (WGSL) & Metal 3.1+/4 (MSL) shader compilers** (`mt4-dxbc`, `mt4-dxil`, `npm/mt4-shader-wasm`, and the browser playground) — `#![forbid(unsafe_code)]`, portable across macOS, Linux, Windows, Node.js, Deno, Bun, Cloudflare Workers, and browsers with zero native dependencies.
2. **Direct3D 12 to Apple Metal 4 translation runtime** (`mt4-hal`, `mt4-ir`, `mt4-core`, `mt4-wine`, `pe/`) — running unmodified Windows x86_64 D3D12 3D games and engines on Apple Silicon (macOS 26+ and Wine 12 ARM64EC) with zero LLVM, zero Apple shader binaries, and zero Rosetta 2.

**[Try the Live WebAssembly & WebGPU Shader Playground →](https://nut-jp.github.io/d3d12-mt4/)** — drop any `.dxbc`, `.dxil`, or `.cso` shader in your browser to inspect SM4/5 disassembly or DXIL SSA IR, reflection bindings, emitted WebGPU WGSL or Metal Shading Language, and validate/run compute shaders live via WebGPU with zero server uploads and zero LLVM.

![Unmodified Godot Engine 4.8-stable 3D Platformer (Forward+, 223 SM6.6 DXIL shaders, 4x MSAA, 8K shadows) rendered on Apple Metal 4 via d3d12-mt4](docs/images/godot4_platformer_d3d12.png)

*Unmodified Godot Engine 4.8-stable `3d/platformer` (`--rendering-driver d3d12 --rendering-method forward_plus`, `1280x720`, 4x MSAA, 8192×8192 directional shadows, Jolt Physics, 223 real SM6.6 DXIL shaders) translated by pure-Rust `mt4-dxil` and `d3d12-mt4` onto Apple Metal 4 (119.34 FPS warm steady-state, p50 8.335 ms on Apple M5 Max, zero LLVM, zero Apple binaries, zero Rosetta 2).*

## Verified unmodified external Direct3D 12 apps

All screenshots below come directly from the Metal 4 SwapChain backbuffer of unmodified upstream Windows x86_64 `.exe` binaries running through Wine 12 ARM64EC, `d3d12-mt4`, and pure-Rust `mt4-dxbc` / `mt4-dxil` (`irconv=no`, zero LLVM, zero Rosetta 2):

| Unmodified Windows D3D12 app | Shader pipeline and exercised features | Captured Metal 4 frame |
|---|---|---|
| Godot Engine 4.8-stable `3d/platformer` (`Forward+`, `--rendering-driver d3d12`, `1280x720`) | Pure-Rust `mt4-dxil` (223 SM6.6 DXIL shaders with structured CFG lowering), clustered PBR lighting, 4x MSAA, 8192×8192 directional shadows, Jolt Physics, persistent `MTL4Archive` PSO cache (`119.34 FPS` avg / `p50 8.335 ms` / `p95 9.282 ms` / `p99 13.461 ms` warm steady-state on Apple M5 Max, 0 `[mt4-core]` errors) | ![Godot 4.8 Forward+ 3D Platformer on Metal 4](docs/images/godot4_platformer_d3d12.png) |
| Godot Engine 4.8-stable (`Forward Mobile`, `--rendering-driver d3d12`) | Pure-Rust `mt4-dxil` (74+ SM6.6 DXIL compute/vertex/pixel shaders: `SceneForwardMobileShaderRD`, `SkyShaderRD`, `ShadowFrustumShaderRD`, `TonemapMobileShaderRD`, `CanvasShaderRD`), procedural sky, directional and omni PBR lighting with shadows, ACES tonemapping, `IDXGIOutput6` display query | ![Godot 4.8 D3D12 on Metal 4](docs/images/godot4_d3d12.png) |
| Microsoft `D3D12Multithreading` (`SquidRoom`) | Pure-Rust `mt4-dxil` (SM6.0 DXIL), 3 parallel worker threads (`ID3D12GraphicsCommandList8`), Enhanced Barriers (`CreateCommittedResource3`), BC1 normal maps, 2x2 PCF shadows | ![D3D12Multithreading on Metal 4](docs/images/d3d12_multithreading.png) |
| Microsoft `D3D12DynamicIndexing` (`occcity`) | Pure-Rust `mt4-dxil` (SM6.0 DXIL), unbounded `Texture2D[]` dynamic indexing, `D3D12_COMMAND_LIST_TYPE_BUNDLE` (`ExecuteBundle`), BC1 textures, `D32_FLOAT` depth | ![D3D12DynamicIndexing on Metal 4](docs/images/d3d12_dynamic_indexing.png) |
| `ocornut/imgui` (`example_win32_directx12`) | Pure-Rust `mt4-dxbc` (SM4/5 via `d3dcompiler_47.dll`), `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`, font atlas upload, dynamic VB/IB, scissor rects, alpha blending | ![Dear ImGui DX12 on Metal 4](docs/images/imgui_dx12.png) |
| Built-in `pe/samples/d3d12_cube.c` | Pure-Rust `mt4-dxbc`, `IDXGISwapChain3::Present`, live `ResizeBuffers` (640x480 to 800x600), GPU readback check | ![d3d12_cube on Metal 4](docs/images/d3d12_cube.png) |

## Architecture

`d3d12-mt4` splits the Wine boundary into two components. See the [architecture guide](docs/ARCHITECTURE.md) for dataflow diagrams, the ownership table, and the shader ABI specification.

1. **Thin ARM64EC PE shims (`pe/`)**: Minimal C COM wrappers (`d3d12.dll`, `dxgi.dll`, `d3d12mt4.dll`) serialize command list recording into a flat, 8-byte-aligned POD wire stream (`pe/include/wire.h`, generated from `mt4-wire`) with no shadow state on the PE side.
2. **Native `aarch64-apple-darwin` Rust core (`crates/`)**: Single owner of D3D12 state, command-stream IR compilation, pure-Rust shader compilation, Metal 4 encoding, residency management, and pipeline caching, bridged to Wine over `__wine_unix_call` (`d3d12mt4.so`).

Apple `clang -fobjc-arc` compiles every Objective-C Metal 4 selector against the Xcode macOS SDK inside `crates/mt4-sys/objc/mt4_bridge.m` so the compiler checks every protocol signature. The Rust workspace links zero LLVM libraries.

### Workspace layout

| Crate or directory | Role |
|---|---|
| `crates/mt4-wire` | `#[repr(C)]` POD command stream, Wine unixlib ABI structs, and C header generator (`gen-wire-h`) with `_Static_assert` layout parity |
| `crates/mt4-sys` | Objective-C Metal 4 C-ABI bridge (`mt4_bridge.m`) and Rust FFI declarations |
| `crates/mt4-hal` | Safe RAII Metal 4 Rust wrappers (`Mt4Device`, `Mt4CommandQueue`, `Mt4CommandBuffer`, `Mt4RenderEncoder`, `Mt4ComputeEncoder`, `Mt4ArgumentTable`, `Mt4ResidencySet`, `Mt4Compiler`, `Mt4Archive`, `Mt4CounterHeap`) plus GPU examples (`hello_compute`, `parallel_encode`, `triangle_render`) |
| `crates/mt4-ir` | `#![forbid(unsafe_code)]` POD stream decoder, pass segmenter, TBDR `LoadAction::Clear` and `StoreAction::DontCare` optimizer, cross-domain queue barrier splitter, and legacy plus Enhanced Barrier to Metal 4 stage barrier resolver |
| `crates/mt4-dxbc` | Clean-room, zero-LLVM, `#![forbid(unsafe_code)]`, zero-dependency DXBC SM4.0, SM5.0, and SM5.1 to MSL 3.1+/4 and WebGPU WGSL translator (bindless and standalone direct-binding modes), reflection API, SM4/5 disassembler, StreamOutput kernel generator, and `dxbc2msl` CLI |
| `crates/mt4-dxil` | Clean-room, zero-LLVM, `#![forbid(unsafe_code)]` DXIL (LLVM 3.7 bitcode, SM6.0 through SM6.6) to MSL 3.1+/4 and WebGPU WGSL compiler (bindless and standalone direct-binding modes), reflection API, SSA IR formatter, StreamOutput kernels, and `dxil2msl` CLI |
| `crates/mt4-playground-wasm` | Zero-dependency WebAssembly bridge (`wasm32-unknown-unknown`) powering the browser Shader Playground (`playground/`) and `npm/mt4-shader-wasm` with MSL/WGSL output and live WebGPU validation/compute execution |
| `npm/mt4-shader-wasm` | Zero-dependency ESM + TypeScript wrapper around `mt4_playground_wasm.wasm` for browsers, Node.js 18+, Deno, Bun, and Cloudflare Workers (`translateToWgsl`, `translateToMsl`, `createShaderCompiler`) |
| `crates/mt4-shader` | `ShaderTranslator` trait, `DirectMslTranslator`, `DxbcMslTranslator`, `DxilMslTranslator`, `CompositeTranslator`, and an optional dynamic C-ABI loader (`MetalIrConverterTranslator`) for user-supplied Apple `libmetalirconverter.dylib` |
| `crates/mt4-core` | D3D12 device, queues, allocators, parallel `Close()` command list compiler, bindless 24-byte `IrDescriptorTableEntry` heaps, 64-parameter root signatures, dynamic vertex strides, dual-source blending, compute-lowered StreamOutput (`SOSetTargets`), epoch-batched residency and deferred retirement, single-flight sharded PSO cache, heaps and placed resources, query heaps, sparse MRT support, and GPU-driven `ExecuteIndirect` and `SetPredication` |
| `crates/mt4-wine` | Native `cdylib` (`d3d12mt4.so`) exposing the Wine unixlib entry point and `winemac.so` `CAMetalLayer` presentation bridge |
| `crates/mt4-bench` | Standalone interleaved Metal 4 versus Metal 3 serial-`MTLFence` A/B benchmark with byte-for-byte parity checks and separate hardware GPU timestamp passes |
| `verification/mt4_ir_z3.py` | Unbounded Z3 SMT proof suite (`BitVec(32)`, `BitVec(64)`, `BitVec(128)`) with automated 68-constant parity checks against `crates/mt4-ir/src/barrier.rs` |
| `.agents/skills/verify-mt4-ir` | Project-local formal verification skill pairing `verification/mt4_ir_z3.py` with the bounded operational GPU oracle (`crates/mt4-ir/tests/formal_oracle.rs`) |
| `pe/` | ARM64EC PE COM shims (`d3d12.dll`, `dxgi.dll`, `d3d12mt4.dll`), `d3d12_smoke.exe`, and the live 3D SwapChain sample `pe/samples/d3d12_cube.c` (`d3d12_cube.exe`) |
| `scripts/install_wine.sh` | Signature-preserving drop-in installer (`install`, `restore`, `status`) for prebuilt ARM64EC Wine 12 binaries (verifies `wine.app` before and after; never touches `wine.app`) |
| `scripts/package_release.py` | Reproducible release packager producing deterministic Wine 12 ARM64EC and shader-tool tarballs plus `SHA256SUMS.txt` (with optional `--smoke-test` against a `/tmp` APFS CoW Wine clone) |
| `scripts/run_vkd3d_tests.py` | Parallel, isolated APFS-cloned Wine runner for external `vkd3d-proton` `d3d12.exe` conformance suites (with optional `--via` detached terminal offloading and `--reuse-clone`) |
| `scripts/run_via_terminal.py` | macOS detached command runner that offloads Wine workloads to a non-IDE `tmux` session, `Ghostty.app`, or `Terminal.app` while streaming output and exit codes |

## Current verification status

Measured on Apple M5 Max (18-core CPU, macOS 27.3.1, `rustc 1.95.0`):

- **Workspace tests (`MTL_DEBUG_LAYER=1 cargo test --workspace`)**: 113 of 113 passed (110 unit and integration tests including `naga` WGSL validation, structured DXIL CFG tests, and 5,000 `XorShift64` fuzz cases, plus 3 doctests), 0 failed, 0 ignored, and 0 Metal API Validation faults with zero Apple binaries configured.
- **Static analysis and rustdoc (`cargo clippy --workspace --all-targets -- -D warnings && RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace`)**: 0 warnings across all 10 crates, binaries, tests, and examples.
- **Standalone Metal 4 render example (`MTL_DEBUG_LAYER=1 cargo run -p mt4-hal --example triangle_render`)**: Passes pixel readback and PPM output verification under Metal API Validation.
- **Formal verification (`python3 verification/mt4_ir_z3.py && cargo test -p mt4-ir --test formal_oracle`)**: 16 of 16 unbounded Z3 SMT theorems proven (68 D3D12 constants synced against `crates/mt4-ir/src/barrier.rs`) and 3 of 3 bounded operational oracle suites passed.
- **Zero LLVM check (`cargo tree --workspace | grep -i llvm`)**: Empty output.
- **Live 3D Direct3D 12 SwapChain apps**: Unmodified **Godot Engine 4.8-stable** `3d/platformer` (`--rendering-driver d3d12 --rendering-method forward_plus`, `1280x720`, 4x MSAA, 8K directional shadows, 223 SM6.6 DXIL shaders, `119.34 FPS` avg / `p50 8.335 ms` / `p95 9.282 ms` / `p99 13.461 ms` warm steady-state on Apple M5 Max, 181 measured frames after 60 warmup, thermal nominal, 0 `[mt4-core]` errors, 0 exact-black pixels), **Godot Engine 4.8-stable** `Forward Mobile` (74+ SM6.6 DXIL shaders, 0 D3D12 errors), unmodified Microsoft `D3D12Multithreading` (SM6.0 DXIL), unmodified Microsoft `D3D12DynamicIndexing` (SM6.0 DXIL + `ExecuteBundle`), unmodified `ocornut/imgui` `example_win32_directx12` (SM4/5 DXBC + waitable SwapChain), and built-in `pe/samples/d3d12_cube.c` (with `ResizeBuffers` 640x480 to 800x600) all render and pass frame verification on Apple Metal 4.

### Real-world shader corpus validation

Validated via `python3 scripts/verify_shader_corpus.py --verify-metal` (`naga 31.0.1` `ValidationFlags::all()` + `Capabilities::all()`, and batched `xcrun -sdk macosx metal -Werror`) without copying third-party shaders into the repository:

| Corpus | Format | VS/PS/CS | WGSL (`naga` valid) | MSL 3.1 standalone `xcrun metal` | MSL 4 bindless `xcrun metal` | Validation / compile fails |
|---|---|---:|---:|---:|---:|---:|
| `vkd3d-proton` `d3d12.exe` + repo fixtures (1,167 unique containers) | DXBC (SM4/5) | 642 | 602/642 (93.8%) | 609/642 (94.9%) | 641/642 (99.8%) | **0** `naga`, **0** `xcrun metal` |
| `vkd3d-proton` `d3d12.exe` + repo fixtures | DXIL (SM6.0–6.6) | 317 | 210/317 (66.2%, +13 W3C `subgroups`) | 239/317 (75.4%) | 277/317 (87.4%) | **0** `naga`, **0** `xcrun metal` |
| Godot 4.8-stable `3d/platformer` (`Forward+`, dumped live) | DXIL (SM6.6) | 223 | 152/223 (68.2%, +1 W3C `subgroups`) | 189/223 (84.8%) | 223/223 (100.0%) | **0** `naga`, **0** `xcrun metal` |

Remaining non-emitted shaders explicitly return typed errors for features outside the target's baseline (e.g., unbounded descriptor arrays, sampler feedback, RT acceleration structures, 64-bit scalars in baseline WGSL, or SM6.6 `createHandleFromHeap` outside `mt4-bindless`). Across **1,182 real shaders**, **every emitted WGSL and MSL shader passes `naga` and `xcrun metal -Werror` with zero errors**.

- **External `vkd3d-proton` `d3d12.exe` conformance (pure Rust `mt4-dxbc` and `mt4-dxil`, `irconv=no`, zero Apple binaries, zero LLVM, zero Rosetta 2, `--jobs 4`)**:
  - **Core suite (53 tests, `--suite core`)**: 50 PASS, 0 FAIL, 3 SKIP, 0 CRASH, 0 TIMEOUT (50 of 50 runnable tests pass, or 100.0%, in 18.2 s). Passes include compute-lowered StreamOutput (`SOSetTargets` in `test_execute_indirect_state`), GPU-driven `SetPredication` (`test_execute_indirect_state_predication`: 1,572 of 1,572), `ExecuteIndirect` (direct, indirect count clamping, multi-dispatch, indirect root constants, indirect root descriptors, and indirect VBO offsets), all non-skipped Enhanced Barrier tests, sparse MRT, RTV/DSV/UAV clears, and compute CBV and `RWBuffer` workloads. The 3 skips require unadvertised tiers (`ExecuteIndirect` Tier 1.1 and `ID3D12Device12` castable formats).
  - **Full non-stress suite (587 tests, `--suite all`)**: 308 PASS, 133 FAIL, 141 SKIP, 3 CRASH, 2 TIMEOUT (103.9 s at default `--timeout 15`; `test_typed_buffers_many_objects_{dxbc,dxil}` also timed out at `--timeout 35`, while `test_clear_unordered_access_view_buffer` stopped crashing and now fails cleanly). This total includes pure-Rust DXIL and SM6 passes covering `test_shader_instructions_dxil`, `test_atomic_instructions_dxil`, `test_bindless_cbv_dxil`, `test_bindless_srv_dxil`, `test_bindless_uav_dxil`, `test_bindless_uav_counter_dxil`, `test_bindless_samplers_dxil`, `test_dual_source_blending_dxil`, `test_face_culling_dxil`, `test_instance_id_dxil`, `test_shader_sm64_packed`, `test_shader_sm66_wave_size`, `test_fp16_rounding_behavior_sm62`, `test_derivative_hoisting_dxil`, `test_memory_model_uav_coherence_thread_group_dxil`, and `test_render_a8_dxil`. All 3 `CRASH` entries are upstream `vkd3d-proton` guest test bugs (omitting `return;` after `skip(); destroy_test_context();`); `d3d12-mt4` has 0 crashes.

### Metal 4 vs Metal 3 benchmark (`mt4-bench`)

Interleaved warm steady-state runs (`--runs 7 --warmup 2`, Apple M5 Max, 18 CPUs, `thermal=Nominal`, `error_count=0`, `mismatch_bytes=0`, `seed_sensitivity_verified=true`). See the [benchmark report](docs/BENCHMARKS.md) for host state, timing separation methodology, and reproduction commands.

| Workload | Metal 3 serial `MTLFence` p50 [min..max] | Metal 4 parallel 4T + unified encoder p50 [min..max] | Verdict and limiter |
|---|---|---|---|
| `--passes 64 --threads 4 --size 128` | Total `3.190 [2.804..4.058] ms` (CPU encode `0.771 ms`) | Total `2.166 [1.727..3.261] ms` (CPU encode `0.327 ms`) | Faster (1.47x end-to-end; 2.36x CPU encode, rank-sum separated). Limiter: GPU execution and submit/wait. |
| `--passes 32 --threads 4 --size 128` | Total `1.665 [1.339..2.338] ms` (CPU encode `0.387 ms`) | Total `1.480 [0.959..1.687] ms` (CPU encode `0.194 ms`) | No measurable end-to-end difference (1.99x faster CPU encode with separated ranges). Limiter: GPU submit/wait. |
| `--passes 8 --threads 4 --size 256` | Total `0.585 [0.556..1.357] ms` (CPU encode `0.121 ms`) | Total `0.616 [0.585..1.082] ms` (CPU encode `0.083 ms`) | No measurable difference. Limiter: GPU submit/wait at low pass counts. |

## Prerequisites and building

### Install prebuilt Wine 12 ARM64EC binaries (GitHub Releases)

Download `d3d12-mt4-v0.3.0-macos-arm64-wine12-arm64ec.tar.gz` (and `SHA256SUMS.txt`) from the [v0.3.0 release](https://github.com/NUT-JP/d3d12-mt4/releases/tag/v0.3.0), unpack it, and install without `llvm-mingw` or Rust:

```bash
tar -xzf d3d12-mt4-v0.3.0-macos-arm64-wine12-arm64ec.tar.gz
./install_wine.sh install --wine-dir /path/to/wine [--prefix /path/to/wineprefix]
# Or for a Yaagl app support dir (auto-syncs DIR/wineprefix/drive_c/windows/system32):
./install_wine.sh install --yaagl-dir "/path/to/Yaagl ZZZ OS"
# Run the bundled smoke test:
WINEDLLOVERRIDES="d3d12,dxgi,d3d12mt4=b" /path/to/wine/bin/wine samples/d3d12_smoke.exe
# Restore original Wine DLLs anytime:
./install_wine.sh restore --wine-dir /path/to/wine [--prefix /path/to/wineprefix]
```

`install_wine.sh` backs up any existing `d3d12.dll` / `dxgi.dll` (including pre-existing DXMT builtin copies in `system32/` when `--prefix` or `--yaagl-dir` is given), never modifies `wine.app`, and verifies `codesign --verify --deep --strict` on `wine.app` before and after installation.

### Install standalone shader CLIs (`crates.io` or WebAssembly)

The pure-Rust DXBC and DXIL shader translators (`mt4-dxbc`, `mt4-dxil`) and IR crates (`mt4-wire`, `mt4-ir`) build on macOS, Linux, Windows, and `wasm32-unknown-unknown` with zero LLVM dependencies and no Metal 4 GPU required:

```bash
cargo install mt4-dxbc
cargo install mt4-dxil

# Inspect metadata, disassemble SM4/5, or dump DXIL LLVM 3.7 SSA IR
dxbc2msl shader.dxbc --inspect --json
dxbc2msl shader.dxbc --disasm
dxil2msl shader.dxil --emit-ir

# Emit standalone direct Metal 3.1+/4 bindings ([[buffer(0..)]], [[texture(0..)]], [[sampler(0..)]])
dxbc2msl shader.dxbc --standalone -o shader.metal
dxil2msl shader.dxil --standalone --json

# Emit WebGPU Shading Language (WGSL) with @group(0) @binding(N) metadata
dxbc2msl shader.dxbc --target wgsl -o shader.wgsl
dxil2msl shader.dxil --target wgsl --json
```

Rust library API:

```rust
let refl = mt4_dxil::reflect_dxil(dxil_bytes)?;
let ir = mt4_dxil::format_dxil_ir(dxil_bytes)?;
let out = mt4_dxil::translate_dxil_standalone(dxil_bytes)?;
// out.translation.msl_source compiles directly with `xcrun metal -std=metal3.1`
// out.bindings maps every D3D register/space to its direct Metal slot index
```

JavaScript / TypeScript / WebAssembly API (`npm/mt4-shader-wasm`, zero dependencies, ~1.5 MiB WASM — works in browsers, Node.js 18+, Deno, Bun, and Cloudflare Workers):

```js
import { translateToWgsl, translateToMsl, createShaderCompiler } from "./npm/mt4-shader-wasm/index.mjs";

const wgsl = await translateToWgsl(dxilOrDxbcBytes);
// wgsl.wgsl_source, wgsl.entry_point, wgsl.bindings (@group/@binding metadata)

const compiler = await createShaderCompiler();
const msl = compiler.translateToMsl(dxilOrDxbcBytes, { bindingModel: "standalone" });
```

Published crates and API docs:
- Pure-Rust (macOS, Linux, Windows): [`mt4-wire`](https://crates.io/crates/mt4-wire) ([docs.rs](https://docs.rs/mt4-wire)), [`mt4-ir`](https://crates.io/crates/mt4-ir) ([docs.rs](https://docs.rs/mt4-ir)), [`mt4-dxbc`](https://crates.io/crates/mt4-dxbc) ([docs.rs](https://docs.rs/mt4-dxbc)), [`mt4-dxil`](https://crates.io/crates/mt4-dxil) ([docs.rs](https://docs.rs/mt4-dxil))
- Apple Silicon Metal 4 (macOS 26+): [`mt4-sys`](https://crates.io/crates/mt4-sys) ([docs.rs](https://docs.rs/mt4-sys)), [`mt4-hal`](https://crates.io/crates/mt4-hal) ([docs.rs](https://docs.rs/mt4-hal)), [`mt4-shader`](https://crates.io/crates/mt4-shader) ([docs.rs](https://docs.rs/mt4-shader)), [`mt4-core`](https://crates.io/crates/mt4-core) ([docs.rs](https://docs.rs/mt4-core))

### Native Rust core and Metal 4 GPU tests

Building the full workspace requires Apple Silicon with macOS 26+, Xcode Command Line Tools (`clang` and Metal 4 SDK headers), and Rust 1.87+. The pure-Rust crates (`mt4-wire`, `mt4-ir`, `mt4-dxbc`, `mt4-dxil`) build and test without a Metal 4 GPU.

Run all workspace unit, integration, and GPU tests:

```bash
cargo test --workspace
```

Run the pure-Rust crates on any host (Linux, Windows, or macOS) without a Metal 4 GPU:

```bash
cargo test -p mt4-wire -p mt4-ir -p mt4-dxbc -p mt4-dxil
```

Run with an optional user-supplied Apple Metal Shader Converter (`libmetalirconverter.dylib`, with sibling `libdxilconv.dylib` for DXBC):

```bash
MT4_IRCONVERTER_PATH=/path/to/libmetalirconverter.dylib cargo test --workspace
```

Run the standalone Metal 4 GPU examples, shader CLIs, and A/B benchmark:

```bash
cargo run -p mt4-hal --example hello_compute
cargo run -p mt4-hal --example parallel_encode
cargo run -p mt4-hal --example triangle_render -- --ppm /tmp/triangle.ppm
cargo run -p mt4-dxbc --bin dxbc2msl -- shader.dxbc --inspect --json
cargo run -p mt4-dxil --bin dxil2msl -- shader.dxil -o shader.msl
cargo run --release -p mt4-bench -- --runs 7 --warmup 2 --passes 64 --threads 4 --size 128
```

Run the formal Z3 SMT proofs and bounded `mt4-ir` operational oracle (requires `pip install z3-solver`):

```bash
python3 verification/mt4_ir_z3.py && cargo test -p mt4-ir --test formal_oracle
```

### ARM64EC Wine PE shims and unixlib

Building the Wine shims requires an ARM64EC `llvm-mingw` toolchain (`arm64ec-w64-mingw32-gcc`) and Wine 12 (`winebuild`):

```bash
make -C pe LLVM_MINGW=/path/to/llvm-mingw WINE_DIR=/path/to/wine all
```

### External `vkd3d-proton` conformance runner

`scripts/run_vkd3d_tests.py` runs against an isolated APFS copy-on-write clone of your Wine 12 tree and verifies the source `wine.app` code signature after every run:

```bash
python3 scripts/run_vkd3d_tests.py \
  --suite core \
  --jobs 4 \
  --wine-src /path/to/wine \
  --vkd3d-exe /path/to/vkd3d-proton/build-tests/d3d12.exe
```

When launching long Wine runs from an IDE on macOS, pass `--via auto` (or set `MT4_VKD3D_VIA=auto`) and `--reuse-clone` (or `MT4_WINE_CLONE_DIR`) to detach Wine under a non-IDE `tmux` session, `Ghostty.app`, or `Terminal.app` and reuse one stable APFS clone path across runs:

```bash
python3 scripts/run_vkd3d_tests.py \
  --via auto \
  --reuse-clone /tmp/d3d12-mt4-wine-cache \
  --suite all \
  --jobs 4 \
  --wine-src /path/to/wine \
  --vkd3d-exe /path/to/vkd3d-proton/build-tests/d3d12.exe
```

To avoid opening a temporary Ghostty window on each run, start a `tmux` session once from Ghostty or Terminal (`tmux new-session -d -s mt4-wine`). `--via auto` detects that session, verifies its server does not descend from an IDE, and runs workloads inside an ephemeral `tmux` window. You can also wrap any other Wine command directly with `python3 scripts/run_via_terminal.py -- <command>`.

You can also pass `MT4_WINE_DIR`, `VKD3D_D3D12_EXE`, `MT4_IRCONVERTER_PATH`, `MT4_D3DMETAL_ZIP`, `MT4_VKD3D_VIA`, `MT4_TMUX_SESSION`, and `MT4_WINE_CLONE_DIR` through environment variables.

## Shader translation and clean-room boundary

- Direct3D SM4.0, SM5.0, and SM5.1 DXBC shaders translate directly to MSL 4 in pure Rust via `mt4-dxbc` (`#![forbid(unsafe_code)]`, zero external dependencies, zero LLVM).
- Direct3D SM6.0 through SM6.6 DXIL (LLVM 3.7 bitcode) shaders translate directly to MSL 4 in pure Rust via `mt4-dxil` (`#![forbid(unsafe_code)]`, zero LLVM).
- `mt4-shader::CompositeTranslator` runs `mt4-dxbc` and `mt4-dxil` first. Set `MT4_SHADER_BACKEND=dxbc` or `MT4_SHADER_BACKEND=dxil` to forbid fallback, or `MT4_SHADER_BACKEND=irconv` to prefer Apple's converter when configured.
- This repository does not bundle or redistribute Apple binaries (`libmetalirconverter.dylib`, `libdxilconv.dylib`, or `D3DMetal.framework`). They load dynamically via `dlopen` only when the user supplies `MT4_IRCONVERTER_PATH` (or `MT4_D3DMETAL_ZIP` in test helpers).
- All Rust, C, and Objective-C code in this repository is clean-room. No source code is copied from DXMT, vkd3d-proton, DXVK, or Mesa.

## Documentation

- [Architecture guide](docs/ARCHITECTURE.md): Split PE/native dataflow, shader ABI, GPU-driven predication, ownership model, and formal verification overview.
- [Benchmark report](docs/BENCHMARKS.md): Metal 4 versus Metal 3 A/B measurements, hardware GPU timings, and shader-translation elapsed times.
- [Contributing guide](CONTRIBUTING.md): Clean-room policy, local test commands, and coding standards.
- [Security policy](SECURITY.md): Security boundaries and vulnerability reporting.
- [Changelog](CHANGELOG.md): Release history.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
