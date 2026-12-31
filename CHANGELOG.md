# Changelog

All notable changes to `d3d12-mt4` are documented in this file.

## [0.3.0] - 2026-12-31

### Added

- **Structured DXIL CFG region decomposition (`crates/mt4-dxil/src/cfg.rs`, `msl.rs`)**:
  - Replaced the flat whole-function `while (true) { switch (_bb) { ... } }` state machine with natural-loop + structured `if`/`else`/`switch` region lowering and a scoped `bool _run` `Dispatch` fallback for irreducible, multi-entry, or multi-merge subgraphs.
  - Eliminates Apple `MTLCompilerService` XPC crashes (`XPC_ERROR_CONNECTION_INTERRUPTED`, 4.8 GB RAM spike) on 85 KB / 868-block Godot 4.8 `Forward+` clustered PBR SM6.6 uber-shaders, reducing default `-O2` Metal 4 compilation from timeout/crash to ~4 s per shader.
- **Unmodified Godot Engine 4.8-stable `3d/platformer` (`Forward+`, `1280x720`) bring-up on Apple Metal 4**:
  - Captures `docs/images/godot4_platformer_d3d12.png` directly from the Metal 4 SwapChain (`4x MSAA`, `8192x8192` directional shadows, Jolt Physics, `223` real SM6.6 DXIL shaders, `0` exact-black pixels, `0` `[mt4-core]` errors).
  - Measured `119.34 FPS` avg (`mean 8.379 ms`, `p50 8.335 ms`, `p95 9.282 ms`, `p99 13.461 ms`, `min 3.159 ms`, `max 14.005 ms`) warm steady-state across 181 frames after 60 warmup frames on Apple M5 Max (`thermal=Nominal`, persistent `MTL4Archive` PSO cache).
  - Added opt-in SwapChain frame-time telemetry (`MT4_FRAME_STATS_PATH`, `MT4_FRAME_STATS_WARMUP` with `Drop` flush in `mt4-core/src/swapchain.rs`) and atomic shader dumping (`MT4_DUMP_SHADERS_DIR` in `mt4-core/src/pso_cache.rs`).
- **Real-shader corpus validation (`corpus_validate`, `scripts/verify_shader_corpus.py`)**:
  - Batch-scans external PE binaries and shader directories in memory (zero third-party shaders copied into repo), validates WGSL via `naga 31.0.1` (`ValidationFlags::all()`, `Capabilities::all()`), and compiles MSL 3.1/4 via parallel `xcrun -sdk macosx metal -Werror`.
  - Verified **0 `naga` validation failures and 0 `xcrun metal` compile failures** across every emitted shader in **1,182 real shaders**: `vkd3d-proton` + repo fixtures (`642` DXBC: `602` WGSL / `609` MSL 3.1 / `641` MSL 4; `317` DXIL: `210` WGSL + `13` W3C `subgroups` / `239` MSL 3.1 / `277` MSL 4) and Godot 4.8 `Forward+` (`223` SM6.6 DXIL: `152` WGSL + `1` W3C `subgroups` / `189` MSL 3.1 / **`223/223` (100.0%) MSL 4**).
- **SM6.6 direct descriptor-heap indexing (`mt4-dxil`, `mt4-core`)**:
  - Lowered `dx.op.createHandleFromHeap` (opcode `218`) + `AnnotateHandle` (`216`) in `Mt4Bindless` via `BindingLoc::DirectHeap`, wired active CBV/SRV/UAV and Sampler heaps into `[[buffer(0)]]`/`[[buffer(1)]]` on `ArgState`, and returned explicit errors directing `Standalone`/WGSL callers to `mt4-bindless`.
- **WGSL wave/quad intrinsics, read-write storage textures, and DXBC SM5 ops (`mt4-dxbc`, `mt4-dxil`)**:
  - Added W3C WGSL `enable subgroups;` wave/quad intrinsics (`110..=123, 135, 136`), `WgslBindingKind::StorageTextureReadWrite`, DXBC `LdUavTyped`, `ResInfo`, `BufInfo`, `SwapC`, `Gather4`/`Gather4C`/`Gather4Po`/`Gather4PoC`, `F16ToF32`, and `F32ToF16`, plus fixes for duplicate `in_loc`/`out_loc` bindings, `roundEven` → `round`, `v_sample_id` shadowing, `Switch` missing `default`, `TGSM` clamping, `Sint` texture atomics, and deprecated `mem_device_and_threadgroup` barriers.
- **Zero-dependency `npm/mt4-shader-wasm` package**:
  - Added ESM + TypeScript definitions (`index.mjs`, `index.d.ts`, `package.json`, `README.md`), `./scripts/sync_wasm.sh`, and `scripts/verify_npm_package.mjs` (~1.5 MiB WASM, works in browsers, Node.js 18+, Deno, Bun, and Cloudflare Workers).
- **Pure-Rust, zero-dependency WGSL shader backend (`mt4-dxbc`, `mt4-dxil`)**:
  - Added `translate_dxbc_to_wgsl` / `emit_wgsl` (`crates/mt4-dxbc/src/wgsl.rs`) and `translate_dxil_to_wgsl` / `emit_wgsl` (`crates/mt4-dxil/src/wgsl.rs`) sharing `WgslBinding` and `WgslBindingKind` under `#![forbid(unsafe_code)]`, with zero LLVM and zero runtime dependencies (`naga` `31` is `[dev-dependencies]` only).
  - Covers Compute/Vertex/Pixel stages, structured control-flow lowering (zero `continue` inside WGSL `switch` cases for multi-block DXIL CFG), atomic UAV and TGSM buffers, depth comparison textures and samplers, uniformity-safe texture sampling, `@interpolate(flat)` integer stage I/O, and SM6.6 `pack4x8` / `unpack4x8`.
  - Extended `dxbc2msl` and `dxil2msl` CLIs with `--target <msl|wgsl>` (default `msl`) supporting plain WGSL and `--json` binding metadata.
  - Added `naga` validation suites (`ValidationFlags::all()`, `Capabilities::all()`) across all 4 playground presets, SM5 branching/atomics/TGSM/VS/PS/bitfield shaders, real SM6.0 `cs_u0.dxil`, and synthetic multi-block DXIL CS/VS/PS shaders.
- **Live WebGPU Validator & Compute Runner (`mt4-playground-wasm`, `playground/`)**:
  - Added `wgsl_source`, `wgsl_entry_point`, `wgsl_bindings`, and `wgsl_error` fields to the WASM JSON bridge and extended `scripts/verify_playground_wasm.mjs`.
  - Added a Metal 4 (MSL) vs WebGPU (WGSL) target toggle and a zero-CDN browser WebGPU panel (`device.createShaderModule` + `getCompilationInfo()` diagnostics plus explicit `GPUBindGroupLayout` compute dispatch with editable `cb0[0]` inputs and `u0[0..15]` readback).
- **True Metal `MTLHeap` allocation sizing (`mt4-wire` ABI v2, `mt4-core`, `mt4-wine`, `pe/d3d12`)**: Added `Mt4UnixOp::GetResourceAllocationInfo` querying Metal `heapBufferSizeAndAlignWithLength:` and `heapTextureSizeAndAlignWithDescriptor:`, eliminating Godot 4.8 `4x4` placed render-target aliasing artifacts (`0` exact `(0,0,0)` pixels across `1280x720`).
- **Persistent deduplicated Wine `MTL4Archive` PSO cache (`mt4-core`, `mt4-wine`)**: Persists Wine PSO archives at `$HOME/Library/Caches/d3d12-mt4/pso-v2` (disable via `MT4_PSO_CACHE_DIR=0|off`), tracks flushed keys in `shard_keys.bin` with an unattached `lookup_compiler` (0 duplicate warm shards), and holds the shard read lock across `MTL4Compiler` calls.
- **Deterministic `XorShift64` no-panic fuzz tests (`mt4-dxbc`, `mt4-dxil`)**: Added 5,000 seeded fuzz cases (2,500 per crate) exercising container parsing, reflection, disassembly/IR, MSL (bindless & standalone), and WGSL translation.

### Fixed

- **DXIL SM6.6 translation fixes from Unity `GfxDeviceD3D12` startup probing (`crates/mt4-dxil`)**: Added 32-bit wrapping forward relative value references (`ir.rs`), skipped pointer-containing DXC resource wrapper metadata structs, handled pointer `Cast`/`Select`/`ConstVal::Gep`, and implemented SM6.6 `dx.op.unpack4x8` (`219`) and `dx.op.pack4x8` (`220`).
- **D3D12 conformance and fuzz hardening (`pe/d3d12`, `mt4-core`, `mt4-dxbc`, `pe/tests/d3d12_smoke.c`)**:
  - `ID3D12Resource::Map` now preserves `*ppData` unmodified on failure `HRESULT`s (matching `vkd3d-proton` `test_map_resource`; updated `d3d12_smoke.c` F1.5 accordingly).
  - Fixed `D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH` from `0x100` to `0x200` with `CUSTOM` + `WRITE_BACK` + `L0` validation, added Root Signature v1.2 (56-byte static samplers) and register-overlap validation, separated private `temp_buffers` from shared `scratch_buffers` in `EncoderScratch` (`test_copy_texture` now passes), ensured `CommandListState::close` releases its allocator on error, added `ppv == NULL` root-signature validation, copied `DS`/`HS`/`GS` subobjects in pipeline streams, and bounded SM5 `dcl_temps` / `dcl_indexableTemp` / `dcl_tgsm_*` declarations caught by the new fuzz suite.
  - Raised `vkd3d-proton` `--suite all` pass count to `309` PASS (`TIMEOUT` reduced `2 -> 0`, elapsed `133.1s -> 89.0s`) while holding `--suite core` at `50/50 = 100.0%`.

## [0.2.0] - 2026-12-29

### Added

- **Unmodified Godot Engine 4.8-stable (`--rendering-driver d3d12`) bring-up on Apple Metal 4**: Verified unmodified upstream `Godot_v4.8-stable_win64.exe` (`Forward Mobile`) running 74+ SM6.6 DXIL compute, vertex, and pixel shaders (`SceneForwardMobileShaderRD`, `SkyShaderRD`, `ShadowFrustumShaderRD`, `TonemapMobileShaderRD`, `CanvasShaderRD`) through pure-Rust `mt4-dxil` onto Apple Metal 4 with zero LLVM, zero Apple binaries, and zero D3D12 errors. `Forward+` initializes and compiles its clustered shaders with zero MSL/D3D12 errors (`WaveActiveBallot` struct return fix included).
- **`IDXGIOutput1`..`IDXGIOutput6` support (`pe/dxgi/dxgi.c`, `pe/tests/d3d12_smoke.c`)**: Upgraded `Mt4DxgiOutput` to `IDXGIOutput6` (`GetDesc1`, `GetDisplayModeList1`, `FindClosestMatchingMode1`, `GetDisplaySurfaceData1`, `DuplicateOutput`, `DuplicateOutput1`, `SupportsOverlays`, `CheckOverlaySupport`, `CheckOverlayColorSpaceSupport`, `CheckHardwareCompositionSupport`) with smoke-test coverage.
- **`dx.op.viewID.i32` (opcode `138`) in `mt4-dxil`**: Lowered SM6.1 `ViewID` to `0u` when multiview is not advertised, unblocking Godot 4.8 `SceneForwardMobileShaderRD` PSO creation.
- **Prefix `system32` backup and sync (`scripts/install_wine.sh`)**: Added `--prefix DIR` (and default `DIR/wineprefix` for `--yaagl-dir`) so pre-existing DXMT `Wine builtin DLL` files in `system32/` are backed up to `.mt4-orig` and synced cleanly without shadowing `d3d12-mt4` or touching `wine.app`.
- **Standalone direct Metal 3.1+/4 binding mode, reflection, and disassembly/IR APIs (`mt4-dxbc`, `mt4-dxil`)**:
  - Added `MslBindingModel::Standalone`, `MslArgumentSpace`, `StandaloneMslBinding`, `translate_dxbc_standalone`, and `translate_dxil_standalone` emitting direct `[[buffer(0..)]]`, `[[texture(0..)]]`, `[[sampler(0..)]]`, and vertex `[[attribute(0..)]]` parameters verified against `xcrun metal -std=metal3.1 -Wall -Wextra -Wno-unused-function -Werror`.
  - Added public reflection (`reflect_dxbc`, `reflect_dxil`), root-binding inference (`infer_root_binding_plan`), SM4/5 disassembly (`disassemble_dxbc`), and DXIL LLVM 3.7 SSA IR formatting (`format_dxil_ir`).
  - Extended `dxbc2msl` and `dxil2msl` CLIs with `--standalone`, `--binding-model`, `--disasm`, and `--emit-ir` flags plus JSON binding metadata.
- **Browser WebAssembly Shader Playground (`mt4-playground-wasm`, `playground/`, GitHub Pages)**:
  - Added zero-dependency `wasm32-unknown-unknown` compiler crate (~1 MiB) with 4 built-in presets, drag-and-drop `.dxbc`/`.dxil`/`.cso` inspection, standalone vs bindless toggling, Node.js verifier (`scripts/verify_playground_wasm.mjs`), and GitHub Pages deployment workflow (`.github/workflows/pages.yml`).
- **Prebuilt Wine 12 ARM64EC release packaging and installer (`scripts/package_release.py`, `scripts/install_wine.sh`)**:
  - Added deterministic tarball packager (`SHA256SUMS.txt` + optional `--smoke-test` on a `/tmp` APFS CoW Wine clone) and signature-preserving `install`/`restore`/`status` installer that verifies `wine.app` before and after without modifying it.

### Fixed

- **`WaveActiveBallot` aggregate struct return (`crates/mt4-dxil/src/msl.rs`)**: Emit `.f0`/`.f1`/`.f2`/`.f3` field assignments when `dx.op.waveActiveBallot` (opcode `116`) returns `%dx.types.fouruint` (`LlvmType::Struct`), matching `ExtractVal` lowering and fixing Godot 4.8 `Forward+` shader compilation.
- **D3D12 root-binding invalidation (`crates/mt4-ir/src/pass.rs`)**: Clear `root_bindings` when `SetGraphicsRootSignature` or `SetComputeRootSignature` switches to a different root signature (preserving bindings when the same handle is set again), preventing stale out-of-range root parameter indices on subsequent passes.
- **`ID3D12Resource::Map` error contract (`pe/d3d12/d3d12.c`)**: Clear `*ppData` to `NULL` before returning `E_INVALIDARG` or unixlib failure codes.

## [0.1.0] - 2026-12-29

### Added

- **Clean-room split PE/native D3D12 to Metal 4 pipeline**: Workspace crates (`mt4-wire`, `mt4-sys`, `mt4-hal`, `mt4-ir`, `mt4-dxbc`, `mt4-dxil`, `mt4-shader`, `mt4-core`, `mt4-wine`, `mt4-bench`) and thin ARM64EC Wine PE shims (`pe/d3d12`, `pe/dxgi`, `pe/d3d12mt4`) bridged over `__wine_unix_call`. Eight standalone crates (`mt4-wire`, `mt4-ir`, `mt4-dxbc`, `mt4-dxil`, `mt4-sys`, `mt4-hal`, `mt4-shader`, `mt4-core`) are published on crates.io with `docs.rs` support.
- **Standalone safe Metal 4 Rust HAL (`mt4-sys`, `mt4-hal`, `mt4-bench`)**: Compiler-checked `Send`/`Sync` RAII wrappers for `MTL4*` command queues, parallel encoders, unified compute/blit encoders, argument tables, residency sets, archives, and counter heaps, with `hello_compute`, `parallel_encode`, and `triangle_render` examples validated under `MTL_DEBUG_LAYER=1`, plus an interleaved Metal 4 versus Metal 3 A/B benchmark.
- **Pure-Rust, zero-LLVM DXBC and DXIL shader compilers (`mt4-dxbc`, `mt4-dxil`)**: `#![forbid(unsafe_code)]` translators from DXBC (SM4.0/5.0/5.1) and DXIL (LLVM 3.7 bitcode, SM6.0 through SM6.6) directly to MSL 4, covering general multi-block CFG and PHI lowering, bindless resources, UAV atomics and counters, SM6.0 wave and quad intrinsics, SM6.4 packed dot (`Dot2AddHalf`), SM6.6 wave-size validation, FP16 rounding, StreamOutput kernels, and standalone `dxbc2msl` / `dxil2msl` CLIs.
- **Unmodified external Windows Direct3D 12 application bring-up**: Verified unmodified Microsoft `D3D12Multithreading` (`SquidRoom`, SM6.0 DXIL, 3 parallel worker threads, BC1 normal maps, 2x2 PCF shadows, Enhanced Barriers), unmodified Microsoft `D3D12DynamicIndexing` (`occcity`, SM6.0 DXIL unbounded texture arrays, `ExecuteBundle`), unmodified `ocornut/imgui` `example_win32_directx12` (SM4/5 DXBC, waitable SwapChain), and built-in `pe/samples/d3d12_cube.c` (`ResizeBuffers` 640x480 to 800x600) on Apple Metal 4.
- **Core and full `vkd3d-proton` conformance**:
  - 50 of 50 runnable core tests pass (100.0%, 0 failures, 0 crashes, 0 timeouts) and 308 of 447 runnable full non-stress tests pass (68.9%, including 42 pure-Rust DXIL/SM6 passes, 2 timeouts, 0 engine crashes).
  - Compute-lowered StreamOutput (`SOSetTargets`) with primitive assembly, strip winding/cut expansion, atomic `global_fit_prims` budgeting, `BufferFilledSizeLocation` updates, and `D3D12_QUERY_HEAP_TYPE_SO_STATISTICS`.
  - GPU-driven `SetPredication` (`test_execute_indirect_state_predication`: 1,572/1,572), `ExecuteIndirect`, `ExecuteBundle`, `ID3D12GraphicsCommandList8`, waitable SwapChains (`DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`), and opt-in SwapChain backbuffer capture (`MT4_CAPTURE_PATH` / `MT4_CAPTURE_FRAME`).
  - Metal 4 `MTLBufferLayoutStrideDynamic` with all 53 `Mt4VertexFormat` mappings, dual-source blending, cross-domain queue barrier splitting (`ALL_RENDER` versus `ALL_COMPUTE`), 64-parameter bindless root signatures, hardware SRV swizzle, sampler border colors, `A8_UNORM`, sparse MRTs via `StorageModeMemoryless`, texture UAV atomics and clears, RenderPass `NO_ACCESS`/`RESUMING_PASS` handling, and FIFO fence waiter signaling.
- **Formal verification and tooling**: 16 of 16 unbounded Z3 SMT theorems (`verification/mt4_ir_z3.py`, 68 D3D12 constants synced against `crates/mt4-ir/src/barrier.rs`), 3 of 3 bounded operational GPU oracle suites (`crates/mt4-ir/tests/formal_oracle.rs`), isolated APFS-cloned `vkd3d-proton` parallel runner (`scripts/run_vkd3d_tests.py`), detached `tmux`/Ghostty/Terminal offloader (`scripts/run_via_terminal.py`), and GitHub Actions CI.
