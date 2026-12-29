# Changelog

All notable changes to `d3d12-mt4` are documented in this file.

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
