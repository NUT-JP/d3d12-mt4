# Changelog

All notable changes to `d3d12-mt4` are documented in this file.

## [Unreleased]

### Added

- **Compute-lowered StreamOutput (`SOSetTargets`) and 50/50 core conformance**: Added end-to-end StreamOutput support across `mt4-wire`, `pe/d3d12/d3d12.c`, `mt4-ir`, `mt4-dxbc`, `mt4-dxil`, `mt4-shader`, and `mt4-core` (including companion compute kernel generation, primitive assembly with odd-triangle strip winding and strip-cut expansion, atomic `global_fit_prims` budgeting across active slots, `BufferFilledSizeLocation` updates, and `D3D12_QUERY_HEAP_TYPE_SO_STATISTICS`). Lifts `vkd3d-proton` core conformance to 50 of 50 runnable tests (100.0%, 0 failures, 0 crashes, 0 timeouts).
- **Live 3D windowed Direct3D 12 SwapChain sample (`pe/samples/d3d12_cube.c`)**: Added a standalone Windows x86_64 Direct3D 12 application rendering a lit rotating 3D cube with `IDXGISwapChain3::Present`, `ResizeBuffers` (640x480 to 800x600), GPU readback verification, and PPM screenshot capture (`docs/images/d3d12_cube.png`).
- **Full `vkd3d-proton` conformance lift to 308 of 587 passes (+101 over Wave 4)**: Cut full-suite timeouts from 65 to 2 and raised pure-Rust DXIL/SM6 passes from 28 to 42 via:
  - Metal 4 `MTLBufferLayoutStrideDynamic` (`MT4_VERTEX_BUFFER_STRIDE_DYNAMIC`) and all 53 `Mt4VertexFormat` mappings, plus `PER_INSTANCE_DATA` with `InstanceDataStepRate == 0`.
  - Dual-source blending (`SRC1_COLOR` through `INV_SRC1_ALPHA`) with integer RTV rejection, slot validation, and render-pass attachment clamping under Metal 4 validation.
  - Cross-domain queue barrier splitting (`ALL_RENDER` versus `ALL_COMPUTE`) in `crates/mt4-ir/src/pass.rs` and `WriteBufferImmediate` render-to-compute synchronization.
  - DXIL SM6.4 `Dot2AddHalf` with precise-math preservation, SM6.6 wave-size range validation against Apple Silicon's 32-lane SIMD width, 16-bit and 64-bit `firstbit_*` overloads, and `IsFrontFace` `0xFFFFFFFF` masking.
  - DXBC MD5 root-signature serialization (`DXBC`/`RTS0`), RenderPass `NO_ACCESS`/`RESUMING_PASS` handling, and dynamically-sized lock-held FIFO fence waiter signaling (`fence_drain_and_signal_locked`).
  - `CopyDescriptorsSimple` and `null_vbv_va` residency lifetime fixes, checked heap/buffer overflow validation, placed MSAA 4 MB alignment checks, layered `Texture2DArray` sub-rect RTV clears, and clamped `clear_depth` across all DSV formats.
- **Standalone CLIs, GPU render example, and strict rustdoc**: Added `dxbc2msl` (`crates/mt4-dxbc`) and `dxil2msl` (`crates/mt4-dxil`) CLIs (`--inspect`, `--json`, `-o`), `crates/mt4-hal/examples/triangle_render.rs`, warning-free `cargo doc --no-deps --workspace` with runnable doctests, and full `MTL_DEBUG_LAYER=1 cargo test --workspace` validation (88 of 88 passing, 0 Metal validation faults).
- **`crates/mt4-dxil`**: Pure-Rust, zero-LLVM, `#![forbid(unsafe_code)]` DXIL (SM6.0-6.6 LLVM 3.7 bitcode) to MSL 4 compiler covering bitstream parsing, module/function SSA IR decoding, DXIL metadata parsing, general multi-block CFG and parallel PHI lowering, compute/vertex/pixel stages, bindless CBV/SRV/UAV/sampler access, UAV atomics and counters, SM6.0 wave and quad intrinsics, and SM6.4/6.6 packed dot and binding handles. Wired into `mt4-shader::CompositeTranslator` ahead of the optional Apple converter fallback.
- **GPU-driven `SetPredication`**: End-to-end wire (`MT4_CMD_SET_PREDICATION`), `mt4-ir` state propagation, and fused Metal 4 compute pre-pass predication for `DrawInstanced`, `DrawIndexedInstanced`, `Dispatch`, `ExecuteIndirect`, `ClearUnorderedAccessView`, `CopyBufferRegion`, and `ClearRenderTargetView`, pushing `vkd3d-proton` core conformance to 49/50 (98.0%) purely in Rust (`test_execute_indirect_state_predication`: 1,572/1,572).
- **Bindless root signatures and UAV counters**: Raised root parameter capacity to 64 (under the 64-DWORD D3D12 limit), enabled unbounded and large bindless SRV/UAV/sampler descriptor tables and per-stage disjoint-visibility static samplers, and implemented validated UAV counter buffers (`ImmAtomicAlloc`/`ImmAtomicConsume` in `mt4-dxbc`, `dx.op.bufferUpdateCounter` in `mt4-dxil`) via `IrDescriptorTableEntry`.
- **Hardware SRV swizzle, sampler border colors, A8_UNORM, sparse MRT, and texture UAV atomics/clears**: Added `mt4_texture_new_view_swizzled` (`MTLTextureSwizzleChannels`), `Mt4SamplerBorderColor`, `Mt4PixelFormat::A8_UNORM`, attachmentless UAV-only render pass dimension inference (with mixed `sample_count` encoder splitting), null RTV/DSV views backed by zero-RAM TBDR `StorageModeMemoryless` textures for sparse MRTs, Metal 4 native `texture*::atomic_fetch_*` and `atomic_compare_exchange_weak` in `mt4-dxbc` and `mt4-dxil`, and compute-based 1D/1DArray/2D/2DArray/3D texture UAV clears.
- **Expanded formal verification and OSS infrastructure**: Added 3 Z3 SMT theorems (`T2c`, `T4f`, `T4g`) bringing `verification/mt4_ir_z3.py` to 16/16 proven invariants; added GitHub Actions CI (`.github/workflows/ci.yml`), `CONTRIBUTING.md`, `SECURITY.md`, `docs/BENCHMARKS.md`, and parallel `--jobs` support in `scripts/run_vkd3d_tests.py`.

## [0.1.0] - 2026-12-28

### Added

- Initial clean-room Shape A D3D12 to Metal 4 translation pipeline (`mt4-wire`, `mt4-sys`, `mt4-hal`, `mt4-ir`, `mt4-dxbc`, `mt4-shader`, `mt4-core`, `mt4-wine`, `mt4-bench`, and ARM64EC PE shims in `pe/`).
- Standalone safe Metal 4 Rust bindings (`mt4-sys`, `mt4-hal`, `mt4-bench`) validated under `MTL_DEBUG_LAYER=1` with `hello_compute` and `parallel_encode` GPU examples.
- Pure-Rust, zero-LLVM, `#![forbid(unsafe_code)]` DXBC SM4.0/5.0/5.1 to MSL 4 translator (`mt4-dxbc`).
- Unbounded Z3 SMT verification suite (`verification/mt4_ir_z3.py`) and bounded operational GPU oracle (`crates/mt4-ir/tests/formal_oracle.rs`) verifying `mt4-ir` TBDR pass optimization and Metal 4 barrier resolution.
- Isolated APFS-cloned `vkd3d-proton` `d3d12.exe` conformance runner (`scripts/run_vkd3d_tests.py`).
