# d3d12-mt4 architecture

`d3d12-mt4` is a clean-room Rust Direct3D 12 to Apple Metal 4 translation pipeline for Apple Silicon (macOS 26+ and Wine 12 ARM64EC). This document explains the two-boundary architecture, the pure-Rust DXBC and DXIL shader pipeline, the ownership model, and the formal verification model.

## Design invariants

1. **Clean-room independence.** All Rust, C, and Objective-C code is written from public Direct3D 12, DXBC/DXIL, and Apple Metal 4 specifications. No code is copied from DXMT, vkd3d-proton, DXVK, or Mesa.
2. **Host Wine bundle invariance.** Tests never modify or re-sign an installed `wine.app` bundle. `scripts/run_vkd3d_tests.py` runs against an isolated APFS copy-on-write clone and verifies the source code signature after every run.
3. **Single owner per piece of state.** `mt4-core` owns all D3D12 objects, descriptor tables, residency sets, and pipeline caches. The PE shims hold no shadow state.
4. **Zero LLVM dependencies.** The Rust workspace links no LLVM libraries. Both DXBC (SM4.0-5.1) and DXIL (SM6.0-6.6) translate directly to MSL 4 in pure Rust under `#![forbid(unsafe_code)]`.
5. **Native-first verification.** Core D3D12 logic, IR optimization, shader translation, and live Metal 4 GPU execution run under `cargo test --workspace` without launching Wine.

## System dataflow (Shape A)

`d3d12-mt4` splits the Wine boundary into a thin ARM64EC C PE shim and a native `aarch64-apple-darwin` Rust engine connected over `__wine_unix_call`.

```mermaid
flowchart LR
    App["Windows x86_64 or ARM64EC App"] --> PE["ARM64EC PE Shims (pe/: d3d12.dll, dxgi.dll, d3d12mt4.dll)"]
    PE -->|"64 KB POD chunks (zero unix_call per Draw/Dispatch)"| Wire["mt4-wire (repr(C) ABI + wire.h)"]
    Wire -->|"Single Close() unix_call"| IR["mt4-ir (#![forbid(unsafe_code)] TBDR & Barrier IR)"]
    IR --> Core["mt4-core (Device, Queues, Heaps, Residency, PSO Cache)"]
    Core --> Shader["mt4-shader (CompositeTranslator)"]
    Shader --> DXBC["mt4-dxbc (Pure-Rust SM4/5 -> MSL 4)"]
    Shader --> DXIL["mt4-dxil (Pure-Rust SM6 LLVM 3.7 -> MSL 4)"]
    Shader -.->|"Optional user-supplied fallback"| IRConv["libmetalirconverter.dylib (dlopen)"]
    Core --> HAL["mt4-hal (Safe RAII Metal 4 Wrappers)"]
    HAL --> Sys["mt4-sys (clang -fobjc-arc mt4_bridge.m)"]
    Sys --> Metal4["Apple Metal 4 GPU (MTL4CommandQueue / MTL4Compiler)"]
```

Command recording (`Draw*`, `Dispatch`, `Copy*`, `ResourceBarrier`, `Set*`, `SetPredication`) writes flat, 8-byte-aligned POD records into thread-local 64 KB chunks inside the PE shim with zero `__wine_unix_call` overhead. When the application calls `ID3D12GraphicsCommandList::Close`, the calling thread crosses `__wine_unix_call` once and immediately runs `mt4-ir` compilation and `MTL4CommandBuffer` encoding in parallel using that command list's `MTL4CommandAllocator`. `ExecuteCommandLists` commits pre-encoded `MTL4CommandBuffer` handles to `MTL4CommandQueue`.

## Pure-Rust zero-LLVM shader compiler

```mermaid
flowchart TD
    Blob["D3D12_SHADER_BYTECODE"] --> Classify{"Container FourCC"}
    Classify -->|"DXBC (SHDR / SHEX)"| Dxbc["mt4-dxbc: SM4.0 / SM5.0 / SM5.1 Decoder"]
    Classify -->|"DXBC (DXIL / ILDB) or raw BC\\xc0\\xde"| Dxil["mt4-dxil: LLVM 3.7 Bitstream + SSA IR + Metadata"]
    Classify -->|"MT4M / MT4A / MTLB"| Direct["DirectMslTranslator"]
    Dxbc --> Abi["Unified Metal 4 Bindless MSL 4 ABI"]
    Dxil --> Abi
    Abi --> Compiler["MTL4Compiler + 256-PSO Sharded MTL4Archive"]
```

Both `mt4-dxbc` and `mt4-dxil` emit MSL 4 against one shared `mt4-core` GPU ABI so DXBC and DXIL stages interoperate across the same graphics pipeline:

- **Root arguments (`[[buffer(2)]]`)**: `Mt4RootArgs` holds inline 32-bit root constants (4-byte aligned) and 64-bit GPU virtual addresses for root descriptors and descriptor tables (8-byte aligned), supporting up to 64 root parameters within the 64-DWORD D3D12 limit.
- **Bindless 24-byte descriptor entries**: Every shader-visible CBV, SRV, UAV, and sampler slot is a 24-byte `IrDescriptorTableEntry` (`{ gpu_va, tex_id, metadata }`). Non-typed buffer UAVs with a counter resource store the counter buffer GPU VA in `tex_id` for `ImmAtomicAlloc`/`ImmAtomicConsume` (`mt4-dxbc`) and `dx.op.bufferUpdateCounter` (`mt4-dxil`).
- **Vertex stage-in and inter-stage I/O**: Vertex attributes start at `[[attribute(11)]]` (`STAGE_IN_ATTRIBUTE_START_INDEX = 11`). Inter-stage outputs match by deterministic `[[user(s_<semantic>_<index>)]]` tags.
- **Static samplers and hardware SRV swizzle**: Static samplers bind at `[[sampler(shader_register)]]`. Non-default SRV `Shader4ComponentMapping` values create native `MTLTextureSwizzleChannels` texture views via `mt4_texture_new_view_swizzled`.
- **DXIL CFG and wave intrinsics**: `mt4-dxil` parses LLVM 3.7 bitstreams (`BLOCKINFO`, scoped abbreviations, VBR/Char6/Array/Blob), decodes SSA instructions and `dx.entryPoints`/`dx.resources` metadata, validates SM6.6 wave-size ranges (`MinimumExpectedWaveLaneCount` and `MaximumExpectedWaveLaneCount`) against Apple Silicon's 32-lane SIMD width, lowers multi-block CFGs with parallel PHI copy temporaries, and maps SM6.0+ wave and quad intrinsics directly to Metal SIMD-group and quad intrinsics (`simd_sum`, `simd_ballot`, `simd_shuffle`, `simd_prefix_exclusive_sum`, `quad_shuffle_xor`, `quad_any`, `quad_all`).
- **Standalone shader CLIs**: `dxbc2msl` (`crates/mt4-dxbc`) and `dxil2msl` (`crates/mt4-dxil`) expose the same pure-Rust translation pipeline from the command line with `--inspect`, `--inspect --json`, and `-o <out.msl>` output for offline auditing and compilation against `xcrun metal -std=metal4.0`.
- **Dynamic vertex strides and dual-source blending**: Vertex buffer layouts use Metal 4 `MTLBufferLayoutStrideDynamic` (`MT4_VERTEX_BUFFER_STRIDE_DYNAMIC`) so runtime `IASetVertexBuffers` strides (including zero-stride and unaligned strides) work without PSO recompilation. Dual-source blending (`SRC1_COLOR`, `INV_SRC1_COLOR`, `SRC1_ALPHA`, `INV_SRC1_ALPHA`) maps `SV_Target0` and `SV_Target1` to `[[color(0), index(0)]]` and `[[color(0), index(1)]]`, validates integer RTV and slot restrictions at PSO creation, and clamps active Metal render-pass attachments to slot 0 during dual-source draws.

## StreamOutput (`SOSetTargets`) lowering

Apple Metal has no fixed-function vertex StreamOutput stage. `d3d12-mt4` lowers D3D12 StreamOutput (`SOSetTargets`, `D3D12_STREAM_OUTPUT_DESC`, and `D3D12_QUERY_HEAP_TYPE_SO_STATISTICS`) to a GPU compute pipeline:

1. At PSO creation, `mt4-dxbc` and `mt4-dxil` emit a companion compute kernel alongside the graphics vertex shader. The kernel pulls vertex attributes from bound vertex buffers (including 16-bit and packed formats and `PER_INSTANCE_DATA` with `InstanceDataStepRate == 0`), executes the vertex shader body, assembles points, lines, triangles, strips (with odd-triangle winding and primitive restart strip-cut expansion), and writes packed `D3D12_SO_DECLARATION_ENTRY` fields into the bound StreamOutput buffers.
2. Before each StreamOutput draw, `mt4_so_prepare` computes a global primitive budget across all active SO slots (`global_fit_prims`), atomically updates each target's `BufferFilledSizeLocation`, and records `D3D12_QUERY_DATA_SO_STATISTICS` counts (`NumPrimitivesWritten` and `PrimitivesStorageNeeded`).
3. If `RasterizedStream != D3D12_SO_NO_RASTERIZED_STREAM`, the normal Metal 4 render draw executes after the StreamOutput compute pass. If `RasterizedStream == D3D12_SO_NO_RASTERIZED_STREAM`, `mt4-core` skips rasterization and executes only the StreamOutput compute pass.

## GPU-driven `ExecuteIndirect` and `SetPredication`

Metal 4 command encoders do not natively expose D3D12 `uint64` buffer predication or indirect root-constant patching. `mt4-core` lowers both without CPU stalls via a fused compute pre-pass (`mt4_indirect_clamp` and `mt4_indirect_patch_top_ab` in `crates/mt4-core/src/device.rs`):

1. Before a render pass with indirect counts, indirect root arguments, or active predication, `mt4-core` opens a pre-pass `MTL4ComputeCommandEncoder` guarded by a queue-stage `ALL -> DISPATCH` device barrier.
2. `mt4_indirect_clamp` reads the optional indirect count buffer and optional 64-bit predication buffer (`EQUAL_ZERO` or `NOT_EQUAL_ZERO`), clamping or zeroing indirect argument structs into scratch memory for `ExecuteIndirect`, predicated direct `DrawInstanced`, `DrawIndexedInstanced`, `Dispatch`, `ClearUnorderedAccessView`, `CopyBufferRegion`, and `ClearRenderTargetView`.
3. `mt4_indirect_patch_top_ab` materializes per-draw `Mt4RootArgs` buffers for indirect root constants and root CBV/SRV/UAV descriptors.
4. A `DISPATCH -> VERTEX | FRAGMENT` (or intra-encoder `DISPATCH -> DISPATCH`) device barrier hands the clamped buffers directly to the subsequent draw or dispatch calls.
5. Sparse MRT null RTV slots (where an active PSO expects a concrete pixel format at an unbound slot) bind a cached zero-RAM Apple TBDR `StorageModeMemoryless` texture with `DontCare` load and store actions so later `SV_TargetN` slots keep their exact index under Metal 4 API validation.

## Ownership and concurrency model

| State | Single owner | Concurrency contract | Reclamation |
|---|---|---|---|
| `Resource`, `Heap`, `Pipeline` | `Device::tables` (`HandleTable` with 64-bit generational handles) | Sharded `RwLock` (`Send + Sync`) | Deferred retirement queue keyed by `MTLSharedEvent` values |
| `MTLResidencySet` | `Device::residency` | Dirty delta queue committed once per `ExecuteCommandLists` | Refcounted alias removal after GPU epoch completes |
| `CommandAllocator` | `CommandAllocatorState` (`MTL4CommandAllocator`) | Exclusive owner (`!Sync`); `reset` checks GPU fence completion | Reused across frames |
| `CommandList` | `CommandListState` (`MTL4CommandBuffer` + scratch pool) | Single-thread record; parallel worker-thread `Close` | Immutable slice committed on `ExecuteCommandLists` |
| `DescriptorHeap` | `DescriptorHeapState` (`StorageModeShared` `MTLBuffer`) | Release-ordered 64-bit atomic stores for 24-byte entries | Resident via `MTLResidencySet`; retired by epoch |
| `PipelineCache` | `PsoCache` (`MTL4Compiler` + 256-PSO `MTL4Archive` shards) | Single-flight deduplication map + atomic temp-file rename | Persisted across runs on disk |
| `SwapChain` | `SwapChainState` (`CAMetalLayer` via `winemac.so`) | Bound to one `CommandQueue` (`wait_drawable` / `signal_drawable`) | Backbuffers tracked as `Handle<ResourceTag>` |

## Formal verification (`mt4-ir`)

TBDR pass optimization (`LoadAction::Clear` folding, `StoreAction::DontCare` inference, slice overlap/coverage) and D3D12-to-Metal 4 barrier resolution are verified at two levels:

1. **Unbounded Z3 SMT proofs (`verification/mt4_ir_z3.py`)**: Checks automated constant parity for all 68 D3D12 constants against `crates/mt4-ir/src/barrier.rs` and proves 16 unbounded `BitVec(32)`/`BitVec(64)`/`BitVec(128)` soundness theorems (`T1a`-`T1d`, `T2a`-`T2c`, `T3`, `T4a`-`T4g`, `T5`).
2. **Bounded operational GPU oracle (`crates/mt4-ir/tests/formal_oracle.rs`)**: Compares compiled `mt4-ir` pass schedules against a reference step-by-step D3D12 memory oracle over exhaustive combinations of clears, draws, discards, array slices, and 3D W-slices.
3. **Cross-domain queue barrier splitting (`crates/mt4-ir/src/pass.rs`)**: `pending_after_queue` tracks render-domain (`ALL_RENDER`) and compute-domain (`ALL_COMPUTE`) upstream barriers separately so a render pass never consumes a queue barrier intended for a subsequent compute pass or `WriteBufferImmediate`.
