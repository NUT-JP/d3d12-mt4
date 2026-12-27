# d3d12-mt4 Architecture Specification

> Standalone clean-room Rust D3D12 → Apple Metal 4 translation pipeline for Apple Silicon (macOS 26/27 + Wine 12 ARM64EC / CrossArchitecture).

## 1. Non-Negotiable Invariants

1. **Strict isolation from `~/project/MacGaming/dxmt`**: `dxmt/AGENTS.md` forbids AI-generated code for contributions to DXMT. This repository is an independent clean-room project; never edit or commit inside `~/project/MacGaming/dxmt`.
2. **`wine.app` signature invariance**: Never modify or re-sign `~/Library/Application Support/Yaagl ZZZ OS/wine/lib/wine/aarch64-unix/wine.app` (preserves Apple `com.apple.developer.cross-architecture-support`).
3. **Single owner per piece of state**: Every resource, command stream, descriptor table, residency set, and PSO cache entry has exactly one owning module and thread-safety contract.
4. **Native-first verification**: Core D3D12 logic, IR optimization, barrier resolution, and live Metal 4 GPU execution must be testable via `cargo test` on macOS without launching Wine.

---

## 2. System Trace (Verified Ground Truth)

All touched boundaries verified on the target host (Apple M5 Max, macOS 27.3.1, `rustc 1.95.0`):

1. **Guest Windows App (`x86_64` PE)**:
   - Calls `dxgi.dll` (`CreateDXGIFactory2`, `CreateSwapChainForHwnd`, `GetBuffer`, `Present`) and `d3d12.dll` (`D3D12CreateDevice`, `CreateCommandQueue`, `CreateCommandAllocator`, `CreateCommandList`, `CreateCommittedResource`, `CreateDescriptorHeap`, `CreateRootSignature`, `Create*PipelineState`, `CreateFence`, `Close`, `ExecuteCommandLists`, `Signal`/`Wait`).
2. **Wine 12 ARM64EC + Apple CrossArchitecture**:
   - Loads builtin ARM64EC PE DLLs from `aarch64-windows/` (verified: `PE32+ executable (DLL) Aarch64`) and pairs them via `__wine_init_unix_call()` / `__wine_unix_call()` with native arm64 Mach-O `.so` in `aarch64-unix/`.
   - Both PE code and Unix `.so` share the **same 64-bit virtual address space** inside one macOS process (enabling zero-copy UMA `MTLBuffer.contents` sharing for `ID3D12Resource::Map`).
   - Cached local toolchains: `~/project/MacGaming/toolchains/llvm-mingw-20260908-ucrt-macos-universal/bin/arm64ec-w64-mingw32-gcc` and `~/project/MacGaming/toolchains/wine/bin/winebuild`.
3. **macOS Windowing (`winemac.so`)**:
   - Exposes `macdrv_functions` via `dlsym(RTLD_DEFAULT, "macdrv_functions")` to map `HWND` → `client_cocoa_view` → `macdrv_view_create_metal_view` → `macdrv_view_get_metal_layer` (`CAMetalLayer*`).
4. **Apple Metal 4 (`MacOSX.sdk`, verified present)**:
   - `MTL4CommandAllocator` (`newCommandAllocator`, `reset`, `allocatedSize`) — 1:1 with `ID3D12CommandAllocator`.
   - `MTL4CommandBuffer` (`beginCommandBufferWithAllocator:`, `endCommandBuffer`, `renderCommandEncoderWithDescriptor:`, `computeCommandEncoder`, `useResidencySet:`) — 1:1 with `ID3D12GraphicsCommandList`.
   - `MTL4CommandQueue` (`commit:count:`, `signalEvent:`, `waitForEvent:`, `signalDrawable:`, `waitForDrawable:`, `addResidencySet:`, `updateTextureMappings:`, `updateBufferMappings:`) — 1:1 with `ID3D12CommandQueue`.
   - `MTL4ComputeCommandEncoder` — unifies Compute, Blit/Copy, IndirectCommandBuffer maintenance, and AccelerationStructure ops concurrently in one encoder.
   - `MTL4CommandEncoder` barriers — `barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:`, `barrierAfterQueueStages:beforeStages:visibilityOptions:`, `barrierAfterStages:beforeQueueStages:visibilityOptions:`.
   - `MTL4ArgumentTable` (`setAddress:`, `setResource:`, `setTexture:`, `setSamplerState:`) — raw 64-bit `MTLGPUAddress` / `MTLResourceID` values with zero Objective-C retain/release churn during recording.
   - `MTL4Compiler` + `MTL4PipelineDataSetSerializer` (`serializeAsArchiveAndFlushToURL:error:`) + `MTL4Archive` (`lookupArchives`) — native Metal 4 pipeline persistence.
5. **Shader Translation (DXIL / DXBC → AIR metallib)**:
   - Isolated behind a `ShaderTranslator` trait. Phase 1 supports `DirectMsl` (for native tests/bring-up) and external dynamic-loaded DXIL→AIR converter (zero compile-time LLVM link in the Rust workspace).

---

## 3. Competing Architectural Shapes

### Shape A (Selected): Thin ARM64EC C PE Shim + Flat Wire Stream + Native arm64 Rust Engine

- **PE side (`pe/`, C compiled with `arm64ec-w64-mingw32-gcc` + `winebuild --builtin`)**:
  - Produces `d3d12.dll`, `dxgi.dll`, `d3d12mt4.dll`.
  - Stateless COM vtable forwarders holding only `{ handle: u64, refcount: AtomicU32 }` (plus cached `cpu_ptr` for UMA `Map()` and a thread-owned 64 KB POD command staging buffer per `ID3D12GraphicsCommandList`).
  - Zero `__wine_unix_call` during command recording (`Draw*`, `Dispatch`, `Copy*`, `ResourceBarrier`, `Set*`).
  - Crosses `__wine_unix_call` only on object lifecycle, `CommandList::Close()` (flushes the entire POD chunk list in **one** call), `CommandQueue::ExecuteCommandLists()`, `Fence::Signal`/`Wait`, and `SwapChain::Present()`.
- **Unix / Native side (`crates/`, 100% stable `aarch64-apple-darwin` Rust)**:
  - `mt4-core` owns **all** D3D12 and Metal 4 state.
  - On `CommandList::Close()`, the **calling worker thread immediately runs IR optimization + barrier resolution + `MTL4CommandBuffer` encoding in parallel** using that command list's `MTL4CommandAllocator`.
  - `ExecuteCommandLists()` only commits pre-encoded `MTL4CommandBuffer` handles to `MTL4CommandQueue::commit:count:`.
  - Metal 4 API bindings live in a small Objective-C C-ABI bridge (`mt4-sys/objc/mt4_bridge.m`, compiled with Apple `clang -fobjc-arc` against Xcode's real `<Metal/Metal.h>` headers) wrapped by thread-safety-enforced Rust RAII types (`mt4-hal`).

### Shape B (Rejected): Fat Rust PE DLL (`d3d12.dll`) + Thin Unix Metal Forwarder (DXMT-Style Split)

- D3D12 state, optimizer, descriptor heap, and cache live inside a Windows PE Rust DLL; Unix `.so` is a 100+ thunk Metal RPC proxy (like `winemetal.so`).
- **Why Shape B fails `/architect` criteria**:
  1. **Split ownership**: GPU resource lifetimes, residency, and refcounts are mirrored across PE and Unix worlds.
  2. **Toolchain trap**: Stable Rust lacks `arm64ec-pc-windows-gnullvm`; targeting `x86_64-pc-windows-gnu` forces the entire D3D12 engine under x86_64 CrossArchitecture translation, while `arm64ec-pc-windows-msvc` requires nightly `-Z build-std` + MSVC SDK libraries.
  3. **No Wine-free `cargo test`**: D3D12 logic is bound to Win32 COM/PE targets, preventing fast native macOS Metal 4 GPU unit tests.
  4. **Fine-grained thunk chattering**: Requires either hundreds of per-call `__wine_unix_call` thunks or a command buffer stream anyway (at which point keeping the optimizer on the PE side adds pure complexity).

### Decision Matrix

| Criterion | Shape A (Thin ARM64EC Shim + Native Rust Core) | Shape B (Fat Rust PE + Unix Proxy) |
|---|---|---|
| Single owner per state | **Yes** (`mt4-core` owns 100%) | No (PE + Unix dual mirrors) |
| Native arm64 execution | **100%** (ARM64EC shim + arm64 `.so`) | Degraded (`x86_64`) or nightly MSVC |
| Parallel `Close()` encode | **Native (`MTL4CommandAllocator` per thread)** | Crosses thunk per encoder call |
| Wine-free `cargo test` on GPU | **Yes (`<1s` native Metal 4)** | No |
| Metal 4 SDK header safety | **Compile-time checked (`clang` against SDK)** | Fragile manual selector bindings |

---

## 4. Module Boundaries & Core Data Shapes (Shape A)

### Workspace Layout

```text
d3d12-mt4/
├── AGENTS.md
├── Cargo.toml                  # Rust workspace (aarch64-apple-darwin)
├── docs/
│   └── ARCHITECTURE.md
├── crates/
│   ├── mt4-wire/               # Shared #[repr(C)] handles, opcodes, POD stream + wire.h generator
│   ├── mt4-sys/                # Header-checked ObjC Metal 4 C-ABI bridge (objc/mt4_bridge.m) + FFI
│   ├── mt4-hal/                # Safe RAII Metal 4 types encoding Send/Sync thread rules
│   ├── mt4-ir/                 # Pure Safe Rust: stream decoder, TBDR pass optimizer, barrier resolver
│   ├── mt4-shader/             # ShaderTranslator trait: DirectMsl + dynamic DXIL->AIR FFI adapter
│   ├── mt4-core/               # D3D12 engine: HandleTable, Device, Queue, Allocator, List, Heaps, Cache
│   ├── mt4-wine/               # cdylib (d3d12mt4.so): __wine_unix_call_funcs + winemac CAMetalLayer
│   └── mt4-bench/              # Native Metal 4 vs Metal 3 serial-fence microbench + correctness suite
└── pe/                         # Thin ARM64EC C COM shims (d3d12.dll, dxgi.dll, d3d12mt4.dll) + Makefile
```

### Core Types & Signatures

#### 1. `mt4-wire`: Generational Handles & Flat POD Command Stream

```rust
/// Single-source handle passed across PE <-> arm64 boundary.
/// Lower 32 bits: slot index; upper 32 bits: generation counter (prevents UAF/ABA).
#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct Handle<T> {
    raw: u64,
    _marker: core::marker::PhantomData<fn() -> T>,
}

/// Tag-length-value POD stream written linearly into 64 KB thread-local chunks.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdHeader {
    pub op: u16,
    pub flags: u16,
    pub byte_len: u32, // multiple of 8 bytes; enables O(1) skip & bounds-checked slice decode
}

#[repr(u16)]
pub enum CmdOp {
    // Pipeline & bindings
    SetPipelineState = 1,
    SetGraphicsRootSignature = 2,
    SetComputeRootSignature = 3,
    SetDescriptorHeaps = 4,
    SetGraphicsRoot32BitConstants = 5,
    SetComputeRoot32BitConstants = 6,
    SetGraphicsRootDescriptorTable = 7,
    SetComputeRootDescriptorTable = 8,
    SetGraphicsRootCbvSrvUav = 9,
    SetComputeRootCbvSrvUav = 10,
    // Render pass & fixed function
    OmSetRenderTargets = 20,
    ClearRenderTargetView = 21,
    ClearDepthStencilView = 22,
    IaSetPrimitiveTopology = 23,
    IaSetVertexBuffers = 24,
    IaSetIndexBuffer = 25,
    RsSetViewports = 26,
    RsSetScissorRects = 27,
    // Draws & dispatches
    DrawInstanced = 40,
    DrawIndexedInstanced = 41,
    Dispatch = 42,
    ExecuteIndirect = 43,
    // Copies & barriers
    CopyBufferRegion = 50,
    CopyTextureRegion = 51,
    ResourceBarrier = 52, // legacy Transition/UAV/Aliasing normalized at decode
    EnhancedBarrier = 53, // D3D12 Enhanced Barriers (Sync/Access/Layout)
}

#[repr(C)]
pub struct ChunkSlice {
    pub ptr: *const u8,
    pub len: u32,
    pub _pad: u32,
}
```

#### 2. `mt4-hal`: Thread-Safety-Encoded Metal 4 Wrappers

```rust
// Shared immutable/thread-safe Metal objects -> Send + Sync
pub struct Mt4Device(/* Arc-backed raw ObjC handle */);
pub struct Mt4CommandQueue(/* serialized only at commit/event edge */);
pub struct Mt4Compiler(/* thread-safe MTL4Compiler */);
pub struct Mt4Buffer { /* handle, gpu_va: u64, cpu_ptr: *mut u8, len: u64 */ }
pub struct Mt4Texture { /* handle, resource_id: u64, desc */ }
pub struct Mt4RenderPipeline(/* id<MTLRenderPipelineState> */);
pub struct Mt4ComputePipeline(/* id<MTLComputePipelineState> */);
pub struct Mt4SharedEvent(/* id<MTLSharedEvent> */);

// Thread-affine recording objects -> Send + !Sync (matches D3D12 & Metal 4 spec!)
pub struct Mt4CommandAllocator { /* PhantomData<Cell<()>> */ }
pub struct Mt4CommandBuffer { /* PhantomData<Cell<()>> */ }
pub struct Mt4ArgumentTable { /* PhantomData<Cell<()>> */ }

impl Mt4CommandBuffer {
    pub fn begin(&mut self, allocator: &mut Mt4CommandAllocator);
    pub fn render_encoder<'a>(&'a mut self, desc: &RenderPassDesc) -> Mt4RenderEncoder<'a>;
    pub fn compute_encoder<'a>(&'a mut self) -> Mt4ComputeEncoder<'a>;
    pub fn end(&mut self);
}

impl Mt4CommandQueue {
    pub fn commit(&self, buffers: &[&Mt4CommandBuffer]);
    pub fn signal_event(&self, event: &Mt4SharedEvent, value: u64);
    pub fn wait_event(&self, event: &Mt4SharedEvent, value: u64);
    pub fn wait_drawable(&self, drawable: &Mt4Drawable);
    pub fn signal_drawable(&self, drawable: &Mt4Drawable);
}
```

#### 3. `mt4-ir`: Pure Safe Rust Pass Optimizer & Barrier Resolver

```rust
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BarrierScope {
    IntraEncoder,   // barrierAfterEncoderStages:beforeEncoderStages:
    AfterQueue,     // barrierAfterQueueStages:beforeStages:
    BeforeQueue,    // barrierAfterStages:beforeQueueStages:
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Mt4Barrier {
    pub scope: BarrierScope,
    pub after_stages: Mt4Stages,   // bitflags: Vertex, Fragment, Dispatch, Blit, AccelStruct
    pub before_stages: Mt4Stages,
    pub visibility_device: bool,
}

pub enum CompiledPass {
    Render(CompiledRenderPass),   // Clear->LoadAction::Clear folded, StoreAction::DontCare inferred
    Compute(CompiledComputePass), // Unified Compute + Copy(Blit) + AS ops + IntraEncoder Mt4Barriers
}

/// Pure function: zero Metal/Wine dependencies, 100% deterministic & unit-testable.
pub fn compile_command_stream(
    chunks: &[&[u8]],
    ctx: &dyn ResourceLayoutLookup,
) -> Result<Vec<CompiledPass>, DecodeError>;
```

#### 4. `mt4-shader`: Decoupled Shader Translation

```rust
pub enum ShaderBytecode<'a> {
    Dxil(&'a [u8]),
    Dxbc(&'a [u8]),
    MslSource(&'a str),      // Native test / bring-up fast path
    PrecompiledAir(&'a [u8]), // Direct metallib bytes
}

pub struct TranslatedShader {
    pub metallib: Vec<u8>,
    pub entry_point: String,
    pub content_hash: [u8; 32],
}

pub trait ShaderTranslator: Send + Sync {
    fn translate(&self, input: ShaderBytecode<'_>, root_sig: &RootSignatureLayout)
        -> Result<TranslatedShader, ShaderError>;
}
```

#### 5. `mt4-core`: Ownership & Concurrency Matrix

| State | Single Owner | Concurrency Contract | Lifetime / Reclamation |
|---|---|---|---|
| `Resource` / `Heap` / `Pipeline` | `Device::registry` (`SlotMap` + epoch) | `RwLock` / sharded slab (`Send + Sync`) | Deferred drop queue keyed by `MTLSharedEvent` signaled value |
| `MTLResidencySet` | `Device::residency` | Lock-free dirty delta queue → single batch `commit()` on `ExecuteCommandLists` | Remove on epoch retirement, never mid-frame |
| `CommandAllocator` (`MTL4CommandAllocator`) | `AllocatorEntry` | Exclusive borrow (`!Sync`); `reset()` asserts GPU fence completed | Reused across frames; dropped only after fence |
| `CommandList` (`MTL4CommandBuffer` + `MTL4ArgumentTable`) | `CmdListEntry` | Single-thread recording; `Close()` compiles & encodes on caller thread | Submitted as immutable slice in `ExecuteCommandLists` |
| `DescriptorHeap` (GPU bindless table) | `DescriptorHeapEntry` | `StorageModeShared` `MTLBuffer` (`gpu_va` + `cpu_ptr`), atomic slot updates | Resident via `MTLResidencySet`; retired by epoch |
| `PipelineCache` (`MTL4Compiler` + sharded `MTL4Archive`) | `Device::pso_cache` | Single-flight dedup map + async background serializer (max 256 PSOs/shard) | Atomic temp-file write + rename per shard |
| `SwapChain` (`CAMetalLayer`) | `SwapChainEntry` | Bound to one `CommandQueue`; `wait_drawable` / `signal_drawable` on queue | Backbuffers exposed as `Handle<Resource>` |

---

## 5. Phased Execution Plan (Ready for `/teamwork` + `pstack`)

Each phase ends with an executable exit predicate (`prove-it-works` / `benchmark-checklist`).

### Phase 1 — Vertical Slice (Single-Track Bring-Up)
- **Deliverables**:
  - `mt4-sys` (`mt4_bridge.m` compiled against Xcode Metal 4 SDK) + `mt4-hal` RAII wrappers.
  - `mt4-wire` POD command stream + auto-generated `wire.h`.
  - `mt4-ir` minimal decoder + pass emitter (Render + Unified Compute/Copy + IntraEncoder barrier).
  - `mt4-core` minimal `Device`, `CommandQueue`, `CommandAllocator`, `CommandList`, `Buffer`, `Texture`, `Fence`, `DirectMsl` shader path.
  - `pe/` minimal ARM64EC `d3d12.dll` + `dxgi.dll` + `d3d12mt4.dll` and `mt4-wine` (`d3d12mt4.so`).
- **Exit Predicates**:
  1. `cargo test` executes real Metal 4 GPU compute + copy + render pass on M5 Max and verifies readback pixels/buffers (exit 0).
  2. Minimal Windows `d3d12_smoke.exe` runs under Yaagl Wine 12 + CrossArchitecture (with `wine.app` signature verified untouched) and passes offscreen Compute→Copy→Render pixel verification + onscreen `Present`.

### Phase 2 — Parallel Architecture Tracks (`/teamwork` Fan-Out)
Once Phase 1 locks `mt4-wire` and `mt4-hal`, four tracks proceed in parallel:
- **Track A (`mt4-ir` + Encoder)**: Parallel `Close()` compilation across N threads, TBDR `Clear→LoadAction::Clear` + `StoreAction::DontCare` pass optimizer, full D3D12 legacy + Enhanced Barrier → Metal 4 stage barrier resolver.
- **Track B (Bindless & Residency)**: `DescriptorHeap` GPU table + `MTL4ArgumentTable` root-signature binder + epoch-batched `MTLResidencySet` + deferred fence-based resource reclamation.
- **Track C (PSO Cache & Shaders)**: `MTL4Compiler` single-flight pipeline cache + 256-PSO sharded `MTL4Archive` / `MTL4PipelineDataSetSerializer` persistence + dynamic FFI DXIL→AIR translator hook.
- **Track D (Verifier & Benchmarks)**: `mt4-bench` A/B harness comparing (1) Metal 4 parallel `Close()` + unified Compute/Blit + fine-grained barriers vs (2) Metal 3 global-`MTLFence` serial replay on identical multi-pass workloads, vetted against `benchmark-checklist` and adversarially reviewed via `interrogate`.

### Phase 3 — Real Workload Validation
- Run `vkd3d-proton` D3D12 conformance subset + real D3D12 benchmark / Unity `-use-d3d12` probe against stock DXMT D3D12 (Metal 3) with matched CPU/GPU/power telemetry.
