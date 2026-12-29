# mt4-core

Clean-room Direct3D 12 to Apple Metal 4 runtime engine for Apple Silicon (macOS 26+).

## Scope

- Device, queues, command allocators, and parallel `Close()` command list compilation onto `MTL4CommandBuffer`.
- 24-byte bindless descriptor heaps (`IrDescriptorTableEntry`), 64-parameter root signatures, hardware SRV swizzle, and UAV counters.
- Single-flight 256-PSO sharded `MTL4Archive` pipeline cache, Metal 4 dynamic vertex strides, dual-source blending, and sparse MRTs.
- Compute-lowered `ExecuteIndirect`, `SetPredication`, and StreamOutput (`SOSetTargets`).
- Epoch-batched `MTLResidencySet` tracking, deferred GPU retirement, and `CAMetalLayer` SwapChain presentation.

## License

Dual-licensed under `MIT OR Apache-2.0`.
