# mt4-hal

Safe RAII Rust bindings for Apple Metal 4 (`MTL4*`) on Apple Silicon (macOS 26+).

## Features

- Thread-safety encoded in Rust types: shared GPU objects (`Mt4Device`, `Mt4CommandQueue`, `Mt4Buffer`, `Mt4Texture`, pipelines, residency sets, events) are `Send + Sync + Clone`; thread-affine recording objects (`Mt4CommandAllocator`, `Mt4CommandBuffer`, `Mt4ArgumentTable`) are `Send + !Sync`.
- Unified Metal 4 compute and blit encoder (`Mt4ComputeEncoder`), render encoder (`Mt4RenderEncoder`), and explicit intra-encoder / queue-boundary stage barriers.
- Explicit `MTLResidencySet` management (`Mt4ResidencySet`), `MTL4Compiler`, `MTL4Archive`, `MTL4PipelineDataSetSerializer`, and `MTL4CounterHeap`.
- Zero D3D12 or Wine dependencies.

## Examples

Run on Apple Silicon with macOS 26+ and Xcode Metal 4 SDK headers:

```bash
cargo run -p mt4-hal --example hello_compute
cargo run -p mt4-hal --example parallel_encode
cargo run -p mt4-hal --example triangle_render
cargo test -p mt4-hal
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
