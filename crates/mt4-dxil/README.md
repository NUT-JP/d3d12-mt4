# mt4-dxil

Clean-room, zero-LLVM, `#![forbid(unsafe_code)]`, pure-Rust library and CLI for DirectX Intermediate Language (DXIL, LLVM 3.7 bitcode, Shader Model 6.0 through 6.6) reflection, SSA IR formatting, and translation to WebGPU Shading Language (WGSL) and Apple Metal Shading Language (MSL 3.1+ and MSL 4). Builds on macOS, Linux, Windows, and `wasm32-unknown-unknown`.

Live browser playground: <https://nut-jp.github.io/d3d12-mt4/>
JavaScript/WASM package: `npm install mt4-shader-wasm`

## Modules

- `bitstream.rs`: Bounds-checked LLVM 3.7 bitstream reader (`BLOCKINFO`, scoped abbreviations, VBR, Fixed, Char6, Array, and Blob operands).
- `ir.rs`: LLVM 3.7 module IR decoder (`TYPE`, `CONSTANTS`, `METADATA`, `VALUE_SYMTAB`, and `FUNCTION` SSA blocks and instructions).
- `dxil.rs`: DXBC container and DXIL metadata parser (`dx.entryPoints`, `dx.shaderModel`, `dx.resources`, `ISG1`, and `OSG1` signatures).
- `reflect.rs`: Structured shader reflection (`reflect_dxil`), root-binding inference (`infer_root_binding_plan`), and deterministic SSA IR dump (`format_dxil_ir`).
- `msl.rs`: DXIL SSA and control-flow graph to MSL code generator supporting both `MslBindingModel::Mt4Bindless` (Metal 4 `[[buffer(2)]]` + 24-byte descriptors) and `MslBindingModel::Standalone` (direct `[[buffer(0..)]]`, `[[texture(0..)]]`, `[[sampler(0..)]]`, vertex `[[attribute(0..)]]`).
- `wgsl.rs`: Pure-Rust, zero-dependency WebGPU WGSL backend (`translate_dxil_to_wgsl`, `emit_wgsl`) validated with `naga` (`[dev-dependencies]` only).

## CLI (`dxil2msl`)

```bash
cargo run -p mt4-dxil --bin dxil2msl -- shader.dxil --inspect --json
cargo run -p mt4-dxil --bin dxil2msl -- shader.dxil --emit-ir
cargo run -p mt4-dxil --bin dxil2msl -- shader.dxil --standalone -o shader.metal
cargo run -p mt4-dxil --bin dxil2msl -- shader.dxil --binding-model mt4 -o shader.msl
cargo run -p mt4-dxil --bin dxil2msl -- shader.dxil --target wgsl -o shader.wgsl
cargo run -p mt4-dxil --bin dxil2msl -- shader.dxil --target wgsl --json
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
