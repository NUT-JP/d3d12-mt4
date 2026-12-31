# mt4-dxbc

Clean-room, zero-LLVM, `#![forbid(unsafe_code)]`, zero-dependency Rust library and CLI for Direct3D DXBC Shader Model 4.0/5.0/5.1 (`SHDR` / `SHEX`) reflection, disassembly, and translation to WebGPU Shading Language (WGSL) and Apple Metal Shading Language (MSL 3.1+ and MSL 4). Builds on macOS, Linux, Windows, and `wasm32-unknown-unknown`.

Live browser playground: <https://nut-jp.github.io/d3d12-mt4/>
JavaScript/WASM package: `npm install mt4-shader-wasm`

## Modules

- `container.rs`: DXBC FourCC container reader (`ISGN`/`ISG1`, `OSGN`/`OSG5`/`OSG1`, `SHDR`/`SHEX`, DXIL detection).
- `sm5.rs`: Shader Model 4.0/5.0/5.1 token stream decoder (declarations, resource spaces, operands, swizzles, modifiers, immediate constant buffers, ALU, control flow, memory/texture/atomic/sync instructions).
- `reflect.rs`: Structured shader reflection (`reflect_dxbc`), root-binding inference (`infer_root_binding_plan`), and SM4/5 disassembly (`disassemble_dxbc`).
- `msl.rs`: MSL code generator supporting both `MslBindingModel::Mt4Bindless` (Metal 4 `[[buffer(2)]]` + 24-byte descriptors) and `MslBindingModel::Standalone` (direct `[[buffer(0..)]]`, `[[texture(0..)]]`, `[[sampler(0..)]]`, vertex `[[attribute(0..)]]`).
- `wgsl.rs`: Pure-Rust, zero-dependency WebGPU WGSL backend (`translate_dxbc_to_wgsl`, `emit_wgsl`) validated with `naga` (`[dev-dependencies]` only).

## CLI (`dxbc2msl`)

```bash
cargo run -p mt4-dxbc --bin dxbc2msl -- shader.dxbc --inspect --json
cargo run -p mt4-dxbc --bin dxbc2msl -- shader.dxbc --disasm
cargo run -p mt4-dxbc --bin dxbc2msl -- shader.dxbc --standalone -o shader.metal
cargo run -p mt4-dxbc --bin dxbc2msl -- shader.dxbc --binding-model mt4 -o shader.msl
cargo run -p mt4-dxbc --bin dxbc2msl -- shader.dxbc --target wgsl -o shader.wgsl
cargo run -p mt4-dxbc --bin dxbc2msl -- shader.dxbc --target wgsl --json
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
