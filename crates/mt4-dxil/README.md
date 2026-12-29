# mt4-dxil

Clean-room, zero-LLVM, `#![forbid(unsafe_code)]`, pure-Rust translator from DirectX Intermediate Language (DXIL, LLVM 3.7 bitcode, Shader Model 6.0 through 6.6) directly to Apple Metal Shading Language (MSL 4). It targets the `mt4-core` Metal 4 bindless argument-buffer ABI (`[[buffer(2)]]` top-level root argument buffer, 24-byte `IRDescriptorTableEntry` tables, and `[[attribute(11 + i)]]` vertex stage-in).

## Architecture

- `bitstream.rs`: Bounds-checked LLVM 3.7 bitstream reader (`BLOCKINFO`, scoped abbreviations, VBR, Fixed, Char6, Array, and Blob operands).
- `ir.rs`: LLVM 3.7 module IR decoder (`TYPE`, `CONSTANTS`, `METADATA`, `VALUE_SYMTAB`, and `FUNCTION` SSA blocks and instructions).
- `dxil.rs`: DXBC container and DXIL metadata parser (`dx.entryPoints`, `dx.shaderModel`, `dx.resources`, `ISG1`, and `OSG1` signatures).
- `msl.rs`: DXIL SSA and control-flow graph to MSL 4 code generator sharing root-binding types (`mt4-dxbc::RootBindingPlan`) and the Metal 4 bindless memory layout.

## CLI (`dxil2msl`)

```bash
cargo run -p mt4-dxil --bin dxil2msl -- shader.dxil --inspect
cargo run -p mt4-dxil --bin dxil2msl -- shader.dxil --inspect --json
cargo run -p mt4-dxil --bin dxil2msl -- shader.dxil -o shader.msl
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
