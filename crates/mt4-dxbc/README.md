# mt4-dxbc

Clean-room, zero-LLVM, `#![forbid(unsafe_code)]`, zero-dependency Rust translator from Direct3D DXBC Shader Model 4.0/5.0/5.1 (`SHDR` / `SHEX`) bytecode directly to Apple Metal Shading Language (MSL) targeting the Metal 4 bindless argument-buffer ABI (`[[buffer(2)]]` top-level root argument buffer + 24-byte `IRDescriptorTableEntry` tables).

## Architecture

- `container.rs`: DXBC FourCC container reader (`ISGN`/`ISG1`, `OSGN`/`OSG5`/`OSG1`, `SHDR`/`SHEX`, DXIL detection).
- `sm5.rs`: Shader Model 4.0/5.0/5.1 token stream decoder (declarations, resource spaces, operands, swizzles, modifiers, immediate constant buffers, ALU, control flow, memory/texture/atomic/sync instructions).
- `msl.rs`: MSL 4 code generator emitting native Apple Silicon vertex, fragment, and compute shaders with bit-exact 32-bit register storage (`uint4`), shader-visibility-aware root binding, StreamOutput compute kernels, and `[[attribute(11 + i)]]` stage-in reflection.

## CLI (`dxbc2msl`)

```bash
cargo run -p mt4-dxbc --bin dxbc2msl -- shader.dxbc --inspect
cargo run -p mt4-dxbc --bin dxbc2msl -- shader.dxbc --inspect --json
cargo run -p mt4-dxbc --bin dxbc2msl -- shader.dxbc -o shader.msl
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
