# mt4-wire

Shared `#[repr(C)]` Direct3D 12 command stream POD records, 64-bit generational handles, Wine unixlib ABI structs, and the `gen-wire-h` C header generator for `d3d12-mt4`.

## Features

- Zero external dependencies.
- 8-byte-aligned flat command stream records shared between the ARM64EC PE C shims and the native Rust engine.
- `gen-wire-h` emits `pe/include/wire.h` with `_Static_assert` size and offset checks verified in `cargo test -p mt4-wire`.

## License

Dual-licensed under `MIT OR Apache-2.0`.
