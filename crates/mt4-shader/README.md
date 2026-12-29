# mt4-shader

Unified Direct3D shader translation layer for `d3d12-mt4`.

## Architecture

- `CompositeTranslator` routes DXBC (SM4.0/5.0/5.1) to pure-Rust `mt4-dxbc` and DXIL (SM6.0 through SM6.6) to pure-Rust `mt4-dxil`, producing MSL 4 with zero LLVM dependencies and zero proprietary binaries.
- `DirectMslTranslator` accepts pre-authored MSL source (`MT4M`/`MT4A`) or compiled metallibs (`MTLB`) for native tests.
- `MetalIrConverterTranslator` optionally loads a user-supplied Apple `libmetalirconverter.dylib` at runtime via `dlopen` when `MT4_IRCONVERTER_PATH` is set. No Apple binaries are bundled or redistributed.

## License

Dual-licensed under `MIT OR Apache-2.0`.
