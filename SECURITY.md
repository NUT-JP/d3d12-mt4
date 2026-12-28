# Security policy

## Supported versions

`d3d12-mt4` is in pre-1.0 development on the `main` branch. Security fixes apply to `main`.

## Reporting a vulnerability

Report security vulnerabilities privately through GitHub Security Advisories for this repository instead of opening a public issue. Include:

- A description of the affected crate, file, or boundary (for example, `mt4-wire` stream decoding, `mt4-dxbc` or `mt4-dxil` untrusted bytecode parsing, or `mt4-sys` FFI memory handling).
- Minimal reproduction input or steps.
- Expected impact.

## Security boundaries

`d3d12-mt4` enforces the following safety invariants across untrusted inputs:

- **Wire stream boundary (`mt4-wire`, `mt4-ir`)**: Every command header and variable-length payload is bounds-checked and 8-byte alignment-checked before decoding. `mt4-ir` compiles with `#![forbid(unsafe_code)]`.
- **Shader bytecode boundary (`mt4-dxbc`, `mt4-dxil`)**: Untrusted DXBC containers and LLVM 3.7 DXIL bitstreams are parsed with checked arithmetic and explicit size caps under `#![forbid(unsafe_code)]`. Truncated or malformed blobs return `Err(...)` without panicking.
- **FFI and GPU memory boundary (`mt4-sys`, `mt4-hal`, `mt4-core`)**: Buffer views, indirect command offsets, texture copy extents, and counter heap resolve ranges are checked against allocation bounds before calling Metal 4 selectors. Handles use 64-bit generational indices to prevent use-after-free and ABA aliasing.
- **Host Wine bundle isolation (`scripts/run_vkd3d_tests.py`)**: Conformance runs operate on an isolated APFS copy-on-write clone and verify the source `wine.app` code signature after every run.
