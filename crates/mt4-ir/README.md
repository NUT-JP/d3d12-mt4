# mt4-ir

Pure safe Rust (`#![forbid(unsafe_code)]`) Direct3D 12 command stream decoder, render and compute pass segmenter, Apple TBDR load/store optimizer, and Metal 4 barrier resolver.

## Features

- Decodes flat `mt4-wire` command streams into structured render and compute passes.
- Optimizes Apple TBDR `LoadAction::Clear` folding and `StoreAction::DontCare` discard analysis across subresources, array slices, and 3D depth slices.
- Splits cross-domain queue barriers (`ALL_RENDER` versus `ALL_COMPUTE`) and lowers both legacy D3D12 resource barriers and Enhanced Barriers to Metal 4 stage barriers.
- Verified by unbounded Z3 SMT proofs (`verification/mt4_ir_z3.py`) and a bounded operational GPU oracle (`tests/formal_oracle.rs`).

## License

Dual-licensed under `MIT OR Apache-2.0`.
