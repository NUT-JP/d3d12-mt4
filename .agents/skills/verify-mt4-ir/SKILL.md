---
name: verify-mt4-ir
description: Run unbounded Z3 SMT proofs and the bounded operational GPU oracle to verify `mt4-ir` TBDR `StoreAction::DontCare`, Clear folding, Enhanced/Legacy barrier stages, and `CopyBufferRegion` hazard ordering. Use whenever editing `crates/mt4-ir/src/pass.rs` or `crates/mt4-ir/src/barrier.rs`.
---

# Verify `mt4-ir` Soundness

This skill checks the three highest-harm correctness promises of `crates/mt4-ir`:

1. **TBDR `StoreAction::DontCare` & Clear-folding soundness**: `mt4-ir` never drops an attachment's `StoreAction::Store` or folds a `Clear` into a multi-target render pass if any later pass, copy, resolve, or barrier can observe a live `(resource, mip, slice, plane)` written by that pass.
2. **Legacy & Enhanced Barrier stage and visibility soundness**: Every producer write to consumer read/write transition emits non-empty Metal 4 stages covering both producer and consumer (including `FRAGMENT` for MSAA `RESOLVE_SOURCE`/`RESOLVE_DEST` across legacy state, enhanced sync, enhanced access, and enhanced layout) with `visibility_device = true` whenever a write occurs.
3. **Unified compute/blit copy-hazard ordering**: Any two overlapping `CopyBufferRegion` commands forming a WAW, RAW, or WAR hazard within one Metal 4 unified compute/blit encoder are separated by a `BLIT -> BLIT` intra-encoder barrier.

## Coverage Record

- **Covered files & functions**:
  - `crates/mt4-ir/src/pass.rs`: `slice_range_for_overlap`, `slice_range_for_overwrite`, `slices_overlap`, `slices_cover`, `plane_range_covers`, `discard_covered_plane_mask`, `targets_overlap`, `same_target`, `flush_unmatched_pending_clears`, `infer_transient_store_actions`, `DecodedCmd::ClearRenderTargetView`, `DecodedCmd::ClearDepthStencilView`, `DecodedCmd::CopyBufferRegion`, `DecodedCmd::EnhancedBarrier`
  - `crates/mt4-ir/src/barrier.rs`: `stages_from_legacy_state`, `legacy_needs_device_visibility`, `resolve_legacy_barrier`, `stages_from_barrier_sync`, `stages_from_barrier_access`, `stages_from_barrier_layout`
- **Verification artifacts**:
  - Unbounded Z3 SMT proof (`BitVec(32)` / `BitVec(64)` / `BitVec(128)`) with automated 68-constant Rust source parity check: `verification/mt4_ir_z3.py` (tested with `z3 5.1.0`)
  - Bounded executable operational oracle on real `mt4_ir::compile_command_stream`: `crates/mt4-ir/tests/formal_oracle.rs`
- **Last synced commit**: Synced on Wave 2C commit (verify with `git log -n 1 -- crates/mt4-ir/src/pass.rs crates/mt4-ir/src/barrier.rs`).

## Run the Check

Run both the unbounded Z3 SMT verifier and the executable Rust operational oracle in one command:

```bash
python3 verification/mt4_ir_z3.py && cargo test -p mt4-ir --test formal_oracle
```

Expected output:
- `verification/mt4_ir_z3.py` prints `[SYNCED] 68 D3D12 constants match crates/mt4-ir/src/barrier.rs`, `[PROVEN]` for all 13 theorems (`T1a`–`T5`), and exits `0`.
- `cargo test -p mt4-ir --test formal_oracle` passes all 3 tests (`formal_oracle_tbdr_store_action_soundness_exhaustive`, `formal_oracle_copy_buffer_waw_raw_war_hazards_exhaustive`, and `formal_oracle_clear_order_planes_copy_overflow_and_barriers`) and exits `0`.

## Reading Failures (Real Bug vs Modeling Drift)

- **If `formal_oracle` fails**: The test drives the real `mt4_ir::compile_command_stream` function directly. Inspect the printed `seq = [...]` and `passes = [...]` counterexample; a failure means an actual compiled Metal 4 pass dropped a live pixel or omitted a copy hazard barrier. Fix the bug in `crates/mt4-ir/src/pass.rs` or `barrier.rs` rather than weakening the oracle.
- **If `verification/mt4_ir_z3.py` prints `[COUNTEREXAMPLE]`**: First check whether the mirrored helper in `verification/mt4_ir_z3.py` still matches `crates/mt4-ir/src/pass.rs` and `barrier.rs`. If they match, the Z3 assignment is a concrete bitvector counterexample against the production logic; reproduce it in `crates/mt4-ir/tests/formal_oracle.rs` and fix the root cause in Rust, then update the Z3 mirror to match the fixed Rust code.
- **Updating sync state**: Only move the covered-file notes forward after confirming line-by-line that `verification/mt4_ir_z3.py` faithfully mirrors the new Rust functions and both checks pass.

## Scope & Limitations

- **Proven unboundedly**: 32-bit/64-bit arithmetic and sentinel (`u32::MAX`) soundness for slice overlap, slice coverage, mip/slice discard coverage, buffer copy range overlap, and barrier stage/visibility mappings.
- **Verified up to a bound**: Multi-pass TBDR liveness and Clear-folding over 3-step schedules across 2 resources, 2 mips, 4 slices, MRT aliasing, unresolved views, copies, resolves, and discards; pairwise `CopyBufferRegion` WAW/RAW/WAR hazards across 6 byte intervals.
- **Not covered**: Cross-command-list hazards across multiple `ExecuteCommandLists` submissions, GPU shader-internal UAV aliasing, and Metal hardware driver execution bugs (those are covered by `cargo test -p mt4-core` and `scripts/run_vkd3d_tests.py`).
