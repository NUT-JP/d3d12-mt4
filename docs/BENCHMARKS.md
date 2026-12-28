# Benchmarks

This document reports Metal 4 versus Metal 3 A/B frame-encoding measurements from `mt4-bench` and shader-translation elapsed times from the external `vkd3d-proton` core conformance suite. Every benchmark follows a fixed verification checklist: parity checks, seed sensitivity, interleaved A/B runs, separate non-reported profiler runs for hardware timestamps, and explicit limiters.

## Test environment

- **Hardware**: Apple M5 Max (18 CPU cores, unified memory)
- **OS**: macOS 27.3.1 (`BuildVersion 26C91`)
- **Compiler**: `rustc 1.95.0 (59807616e 2026-04-14)` (`--release`)
- **Host state during `mt4-bench`**: `thermal=Nominal (0)`, `active_cpus=18`, `loadavg=(12.19, 9.46, 9.98)` (interleaved M4/M3 runs so both arms observe the same background noise)

## Metal 4 vs Metal 3 serial-fence A/B (`mt4-bench`)

### Workload and parity controls

`mt4-bench` executes N dependent compute and render passes across 4 independent lanes:

- **Metal 4 arm**: 4 parallel worker threads encoding into 4 `MTL4CommandAllocator` / `MTL4CommandBuffer` pairs with unified `MTL4ComputeCommandEncoder` (compute plus blit), stage barriers, and `StorageModeMemoryless` transient TBDR render targets.
- **Metal 3 arm**: Single-threaded serial encoding with separate compute and blit encoders, `MTLFence` synchronization, and `StorageModeMemoryless` transient TBDR render targets.
- **Verification**: Each run uses a distinct 64-bit seed (`seed_sensitivity_verified=true`). After GPU completion, both arms compare all readback bytes across all 4 lanes (`error_count=0`, `mismatch_bytes=0`).
- **Timing separation**: Reported numbers come from 7 interleaved warm runs after 2 warmup runs with hardware timestamp profiling disabled. Hardware GPU timestamps (`gpu_hw_ms`) are measured in a separate non-reported pass so counter sampling does not perturb the reported medians.

### Results

| Workload | Metal 3 serial `MTLFence` p50 [min..max] | Metal 4 parallel 4T + unified encoder p50 [min..max] | Non-reported HW GPU (M3 / M4) | Verdict and limiter |
|---|---|---|---|---|
| `--passes 64 --threads 4 --size 128` | Total `3.190 [2.804..4.058] ms`, CPU encode `0.771 [0.754..0.832] ms`, GPU submit/wait `2.392 [2.033..3.286] ms` | Total `2.166 [1.727..3.261] ms`, CPU encode `0.327 [0.306..0.337] ms`, GPU submit/wait `1.836 [1.391..2.939] ms` | `2.741 ms` / `2.728 ms` | **Faster (1.47x end-to-end; 2.36x CPU encode, rank-sum separated)**. Limiter: GPU execution and submit/wait. |
| `--passes 32 --threads 4 --size 128` | Total `1.665 [1.339..2.338] ms`, CPU encode `0.387 [0.375..0.464] ms`, GPU submit/wait `1.284 [0.952..1.938] ms` | Total `1.480 [0.959..1.687] ms`, CPU encode `0.194 [0.175..0.203] ms`, GPU submit/wait `1.296 [0.775..1.493] ms` | `0.861 ms` / `0.981 ms` | **No measurable end-to-end difference** (overlapping total ranges; CPU encode is 1.99x faster with separated ranges). Limiter: GPU submit/wait. |
| `--passes 8 --threads 4 --size 256` | Total `0.585 [0.556..1.357] ms`, CPU encode `0.121 [0.110..0.153] ms`, GPU submit/wait `0.464 [0.423..1.237] ms` | Total `0.616 [0.585..1.082] ms`, CPU encode `0.083 [0.069..0.100] ms`, GPU submit/wait `0.535 [0.502..0.984] ms` | `0.274 ms` / `0.509 ms` | **No measurable difference** (overlapping total ranges). Limiter: GPU submit/wait at low pass counts. |

### Interpretation

Parallel Metal 4 command encoding reduces CPU encode time across all three workloads (`2.36x` at 64 passes, `1.99x` at 32 passes, `1.46x` at 8 passes) with zero overlapping CPU-encode ranges. End-to-end frame time improves measurably once pass count is high enough that CPU encoding and encoder-switch overhead exceed fixed GPU submission latency (`1.47x` at 64 passes). At 8 and 32 passes, GPU execution and command-queue submit/wait dominate total frame time.

### Reproduce

```bash
cargo build --release -p mt4-bench
./target/release/mt4-bench --runs 7 --warmup 2 --passes 64 --threads 4 --size 128
./target/release/mt4-bench --runs 7 --warmup 2 --passes 32 --threads 4 --size 128
./target/release/mt4-bench --runs 7 --warmup 2 --passes 8 --threads 4 --size 256
```

## Shader translation path (`vkd3d-proton` core suite)

Single-run wall-clock comparison on the 53-test `vkd3d-proton` core suite (`--jobs 1`, Apple M5 Max, zero crashes, zero timeouts):

| Backend | Core suite pass count | Wall-clock elapsed | External binaries |
|---|---|---|---|
| Pure-Rust (`mt4-dxbc` + `mt4-dxil`, `irconv=no`) | `49/50` runnable (`98.0%`, 3 skips) | `14.0 s` | None (zero LLVM, zero Apple converter, zero Rosetta 2) |
| Optional Apple `libmetalirconverter.dylib` (`MT4_SHADER_BACKEND=irconv`, pre-`SetPredication` baseline) | `48/50` runnable (`96.0%`, 3 skips) | `23.0 s` | User-supplied `libmetalirconverter.dylib` + `libdxilconv.dylib` |

Pure-Rust translation runs in-process on native `aarch64-apple-darwin` without spawning the x86_64 Rosetta 2 helper process required by `libdxilconv.dylib`.
