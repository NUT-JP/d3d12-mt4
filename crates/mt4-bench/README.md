# mt4-bench

Interleaved Metal 4 versus Metal 3 serial-`MTLFence` A/B benchmark runner with byte-for-byte output parity checks and hardware GPU timestamp breakdowns.

## Usage

```bash
cargo run --release -p mt4-bench -- --runs 7 --warmup 2 --passes 64 --threads 4 --size 128
```

`mt4-bench` interleaves Metal 4 and Metal 3 iterations, records host load average and thermal state, checks zero byte mismatches across every run, and measures hardware GPU timestamps in a separate non-reported profiler frame.

## License

Dual-licensed under `MIT OR Apache-2.0`.
