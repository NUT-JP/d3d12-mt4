# mt4-sys

Low-level Objective-C Metal 4 C-ABI bridge (`objc/mt4_bridge.m`) and raw Rust FFI declarations for Apple Silicon (macOS 26+).

Every Metal 4 protocol call is compiled with Apple `clang -fobjc-arc -Wall -Wextra -Werror` against the Xcode macOS SDK headers at build time, eliminating unchecked `objc_msgSend` casts.

## Verification

```bash
cargo test -p mt4-sys
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
