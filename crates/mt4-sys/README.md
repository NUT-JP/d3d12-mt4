# mt4-sys

Low-level Objective-C Metal 4 C-ABI bridge (`objc/mt4_bridge.m`) and raw Rust FFI declarations for Apple Silicon (macOS 26+).

Apple `clang -fobjc-arc -Wall -Wextra -Werror` compiles every Metal 4 protocol call against the Xcode macOS SDK headers at build time. This avoids unchecked `objc_msgSend` casts.

## Verification

```bash
cargo test -p mt4-sys
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
