#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cargo build -p mt4-playground-wasm --target wasm32-unknown-unknown --release --manifest-path "$ROOT/Cargo.toml"
WASM="$ROOT/target/wasm32-unknown-unknown/release/mt4_playground_wasm.wasm"
cp "$WASM" "$ROOT/playground/mt4_playground_wasm.wasm"
cp "$WASM" "$ROOT/npm/mt4-shader-wasm/mt4_playground_wasm.wasm"
ls -lh "$ROOT/playground/mt4_playground_wasm.wasm" "$ROOT/npm/mt4-shader-wasm/mt4_playground_wasm.wasm"
