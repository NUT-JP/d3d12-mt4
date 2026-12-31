# mt4-shader-wasm

Zero-dependency, zero-LLVM pure-Rust Direct3D **DXBC (SM4.0/5.0/5.1)** and **DXIL (SM6.0–6.6)** shader compiler, reflector, and disassembler targeting **WebGPU (WGSL)** and **Apple Metal Shading Language (MSL 3.1+ / MSL 4)** — packaged as WebAssembly.

Live interactive playground: <https://nut-jp.github.io/d3d12-mt4/>

## Install

```bash
npm install mt4-shader-wasm
```

## Usage

```js
import { readFile } from "node:fs/promises";
import { translateShader, translateToWgsl, translateToMsl } from "mt4-shader-wasm";

const bytes = await readFile("shader.dxil");

// Full reflection + disassembly/SSA IR + MSL + WGSL in one call:
const full = await translateShader(bytes, { bindingModel: "standalone" });

// Convenience helpers (throw on error):
const wgsl = await translateToWgsl(bytes);
console.log(wgsl.entry_point, wgsl.bindings, wgsl.wgsl_source);

const msl = await translateToMsl(bytes, { bindingModel: "standalone" });
console.log(msl.entry_point, msl.bindings, msl.msl_source);
```

## Browser usage

Bundlers supporting `new URL("./mt4_playground_wasm.wasm", import.meta.url)` work automatically. You can also pass explicit bytes or a custom URL:

```js
import { createShaderCompiler } from "mt4-shader-wasm";

const compiler = await createShaderCompiler({ wasmUrl: "/assets/mt4_playground_wasm.wasm" });
const res = compiler.loadPreset(0, { bindingModel: "standalone" });
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
