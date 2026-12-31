// Zero-dependency ESM wrapper around the pure-Rust mt4_playground_wasm.wasm compiler.

const decoder = new TextDecoder("utf-8");

let defaultCompilerPromise = null;

function resolveBindingMode(bindingModel) {
  if (bindingModel === "mt4-bindless" || bindingModel === "mt4" || bindingModel === 1) {
    return 1;
  }
  if (
    bindingModel === undefined ||
    bindingModel === "standalone" ||
    bindingModel === 0
  ) {
    return 0;
  }
  throw new TypeError(
    `Invalid bindingModel "${bindingModel}" (expected "standalone" or "mt4-bindless")`
  );
}

function toUint8Array(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  throw new TypeError("Expected shader input to be Uint8Array, ArrayBuffer, or ArrayBufferView");
}

async function loadDefaultWasmBytes() {
  const wasmUrl = new URL("./mt4_playground_wasm.wasm", import.meta.url);
  if (wasmUrl.protocol === "file:") {
    const { readFile } = await import("node:fs/promises");
    return await readFile(wasmUrl);
  }
  const resp = await fetch(wasmUrl);
  if (!resp.ok) {
    throw new Error(`Failed to fetch mt4_playground_wasm.wasm: HTTP ${resp.status}`);
  }
  return new Uint8Array(await resp.arrayBuffer());
}

/**
 * Instantiate a reusable shader compiler handle backed by `mt4_playground_wasm.wasm`.
 * Works in browsers, Deno, Bun, Cloudflare Workers, and Node.js 18+.
 */
export async function createShaderCompiler(options = {}) {
  let wasmBytes = options.wasmBytes ? toUint8Array(options.wasmBytes) : null;
  if (!wasmBytes) {
    if (options.wasmUrl) {
      const resp = await fetch(options.wasmUrl);
      if (!resp.ok) {
        throw new Error(`Failed to fetch WASM from ${options.wasmUrl}: HTTP ${resp.status}`);
      }
      wasmBytes = new Uint8Array(await resp.arrayBuffer());
    } else {
      wasmBytes = await loadDefaultWasmBytes();
    }
  }

  const { instance } = await WebAssembly.instantiate(wasmBytes);
  const exports = instance.exports;

  function readJson(len) {
    const ptr = exports.mt4_wasm_output_ptr();
    const slice = new Uint8Array(exports.memory.buffer, ptr, len);
    return JSON.parse(decoder.decode(slice));
  }

  return {
    translate(bytes, opts = {}) {
      const u8 = toUint8Array(bytes);
      const mode = resolveBindingMode(opts.bindingModel);
      const ptr = exports.mt4_wasm_prepare_input(u8.byteLength);
      new Uint8Array(exports.memory.buffer, ptr, u8.byteLength).set(u8);
      const len = exports.mt4_wasm_translate(mode);
      return readJson(len);
    },

    translateToWgsl(bytes) {
      const res = this.translate(bytes, { bindingModel: "standalone" });
      if (!res.ok) {
        throw new Error(res.error || "Shader translation failed");
      }
      if (res.wgsl_error || !res.wgsl_source) {
        throw new Error(res.wgsl_error || "WGSL translation failed");
      }
      return {
        format: res.format,
        stage: res.stage,
        shader_model: res.shader_model,
        entry_point: res.wgsl_entry_point,
        threads_per_threadgroup: res.threads_per_threadgroup,
        bindings: res.wgsl_bindings,
        wgsl_source: res.wgsl_source,
      };
    },

    translateToMsl(bytes, opts = {}) {
      const res = this.translate(bytes, opts);
      if (!res.ok) {
        throw new Error(res.error || "Shader translation failed");
      }
      return {
        format: res.format,
        stage: res.stage,
        shader_model: res.shader_model,
        binding_model: res.binding_model,
        entry_point: res.entry_point,
        threads_per_threadgroup: res.threads_per_threadgroup,
        bindings: res.bindings,
        msl_source: res.msl_source,
      };
    },

    loadPreset(presetId, opts = {}) {
      const mode = resolveBindingMode(opts.bindingModel);
      const len = exports.mt4_wasm_load_preset(presetId >>> 0, mode);
      return readJson(len);
    },
  };
}

function getDefaultCompiler() {
  if (!defaultCompilerPromise) {
    defaultCompilerPromise = createShaderCompiler();
  }
  return defaultCompilerPromise;
}

export async function translateShader(bytes, options = {}) {
  const compiler = await getDefaultCompiler();
  return compiler.translate(bytes, options);
}

export async function translateToWgsl(bytes) {
  const compiler = await getDefaultCompiler();
  return compiler.translateToWgsl(bytes);
}

export async function translateToMsl(bytes, options = {}) {
  const compiler = await getDefaultCompiler();
  return compiler.translateToMsl(bytes, options);
}

export async function loadPreset(presetId, options = {}) {
  const compiler = await getDefaultCompiler();
  return compiler.loadPreset(presetId, options);
}
