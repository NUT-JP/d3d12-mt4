import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const wasmPath = path.join(
  root,
  "target/wasm32-unknown-unknown/release/mt4_playground_wasm.wasm"
);
const fixturePath = path.join(root, "crates/mt4-shader/tests/fixtures/cs_u0.dxil");

const wasmBytes = fs.readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes);
const exports = instance.exports;
const decoder = new TextDecoder("utf-8");

function readJson(len) {
  const ptr = exports.mt4_wasm_output_ptr();
  const slice = new Uint8Array(exports.memory.buffer, ptr, len);
  return JSON.parse(decoder.decode(slice));
}

// 1. Test all 4 built-in presets in both Standalone (0) and Mt4Bindless (1) modes.
for (let presetId = 0; presetId <= 3; presetId++) {
  for (const mode of [0, 1]) {
    const len = exports.mt4_wasm_load_preset(presetId, mode);
    const data = readJson(len);
    assert.equal(data.ok, true, `preset ${presetId} mode ${mode} failed: ${data.error}`);
    assert.ok(data.msl_source.length > 50, `preset ${presetId} mode ${mode} empty MSL`);
    assert.ok(data.ir_source.length > 20, `preset ${presetId} mode ${mode} empty IR`);
    assert.equal(data.wgsl_error, "", `preset ${presetId} mode ${mode} WGSL error: ${data.wgsl_error}`);
    assert.ok(data.wgsl_source.length > 50, `preset ${presetId} mode ${mode} empty WGSL`);
    assert.ok(
      typeof data.wgsl_entry_point === "string" && data.wgsl_entry_point.startsWith("main_"),
      `preset ${presetId} mode ${mode} bad WGSL entry point: ${data.wgsl_entry_point}`
    );
    assert.ok(
      Array.isArray(data.wgsl_bindings) && data.wgsl_bindings.length > 0,
      `preset ${presetId} mode ${mode} missing WGSL bindings`
    );
    assert.ok(
      data.wgsl_source.includes("@group(0) @binding(0)"),
      `preset ${presetId} mode ${mode} missing @group(0) @binding(0)`
    );
    assert.equal(data.binding_model, mode === 0 ? "standalone" : "mt4-bindless");
    if (mode === 0) {
      assert.ok(Array.isArray(data.bindings) && data.bindings.length > 0, `preset ${presetId} missing standalone bindings`);
      assert.ok(!data.msl_source.includes("Mt4RootArgs"), `preset ${presetId} leaked Mt4RootArgs in standalone mode`);
    } else {
      assert.ok(data.msl_source.includes("Mt4RootArgs"), `preset ${presetId} missing Mt4RootArgs in mt4 mode`);
    }
  }
}

// 2. Test raw byte upload using cs_u0.dxil.
const raw = fs.readFileSync(fixturePath);
{
  const ptr = exports.mt4_wasm_prepare_input(raw.byteLength);
  new Uint8Array(exports.memory.buffer, ptr, raw.byteLength).set(raw);
  const len = exports.mt4_wasm_translate(0);
  const data = readJson(len);
  assert.equal(data.ok, true, `raw upload failed: ${data.error}`);
  assert.equal(data.format, "DXIL");
  assert.equal(data.stage, "Compute");
  assert.equal(data.bindings.length, 1);
  assert.equal(data.bindings[0].msl_space, "Buffer");
}

// 3. Test malformed input returns clean structured error.
{
  const bad = Buffer.from("NOT_A_SHADER");
  const ptr = exports.mt4_wasm_prepare_input(bad.byteLength);
  new Uint8Array(exports.memory.buffer, ptr, bad.byteLength).set(bad);
  const len = exports.mt4_wasm_translate(0);
  const data = readJson(len);
  assert.equal(data.ok, false);
  assert.ok(typeof data.error === "string" && data.error.length > 0);
}

console.log(
  `OK: verified mt4_playground_wasm.wasm (${(wasmBytes.byteLength / 1024).toFixed(1)} KiB) — 4 presets x 2 modes + raw upload + error check`
);
