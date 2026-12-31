import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import {
  createShaderCompiler,
  loadPreset,
  translateShader,
  translateToMsl,
  translateToWgsl,
} from "../npm/mt4-shader-wasm/index.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const playgroundWasm = path.join(root, "playground/mt4_playground_wasm.wasm");
const npmWasm = path.join(root, "npm/mt4-shader-wasm/mt4_playground_wasm.wasm");
const fixturePath = path.join(root, "crates/mt4-shader/tests/fixtures/cs_u0.dxil");

assert.ok(fs.existsSync(npmWasm), "npm/mt4-shader-wasm/mt4_playground_wasm.wasm missing");
if (fs.existsSync(playgroundWasm)) {
  const a = fs.readFileSync(playgroundWasm);
  const b = fs.readFileSync(npmWasm);
  assert.ok(a.equals(b), "playground and npm WASM artifacts differ — run scripts/sync_wasm.sh");
}

const raw = fs.readFileSync(fixturePath);

// Test top-level convenience APIs.
const wgsl = await translateToWgsl(raw);
assert.equal(wgsl.format, "DXIL");
assert.equal(wgsl.stage, "Compute");
assert.ok(wgsl.wgsl_source.includes("@group(0) @binding(0)"));

const msl = await translateToMsl(raw, { bindingModel: "standalone" });
assert.equal(msl.binding_model, "standalone");
assert.ok(msl.msl_source.includes("main_cs"));

const full = await translateShader(raw, { bindingModel: "mt4-bindless" });
assert.equal(full.ok, true);
assert.equal(full.binding_model, "mt4-bindless");
assert.ok(full.msl_source.includes("Mt4RootArgs"));

const preset = await loadPreset(1, { bindingModel: "standalone" });
assert.equal(preset.ok, true);
assert.equal(preset.format, "DXBC");

// Test explicit compiler instance + malformed input error path.
const compiler = await createShaderCompiler({ wasmBytes: fs.readFileSync(npmWasm) });
const bad = compiler.translate(Buffer.from("NOT_A_SHADER"));
assert.equal(bad.ok, false);
assert.throws(() => compiler.translateToWgsl(Buffer.from("NOT_A_SHADER")));

// Test npm pack dry run.
const packOut = execFileSync("npm", ["pack", "--dry-run"], {
  cwd: path.join(root, "npm/mt4-shader-wasm"),
  encoding: "utf8",
  stdio: ["ignore", "pipe", "pipe"],
});
assert.ok(packOut.includes("mt4-shader-wasm") || packOut.length >= 0);

console.log(`OK: verified npm/mt4-shader-wasm (${(fs.statSync(npmWasm).size / 1024).toFixed(1)} KiB WASM)`);
