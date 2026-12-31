(() => {
  "use strict";

  const presetSelect = document.getElementById("presetSelect");
  const targetSelect = document.getElementById("targetSelect");
  const bindingSelect = document.getElementById("bindingSelect");
  const fileInput = document.getElementById("fileInput");
  const metaBadge = document.getElementById("metaBadge");
  const timeBadge = document.getElementById("timeBadge");
  const irLabel = document.getElementById("irLabel");
  const irOutput = document.getElementById("irOutput");
  const outputTitle = document.getElementById("outputTitle");
  const mslOutput = document.getElementById("mslOutput");
  const reflectionTitle = document.getElementById("reflectionTitle");
  const bindingSlotHeader = document.getElementById("bindingSlotHeader");
  const summaryGrid = document.getElementById("summaryGrid");
  const bindingRows = document.getElementById("bindingRows");
  const errorBanner = document.getElementById("errorBanner");
  const copyBtn = document.getElementById("copyBtn");
  const downloadBtn = document.getElementById("downloadBtn");
  const dropOverlay = document.getElementById("dropOverlay");

  const gpuStatusBadge = document.getElementById("gpuStatusBadge");
  const gpuInfo = document.getElementById("gpuInfo");
  const gpuDiagnostics = document.getElementById("gpuDiagnostics");
  const computeRunner = document.getElementById("computeRunner");
  const runGpuBtn = document.getElementById("runGpuBtn");
  const cb0Inputs = [
    document.getElementById("cb0x"),
    document.getElementById("cb0y"),
    document.getElementById("cb0z"),
    document.getElementById("cb0w"),
  ];
  const gpuOutputWrap = document.getElementById("gpuOutputWrap");
  const gpuOutputMeta = document.getElementById("gpuOutputMeta");
  const gpuOutputWords = document.getElementById("gpuOutputWords");

  const decoder = new TextDecoder("utf-8");
  let wasmExports = null;
  let customBytes = null;
  let customName = "";
  let lastData = null;
  let lastCode = "";
  let lastFilename = "shader.metal";
  let gpuDevicePromise = null;
  let gpuAdapterName = "";
  let validationSeq = 0;

  function readOutputJson(len) {
    // Always re-read wasmExports.memory.buffer because Vec growth can trigger memory.grow.
    const ptr = wasmExports.mt4_wasm_output_ptr();
    const view = new Uint8Array(wasmExports.memory.buffer, ptr, len);
    return JSON.parse(decoder.decode(view));
  }

  function clearChildren(el) {
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function renderSummary(stats) {
    clearChildren(summaryGrid);
    if (!stats || typeof stats !== "object") return;
    for (const [k, v] of Object.entries(stats)) {
      const chip = document.createElement("span");
      chip.className = "stat-chip";
      const strong = document.createElement("strong");
      strong.textContent = String(v);
      chip.appendChild(document.createTextNode(k.replace(/_/g, " ") + ": "));
      chip.appendChild(strong);
      summaryGrid.appendChild(chip);
    }
  }

  function regPrefix(kind) {
    switch (kind) {
      case "Cbv": return "b";
      case "Srv": return "t";
      case "Uav": return "u";
      case "Sampler": return "s";
      default: return "r";
    }
  }

  function renderBindings(data, target) {
    clearChildren(bindingRows);
    if (target === "wgsl") {
      reflectionTitle.textContent = "Shader Reflection & WGSL Binding Map";
      bindingSlotHeader.textContent = "WGSL Binding";
      const list = Array.isArray(data.wgsl_bindings) ? data.wgsl_bindings : [];
      if (list.length === 0) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 5;
        td.style.color = "var(--muted)";
        td.textContent = data.wgsl_error
          ? "WGSL translation unavailable for this shader."
          : "No resource bindings declared.";
        tr.appendChild(td);
        bindingRows.appendChild(tr);
        return;
      }
      for (const b of list) {
        const tr = document.createElement("tr");
        const cols = [
          b.kind,
          regPrefix(b.kind) + b.register,
          "space" + b.space,
          "@group(" + b.wgsl_group + ") @binding(" + b.wgsl_binding + ") (" + b.wgsl_kind + ")",
          b.wgsl_name,
        ];
        for (const text of cols) {
          const td = document.createElement("td");
          td.textContent = text;
          tr.appendChild(td);
        }
        bindingRows.appendChild(tr);
      }
      return;
    }

    reflectionTitle.textContent = "Shader Reflection & Metal Binding Map";
    bindingSlotHeader.textContent = "Metal Slot";
    const list = Array.isArray(data.bindings) ? data.bindings : [];
    if (list.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 5;
      td.style.color = "var(--muted)";
      td.textContent =
        data.binding_model === "mt4-bindless"
          ? "Metal 4 bindless mode packs all resources behind [[buffer(2)]] (Mt4RootArgs + 24-byte descriptors)."
          : "No resource bindings declared.";
      tr.appendChild(td);
      bindingRows.appendChild(tr);
      return;
    }

    for (const b of list) {
      const tr = document.createElement("tr");
      const cols = [
        b.kind,
        regPrefix(b.kind) + b.register,
        "space" + b.space,
        "[[" + String(b.msl_space).toLowerCase() + "(" + b.msl_index + ")]]",
        b.msl_name,
      ];
      for (const text of cols) {
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      }
      bindingRows.appendChild(tr);
    }
  }

  function isBufferRunnableCompute(data) {
    if (!data || !data.ok || data.stage !== "Compute" || data.wgsl_error || !data.wgsl_source) {
      return false;
    }
    const list = Array.isArray(data.wgsl_bindings) ? data.wgsl_bindings : [];
    if (list.length === 0) return false;
    let hasRw = false;
    for (const b of list) {
      if (
        b.wgsl_kind !== "UniformBuffer" &&
        b.wgsl_kind !== "StorageBufferReadOnly" &&
        b.wgsl_kind !== "StorageBufferReadWrite"
      ) {
        return false;
      }
      if (b.wgsl_kind === "StorageBufferReadWrite") hasRw = true;
    }
    return hasRw;
  }

  async function ensureGpuDevice() {
    if (!("gpu" in navigator) || !navigator.gpu) return null;
    if (!gpuDevicePromise) {
      gpuDevicePromise = (async () => {
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) return null;
        if (adapter.info && (adapter.info.description || adapter.info.architecture || adapter.info.vendor)) {
          gpuAdapterName = [adapter.info.vendor, adapter.info.architecture, adapter.info.description]
            .filter(Boolean)
            .join(" ");
        } else {
          gpuAdapterName = "WebGPU adapter";
        }
        return await adapter.requestDevice();
      })();
    }
    return gpuDevicePromise;
  }

  async function validateWgslOnWebGpu(data) {
    const seq = ++validationSeq;
    gpuOutputWrap.hidden = true;
    gpuDiagnostics.hidden = true;
    gpuDiagnostics.textContent = "";

    if (!("gpu" in navigator) || !navigator.gpu) {
      gpuStatusBadge.className = "badge badge-muted";
      gpuStatusBadge.textContent = "WebGPU unavailable";
      gpuInfo.textContent =
        "WebGPU not available in this browser — translation & IR inspection remain active.";
      computeRunner.hidden = true;
      return;
    }

    if (!data || !data.ok) {
      gpuStatusBadge.className = "badge badge-muted";
      gpuStatusBadge.textContent = "Idle";
      computeRunner.hidden = true;
      return;
    }

    if (data.wgsl_error || !data.wgsl_source) {
      gpuStatusBadge.className = "badge badge-muted";
      gpuStatusBadge.textContent = "WGSL unavailable";
      gpuInfo.textContent = data.wgsl_error || "No WGSL output generated for this shader.";
      computeRunner.hidden = true;
      return;
    }

    gpuStatusBadge.className = "badge badge-muted";
    gpuStatusBadge.textContent = "Validating…";
    let device = null;
    try {
      device = await ensureGpuDevice();
    } catch (err) {
      if (seq !== validationSeq) return;
      gpuStatusBadge.className = "badge badge-err";
      gpuStatusBadge.textContent = "Adapter error";
      gpuInfo.textContent = String(err);
      computeRunner.hidden = true;
      return;
    }
    if (seq !== validationSeq) return;
    if (!device) {
      gpuStatusBadge.className = "badge badge-muted";
      gpuStatusBadge.textContent = "No WebGPU adapter";
      gpuInfo.textContent =
        "WebGPU API present, but no GPU adapter was returned — translation & IR inspection remain active.";
      computeRunner.hidden = true;
      return;
    }

    device.pushErrorScope("validation");
    const module = device.createShaderModule({ code: data.wgsl_source });
    const compInfo = await module.getCompilationInfo();
    const validationErr = await device.popErrorScope();
    if (seq !== validationSeq) return;

    const errors = compInfo.messages.filter((m) => m.type === "error");
    if (errors.length === 0 && !validationErr) {
      gpuStatusBadge.className = "badge";
      gpuStatusBadge.textContent = "WebGPU Validated · 0 errors";
      gpuInfo.textContent =
        "Compiled cleanly on " + gpuAdapterName + " (" + (data.wgsl_entry_point || "entry") + ").";
      computeRunner.hidden = !isBufferRunnableCompute(data);
    } else {
      gpuStatusBadge.className = "badge badge-err";
      gpuStatusBadge.textContent = "Validation error";
      gpuInfo.textContent = "WebGPU reported diagnostics on " + gpuAdapterName + ":";
      const lines = errors.map(
        (m) => "line " + m.lineNum + ":" + m.linePos + " — " + m.message
      );
      if (validationErr) lines.push(validationErr.message);
      gpuDiagnostics.hidden = false;
      gpuDiagnostics.textContent = lines.join("\n");
      computeRunner.hidden = true;
    }
  }

  async function runComputeOnWebGpu() {
    const data = lastData;
    if (!isBufferRunnableCompute(data)) return;
    const device = await ensureGpuDevice();
    if (!device) return;

    const cbVals = new Uint32Array(64);
    for (let i = 0; i < 4; i++) {
      const n = Number(cb0Inputs[i].value);
      cbVals[i] = Number.isFinite(n) ? (n >>> 0) : 0;
    }
    const srvVals = new Uint32Array(64);
    for (let i = 0; i < 64; i++) srvVals[i] = i;

    const createdBuffers = [];
    const bindings = data.wgsl_bindings;
    const layoutEntries = [];
    const groupEntries = [];
    let readbackSrc = null;
    let readbackName = "u0";

    const byteSize = 256;
    device.pushErrorScope("validation");
    try {
      for (const b of bindings) {
        let bufferType = "read-only-storage";
        let usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
        let initData = null;

        if (b.wgsl_kind === "UniformBuffer") {
          bufferType = "uniform";
          usage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
          initData = cbVals;
        } else if (b.wgsl_kind === "StorageBufferReadOnly") {
          bufferType = "read-only-storage";
          usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
          initData = srvVals;
        } else {
          bufferType = "storage";
          usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
        }

        const buf = device.createBuffer({ size: byteSize, usage });
        createdBuffers.push(buf);
        if (initData) {
          device.queue.writeBuffer(buf, 0, initData);
        }
        if (b.wgsl_kind === "StorageBufferReadWrite" && !readbackSrc) {
          readbackSrc = buf;
          readbackName = b.wgsl_name;
        }

        layoutEntries.push({
          binding: b.wgsl_binding,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: bufferType },
        });
        groupEntries.push({
          binding: b.wgsl_binding,
          resource: { buffer: buf },
        });
      }

      const staging = device.createBuffer({
        size: byteSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      createdBuffers.push(staging);

      // Explicit bind-group layout prevents layout: "auto" from pruning unused bindings.
      const bindGroupLayout = device.createBindGroupLayout({ entries: layoutEntries });
      const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
      const module = device.createShaderModule({ code: data.wgsl_source });
      const pipeline = await device.createComputePipelineAsync({
        layout: pipelineLayout,
        compute: { module, entryPoint: data.wgsl_entry_point || "main_cs" },
      });
      const bindGroup = device.createBindGroup({
        layout: bindGroupLayout,
        entries: groupEntries,
      });

      const t0 = performance.now();
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(1, 1, 1);
      pass.end();
      enc.copyBufferToBuffer(readbackSrc, 0, staging, 0, byteSize);
      device.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const elapsed = performance.now() - t0;
      const out = new Uint32Array(staging.getMappedRange().slice(0));
      staging.unmap();

      const err = await device.popErrorScope();
      if (err) {
        gpuDiagnostics.hidden = false;
        gpuDiagnostics.textContent = err.message;
        return;
      }

      const lines = [];
      for (let i = 0; i < 16; i += 4) {
        const row = [];
        for (let j = 0; j < 4; j++) {
          const idx = i + j;
          const v = out[idx];
          row.push(
            readbackName + "[" + String(idx).padStart(2, " ") + "]=" +
            String(v).padStart(5, " ") + " (0x" + v.toString(16).padStart(8, "0") + ")"
          );
        }
        lines.push(row.join("  "));
      }
      gpuDiagnostics.hidden = true;
      gpuOutputWrap.hidden = false;
      gpuOutputMeta.textContent =
        "Dispatched (1, 1, 1) on " + gpuAdapterName + " · readback " + elapsed.toFixed(2) + " ms";
      gpuOutputWords.textContent = lines.join("\n");
    } catch (err) {
      await device.popErrorScope();
      gpuDiagnostics.hidden = false;
      gpuDiagnostics.textContent = String(err);
    } finally {
      for (const buf of createdBuffers) buf.destroy();
    }
  }

  function renderOutputPane(data) {
    const target = targetSelect.value === "wgsl" ? "wgsl" : "msl";
    bindingSelect.disabled = target === "wgsl";

    if (target === "wgsl") {
      outputTitle.textContent = "Generated WebGPU Shading Language (WGSL)";
      copyBtn.textContent = "Copy WGSL";
      downloadBtn.textContent = "Download .wgsl";
      if (data.wgsl_error || !data.wgsl_source) {
        lastCode = "// WGSL translation unavailable: " + (data.wgsl_error || "unknown error");
      } else {
        lastCode = data.wgsl_source;
      }
      lastFilename = (data.wgsl_entry_point || data.entry_point || "shader") + ".wgsl";
    } else {
      outputTitle.textContent = "Generated Metal Shading Language (MSL)";
      copyBtn.textContent = "Copy MSL";
      downloadBtn.textContent = "Download .metal";
      lastCode = data.msl_source;
      lastFilename = (data.entry_point || "shader") + ".metal";
    }
    mslOutput.textContent = lastCode;
    renderBindings(data, target);
  }

  function renderResult(data, elapsedMs) {
    timeBadge.textContent = elapsedMs.toFixed(2) + " ms";
    if (!data.ok) {
      lastData = null;
      metaBadge.className = "badge badge-err";
      metaBadge.textContent = "Error";
      errorBanner.hidden = false;
      errorBanner.textContent = data.error || "Translation failed.";
      validateWgslOnWebGpu(null);
      return;
    }

    lastData = data;
    errorBanner.hidden = true;
    errorBanner.textContent = "";
    metaBadge.className = "badge";
    const sourceTag = customBytes ? customName + " · " : "";
    metaBadge.textContent =
      sourceTag + data.format + " · " + data.stage + " SM " + data.shader_model;
    irLabel.textContent = data.format === "DXIL" ? "LLVM 3.7 / DXIL SSA IR" : "SM4/5 Disassembly";
    irOutput.textContent = data.ir_source;
    renderSummary(data.stats);
    renderOutputPane(data);
    validateWgslOnWebGpu(data);
  }

  function runCurrent() {
    if (!wasmExports) return;
    const mode = Number(bindingSelect.value) || 0;
    const t0 = performance.now();
    let len;
    if (customBytes) {
      const ptr = wasmExports.mt4_wasm_prepare_input(customBytes.byteLength);
      // Re-acquire memory view immediately after allocation.
      new Uint8Array(wasmExports.memory.buffer, ptr, customBytes.byteLength).set(customBytes);
      len = wasmExports.mt4_wasm_translate(mode);
    } else {
      const presetId = Number(presetSelect.value) || 0;
      len = wasmExports.mt4_wasm_load_preset(presetId, mode);
    }
    const data = readOutputJson(len);
    const elapsed = performance.now() - t0;
    renderResult(data, elapsed);
  }

  async function loadFile(file) {
    if (!file) return;
    const buf = await file.arrayBuffer();
    customBytes = new Uint8Array(buf);
    customName = file.name;
    runCurrent();
  }

  presetSelect.addEventListener("change", () => {
    customBytes = null;
    customName = "";
    runCurrent();
  });

  targetSelect.addEventListener("change", () => {
    if (lastData) renderOutputPane(lastData);
  });

  bindingSelect.addEventListener("change", () => {
    runCurrent();
  });

  runGpuBtn.addEventListener("click", () => {
    runComputeOnWebGpu();
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      loadFile(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  copyBtn.addEventListener("click", async () => {
    if (!lastCode) return;
    try {
      await navigator.clipboard.writeText(lastCode);
      const prev = copyBtn.textContent;
      copyBtn.textContent = "Copied!";
      setTimeout(() => { copyBtn.textContent = prev; }, 1200);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = lastCode;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
  });

  downloadBtn.addEventListener("click", () => {
    if (!lastCode) return;
    const blob = new Blob([lastCode], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = lastFilename;
    a.click();
    URL.revokeObjectURL(url);
  });

  let dragDepth = 0;
  window.addEventListener("dragenter", (ev) => {
    ev.preventDefault();
    dragDepth += 1;
    dropOverlay.hidden = false;
  });
  window.addEventListener("dragover", (ev) => {
    ev.preventDefault();
  });
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropOverlay.hidden = true;
  });
  window.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dragDepth = 0;
    dropOverlay.hidden = true;
    const files = ev.dataTransfer && ev.dataTransfer.files;
    if (files && files[0]) loadFile(files[0]);
  });

  async function init() {
    try {
      const resp = await fetch("mt4_playground_wasm.wasm");
      if (!resp.ok) throw new Error("Failed to fetch WASM: HTTP " + resp.status);
      const bytes = await resp.arrayBuffer();
      const { instance } = await WebAssembly.instantiate(bytes);
      wasmExports = instance.exports;
      runCurrent();
    } catch (err) {
      metaBadge.className = "badge badge-err";
      metaBadge.textContent = "WASM load failed";
      errorBanner.hidden = false;
      errorBanner.textContent = String(err);
      irOutput.textContent = "";
      mslOutput.textContent = "";
    }
  }

  init();
})();
