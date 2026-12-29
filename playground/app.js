(() => {
  "use strict";

  const presetSelect = document.getElementById("presetSelect");
  const bindingSelect = document.getElementById("bindingSelect");
  const fileInput = document.getElementById("fileInput");
  const metaBadge = document.getElementById("metaBadge");
  const timeBadge = document.getElementById("timeBadge");
  const irLabel = document.getElementById("irLabel");
  const irOutput = document.getElementById("irOutput");
  const mslOutput = document.getElementById("mslOutput");
  const summaryGrid = document.getElementById("summaryGrid");
  const bindingRows = document.getElementById("bindingRows");
  const errorBanner = document.getElementById("errorBanner");
  const copyBtn = document.getElementById("copyBtn");
  const downloadBtn = document.getElementById("downloadBtn");
  const dropOverlay = document.getElementById("dropOverlay");

  const decoder = new TextDecoder("utf-8");
  let wasmExports = null;
  let customBytes = null;
  let customName = "";
  let lastMsl = "";
  let lastFilename = "shader.metal";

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

  function renderBindings(data) {
    clearChildren(bindingRows);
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

  function renderResult(data, elapsedMs) {
    timeBadge.textContent = elapsedMs.toFixed(2) + " ms";
    if (!data.ok) {
      metaBadge.className = "badge badge-err";
      metaBadge.textContent = "Error";
      errorBanner.hidden = false;
      errorBanner.textContent = data.error || "Translation failed.";
      return;
    }

    errorBanner.hidden = true;
    errorBanner.textContent = "";
    metaBadge.className = "badge";
    const sourceTag = customBytes ? customName + " · " : "";
    metaBadge.textContent =
      sourceTag + data.format + " · " + data.stage + " SM " + data.shader_model;
    irLabel.textContent = data.format === "DXIL" ? "LLVM 3.7 / DXIL SSA IR" : "SM4/5 Disassembly";
    irOutput.textContent = data.ir_source;
    mslOutput.textContent = data.msl_source;
    lastMsl = data.msl_source;
    lastFilename = (data.entry_point || "shader") + ".metal";
    renderSummary(data.stats);
    renderBindings(data);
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

  bindingSelect.addEventListener("change", () => {
    runCurrent();
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      loadFile(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  copyBtn.addEventListener("click", async () => {
    if (!lastMsl) return;
    try {
      await navigator.clipboard.writeText(lastMsl);
      const prev = copyBtn.textContent;
      copyBtn.textContent = "Copied!";
      setTimeout(() => { copyBtn.textContent = prev; }, 1200);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = lastMsl;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
  });

  downloadBtn.addEventListener("click", () => {
    if (!lastMsl) return;
    const blob = new Blob([lastMsl], { type: "text/plain;charset=utf-8" });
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
