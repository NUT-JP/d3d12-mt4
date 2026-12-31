//! Zero-dependency WebAssembly bridge exposing pure-Rust `mt4-dxbc` and `mt4-dxil`
//! inspection, disassembly/IR formatting, and Metal Shading Language translation.

pub mod presets;

use core::fmt::Write as _;
use std::sync::Mutex;

use mt4_dxbc::{
    disassemble_dxbc, infer_root_binding_plan as infer_dxbc_plan, reflect_dxbc,
    translate_dxbc_standalone, translate_dxbc_to_msl, translate_dxbc_to_wgsl, DxbcContainer,
    Sm5Program, StandaloneMslBinding, WgslBinding,
};
use mt4_dxil::dxil::{DxilContainer, DxilProgram};
use mt4_dxil::ir::LlvmModule;
use mt4_dxil::{
    format_dxil_ir, infer_root_binding_plan as infer_dxil_plan, reflect_dxil,
    translate_dxil_standalone, translate_dxil_to_msl, translate_dxil_to_wgsl,
};

struct Scratch {
    input: Vec<u8>,
    output: Vec<u8>,
}

static SCRATCH: Mutex<Scratch> = Mutex::new(Scratch {
    input: Vec::new(),
    output: Vec::new(),
});

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn error_json(msg: &str) -> String {
    format!("{{\"ok\":false,\"error\":{}}}", json_escape(msg))
}

fn is_dxil_blob(bytes: &[u8]) -> bool {
    if bytes.starts_with(b"BC\xc0\xde") {
        return true;
    }
    if bytes.len() < 32 || &bytes[0..4] != b"DXBC" {
        return false;
    }
    let chunk_count =
        u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
    for i in 0..chunk_count {
        let off_pos = 32 + i * 4;
        let Some(slice) = bytes.get(off_pos..off_pos + 4) else {
            break;
        };
        let chunk_off =
            u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as usize;
        if let Some(fourcc) = bytes.get(chunk_off..chunk_off + 4) {
            if fourcc == b"DXIL" || fourcc == b"ILDB" {
                return true;
            }
        }
    }
    false
}

fn write_bindings_json(out: &mut String, bindings: &[StandaloneMslBinding]) {
    out.push('[');
    for (i, b) in bindings.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"kind\":{},\"register\":{},\"space\":{},\"msl_space\":{},\"msl_index\":{},\"msl_name\":{}}}",
            json_escape(&format!("{:?}", b.kind)),
            b.shader_register,
            b.register_space,
            json_escape(&format!("{:?}", b.msl_space)),
            b.msl_index,
            json_escape(&b.msl_name),
        );
    }
    out.push(']');
}

fn write_wgsl_bindings_json(out: &mut String, bindings: &[WgslBinding]) {
    out.push('[');
    for (i, b) in bindings.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"kind\":{},\"register\":{},\"space\":{},\"wgsl_group\":{},\"wgsl_binding\":{},\"wgsl_kind\":{},\"wgsl_name\":{}}}",
            json_escape(&format!("{:?}", b.kind)),
            b.shader_register,
            b.register_space,
            b.wgsl_group,
            b.wgsl_binding,
            json_escape(&format!("{:?}", b.wgsl_kind)),
            json_escape(&b.wgsl_name),
        );
    }
    out.push(']');
}

fn write_wgsl_fields(
    out: &mut String,
    wgsl_res: Result<(String, String, Vec<WgslBinding>), String>,
) {
    match wgsl_res {
        Ok((src, entry, bindings)) => {
            let _ = write!(
                out,
                ",\"wgsl_source\":{},\"wgsl_entry_point\":{},\"wgsl_bindings\":",
                json_escape(&src),
                json_escape(&entry),
            );
            write_wgsl_bindings_json(out, &bindings);
            out.push_str(",\"wgsl_error\":\"\"");
        }
        Err(err) => {
            let _ = write!(
                out,
                ",\"wgsl_source\":\"\",\"wgsl_entry_point\":\"\",\"wgsl_bindings\":[],\"wgsl_error\":{}",
                json_escape(&err),
            );
        }
    }
}

fn translate_dxil_json(bytes: &[u8], binding_mode: u32) -> Result<String, String> {
    let refl = reflect_dxil(bytes).map_err(|e| e.to_string())?;
    let ir = format_dxil_ir(bytes).map_err(|e| e.to_string())?;

    let (binding_label, msl_source, entry_point, tg, bindings) = match binding_mode {
        0 => {
            let res = translate_dxil_standalone(bytes).map_err(|e| e.to_string())?;
            (
                "standalone",
                res.translation.msl_source,
                res.translation.entry_point,
                res.translation.threads_per_threadgroup,
                res.bindings,
            )
        }
        1 => {
            let container = DxilContainer::parse(bytes).map_err(|e| e.to_string())?;
            let module = LlvmModule::parse(container.bitcode()).map_err(|e| e.to_string())?;
            let prog = DxilProgram::from_module(&container, &module).map_err(|e| e.to_string())?;
            let plan = infer_dxil_plan(&prog);
            let tr = translate_dxil_to_msl(bytes, &plan).map_err(|e| e.to_string())?;
            (
                "mt4-bindless",
                tr.msl_source,
                tr.entry_point,
                tr.threads_per_threadgroup,
                Vec::new(),
            )
        }
        other => return Err(format!("invalid binding_mode {other} (expected 0 or 1)")),
    };

    let mut out = String::with_capacity(msl_source.len() + ir.len() + 512);
    let _ = write!(
        out,
        "{{\"ok\":true,\"format\":\"DXIL\",\"stage\":{},\"shader_model\":\"{}.{}\",\"entry_point\":{},\"binding_model\":{},\"threads_per_threadgroup\":[{},{},{}],\"msl_source\":{},\"ir_source\":{},\"inputs\":[",
        json_escape(&format!("{:?}", refl.stage)),
        refl.shader_model.0,
        refl.shader_model.1,
        json_escape(&entry_point),
        json_escape(binding_label),
        tg[0],
        tg[1],
        tg[2],
        json_escape(&msl_source),
        json_escape(&ir),
    );
    for (i, inp) in refl.inputs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":{},\"index\":{},\"type\":{}}}",
            json_escape(&inp.semantic_name),
            inp.semantic_index,
            json_escape(&format!("{:?}", inp.comp_type)),
        );
    }
    out.push_str("],\"outputs\":[");
    for (i, o) in refl.outputs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":{},\"index\":{},\"type\":{}}}",
            json_escape(&o.semantic_name),
            o.semantic_index,
            json_escape(&format!("{:?}", o.comp_type)),
        );
    }
    out.push_str("],\"bindings\":");
    write_bindings_json(&mut out, &bindings);
    let wgsl_res = translate_dxil_to_wgsl(bytes)
        .map(|w| (w.wgsl_source, w.entry_point, w.bindings))
        .map_err(|e| e.to_string());
    write_wgsl_fields(&mut out, wgsl_res);
    let _ = write!(
        out,
        ",\"stats\":{{\"basic_blocks\":{},\"instructions\":{},\"cbvs\":{},\"srvs\":{},\"uavs\":{},\"samplers\":{}}}}}",
        refl.basic_block_count,
        refl.instruction_count,
        refl.cbvs.len(),
        refl.srvs.len(),
        refl.uavs.len(),
        refl.samplers.len(),
    );
    Ok(out)
}

fn translate_dxbc_json(bytes: &[u8], binding_mode: u32) -> Result<String, String> {
    let refl = reflect_dxbc(bytes).map_err(|e| e.to_string())?;
    let disasm = disassemble_dxbc(bytes).map_err(|e| e.to_string())?;

    let (binding_label, msl_source, entry_point, tg, bindings) = match binding_mode {
        0 => {
            let res = translate_dxbc_standalone(bytes).map_err(|e| e.to_string())?;
            (
                "standalone",
                res.translation.msl_source,
                res.translation.entry_point,
                res.translation.threads_per_threadgroup,
                res.bindings,
            )
        }
        1 => {
            let container = DxbcContainer::parse(bytes).map_err(|e| e.to_string())?;
            let prog = Sm5Program::decode(container.shader_words()).map_err(|e| e.to_string())?;
            let plan = infer_dxbc_plan(&prog);
            let tr = translate_dxbc_to_msl(bytes, &plan).map_err(|e| e.to_string())?;
            (
                "mt4-bindless",
                tr.msl_source,
                tr.entry_point,
                tr.threads_per_threadgroup,
                Vec::new(),
            )
        }
        other => return Err(format!("invalid binding_mode {other} (expected 0 or 1)")),
    };

    let mut out = String::with_capacity(msl_source.len() + disasm.len() + 512);
    let _ = write!(
        out,
        "{{\"ok\":true,\"format\":\"DXBC\",\"stage\":{},\"shader_model\":\"{}.{}\",\"entry_point\":{},\"binding_model\":{},\"threads_per_threadgroup\":[{},{},{}],\"msl_source\":{},\"ir_source\":{},\"inputs\":[",
        json_escape(&format!("{:?}", refl.stage)),
        refl.shader_model.0,
        refl.shader_model.1,
        json_escape(&entry_point),
        json_escape(binding_label),
        tg[0],
        tg[1],
        tg[2],
        json_escape(&msl_source),
        json_escape(&disasm),
    );
    for (i, inp) in refl.inputs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":{},\"index\":{},\"type\":{}}}",
            json_escape(&inp.semantic_name),
            inp.semantic_index,
            json_escape(&format!("{:?}", inp.component_type)),
        );
    }
    out.push_str("],\"outputs\":[");
    for (i, o) in refl.outputs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":{},\"index\":{},\"type\":{}}}",
            json_escape(&o.semantic_name),
            o.semantic_index,
            json_escape(&format!("{:?}", o.component_type)),
        );
    }
    out.push_str("],\"bindings\":");
    write_bindings_json(&mut out, &bindings);
    let wgsl_res = translate_dxbc_to_wgsl(bytes)
        .map(|w| (w.wgsl_source, w.entry_point, w.bindings))
        .map_err(|e| e.to_string());
    write_wgsl_fields(&mut out, wgsl_res);
    let _ = write!(
        out,
        ",\"stats\":{{\"temps\":{},\"instructions\":{},\"cbvs\":{},\"srvs\":{},\"uavs\":{},\"samplers\":{}}}}}",
        refl.temp_count,
        refl.instruction_count,
        refl.cbuffers.len(),
        refl.srvs.len(),
        refl.uavs.len(),
        refl.samplers.len(),
    );
    Ok(out)
}

/// Translates raw DXBC or DXIL bytes and returns a JSON payload string.
pub fn translate_bytes_to_json(bytes: &[u8], binding_mode: u32) -> String {
    if bytes.is_empty() {
        return error_json("empty shader input");
    }
    let result = if is_dxil_blob(bytes) {
        translate_dxil_json(bytes, binding_mode)
    } else {
        translate_dxbc_json(bytes, binding_mode)
    };
    match result {
        Ok(json) => json,
        Err(err) => error_json(&err),
    }
}

/// Allocates/resizes the WASM input buffer and returns its byte offset in linear memory.
#[no_mangle]
pub extern "C" fn mt4_wasm_prepare_input(len: usize) -> usize {
    let mut s = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    s.input.clear();
    s.input.resize(len, 0);
    s.input.as_mut_ptr() as usize
}

/// Translates the bytes currently stored in the WASM input buffer and returns JSON output length.
#[no_mangle]
pub extern "C" fn mt4_wasm_translate(binding_mode: u32) -> usize {
    let mut s = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    let json = translate_bytes_to_json(&s.input, binding_mode);
    s.output = json.into_bytes();
    s.output.len()
}

/// Loads a built-in preset (`0..=3`), translates it, and returns JSON output length.
#[no_mangle]
pub extern "C" fn mt4_wasm_load_preset(preset_id: u32, binding_mode: u32) -> usize {
    let mut s = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    let json = match presets::preset_bytes(preset_id) {
        Some((_, bytes)) => {
            s.input = bytes;
            translate_bytes_to_json(&s.input, binding_mode)
        }
        None => error_json(&format!("unknown preset_id {preset_id}")),
    };
    s.output = json.into_bytes();
    s.output.len()
}

/// Returns the byte offset of the last JSON output in linear memory.
#[no_mangle]
pub extern "C" fn mt4_wasm_output_ptr() -> usize {
    let s = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    s.output.as_ptr() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_presets_translate_in_both_binding_modes() {
        for preset_id in 0..=3 {
            let (label, bytes) = presets::preset_bytes(preset_id).expect("preset exists");
            for mode in [0u32, 1u32] {
                let json = translate_bytes_to_json(&bytes, mode);
                assert!(
                    json.starts_with("{\"ok\":true,"),
                    "preset {preset_id} ({label}) mode {mode} failed: {json}"
                );
                assert!(json.contains("\"msl_source\":\""));
                assert!(json.contains("\"ir_source\":\""));
            }
        }
    }

    #[test]
    fn all_presets_translate_to_valid_naga_wgsl() {
        for preset_id in 0..=3 {
            let (label, bytes) = presets::preset_bytes(preset_id).expect("preset exists");
            let wgsl = if is_dxil_blob(&bytes) {
                translate_dxil_to_wgsl(&bytes)
                    .unwrap_or_else(|e| panic!("preset {preset_id} ({label}) dxil wgsl: {e}"))
                    .wgsl_source
            } else {
                translate_dxbc_to_wgsl(&bytes)
                    .unwrap_or_else(|e| panic!("preset {preset_id} ({label}) dxbc wgsl: {e}"))
                    .wgsl_source
            };
            let module = naga::front::wgsl::parse_str(&wgsl).unwrap_or_else(|err| {
                panic!(
                    "preset {preset_id} ({label}) naga parse failed:\n{}\n--- WGSL ---\n{wgsl}",
                    err.emit_to_string(&wgsl)
                )
            });
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator.validate(&module).unwrap_or_else(|err| {
                panic!(
                    "preset {preset_id} ({label}) naga validation failed:\n{}\n--- WGSL ---\n{wgsl}",
                    err.emit_to_string(&wgsl)
                )
            });
        }
    }

    #[test]
    fn rejects_invalid_and_unknown_preset() {
        let bad = translate_bytes_to_json(b"NOT_A_SHADER", 0);
        assert!(bad.starts_with("{\"ok\":false,"));
        let empty = translate_bytes_to_json(b"", 0);
        assert!(empty.starts_with("{\"ok\":false,"));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn all_presets_compile_under_metal31_standalone() {
        use std::process::Command;
        let dir = std::env::temp_dir().join("mt4_playground_presets_test");
        let _ = std::fs::create_dir_all(&dir);
        for preset_id in 0..=3 {
            let (label, bytes) = presets::preset_bytes(preset_id).expect("preset exists");
            let msl = if is_dxil_blob(&bytes) {
                translate_dxil_standalone(&bytes)
                    .expect("dxil standalone")
                    .translation
                    .msl_source
            } else {
                translate_dxbc_standalone(&bytes)
                    .expect("dxbc standalone")
                    .translation
                    .msl_source
            };
            let src = dir.join(format!("preset_{preset_id}.metal"));
            let air = dir.join(format!("preset_{preset_id}.air"));
            std::fs::write(&src, &msl).expect("write metal");
            let out = Command::new("xcrun")
                .args([
                    "-sdk",
                    "macosx",
                    "metal",
                    "-std=metal3.1",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unused-function",
                    "-Werror",
                    "-c",
                ])
                .arg(&src)
                .arg("-o")
                .arg(&air)
                .output()
                .expect("run xcrun metal");
            let _ = std::fs::remove_file(&src);
            let _ = std::fs::remove_file(&air);
            assert!(
                out.status.success(),
                "preset {preset_id} ({label}) failed metal 3.1 compile:\n{}\n--- MSL ---\n{msl}",
                String::from_utf8_lossy(&out.stderr),
            );
        }
    }
}
