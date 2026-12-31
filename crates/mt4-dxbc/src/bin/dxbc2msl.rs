#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{self, Write};
use std::process;

use mt4_dxbc::{
    disassemble_dxbc, infer_root_binding_plan, translate_dxbc_standalone, translate_dxbc_to_msl,
    translate_dxbc_to_wgsl, DxbcContainer, MslBindingModel, Sm5Program, StandaloneMslBinding,
    WgslBinding,
};

fn usage() {
    eprintln!(
        "dxbc2msl - clean-room DXBC (SM4.0/5.0/5.1) to Metal/WGSL shader translator\n\
         \n\
         USAGE:\n\
           dxbc2msl <input.dxbc> [OPTIONS]\n\
         \n\
         OPTIONS:\n\
           --inspect                 Print container signatures, resource bindings, and SM5 stats\n\
           --disasm                  Print human-readable SM4/5 disassembly\n\
           --target <TARGET>         Output shading language: msl (default) or wgsl\n\
           --standalone              Emit direct Metal 3.1+/4 bindings (alias for --binding-model standalone)\n\
           --binding-model <MODEL>   Target ABI for MSL: mt4 (default) or standalone\n\
           --json                    Emit structured JSON output\n\
           -o, --output FILE         Write output to FILE instead of stdout\n\
           -h, --help                Show this help message"
    );
}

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
                use core::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_inspect(container: &DxbcContainer, prog: &Sm5Program, as_json: bool) -> String {
    use core::fmt::Write as _;
    let mut out = String::new();
    if as_json {
        let _ = writeln!(out, "{{");
        let _ = writeln!(out, "  \"stage\": {},", json_escape(&format!("{:?}", prog.stage)));
        let _ = writeln!(
            out,
            "  \"shader_model\": \"{}.{}\",",
            prog.major_version, prog.minor_version
        );
        let _ = writeln!(
            out,
            "  \"threads_per_threadgroup\": [{}, {}, {}],",
            prog.thread_group[0], prog.thread_group[1], prog.thread_group[2]
        );
        let _ = writeln!(out, "  \"temps\": {},", prog.temp_count);
        let _ = writeln!(out, "  \"instructions\": {},", prog.instructions.len());
        let _ = writeln!(out, "  \"inputs\": {},", container.inputs.len());
        let _ = writeln!(out, "  \"outputs\": {},", container.outputs.len());
        let _ = writeln!(out, "  \"cbuffers\": {},", prog.cbuffers.len());
        let _ = writeln!(out, "  \"srvs\": {},", prog.srvs.len());
        let _ = writeln!(out, "  \"uavs\": {},", prog.uavs.len());
        let _ = writeln!(out, "  \"samplers\": {}", prog.samplers.len());
        let _ = writeln!(out, "}}");
    } else {
        let _ = writeln!(
            out,
            "Stage: {:?} (SM {}.{})",
            prog.stage, prog.major_version, prog.minor_version
        );
        if prog.thread_group != [0, 0, 0] {
            let _ = writeln!(
                out,
                "Threadgroup: {}x{}x{}",
                prog.thread_group[0], prog.thread_group[1], prog.thread_group[2]
            );
        }
        let _ = writeln!(
            out,
            "Temps: {} | TGSMs: {} | Instructions: {}",
            prog.temp_count,
            prog.tgsms.len(),
            prog.instructions.len()
        );
        let _ = writeln!(out, "Inputs ({}):", container.inputs.len());
        for inp in &container.inputs {
            let _ = writeln!(
                out,
                "  v{}: {}{} ({:?}, mask=0x{:x}, sv={:?})",
                inp.register,
                inp.semantic_name,
                inp.semantic_index,
                inp.component_type,
                inp.mask,
                inp.system_value
            );
        }
        let _ = writeln!(out, "Outputs ({}):", container.outputs.len());
        for o in &container.outputs {
            let _ = writeln!(
                out,
                "  o{}: {}{} ({:?}, mask=0x{:x}, sv={:?})",
                o.register,
                o.semantic_name,
                o.semantic_index,
                o.component_type,
                o.mask,
                o.system_value
            );
        }
        let _ = writeln!(
            out,
            "Bindings: {} CBV, {} SRV, {} UAV, {} Sampler",
            prog.cbuffers.len(),
            prog.srvs.len(),
            prog.uavs.len(),
            prog.samplers.len()
        );
    }
    out
}

fn format_bindings_json(bindings: &[StandaloneMslBinding]) -> String {
    use core::fmt::Write as _;
    let mut out = String::from("[");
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
    out
}

fn format_wgsl_bindings_json(bindings: &[WgslBinding]) -> String {
    use core::fmt::Write as _;
    let mut out = String::from("[");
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
    out
}

fn run() -> Result<(), String> {
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut inspect = false;
    let mut disasm = false;
    let mut as_json = false;
    let mut target_wgsl = false;
    let mut binding_model = MslBindingModel::Mt4Bindless;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            "--inspect" => inspect = true,
            "--disasm" => disasm = true,
            "--json" => as_json = true,
            "--standalone" => binding_model = MslBindingModel::Standalone,
            "--target" => {
                let val = args
                    .next()
                    .ok_or("missing value after --target (expected msl or wgsl)")?;
                target_wgsl = match val.as_str() {
                    "msl" => false,
                    "wgsl" => true,
                    other => {
                        return Err(format!(
                            "unknown target '{other}' (expected msl or wgsl)"
                        ));
                    }
                };
            }
            "--binding-model" => {
                let val = args
                    .next()
                    .ok_or("missing value after --binding-model (expected mt4 or standalone)")?;
                binding_model = match val.as_str() {
                    "mt4" | "mt4-bindless" => MslBindingModel::Mt4Bindless,
                    "standalone" => MslBindingModel::Standalone,
                    other => {
                        return Err(format!(
                            "unknown binding model '{other}' (expected mt4 or standalone)"
                        ));
                    }
                };
            }
            "-o" | "--output" => {
                output_path = Some(args.next().ok_or("missing path after -o/--output")?);
            }
            a if a.starts_with('-') => {
                return Err(format!("unknown flag: {a}"));
            }
            path => {
                if input_path.is_some() {
                    return Err(format!("unexpected positional argument: {path}"));
                }
                input_path = Some(path.to_string());
            }
        }
    }

    let input_path = match input_path {
        Some(p) => p,
        None => {
            usage();
            return Err("missing input DXBC file path".into());
        }
    };

    let bytes =
        fs::read(&input_path).map_err(|e| format!("failed to read '{input_path}': {e}"))?;
    let container = DxbcContainer::parse(&bytes).map_err(|e| e.to_string())?;
    let prog = Sm5Program::decode(container.shader_words()).map_err(|e| e.to_string())?;

    let rendered = if inspect {
        format_inspect(&container, &prog, as_json)
    } else if disasm {
        let asm = disassemble_dxbc(&bytes).map_err(|e| e.to_string())?;
        if as_json {
            use core::fmt::Write as _;
            let mut j = String::new();
            let _ = writeln!(j, "{{");
            let _ = writeln!(j, "  \"stage\": {},", json_escape(&format!("{:?}", prog.stage)));
            let _ = writeln!(
                j,
                "  \"shader_model\": \"{}.{}\",",
                prog.major_version, prog.minor_version
            );
            let _ = writeln!(j, "  \"disassembly\": {}", json_escape(&asm));
            let _ = writeln!(j, "}}");
            j
        } else {
            asm
        }
    } else if target_wgsl {
        let tr = translate_dxbc_to_wgsl(&bytes).map_err(|e| e.to_string())?;
        if as_json {
            use core::fmt::Write as _;
            let mut j = String::new();
            let _ = writeln!(j, "{{");
            let _ = writeln!(j, "  \"target\": \"wgsl\",");
            let _ = writeln!(j, "  \"stage\": {},", json_escape(&format!("{:?}", tr.stage)));
            let _ = writeln!(j, "  \"entry_point\": {},", json_escape(&tr.entry_point));
            let _ = writeln!(
                j,
                "  \"threads_per_threadgroup\": [{}, {}, {}],",
                tr.threads_per_threadgroup[0],
                tr.threads_per_threadgroup[1],
                tr.threads_per_threadgroup[2]
            );
            let _ = writeln!(
                j,
                "  \"bindings\": {},",
                format_wgsl_bindings_json(&tr.bindings)
            );
            let _ = writeln!(j, "  \"wgsl_source\": {}", json_escape(&tr.wgsl_source));
            let _ = writeln!(j, "}}");
            j
        } else {
            tr.wgsl_source
        }
    } else {
        match binding_model {
            MslBindingModel::Mt4Bindless => {
                let plan = infer_root_binding_plan(&prog);
                let tr = translate_dxbc_to_msl(&bytes, &plan).map_err(|e| e.to_string())?;
                if as_json {
                    use core::fmt::Write as _;
                    let mut j = String::new();
                    let _ = writeln!(j, "{{");
                    let _ = writeln!(j, "  \"stage\": {},", json_escape(&format!("{:?}", tr.stage)));
                    let _ = writeln!(j, "  \"entry_point\": {},", json_escape(&tr.entry_point));
                    let _ = writeln!(
                        j,
                        "  \"binding_model\": \"mt4-bindless\","
                    );
                    let _ = writeln!(
                        j,
                        "  \"threads_per_threadgroup\": [{}, {}, {}],",
                        tr.threads_per_threadgroup[0],
                        tr.threads_per_threadgroup[1],
                        tr.threads_per_threadgroup[2]
                    );
                    let _ = writeln!(j, "  \"msl_source\": {}", json_escape(&tr.msl_source));
                    let _ = writeln!(j, "}}");
                    j
                } else {
                    tr.msl_source
                }
            }
            MslBindingModel::Standalone => {
                let res = translate_dxbc_standalone(&bytes).map_err(|e| e.to_string())?;
                let tr = res.translation;
                if as_json {
                    use core::fmt::Write as _;
                    let mut j = String::new();
                    let _ = writeln!(j, "{{");
                    let _ = writeln!(j, "  \"stage\": {},", json_escape(&format!("{:?}", tr.stage)));
                    let _ = writeln!(j, "  \"entry_point\": {},", json_escape(&tr.entry_point));
                    let _ = writeln!(j, "  \"binding_model\": \"standalone\",");
                    let _ = writeln!(
                        j,
                        "  \"threads_per_threadgroup\": [{}, {}, {}],",
                        tr.threads_per_threadgroup[0],
                        tr.threads_per_threadgroup[1],
                        tr.threads_per_threadgroup[2]
                    );
                    let _ = writeln!(
                        j,
                        "  \"bindings\": {},",
                        format_bindings_json(&res.bindings)
                    );
                    let _ = writeln!(j, "  \"msl_source\": {}", json_escape(&tr.msl_source));
                    let _ = writeln!(j, "}}");
                    j
                } else {
                    tr.msl_source
                }
            }
        }
    };

    if let Some(out_path) = output_path {
        fs::write(&out_path, rendered.as_bytes())
            .map_err(|e| format!("failed to write '{out_path}': {e}"))?;
    } else {
        io::stdout()
            .write_all(rendered.as_bytes())
            .map_err(|e| format!("stdout write failed: {e}"))?;
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
