#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{self, Write};
use std::process;

use mt4_dxil::dxil::{DxilContainer, DxilProgram, DxilResource};
use mt4_dxil::ir::LlvmModule;
use mt4_dxil::{
    translate_dxil_to_msl, DescRangeBinding, DescType, RootBindingPlan, RootParamBinding,
};

fn usage() {
    eprintln!(
        "dxil2msl - clean-room, zero-LLVM DXIL (SM6.0-6.6) to Metal Shading Language 4 translator\n\
         \n\
         USAGE:\n\
           dxil2msl <input.dxil> [OPTIONS]\n\
         \n\
         OPTIONS:\n\
           --inspect          Print DXIL shader model, signatures, resources, and IR stats\n\
           --json             Emit structured JSON output\n\
           -o, --output FILE  Write output to FILE instead of stdout\n\
           -h, --help         Show this help message"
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

fn push_ranges(
    bounded: &mut Vec<DescRangeBinding>,
    unbounded: &mut Vec<DescRangeBinding>,
    off: &mut u32,
    kind: DescType,
    items: &[DxilResource],
) {
    for r in items {
        if r.range_size == 0 || r.range_size == u32::MAX {
            unbounded.push(DescRangeBinding {
                kind,
                num_descriptors: u32::MAX,
                base_register: r.lower_bound,
                register_space: r.space,
                offset_in_descriptors: 0,
            });
        } else {
            bounded.push(DescRangeBinding {
                kind,
                num_descriptors: r.range_size,
                base_register: r.lower_bound,
                register_space: r.space,
                offset_in_descriptors: *off,
            });
            *off = off.saturating_add(r.range_size);
        }
    }
}

fn infer_root_plan(prog: &DxilProgram<'_>) -> RootBindingPlan {
    let mut cbv_srv_uav = Vec::new();
    let mut unbounded_tables = Vec::new();
    let mut off = 0u32;
    push_ranges(&mut cbv_srv_uav, &mut unbounded_tables, &mut off, DescType::Cbv, &prog.cbvs);
    push_ranges(&mut cbv_srv_uav, &mut unbounded_tables, &mut off, DescType::Srv, &prog.srvs);
    push_ranges(&mut cbv_srv_uav, &mut unbounded_tables, &mut off, DescType::Uav, &prog.uavs);

    let mut samplers = Vec::new();
    let mut soff = 0u32;
    push_ranges(&mut samplers, &mut unbounded_tables, &mut soff, DescType::Sampler, &prog.samplers);

    let mut params = Vec::new();
    if !cbv_srv_uav.is_empty() {
        params.push(RootParamBinding::DescriptorTable {
            ranges: cbv_srv_uav,
            visibility: 0,
        });
    }
    if !samplers.is_empty() {
        params.push(RootParamBinding::DescriptorTable {
            ranges: samplers,
            visibility: 0,
        });
    }
    for range in unbounded_tables {
        params.push(RootParamBinding::DescriptorTable {
            ranges: vec![range],
            visibility: 0,
        });
    }

    RootBindingPlan {
        params,
        static_samplers: Vec::new(),
    }
}

fn format_inspect(prog: &DxilProgram<'_>, as_json: bool) -> String {
    use core::fmt::Write as _;
    let body = prog.entry_body();
    let inst_count: usize = body.blocks.iter().map(|b| b.instructions.len()).sum();
    let mut out = String::new();
    if as_json {
        let _ = writeln!(out, "{{");
        let _ = writeln!(out, "  \"stage\": {},", json_escape(&format!("{:?}", prog.stage)));
        let _ = writeln!(
            out,
            "  \"shader_model\": \"{}.{}\",",
            prog.shader_model.0, prog.shader_model.1
        );
        let _ = writeln!(out, "  \"entry_name\": {},", json_escape(&prog.entry_name));
        let _ = writeln!(
            out,
            "  \"threads_per_threadgroup\": [{}, {}, {}],",
            prog.threads_per_threadgroup[0],
            prog.threads_per_threadgroup[1],
            prog.threads_per_threadgroup[2]
        );
        let _ = writeln!(out, "  \"basic_blocks\": {},", body.blocks.len());
        let _ = writeln!(out, "  \"instructions\": {},", inst_count);
        let _ = writeln!(out, "  \"inputs\": {},", prog.inputs.len());
        let _ = writeln!(out, "  \"outputs\": {},", prog.outputs.len());
        let _ = writeln!(out, "  \"cbvs\": {},", prog.cbvs.len());
        let _ = writeln!(out, "  \"srvs\": {},", prog.srvs.len());
        let _ = writeln!(out, "  \"uavs\": {},", prog.uavs.len());
        let _ = writeln!(out, "  \"samplers\": {}", prog.samplers.len());
        let _ = writeln!(out, "}}");
    } else {
        let _ = writeln!(
            out,
            "Stage: {:?} (SM {}.{}, entry={})",
            prog.stage, prog.shader_model.0, prog.shader_model.1, prog.entry_name
        );
        if prog.threads_per_threadgroup != [0, 0, 0] {
            let _ = writeln!(
                out,
                "Threadgroup: {}x{}x{}",
                prog.threads_per_threadgroup[0],
                prog.threads_per_threadgroup[1],
                prog.threads_per_threadgroup[2]
            );
        }
        let _ = writeln!(
            out,
            "IR: {} basic blocks, {} instructions",
            body.blocks.len(),
            inst_count
        );
        let _ = writeln!(out, "Inputs ({}):", prog.inputs.len());
        for inp in &prog.inputs {
            let _ = writeln!(
                out,
                "  #{}: {}{} ({:?}, {:?}, {}x{})",
                inp.sig_id,
                inp.semantic_name,
                inp.semantic_index,
                inp.comp_type,
                inp.semantic_kind,
                inp.rows,
                inp.cols
            );
        }
        let _ = writeln!(out, "Outputs ({}):", prog.outputs.len());
        for o in &prog.outputs {
            let _ = writeln!(
                out,
                "  #{}: {}{} ({:?}, {:?}, {}x{})",
                o.sig_id,
                o.semantic_name,
                o.semantic_index,
                o.comp_type,
                o.semantic_kind,
                o.rows,
                o.cols
            );
        }
        let _ = writeln!(
            out,
            "Resources: {} CBV, {} SRV, {} UAV, {} Sampler",
            prog.cbvs.len(),
            prog.srvs.len(),
            prog.uavs.len(),
            prog.samplers.len()
        );
    }
    out
}

fn run() -> Result<(), String> {
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut inspect = false;
    let mut as_json = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            "--inspect" => inspect = true,
            "--json" => as_json = true,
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
            return Err("missing input DXIL file path".into());
        }
    };

    let bytes = fs::read(&input_path)
        .map_err(|e| format!("failed to read '{input_path}': {e}"))?;
    let container = DxilContainer::parse(&bytes).map_err(|e| e.to_string())?;
    let module = LlvmModule::parse(container.bitcode()).map_err(|e| e.to_string())?;
    let prog = DxilProgram::from_module(&container, &module).map_err(|e| e.to_string())?;

    let rendered = if inspect {
        format_inspect(&prog, as_json)
    } else {
        let plan = infer_root_plan(&prog);
        let tr = translate_dxil_to_msl(&bytes, &plan).map_err(|e| e.to_string())?;
        if as_json {
            use core::fmt::Write as _;
            let mut j = String::new();
            let _ = writeln!(j, "{{");
            let _ = writeln!(j, "  \"stage\": {},", json_escape(&format!("{:?}", tr.stage)));
            let _ = writeln!(j, "  \"entry_point\": {},", json_escape(&tr.entry_point));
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
