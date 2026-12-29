#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{self, Write};
use std::process;

use mt4_dxbc::{
    translate_dxbc_to_msl, DescRangeBinding, DescType, DxbcContainer, RootBindingPlan,
    RootParamBinding, Sm5Program,
};

fn usage() {
    eprintln!(
        "dxbc2msl - clean-room DXBC (SM4.0/5.0/5.1) to Metal Shading Language 4 translator\n\
         \n\
         USAGE:\n\
           dxbc2msl <input.dxbc> [OPTIONS]\n\
         \n\
         OPTIONS:\n\
           --inspect          Print container signatures, resource bindings, and SM5 stats\n\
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

fn push_binding(
    bounded: &mut Vec<DescRangeBinding>,
    unbounded: &mut Vec<DescRangeBinding>,
    off: &mut u32,
    kind: DescType,
    lower: u32,
    upper: u32,
    space: u32,
) {
    if upper == u32::MAX {
        unbounded.push(DescRangeBinding {
            kind,
            num_descriptors: u32::MAX,
            base_register: lower,
            register_space: space,
            offset_in_descriptors: 0,
        });
    } else {
        let count = upper.saturating_sub(lower).saturating_add(1);
        bounded.push(DescRangeBinding {
            kind,
            num_descriptors: count,
            base_register: lower,
            register_space: space,
            offset_in_descriptors: *off,
        });
        *off = off.saturating_add(count);
    }
}

fn infer_root_plan(prog: &Sm5Program) -> RootBindingPlan {
    let mut cbv_srv_uav_ranges = Vec::new();
    let mut unbounded_tables = Vec::new();
    let mut off = 0u32;

    for cb in &prog.cbuffers {
        push_binding(
            &mut cbv_srv_uav_ranges,
            &mut unbounded_tables,
            &mut off,
            DescType::Cbv,
            cb.lower_bound,
            cb.upper_bound,
            cb.space,
        );
    }
    for srv in &prog.srvs {
        push_binding(
            &mut cbv_srv_uav_ranges,
            &mut unbounded_tables,
            &mut off,
            DescType::Srv,
            srv.lower_bound,
            srv.upper_bound,
            srv.space,
        );
    }
    for uav in &prog.uavs {
        push_binding(
            &mut cbv_srv_uav_ranges,
            &mut unbounded_tables,
            &mut off,
            DescType::Uav,
            uav.lower_bound,
            uav.upper_bound,
            uav.space,
        );
    }

    let mut sampler_ranges = Vec::new();
    let mut soff = 0u32;
    for s in &prog.samplers {
        push_binding(
            &mut sampler_ranges,
            &mut unbounded_tables,
            &mut soff,
            DescType::Sampler,
            s.lower_bound,
            s.upper_bound,
            s.space,
        );
    }

    let mut params = Vec::new();
    if !cbv_srv_uav_ranges.is_empty() {
        params.push(RootParamBinding::DescriptorTable {
            ranges: cbv_srv_uav_ranges,
            visibility: 0,
        });
    }
    if !sampler_ranges.is_empty() {
        params.push(RootParamBinding::DescriptorTable {
            ranges: sampler_ranges,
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
            return Err("missing input DXBC file path".into());
        }
    };

    let bytes = fs::read(&input_path)
        .map_err(|e| format!("failed to read '{input_path}': {e}"))?;
    let container = DxbcContainer::parse(&bytes).map_err(|e| e.to_string())?;
    let prog = Sm5Program::decode(container.shader_words()).map_err(|e| e.to_string())?;

    let rendered = if inspect {
        format_inspect(&container, &prog, as_json)
    } else {
        let plan = infer_root_plan(&prog);
        let tr = translate_dxbc_to_msl(&bytes, &plan).map_err(|e| e.to_string())?;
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
