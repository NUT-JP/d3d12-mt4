//! Batch real-shader corpus validator for `mt4-dxbc` and `mt4-dxil`.
//!
//! Scans external PE binaries (in memory) and/or directories of `.dxbc`, `.dxil`, `.cso`
//! files without copying third-party shaders into the repository, then validates:
//! 1. Reflection (`reflect_dxbc` / `reflect_dxil`)
//! 2. WGSL emission + full `naga` parse & validation (`ValidationFlags::all()`, `Capabilities::all()`)
//! 3. Standalone MSL 3.1 emission + optional `xcrun metal -std=metal3.1 -Werror` compile
//! 4. `mt4-bindless` MSL 4 emission + optional `xcrun metal -std=metal4.0 -Werror` compile

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use mt4_dxbc::{
    infer_root_binding_plan as infer_dxbc_plan, reflect_dxbc, translate_dxbc_standalone,
    translate_dxbc_to_msl, translate_dxbc_to_wgsl, DxbcContainer, ShaderStage, Sm5Program,
};
use mt4_dxil::dxil::{DxilContainer, DxilProgram};
use mt4_dxil::ir::LlvmModule;
use mt4_dxil::{
    infer_root_binding_plan as infer_dxil_plan, reflect_dxil, translate_dxil_standalone,
    translate_dxil_to_msl, translate_dxil_to_wgsl,
};

struct ShaderEntry {
    label: String,
    is_dxil: bool,
    bytes: Vec<u8>,
}

#[derive(Default)]
struct Counter {
    total_containers: usize,
    non_shader_containers: usize,
    non_vpc_stage: usize,
    vpc_total: usize,
    wgsl_emit_ok: usize,
    wgsl_naga_ok: usize,
    wgsl_subgroups_ext: usize,
    wgsl_emit_fail: usize,
    wgsl_naga_fail: usize,
    msl_standalone_emit_ok: usize,
    msl_standalone_emit_fail: usize,
    msl_standalone_compile_ok: usize,
    msl_standalone_compile_fail: usize,
    msl_bindless_emit_ok: usize,
    msl_bindless_emit_fail: usize,
    msl_bindless_compile_ok: usize,
    msl_bindless_compile_fail: usize,
}

fn is_dxil_blob(bytes: &[u8]) -> bool {
    if bytes.starts_with(b"BC\xc0\xde") {
        return true;
    }
    if bytes.len() < 32 || &bytes[0..4] != b"DXBC" {
        return false;
    }
    let chunk_count = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
    for i in 0..chunk_count.min(64) {
        let off_pos = 32 + i * 4;
        let Some(slice) = bytes.get(off_pos..off_pos + 4) else {
            break;
        };
        let chunk_off = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as usize;
        if let Some(fcc) = bytes.get(chunk_off..chunk_off + 4) {
            if fcc == b"DXIL" || fcc == b"ILDB" {
                return true;
            }
        }
    }
    false
}

fn scan_pe_bytes(source_name: &str, data: &[u8], out: &mut Vec<ShaderEntry>) {
    let mut seen = std::collections::HashSet::new();
    let mut pos = 0usize;
    let mut idx = 0usize;
    while pos + 32 <= data.len() {
        let Some(rel) = data[pos..].windows(4).position(|w| w == b"DXBC") else {
            break;
        };
        let start = pos + rel;
        if start + 32 <= data.len() {
            let ver = u32::from_le_bytes([
                data[start + 20],
                data[start + 21],
                data[start + 22],
                data[start + 23],
            ]);
            let total_size = u32::from_le_bytes([
                data[start + 24],
                data[start + 25],
                data[start + 26],
                data[start + 27],
            ]) as usize;
            let chunk_count = u32::from_le_bytes([
                data[start + 28],
                data[start + 29],
                data[start + 30],
                data[start + 31],
            ]) as usize;
            if ver == 1
                && (40..=2_000_000).contains(&total_size)
                && (1..=32).contains(&chunk_count)
                && start + total_size <= data.len()
            {
                let blob = &data[start..start + total_size];
                let mut valid = true;
                for ci in 0..chunk_count {
                    let op = 32 + ci * 4;
                    if op + 4 > blob.len() {
                        valid = false;
                        break;
                    }
                    let coff = u32::from_le_bytes([
                        blob[op],
                        blob[op + 1],
                        blob[op + 2],
                        blob[op + 3],
                    ]) as usize;
                    if coff + 8 > blob.len() {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    // Deduplicate by FNV-1a + length.
                    let mut h: u64 = 0xcbf29ce484222325;
                    for &b in blob {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                    if seen.insert((h, blob.len())) {
                        out.push(ShaderEntry {
                            label: format!("{source_name}#{idx}"),
                            is_dxil: is_dxil_blob(blob),
                            bytes: blob.to_vec(),
                        });
                        idx += 1;
                    }
                    pos = start + total_size;
                    continue;
                }
            }
        }
        pos = start + 4;
    }
}

fn scan_dir(dir: &Path, out: &mut Vec<ShaderEntry>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            scan_dir(&path, out);
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(ext.as_str(), "dxbc" | "dxil" | "cso" | "bin") {
            continue;
        }
        if let Ok(bytes) = fs::read(&path) {
            if bytes.starts_with(b"DXBC") || bytes.starts_with(b"BC\xc0\xde") {
                out.push(ShaderEntry {
                    label: path.file_name().unwrap_or_default().to_string_lossy().into(),
                    is_dxil: is_dxil_blob(&bytes),
                    bytes,
                });
            }
        }
    }
}

fn short_err(s: &str) -> String {
    let first = s.lines().next().unwrap_or("").trim();
    if first.len() > 96 {
        first[..96].to_string()
    } else {
        first.to_string()
    }
}

fn bump(map: &mut BTreeMap<String, usize>, key: String) {
    *map.entry(key).or_insert(0) += 1;
}

fn validate_wgsl(src: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(src).map_err(|e| {
        let msg = e.emit_to_string(src);
        let err_line = msg
            .lines()
            .find(|l| l.contains("error:"))
            .unwrap_or_else(|| msg.lines().next().unwrap_or("naga parse error"));
        format!("naga-parse: {}", short_err(err_line))
    })?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator.validate(&module).map_err(|e| {
        let msg = e.emit_to_string(src);
        let err_line = msg
            .lines()
            .find(|l| l.contains("error:") || l.contains("Entry point") || l.contains("Expression"))
            .unwrap_or_else(|| msg.lines().next().unwrap_or("naga validation error"));
        format!("naga-valid: {}", short_err(err_line))
    })?;
    Ok(())
}

fn compile_metal_jobs(
    jobs: &[(String, String)],
    std_flag: &str,
    tmp_dir: &Path,
    tag: &str,
    err_map: &mut BTreeMap<String, usize>,
) -> (usize, usize) {
    if jobs.is_empty() {
        return (0, 0);
    }
    let dir = tmp_dir.join(tag);
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);
    let chunk_size = jobs.len().div_ceil(threads);
    let mut ok = 0usize;
    let mut fail = 0usize;

    let results: Vec<(usize, usize, Vec<String>)> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (ci, chunk) in jobs.chunks(chunk_size).enumerate() {
            let dir_ref = &dir;
            handles.push(s.spawn(move || {
                let mut local_ok = 0usize;
                let mut local_fail = 0usize;
                let mut local_errs = Vec::new();
                for (ji, (label, src)) in chunk.iter().enumerate() {
                    let src_path = dir_ref.join(format!("c{ci}_{ji}.metal"));
                    let air_path = dir_ref.join(format!("c{ci}_{ji}.air"));
                    if fs::write(&src_path, src.as_bytes()).is_err() {
                        local_fail += 1;
                        local_errs.push(format!("{label}: write failed"));
                        continue;
                    }
                    let out = Command::new("xcrun")
                        .args([
                            "-sdk",
                            "macosx",
                            "metal",
                            std_flag,
                            "-Wall",
                            "-Wextra",
                            "-Wno-unused-function",
                            "-Wno-unused-parameter",
                            "-Wno-unused-variable",
                            "-Wno-unused-but-set-variable",
                            "-Wno-sometimes-uninitialized",
                            "-Werror",
                            "-c",
                        ])
                        .arg(&src_path)
                        .arg("-o")
                        .arg(&air_path)
                        .output();
                    let _ = fs::remove_file(&src_path);
                    let _ = fs::remove_file(&air_path);
                    match out {
                        Ok(o) if o.status.success() => local_ok += 1,
                        Ok(o) => {
                            local_fail += 1;
                            let stderr = String::from_utf8_lossy(&o.stderr);
                            let line = stderr
                                .lines()
                                .find(|l| l.contains("error:"))
                                .unwrap_or_else(|| stderr.lines().next().unwrap_or("metal error"));
                            let clean = line
                                .split("error:")
                                .nth(1)
                                .map(str::trim)
                                .unwrap_or(line);
                            local_errs.push(short_err(clean));
                        }
                        Err(e) => {
                            local_fail += 1;
                            local_errs.push(format!("xcrun spawn: {e}"));
                        }
                    }
                }
                (local_ok, local_fail, local_errs)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (lok, lfail, lerrs) in results {
        ok += lok;
        fail += lfail;
        for e in lerrs {
            bump(err_map, e);
        }
    }
    let _ = fs::remove_dir_all(&dir);
    (ok, fail)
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
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn pct(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64) * 100.0 / (den as f64)
    }
}

fn top_entries(map: &BTreeMap<String, usize>, limit: usize) -> Vec<(String, usize)> {
    let mut v: Vec<(String, usize)> = map.iter().map(|(k, c)| (k.clone(), *c)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v.truncate(limit);
    v
}

fn main() {
    let mut pe_exes: Vec<PathBuf> = Vec::new();
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut verify_metal = false;
    let mut verbose_naga = false;
    let mut json_out: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--pe-exe" => {
                if let Some(p) = args.next() {
                    pe_exes.push(PathBuf::from(p));
                }
            }
            "--dir" => {
                if let Some(p) = args.next() {
                    dirs.push(PathBuf::from(p));
                }
            }
            "--verify-metal" => verify_metal = true,
            "--verbose-naga" => verbose_naga = true,
            "--json-out" => {
                if let Some(p) = args.next() {
                    json_out = Some(PathBuf::from(p));
                }
            }
            "-h" | "--help" => {
                eprintln!(
                    "usage: corpus_validate [--pe-exe PATH]... [--dir DIR]... [--verify-metal] [--json-out PATH]"
                );
                return;
            }
            other => {
                eprintln!("unknown arg: {other}");
                std::process::exit(2);
            }
        }
    }

    let mut entries = Vec::new();
    for exe in &pe_exes {
        match fs::read(exe) {
            Ok(data) => {
                let name = exe.file_name().unwrap_or_default().to_string_lossy();
                scan_pe_bytes(&name, &data, &mut entries);
            }
            Err(e) => eprintln!("warn: cannot read {}: {e}", exe.display()),
        }
    }
    for dir in &dirs {
        scan_dir(dir, &mut entries);
    }

    let mut dxbc_c = Counter::default();
    let mut dxil_c = Counter::default();
    let mut wgsl_errs: BTreeMap<String, usize> = BTreeMap::new();
    let mut msl_std_errs: BTreeMap<String, usize> = BTreeMap::new();
    let mut msl_mt4_errs: BTreeMap<String, usize> = BTreeMap::new();
    let mut metal_std_jobs: Vec<(String, String)> = Vec::new();
    let mut metal_mt4_jobs: Vec<(String, String)> = Vec::new();
    let mut dxbc_std_count = 0usize;
    let mut dxbc_mt4_count = 0usize;

    for e in &entries {
        let c = if e.is_dxil { &mut dxil_c } else { &mut dxbc_c };
        c.total_containers += 1;

        if e.is_dxil {
            let refl = match reflect_dxil(&e.bytes) {
                Ok(r) => r,
                Err(err) => {
                    let s = err.to_string();
                    if s.contains("unsupported DXIL shader stage") {
                        c.non_vpc_stage += 1;
                    } else {
                        c.non_shader_containers += 1;
                    }
                    continue;
                }
            };
            if !matches!(
                refl.stage,
                ShaderStage::Vertex | ShaderStage::Pixel | ShaderStage::Compute
            ) {
                c.non_vpc_stage += 1;
                continue;
            }
            c.vpc_total += 1;

            match translate_dxil_to_wgsl(&e.bytes) {
                Ok(w) => {
                    c.wgsl_emit_ok += 1;
            match validate_wgsl(&w.wgsl_source) {
                Ok(()) => c.wgsl_naga_ok += 1,
                Err(err) if w.wgsl_source.contains("enable subgroups;") && err.contains("subgroups") => {
                    c.wgsl_subgroups_ext += 1;
                }
                Err(err) => {
                    c.wgsl_naga_fail += 1;
                    if verbose_naga {
                        eprintln!("[DXIL naga] {} -> {err}", e.label);
                        if let Err(full) = naga::front::wgsl::parse_str(&w.wgsl_source) {
                            eprintln!("{}", full.emit_to_string(&w.wgsl_source));
                        } else if let Ok(m) = naga::front::wgsl::parse_str(&w.wgsl_source) {
                            if let Err(ve) = naga::valid::Validator::new(
                                naga::valid::ValidationFlags::all(),
                                naga::valid::Capabilities::all(),
                            ).validate(&m) {
                                eprintln!("{}", ve.emit_to_string(&w.wgsl_source));
                            }
                        }
                    }
                    bump(&mut wgsl_errs, format!("DXIL:{err}"));
                }
            }
                }
                Err(err) => {
                    c.wgsl_emit_fail += 1;
                    bump(&mut wgsl_errs, format!("DXIL:emit: {}", short_err(&err.to_string())));
                }
            }

            match translate_dxil_standalone(&e.bytes) {
                Ok(m) => {
                    c.msl_standalone_emit_ok += 1;
                    if verify_metal {
                        metal_std_jobs.push((format!("DXIL:{}", e.label), m.translation.msl_source));
                    }
                }
                Err(err) => {
                    c.msl_standalone_emit_fail += 1;
                    bump(&mut msl_std_errs, format!("DXIL: {}", short_err(&err.to_string())));
                }
            }

            let mt4_res = (|| {
                let container = DxilContainer::parse(&e.bytes)?;
                let module = LlvmModule::parse(container.bitcode())?;
                let prog = DxilProgram::from_module(&container, &module)?;
                let plan = infer_dxil_plan(&prog);
                translate_dxil_to_msl(&e.bytes, &plan)
            })();
            match mt4_res {
                Ok(m) => {
                    c.msl_bindless_emit_ok += 1;
                    if verify_metal {
                        metal_mt4_jobs.push((format!("DXIL:{}", e.label), m.msl_source));
                    }
                }
                Err(err) => {
                    c.msl_bindless_emit_fail += 1;
                    bump(&mut msl_mt4_errs, format!("DXIL: {}", short_err(&err.to_string())));
                }
            }
        } else {
            let refl = match reflect_dxbc(&e.bytes) {
                Ok(r) => r,
                Err(err) => {
                    let s = err.to_string();
                    if s.contains("unsupported DXBC shader stage") {
                        c.non_vpc_stage += 1;
                    } else {
                        c.non_shader_containers += 1;
                    }
                    continue;
                }
            };
            if !matches!(
                refl.stage,
                ShaderStage::Vertex | ShaderStage::Pixel | ShaderStage::Compute
            ) {
                c.non_vpc_stage += 1;
                continue;
            }
            c.vpc_total += 1;

            match translate_dxbc_to_wgsl(&e.bytes) {
                Ok(w) => {
                    c.wgsl_emit_ok += 1;
                    match validate_wgsl(&w.wgsl_source) {
                        Ok(()) => c.wgsl_naga_ok += 1,
                        Err(err) => {
                            c.wgsl_naga_fail += 1;
                            if verbose_naga {
                                eprintln!("[DXBC naga] {} -> {err}", e.label);
                                if let Err(full) = naga::front::wgsl::parse_str(&w.wgsl_source) {
                                    eprintln!("{}", full.emit_to_string(&w.wgsl_source));
                                } else if let Ok(m) = naga::front::wgsl::parse_str(&w.wgsl_source) {
                                    if let Err(ve) = naga::valid::Validator::new(
                                        naga::valid::ValidationFlags::all(),
                                        naga::valid::Capabilities::all(),
                                    ).validate(&m) {
                                        eprintln!("{}", ve.emit_to_string(&w.wgsl_source));
                                    }
                                }
                            }
                            bump(&mut wgsl_errs, format!("DXBC:{err}"));
                        }
                    }
                }
                Err(err) => {
                    c.wgsl_emit_fail += 1;
                    bump(&mut wgsl_errs, format!("DXBC:emit: {}", short_err(&err.to_string())));
                }
            }

            match translate_dxbc_standalone(&e.bytes) {
                Ok(m) => {
                    c.msl_standalone_emit_ok += 1;
                    if verify_metal {
                        dxbc_std_count += 1;
                        metal_std_jobs.push((format!("DXBC:{}", e.label), m.translation.msl_source));
                    }
                }
                Err(err) => {
                    c.msl_standalone_emit_fail += 1;
                    bump(&mut msl_std_errs, format!("DXBC: {}", short_err(&err.to_string())));
                }
            }

            let mt4_res = (|| {
                let container = DxbcContainer::parse(&e.bytes)?;
                let prog = Sm5Program::decode(container.shader_words())?;
                let plan = infer_dxbc_plan(&prog);
                translate_dxbc_to_msl(&e.bytes, &plan)
            })();
            match mt4_res {
                Ok(m) => {
                    c.msl_bindless_emit_ok += 1;
                    if verify_metal {
                        dxbc_mt4_count += 1;
                        metal_mt4_jobs.push((format!("DXBC:{}", e.label), m.msl_source));
                    }
                }
                Err(err) => {
                    c.msl_bindless_emit_fail += 1;
                    bump(&mut msl_mt4_errs, format!("DXBC: {}", short_err(&err.to_string())));
                }
            }
        }
    }

    let mut metal_std_compile_errs: BTreeMap<String, usize> = BTreeMap::new();
    let mut metal_mt4_compile_errs: BTreeMap<String, usize> = BTreeMap::new();
    if verify_metal {
        let tmp = env::temp_dir().join(format!("mt4_corpus_{}", std::process::id()));
        // Order: DXBC jobs first, then DXIL jobs so we can split counts cleanly.
        let mut std_dxbc = Vec::new();
        let mut std_dxil = Vec::new();
        for job in metal_std_jobs {
            if job.0.starts_with("DXBC:") {
                std_dxbc.push(job);
            } else {
                std_dxil.push(job);
            }
        }
        let mut mt4_dxbc = Vec::new();
        let mut mt4_dxil = Vec::new();
        for job in metal_mt4_jobs {
            if job.0.starts_with("DXBC:") {
                mt4_dxbc.push(job);
            } else {
                mt4_dxil.push(job);
            }
        }
        let _ = (dxbc_std_count, dxbc_mt4_count);

        let (ok, fl) = compile_metal_jobs(
            &std_dxbc,
            "-std=metal3.1",
            &tmp,
            "std_dxbc",
            &mut metal_std_compile_errs,
        );
        dxbc_c.msl_standalone_compile_ok = ok;
        dxbc_c.msl_standalone_compile_fail = fl;

        let (ok, fl) = compile_metal_jobs(
            &std_dxil,
            "-std=metal3.1",
            &tmp,
            "std_dxil",
            &mut metal_std_compile_errs,
        );
        dxil_c.msl_standalone_compile_ok = ok;
        dxil_c.msl_standalone_compile_fail = fl;

        let (ok, fl) = compile_metal_jobs(
            &mt4_dxbc,
            "-std=metal4.0",
            &tmp,
            "mt4_dxbc",
            &mut metal_mt4_compile_errs,
        );
        dxbc_c.msl_bindless_compile_ok = ok;
        dxbc_c.msl_bindless_compile_fail = fl;

        let (ok, fl) = compile_metal_jobs(
            &mt4_dxil,
            "-std=metal4.0",
            &tmp,
            "mt4_dxil",
            &mut metal_mt4_compile_errs,
        );
        dxil_c.msl_bindless_compile_ok = ok;
        dxil_c.msl_bindless_compile_fail = fl;

        let _ = fs::remove_dir_all(&tmp);
    }

    println!(
        "| Format | VS/PS/CS shaders | WGSL (`naga` valid) | MSL 3.1 standalone emit | MSL 3.1 `xcrun metal` | MSL 4 bindless emit | MSL 4 `xcrun metal` |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for (name, c) in [("DXBC (SM4/5)", &dxbc_c), ("DXIL (SM6.0–6.6)", &dxil_c)] {
        let m3_col = if verify_metal {
            format!(
                "{}/{} ({:.1}%)",
                c.msl_standalone_compile_ok,
                c.vpc_total,
                pct(c.msl_standalone_compile_ok, c.vpc_total)
            )
        } else {
            "—".into()
        };
        let m4_col = if verify_metal {
            format!(
                "{}/{} ({:.1}%)",
                c.msl_bindless_compile_ok,
                c.vpc_total,
                pct(c.msl_bindless_compile_ok, c.vpc_total)
            )
        } else {
            "—".into()
        };
        println!(
            "| {name} | {} | {}/{} ({:.1}%) | {}/{} ({:.1}%) | {m3_col} | {}/{} ({:.1}%) | {m4_col} |",
            c.vpc_total,
            c.wgsl_naga_ok,
            c.vpc_total,
            pct(c.wgsl_naga_ok, c.vpc_total),
            c.msl_standalone_emit_ok,
            c.vpc_total,
            pct(c.msl_standalone_emit_ok, c.vpc_total),
            c.msl_bindless_emit_ok,
            c.vpc_total,
            pct(c.msl_bindless_emit_ok, c.vpc_total),
        );
    }

    let tot_vpc = dxbc_c.vpc_total + dxil_c.vpc_total;
    println!(
        "\nScanned {} unique containers ({} VS/PS/CS, {} non-VPC stages skipped, {} non-shader/meta skipped).",
        dxbc_c.total_containers + dxil_c.total_containers,
        tot_vpc,
        dxbc_c.non_vpc_stage + dxil_c.non_vpc_stage,
        dxbc_c.non_shader_containers + dxil_c.non_shader_containers,
    );
    println!(
        "WGSL emit ok: DXBC {}/{} (naga fail {}), DXIL {}/{} (naga fail {}, +{} W3C subgroups ext)",
        dxbc_c.wgsl_emit_ok,
        dxbc_c.vpc_total,
        dxbc_c.wgsl_naga_fail,
        dxil_c.wgsl_emit_ok,
        dxil_c.vpc_total,
        dxil_c.wgsl_naga_fail,
        dxil_c.wgsl_subgroups_ext,
    );

    let print_top = |title: &str, m: &BTreeMap<String, usize>| {
        if m.is_empty() {
            return;
        }
        println!("\nTop {title}:");
        for (k, v) in top_entries(m, 20) {
            println!("  {v:4}  {k}");
        }
    };
    print_top("WGSL emit/naga errors", &wgsl_errs);
    print_top("MSL 3.1 standalone emit errors", &msl_std_errs);
    print_top("MSL 4 bindless emit errors", &msl_mt4_errs);
    if verify_metal {
        print_top("MSL 3.1 xcrun metal compile errors", &metal_std_compile_errs);
        print_top("MSL 4 xcrun metal compile errors", &metal_mt4_compile_errs);
    }

    if let Some(out_path) = json_out {
        let json = format!(
            "{{\n\
              \"dxbc\": {{\"total_containers\":{},\"vpc_total\":{},\"wgsl_emit_ok\":{},\"wgsl_naga_ok\":{},\"wgsl_naga_fail\":{},\"msl_standalone_emit_ok\":{},\"msl_standalone_compile_ok\":{},\"msl_bindless_emit_ok\":{},\"msl_bindless_compile_ok\":{}}},\n\
              \"dxil\": {{\"total_containers\":{},\"vpc_total\":{},\"wgsl_emit_ok\":{},\"wgsl_naga_ok\":{},\"wgsl_naga_fail\":{},\"msl_standalone_emit_ok\":{},\"msl_standalone_compile_ok\":{},\"msl_bindless_emit_ok\":{},\"msl_bindless_compile_ok\":{}}},\n\
              \"verify_metal\": {},\n\
              \"top_wgsl_errors\": [{}],\n\
              \"top_metal_std_errors\": [{}],\n\
              \"top_metal_mt4_errors\": [{}]\n\
            }}\n",
            dxbc_c.total_containers,
            dxbc_c.vpc_total,
            dxbc_c.wgsl_emit_ok,
            dxbc_c.wgsl_naga_ok,
            dxbc_c.wgsl_naga_fail,
            dxbc_c.msl_standalone_emit_ok,
            dxbc_c.msl_standalone_compile_ok,
            dxbc_c.msl_bindless_emit_ok,
            dxbc_c.msl_bindless_compile_ok,
            dxil_c.total_containers,
            dxil_c.vpc_total,
            dxil_c.wgsl_emit_ok,
            dxil_c.wgsl_naga_ok,
            dxil_c.wgsl_naga_fail,
            dxil_c.msl_standalone_emit_ok,
            dxil_c.msl_standalone_compile_ok,
            dxil_c.msl_bindless_emit_ok,
            dxil_c.msl_bindless_compile_ok,
            verify_metal,
            top_entries(&wgsl_errs, 15)
                .iter()
                .map(|(k, v)| format!("{{\"count\":{v},\"error\":{}}}", json_escape(k)))
                .collect::<Vec<_>>()
                .join(","),
            top_entries(&metal_std_compile_errs, 15)
                .iter()
                .map(|(k, v)| format!("{{\"count\":{v},\"error\":{}}}", json_escape(k)))
                .collect::<Vec<_>>()
                .join(","),
            top_entries(&metal_mt4_compile_errs, 15)
                .iter()
                .map(|(k, v)| format!("{{\"count\":{v},\"error\":{}}}", json_escape(k)))
                .collect::<Vec<_>>()
                .join(","),
        );
        fs::write(&out_path, json).expect("write json_out");
    }
}
