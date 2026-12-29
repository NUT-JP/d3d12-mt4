//! Clean-room built-in binary shader presets for the browser WASM playground.

const fn op(raw: u32, len: u32) -> u32 {
    (len << 24) | raw
}

const fn op0d(kind: u32, num_comps: u32, sel_mode: u32, sel: u32) -> u32 {
    (num_comps & 3) | ((sel_mode & 3) << 2) | ((sel & 0xFF) << 4) | ((kind & 0xFF) << 12)
}

const fn op1d(kind: u32, idx: u32, sel_mode: u32, sel: u32) -> [u32; 2] {
    let tok = 2 | ((sel_mode & 3) << 2) | ((sel & 0xFF) << 4) | ((kind & 0xFF) << 12) | (1 << 20);
    [tok, idx]
}

const fn op2d(kind: u32, i0: u32, i1: u32, sel_mode: u32, sel: u32) -> [u32; 3] {
    let tok = 2 | ((sel_mode & 3) << 2) | ((sel & 0xFF) << 4) | ((kind & 0xFF) << 12) | (2 << 20);
    [tok, i0, i1]
}

fn wrap_dxbc(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_size = 32 + chunks.len() * 4;
    let mut out = vec![0u8; header_size];
    out[0..4].copy_from_slice(b"DXBC");
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[28..32].copy_from_slice(&(chunks.len() as u32).to_le_bytes());

    let mut offsets = Vec::with_capacity(chunks.len());
    for (fourcc, data) in chunks {
        offsets.push(out.len() as u32);
        out.extend_from_slice(*fourcc);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    let total = out.len() as u32;
    out[24..28].copy_from_slice(&total.to_le_bytes());
    for (i, off) in offsets.iter().enumerate() {
        out[32 + i * 4..36 + i * 4].copy_from_slice(&off.to_le_bytes());
    }
    out
}

fn make_sig_chunk(elems: &[(&str, u32, u32, u32, u32, u8, u8)]) -> Vec<u8> {
    let mut chunk = Vec::new();
    chunk.extend_from_slice(&(elems.len() as u32).to_le_bytes());
    chunk.extend_from_slice(&8u32.to_le_bytes());
    let table_end = 8 + elems.len() * 24;
    chunk.resize(table_end, 0);
    for (i, &(name, sem_idx, sv, comp_ty, reg, mask, rw_mask)) in elems.iter().enumerate() {
        let name_off = chunk.len() as u32;
        chunk.extend_from_slice(name.as_bytes());
        chunk.push(0);
        let base = 8 + i * 24;
        chunk[base..base + 4].copy_from_slice(&name_off.to_le_bytes());
        chunk[base + 4..base + 8].copy_from_slice(&sem_idx.to_le_bytes());
        chunk[base + 8..base + 12].copy_from_slice(&sv.to_le_bytes());
        chunk[base + 12..base + 16].copy_from_slice(&comp_ty.to_le_bytes());
        chunk[base + 16..base + 20].copy_from_slice(&reg.to_le_bytes());
        let mask_word = (mask as u32) | ((rw_mask as u32) << 8);
        chunk[base + 20..base + 24].copy_from_slice(&mask_word.to_le_bytes());
    }
    chunk
}

fn build_sm5_cs_branching_atomics() -> Vec<u8> {
    let mut cs: Vec<u32> = vec![
        0x0005_0050, // cs_5_0
        0,
        op(155, 4), // dcl_thread_group 8, 1, 1
        8,
        1,
        1,
        op(104, 2), // dcl_temps 2
        2,
    ];
    // dcl_constantbuffer cb0[2]
    cs.push(op(89, 4));
    cs.extend_from_slice(&op2d(8, 0, 2, 0, 0));
    // dcl_uav_raw u0 (globally coherent)
    cs.push(op(157 | (1 << 16), 3));
    cs.extend_from_slice(&op1d(30, 0, 0, 0));
    // mov r0.x, vThreadID.x
    cs.push(op(54, 4));
    cs.extend_from_slice(&op1d(0, 0, 0, 1));
    cs.push(op0d(32, 2, 2, 0));
    // ult r0.y, r0.x, cb0[0].x
    cs.push(op(79, 8));
    cs.extend_from_slice(&op1d(0, 0, 0, 2));
    cs.extend_from_slice(&op1d(0, 0, 2, 0));
    cs.extend_from_slice(&op2d(8, 0, 0, 2, 0));
    // if_nz r0.y
    cs.push(op(31 | (1 << 18), 3));
    cs.extend_from_slice(&op1d(0, 0, 2, 1));
    //   iadd r1.x, r0.x, cb0[0].y
    cs.push(op(30, 8));
    cs.extend_from_slice(&op1d(0, 1, 0, 1));
    cs.extend_from_slice(&op1d(0, 0, 2, 0));
    cs.extend_from_slice(&op2d(8, 0, 0, 2, 1));
    //   atomic_iadd u0, l(0), r1.x
    cs.push(op(173, 7));
    cs.extend_from_slice(&op1d(30, 0, 0, 0));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(0);
    cs.extend_from_slice(&op1d(0, 1, 2, 0));
    //   ishl r1.y, r0.x, l(2)
    cs.push(op(41, 7));
    cs.extend_from_slice(&op1d(0, 1, 0, 2));
    cs.extend_from_slice(&op1d(0, 0, 2, 0));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(2);
    //   iadd r1.y, r1.y, l(4)
    cs.push(op(30, 7));
    cs.extend_from_slice(&op1d(0, 1, 0, 2));
    cs.extend_from_slice(&op1d(0, 1, 2, 1));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(4);
    //   store_raw u0.x, r1.y, r1.x
    cs.push(op(166, 7));
    cs.extend_from_slice(&op1d(30, 0, 0, 1));
    cs.extend_from_slice(&op1d(0, 1, 2, 1));
    cs.extend_from_slice(&op1d(0, 1, 2, 0));
    // else
    cs.push(op(18, 1));
    //   store_raw u0.x, l(0), l(0)
    cs.push(op(166, 7));
    cs.extend_from_slice(&op1d(30, 0, 0, 1));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(0);
    cs.push(op0d(4, 1, 0, 0));
    cs.push(0);
    // endif
    cs.push(op(21, 1));
    // ret
    cs.push(op(62, 1));
    cs[1] = cs.len() as u32;
    let shex: Vec<u8> = cs.iter().flat_map(|w| w.to_le_bytes()).collect();
    wrap_dxbc(&[(b"SHEX", &shex)])
}

fn build_sm5_vs_transform() -> Vec<u8> {
    let isgn = make_sig_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0xF, 0x0),
        ("COLOR", 0, 0, 3, 1, 0xF, 0x0),
    ]);
    let osgn = make_sig_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF, 0x0),
        ("COLOR", 0, 0, 3, 1, 0xF, 0x0),
    ]);
    let mut vs: Vec<u32> = vec![0x0001_0050, 0];
    // dcl_constantbuffer cb0[4] (4x4 transform matrix)
    vs.push(op(89, 4));
    vs.extend_from_slice(&op2d(8, 0, 4, 0, 0));
    // dcl_input v0.xyzw, v1.xyzw
    vs.push(op(95, 3));
    vs.extend_from_slice(&op1d(1, 0, 0, 0xF));
    vs.push(op(95, 3));
    vs.extend_from_slice(&op1d(1, 1, 0, 0xF));
    // dcl_output_siv o0.xyzw, position
    vs.push(op(103, 4));
    vs.extend_from_slice(&op1d(2, 0, 0, 0xF));
    vs.push(1);
    // dcl_output o1.xyzw
    vs.push(op(101, 3));
    vs.extend_from_slice(&op1d(2, 1, 0, 0xF));
    // dp4 o0.{x,y,z,w}, v0, cb0[{0,1,2,3}]
    for row in 0..4u32 {
        vs.push(op(17, 8));
        vs.extend_from_slice(&op1d(2, 0, 0, 1 << row));
        vs.extend_from_slice(&op1d(1, 0, 1, 0xE4));
        vs.extend_from_slice(&op2d(8, 0, row, 1, 0xE4));
    }
    // mov o1, v1
    vs.push(op(54, 5));
    vs.extend_from_slice(&op1d(2, 1, 0, 0xF));
    vs.extend_from_slice(&op1d(1, 1, 1, 0xE4));
    // ret
    vs.push(op(62, 1));
    vs[1] = vs.len() as u32;
    let shex: Vec<u8> = vs.iter().flat_map(|w| w.to_le_bytes()).collect();
    wrap_dxbc(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

fn build_sm5_ps_albedo_shadow() -> Vec<u8> {
    let isgn = make_sig_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF, 0x0),
        ("TEXCOORD", 0, 0, 3, 1, 0x3, 0x0),
    ]);
    let osgn = make_sig_chunk(&[("SV_Target", 0, 64, 3, 0, 0xF, 0x0)]);
    let mut ps: Vec<u32> = vec![0x0000_0050, 0, op(104, 2), 2];
    // dcl_constantbuffer cb0[1] (tint color)
    ps.push(op(89, 4));
    ps.extend_from_slice(&op2d(8, 0, 1, 0, 0));
    // dcl_resource_texture2d (float) t0 (albedo)
    ps.push(op(88 | (3 << 11), 4));
    ps.extend_from_slice(&op1d(7, 0, 0, 0));
    ps.push(0x5555);
    // dcl_resource_texture2d (float) t1 (shadow map)
    ps.push(op(88 | (3 << 11), 4));
    ps.extend_from_slice(&op1d(7, 1, 0, 0));
    ps.push(0x5555);
    // dcl_sampler s0 (linear)
    ps.push(op(90, 3));
    ps.extend_from_slice(&op1d(6, 0, 0, 0));
    // dcl_sampler s1 (comparison)
    ps.push(op(90 | (1 << 11), 3));
    ps.extend_from_slice(&op1d(6, 1, 0, 0));
    // dcl_input_ps linear v1.xy
    ps.push(op(98 | (2 << 11), 3));
    ps.extend_from_slice(&op1d(1, 1, 0, 0x3));
    // dcl_output o0.xyzw
    ps.push(op(101, 3));
    ps.extend_from_slice(&op1d(2, 0, 0, 0xF));
    // sample r0, v1, t0, s0
    ps.push(op(69, 9));
    ps.extend_from_slice(&op1d(0, 0, 0, 0xF));
    ps.extend_from_slice(&op1d(1, 1, 1, 0xE4));
    ps.extend_from_slice(&op1d(7, 0, 1, 0xE4));
    ps.extend_from_slice(&op1d(6, 0, 0, 0));
    // sample_c r1.x, v1, t1, s1, l(0.5)
    ps.push(op(70, 11));
    ps.extend_from_slice(&op1d(0, 1, 0, 0x1));
    ps.extend_from_slice(&op1d(1, 1, 1, 0xE4));
    ps.extend_from_slice(&op1d(7, 1, 1, 0xE4));
    ps.extend_from_slice(&op1d(6, 1, 0, 0));
    ps.push(op0d(4, 1, 0, 0));
    ps.push(0.5f32.to_bits());
    // mul r0, r0, cb0[0]
    ps.push(op(56, 8));
    ps.extend_from_slice(&op1d(0, 0, 0, 0xF));
    ps.extend_from_slice(&op1d(0, 0, 1, 0xE4));
    ps.extend_from_slice(&op2d(8, 0, 0, 1, 0xE4));
    // mul o0, r0, r1.xxxx
    ps.push(op(56, 7));
    ps.extend_from_slice(&op1d(2, 0, 0, 0xF));
    ps.extend_from_slice(&op1d(0, 0, 1, 0xE4));
    ps.extend_from_slice(&op1d(0, 1, 2, 0));
    // ret
    ps.push(op(62, 1));
    ps[1] = ps.len() as u32;
    let shex: Vec<u8> = ps.iter().flat_map(|w| w.to_le_bytes()).collect();
    wrap_dxbc(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

/// Returns `(label, bytes)` for a built-in shader preset (`0..=3`).
pub fn preset_bytes(preset_id: u32) -> Option<(&'static str, Vec<u8>)> {
    match preset_id {
        0 => Some((
            "SM6.0 DXIL Compute — UAV Dispatch",
            include_bytes!("../../mt4-shader/tests/fixtures/cs_u0.dxil").to_vec(),
        )),
        1 => Some((
            "SM5.0 DXBC Compute — Branching & UAV Atomics",
            build_sm5_cs_branching_atomics(),
        )),
        2 => Some((
            "SM5.0 DXBC Vertex — 3D Transform & Color",
            build_sm5_vs_transform(),
        )),
        3 => Some((
            "SM5.0 DXBC Pixel — Albedo Sample & PCF Shadow",
            build_sm5_ps_albedo_shadow(),
        )),
        _ => None,
    }
}
