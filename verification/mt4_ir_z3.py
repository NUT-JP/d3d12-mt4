#!/usr/bin/env python3
"""Formal Z3 SMT verifier for `mt4-ir` TBDR StoreAction, barrier, and copy-hazard invariants.

Every model function mirrors the exact Rust logic in:
  - crates/mt4-ir/src/pass.rs
  - crates/mt4-ir/src/barrier.rs

Before running Z3, this script parses `crates/mt4-ir/src/barrier.rs` and asserts that every
mirrored `D3D12_*` constant matches Rust byte-for-byte so model drift fails immediately.

Run:
  python3 verification/mt4_ir_z3.py
"""

from __future__ import annotations

import pathlib
import re
import sys
import z3

U32_MAX = (1 << 32) - 1
U64_MAX = (1 << 64) - 1

# Mt4Stages bitflags (crates/mt4-ir/src/barrier.rs)
STAGE_NONE = 0
STAGE_VERTEX = 1 << 0
STAGE_FRAGMENT = 1 << 1
STAGE_TILE = 1 << 2
STAGE_OBJECT = 1 << 3
STAGE_MESH = 1 << 4
STAGE_DISPATCH = 1 << 27
STAGE_BLIT = 1 << 28
STAGE_ACCEL = 1 << 29
STAGE_ALL_RENDER = STAGE_VERTEX | STAGE_FRAGMENT | STAGE_TILE | STAGE_OBJECT | STAGE_MESH
STAGE_ALL_COMPUTE = STAGE_DISPATCH | STAGE_BLIT | STAGE_ACCEL

# Legacy D3D12_RESOURCE_STATES
S_VTX_CB = 0x1
S_IDX = 0x2
S_RT = 0x4
S_UAV = 0x8
S_DS_WRITE = 0x10
S_DS_READ = 0x20
S_NON_PS_SRV = 0x40
S_PS_SRV = 0x80
S_SO = 0x100
S_INDIRECT = 0x200
S_COPY_DEST = 0x400
S_COPY_SRC = 0x800
S_RESOLVE_DEST = 0x1000
S_RESOLVE_SRC = 0x2000
S_RT_AS = 0x40_0000
S_VRS = 0x100_0000

LEGACY_WRITE_STATES = S_RT | S_UAV | S_DS_WRITE | S_SO | S_COPY_DEST | S_RESOLVE_DEST | S_RT_AS

# D3D12_BARRIER_SYNC
SYNC_NONE = 0x0
SYNC_ALL = 0x1
SYNC_DRAW = 0x2
SYNC_INDEX = 0x4
SYNC_VS = 0x8
SYNC_PS = 0x10
SYNC_DS = 0x20
SYNC_RT = 0x40
SYNC_CS = 0x80
SYNC_RT_RAY = 0x100
SYNC_COPY = 0x200
SYNC_RESOLVE = 0x400
SYNC_INDIRECT = 0x800
SYNC_ALL_SHADING = 0x1000
SYNC_NON_PS = 0x2000
SYNC_EMIT_AS = 0x4000
SYNC_CLEAR_UAV = 0x8000
SYNC_BUILD_AS = 0x80_0000
SYNC_COPY_AS = 0x100_0000
SYNC_SPLIT = 0x8000_0000

# D3D12_BARRIER_ACCESS
ACC_COMMON = 0x0
ACC_VB = 0x1
ACC_CB = 0x2
ACC_IB = 0x4
ACC_RT = 0x8
ACC_UAV = 0x10
ACC_DS_WRITE = 0x20
ACC_DS_READ = 0x40
ACC_SRV = 0x80
ACC_SO = 0x100
ACC_INDIRECT = 0x200
ACC_COPY_DEST = 0x400
ACC_COPY_SRC = 0x800
ACC_RESOLVE_DEST = 0x1000
ACC_RESOLVE_SRC = 0x2000
ACC_RT_AS_READ = 0x4000
ACC_RT_AS_WRITE = 0x8000
ACC_VRS = 0x1_0000
ACC_NO_ACCESS = 0x8000_0000

# D3D12_BARRIER_LAYOUT (exact values from crates/mt4-ir/src/barrier.rs)
LAY_UNDEFINED = 0xFFFF_FFFF
LAY_COMMON = 0x0
LAY_GENERIC_READ = 0x1
LAY_RT = 0x2
LAY_UAV = 0x3
LAY_DS_WRITE = 0x4
LAY_DS_READ = 0x5
LAY_SRV = 0x6
LAY_COPY_SRC = 0x7
LAY_COPY_DEST = 0x8
LAY_RESOLVE_SRC = 0x9
LAY_RESOLVE_DEST = 0xA
LAY_VRS = 0xB

RUST_CONST_MAP = {
    "D3D12_STATE_VERTEX_AND_CONSTANT_BUFFER": S_VTX_CB,
    "D3D12_STATE_INDEX_BUFFER": S_IDX,
    "D3D12_STATE_RENDER_TARGET": S_RT,
    "D3D12_STATE_UNORDERED_ACCESS": S_UAV,
    "D3D12_STATE_DEPTH_WRITE": S_DS_WRITE,
    "D3D12_STATE_DEPTH_READ": S_DS_READ,
    "D3D12_STATE_NON_PIXEL_SHADER_RESOURCE": S_NON_PS_SRV,
    "D3D12_STATE_PIXEL_SHADER_RESOURCE": S_PS_SRV,
    "D3D12_STATE_STREAM_OUT": S_SO,
    "D3D12_STATE_INDIRECT_ARGUMENT": S_INDIRECT,
    "D3D12_STATE_COPY_DEST": S_COPY_DEST,
    "D3D12_STATE_COPY_SOURCE": S_COPY_SRC,
    "D3D12_STATE_RESOLVE_DEST": S_RESOLVE_DEST,
    "D3D12_STATE_RESOLVE_SOURCE": S_RESOLVE_SRC,
    "D3D12_STATE_RAYTRACING_AS": S_RT_AS,
    "D3D12_STATE_SHADING_RATE_SOURCE": S_VRS,
    "D3D12_BARRIER_SYNC_NONE": SYNC_NONE,
    "D3D12_BARRIER_SYNC_ALL": SYNC_ALL,
    "D3D12_BARRIER_SYNC_DRAW": SYNC_DRAW,
    "D3D12_BARRIER_SYNC_INDEX_INPUT": SYNC_INDEX,
    "D3D12_BARRIER_SYNC_VERTEX_SHADING": SYNC_VS,
    "D3D12_BARRIER_SYNC_PIXEL_SHADING": SYNC_PS,
    "D3D12_BARRIER_SYNC_DEPTH_STENCIL": SYNC_DS,
    "D3D12_BARRIER_SYNC_RENDER_TARGET": SYNC_RT,
    "D3D12_BARRIER_SYNC_COMPUTE_SHADING": SYNC_CS,
    "D3D12_BARRIER_SYNC_RAYTRACING": SYNC_RT_RAY,
    "D3D12_BARRIER_SYNC_COPY": SYNC_COPY,
    "D3D12_BARRIER_SYNC_RESOLVE": SYNC_RESOLVE,
    "D3D12_BARRIER_SYNC_EXECUTE_INDIRECT": SYNC_INDIRECT,
    "D3D12_BARRIER_SYNC_ALL_SHADING": SYNC_ALL_SHADING,
    "D3D12_BARRIER_SYNC_NON_PIXEL_SHADING": SYNC_NON_PS,
    "D3D12_BARRIER_SYNC_EMIT_RT_AS_POSTBUILD_INFO": SYNC_EMIT_AS,
    "D3D12_BARRIER_SYNC_CLEAR_UAV": SYNC_CLEAR_UAV,
    "D3D12_BARRIER_SYNC_BUILD_AS": SYNC_BUILD_AS,
    "D3D12_BARRIER_SYNC_COPY_AS": SYNC_COPY_AS,
    "D3D12_BARRIER_SYNC_SPLIT": SYNC_SPLIT,
    "D3D12_BARRIER_ACCESS_COMMON": ACC_COMMON,
    "D3D12_BARRIER_ACCESS_VERTEX_BUFFER": ACC_VB,
    "D3D12_BARRIER_ACCESS_CONSTANT_BUFFER": ACC_CB,
    "D3D12_BARRIER_ACCESS_INDEX_BUFFER": ACC_IB,
    "D3D12_BARRIER_ACCESS_RENDER_TARGET": ACC_RT,
    "D3D12_BARRIER_ACCESS_UNORDERED_ACCESS": ACC_UAV,
    "D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE": ACC_DS_WRITE,
    "D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ": ACC_DS_READ,
    "D3D12_BARRIER_ACCESS_SHADER_RESOURCE": ACC_SRV,
    "D3D12_BARRIER_ACCESS_STREAM_OUTPUT": ACC_SO,
    "D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT": ACC_INDIRECT,
    "D3D12_BARRIER_ACCESS_COPY_DEST": ACC_COPY_DEST,
    "D3D12_BARRIER_ACCESS_COPY_SOURCE": ACC_COPY_SRC,
    "D3D12_BARRIER_ACCESS_RESOLVE_DEST": ACC_RESOLVE_DEST,
    "D3D12_BARRIER_ACCESS_RESOLVE_SOURCE": ACC_RESOLVE_SRC,
    "D3D12_BARRIER_ACCESS_RT_AS_READ": ACC_RT_AS_READ,
    "D3D12_BARRIER_ACCESS_RT_AS_WRITE": ACC_RT_AS_WRITE,
    "D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE": ACC_VRS,
    "D3D12_BARRIER_ACCESS_NO_ACCESS": ACC_NO_ACCESS,
    "D3D12_BARRIER_LAYOUT_UNDEFINED": LAY_UNDEFINED,
    "D3D12_BARRIER_LAYOUT_COMMON": LAY_COMMON,
    "D3D12_BARRIER_LAYOUT_GENERIC_READ": LAY_GENERIC_READ,
    "D3D12_BARRIER_LAYOUT_RENDER_TARGET": LAY_RT,
    "D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS": LAY_UAV,
    "D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE": LAY_DS_WRITE,
    "D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ": LAY_DS_READ,
    "D3D12_BARRIER_LAYOUT_SHADER_RESOURCE": LAY_SRV,
    "D3D12_BARRIER_LAYOUT_COPY_SOURCE": LAY_COPY_SRC,
    "D3D12_BARRIER_LAYOUT_COPY_DEST": LAY_COPY_DEST,
    "D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE": LAY_RESOLVE_SRC,
    "D3D12_BARRIER_LAYOUT_RESOLVE_DEST": LAY_RESOLVE_DEST,
    "D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE": LAY_VRS,
}


def verify_rust_constants_parity() -> bool:
    barrier_rs = pathlib.Path(__file__).resolve().parent.parent / "crates/mt4-ir/src/barrier.rs"
    text = barrier_rs.read_text(encoding="utf-8")
    parsed: dict[str, int] = {}
    for m in re.finditer(r"pub const (D3D12_[A-Z0-9_]+)\s*:\s*u32\s*=\s*(0x[0-9a-fA-F_]+|\d+)\s*;", text):
        parsed[m.group(1)] = int(m.group(2).replace("_", ""), 0)
    ok = True
    for name, expected in RUST_CONST_MAP.items():
        if name not in parsed:
            print(f"  [DRIFT] missing constant {name} in barrier.rs")
            ok = False
        elif parsed[name] != expected:
            print(f"  [DRIFT] {name}: barrier.rs={hex(parsed[name])} != z3={hex(expected)}")
            ok = False
    if ok:
        print(f"  [SYNCED] {len(RUST_CONST_MAP)} D3D12 constants match crates/mt4-ir/src/barrier.rs")
    return ok


def bv32(v: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(v, 32)


def bv64(v: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(v, 64)


def bv128(v: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(v, 128)


def zext64(x: z3.BitVecRef) -> z3.BitVecRef:
    return z3.ZeroExt(32, x)


def zext128(x: z3.BitVecRef) -> z3.BitVecRef:
    return z3.ZeroExt(64, x)


# ---------------------------------------------------------------------------
# Exact Z3 translations of crates/mt4-ir/src/pass.rs slice / target / copy helpers
# ---------------------------------------------------------------------------

def slice_range_for_overlap(first_slice: z3.BitVecRef, slice_count: z3.BitVecRef):
    s = zext64(first_slice)
    c = zext64(slice_count)
    start = z3.If(first_slice == bv32(U32_MAX), bv64(0), s)
    end = z3.If(
        first_slice == bv32(U32_MAX),
        bv64(U64_MAX),
        z3.If(z3.Or(slice_count == bv32(U32_MAX), slice_count == bv32(0)), bv64(U64_MAX), s + c),
    )
    return start, end


def slice_range_for_overwrite(first_slice: z3.BitVecRef, slice_count: z3.BitVecRef):
    s = zext64(first_slice)
    c = zext64(slice_count)
    valid = z3.Or(first_slice == bv32(U32_MAX), slice_count != bv32(0))
    start = z3.If(first_slice == bv32(U32_MAX), bv64(0), s)
    end = z3.If(
        first_slice == bv32(U32_MAX),
        bv64(U64_MAX),
        z3.If(slice_count == bv32(U32_MAX), bv64(U64_MAX), s + c),
    )
    return valid, start, end


def slices_overlap(s1, c1, s2, c2):
    a_start, a_end = slice_range_for_overlap(s1, c1)
    b_start, b_end = slice_range_for_overlap(s2, c2)
    return z3.And(z3.ULT(a_start, b_end), z3.ULT(b_start, a_end))


def slices_cover(earlier_s, earlier_c, later_s, later_c):
    a_start, a_end = slice_range_for_overlap(earlier_s, earlier_c)
    valid, b_start, b_end = slice_range_for_overwrite(later_s, later_c)
    return z3.And(valid, z3.ULE(b_start, a_start), z3.UGE(b_end, a_end))


def plane_range_covers(plane_idx, first_plane, num_planes):
    return z3.And(
        z3.UGT(num_planes, bv32(0)),
        z3.UGE(plane_idx, first_plane),
        z3.Or(num_planes == bv32(U32_MAX), z3.ULT(zext64(plane_idx), zext64(first_plane) + zext64(num_planes))),
    )


def discard_covers(plane_idx, res_m, res_s, res_c, first_mip, num_mips, first_slice, num_slices, first_plane, num_planes):
    covers_all = first_mip == bv32(U32_MAX)
    covers_plane = z3.Or(covers_all, plane_range_covers(plane_idx, first_plane, num_planes))
    mip_end = zext64(first_mip) + zext64(num_mips)
    covers_mip = z3.Or(
        covers_all,
        z3.And(
            z3.UGT(num_mips, bv32(0)),
            z3.If(
                res_m == bv32(U32_MAX),
                z3.And(first_mip == bv32(0), num_mips == bv32(U32_MAX)),
                z3.And(
                    z3.UGE(res_m, first_mip),
                    z3.Or(num_mips == bv32(U32_MAX), z3.ULT(zext64(res_m), mip_end)),
                ),
            ),
        ),
    )
    covers_slice = z3.Or(covers_all, slices_cover(res_s, res_c, first_slice, num_slices))
    return z3.And(covers_plane, covers_mip, covers_slice)


def targets_overlap(is_res_a, ra, ma, sa, ca, va, is_res_b, rb, mb, sb, cb, vb):
    res_both = z3.And(
        ra == rb,
        z3.Or(ma == mb, ma == bv32(U32_MAX), mb == bv32(U32_MAX)),
        slices_overlap(sa, ca, sb, cb),
    )
    return z3.If(
        z3.And(is_res_a, is_res_b),
        res_both,
        z3.If(z3.Xor(is_res_a, is_res_b), z3.BoolVal(True), va == vb),
    )


def same_target(is_res_a, ra, ma, sa, ca, va, is_res_b, rb, mb, sb, cb, vb):
    res_both = z3.And(
        ra == rb,
        z3.Or(ma == mb, mb == bv32(U32_MAX)),
        slices_cover(sa, ca, sb, cb),
    )
    return z3.If(
        z3.And(is_res_a, is_res_b),
        res_both,
        z3.If(z3.Xor(is_res_a, is_res_b), z3.BoolVal(False), va == vb),
    )


# ---------------------------------------------------------------------------
# Exact Z3 translations of crates/mt4-ir/src/barrier.rs
# ---------------------------------------------------------------------------

def stages_from_legacy_state(state: z3.BitVecRef) -> z3.BitVecRef:
    all_st = bv64(STAGE_ALL_RENDER | STAGE_ALL_COMPUTE)
    s = bv64(STAGE_NONE)
    s = z3.If((state & bv32(S_VTX_CB)) != 0, s | bv64(STAGE_VERTEX | STAGE_FRAGMENT | STAGE_DISPATCH), s)
    s = z3.If((state & bv32(S_IDX)) != 0, s | bv64(STAGE_VERTEX | STAGE_DISPATCH), s)
    s = z3.If((state & bv32(S_RT | S_DS_WRITE | S_DS_READ)) != 0, s | bv64(STAGE_VERTEX | STAGE_FRAGMENT), s)
    s = z3.If((state & bv32(S_UAV)) != 0, s | bv64(STAGE_DISPATCH | STAGE_FRAGMENT | STAGE_VERTEX), s)
    s = z3.If((state & bv32(S_NON_PS_SRV)) != 0, s | bv64(STAGE_VERTEX | STAGE_DISPATCH), s)
    s = z3.If((state & bv32(S_PS_SRV)) != 0, s | bv64(STAGE_FRAGMENT), s)
    s = z3.If((state & bv32(S_SO)) != 0, s | bv64(STAGE_VERTEX | STAGE_DISPATCH), s)
    s = z3.If((state & bv32(S_INDIRECT)) != 0, s | bv64(STAGE_VERTEX | STAGE_DISPATCH), s)
    s = z3.If((state & bv32(S_COPY_DEST | S_COPY_SRC)) != 0, s | bv64(STAGE_BLIT), s)
    s = z3.If((state & bv32(S_RESOLVE_DEST | S_RESOLVE_SRC)) != 0, s | bv64(STAGE_FRAGMENT | STAGE_BLIT), s)
    s = z3.If((state & bv32(S_RT_AS)) != 0, s | bv64(STAGE_ACCEL), s)
    s = z3.If((state & bv32(S_VRS)) != 0, s | bv64(STAGE_FRAGMENT), s)
    return z3.If(state == 0, all_st, z3.If(s == 0, all_st, s))


def legacy_needs_vis(sb: z3.BitVecRef, sa: z3.BitVecRef) -> z3.BoolRef:
    return z3.Or(
        sb == 0,
        sa == 0,
        (sb & bv32(LEGACY_WRITE_STATES)) != 0,
        (sa & bv32(LEGACY_WRITE_STATES)) != 0,
    )


def stages_from_barrier_sync(sync: z3.BitVecRef) -> z3.BitVecRef:
    real = sync & bv32(~SYNC_SPLIT & 0xFFFF_FFFF)
    all_st = bv64(STAGE_ALL_RENDER | STAGE_ALL_COMPUTE)
    s = bv64(STAGE_NONE)
    s = z3.If((real & bv32(SYNC_DRAW | SYNC_INDEX | SYNC_VS)) != 0, s | bv64(STAGE_VERTEX), s)
    s = z3.If((real & bv32(SYNC_DRAW | SYNC_PS | SYNC_DS | SYNC_RT)) != 0, s | bv64(STAGE_FRAGMENT), s)
    s = z3.If((real & bv32(SYNC_CS)) != 0, s | bv64(STAGE_DISPATCH), s)
    s = z3.If((real & bv32(SYNC_COPY)) != 0, s | bv64(STAGE_BLIT), s)
    s = z3.If((real & bv32(SYNC_RESOLVE)) != 0, s | bv64(STAGE_FRAGMENT | STAGE_BLIT), s)
    s = z3.If((real & bv32(SYNC_RT_RAY | SYNC_BUILD_AS | SYNC_COPY_AS)) != 0, s | bv64(STAGE_ACCEL), s)
    s = z3.If((real & bv32(SYNC_INDIRECT)) != 0, s | bv64(STAGE_VERTEX | STAGE_DISPATCH), s)
    s = z3.If((real & bv32(SYNC_ALL_SHADING)) != 0, s | bv64(STAGE_VERTEX | STAGE_FRAGMENT | STAGE_DISPATCH), s)
    s = z3.If((real & bv32(SYNC_NON_PS)) != 0, s | bv64(STAGE_VERTEX | STAGE_DISPATCH), s)
    s = z3.If((real & bv32(SYNC_EMIT_AS)) != 0, s | bv64(STAGE_ACCEL | STAGE_DISPATCH), s)
    s = z3.If((real & bv32(SYNC_CLEAR_UAV)) != 0, s | bv64(STAGE_DISPATCH | STAGE_BLIT), s)
    return z3.If(real == 0, bv64(0), z3.If((real & bv32(SYNC_ALL)) != 0, all_st, s))


def stages_from_barrier_access(acc: z3.BitVecRef) -> z3.BitVecRef:
    all_st = bv64(STAGE_ALL_RENDER | STAGE_ALL_COMPUTE)
    s = bv64(STAGE_NONE)
    s = z3.If((acc & bv32(ACC_VB | ACC_IB | ACC_SO)) != 0, s | bv64(STAGE_VERTEX | STAGE_DISPATCH), s)
    s = z3.If((acc & bv32(ACC_CB | ACC_UAV | ACC_SRV)) != 0, s | bv64(STAGE_VERTEX | STAGE_FRAGMENT | STAGE_DISPATCH), s)
    s = z3.If((acc & bv32(ACC_RT | ACC_DS_WRITE | ACC_DS_READ | ACC_VRS)) != 0, s | bv64(STAGE_FRAGMENT), s)
    s = z3.If((acc & bv32(ACC_INDIRECT)) != 0, s | bv64(STAGE_VERTEX | STAGE_DISPATCH), s)
    s = z3.If((acc & bv32(ACC_COPY_DEST | ACC_COPY_SRC)) != 0, s | bv64(STAGE_BLIT), s)
    s = z3.If((acc & bv32(ACC_RESOLVE_DEST | ACC_RESOLVE_SRC)) != 0, s | bv64(STAGE_FRAGMENT | STAGE_BLIT), s)
    s = z3.If((acc & bv32(ACC_RT_AS_READ | ACC_RT_AS_WRITE)) != 0, s | bv64(STAGE_ACCEL), s)
    return z3.If(acc == bv32(ACC_NO_ACCESS), bv64(0), z3.If(acc == bv32(ACC_COMMON), all_st, s))


def stages_from_barrier_layout(lay: z3.BitVecRef) -> z3.BitVecRef:
    all_st = bv64(STAGE_ALL_RENDER | STAGE_ALL_COMPUTE)
    return z3.If(
        lay == bv32(LAY_UNDEFINED),
        bv64(STAGE_NONE),
        z3.If(
            z3.Or(lay == bv32(LAY_COMMON), lay == bv32(0x12), lay == bv32(0x1E)),
            all_st,
            z3.If(
                z3.Or(lay == bv32(LAY_GENERIC_READ), lay == bv32(0x13)),
                bv64(STAGE_VERTEX | STAGE_FRAGMENT | STAGE_DISPATCH | STAGE_BLIT),
                z3.If(
                    z3.Or(lay == bv32(LAY_RT), lay == bv32(LAY_DS_WRITE), lay == bv32(LAY_DS_READ), lay == bv32(LAY_VRS)),
                    bv64(STAGE_FRAGMENT),
                    z3.If(
                        z3.Or(lay == bv32(LAY_UAV), lay == bv32(LAY_SRV), lay == bv32(0x14), lay == bv32(0x15)),
                        bv64(STAGE_VERTEX | STAGE_FRAGMENT | STAGE_DISPATCH),
                        z3.If(
                            z3.Or(
                                lay == bv32(LAY_COPY_SRC),
                                lay == bv32(LAY_COPY_DEST),
                                lay == bv32(0x16),
                                lay == bv32(0x17),
                                lay == bv32(0x1C),
                                lay == bv32(0x1D),
                            ),
                            bv64(STAGE_BLIT),
                            z3.If(
                                z3.Or(lay == bv32(LAY_RESOLVE_SRC), lay == bv32(LAY_RESOLVE_DEST)),
                                bv64(STAGE_FRAGMENT | STAGE_BLIT),
                                all_st,
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


def check_property(name: str, formula: z3.BoolRef) -> bool:
    s = z3.Solver()
    s.add(z3.Not(formula))
    res = s.check()
    if res == z3.unsat:
        print(f"  [PROVEN] {name}")
        return True
    elif res == z3.sat:
        print(f"  [COUNTEREXAMPLE] {name}")
        m = s.model()
        for d in sorted(m.decls(), key=lambda x: x.name()):
            print(f"      {d.name()} = {m[d]}")
        return False
    else:
        print(f"  [UNKNOWN] {name}: {s.reason_unknown()}")
        return False


def prove_slice_invariants() -> bool:
    ok = True
    s1, c1, s2, c2 = z3.BitVecs("s1 c1 s2 c2", 32)
    x = z3.BitVec("x", 64)
    a_start, a_end = slice_range_for_overlap(s1, c1)
    valid2, b_start, b_end = slice_range_for_overwrite(s2, c2)
    in_earlier = z3.And(z3.ULE(a_start, x), z3.ULT(x, a_end))
    in_later = z3.And(valid2, z3.ULE(b_start, x), z3.ULT(x, b_end))
    ok &= check_property(
        "T1a_slices_cover_soundness (∀ s1,c1,s2,c2,x: cover ⇒ every earlier slice is overwritten)",
        z3.Implies(z3.And(slices_cover(s1, c1, s2, c2), in_earlier), in_later),
    )
    b_ov_start, b_ov_end = slice_range_for_overlap(s2, c2)
    in_b_ov = z3.And(z3.ULE(b_ov_start, x), z3.ULT(x, b_ov_end))
    ok &= check_property(
        "T1b_slices_overlap_completeness (∀ s1,c1,s2,c2,x: shared slice x ⇒ slices_overlap)",
        z3.Implies(z3.And(in_earlier, in_b_ov), slices_overlap(s1, c1, s2, c2)),
    )
    ok &= check_property(
        "T1c_slices_overlap_symmetry",
        slices_overlap(s1, c1, s2, c2) == slices_overlap(s2, c2, s1, c1),
    )
    ok &= check_property(
        "T1d_cover_implies_overlap",
        z3.Implies(slices_cover(s1, c1, s2, c2), slices_overlap(s1, c1, s2, c2)),
    )
    return ok


def prove_target_aliasing() -> bool:
    ok = True
    is_res_a, is_res_b = z3.Bools("is_res_a is_res_b")
    ra, rb, va, vb = z3.BitVecs("ra rb va vb", 64)
    ma, sa, ca, mb, sb, cb = z3.BitVecs("ma sa ca mb sb cb", 32)
    st = same_target(is_res_a, ra, ma, sa, ca, va, is_res_b, rb, mb, sb, cb, vb)
    ov = targets_overlap(is_res_a, ra, ma, sa, ca, va, is_res_b, rb, mb, sb, cb, vb)
    ok &= check_property(
        "T2a_same_target_implies_targets_overlap (full overwrite always implies may-alias)",
        z3.Implies(st, ov),
    )
    ok &= check_property(
        "T2b_mixed_resource_view_never_drops_store_and_always_aliases",
        z3.Implies(z3.Xor(is_res_a, is_res_b), z3.And(z3.Not(st), ov)),
    )
    disjoint_concrete = z3.And(
        is_res_a,
        is_res_b,
        ra == rb,
        ma == mb,
        sa != bv32(U32_MAX),
        sb != bv32(U32_MAX),
        ca != bv32(0),
        ca != bv32(U32_MAX),
        cb != bv32(0),
        cb != bv32(U32_MAX),
        z3.Or(
            z3.ULE(zext64(sa) + zext64(ca), zext64(sb)),
            z3.ULE(zext64(sb) + zext64(cb), zext64(sa)),
        ),
    )
    ok &= check_property(
        "T2c_disjoint_concrete_slices_never_alias_or_overwrite",
        z3.Implies(disjoint_concrete, z3.And(z3.Not(ov), z3.Not(st))),
    )
    return ok


def prove_discard_soundness() -> bool:
    plane_idx, res_m, res_s, res_c, fm, nm, fs, ns, fp, np_ = z3.BitVecs(
        "plane_idx res_m res_s res_c fm nm fs ns fp np", 32
    )
    cm = z3.BitVec("concrete_mip", 64)
    cs = z3.BitVec("concrete_slice", 64)
    in_att_mip = z3.And(
        z3.ULT(cm, bv64(U32_MAX)),
        z3.Or(res_m == bv32(U32_MAX), cm == zext64(res_m)),
    )
    a_s, a_e = slice_range_for_overlap(res_s, res_c)
    in_att_slice = z3.And(z3.ULE(a_s, cs), z3.ULT(cs, a_e))
    in_disc_mip = z3.Or(
        fm == bv32(U32_MAX),
        z3.And(
            z3.UGT(nm, bv32(0)),
            z3.UGE(cm, zext64(fm)),
            z3.Or(nm == bv32(U32_MAX), z3.ULT(cm, zext64(fm) + zext64(nm))),
        ),
    )
    v_ds, ds_s, ds_e = slice_range_for_overwrite(fs, ns)
    in_disc_slice = z3.Or(
        fm == bv32(U32_MAX),
        z3.And(v_ds, z3.ULE(ds_s, cs), z3.ULT(cs, ds_e)),
    )
    in_disc_plane = z3.Or(
        fm == bv32(U32_MAX),
        plane_range_covers(plane_idx, fp, np_),
    )
    return check_property(
        "T3_discard_coverage_soundness (∀ plane/mip/slice: discard_covers ⇒ attachment plane+mip+slice discarded)",
        z3.Implies(
            z3.And(
                z3.ULE(plane_idx, bv32(1)),
                discard_covers(plane_idx, res_m, res_s, res_c, fm, nm, fs, ns, fp, np_),
                in_att_mip,
                in_att_slice,
            ),
            z3.And(in_disc_plane, in_disc_mip, in_disc_slice),
        ),
    )


def prove_barrier_soundness() -> bool:
    ok = True
    sb, sa = z3.BitVecs("state_before state_after", 32)
    valid_legacy_mask = bv32(
        S_VTX_CB | S_IDX | S_RT | S_UAV | S_DS_WRITE | S_DS_READ | S_NON_PS_SRV | S_PS_SRV
        | S_SO | S_INDIRECT | S_COPY_DEST | S_COPY_SRC | S_RESOLVE_DEST | S_RESOLVE_SRC
        | S_RT_AS | S_VRS
    )
    ok &= check_property(
        "T4a_legacy_write_requires_device_visibility",
        z3.Implies(
            z3.And(sb != sa, ((sb | sa) & bv32(LEGACY_WRITE_STATES)) != 0),
            legacy_needs_vis(sb, sa),
        ),
    )
    ok &= check_property(
        "T4b_legacy_resolve_includes_fragment_stage",
        z3.Implies(
            z3.And((sb & ~valid_legacy_mask) == 0, (sb & bv32(S_RESOLVE_DEST | S_RESOLVE_SRC)) != 0),
            (stages_from_legacy_state(sb) & bv64(STAGE_FRAGMENT)) != 0,
        ),
    )
    sync_v, acc_v, lay_v = z3.BitVecs("sync_v acc_v lay_v", 32)
    ok &= check_property(
        "T4c_enhanced_sync_resolve_and_as_stages",
        z3.And(
            z3.Implies((sync_v & bv32(SYNC_RESOLVE)) != 0, (stages_from_barrier_sync(sync_v) & bv64(STAGE_FRAGMENT)) != 0),
            z3.Implies((sync_v & bv32(SYNC_BUILD_AS | SYNC_COPY_AS)) != 0, (stages_from_barrier_sync(sync_v) & bv64(STAGE_ACCEL)) != 0),
        ),
    )
    ok &= check_property(
        "T4d_enhanced_access_resolve_includes_fragment",
        z3.Implies(
            z3.And(acc_v != bv32(ACC_NO_ACCESS), (acc_v & bv32(ACC_RESOLVE_DEST | ACC_RESOLVE_SRC)) != 0),
            (stages_from_barrier_access(acc_v) & bv64(STAGE_FRAGMENT)) != 0,
        ),
    )
    ok &= check_property(
        "T4e_enhanced_layout_resolve_includes_fragment",
        z3.Implies(
            z3.Or(lay_v == bv32(LAY_RESOLVE_SRC), lay_v == bv32(LAY_RESOLVE_DEST)),
            (stages_from_barrier_layout(lay_v) & bv64(STAGE_FRAGMENT)) != 0,
        ),
    )
    ok &= check_property(
        "T4f_legacy_uav_includes_all_shader_stages",
        z3.Implies(
            z3.And((sb & ~valid_legacy_mask) == 0, (sb & bv32(S_UAV)) != 0),
            (stages_from_legacy_state(sb) & bv64(STAGE_VERTEX | STAGE_FRAGMENT | STAGE_DISPATCH))
            == bv64(STAGE_VERTEX | STAGE_FRAGMENT | STAGE_DISPATCH),
        ),
    )
    ok &= check_property(
        "T4g_legacy_copy_and_indirect_stages_sound",
        z3.And(
            z3.Implies(
                z3.And((sb & ~valid_legacy_mask) == 0, (sb & bv32(S_COPY_DEST | S_COPY_SRC)) != 0),
                (stages_from_legacy_state(sb) & bv64(STAGE_BLIT)) != 0,
            ),
            z3.Implies(
                z3.And((sb & ~valid_legacy_mask) == 0, (sb & bv32(S_INDIRECT)) != 0),
                (stages_from_legacy_state(sb) & bv64(STAGE_VERTEX | STAGE_DISPATCH))
                == bv64(STAGE_VERTEX | STAGE_DISPATCH),
            ),
        ),
    )
    return ok


def prove_copy_overlap() -> bool:
    o1, l1, o2, l2 = z3.BitVecs("o1 l1 o2 l2", 64)
    byte_addr = z3.BitVec("byte_addr", 128)
    s1_128, e1_128 = zext128(o1), zext128(o1) + zext128(l1)
    s2_128, e2_128 = zext128(o2), zext128(o2) + zext128(l2)
    in_r1 = z3.And(z3.UGT(l1, 0), z3.ULE(s1_128, byte_addr), z3.ULT(byte_addr, e1_128))
    in_r2 = z3.And(z3.UGT(l2, 0), z3.ULE(s2_128, byte_addr), z3.ULT(byte_addr, e2_128))
    ranges_overlap = z3.And(z3.ULT(s1_128, e2_128), z3.ULT(s2_128, e1_128))
    return check_property(
        "T5_copy_buffer_u128_ranges_overlap_completeness (∀ u64 off/len > 0 including u64::MAX overflow)",
        z3.Implies(z3.And(in_r1, in_r2), ranges_overlap),
    )


def main() -> int:
    print("=== mt4-ir Z3 Formal Verification (unbounded BitVec(32)/BitVec(64)/BitVec(128)) ===")
    ok = verify_rust_constants_parity()
    ok &= prove_slice_invariants()
    ok &= prove_target_aliasing()
    ok &= prove_discard_soundness()
    ok &= prove_barrier_soundness()
    ok &= prove_copy_overlap()
    print("=== VERDICT:", "ALL PROVEN" if ok else "COUNTEREXAMPLES FOUND", "===")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
