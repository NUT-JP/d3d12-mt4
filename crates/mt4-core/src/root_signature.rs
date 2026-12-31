//! D3D12 serialized root signature parser (v1.0 / v1.1, DXBC `"RTS0"` or raw `"RTS0"`)
//! and `MTL4ArgumentTable` slot planner (`SPEC.md §9.1`).

use mt4_hal::{Mt4CompareFunction, Mt4Device, Mt4SamplerState, SamplerDescriptor};
use mt4_shader::{
    RootDescriptorRange, RootDescriptorType, RootParameter, RootSignatureLayout, StaticSamplerDesc,
};

use crate::dxgi_format::{d3d12_address_mode_to_mt4, d3d12_cmp_to_mt4, d3d12_filter_to_mt4};
use crate::status::{Mt4Error, Mt4Result};

/// Total buffer bind slots in `MTL4ArgumentTable` (`SPEC.md §9.1`).
pub const MAX_BUFFER_BIND_COUNT: u32 = 31;
/// Base Metal buffer slot for root signature parameters (`0..=15`).
pub const ROOT_BUFFER_SLOT_BASE: u32 = 0;
/// Maximum number of Metal buffer slots reserved for root signature parameters (`0..=15`).
pub const MAX_ROOT_BUFFER_SLOTS: u32 = 16;
/// Base Metal buffer slot for D3D12 vertex buffers (`16..=30`, `supportAttributeStrides = YES`).
pub const VERTEX_BUFFER_SLOT_BASE: u32 = 16;
/// Maximum number of D3D12 IA vertex buffer slots (`0..=14` -> Metal buffers `16..=30`).
pub const MAX_VERTEX_BUFFER_SLOTS: u32 = 15;
/// Maximum number of Metal texture bind slots in `MTL4ArgumentTable` (`0..=127`).
pub const MAX_TEXTURE_SLOTS: u32 = 128;
/// Maximum number of Metal sampler bind slots in `MTL4ArgumentTable` (`0..=15`).
pub const MAX_SAMPLER_SLOTS: u32 = 16;
/// D3D12 architectural limit on root signature cost in 32-bit DWORDs.
pub const MAX_ROOT_DWORD_COST: u32 = 64;
/// Sentinel used in D3D12 descriptor ranges for `D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND`.
pub const D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND: u32 = u32::MAX;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlannedDescriptorRange {
    pub range_type: RootDescriptorType,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub offset_in_descriptors: u32,
    pub is_unbounded: bool,
    pub metal_slot_base: u32,
    pub flags: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RootParamSlotKind {
    Constants32Bit {
        shader_register: u32,
        register_space: u32,
        num_32bit_values: u32,
    },
    Descriptor {
        kind: RootDescriptorType,
        shader_register: u32,
        register_space: u32,
        flags: u32,
    },
    DescriptorTable {
        ranges: Vec<PlannedDescriptorRange>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RootParamSlot {
    pub param_index: u32,
    pub buffer_slot: u32,
    pub visibility: u32,
    pub kind: RootParamSlotKind,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StaticSamplerSlot {
    pub shader_register: u32,
    pub register_space: u32,
    pub metal_slot: u32,
    pub visibility: u32,
}

/// Validated `MTL4ArgumentTable` slot plan matching `SPEC.md §9.1`:
/// - Buffers `0..=15`: root signature parameters + optional top-level argument buffer
/// - Buffers `16..=30`: vertex buffers (`supportAttributeStrides = YES`)
/// - Textures `0..=127`: root/table SRV & UAV textures
/// - Samplers `0..=15`: root/static & table samplers
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArgumentTableSlotPlan {
    pub root_params: Vec<RootParamSlot>,
    pub static_samplers: Vec<StaticSamplerSlot>,
    pub top_level_arg_buffer_slot: Option<u32>,
    pub total_dword_cost: u32,
}

/// Maximum root parameters supported by `Mt4RootArgs` (D3D12 64-DWORD cap).
pub const MAX_ROOT_PARAMS: u32 = 64;

impl ArgumentTableSlotPlan {
    /// Plans and strictly validates all `MTL4ArgumentTable` slot assignments for `layout`.
    pub fn from_layout(layout: &RootSignatureLayout) -> Mt4Result<Self> {
        if layout.params.len() > MAX_ROOT_PARAMS as usize {
            return Err(Mt4Error::InvalidArg(format!(
                "root parameter count {} exceeds D3D12 maximum ({MAX_ROOT_PARAMS})",
                layout.params.len(),
            )));
        }

        let mut total_dword_cost: u32 = 0;
        let mut root_params = Vec::with_capacity(layout.params.len());
        let mut reg_intervals: Vec<(RootDescriptorType, u32, u32, u64, u64)> = Vec::new();
        let mut record_interval =
            |kind: RootDescriptorType, space: u32, vis: u32, lo: u64, hi: u64| -> Mt4Result<()> {
                let conflict = reg_intervals.iter().any(|&(k, sp, v, l, h)| {
                    k == kind && sp == space && (v == 0 || vis == 0 || v == vis) && l <= hi && lo <= h
                });
                if conflict {
                    return Err(Mt4Error::InvalidArg(format!(
                        "overlapping shader register ranges in root signature ({kind:?} space {space} [{lo}..={hi}])"
                    )));
                }
                reg_intervals.push((kind, space, vis, lo, hi));
                Ok(())
            };

        for (idx, param) in layout.params.iter().enumerate() {
            let param_index = idx as u32;
            let buffer_slot = ROOT_BUFFER_SLOT_BASE + param_index;

            match param {
                RootParameter::Constants32Bit {
                    shader_register,
                    register_space,
                    num_32bit_values,
                    visibility,
                } => {
                    if *visibility > 7 {
                        return Err(Mt4Error::InvalidArg(format!(
                            "invalid shader visibility {visibility}"
                        )));
                    }
                    record_interval(
                        RootDescriptorType::Cbv,
                        *register_space,
                        *visibility,
                        *shader_register as u64,
                        *shader_register as u64,
                    )?;
                    total_dword_cost = total_dword_cost
                        .checked_add(*num_32bit_values)
                        .ok_or_else(|| {
                            Mt4Error::InvalidArg("root signature DWORD cost overflow".into())
                        })?;
                    root_params.push(RootParamSlot {
                        param_index,
                        buffer_slot,
                        visibility: *visibility,
                        kind: RootParamSlotKind::Constants32Bit {
                            shader_register: *shader_register,
                            register_space: *register_space,
                            num_32bit_values: *num_32bit_values,
                        },
                    });
                }
                RootParameter::Descriptor {
                    kind,
                    shader_register,
                    register_space,
                    flags,
                    visibility,
                } => {
                    if *visibility > 7 {
                        return Err(Mt4Error::InvalidArg(format!(
                            "invalid shader visibility {visibility}"
                        )));
                    }
                    if *kind == RootDescriptorType::Sampler {
                        return Err(Mt4Error::InvalidArg(
                            "root descriptor cannot have Sampler type".into(),
                        ));
                    }
                    record_interval(
                        *kind,
                        *register_space,
                        *visibility,
                        *shader_register as u64,
                        *shader_register as u64,
                    )?;
                    total_dword_cost = total_dword_cost.checked_add(2).ok_or_else(|| {
                        Mt4Error::InvalidArg("root signature DWORD cost overflow".into())
                    })?;
                    root_params.push(RootParamSlot {
                        param_index,
                        buffer_slot,
                        visibility: *visibility,
                        kind: RootParamSlotKind::Descriptor {
                            kind: *kind,
                            shader_register: *shader_register,
                            register_space: *register_space,
                            flags: *flags,
                        },
                    });
                }
                RootParameter::DescriptorTable { ranges, visibility } => {
                    if *visibility > 7 {
                        return Err(Mt4Error::InvalidArg(format!(
                            "invalid shader visibility {visibility}"
                        )));
                    }
                    total_dword_cost = total_dword_cost.checked_add(1).ok_or_else(|| {
                        Mt4Error::InvalidArg("root signature DWORD cost overflow".into())
                    })?;

                    let mut planned_ranges = Vec::with_capacity(ranges.len());
                    let mut running_offset: u32 = 0;
                    let mut saw_sampler = false;
                    let mut saw_non_sampler = false;

                    for r in ranges {
                        if r.range_type == RootDescriptorType::Sampler {
                            saw_sampler = true;
                        } else {
                            saw_non_sampler = true;
                        }
                        if saw_sampler && saw_non_sampler {
                            return Err(Mt4Error::InvalidArg(
                                "descriptor table cannot mix SAMPLER and CBV/SRV/UAV ranges".into(),
                            ));
                        }
                        if r.num_descriptors == 0 {
                            return Err(Mt4Error::InvalidArg(
                                "descriptor table range num_descriptors must be > 0".into(),
                            ));
                        }
                        let is_unbounded = r.num_descriptors == u32::MAX;
                        if is_unbounded {
                            if r.base_shader_register == u32::MAX {
                                return Err(Mt4Error::InvalidArg(
                                    "unbounded descriptor range cannot start at u32::MAX".into(),
                                ));
                            }
                        } else if r.base_shader_register.checked_add(r.num_descriptors).is_none() {
                            return Err(Mt4Error::InvalidArg(
                                "descriptor table shader register range overflow".into(),
                            ));
                        }
                        let hi_reg = if is_unbounded {
                            u64::MAX
                        } else {
                            (r.base_shader_register as u64) + (r.num_descriptors as u64) - 1
                        };
                        record_interval(
                            r.range_type,
                            r.register_space,
                            *visibility,
                            r.base_shader_register as u64,
                            hi_reg,
                        )?;
                        let offset_in_descriptors =
                            if r.offset_in_descriptors_from_table_start
                                == D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND
                            {
                                running_offset
                            } else {
                                r.offset_in_descriptors_from_table_start
                            };

                        if !is_unbounded {
                            running_offset = offset_in_descriptors
                                .checked_add(r.num_descriptors)
                                .ok_or_else(|| {
                                    Mt4Error::InvalidArg(
                                        "descriptor table range offset + count overflow".into(),
                                    )
                                })?;
                        } else {
                            running_offset = u32::MAX;
                        }

                        let metal_slot_base = match r.range_type {
                            RootDescriptorType::Srv
                            | RootDescriptorType::Uav
                            | RootDescriptorType::Sampler => r.base_shader_register,
                            RootDescriptorType::Cbv => 0,
                        };

                        planned_ranges.push(PlannedDescriptorRange {
                            range_type: r.range_type,
                            num_descriptors: r.num_descriptors,
                            base_shader_register: r.base_shader_register,
                            register_space: r.register_space,
                            offset_in_descriptors,
                            is_unbounded,
                            metal_slot_base,
                            flags: r.flags,
                        });
                    }

                    root_params.push(RootParamSlot {
                        param_index,
                        buffer_slot,
                        visibility: *visibility,
                        kind: RootParamSlotKind::DescriptorTable {
                            ranges: planned_ranges,
                        },
                    });
                }
            }
        }

        if total_dword_cost > MAX_ROOT_DWORD_COST {
            return Err(Mt4Error::InvalidArg(format!(
                "root signature cost {total_dword_cost} DWORDs exceeds D3D12 limit {MAX_ROOT_DWORD_COST}"
            )));
        }

        let mut seen_samplers: Vec<(u32, u32, u32)> = Vec::with_capacity(layout.static_samplers.len());
        let mut static_samplers = Vec::with_capacity(layout.static_samplers.len());
        for ss in &layout.static_samplers {
            if ss.shader_register >= MAX_SAMPLER_SLOTS {
                return Err(Mt4Error::InvalidArg(format!(
                    "static sampler register {} exceeds MTL4ArgumentTable sampler slots 0..={}",
                    ss.shader_register,
                    MAX_SAMPLER_SLOTS - 1
                )));
            }
            let overlaps = seen_samplers.iter().any(|&(reg, space, vis)| {
                reg == ss.shader_register
                    && space == ss.register_space
                    && (vis == 0 || ss.shader_visibility == 0 || vis == ss.shader_visibility)
            });
            if overlaps {
                return Err(Mt4Error::InvalidArg(format!(
                    "duplicate static sampler at s{}, space{}",
                    ss.shader_register, ss.register_space
                )));
            }
            record_interval(
                RootDescriptorType::Sampler,
                ss.register_space,
                ss.shader_visibility,
                ss.shader_register as u64,
                ss.shader_register as u64,
            )?;
            seen_samplers.push((ss.shader_register, ss.register_space, ss.shader_visibility));
            static_samplers.push(StaticSamplerSlot {
                shader_register: ss.shader_register,
                register_space: ss.register_space,
                metal_slot: ss.shader_register,
                visibility: ss.shader_visibility,
            });
        }

        let top_level_arg_buffer_slot = if root_params.len() < MAX_ROOT_BUFFER_SLOTS as usize {
            Some(root_params.len() as u32)
        } else {
            None
        };

        Ok(Self {
            root_params,
            static_samplers,
            top_level_arg_buffer_slot,
            total_dword_cost,
        })
    }

    #[inline]
    pub fn root_buffer_slot(&self, root_param: u32) -> Mt4Result<u32> {
        self.root_params
            .get(root_param as usize)
            .map(|p| p.buffer_slot)
            .ok_or_else(|| {
                Mt4Error::InvalidArg(format!(
                    "root parameter index {root_param} out of range (len={})",
                    self.root_params.len()
                ))
            })
    }

    #[inline]
    pub fn vertex_buffer_slot(ia_slot: u32) -> Mt4Result<u32> {
        if ia_slot >= MAX_VERTEX_BUFFER_SLOTS {
            return Err(Mt4Error::InvalidArg(format!(
                "vertex buffer slot {ia_slot} exceeds max IA slot {} (Metal buffers {}..={})",
                MAX_VERTEX_BUFFER_SLOTS - 1,
                VERTEX_BUFFER_SLOT_BASE,
                MAX_BUFFER_BIND_COUNT - 1
            )));
        }
        Ok(VERTEX_BUFFER_SLOT_BASE + ia_slot)
    }

    #[inline]
    pub fn texture_slot(register: u32) -> Mt4Result<u32> {
        if register >= MAX_TEXTURE_SLOTS {
            return Err(Mt4Error::InvalidArg(format!(
                "texture slot {register} exceeds MTL4ArgumentTable texture slots 0..={}",
                MAX_TEXTURE_SLOTS - 1
            )));
        }
        Ok(register)
    }

    #[inline]
    pub fn sampler_slot(register: u32) -> Mt4Result<u32> {
        if register >= MAX_SAMPLER_SLOTS {
            return Err(Mt4Error::InvalidArg(format!(
                "sampler slot {register} exceeds MTL4ArgumentTable sampler slots 0..={}",
                MAX_SAMPLER_SLOTS - 1
            )));
        }
        Ok(register)
    }

    pub fn descriptor_table_ranges(&self, root_param: u32) -> Mt4Result<&[PlannedDescriptorRange]> {
        let slot = self.root_params.get(root_param as usize).ok_or_else(|| {
            Mt4Error::InvalidArg(format!(
                "root parameter index {root_param} out of range (len={})",
                self.root_params.len()
            ))
        })?;
        match &slot.kind {
            RootParamSlotKind::DescriptorTable { ranges } => Ok(ranges),
            _ => Err(Mt4Error::InvalidArg(format!(
                "root parameter {root_param} is not a DescriptorTable"
            ))),
        }
    }
}

pub struct StaticSamplerBindingState {
    pub metal_slot: u32,
    pub visibility: u32,
    pub sampler: Mt4SamplerState,
}

pub struct RootSignatureState {
    pub layout: RootSignatureLayout,
    pub static_samplers: Vec<StaticSamplerBindingState>,
    pub slot_plan: ArgumentTableSlotPlan,
}

impl RootSignatureState {
    pub fn from_blob(device: &Mt4Device, blob: &[u8]) -> Mt4Result<Self> {
        let layout = parse_serialized_root_signature(blob)?;
        Self::from_layout(device, layout)
    }

    pub fn from_layout(device: &Mt4Device, layout: RootSignatureLayout) -> Mt4Result<Self> {
        let slot_plan = ArgumentTableSlotPlan::from_layout(&layout)?;
        let mut static_samplers = Vec::with_capacity(layout.static_samplers.len());
        for (ss, planned) in layout
            .static_samplers
            .iter()
            .zip(slot_plan.static_samplers.iter())
        {
            let (min_filter, mag_filter, mip_filter, is_cmp) = d3d12_filter_to_mt4(ss.filter);
            let sd = SamplerDescriptor {
                min_filter,
                mag_filter,
                mip_filter,
                s_address_mode: d3d12_address_mode_to_mt4(ss.addr_u),
                t_address_mode: d3d12_address_mode_to_mt4(ss.addr_v),
                r_address_mode: d3d12_address_mode_to_mt4(ss.addr_w),
                max_anisotropy: ss.max_anisotropy.max(1),
                compare_function: if is_cmp {
                    d3d12_cmp_to_mt4(ss.comparison_func)
                } else {
                    Mt4CompareFunction::Never
                },
                lod_min_clamp: ss.min_lod,
                lod_max_clamp: ss.max_lod,
                border_color: match ss.border_color {
                    0 => mt4_hal::Mt4SamplerBorderColor::TransparentBlack,
                    2 | 4 => mt4_hal::Mt4SamplerBorderColor::OpaqueWhite,
                    _ => mt4_hal::Mt4SamplerBorderColor::OpaqueBlack,
                },
                support_argument_buffers: true,
            };
            let samp = device.new_sampler_state(&sd)?;
            static_samplers.push(StaticSamplerBindingState {
                metal_slot: planned.metal_slot,
                visibility: planned.visibility,
                sampler: samp,
            });
        }
        Ok(Self {
            layout,
            static_samplers,
            slot_plan,
        })
    }
}

fn read_u32_at(buf: &[u8], off: usize) -> Mt4Result<u32> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| Mt4Error::InvalidArg("root signature offset overflow".into()))?;
    if end > buf.len() {
        return Err(Mt4Error::InvalidArg(
            "root signature truncated reading u32".into(),
        ));
    }
    Ok(u32::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
    ]))
}

fn read_f32_at(buf: &[u8], off: usize) -> Mt4Result<f32> {
    Ok(f32::from_bits(read_u32_at(buf, off)?))
}

fn extract_rts0_chunk(blob: &[u8]) -> Mt4Result<&[u8]> {
    if blob.len() >= 4 && &blob[0..4] == b"DXBC" {
        if blob.len() < 32 {
            return Err(Mt4Error::InvalidArg("DXBC header truncated".into()));
        }
        let chunk_count = read_u32_at(blob, 28)? as usize;
        let table_bytes = chunk_count
            .checked_mul(4)
            .ok_or_else(|| Mt4Error::InvalidArg("DXBC chunk table overflow".into()))?;
        let table_end = 32usize
            .checked_add(table_bytes)
            .ok_or_else(|| Mt4Error::InvalidArg("DXBC chunk table overflow".into()))?;
        if table_end > blob.len() {
            return Err(Mt4Error::InvalidArg("DXBC chunk table truncated".into()));
        }
        for i in 0..chunk_count {
            let chunk_off = read_u32_at(blob, 32 + i * 4)? as usize;
            let data_start = chunk_off
                .checked_add(8)
                .ok_or_else(|| Mt4Error::InvalidArg("DXBC chunk offset overflow".into()))?;
            if data_start > blob.len() {
                return Err(Mt4Error::InvalidArg("DXBC chunk offset out of bounds".into()));
            }
            let fourcc = &blob[chunk_off..chunk_off + 4];
            let size = read_u32_at(blob, chunk_off + 4)? as usize;
            let data_end = data_start
                .checked_add(size)
                .ok_or_else(|| Mt4Error::InvalidArg("DXBC chunk size overflow".into()))?;
            if data_end > blob.len() {
                return Err(Mt4Error::InvalidArg("DXBC chunk payload truncated".into()));
            }
            if fourcc == b"RTS0" {
                return Ok(&blob[data_start..data_end]);
            }
        }
        return Err(Mt4Error::Fail("DXBC container has no RTS0 chunk".into()));
    }
    Ok(blob)
}

/// Parses a D3D12 version 1.0 or 1.1 serialized root signature blob (`DXBC` + `RTS0` or raw `RTS0`).
pub fn parse_serialized_root_signature(blob: &[u8]) -> Mt4Result<RootSignatureLayout> {
    let rts = extract_rts0_chunk(blob)?;
    if rts.len() < 24 {
        return Err(Mt4Error::InvalidArg("RTS0 payload shorter than 24 bytes".into()));
    }
    let version = read_u32_at(rts, 0)?;
    if version != 1 && version != 2 && version != 3 {
        return Err(Mt4Error::InvalidArg(format!(
            "unsupported root signature version {version}"
        )));
    }
    let sampler_stride = if version >= 3 { 56 } else { 52 };
    let num_params = read_u32_at(rts, 4)? as usize;
    let params_offset = read_u32_at(rts, 8)? as usize;
    let num_static_samplers = read_u32_at(rts, 12)? as usize;
    let static_samplers_offset = read_u32_at(rts, 16)? as usize;
    let flags = read_u32_at(rts, 20)?;

    if num_params > 64 || num_static_samplers > 64 {
        return Err(Mt4Error::InvalidArg(
            "root signature parameter/sampler count exceeds limit".into(),
        ));
    }

    if num_params > 0 {
        let params_end = params_offset
            .checked_add(num_params * 12)
            .ok_or_else(|| Mt4Error::InvalidArg("root parameters table overflow".into()))?;
        if params_offset < 24 || params_end > rts.len() {
            return Err(Mt4Error::InvalidArg(
                "root parameters table out of bounds".into(),
            ));
        }
    }

    if num_static_samplers > 0 {
        let samplers_end = static_samplers_offset
            .checked_add(num_static_samplers * sampler_stride)
            .ok_or_else(|| Mt4Error::InvalidArg("static samplers table overflow".into()))?;
        if static_samplers_offset < 24 || samplers_end > rts.len() {
            return Err(Mt4Error::InvalidArg(
                "static samplers table out of bounds".into(),
            ));
        }
    }

    let mut params = Vec::with_capacity(num_params);
    for i in 0..num_params {
        let entry_off = params_offset + i * 12;
        let param_type = read_u32_at(rts, entry_off)?;
        let visibility = read_u32_at(rts, entry_off + 4)?;
        let data_off = read_u32_at(rts, entry_off + 8)? as usize;

        match param_type {
            // D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE
            0 => {
                let num_ranges = read_u32_at(rts, data_off)? as usize;
                let ranges_off = read_u32_at(rts, data_off + 4)? as usize;
                if num_ranges > 256 {
                    return Err(Mt4Error::InvalidArg("descriptor table range count > 256".into()));
                }
                let range_stride = if version == 1 { 20 } else { 24 };
                if num_ranges > 0 {
                    let ranges_end = ranges_off
                        .checked_add(num_ranges * range_stride)
                        .ok_or_else(|| {
                            Mt4Error::InvalidArg("descriptor table ranges overflow".into())
                        })?;
                    if ranges_end > rts.len() {
                        return Err(Mt4Error::InvalidArg(
                            "descriptor table ranges out of bounds".into(),
                        ));
                    }
                }
                let mut ranges = Vec::with_capacity(num_ranges);
                for r in 0..num_ranges {
                    let ro = ranges_off + r * range_stride;
                    let rtype_raw = read_u32_at(rts, ro)?;
                    let range_type = match rtype_raw {
                        0 => RootDescriptorType::Srv,
                        1 => RootDescriptorType::Uav,
                        2 => RootDescriptorType::Cbv,
                        3 => RootDescriptorType::Sampler,
                        _ => {
                            return Err(Mt4Error::InvalidArg(format!(
                                "invalid descriptor range type {rtype_raw}"
                            )));
                        }
                    };
                    let num_descriptors = read_u32_at(rts, ro + 4)?;
                    let base_shader_register = read_u32_at(rts, ro + 8)?;
                    let register_space = read_u32_at(rts, ro + 12)?;
                    let (rflags, offset_in_descriptors_from_table_start) = if version == 1 {
                        (0u32, read_u32_at(rts, ro + 16)?)
                    } else {
                        // In v1.1: flags is at +16, offset is at +20
                        (read_u32_at(rts, ro + 16)?, read_u32_at(rts, ro + 20)?)
                    };
                    ranges.push(RootDescriptorRange {
                        range_type,
                        num_descriptors,
                        base_shader_register,
                        register_space,
                        offset_in_descriptors_from_table_start,
                        flags: rflags,
                    });
                }
                params.push(RootParameter::DescriptorTable { ranges, visibility });
            }
            // D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS
            1 => {
                let shader_register = read_u32_at(rts, data_off)?;
                let register_space = read_u32_at(rts, data_off + 4)?;
                let num_32bit_values = read_u32_at(rts, data_off + 8)?;
                params.push(RootParameter::Constants32Bit {
                    shader_register,
                    register_space,
                    num_32bit_values,
                    visibility,
                });
            }
            // CBV(2), SRV(3), UAV(4)
            2..=4 => {
                let kind = match param_type {
                    2 => RootDescriptorType::Cbv,
                    3 => RootDescriptorType::Srv,
                    4 => RootDescriptorType::Uav,
                    _ => unreachable!(),
                };
                let shader_register = read_u32_at(rts, data_off)?;
                let register_space = read_u32_at(rts, data_off + 4)?;
                let dflags = if version >= 2 {
                    read_u32_at(rts, data_off + 8)?
                } else {
                    0
                };
                params.push(RootParameter::Descriptor {
                    kind,
                    shader_register,
                    register_space,
                    flags: dflags,
                    visibility,
                });
            }
            other => {
                return Err(Mt4Error::InvalidArg(format!(
                    "unknown root parameter type {other}"
                )));
            }
        }
    }

    let mut static_samplers = Vec::with_capacity(num_static_samplers);
    for i in 0..num_static_samplers {
        let so = static_samplers_offset + i * sampler_stride;
        static_samplers.push(StaticSamplerDesc {
            filter: read_u32_at(rts, so)?,
            addr_u: read_u32_at(rts, so + 4)?,
            addr_v: read_u32_at(rts, so + 8)?,
            addr_w: read_u32_at(rts, so + 12)?,
            mip_lod_bias: read_f32_at(rts, so + 16)?,
            max_anisotropy: read_u32_at(rts, so + 20)?,
            comparison_func: read_u32_at(rts, so + 24)?,
            border_color: read_u32_at(rts, so + 28)?,
            min_lod: read_f32_at(rts, so + 32)?,
            max_lod: read_f32_at(rts, so + 36)?,
            shader_register: read_u32_at(rts, so + 40)?,
            register_space: read_u32_at(rts, so + 44)?,
            shader_visibility: read_u32_at(rts, so + 48)?,
        });
    }

    Ok(RootSignatureLayout {
        params,
        static_samplers,
        flags,
    })
}

fn serialize_rts0_with_version(layout: &RootSignatureLayout, version: u32) -> Vec<u8> {
    assert!(version == 1 || version == 2);
    let mut out = Vec::new();
    let header_size = 24usize;
    let params_offset = header_size;
    let params_table_size = layout.params.len() * 12;

    out.resize(header_size + params_table_size, 0);

    let mut param_headers = Vec::with_capacity(layout.params.len());
    for p in &layout.params {
        let data_off = out.len() as u32;
        match p {
            RootParameter::DescriptorTable { ranges, visibility } => {
                param_headers.push((0u32, *visibility, data_off));
                let ranges_off = (out.len() + 8) as u32;
                out.extend_from_slice(&(ranges.len() as u32).to_le_bytes());
                out.extend_from_slice(&ranges_off.to_le_bytes());
                for r in ranges {
                    out.extend_from_slice(&(r.range_type as u32).to_le_bytes());
                    out.extend_from_slice(&r.num_descriptors.to_le_bytes());
                    out.extend_from_slice(&r.base_shader_register.to_le_bytes());
                    out.extend_from_slice(&r.register_space.to_le_bytes());
                    if version == 1 {
                        out.extend_from_slice(
                            &r.offset_in_descriptors_from_table_start.to_le_bytes(),
                        );
                    } else {
                        out.extend_from_slice(&r.flags.to_le_bytes());
                        out.extend_from_slice(
                            &r.offset_in_descriptors_from_table_start.to_le_bytes(),
                        );
                    }
                }
            }
            RootParameter::Constants32Bit {
                shader_register,
                register_space,
                num_32bit_values,
                visibility,
            } => {
                param_headers.push((1u32, *visibility, data_off));
                out.extend_from_slice(&shader_register.to_le_bytes());
                out.extend_from_slice(&register_space.to_le_bytes());
                out.extend_from_slice(&num_32bit_values.to_le_bytes());
            }
            RootParameter::Descriptor {
                kind,
                shader_register,
                register_space,
                flags,
                visibility,
            } => {
                let ptype = match kind {
                    RootDescriptorType::Cbv => 2u32,
                    RootDescriptorType::Srv => 3u32,
                    RootDescriptorType::Uav => 4u32,
                    RootDescriptorType::Sampler => 2u32,
                };
                param_headers.push((ptype, *visibility, data_off));
                out.extend_from_slice(&shader_register.to_le_bytes());
                out.extend_from_slice(&register_space.to_le_bytes());
                if version == 2 {
                    out.extend_from_slice(&flags.to_le_bytes());
                }
            }
        }
    }

    let static_samplers_offset = out.len() as u32;
    for ss in &layout.static_samplers {
        out.extend_from_slice(&ss.filter.to_le_bytes());
        out.extend_from_slice(&ss.addr_u.to_le_bytes());
        out.extend_from_slice(&ss.addr_v.to_le_bytes());
        out.extend_from_slice(&ss.addr_w.to_le_bytes());
        out.extend_from_slice(&ss.mip_lod_bias.to_le_bytes());
        out.extend_from_slice(&ss.max_anisotropy.to_le_bytes());
        out.extend_from_slice(&ss.comparison_func.to_le_bytes());
        out.extend_from_slice(&ss.border_color.to_le_bytes());
        out.extend_from_slice(&ss.min_lod.to_le_bytes());
        out.extend_from_slice(&ss.max_lod.to_le_bytes());
        out.extend_from_slice(&ss.shader_register.to_le_bytes());
        out.extend_from_slice(&ss.register_space.to_le_bytes());
        out.extend_from_slice(&ss.shader_visibility.to_le_bytes());
    }

    // Write header
    out[0..4].copy_from_slice(&version.to_le_bytes());
    out[4..8].copy_from_slice(&(layout.params.len() as u32).to_le_bytes());
    out[8..12].copy_from_slice(&(params_offset as u32).to_le_bytes());
    out[12..16].copy_from_slice(&(layout.static_samplers.len() as u32).to_le_bytes());
    out[16..20].copy_from_slice(&static_samplers_offset.to_le_bytes());
    out[20..24].copy_from_slice(&layout.flags.to_le_bytes());

    for (i, (pt, vis, doff)) in param_headers.iter().enumerate() {
        let base = params_offset + i * 12;
        out[base..base + 4].copy_from_slice(&pt.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&vis.to_le_bytes());
        out[base + 8..base + 12].copy_from_slice(&doff.to_le_bytes());
    }
    out
}

/// Serializes a `RootSignatureLayout` into a v1.0 RTS0 binary.
pub fn serialize_v1_rts0(layout: &RootSignatureLayout) -> Vec<u8> {
    serialize_rts0_with_version(layout, 1)
}

/// Serializes a `RootSignatureLayout` into a v1.1 RTS0 binary.
pub fn serialize_v1_1_rts0(layout: &RootSignatureLayout) -> Vec<u8> {
    serialize_rts0_with_version(layout, 2)
}

/// Wraps an `RTS0` payload inside a minimal DXBC container (`DXBC` header + `RTS0` chunk).
pub fn wrap_dxbc_rts0(rts0: &[u8]) -> Vec<u8> {
    let chunk_off = 36u32; // 32-byte DXBC header + 1 chunk offset entry
    let total_size = chunk_off as usize + 8 + rts0.len();
    let mut out = vec![0u8; total_size];
    out[0..4].copy_from_slice(b"DXBC");
    // [4..20]: hash placeholder (0), [20..24]: version (1)
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[24..28].copy_from_slice(&(total_size as u32).to_le_bytes());
    out[28..32].copy_from_slice(&1u32.to_le_bytes());
    out[32..36].copy_from_slice(&chunk_off.to_le_bytes());
    let co = chunk_off as usize;
    out[co..co + 4].copy_from_slice(b"RTS0");
    out[co + 4..co + 8].copy_from_slice(&(rts0.len() as u32).to_le_bytes());
    out[co + 8..].copy_from_slice(rts0);
    out
}

#[cfg(test)]
mod tests {
    use mt4_hal::Mt4Device;

    use super::*;

    fn sample_static_sampler(reg: u32, space: u32) -> StaticSamplerDesc {
        StaticSamplerDesc {
            filter: 0x15,
            addr_u: 1,
            addr_v: 1,
            addr_w: 1,
            mip_lod_bias: 0.0,
            max_anisotropy: 4,
            comparison_func: 1,
            border_color: 0,
            min_lod: 0.0,
            max_lod: 16.0,
            shader_register: reg,
            register_space: space,
            shader_visibility: 0,
        }
    }

    #[test]
    fn parse_v1_0_and_v1_1_and_dxbc_wrapped_rts0() {
        let layout = RootSignatureLayout {
            params: vec![
                RootParameter::Constants32Bit {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 8,
                    visibility: 1,
                },
                RootParameter::Descriptor {
                    kind: RootDescriptorType::Srv,
                    shader_register: 0,
                    register_space: 1,
                    flags: 0x4, // DATA_STATIC
                    visibility: 5,
                },
                RootParameter::DescriptorTable {
                    ranges: vec![
                        RootDescriptorRange {
                            range_type: RootDescriptorType::Srv,
                            num_descriptors: 4,
                            base_shader_register: 2,
                            register_space: 0,
                            offset_in_descriptors_from_table_start: 0,
                            flags: 0x2, // DATA_VOLATILE
                        },
                        RootDescriptorRange {
                            range_type: RootDescriptorType::Uav,
                            num_descriptors: 2,
                            base_shader_register: 0,
                            register_space: 0,
                            offset_in_descriptors_from_table_start: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
                            flags: 0x2,
                        },
                    ],
                    visibility: 0,
                },
            ],
            static_samplers: vec![sample_static_sampler(0, 0), sample_static_sampler(3, 0)],
            flags: 0x1,
        };

        // v1.1 raw + DXBC wrapped preserve flags
        let raw_v11 = serialize_v1_1_rts0(&layout);
        assert_eq!(parse_serialized_root_signature(&raw_v11).unwrap(), layout);
        let dxbc_v11 = wrap_dxbc_rts0(&raw_v11);
        assert_eq!(parse_serialized_root_signature(&dxbc_v11).unwrap(), layout);

        // v1.0 drops v1.1 flags to 0
        let raw_v10 = serialize_v1_rts0(&layout);
        let parsed_v10 = parse_serialized_root_signature(&raw_v10).unwrap();
        assert_eq!(parsed_v10.params.len(), 3);
        assert_eq!(parsed_v10.static_samplers, layout.static_samplers);
    }

    #[test]
    fn argument_table_slot_plan_partition_and_bounds_rejection() {
        // Valid 16 root params (buffers 0..=15), textures up to 127, samplers up to 15, VBs 0..=14 -> 16..=30
        let valid_layout = RootSignatureLayout {
            params: vec![
                RootParameter::Constants32Bit {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 4,
                    visibility: 0,
                },
                RootParameter::Descriptor {
                    kind: RootDescriptorType::Cbv,
                    shader_register: 1,
                    register_space: 0,
                    flags: 0,
                    visibility: 0,
                },
                RootParameter::DescriptorTable {
                    ranges: vec![
                        RootDescriptorRange {
                            range_type: RootDescriptorType::Srv,
                            num_descriptors: 128,
                            base_shader_register: 0,
                            register_space: 0,
                            offset_in_descriptors_from_table_start: 0,
                            flags: 0,
                        },
                    ],
                    visibility: 0,
                },
                RootParameter::DescriptorTable {
                    ranges: vec![RootDescriptorRange {
                        range_type: RootDescriptorType::Sampler,
                        num_descriptors: 16,
                        base_shader_register: 0,
                        register_space: 0,
                        offset_in_descriptors_from_table_start: 0,
                        flags: 0,
                    }],
                    visibility: 0,
                },
            ],
            static_samplers: vec![sample_static_sampler(15, 1)],
            flags: 0,
        };

        let plan = ArgumentTableSlotPlan::from_layout(&valid_layout).unwrap();
        assert_eq!(plan.root_buffer_slot(0).unwrap(), 0);
        assert_eq!(plan.root_buffer_slot(1).unwrap(), 1);
        assert_eq!(plan.root_buffer_slot(2).unwrap(), 2);
        assert_eq!(plan.root_buffer_slot(3).unwrap(), 3);
        assert_eq!(plan.top_level_arg_buffer_slot, Some(4));
        assert_eq!(plan.total_dword_cost, 8);
        let ranges = plan.descriptor_table_ranges(2).unwrap();
        assert_eq!(ranges[0].offset_in_descriptors, 0);
        let samp_ranges = plan.descriptor_table_ranges(3).unwrap();
        assert_eq!(samp_ranges[0].offset_in_descriptors, 0);

        // Mixing Sampler and SRV in the same descriptor table violates D3D12 spec -> rejected
        let mixed_table = RootSignatureLayout {
            params: vec![RootParameter::DescriptorTable {
                ranges: vec![
                    RootDescriptorRange {
                        range_type: RootDescriptorType::Srv,
                        num_descriptors: 1,
                        base_shader_register: 0,
                        register_space: 0,
                        offset_in_descriptors_from_table_start: 0,
                        flags: 0,
                    },
                    RootDescriptorRange {
                        range_type: RootDescriptorType::Sampler,
                        num_descriptors: 1,
                        base_shader_register: 0,
                        register_space: 0,
                        offset_in_descriptors_from_table_start: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
                        flags: 0,
                    },
                ],
                visibility: 0,
            }],
            static_samplers: Vec::new(),
            flags: 0,
        };
        assert!(matches!(
            ArgumentTableSlotPlan::from_layout(&mixed_table),
            Err(Mt4Error::InvalidArg(_))
        ));

        assert_eq!(ArgumentTableSlotPlan::vertex_buffer_slot(0).unwrap(), 16);
        assert_eq!(ArgumentTableSlotPlan::vertex_buffer_slot(14).unwrap(), 30);
        assert!(matches!(
            ArgumentTableSlotPlan::vertex_buffer_slot(15),
            Err(Mt4Error::InvalidArg(_))
        ));
        assert_eq!(ArgumentTableSlotPlan::texture_slot(127).unwrap(), 127);
        assert!(matches!(
            ArgumentTableSlotPlan::texture_slot(128),
            Err(Mt4Error::InvalidArg(_))
        ));
        assert_eq!(ArgumentTableSlotPlan::sampler_slot(15).unwrap(), 15);
        assert!(matches!(
            ArgumentTableSlotPlan::sampler_slot(16),
            Err(Mt4Error::InvalidArg(_))
        ));

        // 33 root descriptors = 66 DWORDs > 64 DWORD D3D12 limit -> rejected
        let too_many_dwords = RootSignatureLayout {
            params: (0..33)
                .map(|i| RootParameter::Descriptor {
                    kind: RootDescriptorType::Cbv,
                    shader_register: i,
                    register_space: 0,
                    flags: 0,
                    visibility: 0,
                })
                .collect(),
            static_samplers: Vec::new(),
            flags: 0,
        };
        assert!(matches!(
            ArgumentTableSlotPlan::from_layout(&too_many_dwords),
            Err(Mt4Error::InvalidArg(_))
        ));

        // Bindless large texture and unbounded sampler tables are accepted (24B bindless tables)
        let bindless_tables = RootSignatureLayout {
            params: vec![
                RootParameter::DescriptorTable {
                    ranges: vec![RootDescriptorRange {
                        range_type: RootDescriptorType::Srv,
                        num_descriptors: 1024,
                        base_shader_register: 0,
                        register_space: 0,
                        offset_in_descriptors_from_table_start: 0,
                        flags: 0,
                    }],
                    visibility: 0,
                },
                RootParameter::DescriptorTable {
                    ranges: vec![RootDescriptorRange {
                        range_type: RootDescriptorType::Sampler,
                        num_descriptors: u32::MAX,
                        base_shader_register: 0,
                        register_space: 0,
                        offset_in_descriptors_from_table_start: 0,
                        flags: 0,
                    }],
                    visibility: 0,
                },
            ],
            static_samplers: Vec::new(),
            flags: 0,
        };
        assert!(ArgumentTableSlotPlan::from_layout(&bindless_tables).is_ok());

        // Static sampler register 16 -> rejected
        let static_samp_overflow = RootSignatureLayout {
            params: Vec::new(),
            static_samplers: vec![sample_static_sampler(16, 0)],
            flags: 0,
        };
        assert!(matches!(
            ArgumentTableSlotPlan::from_layout(&static_samp_overflow),
            Err(Mt4Error::InvalidArg(_))
        ));

        // Verify RootSignatureState rejects invalid slot layout during creation
        let dev = Mt4Device::create_system_default().unwrap();
        assert!(matches!(
            RootSignatureState::from_layout(&dev, static_samp_overflow),
            Err(Mt4Error::InvalidArg(_))
        ));
    }

    #[test]
    fn parse_rejects_malformed_and_truncated_rts0() {
        assert!(parse_serialized_root_signature(&[]).is_err());
        assert!(parse_serialized_root_signature(b"DXBC\x00\x00").is_err());
        let bad_ver = [99u32, 0, 24, 0, 24, 0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        assert!(parse_serialized_root_signature(&bad_ver).is_err());
    }

    #[test]
    fn register_overlap_validation_and_v1_2_static_sampler_parsing() {
        // Overlapping CBV at b0 space 0 with overlapping visibility -> rejected
        let overlap = RootSignatureLayout {
            params: vec![
                RootParameter::Constants32Bit {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 4,
                    visibility: 0, // ALL
                },
                RootParameter::Descriptor {
                    kind: RootDescriptorType::Cbv,
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    visibility: 1, // VERTEX
                },
            ],
            static_samplers: Vec::new(),
            flags: 0,
        };
        assert!(matches!(
            ArgumentTableSlotPlan::from_layout(&overlap),
            Err(Mt4Error::InvalidArg(_))
        ));

        // Same b0 space 0 with disjoint visibilities (VERTEX=1 vs PIXEL=5) -> allowed
        let disjoint_vis = RootSignatureLayout {
            params: vec![
                RootParameter::Constants32Bit {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 4,
                    visibility: 1,
                },
                RootParameter::Descriptor {
                    kind: RootDescriptorType::Cbv,
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    visibility: 5,
                },
            ],
            static_samplers: Vec::new(),
            flags: 0,
        };
        assert!(ArgumentTableSlotPlan::from_layout(&disjoint_vis).is_ok());

        // CBV register overflow (base=u32::MAX, count=2) -> rejected
        let cbv_ovf = RootSignatureLayout {
            params: vec![RootParameter::DescriptorTable {
                ranges: vec![RootDescriptorRange {
                    range_type: RootDescriptorType::Cbv,
                    num_descriptors: 2,
                    base_shader_register: u32::MAX,
                    register_space: 0,
                    offset_in_descriptors_from_table_start: 0,
                    flags: 0,
                }],
                visibility: 0,
            }],
            static_samplers: Vec::new(),
            flags: 0,
        };
        assert!(matches!(
            ArgumentTableSlotPlan::from_layout(&cbv_ovf),
            Err(Mt4Error::InvalidArg(_))
        ));

        // Minimal v1.2 (version=3) root signature with 1x 56-byte static sampler
        let mut rts = Vec::new();
        for w in [3u32, 0, 24, 1, 24, 0] {
            rts.extend_from_slice(&w.to_le_bytes());
        }
        // 14 u32 words = 56 bytes (D3D12_STATIC_SAMPLER_DESC1)
        let mut samp = [0u32; 14];
        samp[5] = 1; // max_anisotropy
        samp[10] = 3; // shader_register s3
        samp[11] = 2; // register_space 2
        samp[12] = 5; // PIXEL visibility
        samp[13] = 0; // Flags
        for w in samp {
            rts.extend_from_slice(&w.to_le_bytes());
        }
        let parsed = parse_serialized_root_signature(&rts).expect("parse RS v1.2");
        assert_eq!(parsed.static_samplers.len(), 1);
        assert_eq!(parsed.static_samplers[0].shader_register, 3);
        assert_eq!(parsed.static_samplers[0].register_space, 2);
        assert_eq!(parsed.static_samplers[0].shader_visibility, 5);
    }
}
