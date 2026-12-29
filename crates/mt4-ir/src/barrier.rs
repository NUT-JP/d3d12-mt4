//! Metal 4 barrier types and D3D12 state/sync -> Metal 4 stage mapping.

use core::ops::{BitAnd, BitOr, BitOrAssign};

use mt4_wire::{BufferBarrierWire, GlobalBarrierWire, LegacyBarrierWire, TextureBarrierWire};

/// Metal 4 pipeline stages (`MTLStages` bitvalues, pure Safe Rust copy).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub struct Mt4Stages(pub u64);

impl Mt4Stages {
    pub const NONE: Self = Self(0);
    pub const VERTEX: Self = Self(1 << 0);
    pub const FRAGMENT: Self = Self(1 << 1);
    pub const TILE: Self = Self(1 << 2);
    pub const OBJECT: Self = Self(1 << 3);
    pub const MESH: Self = Self(1 << 4);
    pub const RESOURCE_STATE: Self = Self(1 << 26);
    pub const DISPATCH: Self = Self(1 << 27);
    pub const BLIT: Self = Self(1 << 28);
    pub const ACCEL_STRUCT: Self = Self(1 << 29);
    pub const MACHINE_LEARNING: Self = Self(1 << 30);

    pub const ALL_RENDER: Self =
        Self(Self::VERTEX.0 | Self::FRAGMENT.0 | Self::TILE.0 | Self::OBJECT.0 | Self::MESH.0);
    pub const ALL_COMPUTE: Self =
        Self(Self::DISPATCH.0 | Self::BLIT.0 | Self::ACCEL_STRUCT.0);
    pub const ALL: Self = Self(Self::ALL_RENDER.0 | Self::ALL_COMPUTE.0 | Self::RESOURCE_STATE.0);

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

impl BitOr for Mt4Stages {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Mt4Stages {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for Mt4Stages {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// Scope of a Metal 4 barrier.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BarrierScope {
    /// `barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:`
    IntraEncoder,
    /// `barrierAfterQueueStages:beforeStages:visibilityOptions:`
    AfterQueue,
    /// `barrierAfterStages:beforeQueueStages:visibilityOptions:`
    BeforeQueue,
}

/// Resolved Metal 4 stage + visibility barrier.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Mt4Barrier {
    pub scope: BarrierScope,
    pub after_stages: Mt4Stages,
    pub before_stages: Mt4Stages,
    pub visibility_device: bool,
}

// D3D12_RESOURCE_BARRIER_TYPE constants
pub const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: u32 = 0;
pub const D3D12_RESOURCE_BARRIER_TYPE_ALIASING: u32 = 1;
pub const D3D12_RESOURCE_BARRIER_TYPE_UAV: u32 = 2;

// D3D12_RESOURCE_BARRIER_FLAGS constants
pub const D3D12_RESOURCE_BARRIER_FLAG_NONE: u32 = 0x0;
pub const D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY: u32 = 0x1;
pub const D3D12_RESOURCE_BARRIER_FLAG_END_ONLY: u32 = 0x2;

// D3D12_RESOURCE_STATES bitflags
pub const D3D12_STATE_COMMON: u32 = 0x0;
pub const D3D12_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x1;
pub const D3D12_STATE_INDEX_BUFFER: u32 = 0x2;
pub const D3D12_STATE_RENDER_TARGET: u32 = 0x4;
pub const D3D12_STATE_UNORDERED_ACCESS: u32 = 0x8;
pub const D3D12_STATE_DEPTH_WRITE: u32 = 0x10;
pub const D3D12_STATE_DEPTH_READ: u32 = 0x20;
pub const D3D12_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
pub const D3D12_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x80;
pub const D3D12_STATE_STREAM_OUT: u32 = 0x100;
pub const D3D12_STATE_INDIRECT_ARGUMENT: u32 = 0x200;
pub const D3D12_STATE_COPY_DEST: u32 = 0x400;
pub const D3D12_STATE_COPY_SOURCE: u32 = 0x800;
pub const D3D12_STATE_RESOLVE_DEST: u32 = 0x1000;
pub const D3D12_STATE_RESOLVE_SOURCE: u32 = 0x2000;
pub const D3D12_STATE_RAYTRACING_AS: u32 = 0x40_0000;
pub const D3D12_STATE_SHADING_RATE_SOURCE: u32 = 0x100_0000;

const LEGACY_WRITE_STATES: u32 = D3D12_STATE_RENDER_TARGET
    | D3D12_STATE_UNORDERED_ACCESS
    | D3D12_STATE_DEPTH_WRITE
    | D3D12_STATE_STREAM_OUT
    | D3D12_STATE_COPY_DEST
    | D3D12_STATE_RESOLVE_DEST
    | D3D12_STATE_RAYTRACING_AS;

const LEGACY_READ_OR_UAV_STATES: u32 = D3D12_STATE_VERTEX_AND_CONSTANT_BUFFER
    | D3D12_STATE_INDEX_BUFFER
    | D3D12_STATE_UNORDERED_ACCESS
    | D3D12_STATE_DEPTH_READ
    | D3D12_STATE_NON_PIXEL_SHADER_RESOURCE
    | D3D12_STATE_PIXEL_SHADER_RESOURCE
    | D3D12_STATE_INDIRECT_ARGUMENT
    | D3D12_STATE_COPY_SOURCE
    | D3D12_STATE_RESOLVE_SOURCE
    | D3D12_STATE_RAYTRACING_AS
    | D3D12_STATE_SHADING_RATE_SOURCE;

/// Returns `true` if a legacy `state_after` can read, copy from, UAV-access, or present the resource.
#[inline]
pub fn legacy_state_is_potential_read(state_after: u32) -> bool {
    state_after == D3D12_STATE_COMMON || (state_after & LEGACY_READ_OR_UAV_STATES) != 0
}

/// Maps legacy `D3D12_RESOURCE_STATES` to `Mt4Stages`.
pub fn stages_from_legacy_state(state: u32) -> Mt4Stages {
    if state == 0 {
        // D3D12_RESOURCE_STATE_COMMON / PRESENT
        return Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE;
    }
    let mut s = Mt4Stages::NONE;
    if state & D3D12_STATE_VERTEX_AND_CONSTANT_BUFFER != 0 {
        s |= Mt4Stages::VERTEX | Mt4Stages::FRAGMENT | Mt4Stages::DISPATCH;
    }
    if state & D3D12_STATE_INDEX_BUFFER != 0 {
        s |= Mt4Stages::VERTEX | Mt4Stages::DISPATCH;
    }
    if state & (D3D12_STATE_RENDER_TARGET | D3D12_STATE_DEPTH_WRITE | D3D12_STATE_DEPTH_READ) != 0 {
        s |= Mt4Stages::VERTEX | Mt4Stages::FRAGMENT;
    }
    if state & D3D12_STATE_UNORDERED_ACCESS != 0 {
        s |= Mt4Stages::DISPATCH | Mt4Stages::FRAGMENT | Mt4Stages::VERTEX;
    }
    if state & D3D12_STATE_NON_PIXEL_SHADER_RESOURCE != 0 {
        s |= Mt4Stages::VERTEX | Mt4Stages::DISPATCH;
    }
    if state & D3D12_STATE_PIXEL_SHADER_RESOURCE != 0 {
        s |= Mt4Stages::FRAGMENT;
    }
    if state & D3D12_STATE_STREAM_OUT != 0 {
        s |= Mt4Stages::VERTEX | Mt4Stages::DISPATCH;
    }
    if state & D3D12_STATE_INDIRECT_ARGUMENT != 0 {
        s |= Mt4Stages::VERTEX | Mt4Stages::DISPATCH;
    }
    if state & (D3D12_STATE_COPY_DEST | D3D12_STATE_COPY_SOURCE) != 0 {
        s |= Mt4Stages::BLIT;
    }
    if state & (D3D12_STATE_RESOLVE_DEST | D3D12_STATE_RESOLVE_SOURCE) != 0 {
        // ResolveSubresource runs in a Metal render pass (MTLStoreActionMultisampleResolve).
        s |= Mt4Stages::FRAGMENT | Mt4Stages::BLIT;
    }
    if state & D3D12_STATE_RAYTRACING_AS != 0 {
        s |= Mt4Stages::ACCEL_STRUCT;
    }
    if state & D3D12_STATE_SHADING_RATE_SOURCE != 0 {
        s |= Mt4Stages::FRAGMENT;
    }
    if s.is_empty() {
        Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE
    } else {
        s
    }
}

#[inline]
fn legacy_needs_device_visibility(state_before: u32, state_after: u32) -> bool {
    state_before == D3D12_STATE_COMMON
        || state_after == D3D12_STATE_COMMON
        || (state_before & LEGACY_WRITE_STATES) != 0
        || (state_after & LEGACY_WRITE_STATES) != 0
}

// D3D12_BARRIER_SYNC bitflags (verified against d3d12.h)
pub const D3D12_BARRIER_SYNC_NONE: u32 = 0x0;
pub const D3D12_BARRIER_SYNC_ALL: u32 = 0x1;
pub const D3D12_BARRIER_SYNC_DRAW: u32 = 0x2;
pub const D3D12_BARRIER_SYNC_INDEX_INPUT: u32 = 0x4;
pub const D3D12_BARRIER_SYNC_VERTEX_SHADING: u32 = 0x8;
pub const D3D12_BARRIER_SYNC_PIXEL_SHADING: u32 = 0x10;
pub const D3D12_BARRIER_SYNC_DEPTH_STENCIL: u32 = 0x20;
pub const D3D12_BARRIER_SYNC_RENDER_TARGET: u32 = 0x40;
pub const D3D12_BARRIER_SYNC_COMPUTE_SHADING: u32 = 0x80;
pub const D3D12_BARRIER_SYNC_RAYTRACING: u32 = 0x100;
pub const D3D12_BARRIER_SYNC_COPY: u32 = 0x200;
pub const D3D12_BARRIER_SYNC_RESOLVE: u32 = 0x400;
pub const D3D12_BARRIER_SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub const D3D12_BARRIER_SYNC_ALL_SHADING: u32 = 0x1000;
pub const D3D12_BARRIER_SYNC_NON_PIXEL_SHADING: u32 = 0x2000;
pub const D3D12_BARRIER_SYNC_EMIT_RT_AS_POSTBUILD_INFO: u32 = 0x4000;
pub const D3D12_BARRIER_SYNC_CLEAR_UAV: u32 = 0x8000;
pub const D3D12_BARRIER_SYNC_BUILD_AS: u32 = 0x80_0000;
pub const D3D12_BARRIER_SYNC_COPY_AS: u32 = 0x100_0000;
pub const D3D12_BARRIER_SYNC_SPLIT: u32 = 0x8000_0000;

// D3D12_BARRIER_ACCESS bitflags (verified against d3d12.h)
pub const D3D12_BARRIER_ACCESS_COMMON: u32 = 0x0;
pub const D3D12_BARRIER_ACCESS_VERTEX_BUFFER: u32 = 0x1;
pub const D3D12_BARRIER_ACCESS_CONSTANT_BUFFER: u32 = 0x2;
pub const D3D12_BARRIER_ACCESS_INDEX_BUFFER: u32 = 0x4;
pub const D3D12_BARRIER_ACCESS_RENDER_TARGET: u32 = 0x8;
pub const D3D12_BARRIER_ACCESS_UNORDERED_ACCESS: u32 = 0x10;
pub const D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
pub const D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
pub const D3D12_BARRIER_ACCESS_SHADER_RESOURCE: u32 = 0x80;
pub const D3D12_BARRIER_ACCESS_STREAM_OUTPUT: u32 = 0x100;
pub const D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub const D3D12_BARRIER_ACCESS_COPY_DEST: u32 = 0x400;
pub const D3D12_BARRIER_ACCESS_COPY_SOURCE: u32 = 0x800;
pub const D3D12_BARRIER_ACCESS_RESOLVE_DEST: u32 = 0x1000;
pub const D3D12_BARRIER_ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
pub const D3D12_BARRIER_ACCESS_RT_AS_READ: u32 = 0x4000;
pub const D3D12_BARRIER_ACCESS_RT_AS_WRITE: u32 = 0x8000;
pub const D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE: u32 = 0x1_0000;
pub const D3D12_BARRIER_ACCESS_NO_ACCESS: u32 = 0x8000_0000;

// D3D12_BARRIER_LAYOUT values (verified against d3d12.h)
pub const D3D12_BARRIER_LAYOUT_UNDEFINED: u32 = 0xFFFF_FFFF;
pub const D3D12_BARRIER_LAYOUT_COMMON: u32 = 0x0;
pub const D3D12_BARRIER_LAYOUT_PRESENT: u32 = 0x0;
pub const D3D12_BARRIER_LAYOUT_GENERIC_READ: u32 = 0x1;
pub const D3D12_BARRIER_LAYOUT_RENDER_TARGET: u32 = 0x2;
pub const D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS: u32 = 0x3;
pub const D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE: u32 = 0x4;
pub const D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ: u32 = 0x5;
pub const D3D12_BARRIER_LAYOUT_SHADER_RESOURCE: u32 = 0x6;
pub const D3D12_BARRIER_LAYOUT_COPY_SOURCE: u32 = 0x7;
pub const D3D12_BARRIER_LAYOUT_COPY_DEST: u32 = 0x8;
pub const D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE: u32 = 0x9;
pub const D3D12_BARRIER_LAYOUT_RESOLVE_DEST: u32 = 0xa;
pub const D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE: u32 = 0xb;

pub const D3D12_TEXTURE_BARRIER_FLAG_NONE: u32 = 0x0;
pub const D3D12_TEXTURE_BARRIER_FLAG_DISCARD: u32 = 0x1;

const ENHANCED_WRITE_ACCESS: u32 = D3D12_BARRIER_ACCESS_RENDER_TARGET
    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
    | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE
    | D3D12_BARRIER_ACCESS_STREAM_OUTPUT
    | D3D12_BARRIER_ACCESS_COPY_DEST
    | D3D12_BARRIER_ACCESS_RESOLVE_DEST
    | D3D12_BARRIER_ACCESS_RT_AS_WRITE
    | 0x4_0000
    | 0x10_0000
    | 0x40_0000;

const ENHANCED_READ_OR_UAV_ACCESS: u32 = D3D12_BARRIER_ACCESS_VERTEX_BUFFER
    | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
    | D3D12_BARRIER_ACCESS_INDEX_BUFFER
    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
    | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ
    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
    | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
    | D3D12_BARRIER_ACCESS_COPY_SOURCE
    | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE
    | D3D12_BARRIER_ACCESS_RT_AS_READ
    | D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE;

#[inline]
pub fn enhanced_access_has_write(access: u32) -> bool {
    access != D3D12_BARRIER_ACCESS_NO_ACCESS
        && (access == D3D12_BARRIER_ACCESS_COMMON || (access & ENHANCED_WRITE_ACCESS) != 0)
}

#[inline]
pub fn enhanced_access_is_potential_read(access: u32) -> bool {
    access != D3D12_BARRIER_ACCESS_NO_ACCESS
        && (access == D3D12_BARRIER_ACCESS_COMMON || (access & ENHANCED_READ_OR_UAV_ACCESS) != 0)
}

#[inline]
pub fn enhanced_layout_is_potential_read(layout: u32) -> bool {
    matches!(
        layout,
        D3D12_BARRIER_LAYOUT_COMMON
            | D3D12_BARRIER_LAYOUT_GENERIC_READ
            | D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
            | D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ
            | D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
            | D3D12_BARRIER_LAYOUT_COPY_SOURCE
            | D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE
            | D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE
            | 0x12..=0x16
            | 0x18..=0x1c
            | 0x1e
    )
}

/// Maps `D3D12_BARRIER_SYNC` to `Mt4Stages`.
pub fn stages_from_barrier_sync(sync: u32) -> Mt4Stages {
    let real_sync = sync & !D3D12_BARRIER_SYNC_SPLIT;
    if real_sync == 0 {
        return Mt4Stages::NONE;
    }
    if real_sync & D3D12_BARRIER_SYNC_ALL != 0 {
        return Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE;
    }
    let mut s = Mt4Stages::NONE;
    if real_sync
        & (D3D12_BARRIER_SYNC_DRAW
            | D3D12_BARRIER_SYNC_INDEX_INPUT
            | D3D12_BARRIER_SYNC_VERTEX_SHADING)
        != 0
    {
        s |= Mt4Stages::VERTEX;
    }
    if real_sync
        & (D3D12_BARRIER_SYNC_DRAW
            | D3D12_BARRIER_SYNC_PIXEL_SHADING
            | D3D12_BARRIER_SYNC_DEPTH_STENCIL
            | D3D12_BARRIER_SYNC_RENDER_TARGET)
        != 0
    {
        s |= Mt4Stages::FRAGMENT;
    }
    if real_sync & D3D12_BARRIER_SYNC_COMPUTE_SHADING != 0 {
        s |= Mt4Stages::DISPATCH;
    }
    if real_sync & D3D12_BARRIER_SYNC_COPY != 0 {
        s |= Mt4Stages::BLIT;
    }
    if real_sync & D3D12_BARRIER_SYNC_RESOLVE != 0 {
        s |= Mt4Stages::FRAGMENT | Mt4Stages::BLIT;
    }
    if real_sync
        & (D3D12_BARRIER_SYNC_RAYTRACING | D3D12_BARRIER_SYNC_BUILD_AS | D3D12_BARRIER_SYNC_COPY_AS)
        != 0
    {
        s |= Mt4Stages::ACCEL_STRUCT;
    }
    if real_sync & D3D12_BARRIER_SYNC_EXECUTE_INDIRECT != 0 {
        s |= Mt4Stages::VERTEX | Mt4Stages::DISPATCH;
    }
    if real_sync & D3D12_BARRIER_SYNC_ALL_SHADING != 0 {
        s |= Mt4Stages::VERTEX | Mt4Stages::FRAGMENT | Mt4Stages::DISPATCH;
    }
    if real_sync & D3D12_BARRIER_SYNC_NON_PIXEL_SHADING != 0 {
        s |= Mt4Stages::VERTEX | Mt4Stages::DISPATCH;
    }
    if real_sync & D3D12_BARRIER_SYNC_EMIT_RT_AS_POSTBUILD_INFO != 0 {
        s |= Mt4Stages::ACCEL_STRUCT | Mt4Stages::DISPATCH;
    }
    if real_sync & D3D12_BARRIER_SYNC_CLEAR_UAV != 0 {
        s |= Mt4Stages::DISPATCH | Mt4Stages::BLIT;
    }
    s
}

/// Maps `D3D12_BARRIER_ACCESS` to `Mt4Stages`.
pub fn stages_from_barrier_access(access: u32) -> Mt4Stages {
    if access == D3D12_BARRIER_ACCESS_NO_ACCESS {
        return Mt4Stages::NONE;
    }
    if access == D3D12_BARRIER_ACCESS_COMMON {
        return Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE;
    }
    let mut s = Mt4Stages::NONE;
    if access
        & (D3D12_BARRIER_ACCESS_VERTEX_BUFFER
            | D3D12_BARRIER_ACCESS_INDEX_BUFFER
            | D3D12_BARRIER_ACCESS_STREAM_OUTPUT)
        != 0
    {
        s |= Mt4Stages::VERTEX | Mt4Stages::DISPATCH;
    }
    if access
        & (D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE)
        != 0
    {
        s |= Mt4Stages::VERTEX | Mt4Stages::FRAGMENT | Mt4Stages::DISPATCH;
    }
    if access
        & (D3D12_BARRIER_ACCESS_RENDER_TARGET
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ
            | D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE)
        != 0
    {
        s |= Mt4Stages::FRAGMENT;
    }
    if access & D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT != 0 {
        s |= Mt4Stages::VERTEX | Mt4Stages::DISPATCH;
    }
    if access & (D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_COPY_SOURCE) != 0 {
        s |= Mt4Stages::BLIT;
    }
    if access & (D3D12_BARRIER_ACCESS_RESOLVE_DEST | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE) != 0 {
        s |= Mt4Stages::FRAGMENT | Mt4Stages::BLIT;
    }
    if access & (D3D12_BARRIER_ACCESS_RT_AS_READ | D3D12_BARRIER_ACCESS_RT_AS_WRITE) != 0 {
        s |= Mt4Stages::ACCEL_STRUCT;
    }
    s
}

/// Maps `D3D12_BARRIER_LAYOUT` to `Mt4Stages`.
pub fn stages_from_barrier_layout(layout: u32) -> Mt4Stages {
    match layout {
        D3D12_BARRIER_LAYOUT_UNDEFINED => Mt4Stages::NONE,
        D3D12_BARRIER_LAYOUT_COMMON | 0x12 | 0x1e => Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
        D3D12_BARRIER_LAYOUT_GENERIC_READ | 0x13 => {
            Mt4Stages::VERTEX | Mt4Stages::FRAGMENT | Mt4Stages::DISPATCH | Mt4Stages::BLIT
        }
        D3D12_BARRIER_LAYOUT_RENDER_TARGET
        | D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE
        | D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ
        | D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE => Mt4Stages::FRAGMENT,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
        | D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
        | 0x14
        | 0x15 => Mt4Stages::VERTEX | Mt4Stages::FRAGMENT | Mt4Stages::DISPATCH,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE
        | D3D12_BARRIER_LAYOUT_COPY_DEST
        | 0x16
        | 0x17
        | 0x1c
        | 0x1d => Mt4Stages::BLIT,
        D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE | D3D12_BARRIER_LAYOUT_RESOLVE_DEST => {
            Mt4Stages::FRAGMENT | Mt4Stages::BLIT
        }
        0x18 | 0x19 => Mt4Stages::DISPATCH | Mt4Stages::BLIT,
        0x1a | 0x1b => Mt4Stages::DISPATCH,
        _ => Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
    }
}

/// Computes `(after_stages, before_stages, visibility_device)` for a legacy barrier.
pub fn resolve_legacy_barrier(b: &LegacyBarrierWire) -> (Mt4Stages, Mt4Stages, bool) {
    match b.kind {
        D3D12_RESOURCE_BARRIER_TYPE_UAV => (
            Mt4Stages::VERTEX | Mt4Stages::FRAGMENT | Mt4Stages::DISPATCH | Mt4Stages::BLIT,
            Mt4Stages::VERTEX | Mt4Stages::FRAGMENT | Mt4Stages::DISPATCH | Mt4Stages::BLIT,
            true,
        ),
        D3D12_RESOURCE_BARRIER_TYPE_ALIASING => (
            Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
            Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
            true,
        ),
        _ => {
            if b.state_before == b.state_after {
                return (Mt4Stages::NONE, Mt4Stages::NONE, false);
            }
            (
                stages_from_legacy_state(b.state_before),
                stages_from_legacy_state(b.state_after),
                legacy_needs_device_visibility(b.state_before, b.state_after),
            )
        }
    }
}

fn enhanced_entry_stages_and_vis(
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    layout_pair: Option<(u32, u32)>,
) -> (Mt4Stages, Mt4Stages, bool) {
    // Split barrier begin: defer synchronization until the matching split-barrier end.
    if sync_after == D3D12_BARRIER_SYNC_SPLIT {
        return (Mt4Stages::NONE, Mt4Stages::NONE, false);
    }
    // Split barrier end: synchronize prior GPU work against sync_after with device visibility.
    if sync_before == D3D12_BARRIER_SYNC_SPLIT {
        let mut before = stages_from_barrier_sync(sync_after);
        if before.is_empty() && access_after != D3D12_BARRIER_ACCESS_NO_ACCESS {
            before = stages_from_barrier_access(access_after);
        }
        if before.is_empty() {
            before = Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE;
        }
        return (Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE, before, true);
    }

    // Initial acquire from undefined / no-prior-work is a layout metadata no-op on Metal 4.
    if sync_before == D3D12_BARRIER_SYNC_NONE
        && (access_before == D3D12_BARRIER_ACCESS_NO_ACCESS
            || layout_pair.is_some_and(|(lb, _)| lb == D3D12_BARRIER_LAYOUT_UNDEFINED))
    {
        return (Mt4Stages::NONE, Mt4Stages::NONE, false);
    }

    let mut after = stages_from_barrier_sync(sync_before);
    if after.is_empty() && access_before != D3D12_BARRIER_ACCESS_NO_ACCESS {
        after = stages_from_barrier_access(access_before);
    }

    let mut before = stages_from_barrier_sync(sync_after);
    if before.is_empty() && access_after != D3D12_BARRIER_ACCESS_NO_ACCESS {
        before = stages_from_barrier_access(access_after);
    }

    if after.is_empty() && before.is_empty() {
        return (Mt4Stages::NONE, Mt4Stages::NONE, false);
    }

    let layout_changed_vis = layout_pair.is_some_and(|(lb, la)| {
        lb != la && lb != D3D12_BARRIER_LAYOUT_UNDEFINED && la != D3D12_BARRIER_LAYOUT_UNDEFINED
    });

    let vis = if access_before == D3D12_BARRIER_ACCESS_NO_ACCESS
        && access_after == D3D12_BARRIER_ACCESS_NO_ACCESS
    {
        false
    } else if !enhanced_access_has_write(access_before)
        && !enhanced_access_has_write(access_after)
        && !layout_changed_vis
    {
        // Pure Read-After-Read with no layout transition does not need cache flush.
        false
    } else {
        enhanced_access_has_write(access_before)
            || enhanced_access_has_write(access_after)
            || layout_changed_vis
    };

    (after, before, vis)
}

/// Computes `(after_stages, before_stages, visibility_device)` for enhanced barriers.
pub fn resolve_enhanced_barriers(
    global: &[GlobalBarrierWire],
    buffer: &[BufferBarrierWire],
    texture: &[TextureBarrierWire],
) -> (Mt4Stages, Mt4Stages, bool) {
    let mut after = Mt4Stages::NONE;
    let mut before = Mt4Stages::NONE;
    let mut vis = false;
    for g in global {
        let (a, b, v) =
            enhanced_entry_stages_and_vis(g.sync_before, g.sync_after, g.access_before, g.access_after, None);
        after |= a;
        before |= b;
        vis |= v;
    }
    for buf in buffer {
        let (a, b, v) = enhanced_entry_stages_and_vis(
            buf.sync_before,
            buf.sync_after,
            buf.access_before,
            buf.access_after,
            None,
        );
        after |= a;
        before |= b;
        vis |= v;
    }
    for t in texture {
        let (a, b, v) = enhanced_entry_stages_and_vis(
            t.sync_before,
            t.sync_after,
            t.access_before,
            t.access_after,
            Some((t.layout_before, t.layout_after)),
        );
        after |= a;
        before |= b;
        vis |= v;
    }
    (after, before, vis)
}
