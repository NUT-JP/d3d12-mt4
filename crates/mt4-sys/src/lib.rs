//! Raw C-ABI FFI bindings to the Objective-C Metal 4 bridge (`objc/mt4_bridge.m`).

#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_void};

pub type Mt4Obj = *mut c_void;

// MTLStages bitflags
pub const MT4_STAGE_VERTEX: u64 = 1 << 0;
pub const MT4_STAGE_FRAGMENT: u64 = 1 << 1;
pub const MT4_STAGE_TILE: u64 = 1 << 2;
pub const MT4_STAGE_OBJECT: u64 = 1 << 3;
pub const MT4_STAGE_MESH: u64 = 1 << 4;
pub const MT4_STAGE_RESOURCE_STATE: u64 = 1 << 26;
pub const MT4_STAGE_DISPATCH: u64 = 1 << 27;
pub const MT4_STAGE_BLIT: u64 = 1 << 28;
pub const MT4_STAGE_ACCEL_STRUCT: u64 = 1 << 29;
pub const MT4_STAGE_MACHINE_LEARNING: u64 = 1 << 30;

// MTLRenderStages bitflags
pub const MT4_RENDER_STAGE_VERTEX: u32 = 1 << 0;
pub const MT4_RENDER_STAGE_FRAGMENT: u32 = 1 << 1;
pub const MT4_RENDER_STAGE_TILE: u32 = 1 << 2;
pub const MT4_RENDER_STAGE_OBJECT: u32 = 1 << 3;
pub const MT4_RENDER_STAGE_MESH: u32 = 1 << 4;

// MTL4VisibilityOptions
pub const MT4_VISIBILITY_NONE: u32 = 0;
pub const MT4_VISIBILITY_DEVICE: u32 = 1 << 0;
pub const MT4_VISIBILITY_RESOURCE_ALIAS: u32 = 1 << 1;

// MTL4RenderEncoderOptions
pub const MT4_RENDER_ENCODER_NONE: u32 = 0;
pub const MT4_RENDER_ENCODER_SUSPENDING: u32 = 1 << 0;
pub const MT4_RENDER_ENCODER_RESUMING: u32 = 1 << 1;

// MTL4PipelineDataSetSerializerConfiguration
pub const MT4_SERIALIZER_CAPTURE_DESCRIPTORS: u32 = 1 << 0;
pub const MT4_SERIALIZER_CAPTURE_BINARIES: u32 = 1 << 1;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Mt4Origin {
    pub x: u64,
    pub y: u64,
    pub z: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Mt4Size {
    pub width: u64,
    pub height: u64,
    pub depth: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Mt4Viewport {
    pub origin_x: f64,
    pub origin_y: f64,
    pub width: f64,
    pub height: f64,
    pub z_near: f64,
    pub z_far: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Mt4ScissorRect {
    pub x: u64,
    pub y: u64,
    pub width: u64,
    pub height: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Mt4HeapDesc {
    pub size: u64,
    pub storage_mode: u32,
    pub cpu_cache_mode: u32,
    pub hazard_tracking_mode: u32,
    pub heap_type: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Mt4SizeAndAlign {
    pub size: u64,
    pub align: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Mt4TextureDesc {
    pub texture_type: u32,
    pub pixel_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mipmap_level_count: u32,
    pub sample_count: u32,
    pub array_length: u32,
    pub storage_mode: u32,
    pub usage: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Mt4SamplerDesc {
    pub min_filter: u32,
    pub mag_filter: u32,
    pub mip_filter: u32,
    pub s_address_mode: u32,
    pub t_address_mode: u32,
    pub r_address_mode: u32,
    pub max_anisotropy: u32,
    pub compare_function: u32,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub border_color: u32,
    pub support_argument_buffers: bool,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Mt4StencilOpDesc {
    pub stencil_compare_function: u32,
    pub stencil_failure_operation: u32,
    pub depth_failure_operation: u32,
    pub depth_stencil_pass_operation: u32,
    pub read_mask: u32,
    pub write_mask: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Mt4DepthStencilDesc {
    pub depth_compare_function: u32,
    pub depth_write_enabled: bool,
    pub stencil_enabled: bool,
    pub front_face: Mt4StencilOpDesc,
    pub back_face: Mt4StencilOpDesc,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Mt4ColorAttachmentDesc {
    pub texture: Mt4Obj,
    pub level: u32,
    pub slice: u32,
    pub depth_plane: u32,
    pub load_action: u32,
    pub store_action: u32,
    pub clear_color: [f64; 4],
}

impl Default for Mt4ColorAttachmentDesc {
    fn default() -> Self {
        Self {
            texture: core::ptr::null_mut(),
            level: 0,
            slice: 0,
            depth_plane: 0,
            load_action: 0,
            store_action: 0,
            clear_color: [0.0; 4],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Mt4DepthAttachmentDesc {
    pub texture: Mt4Obj,
    pub level: u32,
    pub slice: u32,
    pub depth_plane: u32,
    pub load_action: u32,
    pub store_action: u32,
    pub clear_depth: f64,
}

impl Default for Mt4DepthAttachmentDesc {
    fn default() -> Self {
        Self {
            texture: core::ptr::null_mut(),
            level: 0,
            slice: 0,
            depth_plane: 0,
            load_action: 0,
            store_action: 0,
            clear_depth: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Mt4StencilAttachmentDesc {
    pub texture: Mt4Obj,
    pub level: u32,
    pub slice: u32,
    pub depth_plane: u32,
    pub load_action: u32,
    pub store_action: u32,
    pub clear_stencil: u32,
}

impl Default for Mt4StencilAttachmentDesc {
    fn default() -> Self {
        Self {
            texture: core::ptr::null_mut(),
            level: 0,
            slice: 0,
            depth_plane: 0,
            load_action: 0,
            store_action: 0,
            clear_stencil: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Mt4RenderPassDesc {
    pub color_attachments: [Mt4ColorAttachmentDesc; 8],
    pub color_attachment_count: u32,
    pub has_depth_attachment: bool,
    pub depth_attachment: Mt4DepthAttachmentDesc,
    pub has_stencil_attachment: bool,
    pub stencil_attachment: Mt4StencilAttachmentDesc,
    pub render_target_width: u32,
    pub render_target_height: u32,
    pub render_target_array_length: u32,
    pub default_raster_sample_count: u32,
    pub visibility_result_buffer: Mt4Obj,
    pub visibility_result_type: u32,
    pub support_color_attachment_mapping: bool,
}

impl Default for Mt4RenderPassDesc {
    fn default() -> Self {
        Self {
            color_attachments: [Mt4ColorAttachmentDesc::default(); 8],
            color_attachment_count: 0,
            has_depth_attachment: false,
            depth_attachment: Mt4DepthAttachmentDesc::default(),
            has_stencil_attachment: false,
            stencil_attachment: Mt4StencilAttachmentDesc::default(),
            render_target_width: 0,
            render_target_height: 0,
            render_target_array_length: 0,
            default_raster_sample_count: 0,
            visibility_result_buffer: core::ptr::null_mut(),
            visibility_result_type: 0,
            support_color_attachment_mapping: false,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Mt4ArgumentTableDesc {
    pub max_buffer_bind_count: u32,
    pub max_texture_bind_count: u32,
    pub max_sampler_state_bind_count: u32,
    pub initialize_bindings: bool,
    pub support_attribute_strides: bool,
    pub label: *const c_char,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Mt4RenderColorAttachmentDesc {
    pub pixel_format: u32,
    pub blending_enabled: bool,
    pub source_rgb_blend_factor: u32,
    pub destination_rgb_blend_factor: u32,
    pub rgb_blend_operation: u32,
    pub source_alpha_blend_factor: u32,
    pub destination_alpha_blend_factor: u32,
    pub alpha_blend_operation: u32,
    pub write_mask: u32,
}

impl Default for Mt4RenderColorAttachmentDesc {
    fn default() -> Self {
        Self {
            pixel_format: 0,
            blending_enabled: false,
            source_rgb_blend_factor: 1,       // MTLBlendFactorOne
            destination_rgb_blend_factor: 0,  // MTLBlendFactorZero
            rgb_blend_operation: 0,           // MTLBlendOperationAdd
            source_alpha_blend_factor: 1,     // MTLBlendFactorOne
            destination_alpha_blend_factor: 0,// MTLBlendFactorZero
            alpha_blend_operation: 0,         // MTLBlendOperationAdd
            write_mask: 0xf,                  // MTLColorWriteMaskAll
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Mt4VertexAttributeDesc {
    pub format: u32,
    pub offset: u32,
    pub buffer_index: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Mt4VertexBufferLayoutDesc {
    pub buffer_index: u32,
    pub stride: u32,
    pub step_function: u32,
    pub step_rate: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Mt4RenderPipelineDesc {
    pub vertex_library: Mt4Obj,
    pub vertex_function_name: *const c_char,
    pub fragment_library: Mt4Obj,
    pub fragment_function_name: *const c_char,
    pub color_attachments: [Mt4RenderColorAttachmentDesc; 8],
    pub color_attachment_count: u32,
    pub raster_sample_count: u32,
    pub rasterization_enabled: bool,
    pub input_primitive_topology: u32,
    pub vertex_attributes: *const Mt4VertexAttributeDesc,
    pub vertex_attribute_count: u32,
    pub vertex_layouts: *const Mt4VertexBufferLayoutDesc,
    pub vertex_layout_count: u32,
    pub label: *const c_char,
}

extern "C" {
    pub fn mt4_retain(obj: Mt4Obj) -> Mt4Obj;
    pub fn mt4_release(obj: Mt4Obj);

    pub fn mt4_create_system_default_device() -> Mt4Obj;
    pub fn mt4_device_supports_metal4(device: Mt4Obj) -> bool;
    pub fn mt4_device_name(device: Mt4Obj, buf: *mut c_char, cap: usize) -> usize;
    pub fn mt4_device_recommended_max_working_set_size(device: Mt4Obj) -> u64;
    pub fn mt4_device_registry_id(device: Mt4Obj) -> u64;
    pub fn mt4_device_max_buffer_length(device: Mt4Obj) -> u64;

    pub fn mt4_device_new_buffer(device: Mt4Obj, length: u64, options: u32) -> Mt4Obj;
    pub fn mt4_device_new_buffer_with_bytes(
        device: Mt4Obj,
        bytes: *const c_void,
        length: u64,
        options: u32,
    ) -> Mt4Obj;
    pub fn mt4_buffer_gpu_address(buffer: Mt4Obj) -> u64;
    pub fn mt4_buffer_contents(buffer: Mt4Obj) -> *mut c_void;
    pub fn mt4_buffer_length(buffer: Mt4Obj) -> u64;
    pub fn mt4_buffer_new_texture_buffer(
        buffer: Mt4Obj,
        pixel_format: u32,
        width: u32,
        offset: u64,
        bytes_per_row: u32,
        usage: u32,
    ) -> Mt4Obj;

    pub fn mt4_device_heap_buffer_size_and_align(
        device: Mt4Obj,
        length: u64,
        options: u32,
    ) -> Mt4SizeAndAlign;
    pub fn mt4_device_heap_texture_size_and_align(
        device: Mt4Obj,
        desc: *const Mt4TextureDesc,
    ) -> Mt4SizeAndAlign;
    pub fn mt4_device_new_heap(device: Mt4Obj, desc: *const Mt4HeapDesc) -> Mt4Obj;
    pub fn mt4_heap_size(heap: Mt4Obj) -> u64;
    pub fn mt4_heap_used_size(heap: Mt4Obj) -> u64;
    pub fn mt4_heap_type(heap: Mt4Obj) -> u32;
    pub fn mt4_heap_storage_mode(heap: Mt4Obj) -> u32;
    pub fn mt4_heap_new_buffer(heap: Mt4Obj, length: u64, options: u32) -> Mt4Obj;
    pub fn mt4_heap_new_buffer_at_offset(
        heap: Mt4Obj,
        length: u64,
        options: u32,
        offset: u64,
    ) -> Mt4Obj;
    pub fn mt4_heap_new_texture(heap: Mt4Obj, desc: *const Mt4TextureDesc) -> Mt4Obj;
    pub fn mt4_heap_new_texture_at_offset(
        heap: Mt4Obj,
        desc: *const Mt4TextureDesc,
        offset: u64,
    ) -> Mt4Obj;

    pub fn mt4_device_new_texture(device: Mt4Obj, desc: *const Mt4TextureDesc) -> Mt4Obj;
    pub fn mt4_texture_new_view(
        texture: Mt4Obj,
        pixel_format: u32,
        texture_type: u32,
        mip_start: u32,
        mip_count: u32,
        slice_start: u32,
        slice_count: u32,
    ) -> Mt4Obj;
    pub fn mt4_texture_new_view_swizzled(
        texture: Mt4Obj,
        pixel_format: u32,
        texture_type: u32,
        mip_start: u32,
        mip_count: u32,
        slice_start: u32,
        slice_count: u32,
        swizzle_r: u8,
        swizzle_g: u8,
        swizzle_b: u8,
        swizzle_a: u8,
    ) -> Mt4Obj;
    pub fn mt4_texture_gpu_resource_id(texture: Mt4Obj) -> u64;
    pub fn mt4_texture_width(texture: Mt4Obj) -> u32;
    pub fn mt4_texture_height(texture: Mt4Obj) -> u32;
    pub fn mt4_texture_depth(texture: Mt4Obj) -> u32;
    pub fn mt4_texture_pixel_format(texture: Mt4Obj) -> u32;

    pub fn mt4_device_new_sampler_state(device: Mt4Obj, desc: *const Mt4SamplerDesc) -> Mt4Obj;
    pub fn mt4_sampler_gpu_resource_id(sampler: Mt4Obj) -> u64;

    pub fn mt4_device_new_depth_stencil_state(
        device: Mt4Obj,
        desc: *const Mt4DepthStencilDesc,
    ) -> Mt4Obj;

    pub fn mt4_device_new_library_with_source(
        device: Mt4Obj,
        source: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> Mt4Obj;
    pub fn mt4_device_new_library_with_data(
        device: Mt4Obj,
        bytes: *const c_void,
        len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> Mt4Obj;

    pub fn mt4_device_new_shared_event(device: Mt4Obj) -> Mt4Obj;
    pub fn mt4_shared_event_signaled_value(event: Mt4Obj) -> u64;
    pub fn mt4_shared_event_set_signaled_value(event: Mt4Obj, value: u64);
    pub fn mt4_shared_event_wait(event: Mt4Obj, value: u64, timeout_ms: u64) -> bool;
    pub fn mt4_shared_event_notify(
        event: Mt4Obj,
        value: u64,
        cb: unsafe extern "C" fn(*mut c_void, u64),
        ctx: *mut c_void,
    );
    pub fn mt4_device_new_fence(device: Mt4Obj) -> Mt4Obj;

    pub fn mt4_device_new_residency_set(
        device: Mt4Obj,
        initial_capacity: u32,
        label: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> Mt4Obj;
    pub fn mt4_residency_set_add_allocations(set: Mt4Obj, allocs: *const Mt4Obj, count: usize);
    pub fn mt4_residency_set_remove_allocations(set: Mt4Obj, allocs: *const Mt4Obj, count: usize);
    pub fn mt4_residency_set_commit(set: Mt4Obj);
    pub fn mt4_residency_set_request_residency(set: Mt4Obj);
    pub fn mt4_residency_set_end_residency(set: Mt4Obj);
    pub fn mt4_residency_set_allocation_count(set: Mt4Obj) -> u64;
    pub fn mt4_residency_set_allocated_size(set: Mt4Obj) -> u64;

    pub fn mt4_device_new_command_allocator(
        device: Mt4Obj,
        label: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> Mt4Obj;
    pub fn mt4_command_allocator_allocated_size(alloc: Mt4Obj) -> u64;
    pub fn mt4_command_allocator_reset(alloc: Mt4Obj);

    pub fn mt4_device_new_command_buffer(device: Mt4Obj) -> Mt4Obj;
    pub fn mt4_command_buffer_begin(cmd_buf: Mt4Obj, alloc: Mt4Obj);
    pub fn mt4_command_buffer_end(cmd_buf: Mt4Obj);
    pub fn mt4_command_buffer_use_residency_set(cmd_buf: Mt4Obj, set: Mt4Obj);
    pub fn mt4_command_buffer_use_residency_sets(cmd_buf: Mt4Obj, sets: *const Mt4Obj, count: usize);
    pub fn mt4_command_buffer_render_encoder(
        cmd_buf: Mt4Obj,
        desc: *const Mt4RenderPassDesc,
        options: u32,
    ) -> Mt4Obj;
    pub fn mt4_command_buffer_resolve_texture(
        cmd_buf: Mt4Obj,
        src_tex: Mt4Obj,
        src_level: u32,
        src_slice: u32,
        dst_tex: Mt4Obj,
        dst_level: u32,
        dst_slice: u32,
    ) -> bool;
    pub fn mt4_command_buffer_compute_encoder(cmd_buf: Mt4Obj) -> Mt4Obj;
    pub fn mt4_command_buffer_write_timestamp(cmd_buf: Mt4Obj, counter_heap: Mt4Obj, index: u32);
    pub fn mt4_command_buffer_resolve_counter_heap(
        cmd_buf: Mt4Obj,
        counter_heap: Mt4Obj,
        start_index: u32,
        count: u32,
        dst_gpu_addr: u64,
        dst_len: u64,
        wait_fence: Mt4Obj,
        update_fence: Mt4Obj,
    );

    pub fn mt4_device_new_command_queue(
        device: Mt4Obj,
        label: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> Mt4Obj;
    pub fn mt4_command_queue_commit(queue: Mt4Obj, cmd_bufs: *const Mt4Obj, count: usize);
    pub fn mt4_command_queue_signal_event(queue: Mt4Obj, event: Mt4Obj, value: u64);
    pub fn mt4_command_queue_wait_for_event(queue: Mt4Obj, event: Mt4Obj, value: u64);
    pub fn mt4_command_queue_signal_drawable(queue: Mt4Obj, drawable: Mt4Obj);
    pub fn mt4_command_queue_wait_for_drawable(queue: Mt4Obj, drawable: Mt4Obj);
    pub fn mt4_command_queue_add_residency_set(queue: Mt4Obj, set: Mt4Obj);
    pub fn mt4_command_queue_remove_residency_set(queue: Mt4Obj, set: Mt4Obj);

    pub fn mt4_device_new_argument_table(
        device: Mt4Obj,
        desc: *const Mt4ArgumentTableDesc,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> Mt4Obj;
    pub fn mt4_argument_table_set_address(table: Mt4Obj, gpu_addr: u64, index: u32);
    pub fn mt4_argument_table_set_address_with_stride(
        table: Mt4Obj,
        gpu_addr: u64,
        stride: u32,
        index: u32,
    );
    pub fn mt4_argument_table_set_resource(table: Mt4Obj, resource_id: u64, buffer_index: u32);
    pub fn mt4_argument_table_set_texture(table: Mt4Obj, resource_id: u64, index: u32);
    pub fn mt4_argument_table_set_sampler_state(table: Mt4Obj, resource_id: u64, index: u32);

    pub fn mt4_encoder_barrier_after_queue_stages(
        encoder: Mt4Obj,
        after_queue_stages: u64,
        before_stages: u64,
        visibility_options: u32,
    );
    pub fn mt4_encoder_barrier_after_stages(
        encoder: Mt4Obj,
        after_stages: u64,
        before_queue_stages: u64,
        visibility_options: u32,
    );
    pub fn mt4_encoder_barrier_after_encoder_stages(
        encoder: Mt4Obj,
        after_encoder_stages: u64,
        before_encoder_stages: u64,
        visibility_options: u32,
    );
    pub fn mt4_encoder_update_fence(encoder: Mt4Obj, fence: Mt4Obj, after_encoder_stages: u64);
    pub fn mt4_encoder_wait_for_fence(encoder: Mt4Obj, fence: Mt4Obj, before_encoder_stages: u64);
    pub fn mt4_encoder_end_encoding(encoder: Mt4Obj);

    pub fn mt4_compute_encoder_stages(encoder: Mt4Obj) -> u64;
    pub fn mt4_compute_encoder_set_pipeline_state(encoder: Mt4Obj, pso: Mt4Obj);
    pub fn mt4_compute_encoder_set_argument_table(encoder: Mt4Obj, table: Mt4Obj);
    pub fn mt4_compute_encoder_set_threadgroup_memory_length(
        encoder: Mt4Obj,
        length: u32,
        index: u32,
    );
    pub fn mt4_compute_encoder_dispatch_threads(
        encoder: Mt4Obj,
        threads_per_grid: Mt4Size,
        threads_per_threadgroup: Mt4Size,
    );
    pub fn mt4_compute_encoder_dispatch_threadgroups(
        encoder: Mt4Obj,
        threadgroups_per_grid: Mt4Size,
        threads_per_threadgroup: Mt4Size,
    );
    pub fn mt4_compute_encoder_dispatch_threadgroups_indirect(
        encoder: Mt4Obj,
        indirect_gpu_addr: u64,
        threads_per_threadgroup: Mt4Size,
    );
    pub fn mt4_compute_encoder_copy_buffer_to_buffer(
        encoder: Mt4Obj,
        src: Mt4Obj,
        src_offset: u64,
        dst: Mt4Obj,
        dst_offset: u64,
        size: u64,
    );
    pub fn mt4_compute_encoder_copy_buffer_to_texture(
        encoder: Mt4Obj,
        src_buf: Mt4Obj,
        src_offset: u64,
        src_bytes_per_row: u32,
        src_bytes_per_image: u32,
        src_size: Mt4Size,
        dst_tex: Mt4Obj,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: Mt4Origin,
    );
    pub fn mt4_compute_encoder_copy_buffer_to_texture_options(
        encoder: Mt4Obj,
        src_buf: Mt4Obj,
        src_offset: u64,
        src_bytes_per_row: u32,
        src_bytes_per_image: u32,
        src_size: Mt4Size,
        dst_tex: Mt4Obj,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: Mt4Origin,
        blit_options: u32,
    );
    pub fn mt4_compute_encoder_copy_texture_to_buffer(
        encoder: Mt4Obj,
        src_tex: Mt4Obj,
        src_slice: u32,
        src_level: u32,
        src_origin: Mt4Origin,
        src_size: Mt4Size,
        dst_buf: Mt4Obj,
        dst_offset: u64,
        dst_bytes_per_row: u32,
        dst_bytes_per_image: u32,
    );
    pub fn mt4_compute_encoder_copy_texture_to_buffer_options(
        encoder: Mt4Obj,
        src_tex: Mt4Obj,
        src_slice: u32,
        src_level: u32,
        src_origin: Mt4Origin,
        src_size: Mt4Size,
        dst_buf: Mt4Obj,
        dst_offset: u64,
        dst_bytes_per_row: u32,
        dst_bytes_per_image: u32,
        blit_options: u32,
    );
    pub fn mt4_compute_encoder_copy_texture_to_texture(
        encoder: Mt4Obj,
        src_tex: Mt4Obj,
        src_slice: u32,
        src_level: u32,
        src_origin: Mt4Origin,
        src_size: Mt4Size,
        dst_tex: Mt4Obj,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: Mt4Origin,
    );
    pub fn mt4_compute_encoder_fill_buffer(
        encoder: Mt4Obj,
        buffer: Mt4Obj,
        offset: u64,
        length: u64,
        value: u8,
    );
    pub fn mt4_compute_encoder_write_timestamp(
        encoder: Mt4Obj,
        granularity: u32,
        counter_heap: Mt4Obj,
        index: u32,
    );

    pub fn mt4_render_encoder_set_pipeline_state(encoder: Mt4Obj, pso: Mt4Obj);
    pub fn mt4_render_encoder_set_argument_table(
        encoder: Mt4Obj,
        table: Mt4Obj,
        render_stages: u32,
    );
    pub fn mt4_render_encoder_set_viewport(encoder: Mt4Obj, vp: Mt4Viewport);
    pub fn mt4_render_encoder_set_viewports(encoder: Mt4Obj, vps: *const Mt4Viewport, count: u32);
    pub fn mt4_render_encoder_set_scissor_rect(encoder: Mt4Obj, rect: Mt4ScissorRect);
    pub fn mt4_render_encoder_set_scissor_rects(
        encoder: Mt4Obj,
        rects: *const Mt4ScissorRect,
        count: u32,
    );
    pub fn mt4_render_encoder_set_cull_mode(encoder: Mt4Obj, cull_mode: u32);
    pub fn mt4_render_encoder_set_front_facing_winding(encoder: Mt4Obj, winding: u32);
    pub fn mt4_render_encoder_set_depth_clip_mode(encoder: Mt4Obj, mode: u32);
    pub fn mt4_render_encoder_set_triangle_fill_mode(encoder: Mt4Obj, fill_mode: u32);
    pub fn mt4_render_encoder_set_depth_stencil_state(encoder: Mt4Obj, dss: Mt4Obj);
    pub fn mt4_render_encoder_set_stencil_reference_value(encoder: Mt4Obj, value: u32);
    pub fn mt4_render_encoder_set_blend_color(encoder: Mt4Obj, r: f32, g: f32, b: f32, a: f32);
    pub fn mt4_render_encoder_set_color_store_action(encoder: Mt4Obj, action: u32, index: u32);
    pub fn mt4_render_encoder_set_depth_store_action(encoder: Mt4Obj, action: u32);
    pub fn mt4_render_encoder_set_stencil_store_action(encoder: Mt4Obj, action: u32);
    pub fn mt4_render_encoder_set_visibility_result_mode(encoder: Mt4Obj, mode: u32, offset: u64);
    pub fn mt4_render_encoder_draw_primitives(
        encoder: Mt4Obj,
        prim_type: u32,
        vertex_start: u32,
        vertex_count: u32,
        instance_count: u32,
        base_instance: u32,
    );
    pub fn mt4_render_encoder_draw_indexed_primitives(
        encoder: Mt4Obj,
        prim_type: u32,
        index_count: u32,
        index_type: u32,
        index_buf_gpu_addr: u64,
        index_buf_len: u32,
        instance_count: u32,
        base_vertex: i32,
        base_instance: u32,
    );
    pub fn mt4_render_encoder_draw_primitives_indirect(
        encoder: Mt4Obj,
        prim_type: u32,
        indirect_gpu_addr: u64,
    );
    pub fn mt4_render_encoder_draw_indexed_primitives_indirect(
        encoder: Mt4Obj,
        prim_type: u32,
        index_type: u32,
        index_buf_gpu_addr: u64,
        index_buf_len: u32,
        indirect_gpu_addr: u64,
    );
    pub fn mt4_render_encoder_write_timestamp(
        encoder: Mt4Obj,
        granularity: u32,
        after_stage: u32,
        counter_heap: Mt4Obj,
        index: u32,
    );

    pub fn mt4_device_new_pipeline_data_set_serializer(device: Mt4Obj, config_flags: u32) -> Mt4Obj;
    pub fn mt4_pipeline_data_set_serializer_flush_to_file(
        serializer: Mt4Obj,
        path: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;
    pub fn mt4_device_new_archive_with_file(
        device: Mt4Obj,
        path: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> Mt4Obj;
    pub fn mt4_device_new_compiler(
        device: Mt4Obj,
        serializer_or_null: Mt4Obj,
        label: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> Mt4Obj;
    pub fn mt4_compiler_new_library_with_source(
        compiler: Mt4Obj,
        source: *const c_char,
        name: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> Mt4Obj;
    pub fn mt4_compiler_new_compute_pipeline(
        compiler: Mt4Obj,
        lib: Mt4Obj,
        func_name: *const c_char,
        lookup_archives: *const Mt4Obj,
        archive_count: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> Mt4Obj;
    pub fn mt4_compiler_new_render_pipeline(
        compiler: Mt4Obj,
        desc: *const Mt4RenderPipelineDesc,
        lookup_archives: *const Mt4Obj,
        archive_count: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> Mt4Obj;

    pub fn mt4_device_new_counter_heap(
        device: Mt4Obj,
        heap_type: u32,
        count: u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> Mt4Obj;
    pub fn mt4_device_size_of_counter_heap_entry(device: Mt4Obj, heap_type: u32) -> u64;
    pub fn mt4_counter_heap_resolve_range(
        heap: Mt4Obj,
        start: u32,
        count: u32,
        out_buf: *mut c_void,
        out_cap: usize,
    ) -> usize;

    pub fn mt4_metal_layer_configure(
        ca_metal_layer: *mut c_void,
        device: Mt4Obj,
        pixel_format: u32,
        width: u32,
        height: u32,
        framebuffer_only: bool,
        display_sync: bool,
    );
    pub fn mt4_metal_layer_next_drawable(ca_metal_layer: *mut c_void) -> Mt4Obj;
    pub fn mt4_metal_layer_residency_set(ca_metal_layer: *mut c_void) -> Mt4Obj;
    pub fn mt4_drawable_texture(drawable: Mt4Obj) -> Mt4Obj;
    pub fn mt4_drawable_present(drawable: Mt4Obj);
}
