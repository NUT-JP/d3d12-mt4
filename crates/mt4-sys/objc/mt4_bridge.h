#ifndef MT4_BRIDGE_H
#define MT4_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *Mt4Obj;

typedef struct Mt4Origin {
    uint64_t x;
    uint64_t y;
    uint64_t z;
} Mt4Origin;

typedef struct Mt4Size {
    uint64_t width;
    uint64_t height;
    uint64_t depth;
} Mt4Size;

typedef struct Mt4Viewport {
    double origin_x;
    double origin_y;
    double width;
    double height;
    double z_near;
    double z_far;
} Mt4Viewport;

typedef struct Mt4ScissorRect {
    uint64_t x;
    uint64_t y;
    uint64_t width;
    uint64_t height;
} Mt4ScissorRect;

/* Matches MTLStages bitmask values in <Metal/MTLCommandEncoder.h>. */
enum {
    MT4_STAGE_VERTEX = 1ULL << 0,
    MT4_STAGE_FRAGMENT = 1ULL << 1,
    MT4_STAGE_TILE = 1ULL << 2,
    MT4_STAGE_OBJECT = 1ULL << 3,
    MT4_STAGE_MESH = 1ULL << 4,
    MT4_STAGE_RESOURCE_STATE = 1ULL << 26,
    MT4_STAGE_DISPATCH = 1ULL << 27,
    MT4_STAGE_BLIT = 1ULL << 28,
    MT4_STAGE_ACCEL_STRUCT = 1ULL << 29,
    MT4_STAGE_MACHINE_LEARNING = 1ULL << 30,
};

/* Matches MTLRenderStages bitmask values. */
enum {
    MT4_RENDER_STAGE_VERTEX = 1u << 0,
    MT4_RENDER_STAGE_FRAGMENT = 1u << 1,
    MT4_RENDER_STAGE_TILE = 1u << 2,
    MT4_RENDER_STAGE_OBJECT = 1u << 3,
    MT4_RENDER_STAGE_MESH = 1u << 4,
};

/* Matches MTL4VisibilityOptions. */
enum {
    MT4_VISIBILITY_NONE = 0u,
    MT4_VISIBILITY_DEVICE = 1u << 0,
    MT4_VISIBILITY_RESOURCE_ALIAS = 1u << 1,
};

/* Matches MTL4RenderEncoderOptions. */
enum {
    MT4_RENDER_ENCODER_NONE = 0u,
    MT4_RENDER_ENCODER_SUSPENDING = 1u << 0,
    MT4_RENDER_ENCODER_RESUMING = 1u << 1,
};

/* Matches MTL4PipelineDataSetSerializerConfiguration. */
enum {
    MT4_SERIALIZER_CAPTURE_DESCRIPTORS = 1u << 0,
    MT4_SERIALIZER_CAPTURE_BINARIES = 1u << 1,
};

typedef struct Mt4HeapDesc {
    uint64_t size;
    uint32_t storage_mode;
    uint32_t cpu_cache_mode;
    uint32_t hazard_tracking_mode;
    uint32_t heap_type;
} Mt4HeapDesc;

typedef struct Mt4SizeAndAlign {
    uint64_t size;
    uint64_t align;
} Mt4SizeAndAlign;

typedef struct Mt4TextureDesc {
    uint32_t texture_type;
    uint32_t pixel_format;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t mipmap_level_count;
    uint32_t sample_count;
    uint32_t array_length;
    uint32_t storage_mode;
    uint32_t usage;
} Mt4TextureDesc;

typedef struct Mt4SamplerDesc {
    uint32_t min_filter;
    uint32_t mag_filter;
    uint32_t mip_filter;
    uint32_t s_address_mode;
    uint32_t t_address_mode;
    uint32_t r_address_mode;
    uint32_t max_anisotropy;
    uint32_t compare_function;
    float lod_min_clamp;
    float lod_max_clamp;
    uint32_t border_color;
    bool support_argument_buffers;
} Mt4SamplerDesc;

typedef struct Mt4StencilOpDesc {
    uint32_t stencil_compare_function;
    uint32_t stencil_failure_operation;
    uint32_t depth_failure_operation;
    uint32_t depth_stencil_pass_operation;
    uint32_t read_mask;
    uint32_t write_mask;
} Mt4StencilOpDesc;

typedef struct Mt4DepthStencilDesc {
    uint32_t depth_compare_function;
    bool depth_write_enabled;
    bool stencil_enabled;
    Mt4StencilOpDesc front_face;
    Mt4StencilOpDesc back_face;
} Mt4DepthStencilDesc;

typedef struct Mt4ColorAttachmentDesc {
    Mt4Obj texture;
    uint32_t level;
    uint32_t slice;
    uint32_t depth_plane;
    uint32_t load_action;
    uint32_t store_action;
    double clear_color[4];
} Mt4ColorAttachmentDesc;

typedef struct Mt4DepthAttachmentDesc {
    Mt4Obj texture;
    uint32_t level;
    uint32_t slice;
    uint32_t depth_plane;
    uint32_t load_action;
    uint32_t store_action;
    double clear_depth;
} Mt4DepthAttachmentDesc;

typedef struct Mt4StencilAttachmentDesc {
    Mt4Obj texture;
    uint32_t level;
    uint32_t slice;
    uint32_t depth_plane;
    uint32_t load_action;
    uint32_t store_action;
    uint32_t clear_stencil;
} Mt4StencilAttachmentDesc;

typedef struct Mt4RenderPassDesc {
    Mt4ColorAttachmentDesc color_attachments[8];
    uint32_t color_attachment_count;
    bool has_depth_attachment;
    Mt4DepthAttachmentDesc depth_attachment;
    bool has_stencil_attachment;
    Mt4StencilAttachmentDesc stencil_attachment;
    uint32_t render_target_width;
    uint32_t render_target_height;
    uint32_t render_target_array_length;
    uint32_t default_raster_sample_count;
    Mt4Obj visibility_result_buffer;
    uint32_t visibility_result_type;
    bool support_color_attachment_mapping;
} Mt4RenderPassDesc;

typedef struct Mt4ArgumentTableDesc {
    uint32_t max_buffer_bind_count;
    uint32_t max_texture_bind_count;
    uint32_t max_sampler_state_bind_count;
    bool initialize_bindings;
    bool support_attribute_strides;
    const char *label;
} Mt4ArgumentTableDesc;

typedef struct Mt4RenderColorAttachmentDesc {
    uint32_t pixel_format;
    bool blending_enabled;
    uint32_t source_rgb_blend_factor;
    uint32_t destination_rgb_blend_factor;
    uint32_t rgb_blend_operation;
    uint32_t source_alpha_blend_factor;
    uint32_t destination_alpha_blend_factor;
    uint32_t alpha_blend_operation;
    uint32_t write_mask;
} Mt4RenderColorAttachmentDesc;

typedef struct Mt4VertexAttributeDesc {
    uint32_t format;
    uint32_t offset;
    uint32_t buffer_index;
} Mt4VertexAttributeDesc;

typedef struct Mt4VertexBufferLayoutDesc {
    uint32_t buffer_index;
    uint32_t stride;
    uint32_t step_function;
    uint32_t step_rate;
} Mt4VertexBufferLayoutDesc;

typedef struct Mt4RenderPipelineDesc {
    Mt4Obj vertex_library;
    const char *vertex_function_name;
    Mt4Obj fragment_library;
    const char *fragment_function_name;
    Mt4RenderColorAttachmentDesc color_attachments[8];
    uint32_t color_attachment_count;
    uint32_t raster_sample_count;
    bool rasterization_enabled;
    uint32_t input_primitive_topology;
    const Mt4VertexAttributeDesc *vertex_attributes;
    uint32_t vertex_attribute_count;
    const Mt4VertexBufferLayoutDesc *vertex_layouts;
    uint32_t vertex_layout_count;
    const char *label;
} Mt4RenderPipelineDesc;

/* ARC ownership helpers */
Mt4Obj mt4_retain(Mt4Obj obj);
void mt4_release(Mt4Obj obj);

/* Device */
Mt4Obj mt4_create_system_default_device(void);
bool mt4_device_supports_metal4(Mt4Obj device);
size_t mt4_device_name(Mt4Obj device, char *buf, size_t cap);
uint64_t mt4_device_recommended_max_working_set_size(Mt4Obj device);
uint64_t mt4_device_registry_id(Mt4Obj device);
uint64_t mt4_device_max_buffer_length(Mt4Obj device);

/* Buffers & Textures & Samplers & DepthStencil & Libraries */
Mt4Obj mt4_device_new_buffer(Mt4Obj device, uint64_t length, uint32_t options);
Mt4Obj mt4_device_new_buffer_with_bytes(Mt4Obj device, const void *bytes, uint64_t length, uint32_t options);
uint64_t mt4_buffer_gpu_address(Mt4Obj buffer);
void *mt4_buffer_contents(Mt4Obj buffer);
uint64_t mt4_buffer_length(Mt4Obj buffer);
Mt4Obj mt4_buffer_new_texture_buffer(
    Mt4Obj buffer,
    uint32_t pixel_format,
    uint32_t width,
    uint64_t offset,
    uint32_t bytes_per_row,
    uint32_t usage);

/* MTLHeap */
Mt4SizeAndAlign mt4_device_heap_buffer_size_and_align(Mt4Obj device, uint64_t length, uint32_t options);
Mt4SizeAndAlign mt4_device_heap_texture_size_and_align(Mt4Obj device, const Mt4TextureDesc *desc);
Mt4Obj mt4_device_new_heap(Mt4Obj device, const Mt4HeapDesc *desc);
uint64_t mt4_heap_size(Mt4Obj heap);
uint64_t mt4_heap_used_size(Mt4Obj heap);
uint32_t mt4_heap_type(Mt4Obj heap);
uint32_t mt4_heap_storage_mode(Mt4Obj heap);
Mt4Obj mt4_heap_new_buffer(Mt4Obj heap, uint64_t length, uint32_t options);
Mt4Obj mt4_heap_new_buffer_at_offset(Mt4Obj heap, uint64_t length, uint32_t options, uint64_t offset);
Mt4Obj mt4_heap_new_texture(Mt4Obj heap, const Mt4TextureDesc *desc);
Mt4Obj mt4_heap_new_texture_at_offset(Mt4Obj heap, const Mt4TextureDesc *desc, uint64_t offset);

Mt4Obj mt4_device_new_texture(Mt4Obj device, const Mt4TextureDesc *desc);
Mt4Obj mt4_texture_new_view(
    Mt4Obj texture,
    uint32_t pixel_format,
    uint32_t texture_type,
    uint32_t mip_start,
    uint32_t mip_count,
    uint32_t slice_start,
    uint32_t slice_count);
Mt4Obj mt4_texture_new_view_swizzled(
    Mt4Obj texture,
    uint32_t pixel_format,
    uint32_t texture_type,
    uint32_t mip_start,
    uint32_t mip_count,
    uint32_t slice_start,
    uint32_t slice_count,
    uint8_t swizzle_r,
    uint8_t swizzle_g,
    uint8_t swizzle_b,
    uint8_t swizzle_a);
uint64_t mt4_texture_gpu_resource_id(Mt4Obj texture);
uint32_t mt4_texture_width(Mt4Obj texture);
uint32_t mt4_texture_height(Mt4Obj texture);
uint32_t mt4_texture_depth(Mt4Obj texture);
uint32_t mt4_texture_pixel_format(Mt4Obj texture);

Mt4Obj mt4_device_new_sampler_state(Mt4Obj device, const Mt4SamplerDesc *desc);
uint64_t mt4_sampler_gpu_resource_id(Mt4Obj sampler);

Mt4Obj mt4_device_new_depth_stencil_state(Mt4Obj device, const Mt4DepthStencilDesc *desc);

Mt4Obj mt4_device_new_library_with_source(Mt4Obj device, const char *source, char *err_buf, size_t err_cap);
Mt4Obj mt4_device_new_library_with_data(Mt4Obj device, const void *bytes, size_t len, char *err_buf, size_t err_cap);

/* SharedEvent & Fence */
typedef void (*Mt4SharedEventNotifyFn)(void *ctx, uint64_t value);
Mt4Obj mt4_device_new_shared_event(Mt4Obj device);
uint64_t mt4_shared_event_signaled_value(Mt4Obj event);
void mt4_shared_event_set_signaled_value(Mt4Obj event, uint64_t value);
bool mt4_shared_event_wait(Mt4Obj event, uint64_t value, uint64_t timeout_ms);
void mt4_shared_event_notify(Mt4Obj event, uint64_t value, Mt4SharedEventNotifyFn cb, void *ctx);
Mt4Obj mt4_device_new_fence(Mt4Obj device);

/* ResidencySet */
Mt4Obj mt4_device_new_residency_set(Mt4Obj device, uint32_t initial_capacity, const char *label, char *err_buf, size_t err_cap);
void mt4_residency_set_add_allocations(Mt4Obj set, const Mt4Obj *allocs, size_t count);
void mt4_residency_set_remove_allocations(Mt4Obj set, const Mt4Obj *allocs, size_t count);
void mt4_residency_set_commit(Mt4Obj set);
void mt4_residency_set_request_residency(Mt4Obj set);
void mt4_residency_set_end_residency(Mt4Obj set);
uint64_t mt4_residency_set_allocation_count(Mt4Obj set);
uint64_t mt4_residency_set_allocated_size(Mt4Obj set);

/* MTL4CommandAllocator */
Mt4Obj mt4_device_new_command_allocator(Mt4Obj device, const char *label, char *err_buf, size_t err_cap);
uint64_t mt4_command_allocator_allocated_size(Mt4Obj alloc);
void mt4_command_allocator_reset(Mt4Obj alloc);

/* MTL4CommandBuffer */
Mt4Obj mt4_device_new_command_buffer(Mt4Obj device);
void mt4_command_buffer_begin(Mt4Obj cmd_buf, Mt4Obj alloc);
void mt4_command_buffer_end(Mt4Obj cmd_buf);
void mt4_command_buffer_use_residency_set(Mt4Obj cmd_buf, Mt4Obj set);
void mt4_command_buffer_use_residency_sets(Mt4Obj cmd_buf, const Mt4Obj *sets, size_t count);
Mt4Obj mt4_command_buffer_render_encoder(Mt4Obj cmd_buf, const Mt4RenderPassDesc *desc, uint32_t options);
bool mt4_command_buffer_resolve_texture(
    Mt4Obj cmd_buf,
    Mt4Obj src_tex,
    uint32_t src_level,
    uint32_t src_slice,
    Mt4Obj dst_tex,
    uint32_t dst_level,
    uint32_t dst_slice);
Mt4Obj mt4_command_buffer_compute_encoder(Mt4Obj cmd_buf);
void mt4_command_buffer_write_timestamp(Mt4Obj cmd_buf, Mt4Obj counter_heap, uint32_t index);
void mt4_command_buffer_resolve_counter_heap(
    Mt4Obj cmd_buf,
    Mt4Obj counter_heap,
    uint32_t start_index,
    uint32_t count,
    uint64_t dst_gpu_addr,
    uint64_t dst_len,
    Mt4Obj wait_fence,
    Mt4Obj update_fence);

/* MTL4CommandQueue */
Mt4Obj mt4_device_new_command_queue(Mt4Obj device, const char *label, char *err_buf, size_t err_cap);
void mt4_command_queue_commit(Mt4Obj queue, const Mt4Obj *cmd_bufs, size_t count);
void mt4_command_queue_signal_event(Mt4Obj queue, Mt4Obj event, uint64_t value);
void mt4_command_queue_wait_for_event(Mt4Obj queue, Mt4Obj event, uint64_t value);
void mt4_command_queue_signal_drawable(Mt4Obj queue, Mt4Obj drawable);
void mt4_command_queue_wait_for_drawable(Mt4Obj queue, Mt4Obj drawable);
void mt4_command_queue_add_residency_set(Mt4Obj queue, Mt4Obj set);
void mt4_command_queue_remove_residency_set(Mt4Obj queue, Mt4Obj set);

/* MTL4ArgumentTable */
Mt4Obj mt4_device_new_argument_table(Mt4Obj device, const Mt4ArgumentTableDesc *desc, char *err_buf, size_t err_cap);
void mt4_argument_table_set_address(Mt4Obj table, uint64_t gpu_addr, uint32_t index);
void mt4_argument_table_set_address_with_stride(Mt4Obj table, uint64_t gpu_addr, uint32_t stride, uint32_t index);
void mt4_argument_table_set_resource(Mt4Obj table, uint64_t resource_id, uint32_t buffer_index);
void mt4_argument_table_set_texture(Mt4Obj table, uint64_t resource_id, uint32_t index);
void mt4_argument_table_set_sampler_state(Mt4Obj table, uint64_t resource_id, uint32_t index);

/* MTL4CommandEncoder */
void mt4_encoder_barrier_after_queue_stages(Mt4Obj encoder, uint64_t after_queue_stages, uint64_t before_stages, uint32_t visibility_options);
void mt4_encoder_barrier_after_stages(Mt4Obj encoder, uint64_t after_stages, uint64_t before_queue_stages, uint32_t visibility_options);
void mt4_encoder_barrier_after_encoder_stages(Mt4Obj encoder, uint64_t after_encoder_stages, uint64_t before_encoder_stages, uint32_t visibility_options);
void mt4_encoder_update_fence(Mt4Obj encoder, Mt4Obj fence, uint64_t after_encoder_stages);
void mt4_encoder_wait_for_fence(Mt4Obj encoder, Mt4Obj fence, uint64_t before_encoder_stages);
void mt4_encoder_end_encoding(Mt4Obj encoder);

/* MTL4ComputeCommandEncoder */
uint64_t mt4_compute_encoder_stages(Mt4Obj encoder);
void mt4_compute_encoder_set_pipeline_state(Mt4Obj encoder, Mt4Obj pso);
void mt4_compute_encoder_set_argument_table(Mt4Obj encoder, Mt4Obj table);
void mt4_compute_encoder_set_threadgroup_memory_length(Mt4Obj encoder, uint32_t length, uint32_t index);
void mt4_compute_encoder_dispatch_threads(Mt4Obj encoder, Mt4Size threads_per_grid, Mt4Size threads_per_threadgroup);
void mt4_compute_encoder_dispatch_threadgroups(Mt4Obj encoder, Mt4Size threadgroups_per_grid, Mt4Size threads_per_threadgroup);
void mt4_compute_encoder_dispatch_threadgroups_indirect(Mt4Obj encoder, uint64_t indirect_gpu_addr, Mt4Size threads_per_threadgroup);
void mt4_compute_encoder_copy_buffer_to_buffer(Mt4Obj encoder, Mt4Obj src, uint64_t src_offset, Mt4Obj dst, uint64_t dst_offset, uint64_t size);
void mt4_compute_encoder_copy_buffer_to_texture(
    Mt4Obj encoder,
    Mt4Obj src_buf,
    uint64_t src_offset,
    uint32_t src_bytes_per_row,
    uint32_t src_bytes_per_image,
    Mt4Size src_size,
    Mt4Obj dst_tex,
    uint32_t dst_slice,
    uint32_t dst_level,
    Mt4Origin dst_origin);
void mt4_compute_encoder_copy_buffer_to_texture_options(
    Mt4Obj encoder,
    Mt4Obj src_buf,
    uint64_t src_offset,
    uint32_t src_bytes_per_row,
    uint32_t src_bytes_per_image,
    Mt4Size src_size,
    Mt4Obj dst_tex,
    uint32_t dst_slice,
    uint32_t dst_level,
    Mt4Origin dst_origin,
    uint32_t blit_options);
void mt4_compute_encoder_copy_texture_to_buffer(
    Mt4Obj encoder,
    Mt4Obj src_tex,
    uint32_t src_slice,
    uint32_t src_level,
    Mt4Origin src_origin,
    Mt4Size src_size,
    Mt4Obj dst_buf,
    uint64_t dst_offset,
    uint32_t dst_bytes_per_row,
    uint32_t dst_bytes_per_image);
void mt4_compute_encoder_copy_texture_to_buffer_options(
    Mt4Obj encoder,
    Mt4Obj src_tex,
    uint32_t src_slice,
    uint32_t src_level,
    Mt4Origin src_origin,
    Mt4Size src_size,
    Mt4Obj dst_buf,
    uint64_t dst_offset,
    uint32_t dst_bytes_per_row,
    uint32_t dst_bytes_per_image,
    uint32_t blit_options);
void mt4_compute_encoder_copy_texture_to_texture(
    Mt4Obj encoder,
    Mt4Obj src_tex,
    uint32_t src_slice,
    uint32_t src_level,
    Mt4Origin src_origin,
    Mt4Size src_size,
    Mt4Obj dst_tex,
    uint32_t dst_slice,
    uint32_t dst_level,
    Mt4Origin dst_origin);
void mt4_compute_encoder_fill_buffer(Mt4Obj encoder, Mt4Obj buffer, uint64_t offset, uint64_t length, uint8_t value);
void mt4_compute_encoder_write_timestamp(Mt4Obj encoder, uint32_t granularity, Mt4Obj counter_heap, uint32_t index);

/* MTL4RenderCommandEncoder */
void mt4_render_encoder_set_pipeline_state(Mt4Obj encoder, Mt4Obj pso);
void mt4_render_encoder_set_argument_table(Mt4Obj encoder, Mt4Obj table, uint32_t render_stages);
void mt4_render_encoder_set_viewport(Mt4Obj encoder, Mt4Viewport vp);
void mt4_render_encoder_set_viewports(Mt4Obj encoder, const Mt4Viewport *vps, uint32_t count);
void mt4_render_encoder_set_scissor_rect(Mt4Obj encoder, Mt4ScissorRect rect);
void mt4_render_encoder_set_scissor_rects(Mt4Obj encoder, const Mt4ScissorRect *rects, uint32_t count);
void mt4_render_encoder_set_cull_mode(Mt4Obj encoder, uint32_t cull_mode);
void mt4_render_encoder_set_front_facing_winding(Mt4Obj encoder, uint32_t winding);
void mt4_render_encoder_set_depth_clip_mode(Mt4Obj encoder, uint32_t mode);
void mt4_render_encoder_set_triangle_fill_mode(Mt4Obj encoder, uint32_t fill_mode);
void mt4_render_encoder_set_depth_stencil_state(Mt4Obj encoder, Mt4Obj dss);
void mt4_render_encoder_set_stencil_reference_value(Mt4Obj encoder, uint32_t value);
void mt4_render_encoder_set_blend_color(Mt4Obj encoder, float r, float g, float b, float a);
void mt4_render_encoder_set_color_store_action(Mt4Obj encoder, uint32_t action, uint32_t index);
void mt4_render_encoder_set_depth_store_action(Mt4Obj encoder, uint32_t action);
void mt4_render_encoder_set_stencil_store_action(Mt4Obj encoder, uint32_t action);
void mt4_render_encoder_set_visibility_result_mode(Mt4Obj encoder, uint32_t mode, uint64_t offset);
void mt4_render_encoder_draw_primitives(
    Mt4Obj encoder,
    uint32_t prim_type,
    uint32_t vertex_start,
    uint32_t vertex_count,
    uint32_t instance_count,
    uint32_t base_instance);
void mt4_render_encoder_draw_indexed_primitives(
    Mt4Obj encoder,
    uint32_t prim_type,
    uint32_t index_count,
    uint32_t index_type,
    uint64_t index_buf_gpu_addr,
    uint32_t index_buf_len,
    uint32_t instance_count,
    int32_t base_vertex,
    uint32_t base_instance);
void mt4_render_encoder_draw_primitives_indirect(Mt4Obj encoder, uint32_t prim_type, uint64_t indirect_gpu_addr);
void mt4_render_encoder_draw_indexed_primitives_indirect(
    Mt4Obj encoder,
    uint32_t prim_type,
    uint32_t index_type,
    uint64_t index_buf_gpu_addr,
    uint32_t index_buf_len,
    uint64_t indirect_gpu_addr);
void mt4_render_encoder_write_timestamp(
    Mt4Obj encoder,
    uint32_t granularity,
    uint32_t after_stage,
    Mt4Obj counter_heap,
    uint32_t index);

/* MTL4Compiler, MTL4Archive, MTL4PipelineDataSetSerializer */
Mt4Obj mt4_device_new_pipeline_data_set_serializer(Mt4Obj device, uint32_t config_flags);
bool mt4_pipeline_data_set_serializer_flush_to_file(Mt4Obj serializer, const char *path, char *err_buf, size_t err_cap);
Mt4Obj mt4_device_new_archive_with_file(Mt4Obj device, const char *path, char *err_buf, size_t err_cap);
Mt4Obj mt4_device_new_compiler(Mt4Obj device, Mt4Obj serializer_or_null, const char *label, char *err_buf, size_t err_cap);
Mt4Obj mt4_compiler_new_library_with_source(Mt4Obj compiler, const char *source, const char *name, char *err_buf, size_t err_cap);
Mt4Obj mt4_compiler_new_compute_pipeline(
    Mt4Obj compiler,
    Mt4Obj lib,
    const char *func_name,
    const Mt4Obj *lookup_archives,
    size_t archive_count,
    char *err_buf,
    size_t err_cap);
Mt4Obj mt4_compiler_new_render_pipeline(
    Mt4Obj compiler,
    const Mt4RenderPipelineDesc *desc,
    const Mt4Obj *lookup_archives,
    size_t archive_count,
    char *err_buf,
    size_t err_cap);

/* MTL4CounterHeap */
Mt4Obj mt4_device_new_counter_heap(Mt4Obj device, uint32_t type, uint32_t count, char *err_buf, size_t err_cap);
uint64_t mt4_device_size_of_counter_heap_entry(Mt4Obj device, uint32_t type);
size_t mt4_counter_heap_resolve_range(Mt4Obj heap, uint32_t start, uint32_t count, void *out_buf, size_t out_cap);

/* CAMetalLayer & CAMetalDrawable */
void mt4_metal_layer_configure(
    void *ca_metal_layer,
    Mt4Obj device,
    uint32_t pixel_format,
    uint32_t width,
    uint32_t height,
    bool framebuffer_only,
    bool display_sync);
Mt4Obj mt4_metal_layer_next_drawable(void *ca_metal_layer);
Mt4Obj mt4_metal_layer_residency_set(void *ca_metal_layer);
Mt4Obj mt4_drawable_texture(Mt4Obj drawable);
void mt4_drawable_present(Mt4Obj drawable);

#ifdef __cplusplus
}
#endif

#endif /* MT4_BRIDGE_H */
