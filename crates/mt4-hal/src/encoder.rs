use core::marker::PhantomData;
use core::ptr::NonNull;

use mt4_sys::*;

use crate::types::*;
use crate::{
    HalError, Mt4ArgumentTable, Mt4Buffer, Mt4CommandBuffer, Mt4ComputePipeline, Mt4CounterHeap,
    Mt4DepthStencilState, Mt4Fence, Mt4RenderPipeline, Mt4Texture,
};

/// Borrow-scoped Metal 4 compute + blit + acceleration-structure encoder (`!Send + !Sync`).
pub struct Mt4ComputeEncoder<'a> {
    raw: NonNull<core::ffi::c_void>,
    ended: bool,
    _cb: PhantomData<&'a mut Mt4CommandBuffer>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl<'a> Mt4ComputeEncoder<'a> {
    pub(crate) unsafe fn from_raw(ptr: NonNull<core::ffi::c_void>) -> Self {
        Self {
            raw: ptr,
            ended: false,
            _cb: PhantomData,
            _not_send_sync: PhantomData,
        }
    }

    pub fn stages(&self) -> Mt4Stages {
        Mt4Stages(unsafe { mt4_compute_encoder_stages(self.raw.as_ptr()) })
    }

    pub fn set_pipeline_state(&mut self, pso: &Mt4ComputePipeline) {
        unsafe { mt4_compute_encoder_set_pipeline_state(self.raw.as_ptr(), pso.raw()) };
    }

    pub fn set_argument_table(&mut self, table: Option<&Mt4ArgumentTable>) {
        let ptr = table.map_or(core::ptr::null_mut(), |t| t.raw());
        unsafe { mt4_compute_encoder_set_argument_table(self.raw.as_ptr(), ptr) };
    }

    pub fn set_threadgroup_memory_length(&mut self, length: u32, index: u32) {
        unsafe {
            mt4_compute_encoder_set_threadgroup_memory_length(self.raw.as_ptr(), length, index)
        };
    }

    pub fn dispatch_threads(&mut self, threads_per_grid: Mt4Size, threads_per_threadgroup: Mt4Size) {
        unsafe {
            mt4_compute_encoder_dispatch_threads(
                self.raw.as_ptr(),
                threads_per_grid,
                threads_per_threadgroup,
            )
        };
    }

    pub fn dispatch_threadgroups(
        &mut self,
        threadgroups_per_grid: Mt4Size,
        threads_per_threadgroup: Mt4Size,
    ) {
        unsafe {
            mt4_compute_encoder_dispatch_threadgroups(
                self.raw.as_ptr(),
                threadgroups_per_grid,
                threads_per_threadgroup,
            )
        };
    }

    pub fn dispatch_threadgroups_indirect(
        &mut self,
        indirect_gpu_addr: u64,
        threads_per_threadgroup: Mt4Size,
    ) {
        unsafe {
            mt4_compute_encoder_dispatch_threadgroups_indirect(
                self.raw.as_ptr(),
                indirect_gpu_addr,
                threads_per_threadgroup,
            )
        };
    }

    pub fn copy_buffer_to_buffer(
        &mut self,
        src: &Mt4Buffer,
        src_offset: u64,
        dst: &Mt4Buffer,
        dst_offset: u64,
        size: u64,
    ) -> Result<(), HalError> {
        let src_len = src.len();
        let dst_len = dst.len();
        if src_offset > src_len || size > src_len - src_offset {
            return Err(HalError::InvalidArgument(format!(
                "copy_buffer_to_buffer src range [{src_offset}..+{size}) exceeds buffer length {src_len}"
            )));
        }
        if dst_offset > dst_len || size > dst_len - dst_offset {
            return Err(HalError::InvalidArgument(format!(
                "copy_buffer_to_buffer dst range [{dst_offset}..+{size}) exceeds buffer length {dst_len}"
            )));
        }
        if size == 0 {
            return Ok(());
        }
        unsafe {
            mt4_compute_encoder_copy_buffer_to_buffer(
                self.raw.as_ptr(),
                src.raw(),
                src_offset,
                dst.raw(),
                dst_offset,
                size,
            )
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_buffer_to_texture(
        &mut self,
        src_buf: &Mt4Buffer,
        src_offset: u64,
        src_bytes_per_row: u32,
        src_bytes_per_image: u32,
        src_size: Mt4Size,
        dst_tex: &Mt4Texture,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: Mt4Origin,
    ) {
        unsafe {
            mt4_compute_encoder_copy_buffer_to_texture(
                self.raw.as_ptr(),
                src_buf.raw(),
                src_offset,
                src_bytes_per_row,
                src_bytes_per_image,
                src_size,
                dst_tex.raw(),
                dst_slice,
                dst_level,
                dst_origin,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_buffer_to_texture_with_options(
        &mut self,
        src_buf: &Mt4Buffer,
        src_offset: u64,
        src_bytes_per_row: u32,
        src_bytes_per_image: u32,
        src_size: Mt4Size,
        dst_tex: &Mt4Texture,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: Mt4Origin,
        options: Mt4BlitOption,
    ) {
        unsafe {
            mt4_compute_encoder_copy_buffer_to_texture_options(
                self.raw.as_ptr(),
                src_buf.raw(),
                src_offset,
                src_bytes_per_row,
                src_bytes_per_image,
                src_size,
                dst_tex.raw(),
                dst_slice,
                dst_level,
                dst_origin,
                options.0,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_to_buffer(
        &mut self,
        src_tex: &Mt4Texture,
        src_slice: u32,
        src_level: u32,
        src_origin: Mt4Origin,
        src_size: Mt4Size,
        dst_buf: &Mt4Buffer,
        dst_offset: u64,
        dst_bytes_per_row: u32,
        dst_bytes_per_image: u32,
    ) {
        unsafe {
            mt4_compute_encoder_copy_texture_to_buffer(
                self.raw.as_ptr(),
                src_tex.raw(),
                src_slice,
                src_level,
                src_origin,
                src_size,
                dst_buf.raw(),
                dst_offset,
                dst_bytes_per_row,
                dst_bytes_per_image,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_to_buffer_with_options(
        &mut self,
        src_tex: &Mt4Texture,
        src_slice: u32,
        src_level: u32,
        src_origin: Mt4Origin,
        src_size: Mt4Size,
        dst_buf: &Mt4Buffer,
        dst_offset: u64,
        dst_bytes_per_row: u32,
        dst_bytes_per_image: u32,
        options: Mt4BlitOption,
    ) {
        unsafe {
            mt4_compute_encoder_copy_texture_to_buffer_options(
                self.raw.as_ptr(),
                src_tex.raw(),
                src_slice,
                src_level,
                src_origin,
                src_size,
                dst_buf.raw(),
                dst_offset,
                dst_bytes_per_row,
                dst_bytes_per_image,
                options.0,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_to_texture(
        &mut self,
        src_tex: &Mt4Texture,
        src_slice: u32,
        src_level: u32,
        src_origin: Mt4Origin,
        src_size: Mt4Size,
        dst_tex: &Mt4Texture,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: Mt4Origin,
    ) {
        unsafe {
            mt4_compute_encoder_copy_texture_to_texture(
                self.raw.as_ptr(),
                src_tex.raw(),
                src_slice,
                src_level,
                src_origin,
                src_size,
                dst_tex.raw(),
                dst_slice,
                dst_level,
                dst_origin,
            )
        };
    }

    pub fn fill_buffer(
        &mut self,
        buffer: &Mt4Buffer,
        offset: u64,
        length: u64,
        value: u8,
    ) -> Result<(), HalError> {
        let buf_len = buffer.len();
        if offset > buf_len || length > buf_len - offset {
            return Err(HalError::InvalidArgument(format!(
                "fill_buffer range [{offset}..+{length}) exceeds buffer length {buf_len}"
            )));
        }
        if length == 0 {
            return Ok(());
        }
        unsafe {
            mt4_compute_encoder_fill_buffer(
                self.raw.as_ptr(),
                buffer.raw(),
                offset,
                length,
                value,
            )
        };
        Ok(())
    }

    pub fn write_timestamp(
        &mut self,
        granularity: Mt4TimestampGranularity,
        counter_heap: &Mt4CounterHeap,
        index: u32,
    ) {
        unsafe {
            mt4_compute_encoder_write_timestamp(
                self.raw.as_ptr(),
                granularity as u32,
                counter_heap.raw(),
                index,
            )
        };
    }

    pub fn barrier_after_queue_stages(
        &mut self,
        after_queue_stages: Mt4Stages,
        before_stages: Mt4Stages,
        visibility: Mt4VisibilityOptions,
    ) {
        unsafe {
            mt4_encoder_barrier_after_queue_stages(
                self.raw.as_ptr(),
                after_queue_stages.0,
                before_stages.0,
                visibility.0,
            )
        };
    }

    pub fn barrier_after_stages(
        &mut self,
        after_stages: Mt4Stages,
        before_queue_stages: Mt4Stages,
        visibility: Mt4VisibilityOptions,
    ) {
        unsafe {
            mt4_encoder_barrier_after_stages(
                self.raw.as_ptr(),
                after_stages.0,
                before_queue_stages.0,
                visibility.0,
            )
        };
    }

    pub fn barrier_after_encoder_stages(
        &mut self,
        after_encoder_stages: Mt4Stages,
        before_encoder_stages: Mt4Stages,
        visibility: Mt4VisibilityOptions,
    ) {
        unsafe {
            mt4_encoder_barrier_after_encoder_stages(
                self.raw.as_ptr(),
                after_encoder_stages.0,
                before_encoder_stages.0,
                visibility.0,
            )
        };
    }

    pub fn update_fence(&mut self, fence: &Mt4Fence, after_encoder_stages: Mt4Stages) {
        unsafe {
            mt4_encoder_update_fence(self.raw.as_ptr(), fence.raw(), after_encoder_stages.0)
        };
    }

    pub fn wait_for_fence(&mut self, fence: &Mt4Fence, before_encoder_stages: Mt4Stages) {
        unsafe {
            mt4_encoder_wait_for_fence(self.raw.as_ptr(), fence.raw(), before_encoder_stages.0)
        };
    }

    pub fn end(mut self) {
        self.end_inner();
    }

    fn end_inner(&mut self) {
        if !self.ended {
            self.ended = true;
            unsafe { mt4_encoder_end_encoding(self.raw.as_ptr()) };
        }
    }
}

impl Drop for Mt4ComputeEncoder<'_> {
    fn drop(&mut self) {
        self.end_inner();
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

/// Borrow-scoped Metal 4 render encoder (`!Send + !Sync`).
pub struct Mt4RenderEncoder<'a> {
    raw: NonNull<core::ffi::c_void>,
    ended: bool,
    _cb: PhantomData<&'a mut Mt4CommandBuffer>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl<'a> Mt4RenderEncoder<'a> {
    pub(crate) unsafe fn from_raw(ptr: NonNull<core::ffi::c_void>) -> Self {
        Self {
            raw: ptr,
            ended: false,
            _cb: PhantomData,
            _not_send_sync: PhantomData,
        }
    }

    pub fn set_pipeline_state(&mut self, pso: &Mt4RenderPipeline) {
        unsafe { mt4_render_encoder_set_pipeline_state(self.raw.as_ptr(), pso.raw()) };
    }

    pub fn set_argument_table(
        &mut self,
        table: Option<&Mt4ArgumentTable>,
        stages: Mt4RenderStages,
    ) {
        let ptr = table.map_or(core::ptr::null_mut(), |t| t.raw());
        unsafe { mt4_render_encoder_set_argument_table(self.raw.as_ptr(), ptr, stages.0) };
    }

    pub fn set_viewport(&mut self, vp: Mt4Viewport) {
        unsafe { mt4_render_encoder_set_viewport(self.raw.as_ptr(), vp) };
    }

    pub fn set_viewports(&mut self, vps: &[Mt4Viewport]) {
        if !vps.is_empty() {
            unsafe {
                mt4_render_encoder_set_viewports(self.raw.as_ptr(), vps.as_ptr(), vps.len() as u32)
            };
        }
    }

    pub fn set_scissor_rect(&mut self, rect: Mt4ScissorRect) {
        unsafe { mt4_render_encoder_set_scissor_rect(self.raw.as_ptr(), rect) };
    }

    pub fn set_scissor_rects(&mut self, rects: &[Mt4ScissorRect]) {
        if !rects.is_empty() {
            unsafe {
                mt4_render_encoder_set_scissor_rects(
                    self.raw.as_ptr(),
                    rects.as_ptr(),
                    rects.len() as u32,
                )
            };
        }
    }

    pub fn set_cull_mode(&mut self, cull: Mt4CullMode) {
        unsafe { mt4_render_encoder_set_cull_mode(self.raw.as_ptr(), cull as u32) };
    }

    pub fn set_front_facing_winding(&mut self, winding: Mt4Winding) {
        unsafe { mt4_render_encoder_set_front_facing_winding(self.raw.as_ptr(), winding as u32) };
    }

    pub fn set_depth_clip_mode(&mut self, mode: Mt4DepthClipMode) {
        unsafe { mt4_render_encoder_set_depth_clip_mode(self.raw.as_ptr(), mode as u32) };
    }

    pub fn set_triangle_fill_mode(&mut self, mode: Mt4TriangleFillMode) {
        unsafe { mt4_render_encoder_set_triangle_fill_mode(self.raw.as_ptr(), mode as u32) };
    }

    pub fn set_depth_stencil_state(&mut self, dss: Option<&Mt4DepthStencilState>) {
        let ptr = dss.map_or(core::ptr::null_mut(), |d| d.raw());
        unsafe { mt4_render_encoder_set_depth_stencil_state(self.raw.as_ptr(), ptr) };
    }

    pub fn set_stencil_reference_value(&mut self, value: u32) {
        unsafe { mt4_render_encoder_set_stencil_reference_value(self.raw.as_ptr(), value) };
    }

    pub fn set_blend_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        unsafe { mt4_render_encoder_set_blend_color(self.raw.as_ptr(), r, g, b, a) };
    }

    pub fn set_color_store_action(&mut self, action: Mt4StoreAction, index: u32) {
        if index < 8 {
            unsafe {
                mt4_render_encoder_set_color_store_action(self.raw.as_ptr(), action as u32, index)
            };
        }
    }

    pub fn set_depth_store_action(&mut self, action: Mt4StoreAction) {
        unsafe { mt4_render_encoder_set_depth_store_action(self.raw.as_ptr(), action as u32) };
    }

    pub fn set_stencil_store_action(&mut self, action: Mt4StoreAction) {
        unsafe { mt4_render_encoder_set_stencil_store_action(self.raw.as_ptr(), action as u32) };
    }

    pub fn set_visibility_result_mode(&mut self, mode: Mt4VisibilityResultMode, offset: u64) {
        unsafe {
            mt4_render_encoder_set_visibility_result_mode(self.raw.as_ptr(), mode as u32, offset)
        };
    }

    pub fn write_timestamp(
        &mut self,
        granularity: Mt4TimestampGranularity,
        after_stage: Mt4RenderStages,
        counter_heap: &Mt4CounterHeap,
        index: u32,
    ) {
        unsafe {
            mt4_render_encoder_write_timestamp(
                self.raw.as_ptr(),
                granularity as u32,
                after_stage.0,
                counter_heap.raw(),
                index,
            )
        };
    }

    pub fn draw_primitives(
        &mut self,
        prim_type: Mt4PrimitiveType,
        vertex_start: u32,
        vertex_count: u32,
        instance_count: u32,
        base_instance: u32,
    ) {
        unsafe {
            mt4_render_encoder_draw_primitives(
                self.raw.as_ptr(),
                prim_type as u32,
                vertex_start,
                vertex_count,
                instance_count,
                base_instance,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_primitives(
        &mut self,
        prim_type: Mt4PrimitiveType,
        index_count: u32,
        index_type: Mt4IndexType,
        index_buf_gpu_addr: u64,
        index_buf_len: u32,
        instance_count: u32,
        base_vertex: i32,
        base_instance: u32,
    ) {
        unsafe {
            mt4_render_encoder_draw_indexed_primitives(
                self.raw.as_ptr(),
                prim_type as u32,
                index_count,
                index_type as u32,
                index_buf_gpu_addr,
                index_buf_len,
                instance_count,
                base_vertex,
                base_instance,
            )
        };
    }

    pub fn draw_primitives_indirect(
        &mut self,
        prim_type: Mt4PrimitiveType,
        indirect_gpu_addr: u64,
    ) {
        unsafe {
            mt4_render_encoder_draw_primitives_indirect(
                self.raw.as_ptr(),
                prim_type as u32,
                indirect_gpu_addr,
            )
        };
    }

    pub fn draw_indexed_primitives_indirect(
        &mut self,
        prim_type: Mt4PrimitiveType,
        index_type: Mt4IndexType,
        index_buf_gpu_addr: u64,
        index_buf_len: u32,
        indirect_gpu_addr: u64,
    ) {
        unsafe {
            mt4_render_encoder_draw_indexed_primitives_indirect(
                self.raw.as_ptr(),
                prim_type as u32,
                index_type as u32,
                index_buf_gpu_addr,
                index_buf_len,
                indirect_gpu_addr,
            )
        };
    }

    pub fn barrier_after_queue_stages(
        &mut self,
        after_queue_stages: Mt4Stages,
        before_stages: Mt4Stages,
        visibility: Mt4VisibilityOptions,
    ) {
        unsafe {
            mt4_encoder_barrier_after_queue_stages(
                self.raw.as_ptr(),
                after_queue_stages.0,
                before_stages.0,
                visibility.0,
            )
        };
    }

    pub fn barrier_after_stages(
        &mut self,
        after_stages: Mt4Stages,
        before_queue_stages: Mt4Stages,
        visibility: Mt4VisibilityOptions,
    ) {
        unsafe {
            mt4_encoder_barrier_after_stages(
                self.raw.as_ptr(),
                after_stages.0,
                before_queue_stages.0,
                visibility.0,
            )
        };
    }

    pub fn barrier_after_encoder_stages(
        &mut self,
        after_encoder_stages: Mt4Stages,
        before_encoder_stages: Mt4Stages,
        visibility: Mt4VisibilityOptions,
    ) {
        unsafe {
            mt4_encoder_barrier_after_encoder_stages(
                self.raw.as_ptr(),
                after_encoder_stages.0,
                before_encoder_stages.0,
                visibility.0,
            )
        };
    }

    pub fn update_fence(&mut self, fence: &Mt4Fence, after_encoder_stages: Mt4Stages) {
        unsafe {
            mt4_encoder_update_fence(self.raw.as_ptr(), fence.raw(), after_encoder_stages.0)
        };
    }

    pub fn wait_for_fence(&mut self, fence: &Mt4Fence, before_encoder_stages: Mt4Stages) {
        unsafe {
            mt4_encoder_wait_for_fence(self.raw.as_ptr(), fence.raw(), before_encoder_stages.0)
        };
    }

    pub fn end(mut self) {
        self.end_inner();
    }

    fn end_inner(&mut self) {
        if !self.ended {
            self.ended = true;
            unsafe { mt4_encoder_end_encoding(self.raw.as_ptr()) };
        }
    }
}

impl Drop for Mt4RenderEncoder<'_> {
    fn drop(&mut self) {
        self.end_inner();
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}
