//! Safe RAII Rust bindings for Apple Metal 4 (`MTL4*`) on Apple Silicon (macOS 26+).
//!
//! `mt4-hal` encodes Metal 4 thread-safety rules in Rust's type system:
//! - Immutable / thread-safe handles (`Mt4Device`, `Mt4CommandQueue`, `Mt4Buffer`,
//!   `Mt4Texture`, `Mt4ComputePipeline`, `Mt4RenderPipeline`, `Mt4ResidencySet`,
//!   `Mt4SharedEvent`) implement `Send + Sync + Clone`.
//! - Thread-affine recording objects (`Mt4CommandAllocator`, `Mt4CommandBuffer`,
//!   `Mt4ArgumentTable`) implement `Send + !Sync`, preventing data races while
//!   enabling lock-free parallel command buffer recording across threads.
//!
//! # Quick Start
//!
//! ```no_run
//! use mt4_hal::{
//!     ArgumentTableDescriptor, Mt4Device, Mt4ResourceOptions, Mt4Size,
//! };
//!
//! let dev = Mt4Device::create_system_default()?;
//! let queue = dev.new_command_queue(Some("main"))?;
//! let compiler = dev.new_compiler(None, Some("comp"))?;
//! let lib = compiler.new_library_with_source(
//!     "#include <metal_stdlib>\nusing namespace metal;\n\
//!      kernel void fill(device uint *out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n\
//!          out[gid] = gid * 2u;\n\
//!      }",
//!     Some("fill"),
//! )?;
//! let pso = compiler.new_compute_pipeline(&lib, "fill", &[])?;
//!
//! let buf = dev.new_buffer(64 * 4, Mt4ResourceOptions::STORAGE_MODE_SHARED)?;
//! let res = dev.new_residency_set(8, Some("res"))?;
//! res.add_allocations(&[&buf]);
//! res.commit();
//! queue.add_residency_set(&res);
//!
//! let mut alloc = dev.new_command_allocator(None)?;
//! let mut cb = dev.new_command_buffer()?;
//! let mut table = dev.new_argument_table(&ArgumentTableDescriptor {
//!     max_buffer_bind_count: 4,
//!     ..Default::default()
//! })?;
//! table.set_address(buf.gpu_address(), 0);
//!
//! cb.begin(&mut alloc);
//! {
//!     let mut enc = cb.compute_encoder()?;
//!     enc.set_pipeline_state(&pso);
//!     enc.set_argument_table(Some(&table));
//!     enc.dispatch_threadgroups(
//!         Mt4Size { width: 1, height: 1, depth: 1 },
//!         Mt4Size { width: 64, height: 1, depth: 1 },
//!     );
//!     enc.end();
//! }
//! cb.end();
//!
//! let ev = dev.new_shared_event()?;
//! queue.commit(&[&cb]);
//! queue.signal_event(&ev, 1);
//! assert!(ev.wait_until_signaled(1, 5_000));
//! # Ok::<(), mt4_hal::HalError>(())
//! ```

pub mod encoder;
pub mod layer;
pub mod pipeline;
pub mod types;

use core::cell::Cell;
use core::ffi::{c_char, c_void};
use core::fmt;
use core::marker::PhantomData;
use core::ptr::NonNull;
use std::ffi::CString;
use std::path::Path;
use std::sync::Mutex;

use mt4_sys::*;

pub use encoder::{Mt4ComputeEncoder, Mt4RenderEncoder};
pub use layer::{Mt4Drawable, Mt4MetalLayer};
pub use mt4_sys::{Mt4Origin, Mt4ScissorRect, Mt4Size, Mt4SizeAndAlign, Mt4Viewport};
use pipeline::cstr_from_buf as err_from_buf;
pub use pipeline::{
    ColorAttachmentPassDesc, DepthAttachmentPassDesc, Mt4Archive, Mt4Compiler,
    Mt4PipelineDataSetSerializer, RenderColorAttachmentDesc, RenderPassDesc,
    RenderPipelineDescriptor, StencilAttachmentPassDesc, VertexAttributeDesc,
    VertexBufferLayoutDesc,
};
pub use types::*;

#[derive(Debug, Clone)]
pub enum HalError {
    NoMetalDevice,
    Metal4Unsupported,
    AllocationFailed(&'static str),
    InvalidArgument(String),
    Metal(String),
}

impl fmt::Display for HalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoMetalDevice => write!(f, "no Metal GPU device available"),
            Self::Metal4Unsupported => write!(f, "device does not support MTLGPUFamilyMetal4"),
            Self::AllocationFailed(what) => write!(f, "Metal allocation failed: {what}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::Metal(msg) => write!(f, "Metal error: {msg}"),
        }
    }
}

impl std::error::Error for HalError {}

/// Trait for Metal allocations that can be added to an `MTLResidencySet`.
pub trait Mt4Allocation {
    fn allocation_raw(&self) -> Mt4Obj;
}

macro_rules! shared_handle {
    ($name:ident) => {
        pub struct $name {
            raw: NonNull<c_void>,
        }

        unsafe impl Send for $name {}
        unsafe impl Sync for $name {}

        impl Clone for $name {
            fn clone(&self) -> Self {
                let ptr = unsafe { mt4_retain(self.raw.as_ptr()) };
                Self {
                    raw: NonNull::new(ptr).expect("mt4_retain returned null"),
                }
            }
        }

        impl Drop for $name {
            fn drop(&mut self) {
                unsafe { mt4_release(self.raw.as_ptr()) };
            }
        }

        impl $name {
            #[inline]
            pub fn raw(&self) -> Mt4Obj {
                self.raw.as_ptr()
            }
        }
    };
    ($name:ident, from_raw) => {
        shared_handle!($name);

        impl $name {
            pub(crate) unsafe fn from_raw(raw: NonNull<c_void>) -> Self {
                Self { raw }
            }
        }
    };
}

shared_handle!(Mt4Device);
shared_handle!(Mt4Library, from_raw);
shared_handle!(Mt4RenderPipeline, from_raw);
shared_handle!(Mt4ComputePipeline, from_raw);
shared_handle!(Mt4SamplerState);
shared_handle!(Mt4DepthStencilState);
shared_handle!(Mt4SharedEvent);
shared_handle!(Mt4Fence);
shared_handle!(Mt4ResidencySet, from_raw);

/// Thread-safe Metal 4 counter heap (`Send + Sync`) with cached entry count and stride.
pub struct Mt4CounterHeap {
    raw: NonNull<c_void>,
    count: u32,
    entry_size: u64,
}

unsafe impl Send for Mt4CounterHeap {}
unsafe impl Sync for Mt4CounterHeap {}

impl Clone for Mt4CounterHeap {
    fn clone(&self) -> Self {
        let ptr = unsafe { mt4_retain(self.raw.as_ptr()) };
        Self {
            raw: NonNull::new(ptr).expect("mt4_retain returned null"),
            count: self.count,
            entry_size: self.entry_size,
        }
    }
}

impl Drop for Mt4CounterHeap {
    fn drop(&mut self) {
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

impl Mt4CounterHeap {
    #[inline]
    pub fn raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }

    #[inline]
    pub fn count(&self) -> u32 {
        self.count
    }

    #[inline]
    pub fn entry_size(&self) -> u64 {
        self.entry_size
    }
}

/// Thread-safe Metal `MTLHeap` (`Send + Sync`).
pub struct Mt4Heap {
    raw: NonNull<c_void>,
}

unsafe impl Send for Mt4Heap {}
unsafe impl Sync for Mt4Heap {}

impl Clone for Mt4Heap {
    fn clone(&self) -> Self {
        let ptr = unsafe { mt4_retain(self.raw.as_ptr()) };
        Self {
            raw: NonNull::new(ptr).expect("mt4_retain returned null"),
        }
    }
}

impl Drop for Mt4Heap {
    fn drop(&mut self) {
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

impl Mt4Allocation for Mt4Heap {
    #[inline]
    fn allocation_raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }
}

impl Mt4Heap {
    #[inline]
    pub fn raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }

    #[inline]
    pub fn size(&self) -> u64 {
        unsafe { mt4_heap_size(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn used_size(&self) -> u64 {
        unsafe { mt4_heap_used_size(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn heap_type(&self) -> u32 {
        unsafe { mt4_heap_type(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn storage_mode(&self) -> u32 {
        unsafe { mt4_heap_storage_mode(self.raw.as_ptr()) }
    }

    pub fn new_buffer(
        &self,
        length: u64,
        options: Mt4ResourceOptions,
    ) -> Result<Mt4Buffer, HalError> {
        let ptr = unsafe { mt4_heap_new_buffer(self.raw.as_ptr(), length, options.0) };
        NonNull::new(ptr)
            .map(|raw| Mt4Buffer { raw })
            .ok_or(HalError::AllocationFailed("MTLHeap buffer"))
    }

    pub fn new_buffer_at_offset(
        &self,
        length: u64,
        options: Mt4ResourceOptions,
        offset: u64,
    ) -> Result<Mt4Buffer, HalError> {
        let ptr =
            unsafe { mt4_heap_new_buffer_at_offset(self.raw.as_ptr(), length, options.0, offset) };
        NonNull::new(ptr)
            .map(|raw| Mt4Buffer { raw })
            .ok_or(HalError::AllocationFailed("MTLHeap placed buffer"))
    }

    pub fn new_texture(&self, desc: &TextureDescriptor) -> Result<Mt4Texture, HalError> {
        let raw_desc = Mt4TextureDesc {
            texture_type: desc.texture_type as u32,
            pixel_format: desc.pixel_format.0,
            width: desc.width,
            height: desc.height,
            depth: desc.depth,
            mipmap_level_count: desc.mipmap_level_count,
            sample_count: desc.sample_count,
            array_length: desc.array_length,
            storage_mode: desc.storage_mode as u32,
            usage: desc.usage.0,
        };
        let ptr = unsafe { mt4_heap_new_texture(self.raw.as_ptr(), &raw_desc) };
        NonNull::new(ptr)
            .map(|raw| Mt4Texture { raw })
            .ok_or(HalError::AllocationFailed("MTLHeap texture"))
    }

    pub fn new_texture_at_offset(
        &self,
        desc: &TextureDescriptor,
        offset: u64,
    ) -> Result<Mt4Texture, HalError> {
        let raw_desc = Mt4TextureDesc {
            texture_type: desc.texture_type as u32,
            pixel_format: desc.pixel_format.0,
            width: desc.width,
            height: desc.height,
            depth: desc.depth,
            mipmap_level_count: desc.mipmap_level_count,
            sample_count: desc.sample_count,
            array_length: desc.array_length,
            storage_mode: desc.storage_mode as u32,
            usage: desc.usage.0,
        };
        let ptr = unsafe { mt4_heap_new_texture_at_offset(self.raw.as_ptr(), &raw_desc, offset) };
        NonNull::new(ptr)
            .map(|raw| Mt4Texture { raw })
            .ok_or(HalError::AllocationFailed("MTLHeap placed texture"))
    }
}

/// Thread-safe Metal 4 buffer (`Send + Sync`).
pub struct Mt4Buffer {
    raw: NonNull<c_void>,
}

unsafe impl Send for Mt4Buffer {}
unsafe impl Sync for Mt4Buffer {}

impl Clone for Mt4Buffer {
    fn clone(&self) -> Self {
        let ptr = unsafe { mt4_retain(self.raw.as_ptr()) };
        Self {
            raw: NonNull::new(ptr).expect("mt4_retain returned null"),
        }
    }
}

impl Drop for Mt4Buffer {
    fn drop(&mut self) {
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

impl Mt4Allocation for Mt4Buffer {
    #[inline]
    fn allocation_raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }
}

impl Mt4Buffer {
    #[inline]
    pub fn raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }

    #[inline]
    pub fn gpu_address(&self) -> u64 {
        unsafe { mt4_buffer_gpu_address(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn len(&self) -> u64 {
        unsafe { mt4_buffer_length(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `MTLBuffer.contents` for non-private buffers (`StorageModeShared`).
    #[inline]
    pub fn cpu_ptr(&self) -> Option<*mut u8> {
        let p = unsafe { mt4_buffer_contents(self.raw.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(p as *mut u8)
        }
    }

    /// # Safety
    /// Caller must ensure no concurrent GPU writes overlap this range.
    pub unsafe fn as_slice(&self) -> Option<&[u8]> {
        let ptr = self.cpu_ptr()?;
        let len = self.len() as usize;
        Some(core::slice::from_raw_parts(ptr, len))
    }

    /// # Safety
    /// Caller must ensure no concurrent GPU reads/writes overlap this range.
    pub unsafe fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        let ptr = self.cpu_ptr()?;
        let len = self.len() as usize;
        Some(core::slice::from_raw_parts_mut(ptr, len))
    }

    pub fn new_texture_buffer(
        &self,
        pixel_format: Mt4PixelFormat,
        width: u32,
        offset: u64,
        bytes_per_row: u32,
        usage: Mt4TextureUsage,
    ) -> Result<Mt4Texture, HalError> {
        let ptr = unsafe {
            mt4_buffer_new_texture_buffer(
                self.raw.as_ptr(),
                pixel_format.0,
                width,
                offset,
                bytes_per_row,
                usage.0,
            )
        };
        NonNull::new(ptr)
            .map(|raw| Mt4Texture { raw })
            .ok_or(HalError::AllocationFailed("MTLTextureBuffer"))
    }
}

/// Thread-safe Metal 4 texture (`Send + Sync`).
pub struct Mt4Texture {
    raw: NonNull<c_void>,
}

unsafe impl Send for Mt4Texture {}
unsafe impl Sync for Mt4Texture {}

impl Clone for Mt4Texture {
    fn clone(&self) -> Self {
        let ptr = unsafe { mt4_retain(self.raw.as_ptr()) };
        Self {
            raw: NonNull::new(ptr).expect("mt4_retain returned null"),
        }
    }
}

impl Drop for Mt4Texture {
    fn drop(&mut self) {
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

impl Mt4Allocation for Mt4Texture {
    #[inline]
    fn allocation_raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }
}

impl Mt4Texture {
    pub(crate) unsafe fn from_raw(raw: NonNull<c_void>) -> Self {
        Self { raw }
    }

    #[inline]
    pub fn raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }

    #[inline]
    pub fn gpu_resource_id(&self) -> u64 {
        unsafe { mt4_texture_gpu_resource_id(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn width(&self) -> u32 {
        unsafe { mt4_texture_width(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn height(&self) -> u32 {
        unsafe { mt4_texture_height(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn depth(&self) -> u32 {
        unsafe { mt4_texture_depth(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn pixel_format(&self) -> Mt4PixelFormat {
        Mt4PixelFormat(unsafe { mt4_texture_pixel_format(self.raw.as_ptr()) })
    }

    pub fn new_view(
        &self,
        pixel_format: Mt4PixelFormat,
        texture_type: Mt4TextureType,
        mip_start: u32,
        mip_count: u32,
        slice_start: u32,
        slice_count: u32,
    ) -> Result<Self, HalError> {
        let ptr = unsafe {
            mt4_texture_new_view(
                self.raw.as_ptr(),
                pixel_format.0,
                texture_type as u32,
                mip_start,
                mip_count,
                slice_start,
                slice_count,
            )
        };
        NonNull::new(ptr)
            .map(|raw| Self { raw })
            .ok_or(HalError::AllocationFailed("MTLTextureView"))
    }
    pub fn new_view_swizzled(
        &self,
        pixel_format: Mt4PixelFormat,
        texture_type: Mt4TextureType,
        mip_range: (u32, u32),
        slice_range: (u32, u32),
        swizzle: [Mt4TextureSwizzle; 4],
    ) -> Result<Self, HalError> {
        let (mip_start, mip_count) = mip_range;
        let (slice_start, slice_count) = slice_range;
        let ptr = unsafe {
            mt4_texture_new_view_swizzled(
                self.raw.as_ptr(),
                pixel_format.0,
                texture_type as u32,
                mip_start,
                mip_count,
                slice_start,
                slice_count,
                swizzle[0] as u8,
                swizzle[1] as u8,
                swizzle[2] as u8,
                swizzle[3] as u8,
            )
        };
        NonNull::new(ptr)
            .map(|raw| Self { raw })
            .ok_or(HalError::AllocationFailed("MTLTextureViewSwizzled"))
    }
}

impl Mt4SamplerState {
    #[inline]
    pub fn gpu_resource_id(&self) -> u64 {
        unsafe { mt4_sampler_gpu_resource_id(self.raw.as_ptr()) }
    }
}

impl Mt4SharedEvent {
    #[inline]
    pub fn signaled_value(&self) -> u64 {
        unsafe { mt4_shared_event_signaled_value(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn set_signaled_value(&self, value: u64) {
        unsafe { mt4_shared_event_set_signaled_value(self.raw.as_ptr(), value) };
    }

    #[inline]
    pub fn wait_until_signaled(&self, value: u64, timeout_ms: u64) -> bool {
        unsafe { mt4_shared_event_wait(self.raw.as_ptr(), value, timeout_ms) }
    }

    pub fn notify_at<F: FnOnce(u64) + Send + 'static>(&self, value: u64, callback: F) {
        unsafe extern "C" fn trampoline<F: FnOnce(u64) + Send + 'static>(
            ctx: *mut core::ffi::c_void,
            val: u64,
        ) {
            let boxed = unsafe { Box::from_raw(ctx as *mut F) };
            boxed(val);
        }
        let ctx = Box::into_raw(Box::new(callback)) as *mut core::ffi::c_void;
        unsafe { mt4_shared_event_notify(self.raw.as_ptr(), value, trampoline::<F>, ctx) };
    }
}

impl Mt4ResidencySet {
    pub fn add_allocations(&self, allocs: &[&dyn Mt4Allocation]) {
        if allocs.is_empty() {
            return;
        }
        let raw: Vec<Mt4Obj> = allocs.iter().map(|a| a.allocation_raw()).collect();
        unsafe { mt4_residency_set_add_allocations(self.raw.as_ptr(), raw.as_ptr(), raw.len()) };
    }

    pub fn add_raw_allocations(&self, allocs: &[Mt4Obj]) {
        if !allocs.is_empty() {
            unsafe {
                mt4_residency_set_add_allocations(self.raw.as_ptr(), allocs.as_ptr(), allocs.len())
            };
        }
    }

    pub fn remove_allocations(&self, allocs: &[&dyn Mt4Allocation]) {
        if allocs.is_empty() {
            return;
        }
        let raw: Vec<Mt4Obj> = allocs.iter().map(|a| a.allocation_raw()).collect();
        unsafe { mt4_residency_set_remove_allocations(self.raw.as_ptr(), raw.as_ptr(), raw.len()) };
    }

    pub fn remove_raw_allocations(&self, allocs: &[Mt4Obj]) {
        if !allocs.is_empty() {
            unsafe {
                mt4_residency_set_remove_allocations(
                    self.raw.as_ptr(),
                    allocs.as_ptr(),
                    allocs.len(),
                )
            };
        }
    }

    pub fn commit(&self) {
        unsafe { mt4_residency_set_commit(self.raw.as_ptr()) };
    }

    pub fn request_residency(&self) {
        unsafe { mt4_residency_set_request_residency(self.raw.as_ptr()) };
    }

    pub fn end_residency(&self) {
        unsafe { mt4_residency_set_end_residency(self.raw.as_ptr()) };
    }

    pub fn allocation_count(&self) -> u64 {
        unsafe { mt4_residency_set_allocation_count(self.raw.as_ptr()) }
    }

    pub fn allocated_size(&self) -> u64 {
        unsafe { mt4_residency_set_allocated_size(self.raw.as_ptr()) }
    }
}

impl Mt4CounterHeap {
    pub fn resolve_range_u64(&self, start: u32, count: u32) -> Vec<u64> {
        if count == 0 || start.checked_add(count).is_none_or(|end| end > self.count) {
            return Vec::new();
        }
        let mut out = vec![0u64; count as usize];
        let byte_cap = out.len() * core::mem::size_of::<u64>();
        let written = unsafe {
            mt4_counter_heap_resolve_range(
                self.raw.as_ptr(),
                start,
                count,
                out.as_mut_ptr() as *mut c_void,
                byte_cap,
            )
        };
        out.truncate(written / core::mem::size_of::<u64>());
        out
    }
}

/// Thread-affine command allocator (`Send + !Sync`).
pub struct Mt4CommandAllocator {
    raw: NonNull<c_void>,
    _not_sync: PhantomData<Cell<()>>,
}

unsafe impl Send for Mt4CommandAllocator {}

impl Drop for Mt4CommandAllocator {
    fn drop(&mut self) {
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

impl Mt4CommandAllocator {
    pub fn raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }

    pub fn allocated_size(&self) -> u64 {
        unsafe { mt4_command_allocator_allocated_size(self.raw.as_ptr()) }
    }

    pub fn reset(&mut self) {
        unsafe { mt4_command_allocator_reset(self.raw.as_ptr()) };
    }
}

/// Thread-affine command buffer (`Send + !Sync`).
pub struct Mt4CommandBuffer {
    raw: NonNull<c_void>,
    _not_sync: PhantomData<Cell<()>>,
}

unsafe impl Send for Mt4CommandBuffer {}

impl Drop for Mt4CommandBuffer {
    fn drop(&mut self) {
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

impl Mt4CommandBuffer {
    pub fn raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }

    pub fn begin(&mut self, allocator: &mut Mt4CommandAllocator) {
        unsafe { mt4_command_buffer_begin(self.raw.as_ptr(), allocator.raw()) };
    }

    pub fn end(&mut self) {
        unsafe { mt4_command_buffer_end(self.raw.as_ptr()) };
    }

    pub fn use_residency_set(&mut self, set: &Mt4ResidencySet) {
        unsafe { mt4_command_buffer_use_residency_set(self.raw.as_ptr(), set.raw()) };
    }

    pub fn use_residency_sets(&mut self, sets: &[&Mt4ResidencySet]) {
        if sets.is_empty() {
            return;
        }
        let raw: Vec<Mt4Obj> = sets.iter().map(|s| s.raw()).collect();
        unsafe {
            mt4_command_buffer_use_residency_sets(self.raw.as_ptr(), raw.as_ptr(), raw.len())
        };
    }

    pub fn compute_encoder(&mut self) -> Result<Mt4ComputeEncoder<'_>, HalError> {
        let ptr = unsafe { mt4_command_buffer_compute_encoder(self.raw.as_ptr()) };
        NonNull::new(ptr)
            .map(|p| unsafe { Mt4ComputeEncoder::from_raw(p) })
            .ok_or(HalError::AllocationFailed("MTL4ComputeCommandEncoder"))
    }

    pub fn render_encoder(
        &mut self,
        desc: &RenderPassDesc<'_>,
    ) -> Result<Mt4RenderEncoder<'_>, HalError> {
        self.render_encoder_with_options(desc, Mt4RenderEncoderOptions::NONE)
    }

    pub fn render_encoder_with_options(
        &mut self,
        desc: &RenderPassDesc<'_>,
        options: Mt4RenderEncoderOptions,
    ) -> Result<Mt4RenderEncoder<'_>, HalError> {
        if desc.color_attachments.len() > 8 {
            return Err(HalError::InvalidArgument(format!(
                "render pass color attachment count {} exceeds Metal limit 8",
                desc.color_attachments.len()
            )));
        }
        let mut raw_desc = Mt4RenderPassDesc {
            color_attachments: [Mt4ColorAttachmentDesc::default(); 8],
            color_attachment_count: desc.color_attachments.len() as u32,
            has_depth_attachment: desc.depth_attachment.is_some(),
            depth_attachment: Mt4DepthAttachmentDesc::default(),
            has_stencil_attachment: desc.stencil_attachment.is_some(),
            stencil_attachment: Mt4StencilAttachmentDesc::default(),
            render_target_width: desc.render_target_width,
            render_target_height: desc.render_target_height,
            render_target_array_length: desc.render_target_array_length,
            default_raster_sample_count: desc.default_raster_sample_count,
            visibility_result_buffer: desc
                .visibility_result_buffer
                .map_or(core::ptr::null_mut(), |b| b.raw()),
            visibility_result_type: desc.visibility_result_type as u32,
            support_color_attachment_mapping: desc.support_color_attachment_mapping,
        };
        for (i, ca) in desc.color_attachments.iter().take(8).enumerate() {
            raw_desc.color_attachments[i] = Mt4ColorAttachmentDesc {
                texture: ca.texture.map_or(core::ptr::null_mut(), |t| t.raw()),
                level: ca.level,
                slice: ca.slice,
                depth_plane: ca.depth_plane,
                load_action: ca.load_action as u32,
                store_action: ca.store_action as u32,
                clear_color: ca.clear_color,
            };
        }
        if let Some(da) = &desc.depth_attachment {
            raw_desc.depth_attachment = Mt4DepthAttachmentDesc {
                texture: da.texture.raw(),
                level: da.level,
                slice: da.slice,
                depth_plane: da.depth_plane,
                load_action: da.load_action as u32,
                store_action: da.store_action as u32,
                clear_depth: da.clear_depth,
            };
        }
        if let Some(sa) = &desc.stencil_attachment {
            raw_desc.stencil_attachment = Mt4StencilAttachmentDesc {
                texture: sa.texture.raw(),
                level: sa.level,
                slice: sa.slice,
                depth_plane: sa.depth_plane,
                load_action: sa.load_action as u32,
                store_action: sa.store_action as u32,
                clear_stencil: sa.clear_stencil,
            };
        }

        let ptr = unsafe {
            mt4_command_buffer_render_encoder(self.raw.as_ptr(), &raw_desc, options.0)
        };
        NonNull::new(ptr)
            .map(|p| unsafe { Mt4RenderEncoder::from_raw(p) })
            .ok_or(HalError::AllocationFailed("MTL4RenderCommandEncoder"))
    }

    pub fn write_timestamp(&mut self, counter_heap: &Mt4CounterHeap, index: u32) {
        unsafe {
            mt4_command_buffer_write_timestamp(self.raw.as_ptr(), counter_heap.raw(), index)
        };
    }

    pub fn resolve_multisample_texture(
        &mut self,
        src: &Mt4Texture,
        src_level: u32,
        src_slice: u32,
        dst: &Mt4Texture,
        dst_level: u32,
        dst_slice: u32,
    ) -> Result<(), HalError> {
        let ok = unsafe {
            mt4_command_buffer_resolve_texture(
                self.raw.as_ptr(),
                src.raw(),
                src_level,
                src_slice,
                dst.raw(),
                dst_level,
                dst_slice,
            )
        };
        if ok {
            Ok(())
        } else {
            Err(HalError::AllocationFailed("MTL4RenderCommandEncoder resolve"))
        }
    }

    pub fn resolve_counter_heap(
        &mut self,
        counter_heap: &Mt4CounterHeap,
        range: core::ops::Range<u32>,
        dst_buffer: &Mt4Buffer,
        dst_offset: u64,
        wait_fence: Option<&Mt4Fence>,
        update_fence: Option<&Mt4Fence>,
    ) -> Result<(), HalError> {
        if range.start > range.end || range.end > counter_heap.count() {
            return Err(HalError::InvalidArgument(format!(
                "counter heap resolve range {:?} exceeds heap count {}",
                range,
                counter_heap.count()
            )));
        }
        let count = range.end - range.start;
        if count == 0 {
            return Ok(());
        }
        let entry_size = counter_heap.entry_size().max(8);
        let needed_bytes = (count as u64)
            .checked_mul(entry_size)
            .ok_or_else(|| HalError::InvalidArgument("counter heap resolve byte size overflow".into()))?;
        let dst_len = dst_buffer.len();
        if dst_offset > dst_len || needed_bytes > dst_len - dst_offset {
            return Err(HalError::InvalidArgument(format!(
                "counter heap resolve dst range [{}..+{}) exceeds buffer length {}",
                dst_offset, needed_bytes, dst_len
            )));
        }
        let dst_va = dst_buffer
            .gpu_address()
            .checked_add(dst_offset)
            .ok_or_else(|| HalError::InvalidArgument("counter heap resolve dst GPU address overflow".into()))?;
        unsafe {
            mt4_command_buffer_resolve_counter_heap(
                self.raw.as_ptr(),
                counter_heap.raw(),
                range.start,
                count,
                dst_va,
                dst_len - dst_offset,
                wait_fence.map_or(core::ptr::null_mut(), |f| f.raw()),
                update_fence.map_or(core::ptr::null_mut(), |f| f.raw()),
            )
        };
        Ok(())
    }
}

/// Thread-affine Metal 4 argument table (`Send + !Sync`).
pub struct Mt4ArgumentTable {
    raw: NonNull<c_void>,
    _not_sync: PhantomData<Cell<()>>,
}

unsafe impl Send for Mt4ArgumentTable {}

impl Drop for Mt4ArgumentTable {
    fn drop(&mut self) {
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

impl Mt4ArgumentTable {
    #[inline]
    pub fn raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }

    #[inline]
    pub fn set_address(&mut self, gpu_address: u64, index: u32) {
        unsafe { mt4_argument_table_set_address(self.raw.as_ptr(), gpu_address, index) };
    }

    #[inline]
    pub fn set_address_with_stride(&mut self, gpu_address: u64, stride: u32, index: u32) {
        unsafe {
            mt4_argument_table_set_address_with_stride(
                self.raw.as_ptr(),
                gpu_address,
                stride,
                index,
            )
        };
    }

    #[inline]
    pub fn set_resource(&mut self, resource_id: u64, buffer_index: u32) {
        unsafe { mt4_argument_table_set_resource(self.raw.as_ptr(), resource_id, buffer_index) };
    }

    #[inline]
    pub fn set_texture(&mut self, texture: &Mt4Texture, index: u32) {
        unsafe {
            mt4_argument_table_set_texture(self.raw.as_ptr(), texture.gpu_resource_id(), index)
        };
    }

    #[inline]
    pub fn set_texture_id(&mut self, resource_id: u64, index: u32) {
        unsafe { mt4_argument_table_set_texture(self.raw.as_ptr(), resource_id, index) };
    }

    #[inline]
    pub fn set_sampler_state(&mut self, sampler: &Mt4SamplerState, index: u32) {
        unsafe {
            mt4_argument_table_set_sampler_state(
                self.raw.as_ptr(),
                sampler.gpu_resource_id(),
                index,
            )
        };
    }

    #[inline]
    pub fn set_sampler_id(&mut self, resource_id: u64, index: u32) {
        unsafe { mt4_argument_table_set_sampler_state(self.raw.as_ptr(), resource_id, index) };
    }
}

/// Thread-safe Metal 4 command queue with internal submission mutex (`Send + Sync`).
pub struct Mt4CommandQueue {
    raw: NonNull<c_void>,
    submit_lock: Mutex<()>,
}

unsafe impl Send for Mt4CommandQueue {}
unsafe impl Sync for Mt4CommandQueue {}

impl Drop for Mt4CommandQueue {
    fn drop(&mut self) {
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

impl Mt4CommandQueue {
    pub fn raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }

    pub fn commit(&self, buffers: &[&Mt4CommandBuffer]) {
        if buffers.is_empty() {
            return;
        }
        let raw: Vec<Mt4Obj> = buffers.iter().map(|b| b.raw()).collect();
        let _guard = self.submit_lock.lock().unwrap();
        unsafe { mt4_command_queue_commit(self.raw.as_ptr(), raw.as_ptr(), raw.len()) };
    }

    pub fn signal_event(&self, event: &Mt4SharedEvent, value: u64) {
        let _guard = self.submit_lock.lock().unwrap();
        unsafe { mt4_command_queue_signal_event(self.raw.as_ptr(), event.raw(), value) };
    }

    pub fn wait_event(&self, event: &Mt4SharedEvent, value: u64) {
        let _guard = self.submit_lock.lock().unwrap();
        unsafe { mt4_command_queue_wait_for_event(self.raw.as_ptr(), event.raw(), value) };
    }

    pub fn signal_drawable(&self, drawable: &Mt4Drawable) {
        let _guard = self.submit_lock.lock().unwrap();
        unsafe { mt4_command_queue_signal_drawable(self.raw.as_ptr(), drawable.raw()) };
    }

    pub fn wait_drawable(&self, drawable: &Mt4Drawable) {
        let _guard = self.submit_lock.lock().unwrap();
        unsafe { mt4_command_queue_wait_for_drawable(self.raw.as_ptr(), drawable.raw()) };
    }

    pub fn add_residency_set(&self, set: &Mt4ResidencySet) {
        let _guard = self.submit_lock.lock().unwrap();
        unsafe { mt4_command_queue_add_residency_set(self.raw.as_ptr(), set.raw()) };
    }

    pub fn remove_residency_set(&self, set: &Mt4ResidencySet) {
        let _guard = self.submit_lock.lock().unwrap();
        unsafe { mt4_command_queue_remove_residency_set(self.raw.as_ptr(), set.raw()) };
    }
}

impl Mt4Device {
    pub fn create_system_default() -> Result<Self, HalError> {
        let ptr = unsafe { mt4_create_system_default_device() };
        let raw = NonNull::new(ptr).ok_or(HalError::NoMetalDevice)?;
        let dev = Self { raw };
        if !dev.supports_metal4() {
            return Err(HalError::Metal4Unsupported);
        }
        Ok(dev)
    }

    #[inline]
    pub fn supports_metal4(&self) -> bool {
        unsafe { mt4_device_supports_metal4(self.raw.as_ptr()) }
    }

    pub fn name(&self) -> String {
        let mut buf = [0 as c_char; 256];
        unsafe { mt4_device_name(self.raw.as_ptr(), buf.as_mut_ptr(), buf.len()) };
        err_from_buf(&buf)
    }

    #[inline]
    pub fn recommended_max_working_set_size(&self) -> u64 {
        unsafe { mt4_device_recommended_max_working_set_size(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn registry_id(&self) -> u64 {
        unsafe { mt4_device_registry_id(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn max_buffer_length(&self) -> u64 {
        unsafe { mt4_device_max_buffer_length(self.raw.as_ptr()) }
    }

    pub fn new_buffer(&self, length: u64, options: Mt4ResourceOptions) -> Result<Mt4Buffer, HalError> {
        let ptr = unsafe { mt4_device_new_buffer(self.raw.as_ptr(), length, options.0) };
        NonNull::new(ptr)
            .map(|raw| Mt4Buffer { raw })
            .ok_or(HalError::AllocationFailed("MTLBuffer"))
    }

    pub fn new_buffer_with_bytes(
        &self,
        bytes: &[u8],
        options: Mt4ResourceOptions,
    ) -> Result<Mt4Buffer, HalError> {
        let ptr = unsafe {
            mt4_device_new_buffer_with_bytes(
                self.raw.as_ptr(),
                bytes.as_ptr() as *const c_void,
                bytes.len() as u64,
                options.0,
            )
        };
        NonNull::new(ptr)
            .map(|raw| Mt4Buffer { raw })
            .ok_or(HalError::AllocationFailed("MTLBuffer"))
    }

    pub fn new_texture(&self, desc: &TextureDescriptor) -> Result<Mt4Texture, HalError> {
        let raw_desc = Mt4TextureDesc {
            texture_type: desc.texture_type as u32,
            pixel_format: desc.pixel_format.0,
            width: desc.width,
            height: desc.height,
            depth: desc.depth,
            mipmap_level_count: desc.mipmap_level_count,
            sample_count: desc.sample_count,
            array_length: desc.array_length,
            storage_mode: desc.storage_mode as u32,
            usage: desc.usage.0,
        };
        let ptr = unsafe { mt4_device_new_texture(self.raw.as_ptr(), &raw_desc) };
        NonNull::new(ptr)
            .map(|raw| Mt4Texture { raw })
            .ok_or(HalError::AllocationFailed("MTLTexture"))
    }

    pub fn new_sampler_state(&self, desc: &SamplerDescriptor) -> Result<Mt4SamplerState, HalError> {
        let raw_desc = Mt4SamplerDesc {
            min_filter: desc.min_filter as u32,
            mag_filter: desc.mag_filter as u32,
            mip_filter: desc.mip_filter as u32,
            s_address_mode: desc.s_address_mode as u32,
            t_address_mode: desc.t_address_mode as u32,
            r_address_mode: desc.r_address_mode as u32,
            max_anisotropy: desc.max_anisotropy,
            compare_function: desc.compare_function as u32,
            lod_min_clamp: desc.lod_min_clamp,
            lod_max_clamp: desc.lod_max_clamp,
            border_color: desc.border_color as u32,
            support_argument_buffers: desc.support_argument_buffers,
        };
        let ptr = unsafe { mt4_device_new_sampler_state(self.raw.as_ptr(), &raw_desc) };
        NonNull::new(ptr)
            .map(|raw| Mt4SamplerState { raw })
            .ok_or(HalError::AllocationFailed("MTLSamplerState"))
    }

    pub fn new_depth_stencil_state(
        &self,
        desc: &Mt4DepthStencilDesc,
    ) -> Result<Mt4DepthStencilState, HalError> {
        let ptr = unsafe { mt4_device_new_depth_stencil_state(self.raw.as_ptr(), desc) };
        NonNull::new(ptr)
            .map(|raw| Mt4DepthStencilState { raw })
            .ok_or(HalError::AllocationFailed("MTLDepthStencilState"))
    }

    pub fn new_library_with_source(&self, source: &str) -> Result<Mt4Library, HalError> {
        let c_src = CString::new(source)
            .map_err(|_| HalError::InvalidArgument("shader source contains NUL".into()))?;
        let mut err_buf = [0 as c_char; 2048];
        let ptr = unsafe {
            mt4_device_new_library_with_source(
                self.raw.as_ptr(),
                c_src.as_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        NonNull::new(ptr)
            .map(|raw| Mt4Library { raw })
            .ok_or_else(|| HalError::Metal(err_from_buf(&err_buf)))
    }

    pub fn new_library_with_data(&self, bytes: &[u8]) -> Result<Mt4Library, HalError> {
        if bytes.is_empty() {
            return Err(HalError::InvalidArgument("empty metallib bytes".into()));
        }
        let mut err_buf = [0 as c_char; 2048];
        let ptr = unsafe {
            mt4_device_new_library_with_data(
                self.raw.as_ptr(),
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        NonNull::new(ptr)
            .map(|raw| Mt4Library { raw })
            .ok_or_else(|| HalError::Metal(err_from_buf(&err_buf)))
    }

    pub fn new_shared_event(&self) -> Result<Mt4SharedEvent, HalError> {
        let ptr = unsafe { mt4_device_new_shared_event(self.raw.as_ptr()) };
        NonNull::new(ptr)
            .map(|raw| Mt4SharedEvent { raw })
            .ok_or(HalError::AllocationFailed("MTLSharedEvent"))
    }

    pub fn new_fence(&self) -> Result<Mt4Fence, HalError> {
        let ptr = unsafe { mt4_device_new_fence(self.raw.as_ptr()) };
        NonNull::new(ptr)
            .map(|raw| Mt4Fence { raw })
            .ok_or(HalError::AllocationFailed("MTLFence"))
    }

    pub fn new_residency_set(
        &self,
        initial_capacity: u32,
        label: Option<&str>,
    ) -> Result<Mt4ResidencySet, HalError> {
        let c_label = match label {
            Some(l) => Some(
                CString::new(l)
                    .map_err(|_| HalError::InvalidArgument("label contains NUL".into()))?,
            ),
            None => None,
        };
        let mut err_buf = [0 as c_char; 1024];
        let ptr = unsafe {
            mt4_device_new_residency_set(
                self.raw.as_ptr(),
                initial_capacity,
                c_label.as_ref().map_or(core::ptr::null(), |s| s.as_ptr()),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        NonNull::new(ptr)
            .map(|raw| Mt4ResidencySet { raw })
            .ok_or_else(|| HalError::Metal(err_from_buf(&err_buf)))
    }

    pub fn new_command_allocator(&self, label: Option<&str>) -> Result<Mt4CommandAllocator, HalError> {
        let c_label = match label {
            Some(l) => Some(
                CString::new(l)
                    .map_err(|_| HalError::InvalidArgument("label contains NUL".into()))?,
            ),
            None => None,
        };
        let mut err_buf = [0 as c_char; 1024];
        let ptr = unsafe {
            mt4_device_new_command_allocator(
                self.raw.as_ptr(),
                c_label.as_ref().map_or(core::ptr::null(), |s| s.as_ptr()),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        NonNull::new(ptr)
            .map(|raw| Mt4CommandAllocator {
                raw,
                _not_sync: PhantomData,
            })
            .ok_or_else(|| HalError::Metal(err_from_buf(&err_buf)))
    }

    pub fn new_command_buffer(&self) -> Result<Mt4CommandBuffer, HalError> {
        let ptr = unsafe { mt4_device_new_command_buffer(self.raw.as_ptr()) };
        NonNull::new(ptr)
            .map(|raw| Mt4CommandBuffer {
                raw,
                _not_sync: PhantomData,
            })
            .ok_or(HalError::AllocationFailed("MTL4CommandBuffer"))
    }

    pub fn new_command_queue(&self, label: Option<&str>) -> Result<Mt4CommandQueue, HalError> {
        let c_label = match label {
            Some(l) => Some(
                CString::new(l)
                    .map_err(|_| HalError::InvalidArgument("label contains NUL".into()))?,
            ),
            None => None,
        };
        let mut err_buf = [0 as c_char; 1024];
        let ptr = unsafe {
            mt4_device_new_command_queue(
                self.raw.as_ptr(),
                c_label.as_ref().map_or(core::ptr::null(), |s| s.as_ptr()),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        NonNull::new(ptr)
            .map(|raw| Mt4CommandQueue {
                raw,
                submit_lock: Mutex::new(()),
            })
            .ok_or_else(|| HalError::Metal(err_from_buf(&err_buf)))
    }

    pub fn new_argument_table(
        &self,
        desc: &ArgumentTableDescriptor,
    ) -> Result<Mt4ArgumentTable, HalError> {
        let c_label = match &desc.label {
            Some(l) => Some(
                CString::new(l.as_str())
                    .map_err(|_| HalError::InvalidArgument("label contains NUL".into()))?,
            ),
            None => None,
        };
        let raw_desc = Mt4ArgumentTableDesc {
            max_buffer_bind_count: desc.max_buffer_bind_count,
            max_texture_bind_count: desc.max_texture_bind_count,
            max_sampler_state_bind_count: desc.max_sampler_state_bind_count,
            initialize_bindings: desc.initialize_bindings,
            support_attribute_strides: desc.support_attribute_strides,
            label: c_label.as_ref().map_or(core::ptr::null(), |s| s.as_ptr()),
        };
        let mut err_buf = [0 as c_char; 1024];
        let ptr = unsafe {
            mt4_device_new_argument_table(
                self.raw.as_ptr(),
                &raw_desc,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        NonNull::new(ptr)
            .map(|raw| Mt4ArgumentTable {
                raw,
                _not_sync: PhantomData,
            })
            .ok_or_else(|| HalError::Metal(err_from_buf(&err_buf)))
    }

    pub fn new_pipeline_data_set_serializer(
        &self,
        config: Mt4SerializerConfig,
    ) -> Result<Mt4PipelineDataSetSerializer, HalError> {
        let ptr = unsafe { mt4_device_new_pipeline_data_set_serializer(self.raw.as_ptr(), config.0) };
        NonNull::new(ptr)
            .map(|raw| unsafe { Mt4PipelineDataSetSerializer::from_raw(raw) })
            .ok_or(HalError::AllocationFailed("MTL4PipelineDataSetSerializer"))
    }

    pub fn new_archive_with_file(&self, path: &Path) -> Result<Mt4Archive, HalError> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| HalError::InvalidArgument("path contains NUL".into()))?;
        let mut err_buf = [0 as c_char; 1024];
        let ptr = unsafe {
            mt4_device_new_archive_with_file(
                self.raw.as_ptr(),
                c_path.as_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        NonNull::new(ptr)
            .map(|raw| unsafe { Mt4Archive::from_raw(raw) })
            .ok_or_else(|| HalError::Metal(err_from_buf(&err_buf)))
    }

    pub fn new_compiler(
        &self,
        serializer: Option<&Mt4PipelineDataSetSerializer>,
        label: Option<&str>,
    ) -> Result<Mt4Compiler, HalError> {
        let c_label = match label {
            Some(l) => Some(
                CString::new(l)
                    .map_err(|_| HalError::InvalidArgument("label contains NUL".into()))?,
            ),
            None => None,
        };
        let mut err_buf = [0 as c_char; 1024];
        let ptr = unsafe {
            mt4_device_new_compiler(
                self.raw.as_ptr(),
                serializer.map_or(core::ptr::null_mut(), |s| s.raw()),
                c_label.as_ref().map_or(core::ptr::null(), |s| s.as_ptr()),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        NonNull::new(ptr)
            .map(|raw| unsafe { Mt4Compiler::from_raw(raw) })
            .ok_or_else(|| HalError::Metal(err_from_buf(&err_buf)))
    }

    pub fn new_counter_heap(
        &self,
        heap_type: Mt4CounterHeapType,
        count: u32,
    ) -> Result<Mt4CounterHeap, HalError> {
        let mut err_buf = [0 as c_char; 1024];
        let ptr = unsafe {
            mt4_device_new_counter_heap(
                self.raw.as_ptr(),
                heap_type as u32,
                count,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        let entry_size = self.size_of_counter_heap_entry(heap_type);
        NonNull::new(ptr)
            .map(|raw| Mt4CounterHeap {
                raw,
                count,
                entry_size,
            })
            .ok_or_else(|| HalError::Metal(err_from_buf(&err_buf)))
    }

    pub fn size_of_counter_heap_entry(&self, heap_type: Mt4CounterHeapType) -> u64 {
        unsafe { mt4_device_size_of_counter_heap_entry(self.raw.as_ptr(), heap_type as u32) }
    }

    pub fn heap_buffer_size_and_align(
        &self,
        length: u64,
        options: Mt4ResourceOptions,
    ) -> Mt4SizeAndAlign {
        unsafe { mt4_device_heap_buffer_size_and_align(self.raw.as_ptr(), length, options.0) }
    }

    pub fn heap_texture_size_and_align(&self, desc: &TextureDescriptor) -> Mt4SizeAndAlign {
        let raw_desc = Mt4TextureDesc {
            texture_type: desc.texture_type as u32,
            pixel_format: desc.pixel_format.0,
            width: desc.width,
            height: desc.height,
            depth: desc.depth,
            mipmap_level_count: desc.mipmap_level_count,
            sample_count: desc.sample_count,
            array_length: desc.array_length,
            storage_mode: desc.storage_mode as u32,
            usage: desc.usage.0,
        };
        unsafe { mt4_device_heap_texture_size_and_align(self.raw.as_ptr(), &raw_desc) }
    }

    pub fn new_heap(&self, desc: &HeapDescriptor) -> Result<Mt4Heap, HalError> {
        let raw_desc = Mt4HeapDesc {
            size: desc.size,
            storage_mode: desc.storage_mode as u32,
            cpu_cache_mode: desc.cpu_cache_mode as u32,
            hazard_tracking_mode: desc.hazard_tracking_mode as u32,
            heap_type: desc.heap_type as u32,
        };
        let ptr = unsafe { mt4_device_new_heap(self.raw.as_ptr(), &raw_desc) };
        NonNull::new(ptr)
            .map(|raw| Mt4Heap { raw })
            .ok_or(HalError::AllocationFailed("MTLHeap"))
    }
}
