//! DXGI SwapChain backed by `CAMetalLayer` (via optional `MetalLayerProvider`) + persistent offscreen backbuffers.

use core::ffi::c_void;
use std::sync::{Arc, Mutex};

use mt4_hal::{
    Mt4Allocation, Mt4CommandAllocator, Mt4CommandBuffer, Mt4Device, Mt4MetalLayer, Mt4Origin,
    Mt4PixelFormat, Mt4Size, Mt4Stages, Mt4StorageMode, Mt4TextureType, Mt4TextureUsage,
    Mt4VisibilityOptions, TextureDescriptor,
};
use mt4_wire::{Handle, ResourceTag};

use crate::command_queue::CommandQueueState;
use crate::dxgi_format::dxgi_to_mt4_color_format;
use crate::resource::ResourceState;
use crate::status::{Mt4Error, Mt4Result};

pub struct MetalViewSurface {
    pub layer: Mt4MetalLayer,
    opaque_view: usize,
    release_fn: Option<unsafe fn(*mut c_void)>,
}

unsafe impl Send for MetalViewSurface {}
unsafe impl Sync for MetalViewSurface {}

impl MetalViewSurface {
    /// # Safety
    /// `layer` must be a valid `CAMetalLayer *` and `release_fn` (if provided) must safely release `opaque_view`.
    pub unsafe fn new(
        layer: Mt4MetalLayer,
        opaque_view: *mut c_void,
        release_fn: Option<unsafe fn(*mut c_void)>,
    ) -> Self {
        Self {
            layer,
            opaque_view: opaque_view as usize,
            release_fn,
        }
    }
}

impl Drop for MetalViewSurface {
    fn drop(&mut self) {
        if let Some(rel) = self.release_fn {
            if self.opaque_view != 0 {
                unsafe { rel(self.opaque_view as *mut c_void) };
            }
        }
    }
}

pub trait MetalLayerProvider: Send + Sync {
    fn create_layer_for_hwnd(
        &self,
        hwnd: u64,
        device: &Mt4Device,
    ) -> Mt4Result<Option<MetalViewSurface>>;
}

struct PresentSlot {
    alloc: Mt4CommandAllocator,
    cmd_buf: Mt4CommandBuffer,
    last_epoch: u64,
}

struct SwapChainInner {
    width: u32,
    height: u32,
    dxgi_format: u32,
    mt4_format: Mt4PixelFormat,
    buffer_count: u32,
    current_index: u32,
    backbuffer_handles: Vec<Handle<ResourceTag>>,
    slots: Vec<PresentSlot>,
}

pub struct SwapChainState {
    pub queue: Arc<CommandQueueState>,
    surface: Option<MetalViewSurface>,
    inner: Mutex<SwapChainInner>,
}

impl SwapChainState {
    pub fn new(
        queue: Arc<CommandQueueState>,
        hwnd: u64,
        width: u32,
        height: u32,
        dxgi_format: u32,
        buffer_count: u32,
    ) -> Mt4Result<Self> {
        if buffer_count == 0 || buffer_count > 4 {
            return Err(Mt4Error::InvalidArg(format!(
                "SwapChain buffer_count {buffer_count} must be in 1..=4"
            )));
        }
        let mt4_format = dxgi_to_mt4_color_format(dxgi_format).ok_or_else(|| {
            Mt4Error::InvalidArg(format!("unsupported SwapChain DXGI_FORMAT {dxgi_format}"))
        })?;
        let w = width.max(1);
        let h = height.max(1);

        let surface = if let Some(provider) = &queue.device.layer_provider {
            provider.create_layer_for_hwnd(hwnd, &queue.device.hal)?
        } else {
            None
        };
        if let Some(surf) = &surface {
            surf.layer
                .configure(&queue.device.hal, mt4_format, w, h, false, true);
        }

        let (backbuffer_handles, slots) =
            allocate_backbuffers(&queue, w, h, dxgi_format, mt4_format, buffer_count)?;

        Ok(Self {
            queue,
            surface,
            inner: Mutex::new(SwapChainInner {
                width: w,
                height: h,
                dxgi_format,
                mt4_format,
                buffer_count,
                current_index: 0,
                backbuffer_handles,
                slots,
            }),
        })
    }

    pub fn backbuffer_raw_handles(&self) -> [u64; 4] {
        let guard = self.inner.lock().unwrap();
        let mut out = [0u64; 4];
        for (i, h) in guard.backbuffer_handles.iter().take(4).enumerate() {
            out[i] = h.raw();
        }
        out
    }

    pub fn current_back_buffer_index(&self) -> u32 {
        self.inner.lock().unwrap().current_index
    }

    pub fn present(&self, _sync_interval: u32, _flags: u32) -> Mt4Result<()> {
        let mut guard = self.inner.lock().unwrap();
        let idx = guard.current_index as usize;
        let buffer_count = guard.buffer_count;
        let bb_handle = guard.backbuffer_handles[idx];

        if let Some(surf) = &self.surface {
            if let Some(drawable) = surf.layer.next_drawable() {
                if let Some(dst_tex) = drawable.texture() {
                    let bb_res = self
                        .queue
                        .device
                        .tables
                        .resources
                        .get(bb_handle)
                        .ok_or_else(|| Mt4Error::Fail("SwapChain backbuffer missing".into()))?;
                    let src_tex = bb_res
                        .as_texture()
                        .ok_or_else(|| Mt4Error::Fail("SwapChain backbuffer not texture".into()))?;

                    let copy_w = src_tex.width().min(dst_tex.width()).max(1);
                    let copy_h = src_tex.height().min(dst_tex.height()).max(1);

                    let slot = &mut guard.slots[idx];
                    if slot.last_epoch > 0 {
                        self.queue.tracker.wait_epoch(slot.last_epoch, 5_000);
                    }
                    slot.alloc.reset();
                    slot.cmd_buf.begin(&mut slot.alloc);
                    slot.cmd_buf
                        .use_residency_set(self.queue.device.residency.residency_set());

                    {
                        let mut enc = slot.cmd_buf.compute_encoder()?;
                        enc.barrier_after_queue_stages(
                            Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
                            Mt4Stages::BLIT,
                            Mt4VisibilityOptions::DEVICE,
                        );
                        enc.copy_texture_to_texture(
                            src_tex,
                            0,
                            0,
                            Mt4Origin { x: 0, y: 0, z: 0 },
                            Mt4Size {
                                width: copy_w as u64,
                                height: copy_h as u64,
                                depth: 1,
                            },
                            &dst_tex,
                            0,
                            0,
                            Mt4Origin { x: 0, y: 0, z: 0 },
                        );
                        enc.end();
                    }
                    slot.cmd_buf.end();

                    let epoch = self.queue.execute_present(&drawable, &slot.cmd_buf);
                    slot.last_epoch = epoch;

                    drawable.present();
                }
            }
        }

        guard.current_index = (guard.current_index + 1) % buffer_count;
        Ok(())
    }

    pub fn resize_buffers(
        &self,
        buffer_count: u32,
        width: u32,
        height: u32,
        dxgi_format: u32,
    ) -> Mt4Result<[u64; 4]> {
        let mut guard = self.inner.lock().unwrap();
        if buffer_count == 0 || buffer_count > 4 {
            return Err(Mt4Error::InvalidArg(format!(
                "SwapChain ResizeBuffers buffer_count {buffer_count} must be in 1..=4"
            )));
        }
        let new_count = buffer_count;
        let new_dxgi = if dxgi_format == 0 {
            guard.dxgi_format
        } else {
            dxgi_format
        };
        let mt4_format = dxgi_to_mt4_color_format(new_dxgi).ok_or_else(|| {
            Mt4Error::InvalidArg(format!("unsupported SwapChain DXGI_FORMAT {new_dxgi}"))
        })?;
        let w = if width == 0 { guard.width } else { width };
        let h = if height == 0 { guard.height } else { height };

        // Wait for bound queue idle before retiring old backbuffers.
        let last = self.queue.tracker.last_submitted();
        if last > 0 {
            self.queue.tracker.wait_epoch(last, 10_000);
        }

        let trackers = self.queue.device.queue_trackers();
        for old_h in guard.backbuffer_handles.drain(..) {
            if let Some(res) = self.queue.device.tables.resources.remove(old_h) {
                let raw = res.allocation_raw();
                self.queue.device.unregister_resource_va(&res);
                self.queue.device.residency.retire_allocation(
                    &trackers,
                    raw,
                    Box::new(res),
                );
            }
        }
        self.queue.device.residency.commit_pending();

        if let Some(surf) = &self.surface {
            surf.layer
                .configure(&self.queue.device.hal, mt4_format, w, h, false, true);
        }

        let (handles, slots) =
            allocate_backbuffers(&self.queue, w, h, new_dxgi, mt4_format, new_count)?;
        guard.width = w;
        guard.height = h;
        guard.dxgi_format = new_dxgi;
        guard.mt4_format = mt4_format;
        guard.buffer_count = new_count;
        guard.current_index = 0;
        guard.backbuffer_handles = handles;
        guard.slots = slots;

        let mut out = [0u64; 4];
        for (i, hh) in guard.backbuffer_handles.iter().take(4).enumerate() {
            out[i] = hh.raw();
        }
        Ok(out)
    }
}

impl Drop for SwapChainState {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inner.lock() {
            let trackers = self.queue.device.queue_trackers();
            for h in guard.backbuffer_handles.drain(..) {
                if let Some(res) = self.queue.device.tables.resources.remove(h) {
                    let raw = res.allocation_raw();
                    self.queue.device.unregister_resource_va(&res);
                    self.queue.device.residency.retire_allocation(
                        &trackers,
                        raw,
                        Box::new(res),
                    );
                }
            }
        }
    }
}

fn allocate_backbuffers(
    queue: &CommandQueueState,
    width: u32,
    height: u32,
    dxgi_format: u32,
    mt4_format: Mt4PixelFormat,
    buffer_count: u32,
) -> Mt4Result<(Vec<Handle<ResourceTag>>, Vec<PresentSlot>)> {
    let mut handles = Vec::with_capacity(buffer_count as usize);
    let mut slots = Vec::with_capacity(buffer_count as usize);
    for _ in 0..buffer_count {
        let tex = queue.device.hal.new_texture(&TextureDescriptor {
            texture_type: Mt4TextureType::D2,
            pixel_format: mt4_format,
            width,
            height,
            depth: 1,
            mipmap_level_count: 1,
            sample_count: 1,
            array_length: 1,
            storage_mode: Mt4StorageMode::Private,
            usage: Mt4TextureUsage::RENDER_TARGET
                | Mt4TextureUsage::SHADER_READ
                | Mt4TextureUsage::SHADER_WRITE
                | Mt4TextureUsage::PIXEL_FORMAT_VIEW,
        })?;
        let raw_alloc = tex.allocation_raw();
        let res = Arc::new(ResourceState::from_swapchain_texture(
            tex,
            width,
            height,
            dxgi_format,
            mt4_format,
        ));
        queue.device.residency.add_allocation(&RawTexAlloc(raw_alloc));
        let h = queue.device.tables.resources.insert(res.clone());
        queue.device.register_resource_handle(&res, h.raw());
        handles.push(h);

        let alloc = queue.device.hal.new_command_allocator(Some("swapchain_alloc"))?;
        let cmd_buf = queue.device.hal.new_command_buffer()?;
        slots.push(PresentSlot {
            alloc,
            cmd_buf,
            last_epoch: 0,
        });
    }
    queue.device.residency.commit_pending();
    Ok((handles, slots))
}

struct RawTexAlloc(*mut c_void);
impl Mt4Allocation for RawTexAlloc {
    fn allocation_raw(&self) -> *mut c_void {
        self.0
    }
}
