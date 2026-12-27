use core::ffi::c_void;
use core::ptr::NonNull;

use mt4_sys::*;

use crate::types::Mt4PixelFormat;
use crate::{Mt4Device, Mt4ResidencySet, Mt4Texture};

/// Owned `CAMetalDrawable` (`Send + Sync`).
pub struct Mt4Drawable {
    raw: NonNull<c_void>,
}

unsafe impl Send for Mt4Drawable {}
unsafe impl Sync for Mt4Drawable {}

impl Drop for Mt4Drawable {
    fn drop(&mut self) {
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

impl Mt4Drawable {
    pub fn raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }

    pub fn texture(&self) -> Option<Mt4Texture> {
        let ptr = unsafe { mt4_drawable_texture(self.raw.as_ptr()) };
        NonNull::new(ptr).map(|p| unsafe { Mt4Texture::from_raw(p) })
    }

    pub fn present(&self) {
        unsafe { mt4_drawable_present(self.raw.as_ptr()) };
    }
}

/// Non-owning handle to a `CAMetalLayer *` owned by `winemac.so`.
/// Caller must guarantee the underlying `CAMetalLayer` outlives calls on this wrapper.
#[derive(Copy, Clone)]
pub struct Mt4MetalLayer {
    raw: NonNull<c_void>,
}

unsafe impl Send for Mt4MetalLayer {}
unsafe impl Sync for Mt4MetalLayer {}

impl Mt4MetalLayer {
    /// # Safety
    /// `ptr` must be a valid `CAMetalLayer *` for the lifetime of the swapchain.
    pub unsafe fn from_raw(ptr: *mut c_void) -> Option<Self> {
        NonNull::new(ptr).map(|raw| Self { raw })
    }

    pub fn configure(
        &self,
        device: &Mt4Device,
        pixel_format: Mt4PixelFormat,
        width: u32,
        height: u32,
        framebuffer_only: bool,
        display_sync: bool,
    ) {
        unsafe {
            mt4_metal_layer_configure(
                self.raw.as_ptr(),
                device.raw(),
                pixel_format.0,
                width,
                height,
                framebuffer_only,
                display_sync,
            )
        };
    }

    pub fn next_drawable(&self) -> Option<Mt4Drawable> {
        let ptr = unsafe { mt4_metal_layer_next_drawable(self.raw.as_ptr()) };
        NonNull::new(ptr).map(|raw| Mt4Drawable { raw })
    }

    pub fn residency_set(&self) -> Option<Mt4ResidencySet> {
        let ptr = unsafe { mt4_metal_layer_residency_set(self.raw.as_ptr()) };
        NonNull::new(ptr).map(|raw| unsafe { Mt4ResidencySet::from_raw(raw) })
    }
}
