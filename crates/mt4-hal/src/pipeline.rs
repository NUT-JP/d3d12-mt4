use alloc::ffi::CString;
use core::ffi::c_char;
use core::ptr::NonNull;
use std::ffi::CStr;
use std::path::Path;

use mt4_sys::*;

use crate::types::*;
use crate::{
    err_from_buf, HalError, Mt4Buffer, Mt4ComputePipeline, Mt4Library, Mt4RenderPipeline,
    Mt4Texture,
};

extern crate alloc;

pub struct RenderColorAttachmentDesc {
    pub pixel_format: Mt4PixelFormat,
    pub blending_enabled: bool,
    pub source_rgb_blend_factor: Mt4BlendFactor,
    pub destination_rgb_blend_factor: Mt4BlendFactor,
    pub rgb_blend_operation: Mt4BlendOperation,
    pub source_alpha_blend_factor: Mt4BlendFactor,
    pub destination_alpha_blend_factor: Mt4BlendFactor,
    pub alpha_blend_operation: Mt4BlendOperation,
    pub write_mask: u32,
}

impl Default for RenderColorAttachmentDesc {
    fn default() -> Self {
        Self {
            pixel_format: Mt4PixelFormat::INVALID,
            blending_enabled: false,
            source_rgb_blend_factor: Mt4BlendFactor::One,
            destination_rgb_blend_factor: Mt4BlendFactor::Zero,
            rgb_blend_operation: Mt4BlendOperation::Add,
            source_alpha_blend_factor: Mt4BlendFactor::One,
            destination_alpha_blend_factor: Mt4BlendFactor::Zero,
            alpha_blend_operation: Mt4BlendOperation::Add,
            write_mask: 0xf,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VertexAttributeDesc {
    pub format: Mt4VertexFormat,
    pub offset: u32,
    pub buffer_index: u32,
}

#[derive(Clone, Debug)]
pub struct VertexBufferLayoutDesc {
    pub buffer_index: u32,
    pub stride: u32,
    pub step_function: Mt4VertexStepFunction,
    pub step_rate: u32,
}

pub struct RenderPipelineDescriptor<'a> {
    pub vertex_library: &'a Mt4Library,
    pub vertex_function: &'a str,
    pub fragment_library: Option<&'a Mt4Library>,
    pub fragment_function: Option<&'a str>,
    pub color_attachments: Vec<RenderColorAttachmentDesc>,
    pub raster_sample_count: u32,
    pub rasterization_enabled: bool,
    pub input_primitive_topology: Mt4PrimitiveTopologyClass,
    pub vertex_attributes: Vec<VertexAttributeDesc>,
    pub vertex_layouts: Vec<VertexBufferLayoutDesc>,
    pub label: Option<&'a str>,
}

pub struct ColorAttachmentPassDesc<'a> {
    pub texture: Option<&'a Mt4Texture>,
    pub level: u32,
    pub slice: u32,
    pub depth_plane: u32,
    pub load_action: Mt4LoadAction,
    pub store_action: Mt4StoreAction,
    pub clear_color: [f64; 4],
}

pub struct DepthAttachmentPassDesc<'a> {
    pub texture: &'a Mt4Texture,
    pub level: u32,
    pub slice: u32,
    pub depth_plane: u32,
    pub load_action: Mt4LoadAction,
    pub store_action: Mt4StoreAction,
    pub clear_depth: f64,
}

pub struct StencilAttachmentPassDesc<'a> {
    pub texture: &'a Mt4Texture,
    pub level: u32,
    pub slice: u32,
    pub depth_plane: u32,
    pub load_action: Mt4LoadAction,
    pub store_action: Mt4StoreAction,
    pub clear_stencil: u32,
}

pub struct RenderPassDesc<'a> {
    pub color_attachments: Vec<ColorAttachmentPassDesc<'a>>,
    pub depth_attachment: Option<DepthAttachmentPassDesc<'a>>,
    pub stencil_attachment: Option<StencilAttachmentPassDesc<'a>>,
    pub render_target_width: u32,
    pub render_target_height: u32,
    pub render_target_array_length: u32,
    pub default_raster_sample_count: u32,
    pub visibility_result_buffer: Option<&'a Mt4Buffer>,
    pub visibility_result_type: Mt4VisibilityResultType,
    pub support_color_attachment_mapping: bool,
}

impl Default for RenderPassDesc<'_> {
    fn default() -> Self {
        Self {
            color_attachments: Vec::new(),
            depth_attachment: None,
            stencil_attachment: None,
            render_target_width: 0,
            render_target_height: 0,
            render_target_array_length: 0,
            default_raster_sample_count: 0,
            visibility_result_buffer: None,
            visibility_result_type: Mt4VisibilityResultType::Reset,
            support_color_attachment_mapping: false,
        }
    }
}

/// Thread-safe `MTL4PipelineDataSetSerializer` (`Send + Sync`).
pub struct Mt4PipelineDataSetSerializer {
    raw: NonNull<core::ffi::c_void>,
}

unsafe impl Send for Mt4PipelineDataSetSerializer {}
unsafe impl Sync for Mt4PipelineDataSetSerializer {}

impl Clone for Mt4PipelineDataSetSerializer {
    fn clone(&self) -> Self {
        let ptr = unsafe { mt4_retain(self.raw.as_ptr()) };
        Self {
            raw: NonNull::new(ptr).expect("mt4_retain returned null"),
        }
    }
}

impl Drop for Mt4PipelineDataSetSerializer {
    fn drop(&mut self) {
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

impl Mt4PipelineDataSetSerializer {
    pub(crate) unsafe fn from_raw(raw: NonNull<core::ffi::c_void>) -> Self {
        Self { raw }
    }

    pub fn raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }

    pub fn flush_to_file(&self, path: &Path) -> Result<(), HalError> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| HalError::InvalidArgument("path contains interior NUL".into()))?;
        let mut err_buf = [0 as c_char; 1024];
        let ok = unsafe {
            mt4_pipeline_data_set_serializer_flush_to_file(
                self.raw.as_ptr(),
                c_path.as_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if !ok {
            return Err(HalError::Metal(err_from_buf(&err_buf)));
        }
        Ok(())
    }
}

/// Thread-safe read-only `MTL4Archive` (`Send + Sync`).
pub struct Mt4Archive {
    raw: NonNull<core::ffi::c_void>,
}

unsafe impl Send for Mt4Archive {}
unsafe impl Sync for Mt4Archive {}

impl Clone for Mt4Archive {
    fn clone(&self) -> Self {
        let ptr = unsafe { mt4_retain(self.raw.as_ptr()) };
        Self {
            raw: NonNull::new(ptr).expect("mt4_retain returned null"),
        }
    }
}

impl Drop for Mt4Archive {
    fn drop(&mut self) {
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

impl Mt4Archive {
    pub(crate) unsafe fn from_raw(raw: NonNull<core::ffi::c_void>) -> Self {
        Self { raw }
    }

    pub fn raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }
}

/// Thread-safe `MTL4Compiler` (`Send + Sync`).
pub struct Mt4Compiler {
    raw: NonNull<core::ffi::c_void>,
}

unsafe impl Send for Mt4Compiler {}
unsafe impl Sync for Mt4Compiler {}

impl Clone for Mt4Compiler {
    fn clone(&self) -> Self {
        let ptr = unsafe { mt4_retain(self.raw.as_ptr()) };
        Self {
            raw: NonNull::new(ptr).expect("mt4_retain returned null"),
        }
    }
}

impl Drop for Mt4Compiler {
    fn drop(&mut self) {
        unsafe { mt4_release(self.raw.as_ptr()) };
    }
}

impl Mt4Compiler {
    pub(crate) unsafe fn from_raw(raw: NonNull<core::ffi::c_void>) -> Self {
        Self { raw }
    }

    pub fn raw(&self) -> Mt4Obj {
        self.raw.as_ptr()
    }

    pub fn new_library_with_source(
        &self,
        source: &str,
        name: Option<&str>,
    ) -> Result<Mt4Library, HalError> {
        let c_src = CString::new(source)
            .map_err(|_| HalError::InvalidArgument("shader source contains NUL".into()))?;
        let c_name = match name {
            Some(n) => Some(
                CString::new(n)
                    .map_err(|_| HalError::InvalidArgument("library name contains NUL".into()))?,
            ),
            None => None,
        };
        let mut err_buf = [0 as c_char; 2048];
        let ptr = unsafe {
            mt4_compiler_new_library_with_source(
                self.raw.as_ptr(),
                c_src.as_ptr(),
                c_name.as_ref().map_or(core::ptr::null(), |s| s.as_ptr()),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        NonNull::new(ptr)
            .map(|r| unsafe { Mt4Library::from_raw(r) })
            .ok_or_else(|| HalError::Metal(err_from_buf(&err_buf)))
    }

    pub fn new_compute_pipeline(
        &self,
        lib: &Mt4Library,
        func_name: &str,
        lookup_archives: &[&Mt4Archive],
    ) -> Result<Mt4ComputePipeline, HalError> {
        let c_fn = CString::new(func_name)
            .map_err(|_| HalError::InvalidArgument("function name contains NUL".into()))?;
        let raw_archives: Vec<Mt4Obj> = lookup_archives.iter().map(|a| a.raw()).collect();
        let mut err_buf = [0 as c_char; 2048];
        let ptr = unsafe {
            mt4_compiler_new_compute_pipeline(
                self.raw.as_ptr(),
                lib.raw(),
                c_fn.as_ptr(),
                if raw_archives.is_empty() {
                    core::ptr::null()
                } else {
                    raw_archives.as_ptr()
                },
                raw_archives.len(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        NonNull::new(ptr)
            .map(|r| unsafe { Mt4ComputePipeline::from_raw(r) })
            .ok_or_else(|| HalError::Metal(err_from_buf(&err_buf)))
    }

    pub fn new_render_pipeline(
        &self,
        desc: &RenderPipelineDescriptor<'_>,
        lookup_archives: &[&Mt4Archive],
    ) -> Result<Mt4RenderPipeline, HalError> {
        if desc.vertex_attributes.len() > 31 {
            return Err(HalError::InvalidArgument(format!(
                "vertex_attributes.len() ({}) exceeds Metal limit of 31",
                desc.vertex_attributes.len()
            )));
        }
        for (i, attr) in desc.vertex_attributes.iter().enumerate() {
            if attr.buffer_index >= 31 {
                return Err(HalError::InvalidArgument(format!(
                    "vertex_attributes[{i}].buffer_index ({}) must be < 31",
                    attr.buffer_index
                )));
            }
        }
        for (i, layout) in desc.vertex_layouts.iter().enumerate() {
            if layout.buffer_index >= 31 {
                return Err(HalError::InvalidArgument(format!(
                    "vertex_layouts[{i}].buffer_index ({}) must be < 31",
                    layout.buffer_index
                )));
            }
        }

        let c_vs = CString::new(desc.vertex_function)
            .map_err(|_| HalError::InvalidArgument("vertex function name contains NUL".into()))?;
        let c_fs = match desc.fragment_function {
            Some(f) => Some(CString::new(f).map_err(|_| {
                HalError::InvalidArgument("fragment function name contains NUL".into())
            })?),
            None => None,
        };
        let c_label = match desc.label {
            Some(l) => Some(
                CString::new(l)
                    .map_err(|_| HalError::InvalidArgument("label contains NUL".into()))?,
            ),
            None => None,
        };

        if desc.color_attachments.len() > 8 {
            return Err(HalError::InvalidArgument(format!(
                "render pipeline color attachment count {} exceeds Metal limit 8",
                desc.color_attachments.len()
            )));
        }
        let mut raw_desc = Mt4RenderPipelineDesc {
            vertex_library: desc.vertex_library.raw(),
            vertex_function_name: c_vs.as_ptr(),
            fragment_library: desc
                .fragment_library
                .map_or(core::ptr::null_mut(), |l| l.raw()),
            fragment_function_name: c_fs.as_ref().map_or(core::ptr::null(), |s| s.as_ptr()),
            color_attachments: [Mt4RenderColorAttachmentDesc::default(); 8],
            color_attachment_count: desc.color_attachments.len() as u32,
            raster_sample_count: desc.raster_sample_count,
            rasterization_enabled: desc.rasterization_enabled,
            input_primitive_topology: desc.input_primitive_topology as u32,
            vertex_attributes: core::ptr::null(),
            vertex_attribute_count: desc.vertex_attributes.len() as u32,
            vertex_layouts: core::ptr::null(),
            vertex_layout_count: desc.vertex_layouts.len() as u32,
            label: c_label.as_ref().map_or(core::ptr::null(), |s| s.as_ptr()),
        };

        for (i, ca) in desc.color_attachments.iter().take(8).enumerate() {
            raw_desc.color_attachments[i] = Mt4RenderColorAttachmentDesc {
                pixel_format: ca.pixel_format.0,
                blending_enabled: ca.blending_enabled,
                source_rgb_blend_factor: ca.source_rgb_blend_factor as u32,
                destination_rgb_blend_factor: ca.destination_rgb_blend_factor as u32,
                rgb_blend_operation: ca.rgb_blend_operation as u32,
                source_alpha_blend_factor: ca.source_alpha_blend_factor as u32,
                destination_alpha_blend_factor: ca.destination_alpha_blend_factor as u32,
                alpha_blend_operation: ca.alpha_blend_operation as u32,
                write_mask: ca.write_mask,
            };
        }

        let raw_attrs: Vec<Mt4VertexAttributeDesc> = desc
            .vertex_attributes
            .iter()
            .map(|a| Mt4VertexAttributeDesc {
                format: a.format as u32,
                offset: a.offset,
                buffer_index: a.buffer_index,
            })
            .collect();
        let raw_layouts: Vec<Mt4VertexBufferLayoutDesc> = desc
            .vertex_layouts
            .iter()
            .map(|l| Mt4VertexBufferLayoutDesc {
                buffer_index: l.buffer_index,
                stride: l.stride,
                step_function: l.step_function as u32,
                step_rate: l.step_rate,
            })
            .collect();

        if !raw_attrs.is_empty() {
            raw_desc.vertex_attributes = raw_attrs.as_ptr();
        }
        if !raw_layouts.is_empty() {
            raw_desc.vertex_layouts = raw_layouts.as_ptr();
        }

        let raw_archives: Vec<Mt4Obj> = lookup_archives.iter().map(|a| a.raw()).collect();
        let mut err_buf = [0 as c_char; 2048];
        let ptr = unsafe {
            mt4_compiler_new_render_pipeline(
                self.raw.as_ptr(),
                &raw_desc,
                if raw_archives.is_empty() {
                    core::ptr::null()
                } else {
                    raw_archives.as_ptr()
                },
                raw_archives.len(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        NonNull::new(ptr)
            .map(|r| unsafe { Mt4RenderPipeline::from_raw(r) })
            .ok_or_else(|| HalError::Metal(err_from_buf(&err_buf)))
    }
}

pub(crate) fn cstr_from_buf(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}
