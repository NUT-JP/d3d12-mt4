//! Dynamic `dlopen`/`dlsym` loader for Apple's `libmetalirconverter.dylib` and `libdxilconv.dylib`.
//!
//! Zero compile-time link to LLVM or `libmetalirconverter`.

use core::ffi::{c_char, c_int, c_void, CStr};
use std::ffi::CString;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

use crate::{
    hash_sha256, RootDescriptorType, RootParameter, RootSignatureLayout, ShaderBytecode,
    ShaderError, ShaderTranslator, StageInAttribute, TranslatedShader, VertexInputDesc,
};

const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = 0x4;

/// `IRGPUFamilyMetal3` (`MTLGPUFamilyMetal3 = 1006`).
const IR_GPU_FAMILY_METAL3: u32 = 1006;

/// `IRBytecodeOwnershipNone` (caller retains ownership of input DXIL bytes).
const IR_BYTECODE_OWNERSHIP_NONE: c_int = 0;

/// `kIRStageInAttributeStartIndex` hardcoded by `libmetalirconverter.dylib` (`0xb = 11`).
pub const IR_STAGE_IN_ATTRIBUTE_START_INDEX: u32 = 11;

/// `IRReflectionVersion_1_0`.
const IR_REFLECTION_VERSION_1_0: u32 = 1;

/// `IRShaderStageVertex`.
const IR_SHADER_STAGE_VERTEX: u32 = 1;

/// `IRShaderStageCompute`.
const IR_SHADER_STAGE_COMPUTE: u32 = 5;

const MAX_HELPER_SHADER_LEN: usize = 64 * 1024 * 1024;
const MAX_HELPER_RS_LEN: usize = 16 * 1024 * 1024;
const MAX_HELPER_EP_LEN: usize = 4096;
const MAX_HELPER_RESP_PAYLOAD_LEN: usize = 128 * 1024 * 1024;
const MAX_HELPER_RESP_EP_LEN: usize = 64 * 1024;
const MAX_HELPER_RESP_VINFO_LEN: usize = 1024 * 1024;

extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn free(ptr: *mut c_void);
}

#[repr(C)]
#[derive(Copy, Clone)]
struct DxcGuid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

const CLSID_DXBC_CONVERTER: DxcGuid = DxcGuid {
    data1: 0x4900391e,
    data2: 0xb752,
    data3: 0x4edd,
    data4: [0xa8, 0x85, 0x6f, 0xb7, 0x6e, 0x25, 0xad, 0xdb],
};

const IID_IDXBC_CONVERTER: DxcGuid = DxcGuid {
    data1: 0xecc8691b,
    data2: 0xc1db,
    data3: 0x4dc0,
    data4: [0x85, 0x5e, 0x65, 0xf6, 0xc5, 0x51, 0xaf, 0x49],
};

type FnIRCompilerCreate = unsafe extern "C" fn() -> *mut c_void;
type FnIRCompilerDestroy = unsafe extern "C" fn(*mut c_void);
type FnIRCompilerSetMinimumGPUFamily = unsafe extern "C" fn(*mut c_void, u32);
type FnIRCompilerSetEntryPointName = unsafe extern "C" fn(*mut c_void, *const c_char);
type FnIRCompilerSetGlobalRootSignature = unsafe extern "C" fn(*mut c_void, *const c_void);
type FnIRObjectCreateFromDXIL = unsafe extern "C" fn(*const u8, usize, c_int) -> *mut c_void;
type FnIRObjectDestroy = unsafe extern "C" fn(*mut c_void);
type FnIRCompilerAllocCompileAndLink =
    unsafe extern "C" fn(*mut c_void, *const c_char, *const c_void, *mut *mut c_void) -> *mut c_void;
type FnIRObjectGetMetalIRShaderStage = unsafe extern "C" fn(*const c_void) -> u32;
type FnIRObjectGetMetalLibBinary = unsafe extern "C" fn(*const c_void, u32, *mut c_void) -> bool;
type FnIRObjectGetReflection = unsafe extern "C" fn(*const c_void, u32, *mut c_void) -> bool;
type FnIRMetalLibBinaryCreate = unsafe extern "C" fn() -> *mut c_void;
type FnIRMetalLibBinaryDestroy = unsafe extern "C" fn(*mut c_void);
type FnIRMetalLibGetBytecodeSize = unsafe extern "C" fn(*const c_void) -> usize;
type FnIRMetalLibGetBytecode = unsafe extern "C" fn(*const c_void, *mut u8) -> usize;
#[repr(C)]
#[derive(Copy, Clone)]
struct IRVertexInputInfo1 {
    name: *const c_char,
    attribute_index: u8,
    _pad: [u8; 7],
}

#[repr(C)]
#[derive(Copy, Clone)]
struct IRVersionedVSInfo {
    version: u32,
    _pad: u32,
    vertex_id_index: u32,
    instance_id_index: u32,
    vertex_output_size_in_bytes: u32,
    needs_draw_params: u8,
    _pad2: [u8; 3],
    vertex_inputs: *mut IRVertexInputInfo1,
    num_vertex_inputs: usize,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct IRVersionedCSInfo {
    version: u32,
    tg_size: [u32; 3],
}

type FnIRShaderReflectionCreate = unsafe extern "C" fn() -> *mut c_void;
type FnIRShaderReflectionDestroy = unsafe extern "C" fn(*mut c_void);
type FnIRShaderReflectionGetEntryPointFunctionName =
    unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnIRShaderReflectionCopyVertexInfo =
    unsafe extern "C" fn(*const c_void, u32, *mut IRVersionedVSInfo) -> bool;
type FnIRShaderReflectionReleaseVertexInfo =
    unsafe extern "C" fn(*mut IRVersionedVSInfo) -> bool;
type FnIRShaderReflectionCopyComputeInfo =
    unsafe extern "C" fn(*const c_void, u32, *mut IRVersionedCSInfo) -> bool;
type FnIRShaderReflectionReleaseComputeInfo =
    unsafe extern "C" fn(*mut IRVersionedCSInfo) -> bool;
type FnIRVersionedRootSignatureDescriptorCreateFromBlob =
    unsafe extern "C" fn(*const u8, usize, *mut *mut c_void) -> *mut c_void;
type FnIRVersionedRootSignatureDescriptorRelease = unsafe extern "C" fn(*mut c_void);
type FnIRRootSignatureCreateFromDescriptor =
    unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> *mut c_void;
type FnIRRootSignatureDestroy = unsafe extern "C" fn(*mut c_void);
type FnIRErrorGetCode = unsafe extern "C" fn(*const c_void) -> u32;
type FnIRErrorGetPayload = unsafe extern "C" fn(*const c_void) -> *const c_void;
type FnIRErrorDestroy = unsafe extern "C" fn(*mut c_void);
type FnDxcCreateInstance =
    unsafe extern "C" fn(*const DxcGuid, *const DxcGuid, *mut *mut c_void) -> i32;

unsafe fn last_dlerror() -> String {
    let p = dlerror();
    if p.is_null() {
        "unknown dlopen error".to_string()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &CStr) -> Result<T, ShaderError> {
    let ptr = dlsym(handle, name.as_ptr());
    if ptr.is_null() {
        return Err(ShaderError::LibraryUnavailable(format!(
            "missing symbol `{}`: {}",
            name.to_string_lossy(),
            last_dlerror()
        )));
    }
    Ok(core::mem::transmute_copy(&ptr))
}

unsafe fn load_sym_opt<T>(handle: *mut c_void, name: &CStr) -> Option<T> {
    let ptr = dlsym(handle, name.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(core::mem::transmute_copy(&ptr))
    }
}

struct InProcessBackend {
    irconv_handle: *mut c_void,
    dxilconv_handle: *mut c_void,
    ir_compiler_create: FnIRCompilerCreate,
    ir_compiler_destroy: FnIRCompilerDestroy,
    ir_compiler_set_min_gpu_family: Option<FnIRCompilerSetMinimumGPUFamily>,
    ir_compiler_set_entry_point: Option<FnIRCompilerSetEntryPointName>,
    ir_compiler_set_global_rs: Option<FnIRCompilerSetGlobalRootSignature>,
    ir_object_create_from_dxil: FnIRObjectCreateFromDXIL,
    ir_object_destroy: FnIRObjectDestroy,
    ir_compiler_alloc_compile_and_link: FnIRCompilerAllocCompileAndLink,
    ir_object_get_stage: FnIRObjectGetMetalIRShaderStage,
    ir_object_get_metallib_binary: FnIRObjectGetMetalLibBinary,
    ir_object_get_reflection: Option<FnIRObjectGetReflection>,
    ir_metallib_binary_create: FnIRMetalLibBinaryCreate,
    ir_metallib_binary_destroy: FnIRMetalLibBinaryDestroy,
    ir_metallib_get_bytecode_size: FnIRMetalLibGetBytecodeSize,
    ir_metallib_get_bytecode: FnIRMetalLibGetBytecode,
    ir_reflection_create: Option<FnIRShaderReflectionCreate>,
    ir_reflection_destroy: Option<FnIRShaderReflectionDestroy>,
    ir_reflection_get_entry_point: Option<FnIRShaderReflectionGetEntryPointFunctionName>,
    ir_reflection_copy_vertex_info: Option<FnIRShaderReflectionCopyVertexInfo>,
    ir_reflection_release_vertex_info: Option<FnIRShaderReflectionReleaseVertexInfo>,
    ir_reflection_copy_compute_info: Option<FnIRShaderReflectionCopyComputeInfo>,
    ir_reflection_release_compute_info: Option<FnIRShaderReflectionReleaseComputeInfo>,
    ir_rs_desc_from_blob: Option<FnIRVersionedRootSignatureDescriptorCreateFromBlob>,
    ir_rs_desc_release: Option<FnIRVersionedRootSignatureDescriptorRelease>,
    ir_rs_create_from_desc: Option<FnIRRootSignatureCreateFromDescriptor>,
    ir_rs_destroy: Option<FnIRRootSignatureDestroy>,
    ir_error_get_code: Option<FnIRErrorGetCode>,
    ir_error_get_payload: Option<FnIRErrorGetPayload>,
    ir_error_destroy: FnIRErrorDestroy,
    dxc_create_instance: Option<FnDxcCreateInstance>,
    dxilconv_error: Option<String>,
}

unsafe impl Send for InProcessBackend {}
unsafe impl Sync for InProcessBackend {}

impl Drop for InProcessBackend {
    fn drop(&mut self) {
        unsafe {
            if !self.dxilconv_handle.is_null() {
                dlclose(self.dxilconv_handle);
            }
            if !self.irconv_handle.is_null() {
                dlclose(self.irconv_handle);
            }
        }
    }
}

impl InProcessBackend {
    fn load(irconv_path: &Path, dxilconv_path: Option<&Path>) -> Result<Self, String> {
        let c_ir = CString::new(irconv_path.to_string_lossy().as_bytes())
            .map_err(|_| "MT4_IRCONVERTER_PATH contains interior NUL".to_string())?;
        let irconv_handle = unsafe { dlopen(c_ir.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if irconv_handle.is_null() {
            return Err(format!(
                "dlopen({}) failed: {}",
                irconv_path.display(),
                unsafe { last_dlerror() }
            ));
        }

        let init_res = (|| -> Result<Self, ShaderError> {
            let mut dxilconv_handle = core::ptr::null_mut();
            let mut dxc_create_instance = None;
            let mut dxilconv_error = None;

            if let Some(dp) = dxilconv_path {
                if let Ok(c_dp) = CString::new(dp.to_string_lossy().as_bytes()) {
                    let h = unsafe { dlopen(c_dp.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
                    if h.is_null() {
                        dxilconv_error = Some(format!(
                            "dlopen({}) failed: {}",
                            dp.display(),
                            unsafe { last_dlerror() }
                        ));
                    } else {
                        dxilconv_handle = h;
                        dxc_create_instance = unsafe { load_sym_opt(h, c"DxcCreateInstance") };
                        if dxc_create_instance.is_none() {
                            dxilconv_error = Some(format!(
                                "DxcCreateInstance symbol missing in {}",
                                dp.display()
                            ));
                        }
                    }
                }
            }

            unsafe {
                Ok(Self {
                    irconv_handle,
                    dxilconv_handle,
                    ir_compiler_create: load_sym(irconv_handle, c"IRCompilerCreate")?,
                    ir_compiler_destroy: load_sym(irconv_handle, c"IRCompilerDestroy")?,
                    ir_compiler_set_min_gpu_family: load_sym_opt(
                        irconv_handle,
                        c"IRCompilerSetMinimumGPUFamily",
                    ),
                    ir_compiler_set_entry_point: load_sym_opt(
                        irconv_handle,
                        c"IRCompilerSetEntryPointName",
                    ),
                    ir_compiler_set_global_rs: load_sym_opt(
                        irconv_handle,
                        c"IRCompilerSetGlobalRootSignature",
                    ),
                    ir_object_create_from_dxil: load_sym(irconv_handle, c"IRObjectCreateFromDXIL")?,
                    ir_object_destroy: load_sym(irconv_handle, c"IRObjectDestroy")?,
                    ir_compiler_alloc_compile_and_link: load_sym(
                        irconv_handle,
                        c"IRCompilerAllocCompileAndLink",
                    )?,
                    ir_object_get_stage: load_sym(irconv_handle, c"IRObjectGetMetalIRShaderStage")?,
                    ir_object_get_metallib_binary: load_sym(
                        irconv_handle,
                        c"IRObjectGetMetalLibBinary",
                    )?,
                    ir_object_get_reflection: load_sym_opt(
                        irconv_handle,
                        c"IRObjectGetReflection",
                    ),
                    ir_metallib_binary_create: load_sym(irconv_handle, c"IRMetalLibBinaryCreate")?,
                    ir_metallib_binary_destroy: load_sym(
                        irconv_handle,
                        c"IRMetalLibBinaryDestroy",
                    )?,
                    ir_metallib_get_bytecode_size: load_sym(
                        irconv_handle,
                        c"IRMetalLibGetBytecodeSize",
                    )?,
                    ir_metallib_get_bytecode: load_sym(irconv_handle, c"IRMetalLibGetBytecode")?,
                    ir_reflection_create: load_sym_opt(
                        irconv_handle,
                        c"IRShaderReflectionCreate",
                    ),
                    ir_reflection_destroy: load_sym_opt(
                        irconv_handle,
                        c"IRShaderReflectionDestroy",
                    ),
                    ir_reflection_get_entry_point: load_sym_opt(
                        irconv_handle,
                        c"IRShaderReflectionGetEntryPointFunctionName",
                    ),
                    ir_reflection_copy_vertex_info: load_sym_opt(
                        irconv_handle,
                        c"IRShaderReflectionCopyVertexInfo",
                    ),
                    ir_reflection_release_vertex_info: load_sym_opt(
                        irconv_handle,
                        c"IRShaderReflectionReleaseVertexInfo",
                    ),
                    ir_reflection_copy_compute_info: load_sym_opt(
                        irconv_handle,
                        c"IRShaderReflectionCopyComputeInfo",
                    ),
                    ir_reflection_release_compute_info: load_sym_opt(
                        irconv_handle,
                        c"IRShaderReflectionReleaseComputeInfo",
                    ),
                    ir_rs_desc_from_blob: load_sym_opt(
                        irconv_handle,
                        c"IRVersionedRootSignatureDescriptorCreateFromBlob",
                    ),
                    ir_rs_desc_release: load_sym_opt(
                        irconv_handle,
                        c"IRVersionedRootSignatureDescriptorRelease",
                    ),
                    ir_rs_create_from_desc: load_sym_opt(
                        irconv_handle,
                        c"IRRootSignatureCreateFromDescriptor",
                    ),
                    ir_rs_destroy: load_sym_opt(irconv_handle, c"IRRootSignatureDestroy"),
                    ir_error_get_code: load_sym_opt(irconv_handle, c"IRErrorGetCode"),
                    ir_error_get_payload: load_sym_opt(irconv_handle, c"IRErrorGetPayload"),
                    ir_error_destroy: load_sym(irconv_handle, c"IRErrorDestroy")?,
                    dxc_create_instance,
                    dxilconv_error,
                })
            }
        })();

        match init_res {
            Ok(b) => Ok(b),
            Err(e) => {
                unsafe { dlclose(irconv_handle) };
                Err(e.to_string())
            }
        }
    }

    unsafe fn format_ir_error(&self, err: *mut c_void) -> String {
        if err.is_null() {
            return "unknown IRConverter error".to_string();
        }
        let code = self.ir_error_get_code.map_or(0, |f| f(err));
        let msg = self
            .ir_error_get_payload
            .and_then(|f| {
                let p = f(err) as *const c_char;
                if p.is_null() {
                    None
                } else {
                    Some(CStr::from_ptr(p).to_string_lossy().into_owned())
                }
            })
            .unwrap_or_else(|| "none".to_string());
        (self.ir_error_destroy)(err);
        format!("code={code}, payload={msg}")
    }

    fn convert_dxbc_to_dxil(&self, dxbc: &[u8]) -> Result<Vec<u8>, ShaderError> {
        let Some(dxc_create) = self.dxc_create_instance else {
            let reason = self
                .dxilconv_error
                .as_deref()
                .unwrap_or("libdxilconv.dylib not loaded");
            return Err(ShaderError::LibraryUnavailable(format!(
                "cannot translate SM5 DXBC without libdxilconv.dylib: {reason}"
            )));
        };

        unsafe {
            let mut conv: *mut c_void = core::ptr::null_mut();
            let hr = dxc_create(&CLSID_DXBC_CONVERTER, &IID_IDXBC_CONVERTER, &mut conv);
            if hr != 0 || conv.is_null() {
                return Err(ShaderError::TranslationFailed(format!(
                    "DxcCreateInstance(CLSID_DxbcConverter) failed: 0x{:08x}",
                    hr as u32
                )));
            }

            let vtbl = *(conv as *const *const *const c_void);
            let release: unsafe extern "C" fn(*mut c_void) -> u32 =
                core::mem::transmute(*vtbl.add(2));
            let convert: unsafe extern "C" fn(
                *mut c_void,
                *const c_void,
                u32,
                *const u32,
                *mut *mut c_void,
                *mut u32,
                *mut *mut u32,
            ) -> i32 = core::mem::transmute(*vtbl.add(3));

            let mut out_dxil: *mut c_void = core::ptr::null_mut();
            let mut out_dxil_len: u32 = 0;
            let mut diag: *mut u32 = core::ptr::null_mut();

            let hr = convert(
                conv,
                dxbc.as_ptr() as *const c_void,
                dxbc.len() as u32,
                core::ptr::null(),
                &mut out_dxil,
                &mut out_dxil_len,
                &mut diag,
            );
            if !diag.is_null() {
                free(diag as *mut c_void);
            }
            release(conv);

            if hr != 0 || out_dxil.is_null() || out_dxil_len == 0 {
                if !out_dxil.is_null() {
                    free(out_dxil);
                }
                return Err(ShaderError::TranslationFailed(format!(
                    "IDxbcConverter::Convert failed: 0x{:08x}",
                    hr as u32
                )));
            }

            let slice = core::slice::from_raw_parts(out_dxil as *const u8, out_dxil_len as usize);
            let vec = slice.to_vec();
            free(out_dxil);
            Ok(vec)
        }
    }

    fn compile_dxil(
        &self,
        dxil: &[u8],
        root_sig: &RootSignatureLayout,
        entry_hint: Option<&str>,
    ) -> Result<IrCompileOutput, ShaderError> {
        let rs_blob = serialize_dxbc_rts0_if_nonempty(root_sig);
        let c_entry = match entry_hint {
            Some(e) if !e.is_empty() => Some(
                CString::new(e)
                    .map_err(|_| ShaderError::InvalidBlob("entry point contains NUL".into()))?,
            ),
            _ => None,
        };

        unsafe {
            let mut rs_desc: *mut c_void = core::ptr::null_mut();
            let mut ir_root_sig: *mut c_void = core::ptr::null_mut();

            if let Some(ref blob) = rs_blob {
                if let (
                    Some(rs_desc_from_blob),
                    Some(rs_create_from_desc),
                    Some(_set_global_rs),
                ) = (
                    self.ir_rs_desc_from_blob,
                    self.ir_rs_create_from_desc,
                    self.ir_compiler_set_global_rs,
                ) {
                    let mut err: *mut c_void = core::ptr::null_mut();
                    rs_desc = rs_desc_from_blob(blob.as_ptr(), blob.len(), &mut err);
                    if rs_desc.is_null() {
                        let msg = self.format_ir_error(err);
                        return Err(ShaderError::TranslationFailed(format!(
                            "IRVersionedRootSignatureDescriptorCreateFromBlob failed: {msg}"
                        )));
                    }
                    err = core::ptr::null_mut();
                    ir_root_sig = rs_create_from_desc(rs_desc, &mut err);
                    if ir_root_sig.is_null() {
                        let msg = self.format_ir_error(err);
                        if let Some(rel) = self.ir_rs_desc_release {
                            rel(rs_desc);
                        }
                        return Err(ShaderError::TranslationFailed(format!(
                            "IRRootSignatureCreateFromDescriptor failed: {msg}"
                        )));
                    }
                }
            }

            let compiler = (self.ir_compiler_create)();
            if compiler.is_null() {
                if !ir_root_sig.is_null() {
                    if let Some(d) = self.ir_rs_destroy {
                        d(ir_root_sig);
                    }
                }
                if !rs_desc.is_null() {
                    if let Some(rel) = self.ir_rs_desc_release {
                        rel(rs_desc);
                    }
                }
                return Err(ShaderError::TranslationFailed(
                    "IRCompilerCreate returned NULL".into(),
                ));
            }

            if let Some(set_fam) = self.ir_compiler_set_min_gpu_family {
                set_fam(compiler, IR_GPU_FAMILY_METAL3);
            }
            if !ir_root_sig.is_null() {
                if let Some(set_rs) = self.ir_compiler_set_global_rs {
                    set_rs(compiler, ir_root_sig);
                }
            }
            if let (Some(set_ep), Some(ref cep)) = (self.ir_compiler_set_entry_point, &c_entry) {
                set_ep(compiler, cep.as_ptr());
            }

            let in_obj = (self.ir_object_create_from_dxil)(
                dxil.as_ptr(),
                dxil.len(),
                IR_BYTECODE_OWNERSHIP_NONE,
            );
            if in_obj.is_null() {
                (self.ir_compiler_destroy)(compiler);
                if !ir_root_sig.is_null() {
                    if let Some(d) = self.ir_rs_destroy {
                        d(ir_root_sig);
                    }
                }
                if !rs_desc.is_null() {
                    if let Some(rel) = self.ir_rs_desc_release {
                        rel(rs_desc);
                    }
                }
                return Err(ShaderError::TranslationFailed(
                    "IRObjectCreateFromDXIL returned NULL".into(),
                ));
            }

            let mut err: *mut c_void = core::ptr::null_mut();
            let out_obj = (self.ir_compiler_alloc_compile_and_link)(
                compiler,
                c_entry.as_ref().map_or(core::ptr::null(), |s| s.as_ptr()),
                in_obj,
                &mut err,
            );
            if out_obj.is_null() {
                let msg = self.format_ir_error(err);
                (self.ir_object_destroy)(in_obj);
                (self.ir_compiler_destroy)(compiler);
                if !ir_root_sig.is_null() {
                    if let Some(d) = self.ir_rs_destroy {
                        d(ir_root_sig);
                    }
                }
                if !rs_desc.is_null() {
                    if let Some(rel) = self.ir_rs_desc_release {
                        rel(rs_desc);
                    }
                }
                return Err(ShaderError::TranslationFailed(format!(
                    "IRCompilerAllocCompileAndLink failed: {msg}"
                )));
            }

            let stage = (self.ir_object_get_stage)(out_obj);
            let bin = (self.ir_metallib_binary_create)();
            let got_bin = !bin.is_null() && (self.ir_object_get_metallib_binary)(out_obj, stage, bin);
            let mut metallib = Vec::new();
            if got_bin {
                let sz = (self.ir_metallib_get_bytecode_size)(bin);
                if sz > 0 {
                    metallib.resize(sz, 0);
                    let copied = (self.ir_metallib_get_bytecode)(bin, metallib.as_mut_ptr());
                    metallib.truncate(copied);
                }
            }

            let mut entry_point = None;
            let mut stage_in_attributes = Vec::new();
            let mut threads_per_threadgroup = [1u32; 3];
            if let (Some(create_refl), Some(destroy_refl), Some(get_refl), Some(get_ep)) = (
                self.ir_reflection_create,
                self.ir_reflection_destroy,
                self.ir_object_get_reflection,
                self.ir_reflection_get_entry_point,
            ) {
                let refl = create_refl();
                if !refl.is_null() {
                    if get_refl(out_obj, stage, refl) {
                        let ep_ptr = get_ep(refl);
                        if !ep_ptr.is_null() {
                            let s = CStr::from_ptr(ep_ptr).to_string_lossy();
                            if !s.is_empty() {
                                entry_point = Some(s.into_owned());
                            }
                        }
                        let mut copied_vertex = false;
                        if let (Some(copy_vinfo), Some(release_vinfo)) = (
                            self.ir_reflection_copy_vertex_info,
                            self.ir_reflection_release_vertex_info,
                        ) {
                            let mut vinfo: IRVersionedVSInfo = core::mem::zeroed();
                            if copy_vinfo(refl, IR_REFLECTION_VERSION_1_0, &mut vinfo) {
                                copied_vertex = true;
                                if !vinfo.vertex_inputs.is_null() && vinfo.num_vertex_inputs > 0 {
                                    let inputs = core::slice::from_raw_parts(
                                        vinfo.vertex_inputs,
                                        vinfo.num_vertex_inputs.min(64),
                                    );
                                    for vi in inputs {
                                        let name = if vi.name.is_null() {
                                            String::new()
                                        } else {
                                            CStr::from_ptr(vi.name)
                                                .to_string_lossy()
                                                .into_owned()
                                        };
                                        stage_in_attributes.push(StageInAttribute {
                                            name,
                                            attribute_index: IR_STAGE_IN_ATTRIBUTE_START_INDEX
                                                + (vi.attribute_index as u32),
                                        });
                                    }
                                }
                                let _ = release_vinfo(&mut vinfo);
                            }
                        }
                        if !copied_vertex {
                            if let (Some(copy_cinfo), Some(release_cinfo)) = (
                                self.ir_reflection_copy_compute_info,
                                self.ir_reflection_release_compute_info,
                            ) {
                                let mut cinfo: IRVersionedCSInfo = core::mem::zeroed();
                                if copy_cinfo(refl, IR_REFLECTION_VERSION_1_0, &mut cinfo) {
                                    threads_per_threadgroup = [
                                        cinfo.tg_size[0].max(1),
                                        cinfo.tg_size[1].max(1),
                                        cinfo.tg_size[2].max(1),
                                    ];
                                    let _ = release_cinfo(&mut cinfo);
                                }
                            }
                        }
                    }
                    destroy_refl(refl);
                }
            }

            if !bin.is_null() {
                (self.ir_metallib_binary_destroy)(bin);
            }
            (self.ir_object_destroy)(out_obj);
            (self.ir_object_destroy)(in_obj);
            (self.ir_compiler_destroy)(compiler);
            if !ir_root_sig.is_null() {
                if let Some(d) = self.ir_rs_destroy {
                    d(ir_root_sig);
                }
            }
            if !rs_desc.is_null() {
                if let Some(rel) = self.ir_rs_desc_release {
                    rel(rs_desc);
                }
            }

            if !got_bin || metallib.is_empty() {
                return Err(ShaderError::TranslationFailed(
                    "IRObjectGetMetalLibBinary produced empty metallib".into(),
                ));
            }

            let final_ep = entry_point
                .or_else(|| entry_hint.map(|s| s.to_string()))
                .unwrap_or_else(|| "main0".to_string());
            Ok((
                metallib,
                final_ep,
                stage_in_attributes,
                threads_per_threadgroup,
            ))
        }
    }
}

struct ChildReaper(Option<Child>);

impl ChildReaper {
    fn take(&mut self) -> Child {
        self.0.take().expect("ChildReaper already taken")
    }
}

impl Drop for ChildReaper {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

struct HelperProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl Drop for HelperProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

enum HelperOutcome {
    Ok(Vec<u8>, String, Vec<StageInAttribute>, [u32; 3]),
    ShaderErr(String),
}

fn parse_refl_p3(buf: &[u8]) -> (Vec<StageInAttribute>, [u32; 3]) {
    if buf.len() < 4 {
        return (Vec::new(), [1, 1, 1]);
    }
    let tag = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    match tag {
        IR_SHADER_STAGE_VERTEX => {
            if buf.len() < 8 {
                return (Vec::new(), [1, 1, 1]);
            }
            let count = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
            let mut pos = 8usize;
            let mut out = Vec::with_capacity(count.min(64));
            for _ in 0..count.min(64) {
                if pos + 8 > buf.len() {
                    break;
                }
                let raw_idx =
                    u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                let name_len =
                    u32::from_le_bytes([buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]])
                        as usize;
                pos += 8;
                if pos + name_len > buf.len() {
                    break;
                }
                let name = String::from_utf8_lossy(&buf[pos..pos + name_len]).into_owned();
                pos += name_len;
                out.push(StageInAttribute {
                    name,
                    attribute_index: IR_STAGE_IN_ATTRIBUTE_START_INDEX + raw_idx,
                });
            }
            (out, [1, 1, 1])
        }
        IR_SHADER_STAGE_COMPUTE => {
            if buf.len() < 16 {
                return (Vec::new(), [1, 1, 1]);
            }
            let x = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]).max(1);
            let y = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]).max(1);
            let z = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]).max(1);
            (Vec::new(), [x, y, z])
        }
        _ => (Vec::new(), [1, 1, 1]),
    }
}

struct X86HelperBackend {
    helper_bin: PathBuf,
    irconv_path: PathBuf,
    dxilconv_path: Option<PathBuf>,
    proc: Mutex<Option<HelperProcess>>,
}

impl X86HelperBackend {
    fn spawn_and_handshake(
        helper_bin: &Path,
        irconv_path: &Path,
        dxilconv_path: Option<&Path>,
    ) -> Result<HelperProcess, ShaderError> {
        let mut cmd = Command::new(helper_bin);
        cmd.arg(irconv_path);
        if let Some(dp) = dxilconv_path {
            cmd.arg(dp);
        }
        cmd.env_remove("DYLD_INSERT_LIBRARIES")
            .env_remove("DYLD_LIBRARY_PATH")
            .env_remove("DYLD_FALLBACK_LIBRARY_PATH")
            .env_remove("DYLD_FRAMEWORK_PATH")
            .env_remove("DYLD_FALLBACK_FRAMEWORK_PATH")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let child = cmd.spawn().map_err(|e| {
            ShaderError::LibraryUnavailable(format!(
                "failed to spawn x86_64 irconverter bridge {}: {e}",
                helper_bin.display()
            ))
        })?;
        // Ensures any error path after spawn() kills and reaps the child process.
        let mut reaper = ChildReaper(Some(child));

        let (stdin, mut stdout) = {
            let c = reaper.0.as_mut().unwrap();
            let stdin = c.stdin.take().ok_or_else(|| {
                ShaderError::LibraryUnavailable("missing stdin on x86_64 bridge".into())
            })?;
            let stdout = c.stdout.take().ok_or_else(|| {
                ShaderError::LibraryUnavailable("missing stdout on x86_64 bridge".into())
            })?;
            (stdin, stdout)
        };

        let mut hdr = [0u8; 16];
        stdout.read_exact(&mut hdr).map_err(|e| {
            ShaderError::LibraryUnavailable(format!(
                "x86_64 irconverter bridge handshake failed: {e}"
            ))
        })?;
        let status = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let l1 = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let l2 = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let l3 = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;

        if l1 > MAX_HELPER_RESP_PAYLOAD_LEN
            || l2 > MAX_HELPER_RESP_EP_LEN
            || l3 > MAX_HELPER_RESP_VINFO_LEN
        {
            return Err(ShaderError::LibraryUnavailable(
                "x86_64 irconverter bridge handshake returned oversized frame".into(),
            ));
        }

        let mut p1 = vec![0u8; l1];
        let mut p2 = vec![0u8; l2];
        let mut p3 = vec![0u8; l3];
        if l1 > 0 {
            stdout.read_exact(&mut p1).map_err(|e| {
                ShaderError::LibraryUnavailable(format!("handshake payload read failed: {e}"))
            })?;
        }
        if l2 > 0 {
            stdout.read_exact(&mut p2).map_err(|e| {
                ShaderError::LibraryUnavailable(format!("handshake payload2 read failed: {e}"))
            })?;
        }
        if l3 > 0 {
            stdout.read_exact(&mut p3).map_err(|e| {
                ShaderError::LibraryUnavailable(format!("handshake payload3 read failed: {e}"))
            })?;
        }
        if status != 0 {
            let msg = String::from_utf8_lossy(&p1).into_owned();
            return Err(ShaderError::LibraryUnavailable(msg));
        }

        Ok(HelperProcess {
            child: reaper.take(),
            stdin,
            stdout,
        })
    }

    fn load(
        helper_bin: PathBuf,
        irconv_path: PathBuf,
        dxilconv_path: Option<PathBuf>,
    ) -> Result<Self, ShaderError> {
        let proc = Self::spawn_and_handshake(&helper_bin, &irconv_path, dxilconv_path.as_deref())?;
        Ok(Self {
            helper_bin,
            irconv_path,
            dxilconv_path,
            proc: Mutex::new(Some(proc)),
        })
    }

    fn exchange_with_helper(
        hp: &mut HelperProcess,
        req: &[u8],
    ) -> Result<HelperOutcome, std::io::Error> {
        hp.stdin.write_all(req)?;
        hp.stdin.flush()?;

        let mut hdr = [0u8; 16];
        hp.stdout.read_exact(&mut hdr)?;

        let status = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let l1 = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let l2 = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let l3 = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;

        if l1 > MAX_HELPER_RESP_PAYLOAD_LEN
            || l2 > MAX_HELPER_RESP_EP_LEN
            || l3 > MAX_HELPER_RESP_VINFO_LEN
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "response frame exceeds maximum allowed size",
            ));
        }

        let mut p1 = vec![0u8; l1];
        let mut p2 = vec![0u8; l2];
        let mut p3 = vec![0u8; l3];
        if l1 > 0 {
            hp.stdout.read_exact(&mut p1)?;
        }
        if l2 > 0 {
            hp.stdout.read_exact(&mut p2)?;
        }
        if l3 > 0 {
            hp.stdout.read_exact(&mut p3)?;
        }

        if status != 0 {
            let msg = String::from_utf8_lossy(&p1).into_owned();
            return Ok(HelperOutcome::ShaderErr(msg));
        }

        let entry = String::from_utf8(p2).unwrap_or_else(|_| "main0".to_string());
        let (stage_in, tg_size) = parse_refl_p3(&p3);
        Ok(HelperOutcome::Ok(p1, entry, stage_in, tg_size))
    }

    fn translate_via_helper(
        &self,
        kind: u32,
        shader: &[u8],
        root_sig: &RootSignatureLayout,
        entry_hint: Option<&str>,
    ) -> Result<IrCompileOutput, ShaderError> {
        // Validate frame sizes in Rust BEFORE locking or writing to the helper process.
        if shader.is_empty() {
            return Err(ShaderError::InvalidBlob("empty shader bytecode".into()));
        }
        if shader.len() > MAX_HELPER_SHADER_LEN {
            return Err(ShaderError::InvalidBlob(format!(
                "shader bytecode length {} exceeds {} byte limit",
                shader.len(),
                MAX_HELPER_SHADER_LEN
            )));
        }
        let ep_bytes = entry_hint.unwrap_or("").as_bytes();
        if ep_bytes.len() > MAX_HELPER_EP_LEN {
            return Err(ShaderError::InvalidBlob(format!(
                "entry point length {} exceeds {} byte limit",
                ep_bytes.len(),
                MAX_HELPER_EP_LEN
            )));
        }
        let rs_blob = serialize_dxbc_rts0_if_nonempty(root_sig).unwrap_or_default();
        if rs_blob.len() > MAX_HELPER_RS_LEN {
            return Err(ShaderError::InvalidBlob(format!(
                "serialized root signature length {} exceeds {} byte limit",
                rs_blob.len(),
                MAX_HELPER_RS_LEN
            )));
        }

        let mut req = Vec::with_capacity(16 + shader.len() + rs_blob.len() + ep_bytes.len());
        req.extend_from_slice(&kind.to_le_bytes());
        req.extend_from_slice(&(shader.len() as u32).to_le_bytes());
        req.extend_from_slice(&(rs_blob.len() as u32).to_le_bytes());
        req.extend_from_slice(&(ep_bytes.len() as u32).to_le_bytes());
        req.extend_from_slice(shader);
        req.extend_from_slice(&rs_blob);
        req.extend_from_slice(ep_bytes);

        let mut guard = self.proc.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(Self::spawn_and_handshake(
                &self.helper_bin,
                &self.irconv_path,
                self.dxilconv_path.as_deref(),
            )?);
        }

        let first_attempt = {
            let hp = guard.as_mut().unwrap();
            Self::exchange_with_helper(hp, &req)
        };

        let outcome = match first_attempt {
            Ok(out) => out,
            Err(_io_err) => {
                // Drop dead child (kills & reaps via Drop) and respawn a fresh helper once.
                *guard = None;
                let mut fresh = Self::spawn_and_handshake(
                    &self.helper_bin,
                    &self.irconv_path,
                    self.dxilconv_path.as_deref(),
                )?;
                match Self::exchange_with_helper(&mut fresh, &req) {
                    Ok(out) => {
                        *guard = Some(fresh);
                        out
                    }
                    Err(e2) => {
                        drop(fresh);
                        return Err(ShaderError::TranslationFailed(format!(
                            "x86_64 bridge failed after respawn: {e2}"
                        )));
                    }
                }
            }
        };

        match outcome {
            HelperOutcome::Ok(metallib, entry, stage_in, tg_size) => {
                Ok((metallib, entry, stage_in, tg_size))
            }
            HelperOutcome::ShaderErr(msg) => Err(ShaderError::TranslationFailed(msg)),
        }
    }
}

enum IrBackend {
    InProcess(InProcessBackend),
    X86Helper(X86HelperBackend),
}

/// Dynamic DXBC/DXIL -> AIR metallib translator backed by `libmetalirconverter.dylib`
/// (and `libdxilconv.dylib` for SM5 DXBC).
#[derive(Clone)]
pub struct MetalIrConverterTranslator {
    backend: Arc<IrBackend>,
    irconverter_path: PathBuf,
    dxilconv_path: Option<PathBuf>,
    pub default_entry_point: Option<String>,
}

impl core::fmt::Debug for MetalIrConverterTranslator {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MetalIrConverterTranslator")
            .field("irconverter_path", &self.irconverter_path)
            .field("dxilconv_path", &self.dxilconv_path)
            .field("default_entry_point", &self.default_entry_point)
            .finish()
    }
}

type IrCompileOutput = (Vec<u8>, String, Vec<StageInAttribute>, [u32; 3]);

impl MetalIrConverterTranslator {
    /// Reads `MT4_IRCONVERTER_PATH` and optional `MT4_DXILCONV_PATH` (defaulting to sibling
    /// `libdxilconv.dylib` in the directory of `MT4_IRCONVERTER_PATH`).
    pub fn from_env() -> Result<Self, ShaderError> {
        let ir_path = std::env::var_os("MT4_IRCONVERTER_PATH").ok_or_else(|| {
            ShaderError::LibraryUnavailable(
                "MT4_IRCONVERTER_PATH is not set (dynamic libmetalirconverter.dylib unavailable)"
                    .into(),
            )
        })?;
        let ir_path = PathBuf::from(ir_path);
        let dxil_path = std::env::var_os("MT4_DXILCONV_PATH")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self::new(ir_path, dxil_path.as_deref())
    }

    /// Loads `libmetalirconverter.dylib` (and optional `libdxilconv.dylib`, defaulting to sibling
    /// `libdxilconv.dylib` in `irconverter_path.parent()`) dynamically via `dlopen`/`dlsym`.
    pub fn new(
        irconverter_path: impl AsRef<Path>,
        dxilconv_path: Option<&Path>,
    ) -> Result<Self, ShaderError> {
        let ir_path = irconverter_path.as_ref().to_path_buf();
        if !ir_path.exists() {
            return Err(ShaderError::LibraryUnavailable(format!(
                "libmetalirconverter.dylib not found at {}",
                ir_path.display()
            )));
        }
        let resolved_dxil = match dxilconv_path {
            Some(p) => Some(p.to_path_buf()),
            None => ir_path
                .parent()
                .map(|dir| dir.join("libdxilconv.dylib"))
                .filter(|p| p.exists()),
        };

        match InProcessBackend::load(&ir_path, resolved_dxil.as_deref()) {
            Ok(b) => Ok(Self {
                backend: Arc::new(IrBackend::InProcess(b)),
                irconverter_path: ir_path,
                dxilconv_path: resolved_dxil,
                default_entry_point: None,
            }),
            Err(dl_err) => {
                // On aarch64 macOS, user-supplied D3DMetal archives may ship x86_64-only dylibs.
                // If dlopen fails due to incompatible architecture and our x86_64 dlopen bridge
                // was compiled, transparently delegate across Rosetta 2.
                if is_arch_mismatch_error(&dl_err) {
                    if let Some(helper) = option_env!("MT4_IRCONV_X86_64_HELPER") {
                        let helper_path = PathBuf::from(helper);
                        if helper_path.exists() {
                            let xb = X86HelperBackend::load(
                                helper_path,
                                ir_path.clone(),
                                resolved_dxil.clone(),
                            )?;
                            return Ok(Self {
                                backend: Arc::new(IrBackend::X86Helper(xb)),
                                irconverter_path: ir_path,
                                dxilconv_path: resolved_dxil,
                                default_entry_point: None,
                            });
                        }
                    }
                }
                Err(ShaderError::LibraryUnavailable(dl_err))
            }
        }
    }

    pub fn with_default_entry_point(mut self, entry: impl Into<String>) -> Self {
        self.default_entry_point = Some(entry.into());
        self
    }

    pub fn irconverter_path(&self) -> &Path {
        &self.irconverter_path
    }

    pub fn dxilconv_path(&self) -> Option<&Path> {
        self.dxilconv_path.as_deref()
    }

    pub fn is_in_process(&self) -> bool {
        matches!(&*self.backend, IrBackend::InProcess(_))
    }
}

impl ShaderTranslator for MetalIrConverterTranslator {
    fn translate(
        &self,
        input: ShaderBytecode<'_>,
        root_sig: &RootSignatureLayout,
    ) -> Result<TranslatedShader, ShaderError> {
        let entry_hint = self.default_entry_point.as_deref();
        let (metallib, entry_point, stage_in_attributes, threads_per_threadgroup) = match input {
            ShaderBytecode::Dxil(bytes) => {
                if bytes.is_empty() {
                    return Err(ShaderError::InvalidBlob("empty DXIL bytecode".into()));
                }
                match &*self.backend {
                    IrBackend::InProcess(b) => b.compile_dxil(bytes, root_sig, entry_hint)?,
                    IrBackend::X86Helper(h) => {
                        h.translate_via_helper(1, bytes, root_sig, entry_hint)?
                    }
                }
            }
            ShaderBytecode::Dxbc(bytes) => {
                if bytes.is_empty() {
                    return Err(ShaderError::InvalidBlob("empty DXBC bytecode".into()));
                }
                if is_dxil_container(bytes) {
                    match &*self.backend {
                        IrBackend::InProcess(b) => b.compile_dxil(bytes, root_sig, entry_hint)?,
                        IrBackend::X86Helper(h) => {
                            h.translate_via_helper(1, bytes, root_sig, entry_hint)?
                        }
                    }
                } else {
                    match &*self.backend {
                        IrBackend::InProcess(b) => {
                            let dxil = b.convert_dxbc_to_dxil(bytes)?;
                            b.compile_dxil(&dxil, root_sig, entry_hint)?
                        }
                        IrBackend::X86Helper(h) => {
                            h.translate_via_helper(2, bytes, root_sig, entry_hint)?
                        }
                    }
                }
            }
            ShaderBytecode::MslSource(_) | ShaderBytecode::PrecompiledAir(_) => {
                return Err(ShaderError::UnsupportedBytecode(
                    "MetalIrConverterTranslator only translates DXIL/DXBC (use CompositeTranslator or DirectMslTranslator for MSL/AIR)",
                ));
            }
        };

        let content_hash = hash_sha256(&[b"AIR:", entry_point.as_bytes(), b"\0", &metallib]);
        Ok(TranslatedShader {
            metallib,
            msl_source: None,
            entry_point,
            so_entry_point: None,
            content_hash,
            stage_in_attributes,
            stage_out_vars: Vec::new(),
            threads_per_threadgroup,
        })
    }

    fn translate_blob(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
    ) -> Result<TranslatedShader, ShaderError> {
        if is_dxil_container(bytes) {
            return self.translate(ShaderBytecode::Dxil(bytes), root_sig);
        }
        if bytes.len() >= 4 && &bytes[0..4] == b"DXBC" {
            return self.translate(ShaderBytecode::Dxbc(bytes), root_sig);
        }
        Err(ShaderError::UnsupportedBytecode(
            "MetalIrConverterTranslator expected DXBC/DXIL bytecode",
        ))
    }

    fn translate_graphics_vs(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        _input_elements: &[VertexInputDesc],
    ) -> Result<TranslatedShader, ShaderError> {
        self.translate_blob(bytes, root_sig)
    }
}

/// Backend routing preference for [`CompositeTranslator`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum ShaderBackendPref {
    /// Try pure-Rust `mt4-dxbc` first for SM4/SM5 DXBC; fall back to `MetalIrConverterTranslator`
    /// (when configured) for DXIL or unsupported SM5 features.
    #[default]
    Auto,
    /// Use pure-Rust `mt4-dxbc` exclusively for DXBC (never invoke Apple `libmetalirconverter`).
    DxbcOnly,
    /// Prefer Apple `libmetalirconverter` when configured, falling back to `mt4-dxbc`.
    IrConvFirst,
}

impl ShaderBackendPref {
    pub fn from_env() -> Self {
        match std::env::var("MT4_SHADER_BACKEND")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "dxbc" | "rust" => Self::DxbcOnly,
            "irconv" | "apple" => Self::IrConvFirst,
            _ => Self::Auto,
        }
    }
}

/// Composite translator routing `MT4M`/`MT4A`/`MTLB`/MSL to [`crate::DirectMslTranslator`],
/// SM4/SM5 `DXBC` to pure-Rust [`crate::DxbcMslTranslator`], SM6+ `DXIL` to pure-Rust
/// [`crate::DxilMslTranslator`], and optional fallback to [`MetalIrConverterTranslator`].
#[derive(Clone, Debug, Default)]
pub struct CompositeTranslator {
    pub direct: crate::DirectMslTranslator,
    pub dxbc: crate::DxbcMslTranslator,
    pub dxil: crate::DxilMslTranslator,
    pub ir_converter: Option<MetalIrConverterTranslator>,
    pub backend: ShaderBackendPref,
}

impl CompositeTranslator {
    pub fn new(
        direct: crate::DirectMslTranslator,
        ir_converter: Option<MetalIrConverterTranslator>,
    ) -> Self {
        Self {
            direct,
            dxbc: crate::DxbcMslTranslator,
            dxil: crate::DxilMslTranslator,
            ir_converter,
            backend: ShaderBackendPref::Auto,
        }
    }

    /// Creates a `CompositeTranslator` using pure-Rust `mt4-dxbc` (SM4/5) and `mt4-dxil` (SM6+)
    /// and optionally loading [`MetalIrConverterTranslator`] from `MT4_IRCONVERTER_PATH` as fallback.
    pub fn from_env() -> Self {
        let backend = ShaderBackendPref::from_env();
        let ir_converter = if backend == ShaderBackendPref::DxbcOnly {
            None
        } else {
            match MetalIrConverterTranslator::from_env() {
                Ok(ir) => Some(ir),
                Err(e) => {
                    if std::env::var_os("MT4_LOG_ERRORS").is_some() {
                        eprintln!("[mt4-shader] MetalIrConverterTranslator::from_env failed: {e}");
                    }
                    None
                }
            }
        };
        Self {
            direct: crate::DirectMslTranslator::default(),
            dxbc: crate::DxbcMslTranslator,
            dxil: crate::DxilMslTranslator,
            ir_converter,
            backend,
        }
    }

    pub fn has_ir_converter(&self) -> bool {
        self.ir_converter.is_some()
    }
}

impl ShaderTranslator for CompositeTranslator {
    fn translate(
        &self,
        input: ShaderBytecode<'_>,
        root_sig: &RootSignatureLayout,
    ) -> Result<TranslatedShader, ShaderError> {
        match input {
            ShaderBytecode::MslSource(_) | ShaderBytecode::PrecompiledAir(_) => {
                self.direct.translate(input, root_sig)
            }
            ShaderBytecode::Dxbc(_) => match self.backend {
                ShaderBackendPref::DxbcOnly => self.dxbc.translate(input, root_sig),
                ShaderBackendPref::IrConvFirst => {
                    if let Some(ref ir) = self.ir_converter {
                        ir.translate(input, root_sig)
                    } else {
                        self.dxbc.translate(input, root_sig)
                    }
                }
                ShaderBackendPref::Auto => match self.dxbc.translate(input, root_sig) {
                    Ok(tr) => Ok(tr),
                    Err(dxbc_err) => {
                        if let Some(ref ir) = self.ir_converter {
                            if std::env::var_os("MT4_LOG_ERRORS").is_some() {
                                eprintln!(
                                    "[mt4-shader] mt4-dxbc fallback to irconverter: {dxbc_err}"
                                );
                            }
                            ir.translate(input, root_sig)
                        } else {
                            Err(dxbc_err)
                        }
                    }
                },
            },
            ShaderBytecode::Dxil(_) => match self.backend {
                ShaderBackendPref::DxbcOnly => self.dxil.translate(input, root_sig),
                ShaderBackendPref::IrConvFirst => {
                    if let Some(ref ir) = self.ir_converter {
                        ir.translate(input, root_sig)
                    } else {
                        self.dxil.translate(input, root_sig)
                    }
                }
                ShaderBackendPref::Auto => match self.dxil.translate(input, root_sig) {
                    Ok(tr) => Ok(tr),
                    Err(dxil_err) => {
                        if let Some(ref ir) = self.ir_converter {
                            if std::env::var_os("MT4_LOG_ERRORS").is_some() {
                                eprintln!(
                                    "[mt4-shader] mt4-dxil fallback to irconverter: {dxil_err}"
                                );
                            }
                            ir.translate(input, root_sig)
                        } else {
                            Err(dxil_err)
                        }
                    }
                },
            },
        }
    }

    fn translate_blob(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
    ) -> Result<TranslatedShader, ShaderError> {
        if bytes.len() >= 4
            && (&bytes[0..4] == crate::MAGIC_MT4M
                || &bytes[0..4] == crate::MAGIC_MT4A
                || &bytes[0..4] == b"MTLB")
        {
            return self.direct.translate_blob(bytes, root_sig);
        }
        if is_dxil_container(bytes) {
            return self.translate(ShaderBytecode::Dxil(bytes), root_sig);
        }
        if bytes.len() >= 4 && &bytes[0..4] == b"DXBC" {
            return self.translate(ShaderBytecode::Dxbc(bytes), root_sig);
        }
        self.direct.translate_blob(bytes, root_sig)
    }

    fn translate_graphics_vs(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        input_elements: &[VertexInputDesc],
    ) -> Result<TranslatedShader, ShaderError> {
        if bytes.len() >= 4
            && (&bytes[0..4] == crate::MAGIC_MT4M
                || &bytes[0..4] == crate::MAGIC_MT4A
                || &bytes[0..4] == b"MTLB")
        {
            return self.direct.translate_graphics_vs(bytes, root_sig, input_elements);
        }
        if is_dxil_container(bytes) {
            return self.translate(ShaderBytecode::Dxil(bytes), root_sig);
        }
        if bytes.len() >= 4 && &bytes[0..4] == b"DXBC" {
            return self.translate(ShaderBytecode::Dxbc(bytes), root_sig);
        }
        self.direct.translate_graphics_vs(bytes, root_sig, input_elements)
    }

    fn translate_graphics_vs_with_so(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        input_elements: &[VertexInputDesc],
        so_plan: Option<&crate::StreamOutputPlan>,
    ) -> Result<TranslatedShader, ShaderError> {
        if so_plan.is_some() {
            if is_dxil_container(bytes) {
                return self
                    .dxil
                    .translate_graphics_vs_with_so(bytes, root_sig, input_elements, so_plan);
            }
            if bytes.len() >= 4 && &bytes[0..4] == b"DXBC" {
                return self
                    .dxbc
                    .translate_graphics_vs_with_so(bytes, root_sig, input_elements, so_plan);
            }
        }
        self.translate_graphics_vs(bytes, root_sig, input_elements)
    }

    fn translate_graphics_ps(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        ps_opts: Option<&crate::PixelShaderOptions>,
    ) -> Result<TranslatedShader, ShaderError> {
        if bytes.len() >= 4
            && (&bytes[0..4] == crate::MAGIC_MT4M
                || &bytes[0..4] == crate::MAGIC_MT4A
                || &bytes[0..4] == b"MTLB")
        {
            return self.direct.translate_blob(bytes, root_sig);
        }
        if is_dxil_container(bytes) {
            if self.backend == ShaderBackendPref::IrConvFirst {
                if let Some(ir) = &self.ir_converter {
                    return ir.translate(ShaderBytecode::Dxil(bytes), root_sig);
                }
            }
            return match self.dxil.translate_graphics_ps(bytes, root_sig, ps_opts) {
                Ok(t) => Ok(t),
                Err(e) => {
                    if self.backend == ShaderBackendPref::Auto {
                        if let Some(ir) = &self.ir_converter {
                            return ir.translate(ShaderBytecode::Dxil(bytes), root_sig);
                        }
                    }
                    Err(e)
                }
            };
        }
        if bytes.len() >= 4 && &bytes[0..4] == b"DXBC" {
            if self.backend == ShaderBackendPref::IrConvFirst {
                if let Some(ir) = &self.ir_converter {
                    return ir.translate(ShaderBytecode::Dxbc(bytes), root_sig);
                }
            }
            return match self.dxbc.translate_graphics_ps(bytes, root_sig, ps_opts) {
                Ok(t) => Ok(t),
                Err(e) => {
                    if self.backend == ShaderBackendPref::Auto {
                        if let Some(ir) = &self.ir_converter {
                            return ir.translate(ShaderBytecode::Dxbc(bytes), root_sig);
                        }
                    }
                    Err(e)
                }
            };
        }
        self.direct.translate_blob(bytes, root_sig)
    }
}

/// Returns `true` if `bytes` is raw LLVM/DXIL bitcode (`BC\xc0\xde` or `0x0b17c0de` wrapper)
/// or a `DXBC` container holding a `DXIL` chunk.
pub fn is_dxil_container(bytes: &[u8]) -> bool {
    if bytes.len() >= 4
        && (&bytes[0..4] == b"BC\xc0\xde" || bytes[0..4] == [0xde, 0xc0, 0x17, 0x0b])
    {
        return true;
    }
    if bytes.len() >= 32 && &bytes[0..4] == b"DXBC" {
        let chunk_count = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
        let Some(table_end) = 32usize.checked_add(chunk_count.saturating_mul(4)) else {
            return false;
        };
        if table_end > bytes.len() {
            return false;
        }
        for i in 0..chunk_count {
            let off_pos = 32 + i * 4;
            let off = u32::from_le_bytes([
                bytes[off_pos],
                bytes[off_pos + 1],
                bytes[off_pos + 2],
                bytes[off_pos + 3],
            ]) as usize;
            if off.saturating_add(8) <= bytes.len()
                && (&bytes[off..off + 4] == b"DXIL" || &bytes[off..off + 4] == b"ILDB")
            {
                return true;
            }
        }
    }
    false
}

fn is_arch_mismatch_error(err: &str) -> bool {
    err.contains("incompatible architecture")
        || err.contains("no suitable image found")
        || err.contains("have 'x86_64'")
}

fn serialize_dxbc_rts0_if_nonempty(layout: &RootSignatureLayout) -> Option<Vec<u8>> {
    if layout.params.is_empty() && layout.static_samplers.is_empty() && layout.flags == 0 {
        return None;
    }

    let mut rts = Vec::new();
    let header_size = 24usize;
    let params_offset = header_size;
    let params_table_size = layout.params.len() * 12;
    rts.resize(header_size + params_table_size, 0);

    let mut param_headers = Vec::with_capacity(layout.params.len());
    for p in &layout.params {
        let data_off = rts.len() as u32;
        match p {
            RootParameter::DescriptorTable { ranges, visibility } => {
                param_headers.push((0u32, *visibility, data_off));
                let ranges_off = (rts.len() + 8) as u32;
                rts.extend_from_slice(&(ranges.len() as u32).to_le_bytes());
                rts.extend_from_slice(&ranges_off.to_le_bytes());
                for r in ranges {
                    rts.extend_from_slice(&(r.range_type as u32).to_le_bytes());
                    rts.extend_from_slice(&r.num_descriptors.to_le_bytes());
                    rts.extend_from_slice(&r.base_shader_register.to_le_bytes());
                    rts.extend_from_slice(&r.register_space.to_le_bytes());
                    rts.extend_from_slice(&r.offset_in_descriptors_from_table_start.to_le_bytes());
                }
            }
            RootParameter::Constants32Bit {
                shader_register,
                register_space,
                num_32bit_values,
                visibility,
            } => {
                param_headers.push((1u32, *visibility, data_off));
                rts.extend_from_slice(&shader_register.to_le_bytes());
                rts.extend_from_slice(&register_space.to_le_bytes());
                rts.extend_from_slice(&num_32bit_values.to_le_bytes());
            }
            RootParameter::Descriptor {
                kind,
                shader_register,
                register_space,
                visibility,
                ..
            } => {
                let ptype = match kind {
                    RootDescriptorType::Cbv => 2u32,
                    RootDescriptorType::Srv => 3u32,
                    RootDescriptorType::Uav => 4u32,
                    RootDescriptorType::Sampler => 2u32,
                };
                param_headers.push((ptype, *visibility, data_off));
                rts.extend_from_slice(&shader_register.to_le_bytes());
                rts.extend_from_slice(&register_space.to_le_bytes());
            }
        }
    }

    let static_samplers_offset = rts.len() as u32;
    for ss in &layout.static_samplers {
        rts.extend_from_slice(&ss.filter.to_le_bytes());
        rts.extend_from_slice(&ss.addr_u.to_le_bytes());
        rts.extend_from_slice(&ss.addr_v.to_le_bytes());
        rts.extend_from_slice(&ss.addr_w.to_le_bytes());
        rts.extend_from_slice(&ss.mip_lod_bias.to_le_bytes());
        rts.extend_from_slice(&ss.max_anisotropy.to_le_bytes());
        rts.extend_from_slice(&ss.comparison_func.to_le_bytes());
        rts.extend_from_slice(&ss.border_color.to_le_bytes());
        rts.extend_from_slice(&ss.min_lod.to_le_bytes());
        rts.extend_from_slice(&ss.max_lod.to_le_bytes());
        rts.extend_from_slice(&ss.shader_register.to_le_bytes());
        rts.extend_from_slice(&ss.register_space.to_le_bytes());
        rts.extend_from_slice(&ss.shader_visibility.to_le_bytes());
    }

    rts[0..4].copy_from_slice(&1u32.to_le_bytes());
    rts[4..8].copy_from_slice(&(layout.params.len() as u32).to_le_bytes());
    rts[8..12].copy_from_slice(&(params_offset as u32).to_le_bytes());
    rts[12..16].copy_from_slice(&(layout.static_samplers.len() as u32).to_le_bytes());
    rts[16..20].copy_from_slice(&static_samplers_offset.to_le_bytes());
    rts[20..24].copy_from_slice(&layout.flags.to_le_bytes());

    for (i, (pt, vis, doff)) in param_headers.iter().enumerate() {
        let base = params_offset + i * 12;
        rts[base..base + 4].copy_from_slice(&pt.to_le_bytes());
        rts[base + 4..base + 8].copy_from_slice(&vis.to_le_bytes());
        rts[base + 8..base + 12].copy_from_slice(&doff.to_le_bytes());
    }

    // Wrap RTS0 chunk inside DXBC container.
    let total_len = 32 + 4 + 8 + rts.len();
    let mut dxbc = Vec::with_capacity(total_len);
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]); // digest (unused by IRVersionedRootSignatureDescriptorCreateFromBlob)
    dxbc.extend_from_slice(&1u32.to_le_bytes()); // major=1, minor=0
    dxbc.extend_from_slice(&(total_len as u32).to_le_bytes());
    dxbc.extend_from_slice(&1u32.to_le_bytes()); // chunk_count = 1
    dxbc.extend_from_slice(&36u32.to_le_bytes()); // chunk[0] offset = 36
    dxbc.extend_from_slice(b"RTS0");
    dxbc.extend_from_slice(&(rts.len() as u32).to_le_bytes());
    dxbc.extend_from_slice(&rts);
    Some(dxbc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_mock_helper(dir: &Path, script_body: &str) -> PathBuf {
        let path = dir.join("mock_helper.py");
        std::fs::write(&path, script_body).expect("write mock helper");
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms).unwrap();
        path
    }

    #[test]
    fn x86_helper_validates_sizes_before_write_and_respawns_once_on_eof() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mt4_helper_test_{nonce}"));
        std::fs::create_dir_all(&dir).unwrap();
        let count_file = dir.join("spawn_count.txt");

        // Mock helper that writes a 16-byte OK handshake, increments spawn_count,
        // and on the 1st spawn exits immediately (EOF/broken pipe) on the 2nd request,
        // while the 2nd spawn succeeds cleanly!
        let script = format!(
            r#"#!/usr/bin/env python3
import os, struct, sys

count_path = {count_path:?}
cnt = 0
if os.path.exists(count_path):
    cnt = int(open(count_path).read().strip() or "0")
cnt += 1
with open(count_path, "w") as f:
    f.write(str(cnt))

# Handshake OK (status=0, l1=0, l2=0, l3=0)
sys.stdout.buffer.write(struct.pack("<IIII", 0, 0, 0, 0))
sys.stdout.buffer.flush()

req_idx = 0
while True:
    hdr = sys.stdin.buffer.read(16)
    if len(hdr) < 16:
        break
    kind, slen, rslen, eplen = struct.unpack("<IIII", hdr)
    payload = sys.stdin.buffer.read(slen + rslen + eplen)
    if len(payload) < slen + rslen + eplen:
        break
    req_idx += 1
    if cnt == 1 and req_idx == 2:
        # Simulate crash / EOF before writing response
        sys.exit(1)
    ml = b"MTLB_OK"
    ep = b"vs_main"
    vinfo = struct.pack("<IIII", 1, 1, 0, 9) + b"position0"
    sys.stdout.buffer.write(struct.pack("<IIII", 0, len(ml), len(ep), len(vinfo)))
    sys.stdout.buffer.write(ml + ep + vinfo)
    sys.stdout.buffer.flush()
"#,
            count_path = count_file.to_string_lossy()
        );
        let helper = make_mock_helper(&dir, &script);
        let dummy_ir = dir.join("dummy_ir.dylib");
        std::fs::write(&dummy_ir, b"").unwrap();

        let backend = X86HelperBackend::load(helper, dummy_ir, None).expect("load mock helper");
        let rs = RootSignatureLayout::default();

        // 1) Normal request on spawn #1 succeeds and parses stage_in_attributes!
        let (ml, ep, attrs, tg) = backend
            .translate_via_helper(1, b"DXBC", &rs, Some("vs_main"))
            .expect("first request");
        assert_eq!(ml, b"MTLB_OK");
        assert_eq!(ep, "vs_main");
        assert_eq!(tg, [1, 1, 1]);
        assert_eq!(
            attrs,
            vec![StageInAttribute {
                name: "position0".to_string(),
                attribute_index: IR_STAGE_IN_ATTRIBUTE_START_INDEX,
            }]
        );

        // 2) Oversized ep_len (> 4096) and shader_len (> 64 MiB) are rejected in Rust
        //    BEFORE writing to the helper (spawn count remains 1, helper is not poisoned!).
        let long_ep = "a".repeat(4097);
        let err_ep = backend
            .translate_via_helper(1, b"DXBC", &rs, Some(&long_ep))
            .unwrap_err();
        assert!(matches!(err_ep, ShaderError::InvalidBlob(_)));

        let huge_shader = vec![0u8; MAX_HELPER_SHADER_LEN + 1];
        let err_sh = backend
            .translate_via_helper(1, &huge_shader, &rs, None)
            .unwrap_err();
        assert!(matches!(err_sh, ShaderError::InvalidBlob(_)));
        assert_eq!(std::fs::read_to_string(&count_file).unwrap().trim(), "1");

        // 3) Request #2 crashes spawn #1 (EOF); backend automatically reaps and respawns once!
        let (ml2, ep2, _, _) = backend
            .translate_via_helper(1, b"DXBC", &rs, Some("vs_main"))
            .expect("auto-respawn on EOF");
        assert_eq!(ml2, b"MTLB_OK");
        assert_eq!(ep2, "vs_main");
        assert_eq!(std::fs::read_to_string(&count_file).unwrap().trim(), "2");

        // 4) Failed handshake reaps child without zombie.
        let bad_helper = make_mock_helper(
            &dir,
            "#!/usr/bin/env python3\nimport struct, sys\nmsg = b'bad_init'\nsys.stdout.buffer.write(struct.pack('<IIII', 1, len(msg), 0, 0) + msg)\nsys.stdout.buffer.flush()\n",
        );
        let err_init = X86HelperBackend::spawn_and_handshake(&bad_helper, &dir, None);
        assert!(matches!(err_init, Err(ShaderError::LibraryUnavailable(m)) if m == "bad_init"));

        drop(backend);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
