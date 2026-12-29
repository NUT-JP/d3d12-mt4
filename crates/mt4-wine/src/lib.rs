//! Wine unixlib bridge (`d3d12mt4.so`).
//!
//! Exports `__wine_unix_call_funcs` (and `__wine_unix_call_wow64_funcs`) matching Wine 11.2/12's
//! unixlib ABI and wires `WinemacLayerProvider` into a global `OnceLock<Mt4Engine>`.

#![allow(non_upper_case_globals)]

use core::ffi::{c_char, c_int, c_void, CStr};
use std::sync::{Arc, OnceLock};

use mt4_core::{MetalLayerProvider, MetalViewSurface, Mt4Engine, Mt4Error, Mt4Result};
use mt4_hal::{Mt4Device, Mt4MetalLayer};
use mt4_wire::Mt4UnixOp;

const RTLD_LAZY: c_int = 0x1;
const RTLD_NOLOAD: c_int = 0x10;
const RTLD_DEFAULT: *mut c_void = (-2isize) as *mut c_void;

extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn _dyld_image_count() -> u32;
    fn _dyld_get_image_name(image_index: u32) -> *const c_char;
}

/// Wine `macdrv_win_data` prefix layout verified against `winemac.so`.
#[repr(C)]
struct MacdrvWinData {
    hwnd: *mut c_void,              // +0x00
    cocoa_window: *mut c_void,      // +0x08
    cocoa_view: *mut c_void,        // +0x10
    client_cocoa_view: *mut c_void, // +0x18
}

/// Wine `winemac.so` `_macdrv_functions` 10-slot jump table.
#[repr(C)]
#[derive(Copy, Clone)]
struct MacdrvFunctions {
    init_display_devices: Option<unsafe extern "C" fn(i32)>,
    get_win_data: Option<unsafe extern "C" fn(*mut c_void) -> *mut MacdrvWinData>,
    release_win_data: Option<unsafe extern "C" fn(*mut MacdrvWinData)>,
    get_cocoa_window: Option<unsafe extern "C" fn(*mut c_void, i32) -> *mut c_void>,
    create_metal_device: Option<unsafe extern "C" fn() -> *mut c_void>,
    release_metal_device: Option<unsafe extern "C" fn(*mut c_void)>,
    view_create_metal_view: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void>,
    view_get_metal_layer: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
    view_release_metal_view: Option<unsafe extern "C" fn(*mut c_void)>,
    on_main_thread: Option<unsafe extern "C" fn(*mut c_void)>,
}

static MACDRV_FUNCS_PTR: OnceLock<usize> = OnceLock::new();

fn resolve_macdrv_functions() -> Option<&'static MacdrvFunctions> {
    let addr = if let Some(&cached) = MACDRV_FUNCS_PTR.get() {
        cached
    } else {
        let mut sym = unsafe { dlsym(RTLD_DEFAULT, c"macdrv_functions".as_ptr()) };
        if sym.is_null() {
            // Fallback: winemac.so may have been dlopen'd with RTLD_LOCAL.
            let count = unsafe { _dyld_image_count() };
            for i in 0..count {
                let name_ptr = unsafe { _dyld_get_image_name(i) };
                if name_ptr.is_null() {
                    continue;
                }
                let Ok(name) = (unsafe { CStr::from_ptr(name_ptr) }).to_str() else {
                    continue;
                };
                if name.ends_with("/winemac.so") || name == "winemac.so" {
                    let handle = unsafe { dlopen(name_ptr, RTLD_NOLOAD | RTLD_LAZY) };
                    if !handle.is_null() {
                        sym = unsafe { dlsym(handle, c"macdrv_functions".as_ptr()) };
                        if !sym.is_null() {
                            break;
                        }
                    }
                }
            }
        }
        if sym.is_null() {
            return None;
        }
        let _ = MACDRV_FUNCS_PTR.set(sym as usize);
        sym as usize
    };
    if addr == 0 {
        None
    } else {
        Some(unsafe { &*(addr as *const MacdrvFunctions) })
    }
}

unsafe fn release_macdrv_metal_view(metal_view: *mut c_void) {
    if metal_view.is_null() {
        return;
    }
    if let Some(funcs) = resolve_macdrv_functions() {
        if let Some(release_view) = funcs.view_release_metal_view {
            release_view(metal_view);
        }
    }
}

/// Resolves `CAMetalLayer*` for a Wine `HWND` via `winemac.so`'s `_macdrv_functions`.
pub struct WinemacLayerProvider;

impl WinemacLayerProvider {
    pub fn new() -> Self {
        Self
    }
}

impl Default for WinemacLayerProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl MetalLayerProvider for WinemacLayerProvider {
    fn create_layer_for_hwnd(
        &self,
        hwnd: u64,
        _device: &Mt4Device,
    ) -> Mt4Result<Option<MetalViewSurface>> {
        if hwnd == 0 {
            return Ok(None);
        }
        let Some(funcs) = resolve_macdrv_functions() else {
            return Ok(None);
        };
        let (
            Some(get_win_data),
            Some(release_win_data),
            Some(create_metal_device),
            Some(release_metal_device),
            Some(view_create_metal_view),
            Some(view_get_metal_layer),
        ) = (
            funcs.get_win_data,
            funcs.release_win_data,
            funcs.create_metal_device,
            funcs.release_metal_device,
            funcs.view_create_metal_view,
            funcs.view_get_metal_layer,
        )
        else {
            return Err(Mt4Error::Fail(
                "winemac.so macdrv_functions missing required Metal entrypoints".into(),
            ));
        };

        unsafe {
            let win_data = get_win_data(hwnd as usize as *mut c_void);
            if win_data.is_null() {
                return Ok(None);
            }
            let client_view = (*win_data).client_cocoa_view;
            if client_view.is_null() {
                release_win_data(win_data);
                return Err(Mt4Error::Fail(
                    "macdrv_win_data.client_cocoa_view is null".into(),
                ));
            }

            let metal_dev = create_metal_device();
            if metal_dev.is_null() {
                release_win_data(win_data);
                return Err(Mt4Error::Fail(
                    "macdrv_create_metal_device returned null".into(),
                ));
            }

            // Note: winemac's view_create_metal_view and view_get_metal_layer internally
            // dispatch onto AppKit's main thread via on_main_thread.
            let metal_view = view_create_metal_view(client_view, metal_dev);
            release_metal_device(metal_dev);
            release_win_data(win_data);

            if metal_view.is_null() {
                return Err(Mt4Error::Fail(
                    "macdrv_view_create_metal_view returned null".into(),
                ));
            }

            let layer_ptr = view_get_metal_layer(metal_view);
            if layer_ptr.is_null() {
                release_macdrv_metal_view(metal_view);
                return Err(Mt4Error::Fail(
                    "macdrv_view_get_metal_layer returned null".into(),
                ));
            }

            let Some(layer) = Mt4MetalLayer::from_raw(layer_ptr) else {
                release_macdrv_metal_view(metal_view);
                return Err(Mt4Error::Fail("invalid CAMetalLayer pointer".into()));
            };

            Ok(Some(MetalViewSurface::new(
                layer,
                metal_view,
                Some(release_macdrv_metal_view),
            )))
        }
    }
}

static ENGINE: OnceLock<Mt4Engine> = OnceLock::new();

#[inline]
fn engine() -> &'static Mt4Engine {
    ENGINE.get_or_init(|| {
        let cache_dir = std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|h| std::path::PathBuf::from(h).join("Library/Caches/d3d12-mt4/pso-v2"));
        Mt4Engine::with_layer_provider_and_cache_dir(
            Arc::new(WinemacLayerProvider::new()),
            cache_dir,
        )
    })
}

/// Wine `unixlib_entry_t`: `typedef NTSTATUS (*unixlib_entry_t)(void *args);`
pub type UnixlibEntry = unsafe extern "C" fn(*mut c_void) -> i32;

macro_rules! define_unix_op {
    ($fn_name:ident, $op:expr) => {
        unsafe extern "C" fn $fn_name(args: *mut c_void) -> i32 {
            engine().dispatch_unix_op($op as u32, args)
        }
    };
}

define_unix_op!(op_init, Mt4UnixOp::Init);
define_unix_op!(op_create_device, Mt4UnixOp::CreateDevice);
define_unix_op!(op_destroy_object, Mt4UnixOp::DestroyObject);
define_unix_op!(op_create_command_queue, Mt4UnixOp::CreateCommandQueue);
define_unix_op!(op_create_command_allocator, Mt4UnixOp::CreateCommandAllocator);
define_unix_op!(op_reset_command_allocator, Mt4UnixOp::ResetCommandAllocator);
define_unix_op!(op_create_command_list, Mt4UnixOp::CreateCommandList);
define_unix_op!(op_reset_command_list, Mt4UnixOp::ResetCommandList);
define_unix_op!(op_close_command_list, Mt4UnixOp::CloseCommandList);
define_unix_op!(op_execute_command_lists, Mt4UnixOp::ExecuteCommandLists);
define_unix_op!(op_create_committed_resource, Mt4UnixOp::CreateCommittedResource);
define_unix_op!(op_map_resource, Mt4UnixOp::MapResource);
define_unix_op!(op_unmap_resource, Mt4UnixOp::UnmapResource);
define_unix_op!(op_create_fence, Mt4UnixOp::CreateFence);
define_unix_op!(op_fence_get_completed_value, Mt4UnixOp::FenceGetCompletedValue);
define_unix_op!(op_wait_for_fence, Mt4UnixOp::WaitForFence);
define_unix_op!(op_fence_signal_cpu, Mt4UnixOp::FenceSignalCpu);
define_unix_op!(op_queue_signal, Mt4UnixOp::QueueSignal);
define_unix_op!(op_queue_wait, Mt4UnixOp::QueueWait);
define_unix_op!(op_create_descriptor_heap, Mt4UnixOp::CreateDescriptorHeap);
define_unix_op!(op_create_view, Mt4UnixOp::CreateView);
define_unix_op!(op_copy_descriptors_simple, Mt4UnixOp::CopyDescriptorsSimple);
define_unix_op!(op_create_root_signature, Mt4UnixOp::CreateRootSignature);
define_unix_op!(op_create_graphics_pso, Mt4UnixOp::CreateGraphicsPipelineState);
define_unix_op!(op_create_compute_pso, Mt4UnixOp::CreateComputePipelineState);
define_unix_op!(op_create_swap_chain_for_hwnd, Mt4UnixOp::CreateSwapChainForHwnd);
define_unix_op!(op_swap_chain_present, Mt4UnixOp::SwapChainPresent);
define_unix_op!(op_swap_chain_resize_buffers, Mt4UnixOp::SwapChainResizeBuffers);
define_unix_op!(op_query_adapter_info, Mt4UnixOp::QueryAdapterInfo);
define_unix_op!(
    op_swap_chain_get_current_back_buffer_index,
    Mt4UnixOp::SwapChainGetCurrentBackBufferIndex
);
define_unix_op!(op_create_heap, Mt4UnixOp::CreateHeap);
define_unix_op!(op_create_placed_resource, Mt4UnixOp::CreatePlacedResource);
define_unix_op!(op_create_command_signature, Mt4UnixOp::CreateCommandSignature);
define_unix_op!(op_create_query_heap, Mt4UnixOp::CreateQueryHeap);
define_unix_op!(op_get_res_alloc_info, Mt4UnixOp::GetResourceAllocationInfo);

const UNIX_CALL_TABLE: [UnixlibEntry; 35] = [
    op_init,                                       // 0
    op_create_device,                              // 1
    op_destroy_object,                             // 2
    op_create_command_queue,                       // 3
    op_create_command_allocator,                   // 4
    op_reset_command_allocator,                    // 5
    op_create_command_list,                        // 6
    op_reset_command_list,                         // 7
    op_close_command_list,                         // 8
    op_execute_command_lists,                      // 9
    op_create_committed_resource,                  // 10
    op_map_resource,                               // 11
    op_unmap_resource,                             // 12
    op_create_fence,                               // 13
    op_fence_get_completed_value,                  // 14
    op_wait_for_fence,                             // 15
    op_fence_signal_cpu,                           // 16
    op_queue_signal,                               // 17
    op_queue_wait,                                 // 18
    op_create_descriptor_heap,                     // 19
    op_create_view,                                // 20
    op_copy_descriptors_simple,                    // 21
    op_create_root_signature,                      // 22
    op_create_graphics_pso,                        // 23
    op_create_compute_pso,                         // 24
    op_create_swap_chain_for_hwnd,                 // 25
    op_swap_chain_present,                         // 26
    op_swap_chain_resize_buffers,                  // 27
    op_query_adapter_info,                         // 28
    op_swap_chain_get_current_back_buffer_index,   // 29
    op_create_heap,                                // 30
    op_create_placed_resource,                     // 31
    op_create_command_signature,                   // 32
    op_create_query_heap,                          // 33
    op_get_res_alloc_info,                         // 34
];

#[no_mangle]
pub static __wine_unix_call_funcs: [UnixlibEntry; 35] = UNIX_CALL_TABLE;

#[no_mangle]
pub static __wine_unix_call_wow64_funcs: [UnixlibEntry; 35] = UNIX_CALL_TABLE;
