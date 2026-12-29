#include "../include/com_common.h"

/* ============================================================================
 * Forward declarations
 * ============================================================================ */

typedef struct Mt4DxgiFactory Mt4DxgiFactory;
typedef struct Mt4DxgiAdapter Mt4DxgiAdapter;
typedef struct Mt4DxgiOutput Mt4DxgiOutput;
typedef struct Mt4DxgiSwapChain Mt4DxgiSwapChain;

static HRESULT create_dxgi_adapter(Mt4DxgiFactory *factory, UINT idx, REFIID riid, void **ppv);

/* ============================================================================
 * IDXGIOutput6
 * ============================================================================ */

struct Mt4DxgiOutput {
    const IDXGIOutput6Vtbl *lpVtbl;
    volatile LONG refcount;
    Mt4DxgiAdapter *parent;
};

static HRESULT STDMETHODCALLTYPE dxgi_output_qi(IDXGIOutput6 *iface, REFIID riid, void **ppv) {
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_IDXGIObject) ||
        IsEqualIID(riid, &IID_IDXGIOutput) ||
        IsEqualIID(riid, &IID_IDXGIOutput1) ||
        IsEqualIID(riid, &IID_IDXGIOutput2) ||
        IsEqualIID(riid, &IID_IDXGIOutput3) ||
        IsEqualIID(riid, &IID_IDXGIOutput4) ||
        IsEqualIID(riid, &IID_IDXGIOutput5) ||
        IsEqualIID(riid, &IID_IDXGIOutput6)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE dxgi_output_addref(IDXGIOutput6 *iface) {
    Mt4DxgiOutput *self = (Mt4DxgiOutput *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE dxgi_output_release(IDXGIOutput6 *iface) {
    Mt4DxgiOutput *self = (Mt4DxgiOutput *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        if (self->parent) {
            ((IDXGIAdapter4 *)self->parent)->lpVtbl->Release((IDXGIAdapter4 *)self->parent);
        }
        free(self);
    }
    return rc;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_set_private_data(
    IDXGIOutput6 *iface, REFGUID guid, UINT data_size, const void *data) {
    (void)iface; (void)guid; (void)data_size; (void)data;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_output_set_private_data_iface(
    IDXGIOutput6 *iface, REFGUID guid, const IUnknown *object) {
    (void)iface; (void)guid; (void)object;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_output_get_private_data(
    IDXGIOutput6 *iface, REFGUID guid, UINT *data_size, void *data) {
    (void)iface; (void)guid; (void)data_size; (void)data;
    return DXGI_ERROR_NOT_FOUND;
}
static HRESULT STDMETHODCALLTYPE dxgi_output_get_parent(
    IDXGIOutput6 *iface, REFIID riid, void **parent) {
    Mt4DxgiOutput *self = (Mt4DxgiOutput *)iface;
    if (!self->parent) return E_FAIL;
    return ((IDXGIAdapter4 *)self->parent)->lpVtbl->QueryInterface(
        (IDXGIAdapter4 *)self->parent, riid, parent);
}

static HRESULT STDMETHODCALLTYPE dxgi_output_get_desc(
    IDXGIOutput6 *iface, DXGI_OUTPUT_DESC *desc) {
    (void)iface;
    if (!desc) return E_INVALIDARG;
    memset(desc, 0, sizeof(*desc));
    static const WCHAR name[] = L"\\\\.\\DISPLAY1";
    memcpy(desc->DeviceName, name, sizeof(name));
    desc->DesktopCoordinates.left = 0;
    desc->DesktopCoordinates.top = 0;
    desc->DesktopCoordinates.right = GetSystemMetrics(SM_CXSCREEN);
    desc->DesktopCoordinates.bottom = GetSystemMetrics(SM_CYSCREEN);
    if (desc->DesktopCoordinates.right <= 0) desc->DesktopCoordinates.right = 1920;
    if (desc->DesktopCoordinates.bottom <= 0) desc->DesktopCoordinates.bottom = 1080;
    desc->AttachedToDesktop = TRUE;
    desc->Rotation = DXGI_MODE_ROTATION_IDENTITY;
    desc->Monitor = MonitorFromPoint((POINT){0, 0}, MONITOR_DEFAULTTOPRIMARY);
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_get_display_mode_list(
    IDXGIOutput6 *iface, DXGI_FORMAT format, UINT flags, UINT *mode_count, DXGI_MODE_DESC *desc) {
    (void)iface; (void)flags;
    if (!mode_count) return E_INVALIDARG;
    if (!desc) {
        *mode_count = 1;
        return S_OK;
    }
    if (*mode_count == 0) return DXGI_ERROR_MORE_DATA;
    memset(desc, 0, sizeof(*desc));
    desc->Width = 1920;
    desc->Height = 1080;
    desc->RefreshRate.Numerator = 60;
    desc->RefreshRate.Denominator = 1;
    desc->Format = format;
    *mode_count = 1;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_find_closest(
    IDXGIOutput6 *iface, const DXGI_MODE_DESC *mode, DXGI_MODE_DESC *closest, IUnknown *device) {
    (void)iface; (void)device;
    if (!mode || !closest) return E_INVALIDARG;
    *closest = *mode;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_wait_vblank(IDXGIOutput6 *iface) {
    (void)iface;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_take_ownership(
    IDXGIOutput6 *iface, IUnknown *device, WINBOOL exclusive) {
    (void)iface; (void)device; (void)exclusive;
    return S_OK;
}

static void STDMETHODCALLTYPE dxgi_output_release_ownership(IDXGIOutput6 *iface) {
    (void)iface;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_get_gamma_caps(
    IDXGIOutput6 *iface, DXGI_GAMMA_CONTROL_CAPABILITIES *caps) {
    (void)iface; (void)caps;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dxgi_output_set_gamma(
    IDXGIOutput6 *iface, const DXGI_GAMMA_CONTROL *ctrl) {
    (void)iface; (void)ctrl;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dxgi_output_get_gamma(
    IDXGIOutput6 *iface, DXGI_GAMMA_CONTROL *ctrl) {
    (void)iface; (void)ctrl;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dxgi_output_set_display_surface(
    IDXGIOutput6 *iface, IDXGISurface *surf) {
    (void)iface; (void)surf;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dxgi_output_get_display_surface(
    IDXGIOutput6 *iface, IDXGISurface *surf) {
    (void)iface; (void)surf;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dxgi_output_get_frame_stats(
    IDXGIOutput6 *iface, DXGI_FRAME_STATISTICS *stats) {
    (void)iface;
    if (!stats) return E_INVALIDARG;
    memset(stats, 0, sizeof(*stats));
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_get_display_mode_list1(
    IDXGIOutput6 *iface, DXGI_FORMAT enum_format, UINT flags, UINT *num_modes, DXGI_MODE_DESC1 *desc) {
    (void)iface; (void)flags;
    if (!num_modes) return E_INVALIDARG;
    if (!desc) {
        *num_modes = 1;
        return S_OK;
    }
    if (*num_modes == 0) return DXGI_ERROR_MORE_DATA;
    int cx = GetSystemMetrics(SM_CXSCREEN);
    int cy = GetSystemMetrics(SM_CYSCREEN);
    memset(desc, 0, sizeof(*desc));
    desc->Width = cx > 0 ? (UINT)cx : 1920u;
    desc->Height = cy > 0 ? (UINT)cy : 1080u;
    desc->RefreshRate.Numerator = 60;
    desc->RefreshRate.Denominator = 1;
    desc->Format = enum_format;
    desc->ScanlineOrdering = DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE;
    desc->Scaling = DXGI_MODE_SCALING_UNSPECIFIED;
    desc->Stereo = FALSE;
    *num_modes = 1;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_find_closest1(
    IDXGIOutput6 *iface, const DXGI_MODE_DESC1 *mode, DXGI_MODE_DESC1 *closest, IUnknown *device) {
    (void)iface; (void)device;
    if (!mode || !closest) return E_INVALIDARG;
    *closest = *mode;
    if (closest->Width == 0) closest->Width = 1920u;
    if (closest->Height == 0) closest->Height = 1080u;
    if (closest->Format == DXGI_FORMAT_UNKNOWN) closest->Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    if (closest->RefreshRate.Numerator == 0 || closest->RefreshRate.Denominator == 0) {
        closest->RefreshRate.Numerator = 60;
        closest->RefreshRate.Denominator = 1;
    }
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_get_display_surface1(
    IDXGIOutput6 *iface, IDXGIResource *dest) {
    (void)iface; (void)dest;
    return E_NOTIMPL;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_duplicate_output(
    IDXGIOutput6 *iface, IUnknown *device, IDXGIOutputDuplication **dup) {
    (void)iface; (void)device;
    if (dup) *dup = NULL;
    return DXGI_ERROR_UNSUPPORTED;
}

static WINBOOL STDMETHODCALLTYPE dxgi_output_supports_overlays(IDXGIOutput6 *iface) {
    (void)iface;
    return FALSE;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_check_overlay_support(
    IDXGIOutput6 *iface, DXGI_FORMAT fmt, IUnknown *dev, UINT *flags) {
    (void)iface; (void)fmt; (void)dev;
    if (!flags) return E_INVALIDARG;
    *flags = 0;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_check_overlay_cs_support(
    IDXGIOutput6 *iface, DXGI_FORMAT fmt, DXGI_COLOR_SPACE_TYPE cs, IUnknown *dev, UINT *flags) {
    (void)iface; (void)fmt; (void)cs; (void)dev;
    if (!flags) return E_INVALIDARG;
    *flags = 0;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_duplicate_output1(
    IDXGIOutput6 *iface, IUnknown *dev, UINT flags, UINT fmt_count,
    const DXGI_FORMAT *fmts, IDXGIOutputDuplication **dup) {
    (void)iface; (void)dev; (void)flags; (void)fmt_count; (void)fmts;
    if (dup) *dup = NULL;
    return DXGI_ERROR_UNSUPPORTED;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_get_desc1(
    IDXGIOutput6 *iface, DXGI_OUTPUT_DESC1 *desc) {
    if (!desc) return E_INVALIDARG;
    DXGI_OUTPUT_DESC base;
    HRESULT hr = dxgi_output_get_desc(iface, &base);
    if (FAILED(hr)) return hr;
    memset(desc, 0, sizeof(*desc));
    memcpy(desc->DeviceName, base.DeviceName, sizeof(desc->DeviceName));
    desc->DesktopCoordinates = base.DesktopCoordinates;
    desc->AttachedToDesktop = base.AttachedToDesktop;
    desc->Rotation = base.Rotation;
    desc->Monitor = base.Monitor;
    desc->BitsPerColor = 8;
    desc->ColorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    desc->RedPrimary[0] = 0.640f;
    desc->RedPrimary[1] = 0.330f;
    desc->GreenPrimary[0] = 0.300f;
    desc->GreenPrimary[1] = 0.600f;
    desc->BluePrimary[0] = 0.150f;
    desc->BluePrimary[1] = 0.060f;
    desc->WhitePoint[0] = 0.3127f;
    desc->WhitePoint[1] = 0.3290f;
    desc->MinLuminance = 0.01f;
    desc->MaxLuminance = 300.0f;
    desc->MaxFullFrameLuminance = 300.0f;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_output_check_hw_comp_support(
    IDXGIOutput6 *iface, UINT *flags) {
    (void)iface;
    if (!flags) return E_INVALIDARG;
    *flags = 0;
    return S_OK;
}

static const IDXGIOutput6Vtbl g_dxgi_output_vtbl = {
    dxgi_output_qi,
    dxgi_output_addref,
    dxgi_output_release,
    dxgi_output_set_private_data,
    dxgi_output_set_private_data_iface,
    dxgi_output_get_private_data,
    dxgi_output_get_parent,
    dxgi_output_get_desc,
    dxgi_output_get_display_mode_list,
    dxgi_output_find_closest,
    dxgi_output_wait_vblank,
    dxgi_output_take_ownership,
    dxgi_output_release_ownership,
    dxgi_output_get_gamma_caps,
    dxgi_output_set_gamma,
    dxgi_output_get_gamma,
    dxgi_output_set_display_surface,
    dxgi_output_get_display_surface,
    dxgi_output_get_frame_stats,
    dxgi_output_get_display_mode_list1,
    dxgi_output_find_closest1,
    dxgi_output_get_display_surface1,
    dxgi_output_duplicate_output,
    dxgi_output_supports_overlays,
    dxgi_output_check_overlay_support,
    dxgi_output_check_overlay_cs_support,
    dxgi_output_duplicate_output1,
    dxgi_output_get_desc1,
    dxgi_output_check_hw_comp_support,
};

/* ============================================================================
 * IDXGIAdapter4
 * ============================================================================ */

struct Mt4DxgiAdapter {
    const IDXGIAdapter4Vtbl *lpVtbl;
    volatile LONG refcount;
    Mt4DxgiFactory *parent;
    UINT adapter_index;
};

static HRESULT query_adapter_info_fields(
    UINT idx,
    WCHAR *out_desc,
    SIZE_T out_desc_chars,
    UINT *out_vendor,
    UINT *out_device,
    SIZE_T *out_vram,
    LUID *out_luid)
{
    Mt4UnixQueryAdapterInfoArgs args;
    memset(&args, 0, sizeof(args));
    args.adapter_index = idx;
    HRESULT hr = mt4_call_unix(MT4_UNIX_QUERY_ADAPTER_INFO, &args);
    if (FAILED(hr)) {
        return hr;
    }
    if (out_desc && out_desc_chars > 0) {
        int n = MultiByteToWideChar(
            CP_UTF8, 0, (const char *)args.out_name_utf8, -1, out_desc, (int)out_desc_chars);
        if (n <= 0) {
            static const WCHAR fallback[] = L"Apple Metal 4 GPU";
            wcsncpy(out_desc, fallback, out_desc_chars - 1);
            out_desc[out_desc_chars - 1] = 0;
        }
    }
    if (out_vendor) *out_vendor = 0x106Bu;
    if (out_device) *out_device = 0x0001u;
    if (out_vram) *out_vram = (SIZE_T)args.out_vram_bytes;
    if (out_luid) {
        out_luid->LowPart = args.out_luid_low;
        out_luid->HighPart = args.out_luid_high;
    }
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_adapter_qi(IDXGIAdapter4 *iface, REFIID riid, void **ppv) {
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_IDXGIObject) ||
        IsEqualIID(riid, &IID_IDXGIAdapter) ||
        IsEqualIID(riid, &IID_IDXGIAdapter1) ||
        IsEqualIID(riid, &IID_IDXGIAdapter2) ||
        IsEqualIID(riid, &IID_IDXGIAdapter3) ||
        IsEqualIID(riid, &IID_IDXGIAdapter4)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE dxgi_adapter_addref(IDXGIAdapter4 *iface) {
    Mt4DxgiAdapter *self = (Mt4DxgiAdapter *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE dxgi_adapter_release(IDXGIAdapter4 *iface) {
    Mt4DxgiAdapter *self = (Mt4DxgiAdapter *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        if (self->parent) {
            ((IDXGIFactory6 *)self->parent)->lpVtbl->Release((IDXGIFactory6 *)self->parent);
        }
        free(self);
    }
    return rc;
}

static HRESULT STDMETHODCALLTYPE dxgi_adapter_set_private_data(
    IDXGIAdapter4 *iface, REFGUID guid, UINT data_size, const void *data) {
    (void)iface; (void)guid; (void)data_size; (void)data;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_adapter_set_private_data_iface(
    IDXGIAdapter4 *iface, REFGUID guid, const IUnknown *object) {
    (void)iface; (void)guid; (void)object;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_adapter_get_private_data(
    IDXGIAdapter4 *iface, REFGUID guid, UINT *data_size, void *data) {
    (void)iface; (void)guid; (void)data_size; (void)data;
    return DXGI_ERROR_NOT_FOUND;
}
static HRESULT STDMETHODCALLTYPE dxgi_adapter_get_parent(
    IDXGIAdapter4 *iface, REFIID riid, void **parent) {
    Mt4DxgiAdapter *self = (Mt4DxgiAdapter *)iface;
    if (!self->parent) return E_FAIL;
    return ((IDXGIFactory6 *)self->parent)->lpVtbl->QueryInterface(
        (IDXGIFactory6 *)self->parent, riid, parent);
}

static HRESULT STDMETHODCALLTYPE dxgi_adapter_enum_outputs(
    IDXGIAdapter4 *iface, UINT output_idx, IDXGIOutput **output) {
    Mt4DxgiAdapter *self = (Mt4DxgiAdapter *)iface;
    if (!output) return E_INVALIDARG;
    if (output_idx > 0) {
        *output = NULL;
        return DXGI_ERROR_NOT_FOUND;
    }
    Mt4DxgiOutput *out = (Mt4DxgiOutput *)calloc(1, sizeof(Mt4DxgiOutput));
    if (!out) return E_OUTOFMEMORY;
    out->lpVtbl = &g_dxgi_output_vtbl;
    out->refcount = 1;
    out->parent = self;
    iface->lpVtbl->AddRef(iface);
    *output = (IDXGIOutput *)out;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_adapter_get_desc(
    IDXGIAdapter4 *iface, DXGI_ADAPTER_DESC *desc) {
    Mt4DxgiAdapter *self = (Mt4DxgiAdapter *)iface;
    if (!desc) return E_INVALIDARG;
    memset(desc, 0, sizeof(*desc));
    SIZE_T vram = 0;
    HRESULT hr = query_adapter_info_fields(
        self->adapter_index, desc->Description, 128,
        &desc->VendorId, &desc->DeviceId, &vram, &desc->AdapterLuid);
    if (FAILED(hr)) return hr;
    desc->DedicatedVideoMemory = vram;
    desc->SharedSystemMemory = vram;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_adapter_check_iface(
    IDXGIAdapter4 *iface, REFGUID guid, LARGE_INTEGER *umd_version) {
    (void)iface; (void)guid;
    if (umd_version) umd_version->QuadPart = 0x001E000000000001LL;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_adapter_get_desc1(
    IDXGIAdapter4 *iface, DXGI_ADAPTER_DESC1 *desc) {
    Mt4DxgiAdapter *self = (Mt4DxgiAdapter *)iface;
    if (!desc) return E_INVALIDARG;
    memset(desc, 0, sizeof(*desc));
    SIZE_T vram = 0;
    HRESULT hr = query_adapter_info_fields(
        self->adapter_index, desc->Description, 128,
        &desc->VendorId, &desc->DeviceId, &vram, &desc->AdapterLuid);
    if (FAILED(hr)) return hr;
    desc->DedicatedVideoMemory = vram;
    desc->SharedSystemMemory = vram;
    desc->Flags = DXGI_ADAPTER_FLAG_NONE;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_adapter_get_desc2(
    IDXGIAdapter4 *iface, DXGI_ADAPTER_DESC2 *desc) {
    Mt4DxgiAdapter *self = (Mt4DxgiAdapter *)iface;
    if (!desc) return E_INVALIDARG;
    memset(desc, 0, sizeof(*desc));
    SIZE_T vram = 0;
    HRESULT hr = query_adapter_info_fields(
        self->adapter_index, desc->Description, 128,
        &desc->VendorId, &desc->DeviceId, &vram, &desc->AdapterLuid);
    if (FAILED(hr)) return hr;
    desc->DedicatedVideoMemory = vram;
    desc->SharedSystemMemory = vram;
    desc->Flags = DXGI_ADAPTER_FLAG_NONE;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_adapter_reg_hw_cp(
    IDXGIAdapter4 *iface, HANDLE event, DWORD *cookie) {
    (void)iface; (void)event;
    if (cookie) *cookie = 1;
    return S_OK;
}
static void STDMETHODCALLTYPE dxgi_adapter_unreg_hw_cp(IDXGIAdapter4 *iface, DWORD cookie) {
    (void)iface; (void)cookie;
}
static HRESULT STDMETHODCALLTYPE dxgi_adapter_query_vmem(
    IDXGIAdapter4 *iface, UINT node_index, DXGI_MEMORY_SEGMENT_GROUP seg,
    DXGI_QUERY_VIDEO_MEMORY_INFO *info) {
    Mt4DxgiAdapter *self = (Mt4DxgiAdapter *)iface;
    (void)node_index; (void)seg;
    if (!info) return E_INVALIDARG;
    memset(info, 0, sizeof(*info));
    SIZE_T vram = 0;
    if (SUCCEEDED(query_adapter_info_fields(
            self->adapter_index, NULL, 0, NULL, NULL, &vram, NULL))) {
        info->Budget = (UINT64)vram;
        info->AvailableForReservation = (UINT64)vram / 2;
    }
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_adapter_set_vmem_res(
    IDXGIAdapter4 *iface, UINT node_index, DXGI_MEMORY_SEGMENT_GROUP seg, UINT64 res) {
    (void)iface; (void)node_index; (void)seg; (void)res;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_adapter_reg_vmem_budget(
    IDXGIAdapter4 *iface, HANDLE event, DWORD *cookie) {
    (void)iface; (void)event;
    if (cookie) *cookie = 1;
    return S_OK;
}
static void STDMETHODCALLTYPE dxgi_adapter_unreg_vmem_budget(IDXGIAdapter4 *iface, DWORD cookie) {
    (void)iface; (void)cookie;
}
static HRESULT STDMETHODCALLTYPE dxgi_adapter_get_desc3(
    IDXGIAdapter4 *iface, DXGI_ADAPTER_DESC3 *desc) {
    Mt4DxgiAdapter *self = (Mt4DxgiAdapter *)iface;
    if (!desc) return E_INVALIDARG;
    memset(desc, 0, sizeof(*desc));
    SIZE_T vram = 0;
    HRESULT hr = query_adapter_info_fields(
        self->adapter_index, desc->Description, 128,
        &desc->VendorId, &desc->DeviceId, &vram, &desc->AdapterLuid);
    if (FAILED(hr)) return hr;
    desc->DedicatedVideoMemory = vram;
    desc->SharedSystemMemory = vram;
    desc->Flags = DXGI_ADAPTER_FLAG3_NONE;
    return S_OK;
}

static const IDXGIAdapter4Vtbl g_dxgi_adapter_vtbl = {
    dxgi_adapter_qi,
    dxgi_adapter_addref,
    dxgi_adapter_release,
    dxgi_adapter_set_private_data,
    dxgi_adapter_set_private_data_iface,
    dxgi_adapter_get_private_data,
    dxgi_adapter_get_parent,
    dxgi_adapter_enum_outputs,
    dxgi_adapter_get_desc,
    dxgi_adapter_check_iface,
    dxgi_adapter_get_desc1,
    dxgi_adapter_get_desc2,
    dxgi_adapter_reg_hw_cp,
    dxgi_adapter_unreg_hw_cp,
    dxgi_adapter_query_vmem,
    dxgi_adapter_set_vmem_res,
    dxgi_adapter_reg_vmem_budget,
    dxgi_adapter_unreg_vmem_budget,
    dxgi_adapter_get_desc3,
};

static HRESULT create_dxgi_adapter(Mt4DxgiFactory *factory, UINT idx, REFIID riid, void **ppv) {
    if (!ppv) return E_INVALIDARG;
    if (idx > 0) {
        *ppv = NULL;
        return DXGI_ERROR_NOT_FOUND;
    }
    Mt4DxgiAdapter *adp = (Mt4DxgiAdapter *)calloc(1, sizeof(Mt4DxgiAdapter));
    if (!adp) return E_OUTOFMEMORY;
    adp->lpVtbl = &g_dxgi_adapter_vtbl;
    adp->refcount = 1;
    adp->parent = factory;
    adp->adapter_index = idx;
    if (factory) {
        ((IDXGIFactory6 *)factory)->lpVtbl->AddRef((IDXGIFactory6 *)factory);
    }
    HRESULT hr = ((IDXGIAdapter4 *)adp)->lpVtbl->QueryInterface((IDXGIAdapter4 *)adp, riid, ppv);
    ((IDXGIAdapter4 *)adp)->lpVtbl->Release((IDXGIAdapter4 *)adp);
    return hr;
}

/* ============================================================================
 * IDXGISwapChain4
 * ============================================================================ */

struct Mt4DxgiSwapChain {
    const IDXGISwapChain4Vtbl *lpVtbl;
    volatile LONG refcount;
    volatile LONG active_backbuffer_refs;
    uint64_t handle;
    Mt4DxgiFactory *parent_factory;
    IUnknown *queue_unk;
    IMt4Object *mt4_queue;
    HWND hwnd;
    DXGI_SWAP_CHAIN_DESC1 desc1;
    DXGI_SWAP_CHAIN_FULLSCREEN_DESC fs_desc;
    uint64_t buffer_handles[4];
    UINT max_latency;
    HANDLE waitable_obj;
};

typedef struct Mt4ScBackbufferTracker {
    const IUnknownVtbl *lpVtbl;
    volatile LONG refcount;
    Mt4DxgiSwapChain *swapchain;
} Mt4ScBackbufferTracker;

static HRESULT STDMETHODCALLTYPE sc_bb_tracker_qi(IUnknown *iface, REFIID riid, void **ppv) {
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE sc_bb_tracker_addref(IUnknown *iface) {
    Mt4ScBackbufferTracker *self = (Mt4ScBackbufferTracker *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE sc_bb_tracker_release(IUnknown *iface) {
    Mt4ScBackbufferTracker *self = (Mt4ScBackbufferTracker *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        Mt4DxgiSwapChain *sc = self->swapchain;
        if (sc) {
            mt4_ref_dec(&sc->active_backbuffer_refs);
            ((IDXGISwapChain4 *)sc)->lpVtbl->Release((IDXGISwapChain4 *)sc);
        }
        free(self);
    }
    return rc;
}

static const IUnknownVtbl g_sc_bb_tracker_vtbl = {
    sc_bb_tracker_qi,
    sc_bb_tracker_addref,
    sc_bb_tracker_release,
};

static HRESULT STDMETHODCALLTYPE dxgi_sc_qi(IDXGISwapChain4 *iface, REFIID riid, void **ppv) {
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_IDXGIObject) ||
        IsEqualIID(riid, &IID_IDXGIDeviceSubObject) ||
        IsEqualIID(riid, &IID_IDXGISwapChain) ||
        IsEqualIID(riid, &IID_IDXGISwapChain1) ||
        IsEqualIID(riid, &IID_IDXGISwapChain2) ||
        IsEqualIID(riid, &IID_IDXGISwapChain3) ||
        IsEqualIID(riid, &IID_IDXGISwapChain4)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE dxgi_sc_addref(IDXGISwapChain4 *iface) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE dxgi_sc_release(IDXGISwapChain4 *iface) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        if (self->waitable_obj) {
            CloseHandle(self->waitable_obj);
            self->waitable_obj = NULL;
        }
        mt4_destroy_handle(self->handle, MT4_OBJ_SWAP_CHAIN);
        if (self->mt4_queue) {
            self->mt4_queue->lpVtbl->Release(self->mt4_queue);
        }
        if (self->queue_unk) {
            self->queue_unk->lpVtbl->Release(self->queue_unk);
        }
        if (self->parent_factory) {
            ((IDXGIFactory6 *)self->parent_factory)->lpVtbl->Release(
                (IDXGIFactory6 *)self->parent_factory);
        }
        free(self);
    }
    return rc;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_set_private_data(
    IDXGISwapChain4 *iface, REFGUID guid, UINT data_size, const void *data) {
    (void)iface; (void)guid; (void)data_size; (void)data;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_sc_set_private_data_iface(
    IDXGISwapChain4 *iface, REFGUID guid, const IUnknown *object) {
    (void)iface; (void)guid; (void)object;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_sc_get_private_data(
    IDXGISwapChain4 *iface, REFGUID guid, UINT *data_size, void *data) {
    (void)iface; (void)guid; (void)data_size; (void)data;
    return DXGI_ERROR_NOT_FOUND;
}
static HRESULT STDMETHODCALLTYPE dxgi_sc_get_parent(
    IDXGISwapChain4 *iface, REFIID riid, void **parent) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (!self->parent_factory) return E_FAIL;
    return ((IDXGIFactory6 *)self->parent_factory)->lpVtbl->QueryInterface(
        (IDXGIFactory6 *)self->parent_factory, riid, parent);
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_device(
    IDXGISwapChain4 *iface, REFIID riid, void **device) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (!device) return E_POINTER;
    *device = NULL;
    if (!self->queue_unk) return E_FAIL;
    HRESULT hr = self->queue_unk->lpVtbl->QueryInterface(self->queue_unk, riid, device);
    if (hr == E_NOINTERFACE) {
        ID3D12CommandQueue *queue = NULL;
        if (SUCCEEDED(self->queue_unk->lpVtbl->QueryInterface(
                self->queue_unk, &IID_ID3D12CommandQueue, (void **)&queue)) && queue) {
            hr = ID3D12CommandQueue_GetDevice(queue, riid, device);
            ID3D12CommandQueue_Release(queue);
        }
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_present(
    IDXGISwapChain4 *iface, UINT sync_interval, UINT flags) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    Mt4UnixSwapChainPresentArgs args;
    args.swapchain = self->handle;
    args.sync_interval = sync_interval;
    args.flags = flags;
    HRESULT hr = mt4_call_unix(MT4_UNIX_SWAP_CHAIN_PRESENT, &args);
    if (SUCCEEDED(hr) && self->waitable_obj && !(flags & DXGI_PRESENT_TEST)) {
        ReleaseSemaphore(self->waitable_obj, 1, NULL);
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_buffer(
    IDXGISwapChain4 *iface, UINT buffer_idx, REFIID riid, void **surface) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (!surface) return E_INVALIDARG;
    *surface = NULL;
    if (buffer_idx >= self->desc1.BufferCount || buffer_idx >= 4 ||
        self->buffer_handles[buffer_idx] == 0) {
        return DXGI_ERROR_INVALID_CALL;
    }
    D3D12_RESOURCE_DESC rdesc;
    memset(&rdesc, 0, sizeof(rdesc));
    rdesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rdesc.Alignment = 0;
    rdesc.Width = self->desc1.Width;
    rdesc.Height = self->desc1.Height;
    rdesc.DepthOrArraySize = 1;
    rdesc.MipLevels = 1;
    rdesc.Format = self->desc1.Format;
    rdesc.SampleDesc = self->desc1.SampleDesc;
    rdesc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    rdesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;

    Mt4ScBackbufferTracker *tracker =
        (Mt4ScBackbufferTracker *)calloc(1, sizeof(Mt4ScBackbufferTracker));
    if (!tracker) return E_OUTOFMEMORY;
    tracker->lpVtbl = &g_sc_bb_tracker_vtbl;
    tracker->refcount = 1;
    tracker->swapchain = self;
    iface->lpVtbl->AddRef(iface);
    mt4_ref_inc(&self->active_backbuffer_refs);

    HRESULT hr = self->mt4_queue->lpVtbl->WrapResource(
        self->mt4_queue,
        self->buffer_handles[buffer_idx],
        &rdesc,
        (IUnknown *)tracker,
        riid,
        surface);
    ((IUnknown *)tracker)->lpVtbl->Release((IUnknown *)tracker);
    return hr;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_set_fullscreen(
    IDXGISwapChain4 *iface, WINBOOL fullscreen, IDXGIOutput *target) {
    (void)iface; (void)target;
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    self->fs_desc.Windowed = !fullscreen;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_sc_get_fullscreen(
    IDXGISwapChain4 *iface, WINBOOL *fullscreen, IDXGIOutput **target) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (fullscreen) *fullscreen = !self->fs_desc.Windowed;
    if (target) *target = NULL;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_desc(
    IDXGISwapChain4 *iface, DXGI_SWAP_CHAIN_DESC *desc) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (!desc) return E_INVALIDARG;
    memset(desc, 0, sizeof(*desc));
    desc->BufferDesc.Width = self->desc1.Width;
    desc->BufferDesc.Height = self->desc1.Height;
    desc->BufferDesc.RefreshRate = self->fs_desc.RefreshRate;
    desc->BufferDesc.Format = self->desc1.Format;
    desc->BufferDesc.ScanlineOrdering = self->fs_desc.ScanlineOrdering;
    desc->BufferDesc.Scaling = self->fs_desc.Scaling;
    desc->SampleDesc = self->desc1.SampleDesc;
    desc->BufferUsage = self->desc1.BufferUsage;
    desc->BufferCount = self->desc1.BufferCount;
    desc->OutputWindow = self->hwnd;
    desc->Windowed = self->fs_desc.Windowed;
    desc->SwapEffect = self->desc1.SwapEffect;
    desc->Flags = self->desc1.Flags;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_resize_buffers(
    IDXGISwapChain4 *iface, UINT buffer_count, UINT width, UINT height,
    DXGI_FORMAT format, UINT flags) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (InterlockedCompareExchange(&self->active_backbuffer_refs, 0, 0) != 0) {
        return DXGI_ERROR_INVALID_CALL;
    }
    (void)flags;
    UINT new_count = buffer_count ? buffer_count : self->desc1.BufferCount;
    UINT new_w = width;
    UINT new_h = height;
    if ((new_w == 0 || new_h == 0) && self->hwnd) {
        RECT rc;
        if (GetClientRect(self->hwnd, &rc)) {
            if (new_w == 0) new_w = (UINT)(rc.right - rc.left);
            if (new_h == 0) new_h = (UINT)(rc.bottom - rc.top);
        }
    }
    if (new_w == 0) new_w = self->desc1.Width;
    if (new_h == 0) new_h = self->desc1.Height;
    DXGI_FORMAT new_fmt = format != DXGI_FORMAT_UNKNOWN ? format : self->desc1.Format;

    Mt4UnixSwapChainResizeBuffersArgs args;
    memset(&args, 0, sizeof(args));
    args.swapchain = self->handle;
    args.buffer_count = new_count;
    args.width = new_w;
    args.height = new_h;
    args.format = (uint32_t)new_fmt;
    HRESULT hr = mt4_call_unix(MT4_UNIX_SWAP_CHAIN_RESIZE_BUFFERS, &args);
    if (FAILED(hr)) return hr;

    self->desc1.BufferCount = new_count;
    self->desc1.Width = new_w;
    self->desc1.Height = new_h;
    self->desc1.Format = new_fmt;
    self->desc1.Flags = flags;
    for (int i = 0; i < 4; ++i) {
        self->buffer_handles[i] = args.out_buffers[i];
    }
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_resize_target(
    IDXGISwapChain4 *iface, const DXGI_MODE_DESC *target_mode_desc) {
    (void)iface; (void)target_mode_desc;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_containing_output(
    IDXGISwapChain4 *iface, IDXGIOutput **output) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (!output) return E_INVALIDARG;
    *output = NULL;
    if (!self->parent_factory) return DXGI_ERROR_NOT_FOUND;
    IDXGIAdapter1 *adapter = NULL;
    HRESULT hr = ((IDXGIFactory6 *)self->parent_factory)->lpVtbl->EnumAdapters1(
        (IDXGIFactory6 *)self->parent_factory, 0, &adapter);
    if (FAILED(hr) || !adapter) return DXGI_ERROR_NOT_FOUND;
    hr = adapter->lpVtbl->EnumOutputs(adapter, 0, output);
    adapter->lpVtbl->Release(adapter);
    return hr;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_frame_stats(
    IDXGISwapChain4 *iface, DXGI_FRAME_STATISTICS *stats) {
    (void)iface;
    if (!stats) return E_INVALIDARG;
    memset(stats, 0, sizeof(*stats));
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_last_present_count(
    IDXGISwapChain4 *iface, UINT *last_present_count) {
    (void)iface;
    if (!last_present_count) return E_INVALIDARG;
    *last_present_count = 0;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_desc1(
    IDXGISwapChain4 *iface, DXGI_SWAP_CHAIN_DESC1 *pDesc) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (!pDesc) return E_INVALIDARG;
    *pDesc = self->desc1;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_fullscreen_desc(
    IDXGISwapChain4 *iface, DXGI_SWAP_CHAIN_FULLSCREEN_DESC *pDesc) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (!pDesc) return E_INVALIDARG;
    *pDesc = self->fs_desc;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_hwnd(IDXGISwapChain4 *iface, HWND *pHwnd) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (!pHwnd) return E_INVALIDARG;
    *pHwnd = self->hwnd;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_core_window(
    IDXGISwapChain4 *iface, REFIID refiid, void **ppUnk) {
    (void)iface; (void)refiid;
    if (ppUnk) *ppUnk = NULL;
    return E_NOTIMPL;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_present1(
    IDXGISwapChain4 *iface, UINT SyncInterval, UINT PresentFlags,
    const DXGI_PRESENT_PARAMETERS *pPresentParameters) {
    (void)pPresentParameters;
    return dxgi_sc_present(iface, SyncInterval, PresentFlags);
}

static WINBOOL STDMETHODCALLTYPE dxgi_sc_is_temp_mono(IDXGISwapChain4 *iface) {
    (void)iface;
    return FALSE;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_restrict_output(
    IDXGISwapChain4 *iface, IDXGIOutput **ppRestrictToOutput) {
    (void)iface;
    if (ppRestrictToOutput) *ppRestrictToOutput = NULL;
    return E_NOTIMPL;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_set_bg_color(
    IDXGISwapChain4 *iface, const DXGI_RGBA *pColor) {
    (void)iface; (void)pColor;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_bg_color(
    IDXGISwapChain4 *iface, DXGI_RGBA *pColor) {
    (void)iface;
    if (!pColor) return E_INVALIDARG;
    memset(pColor, 0, sizeof(*pColor));
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_set_rotation(
    IDXGISwapChain4 *iface, DXGI_MODE_ROTATION Rotation) {
    (void)iface; (void)Rotation;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_rotation(
    IDXGISwapChain4 *iface, DXGI_MODE_ROTATION *pRotation) {
    (void)iface;
    if (!pRotation) return E_INVALIDARG;
    *pRotation = DXGI_MODE_ROTATION_IDENTITY;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_set_source_size(
    IDXGISwapChain4 *iface, UINT width, UINT height) {
    (void)iface; (void)width; (void)height;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_source_size(
    IDXGISwapChain4 *iface, UINT *width, UINT *height) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (width) *width = self->desc1.Width;
    if (height) *height = self->desc1.Height;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_set_max_latency(
    IDXGISwapChain4 *iface, UINT max_latency) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (max_latency == 0 || max_latency > 16) return E_INVALIDARG;
    if (self->waitable_obj) {
        if (max_latency > self->max_latency) {
            ReleaseSemaphore(self->waitable_obj, (LONG)(max_latency - self->max_latency), NULL);
        } else if (max_latency < self->max_latency) {
            for (UINT i = 0; i < self->max_latency - max_latency; ++i) {
                WaitForSingleObject(self->waitable_obj, 0);
            }
        }
    }
    self->max_latency = max_latency;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_max_latency(
    IDXGISwapChain4 *iface, UINT *max_latency) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (!max_latency) return E_INVALIDARG;
    *max_latency = self->max_latency;
    return S_OK;
}

static HANDLE STDMETHODCALLTYPE dxgi_sc_get_waitable_obj(IDXGISwapChain4 *iface) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    if (!self->waitable_obj) return NULL;
    HANDLE dup = NULL;
    if (!DuplicateHandle(
            GetCurrentProcess(),
            self->waitable_obj,
            GetCurrentProcess(),
            &dup,
            0,
            FALSE,
            DUPLICATE_SAME_ACCESS)) {
        return NULL;
    }
    return dup;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_set_matrix_transform(
    IDXGISwapChain4 *iface, const DXGI_MATRIX_3X2_F *matrix) {
    (void)iface; (void)matrix;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_get_matrix_transform(
    IDXGISwapChain4 *iface, DXGI_MATRIX_3X2_F *matrix) {
    (void)iface;
    if (!matrix) return E_INVALIDARG;
    memset(matrix, 0, sizeof(*matrix));
    matrix->_11 = 1.0f;
    matrix->_22 = 1.0f;
    return S_OK;
}

static UINT STDMETHODCALLTYPE dxgi_sc_get_current_backbuffer_index(IDXGISwapChain4 *iface) {
    Mt4DxgiSwapChain *self = (Mt4DxgiSwapChain *)iface;
    Mt4UnixSwapChainGetCurrentBackBufferIndexArgs args;
    args.swapchain = self->handle;
    args.out_index = 0;
    args._pad = 0;
    if (FAILED(mt4_call_unix(MT4_UNIX_SWAP_CHAIN_GET_CURRENT_BACK_BUFFER_INDEX, &args))) {
        return 0;
    }
    return args.out_index;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_check_color_space(
    IDXGISwapChain4 *iface, DXGI_COLOR_SPACE_TYPE cs, UINT *support) {
    (void)iface; (void)cs;
    if (!support) return E_INVALIDARG;
    *support = DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_set_color_space1(
    IDXGISwapChain4 *iface, DXGI_COLOR_SPACE_TYPE cs) {
    (void)iface; (void)cs;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_resize_buffers1(
    IDXGISwapChain4 *iface, UINT buffer_count, UINT width, UINT height,
    DXGI_FORMAT format, UINT flags, const UINT *node_mask, IUnknown *const *present_queue) {
    (void)node_mask; (void)present_queue;
    return dxgi_sc_resize_buffers(iface, buffer_count, width, height, format, flags);
}

static HRESULT STDMETHODCALLTYPE dxgi_sc_set_hdr_metadata(
    IDXGISwapChain4 *iface, DXGI_HDR_METADATA_TYPE type, UINT size, void *metadata) {
    (void)iface; (void)type; (void)size; (void)metadata;
    return S_OK;
}

static const IDXGISwapChain4Vtbl g_dxgi_swapchain_vtbl = {
    dxgi_sc_qi,
    dxgi_sc_addref,
    dxgi_sc_release,
    dxgi_sc_set_private_data,
    dxgi_sc_set_private_data_iface,
    dxgi_sc_get_private_data,
    dxgi_sc_get_parent,
    dxgi_sc_get_device,
    dxgi_sc_present,
    dxgi_sc_get_buffer,
    dxgi_sc_set_fullscreen,
    dxgi_sc_get_fullscreen,
    dxgi_sc_get_desc,
    dxgi_sc_resize_buffers,
    dxgi_sc_resize_target,
    dxgi_sc_get_containing_output,
    dxgi_sc_get_frame_stats,
    dxgi_sc_get_last_present_count,
    dxgi_sc_get_desc1,
    dxgi_sc_get_fullscreen_desc,
    dxgi_sc_get_hwnd,
    dxgi_sc_get_core_window,
    dxgi_sc_present1,
    dxgi_sc_is_temp_mono,
    dxgi_sc_get_restrict_output,
    dxgi_sc_set_bg_color,
    dxgi_sc_get_bg_color,
    dxgi_sc_set_rotation,
    dxgi_sc_get_rotation,
    dxgi_sc_set_source_size,
    dxgi_sc_get_source_size,
    dxgi_sc_set_max_latency,
    dxgi_sc_get_max_latency,
    dxgi_sc_get_waitable_obj,
    dxgi_sc_set_matrix_transform,
    dxgi_sc_get_matrix_transform,
    dxgi_sc_get_current_backbuffer_index,
    dxgi_sc_check_color_space,
    dxgi_sc_set_color_space1,
    dxgi_sc_resize_buffers1,
    dxgi_sc_set_hdr_metadata,
};

/* ============================================================================
 * IDXGIFactory6
 * ============================================================================ */

struct Mt4DxgiFactory {
    const IDXGIFactory6Vtbl *lpVtbl;
    volatile LONG refcount;
    UINT creation_flags;
    HWND assoc_hwnd;
    UINT assoc_flags;
};

static HRESULT STDMETHODCALLTYPE dxgi_factory_qi(IDXGIFactory6 *iface, REFIID riid, void **ppv) {
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_IDXGIObject) ||
        IsEqualIID(riid, &IID_IDXGIFactory) ||
        IsEqualIID(riid, &IID_IDXGIFactory1) ||
        IsEqualIID(riid, &IID_IDXGIFactory2) ||
        IsEqualIID(riid, &IID_IDXGIFactory3) ||
        IsEqualIID(riid, &IID_IDXGIFactory4) ||
        IsEqualIID(riid, &IID_IDXGIFactory5) ||
        IsEqualIID(riid, &IID_IDXGIFactory6)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE dxgi_factory_addref(IDXGIFactory6 *iface) {
    Mt4DxgiFactory *self = (Mt4DxgiFactory *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE dxgi_factory_release(IDXGIFactory6 *iface) {
    Mt4DxgiFactory *self = (Mt4DxgiFactory *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        free(self);
    }
    return rc;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_set_private_data(
    IDXGIFactory6 *iface, REFGUID guid, UINT data_size, const void *data) {
    (void)iface; (void)guid; (void)data_size; (void)data;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_factory_set_private_data_iface(
    IDXGIFactory6 *iface, REFGUID guid, const IUnknown *object) {
    (void)iface; (void)guid; (void)object;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_factory_get_private_data(
    IDXGIFactory6 *iface, REFGUID guid, UINT *data_size, void *data) {
    (void)iface; (void)guid; (void)data_size; (void)data;
    return DXGI_ERROR_NOT_FOUND;
}
static HRESULT STDMETHODCALLTYPE dxgi_factory_get_parent(
    IDXGIFactory6 *iface, REFIID riid, void **parent) {
    (void)iface; (void)riid;
    if (parent) *parent = NULL;
    return E_NOINTERFACE;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_enum_adapters(
    IDXGIFactory6 *iface, UINT idx, IDXGIAdapter **adapter) {
    return create_dxgi_adapter((Mt4DxgiFactory *)iface, idx, &IID_IDXGIAdapter, (void **)adapter);
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_make_window_assoc(
    IDXGIFactory6 *iface, HWND window, UINT flags) {
    Mt4DxgiFactory *self = (Mt4DxgiFactory *)iface;
    self->assoc_hwnd = window;
    self->assoc_flags = flags;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_get_window_assoc(
    IDXGIFactory6 *iface, HWND *window) {
    Mt4DxgiFactory *self = (Mt4DxgiFactory *)iface;
    if (!window) return E_INVALIDARG;
    *window = self->assoc_hwnd;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_create_swap_chain_for_hwnd(
    IDXGIFactory6 *iface,
    IUnknown *pDevice,
    HWND hWnd,
    const DXGI_SWAP_CHAIN_DESC1 *pDesc,
    const DXGI_SWAP_CHAIN_FULLSCREEN_DESC *pFullscreenDesc,
    IDXGIOutput *pRestrictToOutput,
    IDXGISwapChain1 **ppSwapChain)
{
    Mt4DxgiFactory *self = (Mt4DxgiFactory *)iface;
    (void)pRestrictToOutput;
    if (!pDevice || !pDesc || !ppSwapChain) return E_INVALIDARG;
    *ppSwapChain = NULL;

    IMt4Object *mt4_queue = NULL;
    HRESULT hr = pDevice->lpVtbl->QueryInterface(pDevice, &IID_IMt4Object, (void **)&mt4_queue);
    if (FAILED(hr) || !mt4_queue) {
        return E_INVALIDARG;
    }
    uint64_t queue_handle = 0;
    uint32_t kind = 0;
    hr = mt4_queue->lpVtbl->GetMt4Handle(mt4_queue, &queue_handle, &kind);
    if (FAILED(hr) || kind != MT4_OBJ_COMMAND_QUEUE || queue_handle == 0) {
        mt4_queue->lpVtbl->Release(mt4_queue);
        return E_INVALIDARG;
    }

    UINT w = pDesc->Width;
    UINT h = pDesc->Height;
    if ((w == 0 || h == 0) && hWnd) {
        RECT rc;
        if (GetClientRect(hWnd, &rc)) {
            if (w == 0) w = (UINT)(rc.right - rc.left);
            if (h == 0) h = (UINT)(rc.bottom - rc.top);
        }
    }
    if (w == 0) w = 1;
    if (h == 0) h = 1;

    DXGI_FORMAT fmt = pDesc->Format != DXGI_FORMAT_UNKNOWN
        ? pDesc->Format
        : DXGI_FORMAT_B8G8R8A8_UNORM;

    Mt4UnixCreateSwapChainForHwndArgs args;
    memset(&args, 0, sizeof(args));
    args.queue = queue_handle;
    args.hwnd = (uint64_t)(uintptr_t)hWnd;
    args.width = w;
    args.height = h;
    args.format = (uint32_t)fmt;
    args.buffer_count = pDesc->BufferCount;
    hr = mt4_call_unix(MT4_UNIX_CREATE_SWAP_CHAIN_FOR_HWND, &args);
    if (FAILED(hr)) {
        mt4_queue->lpVtbl->Release(mt4_queue);
        return hr;
    }

    Mt4DxgiSwapChain *sc = (Mt4DxgiSwapChain *)calloc(1, sizeof(Mt4DxgiSwapChain));
    if (!sc) {
        mt4_destroy_handle(args.out_swapchain, MT4_OBJ_SWAP_CHAIN);
        mt4_queue->lpVtbl->Release(mt4_queue);
        return E_OUTOFMEMORY;
    }
    sc->lpVtbl = &g_dxgi_swapchain_vtbl;
    sc->refcount = 1;
    sc->handle = args.out_swapchain;
    sc->parent_factory = self;
    iface->lpVtbl->AddRef(iface);
    sc->queue_unk = pDevice;
    pDevice->lpVtbl->AddRef(pDevice);
    sc->mt4_queue = mt4_queue;
    sc->hwnd = hWnd;
    sc->desc1 = *pDesc;
    sc->desc1.Width = w;
    sc->desc1.Height = h;
    sc->desc1.Format = fmt;
    if (sc->desc1.SampleDesc.Count == 0) sc->desc1.SampleDesc.Count = 1;
    if (pFullscreenDesc) {
        sc->fs_desc = *pFullscreenDesc;
    } else {
        memset(&sc->fs_desc, 0, sizeof(sc->fs_desc));
        sc->fs_desc.Windowed = TRUE;
    }
    for (int i = 0; i < 4; ++i) {
        sc->buffer_handles[i] = args.out_buffers[i];
    }
    sc->max_latency = 1;
    if (pDesc->Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) {
        sc->waitable_obj = CreateSemaphoreW(NULL, 1, 16, NULL);
    }

    *ppSwapChain = (IDXGISwapChain1 *)sc;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_create_swap_chain(
    IDXGIFactory6 *iface, IUnknown *device, DXGI_SWAP_CHAIN_DESC *desc, IDXGISwapChain **sc) {
    if (!desc || !sc) return E_INVALIDARG;
    DXGI_SWAP_CHAIN_DESC1 d1;
    memset(&d1, 0, sizeof(d1));
    d1.Width = desc->BufferDesc.Width;
    d1.Height = desc->BufferDesc.Height;
    d1.Format = desc->BufferDesc.Format;
    d1.SampleDesc = desc->SampleDesc;
    d1.BufferUsage = desc->BufferUsage;
    d1.BufferCount = desc->BufferCount;
    d1.SwapEffect = desc->SwapEffect;
    d1.Flags = desc->Flags;
    DXGI_SWAP_CHAIN_FULLSCREEN_DESC fs;
    memset(&fs, 0, sizeof(fs));
    fs.RefreshRate = desc->BufferDesc.RefreshRate;
    fs.ScanlineOrdering = desc->BufferDesc.ScanlineOrdering;
    fs.Scaling = desc->BufferDesc.Scaling;
    fs.Windowed = desc->Windowed;
    IDXGISwapChain1 *sc1 = NULL;
    HRESULT hr = dxgi_factory_create_swap_chain_for_hwnd(
        iface, device, desc->OutputWindow, &d1, &fs, NULL, &sc1);
    *sc = (IDXGISwapChain *)sc1;
    return hr;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_create_sw_adapter(
    IDXGIFactory6 *iface, HMODULE swrast, IDXGIAdapter **adapter) {
    (void)iface; (void)swrast;
    if (adapter) *adapter = NULL;
    return E_NOTIMPL;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_enum_adapters1(
    IDXGIFactory6 *iface, UINT idx, IDXGIAdapter1 **adapter) {
    return create_dxgi_adapter((Mt4DxgiFactory *)iface, idx, &IID_IDXGIAdapter1, (void **)adapter);
}

static WINBOOL STDMETHODCALLTYPE dxgi_factory_is_current(IDXGIFactory6 *iface) {
    (void)iface;
    return TRUE;
}

static WINBOOL STDMETHODCALLTYPE dxgi_factory_is_stereo_enabled(IDXGIFactory6 *iface) {
    (void)iface;
    return FALSE;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_create_sc_core_win(
    IDXGIFactory6 *iface, IUnknown *pDevice, IUnknown *pWindow,
    const DXGI_SWAP_CHAIN_DESC1 *pDesc, IDXGIOutput *pOutput, IDXGISwapChain1 **ppSC) {
    (void)iface; (void)pDevice; (void)pWindow; (void)pDesc; (void)pOutput;
    if (ppSC) *ppSC = NULL;
    return E_NOTIMPL;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_get_shared_luid(
    IDXGIFactory6 *iface, HANDLE hResource, LUID *pLuid) {
    (void)iface; (void)hResource; (void)pLuid;
    return E_NOTIMPL;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_reg_stereo_win(
    IDXGIFactory6 *iface, HWND wnd, UINT msg, DWORD *cookie) {
    (void)iface; (void)wnd; (void)msg;
    if (cookie) *cookie = 1;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_factory_reg_stereo_evt(
    IDXGIFactory6 *iface, HANDLE evt, DWORD *cookie) {
    (void)iface; (void)evt;
    if (cookie) *cookie = 1;
    return S_OK;
}
static void STDMETHODCALLTYPE dxgi_factory_unreg_stereo(IDXGIFactory6 *iface, DWORD cookie) {
    (void)iface; (void)cookie;
}
static HRESULT STDMETHODCALLTYPE dxgi_factory_reg_occ_win(
    IDXGIFactory6 *iface, HWND wnd, UINT msg, DWORD *cookie) {
    (void)iface; (void)wnd; (void)msg;
    if (cookie) *cookie = 1;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dxgi_factory_reg_occ_evt(
    IDXGIFactory6 *iface, HANDLE evt, DWORD *cookie) {
    (void)iface; (void)evt;
    if (cookie) *cookie = 1;
    return S_OK;
}
static void STDMETHODCALLTYPE dxgi_factory_unreg_occ(IDXGIFactory6 *iface, DWORD cookie) {
    (void)iface; (void)cookie;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_create_sc_comp(
    IDXGIFactory6 *iface, IUnknown *pDevice, const DXGI_SWAP_CHAIN_DESC1 *pDesc,
    IDXGIOutput *pOutput, IDXGISwapChain1 **ppSC) {
    (void)iface; (void)pDevice; (void)pDesc; (void)pOutput;
    if (ppSC) *ppSC = NULL;
    return E_NOTIMPL;
}

static UINT STDMETHODCALLTYPE dxgi_factory_get_creation_flags(IDXGIFactory6 *iface) {
    Mt4DxgiFactory *self = (Mt4DxgiFactory *)iface;
    return self->creation_flags;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_enum_by_luid(
    IDXGIFactory6 *iface, LUID luid, REFIID iid, void **adapter) {
    LUID adapter_luid = {0, 0};
    if (SUCCEEDED(query_adapter_info_fields(0, NULL, 0, NULL, NULL, NULL, &adapter_luid)) &&
        adapter_luid.LowPart == luid.LowPart && adapter_luid.HighPart == luid.HighPart) {
        return create_dxgi_adapter((Mt4DxgiFactory *)iface, 0, iid, adapter);
    }
    if (adapter) *adapter = NULL;
    return DXGI_ERROR_NOT_FOUND;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_enum_warp(
    IDXGIFactory6 *iface, REFIID iid, void **adapter) {
    (void)iface; (void)iid;
    if (adapter) *adapter = NULL;
    return DXGI_ERROR_NOT_FOUND;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_check_feature_support(
    IDXGIFactory6 *iface, DXGI_FEATURE feature, void *data, UINT data_size) {
    (void)iface;
    if (!data || data_size < sizeof(BOOL)) return E_INVALIDARG;
    if (feature == DXGI_FEATURE_PRESENT_ALLOW_TEARING) {
        *(BOOL *)data = TRUE;
        return S_OK;
    }
    return DXGI_ERROR_UNSUPPORTED;
}

static HRESULT STDMETHODCALLTYPE dxgi_factory_enum_by_gpu_pref(
    IDXGIFactory6 *iface, UINT idx, DXGI_GPU_PREFERENCE pref, REFIID iid, void **adapter) {
    (void)pref;
    return create_dxgi_adapter((Mt4DxgiFactory *)iface, idx, iid, adapter);
}

static const IDXGIFactory6Vtbl g_dxgi_factory_vtbl = {
    dxgi_factory_qi,
    dxgi_factory_addref,
    dxgi_factory_release,
    dxgi_factory_set_private_data,
    dxgi_factory_set_private_data_iface,
    dxgi_factory_get_private_data,
    dxgi_factory_get_parent,
    dxgi_factory_enum_adapters,
    dxgi_factory_make_window_assoc,
    dxgi_factory_get_window_assoc,
    dxgi_factory_create_swap_chain,
    dxgi_factory_create_sw_adapter,
    dxgi_factory_enum_adapters1,
    dxgi_factory_is_current,
    dxgi_factory_is_stereo_enabled,
    dxgi_factory_create_swap_chain_for_hwnd,
    dxgi_factory_create_sc_core_win,
    dxgi_factory_get_shared_luid,
    dxgi_factory_reg_stereo_win,
    dxgi_factory_reg_stereo_evt,
    dxgi_factory_unreg_stereo,
    dxgi_factory_reg_occ_win,
    dxgi_factory_reg_occ_evt,
    dxgi_factory_unreg_occ,
    dxgi_factory_create_sc_comp,
    dxgi_factory_get_creation_flags,
    dxgi_factory_enum_by_luid,
    dxgi_factory_enum_warp,
    dxgi_factory_check_feature_support,
    dxgi_factory_enum_by_gpu_pref,
};

/* ============================================================================
 * Exported entrypoints
 * ============================================================================ */

HRESULT WINAPI CreateDXGIFactory2(UINT Flags, REFIID riid, void **ppFactory) {
    if (!ppFactory) return E_INVALIDARG;
    *ppFactory = NULL;

    /* Ensure Metal 4 unixlib initializes cleanly. */
    Mt4UnixInitArgs init_args;
    memset(&init_args, 0, sizeof(init_args));
    init_args.abi_version = MT4_WIRE_ABI_VERSION;
    HRESULT hr = mt4_call_unix(MT4_UNIX_INIT, &init_args);
    if (FAILED(hr) || init_args.out_metal4_supported == 0) {
        return FAILED(hr) ? hr : DXGI_ERROR_UNSUPPORTED;
    }

    Mt4DxgiFactory *fac = (Mt4DxgiFactory *)calloc(1, sizeof(Mt4DxgiFactory));
    if (!fac) return E_OUTOFMEMORY;
    fac->lpVtbl = &g_dxgi_factory_vtbl;
    fac->refcount = 1;
    fac->creation_flags = Flags;

    hr = ((IDXGIFactory6 *)fac)->lpVtbl->QueryInterface((IDXGIFactory6 *)fac, riid, ppFactory);
    ((IDXGIFactory6 *)fac)->lpVtbl->Release((IDXGIFactory6 *)fac);
    return hr;
}

HRESULT WINAPI CreateDXGIFactory1(REFIID riid, void **ppFactory) {
    return CreateDXGIFactory2(0, riid, ppFactory);
}

HRESULT WINAPI CreateDXGIFactory(REFIID riid, void **ppFactory) {
    return CreateDXGIFactory2(0, riid, ppFactory);
}

HRESULT WINAPI DXGID3D10CreateDevice(
    HMODULE d3d10core, IDXGIFactory *factory, IDXGIAdapter *adapter,
    UINT flags, void *unknown0, void **device) {
    (void)d3d10core; (void)factory; (void)adapter; (void)flags; (void)unknown0;
    if (device) *device = NULL;
    return E_NOTIMPL;
}

HRESULT WINAPI DXGID3D10RegisterLayers(const void *layers, UINT layer_count) {
    (void)layers; (void)layer_count;
    return S_OK;
}

HRESULT WINAPI DXGIGetDebugInterface1(UINT flags, REFIID riid, void **debug) {
    (void)flags; (void)riid;
    if (debug) *debug = NULL;
    return DXGI_ERROR_SDK_COMPONENT_MISSING;
}

HRESULT WINAPI DXGIDeclareAdapterRemovalSupport(void) {
    return S_OK;
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved) {
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinst);
    }
    return TRUE;
}
