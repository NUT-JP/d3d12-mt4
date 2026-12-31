#include "../include/com_common.h"

#define MT4_DESCRIPTOR_STRIDE 24u

/* ============================================================================
 * Forward declarations
 * ============================================================================ */

typedef struct Mt4D3D12Device Mt4D3D12Device;
typedef struct Mt4D3D12CommandQueue Mt4D3D12CommandQueue;
typedef struct Mt4D3D12CommandAllocator Mt4D3D12CommandAllocator;
typedef struct Mt4D3D12CommandList Mt4D3D12CommandList;
typedef struct Mt4D3D12Resource Mt4D3D12Resource;
typedef struct Mt4D3D12DescriptorHeap Mt4D3D12DescriptorHeap;
typedef struct Mt4D3D12RootSignature Mt4D3D12RootSignature;
typedef struct Mt4D3D12PipelineState Mt4D3D12PipelineState;
typedef struct Mt4D3D12Fence Mt4D3D12Fence;
typedef struct Mt4D3D12Heap Mt4D3D12Heap;
typedef struct Mt4D3D12CommandSignature Mt4D3D12CommandSignature;
typedef struct Mt4D3D12QueryHeap Mt4D3D12QueryHeap;

typedef struct Mt4ComObjShim {
    const IMt4ObjectVtbl *lpVtbl;
    void *parent;
    uint32_t kind;
} Mt4ComObjShim;

static const GUID MT4_WKPDID_DEBUG_NAME_W = {
    0x4cca5fd8, 0x921f, 0x42c8, { 0x85, 0x66, 0x70, 0xca, 0xf2, 0xa9, 0xb7, 0x41 }
};

typedef struct Mt4PrivEntry {
    GUID guid;
    UINT size;
    BOOL is_iface;
    void *bytes;
    IUnknown *iface;
} Mt4PrivEntry;

typedef struct Mt4PrivateDataStore {
    INIT_ONCE init_once;
    CRITICAL_SECTION cs;
    BOOL cs_init;
    Mt4PrivEntry *entries;
    size_t count;
    size_t cap;
} Mt4PrivateDataStore;

static BOOL CALLBACK mt4_priv_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)ctx;
    Mt4PrivateDataStore *s = (Mt4PrivateDataStore *)param;
    InitializeCriticalSection(&s->cs);
    s->cs_init = TRUE;
    return TRUE;
}

static inline void mt4_priv_ensure(Mt4PrivateDataStore *s) {
    InitOnceExecuteOnce(&s->init_once, mt4_priv_init_cb, s, NULL);
}

static void mt4_priv_destroy(Mt4PrivateDataStore *s) {
    if (!s || !s->cs_init) return;
    EnterCriticalSection(&s->cs);
    Mt4PrivEntry *entries = s->entries;
    size_t count = s->count;
    s->entries = NULL;
    s->count = 0;
    s->cap = 0;
    LeaveCriticalSection(&s->cs);
    for (size_t i = 0; i < count; ++i) {
        if (entries[i].is_iface && entries[i].iface) {
            entries[i].iface->lpVtbl->Release(entries[i].iface);
        }
        free(entries[i].bytes);
    }
    free(entries);
    DeleteCriticalSection(&s->cs);
    s->cs_init = FALSE;
}

static HRESULT mt4_priv_get(Mt4PrivateDataStore *s, REFGUID guid, UINT *sz, void *data) {
    if (!guid || !sz) return E_INVALIDARG;
    mt4_priv_ensure(s);
    EnterCriticalSection(&s->cs);
    for (size_t i = 0; i < s->count; ++i) {
        Mt4PrivEntry *e = &s->entries[i];
        if (IsEqualGUID(&e->guid, guid)) {
            if (!data) {
                *sz = e->size;
                LeaveCriticalSection(&s->cs);
                return S_OK;
            }
            if (*sz < e->size) {
                *sz = e->size;
                LeaveCriticalSection(&s->cs);
                return DXGI_ERROR_MORE_DATA;
            }
            if (e->is_iface) {
                IUnknown *u = e->iface;
                if (u) u->lpVtbl->AddRef(u);
                memcpy(data, &u, sizeof(u));
                *sz = (UINT)sizeof(u);
            } else {
                if (e->size > 0 && e->bytes) memcpy(data, e->bytes, e->size);
                *sz = e->size;
            }
            LeaveCriticalSection(&s->cs);
            return S_OK;
        }
    }
    *sz = 0;
    LeaveCriticalSection(&s->cs);
    return DXGI_ERROR_NOT_FOUND;
}

static HRESULT mt4_priv_set(Mt4PrivateDataStore *s, REFGUID guid, UINT sz, const void *data) {
    if (!guid) return E_INVALIDARG;
    mt4_priv_ensure(s);
    void *copy = NULL;
    if (data && sz > 0) {
        copy = malloc(sz);
        if (!copy) return E_OUTOFMEMORY;
        memcpy(copy, data, sz);
    }
    IUnknown *old_iface = NULL;
    EnterCriticalSection(&s->cs);
    for (size_t i = 0; i < s->count; ++i) {
        Mt4PrivEntry *e = &s->entries[i];
        if (IsEqualGUID(&e->guid, guid)) {
            if (e->is_iface) old_iface = e->iface;
            free(e->bytes);
            if (!data) {
                s->entries[i] = s->entries[s->count - 1];
                s->count -= 1;
            } else {
                e->size = sz;
                e->is_iface = FALSE;
                e->bytes = copy;
                e->iface = NULL;
                copy = NULL;
            }
            LeaveCriticalSection(&s->cs);
            free(copy);
            if (old_iface) old_iface->lpVtbl->Release(old_iface);
            return S_OK;
        }
    }
    if (!data) {
        LeaveCriticalSection(&s->cs);
        free(copy);
        return S_FALSE;
    }
    if (s->count == s->cap) {
        size_t ncap = s->cap ? s->cap * 2 : 8;
        Mt4PrivEntry *n = (Mt4PrivEntry *)realloc(s->entries, ncap * sizeof(Mt4PrivEntry));
        if (!n) {
            LeaveCriticalSection(&s->cs);
            free(copy);
            return E_OUTOFMEMORY;
        }
        s->entries = n;
        s->cap = ncap;
    }
    Mt4PrivEntry *e = &s->entries[s->count++];
    e->guid = *guid;
    e->size = sz;
    e->is_iface = FALSE;
    e->bytes = copy;
    e->iface = NULL;
    LeaveCriticalSection(&s->cs);
    return S_OK;
}

static HRESULT mt4_priv_set_iface(Mt4PrivateDataStore *s, REFGUID guid, const IUnknown *data) {
    if (!guid) return E_INVALIDARG;
    mt4_priv_ensure(s);
    IUnknown *new_u = (IUnknown *)data;
    if (new_u) new_u->lpVtbl->AddRef(new_u);
    IUnknown *old_iface = NULL;
    EnterCriticalSection(&s->cs);
    for (size_t i = 0; i < s->count; ++i) {
        Mt4PrivEntry *e = &s->entries[i];
        if (IsEqualGUID(&e->guid, guid)) {
            if (e->is_iface) old_iface = e->iface;
            free(e->bytes);
            e->size = (UINT)sizeof(IUnknown *);
            e->is_iface = TRUE;
            e->bytes = NULL;
            e->iface = new_u;
            LeaveCriticalSection(&s->cs);
            if (old_iface) old_iface->lpVtbl->Release(old_iface);
            return S_OK;
        }
    }
    if (s->count == s->cap) {
        size_t ncap = s->cap ? s->cap * 2 : 8;
        Mt4PrivEntry *n = (Mt4PrivEntry *)realloc(s->entries, ncap * sizeof(Mt4PrivEntry));
        if (!n) {
            LeaveCriticalSection(&s->cs);
            if (new_u) new_u->lpVtbl->Release(new_u);
            return E_OUTOFMEMORY;
        }
        s->entries = n;
        s->cap = ncap;
    }
    Mt4PrivEntry *e = &s->entries[s->count++];
    e->guid = *guid;
    e->size = (UINT)sizeof(IUnknown *);
    e->is_iface = TRUE;
    e->bytes = NULL;
    e->iface = new_u;
    LeaveCriticalSection(&s->cs);
    return S_OK;
}

static HRESULT mt4_priv_set_name(Mt4PrivateDataStore *s, const WCHAR *name) {
    if (!name) return E_INVALIDARG;
    size_t len = wcslen(name);
    if (len == 0) {
        HRESULT hr = mt4_priv_set(s, &MT4_WKPDID_DEBUG_NAME_W, 0, NULL);
        return hr == S_FALSE ? S_OK : hr;
    }
    return mt4_priv_set(s, &MT4_WKPDID_DEBUG_NAME_W, (UINT)((len + 1) * sizeof(WCHAR)), name);
}

#define MT4_IMPL_PRIV_METHODS(prefix, IfaceT, StructT) \
static HRESULT STDMETHODCALLTYPE prefix##_get_priv( \
    IfaceT *iface, REFGUID guid, UINT *sz, void *data) { \
    return mt4_priv_get(&((StructT *)iface)->priv, guid, sz, data); \
} \
static HRESULT STDMETHODCALLTYPE prefix##_set_priv( \
    IfaceT *iface, REFGUID guid, UINT sz, const void *data) { \
    return mt4_priv_set(&((StructT *)iface)->priv, guid, sz, data); \
} \
static HRESULT STDMETHODCALLTYPE prefix##_set_priv_iface( \
    IfaceT *iface, REFGUID guid, const IUnknown *data) { \
    return mt4_priv_set_iface(&((StructT *)iface)->priv, guid, data); \
} \
static HRESULT STDMETHODCALLTYPE prefix##_set_name(IfaceT *iface, const WCHAR *name) { \
    return mt4_priv_set_name(&((StructT *)iface)->priv, name); \
}

struct Mt4D3D12Device {
    const ID3D12Device10Vtbl *lpVtbl;
    volatile LONG refcount;
    uint64_t handle;
    volatile LONG removed_reason;
    Mt4PrivateDataStore priv;
};

struct Mt4D3D12Heap {
    const ID3D12Heap1Vtbl *lpVtbl;
    Mt4ComObjShim mt4;
    volatile LONG refcount;
    uint64_t handle;
    Mt4D3D12Device *device;
    D3D12_HEAP_DESC desc;
    Mt4PrivateDataStore priv;
};

struct Mt4D3D12CommandSignature {
    const ID3D12CommandSignatureVtbl *lpVtbl;
    Mt4ComObjShim mt4;
    volatile LONG refcount;
    uint64_t handle;
    Mt4D3D12Device *device;
    Mt4PrivateDataStore priv;
};

struct Mt4D3D12QueryHeap {
    const ID3D12QueryHeapVtbl *lpVtbl;
    Mt4ComObjShim mt4;
    volatile LONG refcount;
    uint64_t handle;
    Mt4D3D12Device *device;
    Mt4PrivateDataStore priv;
};

static uint64_t extract_mt4_handle(IUnknown *unk, uint32_t expected_kind) {
    if (!unk) return 0;
    IMt4Object *mt4 = NULL;
    if (FAILED(unk->lpVtbl->QueryInterface(unk, &IID_IMt4Object, (void **)&mt4)) || !mt4) {
        return 0;
    }
    uint64_t h = 0;
    uint32_t k = 0;
    HRESULT hr = mt4->lpVtbl->GetMt4Handle(mt4, &h, &k);
    mt4->lpVtbl->Release(mt4);
    if (FAILED(hr) || (expected_kind != 0 && k != expected_kind)) {
        return 0;
    }
    return h;
}

static HRESULT create_resource_wrapper(
    Mt4D3D12Device *device,
    uint64_t handle,
    const D3D12_RESOURCE_DESC *desc,
    D3D12_HEAP_TYPE heap_type,
    D3D12_HEAP_FLAGS heap_flags,
    uint64_t gpu_va,
    uint64_t cpu_ptr,
    BOOL owns_handle,
    IUnknown *owner_keepalive,
    REFIID riid,
    void **ppv);

/* ============================================================================
 * ID3DBlob (ID3D10Blob)
 * ============================================================================ */

typedef struct Mt4D3DBlob {
    const ID3D10BlobVtbl *lpVtbl;
    volatile LONG refcount;
    uint8_t *data;
    SIZE_T size;
} Mt4D3DBlob;

static HRESULT STDMETHODCALLTYPE blob_qi(ID3D10Blob *iface, REFIID riid, void **ppv) {
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) || IsEqualIID(riid, &IID_ID3D10Blob)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE blob_addref(ID3D10Blob *iface) {
    Mt4D3DBlob *self = (Mt4D3DBlob *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE blob_release(ID3D10Blob *iface) {
    Mt4D3DBlob *self = (Mt4D3DBlob *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        free(self->data);
        free(self);
    }
    return rc;
}

static void *STDMETHODCALLTYPE blob_get_ptr(ID3D10Blob *iface) {
    Mt4D3DBlob *self = (Mt4D3DBlob *)iface;
    return self->data;
}

static SIZE_T STDMETHODCALLTYPE blob_get_size(ID3D10Blob *iface) {
    Mt4D3DBlob *self = (Mt4D3DBlob *)iface;
    return self->size;
}

static const ID3D10BlobVtbl g_blob_vtbl = {
    blob_qi,
    blob_addref,
    blob_release,
    blob_get_ptr,
    blob_get_size,
};

static HRESULT create_blob_from_bytes(const void *bytes, SIZE_T size, ID3DBlob **ppBlob) {
    if (!ppBlob) return E_INVALIDARG;
    *ppBlob = NULL;
    Mt4D3DBlob *b = (Mt4D3DBlob *)calloc(1, sizeof(Mt4D3DBlob));
    if (!b) return E_OUTOFMEMORY;
    b->lpVtbl = &g_blob_vtbl;
    b->refcount = 1;
    b->size = size;
    if (size > 0) {
        b->data = (uint8_t *)malloc(size);
        if (!b->data) {
            free(b);
            return E_OUTOFMEMORY;
        }
        memcpy(b->data, bytes, size);
    }
    *ppBlob = (ID3DBlob *)b;
    return S_OK;
}

/* ============================================================================
 * ID3D12RootSignature
 * ============================================================================ */

struct Mt4D3D12RootSignature {
    const ID3D12RootSignatureVtbl *lpVtbl;
    Mt4ComObjShim mt4;
    volatile LONG refcount;
    uint64_t handle;
    Mt4D3D12Device *device;
    Mt4PrivateDataStore priv;
};

static HRESULT STDMETHODCALLTYPE rs_qi(ID3D12RootSignature *iface, REFIID riid, void **ppv) {
    Mt4D3D12RootSignature *self = (Mt4D3D12RootSignature *)iface;
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Object) ||
        IsEqualIID(riid, &IID_ID3D12DeviceChild) ||
        IsEqualIID(riid, &IID_ID3D12RootSignature)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IMt4Object)) {
        *ppv = &self->mt4;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE rs_addref(ID3D12RootSignature *iface) {
    Mt4D3D12RootSignature *self = (Mt4D3D12RootSignature *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE rs_release(ID3D12RootSignature *iface) {
    Mt4D3D12RootSignature *self = (Mt4D3D12RootSignature *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        mt4_priv_destroy(&self->priv);
        mt4_destroy_handle(self->handle, MT4_OBJ_ROOT_SIGNATURE);
        if (self->device) ((ID3D12Device *)self->device)->lpVtbl->Release((ID3D12Device *)self->device);
        free(self);
    }
    return rc;
}

MT4_IMPL_PRIV_METHODS(rs, ID3D12RootSignature, Mt4D3D12RootSignature)
static HRESULT STDMETHODCALLTYPE rs_get_device(
    ID3D12RootSignature *iface, REFIID riid, void **device) {
    Mt4D3D12RootSignature *self = (Mt4D3D12RootSignature *)iface;
    if (!self->device) return E_FAIL;
    return ((ID3D12Device *)self->device)->lpVtbl->QueryInterface(
        (ID3D12Device *)self->device, riid, device);
}

static const ID3D12RootSignatureVtbl g_rs_vtbl = {
    rs_qi, rs_addref, rs_release,
    rs_get_priv, rs_set_priv, rs_set_priv_iface, rs_set_name,
    rs_get_device,
};

/* ============================================================================
 * ID3D12PipelineState
 * ============================================================================ */

struct Mt4D3D12PipelineState {
    const ID3D12PipelineStateVtbl *lpVtbl;
    Mt4ComObjShim mt4;
    volatile LONG refcount;
    uint64_t handle;
    Mt4D3D12Device *device;
    Mt4PrivateDataStore priv;
};

static HRESULT STDMETHODCALLTYPE pso_qi(ID3D12PipelineState *iface, REFIID riid, void **ppv) {
    Mt4D3D12PipelineState *self = (Mt4D3D12PipelineState *)iface;
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Object) ||
        IsEqualIID(riid, &IID_ID3D12DeviceChild) ||
        IsEqualIID(riid, &IID_ID3D12Pageable) ||
        IsEqualIID(riid, &IID_ID3D12PipelineState)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IMt4Object)) {
        *ppv = &self->mt4;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE pso_addref(ID3D12PipelineState *iface) {
    Mt4D3D12PipelineState *self = (Mt4D3D12PipelineState *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE pso_release(ID3D12PipelineState *iface) {
    Mt4D3D12PipelineState *self = (Mt4D3D12PipelineState *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        mt4_priv_destroy(&self->priv);
        mt4_destroy_handle(self->handle, MT4_OBJ_PIPELINE_STATE);
        if (self->device) ((ID3D12Device *)self->device)->lpVtbl->Release((ID3D12Device *)self->device);
        free(self);
    }
    return rc;
}

MT4_IMPL_PRIV_METHODS(pso, ID3D12PipelineState, Mt4D3D12PipelineState)
static HRESULT STDMETHODCALLTYPE pso_get_device(
    ID3D12PipelineState *iface, REFIID riid, void **device) {
    Mt4D3D12PipelineState *self = (Mt4D3D12PipelineState *)iface;
    if (!self->device) return E_FAIL;
    return ((ID3D12Device *)self->device)->lpVtbl->QueryInterface(
        (ID3D12Device *)self->device, riid, device);
}
static HRESULT STDMETHODCALLTYPE pso_get_cached_blob(
    ID3D12PipelineState *iface, ID3DBlob **ppBlob) {
    (void)iface;
    if (ppBlob) *ppBlob = NULL;
    return E_NOTIMPL;
}

static const ID3D12PipelineStateVtbl g_pso_vtbl = {
    pso_qi, pso_addref, pso_release,
    pso_get_priv, pso_set_priv, pso_set_priv_iface, pso_set_name,
    pso_get_device,
    pso_get_cached_blob,
};

/* ============================================================================
 * ID3D12DescriptorHeap
 * ============================================================================ */

struct Mt4D3D12DescriptorHeap {
    const ID3D12DescriptorHeapVtbl *lpVtbl;
    Mt4ComObjShim mt4;
    volatile LONG refcount;
    uint64_t handle;
    Mt4D3D12Device *device;
    D3D12_DESCRIPTOR_HEAP_DESC desc;
    uint64_t cpu_start;
    uint64_t gpu_start;
    uint32_t stride;
    Mt4PrivateDataStore priv;
};

static HRESULT STDMETHODCALLTYPE dheap_qi(ID3D12DescriptorHeap *iface, REFIID riid, void **ppv) {
    Mt4D3D12DescriptorHeap *self = (Mt4D3D12DescriptorHeap *)iface;
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Object) ||
        IsEqualIID(riid, &IID_ID3D12DeviceChild) ||
        IsEqualIID(riid, &IID_ID3D12Pageable) ||
        IsEqualIID(riid, &IID_ID3D12DescriptorHeap)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IMt4Object)) {
        *ppv = &self->mt4;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE dheap_addref(ID3D12DescriptorHeap *iface) {
    Mt4D3D12DescriptorHeap *self = (Mt4D3D12DescriptorHeap *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE dheap_release(ID3D12DescriptorHeap *iface) {
    Mt4D3D12DescriptorHeap *self = (Mt4D3D12DescriptorHeap *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        mt4_priv_destroy(&self->priv);
        mt4_destroy_handle(self->handle, MT4_OBJ_DESCRIPTOR_HEAP);
        if (self->device) ((ID3D12Device *)self->device)->lpVtbl->Release((ID3D12Device *)self->device);
        free(self);
    }
    return rc;
}

MT4_IMPL_PRIV_METHODS(dheap, ID3D12DescriptorHeap, Mt4D3D12DescriptorHeap)
static HRESULT STDMETHODCALLTYPE dheap_get_device(
    ID3D12DescriptorHeap *iface, REFIID riid, void **device) {
    Mt4D3D12DescriptorHeap *self = (Mt4D3D12DescriptorHeap *)iface;
    if (!self->device) return E_FAIL;
    return ((ID3D12Device *)self->device)->lpVtbl->QueryInterface(
        (ID3D12Device *)self->device, riid, device);
}
static D3D12_DESCRIPTOR_HEAP_DESC *STDMETHODCALLTYPE dheap_get_desc(
    ID3D12DescriptorHeap *iface, D3D12_DESCRIPTOR_HEAP_DESC *__ret) {
    Mt4D3D12DescriptorHeap *self = (Mt4D3D12DescriptorHeap *)iface;
    *__ret = self->desc;
    return __ret;
}
static D3D12_CPU_DESCRIPTOR_HANDLE *STDMETHODCALLTYPE dheap_get_cpu_start(
    ID3D12DescriptorHeap *iface, D3D12_CPU_DESCRIPTOR_HANDLE *__ret) {
    Mt4D3D12DescriptorHeap *self = (Mt4D3D12DescriptorHeap *)iface;
    __ret->ptr = (SIZE_T)self->cpu_start;
    return __ret;
}
static D3D12_GPU_DESCRIPTOR_HANDLE *STDMETHODCALLTYPE dheap_get_gpu_start(
    ID3D12DescriptorHeap *iface, D3D12_GPU_DESCRIPTOR_HANDLE *__ret) {
    Mt4D3D12DescriptorHeap *self = (Mt4D3D12DescriptorHeap *)iface;
    __ret->ptr = (UINT64)self->gpu_start;
    return __ret;
}

static const ID3D12DescriptorHeapVtbl g_dheap_vtbl = {
    dheap_qi, dheap_addref, dheap_release,
    dheap_get_priv, dheap_set_priv, dheap_set_priv_iface, dheap_set_name,
    dheap_get_device,
    dheap_get_desc,
    dheap_get_cpu_start,
    dheap_get_gpu_start,
};

/* ============================================================================
 * ID3D12Resource
 * ============================================================================ */

struct Mt4D3D12Resource {
    const ID3D12ResourceVtbl *lpVtbl;
    Mt4ComObjShim mt4;
    volatile LONG refcount;
    uint64_t handle;
    Mt4D3D12Device *device;
    D3D12_RESOURCE_DESC desc;
    D3D12_HEAP_TYPE heap_type;
    D3D12_HEAP_FLAGS heap_flags;
    uint64_t gpu_va;
    uint64_t cpu_ptr;
    BOOL owns_handle;
    IUnknown *owner_keepalive;
    Mt4PrivateDataStore priv;
};

static HRESULT STDMETHODCALLTYPE res_qi(ID3D12Resource *iface, REFIID riid, void **ppv) {
    Mt4D3D12Resource *self = (Mt4D3D12Resource *)iface;
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Object) ||
        IsEqualIID(riid, &IID_ID3D12DeviceChild) ||
        IsEqualIID(riid, &IID_ID3D12Pageable) ||
        IsEqualIID(riid, &IID_ID3D12Resource)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IMt4Object)) {
        *ppv = &self->mt4;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE res_addref(ID3D12Resource *iface) {
    Mt4D3D12Resource *self = (Mt4D3D12Resource *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE res_release(ID3D12Resource *iface) {
    Mt4D3D12Resource *self = (Mt4D3D12Resource *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        mt4_priv_destroy(&self->priv);
        if (self->owns_handle) {
            mt4_destroy_handle(self->handle, MT4_OBJ_RESOURCE);
        }
        if (self->owner_keepalive) {
            self->owner_keepalive->lpVtbl->Release(self->owner_keepalive);
        }
        if (self->device) ((ID3D12Device *)self->device)->lpVtbl->Release((ID3D12Device *)self->device);
        free(self);
    }
    return rc;
}

MT4_IMPL_PRIV_METHODS(res, ID3D12Resource, Mt4D3D12Resource)
static HRESULT STDMETHODCALLTYPE res_get_device(
    ID3D12Resource *iface, REFIID riid, void **device) {
    Mt4D3D12Resource *self = (Mt4D3D12Resource *)iface;
    if (!self->device) return E_FAIL;
    return ((ID3D12Device *)self->device)->lpVtbl->QueryInterface(
        (ID3D12Device *)self->device, riid, device);
}

static HRESULT STDMETHODCALLTYPE res_map(
    ID3D12Resource *iface, UINT subresource, const D3D12_RANGE *read_range, void **data) {
    Mt4D3D12Resource *self = (Mt4D3D12Resource *)iface;
    (void)read_range;
    if (self->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && subresource != 0) {
        return E_INVALIDARG;
    }
    if (self->heap_type == D3D12_HEAP_TYPE_DEFAULT) {
        return E_INVALIDARG;
    }
    if (self->desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER &&
        self->desc.Layout == D3D12_TEXTURE_LAYOUT_UNKNOWN) {
        return E_INVALIDARG;
    }
    if (self->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && self->cpu_ptr != 0) {
        if (data) *data = (void *)(uintptr_t)self->cpu_ptr;
        return S_OK;
    }
    Mt4UnixMapResourceArgs args;
    args.resource = self->handle;
    args.subresource = subresource;
    args._pad = 0;
    args.out_cpu_ptr = 0;
    HRESULT hr = mt4_call_unix(MT4_UNIX_MAP_RESOURCE, &args);
    if (FAILED(hr)) {
        return hr;
    }
    self->cpu_ptr = args.out_cpu_ptr;
    if (data) *data = (void *)(uintptr_t)args.out_cpu_ptr;
    return S_OK;
}

static void STDMETHODCALLTYPE res_unmap(
    ID3D12Resource *iface, UINT subresource, const D3D12_RANGE *written_range) {
    (void)iface; (void)subresource; (void)written_range;
}

static D3D12_RESOURCE_DESC *STDMETHODCALLTYPE res_get_desc(
    ID3D12Resource *iface, D3D12_RESOURCE_DESC *__ret) {
    Mt4D3D12Resource *self = (Mt4D3D12Resource *)iface;
    *__ret = self->desc;
    return __ret;
}

static D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE res_get_gpu_va(ID3D12Resource *iface) {
    Mt4D3D12Resource *self = (Mt4D3D12Resource *)iface;
    return (D3D12_GPU_VIRTUAL_ADDRESS)self->gpu_va;
}

static HRESULT STDMETHODCALLTYPE res_write_subresource(
    ID3D12Resource *iface, UINT dst_sub, const D3D12_BOX *dst_box,
    const void *src, UINT row_pitch, UINT depth_pitch) {
    (void)iface; (void)dst_sub; (void)dst_box; (void)src; (void)row_pitch; (void)depth_pitch;
    return E_NOTIMPL;
}

static HRESULT STDMETHODCALLTYPE res_read_subresource(
    ID3D12Resource *iface, void *dst, UINT row_pitch, UINT depth_pitch,
    UINT src_sub, const D3D12_BOX *src_box) {
    (void)iface; (void)dst; (void)row_pitch; (void)depth_pitch; (void)src_sub; (void)src_box;
    return E_NOTIMPL;
}

static HRESULT STDMETHODCALLTYPE res_get_heap_props(
    ID3D12Resource *iface, D3D12_HEAP_PROPERTIES *props, D3D12_HEAP_FLAGS *flags) {
    Mt4D3D12Resource *self = (Mt4D3D12Resource *)iface;
    if (props) {
        memset(props, 0, sizeof(*props));
        props->Type = self->heap_type;
        props->CreationNodeMask = 1;
        props->VisibleNodeMask = 1;
    }
    if (flags) *flags = self->heap_flags;
    return S_OK;
}

static const ID3D12ResourceVtbl g_res_vtbl = {
    res_qi, res_addref, res_release,
    res_get_priv, res_set_priv, res_set_priv_iface, res_set_name,
    res_get_device,
    res_map,
    res_unmap,
    res_get_desc,
    res_get_gpu_va,
    res_write_subresource,
    res_read_subresource,
    res_get_heap_props,
};

/* ============================================================================
 * ID3D12Fence1
 * ============================================================================ */

struct Mt4D3D12Fence {
    const ID3D12Fence1Vtbl *lpVtbl;
    Mt4ComObjShim mt4;
    volatile LONG refcount;
    uint64_t handle;
    Mt4D3D12Device *device;
    D3D12_FENCE_FLAGS flags;
    Mt4PrivateDataStore priv;
};

typedef struct Mt4FenceWaitEntry {
    uint64_t seq;
    UINT count;
    BOOL wait_any;
    uint64_t inline_handles[4];
    UINT64 inline_values[4];
    uint64_t *handles;
    UINT64 *values;
    HANDLE hEvent;
    BOOL owns_event;
} Mt4FenceWaitEntry;

typedef struct Mt4FenceWaitQueue {
    INIT_ONCE init_once;
    CRITICAL_SECTION cs;
    CONDITION_VARIABLE cv;
    Mt4FenceWaitEntry *items;
    uint64_t next_seq;
    size_t head;
    size_t count;
    size_t cap;
    HANDLE thread;
    BOOL stop;
    BOOL init_ok;
} Mt4FenceWaitQueue;

static Mt4FenceWaitQueue g_fence_wait_q = {
    .init_once = INIT_ONCE_STATIC_INIT,
};

static UINT64 STDMETHODCALLTYPE fence_get_completed(ID3D12Fence1 *iface);

static inline uint64_t *wait_entry_handles(Mt4FenceWaitEntry *e) {
    return e->handles ? e->handles : e->inline_handles;
}
static inline UINT64 *wait_entry_values(Mt4FenceWaitEntry *e) {
    return e->values ? e->values : e->inline_values;
}

static BOOL wait_entry_is_satisfied(Mt4FenceWaitEntry *e) {
    uint64_t *handles = wait_entry_handles(e);
    UINT64 *values = wait_entry_values(e);
    if (e->wait_any) {
        for (UINT k = 0; k < e->count; ++k) {
            Mt4UnixFenceGetCompletedValueArgs gargs;
            gargs.fence = handles[k];
            gargs.out_value = 0;
            HRESULT ghr = mt4_call_unix(MT4_UNIX_FENCE_GET_COMPLETED_VALUE, &gargs);
            if (FAILED(ghr) || gargs.out_value >= values[k]) {
                return TRUE;
            }
        }
        return FALSE;
    }
    for (UINT k = 0; k < e->count; ++k) {
        Mt4UnixFenceGetCompletedValueArgs gargs;
        gargs.fence = handles[k];
        gargs.out_value = 0;
        HRESULT ghr = mt4_call_unix(MT4_UNIX_FENCE_GET_COMPLETED_VALUE, &gargs);
        if (SUCCEEDED(ghr) && gargs.out_value < values[k]) {
            return FALSE;
        }
    }
    return TRUE;
}

static void wait_entry_free(Mt4FenceWaitEntry *e) {
    free(e->handles);
    free(e->values);
    e->handles = NULL;
    e->values = NULL;
}

static void wait_entry_signal_and_close(Mt4FenceWaitEntry *e) {
    if (e->hEvent) {
        SetEvent(e->hEvent);
        if (e->owns_event) {
            CloseHandle(e->hEvent);
        }
        e->hEvent = NULL;
    }
}

static HANDLE dup_event_handle(HANDLE ev, BOOL *out_owns) {
    *out_owns = FALSE;
    if (!ev) return NULL;
    HANDLE dup = NULL;
    if (DuplicateHandle(
            GetCurrentProcess(), ev, GetCurrentProcess(), &dup,
            0, FALSE, DUPLICATE_SAME_ACCESS) && dup) {
        *out_owns = TRUE;
        return dup;
    }
    return ev;
}

static void sort_wait_entries_by_seq(Mt4FenceWaitEntry *arr, size_t n) {
    for (size_t i = 1; i < n; ++i) {
        Mt4FenceWaitEntry key = arr[i];
        size_t j = i;
        while (j > 0 && arr[j - 1].seq > key.seq) {
            arr[j] = arr[j - 1];
            --j;
        }
        arr[j] = key;
    }
}

static size_t fence_drain_and_signal_locked(
    BOOL two_pass,
    Mt4FenceWaitEntry stack_buf[64],
    Mt4FenceWaitEntry **out_entries)
{
    size_t cap = g_fence_wait_q.count;
    if (cap == 0) {
        *out_entries = stack_buf;
        return 0;
    }
    Mt4FenceWaitEntry *buf = stack_buf;
    if (cap > 64) {
        buf = (Mt4FenceWaitEntry *)malloc(cap * sizeof(Mt4FenceWaitEntry));
        if (!buf) {
            buf = stack_buf;
            cap = 64;
        }
    }
    size_t sat_count = 0;
    int passes = two_pass ? 2 : 1;
    for (int pass = 0; pass < passes; ++pass) {
        size_t before = sat_count;
        size_t i = 0;
        while (i < g_fence_wait_q.count && sat_count < cap) {
            if (wait_entry_is_satisfied(&g_fence_wait_q.items[i])) {
                buf[sat_count++] = g_fence_wait_q.items[i];
                g_fence_wait_q.items[i] = g_fence_wait_q.items[g_fence_wait_q.count - 1];
                g_fence_wait_q.count -= 1;
            } else {
                ++i;
            }
        }
        if (sat_count == before) break;
    }
    sort_wait_entries_by_seq(buf, sat_count);
    for (size_t s = 0; s < sat_count; ++s) {
        wait_entry_signal_and_close(&buf[s]);
    }
    *out_entries = buf;
    return sat_count;
}

static void fence_free_drained_entries(
    Mt4FenceWaitEntry *buf,
    Mt4FenceWaitEntry stack_buf[64],
    size_t sat_count)
{
    for (size_t s = 0; s < sat_count; ++s) {
        wait_entry_free(&buf[s]);
    }
    if (buf != stack_buf) {
        free(buf);
    }
}

static void fence_flush_satisfied_waiters(void) {
    if (!g_fence_wait_q.init_ok) return;
    Mt4FenceWaitEntry stack_buf[64];
    Mt4FenceWaitEntry *satisfied = stack_buf;
    EnterCriticalSection(&g_fence_wait_q.cs);
    size_t sat_count = fence_drain_and_signal_locked(FALSE, stack_buf, &satisfied);
    LeaveCriticalSection(&g_fence_wait_q.cs);
    fence_free_drained_entries(satisfied, stack_buf, sat_count);
}

static DWORD WINAPI fence_wait_worker_proc(LPVOID param) {
    (void)param;
    for (;;) {
        EnterCriticalSection(&g_fence_wait_q.cs);
        while (g_fence_wait_q.count == 0 && !g_fence_wait_q.stop) {
            SleepConditionVariableCS(&g_fence_wait_q.cv, &g_fence_wait_q.cs, INFINITE);
        }
        if (g_fence_wait_q.stop && g_fence_wait_q.count == 0) {
            LeaveCriticalSection(&g_fence_wait_q.cs);
            break;
        }
        Mt4FenceWaitEntry stack_buf[64];
        Mt4FenceWaitEntry *satisfied = stack_buf;
        size_t sat_count = fence_drain_and_signal_locked(TRUE, stack_buf, &satisfied);
        if (sat_count > 0) {
            LeaveCriticalSection(&g_fence_wait_q.cs);
            fence_free_drained_entries(satisfied, stack_buf, sat_count);
            continue;
        }
        if (g_fence_wait_q.count == 1 && g_fence_wait_q.items[0].count == 1) {
            uint64_t fh = wait_entry_handles(&g_fence_wait_q.items[0])[0];
            UINT64 val = wait_entry_values(&g_fence_wait_q.items[0])[0];
            LeaveCriticalSection(&g_fence_wait_q.cs);
            Mt4UnixWaitForFenceArgs wargs;
            wargs.fence = fh;
            wargs.value = val;
            wargs.timeout_ms = 2u;
            wargs.out_timed_out = 0;
            wargs._pad = 0;
            (void)mt4_call_unix(MT4_UNIX_WAIT_FOR_FENCE, &wargs);
            continue;
        }
        SleepConditionVariableCS(&g_fence_wait_q.cv, &g_fence_wait_q.cs, 1);
        LeaveCriticalSection(&g_fence_wait_q.cs);
    }
    return 0;
}

static BOOL CALLBACK init_fence_wait_queue(
    PINIT_ONCE init_once, PVOID param, PVOID *ctx) {
    (void)init_once; (void)param; (void)ctx;
    InitializeCriticalSection(&g_fence_wait_q.cs);
    InitializeConditionVariable(&g_fence_wait_q.cv);
    g_fence_wait_q.cap = 64;
    g_fence_wait_q.head = 0;
    g_fence_wait_q.count = 0;
    g_fence_wait_q.stop = FALSE;
    g_fence_wait_q.items = (Mt4FenceWaitEntry *)calloc(
        g_fence_wait_q.cap, sizeof(Mt4FenceWaitEntry));
    if (!g_fence_wait_q.items) {
        g_fence_wait_q.cap = 0;
        g_fence_wait_q.init_ok = FALSE;
        return TRUE;
    }
    g_fence_wait_q.thread = CreateThread(NULL, 0, fence_wait_worker_proc, NULL, 0, NULL);
    if (!g_fence_wait_q.thread) {
        free(g_fence_wait_q.items);
        g_fence_wait_q.items = NULL;
        g_fence_wait_q.cap = 0;
        g_fence_wait_q.init_ok = FALSE;
        return TRUE;
    }
    g_fence_wait_q.init_ok = TRUE;
    return TRUE;
}

static void shutdown_fence_wait_queue(void) {
    if (!g_fence_wait_q.init_ok) return;
    EnterCriticalSection(&g_fence_wait_q.cs);
    g_fence_wait_q.stop = TRUE;
    WakeAllConditionVariable(&g_fence_wait_q.cv);
    LeaveCriticalSection(&g_fence_wait_q.cs);
    if (g_fence_wait_q.thread) {
        WaitForSingleObject(g_fence_wait_q.thread, 2000);
        CloseHandle(g_fence_wait_q.thread);
        g_fence_wait_q.thread = NULL;
    }
    free(g_fence_wait_q.items);
    g_fence_wait_q.items = NULL;
    DeleteCriticalSection(&g_fence_wait_q.cs);
    g_fence_wait_q.init_ok = FALSE;
}

static HRESULT STDMETHODCALLTYPE fence_qi(ID3D12Fence1 *iface, REFIID riid, void **ppv) {
    Mt4D3D12Fence *self = (Mt4D3D12Fence *)iface;
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Object) ||
        IsEqualIID(riid, &IID_ID3D12DeviceChild) ||
        IsEqualIID(riid, &IID_ID3D12Pageable) ||
        IsEqualIID(riid, &IID_ID3D12Fence) ||
        IsEqualIID(riid, &IID_ID3D12Fence1)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IMt4Object)) {
        *ppv = &self->mt4;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE fence_addref(ID3D12Fence1 *iface) {
    Mt4D3D12Fence *self = (Mt4D3D12Fence *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE fence_release(ID3D12Fence1 *iface) {
    Mt4D3D12Fence *self = (Mt4D3D12Fence *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        mt4_priv_destroy(&self->priv);
        mt4_destroy_handle(self->handle, MT4_OBJ_FENCE);
        if (g_fence_wait_q.init_ok) {
            fence_flush_satisfied_waiters();
            EnterCriticalSection(&g_fence_wait_q.cs);
            WakeAllConditionVariable(&g_fence_wait_q.cv);
            LeaveCriticalSection(&g_fence_wait_q.cs);
        }
        if (self->device) ((ID3D12Device *)self->device)->lpVtbl->Release((ID3D12Device *)self->device);
        free(self);
    }
    return rc;
}

MT4_IMPL_PRIV_METHODS(fence, ID3D12Fence1, Mt4D3D12Fence)
static HRESULT STDMETHODCALLTYPE fence_get_device(
    ID3D12Fence1 *iface, REFIID riid, void **device) {
    Mt4D3D12Fence *self = (Mt4D3D12Fence *)iface;
    if (!self->device) return E_FAIL;
    return ((ID3D12Device *)self->device)->lpVtbl->QueryInterface(
        (ID3D12Device *)self->device, riid, device);
}

static UINT64 STDMETHODCALLTYPE fence_get_completed(ID3D12Fence1 *iface) {
    Mt4D3D12Fence *self = (Mt4D3D12Fence *)iface;
    Mt4UnixFenceGetCompletedValueArgs args;
    args.fence = self->handle;
    args.out_value = 0;
    if (FAILED(mt4_call_unix(MT4_UNIX_FENCE_GET_COMPLETED_VALUE, &args))) {
        return UINT64_MAX;
    }
    if (g_fence_wait_q.init_ok) {
        fence_flush_satisfied_waiters();
    }
    return args.out_value;
}

static HRESULT STDMETHODCALLTYPE fence_set_event_on_completion(
    ID3D12Fence1 *iface, UINT64 value, HANDLE hEvent) {
    Mt4D3D12Fence *self = (Mt4D3D12Fence *)iface;
    if (!hEvent) {
        Mt4UnixWaitForFenceArgs args;
        args.fence = self->handle;
        args.value = value;
        args.timeout_ms = 60000u;
        args.out_timed_out = 0;
        args._pad = 0;
        HRESULT hr = mt4_call_unix(MT4_UNIX_WAIT_FOR_FENCE, &args);
        if (SUCCEEDED(hr) && g_fence_wait_q.init_ok) {
            fence_flush_satisfied_waiters();
        }
        return hr;
    }
    Mt4UnixFenceGetCompletedValueArgs cargs;
    cargs.fence = self->handle;
    cargs.out_value = 0;
    if (SUCCEEDED(mt4_call_unix(MT4_UNIX_FENCE_GET_COMPLETED_VALUE, &cargs)) &&
        cargs.out_value >= value) {
        if (g_fence_wait_q.init_ok) {
            fence_flush_satisfied_waiters();
        }
        SetEvent(hEvent);
        return S_OK;
    }
    InitOnceExecuteOnce(&g_fence_wait_q.init_once, init_fence_wait_queue, NULL, NULL);
    if (!g_fence_wait_q.init_ok) {
        Mt4UnixWaitForFenceArgs args;
        args.fence = self->handle;
        args.value = value;
        args.timeout_ms = 60000u;
        args.out_timed_out = 0;
        args._pad = 0;
        HRESULT hr = mt4_call_unix(MT4_UNIX_WAIT_FOR_FENCE, &args);
        SetEvent(hEvent);
        return hr;
    }

    EnterCriticalSection(&g_fence_wait_q.cs);
    if (g_fence_wait_q.stop) {
        LeaveCriticalSection(&g_fence_wait_q.cs);
        return E_FAIL;
    }
    /* Re-check under lock to avoid race with concurrent Signal(). */
    cargs.fence = self->handle;
    cargs.out_value = 0;
    if (SUCCEEDED(mt4_call_unix(MT4_UNIX_FENCE_GET_COMPLETED_VALUE, &cargs)) &&
        cargs.out_value >= value) {
        LeaveCriticalSection(&g_fence_wait_q.cs);
        fence_flush_satisfied_waiters();
        SetEvent(hEvent);
        return S_OK;
    }
    if (g_fence_wait_q.count == g_fence_wait_q.cap) {
        size_t new_cap = g_fence_wait_q.cap ? g_fence_wait_q.cap * 2 : 64;
        Mt4FenceWaitEntry *new_items = (Mt4FenceWaitEntry *)realloc(
            g_fence_wait_q.items, new_cap * sizeof(Mt4FenceWaitEntry));
        if (!new_items) {
            LeaveCriticalSection(&g_fence_wait_q.cs);
            return E_OUTOFMEMORY;
        }
        g_fence_wait_q.items = new_items;
        g_fence_wait_q.cap = new_cap;
    }
    BOOL owns_ev = FALSE;
    HANDLE dup_ev = dup_event_handle(hEvent, &owns_ev);
    size_t idx = g_fence_wait_q.count++;
    Mt4FenceWaitEntry *e = &g_fence_wait_q.items[idx];
    memset(e, 0, sizeof(*e));
    e->seq = ++g_fence_wait_q.next_seq;
    e->count = 1;
    e->wait_any = FALSE;
    e->inline_handles[0] = self->handle;
    e->inline_values[0] = value;
    e->hEvent = dup_ev;
    e->owns_event = owns_ev;
    WakeConditionVariable(&g_fence_wait_q.cv);
    LeaveCriticalSection(&g_fence_wait_q.cs);
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE fence_signal(ID3D12Fence1 *iface, UINT64 value) {
    Mt4D3D12Fence *self = (Mt4D3D12Fence *)iface;
    Mt4UnixFenceSignalCpuArgs args;
    args.fence = self->handle;
    args.value = value;
    HRESULT hr = mt4_call_unix(MT4_UNIX_FENCE_SIGNAL_CPU, &args);
    if (SUCCEEDED(hr) && g_fence_wait_q.init_ok) {
        Mt4FenceWaitEntry stack_buf[64];
        Mt4FenceWaitEntry *satisfied = stack_buf;
        EnterCriticalSection(&g_fence_wait_q.cs);
        size_t sat_count = fence_drain_and_signal_locked(FALSE, stack_buf, &satisfied);
        WakeAllConditionVariable(&g_fence_wait_q.cv);
        LeaveCriticalSection(&g_fence_wait_q.cs);
        fence_free_drained_entries(satisfied, stack_buf, sat_count);
    }
    return hr;
}

static D3D12_FENCE_FLAGS STDMETHODCALLTYPE fence_get_flags(ID3D12Fence1 *iface) {
    Mt4D3D12Fence *self = (Mt4D3D12Fence *)iface;
    return self->flags;
}

static const ID3D12Fence1Vtbl g_fence_vtbl = {
    fence_qi, fence_addref, fence_release,
    fence_get_priv, fence_set_priv, fence_set_priv_iface, fence_set_name,
    fence_get_device,
    fence_get_completed,
    fence_set_event_on_completion,
    fence_signal,
    fence_get_flags,
};

/* ============================================================================
 * ID3D12CommandAllocator
 * ============================================================================ */

struct Mt4D3D12CommandAllocator {
    const ID3D12CommandAllocatorVtbl *lpVtbl;
    Mt4ComObjShim mt4;
    volatile LONG refcount;
    uint64_t handle;
    Mt4D3D12Device *device;
    Mt4PrivateDataStore priv;
};

static HRESULT STDMETHODCALLTYPE alloc_qi(ID3D12CommandAllocator *iface, REFIID riid, void **ppv) {
    Mt4D3D12CommandAllocator *self = (Mt4D3D12CommandAllocator *)iface;
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Object) ||
        IsEqualIID(riid, &IID_ID3D12DeviceChild) ||
        IsEqualIID(riid, &IID_ID3D12Pageable) ||
        IsEqualIID(riid, &IID_ID3D12CommandAllocator)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IMt4Object)) {
        *ppv = &self->mt4;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE alloc_addref(ID3D12CommandAllocator *iface) {
    Mt4D3D12CommandAllocator *self = (Mt4D3D12CommandAllocator *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE alloc_release(ID3D12CommandAllocator *iface) {
    Mt4D3D12CommandAllocator *self = (Mt4D3D12CommandAllocator *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        mt4_priv_destroy(&self->priv);
        mt4_destroy_handle(self->handle, MT4_OBJ_COMMAND_ALLOCATOR);
        if (self->device) ((ID3D12Device *)self->device)->lpVtbl->Release((ID3D12Device *)self->device);
        free(self);
    }
    return rc;
}

MT4_IMPL_PRIV_METHODS(alloc, ID3D12CommandAllocator, Mt4D3D12CommandAllocator)
static HRESULT STDMETHODCALLTYPE alloc_get_device(
    ID3D12CommandAllocator *iface, REFIID riid, void **device) {
    Mt4D3D12CommandAllocator *self = (Mt4D3D12CommandAllocator *)iface;
    if (!self->device) return E_FAIL;
    return ((ID3D12Device *)self->device)->lpVtbl->QueryInterface(
        (ID3D12Device *)self->device, riid, device);
}
static HRESULT STDMETHODCALLTYPE alloc_reset(ID3D12CommandAllocator *iface) {
    Mt4D3D12CommandAllocator *self = (Mt4D3D12CommandAllocator *)iface;
    Mt4UnixResetCommandAllocatorArgs args;
    args.alloc = self->handle;
    return mt4_call_unix(MT4_UNIX_RESET_COMMAND_ALLOCATOR, &args);
}

static const ID3D12CommandAllocatorVtbl g_alloc_vtbl = {
    alloc_qi, alloc_addref, alloc_release,
    alloc_get_priv, alloc_set_priv, alloc_set_priv_iface, alloc_set_name,
    alloc_get_device,
    alloc_reset,
};

/* ============================================================================
 * ID3D12CommandQueue
 * ============================================================================ */

struct Mt4D3D12CommandQueue {
    const ID3D12CommandQueueVtbl *lpVtbl;
    Mt4ComObjShim mt4;
    volatile LONG refcount;
    uint64_t handle;
    Mt4D3D12Device *device;
    D3D12_COMMAND_QUEUE_DESC desc;
    Mt4PrivateDataStore priv;
};

static HRESULT STDMETHODCALLTYPE queue_qi(ID3D12CommandQueue *iface, REFIID riid, void **ppv) {
    Mt4D3D12CommandQueue *self = (Mt4D3D12CommandQueue *)iface;
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Object) ||
        IsEqualIID(riid, &IID_ID3D12DeviceChild) ||
        IsEqualIID(riid, &IID_ID3D12Pageable) ||
        IsEqualIID(riid, &IID_ID3D12CommandQueue)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IMt4Object)) {
        *ppv = &self->mt4;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE queue_addref(ID3D12CommandQueue *iface) {
    Mt4D3D12CommandQueue *self = (Mt4D3D12CommandQueue *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE queue_release(ID3D12CommandQueue *iface) {
    Mt4D3D12CommandQueue *self = (Mt4D3D12CommandQueue *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        mt4_priv_destroy(&self->priv);
        mt4_destroy_handle(self->handle, MT4_OBJ_COMMAND_QUEUE);
        if (self->device) ((ID3D12Device *)self->device)->lpVtbl->Release((ID3D12Device *)self->device);
        free(self);
    }
    return rc;
}

MT4_IMPL_PRIV_METHODS(queue, ID3D12CommandQueue, Mt4D3D12CommandQueue)
static HRESULT STDMETHODCALLTYPE queue_get_device(
    ID3D12CommandQueue *iface, REFIID riid, void **device) {
    Mt4D3D12CommandQueue *self = (Mt4D3D12CommandQueue *)iface;
    if (!self->device) return E_FAIL;
    return ((ID3D12Device *)self->device)->lpVtbl->QueryInterface(
        (ID3D12Device *)self->device, riid, device);
}
static void STDMETHODCALLTYPE queue_update_tile(
    ID3D12CommandQueue *iface, ID3D12Resource *res, UINT num_regs,
    const D3D12_TILED_RESOURCE_COORDINATE *coords, const D3D12_TILE_REGION_SIZE *sizes,
    ID3D12Heap *heap, UINT num_ranges, const D3D12_TILE_RANGE_FLAGS *flags,
    const UINT *heap_offsets, const UINT *tile_counts, D3D12_TILE_MAPPING_FLAGS mflags) {
    (void)iface; (void)res; (void)num_regs; (void)coords; (void)sizes;
    (void)heap; (void)num_ranges; (void)flags; (void)heap_offsets; (void)tile_counts; (void)mflags;
}
static void STDMETHODCALLTYPE queue_copy_tile(
    ID3D12CommandQueue *iface, ID3D12Resource *dst, const D3D12_TILED_RESOURCE_COORDINATE *dst_coord,
    ID3D12Resource *src, const D3D12_TILED_RESOURCE_COORDINATE *src_coord,
    const D3D12_TILE_REGION_SIZE *size, D3D12_TILE_MAPPING_FLAGS flags) {
    (void)iface; (void)dst; (void)dst_coord; (void)src; (void)src_coord; (void)size; (void)flags;
}

static BOOL mt4_cmdlist_is_recording(ID3D12CommandList *cl);

static void STDMETHODCALLTYPE queue_execute_command_lists(
    ID3D12CommandQueue *iface, UINT count, ID3D12CommandList *const *lists) {
    Mt4D3D12CommandQueue *self = (Mt4D3D12CommandQueue *)iface;
    if (count == 0 || !lists) return;
    if (self->device && self->device->removed_reason != S_OK) return;
    uint64_t stack_handles[16];
    uint64_t *handles = stack_handles;
    if (count > 16) {
        handles = (uint64_t *)malloc(sizeof(uint64_t) * count);
        if (!handles) return;
    }
    for (UINT i = 0; i < count; ++i) {
        if (!lists[i]) {
            if (handles != stack_handles) free(handles);
            return;
        }
        if (mt4_cmdlist_is_recording(lists[i])) {
            if (self->device) {
                InterlockedCompareExchange(
                    &self->device->removed_reason, (LONG)DXGI_ERROR_INVALID_CALL, S_OK);
            }
            if (handles != stack_handles) free(handles);
            return;
        }
        handles[i] = extract_mt4_handle((IUnknown *)lists[i], MT4_OBJ_COMMAND_LIST);
    }
    Mt4UnixExecuteCommandListsArgs args;
    args.queue = self->handle;
    args.lists_ptr = handles;
    args.count = count;
    args._pad = 0;
    (void)mt4_call_unix(MT4_UNIX_EXECUTE_COMMAND_LISTS, &args);
    if (handles != stack_handles) {
        free(handles);
    }
}

static void STDMETHODCALLTYPE queue_set_marker(
    ID3D12CommandQueue *iface, UINT meta, const void *data, UINT sz) {
    (void)iface; (void)meta; (void)data; (void)sz;
}
static void STDMETHODCALLTYPE queue_begin_event(
    ID3D12CommandQueue *iface, UINT meta, const void *data, UINT sz) {
    (void)iface; (void)meta; (void)data; (void)sz;
}
static void STDMETHODCALLTYPE queue_end_event(ID3D12CommandQueue *iface) {
    (void)iface;
}

static HRESULT STDMETHODCALLTYPE queue_signal(
    ID3D12CommandQueue *iface, ID3D12Fence *fence, UINT64 value) {
    Mt4D3D12CommandQueue *self = (Mt4D3D12CommandQueue *)iface;
    uint64_t fh = extract_mt4_handle((IUnknown *)fence, MT4_OBJ_FENCE);
    if (!fh) return E_INVALIDARG;
    Mt4UnixQueueSignalWaitArgs args;
    args.queue = self->handle;
    args.fence = fh;
    args.value = value;
    return mt4_call_unix(MT4_UNIX_QUEUE_SIGNAL, &args);
}

static HRESULT STDMETHODCALLTYPE queue_wait(
    ID3D12CommandQueue *iface, ID3D12Fence *fence, UINT64 value) {
    Mt4D3D12CommandQueue *self = (Mt4D3D12CommandQueue *)iface;
    uint64_t fh = extract_mt4_handle((IUnknown *)fence, MT4_OBJ_FENCE);
    if (!fh) return E_INVALIDARG;
    Mt4UnixQueueSignalWaitArgs args;
    args.queue = self->handle;
    args.fence = fh;
    args.value = value;
    return mt4_call_unix(MT4_UNIX_QUEUE_WAIT, &args);
}

static HRESULT STDMETHODCALLTYPE queue_get_timestamp_freq(
    ID3D12CommandQueue *iface, UINT64 *freq) {
    (void)iface;
    if (!freq) return E_INVALIDARG;
    *freq = 1000000000ULL;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE queue_get_clock_cal(
    ID3D12CommandQueue *iface, UINT64 *gpu_ts, UINT64 *cpu_ts) {
    (void)iface;
    LARGE_INTEGER qpc, qpf;
    QueryPerformanceCounter(&qpc);
    QueryPerformanceFrequency(&qpf);
    UINT64 cpu = (UINT64)qpc.QuadPart;
    UINT64 gpu = (qpf.QuadPart > 0)
        ? (UINT64)((((unsigned __int128)cpu) * 1000000000ULL) / (UINT64)qpf.QuadPart)
        : cpu;
    if (gpu_ts) *gpu_ts = gpu;
    if (cpu_ts) *cpu_ts = cpu;
    return S_OK;
}
static D3D12_COMMAND_QUEUE_DESC *STDMETHODCALLTYPE queue_get_desc(
    ID3D12CommandQueue *iface, D3D12_COMMAND_QUEUE_DESC *__ret) {
    Mt4D3D12CommandQueue *self = (Mt4D3D12CommandQueue *)iface;
    *__ret = self->desc;
    return __ret;
}

static const ID3D12CommandQueueVtbl g_queue_vtbl = {
    queue_qi, queue_addref, queue_release,
    queue_get_priv, queue_set_priv, queue_set_priv_iface, queue_set_name,
    queue_get_device,
    queue_update_tile,
    queue_copy_tile,
    queue_execute_command_lists,
    queue_set_marker,
    queue_begin_event,
    queue_end_event,
    queue_signal,
    queue_wait,
    queue_get_timestamp_freq,
    queue_get_clock_cal,
    queue_get_desc,
};

/* ============================================================================
 * ID3D12GraphicsCommandList7 (64 KB POD chunk stream, zero unix calls on record)
 * ============================================================================ */

typedef struct Mt4RenderPassResolveItem {
    uint64_t src_res;
    uint64_t dst_res;
    UINT src_sub;
    UINT dst_sub;
    DXGI_FORMAT fmt;
} Mt4RenderPassResolveItem;

DEFINE_GUID(MT4_IID_ID3D12GraphicsCommandList8,
    0xee936ef9, 0x599d, 0x4d28, 0x93, 0x8e, 0x23, 0xc4, 0xad, 0x05, 0xce, 0x51);

typedef struct Mt4D3D12GraphicsCommandList8Vtbl {
    ID3D12GraphicsCommandList7Vtbl base;
    void (STDMETHODCALLTYPE *OMSetFrontAndBackStencilRef)(
        ID3D12GraphicsCommandList7 *iface, UINT front_ref, UINT back_ref);
} Mt4D3D12GraphicsCommandList8Vtbl;

struct Mt4D3D12CommandList {
    const ID3D12GraphicsCommandList7Vtbl *lpVtbl;
    Mt4ComObjShim mt4;
    volatile LONG refcount;
    uint64_t handle;
    Mt4D3D12Device *device;
    D3D12_COMMAND_LIST_TYPE list_type;
    Mt4CmdStream stream;
    Mt4PrivateDataStore priv;
    HRESULT recording_error;
    BOOL is_closed;
    BOOL in_render_pass;
    UINT rp_resolve_count;
    Mt4RenderPassResolveItem rp_resolves[16];
};

static const Mt4D3D12GraphicsCommandList8Vtbl g_cmdlist_vtbl_ext;
#define g_cmdlist_vtbl (g_cmdlist_vtbl_ext.base)

static BOOL mt4_cmdlist_is_recording(ID3D12CommandList *iface) {
    Mt4D3D12CommandList *cl = (Mt4D3D12CommandList *)iface;
    return cl && cl->lpVtbl == &g_cmdlist_vtbl && !cl->is_closed;
}

static HRESULT STDMETHODCALLTYPE cmdlist_qi(
    ID3D12GraphicsCommandList7 *iface, REFIID riid, void **ppv) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Object) ||
        IsEqualIID(riid, &IID_ID3D12DeviceChild) ||
        IsEqualIID(riid, &IID_ID3D12CommandList) ||
        IsEqualIID(riid, &IID_ID3D12GraphicsCommandList) ||
        IsEqualIID(riid, &IID_ID3D12GraphicsCommandList1) ||
        IsEqualIID(riid, &IID_ID3D12GraphicsCommandList2) ||
        IsEqualIID(riid, &IID_ID3D12GraphicsCommandList3) ||
        IsEqualIID(riid, &IID_ID3D12GraphicsCommandList4) ||
        IsEqualIID(riid, &IID_ID3D12GraphicsCommandList5) ||
        IsEqualIID(riid, &IID_ID3D12GraphicsCommandList6) ||
        IsEqualIID(riid, &IID_ID3D12GraphicsCommandList7) ||
        IsEqualIID(riid, &MT4_IID_ID3D12GraphicsCommandList8)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IMt4Object)) {
        *ppv = &self->mt4;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE cmdlist_addref(ID3D12GraphicsCommandList7 *iface) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE cmdlist_release(ID3D12GraphicsCommandList7 *iface) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        mt4_priv_destroy(&self->priv);
        mt4_cmd_stream_destroy(&self->stream);
        mt4_destroy_handle(self->handle, MT4_OBJ_COMMAND_LIST);
        if (self->device) ((ID3D12Device *)self->device)->lpVtbl->Release((ID3D12Device *)self->device);
        free(self);
    }
    return rc;
}

MT4_IMPL_PRIV_METHODS(cmdlist, ID3D12GraphicsCommandList7, Mt4D3D12CommandList)
static HRESULT STDMETHODCALLTYPE cmdlist_get_device(
    ID3D12GraphicsCommandList7 *iface, REFIID riid, void **device) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (!self->device) return E_FAIL;
    return ((ID3D12Device *)self->device)->lpVtbl->QueryInterface(
        (ID3D12Device *)self->device, riid, device);
}
static D3D12_COMMAND_LIST_TYPE STDMETHODCALLTYPE cmdlist_get_type(
    ID3D12GraphicsCommandList7 *iface) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    return self->list_type;
}

static HRESULT STDMETHODCALLTYPE cmdlist_close(ID3D12GraphicsCommandList7 *iface) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (self->in_render_pass) {
        self->in_render_pass = FALSE;
        self->recording_error = S_OK;
        return E_FAIL;
    }
    if (FAILED(self->recording_error)) {
        HRESULT err = self->recording_error;
        self->recording_error = S_OK;
        return err;
    }
    if (self->list_type == D3D12_COMMAND_LIST_TYPE_BUNDLE) {
        Mt4UnixCloseCommandListArgs args;
        args.list = self->handle;
        args.chunks_ptr = NULL;
        args.chunk_count = 0;
        args._pad = 0;
        HRESULT hr = mt4_call_unix(MT4_UNIX_CLOSE_COMMAND_LIST, &args);
        if (SUCCEEDED(hr)) {
            self->is_closed = TRUE;
        }
        return hr;
    }
    uint32_t count = self->stream.chunk_count;
    Mt4ChunkSlice stack_slices[16];
    Mt4ChunkSlice *slices = stack_slices;
    if (count > 16) {
        slices = (Mt4ChunkSlice *)malloc(sizeof(Mt4ChunkSlice) * count);
        if (!slices) return E_OUTOFMEMORY;
    }
    uint32_t i = 0;
    for (Mt4CmdChunkNode *n = self->stream.head; n != NULL; n = n->next) {
        slices[i].ptr = n->data;
        slices[i].len = n->used;
        slices[i]._pad = 0;
        ++i;
    }
    Mt4UnixCloseCommandListArgs args;
    args.list = self->handle;
    args.chunks_ptr = count > 0 ? slices : NULL;
    args.chunk_count = count;
    args._pad = 0;
    HRESULT hr = mt4_call_unix(MT4_UNIX_CLOSE_COMMAND_LIST, &args);
    if (slices != stack_slices) {
        free(slices);
    }
    if (SUCCEEDED(hr)) {
        self->is_closed = TRUE;
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE cmdlist_reset(
    ID3D12GraphicsCommandList7 *iface,
    ID3D12CommandAllocator *allocator,
    ID3D12PipelineState *initial_state) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    uint64_t alloc_h = extract_mt4_handle((IUnknown *)allocator, MT4_OBJ_COMMAND_ALLOCATOR);
    if (!alloc_h) return E_INVALIDARG;
    uint64_t pso_h = initial_state
        ? extract_mt4_handle((IUnknown *)initial_state, MT4_OBJ_PIPELINE_STATE)
        : 0;
    mt4_cmd_stream_reset(&self->stream);
    self->recording_error = S_OK;
    self->in_render_pass = FALSE;
    self->rp_resolve_count = 0;
    HRESULT hr = S_OK;
    if (self->handle == 0) {
        Mt4UnixCreateCommandListArgs args;
        args.device = self->device ? self->device->handle : 0;
        args.node_mask = 0;
        args.list_type = (uint32_t)self->list_type;
        args.alloc = alloc_h;
        args.initial_pso = pso_h;
        args.out_list = 0;
        hr = mt4_call_unix(MT4_UNIX_CREATE_COMMAND_LIST, &args);
        if (SUCCEEDED(hr)) {
            self->handle = args.out_list;
        }
    } else {
        Mt4UnixResetCommandListArgs args;
        args.list = self->handle;
        args.alloc = alloc_h;
        args.initial_pso = pso_h;
        hr = mt4_call_unix(MT4_UNIX_RESET_COMMAND_LIST, &args);
    }
    if (SUCCEEDED(hr)) {
        self->is_closed = FALSE;
        if (pso_h != 0) {
            Mt4CmdSetHandle cmd;
            cmd.handle = pso_h;
            mt4_cmd_write(&self->stream, MT4_CMD_SET_PIPELINE_STATE, 0, &cmd, sizeof(cmd));
        }
    }
    return hr;
}

static void STDMETHODCALLTYPE cmdlist_clear_state(
    ID3D12GraphicsCommandList7 *iface, ID3D12PipelineState *pso) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (pso) {
        Mt4CmdSetHandle c = { extract_mt4_handle((IUnknown *)pso, MT4_OBJ_PIPELINE_STATE) };
        if (c.handle != 0) {
            mt4_cmd_write(&self->stream, MT4_CMD_SET_PIPELINE_STATE, 0, &c, sizeof(c));
        }
    }
}

static void STDMETHODCALLTYPE cmdlist_draw_instanced(
    ID3D12GraphicsCommandList7 *iface, UINT vcnt, UINT icnt, UINT vstart, UINT istart) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdDrawInstanced c = { vcnt, icnt, vstart, istart };
    mt4_cmd_write(&self->stream, MT4_CMD_DRAW_INSTANCED, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_draw_indexed_instanced(
    ID3D12GraphicsCommandList7 *iface, UINT icnt, UINT inst_cnt, UINT istart, INT vbase, UINT inst_start) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdDrawIndexedInstanced c = { icnt, inst_cnt, istart, vbase, inst_start, 0 };
    mt4_cmd_write(&self->stream, MT4_CMD_DRAW_INDEXED_INSTANCED, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_dispatch(
    ID3D12GraphicsCommandList7 *iface, UINT x, UINT y, UINT z) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdDispatch c = { x, y, z, 0 };
    mt4_cmd_write(&self->stream, MT4_CMD_DISPATCH, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_copy_buffer_region(
    ID3D12GraphicsCommandList7 *iface,
    ID3D12Resource *dst, UINT64 dst_off, ID3D12Resource *src, UINT64 src_off, UINT64 num_bytes) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdCopyBufferRegion c;
    c.dst = extract_mt4_handle((IUnknown *)dst, MT4_OBJ_RESOURCE);
    c.dst_off = dst_off;
    c.src = extract_mt4_handle((IUnknown *)src, MT4_OBJ_RESOURCE);
    c.src_off = src_off;
    c.num_bytes = num_bytes;
    mt4_cmd_write(&self->stream, MT4_CMD_COPY_BUFFER_REGION, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_copy_texture_region(
    ID3D12GraphicsCommandList7 *iface,
    const D3D12_TEXTURE_COPY_LOCATION *dst, UINT dst_x, UINT dst_y, UINT dst_z,
    const D3D12_TEXTURE_COPY_LOCATION *src, const D3D12_BOX *src_box) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (!dst || !src) return;
    Mt4CmdCopyTextureRegion c;
    memset(&c, 0, sizeof(c));
    c.dst = extract_mt4_handle((IUnknown *)dst->pResource, MT4_OBJ_RESOURCE);
    c.src = extract_mt4_handle((IUnknown *)src->pResource, MT4_OBJ_RESOURCE);
    c.dst_x = dst_x;
    c.dst_y = dst_y;
    c.dst_z = dst_z;
    c.dst_kind = (uint32_t)dst->Type;
    c.src_kind = (uint32_t)src->Type;

    if (dst->Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX) {
        c.dst_subresource = dst->SubresourceIndex;
    } else {
        c.footprint_offset = dst->PlacedFootprint.Offset;
        c.footprint_row_pitch = dst->PlacedFootprint.Footprint.RowPitch;
        c.footprint_format = (uint32_t)dst->PlacedFootprint.Footprint.Format;
        c.footprint_width = dst->PlacedFootprint.Footprint.Width;
        c.footprint_height = dst->PlacedFootprint.Footprint.Height;
        c.footprint_depth = dst->PlacedFootprint.Footprint.Depth;
    }

    if (src->Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX) {
        c.src_subresource = src->SubresourceIndex;
    } else {
        c.footprint_offset = src->PlacedFootprint.Offset;
        c.footprint_row_pitch = src->PlacedFootprint.Footprint.RowPitch;
        c.footprint_format = (uint32_t)src->PlacedFootprint.Footprint.Format;
        c.footprint_width = src->PlacedFootprint.Footprint.Width;
        c.footprint_height = src->PlacedFootprint.Footprint.Height;
        c.footprint_depth = src->PlacedFootprint.Footprint.Depth;
    }

    if (src_box) {
        c.has_src_box = 1;
        c.src_x = src_box->left;
        c.src_y = src_box->top;
        c.src_z = src_box->front;
        c.width = src_box->right - src_box->left;
        c.height = src_box->bottom - src_box->top;
        c.depth = src_box->back - src_box->front;
    }

    mt4_cmd_write(&self->stream, MT4_CMD_COPY_TEXTURE_REGION, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_copy_resource(
    ID3D12GraphicsCommandList7 *iface, ID3D12Resource *dst, ID3D12Resource *src) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (!dst || !src) return;
    D3D12_RESOURCE_DESC ddesc;
    dst->lpVtbl->GetDesc(dst, &ddesc);
    if (ddesc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        cmdlist_copy_buffer_region(iface, dst, 0, src, 0, ddesc.Width);
        return;
    }
    UINT mips = ddesc.MipLevels ? ddesc.MipLevels : 1;
    UINT slices = ddesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : ddesc.DepthOrArraySize;
    if (slices == 0) slices = 1;
    UINT8 planes = 1;
    switch (ddesc.Format) {
        case DXGI_FORMAT_R32G8X24_TYPELESS:
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
        case DXGI_FORMAT_R24G8_TYPELESS:
        case DXGI_FORMAT_D24_UNORM_S8_UINT:
        case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
        case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
        case DXGI_FORMAT_NV12:
        case DXGI_FORMAT_P010:
        case DXGI_FORMAT_P016:
        case DXGI_FORMAT_NV11:
            planes = 2;
            break;
        default:
            break;
    }
    UINT total_sub = mips * slices * (UINT)planes;
    uint64_t dh = extract_mt4_handle((IUnknown *)dst, MT4_OBJ_RESOURCE);
    uint64_t sh = extract_mt4_handle((IUnknown *)src, MT4_OBJ_RESOURCE);
    for (UINT sub = 0; sub < total_sub; ++sub) {
        Mt4CmdCopyTextureRegion c;
        memset(&c, 0, sizeof(c));
        c.dst = dh;
        c.src = sh;
        c.dst_subresource = sub;
        c.src_subresource = sub;
        c.dst_kind = MT4_TEXTURE_COPY_SUBRESOURCE_INDEX;
        c.src_kind = MT4_TEXTURE_COPY_SUBRESOURCE_INDEX;
        mt4_cmd_write(&self->stream, MT4_CMD_COPY_TEXTURE_REGION, 0, &c, sizeof(c));
    }
}

static void STDMETHODCALLTYPE cmdlist_copy_tiles(
    ID3D12GraphicsCommandList7 *iface, ID3D12Resource *res,
    const D3D12_TILED_RESOURCE_COORDINATE *coord, const D3D12_TILE_REGION_SIZE *sz,
    ID3D12Resource *buf, UINT64 off, D3D12_TILE_COPY_FLAGS flags) {
    (void)iface; (void)res; (void)coord; (void)sz; (void)buf; (void)off; (void)flags;
}
static void STDMETHODCALLTYPE cmdlist_resolve_subresource(
    ID3D12GraphicsCommandList7 *iface, ID3D12Resource *dst, UINT dst_sub,
    ID3D12Resource *src, UINT src_sub, DXGI_FORMAT fmt) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    uint64_t dh = extract_mt4_handle((IUnknown *)dst, MT4_OBJ_RESOURCE);
    uint64_t sh = extract_mt4_handle((IUnknown *)src, MT4_OBJ_RESOURCE);
    if (!dh || !sh) return;
    Mt4CmdResolveSubresource c;
    c.dst = dh;
    c.src = sh;
    c.dst_subresource = dst_sub;
    c.src_subresource = src_sub;
    c.format = (uint32_t)fmt;
    c._pad = 0;
    mt4_cmd_write(&self->stream, MT4_CMD_RESOLVE_SUBRESOURCE, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_ia_set_topology(
    ID3D12GraphicsCommandList7 *iface, D3D12_PRIMITIVE_TOPOLOGY topo) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdIaSetPrimitiveTopology c = { (uint32_t)topo, 0 };
    mt4_cmd_write(&self->stream, MT4_CMD_IA_SET_PRIMITIVE_TOPOLOGY, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_rs_set_viewports(
    ID3D12GraphicsCommandList7 *iface, UINT count, const D3D12_VIEWPORT *vps) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (count == 0 || !vps) return;
    if ((uint64_t)count * sizeof(Mt4ViewportWire) > (uint64_t)UINT32_MAX - sizeof(Mt4CmdHeader) - sizeof(Mt4CmdRsSetViewports) - 7ull) return;
    Mt4ViewportWire stack[16];
    Mt4ViewportWire *arr = stack;
    if (count > 16) {
        arr = (Mt4ViewportWire *)malloc(sizeof(Mt4ViewportWire) * count);
        if (!arr) return;
    }
    for (UINT i = 0; i < count; ++i) {
        arr[i].x = vps[i].TopLeftX;
        arr[i].y = vps[i].TopLeftY;
        arr[i].w = vps[i].Width;
        arr[i].h = vps[i].Height;
        arr[i].min_z = vps[i].MinDepth;
        arr[i].max_z = vps[i].MaxDepth;
    }
    Mt4CmdRsSetViewports hdr = { count, 0 };
    mt4_cmd_write_tail(
        &self->stream, MT4_CMD_RS_SET_VIEWPORTS, 0, &hdr, sizeof(hdr),
        arr, (uint32_t)(sizeof(Mt4ViewportWire) * count));
    if (arr != stack) free(arr);
}

static void STDMETHODCALLTYPE cmdlist_rs_set_scissors(
    ID3D12GraphicsCommandList7 *iface, UINT count, const D3D12_RECT *rects) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (count == 0 || !rects) return;
    if ((uint64_t)count * sizeof(Mt4ScissorWire) > (uint64_t)UINT32_MAX - sizeof(Mt4CmdHeader) - sizeof(Mt4CmdRsSetScissorRects) - 7ull) return;
    Mt4ScissorWire stack[16];
    Mt4ScissorWire *arr = stack;
    if (count > 16) {
        arr = (Mt4ScissorWire *)malloc(sizeof(Mt4ScissorWire) * count);
        if (!arr) return;
    }
    for (UINT i = 0; i < count; ++i) {
        arr[i].left = rects[i].left;
        arr[i].top = rects[i].top;
        arr[i].right = rects[i].right;
        arr[i].bottom = rects[i].bottom;
    }
    Mt4CmdRsSetScissorRects hdr = { count, 0 };
    mt4_cmd_write_tail(
        &self->stream, MT4_CMD_RS_SET_SCISSOR_RECTS, 0, &hdr, sizeof(hdr),
        arr, (uint32_t)(sizeof(Mt4ScissorWire) * count));
    if (arr != stack) free(arr);
}

static void STDMETHODCALLTYPE cmdlist_om_set_blend_factor(
    ID3D12GraphicsCommandList7 *iface, const FLOAT factor[4]) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdOmSetBlendFactor c;
    if (factor) {
        memcpy(c.rgba, factor, sizeof(c.rgba));
    } else {
        c.rgba[0] = c.rgba[1] = c.rgba[2] = c.rgba[3] = 1.0f;
    }
    mt4_cmd_write(&self->stream, MT4_CMD_OM_SET_BLEND_FACTOR, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_om_set_stencil_ref(
    ID3D12GraphicsCommandList7 *iface, UINT stencil_ref) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdOmSetStencilRef c = { stencil_ref, 0 };
    mt4_cmd_write(&self->stream, MT4_CMD_OM_SET_STENCIL_REF, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_set_pipeline_state(
    ID3D12GraphicsCommandList7 *iface, ID3D12PipelineState *pso) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetHandle c = { extract_mt4_handle((IUnknown *)pso, MT4_OBJ_PIPELINE_STATE) };
    mt4_cmd_write(&self->stream, MT4_CMD_SET_PIPELINE_STATE, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_resource_barrier(
    ID3D12GraphicsCommandList7 *iface, UINT count, const D3D12_RESOURCE_BARRIER *barriers) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (count == 0 || !barriers) return;
    if ((uint64_t)count * sizeof(Mt4LegacyBarrierWire) > (uint64_t)UINT32_MAX - sizeof(Mt4CmdHeader) - sizeof(Mt4CmdResourceBarrier) - 7ull) return;
    Mt4LegacyBarrierWire stack[16];
    Mt4LegacyBarrierWire *arr = stack;
    if (count > 16) {
        arr = (Mt4LegacyBarrierWire *)malloc(sizeof(Mt4LegacyBarrierWire) * count);
        if (!arr) return;
    }
    for (UINT i = 0; i < count; ++i) {
        memset(&arr[i], 0, sizeof(arr[i]));
        arr[i].kind = (uint32_t)barriers[i].Type;
        arr[i].flags = (uint32_t)barriers[i].Flags;
        if (barriers[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
            arr[i].resource = extract_mt4_handle(
                (IUnknown *)barriers[i].Transition.pResource, MT4_OBJ_RESOURCE);
            arr[i].subresource = barriers[i].Transition.Subresource;
            arr[i].state_before = (uint32_t)barriers[i].Transition.StateBefore;
            arr[i].state_after = (uint32_t)barriers[i].Transition.StateAfter;
        } else if (barriers[i].Type == D3D12_RESOURCE_BARRIER_TYPE_UAV) {
            arr[i].resource = extract_mt4_handle(
                (IUnknown *)barriers[i].UAV.pResource, MT4_OBJ_RESOURCE);
        } else if (barriers[i].Type == D3D12_RESOURCE_BARRIER_TYPE_ALIASING) {
            arr[i].resource = extract_mt4_handle(
                (IUnknown *)barriers[i].Aliasing.pResourceBefore, MT4_OBJ_RESOURCE);
            arr[i].resource_after = extract_mt4_handle(
                (IUnknown *)barriers[i].Aliasing.pResourceAfter, MT4_OBJ_RESOURCE);
        }
    }
    Mt4CmdResourceBarrier hdr = { count, 0 };
    mt4_cmd_write_tail(
        &self->stream, MT4_CMD_RESOURCE_BARRIER, 0, &hdr, sizeof(hdr),
        arr, (uint32_t)(sizeof(Mt4LegacyBarrierWire) * count));
    if (arr != stack) free(arr);
}

static void STDMETHODCALLTYPE cmdlist_execute_bundle(
    ID3D12GraphicsCommandList7 *iface, ID3D12GraphicsCommandList *bundle) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (!self || !bundle) return;
    Mt4D3D12CommandList *b = (Mt4D3D12CommandList *)bundle;
    if (b->lpVtbl != &g_cmdlist_vtbl || b->list_type != D3D12_COMMAND_LIST_TYPE_BUNDLE || !b->is_closed) {
        return;
    }
    for (Mt4CmdChunkNode *n = b->stream.head; n != NULL; n = n->next) {
        uint32_t off = 0;
        while (off + (uint32_t)sizeof(Mt4CmdHeader) <= n->used) {
            Mt4CmdHeader hdr;
            memcpy(&hdr, n->data + off, sizeof(hdr));
            if (hdr.byte_len < (uint32_t)sizeof(Mt4CmdHeader) || off + hdr.byte_len > n->used) {
                break;
            }
            uint8_t *dst = mt4_cmd_alloc_bytes(&self->stream, hdr.byte_len);
            if (!dst) {
                self->recording_error = E_OUTOFMEMORY;
                return;
            }
            memcpy(dst, n->data + off, hdr.byte_len);
            off += hdr.byte_len;
        }
    }
}

static void STDMETHODCALLTYPE cmdlist_set_descriptor_heaps(
    ID3D12GraphicsCommandList7 *iface, UINT count, ID3D12DescriptorHeap *const *heaps) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetDescriptorHeaps c;
    memset(&c, 0, sizeof(c));
    c.count = count > 2 ? 2 : count;
    for (UINT i = 0; i < c.count; ++i) {
        c.handles[i] = heaps ? extract_mt4_handle((IUnknown *)heaps[i], MT4_OBJ_DESCRIPTOR_HEAP) : 0;
    }
    mt4_cmd_write(&self->stream, MT4_CMD_SET_DESCRIPTOR_HEAPS, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_set_compute_rs(
    ID3D12GraphicsCommandList7 *iface, ID3D12RootSignature *rs) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetHandle c = { extract_mt4_handle((IUnknown *)rs, MT4_OBJ_ROOT_SIGNATURE) };
    mt4_cmd_write(&self->stream, MT4_CMD_SET_COMPUTE_ROOT_SIGNATURE, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_set_gfx_rs(
    ID3D12GraphicsCommandList7 *iface, ID3D12RootSignature *rs) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetHandle c = { extract_mt4_handle((IUnknown *)rs, MT4_OBJ_ROOT_SIGNATURE) };
    mt4_cmd_write(&self->stream, MT4_CMD_SET_GRAPHICS_ROOT_SIGNATURE, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_set_compute_table(
    ID3D12GraphicsCommandList7 *iface, UINT param, D3D12_GPU_DESCRIPTOR_HANDLE base) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetRootDescriptorTable c = { param, 0, base.ptr };
    mt4_cmd_write(&self->stream, MT4_CMD_SET_COMPUTE_ROOT_DESCRIPTOR_TABLE, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_set_gfx_table(
    ID3D12GraphicsCommandList7 *iface, UINT param, D3D12_GPU_DESCRIPTOR_HANDLE base) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetRootDescriptorTable c = { param, 0, base.ptr };
    mt4_cmd_write(&self->stream, MT4_CMD_SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_set_compute_const(
    ID3D12GraphicsCommandList7 *iface, UINT param, UINT data, UINT dst_off) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetRoot32BitConstants hdr = { param, 1, dst_off, 0 };
    mt4_cmd_write_tail(&self->stream, MT4_CMD_SET_COMPUTE_ROOT_32BIT_CONSTANTS, 0, &hdr, sizeof(hdr), &data, 4);
}

static void STDMETHODCALLTYPE cmdlist_set_gfx_const(
    ID3D12GraphicsCommandList7 *iface, UINT param, UINT data, UINT dst_off) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetRoot32BitConstants hdr = { param, 1, dst_off, 0 };
    mt4_cmd_write_tail(&self->stream, MT4_CMD_SET_GRAPHICS_ROOT_32BIT_CONSTANTS, 0, &hdr, sizeof(hdr), &data, 4);
}

static void STDMETHODCALLTYPE cmdlist_set_compute_consts(
    ID3D12GraphicsCommandList7 *iface, UINT param, UINT cnt, const void *data, UINT dst_off) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (cnt == 0 || !data) return;
    if ((uint64_t)cnt * 4ull > (uint64_t)UINT32_MAX - sizeof(Mt4CmdHeader) - sizeof(Mt4CmdSetRoot32BitConstants) - 7ull) return;
    Mt4CmdSetRoot32BitConstants hdr = { param, cnt, dst_off, 0 };
    mt4_cmd_write_tail(&self->stream, MT4_CMD_SET_COMPUTE_ROOT_32BIT_CONSTANTS, 0, &hdr, sizeof(hdr), data, cnt * 4);
}

static void STDMETHODCALLTYPE cmdlist_set_gfx_consts(
    ID3D12GraphicsCommandList7 *iface, UINT param, UINT cnt, const void *data, UINT dst_off) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (cnt == 0 || !data) return;
    if ((uint64_t)cnt * 4ull > (uint64_t)UINT32_MAX - sizeof(Mt4CmdHeader) - sizeof(Mt4CmdSetRoot32BitConstants) - 7ull) return;
    Mt4CmdSetRoot32BitConstants hdr = { param, cnt, dst_off, 0 };
    mt4_cmd_write_tail(&self->stream, MT4_CMD_SET_GRAPHICS_ROOT_32BIT_CONSTANTS, 0, &hdr, sizeof(hdr), data, cnt * 4);
}

static void STDMETHODCALLTYPE cmdlist_set_compute_cbv(
    ID3D12GraphicsCommandList7 *iface, UINT param, D3D12_GPU_VIRTUAL_ADDRESS addr) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetRootCbvSrvUav c = { param, 0, addr };
    mt4_cmd_write(&self->stream, MT4_CMD_SET_COMPUTE_ROOT_CBV_SRV_UAV, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_set_gfx_cbv(
    ID3D12GraphicsCommandList7 *iface, UINT param, D3D12_GPU_VIRTUAL_ADDRESS addr) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetRootCbvSrvUav c = { param, 0, addr };
    mt4_cmd_write(&self->stream, MT4_CMD_SET_GRAPHICS_ROOT_CBV_SRV_UAV, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_set_compute_srv(
    ID3D12GraphicsCommandList7 *iface, UINT param, D3D12_GPU_VIRTUAL_ADDRESS addr) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetRootCbvSrvUav c = { param, 1, addr };
    mt4_cmd_write(&self->stream, MT4_CMD_SET_COMPUTE_ROOT_CBV_SRV_UAV, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_set_gfx_srv(
    ID3D12GraphicsCommandList7 *iface, UINT param, D3D12_GPU_VIRTUAL_ADDRESS addr) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetRootCbvSrvUav c = { param, 1, addr };
    mt4_cmd_write(&self->stream, MT4_CMD_SET_GRAPHICS_ROOT_CBV_SRV_UAV, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_set_compute_uav(
    ID3D12GraphicsCommandList7 *iface, UINT param, D3D12_GPU_VIRTUAL_ADDRESS addr) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetRootCbvSrvUav c = { param, 2, addr };
    mt4_cmd_write(&self->stream, MT4_CMD_SET_COMPUTE_ROOT_CBV_SRV_UAV, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_set_gfx_uav(
    ID3D12GraphicsCommandList7 *iface, UINT param, D3D12_GPU_VIRTUAL_ADDRESS addr) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetRootCbvSrvUav c = { param, 2, addr };
    mt4_cmd_write(&self->stream, MT4_CMD_SET_GRAPHICS_ROOT_CBV_SRV_UAV, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_ia_set_index_buffer(
    ID3D12GraphicsCommandList7 *iface, const D3D12_INDEX_BUFFER_VIEW *view) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdIaSetIndexBuffer c;
    if (view) {
        c.gpu_va = view->BufferLocation;
        c.size_bytes = view->SizeInBytes;
        c.format = (uint32_t)view->Format;
    } else {
        memset(&c, 0, sizeof(c));
    }
    mt4_cmd_write(&self->stream, MT4_CMD_IA_SET_INDEX_BUFFER, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_ia_set_vertex_buffers(
    ID3D12GraphicsCommandList7 *iface, UINT start_slot, UINT count, const D3D12_VERTEX_BUFFER_VIEW *views) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (count == 0 || !views) return;
    if ((uint64_t)count * sizeof(Mt4VertexBufferViewWire) > (uint64_t)UINT32_MAX - sizeof(Mt4CmdHeader) - sizeof(Mt4CmdIaSetVertexBuffers) - 7ull) return;
    Mt4VertexBufferViewWire stack[16];
    Mt4VertexBufferViewWire *arr = stack;
    if (count > 16) {
        arr = (Mt4VertexBufferViewWire *)malloc(sizeof(Mt4VertexBufferViewWire) * count);
        if (!arr) return;
    }
    for (UINT i = 0; i < count; ++i) {
        arr[i].gpu_va = views[i].BufferLocation;
        arr[i].size_bytes = views[i].SizeInBytes;
        arr[i].stride_bytes = views[i].StrideInBytes;
    }
    Mt4CmdIaSetVertexBuffers hdr = { start_slot, count };
    mt4_cmd_write_tail(
        &self->stream, MT4_CMD_IA_SET_VERTEX_BUFFERS, 0, &hdr, sizeof(hdr),
        arr, (uint32_t)(sizeof(Mt4VertexBufferViewWire) * count));
    if (arr != stack) free(arr);
}

static void STDMETHODCALLTYPE cmdlist_so_set_targets(
    ID3D12GraphicsCommandList7 *iface, UINT start, UINT count, const D3D12_STREAM_OUTPUT_BUFFER_VIEW *views) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (start >= 4 || count == 0) return;
    Mt4CmdSoSetTargets c;
    memset(&c, 0, sizeof(c));
    c.start_slot = start;
    UINT n = count;
    if (start + n > 4) n = 4 - start;
    c.num_views = n;
    if (views) {
        for (UINT i = 0; i < n; ++i) {
            c.views[i].buffer_location = views[i].BufferLocation;
            c.views[i].size_in_bytes = views[i].SizeInBytes;
            c.views[i].buffer_filled_size_location = views[i].BufferFilledSizeLocation;
        }
    }
    mt4_cmd_write(&self->stream, MT4_CMD_SO_SET_TARGETS, 0, &c, sizeof(c));
}

static inline uint64_t snapshot_rtv_dsv_handle(uint64_t raw_ptr) {
    if (raw_ptr != 0) {
        uint64_t tag = *(const volatile uint64_t *)(uintptr_t)raw_ptr;
        if ((tag & (1ull << 63)) != 0) {
            return tag;
        }
    }
    return raw_ptr;
}

static void STDMETHODCALLTYPE cmdlist_om_set_render_targets(
    ID3D12GraphicsCommandList7 *iface,
    UINT rtv_count,
    const D3D12_CPU_DESCRIPTOR_HANDLE *rtvs,
    WINBOOL single_handle,
    const D3D12_CPU_DESCRIPTOR_HANDLE *dsv) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdOmSetRenderTargets c;
    memset(&c, 0, sizeof(c));
    UINT n = rtv_count > 8 ? 8 : rtv_count;
    c.num_rtvs = n;
    if (n > 0 && rtvs) {
        for (UINT i = 0; i < n; ++i) {
            uint64_t raw = single_handle
                ? (rtvs[0].ptr
                    ? ((uint64_t)rtvs[0].ptr + (uint64_t)i * (uint64_t)MT4_DESCRIPTOR_STRIDE)
                    : 0)
                : (uint64_t)rtvs[i].ptr;
            c.rtv_handles[i] = snapshot_rtv_dsv_handle(raw);
        }
    }
    if (dsv && dsv->ptr != 0) {
        c.has_dsv = 1;
        c.dsv_handle = snapshot_rtv_dsv_handle((uint64_t)dsv->ptr);
    }
    mt4_cmd_write(&self->stream, MT4_CMD_OM_SET_RENDER_TARGETS, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_clear_dsv(
    ID3D12GraphicsCommandList7 *iface, D3D12_CPU_DESCRIPTOR_HANDLE dsv,
    D3D12_CLEAR_FLAGS flags, FLOAT depth, UINT8 stencil, UINT rect_count, const D3D12_RECT *rects) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (self->in_render_pass) {
        self->recording_error = E_INVALIDARG;
        return;
    }
    if (dsv.ptr == 0) return;
    Mt4CmdClearDepthStencilView c;
    memset(&c, 0, sizeof(c));
    c.dsv_handle = snapshot_rtv_dsv_handle((uint64_t)dsv.ptr);
    c.flags = (uint32_t)flags;
    c.stencil = stencil;
    c.depth = depth;
    c.rect_count = rects ? rect_count : 0;
    if (c.rect_count > 0) {
        Mt4ScissorWire stack[16];
        Mt4ScissorWire *arr = stack;
        if (c.rect_count > 16) {
            arr = (Mt4ScissorWire *)malloc(sizeof(Mt4ScissorWire) * c.rect_count);
            if (!arr) return;
        }
        for (UINT i = 0; i < c.rect_count; ++i) {
            arr[i].left = rects[i].left;
            arr[i].top = rects[i].top;
            arr[i].right = rects[i].right;
            arr[i].bottom = rects[i].bottom;
        }
        mt4_cmd_write_tail(
            &self->stream, MT4_CMD_CLEAR_DEPTH_STENCIL_VIEW, 0,
            &c, sizeof(c), arr, (uint32_t)(sizeof(Mt4ScissorWire) * c.rect_count));
        if (arr != stack) free(arr);
    } else {
        mt4_cmd_write(&self->stream, MT4_CMD_CLEAR_DEPTH_STENCIL_VIEW, 0, &c, sizeof(c));
    }
}

static void STDMETHODCALLTYPE cmdlist_clear_rtv(
    ID3D12GraphicsCommandList7 *iface, D3D12_CPU_DESCRIPTOR_HANDLE rtv,
    const FLOAT color[4], UINT rect_count, const D3D12_RECT *rects) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (self->in_render_pass) {
        self->recording_error = E_INVALIDARG;
        return;
    }
    if (rtv.ptr == 0) return;
    Mt4CmdClearRenderTargetView c;
    memset(&c, 0, sizeof(c));
    c.rtv_handle = snapshot_rtv_dsv_handle((uint64_t)rtv.ptr);
    if (color) {
        memcpy(c.color, color, sizeof(c.color));
    }
    c.rect_count = rects ? rect_count : 0;
    if (c.rect_count > 0) {
        Mt4ScissorWire stack[16];
        Mt4ScissorWire *arr = stack;
        if (c.rect_count > 16) {
            arr = (Mt4ScissorWire *)malloc(sizeof(Mt4ScissorWire) * c.rect_count);
            if (!arr) return;
        }
        for (UINT i = 0; i < c.rect_count; ++i) {
            arr[i].left = rects[i].left;
            arr[i].top = rects[i].top;
            arr[i].right = rects[i].right;
            arr[i].bottom = rects[i].bottom;
        }
        mt4_cmd_write_tail(
            &self->stream, MT4_CMD_CLEAR_RENDER_TARGET_VIEW, 0,
            &c, sizeof(c), arr, (uint32_t)(sizeof(Mt4ScissorWire) * c.rect_count));
        if (arr != stack) free(arr);
    } else {
        mt4_cmd_write(&self->stream, MT4_CMD_CLEAR_RENDER_TARGET_VIEW, 0, &c, sizeof(c));
    }
}

static void STDMETHODCALLTYPE cmdlist_clear_uav_uint(
    ID3D12GraphicsCommandList7 *iface, D3D12_GPU_DESCRIPTOR_HANDLE gpu, D3D12_CPU_DESCRIPTOR_HANDLE cpu,
    ID3D12Resource *res, const UINT values[4], UINT rect_count, const D3D12_RECT *rects) {
    (void)gpu;
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    uint64_t rh = extract_mt4_handle((IUnknown *)res, MT4_OBJ_RESOURCE);
    if (!rh) return;
    Mt4CmdClearUnorderedAccessView hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.resource = rh;
    hdr.cpu_handle = (uint64_t)cpu.ptr;
    if (values) {
        hdr.values[0] = values[0];
        hdr.values[1] = values[1];
        hdr.values[2] = values[2];
        hdr.values[3] = values[3];
    }
    hdr.is_float = 0;
    hdr.num_rects = rects ? rect_count : 0;
    if (hdr.num_rects > 0) {
        Mt4ScissorWire stack[16];
        Mt4ScissorWire *arr = stack;
        if (hdr.num_rects > 16) {
            arr = (Mt4ScissorWire *)malloc(sizeof(Mt4ScissorWire) * hdr.num_rects);
            if (!arr) return;
        }
        for (UINT i = 0; i < hdr.num_rects; ++i) {
            arr[i].left = rects[i].left;
            arr[i].top = rects[i].top;
            arr[i].right = rects[i].right;
            arr[i].bottom = rects[i].bottom;
        }
        mt4_cmd_write_tail(
            &self->stream, MT4_CMD_CLEAR_UNORDERED_ACCESS_VIEW, 0,
            &hdr, sizeof(hdr), arr, (uint32_t)(sizeof(Mt4ScissorWire) * hdr.num_rects));
        if (arr != stack) free(arr);
    } else {
        mt4_cmd_write(&self->stream, MT4_CMD_CLEAR_UNORDERED_ACCESS_VIEW, 0, &hdr, sizeof(hdr));
    }
}
static void STDMETHODCALLTYPE cmdlist_clear_uav_float(
    ID3D12GraphicsCommandList7 *iface, D3D12_GPU_DESCRIPTOR_HANDLE gpu, D3D12_CPU_DESCRIPTOR_HANDLE cpu,
    ID3D12Resource *res, const float values[4], UINT rect_count, const D3D12_RECT *rects) {
    (void)gpu;
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    uint64_t rh = extract_mt4_handle((IUnknown *)res, MT4_OBJ_RESOURCE);
    if (!rh) return;
    Mt4CmdClearUnorderedAccessView hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.resource = rh;
    hdr.cpu_handle = (uint64_t)cpu.ptr;
    if (values) {
        memcpy(hdr.values, values, sizeof(hdr.values));
    }
    hdr.is_float = 1;
    hdr.num_rects = rects ? rect_count : 0;
    if (hdr.num_rects > 0) {
        Mt4ScissorWire stack[16];
        Mt4ScissorWire *arr = stack;
        if (hdr.num_rects > 16) {
            arr = (Mt4ScissorWire *)malloc(sizeof(Mt4ScissorWire) * hdr.num_rects);
            if (!arr) return;
        }
        for (UINT i = 0; i < hdr.num_rects; ++i) {
            arr[i].left = rects[i].left;
            arr[i].top = rects[i].top;
            arr[i].right = rects[i].right;
            arr[i].bottom = rects[i].bottom;
        }
        mt4_cmd_write_tail(
            &self->stream, MT4_CMD_CLEAR_UNORDERED_ACCESS_VIEW, 0,
            &hdr, sizeof(hdr), arr, (uint32_t)(sizeof(Mt4ScissorWire) * hdr.num_rects));
        if (arr != stack) free(arr);
    } else {
        mt4_cmd_write(&self->stream, MT4_CMD_CLEAR_UNORDERED_ACCESS_VIEW, 0, &hdr, sizeof(hdr));
    }
}
static void STDMETHODCALLTYPE cmdlist_discard_res(
    ID3D12GraphicsCommandList7 *iface, ID3D12Resource *res, const D3D12_DISCARD_REGION *reg) {
    (void)iface; (void)res; (void)reg;
}
static void STDMETHODCALLTYPE cmdlist_begin_query(
    ID3D12GraphicsCommandList7 *iface, ID3D12QueryHeap *q, D3D12_QUERY_TYPE t, UINT idx) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    uint64_t qh = extract_mt4_handle((IUnknown *)q, MT4_OBJ_QUERY_HEAP);
    if (!qh) return;
    Mt4CmdQueryOp c;
    c.query_heap = qh;
    c.query_type = (uint32_t)t;
    c.index = idx;
    mt4_cmd_write(&self->stream, MT4_CMD_BEGIN_QUERY, 0, &c, sizeof(c));
}
static void STDMETHODCALLTYPE cmdlist_end_query(
    ID3D12GraphicsCommandList7 *iface, ID3D12QueryHeap *q, D3D12_QUERY_TYPE t, UINT idx) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    uint64_t qh = extract_mt4_handle((IUnknown *)q, MT4_OBJ_QUERY_HEAP);
    if (!qh) return;
    Mt4CmdQueryOp c;
    c.query_heap = qh;
    c.query_type = (uint32_t)t;
    c.index = idx;
    mt4_cmd_write(&self->stream, MT4_CMD_END_QUERY, 0, &c, sizeof(c));
}
static void STDMETHODCALLTYPE cmdlist_resolve_query(
    ID3D12GraphicsCommandList7 *iface, ID3D12QueryHeap *q, D3D12_QUERY_TYPE t,
    UINT start, UINT count, ID3D12Resource *dst, UINT64 off) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    uint64_t qh = extract_mt4_handle((IUnknown *)q, MT4_OBJ_QUERY_HEAP);
    uint64_t dh = extract_mt4_handle((IUnknown *)dst, MT4_OBJ_RESOURCE);
    if (!qh || !dh) return;
    Mt4CmdResolveQueryData c;
    c.query_heap = qh;
    c.query_type = (uint32_t)t;
    c.start_index = start;
    c.count = count;
    c._pad = 0;
    c.dst_resource = dh;
    c.aligned_dst_offset = off;
    mt4_cmd_write(&self->stream, MT4_CMD_RESOLVE_QUERY_DATA, 0, &c, sizeof(c));
}
static void STDMETHODCALLTYPE cmdlist_set_predication(
    ID3D12GraphicsCommandList7 *iface, ID3D12Resource *buf, UINT64 off, D3D12_PREDICATION_OP op) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdSetPredication c;
    c.resource = buf ? extract_mt4_handle((IUnknown *)buf, MT4_OBJ_RESOURCE) : 0;
    c.offset = off;
    c.op = (uint32_t)op;
    c._pad = 0;
    mt4_cmd_write(&self->stream, MT4_CMD_SET_PREDICATION, 0, &c, sizeof(c));
}
static void STDMETHODCALLTYPE cmdlist_set_marker(
    ID3D12GraphicsCommandList7 *iface, UINT meta, const void *data, UINT sz) {
    (void)iface; (void)meta; (void)data; (void)sz;
}
static void STDMETHODCALLTYPE cmdlist_begin_event(
    ID3D12GraphicsCommandList7 *iface, UINT meta, const void *data, UINT sz) {
    (void)iface; (void)meta; (void)data; (void)sz;
}
static void STDMETHODCALLTYPE cmdlist_end_event(ID3D12GraphicsCommandList7 *iface) {
    (void)iface;
}

static void STDMETHODCALLTYPE cmdlist_execute_indirect(
    ID3D12GraphicsCommandList7 *iface, ID3D12CommandSignature *sig, UINT max_count,
    ID3D12Resource *arg_buf, UINT64 arg_off, ID3D12Resource *cnt_buf, UINT64 cnt_off) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    Mt4CmdExecuteIndirect c;
    c.cmd_sig_handle = extract_mt4_handle((IUnknown *)sig, MT4_OBJ_COMMAND_SIGNATURE);
    c.max_count = max_count;
    c._pad = 0;
    c.arg_buf = extract_mt4_handle((IUnknown *)arg_buf, MT4_OBJ_RESOURCE);
    c.arg_off = arg_off;
    c.count_buf = cnt_buf ? extract_mt4_handle((IUnknown *)cnt_buf, MT4_OBJ_RESOURCE) : 0;
    c.count_off = cnt_off;
    mt4_cmd_write(&self->stream, MT4_CMD_EXECUTE_INDIRECT, 0, &c, sizeof(c));
}

static void STDMETHODCALLTYPE cmdlist_atomic_copy_u32(
    ID3D12GraphicsCommandList7 *iface, ID3D12Resource *dst, UINT64 doff,
    ID3D12Resource *src, UINT64 soff, UINT cnt, ID3D12Resource *const *deps,
    const D3D12_SUBRESOURCE_RANGE_UINT64 *ranges) {
    (void)iface; (void)dst; (void)doff; (void)src; (void)soff; (void)cnt; (void)deps; (void)ranges;
}
static void STDMETHODCALLTYPE cmdlist_atomic_copy_u64(
    ID3D12GraphicsCommandList7 *iface, ID3D12Resource *dst, UINT64 doff,
    ID3D12Resource *src, UINT64 soff, UINT cnt, ID3D12Resource *const *deps,
    const D3D12_SUBRESOURCE_RANGE_UINT64 *ranges) {
    (void)iface; (void)dst; (void)doff; (void)src; (void)soff; (void)cnt; (void)deps; (void)ranges;
}
static void STDMETHODCALLTYPE cmdlist_om_set_depth_bounds(
    ID3D12GraphicsCommandList7 *iface, FLOAT min, FLOAT max) {
    (void)iface; (void)min; (void)max;
}
static void STDMETHODCALLTYPE cmdlist_set_sample_positions(
    ID3D12GraphicsCommandList7 *iface, UINT sc, UINT pc, D3D12_SAMPLE_POSITION *pos) {
    (void)iface; (void)sc; (void)pc; (void)pos;
}
static void STDMETHODCALLTYPE cmdlist_resolve_subresource_region(
    ID3D12GraphicsCommandList7 *iface, ID3D12Resource *dst, UINT dsub, UINT dx, UINT dy,
    ID3D12Resource *src, UINT ssub, D3D12_RECT *srect, DXGI_FORMAT fmt, D3D12_RESOLVE_MODE mode) {
    (void)dx; (void)dy; (void)srect; (void)mode;
    cmdlist_resolve_subresource(iface, dst, dsub, src, ssub, fmt);
}
static void STDMETHODCALLTYPE cmdlist_set_view_instance_mask(
    ID3D12GraphicsCommandList7 *iface, UINT mask) {
    (void)iface; (void)mask;
}
static void STDMETHODCALLTYPE cmdlist_write_buf_immediate(
    ID3D12GraphicsCommandList7 *iface, UINT count,
    const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER *params, const D3D12_WRITEBUFFERIMMEDIATE_MODE *modes) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (count == 0 || !params) return;
    Mt4CmdWriteBufferImmediate hdr;
    hdr.count = count;
    hdr._pad = 0;
    Mt4WriteBufferImmediateParamWire stack[32];
    Mt4WriteBufferImmediateParamWire *arr = stack;
    if (count > 32) {
        arr = (Mt4WriteBufferImmediateParamWire *)malloc(
            sizeof(Mt4WriteBufferImmediateParamWire) * count);
        if (!arr) return;
    }
    for (UINT i = 0; i < count; ++i) {
        uint32_t m = modes ? (uint32_t)modes[i] : 0u;
        if (m > 2u) {
            self->recording_error = E_INVALIDARG;
            if (arr != stack) free(arr);
            return;
        }
        arr[i].dest_gpu_va = params[i].Dest;
        arr[i].value = params[i].Value;
        arr[i].mode = m;
    }
    mt4_cmd_write_tail(
        &self->stream, MT4_CMD_WRITE_BUFFER_IMMEDIATE, 0,
        &hdr, sizeof(hdr), arr, (uint32_t)(sizeof(Mt4WriteBufferImmediateParamWire) * count));
    if (arr != stack) free(arr);
}
static void STDMETHODCALLTYPE cmdlist_set_prot_res_session(
    ID3D12GraphicsCommandList7 *iface, ID3D12ProtectedResourceSession *s) {
    (void)iface; (void)s;
}
static void STDMETHODCALLTYPE cmdlist_begin_render_pass(
    ID3D12GraphicsCommandList7 *iface, UINT rt_cnt,
    const D3D12_RENDER_PASS_RENDER_TARGET_DESC *rts,
    const D3D12_RENDER_PASS_DEPTH_STENCIL_DESC *ds, D3D12_RENDER_PASS_FLAGS flags) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    BOOL resuming = (flags & D3D12_RENDER_PASS_FLAG_RESUMING_PASS) != 0;
    if (self->in_render_pass) {
        self->recording_error = E_INVALIDARG;
        return;
    }
    self->rp_resolve_count = 0;
    enum {
        MT4_RP_BEGIN_PRESERVE_LOCAL_SRV = 5u,
        MT4_RP_BEGIN_PRESERVE_LOCAL_UAV = 6u,
    };
    D3D12_CPU_DESCRIPTOR_HANDLE rtvs[8];
    UINT n = rt_cnt > 8 ? 8 : rt_cnt;
    UINT out_n = 0;
    for (UINT i = 0; i < n; ++i) {
        if ((rts[i].BeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_NO_ACCESS &&
             rts[i].EndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_NO_ACCESS) ||
            (UINT)rts[i].BeginningAccess.Type == MT4_RP_BEGIN_PRESERVE_LOCAL_SRV ||
            (UINT)rts[i].BeginningAccess.Type == MT4_RP_BEGIN_PRESERVE_LOCAL_UAV) {
            continue;
        }
        rtvs[out_n++] = rts[i].cpuDescriptor;
        if (!resuming &&
            rts[i].BeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR) {
            cmdlist_clear_rtv(iface, rts[i].cpuDescriptor,
                rts[i].BeginningAccess.Clear.ClearValue.Color, 0, NULL);
        }
        if (rts[i].EndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE) {
            const D3D12_RENDER_PASS_ENDING_ACCESS_RESOLVE_PARAMETERS *rp =
                &rts[i].EndingAccess.Resolve;
            uint64_t sh = extract_mt4_handle((IUnknown *)rp->pSrcResource, MT4_OBJ_RESOURCE);
            uint64_t dh = extract_mt4_handle((IUnknown *)rp->pDstResource, MT4_OBJ_RESOURCE);
            if (sh && dh && rp->pSubresourceParameters) {
                for (UINT k = 0; k < rp->SubresourceCount && self->rp_resolve_count < 16; ++k) {
                    Mt4RenderPassResolveItem *it = &self->rp_resolves[self->rp_resolve_count++];
                    it->src_res = sh;
                    it->dst_res = dh;
                    it->src_sub = rp->pSubresourceParameters[k].SrcSubresource;
                    it->dst_sub = rp->pSubresourceParameters[k].DstSubresource;
                    it->fmt = rp->Format;
                }
            }
        }
    }
    D3D12_CPU_DESCRIPTOR_HANDLE dsv = {0};
    BOOL bind_dsv = FALSE;
    if (ds) {
        BOOL depth_no =
            ds->DepthBeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_NO_ACCESS &&
            ds->DepthEndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_NO_ACCESS;
        BOOL stencil_no =
            ds->StencilBeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_NO_ACCESS &&
            ds->StencilEndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_NO_ACCESS;
        if (!depth_no || !stencil_no) {
            bind_dsv = TRUE;
            dsv = ds->cpuDescriptor;
            D3D12_CLEAR_FLAGS cf = 0;
            FLOAT dval = 1.0f;
            UINT8 sval = 0;
            if (!resuming &&
                ds->DepthBeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR) {
                cf |= D3D12_CLEAR_FLAG_DEPTH;
                dval = ds->DepthBeginningAccess.Clear.ClearValue.DepthStencil.Depth;
            }
            if (!resuming &&
                ds->StencilBeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR) {
                cf |= D3D12_CLEAR_FLAG_STENCIL;
                sval = ds->StencilBeginningAccess.Clear.ClearValue.DepthStencil.Stencil;
            }
            if (cf != 0) {
                cmdlist_clear_dsv(iface, dsv, cf, dval, sval, 0, NULL);
            }
            if (ds->DepthEndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE) {
                const D3D12_RENDER_PASS_ENDING_ACCESS_RESOLVE_PARAMETERS *rp =
                    &ds->DepthEndingAccess.Resolve;
                uint64_t sh = extract_mt4_handle((IUnknown *)rp->pSrcResource, MT4_OBJ_RESOURCE);
                uint64_t dh = extract_mt4_handle((IUnknown *)rp->pDstResource, MT4_OBJ_RESOURCE);
                if (sh && dh && rp->pSubresourceParameters) {
                    for (UINT k = 0; k < rp->SubresourceCount && self->rp_resolve_count < 16; ++k) {
                        Mt4RenderPassResolveItem *it = &self->rp_resolves[self->rp_resolve_count++];
                        it->src_res = sh;
                        it->dst_res = dh;
                        it->src_sub = rp->pSubresourceParameters[k].SrcSubresource;
                        it->dst_sub = rp->pSubresourceParameters[k].DstSubresource;
                        it->fmt = rp->Format;
                    }
                }
            }
        }
    }
    cmdlist_om_set_render_targets(iface, out_n, out_n > 0 ? rtvs : NULL, FALSE, bind_dsv ? &dsv : NULL);
    self->in_render_pass = TRUE;
}
static void STDMETHODCALLTYPE cmdlist_end_render_pass(ID3D12GraphicsCommandList7 *iface) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (!self->in_render_pass) {
        self->recording_error = E_INVALIDARG;
        return;
    }
    self->in_render_pass = FALSE;
    mt4_cmd_write(&self->stream, MT4_CMD_END_RENDER_PASS, 0, NULL, 0);
    cmdlist_om_set_render_targets(iface, 0, NULL, FALSE, NULL);
    for (UINT i = 0; i < self->rp_resolve_count; ++i) {
        Mt4CmdResolveSubresource c;
        c.dst = self->rp_resolves[i].dst_res;
        c.src = self->rp_resolves[i].src_res;
        c.dst_subresource = self->rp_resolves[i].dst_sub;
        c.src_subresource = self->rp_resolves[i].src_sub;
        c.format = (uint32_t)self->rp_resolves[i].fmt;
        c._pad = 0;
        mt4_cmd_write(&self->stream, MT4_CMD_RESOLVE_SUBRESOURCE, 0, &c, sizeof(c));
    }
    self->rp_resolve_count = 0;
}
static void STDMETHODCALLTYPE cmdlist_init_meta_cmd(
    ID3D12GraphicsCommandList7 *iface, ID3D12MetaCommand *mc, const void *d, SIZE_T sz) {
    (void)iface; (void)mc; (void)d; (void)sz;
}
static void STDMETHODCALLTYPE cmdlist_exec_meta_cmd(
    ID3D12GraphicsCommandList7 *iface, ID3D12MetaCommand *mc, const void *d, SIZE_T sz) {
    (void)iface; (void)mc; (void)d; (void)sz;
}
static void STDMETHODCALLTYPE cmdlist_build_rt_as(
    ID3D12GraphicsCommandList7 *iface, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC *d,
    UINT cnt, const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC *info) {
    (void)iface; (void)d; (void)cnt; (void)info;
}
static void STDMETHODCALLTYPE cmdlist_emit_rt_as_post(
    ID3D12GraphicsCommandList7 *iface, const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC *d,
    UINT cnt, const D3D12_GPU_VIRTUAL_ADDRESS *addrs) {
    (void)iface; (void)d; (void)cnt; (void)addrs;
}
static void STDMETHODCALLTYPE cmdlist_copy_rt_as(
    ID3D12GraphicsCommandList7 *iface, D3D12_GPU_VIRTUAL_ADDRESS dst,
    D3D12_GPU_VIRTUAL_ADDRESS src, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE mode) {
    (void)iface; (void)dst; (void)src; (void)mode;
}
static void STDMETHODCALLTYPE cmdlist_set_pso1(
    ID3D12GraphicsCommandList7 *iface, ID3D12StateObject *so) {
    (void)iface; (void)so;
}
static void STDMETHODCALLTYPE cmdlist_dispatch_rays(
    ID3D12GraphicsCommandList7 *iface, const D3D12_DISPATCH_RAYS_DESC *d) {
    (void)iface; (void)d;
}
static void STDMETHODCALLTYPE cmdlist_rs_set_shading_rate(
    ID3D12GraphicsCommandList7 *iface, D3D12_SHADING_RATE r, const D3D12_SHADING_RATE_COMBINER *c) {
    (void)iface; (void)r; (void)c;
}
static void STDMETHODCALLTYPE cmdlist_rs_set_shading_rate_img(
    ID3D12GraphicsCommandList7 *iface, ID3D12Resource *img) {
    (void)iface; (void)img;
}
static void STDMETHODCALLTYPE cmdlist_dispatch_mesh(
    ID3D12GraphicsCommandList7 *iface, UINT x, UINT y, UINT z) {
    (void)iface; (void)x; (void)y; (void)z;
}

static void STDMETHODCALLTYPE cmdlist_barrier(
    ID3D12GraphicsCommandList7 *iface, UINT32 num_groups, const D3D12_BARRIER_GROUP *groups) {
    Mt4D3D12CommandList *self = (Mt4D3D12CommandList *)iface;
    if (num_groups == 0 || !groups) return;

    uint64_t payload_bytes64 = sizeof(Mt4CmdEnhancedBarrier);
    for (UINT32 g = 0; g < num_groups; ++g) {
        payload_bytes64 += sizeof(Mt4EnhancedBarrierGroupWire);
        UINT32 nb = groups[g].NumBarriers;
        if (groups[g].Type == D3D12_BARRIER_TYPE_GLOBAL) {
            if (nb > 0 && !groups[g].pGlobalBarriers) return;
            payload_bytes64 += (uint64_t)nb * sizeof(Mt4GlobalBarrierWire);
        } else if (groups[g].Type == D3D12_BARRIER_TYPE_TEXTURE) {
            if (nb > 0 && !groups[g].pTextureBarriers) return;
            payload_bytes64 += (uint64_t)nb * sizeof(Mt4TextureBarrierWire);
        } else if (groups[g].Type == D3D12_BARRIER_TYPE_BUFFER) {
            if (nb > 0 && !groups[g].pBufferBarriers) return;
            payload_bytes64 += (uint64_t)nb * sizeof(Mt4BufferBarrierWire);
        }
        if (payload_bytes64 > (uint64_t)UINT32_MAX - sizeof(Mt4CmdHeader) - 7ull) {
            return;
        }
    }

    uint64_t raw_len64 = (uint64_t)sizeof(Mt4CmdHeader) + payload_bytes64;
    uint64_t aligned_len64 = (raw_len64 + 7ull) & ~7ull;
    if (aligned_len64 > (uint64_t)UINT32_MAX) {
        return;
    }
    uint32_t raw_len = (uint32_t)raw_len64;
    uint32_t aligned_len = (uint32_t)aligned_len64;
    uint8_t *dst = mt4_cmd_alloc_bytes(&self->stream, aligned_len);
    if (!dst) return;

    Mt4CmdHeader hdr = { MT4_CMD_ENHANCED_BARRIER, 0, aligned_len };
    memcpy(dst, &hdr, sizeof(hdr));
    uint8_t *p = dst + sizeof(hdr);

    Mt4CmdEnhancedBarrier eb = { num_groups, 0 };
    memcpy(p, &eb, sizeof(eb));
    p += sizeof(eb);

    for (UINT32 g = 0; g < num_groups; ++g) {
        Mt4EnhancedBarrierGroupWire gw = { (uint32_t)groups[g].Type, groups[g].NumBarriers };
        memcpy(p, &gw, sizeof(gw));
        p += sizeof(gw);

        if (groups[g].Type == D3D12_BARRIER_TYPE_GLOBAL) {
            for (UINT32 i = 0; i < groups[g].NumBarriers; ++i) {
                const D3D12_GLOBAL_BARRIER *gb = &groups[g].pGlobalBarriers[i];
                Mt4GlobalBarrierWire w = {
                    (uint32_t)gb->SyncBefore, (uint32_t)gb->SyncAfter,
                    (uint32_t)gb->AccessBefore, (uint32_t)gb->AccessAfter,
                };
                memcpy(p, &w, sizeof(w));
                p += sizeof(w);
            }
        } else if (groups[g].Type == D3D12_BARRIER_TYPE_TEXTURE) {
            for (UINT32 i = 0; i < groups[g].NumBarriers; ++i) {
                const D3D12_TEXTURE_BARRIER *tb = &groups[g].pTextureBarriers[i];
                Mt4TextureBarrierWire w;
                memset(&w, 0, sizeof(w));
                w.sync_before = (uint32_t)tb->SyncBefore;
                w.sync_after = (uint32_t)tb->SyncAfter;
                w.access_before = (uint32_t)tb->AccessBefore;
                w.access_after = (uint32_t)tb->AccessAfter;
                w.layout_before = (uint32_t)tb->LayoutBefore;
                w.layout_after = (uint32_t)tb->LayoutAfter;
                w.resource = extract_mt4_handle((IUnknown *)tb->pResource, MT4_OBJ_RESOURCE);
                w.first_mip = tb->Subresources.IndexOrFirstMipLevel;
                w.num_mips = tb->Subresources.NumMipLevels;
                w.first_slice = tb->Subresources.FirstArraySlice;
                w.num_slices = tb->Subresources.NumArraySlices;
                w.first_plane = tb->Subresources.FirstPlane;
                w.num_planes = tb->Subresources.NumPlanes;
                w.flags = (uint32_t)tb->Flags;
                memcpy(p, &w, sizeof(w));
                p += sizeof(w);
            }
        } else if (groups[g].Type == D3D12_BARRIER_TYPE_BUFFER) {
            for (UINT32 i = 0; i < groups[g].NumBarriers; ++i) {
                const D3D12_BUFFER_BARRIER *bb = &groups[g].pBufferBarriers[i];
                Mt4BufferBarrierWire w = {
                    (uint32_t)bb->SyncBefore, (uint32_t)bb->SyncAfter,
                    (uint32_t)bb->AccessBefore, (uint32_t)bb->AccessAfter,
                    extract_mt4_handle((IUnknown *)bb->pResource, MT4_OBJ_RESOURCE),
                    bb->Offset, bb->Size,
                };
                memcpy(p, &w, sizeof(w));
                p += sizeof(w);
            }
        }
    }
    if (aligned_len > raw_len) {
        memset(dst + raw_len, 0, aligned_len - raw_len);
    }
}

static void STDMETHODCALLTYPE cmdlist_om_set_front_and_back_stencil_ref(
    ID3D12GraphicsCommandList7 *iface, UINT front_ref, UINT back_ref) {
    (void)back_ref;
    cmdlist_om_set_stencil_ref(iface, front_ref);
}

static const Mt4D3D12GraphicsCommandList8Vtbl g_cmdlist_vtbl_ext = {
    {
    cmdlist_qi, cmdlist_addref, cmdlist_release,
    cmdlist_get_priv, cmdlist_set_priv, cmdlist_set_priv_iface, cmdlist_set_name,
    cmdlist_get_device,
    cmdlist_get_type,
    cmdlist_close,
    cmdlist_reset,
    cmdlist_clear_state,
    cmdlist_draw_instanced,
    cmdlist_draw_indexed_instanced,
    cmdlist_dispatch,
    cmdlist_copy_buffer_region,
    cmdlist_copy_texture_region,
    cmdlist_copy_resource,
    cmdlist_copy_tiles,
    cmdlist_resolve_subresource,
    cmdlist_ia_set_topology,
    cmdlist_rs_set_viewports,
    cmdlist_rs_set_scissors,
    cmdlist_om_set_blend_factor,
    cmdlist_om_set_stencil_ref,
    cmdlist_set_pipeline_state,
    cmdlist_resource_barrier,
    cmdlist_execute_bundle,
    cmdlist_set_descriptor_heaps,
    cmdlist_set_compute_rs,
    cmdlist_set_gfx_rs,
    cmdlist_set_compute_table,
    cmdlist_set_gfx_table,
    cmdlist_set_compute_const,
    cmdlist_set_gfx_const,
    cmdlist_set_compute_consts,
    cmdlist_set_gfx_consts,
    cmdlist_set_compute_cbv,
    cmdlist_set_gfx_cbv,
    cmdlist_set_compute_srv,
    cmdlist_set_gfx_srv,
    cmdlist_set_compute_uav,
    cmdlist_set_gfx_uav,
    cmdlist_ia_set_index_buffer,
    cmdlist_ia_set_vertex_buffers,
    cmdlist_so_set_targets,
    cmdlist_om_set_render_targets,
    cmdlist_clear_dsv,
    cmdlist_clear_rtv,
    cmdlist_clear_uav_uint,
    cmdlist_clear_uav_float,
    cmdlist_discard_res,
    cmdlist_begin_query,
    cmdlist_end_query,
    cmdlist_resolve_query,
    cmdlist_set_predication,
    cmdlist_set_marker,
    cmdlist_begin_event,
    cmdlist_end_event,
    cmdlist_execute_indirect,
    cmdlist_atomic_copy_u32,
    cmdlist_atomic_copy_u64,
    cmdlist_om_set_depth_bounds,
    cmdlist_set_sample_positions,
    cmdlist_resolve_subresource_region,
    cmdlist_set_view_instance_mask,
    cmdlist_write_buf_immediate,
    cmdlist_set_prot_res_session,
    cmdlist_begin_render_pass,
    cmdlist_end_render_pass,
    cmdlist_init_meta_cmd,
    cmdlist_exec_meta_cmd,
    cmdlist_build_rt_as,
    cmdlist_emit_rt_as_post,
    cmdlist_copy_rt_as,
    cmdlist_set_pso1,
    cmdlist_dispatch_rays,
    cmdlist_rs_set_shading_rate,
    cmdlist_rs_set_shading_rate_img,
    cmdlist_dispatch_mesh,
    cmdlist_barrier,
    },
    cmdlist_om_set_front_and_back_stencil_ref,
};

/* ============================================================================
 * IMt4Object shim implementation
 * ============================================================================ */

static HRESULT STDMETHODCALLTYPE mt4shim_qi(IMt4Object *iface, REFIID riid, void **ppv) {
    Mt4ComObjShim *shim = (Mt4ComObjShim *)iface;
    IUnknown *parent = (IUnknown *)shim->parent;
    return parent->lpVtbl->QueryInterface(parent, riid, ppv);
}

static ULONG STDMETHODCALLTYPE mt4shim_addref(IMt4Object *iface) {
    Mt4ComObjShim *shim = (Mt4ComObjShim *)iface;
    IUnknown *parent = (IUnknown *)shim->parent;
    return parent->lpVtbl->AddRef(parent);
}

static ULONG STDMETHODCALLTYPE mt4shim_release(IMt4Object *iface) {
    Mt4ComObjShim *shim = (Mt4ComObjShim *)iface;
    IUnknown *parent = (IUnknown *)shim->parent;
    return parent->lpVtbl->Release(parent);
}

static HRESULT STDMETHODCALLTYPE mt4shim_get_handle(
    IMt4Object *iface, uint64_t *out_handle, uint32_t *out_kind) {
    Mt4ComObjShim *shim = (Mt4ComObjShim *)iface;
    if (!out_handle || !out_kind) return E_INVALIDARG;
    *out_kind = shim->kind;
    switch (shim->kind) {
        case MT4_OBJ_COMMAND_QUEUE:
            *out_handle = ((Mt4D3D12CommandQueue *)shim->parent)->handle;
            return S_OK;
        case MT4_OBJ_COMMAND_ALLOCATOR:
            *out_handle = ((Mt4D3D12CommandAllocator *)shim->parent)->handle;
            return S_OK;
        case MT4_OBJ_COMMAND_LIST:
            *out_handle = ((Mt4D3D12CommandList *)shim->parent)->handle;
            return S_OK;
        case MT4_OBJ_RESOURCE:
            *out_handle = ((Mt4D3D12Resource *)shim->parent)->handle;
            return S_OK;
        case MT4_OBJ_DESCRIPTOR_HEAP:
            *out_handle = ((Mt4D3D12DescriptorHeap *)shim->parent)->handle;
            return S_OK;
        case MT4_OBJ_ROOT_SIGNATURE:
            *out_handle = ((Mt4D3D12RootSignature *)shim->parent)->handle;
            return S_OK;
        case MT4_OBJ_PIPELINE_STATE:
            *out_handle = ((Mt4D3D12PipelineState *)shim->parent)->handle;
            return S_OK;
        case MT4_OBJ_FENCE:
            *out_handle = ((Mt4D3D12Fence *)shim->parent)->handle;
            return S_OK;
        case MT4_OBJ_HEAP:
            *out_handle = ((Mt4D3D12Heap *)shim->parent)->handle;
            return S_OK;
        case MT4_OBJ_COMMAND_SIGNATURE:
            *out_handle = ((Mt4D3D12CommandSignature *)shim->parent)->handle;
            return S_OK;
        case MT4_OBJ_QUERY_HEAP:
            *out_handle = ((Mt4D3D12QueryHeap *)shim->parent)->handle;
            return S_OK;
        default:
            *out_handle = 0;
            return E_FAIL;
    }
}

static HRESULT STDMETHODCALLTYPE mt4shim_wrap_resource(
    IMt4Object *iface,
    uint64_t handle,
    const D3D12_RESOURCE_DESC *desc,
    IUnknown *owner_keepalive,
    REFIID riid,
    void **ppv)
{
    Mt4ComObjShim *shim = (Mt4ComObjShim *)iface;
    if (shim->kind != MT4_OBJ_COMMAND_QUEUE || !desc || !ppv) return E_INVALIDARG;
    Mt4D3D12CommandQueue *q = (Mt4D3D12CommandQueue *)shim->parent;
    return create_resource_wrapper(
        q->device, handle, desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE,
        0, 0, FALSE, owner_keepalive, riid, ppv);
}

static const IMt4ObjectVtbl g_mt4_shim_vtbl = {
    mt4shim_qi,
    mt4shim_addref,
    mt4shim_release,
    mt4shim_get_handle,
    mt4shim_wrap_resource,
};

static void init_mt4_shim(Mt4ComObjShim *shim, void *parent, uint32_t kind) {
    shim->lpVtbl = &g_mt4_shim_vtbl;
    shim->parent = parent;
    shim->kind = kind;
}

/* ============================================================================
 * ID3D12Heap1
 * ============================================================================ */

/* ============================================================================
 * ID3D12Heap1
 * ============================================================================ */

static HRESULT STDMETHODCALLTYPE heap_qi(ID3D12Heap1 *iface, REFIID riid, void **ppv) {
    Mt4D3D12Heap *self = (Mt4D3D12Heap *)iface;
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Object) ||
        IsEqualIID(riid, &IID_ID3D12DeviceChild) ||
        IsEqualIID(riid, &IID_ID3D12Pageable) ||
        IsEqualIID(riid, &IID_ID3D12Heap) ||
        IsEqualIID(riid, &IID_ID3D12Heap1)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IMt4Object)) {
        *ppv = &self->mt4;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE heap_addref(ID3D12Heap1 *iface) {
    Mt4D3D12Heap *self = (Mt4D3D12Heap *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE heap_release(ID3D12Heap1 *iface) {
    Mt4D3D12Heap *self = (Mt4D3D12Heap *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        mt4_priv_destroy(&self->priv);
        mt4_destroy_handle(self->handle, MT4_OBJ_HEAP);
        if (self->device) ((ID3D12Device *)self->device)->lpVtbl->Release((ID3D12Device *)self->device);
        free(self);
    }
    return rc;
}

MT4_IMPL_PRIV_METHODS(heap, ID3D12Heap1, Mt4D3D12Heap)
static HRESULT STDMETHODCALLTYPE heap_get_device(
    ID3D12Heap1 *iface, REFIID riid, void **device) {
    Mt4D3D12Heap *self = (Mt4D3D12Heap *)iface;
    if (!self->device) return E_FAIL;
    return ((ID3D12Device *)self->device)->lpVtbl->QueryInterface(
        (ID3D12Device *)self->device, riid, device);
}
static D3D12_HEAP_DESC *STDMETHODCALLTYPE heap_get_desc(
    ID3D12Heap1 *iface, D3D12_HEAP_DESC *__ret) {
    Mt4D3D12Heap *self = (Mt4D3D12Heap *)iface;
    *__ret = self->desc;
    return __ret;
}
static HRESULT STDMETHODCALLTYPE heap_get_prot_session(
    ID3D12Heap1 *iface, REFIID riid, void **session) {
    (void)iface; (void)riid;
    if (session) *session = NULL;
    return E_NOTIMPL;
}

static const ID3D12Heap1Vtbl g_heap_vtbl = {
    heap_qi, heap_addref, heap_release,
    heap_get_priv, heap_set_priv, heap_set_priv_iface, heap_set_name,
    heap_get_device,
    heap_get_desc,
    heap_get_prot_session,
};

/* ============================================================================
 * ID3D12CommandSignature
 * ============================================================================ */

static HRESULT STDMETHODCALLTYPE cmdsig_qi(
    ID3D12CommandSignature *iface, REFIID riid, void **ppv) {
    Mt4D3D12CommandSignature *self = (Mt4D3D12CommandSignature *)iface;
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Object) ||
        IsEqualIID(riid, &IID_ID3D12DeviceChild) ||
        IsEqualIID(riid, &IID_ID3D12Pageable) ||
        IsEqualIID(riid, &IID_ID3D12CommandSignature)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IMt4Object)) {
        *ppv = &self->mt4;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE cmdsig_addref(ID3D12CommandSignature *iface) {
    Mt4D3D12CommandSignature *self = (Mt4D3D12CommandSignature *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE cmdsig_release(ID3D12CommandSignature *iface) {
    Mt4D3D12CommandSignature *self = (Mt4D3D12CommandSignature *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        mt4_priv_destroy(&self->priv);
        mt4_destroy_handle(self->handle, MT4_OBJ_COMMAND_SIGNATURE);
        if (self->device) ((ID3D12Device *)self->device)->lpVtbl->Release((ID3D12Device *)self->device);
        free(self);
    }
    return rc;
}

MT4_IMPL_PRIV_METHODS(cmdsig, ID3D12CommandSignature, Mt4D3D12CommandSignature)
static HRESULT STDMETHODCALLTYPE cmdsig_get_device(
    ID3D12CommandSignature *iface, REFIID riid, void **device) {
    Mt4D3D12CommandSignature *self = (Mt4D3D12CommandSignature *)iface;
    if (!self->device) return E_FAIL;
    return ((ID3D12Device *)self->device)->lpVtbl->QueryInterface(
        (ID3D12Device *)self->device, riid, device);
}

static const ID3D12CommandSignatureVtbl g_cmdsig_vtbl = {
    cmdsig_qi, cmdsig_addref, cmdsig_release,
    cmdsig_get_priv, cmdsig_set_priv, cmdsig_set_priv_iface, cmdsig_set_name,
    cmdsig_get_device,
};

/* ============================================================================
 * ID3D12QueryHeap
 * ============================================================================ */

static HRESULT STDMETHODCALLTYPE qheap_qi(ID3D12QueryHeap *iface, REFIID riid, void **ppv) {
    Mt4D3D12QueryHeap *self = (Mt4D3D12QueryHeap *)iface;
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Object) ||
        IsEqualIID(riid, &IID_ID3D12DeviceChild) ||
        IsEqualIID(riid, &IID_ID3D12Pageable) ||
        IsEqualIID(riid, &IID_ID3D12QueryHeap)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IMt4Object)) {
        *ppv = &self->mt4;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE qheap_addref(ID3D12QueryHeap *iface) {
    Mt4D3D12QueryHeap *self = (Mt4D3D12QueryHeap *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE qheap_release(ID3D12QueryHeap *iface) {
    Mt4D3D12QueryHeap *self = (Mt4D3D12QueryHeap *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        mt4_priv_destroy(&self->priv);
        mt4_destroy_handle(self->handle, MT4_OBJ_QUERY_HEAP);
        if (self->device) ((ID3D12Device *)self->device)->lpVtbl->Release((ID3D12Device *)self->device);
        free(self);
    }
    return rc;
}

MT4_IMPL_PRIV_METHODS(qheap, ID3D12QueryHeap, Mt4D3D12QueryHeap)
static HRESULT STDMETHODCALLTYPE qheap_get_device(
    ID3D12QueryHeap *iface, REFIID riid, void **device) {
    Mt4D3D12QueryHeap *self = (Mt4D3D12QueryHeap *)iface;
    if (!self->device) return E_FAIL;
    return ((ID3D12Device *)self->device)->lpVtbl->QueryInterface(
        (ID3D12Device *)self->device, riid, device);
}

static const ID3D12QueryHeapVtbl g_qheap_vtbl = {
    qheap_qi, qheap_addref, qheap_release,
    qheap_get_priv, qheap_set_priv, qheap_set_priv_iface, qheap_set_name,
    qheap_get_device,
};

/* ============================================================================
 * ID3D12Device10 (covers ID3D12Device..ID3D12Device10)
 * ============================================================================ */

static HRESULT create_resource_wrapper(
    Mt4D3D12Device *device,
    uint64_t handle,
    const D3D12_RESOURCE_DESC *desc,
    D3D12_HEAP_TYPE heap_type,
    D3D12_HEAP_FLAGS heap_flags,
    uint64_t gpu_va,
    uint64_t cpu_ptr,
    BOOL owns_handle,
    IUnknown *owner_keepalive,
    REFIID riid,
    void **ppv)
{
    Mt4D3D12Resource *r = (Mt4D3D12Resource *)calloc(1, sizeof(Mt4D3D12Resource));
    if (!r) return E_OUTOFMEMORY;
    r->lpVtbl = &g_res_vtbl;
    init_mt4_shim(&r->mt4, r, MT4_OBJ_RESOURCE);
    r->refcount = 1;
    r->handle = handle;
    r->device = device;
    if (device) ((ID3D12Device *)device)->lpVtbl->AddRef((ID3D12Device *)device);
    r->desc = *desc;
    if (r->desc.SampleDesc.Count == 0) {
        r->desc.SampleDesc.Count = 1;
    }
    if (r->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        if (r->desc.MipLevels == 0) r->desc.MipLevels = 1;
        if (r->desc.Alignment == 0) r->desc.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    } else {
        if (r->desc.MipLevels == 0) {
            UINT64 max_dim = r->desc.Width;
            if (r->desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D && r->desc.Height > max_dim) {
                max_dim = r->desc.Height;
            }
            if (r->desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && r->desc.DepthOrArraySize > max_dim) {
                max_dim = r->desc.DepthOrArraySize;
            }
            UINT16 mips = 1;
            if (r->desc.SampleDesc.Count <= 1) {
                while (max_dim > 1) {
                    max_dim >>= 1;
                    mips++;
                }
            }
            r->desc.MipLevels = mips;
        }
        if (r->desc.Alignment == 0) {
            r->desc.Alignment = (r->desc.SampleDesc.Count > 1)
                ? D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT
                : D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        }
    }
    r->heap_type = heap_type;
    r->heap_flags = heap_flags;
    r->gpu_va = gpu_va;
    r->cpu_ptr = cpu_ptr;
    r->owns_handle = owns_handle;
    r->owner_keepalive = owner_keepalive;
    if (owner_keepalive) owner_keepalive->lpVtbl->AddRef(owner_keepalive);

    HRESULT hr = ((ID3D12Resource *)r)->lpVtbl->QueryInterface((ID3D12Resource *)r, riid, ppv);
    ((ID3D12Resource *)r)->lpVtbl->Release((ID3D12Resource *)r);
    return hr;
}

static HRESULT STDMETHODCALLTYPE dev_qi(ID3D12Device10 *iface, REFIID riid, void **ppv) {
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Object) ||
        IsEqualIID(riid, &IID_ID3D12Device) ||
        IsEqualIID(riid, &IID_ID3D12Device1) ||
        IsEqualIID(riid, &IID_ID3D12Device2) ||
        IsEqualIID(riid, &IID_ID3D12Device3) ||
        IsEqualIID(riid, &IID_ID3D12Device4) ||
        IsEqualIID(riid, &IID_ID3D12Device5) ||
        IsEqualIID(riid, &IID_ID3D12Device6) ||
        IsEqualIID(riid, &IID_ID3D12Device7) ||
        IsEqualIID(riid, &IID_ID3D12Device8) ||
        IsEqualIID(riid, &IID_ID3D12Device9) ||
        IsEqualIID(riid, &IID_ID3D12Device10)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE dev_addref(ID3D12Device10 *iface) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    return mt4_ref_inc(&self->refcount);
}

static ULONG STDMETHODCALLTYPE dev_release(ID3D12Device10 *iface) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) {
        mt4_priv_destroy(&self->priv);
        mt4_destroy_handle(self->handle, MT4_OBJ_DEVICE);
        free(self);
    }
    return rc;
}

MT4_IMPL_PRIV_METHODS(dev, ID3D12Device10, Mt4D3D12Device)

static UINT STDMETHODCALLTYPE dev_get_node_count(ID3D12Device10 *iface) {
    (void)iface;
    return 1;
}

static HRESULT STDMETHODCALLTYPE dev_create_command_queue(
    ID3D12Device10 *iface, const D3D12_COMMAND_QUEUE_DESC *desc, REFIID riid, void **ppv) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!desc) return E_INVALIDARG;
    if (ppv) *ppv = NULL;
    if (self->removed_reason != S_OK) return DXGI_ERROR_DEVICE_REMOVED;
    if (desc->Type != D3D12_COMMAND_LIST_TYPE_DIRECT &&
        desc->Type != D3D12_COMMAND_LIST_TYPE_COMPUTE &&
        desc->Type != D3D12_COMMAND_LIST_TYPE_COPY) {
        return E_INVALIDARG;
    }
    if (desc->NodeMask > 1u) {
        return E_INVALIDARG;
    }
    if (!ppv) return S_FALSE;
    Mt4UnixCreateCommandQueueArgs args;
    args.device = self->handle;
    args.queue_type = (uint32_t)desc->Type;
    args.priority = desc->Priority;
    args.flags = (uint32_t)desc->Flags;
    args.node_mask = desc->NodeMask ? desc->NodeMask : 1u;
    args.out_queue = 0;
    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_COMMAND_QUEUE, &args);
    if (FAILED(hr)) return hr;

    Mt4D3D12CommandQueue *q = (Mt4D3D12CommandQueue *)calloc(1, sizeof(Mt4D3D12CommandQueue));
    if (!q) {
        mt4_destroy_handle(args.out_queue, MT4_OBJ_COMMAND_QUEUE);
        return E_OUTOFMEMORY;
    }
    q->lpVtbl = &g_queue_vtbl;
    init_mt4_shim(&q->mt4, q, MT4_OBJ_COMMAND_QUEUE);
    q->refcount = 1;
    q->handle = args.out_queue;
    q->device = self;
    iface->lpVtbl->AddRef(iface);
    q->desc = *desc;
    q->desc.NodeMask = desc->NodeMask ? desc->NodeMask : 1u;

    hr = ((ID3D12CommandQueue *)q)->lpVtbl->QueryInterface((ID3D12CommandQueue *)q, riid, ppv);
    ((ID3D12CommandQueue *)q)->lpVtbl->Release((ID3D12CommandQueue *)q);
    return hr;
}

static HRESULT STDMETHODCALLTYPE dev_create_command_allocator(
    ID3D12Device10 *iface, D3D12_COMMAND_LIST_TYPE type, REFIID riid, void **ppv) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!ppv) return E_INVALIDARG;
    *ppv = NULL;
    Mt4UnixCreateCommandAllocatorArgs args;
    args.device = self->handle;
    args.list_type = (uint32_t)type;
    args._pad = 0;
    args.out_alloc = 0;
    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_COMMAND_ALLOCATOR, &args);
    if (FAILED(hr)) return hr;

    Mt4D3D12CommandAllocator *a = (Mt4D3D12CommandAllocator *)calloc(1, sizeof(Mt4D3D12CommandAllocator));
    if (!a) {
        mt4_destroy_handle(args.out_alloc, MT4_OBJ_COMMAND_ALLOCATOR);
        return E_OUTOFMEMORY;
    }
    a->lpVtbl = &g_alloc_vtbl;
    init_mt4_shim(&a->mt4, a, MT4_OBJ_COMMAND_ALLOCATOR);
    a->refcount = 1;
    a->handle = args.out_alloc;
    a->device = self;
    iface->lpVtbl->AddRef(iface);

    hr = ((ID3D12CommandAllocator *)a)->lpVtbl->QueryInterface((ID3D12CommandAllocator *)a, riid, ppv);
    ((ID3D12CommandAllocator *)a)->lpVtbl->Release((ID3D12CommandAllocator *)a);
    return hr;
}

static UINT extract_gs_expected_topology_type(const void *bc, SIZE_T len) {
    if (!bc || len < 32) return 0u;
    const uint8_t *bytes = (const uint8_t *)bc;
    if (memcmp(bytes, "DXBC", 4) != 0) return 0u;
    uint32_t chunk_cnt = 0;
    memcpy(&chunk_cnt, bytes + 28, 4);
    for (uint32_t i = 0; i < chunk_cnt; ++i) {
        if (32 + (SIZE_T)(i + 1) * 4 > len) break;
        uint32_t coff = 0;
        memcpy(&coff, bytes + 32 + i * 4, 4);
        if ((SIZE_T)coff + 8 > len) continue;
        if (memcmp(bytes + coff, "SHDR", 4) != 0 && memcmp(bytes + coff, "SHEX", 4) != 0) {
            continue;
        }
        uint32_t csz = 0;
        memcpy(&csz, bytes + coff + 4, 4);
        if (csz < 8 || (SIZE_T)coff + 8 + csz > len) return 0u;
        const uint8_t *pay = bytes + coff + 8;
        uint32_t num_words = csz / 4;
        uint32_t declared = 0;
        memcpy(&declared, pay + 4, 4);
        if (declared < 2 || declared > num_words) declared = num_words;
        uint32_t pc = 2;
        while (pc < declared) {
            uint32_t tok = 0;
            memcpy(&tok, pay + pc * 4, 4);
            uint32_t op = tok & 0x7ffu;
            if (op == 53u /* CUSTOMDATA */) {
                if (pc + 1 >= declared) break;
                uint32_t cd_len = 0;
                memcpy(&cd_len, pay + (pc + 1) * 4, 4);
                if (cd_len < 2 || pc + cd_len > declared) break;
                pc += cd_len;
                continue;
            }
            uint32_t ilen = (tok >> 24) & 0x7fu;
            if (ilen == 0 || pc + ilen > declared) break;
            if (op == 93u /* DCL_INPUT_PRIMITIVE */) {
                uint32_t prim = (tok >> 11) & 0x3fu;
                if (prim == 1u) return (UINT)D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
                if (prim == 2u || prim == 6u) return (UINT)D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
                if (prim == 3u || prim == 7u) return (UINT)D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
                if (prim >= 8u && prim <= 39u) return (UINT)D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
                return 0u;
            }
            pc += ilen;
        }
        return 0u;
    }
    return 0u;
}

static HRESULT STDMETHODCALLTYPE dev_create_gfx_pso(
    ID3D12Device10 *iface, const D3D12_GRAPHICS_PIPELINE_STATE_DESC *desc, REFIID riid, void **ppv) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!desc || !ppv) return E_INVALIDARG;
    *ppv = NULL;
    if (desc->NodeMask > 1u || desc->NumRenderTargets > 8u) return E_INVALIDARG;
    {
        BOOL has_ds = desc->DS.pShaderBytecode && desc->DS.BytecodeLength > 0;
        BOOL has_gs = desc->GS.pShaderBytecode && desc->GS.BytecodeLength > 0;
        if (has_gs && !has_ds &&
            desc->PrimitiveTopologyType != D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED) {
            UINT expected = extract_gs_expected_topology_type(
                desc->GS.pShaderBytecode, desc->GS.BytecodeLength);
            if (expected != 0u && expected != (UINT)desc->PrimitiveTopologyType) {
                return E_INVALIDARG;
            }
        }
    }
    for (UINT i = desc->NumRenderTargets; i < 8u; ++i) {
        if (desc->RTVFormats[i] != DXGI_FORMAT_UNKNOWN) return E_INVALIDARG;
    }
    for (UINT i = 0; i < 8u; ++i) {
        UINT bi = desc->BlendState.IndependentBlendEnable ? i : 0;
        const D3D12_RENDER_TARGET_BLEND_DESC *rtb = &desc->BlendState.RenderTarget[bi];
        if (rtb->BlendEnable && rtb->LogicOpEnable) return E_INVALIDARG;
        if (desc->BlendState.IndependentBlendEnable && rtb->LogicOpEnable) return E_INVALIDARG;
        if (rtb->LogicOpEnable) return E_INVALIDARG;
    }
    const D3D12_RENDER_TARGET_BLEND_DESC *rt0_blend = &desc->BlendState.RenderTarget[0];
    BOOL rt0_dual = rt0_blend->BlendEnable && (
        (rt0_blend->SrcBlend >= D3D12_BLEND_SRC1_COLOR && rt0_blend->SrcBlend <= D3D12_BLEND_INV_SRC1_ALPHA) ||
        (rt0_blend->DestBlend >= D3D12_BLEND_SRC1_COLOR && rt0_blend->DestBlend <= D3D12_BLEND_INV_SRC1_ALPHA) ||
        (rt0_blend->SrcBlendAlpha >= D3D12_BLEND_SRC1_COLOR && rt0_blend->SrcBlendAlpha <= D3D12_BLEND_INV_SRC1_ALPHA) ||
        (rt0_blend->DestBlendAlpha >= D3D12_BLEND_SRC1_COLOR && rt0_blend->DestBlendAlpha <= D3D12_BLEND_INV_SRC1_ALPHA));
    if (rt0_dual && desc->NumRenderTargets >= 2u && desc->RTVFormats[1] != DXGI_FORMAT_UNKNOWN) {
        return E_INVALIDARG;
    }
    if (desc->BlendState.IndependentBlendEnable) {
        for (UINT i = 1; i < 8u; ++i) {
            const D3D12_RENDER_TARGET_BLEND_DESC *rtb = &desc->BlendState.RenderTarget[i];
            if (rtb->BlendEnable) {
                if (rt0_dual) return E_INVALIDARG;
                if ((rtb->SrcBlend >= D3D12_BLEND_SRC1_COLOR && rtb->SrcBlend <= D3D12_BLEND_INV_SRC1_ALPHA) ||
                    (rtb->DestBlend >= D3D12_BLEND_SRC1_COLOR && rtb->DestBlend <= D3D12_BLEND_INV_SRC1_ALPHA) ||
                    (rtb->SrcBlendAlpha >= D3D12_BLEND_SRC1_COLOR && rtb->SrcBlendAlpha <= D3D12_BLEND_INV_SRC1_ALPHA) ||
                    (rtb->DestBlendAlpha >= D3D12_BLEND_SRC1_COLOR && rtb->DestBlendAlpha <= D3D12_BLEND_INV_SRC1_ALPHA)) {
                    return E_INVALIDARG;
                }
            }
        }
    }

    uint64_t rs_h = desc->pRootSignature
        ? extract_mt4_handle((IUnknown *)desc->pRootSignature, MT4_OBJ_ROOT_SIGNATURE)
        : 0;
    if (desc->pRootSignature && !rs_h) return E_INVALIDARG;

    UINT num_elems = desc->InputLayout.NumElements;
    if (num_elems > 0 && !desc->InputLayout.pInputElementDescs) return E_INVALIDARG;
    Mt4InputElementWire stack_elems[32];
    Mt4InputElementWire *elems = stack_elems;
    if (num_elems > 32) {
        elems = (Mt4InputElementWire *)calloc(num_elems, sizeof(Mt4InputElementWire));
        if (!elems) return E_OUTOFMEMORY;
    } else if (num_elems > 0) {
        memset(elems, 0, sizeof(Mt4InputElementWire) * num_elems);
    }
    for (UINT i = 0; i < num_elems; ++i) {
        const D3D12_INPUT_ELEMENT_DESC *src = &desc->InputLayout.pInputElementDescs[i];
        if (src->SemanticName) {
            strncpy((char *)elems[i].semantic_name, src->SemanticName, 63);
        }
        elems[i].semantic_index = src->SemanticIndex;
        elems[i].format = (uint32_t)src->Format;
        elems[i].input_slot = src->InputSlot;
        elems[i].aligned_byte_offset = src->AlignedByteOffset;
        elems[i].input_slot_class = (uint32_t)src->InputSlotClass;
        elems[i].instance_data_step_rate = src->InstanceDataStepRate;
    }

    UINT num_so = desc->StreamOutput.NumEntries;
    if (num_so > 0 && !desc->StreamOutput.pSODeclaration) {
        if (elems != stack_elems) free(elems);
        return E_INVALIDARG;
    }
    if (desc->StreamOutput.NumStrides > 4 || (desc->StreamOutput.NumStrides > 0 && !desc->StreamOutput.pBufferStrides)) {
        if (elems != stack_elems) free(elems);
        return E_INVALIDARG;
    }
    Mt4SoDeclarationEntryWire stack_so[32];
    Mt4SoDeclarationEntryWire *so_entries = stack_so;
    if (num_so > 32) {
        so_entries = (Mt4SoDeclarationEntryWire *)calloc(num_so, sizeof(Mt4SoDeclarationEntryWire));
        if (!so_entries) {
            if (elems != stack_elems) free(elems);
            return E_OUTOFMEMORY;
        }
    } else if (num_so > 0) {
        memset(so_entries, 0, sizeof(Mt4SoDeclarationEntryWire) * num_so);
    }
    for (UINT i = 0; i < num_so; ++i) {
        const D3D12_SO_DECLARATION_ENTRY *s = &desc->StreamOutput.pSODeclaration[i];
        if (s->SemanticName) {
            strncpy((char *)so_entries[i].semantic_name, s->SemanticName, 63);
        }
        so_entries[i].stream = s->Stream;
        so_entries[i].semantic_index = s->SemanticIndex;
        so_entries[i].start_component = s->StartComponent;
        so_entries[i].component_count = s->ComponentCount;
        so_entries[i].output_slot = s->OutputSlot;
    }

    Mt4UnixCreateGraphicsPipelineStateArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.root_signature = rs_h;
    args.vs_ptr = (const uint8_t *)desc->VS.pShaderBytecode;
    args.vs_len = (uint32_t)desc->VS.BytecodeLength;
    args.ps_ptr = (const uint8_t *)desc->PS.pShaderBytecode;
    args.ps_len = (uint32_t)desc->PS.BytecodeLength;
    args.input_elements_ptr = num_elems > 0 ? elems : NULL;
    args.num_input_elements = num_elems;
    args.primitive_topology_type = (uint32_t)desc->PrimitiveTopologyType;
    args.num_render_targets = desc->NumRenderTargets;
    args.dsv_format = (uint32_t)desc->DSVFormat;
    for (UINT i = 0; i < 8; ++i) {
        args.rtv_formats[i] = (uint32_t)desc->RTVFormats[i];
        if (i > 0 && rt0_dual && !desc->BlendState.IndependentBlendEnable) {
            args.blend_enable[i] = 0;
            args.render_target_write_mask[i] = rt0_blend->RenderTargetWriteMask;
            continue;
        }
        UINT bi = desc->BlendState.IndependentBlendEnable ? i : 0;
        const D3D12_RENDER_TARGET_BLEND_DESC *rtb = &desc->BlendState.RenderTarget[bi];
        args.blend_enable[i] = rtb->BlendEnable ? 1u : 0u;
        args.src_blend[i] = (uint32_t)rtb->SrcBlend;
        args.dst_blend[i] = (uint32_t)rtb->DestBlend;
        args.blend_op[i] = (uint32_t)rtb->BlendOp;
        args.src_blend_alpha[i] = (uint32_t)rtb->SrcBlendAlpha;
        args.dst_blend_alpha[i] = (uint32_t)rtb->DestBlendAlpha;
        args.blend_op_alpha[i] = (uint32_t)rtb->BlendOpAlpha;
        args.render_target_write_mask[i] = rtb->RenderTargetWriteMask;
    }
    args.sample_count = desc->SampleDesc.Count ? desc->SampleDesc.Count : 1;
    args.sample_quality = desc->SampleDesc.Quality;
    args.sample_mask = desc->SampleMask;
    args.cull_mode = (uint32_t)desc->RasterizerState.CullMode;
    args.fill_mode = (uint32_t)desc->RasterizerState.FillMode;
    args.front_counter_clockwise = desc->RasterizerState.FrontCounterClockwise ? 1u : 0u;
    args.depth_clip_enable = desc->RasterizerState.DepthClipEnable ? 1u : 0u;
    args.depth_enable = desc->DepthStencilState.DepthEnable ? 1u : 0u;
    args.depth_write_mask = (uint32_t)desc->DepthStencilState.DepthWriteMask;
    args.depth_func = (uint32_t)desc->DepthStencilState.DepthFunc;
    args.stencil_enable = desc->DepthStencilState.StencilEnable ? 1u : 0u;
    args.stencil_read_mask = desc->DepthStencilState.StencilReadMask;
    args.stencil_write_mask = desc->DepthStencilState.StencilWriteMask;
    args.front_stencil_fail_op = (uint8_t)desc->DepthStencilState.FrontFace.StencilFailOp;
    args.front_stencil_depth_fail_op = (uint8_t)desc->DepthStencilState.FrontFace.StencilDepthFailOp;
    args.front_stencil_pass_op = (uint8_t)desc->DepthStencilState.FrontFace.StencilPassOp;
    args.front_stencil_func = (uint8_t)desc->DepthStencilState.FrontFace.StencilFunc;
    args.back_stencil_fail_op = (uint8_t)desc->DepthStencilState.BackFace.StencilFailOp;
    args.back_stencil_depth_fail_op = (uint8_t)desc->DepthStencilState.BackFace.StencilDepthFailOp;
    args.back_stencil_pass_op = (uint8_t)desc->DepthStencilState.BackFace.StencilPassOp;
    args.back_stencil_func = (uint8_t)desc->DepthStencilState.BackFace.StencilFunc;
    args.has_stream_output = num_so > 0 ? 1u : 0u;
    args.so_entries_ptr = num_so > 0 ? so_entries : NULL;
    args.num_so_entries = num_so;
    args.so_num_strides = desc->StreamOutput.NumStrides;
    for (UINT i = 0; i < desc->StreamOutput.NumStrides && i < 4; ++i) {
        args.so_strides[i] = desc->StreamOutput.pBufferStrides[i];
    }
    args.so_rasterized_stream = desc->StreamOutput.RasterizedStream;
    args.ib_strip_cut_value = (uint32_t)desc->IBStripCutValue;

    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_GRAPHICS_PIPELINE_STATE, &args);
    if (so_entries != stack_so) free(so_entries);
    if (elems != stack_elems) free(elems);
    if (FAILED(hr)) return hr;

    Mt4D3D12PipelineState *pso = (Mt4D3D12PipelineState *)calloc(1, sizeof(Mt4D3D12PipelineState));
    if (!pso) {
        mt4_destroy_handle(args.out_pso, MT4_OBJ_PIPELINE_STATE);
        return E_OUTOFMEMORY;
    }
    pso->lpVtbl = &g_pso_vtbl;
    init_mt4_shim(&pso->mt4, pso, MT4_OBJ_PIPELINE_STATE);
    pso->refcount = 1;
    pso->handle = args.out_pso;
    pso->device = self;
    iface->lpVtbl->AddRef(iface);

    hr = ((ID3D12PipelineState *)pso)->lpVtbl->QueryInterface((ID3D12PipelineState *)pso, riid, ppv);
    ((ID3D12PipelineState *)pso)->lpVtbl->Release((ID3D12PipelineState *)pso);
    return hr;
}

static HRESULT STDMETHODCALLTYPE dev_create_compute_pso(
    ID3D12Device10 *iface, const D3D12_COMPUTE_PIPELINE_STATE_DESC *desc, REFIID riid, void **ppv) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!desc || !ppv) return E_INVALIDARG;
    *ppv = NULL;
    uint64_t rs_h = desc->pRootSignature
        ? extract_mt4_handle((IUnknown *)desc->pRootSignature, MT4_OBJ_ROOT_SIGNATURE)
        : 0;
    if (desc->pRootSignature && !rs_h) return E_INVALIDARG;

    Mt4UnixCreateComputePipelineStateArgs args;
    args.device = self->handle;
    args.root_signature = rs_h;
    args.cs_ptr = (const uint8_t *)desc->CS.pShaderBytecode;
    args.cs_len = (uint32_t)desc->CS.BytecodeLength;
    args.node_mask = desc->NodeMask;
    args.out_pso = 0;
    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_COMPUTE_PIPELINE_STATE, &args);
    if (FAILED(hr)) return hr;

    Mt4D3D12PipelineState *pso = (Mt4D3D12PipelineState *)calloc(1, sizeof(Mt4D3D12PipelineState));
    if (!pso) {
        mt4_destroy_handle(args.out_pso, MT4_OBJ_PIPELINE_STATE);
        return E_OUTOFMEMORY;
    }
    pso->lpVtbl = &g_pso_vtbl;
    init_mt4_shim(&pso->mt4, pso, MT4_OBJ_PIPELINE_STATE);
    pso->refcount = 1;
    pso->handle = args.out_pso;
    pso->device = self;
    iface->lpVtbl->AddRef(iface);

    hr = ((ID3D12PipelineState *)pso)->lpVtbl->QueryInterface((ID3D12PipelineState *)pso, riid, ppv);
    ((ID3D12PipelineState *)pso)->lpVtbl->Release((ID3D12PipelineState *)pso);
    return hr;
}

static HRESULT STDMETHODCALLTYPE dev_create_command_list(
    ID3D12Device10 *iface, UINT node_mask, D3D12_COMMAND_LIST_TYPE type,
    ID3D12CommandAllocator *alloc, ID3D12PipelineState *initial_pso,
    REFIID riid, void **ppv) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!ppv) return E_INVALIDARG;
    *ppv = NULL;
    if (node_mask > 1u) return E_INVALIDARG;
    uint64_t alloc_h = extract_mt4_handle((IUnknown *)alloc, MT4_OBJ_COMMAND_ALLOCATOR);
    if (!alloc_h) return E_INVALIDARG;
    uint64_t pso_h = initial_pso
        ? extract_mt4_handle((IUnknown *)initial_pso, MT4_OBJ_PIPELINE_STATE)
        : 0;

    Mt4UnixCreateCommandListArgs args;
    args.device = self->handle;
    args.node_mask = node_mask;
    args.list_type = (uint32_t)type;
    args.alloc = alloc_h;
    args.initial_pso = pso_h;
    args.out_list = 0;
    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_COMMAND_LIST, &args);
    if (FAILED(hr)) return hr;

    Mt4D3D12CommandList *cl = (Mt4D3D12CommandList *)calloc(1, sizeof(Mt4D3D12CommandList));
    if (!cl) {
        mt4_destroy_handle(args.out_list, MT4_OBJ_COMMAND_LIST);
        return E_OUTOFMEMORY;
    }
    cl->lpVtbl = &g_cmdlist_vtbl;
    init_mt4_shim(&cl->mt4, cl, MT4_OBJ_COMMAND_LIST);
    cl->refcount = 1;
    cl->handle = args.out_list;
    cl->device = self;
    iface->lpVtbl->AddRef(iface);
    cl->list_type = type;
    mt4_cmd_stream_init(&cl->stream);
    if (pso_h != 0) {
        Mt4CmdSetHandle cmd = { pso_h };
        mt4_cmd_write(&cl->stream, MT4_CMD_SET_PIPELINE_STATE, 0, &cmd, sizeof(cmd));
    }

    hr = ((ID3D12GraphicsCommandList7 *)cl)->lpVtbl->QueryInterface(
        (ID3D12GraphicsCommandList7 *)cl, riid, ppv);
    ((ID3D12GraphicsCommandList7 *)cl)->lpVtbl->Release((ID3D12GraphicsCommandList7 *)cl);
    return hr;
}

static void dxgi_format_layout(
    DXGI_FORMAT fmt,
    UINT *out_block_bytes,
    UINT *out_block_w,
    UINT *out_block_h,
    UINT8 *out_planes,
    BOOL *out_is_depth,
    BOOL *out_is_bc)
{
    UINT bb = 4, bw = 1, bh = 1;
    UINT8 planes = 1;
    BOOL depth = FALSE;
    BOOL bc = FALSE;

    switch (fmt) {
        case DXGI_FORMAT_UNKNOWN:
            bb = 1;
            break;
        /* 8 bytes per 4x4 block */
        case DXGI_FORMAT_BC1_TYPELESS:
        case DXGI_FORMAT_BC1_UNORM:
        case DXGI_FORMAT_BC1_UNORM_SRGB:
        case DXGI_FORMAT_BC4_TYPELESS:
        case DXGI_FORMAT_BC4_UNORM:
        case DXGI_FORMAT_BC4_SNORM:
            bb = 8; bw = 4; bh = 4; bc = TRUE;
            break;
        /* 16 bytes per 4x4 block */
        case DXGI_FORMAT_BC2_TYPELESS:
        case DXGI_FORMAT_BC2_UNORM:
        case DXGI_FORMAT_BC2_UNORM_SRGB:
        case DXGI_FORMAT_BC3_TYPELESS:
        case DXGI_FORMAT_BC3_UNORM:
        case DXGI_FORMAT_BC3_UNORM_SRGB:
        case DXGI_FORMAT_BC5_TYPELESS:
        case DXGI_FORMAT_BC5_UNORM:
        case DXGI_FORMAT_BC5_SNORM:
        case DXGI_FORMAT_BC6H_TYPELESS:
        case DXGI_FORMAT_BC6H_UF16:
        case DXGI_FORMAT_BC6H_SF16:
        case DXGI_FORMAT_BC7_TYPELESS:
        case DXGI_FORMAT_BC7_UNORM:
        case DXGI_FORMAT_BC7_UNORM_SRGB:
            bb = 16; bw = 4; bh = 4; bc = TRUE;
            break;
        /* 16 bytes/pixel */
        case DXGI_FORMAT_R32G32B32A32_TYPELESS:
        case DXGI_FORMAT_R32G32B32A32_FLOAT:
        case DXGI_FORMAT_R32G32B32A32_UINT:
        case DXGI_FORMAT_R32G32B32A32_SINT:
            bb = 16;
            break;
        /* 12 bytes/pixel */
        case DXGI_FORMAT_R32G32B32_TYPELESS:
        case DXGI_FORMAT_R32G32B32_FLOAT:
        case DXGI_FORMAT_R32G32B32_UINT:
        case DXGI_FORMAT_R32G32B32_SINT:
            bb = 12;
            break;
        /* 8 bytes/pixel */
        case DXGI_FORMAT_R16G16B16A16_TYPELESS:
        case DXGI_FORMAT_R16G16B16A16_FLOAT:
        case DXGI_FORMAT_R16G16B16A16_UNORM:
        case DXGI_FORMAT_R16G16B16A16_UINT:
        case DXGI_FORMAT_R16G16B16A16_SNORM:
        case DXGI_FORMAT_R16G16B16A16_SINT:
        case DXGI_FORMAT_R32G32_TYPELESS:
        case DXGI_FORMAT_R32G32_FLOAT:
        case DXGI_FORMAT_R32G32_UINT:
        case DXGI_FORMAT_R32G32_SINT:
            bb = 8;
            break;
        case DXGI_FORMAT_R32G8X24_TYPELESS:
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
            bb = 8; planes = 2; depth = TRUE;
            break;
        /* 4 bytes/pixel depth-stencil */
        case DXGI_FORMAT_R24G8_TYPELESS:
        case DXGI_FORMAT_D24_UNORM_S8_UINT:
        case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
        case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
            bb = 4; planes = 2; depth = TRUE;
            break;
        case DXGI_FORMAT_NV12:
        case DXGI_FORMAT_P010:
        case DXGI_FORMAT_P016:
        case DXGI_FORMAT_NV11:
            bb = 2; planes = 2;
            break;
        case DXGI_FORMAT_D32_FLOAT:
            bb = 4; planes = 1; depth = TRUE;
            break;
        /* 4 bytes/pixel color */
        case DXGI_FORMAT_R10G10B10A2_TYPELESS:
        case DXGI_FORMAT_R10G10B10A2_UNORM:
        case DXGI_FORMAT_R10G10B10A2_UINT:
        case DXGI_FORMAT_R11G11B10_FLOAT:
        case DXGI_FORMAT_R8G8B8A8_TYPELESS:
        case DXGI_FORMAT_R8G8B8A8_UNORM:
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        case DXGI_FORMAT_R8G8B8A8_UINT:
        case DXGI_FORMAT_R8G8B8A8_SNORM:
        case DXGI_FORMAT_R8G8B8A8_SINT:
        case DXGI_FORMAT_R16G16_TYPELESS:
        case DXGI_FORMAT_R16G16_FLOAT:
        case DXGI_FORMAT_R16G16_UNORM:
        case DXGI_FORMAT_R16G16_UINT:
        case DXGI_FORMAT_R16G16_SNORM:
        case DXGI_FORMAT_R16G16_SINT:
        case DXGI_FORMAT_R32_TYPELESS:
        case DXGI_FORMAT_R32_FLOAT:
        case DXGI_FORMAT_R32_UINT:
        case DXGI_FORMAT_R32_SINT:
        case DXGI_FORMAT_B8G8R8A8_UNORM:
        case DXGI_FORMAT_B8G8R8X8_UNORM:
        case DXGI_FORMAT_B8G8R8A8_TYPELESS:
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        case DXGI_FORMAT_B8G8R8X8_TYPELESS:
        case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
        case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:
            bb = 4;
            break;
        /* 2 bytes/pixel */
        case DXGI_FORMAT_D16_UNORM:
            bb = 2; depth = TRUE;
            break;
        case DXGI_FORMAT_R8G8_TYPELESS:
        case DXGI_FORMAT_R8G8_UNORM:
        case DXGI_FORMAT_R8G8_UINT:
        case DXGI_FORMAT_R8G8_SNORM:
        case DXGI_FORMAT_R8G8_SINT:
        case DXGI_FORMAT_R16_TYPELESS:
        case DXGI_FORMAT_R16_FLOAT:
        case DXGI_FORMAT_R16_UNORM:
        case DXGI_FORMAT_R16_UINT:
        case DXGI_FORMAT_R16_SNORM:
        case DXGI_FORMAT_R16_SINT:
        case DXGI_FORMAT_B5G6R5_UNORM:
        case DXGI_FORMAT_B5G5R5A1_UNORM:
        case DXGI_FORMAT_B4G4R4A4_UNORM:
            bb = 2;
            break;
        /* 1 byte/pixel */
        case DXGI_FORMAT_R8_TYPELESS:
        case DXGI_FORMAT_R8_UNORM:
        case DXGI_FORMAT_R8_UINT:
        case DXGI_FORMAT_R8_SNORM:
        case DXGI_FORMAT_R8_SINT:
        case DXGI_FORMAT_A8_UNORM:
            bb = 1;
            break;
        default:
            bb = 4;
            break;
    }

    if (out_block_bytes) *out_block_bytes = bb;
    if (out_block_w) *out_block_w = bw;
    if (out_block_h) *out_block_h = bh;
    if (out_planes) *out_planes = planes;
    if (out_is_depth) *out_is_depth = depth;
    if (out_is_bc) *out_is_bc = bc;
}

static HRESULT STDMETHODCALLTYPE dev_check_feature_support(
    ID3D12Device10 *iface, D3D12_FEATURE feature, void *data, UINT data_size) {
    (void)iface;
    if (!data) return E_INVALIDARG;
    enum {
        MT4_D3D12_FEATURE_OPTIONS19 = 48u,
        MT4_D3D12_FEATURE_APP_SPECIFIC_DRIVER_STATE = 56u,
        MT4_D3D12_FEATURE_BYTECODE_BYPASS_HASH_SUPPORTED = 57u,
        MT4_D3D12_FEATURE_SHADER_CACHE_ABI_SUPPORT = 61u,
        MT4_D3D12_FEATURE_BARRIER_LAYOUT = 64u,
        MT4_D3D12_FEATURE_OPTIONS22 = 65u,
    };
    switch ((UINT)feature) {
        case D3D12_FEATURE_D3D12_OPTIONS: {
            if (data_size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_D3D12_OPTIONS *o = (D3D12_FEATURE_DATA_D3D12_OPTIONS *)data;
            memset(o, 0, sizeof(*o));
            o->DoublePrecisionFloatShaderOps = FALSE;
            o->OutputMergerLogicOp = FALSE;
            o->MinPrecisionSupport = D3D12_SHADER_MIN_PRECISION_SUPPORT_16_BIT;
            o->TiledResourcesTier = D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED;
            o->ResourceBindingTier = D3D12_RESOURCE_BINDING_TIER_3;
            o->PSSpecifiedStencilRefSupported = TRUE;
            o->TypedUAVLoadAdditionalFormats = TRUE;
            o->ROVsSupported = TRUE;
            o->ConservativeRasterizationTier = D3D12_CONSERVATIVE_RASTERIZATION_TIER_3;
            o->MaxGPUVirtualAddressBitsPerResource = 40;
            o->StandardSwizzle64KBSupported = FALSE;
            o->CrossNodeSharingTier = D3D12_CROSS_NODE_SHARING_TIER_NOT_SUPPORTED;
            o->CrossAdapterRowMajorTextureSupported = FALSE;
            o->VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation = TRUE;
            o->ResourceHeapTier = D3D12_RESOURCE_HEAP_TIER_2;
            return S_OK;
        }
        case D3D12_FEATURE_ARCHITECTURE: {
            if (data_size != sizeof(D3D12_FEATURE_DATA_ARCHITECTURE)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_ARCHITECTURE *a = (D3D12_FEATURE_DATA_ARCHITECTURE *)data;
            if (a->NodeIndex > 0) return E_INVALIDARG;
            a->TileBasedRenderer = TRUE;
            a->UMA = TRUE;
            a->CacheCoherentUMA = TRUE;
            return S_OK;
        }
        case D3D12_FEATURE_ARCHITECTURE1: {
            if (data_size != sizeof(D3D12_FEATURE_DATA_ARCHITECTURE1)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_ARCHITECTURE1 *a = (D3D12_FEATURE_DATA_ARCHITECTURE1 *)data;
            if (a->NodeIndex > 0) return E_INVALIDARG;
            a->TileBasedRenderer = TRUE;
            a->UMA = TRUE;
            a->CacheCoherentUMA = TRUE;
            a->IsolatedMMU = TRUE;
            return S_OK;
        }
        case D3D12_FEATURE_FEATURE_LEVELS: {
            if (data_size != sizeof(D3D12_FEATURE_DATA_FEATURE_LEVELS)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_FEATURE_LEVELS *fl = (D3D12_FEATURE_DATA_FEATURE_LEVELS *)data;
            if (fl->NumFeatureLevels == 0 || !fl->pFeatureLevelsRequested) return E_INVALIDARG;
            D3D_FEATURE_LEVEL best = (D3D_FEATURE_LEVEL)0;
            for (UINT i = 0; i < fl->NumFeatureLevels; ++i) {
                D3D_FEATURE_LEVEL req = fl->pFeatureLevelsRequested[i];
                if (req > 0 && req <= D3D_FEATURE_LEVEL_12_1 && req > best) {
                    best = req;
                }
            }
            if (best == 0) return DXGI_ERROR_UNSUPPORTED;
            fl->MaxSupportedFeatureLevel = best;
            return S_OK;
        }
        case D3D12_FEATURE_FORMAT_SUPPORT: {
            if (data_size != sizeof(D3D12_FEATURE_DATA_FORMAT_SUPPORT)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_FORMAT_SUPPORT *fs = (D3D12_FEATURE_DATA_FORMAT_SUPPORT *)data;
            UINT bb = 0, bw = 1, bh = 1;
            UINT8 planes = 1;
            BOOL is_depth = FALSE, is_bc = FALSE;
            dxgi_format_layout(fs->Format, &bb, &bw, &bh, &planes, &is_depth, &is_bc);
            if (fs->Format == DXGI_FORMAT_UNKNOWN) {
                fs->Support1 = D3D12_FORMAT_SUPPORT1_BUFFER;
                fs->Support2 = D3D12_FORMAT_SUPPORT2_NONE;
                return S_OK;
            }
            if (is_depth) {
                fs->Support1 =
                    D3D12_FORMAT_SUPPORT1_TEXTURE2D |
                    D3D12_FORMAT_SUPPORT1_TEXTURECUBE |
                    D3D12_FORMAT_SUPPORT1_SHADER_LOAD |
                    D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE |
                    D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE_COMPARISON |
                    D3D12_FORMAT_SUPPORT1_MIP |
                    D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL |
                    D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD |
                    D3D12_FORMAT_SUPPORT1_SHADER_GATHER |
                    D3D12_FORMAT_SUPPORT1_SHADER_GATHER_COMPARISON |
                    D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT;
                fs->Support2 = D3D12_FORMAT_SUPPORT2_NONE;
            } else if (is_bc) {
                fs->Support1 =
                    D3D12_FORMAT_SUPPORT1_TEXTURE2D |
                    D3D12_FORMAT_SUPPORT1_TEXTURE3D |
                    D3D12_FORMAT_SUPPORT1_TEXTURECUBE |
                    D3D12_FORMAT_SUPPORT1_SHADER_LOAD |
                    D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE |
                    D3D12_FORMAT_SUPPORT1_MIP |
                    D3D12_FORMAT_SUPPORT1_SHADER_GATHER |
                    D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT;
                fs->Support2 = D3D12_FORMAT_SUPPORT2_NONE;
            } else {
                fs->Support1 =
                    D3D12_FORMAT_SUPPORT1_BUFFER |
                    D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER |
                    D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER |
                    D3D12_FORMAT_SUPPORT1_TEXTURE1D |
                    D3D12_FORMAT_SUPPORT1_TEXTURE2D |
                    D3D12_FORMAT_SUPPORT1_TEXTURE3D |
                    D3D12_FORMAT_SUPPORT1_TEXTURECUBE |
                    D3D12_FORMAT_SUPPORT1_SHADER_LOAD |
                    D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE |
                    D3D12_FORMAT_SUPPORT1_MIP |
                    D3D12_FORMAT_SUPPORT1_RENDER_TARGET |
                    D3D12_FORMAT_SUPPORT1_BLENDABLE |
                    D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE |
                    D3D12_FORMAT_SUPPORT1_DISPLAY |
                    D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT |
                    D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET |
                    D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD |
                    D3D12_FORMAT_SUPPORT1_SHADER_GATHER |
                    D3D12_FORMAT_SUPPORT1_BACK_BUFFER_CAST |
                    D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
                fs->Support2 =
                    D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD |
                    D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
                if (bb == 4) {
                    fs->Support2 |=
                        D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD |
                        D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS |
                        D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE |
                        D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE |
                        D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX |
                        D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX;
                }
            }
            return S_OK;
        }
        case D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS *ms =
                (D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS *)data;
            if (ms->SampleCount == 0) {
                ms->Flags = 0;
                ms->NumQualityLevels = 0;
                return E_FAIL;
            }
            if (ms->SampleCount == 1) {
                ms->NumQualityLevels = 1u;
                return S_OK;
            }
            if (ms->Format == DXGI_FORMAT_UNKNOWN) {
                ms->NumQualityLevels = 0u;
                return S_OK;
            }
            ms->NumQualityLevels =
                (ms->SampleCount == 2 || ms->SampleCount == 4) ? 1u : 0u;
            return S_OK;
        }
        case D3D12_FEATURE_FORMAT_INFO: {
            if (data_size != sizeof(D3D12_FEATURE_DATA_FORMAT_INFO)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_FORMAT_INFO *fi = (D3D12_FEATURE_DATA_FORMAT_INFO *)data;
            if (fi->Format == DXGI_FORMAT_R1_UNORM || (UINT)fi->Format > 132u) {
                return E_INVALIDARG;
            }
            UINT8 planes = 1;
            dxgi_format_layout(fi->Format, NULL, NULL, NULL, &planes, NULL, NULL);
            fi->PlaneCount = planes;
            return S_OK;
        }
        case D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT *va =
                (D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT *)data;
            va->MaxGPUVirtualAddressBitsPerResource = 40;
            va->MaxGPUVirtualAddressBitsPerProcess = 40;
            return S_OK;
        }
        case D3D12_FEATURE_SHADER_MODEL: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_SHADER_MODEL)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_SHADER_MODEL *sm = (D3D12_FEATURE_DATA_SHADER_MODEL *)data;
            if (sm->HighestShaderModel > D3D_SHADER_MODEL_6_7) {
                sm->HighestShaderModel = D3D_SHADER_MODEL_6_7;
            }
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS1: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS1)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_D3D12_OPTIONS1 *o = (D3D12_FEATURE_DATA_D3D12_OPTIONS1 *)data;
            o->WaveOps = TRUE;
            o->WaveLaneCountMin = 32;
            o->WaveLaneCountMax = 32;
            o->TotalLaneCount = 1280;
            o->ExpandedComputeResourceStates = TRUE;
            o->Int64ShaderOps = TRUE;
            return S_OK;
        }
        case D3D12_FEATURE_PROTECTED_RESOURCE_SESSION_SUPPORT: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_SUPPORT)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_SUPPORT *p =
                (D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_SUPPORT *)data;
            p->Support = D3D12_PROTECTED_RESOURCE_SESSION_SUPPORT_FLAG_NONE;
            return S_OK;
        }
        case D3D12_FEATURE_ROOT_SIGNATURE: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_ROOT_SIGNATURE)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_ROOT_SIGNATURE *rs = (D3D12_FEATURE_DATA_ROOT_SIGNATURE *)data;
            if (rs->HighestVersion == 0 || (UINT)rs->HighestVersion > 3u) {
                return E_INVALIDARG;
            }
            if (rs->HighestVersion > D3D_ROOT_SIGNATURE_VERSION_1_1) {
                rs->HighestVersion = D3D_ROOT_SIGNATURE_VERSION_1_1;
            }
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS2: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS2)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_D3D12_OPTIONS2 *o = (D3D12_FEATURE_DATA_D3D12_OPTIONS2 *)data;
            o->DepthBoundsTestSupported = FALSE;
            o->ProgrammableSamplePositionsTier = D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED;
            return S_OK;
        }
        case D3D12_FEATURE_SHADER_CACHE: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_SHADER_CACHE)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_SHADER_CACHE *sc = (D3D12_FEATURE_DATA_SHADER_CACHE *)data;
            sc->SupportFlags = D3D12_SHADER_CACHE_SUPPORT_SINGLE_PSO;
            return S_OK;
        }
        case D3D12_FEATURE_COMMAND_QUEUE_PRIORITY: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY *cp =
                (D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY *)data;
            cp->PriorityForTypeIsSupported = TRUE;
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS3: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS3)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_D3D12_OPTIONS3 *o = (D3D12_FEATURE_DATA_D3D12_OPTIONS3 *)data;
            o->CopyQueueTimestampQueriesSupported = TRUE;
            o->CastingFullyTypedFormatSupported = TRUE;
            o->WriteBufferImmediateSupportFlags = D3D12_COMMAND_LIST_SUPPORT_FLAG_NONE;
            o->ViewInstancingTier = D3D12_VIEW_INSTANCING_TIER_NOT_SUPPORTED;
            o->BarycentricsSupported = TRUE;
            return S_OK;
        }
        case D3D12_FEATURE_EXISTING_HEAPS: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_EXISTING_HEAPS)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_EXISTING_HEAPS *eh = (D3D12_FEATURE_DATA_EXISTING_HEAPS *)data;
            eh->Supported = FALSE;
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS4: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS4)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_D3D12_OPTIONS4 *o = (D3D12_FEATURE_DATA_D3D12_OPTIONS4 *)data;
            o->MSAA64KBAlignedTextureSupported = TRUE;
            o->SharedResourceCompatibilityTier = D3D12_SHARED_RESOURCE_COMPATIBILITY_TIER_1;
            o->Native16BitShaderOpsSupported = TRUE;
            return S_OK;
        }
        case D3D12_FEATURE_SERIALIZATION: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_SERIALIZATION)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_SERIALIZATION *s = (D3D12_FEATURE_DATA_SERIALIZATION *)data;
            s->HeapSerializationTier = D3D12_HEAP_SERIALIZATION_TIER_0;
            return S_OK;
        }
        case D3D12_FEATURE_CROSS_NODE: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_CROSS_NODE)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_CROSS_NODE *cn = (D3D12_FEATURE_DATA_CROSS_NODE *)data;
            cn->SharingTier = D3D12_CROSS_NODE_SHARING_TIER_NOT_SUPPORTED;
            cn->AtomicShaderInstructions = FALSE;
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS5: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS5)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_D3D12_OPTIONS5 *o = (D3D12_FEATURE_DATA_D3D12_OPTIONS5 *)data;
            o->SRVOnlyTiledResourceTier3 = FALSE;
            o->RenderPassesTier = D3D12_RENDER_PASS_TIER_1;
            o->RaytracingTier = D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
            return S_OK;
        }
        case D3D12_FEATURE_DISPLAYABLE: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_DISPLAYABLE)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_DISPLAYABLE *d = (D3D12_FEATURE_DATA_DISPLAYABLE *)data;
            d->DisplayableTexture = FALSE;
            d->SharedResourceCompatibilityTier = D3D12_SHARED_RESOURCE_COMPATIBILITY_TIER_0;
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS6: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS6)) return E_INVALIDARG;
            memset(data, 0, sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS6));
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS7: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS7)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_D3D12_OPTIONS7 *o = (D3D12_FEATURE_DATA_D3D12_OPTIONS7 *)data;
            o->MeshShaderTier = D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
            o->SamplerFeedbackTier = D3D12_SAMPLER_FEEDBACK_TIER_NOT_SUPPORTED;
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS8: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS8)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_D3D12_OPTIONS8 *o = (D3D12_FEATURE_DATA_D3D12_OPTIONS8 *)data;
            o->UnalignedBlockTexturesSupported = TRUE;
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS9: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS9)) return E_INVALIDARG;
            memset(data, 0, sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS9));
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS10: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS10)) return E_INVALIDARG;
            memset(data, 0, sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS10));
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS11: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS11)) return E_INVALIDARG;
            memset(data, 0, sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS11));
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS12: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS12)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_D3D12_OPTIONS12 *o = (D3D12_FEATURE_DATA_D3D12_OPTIONS12 *)data;
            o->MSPrimitivesPipelineStatisticIncludesCulledPrimitives = D3D12_TRI_STATE_UNKNOWN;
            o->EnhancedBarriersSupported = TRUE;
            o->RelaxedFormatCastingSupported = TRUE;
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS13: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS13)) return E_INVALIDARG;
            memset(data, 0, sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS13));
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS14: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS14)) return E_INVALIDARG;
            memset(data, 0, sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS14));
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS15: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS15)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_D3D12_OPTIONS15 *o = (D3D12_FEATURE_DATA_D3D12_OPTIONS15 *)data;
            o->TriangleFanSupported = FALSE;
            o->DynamicIndexBufferStripCutSupported = FALSE;
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS16: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS16)) return E_INVALIDARG;
            memset(data, 0, sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS16));
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS17: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS17)) return E_INVALIDARG;
            memset(data, 0, sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS17));
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS18: {
            if (data_size < sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS18)) return E_INVALIDARG;
            D3D12_FEATURE_DATA_D3D12_OPTIONS18 *o = (D3D12_FEATURE_DATA_D3D12_OPTIONS18 *)data;
            o->RenderPassesValid = TRUE;
            return S_OK;
        }
        case MT4_D3D12_FEATURE_OPTIONS19: {
            typedef struct {
                BOOL MismatchingOutputDimensionsSupported;
                UINT SupportedSampleCountsWithNoOutputs;
                BOOL PointSamplingAddressesNeverRoundUp;
                BOOL RasterizerDesc2Supported;
                BOOL NarrowQuadrilateralLinesSupported;
                BOOL AnisoFilterWithPointMipSupported;
                UINT MaxSamplerDescriptorHeapSize;
                UINT MaxSamplerDescriptorHeapSizeWithStaticSamplers;
                UINT MaxViewDescriptorHeapSize;
                BOOL ComputeOnlyCustomHeapSupported;
            } Mt4Options19;
            if (data_size < sizeof(Mt4Options19)) return E_INVALIDARG;
            Mt4Options19 *o = (Mt4Options19 *)data;
            memset(o, 0, sizeof(*o));
            o->MismatchingOutputDimensionsSupported = TRUE;
            o->SupportedSampleCountsWithNoOutputs = 1u | 2u | 4u;
            o->MaxSamplerDescriptorHeapSize = 2048u;
            o->MaxSamplerDescriptorHeapSizeWithStaticSamplers = 2048u;
            o->MaxViewDescriptorHeapSize = 1000000u;
            return S_OK;
        }
        case MT4_D3D12_FEATURE_APP_SPECIFIC_DRIVER_STATE: {
            if (data_size < sizeof(BOOL)) return E_INVALIDARG;
            memset(data, 0, data_size);
            return S_OK;
        }
        case MT4_D3D12_FEATURE_BYTECODE_BYPASS_HASH_SUPPORTED: {
            if (data_size < sizeof(BOOL)) return E_INVALIDARG;
            memset(data, 0, data_size);
            return S_OK;
        }
        case MT4_D3D12_FEATURE_SHADER_CACHE_ABI_SUPPORT: {
            return E_FAIL;
        }
        case MT4_D3D12_FEATURE_BARRIER_LAYOUT: {
            typedef struct {
                D3D12_COMMAND_LIST_TYPE CommandListType;
                D3D12_BARRIER_LAYOUT Layout;
                BOOL Supported;
            } Mt4BarrierLayoutFeature;
            if (data_size < sizeof(Mt4BarrierLayoutFeature)) return E_INVALIDARG;
            Mt4BarrierLayoutFeature *bl = (Mt4BarrierLayoutFeature *)data;
            D3D12_COMMAND_LIST_TYPE t = bl->CommandListType;
            BOOL sup = FALSE;
            switch (bl->Layout) {
                case D3D12_BARRIER_LAYOUT_UNDEFINED:
                case D3D12_BARRIER_LAYOUT_COMMON:
                    sup = (t == D3D12_COMMAND_LIST_TYPE_DIRECT ||
                           t == D3D12_COMMAND_LIST_TYPE_COMPUTE ||
                           t == D3D12_COMMAND_LIST_TYPE_COPY ||
                           t == D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE ||
                           t == D3D12_COMMAND_LIST_TYPE_VIDEO_PROCESS ||
                           t == D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE);
                    break;
                case D3D12_BARRIER_LAYOUT_GENERIC_READ:
                case D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS:
                case D3D12_BARRIER_LAYOUT_SHADER_RESOURCE:
                case D3D12_BARRIER_LAYOUT_COPY_SOURCE:
                case D3D12_BARRIER_LAYOUT_COPY_DEST:
                    sup = (t == D3D12_COMMAND_LIST_TYPE_DIRECT ||
                           t == D3D12_COMMAND_LIST_TYPE_COMPUTE);
                    break;
                case D3D12_BARRIER_LAYOUT_RENDER_TARGET:
                case D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE:
                case D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ:
                case D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE:
                case D3D12_BARRIER_LAYOUT_RESOLVE_DEST:
                case D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE:
                case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON:
                case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ:
                case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS:
                case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE:
                case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE:
                case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST:
                    sup = (t == D3D12_COMMAND_LIST_TYPE_DIRECT);
                    break;
                case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON:
                case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ:
                case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS:
                case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE:
                case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE:
                case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST:
                    sup = (t == D3D12_COMMAND_LIST_TYPE_COMPUTE);
                    break;
                case D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ:
                case D3D12_BARRIER_LAYOUT_VIDEO_DECODE_WRITE:
                    sup = (t == D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE);
                    break;
                case D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_READ:
                case D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_WRITE:
                    sup = (t == D3D12_COMMAND_LIST_TYPE_VIDEO_PROCESS);
                    break;
                case D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ:
                case D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE:
                    sup = (t == D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE);
                    break;
                case D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON:
                    sup = (t == D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE ||
                           t == D3D12_COMMAND_LIST_TYPE_VIDEO_PROCESS ||
                           t == D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE);
                    break;
                default:
                    sup = FALSE;
                    break;
            }
            bl->Supported = sup;
            return S_OK;
        }
        case MT4_D3D12_FEATURE_OPTIONS22: {
            typedef struct {
                BOOL ShaderExecutionReorderingActuallyReorders;
                BOOL CreateByteOffsetViewsSupported;
                UINT Max1DDispatchSize;
                UINT Max1DDispatchMeshSize;
            } Mt4Options22;
            if (data_size < sizeof(Mt4Options22)) return E_INVALIDARG;
            Mt4Options22 *o = (Mt4Options22 *)data;
            memset(o, 0, sizeof(*o));
            o->Max1DDispatchSize = 65535u;
            o->Max1DDispatchMeshSize = 0u;
            return S_OK;
        }
        default:
            return E_NOTIMPL;
    }
}

static HRESULT STDMETHODCALLTYPE dev_create_descriptor_heap(
    ID3D12Device10 *iface, const D3D12_DESCRIPTOR_HEAP_DESC *desc, REFIID riid, void **ppv) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!desc || !ppv) return E_INVALIDARG;
    *ppv = NULL;
    Mt4UnixCreateDescriptorHeapArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.heap_type = (uint32_t)desc->Type;
    args.num_descriptors = desc->NumDescriptors;
    args.flags = (uint32_t)desc->Flags;
    args.node_mask = desc->NodeMask;
    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_DESCRIPTOR_HEAP, &args);
    if (FAILED(hr)) return hr;

    Mt4D3D12DescriptorHeap *h = (Mt4D3D12DescriptorHeap *)calloc(1, sizeof(Mt4D3D12DescriptorHeap));
    if (!h) {
        mt4_destroy_handle(args.out_heap, MT4_OBJ_DESCRIPTOR_HEAP);
        return E_OUTOFMEMORY;
    }
    h->lpVtbl = &g_dheap_vtbl;
    init_mt4_shim(&h->mt4, h, MT4_OBJ_DESCRIPTOR_HEAP);
    h->refcount = 1;
    h->handle = args.out_heap;
    h->device = self;
    iface->lpVtbl->AddRef(iface);
    h->desc = *desc;
    h->cpu_start = args.out_cpu_start;
    h->gpu_start = args.out_gpu_start;
    h->stride = args.out_stride;

    hr = ((ID3D12DescriptorHeap *)h)->lpVtbl->QueryInterface((ID3D12DescriptorHeap *)h, riid, ppv);
    ((ID3D12DescriptorHeap *)h)->lpVtbl->Release((ID3D12DescriptorHeap *)h);
    return hr;
}

static UINT STDMETHODCALLTYPE dev_get_desc_increment(
    ID3D12Device10 *iface, D3D12_DESCRIPTOR_HEAP_TYPE type) {
    (void)iface; (void)type;
    return MT4_DESCRIPTOR_STRIDE;
}

static HRESULT STDMETHODCALLTYPE dev_create_root_signature(
    ID3D12Device10 *iface, UINT node_mask, const void *blob, SIZE_T blob_len,
    REFIID riid, void **ppv) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (ppv) *ppv = NULL;
    if (node_mask > 1u || !blob || blob_len == 0) return E_INVALIDARG;
    Mt4UnixCreateRootSignatureArgs args;
    args.device = self->handle;
    args.blob_ptr = (const uint8_t *)blob;
    args.blob_len = (uint32_t)blob_len;
    args.node_mask = node_mask ? node_mask : 1u;
    args.out_rs = 0;
    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_ROOT_SIGNATURE, &args);
    if (FAILED(hr)) return hr;
    if (!ppv) {
        mt4_destroy_handle(args.out_rs, MT4_OBJ_ROOT_SIGNATURE);
        return S_FALSE;
    }

    Mt4D3D12RootSignature *rs = (Mt4D3D12RootSignature *)calloc(1, sizeof(Mt4D3D12RootSignature));
    if (!rs) {
        mt4_destroy_handle(args.out_rs, MT4_OBJ_ROOT_SIGNATURE);
        return E_OUTOFMEMORY;
    }
    rs->lpVtbl = &g_rs_vtbl;
    init_mt4_shim(&rs->mt4, rs, MT4_OBJ_ROOT_SIGNATURE);
    rs->refcount = 1;
    rs->handle = args.out_rs;
    rs->device = self;
    iface->lpVtbl->AddRef(iface);

    hr = ((ID3D12RootSignature *)rs)->lpVtbl->QueryInterface((ID3D12RootSignature *)rs, riid, ppv);
    ((ID3D12RootSignature *)rs)->lpVtbl->Release((ID3D12RootSignature *)rs);
    return hr;
}

static void STDMETHODCALLTYPE dev_create_cbv(
    ID3D12Device10 *iface, const D3D12_CONSTANT_BUFFER_VIEW_DESC *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    Mt4UnixCreateViewArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.kind = 0u; /* VIEW_KIND_CBV */
    args.dest_cpu_ptr = (uint64_t)dest.ptr;
    if (desc) {
        args.buffer_first_elem = desc->BufferLocation;
        args.cbv_size_bytes = desc->SizeInBytes;
    }
    (void)mt4_call_unix(MT4_UNIX_CREATE_VIEW, &args);
}

static void STDMETHODCALLTYPE dev_create_srv(
    ID3D12Device10 *iface, ID3D12Resource *res,
    const D3D12_SHADER_RESOURCE_VIEW_DESC *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    Mt4UnixCreateViewArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.kind = 1u; /* VIEW_KIND_SRV */
    args.resource = extract_mt4_handle((IUnknown *)res, MT4_OBJ_RESOURCE);
    args.dest_cpu_ptr = (uint64_t)dest.ptr;
    if (desc) {
        args.format = (uint32_t)desc->Format;
        args.view_dimension = (uint32_t)desc->ViewDimension;
        args.shader_4_comp_mapping = desc->Shader4ComponentMapping;
        switch (desc->ViewDimension) {
            case D3D12_SRV_DIMENSION_BUFFER:
                args.buffer_first_elem = desc->Buffer.FirstElement;
                args.buffer_num_elems = desc->Buffer.NumElements;
                args.buffer_stride = desc->Buffer.StructureByteStride;
                args.buffer_flags = (uint32_t)desc->Buffer.Flags;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE1D:
                args.tex_most_detailed_mip = desc->Texture1D.MostDetailedMip;
                args.tex_mip_levels = desc->Texture1D.MipLevels;
                args.resource_min_lod_clamp = desc->Texture1D.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE1DARRAY:
                args.tex_most_detailed_mip = desc->Texture1DArray.MostDetailedMip;
                args.tex_mip_levels = desc->Texture1DArray.MipLevels;
                args.tex_first_array_slice = desc->Texture1DArray.FirstArraySlice;
                args.tex_array_size = desc->Texture1DArray.ArraySize;
                args.resource_min_lod_clamp = desc->Texture1DArray.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE2D:
                args.tex_most_detailed_mip = desc->Texture2D.MostDetailedMip;
                args.tex_mip_levels = desc->Texture2D.MipLevels;
                args.tex_plane_slice = desc->Texture2D.PlaneSlice;
                args.resource_min_lod_clamp = desc->Texture2D.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
                args.tex_most_detailed_mip = desc->Texture2DArray.MostDetailedMip;
                args.tex_mip_levels = desc->Texture2DArray.MipLevels;
                args.tex_first_array_slice = desc->Texture2DArray.FirstArraySlice;
                args.tex_array_size = desc->Texture2DArray.ArraySize;
                args.tex_plane_slice = desc->Texture2DArray.PlaneSlice;
                args.resource_min_lod_clamp = desc->Texture2DArray.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE3D:
                args.tex_most_detailed_mip = desc->Texture3D.MostDetailedMip;
                args.tex_mip_levels = desc->Texture3D.MipLevels;
                args.resource_min_lod_clamp = desc->Texture3D.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURECUBE:
                args.tex_most_detailed_mip = desc->TextureCube.MostDetailedMip;
                args.tex_mip_levels = desc->TextureCube.MipLevels;
                args.resource_min_lod_clamp = desc->TextureCube.ResourceMinLODClamp;
                break;
            default:
                break;
        }
    } else {
        args.view_dimension = 0u;
        args.tex_mip_levels = UINT32_MAX;
        args.tex_array_size = UINT32_MAX;
    }
    (void)mt4_call_unix(MT4_UNIX_CREATE_VIEW, &args);
}

static void STDMETHODCALLTYPE dev_create_uav(
    ID3D12Device10 *iface, ID3D12Resource *res, ID3D12Resource *counter,
    const D3D12_UNORDERED_ACCESS_VIEW_DESC *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    Mt4UnixCreateViewArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.kind = 2u; /* VIEW_KIND_UAV */
    args.resource = extract_mt4_handle((IUnknown *)res, MT4_OBJ_RESOURCE);
    args.counter_resource = counter ? extract_mt4_handle((IUnknown *)counter, MT4_OBJ_RESOURCE) : 0;
    args.dest_cpu_ptr = (uint64_t)dest.ptr;
    if (desc) {
        args.format = (uint32_t)desc->Format;
        args.view_dimension = (uint32_t)desc->ViewDimension;
        switch (desc->ViewDimension) {
            case D3D12_UAV_DIMENSION_BUFFER:
                args.buffer_first_elem = desc->Buffer.FirstElement;
                args.buffer_num_elems = desc->Buffer.NumElements;
                args.buffer_stride = desc->Buffer.StructureByteStride;
                args.counter_offset = desc->Buffer.CounterOffsetInBytes;
                args.buffer_flags = (uint32_t)desc->Buffer.Flags;
                break;
            case D3D12_UAV_DIMENSION_TEXTURE1D:
                args.tex_most_detailed_mip = desc->Texture1D.MipSlice;
                args.tex_mip_levels = 1;
                break;
            case D3D12_UAV_DIMENSION_TEXTURE1DARRAY:
                args.tex_most_detailed_mip = desc->Texture1DArray.MipSlice;
                args.tex_mip_levels = 1;
                args.tex_first_array_slice = desc->Texture1DArray.FirstArraySlice;
                args.tex_array_size = desc->Texture1DArray.ArraySize;
                break;
            case D3D12_UAV_DIMENSION_TEXTURE2D:
                args.tex_most_detailed_mip = desc->Texture2D.MipSlice;
                args.tex_mip_levels = 1;
                args.tex_plane_slice = desc->Texture2D.PlaneSlice;
                break;
            case D3D12_UAV_DIMENSION_TEXTURE2DARRAY:
                args.tex_most_detailed_mip = desc->Texture2DArray.MipSlice;
                args.tex_mip_levels = 1;
                args.tex_first_array_slice = desc->Texture2DArray.FirstArraySlice;
                args.tex_array_size = desc->Texture2DArray.ArraySize;
                args.tex_plane_slice = desc->Texture2DArray.PlaneSlice;
                break;
            case D3D12_UAV_DIMENSION_TEXTURE3D:
                args.tex_most_detailed_mip = desc->Texture3D.MipSlice;
                args.tex_mip_levels = 1;
                args.tex_first_array_slice = desc->Texture3D.FirstWSlice;
                args.tex_array_size = desc->Texture3D.WSize;
                break;
            default:
                break;
        }
    } else {
        args.view_dimension = 0u;
        args.tex_mip_levels = 1;
    }
    (void)mt4_call_unix(MT4_UNIX_CREATE_VIEW, &args);
}

static void STDMETHODCALLTYPE dev_create_rtv(
    ID3D12Device10 *iface, ID3D12Resource *res,
    const D3D12_RENDER_TARGET_VIEW_DESC *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    Mt4UnixCreateViewArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.kind = 3u; /* VIEW_KIND_RTV */
    args.resource = extract_mt4_handle((IUnknown *)res, MT4_OBJ_RESOURCE);
    args.dest_cpu_ptr = (uint64_t)dest.ptr;
    if (desc) {
        args.format = (uint32_t)desc->Format;
        args.view_dimension = (uint32_t)desc->ViewDimension;
        switch (desc->ViewDimension) {
            case D3D12_RTV_DIMENSION_TEXTURE1D:
                args.tex_most_detailed_mip = desc->Texture1D.MipSlice;
                break;
            case D3D12_RTV_DIMENSION_TEXTURE1DARRAY:
                args.tex_most_detailed_mip = desc->Texture1DArray.MipSlice;
                args.tex_first_array_slice = desc->Texture1DArray.FirstArraySlice;
                args.tex_array_size = desc->Texture1DArray.ArraySize;
                break;
            case D3D12_RTV_DIMENSION_TEXTURE2D:
                args.tex_most_detailed_mip = desc->Texture2D.MipSlice;
                args.tex_plane_slice = desc->Texture2D.PlaneSlice;
                break;
            case D3D12_RTV_DIMENSION_TEXTURE2DARRAY:
                args.tex_most_detailed_mip = desc->Texture2DArray.MipSlice;
                args.tex_first_array_slice = desc->Texture2DArray.FirstArraySlice;
                args.tex_array_size = desc->Texture2DArray.ArraySize;
                args.tex_plane_slice = desc->Texture2DArray.PlaneSlice;
                break;
            case D3D12_RTV_DIMENSION_TEXTURE2DMS:
                break;
            case D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY:
                args.tex_first_array_slice = desc->Texture2DMSArray.FirstArraySlice;
                args.tex_array_size = desc->Texture2DMSArray.ArraySize;
                break;
            case D3D12_RTV_DIMENSION_TEXTURE3D:
                args.tex_most_detailed_mip = desc->Texture3D.MipSlice;
                args.tex_first_array_slice = desc->Texture3D.FirstWSlice;
                args.tex_array_size = desc->Texture3D.WSize;
                break;
            default:
                break;
        }
    } else {
        args.view_dimension = 0u;
        args.tex_array_size = UINT32_MAX;
    }
    (void)mt4_call_unix(MT4_UNIX_CREATE_VIEW, &args);
}

static void STDMETHODCALLTYPE dev_create_dsv(
    ID3D12Device10 *iface, ID3D12Resource *res,
    const D3D12_DEPTH_STENCIL_VIEW_DESC *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    Mt4UnixCreateViewArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.kind = 4u; /* VIEW_KIND_DSV */
    args.resource = extract_mt4_handle((IUnknown *)res, MT4_OBJ_RESOURCE);
    args.dest_cpu_ptr = (uint64_t)dest.ptr;
    if (desc) {
        args.format = (uint32_t)desc->Format;
        args.view_dimension = (uint32_t)desc->ViewDimension;
        args.dsv_flags = (uint32_t)desc->Flags;
        switch (desc->ViewDimension) {
            case D3D12_DSV_DIMENSION_TEXTURE1D:
                args.tex_most_detailed_mip = desc->Texture1D.MipSlice;
                break;
            case D3D12_DSV_DIMENSION_TEXTURE1DARRAY:
                args.tex_most_detailed_mip = desc->Texture1DArray.MipSlice;
                args.tex_first_array_slice = desc->Texture1DArray.FirstArraySlice;
                args.tex_array_size = desc->Texture1DArray.ArraySize;
                break;
            case D3D12_DSV_DIMENSION_TEXTURE2D:
                args.tex_most_detailed_mip = desc->Texture2D.MipSlice;
                break;
            case D3D12_DSV_DIMENSION_TEXTURE2DARRAY:
                args.tex_most_detailed_mip = desc->Texture2DArray.MipSlice;
                args.tex_first_array_slice = desc->Texture2DArray.FirstArraySlice;
                args.tex_array_size = desc->Texture2DArray.ArraySize;
                break;
            case D3D12_DSV_DIMENSION_TEXTURE2DMS:
                break;
            case D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY:
                args.tex_first_array_slice = desc->Texture2DMSArray.FirstArraySlice;
                args.tex_array_size = desc->Texture2DMSArray.ArraySize;
                break;
            default:
                break;
        }
    } else {
        args.view_dimension = 0u;
        args.tex_array_size = UINT32_MAX;
    }
    (void)mt4_call_unix(MT4_UNIX_CREATE_VIEW, &args);
}

static void STDMETHODCALLTYPE dev_create_sampler(
    ID3D12Device10 *iface, const D3D12_SAMPLER_DESC *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!desc) return;
    Mt4UnixCreateViewArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.kind = 5u; /* VIEW_KIND_SAMPLER */
    args.dest_cpu_ptr = (uint64_t)dest.ptr;
    args.sampler_filter = (uint32_t)desc->Filter;
    args.sampler_addr[0] = (uint32_t)desc->AddressU;
    args.sampler_addr[1] = (uint32_t)desc->AddressV;
    args.sampler_addr[2] = (uint32_t)desc->AddressW;
    args.sampler_mip_lod_bias = desc->MipLODBias;
    args.sampler_max_aniso = desc->MaxAnisotropy;
    args.sampler_cmp_func = (uint32_t)desc->ComparisonFunc;
    args.sampler_min_lod = desc->MinLOD;
    args.sampler_max_lod = desc->MaxLOD;
    memcpy(args.sampler_border_color, desc->BorderColor, sizeof(args.sampler_border_color));
    (void)mt4_call_unix(MT4_UNIX_CREATE_VIEW, &args);
}

static void STDMETHODCALLTYPE dev_copy_descriptors_simple(
    ID3D12Device10 *iface, UINT count,
    D3D12_CPU_DESCRIPTOR_HANDLE dst, D3D12_CPU_DESCRIPTOR_HANDLE src,
    D3D12_DESCRIPTOR_HEAP_TYPE type) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (count == 0) return;
    Mt4UnixCopyDescriptorsSimpleArgs args;
    args.device = self->handle;
    args.num = count;
    args._pad = 0;
    args.dst_cpu = (uint64_t)dst.ptr;
    args.src_cpu = (uint64_t)src.ptr;
    args.heap_type = (uint32_t)type;
    args._pad2 = 0;
    (void)mt4_call_unix(MT4_UNIX_COPY_DESCRIPTORS_SIMPLE, &args);
}

static void STDMETHODCALLTYPE dev_copy_descriptors(
    ID3D12Device10 *iface,
    UINT dst_ranges, const D3D12_CPU_DESCRIPTOR_HANDLE *dst_starts, const UINT *dst_sizes,
    UINT src_ranges, const D3D12_CPU_DESCRIPTOR_HANDLE *src_starts, const UINT *src_sizes,
    D3D12_DESCRIPTOR_HEAP_TYPE type) {
    if ((dst_ranges > 0 && !dst_starts) || (src_ranges > 0 && !src_starts)) return;
    UINT di = 0, doff = 0, si = 0, soff = 0;
    while (di < dst_ranges && si < src_ranges) {
        UINT dcap = dst_sizes ? dst_sizes[di] : 1u;
        UINT scap = src_sizes ? src_sizes[si] : 1u;
        UINT drem = dcap - doff;
        UINT srem = scap - soff;
        UINT chunk = drem < srem ? drem : srem;
        if (chunk > 0) {
            D3D12_CPU_DESCRIPTOR_HANDLE d = { dst_starts[di].ptr + (SIZE_T)doff * MT4_DESCRIPTOR_STRIDE };
            D3D12_CPU_DESCRIPTOR_HANDLE s = { src_starts[si].ptr + (SIZE_T)soff * MT4_DESCRIPTOR_STRIDE };
            dev_copy_descriptors_simple(iface, chunk, d, s, type);
            doff += chunk;
            soff += chunk;
        }
        if (doff >= dcap) { ++di; doff = 0; }
        if (soff >= scap) { ++si; soff = 0; }
    }
}

static void calc_copyable_footprints_impl(
    const D3D12_RESOURCE_DESC *desc,
    UINT first_sub,
    UINT num_subs,
    UINT64 base_offset,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT *layouts,
    UINT *row_counts,
    UINT64 *row_sizes,
    UINT64 *total_bytes)
{
    if (!desc) return;
    UINT bb = 4, bw = 1, bh = 1;
    UINT8 planes = 1;
    BOOL is_depth = FALSE, is_bc = FALSE;
    dxgi_format_layout(desc->Format, &bb, &bw, &bh, &planes, &is_depth, &is_bc);
    (void)is_depth; (void)is_bc;

    UINT mips = desc->MipLevels;
    if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        mips = 1;
    } else if (mips == 0) {
        UINT64 maxd = desc->Width;
        if (desc->Height > maxd) maxd = desc->Height;
        if (desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && desc->DepthOrArraySize > maxd) {
            maxd = desc->DepthOrArraySize;
        }
        mips = 1;
        while (maxd > 1) { maxd >>= 1; ++mips; }
    }
    UINT array_slices = (desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D)
        ? 1u
        : (desc->DepthOrArraySize ? (UINT)desc->DepthOrArraySize : 1u);
    UINT subs_per_plane = mips * array_slices;

    UINT64 rel_offset = 0;
    UINT64 max_rel_end = 0;
    UINT total_subs = subs_per_plane * (UINT)planes;
    BOOL bad_desc = (desc->Width == 0) ||
        (desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && desc->Height == 0) ||
        (desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && desc->Height != 1) ||
        (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && (desc->Format != DXGI_FORMAT_UNKNOWN || desc->Height != 1 || desc->DepthOrArraySize != 1 || desc->MipLevels > 1)) ||
        (desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && desc->Format == DXGI_FORMAT_UNKNOWN) ||
        ((UINT64)first_sub + (UINT64)num_subs > (UINT64)total_subs);
    if (bad_desc) {
        for (UINT i = 0; i < num_subs; ++i) {
            if (layouts) {
                memset(&layouts[i], 0xFF, sizeof(layouts[i]));
            }
            if (row_counts) row_counts[i] = UINT_MAX;
            if (row_sizes) row_sizes[i] = UINT64_MAX;
        }
        if (total_bytes) *total_bytes = UINT64_MAX;
        return;
    }

    UINT row_align = (planes == 2 || desc->Format == DXGI_FORMAT_420_OPAQUE) ? 512u : 256u;

    for (UINT i = 0; i < num_subs; ++i) {
        UINT sub = first_sub + i;
        UINT plane = subs_per_plane ? (sub / subs_per_plane) : 0;
        UINT sub_in_plane = subs_per_plane ? (sub % subs_per_plane) : sub;
        UINT mip = sub_in_plane % mips;

        UINT sub_x_shift = 0, sub_y_shift = 0;
        UINT sub_bb = bb;
        DXGI_FORMAT sub_fmt = desc->Format;
        if (planes == 2) {
            if (desc->Format == DXGI_FORMAT_D24_UNORM_S8_UINT ||
                desc->Format == DXGI_FORMAT_R24G8_TYPELESS ||
                desc->Format == DXGI_FORMAT_R24_UNORM_X8_TYPELESS ||
                desc->Format == DXGI_FORMAT_X24_TYPELESS_G8_UINT ||
                desc->Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
                desc->Format == DXGI_FORMAT_R32G8X24_TYPELESS ||
                desc->Format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS ||
                desc->Format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT) {
                sub_bb = (plane == 0) ? 4u : 1u;
                sub_fmt = (plane == 0) ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_R8_TYPELESS;
            } else if (desc->Format == DXGI_FORMAT_NV12) {
                if (plane == 0) {
                    sub_bb = 1u;
                    sub_fmt = DXGI_FORMAT_R8_TYPELESS;
                } else {
                    sub_bb = 2u;
                    sub_fmt = DXGI_FORMAT_R8G8_TYPELESS;
                    sub_x_shift = 1;
                    sub_y_shift = 1;
                }
            } else if (desc->Format == DXGI_FORMAT_P010 || desc->Format == DXGI_FORMAT_P016) {
                if (plane == 0) {
                    sub_bb = 2u;
                    sub_fmt = DXGI_FORMAT_R16_TYPELESS;
                } else {
                    sub_bb = 4u;
                    sub_fmt = DXGI_FORMAT_R16G16_TYPELESS;
                    sub_x_shift = 1;
                    sub_y_shift = 1;
                }
            } else if (desc->Format == DXGI_FORMAT_NV11) {
                if (plane == 0) {
                    sub_bb = 1u;
                    sub_fmt = DXGI_FORMAT_R8_TYPELESS;
                } else {
                    sub_bb = 2u;
                    sub_fmt = DXGI_FORMAT_R8G8_TYPELESS;
                    sub_x_shift = 2;
                    sub_y_shift = 0;
                }
            }
        }

        UINT w = (UINT)((desc->Width >> (mip + sub_x_shift)) ? (desc->Width >> (mip + sub_x_shift)) : 1);
        UINT h = (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
            ? 1u
            : ((desc->Height >> (mip + sub_y_shift)) ? (desc->Height >> (mip + sub_y_shift)) : 1u);
        UINT d = (desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D)
            ? ((desc->DepthOrArraySize >> mip) ? (desc->DepthOrArraySize >> mip) : 1u)
            : 1u;

        UINT blocks_w = (w + bw - 1u) / bw;
        UINT blocks_h = (h + bh - 1u) / bh;
        UINT fp_w = (bw > 1u) ? (blocks_w * bw) : w;
        UINT fp_h = (bh > 1u) ? (blocks_h * bh) : h;
        UINT64 row_sz = (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
            ? desc->Width
            : ((UINT64)blocks_w * (UINT64)sub_bb);
        UINT row_pitch = (UINT)((row_sz + (UINT64)(row_align - 1u)) & ~(UINT64)(row_align - 1u));

        if (i > 0) {
            rel_offset = (rel_offset + 511ull) & ~511ull;
        }
        if (layouts) {
            layouts[i].Offset = base_offset + rel_offset;
            layouts[i].Footprint.Format = sub_fmt;
            layouts[i].Footprint.Width = fp_w;
            layouts[i].Footprint.Height = fp_h;
            layouts[i].Footprint.Depth = d;
            layouts[i].Footprint.RowPitch = row_pitch;
        }
        if (row_counts) row_counts[i] = blocks_h;
        if (row_sizes) row_sizes[i] = row_sz;

        UINT64 slice_sz = blocks_h > 0
            ? (((UINT64)blocks_h - 1ull) * (UINT64)row_pitch + row_sz)
            : 0ull;
        UINT64 slice_align = 256ull * (UINT64)planes;
        UINT64 slice_stride = (slice_sz + slice_align - 1ull) & ~(slice_align - 1ull);
        UINT64 sub_size = d > 0 ? (((UINT64)d - 1ull) * slice_stride + slice_sz) : 0ull;
        max_rel_end = rel_offset + sub_size;
        rel_offset = max_rel_end;
    }
    if (total_bytes) *total_bytes = num_subs > 0 ? max_rel_end : 0ull;
}

static void desc1_to_desc0(const D3D12_RESOURCE_DESC1 *d1, D3D12_RESOURCE_DESC *d0) {
    d0->Dimension = d1->Dimension;
    d0->Alignment = d1->Alignment;
    d0->Width = d1->Width;
    d0->Height = d1->Height;
    d0->DepthOrArraySize = d1->DepthOrArraySize;
    d0->MipLevels = d1->MipLevels;
    d0->Format = d1->Format;
    d0->SampleDesc = d1->SampleDesc;
    d0->Layout = d1->Layout;
    d0->Flags = d1->Flags;
}

static D3D12_RESOURCE_STATES barrier_layout_to_state(D3D12_BARRIER_LAYOUT layout) {
    switch (layout) {
        case D3D12_BARRIER_LAYOUT_RENDER_TARGET: return D3D12_RESOURCE_STATE_RENDER_TARGET;
        case D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS: return D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        case D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE: return D3D12_RESOURCE_STATE_DEPTH_WRITE;
        case D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ: return D3D12_RESOURCE_STATE_DEPTH_READ;
        case D3D12_BARRIER_LAYOUT_SHADER_RESOURCE:
        case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE:
        case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE:
            return D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        case D3D12_BARRIER_LAYOUT_COPY_SOURCE:
        case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE:
        case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE:
            return D3D12_RESOURCE_STATE_COPY_SOURCE;
        case D3D12_BARRIER_LAYOUT_COPY_DEST:
        case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST:
        case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST:
            return D3D12_RESOURCE_STATE_COPY_DEST;
        case D3D12_BARRIER_LAYOUT_PRESENT: return D3D12_RESOURCE_STATE_PRESENT;
        default: return D3D12_RESOURCE_STATE_COMMON;
    }
}

static D3D12_RESOURCE_ALLOCATION_INFO calc_single_res_alloc_info(
    Mt4D3D12Device *self, const D3D12_RESOURCE_DESC *d) {
    if (self && self->handle && d) {
        Mt4UnixGetResourceAllocationInfoArgs uargs;
        memset(&uargs, 0, sizeof(uargs));
        uargs.device = self->handle;
        uargs.dimension = (uint32_t)d->Dimension;
        uargs.resource_flags = (uint32_t)d->Flags;
        uargs.alignment = d->Alignment;
        uargs.width = d->Width;
        uargs.height = d->Height;
        uargs.depth_or_array_size = d->DepthOrArraySize;
        uargs.mip_levels = d->MipLevels;
        uargs.format = (uint32_t)d->Format;
        uargs.sample_count = d->SampleDesc.Count;
        uargs.sample_quality = d->SampleDesc.Quality;
        uargs.layout = (uint32_t)d->Layout;
        if (SUCCEEDED(mt4_call_unix(MT4_UNIX_GET_RESOURCE_ALLOCATION_INFO, &uargs))) {
            D3D12_RESOURCE_ALLOCATION_INFO info;
            info.SizeInBytes = uargs.out_size_in_bytes;
            info.Alignment = uargs.out_alignment;
            return info;
        }
    }
    D3D12_RESOURCE_ALLOCATION_INFO info;
    if (d->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER &&
        d->Alignment != 0 && d->Alignment != 65536ull) {
        info.SizeInBytes = UINT64_MAX;
        info.Alignment = 65536ull;
        return info;
    }
    UINT64 align = d->Alignment;
    if (align == 0) {
        align = (d->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && d->SampleDesc.Count > 1)
            ? 4194304ull
            : 65536ull;
    }

    UINT64 sz = 0;
    if (d->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        sz = (d->Width + 255ull) & ~255ull;
        if (sz == 0) sz = 256ull;
    } else {
        UINT mips = d->MipLevels;
        if (mips == 0) {
            UINT64 maxd = d->Width > d->Height ? d->Width : d->Height;
            mips = 1;
            while (maxd > 1) { maxd >>= 1; ++mips; }
        }
        UINT array_slices = (d->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D)
            ? 1u
            : (d->DepthOrArraySize ? (UINT)d->DepthOrArraySize : 1u);
        UINT subs = mips * array_slices;
        UINT64 footprints_total = 0;
        calc_copyable_footprints_impl(d, 0, subs, 0, NULL, NULL, NULL, &footprints_total);
        UINT samples = d->SampleDesc.Count ? d->SampleDesc.Count : 1u;
        sz = footprints_total * (UINT64)samples;
        if (d->Alignment == 4096ull) {
            UINT bb = 4, bw = 1, bh = 1;
            dxgi_format_layout(d->Format, &bb, &bw, &bh, NULL, NULL, NULL);
            UINT64 bx = (d->Width + bw - 1ull) / bw;
            UINT64 by = ((UINT64)d->Height + bh - 1ull) / bh;
            UINT64 slice0 = bx * by * (UINT64)bb;
            if (samples > 1u || slice0 > 65536ull) {
                info.SizeInBytes = UINT64_MAX;
                info.Alignment = 65536ull;
                return info;
            }
        }
    }
    info.SizeInBytes = (sz + align - 1ull) & ~(align - 1ull);
    if (info.SizeInBytes == 0) info.SizeInBytes = align;
    info.Alignment = align;
    return info;
}

static D3D12_RESOURCE_ALLOCATION_INFO *STDMETHODCALLTYPE dev_get_res_alloc_info(
    ID3D12Device10 *iface, D3D12_RESOURCE_ALLOCATION_INFO *__ret,
    UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC *descs) {
    (void)iface; (void)visible_mask;
    if (!__ret) return NULL;
    if (count == 0) {
        __ret->SizeInBytes = 0;
        __ret->Alignment = 1;
        return __ret;
    }
    if (!descs) {
        __ret->SizeInBytes = 0;
        __ret->Alignment = 0;
        return __ret;
    }
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    UINT64 total = 0;
    UINT64 max_align = 1ull;
    for (UINT i = 0; i < count; ++i) {
        D3D12_RESOURCE_ALLOCATION_INFO one = calc_single_res_alloc_info(self, &descs[i]);
        if (one.SizeInBytes == UINT64_MAX) {
            __ret->SizeInBytes = UINT64_MAX;
            __ret->Alignment = 65536ull;
            return __ret;
        }
        if (one.Alignment > max_align) max_align = one.Alignment;
        total = (total + one.Alignment - 1ull) & ~(one.Alignment - 1ull);
        total += one.SizeInBytes;
    }
    __ret->SizeInBytes = total;
    __ret->Alignment = max_align;
    return __ret;
}

static D3D12_HEAP_PROPERTIES *STDMETHODCALLTYPE dev_get_custom_heap_props(
    ID3D12Device10 *iface, D3D12_HEAP_PROPERTIES *__ret, UINT node_mask, D3D12_HEAP_TYPE type) {
    (void)iface;
    memset(__ret, 0, sizeof(*__ret));
    __ret->Type = D3D12_HEAP_TYPE_CUSTOM;
    __ret->CPUPageProperty = (type == D3D12_HEAP_TYPE_DEFAULT)
        ? D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE
        : D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
    __ret->MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    __ret->CreationNodeMask = node_mask ? node_mask : 1;
    __ret->VisibleNodeMask = node_mask ? node_mask : 1;
    return __ret;
}

static HRESULT STDMETHODCALLTYPE dev_create_committed_resource(
    ID3D12Device10 *iface,
    const D3D12_HEAP_PROPERTIES *heap_props,
    D3D12_HEAP_FLAGS heap_flags,
    const D3D12_RESOURCE_DESC *desc,
    D3D12_RESOURCE_STATES initial_state,
    const D3D12_CLEAR_VALUE *clear_val,
    REFIID riid,
    void **ppv)
{
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!heap_props || !desc) return E_INVALIDARG;
    if (ppv) *ppv = NULL;
    if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER &&
        desc->Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR) {
        return E_INVALIDARG;
    }
    if ((heap_flags & D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH) != 0 &&
        (heap_props->Type != D3D12_HEAP_TYPE_CUSTOM ||
         heap_props->CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_WRITE_BACK ||
         heap_props->MemoryPoolPreference != D3D12_MEMORY_POOL_L0)) {
        return E_INVALIDARG;
    }

    Mt4UnixCreateCommittedResourceArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.heap_type = (uint32_t)heap_props->Type;
    args.heap_flags = (uint32_t)heap_flags;
    args.dimension = (uint32_t)desc->Dimension;
    args.resource_flags = (uint32_t)desc->Flags;
    args.alignment = desc->Alignment;
    args.width = desc->Width;
    args.height = desc->Height;
    args.depth_or_array_size = desc->DepthOrArraySize;
    args.mip_levels = desc->MipLevels;
    args.format = (uint32_t)desc->Format;
    args.sample_count = desc->SampleDesc.Count;
    args.sample_quality = desc->SampleDesc.Quality;
    args.layout = (uint32_t)desc->Layout;
    args.initial_state = (uint32_t)initial_state;
    if (clear_val) {
        args.has_clear_value = 1;
        args.clear_format = (uint32_t)clear_val->Format;
        args.clear_depth = clear_val->DepthStencil.Depth;
        args.clear_stencil = clear_val->DepthStencil.Stencil;
        memcpy(args.clear_color, clear_val->Color, sizeof(args.clear_color));
    }

    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_COMMITTED_RESOURCE, &args);
    if (FAILED(hr)) return hr;

    if (!ppv) {
        mt4_destroy_handle(args.out_resource, MT4_OBJ_RESOURCE);
        return S_FALSE;
    }

    hr = create_resource_wrapper(
        self, args.out_resource, desc, heap_props->Type, heap_flags,
        args.out_gpu_va, args.out_cpu_ptr, TRUE, NULL, riid, ppv);
    if (FAILED(hr)) {
        mt4_destroy_handle(args.out_resource, MT4_OBJ_RESOURCE);
        return hr;
    }
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dev_create_heap(
    ID3D12Device10 *iface, const D3D12_HEAP_DESC *desc, REFIID riid, void **ppv) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!desc || !ppv) return E_INVALIDARG;
    *ppv = NULL;
    if (desc->Properties.CreationNodeMask > 1u || desc->Properties.VisibleNodeMask > 1u) {
        return E_INVALIDARG;
    }

    Mt4UnixCreateHeapArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.size_in_bytes = desc->SizeInBytes;
    args.alignment = desc->Alignment;
    args.heap_type = (uint32_t)desc->Properties.Type;
    args.heap_flags = (uint32_t)desc->Flags;
    args.cpu_page_property = (uint32_t)desc->Properties.CPUPageProperty;
    args.memory_pool = (uint32_t)desc->Properties.MemoryPoolPreference;
    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_HEAP, &args);
    if (FAILED(hr)) return hr;

    Mt4D3D12Heap *h = (Mt4D3D12Heap *)calloc(1, sizeof(Mt4D3D12Heap));
    if (!h) {
        mt4_destroy_handle(args.out_heap, MT4_OBJ_HEAP);
        return E_OUTOFMEMORY;
    }
    h->lpVtbl = &g_heap_vtbl;
    init_mt4_shim(&h->mt4, h, MT4_OBJ_HEAP);
    h->refcount = 1;
    h->handle = args.out_heap;
    h->device = self;
    iface->lpVtbl->AddRef(iface);
    h->desc = *desc;
    if (h->desc.Alignment == 0) h->desc.Alignment = 65536ull;
    if (h->desc.Properties.CreationNodeMask == 0) h->desc.Properties.CreationNodeMask = 1u;
    if (h->desc.Properties.VisibleNodeMask == 0) h->desc.Properties.VisibleNodeMask = 1u;

    hr = ((ID3D12Heap1 *)h)->lpVtbl->QueryInterface((ID3D12Heap1 *)h, riid, ppv);
    ((ID3D12Heap1 *)h)->lpVtbl->Release((ID3D12Heap1 *)h);
    return hr;
}

static HRESULT STDMETHODCALLTYPE dev_create_placed_resource(
    ID3D12Device10 *iface, ID3D12Heap *heap, UINT64 off, const D3D12_RESOURCE_DESC *desc,
    D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE *cv, REFIID riid, void **ppv) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!heap || !desc || !ppv) return E_INVALIDARG;
    *ppv = NULL;

    uint64_t heap_h = extract_mt4_handle((IUnknown *)heap, MT4_OBJ_HEAP);
    if (!heap_h) return E_INVALIDARG;

    Mt4UnixCreatePlacedResourceArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.heap = heap_h;
    args.heap_offset = off;
    args.dimension = (uint32_t)desc->Dimension;
    args.resource_flags = (uint32_t)desc->Flags;
    args.alignment = desc->Alignment;
    args.width = desc->Width;
    args.height = desc->Height;
    args.depth_or_array_size = desc->DepthOrArraySize;
    args.mip_levels = desc->MipLevels;
    args.format = (uint32_t)desc->Format;
    args.sample_count = desc->SampleDesc.Count;
    args.sample_quality = desc->SampleDesc.Quality;
    args.layout = (uint32_t)desc->Layout;
    args.initial_state = (uint32_t)state;
    if (cv) {
        args.has_clear_value = 1;
        args.clear_format = (uint32_t)cv->Format;
        args.clear_depth = cv->DepthStencil.Depth;
        args.clear_stencil = cv->DepthStencil.Stencil;
        memcpy(args.clear_color, cv->Color, sizeof(args.clear_color));
    }

    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_PLACED_RESOURCE, &args);
    if (FAILED(hr)) return hr;

    D3D12_HEAP_DESC hdesc;
    memset(&hdesc, 0, sizeof(hdesc));
    heap->lpVtbl->GetDesc(heap, &hdesc);

    hr = create_resource_wrapper(
        self, args.out_resource, desc, hdesc.Properties.Type, hdesc.Flags,
        args.out_gpu_va, args.out_cpu_ptr, TRUE, NULL, riid, ppv);
    if (FAILED(hr)) {
        mt4_destroy_handle(args.out_resource, MT4_OBJ_RESOURCE);
        return hr;
    }
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dev_create_reserved_resource(
    ID3D12Device10 *iface, const D3D12_RESOURCE_DESC *desc, D3D12_RESOURCE_STATES state,
    const D3D12_CLEAR_VALUE *cv, REFIID riid, void **ppv) {
    (void)iface; (void)desc; (void)state; (void)cv; (void)riid;
    if (ppv) *ppv = NULL;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dev_create_shared_handle(
    ID3D12Device10 *iface, ID3D12DeviceChild *obj, const SECURITY_ATTRIBUTES *attr,
    DWORD access, const WCHAR *name, HANDLE *h) {
    (void)iface; (void)obj; (void)attr; (void)access; (void)name;
    if (h) *h = NULL;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dev_open_shared_handle(
    ID3D12Device10 *iface, HANDLE h, REFIID riid, void **obj) {
    (void)iface; (void)h; (void)riid;
    if (obj) *obj = NULL;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dev_open_shared_handle_name(
    ID3D12Device10 *iface, const WCHAR *name, DWORD access, HANDLE *h) {
    (void)iface; (void)name; (void)access;
    if (h) *h = NULL;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dev_make_resident(
    ID3D12Device10 *iface, UINT count, ID3D12Pageable *const *objs) {
    (void)iface; (void)count; (void)objs;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dev_evict(
    ID3D12Device10 *iface, UINT count, ID3D12Pageable *const *objs) {
    (void)iface; (void)count; (void)objs;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dev_create_fence(
    ID3D12Device10 *iface, UINT64 initial_value, D3D12_FENCE_FLAGS flags, REFIID riid, void **ppv) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (ppv) *ppv = NULL;
    Mt4UnixCreateFenceArgs args;
    args.device = self->handle;
    args.initial_value = initial_value;
    args.flags = (uint32_t)flags;
    args._pad = 0;
    args.out_fence = 0;
    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_FENCE, &args);
    if (FAILED(hr)) return hr;
    if (!ppv) {
        mt4_destroy_handle(args.out_fence, MT4_OBJ_FENCE);
        return S_FALSE;
    }

    Mt4D3D12Fence *f = (Mt4D3D12Fence *)calloc(1, sizeof(Mt4D3D12Fence));
    if (!f) {
        mt4_destroy_handle(args.out_fence, MT4_OBJ_FENCE);
        return E_OUTOFMEMORY;
    }
    f->lpVtbl = &g_fence_vtbl;
    init_mt4_shim(&f->mt4, f, MT4_OBJ_FENCE);
    f->refcount = 1;
    f->handle = args.out_fence;
    f->device = self;
    iface->lpVtbl->AddRef(iface);
    f->flags = flags;

    hr = ((ID3D12Fence1 *)f)->lpVtbl->QueryInterface((ID3D12Fence1 *)f, riid, ppv);
    ((ID3D12Fence1 *)f)->lpVtbl->Release((ID3D12Fence1 *)f);
    return hr;
}

static HRESULT STDMETHODCALLTYPE dev_get_removed_reason(ID3D12Device10 *iface) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    return (HRESULT)self->removed_reason;
}

static void STDMETHODCALLTYPE dev_get_copyable_footprints(
    ID3D12Device10 *iface,
    const D3D12_RESOURCE_DESC *desc,
    UINT first_sub,
    UINT num_subs,
    UINT64 base_offset,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT *layouts,
    UINT *row_counts,
    UINT64 *row_sizes,
    UINT64 *total_bytes)
{
    (void)iface;
    calc_copyable_footprints_impl(
        desc, first_sub, num_subs, base_offset,
        layouts, row_counts, row_sizes, total_bytes);
}

static HRESULT STDMETHODCALLTYPE dev_create_query_heap(
    ID3D12Device10 *iface, const D3D12_QUERY_HEAP_DESC *desc, REFIID riid, void **ppv) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!desc || !ppv) return E_INVALIDARG;
    *ppv = NULL;

    Mt4UnixCreateQueryHeapArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.query_type = (uint32_t)desc->Type;
    args.count = desc->Count;
    args.node_mask = desc->NodeMask;
    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_QUERY_HEAP, &args);
    if (FAILED(hr)) return hr;

    Mt4D3D12QueryHeap *qh = (Mt4D3D12QueryHeap *)calloc(1, sizeof(Mt4D3D12QueryHeap));
    if (!qh) {
        mt4_destroy_handle(args.out_query_heap, MT4_OBJ_QUERY_HEAP);
        return E_OUTOFMEMORY;
    }
    qh->lpVtbl = &g_qheap_vtbl;
    init_mt4_shim(&qh->mt4, qh, MT4_OBJ_QUERY_HEAP);
    qh->refcount = 1;
    qh->handle = args.out_query_heap;
    qh->device = self;
    iface->lpVtbl->AddRef(iface);

    hr = ((ID3D12QueryHeap *)qh)->lpVtbl->QueryInterface((ID3D12QueryHeap *)qh, riid, ppv);
    ((ID3D12QueryHeap *)qh)->lpVtbl->Release((ID3D12QueryHeap *)qh);
    return hr;
}

static HRESULT STDMETHODCALLTYPE dev_set_stable_power(ID3D12Device10 *iface, WINBOOL enable) {
    (void)iface; (void)enable;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dev_create_command_signature(
    ID3D12Device10 *iface, const D3D12_COMMAND_SIGNATURE_DESC *desc,
    ID3D12RootSignature *rs, REFIID riid, void **ppv) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!desc || !ppv) return E_INVALIDARG;
    *ppv = NULL;
    if (desc->NumArgumentDescs == 0 || !desc->pArgumentDescs) return E_INVALIDARG;

    uint64_t rs_h = rs ? extract_mt4_handle((IUnknown *)rs, MT4_OBJ_ROOT_SIGNATURE) : 0;
    Mt4IndirectArgumentWire stack_args[16];
    Mt4IndirectArgumentWire *wire_args = stack_args;
    if (desc->NumArgumentDescs > 16) {
        wire_args = (Mt4IndirectArgumentWire *)calloc(
            desc->NumArgumentDescs, sizeof(Mt4IndirectArgumentWire));
        if (!wire_args) return E_OUTOFMEMORY;
    } else {
        memset(wire_args, 0, sizeof(Mt4IndirectArgumentWire) * desc->NumArgumentDescs);
    }

    for (UINT i = 0; i < desc->NumArgumentDescs; ++i) {
        const D3D12_INDIRECT_ARGUMENT_DESC *src = &desc->pArgumentDescs[i];
        wire_args[i].arg_type = (uint32_t)src->Type;
        switch (src->Type) {
            case D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW:
                wire_args[i].u0 = src->VertexBuffer.Slot;
                break;
            case D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT:
                wire_args[i].u0 = src->Constant.RootParameterIndex;
                wire_args[i].u1 = src->Constant.DestOffsetIn32BitValues;
                wire_args[i].u2 = src->Constant.Num32BitValuesToSet;
                break;
            case D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW:
                wire_args[i].u0 = src->ConstantBufferView.RootParameterIndex;
                break;
            case D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW:
                wire_args[i].u0 = src->ShaderResourceView.RootParameterIndex;
                break;
            case D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW:
                wire_args[i].u0 = src->UnorderedAccessView.RootParameterIndex;
                break;
            default:
                break;
        }
    }

    Mt4UnixCreateCommandSignatureArgs args;
    memset(&args, 0, sizeof(args));
    args.device = self->handle;
    args.root_signature = rs_h;
    args.byte_stride = desc->ByteStride;
    args.num_arguments = desc->NumArgumentDescs;
    args.node_mask = desc->NodeMask;
    args.args_ptr = wire_args;
    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_COMMAND_SIGNATURE, &args);
    if (wire_args != stack_args) free(wire_args);
    if (FAILED(hr)) return hr;

    Mt4D3D12CommandSignature *cs =
        (Mt4D3D12CommandSignature *)calloc(1, sizeof(Mt4D3D12CommandSignature));
    if (!cs) {
        mt4_destroy_handle(args.out_cmd_sig, MT4_OBJ_COMMAND_SIGNATURE);
        return E_OUTOFMEMORY;
    }
    cs->lpVtbl = &g_cmdsig_vtbl;
    init_mt4_shim(&cs->mt4, cs, MT4_OBJ_COMMAND_SIGNATURE);
    cs->refcount = 1;
    cs->handle = args.out_cmd_sig;
    cs->device = self;
    iface->lpVtbl->AddRef(iface);

    hr = ((ID3D12CommandSignature *)cs)->lpVtbl->QueryInterface(
        (ID3D12CommandSignature *)cs, riid, ppv);
    ((ID3D12CommandSignature *)cs)->lpVtbl->Release((ID3D12CommandSignature *)cs);
    return hr;
}

static void STDMETHODCALLTYPE dev_get_resource_tiling(
    ID3D12Device10 *iface, ID3D12Resource *res, UINT *total,
    D3D12_PACKED_MIP_INFO *packed, D3D12_TILE_SHAPE *shape,
    UINT *cnt, UINT first, D3D12_SUBRESOURCE_TILING *tilings) {
    (void)iface; (void)res; (void)total; (void)packed;
    (void)shape; (void)cnt; (void)first; (void)tilings;
}

static LUID *STDMETHODCALLTYPE dev_get_adapter_luid(ID3D12Device10 *iface, LUID *__ret) {
    (void)iface;
    Mt4UnixQueryAdapterInfoArgs args;
    memset(&args, 0, sizeof(args));
    if (SUCCEEDED(mt4_call_unix(MT4_UNIX_QUERY_ADAPTER_INFO, &args))) {
        __ret->LowPart = args.out_luid_low;
        __ret->HighPart = args.out_luid_high;
    } else {
        __ret->LowPart = 0;
        __ret->HighPart = 0;
    }
    return __ret;
}

/* ID3D12Device1 */
static HRESULT STDMETHODCALLTYPE dev_create_pipeline_library(
    ID3D12Device10 *iface, const void *blob, SIZE_T blob_size, REFIID riid, void **lib) {
    (void)iface; (void)blob; (void)blob_size; (void)riid;
    if (lib) *lib = NULL;
    return DXGI_ERROR_UNSUPPORTED;
}

static HRESULT STDMETHODCALLTYPE dev_set_event_on_multiple_fence_completion(
    ID3D12Device10 *iface, ID3D12Fence *const *fences, const UINT64 *values,
    UINT count, D3D12_MULTIPLE_FENCE_WAIT_FLAGS flags, HANDLE event) {
    (void)iface;
    if (count == 0 || !fences || !values) return E_INVALIDARG;
    if ((flags & ~D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY) != 0) return E_INVALIDARG;
    for (UINT i = 0; i < count; ++i) {
        if (!fences[i]) return E_INVALIDARG;
    }
    if (count == 1) {
        return fences[0]->lpVtbl->SetEventOnCompletion(fences[0], values[0], event);
    }

    BOOL wait_any = (flags & D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY) != 0;
    Mt4FenceWaitEntry entry;
    memset(&entry, 0, sizeof(entry));
    entry.count = count;
    entry.wait_any = wait_any;
    if (count > 4) {
        entry.handles = (uint64_t *)calloc(count, sizeof(uint64_t));
        entry.values = (UINT64 *)calloc(count, sizeof(UINT64));
        if (!entry.handles || !entry.values) {
            free(entry.handles);
            free(entry.values);
            return E_OUTOFMEMORY;
        }
    }
    uint64_t *eh = wait_entry_handles(&entry);
    UINT64 *ev = wait_entry_values(&entry);
    for (UINT i = 0; i < count; ++i) {
        uint64_t h = extract_mt4_handle((IUnknown *)fences[i], MT4_OBJ_FENCE);
        if (!h) {
            free(entry.handles);
            free(entry.values);
            return E_INVALIDARG;
        }
        eh[i] = h;
        ev[i] = values[i];
    }

    if (wait_entry_is_satisfied(&entry)) {
        free(entry.handles);
        free(entry.values);
        if (g_fence_wait_q.init_ok) fence_flush_satisfied_waiters();
        if (event) SetEvent(event);
        return S_OK;
    }

    HANDLE sync_ev = NULL;
    HANDLE target_ev = event;
    if (!target_ev) {
        sync_ev = CreateEventW(NULL, FALSE, FALSE, NULL);
        if (!sync_ev) {
            free(entry.handles);
            free(entry.values);
            return E_OUTOFMEMORY;
        }
        target_ev = sync_ev;
    }

    InitOnceExecuteOnce(&g_fence_wait_q.init_once, init_fence_wait_queue, NULL, NULL);
    if (!g_fence_wait_q.init_ok) {
        if (sync_ev) CloseHandle(sync_ev);
        free(entry.handles);
        free(entry.values);
        return E_FAIL;
    }

    EnterCriticalSection(&g_fence_wait_q.cs);
    if (g_fence_wait_q.stop) {
        LeaveCriticalSection(&g_fence_wait_q.cs);
        if (sync_ev) CloseHandle(sync_ev);
        free(entry.handles);
        free(entry.values);
        return E_FAIL;
    }
    if (wait_entry_is_satisfied(&entry)) {
        LeaveCriticalSection(&g_fence_wait_q.cs);
        free(entry.handles);
        free(entry.values);
        fence_flush_satisfied_waiters();
        if (event) SetEvent(event);
        if (sync_ev) CloseHandle(sync_ev);
        return S_OK;
    }
    if (g_fence_wait_q.count == g_fence_wait_q.cap) {
        size_t new_cap = g_fence_wait_q.cap ? g_fence_wait_q.cap * 2 : 64;
        Mt4FenceWaitEntry *new_items = (Mt4FenceWaitEntry *)realloc(
            g_fence_wait_q.items, new_cap * sizeof(Mt4FenceWaitEntry));
        if (!new_items) {
            LeaveCriticalSection(&g_fence_wait_q.cs);
            if (sync_ev) CloseHandle(sync_ev);
            free(entry.handles);
            free(entry.values);
            return E_OUTOFMEMORY;
        }
        g_fence_wait_q.items = new_items;
        g_fence_wait_q.cap = new_cap;
    }
    entry.seq = ++g_fence_wait_q.next_seq;
    entry.hEvent = dup_event_handle(target_ev, &entry.owns_event);
    g_fence_wait_q.items[g_fence_wait_q.count++] = entry;
    WakeConditionVariable(&g_fence_wait_q.cv);
    LeaveCriticalSection(&g_fence_wait_q.cs);

    if (sync_ev) {
        WaitForSingleObject(sync_ev, 60000);
        CloseHandle(sync_ev);
    }
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE dev_set_residency_priority(
    ID3D12Device10 *iface, UINT count, ID3D12Pageable *const *objs,
    const D3D12_RESIDENCY_PRIORITY *priorities) {
    (void)iface; (void)count; (void)objs; (void)priorities;
    return S_OK;
}

/* ID3D12Device2: CreatePipelineState (subobject stream) */
static SIZE_T align_up_sz(SIZE_T val, SIZE_T align) {
    return (val + align - 1) & ~(align - 1);
}

static HRESULT STDMETHODCALLTYPE dev_create_pipeline_state_stream(
    ID3D12Device10 *iface, const D3D12_PIPELINE_STATE_STREAM_DESC *desc, REFIID riid, void **ppv) {
    if (!desc || !desc->pPipelineStateSubobjectStream || desc->SizeInBytes < 8 || !ppv) {
        if (ppv) *ppv = NULL;
        return E_INVALIDARG;
    }
    *ppv = NULL;

    const uint8_t *cur = (const uint8_t *)desc->pPipelineStateSubobjectStream;
    const uint8_t *end = cur + desc->SizeInBytes;

    D3D12_GRAPHICS_PIPELINE_STATE_DESC gfx;
    memset(&gfx, 0, sizeof(gfx));
    gfx.SampleMask = UINT32_MAX;
    gfx.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    gfx.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
    gfx.RasterizerState.DepthClipEnable = TRUE;
    gfx.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
    gfx.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    gfx.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    gfx.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    gfx.SampleDesc.Count = 1;

    D3D12_SHADER_BYTECODE cs = { NULL, 0 };
    uint64_t seen_mask = 0;
    BOOL has_gfx_entry = FALSE;
    BOOL has_gfx_shader = FALSE;
    BOOL has_cs_shader = FALSE;
    BOOL has_gfx_only_state = FALSE;

    while (cur + sizeof(UINT) <= end) {
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type =
            *(const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE *)cur;
        if ((unsigned)type < 64u) {
            uint64_t bit = 1ull << (unsigned)type;
            if (seen_mask & bit) return E_INVALIDARG;
            seen_mask |= bit;
        }
        if ((seen_mask & (1ull << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL)) &&
            (seen_mask & (1ull << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1))) {
            return E_INVALIDARG;
        }
        SIZE_T payload_off = 4;
        SIZE_T payload_sz = 0;
        SIZE_T payload_align = 4;
        switch (type) {
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE:
                payload_sz = sizeof(ID3D12RootSignature *);
                payload_align = _Alignof(ID3D12RootSignature *);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS:
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS:
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS:
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS:
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS:
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS:
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS:
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS:
                payload_sz = sizeof(D3D12_SHADER_BYTECODE);
                payload_align = _Alignof(D3D12_SHADER_BYTECODE);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT:
                payload_sz = sizeof(D3D12_STREAM_OUTPUT_DESC);
                payload_align = _Alignof(D3D12_STREAM_OUTPUT_DESC);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND:
                payload_sz = sizeof(D3D12_BLEND_DESC);
                payload_align = _Alignof(D3D12_BLEND_DESC);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK:
                payload_sz = sizeof(UINT);
                payload_align = _Alignof(UINT);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER:
                payload_sz = sizeof(D3D12_RASTERIZER_DESC);
                payload_align = _Alignof(D3D12_RASTERIZER_DESC);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL:
                payload_sz = sizeof(D3D12_DEPTH_STENCIL_DESC);
                payload_align = _Alignof(D3D12_DEPTH_STENCIL_DESC);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT:
                payload_sz = sizeof(D3D12_INPUT_LAYOUT_DESC);
                payload_align = _Alignof(D3D12_INPUT_LAYOUT_DESC);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE:
                payload_sz = sizeof(D3D12_INDEX_BUFFER_STRIP_CUT_VALUE);
                payload_align = _Alignof(D3D12_INDEX_BUFFER_STRIP_CUT_VALUE);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY:
                payload_sz = sizeof(D3D12_PRIMITIVE_TOPOLOGY_TYPE);
                payload_align = _Alignof(D3D12_PRIMITIVE_TOPOLOGY_TYPE);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS:
                payload_sz = sizeof(struct D3D12_RT_FORMAT_ARRAY);
                payload_align = _Alignof(struct D3D12_RT_FORMAT_ARRAY);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT:
                payload_sz = sizeof(DXGI_FORMAT);
                payload_align = _Alignof(DXGI_FORMAT);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC:
                payload_sz = sizeof(DXGI_SAMPLE_DESC);
                payload_align = _Alignof(DXGI_SAMPLE_DESC);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK:
                payload_sz = sizeof(UINT);
                payload_align = _Alignof(UINT);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO:
                payload_sz = sizeof(D3D12_CACHED_PIPELINE_STATE);
                payload_align = _Alignof(D3D12_CACHED_PIPELINE_STATE);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS:
                payload_sz = sizeof(D3D12_PIPELINE_STATE_FLAGS);
                payload_align = _Alignof(D3D12_PIPELINE_STATE_FLAGS);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1:
                payload_sz = sizeof(D3D12_DEPTH_STENCIL_DESC1);
                payload_align = _Alignof(D3D12_DEPTH_STENCIL_DESC1);
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING:
                payload_sz = sizeof(D3D12_VIEW_INSTANCING_DESC);
                payload_align = _Alignof(D3D12_VIEW_INSTANCING_DESC);
                break;
            default:
                return E_INVALIDARG;
        }
        payload_off = align_up_sz(payload_off, payload_align < 4 ? 4 : payload_align);
        if (cur + payload_off + payload_sz > end) return E_INVALIDARG;
        const uint8_t *val = cur + payload_off;
        switch (type) {
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE:
                gfx.pRootSignature = *(ID3D12RootSignature *const *)val;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS:
                gfx.VS = *(const D3D12_SHADER_BYTECODE *)val;
                if (gfx.VS.pShaderBytecode && gfx.VS.BytecodeLength > 0) {
                    has_gfx_entry = TRUE;
                    has_gfx_shader = TRUE;
                }
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS:
                gfx.PS = *(const D3D12_SHADER_BYTECODE *)val;
                if (gfx.PS.pShaderBytecode && gfx.PS.BytecodeLength > 0) has_gfx_shader = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS:
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS:
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS: {
                const D3D12_SHADER_BYTECODE *bc = (const D3D12_SHADER_BYTECODE *)val;
                if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS) gfx.DS = *bc;
                else if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS) gfx.HS = *bc;
                else gfx.GS = *bc;
                if (bc->pShaderBytecode && bc->BytecodeLength > 0) {
                    has_gfx_entry = TRUE;
                    has_gfx_shader = TRUE;
                }
                break;
            }
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS:
                cs = *(const D3D12_SHADER_BYTECODE *)val;
                if (cs.pShaderBytecode && cs.BytecodeLength > 0) has_cs_shader = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT:
                gfx.StreamOutput = *(const D3D12_STREAM_OUTPUT_DESC *)val;
                has_gfx_only_state = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE:
                gfx.IBStripCutValue = *(const D3D12_INDEX_BUFFER_STRIP_CUT_VALUE *)val;
                has_gfx_only_state = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND:
                gfx.BlendState = *(const D3D12_BLEND_DESC *)val;
                has_gfx_only_state = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK:
                gfx.SampleMask = *(const UINT *)val;
                has_gfx_only_state = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER:
                gfx.RasterizerState = *(const D3D12_RASTERIZER_DESC *)val;
                has_gfx_only_state = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL:
                gfx.DepthStencilState = *(const D3D12_DEPTH_STENCIL_DESC *)val;
                has_gfx_only_state = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1:
                memcpy(&gfx.DepthStencilState, val, sizeof(D3D12_DEPTH_STENCIL_DESC));
                has_gfx_only_state = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT:
                gfx.InputLayout = *(const D3D12_INPUT_LAYOUT_DESC *)val;
                has_gfx_only_state = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY:
                gfx.PrimitiveTopologyType = *(const D3D12_PRIMITIVE_TOPOLOGY_TYPE *)val;
                has_gfx_only_state = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS: {
                const struct D3D12_RT_FORMAT_ARRAY *rta =
                    (const struct D3D12_RT_FORMAT_ARRAY *)val;
                gfx.NumRenderTargets = rta->NumRenderTargets;
                memcpy(gfx.RTVFormats, rta->RTFormats, sizeof(gfx.RTVFormats));
                has_gfx_only_state = TRUE;
                break;
            }
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT:
                gfx.DSVFormat = *(const DXGI_FORMAT *)val;
                has_gfx_only_state = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC:
                gfx.SampleDesc = *(const DXGI_SAMPLE_DESC *)val;
                has_gfx_only_state = TRUE;
                break;
            case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK:
                gfx.NodeMask = *(const UINT *)val;
                break;
            default:
                break;
        }
        cur += align_up_sz(payload_off + payload_sz, sizeof(void *));
    }

    (void)has_gfx_only_state;
    if (has_cs_shader && has_gfx_entry) return E_INVALIDARG;
    if (!has_cs_shader && !has_gfx_shader) return E_INVALIDARG;
    if (has_cs_shader) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC cd;
        memset(&cd, 0, sizeof(cd));
        cd.pRootSignature = gfx.pRootSignature;
        cd.CS = cs;
        cd.NodeMask = gfx.NodeMask;
        return dev_create_compute_pso(iface, &cd, riid, ppv);
    }
    return dev_create_gfx_pso(iface, &gfx, riid, ppv);
}

/* ID3D12Device3 */
static HRESULT STDMETHODCALLTYPE dev_open_existing_heap_from_addr(
    ID3D12Device10 *iface, const void *addr, REFIID riid, void **heap) {
    (void)iface; (void)addr; (void)riid;
    if (heap) *heap = NULL;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dev_open_existing_heap_from_mapping(
    ID3D12Device10 *iface, HANDLE fm, REFIID riid, void **heap) {
    (void)iface; (void)fm; (void)riid;
    if (heap) *heap = NULL;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dev_enqueue_make_resident(
    ID3D12Device10 *iface, D3D12_RESIDENCY_FLAGS flags, UINT num_objs,
    ID3D12Pageable *const *objs, ID3D12Fence *fence, UINT64 fence_val) {
    (void)iface; (void)flags; (void)num_objs; (void)objs;
    if (fence) {
        return fence->lpVtbl->Signal(fence, fence_val);
    }
    return S_OK;
}

/* ID3D12Device4 */
static HRESULT STDMETHODCALLTYPE dev_create_command_list1(
    ID3D12Device10 *iface, UINT node_mask, D3D12_COMMAND_LIST_TYPE type,
    D3D12_COMMAND_LIST_FLAGS flags, REFIID riid, void **ppv) {
    (void)node_mask; (void)flags;
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    if (!ppv) return E_INVALIDARG;
    *ppv = NULL;

    Mt4D3D12CommandList *cl = (Mt4D3D12CommandList *)calloc(1, sizeof(Mt4D3D12CommandList));
    if (!cl) return E_OUTOFMEMORY;
    cl->lpVtbl = &g_cmdlist_vtbl;
    init_mt4_shim(&cl->mt4, cl, MT4_OBJ_COMMAND_LIST);
    cl->refcount = 1;
    cl->handle = 0;
    cl->device = self;
    iface->lpVtbl->AddRef(iface);
    cl->list_type = type;
    cl->is_closed = TRUE;

    HRESULT hr = ((ID3D12GraphicsCommandList7 *)cl)->lpVtbl->QueryInterface(
        (ID3D12GraphicsCommandList7 *)cl, riid, ppv);
    ((ID3D12GraphicsCommandList7 *)cl)->lpVtbl->Release((ID3D12GraphicsCommandList7 *)cl);
    return hr;
}

static HRESULT STDMETHODCALLTYPE dev_create_protected_resource_session(
    ID3D12Device10 *iface, const D3D12_PROTECTED_RESOURCE_SESSION_DESC *desc,
    REFIID riid, void **session) {
    (void)iface; (void)desc; (void)riid;
    if (session) *session = NULL;
    return DXGI_ERROR_UNSUPPORTED;
}

static HRESULT STDMETHODCALLTYPE dev_create_committed_resource1(
    ID3D12Device10 *iface,
    const D3D12_HEAP_PROPERTIES *heap_props, D3D12_HEAP_FLAGS heap_flags,
    const D3D12_RESOURCE_DESC *desc, D3D12_RESOURCE_STATES initial_state,
    const D3D12_CLEAR_VALUE *cv, ID3D12ProtectedResourceSession *prot,
    REFIID riid, void **ppv) {
    (void)prot;
    return dev_create_committed_resource(iface, heap_props, heap_flags, desc, initial_state, cv, riid, ppv);
}

static HRESULT STDMETHODCALLTYPE dev_create_heap1(
    ID3D12Device10 *iface, const D3D12_HEAP_DESC *desc,
    ID3D12ProtectedResourceSession *prot, REFIID riid, void **heap) {
    (void)prot;
    return dev_create_heap(iface, desc, riid, heap);
}

static HRESULT STDMETHODCALLTYPE dev_create_reserved_resource1(
    ID3D12Device10 *iface, const D3D12_RESOURCE_DESC *desc, D3D12_RESOURCE_STATES state,
    const D3D12_CLEAR_VALUE *cv, ID3D12ProtectedResourceSession *prot,
    REFIID riid, void **res) {
    (void)prot;
    return dev_create_reserved_resource(iface, desc, state, cv, riid, res);
}

static D3D12_RESOURCE_ALLOCATION_INFO *STDMETHODCALLTYPE dev_get_res_alloc_info1(
    ID3D12Device10 *iface, D3D12_RESOURCE_ALLOCATION_INFO *__ret,
    UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC *descs,
    D3D12_RESOURCE_ALLOCATION_INFO1 *info1) {
    (void)iface; (void)visible_mask;
    if (!__ret) return NULL;
    if (count == 0) {
        __ret->SizeInBytes = 0;
        __ret->Alignment = 1;
        return __ret;
    }
    if (!descs) {
        __ret->SizeInBytes = 0;
        __ret->Alignment = 0;
        return __ret;
    }
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    UINT64 total = 0;
    UINT64 max_align = 1ull;
    for (UINT i = 0; i < count; ++i) {
        D3D12_RESOURCE_ALLOCATION_INFO one = calc_single_res_alloc_info(self, &descs[i]);
        if (one.SizeInBytes == UINT64_MAX) {
            __ret->SizeInBytes = UINT64_MAX;
            __ret->Alignment = 65536ull;
            return __ret;
        }
        if (one.Alignment > max_align) max_align = one.Alignment;
        total = (total + one.Alignment - 1ull) & ~(one.Alignment - 1ull);
        if (info1) {
            info1[i].Offset = total;
            info1[i].Alignment = one.Alignment;
            info1[i].SizeInBytes = one.SizeInBytes;
        }
        total += one.SizeInBytes;
    }
    __ret->SizeInBytes = total;
    __ret->Alignment = max_align;
    return __ret;
}

/* ID3D12Device5..10 */
static HRESULT STDMETHODCALLTYPE dev_create_lifetime_tracker(
    ID3D12Device10 *iface, ID3D12LifetimeOwner *owner, REFIID riid, void **tracker) {
    (void)iface; (void)owner; (void)riid;
    if (tracker) *tracker = NULL;
    return E_NOTIMPL;
}
static void STDMETHODCALLTYPE dev_remove_device(ID3D12Device10 *iface) {
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    InterlockedCompareExchange(&self->removed_reason, (LONG)DXGI_ERROR_DEVICE_HUNG, S_OK);
}
static HRESULT STDMETHODCALLTYPE dev_enum_meta_commands(
    ID3D12Device10 *iface, UINT *cnt, D3D12_META_COMMAND_DESC *descs) {
    (void)iface; (void)descs;
    if (!cnt) return E_INVALIDARG;
    *cnt = 0;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dev_enum_meta_cmd_params(
    ID3D12Device10 *iface, REFGUID id, D3D12_META_COMMAND_PARAMETER_STAGE stage,
    UINT *sz, UINT *cnt, D3D12_META_COMMAND_PARAMETER_DESC *descs) {
    (void)iface; (void)id; (void)stage; (void)descs;
    if (sz) *sz = 0;
    if (cnt) *cnt = 0;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dev_create_meta_command(
    ID3D12Device10 *iface, REFGUID id, UINT nm, const void *d, SIZE_T sz, REFIID riid, void **ppv) {
    (void)iface; (void)id; (void)nm; (void)d; (void)sz; (void)riid;
    if (ppv) *ppv = NULL;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dev_create_state_object(
    ID3D12Device10 *iface, const D3D12_STATE_OBJECT_DESC *desc, REFIID riid, void **ppv) {
    (void)iface; (void)desc; (void)riid;
    if (ppv) *ppv = NULL;
    return E_NOTIMPL;
}
static void STDMETHODCALLTYPE dev_get_rt_prebuild_info(
    ID3D12Device10 *iface, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS *desc,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO *info) {
    (void)iface; (void)desc;
    if (info) memset(info, 0, sizeof(*info));
}
static D3D12_DRIVER_MATCHING_IDENTIFIER_STATUS STDMETHODCALLTYPE dev_check_driver_matching_id(
    ID3D12Device10 *iface, D3D12_SERIALIZED_DATA_TYPE t,
    const D3D12_SERIALIZED_DATA_DRIVER_MATCHING_IDENTIFIER *id) {
    (void)iface; (void)t; (void)id;
    return D3D12_DRIVER_MATCHING_IDENTIFIER_UNSUPPORTED_TYPE;
}
static HRESULT STDMETHODCALLTYPE dev_set_bg_processing_mode(
    ID3D12Device10 *iface, D3D12_BACKGROUND_PROCESSING_MODE m,
    D3D12_MEASUREMENTS_ACTION a, HANDLE ev, WINBOOL *more) {
    (void)iface; (void)m; (void)a; (void)ev;
    if (more) *more = FALSE;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dev_add_to_state_object(
    ID3D12Device10 *iface, const D3D12_STATE_OBJECT_DESC *add, ID3D12StateObject *so,
    REFIID riid, void **ppv) {
    (void)iface; (void)add; (void)so; (void)riid;
    if (ppv) *ppv = NULL;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE dev_create_protected_resource_session1(
    ID3D12Device10 *iface, const D3D12_PROTECTED_RESOURCE_SESSION_DESC1 *desc,
    REFIID riid, void **session) {
    (void)iface; (void)desc; (void)riid;
    if (session) *session = NULL;
    return DXGI_ERROR_UNSUPPORTED;
}

static D3D12_RESOURCE_ALLOCATION_INFO *STDMETHODCALLTYPE dev_get_res_alloc_info2(
    ID3D12Device10 *iface, D3D12_RESOURCE_ALLOCATION_INFO *__ret,
    UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC1 *descs1,
    D3D12_RESOURCE_ALLOCATION_INFO1 *info1) {
    (void)iface; (void)visible_mask;
    if (!__ret) return NULL;
    if (count > 0 && !descs1) {
        __ret->SizeInBytes = 0;
        __ret->Alignment = 0;
        return __ret;
    }
    Mt4D3D12Device *self = (Mt4D3D12Device *)iface;
    UINT64 total = 0;
    UINT64 max_align = 65536ull;
    for (UINT i = 0; i < count; ++i) {
        D3D12_RESOURCE_DESC d0;
        desc1_to_desc0(&descs1[i], &d0);
        D3D12_RESOURCE_ALLOCATION_INFO one = calc_single_res_alloc_info(self, &d0);
        if (one.SizeInBytes == UINT64_MAX) {
            __ret->SizeInBytes = UINT64_MAX;
            __ret->Alignment = 65536ull;
            return __ret;
        }
        if (one.Alignment > max_align) max_align = one.Alignment;
        total = (total + one.Alignment - 1ull) & ~(one.Alignment - 1ull);
        if (info1) {
            info1[i].Offset = total;
            info1[i].Alignment = one.Alignment;
            info1[i].SizeInBytes = one.SizeInBytes;
        }
        total += one.SizeInBytes;
    }
    __ret->SizeInBytes = total;
    __ret->Alignment = max_align;
    return __ret;
}

static HRESULT STDMETHODCALLTYPE dev_create_committed_resource2(
    ID3D12Device10 *iface,
    const D3D12_HEAP_PROPERTIES *heap_props, D3D12_HEAP_FLAGS heap_flags,
    const D3D12_RESOURCE_DESC1 *desc1, D3D12_RESOURCE_STATES initial_state,
    const D3D12_CLEAR_VALUE *cv, ID3D12ProtectedResourceSession *prot,
    REFIID riid, void **ppv) {
    (void)prot;
    if (!desc1) return E_INVALIDARG;
    D3D12_RESOURCE_DESC d0;
    desc1_to_desc0(desc1, &d0);
    return dev_create_committed_resource(iface, heap_props, heap_flags, &d0, initial_state, cv, riid, ppv);
}

static HRESULT STDMETHODCALLTYPE dev_create_placed_resource1(
    ID3D12Device10 *iface, ID3D12Heap *heap, UINT64 off,
    const D3D12_RESOURCE_DESC1 *desc1, D3D12_RESOURCE_STATES state,
    const D3D12_CLEAR_VALUE *cv, REFIID riid, void **ppv) {
    if (!desc1) return E_INVALIDARG;
    D3D12_RESOURCE_DESC d0;
    desc1_to_desc0(desc1, &d0);
    return dev_create_placed_resource(iface, heap, off, &d0, state, cv, riid, ppv);
}

static void STDMETHODCALLTYPE dev_create_sampler_feedback_uav(
    ID3D12Device10 *iface, ID3D12Resource *t, ID3D12Resource *fb, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
    (void)iface; (void)t; (void)fb; (void)dst;
}

static void STDMETHODCALLTYPE dev_get_copyable_footprints1(
    ID3D12Device10 *iface, const D3D12_RESOURCE_DESC1 *desc1,
    UINT first_sub, UINT num_subs, UINT64 base_offset,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT *layouts,
    UINT *row_counts, UINT64 *row_sizes, UINT64 *total_bytes) {
    (void)iface;
    if (!desc1) return;
    D3D12_RESOURCE_DESC d0;
    desc1_to_desc0(desc1, &d0);
    calc_copyable_footprints_impl(
        &d0, first_sub, num_subs, base_offset,
        layouts, row_counts, row_sizes, total_bytes);
}

static HRESULT STDMETHODCALLTYPE dev_create_shader_cache_session(
    ID3D12Device10 *iface, const D3D12_SHADER_CACHE_SESSION_DESC *desc, REFIID riid, void **session) {
    (void)iface; (void)desc; (void)riid;
    if (session) *session = NULL;
    return DXGI_ERROR_UNSUPPORTED;
}
static HRESULT STDMETHODCALLTYPE dev_shader_cache_control(
    ID3D12Device10 *iface, D3D12_SHADER_CACHE_KIND_FLAGS kinds, D3D12_SHADER_CACHE_CONTROL_FLAGS ctrl) {
    (void)iface; (void)kinds; (void)ctrl;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE dev_create_command_queue1(
    ID3D12Device10 *iface, const D3D12_COMMAND_QUEUE_DESC *desc,
    REFIID creator_id, REFIID riid, void **queue) {
    (void)creator_id;
    return dev_create_command_queue(iface, desc, riid, queue);
}

static HRESULT STDMETHODCALLTYPE dev_create_committed_resource3(
    ID3D12Device10 *iface,
    const D3D12_HEAP_PROPERTIES *heap_props, D3D12_HEAP_FLAGS heap_flags,
    const D3D12_RESOURCE_DESC1 *desc1, D3D12_BARRIER_LAYOUT initial_layout,
    const D3D12_CLEAR_VALUE *cv, ID3D12ProtectedResourceSession *prot,
    UINT32 cast_cnt, DXGI_FORMAT *cast_fmts, REFIID riid, void **ppv) {
    (void)prot;
    if (!desc1) return E_INVALIDARG;
    if (cast_cnt > 0 && !cast_fmts) return E_INVALIDARG;
    if (desc1->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        if (initial_layout != D3D12_BARRIER_LAYOUT_UNDEFINED) return E_INVALIDARG;
        for (UINT32 i = 0; i < cast_cnt; ++i) {
            if (cast_fmts[i] != DXGI_FORMAT_UNKNOWN) return E_INVALIDARG;
        }
    }
    D3D12_RESOURCE_DESC d0;
    desc1_to_desc0(desc1, &d0);
    return dev_create_committed_resource(
        iface, heap_props, heap_flags, &d0, barrier_layout_to_state(initial_layout), cv, riid, ppv);
}

static HRESULT STDMETHODCALLTYPE dev_create_placed_resource2(
    ID3D12Device10 *iface, ID3D12Heap *heap, UINT64 off,
    const D3D12_RESOURCE_DESC1 *desc1, D3D12_BARRIER_LAYOUT initial_layout,
    const D3D12_CLEAR_VALUE *cv, UINT32 cast_cnt, DXGI_FORMAT *cast_fmts,
    REFIID riid, void **ppv) {
    (void)cast_cnt; (void)cast_fmts;
    if (!desc1) return E_INVALIDARG;
    D3D12_RESOURCE_DESC d0;
    desc1_to_desc0(desc1, &d0);
    return dev_create_placed_resource(
        iface, heap, off, &d0, barrier_layout_to_state(initial_layout), cv, riid, ppv);
}

static HRESULT STDMETHODCALLTYPE dev_create_reserved_resource2(
    ID3D12Device10 *iface, const D3D12_RESOURCE_DESC *desc,
    D3D12_BARRIER_LAYOUT initial_layout, const D3D12_CLEAR_VALUE *cv,
    ID3D12ProtectedResourceSession *prot, UINT32 cast_cnt, DXGI_FORMAT *cast_fmts,
    REFIID riid, void **ppv) {
    (void)prot; (void)cast_cnt; (void)cast_fmts;
    return dev_create_reserved_resource(iface, desc, barrier_layout_to_state(initial_layout), cv, riid, ppv);
}

static const ID3D12Device10Vtbl g_device_vtbl = {
    dev_qi, dev_addref, dev_release,
    dev_get_priv, dev_set_priv, dev_set_priv_iface, dev_set_name,
    dev_get_node_count,
    dev_create_command_queue,
    dev_create_command_allocator,
    dev_create_gfx_pso,
    dev_create_compute_pso,
    dev_create_command_list,
    dev_check_feature_support,
    dev_create_descriptor_heap,
    dev_get_desc_increment,
    dev_create_root_signature,
    dev_create_cbv,
    dev_create_srv,
    dev_create_uav,
    dev_create_rtv,
    dev_create_dsv,
    dev_create_sampler,
    dev_copy_descriptors,
    dev_copy_descriptors_simple,
    dev_get_res_alloc_info,
    dev_get_custom_heap_props,
    dev_create_committed_resource,
    dev_create_heap,
    dev_create_placed_resource,
    dev_create_reserved_resource,
    dev_create_shared_handle,
    dev_open_shared_handle,
    dev_open_shared_handle_name,
    dev_make_resident,
    dev_evict,
    dev_create_fence,
    dev_get_removed_reason,
    dev_get_copyable_footprints,
    dev_create_query_heap,
    dev_set_stable_power,
    dev_create_command_signature,
    dev_get_resource_tiling,
    dev_get_adapter_luid,
    /* ID3D12Device1 */
    dev_create_pipeline_library,
    dev_set_event_on_multiple_fence_completion,
    dev_set_residency_priority,
    /* ID3D12Device2 */
    dev_create_pipeline_state_stream,
    /* ID3D12Device3 */
    dev_open_existing_heap_from_addr,
    dev_open_existing_heap_from_mapping,
    dev_enqueue_make_resident,
    /* ID3D12Device4 */
    dev_create_command_list1,
    dev_create_protected_resource_session,
    dev_create_committed_resource1,
    dev_create_heap1,
    dev_create_reserved_resource1,
    dev_get_res_alloc_info1,
    /* ID3D12Device5 */
    dev_create_lifetime_tracker,
    dev_remove_device,
    dev_enum_meta_commands,
    dev_enum_meta_cmd_params,
    dev_create_meta_command,
    dev_create_state_object,
    dev_get_rt_prebuild_info,
    dev_check_driver_matching_id,
    /* ID3D12Device6 */
    dev_set_bg_processing_mode,
    /* ID3D12Device7 */
    dev_add_to_state_object,
    dev_create_protected_resource_session1,
    /* ID3D12Device8 */
    dev_get_res_alloc_info2,
    dev_create_committed_resource2,
    dev_create_placed_resource1,
    dev_create_sampler_feedback_uav,
    dev_get_copyable_footprints1,
    /* ID3D12Device9 */
    dev_create_shader_cache_session,
    dev_shader_cache_control,
    dev_create_command_queue1,
    /* ID3D12Device10 */
    dev_create_committed_resource3,
    dev_create_placed_resource2,
    dev_create_reserved_resource2,
};

/* ============================================================================
 * Root Signature Serializer (RTS0 v1.0 / v1.1 matching mt4-core)
 * ============================================================================ */

typedef struct Mt4BufWriter {
    uint8_t *buf;
    size_t len;
    size_t cap;
} Mt4BufWriter;

static BOOL bw_reserve(Mt4BufWriter *w, size_t extra) {
    if (w->len + extra <= w->cap) return TRUE;
    size_t new_cap = w->cap ? w->cap * 2 : 512;
    while (new_cap < w->len + extra) new_cap *= 2;
    uint8_t *nb = (uint8_t *)realloc(w->buf, new_cap);
    if (!nb) return FALSE;
    w->buf = nb;
    w->cap = new_cap;
    return TRUE;
}

static BOOL bw_push_u32(Mt4BufWriter *w, uint32_t v) {
    if (!bw_reserve(w, 4)) return FALSE;
    memcpy(w->buf + w->len, &v, 4);
    w->len += 4;
    return TRUE;
}

static BOOL bw_push_f32(Mt4BufWriter *w, float v) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    return bw_push_u32(w, bits);
}

static void bw_patch_u32(Mt4BufWriter *w, size_t off, uint32_t v) {
    memcpy(w->buf + off, &v, 4);
}

static void mt4_md5_compress(uint32_t state[4], const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu,
        0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
        0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
        0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
        0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau,
        0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
        0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu,
        0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
        0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
        0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
        0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u,
        0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
        0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u,
        0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
        0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
        0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u,
    };
    static const uint8_t r[64] = {
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
        5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    };
    uint32_t m[16];
    memcpy(m, block, 64);
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    for (uint32_t i = 0; i < 64; ++i) {
        uint32_t f, g;
        if (i < 16) {
            f = (b & c) | ((~b) & d);
            g = i;
        } else if (i < 32) {
            f = (d & b) | ((~d) & c);
            g = (5u * i + 1u) & 15u;
        } else if (i < 48) {
            f = b ^ c ^ d;
            g = (3u * i + 5u) & 15u;
        } else {
            f = c ^ (b | (~d));
            g = (7u * i) & 15u;
        }
        uint32_t tmp = d;
        d = c;
        c = b;
        uint32_t x = a + f + k[i] + m[g];
        b = b + ((x << r[i]) | (x >> (32u - r[i])));
        a = tmp;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
}

static void mt4_dxbc_md5(const uint8_t *msg, size_t len, uint32_t out_hash[4]) {
    out_hash[0] = 0x67452301u;
    out_hash[1] = 0xefcdab89u;
    out_hash[2] = 0x98badcfeu;
    out_hash[3] = 0x10325476u;
    size_t full = len & ~(size_t)63;
    for (size_t off = 0; off < full; off += 64) {
        mt4_md5_compress(out_hash, msg + off);
    }
    size_t rem = len - full;
    uint32_t bits = (uint32_t)(len * 8u);
    uint32_t w15 = (uint32_t)((len << 1u) | 1u);
    uint8_t blk[64];
    if (rem >= 56) {
        memset(blk, 0, sizeof(blk));
        memcpy(blk, msg + full, rem);
        blk[rem] = 0x80u;
        mt4_md5_compress(out_hash, blk);
        memset(blk, 0, sizeof(blk));
        memcpy(blk, &bits, 4);
        memcpy(blk + 60, &w15, 4);
        mt4_md5_compress(out_hash, blk);
    } else {
        memset(blk, 0, sizeof(blk));
        memcpy(blk, &bits, 4);
        memcpy(blk + 4, msg + full, rem);
        blk[4 + rem] = 0x80u;
        memcpy(blk + 60, &w15, 4);
        mt4_md5_compress(out_hash, blk);
    }
}

static HRESULT serialize_root_sig_impl(
    UINT version,
    UINT num_params,
    const D3D12_ROOT_PARAMETER *params_v1,
    const D3D12_ROOT_PARAMETER1 *params_v2,
    UINT num_samplers,
    const D3D12_STATIC_SAMPLER_DESC *samplers,
    D3D12_ROOT_SIGNATURE_FLAGS flags,
    ID3DBlob **ppBlob,
    ID3DBlob **ppErrorBlob)
{
    if (ppErrorBlob) *ppErrorBlob = NULL;
    if (!ppBlob) return E_INVALIDARG;
    *ppBlob = NULL;
    if (num_params > 0 && ((version == 1 && !params_v1) || (version != 1 && !params_v2))) {
        return E_INVALIDARG;
    }
    if (num_samplers > 0 && !samplers) {
        return E_INVALIDARG;
    }

    Mt4BufWriter w = { NULL, 0, 0 };
    size_t header_size = 24;
    size_t params_offset = header_size;
    size_t param_table_bytes = (size_t)num_params * 12;
    if (!bw_reserve(&w, header_size + param_table_bytes)) {
        free(w.buf);
        return E_OUTOFMEMORY;
    }
    memset(w.buf, 0, header_size + param_table_bytes);
    w.len = header_size + param_table_bytes;

    for (UINT i = 0; i < num_params; ++i) {
        D3D12_ROOT_PARAMETER_TYPE ptype = (version == 1)
            ? params_v1[i].ParameterType
            : params_v2[i].ParameterType;
        D3D12_SHADER_VISIBILITY vis = (version == 1)
            ? params_v1[i].ShaderVisibility
            : params_v2[i].ShaderVisibility;
        uint32_t data_off = (uint32_t)w.len;

        bw_patch_u32(&w, params_offset + i * 12 + 0, (uint32_t)ptype);
        bw_patch_u32(&w, params_offset + i * 12 + 4, (uint32_t)vis);
        bw_patch_u32(&w, params_offset + i * 12 + 8, data_off);

        if (ptype == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
            UINT nr = (version == 1)
                ? params_v1[i].DescriptorTable.NumDescriptorRanges
                : params_v2[i].DescriptorTable.NumDescriptorRanges;
            if (nr > 0) {
                if ((version == 1 && !params_v1[i].DescriptorTable.pDescriptorRanges) ||
                    (version != 1 && !params_v2[i].DescriptorTable.pDescriptorRanges)) {
                    free(w.buf);
                    return E_INVALIDARG;
                }
            }
            uint32_t ranges_off = (uint32_t)(w.len + 8);
            bw_push_u32(&w, nr);
            bw_push_u32(&w, ranges_off);
            for (UINT r = 0; r < nr; ++r) {
                if (version == 1) {
                    const D3D12_DESCRIPTOR_RANGE *dr = &params_v1[i].DescriptorTable.pDescriptorRanges[r];
                    bw_push_u32(&w, (uint32_t)dr->RangeType);
                    bw_push_u32(&w, dr->NumDescriptors);
                    bw_push_u32(&w, dr->BaseShaderRegister);
                    bw_push_u32(&w, dr->RegisterSpace);
                    bw_push_u32(&w, dr->OffsetInDescriptorsFromTableStart);
                } else {
                    const D3D12_DESCRIPTOR_RANGE1 *dr = &params_v2[i].DescriptorTable.pDescriptorRanges[r];
                    bw_push_u32(&w, (uint32_t)dr->RangeType);
                    bw_push_u32(&w, dr->NumDescriptors);
                    bw_push_u32(&w, dr->BaseShaderRegister);
                    bw_push_u32(&w, dr->RegisterSpace);
                    bw_push_u32(&w, (uint32_t)dr->Flags);
                    bw_push_u32(&w, dr->OffsetInDescriptorsFromTableStart);
                }
            }
        } else if (ptype == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            const D3D12_ROOT_CONSTANTS *rc = (version == 1)
                ? &params_v1[i].Constants
                : &params_v2[i].Constants;
            bw_push_u32(&w, rc->ShaderRegister);
            bw_push_u32(&w, rc->RegisterSpace);
            bw_push_u32(&w, rc->Num32BitValues);
        } else {
            if (version == 1) {
                bw_push_u32(&w, params_v1[i].Descriptor.ShaderRegister);
                bw_push_u32(&w, params_v1[i].Descriptor.RegisterSpace);
            } else {
                bw_push_u32(&w, params_v2[i].Descriptor.ShaderRegister);
                bw_push_u32(&w, params_v2[i].Descriptor.RegisterSpace);
                bw_push_u32(&w, (uint32_t)params_v2[i].Descriptor.Flags);
            }
        }
    }

    uint32_t samplers_off = (uint32_t)w.len;
    for (UINT i = 0; i < num_samplers; ++i) {
        const D3D12_STATIC_SAMPLER_DESC *s = &samplers[i];
        bw_push_u32(&w, (uint32_t)s->Filter);
        bw_push_u32(&w, (uint32_t)s->AddressU);
        bw_push_u32(&w, (uint32_t)s->AddressV);
        bw_push_u32(&w, (uint32_t)s->AddressW);
        bw_push_f32(&w, s->MipLODBias);
        bw_push_u32(&w, s->MaxAnisotropy);
        bw_push_u32(&w, (uint32_t)s->ComparisonFunc);
        bw_push_u32(&w, (uint32_t)s->BorderColor);
        bw_push_f32(&w, s->MinLOD);
        bw_push_f32(&w, s->MaxLOD);
        bw_push_u32(&w, s->ShaderRegister);
        bw_push_u32(&w, s->RegisterSpace);
        bw_push_u32(&w, (uint32_t)s->ShaderVisibility);
    }

    bw_patch_u32(&w, 0, version);
    bw_patch_u32(&w, 4, num_params);
    bw_patch_u32(&w, 8, (uint32_t)params_offset);
    bw_patch_u32(&w, 12, num_samplers);
    bw_patch_u32(&w, 16, samplers_off);
    bw_patch_u32(&w, 20, (uint32_t)flags);

    size_t total_size = 44u + w.len;
    uint8_t *dxbc = (uint8_t *)malloc(total_size);
    if (!dxbc) {
        free(w.buf);
        return E_OUTOFMEMORY;
    }
    uint32_t hdr_ver = 1u;
    uint32_t hdr_total = (uint32_t)total_size;
    uint32_t hdr_chunks = 1u;
    uint32_t hdr_off0 = 36u;
    uint32_t chunk_sz = (uint32_t)w.len;
    memcpy(dxbc + 0, "DXBC", 4);
    memset(dxbc + 4, 0, 16);
    memcpy(dxbc + 20, &hdr_ver, 4);
    memcpy(dxbc + 24, &hdr_total, 4);
    memcpy(dxbc + 28, &hdr_chunks, 4);
    memcpy(dxbc + 32, &hdr_off0, 4);
    memcpy(dxbc + 36, "RTS0", 4);
    memcpy(dxbc + 40, &chunk_sz, 4);
    memcpy(dxbc + 44, w.buf, w.len);
    free(w.buf);

    uint32_t digest[4];
    mt4_dxbc_md5(dxbc + 20, total_size - 20u, digest);
    memcpy(dxbc + 4, digest, 16);

    HRESULT hr = create_blob_from_bytes(dxbc, total_size, ppBlob);
    free(dxbc);
    return hr;
}

/* ============================================================================
 * Exported DLL entrypoints
 * ============================================================================ */

HRESULT WINAPI GetBehaviorValue(const char *name, UINT64 *value) {
    (void)name;
    if (value) *value = 0;
    return E_NOTIMPL;
}

HRESULT WINAPI D3D12CreateDevice(
    IUnknown *pAdapter, D3D_FEATURE_LEVEL min_level, REFIID riid, void **ppDevice) {
    (void)pAdapter;
    if (ppDevice) *ppDevice = NULL;

    if (min_level != D3D_FEATURE_LEVEL_11_0 &&
        min_level != D3D_FEATURE_LEVEL_11_1 &&
        min_level != D3D_FEATURE_LEVEL_12_0 &&
        min_level != D3D_FEATURE_LEVEL_12_1) {
        if (min_level == (D3D_FEATURE_LEVEL)0xc200) {
            return DXGI_ERROR_UNSUPPORTED;
        }
        return E_INVALIDARG;
    }

    if (!ppDevice) {
        return S_FALSE;
    }

    Mt4UnixCreateDeviceArgs args;
    args.adapter_index = 0;
    args.min_feature_level = (uint32_t)min_level;
    args.out_device = 0;
    HRESULT hr = mt4_call_unix(MT4_UNIX_CREATE_DEVICE, &args);
    if (FAILED(hr)) return hr;

    Mt4D3D12Device *dev = (Mt4D3D12Device *)calloc(1, sizeof(Mt4D3D12Device));
    if (!dev) {
        mt4_destroy_handle(args.out_device, MT4_OBJ_DEVICE);
        return E_OUTOFMEMORY;
    }
    dev->lpVtbl = &g_device_vtbl;
    dev->refcount = 1;
    dev->handle = args.out_device;

    hr = ((ID3D12Device *)dev)->lpVtbl->QueryInterface((ID3D12Device *)dev, riid, ppDevice);
    ((ID3D12Device *)dev)->lpVtbl->Release((ID3D12Device *)dev);
    return hr;
}

typedef struct Mt4D3D12Debug {
    const ID3D12Debug5Vtbl *lpVtbl;
    volatile LONG refcount;
} Mt4D3D12Debug;

static HRESULT STDMETHODCALLTYPE dbg_qi(ID3D12Debug5 *iface, REFIID riid, void **ppv) {
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) ||
        IsEqualIID(riid, &IID_ID3D12Debug) ||
        IsEqualIID(riid, &IID_ID3D12Debug1) ||
        IsEqualIID(riid, &IID_ID3D12Debug3) ||
        IsEqualIID(riid, &IID_ID3D12Debug4) ||
        IsEqualIID(riid, &IID_ID3D12Debug5)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE dbg_addref(ID3D12Debug5 *iface) {
    Mt4D3D12Debug *self = (Mt4D3D12Debug *)iface;
    return mt4_ref_inc(&self->refcount);
}
static ULONG STDMETHODCALLTYPE dbg_release(ID3D12Debug5 *iface) {
    Mt4D3D12Debug *self = (Mt4D3D12Debug *)iface;
    ULONG rc = mt4_ref_dec(&self->refcount);
    if (rc == 0) free(self);
    return rc;
}
static void STDMETHODCALLTYPE dbg_enable(ID3D12Debug5 *iface) { (void)iface; }
static void STDMETHODCALLTYPE dbg_gpu_val(ID3D12Debug5 *iface, WINBOOL e) { (void)iface; (void)e; }
static void STDMETHODCALLTYPE dbg_sync_val(ID3D12Debug5 *iface, WINBOOL e) { (void)iface; (void)e; }
static void STDMETHODCALLTYPE dbg_gpu_flags(
    ID3D12Debug5 *iface, D3D12_GPU_BASED_VALIDATION_FLAGS f) { (void)iface; (void)f; }
static void STDMETHODCALLTYPE dbg_disable(ID3D12Debug5 *iface) { (void)iface; }
static void STDMETHODCALLTYPE dbg_auto_name(ID3D12Debug5 *iface, WINBOOL e) { (void)iface; (void)e; }

static const ID3D12Debug5Vtbl g_debug_vtbl = {
    dbg_qi, dbg_addref, dbg_release,
    dbg_enable,
    dbg_gpu_val, dbg_sync_val, dbg_gpu_flags,
    dbg_disable,
    dbg_auto_name,
};

HRESULT WINAPI D3D12GetDebugInterface(REFIID riid, void **ppvDebug) {
    if (!ppvDebug) return E_INVALIDARG;
    *ppvDebug = NULL;
    Mt4D3D12Debug *dbg = (Mt4D3D12Debug *)calloc(1, sizeof(Mt4D3D12Debug));
    if (!dbg) return E_OUTOFMEMORY;
    dbg->lpVtbl = &g_debug_vtbl;
    dbg->refcount = 1;
    HRESULT hr = ((ID3D12Debug5 *)dbg)->lpVtbl->QueryInterface((ID3D12Debug5 *)dbg, riid, ppvDebug);
    ((ID3D12Debug5 *)dbg)->lpVtbl->Release((ID3D12Debug5 *)dbg);
    return hr;
}

/* ============================================================================
 * Root Signature Deserializers (v1.0 & v1.1)
 * ============================================================================ */

typedef struct Mt4RsDeserStorage {
    volatile LONG refcount;
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC unconv;
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC v1_0;
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC v1_1;
    D3D12_ROOT_PARAMETER *params0;
    D3D12_ROOT_PARAMETER1 *params1;
    D3D12_DESCRIPTOR_RANGE **ranges0;
    D3D12_DESCRIPTOR_RANGE1 **ranges1;
    UINT num_params;
    D3D12_STATIC_SAMPLER_DESC *samplers;
} Mt4RsDeserStorage;

static ULONG rs_storage_release(Mt4RsDeserStorage *s) {
    if (!s) return 0;
    ULONG rc = mt4_ref_dec(&s->refcount);
    if (rc != 0) return rc;
    if (s->ranges0) {
        for (UINT i = 0; i < s->num_params; ++i) free(s->ranges0[i]);
        free(s->ranges0);
    }
    if (s->ranges1) {
        for (UINT i = 0; i < s->num_params; ++i) free(s->ranges1[i]);
        free(s->ranges1);
    }
    free(s->params0);
    free(s->params1);
    free(s->samplers);
    free(s);
    return 0;
}

typedef struct Mt4D3D12RsDeser {
    const ID3D12RootSignatureDeserializerVtbl *lpVtbl;
    Mt4RsDeserStorage *storage;
} Mt4D3D12RsDeser;

typedef struct Mt4D3D12VerRsDeser {
    const ID3D12VersionedRootSignatureDeserializerVtbl *lpVtbl;
    Mt4RsDeserStorage *storage;
} Mt4D3D12VerRsDeser;

static HRESULT STDMETHODCALLTYPE rsd_qi(
    ID3D12RootSignatureDeserializer *iface, REFIID riid, void **ppv) {
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_ID3D12RootSignatureDeserializer)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE rsd_addref(ID3D12RootSignatureDeserializer *iface) {
    Mt4D3D12RsDeser *self = (Mt4D3D12RsDeser *)iface;
    return mt4_ref_inc(&self->storage->refcount);
}
static ULONG STDMETHODCALLTYPE rsd_release(ID3D12RootSignatureDeserializer *iface) {
    Mt4D3D12RsDeser *self = (Mt4D3D12RsDeser *)iface;
    ULONG rc = rs_storage_release(self->storage);
    if (rc == 0) free(self);
    return rc;
}
static const D3D12_ROOT_SIGNATURE_DESC *STDMETHODCALLTYPE rsd_get_desc(
    ID3D12RootSignatureDeserializer *iface) {
    Mt4D3D12RsDeser *self = (Mt4D3D12RsDeser *)iface;
    return &self->storage->v1_0.Desc_1_0;
}
static const ID3D12RootSignatureDeserializerVtbl g_rsd_vtbl = {
    rsd_qi, rsd_addref, rsd_release, rsd_get_desc,
};

static HRESULT STDMETHODCALLTYPE vrsd_qi(
    ID3D12VersionedRootSignatureDeserializer *iface, REFIID riid, void **ppv) {
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_ID3D12VersionedRootSignatureDeserializer)) {
        *ppv = iface;
        iface->lpVtbl->AddRef(iface);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE vrsd_addref(ID3D12VersionedRootSignatureDeserializer *iface) {
    Mt4D3D12VerRsDeser *self = (Mt4D3D12VerRsDeser *)iface;
    return mt4_ref_inc(&self->storage->refcount);
}
static ULONG STDMETHODCALLTYPE vrsd_release(ID3D12VersionedRootSignatureDeserializer *iface) {
    Mt4D3D12VerRsDeser *self = (Mt4D3D12VerRsDeser *)iface;
    ULONG rc = rs_storage_release(self->storage);
    if (rc == 0) free(self);
    return rc;
}
static HRESULT STDMETHODCALLTYPE vrsd_get_at_ver(
    ID3D12VersionedRootSignatureDeserializer *iface,
    D3D_ROOT_SIGNATURE_VERSION ver,
    const D3D12_VERSIONED_ROOT_SIGNATURE_DESC **desc) {
    Mt4D3D12VerRsDeser *self = (Mt4D3D12VerRsDeser *)iface;
    if (!desc) return E_INVALIDARG;
    if (ver == D3D_ROOT_SIGNATURE_VERSION_1_0) {
        *desc = &self->storage->v1_0;
        return S_OK;
    }
    if (ver == D3D_ROOT_SIGNATURE_VERSION_1_1) {
        *desc = &self->storage->v1_1;
        return S_OK;
    }
    *desc = NULL;
    return E_INVALIDARG;
}
static const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *STDMETHODCALLTYPE vrsd_get_unconv(
    ID3D12VersionedRootSignatureDeserializer *iface) {
    Mt4D3D12VerRsDeser *self = (Mt4D3D12VerRsDeser *)iface;
    return (self->storage->unconv.Version == D3D_ROOT_SIGNATURE_VERSION_1_1)
        ? &self->storage->v1_1
        : &self->storage->v1_0;
}
static const ID3D12VersionedRootSignatureDeserializerVtbl g_vrsd_vtbl = {
    vrsd_qi, vrsd_addref, vrsd_release, vrsd_get_at_ver, vrsd_get_unconv,
};

static uint32_t read_u32_le(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static HRESULT parse_root_signature_blob(
    const void *data, SIZE_T sz, Mt4RsDeserStorage **out_storage)
{
    if (!data || sz < 24 || !out_storage) return E_INVALIDARG;
    const uint8_t *bytes = (const uint8_t *)data;
    const uint8_t *rts = bytes;
    SIZE_T rts_sz = sz;

    if (sz >= 32 && memcmp(bytes, "DXBC", 4) == 0) {
        uint32_t chunk_cnt = read_u32_le(bytes + 28);
        BOOL found = FALSE;
        for (uint32_t i = 0; i < chunk_cnt; ++i) {
            if (32 + (SIZE_T)(i + 1) * 4 > sz) break;
            uint32_t coff = read_u32_le(bytes + 32 + i * 4);
            if ((SIZE_T)coff + 8 > sz) continue;
            if (memcmp(bytes + coff, "RTS0", 4) == 0) {
                uint32_t csz = read_u32_le(bytes + coff + 4);
                if ((SIZE_T)coff + 8 + csz <= sz) {
                    rts = bytes + coff + 8;
                    rts_sz = csz;
                    found = TRUE;
                    break;
                }
            }
        }
        if (!found) return E_INVALIDARG;
    }

    if (rts_sz < 24) return E_INVALIDARG;
    uint32_t ver = read_u32_le(rts + 0);
    if (ver != 1u && ver != 2u && ver != 3u) return E_INVALIDARG;
    uint32_t num_params = read_u32_le(rts + 4);
    uint32_t params_off = read_u32_le(rts + 8);
    uint32_t num_samplers = read_u32_le(rts + 12);
    uint32_t samplers_off = read_u32_le(rts + 16);
    uint32_t flags = read_u32_le(rts + 20);
    SIZE_T sampler_stride = (ver >= 3u) ? 56 : 52;

    if ((SIZE_T)params_off + (SIZE_T)num_params * 12 > rts_sz) return E_INVALIDARG;
    if ((SIZE_T)samplers_off + (SIZE_T)num_samplers * sampler_stride > rts_sz) return E_INVALIDARG;

    Mt4RsDeserStorage *st = (Mt4RsDeserStorage *)calloc(1, sizeof(Mt4RsDeserStorage));
    if (!st) return E_OUTOFMEMORY;
    st->refcount = 1;
    st->num_params = num_params;

    if (num_params > 0) {
        st->params0 = (D3D12_ROOT_PARAMETER *)calloc(num_params, sizeof(D3D12_ROOT_PARAMETER));
        st->params1 = (D3D12_ROOT_PARAMETER1 *)calloc(num_params, sizeof(D3D12_ROOT_PARAMETER1));
        st->ranges0 = (D3D12_DESCRIPTOR_RANGE **)calloc(num_params, sizeof(D3D12_DESCRIPTOR_RANGE *));
        st->ranges1 = (D3D12_DESCRIPTOR_RANGE1 **)calloc(num_params, sizeof(D3D12_DESCRIPTOR_RANGE1 *));
        if (!st->params0 || !st->params1 || !st->ranges0 || !st->ranges1) {
            rs_storage_release(st);
            return E_OUTOFMEMORY;
        }
    }
    if (num_samplers > 0) {
        st->samplers = (D3D12_STATIC_SAMPLER_DESC *)calloc(
            num_samplers, sizeof(D3D12_STATIC_SAMPLER_DESC));
        if (!st->samplers) {
            rs_storage_release(st);
            return E_OUTOFMEMORY;
        }
    }

    for (UINT i = 0; i < num_params; ++i) {
        const uint8_t *pt = rts + params_off + (SIZE_T)i * 12;
        uint32_t ptype = read_u32_le(pt + 0);
        uint32_t vis = read_u32_le(pt + 4);
        uint32_t doff = read_u32_le(pt + 8);
        st->params0[i].ParameterType = (D3D12_ROOT_PARAMETER_TYPE)ptype;
        st->params0[i].ShaderVisibility = (D3D12_SHADER_VISIBILITY)vis;
        st->params1[i].ParameterType = (D3D12_ROOT_PARAMETER_TYPE)ptype;
        st->params1[i].ShaderVisibility = (D3D12_SHADER_VISIBILITY)vis;

        if (ptype == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
            if ((SIZE_T)doff + 8 > rts_sz) { rs_storage_release(st); return E_INVALIDARG; }
            uint32_t nr = read_u32_le(rts + doff + 0);
            uint32_t roff = read_u32_le(rts + doff + 4);
            SIZE_T rstride = (ver == 1u) ? 20 : 24;
            if ((SIZE_T)roff + (SIZE_T)nr * rstride > rts_sz) {
                rs_storage_release(st);
                return E_INVALIDARG;
            }
            if (nr > 0) {
                st->ranges0[i] = (D3D12_DESCRIPTOR_RANGE *)calloc(
                    nr, sizeof(D3D12_DESCRIPTOR_RANGE));
                st->ranges1[i] = (D3D12_DESCRIPTOR_RANGE1 *)calloc(
                    nr, sizeof(D3D12_DESCRIPTOR_RANGE1));
                if (!st->ranges0[i] || !st->ranges1[i]) {
                    rs_storage_release(st);
                    return E_OUTOFMEMORY;
                }
                for (UINT r = 0; r < nr; ++r) {
                    const uint8_t *rp = rts + roff + (SIZE_T)r * rstride;
                    uint32_t rt = read_u32_le(rp + 0);
                    uint32_t nd = read_u32_le(rp + 4);
                    uint32_t breg = read_u32_le(rp + 8);
                    uint32_t rspc = read_u32_le(rp + 12);
                    uint32_t rflg = (ver >= 2u)
                        ? read_u32_le(rp + 16)
                        : ((rt == (uint32_t)D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER)
                            ? (uint32_t)D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                            : (uint32_t)(D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE |
                                         D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE));
                    uint32_t off = read_u32_le(rp + (ver >= 2u ? 20 : 16));
                    st->ranges0[i][r].RangeType = (D3D12_DESCRIPTOR_RANGE_TYPE)rt;
                    st->ranges0[i][r].NumDescriptors = nd;
                    st->ranges0[i][r].BaseShaderRegister = breg;
                    st->ranges0[i][r].RegisterSpace = rspc;
                    st->ranges0[i][r].OffsetInDescriptorsFromTableStart = off;
                    st->ranges1[i][r].RangeType = (D3D12_DESCRIPTOR_RANGE_TYPE)rt;
                    st->ranges1[i][r].NumDescriptors = nd;
                    st->ranges1[i][r].BaseShaderRegister = breg;
                    st->ranges1[i][r].RegisterSpace = rspc;
                    st->ranges1[i][r].Flags = (D3D12_DESCRIPTOR_RANGE_FLAGS)rflg;
                    st->ranges1[i][r].OffsetInDescriptorsFromTableStart = off;
                }
            }
            st->params0[i].DescriptorTable.NumDescriptorRanges = nr;
            st->params0[i].DescriptorTable.pDescriptorRanges = st->ranges0[i];
            st->params1[i].DescriptorTable.NumDescriptorRanges = nr;
            st->params1[i].DescriptorTable.pDescriptorRanges = st->ranges1[i];
        } else if (ptype == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            if ((SIZE_T)doff + 12 > rts_sz) { rs_storage_release(st); return E_INVALIDARG; }
            uint32_t sreg = read_u32_le(rts + doff + 0);
            uint32_t rspc = read_u32_le(rts + doff + 4);
            uint32_t nval = read_u32_le(rts + doff + 8);
            st->params0[i].Constants.ShaderRegister = sreg;
            st->params0[i].Constants.RegisterSpace = rspc;
            st->params0[i].Constants.Num32BitValues = nval;
            st->params1[i].Constants = st->params0[i].Constants;
        } else {
            SIZE_T dsz = (ver >= 2u) ? 12 : 8;
            if ((SIZE_T)doff + dsz > rts_sz) { rs_storage_release(st); return E_INVALIDARG; }
            uint32_t sreg = read_u32_le(rts + doff + 0);
            uint32_t rspc = read_u32_le(rts + doff + 4);
            uint32_t dflg = (ver >= 2u)
                ? read_u32_le(rts + doff + 8)
                : (uint32_t)D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
            st->params0[i].Descriptor.ShaderRegister = sreg;
            st->params0[i].Descriptor.RegisterSpace = rspc;
            st->params1[i].Descriptor.ShaderRegister = sreg;
            st->params1[i].Descriptor.RegisterSpace = rspc;
            st->params1[i].Descriptor.Flags = (D3D12_ROOT_DESCRIPTOR_FLAGS)dflg;
        }
    }

    for (UINT i = 0; i < num_samplers; ++i) {
        const uint8_t *sp = rts + samplers_off + (SIZE_T)i * sampler_stride;
        D3D12_STATIC_SAMPLER_DESC *d = &st->samplers[i];
        d->Filter = (D3D12_FILTER)read_u32_le(sp + 0);
        d->AddressU = (D3D12_TEXTURE_ADDRESS_MODE)read_u32_le(sp + 4);
        d->AddressV = (D3D12_TEXTURE_ADDRESS_MODE)read_u32_le(sp + 8);
        d->AddressW = (D3D12_TEXTURE_ADDRESS_MODE)read_u32_le(sp + 12);
        memcpy(&d->MipLODBias, sp + 16, 4);
        d->MaxAnisotropy = read_u32_le(sp + 20);
        d->ComparisonFunc = (D3D12_COMPARISON_FUNC)read_u32_le(sp + 24);
        d->BorderColor = (D3D12_STATIC_BORDER_COLOR)read_u32_le(sp + 28);
        memcpy(&d->MinLOD, sp + 32, 4);
        memcpy(&d->MaxLOD, sp + 36, 4);
        d->ShaderRegister = read_u32_le(sp + 40);
        d->RegisterSpace = read_u32_le(sp + 44);
        d->ShaderVisibility = (D3D12_SHADER_VISIBILITY)read_u32_le(sp + 48);
    }

    st->v1_0.Version = D3D_ROOT_SIGNATURE_VERSION_1_0;
    st->v1_0.Desc_1_0.NumParameters = num_params;
    st->v1_0.Desc_1_0.pParameters = st->params0;
    st->v1_0.Desc_1_0.NumStaticSamplers = num_samplers;
    st->v1_0.Desc_1_0.pStaticSamplers = st->samplers;
    st->v1_0.Desc_1_0.Flags = (D3D12_ROOT_SIGNATURE_FLAGS)flags;

    st->v1_1.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    st->v1_1.Desc_1_1.NumParameters = num_params;
    st->v1_1.Desc_1_1.pParameters = st->params1;
    st->v1_1.Desc_1_1.NumStaticSamplers = num_samplers;
    st->v1_1.Desc_1_1.pStaticSamplers = st->samplers;
    st->v1_1.Desc_1_1.Flags = (D3D12_ROOT_SIGNATURE_FLAGS)flags;

    st->unconv = (ver == 2u) ? st->v1_1 : st->v1_0;
    *out_storage = st;
    return S_OK;
}

HRESULT WINAPI D3D12CoreCreateLayeredDevice(
    const void *u0, DWORD u1, const void *u2, REFIID riid, void **ppv) {
    (void)u0; (void)u1; (void)u2; (void)riid;
    if (ppv) *ppv = NULL;
    return E_NOTIMPL;
}

HRESULT WINAPI D3D12CoreGetLayeredDeviceSize(
    const void *u0, DWORD u1, const void *u2, SIZE_T *sz) {
    (void)u0; (void)u1; (void)u2;
    if (sz) *sz = 0;
    return E_NOTIMPL;
}

HRESULT WINAPI D3D12CoreRegisterLayers(const void *layers, DWORD count) {
    (void)layers; (void)count;
    return S_OK;
}

HRESULT WINAPI D3D12CreateRootSignatureDeserializer(
    const void *data, SIZE_T sz, REFIID riid, void **ppv) {
    if (!ppv) return E_INVALIDARG;
    *ppv = NULL;
    Mt4RsDeserStorage *st = NULL;
    HRESULT hr = parse_root_signature_blob(data, sz, &st);
    if (FAILED(hr)) return hr;
    Mt4D3D12RsDeser *d = (Mt4D3D12RsDeser *)calloc(1, sizeof(Mt4D3D12RsDeser));
    if (!d) {
        rs_storage_release(st);
        return E_OUTOFMEMORY;
    }
    d->lpVtbl = &g_rsd_vtbl;
    d->storage = st;
    hr = ((ID3D12RootSignatureDeserializer *)d)->lpVtbl->QueryInterface(
        (ID3D12RootSignatureDeserializer *)d, riid, ppv);
    ((ID3D12RootSignatureDeserializer *)d)->lpVtbl->Release(
        (ID3D12RootSignatureDeserializer *)d);
    return hr;
}

HRESULT WINAPI D3D12CreateVersionedRootSignatureDeserializer(
    const void *data, SIZE_T sz, REFIID riid, void **ppv) {
    if (!ppv) return E_INVALIDARG;
    *ppv = NULL;
    Mt4RsDeserStorage *st = NULL;
    HRESULT hr = parse_root_signature_blob(data, sz, &st);
    if (FAILED(hr)) return hr;
    Mt4D3D12VerRsDeser *d = (Mt4D3D12VerRsDeser *)calloc(1, sizeof(Mt4D3D12VerRsDeser));
    if (!d) {
        rs_storage_release(st);
        return E_OUTOFMEMORY;
    }
    d->lpVtbl = &g_vrsd_vtbl;
    d->storage = st;
    hr = ((ID3D12VersionedRootSignatureDeserializer *)d)->lpVtbl->QueryInterface(
        (ID3D12VersionedRootSignatureDeserializer *)d, riid, ppv);
    ((ID3D12VersionedRootSignatureDeserializer *)d)->lpVtbl->Release(
        (ID3D12VersionedRootSignatureDeserializer *)d);
    return hr;
}

HRESULT WINAPI D3D12EnableExperimentalFeatures(
    UINT count, const IID *iids, void *configs, UINT *sizes) {
    (void)count; (void)iids; (void)configs; (void)sizes;
    return E_NOINTERFACE;
}

HRESULT WINAPI D3D12SerializeRootSignature(
    const D3D12_ROOT_SIGNATURE_DESC *desc,
    D3D_ROOT_SIGNATURE_VERSION version,
    ID3DBlob **ppBlob,
    ID3DBlob **ppErrorBlob)
{
    if (!desc) return E_INVALIDARG;
    if (version != D3D_ROOT_SIGNATURE_VERSION_1) return E_INVALIDARG;
    return serialize_root_sig_impl(
        1u, desc->NumParameters, desc->pParameters, NULL,
        desc->NumStaticSamplers, desc->pStaticSamplers, desc->Flags,
        ppBlob, ppErrorBlob);
}

HRESULT WINAPI D3D12SerializeVersionedRootSignature(
    const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *desc,
    ID3DBlob **ppBlob,
    ID3DBlob **ppErrorBlob)
{
    if (!desc) return E_INVALIDARG;
    if (desc->Version == D3D_ROOT_SIGNATURE_VERSION_1_0) {
        const D3D12_ROOT_SIGNATURE_DESC *d = &desc->Desc_1_0;
        return serialize_root_sig_impl(
            1u, d->NumParameters, d->pParameters, NULL,
            d->NumStaticSamplers, d->pStaticSamplers, d->Flags,
            ppBlob, ppErrorBlob);
    } else if (desc->Version == D3D_ROOT_SIGNATURE_VERSION_1_1) {
        const D3D12_ROOT_SIGNATURE_DESC1 *d = &desc->Desc_1_1;
        return serialize_root_sig_impl(
            2u, d->NumParameters, NULL, d->pParameters,
            d->NumStaticSamplers, d->pStaticSamplers, d->Flags,
            ppBlob, ppErrorBlob);
    }
    return E_INVALIDARG;
}

HRESULT WINAPI D3D12GetInterface(REFCLSID rclsid, REFIID riid, void **ppvDebug) {
    (void)rclsid; (void)riid;
    if (ppvDebug) *ppvDebug = NULL;
    if (!rclsid || !riid) return E_INVALIDARG;
    return E_NOINTERFACE;
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinst);
    } else if (reason == DLL_PROCESS_DETACH && reserved == NULL) {
        shutdown_fence_wait_queue();
    }
    return TRUE;
}
