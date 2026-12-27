#ifndef MT4_COM_COMMON_H
#define MT4_COM_COMMON_H

#ifndef CINTERFACE
#define CINTERFACE
#endif
#ifndef COBJMACROS
#define COBJMACROS
#endif
#ifndef WIDL_C_INLINE_WRAPPERS
#define WIDL_C_INLINE_WRAPPERS
#endif

#include <windows.h>
#include <ole2.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <initguid.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "wire.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Private COM interface shared between d3d12.dll and dxgi.dll to exchange Mt4Handles
 * and wrap swapchain backbuffers into ID3D12Resource objects without symbol coupling. */
DEFINE_GUID(IID_IMt4Object,
    0x9d7a3c10, 0x4b21, 0x4f89, 0x8e, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77);

typedef struct IMt4Object IMt4Object;

typedef struct IMt4ObjectVtbl {
    HRESULT (STDMETHODCALLTYPE *QueryInterface)(IMt4Object *This, REFIID riid, void **ppvObject);
    ULONG (STDMETHODCALLTYPE *AddRef)(IMt4Object *This);
    ULONG (STDMETHODCALLTYPE *Release)(IMt4Object *This);
    HRESULT (STDMETHODCALLTYPE *GetMt4Handle)(
        IMt4Object *This, uint64_t *out_handle, uint32_t *out_kind);
    HRESULT (STDMETHODCALLTYPE *WrapResource)(
        IMt4Object *This,
        uint64_t handle,
        const D3D12_RESOURCE_DESC *desc,
        IUnknown *owner_keepalive,
        REFIID riid,
        void **ppv);
} IMt4ObjectVtbl;

struct IMt4Object {
    const IMt4ObjectVtbl *lpVtbl;
};

/* Refcount helpers */
static inline ULONG mt4_ref_inc(volatile LONG *refcount) {
    return (ULONG)InterlockedIncrement(refcount);
}

static inline ULONG mt4_ref_dec(volatile LONG *refcount) {
    return (ULONG)InterlockedDecrement(refcount);
}

/* Dynamic unix_call bridge to d3d12mt4.dll */
typedef HRESULT (WINAPI *PFN_mt4_unix_call)(uint32_t op, void *args);

static inline PFN_mt4_unix_call mt4_resolve_unix_call(void) {
    static void *volatile g_fn = NULL;
    void *cached = InterlockedCompareExchangePointer(&g_fn, NULL, NULL);
    if (cached) {
        return (PFN_mt4_unix_call)cached;
    }
    HMODULE mod = GetModuleHandleA("d3d12mt4.dll");
    if (!mod) {
        mod = LoadLibraryA("d3d12mt4.dll");
    }
    if (!mod) {
        return NULL;
    }
    FARPROC proc = GetProcAddress(mod, "mt4_unix_call");
    if (!proc) {
        return NULL;
    }
    InterlockedCompareExchangePointer(&g_fn, (void *)proc, NULL);
    return (PFN_mt4_unix_call)proc;
}

static inline HRESULT mt4_call_unix(uint32_t op, void *args) {
    PFN_mt4_unix_call fn = mt4_resolve_unix_call();
    if (!fn) {
        return E_FAIL;
    }
    return fn(op, args);
}

static inline void mt4_destroy_handle(uint64_t handle, uint32_t kind) {
    if (handle == 0) {
        return;
    }
    Mt4UnixDestroyObjectArgs args;
    args.handle = handle;
    args.kind = kind;
    args._pad = 0;
    (void)mt4_call_unix(MT4_UNIX_DESTROY_OBJECT, &args);
}

/* ============================================================================
 * Per-CommandList 64 KB POD staging chunk chain (zero unix calls on record)
 * ============================================================================ */

#define MT4_CMD_CHUNK_BYTES (64u * 1024u)

typedef struct Mt4CmdChunkNode {
    struct Mt4CmdChunkNode *next;
    uint32_t used;
    uint32_t capacity;
    uint8_t data[];
} Mt4CmdChunkNode;

typedef struct Mt4CmdStream {
    Mt4CmdChunkNode *head;
    Mt4CmdChunkNode *tail;
    Mt4CmdChunkNode *free_list;
    uint32_t chunk_count;
} Mt4CmdStream;

static inline void mt4_cmd_stream_init(Mt4CmdStream *s) {
    s->head = NULL;
    s->tail = NULL;
    s->free_list = NULL;
    s->chunk_count = 0;
}

static inline void mt4_cmd_stream_reset(Mt4CmdStream *s) {
    Mt4CmdChunkNode *cur = s->head;
    while (cur) {
        Mt4CmdChunkNode *next = cur->next;
        cur->used = 0;
        cur->next = s->free_list;
        s->free_list = cur;
        cur = next;
    }
    s->head = NULL;
    s->tail = NULL;
    s->chunk_count = 0;
}

static inline void mt4_cmd_stream_destroy(Mt4CmdStream *s) {
    mt4_cmd_stream_reset(s);
    Mt4CmdChunkNode *cur = s->free_list;
    while (cur) {
        Mt4CmdChunkNode *next = cur->next;
        free(cur);
        cur = next;
    }
    s->free_list = NULL;
}

static inline uint8_t *mt4_cmd_alloc_bytes(Mt4CmdStream *s, uint32_t aligned_bytes) {
    if (aligned_bytes == 0) {
        return NULL;
    }
    if (s->tail && aligned_bytes <= s->tail->capacity &&
        s->tail->used <= s->tail->capacity - aligned_bytes) {
        uint8_t *p = s->tail->data + s->tail->used;
        s->tail->used += aligned_bytes;
        return p;
    }

    Mt4CmdChunkNode *node = NULL;
    if (aligned_bytes <= MT4_CMD_CHUNK_BYTES && s->free_list) {
        Mt4CmdChunkNode **pp = &s->free_list;
        while (*pp) {
            if ((*pp)->capacity >= aligned_bytes) {
                node = *pp;
                *pp = node->next;
                node->next = NULL;
                node->used = 0;
                break;
            }
            pp = &(*pp)->next;
        }
    }

    if (!node) {
        uint32_t cap = aligned_bytes > MT4_CMD_CHUNK_BYTES ? aligned_bytes : MT4_CMD_CHUNK_BYTES;
        node = (Mt4CmdChunkNode *)malloc(sizeof(Mt4CmdChunkNode) + cap);
        if (!node) {
            return NULL;
        }
        node->next = NULL;
        node->used = 0;
        node->capacity = cap;
    }

    if (!s->head) {
        s->head = node;
    } else {
        s->tail->next = node;
    }
    s->tail = node;
    s->chunk_count += 1;
    node->used = aligned_bytes;
    return node->data;
}

static inline void mt4_cmd_write(
    Mt4CmdStream *s,
    uint16_t op,
    uint16_t flags,
    const void *payload,
    uint32_t payload_len)
{
    uint64_t raw_len64 = (uint64_t)sizeof(Mt4CmdHeader) + (uint64_t)payload_len;
    uint64_t aligned_len64 = (raw_len64 + 7ull) & ~7ull;
    if (aligned_len64 > (uint64_t)UINT32_MAX) {
        return;
    }
    uint32_t raw_len = (uint32_t)raw_len64;
    uint32_t aligned_len = (uint32_t)aligned_len64;
    uint8_t *dst = mt4_cmd_alloc_bytes(s, aligned_len);
    if (!dst) {
        return;
    }
    Mt4CmdHeader hdr;
    hdr.op = op;
    hdr.flags = flags;
    hdr.byte_len = aligned_len;
    memcpy(dst, &hdr, sizeof(hdr));
    if (payload && payload_len > 0) {
        memcpy(dst + sizeof(hdr), payload, payload_len);
    }
    if (aligned_len > raw_len) {
        memset(dst + raw_len, 0, aligned_len - raw_len);
    }
}

static inline void mt4_cmd_write_tail(
    Mt4CmdStream *s,
    uint16_t op,
    uint16_t flags,
    const void *payload,
    uint32_t payload_len,
    const void *tail,
    uint32_t tail_len)
{
    uint64_t raw_len64 = (uint64_t)sizeof(Mt4CmdHeader) + (uint64_t)payload_len + (uint64_t)tail_len;
    uint64_t aligned_len64 = (raw_len64 + 7ull) & ~7ull;
    if (aligned_len64 > (uint64_t)UINT32_MAX) {
        return;
    }
    uint32_t raw_len = (uint32_t)raw_len64;
    uint32_t aligned_len = (uint32_t)aligned_len64;
    uint8_t *dst = mt4_cmd_alloc_bytes(s, aligned_len);
    if (!dst) {
        return;
    }
    Mt4CmdHeader hdr;
    hdr.op = op;
    hdr.flags = flags;
    hdr.byte_len = aligned_len;
    memcpy(dst, &hdr, sizeof(hdr));
    if (payload && payload_len > 0) {
        memcpy(dst + sizeof(hdr), payload, payload_len);
    }
    if (tail && tail_len > 0) {
        memcpy(dst + sizeof(hdr) + payload_len, tail, tail_len);
    }
    if (aligned_len > raw_len) {
        memset(dst + raw_len, 0, aligned_len - raw_len);
    }
}

#ifdef __cplusplus
}
#endif

#endif /* MT4_COM_COMMON_H */
