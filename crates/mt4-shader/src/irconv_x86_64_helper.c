/*
 * Minimal x86_64 dynamic-dlopen bridge for libmetalirconverter.dylib / libdxilconv.dylib.
 * Used only on aarch64-apple-darwin when MT4_IRCONVERTER_PATH points to an x86_64-only dylib.
 * Links only libSystem (`dlopen` / `dlsym`). Zero compile-time LLVM or MetalIRConverter linkage.
 */

#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    uint32_t Data1;
    uint16_t Data2;
    uint16_t Data3;
    uint8_t  Data4[8];
} DXC_GUID;

static const DXC_GUID CLSID_DxbcConverter = {
    0x4900391e, 0xb752, 0x4edd, {0xa8, 0x85, 0x6f, 0xb7, 0x6e, 0x25, 0xad, 0xdb}
};
static const DXC_GUID IID_IDxbcConverter = {
    0xecc8691b, 0xc1db, 0x4dc0, {0x85, 0x5e, 0x65, 0xf6, 0xc5, 0x51, 0xaf, 0x49}
};

typedef struct {
    uint32_t version;
    uint32_t tg_size[3];
} IRVersionedCSInfo;

typedef struct {
    const char *name;
    uint8_t attribute_index;
    uint8_t _pad[7];
} IRVertexInputInfo1;

typedef struct {
    uint32_t version;
    uint32_t _pad;
    uint32_t vertex_id_index;
    uint32_t instance_id_index;
    uint32_t vertex_output_size_in_bytes;
    uint8_t needs_draw_params;
    uint8_t _pad2[3];
    IRVertexInputInfo1 *vertex_inputs;
    size_t num_vertex_inputs;
} IRVersionedVSInfo;

static bool read_exact(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, p + got, len - got);
        if (n <= 0) return false;
        got += (size_t)n;
    }
    return true;
}

static bool write_exact(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, p + sent, len - sent);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static void write_response(uint32_t status, const void *p1, uint32_t l1, const void *p2, uint32_t l2, const void *p3, uint32_t l3) {
    uint32_t hdr[4] = {status, l1, l2, l3};
    if (!write_exact(STDOUT_FILENO, hdr, sizeof(hdr))) exit(1);
    if (l1 > 0 && !write_exact(STDOUT_FILENO, p1, l1)) exit(1);
    if (l2 > 0 && !write_exact(STDOUT_FILENO, p2, l2)) exit(1);
    if (l3 > 0 && !write_exact(STDOUT_FILENO, p3, l3)) exit(1);
}

static void write_error_msg(const char *msg) {
    uint32_t len = msg ? (uint32_t)strlen(msg) : 0;
    write_response(1, msg, len, NULL, 0, NULL, 0);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        write_error_msg("missing libmetalirconverter.dylib path");
        return 1;
    }

    const char *irconv_path = argv[1];
    const char *dxilconv_path = (argc >= 3 && argv[2][0] != '\0') ? argv[2] : NULL;

    void *irconv = dlopen(irconv_path, RTLD_NOW | RTLD_LOCAL);
    if (!irconv) {
        const char *e = dlerror();
        write_error_msg(e ? e : "dlopen libmetalirconverter.dylib failed");
        return 1;
    }

    void *(*fn_IRCompilerCreate)(void) = dlsym(irconv, "IRCompilerCreate");
    void (*fn_IRCompilerDestroy)(void *) = dlsym(irconv, "IRCompilerDestroy");
    void (*fn_IRCompilerSetMinimumGPUFamily)(void *, uint32_t) = dlsym(irconv, "IRCompilerSetMinimumGPUFamily");
    void (*fn_IRCompilerSetEntryPointName)(void *, const char *) = dlsym(irconv, "IRCompilerSetEntryPointName");
    void (*fn_IRCompilerSetGlobalRootSignature)(void *, const void *) = dlsym(irconv, "IRCompilerSetGlobalRootSignature");
    void *(*fn_IRObjectCreateFromDXIL)(const uint8_t *, size_t, int) = dlsym(irconv, "IRObjectCreateFromDXIL");
    void (*fn_IRObjectDestroy)(void *) = dlsym(irconv, "IRObjectDestroy");
    void *(*fn_IRCompilerAllocCompileAndLink)(void *, const char *, const void *, void **) =
        dlsym(irconv, "IRCompilerAllocCompileAndLink");
    uint32_t (*fn_IRObjectGetMetalIRShaderStage)(const void *) = dlsym(irconv, "IRObjectGetMetalIRShaderStage");
    bool (*fn_IRObjectGetMetalLibBinary)(const void *, uint32_t, void *) =
        dlsym(irconv, "IRObjectGetMetalLibBinary");
    bool (*fn_IRObjectGetReflection)(const void *, uint32_t, void *) =
        dlsym(irconv, "IRObjectGetReflection");
    void *(*fn_IRMetalLibBinaryCreate)(void) = dlsym(irconv, "IRMetalLibBinaryCreate");
    void (*fn_IRMetalLibBinaryDestroy)(void *) = dlsym(irconv, "IRMetalLibBinaryDestroy");
    size_t (*fn_IRMetalLibGetBytecodeSize)(const void *) = dlsym(irconv, "IRMetalLibGetBytecodeSize");
    size_t (*fn_IRMetalLibGetBytecode)(const void *, uint8_t *) = dlsym(irconv, "IRMetalLibGetBytecode");
    void *(*fn_IRShaderReflectionCreate)(void) = dlsym(irconv, "IRShaderReflectionCreate");
    void (*fn_IRShaderReflectionDestroy)(void *) = dlsym(irconv, "IRShaderReflectionDestroy");
    const char *(*fn_IRShaderReflectionGetEntryPointFunctionName)(const void *) =
        dlsym(irconv, "IRShaderReflectionGetEntryPointFunctionName");
    bool (*fn_IRShaderReflectionCopyVertexInfo)(const void *, uint32_t, IRVersionedVSInfo *) =
        dlsym(irconv, "IRShaderReflectionCopyVertexInfo");
    bool (*fn_IRShaderReflectionReleaseVertexInfo)(IRVersionedVSInfo *) =
        dlsym(irconv, "IRShaderReflectionReleaseVertexInfo");
    bool (*fn_IRShaderReflectionCopyComputeInfo)(const void *, uint32_t, IRVersionedCSInfo *) =
        dlsym(irconv, "IRShaderReflectionCopyComputeInfo");
    bool (*fn_IRShaderReflectionReleaseComputeInfo)(IRVersionedCSInfo *) =
        dlsym(irconv, "IRShaderReflectionReleaseComputeInfo");
    void *(*fn_IRVersionedRootSignatureDescriptorCreateFromBlob)(const uint8_t *, size_t, void **) =
        dlsym(irconv, "IRVersionedRootSignatureDescriptorCreateFromBlob");
    void (*fn_IRVersionedRootSignatureDescriptorRelease)(void *) =
        dlsym(irconv, "IRVersionedRootSignatureDescriptorRelease");
    void *(*fn_IRRootSignatureCreateFromDescriptor)(const void *, void **) =
        dlsym(irconv, "IRRootSignatureCreateFromDescriptor");
    void (*fn_IRRootSignatureDestroy)(void *) = dlsym(irconv, "IRRootSignatureDestroy");
    uint32_t (*fn_IRErrorGetCode)(const void *) = dlsym(irconv, "IRErrorGetCode");
    const void *(*fn_IRErrorGetPayload)(const void *) = dlsym(irconv, "IRErrorGetPayload");
    void (*fn_IRErrorDestroy)(void *) = dlsym(irconv, "IRErrorDestroy");

    if (!fn_IRCompilerCreate || !fn_IRCompilerDestroy || !fn_IRObjectCreateFromDXIL ||
        !fn_IRObjectDestroy || !fn_IRCompilerAllocCompileAndLink ||
        !fn_IRObjectGetMetalIRShaderStage || !fn_IRObjectGetMetalLibBinary ||
        !fn_IRMetalLibBinaryCreate || !fn_IRMetalLibBinaryDestroy ||
        !fn_IRMetalLibGetBytecodeSize || !fn_IRMetalLibGetBytecode ||
        !fn_IRErrorDestroy) {
        write_error_msg("missing required symbols in libmetalirconverter.dylib");
        return 1;
    }

    int (*fn_DxcCreateInstance)(const DXC_GUID *, const DXC_GUID *, void **) = NULL;
    if (dxilconv_path) {
        void *dxilconv = dlopen(dxilconv_path, RTLD_NOW | RTLD_LOCAL);
        if (dxilconv) {
            fn_DxcCreateInstance = dlsym(dxilconv, "DxcCreateInstance");
        }
    }

    /* Handshake OK */
    write_response(0, NULL, 0, NULL, 0, NULL, 0);

    for (;;) {
        uint32_t hdr[4];
        if (!read_exact(STDIN_FILENO, hdr, sizeof(hdr))) {
            break;
        }
        uint32_t kind = hdr[0]; /* 1 = DXIL, 2 = DXBC */
        uint32_t shader_len = hdr[1];
        uint32_t rs_len = hdr[2];
        uint32_t ep_len = hdr[3];

        if (shader_len == 0 || shader_len > (64u * 1024u * 1024u) ||
            rs_len > (16u * 1024u * 1024u) || ep_len > 4096u) {
            write_error_msg("invalid request frame size");
            break;
        }

        uint8_t *shader_buf = malloc(shader_len);
        uint8_t *rs_buf = rs_len ? malloc(rs_len) : NULL;
        char *ep_buf = ep_len ? malloc(ep_len + 1) : NULL;
        if (!shader_buf || (rs_len && !rs_buf) || (ep_len && !ep_buf)) {
            free(shader_buf);
            free(rs_buf);
            free(ep_buf);
            write_error_msg("out of memory");
            continue;
        }

        bool ok = read_exact(STDIN_FILENO, shader_buf, shader_len) &&
                  (rs_len == 0 || read_exact(STDIN_FILENO, rs_buf, rs_len)) &&
                  (ep_len == 0 || read_exact(STDIN_FILENO, ep_buf, ep_len));
        if (!ok) {
            free(shader_buf);
            free(rs_buf);
            free(ep_buf);
            break;
        }
        if (ep_buf) {
            ep_buf[ep_len] = '\0';
        }

        const uint8_t *dxil_ptr = shader_buf;
        size_t dxil_len = shader_len;
        void *dxil_owned = NULL;

        if (kind == 2) {
            if (!fn_DxcCreateInstance) {
                free(shader_buf);
                free(rs_buf);
                free(ep_buf);
                write_error_msg("libdxilconv.dylib (DxcCreateInstance) unavailable for DXBC input");
                continue;
            }
            void *conv = NULL;
            int hr = fn_DxcCreateInstance(&CLSID_DxbcConverter, &IID_IDxbcConverter, &conv);
            if (hr != 0 || !conv) {
                char msg[128];
                snprintf(msg, sizeof(msg), "DxcCreateInstance(DxbcConverter) failed: 0x%08x", (uint32_t)hr);
                free(shader_buf);
                free(rs_buf);
                free(ep_buf);
                write_error_msg(msg);
                continue;
            }
            void **vtbl = *(void ***)conv;
            uint32_t (*Release)(void *) = (uint32_t (*)(void *))vtbl[2];
            int (*Convert)(void *, const void *, uint32_t, const uint32_t *, void **, uint32_t *, uint32_t **) =
                (int (*)(void *, const void *, uint32_t, const uint32_t *, void **, uint32_t *, uint32_t **))vtbl[3];

            void *out_dxil = NULL;
            uint32_t out_dxil_len = 0;
            uint32_t *diag = NULL;
            hr = Convert(conv, shader_buf, shader_len, NULL, &out_dxil, &out_dxil_len, &diag);
            if (diag) {
                free(diag);
            }
            Release(conv);
            if (hr != 0 || !out_dxil || out_dxil_len == 0) {
                if (out_dxil) free(out_dxil);
                char msg[128];
                snprintf(msg, sizeof(msg), "IDxbcConverter::Convert failed: 0x%08x", (uint32_t)hr);
                free(shader_buf);
                free(rs_buf);
                free(ep_buf);
                write_error_msg(msg);
                continue;
            }
            dxil_owned = out_dxil;
            dxil_ptr = (const uint8_t *)out_dxil;
            dxil_len = out_dxil_len;
        }

        void *rs_desc = NULL;
        void *root_sig = NULL;
        void *ir_err = NULL;

        if (rs_len > 0 && fn_IRVersionedRootSignatureDescriptorCreateFromBlob &&
            fn_IRRootSignatureCreateFromDescriptor && fn_IRCompilerSetGlobalRootSignature) {
            rs_desc = fn_IRVersionedRootSignatureDescriptorCreateFromBlob(rs_buf, rs_len, &ir_err);
            if (!rs_desc) {
                char msg[512];
                const char *payload = (ir_err && fn_IRErrorGetPayload) ? (const char *)fn_IRErrorGetPayload(ir_err) : NULL;
                snprintf(msg, sizeof(msg), "IRVersionedRootSignatureDescriptorCreateFromBlob failed (%s)",
                         payload ? payload : "unknown error");
                if (ir_err) fn_IRErrorDestroy(ir_err);
                if (dxil_owned) free(dxil_owned);
                free(shader_buf);
                free(rs_buf);
                free(ep_buf);
                write_error_msg(msg);
                continue;
            }
            root_sig = fn_IRRootSignatureCreateFromDescriptor(rs_desc, &ir_err);
            if (!root_sig) {
                char msg[512];
                const char *payload = (ir_err && fn_IRErrorGetPayload) ? (const char *)fn_IRErrorGetPayload(ir_err) : NULL;
                snprintf(msg, sizeof(msg), "IRRootSignatureCreateFromDescriptor failed (%s)",
                         payload ? payload : "unknown error");
                if (ir_err) fn_IRErrorDestroy(ir_err);
                if (fn_IRVersionedRootSignatureDescriptorRelease) fn_IRVersionedRootSignatureDescriptorRelease(rs_desc);
                if (dxil_owned) free(dxil_owned);
                free(shader_buf);
                free(rs_buf);
                free(ep_buf);
                write_error_msg(msg);
                continue;
            }
        }

        void *compiler = fn_IRCompilerCreate();
        if (!compiler) {
            if (root_sig && fn_IRRootSignatureDestroy) fn_IRRootSignatureDestroy(root_sig);
            if (rs_desc && fn_IRVersionedRootSignatureDescriptorRelease) fn_IRVersionedRootSignatureDescriptorRelease(rs_desc);
            if (dxil_owned) free(dxil_owned);
            free(shader_buf);
            free(rs_buf);
            free(ep_buf);
            write_error_msg("IRCompilerCreate returned NULL");
            continue;
        }
        if (fn_IRCompilerSetMinimumGPUFamily) {
            fn_IRCompilerSetMinimumGPUFamily(compiler, 1006u); /* IRGPUFamilyMetal3 */
        }
        if (root_sig && fn_IRCompilerSetGlobalRootSignature) {
            fn_IRCompilerSetGlobalRootSignature(compiler, root_sig);
        }
        if (ep_buf && fn_IRCompilerSetEntryPointName) {
            fn_IRCompilerSetEntryPointName(compiler, ep_buf);
        }

        void *in_obj = fn_IRObjectCreateFromDXIL(dxil_ptr, dxil_len, 0);
        if (!in_obj) {
            fn_IRCompilerDestroy(compiler);
            if (root_sig && fn_IRRootSignatureDestroy) fn_IRRootSignatureDestroy(root_sig);
            if (rs_desc && fn_IRVersionedRootSignatureDescriptorRelease) fn_IRVersionedRootSignatureDescriptorRelease(rs_desc);
            if (dxil_owned) free(dxil_owned);
            free(shader_buf);
            free(rs_buf);
            free(ep_buf);
            write_error_msg("IRObjectCreateFromDXIL returned NULL");
            continue;
        }

        ir_err = NULL;
        void *out_obj = fn_IRCompilerAllocCompileAndLink(compiler, ep_buf, in_obj, &ir_err);
        if (!out_obj) {
            char msg[512];
            uint32_t code = (ir_err && fn_IRErrorGetCode) ? fn_IRErrorGetCode(ir_err) : 0;
            const char *payload = (ir_err && fn_IRErrorGetPayload) ? (const char *)fn_IRErrorGetPayload(ir_err) : NULL;
            snprintf(msg, sizeof(msg), "IRCompilerAllocCompileAndLink failed (code=%u, msg=%s)",
                     code, payload ? payload : "none");
            if (ir_err) fn_IRErrorDestroy(ir_err);
            fn_IRObjectDestroy(in_obj);
            fn_IRCompilerDestroy(compiler);
            if (root_sig && fn_IRRootSignatureDestroy) fn_IRRootSignatureDestroy(root_sig);
            if (rs_desc && fn_IRVersionedRootSignatureDescriptorRelease) fn_IRVersionedRootSignatureDescriptorRelease(rs_desc);
            if (dxil_owned) free(dxil_owned);
            free(shader_buf);
            free(rs_buf);
            free(ep_buf);
            write_error_msg(msg);
            continue;
        }

        uint32_t stage = fn_IRObjectGetMetalIRShaderStage(out_obj);
        void *bin = fn_IRMetalLibBinaryCreate();
        if (!bin || !fn_IRObjectGetMetalLibBinary(out_obj, stage, bin)) {
            if (bin) fn_IRMetalLibBinaryDestroy(bin);
            fn_IRObjectDestroy(out_obj);
            fn_IRObjectDestroy(in_obj);
            fn_IRCompilerDestroy(compiler);
            if (root_sig && fn_IRRootSignatureDestroy) fn_IRRootSignatureDestroy(root_sig);
            if (rs_desc && fn_IRVersionedRootSignatureDescriptorRelease) fn_IRVersionedRootSignatureDescriptorRelease(rs_desc);
            if (dxil_owned) free(dxil_owned);
            free(shader_buf);
            free(rs_buf);
            free(ep_buf);
            write_error_msg("IRObjectGetMetalLibBinary failed");
            continue;
        }

        size_t ml_size = fn_IRMetalLibGetBytecodeSize(bin);
        uint8_t *ml_buf = ml_size ? malloc(ml_size) : NULL;
        size_t copied = (ml_buf && ml_size > 0) ? fn_IRMetalLibGetBytecode(bin, ml_buf) : 0;

        char resolved_ep[512];
        resolved_ep[0] = '\0';
        uint8_t *vinfo_buf = NULL;
        uint32_t vinfo_len = 0;

        if (fn_IRShaderReflectionCreate && fn_IRShaderReflectionDestroy &&
            fn_IRObjectGetReflection && fn_IRShaderReflectionGetEntryPointFunctionName) {
            void *refl = fn_IRShaderReflectionCreate();
            if (refl && fn_IRObjectGetReflection(out_obj, stage, refl)) {
                const char *ep = fn_IRShaderReflectionGetEntryPointFunctionName(refl);
                if (ep && ep[0] != '\0') {
                    snprintf(resolved_ep, sizeof(resolved_ep), "%s", ep);
                }
                IRVersionedVSInfo vinfo;
                IRVersionedCSInfo cinfo;
                memset(&vinfo, 0, sizeof(vinfo));
                memset(&cinfo, 0, sizeof(cinfo));
                if (fn_IRShaderReflectionCopyVertexInfo && fn_IRShaderReflectionReleaseVertexInfo &&
                    fn_IRShaderReflectionCopyVertexInfo(refl, 1u, &vinfo)) {
                    size_t n = vinfo.num_vertex_inputs;
                    if (n > 0 && n <= 64 && vinfo.vertex_inputs) {
                        size_t cap = 8;
                        for (size_t i = 0; i < n; i++) {
                            size_t nlen = vinfo.vertex_inputs[i].name ? strlen(vinfo.vertex_inputs[i].name) : 0;
                            cap += 8 + nlen;
                        }
                        vinfo_buf = malloc(cap);
                        if (vinfo_buf) {
                            uint32_t tag = 1u;
                            uint32_t cnt = (uint32_t)n;
                            memcpy(vinfo_buf, &tag, 4);
                            memcpy(vinfo_buf + 4, &cnt, 4);
                            size_t pos = 8;
                            for (size_t i = 0; i < n; i++) {
                                uint32_t aidx = (uint32_t)vinfo.vertex_inputs[i].attribute_index;
                                const char *nm = vinfo.vertex_inputs[i].name;
                                uint32_t nlen = nm ? (uint32_t)strlen(nm) : 0;
                                memcpy(vinfo_buf + pos, &aidx, 4);
                                memcpy(vinfo_buf + pos + 4, &nlen, 4);
                                if (nlen > 0) {
                                    memcpy(vinfo_buf + pos + 8, nm, nlen);
                                }
                                pos += 8 + nlen;
                            }
                            vinfo_len = (uint32_t)pos;
                        }
                    }
                    fn_IRShaderReflectionReleaseVertexInfo(&vinfo);
                } else if (fn_IRShaderReflectionCopyComputeInfo && fn_IRShaderReflectionReleaseComputeInfo &&
                           fn_IRShaderReflectionCopyComputeInfo(refl, 1u, &cinfo)) {
                    vinfo_buf = malloc(16);
                    if (vinfo_buf) {
                        uint32_t tag = 5u;
                        memcpy(vinfo_buf, &tag, 4);
                        memcpy(vinfo_buf + 4, &cinfo.tg_size[0], 4);
                        memcpy(vinfo_buf + 8, &cinfo.tg_size[1], 4);
                        memcpy(vinfo_buf + 12, &cinfo.tg_size[2], 4);
                        vinfo_len = 16;
                    }
                    fn_IRShaderReflectionReleaseComputeInfo(&cinfo);
                }
            }
            if (refl) fn_IRShaderReflectionDestroy(refl);
        }
        if (resolved_ep[0] == '\0') {
            snprintf(resolved_ep, sizeof(resolved_ep), "%s", ep_buf ? ep_buf : "main0");
        }

        if (!ml_buf || copied == 0) {
            free(vinfo_buf);
            free(ml_buf);
            fn_IRMetalLibBinaryDestroy(bin);
            fn_IRObjectDestroy(out_obj);
            fn_IRObjectDestroy(in_obj);
            fn_IRCompilerDestroy(compiler);
            if (root_sig && fn_IRRootSignatureDestroy) fn_IRRootSignatureDestroy(root_sig);
            if (rs_desc && fn_IRVersionedRootSignatureDescriptorRelease) fn_IRVersionedRootSignatureDescriptorRelease(rs_desc);
            if (dxil_owned) free(dxil_owned);
            free(shader_buf);
            free(rs_buf);
            free(ep_buf);
            write_error_msg("IRMetalLibGetBytecode returned 0 bytes");
            continue;
        }

        write_response(0, ml_buf, (uint32_t)copied, resolved_ep, (uint32_t)strlen(resolved_ep), vinfo_buf, vinfo_len);

        free(vinfo_buf);

        free(ml_buf);
        fn_IRMetalLibBinaryDestroy(bin);
        fn_IRObjectDestroy(out_obj);
        fn_IRObjectDestroy(in_obj);
        fn_IRCompilerDestroy(compiler);
        if (root_sig && fn_IRRootSignatureDestroy) fn_IRRootSignatureDestroy(root_sig);
        if (rs_desc && fn_IRVersionedRootSignatureDescriptorRelease) fn_IRVersionedRootSignatureDescriptorRelease(rs_desc);
        if (dxil_owned) free(dxil_owned);
        free(shader_buf);
        free(rs_buf);
        free(ep_buf);
    }
    return 0;
}
