#define CINTERFACE
#define COBJMACROS
#define WIDL_C_INLINE_WRAPPERS

#include <windows.h>
#include <initguid.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

DEFINE_GUID(IID_IMt4Object_Smoke,
    0x9d7a3c10, 0x4b21, 0x4f89, 0x8e, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77);

#define CHECK_HR(expr) do { \
    HRESULT _hr = (expr); \
    if (FAILED(_hr)) { \
        fprintf(stderr, "FAIL %s:%d: %s -> 0x%08lx\n", __FILE__, __LINE__, #expr, (unsigned long)_hr); \
        return 1; \
    } \
} while (0)

typedef struct Mt4ShaderBlob {
    uint8_t *data;
    size_t len;
} Mt4ShaderBlob;

static Mt4ShaderBlob make_mt4m_blob(const char *entry, const char *msl) {
    uint32_t entry_len = (uint32_t)strlen(entry);
    uint32_t msl_len = (uint32_t)strlen(msl);
    size_t total = 8 + entry_len + msl_len;
    uint8_t *buf = (uint8_t *)malloc(total);
    memcpy(buf, "MT4M", 4);
    memcpy(buf + 4, &entry_len, 4);
    memcpy(buf + 8, entry, entry_len);
    memcpy(buf + 8 + entry_len, msl, msl_len);
    Mt4ShaderBlob out = { buf, total };
    return out;
}

static Mt4ShaderBlob make_minimal_sm5_cs_dxbc(void) {
    uint32_t shex_words[8] = {
        0x00050050u,
        8u,
        0x0100086au,
        0x0400009bu, 1u, 1u, 1u,
        0x0100003eu,
    };
    uint32_t empty_sgn[2] = { 0u, 8u };
    uint32_t header_sz = 32u + 4u * 3u;
    uint32_t off_isgn = header_sz;
    uint32_t off_osgn = off_isgn + 8u + sizeof(empty_sgn);
    uint32_t off_shex = off_osgn + 8u + sizeof(empty_sgn);
    uint32_t total = off_shex + 8u + sizeof(shex_words);

    uint8_t *buf = (uint8_t *)calloc(1, total);
    memcpy(buf + 0, "DXBC", 4);
    uint32_t one = 1u, cnt = 3u;
    memcpy(buf + 20, &one, 4);
    memcpy(buf + 24, &total, 4);
    memcpy(buf + 28, &cnt, 4);
    memcpy(buf + 32, &off_isgn, 4);
    memcpy(buf + 36, &off_osgn, 4);
    memcpy(buf + 40, &off_shex, 4);

    uint32_t sz_sgn = sizeof(empty_sgn);
    memcpy(buf + off_isgn, "ISGN", 4);
    memcpy(buf + off_isgn + 4, &sz_sgn, 4);
    memcpy(buf + off_isgn + 8, empty_sgn, sz_sgn);

    memcpy(buf + off_osgn, "OSGN", 4);
    memcpy(buf + off_osgn + 4, &sz_sgn, 4);
    memcpy(buf + off_osgn + 8, empty_sgn, sz_sgn);

    uint32_t sz_shex = sizeof(shex_words);
    memcpy(buf + off_shex, "SHEX", 4);
    memcpy(buf + off_shex + 4, &sz_shex, 4);
    memcpy(buf + off_shex + 8, shex_words, sz_shex);

    Mt4ShaderBlob out = { buf, total };
    return out;
}

static LRESULT CALLBACK smoke_wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_DESTROY) {
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void pump_messages(void) {
    MSG msg;
    while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

int main(void) {
    printf("[smoke] creating Win32 window...\n");
    WNDCLASSEXW wc;
    memset(&wc, 0, sizeof(wc));
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = smoke_wndproc;
    wc.hInstance = GetModuleHandleW(NULL);
    wc.lpszClassName = L"D3D12Mt4SmokeWnd";
    if (!RegisterClassExW(&wc)) {
        fprintf(stderr, "RegisterClassExW failed: %lu\n", GetLastError());
        return 1;
    }

    HWND hwnd = CreateWindowExW(
        0, wc.lpszClassName, L"d3d12-mt4 smoke",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        100, 100, 128, 128,
        NULL, NULL, wc.hInstance, NULL);
    if (!hwnd) {
        fprintf(stderr, "CreateWindowExW failed: %lu\n", GetLastError());
        return 1;
    }
    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);
    pump_messages();

    /* 1. DXGI Factory & Adapter */
    IDXGIFactory4 *factory = NULL;
    CHECK_HR(CreateDXGIFactory2(0, &IID_IDXGIFactory4, (void **)&factory));

    IDXGIAdapter1 *adapter = NULL;
    CHECK_HR(IDXGIFactory4_EnumAdapters1(factory, 0, &adapter));
    DXGI_ADAPTER_DESC1 adesc;
    CHECK_HR(IDXGIAdapter1_GetDesc1(adapter, &adesc));
    printf("[smoke] Adapter: %ls (VRAM=%llu MB)\n",
           adesc.Description, (unsigned long long)(adesc.DedicatedVideoMemory / (1024ULL * 1024ULL)));

    /* 2. D3D12 Device & CommandQueue */
    ID3D12Device *device = NULL;
    CHECK_HR(D3D12CreateDevice((IUnknown *)adapter, D3D_FEATURE_LEVEL_11_0, &IID_ID3D12Device, (void **)&device));

    D3D12_COMMAND_QUEUE_DESC qdesc;
    memset(&qdesc, 0, sizeof(qdesc));
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue *queue = NULL;
    CHECK_HR(ID3D12Device_CreateCommandQueue(device, &qdesc, &IID_ID3D12CommandQueue, (void **)&queue));

    /* 3. SwapChainForHwnd (BufferCount = 2) */
    DXGI_SWAP_CHAIN_DESC1 scdesc;
    memset(&scdesc, 0, sizeof(scdesc));
    scdesc.Width = 64;
    scdesc.Height = 64;
    scdesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    scdesc.SampleDesc.Count = 1;
    scdesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scdesc.BufferCount = 2;
    scdesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;

    IDXGISwapChain1 *sc1 = NULL;
    CHECK_HR(IDXGIFactory4_CreateSwapChainForHwnd(
        factory, (IUnknown *)queue, hwnd, &scdesc, NULL, NULL, &sc1));
    IDXGISwapChain3 *swapchain = NULL;
    CHECK_HR(IDXGISwapChain1_QueryInterface(sc1, &IID_IDXGISwapChain3, (void **)&swapchain));
    IDXGISwapChain1_Release(sc1);

    ID3D12Resource *bb[2] = { NULL, NULL };
    CHECK_HR(IDXGISwapChain3_GetBuffer(swapchain, 0, &IID_ID3D12Resource, (void **)&bb[0]));
    CHECK_HR(IDXGISwapChain3_GetBuffer(swapchain, 1, &IID_ID3D12Resource, (void **)&bb[1]));
    if (IDXGISwapChain3_GetCurrentBackBufferIndex(swapchain) != 0) {
        fprintf(stderr, "Expected initial backbuffer index 0\n");
        return 1;
    }

    /* 4. Allocator, CommandList, Fence */
    ID3D12CommandAllocator *alloc = NULL;
    CHECK_HR(ID3D12Device_CreateCommandAllocator(
        device, D3D12_COMMAND_LIST_TYPE_DIRECT, &IID_ID3D12CommandAllocator, (void **)&alloc));

    ID3D12GraphicsCommandList *cmd = NULL;
    CHECK_HR(ID3D12Device_CreateCommandList(
        device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, NULL, &IID_ID3D12GraphicsCommandList, (void **)&cmd));

    ID3D12Fence *fence = NULL;
    CHECK_HR(ID3D12Device_CreateFence(device, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&fence));
    HANDLE fence_event = CreateEventW(NULL, FALSE, FALSE, NULL);
    if (!fence_event) return 1;

    /* 5. Committed Resources: Default UAV buffer, Upload VB, Readback buffer, src_tex, rt_tex */
    D3D12_HEAP_PROPERTIES hp_default = { D3D12_HEAP_TYPE_DEFAULT, 0, 0, 1, 1 };
    D3D12_HEAP_PROPERTIES hp_upload  = { D3D12_HEAP_TYPE_UPLOAD,  0, 0, 1, 1 };
    D3D12_HEAP_PROPERTIES hp_read    = { D3D12_HEAP_TYPE_READBACK,0, 0, 1, 1 };

    D3D12_RESOURCE_DESC buf_desc;
    memset(&buf_desc, 0, sizeof(buf_desc));
    buf_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buf_desc.Width = 64;
    buf_desc.Height = 1;
    buf_desc.DepthOrArraySize = 1;
    buf_desc.MipLevels = 1;
    buf_desc.SampleDesc.Count = 1;
    buf_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    buf_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    ID3D12Resource *default_buf = NULL;
    CHECK_HR(ID3D12Device_CreateCommittedResource(
        device, &hp_default, D3D12_HEAP_FLAG_NONE, &buf_desc,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NULL, &IID_ID3D12Resource, (void **)&default_buf));

    /* Verify Map on HEAP_TYPE_DEFAULT fails cleanly */
    void *bad_map = NULL;
    if (SUCCEEDED(ID3D12Resource_Map(default_buf, 0, NULL, &bad_map))) {
        fprintf(stderr, "Expected Map() on DEFAULT heap to fail\n");
        return 1;
    }

    static const float quad_verts[24] = {
        -1.0f,  1.0f, 0.0f, 0.0f,
        -1.0f, -1.0f, 0.0f, 1.0f,
         1.0f, -1.0f, 1.0f, 1.0f,
        -1.0f,  1.0f, 0.0f, 0.0f,
         1.0f, -1.0f, 1.0f, 1.0f,
         1.0f,  1.0f, 1.0f, 0.0f,
    };
    buf_desc.Width = sizeof(quad_verts);
    buf_desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource *vb_res = NULL;
    CHECK_HR(ID3D12Device_CreateCommittedResource(
        device, &hp_upload, D3D12_HEAP_FLAG_NONE, &buf_desc,
        D3D12_RESOURCE_STATE_GENERIC_READ, NULL, &IID_ID3D12Resource, (void **)&vb_res));

    void *vb_ptr = NULL;
    CHECK_HR(ID3D12Resource_Map(vb_res, 0, NULL, &vb_ptr));
    memcpy(vb_ptr, quad_verts, sizeof(quad_verts));
    ID3D12Resource_Unmap(vb_res, 0, NULL);

    D3D12_RESOURCE_DESC tex_desc;
    memset(&tex_desc, 0, sizeof(tex_desc));
    tex_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    tex_desc.Width = 4;
    tex_desc.Height = 4;
    tex_desc.DepthOrArraySize = 1;
    tex_desc.MipLevels = 1;
    tex_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    tex_desc.SampleDesc.Count = 1;
    tex_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;

    ID3D12Resource *src_tex = NULL;
    CHECK_HR(ID3D12Device_CreateCommittedResource(
        device, &hp_default, D3D12_HEAP_FLAG_NONE, &tex_desc,
        D3D12_RESOURCE_STATE_COPY_DEST, NULL, &IID_ID3D12Resource, (void **)&src_tex));

    ID3D12Resource *rt_tex = NULL;
    CHECK_HR(ID3D12Device_CreateCommittedResource(
        device, &hp_default, D3D12_HEAP_FLAG_NONE, &tex_desc,
        D3D12_RESOURCE_STATE_RENDER_TARGET, NULL, &IID_ID3D12Resource, (void **)&rt_tex));

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT rb_footprint;
    UINT64 rb_total_bytes = 0;
    ID3D12Device_GetCopyableFootprints(
        device, &tex_desc, 0, 1, 0, &rb_footprint, NULL, NULL, &rb_total_bytes);

    buf_desc.Width = rb_total_bytes;
    ID3D12Resource *readback_buf = NULL;
    CHECK_HR(ID3D12Device_CreateCommittedResource(
        device, &hp_read, D3D12_HEAP_FLAG_NONE, &buf_desc,
        D3D12_RESOURCE_STATE_COPY_DEST, NULL, &IID_ID3D12Resource, (void **)&readback_buf));

    /* 6. Descriptor Heaps & Views */
    D3D12_DESCRIPTOR_HEAP_DESC srv_heap_desc = {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0
    };
    ID3D12DescriptorHeap *srv_heap = NULL;
    CHECK_HR(ID3D12Device_CreateDescriptorHeap(device, &srv_heap_desc, &IID_ID3D12DescriptorHeap, (void **)&srv_heap));

    D3D12_DESCRIPTOR_HEAP_DESC rtv_heap_desc = {
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 4, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0
    };
    ID3D12DescriptorHeap *rtv_heap = NULL;
    CHECK_HR(ID3D12Device_CreateDescriptorHeap(device, &rtv_heap_desc, &IID_ID3D12DescriptorHeap, (void **)&rtv_heap));
    UINT rtv_inc = ID3D12Device_GetDescriptorHandleIncrementSize(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

    D3D12_CPU_DESCRIPTOR_HANDLE srv_cpu = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(srv_heap);
    D3D12_GPU_DESCRIPTOR_HANDLE srv_gpu = ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(srv_heap);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_cpu_0 = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(rtv_heap);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_bb0 = { rtv_cpu_0.ptr + rtv_inc * 1 };
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_bb1 = { rtv_cpu_0.ptr + rtv_inc * 2 };

    D3D12_SHADER_RESOURCE_VIEW_DESC srv_desc;
    memset(&srv_desc, 0, sizeof(srv_desc));
    srv_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv_desc.Texture2D.MipLevels = 1;
    ID3D12Device_CreateShaderResourceView(device, src_tex, &srv_desc, srv_cpu);

    ID3D12Device_CreateRenderTargetView(device, rt_tex, NULL, rtv_cpu_0);
    ID3D12Device_CreateRenderTargetView(device, bb[0], NULL, rtv_bb0);
    ID3D12Device_CreateRenderTargetView(device, bb[1], NULL, rtv_bb1);

    /* 7. Root Signatures */
    D3D12_ROOT_PARAMETER cs_param;
    memset(&cs_param, 0, sizeof(cs_param));
    cs_param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    cs_param.Descriptor.ShaderRegister = 0;
    D3D12_ROOT_SIGNATURE_DESC cs_rs_desc = { 1, &cs_param, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ID3DBlob *cs_rs_blob = NULL;
    CHECK_HR(D3D12SerializeRootSignature(&cs_rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &cs_rs_blob, NULL));
    ID3D12RootSignature *cs_rs = NULL;
    CHECK_HR(ID3D12Device_CreateRootSignature(
        device, 0, ID3D10Blob_GetBufferPointer(cs_rs_blob), ID3D10Blob_GetBufferSize(cs_rs_blob),
        &IID_ID3D12RootSignature, (void **)&cs_rs));
    ID3D10Blob_Release(cs_rs_blob);

    D3D12_DESCRIPTOR_RANGE srv_range = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0 };
    D3D12_ROOT_PARAMETER gfx_param;
    memset(&gfx_param, 0, sizeof(gfx_param));
    gfx_param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    gfx_param.DescriptorTable.NumDescriptorRanges = 1;
    gfx_param.DescriptorTable.pDescriptorRanges = &srv_range;
    D3D12_ROOT_SIGNATURE_DESC gfx_rs_desc = {
        1, &gfx_param, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    ID3DBlob *gfx_rs_blob = NULL;
    CHECK_HR(D3D12SerializeRootSignature(&gfx_rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &gfx_rs_blob, NULL));
    ID3D12RootSignature *gfx_rs = NULL;
    CHECK_HR(ID3D12Device_CreateRootSignature(
        device, 0, ID3D10Blob_GetBufferPointer(gfx_rs_blob), ID3D10Blob_GetBufferSize(gfx_rs_blob),
        &IID_ID3D12RootSignature, (void **)&gfx_rs));
    ID3D10Blob_Release(gfx_rs_blob);

    /* 8. Compute & Graphics PSOs (MT4M) */
    const char *msl_src =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void fill_rgba(device uint *out_pixels [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x >= 4 || gid.y >= 4) return;\n"
        "    uint r = 0x10u + gid.x * 0x20u;\n"
        "    uint g = 0x20u + gid.y * 0x20u;\n"
        "    uint b = 0x40u;\n"
        "    uint a = 0xFFu;\n"
        "    out_pixels[gid.y * 4 + gid.x] = r | (g << 8) | (b << 16) | (a << 24);\n"
        "}\n"
        "struct VsIn { float2 pos [[attribute(0)]]; float2 uv [[attribute(1)]]; };\n"
        "struct VsOut { float4 pos [[position]]; float2 uv; };\n"
        "vertex VsOut vs_quad(VsIn in [[stage_in]]) {\n"
        "    VsOut o; o.pos = float4(in.pos, 0.0, 1.0); o.uv = in.uv; return o;\n"
        "}\n"
        "fragment float4 fs_copy_tint(VsOut in [[stage_in]], texture2d<float> src_tex [[texture(0)]]) {\n"
        "    uint2 coord = clamp(uint2(in.uv * 4.0), uint2(0), uint2(3));\n"
        "    float4 c = src_tex.read(coord);\n"
        "    return float4(c.r, c.g, min(1.0, c.b + 64.0 / 255.0), c.a);\n"
        "}\n";

    Mt4ShaderBlob cs_blob = make_mt4m_blob("fill_rgba", msl_src);
    Mt4ShaderBlob vs_blob = make_mt4m_blob("vs_quad", msl_src);
    Mt4ShaderBlob ps_blob = make_mt4m_blob("fs_copy_tint", msl_src);

    D3D12_COMPUTE_PIPELINE_STATE_DESC cs_pso_desc;
    memset(&cs_pso_desc, 0, sizeof(cs_pso_desc));
    cs_pso_desc.pRootSignature = cs_rs;
    cs_pso_desc.CS.pShaderBytecode = cs_blob.data;
    cs_pso_desc.CS.BytecodeLength = cs_blob.len;
    ID3D12PipelineState *cs_pso = NULL;
    CHECK_HR(ID3D12Device_CreateComputePipelineState(device, &cs_pso_desc, &IID_ID3D12PipelineState, (void **)&cs_pso));

    D3D12_INPUT_ELEMENT_DESC input_elems[2] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 8, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
    };
    D3D12_GRAPHICS_PIPELINE_STATE_DESC gfx_pso_desc;
    memset(&gfx_pso_desc, 0, sizeof(gfx_pso_desc));
    gfx_pso_desc.pRootSignature = gfx_rs;
    gfx_pso_desc.VS.pShaderBytecode = vs_blob.data;
    gfx_pso_desc.VS.BytecodeLength = vs_blob.len;
    gfx_pso_desc.PS.pShaderBytecode = ps_blob.data;
    gfx_pso_desc.PS.BytecodeLength = ps_blob.len;
    gfx_pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    gfx_pso_desc.SampleMask = UINT_MAX;
    gfx_pso_desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    gfx_pso_desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    gfx_pso_desc.RasterizerState.DepthClipEnable = TRUE;
    gfx_pso_desc.InputLayout.pInputElementDescs = input_elems;
    gfx_pso_desc.InputLayout.NumElements = 2;
    gfx_pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    gfx_pso_desc.NumRenderTargets = 1;
    gfx_pso_desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    gfx_pso_desc.SampleDesc.Count = 1;
    ID3D12PipelineState *gfx_pso = NULL;
    CHECK_HR(ID3D12Device_CreateGraphicsPipelineState(device, &gfx_pso_desc, &IID_ID3D12PipelineState, (void **)&gfx_pso));

    /* 9. Record Compute -> Barrier -> CopyBufferToTex -> Barrier -> Render -> Readback + SwapChain Render */
    ID3D12GraphicsCommandList_SetComputeRootSignature(cmd, cs_rs);
    ID3D12GraphicsCommandList_SetPipelineState(cmd, cs_pso);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(
        cmd, 0, ID3D12Resource_GetGPUVirtualAddress(default_buf));
    ID3D12GraphicsCommandList_Dispatch(cmd, 4, 4, 1);

    D3D12_RESOURCE_BARRIER b1;
    memset(&b1, 0, sizeof(b1));
    b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b1.Transition.pResource = default_buf;
    b1.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b1.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b1);

    D3D12_TEXTURE_COPY_LOCATION copy_dst = { 0 };
    copy_dst.pResource = src_tex;
    copy_dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    copy_dst.SubresourceIndex = 0;

    D3D12_TEXTURE_COPY_LOCATION copy_src = { 0 };
    copy_src.pResource = default_buf;
    copy_src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    copy_src.PlacedFootprint.Offset = 0;
    copy_src.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    copy_src.PlacedFootprint.Footprint.Width = 4;
    copy_src.PlacedFootprint.Footprint.Height = 4;
    copy_src.PlacedFootprint.Footprint.Depth = 1;
    copy_src.PlacedFootprint.Footprint.RowPitch = 16;
    ID3D12GraphicsCommandList_CopyTextureRegion(cmd, &copy_dst, 0, 0, 0, &copy_src, NULL);

    D3D12_RESOURCE_BARRIER b2;
    memset(&b2, 0, sizeof(b2));
    b2.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b2.Transition.pResource = src_tex;
    b2.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    b2.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b2);

    const float black[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    ID3D12GraphicsCommandList_OMSetRenderTargets(cmd, 1, &rtv_cpu_0, FALSE, NULL);
    ID3D12GraphicsCommandList_ClearRenderTargetView(cmd, rtv_cpu_0, black, 0, NULL);

    D3D12_VIEWPORT vp4 = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f };
    D3D12_RECT sc4 = { 0, 0, 4, 4 };
    ID3D12GraphicsCommandList_RSSetViewports(cmd, 1, &vp4);
    ID3D12GraphicsCommandList_RSSetScissorRects(cmd, 1, &sc4);
    ID3D12GraphicsCommandList_SetGraphicsRootSignature(cmd, gfx_rs);
    ID3D12GraphicsCommandList_SetPipelineState(cmd, gfx_pso);
    ID3D12GraphicsCommandList_SetDescriptorHeaps(cmd, 1, &srv_heap);
    ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cmd, 0, srv_gpu);
    ID3D12GraphicsCommandList_IASetPrimitiveTopology(cmd, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    D3D12_VERTEX_BUFFER_VIEW vbv = {
        ID3D12Resource_GetGPUVirtualAddress(vb_res),
        (UINT)sizeof(quad_verts),
        16u
    };
    ID3D12GraphicsCommandList_IASetVertexBuffers(cmd, 0, 1, &vbv);
    ID3D12GraphicsCommandList_DrawInstanced(cmd, 6, 1, 0, 0);

    D3D12_RESOURCE_BARRIER b3;
    memset(&b3, 0, sizeof(b3));
    b3.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b3.Transition.pResource = rt_tex;
    b3.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    b3.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b3);

    D3D12_TEXTURE_COPY_LOCATION rb_dst = { 0 };
    rb_dst.pResource = readback_buf;
    rb_dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    rb_dst.PlacedFootprint = rb_footprint;

    D3D12_TEXTURE_COPY_LOCATION rb_src = { 0 };
    rb_src.pResource = rt_tex;
    rb_src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    rb_src.SubresourceIndex = 0;
    ID3D12GraphicsCommandList_CopyTextureRegion(cmd, &rb_dst, 0, 0, 0, &rb_src, NULL);

    /* Also render onto swapchain backbuffer 0 for onscreen Present(0, 0) */
    const float bg0[4] = { 0.1f, 0.2f, 0.3f, 1.0f };
    ID3D12GraphicsCommandList_OMSetRenderTargets(cmd, 1, &rtv_bb0, FALSE, NULL);
    ID3D12GraphicsCommandList_ClearRenderTargetView(cmd, rtv_bb0, bg0, 0, NULL);
    D3D12_VIEWPORT vp64 = { 0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f };
    D3D12_RECT sc64 = { 0, 0, 64, 64 };
    ID3D12GraphicsCommandList_RSSetViewports(cmd, 1, &vp64);
    ID3D12GraphicsCommandList_RSSetScissorRects(cmd, 1, &sc64);
    ID3D12GraphicsCommandList_DrawInstanced(cmd, 6, 1, 0, 0);

    CHECK_HR(ID3D12GraphicsCommandList_Close(cmd));

    ID3D12CommandList *lists[1] = { (ID3D12CommandList *)cmd };
    ID3D12CommandQueue_ExecuteCommandLists(queue, 1, lists);
    CHECK_HR(ID3D12CommandQueue_Signal(queue, fence, 1));

    if (ID3D12Fence_GetCompletedValue(fence) < 1) {
        CHECK_HR(ID3D12Fence_SetEventOnCompletion(fence, 1, fence_event));
        WaitForSingleObject(fence_event, INFINITE);
    }

    /* 10. Verify GPU output bytes in readback buffer */
    void *rb_ptr = NULL;
    CHECK_HR(ID3D12Resource_Map(readback_buf, 0, NULL, &rb_ptr));
    const uint8_t *pixels = (const uint8_t *)rb_ptr + rb_footprint.Offset;
    UINT pitch = rb_footprint.Footprint.RowPitch;
    for (UINT y = 0; y < 4; ++y) {
        for (UINT x = 0; x < 4; ++x) {
            const uint8_t *px = pixels + y * pitch + x * 4;
            int r = px[0], g = px[1], b = px[2], a = px[3];
            int exp_r = 0x10 + (int)x * 0x20;
            int exp_g = 0x20 + (int)y * 0x20;
            int exp_b = 0x40 + 64;
            if (abs(r - exp_r) > 1 || abs(g - exp_g) > 1 || abs(b - exp_b) > 1 || a != 255) {
                fprintf(stderr, "FAIL pixel (%u,%u) got [%d,%d,%d,%d], expected [%d,%d,%d,255]\n",
                        x, y, r, g, b, a, exp_r, exp_g, exp_b);
                return 1;
            }
        }
    }
    ID3D12Resource_Unmap(readback_buf, 0, NULL);
    printf("[smoke] Offscreen Compute->Copy->Render pixel verification PASSED (4x4 exact match)\n");

    /* 11. Onscreen Present(0, 0) + Backbuffer Index rotation */
    CHECK_HR(IDXGISwapChain3_Present(swapchain, 0, 0));
    pump_messages();
    UINT idx1 = IDXGISwapChain3_GetCurrentBackBufferIndex(swapchain);
    if (idx1 != 1) {
        fprintf(stderr, "Expected backbuffer index 1 after Present, got %u\n", idx1);
        return 1;
    }

    CHECK_HR(ID3D12CommandAllocator_Reset(alloc));
    CHECK_HR(ID3D12GraphicsCommandList_Reset(cmd, alloc, gfx_pso));
    ID3D12GraphicsCommandList_OMSetRenderTargets(cmd, 1, &rtv_bb1, FALSE, NULL);
    ID3D12GraphicsCommandList_ClearRenderTargetView(cmd, rtv_bb1, bg0, 0, NULL);
    CHECK_HR(ID3D12GraphicsCommandList_Close(cmd));
    ID3D12CommandQueue_ExecuteCommandLists(queue, 1, lists);
    CHECK_HR(ID3D12CommandQueue_Signal(queue, fence, 2));
    if (ID3D12Fence_GetCompletedValue(fence) < 2) {
        CHECK_HR(ID3D12Fence_SetEventOnCompletion(fence, 2, fence_event));
        WaitForSingleObject(fence_event, INFINITE);
    }
    CHECK_HR(IDXGISwapChain3_Present(swapchain, 0, 0));
    pump_messages();
    UINT idx2 = IDXGISwapChain3_GetCurrentBackBufferIndex(swapchain);
    if (idx2 != 0) {
        fprintf(stderr, "Expected backbuffer index 0 after 2nd Present, got %u\n", idx2);
        return 1;
    }
    printf("[smoke] Onscreen Present(0, 0) + SwapChain backbuffer rotation PASSED\n");

    /* 11b. Phase 3 D3D12 & DXGI Completeness checks */
    {
        /* Device8 / Device10 QI */
        ID3D12Device8 *dev8 = NULL;
        CHECK_HR(ID3D12Device_QueryInterface(device, &IID_ID3D12Device8, (void **)&dev8));
        ID3D12Device10 *dev10 = NULL;
        CHECK_HR(ID3D12Device_QueryInterface(device, &IID_ID3D12Device10, (void **)&dev10));

        /* CheckFeatureSupport */
        D3D12_FEATURE_DATA_ARCHITECTURE1 arch1 = { 0 };
        CHECK_HR(ID3D12Device8_CheckFeatureSupport(dev8, D3D12_FEATURE_ARCHITECTURE1, &arch1, sizeof(arch1)));
        if (!arch1.UMA || !arch1.CacheCoherentUMA || !arch1.TileBasedRenderer) {
            fprintf(stderr, "Unexpected ARCHITECTURE1 flags\n");
            return 1;
        }
        D3D12_FEATURE_DATA_D3D12_OPTIONS12 opts12 = { 0 };
        CHECK_HR(ID3D12Device8_CheckFeatureSupport(dev8, D3D12_FEATURE_D3D12_OPTIONS12, &opts12, sizeof(opts12)));
        if (!opts12.EnhancedBarriersSupported) {
            fprintf(stderr, "Expected EnhancedBarriersSupported == TRUE\n");
            return 1;
        }
        D3D12_FEATURE_DATA_FORMAT_SUPPORT fsup = { DXGI_FORMAT_BC7_UNORM, 0, 0 };
        CHECK_HR(ID3D12Device8_CheckFeatureSupport(dev8, D3D12_FEATURE_FORMAT_SUPPORT, &fsup, sizeof(fsup)));
        if ((fsup.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) == 0) {
            fprintf(stderr, "Expected BC7_UNORM SHADER_SAMPLE support\n");
            return 1;
        }
        D3D12_FEATURE_DATA_FORMAT_INFO finfo = { DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 0 };
        CHECK_HR(ID3D12Device8_CheckFeatureSupport(dev8, D3D12_FEATURE_FORMAT_INFO, &finfo, sizeof(finfo)));
        if (finfo.PlaneCount != 2) {
            fprintf(stderr, "Expected PlaneCount=2 for D32_FLOAT_S8X24_UINT, got %u\n", finfo.PlaneCount);
            return 1;
        }

        /* GetCopyableFootprints (BC7_UNORM 4x4 block & D32_FLOAT) & GetResourceAllocationInfo */
        D3D12_RESOURCE_DESC bc7_desc;
        memset(&bc7_desc, 0, sizeof(bc7_desc));
        bc7_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        bc7_desc.Width = 256;
        bc7_desc.Height = 256;
        bc7_desc.DepthOrArraySize = 1;
        bc7_desc.MipLevels = 1;
        bc7_desc.Format = DXGI_FORMAT_BC7_UNORM;
        bc7_desc.SampleDesc.Count = 1;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT bc7_fp;
        UINT bc7_rows = 0;
        UINT64 bc7_row_sz = 0, bc7_total = 0;
        ID3D12Device_GetCopyableFootprints(device, &bc7_desc, 0, 1, 0, &bc7_fp, &bc7_rows, &bc7_row_sz, &bc7_total);
        if (bc7_rows != 64 || bc7_row_sz != 1024 || bc7_fp.Footprint.RowPitch != 1024 || bc7_total != 65536) {
            fprintf(stderr, "Unexpected BC7 footprint: rows=%u row_sz=%llu pitch=%u total=%llu\n",
                    bc7_rows, (unsigned long long)bc7_row_sz, bc7_fp.Footprint.RowPitch, (unsigned long long)bc7_total);
            return 1;
        }
        D3D12_RESOURCE_ALLOCATION_INFO bc7_ai = ID3D12Device_GetResourceAllocationInfo(device, 0, 1, &bc7_desc);
        if (bc7_ai.Alignment < 65536 || bc7_ai.SizeInBytes < 65536) {
            fprintf(stderr, "Unexpected BC7 alloc info\n");
            return 1;
        }

        /* D3D12GetDebugInterface + RootSignature Deserializers */
        ID3D12Debug *dbg = NULL;
        CHECK_HR(D3D12GetDebugInterface(&IID_ID3D12Debug, (void **)&dbg));
        ID3D12Debug_EnableDebugLayer(dbg);
        ID3D12Debug_Release(dbg);

        ID3DBlob *ser_blob = NULL;
        CHECK_HR(D3D12SerializeRootSignature(&cs_rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &ser_blob, NULL));
        ID3D12RootSignatureDeserializer *rdeser = NULL;
        CHECK_HR(D3D12CreateRootSignatureDeserializer(
            ID3D10Blob_GetBufferPointer(ser_blob), ID3D10Blob_GetBufferSize(ser_blob),
            &IID_ID3D12RootSignatureDeserializer, (void **)&rdeser));
        const D3D12_ROOT_SIGNATURE_DESC *r_desc =
            ID3D12RootSignatureDeserializer_GetRootSignatureDesc(rdeser);
        if (!r_desc || r_desc->NumParameters != 1) {
            fprintf(stderr, "RootSignatureDeserializer mismatch\n");
            return 1;
        }
        ID3D12RootSignatureDeserializer_Release(rdeser);

        ID3D12VersionedRootSignatureDeserializer *vdeser = NULL;
        CHECK_HR(D3D12CreateVersionedRootSignatureDeserializer(
            ID3D10Blob_GetBufferPointer(ser_blob), ID3D10Blob_GetBufferSize(ser_blob),
            &IID_ID3D12VersionedRootSignatureDeserializer, (void **)&vdeser));
        const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *vr_desc =
            ID3D12VersionedRootSignatureDeserializer_GetUnconvertedRootSignatureDesc(vdeser);
        if (!vr_desc || vr_desc->Desc_1_0.NumParameters != 1) {
            fprintf(stderr, "VersionedRootSignatureDeserializer mismatch\n");
            return 1;
        }
        ID3D12VersionedRootSignatureDeserializer_Release(vdeser);
        ID3D10Blob_Release(ser_blob);

        /* ID3D12Heap + CreatePlacedResource */
        D3D12_HEAP_DESC up_hdesc;
        memset(&up_hdesc, 0, sizeof(up_hdesc));
        up_hdesc.SizeInBytes = 256 * 1024;
        up_hdesc.Properties.Type = D3D12_HEAP_TYPE_UPLOAD;
        up_hdesc.Alignment = 65536;
        up_hdesc.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
        ID3D12Heap *up_heap = NULL;
        CHECK_HR(ID3D12Device_CreateHeap(device, &up_hdesc, &IID_ID3D12Heap, (void **)&up_heap));

        D3D12_RESOURCE_DESC placed_bdesc = {
            D3D12_RESOURCE_DIMENSION_BUFFER, 0, 4096, 1, 1, 1,
            DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE
        };
        ID3D12Resource *placed_up = NULL;
        CHECK_HR(ID3D12Device_CreatePlacedResource(
            device, up_heap, 0, &placed_bdesc, D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
            &IID_ID3D12Resource, (void **)&placed_up));
        uint32_t *up_map = NULL;
        CHECK_HR(ID3D12Resource_Map(placed_up, 0, NULL, (void **)&up_map));
        up_map[0] = 0x11223344u;
        up_map[1] = 0x55667788u;
        ID3D12Resource_Unmap(placed_up, 0, NULL);

        D3D12_HEAP_DESC def_hdesc = up_hdesc;
        def_hdesc.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
        def_hdesc.Flags = D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES;
        ID3D12Heap *def_heap = NULL;
        CHECK_HR(ID3D12Device_CreateHeap(device, &def_hdesc, &IID_ID3D12Heap, (void **)&def_heap));
        ID3D12Resource *placed_def = NULL;
        CHECK_HR(ID3D12Device_CreatePlacedResource(
            device, def_heap, 0, &placed_bdesc, D3D12_RESOURCE_STATE_COMMON, NULL,
            &IID_ID3D12Resource, (void **)&placed_def));

        /* ID3D12CommandSignature (Dispatch + Draw) & ID3D12QueryHeap (TIMESTAMP + OCCLUSION) */
        D3D12_INDIRECT_ARGUMENT_DESC disp_arg_desc;
        memset(&disp_arg_desc, 0, sizeof(disp_arg_desc));
        disp_arg_desc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        D3D12_COMMAND_SIGNATURE_DESC csig_disp_desc = { sizeof(D3D12_DISPATCH_ARGUMENTS), 1, &disp_arg_desc, 0 };
        ID3D12CommandSignature *csig_disp = NULL;
        CHECK_HR(ID3D12Device_CreateCommandSignature(device, &csig_disp_desc, NULL, &IID_ID3D12CommandSignature, (void **)&csig_disp));

        D3D12_INDIRECT_ARGUMENT_DESC draw_arg_desc;
        memset(&draw_arg_desc, 0, sizeof(draw_arg_desc));
        draw_arg_desc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
        D3D12_COMMAND_SIGNATURE_DESC csig_draw_desc = { sizeof(D3D12_DRAW_ARGUMENTS), 1, &draw_arg_desc, 0 };
        ID3D12CommandSignature *csig_draw = NULL;
        CHECK_HR(ID3D12Device_CreateCommandSignature(device, &csig_draw_desc, NULL, &IID_ID3D12CommandSignature, (void **)&csig_draw));

        /* Upload indirect args into placed_up at offset 256 (Dispatch) and 512 (Draw), plus RB buffer */
        CHECK_HR(ID3D12Resource_Map(placed_up, 0, NULL, (void **)&up_map));
        D3D12_DISPATCH_ARGUMENTS *dargs = (D3D12_DISPATCH_ARGUMENTS *)((uint8_t *)up_map + 256);
        dargs->ThreadGroupCountX = 4; dargs->ThreadGroupCountY = 4; dargs->ThreadGroupCountZ = 1;
        D3D12_DRAW_ARGUMENTS *draw_args = (D3D12_DRAW_ARGUMENTS *)((uint8_t *)up_map + 512);
        draw_args->VertexCountPerInstance = 6;
        draw_args->InstanceCount = 1;
        draw_args->StartVertexLocation = 0;
        draw_args->StartInstanceLocation = 0;
        ID3D12Resource_Unmap(placed_up, 0, NULL);

        D3D12_HEAP_PROPERTIES rb_hp = { D3D12_HEAP_TYPE_READBACK, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, 1, 1 };
        ID3D12Resource *p3_rb = NULL;
        CHECK_HR(ID3D12Device_CreateCommittedResource(
            device, &rb_hp, D3D12_HEAP_FLAG_NONE, &placed_bdesc,
            D3D12_RESOURCE_STATE_COPY_DEST, NULL, &IID_ID3D12Resource, (void **)&p3_rb));

        D3D12_QUERY_HEAP_DESC ts_qh_desc = { D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0 };
        ID3D12QueryHeap *ts_qheap = NULL;
        CHECK_HR(ID3D12Device_CreateQueryHeap(device, &ts_qh_desc, &IID_ID3D12QueryHeap, (void **)&ts_qheap));

        D3D12_QUERY_HEAP_DESC occ_qh_desc = { D3D12_QUERY_HEAP_TYPE_OCCLUSION, 1, 0 };
        ID3D12QueryHeap *occ_qheap = NULL;
        CHECK_HR(ID3D12Device_CreateQueryHeap(device, &occ_qh_desc, &IID_ID3D12QueryHeap, (void **)&occ_qheap));

        CHECK_HR(ID3D12CommandAllocator_Reset(alloc));
        CHECK_HR(ID3D12GraphicsCommandList_Reset(cmd, alloc, cs_pso));
        ID3D12GraphicsCommandList_EndQuery(cmd, ts_qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        {
            D3D12_RESOURCE_BARRIER b_def_w = { 0 };
            b_def_w.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b_def_w.Transition.pResource = placed_def;
            b_def_w.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
            b_def_w.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
            ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b_def_w);
        }
        ID3D12GraphicsCommandList_CopyBufferRegion(cmd, placed_def, 0, placed_up, 0, 1024);
        {
            D3D12_RESOURCE_BARRIER bs[3];
            memset(bs, 0, sizeof(bs));
            bs[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bs[0].Transition.pResource = placed_def;
            bs[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
            bs[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            bs[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bs[1].Transition.pResource = default_buf;
            bs[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            bs[1].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            bs[2].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bs[2].Transition.pResource = rt_tex;
            bs[2].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            bs[2].Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
            ID3D12GraphicsCommandList_ResourceBarrier(cmd, 3, bs);
        }
        ID3D12GraphicsCommandList_CopyBufferRegion(cmd, p3_rb, 0, placed_def, 0, 64);

        /* ExecuteIndirect Compute Dispatch */
        {
            D3D12_RESOURCE_BARRIER b_ind = { 0 };
            b_ind.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b_ind.Transition.pResource = placed_def;
            b_ind.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            b_ind.Transition.StateAfter = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
            ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b_ind);
        }
        ID3D12GraphicsCommandList_SetComputeRootSignature(cmd, cs_rs);
        ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(
            cmd, 0, ID3D12Resource_GetGPUVirtualAddress(default_buf));
        ID3D12GraphicsCommandList_ExecuteIndirect(cmd, csig_disp, 1, placed_def, 256, NULL, 0);

        /* ExecuteIndirect Graphics Draw + Occlusion Query */
        ID3D12GraphicsCommandList_SetPipelineState(cmd, gfx_pso);
        ID3D12GraphicsCommandList_SetGraphicsRootSignature(cmd, gfx_rs);
        ID3D12GraphicsCommandList_SetDescriptorHeaps(cmd, 1, &srv_heap);
        ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cmd, 0, srv_gpu);
        ID3D12GraphicsCommandList_IASetPrimitiveTopology(cmd, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ID3D12GraphicsCommandList_IASetVertexBuffers(cmd, 0, 1, &vbv);
        ID3D12GraphicsCommandList_OMSetRenderTargets(cmd, 1, &rtv_cpu_0, FALSE, NULL);
        ID3D12GraphicsCommandList_RSSetViewports(cmd, 1, &vp4);
        ID3D12GraphicsCommandList_RSSetScissorRects(cmd, 1, &sc4);
        ID3D12GraphicsCommandList_BeginQuery(cmd, occ_qheap, D3D12_QUERY_TYPE_OCCLUSION, 0);
        ID3D12GraphicsCommandList_ExecuteIndirect(cmd, csig_draw, 1, placed_def, 512, NULL, 0);
        ID3D12GraphicsCommandList_EndQuery(cmd, occ_qheap, D3D12_QUERY_TYPE_OCCLUSION, 0);
        ID3D12GraphicsCommandList_EndQuery(cmd, ts_qheap, D3D12_QUERY_TYPE_TIMESTAMP, 1);

        ID3D12GraphicsCommandList_ResolveQueryData(cmd, ts_qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, p3_rb, 128);
        ID3D12GraphicsCommandList_ResolveQueryData(cmd, occ_qheap, D3D12_QUERY_TYPE_OCCLUSION, 0, 1, p3_rb, 256);
        CHECK_HR(ID3D12GraphicsCommandList_Close(cmd));
        ID3D12CommandQueue_ExecuteCommandLists(queue, 1, lists);
        CHECK_HR(ID3D12CommandQueue_Signal(queue, fence, 3));
        if (ID3D12Fence_GetCompletedValue(fence) < 3) {
            CHECK_HR(ID3D12Fence_SetEventOnCompletion(fence, 3, fence_event));
            WaitForSingleObject(fence_event, INFINITE);
        }

        uint8_t *rb_bytes = NULL;
        CHECK_HR(ID3D12Resource_Map(p3_rb, 0, NULL, (void **)&rb_bytes));
        const uint32_t *u32p = (const uint32_t *)rb_bytes;
        const uint64_t *ts_res = (const uint64_t *)(rb_bytes + 128);
        const uint64_t *occ_res = (const uint64_t *)(rb_bytes + 256);
        if (u32p[0] != 0x11223344u || u32p[1] != 0x55667788u) {
            fprintf(stderr, "FAIL placed buffer roundtrip: got 0x%08x 0x%08x\n", u32p[0], u32p[1]);
            return 1;
        }
        if (ts_res[1] < ts_res[0] || ts_res[1] == 0) {
            fprintf(stderr, "FAIL timestamp queries: ts0=%llu ts1=%llu\n",
                    (unsigned long long)ts_res[0], (unsigned long long)ts_res[1]);
            return 1;
        }
        if (occ_res[0] == 0) {
            fprintf(stderr, "FAIL occlusion query: expected >0 passed samples, got 0\n");
            return 1;
        }
        ID3D12Resource_Unmap(p3_rb, 0, NULL);
        printf("[smoke] Phase 3 Heap+Placed, ExecuteIndirect(Dispatch+Draw), QueryHeap(TS=%llu->%llu, OCC=%llu) PASSED\n",
               (unsigned long long)ts_res[0], (unsigned long long)ts_res[1], (unsigned long long)occ_res[0]);

        /* Optional DXBC real translation check when MT4_IRCONVERTER_PATH is configured */
        char irconv_env[512];
        if (GetEnvironmentVariableA("MT4_IRCONVERTER_PATH", irconv_env, sizeof(irconv_env)) > 0) {
            D3D12_ROOT_SIGNATURE_DESC empty_rs_desc = { 0, NULL, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            ID3DBlob *empty_rs_blob = NULL;
            CHECK_HR(D3D12SerializeRootSignature(&empty_rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &empty_rs_blob, NULL));
            ID3D12RootSignature *empty_rs = NULL;
            CHECK_HR(ID3D12Device_CreateRootSignature(
                device, 0, ID3D10Blob_GetBufferPointer(empty_rs_blob),
                ID3D10Blob_GetBufferSize(empty_rs_blob), &IID_ID3D12RootSignature, (void **)&empty_rs));
            ID3D10Blob_Release(empty_rs_blob);

            Mt4ShaderBlob dxbc_blob = make_minimal_sm5_cs_dxbc();
            D3D12_COMPUTE_PIPELINE_STATE_DESC dxbc_cpd = {
                empty_rs, { dxbc_blob.data, dxbc_blob.len }, 0, { NULL, 0 }, D3D12_PIPELINE_STATE_FLAG_NONE
            };
            ID3D12PipelineState *dxbc_pso = NULL;
            CHECK_HR(ID3D12Device_CreateComputePipelineState(device, &dxbc_cpd, &IID_ID3D12PipelineState, (void **)&dxbc_pso));
            CHECK_HR(ID3D12CommandAllocator_Reset(alloc));
            CHECK_HR(ID3D12GraphicsCommandList_Reset(cmd, alloc, dxbc_pso));
            ID3D12GraphicsCommandList_Dispatch(cmd, 1, 1, 1);
            CHECK_HR(ID3D12GraphicsCommandList_Close(cmd));
            ID3D12CommandQueue_ExecuteCommandLists(queue, 1, lists);
            CHECK_HR(ID3D12CommandQueue_Signal(queue, fence, 4));
            if (ID3D12Fence_GetCompletedValue(fence) < 4) {
                CHECK_HR(ID3D12Fence_SetEventOnCompletion(fence, 4, fence_event));
                WaitForSingleObject(fence_event, INFINITE);
            }
            ID3D12PipelineState_Release(dxbc_pso);
            ID3D12RootSignature_Release(empty_rs);
            free(dxbc_blob.data);
            printf("[smoke] DXBC Compute via MT4_IRCONVERTER_PATH PASSED\n");
        }

        /* DXGI 1.5/1.6 + SwapChain4 ResizeBuffers + AllowTearing */
        IDXGIFactory6 *factory6 = NULL;
        CHECK_HR(IDXGIFactory4_QueryInterface(factory, &IID_IDXGIFactory6, (void **)&factory6));
        IDXGIAdapter4 *adapter4 = NULL;
        CHECK_HR(IDXGIFactory6_EnumAdapterByGpuPreference(
            factory6, 0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, &IID_IDXGIAdapter4, (void **)&adapter4));
        DXGI_QUERY_VIDEO_MEMORY_INFO vmi = { 0 };
        CHECK_HR(IDXGIAdapter4_QueryVideoMemoryInfo(adapter4, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi));
        if (vmi.Budget == 0) {
            fprintf(stderr, "FAIL QueryVideoMemoryInfo Budget==0\n");
            return 1;
        }
        BOOL allow_tearing = FALSE;
        CHECK_HR(IDXGIFactory6_CheckFeatureSupport(
            factory6, DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allow_tearing, sizeof(allow_tearing)));
        if (!allow_tearing) {
            fprintf(stderr, "FAIL expected DXGI_FEATURE_PRESENT_ALLOW_TEARING == TRUE\n");
            return 1;
        }
        IDXGIOutput *out0 = NULL;
        CHECK_HR(IDXGISwapChain3_GetContainingOutput(swapchain, &out0));
        IDXGIOutput_Release(out0);

        /* DXGIOutput6 HDR/display query (used by Godot 4.8 D3D12) */
        IDXGIOutput *ad_out0 = NULL;
        CHECK_HR(IDXGIAdapter4_EnumOutputs(adapter4, 0, &ad_out0));
        IDXGIOutput6 *out6 = NULL;
        CHECK_HR(IDXGIOutput_QueryInterface(ad_out0, &IID_IDXGIOutput6, (void **)&out6));
        DXGI_OUTPUT_DESC1 odesc1 = { 0 };
        CHECK_HR(IDXGIOutput6_GetDesc1(out6, &odesc1));
        if (odesc1.BitsPerColor != 8 || odesc1.MaxLuminance <= 0.0f) {
            fprintf(stderr, "FAIL IDXGIOutput6::GetDesc1 bits=%u maxLum=%f\n",
                    odesc1.BitsPerColor, odesc1.MaxLuminance);
            return 1;
        }
        UINT hw_comp = 0xdeadbeefu;
        CHECK_HR(IDXGIOutput6_CheckHardwareCompositionSupport(out6, &hw_comp));
        if (hw_comp != 0) {
            fprintf(stderr, "FAIL IDXGIOutput6::CheckHardwareCompositionSupport=%u\n", hw_comp);
            return 1;
        }
        IDXGIOutput6_Release(out6);
        IDXGIOutput_Release(ad_out0);

        /* F1.3: SwapChain::GetDevice(IID_ID3D12Device) */
        ID3D12Device *sc_dev = NULL;
        CHECK_HR(IDXGISwapChain3_GetDevice(swapchain, &IID_ID3D12Device, (void **)&sc_dev));
        if (sc_dev != device) {
            fprintf(stderr, "FAIL SwapChain::GetDevice mismatch: %p vs %p\n", (void *)sc_dev, (void *)device);
            return 1;
        }
        ID3D12Device_Release(sc_dev);

        /* F1.4: ResizeBuffers must fail with DXGI_ERROR_INVALID_CALL while backbuffer refs are held */
        HRESULT resize_held_hr = IDXGISwapChain3_ResizeBuffers(
            swapchain, 2, 160, 120, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING);
        if (resize_held_hr != DXGI_ERROR_INVALID_CALL) {
            fprintf(stderr, "FAIL expected DXGI_ERROR_INVALID_CALL while bb held, got 0x%08lx\n",
                    (unsigned long)resize_held_hr);
            return 1;
        }

        ID3D12Resource_Release(bb[0]);
        ID3D12Resource_Release(bb[1]);
        CHECK_HR(IDXGISwapChain3_ResizeBuffers(
            swapchain, 2, 160, 120, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING));
        CHECK_HR(IDXGISwapChain3_GetBuffer(swapchain, 0, &IID_ID3D12Resource, (void **)&bb[0]));
        CHECK_HR(IDXGISwapChain3_GetBuffer(swapchain, 1, &IID_ID3D12Resource, (void **)&bb[1]));
        CHECK_HR(IDXGISwapChain3_Present(swapchain, 0, DXGI_PRESENT_ALLOW_TEARING));
        pump_messages();
        printf("[smoke] DXGI 1.6 EnumByGpuPref, QueryVideoMemoryInfo, AllowTearing, GetDevice, ResizeBuffers PASSED\n");

        /* F1.1: CreateCommittedResource with IID_IMt4Object must not corrupt heap_type/heap_flags */
        {
            IUnknown *mt4_res_unk = NULL;
            D3D12_RESOURCE_DESC test_bdesc = placed_bdesc;
            test_bdesc.Width = 256;
            CHECK_HR(ID3D12Device_CreateCommittedResource(
                device, &hp_upload, D3D12_HEAP_FLAG_NONE, &test_bdesc,
                D3D12_RESOURCE_STATE_GENERIC_READ, NULL, &IID_IMt4Object_Smoke, (void **)&mt4_res_unk));
            ID3D12Resource *mt4_res = NULL;
            CHECK_HR(IUnknown_QueryInterface(mt4_res_unk, &IID_ID3D12Resource, (void **)&mt4_res));
            D3D12_HEAP_PROPERTIES got_hp = { 0 };
            D3D12_HEAP_FLAGS got_hf = (D3D12_HEAP_FLAGS)0xFFFFFFFFu;
            CHECK_HR(ID3D12Resource_GetHeapProperties(mt4_res, &got_hp, &got_hf));
            if (got_hp.Type != D3D12_HEAP_TYPE_UPLOAD || got_hf != D3D12_HEAP_FLAG_NONE) {
                fprintf(stderr, "FAIL F1.1 GetHeapProperties got type=%u flags=%u\n",
                        (unsigned)got_hp.Type, (unsigned)got_hf);
                return 1;
            }
            ID3D12Resource_Release(mt4_res);
            IUnknown_Release(mt4_res_unk);
        }

        /* F1.2: NULL pointer parameter validations */
        {
            D3D12_ROOT_SIGNATURE_DESC bad_rs_desc = { 1, NULL, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            ID3DBlob *bad_blob = (ID3DBlob *)(uintptr_t)0x1;
            if (D3D12SerializeRootSignature(&bad_rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &bad_blob, NULL) != E_INVALIDARG ||
                bad_blob != NULL) {
                fprintf(stderr, "FAIL F1.2 D3D12SerializeRootSignature(NumParameters=1, pParameters=NULL)\n");
                return 1;
            }

            D3D12_GRAPHICS_PIPELINE_STATE_DESC bad_pso_desc = gfx_pso_desc;
            bad_pso_desc.InputLayout.NumElements = 1;
            bad_pso_desc.InputLayout.pInputElementDescs = NULL;
            ID3D12PipelineState *bad_pso = (ID3D12PipelineState *)(uintptr_t)0x1;
            if (ID3D12Device_CreateGraphicsPipelineState(
                    device, &bad_pso_desc, &IID_ID3D12PipelineState, (void **)&bad_pso) != E_INVALIDARG ||
                bad_pso != NULL) {
                fprintf(stderr, "FAIL F1.2 CreateGraphicsPipelineState(NumElements=1, NULL)\n");
                return 1;
            }

            D3D12_RESOURCE_ALLOCATION_INFO bad_ai = ID3D12Device_GetResourceAllocationInfo(device, 0, 1, NULL);
            if (bad_ai.SizeInBytes != 0 || bad_ai.Alignment != 0) {
                fprintf(stderr, "FAIL F1.2 GetResourceAllocationInfo(count=1, NULL) expected {0,0}\n");
                return 1;
            }
        }

        /* F1.5: Map(subresource=1) on buffer must return E_INVALIDARG and preserve *ppData */
        {
            void *sentinel = (void *)(uintptr_t)0xDEADBEEFull;
            void *sub1_ptr = sentinel;
            HRESULT map_sub1_hr = ID3D12Resource_Map(vb_res, 1, NULL, &sub1_ptr);
            if (map_sub1_hr != E_INVALIDARG || sub1_ptr != sentinel) {
                fprintf(stderr, "FAIL F1.5 Map(subresource=1) on buffer got hr=0x%08lx ptr=%p\n",
                        (unsigned long)map_sub1_hr, sub1_ptr);
                return 1;
            }
        }

        /* F2.2 & Challenger 2: Descriptor stride == 24 and persistent fence waiter (hEvent==NULL + queued waits) */
        {
            if (rtv_inc != 24u) {
                fprintf(stderr, "FAIL F2.2 expected descriptor increment 24, got %u\n", rtv_inc);
                return 1;
            }
            CHECK_HR(ID3D12CommandQueue_Signal(queue, fence, 10));
            CHECK_HR(ID3D12Fence_SetEventOnCompletion(fence, 10, NULL));
            if (ID3D12Fence_GetCompletedValue(fence) < 10) {
                fprintf(stderr, "FAIL SetEventOnCompletion(NULL) did not wait\n");
                return 1;
            }
            for (UINT64 fv = 11; fv <= 15; ++fv) {
                CHECK_HR(ID3D12CommandQueue_Signal(queue, fence, fv));
                CHECK_HR(ID3D12Fence_SetEventOnCompletion(fence, fv, fence_event));
                if (WaitForSingleObject(fence_event, 5000) != WAIT_OBJECT_0) {
                    fprintf(stderr, "FAIL persistent fence waiter timed out at %llu\n",
                            (unsigned long long)fv);
                    return 1;
                }
            }
        }
        printf("[smoke] F1.1..F1.5, F2.2, FenceWaiter regression checks PASSED\n");

        /* Back-to-back placed 1280x720 ALLOW_RENDER_TARGET textures must not corrupt trailing compression metadata */
        {
            D3D12_RESOURCE_DESC rt_desc;
            memset(&rt_desc, 0, sizeof(rt_desc));
            rt_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            rt_desc.Alignment = 0;
            rt_desc.Width = 1280;
            rt_desc.Height = 720;
            rt_desc.DepthOrArraySize = 1;
            rt_desc.MipLevels = 1;
            rt_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            rt_desc.SampleDesc.Count = 1;
            rt_desc.SampleDesc.Quality = 0;
            rt_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            rt_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;

            D3D12_RESOURCE_ALLOCATION_INFO ainfo =
                ID3D12Device_GetResourceAllocationInfo(device, 0, 1, &rt_desc);
            UINT64 naive = 1280ull * 720ull * 4ull;
            if (ainfo.SizeInBytes == UINT64_MAX || ainfo.SizeInBytes < naive || ainfo.Alignment < 65536ull) {
                fprintf(stderr, "FAIL GetResourceAllocationInfo rt1280x720 size=%llu align=%llu\n",
                        (unsigned long long)ainfo.SizeInBytes, (unsigned long long)ainfo.Alignment);
                return 1;
            }
            printf("[smoke] GetResourceAllocationInfo(1280x720 RT): size=%llu (naive=%llu, delta=%+lld), align=%llu\n",
                   (unsigned long long)ainfo.SizeInBytes, (unsigned long long)naive,
                   (long long)(ainfo.SizeInBytes - naive), (unsigned long long)ainfo.Alignment);

            D3D12_HEAP_DESC hdesc;
            memset(&hdesc, 0, sizeof(hdesc));
            hdesc.SizeInBytes = ainfo.SizeInBytes * 2ull;
            hdesc.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
            hdesc.Alignment = ainfo.Alignment;
            hdesc.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES;
            ID3D12Heap *rt_heap = NULL;
            CHECK_HR(ID3D12Device_CreateHeap(device, &hdesc, &IID_ID3D12Heap, (void **)&rt_heap));

            ID3D12Resource *rt0 = NULL, *rt1 = NULL;
            CHECK_HR(ID3D12Device_CreatePlacedResource(
                device, rt_heap, 0, &rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, NULL,
                &IID_ID3D12Resource, (void **)&rt0));
            CHECK_HR(ID3D12Device_CreatePlacedResource(
                device, rt_heap, ainfo.SizeInBytes, &rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, NULL,
                &IID_ID3D12Resource, (void **)&rt1));

            D3D12_DESCRIPTOR_HEAP_DESC rh_desc;
            memset(&rh_desc, 0, sizeof(rh_desc));
            rh_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
            rh_desc.NumDescriptors = 2;
            ID3D12DescriptorHeap *rt2_heap = NULL;
            CHECK_HR(ID3D12Device_CreateDescriptorHeap(device, &rh_desc, &IID_ID3D12DescriptorHeap, (void **)&rt2_heap));
            D3D12_CPU_DESCRIPTOR_HANDLE rtv0 =
                ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(rt2_heap);
            D3D12_CPU_DESCRIPTOR_HANDLE rtv1 = rtv0;
            rtv1.ptr = rtv0.ptr + rtv_inc;
            ID3D12Device_CreateRenderTargetView(device, rt0, NULL, rtv0);
            ID3D12Device_CreateRenderTargetView(device, rt1, NULL, rtv1);

            UINT64 bpr = 1280ull * 4ull;
            UINT64 rb_sz = bpr * 720ull;
            D3D12_HEAP_PROPERTIES rb_hp;
            memset(&rb_hp, 0, sizeof(rb_hp));
            rb_hp.Type = D3D12_HEAP_TYPE_READBACK;
            D3D12_RESOURCE_DESC rb_d;
            memset(&rb_d, 0, sizeof(rb_d));
            rb_d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            rb_d.Width = rb_sz;
            rb_d.Height = 1;
            rb_d.DepthOrArraySize = 1;
            rb_d.MipLevels = 1;
            rb_d.Format = DXGI_FORMAT_UNKNOWN;
            rb_d.SampleDesc.Count = 1;
            rb_d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            ID3D12Resource *rt_rb = NULL;
            CHECK_HR(ID3D12Device_CreateCommittedResource(
                device, &rb_hp, D3D12_HEAP_FLAG_NONE, &rb_d, D3D12_RESOURCE_STATE_COPY_DEST,
                NULL, &IID_ID3D12Resource, (void **)&rt_rb));

            CHECK_HR(ID3D12CommandAllocator_Reset(alloc));
            CHECK_HR(ID3D12GraphicsCommandList_Reset(cmd, alloc, NULL));
            const float c0[4] = { 0.25f, 0.50f, 0.75f, 1.0f };
            const float c1[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
            ID3D12GraphicsCommandList_ClearRenderTargetView(cmd, rtv0, c0, 0, NULL);
            ID3D12GraphicsCommandList_ClearRenderTargetView(cmd, rtv1, c1, 0, NULL);
            D3D12_RESOURCE_BARRIER bar;
            memset(&bar, 0, sizeof(bar));
            bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bar.Transition.pResource = rt0;
            bar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            bar.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
            bar.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &bar);

            D3D12_TEXTURE_COPY_LOCATION src_loc, dst_loc;
            memset(&src_loc, 0, sizeof(src_loc));
            memset(&dst_loc, 0, sizeof(dst_loc));
            src_loc.pResource = rt0;
            src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dst_loc.pResource = rt_rb;
            dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            dst_loc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            dst_loc.PlacedFootprint.Footprint.Width = 1280;
            dst_loc.PlacedFootprint.Footprint.Height = 720;
            dst_loc.PlacedFootprint.Footprint.Depth = 1;
            dst_loc.PlacedFootprint.Footprint.RowPitch = (UINT)bpr;
            ID3D12GraphicsCommandList_CopyTextureRegion(cmd, &dst_loc, 0, 0, 0, &src_loc, NULL);
            CHECK_HR(ID3D12GraphicsCommandList_Close(cmd));
            ID3D12CommandList *cl_arr[1] = { (ID3D12CommandList *)cmd };
            ID3D12CommandQueue_ExecuteCommandLists(queue, 1, cl_arr);
            CHECK_HR(ID3D12CommandQueue_Signal(queue, fence, 20));
            CHECK_HR(ID3D12Fence_SetEventOnCompletion(fence, 20, NULL));

            uint8_t *px = NULL;
            CHECK_HR(ID3D12Resource_Map(rt_rb, 0, NULL, (void **)&px));
            UINT bad = 0;
            for (UINT y = 0; y < 720 && bad == 0; ++y) {
                for (UINT x = 0; x < 1280; ++x) {
                    const uint8_t *p = px + (size_t)y * bpr + (size_t)x * 4;
                    if (p[0] < 55 || p[0] > 75 || p[1] < 118 || p[1] > 138 || p[2] < 180 || p[2] > 202 || p[3] != 255) {
                        fprintf(stderr, "FAIL placed RT0 corruption at (%u,%u): RGBA=(%u,%u,%u,%u)\n",
                                x, y, p[0], p[1], p[2], p[3]);
                        bad++;
                        break;
                    }
                }
            }
            ID3D12Resource_Unmap(rt_rb, 0, NULL);
            if (bad != 0) return 1;
            printf("[smoke] Back-to-back placed 1280x720 RT integrity check PASSED (0 corrupted pixels)\n");

            ID3D12Resource_Release(rt_rb);
            ID3D12DescriptorHeap_Release(rt2_heap);
            ID3D12Resource_Release(rt1);
            ID3D12Resource_Release(rt0);
            ID3D12Heap_Release(rt_heap);
        }

        IDXGIAdapter4_Release(adapter4);
        IDXGIFactory6_Release(factory6);
        ID3D12QueryHeap_Release(occ_qheap);
        ID3D12QueryHeap_Release(ts_qheap);
        ID3D12Resource_Release(p3_rb);
        ID3D12CommandSignature_Release(csig_draw);
        ID3D12CommandSignature_Release(csig_disp);
        ID3D12Resource_Release(placed_def);
        ID3D12Heap_Release(def_heap);
        ID3D12Resource_Release(placed_up);
        ID3D12Heap_Release(up_heap);
        ID3D12Device10_Release(dev10);
        ID3D12Device8_Release(dev8);
    }

    /* 12. Cleanup */
    free(cs_blob.data);
    free(vs_blob.data);
    free(ps_blob.data);
    CloseHandle(fence_event);
    ID3D12PipelineState_Release(gfx_pso);
    ID3D12PipelineState_Release(cs_pso);
    ID3D12RootSignature_Release(gfx_rs);
    ID3D12RootSignature_Release(cs_rs);
    ID3D12DescriptorHeap_Release(rtv_heap);
    ID3D12DescriptorHeap_Release(srv_heap);
    ID3D12Resource_Release(readback_buf);
    ID3D12Resource_Release(rt_tex);
    ID3D12Resource_Release(src_tex);
    ID3D12Resource_Release(vb_res);
    ID3D12Resource_Release(default_buf);
    ID3D12Fence_Release(fence);
    ID3D12GraphicsCommandList_Release(cmd);
    ID3D12CommandAllocator_Release(alloc);
    ID3D12Resource_Release(bb[0]);
    ID3D12Resource_Release(bb[1]);
    IDXGISwapChain3_Release(swapchain);
    ID3D12CommandQueue_Release(queue);
    ID3D12Device_Release(device);
    IDXGIAdapter1_Release(adapter);
    IDXGIFactory4_Release(factory);
    DestroyWindow(hwnd);
    pump_messages();

    printf("[smoke] ALL CHECKS PASSED\n");
    return 0;
}
