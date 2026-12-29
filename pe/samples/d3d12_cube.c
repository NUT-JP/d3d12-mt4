#define CINTERFACE
#define COBJMACROS
#define WIDL_C_INLINE_WRAPPERS

#include <windows.h>
#include <initguid.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_HR(expr) do { \
    HRESULT _hr = (expr); \
    if (FAILED(_hr)) { \
        fprintf(stderr, "FAIL %s:%d: %s -> 0x%08lx\n", __FILE__, __LINE__, #expr, (unsigned long)_hr); \
        return 1; \
    } \
} while (0)

typedef enum {
    SIG_COMP_UINT = 1,
    SIG_COMP_SINT = 2,
    SIG_COMP_FLOAT = 3,
} SigCompType;

typedef struct {
    uint8_t *data;
    size_t len;
} DxbcBlob;

typedef struct {
    const char *name;
    uint32_t sem_idx;
    uint32_t sys_val;
    SigCompType comp_type;
    uint32_t reg;
    uint8_t mask;
    uint8_t rw_mask;
} SigDesc;

static uint32_t f32_bits(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static uint32_t sm5_op(uint32_t raw, uint32_t len) {
    return (len << 24) | raw;
}

static uint32_t sm5_op0(uint32_t kind, uint32_t num_comps, uint32_t sel_mode, uint32_t sel) {
    return (num_comps & 3u) | ((sel_mode & 3u) << 2) | ((sel & 0xFFu) << 4) | ((kind & 0xFFu) << 12);
}

static void push_u32(uint32_t *buf, size_t *n, uint32_t v) {
    buf[(*n)++] = v;
}

static void push_op1d(uint32_t *buf, size_t *n, uint32_t kind, uint32_t idx, uint32_t sel_mode, uint32_t sel) {
    uint32_t tok = 2u | ((sel_mode & 3u) << 2) | ((sel & 0xFFu) << 4) | ((kind & 0xFFu) << 12) | (1u << 20);
    push_u32(buf, n, tok);
    push_u32(buf, n, idx);
}

static void push_op2d(uint32_t *buf, size_t *n, uint32_t kind, uint32_t i0, uint32_t i1, uint32_t sel_mode, uint32_t sel) {
    uint32_t tok = 2u | ((sel_mode & 3u) << 2) | ((sel & 0xFFu) << 4) | ((kind & 0xFFu) << 12) | (2u << 20);
    push_u32(buf, n, tok);
    push_u32(buf, n, i0);
    push_u32(buf, n, i1);
}

enum {
    SM5_OP_TYPE_IMMEDIATE32 = 4u,
    SM5_NUM_COMP_SCALAR = 1u,
    SM5_NUM_COMP_4 = 2u,
};

static void push_imm1f(uint32_t *buf, size_t *n, float f) {
    push_u32(buf, n, sm5_op0(SM5_OP_TYPE_IMMEDIATE32, SM5_NUM_COMP_SCALAR, 0u, 0u));
    push_u32(buf, n, f32_bits(f));
}

static void push_imm4f(uint32_t *buf, size_t *n, float x, float y, float z, float w) {
    push_u32(buf, n, sm5_op0(SM5_OP_TYPE_IMMEDIATE32, SM5_NUM_COMP_4, 0u, 0u));
    push_u32(buf, n, f32_bits(x));
    push_u32(buf, n, f32_bits(y));
    push_u32(buf, n, f32_bits(z));
    push_u32(buf, n, f32_bits(w));
}

static uint8_t *build_sig_chunk(const SigDesc *elems, size_t count, size_t *out_len) {
    size_t cap = 8 + count * 24 + count * 32;
    uint8_t *c = (uint8_t *)calloc(1, cap);
    uint32_t cnt = (uint32_t)count;
    uint32_t hdr = 8u;
    memcpy(c + 0, &cnt, 4);
    memcpy(c + 4, &hdr, 4);
    size_t str_pos = 8 + count * 24;
    for (size_t i = 0; i < count; ++i) {
        uint32_t name_off = (uint32_t)str_pos;
        size_t slen = strlen(elems[i].name) + 1;
        memcpy(c + str_pos, elems[i].name, slen);
        str_pos += slen;
        size_t base = 8 + i * 24;
        memcpy(c + base + 0, &name_off, 4);
        memcpy(c + base + 4, &elems[i].sem_idx, 4);
        memcpy(c + base + 8, &elems[i].sys_val, 4);
        memcpy(c + base + 12, &elems[i].comp_type, 4);
        memcpy(c + base + 16, &elems[i].reg, 4);
        uint32_t mw = (uint32_t)elems[i].mask | ((uint32_t)elems[i].rw_mask << 8);
        memcpy(c + base + 20, &mw, 4);
    }
    str_pos = (str_pos + 3u) & ~3u;
    *out_len = str_pos;
    return c;
}

static DxbcBlob wrap_dxbc(
    const uint8_t *isgn, size_t isgn_len,
    const uint8_t *osgn, size_t osgn_len,
    const uint32_t *shex_words, size_t shex_count)
{
    size_t shex_len = shex_count * 4;
    uint32_t header_sz = 32u + 3u * 4u;
    uint32_t off_isgn = header_sz;
    uint32_t off_osgn = off_isgn + 8u + (uint32_t)isgn_len;
    uint32_t off_shex = off_osgn + 8u + (uint32_t)osgn_len;
    uint32_t total = off_shex + 8u + (uint32_t)shex_len;

    uint8_t *buf = (uint8_t *)calloc(1, total);
    memcpy(buf + 0, "DXBC", 4);
    uint32_t one = 1u, cnt = 3u;
    memcpy(buf + 20, &one, 4);
    memcpy(buf + 24, &total, 4);
    memcpy(buf + 28, &cnt, 4);
    memcpy(buf + 32, &off_isgn, 4);
    memcpy(buf + 36, &off_osgn, 4);
    memcpy(buf + 40, &off_shex, 4);

    uint32_t sz_i = (uint32_t)isgn_len;
    memcpy(buf + off_isgn, "ISGN", 4);
    memcpy(buf + off_isgn + 4, &sz_i, 4);
    memcpy(buf + off_isgn + 8, isgn, isgn_len);

    uint32_t sz_o = (uint32_t)osgn_len;
    memcpy(buf + off_osgn, "OSGN", 4);
    memcpy(buf + off_osgn + 4, &sz_o, 4);
    memcpy(buf + off_osgn + 8, osgn, osgn_len);

    uint32_t sz_s = (uint32_t)shex_len;
    memcpy(buf + off_shex, "SHEX", 4);
    memcpy(buf + off_shex + 4, &sz_s, 4);
    memcpy(buf + off_shex + 8, shex_words, shex_len);

    DxbcBlob out = { buf, total };
    return out;
}

/*
 * Vertex shader (vs_5_0):
 *   cb0[0..3] = 4x4 MVP rows
 *   cb0[4..6] = 3x3 world normal rotation rows
 *   cb0[7]    = light direction (xyz) + ambient (w)
 *   v0 = POSITION (float4, w=1), v1 = NORMAL (float4), v2 = COLOR (float4)
 *   o0 = SV_Position, o1 = world normal (TEXCOORD0), o2 = color (COLOR0)
 */
static DxbcBlob make_cube_vs_dxbc(void) {
    static const SigDesc isgn_elems[] = {
        { "POSITION", 0, 0, 3, 0, 0xF, 0xF },
        { "NORMAL",   0, 0, 3, 1, 0xF, 0xF },
        { "COLOR",    0, 0, 3, 2, 0xF, 0xF },
    };
    static const SigDesc osgn_elems[] = {
        { "SV_Position", 0, 1, 3, 0, 0xF, 0x0 },
        { "TEXCOORD",    0, 0, 3, 1, 0xF, 0x0 },
        { "COLOR",       0, 0, 3, 2, 0xF, 0x0 },
    };
    size_t isgn_len = 0, osgn_len = 0;
    uint8_t *isgn = build_sig_chunk(isgn_elems, 3, &isgn_len);
    uint8_t *osgn = build_sig_chunk(osgn_elems, 3, &osgn_len);

    uint32_t w[256];
    size_t n = 0;
    push_u32(w, &n, 0x00010050u); /* vs_5_0 */
    push_u32(w, &n, 0u);          /* patched length */

    /* dcl_constantbuffer cb0[8], immediateIndexed */
    push_u32(w, &n, sm5_op(89u, 4u));
    push_op2d(w, &n, 8u, 0u, 8u, 1u, 0xE4u);

    /* dp4 o0.{x,y,z,w}, v0.xyzw, cb0[0..3].xyzw (opcode 17 = dp4) */
    const uint32_t masks[4] = { 0x1u, 0x2u, 0x4u, 0x8u };
    for (uint32_t row = 0; row < 4; ++row) {
        push_u32(w, &n, sm5_op(17u, 8u));
        push_op1d(w, &n, 2u, 0u, 0u, masks[row]);
        push_op1d(w, &n, 1u, 0u, 1u, 0xE4u);
        push_op2d(w, &n, 8u, 0u, row, 1u, 0xE4u);
    }

    /* dp3 o1.{x,y,z}, v1.xyzx, cb0[4..6].xyzx (opcode 16 = dp3) */
    for (uint32_t row = 0; row < 3; ++row) {
        push_u32(w, &n, sm5_op(16u, 8u));
        push_op1d(w, &n, 2u, 1u, 0u, masks[row]);
        push_op1d(w, &n, 1u, 1u, 1u, 0xE4u);
        push_op2d(w, &n, 8u, 0u, 4u + row, 1u, 0xE4u);
    }
    /* mov o1.w, l(1.0) (opcode 54 = mov) */
    push_u32(w, &n, sm5_op(54u, 5u));
    push_op1d(w, &n, 2u, 1u, 0u, 0x8u);
    push_imm1f(w, &n, 1.0f);

    /* mov o2.xyzw, v2.xyzw */
    push_u32(w, &n, sm5_op(54u, 5u));
    push_op1d(w, &n, 2u, 2u, 0u, 0xFu);
    push_op1d(w, &n, 1u, 2u, 1u, 0xE4u);

    /* ret (opcode 62) */
    push_u32(w, &n, sm5_op(62u, 1u));
    w[1] = (uint32_t)n;

    DxbcBlob out = wrap_dxbc(isgn, isgn_len, osgn, osgn_len, w, n);
    free(isgn);
    free(osgn);
    return out;
}

static DxbcBlob make_cube_ps_dxbc(void) {
    static const SigDesc isgn_elems[] = {
        { "SV_Position", 0, 1, 3, 0, 0xF, 0x0 },
        { "TEXCOORD",    0, 0, 3, 1, 0xF, 0x7 },
        { "COLOR",       0, 0, 3, 2, 0xF, 0xF },
    };
    static const SigDesc osgn_elems[] = {
        { "SV_Target",   0, 0, 3, 0, 0xF, 0x0 },
    };
    size_t isgn_len = 0, osgn_len = 0;
    uint8_t *isgn = build_sig_chunk(isgn_elems, 3, &isgn_len);
    uint8_t *osgn = build_sig_chunk(osgn_elems, 1, &osgn_len);

    uint32_t w[256];
    size_t n = 0;
    push_u32(w, &n, 0x00000050u); /* ps_5_0 */
    push_u32(w, &n, 0u);

    /* dcl_constantbuffer cb0[8], immediateIndexed */
    push_u32(w, &n, sm5_op(89u, 4u));
    push_op2d(w, &n, 8u, 0u, 8u, 1u, 0xE4u);
    /* dcl_temps 2 (opcode 104) */
    push_u32(w, &n, sm5_op(104u, 2u));
    push_u32(w, &n, 2u);

    /* dp3 r0.w, v1.xyzx, v1.xyzx */
    push_u32(w, &n, sm5_op(16u, 7u));
    push_op1d(w, &n, 0u, 0u, 0u, 0x8u);
    push_op1d(w, &n, 1u, 1u, 1u, 0xE4u);
    push_op1d(w, &n, 1u, 1u, 1u, 0xE4u);

    /* rsq r0.w, r0.w (opcode 68) */
    push_u32(w, &n, sm5_op(68u, 5u));
    push_op1d(w, &n, 0u, 0u, 0u, 0x8u);
    push_op1d(w, &n, 0u, 0u, 2u, 3u);

    /* mul r0.xyz, v1.xyzx, r0.wwww (opcode 56) */
    push_u32(w, &n, sm5_op(56u, 7u));
    push_op1d(w, &n, 0u, 0u, 0u, 0x7u);
    push_op1d(w, &n, 1u, 1u, 1u, 0xE4u);
    push_op1d(w, &n, 0u, 0u, 1u, 0xFFu);

    /* dp3 r1.x, r0.xyzx, cb0[7].xyzx */
    push_u32(w, &n, sm5_op(16u, 8u));
    push_op1d(w, &n, 0u, 1u, 0u, 0x1u);
    push_op1d(w, &n, 0u, 0u, 1u, 0xE4u);
    push_op2d(w, &n, 8u, 0u, 7u, 1u, 0xE4u);

    /* max r1.x, r1.x, l(0.0) (opcode 52) */
    push_u32(w, &n, sm5_op(52u, 7u));
    push_op1d(w, &n, 0u, 1u, 0u, 0x1u);
    push_op1d(w, &n, 0u, 1u, 2u, 0u);
    push_imm1f(w, &n, 0.0f);

    /* mad r1.y, r0.y, l(0.14), cb0[7].w  (hemisphere ambient, opcode 50) */
    push_u32(w, &n, sm5_op(50u, 10u));
    push_op1d(w, &n, 0u, 1u, 0u, 0x2u);
    push_op1d(w, &n, 0u, 0u, 2u, 1u);
    push_imm1f(w, &n, 0.14f);
    push_op2d(w, &n, 8u, 0u, 7u, 2u, 3u);

    /* mad r1.x, r1.x, l(0.82), r1.y (total diffuse + ambient) */
    push_u32(w, &n, sm5_op(50u, 9u));
    push_op1d(w, &n, 0u, 1u, 0u, 0x1u);
    push_op1d(w, &n, 0u, 1u, 2u, 0u);
    push_imm1f(w, &n, 0.82f);
    push_op1d(w, &n, 0u, 1u, 2u, 1u);

    /* mul r1.xyz, v2.xyzx, r1.xxxx */
    push_u32(w, &n, sm5_op(56u, 7u));
    push_op1d(w, &n, 0u, 1u, 0u, 0x7u);
    push_op1d(w, &n, 1u, 2u, 1u, 0xE4u);
    push_op1d(w, &n, 0u, 1u, 1u, 0x00u);

    /* min o0.xyz, r1.xyzx, l(1.0, 1.0, 1.0, 1.0) (opcode 51) */
    push_u32(w, &n, sm5_op(51u, 10u));
    push_op1d(w, &n, 2u, 0u, 0u, 0x7u);
    push_op1d(w, &n, 0u, 1u, 1u, 0xE4u);
    push_imm4f(w, &n, 1.0f, 1.0f, 1.0f, 1.0f);

    /* mov o0.w, l(1.0) */
    push_u32(w, &n, sm5_op(54u, 5u));
    push_op1d(w, &n, 2u, 0u, 0u, 0x8u);
    push_imm1f(w, &n, 1.0f);

    /* ret */
    push_u32(w, &n, sm5_op(62u, 1u));
    w[1] = (uint32_t)n;

    DxbcBlob out = wrap_dxbc(isgn, isgn_len, osgn, osgn_len, w, n);
    free(isgn);
    free(osgn);
    return out;
}

/* ============================================================================
 * 3D math helpers (row-major matrices; shader computes dp4(pos, row_i))
 * ============================================================================ */

typedef struct {
    float m[4][4];
} Mat4;

static Mat4 mat4_mul(Mat4 a, Mat4 b) {
    Mat4 r;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j]
                      + a.m[i][2] * b.m[2][j] + a.m[i][3] * b.m[3][j];
        }
    }
    return r;
}

static Mat4 mat4_identity(void) {
    Mat4 r;
    memset(&r, 0, sizeof(r));
    r.m[0][0] = r.m[1][1] = r.m[2][2] = r.m[3][3] = 1.0f;
    return r;
}

static Mat4 mat4_translate(float x, float y, float z) {
    Mat4 r = mat4_identity();
    r.m[0][3] = x;
    r.m[1][3] = y;
    r.m[2][3] = z;
    return r;
}

static Mat4 mat4_scale(float s) {
    Mat4 r = mat4_identity();
    r.m[0][0] = r.m[1][1] = r.m[2][2] = s;
    return r;
}

static Mat4 mat4_rot_y(float a) {
    Mat4 r = mat4_identity();
    float c = cosf(a), s = sinf(a);
    r.m[0][0] = c;  r.m[0][2] = s;
    r.m[2][0] = -s; r.m[2][2] = c;
    return r;
}

static Mat4 mat4_rot_x(float a) {
    Mat4 r = mat4_identity();
    float c = cosf(a), s = sinf(a);
    r.m[1][1] = c; r.m[1][2] = -s;
    r.m[2][1] = s; r.m[2][2] = c;
    return r;
}

static Mat4 mat4_perspective_lh(float fov_y, float aspect, float zn, float zf) {
    Mat4 r;
    memset(&r, 0, sizeof(r));
    float y_scale = 1.0f / tanf(fov_y * 0.5f);
    float x_scale = y_scale / aspect;
    r.m[0][0] = x_scale;
    r.m[1][1] = y_scale;
    r.m[2][2] = zf / (zf - zn);
    r.m[2][3] = (-zn * zf) / (zf - zn);
    r.m[3][2] = 1.0f;
    return r;
}

typedef struct {
    float pos[4];
    float nrm[4];
    float col[4];
} CubeVertex;

/* 24 vertices (6 faces * 4 corners), outward-facing CW winding for LH D3D12 */
static const CubeVertex g_cube_verts[24] = {
    /* Front (-Z) - Coral */
    {{-1,-1,-1,1}, { 0, 0,-1,0}, {0.95f,0.36f,0.32f,1}},
    {{-1, 1,-1,1}, { 0, 0,-1,0}, {0.95f,0.36f,0.32f,1}},
    {{ 1, 1,-1,1}, { 0, 0,-1,0}, {0.95f,0.36f,0.32f,1}},
    {{ 1,-1,-1,1}, { 0, 0,-1,0}, {0.95f,0.36f,0.32f,1}},
    /* Back (+Z) - Cobalt */
    {{ 1,-1, 1,1}, { 0, 0, 1,0}, {0.24f,0.52f,0.96f,1}},
    {{ 1, 1, 1,1}, { 0, 0, 1,0}, {0.24f,0.52f,0.96f,1}},
    {{-1, 1, 1,1}, { 0, 0, 1,0}, {0.24f,0.52f,0.96f,1}},
    {{-1,-1, 1,1}, { 0, 0, 1,0}, {0.24f,0.52f,0.96f,1}},
    /* Right (+X) - Emerald Teal */
    {{ 1,-1,-1,1}, { 1, 0, 0,0}, {0.16f,0.78f,0.68f,1}},
    {{ 1, 1,-1,1}, { 1, 0, 0,0}, {0.16f,0.78f,0.68f,1}},
    {{ 1, 1, 1,1}, { 1, 0, 0,0}, {0.16f,0.78f,0.68f,1}},
    {{ 1,-1, 1,1}, { 1, 0, 0,0}, {0.16f,0.78f,0.68f,1}},
    /* Left (-X) - Warm Amber */
    {{-1,-1, 1,1}, {-1, 0, 0,0}, {0.96f,0.72f,0.22f,1}},
    {{-1, 1, 1,1}, {-1, 0, 0,0}, {0.96f,0.72f,0.22f,1}},
    {{-1, 1,-1,1}, {-1, 0, 0,0}, {0.96f,0.72f,0.22f,1}},
    {{-1,-1,-1,1}, {-1, 0, 0,0}, {0.96f,0.72f,0.22f,1}},
    /* Top (+Y) - Sky Cyan */
    {{-1, 1,-1,1}, { 0, 1, 0,0}, {0.38f,0.82f,0.98f,1}},
    {{-1, 1, 1,1}, { 0, 1, 0,0}, {0.38f,0.82f,0.98f,1}},
    {{ 1, 1, 1,1}, { 0, 1, 0,0}, {0.38f,0.82f,0.98f,1}},
    {{ 1, 1,-1,1}, { 0, 1, 0,0}, {0.38f,0.82f,0.98f,1}},
    /* Bottom (-Y) - Violet */
    {{-1,-1, 1,1}, { 0,-1, 0,0}, {0.66f,0.42f,0.94f,1}},
    {{-1,-1,-1,1}, { 0,-1, 0,0}, {0.66f,0.42f,0.94f,1}},
    {{ 1,-1,-1,1}, { 0,-1, 0,0}, {0.66f,0.42f,0.94f,1}},
    {{ 1,-1, 1,1}, { 0,-1, 0,0}, {0.66f,0.42f,0.94f,1}},
};

static const uint16_t g_cube_indices[36] = {
     0, 1, 2,  0, 2, 3,
     4, 5, 6,  4, 6, 7,
     8, 9,10,  8,10,11,
    12,13,14, 12,14,15,
    16,17,18, 16,18,19,
    20,21,22, 20,22,23,
};

static LRESULT CALLBACK cube_wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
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

static int create_depth_buffer(
    ID3D12Device *device, UINT w, UINT h, D3D12_CPU_DESCRIPTOR_HANDLE dsv, ID3D12Resource **out_res)
{
    D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT, 0, 0, 1, 1 };
    D3D12_RESOURCE_DESC d;
    memset(&d, 0, sizeof(d));
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = DXGI_FORMAT_D32_FLOAT;
    d.SampleDesc.Count = 1;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    D3D12_CLEAR_VALUE cv;
    memset(&cv, 0, sizeof(cv));
    cv.Format = DXGI_FORMAT_D32_FLOAT;
    cv.DepthStencil.Depth = 1.0f;
    CHECK_HR(ID3D12Device_CreateCommittedResource(
        device, &hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_DEPTH_WRITE,
        &cv, &IID_ID3D12Resource, (void **)out_res));
    D3D12_DEPTH_STENCIL_VIEW_DESC dsvd;
    memset(&dsvd, 0, sizeof(dsvd));
    dsvd.Format = DXGI_FORMAT_D32_FLOAT;
    dsvd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    ID3D12Device_CreateDepthStencilView(device, *out_res, &dsvd, dsv);
    return 0;
}

typedef struct {
    float mvp[4][4];
    float normal_rot[3][4];
    float light_dir[3];
    float ambient;
} CubeConstants;

static void fill_constants(CubeConstants *out, Mat4 mvp, Mat4 rot) {
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out->mvp[r][c] = mvp.m[r][c];
        }
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            out->normal_rot[r][c] = rot.m[r][c];
        }
    }
    float lx = 0.52f, ly = 0.70f, lz = -0.49f;
    float inv = 1.0f / sqrtf(lx * lx + ly * ly + lz * lz);
    out->light_dir[0] = lx * inv;
    out->light_dir[1] = ly * inv;
    out->light_dir[2] = lz * inv;
    out->ambient = 0.34f;
}

int main(void) {
    UINT width = 640, height = 480;
    const char *ppm_path = getenv("MT4_CUBE_PPM");

    WNDCLASSEXW wc;
    memset(&wc, 0, sizeof(wc));
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = cube_wndproc;
    wc.hInstance = GetModuleHandleW(NULL);
    wc.lpszClassName = L"D3D12Mt4CubeWnd";
    if (!RegisterClassExW(&wc)) {
        fprintf(stderr, "RegisterClassExW failed: %lu\n", GetLastError());
        return 1;
    }

    HWND hwnd = CreateWindowExW(
        0, wc.lpszClassName, L"d3d12-mt4 - Direct3D 12 3D Cube on Metal 4",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        80, 80, (int)width, (int)height,
        NULL, NULL, wc.hInstance, NULL);
    if (!hwnd) {
        fprintf(stderr, "CreateWindowExW failed: %lu\n", GetLastError());
        return 1;
    }
    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);
    pump_messages();

    IDXGIFactory4 *factory = NULL;
    CHECK_HR(CreateDXGIFactory2(0, &IID_IDXGIFactory4, (void **)&factory));
    IDXGIAdapter1 *adapter = NULL;
    CHECK_HR(IDXGIFactory4_EnumAdapters1(factory, 0, &adapter));
    DXGI_ADAPTER_DESC1 adesc;
    CHECK_HR(IDXGIAdapter1_GetDesc1(adapter, &adesc));
    printf("[cube] Adapter: %ls\n", adesc.Description);

    ID3D12Device *device = NULL;
    CHECK_HR(D3D12CreateDevice((IUnknown *)adapter, D3D_FEATURE_LEVEL_11_0, &IID_ID3D12Device, (void **)&device));

    D3D12_COMMAND_QUEUE_DESC qdesc = { D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
    ID3D12CommandQueue *queue = NULL;
    CHECK_HR(ID3D12Device_CreateCommandQueue(device, &qdesc, &IID_ID3D12CommandQueue, (void **)&queue));

    DXGI_SWAP_CHAIN_DESC1 scdesc;
    memset(&scdesc, 0, sizeof(scdesc));
    scdesc.Width = width;
    scdesc.Height = height;
    scdesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    scdesc.SampleDesc.Count = 1;
    scdesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scdesc.BufferCount = 2;
    scdesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;

    IDXGISwapChain1 *sc1 = NULL;
    CHECK_HR(IDXGIFactory4_CreateSwapChainForHwnd(factory, (IUnknown *)queue, hwnd, &scdesc, NULL, NULL, &sc1));
    IDXGISwapChain3 *swapchain = NULL;
    CHECK_HR(IDXGISwapChain1_QueryInterface(sc1, &IID_IDXGISwapChain3, (void **)&swapchain));
    IDXGISwapChain1_Release(sc1);

    /* RTV & DSV heaps */
    D3D12_DESCRIPTOR_HEAP_DESC rtv_hd = { D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 };
    ID3D12DescriptorHeap *rtv_heap = NULL;
    CHECK_HR(ID3D12Device_CreateDescriptorHeap(device, &rtv_hd, &IID_ID3D12DescriptorHeap, (void **)&rtv_heap));
    UINT rtv_inc = ID3D12Device_GetDescriptorHandleIncrementSize(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_base = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(rtv_heap);

    D3D12_DESCRIPTOR_HEAP_DESC dsv_hd = { D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 };
    ID3D12DescriptorHeap *dsv_heap = NULL;
    CHECK_HR(ID3D12Device_CreateDescriptorHeap(device, &dsv_hd, &IID_ID3D12DescriptorHeap, (void **)&dsv_heap));
    D3D12_CPU_DESCRIPTOR_HANDLE dsv_handle = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(dsv_heap);

    ID3D12Resource *bb[2] = { NULL, NULL };
    for (UINT i = 0; i < 2; ++i) {
        CHECK_HR(IDXGISwapChain3_GetBuffer(swapchain, i, &IID_ID3D12Resource, (void **)&bb[i]));
        D3D12_CPU_DESCRIPTOR_HANDLE h = { rtv_base.ptr + (SIZE_T)i * rtv_inc };
        ID3D12Device_CreateRenderTargetView(device, bb[i], NULL, h);
    }

    ID3D12Resource *depth_tex = NULL;
    if (create_depth_buffer(device, width, height, dsv_handle, &depth_tex) != 0) return 1;

    /* Root signature: 32 root 32-bit constants at b0 */
    D3D12_ROOT_PARAMETER rp;
    memset(&rp, 0, sizeof(rp));
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp.Constants.ShaderRegister = 0;
    rp.Constants.RegisterSpace = 0;
    rp.Constants.Num32BitValues = 32;
    rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rs_desc;
    memset(&rs_desc, 0, sizeof(rs_desc));
    rs_desc.NumParameters = 1;
    rs_desc.pParameters = &rp;
    rs_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;

    ID3DBlob *rs_blob = NULL, *rs_err = NULL;
    CHECK_HR(D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &rs_blob, &rs_err));
    ID3D12RootSignature *root_sig = NULL;
    CHECK_HR(ID3D12Device_CreateRootSignature(
        device, 0, ID3D10Blob_GetBufferPointer(rs_blob), ID3D10Blob_GetBufferSize(rs_blob),
        &IID_ID3D12RootSignature, (void **)&root_sig));
    ID3D10Blob_Release(rs_blob);

    /* Graphics PSO with pure SM5.0 DXBC shaders + depth test + back-face culling */
    DxbcBlob vs = make_cube_vs_dxbc();
    DxbcBlob ps = make_cube_ps_dxbc();
    static const D3D12_INPUT_ELEMENT_DESC input_elems[3] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "NORMAL",   0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 32, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
    };

    D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_desc;
    memset(&pso_desc, 0, sizeof(pso_desc));
    pso_desc.pRootSignature = root_sig;
    pso_desc.VS.pShaderBytecode = vs.data;
    pso_desc.VS.BytecodeLength = vs.len;
    pso_desc.PS.pShaderBytecode = ps.data;
    pso_desc.PS.BytecodeLength = ps.len;
    pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pso_desc.SampleMask = UINT_MAX;
    pso_desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pso_desc.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
    pso_desc.RasterizerState.DepthClipEnable = TRUE;
    pso_desc.DepthStencilState.DepthEnable = TRUE;
    pso_desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    pso_desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
    pso_desc.InputLayout.pInputElementDescs = input_elems;
    pso_desc.InputLayout.NumElements = 3;
    pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pso_desc.NumRenderTargets = 1;
    pso_desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    pso_desc.DSVFormat = DXGI_FORMAT_D32_FLOAT;
    pso_desc.SampleDesc.Count = 1;

    ID3D12PipelineState *pso = NULL;
    CHECK_HR(ID3D12Device_CreateGraphicsPipelineState(device, &pso_desc, &IID_ID3D12PipelineState, (void **)&pso));
    free(vs.data);
    free(ps.data);

    /* Upload VB + IB */
    D3D12_HEAP_PROPERTIES hp_upload = { D3D12_HEAP_TYPE_UPLOAD, 0, 0, 1, 1 };
    D3D12_HEAP_PROPERTIES hp_read = { D3D12_HEAP_TYPE_READBACK, 0, 0, 1, 1 };
    D3D12_RESOURCE_DESC bd;
    memset(&bd, 0, sizeof(bd));
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Height = 1;
    bd.DepthOrArraySize = 1;
    bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    bd.Width = sizeof(g_cube_verts);
    ID3D12Resource *vb = NULL;
    CHECK_HR(ID3D12Device_CreateCommittedResource(
        device, &hp_upload, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ,
        NULL, &IID_ID3D12Resource, (void **)&vb));
    void *mapped = NULL;
    CHECK_HR(ID3D12Resource_Map(vb, 0, NULL, &mapped));
    memcpy(mapped, g_cube_verts, sizeof(g_cube_verts));
    ID3D12Resource_Unmap(vb, 0, NULL);

    bd.Width = sizeof(g_cube_indices);
    ID3D12Resource *ib = NULL;
    CHECK_HR(ID3D12Device_CreateCommittedResource(
        device, &hp_upload, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ,
        NULL, &IID_ID3D12Resource, (void **)&ib));
    CHECK_HR(ID3D12Resource_Map(ib, 0, NULL, &mapped));
    memcpy(mapped, g_cube_indices, sizeof(g_cube_indices));
    ID3D12Resource_Unmap(ib, 0, NULL);

    UINT row_pitch = ((width * 4u) + 255u) & ~255u;
    bd.Width = (UINT64)row_pitch * (UINT64)height;
    ID3D12Resource *readback = NULL;
    CHECK_HR(ID3D12Device_CreateCommittedResource(
        device, &hp_read, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
        NULL, &IID_ID3D12Resource, (void **)&readback));

    ID3D12CommandAllocator *alloc = NULL;
    CHECK_HR(ID3D12Device_CreateCommandAllocator(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &IID_ID3D12CommandAllocator, (void **)&alloc));
    ID3D12GraphicsCommandList *cmd = NULL;
    CHECK_HR(ID3D12Device_CreateCommandList(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, pso, &IID_ID3D12GraphicsCommandList, (void **)&cmd));
    CHECK_HR(ID3D12GraphicsCommandList_Close(cmd));

    ID3D12Fence *fence = NULL;
    CHECK_HR(ID3D12Device_CreateFence(device, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&fence));
    HANDLE ev = CreateEventW(NULL, FALSE, FALSE, NULL);
    UINT64 fence_val = 0;

    D3D12_VERTEX_BUFFER_VIEW vbv = { ID3D12Resource_GetGPUVirtualAddress(vb), sizeof(g_cube_verts), sizeof(CubeVertex) };
    D3D12_INDEX_BUFFER_VIEW ibv = { ID3D12Resource_GetGPUVirtualAddress(ib), sizeof(g_cube_indices), DXGI_FORMAT_R16_UINT };

    LARGE_INTEGER qpf, t_start, t_end;
    QueryPerformanceFrequency(&qpf);
    QueryPerformanceCounter(&t_start);

    const UINT num_frames = 60;
    const UINT capture_frame = 24;
    int captured_non_bg = 0;
    double frame_ms_sum = 0.0, frame_ms_max = 0.0;

    for (UINT frame = 0; frame < num_frames; ++frame) {
        LARGE_INTEGER f0, f1;
        QueryPerformanceCounter(&f0);
        pump_messages();

        CHECK_HR(ID3D12CommandAllocator_Reset(alloc));
        CHECK_HR(ID3D12GraphicsCommandList_Reset(cmd, alloc, pso));

        UINT bb_idx = IDXGISwapChain3_GetCurrentBackBufferIndex(swapchain);
        D3D12_CPU_DESCRIPTOR_HANDLE rtv = { rtv_base.ptr + (SIZE_T)bb_idx * rtv_inc };

        D3D12_RESOURCE_BARRIER b_in;
        memset(&b_in, 0, sizeof(b_in));
        b_in.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b_in.Transition.pResource = bb[bb_idx];
        b_in.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b_in.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
        b_in.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
        ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b_in);

        const float clear_col[4] = { 0.07f, 0.09f, 0.14f, 1.0f };
        ID3D12GraphicsCommandList_ClearRenderTargetView(cmd, rtv, clear_col, 0, NULL);
        ID3D12GraphicsCommandList_ClearDepthStencilView(cmd, dsv_handle, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, NULL);
        ID3D12GraphicsCommandList_OMSetRenderTargets(cmd, 1, &rtv, FALSE, &dsv_handle);

        D3D12_VIEWPORT vp = { 0.0f, 0.0f, (float)width, (float)height, 0.0f, 1.0f };
        D3D12_RECT sc = { 0, 0, (LONG)width, (LONG)height };
        ID3D12GraphicsCommandList_RSSetViewports(cmd, 1, &vp);
        ID3D12GraphicsCommandList_RSSetScissorRects(cmd, 1, &sc);
        ID3D12GraphicsCommandList_SetGraphicsRootSignature(cmd, root_sig);
        ID3D12GraphicsCommandList_IASetPrimitiveTopology(cmd, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ID3D12GraphicsCommandList_IASetVertexBuffers(cmd, 0, 1, &vbv);
        ID3D12GraphicsCommandList_IASetIndexBuffer(cmd, &ibv);

        float df = (float)((int)frame - (int)capture_frame);
        float t = -0.58f + df * 0.045f;
        Mat4 proj = mat4_perspective_lh(0.785398f, (float)width / (float)height, 0.1f, 100.0f);
        Mat4 view = mat4_translate(0.0f, 0.0f, 5.4f);

        Mat4 rot1 = mat4_mul(mat4_rot_x(-0.42f + sinf(t * 0.6f) * 0.12f), mat4_rot_y(t));
        Mat4 mvp1 = mat4_mul(proj, mat4_mul(view, rot1));
        CubeConstants c1;
        fill_constants(&c1, mvp1, rot1);
        ID3D12GraphicsCommandList_SetGraphicsRoot32BitConstants(cmd, 0, sizeof(c1) / 4u, &c1, 0);
        ID3D12GraphicsCommandList_DrawIndexedInstanced(cmd, 36, 1, 0, 0, 0);

        Mat4 rot2 = mat4_mul(mat4_rot_x(-0.35f - t * 0.8f), mat4_rot_y(0.65f - t * 1.1f));
        float orb_a = 0.48f + df * 0.055f;
        Mat4 orbit = mat4_translate(cosf(orb_a) * 1.55f, 0.45f + sinf(orb_a * 0.8f) * 0.45f, -sinf(orb_a) * 1.55f);
        Mat4 world2 = mat4_mul(orbit, mat4_mul(rot2, mat4_scale(0.52f)));
        Mat4 mvp2 = mat4_mul(proj, mat4_mul(view, world2));
        CubeConstants c2;
        fill_constants(&c2, mvp2, rot2);
        ID3D12GraphicsCommandList_SetGraphicsRoot32BitConstants(cmd, 0, sizeof(c2) / 4u, &c2, 0);
        ID3D12GraphicsCommandList_DrawIndexedInstanced(cmd, 36, 1, 0, 0, 0);

        if (frame == capture_frame) {
            D3D12_RESOURCE_BARRIER b_copy = b_in;
            b_copy.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
            b_copy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b_copy);

            D3D12_TEXTURE_COPY_LOCATION dst_loc, src_loc;
            memset(&dst_loc, 0, sizeof(dst_loc));
            memset(&src_loc, 0, sizeof(src_loc));
            dst_loc.pResource = readback;
            dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            dst_loc.PlacedFootprint.Offset = 0;
            dst_loc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            dst_loc.PlacedFootprint.Footprint.Width = width;
            dst_loc.PlacedFootprint.Footprint.Height = height;
            dst_loc.PlacedFootprint.Footprint.Depth = 1;
            dst_loc.PlacedFootprint.Footprint.RowPitch = row_pitch;
            src_loc.pResource = bb[bb_idx];
            src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            src_loc.SubresourceIndex = 0;
            ID3D12GraphicsCommandList_CopyTextureRegion(cmd, &dst_loc, 0, 0, 0, &src_loc, NULL);

            D3D12_RESOURCE_BARRIER b_pres = b_in;
            b_pres.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            b_pres.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
            ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b_pres);
        } else {
            D3D12_RESOURCE_BARRIER b_out = b_in;
            b_out.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
            b_out.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
            ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b_out);
        }

        CHECK_HR(ID3D12GraphicsCommandList_Close(cmd));
        ID3D12CommandList *lists[1] = { (ID3D12CommandList *)cmd };
        ID3D12CommandQueue_ExecuteCommandLists(queue, 1, lists);
        CHECK_HR(IDXGISwapChain3_Present(swapchain, 0, 0));

        fence_val += 1;
        CHECK_HR(ID3D12CommandQueue_Signal(queue, fence, fence_val));
        CHECK_HR(ID3D12Fence_SetEventOnCompletion(fence, fence_val, ev));
        WaitForSingleObject(ev, 5000);

        QueryPerformanceCounter(&f1);
        double fms = (double)(f1.QuadPart - f0.QuadPart) * 1000.0 / (double)qpf.QuadPart;
        frame_ms_sum += fms;
        if (fms > frame_ms_max) frame_ms_max = fms;

        if (frame == capture_frame) {
            void *px_ptr = NULL;
            CHECK_HR(ID3D12Resource_Map(readback, 0, NULL, &px_ptr));
            const uint8_t *px = (const uint8_t *)px_ptr;
            uint32_t non_bg = 0;
            uint8_t center[4] = { 0, 0, 0, 0 };
            memcpy(center, px + (size_t)(height / 2) * row_pitch + (size_t)(width / 2) * 4u, 4);
            for (UINT y = 0; y < height; ++y) {
                const uint8_t *row = px + (size_t)y * row_pitch;
                for (UINT x = 0; x < width; ++x) {
                    if (row[x * 4 + 0] > 35 || row[x * 4 + 1] > 40 || row[x * 4 + 2] > 55) {
                        non_bg++;
                    }
                }
            }
            captured_non_bg = (int)non_bg;
            printf("[cube] Frame %u readback: center RGB=(%u,%u,%u) lit_pixels=%u/%u\n",
                   frame, center[0], center[1], center[2], non_bg, width * height);
            if (ppm_path && ppm_path[0]) {
                FILE *fp = fopen(ppm_path, "wb");
                if (fp) {
                    fprintf(fp, "P6\n%u %u\n255\n", width, height);
                    for (UINT y = 0; y < height; ++y) {
                        const uint8_t *row = px + (size_t)y * row_pitch;
                        for (UINT x = 0; x < width; ++x) {
                            fwrite(row + x * 4u, 1, 3, fp);
                        }
                    }
                    fclose(fp);
                    printf("[cube] Saved PPM screenshot to %s\n", ppm_path);
                }
            }
            ID3D12Resource_Unmap(readback, 0, NULL);
        }
    }

    QueryPerformanceCounter(&t_end);
    double total_ms = (double)(t_end.QuadPart - t_start.QuadPart) * 1000.0 / (double)qpf.QuadPart;
    printf("[cube] 60 frames @ %ux%u: avg=%.2f ms/frame (%.1f FPS), max=%.2f ms, total=%.1f ms\n",
           width, height, frame_ms_sum / num_frames,
           (double)num_frames * 1000.0 / total_ms, frame_ms_max, total_ms);

    /* Verify SwapChain ResizeBuffers to 800x600 and render 5 additional frames */
    ID3D12Resource_Release(bb[0]);
    ID3D12Resource_Release(bb[1]);
    ID3D12Resource_Release(depth_tex);
    width = 800;
    height = 600;
    CHECK_HR(IDXGISwapChain3_ResizeBuffers(swapchain, 2, width, height, DXGI_FORMAT_R8G8B8A8_UNORM, 0));
    for (UINT i = 0; i < 2; ++i) {
        CHECK_HR(IDXGISwapChain3_GetBuffer(swapchain, i, &IID_ID3D12Resource, (void **)&bb[i]));
        D3D12_CPU_DESCRIPTOR_HANDLE h = { rtv_base.ptr + (SIZE_T)i * rtv_inc };
        ID3D12Device_CreateRenderTargetView(device, bb[i], NULL, h);
    }
    if (create_depth_buffer(device, width, height, dsv_handle, &depth_tex) != 0) return 1;

    for (UINT f = 0; f < 5; ++f) {
        CHECK_HR(ID3D12CommandAllocator_Reset(alloc));
        CHECK_HR(ID3D12GraphicsCommandList_Reset(cmd, alloc, pso));
        UINT bb_idx = IDXGISwapChain3_GetCurrentBackBufferIndex(swapchain);
        D3D12_CPU_DESCRIPTOR_HANDLE rtv = { rtv_base.ptr + (SIZE_T)bb_idx * rtv_inc };
        D3D12_RESOURCE_BARRIER b;
        memset(&b, 0, sizeof(b));
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = bb[bb_idx];
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
        ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b);
        const float clear_col[4] = { 0.07f, 0.09f, 0.14f, 1.0f };
        ID3D12GraphicsCommandList_ClearRenderTargetView(cmd, rtv, clear_col, 0, NULL);
        ID3D12GraphicsCommandList_ClearDepthStencilView(cmd, dsv_handle, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, NULL);
        ID3D12GraphicsCommandList_OMSetRenderTargets(cmd, 1, &rtv, FALSE, &dsv_handle);
        D3D12_VIEWPORT vp = { 0.0f, 0.0f, (float)width, (float)height, 0.0f, 1.0f };
        D3D12_RECT sc = { 0, 0, (LONG)width, (LONG)height };
        ID3D12GraphicsCommandList_RSSetViewports(cmd, 1, &vp);
        ID3D12GraphicsCommandList_RSSetScissorRects(cmd, 1, &sc);
        ID3D12GraphicsCommandList_SetGraphicsRootSignature(cmd, root_sig);
        ID3D12GraphicsCommandList_IASetPrimitiveTopology(cmd, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ID3D12GraphicsCommandList_IASetVertexBuffers(cmd, 0, 1, &vbv);
        ID3D12GraphicsCommandList_IASetIndexBuffer(cmd, &ibv);
        Mat4 proj = mat4_perspective_lh(0.785398f, (float)width / (float)height, 0.1f, 100.0f);
        Mat4 view = mat4_translate(0.0f, 0.0f, 5.2f);
        Mat4 rot = mat4_mul(mat4_rot_x(0.45f), mat4_rot_y(1.8f + 0.1f * (float)f));
        CubeConstants c;
        fill_constants(&c, mat4_mul(proj, mat4_mul(view, rot)), rot);
        ID3D12GraphicsCommandList_SetGraphicsRoot32BitConstants(cmd, 0, sizeof(c) / 4u, &c, 0);
        ID3D12GraphicsCommandList_DrawIndexedInstanced(cmd, 36, 1, 0, 0, 0);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
        ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b);
        CHECK_HR(ID3D12GraphicsCommandList_Close(cmd));
        ID3D12CommandList *lists[1] = { (ID3D12CommandList *)cmd };
        ID3D12CommandQueue_ExecuteCommandLists(queue, 1, lists);
        CHECK_HR(IDXGISwapChain3_Present(swapchain, 0, 0));
        fence_val += 1;
        CHECK_HR(ID3D12CommandQueue_Signal(queue, fence, fence_val));
        CHECK_HR(ID3D12Fence_SetEventOnCompletion(fence, fence_val, ev));
        WaitForSingleObject(ev, 5000);
    }
    printf("[cube] ResizeBuffers 800x600 + 5 frames: OK\n");

    CloseHandle(ev);
    ID3D12Fence_Release(fence);
    ID3D12GraphicsCommandList_Release(cmd);
    ID3D12CommandAllocator_Release(alloc);
    ID3D12Resource_Release(readback);
    ID3D12Resource_Release(ib);
    ID3D12Resource_Release(vb);
    ID3D12PipelineState_Release(pso);
    ID3D12RootSignature_Release(root_sig);
    ID3D12Resource_Release(depth_tex);
    ID3D12Resource_Release(bb[0]);
    ID3D12Resource_Release(bb[1]);
    ID3D12DescriptorHeap_Release(dsv_heap);
    ID3D12DescriptorHeap_Release(rtv_heap);
    IDXGISwapChain3_Release(swapchain);
    ID3D12CommandQueue_Release(queue);
    ID3D12Device_Release(device);
    IDXGIAdapter1_Release(adapter);
    IDXGIFactory4_Release(factory);
    DestroyWindow(hwnd);

    if (captured_non_bg < 20000) {
        fprintf(stderr, "FAIL: expected >20000 lit cube pixels, got %d\n", captured_non_bg);
        return 1;
    }
    printf("[cube] PASS\n");
    return 0;
}
