#import "m3_baseline.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

static void m3_write_error(const char *msg, char *err_buf, size_t err_cap) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    if (!msg) {
        err_buf[0] = '\0';
        return;
    }
    size_t len = strlen(msg);
    if (len >= err_cap) {
        len = err_cap - 1;
    }
    memcpy(err_buf, msg, len);
    err_buf[len] = '\0';
}

static void m3_write_nserror(NSError *err, char *err_buf, size_t err_cap) {
    if (!err) {
        m3_write_error("unknown Metal error", err_buf, err_cap);
        return;
    }
    const char *utf8 = [[err localizedDescription] UTF8String];
    m3_write_error(utf8 ? utf8 : "unknown Metal error", err_buf, err_cap);
}

void m3_query_host_info(M3HostInfo *out_info) {
    if (!out_info) {
        return;
    }
    memset(out_info, 0, sizeof(*out_info));
    @autoreleasepool {
        int ncpu = 0;
        size_t sz = sizeof(ncpu);
        if (sysctlbyname("hw.ncpu", &ncpu, &sz, NULL, 0) == 0 && ncpu > 0) {
            out_info->ncpu = (uint32_t)ncpu;
        }
        int active = 0;
        sz = sizeof(active);
        if (sysctlbyname("hw.activecpu", &active, &sz, NULL, 0) == 0 && active > 0) {
            out_info->active_cpus = (uint32_t)active;
        }
        double loads[3] = {0.0, 0.0, 0.0};
        if (getloadavg(loads, 3) == 3) {
            out_info->load_1m = loads[0];
            out_info->load_5m = loads[1];
            out_info->load_15m = loads[2];
        }
        NSProcessInfoThermalState ts = [[NSProcessInfo processInfo] thermalState];
        out_info->thermal_state = (int32_t)ts;
    }
}

void m3_mach_timebase(uint32_t *out_numer, uint32_t *out_denom) {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    if (out_numer) *out_numer = tb.numer;
    if (out_denom) *out_denom = tb.denom;
}

typedef struct M3LaneResources {
    id<MTLBuffer> lane_buf;
    id<MTLBuffer> stage_buf;
    id<MTLBuffer> readback_buf;
    id<MTLTexture> src_tex;
    id<MTLTexture> rt_tex;
    id<MTLTexture> transient_tex;
    id<MTLFence> fence;
} M3LaneResources;

struct M3Context {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> shared_event;
    id<MTLComputePipelineState> compute_pso;
    id<MTLRenderPipelineState> render_pso;
    id<MTLBuffer> vb;
    id<MTLBuffer> params_buf;
    M3LaneResources *lanes;
    uint32_t width;
    uint32_t height;
    uint32_t max_lanes;
    uint32_t max_passes;
    uint64_t event_value;
};

static const size_t kParamStride = 256;

M3Context *m3_context_create(
    const char *msl_source,
    uint32_t width,
    uint32_t height,
    uint32_t max_lanes,
    uint32_t max_passes,
    char *err_buf,
    size_t err_cap)
{
    if (!msl_source || width == 0 || height == 0 || max_lanes == 0 || max_passes == 0) {
        m3_write_error("invalid M3Context parameters", err_buf, err_cap);
        return NULL;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            m3_write_error("no Metal device available", err_buf, err_cap);
            return NULL;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            m3_write_error("newCommandQueue failed", err_buf, err_cap);
            return NULL;
        }
        id<MTLSharedEvent> event = [dev newSharedEvent];
        if (!event) {
            m3_write_error("newSharedEvent failed", err_buf, err_cap);
            return NULL;
        }

        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:msl_source];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            m3_write_nserror(err, err_buf, err_cap);
            return NULL;
        }

        id<MTLFunction> cs_fn = [lib newFunctionWithName:@"bench_compute_pass"];
        id<MTLFunction> vs_fn = [lib newFunctionWithName:@"vs_quad"];
        id<MTLFunction> fs_fn = [lib newFunctionWithName:@"fs_bench_pass"];
        if (!cs_fn || !vs_fn || !fs_fn) {
            m3_write_error("missing required shader entry points", err_buf, err_cap);
            return NULL;
        }

        id<MTLComputePipelineState> compute_pso = [dev newComputePipelineStateWithFunction:cs_fn error:&err];
        if (!compute_pso) {
            m3_write_nserror(err, err_buf, err_cap);
            return NULL;
        }

        MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.label = @"m3_bench_quad";
        rpd.vertexFunction = vs_fn;
        rpd.fragmentFunction = fs_fn;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        rpd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;

        MTLVertexDescriptor *vd = [[MTLVertexDescriptor alloc] init];
        vd.attributes[0].format = MTLVertexFormatFloat2;
        vd.attributes[0].offset = 0;
        vd.attributes[0].bufferIndex = 16;
        vd.attributes[1].format = MTLVertexFormatFloat2;
        vd.attributes[1].offset = 8;
        vd.attributes[1].bufferIndex = 16;
        vd.layouts[16].stride = 16;
        vd.layouts[16].stepFunction = MTLVertexStepFunctionPerVertex;
        vd.layouts[16].stepRate = 1;
        rpd.vertexDescriptor = vd;

        id<MTLRenderPipelineState> render_pso = [dev newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (!render_pso) {
            m3_write_nserror(err, err_buf, err_cap);
            return NULL;
        }

        static const float kQuadVerts[24] = {
            -1.0f,  1.0f, 0.0f, 0.0f,
            -1.0f, -1.0f, 0.0f, 1.0f,
             1.0f, -1.0f, 1.0f, 1.0f,
            -1.0f,  1.0f, 0.0f, 0.0f,
             1.0f, -1.0f, 1.0f, 1.0f,
             1.0f,  1.0f, 1.0f, 0.0f,
        };
        id<MTLBuffer> vb = [dev newBufferWithBytes:kQuadVerts
                                            length:sizeof(kQuadVerts)
                                           options:MTLResourceStorageModeShared];
        size_t total_param_slots = (size_t)max_passes + (size_t)max_lanes;
        id<MTLBuffer> params_buf = [dev newBufferWithLength:total_param_slots * kParamStride
                                                    options:MTLResourceStorageModeShared];
        if (!vb || !params_buf) {
            m3_write_error("failed to allocate shared vertex/param buffers", err_buf, err_cap);
            return NULL;
        }

        M3Context *ctx = (M3Context *)calloc(1, sizeof(M3Context));
        if (!ctx) {
            m3_write_error("calloc M3Context failed", err_buf, err_cap);
            return NULL;
        }
        ctx->device = dev;
        ctx->queue = queue;
        ctx->shared_event = event;
        ctx->compute_pso = compute_pso;
        ctx->render_pso = render_pso;
        ctx->vb = vb;
        ctx->params_buf = params_buf;
        ctx->width = width;
        ctx->height = height;
        ctx->max_lanes = max_lanes;
        ctx->max_passes = max_passes;
        ctx->event_value = 0;
        ctx->lanes = (M3LaneResources *)calloc(max_lanes, sizeof(M3LaneResources));
        if (!ctx->lanes) {
            free(ctx);
            m3_write_error("calloc M3LaneResources failed", err_buf, err_cap);
            return NULL;
        }

        size_t buf_bytes = (size_t)width * (size_t)height * 4u;
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:width
                                                                                     height:height
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;

        MTLTextureDescriptor *td_transient = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                                width:width
                                                                                               height:height
                                                                                            mipmapped:NO];
        td_transient.storageMode = MTLStorageModeMemoryless;
        td_transient.usage = MTLTextureUsageRenderTarget;

        for (uint32_t l = 0; l < max_lanes; ++l) {
            M3LaneResources *lr = &ctx->lanes[l];
            lr->lane_buf = [dev newBufferWithLength:buf_bytes options:MTLResourceStorageModePrivate];
            lr->stage_buf = [dev newBufferWithLength:buf_bytes options:MTLResourceStorageModePrivate];
            lr->readback_buf = [dev newBufferWithLength:buf_bytes options:MTLResourceStorageModeShared];
            lr->src_tex = [dev newTextureWithDescriptor:td];
            lr->rt_tex = [dev newTextureWithDescriptor:td];
            lr->transient_tex = [dev newTextureWithDescriptor:td_transient];
            lr->fence = [dev newFence];
            if (!lr->lane_buf || !lr->stage_buf || !lr->readback_buf ||
                !lr->src_tex || !lr->rt_tex || !lr->transient_tex || !lr->fence) {
                m3_context_destroy(ctx);
                m3_write_error("failed to allocate Metal 3 lane resources", err_buf, err_cap);
                return NULL;
            }
        }

        return ctx;
    }
}

void m3_context_destroy(M3Context *ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->lanes) {
        for (uint32_t l = 0; l < ctx->max_lanes; ++l) {
            ctx->lanes[l].lane_buf = nil;
            ctx->lanes[l].stage_buf = nil;
            ctx->lanes[l].readback_buf = nil;
            ctx->lanes[l].src_tex = nil;
            ctx->lanes[l].rt_tex = nil;
            ctx->lanes[l].transient_tex = nil;
            ctx->lanes[l].fence = nil;
        }
        free(ctx->lanes);
        ctx->lanes = NULL;
    }
    ctx->vb = nil;
    ctx->params_buf = nil;
    ctx->compute_pso = nil;
    ctx->render_pso = nil;
    ctx->shared_event = nil;
    ctx->queue = nil;
    ctx->device = nil;
    free(ctx);
}

static uint32_t m3_lane_passes(uint32_t lane, uint32_t total_passes, uint32_t lanes) {
    uint32_t base = total_passes / lanes;
    uint32_t rem = total_passes % lanes;
    return base + (lane < rem ? 1u : 0u);
}

bool m3_run_frame(
    M3Context *ctx,
    uint64_t seed,
    uint32_t passes,
    uint32_t lanes,
    bool record_hw_timestamps,
    M3FrameTiming *out_timing,
    char *err_buf,
    size_t err_cap)
{
    if (!ctx || !out_timing || passes == 0 || lanes == 0 ||
        lanes > ctx->max_lanes || passes > ctx->max_passes) {
        m3_write_error("invalid m3_run_frame arguments", err_buf, err_cap);
        return false;
    }

    @autoreleasepool {
        uint8_t *params_base = (uint8_t *)[ctx->params_buf contents];
        uint32_t slot_cursor = 0;
        for (uint32_t l = 0; l < lanes; ++l) {
            uint32_t lp = m3_lane_passes(l, passes, lanes);
            for (uint32_t step = 0; step < lp; ++step) {
                M3PassParams *p = (M3PassParams *)(params_base + (size_t)slot_cursor * kParamStride);
                p->lane = l;
                p->pass_idx = step;
                p->seed_lo = (uint32_t)(seed & 0xffffffffu);
                p->seed_hi = (uint32_t)(seed >> 32);
                p->width = ctx->width;
                p->height = ctx->height;
                p->_pad0 = 0;
                p->_pad1 = 0;
                slot_cursor += 1;
            }
        }

        const uint32_t w = ctx->width;
        const uint32_t h = ctx->height;
        const NSUInteger bpr = (NSUInteger)w * 4u;
        const NSUInteger bpi = bpr * (NSUInteger)h;
        const MTLSize tex_size = MTLSizeMake(w, h, 1);
        const MTLOrigin origin = MTLOriginMake(0, 0, 0);
        const MTLSize tg_size = MTLSizeMake(8, 8, 1);
        const MTLSize tg_grid = MTLSizeMake((w + 7u) / 8u, (h + 7u) / 8u, 1);
        const MTLViewport vp = { 0.0, 0.0, (double)w, (double)h, 0.0, 1.0 };
        const MTLScissorRect sc = { 0, 0, w, h };

        uint64_t encode_start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) {
            m3_write_error("MTLCommandQueue commandBuffer returned nil", err_buf, err_cap);
            return false;
        }

        slot_cursor = 0;
        for (uint32_t l = 0; l < lanes; ++l) {
            M3LaneResources *lr = &ctx->lanes[l];
            uint32_t lp = m3_lane_passes(l, passes, lanes);
            if (lp == 0) {
                continue;
            }

            for (uint32_t step = 0; step < lp; ++step) {
                NSUInteger param_off = (NSUInteger)slot_cursor * kParamStride;
                slot_cursor += 1;

                // 1. Separate Compute Encoder
                id<MTLComputeCommandEncoder> comp = [cb computeCommandEncoder];
                if (!comp) {
                    m3_write_error("computeCommandEncoder returned nil", err_buf, err_cap);
                    return false;
                }
                if (step > 0) {
                    [comp waitForFence:lr->fence];
                }
                [comp setComputePipelineState:ctx->compute_pso];
                [comp setBuffer:lr->lane_buf offset:0 atIndex:0];
                [comp setBuffer:lr->stage_buf offset:0 atIndex:1];
                [comp setBuffer:ctx->params_buf offset:param_off atIndex:2];
                [comp dispatchThreadgroups:tg_grid threadsPerThreadgroup:tg_size];
                [comp updateFence:lr->fence];
                [comp endEncoding];

                // 2. Separate Blit Encoder (stage_buf -> src_tex)
                id<MTLBlitCommandEncoder> blit1 = [cb blitCommandEncoder];
                if (!blit1) {
                    m3_write_error("blitCommandEncoder 1 returned nil", err_buf, err_cap);
                    return false;
                }
                [blit1 waitForFence:lr->fence];
                [blit1 copyFromBuffer:lr->stage_buf
                         sourceOffset:0
                    sourceBytesPerRow:bpr
                  sourceBytesPerImage:bpi
                           sourceSize:tex_size
                            toTexture:lr->src_tex
                     destinationSlice:0
                     destinationLevel:0
                    destinationOrigin:origin];
                [blit1 updateFence:lr->fence];
                [blit1 endEncoding];

                // 3. Separate Render Encoder (src_tex -> rt_tex + transient_tex)
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                rpd.colorAttachments[0].texture = lr->rt_tex;
                rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
                rpd.colorAttachments[1].texture = lr->transient_tex;
                rpd.colorAttachments[1].loadAction = MTLLoadActionClear;
                rpd.colorAttachments[1].storeAction = MTLStoreActionDontCare;
                rpd.colorAttachments[1].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);

                id<MTLRenderCommandEncoder> ren = [cb renderCommandEncoderWithDescriptor:rpd];
                if (!ren) {
                    m3_write_error("renderCommandEncoderWithDescriptor returned nil", err_buf, err_cap);
                    return false;
                }
                [ren waitForFence:lr->fence beforeStages:MTLRenderStageFragment];
                [ren setRenderPipelineState:ctx->render_pso];
                [ren setViewport:vp];
                [ren setScissorRect:sc];
                [ren setVertexBuffer:ctx->vb offset:0 atIndex:16];
                [ren setFragmentBuffer:ctx->params_buf offset:param_off atIndex:2];
                [ren setFragmentTexture:lr->src_tex atIndex:0];
                [ren drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                [ren updateFence:lr->fence afterStages:MTLRenderStageFragment];
                [ren endEncoding];

                // 4. Separate Blit Encoder (rt_tex -> lane_buf)
                id<MTLBlitCommandEncoder> blit2 = [cb blitCommandEncoder];
                if (!blit2) {
                    m3_write_error("blitCommandEncoder 2 returned nil", err_buf, err_cap);
                    return false;
                }
                [blit2 waitForFence:lr->fence];
                [blit2 copyFromTexture:lr->rt_tex
                           sourceSlice:0
                           sourceLevel:0
                          sourceOrigin:origin
                            sourceSize:tex_size
                              toBuffer:lr->lane_buf
                     destinationOffset:0
                destinationBytesPerRow:bpr
              destinationBytesPerImage:bpi];
                [blit2 updateFence:lr->fence];
                [blit2 endEncoding];
            }

            // Final blit per lane to shared readback buffer
            id<MTLBlitCommandEncoder> blit_out = [cb blitCommandEncoder];
            if (!blit_out) {
                m3_write_error("blitCommandEncoder out returned nil", err_buf, err_cap);
                return false;
            }
            [blit_out waitForFence:lr->fence];
            [blit_out copyFromBuffer:lr->lane_buf
                        sourceOffset:0
                            toBuffer:lr->readback_buf
                   destinationOffset:0
                                size:bpi];
            [blit_out endEncoding];
        }

        ctx->event_value += 1;
        uint64_t wait_val = ctx->event_value;
        [cb encodeSignalEvent:ctx->shared_event value:wait_val];

        uint64_t encode_end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);

        [cb commit];
        if (record_hw_timestamps) {
            [cb waitUntilCompleted];
        }
        bool ok = [ctx->shared_event waitUntilSignaledValue:wait_val timeoutMS:10000];
        uint64_t submit_end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);

        if (!ok || [cb status] == MTLCommandBufferStatusError) {
            if ([cb error]) {
                m3_write_nserror([cb error], err_buf, err_cap);
            } else {
                m3_write_error("Metal 3 command buffer timed out or failed", err_buf, err_cap);
            }
            return false;
        }

        out_timing->cpu_encode_ns = encode_end - encode_start;
        out_timing->gpu_submit_wait_ns = submit_end - encode_end;
        out_timing->total_ns = submit_end - encode_start;
        if (record_hw_timestamps) {
            double start_s = [cb GPUStartTime];
            double end_s = [cb GPUEndTime];
            out_timing->gpu_hw_ms = (end_s > start_s) ? (end_s - start_s) * 1000.0 : 0.0;
        } else {
            out_timing->gpu_hw_ms = 0.0;
        }
        return true;
    }
}

const uint8_t *m3_readback_lane(
    const M3Context *ctx,
    uint32_t lane,
    size_t *out_len)
{
    if (!ctx || lane >= ctx->max_lanes) {
        if (out_len) *out_len = 0;
        return NULL;
    }
    M3LaneResources *lr = &ctx->lanes[lane];
    if (out_len) {
        *out_len = (size_t)[lr->readback_buf length];
    }
    return (const uint8_t *)[lr->readback_buf contents];
}

uint32_t m3_transient_storage_mode(const M3Context *ctx) {
    if (!ctx || !ctx->lanes || ctx->max_lanes == 0 || !ctx->lanes[0].transient_tex) {
        return UINT32_MAX;
    }
    return (uint32_t)[ctx->lanes[0].transient_tex storageMode];
}
