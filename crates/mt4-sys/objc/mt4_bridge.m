#import "mt4_bridge.h"

#import <CoreGraphics/CGGeometry.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <stdio.h>
#include <string.h>

static void mt4_write_cstr(const char *utf8, char *err_buf, size_t err_cap) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    if (!utf8) {
        err_buf[0] = '\0';
        return;
    }
    size_t len = strlen(utf8);
    if (len >= err_cap) {
        len = err_cap - 1;
    }
    memcpy(err_buf, utf8, len);
    err_buf[len] = '\0';
}

static void mt4_write_error(NSError *err, char *err_buf, size_t err_cap) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    if (!err) {
        err_buf[0] = '\0';
        return;
    }
    mt4_write_cstr([[err localizedDescription] UTF8String], err_buf, err_cap);
}

static inline Mt4Obj mt4_box(id obj) {
    if (!obj) {
        return NULL;
    }
    return (Mt4Obj)CFBridgingRetain(obj);
}

Mt4Obj mt4_retain(Mt4Obj obj) {
    if (!obj) {
        return NULL;
    }
    return (Mt4Obj)CFRetain((CFTypeRef)obj);
}

void mt4_release(Mt4Obj obj) {
    if (obj) {
        CFRelease((CFTypeRef)obj);
    }
}

/* ========================================================================= */
/* Device                                                                    */
/* ========================================================================= */

Mt4Obj mt4_create_system_default_device(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return mt4_box(dev);
    }
}

bool mt4_device_supports_metal4(Mt4Obj device) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        return dev && [dev supportsFamily:MTLGPUFamilyMetal4];
    }
}

size_t mt4_device_name(Mt4Obj device, char *buf, size_t cap) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev || !dev.name) {
            if (buf && cap > 0) buf[0] = '\0';
            return 0;
        }
        const char *utf8 = [dev.name UTF8String];
        size_t full_len = utf8 ? strlen(utf8) : 0;
        if (buf && cap > 0) {
            size_t copy_len = full_len < (cap - 1) ? full_len : (cap - 1);
            if (copy_len > 0) memcpy(buf, utf8, copy_len);
            buf[copy_len] = '\0';
        }
        return full_len;
    }
}

uint64_t mt4_device_recommended_max_working_set_size(Mt4Obj device) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        return dev ? (uint64_t)[dev recommendedMaxWorkingSetSize] : 0;
    }
}

uint64_t mt4_device_registry_id(Mt4Obj device) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        return dev ? (uint64_t)[dev registryID] : 0;
    }
}

uint64_t mt4_device_max_buffer_length(Mt4Obj device) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        return dev ? (uint64_t)[dev maxBufferLength] : 0;
    }
}

/* ========================================================================= */
/* Buffers, Textures, Samplers, DepthStencil, Libraries                      */
/* ========================================================================= */

Mt4Obj mt4_device_new_buffer(Mt4Obj device, uint64_t length, uint32_t options) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev) return NULL;
        @try {
            id<MTLBuffer> buf = [dev newBufferWithLength:(NSUInteger)length
                                                 options:(MTLResourceOptions)options];
            return mt4_box(buf);
        } @catch (NSException *ex) {
            (void)ex;
            return NULL;
        }
    }
}

Mt4Obj mt4_device_new_buffer_with_bytes(Mt4Obj device, const void *bytes, uint64_t length, uint32_t options) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev || !bytes) return NULL;
        @try {
            id<MTLBuffer> buf = [dev newBufferWithBytes:bytes
                                                 length:(NSUInteger)length
                                                options:(MTLResourceOptions)options];
            return mt4_box(buf);
        } @catch (NSException *ex) {
            (void)ex;
            return NULL;
        }
    }
}

uint64_t mt4_buffer_gpu_address(Mt4Obj buffer) {
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        return buf ? (uint64_t)[buf gpuAddress] : 0;
    }
}

void *mt4_buffer_contents(Mt4Obj buffer) {
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        if (!buf) return NULL;
        if ([buf storageMode] == MTLStorageModePrivate) return NULL;
        return [buf contents];
    }
}

uint64_t mt4_buffer_length(Mt4Obj buffer) {
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        return buf ? (uint64_t)[buf length] : 0;
    }
}

Mt4Obj mt4_buffer_new_texture_buffer(
    Mt4Obj buffer,
    uint32_t pixel_format,
    uint32_t width,
    uint64_t offset,
    uint32_t bytes_per_row,
    uint32_t usage)
{
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        if (!buf || width == 0) return NULL;
        @try {
            MTLPixelFormat pf = (MTLPixelFormat)pixel_format;
            MTLTextureDescriptor *td = [MTLTextureDescriptor
                textureBufferDescriptorWithPixelFormat:pf
                                                 width:(NSUInteger)width
                                       resourceOptions:[buf resourceOptions]
                                                 usage:(MTLTextureUsage)usage];
            NSUInteger buf_len = [buf length];
            if (bytes_per_row == 0 || (uint64_t)bytes_per_row > (uint64_t)buf_len) return NULL;
            NSUInteger align = [buf.device minimumTextureBufferAlignmentForPixelFormat:pf];
            if (align == 0) align = 16;
            if ((uint64_t)bytes_per_row > UINT64_MAX - (uint64_t)(align - 1)) return NULL;
            NSUInteger bpr = ((NSUInteger)bytes_per_row + align - 1) & ~(align - 1);
            if (bpr == 0) bpr = align;
            if ((uint64_t)offset > (uint64_t)buf_len || (uint64_t)bpr > (uint64_t)buf_len - (uint64_t)offset) return NULL;
            id<MTLTexture> tex = [buf newTextureWithDescriptor:td
                                                        offset:(NSUInteger)offset
                                                   bytesPerRow:bpr];
            return mt4_box(tex);
        } @catch (NSException *ex) {
            (void)ex;
            return NULL;
        }
    }
}

static MTLTextureDescriptor *mt4_make_texture_descriptor(const Mt4TextureDesc *desc) {
    MTLTextureDescriptor *td = [[MTLTextureDescriptor alloc] init];
    td.textureType = (MTLTextureType)desc->texture_type;
    td.pixelFormat = (MTLPixelFormat)desc->pixel_format;
    td.width = (NSUInteger)desc->width;
    td.height = (NSUInteger)desc->height;
    td.depth = (NSUInteger)(desc->depth > 0 ? desc->depth : 1);
    td.mipmapLevelCount = (NSUInteger)(desc->mipmap_level_count > 0 ? desc->mipmap_level_count : 1);
    td.sampleCount = (NSUInteger)(desc->sample_count > 0 ? desc->sample_count : 1);
    td.arrayLength = (NSUInteger)(desc->array_length > 0 ? desc->array_length : 1);
    td.storageMode = (MTLStorageMode)desc->storage_mode;
    td.usage = (MTLTextureUsage)desc->usage;
    return td;
}

Mt4Obj mt4_device_new_texture(Mt4Obj device, const Mt4TextureDesc *desc) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev || !desc) return NULL;
        @try {
            MTLTextureDescriptor *td = mt4_make_texture_descriptor(desc);
            id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
            return mt4_box(tex);
        } @catch (NSException *ex) {
            (void)ex;
            return NULL;
        }
    }
}

/* ========================================================================= */
/* MTLHeap                                                                   */
/* ========================================================================= */

Mt4SizeAndAlign mt4_device_heap_buffer_size_and_align(Mt4Obj device, uint64_t length, uint32_t options) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        Mt4SizeAndAlign out = {0, 0};
        if (!dev) return out;
        @try {
            MTLSizeAndAlign sa = [dev heapBufferSizeAndAlignWithLength:(NSUInteger)length
                                                               options:(MTLResourceOptions)options];
            out.size = (uint64_t)sa.size;
            out.align = (uint64_t)sa.align;
        } @catch (NSException *ex) {
            (void)ex;
        }
        return out;
    }
}

Mt4SizeAndAlign mt4_device_heap_texture_size_and_align(Mt4Obj device, const Mt4TextureDesc *desc) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        Mt4SizeAndAlign out = {0, 0};
        if (!dev || !desc) return out;
        @try {
            MTLTextureDescriptor *td = mt4_make_texture_descriptor(desc);
            MTLSizeAndAlign sa = [dev heapTextureSizeAndAlignWithDescriptor:td];
            out.size = (uint64_t)sa.size;
            out.align = (uint64_t)sa.align;
        } @catch (NSException *ex) {
            (void)ex;
        }
        return out;
    }
}

Mt4Obj mt4_device_new_heap(Mt4Obj device, const Mt4HeapDesc *desc) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev || !desc || desc->size == 0) return NULL;
        @try {
            MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
            hd.size = (NSUInteger)desc->size;
            hd.storageMode = (MTLStorageMode)desc->storage_mode;
            hd.cpuCacheMode = (MTLCPUCacheMode)desc->cpu_cache_mode;
            hd.hazardTrackingMode = (MTLHazardTrackingMode)desc->hazard_tracking_mode;
            hd.type = (MTLHeapType)desc->heap_type;
            id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
            return mt4_box(heap);
        } @catch (NSException *ex) {
            (void)ex;
            return NULL;
        }
    }
}

uint64_t mt4_heap_size(Mt4Obj heap) {
    @autoreleasepool {
        id<MTLHeap> h = (__bridge id<MTLHeap>)heap;
        return h ? (uint64_t)[h size] : 0;
    }
}

uint64_t mt4_heap_used_size(Mt4Obj heap) {
    @autoreleasepool {
        id<MTLHeap> h = (__bridge id<MTLHeap>)heap;
        return h ? (uint64_t)[h usedSize] : 0;
    }
}

uint32_t mt4_heap_type(Mt4Obj heap) {
    @autoreleasepool {
        id<MTLHeap> h = (__bridge id<MTLHeap>)heap;
        return h ? (uint32_t)[h type] : 0;
    }
}

uint32_t mt4_heap_storage_mode(Mt4Obj heap) {
    @autoreleasepool {
        id<MTLHeap> h = (__bridge id<MTLHeap>)heap;
        return h ? (uint32_t)[h storageMode] : 0;
    }
}

Mt4Obj mt4_heap_new_buffer(Mt4Obj heap, uint64_t length, uint32_t options) {
    @autoreleasepool {
        id<MTLHeap> h = (__bridge id<MTLHeap>)heap;
        if (!h) return NULL;
        @try {
            id<MTLBuffer> buf = [h newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options];
            return mt4_box(buf);
        } @catch (NSException *ex) {
            (void)ex;
            return NULL;
        }
    }
}

Mt4Obj mt4_heap_new_buffer_at_offset(Mt4Obj heap, uint64_t length, uint32_t options, uint64_t offset) {
    @autoreleasepool {
        id<MTLHeap> h = (__bridge id<MTLHeap>)heap;
        if (!h) return NULL;
        @try {
            id<MTLBuffer> buf = [h newBufferWithLength:(NSUInteger)length
                                               options:(MTLResourceOptions)options
                                                offset:(NSUInteger)offset];
            return mt4_box(buf);
        } @catch (NSException *ex) {
            (void)ex;
            return NULL;
        }
    }
}

Mt4Obj mt4_heap_new_texture(Mt4Obj heap, const Mt4TextureDesc *desc) {
    @autoreleasepool {
        id<MTLHeap> h = (__bridge id<MTLHeap>)heap;
        if (!h || !desc) return NULL;
        @try {
            MTLTextureDescriptor *td = mt4_make_texture_descriptor(desc);
            id<MTLTexture> tex = [h newTextureWithDescriptor:td];
            return mt4_box(tex);
        } @catch (NSException *ex) {
            (void)ex;
            return NULL;
        }
    }
}

Mt4Obj mt4_heap_new_texture_at_offset(Mt4Obj heap, const Mt4TextureDesc *desc, uint64_t offset) {
    @autoreleasepool {
        id<MTLHeap> h = (__bridge id<MTLHeap>)heap;
        if (!h || !desc) return NULL;
        @try {
            MTLTextureDescriptor *td = mt4_make_texture_descriptor(desc);
            id<MTLTexture> tex = [h newTextureWithDescriptor:td offset:(NSUInteger)offset];
            return mt4_box(tex);
        } @catch (NSException *ex) {
            (void)ex;
            return NULL;
        }
    }
}

Mt4Obj mt4_texture_new_view(
    Mt4Obj texture,
    uint32_t pixel_format,
    uint32_t texture_type,
    uint32_t mip_start,
    uint32_t mip_count,
    uint32_t slice_start,
    uint32_t slice_count)
{
    @autoreleasepool {
        id<MTLTexture> tex = (__bridge id<MTLTexture>)texture;
        if (!tex) return NULL;
        @try {
            id<MTLTexture> view = [tex newTextureViewWithPixelFormat:(MTLPixelFormat)pixel_format
                                                        textureType:(MTLTextureType)texture_type
                                                             levels:NSMakeRange(mip_start, mip_count)
                                                             slices:NSMakeRange(slice_start, slice_count)];
            return mt4_box(view);
        } @catch (NSException *ex) {
            (void)ex;
            return NULL;
        }
    }
}

Mt4Obj mt4_texture_new_view_swizzled(
    Mt4Obj texture,
    uint32_t pixel_format,
    uint32_t texture_type,
    uint32_t mip_start,
    uint32_t mip_count,
    uint32_t slice_start,
    uint32_t slice_count,
    uint8_t swizzle_r,
    uint8_t swizzle_g,
    uint8_t swizzle_b,
    uint8_t swizzle_a)
{
    @autoreleasepool {
        id<MTLTexture> tex = (__bridge id<MTLTexture>)texture;
        if (!tex) return NULL;
        @try {
            MTLTextureSwizzleChannels swz = MTLTextureSwizzleChannelsMake(
                (MTLTextureSwizzle)swizzle_r,
                (MTLTextureSwizzle)swizzle_g,
                (MTLTextureSwizzle)swizzle_b,
                (MTLTextureSwizzle)swizzle_a);
            id<MTLTexture> view = [tex newTextureViewWithPixelFormat:(MTLPixelFormat)pixel_format
                                                        textureType:(MTLTextureType)texture_type
                                                             levels:NSMakeRange(mip_start, mip_count)
                                                             slices:NSMakeRange(slice_start, slice_count)
                                                            swizzle:swz];
            return mt4_box(view);
        } @catch (NSException *ex) {
            (void)ex;
            return NULL;
        }
    }
}

uint64_t mt4_texture_gpu_resource_id(Mt4Obj texture) {
    @autoreleasepool {
        id<MTLTexture> tex = (__bridge id<MTLTexture>)texture;
        return tex ? [tex gpuResourceID]._impl : 0;
    }
}

uint32_t mt4_texture_width(Mt4Obj texture) {
    @autoreleasepool {
        id<MTLTexture> tex = (__bridge id<MTLTexture>)texture;
        return tex ? (uint32_t)[tex width] : 0;
    }
}

uint32_t mt4_texture_height(Mt4Obj texture) {
    @autoreleasepool {
        id<MTLTexture> tex = (__bridge id<MTLTexture>)texture;
        return tex ? (uint32_t)[tex height] : 0;
    }
}

uint32_t mt4_texture_depth(Mt4Obj texture) {
    @autoreleasepool {
        id<MTLTexture> tex = (__bridge id<MTLTexture>)texture;
        return tex ? (uint32_t)[tex depth] : 0;
    }
}

uint32_t mt4_texture_pixel_format(Mt4Obj texture) {
    @autoreleasepool {
        id<MTLTexture> tex = (__bridge id<MTLTexture>)texture;
        return tex ? (uint32_t)[tex pixelFormat] : 0;
    }
}

Mt4Obj mt4_device_new_sampler_state(Mt4Obj device, const Mt4SamplerDesc *desc) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev || !desc) return NULL;
        MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
        sd.minFilter = (MTLSamplerMinMagFilter)desc->min_filter;
        sd.magFilter = (MTLSamplerMinMagFilter)desc->mag_filter;
        sd.mipFilter = (MTLSamplerMipFilter)desc->mip_filter;
        sd.sAddressMode = (MTLSamplerAddressMode)desc->s_address_mode;
        sd.tAddressMode = (MTLSamplerAddressMode)desc->t_address_mode;
        sd.rAddressMode = (MTLSamplerAddressMode)desc->r_address_mode;
        sd.maxAnisotropy = (NSUInteger)(desc->max_anisotropy > 0 ? desc->max_anisotropy : 1);
        sd.compareFunction = (MTLCompareFunction)desc->compare_function;
        sd.lodMinClamp = desc->lod_min_clamp;
        sd.lodMaxClamp = desc->lod_max_clamp;
        sd.borderColor = (MTLSamplerBorderColor)desc->border_color;
        sd.supportArgumentBuffers = desc->support_argument_buffers;
        id<MTLSamplerState> samp = [dev newSamplerStateWithDescriptor:sd];
        return mt4_box(samp);
    }
}

uint64_t mt4_sampler_gpu_resource_id(Mt4Obj sampler) {
    @autoreleasepool {
        id<MTLSamplerState> samp = (__bridge id<MTLSamplerState>)sampler;
        return samp ? [samp gpuResourceID]._impl : 0;
    }
}

static MTLStencilDescriptor *mt4_make_stencil_desc(const Mt4StencilOpDesc *src) {
    MTLStencilDescriptor *sd = [[MTLStencilDescriptor alloc] init];
    sd.stencilCompareFunction = (MTLCompareFunction)src->stencil_compare_function;
    sd.stencilFailureOperation = (MTLStencilOperation)src->stencil_failure_operation;
    sd.depthFailureOperation = (MTLStencilOperation)src->depth_failure_operation;
    sd.depthStencilPassOperation = (MTLStencilOperation)src->depth_stencil_pass_operation;
    sd.readMask = src->read_mask;
    sd.writeMask = src->write_mask;
    return sd;
}

Mt4Obj mt4_device_new_depth_stencil_state(Mt4Obj device, const Mt4DepthStencilDesc *desc) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev || !desc) return NULL;
        MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];
        dsd.depthCompareFunction = (MTLCompareFunction)desc->depth_compare_function;
        dsd.depthWriteEnabled = desc->depth_write_enabled;
        if (desc->stencil_enabled) {
            dsd.frontFaceStencil = mt4_make_stencil_desc(&desc->front_face);
            dsd.backFaceStencil = mt4_make_stencil_desc(&desc->back_face);
        }
        id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dsd];
        return mt4_box(dss);
    }
}

Mt4Obj mt4_device_new_library_with_source(Mt4Obj device, const char *source, char *err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev || !source) return NULL;
        NSString *src = [NSString stringWithUTF8String:source];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            mt4_write_error(err, err_buf, err_cap);
            return NULL;
        }
        return mt4_box(lib);
    }
}

Mt4Obj mt4_device_new_library_with_data(Mt4Obj device, const void *bytes, size_t len, char *err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev || !bytes || len == 0) return NULL;
        dispatch_data_t data = dispatch_data_create(bytes, len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithData:data error:&err];
        if (!lib) {
            mt4_write_error(err, err_buf, err_cap);
            return NULL;
        }
        return mt4_box(lib);
    }
}

/* ========================================================================= */
/* SharedEvent & Fence                                                       */
/* ========================================================================= */

Mt4Obj mt4_device_new_shared_event(Mt4Obj device) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev) return NULL;
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        return mt4_box(ev);
    }
}

uint64_t mt4_shared_event_signaled_value(Mt4Obj event) {
    @autoreleasepool {
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)event;
        return ev ? [ev signaledValue] : 0;
    }
}

void mt4_shared_event_set_signaled_value(Mt4Obj event, uint64_t value) {
    @autoreleasepool {
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)event;
        if (ev) [ev setSignaledValue:value];
    }
}

bool mt4_shared_event_wait(Mt4Obj event, uint64_t value, uint64_t timeout_ms) {
    @autoreleasepool {
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)event;
        if (!ev) return false;
        return [ev waitUntilSignaledValue:value timeoutMS:timeout_ms];
    }
}

static MTLSharedEventListener *mt4_shared_event_listener(void) {
    static MTLSharedEventListener *listener = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_queue_t q = dispatch_queue_create("d3d12.mt4.shared_event_listener", attr);
        listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:q];
    });
    return listener;
}

void mt4_shared_event_notify(Mt4Obj event, uint64_t value, Mt4SharedEventNotifyFn cb, void *ctx) {
    @autoreleasepool {
        if (!cb) return;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)event;
        if (!ev) {
            cb(ctx, 0);
            return;
        }
        [ev notifyListener:mt4_shared_event_listener()
                   atValue:value
                     block:^(id<MTLSharedEvent> _Nonnull e, uint64_t val) {
                         (void)e;
                         cb(ctx, val);
                     }];
    }
}

Mt4Obj mt4_device_new_fence(Mt4Obj device) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev) return NULL;
        id<MTLFence> fence = [dev newFence];
        return mt4_box(fence);
    }
}

/* ========================================================================= */
/* ResidencySet                                                              */
/* ========================================================================= */

Mt4Obj mt4_device_new_residency_set(
    Mt4Obj device,
    uint32_t initial_capacity,
    const char *label,
    char *err_buf,
    size_t err_cap)
{
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev) return NULL;
        MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = (NSUInteger)initial_capacity;
        if (label) {
            desc.label = [NSString stringWithUTF8String:label];
        }
        NSError *err = nil;
        id<MTLResidencySet> set = [dev newResidencySetWithDescriptor:desc error:&err];
        if (!set) {
            mt4_write_error(err, err_buf, err_cap);
            return NULL;
        }
        return mt4_box(set);
    }
}

void mt4_residency_set_add_allocations(Mt4Obj set, const Mt4Obj *allocs, size_t count) {
    @autoreleasepool {
        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)set;
        if (!rs || !allocs || count == 0) return;
        /* Stack buffer for common small batches, heap fallback for large batches. */
        id<MTLAllocation> __unsafe_unretained stack_buf[64];
        id<MTLAllocation> __unsafe_unretained *buf = stack_buf;
        NSMutableData *heap_buf = nil;
        if (count > 64) {
            heap_buf = [NSMutableData dataWithLength:count * sizeof(id<MTLAllocation>)];
            buf = (id<MTLAllocation> __unsafe_unretained *)[heap_buf mutableBytes];
        }
        for (size_t i = 0; i < count; ++i) {
            buf[i] = (__bridge id<MTLAllocation>)allocs[i];
        }
        [rs addAllocations:buf count:(NSUInteger)count];
    }
}

void mt4_residency_set_remove_allocations(Mt4Obj set, const Mt4Obj *allocs, size_t count) {
    @autoreleasepool {
        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)set;
        if (!rs || !allocs || count == 0) return;
        id<MTLAllocation> __unsafe_unretained stack_buf[64];
        id<MTLAllocation> __unsafe_unretained *buf = stack_buf;
        NSMutableData *heap_buf = nil;
        if (count > 64) {
            heap_buf = [NSMutableData dataWithLength:count * sizeof(id<MTLAllocation>)];
            buf = (id<MTLAllocation> __unsafe_unretained *)[heap_buf mutableBytes];
        }
        for (size_t i = 0; i < count; ++i) {
            buf[i] = (__bridge id<MTLAllocation>)allocs[i];
        }
        [rs removeAllocations:buf count:(NSUInteger)count];
    }
}

void mt4_residency_set_commit(Mt4Obj set) {
    @autoreleasepool {
        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)set;
        if (rs) [rs commit];
    }
}

void mt4_residency_set_request_residency(Mt4Obj set) {
    @autoreleasepool {
        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)set;
        if (rs) [rs requestResidency];
    }
}

void mt4_residency_set_end_residency(Mt4Obj set) {
    @autoreleasepool {
        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)set;
        if (rs) [rs endResidency];
    }
}

uint64_t mt4_residency_set_allocation_count(Mt4Obj set) {
    @autoreleasepool {
        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)set;
        return rs ? (uint64_t)[rs allocationCount] : 0;
    }
}

uint64_t mt4_residency_set_allocated_size(Mt4Obj set) {
    @autoreleasepool {
        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)set;
        return rs ? (uint64_t)[rs allocatedSize] : 0;
    }
}

/* ========================================================================= */
/* MTL4CommandAllocator                                                      */
/* ========================================================================= */

Mt4Obj mt4_device_new_command_allocator(Mt4Obj device, const char *label, char *err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev) return NULL;
        MTL4CommandAllocatorDescriptor *desc = [[MTL4CommandAllocatorDescriptor alloc] init];
        if (label) {
            desc.label = [NSString stringWithUTF8String:label];
        }
        NSError *err = nil;
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:desc error:&err];
        if (!alloc) {
            mt4_write_error(err, err_buf, err_cap);
            return NULL;
        }
        return mt4_box(alloc);
    }
}

uint64_t mt4_command_allocator_allocated_size(Mt4Obj alloc) {
    @autoreleasepool {
        id<MTL4CommandAllocator> ca = (__bridge id<MTL4CommandAllocator>)alloc;
        return ca ? [ca allocatedSize] : 0;
    }
}

void mt4_command_allocator_reset(Mt4Obj alloc) {
    @autoreleasepool {
        id<MTL4CommandAllocator> ca = (__bridge id<MTL4CommandAllocator>)alloc;
        if (ca) [ca reset];
    }
}

/* ========================================================================= */
/* MTL4CommandBuffer                                                         */
/* ========================================================================= */

Mt4Obj mt4_device_new_command_buffer(Mt4Obj device) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev) return NULL;
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        return mt4_box(cb);
    }
}

void mt4_command_buffer_begin(Mt4Obj cmd_buf, Mt4Obj alloc) {
    @autoreleasepool {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)cmd_buf;
        id<MTL4CommandAllocator> ca = (__bridge id<MTL4CommandAllocator>)alloc;
        if (cb && ca) {
            [cb beginCommandBufferWithAllocator:ca];
        }
    }
}

void mt4_command_buffer_end(Mt4Obj cmd_buf) {
    @autoreleasepool {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)cmd_buf;
        if (cb) [cb endCommandBuffer];
    }
}

void mt4_command_buffer_use_residency_set(Mt4Obj cmd_buf, Mt4Obj set) {
    @autoreleasepool {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)cmd_buf;
        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)set;
        if (cb && rs) [cb useResidencySet:rs];
    }
}

void mt4_command_buffer_use_residency_sets(Mt4Obj cmd_buf, const Mt4Obj *sets, size_t count) {
    @autoreleasepool {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)cmd_buf;
        if (!cb || !sets || count == 0) return;
        id<MTLResidencySet> __unsafe_unretained stack_buf[32];
        id<MTLResidencySet> __unsafe_unretained *buf = stack_buf;
        NSMutableData *heap_buf = nil;
        if (count > 32) {
            heap_buf = [NSMutableData dataWithLength:count * sizeof(id<MTLResidencySet>)];
            buf = (id<MTLResidencySet> __unsafe_unretained *)[heap_buf mutableBytes];
        }
        for (size_t i = 0; i < count; ++i) {
            buf[i] = (__bridge id<MTLResidencySet>)sets[i];
        }
        [cb useResidencySets:buf count:(NSUInteger)count];
    }
}

Mt4Obj mt4_command_buffer_render_encoder(Mt4Obj cmd_buf, const Mt4RenderPassDesc *desc, uint32_t options) {
    @autoreleasepool {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)cmd_buf;
        if (!cb || !desc) return NULL;
        MTL4RenderPassDescriptor *rp = [[MTL4RenderPassDescriptor alloc] init];
        uint32_t ca_count = desc->color_attachment_count <= 8 ? desc->color_attachment_count : 8;
        for (uint32_t i = 0; i < ca_count; ++i) {
            const Mt4ColorAttachmentDesc *src = &desc->color_attachments[i];
            if (!src->texture) continue;
            MTLRenderPassColorAttachmentDescriptor *att = rp.colorAttachments[i];
            att.texture = (__bridge id<MTLTexture>)src->texture;
            att.level = (NSUInteger)src->level;
            att.slice = (NSUInteger)src->slice;
            att.depthPlane = (NSUInteger)src->depth_plane;
            att.loadAction = (MTLLoadAction)src->load_action;
            att.storeAction = (MTLStoreAction)src->store_action;
            att.clearColor = MTLClearColorMake(
                src->clear_color[0],
                src->clear_color[1],
                src->clear_color[2],
                src->clear_color[3]);
        }
        if (desc->has_depth_attachment && desc->depth_attachment.texture) {
            MTLRenderPassDepthAttachmentDescriptor *da = rp.depthAttachment;
            da.texture = (__bridge id<MTLTexture>)desc->depth_attachment.texture;
            da.level = (NSUInteger)desc->depth_attachment.level;
            da.slice = (NSUInteger)desc->depth_attachment.slice;
            da.depthPlane = (NSUInteger)desc->depth_attachment.depth_plane;
            da.loadAction = (MTLLoadAction)desc->depth_attachment.load_action;
            da.storeAction = (MTLStoreAction)desc->depth_attachment.store_action;
            da.clearDepth = desc->depth_attachment.clear_depth;
        }
        if (desc->has_stencil_attachment && desc->stencil_attachment.texture) {
            MTLRenderPassStencilAttachmentDescriptor *sa = rp.stencilAttachment;
            sa.texture = (__bridge id<MTLTexture>)desc->stencil_attachment.texture;
            sa.level = (NSUInteger)desc->stencil_attachment.level;
            sa.slice = (NSUInteger)desc->stencil_attachment.slice;
            sa.depthPlane = (NSUInteger)desc->stencil_attachment.depth_plane;
            sa.loadAction = (MTLLoadAction)desc->stencil_attachment.load_action;
            sa.storeAction = (MTLStoreAction)desc->stencil_attachment.store_action;
            sa.clearStencil = desc->stencil_attachment.clear_stencil;
        }
        if (desc->render_target_width > 0) {
            rp.renderTargetWidth = (NSUInteger)desc->render_target_width;
        }
        if (desc->render_target_height > 0) {
            rp.renderTargetHeight = (NSUInteger)desc->render_target_height;
        }
        if (desc->render_target_array_length > 0) {
            rp.renderTargetArrayLength = (NSUInteger)desc->render_target_array_length;
        }
        if (desc->default_raster_sample_count > 0) {
            rp.defaultRasterSampleCount = (NSUInteger)desc->default_raster_sample_count;
        }
        if (desc->visibility_result_buffer) {
            rp.visibilityResultBuffer = (__bridge id<MTLBuffer>)desc->visibility_result_buffer;
        }
        rp.visibilityResultType = (MTLVisibilityResultType)desc->visibility_result_type;
        rp.supportColorAttachmentMapping = desc->support_color_attachment_mapping;

        @try {
            id<MTL4RenderCommandEncoder> enc = (options == 0)
                ? [cb renderCommandEncoderWithDescriptor:rp]
                : [cb renderCommandEncoderWithDescriptor:rp options:(MTL4RenderEncoderOptions)options];
            return mt4_box(enc);
        } @catch (NSException *ex) {
            (void)ex;
            return NULL;
        }
    }
}

Mt4Obj mt4_command_buffer_compute_encoder(Mt4Obj cmd_buf) {
    @autoreleasepool {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)cmd_buf;
        if (!cb) return NULL;
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        return mt4_box(enc);
    }
}

bool mt4_command_buffer_resolve_texture(
    Mt4Obj cmd_buf,
    Mt4Obj src_tex,
    uint32_t src_level,
    uint32_t src_slice,
    Mt4Obj dst_tex,
    uint32_t dst_level,
    uint32_t dst_slice)
{
    @autoreleasepool {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)cmd_buf;
        id<MTLTexture> st = (__bridge id<MTLTexture>)src_tex;
        id<MTLTexture> dt = (__bridge id<MTLTexture>)dst_tex;
        if (!cb || !st || !dt) return false;
        @try {
            MTL4RenderPassDescriptor *rp = [[MTL4RenderPassDescriptor alloc] init];
            MTLPixelFormat pf = st.pixelFormat;
            BOOL is_depth = (pf == MTLPixelFormatDepth16Unorm ||
                             pf == MTLPixelFormatDepth32Float ||
                             pf == MTLPixelFormatDepth24Unorm_Stencil8 ||
                             pf == MTLPixelFormatDepth32Float_Stencil8);
            BOOL has_stencil = (pf == MTLPixelFormatDepth24Unorm_Stencil8 ||
                                pf == MTLPixelFormatDepth32Float_Stencil8);
            if (is_depth) {
                MTLRenderPassDepthAttachmentDescriptor *da = rp.depthAttachment;
                da.texture = st;
                da.level = (NSUInteger)src_level;
                da.slice = (NSUInteger)src_slice;
                da.resolveTexture = dt;
                da.resolveLevel = (NSUInteger)dst_level;
                da.resolveSlice = (NSUInteger)dst_slice;
                da.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
                da.loadAction = MTLLoadActionLoad;
                da.storeAction = MTLStoreActionMultisampleResolve;
                if (has_stencil) {
                    MTLRenderPassStencilAttachmentDescriptor *sa = rp.stencilAttachment;
                    sa.texture = st;
                    sa.level = (NSUInteger)src_level;
                    sa.slice = (NSUInteger)src_slice;
                    sa.resolveTexture = dt;
                    sa.resolveLevel = (NSUInteger)dst_level;
                    sa.resolveSlice = (NSUInteger)dst_slice;
                    sa.stencilResolveFilter = MTLMultisampleStencilResolveFilterSample0;
                    sa.loadAction = MTLLoadActionLoad;
                    sa.storeAction = MTLStoreActionMultisampleResolve;
                }
            } else {
                MTLRenderPassColorAttachmentDescriptor *att = rp.colorAttachments[0];
                att.texture = st;
                att.level = (NSUInteger)src_level;
                att.slice = (NSUInteger)src_slice;
                att.resolveTexture = dt;
                att.resolveLevel = (NSUInteger)dst_level;
                att.resolveSlice = (NSUInteger)dst_slice;
                att.loadAction = MTLLoadActionLoad;
                att.storeAction = MTLStoreActionMultisampleResolve;
            }
            id<MTL4RenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            if (!enc) return false;
            [enc barrierAfterQueueStages:MTLStageAll
                            beforeStages:MTLStageVertex | MTLStageFragment
                       visibilityOptions:MTL4VisibilityOptionDevice];
            [enc barrierAfterStages:MTLStageFragment
                  beforeQueueStages:MTLStageAll
                  visibilityOptions:MTL4VisibilityOptionDevice];
            [enc endEncoding];
            return true;
        } @catch (NSException *ex) {
            (void)ex;
            return false;
        }
    }
}

void mt4_command_buffer_write_timestamp(Mt4Obj cmd_buf, Mt4Obj counter_heap, uint32_t index) {
    @autoreleasepool {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)cmd_buf;
        id<MTL4CounterHeap> heap = (__bridge id<MTL4CounterHeap>)counter_heap;
        if (cb && heap) {
            [cb writeTimestampIntoHeap:heap atIndex:(NSUInteger)index];
        }
    }
}

void mt4_command_buffer_resolve_counter_heap(
    Mt4Obj cmd_buf,
    Mt4Obj counter_heap,
    uint32_t start_index,
    uint32_t count,
    uint64_t dst_gpu_addr,
    uint64_t dst_len,
    Mt4Obj wait_fence,
    Mt4Obj update_fence)
{
    @autoreleasepool {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)cmd_buf;
        id<MTL4CounterHeap> heap = (__bridge id<MTL4CounterHeap>)counter_heap;
        if (!cb || !heap) return;
        MTL4BufferRange range = MTL4BufferRangeMake((MTLGPUAddress)dst_gpu_addr, dst_len);
        id<MTLFence> wf = wait_fence ? (__bridge id<MTLFence>)wait_fence : nil;
        id<MTLFence> uf = update_fence ? (__bridge id<MTLFence>)update_fence : nil;
        [cb resolveCounterHeap:heap
                     withRange:NSMakeRange(start_index, count)
                    intoBuffer:range
                     waitFence:wf
                   updateFence:uf];
    }
}

/* ========================================================================= */
/* MTL4CommandQueue                                                          */
/* ========================================================================= */

Mt4Obj mt4_device_new_command_queue(Mt4Obj device, const char *label, char *err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev) return NULL;
        MTL4CommandQueueDescriptor *desc = [[MTL4CommandQueueDescriptor alloc] init];
        if (label) {
            desc.label = [NSString stringWithUTF8String:label];
        }
        NSError *err = nil;
        id<MTL4CommandQueue> q = [dev newMTL4CommandQueueWithDescriptor:desc error:&err];
        if (!q) {
            mt4_write_error(err, err_buf, err_cap);
            return NULL;
        }
        return mt4_box(q);
    }
}

void mt4_command_queue_commit(Mt4Obj queue, const Mt4Obj *cmd_bufs, size_t count) {
    @autoreleasepool {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)queue;
        if (!q || !cmd_bufs || count == 0) return;
        id<MTL4CommandBuffer> __unsafe_unretained stack_buf[64];
        id<MTL4CommandBuffer> __unsafe_unretained *buf = stack_buf;
        NSMutableData *heap_buf = nil;
        if (count > 64) {
            heap_buf = [NSMutableData dataWithLength:count * sizeof(id<MTL4CommandBuffer>)];
            buf = (id<MTL4CommandBuffer> __unsafe_unretained *)[heap_buf mutableBytes];
        }
        for (size_t i = 0; i < count; ++i) {
            buf[i] = (__bridge id<MTL4CommandBuffer>)cmd_bufs[i];
        }
        [q commit:buf count:(NSUInteger)count];
    }
}

void mt4_command_queue_signal_event(Mt4Obj queue, Mt4Obj event, uint64_t value) {
    @autoreleasepool {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)queue;
        id<MTLEvent> ev = (__bridge id<MTLEvent>)event;
        if (q && ev) [q signalEvent:ev value:value];
    }
}

void mt4_command_queue_wait_for_event(Mt4Obj queue, Mt4Obj event, uint64_t value) {
    @autoreleasepool {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)queue;
        id<MTLEvent> ev = (__bridge id<MTLEvent>)event;
        if (q && ev) [q waitForEvent:ev value:value];
    }
}

void mt4_command_queue_signal_drawable(Mt4Obj queue, Mt4Obj drawable) {
    @autoreleasepool {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)queue;
        id<MTLDrawable> d = (__bridge id<MTLDrawable>)drawable;
        if (q && d) [q signalDrawable:d];
    }
}

void mt4_command_queue_wait_for_drawable(Mt4Obj queue, Mt4Obj drawable) {
    @autoreleasepool {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)queue;
        id<MTLDrawable> d = (__bridge id<MTLDrawable>)drawable;
        if (q && d) [q waitForDrawable:d];
    }
}

void mt4_command_queue_add_residency_set(Mt4Obj queue, Mt4Obj set) {
    @autoreleasepool {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)queue;
        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)set;
        if (q && rs) [q addResidencySet:rs];
    }
}

void mt4_command_queue_remove_residency_set(Mt4Obj queue, Mt4Obj set) {
    @autoreleasepool {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)queue;
        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)set;
        if (q && rs) [q removeResidencySet:rs];
    }
}

/* ========================================================================= */
/* MTL4ArgumentTable                                                         */
/* ========================================================================= */

Mt4Obj mt4_device_new_argument_table(
    Mt4Obj device,
    const Mt4ArgumentTableDesc *desc,
    char *err_buf,
    size_t err_cap)
{
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev || !desc) return NULL;
        MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = (NSUInteger)desc->max_buffer_bind_count;
        atd.maxTextureBindCount = (NSUInteger)desc->max_texture_bind_count;
        atd.maxSamplerStateBindCount = (NSUInteger)desc->max_sampler_state_bind_count;
        atd.initializeBindings = desc->initialize_bindings;
        atd.supportAttributeStrides = desc->support_attribute_strides;
        if (desc->label) {
            atd.label = [NSString stringWithUTF8String:desc->label];
        }
        NSError *err = nil;
        id<MTL4ArgumentTable> table = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!table) {
            mt4_write_error(err, err_buf, err_cap);
            return NULL;
        }
        return mt4_box(table);
    }
}

void mt4_argument_table_set_address(Mt4Obj table, uint64_t gpu_addr, uint32_t index) {
    @autoreleasepool {
        id<MTL4ArgumentTable> at = (__bridge id<MTL4ArgumentTable>)table;
        if (at) [at setAddress:(MTLGPUAddress)gpu_addr atIndex:(NSUInteger)index];
    }
}

void mt4_argument_table_set_address_with_stride(Mt4Obj table, uint64_t gpu_addr, uint32_t stride, uint32_t index) {
    @autoreleasepool {
        id<MTL4ArgumentTable> at = (__bridge id<MTL4ArgumentTable>)table;
        if (at) [at setAddress:(MTLGPUAddress)gpu_addr attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index];
    }
}

void mt4_argument_table_set_resource(Mt4Obj table, uint64_t resource_id, uint32_t buffer_index) {
    @autoreleasepool {
        id<MTL4ArgumentTable> at = (__bridge id<MTL4ArgumentTable>)table;
        if (at) {
            MTLResourceID rid;
            rid._impl = resource_id;
            [at setResource:rid atBufferIndex:(NSUInteger)buffer_index];
        }
    }
}

void mt4_argument_table_set_texture(Mt4Obj table, uint64_t resource_id, uint32_t index) {
    @autoreleasepool {
        id<MTL4ArgumentTable> at = (__bridge id<MTL4ArgumentTable>)table;
        if (at) {
            MTLResourceID rid;
            rid._impl = resource_id;
            [at setTexture:rid atIndex:(NSUInteger)index];
        }
    }
}

void mt4_argument_table_set_sampler_state(Mt4Obj table, uint64_t resource_id, uint32_t index) {
    @autoreleasepool {
        id<MTL4ArgumentTable> at = (__bridge id<MTL4ArgumentTable>)table;
        if (at) {
            MTLResourceID rid;
            rid._impl = resource_id;
            [at setSamplerState:rid atIndex:(NSUInteger)index];
        }
    }
}

/* ========================================================================= */
/* MTL4CommandEncoder                                                        */
/* ========================================================================= */

void mt4_encoder_barrier_after_queue_stages(
    Mt4Obj encoder,
    uint64_t after_queue_stages,
    uint64_t before_stages,
    uint32_t visibility_options)
{
    @autoreleasepool {
        id<MTL4CommandEncoder> enc = (__bridge id<MTL4CommandEncoder>)encoder;
        if (enc) {
            [enc barrierAfterQueueStages:(MTLStages)after_queue_stages
                            beforeStages:(MTLStages)before_stages
                       visibilityOptions:(MTL4VisibilityOptions)visibility_options];
        }
    }
}

void mt4_encoder_barrier_after_stages(
    Mt4Obj encoder,
    uint64_t after_stages,
    uint64_t before_queue_stages,
    uint32_t visibility_options)
{
    @autoreleasepool {
        id<MTL4CommandEncoder> enc = (__bridge id<MTL4CommandEncoder>)encoder;
        if (enc) {
            [enc barrierAfterStages:(MTLStages)after_stages
                  beforeQueueStages:(MTLStages)before_queue_stages
                  visibilityOptions:(MTL4VisibilityOptions)visibility_options];
        }
    }
}

void mt4_encoder_barrier_after_encoder_stages(
    Mt4Obj encoder,
    uint64_t after_encoder_stages,
    uint64_t before_encoder_stages,
    uint32_t visibility_options)
{
    @autoreleasepool {
        id<MTL4CommandEncoder> enc = (__bridge id<MTL4CommandEncoder>)encoder;
        if (enc) {
            [enc barrierAfterEncoderStages:(MTLStages)after_encoder_stages
                       beforeEncoderStages:(MTLStages)before_encoder_stages
                         visibilityOptions:(MTL4VisibilityOptions)visibility_options];
        }
    }
}

void mt4_encoder_update_fence(Mt4Obj encoder, Mt4Obj fence, uint64_t after_encoder_stages) {
    @autoreleasepool {
        id<MTL4CommandEncoder> enc = (__bridge id<MTL4CommandEncoder>)encoder;
        id<MTLFence> f = (__bridge id<MTLFence>)fence;
        if (enc && f) {
            [enc updateFence:f afterEncoderStages:(MTLStages)after_encoder_stages];
        }
    }
}

void mt4_encoder_wait_for_fence(Mt4Obj encoder, Mt4Obj fence, uint64_t before_encoder_stages) {
    @autoreleasepool {
        id<MTL4CommandEncoder> enc = (__bridge id<MTL4CommandEncoder>)encoder;
        id<MTLFence> f = (__bridge id<MTLFence>)fence;
        if (enc && f) {
            [enc waitForFence:f beforeEncoderStages:(MTLStages)before_encoder_stages];
        }
    }
}

void mt4_encoder_end_encoding(Mt4Obj encoder) {
    @autoreleasepool {
        id<MTL4CommandEncoder> enc = (__bridge id<MTL4CommandEncoder>)encoder;
        if (enc) [enc endEncoding];
    }
}

/* ========================================================================= */
/* MTL4ComputeCommandEncoder                                                 */
/* ========================================================================= */

uint64_t mt4_compute_encoder_stages(Mt4Obj encoder) {
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        return enc ? (uint64_t)[enc stages] : 0;
    }
}

void mt4_compute_encoder_set_pipeline_state(Mt4Obj encoder, Mt4Obj pso) {
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        id<MTLComputePipelineState> st = (__bridge id<MTLComputePipelineState>)pso;
        if (enc && st) [enc setComputePipelineState:st];
    }
}

void mt4_compute_encoder_set_argument_table(Mt4Obj encoder, Mt4Obj table) {
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        id<MTL4ArgumentTable> at = table ? (__bridge id<MTL4ArgumentTable>)table : nil;
        if (enc) [enc setArgumentTable:at];
    }
}

void mt4_compute_encoder_set_threadgroup_memory_length(Mt4Obj encoder, uint32_t length, uint32_t index) {
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        if (enc) [enc setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index];
    }
}

void mt4_compute_encoder_dispatch_threads(Mt4Obj encoder, Mt4Size threads_per_grid, Mt4Size threads_per_threadgroup) {
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        if (enc) {
            [enc dispatchThreads:MTLSizeMake(threads_per_grid.width, threads_per_grid.height, threads_per_grid.depth)
           threadsPerThreadgroup:MTLSizeMake(threads_per_threadgroup.width, threads_per_threadgroup.height, threads_per_threadgroup.depth)];
        }
    }
}

void mt4_compute_encoder_dispatch_threadgroups(Mt4Obj encoder, Mt4Size threadgroups_per_grid, Mt4Size threads_per_threadgroup) {
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        if (enc) {
            [enc dispatchThreadgroups:MTLSizeMake(threadgroups_per_grid.width, threadgroups_per_grid.height, threadgroups_per_grid.depth)
                threadsPerThreadgroup:MTLSizeMake(threads_per_threadgroup.width, threads_per_threadgroup.height, threads_per_threadgroup.depth)];
        }
    }
}

void mt4_compute_encoder_dispatch_threadgroups_indirect(Mt4Obj encoder, uint64_t indirect_gpu_addr, Mt4Size threads_per_threadgroup) {
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        if (enc) {
            [enc dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirect_gpu_addr
                                  threadsPerThreadgroup:MTLSizeMake(threads_per_threadgroup.width, threads_per_threadgroup.height, threads_per_threadgroup.depth)];
        }
    }
}

void mt4_compute_encoder_copy_buffer_to_buffer(
    Mt4Obj encoder,
    Mt4Obj src,
    uint64_t src_offset,
    Mt4Obj dst,
    uint64_t dst_offset,
    uint64_t size)
{
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst;
        if (enc && sb && db) {
            [enc copyFromBuffer:sb
                   sourceOffset:(NSUInteger)src_offset
                       toBuffer:db
              destinationOffset:(NSUInteger)dst_offset
                           size:(NSUInteger)size];
        }
    }
}

void mt4_compute_encoder_copy_buffer_to_texture(
    Mt4Obj encoder,
    Mt4Obj src_buf,
    uint64_t src_offset,
    uint32_t src_bytes_per_row,
    uint32_t src_bytes_per_image,
    Mt4Size src_size,
    Mt4Obj dst_tex,
    uint32_t dst_slice,
    uint32_t dst_level,
    Mt4Origin dst_origin)
{
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLTexture> dt = (__bridge id<MTLTexture>)dst_tex;
        if (enc && sb && dt) {
            [enc copyFromBuffer:sb
                   sourceOffset:(NSUInteger)src_offset
              sourceBytesPerRow:(NSUInteger)src_bytes_per_row
            sourceBytesPerImage:(NSUInteger)src_bytes_per_image
                     sourceSize:MTLSizeMake(src_size.width, src_size.height, src_size.depth)
                      toTexture:dt
               destinationSlice:(NSUInteger)dst_slice
               destinationLevel:(NSUInteger)dst_level
              destinationOrigin:MTLOriginMake(dst_origin.x, dst_origin.y, dst_origin.z)];
        }
    }
}

void mt4_compute_encoder_copy_buffer_to_texture_options(
    Mt4Obj encoder,
    Mt4Obj src_buf,
    uint64_t src_offset,
    uint32_t src_bytes_per_row,
    uint32_t src_bytes_per_image,
    Mt4Size src_size,
    Mt4Obj dst_tex,
    uint32_t dst_slice,
    uint32_t dst_level,
    Mt4Origin dst_origin,
    uint32_t blit_options)
{
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLTexture> dt = (__bridge id<MTLTexture>)dst_tex;
        if (enc && sb && dt) {
            [enc copyFromBuffer:sb
                   sourceOffset:(NSUInteger)src_offset
              sourceBytesPerRow:(NSUInteger)src_bytes_per_row
            sourceBytesPerImage:(NSUInteger)src_bytes_per_image
                     sourceSize:MTLSizeMake(src_size.width, src_size.height, src_size.depth)
                      toTexture:dt
               destinationSlice:(NSUInteger)dst_slice
               destinationLevel:(NSUInteger)dst_level
              destinationOrigin:MTLOriginMake(dst_origin.x, dst_origin.y, dst_origin.z)
                        options:(MTLBlitOption)blit_options];
        }
    }
}

void mt4_compute_encoder_copy_texture_to_buffer(
    Mt4Obj encoder,
    Mt4Obj src_tex,
    uint32_t src_slice,
    uint32_t src_level,
    Mt4Origin src_origin,
    Mt4Size src_size,
    Mt4Obj dst_buf,
    uint64_t dst_offset,
    uint32_t dst_bytes_per_row,
    uint32_t dst_bytes_per_image)
{
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        id<MTLTexture> st = (__bridge id<MTLTexture>)src_tex;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;
        if (enc && st && db) {
            [enc copyFromTexture:st
                     sourceSlice:(NSUInteger)src_slice
                     sourceLevel:(NSUInteger)src_level
                    sourceOrigin:MTLOriginMake(src_origin.x, src_origin.y, src_origin.z)
                      sourceSize:MTLSizeMake(src_size.width, src_size.height, src_size.depth)
                        toBuffer:db
               destinationOffset:(NSUInteger)dst_offset
          destinationBytesPerRow:(NSUInteger)dst_bytes_per_row
        destinationBytesPerImage:(NSUInteger)dst_bytes_per_image];
        }
    }
}

void mt4_compute_encoder_copy_texture_to_buffer_options(
    Mt4Obj encoder,
    Mt4Obj src_tex,
    uint32_t src_slice,
    uint32_t src_level,
    Mt4Origin src_origin,
    Mt4Size src_size,
    Mt4Obj dst_buf,
    uint64_t dst_offset,
    uint32_t dst_bytes_per_row,
    uint32_t dst_bytes_per_image,
    uint32_t blit_options)
{
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        id<MTLTexture> st = (__bridge id<MTLTexture>)src_tex;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;
        if (enc && st && db) {
            [enc copyFromTexture:st
                     sourceSlice:(NSUInteger)src_slice
                     sourceLevel:(NSUInteger)src_level
                    sourceOrigin:MTLOriginMake(src_origin.x, src_origin.y, src_origin.z)
                      sourceSize:MTLSizeMake(src_size.width, src_size.height, src_size.depth)
                        toBuffer:db
               destinationOffset:(NSUInteger)dst_offset
          destinationBytesPerRow:(NSUInteger)dst_bytes_per_row
        destinationBytesPerImage:(NSUInteger)dst_bytes_per_image
                         options:(MTLBlitOption)blit_options];
        }
    }
}

void mt4_compute_encoder_copy_texture_to_texture(
    Mt4Obj encoder,
    Mt4Obj src_tex,
    uint32_t src_slice,
    uint32_t src_level,
    Mt4Origin src_origin,
    Mt4Size src_size,
    Mt4Obj dst_tex,
    uint32_t dst_slice,
    uint32_t dst_level,
    Mt4Origin dst_origin)
{
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        id<MTLTexture> st = (__bridge id<MTLTexture>)src_tex;
        id<MTLTexture> dt = (__bridge id<MTLTexture>)dst_tex;
        if (enc && st && dt) {
            [enc copyFromTexture:st
                     sourceSlice:(NSUInteger)src_slice
                     sourceLevel:(NSUInteger)src_level
                    sourceOrigin:MTLOriginMake(src_origin.x, src_origin.y, src_origin.z)
                      sourceSize:MTLSizeMake(src_size.width, src_size.height, src_size.depth)
                       toTexture:dt
                destinationSlice:(NSUInteger)dst_slice
                destinationLevel:(NSUInteger)dst_level
               destinationOrigin:MTLOriginMake(dst_origin.x, dst_origin.y, dst_origin.z)];
        }
    }
}

void mt4_compute_encoder_fill_buffer(Mt4Obj encoder, Mt4Obj buffer, uint64_t offset, uint64_t length, uint8_t value) {
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        if (enc && buf && length > 0) {
            [enc fillBuffer:buf range:NSMakeRange((NSUInteger)offset, (NSUInteger)length) value:value];
        }
    }
}

void mt4_compute_encoder_write_timestamp(Mt4Obj encoder, uint32_t granularity, Mt4Obj counter_heap, uint32_t index) {
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
        id<MTL4CounterHeap> ch = (__bridge id<MTL4CounterHeap>)counter_heap;
        if (enc && ch) {
            [enc writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity
                                      intoHeap:ch
                                       atIndex:(NSUInteger)index];
        }
    }
}

/* ========================================================================= */
/* MTL4RenderCommandEncoder                                                  */
/* ========================================================================= */

void mt4_render_encoder_set_pipeline_state(Mt4Obj encoder, Mt4Obj pso) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        id<MTLRenderPipelineState> st = (__bridge id<MTLRenderPipelineState>)pso;
        if (enc && st) [enc setRenderPipelineState:st];
    }
}

void mt4_render_encoder_set_argument_table(Mt4Obj encoder, Mt4Obj table, uint32_t render_stages) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        id<MTL4ArgumentTable> at = table ? (__bridge id<MTL4ArgumentTable>)table : nil;
        if (enc) [enc setArgumentTable:at atStages:(MTLRenderStages)render_stages];
    }
}

void mt4_render_encoder_set_viewport(Mt4Obj encoder, Mt4Viewport vp) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) {
            MTLViewport mvp = {vp.origin_x, vp.origin_y, vp.width, vp.height, vp.z_near, vp.z_far};
            [enc setViewport:mvp];
        }
    }
}

void mt4_render_encoder_set_viewports(Mt4Obj encoder, const Mt4Viewport *vps, uint32_t count) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (!enc || !vps || count == 0) return;
        MTLViewport stack_vps[16];
        MTLViewport *buf = stack_vps;
        NSMutableData *heap = nil;
        if (count > 16) {
            heap = [NSMutableData dataWithLength:count * sizeof(MTLViewport)];
            buf = (MTLViewport *)[heap mutableBytes];
        }
        for (uint32_t i = 0; i < count; ++i) {
            buf[i] = (MTLViewport){vps[i].origin_x, vps[i].origin_y, vps[i].width, vps[i].height, vps[i].z_near, vps[i].z_far};
        }
        [enc setViewports:buf count:(NSUInteger)count];
    }
}

void mt4_render_encoder_set_scissor_rect(Mt4Obj encoder, Mt4ScissorRect rect) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) {
            MTLScissorRect mr = {(NSUInteger)rect.x, (NSUInteger)rect.y, (NSUInteger)rect.width, (NSUInteger)rect.height};
            [enc setScissorRect:mr];
        }
    }
}

void mt4_render_encoder_set_scissor_rects(Mt4Obj encoder, const Mt4ScissorRect *rects, uint32_t count) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (!enc || !rects || count == 0) return;
        MTLScissorRect stack_rects[16];
        MTLScissorRect *buf = stack_rects;
        NSMutableData *heap = nil;
        if (count > 16) {
            heap = [NSMutableData dataWithLength:count * sizeof(MTLScissorRect)];
            buf = (MTLScissorRect *)[heap mutableBytes];
        }
        for (uint32_t i = 0; i < count; ++i) {
            buf[i] = (MTLScissorRect){(NSUInteger)rects[i].x, (NSUInteger)rects[i].y, (NSUInteger)rects[i].width, (NSUInteger)rects[i].height};
        }
        [enc setScissorRects:buf count:(NSUInteger)count];
    }
}

void mt4_render_encoder_set_cull_mode(Mt4Obj encoder, uint32_t cull_mode) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) [enc setCullMode:(MTLCullMode)cull_mode];
    }
}

void mt4_render_encoder_set_front_facing_winding(Mt4Obj encoder, uint32_t winding) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) [enc setFrontFacingWinding:(MTLWinding)winding];
    }
}

void mt4_render_encoder_set_depth_clip_mode(Mt4Obj encoder, uint32_t mode) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) [enc setDepthClipMode:(MTLDepthClipMode)mode];
    }
}

void mt4_render_encoder_set_triangle_fill_mode(Mt4Obj encoder, uint32_t fill_mode) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) [enc setTriangleFillMode:(MTLTriangleFillMode)fill_mode];
    }
}

void mt4_render_encoder_set_depth_stencil_state(Mt4Obj encoder, Mt4Obj dss) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        id<MTLDepthStencilState> st = dss ? (__bridge id<MTLDepthStencilState>)dss : nil;
        if (enc) [enc setDepthStencilState:st];
    }
}

void mt4_render_encoder_set_stencil_reference_value(Mt4Obj encoder, uint32_t value) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) [enc setStencilReferenceValue:value];
    }
}

void mt4_render_encoder_set_blend_color(Mt4Obj encoder, float r, float g, float b, float a) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) [enc setBlendColorRed:r green:g blue:b alpha:a];
    }
}

void mt4_render_encoder_set_color_store_action(Mt4Obj encoder, uint32_t action, uint32_t index) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc && index < 8) [enc setColorStoreAction:(MTLStoreAction)action atIndex:(NSUInteger)index];
    }
}

void mt4_render_encoder_set_depth_store_action(Mt4Obj encoder, uint32_t action) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) [enc setDepthStoreAction:(MTLStoreAction)action];
    }
}

void mt4_render_encoder_set_stencil_store_action(Mt4Obj encoder, uint32_t action) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) [enc setStencilStoreAction:(MTLStoreAction)action];
    }
}

void mt4_render_encoder_set_visibility_result_mode(Mt4Obj encoder, uint32_t mode, uint64_t offset) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) [enc setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset];
    }
}

void mt4_render_encoder_draw_primitives(
    Mt4Obj encoder,
    uint32_t prim_type,
    uint32_t vertex_start,
    uint32_t vertex_count,
    uint32_t instance_count,
    uint32_t base_instance)
{
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) {
            [enc drawPrimitives:(MTLPrimitiveType)prim_type
                    vertexStart:(NSUInteger)vertex_start
                    vertexCount:(NSUInteger)vertex_count
                  instanceCount:(NSUInteger)instance_count
                   baseInstance:(NSUInteger)base_instance];
        }
    }
}

void mt4_render_encoder_draw_indexed_primitives(
    Mt4Obj encoder,
    uint32_t prim_type,
    uint32_t index_count,
    uint32_t index_type,
    uint64_t index_buf_gpu_addr,
    uint32_t index_buf_len,
    uint32_t instance_count,
    int32_t base_vertex,
    uint32_t base_instance)
{
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) {
            [enc drawIndexedPrimitives:(MTLPrimitiveType)prim_type
                            indexCount:(NSUInteger)index_count
                             indexType:(MTLIndexType)index_type
                           indexBuffer:(MTLGPUAddress)index_buf_gpu_addr
                     indexBufferLength:(NSUInteger)index_buf_len
                         instanceCount:(NSUInteger)instance_count
                            baseVertex:(NSInteger)base_vertex
                          baseInstance:(NSUInteger)base_instance];
        }
    }
}

void mt4_render_encoder_draw_primitives_indirect(Mt4Obj encoder, uint32_t prim_type, uint64_t indirect_gpu_addr) {
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) {
            [enc drawPrimitives:(MTLPrimitiveType)prim_type
                 indirectBuffer:(MTLGPUAddress)indirect_gpu_addr];
        }
    }
}

void mt4_render_encoder_draw_indexed_primitives_indirect(
    Mt4Obj encoder,
    uint32_t prim_type,
    uint32_t index_type,
    uint64_t index_buf_gpu_addr,
    uint32_t index_buf_len,
    uint64_t indirect_gpu_addr)
{
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        if (enc) {
            [enc drawIndexedPrimitives:(MTLPrimitiveType)prim_type
                             indexType:(MTLIndexType)index_type
                           indexBuffer:(MTLGPUAddress)index_buf_gpu_addr
                     indexBufferLength:(NSUInteger)index_buf_len
                        indirectBuffer:(MTLGPUAddress)indirect_gpu_addr];
        }
    }
}

void mt4_render_encoder_write_timestamp(
    Mt4Obj encoder,
    uint32_t granularity,
    uint32_t after_stage,
    Mt4Obj counter_heap,
    uint32_t index)
{
    @autoreleasepool {
        id<MTL4RenderCommandEncoder> enc = (__bridge id<MTL4RenderCommandEncoder>)encoder;
        id<MTL4CounterHeap> ch = (__bridge id<MTL4CounterHeap>)counter_heap;
        if (enc && ch) {
            [enc writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity
                                    afterStage:(MTLRenderStages)after_stage
                                      intoHeap:ch
                                       atIndex:(NSUInteger)index];
        }
    }
}

/* ========================================================================= */
/* MTL4Compiler, MTL4Archive, MTL4PipelineDataSetSerializer                  */
/* ========================================================================= */

Mt4Obj mt4_device_new_pipeline_data_set_serializer(Mt4Obj device, uint32_t config_flags) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev) return NULL;
        MTL4PipelineDataSetSerializerDescriptor *desc = [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
        desc.configuration = (MTL4PipelineDataSetSerializerConfiguration)config_flags;
        id<MTL4PipelineDataSetSerializer> ser = [dev newPipelineDataSetSerializerWithDescriptor:desc];
        return mt4_box(ser);
    }
}

bool mt4_pipeline_data_set_serializer_flush_to_file(
    Mt4Obj serializer,
    const char *path,
    char *err_buf,
    size_t err_cap)
{
    @autoreleasepool {
        id<MTL4PipelineDataSetSerializer> ser = (__bridge id<MTL4PipelineDataSetSerializer>)serializer;
        if (!ser || !path) return false;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        NSError *err = nil;
        BOOL ok = [ser serializeAsArchiveAndFlushToURL:url error:&err];
        if (!ok) {
            mt4_write_error(err, err_buf, err_cap);
            return false;
        }
        return true;
    }
}

Mt4Obj mt4_device_new_archive_with_file(Mt4Obj device, const char *path, char *err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev || !path) return NULL;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        NSError *err = nil;
        id<MTL4Archive> arch = [dev newArchiveWithURL:url error:&err];
        if (!arch) {
            mt4_write_error(err, err_buf, err_cap);
            return NULL;
        }
        return mt4_box(arch);
    }
}

Mt4Obj mt4_device_new_compiler(
    Mt4Obj device,
    Mt4Obj serializer_or_null,
    const char *label,
    char *err_buf,
    size_t err_cap)
{
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev) return NULL;
        MTL4CompilerDescriptor *desc = [[MTL4CompilerDescriptor alloc] init];
        if (label) {
            desc.label = [NSString stringWithUTF8String:label];
        }
        if (serializer_or_null) {
            desc.pipelineDataSetSerializer = (__bridge id<MTL4PipelineDataSetSerializer>)serializer_or_null;
        }
        NSError *err = nil;
        id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:desc error:&err];
        if (!compiler) {
            mt4_write_error(err, err_buf, err_cap);
            return NULL;
        }
        return mt4_box(compiler);
    }
}

Mt4Obj mt4_compiler_new_library_with_source(
    Mt4Obj compiler,
    const char *source,
    const char *name,
    char *err_buf,
    size_t err_cap)
{
    @autoreleasepool {
        id<MTL4Compiler> comp = (__bridge id<MTL4Compiler>)compiler;
        if (!comp || !source) return NULL;
        MTL4LibraryDescriptor *ld = [[MTL4LibraryDescriptor alloc] init];
        ld.source = [NSString stringWithUTF8String:source];
        if (strstr(source, "// MT4_PRECISE_MATH") != NULL) {
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            opts.mathMode = MTLMathModeSafe;
            ld.options = opts;
        }
        if (name) {
            ld.name = [NSString stringWithUTF8String:name];
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [comp newLibraryWithDescriptor:ld error:&err];
        if (!lib) {
            mt4_write_error(err, err_buf, err_cap);
            return NULL;
        }
        return mt4_box(lib);
    }
}

static MTL4CompilerTaskOptions *mt4_make_task_options(const Mt4Obj *lookup_archives, size_t archive_count) {
    if (!lookup_archives || archive_count == 0) {
        return nil;
    }
    NSMutableArray<id<MTL4Archive>> *arr = [NSMutableArray arrayWithCapacity:archive_count];
    for (size_t i = 0; i < archive_count; ++i) {
        if (lookup_archives[i]) {
            [arr addObject:(__bridge id<MTL4Archive>)lookup_archives[i]];
        }
    }
    if (arr.count == 0) {
        return nil;
    }
    MTL4CompilerTaskOptions *opts = [[MTL4CompilerTaskOptions alloc] init];
    opts.lookupArchives = arr;
    return opts;
}

Mt4Obj mt4_compiler_new_compute_pipeline(
    Mt4Obj compiler,
    Mt4Obj lib,
    const char *func_name,
    const Mt4Obj *lookup_archives,
    size_t archive_count,
    char *err_buf,
    size_t err_cap)
{
    @autoreleasepool {
        id<MTL4Compiler> comp = (__bridge id<MTL4Compiler>)compiler;
        id<MTLLibrary> ml = (__bridge id<MTLLibrary>)lib;
        if (!comp || !ml || !func_name) return NULL;

        MTL4LibraryFunctionDescriptor *fd = [[MTL4LibraryFunctionDescriptor alloc] init];
        fd.library = ml;
        fd.name = [NSString stringWithUTF8String:func_name];

        MTL4ComputePipelineDescriptor *pd = [[MTL4ComputePipelineDescriptor alloc] init];
        pd.computeFunctionDescriptor = fd;

        MTL4CompilerTaskOptions *opts = mt4_make_task_options(lookup_archives, archive_count);
        NSError *err = nil;
        @try {
            id<MTLComputePipelineState> pso = [comp newComputePipelineStateWithDescriptor:pd
                                                                    compilerTaskOptions:opts
                                                                                  error:&err];
            if (!pso) {
                mt4_write_error(err, err_buf, err_cap);
                return NULL;
            }
            return mt4_box(pso);
        } @catch (NSException *ex) {
            mt4_write_cstr([[ex reason] UTF8String], err_buf, err_cap);
            return NULL;
        }
    }
}

Mt4Obj mt4_compiler_new_render_pipeline(
    Mt4Obj compiler,
    const Mt4RenderPipelineDesc *desc,
    const Mt4Obj *lookup_archives,
    size_t archive_count,
    char *err_buf,
    size_t err_cap)
{
    @autoreleasepool {
        id<MTL4Compiler> comp = (__bridge id<MTL4Compiler>)compiler;
        if (!comp || !desc || !desc->vertex_library || !desc->vertex_function_name) {
            return NULL;
        }

        MTL4RenderPipelineDescriptor *rpd = [[MTL4RenderPipelineDescriptor alloc] init];
        if (desc->label) {
            rpd.label = [NSString stringWithUTF8String:desc->label];
        }

        MTL4LibraryFunctionDescriptor *vfd = [[MTL4LibraryFunctionDescriptor alloc] init];
        vfd.library = (__bridge id<MTLLibrary>)desc->vertex_library;
        vfd.name = [NSString stringWithUTF8String:desc->vertex_function_name];
        rpd.vertexFunctionDescriptor = vfd;

        if (desc->fragment_library && desc->fragment_function_name) {
            MTL4LibraryFunctionDescriptor *ffd = [[MTL4LibraryFunctionDescriptor alloc] init];
            ffd.library = (__bridge id<MTLLibrary>)desc->fragment_library;
            ffd.name = [NSString stringWithUTF8String:desc->fragment_function_name];
            rpd.fragmentFunctionDescriptor = ffd;
        }

        rpd.rasterizationEnabled = desc->rasterization_enabled;
        rpd.rasterSampleCount = (NSUInteger)(desc->raster_sample_count > 0 ? desc->raster_sample_count : 1);
        rpd.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)desc->input_primitive_topology;

        uint32_t ca_count = desc->color_attachment_count <= 8 ? desc->color_attachment_count : 8;
        for (uint32_t i = 0; i < ca_count; ++i) {
            const Mt4RenderColorAttachmentDesc *ca = &desc->color_attachments[i];
            MTL4RenderPipelineColorAttachmentDescriptor *dst = rpd.colorAttachments[i];
            dst.pixelFormat = (MTLPixelFormat)ca->pixel_format;
            dst.blendingState = ca->blending_enabled ? MTL4BlendStateEnabled : MTL4BlendStateDisabled;
            dst.sourceRGBBlendFactor = (MTLBlendFactor)ca->source_rgb_blend_factor;
            dst.destinationRGBBlendFactor = (MTLBlendFactor)ca->destination_rgb_blend_factor;
            dst.rgbBlendOperation = (MTLBlendOperation)ca->rgb_blend_operation;
            dst.sourceAlphaBlendFactor = (MTLBlendFactor)ca->source_alpha_blend_factor;
            dst.destinationAlphaBlendFactor = (MTLBlendFactor)ca->destination_alpha_blend_factor;
            dst.alphaBlendOperation = (MTLBlendOperation)ca->alpha_blend_operation;
            dst.writeMask = (MTLColorWriteMask)ca->write_mask;
        }

        if (desc->vertex_attribute_count > 0 || desc->vertex_layout_count > 0) {
            if (desc->vertex_attribute_count > 31) {
                if (err_buf && err_cap > 0) {
                    snprintf(err_buf, err_cap, "vertex_attribute_count %u exceeds Metal limit 31",
                             desc->vertex_attribute_count);
                }
                return NULL;
            }
            MTLVertexDescriptor *vd = [[MTLVertexDescriptor alloc] init];
            if (desc->vertex_attributes) {
                for (uint32_t i = 0; i < desc->vertex_attribute_count; ++i) {
                    const Mt4VertexAttributeDesc *attr = &desc->vertex_attributes[i];
                    if (attr->buffer_index >= 31) {
                        if (err_buf && err_cap > 0) {
                            snprintf(err_buf, err_cap,
                                     "vertex attribute %u buffer_index %u exceeds Metal limit 30",
                                     i, attr->buffer_index);
                        }
                        return NULL;
                    }
                    vd.attributes[i].format = (MTLVertexFormat)attr->format;
                    vd.attributes[i].offset = (NSUInteger)attr->offset;
                    vd.attributes[i].bufferIndex = (NSUInteger)attr->buffer_index;
                }
            }
            if (desc->vertex_layouts) {
                for (uint32_t i = 0; i < desc->vertex_layout_count; ++i) {
                    const Mt4VertexBufferLayoutDesc *lay = &desc->vertex_layouts[i];
                    if (lay->buffer_index >= 31) {
                        if (err_buf && err_cap > 0) {
                            snprintf(err_buf, err_cap,
                                     "vertex layout %u buffer_index %u exceeds Metal limit 30",
                                     i, lay->buffer_index);
                        }
                        return NULL;
                    }
                    MTLVertexBufferLayoutDescriptor *dlay = vd.layouts[lay->buffer_index];
                    dlay.stride = (lay->stride == UINT32_MAX)
                        ? MTLBufferLayoutStrideDynamic
                        : (NSUInteger)lay->stride;
                    dlay.stepFunction = (MTLVertexStepFunction)lay->step_function;
                    dlay.stepRate = (NSUInteger)(lay->step_rate > 0 ? lay->step_rate : 1);
                }
            }
            rpd.vertexDescriptor = vd;
        }

        MTL4CompilerTaskOptions *opts = mt4_make_task_options(lookup_archives, archive_count);
        NSError *err = nil;
        @try {
            id<MTLRenderPipelineState> pso = [comp newRenderPipelineStateWithDescriptor:rpd
                                                                  compilerTaskOptions:opts
                                                                                error:&err];
            if (!pso) {
                mt4_write_error(err, err_buf, err_cap);
                return NULL;
            }
            return mt4_box(pso);
        } @catch (NSException *ex) {
            mt4_write_cstr([[ex reason] UTF8String], err_buf, err_cap);
            return NULL;
        }
    }
}

/* ========================================================================= */
/* MTL4CounterHeap                                                           */
/* ========================================================================= */

Mt4Obj mt4_device_new_counter_heap(Mt4Obj device, uint32_t type, uint32_t count, char *err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev) return NULL;
        MTL4CounterHeapDescriptor *desc = [[MTL4CounterHeapDescriptor alloc] init];
        desc.type = (MTL4CounterHeapType)type;
        desc.count = (NSUInteger)count;
        NSError *err = nil;
        id<MTL4CounterHeap> heap = [dev newCounterHeapWithDescriptor:desc error:&err];
        if (!heap) {
            mt4_write_error(err, err_buf, err_cap);
            return NULL;
        }
        return mt4_box(heap);
    }
}

uint64_t mt4_device_size_of_counter_heap_entry(Mt4Obj device, uint32_t type) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        return dev ? (uint64_t)[dev sizeOfCounterHeapEntry:(MTL4CounterHeapType)type] : 0;
    }
}

size_t mt4_counter_heap_resolve_range(Mt4Obj heap, uint32_t start, uint32_t count, void *out_buf, size_t out_cap) {
    @autoreleasepool {
        id<MTL4CounterHeap> ch = (__bridge id<MTL4CounterHeap>)heap;
        if (!ch || count == 0) return 0;
        uint64_t heap_cnt = (uint64_t)[ch count];
        if ((uint64_t)start > heap_cnt || (uint64_t)count > heap_cnt - (uint64_t)start) return 0;
        NSData *data = [ch resolveCounterRange:NSMakeRange(start, count)];
        if (!data) return 0;
        size_t len = [data length];
        if (out_buf && out_cap > 0) {
            size_t copy_len = len < out_cap ? len : out_cap;
            memcpy(out_buf, [data bytes], copy_len);
        }
        return len;
    }
}

/* ========================================================================= */
/* CAMetalLayer & CAMetalDrawable                                            */
/* ========================================================================= */

void mt4_metal_layer_configure(
    void *ca_metal_layer,
    Mt4Obj device,
    uint32_t pixel_format,
    uint32_t width,
    uint32_t height,
    bool framebuffer_only,
    bool display_sync)
{
    @autoreleasepool {
        CAMetalLayer *layer = (__bridge CAMetalLayer *)ca_metal_layer;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!layer || !dev) return;
        layer.device = dev;
        layer.pixelFormat = (MTLPixelFormat)pixel_format;
        layer.drawableSize = CGSizeMake((CGFloat)width, (CGFloat)height);
        layer.framebufferOnly = framebuffer_only;
        layer.displaySyncEnabled = display_sync;
    }
}

Mt4Obj mt4_metal_layer_next_drawable(void *ca_metal_layer) {
    @autoreleasepool {
        CAMetalLayer *layer = (__bridge CAMetalLayer *)ca_metal_layer;
        if (!layer) return NULL;
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        return mt4_box(drawable);
    }
}

Mt4Obj mt4_metal_layer_residency_set(void *ca_metal_layer) {
    @autoreleasepool {
        CAMetalLayer *layer = (__bridge CAMetalLayer *)ca_metal_layer;
        if (!layer) return NULL;
        id<MTLResidencySet> rs = [layer residencySet];
        return mt4_box(rs);
    }
}

Mt4Obj mt4_drawable_texture(Mt4Obj drawable) {
    @autoreleasepool {
        id<CAMetalDrawable> d = (__bridge id<CAMetalDrawable>)drawable;
        if (!d) return NULL;
        return mt4_box([d texture]);
    }
}

void mt4_drawable_present(Mt4Obj drawable) {
    @autoreleasepool {
        id<CAMetalDrawable> d = (__bridge id<CAMetalDrawable>)drawable;
        if (d) [d present];
    }
}
