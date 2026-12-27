#ifndef MT4_BENCH_M3_BASELINE_H
#define MT4_BENCH_M3_BASELINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct M3Context M3Context;

typedef struct M3HostInfo {
    uint32_t ncpu;
    uint32_t active_cpus;
    double load_1m;
    double load_5m;
    double load_15m;
    int32_t thermal_state;
} M3HostInfo;

typedef struct M3FrameTiming {
    uint64_t cpu_encode_ns;
    uint64_t gpu_submit_wait_ns;
    uint64_t total_ns;
    double gpu_hw_ms;
} M3FrameTiming;

typedef struct M3PassParams {
    uint32_t lane;
    uint32_t pass_idx;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t width;
    uint32_t height;
    uint32_t _pad0;
    uint32_t _pad1;
} M3PassParams;

void m3_query_host_info(M3HostInfo *out_info);

void m3_mach_timebase(uint32_t *out_numer, uint32_t *out_denom);

M3Context *m3_context_create(
    const char *msl_source,
    uint32_t width,
    uint32_t height,
    uint32_t max_lanes,
    uint32_t max_passes,
    char *err_buf,
    size_t err_cap);

void m3_context_destroy(M3Context *ctx);

bool m3_run_frame(
    M3Context *ctx,
    uint64_t seed,
    uint32_t passes,
    uint32_t lanes,
    bool record_hw_timestamps,
    M3FrameTiming *out_timing,
    char *err_buf,
    size_t err_cap);

const uint8_t *m3_readback_lane(
    const M3Context *ctx,
    uint32_t lane,
    size_t *out_len);

uint32_t m3_transient_storage_mode(const M3Context *ctx);

#ifdef __cplusplus
}
#endif

#endif /* MT4_BENCH_M3_BASELINE_H */
