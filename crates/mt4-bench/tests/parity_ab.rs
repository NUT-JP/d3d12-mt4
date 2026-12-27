use mt4_bench::{check_parity, run_ab_benchmark, BenchConfig, M3Context, M4Context};
use mt4_hal::Mt4StorageMode;

#[test]
fn metal4_vs_metal3_byte_for_byte_parity_across_seeds() {
    let width = 128;
    let height = 128;
    let lanes = 4;
    let passes = 16;

    let mut m4 = M4Context::new(width, height, lanes, passes).expect("M4Context");
    let mut m3 = M3Context::new(width, height, lanes, passes).expect("M3Context");

    assert_eq!(
        m4.transient_storage_mode(),
        Mt4StorageMode::Memoryless,
        "M4 transient_tex must use Memoryless storage mode"
    );
    assert_eq!(
        m3.transient_storage_mode(),
        Some(Mt4StorageMode::Memoryless),
        "M3 transient_tex must use Memoryless storage mode for apples-to-apples TBDR parity"
    );

    let mut prev_checksum = None;
    for seed in [1u64, 0x1234_5678, 0xdead_beef_cafe_babe] {
        m4.run_frame(seed, passes, lanes, false)
            .expect("M4 frame");
        m3.run_frame(seed, passes, lanes, false)
            .expect("M3 frame");

        let (bad_lanes, bad_bytes, checksum) = check_parity(&m4, &m3, lanes);
        assert_eq!(
            bad_lanes, 0,
            "Metal 4 vs Metal 3 parity mismatch: {bad_lanes} lanes ({bad_bytes} bytes)"
        );
        assert_eq!(bad_bytes, 0);
        if let Some(prev) = prev_checksum {
            assert_ne!(
                checksum, prev,
                "output checksum did not change with seed {seed:#x} -> GPU work may not have run"
            );
        }
        prev_checksum = Some(checksum);
    }
}

#[test]
fn metal4_vs_metal3_ab_benchmark_suite_passes() {
    let default_cfg = BenchConfig::default();
    assert!(
        default_cfg.profile_breakdown,
        "BenchConfig::default() must enable non-reported profile_breakdown by default"
    );

    let cfg = BenchConfig {
        runs: 5,
        warmup: 1,
        passes: 16,
        threads: 4,
        width: 128,
        height: 128,
        base_seed: 0x4245_4e43_4832_3036,
        ..default_cfg
    };
    let report = run_ab_benchmark(cfg).expect("run_ab_benchmark");
    assert_eq!(report.error_count, 0, "parity errors detected");
    assert_eq!(report.mismatch_bytes_total, 0);
    assert!(report.seed_sensitivity_verified);
    assert!(report.m4.total.median_ms > 0.0);
    assert!(report.m3.total.median_ms > 0.0);
    assert!(report.profile_breakdown.is_some());
    let formatted = report.format_report();
    assert!(formatted.contains("Non-Reported Profiler Breakdown (hardware timestamps):"));
    assert!(formatted.contains("Limiter:"));
    eprintln!("{formatted}");
}

#[test]
fn profile_breakdown_can_be_disabled() {
    let cfg = BenchConfig {
        runs: 1,
        warmup: 0,
        passes: 4,
        threads: 2,
        width: 64,
        height: 64,
        profile_breakdown: false,
        base_seed: 0x1122_3344_5566_7788,
    };
    let report = run_ab_benchmark(cfg).expect("run_ab_benchmark");
    assert_eq!(report.error_count, 0);
    assert!(report.seed_sensitivity_verified);
    assert!(report.profile_breakdown.is_none());
    let formatted = report.format_report();
    assert!(formatted.contains("Non-Reported Profiler Breakdown: disabled"));
}
