use std::process::ExitCode;

use mt4_bench::{run_ab_benchmark, BenchConfig};

fn parse_args() -> Result<BenchConfig, String> {
    let mut cfg = BenchConfig::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--runs" => {
                let v = args.next().ok_or("--runs requires a value")?;
                cfg.runs = v.parse().map_err(|_| format!("invalid --runs: {v}"))?;
            }
            "--warmup" => {
                let v = args.next().ok_or("--warmup requires a value")?;
                cfg.warmup = v.parse().map_err(|_| format!("invalid --warmup: {v}"))?;
            }
            "--passes" => {
                let v = args.next().ok_or("--passes requires a value")?;
                cfg.passes = v.parse().map_err(|_| format!("invalid --passes: {v}"))?;
            }
            "--threads" => {
                let v = args.next().ok_or("--threads requires a value")?;
                cfg.threads = v.parse().map_err(|_| format!("invalid --threads: {v}"))?;
            }
            "--size" => {
                let v = args.next().ok_or("--size requires a value")?;
                let dim: u32 = v.parse().map_err(|_| format!("invalid --size: {v}"))?;
                cfg.width = dim;
                cfg.height = dim;
            }
            "--profile-breakdown" => {
                cfg.profile_breakdown = true;
            }
            "--no-profile-breakdown" => {
                cfg.profile_breakdown = false;
            }
            "-h" | "--help" => {
                println!(
                    concat!(
                        "Usage: mt4-bench [--runs N] [--warmup W] [--passes P] [--threads T] [--size D] [--profile-breakdown | --no-profile-breakdown]\n\n",
                        "Options:\n",
                        "  --profile-breakdown     Measure a separate non-reported HW-timestamp frame & limiter (default: enabled)\n",
                        "  --no-profile-breakdown  Disable the non-reported HW-timestamp profiler frame"
                    )
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(cfg)
}

fn main() -> ExitCode {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("argument error: {e}");
            return ExitCode::from(2);
        }
    };

    match run_ab_benchmark(cfg) {
        Ok(report) => {
            print!("{}", report.format_report());
            if report.error_count > 0 || !report.seed_sensitivity_verified {
                eprintln!(
                    "FAIL: parity/execution check failed (error_count={}, seed_sensitivity_verified={})",
                    report.error_count, report.seed_sensitivity_verified
                );
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("benchmark error: {e}");
            ExitCode::from(1)
        }
    }
}
