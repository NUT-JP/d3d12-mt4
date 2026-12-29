#!/usr/bin/env python3
"""Run external vkd3d-proton d3d12.exe conformance tests against d3d12-mt4 under isolated Wine 12."""

import argparse
import concurrent.futures
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

CORE_PATTERNS = [
    r"^test_create_device$",
    r"^test_node_count$",
    r"^test_check_feature_support$",
    r"^test_format_support$",
    r"^test_create_command_allocator$",
    r"^test_create_command_list$",
    r"^test_create_command_queue$",
    r"^test_create_command_signature$",
    r"^test_create_committed_resource$",
    r"^test_create_heap$",
    r"^test_create_placed_resource$",
    r"^test_create_descriptor_heap$",
    r"^test_create_sampler$",
    r"^test_create_root_signature$",
    r"^test_create_compute_pipeline_state$",
    r"^test_create_graphics_pipeline_state$",
    r"^test_create_fence$",
    r"^test_reset_command_allocator$",
    r"^test_cpu_signal_fence$",
    r"^test_gpu_signal_fence$",
    r"^test_fence_values$",
    r"^test_clear_render_target_view$",
    r"^test_clear_depth_stencil_view$",
    r"^test_set_render_targets$",
    r"^test_draw_instanced$",
    r"^test_draw_indexed_instanced$",
    r"^test_draw_no_descriptor_bindings$",
    r"^test_multiple_render_targets$",
    r"^test_gpu_virtual_address$",
    r"^test_scissor$",
    r"^test_map_resource$",
    r"^test_map_placed_resources$",
    r"^test_root_constants$",
    r"^test_cs_constant_buffer$",
    r"^test_copy_buffer_region$",
    r"^test_copy_texture_region$",
    r"^test_copy_resource$",
    r"^test_texture_resource_barriers$",
    r"^test_query_heap$",
    r"^test_timestamp_query$",
    r"^test_occlusion_query$",
    r"^test_execute_indirect",
    r"^test_enhanced_barrier",
]


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def find_default_irconv(tmp_dir: Path) -> str | None:
    env_path = os.environ.get("MT4_IRCONVERTER_PATH")
    if env_path and os.path.isfile(env_path):
        return env_path
    zip_env = os.environ.get("MT4_D3DMETAL_ZIP")
    if zip_env and os.path.isfile(zip_env):
        extract_dir = tmp_dir / "d3dmetal"
        extract_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["unzip", "-q", zip_env, "-d", str(extract_dir)], check=True)
        cand = extract_dir / "D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
        if cand.is_file():
            return str(cand)
    return None


def classify_output(rc: int, out: str) -> tuple[str, str]:
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    fail_lines = [ln for ln in lines if "Test failed:" in ln or "failed:" in ln.lower()]
    skip_lines = [ln for ln in lines if "Test skipped:" in ln or "skipped:" in ln.lower()]
    summary_re = re.compile(
        r"(\d+)\s+tests executed \((\d+)\s+marked as todo,\s*(\d+)\s+as todo failures?,\s*(\d+)\s+failures?\)"
    )
    m = None
    for ln in reversed(lines):
        m = summary_re.search(ln)
        if m:
            break

    if rc == 0:
        if m:
            executed, _todo, _todo_fail, failures = map(int, m.groups())
            if failures > 0:
                return "FAIL", fail_lines[0] if fail_lines else m.group(0)
            if executed == 0 and skip_lines:
                return "SKIP", skip_lines[0]
            return "PASS", m.group(0)
        if skip_lines and not fail_lines:
            return "SKIP", skip_lines[0]
        return "PASS", lines[-1] if lines else "exit 0"

    if m:
        executed, _todo, _todo_fail, failures = map(int, m.groups())
        if failures > 0:
            return "FAIL", fail_lines[0] if fail_lines else m.group(0)
    if fail_lines:
        return "FAIL", fail_lines[0]
    tail = lines[-1] if lines else f"exit {rc}"
    return "CRASH", f"rc={rc}: {tail[:160]}"


def run_one_test(
    wine_bin: Path,
    vkd3d_exe: Path,
    base_env: dict[str, str],
    name: str,
    timeout: float,
    verbose: bool = False,
) -> dict:
    env = base_env.copy()
    env["VKD3D_TEST_MATCH"] = name
    ts = time.monotonic()
    combined = ""
    try:
        p = subprocess.run(
            [str(wine_bin), str(vkd3d_exe)],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        combined = (p.stdout or "") + "\n" + (p.stderr or "")
        status, detail = classify_output(p.returncode, combined)
        rc = p.returncode
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        combined = out + "\n" + err
        status = "TIMEOUT"
        rc = -1
        detail = f"exceeded {timeout:.1f}s"
    elapsed = time.monotonic() - ts
    if verbose:
        sys.stderr.write(f"--- verbose output: {name} ({status}) ---\n{combined}\n--- end {name} ---\n")
    return {
        "name": name,
        "status": status,
        "rc": rc,
        "elapsed_s": round(elapsed, 3),
        "detail": detail,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run vkd3d-proton d3d12.exe tests on d3d12-mt4")
    parser.add_argument(
        "--vkd3d-exe",
        default=os.environ.get(
            "VKD3D_D3D12_EXE",
            str(repo_root().parent / "vkd3d-proton/build-tests/d3d12.exe"),
        ),
        help="Path to compiled vkd3d-proton d3d12.exe (or set VKD3D_D3D12_EXE)",
    )
    parser.add_argument(
        "--wine-src",
        default=os.environ.get("MT4_WINE_DIR") or os.environ.get("WINE_DIR") or "",
        help="Source Wine 12 ARM64EC tree to APFS-clone into an isolated temp directory (or set MT4_WINE_DIR / WINE_DIR)",
    )
    parser.add_argument(
        "--suite",
        choices=["core", "all"],
        default="core",
        help="core = curated Phase 1-3 subset, all = every non-stress test in d3d12.exe",
    )
    parser.add_argument("--filter", default=None, help="Optional regex filter on test names")
    parser.add_argument("--timeout", type=float, default=15.0, help="Per-test timeout seconds")
    parser.add_argument("--limit", type=int, default=0, help="Max number of tests to run (0=unlimited)")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel Wine prefix shards (default: 1)")
    parser.add_argument("--json-out", default=None, help="Optional path to save full JSON report")
    parser.add_argument("--verbose", action="store_true", help="Print full test stdout/stderr")
    parser.add_argument(
        "--via",
        choices=["direct", "auto", "tmux", "ghostty", "terminal"],
        default=os.environ.get("MT4_VKD3D_VIA", "direct"),
        help="Execution route: direct (in-process) or detached via run_via_terminal.py (default: direct or MT4_VKD3D_VIA)",
    )
    parser.add_argument(
        "--tmux-session",
        default=os.environ.get("MT4_TMUX_SESSION", "mt4-wine"),
        help="Target tmux session when --via is tmux or auto (default: mt4-wine)",
    )
    parser.add_argument(
        "--reuse-clone",
        default=os.environ.get("MT4_WINE_CLONE_DIR", ""),
        help="Optional stable directory to reuse the APFS-cloned Wine tree across runs (or set MT4_WINE_CLONE_DIR)",
    )
    args = parser.parse_args()

    if args.via != "direct":
        offload_script = Path(__file__).resolve().parent / "run_via_terminal.py"
        child_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--via",
            "direct",
            "--vkd3d-exe",
            str(Path(args.vkd3d_exe).resolve()),
            "--wine-src",
            str(Path(args.wine_src).resolve()) if args.wine_src else "",
            "--suite",
            args.suite,
            "--timeout",
            str(args.timeout),
            "--limit",
            str(args.limit),
            "--jobs",
            str(args.jobs),
        ]
        if args.filter:
            child_cmd.extend(["--filter", args.filter])
        if args.json_out:
            child_cmd.extend(["--json-out", str(Path(args.json_out).resolve())])
        if args.verbose:
            child_cmd.append("--verbose")
        if args.reuse_clone:
            child_cmd.extend(["--reuse-clone", str(Path(args.reuse_clone).resolve())])
        res = subprocess.run(
            [
                sys.executable,
                str(offload_script),
                "--backend",
                args.via,
                "--tmux-session",
                args.tmux_session,
                "--cwd",
                str(repo_root()),
                "--",
                *child_cmd,
            ],
            check=False,
        )
        return res.returncode

    vkd3d_exe = Path(args.vkd3d_exe).resolve()
    if not vkd3d_exe.is_file():
        print(f"ERROR: vkd3d-proton d3d12.exe not found at {vkd3d_exe}", file=sys.stderr)
        return 2

    root = repo_root()
    pe_win = root / "pe/build/aarch64-windows"
    pe_unix = root / "pe/build/aarch64-unix"
    for f in [pe_win / "d3d12.dll", pe_win / "dxgi.dll", pe_win / "d3d12mt4.dll", pe_unix / "d3d12mt4.so"]:
        if not f.is_file():
            print(f"ERROR: missing built artifact {f}; run `make -C pe` first", file=sys.stderr)
            return 2

    if not args.wine_src or not Path(args.wine_src).is_dir():
        print(
            "ERROR: Wine source tree not specified or missing; pass --wine-src /path/to/wine or set MT4_WINE_DIR",
            file=sys.stderr,
        )
        return 2

    jobs = max(1, args.jobs)
    wine_src_resolved = Path(args.wine_src).resolve()
    wine_app = wine_src_resolved / "lib/wine/aarch64-unix/wine.app"
    tmp_dir = Path(tempfile.mkdtemp(prefix="d3d12-mt4-vkd3d-"))
    prefix_dir = tmp_dir / "prefix"
    shard_prefixes: list[Path] = []
    clone_lock_fh = None

    if args.reuse_clone:
        reuse_root = Path(args.reuse_clone).resolve()
        reuse_root.mkdir(parents=True, exist_ok=True)
        wine_tree = reuse_root / "wine"
        meta_path = reuse_root / ".mt4_clone_meta.json"
        lock_path = reuse_root / ".mt4_clone.lock"
        clone_lock_fh = open(lock_path, "w", encoding="utf-8")
    else:
        wine_tree = tmp_dir / "wine"
        meta_path = None

    wine_bin = wine_tree / "bin/wine"
    wineserver_bin = wine_tree / "bin/wineserver"

    try:
        if args.reuse_clone and clone_lock_fh is not None and meta_path is not None:
            fcntl.flock(clone_lock_fh, fcntl.LOCK_EX)
            src_mtime = wine_app.stat().st_mtime_ns if wine_app.exists() else wine_src_resolved.stat().st_mtime_ns
            expected_meta = {"wine_src": str(wine_src_resolved), "src_mtime_ns": src_mtime}
            cur_meta = None
            if meta_path.is_file():
                try:
                    cur_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    cur_meta = None
            if cur_meta != expected_meta or not wine_bin.is_file():
                if wine_tree.exists():
                    shutil.rmtree(wine_tree)
                subprocess.run(["cp", "-Rcp", str(wine_src_resolved), str(wine_tree)], check=True)
                meta_path.write_text(json.dumps(expected_meta), encoding="utf-8")
            for dll in ("d3d12.dll", "dxgi.dll", "d3d12mt4.dll"):
                shutil.copy2(pe_win / dll, wine_tree / "lib/wine/aarch64-windows" / dll)
            shutil.copy2(pe_unix / "d3d12mt4.so", wine_tree / "lib/wine/aarch64-unix/d3d12mt4.so")
            fcntl.flock(clone_lock_fh, fcntl.LOCK_SH)
        else:
            subprocess.run(["cp", "-Rcp", str(wine_src_resolved), str(wine_tree)], check=True)
            for dll in ("d3d12.dll", "dxgi.dll", "d3d12mt4.dll"):
                shutil.copy2(pe_win / dll, wine_tree / "lib/wine/aarch64-windows" / dll)
            shutil.copy2(pe_unix / "d3d12mt4.so", wine_tree / "lib/wine/aarch64-unix/d3d12mt4.so")

        irconv = find_default_irconv(tmp_dir)
        base_env = os.environ.copy()
        base_env["WINEPREFIX"] = str(prefix_dir)
        base_env["WINEDEBUG"] = "-all"
        base_env["WINEDLLOVERRIDES"] = "d3d12,dxgi,d3d12mt4=b;winedbg.exe=d"
        if irconv:
            base_env["MT4_IRCONVERTER_PATH"] = irconv

        subprocess.run(
            [str(wine_tree / "bin/wineboot"), "--init"],
            env=base_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        subprocess.run(
            [
                str(wine_bin),
                "reg",
                "add",
                r"HKLM\Software\Microsoft\Wow64\amd64",
                "/ve",
                "/t",
                "REG_SZ",
                "/d",
                "libcrossarchitecture.dll",
                "/f",
                "/reg:64",
            ],
            env=base_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        # Route unhandled exceptions in Wine to an immediate exit so faulting tests report CRASH/FAIL in <1s instead of hanging winedbg.
        for reg_args in [
            [r"HKCU\Software\Wine\WineDbg", "/v", "ShowCrashDialog", "/t", "REG_DWORD", "/d", "0", "/f"],
            [r"HKLM\Software\Microsoft\Windows NT\CurrentVersion\AeDebug", "/v", "Auto", "/t", "REG_SZ", "/d", "1", "/f", "/reg:64"],
            [r"HKLM\Software\Microsoft\Windows NT\CurrentVersion\AeDebug", "/v", "Debugger", "/t", "REG_SZ", "/d", r"C:\windows\system32\cmd.exe /c exit 1", "/f", "/reg:64"],
        ]:
            subprocess.run(
                [str(wine_bin), "reg", "add", *reg_args],
                env=base_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

        list_proc = subprocess.run(
            [str(wine_bin), str(vkd3d_exe), "--list-tests"],
            env=base_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        all_tests = [
            ln.strip()
            for ln in list_proc.stdout.splitlines()
            if ln.strip().startswith("test_")
        ]
        if not all_tests:
            print("ERROR: failed to list tests from d3d12.exe", file=sys.stderr)
            print(list_proc.stdout[-500:], list_proc.stderr[-500:], file=sys.stderr)
            return 2

        if args.filter:
            rx = re.compile(args.filter)
            selected = [t for t in all_tests if rx.search(t)]
        elif args.suite == "core":
            rxs = [re.compile(p) for p in CORE_PATTERNS]
            selected = [t for t in all_tests if any(r.search(t) for r in rxs)]
        else:
            selected = [t for t in all_tests if "stress" not in t]

        if args.limit > 0:
            selected = selected[: args.limit]

        print(
            f"vkd3d-proton total={len(all_tests)}, selected={len(selected)} "
            f"(suite={args.suite}, jobs={jobs}, irconv={'yes' if irconv else 'no'})"
        )

        counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "CRASH": 0, "TIMEOUT": 0}
        results: list[dict] = []
        t0 = time.monotonic()

        if jobs == 1:
            for idx, name in enumerate(selected, 1):
                r = run_one_test(wine_bin, vkd3d_exe, base_env, name, args.timeout, args.verbose)
                counts[r["status"]] += 1
                results.append(r)
                print(
                    f"[{idx:3d}/{len(selected):3d}] {r['status']:7s} {r['elapsed_s']:5.2f}s  "
                    f"{name}  -- {r['detail'][:100]}"
                )
                sys.stdout.flush()
        else:
            subprocess.run([str(wineserver_bin), "-k"], env=base_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run([str(wineserver_bin), "-w"], env=base_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            shards: list[list[str]] = [[] for _ in range(jobs)]
            for i, name in enumerate(selected):
                shards[i % jobs].append(name)
            for wid in range(jobs):
                sp = tmp_dir / f"prefix_{wid}"
                subprocess.run(["cp", "-Rcp", str(prefix_dir), str(sp)], check=True)
                shard_prefixes.append(sp)

            lock = threading.Lock()
            done_n = [0]

            def worker(wid: int, items: list[str]) -> list[dict]:
                w_env = base_env.copy()
                w_env["WINEPREFIX"] = str(shard_prefixes[wid])
                # Keep wineserver persistent per shard and warm up wine services before timed tests.
                subprocess.Popen(
                    [str(wineserver_bin), "-p120"],
                    env=w_env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
                subprocess.run(
                    [str(wine_bin), "cmd", "/c", "exit", "0"],
                    env=w_env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                    check=False,
                )
                out = []
                for name in items:
                    r = run_one_test(wine_bin, vkd3d_exe, w_env, name, args.timeout, args.verbose)
                    out.append(r)
                    with lock:
                        done_n[0] += 1
                        counts[r["status"]] += 1
                        print(
                            f"[{done_n[0]:3d}/{len(selected):3d}] {r['status']:7s} {r['elapsed_s']:5.2f}s  "
                            f"{name}  -- {r['detail'][:100]}"
                        )
                        sys.stdout.flush()
                subprocess.run([str(wineserver_bin), "-k"], env=w_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return out

            with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
                futs = [ex.submit(worker, wid, shards[wid]) for wid in range(jobs)]
                for f in futs:
                    results.extend(f.result())
            order = {name: i for i, name in enumerate(selected)}
            results.sort(key=lambda r: order[r["name"]])

        total_s = time.monotonic() - t0
        print("\n=== SUMMARY ===")
        print(
            f"Total: {len(selected)} | PASS={counts['PASS']} FAIL={counts['FAIL']} "
            f"SKIP={counts['SKIP']} CRASH={counts['CRASH']} TIMEOUT={counts['TIMEOUT']} "
            f"| elapsed={total_s:.1f}s"
        )

        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "total_available": len(all_tests),
                        "selected": len(selected),
                        "suite": args.suite,
                        "jobs": jobs,
                        "counts": counts,
                        "elapsed_s": round(total_s, 2),
                        "results": results,
                    },
                    f,
                    indent=2,
                )

        if wine_app.exists():
            subprocess.run(["codesign", "--verify", "--deep", "--strict", str(wine_app)], check=True)
            print("wine.app codesign: OK")

        return 0
    finally:
        if wineserver_bin.exists():
            for pfx in [prefix_dir, *shard_prefixes]:
                subprocess.run(
                    [str(wineserver_bin), "-k"],
                    env={"WINEPREFIX": str(pfx), "PATH": os.environ.get("PATH", "")},
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if clone_lock_fh is not None:
            try:
                fcntl.flock(clone_lock_fh, fcntl.LOCK_UN)
            finally:
                clone_lock_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
