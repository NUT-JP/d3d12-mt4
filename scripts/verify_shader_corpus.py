#!/usr/bin/env python3
"""Run batch real-shader corpus validation (naga WGSL + optional xcrun metal)."""

import argparse
import os
import subprocess
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def main() -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(description="Validate DXBC/DXIL shader corpora")
    parser.add_argument(
        "--pe-exe",
        action="append",
        default=[],
        help="External PE binary containing DXBC/DXIL containers (defaults to $VKD3D_D3D12_EXE if set)",
    )
    parser.add_argument(
        "--dir",
        action="append",
        default=[],
        help="Directory to scan recursively for .dxbc/.dxil/.cso/.bin shaders",
    )
    parser.add_argument(
        "--verify-metal",
        action="store_true",
        help="Compile emitted MSL 3.1/4 shaders with xcrun metal -Werror",
    )
    parser.add_argument("--json-out", help="Write summary JSON to this path")
    args = parser.parse_args()

    pe_exes = list(args.pe_exe)
    if not pe_exes:
        env_exe = os.environ.get("VKD3D_D3D12_EXE", "")
        default_exe = Path("/Users/asakura/project/MacGaming/vkd3d-proton/build-tests/d3d12.exe")
        if env_exe and Path(env_exe).is_file():
            pe_exes.append(env_exe)
        elif default_exe.is_file():
            pe_exes.append(str(default_exe))

    dirs = list(args.dir)
    if not dirs:
        fixtures = root / "crates/mt4-shader/tests/fixtures"
        if fixtures.is_dir():
            dirs.append(str(fixtures))

    cmd = [
        "cargo",
        "run",
        "--release",
        "-p",
        "mt4-playground-wasm",
        "--example",
        "corpus_validate",
        "--",
    ]
    for p in pe_exes:
        cmd += ["--pe-exe", p]
    for d in dirs:
        cmd += ["--dir", d]
    if args.verify_metal:
        cmd.append("--verify-metal")
    if args.json_out:
        cmd += ["--json-out", args.json_out]

    return subprocess.run(cmd, cwd=root).returncode


if __name__ == "__main__":
    raise SystemExit(main())
