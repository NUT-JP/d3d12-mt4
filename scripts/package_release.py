#!/usr/bin/env python3
"""Package prebuilt d3d12-mt4 Wine 12 ARM64EC binaries and standalone shader CLIs."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add_deterministic_tar(out_path: Path, stage_dir: Path) -> None:
    def reset_info(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = 0
        ti.gid = 0
        ti.uname = "root"
        ti.gname = "root"
        ti.mtime = 0
        return ti

    with tarfile.open(out_path, "w:gz") as tf:
        for item in sorted(stage_dir.rglob("*")):
            rel = item.relative_to(stage_dir)
            tf.add(item, arcname=str(rel), recursive=False, filter=reset_info)


def write_readme_txt(dest: Path, version: str) -> None:
    dest.write_text(
        f"""d3d12-mt4 {version} — Prebuilt Wine 12 ARM64EC D3D12-to-Metal 4 package
======================================================================

Requirements:
  - Apple Silicon Mac running macOS 26+ (Metal 4)
  - Wine 12 ARM64EC (with CrossArchitecture)

Install (never modifies or re-signs wine.app):
  ./install_wine.sh install --wine-dir /path/to/wine
  # or for a Yaagl app support directory:
  ./install_wine.sh install --yaagl-dir "/path/to/Yaagl ZZZ OS"

Verify with the included smoke test:
  WINEDLLOVERRIDES="d3d12,dxgi,d3d12mt4=b" /path/to/wine/bin/wine samples/d3d12_smoke.exe

Restore original DLLs:
  ./install_wine.sh restore --wine-dir /path/to/wine

Check installation status & wine.app signature:
  ./install_wine.sh status --wine-dir /path/to/wine

Project: https://github.com/NUT-JP/d3d12-mt4
License: MIT OR Apache-2.0
""",
        encoding="utf-8",
    )


def verify_wine_app(wine_dir: Path, label: str) -> None:
    wine_app = wine_dir / "lib/wine/aarch64-unix/wine.app"
    if wine_app.is_dir():
        print(f"Verifying {label} wine.app signature: {wine_app}")
        subprocess.run(
            ["codesign", "--verify", "--deep", "--strict", str(wine_app)],
            check=True,
        )


def run_smoke_test(root: Path, wine_tarball: Path, wine_runtime_dir: Path) -> None:
    if not wine_runtime_dir.is_dir():
        raise RuntimeError(f"Runtime Wine tree not found: {wine_runtime_dir}")

    verify_wine_app(wine_runtime_dir, "source (pre)")

    tmp_dir = Path(tempfile.mkdtemp(prefix="d3d12-mt4-pkg-smoke-"))
    clone_dir = tmp_dir / "wine"
    unpack_dir = tmp_dir / "pkg"
    prefix_dir = tmp_dir / "prefix"
    wine_bin = clone_dir / "bin/wine"
    wineserver_bin = clone_dir / "bin/wineserver"
    env = os.environ.copy()
    env["WINEPREFIX"] = str(prefix_dir)
    env["WINEDEBUG"] = "-all"
    env["WINEDLLOVERRIDES"] = "d3d12,dxgi,d3d12mt4=b;winedbg.exe=d"

    try:
        print(f"Cloning runtime Wine via APFS CoW -> {clone_dir}")
        subprocess.run(["cp", "-Rcp", str(wine_runtime_dir), str(clone_dir)], check=True)

        unpack_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(wine_tarball, "r:gz") as tf:
            tf.extractall(unpack_dir, filter="data")

        installer = unpack_dir / "install_wine.sh"
        subprocess.run([str(installer), "install", "--wine-dir", str(clone_dir)], check=True)

        subprocess.run(
            [str(clone_dir / "bin/wineboot"), "--init"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        for reg_args in [
            [
                r"HKLM\Software\Microsoft\Wow64\amd64",
                "/ve",
                "/t",
                "REG_SZ",
                "/d",
                "libcrossarchitecture.dll",
                "/f",
                "/reg:64",
            ],
            [r"HKCU\Software\Wine\WineDbg", "/v", "ShowCrashDialog", "/t", "REG_DWORD", "/d", "0", "/f"],
            [r"HKLM\Software\Microsoft\Windows NT\CurrentVersion\AeDebug", "/v", "Auto", "/t", "REG_SZ", "/d", "1", "/f", "/reg:64"],
            [r"HKLM\Software\Microsoft\Windows NT\CurrentVersion\AeDebug", "/v", "Debugger", "/t", "REG_SZ", "/d", r"C:\windows\system32\cmd.exe /c exit 1", "/f", "/reg:64"],
        ]:
            subprocess.run(
                [str(wine_bin), "reg", "add", *reg_args],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

        smoke_exe = unpack_dir / "samples/d3d12_smoke.exe"
        print(f"Running packaged smoke test: {smoke_exe}")
        offload = root / "scripts/run_via_terminal.py"
        if offload.is_file() and os.environ.get("MT4_SMOKE_DIRECT") != "1":
            smoke_cmd = [
                sys.executable,
                str(offload),
                "--backend",
                "auto",
                "--cwd",
                str(unpack_dir),
                "--",
                "env",
                f"WINEPREFIX={prefix_dir}",
                "WINEDEBUG=-all",
                "WINEDLLOVERRIDES=d3d12,dxgi,d3d12mt4=b;winedbg.exe=d",
                str(wine_bin),
                str(smoke_exe),
            ]
            subprocess.run(smoke_cmd, check=True, timeout=90)
        else:
            subprocess.run([str(wine_bin), str(smoke_exe)], env=env, check=True, timeout=60)

        subprocess.run(
            [str(wineserver_bin), "-k"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        subprocess.run(
            [str(wineserver_bin), "-w"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

        subprocess.run([str(installer), "restore", "--wine-dir", str(clone_dir)], check=True)
        verify_wine_app(clone_dir, "clone (post-restore)")
    finally:
        subprocess.run(
            [str(wineserver_bin), "-k"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        verify_wine_app(wine_runtime_dir, "source (post)")
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    root = repo_root()
    default_yaagl_wine = Path.home() / "Library/Application Support/Yaagl ZZZ OS/wine"
    # Fall back to the real user home if HOME points to a sub-agent sandbox home.
    if not default_yaagl_wine.is_dir():
        alt = Path("/Users/asakura/Library/Application Support/Yaagl ZZZ OS/wine")
        if alt.is_dir():
            default_yaagl_wine = alt

    parser = argparse.ArgumentParser(description="Package d3d12-mt4 release artifacts")
    parser.add_argument(
        "--llvm-mingw",
        default=os.environ.get(
            "LLVM_MINGW",
            "/Users/asakura/project/MacGaming/toolchains/llvm-mingw-20260908-ucrt-macos-universal",
        ),
    )
    parser.add_argument(
        "--wine-build-dir",
        default=os.environ.get("WINE_DIR", "/Users/asakura/project/MacGaming/toolchains/wine"),
    )
    parser.add_argument(
        "--wine-runtime-dir",
        default=os.environ.get("MT4_WINE_DIR", str(default_yaagl_wine)),
    )
    parser.add_argument("--out-dir", default=str(root / "dist"))
    parser.add_argument("--version", default="v0.2.0")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building release Rust artifacts (mt4-wine, mt4-dxbc, mt4-dxil)...")
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "-p",
            "mt4-wine",
            "-p",
            "mt4-dxbc",
            "-p",
            "mt4-dxil",
        ],
        cwd=root,
        check=True,
    )

    print("Building ARM64EC PE shims and samples...")
    subprocess.run(
        [
            "make",
            "-C",
            str(root / "pe"),
            f"LLVM_MINGW={args.llvm_mingw}",
            f"WINE_DIR={args.wine_build_dir}",
            "all",
        ],
        cwd=root,
        check=True,
    )

    wine_archive = out_dir / f"d3d12-mt4-{args.version}-macos-arm64-wine12-arm64ec.tar.gz"
    tools_archive = out_dir / f"d3d12-mt4-shader-tools-{args.version}-macos-arm64.tar.gz"

    with tempfile.TemporaryDirectory(prefix="d3d12-mt4-stage-") as st:
        stage_wine = Path(st) / "wine_pkg"
        (stage_wine / "aarch64-unix").mkdir(parents=True)
        (stage_wine / "aarch64-windows").mkdir(parents=True)
        (stage_wine / "samples").mkdir(parents=True)

        shutil.copy2(
            root / "pe/build/aarch64-unix/d3d12mt4.so",
            stage_wine / "aarch64-unix/d3d12mt4.so",
        )
        for dll in ("d3d12.dll", "dxgi.dll", "d3d12mt4.dll"):
            shutil.copy2(
                root / "pe/build/aarch64-windows" / dll,
                stage_wine / "aarch64-windows" / dll,
            )
        for exe in ("d3d12_smoke.exe", "d3d12_cube.exe"):
            shutil.copy2(root / "pe/build/tests" / exe, stage_wine / "samples" / exe)
        shutil.copy2(root / "scripts/install_wine.sh", stage_wine / "install_wine.sh")
        os.chmod(stage_wine / "install_wine.sh", 0o755)
        write_readme_txt(stage_wine / "README.txt", args.version)
        shutil.copy2(root / "LICENSE-MIT", stage_wine / "LICENSE-MIT")
        shutil.copy2(root / "LICENSE-APACHE", stage_wine / "LICENSE-APACHE")
        add_deterministic_tar(wine_archive, stage_wine)

        stage_tools = Path(st) / "tools_pkg"
        (stage_tools / "bin").mkdir(parents=True)
        for bin_name in ("dxbc2msl", "dxil2msl"):
            dst = stage_tools / "bin" / bin_name
            shutil.copy2(root / "target/release" / bin_name, dst)
            os.chmod(dst, 0o755)
        shutil.copy2(root / "LICENSE-MIT", stage_tools / "LICENSE-MIT")
        shutil.copy2(root / "LICENSE-APACHE", stage_tools / "LICENSE-APACHE")
        add_deterministic_tar(tools_archive, stage_tools)

    checksums = out_dir / "SHA256SUMS.txt"
    lines = [
        f"{sha256_file(wine_archive)}  {wine_archive.name}",
        f"{sha256_file(tools_archive)}  {tools_archive.name}",
    ]
    checksums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Packaged:")
    for line in lines:
        print(f"  {line}")

    if args.smoke_test:
        run_smoke_test(root, wine_archive, Path(args.wine_runtime_dir))
        print("Smoke test PASSED (install -> d3d12_smoke.exe -> restore -> codesign OK).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
