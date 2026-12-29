#!/usr/bin/env python3
"""Run a command detached under Ghostty, Terminal, or a non-IDE tmux server on macOS.

This keeps heavy Wine test workloads outside the calling IDE's macOS TCC
responsible-process chain while streaming stdout/stderr and propagating the
exact exit code back to the caller.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

GHOSTTY_APP = Path("/Applications/Ghostty.app")
TERMINAL_APP = Path("/System/Applications/Utilities/Terminal.app")

FORWARD_ENV_PREFIXES = (
    "MT4_",
    "VKD3D_",
    "WINE",
    "MTL_",
    "RUST_",
    "CARGO_",
    "LC_",
)
FORWARD_ENV_EXACT = (
    "LANG",
    "LLVM_MINGW",
)
DENIED_ANCESTOR_SUBSTRINGS = (
    "antigravity",
    "cursor",
    "code helper",
    "windsurf",
)


def _ps_field(pid: int, fmt: str) -> str:
    r = subprocess.run(
        ["ps", "-o", f"{fmt}=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    return r.stdout.strip()


def _ancestor_commands(pid: int) -> list[tuple[int, str]]:
    chain: list[tuple[int, str]] = []
    seen: set[int] = set()
    cur = pid
    while cur > 1 and cur not in seen:
        seen.add(cur)
        comm = _ps_field(cur, "comm")
        if not comm:
            break
        chain.append((cur, comm))
        ppid_s = _ps_field(cur, "ppid")
        if not ppid_s.isdigit():
            break
        cur = int(ppid_s)
    return chain


def _is_clean_tmux_session(session: str) -> tuple[bool, str]:
    tmux = shutil.which("tmux")
    if not tmux:
        return False, "tmux not installed"
    r = subprocess.run(
        [tmux, "has-session", "-t", session],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        return False, f"tmux session '{session}' not found"
    pid_r = subprocess.run(
        [tmux, "display-message", "-p", "-t", session, "#{pid}"],
        capture_output=True,
        text=True,
        check=False,
    )
    pid_s = pid_r.stdout.strip()
    if not pid_s.isdigit():
        return False, "unable to read tmux server pid"
    server_pid = int(pid_s)
    for _p, comm in _ancestor_commands(server_pid):
        low = comm.lower()
        if any(bad in low for bad in DENIED_ANCESTOR_SUBSTRINGS):
            return False, f"tmux server pid {server_pid} descends from {comm}"
    return True, f"tmux:{session} (pid {server_pid})"


def _select_backend(requested: str, tmux_session: str) -> str:
    if requested == "auto":
        ok, _reason = _is_clean_tmux_session(tmux_session)
        if ok:
            return "tmux"
        if GHOSTTY_APP.is_dir():
            return "ghostty"
        if TERMINAL_APP.is_dir():
            return "terminal"
        raise RuntimeError("No supported backend found (tmux, Ghostty.app, or Terminal.app)")
    if requested == "tmux":
        ok, reason = _is_clean_tmux_session(tmux_session)
        if not ok:
            raise RuntimeError(
                f"Cannot use --backend tmux: {reason}. "
                f"Start one inside Ghostty or Terminal first: tmux new-session -d -s {tmux_session}"
            )
        return "tmux"
    if requested == "ghostty":
        if not GHOSTTY_APP.is_dir():
            raise RuntimeError(f"Ghostty not found at {GHOSTTY_APP}")
        return "ghostty"
    if requested == "terminal":
        if not TERMINAL_APP.is_dir():
            raise RuntimeError(f"Terminal not found at {TERMINAL_APP}")
        return "terminal"
    raise RuntimeError(f"Unknown backend: {requested}")


def _collect_forwarded_env() -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in os.environ.items():
        if k in FORWARD_ENV_EXACT or any(k.startswith(p) for p in FORWARD_ENV_PREFIXES):
            out[k] = v
    return out


def _build_runner_script(
    cmd: list[str],
    cwd: Path,
    log_file: Path,
    rc_file: Path,
    child_pid_file: Path,
    host_pid_file: Path,
    extra_env: dict[str, str],
    mirror_tty: bool,
) -> str:
    lines = [
        "#!/bin/sh",
        "set -u",
        f"cd {shlex.quote(str(cwd))} || exit 126",
        'export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"',
        "export PYTHONUNBUFFERED=1",
    ]
    for k, v in sorted(extra_env.items()):
        lines.append(f"export {k}={shlex.quote(v)}")

    lines.extend(
        [
            f"printf '%d\\n' \"$$\" > {shlex.quote(str(child_pid_file))}",
            "# Record ephemeral Ghostty host PID if this shell was spawned under Ghostty.",
            "p=$$",
            "while [ \"$p\" -gt 1 ]; do",
            "  c=$(ps -o comm= -p \"$p\" 2>/dev/null | tr -d ' ')",
            "  case \"$c\" in",
            f"    */ghostty|ghostty) printf '%d\\n' \"$p\" > {shlex.quote(str(host_pid_file))}; break ;;",
            "  esac",
            "  p=$(ps -o ppid= -p \"$p\" 2>/dev/null | tr -d ' ')",
            "  [ -n \"$p\" ] || break",
            "done",
            "RC=1",
            "cleanup() {",
            f"  printf '%d\\n' \"$RC\" > {shlex.quote(str(rc_file))}.tmp && mv -f {shlex.quote(str(rc_file))}.tmp {shlex.quote(str(rc_file))}",
            "}",
            "trap cleanup EXIT",
            "trap 'RC=130; exit 130' INT",
            "trap 'RC=143; exit 143' TERM",
        ]
    )

    quoted_cmd = " ".join(shlex.quote(a) for a in cmd)
    if mirror_tty:
        lines.extend(
            [
                f"fifo={shlex.quote(str(log_file))}.fifo",
                'rm -f "$fifo" && mkfifo "$fifo"',
                f'tee -a {shlex.quote(str(log_file))} < "$fifo" &',
                "tee_pid=$!",
                f'{quoted_cmd} > "$fifo" 2>&1',
                "RC=$?",
                'wait "$tee_pid" 2>/dev/null || true',
                'rm -f "$fifo"',
            ]
        )
    else:
        lines.extend(
            [
                f"{quoted_cmd} >> {shlex.quote(str(log_file))} 2>&1",
                "RC=$?",
            ]
        )
    lines.append('exit "$RC"')
    return "\n".join(lines) + "\n"


def _cleanup_ephemeral_ghostty(host_pid_file: Path, marker: str) -> None:
    pids: set[int] = set()
    if host_pid_file.is_file():
        raw = host_pid_file.read_text(encoding="utf-8", errors="replace").strip()
        if raw.isdigit():
            pids.add(int(raw))
    r = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True, check=False)
    for tok in r.stdout.split():
        if tok.isdigit():
            pids.add(int(tok))
    if not pids:
        return
    # Give Ghostty a brief window to close on its own before sending SIGTERM.
    time.sleep(0.25)
    targets: list[int] = []
    for pid in pids:
        if pid == os.getpid():
            continue
        comm = _ps_field(pid, "comm")
        cmdline = _ps_field(pid, "command")
        if comm.endswith("/ghostty") or comm == "ghostty":
            if marker in cmdline:
                targets.append(pid)
    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + 2.0
    while targets and time.monotonic() < deadline:
        targets = [pid for pid in targets if _ps_field(pid, "pid")]
        if targets:
            time.sleep(0.05)


def _terminate_child(child_pid_file: Path) -> None:
    if not child_pid_file.is_file():
        return
    raw = child_pid_file.read_text(encoding="utf-8", errors="replace").strip()
    if not raw.isdigit():
        return
    pid = int(raw)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a command detached under Ghostty, Terminal, or a non-IDE tmux session."
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "tmux", "ghostty", "terminal"],
        default=os.environ.get("MT4_OFFLOAD_BACKEND", "auto"),
        help="Detached terminal backend (default: auto = clean tmux -> ghostty -> terminal)",
    )
    parser.add_argument(
        "--tmux-session",
        default=os.environ.get("MT4_TMUX_SESSION", "mt4-wine"),
        help="Target tmux session name when using tmux or auto backend (default: mt4-wine)",
    )
    parser.add_argument(
        "--cwd",
        default=os.getcwd(),
        help="Working directory for the detached command (default: current directory)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=0.0,
        help="Optional overall timeout in seconds (0 = unlimited)",
    )
    parser.add_argument(
        "--log",
        default=None,
        help="Optional persistent file path to copy the combined output log to",
    )
    parser.add_argument(
        "--quiet-meta",
        action="store_true",
        help="Suppress the launcher status line on stderr",
    )
    parser.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Command to execute (prefix with -- to separate flags)",
    )
    args = parser.parse_args()

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("missing command; pass `-- <command> [args...]`")

    try:
        backend = _select_backend(args.backend, args.tmux_session)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    cwd = Path(args.cwd).resolve()
    extra_env = _collect_forwarded_env()
    tmp_dir = Path(tempfile.mkdtemp(prefix="mt4-offload-"))
    log_file = tmp_dir / "output.log"
    rc_file = tmp_dir / "exit_code"
    child_pid_file = tmp_dir / "child.pid"
    host_pid_file = tmp_dir / "host.pid"
    suffix = ".command" if backend == "terminal" else ".sh"
    script_file = tmp_dir / f"run{suffix}"
    log_file.touch()

    mirror_tty = backend in ("tmux", "terminal")
    script_text = _build_runner_script(
        cmd=cmd,
        cwd=cwd,
        log_file=log_file,
        rc_file=rc_file,
        child_pid_file=child_pid_file,
        host_pid_file=host_pid_file,
        extra_env=extra_env,
        mirror_tty=mirror_tty,
    )
    script_file.write_text(script_text, encoding="utf-8")
    os.chmod(script_file, 0o700)

    if not args.quiet_meta:
        print(f"[offload] backend={backend} cwd={cwd}", file=sys.stderr, flush=True)

    try:
        if backend == "tmux":
            tmux = shutil.which("tmux")
            assert tmux is not None
            subprocess.run(
                [tmux, "new-window", "-d", "-t", args.tmux_session, "-n", "mt4-run", str(script_file)],
                check=True,
            )
        elif backend == "ghostty":
            # Ghostty creates its initial surface on activation, so do not pass `open -g`;
            # `--macos-hidden=always` keeps the ephemeral instance out of the Dock and App Switcher.
            subprocess.run(
                [
                    "open",
                    "-na",
                    str(GHOSTTY_APP),
                    "--args",
                    "--config-default-files=false",
                    "--macos-hidden=always",
                    "--window-save-state=never",
                    "--quit-after-last-window-closed=true",
                    "--confirm-close-surface=false",
                    "--wait-after-command=false",
                    "--window-inherit-working-directory=false",
                    "-e",
                    str(script_file),
                ],
                check=True,
            )
        else:
            subprocess.run(
                ["open", "-g", "-a", str(TERMINAL_APP), str(script_file)],
                check=True,
            )

        offset = 0
        t0 = time.monotonic()
        timed_out = False
        startup_failed = False

        with open(log_file, "rb") as lf:
            while True:
                lf.seek(offset)
                chunk = lf.read(65536)
                if chunk:
                    offset += len(chunk)
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()

                if rc_file.is_file():
                    # Drain any trailing bytes written just before rc_file moved into place.
                    lf.seek(offset)
                    tail = lf.read()
                    if tail:
                        sys.stdout.buffer.write(tail)
                        sys.stdout.buffer.flush()
                    break

                elapsed = time.monotonic() - t0
                if not child_pid_file.is_file() and elapsed >= 15.0:
                    startup_failed = True
                    break

                if args.timeout > 0.0 and elapsed >= args.timeout:
                    timed_out = True
                    break

                time.sleep(0.05)

        if startup_failed:
            print(
                f"ERROR: detached command did not start within 15s (backend={backend})",
                file=sys.stderr,
            )
            return 125

        if timed_out:
            _terminate_child(child_pid_file)
            print(
                f"ERROR: offloaded command exceeded timeout ({args.timeout:.1f}s)",
                file=sys.stderr,
            )
            return 124

        rc_text = rc_file.read_text(encoding="utf-8", errors="replace").strip()
        rc = int(rc_text) if rc_text.lstrip("-").isdigit() else 1
        if args.log:
            Path(args.log).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(log_file, args.log)
        return rc
    except KeyboardInterrupt:
        _terminate_child(child_pid_file)
        return 130
    finally:
        if backend == "ghostty":
            _cleanup_ephemeral_ghostty(host_pid_file, str(tmp_dir))
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
