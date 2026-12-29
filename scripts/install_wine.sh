#!/usr/bin/env bash
# Safely install or restore d3d12-mt4 ARM64EC PE shims and native Metal 4 unixlib
# into a Wine 12 ARM64EC tree without ever modifying or re-signing wine.app.
#
# Usage:
#   ./install_wine.sh install (--wine-dir DIR | --yaagl-dir DIR) [--prefix DIR]
#   ./install_wine.sh restore (--wine-dir DIR | --yaagl-dir DIR) [--prefix DIR]
#   ./install_wine.sh status  (--wine-dir DIR | --yaagl-dir DIR) [--prefix DIR]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
Usage:
  install_wine.sh {install|restore|status} [--wine-dir DIR | --yaagl-dir DIR] [--prefix DIR]

Options:
  --wine-dir DIR    Path to the Wine 12 ARM64EC root (contains lib/wine/aarch64-*)
  --yaagl-dir DIR   Path to a Yaagl app support dir (uses DIR/wine and DIR/wineprefix if present)
  --prefix DIR      Optional WINEPREFIX dir to sync/restore system32/{d3d12,dxgi,d3d12mt4}.dll
  -h, --help        Show this help message
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

CMD="$1"
shift

if [[ "$CMD" == "-h" || "$CMD" == "--help" ]]; then
  usage
  exit 0
fi

WINE_DIR=""
YAAGL_DIR=""
PREFIX_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wine-dir)
      WINE_DIR="${2:-}"
      shift 2
      ;;
    --yaagl-dir)
      YAAGL_DIR="${2:-}"
      shift 2
      ;;
    --prefix)
      PREFIX_DIR="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -n "$YAAGL_DIR" ]]; then
  WINE_DIR="$YAAGL_DIR/wine"
  if [[ -z "$PREFIX_DIR" && -d "$YAAGL_DIR/wineprefix" ]]; then
    PREFIX_DIR="$YAAGL_DIR/wineprefix"
  fi
fi

if [[ -z "$WINE_DIR" ]]; then
  echo "ERROR: specify --wine-dir DIR or --yaagl-dir DIR" >&2
  exit 2
fi

if [[ ! -d "$WINE_DIR" ]]; then
  echo "ERROR: Wine directory not found: $WINE_DIR" >&2
  exit 1
fi

WINE_DIR="$(cd "$WINE_DIR" && pwd)"
WIN_DIR="$WINE_DIR/lib/wine/aarch64-windows"
UNIX_DIR="$WINE_DIR/lib/wine/aarch64-unix"
WINE_APP="$UNIX_DIR/wine.app"

if [[ ! -d "$WIN_DIR" || ! -d "$UNIX_DIR" ]]; then
  echo "ERROR: expected ARM64EC Wine layout under $WINE_DIR/lib/wine/aarch64-{windows,unix}" >&2
  exit 1
fi

verify_wine_app() {
  if [[ -d "$WINE_APP" ]]; then
    codesign --verify --deep --strict "$WINE_APP"
  fi
}

ensure_not_running() {
  if pgrep -f "${WINE_DIR}/(bin/(wine|wineserver)|lib/wine/aarch64-unix/wine)" >/dev/null 2>&1; then
    echo "ERROR: Wine process under $WINE_DIR is currently running. Close it first." >&2
    exit 1
  fi
}

case "$CMD" in
  status)
    echo "Wine dir: $WINE_DIR"
    for f in "$UNIX_DIR/d3d12mt4.so" "$WIN_DIR/d3d12.dll" "$WIN_DIR/dxgi.dll" "$WIN_DIR/d3d12mt4.dll"; do
      if [[ -f "$f" ]]; then
        shasum -a 256 "$f"
      else
        echo "MISSING  $f"
      fi
    done
    for dll in d3d12.dll dxgi.dll; do
      if [[ -f "$WIN_DIR/$dll.mt4-orig" ]]; then
        echo "BACKUP   $WIN_DIR/$dll.mt4-orig"
      fi
    done
    if [[ -n "$PREFIX_DIR" && -d "$PREFIX_DIR/drive_c/windows/system32" ]]; then
      SYS32="$PREFIX_DIR/drive_c/windows/system32"
      echo "Prefix system32: $SYS32"
      for f in "$SYS32/d3d12.dll" "$SYS32/dxgi.dll" "$SYS32/d3d12mt4.dll"; do
        if [[ -f "$f" ]]; then
          shasum -a 256 "$f"
        else
          echo "MISSING  $f"
        fi
      done
      for dll in d3d12.dll dxgi.dll; do
        if [[ -f "$SYS32/$dll.mt4-orig" ]]; then
          echo "BACKUP   $SYS32/$dll.mt4-orig"
        fi
      done
    fi
    if [[ -d "$WINE_APP" ]]; then
      verify_wine_app && echo "wine.app signature: OK"
    else
      echo "wine.app: not present in this Wine tree"
    fi
    ;;

  install)
    ensure_not_running
    verify_wine_app

    for rel in aarch64-unix/d3d12mt4.so aarch64-windows/d3d12.dll aarch64-windows/dxgi.dll aarch64-windows/d3d12mt4.dll; do
      if [[ ! -f "$SCRIPT_DIR/$rel" ]]; then
        echo "ERROR: missing payload file $SCRIPT_DIR/$rel" >&2
        exit 1
      fi
    done

    for dll in d3d12.dll dxgi.dll; do
      if [[ -f "$WIN_DIR/$dll" && ! -f "$WIN_DIR/$dll.mt4-orig" ]]; then
        cp -p "$WIN_DIR/$dll" "$WIN_DIR/$dll.mt4-orig"
        echo "Backed up original $dll -> $dll.mt4-orig"
      fi
    done

    cp -f "$SCRIPT_DIR/aarch64-windows/d3d12.dll" "$WIN_DIR/d3d12.dll"
    cp -f "$SCRIPT_DIR/aarch64-windows/dxgi.dll" "$WIN_DIR/dxgi.dll"
    cp -f "$SCRIPT_DIR/aarch64-windows/d3d12mt4.dll" "$WIN_DIR/d3d12mt4.dll"
    cp -f "$SCRIPT_DIR/aarch64-unix/d3d12mt4.so" "$UNIX_DIR/d3d12mt4.so"
    codesign --force --sign - "$UNIX_DIR/d3d12mt4.so" >/dev/null 2>&1 || true

    if [[ -n "$PREFIX_DIR" && -d "$PREFIX_DIR/drive_c/windows/system32" ]]; then
      SYS32="$PREFIX_DIR/drive_c/windows/system32"
      for dll in d3d12.dll dxgi.dll; do
        if [[ -f "$SYS32/$dll" && ! -f "$SYS32/$dll.mt4-orig" ]]; then
          cp -p "$SYS32/$dll" "$SYS32/$dll.mt4-orig"
          echo "Backed up prefix system32/$dll -> $dll.mt4-orig"
        fi
      done
      cp -f "$SCRIPT_DIR/aarch64-windows/d3d12.dll" "$SYS32/d3d12.dll"
      cp -f "$SCRIPT_DIR/aarch64-windows/dxgi.dll" "$SYS32/dxgi.dll"
      cp -f "$SCRIPT_DIR/aarch64-windows/d3d12mt4.dll" "$SYS32/d3d12mt4.dll"
      echo "Synced d3d12-mt4 DLLs into $SYS32"
    fi

    verify_wine_app
    echo "Installed d3d12-mt4 into $WINE_DIR"
    if [[ -n "$YAAGL_DIR" && -d "$YAAGL_DIR/dxmt" ]]; then
      echo "Note: $YAAGL_DIR/dxmt detected. Run with WINEDLLOVERRIDES=\"d3d12,dxgi,d3d12mt4=b\" so Wine loads d3d12-mt4 for D3D12 apps."
    else
      echo "Run D3D12 apps with: WINEDLLOVERRIDES=\"d3d12,dxgi,d3d12mt4=b\" \"$WINE_DIR/bin/wine\" <app.exe>"
    fi
    ;;

  restore)
    ensure_not_running
    verify_wine_app

    for dll in d3d12.dll dxgi.dll; do
      if [[ -f "$WIN_DIR/$dll.mt4-orig" ]]; then
        mv -f "$WIN_DIR/$dll.mt4-orig" "$WIN_DIR/$dll"
        echo "Restored $dll from backup"
      fi
    done
    rm -f "$WIN_DIR/d3d12mt4.dll" "$UNIX_DIR/d3d12mt4.so"

    if [[ -n "$PREFIX_DIR" && -d "$PREFIX_DIR/drive_c/windows/system32" ]]; then
      SYS32="$PREFIX_DIR/drive_c/windows/system32"
      for dll in d3d12.dll dxgi.dll; do
        if [[ -f "$SYS32/$dll.mt4-orig" ]]; then
          mv -f "$SYS32/$dll.mt4-orig" "$SYS32/$dll"
          echo "Restored prefix system32/$dll from backup"
        fi
      done
      rm -f "$SYS32/d3d12mt4.dll"
    fi

    verify_wine_app
    echo "Restored $WINE_DIR"
    ;;

  *)
    echo "ERROR: unknown command: $CMD" >&2
    usage >&2
    exit 2
    ;;
esac
