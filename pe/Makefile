# Override on the command line or via environment variables:
#   make -C pe LLVM_MINGW=/path/to/llvm-mingw WINE_DIR=/path/to/wine all
LLVM_MINGW ?= /usr/local/llvm-mingw
WINE_DIR ?= /usr/local/wine

ARM64EC_CC := $(LLVM_MINGW)/bin/arm64ec-w64-mingw32-gcc
X64_CC := $(LLVM_MINGW)/bin/x86_64-w64-mingw32-gcc
WINEBUILD := $(WINE_DIR)/bin/winebuild

WINE_INC := -I$(WINE_DIR)/include
WINE_LIBS := -L$(WINE_DIR)/lib/wine/aarch64-windows

PE_CFLAGS := -std=gnu11 -O2 -Wall -Wextra -Werror -Iinclude $(WINE_INC)
TEST_CFLAGS := -std=gnu11 -O2 -Wall -Wextra -Werror

BUILD_DIR := build
WIN_DIR := $(BUILD_DIR)/aarch64-windows
UNIX_DIR := $(BUILD_DIR)/aarch64-unix
TEST_DIR := $(BUILD_DIR)/tests

RUST_ROOT := ..
UNIX_SO := $(UNIX_DIR)/d3d12mt4.so

.PHONY: all clean unixlib dlls test

all: unixlib dlls test

$(WIN_DIR) $(UNIX_DIR) $(TEST_DIR):
	mkdir -p $@

unixlib: $(UNIX_SO)

UNIX_SO_DEPS := \
	../crates/mt4-wine/Cargo.toml \
	$(wildcard ../crates/mt4-wine/src/*.rs) \
	$(wildcard ../crates/mt4-core/src/*.rs) \
	$(wildcard ../crates/mt4-hal/src/*.rs) \
	$(wildcard ../crates/mt4-sys/src/*.rs) \
	$(wildcard ../crates/mt4-sys/objc/*.m) \
	$(wildcard ../crates/mt4-sys/objc/*.h) \
	$(wildcard ../crates/mt4-wire/src/*.rs) \
	$(wildcard ../crates/mt4-ir/src/*.rs) \
	$(wildcard ../crates/mt4-shader/src/*.rs) \
	$(wildcard ../crates/mt4-dxbc/src/*.rs) \
	$(wildcard ../crates/mt4-dxil/src/*.rs)

$(UNIX_SO): $(UNIX_SO_DEPS) | $(UNIX_DIR)
	cargo build --manifest-path $(RUST_ROOT)/Cargo.toml -p mt4-wine --release
	cp -f $(RUST_ROOT)/target/release/libmt4_wine.dylib $@

$(BUILD_DIR)/d3d12mt4.def: d3d12mt4/d3d12mt4.spec | $(BUILD_DIR)
	$(WINEBUILD) -b arm64ec-w64-mingw32 --def -E $< -o $@

$(WIN_DIR)/d3d12mt4.dll: d3d12mt4/d3d12mt4.c $(BUILD_DIR)/d3d12mt4.def include/wire.h | $(WIN_DIR)
	$(ARM64EC_CC) $(PE_CFLAGS) -shared d3d12mt4/d3d12mt4.c $(BUILD_DIR)/d3d12mt4.def \
		$(WINE_LIBS) -lwinecrt0 -lntdll -lkernel32 -o $@
	$(WINEBUILD) --builtin $@

$(BUILD_DIR)/d3d12.def: d3d12/d3d12.spec | $(BUILD_DIR)
	$(WINEBUILD) -b arm64ec-w64-mingw32 --def -E $< -o $@

$(WIN_DIR)/d3d12.dll: d3d12/d3d12.c $(BUILD_DIR)/d3d12.def include/com_common.h include/wire.h | $(WIN_DIR)
	$(ARM64EC_CC) $(PE_CFLAGS) -shared d3d12/d3d12.c $(BUILD_DIR)/d3d12.def \
		$(WINE_LIBS) -lwinecrt0 -lntdll -lkernel32 -ldxguid -luuid -o $@
	$(WINEBUILD) --builtin $@

$(BUILD_DIR)/dxgi.def: dxgi/dxgi.spec | $(BUILD_DIR)
	$(WINEBUILD) -b arm64ec-w64-mingw32 --def -E $< -o $@

$(WIN_DIR)/dxgi.dll: dxgi/dxgi.c $(BUILD_DIR)/dxgi.def include/com_common.h include/wire.h | $(WIN_DIR)
	$(ARM64EC_CC) $(PE_CFLAGS) -shared dxgi/dxgi.c $(BUILD_DIR)/dxgi.def \
		$(WINE_LIBS) -lwinecrt0 -lntdll -luser32 -lkernel32 -ldxguid -luuid -o $@
	$(WINEBUILD) --builtin $@

dlls: $(WIN_DIR)/d3d12mt4.dll $(WIN_DIR)/d3d12.dll $(WIN_DIR)/dxgi.dll

$(TEST_DIR)/d3d12_smoke.exe: tests/d3d12_smoke.c | $(TEST_DIR)
	$(X64_CC) $(TEST_CFLAGS) $< -ld3d12 -ldxgi -ldxguid -luuid -luser32 -lkernel32 -o $@

$(TEST_DIR)/d3d12_cube.exe: samples/d3d12_cube.c | $(TEST_DIR)
	$(X64_CC) $(TEST_CFLAGS) $< -ld3d12 -ldxgi -ldxguid -luuid -luser32 -lkernel32 -lm -o $@

test: $(TEST_DIR)/d3d12_smoke.exe $(TEST_DIR)/d3d12_cube.exe

clean:
	rm -rf $(BUILD_DIR)
